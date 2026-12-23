# Copyright 2025 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

# Modifications Copyright (c) 2026 Moore Threads Technology Co., Ltd ("Moore Threads").
# Modifications are licensed under the Apache License, Version 2.0.

from __future__ import annotations

import weakref

import ektro as ek
from mujoco_ektro._src.collision_convex import convex_narrowphase
from mujoco_ektro._src.collision_convex import _convex_epa_slot_count
from mujoco_ektro._src.collision_convex import _multiccd_scratch_dimensions
from mujoco_ektro._src.collision_core import CollisionContext
from mujoco_ektro._src.collision_core import create_collision_context
from mujoco_ektro._src.collision_flex import flex_collision
from mujoco_ektro._src.collision_primitive import primitive_narrowphase
from mujoco_ektro._src.collision_sdf import sdf_narrowphase
from mujoco_ektro._src.types import BroadphaseType
from mujoco_ektro._src.types import CollisionType
from mujoco_ektro._src.types import Data
from mujoco_ektro._src.types import DisableBit
from mujoco_ektro._src.types import GeomType
from mujoco_ektro._src.types import MJ_MAX_EPAFACES
from mujoco_ektro._src.types import MJ_MAX_EPAHORIZON
from mujoco_ektro._src.types import MJ_MAXVAL
from mujoco_ektro._src.types import Model
from mujoco_ektro._src.types import Option
from mujoco_ektro._src.types import SleepState
from mujoco_ektro._src.warp_util import cache_kernel


MJ_COLLISION_TABLE = {
    (GeomType.PLANE, GeomType.SPHERE): CollisionType.PRIMITIVE,
    (GeomType.PLANE, GeomType.CAPSULE): CollisionType.PRIMITIVE,
    (GeomType.PLANE, GeomType.ELLIPSOID): CollisionType.PRIMITIVE,
    (GeomType.PLANE, GeomType.CYLINDER): CollisionType.PRIMITIVE,
    (GeomType.PLANE, GeomType.BOX): CollisionType.PRIMITIVE,
    (GeomType.PLANE, GeomType.MESH): CollisionType.PRIMITIVE,
    (GeomType.HFIELD, GeomType.SPHERE): CollisionType.CONVEX,
    (GeomType.HFIELD, GeomType.CAPSULE): CollisionType.CONVEX,
    (GeomType.HFIELD, GeomType.ELLIPSOID): CollisionType.CONVEX,
    (GeomType.HFIELD, GeomType.CYLINDER): CollisionType.CONVEX,
    (GeomType.HFIELD, GeomType.BOX): CollisionType.CONVEX,
    (GeomType.HFIELD, GeomType.MESH): CollisionType.CONVEX,
    (GeomType.SPHERE, GeomType.SPHERE): CollisionType.PRIMITIVE,
    (GeomType.SPHERE, GeomType.CAPSULE): CollisionType.PRIMITIVE,
    (GeomType.SPHERE, GeomType.ELLIPSOID): CollisionType.CONVEX,
    (GeomType.SPHERE, GeomType.CYLINDER): CollisionType.PRIMITIVE,
    (GeomType.SPHERE, GeomType.BOX): CollisionType.PRIMITIVE,
    (GeomType.SPHERE, GeomType.MESH): CollisionType.CONVEX,
    (GeomType.CAPSULE, GeomType.CAPSULE): CollisionType.PRIMITIVE,
    (GeomType.CAPSULE, GeomType.ELLIPSOID): CollisionType.CONVEX,
    (GeomType.CAPSULE, GeomType.CYLINDER): CollisionType.CONVEX,
    (GeomType.CAPSULE, GeomType.BOX): CollisionType.PRIMITIVE,
    (GeomType.CAPSULE, GeomType.MESH): CollisionType.CONVEX,
    (GeomType.ELLIPSOID, GeomType.ELLIPSOID): CollisionType.CONVEX,
    (GeomType.ELLIPSOID, GeomType.CYLINDER): CollisionType.CONVEX,
    (GeomType.ELLIPSOID, GeomType.BOX): CollisionType.CONVEX,
    (GeomType.ELLIPSOID, GeomType.MESH): CollisionType.CONVEX,
    (GeomType.CYLINDER, GeomType.CYLINDER): CollisionType.CONVEX,
    (GeomType.CYLINDER, GeomType.BOX): CollisionType.CONVEX,
    (GeomType.CYLINDER, GeomType.MESH): CollisionType.CONVEX,
    (GeomType.BOX, GeomType.BOX): CollisionType.CONVEX,
    (GeomType.BOX, GeomType.MESH): CollisionType.CONVEX,
    (GeomType.MESH, GeomType.MESH): CollisionType.CONVEX,
}


# Broadphase pair buffers are reused on every step of a Data instance.  Keep
# them alive to avoid Ektro's synchronizing device free on each collision pass.
_COLLISION_CONTEXT_CACHE: dict[
    tuple[int, str, int], tuple[weakref.ReferenceType[Data], CollisionContext]
] = {}
_COLLISION_SKIP_CACHE: dict[
    tuple[int, str], tuple[weakref.ReferenceType[Data], ek.EkArray]
] = {}
_SAP_SCRATCH_CACHE: dict[
    tuple[int, int, str, int], tuple[weakref.ReferenceType[Data], tuple[ek.EkArray, ...]]
] = {}

# Collision functions for flex elements.  Flex is handled after ordinary
# geom narrowphase so its contacts share the same contact buffer and counter.
MJ_FLEX_COLLISION_TABLE = {
    (GeomType.PLANE, GeomType.FLEX): CollisionType.PRIMITIVE,
    (GeomType.SPHERE, GeomType.FLEX): CollisionType.PRIMITIVE,
    (GeomType.CAPSULE, GeomType.FLEX): CollisionType.PRIMITIVE,
    (GeomType.BOX, GeomType.FLEX): CollisionType.PRIMITIVE,
    (GeomType.CYLINDER, GeomType.FLEX): CollisionType.PRIMITIVE,
    (GeomType.MESH, GeomType.FLEX): CollisionType.CONVEX,
}


def _collision_pair_groups(m: Model):
    collision_table = MJ_COLLISION_TABLE
    if int(m.opt.disableflags) & int(DisableBit.NATIVECCD):
        collision_table = collision_table.copy()
        collision_table[(GeomType.BOX, GeomType.BOX)] = CollisionType.PRIMITIVE

    convex_pairs = [key for key, value in collision_table.items() if value == CollisionType.CONVEX]
    primitive_pairs = [key for key, value in collision_table.items() if value == CollisionType.PRIMITIVE]
    return convex_pairs, primitive_pairs


def _runtime_device(d: Data) -> str:
    return str(getattr(d.qpos, "device", "cpu"))


def _sap_scratch(m: Model, d: Data, broadphase: int) -> tuple[ek.EkArray, ...]:
    """Return reusable projection/sort buffers for one Data instance."""
    device = _runtime_device(d)
    key = (id(m), id(d), device, int(broadphase))
    cached = _SAP_SCRATCH_CACHE.get(key)
    if cached is not None and cached[0]() is d:
        return cached[1]

    nworld = int(d.nworld)
    ngeom = int(m.ngeom)
    nworldgeom = nworld * ngeom
    cumulative_shape = (nworld + 1,) if int(broadphase) == int(BroadphaseType.SAP_SEGMENTED) else (1,)
    scratch = (
        ek.array.empty((nworld, ngeom), dtype=ek.float32, device=device),
        ek.array.empty((nworld, ngeom), dtype=ek.float32, device=device),
        ek.array.empty((nworld, ngeom), dtype=ek.int32, device=device),
        ek.array.empty((nworld, ngeom), dtype=ek.int32, device=device),
        ek.array.empty((nworldgeom,), dtype=ek.int32, device=device),
        ek.array.empty(cumulative_shape, dtype=ek.int32, device=device),
    )
    _SAP_SCRATCH_CACHE[key] = (
        weakref.ref(
            d,
            lambda ref, key=key, cache=_SAP_SCRATCH_CACHE: cache.pop(key, None),
        ),
        scratch,
    )
    return scratch


def _is_ektro_array(value: object | None) -> bool:
    return isinstance(value, ek.EkArray)


def _require_formal_ektro_data(d: Data, stage: str) -> None:
    if not _is_ektro_array(getattr(d, "qpos", None)):
        raise TypeError(f"{stage} requires a mujoco_ektro.Data instance with Ektro arrays.")


def _collision_broadphase_pair_source(m: Model) -> tuple[int, object]:
    supported = "supported formal broadphase values are NXN=0, SAP_TILE=1, SAP_SEGMENTED=2"
    broadphase_value = m.opt.broadphase
    try:
        broadphase = int(broadphase_value)
    except (TypeError, ValueError) as exc:
        raise NotImplementedError(
            f"collision_driver.collision unsupported broadphase {broadphase_value!r}; {supported}"
        ) from exc

    if broadphase == int(BroadphaseType.NXN):
        return broadphase, m.nxn_geom_pair_filtered
    if broadphase in (int(BroadphaseType.SAP_TILE), int(BroadphaseType.SAP_SEGMENTED)):
        return broadphase, m.nxn_pairid
    raise NotImplementedError(f"collision_driver.collision unsupported broadphase {broadphase}; {supported}")


def _collision_disabled_or_empty(m: Model, d: Data) -> bool:
    disable_mask = int(DisableBit.CONSTRAINT | DisableBit.CONTACT)
    return int(d.naconmax) == 0 or (int(m.opt.disableflags) & disable_mask) != 0


def _zero_collision_disabled_nacon(d: Data) -> None:
    nacon = getattr(d, "nacon", None)
    if _is_ektro_array(nacon):
        ek.memset_zero(nacon)
        return

    zero = getattr(nacon, "zero_", None)
    if callable(zero):
        zero()
        return

    if _try_zero_host_counter(nacon):
        return

    raise TypeError(
        "collision_driver.collision disabled/empty early return requires d.nacon as formal Ektro array, "
        "Ektro array with zero_(), or mutable host counter"
    )


def _zero_broadphase_ncollision(d: Data, stage: str) -> None:
    ncollision = getattr(d, "ncollision", None)
    if _is_ektro_array(ncollision):
        ek.memset_zero(ncollision)
        return

    zero = getattr(ncollision, "zero_", None)
    if callable(zero):
        zero()
        return

    if _try_zero_host_counter(ncollision):
        return

    raise TypeError(
        f"{stage} no-op requires d.ncollision as formal Ektro array, "
        "Ektro array with zero_(), or mutable host counter"
    )


def _try_zero_host_counter(value: object | None) -> bool:
    if value is None or isinstance(value, dict):
        return False

    try:
        value[...] = 0  # type: ignore[index]
        return True
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        pass

    try:
        value[0] = 0  # type: ignore[index]
        return True
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return False


def _pair_count(pair_source: object | None) -> int:
    if pair_source is None:
        return 0

    shape = getattr(pair_source, "shape", None)
    if shape is not None:
        try:
            return int(shape[0])
        except (IndexError, TypeError, ValueError):
            return -1

    try:
        return len(pair_source)  # type: ignore[arg-type]
    except TypeError:
        return -1


def _collision_skip_array(skip: object | None, device: str) -> object:
    if skip is None:
        return ek.array([1], dtype=ek.int32, device=device)
    if _is_ektro_array(skip):
        return skip
    raise TypeError("collision_driver.collision skip must be None or a formal Ektro int32 array")








def _ctx_collision_capacity(ctx: object, stage: str) -> int:
    collision_pair = getattr(ctx, "collision_pair", None)
    shape = getattr(collision_pair, "shape", None)
    if shape is None:
        raise TypeError(f"{stage} requires ctx.collision_pair with shape[0] capacity")

    try:
        return int(shape[0])
    except (IndexError, TypeError, ValueError) as exc:
        raise TypeError(f"{stage} requires ctx.collision_pair with shape[0] capacity") from exc




@ek.func
def _mat_col(xmat: ek.mat33, col: int) -> ek.vec3:
    if col == 0:
        return xmat @ ek.vec3(1.0, 0.0, 0.0)
    if col == 1:
        return xmat @ ek.vec3(0.0, 1.0, 0.0)
    return xmat @ ek.vec3(0.0, 0.0, 1.0)


@ek.func
def _plane_filter(
    size1: float,
    size2: float,
    margin1: float,
    margin2: float,
    xpos1: ek.vec3,
    xpos2: ek.vec3,
    xmat1: ek.mat33,
    xmat2: ek.mat33,
) -> bool:
    if size1 == 0.0:
        dist = ek.math.dot(xpos2 - xpos1, _mat_col(xmat1, 2))
        return dist <= size2 + margin1 + margin2
    if size2 == 0.0:
        dist = ek.math.dot(xpos1 - xpos2, _mat_col(xmat2, 2))
        return dist <= size1 + margin1 + margin2
    return True


@ek.func
def _sphere_filter(
    size1: float,
    size2: float,
    margin1: float,
    margin2: float,
    xpos1: ek.vec3,
    xpos2: ek.vec3,
) -> bool:
    bound = size1 + size2 + margin1 + margin2
    dif = xpos2 - xpos1
    return ek.math.dot(dif, dif) <= bound * bound


@ek.func
def _aabb_filter(
    center1: ek.vec3,
    center2: ek.vec3,
    size1: ek.vec3,
    size2: ek.vec3,
    margin1: float,
    margin2: float,
    xpos1: ek.vec3,
    xpos2: ek.vec3,
    xmat1: ek.mat33,
    xmat2: ek.mat33,
) -> bool:
    center1 = xmat1 @ center1 + xpos1
    center2 = xmat2 @ center2 + xpos2
    margin = margin1 + margin2

    max1 = ek.vec3(-MJ_MAXVAL, -MJ_MAXVAL, -MJ_MAXVAL)
    min1 = ek.vec3(MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL)
    max2 = ek.vec3(-MJ_MAXVAL, -MJ_MAXVAL, -MJ_MAXVAL)
    min2 = ek.vec3(MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL)

    for i in range(2):
        sx = -1.0
        if i == 1:
            sx = 1.0
        for j in range(2):
            sy = -1.0
            if j == 1:
                sy = 1.0
            for k in range(2):
                sz = -1.0
                if k == 1:
                    sz = 1.0
                pos1 = xmat1 @ ek.vec3(sx * size1[0], sy * size1[1], sz * size1[2])
                pos2 = xmat2 @ ek.vec3(sx * size2[0], sy * size2[1], sz * size2[2])
                max1 = ek.vec3(
                    ek.math.max(max1[0], pos1[0]),
                    ek.math.max(max1[1], pos1[1]),
                    ek.math.max(max1[2], pos1[2]),
                )
                min1 = ek.vec3(
                    ek.math.min(min1[0], pos1[0]),
                    ek.math.min(min1[1], pos1[1]),
                    ek.math.min(min1[2], pos1[2]),
                )
                max2 = ek.vec3(
                    ek.math.max(max2[0], pos2[0]),
                    ek.math.max(max2[1], pos2[1]),
                    ek.math.max(max2[2], pos2[2]),
                )
                min2 = ek.vec3(
                    ek.math.min(min2[0], pos2[0]),
                    ek.math.min(min2[1], pos2[1]),
                    ek.math.min(min2[2], pos2[2]),
                )

    if center1[0] + max1[0] + margin < center2[0] + min2[0]:
        return False
    if center1[1] + max1[1] + margin < center2[1] + min2[1]:
        return False
    if center1[2] + max1[2] + margin < center2[2] + min2[2]:
        return False
    if center2[0] + max2[0] + margin < center1[0] + min1[0]:
        return False
    if center2[1] + max2[1] + margin < center1[1] + min1[1]:
        return False
    if center2[2] + max2[2] + margin < center1[2] + min1[2]:
        return False
    return True


@ek.func
def _obb_axis_overlap(
    axis: ek.vec3,
    center1: ek.vec3,
    center2: ek.vec3,
    size1: ek.vec3,
    size2: ek.vec3,
    n10: ek.vec3,
    n11: ek.vec3,
    n12: ek.vec3,
    n20: ek.vec3,
    n21: ek.vec3,
    n22: ek.vec3,
    margin: float,
) -> bool:
    r1 = (
        ek.math.abs(size1[0] * ek.math.dot(n10, axis))
        + ek.math.abs(size1[1] * ek.math.dot(n11, axis))
        + ek.math.abs(size1[2] * ek.math.dot(n12, axis))
    )
    r2 = (
        ek.math.abs(size2[0] * ek.math.dot(n20, axis))
        + ek.math.abs(size2[1] * ek.math.dot(n21, axis))
        + ek.math.abs(size2[2] * ek.math.dot(n22, axis))
    )
    return r1 + r2 + margin >= ek.math.abs(ek.math.dot(center2, axis) - ek.math.dot(center1, axis))


@ek.func
def _obb_filter(
    center1: ek.vec3,
    center2: ek.vec3,
    size1: ek.vec3,
    size2: ek.vec3,
    margin1: float,
    margin2: float,
    xpos1: ek.vec3,
    xpos2: ek.vec3,
    xmat1: ek.mat33,
    xmat2: ek.mat33,
) -> bool:
    margin = margin1 + margin2
    center1 = xmat1 @ center1 + xpos1
    center2 = xmat2 @ center2 + xpos2
    n10 = _mat_col(xmat1, 0)
    n11 = _mat_col(xmat1, 1)
    n12 = _mat_col(xmat1, 2)
    n20 = _mat_col(xmat2, 0)
    n21 = _mat_col(xmat2, 1)
    n22 = _mat_col(xmat2, 2)
    if not _obb_axis_overlap(n10, center1, center2, size1, size2, n10, n11, n12, n20, n21, n22, margin):
        return False
    if not _obb_axis_overlap(n11, center1, center2, size1, size2, n10, n11, n12, n20, n21, n22, margin):
        return False
    if not _obb_axis_overlap(n12, center1, center2, size1, size2, n10, n11, n12, n20, n21, n22, margin):
        return False
    if not _obb_axis_overlap(n20, center1, center2, size1, size2, n10, n11, n12, n20, n21, n22, margin):
        return False
    if not _obb_axis_overlap(n21, center1, center2, size1, size2, n10, n11, n12, n20, n21, n22, margin):
        return False
    if not _obb_axis_overlap(n22, center1, center2, size1, size2, n10, n11, n12, n20, n21, n22, margin):
        return False
    return True


@ek.func
def _broadphase_filter(
    opt_broadphase_filter: int,
    ngeom_aabb: int,
    ngeom_rbound: int,
    ngeom_margin: int,
    ngeom_gap: int,
    geom_aabb: ek.array3d[ek.vec3],
    geom_rbound: ek.array2d[ek.float32],
    geom_margin: ek.array2d[ek.float32],
    geom_gap: ek.array2d[ek.float32],
    geom_xpos_in: ek.array2d[ek.vec3],
    geom_xmat_in: ek.array2d[ek.mat33],
    geom1: int,
    geom2: int,
    wid: int,
) -> bool:
    aabb_id = 0
    if ngeom_aabb > 1:
        aabb_id = wid % ngeom_aabb
    rbound_id = 0
    if ngeom_rbound > 1:
        rbound_id = wid % ngeom_rbound
    margin_id = 0
    if ngeom_margin > 1:
        margin_id = wid % ngeom_margin
    gap_id = 0
    if ngeom_gap > 1:
        gap_id = wid % ngeom_gap

    center1 = geom_aabb[aabb_id, geom1, 0]
    center2 = geom_aabb[aabb_id, geom2, 0]
    size1 = geom_aabb[aabb_id, geom1, 1]
    size2 = geom_aabb[aabb_id, geom2, 1]
    rbound1 = geom_rbound[rbound_id, geom1]
    rbound2 = geom_rbound[rbound_id, geom2]
    margin1 = geom_margin[margin_id, geom1] + geom_gap[gap_id, geom1]
    margin2 = geom_margin[margin_id, geom2] + geom_gap[gap_id, geom2]
    xpos1 = geom_xpos_in[wid, geom1]
    xpos2 = geom_xpos_in[wid, geom2]
    xmat1 = geom_xmat_in[wid, geom1]
    xmat2 = geom_xmat_in[wid, geom2]

    if rbound1 == 0.0 or rbound2 == 0.0:
        if (opt_broadphase_filter & 1) != 0:
            return _plane_filter(rbound1, rbound2, margin1, margin2, xpos1, xpos2, xmat1, xmat2)
    else:
        if (opt_broadphase_filter & 2) != 0:
            if not _sphere_filter(rbound1, rbound2, margin1, margin2, xpos1, xpos2):
                return False
        if (opt_broadphase_filter & 4) != 0:
            if not _aabb_filter(center1, center2, size1, size2, margin1, margin2, xpos1, xpos2, xmat1, xmat2):
                return False
        if (opt_broadphase_filter & 8) != 0:
            if not _obb_filter(center1, center2, size1, size2, margin1, margin2, xpos1, xpos2, xmat1, xmat2):
                return False
    return True


@ek.func
def _binary_search(values: ek.array[ek.int32], value: int, lower: int, upper: int) -> int:
    while lower < upper:
        mid = (lower + upper) >> 1
        if values[mid] > value:
            upper = mid
        else:
            lower = mid + 1
    return upper


@ek.func
def _upper_tri_index(n: int, i: int, j: int) -> int:
    return (i * (2 * n - i - 3)) // 2 + j - 1


@ek.func
def _binary_search_float(values: ek.array[ek.float32], value: float, lower: int, upper: int) -> int:
    while lower < upper:
        mid = (lower + upper) >> 1
        if values[mid] > value:
            upper = mid
        else:
            lower = mid + 1
    return upper


@cache_kernel
def _zero_nacon_ncollision(enable_sleep: bool = False):
    _enable_sleep = bool(enable_sleep)

    @ek.kernel
    def zero_nacon_ncollision(
        skip_in: ek.array[ek.int32],
        nacon_out: ek.array[ek.int32],
        ncollision_out: ek.array[ek.int32],
    ):
        ncollision_out[0] = 0
        if ek.static(_enable_sleep):
            if skip_in[0] != 0:
                nacon_out[0] = 0
        else:
            nacon_out[0] = 0

    return zero_nacon_ncollision


@ek.func
def _add_geom_pair(
    geom_type: ek.array[ek.int32],
    nxn_pairid: ek.array[ek.vec2i],
    naconmax_in: int,
    geom1: int,
    geom2: int,
    worldid: int,
    nxnid: int,
    ncollision_out: ek.array[ek.int32],
    collision_pair_out: ek.array[ek.vec2i],
    collision_pairid_out: ek.array[ek.vec2i],
    collision_worldid_out: ek.array[ek.int32],
):
    pairid = ek.intrinsic.atomic_add(ncollision_out, 0, 1)
    if pairid >= naconmax_in:
        # Undo the reservation so ncollision remains the number of stored
        # entries.  An ordinary assignment here races with concurrent adds.
        ek.intrinsic.atomic_sub(ncollision_out, 0, 1)
        return
    if geom_type[geom1] > geom_type[geom2]:
        collision_pair_out[pairid] = ek.vec2i(geom2, geom1)
    else:
        collision_pair_out[pairid] = ek.vec2i(geom1, geom2)
    collision_pairid_out[pairid] = nxn_pairid[nxnid]
    collision_worldid_out[pairid] = worldid


def _nxn_broadphase(
    opt_broadphase_filter: int,
    ngeom_aabb: int,
    ngeom_rbound: int,
    ngeom_margin: int,
    ngeom_gap: int,
    enable_sleep: bool = False,
):
    """Warp-compatible NXN kernel builder."""
    return _nxn_broadphase_kernel


def _sap_project(opt_broadphase: int, enable_sleep: bool = False):
    return sap_project


def _sap_range(enable_sleep: bool = False):
    return sap_range


def _segmented_sort(tile_size: int):
    return segmented_sort


@ek.kernel(launch_bounds=(256, 4))
def _nxn_broadphase_kernel(
    opt_broadphase_filter: int,
    ngeom_aabb: int,
    ngeom_rbound: int,
    ngeom_margin: int,
    ngeom_gap: int,
    enable_sleep: int,
    geom_type: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    geom_aabb: ek.array3d[ek.vec3],
    geom_rbound: ek.array2d[ek.float32],
    geom_margin: ek.array2d[ek.float32],
    geom_gap: ek.array2d[ek.float32],
    geom_active: ek.array2d[bool],
    nxn_geom_pair: ek.array[ek.vec2i],
    nxn_pairid: ek.array[ek.vec2i],
    geom_xpos_in: ek.array2d[ek.vec3],
    geom_xmat_in: ek.array2d[ek.mat33],
    body_awake_in: ek.array2d[ek.int32],
    pair_count_in: int,
    collisionmax_in: int,
    skip_in: ek.array[ek.int32],
    ncollision_out: ek.array[ek.int32],
    collision_pair_out: ek.array[ek.vec2i],
    collision_pairid_out: ek.array[ek.vec2i],
    collision_worldid_out: ek.array[ek.int32],
):
    wid, elementid = ek.tid()

    if enable_sleep != 0 and skip_in[0] == 0:
        return

    geom = nxn_geom_pair[elementid]
    geom1 = geom[0]
    geom2 = geom[1]
    if not geom_active[wid % geom_active.shape[0], geom1] or not geom_active[wid % geom_active.shape[0], geom2]:
        return

    if enable_sleep != 0:
        s1 = body_awake_in[wid, geom_bodyid[geom1]]
        s2 = body_awake_in[wid, geom_bodyid[geom2]]
        if s1 == SleepState.ASLEEP and s2 == SleepState.ASLEEP:
            return
        if (s1 == SleepState.ASLEEP and s2 == SleepState.STATIC) or (s2 == SleepState.ASLEEP and s1 == SleepState.STATIC):
            return

    should_add = _broadphase_filter(
        opt_broadphase_filter,
        ngeom_aabb,
        ngeom_rbound,
        ngeom_margin,
        ngeom_gap,
        geom_aabb,
        geom_rbound,
        geom_margin,
        geom_gap,
        geom_xpos_in,
        geom_xmat_in,
        geom1,
        geom2,
        wid,
    )
    if should_add or nxn_pairid[elementid][1] >= 0:
        outid = ek.intrinsic.atomic_add(ncollision_out, 0, 1)
        if outid >= collisionmax_in:
            # Keep the counter bounded without racing with other producers.
            ek.intrinsic.atomic_sub(ncollision_out, 0, 1)
            return
        if geom_type[geom1] > geom_type[geom2]:
            collision_pair_out[outid] = ek.vec2i(geom2, geom1)
        else:
            collision_pair_out[outid] = ek.vec2i(geom1, geom2)
        collision_pairid_out[outid] = nxn_pairid[elementid]
        collision_worldid_out[outid] = wid


@ek.kernel
def _sap_broadphase(
    opt_broadphase_filter: int,
    ngeom_aabb: int,
    ngeom_rbound: int,
    ngeom_margin: int,
    ngeom_gap: int,
    enable_sleep: bool,
    ngeom: int,
    geom_type: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    geom_aabb: ek.array3d[ek.vec3],
    geom_rbound: ek.array2d[ek.float32],
    geom_margin: ek.array2d[ek.float32],
    geom_gap: ek.array2d[ek.float32],
    geom_active: ek.array2d[bool],
    nxn_pairid: ek.array[ek.vec2i],
    geom_xpos_in: ek.array2d[ek.vec3],
    geom_xmat_in: ek.array2d[ek.mat33],
    body_awake_in: ek.array2d[ek.int32],
    nworld_in: int,
    collisionmax_in: int,
    sort_index_in: ek.array2d[ek.int32],
    cumulative_sum_in: ek.array[ek.int32],
    nsweep_in: int,
    skip_in: ek.array[ek.int32],
    ncollision_out: ek.array[ek.int32],
    collision_pair_out: ek.array[ek.vec2i],
    collision_pairid_out: ek.array[ek.vec2i],
    collision_worldid_out: ek.array[ek.int32],
):
    worldgeomid = ek.tid()

    if enable_sleep and skip_in[0] == 0:
        return

    nworldgeom = nworld_in * ngeom
    nworkpackages = cumulative_sum_in[nworldgeom - 1]

    while worldgeomid < nworkpackages:
        i = _binary_search(cumulative_sum_in, worldgeomid, 0, nworldgeom)
        j = i + worldgeomid + 1
        if i > 0:
            j = j - cumulative_sum_in[i - 1]

        wid = i // ngeom
        i = i % ngeom
        j = j % ngeom

        geom1 = sort_index_in[wid, i]
        geom2 = sort_index_in[wid, j]
        worldgeomid = worldgeomid + nsweep_in
        if not geom_active[wid % geom_active.shape[0], geom1] or not geom_active[wid % geom_active.shape[0], geom2]:
            continue
        idx = _upper_tri_index(ngeom, geom1, geom2)
        if geom2 < geom1:
            idx = _upper_tri_index(ngeom, geom2, geom1)

        pairid = nxn_pairid[idx]
        if pairid[0] < -1 and pairid[1] < 0:
            continue

        if enable_sleep:
            s1 = body_awake_in[wid, geom_bodyid[geom1]]
            s2 = body_awake_in[wid, geom_bodyid[geom2]]
            if s1 == SleepState.ASLEEP and s2 == SleepState.ASLEEP:
                continue
            if (s1 == SleepState.ASLEEP and s2 == SleepState.STATIC) or (s2 == SleepState.ASLEEP and s1 == SleepState.STATIC):
                continue

        should_add = _broadphase_filter(
            opt_broadphase_filter,
            ngeom_aabb,
            ngeom_rbound,
            ngeom_margin,
            ngeom_gap,
            geom_aabb,
            geom_rbound,
            geom_margin,
            geom_gap,
            geom_xpos_in,
            geom_xmat_in,
            geom1,
            geom2,
            wid,
        )
        if should_add or pairid[1] >= 0:
            outid = ek.intrinsic.atomic_add(ncollision_out, 0, 1)
            if outid >= collisionmax_in:
                # Keep the counter bounded without racing with other producers.
                ek.intrinsic.atomic_sub(ncollision_out, 0, 1)
                continue
            if geom_type[geom1] > geom_type[geom2]:
                collision_pair_out[outid] = ek.vec2i(geom2, geom1)
            else:
                collision_pair_out[outid] = ek.vec2i(geom1, geom2)
            collision_pairid_out[outid] = nxn_pairid[idx]
            collision_worldid_out[outid] = wid


@ek.kernel
def sap_project(
    opt_broadphase: int,
    enable_sleep: bool,
    ngeom: int,
    geom_rbound: ek.array2d[ek.float32],
    geom_margin: ek.array2d[ek.float32],
    geom_gap: ek.array2d[ek.float32],
    geom_xpos_in: ek.array2d[ek.vec3],
    nworld_in: int,
    direction_in: ek.vec3,
    skip_in: ek.array[ek.int32],
    projection_lower_out: ek.array2d[ek.float32],
    projection_upper_out: ek.array2d[ek.float32],
    sort_index_out: ek.array2d[ek.int32],
    segmented_index_out: ek.array[ek.int32],
):
    wid, geomid = ek.tid()

    if enable_sleep and skip_in[0] == 0:
        return

    xpos = geom_xpos_in[wid, geomid]
    rbound = geom_rbound[wid % geom_rbound.shape[0], geomid]
    if rbound == 0.0:
        rbound = MJ_MAXVAL

    radius = rbound + geom_margin[wid % geom_margin.shape[0], geomid] + geom_gap[wid % geom_gap.shape[0], geomid]
    center = ek.math.dot(direction_in, xpos)
    sort_index_out[wid, geomid] = geomid
    if not ek.math.isnan(center):
        projection_lower_out[wid, geomid] = center - radius
        projection_upper_out[wid, geomid] = center + radius
    else:
        projection_lower_out[wid, geomid] = MJ_MAXVAL
        projection_upper_out[wid, geomid] = MJ_MAXVAL

    if opt_broadphase == 2 and geomid == 0:
        segmented_index_out[wid] = wid * ngeom
        if wid == nworld_in - 1:
            segmented_index_out[nworld_in] = nworld_in * ngeom


@ek.kernel
def sap_range(
    enable_sleep: int,
    ngeom: int,
    projection_lower_in: ek.array2d[ek.float32],
    projection_upper_in: ek.array2d[ek.float32],
    sort_index_in: ek.array2d[ek.int32],
    skip_in: ek.array[ek.int32],
    range_out: ek.array2d[ek.int32],
):
    wid, geomid = ek.tid()

    if enable_sleep != 0 and skip_in[0] == 0:
        range_out[wid, geomid] = 0
        return

    idx = sort_index_in[wid, geomid]
    upper = projection_upper_in[wid, idx]
    limit = _binary_search_float(projection_lower_in[wid], upper, geomid + 1, ngeom)
    max_limit = ngeom - 1
    if limit > max_limit:
        limit = max_limit
    range_out[wid, geomid] = limit - geomid


@ek.kernel
def _sap_prefix_sum_flat__local__kernel(
    range_in: ek.array2d[ek.int32],
    ngeom: int,
    cumulative_sum_out: ek.array[ek.int32],
):
    flat_id = ek.tid()
    total = ek.int32(0)
    i = ek.int32(0)
    while i <= flat_id:
        wid = i // ngeom
        geomid = i - wid * ngeom
        total += range_in[wid, geomid]
        i += 1
    cumulative_sum_out[flat_id] = total


@ek.kernel
def _sap_sort_scalar__local__kernel(
    projection_lower_in: ek.array2d[ek.float32],
    sort_index_in: ek.array2d[ek.int32],
    ngeom: int,
    projection_lower_out: ek.array2d[ek.float32],
    sort_index_out: ek.array2d[ek.int32],
):
    wid = ek.tid()

    for geomid in range(ngeom):
        projection_lower_out[wid, geomid] = projection_lower_in[wid, geomid]
        sort_index_out[wid, geomid] = sort_index_in[wid, geomid]

    for geomid in range(1, ngeom):
        key = projection_lower_out[wid, geomid]
        value = sort_index_out[wid, geomid]
        scan = geomid - 1
        for scan_rev in range(geomid):
            scan = geomid - 1 - scan_rev
            scan_key = projection_lower_out[wid, scan]
            if scan_key <= key:
                break
            projection_lower_out[wid, scan + 1] = scan_key
            sort_index_out[wid, scan + 1] = sort_index_out[wid, scan]
        projection_lower_out[wid, scan + 1] = key
        sort_index_out[wid, scan + 1] = value


@ek.kernel
def segmented_sort(
    projection_lower_in: ek.array2d[ek.float32],
    sort_index_in: ek.array2d[ek.int32],
    projection_lower_out: ek.array2d[ek.float32],
    sort_index_out: ek.array2d[ek.int32],
):
    wid = ek.tid()
    keys = ek.tile.load(projection_lower_in, shape=(7,), offset=(wid, 0))
    values = ek.tile.load(sort_index_in, shape=(7,), offset=(wid, 0))
    sorted_keys = ek.tile.sort(keys)
    sorted_values = ek.tile.sort_by_key(keys, values)
    ek.tile.store(projection_lower_out, sorted_keys, offset=(wid, 0))
    ek.tile.store(sort_index_out, sorted_values, offset=(wid, 0))


def _assert_sequence(name: str, actual: list, expected: list) -> None:
    if actual != expected:
        raise AssertionError(f"{name} expected {expected}, got {actual}")






def _sap_broadphase_pipeline(
    m: Model,
    d: Data,
    ctx,
    skip: ek.array[ek.int32],
    enable_sleep: int,
    candidate_capacity: int,
    broadphase: int,
    projection_lower: ek.array2d[ek.float32],
    projection_upper: ek.array2d[ek.float32],
    sort_index: ek.array2d[ek.int32],
    range_: ek.array2d[ek.int32],
    cumulative_sum: ek.array[ek.int32],
    segmented_index: ek.array[ek.int32],
) -> None:
    ngeom = int(m.ngeom)
    device = _runtime_device(d)
    nworld = int(d.nworld)
    nworldgeom = nworld * ngeom
    direction = ek.vec3(0.6012657421510903, 0.7891929454687435, 0.12511595476943493)

    ek.launch(
        sap_project,
        args=[
            broadphase,
            enable_sleep,
            ngeom,
            m.geom_rbound,
            m.geom_margin,
            m.geom_gap,
            d.geom_xpos,
            nworld,
            direction,
            skip,
            projection_lower,
            projection_upper,
            sort_index,
            segmented_index,
        ],
        device=device,
        dim=(nworld, ngeom),
    )

    ek.launch(
        _sap_sort_scalar__local__kernel,
        args=[projection_lower, sort_index, ngeom, projection_lower, sort_index],
        device=device,
        dim=nworld,
    )

    ek.launch(
        sap_range,
        args=[enable_sleep, ngeom, projection_lower, projection_upper, sort_index, skip, range_],
        device=device,
        dim=(nworld, ngeom),
    )
    ek.launch(
        _sap_prefix_sum_flat__local__kernel,
        args=[range_, ngeom, cumulative_sum],
        device=device,
        dim=nworldgeom,
    )
    nsweep = 5 * nworldgeom
    ek.launch(
        _sap_broadphase,
        args=[
            int(m.opt.broadphase_filter),
            int(m.geom_aabb.shape[0]),
            int(m.geom_rbound.shape[0]),
            int(m.geom_margin.shape[0]),
            int(m.geom_gap.shape[0]),
            enable_sleep,
            ngeom,
            m.geom_type,
            m.geom_bodyid,
            m.geom_aabb,
            m.geom_rbound,
            m.geom_margin,
            m.geom_gap,
            m.geom_active if m.geom_active is not None else ek.ones((1, ngeom), dtype=bool, device=device),
            m.nxn_pairid,
            d.geom_xpos,
            d.geom_xmat,
            d.body_awake,
            nworld,
            candidate_capacity,
            sort_index,
            cumulative_sum,
            nsweep,
            skip,
            d.ncollision,
            ctx.collision_pair,
            ctx.collision_pairid,
            ctx.collision_worldid,
        ],
        device=device,
        dim=nsweep,
    )


def _sap_tile_broadphase(
    m: Model,
    d: Data,
    ctx,
    skip: ek.array[ek.int32],
    enable_sleep: int,
    candidate_capacity: int,
) -> None:
    projection_lower, projection_upper, sort_index, range_, segmented_index, cumulative_sum = _sap_scratch(
        m, d, int(BroadphaseType.SAP_TILE)
    )
    _sap_broadphase_pipeline(
        m,
        d,
        ctx,
        skip,
        enable_sleep,
        candidate_capacity,
        int(BroadphaseType.SAP_TILE),
        projection_lower,
        projection_upper,
        sort_index,
        range_,
        segmented_index,
        cumulative_sum,
    )


def _sap_segmented_broadphase(
    m: Model,
    d: Data,
    ctx,
    skip: ek.array[ek.int32],
    enable_sleep: int,
    candidate_capacity: int,
) -> None:
    projection_lower, projection_upper, sort_index, range_, segmented_index, cumulative_sum = _sap_scratch(
        m, d, int(BroadphaseType.SAP_SEGMENTED)
    )
    _sap_broadphase_pipeline(
        m,
        d,
        ctx,
        skip,
        enable_sleep,
        candidate_capacity,
        int(BroadphaseType.SAP_SEGMENTED),
        projection_lower,
        projection_upper,
        sort_index,
        range_,
        segmented_index,
        cumulative_sum,
    )


def nxn_broadphase(m: Model, d: Data, ctx: CollisionContext, skip: ek.EkArray | None = None) -> None:
    """Run broadphase collision detection using a brute-force N-squared approach."""

    stage = "collision_driver.nxn_broadphase"
    if _collision_disabled_or_empty(m, d):
        _zero_broadphase_ncollision(d, stage)
        return

    pair_count = _pair_count(getattr(m, "nxn_geom_pair_filtered", None))
    if pair_count == 0:
        _zero_broadphase_ncollision(d, stage)
        return

    _require_formal_ektro_data(d, stage)
    if pair_count < 0:
        pair_count = int(m.nxn_geom_pair_filtered.shape[0])

    device = _runtime_device(d)
    if skip is None:
        skip_key = (id(d), device)
        cached_skip = _COLLISION_SKIP_CACHE.get(skip_key)
        if cached_skip is not None and cached_skip[0]() is d:
            skip_in = cached_skip[1]
        else:
            skip_in = _collision_skip_array(None, device)
            _COLLISION_SKIP_CACHE[skip_key] = (
                weakref.ref(
                    d,
                    lambda ref, key=skip_key, cache=_COLLISION_SKIP_CACHE: cache.pop(key, None),
                ),
                skip_in,
            )
    else:
        skip_in = _collision_skip_array(skip, device)
    candidate_capacity = _ctx_collision_capacity(ctx, stage)
    ek.launch(
        _zero_nacon_ncollision(False),
        args=[skip_in, d.nacon, d.ncollision],
        device=device,
        dim=1,
    )
    if pair_count <= 0 or candidate_capacity <= 0:
        return

    enable_sleep = 0
    ek.launch(
        _nxn_broadphase_kernel,
        args=[
            int(m.opt.broadphase_filter),
            int(m.geom_aabb.shape[0]),
            int(m.geom_rbound.shape[0]),
            int(m.geom_margin.shape[0]),
            int(m.geom_gap.shape[0]),
            enable_sleep,
            m.geom_type,
            m.geom_bodyid,
            m.geom_aabb,
            m.geom_rbound,
            m.geom_margin,
            m.geom_gap,
            m.geom_active if m.geom_active is not None else ek.ones((1, int(m.ngeom)), dtype=bool, device=device),
            m.nxn_geom_pair_filtered,
            m.nxn_pairid_filtered,
            d.geom_xpos,
            d.geom_xmat,
            d.body_awake,
            pair_count,
            candidate_capacity,
            skip_in,
            d.ncollision,
            ctx.collision_pair,
            ctx.collision_pairid,
            ctx.collision_worldid,
        ],
        device=device,
        dim=(int(d.nworld), pair_count),
    )


def sap_broadphase(m: Model, d: Data, ctx: CollisionContext, skip: ek.EkArray | None = None) -> None:
    """Run broadphase collision detection using a sweep-and-prune (SAP) algorithm."""

    stage = "collision_driver.sap_broadphase"
    if _collision_disabled_or_empty(m, d):
        _zero_broadphase_ncollision(d, stage)
        return

    if int(m.ngeom) <= 0 or int(d.nworld) <= 0:
        _zero_broadphase_ncollision(d, stage)
        return

    _require_formal_ektro_data(d, stage)
    broadphase = int(m.opt.broadphase)
    if broadphase not in (int(BroadphaseType.SAP_TILE), int(BroadphaseType.SAP_SEGMENTED)):
        raise NotImplementedError(
            f"{stage} requires SAP_TILE or SAP_SEGMENTED formal broadphase; got {broadphase}"
        )

    device = _runtime_device(d)
    if skip is None:
        skip_key = (id(d), device)
        cached_skip = _COLLISION_SKIP_CACHE.get(skip_key)
        if cached_skip is not None and cached_skip[0]() is d:
            skip_in = cached_skip[1]
        else:
            skip_in = _collision_skip_array(None, device)
            _COLLISION_SKIP_CACHE[skip_key] = (
                weakref.ref(
                    d,
                    lambda ref, key=skip_key, cache=_COLLISION_SKIP_CACHE: cache.pop(key, None),
                ),
                skip_in,
            )
    else:
        skip_in = _collision_skip_array(skip, device)
    candidate_capacity = _ctx_collision_capacity(ctx, stage)
    ek.launch(
        _zero_nacon_ncollision(False),
        args=[skip_in, d.nacon, d.ncollision],
        device=device,
        dim=1,
    )
    if candidate_capacity <= 0:
        return

    if broadphase == int(BroadphaseType.SAP_TILE):
        _sap_tile_broadphase(m, d, ctx, skip_in, 0, candidate_capacity)
    else:
        _sap_segmented_broadphase(m, d, ctx, skip_in, 0, candidate_capacity)


def _narrowphase(m: Model, d: Data, ctx: CollisionContext) -> None:
    """Run the narrowphase stages in the same order as MuJoCo-Warp."""

    convex_pairs, primitive_pairs = _collision_pair_groups(m)
    convex_narrowphase(m, d, ctx, convex_pairs)
    primitive_narrowphase(m, d, ctx, primitive_pairs)
    if m.has_sdf_geom:
        narrowphase = m.callback.sdf_narrowphase or sdf_narrowphase
        narrowphase(m, d, ctx)


def collision(m: Model, d: Data, skip: ek.EkArray | None = None) -> None:
    """Run the full collision detection pipeline."""

    if _collision_disabled_or_empty(m, d):
        _zero_collision_disabled_nacon(d)
        return

    _require_formal_ektro_data(d, "collision_driver.collision")
    broadphase, pair_source = _collision_broadphase_pair_source(m)
    device = _runtime_device(d)
    if skip is None:
        skip_key = (id(d), device)
        cached_skip = _COLLISION_SKIP_CACHE.get(skip_key)
        if cached_skip is not None and cached_skip[0]() is d:
            skip_in = cached_skip[1]
        else:
            skip_in = _collision_skip_array(None, device)
            _COLLISION_SKIP_CACHE[skip_key] = (
                weakref.ref(
                    d,
                    lambda ref, key=skip_key, cache=_COLLISION_SKIP_CACHE: cache.pop(key, None),
                ),
                skip_in,
            )
    else:
        skip_in = _collision_skip_array(skip, device)

    context_key = (id(d), device, int(d.naconmax))
    pair_count = int(getattr(pair_source, "shape", (0,))[0])
    ctx = None
    if pair_count > 0 or int(m.nflex) > 0:
        cached_context = _COLLISION_CONTEXT_CACHE.get(context_key)
        if cached_context is not None and cached_context[0]() is d:
            ctx = cached_context[1]
        else:
            ctx = create_collision_context(int(d.naconmax), device=device)
            _COLLISION_CONTEXT_CACHE[context_key] = (
                weakref.ref(
                    d,
                    lambda ref, key=context_key, cache=_COLLISION_CONTEXT_CACHE: cache.pop(key, None),
                ),
                ctx,
            )
    if pair_count <= 0:
        ek.launch(
            _zero_nacon_ncollision(False),
            args=[skip_in, d.nacon, d.ncollision],
            device=device,
            dim=1,
        )
        if int(m.nflex) > 0:
            flex_collision(m, d, ctx)
        if m.callback.contactfilter:
            m.callback.contactfilter(m, d)
        return

    if broadphase in (int(BroadphaseType.SAP_TILE), int(BroadphaseType.SAP_SEGMENTED)):
        sap_broadphase(m, d, ctx, skip_in)
    else:
        # Keep the NXN path identical to the standalone broadphase helper so
        # its output capacity is bounded by the CollisionContext arrays.
        nxn_broadphase(m, d, ctx, skip_in)
    _narrowphase(m, d, ctx)
    if int(m.nflex) > 0:
        flex_collision(m, d, ctx)
    if m.callback.contactfilter:
        m.callback.contactfilter(m, d)
