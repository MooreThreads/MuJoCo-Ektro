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

from collections.abc import Callable
from dataclasses import dataclass
import weakref

import ektro as ek
from mujoco_ektro._src.collision_core import Geom
from mujoco_ektro._src.collision_core import CollisionContext
from mujoco_ektro._src.collision_core import contact_params
from mujoco_ektro._src.collision_core import geom_collision_pair
from mujoco_ektro._src.collision_core import write_contact
from mujoco_ektro._src.collision_gjk import FLOAT_MAX
from mujoco_ektro._src.warp_util import cache_kernel
from mujoco_ektro._src.collision_gjk import GJK_UNSUPPORTED_HFIELD_INFLATE
from mujoco_ektro._src.collision_gjk import GJK_UNSUPPORTED_SUPPORT
from mujoco_ektro._src.collision_gjk import _face_pack
from mujoco_ektro._src.collision_gjk import _mat43_get_row
from mujoco_ektro._src.collision_gjk import _mat43_set_row
from mujoco_ektro._src.collision_gjk import _support_rotate
from mujoco_ektro._src.collision_gjk import _support_rotate_inv
from mujoco_ektro._src.collision_gjk import _collision_gjk_builder
from mujoco_ektro._src.collision_gjk import _collision_epa_builder
from mujoco_ektro._src.collision_gjk import ccd
from mujoco_ektro._src.collision_gjk import epa_phase
from mujoco_ektro._src.collision_gjk import gjk_phase
from mujoco_ektro._src.collision_gjk import support
from mujoco_ektro._src.collision_gjk import multicontact
from mujoco_ektro._src.math import make_frame
from mujoco_ektro._src.types import Data
from mujoco_ektro._src.types import DisableBit
from mujoco_ektro._src.types import GeomType
from mujoco_ektro._src.types import MJ_MAX_EPAFACES
from mujoco_ektro._src.types import MJ_MAX_EPAHORIZON
from mujoco_ektro._src.types import MJ_MAXCONPAIR
from mujoco_ektro._src.types import MJ_MAXVAL
from mujoco_ektro._src.types import Model
from mujoco_ektro._src.types import mat43
from mujoco_ektro._src.types import mat63
from mujoco_ektro._src.types import vec5


HFIELD_CCD_LANES_PER_WORLD = 4
# The hfield CCD lanes each own one convex scratch slot.  Cap the scratch with a
# byte budget instead of a small fixed lane count: the compact launch needs
# enough lanes to cover the candidate list in few rounds, and the per-slot size
# depends on the runtime ccd iterations and mesh dimensions.
HFIELD_CCD_SCRATCH_BUDGET_BYTES = 1 << 30

REFERENCE_CONVEX_PAIR_ORDER = (
    (GeomType.HFIELD, GeomType.SPHERE),
    (GeomType.HFIELD, GeomType.CAPSULE),
    (GeomType.HFIELD, GeomType.ELLIPSOID),
    (GeomType.HFIELD, GeomType.CYLINDER),
    (GeomType.HFIELD, GeomType.BOX),
    (GeomType.HFIELD, GeomType.MESH),
    (GeomType.SPHERE, GeomType.ELLIPSOID),
    (GeomType.SPHERE, GeomType.MESH),
    (GeomType.CAPSULE, GeomType.ELLIPSOID),
    (GeomType.CAPSULE, GeomType.CYLINDER),
    (GeomType.CAPSULE, GeomType.MESH),
    (GeomType.ELLIPSOID, GeomType.ELLIPSOID),
    (GeomType.ELLIPSOID, GeomType.CYLINDER),
    (GeomType.ELLIPSOID, GeomType.BOX),
    (GeomType.ELLIPSOID, GeomType.MESH),
    (GeomType.CYLINDER, GeomType.CYLINDER),
    (GeomType.CYLINDER, GeomType.BOX),
    (GeomType.CYLINDER, GeomType.MESH),
    (GeomType.BOX, GeomType.BOX),
    (GeomType.BOX, GeomType.MESH),
    (GeomType.MESH, GeomType.MESH),
)









def _runtime_device(d: Data) -> str:
    return str(getattr(d.qpos, "device", "cpu"))


@ek.func
def _neg_mat33(value: ek.mat33) -> ek.mat33:
    return ek.mat33(
        -value[0, 0],
        -value[0, 1],
        -value[0, 2],
        -value[1, 0],
        -value[1, 1],
        -value[1, 2],
        -value[2, 0],
        -value[2, 1],
        -value[2, 2],
    )


@ek.func
def _hfield_prism(
    hfield_data: ek.array[ek.float32],
    adr: int,
    ncol: int,
    row: int,
    col: int,
    triangle: int,
    dx: float,
    dy: float,
    size: ek.vec4,
    margin: float,
) -> mat63:
    left = col - 1
    upper = row + 1
    row0 = upper
    col0 = left
    row1 = row
    col1 = left
    row2 = upper
    col2 = col
    if triangle != 0:
        row0 = row
        col0 = left
        row1 = upper
        col1 = col
        row2 = row
        col2 = col

    x0 = dx * ek.float32(col0) - size[0]
    y0 = dy * ek.float32(row0) - size[1]
    x1 = dx * ek.float32(col1) - size[0]
    y1 = dy * ek.float32(row1) - size[1]
    x2 = dx * ek.float32(col2) - size[0]
    y2 = dy * ek.float32(row2) - size[1]
    z0 = hfield_data[adr + row0 * ncol + col0] * size[2] + margin
    z1 = hfield_data[adr + row1 * ncol + col1] * size[2] + margin
    z2 = hfield_data[adr + row2 * ncol + col2] * size[2] + margin

    prism = mat63()
    prism[0, 0] = x0
    prism[0, 1] = y0
    prism[0, 2] = -size[3]
    prism[1, 0] = x1
    prism[1, 1] = y1
    prism[1, 2] = -size[3]
    prism[2, 0] = x2
    prism[2, 1] = y2
    prism[2, 2] = -size[3]
    prism[3, 0] = x0
    prism[3, 1] = y0
    prism[3, 2] = z0
    prism[4, 0] = x1
    prism[4, 1] = y1
    prism[4, 2] = z1
    prism[5, 0] = x2
    prism[5, 1] = y2
    prism[5, 2] = z2
    return prism


@ek.func
def _hfield_filter(
    geom_type: ek.array[ek.int32],
    geom_dataid: ek.array2d[ek.int32],
    geom_size: ek.array2d[ek.vec3],
    geom_rbound: ek.array2d[ek.float32],
    geom_margin: ek.array2d[ek.float32],
    mesh_vertadr: ek.array[ek.int32],
    mesh_vertnum: ek.array[ek.int32],
    mesh_graphadr: ek.array[ek.int32],
    mesh_vert: ek.array[ek.vec3],
    mesh_graph: ek.array[ek.int32],
    hfield_size: ek.array[ek.vec4],
    geom_xpos_in: ek.array2d[ek.vec3],
    geom_xmat_in: ek.array2d[ek.mat33],
    worldid: int,
    g1: int,
    g2: int,
) -> tuple[bool, ek.float32, ek.float32, ek.float32, ek.float32, ek.float32, ek.float32]:
    dataid_setid = worldid % geom_dataid.shape[0]
    hfdataid = geom_dataid[dataid_setid, g1]
    size1 = hfield_size[hfdataid]
    rbound_id = worldid % geom_rbound.shape[0]
    margin_id = worldid % geom_margin.shape[0]
    size_id = worldid % geom_size.shape[0]
    pos1 = geom_xpos_in[worldid, g1]
    mat1 = geom_xmat_in[worldid, g1]
    pos = _support_rotate_inv(mat1, geom_xpos_in[worldid, g2] - pos1)
    r2 = geom_rbound[rbound_id, g2]
    margin = geom_margin[margin_id, g1] + geom_margin[margin_id, g2]

    if size1[0] < pos[0] - r2 - margin or -size1[0] > pos[0] + r2 + margin:
        return True, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL
    if size1[1] < pos[1] - r2 - margin or -size1[1] > pos[1] + r2 + margin:
        return True, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL
    if size1[2] < pos[2] - r2 - margin:
        return True, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL
    if -size1[3] > pos[2] + r2 + margin:
        return True, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL

    geom2 = Geom()
    geom2.pos = pos
    geom2.rot = ek.math.transpose(mat1) @ geom_xmat_in[worldid, g2]
    geom2.size = geom_size[size_id, g2]
    geom2.margin = 0.0
    geom2.index = -1

    geomtype2 = geom_type[g2]
    if geomtype2 == GeomType.MESH:
        dataid = geom_dataid[dataid_setid, g2]
        geom2.vertadr = mesh_vertadr[dataid]
        geom2.vertnum = mesh_vertnum[dataid]
        geom2.graphadr = mesh_graphadr[dataid]
        geom2.vert = mesh_vert
        geom2.graph = mesh_graph

    xmax = support(geom2, geomtype2, ek.vec3(1.0, 0.0, 0.0)).point[0]
    xmin = support(geom2, geomtype2, ek.vec3(-1.0, 0.0, 0.0)).point[0]
    ymax = support(geom2, geomtype2, ek.vec3(0.0, 1.0, 0.0)).point[1]
    ymin = support(geom2, geomtype2, ek.vec3(0.0, -1.0, 0.0)).point[1]
    zmax = support(geom2, geomtype2, ek.vec3(0.0, 0.0, 1.0)).point[2]
    zmin = support(geom2, geomtype2, ek.vec3(0.0, 0.0, -1.0)).point[2]

    if xmin - margin > size1[0] or xmax + margin < -size1[0]:
        return True, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL
    if ymin - margin > size1[1] or ymax + margin < -size1[1]:
        return True, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL
    if zmin - margin > size1[2] or zmax + margin < -size1[3]:
        return True, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL
    return False, xmin, xmax, ymin, ymax, zmin, zmax


@ek.func
def _hfield_cached_vec3(values: ek.intrinsic.local_array[ek.float32], index: int) -> ek.vec3:
    return ek.vec3(values[3 * index], values[3 * index + 1], values[3 * index + 2])


@ek.func
def _hfield_furthest_point(
    positions: ek.intrinsic.local_array[ek.float32],
    count: int,
    excluded: int,
    origin: ek.vec3,
) -> tuple[ek.int32, ek.float32]:
    selected = ek.int32(-1)
    score = ek.float32(-MJ_MAXVAL)
    for i in range(count):
        if i != excluded:
            delta = _hfield_cached_vec3(positions, i) - origin
            candidate = ek.math.sqrt(ek.math.dot(delta, delta))
            if candidate > score:
                selected = i
                score = candidate
    return selected, score


@ek.func
def _hfield_furthest_line(
    positions: ek.intrinsic.local_array[ek.float32],
    count: int,
    excluded0: int,
    excluded1: int,
    origin: ek.vec3,
    line_normal: ek.vec3,
) -> tuple[ek.int32, ek.float32]:
    selected = ek.int32(-1)
    score = ek.float32(-MJ_MAXVAL)
    for i in range(count):
        if i != excluded0 and i != excluded1:
            candidate = ek.math.abs(ek.math.dot(_hfield_cached_vec3(positions, i) - origin, line_normal))
            if candidate > score:
                selected = i
                score = candidate
    return selected, score


@ek.func
def _hfield_furthest_triangle(
    positions: ek.intrinsic.local_array[ek.float32],
    count: int,
    excluded0: int,
    excluded1: int,
    excluded2: int,
    min_pos: ek.vec3,
    pos1: ek.vec3,
    vec_min2: ek.vec3,
    vec_12: ek.vec3,
) -> tuple[ek.int32, ek.float32]:
    selected = ek.int32(-1)
    score = ek.float32(-MJ_MAXVAL)
    for i in range(count):
        if i != excluded0 and i != excluded1 and i != excluded2:
            position = _hfield_cached_vec3(positions, i)
            candidate = ek.math.abs(ek.math.dot(position - min_pos, vec_min2))
            candidate = candidate + ek.math.abs(ek.math.dot(pos1 - position, vec_12))
            if candidate > score:
                selected = i
                score = candidate
    return selected, score


@ek.func
def _vec3_axis(value: ek.vec3, axis: int) -> ek.float32:
    if axis == 0:
        return value[0]
    if axis == 1:
        return value[1]
    return value[2]


@ek.func
def _box_mesh_patch_axis(local_normal: ek.vec3) -> ek.int32:
    ax = ek.math.abs(local_normal[0])
    ay = ek.math.abs(local_normal[1])
    az = ek.math.abs(local_normal[2])
    axis = ek.int32(0)
    best = ax
    if ay > best:
        axis = 1
        best = ay
    if az > best:
        axis = 2
    return axis


@ek.func
def _box_mesh_patch_sign(local_normal: ek.vec3, axis: int) -> ek.float32:
    value = _vec3_axis(local_normal, axis)
    if value < 0.0:
        return -1.0
    return 1.0


@ek.func
def _box_mesh_patch_face_delta(local_point: ek.vec3, size: ek.vec3, axis: int, sign: float) -> ek.float32:
    return sign * _vec3_axis(local_point, axis) - _vec3_axis(size, axis)


@ek.func
def _box_mesh_patch_project(local_point: ek.vec3, size: ek.vec3, axis: int, sign: float) -> ek.vec3:
    if axis == 0:
        return ek.vec3(sign * size[0], local_point[1], local_point[2])
    if axis == 1:
        return ek.vec3(local_point[0], sign * size[1], local_point[2])
    return ek.vec3(local_point[0], local_point[1], sign * size[2])


@ek.func
def _box_mesh_patch_tangent_inside(local_point: ek.vec3, size: ek.vec3, axis: int, slop: float) -> bool:
    if axis == 0:
        return ek.math.abs(local_point[1]) <= size[1] + slop and ek.math.abs(local_point[2]) <= size[2] + slop
    if axis == 1:
        return ek.math.abs(local_point[0]) <= size[0] + slop and ek.math.abs(local_point[2]) <= size[2] + slop
    return ek.math.abs(local_point[0]) <= size[0] + slop and ek.math.abs(local_point[1]) <= size[1] + slop


@ek.func
def _box_mesh_patch_tangent0(local_point: ek.vec3, axis: int) -> ek.float32:
    if axis == 0:
        return local_point[1]
    return local_point[0]


@ek.func
def _box_mesh_patch_tangent1(local_point: ek.vec3, axis: int) -> ek.float32:
    if axis == 2:
        return local_point[1]
    return local_point[2]


@ek.func
def _box_mesh_patch_quadrant(local_point: ek.vec3, axis: int) -> ek.int32:
    t0 = _box_mesh_patch_tangent0(local_point, axis)
    t1 = _box_mesh_patch_tangent1(local_point, axis)
    quadrant = ek.int32(0)
    if t0 >= 0.0:
        quadrant = quadrant + 1
    if t1 >= 0.0:
        quadrant = quadrant + 2
    return quadrant


@ek.func
def _box_mesh_patch_score(local_point: ek.vec3, axis: int) -> ek.float32:
    return ek.math.abs(_box_mesh_patch_tangent0(local_point, axis)) + ek.math.abs(
        _box_mesh_patch_tangent1(local_point, axis)
    )


@ek.func
def _box_mesh_patch_distinct(pos: ek.vec3, p0: ek.vec3, p1: ek.vec3, p2: ek.vec3, p3: ek.vec3, count: int) -> bool:
    eps2 = ek.float32(1.0e-10)
    if count > 0 and ek.math.dot(pos - p0, pos - p0) <= eps2:
        return False
    if count > 1 and ek.math.dot(pos - p1, pos - p1) <= eps2:
        return False
    if count > 2 and ek.math.dot(pos - p2, pos - p2) <= eps2:
        return False
    if count > 3 and ek.math.dot(pos - p3, pos - p3) <= eps2:
        return False
    return True


@ek.func
def _convex_pair_supported(geomtype1: int, geomtype2: int) -> bool:
    convex1 = (
        geomtype1 == GeomType.SPHERE
        or geomtype1 == GeomType.CAPSULE
        or geomtype1 == GeomType.ELLIPSOID
        or geomtype1 == GeomType.CYLINDER
        or geomtype1 == GeomType.BOX
        or geomtype1 == GeomType.MESH
    )
    convex2 = (
        geomtype2 == GeomType.SPHERE
        or geomtype2 == GeomType.CAPSULE
        or geomtype2 == GeomType.ELLIPSOID
        or geomtype2 == GeomType.CYLINDER
        or geomtype2 == GeomType.BOX
        or geomtype2 == GeomType.MESH
    )
    return convex1 and convex2


def _convex_pair_supported_host(geomtype1: int, geomtype2: int) -> bool:
    convex_types = {
        GeomType.SPHERE,
        GeomType.CAPSULE,
        GeomType.ELLIPSOID,
        GeomType.CYLINDER,
        GeomType.BOX,
        GeomType.MESH,
    }
    return geomtype1 in convex_types and geomtype2 in convex_types


def _hfield_pair_supported_host(geomtype1: int, geomtype2: int) -> bool:
    return geomtype1 == GeomType.HFIELD and geomtype2 in {
        GeomType.SPHERE,
        GeomType.CAPSULE,
        GeomType.ELLIPSOID,
        GeomType.CYLINDER,
        GeomType.BOX,
        GeomType.MESH,
    }


def _convex_mesh_pair_supported_host(geomtype1: int, geomtype2: int) -> bool:
    mesh1 = geomtype1 == GeomType.MESH
    mesh2 = geomtype2 == GeomType.MESH
    convex1 = geomtype1 in {
        GeomType.SPHERE,
        GeomType.CAPSULE,
        GeomType.ELLIPSOID,
        GeomType.CYLINDER,
        GeomType.BOX,
        GeomType.MESH,
    }
    convex2 = geomtype2 in {
        GeomType.SPHERE,
        GeomType.CAPSULE,
        GeomType.ELLIPSOID,
        GeomType.CYLINDER,
        GeomType.BOX,
        GeomType.MESH,
    }
    return (mesh1 and convex2) or (mesh2 and convex1)


def _geom_pair_type_index(geomtype1: int, geomtype2: int) -> int:
    if geomtype2 < geomtype1:
        geomtype1, geomtype2 = geomtype2, geomtype1
    geom_type_count = len(GeomType)
    return (geomtype1 * (2 * geom_type_count - geomtype1 - 1)) // 2 + geomtype2


def _model_geom_pair_count(m: Model, geomtype1: int, geomtype2: int) -> int:
    geom_type_count = len(GeomType)
    expected_count = geom_type_count * (geom_type_count + 1) // 2
    if len(m.geom_pair_type_count) != expected_count:
        raise ValueError("Model.geom_pair_type_count does not satisfy the collision contract")
    return int(m.geom_pair_type_count[_geom_pair_type_index(geomtype1, geomtype2)])


def _multiccd_scratch_dimensions(m: Model) -> tuple[int, int]:
    """Return polygon and per-vertex scratch widths required by the model."""
    nboxbox = _model_geom_pair_count(m, GeomType.BOX, GeomType.BOX)
    nboxmesh = _model_geom_pair_count(m, GeomType.BOX, GeomType.MESH)
    nmeshmesh = _model_geom_pair_count(m, GeomType.MESH, GeomType.MESH)

    polygon_count = 4 if nboxbox > 0 else 0
    mesh_degree = 3 if nboxbox > 0 else 0
    use_multiccd = (int(getattr(m.opt, "disableflags", 0)) & int(DisableBit.MULTICCD)) == 0
    if use_multiccd and nboxmesh + nmeshmesh > 0:
        polygon_count = max(int(getattr(m, "nmaxpolygon", 0)), 4 if nboxmesh else polygon_count)
        mesh_degree = max(int(getattr(m, "nmaxmeshdeg", 0)), 3)

    # Keep a non-empty payload for inactive static branches so generated code
    # never has to index a zero-width array.  Pad the per-vertex capacity to a
    # four-element boundary; this is an over-allocation and does not change
    # model metadata.
    mesh_degree = max(1, mesh_degree)
    mesh_degree = ((mesh_degree + 3) // 4) * 4
    return max(1, polygon_count), mesh_degree


def _has_active_convex_pair(m: Model, pair_filter: Callable[[int, int], bool]) -> bool:
    for geomtype1, geomtype2 in REFERENCE_CONVEX_PAIR_ORDER:
        if pair_filter(geomtype1, geomtype2) and _model_geom_pair_count(m, geomtype1, geomtype2) > 0:
            return True
    return False


def _pair_in_collision_table(
    collision_table: tuple[tuple[int, int], ...],
    geomtype1: int,
    geomtype2: int,
) -> bool:
    for type1, type2 in collision_table:
        if type1 == geomtype1 and type2 == geomtype2:
            return True
    return False


def _has_active_collision_pair(
    m: Model,
    collision_table: tuple[tuple[int, int], ...],
    pair_filter: Callable[[int, int], bool],
) -> bool:
    for geomtype1, geomtype2 in REFERENCE_CONVEX_PAIR_ORDER:
        if pair_filter(geomtype1, geomtype2) and _pair_in_collision_table(
            collision_table, geomtype1, geomtype2
        ):
            if _model_geom_pair_count(m, geomtype1, geomtype2) > 0:
                return True
    return False


@cache_kernel
def ccd_hfield_kernel_builder(geomtype1: int, geomtype2: int, gjk_iterations: int, epa_iterations: int):
    """Build the heightfield CCD kernel for one static geometry pair.

    Mirrors Warp's ``ccd_hfield_kernel_builder(geomtype1, geomtype2,
    gjk_iterations, epa_iterations, geomgeomid)``: the pair filter and both
    iteration counts become compile-time constants, so the GJK/EPA loops lose
    their runtime bounds and the ground-geometry branches fold.
    """
    GEOMTYPE1 = ek.static(int(geomtype1))
    GEOMTYPE2 = ek.static(int(geomtype2))
    GJK_ITERATIONS = ek.static(max(1, int(gjk_iterations)))
    EPA_ITERATIONS = ek.static(max(1, int(epa_iterations)))

    @ek.kernel
    def ccd_hfield_kernel(
        opt_ccd_tolerance: ek.array[ek.float32],
        geom_type: ek.array[ek.int32],
        geom_condim: ek.array[ek.int32],
        geom_dataid: ek.array2d[ek.int32],
        geom_priority: ek.array[ek.int32],
        geom_solmix: ek.array2d[ek.float32],
        geom_solref: ek.array2d[ek.vec2],
        geom_solimp: ek.array2d[vec5],
        geom_size: ek.array2d[ek.vec3],
        geom_rbound: ek.array2d[ek.float32],
        geom_friction: ek.array2d[ek.vec3],
        geom_margin: ek.array2d[ek.float32],
        geom_gap: ek.array2d[ek.float32],
        mesh_vertadr: ek.array[ek.int32],
        mesh_vertnum: ek.array[ek.int32],
        mesh_graphadr: ek.array[ek.int32],
        mesh_vert: ek.array[ek.vec3],
        mesh_graph: ek.array[ek.int32],
        mesh_polynum: ek.array[ek.int32],
        mesh_polyadr: ek.array[ek.int32],
        mesh_polynormal: ek.array[ek.vec3],
        mesh_polyvertadr: ek.array[ek.int32],
        mesh_polyvertnum: ek.array[ek.int32],
        mesh_polyvert: ek.array[ek.int32],
        mesh_polymapadr: ek.array[ek.int32],
        mesh_polymapnum: ek.array[ek.int32],
        mesh_polymap: ek.array[ek.int32],
        hfield_size: ek.array[ek.vec4],
        hfield_nrow: ek.array[ek.int32],
        hfield_ncol: ek.array[ek.int32],
        hfield_adr: ek.array[ek.int32],
        hfield_data: ek.array[ek.float32],
        pair_dim: ek.array[ek.int32],
        pair_solref: ek.array2d[ek.vec2],
        pair_solreffriction: ek.array2d[ek.vec2],
        pair_solimp: ek.array2d[vec5],
        pair_margin: ek.array2d[ek.float32],
        pair_gap: ek.array2d[ek.float32],
        pair_friction: ek.array2d[vec5],
        geom_xpos_in: ek.array2d[ek.vec3],
        geom_xmat_in: ek.array2d[ek.mat33],
        naconmax_in: int,
        candidate_batch_count_in: int,
        lane_count_in: int,
        ncollision_in: ek.array[ek.int32],
        collision_pair_in: ek.array[ek.vec2i],
        collision_pairid_in: ek.array[ek.vec2i],
        collision_worldid_in: ek.array[ek.int32],
        epa_vert: ek.array2d[ek.vec3],
        epa_vert_index: ek.array2d[ek.int32],
        epa_face: ek.array2d[ek.int32],
        epa_pr: ek.array2d[ek.vec3],
        epa_norm2: ek.array2d[ek.float32],
        epa_horizon: ek.array2d[ek.int32],
        contact_dist_out: ek.array[ek.float32],
        contact_pos_out: ek.array[ek.vec3],
        contact_frame_out: ek.array[ek.mat33],
        contact_includemargin_out: ek.array[ek.float32],
        contact_friction_out: ek.array[vec5],
        contact_solref_out: ek.array[ek.vec2],
        contact_solreffriction_out: ek.array[ek.vec2],
        contact_solimp_out: ek.array[vec5],
        contact_dim_out: ek.array[ek.int32],
        contact_geom_out: ek.array[ek.vec2i],
        contact_efc_address_out: ek.array2d[ek.int32],
        contact_worldid_out: ek.array[ek.int32],
        contact_type_out: ek.array[ek.int32],
        contact_geomcollisionid_out: ek.array[ek.int32],
        nacon_out: ek.array[ek.int32],
    ):
        laneid = ek.tid()
        collision_limit = ncollision_in[0]
        for batchid in range(candidate_batch_count_in):
            collisionid = laneid + batchid * lane_count_in
            if collisionid >= collision_limit:
                return
            geoms = collision_pair_in[collisionid]
            g1 = geoms[0]
            g2 = geoms[1]
            geomtype1 = geom_type[g1]
            geomtype2 = geom_type[g2]
            if geomtype1 != GEOMTYPE1 or geomtype2 != GEOMTYPE2:
                continue

            worldid = collision_worldid_in[collisionid]
            filtered, xmin, xmax, ymin, ymax, zmin, _zmax = _hfield_filter(
                geom_type,
                geom_dataid,
                geom_size,
                geom_rbound,
                geom_margin,
                mesh_vertadr,
                mesh_vertnum,
                mesh_graphadr,
                mesh_vert,
                mesh_graph,
                hfield_size,
                geom_xpos_in,
                geom_xmat_in,
                worldid,
                g1,
                g2,
            )
            if filtered:
                continue

            ccdid = laneid

            geoms, margin, gap, condim, friction, solref, solreffriction, solimp = contact_params(
                geom_condim,
                geom_priority,
                geom_solmix,
                geom_solref,
                geom_solimp,
                geom_friction,
                geom_margin,
                geom_gap,
                pair_dim,
                pair_solref,
                pair_solreffriction,
                pair_solimp,
                pair_margin,
                pair_gap,
                pair_friction,
                collision_pair_in,
                collision_pairid_in,
                collisionid,
                worldid,
            )
            geom1 = geom_collision_pair(
                geom_type,
                geom_dataid,
                geom_size,
                mesh_vertadr,
                mesh_vertnum,
                mesh_graphadr,
                mesh_vert,
                mesh_graph,
                mesh_polynum,
                mesh_polyadr,
                mesh_polynormal,
                mesh_polyvertadr,
                mesh_polyvertnum,
                mesh_polyvert,
                mesh_polymapadr,
                mesh_polymapnum,
                mesh_polymap,
                geom_xpos_in,
                geom_xmat_in,
                geoms,
                worldid,
                0,
            )
            geom2 = geom_collision_pair(
                geom_type,
                geom_dataid,
                geom_size,
                mesh_vertadr,
                mesh_vertnum,
                mesh_graphadr,
                mesh_vert,
                mesh_graph,
                mesh_polynum,
                mesh_polyadr,
                mesh_polynormal,
                mesh_polyvertadr,
                mesh_polyvertnum,
                mesh_polyvert,
                mesh_polymapadr,
                mesh_polymapnum,
                mesh_polymap,
                geom_xpos_in,
                geom_xmat_in,
                geoms,
                worldid,
                1,
            )

            hf_pos = geom_xpos_in[worldid, g1]
            hf_mat = geom_xmat_in[worldid, g1]
            geom2.pos = _support_rotate_inv(hf_mat, geom2.pos - hf_pos)
            geom2.rot = ek.math.transpose(hf_mat) @ geom2.rot
            geom2.margin = margin
            geom1.pos = ek.vec3(0.0, 0.0, 0.0)
            geom1.rot = ek.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

            geom1_dataid = geom_dataid[worldid % geom_dataid.shape[0], g1]
            nrow = hfield_nrow[geom1_dataid]
            ncol = hfield_ncol[geom1_dataid]
            size = hfield_size[geom1_dataid]
            x_scale = 0.5 * ek.float32(ncol - 1) / size[0]
            y_scale = 0.5 * ek.float32(nrow - 1) / size[1]
            cmin = ek.math.max(0, ek.int32(ek.math.floor((xmin + size[0]) * x_scale)))
            cmax = ek.math.min(ncol - 1, ek.int32(ek.math.ceil((xmax + size[0]) * x_scale)))
            rmin = ek.math.max(0, ek.int32(ek.math.floor((ymin + size[1]) * y_scale)))
            rmax = ek.math.min(nrow - 1, ek.int32(ek.math.ceil((ymax + size[1]) * y_scale)))
            dx = (2.0 * size[0]) / ek.float32(ncol - 1)
            dy = (2.0 * size[1]) / ek.float32(nrow - 1)
            adr = hfield_adr[geom1_dataid]

            # Keep per-lane scratch in flat arrays. Passing 50x3 matrices
            # by value to the reduction helpers creates large temporary
            # copies and can prevent Vulkan pipeline creation on R580.
            hfield_contact_dist = ek.intrinsic.local_array(ek.float32, MJ_MAXCONPAIR)
            hfield_contact_pos = ek.intrinsic.local_array(ek.float32, 3 * MJ_MAXCONPAIR)
            hfield_contact_normal = ek.intrinsic.local_array(ek.float32, 3 * MJ_MAXCONPAIR)
            min_dist = ek.float32(MJ_MAXVAL)
            min_normal = ek.vec3(MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL)
            min_pos = ek.vec3(MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL)
            min_id = ek.int32(-1)
            count = 0

            cell_cols = cmax - cmin
            prism_count = (rmax - rmin) * cell_cols * 2
            for prism_id in range(prism_count):
                if count >= MJ_MAXCONPAIR:
                    continue
                cell_id = prism_id // 2
                triangle = prism_id % 2
                row = rmin + cell_id // cell_cols
                col = cmin + cell_id % cell_cols + 1
                prism = _hfield_prism(
                    hfield_data,
                    adr,
                    ncol,
                    row,
                    col,
                    triangle,
                    dx,
                    dy,
                    size,
                    margin,
                )
                if prism[3, 2] < zmin and prism[4, 2] < zmin and prism[5, 2] < zmin:
                    continue

                geom1.hfprism = prism
                center = (
                    ek.vec3(prism[0, 0], prism[0, 1], prism[0, 2])
                    + ek.vec3(prism[1, 0], prism[1, 1], prism[1, 2])
                    + ek.vec3(prism[2, 0], prism[2, 1], prism[2, 2])
                    + ek.vec3(prism[3, 0], prism[3, 1], prism[3, 2])
                    + ek.vec3(prism[4, 0], prism[4, 1], prism[4, 2])
                    + ek.vec3(prism[5, 0], prism[5, 1], prism[5, 2])
                ) * (1.0 / 6.0)
                dist, ncontact, w1, w2, _idx = ccd(
                    opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]],
                    0.0,
                    GJK_ITERATIONS,
                    EPA_ITERATIONS,
                    geom1,
                    geom2,
                    geomtype1,
                    geomtype2,
                    center,
                    geom2.pos,
                    epa_vert[ccdid],
                    epa_vert_index[ccdid],
                    epa_face[ccdid],
                    epa_pr[ccdid],
                    epa_norm2[ccdid],
                    epa_horizon[ccdid],
                )
                if ncontact > 0:
                    hfield_contact_dist[count] = dist
                    pos_local = 0.5 * (w1 + w2)
                    pos = _support_rotate(hf_mat, pos_local) + hf_pos
                    hfield_contact_pos[3 * count] = pos[0]
                    hfield_contact_pos[3 * count + 1] = pos[1]
                    hfield_contact_pos[3 * count + 2] = pos[2]
                    frame_local = make_frame(w1 - w2)
                    normal_local = ek.vec3(frame_local[0, 0], frame_local[0, 1], frame_local[0, 2])
                    normal = _support_rotate(hf_mat, normal_local)
                    hfield_contact_normal[3 * count] = normal[0]
                    hfield_contact_normal[3 * count + 1] = normal[1]
                    hfield_contact_normal[3 * count + 2] = normal[2]
                    is_min = dist < min_dist
                    min_dist = ek.where(is_min, dist, min_dist)
                    min_normal = ek.where(is_min, normal, min_normal)
                    min_pos = ek.where(is_min, pos, min_pos)
                    min_id = ek.where(is_min, count, min_id)
                    count = count + 1

            if count > 0:
                write_contact(
                    naconmax_in,
                    0,
                    min_dist,
                    min_pos,
                    make_frame(min_normal),
                    margin,
                    gap,
                    condim,
                    friction,
                    solref,
                    solreffriction,
                    solimp,
                    geoms,
                    collision_pairid_in[collisionid],
                    worldid,
                    contact_dist_out,
                    contact_pos_out,
                    contact_frame_out,
                    contact_includemargin_out,
                    contact_friction_out,
                    contact_solref_out,
                    contact_solreffriction_out,
                    contact_solimp_out,
                    contact_dim_out,
                    contact_geom_out,
                    contact_efc_address_out,
                    contact_worldid_out,
                    contact_type_out,
                    contact_geomcollisionid_out,
                    nacon_out,
                )

            id1, dist1 = _hfield_furthest_point(hfield_contact_pos, count, min_id, min_pos)
            valid1 = id1 != -1 and not (dist1 > 0.0 and dist1 < 1.0e-3)
            pos1 = ek.vec3(0.0, 0.0, 0.0)
            if valid1:
                pos1 = _hfield_cached_vec3(hfield_contact_pos, id1)
                normal1 = _hfield_cached_vec3(hfield_contact_normal, id1)
                write_contact(
                    naconmax_in,
                    1,
                    hfield_contact_dist[id1],
                    pos1,
                    make_frame(normal1),
                    margin,
                    gap,
                    condim,
                    friction,
                    solref,
                    solreffriction,
                    solimp,
                    geoms,
                    collision_pairid_in[collisionid],
                    worldid,
                    contact_dist_out,
                    contact_pos_out,
                    contact_frame_out,
                    contact_includemargin_out,
                    contact_friction_out,
                    contact_solref_out,
                    contact_solreffriction_out,
                    contact_solimp_out,
                    contact_dim_out,
                    contact_geom_out,
                    contact_efc_address_out,
                    contact_worldid_out,
                    contact_type_out,
                    contact_geomcollisionid_out,
                    nacon_out,
                )

            id2 = ek.int32(-1)
            dist12 = ek.float32(-MJ_MAXVAL)
            if valid1:
                line_normal = ek.math.cross(min_normal, min_pos - pos1)
                id2, dist12 = _hfield_furthest_line(
                    hfield_contact_pos,
                    count,
                    min_id,
                    id1,
                    min_pos,
                    line_normal,
                )
            valid2 = id2 != -1 and not (dist12 > 0.0 and dist12 < 1.0e-3)
            pos2 = ek.vec3(0.0, 0.0, 0.0)
            if valid2:
                pos2 = _hfield_cached_vec3(hfield_contact_pos, id2)
                normal2 = _hfield_cached_vec3(hfield_contact_normal, id2)
                write_contact(
                    naconmax_in,
                    2,
                    hfield_contact_dist[id2],
                    pos2,
                    make_frame(normal2),
                    margin,
                    gap,
                    condim,
                    friction,
                    solref,
                    solreffriction,
                    solimp,
                    geoms,
                    collision_pairid_in[collisionid],
                    worldid,
                    contact_dist_out,
                    contact_pos_out,
                    contact_frame_out,
                    contact_includemargin_out,
                    contact_friction_out,
                    contact_solref_out,
                    contact_solreffriction_out,
                    contact_solimp_out,
                    contact_dim_out,
                    contact_geom_out,
                    contact_efc_address_out,
                    contact_worldid_out,
                    contact_type_out,
                    contact_geomcollisionid_out,
                    nacon_out,
                )

            id3 = ek.int32(-1)
            dist3 = ek.float32(-MJ_MAXVAL)
            if valid2:
                vec_min2 = ek.math.cross(min_normal, min_pos - pos2)
                vec_12 = ek.math.cross(min_normal, pos1 - pos2)
                id3, dist3 = _hfield_furthest_triangle(
                    hfield_contact_pos,
                    count,
                    min_id,
                    id1,
                    id2,
                    min_pos,
                    pos1,
                    vec_min2,
                    vec_12,
                )
            valid3 = id3 != -1 and not (dist3 > 0.0 and dist3 < 1.0e-3)
            if valid3:
                pos3 = _hfield_cached_vec3(hfield_contact_pos, id3)
                normal3 = _hfield_cached_vec3(hfield_contact_normal, id3)
                write_contact(
                    naconmax_in,
                    3,
                    hfield_contact_dist[id3],
                    pos3,
                    make_frame(normal3),
                    margin,
                    gap,
                    condim,
                    friction,
                    solref,
                    solreffriction,
                    solimp,
                    geoms,
                    collision_pairid_in[collisionid],
                    worldid,
                    contact_dist_out,
                    contact_pos_out,
                    contact_frame_out,
                    contact_includemargin_out,
                    contact_friction_out,
                    contact_solref_out,
                    contact_solreffriction_out,
                    contact_solimp_out,
                    contact_dim_out,
                    contact_geom_out,
                    contact_efc_address_out,
                    contact_worldid_out,
                    contact_type_out,
                    contact_geomcollisionid_out,
                    nacon_out,
                )

    return ccd_hfield_kernel


@ek.func
def _box_mesh_patch(
    geom1: Geom,
    geom2: Geom,
    x1: ek.vec3,
    x2: ek.vec3,
    margin: float,
    gap: float,
) -> tuple[int, mat43, ek.vec3]:
    patch_positions = mat43()
    local_normal = _support_rotate_inv(geom1.rot, x1 - x2)
    patch_axis = _box_mesh_patch_axis(local_normal)
    patch_sign = _box_mesh_patch_sign(local_normal, patch_axis)
    patch_slop = ek.math.max(ek.float32(0.03), margin + gap + ek.float32(0.01))
    normal_world = x1 - x2
    normal_norm2 = ek.math.dot(normal_world, normal_world)
    patch_frame_normal = normal_world
    if patch_frame_normal[2] < 0.0:
        patch_frame_normal = -patch_frame_normal
    broad_axis_count = 0
    if geom2.size[0] > 0.1:
        broad_axis_count = broad_axis_count + 1
    if geom2.size[1] > 0.1:
        broad_axis_count = broad_axis_count + 1
    if geom2.size[2] > 0.1:
        broad_axis_count = broad_axis_count + 1
    patch_allowed = (
        normal_norm2 > 1.0e-12
        and normal_world[2] * normal_world[2] > 0.49 * normal_norm2
        and broad_axis_count >= 2
        and geom2.vertnum <= 64
    )
    patch_pos0 = ek.vec3()
    patch_pos1 = ek.vec3()
    patch_pos2 = ek.vec3()
    patch_pos3 = ek.vec3()
    patch_score0 = ek.float32(-1.0e30)
    patch_score1 = ek.float32(-1.0e30)
    patch_score2 = ek.float32(-1.0e30)
    patch_score3 = ek.float32(-1.0e30)
    patch_valid0 = 0
    patch_valid1 = 0
    patch_valid2 = 0
    patch_valid3 = 0

    vertex_id = 0
    while patch_allowed and vertex_id < geom2.vertnum:
        mesh_local = geom2.vert[geom2.vertadr + vertex_id]
        mesh_world = _support_rotate(geom2.rot, mesh_local) + geom2.pos
        box_local = _support_rotate_inv(geom1.rot, mesh_world - geom1.pos)
        face_delta = _box_mesh_patch_face_delta(box_local, geom1.size, patch_axis, patch_sign)
        near_face = face_delta < patch_slop and face_delta > -patch_slop
        tangent_inside = _box_mesh_patch_tangent_inside(box_local, geom1.size, patch_axis, patch_slop)
        if near_face and tangent_inside:
            box_local_projected = _box_mesh_patch_project(box_local, geom1.size, patch_axis, patch_sign)
            box_world = _support_rotate(geom1.rot, box_local_projected) + geom1.pos
            patch_pos = 0.5 * (box_world + mesh_world)
            quadrant = _box_mesh_patch_quadrant(box_local, patch_axis)
            patch_score = _box_mesh_patch_score(box_local, patch_axis)
            if quadrant == 0:
                if patch_score > patch_score0:
                    patch_pos0 = patch_pos
                    patch_score0 = patch_score
                    patch_valid0 = 1
            elif quadrant == 1:
                if patch_score > patch_score1:
                    patch_pos1 = patch_pos
                    patch_score1 = patch_score
                    patch_valid1 = 1
            elif quadrant == 2:
                if patch_score > patch_score2:
                    patch_pos2 = patch_pos
                    patch_score2 = patch_score
                    patch_valid2 = 1
            else:
                if patch_score > patch_score3:
                    patch_pos3 = patch_pos
                    patch_score3 = patch_score
                    patch_valid3 = 1
        vertex_id = vertex_id + 1

    patch_count = 0
    if patch_valid0 != 0:
        patch_positions = _mat43_set_row(patch_positions, patch_count, patch_pos0)
        patch_count = patch_count + 1
    if patch_valid1 != 0:
        patch_positions = _mat43_set_row(patch_positions, patch_count, patch_pos1)
        patch_count = patch_count + 1
    if patch_valid2 != 0:
        patch_positions = _mat43_set_row(patch_positions, patch_count, patch_pos2)
        patch_count = patch_count + 1
    if patch_valid3 != 0:
        patch_positions = _mat43_set_row(patch_positions, patch_count, patch_pos3)
        patch_count = patch_count + 1
    return patch_count, patch_positions, patch_frame_normal


@ek.func
def _box_mesh_patch_noop(
    geom1: Geom,
    geom2: Geom,
    x1: ek.vec3,
    x2: ek.vec3,
    margin: float,
    gap: float,
) -> tuple[int, mat43, ek.vec3]:
    return 0, mat43(), ek.vec3()


def _build_convex_narrowphase_kernel(
    *,
    geomtype1: int,
    geomtype2: int,
    gjk_iterations: int,
    epa_iterations: int,
    geom_pair_index: int,
    use_multiccd: bool,
):
    _static_geomtype1 = int(geomtype1)
    _static_geomtype2 = int(geomtype2)
    _static_gjk_iterations = max(1, int(gjk_iterations))
    _static_epa_iterations = max(1, int(epa_iterations))
    _static_geom_pair_index = int(geom_pair_index)
    _static_multiccd_pair = bool(
        use_multiccd
        or (_static_geomtype1 == GeomType.BOX and _static_geomtype2 == GeomType.BOX)
    )
    _static_box_mesh_pair = bool(
        _static_geomtype1 == GeomType.BOX and _static_geomtype2 == GeomType.MESH
    )

    _box_mesh_patch_helper = (
        _box_mesh_patch if _static_box_mesh_pair else _box_mesh_patch_noop
    )
    _support_pair_fixed, _gjk_phase_fixed = _collision_gjk_builder(
        _static_geomtype1,
        _static_geomtype2,
        _static_gjk_iterations,
    )
    _epa_phase_fixed = _collision_epa_builder(
        _static_geomtype1,
        _static_geomtype2,
        _static_epa_iterations,
        _support_pair_fixed,
    )

    @ek.kernel(launch_bounds=(256, 2))
    def ccd_kernel(
        opt_ccd_tolerance: ek.array[ek.float32],
        geom_type: ek.array[ek.int32],
        geom_condim: ek.array[ek.int32],
        geom_dataid: ek.array2d[ek.int32],
        geom_priority: ek.array[ek.int32],
        geom_solmix: ek.array2d[ek.float32],
        geom_solref: ek.array2d[ek.vec2],
        geom_solimp: ek.array2d[vec5],
        geom_size: ek.array2d[ek.vec3],
        geom_friction: ek.array2d[ek.vec3],
        geom_margin: ek.array2d[ek.float32],
        geom_gap: ek.array2d[ek.float32],
        mesh_vertadr: ek.array[ek.int32],
        mesh_vertnum: ek.array[ek.int32],
        mesh_graphadr: ek.array[ek.int32],
        mesh_vert: ek.array[ek.vec3],
        mesh_graph: ek.array[ek.int32],
        mesh_polynum: ek.array[ek.int32],
        mesh_polyadr: ek.array[ek.int32],
        mesh_polynormal: ek.array[ek.vec3],
        mesh_polyvertadr: ek.array[ek.int32],
        mesh_polyvertnum: ek.array[ek.int32],
        mesh_polyvert: ek.array[ek.int32],
        mesh_polymapadr: ek.array[ek.int32],
        mesh_polymapnum: ek.array[ek.int32],
        mesh_polymap: ek.array[ek.int32],
        pair_dim: ek.array[ek.int32],
        pair_solref: ek.array2d[ek.vec2],
        pair_solreffriction: ek.array2d[ek.vec2],
        pair_solimp: ek.array2d[vec5],
        pair_margin: ek.array2d[ek.float32],
        pair_gap: ek.array2d[ek.float32],
        pair_friction: ek.array2d[vec5],
        geom_xpos_in: ek.array2d[ek.vec3],
        geom_xmat_in: ek.array2d[ek.mat33],
        naconmax_in: int,
        naccdmax_in: int,
        ncollision_in: ek.array[ek.int32],
        collision_pair_in: ek.array[ek.vec2i],
        collision_pairid_in: ek.array[ek.vec2i],
        collision_worldid_in: ek.array[ek.int32],
        convex_ccd_count: ek.array[ek.int32],
        epa_vert: ek.array2d[ek.vec3],
        epa_vert_index: ek.array2d[ek.int32],
        epa_face: ek.array2d[ek.int32],
        epa_pr: ek.array2d[ek.vec3],
        epa_norm2: ek.array2d[ek.float32],
        epa_horizon: ek.array2d[ek.int32],
        multiccd_polygon: ek.array2d[ek.vec3],
        multiccd_clipped: ek.array2d[ek.vec3],
        multiccd_plane_normal: ek.array2d[ek.vec3],
        multiccd_plane_dist: ek.array2d[ek.float32],
        multiccd_idx1: ek.array2d[ek.int32],
        multiccd_idx2: ek.array2d[ek.int32],
        multiccd_n1: ek.array2d[ek.vec3],
        multiccd_n2: ek.array2d[ek.vec3],
        multiccd_endvert: ek.array2d[ek.vec3],
        multiccd_face1: ek.array2d[ek.vec3],
        multiccd_face2: ek.array2d[ek.vec3],
        contact_dist_out: ek.array[ek.float32],
        contact_pos_out: ek.array[ek.vec3],
        contact_frame_out: ek.array[ek.mat33],
        contact_includemargin_out: ek.array[ek.float32],
        contact_friction_out: ek.array[vec5],
        contact_solref_out: ek.array[ek.vec2],
        contact_solreffriction_out: ek.array[ek.vec2],
        contact_solimp_out: ek.array[vec5],
        contact_dim_out: ek.array[ek.int32],
        contact_geom_out: ek.array[ek.vec2i],
        contact_efc_address_out: ek.array2d[ek.int32],
        contact_worldid_out: ek.array[ek.int32],
        contact_type_out: ek.array[ek.int32],
        contact_geomcollisionid_out: ek.array[ek.int32],
        nacon_out: ek.array[ek.int32],
    ):
        collisionid = ek.tid()
        collision_limit = ncollision_in[0]
        if collisionid < collision_limit:
            geoms = collision_pair_in[collisionid]
            g1 = geoms[0]
            g2 = geoms[1]
            actual_geomtype1 = geom_type[g1]
            actual_geomtype2 = geom_type[g2]
            if actual_geomtype1 != _static_geomtype1 or actual_geomtype2 != _static_geomtype2:
                return
            geomtype1 = _static_geomtype1
            geomtype2 = _static_geomtype2

            worldid = collision_worldid_in[collisionid]
            geoms, margin, gap, condim, friction, solref, solreffriction, solimp = contact_params(
                geom_condim,
                geom_priority,
                geom_solmix,
                geom_solref,
                geom_solimp,
                geom_friction,
                geom_margin,
                geom_gap,
                pair_dim,
                pair_solref,
                pair_solreffriction,
                pair_solimp,
                pair_margin,
                pair_gap,
                pair_friction,
                collision_pair_in,
                collision_pairid_in,
                collisionid,
                worldid,
            )
            geom1 = geom_collision_pair(
                geom_type,
                geom_dataid,
                geom_size,
                mesh_vertadr,
                mesh_vertnum,
                mesh_graphadr,
                mesh_vert,
                mesh_graph,
                mesh_polynum,
                mesh_polyadr,
                mesh_polynormal,
                mesh_polyvertadr,
                mesh_polyvertnum,
                mesh_polyvert,
                mesh_polymapadr,
                mesh_polymapnum,
                mesh_polymap,
                geom_xpos_in,
                geom_xmat_in,
                geoms,
                worldid,
                0,
            )
            geom2 = geom_collision_pair(
                geom_type,
                geom_dataid,
                geom_size,
                mesh_vertadr,
                mesh_vertnum,
                mesh_graphadr,
                mesh_vert,
                mesh_graph,
                mesh_polynum,
                mesh_polyadr,
                mesh_polynormal,
                mesh_polyvertadr,
                mesh_polyvertnum,
                mesh_polyvert,
                mesh_polymapadr,
                mesh_polymapnum,
                mesh_polymap,
                geom_xpos_in,
                geom_xmat_in,
                geoms,
                worldid,
                1,
            )

            geom1.margin = margin
            geom2.margin = margin
            cutoff = gap
            if collision_pairid_in[collisionid][1] >= 0:
                cutoff = FLOAT_MAX

            tolerance = opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]]
            needs_epa, dist, ncontact, x1, x2, gjk_result, _geom1_out, _geom2_out = _gjk_phase_fixed(
                tolerance,
                cutoff,
                geom1,
                geom2,
                geom1.pos,
                geom2.pos,
            )
            feature_idx = -1
            ccdid = -1
            if needs_epa:
                ccdid = ek.intrinsic.atomic_add(convex_ccd_count, _static_geom_pair_index, 1)
                if ccdid >= naccdmax_in:
                    return
                dist, ncontact, x1, x2, feature_idx = _epa_phase_fixed(
                    tolerance,
                    gjk_result,
                    geom1,
                    geom2,
                    epa_vert[ccdid],
                    epa_vert_index[ccdid],
                    epa_face[ccdid],
                    epa_pr[ccdid],
                    epa_norm2[ccdid],
                    epa_horizon[ccdid],
                )
                margin_total = geom1.margin + geom2.margin
                if margin_total > 0.0 and gjk_result.dist > 0.0:
                    if gjk_result.dim < 4 and dist < -gjk_result.dist - tolerance:
                        return
                    if dist < -0.5 * margin_total:
                        return
            elif gjk_result.dim == GJK_UNSUPPORTED_SUPPORT or gjk_result.dim == GJK_UNSUPPORTED_HFIELD_INFLATE:
                return
            if ncontact <= 0:
                return

            dist = dist + margin
            out_geoms = geoms
            frame_sign = ek.float32(1.0)
            if collision_pairid_in[collisionid][1] >= 0:
                out_geoms = ek.vec2i(geoms[1], geoms[0])
                frame_sign = ek.float32(-1.0)

            if ek.static(_static_multiccd_pair) and feature_idx >= 0:
                ncontact, witness1, witness2 = multicontact(
                    multiccd_polygon[ccdid],
                    multiccd_clipped[ccdid],
                    multiccd_plane_normal[ccdid],
                    multiccd_plane_dist[ccdid],
                    multiccd_idx1[ccdid],
                    multiccd_idx2[ccdid],
                    multiccd_n1[ccdid],
                    multiccd_n2[ccdid],
                    multiccd_endvert[ccdid],
                    multiccd_face1[ccdid],
                    multiccd_face2[ccdid],
                    epa_vert[ccdid],
                    epa_vert_index[ccdid],
                    epa_face[ccdid, feature_idx],
                    x1,
                    x2,
                    geom1,
                    geom2,
                    geomtype1,
                    geomtype2,
                    mesh_vert,
                    mesh_polynormal,
                    mesh_polyvertadr,
                    mesh_polyvertnum,
                    mesh_polyvert,
                    mesh_polymapadr,
                    mesh_polymapnum,
                    mesh_polymap,
                )
                frame_x1 = _mat43_get_row(witness1, 0)
                frame_x2 = _mat43_get_row(witness2, 0)
                contact_id = 0
                while contact_id < ncontact:
                    contact_x1 = _mat43_get_row(witness1, contact_id)
                    contact_x2 = _mat43_get_row(witness2, contact_id)
                    write_contact(
                        naconmax_in,
                        contact_id,
                        dist,
                        0.5 * (contact_x1 + contact_x2),
                        make_frame(frame_sign * (frame_x1 - frame_x2)),
                        margin,
                        gap,
                        condim,
                        friction,
                        solref,
                        solreffriction,
                        solimp,
                        out_geoms,
                        collision_pairid_in[collisionid],
                        worldid,
                        contact_dist_out,
                        contact_pos_out,
                        contact_frame_out,
                        contact_includemargin_out,
                        contact_friction_out,
                        contact_solref_out,
                        contact_solreffriction_out,
                        contact_solimp_out,
                        contact_dim_out,
                        contact_geom_out,
                        contact_efc_address_out,
                        contact_worldid_out,
                        contact_type_out,
                        contact_geomcollisionid_out,
                        nacon_out,
                    )
                    contact_id = contact_id + 1
                return

            patch_count, patch_positions, patch_frame_normal = _box_mesh_patch_helper(
                geom1, geom2, x1, x2, margin, gap
            )
            contact_id = 0
            while contact_id < patch_count:
                write_contact(naconmax_in, contact_id, dist, _mat43_get_row(patch_positions, contact_id), make_frame(frame_sign * patch_frame_normal), margin, gap, condim, friction, solref, solreffriction, solimp, out_geoms, collision_pairid_in[collisionid], worldid, contact_dist_out, contact_pos_out, contact_frame_out, contact_includemargin_out, contact_friction_out, contact_solref_out, contact_solreffriction_out, contact_solimp_out, contact_dim_out, contact_geom_out, contact_efc_address_out, contact_worldid_out, contact_type_out, contact_geomcollisionid_out, nacon_out)
                contact_id = contact_id + 1
            if patch_count == 0:
                write_contact(naconmax_in, 0, dist, 0.5 * (x1 + x2), make_frame(frame_sign * (x1 - x2)), margin, gap, condim, friction, solref, solreffriction, solimp, out_geoms, collision_pairid_in[collisionid], worldid, contact_dist_out, contact_pos_out, contact_frame_out, contact_includemargin_out, contact_friction_out, contact_solref_out, contact_solreffriction_out, contact_solimp_out, contact_dim_out, contact_geom_out, contact_efc_address_out, contact_worldid_out, contact_type_out, contact_geomcollisionid_out, nacon_out)

    return ccd_kernel


@dataclass(frozen=True, slots=True)
class ConvexDispatchKey:
    geomtype1: int
    geomtype2: int
    gjk_iterations: int
    epa_iterations: int
    use_multiccd: bool
    geom_pair_index: int


_CONVEX_KERNEL_CACHE: dict[ConvexDispatchKey, ek.Kernel] = {}
# Ektro's short-lived device allocations synchronize on free.  Keep the
# geometry-independent EPA/MultiCCD workspace alive for one Data instance so
# consecutive physics steps stay on the existing stream.
_CONVEX_SCRATCH_CACHE: dict[
    tuple[int, int, str, int, int, int, int],
    tuple[weakref.ReferenceType[Data], dict[str, ek.EkArray]],
] = {}


def _convex_kernel_builder(key: ConvexDispatchKey) -> ek.Kernel:
    kernel = _CONVEX_KERNEL_CACHE.get(key)
    if kernel is None:
        kernel = _build_convex_narrowphase_kernel(
            geomtype1=key.geomtype1,
            geomtype2=key.geomtype2,
            gjk_iterations=key.gjk_iterations,
            epa_iterations=key.epa_iterations,
            geom_pair_index=key.geom_pair_index,
            use_multiccd=key.use_multiccd,
        )
        _CONVEX_KERNEL_CACHE[key] = kernel
    return kernel


def _convex_launch_count(d: Data, collision_pair: ek.EkArray) -> int:
    candidate_capacity = int(collision_pair.shape[0])
    if candidate_capacity <= 0 or int(d.naconmax) <= 0:
        return 0
    return min(candidate_capacity, int(d.naconmax))


def _launch_hfield_narrowphase_core(
    m: Model,
    d: Data,
    ctx: CollisionContext,
    collision_table: tuple[tuple[int, int], ...],
    *,
    collision_pair: ek.array[ek.vec2i],
    collision_pairid: ek.array[ek.vec2i],
    collision_worldid: ek.array[ek.int32],
    epa_vert: ek.array2d[ek.vec3],
    epa_vert_index: ek.array2d[ek.int32],
    epa_face: ek.array2d[ek.int32],
    epa_pr: ek.array2d[ek.vec3],
    epa_norm2: ek.array2d[ek.float32],
    epa_horizon: ek.array2d[ek.int32],
) -> None:
    if int(m.nhfield) <= 0 or int(d.naconmax) <= 0:
        return
    collision_capacity = int(getattr(collision_pair, "shape", (0,))[0])
    if collision_capacity <= 0:
        return
    if not _has_active_collision_pair(m, collision_table, _hfield_pair_supported_host):
        return
    lane_count = _hfield_ccd_lane_count(m, d)
    if lane_count <= 0:
        raise ValueError("hfield narrowphase requires a non-empty EPA lane pool")
    epa_slot_count = int(getattr(epa_vert, "shape", (0,))[0])
    if epa_slot_count < lane_count:
        raise ValueError(
            f"hfield narrowphase EPA pool has {epa_slot_count} rows, requires at least {lane_count}"
        )
    candidate_batch_count = (collision_capacity + lane_count - 1) // lane_count

    device = _runtime_device(d)
    ccd_iterations = max(1, int(getattr(m.opt, "ccd_iterations", 1)))
    epa_iterations = ccd_iterations
    for geomtype1, geomtype2 in REFERENCE_CONVEX_PAIR_ORDER:
        if not _hfield_pair_supported_host(geomtype1, geomtype2):
            continue
        if not _pair_in_collision_table(collision_table, geomtype1, geomtype2):
            continue
        if _model_geom_pair_count(m, geomtype1, geomtype2) <= 0:
            continue
        # Built per static geometry pair and iteration count, like Warp's
        # `ccd_hfield_kernel_builder`.
        ek.launch(
            ccd_hfield_kernel_builder(geomtype1, geomtype2, ccd_iterations, epa_iterations),
            args=[
                m.opt.ccd_tolerance,
                m.geom_type,
                m.geom_condim,
                m.geom_dataid,
                m.geom_priority,
                m.geom_solmix,
                m.geom_solref,
                m.geom_solimp,
                m.geom_size,
                m.geom_rbound,
                m.geom_friction,
                m.geom_margin,
                m.geom_gap,
                m.mesh_vertadr,
                m.mesh_vertnum,
                m.mesh_graphadr,
                m.mesh_vert,
                m.mesh_graph,
                m.mesh_polynum,
                m.mesh_polyadr,
                m.mesh_polynormal,
                m.mesh_polyvertadr,
                m.mesh_polyvertnum,
                m.mesh_polyvert,
                m.mesh_polymapadr,
                m.mesh_polymapnum,
                m.mesh_polymap,
                m.hfield_size,
                m.hfield_nrow,
                m.hfield_ncol,
                m.hfield_adr,
                m.hfield_data,
                m.pair_dim,
                m.pair_solref,
                m.pair_solreffriction,
                m.pair_solimp,
                m.pair_margin,
                m.pair_gap,
                m.pair_friction,
                d.geom_xpos,
                d.geom_xmat,
                int(d.naconmax),
                candidate_batch_count,
                lane_count,
                d.ncollision,
                collision_pair,
                collision_pairid,
                collision_worldid,
                epa_vert,
                epa_vert_index,
                epa_face,
                epa_pr,
                epa_norm2,
                epa_horizon,
                d.contact.dist,
                d.contact.pos,
                d.contact.frame,
                d.contact.includemargin,
                d.contact.friction,
                d.contact.solref,
                d.contact.solreffriction,
                d.contact.solimp,
                d.contact.dim,
                d.contact.geom,
                d.contact.efc_address,
                d.contact.worldid,
                d.contact.type,
                d.contact.geomcollisionid,
                d.nacon,
            ],
            device=device,
            dim=lane_count,
            # Large heightfield shaders can exceed the Vulkan driver's
            # resources at 256 threads. Only change the physical grouping.
            block_dim=64 if device.startswith("vulkan") else None,
        )


def _launch_convex_narrowphase_core(
    m: Model,
    d: Data,
    ctx: CollisionContext,
    collision_table: tuple[tuple[int, int], ...],
    *,
    collision_pair: ek.array[ek.vec2i],
    collision_pairid: ek.array[ek.vec2i],
    collision_worldid: ek.array[ek.int32],
    convex_ccd_count: ek.array[ek.int32],
    epa_vert: ek.array2d[ek.vec3],
    epa_vert_index: ek.array2d[ek.int32],
    epa_face: ek.array2d[ek.int32],
    epa_pr: ek.array2d[ek.vec3],
    epa_norm2: ek.array2d[ek.float32],
    epa_horizon: ek.array2d[ek.int32],
    multiccd_polygon: ek.array2d[ek.vec3],
    multiccd_clipped: ek.array2d[ek.vec3],
    multiccd_plane_normal: ek.array2d[ek.vec3],
    multiccd_plane_dist: ek.array2d[ek.float32],
    multiccd_idx1: ek.array2d[ek.int32],
    multiccd_idx2: ek.array2d[ek.int32],
    multiccd_n1: ek.array2d[ek.vec3],
    multiccd_n2: ek.array2d[ek.vec3],
    multiccd_endvert: ek.array2d[ek.vec3],
    multiccd_face1: ek.array2d[ek.vec3],
    multiccd_face2: ek.array2d[ek.vec3],
) -> None:
    if int(d.naconmax) <= 0:
        return
    launch_count = _convex_launch_count(d, collision_pair)
    if launch_count <= 0:
        return
    if not _has_active_collision_pair(m, collision_table, _convex_pair_supported_host):
        return

    naccdmax = int(d.naccdmax)
    if int(epa_vert.shape[0]) < naccdmax:
        raise ValueError(f"convex narrowphase EPA pool has {epa_vert.shape[0]} rows, requires {naccdmax}")
    if int(multiccd_polygon.shape[0]) < naccdmax:
        raise ValueError(
            f"convex narrowphase MultiCCD pool has {multiccd_polygon.shape[0]} rows, requires {naccdmax}"
        )
    expected_counter_count = len(m.geom_pair_type_count)
    if int(convex_ccd_count.shape[0]) != expected_counter_count:
        raise ValueError(
            "convex narrowphase CCD counters do not satisfy the geom-pair contract: "
            f"got {convex_ccd_count.shape[0]}, expected {expected_counter_count}"
        )

    device = _runtime_device(d)
    ccd_iterations = max(1, int(getattr(m.opt, "ccd_iterations", 1)))
    epa_iterations = ccd_iterations
    use_multiccd = (int(getattr(m.opt, "disableflags", 0)) & int(DisableBit.MULTICCD)) == 0
    ek.memset_zero(convex_ccd_count)
    for geomtype1, geomtype2 in REFERENCE_CONVEX_PAIR_ORDER:
        if not _convex_pair_supported_host(geomtype1, geomtype2):
            continue
        if not _pair_in_collision_table(collision_table, geomtype1, geomtype2):
            continue
        if _model_geom_pair_count(m, geomtype1, geomtype2) <= 0:
            continue
        dispatch_key = ConvexDispatchKey(
            geomtype1=geomtype1,
            geomtype2=geomtype2,
            gjk_iterations=ccd_iterations,
            epa_iterations=epa_iterations,
            use_multiccd=use_multiccd,
            geom_pair_index=_geom_pair_type_index(geomtype1, geomtype2),
        )
        ek.launch(
            _convex_kernel_builder(dispatch_key),
            args=[
                m.opt.ccd_tolerance,
                m.geom_type,
                m.geom_condim,
                m.geom_dataid,
                m.geom_priority,
                m.geom_solmix,
                m.geom_solref,
                m.geom_solimp,
                m.geom_size,
                m.geom_friction,
                m.geom_margin,
                m.geom_gap,
                m.mesh_vertadr,
                m.mesh_vertnum,
                m.mesh_graphadr,
                m.mesh_vert,
                m.mesh_graph,
                m.mesh_polynum,
                m.mesh_polyadr,
                m.mesh_polynormal,
                m.mesh_polyvertadr,
                m.mesh_polyvertnum,
                m.mesh_polyvert,
                m.mesh_polymapadr,
                m.mesh_polymapnum,
                m.mesh_polymap,
                m.pair_dim,
                m.pair_solref,
                m.pair_solreffriction,
                m.pair_solimp,
                m.pair_margin,
                m.pair_gap,
                m.pair_friction,
                d.geom_xpos,
                d.geom_xmat,
                int(d.naconmax),
                naccdmax,
                d.ncollision,
                collision_pair,
                collision_pairid,
                collision_worldid,
                convex_ccd_count,
                epa_vert,
                epa_vert_index,
                epa_face,
                epa_pr,
                epa_norm2,
                epa_horizon,
                multiccd_polygon,
                multiccd_clipped,
                multiccd_plane_normal,
                multiccd_plane_dist,
                multiccd_idx1,
                multiccd_idx2,
                multiccd_n1,
                multiccd_n2,
                multiccd_endvert,
                multiccd_face1,
                multiccd_face2,
                d.contact.dist,
                d.contact.pos,
                d.contact.frame,
                d.contact.includemargin,
                d.contact.friction,
                d.contact.solref,
                d.contact.solreffriction,
                d.contact.solimp,
                d.contact.dim,
                d.contact.geom,
                d.contact.efc_address,
                d.contact.worldid,
                d.contact.type,
                d.contact.geomcollisionid,
                d.nacon,
            ],
            device=device,
            dim=launch_count,
        )


def _hfield_ccd_scratch_slot_bytes(m: Model) -> int:
    """Scratch bytes a single hfield CCD lane reserves in the convex pool."""
    epa_iterations = max(1, int(getattr(m.opt, "ccd_iterations", 1)))
    epa_vert_count = 10 + 2 * epa_iterations
    epa_face_count = 6 + MJ_MAX_EPAFACES * epa_iterations
    nmaxpolygon, nmaxmeshdeg = _multiccd_scratch_dimensions(m)
    slot_bytes = epa_vert_count * 12 + epa_vert_count * 4
    slot_bytes += epa_face_count * 4 + epa_face_count * 12 + epa_face_count * 4
    slot_bytes += MJ_MAX_EPAHORIZON * 4
    slot_bytes += (2 * nmaxpolygon) * 12 * 2
    slot_bytes += nmaxpolygon * 12 + nmaxpolygon * 4
    slot_bytes += nmaxmeshdeg * 4 * 2 + nmaxmeshdeg * 12 * 3
    slot_bytes += nmaxpolygon * 12 * 2
    return max(1, slot_bytes)


def _hfield_ccd_lane_count(m: Model, d: Data) -> int:
    slot_bytes = _hfield_ccd_scratch_slot_bytes(m)
    budget_lanes = HFIELD_CCD_SCRATCH_BUDGET_BYTES // slot_bytes
    return min(
        int(d.naccdmax),
        HFIELD_CCD_LANES_PER_WORLD * int(d.nworld),
        budget_lanes,
    )


def _convex_epa_slot_count(m: Model, d: Data) -> int:
    hfield_lane_count = 0
    if int(m.nhfield) > 0 and _has_active_convex_pair(m, _hfield_pair_supported_host):
        hfield_lane_count = _hfield_ccd_lane_count(m, d)
    convex_slot_count = 0
    if _has_active_convex_pair(m, _convex_pair_supported_host):
        convex_slot_count = max(0, int(d.naccdmax))
    return max(hfield_lane_count, convex_slot_count)


def _new_convex_scratch(m: Model, d: Data, *, epa_slot_count: int) -> dict[str, ek.EkArray]:
    device = _runtime_device(d)
    epa_slot_count = max(0, int(epa_slot_count))
    epa_iterations = max(1, int(getattr(m.opt, "ccd_iterations", 1)))
    epa_vert_count = 10 + 2 * epa_iterations
    epa_face_count = 6 + MJ_MAX_EPAFACES * epa_iterations
    nmaxpolygon, nmaxmeshdeg = _multiccd_scratch_dimensions(m)
    return {
        "convex_ccd_count": ek.array.empty(
            (len(m.geom_pair_type_count),), dtype=ek.int32, device=device
        ),
        "epa_vert": ek.array.empty((epa_slot_count, epa_vert_count), dtype=ek.vec3, device=device),
        "epa_vert_index": ek.array.empty((epa_slot_count, epa_vert_count), dtype=ek.int32, device=device),
        "epa_face": ek.array.empty((epa_slot_count, epa_face_count), dtype=ek.int32, device=device),
        "epa_pr": ek.array.empty((epa_slot_count, epa_face_count), dtype=ek.vec3, device=device),
        "epa_norm2": ek.array.empty((epa_slot_count, epa_face_count), dtype=ek.float32, device=device),
        "epa_horizon": ek.array.empty((epa_slot_count, MJ_MAX_EPAHORIZON), dtype=ek.int32, device=device),
        "multiccd_polygon": ek.array.empty((epa_slot_count, 2 * nmaxpolygon), dtype=ek.vec3, device=device),
        "multiccd_clipped": ek.array.empty((epa_slot_count, 2 * nmaxpolygon), dtype=ek.vec3, device=device),
        "multiccd_plane_normal": ek.array.empty((epa_slot_count, nmaxpolygon), dtype=ek.vec3, device=device),
        "multiccd_plane_dist": ek.array.empty((epa_slot_count, nmaxpolygon), dtype=ek.float32, device=device),
        "multiccd_idx1": ek.array.empty((epa_slot_count, nmaxmeshdeg), dtype=ek.int32, device=device),
        "multiccd_idx2": ek.array.empty((epa_slot_count, nmaxmeshdeg), dtype=ek.int32, device=device),
        "multiccd_n1": ek.array.empty((epa_slot_count, nmaxmeshdeg), dtype=ek.vec3, device=device),
        "multiccd_n2": ek.array.empty((epa_slot_count, nmaxmeshdeg), dtype=ek.vec3, device=device),
        "multiccd_endvert": ek.array.empty((epa_slot_count, nmaxmeshdeg), dtype=ek.vec3, device=device),
        "multiccd_face1": ek.array.empty((epa_slot_count, nmaxpolygon), dtype=ek.vec3, device=device),
        "multiccd_face2": ek.array.empty((epa_slot_count, nmaxpolygon), dtype=ek.vec3, device=device),
    }


def _run_convex_narrowphase_with_scratch(
    m: Model,
    d: Data,
    ctx: CollisionContext,
    scratch: dict[str, ek.EkArray],
    collision_table: tuple[tuple[int, int], ...],
) -> None:
    _launch_hfield_narrowphase_core(
        m,
        d,
        ctx,
        collision_table,
        collision_pair=ctx.collision_pair,
        collision_pairid=ctx.collision_pairid,
        collision_worldid=ctx.collision_worldid,
        epa_vert=scratch["epa_vert"],
        epa_vert_index=scratch["epa_vert_index"],
        epa_face=scratch["epa_face"],
        epa_pr=scratch["epa_pr"],
        epa_norm2=scratch["epa_norm2"],
        epa_horizon=scratch["epa_horizon"],
    )
    _launch_convex_narrowphase_core(
        m,
        d,
        ctx,
        collision_table,
        collision_pair=ctx.collision_pair,
        collision_pairid=ctx.collision_pairid,
        collision_worldid=ctx.collision_worldid,
        **scratch,
    )


def convex_narrowphase(m: Model, d: Data, ctx: CollisionContext, collision_table) -> None:
    """Run formal convex pairs owned by the requested collision table."""
    collision_pairs = tuple((int(pair[0]), int(pair[1])) for pair in collision_table)
    has_hfield_pair = _has_active_collision_pair(m, collision_pairs, _hfield_pair_supported_host)
    has_convex_pair = _has_active_collision_pair(m, collision_pairs, _convex_pair_supported_host)
    if not has_hfield_pair and not has_convex_pair:
        return
    cache_key = (
        id(m),
        id(d),
        _runtime_device(d),
        int(d.nworld),
        int(d.naccdmax),
        int(d.naconmax),
        int(getattr(m.opt, "ccd_iterations", 1)),
    )
    cached = _CONVEX_SCRATCH_CACHE.get(cache_key)
    scratch = cached[1] if cached is not None and cached[0]() is d else None
    if scratch is None:
        scratch = _new_convex_scratch(
            m,
            d,
            epa_slot_count=_convex_epa_slot_count(m, d),
        )
        _CONVEX_SCRATCH_CACHE[cache_key] = (
            weakref.ref(
                d,
                lambda ref, key=cache_key, cache=_CONVEX_SCRATCH_CACHE: cache.pop(key, None),
            ),
            scratch,
        )
    _run_convex_narrowphase_with_scratch(m, d, ctx, scratch, collision_pairs)




def convex_narrowphase_box_mesh(m: Model, d: Data, ctx: CollisionContext) -> None:
    """Run the focused formal convex-mesh narrowphase slice."""

    cache_key = (
        id(m),
        id(d),
        _runtime_device(d),
        int(d.nworld),
        int(d.naccdmax),
        int(d.naconmax),
        int(getattr(m.opt, "ccd_iterations", 1)),
    )
    cached = _CONVEX_SCRATCH_CACHE.get(cache_key)
    scratch = cached[1] if cached is not None and cached[0]() is d else None
    if scratch is None:
        scratch = _new_convex_scratch(m, d, epa_slot_count=_convex_epa_slot_count(m, d))
        _CONVEX_SCRATCH_CACHE[cache_key] = (
            weakref.ref(
                d,
                lambda ref, key=cache_key, cache=_CONVEX_SCRATCH_CACHE: cache.pop(key, None),
            ),
            scratch,
        )
    collision_pairs = tuple(
        pair for pair in REFERENCE_CONVEX_PAIR_ORDER if _convex_mesh_pair_supported_host(pair[0], pair[1])
    )
    _launch_convex_narrowphase_core(
        m,
        d,
        ctx,
        collision_pairs,
        collision_pair=ctx.collision_pair,
        collision_pairid=ctx.collision_pairid,
        collision_worldid=ctx.collision_worldid,
        **scratch,
    )
