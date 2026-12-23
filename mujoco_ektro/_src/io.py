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

from collections.abc import Sequence
import dataclasses
import warnings
from typing import TYPE_CHECKING
from typing import Any
from typing import get_type_hints

if TYPE_CHECKING:
    import mujoco

import ektro as ek
import numpy as np

from mujoco_ektro._src import smooth
from mujoco_ektro._src.types import ArraySpec
from mujoco_ektro._src.types import BiasType
from mujoco_ektro._src.types import BroadphaseFilter
from mujoco_ektro._src.types import BroadphaseType
from mujoco_ektro._src.types import ConeType
from mujoco_ektro._src.types import Contact
from mujoco_ektro._src.types import Constraint
from mujoco_ektro._src.types import Data
from mujoco_ektro._src.types import DisableBit
from mujoco_ektro._src.types import DynType
from mujoco_ektro._src.types import EqType
from mujoco_ektro._src.types import EnableBit
from mujoco_ektro._src.types import GeomType
from mujoco_ektro._src.types import GainType
from mujoco_ektro._src.types import IntegratorType
from mujoco_ektro._src.types import JointType
from mujoco_ektro._src.types import Model
from mujoco_ektro._src.types import M_BLOCK_DENSE_MAX
from mujoco_ektro._src.types import MJ_MINAWAKE
from mujoco_ektro._src.types import MJ_MINMU
from mujoco_ektro._src.types import MJ_MINVAL
from mujoco_ektro._src.types import _NPLUGINATTR
from mujoco_ektro._src.types import TILE_SIZE_JTDAJ_DENSE
from mujoco_ektro._src.types import TILE_SIZE_JTDAJ_SPARSE
from mujoco_ektro._src.types import ObjType
from mujoco_ektro._src.types import Option
from mujoco_ektro._src.types import ProjectionType
from mujoco_ektro._src.types import StaticModelMetadata
from mujoco_ektro._src.types import Statistic
from mujoco_ektro._src.types import SleepState
from mujoco_ektro._src.types import SleepPolicy
from mujoco_ektro._src.types import TileSet
from mujoco_ektro._src.types import TrnType
from mujoco_ektro._src.types import WrapType
from mujoco_ektro._src.types import SensorType
from mujoco_ektro._src.types import Stage
from mujoco_ektro._src.types import SolverType
from mujoco_ektro._src.types import vec5
from mujoco_ektro._src.types import vec10
from mujoco_ektro._src.types import vec128


# Match Warp's opt-in island solver contract.  Tests and callers may enable
# islands around fixture construction by setting this module flag.
ENABLE_ISLANDS = False



_DEFAULT_CAPACITY_BUCKETS = (2 + (np.arange(19) % 2)) * (2 ** (np.arange(19) // 2 + 3))
_SENSOR_COLLISION_TYPES = frozenset({SensorType.GEOMDIST, SensorType.GEOMNORMAL, SensorType.GEOMFROMTO})
_SENSOR_LIMIT_POS_TYPES = frozenset({SensorType.JOINTLIMITPOS, SensorType.TENDONLIMITPOS})
_SENSOR_LIMIT_VEL_TYPES = frozenset({SensorType.JOINTLIMITVEL, SensorType.TENDONLIMITVEL})
_SENSOR_LIMIT_FRC_TYPES = frozenset({SensorType.JOINTLIMITFRC, SensorType.TENDONLIMITFRC})
_SENSOR_SUBTREE_VEL_TYPES = frozenset({SensorType.SUBTREELINVEL, SensorType.SUBTREEANGMOM})
_SENSOR_RNE_POSTCONSTRAINT_TYPES = frozenset(
    {SensorType.ACCELEROMETER, SensorType.FORCE, SensorType.TORQUE, SensorType.FRAMELINACC, SensorType.FRAMEANGACC}
)
_DERIVED_GEOM_PLUGIN_FIELDS = frozenset({"plugin", "plugin_attr", "geom_plugin_index"})


def _int_attr(obj: object, name: str, default: int = 0) -> int:
    return int(getattr(obj, name, default))


def _float_nested_attr(obj: object, parent: str, name: str, default: float) -> float:
    nested = getattr(obj, parent, None)
    if nested is None:
        return default
    return float(getattr(nested, name, default))


def _nested_attr(obj: object, parent: str, name: str, default: Any = None) -> Any:
    nested = getattr(obj, parent, None)
    if nested is None:
        return default
    return getattr(nested, name, default)


def _impratio_invsqrt_attr(obj: object, default: Any = None) -> Any:
    value = _nested_attr(obj, "opt", "impratio_invsqrt", None)
    if value is not None:
        return value
    impratio = _nested_attr(obj, "opt", "impratio", None)
    if impratio is None:
        return default
    return 1.0 / np.sqrt(np.maximum(impratio, 1.0e-15))


def _contact_sensor_maxmatch(source: object) -> int:
    import mujoco  # type: ignore[import-not-found]

    numeric_id = mujoco.mj_name2id(
        source,
        mujoco.mjtObj.mjOBJ_NUMERIC,
        "contact_sensor_maxmatch",
    )
    if numeric_id < 0:
        return 64
    address = int(source.numeric_adr[numeric_id])
    return int(source.numeric_data[address])


def _round_up(x: int, multiple: int) -> int:
    return ((x + multiple - 1) // multiple) * multiple


def _default_capacity_bucket(value: float) -> int:
    idx = int(np.searchsorted(_DEFAULT_CAPACITY_BUCKETS, value))
    if idx >= len(_DEFAULT_CAPACITY_BUCKETS):
        raise ValueError(f"default capacity request {value} exceeds max bucket {_DEFAULT_CAPACITY_BUCKETS[-1]}")
    return int(_DEFAULT_CAPACITY_BUCKETS[idx])


def _source_int_array(source: object, name: str, length: int, default: int = 0) -> np.ndarray:
    value = getattr(source, name, None)
    if value is None:
        return np.full(length, default, dtype=np.int32)
    array = np.asarray(value, dtype=np.int32)
    if array.size == 0 and length != 0:
        return np.full(length, default, dtype=np.int32)
    return array.reshape(-1)[:length]


def _source_float_array(source: object, name: str, length: int, default: float = 0.0) -> np.ndarray:
    value = getattr(source, name, None)
    if value is None:
        return np.full(length, default, dtype=np.float32)
    array = np.asarray(value, dtype=np.float32)
    if array.size == 0 and length != 0:
        return np.full(length, default, dtype=np.float32)
    return array.reshape(-1)[:length]


def _source_nmaxcondim(source: object) -> int:
    condim_arrays = [np.array([0], dtype=np.int32)]
    for name in ("geom_condim", "pair_dim"):
        value = getattr(source, name, None)
        if value is not None:
            condim_arrays.append(np.asarray(value, dtype=np.int32).reshape(-1))
    if int(getattr(source, "nflex", 0)) > 0:
        value = getattr(source, "flex_condim", None)
        if value is not None:
            condim_arrays.append(np.asarray(value, dtype=np.int32).reshape(-1))
    return int(np.concatenate(condim_arrays).max())


def _upper_tri_index(n: int, i: int, j: int) -> int:
    if j < i:
        i, j = j, i
    return (i * (2 * n - i - 3)) // 2 + j - 1


def _geom_trid_index(i: int, j: int) -> int:
    if j < i:
        i, j = j, i
    geom_type_count = len(GeomType)
    return (i * (2 * geom_type_count - i - 1)) // 2 + j


def _has_sdf_geometry(source: object) -> bool:
    if isinstance(source, Model):
        return bool(source.has_sdf_geom)
    return bool(np.any(np.asarray(getattr(source, "geom_type", []), dtype=np.int32) == int(GeomType.SDF)))


def _host_array(value: object, dtype: object | None = None) -> np.ndarray:
    if isinstance(value, ek.EkArray):
        arr = value.numpy()
        return np.asarray(arr, dtype=dtype) if dtype is not None else np.asarray(arr)
    return np.asarray(value, dtype=dtype) if dtype is not None else np.asarray(value)


def _default_nconmax(mjm: object, mjd: object | None = None) -> int:
    has_sdf = _has_sdf_geometry(mjm)
    has_flex = int(getattr(mjm, "nflex", 0)) > 0
    nv = int(getattr(mjm, "nv", 0))
    nhfield = int(getattr(mjm, "nhfield", 0))
    current_ncon = int(getattr(mjd, "ncon", 0) or 0) if mjd is not None else 0
    estimate = max(nv * 0.35 * (nhfield > 0) * 10 + 45, 256 * has_flex, 64 * has_sdf, current_ncon)
    return _default_capacity_bucket(float(estimate))


def _default_njmax(mjm: object, mjd: object | None = None) -> int:
    has_sdf = _has_sdf_geometry(mjm)
    has_flex = int(getattr(mjm, "nflex", 0)) > 0
    nv = int(getattr(mjm, "nv", 0))
    nhfield = int(getattr(mjm, "nhfield", 0))
    current_nefc = int(getattr(mjd, "nefc", 0) or 0) if mjd is not None else 0
    estimate = max(nv * 2.26 * (nhfield > 0) * 18 + 53, 512 * has_flex, 256 * has_sdf, current_nefc)
    return _default_capacity_bucket(float(estimate))


def _body_pair_nnz(mjm: object, body1: int, body2: int) -> int:
    """Return the number of unique DOFs in two body ancestor chains."""
    weldid = getattr(mjm, "body_weldid", None)
    if weldid is not None:
        weldid = _host_array(weldid, np.int32)
        body1 = int(weldid[body1])
        body2 = int(weldid[body2])
    body_dofadr = _host_array(getattr(mjm, "body_dofadr"), np.int32)
    body_dofnum = _host_array(getattr(mjm, "body_dofnum"), np.int32)
    dof_parentid = _host_array(getattr(mjm, "dof_parentid"), np.int32)
    da1 = int(body_dofadr[body1]) + int(body_dofnum[body1]) - 1
    da2 = int(body_dofadr[body2]) + int(body_dofnum[body2]) - 1
    count = 0
    while da1 >= 0 or da2 >= 0:
        dofid = max(da1, da2)
        if da1 == dofid:
            da1 = int(dof_parentid[da1])
        if da2 == dofid:
            da2 = int(dof_parentid[da2])
        count += 1
    return count


def _default_njmax_nnz(mjm: object, nconmax: int, njmax: int) -> int:
    """Estimate sparse constraint Jacobian capacity for a host model.

    This is the same conservative estimate used by MuJoCo Warp: all equality,
    friction and limit rows are assumed active, while contact rows use the
    largest support among enabled collision pairs (including flex contacts).
    ``nconmax`` is part of the public helper signature but intentionally does
    not enter the estimate; contacts are bounded by ``njmax`` rows.
    """
    del nconmax
    nv = int(getattr(mjm, "nv", 0))
    if nv <= 0 or njmax <= 0:
        return 0

    eq_type = _host_array(getattr(mjm, "eq_type", ()), np.int32).reshape(-1)
    eq_obj1id = _host_array(getattr(mjm, "eq_obj1id", ()), np.int32).reshape(-1)
    eq_obj2id = _host_array(getattr(mjm, "eq_obj2id", ()), np.int32).reshape(-1)
    eq_objtype = _host_array(getattr(mjm, "eq_objtype", ()), np.int32).reshape(-1)
    site_bodyid = _host_array(getattr(mjm, "site_bodyid", ()), np.int32).reshape(-1)
    tendon_rownnz = _host_array(getattr(mjm, "ten_J_rownnz", ()), np.int32).reshape(-1)
    ten_J_rowadr = _host_array(getattr(mjm, "ten_J_rowadr", ()), np.int32).reshape(-1)
    ten_J_colind = _host_array(getattr(mjm, "ten_J_colind", ()), np.int32).reshape(-1)
    flex_edgeadr = _host_array(getattr(mjm, "flex_edgeadr", ()), np.int32).reshape(-1)
    flex_edgenum = _host_array(getattr(mjm, "flex_edgenum", ()), np.int32).reshape(-1)
    flexedge_J_rownnz = _host_array(getattr(mjm, "flexedge_J_rownnz", ()), np.int32).reshape(-1)

    def _eq_bodies(eqid: int) -> tuple[int, int]:
        obj1 = int(eq_obj1id[eqid])
        obj2 = int(eq_obj2id[eqid])
        if int(eq_objtype[eqid]) == int(ObjType.SITE):
            return int(site_bodyid[obj1]), int(site_bodyid[obj2])
        return obj1, obj2

    total_nnz = 0
    for eqid in range(int(getattr(mjm, "neq", 0))):
        eqtype = int(eq_type[eqid])
        if eqtype == int(EqType.CONNECT):
            total_nnz += 3 * _body_pair_nnz(mjm, *_eq_bodies(eqid))
        elif eqtype == int(EqType.WELD):
            total_nnz += 6 * _body_pair_nnz(mjm, *_eq_bodies(eqid))
        elif eqtype == int(EqType.JOINT):
            total_nnz += 2 if int(eq_obj2id[eqid]) >= 0 else 1
        elif eqtype == int(EqType.TENDON):
            obj1id = int(eq_obj1id[eqid])
            obj2id = int(eq_obj2id[eqid])
            rownnz1 = int(tendon_rownnz[obj1id]) if 0 <= obj1id < int(mjm.ntendon) else 0
            if 0 <= obj2id < int(mjm.ntendon):
                rowadr1 = int(ten_J_rowadr[obj1id])
                rowadr2 = int(ten_J_rowadr[obj2id])
                rownnz2 = int(tendon_rownnz[obj2id])
                columns = set(int(ten_J_colind[rowadr1 + j]) for j in range(rownnz1))
                columns.update(int(ten_J_colind[rowadr2 + j]) for j in range(rownnz2))
                total_nnz += len(columns)
            else:
                total_nnz += rownnz1
        elif eqtype == int(EqType.FLEX):
            obj1id = int(eq_obj1id[eqid])
            if 0 <= obj1id < int(mjm.nflex):
                edge_start = int(flex_edgeadr[obj1id])
                edge_count = int(flex_edgenum[obj1id])
                total_nnz += int(flexedge_J_rownnz[edge_start : edge_start + edge_count].sum())

    dof_frictionloss = _host_array(getattr(mjm, "dof_frictionloss", ()), np.float32)
    if dof_frictionloss.ndim > 1:
        dof_frictionloss = np.max(dof_frictionloss, axis=0)
    dof_frictionloss = dof_frictionloss.reshape(-1)
    total_nnz += int(np.count_nonzero(dof_frictionloss > 0.0))
    tendon_frictionloss = _host_array(getattr(mjm, "tendon_frictionloss", ()), np.float32)
    if tendon_frictionloss.ndim > 1:
        tendon_frictionloss = np.max(tendon_frictionloss, axis=0)
    tendon_frictionloss = tendon_frictionloss.reshape(-1)
    for tendon_id in range(min(int(mjm.ntendon), tendon_frictionloss.size)):
        if tendon_frictionloss[tendon_id] > 0.0 and tendon_id < tendon_rownnz.size:
            total_nnz += int(tendon_rownnz[tendon_id])

    jnt_limited = _host_array(getattr(mjm, "jnt_limited", ()), bool).reshape(-1)
    jnt_type = _host_array(getattr(mjm, "jnt_type", ()), np.int32).reshape(-1)
    for joint_id in np.flatnonzero(jnt_limited):
        if joint_id >= jnt_type.size:
            continue
        if int(jnt_type[joint_id]) == int(JointType.BALL):
            total_nnz += 3
        elif int(jnt_type[joint_id]) in (int(JointType.SLIDE), int(JointType.HINGE)):
            total_nnz += 1
    tendon_limited = _host_array(getattr(mjm, "tendon_limited", ()), bool).reshape(-1)
    total_nnz += int(tendon_rownnz[: min(int(mjm.ntendon), tendon_limited.size)][tendon_limited[: int(mjm.ntendon)]].sum())

    max_contact_nnz = 0
    geom_bodyid = _host_array(getattr(mjm, "geom_bodyid", ()), np.int32).reshape(-1)
    pair_geom1 = _host_array(getattr(mjm, "pair_geom1", ()), np.int32).reshape(-1)
    pair_geom2 = _host_array(getattr(mjm, "pair_geom2", ()), np.int32).reshape(-1)
    for pairid in range(int(getattr(mjm, "npair", 0))):
        geom1 = int(pair_geom1[pairid])
        geom2 = int(pair_geom2[pairid])
        max_contact_nnz = max(max_contact_nnz, _body_pair_nnz(mjm, int(geom_bodyid[geom1]), int(geom_bodyid[geom2])))

    body_pair_seen: set[tuple[int, int]] = set()
    geom_contype = _host_array(getattr(mjm, "geom_contype", ()), np.int32).reshape(-1)
    geom_conaffinity = _host_array(getattr(mjm, "geom_conaffinity", ()), np.int32).reshape(-1)
    body_weldid = _host_array(getattr(mjm, "body_weldid", ()), np.int32).reshape(-1)
    for geom1 in range(int(getattr(mjm, "ngeom", 0))):
        body1 = int(geom_bodyid[geom1])
        for geom2 in range(geom1 + 1, int(getattr(mjm, "ngeom", 0))):
            body2 = int(geom_bodyid[geom2])
            if body1 == body2 or (body_weldid[body1] == 0 and body_weldid[body2] == 0):
                continue
            body_pair = (min(body1, body2), max(body1, body2))
            if body_pair in body_pair_seen:
                continue
            if not ((geom_contype[geom1] & geom_conaffinity[geom2]) or (geom_contype[geom2] & geom_conaffinity[geom1])):
                continue
            body_pair_seen.add(body_pair)
            max_contact_nnz = max(max_contact_nnz, _body_pair_nnz(mjm, body1, body2))

    flex_contype = _host_array(getattr(mjm, "flex_contype", ()), np.int32).reshape(-1)
    flex_conaffinity = _host_array(getattr(mjm, "flex_conaffinity", ()), np.int32).reshape(-1)
    flex_selfcollide = _host_array(getattr(mjm, "flex_selfcollide", ()), bool).reshape(-1)
    flex_vertadr = _host_array(getattr(mjm, "flex_vertadr", ()), np.int32).reshape(-1)
    flex_vertnum = _host_array(getattr(mjm, "flex_vertnum", ()), np.int32).reshape(-1)
    flex_vertbodyid = _host_array(getattr(mjm, "flex_vertbodyid", ()), np.int32).reshape(-1)
    for flex_id in range(int(getattr(mjm, "nflex", 0))):
        if flex_id >= flex_contype.size:
            continue
        flex_bodies = {
            int(flex_vertbodyid[int(flex_vertadr[flex_id]) + vertex_offset])
            for vertex_offset in range(int(flex_vertnum[flex_id]))
            if int(flex_vertadr[flex_id]) + vertex_offset < flex_vertbodyid.size
        }
        geom_bodies = {
            int(geom_bodyid[geom_id])
            for geom_id in range(int(getattr(mjm, "ngeom", 0)))
            if (flex_contype[flex_id] & geom_conaffinity[geom_id]) or (geom_contype[geom_id] & flex_conaffinity[flex_id])
        }
        for flex_body in flex_bodies:
            for geom_body in geom_bodies:
                if flex_body != geom_body:
                    max_contact_nnz = max(max_contact_nnz, _body_pair_nnz(mjm, flex_body, geom_body))
        if flex_id < flex_selfcollide.size and flex_selfcollide[flex_id]:
            flex_body_list = sorted(flex_bodies)
            for index, body1 in enumerate(flex_body_list):
                for body2 in flex_body_list[index + 1 :]:
                    max_contact_nnz = max(max_contact_nnz, _body_pair_nnz(mjm, body1, body2))

    total_nnz += int(njmax) * max_contact_nnz
    return int(min(max(total_nnz, 1), int(njmax) * nv))


def _resolve_batch_size(
    na: int | None,
    n: int | None,
    nworld: int,
    default: int,
) -> int:
    if na is not None:
        return int(na)
    if n is not None:
        return int(n) * int(nworld)
    return int(default)


def _is_sparse_model(model: Model) -> bool:
    return bool(getattr(model, "is_sparse", False))


def _is_sparse_source(source: object) -> bool:
    if hasattr(source, "is_sparse"):
        return bool(getattr(source, "is_sparse"))
    opt = getattr(source, "opt", None)
    jacobian = getattr(opt, "jacobian", None)
    try:
        import mujoco  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        mujoco = None  # type: ignore[assignment]

    if jacobian is None:
        return False
    auto_value = 2
    sparse_value = 1
    if mujoco is not None and hasattr(mujoco, "mjtJacobian"):
        auto_value = int(mujoco.mjtJacobian.mjJAC_AUTO)
        sparse_value = int(mujoco.mjtJacobian.mjJAC_SPARSE)
    if int(jacobian) == auto_value:
        return int(getattr(source, "nv", 0)) > 32
    if mujoco is not None and hasattr(mujoco, "mj_isSparse"):
        return bool(mujoco.mj_isSparse(source))
    return int(jacobian) == sparse_value


def is_sparse(mjm: object) -> bool:
    """Return whether a host or formal model uses a sparse Jacobian."""
    if isinstance(mjm, Model):
        return _is_sparse_model(mjm)
    return _is_sparse_source(mjm)


def _m_blocks(mjm: object) -> list[tuple[int, int]]:
    """Return the contiguous kinematic-tree diagonal blocks of M."""
    return [
        (int(address), int(size))
        for address, size in zip(_host_array(mjm.tree_dofadr), _host_array(mjm.tree_dofnum))
        if int(size) > 0
    ]


def _m_allow_dense(mjm: object) -> bool:
    """Return whether packed dense factors are valid for any M block."""
    return not (
        int(getattr(mjm, "ntendon", 0))
        and np.any(_host_array(getattr(mjm, "tendon_armature", ()), np.float32))
    )


def m_block_layout(mjm: object) -> dict[str, object]:
    """Classify M blocks into simple, packed-dense, and sparse factors."""
    nv = int(mjm.nv)
    blocks = _m_blocks(mjm)
    allow_dense = _m_allow_dense(mjm)
    rownnz = _host_array(mjm.M_rownnz, np.int32).reshape(nv)
    dof_adr = np.zeros(nv, dtype=np.int32)
    dof_dense = np.zeros(nv, dtype=np.int32)
    dof_simple = np.zeros(nv, dtype=np.int32)
    dense_blocks: list[tuple[int, int]] = []
    offset = 0
    has_sparse = False
    for start, size in blocks:
        coupled = bool(np.max(rownnz[start : start + size], initial=0) > 1)
        if not coupled:
            dof_simple[start : start + size] = 1
        elif allow_dense and size <= M_BLOCK_DENSE_MAX:
            dense_blocks.append((start, size))
            dof_adr[start : start + size] = offset
            dof_dense[start : start + size] = 1
            offset += size * size
        else:
            has_sparse = True
    return {
        "total": offset,
        "dof_adr": dof_adr,
        "blocks": blocks,
        "dense_blocks": dense_blocks,
        "dof_dense": dof_dense,
        "dof_simple": dof_simple,
        "has_dense": bool(dense_blocks),
        "has_simple": bool(dof_simple.any()),
        "has_sparse": has_sparse,
    }


def _filter_tri_geoms(
    mjm: object,
    v0: int,
    v1: int,
    v2: int,
    geomids: np.ndarray,
    filterparent: bool,
) -> np.ndarray:
    """Vectorized exclusion check for one flex triangle against geoms."""
    bodyids = np.asarray(mjm.flex_vertbodyid, dtype=np.int32)[[v0, v1, v2]]
    weldids = np.asarray(mjm.body_weldid, dtype=np.int32)[bodyids]
    geom_bodyids = np.asarray(mjm.geom_bodyid, dtype=np.int32)[geomids]
    geom_weldids = np.asarray(mjm.body_weldid, dtype=np.int32)[geom_bodyids]

    excluded = np.any(geom_weldids[:, None] == weldids[None, :], axis=1)
    if filterparent:
        body_parentid = np.asarray(mjm.body_parentid, dtype=np.int32)
        body_weldid = np.asarray(mjm.body_weldid, dtype=np.int32)
        parent_weldids = body_weldid[body_parentid[weldids]]
        geom_parent_weldids = body_weldid[body_parentid[geom_weldids]]
        related = (
            (geom_weldids[:, None] != 0)
            & (weldids[None, :] != 0)
            & (
                (geom_weldids[:, None] == parent_weldids[None, :])
                | (weldids[None, :] == geom_parent_weldids[:, None])
            )
        )
        excluded |= np.any(related, axis=1)

    signatures = (bodyids[:, None] << 16) + geomids[None, :]
    excluded |= np.any(np.isin(signatures, np.asarray(mjm.exclude_signature)), axis=0)
    return excluded


def round_up(x: int, multiple: int) -> int:
    """Round ``value`` up to the next multiple, matching Warp's helper."""
    if multiple <= 0:
        raise ValueError(f"multiple must be positive, got {multiple}")
    return ((int(x) + int(multiple) - 1) // int(multiple)) * int(multiple)


def upper_tri_index(n: int, i: int, j: int) -> int:
    """Return the packed upper-triangular index used by MuJoCo."""
    if j < i:
        i, j = j, i
    return (i * (2 * n - i - 3)) // 2 + j - 1


def geom_trid_index(i: int, j: int) -> int:
    """Return the triangular geom-type pair index."""
    if j < i:
        i, j = j, i
    geom_type_count = len(GeomType)
    return (i * (2 * geom_type_count - i - 1)) // 2 + j


def _get_padded_sizes(nv: int, njmax: int, is_sparse: bool, tile_size: int) -> tuple[int, int]:
    """Compute the padded ``njmax`` and ``nv`` sizes used by tiled kernels."""
    njmax_padded = round_up(njmax, tile_size)
    nv_padded = round_up(nv, tile_size) if is_sparse or nv > 32 else round_up(nv, 4)
    return njmax_padded, nv_padded


def _create_array(
    data: Any,
    spec: object,
    sizes: dict[str, int],
    batch_size: int = 1,
    *,
    device: str | None = None,
) -> ek.EkArray | None:
    """Create an Ektro array from a field specification.

    A leading ``*`` in a Model field denotes an optional shared batch.  The
    Warp API defaults that batch to one and broadcasts the host value when a
    larger ``batch_size`` is requested.  Keep the same private batched marker
    used by the JAX bridge while materialising explicit Ektro shapes.
    """
    spec_shape = tuple(getattr(spec, "shape", ()))
    if not spec_shape:
        if data is None:
            return None
        kwargs = _device_kwargs(device)
        return ek.array(np.asarray(data), dtype=spec.dtype, **kwargs)

    shape = tuple(
        int(batch_size) if dim == "*" else (int(sizes[dim]) if isinstance(dim, str) else int(dim))
        for dim in spec_shape
    )
    is_batched = spec_shape[0] in ("*", "nworld")
    element_shape = tuple(getattr(spec.dtype, "_ek_shape", ()))
    target_shape = shape + element_shape
    if data is None:
        kwargs = _device_kwargs(device)
        result = ek.zeros(target_shape, dtype=spec.dtype, **kwargs)
    else:
        values = np.asarray(data)
        if is_batched and shape[0] != 1:
            tail_shape = target_shape[1:]
            if values.shape != target_shape:
                if values.size == int(np.prod(tail_shape, dtype=np.int64)):
                    values = values.reshape(tail_shape)
                values = np.broadcast_to(values, target_shape).copy()
        elif values.shape != target_shape and values.size == int(np.prod(target_shape, dtype=np.int64)):
            values = values.reshape(target_shape)
        kwargs = _device_kwargs(device)
        result = ek.array(values, dtype=spec.dtype, **kwargs)

    if is_batched:
        result._is_batched = True
        if int(result.shape[0]) == 1:
            result.strides = (0,) + result.strides[1:]
    return result


def _create_constraint(
    mjm: object,
    nworld: int,
    njmax: int,
    njmax_nnz: int,
    sizes: dict[str, int],
    island_enabled: bool,
    mjd: object | None = None,
) -> Constraint:
    """Allocate the reference constraint layout for a formal model."""
    model = mjm if isinstance(mjm, Model) else put_model(mjm)
    local_sizes = dict(sizes)
    local_sizes.setdefault("nworld", int(nworld))
    local_sizes.setdefault("njmax", int(njmax))
    local_sizes.setdefault("njmax_nnz", int(njmax_nnz))
    local_sizes.setdefault("nv", int(model.nv))
    local_sizes.setdefault("nC", int(model.nC))
    local_sizes.setdefault("nmaxcondim", int(getattr(model, "nmaxcondim", 1)))
    local_sizes.setdefault("nmaxpyramid", max(1, 2 * (local_sizes["nmaxcondim"] - 1)))
    device = str(getattr(model.geom_type, "device", "cpu"))
    constraint = _allocate_constraint(
        local_sizes,
        is_sparse=is_sparse(model),
        island_enabled=island_enabled,
        device=device,
    )
    if mjd is not None:
        # Warp seeds the non-Jacobian constraint fields from the host data when
        # this helper is used by put_data.  Keep that behavior available to
        # direct callers as well; the Jacobian storage is normalized separately
        # by _copy_imported_constraint_state.
        nefc = min(int(getattr(mjd, "nefc", 0) or 0), int(njmax))
        for name in ("type", "id", "pos", "margin", "D", "vel", "aref", "frictionloss", "force"):
            source = getattr(mjd, f"efc_{name}", None)
            if source is None:
                continue
            values = np.asarray(source)
            target = np.zeros(tuple(getattr(constraint, name).shape), dtype=values.dtype)
            if nefc:
                target[:, :nefc] = values[:nefc]
            setattr(constraint, name, ek.array(target, dtype=getattr(constraint, name).dtype, device=device))
    return constraint


def _allocate_island_arrays(
    mjm: object,
    d: Data,
    nworld: int,
    njmax: int,
    island_enabled: bool,
    mjd: object,
) -> Data:
    """Allocate island fields with the same disabled/enabled layout as Warp."""
    device = d.qpos.device
    ntree_size = int(mjm.ntree) if island_enabled else 0
    nv_size = int(mjm.nv) if island_enabled else 0
    njmax_size = int(njmax) if island_enabled else 0

    source_nisland = int(getattr(mjd, "nisland", 0) or 0) if mjd is not None else 0
    d.nisland = ek.array(np.full((int(nworld),), source_nisland, dtype=np.int32), dtype=ek.int32, device=device)
    source_tree = getattr(mjd, "tree_island", None) if mjd is not None else None
    source_dof = getattr(mjd, "dof_island", None) if mjd is not None else None
    if island_enabled and source_tree is not None:
        tree_values = np.asarray(source_tree, dtype=np.int32).reshape((int(mjm.ntree),))
        dof_values = np.asarray(source_dof, dtype=np.int32).reshape((int(mjm.nv),))
        d.tree_island = ek.array(np.tile(tree_values, (int(nworld), 1)), dtype=ek.int32, device=device)
        d.dof_island = ek.array(np.tile(dof_values, (int(nworld), 1)), dtype=ek.int32, device=device)
    else:
        d.tree_island = ek.zeros((int(nworld), ntree_size), dtype=ek.int32, device=device)
        d.dof_island = ek.zeros((int(nworld), nv_size), dtype=ek.int32, device=device)

    for name in ("island_dofadr", "island_idofadr", "island_nv", "island_nefc", "island_ne", "island_nf", "island_efcadr"):
        setattr(d, name, ek.zeros((int(nworld), ntree_size), dtype=ek.int32, device=device))
    d.nidof = ek.zeros((int(nworld) if island_enabled else 0,), dtype=ek.int32, device=device)
    for name in ("map_dof2idof", "map_idof2dof", "dof_islandid"):
        setattr(d, name, ek.zeros((int(nworld), nv_size), dtype=ek.int32, device=device))
    for name in ("map_efc2iefc", "map_iefc2efc", "efc_islandid"):
        setattr(d, name, ek.zeros((int(nworld), njmax_size), dtype=ek.int32, device=device))
    for name in ("iqacc", "iqacc_smooth", "iqfrc_smooth", "iqfrc_constraint"):
        setattr(d, name, ek.zeros((int(nworld), nv_size), dtype=ek.float32, device=device))
    return d


def _resolve_device(device: str | None, model: object | None = None) -> str:
    if device is not None:
        return str(device)
    if isinstance(model, Model):
        qpos0 = getattr(model, "qpos0", None)
        if qpos0 is not None and hasattr(qpos0, "device"):
            return str(qpos0.device)
    return str(ek.auto_backend_device())


def create_render_context(
    mjm: mujoco.MjModel,
    nworld: int = 1,
    cam_res: list[tuple[int, int]] | tuple[int, int] | None = None,
    render_rgb: list[bool] | bool | None = None,
    render_depth: list[bool] | bool | None = None,
    render_seg: list[bool] | bool | None = None,
    use_textures: bool = True,
    use_shadows: bool = False,
    use_ambient_lighting: bool = True,
    enabled_geom_groups: Sequence[int] = (0, 1, 2),
    cam_active: Sequence[bool] | None = None,
    background_color: tuple[float, float, float, float] = (0.1, 0.1, 0.2, 1.0),
    flex_render_smooth: bool = True,
    use_precomputed_rays: bool = True,
    render_skybox: bool = False,
    enable_backface_culling: bool = True,
    enable_specular: bool = True,
    enable_emission: bool = True,
    enable_per_light_ambient: bool = True,
    *,
    m: Model | None = None,
    resource_geom_groups: Sequence[int] | None = None,
    device: str | None = None,
) -> RenderContext:
    """Create a render context on device."""
    from mujoco_ektro._src.render import create_render_context as _create_render_context

    resolved_device = _resolve_device(device, m)
    background = tuple(background_color[:3])

    return _create_render_context(
        mjm,
        nworld=nworld,
        cam_res=cam_res,
        render_rgb=render_rgb,
        render_depth=render_depth,
        render_seg=render_seg,
        enabled_geom_groups=enabled_geom_groups,
        resource_geom_groups=resource_geom_groups,
        cam_active=cam_active,
        m=m,
        device=resolved_device,
        flex_render_smooth=flex_render_smooth,
        use_precomputed_rays=use_precomputed_rays,
        use_textures=use_textures,
        render_skybox=render_skybox,
        use_shadows=use_shadows,
        use_ambient_lighting=use_ambient_lighting,
        enable_backface_culling=enable_backface_culling,
        enable_specular=enable_specular,
        enable_emission=enable_emission,
        enable_per_light_ambient=enable_per_light_ambient,
        background_color=background,
    )


def _model_sizes(
    model: Model,
    *,
    nworld: int = 1,
    nconmax: int | None = None,
    njmax: int | None = None,
    njmax_nnz: int | None = None,
    naconmax: int | None = None,
    naccdmax: int | None = None,
) -> dict[str, int]:
    if nworld < 1:
        raise ValueError(f"nworld must be >= 1, got {nworld}")

    resolved_nconmax = 0 if nconmax is None else int(nconmax)
    resolved_njmax = 0 if njmax is None else int(njmax)
    if resolved_nconmax < 0:
        raise ValueError(f"nconmax must be >= 0, got {resolved_nconmax}")
    if resolved_njmax < 0:
        raise ValueError(f"njmax must be >= 0, got {resolved_njmax}")

    is_sparse = _is_sparse_model(model)
    tile_size = TILE_SIZE_JTDAJ_SPARSE if is_sparse else TILE_SIZE_JTDAJ_DENSE
    njmax_pad, nv_pad = _get_padded_sizes(model.nv, resolved_njmax, is_sparse, tile_size)
    resolved_naconmax = resolved_nconmax * nworld if naconmax is None else int(naconmax)
    resolved_naccdmax = resolved_naconmax if naccdmax is None else int(naccdmax)
    if resolved_naconmax < 0:
        raise ValueError(f"naconmax must be >= 0, got {resolved_naconmax}")
    if resolved_naccdmax < 0:
        raise ValueError(f"naccdmax must be >= 0, got {resolved_naccdmax}")
    if resolved_naccdmax > resolved_naconmax:
        raise ValueError(f"naccdmax ({resolved_naccdmax}) must be <= naconmax ({resolved_naconmax})")
    resolved_njmax_nnz = resolved_njmax * int(model.nv) if njmax_nnz is None else int(njmax_nnz)
    if resolved_njmax_nnz < 0:
        raise ValueError(f"njmax_nnz must be >= 0, got {resolved_njmax_nnz}")
    nmaxcondim = max(1, int(getattr(model, "nmaxcondim", 0)))

    sizes = {"*": 1, "nworld": nworld}
    model_hints = get_type_hints(Model)
    for field in dataclasses.fields(Model):
        if model_hints[field.name] is int:
            sizes[field.name] = int(getattr(model, field.name))

    sizes.update(
        {
            "naconmax": resolved_naconmax,
            "naccdmax": resolved_naccdmax,
            "njmax": resolved_njmax,
            "njmax_pad": njmax_pad,
            "njmax_nnz": resolved_njmax_nnz,
            "nv_pad": nv_pad,
            "nmaxcondim": nmaxcondim,
            "nmaxpyramid": max(1, 2 * (nmaxcondim - 1)),
        }
    )
    return sizes


def _shape_from_spec(spec: object, sizes: dict[str, int]) -> tuple[int, ...]:
    shape = getattr(spec, "shape", None)
    if shape is None:
        ndim = int(getattr(spec, "ndim", 1))
        return tuple(0 for _ in range(ndim))

    resolved = []
    for item in tuple(shape):
        if isinstance(item, str):
            resolved.append(int(sizes[item]))
        else:
            resolved.append(int(item))
    return tuple(resolved)


def _is_array_spec(typ: object) -> bool:
    if isinstance(typ, type) and issubclass(typ, ArraySpec):
        return True
    return type(typ).__name__ == "ArrayAnnotation" and hasattr(typ, "dtype") and hasattr(typ, "ndim")


def _zero_array(spec: object, sizes: dict[str, int], *, device: str | None = None, shape: tuple[int, ...] | None = None):
    kwargs = {} if device is None else {"device": device}
    return ek.zeros(shape or _shape_from_spec(spec, sizes), dtype=spec.dtype, **kwargs)


def _shape_size(shape: tuple[int, ...]) -> int:
    size = 1
    for item in shape:
        size *= item
    return size


def _model_world_array(value: ek.EkArray, spec: object) -> ek.EkArray:
    shape = tuple(getattr(spec, "shape", ()))
    if not shape or shape[0] != "*":
        return value

    broadcast = value[:]
    broadcast._is_batched = True
    broadcast.strides = (0,) + broadcast.strides[1:]
    return broadcast


def _reshape_value_to_spec(value: Any, spec: object, sizes: dict[str, int]) -> Any:
    array = np.asarray(value)
    expected_shape = _shape_from_spec(spec, sizes)
    element_shape = tuple(getattr(spec.dtype, "_ek_shape", ()))
    expected_storage_shape = expected_shape + element_shape

    if array.size == 0:
        return None
    if element_shape and array.shape != expected_storage_shape and array.size == _shape_size(expected_storage_shape):
        return array.reshape(expected_storage_shape)
    if not element_shape and array.shape != expected_shape and array.size == _shape_size(expected_shape):
        return array.reshape(expected_shape)
    return value


def _value_array(
    value: Any,
    spec: object,
    sizes: dict[str, int],
    *,
    device: str | None = None,
    batch_size: int = 1,
):
    return _create_array(value, spec, sizes, batch_size=batch_size, device=device)


def _decode_plugin_attr_values(source: object, plugin_id: int, width: int) -> list[float]:
    start = int(source.plugin_attradr[plugin_id])
    stop = int(source.plugin_attradr[plugin_id + 1]) if plugin_id + 1 < int(source.nplugin) else len(source.plugin_attr)
    raw_values = np.asarray(source.plugin_attr[start:stop]).reshape(-1)
    attr_values: list[float] = []
    current: list[int] = []
    for raw_value in raw_values:
        value = int(raw_value)
        if value != 0:
            current.append(value)
            continue
        if current:
            attr_values.append(float("".join(chr(char) for char in current)))
            current = []
    if len(attr_values) > width:
        raise ValueError(f"Plugin has {len(attr_values)} attributes, which exceeds the maximum of {width}.")
    return attr_values + [0.0] * (width - len(attr_values))


def _fill_geom_plugin_fields(model: Model, source: object, *, device: str | None = None) -> None:
    geom_plugin_index = np.full(model.ngeom, -1, dtype=np.int32)
    plugin_ids: list[int] = []
    plugin_attrs: list[list[float]] = []

    for geomid in range(model.ngeom):
        plugin_id = int(source.geom_plugin[geomid])
        if plugin_id == -1:
            continue
        geom_plugin_index[geomid] = len(plugin_ids)
        plugin_ids.append(int(source.plugin[plugin_id]))
        plugin_attrs.append(_decode_plugin_attr_values(source, plugin_id, _NPLUGINATTR))

    kwargs = _device_kwargs(device)
    attr_storage = np.asarray(plugin_attrs, dtype=np.float32).reshape((model.nplugin, _NPLUGINATTR))
    model.plugin = ek.array(np.asarray(plugin_ids, dtype=np.int32), dtype=ek.int32, **kwargs)
    model.plugin_attr = ek.array(attr_storage, dtype=vec128, **kwargs)
    model.geom_plugin_index = ek.array(geom_plugin_index, dtype=ek.int32, **kwargs)


def _allocate_contact(sizes: dict[str, int], *, nflex: int, device: str) -> Contact:
    hints = get_type_hints(Contact)
    kwargs = {}
    for field in dataclasses.fields(Contact):
        spec = hints[field.name]
        if field.name in ("flex", "elem", "vert") and nflex == 0:
            kwargs[field.name] = ek.zeros((0,), dtype=spec.dtype, device=device)
        else:
            kwargs[field.name] = _zero_array(spec, sizes, device=device)
    if sizes["naconmax"] > 0:
        kwargs["efc_address"] = ek.array(
            np.full((sizes["naconmax"], sizes["nmaxpyramid"]), -1, dtype=np.int32),
            dtype=ek.int32,
            device=device,
        )
    return Contact(**kwargs)


def _allocate_constraint(
    sizes: dict[str, int], *, is_sparse: bool, island_enabled: bool, device: str
) -> Constraint:
    hints = get_type_hints(Constraint)
    kwargs = {}
    for field in dataclasses.fields(Constraint):
        spec = hints[field.name]
        if field.name in ("J_rownnz", "J_rowadr"):
            shape = (sizes["nworld"], sizes["njmax"]) if is_sparse else (sizes["nworld"], 0)
        elif field.name == "J_colind":
            shape = (sizes["nworld"], 1, sizes["njmax_nnz"]) if is_sparse else (sizes["nworld"], 0, 0)
        elif field.name == "J":
            shape = (
                (sizes["nworld"], 1, sizes["njmax_nnz"])
                if is_sparse
                else (sizes["nworld"], sizes["njmax_pad"], sizes["nv_pad"])
            )
        elif field.name in ("itype", "iid", "iaref", "ifrictionloss", "iforce"):
            shape = (sizes["nworld"], sizes["njmax"] if island_enabled else 0)
        elif field.name in ("iJ_rownnz", "iJ_rowadr"):
            shape = (sizes["nworld"], sizes["njmax"] if island_enabled and is_sparse else 0)
        elif field.name == "iJ_colind":
            shape = (
                (sizes["nworld"], 1, sizes["njmax_nnz"] if island_enabled else 0)
                if is_sparse
                else (sizes["nworld"], 0, 0)
            )
        elif field.name == "iJ":
            shape = (
                (sizes["nworld"], 1, sizes["njmax_nnz"] if island_enabled else 0)
                if is_sparse
                else (sizes["nworld"], sizes["njmax"] if island_enabled else 0, sizes["nv"])
            )
        elif field.name in ("iD", "istate"):
            shape = (sizes["nworld"], sizes["njmax"] if island_enabled else 0)
        else:
            kwargs[field.name] = _zero_array(spec, sizes, device=device)
            continue
        kwargs[field.name] = _zero_array(spec, sizes, device=device, shape=shape)
    return Constraint(**kwargs)


def _data_array_overrides(
    sizes: dict[str, Any],
    *,
    is_sparse: bool,
) -> dict[str, tuple[int, ...]]:
    del is_sparse
    model = sizes.get("_model")
    qld_total = int(getattr(model, "qLD_block_total", 0)) if model is not None else 0
    mass_shape = (sizes["nworld"], sizes["nC"])
    sparse_tail = sizes["nC"] if bool(getattr(model, "qLD_has_sparse", False)) else 0
    factor_shape = (sizes["nworld"], qld_total + sparse_tail)
    return {
        "M": mass_shape,
        "qLD": factor_shape,
        "iqacc": (sizes["nworld"], sizes["nv"]),
        "iqacc_smooth": (sizes["nworld"], sizes["nv"]),
        "iqfrc_smooth": (sizes["nworld"], sizes["nv"]),
        "iqfrc_constraint": (sizes["nworld"], sizes["nv"]),
    }


def _allocate_data(
    model: Model,
    *,
    nworld: int,
    device: str,
    nconmax: int | None,
    njmax: int | None,
    njmax_nnz: int,
    naconmax: int,
    naccdmax: int,
) -> Data:
    if model.geom_active is not None and model.geom_active.shape[0] not in (1, nworld):
        raise ValueError(f"geom_active has {model.geom_active.shape[0]} rows; expected 1 or nworld={nworld}")
    sizes = _model_sizes(
        model,
        nworld=nworld,
        nconmax=nconmax,
        njmax=njmax,
        njmax_nnz=njmax_nnz,
        naconmax=naconmax,
        naccdmax=naccdmax,
    )
    sizes["_model"] = model
    hints = get_type_hints(Data)
    overrides = _data_array_overrides(
        sizes,
        is_sparse=bool(model.is_sparse),
    )
    kwargs: dict[str, object] = {
        "contact": _allocate_contact(sizes, nflex=int(model.nflex), device=device),
        "efc": _allocate_constraint(
            sizes,
            is_sparse=bool(model.is_sparse),
            island_enabled=ENABLE_ISLANDS,
            device=device,
        ),
        "nworld": sizes["nworld"],
        "naconmax": sizes["naconmax"],
        "naccdmax": sizes["naccdmax"],
        "njmax": sizes["njmax"],
        "njmax_pad": sizes["njmax_pad"],
        "njmax_nnz": sizes["njmax_nnz"],
    }
    for field in dataclasses.fields(Data):
        if field.name in kwargs:
            continue
        spec = hints[field.name]
        if _is_array_spec(spec):
            kwargs[field.name] = _zero_array(spec, sizes, device=device, shape=overrides.get(field.name))
    data = Data(**kwargs)
    data._tree_asleep_snapshot = ek.zeros_like(data.tree_asleep)
    _allocate_island_arrays(model, data, nworld, sizes["njmax"], ENABLE_ISLANDS, None)
    return data


def _fill_model_arrays(
    model: Model,
    source: object,
    *,
    batch_sizes: dict[str, int] | None = None,
    device: str | None = None,
) -> None:
    sizes = _model_sizes(model)
    hints = get_type_hints(Model)
    batch_sizes = batch_sizes or {}
    for field in dataclasses.fields(Model):
        if field.name in _DERIVED_GEOM_PLUGIN_FIELDS or field.name == "geom_active":
            continue
        spec = hints[field.name]
        if _is_array_spec(spec):
            setattr(
                model,
                field.name,
                _value_array(
                    getattr(source, field.name, None),
                    spec,
                    sizes,
                    device=device,
                    batch_size=batch_sizes.get(field.name, 1),
                ),
            )

    option_hints = get_type_hints(Option)
    source_opt = getattr(source, "opt", None)
    for field in dataclasses.fields(Option):
        spec = option_hints[field.name]
        if spec is int:
            value = getattr(source_opt, field.name, getattr(model.opt, field.name)) if source_opt is not None else getattr(model.opt, field.name)
            setattr(model.opt, field.name, int(value))
            continue
        if spec is bool:
            value = getattr(source_opt, field.name, getattr(model.opt, field.name)) if source_opt is not None else getattr(model.opt, field.name)
            setattr(model.opt, field.name, bool(value))
            continue
        if not _is_array_spec(spec):
            continue
        value = getattr(source_opt, field.name, None) if source_opt is not None else None
        if field.name == "impratio_invsqrt":
            value = _impratio_invsqrt_attr(source, value)
        if field.name == "tolerance" and value is not None:
            value = np.maximum(np.asarray(value, dtype=np.float32), np.float32(1.0e-6))
        setattr(model.opt, field.name, _value_array(value, spec, sizes, device=device))

    if not ENABLE_ISLANDS:
        model.opt.disableflags = int(model.opt.disableflags) | int(DisableBit.ISLAND)

    statistic_hints = get_type_hints(Statistic)
    source_stat = getattr(source, "stat", None)
    for field in dataclasses.fields(Statistic):
        spec = statistic_hints[field.name]
        if _is_array_spec(spec):
            setattr(model.stat, field.name, _value_array(getattr(source_stat, field.name, None), spec, sizes, device=device))


def _device_kwargs(device: str | None) -> dict[str, str]:
    return {} if device is None else {"device": device}


def _fill_tendon_runtime_fields(model: Model, source: object, *, device: str | None = None) -> None:
    kwargs = _device_kwargs(device)
    ntendon = int(model.ntendon)
    nwrap = int(model.nwrap)
    wrap_type = _source_int_array(source, "wrap_type", nwrap, 0)
    wrap_prm = _source_float_array(source, "wrap_prm", nwrap, 0.0)
    tendon_adr = _source_int_array(source, "tendon_adr", ntendon, 0)
    tendon_num = _source_int_array(source, "tendon_num", ntendon, 0)

    tendon_jnt_adr: list[int] = []
    wrap_jnt_adr: list[int] = []
    tendon_site_pair_adr: list[int] = []
    tendon_geom_adr: list[int] = []
    ten_wrapadr_site = [0]
    ten_wrapnum_site: list[int] = []

    for tendon_id in range(ntendon):
        adr = int(tendon_adr[tendon_id])
        num = int(tendon_num[tendon_id])
        stop = min(adr + num, nwrap)
        tendon_wrap_type = wrap_type[adr:stop] if 0 <= adr < nwrap else np.asarray([], dtype=np.int32)

        if tendon_wrap_type.size and int(tendon_wrap_type[0]) == int(WrapType.JOINT):
            for wrap_offset in range(tendon_wrap_type.size):
                tendon_jnt_adr.append(tendon_id)
                wrap_jnt_adr.append(adr + wrap_offset)

        if tendon_wrap_type.size and np.all(tendon_wrap_type == int(WrapType.SITE)):
            ten_wrapadr_site.append(ten_wrapadr_site[-1] + int(tendon_wrap_type.size))
            ten_wrapnum_site.append(int(tendon_wrap_type.size))
        else:
            ten_wrapadr_site.append(ten_wrapadr_site[-1])
            ten_wrapnum_site.append(0)

        for wrap_offset in range(max(0, tendon_wrap_type.size - 1)):
            if (
                int(tendon_wrap_type[wrap_offset]) == int(WrapType.SITE)
                and int(tendon_wrap_type[wrap_offset + 1]) == int(WrapType.SITE)
            ):
                tendon_site_pair_adr.append(tendon_id)
        for wrap_offset, kind in enumerate(tendon_wrap_type):
            if int(kind) in (int(WrapType.SPHERE), int(WrapType.CYLINDER)):
                tendon_geom_adr.append(tendon_id)

    wrap_site_adr = np.nonzero(wrap_type == int(WrapType.SITE))[0].astype(np.int32)
    if wrap_site_adr.size > 1:
        adjacent_site_starts = wrap_site_adr[np.nonzero(np.diff(wrap_site_adr) == 1)[0]]
        forbidden = tendon_adr[1:].astype(np.int32) - 1 if tendon_adr.size > 1 else np.asarray([], dtype=np.int32)
        wrap_site_pair_adr = np.setdiff1d(adjacent_site_starts, forbidden).astype(np.int32)
    else:
        wrap_site_pair_adr = np.asarray([], dtype=np.int32)
    wrap_geom_adr = np.nonzero(
        (wrap_type == int(WrapType.SPHERE)) | (wrap_type == int(WrapType.CYLINDER))
    )[0].astype(np.int32)

    wrap_pulley_scale = np.ones(nwrap, dtype=np.float32)
    pulley_adr = np.nonzero(wrap_type == int(WrapType.PULLEY))[0]
    for adr, num in zip(tendon_adr, tendon_num):
        start = int(adr)
        stop = min(start + int(num), nwrap)
        for pulley in pulley_adr:
            pulley_int = int(pulley)
            if start <= pulley_int < stop:
                prm = float(wrap_prm[pulley_int])
                if prm != 0.0:
                    wrap_pulley_scale[pulley_int:stop] = 1.0 / prm

    model.tendon_jnt_adr = ek.array(np.asarray(tendon_jnt_adr, dtype=np.int32), dtype=ek.int32, **kwargs)
    model.wrap_jnt_adr = ek.array(np.asarray(wrap_jnt_adr, dtype=np.int32), dtype=ek.int32, **kwargs)
    model.tendon_site_pair_adr = ek.array(np.asarray(tendon_site_pair_adr, dtype=np.int32), dtype=ek.int32, **kwargs)
    model.tendon_geom_adr = ek.array(np.asarray(tendon_geom_adr, dtype=np.int32), dtype=ek.int32, **kwargs)
    model.ten_wrapadr_site = ek.array(np.asarray(ten_wrapadr_site, dtype=np.int32), dtype=ek.int32, **kwargs)
    model.ten_wrapnum_site = ek.array(np.asarray(ten_wrapnum_site, dtype=np.int32), dtype=ek.int32, **kwargs)
    model.wrap_site_adr = ek.array(wrap_site_adr, dtype=ek.int32, **kwargs)
    model.wrap_site_pair_adr = ek.array(wrap_site_pair_adr, dtype=ek.int32, **kwargs)
    model.wrap_geom_adr = ek.array(wrap_geom_adr, dtype=ek.int32, **kwargs)
    model.wrap_pulley_scale = ek.array(wrap_pulley_scale, dtype=ek.float32, **kwargs)


def _fill_sensor_runtime_fields(model: Model, source: object, *, device: str | None = None) -> None:
    kwargs = _device_kwargs(device)
    nsensor = int(model.nsensor)
    sensor_type = _source_int_array(source, "sensor_type", nsensor, 0)
    sensor_needstage = _source_int_array(source, "sensor_needstage", nsensor, 0)
    sensor_objid = _source_int_array(source, "sensor_objid", nsensor, -1)

    sensor_pos_adr = np.nonzero(
        (sensor_needstage == Stage.POS) & ~np.isin(sensor_type, list(_SENSOR_LIMIT_POS_TYPES))
    )[0].astype(np.int32)
    sensor_limitpos_adr = np.nonzero(np.isin(sensor_type, list(_SENSOR_LIMIT_POS_TYPES)))[0].astype(np.int32)
    sensor_vel_adr = np.nonzero(
        (sensor_needstage == Stage.VEL) & ~np.isin(sensor_type, list(_SENSOR_LIMIT_VEL_TYPES))
    )[0].astype(np.int32)
    sensor_limitvel_adr = np.nonzero(np.isin(sensor_type, list(_SENSOR_LIMIT_VEL_TYPES)))[0].astype(np.int32)
    sensor_acc_adr = np.nonzero(sensor_needstage == Stage.ACC)[0].astype(np.int32)

    sensor_rangefinder_adr = np.nonzero(sensor_type == SensorType.RANGEFINDER)[0].astype(np.int32)
    rangefinder_sensor_adr = np.full(nsensor, -1, dtype=np.int32)
    rangefinder_sensor_adr[sensor_rangefinder_adr] = np.arange(sensor_rangefinder_adr.size, dtype=np.int32)

    sensor_collision_adr = np.nonzero(np.isin(sensor_type, list(_SENSOR_COLLISION_TYPES)))[0].astype(np.int32)
    collision_sensor_adr = np.full(nsensor, -1, dtype=np.int32)
    collision_sensor_adr[sensor_collision_adr] = np.arange(sensor_collision_adr.size, dtype=np.int32)

    sensor_touch_adr = np.nonzero(sensor_type == SensorType.TOUCH)[0].astype(np.int32)
    sensor_limitfrc_adr = np.nonzero(np.isin(sensor_type, list(_SENSOR_LIMIT_FRC_TYPES)))[0].astype(np.int32)
    sensor_tendonactfrc_adr = np.nonzero(sensor_type == SensorType.TENDONACTFRC)[0].astype(np.int32)
    sensor_contact_adr = np.nonzero(sensor_type == SensorType.CONTACT)[0].astype(np.int32)
    sensor_adr_to_contact_adr = np.clip(np.cumsum(sensor_type == SensorType.CONTACT) - 1, a_min=0, a_max=None).astype(np.int32)

    site_bodyid = _source_int_array(source, "site_bodyid", int(model.nsite), 0)
    rangefinder_bodyids: list[int] = []
    for sensorid in sensor_rangefinder_adr:
        objid = int(sensor_objid[int(sensorid)])
        if 0 <= objid < site_bodyid.size:
            rangefinder_bodyids.append(int(site_bodyid[objid]))

    mesh_vertadr = _source_int_array(source, "mesh_vertadr", int(model.nmesh), 0)
    mesh_vertnum = _source_int_array(source, "mesh_vertnum", int(model.nmesh), 0)
    taxel_vertadr: list[int] = []
    taxel_sensorid: list[int] = []
    for sensorid in np.nonzero(sensor_type == SensorType.TACTILE)[0]:
        meshid = int(sensor_objid[int(sensorid)])
        if meshid < 0 or meshid >= int(model.nmesh):
            continue
        start = int(mesh_vertadr[meshid])
        for offset in range(int(mesh_vertnum[meshid])):
            taxel_vertadr.append(start + offset)
            taxel_sensorid.append(int(sensorid))

    model.sensor_pos_adr = ek.array(sensor_pos_adr, dtype=ek.int32, **kwargs)
    model.sensor_limitpos_adr = ek.array(sensor_limitpos_adr, dtype=ek.int32, **kwargs)
    model.sensor_vel_adr = ek.array(sensor_vel_adr, dtype=ek.int32, **kwargs)
    model.sensor_limitvel_adr = ek.array(sensor_limitvel_adr, dtype=ek.int32, **kwargs)
    model.sensor_acc_adr = ek.array(sensor_acc_adr, dtype=ek.int32, **kwargs)
    model.sensor_rangefinder_adr = ek.array(sensor_rangefinder_adr, dtype=ek.int32, **kwargs)
    model.rangefinder_sensor_adr = ek.array(rangefinder_sensor_adr, dtype=ek.int32, **kwargs)
    model.collision_sensor_adr = ek.array(collision_sensor_adr, dtype=ek.int32, **kwargs)
    model.sensor_touch_adr = ek.array(sensor_touch_adr, dtype=ek.int32, **kwargs)
    model.sensor_limitfrc_adr = ek.array(sensor_limitfrc_adr, dtype=ek.int32, **kwargs)
    model.sensor_tendonactfrc_adr = ek.array(sensor_tendonactfrc_adr, dtype=ek.int32, **kwargs)
    model.sensor_contact_adr = ek.array(sensor_contact_adr, dtype=ek.int32, **kwargs)
    model.sensor_adr_to_contact_adr = ek.array(sensor_adr_to_contact_adr, dtype=ek.int32, **kwargs)
    model.sensor_rangefinder_bodyid = ek.array(np.asarray(rangefinder_bodyids, dtype=np.int32), dtype=ek.int32, **kwargs)
    model.taxel_vertadr = ek.array(np.asarray(taxel_vertadr, dtype=np.int32), dtype=ek.int32, **kwargs)
    model.taxel_sensorid = ek.array(np.asarray(taxel_sensorid, dtype=np.int32), dtype=ek.int32, **kwargs)
    model.sensor_e_potential = bool(np.any(sensor_type == SensorType.E_POTENTIAL))
    model.sensor_e_kinetic = bool(np.any(sensor_type == SensorType.E_KINETIC))
    model.sensor_subtree_vel = bool(np.any(np.isin(sensor_type, list(_SENSOR_SUBTREE_VEL_TYPES))))
    model.sensor_rne_postconstraint = bool(np.any(np.isin(sensor_type, list(_SENSOR_RNE_POSTCONSTRAINT_TYPES))))
    model.nrangefinder = int(sensor_rangefinder_adr.size)
    model.nsensorcontact = int(sensor_contact_adr.size)
    model.nsensortaxel = int(len(taxel_vertadr))


def _build_tendon_wrap_counts(model: Model, source: object) -> tuple[int, int, int, int, int]:
    """Validate supported tendon topology from the host source exactly once."""

    ntendon = int(model.ntendon)
    nwrap = int(model.nwrap)
    if ntendon == 0:
        return (0, 0, 0, 0, 0)
    if nwrap == 0:
        raise NotImplementedError("smooth.tendon requires wrap metadata for a non-empty tendon model")

    wrap_type = _source_int_array(source, "wrap_type", nwrap, int(WrapType.NONE))
    wrap_prm = _source_float_array(source, "wrap_prm", nwrap, 0.0)
    tendon_adr = _source_int_array(source, "tendon_adr", ntendon, 0)
    tendon_num = _source_int_array(source, "tendon_num", ntendon, 0)
    if wrap_type.size != nwrap or wrap_prm.size != nwrap:
        raise ValueError("m.wrap_type and m.wrap_prm must match m.nwrap for smooth.tendon")
    if tendon_adr.size != ntendon or tendon_num.size != ntendon:
        raise ValueError("m.tendon_adr and m.tendon_num must match m.ntendon for smooth.tendon")

    expected_site_pairs = 0
    expected_geom_wraps = 0
    for tendon_id in range(ntendon):
        start = int(tendon_adr[tendon_id])
        count = int(tendon_num[tendon_id])
        stop = start + count
        if start < 0 or count <= 0 or stop > nwrap:
            raise ValueError(f"smooth.tendon tendon {tendon_id} has invalid wrap range")

        sequence = wrap_type[start:stop]
        if np.all(sequence == int(WrapType.JOINT)):
            continue
        if np.any(sequence == int(WrapType.JOINT)):
            raise NotImplementedError("smooth.tendon does not support mixed JOINT and spatial wraps")

        non_pulley = sequence[sequence != int(WrapType.PULLEY)]
        if non_pulley.size == 0 or int(non_pulley[0]) != int(WrapType.SITE):
            raise NotImplementedError("smooth.tendon supports only SITE/PULLEY-first spatial wraps")
        allowed = {
            int(WrapType.SITE),
            int(WrapType.PULLEY),
            int(WrapType.SPHERE),
            int(WrapType.CYLINDER),
        }
        if any(int(kind) not in allowed for kind in sequence):
            raise NotImplementedError("smooth.tendon contains an unsupported spatial wrap type")

        expected_site_pairs += int(
            np.count_nonzero(
                (sequence[:-1] == int(WrapType.SITE))
                & (sequence[1:] == int(WrapType.SITE))
            )
        )
        geom_offsets = np.flatnonzero(
            (sequence == int(WrapType.SPHERE)) | (sequence == int(WrapType.CYLINDER))
        )
        for offset in geom_offsets:
            if offset == 0 or offset == sequence.size - 1:
                raise NotImplementedError("smooth.tendon geom wraps require SITE on both sides")
            if sequence[offset - 1] != int(WrapType.SITE) or sequence[offset + 1] != int(WrapType.SITE):
                raise NotImplementedError("smooth.tendon geom wraps require SITE on both sides")
        expected_geom_wraps += int(geom_offsets.size)

    allowed_all = {
        int(WrapType.JOINT),
        int(WrapType.SITE),
        int(WrapType.PULLEY),
        int(WrapType.SPHERE),
        int(WrapType.CYLINDER),
    }
    if any(int(kind) not in allowed_all for kind in wrap_type):
        raise NotImplementedError("smooth.tendon contains an unsupported wrap type")

    joint_wrap_count = int(np.count_nonzero(wrap_type == int(WrapType.JOINT)))
    site_wrap_count = int(np.count_nonzero(wrap_type == int(WrapType.SITE)))
    pulley_wrap_count = int(np.count_nonzero(wrap_type == int(WrapType.PULLEY)))
    geom_wrap_count = int(
        np.count_nonzero(
            (wrap_type == int(WrapType.SPHERE)) | (wrap_type == int(WrapType.CYLINDER))
        )
    )
    if geom_wrap_count != expected_geom_wraps:
        raise ValueError("smooth.tendon geom wrap metadata does not cover supported wraps")
    if joint_wrap_count + site_wrap_count + pulley_wrap_count + geom_wrap_count != nwrap:
        raise ValueError("smooth.tendon wrap metadata does not cover every wrap")

    return (
        joint_wrap_count,
        expected_site_pairs,
        site_wrap_count,
        pulley_wrap_count,
        geom_wrap_count,
    )


def _source_int_matrix(source: object, name: str, rows: int, cols: int, default: int) -> np.ndarray:
    value = getattr(source, name, None)
    if value is None:
        return np.full((rows, cols), default, dtype=np.int32)
    array = np.asarray(value, dtype=np.int32).reshape(-1)
    expected = rows * cols
    if array.size < expected:
        raise ValueError(f"source {name} must contain at least {expected} values")
    return array[:expected].reshape((rows, cols))


def _validate_transmission_source(model: Model, source: object) -> bool:
    """Validate the supported transmission subset while source arrays are on host."""

    nu = int(model.nu)
    if nu == 0:
        return True
    trntype = _source_int_array(source, "actuator_trntype", nu, -1)
    trnid = _source_int_matrix(source, "actuator_trnid", nu, 2, -1)
    jnt_type: np.ndarray | None = None
    cranklength = _source_float_array(source, "actuator_cranklength", nu, 0.0)
    for actuator_id, kind_value in enumerate(trntype):
        kind = int(kind_value)
        if kind == int(TrnType.TENDON):
            tendon_id = int(trnid[actuator_id, 0])
            if tendon_id < 0 or tendon_id >= int(model.ntendon):
                raise ValueError(f"smooth.transmission actuator {actuator_id} references invalid tendon {tendon_id}")
            continue
        if kind == int(TrnType.SLIDERCRANK):
            site0 = int(trnid[actuator_id, 0])
            site1 = int(trnid[actuator_id, 1])
            if site0 < 0 or site0 >= int(model.nsite) or site1 < 0 or site1 >= int(model.nsite):
                raise ValueError(
                    f"smooth.transmission actuator {actuator_id} references invalid slidercrank sites ({site0}, {site1})"
                )
            if cranklength.size < nu:
                raise ValueError("m.actuator_cranklength must cover all actuators for smooth.transmission slidercrank")
            continue
        if kind == int(TrnType.SITE):
            siteid = int(trnid[actuator_id, 0])
            refid = int(trnid[actuator_id, 1])
            if siteid < 0 or siteid >= int(model.nsite):
                raise ValueError(f"smooth.transmission actuator {actuator_id} references invalid site {siteid}")
            if refid < -1 or refid >= int(model.nsite):
                raise ValueError(f"smooth.transmission actuator {actuator_id} references invalid reference site {refid}")
            continue
        if kind == int(TrnType.BODY):
            bodyid = int(trnid[actuator_id, 0])
            if bodyid < 0 or bodyid >= int(model.nbody):
                raise ValueError(f"smooth.transmission actuator {actuator_id} references invalid body {bodyid}")
            continue
        if kind not in (int(TrnType.JOINT), int(TrnType.JOINTINPARENT)):
            raise NotImplementedError(
                "smooth.transmission only supports free/ball/slide/hinge JOINT actuators, "
                f"SLIDERCRANK, TENDON, SITE, and BODY; actuator {actuator_id} has trntype {kind}"
            )
        if jnt_type is None:
            jnt_type = _source_int_array(source, "jnt_type", int(model.njnt), -1)
        joint_id = int(trnid[actuator_id, 0])
        if joint_id < 0 or joint_id >= int(model.njnt):
            raise ValueError(f"smooth.transmission actuator {actuator_id} references invalid joint {joint_id}")
        joint_kind = int(jnt_type[joint_id])
        if joint_kind not in (0, 1, 2, 3):
            raise NotImplementedError(
                "smooth.transmission only supports free/ball/slide/hinge JOINT actuators in this slice; "
                f"actuator {actuator_id} joint {joint_id} has type {joint_kind}"
            )
    return True


def _build_static_model_metadata(model: Model, source: object) -> StaticModelMetadata:
    """Build immutable runtime dispatch metadata from the host source exactly once."""

    nv = int(model.nv)
    damping = np.asarray(getattr(source, "dof_damping", np.zeros(nv)), dtype=np.float32)
    dampingpoly = np.asarray(getattr(source, "dof_dampingpoly", np.zeros((nv, 2))), dtype=np.float32)
    sensor_type = _source_int_array(source, "sensor_type", int(model.nsensor), 0)
    sensor_needstage = _source_int_array(source, "sensor_needstage", int(model.nsensor), 0)
    limit_pos = _SENSOR_LIMIT_POS_TYPES
    limit_vel = _SENSOR_LIMIT_VEL_TYPES

    def stage_types(stage: int, excluded: frozenset[int] = frozenset()) -> frozenset[int]:
        ids = (sensor_needstage == stage) & ~np.isin(sensor_type, list(excluded))
        return frozenset(int(kind) for kind in sensor_type[ids])

    def all_types(allowed: frozenset[int]) -> frozenset[int]:
        return frozenset(int(kind) for kind in sensor_type if int(kind) in allowed)

    contact_sort_required = False
    contact_ids = np.flatnonzero(sensor_type == SensorType.CONTACT)
    if contact_ids.size:
        sensor_intprm = np.asarray(getattr(source, "sensor_intprm"), dtype=np.int32)
        sensor_intprm = sensor_intprm.reshape((int(model.nsensor), -1))
        contact_sort_required = any(int(sensor_intprm[int(sensor_id), 1]) in (0, 1, 2) for sensor_id in contact_ids)

    tendon_wrap_counts = _build_tendon_wrap_counts(model, source)
    return StaticModelMetadata(
        has_dof_damping=bool(np.any(damping != 0.0) or np.any(dampingpoly != 0.0)),
        sensor_pos_types=stage_types(Stage.POS, limit_pos),
        sensor_limitpos_types=all_types(limit_pos),
        sensor_vel_types=stage_types(Stage.VEL, limit_vel),
        sensor_limitvel_types=all_types(limit_vel),
        sensor_acc_types=frozenset(int(kind) for kind in sensor_type[sensor_needstage == Stage.ACC]),
        sensor_touch_types=frozenset(int(kind) for kind in sensor_type[sensor_type == SensorType.TOUCH]),
        sensor_tendonactfrc_types=frozenset(
            int(kind) for kind in sensor_type[sensor_type == SensorType.TENDONACTFRC]
        ),
        sensor_limitfrc_types=frozenset(
            int(kind)
            for kind in sensor_type
            if int(kind) in _SENSOR_LIMIT_FRC_TYPES
        ),
        contact_sort_required=contact_sort_required,
        tendon_wrap_counts=tendon_wrap_counts,
        tendon_validated=True,
        transmission_validated=_validate_transmission_source(model, source),
        sparse_mass_metadata_ready=(not bool(model.is_sparse)) or model.M_fullm_i is not None and model.M_fullm_j is not None,
    )


def _fill_solver_mass_runtime_fields(model: Model, source: object, *, device: str | None = None) -> None:
    kwargs = _device_kwargs(device)
    nv = int(model.nv)
    nC = int(model.nC)
    rownnz = np.asarray(getattr(source, "M_rownnz"), dtype=np.int32).reshape(nv)
    rowadr = np.asarray(getattr(source, "M_rowadr"), dtype=np.int32).reshape(nv)
    colind = np.asarray(getattr(source, "M_colind"), dtype=np.int32).reshape(nC)
    parentid = _source_int_array(source, "dof_parentid", nv, -1)

    dof_tri_row, dof_tri_col = np.triu_indices(nv)
    model.dof_tri_row = ek.array(dof_tri_row.astype(np.int32), dtype=ek.int32, **kwargs)
    model.dof_tri_col = ek.array(dof_tri_col.astype(np.int32), dtype=ek.int32, **kwargs)

    elemid = np.full((nv, nv), -1, dtype=np.int32)
    for row in range(nv):
        for offset in range(int(rownnz[row])):
            address = int(rowadr[row]) + offset
            elemid[row, int(colind[address])] = address

    lower_row = np.repeat(np.arange(nv, dtype=np.int32), rownnz).reshape(nC)
    upper_elemid = np.lexsort((lower_row, colind)).astype(np.int32)
    model.M_elemid = ek.array(elemid, dtype=ek.int32, **kwargs)
    model.M_hinit_i = ek.array(lower_row, dtype=ek.int32, **kwargs)
    model.M_fullm_upper_i = ek.array(colind[upper_elemid], dtype=ek.int32, **kwargs)
    model.M_fullm_upper_j = ek.array(lower_row[upper_elemid], dtype=ek.int32, **kwargs)
    model.M_fullm_upper_elemid = ek.array(upper_elemid, dtype=ek.int32, **kwargs)

    fullm_rows: list[int] = []
    fullm_columns: list[int] = []
    for row in range(nv):
        column = row
        while column >= 0:
            fullm_rows.append(row)
            fullm_columns.append(column)
            column = int(parentid[column])
    model.M_fullm_i = ek.array(np.asarray(fullm_rows, dtype=np.int32), dtype=ek.int32, **kwargs)
    model.M_fullm_j = ek.array(np.asarray(fullm_columns, dtype=np.int32), dtype=ek.int32, **kwargs)


def _fill_sparse_mul_m_runtime_fields(model: Model, source: object, *, device: str | None = None) -> None:
    kwargs = _device_kwargs(device)
    nv = int(model.nv)
    m_rownnz = np.asarray(getattr(source, "M_rownnz"), dtype=np.int32).reshape(-1)
    m_rowadr = np.asarray(getattr(source, "M_rowadr"), dtype=np.int32).reshape(-1)
    m_colind = np.asarray(getattr(source, "M_colind"), dtype=np.int32).reshape(-1)
    row_elements: list[list[tuple[int, int]]] = [[] for _ in range(nv)]

    for row in range(nv):
        rowadr = int(m_rowadr[row])
        rownnz = int(m_rownnz[row])
        for offset in range(rownnz):
            madr = rowadr + offset
            col = int(m_colind[madr])
            row_elements[row].append((col, madr))
            if row != col:
                row_elements[col].append((row, madr))

    mulm_rowadr = [0]
    mulm_col: list[int] = []
    mulm_madr: list[int] = []
    for elements in row_elements:
        for col, madr in elements:
            mulm_col.append(col)
            mulm_madr.append(madr)
        mulm_rowadr.append(len(mulm_col))

    model.M_mulm_rowadr = ek.array(np.asarray(mulm_rowadr, dtype=np.int32), dtype=ek.int32, **kwargs)
    model.M_mulm_col = ek.array(np.asarray(mulm_col, dtype=np.int32), dtype=ek.int32, **kwargs)
    model.M_mulm_madr = ek.array(np.asarray(mulm_madr, dtype=np.int32), dtype=ek.int32, **kwargs)


def _fill_derivative_runtime_fields(model: Model, source: object, *, device: str | None = None) -> None:
    kwargs = _device_kwargs(device)
    nv = int(model.nv)
    d_rownnz = np.asarray(getattr(source, "D_rownnz"), dtype=np.int32).reshape(-1)
    d_rowadr = np.asarray(getattr(source, "D_rowadr"), dtype=np.int32).reshape(-1)
    d_colind = np.asarray(getattr(source, "D_colind"), dtype=np.int32).reshape(-1)
    if d_rownnz.size != nv or d_rowadr.size != nv or d_colind.size != int(model.nD):
        raise ValueError(
            "formal derivative metadata shape mismatch: "
            f"rownnz={d_rownnz.size}, rowadr={d_rowadr.size}, colind={d_colind.size}, "
            f"nv={nv}, nD={model.nD}"
        )

    rows: list[int] = []
    columns: list[int] = []
    for row in range(nv):
        start = int(d_rowadr[row])
        stop = start + int(d_rownnz[row])
        if start < 0 or stop > int(model.nD):
            raise ValueError(f"formal derivative row {row} has invalid packed range [{start}, {stop})")
        for address in range(start, stop):
            rows.append(row)
            columns.append(int(d_colind[address]))

    if len(rows) != int(model.nD):
        raise ValueError(f"formal derivative metadata produced {len(rows)} entries, expected nD={model.nD}")
    model.qD_fullm_i = ek.array(np.asarray(rows, dtype=np.int32), dtype=ek.int32, **kwargs)
    model.qD_fullm_j = ek.array(np.asarray(columns, dtype=np.int32), dtype=ek.int32, **kwargs)


def _fill_transmission_runtime_fields(model: Model, source: object, *, device: str | None = None) -> None:
    actuator_trntype = _source_int_array(source, "actuator_trntype", int(model.nu), -1)
    body_actuator_ids = np.nonzero(actuator_trntype == int(TrnType.BODY))[0].astype(np.int32)
    model.nacttrnbody = int(body_actuator_ids.size)
    model.actuator_trntype_body_adr = ek.array(body_actuator_ids, dtype=ek.int32, **_device_kwargs(device))


def _fill_flex_runtime_fields(model: Model, source: object, *, device: str | None = None) -> None:
    """Populate v3.10 flex lookup maps and filtered candidate pairs."""
    kwargs = _device_kwargs(device)
    nflex = int(model.nflex)
    elemflexid = np.zeros(int(model.nflexelem), dtype=np.int32)
    shellflexid = np.zeros(int(model.nflexshelldata), dtype=np.int32)
    evpairflexid = np.zeros(int(model.nflexevpair), dtype=np.int32)
    vertflexid = np.zeros(int(model.nflexvert), dtype=np.int32)
    shelladr = np.zeros(nflex, dtype=np.int32)
    elem_pairs: list[tuple[int, int]] = []
    shell_pairs: list[tuple[int, int]] = []
    vert_pairs: list[tuple[int, int]] = []

    geom_type = _source_int_array(source, "geom_type", int(model.ngeom), -1)
    geom_contype = _source_int_array(source, "geom_contype", int(model.ngeom), 0)
    geom_conaffinity = _source_int_array(source, "geom_conaffinity", int(model.ngeom), 0)
    geom_bodyid = _source_int_array(source, "geom_bodyid", int(model.ngeom), 0)
    flex_contype = _source_int_array(source, "flex_contype", nflex, 0)
    flex_conaffinity = _source_int_array(source, "flex_conaffinity", nflex, 0)
    flex_dim = _source_int_array(source, "flex_dim", nflex, 0)
    flex_vertadr = _source_int_array(source, "flex_vertadr", nflex, 0)
    flex_vertnum = _source_int_array(source, "flex_vertnum", nflex, 0)
    flex_edgeadr = _source_int_array(source, "flex_edgeadr", nflex, 0)
    flex_edgenum = _source_int_array(source, "flex_edgenum", nflex, 0)
    flex_elemadr = _source_int_array(source, "flex_elemadr", nflex, 0)
    flex_elemnum = _source_int_array(source, "flex_elemnum", nflex, 0)
    flex_elemdataadr = _source_int_array(source, "flex_elemdataadr", nflex, 0)
    flex_shelldataadr = _source_int_array(source, "flex_shelldataadr", nflex, 0)
    flex_shellnum = _source_int_array(source, "flex_shellnum", nflex, 0)
    flex_evpairadr = _source_int_array(source, "flex_evpairadr", nflex, 0)
    flex_evpairnum = _source_int_array(source, "flex_evpairnum", nflex, 0)
    flex_vertbodyid = _source_int_array(source, "flex_vertbodyid", int(model.nflexvert), 0)
    flex_elem = _source_int_array(source, "flex_elem", int(model.nflexelemdata), 0)
    flex_shell = _source_int_array(source, "flex_shell", int(model.nflexshelldata), 0)
    body_weldid = _source_int_array(source, "body_weldid", int(model.nbody), 0)
    body_parentid = _source_int_array(source, "body_parentid", int(model.nbody), 0)
    exclude_signature = np.asarray(getattr(source, "exclude_signature", ()), dtype=np.int32).reshape(-1)
    filterparent = bool(int(getattr(getattr(source, "opt", None), "disableflags", 0)) & int(DisableBit.FILTERPARENT))

    def filter_vertices(vertices: tuple[int, ...], candidates: np.ndarray) -> np.ndarray:
        if candidates.size == 0:
            return np.zeros(0, dtype=bool)
        bodies = flex_vertbodyid[list(vertices)]
        welds = body_weldid[bodies]
        candidate_bodies = geom_bodyid[candidates]
        candidate_welds = body_weldid[candidate_bodies]
        excluded = np.any(candidate_welds[:, None] == welds[None, :], axis=1)
        if filterparent:
            pw = body_weldid[body_parentid[welds]]
            gpw = body_weldid[body_parentid[candidate_welds]]
            excluded |= np.any(
                (candidate_welds[:, None] != 0)
                & (welds[None, :] != 0)
                & ((candidate_welds[:, None] == pw[None, :]) | (welds[None, :] == gpw[:, None])),
                axis=1,
            )
        signatures = (bodies[:, None] << 16) + candidates[None, :]
        excluded |= np.any(np.isin(signatures, exclude_signature), axis=0)
        return excluded

    shell_offset = 0
    for flexid in range(nflex):
        fct = int(flex_contype[flexid])
        fca = int(flex_conaffinity[flexid])
        elem_start = int(flex_elemadr[flexid])
        elem_num = int(flex_elemnum[flexid])
        elemflexid[elem_start : elem_start + elem_num] = flexid
        ev_start = int(flex_evpairadr[flexid])
        ev_num = int(flex_evpairnum[flexid])
        evpairflexid[ev_start : ev_start + ev_num] = flexid
        shelladr[flexid] = shell_offset
        shell_num = int(flex_shellnum[flexid])
        shellflexid[shell_offset : shell_offset + shell_num] = flexid
        prev_shell_offset = shell_offset
        shell_offset += shell_num
        vert_start = int(flex_vertadr[flexid])
        vert_num = int(flex_vertnum[flexid])
        vertflexid[vert_start : vert_start + vert_num] = flexid

        match = ((geom_contype & fca) != 0) | ((fct & geom_conaffinity) != 0)
        primitive = np.isin(
            geom_type,
            [int(GeomType.SPHERE), int(GeomType.CAPSULE), int(GeomType.BOX), int(GeomType.CYLINDER), int(GeomType.MESH)],
        )
        primitive_geoms = np.flatnonzero(match & primitive)
        plane_geoms = np.flatnonzero(match & (geom_type == int(GeomType.PLANE)))
        if int(flex_dim[flexid]) == 2:
            data_start = int(flex_elemdataadr[flexid])
            for e in range(elem_num):
                elemid = elem_start + e
                base = data_start + 3 * e
                vertices = tuple(vert_start + int(flex_elem[base + k]) for k in range(3))
                keep = ~filter_vertices(vertices, primitive_geoms)
                elem_pairs.extend((elemid, int(geomid)) for geomid in primitive_geoms[keep])
        elif int(flex_dim[flexid]) == 3:
            data_start = int(flex_shelldataadr[flexid])
            for s in range(shell_num):
                base = data_start + 3 * s
                vertices = tuple(vert_start + int(flex_shell[base + k]) for k in range(3))
                keep = ~filter_vertices(vertices, primitive_geoms)
                shell_pairs.extend((prev_shell_offset + s, int(geomid)) for geomid in primitive_geoms[keep])
        for v in range(vert_num):
            vertid = vert_start + v
            if plane_geoms.size == 0:
                continue
            keep = ~filter_vertices((vertid,), plane_geoms)
            vert_pairs.extend((vertid, int(geomid)) for geomid in plane_geoms[keep])

    def pair_array(values: list[tuple[int, int]]) -> ek.EkArray:
        raw = np.asarray(values, dtype=np.int32).reshape((-1, 2)) if values else np.zeros((0, 2), dtype=np.int32)
        return ek.array(raw, dtype=ek.vec2i, **kwargs)

    model.flex_elemflexid = ek.array(elemflexid, dtype=ek.int32, **kwargs)
    model.flex_shellflexid = ek.array(shellflexid, dtype=ek.int32, **kwargs)
    model.flex_evpairflexid = ek.array(evpairflexid, dtype=ek.int32, **kwargs)
    model.flex_vertflexid = ek.array(vertflexid, dtype=ek.int32, **kwargs)
    model.flex_shelladr = ek.array(shelladr, dtype=ek.int32, **kwargs)
    model.flexelem_geom_pair_filtered = pair_array(elem_pairs)
    model.flexshell_geom_pair_filtered = pair_array(shell_pairs)
    model.flexvert_geom_pair_filtered = pair_array(vert_pairs)


def _jtcj_max_pairs(source: object) -> int:
    """Return the e357 upper bound for sparse elliptic-cone J^T C J pairs.

    A sparse contact Jacobian spans the union of the DOF chains of the two
    welded bodies carrying the contact geoms.  The sparse JTCJ kernel launches
    one thread per upper-triangle support pair, so the largest such union must
    be materialized in ``Model.jtcj_max_pairs`` during model import.
    """

    nbody = int(getattr(source, "nbody", 0))
    ngeom = int(getattr(source, "ngeom", 0))
    nv = int(getattr(source, "nv", 0))
    if nbody <= 0 or ngeom <= 0 or nv <= 0:
        return 1

    body_dofnum = np.asarray(source.body_dofnum, dtype=np.int32).reshape(nbody)
    body_dofadr = np.asarray(source.body_dofadr, dtype=np.int32).reshape(nbody)
    body_weldid = np.asarray(source.body_weldid, dtype=np.int32).reshape(nbody)
    geom_bodyid = np.asarray(source.geom_bodyid, dtype=np.int32).reshape(ngeom)
    rownnz = np.asarray(source.M_rownnz, dtype=np.int32).reshape(nv)
    rowadr = np.asarray(source.M_rowadr, dtype=np.int32).reshape(nv)
    colind = np.asarray(source.M_colind, dtype=np.int32).reshape(-1)

    chains: list[frozenset[int]] = []
    for geom_body in geom_bodyid:
        body = int(body_weldid[int(geom_body)])
        dof_count = int(body_dofnum[body])
        if dof_count == 0:
            chain = frozenset()
        else:
            deepest_dof = int(body_dofadr[body] + dof_count - 1)
            start = int(rowadr[deepest_dof])
            stop = start + int(rownnz[deepest_dof])
            chain = frozenset(int(value) for value in colind[start:stop])
        if chain not in chains:
            chains.append(chain)

    max_rownnz = 0
    for index, chain_i in enumerate(chains):
        for chain_j in chains[index:]:
            max_rownnz = max(max_rownnz, len(chain_i | chain_j))
    return max(max_rownnz * (max_rownnz + 1) // 2, 1)


def _fill_model_runtime_fields(model: Model, source: object, *, device: str | None = None) -> None:
    kwargs = _device_kwargs(device)
    _fill_solver_mass_runtime_fields(model, source, device=device)
    _fill_sparse_mul_m_runtime_fields(model, source, device=device)
    _fill_derivative_runtime_fields(model, source, device=device)
    _fill_transmission_runtime_fields(model, source, device=device)
    model.jtcj_max_pairs = _jtcj_max_pairs(source)
    nbody = int(model.nbody)
    if nbody <= 0:
        model.body_tree = tuple()
        model.nbranch = 0
        model.body_branches = ek.array([], dtype=ek.int32, **kwargs)
        model.body_branch_start = ek.array([0], dtype=ek.int32, **kwargs)
        model.mocap_bodyid = ek.array([], dtype=ek.int32, **kwargs)
        return

    body_parentid = np.asarray(getattr(source, "body_parentid", np.zeros(nbody, dtype=np.int32)), dtype=np.int32)
    body_mocapid = np.asarray(getattr(source, "body_mocapid", np.full(nbody, -1, dtype=np.int32)), dtype=np.int32)
    body_dofadr = np.asarray(getattr(source, "body_dofadr", np.zeros(nbody, dtype=np.int32)), dtype=np.int32)
    body_dofnum = np.asarray(getattr(source, "body_dofnum", np.zeros(nbody, dtype=np.int32)), dtype=np.int32)
    dof_parentid = np.asarray(getattr(source, "dof_parentid", np.full(int(model.nv), -1, dtype=np.int32)), dtype=np.int32)

    body_isdofancestor = np.zeros((nbody, int(model.nv_pad)), dtype=np.int32)
    for bodyid in range(nbody):
        ancestor_body = bodyid
        while ancestor_body > 0 and int(body_dofnum[ancestor_body]) == 0:
            ancestor_body = int(body_parentid[ancestor_body])
        if int(body_dofnum[ancestor_body]) <= 0:
            continue
        dofid = int(body_dofadr[ancestor_body] + body_dofnum[ancestor_body] - 1)
        while dofid >= 0:
            body_isdofancestor[bodyid, dofid] = 1
            dofid = int(dof_parentid[dofid])
    model.body_isdofancestor = ek.array(body_isdofancestor, dtype=ek.int32, **kwargs)

    bodies_by_depth: dict[int, list[int]] = {}
    body_depth = np.full(nbody, -1, dtype=np.int32)
    for bodyid in range(nbody):
        parent = int(body_parentid[bodyid])
        body_depth[bodyid] = body_depth[parent] + 1 if 0 <= parent < nbody else 0
        bodies_by_depth.setdefault(int(body_depth[bodyid]), []).append(bodyid)
    model.body_tree = tuple(
        ek.array(np.asarray(bodies_by_depth[depth], dtype=np.int32), dtype=ek.int32, **kwargs)
        for depth in sorted(bodies_by_depth)
    )

    children_count = np.bincount(body_parentid[1:], minlength=nbody)

    def ancestor_chain(bodyid: int) -> list[int]:
        if bodyid == 0:
            return []
        return ancestor_chain(int(body_parentid[bodyid])) + [bodyid]

    branches = [ancestor_chain(int(bodyid)) for bodyid in np.where(children_count[1:] == 0)[0] + 1]
    model.nbranch = len(branches)

    body_branches: list[int] = []
    body_branch_start: list[int] = []
    offset = 0
    for branch in branches:
        body_branches.extend(branch)
        body_branch_start.append(offset)
        offset += len(branch)
    body_branch_start.append(offset)
    model.body_branches = ek.array(np.asarray(body_branches, dtype=np.int32), dtype=ek.int32, **kwargs)
    model.body_branch_start = ek.array(np.asarray(body_branch_start, dtype=np.int32), dtype=ek.int32, **kwargs)

    mocap_bodyid = np.arange(nbody, dtype=np.int32)[body_mocapid >= 0]
    if mocap_bodyid.size:
        order = np.argsort(body_mocapid[mocap_bodyid])
        mocap_bodyid = mocap_bodyid[order]
    model.mocap_bodyid = ek.array(mocap_bodyid.astype(np.int32), dtype=ek.int32, **kwargs)
    model.max_ten_J_rownnz = int(np.max(getattr(source, "ten_J_rownnz"))) if int(model.ntendon) > 0 else 0

    jnt_limited = np.asarray(getattr(source, "jnt_limited", np.zeros(int(model.njnt), dtype=np.int32)), dtype=np.int32)
    jnt_type = np.asarray(getattr(source, "jnt_type", np.zeros(int(model.njnt), dtype=np.int32)), dtype=np.int32)
    slide_hinge = jnt_limited & np.isin(jnt_type, (2, 3))
    ball = jnt_limited & (jnt_type == 1)
    model.jnt_limited_slide_hinge_adr = ek.array(np.nonzero(slide_hinge)[0].astype(np.int32), dtype=ek.int32, **kwargs)
    model.jnt_limited_ball_adr = ek.array(np.nonzero(ball)[0].astype(np.int32), dtype=ek.int32, **kwargs)
    tendon_limited = np.asarray(getattr(source, "tendon_limited", np.zeros(int(model.ntendon), dtype=np.int32)), dtype=np.int32)
    model.tendon_limited_adr = ek.array(np.nonzero(tendon_limited)[0].astype(np.int32), dtype=ek.int32, **kwargs)

    eq_type = np.asarray(getattr(source, "eq_type", np.zeros(int(model.neq), dtype=np.int32)), dtype=np.int32)
    model.eq_connect_adr = ek.array(np.nonzero(eq_type == 0)[0].astype(np.int32), dtype=ek.int32, **kwargs)
    model.eq_wld_adr = ek.array(np.nonzero(eq_type == 1)[0].astype(np.int32), dtype=ek.int32, **kwargs)
    model.eq_jnt_adr = ek.array(np.nonzero(eq_type == 2)[0].astype(np.int32), dtype=ek.int32, **kwargs)
    model.eq_ten_adr = ek.array(np.nonzero(eq_type == 3)[0].astype(np.int32), dtype=ek.int32, **kwargs)
    model.eq_flex_adr = ek.array(np.nonzero(eq_type == 4)[0].astype(np.int32), dtype=ek.int32, **kwargs)
    _fill_tendon_runtime_fields(model, source, device=device)
    _fill_sensor_runtime_fields(model, source, device=device)

    ngeom = int(model.ngeom)
    if ngeom <= 1:
        empty_pair = np.zeros((0, 2), dtype=np.int32)
        model.nxn_geom_pair = ek.array(empty_pair, dtype=ek.vec2i, **kwargs)
        model.nxn_geom_pair_filtered = ek.array(empty_pair, dtype=ek.vec2i, **kwargs)
        model.nxn_pairid = ek.array(empty_pair, dtype=ek.vec2i, **kwargs)
        model.nxn_pairid_filtered = ek.array(empty_pair, dtype=ek.vec2i, **kwargs)
        model.geom_pair_type_count = tuple(0 for _ in range(len(GeomType) * (len(GeomType) + 1) // 2))
        model.nsensorcollision = 0
        model.sensor_collision_start_adr = ek.array([], dtype=ek.int32, **kwargs)
        return

    geom1, geom2 = np.triu_indices(ngeom, k=1)
    nxn_geom_pair = np.stack((geom1, geom2), axis=1).astype(np.int32)

    geom_bodyid = _source_int_array(source, "geom_bodyid", ngeom, 0)
    geom_contype = _source_int_array(source, "geom_contype", ngeom, 0)
    geom_conaffinity = _source_int_array(source, "geom_conaffinity", ngeom, 0)
    geom_type = _source_int_array(source, "geom_type", ngeom, 0)
    body_weldid = _source_int_array(source, "body_weldid", nbody, 0)

    bodyid1 = geom_bodyid[geom1]
    bodyid2 = geom_bodyid[geom2]
    contype1 = geom_contype[geom1]
    contype2 = geom_contype[geom2]
    conaffinity1 = geom_conaffinity[geom1]
    conaffinity2 = geom_conaffinity[geom2]
    weldid1 = body_weldid[bodyid1]
    weldid2 = body_weldid[bodyid2]
    parent_weld1 = body_weldid[body_parentid[weldid1]]
    parent_weld2 = body_weldid[body_parentid[weldid2]]

    filterparent = not (int(getattr(getattr(source, "opt", None), "disableflags", 0)) & int(DisableBit.FILTERPARENT))
    self_collision = weldid1 == weldid2
    parent_child_collision = (
        filterparent
        & (weldid1 != 0)
        & (weldid2 != 0)
        & ((weldid1 == parent_weld2) | (weldid2 == parent_weld1))
    )
    mask = np.asarray((contype1 & conaffinity2) | (contype2 & conaffinity1), dtype=bool)

    exclude_signature = np.asarray(getattr(source, "exclude_signature", []), dtype=np.int64)
    pair_signature = (bodyid1.astype(np.int64) << 16) + bodyid2.astype(np.int64)
    exclude = np.isin(pair_signature, exclude_signature)

    nxn_pairid_contact = -1 * np.ones(len(geom1), dtype=np.int32)
    nxn_pairid_contact[~(mask & ~self_collision & ~parent_child_collision & ~exclude)] = -2

    pair_geom1 = _source_int_array(source, "pair_geom1", int(model.npair), 0)
    pair_geom2 = _source_int_array(source, "pair_geom2", int(model.npair), 0)
    for pairid in range(int(model.npair)):
        nxn_pairid_contact[_upper_tri_index(ngeom, int(pair_geom1[pairid]), int(pair_geom2[pairid]))] = pairid

    nxn_pairid_collision = -1 * np.ones(len(geom1), dtype=np.int32)
    sensor_collision_start_adr: list[int] = []
    collision_pair_indices: list[int] = []
    sensor_type = np.asarray(getattr(source, "sensor_type", []), dtype=np.int32)
    sensor_objtype = np.asarray(getattr(source, "sensor_objtype", []), dtype=np.int32)
    sensor_objid = np.asarray(getattr(source, "sensor_objid", []), dtype=np.int32)
    sensor_reftype = np.asarray(getattr(source, "sensor_reftype", []), dtype=np.int32)
    sensor_refid = np.asarray(getattr(source, "sensor_refid", []), dtype=np.int32)
    body_geomnum = _source_int_array(source, "body_geomnum", nbody, 0)
    body_geomadr = _source_int_array(source, "body_geomadr", nbody, 0)
    for sensorid in range(min(int(model.nsensor), sensor_type.size)):
        if int(sensor_type[sensorid]) not in _SENSOR_COLLISION_TYPES:
            continue
        objtype = int(sensor_objtype[sensorid]) if sensorid < sensor_objtype.size else int(ObjType.GEOM)
        objid = int(sensor_objid[sensorid]) if sensorid < sensor_objid.size else -1
        reftype = int(sensor_reftype[sensorid]) if sensorid < sensor_reftype.size else int(ObjType.GEOM)
        refid = int(sensor_refid[sensorid]) if sensorid < sensor_refid.size else -1
        if objid < 0 or refid < 0:
            continue
        if objtype == int(ObjType.BODY):
            obj_geoms = range(int(body_geomadr[objid]), int(body_geomadr[objid]) + int(body_geomnum[objid]))
        else:
            obj_geoms = range(objid, objid + 1)
        if reftype == int(ObjType.BODY):
            ref_geoms = range(int(body_geomadr[refid]), int(body_geomadr[refid]) + int(body_geomnum[refid]))
        else:
            ref_geoms = range(refid, refid + 1)
        for geom1id in obj_geoms:
            for geom2id in ref_geoms:
                if geom1id == geom2id:
                    continue
                pair_index = _upper_tri_index(ngeom, int(geom1id), int(geom2id))
                if pair_index in collision_pair_indices:
                    sensor_collision_start_adr.append(int(nxn_pairid_collision[pair_index]))
                    continue
                collision_id = len(collision_pair_indices)
                nxn_pairid_collision[pair_index] = collision_id
                sensor_collision_start_adr.append(collision_id)
                collision_pair_indices.append(pair_index)

    nxn_pairid = np.stack((nxn_pairid_contact, nxn_pairid_collision), axis=1).astype(np.int32)
    nxn_include = (nxn_pairid_contact > -2) | (nxn_pairid_collision >= 0)

    if int(np.count_nonzero(nxn_include)) < 250_000:
        model.opt.broadphase = BroadphaseType.NXN
    elif ngeom < 1000:
        model.opt.broadphase = BroadphaseType.SAP_TILE
    else:
        model.opt.broadphase = BroadphaseType.SAP_SEGMENTED

    type_count_len = len(GeomType) * (len(GeomType) + 1) // 2
    included_type_indices = [
        _geom_trid_index(int(geom_type[int(geom1[idx])]), int(geom_type[int(geom2[idx])]))
        for idx in np.nonzero(nxn_include)[0]
    ]
    model.geom_pair_type_count = tuple(np.bincount(included_type_indices, minlength=type_count_len).astype(np.int64).tolist())
    model.nsensorcollision = int(np.count_nonzero(nxn_pairid_collision >= 0))
    model.nxn_geom_pair = ek.array(nxn_geom_pair, dtype=ek.vec2i, **kwargs)
    model.nxn_pairid = ek.array(nxn_pairid, dtype=ek.vec2i, **kwargs)
    model.nxn_geom_pair_filtered = ek.array(nxn_geom_pair[nxn_include], dtype=ek.vec2i, **kwargs)
    model.nxn_pairid_filtered = ek.array(nxn_pairid[nxn_include], dtype=ek.vec2i, **kwargs)
    model.sensor_collision_start_adr = ek.array(
        np.asarray(sensor_collision_start_adr, dtype=np.int32),
        dtype=ek.int32,
        **kwargs,
    )


def _check_friction(name: str, id_: int, condim: int, friction, checks) -> None:
    for min_condim, indices in checks:
        if condim < min_condim:
            continue
        for idx in indices:
            if friction[idx] < MJ_MINMU:
                warnings.warn(
                    f"{name} {id_}: friction[{idx}] ({friction[idx]}) "
                    f"< MJ_MINMU ({MJ_MINMU}) with condim={condim} may cause NaN"
                )


def _check_formal_model_input_policy(mjm: object) -> None:
    # Keep the host enum surface in lockstep with the formal types.  MuJoCo
    # exposes these as integer arrays, so validate values before any device
    # allocation or derived metadata is built.
    import mujoco  # type: ignore[import-not-found]

    array_enums = (
        ("actuator_trntype", TrnType, mujoco.mjtTrn),
        ("actuator_dyntype", DynType, mujoco.mjtDyn),
        ("actuator_gaintype", GainType, mujoco.mjtGain),
        ("actuator_biastype", BiasType, mujoco.mjtBias),
        ("eq_type", EqType, mujoco.mjtEq),
        ("geom_type", GeomType, mujoco.mjtGeom),
        ("sensor_type", SensorType, mujoco.mjtSensor),
        ("wrap_type", WrapType, mujoco.mjtWrap),
        ("tree_sleep_policy", SleepPolicy, mujoco.mjtSleepPolicy),
    )
    for name, formal_type, host_type in array_enums:
        values = getattr(mjm, name, None)
        if values is None:
            continue
        values = np.asarray(values, dtype=np.int32).reshape(-1)
        supported = np.asarray([int(value) for value in formal_type], dtype=np.int32)
        missing = values[~np.isin(values, supported)]
        if missing.size:
            names = [getattr(host_type(int(value)), "name", str(int(value))) for value in missing]
            raise NotImplementedError(f"{names} not supported.")

    scalar_enums = (
        ("integrator", IntegratorType, mujoco.mjtIntegrator),
        ("cone", ConeType, mujoco.mjtCone),
        ("solver", SolverType, mujoco.mjtSolver),
    )
    opt = getattr(mjm, "opt", None)
    for name, formal_type, host_type in scalar_enums:
        value = int(getattr(opt, name))
        if value not in {int(item) for item in formal_type}:
            raise NotImplementedError(f"{getattr(host_type(value), 'name', value)} is unsupported.")

    flag_enums = (
        ("disableflags", DisableBit, mujoco.mjtDisableBit),
        ("enableflags", EnableBit, mujoco.mjtEnableBit),
    )
    for name, formal_type, host_type in flag_enums:
        value = int(getattr(opt, name))
        supported_mask = 0
        for item in formal_type:
            supported_mask |= int(item)
        unsupported = value & ~supported_mask
        if unsupported:
            try:
                unsupported_name = host_type(unsupported).name
            except ValueError:
                unsupported_name = str(unsupported)
            raise NotImplementedError(f"{unsupported_name} is unsupported.")

    _check_flex_sleep_policy(mjm)
    _check_noslip_policy(mjm)
    _check_implicit_fluid_policy(mjm)
    _check_plugin_policy(mjm)
    _check_tree_sleep_policy(mjm)
    _check_margin(mjm)


def _check_noslip_policy(mjm: object) -> None:
    if _int_attr(mjm.opt, "noslip_iterations") > 0:
        raise NotImplementedError("noslip solver not implemented.")


def _check_implicit_fluid_policy(mjm: object) -> None:
    integrator = _int_attr(mjm.opt, "integrator")
    has_fluid = _float_nested_attr(mjm, "opt", "viscosity", 0.0) > 0.0 or _float_nested_attr(
        mjm, "opt", "density", 0.0
    ) > 0.0
    if has_fluid and integrator in {int(IntegratorType.IMPLICIT), int(IntegratorType.IMPLICITFAST)}:
        raise NotImplementedError("Implicit integrators and fluid model not implemented.")


def _check_plugin_policy(mjm: object) -> None:
    for field_name, message in (
        ("body_plugin", "Body plugins not supported."),
        ("actuator_plugin", "Actuator plugins not supported."),
        ("sensor_plugin", "Sensor plugins not supported."),
    ):
        if not hasattr(mjm, field_name):
            continue
        if np.any(np.asarray(getattr(mjm, field_name), dtype=np.int32) != -1):
            raise NotImplementedError(message)


def _check_flex_sleep_policy(mjm: object) -> None:
    enableflags = _int_attr(mjm.opt, "enableflags")
    if not (enableflags & int(EnableBit.SLEEP)):
        return
    if not hasattr(mjm, "eq_type"):
        return
    if np.any(np.asarray(mjm.eq_type, dtype=np.int32) == EqType.FLEX):
        raise NotImplementedError("Flex equality constraints are not supported with sleeping enabled.")


def _check_tree_sleep_policy(mjm: object) -> None:
    if not hasattr(mjm, "tree_sleep_policy"):
        return
    supported = {int(policy) for policy in SleepPolicy}
    for policy in np.asarray(mjm.tree_sleep_policy, dtype=np.int32).reshape(-1):
        if int(policy) not in supported:
            raise NotImplementedError("Tree sleep policy is unsupported.")


def _check_margin(mjm: object) -> None:
    disableflags = _int_attr(mjm.opt, "disableflags")
    use_multiccd = not bool(disableflags & int(DisableBit.MULTICCD))
    nativeccd_disabled = bool(disableflags & int(DisableBit.NATIVECCD))
    box = int(GeomType.BOX)
    mesh = int(GeomType.MESH)
    ccd_types = {box, mesh}
    geom_types = _source_int_array(mjm, "geom_type", _int_attr(mjm, "ngeom"))
    geom_margin = _source_float_array(mjm, "geom_margin", _int_attr(mjm, "ngeom"))

    for geom1, geom2 in _iter_margin_geom_pairs(mjm, ccd_types):
        margin = (float(geom_margin[geom1]), float(geom_margin[geom2]))
        if margin == (0.0, 0.0):
            continue
        type1 = int(geom_types[geom1])
        type2 = int(geom_types[geom2])
        if use_multiccd:
            raise NotImplementedError(
                f"geom pair ({geom1}, {geom2}) has non-zero margin ({margin}) with MULTICCD enabled. "
                "Set margin to 0 or disable MULTICCD."
            )
        if type1 == box and type2 == box and not nativeccd_disabled:
            raise NotImplementedError(
                f"geom pair ({geom1}, {geom2}) has non-zero margin ({margin}) with NATIVECCD enabled. "
                "Set margin to 0 or disable NATIVECCD."
            )

    pair_count = _int_attr(mjm, "npair")
    pair_geom1 = _source_int_array(mjm, "pair_geom1", pair_count)
    pair_geom2 = _source_int_array(mjm, "pair_geom2", pair_count)
    pair_margin = _source_float_array(mjm, "pair_margin", pair_count)
    for pairid in range(pair_count):
        margin = float(pair_margin[pairid])
        if margin == 0.0:
            continue
        geom1 = int(pair_geom1[pairid])
        geom2 = int(pair_geom2[pairid])
        type1 = int(geom_types[geom1])
        type2 = int(geom_types[geom2])
        if type1 not in ccd_types or type2 not in ccd_types:
            continue
        if use_multiccd:
            raise NotImplementedError(
                f"pair {pairid} ({geom1}, {geom2}) has non-zero margin ({margin}) with MULTICCD enabled. "
                "Set margin to 0 or disable MULTICCD."
            )
        if type1 == box and type2 == box and not nativeccd_disabled:
            raise NotImplementedError(
                f"pair {pairid} ({geom1}, {geom2}) has non-zero margin ({margin}) with NATIVECCD enabled. "
                "Set margin to 0 or disable NATIVECCD."
            )


def _iter_margin_geom_pairs(mjm: object, ccd_types: set[int]) -> list[tuple[int, int]]:
    ngeom = _int_attr(mjm, "ngeom")
    geom_types = _source_int_array(mjm, "geom_type", ngeom)
    pair_count = _int_attr(mjm, "npair")
    pair_geom1 = _source_int_array(mjm, "pair_geom1", pair_count)
    pair_geom2 = _source_int_array(mjm, "pair_geom2", pair_count)
    explicit_pairs = {
        tuple(sorted((int(pair_geom1[pairid]), int(pair_geom2[pairid]))))
        for pairid in range(pair_count)
    }
    pairs: list[tuple[int, int]] = []
    for geom1 in range(ngeom):
        if int(geom_types[geom1]) not in ccd_types:
            continue
        for geom2 in range(geom1 + 1, ngeom):
            if int(geom_types[geom2]) not in ccd_types:
                continue
            if (geom1, geom2) in explicit_pairs:
                continue
            if _geom_pair_can_contact(mjm, geom1, geom2) or _geom_pair_has_collision_sensor(mjm, geom1, geom2):
                pairs.append((geom1, geom2))
    return pairs


def _geom_pair_can_contact(mjm: object, geom1: int, geom2: int) -> bool:
    contype = _source_int_array(mjm, "geom_contype", _int_attr(mjm, "ngeom"))
    conaffinity = _source_int_array(mjm, "geom_conaffinity", _int_attr(mjm, "ngeom"))
    if not ((int(contype[geom1]) & int(conaffinity[geom2])) or (int(contype[geom2]) & int(conaffinity[geom1]))):
        return False

    bodyid = _source_int_array(mjm, "geom_bodyid", _int_attr(mjm, "ngeom"))
    body_weldid = _source_int_array(mjm, "body_weldid", _int_attr(mjm, "nbody"))
    body_parentid = _source_int_array(mjm, "body_parentid", _int_attr(mjm, "nbody"))
    body1 = int(bodyid[geom1])
    body2 = int(bodyid[geom2])
    weld1 = int(body_weldid[body1])
    weld2 = int(body_weldid[body2])
    if weld1 == weld2:
        return False

    disableflags = _int_attr(mjm.opt, "disableflags")
    filterparent = not bool(disableflags & int(DisableBit.FILTERPARENT))
    if filterparent and weld1 != 0 and weld2 != 0:
        parent1 = int(body_weldid[int(body_parentid[weld1])])
        parent2 = int(body_weldid[int(body_parentid[weld2])])
        if weld1 == parent2 or weld2 == parent1:
            return False

    pair_signature = (body1 << 16) + body2
    exclude_signature = np.asarray(getattr(mjm, "exclude_signature", []), dtype=np.int64).reshape(-1)
    return not bool(np.isin(pair_signature, exclude_signature))


def _geom_pair_has_collision_sensor(mjm: object, geom1: int, geom2: int) -> bool:
    if not hasattr(mjm, "sensor_type"):
        return False
    sensor_type = np.asarray(getattr(mjm, "sensor_type"), dtype=np.int32).reshape(-1)
    sensor_objtype = np.asarray(getattr(mjm, "sensor_objtype"), dtype=np.int32).reshape(-1)
    sensor_objid = np.asarray(getattr(mjm, "sensor_objid"), dtype=np.int32).reshape(-1)
    sensor_reftype = np.asarray(getattr(mjm, "sensor_reftype"), dtype=np.int32).reshape(-1)
    sensor_refid = np.asarray(getattr(mjm, "sensor_refid"), dtype=np.int32).reshape(-1)
    body_geomadr = _source_int_array(mjm, "body_geomadr", _int_attr(mjm, "nbody"))
    body_geomnum = _source_int_array(mjm, "body_geomnum", _int_attr(mjm, "nbody"))
    body_type = int(ObjType.BODY)

    for sensorid, sensor_kind in enumerate(sensor_type):
        if int(sensor_kind) not in _SENSOR_COLLISION_TYPES:
            continue
        objtype = int(sensor_objtype[sensorid])
        reftype = int(sensor_reftype[sensorid])
        objid = int(sensor_objid[sensorid])
        refid = int(sensor_refid[sensorid])
        if objtype == body_type:
            obj_geoms = range(int(body_geomadr[objid]), int(body_geomadr[objid] + body_geomnum[objid]))
        else:
            obj_geoms = (objid,)
        if reftype == body_type:
            ref_geoms = range(int(body_geomadr[refid]), int(body_geomadr[refid] + body_geomnum[refid]))
        else:
            ref_geoms = (refid,)
        if (geom1 in obj_geoms and geom2 in ref_geoms) or (geom2 in obj_geoms and geom1 in ref_geoms):
            return True
    return False


def _mass_matrix_tiles(
    mjm: object,
    layout: dict[str, object],
    *,
    device: str | None,
) -> tuple[TileSet, ...]:
    """Build dense-block tiles and their flat CSR gather maps."""
    dense_blocks = list(layout["dense_blocks"])
    grouped: dict[int, list[int]] = {}
    for start, size in dense_blocks:
        grouped.setdefault(int(size), []).append(int(start))

    nv = int(mjm.nv)
    nC = int(mjm.nC)
    rownnz = np.asarray(mjm.M_rownnz, dtype=np.int32).reshape(nv)
    rowadr = np.asarray(mjm.M_rowadr, dtype=np.int32).reshape(nv)
    colind = np.asarray(mjm.M_colind, dtype=np.int32).reshape(nC)
    elemid = np.full((nv, nv), -1, dtype=np.int32)
    for row in range(nv):
        start = int(rowadr[row])
        stop = start + int(rownnz[row])
        elemid[row, colind[start:stop]] = np.arange(start, stop, dtype=np.int32)

    kwargs = _device_kwargs(device)
    result: list[TileSet] = []
    for size in sorted(grouped):
        starts = np.asarray(grouped[size], dtype=np.int32)
        dofs = starts[:, None] + np.arange(size, dtype=np.int32)[None, :]
        rows = dofs[:, :, None]
        cols = dofs[:, None, :]
        gather = elemid[np.maximum(rows, cols), np.minimum(rows, cols)]
        gather = np.where(gather >= 0, gather, nC).reshape(-1).astype(np.int32)
        result.append(
            TileSet(
                adr=ek.array(starts, dtype=ek.int32, **kwargs),
                size=size,
                elemid=ek.array(gather, dtype=ek.int32, **kwargs),
            )
        )
    return tuple(result)


def _sparse_factor_updates(
    mjm: object,
    dof_dense: np.ndarray,
    *,
    device: str | None,
) -> tuple[tuple[ek.EkArray, ...], ek.EkArray, ek.EkArray]:
    nv = int(mjm.nv)
    rownnz = np.asarray(mjm.M_rownnz, dtype=np.int32).reshape(nv)
    rowadr = np.asarray(mjm.M_rowadr, dtype=np.int32).reshape(nv)
    parentid = np.asarray(mjm.dof_parentid, dtype=np.int32).reshape(nv)
    qLD_updates: dict[int, list[tuple[int, int, int]]] = {}
    dof_depth = np.full(nv, -1, dtype=np.int32)

    for k in range(nv):
        if int(rownnz[k]) == 1:
            continue
        parent = int(parentid[k])
        dof_depth[k] = (int(dof_depth[parent]) if parent >= 0 else -1) + 1
        if bool(dof_dense[k]):
            continue
        i = parent
        madr_ki = int(rowadr[k] + rownnz[k] - 2)
        while i > -1:
            qLD_updates.setdefault(int(dof_depth[i]), []).append((i, k, madr_ki))
            i = int(parentid[i])
            madr_ki -= 1

    kwargs = _device_kwargs(device)
    update_arrays = tuple(
        ek.array(np.asarray(qLD_updates[level], dtype=np.int32), dtype=ek.vec3i, **kwargs)
        for level in sorted(qLD_updates)
    )
    all_updates_flat = [update for level in sorted(qLD_updates) for update in qLD_updates[level]]
    packed_updates = all_updates_flat if all_updates_flat else [(0, 0, 0)]
    level_offsets = [0]
    for level in sorted(qLD_updates):
        level_offsets.append(level_offsets[-1] + len(qLD_updates[level]))
    return (
        update_arrays,
        ek.array(np.asarray(packed_updates, dtype=np.int32), dtype=ek.vec3i, **kwargs),
        ek.array(np.asarray(level_offsets, dtype=np.int32), dtype=ek.int32, **kwargs),
    )


def put_model(
    mjm: mujoco.MjModel | Model,
    batch_sizes: dict[str, int] | None = None,
    *,
    device: str | None = None,
    geom_active: np.ndarray | None = None,
) -> Model:
    """Create a MuJoCo Ektro ``Model`` on device from a ``mujoco.MjModel``.

    Optional Ektro extension: ``geom_active`` is a boolean array shaped
    ``(1 or nworld, ngeom)`` that masks rigid collision slots per world during
    broadphase. Unspecified slots default to all active. It applies to rigid
    contacts only (not rendering, ray queries, or models with ``nflex > 0``).
    """
    if isinstance(mjm, Model):
        if geom_active is not None:
            raise ValueError("geom_active must be supplied when importing the host model")
        return mjm

    device = _resolve_device(device)
    batch_sizes = batch_sizes or {}
    model_hints = get_type_hints(Model)
    for name, size in batch_sizes.items():
        spec = model_hints.get(name)
        if spec is None or not _is_array_spec(spec) or tuple(getattr(spec, "shape", ()))[:1] != ("*",):
            raise ValueError(f"Model field {name!r} is not a batched array field.")
        if int(size) < 1:
            raise ValueError(f"batch_sizes[{name!r}] must be positive, got {size}.")

    _check_formal_model_input_policy(mjm)
    if geom_active is None:
        geom_active = np.ones((1, int(mjm.ngeom)), dtype=bool)
    else:
        geom_active = np.asarray(geom_active)
        if geom_active.dtype != bool or geom_active.ndim != 2 or not len(geom_active) or geom_active.shape[1] != int(mjm.ngeom):
            raise ValueError(f"geom_active must be boolean [rows, {mjm.ngeom}], got {geom_active.dtype} {geom_active.shape}")
        if int(getattr(mjm, "nflex", 0)) and not geom_active.all():
            raise NotImplementedError("per-world geom_active masks support rigid contacts only")

    for geomid in range(mjm.ngeom):
        _check_friction(
            "geom",
            geomid,
            int(mjm.geom_condim[geomid]),
            mjm.geom_friction[geomid],
            ((3, (0,)), (4, (1,)), (6, (2,))),
        )
    for pairid in range(mjm.npair):
        _check_friction(
            "pair",
            pairid,
            int(mjm.pair_dim[pairid]),
            mjm.pair_friction[pairid],
            ((3, (0,)), (4, (1, 2)), (6, (3, 4))),
        )

    model = Model(
        nq=_int_attr(mjm, "nq"),
        nv=_int_attr(mjm, "nv"),
        nu=_int_attr(mjm, "nu"),
        na=_int_attr(mjm, "na"),
        nbody=_int_attr(mjm, "nbody"),
        noct=_int_attr(mjm, "noct"),
        njnt=_int_attr(mjm, "njnt"),
        ntree=_int_attr(mjm, "ntree"),
        nM=_int_attr(mjm, "nM"),
        nC=_int_attr(mjm, "nC"),
        nD=_int_attr(mjm, "nD"),
        ngeom=_int_attr(mjm, "ngeom"),
        nsite=_int_attr(mjm, "nsite"),
        ncam=_int_attr(mjm, "ncam"),
        nlight=_int_attr(mjm, "nlight"),
        nflex=_int_attr(mjm, "nflex"),
        nflexvert=_int_attr(mjm, "nflexvert"),
        nflexedge=_int_attr(mjm, "nflexedge"),
        nflexelem=_int_attr(mjm, "nflexelem"),
        nflexelemdata=_int_attr(mjm, "nflexelemdata"),
        nflexstiffness=_int_attr(mjm, "nflexstiffness"),
        nflexbending=_int_attr(mjm, "nflexbending"),
        nflexelemedge=_int_attr(mjm, "nflexelemedge"),
        nflexshelldata=_int_attr(mjm, "nflexshelldata"),
        nflexevpair=_int_attr(mjm, "nflexevpair"),
        nJfe=_int_attr(mjm, "nJfe"),
        nmesh=_int_attr(mjm, "nmesh"),
        nmeshvert=_int_attr(mjm, "nmeshvert"),
        nmeshnormal=_int_attr(mjm, "nmeshnormal"),
        nmeshface=_int_attr(mjm, "nmeshface"),
        nmeshgraph=_int_attr(mjm, "nmeshgraph"),
        nmeshpoly=_int_attr(mjm, "nmeshpoly"),
        nmeshpolyvert=_int_attr(mjm, "nmeshpolyvert"),
        nmeshpolymap=_int_attr(mjm, "nmeshpolymap"),
        nhfield=_int_attr(mjm, "nhfield"),
        nhfielddata=_int_attr(mjm, "nhfielddata"),
        nmat=_int_attr(mjm, "nmat"),
        npair=_int_attr(mjm, "npair"),
        nexclude=_int_attr(mjm, "nexclude"),
        neq=_int_attr(mjm, "neq"),
        ntendon=_int_attr(mjm, "ntendon"),
        nJten=_int_attr(mjm, "nJten"),
        nwrap=_int_attr(mjm, "nwrap"),
        nsensor=_int_attr(mjm, "nsensor"),
        nmocap=_int_attr(mjm, "nmocap"),
        nplugin=_int_attr(mjm, "nplugin"),
        nJmom=_int_attr(mjm, "nJmom"),
        ngravcomp=_int_attr(mjm, "ngravcomp"),
        nuserdata=_int_attr(mjm, "nuserdata"),
        nsensordata=_int_attr(mjm, "nsensordata"),
        nhistory=_int_attr(mjm, "nhistory"),
    )
    model.is_sparse = _is_sparse_source(mjm)
    mesh_polyvertnum = np.asarray(
        getattr(mjm, "mesh_polyvertnum", ()), dtype=np.int32
    ).reshape(-1)
    mesh_polymapnum = np.asarray(
        getattr(mjm, "mesh_polymapnum", ()), dtype=np.int32
    ).reshape(-1)
    model.nmaxpolygon = int(np.max(mesh_polyvertnum, initial=0))
    model.nmaxmeshdeg = int(np.max(mesh_polymapnum, initial=0))
    model.nplugin = int(np.count_nonzero(np.asarray(mjm.geom_plugin) != -1))
    model.nmaxcondim = _source_nmaxcondim(mjm)
    model.nmaxpyramid = max(1, 2 * (model.nmaxcondim - 1))
    model.nv_pad = _get_padded_sizes(
        model.nv,
        0,
        bool(model.is_sparse),
        TILE_SIZE_JTDAJ_SPARSE if bool(model.is_sparse) else TILE_SIZE_JTDAJ_DENSE,
    )[1]
    model.has_fluid = bool(
        np.any(np.asarray(mjm.opt.wind))
        or float(mjm.opt.density) > 0.0
        or float(mjm.opt.viscosity) > 0.0
    )
    geom_type = _source_int_array(mjm, "geom_type", model.ngeom)
    model.has_sdf_geom = bool(np.any(geom_type == int(GeomType.SDF)))
    model.geom_active = ek.array(geom_active, dtype=bool, **_device_kwargs(device))
    model.has_flex_selfcollide = bool(
        model.nflex > 0
        and np.any(np.asarray(getattr(mjm, "flex_selfcollide", ()), dtype=np.int32).reshape(-1) != 0)
    )
    model.max_flex_dim = int(
        np.max(np.asarray(getattr(mjm, "flex_dim", ()), dtype=np.int32), initial=0)
    )
    model.block_dim.update_gradient_grad = max(32, min(256, ((model.nv + 31) // 32) * 32))
    model.block_dim.solve_beta_accumulate = model.block_dim.update_gradient_grad
    model.block_dim.solve_search_update_cg = model.block_dim.update_gradient_grad
    model.block_dim.solve_init_search_cg = model.block_dim.update_gradient_grad
    if model.nv > 500:
        model.block_dim.linesearch_iterative = 512

    import mujoco  # type: ignore[import-not-found]

    if getattr(mujoco, "mjNPOLY", 2) != 2:
        warnings.warn(
            f"mujoco.mjNPOLY is {mujoco.mjNPOLY}, expected 2. Higher order polynomials may not be supported correctly."
        )
    jacobian_dense = getattr(mujoco.mjtJacobian, "mjJAC_DENSE", 0)
    # Ektro's flex kernels use their own tiled path and the reference flex
    # fixture intentionally exercises dense Jacobians at nv > 60.  Preserve
    # the upstream guard for ordinary rigid-body models without rejecting that
    # supported flex path.
    if model.nflex == 0 and model.nv > 60 and int(getattr(mjm.opt, "jacobian", 0)) == int(jacobian_dense):
        raise ValueError(f"Dense is unsupported for nv > 60 (nv = {model.nv}).")
    _fill_model_arrays(model, mjm, batch_sizes=batch_sizes, device=device)
    # These execution controls are Warp-owned fields, not MuJoCo option fields.
    # Match the reference defaults before deriving collision metadata below.
    model.opt.broadphase_filter = BroadphaseFilter.PLANE | BroadphaseFilter.SPHERE | BroadphaseFilter.OBB
    model.opt.graph_conditional = True
    model.opt.run_collision_detection = True
    layout = m_block_layout(mjm)
    model.qLD_has_dense = bool(layout["has_dense"])
    model.qLD_has_simple = bool(layout["has_simple"])
    model.qLD_has_sparse = bool(layout["has_sparse"])
    model.qLD_block_total = int(layout["total"])
    model.qLD_block_adr = ek.array(np.asarray(layout["dof_adr"], dtype=np.int32), dtype=ek.int32, **_device_kwargs(device))
    model.qLD_dof_dense = ek.array(np.asarray(layout["dof_dense"], dtype=np.int32), dtype=ek.int32, **_device_kwargs(device))
    model.qLD_dof_simple = ek.array(np.asarray(layout["dof_simple"], dtype=np.int32), dtype=ek.int32, **_device_kwargs(device))
    simple_dofs = np.flatnonzero(np.asarray(layout["dof_simple"], dtype=np.int32)).astype(np.int32)
    model.qLD_simple_dofs = ek.array(simple_dofs, dtype=ek.int32, **_device_kwargs(device))
    model.M_tiles = _mass_matrix_tiles(mjm, layout, device=device)
    (
        model.qLD_updates,
        model.qLD_all_updates,
        model.qLD_level_offsets,
    ) = _sparse_factor_updates(mjm, np.asarray(layout["dof_dense"], dtype=np.int32), device=device)
    model.opt.contact_sensor_maxmatch = _contact_sensor_maxmatch(mjm)
    body_fluid_ellipsoid = np.zeros(int(model.nbody), dtype=bool)
    if int(model.ngeom) > 0:
        geom_fluid = np.asarray(mjm.geom_fluid, dtype=np.float32).reshape(int(model.ngeom), -1)
        geom_bodyid = np.asarray(mjm.geom_bodyid, dtype=np.int32).reshape(int(model.ngeom))
        body_fluid_ellipsoid[geom_bodyid[geom_fluid[:, 0] > 0.0]] = True
    model.body_fluid_ellipsoid = ek.array(body_fluid_ellipsoid, dtype=bool, device=device)
    _fill_geom_plugin_fields(model, mjm, device=device)
    _fill_model_runtime_fields(model, mjm, device=device)
    _fill_flex_runtime_fields(model, mjm, device=device)
    model._static_model_metadata = _build_static_model_metadata(model, mjm)
    return model


def _batched_array(value: Any, nworld: int, shape: tuple[int, ...], dtype: Any) -> np.ndarray:
    out_shape = (nworld,) + shape
    if any(dim == 0 for dim in shape):
        return np.zeros(out_shape, dtype=dtype)
    if value is None:
        return np.zeros(out_shape, dtype=dtype)

    array = np.asarray(value, dtype=dtype)
    if array.shape == out_shape:
        return array.copy()
    if array.shape == shape:
        return np.tile(array.reshape((1,) + shape), (nworld,) + tuple(1 for _ in shape))
    expected_size = int(np.prod(shape, dtype=np.int64)) if shape else 1
    if array.size == expected_size:
        return np.tile(array.reshape((1,) + shape), (nworld,) + tuple(1 for _ in shape))
    raise ValueError(f"cannot broadcast data with shape {array.shape} to {out_shape}")


def _batched_float32(value: Any, nworld: int, width: int) -> np.ndarray:
    return _batched_array(value, nworld, (width,), np.float32)


def _batched_bool(value: Any, nworld: int, width: int) -> np.ndarray:
    return _batched_array(value, nworld, (width,), bool)


def _batched_vec(value: Any, nworld: int, count: int, width: int) -> np.ndarray:
    return _batched_array(value, nworld, (count, width), np.float32)


def _batched_int32(value: Any, nworld: int, width: int) -> np.ndarray:
    return _batched_array(value, nworld, (width,), np.int32)


def _normalize_quat_wxyz(value: np.ndarray) -> np.ndarray:
    return value / np.linalg.norm(value)


def _mul_quat_wxyz(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return np.asarray(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        dtype=np.float32,
    )


def _quat_to_mat_wxyz(value: np.ndarray) -> np.ndarray:
    w, x, y, z = _normalize_quat_wxyz(value)
    return np.asarray(
        (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
            (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
            (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
        ),
        dtype=np.float32,
    )


def _body_world_pose(source: object) -> tuple[np.ndarray, np.ndarray]:
    nbody = int(source.nbody)
    parent = np.asarray(source.body_parentid, dtype=np.int32).reshape(nbody)
    local_pos = np.asarray(source.body_pos, dtype=np.float32).reshape((nbody, 3))
    local_quat = np.asarray(source.body_quat, dtype=np.float32).reshape((nbody, 4))
    world_pos = np.empty_like(local_pos)
    world_quat = np.empty_like(local_quat)

    world_pos[0] = local_pos[0]
    world_quat[0] = _normalize_quat_wxyz(local_quat[0])
    for bodyid in range(1, nbody):
        parentid = int(parent[bodyid])
        parent_mat = _quat_to_mat_wxyz(world_quat[parentid])
        world_pos[bodyid] = world_pos[parentid] + parent_mat @ local_pos[bodyid]
        world_quat[bodyid] = _normalize_quat_wxyz(
            _mul_quat_wxyz(world_quat[parentid], local_quat[bodyid])
        )
    return world_pos, world_quat


def _static_geom_world_pose(source: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ngeom = int(source.ngeom)
    geom_bodyid = np.asarray(source.geom_bodyid, dtype=np.int32).reshape(ngeom)
    body_weldid = np.asarray(source.body_weldid, dtype=np.int32).reshape(int(source.nbody))
    body_rootid = np.asarray(source.body_rootid, dtype=np.int32).reshape(int(source.nbody))
    body_mocapid = np.asarray(source.body_mocapid, dtype=np.int32).reshape(int(source.nbody))
    static = (body_weldid[geom_bodyid] == 0) & (body_mocapid[body_rootid[geom_bodyid]] == -1)

    body_pos, body_quat = _body_world_pose(source)
    geom_pos = np.asarray(source.geom_pos, dtype=np.float32).reshape((ngeom, 3))
    geom_quat = np.asarray(source.geom_quat, dtype=np.float32).reshape((ngeom, 4))
    world_pos = np.empty_like(geom_pos)
    world_mat = np.empty((ngeom, 3, 3), dtype=np.float32)
    for geomid in np.flatnonzero(static):
        bodyid = int(geom_bodyid[geomid])
        body_mat = _quat_to_mat_wxyz(body_quat[bodyid])
        world_pos[geomid] = body_pos[bodyid] + body_mat @ geom_pos[geomid]
        world_quat = _mul_quat_wxyz(body_quat[bodyid], geom_quat[geomid])
        world_mat[geomid] = _quat_to_mat_wxyz(world_quat)
    return static, world_pos, world_mat


def _import_geom_pose(
    source: object,
    mjd: object | None,
    nworld: int,
    ngeom: int,
) -> tuple[np.ndarray, np.ndarray]:
    geom_xpos = _batched_vec(getattr(mjd, "geom_xpos", None), nworld, ngeom, 3)
    geom_xmat = _batched_array(
        getattr(mjd, "geom_xmat", None), nworld, (ngeom, 3, 3), np.float32
    )
    if isinstance(source, Model):
        return geom_xpos, geom_xmat

    static, static_xpos, static_xmat = _static_geom_world_pose(source)
    source_xmat_valid = np.any(np.abs(geom_xmat[0]) > 0.0, axis=(1, 2))
    rebuild = static & ~source_xmat_valid
    geom_xpos[:, rebuild] = static_xpos[rebuild]
    geom_xmat[:, rebuild] = static_xmat[rebuild]
    return geom_xpos, geom_xmat


def _copy_imported_mass_matrix(
    data: Data,
    model: Model,
    mjm: object,
    mjd: object | None,
    nworld: int,
    device: str,
) -> None:
    if mjd is None:
        return

    import mujoco  # type: ignore[import-not-found]

    source = getattr(mjd, "M", None)
    if source is None:
        raise ValueError("mjd.M is required to import the formal mass matrix")
    packed = np.asarray(source, dtype=np.float32).reshape(-1)
    if packed.size != int(model.nC):
        raise ValueError(f"mjd.M has {packed.size} values, expected nC={model.nC}")

    source_factor = getattr(mjd, "qLD", None)
    if source_factor is None:
        raise ValueError("mjd.qLD is required to import the formal mass factor")
    packed_factor = np.asarray(source_factor, dtype=np.float32).reshape(-1)
    if packed_factor.size != int(model.nC):
        raise ValueError(f"mjd.qLD has {packed_factor.size} values, expected nC={model.nC}")

    data.qLDiagInv = ek.array(
        _batched_float32(getattr(mjd, "qLDiagInv", None), nworld, int(model.nv)),
        dtype=ek.float32,
        device=device,
    )
    data.M = ek.array(np.broadcast_to(packed, (nworld, int(model.nC))).copy(), dtype=ek.float32, device=device)
    layout = m_block_layout(mjm)
    qld_total = int(getattr(model, "qLD_block_total", 0)) + (int(model.nC) if layout["has_sparse"] else 0)
    qld_host = np.zeros((nworld, qld_total), dtype=np.float32)
    if layout["has_dense"]:
        mfull = np.zeros((int(model.nv), int(model.nv)), dtype=np.float64)
        mujoco.mju_sym2dense(
            mfull,
            packed.astype(np.float64),
            np.asarray(model.M_rownnz.numpy(), dtype=np.int32),
            np.asarray(model.M_rowadr.numpy(), dtype=np.int32),
            np.asarray(model.M_colind.numpy(), dtype=np.int32),
        )
        for start, size in layout["dense_blocks"]:
            block = mfull[int(start) : int(start) + int(size), int(start) : int(start) + int(size)]
            if block.any():
                offset = int(model.qLD_block_adr.numpy()[int(start)])
                qld_host[:, offset : offset + int(size) * int(size)] = np.linalg.cholesky(block).reshape(1, -1)
    if layout["has_sparse"]:
        qld_host[:, int(getattr(model, "qLD_block_total", 0)) :] = packed_factor
    data.qLD = ek.array(qld_host, dtype=ek.float32, device=device)


def _copy_imported_tendon_state(
    data: Data,
    model: Model,
    mjd: object | None,
    nworld: int,
    device: str,
) -> None:
    if mjd is None:
        return

    data.ten_J = ek.array(
        _batched_float32(getattr(mjd, "ten_J", None), nworld, int(model.nJten)),
        dtype=ek.float32,
        device=device,
    )
    data.ten_length = ek.array(
        _batched_float32(getattr(mjd, "ten_length", None), nworld, int(model.ntendon)),
        dtype=ek.float32,
        device=device,
    )
    data.ten_velocity = ek.array(
        _batched_float32(getattr(mjd, "ten_velocity", None), nworld, int(model.ntendon)),
        dtype=ek.float32,
        device=device,
    )


def _initialize_sleep_state(
    data: Data,
    model: Model,
    nworld: int,
    device: str,
) -> None:
    data.tree_asleep = ek.full(
        (nworld, int(model.ntree)),
        -(1 + int(MJ_MINAWAKE)),
        dtype=ek.int32,
        device=device,
    )
    data.tree_awake = ek.ones(
        (nworld, int(model.ntree)),
        dtype=ek.int32,
        device=device,
    )
    data.body_awake = ek.ones(
        (nworld, int(model.nbody)),
        dtype=ek.int32,
        device=device,
    )


def _pad_imported_contact_array(value: Any, naconmax: int, contact_count: int, nworld: int) -> np.ndarray:
    array = np.asarray(value)
    if contact_count:
        array = array[:contact_count]
    else:
        array = array[:0]
    if contact_count and nworld > 1:
        array = np.tile(array, (nworld,) + (1,) * (array.ndim - 1))
    target_shape = (naconmax,) + array.shape[1:]
    padded = np.zeros(target_shape, dtype=array.dtype)
    if array.shape[0]:
        padded[: array.shape[0]] = array
    return padded


def _set_contact_field(contact: Contact, name: str, value: Any, sizes: dict[str, int], *, device: str) -> None:
    spec = get_type_hints(Contact)[name]
    setattr(contact, name, _value_array(value, spec, sizes, device=device))


def _copy_imported_contacts(data: Data, model: Model, mjd: object | None, nworld: int, device: str) -> None:
    if mjd is None or not hasattr(mjd, "contact"):
        return

    contact_count = int(getattr(mjd, "ncon", 0) or 0)
    total_count = contact_count * nworld
    naconmax = int(data.naconmax)
    if total_count > naconmax:
        raise ValueError(f"active MuJoCo contacts {total_count} exceed naconmax={naconmax}")

    data.nacon = ek.array(np.array([total_count], dtype=np.int32), dtype=ek.int32, device=device)
    sizes = {
        "*": 1,
        "naconmax": naconmax,
        "nmaxpyramid": int(model.nmaxpyramid),
    }

    for name in (
        "dist",
        "pos",
        "frame",
        "includemargin",
        "friction",
        "solref",
        "solreffriction",
        "solimp",
        "dim",
        "geom",
        "flex",
        "elem",
        "vert",
    ):
        if name in ("flex", "elem", "vert") and int(model.nflex) == 0:
            continue
        value = _pad_imported_contact_array(getattr(mjd.contact, name), naconmax, contact_count, nworld)
        _set_contact_field(data.contact, name, value, sizes, device=device)

    efc_address = np.full((naconmax, int(model.nmaxpyramid)), -1, dtype=np.int32)
    if total_count:
        source_address = np.asarray(mjd.contact.efc_address[:contact_count], dtype=np.int32)
        source_dim = np.asarray(mjd.contact.dim[:contact_count], dtype=np.int32)
        nmaxpyramid = int(model.nmaxpyramid)
        if int(model.opt.cone) == int(ConeType.ELLIPTIC):
            source_ndim = source_dim
        else:
            source_ndim = np.maximum(1, 2 * (source_dim - 1))
        source_ndim = np.minimum(source_ndim, nmaxpyramid).astype(np.int32, copy=False)
        rows = np.arange(total_count, dtype=np.int32)
        address = np.tile(source_address, nworld)
        ndim = np.tile(source_ndim, nworld)
        valid = address >= 0
        for slot in range(nmaxpyramid):
            active = valid & (slot < ndim)
            efc_address[rows[active], slot] = address[active] + slot
    data.contact.efc_address = ek.array(efc_address, dtype=ek.int32, device=device)

    worldid = np.zeros(naconmax, dtype=np.int32)
    if total_count:
        worldid[:total_count] = np.repeat(np.arange(nworld, dtype=np.int32), contact_count)
    data.contact.worldid = ek.array(worldid, dtype=ek.int32, device=device)
    data.contact.type = ek.array(np.ones(naconmax, dtype=np.int32), dtype=ek.int32, device=device)
    data.contact.geomcollisionid = ek.array(np.zeros(naconmax, dtype=np.int32), dtype=ek.int32, device=device)


def _constraint_source_prefix(
    mjd: object,
    name: str,
    nefc: int,
    dtype: object,
) -> np.ndarray:
    source = getattr(mjd, f"efc_{name}", None)
    if source is None:
        raise ValueError(f"mjd.efc_{name} is required when importing active constraints")
    values = np.asarray(source, dtype=dtype).reshape(-1)
    if values.size < nefc:
        raise ValueError(
            f"mjd.efc_{name} has {values.size} values, expected at least {nefc}"
        )
    return values[:nefc]


def _normalize_imported_constraint_jacobian(
    mjm: object,
    mjd: object,
    target_is_sparse: bool,
    nefc: int,
    nv: int,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize MuJoCo's active Jacobian into the formal target layout."""
    import mujoco  # type: ignore[import-not-found]

    source_j = getattr(mjd, "efc_J", None)
    if source_j is None:
        raise ValueError("mjd.efc_J is required when importing active constraints")
    source_is_sparse = bool(mjm.is_sparse) if isinstance(mjm, Model) else bool(mujoco.mj_isSparse(mjm))

    if target_is_sparse:
        capacity = nefc * nv
        values = np.zeros(capacity, dtype=np.float64)
        rownnz = np.zeros(nefc, dtype=np.int32)
        rowadr = np.zeros(nefc, dtype=np.int32)
        colind = np.zeros(capacity, dtype=np.int32)
        if nefc == 0:
            return values.astype(np.float32), rownnz, rowadr, colind

        if source_is_sparse:
            source_rownnz = _constraint_source_prefix(mjd, "J_rownnz", nefc, np.int32)
            source_rowadr = _constraint_source_prefix(mjd, "J_rowadr", nefc, np.int32)
            nnz = int(np.sum(source_rownnz, dtype=np.int64))
            source_col = getattr(mjd, "efc_J_colind", None)
            if source_col is None:
                raise ValueError("mjd.efc_J_colind is required for a sparse source Jacobian")
            source_values = np.asarray(source_j, dtype=np.float64).reshape(-1)
            source_columns = np.asarray(source_col, dtype=np.int32).reshape(-1)
            if source_values.size < nnz or source_columns.size < nnz:
                raise ValueError("sparse source Jacobian arrays are shorter than row nnz")
            rownnz[:] = source_rownnz
            rowadr[:] = source_rowadr
            values[:nnz] = source_values[:nnz]
            colind[:nnz] = source_columns[:nnz]
        else:
            dense = np.asarray(source_j, dtype=np.float64).reshape(-1)
            expected = nefc * nv
            if dense.size < expected:
                raise ValueError(f"mjd.efc_J has {dense.size} values, expected at least {expected}")
            mujoco.mju_dense2sparse(
                values,
                dense[:expected].reshape(nefc, nv),
                rownnz,
                rowadr,
                colind,
            )
        return values.astype(np.float32), rownnz, rowadr, colind

    dense = np.zeros((nefc, nv), dtype=np.float64)
    if nefc == 0:
        return dense.astype(np.float32)
    if source_is_sparse:
        rownnz = _constraint_source_prefix(mjd, "J_rownnz", nefc, np.int32)
        rowadr = _constraint_source_prefix(mjd, "J_rowadr", nefc, np.int32)
        source_col = getattr(mjd, "efc_J_colind", None)
        if source_col is None:
            raise ValueError("mjd.efc_J_colind is required for a sparse source Jacobian")
        mujoco.mju_sparse2dense(
            dense,
            np.asarray(source_j, dtype=np.float64).reshape(-1),
            rownnz,
            rowadr,
            np.asarray(source_col, dtype=np.int32).reshape(-1),
        )
    else:
        source_values = np.asarray(source_j, dtype=np.float64).reshape(-1)
        expected = nefc * nv
        if source_values.size < expected:
            raise ValueError(f"mjd.efc_J has {source_values.size} values, expected at least {expected}")
        dense[:] = source_values[:expected].reshape(nefc, nv)
    return dense.astype(np.float32)


def _copy_imported_constraint_state(
    data: Data,
    model: Model,
    mjm: object,
    mjd: object | None,
    nworld: int,
    device: str,
) -> None:
    if mjd is None:
        return

    nefc = int(getattr(mjd, "nefc", 0) or 0)
    if nefc < 0 or nefc > int(data.njmax):
        raise ValueError(f"mjd.nefc={nefc} exceeds formal njmax={data.njmax}")

    counts = {
        name: int(getattr(mjd, name, 0) or 0)
        for name in ("ne", "nf", "nl")
    }
    if any(value < 0 for value in counts.values()):
        raise ValueError(f"negative constraint count: {counts}")
    if sum(counts.values()) > nefc:
        raise ValueError(f"constraint counts {counts} exceed nefc={nefc}")

    for name in (*counts, "nefc"):
        value = nefc if name == "nefc" else counts[name]
        setattr(
            data,
            name,
            ek.array(
                np.full((nworld,), value, dtype=np.int32),
                dtype=ek.int32,
                device=device,
            ),
        )

    if nefc == 0:
        return

    for name in ("type", "id"):
        values = _constraint_source_prefix(mjd, name, nefc, np.int32)
        target = np.zeros((nworld, int(data.njmax)), dtype=np.int32)
        target[:, :nefc] = values
        setattr(data.efc, name, ek.array(target, dtype=ek.int32, device=device))

    state_values = _constraint_source_prefix(mjd, "state", nefc, np.int32)
    state_target = np.zeros((nworld, int(data.njmax_pad)), dtype=np.int32)
    state_target[:, :nefc] = state_values
    data.efc.state = ek.array(state_target, dtype=ek.int32, device=device)

    for name in ("pos", "margin", "D", "vel", "aref", "frictionloss", "force"):
        values = _constraint_source_prefix(mjd, name, nefc, np.float32)
        if name == "D" or name == "state":
            target = np.zeros((nworld, int(data.njmax_pad)), dtype=np.float32)
        else:
            target = np.zeros((nworld, int(data.njmax)), dtype=np.float32)
        target[:, :nefc] = values
        setattr(data.efc, name, ek.array(target, dtype=ek.float32, device=device))

    island_source = getattr(mjd, "efc_island", None)
    if island_source is not None:
        values = np.asarray(island_source, dtype=np.int32).reshape(-1)
        if values.size < nefc:
            raise ValueError(
                f"mjd.efc_island has {values.size} values, expected at least {nefc}"
            )
        target = np.zeros((nworld, int(data.njmax)), dtype=np.int32)
        target[:, :nefc] = values[:nefc]
        data.efc.island = ek.array(target, dtype=ek.int32, device=device)

    normalized = _normalize_imported_constraint_jacobian(
        mjm,
        mjd,
        bool(model.is_sparse),
        nefc,
        int(model.nv),
    )
    if bool(model.is_sparse):
        j_values, rownnz, rowadr, col_values = normalized
        nnz = int(np.sum(rownnz, dtype=np.int64))
        if nnz > int(data.njmax_nnz):
            raise ValueError(f"constraint Jacobian nnz={nnz} exceeds njmax_nnz={data.njmax_nnz}")

        target_rownnz = np.zeros((nworld, int(data.njmax)), dtype=np.int32)
        target_rowadr = np.zeros((nworld, int(data.njmax)), dtype=np.int32)
        target_col = np.zeros((nworld, 1, int(data.njmax_nnz)), dtype=np.int32)
        target_j = np.zeros((nworld, 1, int(data.njmax_nnz)), dtype=np.float32)
        target_rownnz[:, :nefc] = rownnz
        target_rowadr[:, :nefc] = rowadr
        target_col[:, 0, :nnz] = col_values[:nnz]
        target_j[:, 0, :nnz] = j_values[:nnz]
        data.efc.J_rownnz = ek.array(target_rownnz, dtype=ek.int32, device=device)
        data.efc.J_rowadr = ek.array(target_rowadr, dtype=ek.int32, device=device)
        data.efc.J_colind = ek.array(target_col, dtype=ek.int32, device=device)
        data.efc.J = ek.array(target_j, dtype=ek.float32, device=device)
        return

    nv = int(model.nv)
    j_values = normalized
    expected = nefc * nv
    target_j = np.zeros(
        (nworld, int(data.njmax_pad), int(model.nv_pad)),
        dtype=np.float32,
    )
    if expected:
        target_j[:, :nefc, :nv] = j_values
    data.efc.J = ek.array(target_j, dtype=ek.float32, device=device)


def _copy_imported_island_state(
    data: Data,
    model: Model,
    mjd: object | None,
    nworld: int,
    device: str,
) -> None:
    if mjd is None:
        return
    if int(data.tree_island.shape[1]) == 0:
        return

    ntree = int(model.ntree)
    nv = int(model.nv)
    nisland = int(getattr(mjd, "nisland", 0) or 0)
    if nisland < 0 or nisland > ntree:
        raise ValueError(f"mjd.nisland={nisland} exceeds ntree={ntree}")

    tree_source = getattr(mjd, "tree_island", None)
    dof_source = getattr(mjd, "dof_island", None)
    if tree_source is None or dof_source is None:
        raise ValueError("mjd.tree_island and mjd.dof_island are required")

    tree_values = np.asarray(tree_source, dtype=np.int32).reshape(-1)
    dof_values = np.asarray(dof_source, dtype=np.int32).reshape(-1)
    if tree_values.size != ntree:
        raise ValueError(f"mjd.tree_island has {tree_values.size} values, expected {ntree}")
    if dof_values.size != nv:
        raise ValueError(f"mjd.dof_island has {dof_values.size} values, expected {nv}")

    if tuple(data.tree_island.shape) != (nworld, ntree):
        raise ValueError(
            f"formal tree_island shape {data.tree_island.shape} does not match {(nworld, ntree)}"
        )
    if tuple(data.dof_island.shape) != (nworld, nv):
        raise ValueError(
            f"formal dof_island shape {data.dof_island.shape} does not match {(nworld, nv)}"
        )

    data.nisland = ek.array(
        np.full((nworld,), nisland, dtype=np.int32),
        dtype=ek.int32,
        device=device,
    )
    data.tree_island = ek.array(
        np.tile(tree_values, (nworld, 1)),
        dtype=ek.int32,
        device=device,
    )
    data.dof_island = ek.array(
        np.tile(dof_values, (nworld, 1)),
        dtype=ek.int32,
        device=device,
    )


def make_data(
    mjm: mujoco.MjModel | Model,
    nworld: int = 1,
    nconmax: int | None = None,
    nccdmax: int | None = None,
    njmax: int | None = None,
    njmax_nnz: int | None = None,
    naconmax: int | None = None,
    naccdmax: int | None = None,
    *,
    device: str | None = None,
) -> Data:
    """Create a ``Data`` object on device."""
    device = _resolve_device(device, mjm)
    model = put_model(mjm, device=device)
    if nconmax is None:
        nconmax = _default_nconmax(mjm)
    if njmax is None:
        njmax = _default_njmax(mjm)
    if nworld < 1:
        raise ValueError(f"nworld must be >= 1, got {nworld}")
    if nconmax < 0:
        raise ValueError(f"nconmax must be >= 0, got {nconmax}")
    if njmax < 0:
        raise ValueError(f"njmax must be >= 0, got {njmax}")
    if nccdmax is not None and (nccdmax < 0 or nccdmax > nconmax):
        raise ValueError(f"nccdmax ({nccdmax}) must satisfy 0 <= nccdmax <= nconmax ({nconmax})")

    resolved_naconmax = _resolve_batch_size(naconmax, nconmax, nworld, 0)
    resolved_naccdmax = _resolve_batch_size(naccdmax, nccdmax, nworld, resolved_naconmax)
    if njmax_nnz is None:
        njmax_nnz = _default_njmax_nnz(mjm, nconmax, njmax) if bool(model.is_sparse) else int(njmax) * int(model.nv)
    if njmax_nnz < 0:
        raise ValueError(f"njmax_nnz must be >= 0, got {njmax_nnz}")
    data = _allocate_data(
        model,
        nworld=nworld,
        device=device,
        nconmax=nconmax,
        njmax=njmax,
        njmax_nnz=njmax_nnz,
        naconmax=resolved_naconmax,
        naccdmax=resolved_naccdmax,
    )
    _initialize_sleep_state(data, model, nworld, device)
    if isinstance(mjm, Model):
        _allocate_island_arrays(model, data, nworld, int(njmax), ENABLE_ISLANDS, None)
        data.qpos = ek.array(
            _batched_float32(_host_array(model.qpos0, np.float32)[0], nworld, model.nq),
            dtype=ek.float32,
            device=device,
        )
        body_mocapid = _host_array(model.body_mocapid, np.int32).reshape(-1)
        mocap_body = np.flatnonzero(body_mocapid >= 0)
        if mocap_body.size:
            mocap_body = mocap_body[np.argsort(body_mocapid[mocap_body])]
        body_pos = _host_array(model.body_pos, np.float32)[0].reshape((-1, 3))
        body_quat = _host_array(model.body_quat, np.float32)[0].reshape((-1, 4))
        data.mocap_pos = ek.array(
            _batched_vec(body_pos[mocap_body] if mocap_body.size else None, nworld, model.nmocap, 3),
            dtype=ek.vec3,
            device=device,
        )
        data.mocap_quat = ek.array(
            _batched_vec(body_quat[mocap_body] if mocap_body.size else None, nworld, model.nmocap, 4),
            dtype=ek.quat,
            device=device,
        )
        if int(model.neq) > 0:
            eq_active0 = np.asarray(model.eq_active0.numpy(), dtype=bool).reshape(-1)
            data.eq_active = ek.array(
                np.tile(eq_active0, (nworld, 1)),
                dtype=bool,
                device=device,
            )
        from mujoco_ektro._src.smooth import kinematics

        kinematics(model, data)
        return data

    import mujoco  # type: ignore[import-not-found]

    mjd = mujoco.MjData(mjm)
    mujoco.mj_kinematics(mjm, mjd)
    _allocate_island_arrays(model, data, nworld, int(njmax), ENABLE_ISLANDS, mjd)
    data.qpos = ek.array(
        _batched_float32(getattr(mjm, "qpos0", None), nworld, model.nq),
        dtype=ek.float32,
        device=device,
    )
    data.xpos = ek.array(
        _batched_vec(mjd.xpos, nworld, model.nbody, 3),
        dtype=ek.vec3,
        device=device,
    )
    data.xquat = ek.array(
        _batched_vec(mjd.xquat, nworld, model.nbody, 4),
        dtype=ek.quat,
        device=device,
    )
    data.xmat = ek.array(
        _batched_array(mjd.xmat, nworld, (model.nbody, 3, 3), np.float32),
        dtype=ek.mat33,
        device=device,
    )
    data.ximat = ek.array(
        _batched_array(mjd.ximat, nworld, (model.nbody, 3, 3), np.float32),
        dtype=ek.mat33,
        device=device,
    )
    data.geom_xpos = ek.array(
        _batched_vec(mjd.geom_xpos, nworld, model.ngeom, 3),
        dtype=ek.vec3,
        device=device,
    )
    data.geom_xmat = ek.array(
        _batched_array(mjd.geom_xmat, nworld, (model.ngeom, 3, 3), np.float32),
        dtype=ek.mat33,
        device=device,
    )
    body_mocapid = np.asarray(getattr(mjm, "body_mocapid", ()), dtype=np.int32).reshape(-1)
    mocap_body = np.flatnonzero(body_mocapid >= 0)
    if mocap_body.size:
        mocap_body = mocap_body[np.argsort(body_mocapid[mocap_body])]
    body_pos = np.asarray(getattr(mjm, "body_pos", ()), dtype=np.float32).reshape((-1, 3))
    body_quat = np.asarray(getattr(mjm, "body_quat", ()), dtype=np.float32).reshape((-1, 4))
    data.mocap_pos = ek.array(
        _batched_vec(body_pos[mocap_body] if mocap_body.size else None, nworld, model.nmocap, 3),
        dtype=ek.vec3,
        device=device,
    )
    data.mocap_quat = ek.array(
        _batched_vec(body_quat[mocap_body] if mocap_body.size else None, nworld, model.nmocap, 4),
        dtype=ek.quat,
        device=device,
    )
    if int(model.neq) > 0:
        eq_active0 = np.asarray(model.eq_active0.numpy(), dtype=bool).reshape(-1)
        data.eq_active = ek.array(
            np.tile(eq_active0, (nworld, 1)),
            dtype=bool,
            device=device,
        )
    return data


def put_data(
    mjm: mujoco.MjModel | Model,
    mjd: mujoco.MjData | None,
    nworld: int = 1,
    nconmax: int | None = None,
    nccdmax: int | None = None,
    njmax: int | None = None,
    njmax_nnz: int | None = None,
    naconmax: int | None = None,
    naccdmax: int | None = None,
    *,
    device: str | None = None,
) -> Data:
    """Move ``mujoco.MjData`` from host to device."""
    device = _resolve_device(device, mjm)
    # Match MuJoCo-Warp's put_data contract: derived kinematic arrays in the
    # caller-provided MjData must be valid before copying them to the device.
    # A freshly allocated MjData leaves xpos/xquat/xmat zeroed; forwarding that
    # state makes the world body's zero quaternion poison the first kinematics
    # pass and drops every fixed body's root orientation.
    if mjd is not None and not isinstance(mjm, Model):
        import mujoco  # type: ignore[import-not-found]

        mujoco.mj_kinematics(mjm, mjd)
    model = put_model(mjm, device=device)
    if nconmax is None:
        nconmax = _default_nconmax(mjm, mjd)
    if njmax is None:
        njmax = _default_njmax(mjm, mjd)
    if nworld < 1:
        raise ValueError(f"nworld must be >= 1, got {nworld}")
    if nconmax < 0:
        raise ValueError(f"nconmax must be >= 0, got {nconmax}")
    if njmax < 0:
        raise ValueError(f"njmax must be >= 0, got {njmax}")
    if nccdmax is not None and (nccdmax < 0 or nccdmax > nconmax):
        raise ValueError(f"nccdmax ({nccdmax}) must satisfy 0 <= nccdmax <= nconmax ({nconmax})")

    naconmax_is_input = naconmax is not None
    resolved_naconmax = _resolve_batch_size(naconmax, nconmax, nworld, 0)
    if mjd is not None:
        mjd_ncon = int(getattr(mjd, "ncon", 0) or 0)
        if not naconmax_is_input and mjd_ncon > resolved_naconmax:
            raise ValueError(f"nconmax overflow (nconmax must be >= {mjd_ncon})")
        if resolved_naconmax < mjd_ncon * nworld:
            raise ValueError(f"naconmax overflow (naconmax must be >= {mjd_ncon * nworld})")
    resolved_naccdmax = _resolve_batch_size(naccdmax, nccdmax, nworld, resolved_naconmax)
    if mjd is not None and int(getattr(mjd, "nefc", 0) or 0) > njmax:
        raise ValueError(f"njmax overflow (njmax must be >= {int(mjd.nefc)})")
    if njmax_nnz is None:
        njmax_nnz = _default_njmax_nnz(mjm, nconmax, njmax) if bool(model.is_sparse) else int(njmax) * int(model.nv)
    if njmax_nnz < 0:
        raise ValueError(f"njmax_nnz must be >= 0, got {njmax_nnz}")
    data = _allocate_data(
        model,
        nworld=nworld,
        device=device,
        nconmax=nconmax,
        njmax=njmax,
        njmax_nnz=njmax_nnz,
        naconmax=resolved_naconmax,
        naccdmax=resolved_naccdmax,
    )
    _initialize_sleep_state(data, model, nworld, device)
    _allocate_island_arrays(model, data, nworld, int(njmax), ENABLE_ISLANDS, mjd)
    if mjd is not None:
        ek.fill(data.solver_niter, int(np.asarray(mjd.solver_niter).reshape(-1)[0]))
        scalar_fields = (
            ("ne", np.int32),
            ("nf", np.int32),
            ("nl", np.int32),
            ("nefc", np.int32),
            ("ntree_awake", np.int32),
            ("nbody_awake", np.int32),
            ("nv_awake", np.int32),
        )
        for name, dtype in scalar_fields:
            value = getattr(mjd, name, 0)
            setattr(data, name, ek.array(np.full((nworld,), value, dtype=dtype), dtype=ek.int32, device=device))
        ek.fill(data.time, float(mjd.time))
        data.energy = ek.array(_batched_array(getattr(mjd, "energy", None), nworld, (2,), np.float32), dtype=ek.vec2, device=device)
        data.light_xpos = ek.array(_batched_vec(getattr(mjd, "light_xpos", None), nworld, model.nlight, 3), dtype=ek.vec3, device=device)
        data.light_xdir = ek.array(_batched_vec(getattr(mjd, "light_xdir", None), nworld, model.nlight, 3), dtype=ek.vec3, device=device)
        data.ten_wrapadr = ek.array(_batched_int32(getattr(mjd, "ten_wrapadr", None), nworld, model.ntendon), dtype=ek.int32, device=device)
        data.ten_wrapnum = ek.array(_batched_int32(getattr(mjd, "ten_wrapnum", None), nworld, model.ntendon), dtype=ek.int32, device=device)
        data.wrap_obj = ek.array(_batched_array(getattr(mjd, "wrap_obj", None), nworld, (model.nwrap, 2), np.int32), dtype=ek.vec2i, device=device)
        data.wrap_xpos = ek.array(_batched_vec(getattr(mjd, "wrap_xpos", None), nworld, model.nwrap, 6), dtype=ek.spatial_vector, device=device)
        data.crb = ek.array(_batched_array(getattr(mjd, "crb", None), nworld, (model.nbody, 10), np.float32), dtype=vec10, device=device)
        data.body_awake = ek.array(_batched_int32(getattr(mjd, "body_awake", None), nworld, model.nbody), dtype=ek.int32, device=device)
        data.body_awake_ind = ek.array(_batched_int32(getattr(mjd, "body_awake_ind", None), nworld, model.nbody), dtype=ek.int32, device=device)
        data.dof_awake_ind = ek.array(_batched_int32(getattr(mjd, "dof_awake_ind", None), nworld, model.nv), dtype=ek.int32, device=device)
        data.tree_asleep = ek.array(_batched_int32(getattr(mjd, "tree_asleep", None), nworld, model.ntree), dtype=ek.int32, device=device)
        data.tree_awake = ek.array(_batched_int32(getattr(mjd, "tree_awake", None), nworld, model.ntree), dtype=ek.int32, device=device)
        data.qfrc_spring = ek.array(_batched_float32(getattr(mjd, "qfrc_spring", None), nworld, model.nv), dtype=ek.float32, device=device)
        data.qfrc_damper = ek.array(_batched_float32(getattr(mjd, "qfrc_damper", None), nworld, model.nv), dtype=ek.float32, device=device)
        data.qfrc_gravcomp = ek.array(_batched_float32(getattr(mjd, "qfrc_gravcomp", None), nworld, model.nv), dtype=ek.float32, device=device)
        data.qfrc_fluid = ek.array(_batched_float32(getattr(mjd, "qfrc_fluid", None), nworld, model.nv), dtype=ek.float32, device=device)
        data.subtree_linvel = ek.array(_batched_vec(getattr(mjd, "subtree_linvel", None), nworld, model.nbody, 3), dtype=ek.vec3, device=device)
        data.subtree_angmom = ek.array(_batched_vec(getattr(mjd, "subtree_angmom", None), nworld, model.nbody, 3), dtype=ek.vec3, device=device)
        data.qLU = ek.array(_batched_array(getattr(mjd, "qLU", None), nworld, (model.nD,), np.float32), dtype=ek.float32, device=device)
        data.qfrc_inverse = ek.array(_batched_float32(getattr(mjd, "qfrc_inverse", None), nworld, model.nv), dtype=ek.float32, device=device)
        data.cacc = ek.array(_batched_vec(getattr(mjd, "cacc", None), nworld, model.nbody, 6), dtype=ek.spatial_vector, device=device)
        data.cfrc_int = ek.array(_batched_vec(getattr(mjd, "cfrc_int", None), nworld, model.nbody, 6), dtype=ek.spatial_vector, device=device)
        data.cfrc_ext = ek.array(_batched_vec(getattr(mjd, "cfrc_ext", None), nworld, model.nbody, 6), dtype=ek.spatial_vector, device=device)
    data.qpos = ek.array(_batched_float32(getattr(mjd, "qpos", None), nworld, model.nq), dtype=ek.float32, device=device)
    data.qvel = ek.array(_batched_float32(getattr(mjd, "qvel", None), nworld, model.nv), dtype=ek.float32, device=device)
    data.act = ek.array(_batched_float32(getattr(mjd, "act", None), nworld, model.na), dtype=ek.float32, device=device)
    data.history = ek.array(
        _batched_float32(getattr(mjd, "history", None), nworld, model.nhistory),
        dtype=ek.float32,
        device=device,
    )
    data.qacc_warmstart = ek.array(
        _batched_float32(getattr(mjd, "qacc_warmstart", None), nworld, model.nv),
        dtype=ek.float32,
        device=device,
    )
    data.ctrl = ek.array(_batched_float32(getattr(mjd, "ctrl", None), nworld, model.nu), dtype=ek.float32, device=device)
    data.qfrc_applied = ek.array(
        _batched_float32(getattr(mjd, "qfrc_applied", None), nworld, model.nv),
        dtype=ek.float32,
        device=device,
    )
    data.userdata = ek.array(
        _batched_float32(getattr(mjd, "userdata", None), nworld, model.nuserdata),
        dtype=ek.float32,
        device=device,
    )
    if mjd is not None:
        data.qfrc_actuator = ek.array(
            _batched_float32(getattr(mjd, "qfrc_actuator"), nworld, model.nv),
            dtype=ek.float32,
            device=device,
        )
        data.qfrc_constraint = ek.array(
            _batched_float32(getattr(mjd, "qfrc_constraint"), nworld, model.nv),
            dtype=ek.float32,
            device=device,
        )
    data.xfrc_applied = ek.array(
        _batched_vec(getattr(mjd, "xfrc_applied", None), nworld, model.nbody, 6),
        dtype=ek.spatial_vector,
        device=device,
    )
    data.eq_active = ek.array(_batched_bool(getattr(mjd, "eq_active", None), nworld, model.neq), dtype=bool, device=device)
    data.mocap_pos = ek.array(
        _batched_vec(getattr(mjd, "mocap_pos", None), nworld, model.nmocap, 3),
        dtype=ek.vec3,
        device=device,
    )
    data.mocap_quat = ek.array(
        _batched_vec(getattr(mjd, "mocap_quat", None), nworld, model.nmocap, 4),
        dtype=ek.quat,
        device=device,
    )
    data.xpos = ek.array(
        _batched_vec(getattr(mjd, "xpos", None), nworld, model.nbody, 3),
        dtype=ek.vec3,
        device=device,
    )
    data.xipos = ek.array(
        _batched_vec(getattr(mjd, "xipos", None), nworld, model.nbody, 3),
        dtype=ek.vec3,
        device=device,
    )
    data.ximat = ek.array(
        _batched_array(getattr(mjd, "ximat", None), nworld, (model.nbody, 3, 3), np.float32),
        dtype=ek.mat33,
        device=device,
    )
    data.xmat = ek.array(
        _batched_array(getattr(mjd, "xmat", None), nworld, (model.nbody, 3, 3), np.float32),
        dtype=ek.mat33,
        device=device,
    )
    data.xquat = ek.array(
        _batched_vec(getattr(mjd, "xquat", None), nworld, model.nbody, 4),
        dtype=ek.quat,
        device=device,
    )
    data.xanchor = ek.array(
        _batched_vec(getattr(mjd, "xanchor", None), nworld, model.njnt, 3),
        dtype=ek.vec3,
        device=device,
    )
    data.xaxis = ek.array(
        _batched_vec(getattr(mjd, "xaxis", None), nworld, model.njnt, 3),
        dtype=ek.vec3,
        device=device,
    )
    geom_xpos, geom_xmat = _import_geom_pose(mjm, mjd, nworld, model.ngeom)
    data.geom_xpos = ek.array(geom_xpos, dtype=ek.vec3, device=device)
    data.geom_xmat = ek.array(geom_xmat, dtype=ek.mat33, device=device)
    data.site_xpos = ek.array(
        _batched_vec(getattr(mjd, "site_xpos", None), nworld, model.nsite, 3),
        dtype=ek.vec3,
        device=device,
    )
    data.site_xmat = ek.array(
        _batched_array(getattr(mjd, "site_xmat", None), nworld, (model.nsite, 3, 3), np.float32),
        dtype=ek.mat33,
        device=device,
    )
    data.cam_xpos = ek.array(
        _batched_vec(getattr(mjd, "cam_xpos", None), nworld, model.ncam, 3),
        dtype=ek.vec3,
        device=device,
    )
    data.cam_xmat = ek.array(
        _batched_array(getattr(mjd, "cam_xmat", None), nworld, (model.ncam, 3, 3), np.float32),
        dtype=ek.mat33,
        device=device,
    )
    data.subtree_com = ek.array(
        _batched_vec(getattr(mjd, "subtree_com", None), nworld, model.nbody, 3),
        dtype=ek.vec3,
        device=device,
    )
    data.cdof = ek.array(
        _batched_vec(getattr(mjd, "cdof", None), nworld, model.nv, 6),
        dtype=ek.spatial_vector,
        device=device,
    )
    data.cvel = ek.array(
        _batched_vec(getattr(mjd, "cvel", None), nworld, model.nbody, 6),
        dtype=ek.spatial_vector,
        device=device,
    )
    data.cdof_dot = ek.array(
        _batched_vec(getattr(mjd, "cdof_dot", None), nworld, model.nv, 6),
        dtype=ek.spatial_vector,
        device=device,
    )
    data.cinert = ek.array(
        _batched_array(getattr(mjd, "cinert", None), nworld, (model.nbody, 10), np.float32),
        dtype=vec10,
        device=device,
    )
    data.flexvert_xpos = ek.array(
        _batched_vec(getattr(mjd, "flexvert_xpos", None), nworld, model.nflexvert, 3),
        dtype=ek.vec3,
        device=device,
    )
    data.flexedge_J = ek.array(
        _batched_float32(getattr(mjd, "flexedge_J", None), nworld, model.nJfe),
        dtype=ek.float32,
        device=device,
    )
    data.flexedge_length = ek.array(
        _batched_float32(getattr(mjd, "flexedge_length", None), nworld, model.nflexedge),
        dtype=ek.float32,
        device=device,
    )
    data.flexedge_velocity = ek.array(
        _batched_float32(getattr(mjd, "flexedge_velocity", None), nworld, model.nflexedge),
        dtype=ek.float32,
        device=device,
    )
    data.qacc = ek.array(_batched_float32(getattr(mjd, "qacc", None), nworld, model.nv), dtype=ek.float32, device=device)
    data.qacc_smooth = ek.array(
        _batched_float32(getattr(mjd, "qacc_smooth", None), nworld, model.nv),
        dtype=ek.float32,
        device=device,
    )
    data.act_dot = ek.array(_batched_float32(getattr(mjd, "act_dot", None), nworld, model.na), dtype=ek.float32, device=device)
    data.qfrc_bias = ek.array(
        _batched_float32(getattr(mjd, "qfrc_bias", None), nworld, model.nv),
        dtype=ek.float32,
        device=device,
    )
    data.qfrc_passive = ek.array(
        _batched_float32(getattr(mjd, "qfrc_passive", None), nworld, model.nv),
        dtype=ek.float32,
        device=device,
    )
    data.qfrc_smooth = ek.array(
        _batched_float32(getattr(mjd, "qfrc_smooth", None), nworld, model.nv),
        dtype=ek.float32,
        device=device,
    )
    data.sensordata = ek.array(
        _batched_float32(getattr(mjd, "sensordata", None), nworld, model.nsensordata),
        dtype=ek.float32,
        device=device,
    )
    data.actuator_length = ek.array(
        _batched_float32(getattr(mjd, "actuator_length", None), nworld, model.nu),
        dtype=ek.float32,
        device=device,
    )
    data.actuator_velocity = ek.array(
        _batched_float32(getattr(mjd, "actuator_velocity", None), nworld, model.nu),
        dtype=ek.float32,
        device=device,
    )
    data.actuator_force = ek.array(
        _batched_float32(getattr(mjd, "actuator_force", None), nworld, model.nu),
        dtype=ek.float32,
        device=device,
    )
    data.moment_rownnz = ek.array(
        _batched_int32(getattr(mjd, "moment_rownnz", None), nworld, model.nu),
        dtype=ek.int32,
        device=device,
    )
    data.moment_rowadr = ek.array(
        _batched_int32(getattr(mjd, "moment_rowadr", None), nworld, model.nu),
        dtype=ek.int32,
        device=device,
    )
    data.moment_colind = ek.array(
        _batched_int32(getattr(mjd, "moment_colind", None), nworld, model.nJmom),
        dtype=ek.int32,
        device=device,
    )
    data.actuator_moment = ek.array(
        _batched_float32(getattr(mjd, "actuator_moment", None), nworld, model.nJmom),
        dtype=ek.float32,
        device=device,
    )
    _copy_imported_mass_matrix(data, model, mjm, mjd, nworld, device)
    _copy_imported_tendon_state(data, model, mjd, nworld, device)
    _copy_imported_contacts(data, model, mjd, nworld, device)
    _copy_imported_constraint_state(data, model, mjm, mjd, nworld, device)
    _copy_imported_island_state(data, model, mjd, nworld, device)
    if str(device).startswith("musa"):
        # Imported state includes asynchronous kernel copies.  Complete fixture
        # construction before a caller can launch an unrelated Data operation.
        ek.synchronize(device=device)
    return data


def _formal_numpy(value: object) -> np.ndarray:
    if not isinstance(value, ek.EkArray):
        raise TypeError(f"formal get_data_into expected an Ektro array, got {type(value).__name__}")
    return np.asarray(value.to_numpy())


def get_data_into(result: mujoco.MjData, mjm: mujoco.MjModel, d: Data, world_id: int = 0) -> None:
    """Copy one world's state from device ``Data`` into an existing ``mujoco.MjData``."""

    import mujoco  # type: ignore[import-not-found]

    if world_id < 0 or world_id >= int(d.nworld):
        raise IndexError(f"world_id {world_id} is outside [0, {d.nworld})")

    nacon = min(int(_formal_numpy(d.nacon)[0]), int(d.naconmax))
    nefc = min(int(_formal_numpy(d.nefc)[world_id]), int(d.njmax))
    contact_worldid = _formal_numpy(d.contact.worldid)
    ncon_filter = np.zeros(contact_worldid.shape, dtype=bool)
    ncon_filter[:nacon] = contact_worldid[:nacon] == world_id
    ncon = int(np.count_nonzero(ncon_filter))

    if ncon != int(result.ncon) or nefc != int(result.nefc):
        mujoco._functions._realloc_con_efc(result, ncon=ncon, nefc=nefc, nJ=nefc * int(mjm.nv))

    ne = int(_formal_numpy(d.ne)[world_id])
    nf = int(_formal_numpy(d.nf)[world_id])
    nl = int(_formal_numpy(d.nl)[world_id])

    if ncon > 0:
        efc_idx_efl = np.arange(ne + nf + nl, dtype=np.int32)
        contact_dim = _formal_numpy(d.contact.dim)[ncon_filter]
        contact_efc_address = _formal_numpy(d.contact.efc_address)[ncon_filter]
        efc_idx_contact: list[np.ndarray] = []
        ordered_address = [ne + nf + nl]
        for contact_id in range(ncon):
            dim = int(contact_dim[contact_id])
            if int(mjm.opt.cone) == int(mujoco.mjtCone.mjCONE_PYRAMIDAL):
                row_count = max(1, 2 * (dim - 1))
            else:
                row_count = dim
            efc_idx_contact.append(np.asarray(contact_efc_address[contact_id, :row_count], dtype=np.int32))
            if contact_id < ncon - 1:
                ordered_address.append(ordered_address[-1] + row_count)
        efc_idx = np.concatenate((efc_idx_efl, *efc_idx_contact))
        contact_efc_address_ordered = np.asarray(ordered_address, dtype=np.int32)
    else:
        efc_idx = np.arange(nefc, dtype=np.int32)
        contact_efc_address_ordered = np.empty((0,), dtype=np.int32)
    efc_idx = efc_idx[:nefc]

    result.solver_niter[0] = _formal_numpy(d.solver_niter)[world_id]
    result.ncon = ncon
    result.ne = ne
    result.nf = nf
    result.nl = nl
    result.time = _formal_numpy(d.time)[world_id]
    result.energy[:] = _formal_numpy(d.energy)[world_id]
    result.qpos[:] = _formal_numpy(d.qpos)[world_id]
    result.qvel[:] = _formal_numpy(d.qvel)[world_id]
    result.act[:] = _formal_numpy(d.act)[world_id]
    result.qacc_warmstart[:] = _formal_numpy(d.qacc_warmstart)[world_id]
    result.ctrl[:] = _formal_numpy(d.ctrl)[world_id]
    result.qfrc_applied[:] = _formal_numpy(d.qfrc_applied)[world_id]
    result.xfrc_applied[:] = _formal_numpy(d.xfrc_applied)[world_id]
    result.eq_active[:] = _formal_numpy(d.eq_active)[world_id]
    result.mocap_pos[:] = _formal_numpy(d.mocap_pos)[world_id]
    result.mocap_quat[:] = _formal_numpy(d.mocap_quat)[world_id]
    result.qacc[:] = _formal_numpy(d.qacc)[world_id]
    result.act_dot[:] = _formal_numpy(d.act_dot)[world_id]
    result.xpos[:] = _formal_numpy(d.xpos)[world_id]
    result.xquat[:] = _formal_numpy(d.xquat)[world_id]
    result.xmat[:] = _formal_numpy(d.xmat)[world_id].reshape((-1, 9))
    result.xipos[:] = _formal_numpy(d.xipos)[world_id]
    result.ximat[:] = _formal_numpy(d.ximat)[world_id].reshape((-1, 9))
    result.xanchor[:] = _formal_numpy(d.xanchor)[world_id]
    result.xaxis[:] = _formal_numpy(d.xaxis)[world_id]
    result.geom_xpos[:] = _formal_numpy(d.geom_xpos)[world_id]
    result.geom_xmat[:] = _formal_numpy(d.geom_xmat)[world_id].reshape((-1, 9))
    result.site_xpos[:] = _formal_numpy(d.site_xpos)[world_id]
    result.site_xmat[:] = _formal_numpy(d.site_xmat)[world_id].reshape((-1, 9))
    result.cam_xpos[:] = _formal_numpy(d.cam_xpos)[world_id]
    result.cam_xmat[:] = _formal_numpy(d.cam_xmat)[world_id].reshape((-1, 9))
    result.light_xpos[:] = _formal_numpy(d.light_xpos)[world_id]
    result.light_xdir[:] = _formal_numpy(d.light_xdir)[world_id]
    result.subtree_com[:] = _formal_numpy(d.subtree_com)[world_id]
    result.cdof[:] = _formal_numpy(d.cdof)[world_id]
    result.cinert[:] = _formal_numpy(d.cinert)[world_id]
    result.flexvert_xpos[:] = _formal_numpy(d.flexvert_xpos)[world_id]
    if int(mjm.nflexedge) > 0:
        result.flexedge_J[:] = _formal_numpy(d.flexedge_J)[world_id].reshape(-1)
    result.flexedge_length[:] = _formal_numpy(d.flexedge_length)[world_id]
    result.flexedge_velocity[:] = _formal_numpy(d.flexedge_velocity)[world_id]
    result.actuator_length[:] = _formal_numpy(d.actuator_length)[world_id]
    result.moment_rownnz[:] = _formal_numpy(d.moment_rownnz)[world_id]
    result.moment_rowadr[:] = _formal_numpy(d.moment_rowadr)[world_id]
    if int(mjm.nu) > 0:
        result.moment_colind[:] = _formal_numpy(d.moment_colind)[world_id]
        result.actuator_moment[:] = _formal_numpy(d.actuator_moment)[world_id]
    result.crb[:] = _formal_numpy(d.crb)[world_id]
    result.qLDiagInv[:] = _formal_numpy(d.qLDiagInv)[world_id]
    result.ten_velocity[:] = _formal_numpy(d.ten_velocity)[world_id]
    result.actuator_velocity[:] = _formal_numpy(d.actuator_velocity)[world_id]
    result.cvel[:] = _formal_numpy(d.cvel)[world_id]
    result.cdof_dot[:] = _formal_numpy(d.cdof_dot)[world_id]
    result.qfrc_bias[:] = _formal_numpy(d.qfrc_bias)[world_id]
    result.qfrc_spring[:] = _formal_numpy(d.qfrc_spring)[world_id]
    result.qfrc_damper[:] = _formal_numpy(d.qfrc_damper)[world_id]
    result.qfrc_gravcomp[:] = _formal_numpy(d.qfrc_gravcomp)[world_id]
    result.qfrc_fluid[:] = _formal_numpy(d.qfrc_fluid)[world_id]
    result.qfrc_passive[:] = _formal_numpy(d.qfrc_passive)[world_id]
    result.subtree_linvel[:] = _formal_numpy(d.subtree_linvel)[world_id]
    result.subtree_angmom[:] = _formal_numpy(d.subtree_angmom)[world_id]
    result.actuator_force[:] = _formal_numpy(d.actuator_force)[world_id]
    result.qfrc_actuator[:] = _formal_numpy(d.qfrc_actuator)[world_id]
    result.qfrc_smooth[:] = _formal_numpy(d.qfrc_smooth)[world_id]
    result.qacc_smooth[:] = _formal_numpy(d.qacc_smooth)[world_id]
    result.qfrc_constraint[:] = _formal_numpy(d.qfrc_constraint)[world_id]
    result.qfrc_inverse[:] = _formal_numpy(d.qfrc_inverse)[world_id]
    if int(mjm.nhistory) > 0:
        result.history[:] = _formal_numpy(d.history)[world_id]

    result.contact.dist[:ncon] = _formal_numpy(d.contact.dist)[ncon_filter]
    result.contact.pos[:ncon] = _formal_numpy(d.contact.pos)[ncon_filter]
    result.contact.frame[:ncon] = _formal_numpy(d.contact.frame)[ncon_filter].reshape((-1, 9))
    result.contact.includemargin[:ncon] = _formal_numpy(d.contact.includemargin)[ncon_filter]
    result.contact.friction[:ncon] = _formal_numpy(d.contact.friction)[ncon_filter]
    result.contact.solref[:ncon] = _formal_numpy(d.contact.solref)[ncon_filter]
    result.contact.solreffriction[:ncon] = _formal_numpy(d.contact.solreffriction)[ncon_filter]
    result.contact.solimp[:ncon] = _formal_numpy(d.contact.solimp)[ncon_filter]
    result.contact.dim[:ncon] = _formal_numpy(d.contact.dim)[ncon_filter]
    result.contact.geom[:ncon] = _formal_numpy(d.contact.geom)[ncon_filter]
    if int(mjm.nflex) > 0:
        result.contact.flex[:ncon] = _formal_numpy(d.contact.flex)[ncon_filter]
        result.contact.elem[:ncon] = _formal_numpy(d.contact.elem)[ncon_filter]
        result.contact.vert[:ncon] = _formal_numpy(d.contact.vert)[ncon_filter]
    result.contact.efc_address[:ncon] = contact_efc_address_ordered[:ncon]

    result.M[:] = _formal_numpy(d.M)[world_id, : int(mjm.nC)]
    if hasattr(result, "userdata") and int(getattr(mjm, "nuserdata", 0)) > 0:
        result.userdata[:] = _formal_numpy(d.userdata)[world_id, : int(mjm.nuserdata)]

    # The formal qLD stores packed dense/simplified factors, whereas MuJoCo's
    # qLD is always the nC-length sparse LDL buffer.  Re-factor from M when
    # the model uses dense or simple blocks; only pure sparse models can copy
    # the formal tail directly.
    layout = m_block_layout(mjm)
    if layout["has_dense"] or layout["has_simple"]:
        mujoco.mj_factorM(mjm, result)
    else:
        result.qLD[:] = _formal_numpy(d.qLD)[world_id, -int(mjm.nC) :]

    sparse = bool(mujoco.mj_isSparse(mjm))

    if nefc > 0:
        formal_jacobian_is_compact = tuple(d.efc.J.shape[1:]) == (1, int(d.njmax_nnz))
        if formal_jacobian_is_compact:
            efc_j = np.zeros((nefc, int(mjm.nv)), dtype=np.float64)
            mujoco.mju_sparse2dense(
                efc_j,
                _formal_numpy(d.efc.J)[world_id, 0],
                _formal_numpy(d.efc.J_rownnz)[world_id, :nefc],
                _formal_numpy(d.efc.J_rowadr)[world_id, :nefc],
                _formal_numpy(d.efc.J_colind)[world_id, 0],
            )
        else:
            efc_j = _formal_numpy(d.efc.J)[world_id, :nefc, : int(mjm.nv)]

        if sparse:
            mujoco.mju_dense2sparse(
                result.efc_J,
                efc_j[efc_idx],
                result.efc_J_rownnz,
                result.efc_J_rowadr,
                result.efc_J_colind,
            )
        else:
            result.efc_J[: nefc * int(mjm.nv)] = efc_j[efc_idx].reshape(-1)

    result.efc_type[:] = _formal_numpy(d.efc.type)[world_id, efc_idx]
    result.efc_id[:] = _formal_numpy(d.efc.id)[world_id, efc_idx]
    result.efc_pos[:] = _formal_numpy(d.efc.pos)[world_id, efc_idx]
    result.efc_margin[:] = _formal_numpy(d.efc.margin)[world_id, efc_idx]
    result.efc_D[:] = _formal_numpy(d.efc.D)[world_id, efc_idx]
    result.efc_vel[:] = _formal_numpy(d.efc.vel)[world_id, efc_idx]
    result.efc_aref[:] = _formal_numpy(d.efc.aref)[world_id, efc_idx]
    result.efc_frictionloss[:] = _formal_numpy(d.efc.frictionloss)[world_id, efc_idx]
    result.efc_state[:] = _formal_numpy(d.efc.state)[world_id, efc_idx]
    result.efc_force[:] = _formal_numpy(d.efc.force)[world_id, efc_idx]
    result.efc_island[:] = _formal_numpy(d.efc.island)[world_id, efc_idx]

    result.cacc[:] = _formal_numpy(d.cacc)[world_id]
    result.cfrc_int[:] = _formal_numpy(d.cfrc_int)[world_id]
    result.cfrc_ext[:] = _formal_numpy(d.cfrc_ext)[world_id]
    result.ten_length[:] = _formal_numpy(d.ten_length)[world_id]
    if int(mjm.ntendon) > 0:
        result.ten_J[:] = _formal_numpy(d.ten_J)[world_id]
    result.ten_wrapadr[:] = _formal_numpy(d.ten_wrapadr)[world_id]
    result.ten_wrapnum[:] = _formal_numpy(d.ten_wrapnum)[world_id]
    result.wrap_obj[:] = _formal_numpy(d.wrap_obj)[world_id]
    result.wrap_xpos[:] = _formal_numpy(d.wrap_xpos)[world_id]
    result.sensordata[:] = _formal_numpy(d.sensordata)[world_id]
    result.tree_asleep[:] = _formal_numpy(d.tree_asleep)[world_id]
    result.tree_awake[:] = _formal_numpy(d.tree_awake)[world_id]
    result.body_awake[:] = _formal_numpy(d.body_awake)[world_id]

    nisland = int(_formal_numpy(d.nisland)[world_id])
    result.nisland = nisland
    if int(d.tree_island.shape[1]) > 0 and nisland > 0:
        result.tree_island[:] = _formal_numpy(d.tree_island)[world_id]
        result.dof_island[:] = _formal_numpy(d.dof_island)[world_id]
        result.island_idofadr[:nisland] = _formal_numpy(d.island_idofadr)[world_id, :nisland]
        result.island_dofadr[:nisland] = _formal_numpy(d.island_dofadr)[world_id, :nisland]
        result.island_nv[:nisland] = _formal_numpy(d.island_nv)[world_id, :nisland]
        result.island_nefc[:nisland] = _formal_numpy(d.island_nefc)[world_id, :nisland]
        result.island_ne[:nisland] = _formal_numpy(d.island_ne)[world_id, :nisland]
        result.island_nf[:nisland] = _formal_numpy(d.island_nf)[world_id, :nisland]
        result.island_iefcadr[:nisland] = _formal_numpy(d.island_efcadr)[world_id, :nisland]
        result.map_dof2idof[: int(mjm.nv)] = _formal_numpy(d.map_dof2idof)[world_id, : int(mjm.nv)]
        result.map_idof2dof[: int(mjm.nv)] = _formal_numpy(d.map_idof2dof)[world_id, : int(mjm.nv)]
        result.map_efc2iefc[:nefc] = _formal_numpy(d.map_efc2iefc)[world_id, :nefc]
        result.map_iefc2efc[:nefc] = _formal_numpy(d.map_iefc2efc)[world_id, :nefc]
        result.iefc_type[:nefc] = _formal_numpy(d.efc.itype)[world_id, :nefc]
        result.iefc_id[:nefc] = _formal_numpy(d.efc.iid)[world_id, :nefc]
        result.iefc_D[:nefc] = _formal_numpy(d.efc.iD)[world_id, :nefc]
        result.iefc_aref[:nefc] = _formal_numpy(d.efc.iaref)[world_id, :nefc]
        result.iefc_frictionloss[:nefc] = _formal_numpy(d.efc.ifrictionloss)[world_id, :nefc]
        result.iefc_state[:nefc] = _formal_numpy(d.efc.istate)[world_id, :nefc]
        result.iefc_force[:nefc] = _formal_numpy(d.efc.iforce)[world_id, :nefc]

        if hasattr(result, "iefc_J"):
            if sparse:
                island_j = np.zeros((nefc, int(mjm.nv)), dtype=np.float64)
                mujoco.mju_sparse2dense(
                    island_j,
                    _formal_numpy(d.efc.iJ)[world_id, 0],
                    _formal_numpy(d.efc.iJ_rownnz)[world_id, :nefc],
                    _formal_numpy(d.efc.iJ_rowadr)[world_id, :nefc],
                    _formal_numpy(d.efc.iJ_colind)[world_id, 0],
                )
            else:
                island_j = _formal_numpy(d.efc.iJ)[world_id, :nefc, : int(mjm.nv)]
            if bool(mujoco.mj_isSparse(mjm)):
                mujoco.mju_dense2sparse(
                    result.iefc_J,
                    island_j,
                    result.iefc_J_rownnz,
                    result.iefc_J_rowadr,
                    result.iefc_J_colind,
                )
            else:
                result.iefc_J[: nefc * int(mjm.nv)] = island_j.reshape(-1)


def _override_keys(overrides: dict[str, object] | Sequence[str]) -> tuple[str, ...]:
    if isinstance(overrides, dict):
        return tuple(overrides)

    keys: list[str] = []
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Invalid override format: {override}")
        key, _ = override.split("=", maxsplit=1)
        keys.append(key.strip())
    return tuple(keys)


def override_model(model: Model | object, overrides: dict[str, object] | Sequence[str]) -> None:
    """Override model parameters using the MuJoCo-Warp notation.

    Both host ``MjModel`` and formal ``Model`` instances are supported.  The
    conversion deliberately follows Warp's rules for enum names, bit flags,
    booleans and array literals; fields that belong exclusively to one model
    representation are ignored when applied to the other representation.
    """
    import mujoco  # type: ignore[import-not-found]

    enum_fields = {
        "opt.broadphase": BroadphaseType,
        "opt.broadphase_filter": type(Option().broadphase_filter),
        "opt.cone": ConeType,
        "opt.disableflags": DisableBit,
        "opt.enableflags": EnableBit,
        "opt.integrator": IntegratorType,
        "opt.solver": SolverType,
    }
    mj_enum_fields = {
        "opt.jacobian": {
            "DENSE": mujoco.mjtJacobian.mjJAC_DENSE,
            "SPARSE": mujoco.mjtJacobian.mjJAC_SPARSE,
            "AUTO": mujoco.mjtJacobian.mjJAC_AUTO,
        },
    }
    formal_only = {
        "opt.broadphase",
        "opt.broadphase_filter",
        "opt.graph_conditional",
        "opt.contact_sensor_maxmatch",
    }
    host_only = {"opt.jacobian", "vis.quality.offsamples"}
    is_formal = isinstance(model, Model)

    if isinstance(overrides, dict):
        override_items = list(overrides.items())
    else:
        override_items = []
        for override in overrides:
            if "=" not in override:
                raise ValueError(f"Invalid override format: {override}")
            key, value = override.split("=", maxsplit=1)
            override_items.append((key.strip(), value.strip()))

    for key, value in override_items:
        if key == "opt.ls_parallel":
            raise ValueError("ls_parallel was removed in MuJoCo Warp 3.9.1.")
        if key == "opt.ls_parallel_min_step":
            raise ValueError("ls_parallel_min_step was removed in MuJoCo Warp 3.9.1.")
        if (key in formal_only and not is_formal) or (key in host_only and is_formal):
            continue

        obj: object = model
        attrs = key.split(".")
        for index, attr in enumerate(attrs):
            if not hasattr(obj, attr):
                raise ValueError(f"Unrecognized model field: {key}")
            if index < len(attrs) - 1:
                obj = getattr(obj, attr)
                continue

            current = getattr(obj, attr)
            current_type = type(current)
            converted: object = value
            if key in mj_enum_fields and isinstance(value, str):
                name = value.strip().upper()
                if name not in mj_enum_fields[key]:
                    raise ValueError(f"Unrecognized enum value for {key}: {name}")
                converted = mj_enum_fields[key][name]
            elif key in enum_fields and isinstance(value, str):
                converted_int = 0
                for name in value.split("|"):
                    name = name.strip().upper()
                    enum_type = enum_fields[key]
                    if name not in enum_type.__members__:
                        raise ValueError(f"Unrecognized enum value for {enum_type.__name__}: {name}")
                    converted_int |= int(enum_type[name])
                converted = converted_int
            elif current_type is bool and isinstance(value, str):
                normalized = value.upper()
                if normalized not in ("TRUE", "FALSE"):
                    raise ValueError(f"Unrecognized value for field: {key}")
                converted = normalized == "TRUE"
            elif isinstance(current, ek.EkArray):
                values = (
                    np.asarray([float(part) for part in value.strip("[]").split()], dtype=np.float32)
                    if isinstance(value, str)
                    else np.asarray(value, dtype=np.float32)
                )
                shape = tuple(int(item) for item in current.shape)
                element_shape = tuple(int(item) for item in getattr(current.dtype, "_ek_shape", ()))
                storage_shape = shape + element_shape
                if values.ndim == 0 and storage_shape:
                    values = np.full(storage_shape, values.item(), dtype=np.float32)
                elif shape and values.size == int(np.prod(element_shape or shape[1:], dtype=np.int64)):
                    values = values.reshape((1,) + element_shape) if element_shape else values.reshape((1,) + shape[1:])
                elif shape and values.size == int(np.prod(storage_shape, dtype=np.int64)):
                    values = values.reshape(storage_shape)
                else:
                    raise ValueError(f"Override value for {key} has incompatible size {values.size}")
                converted = ek.array(values, dtype=current.dtype, device=current.device)
            elif isinstance(current, np.ndarray) and isinstance(value, str):
                converted = np.asarray([float(part) for part in value.strip("[]").split()], dtype=current.dtype)
            elif not isinstance(value, str):
                converted = value
            else:
                converted = current_type(value)

            if attr == "disableflags" and isinstance(obj, Option) and not ENABLE_ISLANDS:
                converted = int(converted) | int(DisableBit.ISLAND)
            setattr(obj, attr, converted)


def find_keys(model: object, keyname_prefix: str) -> list[int]:
    import mujoco  # type: ignore[import-not-found]

    keys: list[int] = []
    for keyid in range(int(getattr(model, "nkey", 0))):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_KEY, keyid)
        if name is not None and name.startswith(keyname_prefix):
            keys.append(keyid)
    return keys


def make_trajectory(model: object, keys: list[int]) -> np.ndarray:
    ctrls: list[np.ndarray] = []
    prev_ctrl_key = np.zeros(int(getattr(model, "nu", 0)), dtype=np.float64)
    prev_time = 0.0
    time = 0.0
    timestep = float(getattr(model.opt, "timestep"))

    for key in keys:
        ctrl_key = np.asarray(model.key_ctrl[key], dtype=np.float64)
        ctrl_time = float(model.key_time[key])
        if not ctrls and ctrl_time != 0.0:
            raise ValueError("first keyframe must have time 0.0")
        if ctrls and ctrl_time <= prev_time:
            raise ValueError("keyframes must be in time order")

        while time < ctrl_time:
            frac = (time - prev_time) / (ctrl_time - prev_time)
            ctrls.append(prev_ctrl_key * (1.0 - frac) + ctrl_key * frac)
            time += timestep

        ctrls.append(ctrl_key)
        time += timestep
        prev_ctrl_key = ctrl_key
        prev_time = time

    return np.array(ctrls)


def load_trajectory(npz_path: str, mjm: object, mjd: object) -> np.ndarray:
    data = np.load(npz_path)
    ctrl = data["ctrl"]
    times = data["times"]

    if ctrl.shape[1] != mjm.nu:
        raise ValueError(f"ctrl shape {ctrl.shape} does not match model nu={mjm.nu}")

    if "qpos" in data and data["qpos"].shape[1] == mjm.nq:
        mjd.qpos[:] = data["qpos"][0]
    if "qvel" in data and data["qvel"].shape[1] == mjm.nv:
        mjd.qvel[:] = data["qvel"][0]

    ctrl_dt = (times[1] - times[0]) if len(times) > 1 else mjm.opt.timestep
    decimation = max(1, round(float(ctrl_dt) / float(mjm.opt.timestep)))
    return np.repeat(ctrl, decimation, axis=0)


@ek.kernel
def _init_subtreemass(
    body_mass_in: ek.array2d[ek.float32],
    body_subtreemass_out: ek.array2d[ek.float32],
):
    worldid, bodyid = ek.tid()
    body_mass_id = worldid % body_mass_in.shape[0]
    body_subtreemass_id = worldid % body_subtreemass_out.shape[0]
    body_subtreemass_out[body_subtreemass_id, bodyid] = body_mass_in[body_mass_id, bodyid]


@ek.kernel
def _accumulate_subtreemass(
    body_parentid: ek.array[ek.int32],
    body_subtreemass_io: ek.array2d[ek.float32],
    body_tree_: ek.array[ek.int32],
):
    worldid, nodeid = ek.tid()
    body_subtreemass_id = worldid % body_subtreemass_io.shape[0]
    bodyid = body_tree_[nodeid]
    if bodyid == 0:
        return
    parentid = body_parentid[bodyid]
    ek.intrinsic.atomic_add(
        body_subtreemass_io[body_subtreemass_id],
        parentid,
        body_subtreemass_io[body_subtreemass_id, bodyid],
    )


@ek.kernel
def _copy_qpos0_to_qpos(
    qpos0: ek.array2d[ek.float32],
    qpos_out: ek.array2d[ek.float32],
):
    worldid, qposid = ek.tid()
    qpos_out[worldid, qposid] = qpos0[worldid % qpos0.shape[0], qposid]


@ek.kernel
def _set_unit_vector(
    dofid_target: int,
    unit_vec_out: ek.array2d[ek.float32],
):
    worldid = ek.tid()
    nv = unit_vec_out.shape[1]
    i = 0
    while i < nv:
        if i == dofid_target:
            unit_vec_out[worldid, i] = 1.0
        else:
            unit_vec_out[worldid, i] = 0.0
        i += 1


@ek.kernel
def _extract_dof_A_diag(
    dofid: int,
    result_vec_in: ek.array2d[ek.float32],
    dof_A_diag_out: ek.array2d[ek.float32],
):
    worldid = ek.tid()
    dof_A_diag_id = worldid % dof_A_diag_out.shape[0]
    dof_A_diag_out[dof_A_diag_id, dofid] = result_vec_in[worldid, dofid]


@ek.kernel
def _finalize_dof_invweight0(
    dof_jntid: ek.array[ek.int32],
    jnt_type: ek.array[ek.int32],
    jnt_dofadr: ek.array[ek.int32],
    dof_A_diag_in: ek.array2d[ek.float32],
    dof_invweight0_out: ek.array2d[ek.float32],
):
    worldid, dofid = ek.tid()
    dof_invweight0_id = worldid % dof_invweight0_out.shape[0]
    dof_A_diag_id = worldid % dof_A_diag_in.shape[0]
    jntid = dof_jntid[dofid]
    joint_type = jnt_type[jntid]
    dofadr = jnt_dofadr[jntid]
    if joint_type == JointType.FREE:
        if dofid < dofadr + 3:
            value = (
                dof_A_diag_in[dof_A_diag_id, dofadr]
                + dof_A_diag_in[dof_A_diag_id, dofadr + 1]
                + dof_A_diag_in[dof_A_diag_id, dofadr + 2]
            ) / 3.0
        else:
            value = (
                dof_A_diag_in[dof_A_diag_id, dofadr + 3]
                + dof_A_diag_in[dof_A_diag_id, dofadr + 4]
                + dof_A_diag_in[dof_A_diag_id, dofadr + 5]
            ) / 3.0
        dof_invweight0_out[dof_invweight0_id, dofid] = value
        return
    if joint_type == JointType.BALL:
        dof_invweight0_out[dof_invweight0_id, dofid] = (
            dof_A_diag_in[dof_A_diag_id, dofadr]
            + dof_A_diag_in[dof_A_diag_id, dofadr + 1]
            + dof_A_diag_in[dof_A_diag_id, dofadr + 2]
        ) / 3.0
        return
    dof_invweight0_out[dof_invweight0_id, dofid] = dof_A_diag_in[dof_A_diag_id, dofid]


@ek.kernel
def _compute_meaninertia(
    nv: int,
    M_rownnz_in: ek.array[ek.int32],
    M_rowadr_in: ek.array[ek.int32],
    M_in: ek.array2d[ek.float32],
    meaninertia_out: ek.array[ek.float32],
):
    worldid = ek.tid()
    if nv == 0:
        meaninertia_out[worldid % meaninertia_out.shape[0]] = 1.0
        return

    total = 0.0
    i = 0
    while i < nv:
        madr = M_rowadr_in[i] + M_rownnz_in[i] - 1
        total += M_in[worldid, madr]
        i += 1

    meaninertia_out[worldid % meaninertia_out.shape[0]] = total / ek.cast(ek.float32, nv)


@ek.kernel
def _compute_dof_M0(
    dof_bodyid: ek.array[ek.int32],
    dof_armature: ek.array2d[ek.float32],
    cdof_in: ek.array2d[ek.spatial_vector],
    crb_in: ek.array2d[vec10],
    dof_M0_out: ek.array2d[ek.float32],
):
    worldid, dofid = ek.tid()
    bodyid = dof_bodyid[dofid]
    armature = dof_armature[worldid % dof_armature.shape[0], dofid]
    inertia = crb_in[worldid, bodyid]
    value = cdof_in[worldid, dofid]
    buf = ek.spatial_vector(
        inertia[0] * value[0] + inertia[3] * value[1] + inertia[4] * value[2] - inertia[8] * value[4] + inertia[7] * value[5],
        inertia[3] * value[0] + inertia[1] * value[1] + inertia[5] * value[2] + inertia[8] * value[3] - inertia[6] * value[5],
        inertia[4] * value[0] + inertia[5] * value[1] + inertia[2] * value[2] - inertia[7] * value[3] + inertia[6] * value[4],
        inertia[8] * value[1] - inertia[7] * value[2] + inertia[9] * value[3],
        inertia[6] * value[2] - inertia[8] * value[0] + inertia[9] * value[4],
        inertia[7] * value[0] - inertia[6] * value[1] + inertia[9] * value[5],
    )
    dof_M0_out[worldid, dofid] = armature + ek.math.dot(value, buf)


@ek.kernel
def _resolve_dampratio(
    actuator_biastype: ek.array[ek.int32],
    actuator_gainprm: ek.array2d[vec10],
    moment_rownnz_in: ek.array2d[ek.int32],
    moment_rowadr_in: ek.array2d[ek.int32],
    moment_colind_in: ek.array2d[ek.int32],
    actuator_moment_in: ek.array2d[ek.float32],
    dof_M0_in: ek.array2d[ek.float32],
    nv: int,
    actuator_biasprm: ek.array2d[vec10],
):
    worldid, actid = ek.tid()
    if actuator_biastype[actid] != int(BiasType.AFFINE):
        return
    gainprm_id = worldid % actuator_gainprm.shape[0]
    biasprm_id = worldid % actuator_biasprm.shape[0]
    kp = actuator_gainprm[gainprm_id, actid][0]
    biasprm = actuator_biasprm[biasprm_id, actid]
    if ek.math.abs(kp + biasprm[1]) > MJ_MINVAL:
        return
    if biasprm[2] <= 0.0:
        return

    dampratio = biasprm[2]
    mass = ek.float32(0.0)
    rownnz = moment_rownnz_in[worldid, actid]
    rowadr = moment_rowadr_in[worldid, actid]
    for k in range(rownnz):
        sparseid = rowadr + k
        j = moment_colind_in[worldid, sparseid]
        moment = actuator_moment_in[worldid, sparseid]
        if ek.math.abs(moment) > MJ_MINVAL:
            mass += dof_M0_in[worldid, j] / (moment * moment)

    damping = dampratio * 2.0 * ek.math.sqrt(kp * mass)
    biasprm[2] = -damping
    actuator_biasprm[biasprm_id, actid] = biasprm


@ek.kernel
def _set_length_range(
    actuator_trntype: ek.array[ek.int32],
    actuator_trnid: ek.array[ek.vec2i],
    actuator_gear: ek.array2d[ek.spatial_vector],
    jnt_limited: ek.array[ek.int32],
    jnt_range: ek.array2d[ek.vec2],
    tendon_limited: ek.array[ek.int32],
    tendon_range: ek.array2d[ek.vec2],
    ntendon: int,
    actuator_lengthrange_out: ek.array2d[ek.vec2],
):
    worldid, actid = ek.tid()
    trntype = actuator_trntype[actid]
    id0 = actuator_trnid[actid][0]
    gear0 = actuator_gear[worldid % actuator_gear.shape[0], actid][0]

    lower = 0.0
    upper = 0.0
    if trntype == int(TrnType.JOINT) or trntype == int(TrnType.JOINTINPARENT):
        if jnt_limited[id0]:
            joint_range = jnt_range[worldid % jnt_range.shape[0], id0]
            if gear0 > 0.0:
                lower = joint_range[0] * gear0
                upper = joint_range[1] * gear0
            else:
                lower = joint_range[1] * gear0
                upper = joint_range[0] * gear0
    elif trntype == int(TrnType.TENDON):
        if ntendon > 0 and tendon_limited[id0]:
            tendon_range_value = tendon_range[worldid % tendon_range.shape[0], id0]
            if gear0 > 0.0:
                lower = tendon_range_value[0] * gear0
                upper = tendon_range_value[1] * gear0
            else:
                lower = tendon_range_value[1] * gear0
                upper = tendon_range_value[0] * gear0

    actuator_lengthrange_out[worldid % actuator_lengthrange_out.shape[0], actid] = ek.vec2(lower, upper)


@ek.kernel
def _compute_actuator_acc0(
    actid_target: int,
    nv: int,
    result_vec_in: ek.array2d[ek.float32],
    actuator_acc0_out: ek.array2d[ek.float32],
):
    worldid = ek.tid()
    actuator_acc0_id = worldid % actuator_acc0_out.shape[0]
    norm_sq = 0.0
    i = 0
    while i < nv:
        value = result_vec_in[worldid, i]
        norm_sq += value * value
        i += 1
    actuator_acc0_out[actuator_acc0_id, actid_target] = ek.math.sqrt(norm_sq)


@ek.kernel
def _copy_actuator_moment(
    actid_target: int,
    moment_rownnz_in: ek.array2d[ek.int32],
    moment_rowadr_in: ek.array2d[ek.int32],
    moment_colind_in: ek.array2d[ek.int32],
    actuator_moment_in: ek.array2d[ek.float32],
    act_moment_vec_out: ek.array2d[ek.float32],
):
    worldid = ek.tid()
    nv = act_moment_vec_out.shape[1]
    i = 0
    while i < nv:
        act_moment_vec_out[worldid, i] = 0.0
        i += 1

    rownnz = moment_rownnz_in[worldid, actid_target]
    rowadr = moment_rowadr_in[worldid, actid_target]
    j = 0
    while j < rownnz:
        sparseid = rowadr + j
        col = moment_colind_in[worldid, sparseid]
        act_moment_vec_out[worldid, col] = actuator_moment_in[worldid, sparseid]
        j += 1


@ek.kernel
def _compute_body_jac_row(
    nv: int,
    bodyid_target: int,
    row_idx: int,
    body_parentid: ek.array[ek.int32],
    body_rootid: ek.array[ek.int32],
    body_dofadr: ek.array[ek.int32],
    body_dofnum: ek.array[ek.int32],
    dof_parentid: ek.array[ek.int32],
    subtree_com_in: ek.array2d[ek.vec3],
    xipos_in: ek.array2d[ek.vec3],
    cdof_in: ek.array2d[ek.spatial_vector],
    body_jac_row_out: ek.array2d[ek.float32],
):
    worldid = ek.tid()
    i = 0
    while i < nv:
        body_jac_row_out[worldid, i] = 0.0
        i += 1

    bodyid = bodyid_target
    while bodyid > 0 and body_dofnum[bodyid] == 0:
        bodyid = body_parentid[bodyid]
    if bodyid == 0:
        return

    point = xipos_in[worldid, bodyid_target]
    offset = point - subtree_com_in[worldid, body_rootid[bodyid_target]]
    dofid = body_dofadr[bodyid] + body_dofnum[bodyid] - 1
    while dofid >= 0:
        cdof = cdof_in[worldid, dofid]
        cdof_ang = ek.math.spatial_top(cdof)
        cdof_lin = ek.math.spatial_bottom(cdof)
        if row_idx < 3:
            tmp = ek.math.cross(cdof_ang, offset)
            body_jac_row_out[worldid, dofid] = cdof_lin[row_idx] + tmp[row_idx]
        else:
            body_jac_row_out[worldid, dofid] = cdof_ang[row_idx - 3]
        dofid = dof_parentid[dofid]


@ek.kernel
def _compute_body_A_diag_entry(
    nv: int,
    bodyid_target: int,
    row_idx: int,
    body_jac_row_in: ek.array2d[ek.float32],
    result_vec_in: ek.array2d[ek.float32],
    body_A_diag_out: ek.array3d[ek.float32],
):
    worldid = ek.tid()
    body_A_diag_id = worldid % body_A_diag_out.shape[0]

    dot_prod = 0.0
    i = 0
    while i < nv:
        dot_prod += body_jac_row_in[worldid, i] * result_vec_in[worldid, i]
        i += 1
    body_A_diag_out[body_A_diag_id, bodyid_target, row_idx] = dot_prod


@ek.kernel
def _finalize_body_invweight0(
    body_weldid: ek.array[ek.int32],
    body_A_diag_in: ek.array3d[ek.float32],
    body_invweight0_out: ek.array2d[ek.vec2],
):
    worldid, bodyid = ek.tid()
    body_invweight0_id = worldid % body_invweight0_out.shape[0]
    body_A_diag_id = worldid % body_A_diag_in.shape[0]
    if bodyid == 0 or body_weldid[bodyid] == 0:
        body_invweight0_out[body_invweight0_id, bodyid] = ek.vec2(0.0, 0.0)
        return
    inv_trans = (
        body_A_diag_in[body_A_diag_id, bodyid, 0]
        + body_A_diag_in[body_A_diag_id, bodyid, 1]
        + body_A_diag_in[body_A_diag_id, bodyid, 2]
    ) / 3.0
    inv_rot = (
        body_A_diag_in[body_A_diag_id, bodyid, 3]
        + body_A_diag_in[body_A_diag_id, bodyid, 4]
        + body_A_diag_in[body_A_diag_id, bodyid, 5]
    ) / 3.0
    body_invweight0_out[body_invweight0_id, bodyid] = ek.vec2(inv_trans, inv_rot)


@ek.kernel
def _copy_tendon_jacobian(
    tenid_target: int,
    ten_J_rownnz: ek.array[ek.int32],
    ten_J_rowadr: ek.array[ek.int32],
    ten_J_colind: ek.array[ek.int32],
    ten_J_in: ek.array2d[ek.float32],
    ten_J_vec_out: ek.array2d[ek.float32],
):
    worldid = ek.tid()
    i = 0
    while i < ten_J_vec_out.shape[1]:
        ten_J_vec_out[worldid, i] = 0.0
        i += 1
    rownnz = ten_J_rownnz[tenid_target]
    rowadr = ten_J_rowadr[tenid_target]
    i = 0
    while i < rownnz:
        sparseid = rowadr + i
        ten_J_vec_out[worldid, ten_J_colind[sparseid]] = ten_J_in[worldid, sparseid]
        i += 1


@ek.kernel
def _compute_tendon_dot_product(
    ten_J_rownnz: ek.array[ek.int32],
    ten_J_rowadr: ek.array[ek.int32],
    ten_J_colind: ek.array[ek.int32],
    tenid_target: int,
    ten_J_in: ek.array2d[ek.float32],
    result_vec_in: ek.array2d[ek.float32],
    tendon_invweight0_out: ek.array2d[ek.float32],
):
    worldid = ek.tid()
    rownnz = ten_J_rownnz[tenid_target]
    rowadr = ten_J_rowadr[tenid_target]
    dot_product = 0.0
    i = 0
    while i < rownnz:
        sparseid = rowadr + i
        dot_product += ten_J_in[worldid, sparseid] * result_vec_in[worldid, ten_J_colind[sparseid]]
        i += 1
    tendon_invweight0_out[worldid, tenid_target] = dot_product


@ek.kernel
def _build_rays(
    offset: int,
    img_w: int,
    img_h: int,
    projection: int,
    fovy: float,
    sensorsize: ek.vec2,
    intrinsic: ek.vec4,
    znear: float,
    ray_out: ek.array[ek.vec3],
):
    xid, yid = ek.tid()
    outid = offset + xid + yid * img_w
    if projection == ProjectionType.ORTHOGRAPHIC:
        ray_out[outid] = ek.vec3(0.0, 0.0, -1.0)
        return

    aspect = ek.cast(ek.float32, img_w) / ek.cast(ek.float32, img_h)
    sensor_h = sensorsize[1]
    left = 0.0
    right = 0.0
    top = 0.0
    bottom = 0.0

    if sensor_h != 0.0:
        fx = intrinsic[0]
        fy = intrinsic[1]
        cx = intrinsic[2]
        cy = intrinsic[3]
        sensor_w = sensorsize[0]
        target_aspect = ek.cast(ek.float32, img_w) / ek.cast(ek.float32, img_h)
        sensor_aspect = sensor_w / sensor_h
        if target_aspect > sensor_aspect:
            sensor_h = sensor_w / target_aspect
        elif target_aspect < sensor_aspect:
            sensor_w = sensor_h * target_aspect

        inv_fx_znear = znear / fx
        inv_fy_znear = znear / fy
        left = -inv_fx_znear * (sensor_w * 0.5 - cx)
        right = inv_fx_znear * (sensor_w * 0.5 + cx)
        top = inv_fy_znear * (sensor_h * 0.5 - cy)
        bottom = -inv_fy_znear * (sensor_h * 0.5 + cy)
    else:
        fovy_rad = ek.math.radians(fovy)
        half_height = znear * ek.math.tan(0.5 * fovy_rad)
        half_width = half_height * aspect
        left = -half_width
        right = half_width
        top = half_height
        bottom = -half_height

    u = (ek.cast(ek.float32, xid) + 0.5) / ek.cast(ek.float32, img_w)
    v = (ek.cast(ek.float32, yid) + 0.5) / ek.cast(ek.float32, img_h)
    x = left + (right - left) * u
    y = top + (bottom - top) * v
    ray_out[outid] = ek.math.normalize(ek.vec3(x, y, -znear))


@ek.kernel
def reset_xfrc_applied(
    reset_in: ek.array[bool],
    xfrc_applied_out: ek.array2d[ek.spatial_vector],
):
    worldid, bodyid, elemid = ek.tid()
    if not reset_in[worldid]:
        return
    xfrc_applied_out[worldid, bodyid][elemid] = 0.0


@ek.kernel
def reset_M(
    reset_in: ek.array[bool],
    M_out: ek.array2d[ek.float32],
):
    worldid, elemid = ek.tid()
    if not reset_in[worldid]:
        return
    M_out[worldid, elemid] = 0.0


@ek.kernel
def reset_mocap(
    body_mocapid: ek.array[ek.int32],
    body_pos: ek.array2d[ek.vec3],
    body_quat: ek.array2d[ek.quat],
    reset_in: ek.array[bool],
    mocap_pos_out: ek.array2d[ek.vec3],
    mocap_quat_out: ek.array2d[ek.quat],
):
    worldid, bodyid = ek.tid()
    if not reset_in[worldid]:
        return
    mocapid = body_mocapid[bodyid]
    if mocapid < 0:
        return
    mocap_pos_out[worldid, mocapid] = body_pos[worldid % body_pos.shape[0], bodyid]
    mocap_quat_out[worldid, mocapid] = body_quat[worldid % body_quat.shape[0], bodyid]


@ek.kernel
def reset_contact(
    nacon_in: ek.array[ek.int32],
    reset_in: ek.array[bool],
    nefcaddress: int,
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
    contact_flex_out: ek.array[ek.vec2i],
    contact_elem_out: ek.array[ek.vec2i],
    contact_vert_out: ek.array[ek.vec2i],
    contact_efc_address_out: ek.array2d[ek.int32],
    contact_worldid_out: ek.array[ek.int32],
    contact_type_out: ek.array[ek.int32],
    contact_geomcollisionid_out: ek.array[ek.int32],
):
    conid = ek.tid()
    if conid >= nacon_in[0]:
        return
    worldid = contact_worldid_out[conid]
    if worldid >= 0 and not reset_in[worldid]:
        return

    contact_dist_out[conid] = 0.0
    contact_pos_out[conid] = ek.vec3(0.0, 0.0, 0.0)
    contact_frame_out[conid] = ek.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    contact_includemargin_out[conid] = 0.0
    contact_friction_out[conid] = vec5(0.0, 0.0, 0.0, 0.0, 0.0)
    contact_solref_out[conid] = ek.vec2(0.0, 0.0)
    contact_solreffriction_out[conid] = ek.vec2(0.0, 0.0)
    contact_solimp_out[conid] = vec5(0.0, 0.0, 0.0, 0.0, 0.0)
    contact_dim_out[conid] = 0
    contact_geom_out[conid] = ek.vec2i(0, 0)
    if contact_flex_out.shape[0] > 0:
        contact_flex_out[conid] = ek.vec2i(0, 0)
    if contact_elem_out.shape[0] > 0:
        contact_elem_out[conid] = ek.vec2i(0, 0)
    if contact_vert_out.shape[0] > 0:
        contact_vert_out[conid] = ek.vec2i(0, 0)
    i = 0
    while i < nefcaddress:
        contact_efc_address_out[conid, i] = -1
        i += 1
    contact_worldid_out[conid] = 0
    contact_type_out[conid] = 0
    contact_geomcollisionid_out[conid] = 0


@ek.kernel
def reset_sleep(
    nv: int,
    nbody: int,
    ntree: int,
    body_mocapid: ek.array[ek.int32],
    body_treeid: ek.array[ek.int32],
    mj_minawake: int,
    reset_in: ek.array[bool],
    tree_asleep_out: ek.array2d[ek.int32],
    tree_awake_out: ek.array2d[ek.int32],
    body_awake_out: ek.array2d[ek.int32],
    body_awake_ind_out: ek.array2d[ek.int32],
    dof_awake_ind_out: ek.array2d[ek.int32],
):
    worldid, elemid = ek.tid()
    elem_count = ntree
    if nbody > elem_count:
        elem_count = nbody
    if nv > elem_count:
        elem_count = nv
    if not reset_in[worldid]:
        return

    if elemid < ntree:
        tree_asleep_out[worldid, elemid] = -(1 + int(mj_minawake))
        tree_awake_out[worldid, elemid] = 1
    if elemid < nbody:
        body_state = int(SleepState.AWAKE)
        if body_treeid[elemid] < 0 and body_mocapid[elemid] < 0:
            body_state = int(SleepState.STATIC)
        body_awake_out[worldid, elemid] = body_state
        body_awake_ind_out[worldid, elemid] = elemid
    if elemid < nv:
        dof_awake_ind_out[worldid, elemid] = elemid


@ek.kernel
def _clear_contact_count(count: ek.array[ek.int32]):
    count[0] = 0


@ek.kernel
def _compact_reset_contacts(
    flags: ek.array[bool],
    count: ek.array[ek.int32],
    nefc: ek.array[ek.int32],
    efc_id: ek.array2d[ek.int32],
    dist: ek.array[ek.float32],
    pos: ek.array[ek.vec3],
    frame: ek.array[ek.mat33],
    includemargin: ek.array[ek.float32],
    friction: ek.array[vec5],
    solref: ek.array[ek.vec2],
    solreffriction: ek.array[ek.vec2],
    solimp: ek.array[vec5],
    dim: ek.array[ek.int32],
    geom: ek.array[ek.vec2i],
    flex: ek.array[ek.vec2i],
    elem: ek.array[ek.vec2i],
    vert: ek.array[ek.vec2i],
    efc_address: ek.array2d[ek.int32],
    worldid: ek.array[ek.int32],
    type: ek.array[ek.int32],
    geomcollisionid: ek.array[ek.int32],
):
    # Stable in-place compaction (one GPU lane). Reset is not the stepping hot path.
    # Update the reverse contact IDs in surviving constraint rows at the same time.
    dest = ek.cast(ek.int32, 0)
    limit = count[0]
    if limit > worldid.shape[0]:
        limit = worldid.shape[0]
    for src in range(limit):
        row = worldid[src]
        if row >= 0 and not flags[row]:
            if src != dest:
                dist[dest] = dist[src]
                pos[dest] = pos[src]
                frame[dest] = frame[src]
                includemargin[dest] = includemargin[src]
                friction[dest] = friction[src]
                solref[dest] = solref[src]
                solreffriction[dest] = solreffriction[src]
                solimp[dest] = solimp[src]
                dim[dest] = dim[src]
                geom[dest] = geom[src]
                if flex.shape[0] > 0:
                    flex[dest] = flex[src]
                if elem.shape[0] > 0:
                    elem[dest] = elem[src]
                if vert.shape[0] > 0:
                    vert[dest] = vert[src]
                worldid[dest] = worldid[src]
                type[dest] = type[src]
                geomcollisionid[dest] = geomcollisionid[src]
                for j in range(efc_address.shape[1]):
                    adr = efc_address[src, j]
                    efc_address[dest, j] = adr
                    if adr >= 0 and adr < nefc[row] and efc_id[row, adr] == src:
                        efc_id[row, adr] = dest
            dest += 1
    count[0] = dest


@ek.kernel
def reset_nworld(
    nq: int,
    nv: int,
    nu: int,
    na: int,
    nbody: int,
    ntree: int,
    neq: int,
    nuserdata: int,
    nsensordata: int,
    qpos0: ek.array2d[ek.float32],
    eq_active0: ek.array[bool],
    nworld_in: int,
    reset_in: ek.array[bool],
    solver_niter_out: ek.array[ek.int32],
    ne_out: ek.array[ek.int32],
    nf_out: ek.array[ek.int32],
    nl_out: ek.array[ek.int32],
    nefc_out: ek.array[ek.int32],
    ntree_awake_out: ek.array[ek.int32],
    nbody_awake_out: ek.array[ek.int32],
    nv_awake_out: ek.array[ek.int32],
    time_out: ek.array[ek.float32],
    energy_out: ek.array[ek.vec2],
    qpos_out: ek.array2d[ek.float32],
    qvel_out: ek.array2d[ek.float32],
    act_out: ek.array2d[ek.float32],
    qacc_warmstart_out: ek.array2d[ek.float32],
    ctrl_out: ek.array2d[ek.float32],
    qfrc_applied_out: ek.array2d[ek.float32],
    eq_active_out: ek.array2d[bool],
    qacc_out: ek.array2d[ek.float32],
    act_dot_out: ek.array2d[ek.float32],
    userdata_out: ek.array2d[ek.float32],
    sensordata_out: ek.array2d[ek.float32],
):
    worldid = ek.tid()
    if not reset_in[worldid]:
        return

    solver_niter_out[worldid] = 0
    ne_out[worldid] = 0
    nf_out[worldid] = 0
    nl_out[worldid] = 0
    nefc_out[worldid] = 0
    time_out[worldid] = 0.0
    energy_out[worldid] = ek.vec2(0.0, 0.0)
    ntree_awake_out[worldid] = ntree
    nbody_awake_out[worldid] = nbody
    nv_awake_out[worldid] = nv

    qpos0_id = worldid % qpos0.shape[0]
    i = 0
    while i < nq:
        qpos_out[worldid, i] = qpos0[qpos0_id, i]
        if i < nv:
            qvel_out[worldid, i] = 0.0
            qacc_warmstart_out[worldid, i] = 0.0
            qfrc_applied_out[worldid, i] = 0.0
            qacc_out[worldid, i] = 0.0
        i += 1

    i = 0
    while i < nu:
        ctrl_out[worldid, i] = 0.0
        if i < na:
            act_out[worldid, i] = 0.0
            act_dot_out[worldid, i] = 0.0
        i += 1

    i = 0
    while i < neq:
        eq_active_out[worldid, i] = eq_active0[i]
        i += 1

    i = 0
    while i < nsensordata:
        sensordata_out[worldid, i] = 0.0
        i += 1
    i = 0
    while i < nuserdata:
        userdata_out[worldid, i] = 0.0
        i += 1


def reset_data(m: Model, d: Data, reset: ek.EkArray | None = None) -> None:
    """Clear data and restore defaults, optionally for a subset of worlds.

    When ``reset`` is provided, active contacts belonging to non-reset worlds
    are compacted in place and ``d.efc.id`` references are updated accordingly.
    """
    device = d.qpos.device
    full_reset = reset is None
    if full_reset:
        reset = ek.full((d.nworld,), True, dtype=bool, device=device)
    if reset.dtype is not ek.normalize_dtype(bool):
        raise TypeError("reset mask must have bool dtype")
    if reset.device != device:
        raise ValueError(f"reset mask is on {reset.device}, expected {device}")
    if reset.shape != (d.nworld,):
        raise ValueError(f"reset mask shape is {reset.shape}, expected {(d.nworld,)}")

    xfrc_dim = (int(d.nworld), int(m.nbody), 6)
    if all(value > 0 for value in xfrc_dim):
        ek.launch(
            reset_xfrc_applied,
            args=[reset, d.xfrc_applied],
            device=device,
            dim=xfrc_dim,
        )

    mass_dim = (int(d.nworld), int(d.M.shape[1]))
    if all(value > 0 for value in mass_dim):
        ek.launch(
            reset_M,
            args=[reset, d.M],
            device=device,
            dim=mass_dim,
        )

    mocap_dim = (int(d.nworld), int(m.nbody))
    if all(value > 0 for value in mocap_dim):
        ek.launch(
            reset_mocap,
            args=[
                m.body_mocapid,
                m.body_pos,
                m.body_quat,
                reset,
                d.mocap_pos,
                d.mocap_quat,
            ],
            device=device,
            dim=mocap_dim,
        )

    # A partial reset compacts by original world ID. Clearing first would turn
    # removed rows into fake world-zero contacts before the compactor sees them.
    if full_reset and int(d.naconmax) > 0:
        ek.launch(
            reset_contact,
            args=[
                d.nacon,
                reset,
                int(d.contact.efc_address.shape[1]),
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
                d.contact.flex,
                d.contact.elem,
                d.contact.vert,
                d.contact.efc_address,
                d.contact.worldid,
                d.contact.type,
                d.contact.geomcollisionid,
            ],
            device=device,
            dim=int(d.naconmax),
        )

    sleep_dim = (int(d.nworld), max(int(m.ntree), int(m.nbody), int(m.nv)))
    if all(value > 0 for value in sleep_dim):
        ek.launch(
            reset_sleep,
            args=[
                int(m.nv),
                int(m.nbody),
                int(m.ntree),
                m.body_mocapid,
                m.body_treeid,
                int(MJ_MINAWAKE),
                reset,
                d.tree_asleep,
                d.tree_awake,
                d.body_awake,
                d.body_awake_ind,
                d.dof_awake_ind,
            ],
            device=device,
            dim=sleep_dim,
        )

    if full_reset:
        ek.launch(_clear_contact_count, dim=1, args=[d.nacon], device=device)
    elif int(d.naconmax) > 0:
        c = d.contact
        ek.launch(
            _compact_reset_contacts,
            dim=1,
            args=[
                reset,
                d.nacon,
                d.nefc,
                d.efc.id,
                c.dist,
                c.pos,
                c.frame,
                c.includemargin,
                c.friction,
                c.solref,
                c.solreffriction,
                c.solimp,
                c.dim,
                c.geom,
                c.flex,
                c.elem,
                c.vert,
                c.efc_address,
                c.worldid,
                c.type,
                c.geomcollisionid,
            ],
            device=device,
        )

    ek.launch(
        reset_nworld,
        args=[
            m.nq,
            m.nv,
            m.nu,
            m.na,
            m.nbody,
            m.ntree,
            m.neq,
            m.nuserdata,
            m.nsensordata,
            m.qpos0,
            m.eq_active0,
            d.nworld,
            reset,
            d.solver_niter,
            d.ne,
            d.nf,
            d.nl,
            d.nefc,
            d.ntree_awake,
            d.nbody_awake,
            d.nv_awake,
            d.time,
            d.energy,
            d.qpos,
            d.qvel,
            d.act,
            d.qacc_warmstart,
            d.ctrl,
            d.qfrc_applied,
            d.eq_active,
            d.qacc,
            d.act_dot,
            d.userdata,
            d.sensordata,
        ],
        device=device,
        dim=d.nworld,
    )


@ek.kernel
def _copy_tendon_length0(
    ten_length_in: ek.array2d[ek.float32],
    tendon_length0_out: ek.array2d[ek.float32],
):
    worldid, tenid = ek.tid()
    tendon_length0_id = worldid % tendon_length0_out.shape[0]
    tendon_length0_out[tendon_length0_id, tenid] = ten_length_in[worldid, tenid]


@ek.kernel
def _compute_cam_pos0(
    cam_bodyid: ek.array[ek.int32],
    cam_targetbodyid: ek.array[ek.int32],
    cam_xpos_in: ek.array2d[ek.vec3],
    cam_xmat_in: ek.array2d[ek.mat33],
    xpos_in: ek.array2d[ek.vec3],
    subtree_com_in: ek.array2d[ek.vec3],
    cam_pos0_out: ek.array2d[ek.vec3],
    cam_poscom0_out: ek.array2d[ek.vec3],
    cam_mat0_out: ek.array2d[ek.mat33],
):
    worldid, camid = ek.tid()
    cam_pos0_id = worldid % cam_pos0_out.shape[0]
    bodyid = cam_bodyid[camid]
    targetid = cam_targetbodyid[camid]
    cam_xpos = cam_xpos_in[worldid, camid]

    cam_pos0_out[cam_pos0_id, camid] = cam_xpos - xpos_in[worldid, bodyid]
    if targetid >= 0:
        cam_poscom0_out[cam_pos0_id, camid] = cam_xpos - subtree_com_in[worldid, targetid]
    else:
        cam_poscom0_out[cam_pos0_id, camid] = cam_xpos - subtree_com_in[worldid, bodyid]
    cam_mat0_out[cam_pos0_id, camid] = cam_xmat_in[worldid, camid]


@ek.kernel
def _compute_light_pos0(
    light_bodyid: ek.array[ek.int32],
    light_targetbodyid: ek.array[ek.int32],
    light_xpos_in: ek.array2d[ek.vec3],
    light_xdir_in: ek.array2d[ek.vec3],
    xpos_in: ek.array2d[ek.vec3],
    subtree_com_in: ek.array2d[ek.vec3],
    light_pos0_out: ek.array2d[ek.vec3],
    light_poscom0_out: ek.array2d[ek.vec3],
    light_dir0_out: ek.array2d[ek.vec3],
):
    worldid, lightid = ek.tid()
    light_pos0_id = worldid % light_pos0_out.shape[0]
    bodyid = light_bodyid[lightid]
    targetid = light_targetbodyid[lightid]
    light_xpos = light_xpos_in[worldid, lightid]

    light_pos0_out[light_pos0_id, lightid] = light_xpos - xpos_in[worldid, bodyid]
    if targetid >= 0:
        light_poscom0_out[light_pos0_id, lightid] = light_xpos - subtree_com_in[worldid, targetid]
    else:
        light_poscom0_out[light_pos0_id, lightid] = light_xpos - subtree_com_in[worldid, bodyid]
    light_dir0_out[light_pos0_id, lightid] = light_xdir_in[worldid, lightid]


def set_const_fixed(m: Model, d: Data) -> None:
    """Compute fixed quantities independent of ``qpos0``."""

    nbody = int(m.nbody)
    if nbody == 0:
        return
    device = d.qpos.device
    model_worlds = int(d.nworld)
    ek.launch(
        _init_subtreemass,
        args=[m.body_mass, m.body_subtreemass],
        device=device,
        dim=(model_worlds, nbody),
    )
    for body_tree in reversed(m.body_tree):
        tree_size = int(body_tree.size)
        if tree_size == 0:
            continue
        ek.launch(
            _accumulate_subtreemass,
            args=[m.body_parentid, m.body_subtreemass, body_tree],
            device=device,
            dim=(model_worlds, tree_size),
        )
    body_gravcomp = np.asarray(m.body_gravcomp.to_numpy(), dtype=np.float32)
    if body_gravcomp.ndim == 1:
        body_gravcomp = body_gravcomp.reshape((1, -1))
    m.ngravcomp = int(np.count_nonzero(np.any(body_gravcomp > 0.0, axis=0)))


def set_const_0(m: Model, d: Data) -> None:
    """Compute model quantities that depend on ``qpos0``."""

    device = d.qpos.device
    nworld = int(d.nworld)
    nq = int(m.nq)
    nv = int(m.nv)
    nbody = int(m.nbody)
    ntendon = int(m.ntendon)
    qpos_saved = ek.clone(d.qpos)
    try:
        if nq > 0:
            ek.launch(
                _copy_qpos0_to_qpos,
                args=[m.qpos0, d.qpos],
                device=device,
                dim=(nworld, nq),
            )

        smooth.kinematics(m, d)
        smooth.com_pos(m, d)
        smooth.camlight(m, d)
        smooth.flex(m, d)
        smooth.tendon(m, d)
        smooth.crb(m, d)
        smooth.tendon_armature(m, d)
        smooth.factor_m(m, d)
        smooth.transmission(m, d)

        ek.launch(
            _compute_meaninertia,
            args=[nv, m.M_rownnz, m.M_rowadr, d.M, m.stat.meaninertia],
            device=device,
            dim=nworld,
        )

        if ntendon > 0:
            ek.launch(
                _copy_tendon_length0,
                args=[d.ten_length, m.tendon_length0],
                device=device,
                dim=(nworld, ntendon),
            )

        if nv > 0:
            unit_vec = ek.empty((nworld, nv), dtype=ek.float32, device=device)
            result_vec = ek.empty((nworld, nv), dtype=ek.float32, device=device)
            dof_A_diag = ek.empty((nworld, nv), dtype=ek.float32, device=device)
            for dofid in range(nv):
                ek.launch(_set_unit_vector, args=[dofid, unit_vec], device=device, dim=nworld)
                smooth.solve_m(m, d, result_vec, unit_vec)
                ek.launch(
                    _extract_dof_A_diag,
                    args=[dofid, result_vec, dof_A_diag],
                    device=device,
                    dim=nworld,
                )
            ek.launch(
                _finalize_dof_invweight0,
                args=[m.dof_jntid, m.jnt_type, m.jnt_dofadr, dof_A_diag, m.dof_invweight0],
                device=device,
                dim=(nworld, nv),
            )

            body_jac_row = ek.empty((nworld, nv), dtype=ek.float32, device=device)
            body_result_vec = ek.empty((nworld, nv), dtype=ek.float32, device=device)
            body_A_diag = ek.zeros((nworld, nbody, 6), dtype=ek.float32, device=device)
            for bodyid in range(1, nbody):
                for row_idx in range(6):
                    ek.launch(
                        _compute_body_jac_row,
                        args=[
                            nv,
                            bodyid,
                            row_idx,
                            m.body_parentid,
                            m.body_rootid,
                            m.body_dofadr,
                            m.body_dofnum,
                            m.dof_parentid,
                            d.subtree_com,
                            d.xipos,
                            d.cdof,
                            body_jac_row,
                        ],
                        device=device,
                        dim=nworld,
                    )
                    smooth.solve_m(m, d, body_result_vec, body_jac_row)
                    ek.launch(
                        _compute_body_A_diag_entry,
                        args=[nv, bodyid, row_idx, body_jac_row, body_result_vec, body_A_diag],
                        device=device,
                        dim=nworld,
                    )
            ek.launch(
                _finalize_body_invweight0,
                args=[m.body_weldid, body_A_diag, m.body_invweight0],
                device=device,
                dim=(nworld, nbody),
            )

            ten_J_vec = ek.empty((nworld, nv), dtype=ek.float32, device=device)
            ten_result_vec = ek.empty((nworld, nv), dtype=ek.float32, device=device)
            for tenid in range(ntendon):
                ek.launch(
                    _copy_tendon_jacobian,
                    args=[tenid, m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind, d.ten_J, ten_J_vec],
                    device=device,
                    dim=nworld,
                )
                smooth.solve_m(m, d, ten_result_vec, ten_J_vec)
                ek.launch(
                    _compute_tendon_dot_product,
                    args=[
                        m.ten_J_rownnz,
                        m.ten_J_rowadr,
                        m.ten_J_colind,
                        tenid,
                        d.ten_J,
                        ten_result_vec,
                        m.tendon_invweight0,
                    ],
                    device=device,
                    dim=int(m.tendon_invweight0.shape[0]),
                )
        else:
            ek.memset_zero(m.body_invweight0)
            ek.memset_zero(m.tendon_invweight0)

        ek.launch(
            _compute_cam_pos0,
            args=[m.cam_bodyid, m.cam_targetbodyid, d.cam_xpos, d.cam_xmat, d.xpos, d.subtree_com, m.cam_pos0, m.cam_poscom0, m.cam_mat0],
            device=device,
            dim=(nworld, int(m.ncam)),
        )
        ek.launch(
            _compute_light_pos0,
            args=[m.light_bodyid, m.light_targetbodyid, d.light_xpos, d.light_xdir, d.xpos, d.subtree_com, m.light_pos0, m.light_poscom0, m.light_dir0],
            device=device,
            dim=(nworld, int(m.nlight)),
        )

        if int(m.nu) > 0 and int(m.nv) > 0:
            acc0_vec = ek.empty((nworld, nv), dtype=ek.float32, device=device)
            acc0_result = ek.empty((nworld, nv), dtype=ek.float32, device=device)
            for actid in range(int(m.nu)):
                ek.launch(
                    _copy_actuator_moment,
                    args=[
                        actid,
                        d.moment_rownnz,
                        d.moment_rowadr,
                        d.moment_colind,
                        d.actuator_moment,
                        acc0_vec,
                    ],
                    device=device,
                    dim=nworld,
                )
                smooth.solve_m(m, d, acc0_result, acc0_vec)
                ek.launch(
                    _compute_actuator_acc0,
                    args=[actid, nv, acc0_result, m.actuator_acc0],
                    device=device,
                    dim=nworld,
                )

        if int(m.nu) > 0 and int(m.nv) > 0:
            dof_M0 = ek.zeros((nworld, int(m.nv)), dtype=ek.float32, device=device)
            ek.launch(
                _compute_dof_M0,
                args=[m.dof_bodyid, m.dof_armature, d.cdof, d.crb, dof_M0],
                device=device,
                dim=(nworld, int(m.nv)),
            )
            ek.launch(
                _resolve_dampratio,
                args=[
                    m.actuator_biastype,
                    m.actuator_gainprm,
                    d.moment_rownnz,
                    d.moment_rowadr,
                    d.moment_colind,
                    d.actuator_moment,
                    dof_M0,
                    int(m.nv),
                    m.actuator_biasprm,
                ],
                device=device,
                dim=(nworld, int(m.nu)),
            )
    finally:
        ek.copy(d.qpos, qpos_saved)


def set_const(m: Model, d: Data) -> None:
    """Recompute fixed and ``qpos0``-dependent constant model fields."""

    set_const_fixed(m, d)
    set_const_0(m, d)


def set_length_range(m: Model, d: Data, index: int = -1) -> None:
    """Compute feasible actuator length ranges from joint/tendon limits."""

    if int(m.nu) == 0:
        return
    ek.launch(
        _set_length_range,
        args=[
            m.actuator_trntype,
            m.actuator_trnid,
            m.actuator_gear,
            m.jnt_limited,
            m.jnt_range,
            m.tendon_limited,
            m.tendon_range,
            int(m.ntendon),
            m.actuator_lengthrange,
        ],
        device=d.qpos.device,
        dim=(int(d.nworld), int(m.nu)),
    )
