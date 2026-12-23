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

from typing import Optional
from typing import Tuple

import ektro as ek

from mujoco_ektro._src.math import motion_cross
from mujoco_ektro._src.types import ConeType
from mujoco_ektro._src.types import Data
from mujoco_ektro._src.types import DynType
from mujoco_ektro._src.types import JointType
from mujoco_ektro._src.types import MJ_MINVAL
from mujoco_ektro._src.types import Model
from mujoco_ektro._src.types import State
from mujoco_ektro._src.types import vec5
from mujoco_ektro._src.types import vec10
from mujoco_ektro._src.warp_util import cache_kernel
from mujoco_ektro._src.warp_util import event_scope

_EMPTY_SKIP_CACHE: dict[str, ek.EkArray] = {}


@ek.func
def next_act(
    opt_timestep: float,
    actuator_dyntype: int,
    actuator_dynprm: vec10,
    actuator_actrange: ek.vec2,
    act_in: float,
    act_dot_in: float,
    act_dot_scale: float,
    clamp: bool,
) -> float:
    """Advance one actuator activation sample."""

    if actuator_dyntype == int(DynType.FILTEREXACT):
        tau = ek.math.max(MJ_MINVAL, actuator_dynprm[0])
        act = act_in + act_dot_scale * act_dot_in * tau * (1.0 - ek.math.exp(-opt_timestep / tau))
    elif actuator_dyntype == int(DynType.USER):
        return act_in
    else:
        act = act_in + act_dot_scale * act_dot_in * opt_timestep
    if clamp:
        act = ek.math.clamp(act, actuator_actrange[0], actuator_actrange[1])
    return act


@cache_kernel
def mul_m_kernel(check_skip: bool):
    _check_skip = bool(check_skip)

    @ek.kernel
    def _mul_m(
        M_mulm_rowadr: ek.array[ek.int32],
        M_mulm_col: ek.array[ek.int32],
        M_mulm_madr: ek.array[ek.int32],
        M_in: ek.array2d[ek.float32],
        vec: ek.array2d[ek.float32],
        skip: ek.array[bool],
        res: ek.array2d[ek.float32],
    ):
        worldid, dofid = ek.tid()

        if ek.static(_check_skip):
            if skip[worldid]:
                return

        acc = float(0.0)
        start = M_mulm_rowadr[dofid]
        end = M_mulm_rowadr[dofid + 1]
        for k in range(start, end):
            col = M_mulm_col[k]
            madr = M_mulm_madr[k]
            acc += M_in[worldid, madr] * vec[worldid, col]

        res[worldid, dofid] = acc

    return _mul_m


@ek.kernel
def _mul_m_island(
    M_mulm_rowadr: ek.array[ek.int32],
    M_mulm_col: ek.array[ek.int32],
    M_mulm_madr: ek.array[ek.int32],
    nidof_in: ek.array[ek.int32],
    M_in: ek.array2d[ek.float32],
    map_dof2idof_in: ek.array2d[ek.int32],
    map_idof2dof_in: ek.array2d[ek.int32],
    idof_islandid_in: ek.array2d[ek.int32],
    vec: ek.array2d[ek.float32],
    island_done_in: ek.array2d[bool],
    check_skip: int,
    res: ek.array2d[ek.float32],
):
    wid, idofid = ek.tid()
    nidof = nidof_in[wid]
    if idofid >= nidof:
        return

    islandid = idof_islandid_in[wid, idofid]
    if islandid < 0:
        return
    if check_skip != 0:
        if island_done_in[wid, islandid]:
            return

    dofid = map_idof2dof_in[wid, idofid]
    acc = 0.0
    k = M_mulm_rowadr[dofid]
    end = M_mulm_rowadr[dofid + 1]
    while k < end:
        col = M_mulm_col[k]
        madr = M_mulm_madr[k]
        col_idof = map_dof2idof_in[wid, col]
        if col_idof < nidof:
            acc = acc + M_in[wid, madr] * vec[wid, col_idof]
        k += 1
    res[wid, idofid] = acc


@event_scope
def mul_m_island(
    m: Model,
    d: Data,
    res: ek.array2d[float],
    vec: ek.array2d[float],
    nidof: ek.array[int],
    map_idof2dof: ek.array2d[int],
    map_dof2idof: ek.array2d[int],
    idof_islandid: ek.array2d[int],
    island_done: Optional[ek.EkArray] = None,
    M: Optional[ek.EkArray] = None,
):
    """Multiply island-local vectors by inertia matrix for all islands in parallel."""
    check_skip = int(island_done is not None)
    island_done = island_done or ek.empty((0, 0), dtype=bool, device=res.device)

    if M is None:
        M = d.M

    ek.launch(
        _mul_m_island,
        args=[
            m.M_mulm_rowadr,
            m.M_mulm_col,
            m.M_mulm_madr,
            nidof,
            M,
            map_dof2idof,
            map_idof2dof,
            idof_islandid,
            vec,
            island_done,
            check_skip,
            res,
        ],
        device=res.device,
        dim=(d.nworld, m.nv),
    )


def _support_device(data: Data) -> str:
    for value in (data.qpos, data.history):
        if isinstance(value, ek.EkArray):
            return value.device
    raise ValueError("formal support requires Data arrays allocated on a device")


def _require_support_array(
    value: object,
    name: str,
    device: str,
    *,
    rank: int | None = None,
    dtype: object | None = None,
) -> ek.EkArray:
    if not isinstance(value, ek.EkArray):
        raise TypeError(f"{name} must be an Ektro array")
    if value.device != device:
        raise ValueError(f"{name} is on {value.device}, expected {device}")
    if rank is not None and value.ndim != rank:
        raise ValueError(f"{name} must have rank {rank}, got {value.ndim}")
    if dtype is not None and value.dtype is not dtype:
        raise TypeError(f"{name} must have dtype {dtype}, got {value.dtype}")
    return value


def _require_active(active: object | None, nworld: int, device: str) -> tuple[int, ek.EkArray]:
    if active is None:
        return 0, ek.ones((nworld,), dtype=bool, device=device)
    active_array = _require_support_array(active, "active", device, rank=1)
    if getattr(active_array.dtype, "name", None) != "bool":
        raise TypeError(f"active must have dtype ek.bool, got {active_array.dtype}")
    if active_array.shape != (nworld,):
        raise ValueError(f"active must have shape ({nworld},), got {active_array.shape}")
    return 1, active_array


def _check_state_signature(sig: int) -> None:
    if int(sig) >= (1 << int(State.NSTATE)):
        raise ValueError(f"invalid state signature {sig} >= 2^mjNSTATE")


def _require_state_array(value: object, name: str, nworld: int, device: str) -> ek.EkArray:
    state = _require_support_array(value, name, device, rank=2, dtype=ek.float32)
    if state.shape[0] != nworld:
        raise ValueError(f"{name} must have {nworld} worlds, got {state.shape[0]}")
    return state


def get_state(
    m: Model,
    d: Data,
    state: ek.EkArray,
    sig: int,
    active: ek.EkArray | None = None,
) -> None:
    """Copy concatenated state components specified by ``sig`` from ``Data`` into ``state``."""
    _check_state_signature(sig)
    device = _support_device(d)
    state_array = _require_state_array(state, "state", int(d.nworld), device)
    has_active, active_array = _require_active(active, int(d.nworld), device)
    ek.launch(
        _get_state,
        args=[
            int(m.nq),
            int(m.nv),
            int(m.nu),
            int(m.na),
            int(m.nbody),
            int(m.neq),
            int(m.nmocap),
            int(m.nuserdata),
            int(m.nhistory),
            d.time,
            d.qpos,
            d.qvel,
            d.act,
            d.history,
            d.qacc_warmstart,
            d.ctrl,
            d.qfrc_applied,
            d.xfrc_applied,
            d.eq_active,
            d.mocap_pos,
            d.mocap_quat,
            d.userdata,
            int(sig),
            has_active,
            active_array,
            state_array,
        ],
        device=device,
        dim=int(d.nworld),
    )


def set_state(
    m: Model,
    d: Data,
    state: ek.EkArray,
    sig: int,
    active: ek.EkArray | None = None,
) -> None:
    """Copy concatenated state components specified by ``sig`` from ``state`` into ``Data``."""
    _check_state_signature(sig)
    device = _support_device(d)
    state_array = _require_state_array(state, "state", int(d.nworld), device)
    has_active, active_array = _require_active(active, int(d.nworld), device)
    ek.launch(
        _set_state,
        args=[
            int(m.nq),
            int(m.nv),
            int(m.nu),
            int(m.na),
            int(m.nbody),
            int(m.neq),
            int(m.nmocap),
            int(m.nuserdata),
            int(m.nhistory),
            int(sig),
            has_active,
            active_array,
            state_array,
            d.time,
            d.qpos,
            d.qvel,
            d.act,
            d.history,
            d.qacc_warmstart,
            d.ctrl,
            d.qfrc_applied,
            d.xfrc_applied,
            d.eq_active,
            d.mocap_pos,
            d.mocap_quat,
            d.userdata,
        ],
        device=device,
        dim=int(d.nworld),
    )


@event_scope
def mul_m(
    m: Model,
    d: Data,
    res: ek.array2d[float],
    vec: ek.array2d[float],
    skip: Optional[ek.EkArray] = None,
    M: Optional[ek.EkArray] = None,
):
    """Multiply vectors by inertia matrix; optionally skip per world."""
    check_skip = skip is not None
    if skip is None:
        device = str(res.device)
        skip = _EMPTY_SKIP_CACHE.get(device)
        if skip is None:
            skip = ek.empty(0, dtype=bool, device=res.device)
            _EMPTY_SKIP_CACHE[device] = skip

    if M is None:
        M = d.M

    ek.launch(
        mul_m_kernel(check_skip),
        args=[m.M_mulm_rowadr, m.M_mulm_col, m.M_mulm_madr, M, vec, skip, res],
        device=res.device,
        dim=(d.nworld, m.nv),
    )


def apply_ft(m: Model, d: Data, ft: ek.array2d[ek.spatial_vector], qfrc: ek.array2d[float], flg_add: bool):
    ek.launch(
        _apply_ft,
        args=[
            int(m.nbody),
            m.body_parentid,
            m.body_rootid,
            m.dof_bodyid,
            d.xipos,
            d.subtree_com,
            d.cdof,
            ft,
            flg_add,
            qfrc,
        ],
        device=qfrc.device,
        dim=(d.nworld, m.nv),
    )


@event_scope
def xfrc_accumulate(m: Model, d: Data, qfrc: ek.array2d[float]):
    """Map applied forces at each body via Jacobians to dof space and accumulate."""
    apply_ft(m, d, d.xfrc_applied, qfrc, True)


@cache_kernel
def _solve_LD_sparse_island(nv: int, nlevels: int):
    NLEVELS = ek.static(int(nlevels))

    @ek.kernel
    def _solve_LD_sparse_island_kernel(
        nidof_in: ek.array[ek.int32],
        map_dof2idof_in: ek.array2d[ek.int32],
        map_idof2dof_in: ek.array2d[ek.int32],
        dof_dense: ek.array[ek.int32],
        dof_simple: ek.array[ek.int32],
        L: ek.array2d[ek.float32],
        D: ek.array2d[ek.float32],
        all_updates: ek.array[ek.vec3i],
        level_offsets: ek.array[ek.int32],
        y: ek.array2d[ek.float32],
        x_out: ek.array2d[ek.float32],
    ):
        worldid, _programid = ek.tid()
        nid = nidof_in[worldid]

        idof = 0
        while idof < nid:
            dofid = map_idof2dof_in[worldid, idof]
            if dof_dense[dofid] == 0 and dof_simple[dofid] == 0:
                x_out[worldid, idof] = y[worldid, idof]
            idof = idof + 1

        for level in range(NLEVELS):
            level_idx = NLEVELS - 1 - level
            level_offset = level_offsets[level_idx]
            level_size = level_offsets[level_idx + 1] - level_offset
            u = 0
            while u < level_size:
                update = all_updates[level_offset + u]
                i = update[0]
                k = update[1]
                Madr_ki = update[2]
                idof_i = map_dof2idof_in[worldid, i]
                if idof_i < nid and dof_dense[i] == 0 and dof_simple[i] == 0:
                    idof_k = map_dof2idof_in[worldid, k]
                    x_out[worldid, idof_i] = x_out[worldid, idof_i] - L[worldid, Madr_ki] * x_out[worldid, idof_k]
                u = u + 1

        idof = 0
        while idof < nid:
            dofid = map_idof2dof_in[worldid, idof]
            if dof_dense[dofid] == 0 and dof_simple[dofid] == 0:
                x_out[worldid, idof] = x_out[worldid, idof] * D[worldid, dofid]
            idof = idof + 1

        for level in range(NLEVELS):
            level_idx = level
            level_offset = level_offsets[level_idx]
            level_size = level_offsets[level_idx + 1] - level_offset
            u = 0
            while u < level_size:
                update = all_updates[level_offset + u]
                i = update[0]
                k = update[1]
                Madr_ki = update[2]
                idof_k = map_dof2idof_in[worldid, k]
                if idof_k < nid and dof_dense[k] == 0 and dof_simple[k] == 0:
                    idof_i = map_dof2idof_in[worldid, i]
                    x_out[worldid, idof_k] = x_out[worldid, idof_k] - L[worldid, Madr_ki] * x_out[worldid, idof_i]
                u = u + 1

    return _solve_LD_sparse_island_kernel


@cache_kernel
def _tile_cholesky_solve_block_island(tile):
    TILE_SIZE = ek.static(int(tile.size))
    BLOCK_AREA = ek.static(int(tile.size) * int(tile.size))

    @ek.kernel
    def cholesky_solve(
        qLD_block_adr: ek.array[ek.int32],
        nidof_in: ek.array[ek.int32],
        map_dof2idof_in: ek.array2d[ek.int32],
        L: ek.array2d[ek.float32],
        y: ek.array2d[ek.float32],
        adr: ek.array[ek.int32],
        x: ek.array2d[ek.float32],
    ):
        worldid, nodeid = ek.tid()
        dofid = adr[nodeid]
        idofid = map_dof2idof_in[worldid, dofid]
        if idofid >= nidof_in[worldid]:
            return

        L_flat = ek.tile.load(L[worldid], shape=(BLOCK_AREA,), offset=qLD_block_adr[dofid])
        L_tile = ek.tile.reshape(L_flat, (TILE_SIZE, TILE_SIZE))
        y_slice = ek.tile.load(y, shape=(TILE_SIZE,), offset=(worldid, idofid))
        x_slice = ek.tile.cholesky_solve(L_tile, y_slice, fill_mode=ek.FillMode.LOWER)
        ek.tile.store(x, x_slice, offset=(worldid, idofid))

    return cholesky_solve


@event_scope
def solve_m_island(
    m: Model,
    d: Data,
    res: ek.array2d[float],
    vec: ek.array2d[float],
    nidof: ek.array[int],
    map_idof2dof: ek.array2d[int],
):
    """Compute res = M^{-1} @ vec for island-local DOFs."""
    device = str(res.device)
    if bool(getattr(m, "qLD_has_dense", False)):
        for tile in m.M_tiles:
            block_dim = int(m.block_dim.cholesky_solve) if int(tile.size) <= 40 else 32
            ek.launch(
                _tile_cholesky_solve_block_island(tile),
                args=[m.qLD_block_adr, d.nidof, d.map_dof2idof, d.qLD, vec, tile.adr, res],
                device=device,
                dim=(int(d.nworld), int(tile.adr.size)),
                tile_group_size=block_dim,
            )
    if bool(getattr(m, "qLD_has_sparse", True)):
        nlevels = len(m.qLD_updates)
        # Runtime-index atomic_sub currently loses colliding updates for groups >1.
        ek.launch(
            _solve_LD_sparse_island(int(m.nv), nlevels),
            args=[
                d.nidof,
                d.map_dof2idof,
                map_idof2dof,
                m.qLD_dof_dense,
                m.qLD_dof_simple,
                d.qLD[:, int(getattr(m, "qLD_block_total", 0)) :],
                d.qLDiagInv,
                m.qLD_all_updates,
                m.qLD_level_offsets,
                vec,
                res,
            ],
            device=device,
            dim=(int(d.nworld), 1),
            tile_group_size=1,
        )
    if bool(getattr(m, "qLD_has_simple", False)):
        ek.launch(
            _solve_simple_island,
            args=[d.nidof, d.map_dof2idof, m.qLD_simple_dofs, d.qLDiagInv, vec, res],
            device=device,
            dim=(int(d.nworld), int(m.qLD_simple_dofs.size)),
        )


@ek.kernel
def _solve_simple_island(
    nidof_in: ek.array[ek.int32],
    map_dof2idof_in: ek.array2d[ek.int32],
    simple_dofs: ek.array[ek.int32],
    D: ek.array2d[ek.float32],
    vec: ek.array2d[ek.float32],
    res: ek.array2d[ek.float32],
):
    worldid, simpleid = ek.tid()
    dofid = simple_dofs[simpleid]
    idof = map_dof2idof_in[worldid, dofid]
    if idof < nidof_in[worldid]:
        res[worldid, idof] = D[worldid, dofid] * vec[worldid, idof]


@ek.kernel
def _apply_ft(
    nbody: int,
    body_parentid: ek.array[ek.int32],
    body_rootid: ek.array[ek.int32],
    dof_bodyid: ek.array[ek.int32],
    xipos_in: ek.array2d[ek.vec3],
    subtree_com_in: ek.array2d[ek.vec3],
    cdof_in: ek.array2d[ek.spatial_vector],
    ft_in: ek.array2d[ek.spatial_vector],
    flg_add: bool,
    qfrc_out: ek.array2d[ek.float32],
):
    wid, dofid = ek.tid()
    cdof = cdof_in[wid, dofid]
    rotational_cdof = ek.vec3(cdof[0], cdof[1], cdof[2])
    jac = ek.spatial_vector(cdof[3], cdof[4], cdof[5], cdof[0], cdof[1], cdof[2])

    dofbodyid = dof_bodyid[dofid]
    accumul = 0.0
    for bodyid in range(dofbodyid, nbody):
        ft_body = ft_in[wid, bodyid]
        if (
            ft_body[0] == 0.0
            and ft_body[1] == 0.0
            and ft_body[2] == 0.0
            and ft_body[3] == 0.0
            and ft_body[4] == 0.0
            and ft_body[5] == 0.0
        ):
            continue
        parentid = bodyid
        while parentid != 0 and parentid != dofbodyid:
            parentid = body_parentid[parentid]
        if parentid != 0:
            rootid = body_rootid[bodyid]
            offset = xipos_in[wid, bodyid] - subtree_com_in[wid, rootid]
            cross_term = ek.math.cross(rotational_cdof, offset)
            accumul = accumul + ek.math.spatial_dot(jac, ft_body)
            accumul = accumul + ek.math.dot(cross_term, ek.math.spatial_top(ft_body))

    if flg_add:
        qfrc_out[wid, dofid] = qfrc_out[wid, dofid] + accumul
    else:
        qfrc_out[wid, dofid] = accumul


@ek.func
def transform_force(force: ek.vec3, torque: ek.vec3, offset: ek.vec3) -> ek.spatial_vector:
    """Transform a force/torque pair to the frame at ``offset``."""
    return ek.spatial_vector(torque - ek.math.cross(offset, force), force)


@ek.func
def _compute_jacp(cdof_clip: ek.spatial_vector, offset: ek.vec3, affect: int) -> ek.vec3:
    if affect == 0:
        return ek.vec3(0.0, 0.0, 0.0)
    cdof_lin = ek.math.spatial_bottom(cdof_clip)
    cdof_ang = ek.math.spatial_top(cdof_clip)
    return cdof_lin + ek.math.cross(cdof_ang, offset)


@ek.func
def _compute_jacr(cdof_clip: ek.spatial_vector, affect: int) -> ek.vec3:
    if affect == 0:
        return ek.vec3(0.0, 0.0, 0.0)
    return ek.math.spatial_top(cdof_clip)


@ek.func
def jac_dof(
    body_parentid: ek.array[ek.int32],
    body_rootid: ek.array[ek.int32],
    dof_bodyid: ek.array[ek.int32],
    body_isdofancestor: ek.array2d[ek.int32],
    subtree_com_in: ek.array2d[ek.vec3],
    cdof_in: ek.array2d[ek.spatial_vector],
    point: ek.vec3,
    bodyid: int,
    dofid: int,
    worldid: int,
) -> Tuple[ek.vec3, ek.vec3]:
    _ = body_parentid[0]
    _ = dof_bodyid[dofid]
    if body_isdofancestor[bodyid, dofid] == 0:
        return ek.vec3(0.0, 0.0, 0.0), ek.vec3(0.0, 0.0, 0.0)

    offset = point - subtree_com_in[worldid, body_rootid[bodyid]]
    cdof = cdof_in[worldid, dofid]
    cdof_ang = ek.math.spatial_top(cdof)
    cdof_lin = ek.math.spatial_bottom(cdof)
    jacp = cdof_lin + ek.math.cross(cdof_ang, offset)
    jacr = cdof_ang
    return jacp, jacr


@ek.func
def jac_dot_dof(
    body_parentid: ek.array[ek.int32],
    body_rootid: ek.array[ek.int32],
    jnt_type: ek.array[ek.int32],
    jnt_dofadr: ek.array[ek.int32],
    dof_bodyid: ek.array[ek.int32],
    dof_jntid: ek.array[ek.int32],
    body_isdofancestor: ek.array2d[ek.int32],
    subtree_com_in: ek.array2d[ek.vec3],
    cdof_in: ek.array2d[ek.spatial_vector],
    cvel_in: ek.array2d[ek.spatial_vector],
    cdof_dot_in: ek.array2d[ek.spatial_vector],
    point: ek.vec3,
    bodyid: int,
    dofid: int,
    worldid: int,
) -> Tuple[ek.vec3, ek.vec3]:
    _ = body_parentid[0]
    if body_isdofancestor[bodyid, dofid] == 0:
        return ek.vec3(0.0, 0.0, 0.0), ek.vec3(0.0, 0.0, 0.0)

    com = subtree_com_in[worldid, body_rootid[bodyid]]
    offset = point - com
    cvel = cvel_in[worldid, bodyid]
    pvel_lin = ek.math.spatial_bottom(cvel) - ek.math.cross(offset, ek.math.spatial_top(cvel))
    cdof = cdof_in[worldid, dofid]
    cdof_dot = cdof_dot_in[worldid, dofid]
    dofjntid = dof_jntid[dofid]
    jnttype = jnt_type[dofjntid]
    jntdofadr = jnt_dofadr[dofjntid]
    if jnttype == ek.int32(JointType.BALL) or (jnttype == ek.int32(JointType.FREE) and dofid >= jntdofadr + 3):
        cvel = cvel_in[worldid, dof_bodyid[dofid]]
        cdof_dot = motion_cross(cvel, cdof)

    cdof_dot_ang = ek.math.spatial_top(cdof_dot)
    cdof_dot_lin = ek.math.spatial_bottom(cdof_dot)
    correction1 = ek.math.cross(cdof_dot_ang, offset)
    correction2 = ek.math.cross(ek.math.spatial_top(cdof), pvel_lin)
    jacp = cdof_dot_lin + correction1 + correction2
    jacr = cdof_dot_ang
    return jacp, jacr


@cache_kernel
def _make_jac_kernel(has_jacp: bool, has_jacr: bool):
    _has_jacp = bool(has_jacp)
    _has_jacr = bool(has_jacr)

    @ek.kernel
    def _jac(
        body_parentid: ek.array[ek.int32],
        body_rootid: ek.array[ek.int32],
        dof_bodyid: ek.array[ek.int32],
        body_isdofancestor: ek.array2d[ek.int32],
        subtree_com_in: ek.array2d[ek.vec3],
        cdof_in: ek.array2d[ek.spatial_vector],
        point_in: ek.array[ek.vec3],
        bodyid_in: ek.array[ek.int32],
        jacp_out: ek.array3d[ek.float32],
        jacr_out: ek.array3d[ek.float32],
    ):
        worldid, dofid = ek.tid()
        jacp_val, jacr_val = jac_dof(
            body_parentid,
            body_rootid,
            dof_bodyid,
            body_isdofancestor,
            subtree_com_in,
            cdof_in,
            point_in[worldid],
            bodyid_in[worldid],
            dofid,
            worldid,
        )

        if ek.static(_has_jacp):
            jacp_out[worldid, 0, dofid] = jacp_val[0]
            jacp_out[worldid, 1, dofid] = jacp_val[1]
            jacp_out[worldid, 2, dofid] = jacp_val[2]

        if ek.static(_has_jacr):
            jacr_out[worldid, 0, dofid] = jacr_val[0]
            jacr_out[worldid, 1, dofid] = jacr_val[1]
            jacr_out[worldid, 2, dofid] = jacr_val[2]

    return _jac


@ek.kernel
def _get_state(
    nq: int,
    nv: int,
    nu: int,
    na: int,
    nbody: int,
    neq: int,
    nmocap: int,
    nuserdata: int,
    nhistory: int,
    time_in: ek.array[ek.float32],
    qpos_in: ek.array2d[ek.float32],
    qvel_in: ek.array2d[ek.float32],
    act_in: ek.array2d[ek.float32],
    history_in: ek.array2d[ek.float32],
    qacc_warmstart_in: ek.array2d[ek.float32],
    ctrl_in: ek.array2d[ek.float32],
    qfrc_applied_in: ek.array2d[ek.float32],
    xfrc_applied_in: ek.array2d[ek.spatial_vector],
    eq_active_in: ek.array2d[bool],
    mocap_pos_in: ek.array2d[ek.vec3],
    mocap_quat_in: ek.array2d[ek.quat],
    userdata_in: ek.array2d[ek.float32],
    sig_in: int,
    has_active: int,
    active_in: ek.array[bool],
    state_out: ek.array2d[ek.float32],
):
    wid = ek.tid()
    if has_active != 0:
        if not active_in[wid]:
            return

    adr = 0
    if sig_in & State.TIME:
        state_out[wid, adr] = time_in[wid]
        adr += 1
    if sig_in & State.QPOS:
        j = 0
        while j < nq:
            state_out[wid, adr + j] = qpos_in[wid, j]
            j += 1
        adr += nq
    if sig_in & State.QVEL:
        j = 0
        while j < nv:
            state_out[wid, adr + j] = qvel_in[wid, j]
            j += 1
        adr += nv
    if sig_in & State.ACT:
        j = 0
        while j < na:
            state_out[wid, adr + j] = act_in[wid, j]
            j += 1
        adr += na
    if sig_in & State.HISTORY:
        j = 0
        while j < nhistory:
            state_out[wid, adr + j] = history_in[wid, j]
            j += 1
        adr += nhistory
    if sig_in & State.WARMSTART:
        j = 0
        while j < nv:
            state_out[wid, adr + j] = qacc_warmstart_in[wid, j]
            j += 1
        adr += nv
    if sig_in & State.CTRL:
        j = 0
        while j < nu:
            state_out[wid, adr + j] = ctrl_in[wid, j]
            j += 1
        adr += nu
    if sig_in & State.QFRC_APPLIED:
        j = 0
        while j < nv:
            state_out[wid, adr + j] = qfrc_applied_in[wid, j]
            j += 1
        adr += nv
    if sig_in & State.XFRC_APPLIED:
        j = 0
        while j < nbody:
            xfrc = xfrc_applied_in[wid, j]
            state_out[wid, adr + 0] = xfrc[0]
            state_out[wid, adr + 1] = xfrc[1]
            state_out[wid, adr + 2] = xfrc[2]
            state_out[wid, adr + 3] = xfrc[3]
            state_out[wid, adr + 4] = xfrc[4]
            state_out[wid, adr + 5] = xfrc[5]
            adr += 6
            j += 1
    if sig_in & State.EQ_ACTIVE:
        j = 0
        while j < neq:
            state_out[wid, adr + j] = float(eq_active_in[wid, j])
            j += 1
        adr += neq
    if sig_in & State.MOCAP_POS:
        j = 0
        while j < nmocap:
            pos = mocap_pos_in[wid, j]
            state_out[wid, adr + 0] = pos[0]
            state_out[wid, adr + 1] = pos[1]
            state_out[wid, adr + 2] = pos[2]
            adr += 3
            j += 1
    if sig_in & State.MOCAP_QUAT:
        j = 0
        while j < nmocap:
            quat = mocap_quat_in[wid, j]
            state_out[wid, adr + 0] = quat[0]
            state_out[wid, adr + 1] = quat[1]
            state_out[wid, adr + 2] = quat[2]
            state_out[wid, adr + 3] = quat[3]
            adr += 4
            j += 1
    if sig_in & State.USERDATA:
        j = 0
        while j < nuserdata:
            state_out[wid, adr + j] = userdata_in[wid, j]
            j += 1
        adr += nuserdata


@ek.kernel
def _set_state(
    nq: int,
    nv: int,
    nu: int,
    na: int,
    nbody: int,
    neq: int,
    nmocap: int,
    nuserdata: int,
    nhistory: int,
    sig_in: int,
    has_active: int,
    active_in: ek.array[bool],
    state_in: ek.array2d[ek.float32],
    time_out: ek.array[ek.float32],
    qpos_out: ek.array2d[ek.float32],
    qvel_out: ek.array2d[ek.float32],
    act_out: ek.array2d[ek.float32],
    history_out: ek.array2d[ek.float32],
    qacc_warmstart_out: ek.array2d[ek.float32],
    ctrl_out: ek.array2d[ek.float32],
    qfrc_applied_out: ek.array2d[ek.float32],
    xfrc_applied_out: ek.array2d[ek.spatial_vector],
    eq_active_out: ek.array2d[bool],
    mocap_pos_out: ek.array2d[ek.vec3],
    mocap_quat_out: ek.array2d[ek.quat],
    userdata_out: ek.array2d[ek.float32],
):
    wid = ek.tid()
    if has_active != 0:
        if not active_in[wid]:
            return

    adr = 0
    if sig_in & State.TIME:
        time_out[wid] = state_in[wid, adr]
        adr += 1
    if sig_in & State.QPOS:
        j = 0
        while j < nq:
            qpos_out[wid, j] = state_in[wid, adr + j]
            j += 1
        adr += nq
    if sig_in & State.QVEL:
        j = 0
        while j < nv:
            qvel_out[wid, j] = state_in[wid, adr + j]
            j += 1
        adr += nv
    if sig_in & State.ACT:
        j = 0
        while j < na:
            act_out[wid, j] = state_in[wid, adr + j]
            j += 1
        adr += na
    if sig_in & State.HISTORY:
        j = 0
        while j < nhistory:
            history_out[wid, j] = state_in[wid, adr + j]
            j += 1
        adr += nhistory
    if sig_in & State.WARMSTART:
        j = 0
        while j < nv:
            qacc_warmstart_out[wid, j] = state_in[wid, adr + j]
            j += 1
        adr += nv
    if sig_in & State.CTRL:
        j = 0
        while j < nu:
            ctrl_out[wid, j] = state_in[wid, adr + j]
            j += 1
        adr += nu
    if sig_in & State.QFRC_APPLIED:
        j = 0
        while j < nv:
            qfrc_applied_out[wid, j] = state_in[wid, adr + j]
            j += 1
        adr += nv
    if sig_in & State.XFRC_APPLIED:
        j = 0
        while j < nbody:
            xfrc_applied_out[wid, j] = ek.spatial_vector(
                state_in[wid, adr + 0],
                state_in[wid, adr + 1],
                state_in[wid, adr + 2],
                state_in[wid, adr + 3],
                state_in[wid, adr + 4],
                state_in[wid, adr + 5],
            )
            adr += 6
            j += 1
    if sig_in & State.EQ_ACTIVE:
        j = 0
        while j < neq:
            eq_active_out[wid, j] = state_in[wid, adr + j] != 0.0
            j += 1
        adr += neq
    if sig_in & State.MOCAP_POS:
        j = 0
        while j < nmocap:
            mocap_pos_out[wid, j] = ek.vec3(
                state_in[wid, adr + 0],
                state_in[wid, adr + 1],
                state_in[wid, adr + 2],
            )
            adr += 3
            j += 1
    if sig_in & State.MOCAP_QUAT:
        j = 0
        while j < nmocap:
            mocap_quat_out[wid, j] = ek.quat(
                state_in[wid, adr + 0],
                state_in[wid, adr + 1],
                state_in[wid, adr + 2],
                state_in[wid, adr + 3],
            )
            adr += 4
            j += 1
    if sig_in & State.USERDATA:
        j = 0
        while j < nuserdata:
            userdata_out[wid, j] = state_in[wid, adr + j]
            j += 1
        adr += nuserdata


@ek.func
def _pyramid_force_pair(
    efc_force_in: ek.array2d[ek.float32],
    worldid: int,
    njmax_in: int,
    adr: int,
) -> ek.vec2:
    dir1 = 0.0
    dir2 = 0.0
    if adr < njmax_in:
        dir1 = efc_force_in[worldid, adr]
    if adr + 1 < njmax_in:
        dir2 = efc_force_in[worldid, adr + 1]
    return ek.vec2(dir1, dir2)


@ek.func
def _decode_pyramid(
    njmax_in: int,
    pyramid: ek.array[ek.float32],
    efc_address: int,
    mu: vec5,
    condim: int,
) -> ek.spatial_vector:
    """Decode pyramidal constraint forces into a spatial contact force."""

    force = ek.spatial_vector()
    if condim == 1:
        if efc_address < njmax_in:
            force[0] = pyramid[efc_address]
        return force
    for index in range(condim - 1):
        adr = 2 * index + efc_address
        dir1 = 0.0
        dir2 = 0.0
        if adr < njmax_in:
            dir1 = pyramid[adr]
        if adr + 1 < njmax_in:
            dir2 = pyramid[adr + 1]
        force[0] = force[0] + dir1 + dir2
        force[index + 1] = (dir1 - dir2) * mu[index]
    return force


@ek.func
def contact_force_fn(
    opt_cone: int,
    contact_frame_in: ek.array[ek.mat33],
    contact_friction_in: ek.array[vec5],
    contact_dim_in: ek.array[ek.int32],
    contact_efc_address_in: ek.array2d[ek.int32],
    efc_force_in: ek.array2d[ek.float32],
    njmax_in: int,
    nacon_in: ek.array[ek.int32],
    worldid: int,
    contact_id: int,
    to_world_frame: bool,
) -> ek.spatial_vector:
    force0 = 0.0
    force1 = 0.0
    force2 = 0.0
    force3 = 0.0
    force4 = 0.0
    force5 = 0.0

    condim = contact_dim_in[contact_id]
    efc_address = contact_efc_address_in[contact_id, 0]
    if contact_id >= 0 and contact_id <= nacon_in[0] and efc_address >= 0:
        if opt_cone == int(ConeType.PYRAMIDAL):
            if condim == 1:
                force0 = efc_force_in[worldid, efc_address]
            else:
                mu = contact_friction_in[contact_id]
                pair0 = _pyramid_force_pair(efc_force_in, worldid, njmax_in, efc_address)
                force0 = force0 + pair0[0] + pair0[1]
                force1 = (pair0[0] - pair0[1]) * mu[0]

                if condim > 2:
                    pair1 = _pyramid_force_pair(efc_force_in, worldid, njmax_in, efc_address + 2)
                    force0 = force0 + pair1[0] + pair1[1]
                    force2 = (pair1[0] - pair1[1]) * mu[1]
                if condim > 3:
                    pair2 = _pyramid_force_pair(efc_force_in, worldid, njmax_in, efc_address + 4)
                    force0 = force0 + pair2[0] + pair2[1]
                    force3 = (pair2[0] - pair2[1]) * mu[2]
                if condim > 4:
                    pair3 = _pyramid_force_pair(efc_force_in, worldid, njmax_in, efc_address + 6)
                    force0 = force0 + pair3[0] + pair3[1]
                    force4 = (pair3[0] - pair3[1]) * mu[3]
                if condim > 5:
                    pair4 = _pyramid_force_pair(efc_force_in, worldid, njmax_in, efc_address + 8)
                    force0 = force0 + pair4[0] + pair4[1]
                    force5 = (pair4[0] - pair4[1]) * mu[4]
        else:
            if contact_efc_address_in[contact_id, 0] < njmax_in:
                force0 = efc_force_in[worldid, contact_efc_address_in[contact_id, 0]]
            if condim > 1 and contact_efc_address_in[contact_id, 1] < njmax_in:
                force1 = efc_force_in[worldid, contact_efc_address_in[contact_id, 1]]
            if condim > 2 and contact_efc_address_in[contact_id, 2] < njmax_in:
                force2 = efc_force_in[worldid, contact_efc_address_in[contact_id, 2]]
            if condim > 3 and contact_efc_address_in[contact_id, 3] < njmax_in:
                force3 = efc_force_in[worldid, contact_efc_address_in[contact_id, 3]]
            if condim > 4 and contact_efc_address_in[contact_id, 4] < njmax_in:
                force4 = efc_force_in[worldid, contact_efc_address_in[contact_id, 4]]
            if condim > 5 and contact_efc_address_in[contact_id, 5] < njmax_in:
                force5 = efc_force_in[worldid, contact_efc_address_in[contact_id, 5]]

    top = ek.vec3(force0, force1, force2)
    bottom = ek.vec3(force3, force4, force5)
    if to_world_frame:
        frame_t = ek.math.transpose(contact_frame_in[contact_id])
        top = frame_t @ top
        bottom = frame_t @ bottom

    return ek.spatial_vector(top, bottom)


@ek.kernel
def contact_force_kernel(
    opt_cone: int,
    contact_frame_in: ek.array[ek.mat33],
    contact_friction_in: ek.array[vec5],
    contact_dim_in: ek.array[ek.int32],
    contact_efc_address_in: ek.array2d[ek.int32],
    contact_worldid_in: ek.array[ek.int32],
    efc_force_in: ek.array2d[ek.float32],
    njmax_in: int,
    nacon_in: ek.array[ek.int32],
    contact_ids: ek.array[ek.int32],
    to_world_frame: bool,
    out: ek.array[ek.spatial_vector],
):
    tid = ek.tid()
    contactid = contact_ids[tid]
    if contactid >= nacon_in[0]:
        return

    worldid = contact_worldid_in[contactid]
    out[tid] = contact_force_fn(
        opt_cone,
        contact_frame_in,
        contact_friction_in,
        contact_dim_in,
        contact_efc_address_in,
        efc_force_in,
        njmax_in,
        nacon_in,
        worldid,
        contactid,
        to_world_frame,
    )


def contact_force(m: Model, d: Data, contact_ids: ek.array[int], to_world_frame: bool, force: ek.array[ek.spatial_vector]):
    """Compute forces for contacts in Data."""
    ek.launch(
        contact_force_kernel,
        args=[
            int(m.opt.cone),
            d.contact.frame,
            d.contact.friction,
            d.contact.dim,
            d.contact.efc_address,
            d.contact.worldid,
            d.efc.force,
            int(d.njmax),
            d.nacon,
            contact_ids,
            bool(to_world_frame),
            force,
        ],
        device=contact_ids.device,
        dim=contact_ids.size,
    )


@event_scope
def jac(
    m: Model,
    d: Data,
    jacp: ek.EkArray | None,
    jacr: ek.EkArray | None,
    point: ek.array[ek.vec3],
    body: ek.array[int],
):
    """Compute translational and rotational Jacobian for point on body."""
    kernel = _make_jac_kernel(jacp is not None, jacr is not None)
    device = point.device
    jacp_arr = jacp or ek.empty((0, 0, 0), dtype=float, device=device)
    jacr_arr = jacr or ek.empty((0, 0, 0), dtype=float, device=device)
    ek.launch(
        kernel,
        args=[
            m.body_parentid,
            m.body_rootid,
            m.dof_bodyid,
            m.body_isdofancestor,
            d.subtree_com,
            d.cdof,
            point,
            body,
            jacp_arr,
            jacr_arr,
        ],
        device=device,
        dim=(d.nworld, m.nv),
    )
