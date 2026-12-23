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

from typing import Tuple

import ektro as ek

from mujoco_ektro._src.math import mul_quat
from mujoco_ektro._src.math import normalize_with_norm
from mujoco_ektro._src.math import quat_inv
from mujoco_ektro._src.math import quat_mul_axis
from mujoco_ektro._src.math import quat_to_vel
from mujoco_ektro._src.support import _compute_jacp
from mujoco_ektro._src.support import _compute_jacr
from mujoco_ektro._src.support import jac_dof
from mujoco_ektro._src.support import jac_dot_dof
from mujoco_ektro._src.types import ConeType
from mujoco_ektro._src.types import ConstraintType
from mujoco_ektro._src.types import ContactType
from mujoco_ektro._src.types import Data
from mujoco_ektro._src.types import DisableBit
from mujoco_ektro._src.types import MJ_MAXIMP
from mujoco_ektro._src.types import MJ_MINIMP
from mujoco_ektro._src.types import MJ_MINVAL
from mujoco_ektro._src.types import Model
from mujoco_ektro._src.types import ObjType
from mujoco_ektro._src.types import vec5
from mujoco_ektro._src.types import vec11
from mujoco_ektro._src.warp_util import cache_kernel
from mujoco_ektro._src.warp_util import event_scope


_EFC_NNZ_CACHE: dict[
    tuple[int, str, int], tuple[weakref.ReferenceType[Data], ek.EkArray]
] = {}


@ek.func
def _as_vec4_from_quat(q: ek.quat) -> ek.vec4:
    return ek.vec4(q[0], q[1], q[2], q[3])


@ek.func
def _as_quat_from_vec4(q: ek.vec4) -> ek.quat:
    return ek.quat(q[0], q[1], q[2], q[3])


@ek.func
def _mul_quat(u: ek.quat, v: ek.quat) -> ek.quat:
    return _as_quat_from_vec4(mul_quat(_as_vec4_from_quat(u), _as_vec4_from_quat(v)))


@ek.func
def _quat_inv(q: ek.quat) -> ek.quat:
    return _as_quat_from_vec4(quat_inv(_as_vec4_from_quat(q)))


@ek.func
def _quat_mul_axis(q: ek.quat, axis: ek.vec3) -> ek.quat:
    return _as_quat_from_vec4(quat_mul_axis(_as_vec4_from_quat(q), axis))


@ek.func
def _quat_to_vel(q: ek.quat) -> ek.vec3:
    return quat_to_vel(_as_vec4_from_quat(q))


@ek.func
def _weldid_or_neg1(body_weldid: ek.array[ek.int32], bodyid: int) -> int:
    if bodyid >= 0:
        return body_weldid[bodyid]
    return -1


@ek.func
def _last_dof_or_neg1(
    body_dofadr: ek.array[ek.int32],
    body_dofnum: ek.array[ek.int32],
    bodyid: int,
) -> int:
    if bodyid >= 0:
        return ek.int32(body_dofadr[bodyid] + body_dofnum[bodyid] - 1)
    return -1


@ek.func
def _bool_to_float(flag: bool) -> ek.float32:
    if flag:
        return 1.0
    return 0.0


@ek.func
def _max_int(a: int, b: int) -> int:
    if a > b:
        return a
    return b


@ek.func
def _min_int(a: int, b: int) -> int:
    if a < b:
        return a
    return b








def _as_array_view(src, *, dtype, shape):
    from ektro._src.core.array import EkArray

    shape = tuple(int(dim) for dim in shape)
    itemsize = int(dtype._ek_itemsize)
    strides = []
    stride = itemsize
    for dim in reversed(shape):
        strides.append(stride)
        stride *= int(dim)
    root = src.base if getattr(src, "is_view", False) else src
    return EkArray(
        ptr=int(src.ptr),
        shape=shape,
        strides=tuple(reversed(strides)),
        dtype=dtype,
        device=src.device,
        storage_owner=root._storage_owner,
        storage_bytes=int(stride),
        base=root,
        owns_data=False,
        allocation_ptr=root._allocation_ptr,
        allocation_bytes=root._allocation_bytes,
    )


@ek.kernel
def _zero_constraint_counts(
    # Data out:
    ne_out: ek.array[ek.int32],
    nf_out: ek.array[ek.int32],
    nl_out: ek.array[ek.int32],
    nefc_out: ek.array[ek.int32],
    # Out:
    efc_nnz_out: ek.array[ek.int32],
):
    worldid = ek.tid()

    # Zero all constraint counters
    ne_out[worldid] = 0
    nf_out[worldid] = 0
    nl_out[worldid] = 0
    nefc_out[worldid] = 0
    efc_nnz_out[worldid] = 0


@ek.func
def _efc_row(
    # Model:
    opt_disableflags: int,
    # In:
    worldid: int,
    timestep: float,
    efcid: int,
    pos_aref: float,
    pos_imp: float,
    invweight: float,
    solref: ek.vec2,
    solimp: vec5,
    margin: float,
    vel: float,
    frictionloss: float,
    type: int,
    id: int,
    # Out:
    type_out: ek.array2d[ek.int32],
    id_out: ek.array2d[ek.int32],
    pos_out: ek.array2d[ek.float32],
    margin_out: ek.array2d[ek.float32],
    D_out: ek.array2d[ek.float32],
    vel_out: ek.array2d[ek.float32],
    aref_out: ek.array2d[ek.float32],
    frictionloss_out: ek.array2d[ek.float32],
):
    # calculate kbi
    timeconst = solref[0]
    dampratio = solref[1]
    dmin = solimp[0]
    dmax = solimp[1]
    width = solimp[2]
    mid = solimp[3]
    power = solimp[4]

    if (opt_disableflags & ek.int32(DisableBit.REFSAFE)) == 0:
        timeconst = ek.math.max(timeconst, 2.0 * timestep)

    dmin = ek.math.clamp(dmin, MJ_MINIMP, MJ_MAXIMP)
    dmax = ek.math.clamp(dmax, MJ_MINIMP, MJ_MAXIMP)
    width = ek.math.max(MJ_MINVAL, width)
    mid = ek.math.clamp(mid, MJ_MINIMP, MJ_MAXIMP)
    power = ek.math.max(1.0, power)

    # see https://mujoco.readthedocs.io/en/latest/modeling.html#solver-parameters
    dmax_sq = dmax * dmax
    k = 1.0 / (dmax_sq * timeconst * timeconst * dampratio * dampratio)
    b = 2.0 / (dmax * timeconst)
    k = ek.where(solref[0] <= 0, -solref[0] / dmax_sq, k)
    b = ek.where(solref[1] <= 0, -solref[1] / dmax, b)

    imp_x = ek.math.abs(pos_imp) / width
    imp_a = (1.0 / ek.math.pow(mid, power - 1.0)) * ek.math.pow(imp_x, power)
    imp_b = 1.0 - (1.0 / ek.math.pow(1.0 - mid, power - 1.0)) * ek.math.pow(1.0 - imp_x, power)
    imp_y = ek.where(imp_x < mid, imp_a, imp_b)
    imp = dmin + imp_y * (dmax - dmin)
    imp = ek.math.clamp(imp, dmin, dmax)
    imp = ek.where(imp_x > 1.0, dmax, imp)

    # set outputs
    D_out[worldid, efcid] = 1.0 / ek.math.max(invweight * (1.0 - imp) / imp, MJ_MINVAL)
    vel_out[worldid, efcid] = vel
    aref_out[worldid, efcid] = -k * imp * pos_aref - b * vel
    pos_out[worldid, efcid] = pos_aref + margin
    margin_out[worldid, efcid] = margin
    frictionloss_out[worldid, efcid] = frictionloss
    type_out[worldid, efcid] = type
    id_out[worldid, efcid] = id


@ek.kernel
def _equality_connect(
    # Model:
    nv: int,
    nsite: int,
    opt_timestep: ek.array[ek.float32],
    opt_disableflags: int,
    body_parentid: ek.array[ek.int32],
    body_rootid: ek.array[ek.int32],
    body_weldid: ek.array[ek.int32],
    body_dofnum: ek.array[ek.int32],
    body_dofadr: ek.array[ek.int32],
    body_invweight0: ek.array2d[ek.vec2],
    jnt_type: ek.array[ek.int32],
    jnt_dofadr: ek.array[ek.int32],
    dof_bodyid: ek.array[ek.int32],
    dof_jntid: ek.array[ek.int32],
    dof_parentid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    eq_obj1id: ek.array[ek.int32],
    eq_obj2id: ek.array[ek.int32],
    eq_objtype: ek.array[ek.int32],
    eq_solref: ek.array2d[ek.vec2],
    eq_solimp: ek.array2d[vec5],
    eq_data: ek.array2d[vec11],
    is_sparse: bool,
    body_isdofancestor: ek.array2d[ek.int32],
    eq_connect_adr: ek.array[ek.int32],
    # Data in:
    qvel_in: ek.array2d[ek.float32],
    eq_active_in: ek.array2d[bool],
    xpos_in: ek.array2d[ek.vec3],
    xmat_in: ek.array2d[ek.mat33],
    site_xpos_in: ek.array2d[ek.vec3],
    subtree_com_in: ek.array2d[ek.vec3],
    cdof_in: ek.array2d[ek.spatial_vector],
    cvel_in: ek.array2d[ek.spatial_vector],
    cdof_dot_in: ek.array2d[ek.spatial_vector],
    subtree_linvel_in: ek.array2d[ek.vec3],
    njmax_in: int,
    njmax_nnz_in: int,
    # Data out:
    ne_out: ek.array[ek.int32],
    nefc_out: ek.array[ek.int32],
    efc_type_out: ek.array2d[ek.int32],
    efc_id_out: ek.array2d[ek.int32],
    efc_J_rownnz_out: ek.array2d[ek.int32],
    efc_J_rowadr_out: ek.array2d[ek.int32],
    efc_J_colind_out: ek.array3d[ek.int32],
    efc_J_out: ek.array3d[ek.float32],
    efc_pos_out: ek.array2d[ek.float32],
    efc_margin_out: ek.array2d[ek.float32],
    efc_D_out: ek.array2d[ek.float32],
    efc_vel_out: ek.array2d[ek.float32],
    efc_aref_out: ek.array2d[ek.float32],
    efc_frictionloss_out: ek.array2d[ek.float32],
    # Out:
    efc_nnz_out: ek.array[ek.int32],
):
    """Calculates constraint rows for connect equality constraints."""
    worldid, eqconnectid = ek.tid()
    eqid = eq_connect_adr[eqconnectid]

    if not eq_active_in[worldid, eqid]:
        return

    ek.intrinsic.atomic_add(ne_out, worldid, 3)
    efcid = ek.intrinsic.atomic_add(nefc_out, worldid, 3)

    if efcid >= njmax_in - 3:
        return

    efcid0 = efcid + 0
    efcid1 = efcid + 1
    efcid2 = efcid + 2

    data = eq_data[worldid % eq_data.shape[0], eqid]
    anchor1 = ek.vec3(data[0], data[1], data[2])
    anchor2 = ek.vec3(data[3], data[4], data[5])

    obj1id = eq_obj1id[eqid]
    obj2id = eq_obj2id[eqid]

    body1 = 0
    body2 = 0
    pos1 = ek.vec3(0.0, 0.0, 0.0)
    pos2 = ek.vec3(0.0, 0.0, 0.0)

    if nsite > 0 and eq_objtype[eqid] == ObjType.SITE:
        body1 = site_bodyid[obj1id]
        body2 = site_bodyid[obj2id]
        pos1 = site_xpos_in[worldid, obj1id]
        pos2 = site_xpos_in[worldid, obj2id]
    else:
        body1 = obj1id
        body2 = obj2id
        pos1 = xpos_in[worldid, body1] + ek.math.mul(xmat_in[worldid, body1], anchor1)
        pos2 = xpos_in[worldid, body2] + ek.math.mul(xmat_in[worldid, body2], anchor2)

    # error is difference in global positions
    pos = pos1 - pos2

    # compute Jacobian difference (opposite of contact: 0 - 1)
    Jqvel = ek.vec3(0.0, 0.0, 0.0)
    Jdotv = ek.vec3(0.0, 0.0, 0.0)

    rowadr = 0
    sparseid = 0

    if is_sparse:
        # TODO(team): pre-compute number of non-zeros
        body1 = body_weldid[body1]
        body2 = body_weldid[body2]

        da1 = ek.int32(body_dofadr[body1] + body_dofnum[body1] - 1)
        da2 = ek.int32(body_dofadr[body2] + body_dofnum[body2] - 1)

        # count non-zeros
        pda1 = da1
        pda2 = da2
        rownnz = ek.int32(0)
        while pda1 >= 0 or pda2 >= 0:
            da = _max_int(pda1, pda2)
            if pda1 == da:
                pda1 = dof_parentid[pda1]
            if pda2 == da:
                pda2 = dof_parentid[pda2]
            rownnz += 1

        # get rowadr
        rowadr = ek.intrinsic.atomic_add(efc_nnz_out, worldid, 3 * rownnz)
        if rowadr + 3 * rownnz > njmax_nnz_in:
            return
        efc_J_rowadr_out[worldid, efcid0] = rowadr
        efc_J_rowadr_out[worldid, efcid1] = rowadr + rownnz
        efc_J_rowadr_out[worldid, efcid2] = rowadr + 2 * rownnz

        efc_J_rownnz_out[worldid, efcid0] = rownnz
        efc_J_rownnz_out[worldid, efcid1] = rownnz
        efc_J_rownnz_out[worldid, efcid2] = rownnz

        # compute J and colind
        nnz = ek.int32(0)
        while da1 >= 0 or da2 >= 0:
            da = _max_int(da1, da2)
            if da1 == da:
                da1 = dof_parentid[da1]
            if da2 == da:
                da2 = dof_parentid[da2]

            jacp1, _ = jac_dof(
                body_parentid,
                body_rootid,
                dof_bodyid,
                body_isdofancestor,
                subtree_com_in,
                cdof_in,
                pos1,
                body1,
                da,
                worldid,
            )
            jacp2, _ = jac_dof(
                body_parentid,
                body_rootid,
                dof_bodyid,
                body_isdofancestor,
                subtree_com_in,
                cdof_in,
                pos2,
                body2,
                da,
                worldid,
            )
            j1mj2 = jacp1 - jacp2

            jacp1_dot, _ = jac_dot_dof(
                body_parentid,
                body_rootid,
                jnt_type,
                jnt_dofadr,
                dof_bodyid,
                dof_jntid,
                body_isdofancestor,
                subtree_com_in,
                cdof_in,
                cvel_in,
                cdof_dot_in,
                pos1,
                body1,
                da,
                worldid,
            )
            jacp2_dot, _ = jac_dot_dof(
                body_parentid,
                body_rootid,
                jnt_type,
                jnt_dofadr,
                dof_bodyid,
                dof_jntid,
                body_isdofancestor,
                subtree_com_in,
                cdof_in,
                cvel_in,
                cdof_dot_in,
                pos2,
                body2,
                da,
                worldid,
            )
            j1mj2_dot = jacp1_dot - jacp2_dot

            sparseid0 = rowadr + nnz
            sparseid1 = rowadr + rownnz + nnz
            sparseid2 = rowadr + 2 * rownnz + nnz

            efc_J_colind_out[worldid, 0, sparseid0] = da
            efc_J_colind_out[worldid, 0, sparseid1] = da
            efc_J_colind_out[worldid, 0, sparseid2] = da

            efc_J_out[worldid, 0, sparseid0] = j1mj2[0]
            efc_J_out[worldid, 0, sparseid1] = j1mj2[1]
            efc_J_out[worldid, 0, sparseid2] = j1mj2[2]

            qvel = qvel_in[worldid, da]
            Jqvel += j1mj2 * qvel
            Jdotv += j1mj2_dot * qvel

            nnz += 1
    else:
        # TODO(team): dof tree traversal
        for dofid in range(nv):
            jacp1, _ = jac_dof(
                body_parentid,
                body_rootid,
                dof_bodyid,
                body_isdofancestor,
                subtree_com_in,
                cdof_in,
                pos1,
                body1,
                dofid,
                worldid,
            )
            jacp2, _ = jac_dof(
                body_parentid,
                body_rootid,
                dof_bodyid,
                body_isdofancestor,
                subtree_com_in,
                cdof_in,
                pos2,
                body2,
                dofid,
                worldid,
            )
            j1mj2 = jacp1 - jacp2

            jacp1_dot, _ = jac_dot_dof(
                body_parentid,
                body_rootid,
                jnt_type,
                jnt_dofadr,
                dof_bodyid,
                dof_jntid,
                body_isdofancestor,
                subtree_com_in,
                cdof_in,
                cvel_in,
                cdof_dot_in,
                pos1,
                body1,
                dofid,
                worldid,
            )
            jacp2_dot, _ = jac_dot_dof(
                body_parentid,
                body_rootid,
                jnt_type,
                jnt_dofadr,
                dof_bodyid,
                dof_jntid,
                body_isdofancestor,
                subtree_com_in,
                cdof_in,
                cvel_in,
                cdof_dot_in,
                pos2,
                body2,
                dofid,
                worldid,
            )
            j1mj2_dot = jacp1_dot - jacp2_dot

            efc_J_out[worldid, efcid0, dofid] = j1mj2[0]
            efc_J_out[worldid, efcid1, dofid] = j1mj2[1]
            efc_J_out[worldid, efcid2, dofid] = j1mj2[2]

            qvel = qvel_in[worldid, dofid]
            Jqvel += j1mj2 * qvel
            Jdotv += j1mj2_dot * qvel

    body_invweight0_id = worldid % body_invweight0.shape[0]
    invweight = body_invweight0[body_invweight0_id, body1][0] + body_invweight0[body_invweight0_id, body2][0]
    pos_imp = ek.math.length(pos)

    solref = eq_solref[worldid % eq_solref.shape[0], eqid]
    solimp = eq_solimp[worldid % eq_solimp.shape[0], eqid]
    timestep = opt_timestep[worldid % opt_timestep.shape[0]]

    for i in range(3):
        efcidi = efcid + i

        _efc_row(
            opt_disableflags,
            worldid,
            timestep,
            efcidi,
            pos[i],
            pos_imp,
            invweight,
            solref,
            solimp,
            0.0,
            Jqvel[i],
            0.0,
            ConstraintType.EQUALITY,
            eqid,
            efc_type_out,
            efc_id_out,
            efc_pos_out,
            efc_margin_out,
            efc_D_out,
            efc_vel_out,
            efc_aref_out,
            efc_frictionloss_out,
        )

        efc_aref_out[worldid, efcidi] -= Jdotv[i]


@ek.kernel
def _equality_joint(
    # Model:
    nv: int,
    opt_timestep: ek.array[ek.float32],
    opt_disableflags: int,
    qpos0: ek.array2d[ek.float32],
    jnt_qposadr: ek.array[ek.int32],
    jnt_dofadr: ek.array[ek.int32],
    dof_invweight0: ek.array2d[ek.float32],
    eq_obj1id: ek.array[ek.int32],
    eq_obj2id: ek.array[ek.int32],
    eq_solref: ek.array2d[ek.vec2],
    eq_solimp: ek.array2d[vec5],
    eq_data: ek.array2d[vec11],
    is_sparse: bool,
    eq_jnt_adr: ek.array[ek.int32],
    # Data in:
    qpos_in: ek.array2d[ek.float32],
    qvel_in: ek.array2d[ek.float32],
    eq_active_in: ek.array2d[bool],
    njmax_in: int,
    njmax_nnz_in: int,
    # Data out:
    ne_out: ek.array[ek.int32],
    nefc_out: ek.array[ek.int32],
    efc_type_out: ek.array2d[ek.int32],
    efc_id_out: ek.array2d[ek.int32],
    efc_J_rownnz_out: ek.array2d[ek.int32],
    efc_J_rowadr_out: ek.array2d[ek.int32],
    efc_J_colind_out: ek.array3d[ek.int32],
    efc_J_out: ek.array3d[ek.float32],
    efc_pos_out: ek.array2d[ek.float32],
    efc_margin_out: ek.array2d[ek.float32],
    efc_D_out: ek.array2d[ek.float32],
    efc_vel_out: ek.array2d[ek.float32],
    efc_aref_out: ek.array2d[ek.float32],
    efc_frictionloss_out: ek.array2d[ek.float32],
    # Out:
    efc_nnz_out: ek.array[ek.int32],
):
    worldid, eqjntid = ek.tid()
    eqid = eq_jnt_adr[eqjntid]

    if not eq_active_in[worldid, eqid]:
        return

    ek.intrinsic.atomic_add(ne_out, worldid, 1)
    efcid = ek.intrinsic.atomic_add(nefc_out, worldid, 1)

    if efcid >= njmax_in:
        return

    jntid_1 = eq_obj1id[eqid]
    jntid_2 = eq_obj2id[eqid]
    data = eq_data[worldid % eq_data.shape[0], eqid]
    dofadr1 = jnt_dofadr[jntid_1]
    qposadr1 = jnt_qposadr[jntid_1]
    qpos0_id = worldid % qpos0.shape[0]
    dof_invweight0_id = worldid % dof_invweight0.shape[0]

    rownnz = 0
    rowadr = 0
    sparseid = 0

    if is_sparse:
        if jntid_2 > -1:
            rownnz = 2
        else:
            rownnz = 1
        efc_J_rownnz_out[worldid, efcid] = rownnz
        rowadr = ek.intrinsic.atomic_add(efc_nnz_out, worldid, rownnz)
        if rowadr + rownnz > njmax_nnz_in:
            return
        efc_J_rowadr_out[worldid, efcid] = rowadr
        efc_J_colind_out[worldid, 0, rowadr] = dofadr1
        efc_J_out[worldid, 0, rowadr] = 1.0
    else:
        for i in range(nv):
            efc_J_out[worldid, efcid, i] = 0.0
        efc_J_out[worldid, efcid, dofadr1] = 1.0

    pos = 0.0
    Jqvel = 0.0
    invweight = 0.0

    if jntid_2 > -1:
        # Two joint constraint
        qposadr2 = jnt_qposadr[jntid_2]
        dofadr2 = jnt_dofadr[jntid_2]
        dif = qpos_in[worldid, qposadr2] - qpos0[qpos0_id, qposadr2]

        # Horner's method for polynomials
        rhs = data[0] + dif * (data[1] + dif * (data[2] + dif * (data[3] + dif * data[4])))
        deriv_2 = data[1] + dif * (2.0 * data[2] + dif * (3.0 * data[3] + dif * 4.0 * data[4]))

        pos = qpos_in[worldid, qposadr1] - qpos0[qpos0_id, qposadr1] - rhs
        Jqvel = qvel_in[worldid, dofadr1] - qvel_in[worldid, dofadr2] * deriv_2
        invweight = dof_invweight0[dof_invweight0_id, dofadr1] + dof_invweight0[dof_invweight0_id, dofadr2]

        if is_sparse:
            sparseid = rowadr + 1
            efc_J_colind_out[worldid, 0, sparseid] = dofadr2
            efc_J_out[worldid, 0, sparseid] = -deriv_2
        else:
            efc_J_out[worldid, efcid, dofadr2] = -deriv_2
    else:
        # Single joint constraint
        pos = qpos_in[worldid, qposadr1] - qpos0[qpos0_id, qposadr1] - data[0]
        Jqvel = qvel_in[worldid, dofadr1]
        invweight = dof_invweight0[dof_invweight0_id, dofadr1]

    # Update constraint parameters
    _efc_row(
        opt_disableflags,
        worldid,
        opt_timestep[worldid % opt_timestep.shape[0]],
        efcid,
        pos,
        pos,
        invweight,
        eq_solref[worldid % eq_solref.shape[0], eqid],
        eq_solimp[worldid % eq_solimp.shape[0], eqid],
        0.0,
        Jqvel,
        0.0,
        ConstraintType.EQUALITY,
        eqid,
        efc_type_out,
        efc_id_out,
        efc_pos_out,
        efc_margin_out,
        efc_D_out,
        efc_vel_out,
        efc_aref_out,
        efc_frictionloss_out,
    )


@ek.kernel
def _equality_tendon(
    # Model:
    nv: int,
    opt_timestep: ek.array[ek.float32],
    opt_disableflags: int,
    eq_obj1id: ek.array[ek.int32],
    eq_obj2id: ek.array[ek.int32],
    eq_solref: ek.array2d[ek.vec2],
    eq_solimp: ek.array2d[vec5],
    eq_data: ek.array2d[vec11],
    ten_J_rownnz: ek.array[ek.int32],
    ten_J_rowadr: ek.array[ek.int32],
    ten_J_colind: ek.array[ek.int32],
    tendon_length0: ek.array2d[ek.float32],
    tendon_invweight0: ek.array2d[ek.float32],
    is_sparse: bool,
    eq_ten_adr: ek.array[ek.int32],
    # Data in:
    qvel_in: ek.array2d[ek.float32],
    eq_active_in: ek.array2d[bool],
    ten_J_in: ek.array2d[ek.float32],
    ten_length_in: ek.array2d[ek.float32],
    njmax_in: int,
    njmax_nnz_in: int,
    # Data out:
    ne_out: ek.array[ek.int32],
    nefc_out: ek.array[ek.int32],
    efc_type_out: ek.array2d[ek.int32],
    efc_id_out: ek.array2d[ek.int32],
    efc_J_rownnz_out: ek.array2d[ek.int32],
    efc_J_rowadr_out: ek.array2d[ek.int32],
    efc_J_colind_out: ek.array3d[ek.int32],
    efc_J_out: ek.array3d[ek.float32],
    efc_pos_out: ek.array2d[ek.float32],
    efc_margin_out: ek.array2d[ek.float32],
    efc_D_out: ek.array2d[ek.float32],
    efc_vel_out: ek.array2d[ek.float32],
    efc_aref_out: ek.array2d[ek.float32],
    efc_frictionloss_out: ek.array2d[ek.float32],
    # Out:
    efc_nnz_out: ek.array[ek.int32],
):
    worldid, eqtenid = ek.tid()
    eqid = eq_ten_adr[eqtenid]

    if not eq_active_in[worldid, eqid]:
        return

    ek.intrinsic.atomic_add(ne_out, worldid, 1)
    efcid = ek.intrinsic.atomic_add(nefc_out, worldid, 1)

    if efcid >= njmax_in:
        return

    obj1id = eq_obj1id[eqid]
    obj2id = eq_obj2id[eqid]

    data = eq_data[worldid % eq_data.shape[0], eqid]
    solref = eq_solref[worldid % eq_solref.shape[0], eqid]
    solimp = eq_solimp[worldid % eq_solimp.shape[0], eqid]
    tendon_length0_id = worldid % tendon_length0.shape[0]
    tendon_invweight0_id = worldid % tendon_invweight0.shape[0]
    pos1 = ten_length_in[worldid, obj1id] - tendon_length0[tendon_length0_id, obj1id]

    pos = 0.0
    deriv = 0.0
    invweight = 0.0

    if obj2id > -1:
        invweight = tendon_invweight0[tendon_invweight0_id, obj1id] + tendon_invweight0[tendon_invweight0_id, obj2id]

        pos2 = ten_length_in[worldid, obj2id] - tendon_length0[tendon_length0_id, obj2id]

        dif = pos2
        dif2 = dif * dif
        dif3 = dif2 * dif
        dif4 = dif3 * dif

        pos = pos1 - (data[0] + data[1] * dif + data[2] * dif2 + data[3] * dif3 + data[4] * dif4)
        deriv = data[1] + 2.0 * data[2] * dif + 3.0 * data[3] * dif2 + 4.0 * data[4] * dif3
    else:
        invweight = tendon_invweight0[tendon_invweight0_id, obj1id]
        pos = pos1 - data[0]
        deriv = 0.0

    rownnz1 = ten_J_rownnz[obj1id]
    rowadr1 = ten_J_rowadr[obj1id]
    rownnz2 = 0
    rowadr2 = 0

    if deriv != 0.0:
        rownnz2 = ten_J_rownnz[obj2id]
        rowadr2 = ten_J_rowadr[obj2id]

    rowadr = 0
    sparseid = 0
    J = 0.0
    colind = 0

    if is_sparse:
        # TODO(team): pre-compute rownnz
        # count unique dofs
        p1 = ek.int32(0)
        p2 = ek.int32(0)
        rownnz = ek.int32(0)
        while p1 < rownnz1 or p2 < rownnz2:
            col1 = nv
            col2 = nv
            if p1 < rownnz1:
                col1 = ten_J_colind[rowadr1 + p1]
            if p2 < rownnz2:
                col2 = ten_J_colind[rowadr2 + p2]
            if col1 <= col2:
                p1 += 1
            if col2 <= col1:
                p2 += 1
            rownnz += 1

        rowadr = ek.intrinsic.atomic_add(efc_nnz_out, worldid, rownnz)
        if rowadr + rownnz > njmax_nnz_in:
            return
        efc_J_rowadr_out[worldid, efcid] = rowadr

    ptr1 = ek.int32(0)
    ptr2 = ek.int32(0)

    Jqvel = ek.float32(0.0)

    nnz = ek.int32(0)
    for i in range(nv):
        J1 = ek.float32(0.0)
        if ptr1 < rownnz1:
            sparseid1 = rowadr1 + ptr1
            if ten_J_colind[sparseid1] == i:
                J1 = ten_J_in[worldid, sparseid1]
                ptr1 += 1

        J = J1
        if deriv != 0.0:
            J2 = ek.float32(0.0)
            if ptr2 < rownnz2:
                sparseid2 = rowadr2 + ptr2
                if ten_J_colind[sparseid2] == i:
                    J2 = ten_J_in[worldid, sparseid2]
                    ptr2 += 1
            J += J2 * -deriv

        if is_sparse:
            if J != 0.0:
                sparseid = rowadr + nnz
                efc_J_colind_out[worldid, 0, sparseid] = i
                efc_J_out[worldid, 0, sparseid] = J
                nnz += 1
        else:
            efc_J_out[worldid, efcid, i] = J

        Jqvel += J * qvel_in[worldid, i]

    if is_sparse:
        efc_J_rownnz_out[worldid, efcid] = nnz

    _efc_row(
        opt_disableflags,
        worldid,
        opt_timestep[worldid % opt_timestep.shape[0]],
        efcid,
        pos,
        pos,
        invweight,
        solref,
        solimp,
        0.0,
        Jqvel,
        0.0,
        ConstraintType.EQUALITY,
        eqid,
        efc_type_out,
        efc_id_out,
        efc_pos_out,
        efc_margin_out,
        efc_D_out,
        efc_vel_out,
        efc_aref_out,
        efc_frictionloss_out,
    )


@cache_kernel
def _equality_flex(is_sparse: bool):
    _is_sparse = bool(is_sparse)

    @ek.kernel
    def _equality_flex_kernel(
        # Model:
        nv: int,
        opt_timestep: ek.array[ek.float32],
        opt_disableflags: int,
        flex_edgeadr: ek.array[ek.int32],
        flex_edgenum: ek.array[ek.int32],
        flexedge_length0: ek.array[ek.float32],
        flexedge_invweight0: ek.array[ek.float32],
        flexedge_J_rownnz: ek.array[ek.int32],
        flexedge_J_rowadr: ek.array[ek.int32],
        flexedge_J_colind: ek.array[ek.int32],
        eq_obj1id: ek.array[ek.int32],
        eq_solref: ek.array2d[ek.vec2],
        eq_solimp: ek.array2d[vec5],
        eq_flex_adr: ek.array[ek.int32],
        # Data in:
        qvel_in: ek.array2d[ek.float32],
        eq_active_in: ek.array2d[bool],
        flexedge_J_in: ek.array2d[ek.float32],
        flexedge_length_in: ek.array2d[ek.float32],
        njmax_in: int,
        njmax_nnz_in: int,
        # Data out:
        ne_out: ek.array[ek.int32],
        nefc_out: ek.array[ek.int32],
        efc_type_out: ek.array2d[ek.int32],
        efc_id_out: ek.array2d[ek.int32],
        efc_J_rownnz_out: ek.array2d[ek.int32],
        efc_J_rowadr_out: ek.array2d[ek.int32],
        efc_J_colind_out: ek.array3d[ek.int32],
        efc_J_out: ek.array3d[ek.float32],
        efc_pos_out: ek.array2d[ek.float32],
        efc_margin_out: ek.array2d[ek.float32],
        efc_D_out: ek.array2d[ek.float32],
        efc_vel_out: ek.array2d[ek.float32],
        efc_aref_out: ek.array2d[ek.float32],
        efc_frictionloss_out: ek.array2d[ek.float32],
        # Out:
        efc_nnz_out: ek.array[ek.int32],
    ):
        worldid, eqflexid, edgeid = ek.tid()
        eqid = eq_flex_adr[eqflexid]

        if not eq_active_in[worldid, eqid]:
            return

        flexid = eq_obj1id[eqid]
        if edgeid < flex_edgeadr[flexid] or edgeid >= flex_edgeadr[flexid] + flex_edgenum[flexid]:
            return

        ek.intrinsic.atomic_add(ne_out, worldid, 1)
        efcid = ek.intrinsic.atomic_add(nefc_out, worldid, 1)

        if efcid >= njmax_in:
            return

        pos = flexedge_length_in[worldid, edgeid] - flexedge_length0[edgeid]
        solref = eq_solref[worldid % eq_solref.shape[0], eqid]
        solimp = eq_solimp[worldid % eq_solimp.shape[0], eqid]

        Jqvel = ek.float32(0.0)
        J = 0.0
        colind = 0
        flex_sparseid = 0
        efc_rowadr = 0
        efc_sparseid = 0

        rownnz = flexedge_J_rownnz[edgeid]
        flex_rowadr = flexedge_J_rowadr[edgeid]

        if ek.static(_is_sparse):
            efc_J_rownnz_out[worldid, efcid] = rownnz
            efc_rowadr = ek.intrinsic.atomic_add(efc_nnz_out, worldid, rownnz)
            if efc_rowadr + rownnz > njmax_nnz_in:
                return
            efc_J_rowadr_out[worldid, efcid] = efc_rowadr
            for i in range(rownnz):
                flex_sparseid = flex_rowadr + i
                efc_sparseid = efc_rowadr + i
                colind = flexedge_J_colind[flex_sparseid]
                J = flexedge_J_in[worldid, flex_sparseid]
                efc_J_colind_out[worldid, 0, efc_sparseid] = colind
                efc_J_out[worldid, 0, efc_sparseid] = J
                Jqvel += J * qvel_in[worldid, colind]
        else:
            for i in range(nv):
                efc_J_out[worldid, efcid, i] = 0.0
            for i in range(rownnz):
                flex_sparseid = flex_rowadr + i
                colind = flexedge_J_colind[flex_sparseid]
                J = flexedge_J_in[worldid, flex_sparseid]
                efc_J_out[worldid, efcid, colind] = J
                Jqvel += J * qvel_in[worldid, colind]

        _efc_row(
            opt_disableflags,
            worldid,
            opt_timestep[worldid % opt_timestep.shape[0]],
            efcid,
            pos,
            pos,
            flexedge_invweight0[edgeid],
            solref,
            solimp,
            0.0,
            Jqvel,
            0.0,
            ConstraintType.EQUALITY,
            eqid,
            efc_type_out,
            efc_id_out,
            efc_pos_out,
            efc_margin_out,
            efc_D_out,
            efc_vel_out,
            efc_aref_out,
            efc_frictionloss_out,
        )

    return _equality_flex_kernel


@ek.kernel
def _equality_weld(
    # Model:
    nv: int,
    nsite: int,
    opt_timestep: ek.array[ek.float32],
    opt_disableflags: int,
    body_parentid: ek.array[ek.int32],
    body_rootid: ek.array[ek.int32],
    body_weldid: ek.array[ek.int32],
    body_dofnum: ek.array[ek.int32],
    body_dofadr: ek.array[ek.int32],
    body_invweight0: ek.array2d[ek.vec2],
    jnt_type: ek.array[ek.int32],
    jnt_dofadr: ek.array[ek.int32],
    dof_bodyid: ek.array[ek.int32],
    dof_jntid: ek.array[ek.int32],
    dof_parentid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    site_quat: ek.array2d[ek.quat],
    eq_obj1id: ek.array[ek.int32],
    eq_obj2id: ek.array[ek.int32],
    eq_objtype: ek.array[ek.int32],
    eq_solref: ek.array2d[ek.vec2],
    eq_solimp: ek.array2d[vec5],
    eq_data: ek.array2d[vec11],
    is_sparse: bool,
    body_isdofancestor: ek.array2d[ek.int32],
    eq_wld_adr: ek.array[ek.int32],
    # Data in:
    qvel_in: ek.array2d[ek.float32],
    eq_active_in: ek.array2d[bool],
    xpos_in: ek.array2d[ek.vec3],
    xquat_in: ek.array2d[ek.quat],
    xmat_in: ek.array2d[ek.mat33],
    site_xpos_in: ek.array2d[ek.vec3],
    subtree_com_in: ek.array2d[ek.vec3],
    cdof_in: ek.array2d[ek.spatial_vector],
    cvel_in: ek.array2d[ek.spatial_vector],
    cdof_dot_in: ek.array2d[ek.spatial_vector],
    subtree_linvel_in: ek.array2d[ek.vec3],
    njmax_in: int,
    njmax_nnz_in: int,
    # Data out:
    ne_out: ek.array[ek.int32],
    nefc_out: ek.array[ek.int32],
    efc_type_out: ek.array2d[ek.int32],
    efc_id_out: ek.array2d[ek.int32],
    efc_J_rownnz_out: ek.array2d[ek.int32],
    efc_J_rowadr_out: ek.array2d[ek.int32],
    efc_J_colind_out: ek.array3d[ek.int32],
    efc_J_out: ek.array3d[ek.float32],
    efc_pos_out: ek.array2d[ek.float32],
    efc_margin_out: ek.array2d[ek.float32],
    efc_D_out: ek.array2d[ek.float32],
    efc_vel_out: ek.array2d[ek.float32],
    efc_aref_out: ek.array2d[ek.float32],
    efc_frictionloss_out: ek.array2d[ek.float32],
    # Out:
    efc_nnz_out: ek.array[ek.int32],
):
    worldid, eqweldid = ek.tid()
    eqid = eq_wld_adr[eqweldid]

    if not eq_active_in[worldid, eqid]:
        return

    ek.intrinsic.atomic_add(ne_out, worldid, 6)
    efcid = ek.intrinsic.atomic_add(nefc_out, worldid, 6)

    if efcid >= njmax_in - 6:
        return

    efcid0 = efcid + 0
    efcid1 = efcid + 1
    efcid2 = efcid + 2
    efcid3 = efcid + 3
    efcid4 = efcid + 4
    efcid5 = efcid + 5

    is_site = eq_objtype[eqid] == ObjType.SITE and nsite > 0

    obj1id = eq_obj1id[eqid]
    obj2id = eq_obj2id[eqid]

    data = eq_data[worldid % eq_data.shape[0], eqid]
    anchor1 = ek.vec3(data[0], data[1], data[2])
    anchor2 = ek.vec3(data[3], data[4], data[5])
    relpose = ek.quat(data[6], data[7], data[8], data[9])
    torquescale = data[10]

    body1 = 0
    body2 = 0
    pos1 = ek.vec3(0.0, 0.0, 0.0)
    pos2 = ek.vec3(0.0, 0.0, 0.0)
    quat = ek.quat(1.0, 0.0, 0.0, 0.0)
    quat1 = ek.quat(1.0, 0.0, 0.0, 0.0)
    site_quat_id = 0
    qdot0r = ek.quat(1.0, 0.0, 0.0, 0.0)
    qdot1 = ek.quat(1.0, 0.0, 0.0, 0.0)
    negqdot1 = ek.quat(1.0, 0.0, 0.0, 0.0)
    negq1 = ek.quat(1.0, 0.0, 0.0, 0.0)

    if is_site:
        body1 = site_bodyid[obj1id]
        body2 = site_bodyid[obj2id]
        pos1 = site_xpos_in[worldid, obj1id]
        pos2 = site_xpos_in[worldid, obj2id]

        site_quat_id = worldid % site_quat.shape[0]
        quat = _mul_quat(xquat_in[worldid, body1], site_quat[site_quat_id, obj1id])
        quat1 = _quat_inv(_mul_quat(xquat_in[worldid, body2], site_quat[site_quat_id, obj2id]))

    else:
        body1 = obj1id
        body2 = obj2id
        pos1 = xpos_in[worldid, body1] + ek.math.mul(xmat_in[worldid, body1], anchor2)
        pos2 = xpos_in[worldid, body2] + ek.math.mul(xmat_in[worldid, body2], anchor1)

        quat = _mul_quat(xquat_in[worldid, body1], relpose)
        quat1 = _quat_inv(xquat_in[worldid, body2])

        # quat1 = _quat_inv(xquat_in[worldid, body2])
        q2 = xquat_in[worldid, body2]
        quat1 = ek.quat(q2[0], -q2[1], -q2[2], -q2[3])

    # compute rotational Jdotv helper quaternions
    omega1 = ek.math.spatial_top(cvel_in[worldid, body1])
    omega2 = ek.math.spatial_top(cvel_in[worldid, body2])
    domega = omega1 - omega2

    omega1_q = ek.quat(0.0, omega1[0], omega1[1], omega1[2])
    omega2_q = ek.quat(0.0, omega2[0], omega2[1], omega2[2])
    domega_q = ek.quat(0.0, domega[0], domega[1], domega[2])

    if is_site:
        qdot0r = _mul_quat(omega1_q, quat) * 0.5
        qfull1 = _mul_quat(xquat_in[worldid, body2], site_quat[site_quat_id, obj2id])
        qdot1 = _mul_quat(omega2_q, qfull1) * 0.5

        negqdot1 = ek.quat(-qdot1[0], -qdot1[1], -qdot1[2], -qdot1[3])
        negq1 = ek.quat(qfull1[0], -qfull1[1], -qfull1[2], -qfull1[3])

    else:
        # qdot0 = _mul_quat(xquat_in[worldid, body1], omega1_q) * 0.5
        u7 = xquat_in[worldid, body1]
        qdot0 = _mul_quat(omega1_q, xquat_in[worldid, body1]) * 0.5
        qdot0r = _mul_quat(qdot0, relpose)
        q1_non_site = xquat_in[worldid, body2]
        qdot1 = _mul_quat(omega2_q, q1_non_site) * 0.5

        negqdot1 = ek.quat(-qdot1[0], -qdot1[1], -qdot1[2], -qdot1[3])
        negq1 = ek.quat(q1_non_site[0], -q1_non_site[1], -q1_non_site[2], -q1_non_site[3])

    # compute Jacobian difference (opposite of contact: 0 - 1)
    Jqvelp = ek.vec3(0.0, 0.0, 0.0)
    Jqvelr = ek.vec3(0.0, 0.0, 0.0)
    Jdotv_p = ek.vec3(0.0, 0.0, 0.0)
    Jdotv_r0 = ek.vec3(0.0, 0.0, 0.0)

    rowadr = 0
    sparseid = 0

    if is_sparse:
        # TODO(team): pre-compute number of non-zeros
        body1 = body_weldid[body1]
        body2 = body_weldid[body2]

        da1 = ek.int32(body_dofadr[body1] + body_dofnum[body1] - 1)
        da2 = ek.int32(body_dofadr[body2] + body_dofnum[body2] - 1)

        # count non-zeros
        pda1 = da1
        pda2 = da2
        rownnz = ek.int32(0)
        while pda1 >= 0 or pda2 >= 0:
            da = _max_int(pda1, pda2)
            if pda1 == da:
                pda1 = dof_parentid[da]
            if pda2 == da:
                pda2 = dof_parentid[da]
            rownnz += 1

        # get rowadr
        rowadr = ek.intrinsic.atomic_add(efc_nnz_out, worldid, 6 * rownnz)
        if rowadr + 6 * rownnz > njmax_nnz_in:
            return
        efc_J_rowadr_out[worldid, efcid0] = rowadr
        efc_J_rowadr_out[worldid, efcid1] = rowadr + rownnz
        efc_J_rowadr_out[worldid, efcid2] = rowadr + 2 * rownnz
        efc_J_rowadr_out[worldid, efcid3] = rowadr + 3 * rownnz
        efc_J_rowadr_out[worldid, efcid4] = rowadr + 4 * rownnz
        efc_J_rowadr_out[worldid, efcid5] = rowadr + 5 * rownnz

        efc_J_rownnz_out[worldid, efcid0] = rownnz
        efc_J_rownnz_out[worldid, efcid1] = rownnz
        efc_J_rownnz_out[worldid, efcid2] = rownnz
        efc_J_rownnz_out[worldid, efcid3] = rownnz
        efc_J_rownnz_out[worldid, efcid4] = rownnz
        efc_J_rownnz_out[worldid, efcid5] = rownnz

        # compute J and colind
        nnz = ek.int32(0)
        while da1 >= 0 or da2 >= 0:
            da = _max_int(da1, da2)
            if da1 == da:
                da1 = dof_parentid[da]
            if da2 == da:
                da2 = dof_parentid[da]

            jacp1, jacr1 = jac_dof(
                body_parentid,
                body_rootid,
                dof_bodyid,
                body_isdofancestor,
                subtree_com_in,
                cdof_in,
                pos1,
                body1,
                da,
                worldid,
            )
            jacp2, jacr2 = jac_dof(
                body_parentid,
                body_rootid,
                dof_bodyid,
                body_isdofancestor,
                subtree_com_in,
                cdof_in,
                pos2,
                body2,
                da,
                worldid,
            )

            jacdifp = jacp1 - jacp2

            jacdifr = (jacr1 - jacr2) * torquescale
            jacdifrq = _mul_quat(_quat_mul_axis(quat1, jacdifr), quat)
            jacdifr = 0.5 * ek.vec3(jacdifrq[1], jacdifrq[2], jacdifrq[3])

            jacp1_dot, jacr1_dot = jac_dot_dof(
                body_parentid,
                body_rootid,
                jnt_type,
                jnt_dofadr,
                dof_bodyid,
                dof_jntid,
                body_isdofancestor,
                subtree_com_in,
                cdof_in,
                cvel_in,
                cdof_dot_in,
                pos1,
                body1,
                da,
                worldid,
            )
            jacp2_dot, jacr2_dot = jac_dot_dof(
                body_parentid,
                body_rootid,
                jnt_type,
                jnt_dofadr,
                dof_bodyid,
                dof_jntid,
                body_isdofancestor,
                subtree_com_in,
                cdof_in,
                cvel_in,
                cdof_dot_in,
                pos2,
                body2,
                da,
                worldid,
            )

            jacdifp_dot = jacp1_dot - jacp2_dot
            jacdifr_dot = jacr1_dot - jacr2_dot

            sparseid0 = rowadr + nnz
            sparseid1 = rowadr + rownnz + nnz
            sparseid2 = rowadr + 2 * rownnz + nnz
            sparseid3 = rowadr + 3 * rownnz + nnz
            sparseid4 = rowadr + 4 * rownnz + nnz
            sparseid5 = rowadr + 5 * rownnz + nnz

            efc_J_colind_out[worldid, 0, sparseid0] = da
            efc_J_colind_out[worldid, 0, sparseid1] = da
            efc_J_colind_out[worldid, 0, sparseid2] = da
            efc_J_colind_out[worldid, 0, sparseid3] = da
            efc_J_colind_out[worldid, 0, sparseid4] = da
            efc_J_colind_out[worldid, 0, sparseid5] = da

            efc_J_out[worldid, 0, sparseid0] = jacdifp[0]
            efc_J_out[worldid, 0, sparseid1] = jacdifp[1]
            efc_J_out[worldid, 0, sparseid2] = jacdifp[2]
            efc_J_out[worldid, 0, sparseid3] = jacdifr[0]
            efc_J_out[worldid, 0, sparseid4] = jacdifr[1]
            efc_J_out[worldid, 0, sparseid5] = jacdifr[2]

            Jqvelp += jacdifp * qvel_in[worldid, da]
            Jqvelr += jacdifr * qvel_in[worldid, da]
            Jdotv_p += jacdifp_dot * qvel_in[worldid, da]
            Jdotv_r0 += jacdifr_dot * qvel_in[worldid, da]

            nnz += 1
    else:
        for dofid in range(nv):
            jacp1, jacr1 = jac_dof(
                body_parentid,
                body_rootid,
                dof_bodyid,
                body_isdofancestor,
                subtree_com_in,
                cdof_in,
                pos1,
                body1,
                dofid,
                worldid,
            )
            jacp2, jacr2 = jac_dof(
                body_parentid,
                body_rootid,
                dof_bodyid,
                body_isdofancestor,
                subtree_com_in,
                cdof_in,
                pos2,
                body2,
                dofid,
                worldid,
            )

            jacdifp = jacp1 - jacp2

            efc_J_out[worldid, efcid0, dofid] = jacdifp[0]
            efc_J_out[worldid, efcid1, dofid] = jacdifp[1]
            efc_J_out[worldid, efcid2, dofid] = jacdifp[2]

            jacdifr = (jacr1 - jacr2) * torquescale
            jacdifrq = _mul_quat(_quat_mul_axis(quat1, jacdifr), quat)
            jacdifr = 0.5 * ek.vec3(jacdifrq[1], jacdifrq[2], jacdifrq[3])

            jacp1_dot, jacr1_dot = jac_dot_dof(
                body_parentid,
                body_rootid,
                jnt_type,
                jnt_dofadr,
                dof_bodyid,
                dof_jntid,
                body_isdofancestor,
                subtree_com_in,
                cdof_in,
                cvel_in,
                cdof_dot_in,
                pos1,
                body1,
                dofid,
                worldid,
            )
            jacp2_dot, jacr2_dot = jac_dot_dof(
                body_parentid,
                body_rootid,
                jnt_type,
                jnt_dofadr,
                dof_bodyid,
                dof_jntid,
                body_isdofancestor,
                subtree_com_in,
                cdof_in,
                cvel_in,
                cdof_dot_in,
                pos2,
                body2,
                dofid,
                worldid,
            )

            jacdifp_dot = jacp1_dot - jacp2_dot
            jacdifr_dot = jacr1_dot - jacr2_dot

            efc_J_out[worldid, efcid3, dofid] = jacdifr[0]
            efc_J_out[worldid, efcid4, dofid] = jacdifr[1]
            efc_J_out[worldid, efcid5, dofid] = jacdifr[2]

            Jqvelp += jacdifp * qvel_in[worldid, dofid]
            Jqvelr += jacdifr * qvel_in[worldid, dofid]
            Jdotv_p += jacdifp_dot * qvel_in[worldid, dofid]
            Jdotv_r0 += jacdifr_dot * qvel_in[worldid, dofid]

    # error is difference in global position and orientation
    cpos = pos1 - pos2

    crotq = _mul_quat(quat1, quat)  # copy axis components
    crot = ek.vec3(crotq[1], crotq[2], crotq[3]) * torquescale

    body_invweight0_id = worldid % body_invweight0.shape[0]
    invweight_t = body_invweight0[body_invweight0_id, body1][0] + body_invweight0[body_invweight0_id, body2][0]

    pos_imp = ek.math.sqrt(ek.math.length_sq(cpos) + ek.math.length_sq(crot))

    solref = eq_solref[worldid % eq_solref.shape[0], eqid]
    solimp = eq_solimp[worldid % eq_solimp.shape[0], eqid]

    timestep = opt_timestep[worldid % opt_timestep.shape[0]]

    djrdv_q = ek.quat(0.0, Jdotv_r0[0], Jdotv_r0[1], Jdotv_r0[2])

    # Term 1: negqdot1 * domega * q0r
    t1a = _mul_quat(negqdot1, domega_q)
    t1 = _mul_quat(t1a, quat)

    # Term 2: negq1 * djrdv * q0r
    t2a = _mul_quat(negq1, djrdv_q)
    t2 = _mul_quat(t2a, quat)

    # Term 3: negq1 * domega * qdot0r
    t3a = _mul_quat(negq1, domega_q)
    t3 = _mul_quat(t3a, qdot0r)

    Jdotv_r = ek.vec3(t1[1] + t2[1] + t3[1], t1[2] + t2[2] + t3[2], t1[3] + t2[3] + t3[3]) * 0.5 * torquescale

    for i in range(3):
        _efc_row(
            opt_disableflags,
            worldid,
            timestep,
            efcid + i,
            cpos[i],
            pos_imp,
            invweight_t,
            solref,
            solimp,
            0.0,
            Jqvelp[i],
            0.0,
            ConstraintType.EQUALITY,
            eqid,
            efc_type_out,
            efc_id_out,
            efc_pos_out,
            efc_margin_out,
            efc_D_out,
            efc_vel_out,
            efc_aref_out,
            efc_frictionloss_out,
        )

        efc_aref_out[worldid, efcid + i] -= Jdotv_p[i]

    invweight_r = body_invweight0[body_invweight0_id, body1][1] + body_invweight0[body_invweight0_id, body2][1]

    for i in range(3):
        _efc_row(
            opt_disableflags,
            worldid,
            timestep,
            efcid + 3 + i,
            crot[i],
            pos_imp,
            invweight_r,
            solref,
            solimp,
            0.0,
            Jqvelr[i],
            0.0,
            ConstraintType.EQUALITY,
            eqid,
            efc_type_out,
            efc_id_out,
            efc_pos_out,
            efc_margin_out,
            efc_D_out,
            efc_vel_out,
            efc_aref_out,
            efc_frictionloss_out,
        )

        efc_aref_out[worldid, efcid + 3 + i] -= Jdotv_r[i]


@ek.kernel
def _friction_dof(
    # Model:
    nv: int,
    opt_timestep: ek.array[ek.float32],
    opt_disableflags: int,
    dof_solref: ek.array2d[ek.vec2],
    dof_solimp: ek.array2d[vec5],
    dof_frictionloss: ek.array2d[ek.float32],
    dof_invweight0: ek.array2d[ek.float32],
    is_sparse: bool,
    # Data in:
    qvel_in: ek.array2d[ek.float32],
    njmax_in: int,
    njmax_nnz_in: int,
    # Data out:
    nf_out: ek.array[ek.int32],
    nefc_out: ek.array[ek.int32],
    efc_type_out: ek.array2d[ek.int32],
    efc_id_out: ek.array2d[ek.int32],
    efc_J_rownnz_out: ek.array2d[ek.int32],
    efc_J_rowadr_out: ek.array2d[ek.int32],
    efc_J_colind_out: ek.array3d[ek.int32],
    efc_J_out: ek.array3d[ek.float32],
    efc_pos_out: ek.array2d[ek.float32],
    efc_margin_out: ek.array2d[ek.float32],
    efc_D_out: ek.array2d[ek.float32],
    efc_vel_out: ek.array2d[ek.float32],
    efc_aref_out: ek.array2d[ek.float32],
    efc_frictionloss_out: ek.array2d[ek.float32],
    # Out:
    efc_nnz_out: ek.array[ek.int32],
):
    worldid, dofid = ek.tid()

    dof_frictionloss_id = worldid % dof_frictionloss.shape[0]

    if dof_frictionloss[dof_frictionloss_id, dofid] <= 0.0:
        return

    ek.intrinsic.atomic_add(nf_out, worldid, 1)
    efcid = ek.intrinsic.atomic_add(nefc_out, worldid, 1)

    if efcid >= njmax_in:
        return

    if is_sparse:
        efc_J_rownnz_out[worldid, efcid] = 1
        rowadr = ek.intrinsic.atomic_add(efc_nnz_out, worldid, 1)
        if rowadr + 1 > njmax_nnz_in:
            return
        efc_J_rowadr_out[worldid, efcid] = rowadr
        efc_J_colind_out[worldid, 0, rowadr] = dofid
        efc_J_out[worldid, 0, rowadr] = 1.0
    else:
        for i in range(nv):
            efc_J_out[worldid, efcid, i] = 0.0
        efc_J_out[worldid, efcid, dofid] = 1.0

    Jqvel = qvel_in[worldid, dofid]

    dof_invweight0_id = worldid % dof_invweight0.shape[0]
    dof_solref_id = worldid % dof_solref.shape[0]
    dof_solimp_id = worldid % dof_solimp.shape[0]
    _efc_row(
        opt_disableflags,
        worldid,
        opt_timestep[worldid % opt_timestep.shape[0]],
        efcid,
        0.0,
        0.0,
        dof_invweight0[dof_invweight0_id, dofid],
        dof_solref[dof_solref_id, dofid],
        dof_solimp[dof_solimp_id, dofid],
        0.0,
        Jqvel,
        dof_frictionloss[dof_frictionloss_id, dofid],
        ConstraintType.FRICTION_DOF,
        dofid,
        efc_type_out,
        efc_id_out,
        efc_pos_out,
        efc_margin_out,
        efc_D_out,
        efc_vel_out,
        efc_aref_out,
        efc_frictionloss_out,
    )


@ek.kernel
def _friction_tendon(
    # Model:
    nv: int,
    opt_timestep: ek.array[ek.float32],
    opt_disableflags: int,
    ten_J_rownnz: ek.array[ek.int32],
    ten_J_rowadr: ek.array[ek.int32],
    ten_J_colind: ek.array[ek.int32],
    tendon_solref_fri: ek.array2d[ek.vec2],
    tendon_solimp_fri: ek.array2d[vec5],
    tendon_frictionloss: ek.array2d[ek.float32],
    tendon_invweight0: ek.array2d[ek.float32],
    is_sparse: bool,
    # Data in:
    qvel_in: ek.array2d[ek.float32],
    ten_J_in: ek.array2d[ek.float32],
    njmax_in: int,
    njmax_nnz_in: int,
    # Data out:
    nf_out: ek.array[ek.int32],
    nefc_out: ek.array[ek.int32],
    efc_type_out: ek.array2d[ek.int32],
    efc_id_out: ek.array2d[ek.int32],
    efc_J_rownnz_out: ek.array2d[ek.int32],
    efc_J_rowadr_out: ek.array2d[ek.int32],
    efc_J_colind_out: ek.array3d[ek.int32],
    efc_J_out: ek.array3d[ek.float32],
    efc_pos_out: ek.array2d[ek.float32],
    efc_margin_out: ek.array2d[ek.float32],
    efc_D_out: ek.array2d[ek.float32],
    efc_vel_out: ek.array2d[ek.float32],
    efc_aref_out: ek.array2d[ek.float32],
    efc_frictionloss_out: ek.array2d[ek.float32],
    # Out:
    efc_nnz_out: ek.array[ek.int32],
):
    worldid, tenid = ek.tid()

    tendon_frictionloss_id = worldid % tendon_frictionloss.shape[0]

    frictionloss = tendon_frictionloss[tendon_frictionloss_id, tenid]
    if frictionloss <= 0.0:
        return

    ek.intrinsic.atomic_add(nf_out, worldid, 1)
    efcid = ek.intrinsic.atomic_add(nefc_out, worldid, 1)

    if efcid >= njmax_in:
        return

    Jqvel = ek.float32(0.0)

    rownnz_tenJ = ten_J_rownnz[tenid]
    rowadr_tenJ = ten_J_rowadr[tenid]
    rowadr_efc = 0
    colind = 0
    J = 0.0
    sparseid_ten = 0
    sparseid_efc = 0
    nnz = 0

    if is_sparse:
        efc_J_rownnz_out[worldid, efcid] = rownnz_tenJ
        rowadr_efc = ek.intrinsic.atomic_add(efc_nnz_out, worldid, rownnz_tenJ)
        if rowadr_efc + rownnz_tenJ > njmax_nnz_in:
            return
        efc_J_rowadr_out[worldid, efcid] = rowadr_efc

        for i in range(rownnz_tenJ):
            sparseid_ten = rowadr_tenJ + i
            sparseid_efc = rowadr_efc + i
            colind = ten_J_colind[sparseid_ten]
            J = ten_J_in[worldid, sparseid_ten]
            efc_J_colind_out[worldid, 0, sparseid_efc] = colind
            efc_J_out[worldid, 0, sparseid_efc] = J
            Jqvel += J * qvel_in[worldid, colind]
    else:
        nnz = ek.int32(0)
        colind = ten_J_colind[rowadr_tenJ]
        for i in range(nv):
            if nnz < rownnz_tenJ and i == colind:
                J = ten_J_in[worldid, rowadr_tenJ + nnz]
                efc_J_out[worldid, efcid, i] = J
                Jqvel += J * qvel_in[worldid, i]
                nnz += 1
                if nnz < rownnz_tenJ:
                    colind = ten_J_colind[rowadr_tenJ + nnz]
            else:
                efc_J_out[worldid, efcid, i] = 0.0

    tendon_invweight0_id = worldid % tendon_invweight0.shape[0]
    tendon_solref_fri_id = worldid % tendon_solref_fri.shape[0]
    tendon_solimp_fri_id = worldid % tendon_solimp_fri.shape[0]
    _efc_row(
        opt_disableflags,
        worldid,
        opt_timestep[worldid % opt_timestep.shape[0]],
        efcid,
        0.0,
        0.0,
        tendon_invweight0[tendon_invweight0_id, tenid],
        tendon_solref_fri[tendon_solref_fri_id, tenid],
        tendon_solimp_fri[tendon_solimp_fri_id, tenid],
        0.0,
        Jqvel,
        frictionloss,
        ConstraintType.FRICTION_TENDON,
        tenid,
        efc_type_out,
        efc_id_out,
        efc_pos_out,
        efc_margin_out,
        efc_D_out,
        efc_vel_out,
        efc_aref_out,
        efc_frictionloss_out,
    )


@ek.kernel
def _limit_slide_hinge(
    # Model:
    nv: int,
    opt_timestep: ek.array[ek.float32],
    opt_disableflags: int,
    jnt_qposadr: ek.array[ek.int32],
    jnt_dofadr: ek.array[ek.int32],
    jnt_solref: ek.array2d[ek.vec2],
    jnt_solimp: ek.array2d[vec5],
    jnt_range: ek.array2d[ek.vec2],
    jnt_margin: ek.array2d[ek.float32],
    dof_invweight0: ek.array2d[ek.float32],
    is_sparse: bool,
    jnt_limited_slide_hinge_adr: ek.array[ek.int32],
    # Data in:
    qpos_in: ek.array2d[ek.float32],
    qvel_in: ek.array2d[ek.float32],
    njmax_in: int,
    njmax_nnz_in: int,
    # Data out:
    nl_out: ek.array[ek.int32],
    nefc_out: ek.array[ek.int32],
    efc_type_out: ek.array2d[ek.int32],
    efc_id_out: ek.array2d[ek.int32],
    efc_J_rownnz_out: ek.array2d[ek.int32],
    efc_J_rowadr_out: ek.array2d[ek.int32],
    efc_J_colind_out: ek.array3d[ek.int32],
    efc_J_out: ek.array3d[ek.float32],
    efc_pos_out: ek.array2d[ek.float32],
    efc_margin_out: ek.array2d[ek.float32],
    efc_D_out: ek.array2d[ek.float32],
    efc_vel_out: ek.array2d[ek.float32],
    efc_aref_out: ek.array2d[ek.float32],
    efc_frictionloss_out: ek.array2d[ek.float32],
    # Out:
    efc_nnz_out: ek.array[ek.int32],
):
    worldid, jntlimitedid = ek.tid()
    jntid = jnt_limited_slide_hinge_adr[jntlimitedid]
    jnt_range_id = worldid % jnt_range.shape[0]
    jntrange = jnt_range[jnt_range_id, jntid]

    qpos = qpos_in[worldid, jnt_qposadr[jntid]]
    jnt_margin_id = worldid % jnt_margin.shape[0]
    jntmargin = jnt_margin[jnt_margin_id, jntid]
    dist_min = qpos - jntrange[0]
    dist_max = jntrange[1] - qpos
    pos = ek.math.min(dist_min, dist_max) - jntmargin
    active = pos < 0

    if active:
        ek.intrinsic.atomic_add(nl_out, worldid, 1)
        efcid = ek.intrinsic.atomic_add(nefc_out, worldid, 1)

        if efcid >= njmax_in:
            return

        dofadr = jnt_dofadr[jntid]

        J = _bool_to_float(dist_min < dist_max) * 2.0 - 1.0

        if is_sparse:
            efc_J_rownnz_out[worldid, efcid] = 1
            rowadr = ek.intrinsic.atomic_add(efc_nnz_out, worldid, 1)
            if rowadr + 1 > njmax_nnz_in:
                return
            efc_J_rowadr_out[worldid, efcid] = rowadr
            efc_J_colind_out[worldid, 0, rowadr] = dofadr
            efc_J_out[worldid, 0, rowadr] = J
        else:
            for i in range(nv):
                efc_J_out[worldid, efcid, i] = 0.0
            efc_J_out[worldid, efcid, dofadr] = J

        Jqvel = J * qvel_in[worldid, dofadr]

        dof_invweight0_id = worldid % dof_invweight0.shape[0]
        jnt_solref_id = worldid % jnt_solref.shape[0]
        jnt_solimp_id = worldid % jnt_solimp.shape[0]
        _efc_row(
            opt_disableflags,
            worldid,
            opt_timestep[worldid % opt_timestep.shape[0]],
            efcid,
            pos,
            pos,
            dof_invweight0[dof_invweight0_id, dofadr],
            jnt_solref[jnt_solref_id, jntid],
            jnt_solimp[jnt_solimp_id, jntid],
            jntmargin,
            Jqvel,
            0.0,
            ConstraintType.LIMIT_JOINT,
            jntid,
            efc_type_out,
            efc_id_out,
            efc_pos_out,
            efc_margin_out,
            efc_D_out,
            efc_vel_out,
            efc_aref_out,
            efc_frictionloss_out,
        )


@ek.kernel
def _limit_ball(
    # Model:
    nv: int,
    opt_timestep: ek.array[ek.float32],
    opt_disableflags: int,
    jnt_qposadr: ek.array[ek.int32],
    jnt_dofadr: ek.array[ek.int32],
    jnt_solref: ek.array2d[ek.vec2],
    jnt_solimp: ek.array2d[vec5],
    jnt_range: ek.array2d[ek.vec2],
    jnt_margin: ek.array2d[ek.float32],
    dof_invweight0: ek.array2d[ek.float32],
    is_sparse: bool,
    jnt_limited_ball_adr: ek.array[ek.int32],
    # Data in:
    qpos_in: ek.array2d[ek.float32],
    qvel_in: ek.array2d[ek.float32],
    njmax_in: int,
    njmax_nnz_in: int,
    # Data out:
    nl_out: ek.array[ek.int32],
    nefc_out: ek.array[ek.int32],
    efc_type_out: ek.array2d[ek.int32],
    efc_id_out: ek.array2d[ek.int32],
    efc_J_rownnz_out: ek.array2d[ek.int32],
    efc_J_rowadr_out: ek.array2d[ek.int32],
    efc_J_colind_out: ek.array3d[ek.int32],
    efc_J_out: ek.array3d[ek.float32],
    efc_pos_out: ek.array2d[ek.float32],
    efc_margin_out: ek.array2d[ek.float32],
    efc_D_out: ek.array2d[ek.float32],
    efc_vel_out: ek.array2d[ek.float32],
    efc_aref_out: ek.array2d[ek.float32],
    efc_frictionloss_out: ek.array2d[ek.float32],
    # Out:
    efc_nnz_out: ek.array[ek.int32],
):
    worldid, jntlimitedid = ek.tid()
    jntid = jnt_limited_ball_adr[jntlimitedid]
    qposadr = jnt_qposadr[jntid]

    qpos = qpos_in[worldid]
    jnt_quat = ek.quat(qpos[qposadr + 0], qpos[qposadr + 1], qpos[qposadr + 2], qpos[qposadr + 3])
    jnt_quat = ek.math.normalize(jnt_quat)
    axis_angle = _quat_to_vel(jnt_quat)
    jnt_range_id = worldid % jnt_range.shape[0]
    jntrange = jnt_range[jnt_range_id, jntid]
    axis, angle = normalize_with_norm(axis_angle)
    jnt_margin_id = worldid % jnt_margin.shape[0]
    jntmargin = jnt_margin[jnt_margin_id, jntid]

    pos = ek.math.max(jntrange[0], jntrange[1]) - angle - jntmargin
    active = pos < 0

    if active:
        ek.intrinsic.atomic_add(nl_out, worldid, 1)
        efcid = ek.intrinsic.atomic_add(nefc_out, worldid, 1)

        if efcid >= njmax_in:
            return

        dofadr = jnt_dofadr[jntid]
        dof0 = dofadr + 0
        dof1 = dofadr + 1
        dof2 = dofadr + 2

        if is_sparse:
            efc_J_rownnz_out[worldid, efcid] = 3
            rowadr = ek.intrinsic.atomic_add(efc_nnz_out, worldid, 3)
            if rowadr + 3 > njmax_nnz_in:
                return
            efc_J_rowadr_out[worldid, efcid] = rowadr

            sparseid0 = rowadr + 0
            sparseid1 = rowadr + 1
            sparseid2 = rowadr + 2

            efc_J_colind_out[worldid, 0, sparseid0] = dof0
            efc_J_colind_out[worldid, 0, sparseid1] = dof1
            efc_J_colind_out[worldid, 0, sparseid2] = dof2

            efc_J_out[worldid, 0, sparseid0] = -axis[0]
            efc_J_out[worldid, 0, sparseid1] = -axis[1]
            efc_J_out[worldid, 0, sparseid2] = -axis[2]
        else:
            for i in range(nv):
                efc_J_out[worldid, efcid, i] = 0.0
            efc_J_out[worldid, efcid, dof0] = -axis[0]
            efc_J_out[worldid, efcid, dof1] = -axis[1]
            efc_J_out[worldid, efcid, dof2] = -axis[2]

        Jqvel = -axis[0] * qvel_in[worldid, dof0]
        Jqvel -= axis[1] * qvel_in[worldid, dof1]
        Jqvel -= axis[2] * qvel_in[worldid, dof2]

        dof_invweight0_id = worldid % dof_invweight0.shape[0]
        jnt_solref_id = worldid % jnt_solref.shape[0]
        jnt_solimp_id = worldid % jnt_solimp.shape[0]
        _efc_row(
            opt_disableflags,
            worldid,
            opt_timestep[worldid % opt_timestep.shape[0]],
            efcid,
            pos,
            pos,
            dof_invweight0[dof_invweight0_id, dofadr],
            jnt_solref[jnt_solref_id, jntid],
            jnt_solimp[jnt_solimp_id, jntid],
            jntmargin,
            Jqvel,
            0.0,
            ConstraintType.LIMIT_JOINT,
            jntid,
            efc_type_out,
            efc_id_out,
            efc_pos_out,
            efc_margin_out,
            efc_D_out,
            efc_vel_out,
            efc_aref_out,
            efc_frictionloss_out,
        )


@ek.kernel
def _limit_tendon(
    # Model:
    nv: int,
    opt_timestep: ek.array[ek.float32],
    opt_disableflags: int,
    ten_J_rownnz: ek.array[ek.int32],
    ten_J_rowadr: ek.array[ek.int32],
    ten_J_colind: ek.array[ek.int32],
    tendon_solref_lim: ek.array2d[ek.vec2],
    tendon_solimp_lim: ek.array2d[vec5],
    tendon_range: ek.array2d[ek.vec2],
    tendon_margin: ek.array2d[ek.float32],
    tendon_invweight0: ek.array2d[ek.float32],
    is_sparse: bool,
    tendon_limited_adr: ek.array[ek.int32],
    # Data in:
    qvel_in: ek.array2d[ek.float32],
    ten_J_in: ek.array2d[ek.float32],
    ten_length_in: ek.array2d[ek.float32],
    njmax_in: int,
    njmax_nnz_in: int,
    # Data out:
    nl_out: ek.array[ek.int32],
    nefc_out: ek.array[ek.int32],
    efc_type_out: ek.array2d[ek.int32],
    efc_id_out: ek.array2d[ek.int32],
    efc_J_rownnz_out: ek.array2d[ek.int32],
    efc_J_rowadr_out: ek.array2d[ek.int32],
    efc_J_colind_out: ek.array3d[ek.int32],
    efc_J_out: ek.array3d[ek.float32],
    efc_pos_out: ek.array2d[ek.float32],
    efc_margin_out: ek.array2d[ek.float32],
    efc_D_out: ek.array2d[ek.float32],
    efc_vel_out: ek.array2d[ek.float32],
    efc_aref_out: ek.array2d[ek.float32],
    efc_frictionloss_out: ek.array2d[ek.float32],
    # Out:
    efc_nnz_out: ek.array[ek.int32],
):
    worldid, tenlimitedid = ek.tid()
    tenid = tendon_limited_adr[tenlimitedid]

    tendon_range_id = worldid % tendon_range.shape[0]
    tenrange = tendon_range[tendon_range_id, tenid]
    length = ten_length_in[worldid, tenid]
    dist_min = length - tenrange[0]
    dist_max = tenrange[1] - length
    tendon_margin_id = worldid % tendon_margin.shape[0]
    tenmargin = tendon_margin[tendon_margin_id, tenid]
    pos = ek.math.min(dist_min, dist_max) - tenmargin
    active = pos < 0

    if active:
        ek.intrinsic.atomic_add(nl_out, worldid, 1)
        efcid = ek.intrinsic.atomic_add(nefc_out, worldid, 1)

        if efcid >= njmax_in:
            return

        Jqvel = ek.float32(0.0)
        scl = _bool_to_float(dist_min < dist_max) * 2.0 - 1.0

        rownnz_tenJ = ten_J_rownnz[tenid]
        rowadr_tenJ = ten_J_rowadr[tenid]
        if is_sparse:
            efc_J_rownnz_out[worldid, efcid] = rownnz_tenJ
            rowadr_efc = ek.intrinsic.atomic_add(efc_nnz_out, worldid, rownnz_tenJ)
            if rowadr_efc + rownnz_tenJ > njmax_nnz_in:
                return
            efc_J_rowadr_out[worldid, efcid] = rowadr_efc

            for i in range(rownnz_tenJ):
                sparseid_ten = rowadr_tenJ + i
                sparseid_efc = rowadr_efc + i
                colind = ten_J_colind[sparseid_ten]
                J = scl * ten_J_in[worldid, sparseid_ten]
                efc_J_colind_out[worldid, 0, sparseid_efc] = colind
                efc_J_out[worldid, 0, sparseid_efc] = J
                Jqvel += J * qvel_in[worldid, colind]
        else:
            nnz = ek.int32(0)
            colind = ten_J_colind[rowadr_tenJ]
            for i in range(nv):
                if nnz < rownnz_tenJ and i == colind:
                    J = scl * ten_J_in[worldid, rowadr_tenJ + nnz]
                    efc_J_out[worldid, efcid, i] = J
                    Jqvel += J * qvel_in[worldid, i]
                    nnz += 1
                    if nnz < rownnz_tenJ:
                        colind = ten_J_colind[rowadr_tenJ + nnz]
                else:
                    efc_J_out[worldid, efcid, i] = 0.0

        tendon_invweight0_id = worldid % tendon_invweight0.shape[0]
        tendon_solref_lim_id = worldid % tendon_solref_lim.shape[0]
        tendon_solimp_lim_id = worldid % tendon_solimp_lim.shape[0]
        _efc_row(
            opt_disableflags,
            worldid,
            opt_timestep[worldid % opt_timestep.shape[0]],
            efcid,
            pos,
            pos,
            tendon_invweight0[tendon_invweight0_id, tenid],
            tendon_solref_lim[tendon_solref_lim_id, tenid],
            tendon_solimp_lim[tendon_solimp_lim_id, tenid],
            tenmargin,
            Jqvel,
            0.0,
            ConstraintType.LIMIT_TENDON,
            tenid,
            efc_type_out,
            efc_id_out,
            efc_pos_out,
            efc_margin_out,
            efc_D_out,
            efc_vel_out,
            efc_aref_out,
            efc_frictionloss_out,
        )


@ek.func
def _get_contact_bodies_and_weights(
    # Model:
    geom_bodyid: ek.array[ek.int32],
    flex_dim: ek.array[ek.int32],
    flex_vertadr: ek.array[ek.int32],
    flex_elemdataadr: ek.array[ek.int32],
    flex_shelldataadr: ek.array[ek.int32],
    flex_vertbodyid: ek.array[ek.int32],
    flex_elem: ek.array[ek.int32],
    flex_shell: ek.array[ek.int32],
    # Data in:
    flexvert_xpos_in: ek.array2d[ek.vec3],
    # In:
    conid: int,
    side: int,
    geom: ek.vec2i,
    flex: ek.vec2i,
    elem: ek.vec2i,
    vert: ek.vec2i,
    con_pos: ek.vec3,
    worldid: int,
) -> Tuple[ek.vec4i, ek.vec4]:
    geom_id = geom[side]
    flex_id = flex[side]
    elem_id = elem[side]
    vert_id = vert[side]

    # Rigid Geom Side
    if geom_id >= 0:
        return ek.vec4i(geom_bodyid[geom_id], -1, -1, -1), ek.vec4(1.0, 0.0, 0.0, 0.0)

    # Plane-Vertex or Vertex-only flex contact
    flex_vert_start = flex_vertadr[flex_id]
    if vert_id >= 0:
        body = flex_vertbodyid[flex_vert_start + vert_id]
        return ek.vec4i(body, -1, -1, -1), ek.vec4(1.0, 0.0, 0.0, 0.0)

    # Element contact: Retrieve local vertices
    dim = flex_dim[flex_id]

    if dim == 2:
        elem_data_start = flex_elemdataadr[flex_id] + elem_id * 3
        v0 = flex_elem[elem_data_start + 0]
        v1 = flex_elem[elem_data_start + 1]
        v2 = flex_elem[elem_data_start + 2]

        x0 = flexvert_xpos_in[worldid, flex_vert_start + v0]
        x1 = flexvert_xpos_in[worldid, flex_vert_start + v1]
        x2 = flexvert_xpos_in[worldid, flex_vert_start + v2]

        d0 = ek.math.length(con_pos - x0)
        d1 = ek.math.length(con_pos - x1)
        d2 = ek.math.length(con_pos - x2)

        w0 = 1.0 / ek.math.max(MJ_MINVAL, d0)
        w1 = 1.0 / ek.math.max(MJ_MINVAL, d1)
        w2 = 1.0 / ek.math.max(MJ_MINVAL, d2)

        w_sum = w0 + w1 + w2
        w0 = w0 / w_sum
        w1 = w1 / w_sum
        w2 = w2 / w_sum

        b0 = flex_vertbodyid[flex_vert_start + v0]
        b1 = flex_vertbodyid[flex_vert_start + v1]
        b2 = flex_vertbodyid[flex_vert_start + v2]

        return ek.vec4i(b0, b1, b2, -1), ek.vec4(w0, w1, w2, 0.0)

    elif dim == 3:
        elem_data_start = flex_elemdataadr[flex_id] + elem_id * 4
        v0 = flex_elem[elem_data_start + 0]
        v1 = flex_elem[elem_data_start + 1]
        v2 = flex_elem[elem_data_start + 2]
        v3 = flex_elem[elem_data_start + 3]

        x0 = flexvert_xpos_in[worldid, flex_vert_start + v0]
        x1 = flexvert_xpos_in[worldid, flex_vert_start + v1]
        x2 = flexvert_xpos_in[worldid, flex_vert_start + v2]
        x3 = flexvert_xpos_in[worldid, flex_vert_start + v3]

        d0 = ek.math.length(con_pos - x0)
        d1 = ek.math.length(con_pos - x1)
        d2 = ek.math.length(con_pos - x2)
        d3 = ek.math.length(con_pos - x3)

        w0 = 1.0 / ek.math.max(MJ_MINVAL, d0)
        w1 = 1.0 / ek.math.max(MJ_MINVAL, d1)
        w2 = 1.0 / ek.math.max(MJ_MINVAL, d2)
        w3 = 1.0 / ek.math.max(MJ_MINVAL, d3)

        w_sum = w0 + w1 + w2 + w3
        w0 = w0 / w_sum
        w1 = w1 / w_sum
        w2 = w2 / w_sum
        w3 = w3 / w_sum

        b0 = flex_vertbodyid[flex_vert_start + v0]
        b1 = flex_vertbodyid[flex_vert_start + v1]
        b2 = flex_vertbodyid[flex_vert_start + v2]
        b3 = flex_vertbodyid[flex_vert_start + v3]

        return ek.vec4i(b0, b1, b2, b3), ek.vec4(w0, w1, w2, w3)

    else:
        return ek.vec4i(-1, -1, -1, -1), ek.vec4(0.0, 0.0, 0.0, 0.0)


@cache_kernel
def _efc_contact_init(cone_type: ConeType, is_sparse: bool):
    IS_ELLIPTIC = bool(cone_type == ConeType.ELLIPTIC)
    IS_SPARSE = bool(is_sparse)

    @ek.kernel
    def _efc_contact_init_kernel(
        # Model:
        body_weldid: ek.array[ek.int32],
        body_dofnum: ek.array[ek.int32],
        body_dofadr: ek.array[ek.int32],
        dof_parentid: ek.array[ek.int32],
        geom_bodyid: ek.array[ek.int32],
        # Data in:
        njmax_in: int,
        njmax_nnz_in: int,
        nacon_in: ek.array[ek.int32],
        # In:
        dist_in: ek.array[ek.float32],
        condim_in: ek.array[ek.int32],
        includemargin_in: ek.array[ek.float32],
        worldid_in: ek.array[ek.int32],
        geom_in: ek.array[ek.vec2i],
        type_in: ek.array[ek.int32],
        # Data out:
        nefc_out: ek.array[ek.int32],
        contact_efc_address_out: ek.array2d[ek.int32],
        efc_id_out: ek.array2d[ek.int32],
        efc_J_rownnz_out: ek.array2d[ek.int32],
        efc_J_rowadr_out: ek.array2d[ek.int32],
        # Out:
        efc_nnz_out: ek.array[ek.int32],
    ):
        conid = ek.tid()

        if conid >= nacon_in[0]:
            return

        if (type_in[conid] & ek.int32(ContactType.CONSTRAINT)) == 0:
            return

        condim = condim_in[conid]

        includemargin = includemargin_in[conid]
        pos = dist_in[conid] - includemargin
        active = pos < 0

        if not active:
            return

        ndim = 0
        if ek.static(IS_ELLIPTIC):
            ndim = condim
        else:
            if condim == 1:
                ndim = 1
            else:
                ndim = 2 * (condim - 1)

        worldid = worldid_in[conid]

        # Allocate contiguous block of efcids for all dimids
        base_efcid = ek.intrinsic.atomic_add(nefc_out, worldid, ndim)
        for dim in range(ndim):
            efcid = base_efcid + dim
            if efcid >= njmax_in:
                contact_efc_address_out[conid, dim] = -1
            else:
                contact_efc_address_out[conid, dim] = efcid
                # This is redundant with the _efc_row call later but needed for the jac calculation
                efc_id_out[worldid, efcid] = conid

        if ek.static(IS_SPARSE):
            geom = geom_in[conid]
            body1 = body_weldid[geom_bodyid[geom[0]]]
            body2 = body_weldid[geom_bodyid[geom[1]]]

            da1 = ek.int32(body_dofadr[body1] + body_dofnum[body1] - 1)
            da2 = ek.int32(body_dofadr[body2] + body_dofnum[body2] - 1)

            # count non-zeros
            rownnz = ek.int32(0)
            while da1 >= 0 or da2 >= 0:
                da = _max_int(da1, da2)
                # skip common dofs
                if da1 == da and da2 == da:
                    break
                if da1 == da:
                    da1 = dof_parentid[da1]
                if da2 == da:
                    da2 = dof_parentid[da2]
                rownnz += 1

            rowadr = ek.intrinsic.atomic_add(efc_nnz_out, worldid, rownnz * ndim)
            if rowadr + rownnz * ndim > njmax_nnz_in:
                return
            for dim in range(ndim):
                efcid = base_efcid + dim
                if efcid < njmax_in:
                    efc_J_rowadr_out[worldid, efcid] = rowadr + dim * rownnz
                    efc_J_rownnz_out[worldid, efcid] = rownnz

    return _efc_contact_init_kernel


@cache_kernel
def _efc_contact_init_flex(cone_type: ConeType, is_sparse: bool):
    IS_ELLIPTIC = bool(cone_type == ConeType.ELLIPTIC)
    IS_SPARSE = bool(is_sparse)

    @ek.kernel
    def _efc_contact_init_flex_kernel(
        # Model:
        body_parentid: ek.array[ek.int32],
        body_weldid: ek.array[ek.int32],
        body_dofnum: ek.array[ek.int32],
        body_dofadr: ek.array[ek.int32],
        dof_parentid: ek.array[ek.int32],
        geom_bodyid: ek.array[ek.int32],
        flex_dim: ek.array[ek.int32],
        flex_vertadr: ek.array[ek.int32],
        flex_elemdataadr: ek.array[ek.int32],
        flex_shelldataadr: ek.array[ek.int32],
        flex_vertbodyid: ek.array[ek.int32],
        flex_elem: ek.array[ek.int32],
        flex_shell: ek.array[ek.int32],
        # Data in:
        flexvert_xpos_in: ek.array2d[ek.vec3],
        njmax_in: int,
        njmax_nnz_in: int,
        nacon_in: ek.array[ek.int32],
        # In:
        dist_in: ek.array[ek.float32],
        pos_in: ek.array[ek.vec3],
        condim_in: ek.array[ek.int32],
        includemargin_in: ek.array[ek.float32],
        worldid_in: ek.array[ek.int32],
        geom_in: ek.array[ek.vec2i],
        flex_in: ek.array[ek.vec2i],
        elem_in: ek.array[ek.vec2i],
        vert_in: ek.array[ek.vec2i],
        type_in: ek.array[ek.int32],
        # Data out:
        nefc_out: ek.array[ek.int32],
        contact_efc_address_out: ek.array2d[ek.int32],
        efc_id_out: ek.array2d[ek.int32],
        efc_J_rownnz_out: ek.array2d[ek.int32],
        efc_J_rowadr_out: ek.array2d[ek.int32],
        # Out:
        efc_nnz_out: ek.array[ek.int32],
    ):
        conid = ek.tid()

        if conid >= nacon_in[0]:
            return

        if (type_in[conid] & ek.int32(ContactType.CONSTRAINT)) == 0:
            return

        condim = condim_in[conid]

        includemargin = includemargin_in[conid]
        pos = dist_in[conid] - includemargin
        active = pos < 0

        if not active:
            return

        ndim = 0
        if ek.static(IS_ELLIPTIC):
            ndim = condim
        else:
            if condim == 1:
                ndim = 1
            else:
                ndim = 2 * (condim - 1)

        worldid = worldid_in[conid]

        # Allocate contiguous block of efcids for all dimids
        base_efcid = ek.intrinsic.atomic_add(nefc_out, worldid, ndim)
        for dim in range(ndim):
            efcid = base_efcid + dim
            if efcid >= njmax_in:
                contact_efc_address_out[conid, dim] = -1
            else:
                contact_efc_address_out[conid, dim] = efcid
                # This is redundant with the _efc_row call later but needed for the jac calculation
                efc_id_out[worldid, efcid] = conid

        if ek.static(IS_SPARSE):
            geom = geom_in[conid]
            flex = flex_in[conid]
            elem = elem_in[conid]
            vert = vert_in[conid]
            con_pos = pos_in[conid]

            body_ids1, weights1 = _get_contact_bodies_and_weights(
                geom_bodyid,
                flex_dim,
                flex_vertadr,
                flex_elemdataadr,
                flex_shelldataadr,
                flex_vertbodyid,
                flex_elem,
                flex_shell,
                flexvert_xpos_in,
                conid,
                0,
                geom,
                flex,
                elem,
                vert,
                con_pos,
                worldid,
            )
            body_ids2, weights2 = _get_contact_bodies_and_weights(
                geom_bodyid,
                flex_dim,
                flex_vertadr,
                flex_elemdataadr,
                flex_shelldataadr,
                flex_vertbodyid,
                flex_elem,
                flex_shell,
                flexvert_xpos_in,
                conid,
                1,
                geom,
                flex,
                elem,
                vert,
                con_pos,
                worldid,
            )

            b1_0 = body_weldid[body_ids1[0]]
            b1_1 = _weldid_or_neg1(body_weldid, body_ids1[1])
            b1_2 = _weldid_or_neg1(body_weldid, body_ids1[2])
            b1_3 = _weldid_or_neg1(body_weldid, body_ids1[3])

            b2_0 = body_weldid[body_ids2[0]]
            b2_1 = _weldid_or_neg1(body_weldid, body_ids2[1])
            b2_2 = _weldid_or_neg1(body_weldid, body_ids2[2])
            b2_3 = _weldid_or_neg1(body_weldid, body_ids2[3])

            dof1_0 = _last_dof_or_neg1(body_dofadr, body_dofnum, b1_0)
            dof1_1 = _last_dof_or_neg1(body_dofadr, body_dofnum, b1_1)
            dof1_2 = _last_dof_or_neg1(body_dofadr, body_dofnum, b1_2)
            dof1_3 = _last_dof_or_neg1(body_dofadr, body_dofnum, b1_3)

            dof2_0 = _last_dof_or_neg1(body_dofadr, body_dofnum, b2_0)
            dof2_1 = _last_dof_or_neg1(body_dofadr, body_dofnum, b2_1)
            dof2_2 = _last_dof_or_neg1(body_dofadr, body_dofnum, b2_2)
            dof2_3 = _last_dof_or_neg1(body_dofadr, body_dofnum, b2_3)

            # count non-zeros
            rownnz = ek.int32(0)
            while (
                dof1_0 >= 0 or dof1_1 >= 0 or dof1_2 >= 0 or dof1_3 >= 0 or dof2_0 >= 0 or dof2_1 >= 0 or dof2_2 >= 0 or dof2_3 >= 0
            ):
                da1_max = _max_int(dof1_0, _max_int(dof1_1, _max_int(dof1_2, dof1_3)))
                da2_max = _max_int(dof2_0, _max_int(dof2_1, _max_int(dof2_2, dof2_3)))
                da = _max_int(da1_max, da2_max)

                if dof1_0 == da:
                    dof1_0 = dof_parentid[dof1_0]
                if dof1_1 == da:
                    dof1_1 = dof_parentid[dof1_1]
                if dof1_2 == da:
                    dof1_2 = dof_parentid[dof1_2]
                if dof1_3 == da:
                    dof1_3 = dof_parentid[dof1_3]

                if dof2_0 == da:
                    dof2_0 = dof_parentid[dof2_0]
                if dof2_1 == da:
                    dof2_1 = dof_parentid[dof2_1]
                if dof2_2 == da:
                    dof2_2 = dof_parentid[dof2_2]
                if dof2_3 == da:
                    dof2_3 = dof_parentid[dof2_3]

                rownnz += 1

            rowadr = ek.intrinsic.atomic_add(efc_nnz_out, worldid, rownnz * ndim)
            if rowadr + rownnz * ndim > njmax_nnz_in:
                return
            for dim in range(ndim):
                efcid = base_efcid + dim
                if efcid < njmax_in:
                    efc_J_rowadr_out[worldid, efcid] = rowadr + dim * rownnz
                    efc_J_rownnz_out[worldid, efcid] = rownnz

    return _efc_contact_init_flex_kernel


@cache_kernel
def _efc_contact_jac_sparse(cone_type: ConeType):
    IS_ELLIPTIC = bool(cone_type == ConeType.ELLIPTIC)

    @ek.kernel
    def _efc_contact_jac_sparse_kernel(
        # Model:
        body_parentid: ek.array[ek.int32],
        body_rootid: ek.array[ek.int32],
        body_weldid: ek.array[ek.int32],
        body_dofnum: ek.array[ek.int32],
        body_dofadr: ek.array[ek.int32],
        dof_bodyid: ek.array[ek.int32],
        dof_parentid: ek.array[ek.int32],
        geom_bodyid: ek.array[ek.int32],
        body_isdofancestor: ek.array2d[ek.int32],
        # Data in:
        qvel_in: ek.array2d[ek.float32],
        subtree_com_in: ek.array2d[ek.vec3],
        cdof_in: ek.array2d[ek.spatial_vector],
        contact_efc_address_in: ek.array2d[ek.int32],
        efc_J_rownnz_in: ek.array2d[ek.int32],
        efc_J_rowadr_in: ek.array2d[ek.int32],
        nacon_in: ek.array[ek.int32],
        # In:
        condim_in: ek.array[ek.int32],
        geom_in: ek.array[ek.vec2i],
        pos_in: ek.array[ek.vec3],
        frame_in: ek.array2d[ek.vec3],
        friction_in: ek.array2d[ek.float32],
        worldid_in: ek.array[ek.int32],
        # Data out:
        efc_J_colind_out: ek.array3d[ek.int32],
        efc_J_out: ek.array3d[ek.float32],
        efc_Jqvel_out: ek.array2d[ek.float32],
    ):
        conid, dimid = ek.tid()

        if conid >= nacon_in[0]:
            return

        efcid = contact_efc_address_in[conid, dimid]
        if efcid < 0:
            return

        worldid = worldid_in[conid]
        condim = condim_in[conid]

        geom = geom_in[conid]
        body1 = body_weldid[geom_bodyid[geom[0]]]
        body2 = body_weldid[geom_bodyid[geom[1]]]

        con_pos = pos_in[conid]

        frame_0 = ek.vec3(0.0, 0.0, 0.0)
        dimid2 = 0
        frii = 0.0
        if not ek.static(IS_ELLIPTIC):
            frame_0 = frame_in[conid, 0]
            if condim > 1:
                dimid2 = dimid // 2 + 1
                frii = friction_in[conid, dimid2 - 1]

        da1 = ek.int32(body_dofadr[body1] + body_dofnum[body1] - 1)
        da2 = ek.int32(body_dofadr[body2] + body_dofnum[body2] - 1)
        da = _max_int(da1, da2)

        rowadr = efc_J_rowadr_in[worldid, efcid]
        rownnz = efc_J_rownnz_in[worldid, efcid]

        Jqvel = ek.float32(0.0)
        nnz = ek.int32(0)
        dofid = ek.int32(da)

        while True:
            if nnz >= rownnz:
                break

            if dofid == da:
                jac1p, jac1r = jac_dof(
                    body_parentid,
                    body_rootid,
                    dof_bodyid,
                    body_isdofancestor,
                    subtree_com_in,
                    cdof_in,
                    con_pos,
                    body1,
                    dofid,
                    worldid,
                )
                jac2p, jac2r = jac_dof(
                    body_parentid,
                    body_rootid,
                    dof_bodyid,
                    body_isdofancestor,
                    subtree_com_in,
                    cdof_in,
                    con_pos,
                    body2,
                    dofid,
                    worldid,
                )

                jacp_dif = jac2p - jac1p
                jacr_dif = jac2r - jac1r

                if ek.static(IS_ELLIPTIC):
                    J = ek.float32(0.0)
                    if dimid < 3:
                        frame_row = frame_in[conid, dimid]
                        for xyz in range(3):
                            J += frame_row[xyz] * jacp_dif[xyz]
                    else:
                        frame_row = frame_in[conid, dimid - 3]
                        for xyz in range(3):
                            J += frame_row[xyz] * jacr_dif[xyz]
                else:
                    J = ek.float32(0.0)
                    Ji = ek.float32(0.0)

                    for xyz in range(3):
                        J += frame_0[xyz] * jacp_dif[xyz]

                        if condim > 1:
                            if dimid2 < 3:
                                Ji += frame_in[conid, dimid2][xyz] * jacp_dif[xyz]
                            else:
                                Ji += frame_in[conid, dimid2 - 3][xyz] * jacr_dif[xyz]

                    if condim > 1:
                        if dimid % 2 == 0:
                            J += Ji * frii
                        else:
                            J -= Ji * frii

                sparseid = rowadr + nnz
                efc_J_colind_out[worldid, 0, sparseid] = dofid
                efc_J_out[worldid, 0, sparseid] = J
                nnz += 1
                Jqvel += J * qvel_in[worldid, dofid]

                # Advance tree pointers and recompute da for next iteration
                if da1 == da:
                    da1 = dof_parentid[da1]
                if da2 == da:
                    da2 = dof_parentid[da2]
                da = _max_int(da1, da2)
                dofid = da

        efc_Jqvel_out[worldid, efcid] = Jqvel

    return _efc_contact_jac_sparse_kernel


@cache_kernel
def _efc_contact_jac_sparse_flex(cone_type: ConeType):
    IS_ELLIPTIC = bool(cone_type == ConeType.ELLIPTIC)

    @ek.kernel
    def _efc_contact_jac_sparse_flex_kernel(
        # Model:
        body_parentid: ek.array[ek.int32],
        body_rootid: ek.array[ek.int32],
        body_weldid: ek.array[ek.int32],
        body_dofnum: ek.array[ek.int32],
        body_dofadr: ek.array[ek.int32],
        dof_bodyid: ek.array[ek.int32],
        dof_parentid: ek.array[ek.int32],
        geom_bodyid: ek.array[ek.int32],
        flex_dim: ek.array[ek.int32],
        flex_vertadr: ek.array[ek.int32],
        flex_elemdataadr: ek.array[ek.int32],
        flex_shelldataadr: ek.array[ek.int32],
        flex_vertbodyid: ek.array[ek.int32],
        flex_elem: ek.array[ek.int32],
        flex_shell: ek.array[ek.int32],
        body_isdofancestor: ek.array2d[ek.int32],
        # Data in:
        qvel_in: ek.array2d[ek.float32],
        subtree_com_in: ek.array2d[ek.vec3],
        cdof_in: ek.array2d[ek.spatial_vector],
        flexvert_xpos_in: ek.array2d[ek.vec3],
        contact_efc_address_in: ek.array2d[ek.int32],
        efc_J_rownnz_in: ek.array2d[ek.int32],
        efc_J_rowadr_in: ek.array2d[ek.int32],
        nacon_in: ek.array[ek.int32],
        # In:
        condim_in: ek.array[ek.int32],
        geom_in: ek.array[ek.vec2i],
        flex_in: ek.array[ek.vec2i],
        elem_in: ek.array[ek.vec2i],
        vert_in: ek.array[ek.vec2i],
        pos_in: ek.array[ek.vec3],
        frame_in: ek.array2d[ek.vec3],
        friction_in: ek.array2d[ek.float32],
        worldid_in: ek.array[ek.int32],
        # Data out:
        efc_J_colind_out: ek.array3d[ek.int32],
        efc_J_out: ek.array3d[ek.float32],
        efc_Jqvel_out: ek.array2d[ek.float32],
    ):
        conid, dimid = ek.tid()

        if conid >= nacon_in[0]:
            return

        efcid = contact_efc_address_in[conid, dimid]
        if efcid < 0:
            return

        worldid = worldid_in[conid]
        condim = condim_in[conid]

        geom = geom_in[conid]
        flex = flex_in[conid]
        elem = elem_in[conid]
        vert = vert_in[conid]
        con_pos = pos_in[conid]

        body_ids1, weights1 = _get_contact_bodies_and_weights(
            geom_bodyid,
            flex_dim,
            flex_vertadr,
            flex_elemdataadr,
            flex_shelldataadr,
            flex_vertbodyid,
            flex_elem,
            flex_shell,
            flexvert_xpos_in,
            conid,
            0,
            geom,
            flex,
            elem,
            vert,
            con_pos,
            worldid,
        )
        body_ids2, weights2 = _get_contact_bodies_and_weights(
            geom_bodyid,
            flex_dim,
            flex_vertadr,
            flex_elemdataadr,
            flex_shelldataadr,
            flex_vertbodyid,
            flex_elem,
            flex_shell,
            flexvert_xpos_in,
            conid,
            1,
            geom,
            flex,
            elem,
            vert,
            con_pos,
            worldid,
        )

        # skip fixed bodies
        b1_0 = body_weldid[body_ids1[0]]
        b1_1 = _weldid_or_neg1(body_weldid, body_ids1[1])
        b1_2 = _weldid_or_neg1(body_weldid, body_ids1[2])
        b1_3 = _weldid_or_neg1(body_weldid, body_ids1[3])

        b2_0 = body_weldid[body_ids2[0]]
        b2_1 = _weldid_or_neg1(body_weldid, body_ids2[1])
        b2_2 = _weldid_or_neg1(body_weldid, body_ids2[2])
        b2_3 = _weldid_or_neg1(body_weldid, body_ids2[3])

        frame_0 = ek.vec3(0.0, 0.0, 0.0)
        dimid2 = 0
        frii = 0.0
        if not ek.static(IS_ELLIPTIC):
            frame_0 = frame_in[conid, 0]
            if condim > 1:
                dimid2 = dimid // 2 + 1
                frii = friction_in[conid, dimid2 - 1]

        dof1_0 = _last_dof_or_neg1(body_dofadr, body_dofnum, b1_0)
        dof1_1 = _last_dof_or_neg1(body_dofadr, body_dofnum, b1_1)
        dof1_2 = _last_dof_or_neg1(body_dofadr, body_dofnum, b1_2)
        dof1_3 = _last_dof_or_neg1(body_dofadr, body_dofnum, b1_3)
        da1 = _max_int(dof1_0, _max_int(dof1_1, _max_int(dof1_2, dof1_3)))

        dof2_0 = _last_dof_or_neg1(body_dofadr, body_dofnum, b2_0)
        dof2_1 = _last_dof_or_neg1(body_dofadr, body_dofnum, b2_1)
        dof2_2 = _last_dof_or_neg1(body_dofadr, body_dofnum, b2_2)
        dof2_3 = _last_dof_or_neg1(body_dofadr, body_dofnum, b2_3)
        da2 = _max_int(dof2_0, _max_int(dof2_1, _max_int(dof2_2, dof2_3)))

        da = _max_int(da1, da2)

        rowadr = efc_J_rowadr_in[worldid, efcid]
        rownnz = efc_J_rownnz_in[worldid, efcid]

        Jqvel = ek.float32(0.0)
        nnz = ek.int32(0)
        dofid = ek.int32(da)

        while True:
            if nnz >= rownnz:
                break

            if dofid == da:
                jac1p = ek.vec3(0.0)
                jac1r = ek.vec3(0.0)
                if dof1_0 == da:
                    jp, jr = jac_dof(
                        body_parentid, body_rootid, dof_bodyid, body_isdofancestor, subtree_com_in, cdof_in, con_pos, b1_0, dofid, worldid
                    )
                    jac1p += jp * weights1[0]
                    jac1r += jr * weights1[0]
                if dof1_1 == da:
                    jp, jr = jac_dof(
                        body_parentid, body_rootid, dof_bodyid, body_isdofancestor, subtree_com_in, cdof_in, con_pos, b1_1, dofid, worldid
                    )
                    jac1p += jp * weights1[1]
                    jac1r += jr * weights1[1]
                if dof1_2 == da:
                    jp, jr = jac_dof(
                        body_parentid, body_rootid, dof_bodyid, body_isdofancestor, subtree_com_in, cdof_in, con_pos, b1_2, dofid, worldid
                    )
                    jac1p += jp * weights1[2]
                    jac1r += jr * weights1[2]
                if dof1_3 == da:
                    jp, jr = jac_dof(
                        body_parentid, body_rootid, dof_bodyid, body_isdofancestor, subtree_com_in, cdof_in, con_pos, b1_3, dofid, worldid
                    )
                    jac1p += jp * weights1[3]
                    jac1r += jr * weights1[3]

                jac2p = ek.vec3(0.0)
                jac2r = ek.vec3(0.0)
                if dof2_0 == da:
                    jp, jr = jac_dof(
                        body_parentid, body_rootid, dof_bodyid, body_isdofancestor, subtree_com_in, cdof_in, con_pos, b2_0, dofid, worldid
                    )
                    jac2p += jp * weights2[0]
                    jac2r += jr * weights2[0]
                if dof2_1 == da:
                    jp, jr = jac_dof(
                        body_parentid, body_rootid, dof_bodyid, body_isdofancestor, subtree_com_in, cdof_in, con_pos, b2_1, dofid, worldid
                    )
                    jac2p += jp * weights2[1]
                    jac2r += jr * weights2[1]
                if dof2_2 == da:
                    jp, jr = jac_dof(
                        body_parentid, body_rootid, dof_bodyid, body_isdofancestor, subtree_com_in, cdof_in, con_pos, b2_2, dofid, worldid
                    )
                    jac2p += jp * weights2[2]
                    jac2r += jr * weights2[2]
                if dof2_3 == da:
                    jp, jr = jac_dof(
                        body_parentid, body_rootid, dof_bodyid, body_isdofancestor, subtree_com_in, cdof_in, con_pos, b2_3, dofid, worldid
                    )
                    jac2p += jp * weights2[3]
                    jac2r += jr * weights2[3]

                jacp_dif = jac2p - jac1p
                jacr_dif = jac2r - jac1r

                if ek.static(IS_ELLIPTIC):
                    J = ek.float32(0.0)
                    if dimid < 3:
                        frame_row = frame_in[conid, dimid]
                        for xyz in range(3):
                            J += frame_row[xyz] * jacp_dif[xyz]
                    else:
                        frame_row = frame_in[conid, dimid - 3]
                        for xyz in range(3):
                            J += frame_row[xyz] * jacr_dif[xyz]
                else:
                    J = ek.float32(0.0)
                    Ji = ek.float32(0.0)

                    for xyz in range(3):
                        J += frame_0[xyz] * jacp_dif[xyz]

                        if condim > 1:
                            if dimid2 < 3:
                                Ji += frame_in[conid, dimid2][xyz] * jacp_dif[xyz]
                            else:
                                Ji += frame_in[conid, dimid2 - 3][xyz] * jacr_dif[xyz]

                    if condim > 1:
                        if dimid % 2 == 0:
                            J += Ji * frii
                        else:
                            J -= Ji * frii

                sparseid = rowadr + nnz
                efc_J_colind_out[worldid, 0, sparseid] = dofid
                efc_J_out[worldid, 0, sparseid] = J
                nnz += 1
                Jqvel += J * qvel_in[worldid, dofid]

                # Advance tree pointers
                if dof1_0 == da:
                    dof1_0 = dof_parentid[dof1_0]
                if dof1_1 == da:
                    dof1_1 = dof_parentid[dof1_1]
                if dof1_2 == da:
                    dof1_2 = dof_parentid[dof1_2]
                if dof1_3 == da:
                    dof1_3 = dof_parentid[dof1_3]
                da1 = _max_int(dof1_0, _max_int(dof1_1, _max_int(dof1_2, dof1_3)))

                if dof2_0 == da:
                    dof2_0 = dof_parentid[dof2_0]
                if dof2_1 == da:
                    dof2_1 = dof_parentid[dof2_1]
                if dof2_2 == da:
                    dof2_2 = dof_parentid[dof2_2]
                if dof2_3 == da:
                    dof2_3 = dof_parentid[dof2_3]
                da2 = _max_int(dof2_0, _max_int(dof2_1, _max_int(dof2_2, dof2_3)))

                da = _max_int(da1, da2)
                dofid = da

        efc_Jqvel_out[worldid, efcid] = Jqvel

    return _efc_contact_jac_sparse_flex_kernel


@cache_kernel
def _efc_contact_jac_dense(tile_size: int, cone_type: ConeType):
    TILE_SIZE = ek.static(int(tile_size))
    IS_ELLIPTIC = bool(cone_type == ConeType.ELLIPTIC)

    @ek.kernel
    def _efc_contact_jac_dense_kernel(
        # Model:
        body_rootid: ek.array[ek.int32],
        geom_bodyid: ek.array[ek.int32],
        body_isdofancestor: ek.array2d[ek.int32],
        # Data in:
        ne_in: ek.array[ek.int32],
        nf_in: ek.array[ek.int32],
        nl_in: ek.array[ek.int32],
        nefc_in: ek.array[ek.int32],
        qvel_in: ek.array2d[ek.float32],
        subtree_com_in: ek.array2d[ek.vec3],
        cdof_in: ek.array2d[ek.spatial_vector],
        contact_efc_address_in: ek.array2d[ek.int32],
        efc_id_in: ek.array2d[ek.int32],
        njmax_in: int,
        # In:
        nv_padded: int,
        condim_in: ek.array[ek.int32],
        geom_in: ek.array[ek.vec2i],
        pos_in: ek.array[ek.vec3],
        frame_in: ek.array2d[ek.vec3],
        friction_in: ek.array2d[ek.float32],
        # Data out:
        efc_J_out: ek.array3d[ek.float32],
        efc_Jqvel_out: ek.array2d[ek.float32],
    ):
        worldid, dof_block_id = ek.intrinsic.workgroup_id()
        _ = ek.tile.zeros((TILE_SIZE,), dtype=ek.float32, storage=ek.Storage.REGISTER)
        lid_y, tid = ek.intrinsic.local_id()

        dof_start = dof_block_id * ek.static(TILE_SIZE)
        if dof_start >= nv_padded:
            return
        dofid = dof_start + tid
        valid_dof = dofid < cdof_in.shape[1]

        efcid_start = ne_in[worldid] + nf_in[worldid] + nl_in[worldid]
        efcid_end = _min_int(nefc_in[worldid], njmax_in)

        for efcid in range(efcid_start, efcid_end):
            conid = efc_id_in[worldid, efcid]
            condim = condim_in[conid]
            geom = geom_in[conid]
            body1 = geom_bodyid[geom[0]]
            body2 = geom_bodyid[geom[1]]
            con_pos = pos_in[conid]
            jacp1 = ek.vec3(0.0, 0.0, 0.0)
            jacp2 = ek.vec3(0.0, 0.0, 0.0)
            jacr1 = ek.vec3(0.0, 0.0, 0.0)
            jacr2 = ek.vec3(0.0, 0.0, 0.0)
            if valid_dof:
                offset1 = con_pos - subtree_com_in[worldid, body_rootid[body1]]
                offset2 = con_pos - subtree_com_in[worldid, body_rootid[body2]]
                cdof = cdof_in[worldid, dofid]
                jacp1 = _compute_jacp(cdof, offset1, body_isdofancestor[body1, dofid])
                jacp2 = _compute_jacp(cdof, offset2, body_isdofancestor[body2, dofid])
                jacr1 = _compute_jacr(cdof, body_isdofancestor[body1, dofid])
                jacr2 = _compute_jacr(cdof, body_isdofancestor[body2, dofid])
            jacp_dif = jacp2 - jacp1
            jacr_dif = jacr2 - jacr1
            dimid = ek.int32(efcid) - contact_efc_address_in[conid, 0]
            J = 0.0
            if ek.static(IS_ELLIPTIC):
                if dimid < 3:
                    J = ek.math.dot(jacp_dif, frame_in[conid, dimid])
                else:
                    J = ek.math.dot(jacr_dif, frame_in[conid, dimid - 3])
            else:
                J = ek.math.dot(jacp_dif, frame_in[conid, 0])
                if condim > 1:
                    dimid2 = dimid // 2 + 1
                    frii = friction_in[conid, dimid2 - 1]
                    frii_sign = frii * (1.0 - 2.0 * ek.float32(dimid & 1))
                    if dimid2 == 1:
                        J = J + ek.math.dot(jacp_dif, frame_in[conid, 1]) * frii_sign
                    elif dimid2 == 2:
                        J = J + ek.math.dot(jacp_dif, frame_in[conid, 2]) * frii_sign
                    elif dimid2 == 3:
                        J = J + ek.math.dot(jacr_dif, frame_in[conid, 0]) * frii_sign
                    elif dimid2 == 4:
                        J = J + ek.math.dot(jacr_dif, frame_in[conid, 1]) * frii_sign
                    else:
                        J = J + ek.math.dot(jacr_dif, frame_in[conid, 2]) * frii_sign
            if valid_dof:
                efc_J_out[worldid, efcid, dofid] = J
                ek.intrinsic.atomic_add(efc_Jqvel_out[worldid], efcid, J * qvel_in[worldid, dofid])
    return _efc_contact_jac_dense_kernel


@cache_kernel
def _efc_contact_jac_dense_flex(tile_size: int, cone_type: ConeType):
    TILE_SIZE = ek.static(int(tile_size))
    IS_ELLIPTIC = bool(cone_type == ConeType.ELLIPTIC)

    @ek.kernel
    def _efc_contact_jac_dense_flex_kernel(
        # Model:
        body_rootid: ek.array[ek.int32],
        geom_bodyid: ek.array[ek.int32],
        flex_dim: ek.array[ek.int32],
        flex_vertadr: ek.array[ek.int32],
        flex_elemdataadr: ek.array[ek.int32],
        flex_shelldataadr: ek.array[ek.int32],
        flex_vertbodyid: ek.array[ek.int32],
        flex_elem: ek.array[ek.int32],
        flex_shell: ek.array[ek.int32],
        body_isdofancestor: ek.array2d[ek.int32],
        # Data in:
        ne_in: ek.array[ek.int32],
        nf_in: ek.array[ek.int32],
        nl_in: ek.array[ek.int32],
        nefc_in: ek.array[ek.int32],
        qvel_in: ek.array2d[ek.float32],
        subtree_com_in: ek.array2d[ek.vec3],
        cdof_in: ek.array2d[ek.spatial_vector],
        flexvert_xpos_in: ek.array2d[ek.vec3],
        contact_efc_address_in: ek.array2d[ek.int32],
        efc_id_in: ek.array2d[ek.int32],
        njmax_in: int,
        # In:
        nv_padded: int,
        condim_in: ek.array[ek.int32],
        geom_in: ek.array[ek.vec2i],
        flex_in: ek.array[ek.vec2i],
        elem_in: ek.array[ek.vec2i],
        vert_in: ek.array[ek.vec2i],
        pos_in: ek.array[ek.vec3],
        frame_in: ek.array2d[ek.vec3],
        friction_in: ek.array2d[ek.float32],
        # Data out:
        efc_J_out: ek.array3d[ek.float32],
        efc_Jqvel_out: ek.array2d[ek.float32],
    ):
        worldid, dof_block_id = ek.intrinsic.workgroup_id()
        _ = ek.tile.zeros((TILE_SIZE,), dtype=ek.float32, storage=ek.Storage.REGISTER)
        lid_y, tid = ek.intrinsic.local_id()

        dof_start = dof_block_id * ek.static(TILE_SIZE)
        if dof_start >= nv_padded:
            return
        dofid = dof_start + tid
        valid_dof = dofid < cdof_in.shape[1]

        efcid_start = ne_in[worldid] + nf_in[worldid] + nl_in[worldid]
        efcid_end = _min_int(nefc_in[worldid], njmax_in)

        for efcid in range(efcid_start, efcid_end):
            conid = efc_id_in[worldid, efcid]
            condim = condim_in[conid]
            geom = geom_in[conid]
            flex = flex_in[conid]
            elem = elem_in[conid]
            vert = vert_in[conid]
            con_pos = pos_in[conid]
            body_ids1, weights1 = _get_contact_bodies_and_weights(
                geom_bodyid,
                flex_dim,
                flex_vertadr,
                flex_elemdataadr,
                flex_shelldataadr,
                flex_vertbodyid,
                flex_elem,
                flex_shell,
                flexvert_xpos_in,
                conid,
                0,
                geom,
                flex,
                elem,
                vert,
                con_pos,
                worldid,
            )
            body_ids2, weights2 = _get_contact_bodies_and_weights(
                geom_bodyid,
                flex_dim,
                flex_vertadr,
                flex_elemdataadr,
                flex_shelldataadr,
                flex_vertbodyid,
                flex_elem,
                flex_shell,
                flexvert_xpos_in,
                conid,
                1,
                geom,
                flex,
                elem,
                vert,
                con_pos,
                worldid,
            )
            jacp1 = ek.vec3(0.0, 0.0, 0.0)
            jacp2 = ek.vec3(0.0, 0.0, 0.0)
            jacr1 = ek.vec3(0.0, 0.0, 0.0)
            jacr2 = ek.vec3(0.0, 0.0, 0.0)
            if valid_dof:
                cdof = cdof_in[worldid, dofid]
                offset = con_pos - subtree_com_in[worldid, body_rootid[body_ids1[0]]]
                jacp1 = jacp1 + _compute_jacp(cdof, offset, body_isdofancestor[body_ids1[0], dofid]) * weights1[0]
                jacr1 = jacr1 + _compute_jacr(cdof, body_isdofancestor[body_ids1[0], dofid]) * weights1[0]
                if body_ids1[1] >= 0:
                    offset = con_pos - subtree_com_in[worldid, body_rootid[body_ids1[1]]]
                    jacp1 = jacp1 + _compute_jacp(cdof, offset, body_isdofancestor[body_ids1[1], dofid]) * weights1[1]
                    jacr1 = jacr1 + _compute_jacr(cdof, body_isdofancestor[body_ids1[1], dofid]) * weights1[1]
                if body_ids1[2] >= 0:
                    offset = con_pos - subtree_com_in[worldid, body_rootid[body_ids1[2]]]
                    jacp1 = jacp1 + _compute_jacp(cdof, offset, body_isdofancestor[body_ids1[2], dofid]) * weights1[2]
                    jacr1 = jacr1 + _compute_jacr(cdof, body_isdofancestor[body_ids1[2], dofid]) * weights1[2]
                if body_ids1[3] >= 0:
                    offset = con_pos - subtree_com_in[worldid, body_rootid[body_ids1[3]]]
                    jacp1 = jacp1 + _compute_jacp(cdof, offset, body_isdofancestor[body_ids1[3], dofid]) * weights1[3]
                    jacr1 = jacr1 + _compute_jacr(cdof, body_isdofancestor[body_ids1[3], dofid]) * weights1[3]
                offset = con_pos - subtree_com_in[worldid, body_rootid[body_ids2[0]]]
                jacp2 = jacp2 + _compute_jacp(cdof, offset, body_isdofancestor[body_ids2[0], dofid]) * weights2[0]
                jacr2 = jacr2 + _compute_jacr(cdof, body_isdofancestor[body_ids2[0], dofid]) * weights2[0]
                if body_ids2[1] >= 0:
                    offset = con_pos - subtree_com_in[worldid, body_rootid[body_ids2[1]]]
                    jacp2 = jacp2 + _compute_jacp(cdof, offset, body_isdofancestor[body_ids2[1], dofid]) * weights2[1]
                    jacr2 = jacr2 + _compute_jacr(cdof, body_isdofancestor[body_ids2[1], dofid]) * weights2[1]
                if body_ids2[2] >= 0:
                    offset = con_pos - subtree_com_in[worldid, body_rootid[body_ids2[2]]]
                    jacp2 = jacp2 + _compute_jacp(cdof, offset, body_isdofancestor[body_ids2[2], dofid]) * weights2[2]
                    jacr2 = jacr2 + _compute_jacr(cdof, body_isdofancestor[body_ids2[2], dofid]) * weights2[2]
                if body_ids2[3] >= 0:
                    offset = con_pos - subtree_com_in[worldid, body_rootid[body_ids2[3]]]
                    jacp2 = jacp2 + _compute_jacp(cdof, offset, body_isdofancestor[body_ids2[3], dofid]) * weights2[3]
                    jacr2 = jacr2 + _compute_jacr(cdof, body_isdofancestor[body_ids2[3], dofid]) * weights2[3]
            jacp_dif = jacp2 - jacp1
            jacr_dif = jacr2 - jacr1
            dimid = ek.int32(efcid) - contact_efc_address_in[conid, 0]
            J = 0.0
            if ek.static(IS_ELLIPTIC):
                if dimid < 3:
                    J = ek.math.dot(jacp_dif, frame_in[conid, dimid])
                else:
                    J = ek.math.dot(jacr_dif, frame_in[conid, dimid - 3])
            else:
                J = ek.math.dot(jacp_dif, frame_in[conid, 0])
                if condim > 1:
                    dimid2 = dimid // 2 + 1
                    frii = friction_in[conid, dimid2 - 1]
                    frii_sign = frii * (1.0 - 2.0 * ek.float32(dimid & 1))
                    if dimid2 == 1:
                        J = J + ek.math.dot(jacp_dif, frame_in[conid, 1]) * frii_sign
                    elif dimid2 == 2:
                        J = J + ek.math.dot(jacp_dif, frame_in[conid, 2]) * frii_sign
                    elif dimid2 == 3:
                        J = J + ek.math.dot(jacr_dif, frame_in[conid, 0]) * frii_sign
                    elif dimid2 == 4:
                        J = J + ek.math.dot(jacr_dif, frame_in[conid, 1]) * frii_sign
                    else:
                        J = J + ek.math.dot(jacr_dif, frame_in[conid, 2]) * frii_sign
            if valid_dof:
                efc_J_out[worldid, efcid, dofid] = J
                ek.intrinsic.atomic_add(efc_Jqvel_out[worldid], efcid, J * qvel_in[worldid, dofid])
    return _efc_contact_jac_dense_flex_kernel


@cache_kernel
def _efc_contact_update(cone_type: ConeType):
    IS_ELLIPTIC = bool(cone_type == ConeType.ELLIPTIC)

    @ek.kernel
    def _efc_contact_update_kernel(
        # Model:
        opt_timestep: ek.array[ek.float32],
        opt_disableflags: int,
        opt_impratio_invsqrt: ek.array[ek.float32],
        body_invweight0: ek.array2d[ek.vec2],
        geom_bodyid: ek.array[ek.int32],
        # Data in:
        contact_efc_address_in: ek.array2d[ek.int32],
        efc_Jqvel_in: ek.array2d[ek.float32],
        nacon_in: ek.array[ek.int32],
        # In:
        dist_in: ek.array[ek.float32],
        condim_in: ek.array[ek.int32],
        includemargin_in: ek.array[ek.float32],
        worldid_in: ek.array[ek.int32],
        geom_in: ek.array[ek.vec2i],
        friction_in: ek.array[vec5],
        solref_in: ek.array[ek.vec2],
        solreffriction_in: ek.array[ek.vec2],
        solimp_in: ek.array[vec5],
        type_in: ek.array[ek.int32],
        # Data out:
        efc_type_out: ek.array2d[ek.int32],
        efc_id_out: ek.array2d[ek.int32],
        efc_pos_out: ek.array2d[ek.float32],
        efc_margin_out: ek.array2d[ek.float32],
        efc_D_out: ek.array2d[ek.float32],
        efc_vel_out: ek.array2d[ek.float32],
        efc_aref_out: ek.array2d[ek.float32],
        efc_frictionloss_out: ek.array2d[ek.float32],
    ):
        conid, dimid = ek.tid()

        if conid >= nacon_in[0]:
            return

        if (type_in[conid] & ek.int32(ContactType.CONSTRAINT)) == 0:
            return

        condim = condim_in[conid]

        if ek.static(IS_ELLIPTIC):
            if dimid > condim - 1:
                return
        else:
            if condim == 1 and dimid > 0:
                return
            elif condim > 1 and dimid >= 2 * (condim - 1):
                return

        efcid = contact_efc_address_in[conid, dimid]
        if efcid < 0:
            return

        worldid = worldid_in[conid]
        timestep = opt_timestep[worldid % opt_timestep.shape[0]]
        impratio_invsqrt = opt_impratio_invsqrt[worldid % opt_impratio_invsqrt.shape[0]]

        includemargin = includemargin_in[conid]
        pos = dist_in[conid] - includemargin

        geom = geom_in[conid]
        Jqvel = efc_Jqvel_in[worldid, efcid]

        body1 = geom_bodyid[geom[0]]
        body2 = geom_bodyid[geom[1]]

        body_invweight0_id = worldid % body_invweight0.shape[0]
        invweight = body_invweight0[body_invweight0_id, body1][0] + body_invweight0[body_invweight0_id, body2][0]

        ref = solref_in[conid]
        pos_aref = pos
        efc_type = 0

        if ek.static(IS_ELLIPTIC):
            if dimid > 0:
                solreffriction = solreffriction_in[conid]

                # non-normal directions use solreffriction (if non-zero)
                if solreffriction[0] or solreffriction[1]:
                    ref = solreffriction

                invweight = invweight * impratio_invsqrt * impratio_invsqrt
                friction = friction_in[conid]

                if dimid > 1:
                    fri0 = friction[0]
                    frii = friction[dimid - 1]
                    fri = fri0 * fri0 / (frii * frii)
                    invweight *= fri

                pos_aref = 0.0
        else:
            if condim > 1:
                friction = friction_in[conid]
                fri0 = friction[0]
                invweight = invweight + fri0 * fri0 * invweight
                invweight = invweight * 2.0 * fri0 * fri0 * impratio_invsqrt * impratio_invsqrt

        if condim == 1:
            efc_type = ConstraintType.CONTACT_FRICTIONLESS
        elif ek.static(IS_ELLIPTIC):
            efc_type = ConstraintType.CONTACT_ELLIPTIC
        else:
            efc_type = ConstraintType.CONTACT_PYRAMIDAL

        _efc_row(
            opt_disableflags,
            worldid,
            timestep,
            efcid,
            pos_aref,
            pos,
            invweight,
            ref,
            solimp_in[conid],
            includemargin,
            Jqvel,
            0.0,
            efc_type,
            conid,
            efc_type_out,
            efc_id_out,
            efc_pos_out,
            efc_margin_out,
            efc_D_out,
            efc_vel_out,
            efc_aref_out,
            efc_frictionloss_out,
        )

    return _efc_contact_update_kernel


@cache_kernel
def _efc_contact_update_flex(cone_type: ConeType):
    IS_ELLIPTIC = bool(cone_type == ConeType.ELLIPTIC)

    @ek.kernel
    def _efc_contact_update_flex_kernel(
        # Model:
        opt_timestep: ek.array[ek.float32],
        opt_disableflags: int,
        opt_impratio_invsqrt: ek.array[ek.float32],
        body_invweight0: ek.array2d[ek.vec2],
        geom_bodyid: ek.array[ek.int32],
        flex_dim: ek.array[ek.int32],
        flex_vertadr: ek.array[ek.int32],
        flex_elemdataadr: ek.array[ek.int32],
        flex_shelldataadr: ek.array[ek.int32],
        flex_vertbodyid: ek.array[ek.int32],
        flex_elem: ek.array[ek.int32],
        flex_shell: ek.array[ek.int32],
        # Data in:
        flexvert_xpos_in: ek.array2d[ek.vec3],
        contact_efc_address_in: ek.array2d[ek.int32],
        efc_Jqvel_in: ek.array2d[ek.float32],
        nacon_in: ek.array[ek.int32],
        # In:
        dist_in: ek.array[ek.float32],
        pos_in: ek.array[ek.vec3],
        condim_in: ek.array[ek.int32],
        includemargin_in: ek.array[ek.float32],
        worldid_in: ek.array[ek.int32],
        geom_in: ek.array[ek.vec2i],
        flex_in: ek.array[ek.vec2i],
        elem_in: ek.array[ek.vec2i],
        vert_in: ek.array[ek.vec2i],
        friction_in: ek.array[vec5],
        solref_in: ek.array[ek.vec2],
        solreffriction_in: ek.array[ek.vec2],
        solimp_in: ek.array[vec5],
        type_in: ek.array[ek.int32],
        # Data out:
        efc_type_out: ek.array2d[ek.int32],
        efc_id_out: ek.array2d[ek.int32],
        efc_pos_out: ek.array2d[ek.float32],
        efc_margin_out: ek.array2d[ek.float32],
        efc_D_out: ek.array2d[ek.float32],
        efc_vel_out: ek.array2d[ek.float32],
        efc_aref_out: ek.array2d[ek.float32],
        efc_frictionloss_out: ek.array2d[ek.float32],
    ):
        conid, dimid = ek.tid()

        if conid >= nacon_in[0]:
            return

        if (type_in[conid] & ek.int32(ContactType.CONSTRAINT)) == 0:
            return

        condim = condim_in[conid]

        if ek.static(IS_ELLIPTIC):
            if dimid > condim - 1:
                return
        else:
            if condim == 1 and dimid > 0:
                return
            elif condim > 1 and dimid >= 2 * (condim - 1):
                return

        efcid = contact_efc_address_in[conid, dimid]
        if efcid < 0:
            return

        worldid = worldid_in[conid]
        timestep = opt_timestep[worldid % opt_timestep.shape[0]]
        impratio_invsqrt = opt_impratio_invsqrt[worldid % opt_impratio_invsqrt.shape[0]]

        includemargin = includemargin_in[conid]
        pos = dist_in[conid] - includemargin

        geom = geom_in[conid]
        flex = flex_in[conid]
        elem = elem_in[conid]
        vert = vert_in[conid]
        con_pos = pos_in[conid]
        Jqvel = efc_Jqvel_in[worldid, efcid]

        body_ids1, weights1 = _get_contact_bodies_and_weights(
            geom_bodyid,
            flex_dim,
            flex_vertadr,
            flex_elemdataadr,
            flex_shelldataadr,
            flex_vertbodyid,
            flex_elem,
            flex_shell,
            flexvert_xpos_in,
            conid,
            0,
            geom,
            flex,
            elem,
            vert,
            con_pos,
            worldid,
        )
        body_ids2, weights2 = _get_contact_bodies_and_weights(
            geom_bodyid,
            flex_dim,
            flex_vertadr,
            flex_elemdataadr,
            flex_shelldataadr,
            flex_vertbodyid,
            flex_elem,
            flex_shell,
            flexvert_xpos_in,
            conid,
            1,
            geom,
            flex,
            elem,
            vert,
            con_pos,
            worldid,
        )

        b1_0 = body_ids1[0]
        b1_1 = body_ids1[1]
        b1_2 = body_ids1[2]
        b1_3 = body_ids1[3]

        b2_0 = body_ids2[0]
        b2_1 = body_ids2[1]
        b2_2 = body_ids2[2]
        b2_3 = body_ids2[3]

        body_invweight0_id = worldid % body_invweight0.shape[0]

        invweight1 = weights1[0] * body_invweight0[body_invweight0_id, b1_0][0]
        if b1_1 >= 0:
            invweight1 += weights1[1] * body_invweight0[body_invweight0_id, b1_1][0]
        if b1_2 >= 0:
            invweight1 += weights1[2] * body_invweight0[body_invweight0_id, b1_2][0]
        if b1_3 >= 0:
            invweight1 += weights1[3] * body_invweight0[body_invweight0_id, b1_3][0]

        invweight2 = weights2[0] * body_invweight0[body_invweight0_id, b2_0][0]
        if b2_1 >= 0:
            invweight2 += weights2[1] * body_invweight0[body_invweight0_id, b2_1][0]
        if b2_2 >= 0:
            invweight2 += weights2[2] * body_invweight0[body_invweight0_id, b2_2][0]
        if b2_3 >= 0:
            invweight2 += weights2[3] * body_invweight0[body_invweight0_id, b2_3][0]

        invweight = invweight1 + invweight2

        ref = solref_in[conid]
        pos_aref = pos
        efc_type = 0

        if ek.static(IS_ELLIPTIC):
            if dimid > 0:
                solreffriction = solreffriction_in[conid]

                # non-normal directions use solreffriction (if non-zero)
                if solreffriction[0] or solreffriction[1]:
                    ref = solreffriction

                invweight = invweight * impratio_invsqrt * impratio_invsqrt
                friction = friction_in[conid]

                if dimid > 1:
                    fri0 = friction[0]
                    frii = friction[dimid - 1]
                    fri = fri0 * fri0 / (frii * frii)
                    invweight *= fri

                pos_aref = 0.0
        else:
            if condim > 1:
                friction = friction_in[conid]
                fri0 = friction[0]
                invweight = invweight + fri0 * fri0 * invweight
                invweight = invweight * 2.0 * fri0 * fri0 * impratio_invsqrt * impratio_invsqrt

        if condim == 1:
            efc_type = ConstraintType.CONTACT_FRICTIONLESS
        elif ek.static(IS_ELLIPTIC):
            efc_type = ConstraintType.CONTACT_ELLIPTIC
        else:
            efc_type = ConstraintType.CONTACT_PYRAMIDAL

        _efc_row(
            opt_disableflags,
            worldid,
            timestep,
            efcid,
            pos_aref,
            pos,
            invweight,
            ref,
            solimp_in[conid],
            includemargin,
            Jqvel,
            0.0,
            efc_type,
            conid,
            efc_type_out,
            efc_id_out,
            efc_pos_out,
            efc_margin_out,
            efc_D_out,
            efc_vel_out,
            efc_aref_out,
            efc_frictionloss_out,
        )

    return _efc_contact_update_flex_kernel


@event_scope
def make_constraint(m: Model, d: Data):
    """Creates constraint jacobians and other supporting data."""
    device = str(d.ne.device)
    cache_key = (id(d), device, int(d.nworld))
    cached_nnz = _EFC_NNZ_CACHE.get(cache_key)
    if cached_nnz is not None and cached_nnz[0]() is d:
        efc_nnz = cached_nnz[1]
    else:
        efc_nnz = ek.empty((d.nworld,), dtype=ek.int32, device=device)
        _EFC_NNZ_CACHE[cache_key] = (
            weakref.ref(
                d,
                lambda ref, key=cache_key, cache=_EFC_NNZ_CACHE: cache.pop(key, None),
            ),
            efc_nnz,
        )

    ek.launch(
        _zero_constraint_counts,
        args=[
            d.ne,
            d.nf,
            d.nl,
            d.nefc,
            efc_nnz,
        ],
        device=device,
        dim=d.nworld,
    )

    if not (m.opt.disableflags & DisableBit.CONSTRAINT):
        if not (m.opt.disableflags & DisableBit.EQUALITY):
            if int(m.eq_connect_adr.size) > 0: ek.launch(
                _equality_connect,
                args=[
                    m.nv,
                    m.nsite,
                    m.opt.timestep,
                    m.opt.disableflags,
                    m.body_parentid,
                    m.body_rootid,
                    m.body_weldid,
                    m.body_dofnum,
                    m.body_dofadr,
                    m.body_invweight0,
                    m.jnt_type,
                    m.jnt_dofadr,
                    m.dof_bodyid,
                    m.dof_jntid,
                    m.dof_parentid,
                    m.site_bodyid,
                    m.eq_obj1id,
                    m.eq_obj2id,
                    m.eq_objtype,
                    m.eq_solref,
                    m.eq_solimp,
                    m.eq_data,
                    m.is_sparse,
                    m.body_isdofancestor,
                    m.eq_connect_adr,
                    d.qvel,
                    d.eq_active,
                    d.xpos,
                    d.xmat,
                    d.site_xpos,
                    d.subtree_com,
                    d.cdof,
                    d.cvel,
                    d.cdof_dot,
                    d.subtree_linvel,
                    d.njmax,
                    d.njmax_nnz,
                    d.ne,
                    d.nefc,
                    d.efc.type,
                    d.efc.id,
                    d.efc.J_rownnz,
                    d.efc.J_rowadr,
                    d.efc.J_colind,
                    d.efc.J,
                    d.efc.pos,
                    d.efc.margin,
                    d.efc.D,
                    d.efc.vel,
                    d.efc.aref,
                    d.efc.frictionloss,
                    efc_nnz,
                ],
                device=device,
                dim=(d.nworld, m.eq_connect_adr.size),
            )
            if int(m.eq_wld_adr.size) > 0: ek.launch(
                _equality_weld,
                args=[
                    m.nv,
                    m.nsite,
                    m.opt.timestep,
                    m.opt.disableflags,
                    m.body_parentid,
                    m.body_rootid,
                    m.body_weldid,
                    m.body_dofnum,
                    m.body_dofadr,
                    m.body_invweight0,
                    m.jnt_type,
                    m.jnt_dofadr,
                    m.dof_bodyid,
                    m.dof_jntid,
                    m.dof_parentid,
                    m.site_bodyid,
                    m.site_quat,
                    m.eq_obj1id,
                    m.eq_obj2id,
                    m.eq_objtype,
                    m.eq_solref,
                    m.eq_solimp,
                    m.eq_data,
                    m.is_sparse,
                    m.body_isdofancestor,
                    m.eq_wld_adr,
                    d.qvel,
                    d.eq_active,
                    d.xpos,
                    d.xquat,
                    d.xmat,
                    d.site_xpos,
                    d.subtree_com,
                    d.cdof,
                    d.cvel,
                    d.cdof_dot,
                    d.subtree_linvel,
                    d.njmax,
                    d.njmax_nnz,
                    d.ne,
                    d.nefc,
                    d.efc.type,
                    d.efc.id,
                    d.efc.J_rownnz,
                    d.efc.J_rowadr,
                    d.efc.J_colind,
                    d.efc.J,
                    d.efc.pos,
                    d.efc.margin,
                    d.efc.D,
                    d.efc.vel,
                    d.efc.aref,
                    d.efc.frictionloss,
                    efc_nnz,
                ],
                device=device,
                dim=(d.nworld, m.eq_wld_adr.size),
            )
            if int(m.eq_jnt_adr.size) > 0: ek.launch(
                _equality_joint,
                args=[
                    m.nv,
                    m.opt.timestep,
                    m.opt.disableflags,
                    m.qpos0,
                    m.jnt_qposadr,
                    m.jnt_dofadr,
                    m.dof_invweight0,
                    m.eq_obj1id,
                    m.eq_obj2id,
                    m.eq_solref,
                    m.eq_solimp,
                    m.eq_data,
                    m.is_sparse,
                    m.eq_jnt_adr,
                    d.qpos,
                    d.qvel,
                    d.eq_active,
                    d.njmax,
                    d.njmax_nnz,
                    d.ne,
                    d.nefc,
                    d.efc.type,
                    d.efc.id,
                    d.efc.J_rownnz,
                    d.efc.J_rowadr,
                    d.efc.J_colind,
                    d.efc.J,
                    d.efc.pos,
                    d.efc.margin,
                    d.efc.D,
                    d.efc.vel,
                    d.efc.aref,
                    d.efc.frictionloss,
                    efc_nnz,
                ],
                device=device,
                dim=(d.nworld, m.eq_jnt_adr.size),
            )
            if int(m.eq_ten_adr.size) > 0: ek.launch(
                _equality_tendon,
                args=[
                    m.nv,
                    m.opt.timestep,
                    m.opt.disableflags,
                    m.eq_obj1id,
                    m.eq_obj2id,
                    m.eq_solref,
                    m.eq_solimp,
                    m.eq_data,
                    m.ten_J_rownnz,
                    m.ten_J_rowadr,
                    m.ten_J_colind,
                    m.tendon_length0,
                    m.tendon_invweight0,
                    m.is_sparse,
                    m.eq_ten_adr,
                    d.qvel,
                    d.eq_active,
                    d.ten_J,
                    d.ten_length,
                    d.njmax,
                    d.njmax_nnz,
                    d.ne,
                    d.nefc,
                    d.efc.type,
                    d.efc.id,
                    d.efc.J_rownnz,
                    d.efc.J_rowadr,
                    d.efc.J_colind,
                    d.efc.J,
                    d.efc.pos,
                    d.efc.margin,
                    d.efc.D,
                    d.efc.vel,
                    d.efc.aref,
                    d.efc.frictionloss,
                    efc_nnz,
                ],
                device=device,
                dim=(d.nworld, m.eq_ten_adr.size),
            )

            if int(m.eq_flex_adr.size) > 0 and int(m.nflexedge) > 0: ek.launch(
                _equality_flex(m.is_sparse),
                args=[
                    m.nv,
                    m.opt.timestep,
                    m.opt.disableflags,
                    m.flex_edgeadr,
                    m.flex_edgenum,
                    m.flexedge_length0,
                    m.flexedge_invweight0,
                    m.flexedge_J_rownnz,
                    m.flexedge_J_rowadr,
                    m.flexedge_J_colind,
                    m.eq_obj1id,
                    m.eq_solref,
                    m.eq_solimp,
                    m.eq_flex_adr,
                    d.qvel,
                    d.eq_active,
                    d.flexedge_J,
                    d.flexedge_length,
                    d.njmax,
                    d.njmax_nnz,
                    d.ne,
                    d.nefc,
                    d.efc.type,
                    d.efc.id,
                    d.efc.J_rownnz,
                    d.efc.J_rowadr,
                    d.efc.J_colind,
                    d.efc.J,
                    d.efc.pos,
                    d.efc.margin,
                    d.efc.D,
                    d.efc.vel,
                    d.efc.aref,
                    d.efc.frictionloss,
                    efc_nnz,
                ],
                device=device,
                dim=(d.nworld, m.eq_flex_adr.size, m.nflexedge),
            )

        if not (m.opt.disableflags & DisableBit.FRICTIONLOSS):
            if int(m.nv) > 0:
                ek.launch(
                    _friction_dof,
                    args=[
                        m.nv,
                        m.opt.timestep,
                        m.opt.disableflags,
                        m.dof_solref,
                        m.dof_solimp,
                        m.dof_frictionloss,
                        m.dof_invweight0,
                        m.is_sparse,
                        d.qvel,
                        d.njmax,
                        d.njmax_nnz,
                        d.nf,
                        d.nefc,
                        d.efc.type,
                        d.efc.id,
                        d.efc.J_rownnz,
                        d.efc.J_rowadr,
                        d.efc.J_colind,
                        d.efc.J,
                        d.efc.pos,
                        d.efc.margin,
                        d.efc.D,
                        d.efc.vel,
                        d.efc.aref,
                        d.efc.frictionloss,
                        efc_nnz,
                    ],
                    device=device,
                    dim=(d.nworld, m.nv),
                )

            if int(m.ntendon) > 0:
                ek.launch(
                    _friction_tendon,
                    args=[
                        m.nv,
                        m.opt.timestep,
                        m.opt.disableflags,
                        m.ten_J_rownnz,
                        m.ten_J_rowadr,
                        m.ten_J_colind,
                        m.tendon_solref_fri,
                        m.tendon_solimp_fri,
                        m.tendon_frictionloss,
                        m.tendon_invweight0,
                        m.is_sparse,
                        d.qvel,
                        d.ten_J,
                        d.njmax,
                        d.njmax_nnz,
                        d.nf,
                        d.nefc,
                        d.efc.type,
                        d.efc.id,
                        d.efc.J_rownnz,
                        d.efc.J_rowadr,
                        d.efc.J_colind,
                        d.efc.J,
                        d.efc.pos,
                        d.efc.margin,
                        d.efc.D,
                        d.efc.vel,
                        d.efc.aref,
                        d.efc.frictionloss,
                        efc_nnz,
                    ],
                    device=device,
                    dim=(d.nworld, m.ntendon),
                )

        # limit
        if not (m.opt.disableflags & DisableBit.LIMIT):
            if int(m.tendon_limited_adr.size) > 0: ek.launch(
                _limit_ball,
                args=[
                    m.nv,
                    m.opt.timestep,
                    m.opt.disableflags,
                    m.jnt_qposadr,
                    m.jnt_dofadr,
                    m.jnt_solref,
                    m.jnt_solimp,
                    m.jnt_range,
                    m.jnt_margin,
                    m.dof_invweight0,
                    m.is_sparse,
                    m.jnt_limited_ball_adr,
                    d.qpos,
                    d.qvel,
                    d.njmax,
                    d.njmax_nnz,
                    d.nl,
                    d.nefc,
                    d.efc.type,
                    d.efc.id,
                    d.efc.J_rownnz,
                    d.efc.J_rowadr,
                    d.efc.J_colind,
                    d.efc.J,
                    d.efc.pos,
                    d.efc.margin,
                    d.efc.D,
                    d.efc.vel,
                    d.efc.aref,
                    d.efc.frictionloss,
                    efc_nnz,
                ],
                device=device,
                dim=(d.nworld, m.jnt_limited_ball_adr.size),
            )

            ek.launch(
                _limit_slide_hinge,
                args=[
                    m.nv,
                    m.opt.timestep,
                    m.opt.disableflags,
                    m.jnt_qposadr,
                    m.jnt_dofadr,
                    m.jnt_solref,
                    m.jnt_solimp,
                    m.jnt_range,
                    m.jnt_margin,
                    m.dof_invweight0,
                    m.is_sparse,
                    m.jnt_limited_slide_hinge_adr,
                    d.qpos,
                    d.qvel,
                    d.njmax,
                    d.njmax_nnz,
                    d.nl,
                    d.nefc,
                    d.efc.type,
                    d.efc.id,
                    d.efc.J_rownnz,
                    d.efc.J_rowadr,
                    d.efc.J_colind,
                    d.efc.J,
                    d.efc.pos,
                    d.efc.margin,
                    d.efc.D,
                    d.efc.vel,
                    d.efc.aref,
                    d.efc.frictionloss,
                    efc_nnz,
                ],
                device=device,
                dim=(d.nworld, m.jnt_limited_slide_hinge_adr.size),
            )

            ek.launch(
                _limit_tendon,
                args=[
                    m.nv,
                    m.opt.timestep,
                    m.opt.disableflags,
                    m.ten_J_rownnz,
                    m.ten_J_rowadr,
                    m.ten_J_colind,
                    m.tendon_solref_lim,
                    m.tendon_solimp_lim,
                    m.tendon_range,
                    m.tendon_margin,
                    m.tendon_invweight0,
                    m.is_sparse,
                    m.tendon_limited_adr,
                    d.qvel,
                    d.ten_J,
                    d.ten_length,
                    d.njmax,
                    d.njmax_nnz,
                    d.nl,
                    d.nefc,
                    d.efc.type,
                    d.efc.id,
                    d.efc.J_rownnz,
                    d.efc.J_rowadr,
                    d.efc.J_colind,
                    d.efc.J,
                    d.efc.pos,
                    d.efc.margin,
                    d.efc.D,
                    d.efc.vel,
                    d.efc.aref,
                    d.efc.frictionloss,
                    efc_nnz,
                ],
                device=device,
                dim=(d.nworld, m.tendon_limited_adr.size),
            )

        # contact
        if not (m.opt.disableflags & DisableBit.CONTACT):
            nmaxdim = int(m.nmaxpyramid) if m.opt.cone == ConeType.PYRAMIDAL else int(m.nmaxcondim)

            # Reinterpret to avoid unnecessary loads
            contact_frame_2d = _as_array_view(d.contact.frame, dtype=ek.vec3, shape=(d.naconmax, 3))
            contact_friction_2d = _as_array_view(d.contact.friction, dtype=ek.float32, shape=(d.naconmax, 5))

            has_flex = m.nflex > 0

            if has_flex:
                ek.launch(
                    _efc_contact_init_flex(m.opt.cone, m.is_sparse),
                    args=[
                        m.body_parentid,
                        m.body_weldid,
                        m.body_dofnum,
                        m.body_dofadr,
                        m.dof_parentid,
                        m.geom_bodyid,
                        m.flex_dim,
                        m.flex_vertadr,
                        m.flex_elemdataadr,
                        m.flex_shelldataadr,
                        m.flex_vertbodyid,
                        m.flex_elem,
                        m.flex_shell,
                        d.flexvert_xpos,
                        d.njmax,
                        d.njmax_nnz,
                        d.nacon,
                        d.contact.dist,
                        d.contact.pos,
                        d.contact.dim,
                        d.contact.includemargin,
                        d.contact.worldid,
                        d.contact.geom,
                        d.contact.flex,
                        d.contact.elem,
                        d.contact.vert,
                        d.contact.type,
                        d.nefc,
                        d.contact.efc_address,
                        d.efc.id,
                        d.efc.J_rownnz,
                        d.efc.J_rowadr,
                        efc_nnz,
                    ],
                    device=device,
                    dim=d.naconmax,
                )
            else:
                ek.launch(
                    _efc_contact_init(m.opt.cone, m.is_sparse),
                    args=[
                        m.body_weldid,
                        m.body_dofnum,
                        m.body_dofadr,
                        m.dof_parentid,
                        m.geom_bodyid,
                        d.njmax,
                        d.njmax_nnz,
                        d.nacon,
                        d.contact.dist,
                        d.contact.dim,
                        d.contact.includemargin,
                        d.contact.worldid,
                        d.contact.geom,
                        d.contact.type,
                        d.nefc,
                        d.contact.efc_address,
                        d.efc.id,
                        d.efc.J_rownnz,
                        d.efc.J_rowadr,
                        efc_nnz,
                    ],
                    device=device,
                    dim=d.naconmax,
                )

            if m.is_sparse:
                if has_flex:
                    ek.launch(
                        _efc_contact_jac_sparse_flex(m.opt.cone),
                        args=[
                            m.body_parentid,
                            m.body_rootid,
                            m.body_weldid,
                            m.body_dofnum,
                            m.body_dofadr,
                            m.dof_bodyid,
                            m.dof_parentid,
                            m.geom_bodyid,
                            m.flex_dim,
                            m.flex_vertadr,
                            m.flex_elemdataadr,
                            m.flex_shelldataadr,
                            m.flex_vertbodyid,
                            m.flex_elem,
                            m.flex_shell,
                            m.body_isdofancestor,
                            d.qvel,
                            d.subtree_com,
                            d.cdof,
                            d.flexvert_xpos,
                            d.contact.efc_address,
                            d.efc.J_rownnz,
                            d.efc.J_rowadr,
                            d.nacon,
                            d.contact.dim,
                            d.contact.geom,
                            d.contact.flex,
                            d.contact.elem,
                            d.contact.vert,
                            d.contact.pos,
                            contact_frame_2d,
                            contact_friction_2d,
                            d.contact.worldid,
                            d.efc.J_colind,
                            d.efc.J,
                            d.efc.Jqvel,
                        ],
                        device=device,
                        dim=(d.naconmax, nmaxdim),
                    )
                else:
                    ek.launch(
                        _efc_contact_jac_sparse(m.opt.cone),
                        args=[
                            m.body_parentid,
                            m.body_rootid,
                            m.body_weldid,
                            m.body_dofnum,
                            m.body_dofadr,
                            m.dof_bodyid,
                            m.dof_parentid,
                            m.geom_bodyid,
                            m.body_isdofancestor,
                            d.qvel,
                            d.subtree_com,
                            d.cdof,
                            d.contact.efc_address,
                            d.efc.J_rownnz,
                            d.efc.J_rowadr,
                            d.nacon,
                            d.contact.dim,
                            d.contact.geom,
                            d.contact.pos,
                            contact_frame_2d,
                            contact_friction_2d,
                            d.contact.worldid,
                            d.efc.J_colind,
                            d.efc.J,
                            d.efc.Jqvel,
                        ],
                        device=device,
                        dim=(d.naconmax, nmaxdim),
                    )
            else:
                ek.memset_zero(d.efc.Jqvel)
                tile_size = m.block_dim.contact_jac_tiled
                n_dof_blocks = (m.nv_pad + tile_size - 1) // tile_size

                if has_flex:
                    ek.launch(
                        _efc_contact_jac_dense_flex(tile_size, m.opt.cone),
                        args=[
                            m.body_rootid,
                            m.geom_bodyid,
                            m.flex_dim,
                            m.flex_vertadr,
                            m.flex_elemdataadr,
                            m.flex_shelldataadr,
                            m.flex_vertbodyid,
                            m.flex_elem,
                            m.flex_shell,
                            m.body_isdofancestor,
                            d.ne,
                            d.nf,
                            d.nl,
                            d.nefc,
                            d.qvel,
                            d.subtree_com,
                            d.cdof,
                            d.flexvert_xpos,
                            d.contact.efc_address,
                            d.efc.id,
                            d.njmax,
                            m.nv_pad,
                            d.contact.dim,
                            d.contact.geom,
                            d.contact.flex,
                            d.contact.elem,
                            d.contact.vert,
                            d.contact.pos,
                            contact_frame_2d,
                            contact_friction_2d,
                            d.efc.J,
                            d.efc.Jqvel,
                        ],
                        device=device,
                        dim=(d.nworld, n_dof_blocks),
                        tile_group_size=tile_size,
                    )
                else:
                    ek.launch(
                        _efc_contact_jac_dense(tile_size, m.opt.cone),
                        args=[
                            m.body_rootid,
                            m.geom_bodyid,
                            m.body_isdofancestor,
                            d.ne,
                            d.nf,
                            d.nl,
                            d.nefc,
                            d.qvel,
                            d.subtree_com,
                            d.cdof,
                            d.contact.efc_address,
                            d.efc.id,
                            d.njmax,
                            m.nv_pad,
                            d.contact.dim,
                            d.contact.geom,
                            d.contact.pos,
                            contact_frame_2d,
                            contact_friction_2d,
                            d.efc.J,
                            d.efc.Jqvel,
                        ],
                        device=device,
                        dim=(d.nworld, n_dof_blocks),
                        tile_group_size=tile_size,
                    )

            if has_flex:
                ek.launch(
                    _efc_contact_update_flex(m.opt.cone),
                    args=[
                        m.opt.timestep,
                        m.opt.disableflags,
                        m.opt.impratio_invsqrt,
                        m.body_invweight0,
                        m.geom_bodyid,
                        m.flex_dim,
                        m.flex_vertadr,
                        m.flex_elemdataadr,
                        m.flex_shelldataadr,
                        m.flex_vertbodyid,
                        m.flex_elem,
                        m.flex_shell,
                        d.flexvert_xpos,
                        d.contact.efc_address,
                        d.efc.Jqvel,
                        d.nacon,
                        d.contact.dist,
                        d.contact.pos,
                        d.contact.dim,
                        d.contact.includemargin,
                        d.contact.worldid,
                        d.contact.geom,
                        d.contact.flex,
                        d.contact.elem,
                        d.contact.vert,
                        d.contact.friction,
                        d.contact.solref,
                        d.contact.solreffriction,
                        d.contact.solimp,
                        d.contact.type,
                        d.efc.type,
                        d.efc.id,
                        d.efc.pos,
                        d.efc.margin,
                        d.efc.D,
                        d.efc.vel,
                        d.efc.aref,
                        d.efc.frictionloss,
                    ],
                    device=device,
                    dim=(d.naconmax, nmaxdim),
                )
            else:
                ek.launch(
                    _efc_contact_update(m.opt.cone),
                    args=[
                        m.opt.timestep,
                        m.opt.disableflags,
                        m.opt.impratio_invsqrt,
                        m.body_invweight0,
                        m.geom_bodyid,
                        d.contact.efc_address,
                        d.efc.Jqvel,
                        d.nacon,
                        d.contact.dist,
                        d.contact.dim,
                        d.contact.includemargin,
                        d.contact.worldid,
                        d.contact.geom,
                        d.contact.friction,
                        d.contact.solref,
                        d.contact.solreffriction,
                        d.contact.solimp,
                        d.contact.type,
                        d.efc.type,
                        d.efc.id,
                        d.efc.pos,
                        d.efc.margin,
                        d.efc.D,
                        d.efc.vel,
                        d.efc.aref,
                        d.efc.frictionloss,
                    ],
                    device=device,
                    dim=(d.naconmax, nmaxdim),
                )
