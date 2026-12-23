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
from mujoco_ektro._src.types import Data
from mujoco_ektro._src.types import BiasType
from mujoco_ektro._src.types import DisableBit
from mujoco_ektro._src.types import DynType
from mujoco_ektro._src.types import GainType
from mujoco_ektro._src.types import IntegratorType
from mujoco_ektro._src.types import MJ_MINVAL
from mujoco_ektro._src.types import Model
from mujoco_ektro._src.types import vec10
from mujoco_ektro._src.warp_util import event_scope

_RNE_VEL_WORKSPACE_CACHE: dict[
    tuple[int, str, int, int, int],
    tuple[weakref.ReferenceType[Data], tuple[ek.EkArray, ...]],
] = {}
_SMOOTH_VEL_WORKSPACE_CACHE: dict[
    tuple[int, str, int, int],
    tuple[weakref.ReferenceType[Data], ek.EkArray],
] = {}

@ek.func
def _nonzero_mask(x: float) -> ek.float32:
    if x != 0.0:
        return 1.0
    return 0.0

@ek.func
def _next_act_derivative(
    opt_timestep: ek.float32,
    actuator_dyntype: int,
    actuator_dynprm: vec10,
    actuator_actrange: ek.vec2,
    act_in: ek.float32,
    act_dot_in: ek.float32,
    act_dot_scale: ek.float32,
    clamp: bool,
) -> ek.float32:
    act = act_in
    if actuator_dyntype == DynType.FILTEREXACT:
        tau = ek.math.max(MJ_MINVAL, actuator_dynprm[0])
        decay = 1.0 - ek.math.exp(-opt_timestep / tau)
        act = act_in + act_dot_scale * act_dot_in * tau * decay
    elif actuator_dyntype == DynType.USER:
        return act
    else:
        act = act_in + act_dot_scale * act_dot_in * opt_timestep

    if clamp:
        act = ek.math.clamp(act, actuator_actrange[0], actuator_actrange[1])
    return act


@ek.func
def _dcmotor_slot_ta(dynprm: vec10, gainprm: vec10) -> int:
    num_slots = 0
    if dynprm[7] > 0.0:
        num_slots += 1
    if gainprm[5] > 0.0:
        num_slots += 1
    if dynprm[2] > 0.0:
        return num_slots
    return -1


@ek.func
def _inert_vec_derivative(inertia: vec10, value: ek.spatial_vector) -> ek.spatial_vector:
    return ek.spatial_vector(
        inertia[0] * value[0] + inertia[3] * value[1] + inertia[4] * value[2] - inertia[8] * value[4] + inertia[7] * value[5],
        inertia[3] * value[0] + inertia[1] * value[1] + inertia[5] * value[2] + inertia[8] * value[3] - inertia[6] * value[5],
        inertia[4] * value[0] + inertia[5] * value[1] + inertia[2] * value[2] - inertia[7] * value[3] + inertia[6] * value[4],
        inertia[8] * value[1] - inertia[7] * value[2] + inertia[9] * value[3],
        inertia[6] * value[2] - inertia[8] * value[0] + inertia[9] * value[4],
        inertia[7] * value[0] - inertia[6] * value[1] + inertia[9] * value[5],
    )


@ek.kernel
def _qderiv_actuator_passive(
    opt_timestep: ek.array[ek.float32],
    opt_disableflags: int,
    dof_damping: ek.array2d[ek.float32],
    dof_dampingpoly: ek.array2d[ek.vec2],
    M_elemid: ek.array2d[ek.int32],
    qvel_in: ek.array2d[ek.float32],
    M_in: ek.array2d[ek.float32],
    Mi: ek.array[ek.int32],
    Mj: ek.array[ek.int32],
    qDeriv_in: ek.array2d[ek.float32],
    qDeriv_out: ek.array2d[ek.float32],
):
    wid, elemid = ek.tid()
    dofiid = Mi[elemid]
    dofjid = Mj[elemid]
    madr = M_elemid[dofiid, dofjid]
    if madr < 0:
        return

    qderiv = qDeriv_in[wid, madr]

    if (opt_disableflags & DisableBit.DAMPER) == 0 and dofiid == dofjid:
        damping_row = wid % dof_damping.shape[0]
        poly_row = wid % dof_dampingpoly.shape[0]
        velocity = qvel_in[wid, dofiid]
        x = velocity
        if x < 0.0:
            x = -x
        dampingpoly = dof_dampingpoly[poly_row, dofiid]
        force_deriv = dof_damping[damping_row, dofiid]
        force_deriv = force_deriv + 2.0 * dampingpoly[0] * x
        force_deriv = force_deriv + 3.0 * dampingpoly[1] * x * x
        qderiv = qderiv - force_deriv

    timestep = opt_timestep[wid % opt_timestep.shape[0]]
    qderiv = qderiv * timestep

    qDeriv_out[wid, madr] = M_in[wid, madr] - qderiv


@ek.kernel
def _qderiv_actuator_passive_actuation_sparse(
    M_elemid: ek.array2d[ek.int32],
    moment_rownnz_in: ek.array2d[ek.int32],
    moment_rowadr_in: ek.array2d[ek.int32],
    moment_colind_in: ek.array2d[ek.int32],
    actuator_moment_in: ek.array2d[ek.float32],
    vel_in: ek.array2d[ek.float32],
    qDeriv_out: ek.array2d[ek.float32],
):
    wid, actid = ek.tid()
    velocity = vel_in[wid, actid]
    if velocity == 0.0:
        return

    rownnz = moment_rownnz_in[wid, actid]
    rowadr = moment_rowadr_in[wid, actid]
    for i in range(rownnz):
        rowadri = rowadr + i
        moment_i = actuator_moment_in[wid, rowadri]
        if moment_i != 0.0:
            dofi = moment_colind_in[wid, rowadri]
            for j in range(i + 1):
                rowadrj = rowadr + j
                moment_j = actuator_moment_in[wid, rowadrj]
                if moment_j != 0.0:
                    dofj = moment_colind_in[wid, rowadrj]
                    elemid = M_elemid[dofi, dofj]
                    if elemid >= 0:
                        ek.intrinsic.atomic_add(qDeriv_out[wid], elemid, moment_i * moment_j * velocity)


@ek.kernel
def _qderiv_actuator_passive_vel(
    opt_timestep: ek.array[ek.float32],
    actuator_dyntype: ek.array[ek.int32],
    actuator_gaintype: ek.array[ek.int32],
    actuator_biastype: ek.array[ek.int32],
    actuator_actadr: ek.array[ek.int32],
    actuator_actnum: ek.array[ek.int32],
    actuator_forcelimited: ek.array[bool],
    actuator_actlimited: ek.array[bool],
    actuator_dynprm: ek.array2d[vec10],
    actuator_gainprm: ek.array2d[vec10],
    actuator_biasprm: ek.array2d[vec10],
    actuator_actearly: ek.array[bool],
    actuator_forcerange: ek.array2d[ek.vec2],
    actuator_actrange: ek.array2d[ek.vec2],
    act_in: ek.array2d[ek.float32],
    ctrl_in: ek.array2d[ek.float32],
    act_dot_in: ek.array2d[ek.float32],
    actuator_force_in: ek.array2d[ek.float32],
    vel_out: ek.array2d[ek.float32],
):
    wid, actid = ek.tid()

    gainprm_world = wid % actuator_gainprm.shape[0]
    biasprm_world = wid % actuator_biasprm.shape[0]
    dynprm_world = wid % actuator_dynprm.shape[0]
    timestep_world = wid % opt_timestep.shape[0]
    forcerange_world = wid % actuator_forcerange.shape[0]
    actrange_world = wid % actuator_actrange.shape[0]

    bias = ek.float32(0.0)
    gain = ek.float32(0.0)
    gaintype = actuator_gaintype[actid]
    biastype = actuator_biastype[actid]
    dyntype = actuator_dyntype[actid]

    if gaintype == GainType.AFFINE:
        gain = actuator_gainprm[gainprm_world, actid][2]
    elif gaintype == GainType.DCMOTOR:
        dynprm = actuator_dynprm[dynprm_world, actid]
        gainprm = actuator_gainprm[gainprm_world, actid]
        te = dynprm[0]
        input_mode = ek.int32(gainprm[8])
        dVdw = ek.float32(0.0)
        if input_mode == 1:
            dVdw = -gainprm[6]
        elif input_mode == 2:
            dVdw = -gainprm[4]

        if te > 0.0:
            resistance = ek.math.max(MJ_MINVAL, gainprm[0])
            torque_constant = gainprm[1]
            decay = 1.0 - ek.math.exp(-opt_timestep[timestep_world] / te)
            bias = bias + torque_constant * (dVdw - torque_constant) * decay / resistance
        elif dVdw != 0.0:
            resistance = ek.math.max(MJ_MINVAL, gainprm[0])
            torque_constant = gainprm[1]
            bias = bias + torque_constant * dVdw / resistance

        sigma1 = dynprm[6]
        if sigma1 > 0.0:
            bias = bias - sigma1

    if biastype == BiasType.AFFINE:
        bias = bias + actuator_biasprm[biasprm_world, actid][2]
    elif biastype == BiasType.DCMOTOR:
        dynprm = actuator_dynprm[dynprm_world, actid]
        te = dynprm[0]
        if te <= 0.0:
            gainprm = actuator_gainprm[gainprm_world, actid]
            resistance = gainprm[0]
            torque_constant = gainprm[1]
            slot_ta = _dcmotor_slot_ta(dynprm, gainprm)
            if slot_ta >= 0:
                adr = actuator_actadr[actid] + slot_ta
                temperature = act_in[wid, adr]
                alpha = gainprm[2]
                ambient = gainprm[3]
                dyn_temperature = dynprm[4]
                resistance = resistance * (1.0 + alpha * (temperature + dyn_temperature - ambient))

            denom = ek.math.max(MJ_MINVAL, resistance)
            bias = bias + (-torque_constant * torque_constant / denom)

    if bias == 0.0 and gain == 0.0:
        vel_out[wid, actid] = 0.0
        return

    if actuator_forcelimited[actid]:
        force = actuator_force_in[wid, actid]
        forcerange = actuator_forcerange[forcerange_world, actid]
        if force <= forcerange[0] or force >= forcerange[1]:
            vel_out[wid, actid] = 0.0
            return

    vel = bias
    if dyntype != DynType.NONE:
        if gain != 0.0:
            act_adr = actuator_actadr[actid] + actuator_actnum[actid] - 1
            act = act_in[wid, act_adr]
            if actuator_actearly[actid]:
                act = _next_act_derivative(
                    opt_timestep[timestep_world],
                    dyntype,
                    actuator_dynprm[dynprm_world, actid],
                    actuator_actrange[actrange_world, actid],
                    act_in[wid, act_adr],
                    act_dot_in[wid, act_adr],
                    ek.float32(1.0),
                    actuator_actlimited[actid],
                )
            vel = vel + gain * act
    elif gain != 0.0:
        vel = vel + gain * ctrl_in[wid, actid]

    vel_out[wid, actid] = vel


@ek.kernel
def _qderiv_tendon_damping(
    ntendon: int,
    opt_timestep: ek.array[ek.float32],
    ten_J_rownnz: ek.array[ek.int32],
    ten_J_rowadr: ek.array[ek.int32],
    ten_J_colind: ek.array[ek.int32],
    tendon_damping: ek.array2d[ek.float32],
    tendon_dampingpoly: ek.array2d[ek.vec2],
    M_elemid: ek.array2d[ek.int32],
    ten_J_in: ek.array2d[ek.float32],
    ten_velocity_in: ek.array2d[ek.float32],
    Mi: ek.array[ek.int32],
    Mj: ek.array[ek.int32],
    qDeriv_out: ek.array2d[ek.float32],
):
    wid, elemid = ek.tid()
    dofiid = Mi[elemid]
    dofjid = Mj[elemid]
    madr = M_elemid[dofiid, dofjid]
    if madr < 0:
        return
    qderiv = ek.float32(0.0)
    damping_row = wid % tendon_damping.shape[0]
    dpoly_row = wid % tendon_dampingpoly.shape[0]

    for tenid in range(ntendon):
        damping = tendon_damping[damping_row, tenid]
        dampingpoly = tendon_dampingpoly[dpoly_row, tenid]
        dpoly0 = dampingpoly[0]
        dpoly1 = dampingpoly[1]
        if damping != 0.0 or dpoly0 != 0.0 or dpoly1 != 0.0:
            rownnz = ten_J_rownnz[tenid]
            rowadr = ten_J_rowadr[tenid]
            ji = ek.float32(0.0)
            jj = ek.float32(0.0)
            for k in range(rownnz):
                sparseid = rowadr + k
                colind = ten_J_colind[sparseid]
                if colind == dofiid:
                    ji = ten_J_in[wid, sparseid]
                if colind == dofjid:
                    jj = ten_J_in[wid, sparseid]

            velocity = ten_velocity_in[wid, tenid]
            x = velocity
            if x < 0.0:
                x = -x
            force_deriv = damping + 2.0 * dpoly0 * x
            force_deriv = force_deriv + 3.0 * dpoly1 * x * x
            qderiv = qderiv - ji * jj * force_deriv

    timestep = opt_timestep[wid % opt_timestep.shape[0]]
    qderiv = qderiv * timestep
    qDeriv_out[wid, madr] = qDeriv_out[wid, madr] - qderiv


@ek.kernel
def deriv_rne_body2jnt_sparse(
    dof_bodyid: ek.array[ek.int32],
    cdof_in: ek.array2d[ek.spatial_vector],
    timestep: ek.array[ek.float32],
    Di: ek.array[ek.int32],
    Dj: ek.array[ek.int32],
    Dcfrcbody_in: ek.array3d[ek.spatial_vector],
    flg_subtract: bool,
    qDeriv_out: ek.array2d[ek.float32],
):
    wid, elemid = ek.tid()
    dt = timestep[wid % timestep.shape[0]]
    dofi = Di[elemid]
    dofj = Dj[elemid]
    body_i = dof_bodyid[dofi]
    dcfrc = Dcfrcbody_in[wid, body_i, dofj]
    term = ek.math.spatial_dot(cdof_in[wid, dofi], dcfrc)
    delta = dt * term
    if flg_subtract:
        ek.intrinsic.atomic_sub(qDeriv_out[wid], elemid, delta)
    else:
        ek.intrinsic.atomic_add(qDeriv_out[wid], elemid, delta)


@ek.kernel
def deriv_rne_cacc_cfrcbody_forward(
    body_parentid: ek.array[ek.int32],
    body_dofnum: ek.array[ek.int32],
    body_dofadr: ek.array[ek.int32],
    qvel_in: ek.array2d[ek.float32],
    cinert_in: ek.array2d[vec10],
    cvel_in: ek.array2d[ek.spatial_vector],
    cdof_dot_in: ek.array2d[ek.spatial_vector],
    body_tree_: ek.array[ek.int32],
    Dcvel_in: ek.array3d[ek.spatial_vector],
    Dcdof_dot_in: ek.array3d[ek.spatial_vector],
    Dcacc_out: ek.array3d[ek.spatial_vector],
    Dcfrcbody_out: ek.array3d[ek.spatial_vector],
):
    wid, nodeid, dofid = ek.tid()

    bodyid = body_tree_[nodeid]
    dofadr = body_dofadr[bodyid]
    dofnum = body_dofnum[bodyid]
    parentid = body_parentid[bodyid]
    dcacc = Dcacc_out[wid, parentid, dofid]

    j = dofadr
    while j < dofadr + dofnum:
        if j == dofid:
            dcacc = dcacc + cdof_dot_in[wid, j]
        dcacc = dcacc + Dcdof_dot_in[wid, j, dofid] * qvel_in[wid, j]
        j += 1

    Dcacc_out[wid, bodyid, dofid] = dcacc

    cinert = cinert_in[wid, bodyid]
    cvel = cvel_in[wid, bodyid]
    dcvel = Dcvel_in[wid, bodyid, dofid]
    term1 = _inert_vec_derivative(cinert, dcacc)
    cinert_cvel = _inert_vec_derivative(cinert, cvel)
    cinert_dcvel = _inert_vec_derivative(cinert, dcvel)
    term2 = ek.math.spatial_cross_dual(dcvel, cinert_cvel) + ek.math.spatial_cross_dual(cvel, cinert_dcvel)
    Dcfrcbody_out[wid, bodyid, dofid] = term1 + term2


@ek.kernel
def deriv_rne_cfrcbody_backward(
    body_parentid: ek.array[ek.int32],
    body_tree_: ek.array[ek.int32],
    Dcfrcbody_out: ek.array3d[ek.spatial_vector],
):
    wid, nodeid, dofid = ek.tid()
    bodyid = body_tree_[nodeid]
    parentid = body_parentid[bodyid]
    value = Dcfrcbody_out[wid, bodyid, dofid]
    ek.intrinsic.atomic_add(Dcfrcbody_out[wid, parentid], dofid, value)


@ek.kernel
def deriv_rne_cvel_cdof_dot(
    body_parentid: ek.array[ek.int32],
    body_jntnum: ek.array[ek.int32],
    body_jntadr: ek.array[ek.int32],
    body_dofadr: ek.array[ek.int32],
    jnt_type: ek.array[ek.int32],
    cdof_in: ek.array2d[ek.spatial_vector],
    body_tree_: ek.array[ek.int32],
    Dcvel_out: ek.array3d[ek.spatial_vector],
    Dcdof_dot_out: ek.array3d[ek.spatial_vector],
):
    wid, nodeid, dofid = ek.tid()

    bodyid = body_tree_[nodeid]
    dofadr = body_dofadr[bodyid]
    jntid = body_jntadr[bodyid]
    jntnum = body_jntnum[bodyid]
    parentid = body_parentid[bodyid]
    cvel_k = Dcvel_out[wid, parentid, dofid]

    if jntnum == 0:
        Dcvel_out[wid, bodyid, dofid] = cvel_k
        return

    dof_i = dofadr
    j = jntid
    while j < jntid + jntnum:
        jnttype = jnt_type[j]
        if jnttype == 0:
            if dofid >= dof_i and dofid < dof_i + 3:
                cvel_k = cvel_k + cdof_in[wid, dofid]
            Dcdof_dot_out[wid, dof_i + 3, dofid] = ek.math.spatial_cross(cvel_k, cdof_in[wid, dof_i + 3])
            Dcdof_dot_out[wid, dof_i + 4, dofid] = ek.math.spatial_cross(cvel_k, cdof_in[wid, dof_i + 4])
            Dcdof_dot_out[wid, dof_i + 5, dofid] = ek.math.spatial_cross(cvel_k, cdof_in[wid, dof_i + 5])
            if dofid >= dof_i + 3 and dofid < dof_i + 6:
                cvel_k = cvel_k + cdof_in[wid, dofid]
            dof_i += 6
        elif jnttype == 1:
            Dcdof_dot_out[wid, dof_i + 0, dofid] = ek.math.spatial_cross(cvel_k, cdof_in[wid, dof_i + 0])
            Dcdof_dot_out[wid, dof_i + 1, dofid] = ek.math.spatial_cross(cvel_k, cdof_in[wid, dof_i + 1])
            Dcdof_dot_out[wid, dof_i + 2, dofid] = ek.math.spatial_cross(cvel_k, cdof_in[wid, dof_i + 2])
            if dofid >= dof_i and dofid < dof_i + 3:
                cvel_k = cvel_k + cdof_in[wid, dofid]
            dof_i += 3
        else:
            Dcdof_dot_out[wid, dof_i, dofid] = ek.math.spatial_cross(cvel_k, cdof_in[wid, dof_i])
            if dofid == dof_i:
                cvel_k = cvel_k + cdof_in[wid, dofid]
            dof_i += 1
        j += 1

    Dcvel_out[wid, bodyid, dofid] = cvel_k








def _deriv_rne_vel_core(
    m: Model,
    d: Data,
    out: ek.array2d[ek.float32],
    dcvel: object,
    dcdof_dot: object,
    dcacc: object,
    dcfrcbody: object,
    flg_subtract: bool = False,
) -> None:
    if not isinstance(out, ek.EkArray):
        raise TypeError("deriv_rne_vel out must be an Ektro array")
    expected_shape = (int(d.nworld), int(m.nD))
    if out.shape != expected_shape:
        raise ValueError(f"deriv_rne_vel out shape is {out.shape}, expected {expected_shape}")
    if out.dtype is not ek.float32:
        raise TypeError(f"deriv_rne_vel out dtype is {out.dtype}, expected {ek.float32}")

    nworld = int(d.nworld)
    nv = int(m.nv)
    elem_count = int(m.nD)
    if nv == 0 or elem_count == 0:
        return
    if m.qD_fullm_i.shape != (elem_count,) or m.qD_fullm_j.shape != (elem_count,):
        raise ValueError("deriv_rne_vel requires qD_fullm_i/qD_fullm_j with shape (nD,)")

    device = str(out.device)
    for body_tree in m.body_tree:
        node_count = int(body_tree.shape[0])
        if node_count == 0:
            continue
        ek.launch(
            deriv_rne_cvel_cdof_dot,
            args=[
                m.body_parentid,
                m.body_jntnum,
                m.body_jntadr,
                m.body_dofadr,
                m.jnt_type,
                d.cdof,
                body_tree,
                dcvel,
                dcdof_dot,
            ],
            device=device,
            dim=(nworld, node_count, nv),
        )

    for body_tree in m.body_tree:
        node_count = int(body_tree.shape[0])
        if node_count == 0:
            continue
        ek.launch(
            deriv_rne_cacc_cfrcbody_forward,
            args=[
                m.body_parentid,
                m.body_dofnum,
                m.body_dofadr,
                d.qvel,
                d.cinert,
                d.cvel,
                d.cdof_dot,
                body_tree,
                dcvel,
                dcdof_dot,
                dcacc,
                dcfrcbody,
            ],
            device=device,
            dim=(nworld, node_count, nv),
        )

    for body_tree in reversed(m.body_tree):
        node_count = int(body_tree.shape[0])
        if node_count == 0:
            continue
        ek.launch(
            deriv_rne_cfrcbody_backward,
            args=[m.body_parentid, body_tree, dcfrcbody],
            device=device,
            dim=(nworld, node_count, nv),
        )

    ek.launch(
        deriv_rne_body2jnt_sparse,
        args=[
            m.dof_bodyid,
            d.cdof,
            m.opt.timestep,
            m.qD_fullm_i,
            m.qD_fullm_j,
            dcfrcbody,
            bool(flg_subtract),
            out,
        ],
        device=device,
        dim=(nworld, elem_count),
    )


def deriv_rne_vel(
    m: Model,
    d: Data,
    out: ek.array2d[ek.float32],
    flg_subtract: bool = False,
) -> None:
    """Accumulate the analytical RNE velocity derivative on the formal device."""

    nworld = int(d.nworld)
    nbody = int(m.nbody)
    nv = int(m.nv)
    if nv == 0 or int(m.nD) == 0:
        return
    device = str(out.device)
    key = (id(d), device, nworld, nbody, nv)
    cached = _RNE_VEL_WORKSPACE_CACHE.get(key)
    if cached is not None and cached[0]() is d:
        dcvel, dcdof_dot, dcacc, dcfrcbody = cached[1]
    else:
        workspace = (
            ek.zeros((nworld, nbody, nv), dtype=ek.spatial_vector, device=device),
            ek.zeros((nworld, nv, nv), dtype=ek.spatial_vector, device=device),
            ek.zeros((nworld, nbody, nv), dtype=ek.spatial_vector, device=device),
            ek.zeros((nworld, nbody, nv), dtype=ek.spatial_vector, device=device),
        )
        _RNE_VEL_WORKSPACE_CACHE[key] = (
            weakref.ref(
                d,
                lambda ref, key=key, cache=_RNE_VEL_WORKSPACE_CACHE: cache.pop(key, None),
            ),
            workspace,
        )
        dcvel, dcdof_dot, dcacc, dcfrcbody = workspace
    _deriv_rne_vel_core(
        m,
        d,
        out,
        dcvel,
        dcdof_dot,
        dcacc,
        dcfrcbody,
        flg_subtract,
    )




@event_scope
def deriv_smooth_vel(m: Model, d: Data, out: ek.array2d[ek.float32]) -> None:
    """Analytical derivative of smooth forces w.r.t. velocities."""
    Mi = m.M_fullm_i
    Mj = m.M_fullm_j
    device = str(out.device)
    nworld = int(d.nworld)

    if ~(int(m.opt.disableflags) & (int(DisableBit.ACTUATION) | int(DisableBit.DAMPER))):
        ek.memset_zero(out)
        if int(m.nu) > 0 and not (int(m.opt.disableflags) & int(DisableBit.ACTUATION)):
            key = (id(d), device, nworld, int(m.nu))
            cached_vel = _SMOOTH_VEL_WORKSPACE_CACHE.get(key)
            if cached_vel is not None and cached_vel[0]() is d:
                vel = cached_vel[1]
            else:
                vel = ek.empty((nworld, int(m.nu)), dtype=ek.float32, device=device)
                _SMOOTH_VEL_WORKSPACE_CACHE[key] = (
                    weakref.ref(d, lambda ref, key=key, cache=_SMOOTH_VEL_WORKSPACE_CACHE: cache.pop(key, None)),
                    vel,
                )
            ek.launch(
                _qderiv_actuator_passive_vel,
                args=[
                    m.opt.timestep,
                    m.actuator_dyntype,
                    m.actuator_gaintype,
                    m.actuator_biastype,
                    m.actuator_actadr,
                    m.actuator_actnum,
                    m.actuator_forcelimited,
                    m.actuator_actlimited,
                    m.actuator_dynprm,
                    m.actuator_gainprm,
                    m.actuator_biasprm,
                    m.actuator_actearly,
                    m.actuator_forcerange,
                    m.actuator_actrange,
                    d.act,
                    d.ctrl,
                    d.act_dot,
                    d.actuator_force,
                    vel,
                ],
                device=device,
                dim=(nworld, int(m.nu)),
            )
            ek.launch(
                _qderiv_actuator_passive_actuation_sparse,
                args=[
                    m.M_elemid,
                    d.moment_rownnz,
                    d.moment_rowadr,
                    d.moment_colind,
                    d.actuator_moment,
                    vel,
                    out,
                ],
                device=device,
                dim=(nworld, int(m.nu)),
            )
        ek.launch(
            _qderiv_actuator_passive,
            args=[
                m.opt.timestep,
                int(m.opt.disableflags),
                m.dof_damping,
                m.dof_dampingpoly,
                m.M_elemid,
                d.qvel,
                d.M,
                Mi,
                Mj,
                out,
                out,
            ],
            device=device,
            dim=(nworld, int(Mi.size)),
        )
    else:
        ek.copy(out, d.M)

    if not (int(m.opt.disableflags) & int(DisableBit.DAMPER)):
        ek.launch(
            _qderiv_tendon_damping,
            args=[
                int(m.ntendon),
                m.opt.timestep,
                m.ten_J_rownnz,
                m.ten_J_rowadr,
                m.ten_J_colind,
                m.tendon_damping,
                m.tendon_dampingpoly,
                m.M_elemid,
                d.ten_J,
                d.ten_velocity,
                Mi,
                Mj,
                out,
            ],
            device=device,
            dim=(nworld, int(Mi.size)),
        )
