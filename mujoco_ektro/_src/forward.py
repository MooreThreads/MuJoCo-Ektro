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
from ektro._src.runtime.graph import capture_is_active as _capture_is_active
from mujoco_ektro._src import collision_driver
from mujoco_ektro._src import constraint
from mujoco_ektro._src import derivative
from mujoco_ektro._src import history
from mujoco_ektro._src import island
from mujoco_ektro._src import passive
from mujoco_ektro._src import sensor
from mujoco_ektro._src import sleep
from mujoco_ektro._src import smooth
from mujoco_ektro._src import solver
from mujoco_ektro._src import support
from mujoco_ektro._src.util_misc import dcmotor_slots
from mujoco_ektro._src.util_misc import dcmotor_voltage
from mujoco_ektro._src.util_misc import lugre_stribeck
from mujoco_ektro._src.util_misc import muscle_dynamics
from mujoco_ektro._src.util_misc import muscle_gain
from mujoco_ektro._src.util_misc import muscle_bias
from mujoco_ektro._src.util_misc import _poly_force_deriv
from mujoco_ektro._src.types import Data
from mujoco_ektro._src.types import BiasType
from mujoco_ektro._src.types import DisableBit
from mujoco_ektro._src.types import DynType
from mujoco_ektro._src.types import EnableBit
from mujoco_ektro._src.types import GainType
from mujoco_ektro._src.types import IntegratorType
from mujoco_ektro._src.types import JointType
from mujoco_ektro._src.types import MJ_MINVAL
from mujoco_ektro._src.types import Model
from mujoco_ektro._src.types import TrnType
from mujoco_ektro._src.types import vec10
from mujoco_ektro._src.warp_util import cache_kernel

_STEP_RUNTIME_FAMILIES = (
    "forward",
    "history",
    "collision",
    "constraint",
    "island",
    "solver",
    "support",
    "passive",
    "smooth",
    "derivative",
    "sleep",
    "sensor",
)

_EULER_WORKSPACE_CACHE: dict[
    tuple[int, int, str, int, int],
    tuple[weakref.ReferenceType[Data], tuple[ek.EkArray, ...]],
] = {}
_IMPLICIT_WORKSPACE_CACHE: dict[
    tuple[int, str, int, int, int],
    tuple[weakref.ReferenceType[Data], tuple[ek.EkArray, ...]],
] = {}


@ek.func
def _normalize3_forward(value: ek.vec3) -> ek.vec3:
    norm = ek.math.sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2])
    if norm == 0.0:
        return ek.vec3(0.0, 0.0, 0.0)
    return value / norm


@ek.func
def _normalize4_forward(value: ek.vec4) -> ek.vec4:
    norm = ek.math.sqrt(
        value[0] * value[0]
        + value[1] * value[1]
        + value[2] * value[2]
        + value[3] * value[3]
    )
    if norm == 0.0:
        return ek.vec4(0.0, 0.0, 0.0, 0.0)
    return value / norm


@ek.func
def _mul_quat_wxyz_forward(left: ek.vec4, right: ek.vec4) -> ek.vec4:
    return ek.vec4(
        left[0] * right[0] - left[1] * right[1] - left[2] * right[2] - left[3] * right[3],
        left[0] * right[1] + left[1] * right[0] + left[2] * right[3] - left[3] * right[2],
        left[0] * right[2] - left[1] * right[3] + left[2] * right[0] + left[3] * right[1],
        left[0] * right[3] + left[1] * right[2] - left[2] * right[1] + left[3] * right[0],
    )


@ek.func
def _axis_angle_to_quat_wxyz_forward(axis: ek.vec3, angle: ek.float32) -> ek.vec4:
    half_angle = angle * 0.5
    sin_half = ek.math.sin(half_angle)
    cos_half = ek.math.cos(half_angle)
    return ek.vec4(cos_half, axis[0] * sin_half, axis[1] * sin_half, axis[2] * sin_half)


@ek.func
def _quat_integrate_wxyz(quat: ek.vec4, angular_velocity: ek.vec3, timestep: ek.float32) -> ek.vec4:
    norm = ek.math.sqrt(
        angular_velocity[0] * angular_velocity[0]
        + angular_velocity[1] * angular_velocity[1]
        + angular_velocity[2] * angular_velocity[2]
    )
    axis = _normalize3_forward(angular_velocity)
    angle = timestep * norm
    quat_delta = _axis_angle_to_quat_wxyz_forward(axis, angle)
    quat_norm = _normalize4_forward(quat)
    return _normalize4_forward(_mul_quat_wxyz_forward(quat_norm, quat_delta))


@ek.func
def _next_act_forward(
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
def _safe_div_forward(num: ek.float32, den: ek.float32) -> ek.float32:
    return num / ek.math.max(MJ_MINVAL, den)


@ek.func
def _sigmoid_forward(x: ek.float32) -> ek.float32:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x * x * x * (3.0 * x * (2.0 * x - 5.0) + 10.0)


@ek.kernel
def _actuator_force(
    na: int,
    opt_timestep: ek.array[ek.float32],
    actuator_dyntype: ek.array[ek.int32],
    actuator_gaintype: ek.array[ek.int32],
    actuator_biastype: ek.array[ek.int32],
    actuator_actadr: ek.array[ek.int32],
    actuator_actnum: ek.array[ek.int32],
    actuator_ctrllimited: ek.array[bool],
    actuator_forcelimited: ek.array[bool],
    actuator_actlimited: ek.array[bool],
    actuator_dynprm: ek.array2d[vec10],
    actuator_gainprm: ek.array2d[vec10],
    actuator_biasprm: ek.array2d[vec10],
    actuator_actearly: ek.array[bool],
    actuator_ctrlrange: ek.array2d[ek.vec2],
    actuator_forcerange: ek.array2d[ek.vec2],
    actuator_actrange: ek.array2d[ek.vec2],
    actuator_acc0: ek.array2d[ek.float32],
    actuator_lengthrange: ek.array2d[ek.vec2],
    act_in: ek.array2d[ek.float32],
    ctrl_in: ek.array2d[ek.float32],
    actuator_length_in: ek.array2d[ek.float32],
    actuator_velocity_in: ek.array2d[ek.float32],
    dsbl_clampctrl: int,
    act_dot_out: ek.array2d[ek.float32],
    actuator_force_out: ek.array2d[ek.float32],
):
    worldid, uid = ek.tid()
    timestep = opt_timestep[worldid % opt_timestep.shape[0]]
    dynprm_row = worldid % actuator_dynprm.shape[0]
    gainprm_row = worldid % actuator_gainprm.shape[0]
    biasprm_row = worldid % actuator_biasprm.shape[0]
    actrange_row = worldid % actuator_actrange.shape[0]
    ctrlrange_row = worldid % actuator_ctrlrange.shape[0]
    lengthrange_row = worldid % actuator_lengthrange.shape[0]
    acc0_row = worldid % actuator_acc0.shape[0]

    ctrl = ctrl_in[worldid, uid]
    if actuator_ctrllimited[uid] and dsbl_clampctrl == 0:
        ctrlrange = actuator_ctrlrange[ctrlrange_row, uid]
        ctrl = ek.math.clamp(ctrl, ctrlrange[0], ctrlrange[1])
    ctrl_act = ctrl

    act_first = actuator_actadr[uid]
    act_last = act_first
    dyntype = actuator_dyntype[uid]
    dynprm = vec10(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    gainprm = actuator_gainprm[gainprm_row, uid]
    biasprm = actuator_biasprm[biasprm_row, uid]
    act_dot = ek.float32(0.0)

    if na != 0 and act_first >= 0:
        act_last = act_first + actuator_actnum[uid] - 1
        dynprm = actuator_dynprm[dynprm_row, uid]
        if dyntype == DynType.INTEGRATOR:
            act_dot = ctrl
        elif dyntype == DynType.FILTER or dyntype == DynType.FILTEREXACT:
            act = act_in[worldid, act_last]
            act_dot = _safe_div_forward(ctrl - act, dynprm[0])
        elif dyntype == DynType.MUSCLE:
            act = act_in[worldid, act_last]
            act_dot = muscle_dynamics(ctrl, act, dynprm)
        elif dyntype == DynType.DCMOTOR:
            adr = act_first
            slot_slew = dcmotor_slots(dynprm, gainprm)[0]
            slot_integral = dcmotor_slots(dynprm, gainprm)[1]
            slot_temperature = dcmotor_slots(dynprm, gainprm)[2]
            slot_bristle = dcmotor_slots(dynprm, gainprm)[3]
            slot_current = dcmotor_slots(dynprm, gainprm)[4]
            x_i = ek.float32(0.0)

            if slot_slew >= 0:
                u_prev = act_in[worldid, adr]
                slew = dynprm[7] * timestep
                u_eff = ek.math.clamp(ctrl, u_prev - slew, u_prev + slew)
                act_dot = (u_eff - u_prev) / timestep
                act_dot_out[worldid, adr] = act_dot
                ctrl = u_eff
                adr += 1

            if slot_integral >= 0:
                x_i = act_in[worldid, adr]
                input_mode = ek.int32(gainprm[8])
                imax = dynprm[8]
                act_dot = ctrl
                if input_mode == 1:
                    act_dot = ctrl - actuator_length_in[worldid, uid]
                if imax > 0.0:
                    if x_i >= imax:
                        act_dot = ek.math.min(act_dot, 0.0)
                    elif x_i <= -imax:
                        act_dot = ek.math.max(act_dot, 0.0)
                act_dot_out[worldid, adr] = act_dot
                adr += 1

            voltage = dcmotor_voltage(
                ctrl,
                actuator_length_in[worldid, uid],
                actuator_velocity_in[worldid, uid],
                x_i,
                gainprm,
            )
            resistance = gainprm[0]
            torque_constant = gainprm[1]
            te = ek.math.max(MJ_MINVAL, dynprm[0])

            if slot_temperature >= 0:
                temperature = act_in[worldid, adr]
                effective_resistance = resistance * (1.0 + gainprm[2] * (temperature + dynprm[4] - gainprm[3]))
                current = (voltage - torque_constant * actuator_velocity_in[worldid, uid]) / effective_resistance
                if slot_current >= 0:
                    current = act_in[worldid, act_last]
                act_dot = (effective_resistance * current * current - temperature / dynprm[2]) / dynprm[3]
                act_dot_out[worldid, adr] = act_dot
                adr += 1
                resistance = effective_resistance

            if slot_bristle >= 0:
                velocity = actuator_velocity_in[worldid, uid]
                friction = lugre_stribeck(velocity, biasprm[3], biasprm[4], biasprm[5])
                bristle = act_in[worldid, adr]
                rate = -dynprm[5] * ek.math.abs(velocity) / ek.math.max(MJ_MINVAL, friction)
                act_dot = rate * bristle + velocity
                act_dot_out[worldid, adr] = act_dot
                adr += 1

            if slot_current >= 0:
                dimax = dynprm[1]
                act_dot = (
                    voltage / resistance
                    - torque_constant / resistance * actuator_velocity_in[worldid, uid]
                    - act_in[worldid, act_last]
                ) / te
                if dimax > 0.0:
                    act_dot = ek.math.clamp(act_dot, -dimax, dimax)
                act_dot_out[worldid, act_last] = act_dot

        act_dot_out[worldid, act_last] = act_dot

        if actuator_actearly[uid]:
            act = act_in[worldid, act_last]
            if dyntype == DynType.DCMOTOR:
                slots_current = dcmotor_slots(dynprm, gainprm)[4]
                slots_bristle = dcmotor_slots(dynprm, gainprm)[3]
                slots_integral = dcmotor_slots(dynprm, gainprm)[1]
                offset = actuator_actnum[uid] - 1
                if offset == slots_current:
                    te = ek.math.max(MJ_MINVAL, dynprm[0])
                    ctrl_act = act + act_dot * te * (1.0 - ek.math.exp(-timestep / te))
                elif offset == slots_bristle:
                    velocity = actuator_velocity_in[worldid, uid]
                    friction = lugre_stribeck(velocity, biasprm[3], biasprm[4], biasprm[5])
                    rate = -dynprm[5] * ek.math.abs(velocity) / ek.math.max(MJ_MINVAL, friction)
                    exp_ah = ek.math.exp(rate * timestep)
                    int_h = timestep
                    if ek.math.abs(rate) > MJ_MINVAL:
                        int_h = (exp_ah - 1.0) / rate
                    ctrl_act = exp_ah * act + int_h * velocity
                elif offset == slots_integral:
                    ctrl_act = act + act_dot * timestep
                    imax = dynprm[8]
                    if imax > 0.0:
                        ctrl_act = ek.math.clamp(ctrl_act, -imax, imax)
                else:
                    ctrl_act = act + act_dot * timestep
                if actuator_actlimited[uid]:
                    actrange = actuator_actrange[actrange_row, uid]
                    ctrl_act = ek.math.clamp(ctrl_act, actrange[0], actrange[1])
            else:
                ctrl_act = _next_act_forward(
                    timestep,
                    dyntype,
                    dynprm,
                    actuator_actrange[actrange_row, uid],
                    act,
                    act_dot,
                    1.0,
                    actuator_actlimited[uid],
                )
        else:
            ctrl_act = act_in[worldid, act_last]

    length = actuator_length_in[worldid, uid]
    velocity = actuator_velocity_in[worldid, uid]
    gaintype = actuator_gaintype[uid]
    gain = ek.float32(0.0)
    if gaintype == GainType.FIXED:
        gain = gainprm[0]
    elif gaintype == GainType.AFFINE:
        gain = gainprm[0] + gainprm[1] * length + gainprm[2] * velocity
    elif gaintype == GainType.MUSCLE:
        gain = muscle_gain(
            length,
            velocity,
            actuator_lengthrange[lengthrange_row, uid],
            actuator_acc0[acc0_row, uid],
            gainprm,
        )
    elif gaintype == GainType.DCMOTOR:
        resistance = gainprm[0]
        torque_constant = gainprm[1]
        te = dynprm[0]
        slot_temperature = dcmotor_slots(dynprm, gainprm)[2]
        slot_integral = dcmotor_slots(dynprm, gainprm)[1]
        if slot_temperature >= 0:
            temperature = act_in[worldid, act_first + slot_temperature]
            resistance = resistance * (1.0 + gainprm[2] * (temperature + dynprm[4] - gainprm[3]))
        if te > 0.0:
            gain = torque_constant
        else:
            gain = _safe_div_forward(torque_constant, resistance)
            input_mode = ek.int32(gainprm[8])
            if input_mode > 0:
                x_i = ek.float32(0.0)
                if slot_integral >= 0:
                    x_i = act_in[worldid, act_first + slot_integral]
                ctrl_act = dcmotor_voltage(ctrl, length, velocity, x_i, gainprm)
            else:
                ctrl_act = ctrl

    biastype = actuator_biastype[uid]
    bias = ek.float32(0.0)
    if biastype == BiasType.AFFINE:
        bias = biasprm[0] + biasprm[1] * length + biasprm[2] * velocity
    elif biastype == BiasType.MUSCLE:
        bias = muscle_bias(
            length,
            actuator_lengthrange[lengthrange_row, uid],
            actuator_acc0[acc0_row, uid],
            biasprm,
        )
    elif biastype == BiasType.DCMOTOR:
        if dynprm[0] <= 0.0:
            bias = bias - gain * gainprm[1] * velocity

    force = gain * ctrl_act + bias
    if actuator_forcelimited[uid]:
        forcerange = actuator_forcerange[worldid % actuator_forcerange.shape[0], uid]
        force = ek.math.clamp(force, forcerange[0], forcerange[1])

    if biastype == BiasType.DCMOTOR:
        amplitude = biasprm[0]
        if amplitude != 0.0:
            force = force + amplitude * ek.math.sin(biasprm[1] * length + biasprm[2])
        sigma0 = dynprm[5]
        if sigma0 > 0.0:
            slot_bristle = dcmotor_slots(dynprm, gainprm)[3]
            adr = act_first + slot_bristle
            force = force - (sigma0 * act_in[worldid, adr] + dynprm[6] * act_dot_out[worldid, adr])

    actuator_force_out[worldid, uid] = force


@ek.kernel
def _actuator_velocity(
    qvel_in: ek.array2d[ek.float32],
    moment_rownnz_in: ek.array2d[ek.int32],
    moment_rowadr_in: ek.array2d[ek.int32],
    moment_colind_in: ek.array2d[ek.int32],
    actuator_moment_in: ek.array2d[ek.float32],
    actuator_velocity_out: ek.array2d[ek.float32],
):
    wid, actid = ek.tid()
    rownnz = moment_rownnz_in[wid, actid]
    rowadr = moment_rowadr_in[wid, actid]
    velocity = ek.float32(0.0)
    i = 0
    while i < rownnz:
        sparseid = rowadr + i
        colind = moment_colind_in[wid, sparseid]
        velocity = velocity + actuator_moment_in[wid, sparseid] * qvel_in[wid, colind]
        i += 1
    actuator_velocity_out[wid, actid] = velocity


@ek.kernel
def _next_activation(
    opt_timestep: ek.array[ek.float32],
    actuator_dyntype: ek.array[ek.int32],
    actuator_actadr: ek.array[ek.int32],
    actuator_actnum: ek.array[ek.int32],
    actuator_actlimited: ek.array[bool],
    actuator_dynprm: ek.array2d[vec10],
    actuator_gainprm: ek.array2d[vec10],
    actuator_biasprm: ek.array2d[vec10],
    actuator_actrange: ek.array2d[ek.vec2],
    act_in: ek.array2d[ek.float32],
    act_dot_in: ek.array2d[ek.float32],
    actuator_velocity_in: ek.array2d[ek.float32],
    act_dot_scale: float,
    limit: bool,
    act_out: ek.array2d[ek.float32],
):
    wid, uid = ek.tid()
    timestep = opt_timestep[wid % opt_timestep.shape[0]]
    dynprm_row = wid % actuator_dynprm.shape[0]
    actrange_row = wid % actuator_actrange.shape[0]
    gainprm_row = wid % actuator_gainprm.shape[0]
    biasprm_row = wid % actuator_biasprm.shape[0]
    actadr = actuator_actadr[uid]
    actnum = actuator_actnum[uid]
    dyntype = actuator_dyntype[uid]

    if dyntype == DynType.DCMOTOR:
        dynprm = actuator_dynprm[dynprm_row, uid]
        gainprm = actuator_gainprm[gainprm_row, uid]
        biasprm = actuator_biasprm[biasprm_row, uid]
        slot_integral = dcmotor_slots(dynprm, gainprm)[1]
        slot_bristle = dcmotor_slots(dynprm, gainprm)[3]
        slot_current = dcmotor_slots(dynprm, gainprm)[4]
        actid = actadr
        while actid < actadr + actnum:
            offset = actid - actadr
            act = act_in[wid, actid]
            act_dot = act_dot_in[wid, actid]
            if offset == slot_current:
                te = ek.math.max(MJ_MINVAL, dynprm[0])
                decay = 1.0 - ek.math.exp(-timestep / te)
                act = act + act_dot * te * decay
            elif offset == slot_bristle:
                velocity = actuator_velocity_in[wid, uid]
                friction = lugre_stribeck(velocity, biasprm[3], biasprm[4], biasprm[5])
                a = -dynprm[5] * ek.math.abs(velocity) / ek.math.max(MJ_MINVAL, friction)
                exp_ah = ek.math.exp(a * timestep)
                int_h = timestep
                if ek.math.abs(a) > MJ_MINVAL:
                    int_h = (exp_ah - 1.0) / a
                act = exp_ah * act + int_h * velocity
            elif offset == slot_integral:
                act = act + act_dot * timestep
                imax = dynprm[8]
                if imax > 0.0:
                    act = ek.math.clamp(act, -imax, imax)
            else:
                act = act + act_dot * timestep
            act_out[wid, actid] = act
            actid += 1
        return

    actid = actadr
    while actid < actadr + actnum:
        clamp = limit and actuator_actlimited[uid]
        act_out[wid, actid] = _next_act_forward(
            timestep,
            dyntype,
            actuator_dynprm[dynprm_row, uid],
            actuator_actrange[actrange_row, uid],
            act_in[wid, actid],
            act_dot_in[wid, actid],
            ek.float32(act_dot_scale),
            clamp,
        )
        actid += 1


@ek.kernel
def _compute_damping_deriv(
    dof_damping: ek.array2d[ek.float32],
    dof_dampingpoly: ek.array2d[ek.vec2],
    qvel_in: ek.array2d[ek.float32],
    deriv_out: ek.array2d[ek.float32],
):
    wid, dofid = ek.tid()
    damping_row = wid % dof_damping.shape[0]
    poly_row = wid % dof_dampingpoly.shape[0]
    deriv_out[wid, dofid] = _poly_force_deriv(
        dof_damping[damping_row, dofid],
        dof_dampingpoly[poly_row, dofid],
        qvel_in[wid, dofid],
        1,
    )


@ek.kernel
def _euler_damp_qfrc(
    opt_timestep: ek.array[ek.float32],
    M_rownnz: ek.array[ek.int32],
    M_rowadr: ek.array[ek.int32],
    damp_deriv: ek.array2d[ek.float32],
    M_integration_out: ek.array2d[ek.float32],
):
    wid, dofid = ek.tid()
    adr = M_rowadr[dofid] + M_rownnz[dofid] - 1
    delta = opt_timestep[wid % opt_timestep.shape[0]] * damp_deriv[wid, dofid]
    M_integration_out[wid, adr] = M_integration_out[wid, adr] + delta


@ek.kernel
def _euler_damp_qfrc_copy_graph(
    opt_timestep: ek.array[ek.float32],
    M_rownnz: ek.array[ek.int32],
    M_rowadr: ek.array[ek.int32],
    damp_deriv: ek.array2d[ek.float32],
    M_in: ek.array2d[ek.float32],
    M_integration_out: ek.array2d[ek.float32],
):
    wid, dofid = ek.tid()
    row_adr = M_rowadr[dofid]
    row_nnz = M_rownnz[dofid]
    for step in range(row_nnz):
        M_integration_out[wid, row_adr + step] = M_in[wid, row_adr + step]
    diagonal = row_adr + row_nnz - 1
    delta = opt_timestep[wid % opt_timestep.shape[0]] * damp_deriv[wid, dofid]
    M_integration_out[wid, diagonal] = M_integration_out[wid, diagonal] + delta


@ek.kernel
def _map_m2d(
    mapM2D: ek.array[ek.int32],
    qH_M: ek.array2d[ek.float32],
    qLU_out: ek.array2d[ek.float32],
):
    wid, elemid = ek.tid()
    m_idx = mapM2D[elemid]
    if m_idx >= 0:
        qLU_out[wid, elemid] = qH_M[wid, m_idx]
    else:
        qLU_out[wid, elemid] = 0.0


@ek.kernel
def _next_position(
    opt_timestep: ek.array[ek.float32],
    jnt_type: ek.array[ek.int32],
    jnt_qposadr: ek.array[ek.int32],
    jnt_dofadr: ek.array[ek.int32],
    qpos_in: ek.array2d[ek.float32],
    qvel_in: ek.array2d[ek.float32],
    qvel_scale_in: float,
    qpos_out: ek.array2d[ek.float32],
):
    wid, jntid = ek.tid()
    timestep = opt_timestep[wid % opt_timestep.shape[0]]
    scale = ek.float32(qvel_scale_in)
    joint_type = jnt_type[jntid]
    qpos_adr = jnt_qposadr[jntid]
    dof_adr = jnt_dofadr[jntid]

    if joint_type == JointType.FREE:
        qpos_out[wid, qpos_adr + 0] = qpos_in[wid, qpos_adr + 0] + timestep * qvel_in[wid, dof_adr + 0] * scale
        qpos_out[wid, qpos_adr + 1] = qpos_in[wid, qpos_adr + 1] + timestep * qvel_in[wid, dof_adr + 1] * scale
        qpos_out[wid, qpos_adr + 2] = qpos_in[wid, qpos_adr + 2] + timestep * qvel_in[wid, dof_adr + 2] * scale
        quat = ek.vec4(
            qpos_in[wid, qpos_adr + 3],
            qpos_in[wid, qpos_adr + 4],
            qpos_in[wid, qpos_adr + 5],
            qpos_in[wid, qpos_adr + 6],
        )
        angular_velocity = ek.vec3(
            qvel_in[wid, dof_adr + 3] * scale,
            qvel_in[wid, dof_adr + 4] * scale,
            qvel_in[wid, dof_adr + 5] * scale,
        )
        qpos_quat = _quat_integrate_wxyz(quat, angular_velocity, timestep)
        qpos_out[wid, qpos_adr + 3] = qpos_quat[0]
        qpos_out[wid, qpos_adr + 4] = qpos_quat[1]
        qpos_out[wid, qpos_adr + 5] = qpos_quat[2]
        qpos_out[wid, qpos_adr + 6] = qpos_quat[3]
    elif joint_type == JointType.BALL:
        quat = ek.vec4(
            qpos_in[wid, qpos_adr + 0],
            qpos_in[wid, qpos_adr + 1],
            qpos_in[wid, qpos_adr + 2],
            qpos_in[wid, qpos_adr + 3],
        )
        angular_velocity = ek.vec3(
            qvel_in[wid, dof_adr + 0] * scale,
            qvel_in[wid, dof_adr + 1] * scale,
            qvel_in[wid, dof_adr + 2] * scale,
        )
        qpos_quat = _quat_integrate_wxyz(quat, angular_velocity, timestep)
        qpos_out[wid, qpos_adr + 0] = qpos_quat[0]
        qpos_out[wid, qpos_adr + 1] = qpos_quat[1]
        qpos_out[wid, qpos_adr + 2] = qpos_quat[2]
        qpos_out[wid, qpos_adr + 3] = qpos_quat[3]
    else:
        qpos_out[wid, qpos_adr] = qpos_in[wid, qpos_adr] + timestep * qvel_in[wid, dof_adr] * scale


@ek.kernel
def _next_time(
    opt_timestep: ek.array[ek.float32],
    is_sparse: bool,
    nefc_in: ek.array[ek.int32],
    time_in: ek.array[ek.float32],
    efc_J_rownnz_in: ek.array2d[ek.int32],
    efc_J_rowadr_in: ek.array2d[ek.int32],
    nworld_in: int,
    naconmax_in: int,
    njmax_in: int,
    njmax_nnz_in: int,
    nacon_in: ek.array[ek.int32],
    ncollision_in: ek.array[ek.int32],
    time_out: ek.array[ek.float32],
):
    wid = ek.tid()
    time_out[wid] = time_in[wid] + opt_timestep[wid % opt_timestep.shape[0]]

    # Warp reports capacity overflows from this kernel.  Ektro currently has no
    # device printf, but keep the same inputs and evaluate the same bounds so the
    # launch contract remains aligned.
    nefc = nefc_in[wid]
    if nefc > 0 and is_sparse:
        efcid = nefc
        if njmax_in < efcid:
            efcid = njmax_in
        efcid = efcid - 1
        if efcid >= 0:
            efc_nnz = efc_J_rowadr_in[wid, efcid] + efc_J_rownnz_in[wid, efcid]
            _ = efc_nnz > njmax_nnz_in
    if wid == 0:
        _ = ncollision_in[0] > naconmax_in
        _ = nacon_in[0] > naconmax_in
        _ = nworld_in


@ek.kernel
def _next_velocity(
    opt_timestep: ek.array[ek.float32],
    qvel_in: ek.array2d[ek.float32],
    qacc_in: ek.array2d[ek.float32],
    qacc_scale_in: float,
    qvel_out: ek.array2d[ek.float32],
):
    wid, dofid = ek.tid()
    timestep = opt_timestep[wid % opt_timestep.shape[0]]
    qvel_out[wid, dofid] = qvel_in[wid, dofid] + qacc_scale_in * qacc_in[wid, dofid] * timestep


@ek.kernel
def _qfrc_actuator(
    moment_rownnz_in: ek.array2d[ek.int32],
    moment_rowadr_in: ek.array2d[ek.int32],
    moment_colind_in: ek.array2d[ek.int32],
    actuator_moment_in: ek.array2d[ek.float32],
    actuator_force_in: ek.array2d[ek.float32],
    qfrc_actuator_out: ek.array2d[ek.float32],
):
    """Accumulate actuator moments into generalized force, matching Warp."""

    worldid, actid = ek.tid()
    rownnz = moment_rownnz_in[worldid, actid]
    rowadr = moment_rowadr_in[worldid, actid]
    for index in range(rownnz):
        sparseid = rowadr + index
        dofid = moment_colind_in[worldid, sparseid]
        value = actuator_moment_in[worldid, sparseid] * actuator_force_in[worldid, actid]
        ek.intrinsic.atomic_add(qfrc_actuator_out[worldid], dofid, value)


@ek.kernel
def _qfrc_actuator_gravcomp_limits(
    ngravcomp: int,
    jnt_actfrclimited: ek.array[bool],
    jnt_actgravcomp: ek.array[ek.int32],
    jnt_actfrcrange: ek.array2d[ek.vec2],
    dof_jntid: ek.array[ek.int32],
    qfrc_gravcomp_in: ek.array2d[ek.float32],
    qfrc_actuator_in: ek.array2d[ek.float32],
    qfrc_actuator_out: ek.array2d[ek.float32],
):
    wid, dofid = ek.tid()
    jntid = dof_jntid[dofid]
    qfrc = qfrc_actuator_in[wid, dofid]
    if ngravcomp != 0:
        if jnt_actgravcomp[jntid] != 0:
            qfrc = qfrc + qfrc_gravcomp_in[wid, dofid]
    if jnt_actfrclimited[jntid]:
        frcrange = jnt_actfrcrange[wid % jnt_actfrcrange.shape[0], jntid]
        if qfrc < frcrange[0]:
            qfrc = frcrange[0]
        elif qfrc > frcrange[1]:
            qfrc = frcrange[1]
    qfrc_actuator_out[wid, dofid] = qfrc


@cache_kernel
def _qfrc_smooth(enable_sleep: bool):
    _enable_sleep = bool(enable_sleep)

    @ek.kernel
    def _qfrc_smooth_kernel(
        body_treeid: ek.array[ek.int32],
        dof_bodyid: ek.array[ek.int32],
        qfrc_applied_in: ek.array2d[ek.float32],
        tree_awake_in: ek.array2d[ek.int32],
        qfrc_bias_in: ek.array2d[ek.float32],
        qfrc_passive_in: ek.array2d[ek.float32],
        qfrc_actuator_in: ek.array2d[ek.float32],
        qfrc_smooth_out: ek.array2d[ek.float32],
    ):
        worldid, dofid = ek.tid()

        if ek.static(_enable_sleep):
            bodyid = dof_bodyid[dofid]
            tree = body_treeid[bodyid]
            if tree >= 0 and tree_awake_in[worldid, tree] == 0:
                qfrc_smooth_out[worldid, dofid] = 0.0
                return

        qfrc_smooth_out[worldid, dofid] = (
            qfrc_passive_in[worldid, dofid]
            - qfrc_bias_in[worldid, dofid]
            + qfrc_actuator_in[worldid, dofid]
            + qfrc_applied_in[worldid, dofid]
        )

    return _qfrc_smooth_kernel


@ek.kernel
def _rk_accumulate_velocity_acceleration(
    qvel_in: ek.array2d[ek.float32],
    qacc_in: ek.array2d[ek.float32],
    scale: float,
    qvel_out: ek.array2d[ek.float32],
    qacc_out: ek.array2d[ek.float32],
):
    wid, dofid = ek.tid()
    qvel_out[wid, dofid] = qvel_out[wid, dofid] + scale * qvel_in[wid, dofid]
    qacc_out[wid, dofid] = qacc_out[wid, dofid] + scale * qacc_in[wid, dofid]


@ek.kernel
def _rk_accumulate_activation_velocity(
    act_dot_in: ek.array2d[ek.float32],
    scale: float,
    act_dot_out: ek.array2d[ek.float32],
):
    wid, actid = ek.tid()
    act_dot_out[wid, actid] = act_dot_out[wid, actid] + scale * act_dot_in[wid, actid]


@ek.kernel
def _tendon_actuator_force(
    actuator_trntype: ek.array[ek.int32],
    actuator_trnid: ek.array[ek.vec2i],
    actuator_force_in: ek.array2d[ek.float32],
    ten_actfrc_out: ek.array2d[ek.float32],
):
    wid, actid = ek.tid()
    if actuator_trntype[actid] != TrnType.TENDON:
        return
    tenid = actuator_trnid[actid][0]
    ek.intrinsic.atomic_add(ten_actfrc_out[wid], tenid, actuator_force_in[wid, actid])


@ek.kernel
def _tendon_actuator_force_clamp(
    tendon_actfrclimited: ek.array[bool],
    tendon_actfrcrange: ek.array2d[ek.vec2],
    actuator_trntype: ek.array[ek.int32],
    actuator_trnid: ek.array[ek.vec2i],
    ten_actfrc_in: ek.array2d[ek.float32],
    actuator_force_out: ek.array2d[ek.float32],
):
    wid, actid = ek.tid()
    if actuator_trntype[actid] != TrnType.TENDON:
        return
    tenid = actuator_trnid[actid][0]
    if not tendon_actfrclimited[tenid]:
        return

    ten_actfrc = ten_actfrc_in[wid, tenid]
    actfrcrange = tendon_actfrcrange[wid % tendon_actfrcrange.shape[0], tenid]
    if ten_actfrc < actfrcrange[0]:
        actuator_force_out[wid, actid] = actuator_force_out[wid, actid] * (actfrcrange[0] / ten_actfrc)
    elif ten_actfrc > actfrcrange[1]:
        actuator_force_out[wid, actid] = actuator_force_out[wid, actid] * (actfrcrange[1] / ten_actfrc)


@ek.kernel
def _tendon_velocity(
    ten_J_rownnz: ek.array[ek.int32],
    ten_J_rowadr: ek.array[ek.int32],
    ten_J_colind: ek.array[ek.int32],
    qvel_in: ek.array2d[ek.float32],
    ten_J_in: ek.array2d[ek.float32],
    ten_velocity_out: ek.array2d[ek.float32],
):
    wid, tenid = ek.tid()
    velocity = ek.float32(0.0)
    rownnz = ten_J_rownnz[tenid]
    rowadr = ten_J_rowadr[tenid]
    i = 0
    while i < rownnz:
        sparseid = rowadr + i
        jac = ten_J_in[wid, sparseid]
        if jac != 0.0:
            colind = ten_J_colind[sparseid]
            velocity = velocity + jac * qvel_in[wid, colind]
        i += 1
    ten_velocity_out[wid, tenid] = velocity


def _runtime_device(d: Data) -> str:
    return str(getattr(d.qpos, "device", "cpu"))


def _is_ektro_array(value: object | None) -> bool:
    return isinstance(value, ek.EkArray)


def _require_formal_ektro_data(d: Data, stage: str) -> None:
    if not _is_ektro_array(getattr(d, "qpos", None)):
        raise TypeError(f"{stage} requires a mujoco_ektro.Data instance with Ektro arrays.")


def _zero_required_array(value: object | None, name: str) -> None:
    if value is None:
        raise ValueError(f"{name} is required by the forward host wrapper contract")
    ek.memset_zero(value)


def _ctrl_for_actuation(
    m: Model,
    d: Data,
    *,
    device: str,
    nworld: int,
) -> ek.array2d[ek.float32]:
    if int(m.nhistory) == 0:
        return d.ctrl
    if d.history is None:
        raise ValueError("d.history is required by fwd_actuation delayed ctrl")

    ctrl = ek.zeros((nworld, int(m.nu)), dtype=ek.float32, device=device)
    ek.launch(
        history._read_ctrl_delayed_kernel,
        args=[
            m.actuator_history,
            m.actuator_historyadr,
            m.actuator_delay,
            d.time,
            d.history,
            d.ctrl,
            ctrl,
        ],
        device=device,
        dim=(nworld, int(m.nu)),
    )
    return ctrl




def _insert_ctrl_history(m: Model, d: Data, *, device: str, nworld: int) -> None:
    if int(m.nhistory) == 0 or int(m.nu) == 0:
        return
    if d.history is None:
        raise ValueError("d.history is required by forward._advance ctrl history insert")

    ek.launch(
        history._insert_ctrl_history_kernel,
        args=[
            m.actuator_history,
            m.actuator_historyadr,
            d.time,
            d.ctrl,
            d.history,
        ],
        device=device,
        dim=(nworld, int(m.nu)),
    )


def _needs_implicit_euler_damping(m: Model) -> bool:
    plan = getattr(m, "_static_model_metadata", None)
    if plan is None:
        raise ValueError("Model._static_model_metadata is required by forward.euler")
    disableflags = int(m.opt.disableflags)
    if disableflags & int(DisableBit.EULERDAMP | DisableBit.DAMPER):
        return False
    return plan.has_dof_damping


def _sleep_enabled(m: Model) -> bool:
    disableflags = int(m.opt.disableflags)
    enableflags = int(m.opt.enableflags)
    return not (disableflags & int(DisableBit.ISLAND)) and bool(enableflags & int(EnableBit.SLEEP))










def _integrator_noop_supported(m: Model) -> bool:
    return (
        int(getattr(m, "nv", 0)) == 0
        and int(getattr(m, "njnt", 0)) == 0
        and int(getattr(m, "nu", 0)) == 0
        and int(getattr(m, "na", 0)) == 0
    )


def _has_sensors(m: Model) -> bool:
    return int(m.nsensor) > 0 or int(m.nsensordata) > 0


def _advance_core(
    m: Model,
    d: Data,
    qacc: ek.array2d[ek.float32],
    qvel: ek.array2d[ek.float32] | None = None,
) -> None:
    """Advance activation, velocity, position, time, and warmstart.

    This is the first formal host wrapper over the existing integration kernels.
    Control history insertion is supported; active sleep still fail-fasts.
    """

    device = _runtime_device(d)
    nworld = int(d.nworld)
    if int(m.nu) > 0:
        ek.launch(
            _next_activation,
            args=[
                m.opt.timestep,
                m.actuator_dyntype,
                m.actuator_actadr,
                m.actuator_actnum,
                m.actuator_actlimited,
                m.actuator_dynprm,
                m.actuator_gainprm,
                m.actuator_biasprm,
                m.actuator_actrange,
                d.act,
                d.act_dot,
                d.actuator_velocity,
                1.0,
                True,
                d.act,
            ],
            device=device,
            dim=(nworld, int(m.nu)),
        )

    if int(m.nv) > 0:
        ek.launch(
            _next_velocity,
            args=[m.opt.timestep, d.qvel, qacc, 1.0, d.qvel],
            device=device,
            dim=(nworld, int(m.nv)),
        )

    qvel_in = d.qvel if qvel is None else qvel
    if int(m.njnt) > 0:
        ek.launch(
            _next_position,
            args=[
                m.opt.timestep,
                m.jnt_type,
                m.jnt_qposadr,
                m.jnt_dofadr,
                d.qpos,
                qvel_in,
                1.0,
                d.qpos,
            ],
            device=device,
            dim=(nworld, int(m.njnt)),
        )

    _insert_ctrl_history(m, d, device=device, nworld=nworld)
    ek.launch(
        _next_time,
        args=[
            m.opt.timestep,
            bool(m.is_sparse),
            d.nefc,
            d.time,
            d.efc.J_rownnz,
            d.efc.J_rowadr,
            nworld,
            int(d.naconmax),
            int(d.njmax),
            int(d.njmax_nnz),
            d.nacon,
            d.ncollision,
            d.time,
        ],
        device=device,
        dim=nworld,
    )
    if int(m.nv) > 0:
        ek.copy(d.qacc_warmstart, d.qacc)


def _advance(
    m: Model,
    d: Data,
    qacc: ek.array2d[ek.float32],
    qvel: ek.array2d[ek.float32] | None = None,
) -> None:
    _advance_core(m, d, qacc, qvel)
    if not _sleep_enabled(m):
        return
    sleep.sleep(m, d)
    fwd_velocity(m, d)
    sleep.update_sleep(m, d)




def euler(m: Model, d: Data) -> None:
    """Euler integrator, semi-implicit in velocity."""

    if _needs_implicit_euler_damping(m):
        nv = int(m.nv)
        if nv == 0:
            _advance(m, d, d.qacc)
            return
        device = _runtime_device(d)
        nworld = int(d.nworld)
        key = (id(m), id(d), device, nworld, nv)
        cached = _EULER_WORKSPACE_CACHE.get(key)
        if cached is not None and cached[0]() is d:
            damp_deriv, matrix, factor, diagonal_inv, qacc = cached[1]
        else:
            workspace = (
                ek.empty((nworld, nv), dtype=ek.float32, device=device),
                ek.empty_like(d.M),
                ek.empty_like(d.qLD),
                ek.empty((nworld, nv), dtype=ek.float32, device=device),
                ek.empty((nworld, nv), dtype=ek.float32, device=device),
            )
            _EULER_WORKSPACE_CACHE[key] = (
                weakref.ref(
                    d,
                    lambda ref, key=key, cache=_EULER_WORKSPACE_CACHE: cache.pop(key, None),
                ),
                workspace,
            )
            damp_deriv, matrix, factor, diagonal_inv, qacc = workspace
        ek.launch(
            _compute_damping_deriv,
            args=[m.dof_damping, m.dof_dampingpoly, d.qvel, damp_deriv],
            device=device,
            dim=(nworld, nv),
        )
        # _euler_damp_qfrc updates the diagonal in-place, so refresh the cached
        # copy before applying this step's damping derivative.
        if _capture_is_active() and not bool(m.is_sparse):
            ek.launch(
                _euler_damp_qfrc_copy_graph,
                args=[m.opt.timestep, m.M_rownnz, m.M_rowadr, damp_deriv, d.M, matrix],
                device=device,
                dim=(nworld, nv),
            )
        else:
            ek.copy(matrix, d.M)
            ek.launch(
                _euler_damp_qfrc,
                args=[m.opt.timestep, m.M_rownnz, m.M_rowadr, damp_deriv, matrix],
                device=device,
                dim=(nworld, nv),
            )
        smooth._factor_solve_i_no_factor_output(m, d, matrix, factor, diagonal_inv, qacc, d.efc.Ma)
        _advance(m, d, qacc)
        return
    _advance(m, d, d.qacc)








def _rk_perturb_state(
    m: Model,
    d: Data,
    scale: float,
    qpos_t0: ek.array2d[ek.float32],
    qvel_t0: ek.array2d[ek.float32],
    act_t0: ek.array2d[ek.float32] | None = None,
) -> None:
    device = _runtime_device(d)
    nworld = int(d.nworld)
    ek.launch(
        _next_position,
        args=[
            m.opt.timestep,
            m.jnt_type,
            m.jnt_qposadr,
            m.jnt_dofadr,
            qpos_t0,
            d.qvel,
            scale,
            d.qpos,
        ],
        device=device,
        dim=(nworld, int(m.njnt)),
    )
    ek.launch(
        _next_velocity,
        args=[m.opt.timestep, qvel_t0, d.qacc, scale, d.qvel],
        device=device,
        dim=(nworld, int(m.nv)),
    )
    if int(m.na) == 0 or act_t0 is None:
        return
    ek.launch(
        _next_activation,
        args=[
            m.opt.timestep,
            m.actuator_dyntype,
            m.actuator_actadr,
            m.actuator_actnum,
            m.actuator_actlimited,
            m.actuator_dynprm,
            m.actuator_gainprm,
            m.actuator_biasprm,
            m.actuator_actrange,
            act_t0,
            d.act_dot,
            d.actuator_velocity,
            scale,
            False,
            d.act,
        ],
        device=device,
        dim=(nworld, int(m.nu)),
    )


def _rk_accumulate(
    m: Model,
    d: Data,
    scale: float,
    qvel_rk: ek.array2d[ek.float32],
    qacc_rk: ek.array2d[ek.float32],
    act_dot_rk: ek.array2d[ek.float32] | None = None,
) -> None:
    device = _runtime_device(d)
    nworld = int(d.nworld)
    ek.launch(
        _rk_accumulate_velocity_acceleration,
        args=[d.qvel, d.qacc, scale, qvel_rk, qacc_rk],
        device=device,
        dim=(nworld, int(m.nv)),
    )
    if int(m.na) == 0 or act_dot_rk is None:
        return
    ek.launch(
        _rk_accumulate_activation_velocity,
        args=[d.act_dot, scale, act_dot_rk],
        device=device,
        dim=(nworld, int(m.na)),
    )


def rungekutta4(m: Model, d: Data) -> None:
    """Runge-Kutta explicit order 4 integrator."""

    device = _runtime_device(d)
    nworld = int(d.nworld)
    qpos_t0 = ek.clone(d.qpos)
    qvel_t0 = ek.clone(d.qvel)
    qvel_rk = ek.zeros((nworld, int(m.nv)), dtype=ek.float32, device=device)
    qacc_rk = ek.zeros((nworld, int(m.nv)), dtype=ek.float32, device=device)

    act_t0 = None
    act_dot_rk = None
    if int(m.na) > 0:
        act_t0 = ek.clone(d.act)
        act_dot_rk = ek.zeros((nworld, int(m.na)), dtype=ek.float32, device=device)

    _rk_accumulate(m, d, 1.0 / 6.0, qvel_rk, qacc_rk, act_dot_rk)
    for scale, weight in ((0.5, 1.0 / 3.0), (0.5, 1.0 / 3.0), (1.0, 1.0 / 6.0)):
        _rk_perturb_state(m, d, scale, qpos_t0, qvel_t0, act_t0)
        forward(m, d)
        _rk_accumulate(m, d, weight, qvel_rk, qacc_rk, act_dot_rk)

    ek.copy(d.qpos, qpos_t0)
    ek.copy(d.qvel, qvel_t0)
    if act_t0 is not None and act_dot_rk is not None:
        ek.copy(d.act, act_t0)
        ek.copy(d.act_dot, act_dot_rk)
    _advance(m, d, qacc_rk, qvel_rk)




def implicit(m: Model, d: Data) -> None:
    """Integrate velocity with the implicit or implicit-fast integrator."""

    integrator = int(m.opt.integrator)
    if integrator == int(IntegratorType.IMPLICITFAST):
        nv = int(m.nv)
        smooth_force_bits = int(DisableBit.ACTUATION | DisableBit.SPRING | DisableBit.DAMPER)
        if nv == 0 or (int(m.opt.disableflags) & smooth_force_bits) == smooth_force_bits:
            _advance(m, d, d.qacc)
            return
        device = _runtime_device(d)
        nworld = int(d.nworld)
        key = (id(d), device, nworld, nv, integrator)
        cached = _IMPLICIT_WORKSPACE_CACHE.get(key)
        if cached is not None and cached[0]() is d:
            q_deriv, q_ld, q_diag_inv, qacc = cached[1]
        else:
            workspace = (
                ek.empty((nworld, int(m.nC)), dtype=ek.float32, device=device),
                ek.empty_like(d.qLD),
                ek.empty((nworld, nv), dtype=ek.float32, device=device),
                ek.empty((nworld, nv), dtype=ek.float32, device=device),
            )
            _IMPLICIT_WORKSPACE_CACHE[key] = (
                weakref.ref(
                    d,
                    lambda ref, key=key, cache=_IMPLICIT_WORKSPACE_CACHE: cache.pop(key, None),
                ),
                workspace,
            )
            q_deriv, q_ld, q_diag_inv, qacc = workspace
        derivative.deriv_smooth_vel(m, d, q_deriv)
        smooth._factor_solve_i_no_factor_output(m, d, q_deriv, q_ld, q_diag_inv, qacc, d.efc.Ma)
        _advance(m, d, qacc)
        return
    if integrator == int(IntegratorType.IMPLICIT):
        nv = int(m.nv)
        if nv == 0:
            _advance(m, d, d.qacc)
            return

        device = _runtime_device(d)
        nworld = int(d.nworld)
        key = (id(d), device, nworld, nv, integrator)
        cached = _IMPLICIT_WORKSPACE_CACHE.get(key)
        if cached is not None and cached[0]() is d:
            qh_m, qacc = cached[1]
        else:
            workspace = (
                ek.empty(d.M.shape, dtype=ek.float32, device=device),
                ek.empty((nworld, nv), dtype=ek.float32, device=device),
            )
            _IMPLICIT_WORKSPACE_CACHE[key] = (
                weakref.ref(
                    d,
                    lambda ref, key=key, cache=_IMPLICIT_WORKSPACE_CACHE: cache.pop(key, None),
                ),
                workspace,
            )
            qh_m, qacc = workspace
        derivative.deriv_smooth_vel(m, d, qh_m)
        ek.launch(
            _map_m2d,
            args=[m.mapM2D, qh_m, d.qLU],
            device=device,
            dim=(nworld, int(m.nD)),
        )
        derivative.deriv_rne_vel(m, d, d.qLU, flg_subtract=True)
        smooth.factor_solve_lu(m, d, d.qLU, qacc, d.efc.Ma)
        _advance(m, d, qacc)
        return
    raise NotImplementedError(f"forward.implicit integrator {integrator!r} is not implemented")




def fwd_actuation(m: Model, d: Data) -> None:
    """Actuation-dependent computations."""

    _zero_required_array(d.act_dot, "d.act_dot")
    _zero_required_array(d.qfrc_actuator, "d.qfrc_actuator")
    if int(m.nu) == 0 or (int(m.opt.disableflags) & int(DisableBit.ACTUATION)):
        _zero_required_array(d.actuator_force, "d.actuator_force")
    if int(m.nu) == 0 or (int(m.opt.disableflags) & int(DisableBit.ACTUATION)):
        return

    device = _runtime_device(d)
    nworld = int(d.nworld)
    ctrl = _ctrl_for_actuation(m, d, device=device, nworld=nworld)
    ek.launch(
        _actuator_force,
        args=[
            int(m.na),
            m.opt.timestep,
            m.actuator_dyntype,
            m.actuator_gaintype,
            m.actuator_biastype,
            m.actuator_actadr,
            m.actuator_actnum,
            m.actuator_ctrllimited,
            m.actuator_forcelimited,
            m.actuator_actlimited,
            m.actuator_dynprm,
            m.actuator_gainprm,
            m.actuator_biasprm,
            m.actuator_actearly,
            m.actuator_ctrlrange,
            m.actuator_forcerange,
            m.actuator_actrange,
            m.actuator_acc0,
            m.actuator_lengthrange,
            d.act,
            ctrl,
            d.actuator_length,
            d.actuator_velocity,
            int(m.opt.disableflags) & int(DisableBit.CLAMPCTRL),
            d.act_dot,
            d.actuator_force,
        ],
        device=device,
        dim=(nworld, int(m.nu)),
    )

    if m.callback.act_dyn:
        m.callback.act_dyn(m, d)
    if m.callback.act_gain:
        m.callback.act_gain(m, d)
    if m.callback.act_bias:
        m.callback.act_bias(m, d)

    if int(m.ntendon) > 0:
        ten_actfrc = ek.zeros((nworld, int(m.ntendon)), dtype=ek.float32, device=device)
        ek.launch(
            _tendon_actuator_force,
            args=[m.actuator_trntype, m.actuator_trnid, d.actuator_force, ten_actfrc],
            device=device,
            dim=(nworld, int(m.nu)),
        )
        ek.launch(
            _tendon_actuator_force_clamp,
            args=[
                m.tendon_actfrclimited,
                m.tendon_actfrcrange,
                m.actuator_trntype,
                m.actuator_trnid,
                ten_actfrc,
                d.actuator_force,
            ],
            device=device,
            dim=(nworld, int(m.nu)),
        )

    ek.launch(
        _qfrc_actuator,
        args=[
            d.moment_rownnz,
            d.moment_rowadr,
            d.moment_colind,
            d.actuator_moment,
            d.actuator_force,
            d.qfrc_actuator,
        ],
        device=device,
        dim=(nworld, int(m.nu)),
    )
    ek.launch(
        _qfrc_actuator_gravcomp_limits,
        args=[
            int(m.ngravcomp),
            m.jnt_actfrclimited,
            m.jnt_actgravcomp,
            m.jnt_actfrcrange,
            m.dof_jntid,
            d.qfrc_gravcomp,
            d.qfrc_actuator,
            d.qfrc_actuator,
        ],
        device=device,
        dim=(nworld, int(m.nv)),
    )




def fwd_position(m: Model, d: Data, factorize: bool = True) -> None:
    """Position-dependent computations."""
    _require_formal_ektro_data(d, "fwd_position")
    sleep_enabled = _sleep_enabled(m)
    smooth.kinematics(m, d)
    smooth.com_pos(m, d)
    smooth.camlight(m, d)
    smooth.flex(m, d)
    smooth.tendon(m, d)
    if sleep_enabled and int(m.ntendon) > 0:
        sleep.wake_tendon(m, d)
        sleep.update_sleep_trees(m, d)
    smooth.crb(m, d)
    smooth.tendon_armature(m, d)
    if factorize:
        smooth.factor_m(m, d)
    if bool(m.opt.run_collision_detection) and (int(d.naconmax) != 0 or int(d.naccdmax) != 0):
        if sleep_enabled:
            device = _runtime_device(d)
            collision_driver.collision(m, d)
            skip = ek.zeros((1,), dtype=ek.int32, device=device)
            sleep.wake_collision(m, d, skip)
            sleep.update_sleep(m, d)
            collision_driver.collision(m, d, skip)
        else:
            collision_driver.collision(m, d)
    constraint.make_constraint(m, d)
    if sleep_enabled:
        if int(m.neq) > 0:
            sleep.wake_equality(m, d)
        sleep.update_sleep(m, d)
    if int(m.ntree) > 1 and not (int(m.opt.disableflags) & int(DisableBit.ISLAND)):
        island.island(m, d)
    if int(m.nu) > 0:
        smooth.transmission(m, d)




def fwd_velocity(m: Model, d: Data) -> None:
    """Velocity-dependent computations."""
    _require_formal_ektro_data(d, "fwd_velocity")
    device = _runtime_device(d)
    nworld = int(d.nworld)
    ek.launch(
        _actuator_velocity,
        args=[
            d.qvel,
            d.moment_rownnz,
            d.moment_rowadr,
            d.moment_colind,
            d.actuator_moment,
            d.actuator_velocity,
        ],
        device=device,
        dim=(nworld, int(m.nu)),
    )
    if int(m.ntendon) > 0:
        ek.launch(
            _tendon_velocity,
            args=[
                m.ten_J_rownnz,
                m.ten_J_rowadr,
                m.ten_J_colind,
                d.qvel,
                d.ten_J,
                d.ten_velocity,
            ],
            device=device,
            dim=(nworld, int(m.ntendon)),
        )
    smooth.com_vel(m, d)
    passive.passive(m, d)
    smooth.rne(m, d)
    smooth.tendon_bias(m, d, d.qfrc_bias)




def _xfrc_accumulate_host(m: Model, d: Data, qfrc: ek.array2d[ek.float32]) -> None:
    support.xfrc_accumulate(m, d, qfrc)


def fwd_acceleration(m: Model, d: Data, factorize: bool = False) -> None:
    """Add up all non-constraint forces and compute qacc_smooth."""

    _require_formal_ektro_data(d, "fwd_acceleration")

    device = _runtime_device(d)
    nworld = int(d.nworld)
    enable_sleep = _sleep_enabled(m)
    ek.launch(
        _qfrc_smooth(enable_sleep),
        args=[
            m.body_treeid,
            m.dof_bodyid,
            d.qfrc_applied,
            d.tree_awake,
            d.qfrc_bias,
            d.qfrc_passive,
            d.qfrc_actuator,
            d.qfrc_smooth,
        ],
        device=device,
        dim=(nworld, int(m.nv)),
    )
    _xfrc_accumulate_host(m, d, d.qfrc_smooth)
    if factorize:
        smooth.factor_solve_i(
            m,
            d,
            d.M,
            d.qLD,
            d.qLDiagInv,
            d.qacc_smooth,
            d.qfrc_smooth,
        )
        return
    smooth.solve_m(m, d, d.qacc_smooth, d.qfrc_smooth)


def step1(m: Model, d: Data) -> None:
    """Advance simulation in two phases: before input is set by user."""

    _require_formal_ektro_data(d, "step1")
    sensorized = _has_sensors(m)
    energy_enabled = bool(int(m.opt.enableflags) & int(EnableBit.ENERGY))

    if _sleep_enabled(m):
        sleep.wake(m, d)
        sleep.update_sleep(m, d)
    fwd_position(m, d)
    if sensorized:
        _zero_required_array(d.sensordata, "d.sensordata")
        sensor.sensor_pos(m, d)
    if energy_enabled:
        if not bool(m.sensor_e_potential):
            sensor.energy_pos(m, d)
    elif d.energy is not None:
        ek.memset_zero(d.energy)

    fwd_velocity(m, d)
    if sensorized:
        sensor.sensor_vel(m, d)
    if energy_enabled and not bool(m.sensor_e_kinetic):
        sensor.energy_vel(m, d)
    if not (int(m.opt.disableflags) & int(DisableBit.ACTUATION)) and m.callback.control:
        m.callback.control(m, d)


def step2(m: Model, d: Data) -> None:
    """Advance simulation in two phases: after input is set by user."""

    _require_formal_ektro_data(d, "step2")
    sensorized = _has_sensors(m)

    fwd_actuation(m, d)
    fwd_acceleration(m, d, factorize=False)
    solver.solve(m, d)
    if sensorized:
        sensor.sensor_acc(m, d)

    integrator = int(m.opt.integrator)
    if integrator in (int(IntegratorType.IMPLICITFAST), int(IntegratorType.IMPLICIT)):
        implicit(m, d)
        return
    euler(m, d)


def forward(m: Model, d: Data) -> None:
    """Forward dynamics."""
    sensorized = _has_sensors(m)
    energy_enabled = bool(int(m.opt.enableflags) & int(EnableBit.ENERGY))
    if _sleep_enabled(m):
        sleep.wake(m, d)
        sleep.update_sleep(m, d)
    fwd_position(m, d, False)
    if sensorized:
        _zero_required_array(d.sensordata, "d.sensordata")
        sensor.sensor_pos(m, d)
    if energy_enabled:
        if not bool(m.sensor_e_potential):
            sensor.energy_pos(m, d)
    else:
        if d.energy is not None:
            ek.memset_zero(d.energy)
    fwd_velocity(m, d)
    if sensorized:
        sensor.sensor_vel(m, d)
    if energy_enabled and not bool(m.sensor_e_kinetic):
        sensor.energy_vel(m, d)
    if not (int(m.opt.disableflags) & int(DisableBit.ACTUATION)) and m.callback.control:
        m.callback.control(m, d)
    fwd_actuation(m, d)
    fwd_acceleration(m, d, True)
    solver.solve(m, d)
    if sensorized:
        sensor.sensor_acc(m, d)










def step(m: Model, d: Data) -> None:
    """Advance simulation by one timestep."""

    forward(m, d)

    integrator = int(m.opt.integrator)
    if integrator == int(IntegratorType.EULER):
        euler(m, d)
    elif integrator == int(IntegratorType.RK4):
        rungekutta4(m, d)
    elif integrator in (int(IntegratorType.IMPLICITFAST), int(IntegratorType.IMPLICIT)):
        implicit(m, d)
    else:
        _raise_unsupported_step_integrator(m.opt.integrator)


def _raise_unsupported_step_integrator(integrator: object) -> None:
    raise NotImplementedError(f"mujoco_ektro.step integrator {integrator!r} is not implemented")
