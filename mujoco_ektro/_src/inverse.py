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

import ektro as ek
from mujoco_ektro._src import derivative
from mujoco_ektro._src import forward
from mujoco_ektro._src import sensor
from mujoco_ektro._src import smooth
from mujoco_ektro._src import solver
from mujoco_ektro._src import support
from mujoco_ektro._src.types import Data
from mujoco_ektro._src.types import DisableBit
from mujoco_ektro._src.types import EnableBit
from mujoco_ektro._src.types import IntegratorType
from mujoco_ektro._src.types import Model




@ek.func
def _poly_force_deriv_order1(damping: float, dpoly: ek.vec2, velocity: float) -> float:
    x_val = velocity
    if x_val < 0.0:
        x_val = -x_val
    return damping + 2.0 * dpoly[0] * x_val + 3.0 * dpoly[1] * x_val * x_val


@ek.kernel
def _qfrc_eulerdamp(
    opt_timestep: ek.array[ek.float32],
    dof_damping: ek.array2d[ek.float32],
    dof_dampingpoly: ek.array2d[ek.vec2],
    qvel_in: ek.array2d[ek.float32],
    qacc_in: ek.array2d[ek.float32],
    qfrc_out: ek.array2d[ek.float32],
):
    worldid, dofid = ek.tid()
    timestep_id = worldid % opt_timestep.shape[0]
    damping_id = worldid % dof_damping.shape[0]
    dpoly_id = worldid % dof_dampingpoly.shape[0]

    damp_deriv = _poly_force_deriv_order1(
        dof_damping[damping_id, dofid],
        dof_dampingpoly[dpoly_id, dofid],
        qvel_in[worldid, dofid],
    )
    qfrc_out[worldid, dofid] += opt_timestep[timestep_id] * damp_deriv * qacc_in[worldid, dofid]


@ek.kernel
def _qfrc_inverse(
    qfrc_bias_in: ek.array2d[ek.float32],
    qfrc_passive_in: ek.array2d[ek.float32],
    qfrc_constraint_in: ek.array2d[ek.float32],
    Ma: ek.array2d[ek.float32],
    qfrc_inverse_out: ek.array2d[ek.float32],
):
    worldid, dofid = ek.tid()
    qfrc_inverse = qfrc_bias_in[worldid, dofid]
    qfrc_inverse += Ma[worldid, dofid]
    qfrc_inverse -= qfrc_passive_in[worldid, dofid]
    qfrc_inverse -= qfrc_constraint_in[worldid, dofid]
    qfrc_inverse_out[worldid, dofid] = qfrc_inverse


def _runtime_device(d: Data) -> str:
    return str(d.qpos.device)


def _mul_m(
    m: Model,
    d: Data,
    result: ek.array2d[ek.float32],
    vector: ek.array2d[ek.float32],
    *,
    mass: ek.array2d[ek.float32] | None = None,
) -> None:
    support.mul_m(m, d, result, vector, M=mass)


def discrete_acc(m: Model, d: Data, qacc: ek.array2d[ek.float32]) -> None:
    """Convert discrete-time acceleration to continuous-time acceleration."""

    integrator = int(m.opt.integrator)
    if integrator == int(IntegratorType.RK4):
        raise NotImplementedError("discrete inverse dynamics is not supported by RK4 integrator")
    if integrator == int(IntegratorType.EULER) and int(m.opt.disableflags) & int(DisableBit.EULERDAMP):
        ek.copy(qacc, d.qacc)
        return

    device = _runtime_device(d)
    qfrc = ek.empty((int(d.nworld), int(m.nv)), dtype=ek.float32, device=device)
    if integrator == int(IntegratorType.EULER):
        _mul_m(m, d, qfrc, d.qacc)
        ek.launch(
            _qfrc_eulerdamp,
            args=[m.opt.timestep, m.dof_damping, m.dof_dampingpoly, d.qvel, d.qacc, qfrc],
            device=device,
            dim=(int(d.nworld), int(m.nv)),
        )
    elif integrator == int(IntegratorType.IMPLICITFAST):
        qderiv = ek.empty((int(d.nworld), int(m.nC)), dtype=ek.float32, device=device)
        derivative.deriv_smooth_vel(m, d, qderiv)
        _mul_m(m, d, qfrc, d.qacc, mass=qderiv)
        smooth.factor_solve_i(m, d, d.M, d.qLD, d.qLDiagInv, qacc, qfrc)
    else:
        raise NotImplementedError(f"integrator {integrator} not implemented")

    smooth.solve_m(m, d, qacc, qfrc)


def inv_constraint(m: Model, d: Data) -> None:
    """Evaluate inverse constraint forces for the current acceleration."""

    if int(d.njmax) == 0:
        ek.memset_zero(d.qfrc_constraint)
        return
    context = solver.create_inverse_context(m, d)
    solver.init_context(m, d, context, grad=False)


def inverse(m: Model, d: Data) -> None:
    """Inverse dynamics."""

    forward.fwd_position(m, d)
    sensor.sensor_pos(m, d)
    forward.fwd_velocity(m, d)
    sensor.sensor_vel(m, d)

    qacc_discrete = None
    if int(m.opt.enableflags) & int(EnableBit.INVDISCRETE):
        qacc_discrete = ek.empty(d.qacc.shape, dtype=ek.float32, device=_runtime_device(d))
        ek.copy(qacc_discrete, d.qacc)
        discrete_acc(m, d, d.qacc)

    inv_constraint(m, d)
    smooth.rne(m, d)
    smooth.tendon_bias(m, d, d.qfrc_bias)
    sensor.sensor_acc(m, d)

    _mul_m(m, d, d.qfrc_inverse, d.qacc)
    ek.launch(
        _qfrc_inverse,
        args=[d.qfrc_bias, d.qfrc_passive, d.qfrc_constraint, d.qfrc_inverse, d.qfrc_inverse],
        device=_runtime_device(d),
        dim=(int(d.nworld), int(m.nv)),
    )

    if qacc_discrete is not None:
        ek.copy(d.qacc, qacc_discrete)
