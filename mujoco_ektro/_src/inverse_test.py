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
"""Tests for inverse dynamics."""
from mujoco_ektro.conftest import (
    array_assign,
    array_fill,
    graph_capture_supported,
    device,
    device_is_gpu,
    type_is_composite,
    array_from_data,
)
import mujoco
import numpy as np
import ektro as ek
from absl.testing import absltest
from absl.testing import parameterized
import mujoco_ektro as mjw
from mujoco_ektro import DisableBit
from mujoco_ektro import IntegratorType
from mujoco_ektro import test_data
from mujoco_ektro._src import inverse

def _assert_eq(a, b, name):
    tol = 0.005
    err_msg = f'mismatch: {name}'
    np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)
_XML = '\n<mujoco>\n  <option timestep=".01" gravity="-1 -1 -1"/>\n  <worldbody>\n    <body>\n      <geom type="sphere" size=".1" pos=".5 0 0"/>\n      <joint name="joint1" type="hinge" axis="0 1 0" damping=".1"/>\n      <body>\n        <geom type="sphere" size=".2" pos="1 0 0"/>\n        <joint name="joint2" type="hinge" axis="0 1 0" damping=".2"/>\n      </body>\n    </body>\n  </worldbody>\n  <actuator>\n    <motor joint="joint1"/>\n  </actuator>\n  <equality>\n    <joint joint1="joint1" joint2="joint2"/>\n  </equality>\n</mujoco>\n'

class InverseTest(parameterized.TestCase):

    @parameterized.product(integrator=(IntegratorType.EULER, IntegratorType.IMPLICITFAST), jacobian=(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE), invdiscrete=(True, False))
    def test_inverse(self, integrator, jacobian, invdiscrete):
        """Tests inverse dynamics."""
        (mjm, mjd, m, d) = test_data.fixture(xml=_XML, qvel_noise=0.01, ctrl_noise=0.1, qfrc_noise=0.1, xfrc_noise=0.1, overrides={'opt.integrator': integrator, 'opt.disableflags': DisableBit.CONTACT, 'opt.jacobian': jacobian})
        if invdiscrete:
            mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_INVDISCRETE
            qpos = mjd.qpos.copy()
            qvel = mjd.qvel.copy()
            mujoco.mj_step(mjm, mjd)
            qvel_next = mjd.qvel.copy()
            mjd.qpos = qpos
            mjd.qvel = qvel
            qacc_fd = (qvel_next - qvel) / mjm.opt.timestep
            mujoco.mj_forward(mjm, mjd)
            mjd.qacc = qacc_fd
            m = mjw.put_model(mjm, device=device())
            d = mjw.put_data(mjm, mjd, device=device())
        qacc = d.qacc.numpy()[0].copy()
        qfrc_constraint = d.qfrc_constraint.numpy()[0].copy()
        qfrc_xfrc_applied = ek.zeros((d.nworld, m.nv), dtype=float, device=device())
        mjw.xfrc_accumulate(m, d, qfrc_xfrc_applied)
        qfrc_inverse = d.qfrc_applied.numpy()[0] + d.qfrc_actuator.numpy()[0] + qfrc_xfrc_applied.numpy()[0]
        for arr in (d.qfrc_constraint, d.qfrc_inverse):
            array_fill(arr, float('inf'))
        mjw.inverse(m, d)
        _assert_eq(d.qfrc_constraint.numpy()[0], qfrc_constraint, 'qfrc_constraint')
        _assert_eq(d.qfrc_inverse.numpy()[0], qfrc_inverse, 'qfrc_inverse')
        _assert_eq(d.qacc.numpy()[0], qacc, 'qacc')

    def test_discrete_acc_eulerdamp(self):
        (_, _, m, d) = test_data.fixture(xml=_XML, qvel_noise=0.01, ctrl_noise=0.1, qfrc_noise=0.1, xfrc_noise=0.1, overrides={'opt.integrator': IntegratorType.EULER, 'opt.disableflags': DisableBit.EULERDAMP})
        qacc = ek.zeros((1, m.nv), dtype=float, device=device())
        inverse.discrete_acc(m, d, qacc)
        _assert_eq(qacc.numpy()[0], d.qacc.numpy()[0], 'qacc')

    def test_discrete_acc_rk4(self):
        (_, _, m, d) = test_data.fixture(xml=_XML, overrides={'opt.integrator': IntegratorType.RK4})
        qacc = ek.zeros((1, m.nv), dtype=float, device=device())
        with self.assertRaises(NotImplementedError):
            inverse.discrete_acc(m, d, qacc)

    def test_inverse_tendon_armature(self):
        """Tests inverse dynamics with tendon armature."""
        (_, _, m, d) = test_data.fixture('tendon/armature.xml', keyframe=0, qvel_noise=0.01, ctrl_noise=0.1, qfrc_noise=0.1, xfrc_noise=0.1, overrides={'opt.disableflags': DisableBit.GRAVITY | DisableBit.CONSTRAINT})
        qacc = d.qacc.numpy()[0].copy()
        qfrc_constraint = d.qfrc_constraint.numpy()[0].copy()
        qfrc_xfrc_applied = ek.zeros((d.nworld, m.nv), dtype=float, device=device())
        mjw.xfrc_accumulate(m, d, qfrc_xfrc_applied)
        qfrc_inverse = d.qfrc_applied.numpy()[0] + d.qfrc_actuator.numpy()[0] + qfrc_xfrc_applied.numpy()[0]
        for arr in (d.qfrc_constraint, d.qfrc_inverse):
            array_fill(arr, float('inf'))
        mjw.inverse(m, d)
        _assert_eq(d.qfrc_constraint.numpy()[0], qfrc_constraint, 'qfrc_constraint')
        _assert_eq(d.qfrc_inverse.numpy()[0], qfrc_inverse, 'qfrc_inverse')
        _assert_eq(d.qacc.numpy()[0], qacc, 'qacc')
if __name__ == '__main__':
    absltest.main()
