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
"""Tests for derivative functions."""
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
from mujoco_ektro import test_data
from mujoco_ektro._src import derivative
from mujoco_ektro._src import forward
_TOLERANCE = 5e-05

def _assert_eq(a, b, name):
    tol = _TOLERANCE * 10
    err_msg = f'mismatch: {name}'
    np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)

class DerivativeTest(parameterized.TestCase):

    @parameterized.parameters(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE)
    def test_smooth_vel(self, jacobian):
        """Tests qDeriv."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <option>\n        <flag gravity="disable"/>\n      </option>\n      <worldbody>\n        <body>\n          <geom type="sphere" size=".1"/>\n          <joint name="joint0" type="hinge" axis="0 1 0"/>\n          <site name="site0" pos="0 0 1"/>\n          <body pos="1 0 0">\n            <geom type="sphere" size=".1"/>\n            <joint name="joint1" type="hinge" axis="0 1 0"/>\n            <site name="site1" pos="0 0 1"/>\n            <body pos="1 0 0">\n              <geom type="sphere" size=".1"/>\n              <joint name="joint2" type="hinge" axis="0 1 0"/>\n              <site name="site2" pos="0 0 1"/>\n            </body>\n          </body>\n        </body>\n      </worldbody>\n      <tendon>\n        <spatial name="tendon0">\n          <site site="site0"/>\n          <site site="site1"/>\n        </spatial>\n        <spatial name="tendon1">\n          <site site="site0"/>\n          <site site="site1"/>\n          <site site="site2"/>\n        </spatial>\n        <spatial name="tendon2">\n          <site site="site0"/>\n          <site site="site2"/>\n        </spatial>\n      </tendon>\n      <actuator>\n        <general joint="joint0" dyntype="filter" gaintype="affine" biastype="affine" dynprm="1 1 1 0 0 0 0 0 0 0" gainprm="1 1 1 0 0 0 0 0 0 0" biasprm="1 1 1 0 0 0 0 0 0 0"/>\n        <general joint="joint1" dyntype="filter" gaintype="affine" biastype="affine" dynprm="1 1 1 0 0 0 0 0 0 0" gainprm="1 1 1 0 0 0 0 0 0 0" biasprm="1 1 1 0 0 0 0 0 0 0"/>\n        <general tendon="tendon0" dyntype="filter" gaintype="affine" biastype="affine" dynprm="1 1 1 0 0 0 0 0 0 0" gainprm="1 1 1 0 0 0 0 0 0 0" biasprm="1 1 1 0 0 0 0 0 0 0"/>\n        <general tendon="tendon1" dyntype="filter" gaintype="affine" biastype="affine" dynprm="1 1 1 0 0 0 0 0 0 0" gainprm="1 1 1 0 0 0 0 0 0 0" biasprm="1 1 1 0 0 0 0 0 0 0"/>\n        <general tendon="tendon2" dyntype="filter" gaintype="affine" biastype="affine" dynprm="1 1 1 0 0 0 0 0 0 0" gainprm="1 1 1 0 0 0 0 0 0 0" biasprm="1 1 1 0 0 0 0 0 0 0"/>\n      </actuator>\n      <keyframe>\n        <key qpos="0.5 1 1.5" qvel="1 2 3" act="1 2 3 4 5" ctrl="1 2 3 4 5"/>\n      </keyframe>\n    </mujoco>\n    ', keyframe=0, overrides={'opt.jacobian': jacobian})
        mjm.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        mujoco.mj_step(mjm, mjd)
        out_smooth_vel = ek.zeros((1, m.nC), dtype=float, device=device())
        forward.fwd_position(m, d, factorize=False)
        forward.fwd_velocity(m, d)
        mjw.deriv_smooth_vel(m, d, out_smooth_vel)
        mjw_out = np.zeros((m.nv, m.nv))
        mujoco.mju_sym2dense(mjw_out, out_smooth_vel.numpy().reshape(-1).astype(np.float64), mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
        mjw_out = np.tril(mjw_out) + np.tril(mjw_out, -1).T
        mj_qDeriv = np.zeros((mjm.nv, mjm.nv))
        mujoco.mju_sparse2dense(mj_qDeriv, mjd.qDeriv, mjm.D_rownnz, mjm.D_rowadr, mjm.D_colind)
        mj_M = np.zeros((m.nv, m.nv))
        mujoco.mju_sym2dense(mj_M, mjd.M, mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
        mj_out = mj_M - mjm.opt.timestep * mj_qDeriv
        _assert_eq(mjw_out, mj_out, 'M - dt * qDeriv')
    _TENDON_SERIAL_CHAIN_XML = '\n    <mujoco>\n      <compiler angle="radian" autolimits="true"/>\n      <option integrator="implicitfast"/>\n      <default>\n        <general biastype="affine"/>\n      </default>\n      <worldbody>\n        <body>\n          <inertial mass="1" pos="0 0 0" diaginertia="0.01 0.01 0.01"/>\n          <joint name="parent_j" axis="0 1 0"/>\n          <body pos="0 0.03 0.1">\n            <inertial mass="0.01" pos="0 0 0" diaginertia="1e-06 1e-06 1e-06"/>\n            <joint name="j_r" axis="1 0 0" armature="0.005" damping="0.1"/>\n          </body>\n          <body pos="0 -0.03 0.1">\n            <inertial mass="0.01" pos="0 0 0" diaginertia="1e-06 1e-06 1e-06"/>\n            <joint name="j_l" axis="1 0 0" armature="0.005" damping="0.1"/>\n          </body>\n        </body>\n      </worldbody>\n      <tendon>\n        <fixed name="split">\n          <joint joint="j_r" coef="0.5"/>\n          <joint joint="j_l" coef="0.5"/>\n        </fixed>\n      </tendon>\n      <actuator>\n        <general name="grip" tendon="split" gainprm="80 0 0" biasprm="0 -100 -10"/>\n      </actuator>\n      <keyframe>\n        <key qpos="0 0 0" qvel="0 0 0" ctrl="0"/>\n      </keyframe>\n    </mujoco>\n  '

    @parameterized.parameters(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE)
    def test_smooth_vel_tendon_serial_chain(self, jacobian):
        """Tests qDeriv for tendon actuator on serial chain."""
        (mjm, mjd, m, d) = test_data.fixture(xml=self._TENDON_SERIAL_CHAIN_XML, keyframe=0, overrides={'opt.jacobian': jacobian})
        mujoco.mj_step(mjm, mjd)
        out_smooth_vel = ek.zeros((1, m.nC), dtype=float, device=device())
        mjw.deriv_smooth_vel(m, d, out_smooth_vel)
        mjw_out = np.zeros((m.nv, m.nv))
        mujoco.mju_sym2dense(mjw_out, out_smooth_vel.numpy().reshape(-1).astype(np.float64), mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
        mj_qDeriv = np.zeros((mjm.nv, mjm.nv))
        mujoco.mju_sparse2dense(mj_qDeriv, mjd.qDeriv, mjm.D_rownnz, mjm.D_rowadr, mjm.D_colind)
        mj_M = np.zeros((m.nv, m.nv))
        mujoco.mju_sym2dense(mj_M, mjd.M, mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
        mj_out = mj_M - mjm.opt.timestep * mj_qDeriv
        self.assertFalse(np.any(np.isnan(mjw_out)))
        _assert_eq(mjw_out, mj_out, 'M - dt * qDeriv (tendon serial chain)')

    def test_step_tendon_serial_chain_no_nan(self):
        """Regression: implicitfast + tendon on serial chain must not NaN."""
        (mjm, mjd, m, d) = test_data.fixture(xml=self._TENDON_SERIAL_CHAIN_XML, keyframe=0)
        for _ in range(10):
            mjw.step(m, d)
        mjw.get_data_into(mjd, mjm, d)
        self.assertFalse(np.any(np.isnan(mjd.qpos)))
        self.assertFalse(np.any(np.isnan(mjd.qvel)))

    def test_smooth_vel_sparse_tendon_coupled(self):
        """Tests qDeriv kernel with nv > 32 and moment_rownnz > 1.

    Builds a chain of 35 DOFs (forcing sparse path) with a fixed tendon
    coupling two joints, producing an actuator with moment_rownnz=2.
    """
        xml = f'\n    <mujoco>\n      <option integrator="implicitfast">\n        <flag gravity="disable"/>\n      </option>\n      <worldbody>\n        <body pos="0.1 0 0">\n          <geom type="sphere" size=".05"/>\n          <joint name="j0" type="hinge" axis="0 1 0"/>\n          <body pos="0.1 0 0">\n            <geom type="sphere" size=".05"/>\n            <joint name="j1" type="hinge" axis="0 1 0"/>\n            <body pos="0.1 0 0">\n              <geom type="sphere" size=".05"/>\n              <joint name="j2" type="hinge" axis="0 1 0"/>\n              <body pos="0.1 0 0">\n                <geom type="sphere" size=".05"/>\n                <joint name="j3" type="hinge" axis="0 1 0"/>\n                <body pos="0.1 0 0">\n                  <geom type="sphere" size=".05"/>\n                  <joint name="j4" type="hinge" axis="0 1 0"/>\n                  <body pos="0.1 0 0">\n                    <geom type="sphere" size=".05"/>\n                    <joint name="j5" type="hinge" axis="0 1 0"/>\n                    <body pos="0.1 0 0">\n                      <geom type="sphere" size=".05"/>\n                      <joint name="j6" type="hinge" axis="0 1 0"/>\n                      <body pos="0.1 0 0">\n                        <geom type="sphere" size=".05"/>\n                        <joint name="j7" type="hinge" axis="0 1 0"/>\n                        <body pos="0.1 0 0">\n                          <geom type="sphere" size=".05"/>\n                          <joint name="j8" type="hinge" axis="0 1 0"/>\n                          <body pos="0.1 0 0">\n                            <geom type="sphere" size=".05"/>\n                            <joint name="j9" type="hinge" axis="0 1 0"/>\n                            <body pos="0.1 0 0">\n                              <geom type="sphere" size=".05"/>\n                              <joint name="j10" type="hinge" axis="0 1 0"/>\n                              <body pos="0.1 0 0">\n                                <geom type="sphere" size=".05"/>\n                                <joint name="j11" type="hinge" axis="0 1 0"/>\n                                <body pos="0.1 0 0">\n                                  <geom type="sphere" size=".05"/>\n                                  <joint name="j12" type="hinge" axis="0 1 0"/>\n                                  <body pos="0.1 0 0">\n                                    <geom type="sphere" size=".05"/>\n                                    <joint name="j13" type="hinge" axis="0 1 0"/>\n                                    <body pos="0.1 0 0">\n                                      <geom type="sphere" size=".05"/>\n                                      <joint name="j14" type="hinge" axis="0 1 0"/>\n                                      <body pos="0.1 0 0">\n                                        <geom type="sphere" size=".05"/>\n                                        <joint name="j15" type="hinge" axis="0 1 0"/>\n                                        <body pos="0.1 0 0">\n                                          <geom type="sphere" size=".05"/>\n                                          <joint name="j16" type="hinge" axis="0 1 0"/>\n                                          <body pos="0.1 0 0">\n                                            <geom type="sphere" size=".05"/>\n                                            <joint name="j17" type="hinge" axis="0 1 0"/>\n                                            <body pos="0.1 0 0">\n                                              <geom type="sphere" size=".05"/>\n                                              <joint name="j18" type="hinge" axis="0 1 0"/>\n                                              <body pos="0.1 0 0">\n                                                <geom type="sphere" size=".05"/>\n                                                <joint name="j19" type="hinge" axis="0 1 0"/>\n                                                <body pos="0.1 0 0">\n                                                  <geom type="sphere" size=".05"/>\n                                                  <joint name="j20" type="hinge" axis="0 1 0"/>\n                                                  <body pos="0.1 0 0">\n                                                    <geom type="sphere" size=".05"/>\n                                                    <joint name="j21" type="hinge" axis="0 1 0"/>\n                                                    <body pos="0.1 0 0">\n                                                      <geom type="sphere" size=".05"/>\n                                                      <joint name="j22" type="hinge" axis="0 1 0"/>\n                                                      <body pos="0.1 0 0">\n                                                        <geom type="sphere" size=".05"/>\n                                                        <joint name="j23" type="hinge" axis="0 1 0"/>\n                                                        <body pos="0.1 0 0">\n                                                          <geom type="sphere" size=".05"/>\n                                                          <joint name="j24" type="hinge" axis="0 1 0"/>\n                                                          <body pos="0.1 0 0">\n                                                            <geom type="sphere" size=".05"/>\n                                                            <joint name="j25" type="hinge" axis="0 1 0"/>\n                                                            <body pos="0.1 0 0">\n                                                              <geom type="sphere" size=".05"/>\n                                                              <joint name="j26" type="hinge" axis="0 1 0"/>\n                                                              <body pos="0.1 0 0">\n                                                                <geom type="sphere" size=".05"/>\n                                                                <joint name="j27" type="hinge" axis="0 1 0"/>\n                                                                <body pos="0.1 0 0">\n                                                                  <geom type="sphere" size=".05"/>\n                                                                  <joint name="j28" type="hinge" axis="0 1 0"/>\n                                                                  <body pos="0.1 0 0">\n                                                                    <geom type="sphere" size=".05"/>\n                                                                    <joint name="j29" type="hinge" axis="0 1 0"/>\n                                                                    <body pos="0.1 0 0">\n                                                                      <geom type="sphere" size=".05"/>\n                                                                      <joint name="j30" type="hinge" axis="0 1 0"/>\n                                                                      <body pos="0.1 0 0">\n                                                                        <geom type="sphere" size=".05"/>\n                                                                        <joint name="j31" type="hinge" axis="0 1 0"/>\n                                                                        <body pos="0.1 0 0">\n                                                                          <geom type="sphere" size=".05"/>\n                                                                          <joint name="j32" type="hinge" axis="0 1 0"/>\n                                                                          <body pos="0.1 0 0">\n                                                                            <geom type="sphere" size=".05"/>\n                                                                            <joint name="j33" type="hinge" axis="0 1 0"/>\n                                                                            <body pos="0.1 0 0">\n                                                                              <geom type="sphere" size=".05"/>\n                                                                              <joint name="j34" type="hinge" axis="0 1 0"/>\n                                                                            </body>\n                                                                          </body>\n                                                                        </body>\n                                                                      </body>\n                                                                    </body>\n                                                                  </body>\n                                                                </body>\n                                                              </body>\n                                                            </body>\n                                                          </body>\n                                                        </body>\n                                                      </body>\n                                                    </body>\n                                                  </body>\n                                                </body>\n                                              </body>\n                                            </body>\n                                          </body>\n                                        </body>\n                                      </body>\n                                    </body>\n                                  </body>\n                                </body>\n                              </body>\n                            </body>\n                          </body>\n                        </body>\n                      </body>\n                    </body>\n                  </body>\n                </body>\n              </body>\n            </body>\n          </body>\n        </body>\n      </worldbody>\n      <tendon>\n        <fixed name="coupled">\n          <joint joint="j10" coef="1"/>\n          <joint joint="j11" coef="0.5"/>\n        </fixed>\n      </tendon>\n      <actuator>\n        <general tendon="coupled" gainprm="100" biasprm="0 -100 0"\n                 dyntype="none" gaintype="fixed" biastype="affine"/>\n        <motor joint="j0" gear="1"/>\n        <motor joint="j5" gear="1"/>\n        <motor joint="j20" gear="1"/>\n      </actuator>\n      <keyframe>\n        <key qpos="0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1" qvel="1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1" ctrl="1 1 1 1"/>\n      </keyframe>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml, keyframe=0, overrides={'opt.jacobian': mujoco.mjtJacobian.mjJAC_SPARSE})
        self.assertTrue(m.is_sparse, 'Model should use sparse path (nv > 32)')
        mujoco.mj_step(mjm, mjd)
        out_smooth_vel = ek.zeros((1, m.nC), dtype=float, device=device())
        mjw.deriv_smooth_vel(m, d, out_smooth_vel)
        mjw_out = np.zeros((m.nv, m.nv))
        mujoco.mju_sym2dense(mjw_out, out_smooth_vel.numpy().reshape(-1).astype(np.float64), mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
        mj_qDeriv = np.zeros((mjm.nv, mjm.nv))
        mujoco.mju_sparse2dense(mj_qDeriv, mjd.qDeriv, mjm.D_rownnz, mjm.D_rowadr, mjm.D_colind)
        mj_M = np.zeros((m.nv, m.nv))
        mujoco.mju_sym2dense(mj_M, mjd.M, mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
        mj_out = mj_M - mjm.opt.timestep * mj_qDeriv
        self.assertFalse(np.any(np.isnan(mjw_out)))
        _assert_eq(mjw_out, mj_out, 'M - dt * qDeriv (sparse tendon coupled)')

    def test_smooth_vel_sparse_free_joint_precedes_actuator(self):
        """Sparse qDeriv uses chain-aware row offsets when indexing M_fullm.

    A free joint's internal block is stored diagonal-only in the compact
    (M_rownnz, M_rowadr) layout but fully chained (1+2+...+n entries per
    internal dof) in M_fullm_i / M_fullm_j. For any actuated dof that
    follows the free joint in qvel order, indexing M_fullm with the compact
    offsets lands in slots that belong to the free-joint block, the actuator
    contribution to qDeriv is silently dropped, and the implicit step loses
    damping for the actuated dof.
    """
        (mjm, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <option integrator="implicitfast">\n        <flag gravity="disable"/>\n      </option>\n      <worldbody>\n        <body>\n          <joint type="free"/>\n          <geom type="sphere" size="0.05" mass="1"/>\n        </body>\n        <body pos="1 0 0">\n          <joint name="hinge0" type="hinge" axis="0 1 0"/>\n          <geom type="sphere" size="0.05" mass="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <position joint="hinge0" kp="10" kv="1"/>\n      </actuator>\n      <keyframe>\n        <key qpos="0 0 0 1 0 0 0 0" qvel="0 0 0 0 0 0 1" ctrl="0.1"/>\n      </keyframe>\n    </mujoco>\n    ', keyframe=0, overrides={'opt.jacobian': mujoco.mjtJacobian.mjJAC_SPARSE})
        mujoco.mj_step(mjm, mjd)
        out_smooth_vel = ek.zeros((1, m.nC), dtype=float, device=device())
        mjw.deriv_smooth_vel(m, d, out_smooth_vel)
        mjw_out = np.zeros((m.nv, m.nv))
        mujoco.mju_sym2dense(mjw_out, out_smooth_vel.numpy().reshape(-1).astype(np.float64), mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
        mj_qDeriv = np.zeros((mjm.nv, mjm.nv))
        mujoco.mju_sparse2dense(mj_qDeriv, mjd.qDeriv, mjm.D_rownnz, mjm.D_rowadr, mjm.D_colind)
        mj_M = np.zeros((m.nv, m.nv))
        mujoco.mju_sym2dense(mj_M, mjd.M, mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
        mj_out = mj_M - mjm.opt.timestep * mj_qDeriv
        self.assertFalse(np.any(np.isnan(mjw_out)))
        _assert_eq(mjw_out, mj_out, 'M - dt * qDeriv (sparse, free joint precedes actuated dof)')

    def test_actearly_derivative(self):
        """Implicit derivatives should use next activation when actearly is set."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <option timestep="1" integrator="implicitfast"/>\n      <worldbody>\n        <body>\n          <joint name="early" type="slide"/>\n          <geom type="sphere" size="0.1" mass="1"/>\n        </body>\n        <body pos="1 0 0">\n          <joint name="late" type="slide"/>\n          <geom type="sphere" size="0.1" mass="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <general joint="early" dyntype="integrator" gaintype="affine"\n                 gainprm="1 0 1" actearly="true"/>\n        <general joint="late" dyntype="integrator" gaintype="affine"\n                 gainprm="1 0 1" actearly="false"/>\n      </actuator>\n      <keyframe>\n        <key ctrl="1 1" act="0 0"/>\n      </keyframe>\n    </mujoco>\n    ', keyframe=0)
        _assert_eq(d.act_dot.numpy()[0, 0], d.act_dot.numpy()[0, 1], 'act_dot')
        out_smooth_vel = ek.zeros((1, m.nC), dtype=float, device=device())
        mjw.deriv_smooth_vel(m, d, out_smooth_vel)
        mjw_out = np.zeros((m.nv, m.nv))
        qi = m.M_fullm_i.numpy()
        qj = m.M_fullm_j.numpy()
        for elem, (i, j) in enumerate(zip(qi, qj)):
            mjw_out[i, j] = out_smooth_vel.numpy()[0, elem]
        self.assertNotAlmostEqual(mjw_out[0, 0], mjw_out[1, 1], msg='actearly=true should use next activation in derivative')
        _assert_eq(mjw_out[0, 0], 0.0, 'actearly=true: M - dt*gain_vel*next_act = 1 - 1*1 = 0')
        _assert_eq(mjw_out[1, 1], 1.0, 'actearly=false: M - dt*gain_vel*current_act = 1 - 1*0 = 1')

    def test_forcerange_clamped_derivative(self):
        """Implicit integration is more accurate than Euler with active forcerange clamping."""
        xml = '\n    <mujoco>\n      <option timestep="0.01" integrator="implicitfast"/>\n      <worldbody>\n        <geom type="plane" size="10 10 0.001"/>\n        <body pos="0 0 1">\n          <joint name="slide" type="slide" axis="1 0 0"/>\n          <geom type="sphere" size="0.1" mass="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <position joint="slide" kp="10000" kv="1000" forcerange="-10 10"/>\n      </actuator>\n    </mujoco>\n    '
        dt_small = 0.0005
        dt_large = 0.05
        duration = 1.0
        nsteps_large = int(duration / dt_large)
        nsubstep = int(dt_large / dt_small)
        mjm_gt = mujoco.MjModel.from_xml_string(xml)
        mjd_gt = mujoco.MjData(mjm_gt)
        mjm_gt.opt.timestep = dt_small
        mjm_gt.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
        mujoco.mj_resetData(mjm_gt, mjd_gt)
        mjd_gt.ctrl[0] = 0.5
        (mjm_impl, mjd_impl, m_impl, d_impl) = test_data.fixture(xml=xml)
        array_fill(m_impl.opt.timestep, dt_large)
        m_impl.opt.integrator = int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
        array_fill(d_impl.ctrl, 0.5)
        (mjm_euler, mjd_euler, m_euler, d_euler) = test_data.fixture(xml=xml)
        array_fill(m_euler.opt.timestep, dt_large)
        m_euler.opt.integrator = int(mujoco.mjtIntegrator.mjINT_EULER)
        array_fill(d_euler.ctrl, 0.5)
        error_implicit = 0.0
        error_euler = 0.0
        for _ in range(nsteps_large):
            mujoco.mj_step(mjm_gt, mjd_gt, nsubstep)
            mjw.step(m_impl, d_impl)
            mjw.step(m_euler, d_euler)
            gt_qpos = mjd_gt.qpos[0]
            diff_implicit = gt_qpos - d_impl.qpos.numpy()[0, 0]
            diff_euler = gt_qpos - d_euler.qpos.numpy()[0, 0]
            error_implicit += diff_implicit * diff_implicit
            error_euler += diff_euler * diff_euler
        self.assertLess(error_implicit, error_euler, 'implicitfast should be more accurate than Euler at large timestep when forcerange derivatives are correctly handled')
    _RNE_MODELS = {'hinge_chain': '\n    <mujoco>\n      <option>\n        <flag gravity="disable"/>\n      </option>\n      <worldbody>\n        <body>\n          <geom type="capsule" size=".05" fromto="0 0 0 0.3 0 0"/>\n          <joint name="j0" type="hinge" axis="0 1 0"/>\n          <body pos="0.3 0 0">\n            <geom type="capsule" size=".05" fromto="0 0 0 0.3 0 0"/>\n            <joint name="j1" type="hinge" axis="0 1 0"/>\n            <body pos="0.3 0 0">\n              <geom type="capsule" size=".05" fromto="0 0 0 0.3 0 0"/>\n              <joint name="j2" type="hinge" axis="0 0 1"/>\n              <body pos="0.3 0 0">\n                <geom type="capsule" size=".05" fromto="0 0 0 0.3 0 0"/>\n                <joint name="j3" type="hinge" axis="1 0 0"/>\n              </body>\n            </body>\n          </body>\n        </body>\n      </worldbody>\n      <keyframe>\n        <key qpos="0.5 1.0 -0.3 0.7" qvel="2.0 -1.5 3.0 -0.5"/>\n      </keyframe>\n    </mujoco>\n    ', 'free_joint': '\n    <mujoco>\n      <option>\n        <flag gravity="disable" contact="disable"/>\n      </option>\n      <worldbody>\n        <body>\n          <freejoint/>\n          <geom type="box" size=".1 .2 .3" mass="1"/>\n        </body>\n      </worldbody>\n      <keyframe>\n        <key qpos="0 0 1 1 0 0 0" qvel="1.0 -0.5 0.3 0.2 -0.8 1.5"/>\n      </keyframe>\n    </mujoco>\n    ', 'mixed_chain': '\n    <mujoco>\n      <option>\n        <flag constraint="disable"/>\n      </option>\n      <worldbody>\n        <body pos="0.15 0 0">\n          <joint type="hinge" axis="0 1 0"/>\n          <geom type="capsule" size="0.02" fromto="0 0 0 .1 0 0"/>\n          <body pos="0.1 0 0">\n            <joint type="slide" axis="1 0 0"/>\n            <geom type="capsule" size="0.015" fromto="-.1 0 0 .1 0 0"/>\n            <body pos=".1 0 0">\n              <joint type="ball"/>\n              <geom type="box" size=".02" fromto="0 0 0 0 .1 0"/>\n              <body pos="0 .1 0">\n                <joint axis="1 0 0"/>\n                <geom type="capsule" size="0.02" fromto="0 0 0 0 .1 0"/>\n              </body>\n            </body>\n          </body>\n        </body>\n      </worldbody>\n      <keyframe>\n        <key qpos="0.974068045 0.09778919028 0.8824329717 0.2947814751 -0.3653561696 0.03050904378 -0.5772862322"\n             qvel="5.241365683 1.565431578 3.319814864 -2.229322074 -0.2737814514 -1.358480177"/>\n      </keyframe>\n    </mujoco>\n    ', 'branched': '\n    <mujoco>\n      <option/>\n      <worldbody>\n        <body>\n          <joint type="slide" axis="0 0 1"/>\n          <geom size=".03"/>\n          <body>\n            <joint axis="0 1 0"/>\n            <geom type="capsule" size=".01" fromto="0 0 0 .1 0 0"/>\n          </body>\n        </body>\n        <body pos="0 0.1 0">\n          <joint name="slide" type="slide" axis="0 0 1"/>\n          <geom size=".03"/>\n          <body>\n            <joint name="hinge" axis="0 1 0"/>\n            <geom type="capsule" size=".01" fromto="0 0 0 .1 0 0"/>\n          </body>\n        </body>\n      </worldbody>\n      <keyframe>\n        <key qpos="-0.198162 0 -0.198162 0" qvel="-1.962 0 -1.962 0"/>\n      </keyframe>\n    </mujoco>\n    ', 'tumbling_thin_object': '\n    <mujoco>\n      <option density="1.225" viscosity="1.8e-5" wind="0 0 1">\n        <flag constraint="disable"/>\n      </option>\n      <worldbody>\n        <body>\n          <freejoint/>\n          <body>\n            <geom type="box" size=".025 .01 0.0001" pos=".025 0 0" euler="20 0 0" mass="1e-4"/>\n          </body>\n          <body>\n            <geom type="box" size=".025 .01 0.0001" pos="-.025 0 0" euler="-19 0 0" mass="1e-4"/>\n          </body>\n        </body>\n      </worldbody>\n      <keyframe>\n        <key qpos="0.0004946999296 -0.001202060483 -0.0555835832 0.7523249953 0.001535295742 0.01207989364 -0.6586796038"\n             qvel="0.007826319845 -0.0166791028 -0.4384455175 0.09592236433 0.1566970362 -15.31785051"/>\n      </keyframe>\n    </mujoco>\n    ', 'tumbling_ellipsoid': '\n    <mujoco>\n      <option density="1.225" viscosity="1.8e-5" wind="0 0 1">\n        <flag constraint="disable"/>\n      </option>\n      <worldbody>\n        <body>\n          <freejoint/>\n          <geom type="box" size=".025 .01 0.0001" pos=".025 0 0" euler="20 0 0" mass="1e-4" fluidshape="ellipsoid"/>\n          <geom type="box" size=".025 .01 0.0001" pos="-.025 0 0" euler="-19 0 0" mass="1e-4" fluidshape="ellipsoid"/>\n        </body>\n      </worldbody>\n      <keyframe>\n        <key qpos="-7.555310792e-05 9.606312749e-05 -0.03860222825 0.3270616399 -0.002154923278 0.005836083002 -0.944982529"\n             qvel="-0.0002248200636 3.956744354e-06 -0.1660734509 0.000756193568 0.2852354411 -23.83662532"/>\n      </keyframe>\n    </mujoco>\n    ', 'pendulum_stiffness': '\n    <mujoco>\n      <option>\n        <flag constraint="disable"/>\n      </option>\n      <worldbody>\n        <body pos="0.15 0 0">\n          <joint type="hinge" axis="0 1 0"/>\n          <geom type="capsule" size="0.02" fromto="0 0 0 .1 0 0"/>\n          <body pos="0.1 0 0">\n            <joint type="slide" axis="1 0 0" stiffness="200"/>\n            <geom type="capsule" size="0.015" fromto="-.1 0 0 .1 0 0"/>\n            <body pos=".1 0 0">\n              <joint type="ball"/>\n              <geom type="box" size=".02" fromto="0 0 0 0 .1 0"/>\n              <body pos="0 .1 0">\n                <joint axis="1 0 0"/>\n                <geom type="capsule" size="0.02" fromto="0 0 0 0 .1 0"/>\n              </body>\n            </body>\n          </body>\n        </body>\n      </worldbody>\n      <keyframe>\n        <key qpos="1.046766071 0.02856001812 0.9491354349 0.2279934469 -0.09267758993 -0.1963969926 0.05635068068"\n             qvel="6.031731375 0.1635244246 -3.466530779 9.931235553 -9.339705364 16.62432373"/>\n      </keyframe>\n    </mujoco>\n    ', 'damped_pendulum': '\n    <mujoco>\n      <default>\n        <joint damping=".01"/>\n      </default>\n      <option>\n        <flag constraint="disable"/>\n      </option>\n      <worldbody>\n        <body pos="0.15 0 0">\n          <joint name="hinge" axis="0 1 0"/>\n          <geom type="capsule" size="0.02" fromto="0 0 0 .1 0 0"/>\n          <body pos="0.1 0 0">\n            <joint type="slide" axis="1 0 0" stiffness="200"/>\n            <geom type="capsule" size="0.015" fromto="-.1 0 0 .1 0 0"/>\n            <body pos=".1 0 0">\n              <joint type="ball"/>\n              <geom type="box" size=".02" fromto="0 0 0 0 .1 0"/>\n              <body pos="0 .1 0">\n                <joint axis="1 0 0"/>\n                <geom type="capsule" size="0.02" fromto="0 0 0 0 0 .1"/>\n              </body>\n            </body>\n          </body>\n        </body>\n      </worldbody>\n      <keyframe>\n        <key qpos="0.9260158353 0.02554858795 0.9692205685 0.07944192314 -0.115133083 -0.2025952704 -0.12351129"\n             qvel="6.446399218 0.2195989631 0.230254317 0.2110774142 -9.605579935 -3.906956847"/>\n      </keyframe>\n    </mujoco>\n    '}

    @parameterized.named_parameters([dict(testcase_name=f'{name}_dense', xml_name=name, jacobian=mujoco.mjtJacobian.mjJAC_DENSE) for name in _RNE_MODELS] + [dict(testcase_name=f'{name}_sparse', xml_name=name, jacobian=mujoco.mjtJacobian.mjJAC_SPARSE) for name in _RNE_MODELS])
    def test_rne_derivative(self, xml_name, jacobian):
        """Tests RNE derivative matches MuJoCo's qDeriv with mjINT_IMPLICIT."""
        (mjm, mjd, m, d) = test_data.fixture(xml=self._RNE_MODELS[xml_name], keyframe=0, overrides={'opt.jacobian': jacobian})
        mjm.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICIT
        mujoco.mj_step(mjm, mjd)
        out_rne = ek.zeros((1, m.nD), dtype=float, device=device())
        derivative.deriv_rne_vel(m, d, out_rne)
        mjw_rne = np.zeros((m.nv, m.nv))
        for (elem, (i, j)) in enumerate(zip(m.qD_fullm_i.numpy(), m.qD_fullm_j.numpy())):
            mjw_rne[i, j] = out_rne.numpy()[0, elem]
        mj_qDeriv = np.zeros((mjm.nv, mjm.nv))
        mujoco.mju_sparse2dense(mj_qDeriv, mjd.qDeriv, mjm.D_rownnz, mjm.D_rowadr, mjm.D_colind)
        _assert_eq(mjw_rne, -mjm.opt.timestep * mj_qDeriv, f'RNE {xml_name}')

    def test_passive_derivatives(self):
        """Tests derivatives for passive forces (joint and tendon stiffness/damping)."""
        xml = '\n    <mujoco>\n      <option integrator="implicitfast"/>\n      <worldbody>\n        <body name="box">\n          <joint type="hinge" axis="0 1 0" stiffness="10" damping="1"/>\n          <geom type="sphere" size=".1" mass="1"/>\n          <site name="site1" pos="0 0 0.1"/>\n        </body>\n        <site name="site2" pos="0 0 1"/>\n      </worldbody>\n      <tendon>\n        <spatial stiffness="100" damping="10">\n          <site site="site1"/>\n          <site site="site2"/>\n        </spatial>\n      </tendon>\n      <keyframe>\n        <key qpos="0.5" qvel="2.0"/>\n      </keyframe>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml, keyframe=0)
        mujoco.mj_step(mjm, mjd)
        out_smooth_vel = ek.zeros((1, m.nC), dtype=float, device=device())
        forward.fwd_position(m, d, factorize=False)
        forward.fwd_velocity(m, d)
        mjw.deriv_smooth_vel(m, d, out_smooth_vel)
        mjw_out = np.zeros((m.nv, m.nv))
        qi = m.M_fullm_i.numpy()
        qj = m.M_fullm_j.numpy()
        for elem, (i, j) in enumerate(zip(qi, qj)):
            mjw_out[i, j] = out_smooth_vel.numpy()[0, elem]
        mjw_out = np.tril(mjw_out) + np.tril(mjw_out, -1).T
        mj_qDeriv = np.zeros((mjm.nv, mjm.nv))
        mujoco.mju_sparse2dense(mj_qDeriv, mjd.qDeriv, mjm.D_rownnz, mjm.D_rowadr, mjm.D_colind)
        mj_M = np.zeros((m.nv, m.nv))
        mujoco.mju_sym2dense(mj_M, mjd.M, mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
        expected_out = mj_M - mjm.opt.timestep * mj_qDeriv
        self.assertFalse(np.any(np.isnan(mjw_out)))
        _assert_eq(mjw_out, expected_out, 'M - dt * qDeriv')
    _DCMOTOR_XML = '\n    <mujoco>\n      <worldbody>\n        <body name="motor1" pos="0 0.1 0">\n          <joint name="slide1" type="slide" axis="0 0 1"/>\n          <geom size=".03"/>\n        </body>\n        <body name="motor2" pos="0 0.2 0">\n          <joint name="slide2" type="slide" axis="0 0 1"/>\n          <geom size=".03"/>\n        </body>\n        <body name="motor3" pos="0 0.3 0">\n          <joint name="slide3" type="slide" axis="0 0 1"/>\n          <geom size=".03"/>\n        </body>\n        <body name="motor4" pos="0 0.4 0">\n          <joint name="joint4"/>\n          <geom size=".03"/>\n        </body>\n        <body name="motor5" pos="0 0.5 0">\n          <joint name="slide5" type="slide" axis="0 0 1"/>\n          <geom size=".03"/>\n        </body>\n        <body name="motor6" pos="0 0.6 0">\n          <joint name="slide6" type="slide" axis="0 0 1"/>\n          <geom size=".03"/>\n        </body>\n        <body name="motor7" pos="0 0.7 0">\n          <joint name="slide7" type="slide" axis="0 0 1"/>\n          <geom size=".03"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <dcmotor name="dc_bias" joint="slide1"\n                 motorconst="2.0" resistance="0.5"/>\n        <dcmotor name="dc_vel" joint="slide2"\n                 motorconst="1.0" resistance="1.0"\n                 input="velocity" controller="0 5"/>\n        <dcmotor name="dc_pos" joint="slide3"\n                 motorconst="1.0" resistance="1.0"\n                 input="position" controller="10 0 5"/>\n        <dcmotor name="dc_lugre" joint="joint4"\n                 motorconst="0.05" resistance="2.0"\n                 damping="0.001"\n                 lugre="1e4 100 0.005 0.008 0.1"/>\n        <dcmotor name="dc_stateful_v" joint="slide5"\n                 motorconst="2.0" resistance="0.5"\n                 inductance="0 0.001"/>\n        <dcmotor name="dc_stateful_pos" joint="slide6"\n                 motorconst="1.0" resistance="1.0"\n                 inductance="0 0.001"\n                 input="position" controller="10 0 5"/>\n        <dcmotor name="dc_stateful_vel" joint="slide7"\n                 motorconst="1.0" resistance="1.0"\n                 inductance="0 0.001"\n                 input="velocity" controller="5 0"/>\n      </actuator>\n      <keyframe>\n        <key qvel="1 2 3 4 5 6 7" ctrl=".1 .2 .3 .4 .5 .6 .7"/>\n      </keyframe>\n    </mujoco>\n  '

    @parameterized.parameters(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE)
    def test_smooth_vel_dcmotor(self, jacobian):
        """Tests qDeriv parity with MuJoCo C for all DCMotor modes."""
        (mjm, mjd, m, d) = test_data.fixture(xml=self._DCMOTOR_XML, keyframe=0, overrides={'opt.jacobian': jacobian})
        mjm.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        mujoco.mj_step(mjm, mjd)
        out = ek.zeros((1, m.nC), dtype=float, device=device())
        forward.fwd_position(m, d, factorize=False)
        forward.fwd_velocity(m, d)
        derivative.deriv_smooth_vel(m, d, out)
        mjw_out = np.zeros((m.nv, m.nv))
        qi = m.M_fullm_i.numpy()
        qj = m.M_fullm_j.numpy()
        for (elem, (i, j)) in enumerate(zip(qi, qj)):
            mjw_out[i, j] = out.numpy()[0, elem]
        mjw_out = np.tril(mjw_out) + np.tril(mjw_out, -1).T
        mj_qDeriv = np.zeros((mjm.nv, mjm.nv))
        mujoco.mju_sparse2dense(mj_qDeriv, mjd.qDeriv, mjm.D_rownnz, mjm.D_rowadr, mjm.D_colind)
        mj_M = np.zeros((m.nv, m.nv))
        mujoco.mju_sym2dense(mj_M, mjd.M, mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
        expected_out = mj_M - mjm.opt.timestep * mj_qDeriv
        _assert_eq(mjw_out, expected_out, 'M - dt * qDeriv DCMotor')

    def test_dcmotor_stateful_analytical(self):
        """Stateful DCMotor derivative matches analytical formula."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <option timestep="0.002"/>\n      <worldbody>\n        <body>\n          <joint name="j" type="slide"/>\n          <geom type="sphere" size="0.1" mass="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <dcmotor name="dc" joint="j" motorconst="2.0"\n                 resistance="0.5" inductance="0 0.001"\n                 input="position" controller="10 0 5"/>\n      </actuator>\n    </mujoco>\n    ')
        mjd.qvel[0] = 1.0
        mjd.ctrl[0] = 0.5
        mujoco.mj_forward(mjm, mjd)
        d = mjw.put_data(mjm, mjd, device=device())
        out = ek.zeros((1, m.nC), dtype=float, device=device())
        forward.fwd_position(m, d, factorize=False)
        forward.fwd_velocity(m, d)
        derivative.deriv_smooth_vel(m, d, out)
        (K, R, te, h, kd) = (2.0, 0.5, 0.001, 0.002, 5.0)
        expected = K * (-kd - K) * (1 - np.exp(-h / te)) / R
        out_diag = out.numpy()[0, 0]
        dt = mjm.opt.timestep
        qDeriv_diag = (1.0 - out_diag) / dt
        np.testing.assert_allclose(qDeriv_diag, expected, atol=0.0001, err_msg='stateful DCMotor derivative vs formula')

    def test_dcmotor_stateful_converges_to_stateless(self):
        """Stateful DCMotor derivative converges to stateless as te->0."""
        xml_stateless = '\n    <mujoco>\n      <option timestep="0.002"/>\n      <worldbody>\n        <body>\n          <joint name="j" type="slide"/>\n          <geom type="sphere" size="0.1" mass="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <dcmotor name="dc" joint="j" motorconst="1.0"\n                 resistance="1.0" input="position"\n                 controller="10 0 5"/>\n      </actuator>\n    </mujoco>\n    '
        xml_stateful = '\n    <mujoco>\n      <option timestep="0.002"/>\n      <worldbody>\n        <body>\n          <joint name="j" type="slide"/>\n          <geom type="sphere" size="0.1" mass="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <dcmotor name="dc" joint="j" motorconst="1.0"\n                 resistance="1.0" inductance="0 1e-8"\n                 input="position" controller="10 0 5"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm_sl, mjd_sl, m_sl, d_sl) = test_data.fixture(xml=xml_stateless)
        mjd_sl.qvel[0] = 1.0
        mjd_sl.ctrl[0] = 0.5
        mujoco.mj_forward(mjm_sl, mjd_sl)
        d_sl = mjw.put_data(mjm_sl, mjd_sl, device=device())
        out_sl = ek.zeros((1, m_sl.nC), dtype=float, device=device())
        forward.fwd_position(m_sl, d_sl, factorize=False)
        forward.fwd_velocity(m_sl, d_sl)
        derivative.deriv_smooth_vel(m_sl, d_sl, out_sl)
        (mjm_sf, mjd_sf, m_sf, d_sf) = test_data.fixture(xml=xml_stateful)
        mjd_sf.qvel[0] = 1.0
        mjd_sf.ctrl[0] = 0.5
        mujoco.mj_forward(mjm_sf, mjd_sf)
        d_sf = mjw.put_data(mjm_sf, mjd_sf, device=device())
        out_sf = ek.zeros((1, m_sf.nC), dtype=float, device=device())
        forward.fwd_position(m_sf, d_sf, factorize=False)
        forward.fwd_velocity(m_sf, d_sf)
        derivative.deriv_smooth_vel(m_sf, d_sf, out_sf)
        val_sl = out_sl.numpy()[0, 0]
        val_sf = out_sf.numpy()[0, 0]
        np.testing.assert_allclose(val_sf, val_sl, atol=0.0001, err_msg='stateful should converge to stateless as te->0')
if __name__ == '__main__':
    absltest.main()
