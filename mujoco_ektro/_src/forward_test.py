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
"""Tests for forward dynamics functions."""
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
from mujoco_ektro import BiasType
from mujoco_ektro import DisableBit
from mujoco_ektro import DynType
from mujoco_ektro import EnableBit
from mujoco_ektro import GainType
from mujoco_ektro import IntegratorType
from mujoco_ektro import test_data
_TOLERANCE = 5e-05

def _assert_eq(a, b, name):
    tol = _TOLERANCE * 10
    err_msg = f'mismatch: {name}'
    np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)

class ForwardTest(parameterized.TestCase):

    @parameterized.product(xml=['humanoid/humanoid.xml', 'pendula.xml'])
    def test_fwd_velocity(self, xml):
        (_, mjd, m, d) = test_data.fixture(xml, qvel_noise=0.01, ctrl_noise=0.1)
        for arr in (d.actuator_velocity, d.qfrc_bias):
            array_fill(arr, float('inf'))
        mjw.fwd_velocity(m, d)
        _assert_eq(d.actuator_velocity.numpy()[0], mjd.actuator_velocity, 'actuator_velocity')
        _assert_eq(d.qfrc_bias.numpy()[0], mjd.qfrc_bias, 'qfrc_bias')

    @parameterized.parameters(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
    def test_fwd_velocity_tendon(self, jacobian):
        (_, mjd, m, d) = test_data.fixture('tendon/fixed.xml', overrides={'opt.jacobian': jacobian})
        array_fill(d.ten_velocity, float('inf'))
        mjw.fwd_velocity(m, d)
        _assert_eq(d.ten_velocity.numpy()[0], mjd.ten_velocity, 'ten_velocity')

    @parameterized.product(xml=('actuation/actuation.xml', 'actuation/actuators.xml', 'actuation/muscle.xml'), disableflags=(0, DisableBit.ACTUATION))
    def test_actuation(self, xml, disableflags):
        (mjm, mjd, m, d) = test_data.fixture(xml, keyframe=0, overrides={'opt.disableflags': disableflags})
        for arr in (d.qfrc_actuator, d.actuator_force, d.act_dot):
            array_fill(arr, float('inf'))
        mjw.fwd_actuation(m, d)
        _assert_eq(d.qfrc_actuator.numpy()[0], mjd.qfrc_actuator, 'qfrc_actuator')
        _assert_eq(d.actuator_force.numpy()[0], mjd.actuator_force, 'actuator_force')
        if mjm.na:
            _assert_eq(d.act_dot.numpy()[0], mjd.act_dot, 'act_dot')
            mujoco.mj_step(mjm, mjd)
            mjw.step(m, d)
            _assert_eq(d.act.numpy()[0], mjd.act, 'act')

    @parameterized.parameters(0, DisableBit.CLAMPCTRL)
    def test_clampctrl(self, disableflags):
        (_, mjd, _, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <body>\n          <joint name="joint" type="slide"/>\n          <geom type="sphere" size=".1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <motor joint="joint" ctrlrange="-1 1"/>\n      </actuator>\n      <keyframe>\n        <key ctrl="2"/>\n      </keyframe>\n    </mujoco>\n    ', keyframe=0, overrides={'opt.disableflags': disableflags})
        _assert_eq(d.ctrl.numpy()[0], mjd.ctrl, 'ctrl')

    def test_fwd_acceleration(self):
        (_, mjd, m, d) = test_data.fixture('humanoid/humanoid.xml', qvel_noise=0.01, ctrl_noise=0.1)
        for arr in (d.qfrc_smooth, d.qacc_smooth):
            array_fill(arr, float('inf'))
        mjw.fwd_acceleration(m, d)
        _assert_eq(d.qfrc_smooth.numpy()[0], mjd.qfrc_smooth, 'qfrc_smooth')
        _assert_eq(d.qacc_smooth.numpy()[0], mjd.qacc_smooth, 'qacc_smooth')

    @parameterized.product(jacobian=(mujoco.mjtJacobian.mjJAC_AUTO, mujoco.mjtJacobian.mjJAC_DENSE), disableflags=(0, DisableBit.EULERDAMP))
    def test_euler(self, jacobian, disableflags):
        (mjm, mjd, _, _) = test_data.fixture('pendula.xml', qvel_noise=0.01, ctrl_noise=0.1, overrides={'opt.jacobian': jacobian, 'opt.disableflags': DisableBit.CONTACT | disableflags})
        self.assertTrue((mjm.dof_damping > 0).any())
        m = mjw.put_model(mjm, device=device())
        d = mjw.put_data(mjm, mjd, device=device())
        mujoco.mj_forward(mjm, mjd)
        mujoco.mj_Euler(mjm, mjd)
        mjw.solve(m, d)
        mjw.euler(m, d)
        _assert_eq(d.qpos.numpy()[0], mjd.qpos, 'qpos')
        _assert_eq(d.qvel.numpy()[0], mjd.qvel, 'qvel')
        _assert_eq(d.act.numpy()[0], mjd.act, 'act')

    def test_rungekutta4(self):
        (mjm, mjd, m, d) = test_data.fixture(xml='\n        <mujoco>\n          <option integrator="RK4" iterations="1" ls_iterations="1">\n            <flag constraint="disable"/>\n          </option>\n          <worldbody>\n            <body>\n              <joint type="hinge"/>\n              <geom type="sphere" size=".1"/>\n              <body pos="0.1 0 0">\n                <joint type="hinge"/>\n                <geom type="sphere" size=".1"/>\n              </body>\n            </body>\n          </worldbody>\n          <keyframe>\n            <key qpos=".1 .2" qvel=".025 .05"/>\n          </keyframe>\n        </mujoco>\n        ', keyframe=0)
        mjw.rungekutta4(m, d)
        mujoco.mj_RungeKutta(mjm, mjd, 4)
        _assert_eq(d.qpos.numpy()[0], mjd.qpos, 'qpos')
        _assert_eq(d.qvel.numpy()[0], mjd.qvel, 'qvel')
        _assert_eq(d.time.numpy()[0], mjd.time, 'time')
        _assert_eq(d.xpos.numpy()[0], mjd.xpos, 'xpos')

        def rk_step() -> ek.array2d[ek.float32]:
            d.qpos = ek.ones_like(d.qpos)
            d.qvel = ek.ones_like(d.qvel)
            d.act = ek.ones_like(d.act)
            mjw.rungekutta4(m, d)
            return d.qpos
        _assert_eq(rk_step().numpy()[0], rk_step().numpy()[0], 'qpos')

    @parameterized.product(jacobian=(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE), actuation=(0, DisableBit.ACTUATION), spring=(0, DisableBit.SPRING), damper=(0, DisableBit.DAMPER))
    def test_implicit(self, jacobian, actuation, spring, damper):
        (mjm, mjd, _, _) = test_data.fixture('pendula.xml', overrides={'opt.jacobian': jacobian, 'opt.disableflags': DisableBit.CONTACT | actuation | spring | damper, 'opt.integrator': IntegratorType.IMPLICITFAST, 'opt.enableflags': EnableBit.INVDISCRETE})
        mjm.actuator_gainprm[:, 2] = np.random.uniform(low=0.01, high=10.0, size=mjm.actuator_gainprm[:, 2].shape)
        mjm.actuator_gaintype[3] = GainType.AFFINE
        mjm.actuator_gaintype[6] = GainType.AFFINE
        mjm.actuator_biastype[0:3] = BiasType.AFFINE
        mjm.actuator_biastype[4:6] = BiasType.AFFINE
        mjm.actuator_biasprm[0:3, 2] = -1.0
        mjm.actuator_biasprm[4:6, 2] = -1.0
        mjm.actuator_ctrlrange[3:7] = 10.0
        mjm.actuator_gear[:] = 1.0
        mjd.qvel = np.random.uniform(low=-0.01, high=0.01, size=mjd.qvel.shape)
        mjd.ctrl = np.random.uniform(low=-0.1, high=0.1, size=mjd.ctrl.shape)
        mjd.act = np.random.uniform(low=-0.1, high=0.1, size=mjd.act.shape)
        mujoco.mj_forward(mjm, mjd)
        m = mjw.put_model(mjm, device=device())
        d = mjw.put_data(mjm, mjd, device=device())
        d.efc.Ma = array_from_data(mjd.qfrc_constraint + mjd.qfrc_smooth, dtype=ek.float32, device=device(), shape=(1, -1))
        mujoco.mj_implicit(mjm, mjd)
        mjw.implicit(m, d)
        _assert_eq(d.qpos.numpy()[0], mjd.qpos, 'qpos')
        _assert_eq(d.act.numpy()[0], mjd.act, 'act')

    def test_implicit_position(self):
        (mjm, mjd, m, d) = test_data.fixture('actuation/position.xml', keyframe=0, qvel_noise=0.01, ctrl_noise=0.1, overrides={'opt.integrator': IntegratorType.IMPLICITFAST})
        mujoco.mj_implicit(mjm, mjd)
        mjw.solve(m, d)
        mjw.implicit(m, d)
        _assert_eq(d.qpos.numpy()[0], mjd.qpos, 'qpos')
        _assert_eq(d.qvel.numpy()[0], mjd.qvel, 'qvel')

    @parameterized.parameters(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
    def test_implicit_tendon_damping(self, jacobian):
        (mjm, mjd, m, d) = test_data.fixture('tendon/damping.xml', keyframe=0, qvel_noise=0.01, ctrl_noise=0.1, overrides={'opt.integrator': IntegratorType.IMPLICITFAST, 'opt.jacobian': jacobian})
        mujoco.mj_implicit(mjm, mjd)
        mjw.solve(m, d)
        mjw.implicit(m, d)
        _assert_eq(d.qpos.numpy()[0], mjd.qpos, 'qpos')
        _assert_eq(d.qvel.numpy()[0], mjd.qvel, 'qvel')

    @absltest.skipIf(
        not (device_is_gpu() and graph_capture_supported()),
        'Skipping test that requires GPU graph capture.',
    )
    @parameterized.product(xml=('humanoid/humanoid.xml', 'pendula.xml', 'constraints.xml', 'collision.xml'), graph_conditional=(True, False))
    def test_graph_capture(self, xml, graph_conditional):
        (_, _, m, d) = test_data.fixture(xml, overrides={'opt.graph_conditional': graph_conditional})
        with ek.graph.capture(device=device()) as capture:
            mjw.step(m, d)
        capture.graph.launch()
        capture.graph.launch()
        capture.graph.launch()
        self.assertTrue(d.time.numpy()[0] > 0.0)

    def test_forward_energy(self):
        (_, mjd, _, d) = test_data.fixture('humanoid/humanoid.xml', qvel_noise=0.01, ctrl_noise=0.1, overrides={'opt.enableflags': EnableBit.ENERGY})
        _assert_eq(d.energy.numpy()[0][0], mjd.energy[0], 'potential energy')
        _assert_eq(d.energy.numpy()[0][1], mjd.energy[1], 'kinetic energy')

    @parameterized.parameters(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
    def test_tendon_actuator_force_limits(self, jacobian):
        for keyframe in range(7):
            (_, mjd, m, d) = test_data.fixture('actuation/tendon_force_limit.xml', keyframe=keyframe, overrides={'opt.jacobian': jacobian})
            array_fill(d.actuator_force, float('inf'))
            mjw.forward(m, d)
            _assert_eq(d.actuator_force.numpy()[0], mjd.actuator_force, 'actuator_force')

    @parameterized.product(xml=('humanoid/humanoid.xml',), energy=(0, EnableBit.ENERGY))
    def test_step1(self, xml, energy):
        (mjm, mjd, m, d) = test_data.fixture(xml, qpos_noise=0.1, qvel_noise=0.01, ctrl_noise=0.1, overrides={'opt.enableflags': energy})
        step1_field = ['xpos', 'xquat', 'xmat', 'xipos', 'ximat', 'xanchor', 'xaxis', 'geom_xpos', 'geom_xmat', 'site_xmat', 'subtree_com', 'cinert', 'cdof', 'cam_xpos', 'cam_xmat', 'light_xpos', 'light_xdir', 'ten_length', 'ten_J', 'ten_wrapadr', 'ten_wrapnum', 'wrap_obj', 'wrap_xpos', 'M', 'qLD', 'nefc', 'efc_type', 'efc_id', 'efc_J', 'efc_pos', 'efc_margin', 'efc_D', 'efc_vel', 'efc_aref', 'efc_frictionloss', 'actuator_length', 'actuator_moment', 'actuator_velocity', 'ten_velocity', 'cvel', 'cdof_dot', 'qfrc_spring', 'qfrc_damper', 'qfrc_gravcomp', 'qfrc_fluid', 'qfrc_passive', 'qfrc_bias', 'energy']
        if m.nflexvert:
            step1_field += ['flexvert_xpos']
        if m.nflexedge:
            step1_field += ['flexedge_length', 'flexedge_velocity']

        def _getattr(arr):
            if (len(arr) >= 4) & (arr[:4] == 'efc_'):
                return (getattr(d.efc, arr[4:]), True)
            return (getattr(d, arr), False)
        for arr in step1_field:
            if arr in ('geom_xpos', 'geom_xmat'):
                continue
            (attr, _) = _getattr(arr)
            if arr in ('xquat', 'xmat', 'ximat'):
                attr = attr[:, 1:]
            if attr.dtype == float:
                array_fill(attr, float('nan'))
            elif attr.dtype == int:
                array_fill(attr, -1)
            else:
                ek.memset_zero(attr)
        mujoco.mj_step1(mjm, mjd)
        mjw.step1(m, d)
        nefc = d.nefc.numpy()[0]
        if nefc > 0:
            nv = m.nv
            if m.is_sparse:
                d_efc_J = np.zeros((nefc, nv))
                mujoco.mju_sparse2dense(d_efc_J, d.efc.J.numpy()[0, 0], d.efc.J_rownnz.numpy()[0, :nefc], d.efc.J_rowadr.numpy()[0, :nefc], d.efc.J_colind.numpy()[0, 0])
            else:
                d_efc_J = d.efc.J.numpy()[0, :nefc, :nv]
            if mjd.efc_J.shape[0] != mjd.nefc * mjm.nv:
                mjd_efc_J = np.zeros((mjd.nefc, mjm.nv))
                mujoco.mju_sparse2dense(mjd_efc_J, mjd.efc_J, mjd.efc_J_rownnz, mjd.efc_J_rowadr, mjd.efc_J_colind)
            else:
                mjd_efc_J = mjd.efc_J.reshape((mjd.nefc, mjm.nv))
            d_sort = np.lexsort((*d_efc_J.T, d.efc.type.numpy()[0, :nefc]))
            mjd_sort = np.lexsort((*mjd_efc_J.T, mjd.efc_type[:nefc]))
            _assert_eq(d_efc_J[d_sort].reshape(-1), mjd_efc_J[mjd_sort].reshape(-1), 'efc_J')
            _assert_eq(sorted(d.efc.id.numpy()[0, :nefc]), sorted(mjd.efc_id[:nefc]), 'efc_id')
        for arr in step1_field:
            (d_arr, is_efc) = _getattr(arr)
            d_arr = d_arr.numpy()[0]
            mjd_arr = getattr(mjd, arr)
            if arr in ['xmat', 'ximat', 'geom_xmat', 'site_xmat', 'cam_xmat']:
                mjd_arr = mjd_arr.reshape(-1)
                d_arr = d_arr.reshape(-1)
            elif arr == 'M':
                mjd_arr = mjd.M
            elif arr == 'actuator_moment':
                actuator_moment = np.zeros((mjm.nu, mjm.nv))
                mujoco.mju_sparse2dense(actuator_moment, mjd.actuator_moment, mjd.moment_rownnz, mjd.moment_rowadr, mjd.moment_colind)
                mjd_arr = actuator_moment
                d_arr = np.zeros((mjm.nu, mjm.nv))
                mujoco.mju_sparse2dense(d_arr, d.actuator_moment.numpy()[0], d.moment_rownnz.numpy()[0], d.moment_rowadr.numpy()[0], d.moment_colind.numpy()[0])
            elif arr == 'ten_J':
                d_ten_J = np.zeros((mjm.ntendon, mjm.nv))
                if mjm.ntendon:
                    mujoco.mju_sparse2dense(d_ten_J, d_arr, m.ten_J_rownnz.numpy(), m.ten_J_rowadr.numpy(), m.ten_J_colind.numpy())
                d_arr = d_ten_J
                ten_J = np.zeros((mjm.ntendon, mjm.nv))
                if mjm.ntendon:
                    mujoco.mju_sparse2dense(ten_J, mjd.ten_J, mjm.ten_J_rownnz, mjm.ten_J_rowadr, mjm.ten_J_colind)
                mjd_arr = ten_J
            elif arr == 'efc_J' or arr == 'efc_id':
                continue
            elif arr == 'qLD':
                vec = np.ones((1, mjm.nv))
                res = np.zeros((1, mjm.nv))
                mujoco.mj_solveM(mjm, mjd, res, vec)
                vec_wp = ek.array(vec, dtype=float, device=device())
                res_wp = ek.zeros((1, mjm.nv), dtype=float, device=device())
                mjw.solve_m(m, d, res_wp, vec_wp)
                d_arr = res_wp.numpy()[0]
                mjd_arr = res[0]
            if is_efc:
                nefc = d.nefc.numpy()[0]
                nv = m.nv
                d_arr = d_arr[:nefc]
                d_arr = d_arr[d_sort].reshape(-1)
                mjd_arr = mjd_arr[mjd_sort].reshape(-1)
            _assert_eq(d_arr, mjd_arr, arr)

    @parameterized.product(xml=('humanoid/humanoid.xml',), integrator=list(IntegratorType))
    def test_step2(self, xml, integrator):
        enableflags = EnableBit.INVDISCRETE if integrator in (IntegratorType.IMPLICITFAST, IntegratorType.IMPLICIT) else 0
        (mjm, mjd, m, _) = test_data.fixture(xml, qvel_noise=0.01, ctrl_noise=0.1, overrides={'opt.integrator': integrator, 'opt.enableflags': enableflags})
        step2_field = ['act_dot', 'actuator_force', 'qfrc_actuator', 'qfrc_smooth', 'qacc', 'qacc_warmstart', 'qvel', 'qpos', 'efc_force', 'qfrc_constraint']

        def _getattr(arr):
            if (len(arr) >= 4) & (arr[:4] == 'efc_'):
                return (getattr(d.efc, arr[4:]), True)
            return (getattr(d, arr), False)
        mujoco.mj_step1(mjm, mjd)
        ctrl = 0.1 * np.random.rand(mjm.nu)
        qfrc_applied = 0.1 * np.random.rand(mjm.nv)
        xfrc_applied = 0.1 * np.random.rand(mjm.nbody, 6)
        mjd.ctrl = ctrl
        mjd.qfrc_applied = qfrc_applied
        mjd.xfrc_applied = xfrc_applied
        d = mjw.put_data(mjm, mjd, device=device())
        for arr in step2_field:
            if arr in ['qpos', 'qvel']:
                continue
            (attr, _) = _getattr(arr)
            if attr.dtype == float:
                array_fill(attr, float('nan'))
            elif attr.dtype == int:
                array_fill(attr, -1)
            else:
                ek.memset_zero(attr)
        mujoco.mj_step2(mjm, mjd)
        mjw.step2(m, d)
        for arr in step2_field:
            (d_arr, is_efc) = _getattr(arr)
            d_arr = d_arr.numpy()[0]
            if is_efc:
                d_arr = d_arr[:d.nefc.numpy()[0]]
            tol = 0.005 if integrator == IntegratorType.IMPLICIT else _TOLERANCE * 10
            np.testing.assert_allclose(d_arr, getattr(mjd, arr), err_msg=f'mismatch: {arr}', atol=tol, rtol=tol)

    def test_step_no_dofs(self):
        """Tests step with no degrees of freedom."""
        (_, _, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <body>\n        <geom type="sphere" size="1"/>\n      </body>\n    </mujoco>\n    ')
        mjw.step(m, d)
        self.assertGreater(d.time.numpy()[0], 0.0)

    def test_control_callback(self):
        """Tests control_callback is called during forward and skipped when actuation disabled."""
        xml = '\n    <mujoco>\n      <worldbody>\n        <body>\n          <geom size="1"/>\n          <joint name="hinge"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <motor joint="hinge"/>\n      </actuator>\n    </mujoco>\n    '

        @ek.kernel
        def _set_ctrl(ctrl_out: ek.array2d[float]):
            worldid = ek.tid()
            ctrl_out[worldid, 0] = 2.0

        def my_control(m, d):
            ek.launch(_set_ctrl, dim=(d.nworld,), device=device(), args=[d.ctrl])
        (_, _, m, d) = test_data.fixture(xml=xml)
        m.callback.control = my_control
        mjw.forward(m, d)
        self.assertEqual(d.ctrl.numpy()[0, 0], 2.0)
        array_fill(d.ctrl, 5.0)
        m.opt.disableflags |= DisableBit.ACTUATION
        mjw.forward(m, d)
        self.assertEqual(d.ctrl.numpy()[0, 0], 5.0)

    @parameterized.product(frequency=(1.5, 0.5), timestamp=(0.2, 0.4))
    def test_act_dyn_callback(self, frequency, timestamp):
        """Tests act_dyn_callback with a harmonic oscillator."""

        @ek.kernel
        def _oscillator_act_dot(act_in: ek.array2d[float], ctrl_in: ek.array2d[float], act_dot_out: ek.array2d[float]):
            worldid = ek.tid()
            frequency = ek.static(2.0 * 3.141592653589793) * ctrl_in[worldid, 0]
            act_dot_out[worldid, 0] = -act_in[worldid, 1] * frequency
            act_dot_out[worldid, 1] = act_in[worldid, 0] * frequency

        def oscillator(m, d):
            ek.launch(_oscillator_act_dot, dim=(d.nworld,), device=device(), args=[d.act, d.ctrl, d.act_dot])
        xml = f'\n    <mujoco>\n      <option timestep="1e-4"/>\n      <worldbody>\n        <body>\n          <geom size="1"/>\n          <joint name="hinge"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <general joint="hinge" dyntype="user" actdim="2"/>\n      </actuator>\n      <keyframe>\n        <key time="{timestamp}" ctrl="{frequency}" act="{np.cos(2 * np.pi * frequency * timestamp)} {np.sin(2 * np.pi * frequency * timestamp)}"/>\n      </keyframe>\n    </mujoco>\n    '
        (mjm, _, m, d) = test_data.fixture(xml=xml, keyframe=0)
        m.callback.act_dyn = oscillator
        mjw.step(m, d)
        t_next = timestamp + mjm.opt.timestep
        np.testing.assert_allclose(d.act.numpy()[0, 0], np.cos(2 * np.pi * frequency * t_next), atol=0.001)
        np.testing.assert_allclose(d.act.numpy()[0, 1], np.sin(2 * np.pi * frequency * t_next), atol=0.001)

    def test_multiflex(self):
        """Tests multiflex model with different flex dimensions."""
        (_, _, m, d) = test_data.fixture('flex/multiflex.xml')
        mjw.forward(m, d)

class DCMotorTest(parameterized.TestCase):

    def test_dcmotor_stateless_steady_state(self):
        xml = '\n    <mujoco>\n      <worldbody>\n        <body>\n          <joint name="joint" type="slide" axis="1 0 0"/>\n          <geom size="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <general name="dcmotor" joint="joint" actdim="0"/>\n      </actuator>\n      <keyframe>\n        <key ctrl="12.0" qvel="3.0"/>\n      </keyframe>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml, keyframe=0)
        ek.copy(m.actuator_gaintype, ek.array([int(GainType.DCMOTOR)], dtype=m.actuator_gaintype.dtype, device=device()))
        ek.copy(m.actuator_biastype, ek.array([int(BiasType.DCMOTOR)], dtype=m.actuator_biastype.dtype, device=device()))
        ek.copy(m.actuator_dyntype, ek.array([int(DynType.NONE)], dtype=m.actuator_dyntype.dtype, device=device()))
        gainprm = np.zeros((1, 1, 10), dtype=np.float32)
        gainprm[0, 0, 0] = 2.0
        gainprm[0, 0, 1] = 0.05
        ek.copy(m.actuator_gainprm, ek.array(gainprm, dtype=m.actuator_gainprm.dtype, device=device()))
        array_fill(d.actuator_force, float('inf'))
        mjw.forward(m, d)
        force = d.actuator_force.numpy()[0, 0]
        np.testing.assert_allclose(force, 0.29625, atol=1e-05)

    def test_dcmotor_current_filter(self):
        xml = '\n    <mujoco>\n      <option timestep="0.0001"/>\n      <worldbody>\n        <body>\n          <joint name="joint" type="slide" axis="1 0 0"/>\n          <geom size="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <general name="dcmotor" joint="joint" dyntype="integrator" actdim="1"/>\n      </actuator>\n      <keyframe>\n        <key ctrl="10.0" act="8.646647"/>\n      </keyframe>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml, keyframe=0)
        ek.copy(m.actuator_dyntype, ek.array([int(DynType.DCMOTOR)], dtype=m.actuator_dyntype.dtype, device=device()))
        ek.copy(m.actuator_gaintype, ek.array([int(GainType.DCMOTOR)], dtype=m.actuator_gaintype.dtype, device=device()))
        ek.copy(m.actuator_biastype, ek.array([int(BiasType.DCMOTOR)], dtype=m.actuator_biastype.dtype, device=device()))
        gainprm = np.zeros((1, 1, 10), dtype=np.float32)
        gainprm[0, 0, 0] = 1.0
        gainprm[0, 0, 1] = 1.0
        ek.copy(m.actuator_gainprm, ek.array(gainprm, dtype=m.actuator_gainprm.dtype, device=device()))
        dynprm = np.zeros((1, 1, 10), dtype=np.float32)
        dynprm[0, 0, 0] = 0.1
        ek.copy(m.actuator_dynprm, ek.array(dynprm, dtype=m.actuator_dynprm.dtype, device=device()))
        array_fill(d.act_dot, float('inf'))
        mjw.forward(m, d)
        expected_dot = (10.0 - 8.646647) / 0.1
        act_dot = d.act_dot.numpy()[0, 0]
        np.testing.assert_allclose(act_dot, expected_dot, atol=0.01)

    def test_dcmotor_cogging_torque(self):
        xml = '\n    <mujoco>\n      <worldbody>\n        <body>\n          <joint name="joint" type="hinge" axis="0 0 1"/>\n          <geom size="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <general name="dcmotor" joint="joint" actdim="0"/>\n      </actuator>\n      <keyframe>\n        <key ctrl="5.0" qpos="1.0"/>\n      </keyframe>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml, keyframe=0)
        ek.copy(m.actuator_gaintype, ek.array([int(GainType.DCMOTOR)], dtype=m.actuator_gaintype.dtype, device=device()))
        ek.copy(m.actuator_biastype, ek.array([int(BiasType.DCMOTOR)], dtype=m.actuator_biastype.dtype, device=device()))
        ek.copy(m.actuator_dyntype, ek.array([int(DynType.NONE)], dtype=m.actuator_dyntype.dtype, device=device()))
        gainprm = np.zeros((1, 1, 10), dtype=np.float32)
        gainprm[0, 0, 0] = 2.0
        gainprm[0, 0, 1] = 0.05
        ek.copy(m.actuator_gainprm, ek.array(gainprm, dtype=m.actuator_gainprm.dtype, device=device()))
        biasprm = np.zeros((1, 1, 10), dtype=np.float32)
        biasprm[0, 0, 0] = 0.1
        biasprm[0, 0, 1] = 6.0
        biasprm[0, 0, 2] = 0.0
        ek.copy(m.actuator_biasprm, ek.array(biasprm, dtype=m.actuator_biasprm.dtype, device=device()))
        array_fill(d.actuator_force, float('inf'))
        mjw.forward(m, d)
        electrical_force = 0.05 / 2.0 * 5.0
        cogging = 0.1 * np.sin(6.0 * 1.0 + 0.0)
        expected_force = electrical_force + cogging
        force = d.actuator_force.numpy()[0, 0]
        np.testing.assert_allclose(force, expected_force, atol=1e-05)

    def test_dcmotor_lugre_viscous_friction(self):
        xml = '\n    <mujoco>\n      <worldbody>\n        <body>\n          <joint name="joint" type="slide" axis="1 0 0"/>\n          <geom size="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <general name="dcmotor" joint="joint" dyntype="integrator" actdim="1"/>\n      </actuator>\n      <keyframe>\n        <key ctrl="0.0" qvel="2.0"/>\n      </keyframe>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml, keyframe=0)
        ek.copy(m.actuator_gaintype, ek.array([int(GainType.DCMOTOR)], dtype=m.actuator_gaintype.dtype, device=device()))
        ek.copy(m.actuator_biastype, ek.array([int(BiasType.DCMOTOR)], dtype=m.actuator_biastype.dtype, device=device()))
        ek.copy(m.actuator_dyntype, ek.array([int(DynType.DCMOTOR)], dtype=m.actuator_dyntype.dtype, device=device()))
        gainprm = np.zeros((1, 1, 10), dtype=np.float32)
        gainprm[0, 0, 0] = 2.0
        gainprm[0, 0, 1] = 0.05
        ek.copy(m.actuator_gainprm, ek.array(gainprm, dtype=m.actuator_gainprm.dtype, device=device()))
        dynprm = np.zeros((1, 1, 10), dtype=np.float32)
        dynprm[0, 0, 5] = 100.0
        dynprm[0, 0, 6] = 1.0
        ek.copy(m.actuator_dynprm, ek.array(dynprm, dtype=m.actuator_dynprm.dtype, device=device()))
        biasprm = np.zeros((1, 1, 10), dtype=np.float32)
        biasprm[0, 0, 3] = 0.5
        biasprm[0, 0, 4] = 0.7
        biasprm[0, 0, 5] = 10.0
        ek.copy(m.actuator_biasprm, ek.array(biasprm, dtype=m.actuator_biasprm.dtype, device=device()))
        array_fill(d.actuator_force, float('inf'))
        mjw.forward(m, d)
        expected_force = -2.0025
        force = d.actuator_force.numpy()[0, 0]
        np.testing.assert_allclose(force, expected_force, atol=1e-05)

    def test_dcmotor_thermal_affects_force(self):
        xml = '\n    <mujoco>\n      <worldbody>\n        <body>\n          <joint name="joint" type="slide" axis="1 0 0"/>\n          <geom size="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <general name="dcmotor" joint="joint" dyntype="integrator" actdim="1"/>\n      </actuator>\n      <keyframe>\n        <key ctrl="10.0"/>\n      </keyframe>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml, keyframe=0)
        ek.copy(m.actuator_gaintype, ek.array([int(GainType.DCMOTOR)], dtype=m.actuator_gaintype.dtype, device=device()))
        ek.copy(m.actuator_biastype, ek.array([int(BiasType.DCMOTOR)], dtype=m.actuator_biastype.dtype, device=device()))
        ek.copy(m.actuator_dyntype, ek.array([int(DynType.DCMOTOR)], dtype=m.actuator_dyntype.dtype, device=device()))
        gainprm = np.zeros((1, 1, 10), dtype=np.float32)
        gainprm[0, 0, 0] = 2.0
        gainprm[0, 0, 1] = 0.05
        gainprm[0, 0, 2] = 0.004
        gainprm[0, 0, 3] = 25.0
        ek.copy(m.actuator_gainprm, ek.array(gainprm, dtype=m.actuator_gainprm.dtype, device=device()))
        dynprm = np.zeros((1, 1, 10), dtype=np.float32)
        dynprm[0, 0, 2] = 1.0
        dynprm[0, 0, 4] = 25.0
        ek.copy(m.actuator_dynprm, ek.array(dynprm, dtype=m.actuator_dynprm.dtype, device=device()))
        act_numpy = np.zeros((1, 1), dtype=np.float32)
        act_numpy[0, 0] = 0.0
        ek.copy(d.act, ek.array(act_numpy, device=d.act.device))
        array_fill(d.actuator_force, float('inf'))
        mjw.forward(m, d)
        force_cold = d.actuator_force.numpy()[0, 0]
        np.testing.assert_allclose(force_cold, 0.25, atol=1e-05)
        act_numpy[0, 0] = 50.0
        ek.copy(d.act, ek.array(act_numpy, device=d.act.device))
        array_fill(d.actuator_force, float('inf'))
        mjw.forward(m, d)
        force_hot = d.actuator_force.numpy()[0, 0]
        expected_hot_force = 0.5 / 2.4
        np.testing.assert_allclose(force_hot, expected_hot_force, atol=1e-05)
        self.assertLess(force_hot, force_cold)

    def test_dcmotor_stateful_position_mode(self):
        xml = '\n    <mujoco>\n      <option timestep="0.001"/>\n      <worldbody>\n        <body>\n          <joint name="joint" type="slide" axis="1 0 0"/>\n          <geom size="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <general name="dcmotor" joint="joint" dyntype="user" actdim="2"/>\n      </actuator>\n      <keyframe>\n        <key ctrl="5.0" qvel="0.5"/>\n      </keyframe>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml, keyframe=0)
        ek.copy(m.actuator_gaintype, ek.array([int(GainType.DCMOTOR)], dtype=m.actuator_gaintype.dtype, device=device()))
        ek.copy(m.actuator_biastype, ek.array([int(BiasType.DCMOTOR)], dtype=m.actuator_biastype.dtype, device=device()))
        ek.copy(m.actuator_dyntype, ek.array([int(DynType.DCMOTOR)], dtype=m.actuator_dyntype.dtype, device=device()))
        gainprm = np.zeros((1, 1, 10), dtype=np.float32)
        gainprm[0, 0, 0] = 2.0
        gainprm[0, 0, 1] = 0.05
        gainprm[0, 0, 4] = 2.0
        gainprm[0, 0, 5] = 0.5
        gainprm[0, 0, 6] = 0.1
        gainprm[0, 0, 7] = 10.0
        gainprm[0, 0, 8] = 1.0
        ek.copy(m.actuator_gainprm, ek.array(gainprm, dtype=m.actuator_gainprm.dtype, device=device()))
        dynprm = np.zeros((1, 1, 10), dtype=np.float32)
        dynprm[0, 0, 7] = 10.0
        dynprm[0, 0, 8] = 5.0
        ek.copy(m.actuator_dynprm, ek.array(dynprm, dtype=m.actuator_dynprm.dtype, device=device()))
        act_numpy = np.zeros((1, 2), dtype=np.float32)
        act_numpy[0, 0] = 1.0
        act_numpy[0, 1] = 2.0
        ek.copy(d.act, ek.array(act_numpy, device=d.act.device))
        array_fill(d.act_dot, float('inf'))
        mjw.forward(m, d)
        act_dot = d.act_dot.numpy()[0]
        np.testing.assert_allclose(act_dot[0], 10.0, atol=1e-05)
        np.testing.assert_allclose(act_dot[1], 1.01, atol=1e-05)
        force = d.actuator_force.numpy()[0, 0]
        np.testing.assert_allclose(force, 0.073625, atol=1e-05)

    def test_dcmotor_lugre_exact_integration(self):
        xml = '\n    <mujoco>\n      <option timestep="0.001"/>\n      <worldbody>\n        <body>\n          <joint name="joint" type="slide" axis="1 0 0"/>\n          <geom size="1" mass="1e6"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <general name="dcmotor" joint="joint" dyntype="user" actdim="1"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        ek.copy(m.actuator_gaintype, ek.array([int(GainType.DCMOTOR)], dtype=m.actuator_gaintype.dtype, device=device()))
        ek.copy(m.actuator_biastype, ek.array([int(BiasType.DCMOTOR)], dtype=m.actuator_biastype.dtype, device=device()))
        ek.copy(m.actuator_dyntype, ek.array([int(DynType.DCMOTOR)], dtype=m.actuator_dyntype.dtype, device=device()))
        gainprm = np.zeros((1, 1, 10), dtype=np.float32)
        gainprm[0, 0, 0] = 2.0
        gainprm[0, 0, 1] = 0.05
        ek.copy(m.actuator_gainprm, ek.array(gainprm, dtype=m.actuator_gainprm.dtype, device=device()))
        dynprm = np.zeros((1, 1, 10), dtype=np.float32)
        dynprm[0, 0, 5] = 100.0
        dynprm[0, 0, 6] = 1.0
        ek.copy(m.actuator_dynprm, ek.array(dynprm, dtype=m.actuator_dynprm.dtype, device=device()))
        biasprm = np.zeros((1, 1, 10), dtype=np.float32)
        biasprm[0, 0, 3] = 0.5
        biasprm[0, 0, 4] = 0.7
        biasprm[0, 0, 5] = 10.0
        ek.copy(m.actuator_biasprm, ek.array(biasprm, dtype=m.actuator_biasprm.dtype, device=device()))
        z0 = 0.002
        v = 0.5
        act_numpy = np.zeros((1, 1), dtype=np.float32)
        act_numpy[0, 0] = z0
        ek.copy(d.act, ek.array(act_numpy, device=d.act.device))
        qvel_np = np.zeros((1, m.nv), dtype=np.float32)
        qvel_np[0, 0] = v
        ek.copy(d.qvel, ek.array(qvel_np, device=d.qvel.device))
        sigma0 = 100.0
        F_C = 0.5
        F_S = 0.7
        v_S = 10.0
        h = 0.001
        ratio = v / v_S
        g_v = F_C + (F_S - F_C) * np.exp(-ratio * ratio)
        a = -sigma0 * np.abs(v) / g_v
        exp_ah = np.exp(a * h)
        int_h = (exp_ah - 1.0) / a
        z_new = exp_ah * z0 + int_h * v
        mjw.step(m, d)
        np.testing.assert_allclose(d.act.numpy()[0, 0], z_new, atol=1e-05)

    def test_dcmotor_current_filter_exact_integration(self):
        xml = '\n    <mujoco>\n      <option timestep="0.001"/>\n      <worldbody>\n        <body>\n          <joint name="joint" type="slide" axis="1 0 0"/>\n          <geom size="1" mass="10000"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <general name="dcmotor" joint="joint" dyntype="user" actdim="1"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        ek.copy(m.actuator_gaintype, ek.array([int(GainType.DCMOTOR)], dtype=m.actuator_gaintype.dtype, device=device()))
        ek.copy(m.actuator_biastype, ek.array([int(BiasType.DCMOTOR)], dtype=m.actuator_biastype.dtype, device=device()))
        ek.copy(m.actuator_dyntype, ek.array([int(DynType.DCMOTOR)], dtype=m.actuator_dyntype.dtype, device=device()))
        gainprm = np.zeros((1, 1, 10), dtype=np.float32)
        gainprm[0, 0, 0] = 2.0
        gainprm[0, 0, 1] = 0.05
        ek.copy(m.actuator_gainprm, ek.array(gainprm, dtype=m.actuator_gainprm.dtype, device=device()))
        dynprm = np.zeros((1, 1, 10), dtype=np.float32)
        dynprm[0, 0, 0] = 0.005
        ek.copy(m.actuator_dynprm, ek.array(dynprm, dtype=m.actuator_dynprm.dtype, device=device()))
        V = 12.0
        ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
        ctrl_np[0, 0] = V
        ek.copy(d.ctrl, ek.array(ctrl_np, device=d.ctrl.device))
        mjw.step(m, d)
        R = 2.0
        te = 0.01 / R
        h = 0.001
        exact_current = V / R * (1.0 - np.exp(-h / te))
        euler_current = V / R * h / te
        current_actual = d.act.numpy()[0, 0]
        np.testing.assert_allclose(current_actual, exact_current, atol=1e-05)
        self.assertLess(np.abs(current_actual - exact_current), np.abs(current_actual - euler_current))

    def test_dcmotor_stateful_position_with_current_mode(self):
        xml = '\n    <mujoco>\n      <option timestep="0.001"/>\n      <worldbody>\n        <body>\n          <joint name="joint" type="slide" axis="1 0 0"/>\n          <geom size="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <general name="dcmotor" joint="joint" dyntype="user" actdim="3" actearly="true"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        ek.copy(m.actuator_gaintype, ek.array([int(GainType.DCMOTOR)], dtype=m.actuator_gaintype.dtype, device=device()))
        ek.copy(m.actuator_biastype, ek.array([int(BiasType.DCMOTOR)], dtype=m.actuator_biastype.dtype, device=device()))
        ek.copy(m.actuator_dyntype, ek.array([int(DynType.DCMOTOR)], dtype=m.actuator_dyntype.dtype, device=device()))
        gainprm = np.zeros((1, 1, 10), dtype=np.float32)
        gainprm[0, 0, 0] = 2.0
        gainprm[0, 0, 1] = 0.05
        gainprm[0, 0, 4] = 2.0
        gainprm[0, 0, 5] = 0.5
        gainprm[0, 0, 6] = 0.1
        gainprm[0, 0, 7] = 10.0
        gainprm[0, 0, 8] = 1.0
        ek.copy(m.actuator_gainprm, ek.array(gainprm, dtype=m.actuator_gainprm.dtype, device=device()))
        dynprm = np.zeros((1, 1, 10), dtype=np.float32)
        dynprm[0, 0, 0] = 0.5
        dynprm[0, 0, 7] = 10.0
        dynprm[0, 0, 8] = 5.0
        ek.copy(m.actuator_dynprm, ek.array(dynprm, dtype=m.actuator_dynprm.dtype, device=device()))
        act_numpy = np.zeros((1, 3), dtype=np.float32)
        act_numpy[0, 0] = 1.0
        act_numpy[0, 1] = 2.0
        act_numpy[0, 2] = 0.5
        ek.copy(d.act, ek.array(act_numpy, device=d.act.device))
        ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
        ctrl_np[0, 0] = 5.0
        ek.copy(d.ctrl, ek.array(ctrl_np, device=d.ctrl.device))
        qvel_np = np.zeros((1, m.nv), dtype=np.float32)
        qvel_np[0, 0] = 0.5
        ek.copy(d.qvel, ek.array(qvel_np, device=d.qvel.device))
        array_fill(d.actuator_force, float('inf'))
        mjw.forward(m, d)
        act_dot_actual = d.act_dot.numpy()[0]
        np.testing.assert_allclose(act_dot_actual[0], 10.0, atol=0.001)
        np.testing.assert_allclose(act_dot_actual[1], 1.01, atol=0.001)
        np.testing.assert_allclose(act_dot_actual[2], 1.945, atol=0.001)
        force_actual = d.actuator_force.numpy()[0, 0]
        np.testing.assert_allclose(force_actual, 0.025097, atol=1e-05)

    def test_dcmotor_int_velocity_equivalence(self):
        xml = '\n    <mujoco>\n      <worldbody>\n        <body pos="0 0 0">\n          <joint name="slide1" type="slide" axis="1 0 0"/>\n          <geom size=".1"/>\n        </body>\n        <body pos="0 1 0">\n          <joint name="slide2" type="slide" axis="1 0 0"/>\n          <geom size=".1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <intvelocity name="intvel" joint="slide1" kp="10" kv="5" actrange="-0.01 0.01"/>\n        <dcmotor name="dcmotor" joint="slide2" motorconst="1" resistance="0.2" input="velocity" controller="0 2 0 0 0.01"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        for _ in range(10):
            t = d.time.numpy()[0]
            ctrl_val = np.sin(20.0 * t)
            ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
            ctrl_np[0, 0] = ctrl_val
            ctrl_np[0, 1] = ctrl_val
            ek.copy(d.ctrl, ek.array(ctrl_np, device=d.ctrl.device))
            mjw.step(m, d)
        np.testing.assert_allclose(d.act.numpy()[0, 0], d.act.numpy()[0, 1], atol=1e-05)
        np.testing.assert_allclose(d.qpos.numpy()[0, 0], d.qpos.numpy()[0, 1], atol=1e-05)
        np.testing.assert_allclose(d.qvel.numpy()[0, 0], d.qvel.numpy()[0, 1], atol=1e-05)
        np.testing.assert_allclose(d.qacc.numpy()[0, 0], d.qacc.numpy()[0, 1], atol=0.0001)
        np.testing.assert_allclose(d.actuator_force.numpy()[0, 0], d.actuator_force.numpy()[0, 1], atol=0.0001)

    def test_dcmotor_cogging_bypasses_saturation(self):
        xml = '\n    <mujoco>\n      <worldbody>\n        <body>\n          <joint name="joint"/>\n          <geom size="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <general name="dcmotor" joint="joint" dyntype="user" actdim="1"\n                 forcerange="0 0.001" forcelimited="true"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        ek.copy(m.actuator_gaintype, ek.array([int(GainType.DCMOTOR)], dtype=m.actuator_gaintype.dtype, device=device()))
        ek.copy(m.actuator_biastype, ek.array([int(BiasType.DCMOTOR)], dtype=m.actuator_biastype.dtype, device=device()))
        ek.copy(m.actuator_dyntype, ek.array([int(DynType.DCMOTOR)], dtype=m.actuator_dyntype.dtype, device=device()))
        dynprm = np.zeros((1, 1, 10), dtype=np.float32)
        ek.copy(m.actuator_dynprm, ek.array(dynprm, dtype=m.actuator_dynprm.dtype, device=device()))
        gainprm = np.zeros((1, 1, 10), dtype=np.float32)
        gainprm[0, 0, 0] = 2.0
        gainprm[0, 0, 1] = 0.05
        ek.copy(m.actuator_gainprm, ek.array(gainprm, dtype=m.actuator_gainprm.dtype, device=device()))
        biasprm = np.zeros((1, 1, 10), dtype=np.float32)
        biasprm[0, 0, 0] = 0.1
        biasprm[0, 0, 1] = 6.0
        biasprm[0, 0, 2] = 0.0
        ek.copy(m.actuator_biasprm, ek.array(biasprm, dtype=m.actuator_biasprm.dtype, device=device()))
        pos = 1.0
        qpos_np = np.zeros((1, m.nq), dtype=np.float32)
        qpos_np[0, 0] = pos
        ek.copy(d.qpos, ek.array(qpos_np, device=d.qpos.device))
        ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
        ctrl_np[0, 0] = 100.0
        ek.copy(d.ctrl, ek.array(ctrl_np, device=d.ctrl.device))
        array_fill(d.actuator_force, float('inf'))
        mjw.forward(m, d)
        A = 0.1
        Np = 6.0
        phi = 0.0
        cogging = A * np.sin(Np * pos + phi)
        force_actual = d.actuator_force.numpy()[0, 0]
        np.testing.assert_allclose(force_actual, 0.001 + cogging, atol=1e-05)

    def test_dcmotor_thermal_rise_and_fall(self):
        xml = '\n    <mujoco>\n      <option timestep="0.001"/>\n      <worldbody>\n        <body>\n          <joint name="joint" damping="10000"/>\n          <geom size="1" mass="10000"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <dcmotor joint="joint" motorconst="0.05" resistance="2.0"\n                 thermal="10 5 0 0 25 25"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        adr = m.actuator_actadr.numpy()[0]
        V = 10.0
        ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
        ctrl_np[0, 0] = V
        ek.copy(d.ctrl, ek.array(ctrl_np, device=d.ctrl.device))
        mjw.step(m, d)
        R = 2.0
        P = V * V / R
        C = 5.0
        h = 0.001
        dT1 = h * P / C
        act_actual = d.act.numpy()[0, adr]
        np.testing.assert_allclose(act_actual, dT1, atol=0.0001)
        mjw.step(m, d)
        RT = 10.0
        dT2 = dT1 + h * (P - dT1 / RT) / C
        act_actual = d.act.numpy()[0, adr]
        np.testing.assert_allclose(act_actual, dT2, atol=0.0001)
        ctrl_np[0, 0] = 0.0
        ek.copy(d.ctrl, ek.array(ctrl_np, device=d.ctrl.device))
        mjw.step(m, d)
        dT3 = dT2 + h * (0.0 - dT2 / RT) / C
        act_actual = d.act.numpy()[0, adr]
        np.testing.assert_allclose(act_actual, dT3, atol=0.0001)

    def test_dcmotor_thermal_steady_state(self):
        xml = '\n    <mujoco>\n      <option timestep="0.001"/>\n      <worldbody>\n        <body>\n          <joint name="joint" damping="10000"/>\n          <geom size="1" mass="10000"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <dcmotor joint="joint" motorconst="0.05" resistance="2.0"\n                 thermal="0.1 0.1 0 0 25 25"/>\n      </actuator>\n      <keyframe>\n        <key ctrl="10.0" act="5.0"/>\n      </keyframe>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml, keyframe=0)
        array_fill(d.act_dot, float('inf'))
        mjw.forward(m, d)
        adr = m.actuator_actadr.numpy()[0]
        act_dot = d.act_dot.numpy()[0, adr]
        np.testing.assert_allclose(act_dot, 0.0, atol=0.0001)

    def test_dcmotor_thermal_affects_force_with_controller(self):
        xml = '\n    <mujoco>\n      <worldbody>\n        <body>\n          <joint name="joint"/>\n          <geom size="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <dcmotor joint="joint" motorconst="0.05" resistance="2.0"\n                 input="position" controller="1.0 1.0 0 5.0 0"\n                 thermal="0.1 0.1 0 0.004 25 25"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        adr = m.actuator_actadr.numpy()[0]
        act_np = np.zeros((1, m.na), dtype=np.float32)
        act_np[0, adr] = 1.0
        act_np[0, adr + 1] = 0.0
        act_np[0, adr + 2] = 50.0
        ek.copy(d.act, ek.array(act_np, device=d.act.device))
        ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
        ctrl_np[0, 0] = 1.0
        ek.copy(d.ctrl, ek.array(ctrl_np, device=d.ctrl.device))
        array_fill(d.actuator_force, float('inf'))
        mjw.forward(m, d)
        K = 0.05
        R = 2.0
        alpha = 0.004
        dT = 50.0
        R_hot = R * (1.0 + alpha * dT)
        force_expected = K / R_hot * 1.0
        force_actual = d.actuator_force.numpy()[0, 0]
        np.testing.assert_allclose(force_actual, force_expected, atol=1e-05)

    def test_dcmotor_stateless_position_mode(self):
        xml = '\n    <mujoco>\n      <option timestep="0.001"/>\n      <worldbody>\n        <body>\n          <joint name="joint"/>\n          <geom size="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <dcmotor joint="joint" input="position" controller="2.0 0 0.5 0 0"\n                 motorconst="0.05" resistance="2.0"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
        ctrl_np[0, 0] = 5.0
        ek.copy(d.ctrl, ek.array(ctrl_np, device=d.ctrl.device))
        array_fill(d.actuator_force, float('inf'))
        mjw.forward(m, d)
        force_actual = d.actuator_force.numpy()[0, 0]
        np.testing.assert_allclose(force_actual, 0.25, atol=1e-05)
        qvel_np = np.zeros((1, m.nv), dtype=np.float32)
        qvel_np[0, 0] = 2.0
        ek.copy(d.qvel, ek.array(qvel_np, device=d.qvel.device))
        array_fill(d.actuator_force, float('inf'))
        mjw.forward(m, d)
        force_actual = d.actuator_force.numpy()[0, 0]
        np.testing.assert_allclose(force_actual, 0.2225, atol=1e-05)

    def test_dcmotor_stateless_velocity_mode(self):
        xml = '\n    <mujoco>\n      <option timestep="0.001"/>\n      <worldbody>\n        <body>\n          <joint name="joint"/>\n          <geom size="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <dcmotor joint="joint" input="velocity" controller="3.0 0 0 0 0"\n                 motorconst="0.05" resistance="2.0"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
        ctrl_np[0, 0] = 4.0
        ek.copy(d.ctrl, ek.array(ctrl_np, device=d.ctrl.device))
        qvel_np = np.zeros((1, m.nv), dtype=np.float32)
        qvel_np[0, 0] = 1.0
        ek.copy(d.qvel, ek.array(qvel_np, device=d.qvel.device))
        array_fill(d.actuator_force, float('inf'))
        mjw.forward(m, d)
        force_actual = d.actuator_force.numpy()[0, 0]
        np.testing.assert_allclose(force_actual, 0.22375, atol=1e-05)

    def test_dcmotor_stateful_velocity_mode(self):
        xml = '\n    <mujoco>\n      <option timestep="0.001"/>\n      <worldbody>\n        <body>\n          <joint name="joint"/>\n          <geom size="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <dcmotor joint="joint" input="velocity" controller="3.0 1.0 0 0 2.0"\n                 motorconst="0.05" resistance="2.0"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        adr = m.actuator_actadr.numpy()[0]
        act_np = np.zeros((1, m.na), dtype=np.float32)
        act_np[0, adr] = 2.0
        ek.copy(d.act, ek.array(act_np, device=d.act.device))
        ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
        ctrl_np[0, 0] = 4.0
        ek.copy(d.ctrl, ek.array(ctrl_np, device=d.ctrl.device))
        qvel_np = np.zeros((1, m.nv), dtype=np.float32)
        qvel_np[0, 0] = 1.0
        ek.copy(d.qvel, ek.array(qvel_np, device=d.qvel.device))
        array_fill(d.actuator_force, float('inf'))
        mjw.forward(m, d)
        force_actual = d.actuator_force.numpy()[0, 0]
        np.testing.assert_allclose(force_actual, 0.27375, atol=1e-05)
        qpos_np = np.zeros((1, m.nq), dtype=np.float32)
        qpos_np[0, 0] = 1.5
        ek.copy(d.qpos, ek.array(qpos_np, device=d.qpos.device))
        array_fill(d.actuator_force, float('inf'))
        mjw.forward(m, d)
        force_actual = d.actuator_force.numpy()[0, 0]
        np.testing.assert_allclose(force_actual, 0.23625, atol=1e-05)

    def test_dcmotor_current_plus_thermal(self):
        xml = '\n    <mujoco>\n      <option timestep="0.001"/>\n      <worldbody>\n        <body>\n          <joint name="joint" damping="10000"/>\n          <geom size="1" mass="10000"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <dcmotor joint="joint" motorconst="0.05" resistance="2.0"\n                 inductance="0.01 0" thermal="10 5 0 0.004 25 25"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        adr = m.actuator_actadr.numpy()[0]
        dT = 10.0
        current = 3.0
        act_np = np.zeros((1, m.na), dtype=np.float32)
        act_np[0, adr] = dT
        act_np[0, adr + 1] = current
        ek.copy(d.act, ek.array(act_np, device=d.act.device))
        V = 12.0
        ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
        ctrl_np[0, 0] = V
        ek.copy(d.ctrl, ek.array(ctrl_np, device=d.ctrl.device))
        array_fill(d.act_dot, float('inf'))
        array_fill(d.actuator_force, float('inf'))
        mjw.forward(m, d)
        K = 0.05
        R = 2.0
        te = 0.01 / R
        RT = 10.0
        C = 5.0
        h = 0.001
        R_hot = R * (1.0 + 0.004 * dT)
        T_dot_expected = (R_hot * current * current - dT / RT) / C
        act_dot_actual = d.act_dot.numpy()[0, adr]
        np.testing.assert_allclose(act_dot_actual, T_dot_expected, atol=0.001)
        omega = d.qvel.numpy()[0, 0]
        i_dot_expected = (V / R_hot - K / R_hot * omega - current) / te
        act_dot_actual = d.act_dot.numpy()[0, adr + 1]
        np.testing.assert_allclose(act_dot_actual, i_dot_expected, atol=0.01)
        act_dot_from_data = d.act_dot.numpy()[0, adr + 1]
        next_i = current + act_dot_from_data * te * (1.0 - np.exp(-h / te))
        force_expected = K * next_i
        force_actual = d.actuator_force.numpy()[0, 0]
        np.testing.assert_allclose(force_actual, force_expected, atol=0.0001)

    def test_dcmotor_current_rate_limit(self):
        xml = '\n    <mujoco>\n      <option timestep="0.001"/>\n      <worldbody>\n        <body>\n          <joint name="joint" damping="10000"/>\n          <geom size="1" mass="10000"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <dcmotor joint="joint" motorconst="0.05" resistance="2.0"\n                 inductance="0.01 0" saturation="0 0 100"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        adr = m.actuator_actadr.numpy()[0]
        act_np = np.zeros((1, m.na), dtype=np.float32)
        act_np[0, adr] = 0.0
        ek.copy(d.act, ek.array(act_np, device=d.act.device))
        V = 12.0
        ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
        ctrl_np[0, 0] = V
        ek.copy(d.ctrl, ek.array(ctrl_np, device=d.ctrl.device))
        array_fill(d.act_dot, float('inf'))
        mjw.forward(m, d)
        dimax = 100.0
        act_dot_actual = d.act_dot.numpy()[0, adr]
        np.testing.assert_allclose(act_dot_actual, dimax, atol=1e-05)
        ctrl_np[0, 0] = -V
        ek.copy(d.ctrl, ek.array(ctrl_np, device=d.ctrl.device))
        array_fill(d.act_dot, float('inf'))
        mjw.forward(m, d)
        act_dot_actual = d.act_dot.numpy()[0, adr]
        np.testing.assert_allclose(act_dot_actual, -dimax, atol=1e-05)

    def test_dcmotor_voltage_limit(self):
        xml = '\n    <mujoco>\n      <worldbody>\n        <body>\n          <joint name="joint"/>\n          <geom size="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <dcmotor joint="joint" motorconst="0.05" resistance="2.0"\n                 input="position" controller="1 0 0 0 0 10.0"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
        ctrl_np[0, 0] = 20.0
        ek.copy(d.ctrl, ek.array(ctrl_np, device=d.ctrl.device))
        mjw.forward(m, d)
        force_actual = d.actuator_force.numpy()[0, 0]
        np.testing.assert_allclose(force_actual, 0.25, atol=1e-05)
        ctrl_np[0, 0] = -20.0
        ek.copy(d.ctrl, ek.array(ctrl_np, device=d.ctrl.device))
        array_fill(d.actuator_force, float('inf'))
        mjw.forward(m, d)
        force_actual = d.actuator_force.numpy()[0, 0]
        np.testing.assert_allclose(force_actual, -0.25, atol=1e-05)

    def test_dcmotor_integral_clamp(self):
        xml = '\n    <mujoco>\n      <option timestep="0.001"/>\n      <worldbody>\n        <body>\n          <joint name="joint"/>\n          <geom size="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <dcmotor joint="joint" input="position" controller="2.0 0.5 0 0 5.0"\n                 motorconst="0.05" resistance="2.0"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        adr = m.actuator_actadr.numpy()[0]
        act_np = np.zeros((1, m.na), dtype=np.float32)
        act_np[0, adr] = 5.0
        ek.copy(d.act, ek.array(act_np, device=d.act.device))
        ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
        ctrl_np[0, 0] = 1.0
        ek.copy(d.ctrl, ek.array(ctrl_np, device=d.ctrl.device))
        qpos_np = np.zeros((1, m.nq), dtype=np.float32)
        ek.copy(d.qpos, ek.array(qpos_np, device=d.qpos.device))
        array_fill(d.act_dot, float('inf'))
        mjw.forward(m, d)
        act_dot_actual = d.act_dot.numpy()[0, adr]
        np.testing.assert_allclose(act_dot_actual, 0.0, atol=1e-05)
        ctrl_np[0, 0] = -1.0
        ek.copy(d.ctrl, ek.array(ctrl_np, device=d.ctrl.device))
        array_fill(d.act_dot, float('inf'))
        mjw.forward(m, d)
        act_dot_actual = d.act_dot.numpy()[0, adr]
        np.testing.assert_allclose(act_dot_actual, -1.0, atol=1e-05)
        act_np[0, adr] = -5.0
        ek.copy(d.act, ek.array(act_np, device=d.act.device))
        ctrl_np[0, 0] = -1.0
        ek.copy(d.ctrl, ek.array(ctrl_np, device=d.ctrl.device))
        array_fill(d.act_dot, float('inf'))
        mjw.forward(m, d)
        act_dot_actual = d.act_dot.numpy()[0, adr]
        np.testing.assert_allclose(act_dot_actual, 0.0, atol=1e-05)

    def test_dcmotor_lugre_steady_state(self):
        v_S = 10.0
        F_C = 0.5
        F_S = 0.7
        sigma0 = 100.0
        v = 0.5
        ratio = v / v_S
        g_v = F_C + (F_S - F_C) * np.exp(-ratio * ratio)
        z_ss = g_v / sigma0
        xml = f'\n    <mujoco>\n      <option timestep="0.001"/>\n      <worldbody>\n        <body>\n          <joint name="joint"/>\n          <geom size="1" mass="1e6"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <dcmotor joint="joint" motorconst="0.05" resistance="2.0"\n                 damping="0.01" lugre="100 1 0.5 0.7 10"/>\n      </actuator>\n      <keyframe>\n        <key qpos="0" qvel="{v}" act="{z_ss}"/>\n      </keyframe>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml, keyframe=0)
        adr = m.actuator_actadr.numpy()[0]
        array_fill(d.act_dot, float('inf'))
        array_fill(d.actuator_force, float('inf'))
        mjw.forward(m, d)
        act_actual = d.act.numpy()[0, adr]
        np.testing.assert_allclose(act_actual, z_ss, atol=0.0001)
        act_dot_actual = d.act_dot.numpy()[0, adr]
        np.testing.assert_allclose(act_dot_actual, 0.0, atol=0.0001)
        K = 0.05
        R = 2.0
        back_emf = K * K / R * v
        lugre_ss = g_v
        force_expected = -back_emf - lugre_ss
        force_actual = d.actuator_force.numpy()[0, 0]
        np.testing.assert_allclose(force_actual, force_expected, atol=0.001)

    def test_dcmotor_lugre_bristle_spring(self):
        xml = '\n    <mujoco>\n      <worldbody>\n        <body>\n          <joint name="joint"/>\n          <geom size="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <dcmotor joint="joint" motorconst="0.05" resistance="2.0"\n                 damping="0.01" lugre="100 1 0.5 0.7 10"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        adr = m.actuator_actadr.numpy()[0]
        X = 0.01
        act_np = np.zeros((1, m.na), dtype=np.float32)
        act_np[0, adr] = X
        ek.copy(d.act, ek.array(act_np, device=d.act.device))
        ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
        ek.copy(d.ctrl, ek.array(ctrl_np, device=d.ctrl.device))
        array_fill(d.actuator_force, float('inf'))
        mjw.forward(m, d)
        sigma0 = 100.0
        force_expected = -sigma0 * X
        force_actual = d.actuator_force.numpy()[0, 0]
        np.testing.assert_allclose(force_actual, force_expected, atol=1e-05)

    @parameterized.product(jacobian=(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE), actuation=(0, DisableBit.ACTUATION), damper=(0, DisableBit.DAMPER))
    def test_implicit_full(self, jacobian, actuation, damper):
        """Test IMPLICIT integrator parity with MuJoCo C."""
        (mjm, mjd, _, _) = test_data.fixture('pendula.xml', overrides={'opt.jacobian': jacobian, 'opt.disableflags': DisableBit.CONTACT | actuation | damper, 'opt.integrator': IntegratorType.IMPLICIT, 'opt.enableflags': EnableBit.INVDISCRETE})
        mjm.actuator_gainprm[:, 2] = np.random.uniform(low=0.01, high=10.0, size=mjm.actuator_gainprm[:, 2].shape)
        mjm.actuator_gaintype[3] = GainType.AFFINE
        mjm.actuator_gaintype[6] = GainType.AFFINE
        mjm.actuator_biastype[0:3] = BiasType.AFFINE
        mjm.actuator_biastype[4:6] = BiasType.AFFINE
        mjm.actuator_biasprm[0:3, 2] = -1.0
        mjm.actuator_biasprm[4:6, 2] = -1.0
        mjm.actuator_ctrlrange[3:7] = 10.0
        mjm.actuator_gear[:] = 1.0
        mjd.qvel = np.random.uniform(low=-0.01, high=0.01, size=mjd.qvel.shape)
        mjd.ctrl = np.random.uniform(low=-0.1, high=0.1, size=mjd.ctrl.shape)
        mjd.act = np.random.uniform(low=-0.1, high=0.1, size=mjd.act.shape)
        mujoco.mj_forward(mjm, mjd)
        m = mjw.put_model(mjm, device=device())
        d = mjw.put_data(mjm, mjd, device=device())
        d.efc.Ma = array_from_data(mjd.qfrc_constraint + mjd.qfrc_smooth, dtype=float, device=device(), shape=(1, -1))
        mujoco.mj_implicit(mjm, mjd)
        mjw.implicit(m, d)
        np.testing.assert_allclose(d.qpos.numpy()[0], mjd.qpos, atol=0.001, rtol=0.001, err_msg='qpos')
        np.testing.assert_allclose(d.act.numpy()[0], mjd.act, atol=0.001, rtol=0.001, err_msg='act')

    def test_euler_implicit_equivalent(self):
        """Euler and IMPLICIT produce near-identical results with only joint damping.

    Ported from MuJoCo C engine_forward_test.cc EulerImplicitEquivalent.
    """
        xml = '\n    <mujoco>\n      <option integrator="Euler">\n        <flag contact="disable"/>\n      </option>\n      <worldbody>\n        <body>\n          <joint type="hinge" damping="2"/>\n          <geom size="0.1"/>\n          <body pos="0.1 0 0">\n            <joint type="hinge" damping="3"/>\n            <geom size="0.1"/>\n          </body>\n        </body>\n      </worldbody>\n    </mujoco>\n    '
        mjm_euler = mujoco.MjModel.from_xml_string(xml)
        mjd_euler = mujoco.MjData(mjm_euler)
        mjm_implicit = mujoco.MjModel.from_xml_string(xml)
        mjm_implicit.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICIT
        mjd_implicit = mujoco.MjData(mjm_implicit)
        qvel = np.array([1.0, -1.0])
        mjd_euler.qvel = qvel.copy()
        mjd_implicit.qvel = qvel.copy()
        mujoco.mj_step(mjm_euler, mjd_euler)
        mujoco.mj_step(mjm_implicit, mjd_implicit)
        m = mjw.put_model(mjm_implicit, device=device())
        d = mjw.put_data(mjm_implicit, mujoco.MjData(mjm_implicit), device=device())
        d.qvel = ek.array(qvel.reshape(1, -1), dtype=float, device=device())
        mjw.step(m, d)
        np.testing.assert_allclose(d.qpos.numpy()[0], mjd_euler.qpos, atol=0.001, err_msg='Euler and IMPLICIT should produce similar results with only joint damping')

    def test_energy_conservation(self):
        """Energy conservation: IMPLICIT should conserve energy better than Euler.

    Ported from MuJoCo C engine_forward_test.cc EnergyConservation.
    """
        xml = '\n    <mujoco>\n      <option integrator="Euler" timestep="0.01">\n        <flag energy="enable" contact="disable"/>\n      </option>\n      <worldbody>\n        <body>\n          <joint type="hinge"/>\n          <geom size="0.1" mass="1"/>\n          <body pos="0.1 0 0">\n            <joint type="hinge"/>\n            <geom size="0.1" mass="1"/>\n          </body>\n        </body>\n      </worldbody>\n    </mujoco>\n    '
        qvel0 = np.array([1.0, -1.0])
        mjm = mujoco.MjModel.from_xml_string(xml)
        mjd = mujoco.MjData(mjm)
        mjd.qvel = qvel0.copy()
        for _ in range(5):
            mujoco.mj_step(mjm, mjd)
        energy_euler = mjd.energy.sum()
        mjm.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICIT
        mjd = mujoco.MjData(mjm)
        mjd.qvel = qvel0.copy()
        for _ in range(5):
            mujoco.mj_step(mjm, mjd)
        energy_implicit_c = mjd.energy.sum()
        mjm_warp = mujoco.MjModel.from_xml_string(xml)
        mjm_warp.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICIT
        m = mjw.put_model(mjm_warp, device=device())
        d = mjw.put_data(mjm_warp, mujoco.MjData(mjm_warp), device=device())
        d.qvel = ek.array(qvel0.reshape(1, -1), dtype=float, device=device())
        for _ in range(5):
            mjw.step(m, d)
        energy_implicit_warp = d.energy.numpy()[0].sum()
        mjd_init = mujoco.MjData(mjm)
        mjd_init.qvel = qvel0.copy()
        mujoco.mj_forward(mjm, mjd_init)
        energy_init = mjd_init.energy.sum()
        np.testing.assert_allclose(energy_implicit_warp, energy_implicit_c, atol=0.001, err_msg='Warp IMPLICIT energy should match C IMPLICIT energy')
if __name__ == '__main__':
    absltest.main()
