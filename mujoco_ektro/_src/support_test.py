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
"""Tests for support functions."""
from itertools import chain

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
from mujoco_ektro import ConeType
from mujoco_ektro import State
from mujoco_ektro import test_data
from mujoco_ektro._src import io
from mujoco_ektro._src import island
from mujoco_ektro._src import solver
from mujoco_ektro._src import support
from mujoco_ektro._src import types
from mujoco_ektro._src.block_cholesky import create_blocked_cholesky_factorize_solve_func

_TOLERANCE = 5e-05

def _assert_eq(a, b, name):
    tol = _TOLERANCE * 10
    err_msg = f'mismatch: {name}'
    np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)

class SupportTest(parameterized.TestCase):

    def setUp(self):
        super().setUp()
        io.ENABLE_ISLANDS = True

    def tearDown(self):
        io.ENABLE_ISLANDS = False
        super().tearDown()

    @parameterized.parameters(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
    def test_mul_m(self, jacobian):
        """Tests mul_m."""
        (mjm, mjd, m, d) = test_data.fixture('pendula.xml', overrides={'opt.jacobian': jacobian})
        mj_res = np.zeros(mjm.nv)
        mj_vec = np.random.uniform(low=-1.0, high=1.0, size=mjm.nv)
        mujoco.mj_mulM(mjm, mjd, mj_res, mj_vec)
        res = ek.zeros((1, mjm.nv), dtype=ek.float32, device=device())
        vec = ek.array.from_numpy(np.expand_dims(mj_vec, axis=0), dtype=ek.float32, device=device())
        mjw.mul_m(m, d, res, vec)
        _assert_eq(res.numpy()[0], mj_res, f'mul_m ({jacobian})')

    def test_xfrc_accumulated(self):
        """Tests that xfrc_accumulate output matches mj_xfrcAccumulate."""
        (mjm, mjd, m, d) = test_data.fixture('pendula.xml')
        xfrc = np.random.randn(*d.xfrc_applied.numpy().shape)
        d.xfrc_applied = ek.array.from_numpy(xfrc, dtype=ek.spatial_vector, device=device())
        qfrc = ek.zeros((1, mjm.nv), dtype=ek.float32, device=device())
        mjw.xfrc_accumulate(m, d, qfrc)
        qfrc_expected = np.zeros(m.nv)
        xfrc = xfrc[0]
        for i in range(1, m.nbody):
            mujoco.mj_applyFT(mjm, mjd, xfrc[i, :3], xfrc[i, 3:], mjd.xipos[i], i, qfrc_expected)
        np.testing.assert_almost_equal(qfrc.numpy()[0], qfrc_expected, 6)

    @parameterized.parameters((ConeType.PYRAMIDAL, 1, False), (ConeType.PYRAMIDAL, 3, False), (ConeType.PYRAMIDAL, 4, False), (ConeType.PYRAMIDAL, 6, False), (ConeType.PYRAMIDAL, 1, True), (ConeType.PYRAMIDAL, 3, True), (ConeType.PYRAMIDAL, 4, True), (ConeType.PYRAMIDAL, 6, True), (ConeType.ELLIPTIC, 1, False), (ConeType.ELLIPTIC, 3, False), (ConeType.ELLIPTIC, 4, False), (ConeType.ELLIPTIC, 6, False), (ConeType.ELLIPTIC, 1, True), (ConeType.ELLIPTIC, 3, True), (ConeType.ELLIPTIC, 4, True), (ConeType.ELLIPTIC, 6, True))
    def test_contact_force(self, cone, condim, to_world_frame):
        _CONTACT = f'\n      <mujoco>\n        <worldbody>\n          <geom type="plane" size="10 10 .001"/>\n          <body pos="0 0 1">\n            <freejoint/>\n            <geom fromto="-.4 0 0 .4 0 0" size=".05 .1" type="capsule" condim="{condim}" friction="1 1 1"/>\n          </body>\n        </worldbody>\n        <keyframe>\n          <key qpos="0 0 0.04 1 0 0 0" qvel="-1 -1 -1 .1 .1 .1"/>\n        </keyframe>\n      </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=_CONTACT, keyframe=0, overrides={'opt.cone': cone})
        mj_force = np.zeros(6, dtype=float)
        mujoco.mj_contactForce(mjm, mjd, 0, mj_force)
        contact_ids = ek.zeros(1, dtype=int, device=device())
        force = ek.zeros(1, dtype=ek.spatial_vector, device=device())
        mjw.contact_force(m, d, contact_ids, to_world_frame, force)
        if to_world_frame:
            frame = mjd.contact.frame[0].reshape((3, 3))
            mj_force = np.concatenate([frame.T @ mj_force[:3], frame.T @ mj_force[3:]])
        _assert_eq(force.numpy()[0], mj_force, 'contact force')

    @parameterized.parameters('constraints.xml', 'pendula.xml')
    def test_get_state(self, xml):
        (mjm, mjd, m, d) = test_data.fixture(xml, keyframe=0, ctrl_noise=1.0, qfrc_noise=1.0, xfrc_noise=1.0, mocap_noise=1.0)
        size = mujoco.mj_stateSize(mjm, mujoco.mjtState.mjSTATE_INTEGRATION)
        mj_state = np.zeros(size)
        mujoco.mj_getState(mjm, mjd, mj_state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mjw_state = ek.zeros((d.nworld, size), dtype=float, device=device())
        mjw.get_state(m, d, mjw_state, State.INTEGRATION)
        _assert_eq(mjw_state.numpy()[0], mj_state, 'state')
        d2 = mjw.put_data(mjm, mjd, nworld=2, device=device())
        mjw_state2 = ek.zeros((d2.nworld, size), dtype=float, device=device())
        active = ek.array([False, True], dtype=bool, device=device())
        mjw.get_state(m, d2, mjw_state2, State.INTEGRATION, active=active)
        _assert_eq(mjw_state2.numpy()[0], 0, 'state0')
        _assert_eq(mjw_state2.numpy()[1], mj_state, 'state1')

    @parameterized.parameters('constraints.xml', 'pendula.xml')
    def test_set_state(self, xml):
        (mjm, mjd, m, d) = test_data.fixture(xml, keyframe=0, ctrl_noise=1.0, qfrc_noise=1.0, xfrc_noise=1.0, mocap_noise=1.0)
        size = mujoco.mj_stateSize(mjm, mujoco.mjtState.mjSTATE_INTEGRATION)
        mj_state = np.zeros(size)
        mujoco.mj_getState(mjm, mjd, mj_state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mjw_state = ek.array(np.expand_dims(mj_state, axis=0), dtype=float, device=device())
        mjw.set_state(m, d, mjw_state, State.INTEGRATION)
        state_integration = ['time', 'qpos', 'qvel', 'act', 'qacc_warmstart', 'ctrl', 'qfrc_applied', 'xfrc_applied', 'eq_active', 'mocap_pos', 'mocap_quat']
        for field in state_integration:
            _assert_eq(getattr(d, field).numpy()[0], getattr(mjd, field), field)
        d2 = mjw.make_data(mjm, nworld=2, device=device())
        mjw_state2 = ek.array(np.tile(mj_state, (2, 1)), dtype=float, device=device())
        active = ek.array([False, True], dtype=bool, device=device())
        mjw.set_state(m, d2, mjw_state2, State.INTEGRATION, active=active)
        for field in state_integration:
            _assert_eq(getattr(d2, field).numpy()[1], getattr(mjd, field), field)

    def test_block_cholesky(self):
        """Tests block Cholesky decomposition and solve against numpy using n_humanoid model."""
        (mjm, mjd, m, d) = test_data.fixture('humanoid/n_humanoid.xml')
        np.random.seed(42)
        mjd.qpos[:] += np.random.uniform(-0.1, 0.1, mjm.nq)
        mjd.qvel[:] += np.random.uniform(-0.1, 0.1, mjm.nv)
        mujoco.mj_step(mjm, mjd, 10)
        mujoco.mj_forward(mjm, mjd)
        m = mjw.put_model(mjm, device=device())
        d = mjw.put_data(mjm, mjd, nworld=1, device=device())
        mjw.forward(m, d)
        nv = m.nv
        nv_pad = m.nv_pad
        nworld = d.nworld

        TILE_SIZE = 16
        NV_PAD = int(nv_pad)
        blocked_cholesky_factorize_solve_func = create_blocked_cholesky_factorize_solve_func(TILE_SIZE, NV_PAD)

        @ek.kernel
        def fused_cholesky_kernel(
            grad_in: ek.array2d[float],
            h_in: ek.array3d[float],
            done_in: ek.array[bool],
            hfactor_in: ek.array3d[float],
            Mgrad_out: ek.array2d[float],
        ):
            worldid = ek.tid()
            if done_in[worldid]:
                return
            blocked_cholesky_factorize_solve_func(
                h_in[worldid], grad_in[worldid], NV_PAD, hfactor_in[worldid], Mgrad_out[worldid]
            )

        b = np.random.randn(nv).astype(np.float32)
        A = np.random.randn(nv, nv).astype(np.float32)
        SPD_active_hessian = A @ A.T + nv * np.eye(nv, dtype=A.dtype)
        h_np = np.zeros((nworld, nv_pad, nv_pad), dtype=float)
        h_np[0, :nv, :nv] = SPD_active_hessian
        padding_size = nv_pad - nv
        if padding_size > 0:
            h_np[0, nv:, nv:] = np.eye(padding_size, dtype=np.float32)
        h = ek.array(h_np, dtype=float, device=device())
        grad_np = np.zeros((nworld, nv_pad))
        grad_np[0, :nv] = b
        grad = ek.array(grad_np, dtype=float, device=device())
        L_init = np.zeros((nworld, nv_pad, nv_pad), dtype=np.float32)
        L_init[0, nv:, nv:] = np.eye(nv_pad - nv, dtype=np.float32)
        hfactor_fused = ek.array(L_init, dtype=float, device=device())
        Mgrad_fused = ek.zeros((nworld, nv_pad), dtype=float, device=device())
        done = ek.zeros((nworld,), dtype=bool, device=device())
        ek.launch(
            fused_cholesky_kernel,
            dim=nworld,
            args=[grad, h, done, hfactor_fused, Mgrad_fused],
            device=h.device,
            tile_group_size=64,
        )
        ek.synchronize(device())
        U_result = hfactor_fused.numpy()[0]
        x_result = Mgrad_fused.numpy()[0]
        np.testing.assert_array_equal(U_result[nv:, :nv], 0.0, err_msg='padding rows in active region were overwritten')
        np.testing.assert_array_equal(U_result[:nv, nv:], 0.0, err_msg='padding columns in active region were overwritten')
        padding_size = nv_pad - nv
        if padding_size > 0:
            padding_square = U_result[nv:, nv:]
            expected_identity = np.eye(padding_size, dtype=np.float32)
            np.testing.assert_allclose(padding_square, expected_identity, rtol=1e-06, atol=1e-06, err_msg='Padding region should remain identity after factorization')
        U_numpy = np.linalg.cholesky(SPD_active_hessian).T
        np.testing.assert_allclose(U_result[:nv, :nv], U_numpy, rtol=0.0001, atol=0.0001, err_msg='Cholesky decomposition mismatch with numpy')
        A_reconstructed = U_result[:nv, :nv].T @ U_result[:nv, :nv]
        np.testing.assert_allclose(A_reconstructed, SPD_active_hessian, rtol=1e-05, atol=1e-05, err_msg='U.T @ U does not equal symmetrized Hessian')
        x_numpy = np.linalg.solve(SPD_active_hessian, b)
        np.testing.assert_allclose(x_result[:nv], x_numpy, rtol=0.001, atol=0.001, err_msg='Solution mismatch with numpy')

        h_values = h.to_list()
        grad_values = grad.to_list()
        solution_values = Mgrad_fused.to_list()
        factor_values = hfactor_fused.to_list()
        for copies in (3, 4, 16):
            with self.subTest(copies=copies, device=device()):
                batch_worlds = nworld * copies
                batch_h = ek.array(h_values * copies, dtype=h.dtype, device=device())
                batch_grad = ek.array(
                    [[scale * value for value in row] for scale in range(1, copies + 1) for row in grad_values],
                    dtype=grad.dtype,
                    device=device(),
                )
                expected_solutions = [
                    [scale * value for value in row]
                    for scale in range(1, copies + 1)
                    for row in solution_values
                ]
                expected_factors = factor_values * copies
                batch_done = ek.zeros(batch_worlds, dtype=bool, device=device())
                batch_factor = ek.zeros(
                    (batch_worlds, nv_pad, nv_pad), dtype=hfactor_fused.dtype, device=device()
                )
                batch_solution = ek.zeros(
                    (batch_worlds, nv_pad), dtype=Mgrad_fused.dtype, device=device()
                )
                unchanged = ek.zeros(batch_worlds, dtype=ek.int32, device=device())
                ek.launch(
                    solver._update_gradient_cholesky_blocked(TILE_SIZE, NV_PAD),
                    args=[batch_done, batch_grad, batch_h, batch_factor, batch_solution],
                    dim=batch_worlds,
                    device=device(),
                    tile_group_size=64,
                )
                ek.synchronize(device())
                for actual, expected in zip(
                    chain.from_iterable(chain.from_iterable(batch_factor.to_list())),
                    chain.from_iterable(chain.from_iterable(expected_factors)),
                    strict=True,
                ):
                    self.assertLessEqual(abs(actual - expected), 0.0001 + 0.0001 * abs(expected))
                for actual, expected in zip(
                    chain.from_iterable(batch_solution.to_list()),
                    chain.from_iterable(expected_solutions),
                    strict=True,
                ):
                    self.assertLessEqual(abs(actual - expected), 0.001 + 0.001 * abs(expected))

                factor_snapshot = batch_factor.to_list()
                ek.fill(batch_solution, 0)
                ek.launch(
                    solver._update_gradient_cholesky_blocked_skip_unchanged(TILE_SIZE, NV_PAD),
                    args=[batch_done, batch_grad, batch_h, unchanged, batch_factor, batch_solution],
                    dim=batch_worlds,
                    device=device(),
                    tile_group_size=64,
                )
                ek.synchronize(device())
                self.assertEqual(batch_factor.to_list(), factor_snapshot)
                for actual, expected in zip(
                    chain.from_iterable(batch_solution.to_list()),
                    chain.from_iterable(expected_solutions),
                    strict=True,
                ):
                    self.assertLessEqual(abs(actual - expected), 0.001 + 0.001 * abs(expected))
                self.assertEqual(batch_h.to_list(), h_values * copies)

    @parameterized.parameters(('pendula.xml', 1), ('pendula.xml', 2), ('humanoid/n_humanoid.xml', 1), ('humanoid/n_humanoid.xml', 5), ('constraints.xml', 1))
    def test_jac(self, xml, bodyid):
        """Tests jac against mj_jac."""
        (mjm, mjd, m, d) = test_data.fixture(xml)
        point = mjd.xipos[bodyid]
        jacp_mj = np.zeros((3, mjm.nv))
        jacr_mj = np.zeros((3, mjm.nv))
        mujoco.mj_jac(mjm, mjd, jacp_mj, jacr_mj, point, bodyid)
        point_wp = ek.array([point], dtype=ek.vec3, device=device())
        bodyid_wp = ek.array([bodyid], dtype=int, device=device())
        jacp_wp = ek.zeros((1, 3, mjm.nv), dtype=float, device=device())
        jacr_wp = ek.zeros((1, 3, mjm.nv), dtype=float, device=device())
        mjw.jac(m, d, jacp_wp, jacr_wp, point_wp, bodyid_wp)
        _assert_eq(jacp_wp.numpy()[0], jacp_mj, f'jacp ({xml}, body {bodyid})')
        _assert_eq(jacr_wp.numpy()[0], jacr_mj, f'jacr ({xml}, body {bodyid})')

    def test_jac_optional_outputs(self):
        """Tests jac with None outputs."""
        (mjm, mjd, m, d) = test_data.fixture('pendula.xml')
        point = mjd.xipos[1]
        point_wp = ek.array([point], dtype=ek.vec3, device=device())
        bodyid_wp = ek.array([1], dtype=int, device=device())
        jacp_wp = ek.zeros((1, 3, mjm.nv), dtype=float, device=device())
        jacr_wp = ek.zeros((1, 3, mjm.nv), dtype=float, device=device())
        jacp_mj = np.zeros((3, mjm.nv))
        jacr_mj = np.zeros((3, mjm.nv))
        mujoco.mj_jac(mjm, mjd, jacp_mj, jacr_mj, point, 1)
        mjw.jac(m, d, jacp_wp, None, point_wp, bodyid_wp)
        _assert_eq(jacp_wp.numpy()[0], jacp_mj, 'jacp (optional jacr)')
        mjw.jac(m, d, None, jacr_wp, point_wp, bodyid_wp)
        _assert_eq(jacr_wp.numpy()[0], jacr_mj, 'jacr (optional jacp)')
        mjw.jac(m, d, None, None, point_wp, bodyid_wp)

    def test_jac_nworld(self):
        """Tests jac with multiple worlds."""
        (mjm, mjd, m, d) = test_data.fixture('pendula.xml', nworld=2)
        bodyid = 1
        point = mjd.xipos[bodyid]
        jacp_mj = np.zeros((3, mjm.nv))
        jacr_mj = np.zeros((3, mjm.nv))
        mujoco.mj_jac(mjm, mjd, jacp_mj, jacr_mj, point, bodyid)
        point_wp = ek.array([point, point], dtype=ek.vec3, device=device())
        bodyid_wp = ek.array([bodyid, bodyid], dtype=int, device=device())
        jacp_wp = ek.zeros((2, 3, mjm.nv), dtype=float, device=device())
        jacr_wp = ek.zeros((2, 3, mjm.nv), dtype=float, device=device())
        mjw.jac(m, d, jacp_wp, jacr_wp, point_wp, bodyid_wp)
        for w in range(2):
            _assert_eq(jacp_wp.numpy()[w], jacp_mj, f'jacp world {w}')
            _assert_eq(jacr_wp.numpy()[w], jacr_mj, f'jacr world {w}')

    @parameterized.parameters(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
    def test_mul_m_island(self, jacobian):
        """Tests mul_m_island matches mul_m for all islands in parallel."""
        (mjm, mjd, m, d) = test_data.fixture('constraints.xml', overrides={'opt.jacobian': jacobian})
        m.opt.disableflags &= ~types.DisableBit.ISLAND
        ctx = solver._create_island_solver_context(m, d)
        island.compute_island_mapping(m, d, ctx)
        np.random.seed(0)
        vec_np = np.random.randn(1, m.nv).astype(np.float32)
        vec_global = ek.array.from_numpy(vec_np, dtype=float, device=device())
        res_global = ek.zeros((1, m.nv), dtype=float, device=device())
        mjw.mul_m(m, d, res_global, vec_global)
        res_global_np = res_global.numpy()[0]
        nidof = d.nidof.numpy()[0]
        map_idof2dof = d.map_idof2dof.numpy()[0]
        vec_island_np = np.zeros((1, m.nv), dtype=np.float32)
        for idof in range(nidof):
            vec_island_np[0, idof] = vec_np[0, map_idof2dof[idof]]
        vec_island = ek.array.from_numpy(vec_island_np, dtype=float, device=device())
        res_island = ek.zeros((1, m.nv), dtype=float, device=device())
        support.mul_m_island(m, d, res_island, vec_island, d.nidof, d.map_idof2dof, d.map_dof2idof, d.dof_islandid)
        res_island_np = res_island.numpy()[0]
        for idof in range(nidof):
            dof = map_idof2dof[idof]
            dof_isl = d.dof_island.numpy()[0, dof]
            if dof_isl >= 0:
                _assert_eq(res_island_np[idof], res_global_np[dof], f'mul_m_island idof={idof} dof={dof}')

    def test_userdata_get_set_reset(self):
        xml = '''
    <mujoco>
      <size nuserdata="4"/>
      <worldbody>
        <body name="body">
          <joint type="free"/>
          <geom size="0.1" type="sphere"/>
        </body>
      </worldbody>
    </mujoco>
    '''
        mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=2)
        self.assertEqual(m.nuserdata, 4)
        self.assertEqual(d.userdata.shape, (2, 4))

        userdata_val = np.array([1.2, 3.4, 5.6, 7.8])
        mjd.userdata[:] = userdata_val

        d = mjw.put_data(mjm, mjd, nworld=2, device=device())
        _assert_eq(d.userdata.numpy()[0], userdata_val, 'put_data userdata')

        size = mujoco.mj_stateSize(mjm, mujoco.mjtState.mjSTATE_INTEGRATION)
        mjw_state = ek.zeros((d.nworld, size), dtype=float, device=device())
        mjw.get_state(m, d, mjw_state, State.INTEGRATION)

        d2 = mjw.make_data(mjm, nworld=2, device=device())
        mjw.set_state(m, d2, mjw_state, State.INTEGRATION)
        _assert_eq(d2.userdata.numpy()[0], userdata_val, 'set_state userdata')

        mjd2 = mujoco.MjData(mjm)
        mjw.get_data_into(mjd2, mjm, d2, world_id=0)
        _assert_eq(mjd2.userdata, userdata_val, 'get_data_into userdata')

        mjw.reset_data(m, d2)
        _assert_eq(d2.userdata.numpy()[0], np.zeros(4), 'reset_data userdata')

if __name__ == '__main__':
    absltest.main()
