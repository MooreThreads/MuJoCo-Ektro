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
"""Tests for smooth dynamics functions."""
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
from mujoco_ektro import DisableBit
from mujoco_ektro import test_data
_TOLERANCE = 5e-05

def _assert_eq(a, b, name):
    tol = _TOLERANCE * 10
    err_msg = f'mismatch: {name}'
    np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)

class SmoothTest(parameterized.TestCase):

    def test_fixed_body_geom_follows_per_world_placement(self):
        xml = """<mujoco><worldbody><body name="base">
          <geom pos="0.1 0 0" type="box" size=".1 .2 .3"/>
        </body></worldbody></mujoco>"""
        host, host_data, model, data = test_data.fixture(xml=xml, nworld=2)
        positions = np.repeat(host.body_pos[None], 2, axis=0)
        rotations = np.repeat(host.body_quat[None], 2, axis=0)
        positions[1, 1] = [1, 2, 3]
        rotations[1, 1] = [0.5, 0.5, 0.5, 0.5]
        model.body_pos = array_from_data(positions, dtype=ek.vec3, shape=(2, host.nbody), device=device())
        model.body_quat = array_from_data(rotations, dtype=ek.quat, shape=(2, host.nbody), device=device())
        mjw.kinematics(model, data)
        for row in range(2):
            host.body_pos[:] = positions[row]
            host.body_quat[:] = rotations[row]
            mujoco.mj_kinematics(host, host_data)
            _assert_eq(data.geom_xpos.numpy()[row], host_data.geom_xpos, "fixed geom position")
            _assert_eq(data.geom_xmat.numpy()[row], host_data.geom_xmat.reshape(-1, 3, 3), "fixed geom rotation")

    def test_mocap_kinematics(self):
        """Tests that mocap bodies and child bodies are correctly updated after mocap_pos changes.

    This is a regression test for a bug where mocap positions were updated after kinematics,
    causing child bodies of mocap bodies to have incorrect positions based on stale mocap data.
    """
        xml = '\n    <mujoco>\n      <worldbody>\n        <body name="mocap_parent" mocap="true">\n          <geom type="sphere" size="0.1"/>\n          <body name="child" pos="1 0 0">\n            <geom type="box" size="0.1 0.1 0.1"/>\n            <site name="child_site" pos="0.5 0 0"/>\n          </body>\n        </body>\n      </worldbody>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        self.assertEqual(m.nmocap, 1)
        mocap_body_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, 'mocap_parent')
        child_body_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, 'child')
        child_site_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, 'child_site')
        mjw.kinematics(m, d)
        initial_mocap_xpos = d.xpos.numpy()[0, mocap_body_id]
        initial_child_xpos = d.xpos.numpy()[0, child_body_id]
        initial_site_xpos = d.site_xpos.numpy()[0, child_site_id].copy()
        _assert_eq(d.xpos.numpy()[0], mjd.xpos, 'initial xpos')
        _assert_eq(initial_child_xpos, [1.0, 0.0, 0.0], 'initial child xpos')
        _assert_eq(initial_site_xpos, [1.5, 0.0, 0.0], 'initial site xpos')
        new_mocap_pos = np.array([[2.0, 3.0, 4.0]], dtype=np.float32)
        array_assign(d.mocap_pos, new_mocap_pos)
        mjd.mocap_pos[:] = new_mocap_pos
        mjw.kinematics(m, d)
        mujoco.mj_kinematics(mjm, mjd)
        updated_mocap_xpos = d.xpos.numpy()[0, mocap_body_id]
        updated_child_xpos = d.xpos.numpy()[0, child_body_id]
        updated_site_xpos = d.site_xpos.numpy()[0, child_site_id]
        _assert_eq(updated_mocap_xpos, new_mocap_pos[0], 'Mocap body should be at new position')
        expected_child_pos = new_mocap_pos[0] + np.array([1.0, 0.0, 0.0])
        _assert_eq(updated_child_xpos, expected_child_pos, 'Child body should be offset from NEW mocap position')
        expected_site_pos = new_mocap_pos[0] + np.array([1.5, 0.0, 0.0])
        _assert_eq(updated_site_xpos, expected_site_pos, 'Site should be offset from NEW mocap position')
        _assert_eq(d.xpos.numpy()[0], mjd.xpos, 'updated xpos')
        _assert_eq(d.site_xpos.numpy()[0], mjd.site_xpos, 'updated site_xpos')

    @parameterized.parameters(True, False)
    def test_kinematics(self, make_data):
        """Tests kinematics."""
        nworld = 2
        (mjm, mjd, m, d) = test_data.fixture('pendula.xml', nworld=nworld, keyframe=0)
        if make_data:
            mjd = mujoco.MjData(mjm)
            d = mjw.make_data(mjm, nworld=nworld, device=device())
        for arr in (d.xpos, d.xipos, d.xquat, d.xmat, d.ximat, d.xanchor, d.xaxis, d.site_xpos, d.site_xmat):
            arr_view = arr[:, 1:]
            array_fill(arr_view, float('inf'))
        qpos = mjm.key_qpos[0]
        mocap_pos = mjm.key_mpos[0]
        mocap_quat = mjm.key_mquat[0]
        mjd.qpos[:] = qpos
        mjd.mocap_pos[:] = mocap_pos.reshape((mjm.nmocap, 3))
        mjd.mocap_quat[:] = mocap_quat.reshape((mjm.nmocap, 4))
        ek.copy(d.qpos, array_from_data(np.tile(qpos, (nworld, 1)), dtype=float, device=device(), shape=(nworld, mjm.nq)))
        ek.copy(d.mocap_pos, array_from_data(np.tile(mocap_pos, (nworld, 1)), dtype=ek.vec3, device=device(), shape=(nworld, mjm.nmocap)))
        ek.copy(d.mocap_quat, array_from_data(np.tile(mocap_quat, (nworld, 1)), dtype=ek.quat, device=device(), shape=(nworld, mjm.nmocap)))
        mujoco.mj_kinematics(mjm, mjd)
        mjw.kinematics(m, d)
        for i in range(nworld):
            _assert_eq(d.xanchor.numpy()[i], mjd.xanchor, 'xanchor')
            _assert_eq(d.xaxis.numpy()[i], mjd.xaxis, 'xaxis')
            _assert_eq(d.xpos.numpy()[i], mjd.xpos, 'xpos')
            _assert_eq(d.xquat.numpy()[i], mjd.xquat, 'xquat')
            _assert_eq(d.xmat.numpy()[i], mjd.xmat.reshape((-1, 3, 3)), 'xmat')
            _assert_eq(d.xipos.numpy()[i], mjd.xipos, 'xipos')
            _assert_eq(d.ximat.numpy()[i], mjd.ximat.reshape((-1, 3, 3)), 'ximat')
            _assert_eq(d.geom_xpos.numpy()[i], mjd.geom_xpos, 'geom_xpos')
            _assert_eq(d.geom_xmat.numpy()[i], mjd.geom_xmat.reshape((-1, 3, 3)), 'geom_xmat')
            _assert_eq(d.site_xpos.numpy()[i], mjd.site_xpos, 'site_xpos')
            _assert_eq(d.site_xmat.numpy()[i], mjd.site_xmat.reshape((-1, 3, 3)), 'site_xmat')
            _assert_eq(d.mocap_pos.numpy()[i], mjd.mocap_pos, 'mocap_pos')
            _assert_eq(d.mocap_quat.numpy()[i], mjd.mocap_quat, 'mocap_quat')

    def test_com_pos(self):
        """Tests com_pos."""
        (_, mjd, m, d) = test_data.fixture('pendula.xml')
        for arr in (d.subtree_com, d.cinert, d.cdof):
            array_fill(arr, float('inf'))
        mjw.com_pos(m, d)
        _assert_eq(d.subtree_com.numpy()[0], mjd.subtree_com, 'subtree_com')
        _assert_eq(d.cinert.numpy()[0], mjd.cinert, 'cinert')
        _assert_eq(d.cdof.numpy()[0], mjd.cdof, 'cdof')

    def test_camlight(self):
        """Tests camlight."""
        (_, mjd, m, d) = test_data.fixture('pendula.xml')
        array_fill(d.cam_xpos, float('inf'))
        array_fill(d.cam_xmat, float('inf'))
        array_fill(d.light_xpos, float('inf'))
        array_fill(d.light_xdir, float('inf'))
        mjw.camlight(m, d)
        _assert_eq(d.cam_xpos.numpy()[0], mjd.cam_xpos, 'cam_xpos')
        _assert_eq(d.cam_xmat.numpy()[0], mjd.cam_xmat.reshape((-1, 3, 3)), 'cam_xmat')
        _assert_eq(d.light_xpos.numpy()[0], mjd.light_xpos, 'light_xpos')
        _assert_eq(d.light_xdir.numpy()[0], mjd.light_xdir, 'light_xdir')

    @parameterized.parameters(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
    def test_crb(self, jacobian):
        """Tests crb."""
        (mjm, mjd, m, d) = test_data.fixture('pendula.xml', overrides={'opt.jacobian': jacobian})
        array_fill(d.crb, float('inf'))
        mjw.crb(m, d)
        _assert_eq(d.crb.numpy()[0], mjd.crb, 'crb')
        _assert_eq(d.M.numpy()[0], mjd.M, 'M')

    @parameterized.parameters(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
    def test_factor_m(self, jacobian):
        """Tests factor_m."""
        (mjm, mjd, m, d) = test_data.fixture('pendula.xml', overrides={'opt.jacobian': jacobian})
        array_fill(d.qLDiagInv, float('inf'))
        array_fill(d.qLD, float('inf'))
        mjw.factor_m(m, d)
        if m.qLD_has_dense:
            ref = np.zeros((1, mjm.nv))
            mujoco.mj_solveM(mjm, mjd, ref, np.tile(mjd.qfrc_smooth, (1, 1)))
            res = ek.zeros((1, mjm.nv), dtype=float, device=device())
            mjw.solve_m(m, d, res, d.qfrc_smooth)
            _assert_eq(res.numpy()[0], ref[0], 'M \\ qfrc_smooth (block-dense)')
        else:
            _assert_eq(d.qLD.numpy()[0], mjd.qLD, 'qLD (sparse)')
            _assert_eq(d.qLDiagInv.numpy()[0], mjd.qLDiagInv, 'qLDiagInv')

    @parameterized.parameters(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
    def test_solve_m(self, jacobian):
        """Tests solve_m."""
        (mjm, mjd, m, d) = test_data.fixture('pendula.xml', overrides={'opt.jacobian': jacobian})
        qfrc_smooth = np.tile(mjd.qfrc_smooth, (1, 1))
        qacc_smooth = np.zeros(shape=(1, mjm.nv), dtype=float)
        mujoco.mj_solveM(mjm, mjd, qacc_smooth, qfrc_smooth)
        array_fill(d.qacc_smooth, float('inf'))
        mjw.solve_m(m, d, d.qacc_smooth, d.qfrc_smooth)
        _assert_eq(d.qacc_smooth.numpy()[0], qacc_smooth[0], 'qacc_smooth')

    @parameterized.parameters(0, DisableBit.GRAVITY)
    def test_rne(self, gravity):
        """Tests rne."""
        (_, mjd, m, d) = test_data.fixture('pendula.xml', overrides={'opt.disableflags': DisableBit.CONTACT | gravity})
        array_fill(d.qfrc_bias, float('inf'))
        mjw.rne(m, d)
        _assert_eq(d.qfrc_bias.numpy()[0], mjd.qfrc_bias, 'qfrc_bias')

    @parameterized.parameters(0, DisableBit.GRAVITY)
    def test_rne_postconstraint(self, gravity):
        """Tests rne_postconstraint."""
        (mjm, mjd, m, d) = test_data.fixture('pendula.xml', overrides={'opt.disableflags': DisableBit.CONTACT | gravity})
        mjd.xfrc_applied = np.random.uniform(low=-0.01, high=0.01, size=mjd.xfrc_applied.shape)
        d.xfrc_applied = ek.array(np.expand_dims(mjd.xfrc_applied, axis=0), dtype=ek.spatial_vector, device=device())
        mujoco.mj_rnePostConstraint(mjm, mjd)
        for arr in (d.cacc, d.cfrc_int, d.cfrc_ext):
            array_fill(arr, float('inf'))
        mjw.rne_postconstraint(m, d)
        _assert_eq(d.cacc.numpy()[0], mjd.cacc, 'cacc')
        _assert_eq(d.cfrc_int.numpy()[0], mjd.cfrc_int, 'cfrc_int')
        _assert_eq(d.cfrc_ext.numpy()[0], mjd.cfrc_ext, 'cfrc_ext')
        _EQUALITY = '\n      <mujoco>\n        <option gravity="1 1 -1">\n          <flag contact="disable"/>\n        </option>\n        <worldbody>\n          <site name="siteworld"/>\n          <body name="body0">\n            <geom type="sphere" size=".1"/>\n            <freejoint/>\n          </body>\n          <body name="body1">\n            <geom type="sphere" size=".1"/>\n            <site name="site1"/>\n            <freejoint/>\n          </body>\n          <body name="body2">\n            <geom type="sphere" size=".1"/>\n            <freejoint/>\n          </body>\n          <body name="body3">\n            <geom type="sphere" size=".1"/>\n            <site name="site3" quat="0 1 0 0"/>\n            <freejoint/>\n          </body>\n        </worldbody>\n        <equality>\n          <connect body1="body0" anchor="1 1 1"/>\n          <connect site1="siteworld" site2="site1"/>\n          <weld body1="body2" relpose="1 1 1 0 1 0 0"/>\n          <weld site1="siteworld" site2="site3"/>\n        </equality>\n        <keyframe>\n          <key qpos="0 0 0 1 0 0 0 1 1 1 1 0 0 0 0 0 0 1 0 0 0 1 1 1 1 0 0 0"/>\n        </keyframe>\n      </mujoco>\n      '
        (mjm, mjd, m, d) = test_data.fixture(xml=_EQUALITY, qvel_noise=0.01, ctrl_noise=0.1, keyframe=0)
        mujoco.mj_rnePostConstraint(mjm, mjd)
        ek.memset_zero(d.cfrc_ext)
        mjw.rne_postconstraint(m, d)
        _assert_eq(d.cfrc_ext.numpy()[0], mjd.cfrc_ext, 'cfrc_ext (equality)')
        (mjm, mjd, m, d) = test_data.fixture('constraints.xml', keyframe=1, overrides={'opt.disableflags': DisableBit.EQUALITY})
        mujoco.mj_rnePostConstraint(mjm, mjd)
        ek.memset_zero(d.cfrc_ext)
        mjw.rne_postconstraint(m, d)
        _assert_eq(d.cfrc_ext.numpy()[0], mjd.cfrc_ext, 'cfrc_ext (contact)')

    def test_com_vel(self):
        """Tests com_vel."""
        (_, mjd, m, d) = test_data.fixture('pendula.xml')
        for arr in (d.cvel, d.cdof_dot):
            array_fill(arr, float('inf'))
        mjw.com_vel(m, d)
        _assert_eq(d.cvel.numpy()[0], mjd.cvel, 'cvel')
        _assert_eq(d.cdof_dot.numpy()[0], mjd.cdof_dot, 'cdof_dot')

    @parameterized.parameters('pendula.xml', 'actuation/site.xml', 'actuation/slidercrank.xml')
    def test_transmission(self, xml):
        """Tests transmission."""
        (mjm, mjd, m, d) = test_data.fixture(xml)
        for arr in (d.actuator_length, d.actuator_moment):
            array_fill(arr, float('inf'))
        mj_actuator_moment = np.zeros((mjm.nu, mjm.nv))
        mujoco.mju_sparse2dense(mj_actuator_moment, mjd.actuator_moment, mjd.moment_rownnz, mjd.moment_rowadr, mjd.moment_colind)
        mjw.transmission(m, d)
        actuator_moment = np.zeros((mjm.nu, mjm.nv))
        mujoco.mju_sparse2dense(actuator_moment, d.actuator_moment.numpy()[0], d.moment_rownnz.numpy()[0], d.moment_rowadr.numpy()[0], d.moment_colind.numpy()[0])
        _assert_eq(d.actuator_length.numpy()[0], mjd.actuator_length, 'actuator_length')
        _assert_eq(actuator_moment, mj_actuator_moment, 'actuator_moment')

    @parameterized.product(keyframe=list(range(4)), cone=list(ConeType), jacobian=[mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE])
    def test_actuator_adhesion(self, keyframe, cone, jacobian):
        """Tests adhesion actuator."""
        (mjm, mjd, m, d) = test_data.fixture('actuation/adhesion.xml', keyframe=keyframe, overrides={'opt.cone': cone, 'opt.jacobian': jacobian})
        for arr in (d.actuator_length, d.actuator_moment):
            array_fill(arr, float('inf'))
        mjw._src.collision_driver.collision(m, d)
        mjw._src.constraint.make_constraint(m, d)
        mjw._src.smooth.transmission(m, d)
        actuator_moment = np.zeros((mjm.nu, mjm.nv))
        mujoco.mju_sparse2dense(actuator_moment, mjd.actuator_moment, mjd.moment_rownnz, mjd.moment_rowadr, mjd.moment_colind)
        _assert_eq(d.actuator_length.numpy()[0], mjd.actuator_length, 'actuator_length')
        wp_actuator_moment = np.zeros((mjm.nu, mjm.nv))
        mujoco.mju_sparse2dense(wp_actuator_moment, d.actuator_moment.numpy()[0], d.moment_rownnz.numpy()[0], d.moment_rowadr.numpy()[0], d.moment_colind.numpy()[0])
        _assert_eq(wp_actuator_moment, actuator_moment, 'actuator_moment')

    def test_subtree_vel(self):
        """Tests subtree_vel."""
        (mjm, mjd, m, d) = test_data.fixture('pendula.xml')
        for arr in (d.subtree_linvel, d.subtree_angmom):
            array_fill(arr, float('inf'))
        mujoco.mj_subtreeVel(mjm, mjd)
        mjw.subtree_vel(m, d)
        _assert_eq(d.subtree_linvel.numpy()[0], mjd.subtree_linvel, 'subtree_linvel')
        _assert_eq(d.subtree_angmom.numpy()[0], mjd.subtree_angmom, 'subtree_angmom')

    @parameterized.product(xml=['tendon/fixed.xml', 'tendon/site.xml', 'tendon/pulley_site.xml', 'tendon/fixed_site.xml', 'tendon/pulley_fixed_site.xml', 'tendon/site_fixed.xml', 'tendon/pulley_site_fixed.xml', 'tendon/wrap.xml', 'tendon/pulley_wrap.xml'], jacobian=(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE))
    def test_tendon(self, xml, jacobian):
        """Tests tendon."""
        (mjm, mjd, m, d) = test_data.fixture(xml, keyframe=0, overrides={'opt.jacobian': jacobian})
        for arr in (d.ten_length, d.ten_J, d.actuator_length, d.actuator_moment):
            array_fill(arr, float('inf'))
        mjw.tendon(m, d)
        mjw.transmission(m, d)
        _assert_eq(d.ten_length.numpy()[0], mjd.ten_length, 'ten_length')
        ten_J = np.zeros((mjm.ntendon, mjm.nv))
        mujoco.mju_sparse2dense(ten_J, mjd.ten_J.reshape(-1), mjm.ten_J_rownnz, mjm.ten_J_rowadr, mjm.ten_J_colind.reshape(-1))
        _assert_eq(d.wrap_xpos.numpy()[0], mjd.wrap_xpos, 'wrap_xpos')
        _assert_eq(d.wrap_obj.numpy()[0], mjd.wrap_obj, 'wrap_obj')
        _assert_eq(d.ten_wrapnum.numpy()[0], mjd.ten_wrapnum, 'ten_wrapnum')
        _assert_eq(d.ten_wrapadr.numpy()[0], mjd.ten_wrapadr, 'ten_wrapadr')
        _assert_eq(d.actuator_length.numpy()[0], mjd.actuator_length, 'actuator_length')
        if mjm.nu:
            mj_actuator_moment = np.zeros((mjm.nu, mjm.nv))
            mujoco.mju_sparse2dense(mj_actuator_moment, mjd.actuator_moment, mjd.moment_rownnz, mjd.moment_rowadr, mjd.moment_colind)
            wp_actuator_moment = np.zeros((mjm.nu, mjm.nv))
            mujoco.mju_sparse2dense(wp_actuator_moment, d.actuator_moment.numpy()[0], d.moment_rownnz.numpy()[0], d.moment_rowadr.numpy()[0], d.moment_colind.numpy()[0])
            _assert_eq(wp_actuator_moment, mj_actuator_moment, 'actuator_moment')

    @parameterized.parameters(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
    def test_factor_solve_i(self, jacobian):
        (mjm, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <body>\n          <geom type="sphere" size=".1"/>\n          <freejoint/>\n        </body>\n      </worldbody>\n    </mujoco>\n    ', overrides={'opt.jacobian': jacobian})
        qM = np.zeros((mjm.nv, mjm.nv))
        mujoco.mju_sym2dense(qM, mjd.M, mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
        array_fill(d.qLD, float('inf'))
        array_fill(d.qLDiagInv, float('inf'))
        res = ek.zeros((1, mjm.nv), dtype=float, device=device())
        vec = ek.ones((1, mjm.nv), dtype=float, device=device())
        mjw._src.smooth.factor_solve_i(m, d, d.M, d.qLD, d.qLDiagInv, res, vec)
        _assert_eq(res.numpy()[0], np.linalg.solve(qM, vec.numpy()[0]), 'M \\ 1')
        if m.qLD_has_sparse and not m.qLD_has_dense and not m.qLD_has_simple:
            _assert_eq(d.qLD.numpy()[0].reshape(-1), mjd.qLD, 'qLD')
            _assert_eq(d.qLDiagInv.numpy()[0], mjd.qLDiagInv, 'qLDiagInv')
        elif m.qLD_has_simple and not m.qLD_has_dense and not m.qLD_has_sparse:
            _assert_eq(d.qLDiagInv.numpy()[0], mjd.qLDiagInv, 'qLDiagInv')

    def test_factor_solve_mixed_blocks(self):
        """Per-block factor/solve: one oversized block (sparse LDL) plus small blocks (packed dense)."""

        def _hinge_chain(k):
            return ''.join(
                '<body pos="0 0 .05"><joint type="hinge" axis="0 1 0"/><geom type="capsule" size=".02 .025"/>'
                for _ in range(k)
            ) + '</body>' * k

        n = 70
        chain = ''.join(
            '<body pos="0 0 .05"><joint type="hinge" axis="1 0 0"/><geom type="capsule" size=".02 .025"/>'
            for _ in range(n)
        ) + '</body>' * n
        small = ''.join(f'<body pos="{i} 0 1">{_hinge_chain(6)}</body>' for i in range(3))
        xml = f"<mujoco><worldbody><body pos='0 0 2'>{chain}</body>{small}</worldbody></mujoco>"

        mjm, mjd, m, d = test_data.fixture(xml=xml)
        self.assertTrue(m.qLD_has_dense)
        self.assertTrue(m.qLD_has_sparse)

        ref = np.zeros((1, mjm.nv))
        mujoco.mj_solveM(mjm, mjd, ref, np.tile(mjd.qfrc_smooth, (1, 1)))

        mjw.crb(m, d)
        mjw.factor_m(m, d)
        res = ek.zeros((1, mjm.nv), dtype=float, device=device())
        mjw.solve_m(m, d, res, d.qfrc_smooth)
        _assert_eq(res.numpy()[0], ref[0], 'M \\ qfrc_smooth (mixed blocks)')

    def test_factor_solve_lu(self):
        """Tests factor_solve_lu with a sparse matrix representing a tree."""
        xml = '\n    <mujoco>\n      <option>\n        <flag constraint="disable"/>\n      </option>\n      <worldbody>\n        <body>\n          <joint type="slide" axis="0 0 1"/>\n          <geom size=".03"/>\n          <body>\n            <joint axis="0 1 0"/>\n            <geom type="capsule" size=".01" fromto="0 0 0 .1 0 0"/>\n          </body>\n        </body>\n        <body pos="0 0.1 0">\n          <joint name="slide" type="slide" axis="0 0 1"/>\n          <geom size=".03"/>\n          <body>\n            <joint name="hinge" axis="0 1 0"/>\n            <geom type="capsule" size=".01" fromto="0 0 0 .1 0 0"/>\n          </body>\n        </body>\n      </worldbody>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        nv = m.nv
        nD = m.nD
        np.random.seed(42)
        A = np.random.rand(nv, nv)
        A += np.diag(np.sum(np.abs(A), axis=1) + 1.0)
        D_rowadr = m.D_rowadr.numpy()
        D_rownnz = m.D_rownnz.numpy()
        D_colind = m.D_colind.numpy()
        A_sparse = np.zeros((nv, nv))
        qLU_np = np.zeros((1, 1, nD), dtype=np.float32)
        for i in range(nv):
            row_start = D_rowadr[i]
            row_nnz = D_rownnz[i]
            for k in range(row_nnz):
                j = D_colind[row_start + k]
                A_sparse[i, j] = A[i, j]
                qLU_np[0, 0, row_start + k] = A[i, j]
        ek.copy(d.qLU, ek.array(qLU_np, dtype=float, device=device()))
        vec = ek.ones((1, nv), dtype=float, device=device())
        res = ek.zeros((1, nv), dtype=float, device=device())
        mjw._src.smooth.factor_solve_lu(m, d, d.qLU, res, vec)
        expected_res = np.linalg.solve(A_sparse, vec.numpy()[0])
        _assert_eq(res.numpy()[0], expected_res, 'qLU \\ 1 (sparse)')

    @parameterized.parameters(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
    def test_tendon_armature(self, jacobian):
        (mjm, mjd, m, d) = test_data.fixture('tendon/armature.xml', keyframe=0, overrides={'opt.jacobian': jacobian})
        array_fill(d.M, float('inf'))
        mjw._src.smooth.crb(m, d)
        mjw._src.smooth.tendon_armature(m, d)
        _assert_eq(d.M.numpy()[0], mjd.M, 'M')
        array_fill(d.qfrc_bias, float('inf'))
        mjw._src.smooth.rne(m, d)
        mjw._src.smooth.tendon_bias(m, d, d.qfrc_bias)
        _assert_eq(d.qfrc_bias.numpy()[0], mjd.qfrc_bias, 'qfrc_bias')

    def test_flex(self):
        (mjm, mjd, m, d) = test_data.fixture('flex/floppy.xml')
        self.assertTrue(m.is_sparse)
        array_fill(d.flexvert_xpos, float('inf'))
        array_fill(d.flexedge_length, float('inf'))
        array_fill(d.flexedge_velocity, float('inf'))
        array_fill(d.flexedge_J, float('inf'))
        mjw.kinematics(m, d)
        mjw.com_pos(m, d)
        mjw.flex(m, d)
        mujoco.mj_kinematics(mjm, mjd)
        mujoco.mj_comPos(mjm, mjd)
        mujoco.mj_flex(mjm, mjd)
        rownnz = mjm.flexedge_J_rownnz
        rowadr = mjm.flexedge_J_rowadr
        colind = mjm.flexedge_J_colind.reshape(-1)
        mj_flexedge_J = np.zeros((mjm.nflexedge, mjm.nv), dtype=float)
        mujoco.mju_sparse2dense(mj_flexedge_J, mjd.flexedge_J.ravel(), rownnz, rowadr, colind)
        _assert_eq(d.flexvert_xpos.numpy()[0], mjd.flexvert_xpos, 'flexvert_xpos')
        _assert_eq(d.flexedge_length.numpy()[0], mjd.flexedge_length, 'flexedge_length')
        _assert_eq(d.flexedge_velocity.numpy()[0], mjd.flexedge_velocity, 'flexedge_velocity')
        flexedge_J = np.zeros((mjm.nflexedge, mjm.nv))
        mujoco.mju_sparse2dense(flexedge_J, d.flexedge_J.numpy()[0].reshape(-1), m.flexedge_J_rownnz.numpy(), m.flexedge_J_rowadr.numpy(), m.flexedge_J_colind.numpy())
        _assert_eq(flexedge_J, mj_flexedge_J, 'flexedge_J')

    def test_flex_1d_pinned(self):
        """Tests that 1D flex with pinned vertex computes correct Jacobian and velocity.

    This is a regression test for issue #1229 where the _flex_edges kernel
    assumed every vertex body has 3 DOFs, causing garbage reads for pinned
    vertices (body_dofnum=0, body_dofadr=-1) and out-of-plane spinning.
    """
        xml = '\n    <mujoco>\n      <option gravity="0 0 -10"/>\n      <worldbody>\n        <body name="rope" pos="0.5 0.5 1.0">\n          <geom type="sphere" size="0.02" mass="0.01"/>\n          <flexcomp name="line" type="grid" count="5 1 1" spacing="0.1 0.1 0.1"\n                    radius="0.01" dim="1" mass="1">\n            <contact contype="0" conaffinity="0"/>\n            <edge equality="true" damping="0.01"/>\n            <pin id="0"/>\n          </flexcomp>\n        </body>\n      </worldbody>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        self.assertEqual(m.nflex, 1)
        self.assertEqual(m.nflexvert, 5)
        array_fill(d.flexvert_xpos, float('inf'))
        array_fill(d.flexedge_length, float('inf'))
        array_fill(d.flexedge_velocity, float('inf'))
        array_fill(d.flexedge_J, float('inf'))
        mjw.kinematics(m, d)
        mjw.com_pos(m, d)
        mjw.flex(m, d)
        mujoco.mj_kinematics(mjm, mjd)
        mujoco.mj_comPos(mjm, mjd)
        mujoco.mj_flex(mjm, mjd)
        _assert_eq(d.flexvert_xpos.numpy()[0], mjd.flexvert_xpos, 'flexvert_xpos')
        _assert_eq(d.flexedge_length.numpy()[0], mjd.flexedge_length, 'flexedge_length')
        _assert_eq(d.flexedge_velocity.numpy()[0], mjd.flexedge_velocity, 'flexedge_velocity')
        rownnz = mjm.flexedge_J_rownnz
        rowadr = mjm.flexedge_J_rowadr
        colind = mjm.flexedge_J_colind.reshape(-1)
        mj_flexedge_J = np.zeros((mjm.nflexedge, mjm.nv), dtype=float)
        mujoco.mju_sparse2dense(mj_flexedge_J, mjd.flexedge_J.ravel(), rownnz, rowadr, colind)
        flexedge_J = np.zeros((mjm.nflexedge, mjm.nv))
        mujoco.mju_sparse2dense(flexedge_J, d.flexedge_J.numpy()[0].reshape(-1), m.flexedge_J_rownnz.numpy(), m.flexedge_J_rowadr.numpy(), m.flexedge_J_colind.numpy())
        _assert_eq(flexedge_J, mj_flexedge_J, 'flexedge_J')
if __name__ == '__main__':
    absltest.main()
