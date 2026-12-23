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
"""Tests for constraint functions."""
from mujoco_ektro.conftest import (
    array_assign,
    array_fill,
    graph_capture_supported,
    device,
    device_is_gpu,
    type_is_composite,
    array_from_data,
)
import itertools
import mujoco
import numpy as np
import ektro as ek
from absl.testing import absltest
from absl.testing import parameterized
import mujoco_ektro as mjw
from mujoco_ektro import ConeType
from mujoco_ektro import test_data
_TOLERANCE = 0.0005

def _assert_eq(a, b, name, tol=_TOLERANCE):
    err_msg = f'mismatch: {name}'
    np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)

def _assert_efc_eq(mjm, m, d, mjd, nefc, name, nv, tol=_TOLERANCE):
    """Assert equality of efc fields after sorting both sides."""
    efc_type = d.efc.type.numpy()[0, :nefc]
    efc_id = d.efc.id.numpy()[0, :nefc]
    # Both sides use the fixture's contact IDs. Stable sorting preserves
    # direction order within each group even when D differs by a few ULPs.
    d_sort_indices = np.lexsort((efc_id, efc_type))
    mjd_sort_indices = np.lexsort((mjd.efc_id[:nefc], mjd.efc_type[:nefc]))
    if m.is_sparse:
        efc_J = np.zeros((nefc, nv))
        mujoco.mju_sparse2dense(efc_J, d.efc.J.numpy()[0, 0], d.efc.J_rownnz.numpy()[0, :nefc], d.efc.J_rowadr.numpy()[0, :nefc], d.efc.J_colind.numpy()[0, 0])
    else:
        efc_J = d.efc.J.numpy()[0]
    d_sorted = efc_J[d_sort_indices, :nv].reshape(-1)
    nefc = len(mjd_sort_indices)
    if mujoco.mj_isSparse(mjm):
        mj_efc_J = np.zeros((mjd.nefc, mjm.nv))
        mujoco.mju_sparse2dense(mj_efc_J, mjd.efc_J, mjd.efc_J_rownnz, mjd.efc_J_rowadr, mjd.efc_J_colind)
    else:
        mj_efc_J = mjd.efc_J.reshape((mjd.nefc, mjm.nv))
    if nv > 0:
        mjd_sorted_J = mj_efc_J[mjd_sort_indices].reshape(-1)
    else:
        mjd_sorted_J = mj_efc_J
    mjd_sorted_D = mjd.efc_D[mjd_sort_indices]
    mjd_sorted_vel = mjd.efc_vel[mjd_sort_indices]
    mjd_sorted_aref = mjd.efc_aref[mjd_sort_indices]
    mjd_sorted_pos = mjd.efc_pos[mjd_sort_indices]
    mjd_sorted_margin = mjd.efc_margin[mjd_sort_indices]
    mjd_sorted_type = mjd.efc_type[mjd_sort_indices]
    _assert_eq(d_sorted, mjd_sorted_J, f'{name}_J', tol=tol)
    d_sorted = d.efc.D.numpy()[0, d_sort_indices]
    _assert_eq(d_sorted, mjd_sorted_D, f'{name}_D', tol=tol)
    d_sorted = d.efc.vel.numpy()[0, d_sort_indices]
    _assert_eq(d_sorted, mjd_sorted_vel, f'{name}_vel', tol=tol)
    d_sorted = d.efc.aref.numpy()[0, d_sort_indices]
    _assert_eq(d_sorted, mjd_sorted_aref, f'{name}_aref', tol=tol * 2)
    d_sorted = d.efc.pos.numpy()[0, d_sort_indices]
    _assert_eq(d_sorted, mjd_sorted_pos, f'{name}_pos', tol=tol)
    d_sorted = d.efc.margin.numpy()[0, d_sort_indices]
    _assert_eq(d_sorted, mjd_sorted_margin, f'{name}_margin', tol=tol)
    d_sorted = d.efc.type.numpy()[0, d_sort_indices]
    _assert_eq(d_sorted, mjd_sorted_type, f'{name}_type')

class ConstraintTest(parameterized.TestCase):

    @parameterized.parameters(*itertools.product((ConeType.PYRAMIDAL, ConeType.ELLIPTIC), itertools.combinations_with_replacement((1, 3, 4, 6), 2), (mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE)))
    def test_condim(self, cone, condims, jacobian):
        """Test condim."""
        (condim1, condim2) = condims
        xml = f'\n      <mujoco>\n        <worldbody>\n          <body>\n            <geom type="sphere" size=".1" condim="{condim1}"/>\n            <freejoint/>\n          </body>\n          <body>\n            <geom type="sphere" size=".1" condim="{condim2}"/>\n          </body>\n          <body>\n            <geom type="ellipsoid" size=".1 .1 .1" condim="{condim2}"/>\n          </body>\n        </worldbody>\n        <keyframe>\n          <key qpos=".10 .11 .12 .7071 .7071 0 0" />\n        </keyframe>\n      </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml, keyframe=0, overrides={'opt.cone': cone, 'opt.jacobian': jacobian})
        for arr in (d.efc.J, d.efc.D, d.efc.aref, d.efc.pos, d.efc.margin):
            array_fill(arr, float('nan'))
        mjw.make_constraint(m, d)
        _assert_eq(d.nacon.numpy()[0], mjd.ncon, 'nacon')
        _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, 'efc', m.nv)

    @parameterized.parameters(*itertools.product(('constraints.xml', 'flex/floppy.xml'), (mujoco.mjtCone.mjCONE_PYRAMIDAL, mujoco.mjtCone.mjCONE_ELLIPTIC), (mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE)))
    def test_constraints(self, xml, cone, jacobian):
        """Test constraints."""
        if xml == 'flex/floppy.xml' and jacobian == mujoco.mjtJacobian.mjJAC_DENSE:
            self.skipTest('flex/floppy.xml with dense jacobian not supported')
        for key in range(3):
            (mjm, mjd, m, d) = test_data.fixture(xml, keyframe=key, overrides={'opt.cone': cone, 'opt.jacobian': jacobian})
            for arr in (d.ne, d.nefc, d.nf, d.nl, d.efc.type):
                array_fill(arr, -1)
            for arr in (d.efc.J, d.efc.D, d.efc.vel, d.efc.aref, d.efc.pos, d.efc.margin):
                array_fill(arr, float('inf'))
            mjw.make_constraint(m, d)
            _assert_eq(d.ne.numpy()[0], mjd.ne, 'ne')
            _assert_eq(d.nefc.numpy()[0], mjd.nefc, 'nefc')
            _assert_eq(d.nf.numpy()[0], mjd.nf, 'nf')
            _assert_eq(d.nl.numpy()[0], mjd.nl, 'nl')
            _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, 'efc', m.nv)

    @parameterized.parameters(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE)
    def test_limit_tendon(self, jacobian):
        """Test limit tendon constraints."""
        for keyframe in range(-1, 1):
            (mjm, mjd, m, d) = test_data.fixture('tendon/tendon_limit.xml', keyframe=keyframe, overrides={'opt.jacobian': jacobian})
            for arr in (d.nefc, d.nl, d.efc.type):
                array_fill(arr, -1)
            for arr in (d.efc.J, d.efc.D, d.efc.vel, d.efc.aref, d.efc.pos, d.efc.margin):
                array_fill(arr, float('nan'))
            mjw.make_constraint(m, d)
            _assert_eq(d.nefc.numpy()[0], mjd.nefc, 'nefc')
            _assert_eq(d.nl.numpy()[0], mjd.nl, 'nl')
            _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, 'efc', m.nv)

    @parameterized.parameters(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE)
    def test_equality_tendon(self, jacobian):
        """Test equality tendon constraints."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <option>\n          <flag contact="disable"/>\n        </option>\n        <worldbody>\n          <body>\n            <geom type="sphere" size=".1"/>\n            <joint name="joint0" type="hinge"/>\n          </body>\n          <body>\n            <geom type="sphere" size=".1"/>\n            <joint name="joint1" type="hinge"/>\n          </body>\n          <body>\n            <geom type="sphere" size=".1"/>\n            <joint name="joint2" type="hinge"/>\n          </body>\n        </worldbody>\n        <tendon>\n          <fixed name="tendon0">\n            <joint joint="joint0" coef=".1"/>\n          </fixed>\n          <fixed name="tendon1">\n            <joint joint="joint1" coef=".2"/>\n          </fixed>\n          <fixed name="tendon2">\n            <joint joint="joint2" coef=".3"/>\n          </fixed>\n        </tendon>\n        <equality>\n          <tendon tendon1="tendon0" tendon2="tendon1" polycoef=".1 .2 .3 .4 .5"/>\n          <tendon tendon1="tendon2" polycoef="-.1 0 0 0 0"/>\n        </equality>\n        <keyframe>\n          <key qpos=".1 .2 .3"/>\n        </keyframe>\n      </mujoco>\n    ', keyframe=0, overrides={'opt.jacobian': jacobian})
        for arr in (d.nefc, d.ne, d.efc.type):
            array_fill(arr, -1)
        for arr in (d.efc.J, d.efc.D, d.efc.vel, d.efc.aref, d.efc.pos, d.efc.margin):
            array_fill(arr, float('nan'))
        mjw.make_constraint(m, d)
        _assert_eq(d.nefc.numpy()[0], mjd.nefc, 'nefc')
        _assert_eq(d.ne.numpy()[0], mjd.ne, 'ne')
        _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, 'efc', m.nv)

    def test_efc_address_inactive_contacts(self):
        """Test that efc_address is -1 for inactive contacts in the gap zone."""
        xml = f'\n      <mujoco>\n        <worldbody>\n          <geom type="plane" size="10 10 .001" margin="0.1" gap="0.4"/>\n          <body pos="0 0 0.35">\n            <geom type="sphere" size=".1" margin="0.1" gap="0.4"/>\n            <freejoint/>\n          </body>\n        </worldbody>\n        <keyframe>\n          <key qpos="0 0 0.35 1 0 0 0" />\n        </keyframe>\n      </mujoco>\n    '
        for cone in (ConeType.PYRAMIDAL, ConeType.ELLIPTIC):
            (mjm, mjd, m, d) = test_data.fixture(xml=xml, keyframe=0, overrides={'opt.cone': cone})
            self.assertGreater(mjd.ncon, 0, 'Expected at least one contact')
            self.assertEqual(mjd.nefc, 0, 'Expected no active constraints')
            array_fill(d.contact.efc_address, 999)
            mjw.collision(m, d)
            mjw.make_constraint(m, d)
            nacon = d.nacon.numpy()[0]
            self.assertGreater(nacon, 0, 'Expected at least one contact')
            efc_address = d.contact.efc_address.numpy()[:nacon]
            _assert_eq(efc_address, -1, f'efc_address (cone={cone})')

    @parameterized.parameters(*itertools.product(('jdotv/connect_2d.xml', 'jdotv/connect_3d.xml', 'jdotv/weld_3d.xml'), (mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE)))
    def test_jdotv(self, xml, jacobian):
        """Test Jdotv correction."""
        (mjm, mjd, m, d) = test_data.fixture(xml, keyframe=0, overrides={'opt.jacobian': jacobian})
        mujoco.mj_forward(mjm, mjd)
        ek.copy(d.qvel, ek.array(mjd.qvel, dtype=float, device=device()))
        for arr in (d.ne, d.nefc, d.nf, d.nl, d.efc.type):
            array_fill(arr, -1)
        for arr in (d.efc.J, d.efc.D, d.efc.vel, d.efc.aref, d.efc.pos, d.efc.margin):
            array_fill(arr, float('inf'))
        mjw.make_constraint(m, d)
        _assert_eq(d.ne.numpy()[0], mjd.ne, 'ne')
        _assert_eq(d.nefc.numpy()[0], mjd.nefc, 'nefc')
        _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, 'efc', m.nv)

    @parameterized.product(xml=('\n      <mujoco>\n        <option solver="CG" tolerance="1e-6" timestep=".001"/>\n        <worldbody>\n          <!-- Sphere positioned to press into the cloth -->\n          <body pos="0 0 0.05">\n            <freejoint/>\n            <geom type="sphere" size=".1" mass="1"/>\n          </body>\n          <!-- Cloth (dim=2 flex) -->\n          <flexcomp name="cloth" type="grid" count="3 3 1" spacing=".3 .3 .1" pos="-.3 -.3 0"\n                    radius=".02" dim="2" mass=".5">\n            <contact condim="3" selfcollide="none"/>\n          </flexcomp>\n        </worldbody>\n      </mujoco>\n      ', '\n      <mujoco>\n        <option solver="CG" tolerance="1e-6" timestep=".001"/>\n        <worldbody>\n          <!-- Box positioned to press into the soft body -->\n          <body pos="0 0 0.1">\n            <freejoint/>\n            <geom type="box" size=".05 .05 .05" mass="1"/>\n          </body>\n          <!-- Soft body (dim=3 flex) -->\n          <flexcomp name="softbody" type="grid" count="2 2 2" spacing=".15 .15 .15" pos="-.075 -.075 0"\n                    radius=".01" dim="3" mass=".5">\n            <contact condim="3" selfcollide="none"/>\n          </flexcomp>\n        </worldbody>\n      </mujoco>\n      '), cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC), jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE))
    def test_flex_barycentric_jacobian(self, xml, cone, jacobian):
        """Test barycentric contact Jacobian calculation for flex."""
        (mjm, mjd, m, d) = test_data.fixture(xml=xml, overrides={'opt.cone': cone, 'opt.jacobian': jacobian})
        mjw.kinematics(m, d)
        mjw.make_constraint(m, d)
        self.assertGreater(mjd.nefc, 0, 'Expected active contacts')
        self.assertEqual(d.nefc.numpy()[0], mjd.nefc, 'nefc mismatch')
        _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, f'efc_flex_dim{m.flex_dim.numpy()[0]}', m.nv)
if __name__ == '__main__':
    absltest.main()
