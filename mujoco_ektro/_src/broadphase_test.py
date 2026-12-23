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
"""Tests for broadphase functions."""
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
from mujoco_ektro import BroadphaseFilter
from mujoco_ektro import BroadphaseType
from mujoco_ektro import DisableBit
from mujoco_ektro import test_data
from mujoco_ektro._src import collision_driver

def broadphase_caller(m, d):
    """Run broadphase and return the CollisionContext with results."""
    ctx = collision_driver.create_collision_context(d.naconmax, device=device())
    ek.memset_zero(d.ncollision)
    if m.opt.broadphase == BroadphaseType.NXN:
        collision_driver.nxn_broadphase(m, d, ctx)
    else:
        collision_driver.sap_broadphase(m, d, ctx)
    return ctx

class BroadphaseTest(parameterized.TestCase):
    plane_sphere = BroadphaseFilter.PLANE | BroadphaseFilter.SPHERE
    plane_aabb = BroadphaseFilter.PLANE | BroadphaseFilter.AABB
    plane_obb = BroadphaseFilter.PLANE | BroadphaseFilter.OBB
    plane_sphere_aabb = plane_sphere | BroadphaseFilter.AABB
    plane_sphere_obb = plane_sphere | BroadphaseFilter.OBB
    plane_sphere_aabb_obb = plane_sphere_aabb | BroadphaseFilter.OBB

    @parameterized.product(broadphase=list(BroadphaseType), filter=[plane_sphere, plane_aabb, plane_obb, plane_sphere_aabb, plane_sphere_obb, plane_sphere_aabb_obb])
    def test_broadphase(self, broadphase, filter):
        """Tests collision broadphase algorithms."""
        _XML = '\n      <mujoco>\n        <worldbody>\n          <body>\n            <freejoint/>\n            <geom type="sphere" size="0.1"/>\n          </body>\n          <body>\n            <freejoint/>\n            <geom type="sphere" size="0.1"/>\n          </body>\n          <body>\n            <freejoint/>\n            <geom type="capsule" size="0.1 0.1"/>\n          </body>\n          <body>\n            <freejoint/>\n            <geom type="sphere" size="0.1"/>\n          </body>\n          <body>\n            <freejoint/>\n            <!-- self collision -->\n            <geom type="sphere" size="0.1"/>\n            <geom type="sphere" size="0.1"/>\n            <!-- parent-child self collision -->\n            <body>\n              <geom type="sphere" size="0.1"/>\n              <joint type="hinge"/>\n            </body>\n          </body>\n        </worldbody>\n        <keyframe>\n          <key qpos=\'0 0 0 1 0 0 0\n                    1 0 0 1 0 0 0\n                    2 0 0 1 0 0 0\n                    3 0 0 1 0 0 0\n                    4 0 0 1 0 0 0\n                    0\'/>\n          <key qpos=\'0 0 0 1 0 0 0\n                    .05 0 0 1 0 0 0\n                    2 0 0 1 0 0 0\n                    3 0 0 1 0 0 0\n                    4 0 0 1 0 0 0\n                    0\'/>\n          <key qpos=\'0 0 0 1 0 0 0\n                    .01 0 0 1 0 0 0\n                    .02 0 0 1 0 0 0\n                    3 0 0 1 0 0 0\n                    4 0 0 1 0 0 0\n                    0\'/>\n          <key qpos=\'0 0 0 1 0 0 0\n                    1 0 0 1 0 0 0\n                    2 0 0 1 0 0 0\n                    2 0 0 1 0 0 0\n                    4 0 0 1 0 0 0\n                    0\'/>\n        </keyframe>\n      </mujoco>\n    '
        (mjm, _, m, d0) = test_data.fixture(xml=_XML, keyframe=0)
        m.opt.broadphase = broadphase
        m.opt.broadphase_filter = filter
        ctx0 = broadphase_caller(m, d0)
        np.testing.assert_allclose(d0.ncollision.numpy()[0], 0)
        (_, mjd1, _, d1) = test_data.fixture(xml=_XML, keyframe=1)
        ctx1 = broadphase_caller(m, d1)
        np.testing.assert_allclose(d1.ncollision.numpy()[0], 1)
        np.testing.assert_allclose(ctx1.collision_pair.numpy()[0][0], 0)
        np.testing.assert_allclose(ctx1.collision_pair.numpy()[0][1], 1)
        (_, mjd2, _, d2) = test_data.fixture(xml=_XML, keyframe=2)
        ctx2 = broadphase_caller(m, d2)
        ncollision = d2.ncollision.numpy()[0]
        np.testing.assert_allclose(ncollision, 3)
        collision_pairs = [[0, 1], [0, 2], [1, 2]]
        for i in range(ncollision):
            self.assertTrue([ctx2.collision_pair.numpy()[i][0], ctx2.collision_pair.numpy()[i][1]] in collision_pairs)
        d3 = mjw.make_data(mjm, nworld=2, nconmax=512, njmax=512, device=device())
        d3.geom_xpos = ek.array(np.vstack([np.expand_dims(mjd1.geom_xpos, axis=0), np.expand_dims(mjd2.geom_xpos, axis=0)]), dtype=ek.vec3, device=device())
        d3.geom_xmat = ek.array(np.vstack([np.expand_dims(mjd1.geom_xmat, axis=0), np.expand_dims(mjd2.geom_xmat, axis=0)]), dtype=ek.mat33, device=device())
        ctx3 = broadphase_caller(m, d3)
        ncollision = d3.ncollision.numpy()[0]
        np.testing.assert_allclose(ncollision, 4)
        collision_pairs = [[[0, 1]], [[0, 1], [0, 2], [1, 2]]]
        worldids = [0, 1, 1, 1]
        for i in range(ncollision):
            worldid = ctx3.collision_worldid.numpy()[i]
            self.assertTrue(worldid == worldids[i])
            self.assertTrue([ctx3.collision_pair.numpy()[i][0], ctx3.collision_pair.numpy()[i][1]] in collision_pairs[worldid])
        (mjm4, _, m4, d4) = test_data.fixture(xml=_XML, keyframe=1)
        mjm4.geom_contype[:3] = 0
        m4 = mjw.put_model(mjm4, device=device())
        ctx4 = broadphase_caller(m4, d4)
        np.testing.assert_allclose(d4.ncollision.numpy()[0], 0)
        (_, _, _, d5) = test_data.fixture(xml=_XML, keyframe=3)
        ctx5 = broadphase_caller(m, d5)
        np.testing.assert_allclose(d5.ncollision.numpy()[0], 1)
        np.testing.assert_allclose(ctx5.collision_pair.numpy()[0][0], 3)
        np.testing.assert_allclose(ctx5.collision_pair.numpy()[0][1], 2)

    @parameterized.parameters((0, 0, 0), (0, 0.011, 1), (0.011, 0, 1), (0.00999, 0, 0), (0, 0.00999, 0), (0.00999, 0.00999, 1))
    def test_broadphase_margin(self, margin1, margin2, ncollision):
        _MJCF = f'\n      <mujoco>\n        <worldbody>\n          <body>\n            <geom type="sphere" size=".1" margin="{margin1}"/>\n            <joint type="slide" axis="1 0 0"/>\n          </body>\n          <body>\n            <geom type="sphere" size=".1" margin="{margin2}"/>\n            <joint type="slide" axis="1 0 0"/>\n          </body>\n        </worldbody>\n        <keyframe>\n          <key qpos="0 .21"/>\n        </keyframe>\n      </mujoco>\n    '
        (_, _, m, d) = test_data.fixture(xml=_MJCF, keyframe=0)
        ctx = broadphase_caller(m, d)
        self.assertEqual(d.ncollision.numpy()[0], ncollision)

    @parameterized.parameters((0, 0), (DisableBit.FILTERPARENT, 1))
    def test_broadphase_filterparent(self, disablebit, expected_collisions):
        _MJCF = '\n      <mujoco>\n        <worldbody>\n          <body>\n            <geom type="sphere" size=".1"/>\n            <joint type="slide"/>\n            <body>\n              <geom type="sphere" size=".1"/>\n              <joint type="slide"/>\n            </body>\n          </body>\n        </worldbody>\n        <keyframe>\n          <key qpos="0 0"/>\n        </keyframe>\n      </mujoco>\n    '
        (_, _, m, d) = test_data.fixture(xml=_MJCF, keyframe=0, overrides={'opt.disableflags': disablebit})
        ctx = broadphase_caller(m, d)
        self.assertEqual(d.ncollision.numpy()[0], expected_collisions)

    def test_broadphase_filter(self):
        plane = BroadphaseFilter.PLANE
        sphere = BroadphaseFilter.SPHERE
        aabb = BroadphaseFilter.AABB
        obb = BroadphaseFilter.OBB
        plane_sphere = plane | sphere
        plane_aabb = plane | aabb
        plane_obb = plane | obb
        _PLANE_CAPSULE_CAPSULE = '\n      <mujoco>\n        <option gravity="0 0 0"/>\n        <worldbody>\n          <light type="directional" pos="0 0 1"/>\n          <geom name="floor" size="10 10 .001" type="plane"/>\n          <body>\n            <geom type="capsule" size=".05 .1" rgba="0 1 0 1"/>\n            <joint type="slide" axis="1 0 0"/>\n            <joint type="slide" axis="0 0 1"/>\n            <joint type="hinge" axis="0 1 0"/>\n          </body>\n          <body>\n            <geom type="capsule" size=".05 .1" rgba="1 0 0 1"/>\n            <joint type="slide" axis="1 0 0"/>\n            <joint type="slide" axis="0 0 1"/>\n            <joint type="hinge" axis="0 1 0"/>\n          </body>\n        </worldbody>\n        <keyframe>\n          <key qpos="-.5 .25 0 .5 .25 0"/>\n          <key qpos="-.5 .075 1.57 .5 .25 0"/>\n          <key qpos="-.075 .25 0 .075 .25 0"/>\n          <key qpos="0 .25 .7853 0 .45 .7853"/>\n        </keyframe>\n      </mujoco>\n    '
        (_, _, m, d) = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=0)
        m.opt.broadphase_filter = plane_sphere
        ctx = broadphase_caller(m, d)
        self.assertEqual(d.ncollision.numpy()[0], 0)
        (_, _, m, d) = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=0)
        m.opt.broadphase_filter = plane_aabb
        ctx = broadphase_caller(m, d)
        self.assertEqual(d.ncollision.numpy()[0], 0)
        (_, _, m, d) = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=0)
        m.opt.broadphase_filter = plane_obb
        ctx = broadphase_caller(m, d)
        self.assertEqual(d.ncollision.numpy()[0], 0)
        (_, _, m, d) = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=1)
        m.opt.broadphase_filter = plane_sphere
        ctx = broadphase_caller(m, d)
        self.assertEqual(d.ncollision.numpy()[0], 1)
        (_, _, m, d) = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=1)
        m.opt.broadphase_filter = plane
        ctx = broadphase_caller(m, d)
        self.assertEqual(d.ncollision.numpy()[0], 2)
        (_, _, m, d) = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=1)
        m.opt.broadphase_filter = plane_sphere
        ctx = broadphase_caller(m, d)
        self.assertEqual(d.ncollision.numpy()[0], 1)
        (_, _, m, d) = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=1)
        m.opt.broadphase_filter = plane_obb
        ctx = broadphase_caller(m, d)
        self.assertEqual(d.ncollision.numpy()[0], 1)
        (_, _, m, d) = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=2)
        m.opt.broadphase_filter = plane_sphere
        ctx = broadphase_caller(m, d)
        self.assertEqual(d.ncollision.numpy()[0], 1)
        (_, _, m, d) = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=2)
        m.opt.broadphase_filter = plane_aabb
        ctx = broadphase_caller(m, d)
        self.assertEqual(d.ncollision.numpy()[0], 0)
        (_, _, m, d) = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=2)
        m.opt.broadphase_filter = plane_obb
        ctx = broadphase_caller(m, d)
        self.assertEqual(d.ncollision.numpy()[0], 0)
        (_, _, m, d) = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=3)
        m.opt.broadphase_filter = plane_sphere
        ctx = broadphase_caller(m, d)
        self.assertEqual(d.ncollision.numpy()[0], 1)
        (_, _, m, d) = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=3)
        m.opt.broadphase_filter = plane_aabb
        ctx = broadphase_caller(m, d)
        self.assertEqual(d.ncollision.numpy()[0], 1)
        (_, _, m, d) = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=3)
        m.opt.broadphase_filter = plane_obb
        ctx = broadphase_caller(m, d)
        self.assertEqual(d.ncollision.numpy()[0], 0)

    @parameterized.product(broadphase=list(BroadphaseType), nworld=(1, 2))
    def test_broadphase_geom_active(self, broadphase, nworld):
        """Rigid broadphase skips per-world inactive geom slots and keeps active pairs."""
        xml = '''<mujoco><worldbody><geom type="box" size="1 1 .1"/>
          <body pos="0 0 .15"><freejoint/><geom size=".1" pos="-.3 0 0"/>
          <geom size=".1"/><geom size=".1" pos=".3 0 0"/></body></worldbody></mujoco>'''
        source = mujoco.MjModel.from_xml_string(xml)
        mask = np.array([[1, 0, 1, 0], [1, 1, 0, 1]], dtype=bool)[:nworld]
        model = mjw.put_model(source, device=device(), geom_active=mask)
        model.opt.broadphase = broadphase
        initial = mujoco.MjData(source)
        mujoco.mj_kinematics(source, initial)
        data = mjw.put_data(model, initial, device=device(), nworld=nworld, nconmax=16, njmax=32)
        mjw.kinematics(model, data)
        mjw.collision(model, data)
        count = int(data.nacon.numpy()[0])
        contacts = {
            (int(w), *sorted(pair))
            for w, pair in zip(data.contact.worldid.numpy()[:count], data.contact.geom.numpy()[:count])
        }
        expected = {(row, 0, geom) for row in range(nworld) for geom in (1, 2, 3) if mask[row, geom]}
        self.assertEqual(contacts, expected)
if __name__ == '__main__':
    absltest.main()
