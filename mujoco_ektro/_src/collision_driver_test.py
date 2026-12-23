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
"""Tests the collision driver."""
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
from mujoco_ektro import BroadphaseType
from mujoco_ektro import DisableBit
from mujoco_ektro import GeomType
from mujoco_ektro import test_data
from mujoco_ektro._src import types
from mujoco_ektro._src.collision_core import Geom
from mujoco_ektro._src.collision_driver import MJ_COLLISION_TABLE
from mujoco_ektro._src.collision_primitive import plane_convex
from mujoco_ektro._src.math import upper_trid_index
from mujoco_ektro._src.types import CollisionType
from mujoco_ektro.test_data.collision_sdf.utils import register_sdf_plugins
_TOLERANCE = 5e-05

@ek.kernel
def plane_convex_test(convex_in: Geom, dist_out: ek.array[ek.vec4]):
    (dist, pos, normal) = plane_convex(ek.vec3(0.0, 0.0, 1.0), ek.vec3(0.0), convex_in)
    dist_out[0] = dist

def _assert_eq(a, b, name):
    tol = _TOLERANCE * 10
    err_msg = f'mismatch: {name}'
    np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)

class CollisionTest(parameterized.TestCase):
    """Tests the collision contact functions."""
    _SDF_SDF = {'_NUT_NUT': '\n<mujoco>\n  <extension>\n    <plugin plugin="mujoco.sdf.nut">\n      <instance name="nut1">\n        <config key="radius" value="0.27"/>\n      </instance>\n      <instance name="nut2">\n        <config key="radius" value="0.27"/>\n      </instance>\n    </plugin>\n  </extension>\n  <compiler autolimits="true"/>\n  <option sdf_iterations="10"/> <!-- Increased for better collision accuracy -->\n  <asset>\n    <mesh name="nut_mesh1">\n      <plugin instance="nut1"/>\n    </mesh>\n    <mesh name="nut_mesh2">\n      <plugin instance="nut2"/>\n    </mesh>\n  </asset>\n  <worldbody>\n    <!-- First nut (floating) -->\n    <body pos="0 0 0.5">\n      <joint type="free"/>\n      <geom type="sdf" name="nut1" mesh="nut_mesh1" rgba="0.83 0.68 0.4 1">\n        <plugin instance="nut1"/>\n      </geom>\n    </body>\n    <!-- Second nut (positioned to intersect) -->\n    <body pos="0 0 0.4">\n      <geom type="sdf" name="nut2" mesh="nut_mesh2" rgba="0.9 0.4 0.2 1">\n        <plugin instance="nut2"/>\n      </geom>\n    </body>\n    <light name="left" pos="-1 0 2" cutoff="80"/>\n    <light name="right" pos="1 0 2" cutoff="80"/>\n  </worldbody>\n</mujoco>\n', 'NUT_BOLT': '<mujoco>\n  <extension>\n    <plugin plugin="mujoco.sdf.nut">\n      <instance name="nut">\n        <config key="radius" value="0.26"/>\n      </instance>\n    </plugin>\n    <plugin plugin="mujoco.sdf.bolt">\n      <instance name="bolt">\n        <config key="radius" value="0.255"/>\n      </instance>\n    </plugin>\n  </extension>\n\n  <compiler autolimits="true"/>\n\n\n  <visual>\n    <map force="0.05"/>\n  </visual>\n\n  <asset>\n    <mesh name="nut">\n      <plugin instance="nut"/>\n    </mesh>\n    <mesh name="bolt">\n      <plugin instance="bolt"/>\n    </mesh>\n  </asset>\n\n  <option sdf_iterations="10" sdf_initpoints="20"/>\n\n  <default>\n    <geom solref="0.01 1" solimp=".95 .99 .0001" friction="0.01"/>\n  </default>\n\n  <statistic meansize=".1"/>\n\n  <worldbody>\n    <body pos="-0.0012496 0.00329058 0.830362" quat="-0.000212626 0.999996 -0.00200453 0.00185878">\n      <joint type="free" damping="30"/>\n      <geom type="sdf" name="nut" mesh="nut" rgba="0.83 0.68 0.4 1">\n        <plugin instance="nut"/>\n      </geom>\n    </body>\n    <body euler="180 0 0">\n      <geom type="sdf" name="bolt" mesh="bolt" rgba="0.7 0.7 0.7 1">\n        <plugin instance="bolt"/>\n      </geom>\n    </body>\n    <light name="left" pos="-1 0 2" cutoff="80"/>\n    <light name="right" pos="1 0 2" cutoff="80"/>\n  </worldbody>\n</mujoco>\n'}
    _FIXTURES = {'box_plane': '\n        <mujoco>\n          <worldbody>\n            <geom size="40 40 40" type="plane"/>\n            <body pos="0 0 0.3" euler="45 0 0">\n              <freejoint/>\n              <geom size="0.5 0.5 0.5" type="box"/>\n            </body>\n          </worldbody>\n        </mujoco>\n      ', 'box_box_vf': '\n        <mujoco>\n          <worldbody>\n            <body pos="0 -0.2 1.2" euler="44 46 0">\n              <freejoint/>\n              <geom size="0.6 0.4 0.7" type="box"/>\n            </body>\n            <body pos="0 0 0" euler="0 0 0">\n              <geom size="0.5 0.5 0.5" type="box"/>\n            </body>\n          </worldbody>\n        </mujoco>\n      ', 'box_box_vf_flat': '\n        <mujoco>\n          <worldbody>\n            <body pos="0 0 0" >\n              <geom size="0.6 0.6 0.5" type="box"/>\n            </body>\n            <body pos="-.28 0.4 1.199" >\n              <freejoint/>\n              <geom size="0.6 0.4 0.7" type="box"/>\n            </body>\n          </worldbody>\n        </mujoco>\n      ', 'box_box_ee': '\n        <mujoco>\n          <worldbody>\n            <body pos="0 0 0" euler="0 45 0">\n              <geom size="0.5 0.5 0.5" type="box"/>\n            </body>\n            <body pos="0 0 1.6" euler="44 0 90">\n              <freejoint/>\n              <geom size="0.6 0.4 0.7" type="box"/>\n            </body>\n          </worldbody>\n        </mujoco>\n      ', 'box_box_ee_deep': '\n        <mujoco>\n          <worldbody>\n            <body pos="0 0 0" euler="0 74 0">\n              <geom size="0.4 0.45 0.4" type="box"/>\n            </body>\n            <body pos="0 0 1.2" euler="24 0 90">\n              <freejoint/>\n              <geom size="0.6 0.4 0.7" type="box"/>\n            </body>\n          </worldbody>\n        </mujoco>\n      ', 'plane_sphere': '\n        <mujoco>\n          <worldbody>\n            <geom size="40 40 40" type="plane"/>\n            <body pos="0 0 0.2" euler="45 0 0">\n              <freejoint/>\n              <geom size="0.5" type="sphere"/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ', 'plane_ellipsoid': '\n        <mujoco>\n          <worldbody>\n            <geom type="plane" size="10 10 .001"/>\n            <body pos="0 0 .299">\n              <geom type="ellipsoid" size=".1 .2 .3"/>\n              <freejoint/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ', 'plane_capsule': '\n        <mujoco>\n          <worldbody>\n            <geom size="40 40 40" type="plane"/>\n            <body pos="0 0 0.0" euler="30 30 0">\n              <freejoint/>\n              <geom size="0.05 0.05" type="capsule"/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ', 'convex_convex': '\n        <mujoco>\n          <asset>\n            <mesh name="poly"\n            vertex="0.3 0 0  0 0.5 0  -0.3 0 0  0 -0.5 0  0 -1 1  0 1 1"\n            face="0 1 5  0 5 4  0 4 3  3 4 2  2 4 5  1 2 5  0 2 1  0 3 2"/>\n          </asset>\n          <worldbody>\n            <body pos="0.0 2.0 0.35" euler="0 0 90">\n              <freejoint/>\n              <geom size="0.2 0.2 0.2" type="mesh" mesh="poly"/>\n            </body>\n            <body pos="0.0 2.0 2.281" euler="180 0 0">\n              <freejoint/>\n              <geom size="0.2 0.2 0.2" type="mesh" mesh="poly"/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ', 'capsule_capsule': '\n        <mujoco model="two_capsules">\n          <worldbody>\n            <body>\n              <joint type="free"/>\n              <geom fromto="0.62235904  0.58846647 0.651046 1.5330081 0.33564585 0.977849"\n               size="0.05" type="capsule"/>\n            </body>\n            <body>\n              <joint type="free"/>\n              <geom fromto="0.5505271 0.60345304 0.476661 1.3900293 0.30709633 0.932082"\n               size="0.05" type="capsule"/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ', 'capsule_capsule_parallel_axes': '\n        <mujoco>\n          <worldbody>\n            <body pos="-0.09 0 0">\n              <joint type="free"/>\n              <geom size="0.1 1" type="capsule"/>\n            </body>\n            <body pos="0.09 0 0">\n              <joint type="free"/>\n              <geom size="0.1 1" type="capsule"/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ', 'sphere_sphere': '\n        <mujoco>\n          <worldbody>\n            <body>\n              <joint type="free"/>\n              <geom pos="0 0 0" size="0.2" type="sphere"/>\n            </body>\n            <body >\n              <joint type="free"/>\n              <geom pos="0 0.3 0" size="0.11" type="sphere"/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ', 'sphere_capsule': '\n        <mujoco>\n          <worldbody>\n            <body>\n              <joint type="free"/>\n              <geom pos="0 0 0" size="0.25" type="sphere"/>\n            </body>\n            <body>\n              <joint type="free"/>\n              <geom fromto="0.3 0 0 0.7 0 0" size="0.1" type="capsule"/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ', 'sphere_cylinder_corner': '\n        <mujoco>\n          <worldbody>\n            <body>\n              <joint type="slide" axis="1 0 0"/>\n              <joint type="slide" axis="0 1 0"/>\n              <joint type="slide" axis="0 0 1"/>\n              <geom size="0.1" type="sphere" pos=".33 0 0"/>\n            </body>\n            <body>\n              <geom size="0.15 0.2" type="cylinder" euler="30 45 0"/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ', 'sphere_cylinder_cap': '\n        <mujoco>\n          <worldbody>\n            <body>\n              <joint type="slide" axis="1 0 0"/>\n              <joint type="slide" axis="0 1 0"/>\n              <joint type="slide" axis="0 0 1"/>\n              <geom size="0.1" type="sphere" pos=".26 -.14 .1"/>\n            </body>\n            <body>\n              <geom size="0.15 0.2" type="cylinder" euler="30 45 0"/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ', 'sphere_cylinder_side': '\n        <mujoco>\n          <worldbody>\n            <body>\n              <joint type="slide" axis="1 0 0"/>\n              <joint type="slide" axis="0 1 0"/>\n              <joint type="slide" axis="0 0 1"/>\n              <geom size="0.1" type="sphere" pos="0 -.26 0"/>\n            </body>\n            <body>\n              <geom size="0.15 0.2" type="cylinder" euler="30 45 0"/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ', 'plane_cylinder_1': '\n        <mujoco>\n          <worldbody>\n            <geom size="40 40 40" type="plane" euler="3 0 0"/>\n            <body pos="0 0 0.1" euler="30 30 0">\n              <freejoint/>\n              <geom size="0.05 0.1" type="cylinder"/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ', 'plane_cylinder_2': '\n        <mujoco>\n          <worldbody>\n            <geom size="40 40 40" type="plane" euler="3 0 0"/>\n            <body pos="0.2 0 0.04" euler="90 0 0">\n              <freejoint/>\n              <geom size="0.05 0.1" type="cylinder"/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ', 'plane_cylinder_3': '\n        <mujoco>\n          <worldbody>\n            <geom size="40 40 40" type="plane" euler="3 0 0"/>\n            <body pos="0.5 0 0.1" euler="3 0 0">\n              <freejoint/>\n              <geom size="0.05 0.1" type="cylinder"/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ', 'mesh_plane_simple': '\n        <mujoco>\n          <asset>\n            <mesh name="cube" vertex="1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"/>\n          </asset>\n          <worldbody>\n            <geom size="40 40 40" type="plane"/>\n            <body pos="0 0 1" euler="45 0 0">\n              <freejoint/>\n              <geom type="mesh" mesh="cube"/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ', 'mesh_plane_complex': '\n        <mujoco>\n          <asset>\n            <mesh name="poly"\n            vertex="\n              0.5 0.0 0.0   0.4 0.3 0.0   0.2 0.45 0.0   0.0 0.5 0.0\n              -0.2 0.45 0.0  -0.4 0.3 0.0  -0.5 0.0 0.0  -0.4 -0.3 0.0\n              -0.2 -0.45 0.0  0.0 -0.5 0.0  0.2 -0.45 0.0  0.4 -0.3 0.0\n              0.0 0.0 1.0\n            "\n            face="\n              0 1 12  1 2 12  2 3 12  3 4 12  4 5 12  5 6 12\n              6 7 12  7 8 12  8 9 12  9 10 12  10 11 12  11 0 12\n              0 1 2  0 2 3  0 3 4  0 4 5  0 5 6  0 6 7  0 7 8  0 8 9  0 9 10  0 10 11  0 11 1\n            "/>\n          </asset>\n          <worldbody>\n            <geom size="40 40 40" type="plane"/>\n            <body pos="0.0 2.0 0.0" euler="90 90 0">\n              <freejoint/>\n              <geom size="0.2 0.2 0.2" type="mesh" mesh="poly"/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ', 'sphere_box_shallow': '\n        <mujoco>\n          <worldbody>\n            <geom type="box" pos="0 0 0" size=".5 .5 .5" />\n            <body pos="-0.6 -0.6 0.7">\n              <geom type="sphere" size="0.5"/>\n              <freejoint/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ', 'sphere_box_deep': '\n        <mujoco>\n          <worldbody>\n            <geom type="box" pos="0 0 0" size=".5 .5 .5" />\n            <body pos="-0.6 -0.6 0.7">\n              <geom type="sphere" size="0.5"/>\n              <freejoint/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ', 'capsule_box_edge': '\n        <mujoco>\n          <worldbody>\n            <geom type="box" pos="0 0 0" size=".5 .4 .9" />\n            <body pos="0.4 0.2 0.8" euler="0 -40 0" >\n              <geom type="capsule" size="0.5 0.8"/>\n              <freejoint/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ', 'capsule_box_corner': '\n        <mujoco>\n          <worldbody>\n            <geom type="box" pos="0 0 0" size=".5 .55 .6" />\n            <body pos="0.55 0.6 0.65" euler="0 0 0" >\n              <geom type="capsule" size="0.4 0.6"/>\n              <freejoint/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ', 'capsule_box_face_tip': '\n        <mujoco>\n          <worldbody>\n            <geom type="box" pos="0 0 0" size=".5 .4 .9" />\n            <body pos="0 0 1.5" >\n              <geom type="capsule" size="0.5 0.8"/>\n              <freejoint/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ', 'capsule_box_face_flat': '\n        <mujoco>\n          <worldbody>\n            <geom type="box" pos="0 0 0" size=".5 .7 .9" />\n            <body pos="0.5 0.2 0.0" euler="0 0 0" >\n              <geom type="capsule" size="0.2 0.4"/>\n              <freejoint/>\n            </body>\n          </worldbody>\n        </mujoco>\n        '}

    @classmethod
    def setUpClass(cls):
        register_sdf_plugins(mjw)

    def test_collision_func_table(self):
        """Tests that the collision table is in order."""
        in_order = True
        prev_idx = -1
        for pair in MJ_COLLISION_TABLE.keys():
            idx = upper_trid_index(len(GeomType), pair[0].value, pair[1].value)
            if pair[1] < pair[0] or idx <= prev_idx:
                in_order = False
            prev_idx = idx
        self.assertTrue(in_order)

    def test_native_ccd_disable_does_not_mutate_global_table(self):
        initial_type = MJ_COLLISION_TABLE[GeomType.BOX, GeomType.BOX]
        self.assertEqual(initial_type, CollisionType.CONVEX)
        mjm = mujoco.MjModel.from_xml_string('\n    <mujoco>\n      <option gravity="0 0 -9.81"/>\n      <worldbody>\n        <body name="body1" pos="0 0 0.51">\n          <freejoint/>\n          <geom name="box1" type="box" size="0.5 0.5 0.5"/>\n        </body>\n        <body name="body2" pos="0 0 1.49">\n          <freejoint/>\n          <geom name="box2" type="box" size="0.5 0.5 0.5"/>\n        </body>\n      </worldbody>\n    </mujoco>\n    ')
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_NATIVECCD
        m = mjw.put_model(mjm, device=device())
        d = mjw.put_data(mjm, mujoco.MjData(mjm), device=device())
        mjw.collision(m, d)
        self.assertEqual(MJ_COLLISION_TABLE[GeomType.BOX, GeomType.BOX], initial_type)

    @parameterized.parameters(_SDF_SDF.keys())
    def test_sdf_collision(self, fixture):
        """Tests collisions with different geometries."""
        (mjm, mjd, m, d) = test_data.fixture(xml=self._SDF_SDF[fixture])
        mujoco.mj_collision(mjm, mjd)
        mjw.collision(m, d)
        for i in range(min(mjd.ncon, d.nacon.numpy()[0])):
            actual_dist = mjd.contact.dist[i]
            actual_pos = mjd.contact.pos[i]
            actual_frame = mjd.contact.frame[i][0:3]
            result = False
            test_dist = d.contact.dist.numpy()[i]
            test_pos = d.contact.pos.numpy()[i, :]
            test_frame = d.contact.frame.numpy()[i].flatten()[0:3]
            check_dist = np.allclose(actual_dist, test_dist, rtol=0.05, atol=0.1)
            check_frame = np.allclose(actual_frame, test_frame, rtol=0.05, atol=0.1)
            check_pos = np.allclose(actual_pos, test_pos, rtol=0.05, atol=0.1)
            result = check_dist
            np.testing.assert_equal(result, True, f'Contact {i} not found in Gjk results')

    @parameterized.parameters(_FIXTURES.keys())
    def test_collision(self, fixture):
        """Tests collisions with different geometries."""
        (mjm, mjd, m, d) = test_data.fixture(xml=self._FIXTURES[fixture])
        mujoco.mj_collision(mjm, mjd)
        mjw.collision(m, d)
        self.assertGreater(d.nacon.numpy()[0], 0)
        self.assertGreater(mjd.ncon, 0)
        for i in range(mjd.ncon):
            actual_dist = mjd.contact.dist[i]
            actual_pos = mjd.contact.pos[i]
            actual_frame = mjd.contact.frame[i]
            result = False
            for j in range(d.nacon.numpy()[0]):
                test_dist = d.contact.dist.numpy()[j]
                test_pos = d.contact.pos.numpy()[j, :]
                test_frame = d.contact.frame.numpy()[j].flatten()
                check_dist = np.allclose(actual_dist, test_dist, rtol=0.05, atol=0.01)
                check_pos = np.allclose(actual_pos, test_pos, rtol=0.05, atol=0.01)
                check_frame = np.allclose(actual_frame, test_frame, rtol=0.05, atol=0.01)
                if check_dist and check_pos and check_frame:
                    result = True
                    break
            np.testing.assert_equal(result, True, f'Contact {i} not found in Gjk results')
        if 'mesh_plane' in fixture:
            self.assertGreaterEqual(d.nacon.numpy()[0], mjd.ncon)
        else:
            self.assertEqual(d.nacon.numpy()[0], mjd.ncon)
    _HFIELD_FIXTURES = {'hfield_box': '\n        <mujoco>\n          <asset>\n            <hfield name="terrain" nrow="2" ncol="2" size="1 1 0.1 0.1"\n            elevation="0 0\n                       0 0"/>\n          </asset>\n          <worldbody>\n            <geom type="hfield" hfield="terrain" pos="0 0 0"/>\n            <body pos=".0 .0 .1">\n              <freejoint/>\n              <geom type="box" size=".1 .1 .11"/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ', 'hfield_mesh': '\n        <mujoco>\n          <asset>\n            <hfield name="terrain" nrow="3" ncol="3" size="1 1 0.1 0.1"/>\n            <mesh name="box"\n              vertex="-1 -1 -1\n                       1 -1 -1\n                       1  1 -1\n                      -1  1 -1\n                      -1 -1  1\n                       1 -1  1\n                       1  1  1\n                      -1  1  1"/>\n          </asset>\n          <worldbody>\n            <geom type="hfield" hfield="terrain" pos="0 0 0"/>\n            <body pos=".0 .0 .15">\n              <freejoint/>\n              <geom type="mesh" mesh="box" size=".1 .1 .1"/>\n            </body>\n          </worldbody>\n        </mujoco>\n        '}

    @parameterized.parameters(_HFIELD_FIXTURES.keys())
    def test_hfield_collision(self, fixture):
        """Tests hfield collision with different geometries."""
        (mjm, mjd, m, d) = test_data.fixture(xml=self._HFIELD_FIXTURES[fixture])
        mujoco.mj_collision(mjm, mjd)
        mjw.collision(m, d)
        self.assertEqual(mjd.ncon > 0, d.nacon.numpy()[0] > 0, 'If MJ collides, MJW should too')

    def test_contact_exclude(self):
        """Tests contact exclude."""
        (_, _, m, _) = test_data.fixture(xml='\n      <mujoco>\n        <worldbody>\n          <body name="body1">\n            <freejoint/>\n            <geom type="sphere" size=".1"/>\n          </body>\n          <body name="body2">\n            <freejoint/>\n            <geom type="sphere" size=".1"/>\n          </body>\n          <body name="body3">\n            <freejoint/>\n            <geom type="sphere" size=".1"/>\n          </body>\n        </worldbody>\n        <contact>\n          <exclude body1="body1" body2="body2"/>\n        </contact>\n      </mujoco>\n    ')
        self.assertEqual(m.nxn_geom_pair.numpy().shape[0], 3)
        np.testing.assert_equal(m.nxn_pairid.numpy()[:][:, 0], np.array([-2, -1, -1]))

    def test_plane_meshtet(self):
        convex = Geom()
        convex.pos = ek.vec3(0.0)
        convex.rot = ek.mat33(np.eye(3))
        convex.graphadr = -1
        convex.vertnum = 4
        convex.vertadr = 0
        verts = np.array([[-1, 0, 0.1], [1, 0, 0.1], [0, 1, 0.1], [0, 0.5, 1.1]])
        convex.vert = ek.array(verts, dtype=ek.vec3, device=device())
        dist = ek.empty(1, dtype=ek.vec4, device=device())
        ek.launch(plane_convex_test, dim=1, device=device(), args=[convex, dist])
        self.assertTrue((dist.numpy() > 0.05).all())

    @parameterized.parameters(list(BroadphaseType))
    def test_contact_pair(self, broadphase):
        """Tests contact pair."""
        (_, _, m, _) = test_data.fixture(xml='\n      <mujoco>\n        <worldbody>\n          <body>\n            <freejoint/>\n            <geom type="sphere" size=".1"/>\n          </body>\n        </worldbody>\n      </mujoco>\n    ', overrides={'opt.broadphase': broadphase})
        self.assertTrue((m.nxn_pairid.numpy()[:][:, 0] == -1).all())
        (_, _, m, d) = test_data.fixture(xml=f'\n      <mujoco>\n        <worldbody>\n          <body>\n            <freejoint/>\n            <geom name="geom1" type="sphere" size=".1"/>\n          </body>\n          <body>\n            <freejoint/>\n            <geom name="geom2" type="sphere" size=".1"/>\n          </body>\n        </worldbody>\n        <contact>\n          <pair geom1="geom1" geom2="geom2" margin="-1" gap="3" condim="6" friction="5 4 3 2 1" solref="-.25 -.5" solreffriction="2 4" solimp=".1 .2 .3 .4 .5"/>\n        </contact>\n      </mujoco>\n    ')
        self.assertTrue((m.nxn_pairid.numpy()[:][:, 0] == 0).all())
        d.nacon.memset_zero()
        ek.memset_zero(d.contact.dim)
        for arr in (d.contact.includemargin, d.contact.friction, d.contact.solref, d.contact.solreffriction, d.contact.solimp):
            array_fill(arr, float('inf'))
        mjw.collision(m, d)
        self.assertEqual(d.nacon.numpy()[0], 1)
        self.assertEqual(d.contact.includemargin.numpy()[0], -1)
        self.assertEqual(d.contact.dim.numpy()[0], 6)
        np.testing.assert_allclose(d.contact.friction.numpy()[0], np.array([5, 4, 3, 2, 1]))
        np.testing.assert_allclose(d.contact.solref.numpy()[0], np.array([-0.25, -0.5]))
        np.testing.assert_allclose(d.contact.solreffriction.numpy()[0], np.array([2.0, 4.0]))
        np.testing.assert_allclose(d.contact.solimp.numpy()[0], np.array([0.1, 0.2, 0.3, 0.4, 0.5]))
        (_, _, m, d) = test_data.fixture(xml=f'\n      <mujoco>\n        <worldbody>\n          <body name="body1">\n            <freejoint/>\n            <geom name="geom1" type="sphere" size=".1" contype="0" conaffinity="0"/>\n          </body>\n          <body name="body2">\n            <freejoint/>\n            <geom name="geom2" type="sphere" size=".1" contype="0" conaffinity="0"/>\n          </body>\n        </worldbody>\n        <contact>\n          <pair geom1="geom1" geom2="geom2" margin="-1" gap="3" condim="6" friction="5 4 3 2 1" solref="-.25 -.5" solreffriction="2 4" solimp=".1 .2 .3 .4 .5"/>\n        </contact>\n      </mujoco>\n    ')
        self.assertTrue((m.nxn_pairid.numpy()[:][:, 0] == 0).all())
        d.nacon.memset_zero()
        ek.memset_zero(d.contact.dim)
        for arr in (d.contact.includemargin, d.contact.friction, d.contact.solref, d.contact.solreffriction, d.contact.solimp):
            array_fill(arr, float('inf'))
        mjw.collision(m, d)
        self.assertEqual(d.nacon.numpy()[0], 1)
        self.assertEqual(d.contact.includemargin.numpy()[0], -1)
        self.assertEqual(d.contact.dim.numpy()[0], 6)
        np.testing.assert_allclose(d.contact.friction.numpy()[0], np.array([5, 4, 3, 2, 1]))
        np.testing.assert_allclose(d.contact.solref.numpy()[0], np.array([-0.25, -0.5]))
        np.testing.assert_allclose(d.contact.solreffriction.numpy()[0], np.array([2.0, 4.0]))
        np.testing.assert_allclose(d.contact.solimp.numpy()[0], np.array([0.1, 0.2, 0.3, 0.4, 0.5]))
        (_, _, m, d) = test_data.fixture(xml=f'\n      <mujoco>\n        <worldbody>\n          <body name="body1">\n            <freejoint/>\n            <geom name="geom1" type="sphere" size=".1"/>\n          </body>\n          <body name="body2">\n            <freejoint/>\n            <geom name="geom2" type="sphere" size=".1"/>\n          </body>\n        </worldbody>\n        <contact>\n          <exclude body1="body1" body2="body2"/>\n          <pair geom1="geom1" geom2="geom2" margin="-1" gap="3" condim="6" friction="5 4 3 2 1" solref="-.25 -.5" solreffriction="2 4" solimp=".1 .2 .3 .4 .5"/>\n        </contact>\n      </mujoco>\n    ')
        self.assertTrue((m.nxn_pairid.numpy()[:][:, 0] == 0).all())
        d.nacon.memset_zero()
        ek.memset_zero(d.contact.dim)
        for arr in (d.contact.includemargin, d.contact.friction, d.contact.solref, d.contact.solreffriction, d.contact.solimp):
            array_fill(arr, float('inf'))
        mjw.collision(m, d)
        self.assertEqual(d.nacon.numpy()[0], 1)
        self.assertEqual(d.contact.includemargin.numpy()[0], -1)
        self.assertEqual(d.contact.dim.numpy()[0], 6)
        np.testing.assert_allclose(d.contact.friction.numpy()[0], np.array([5, 4, 3, 2, 1]))
        np.testing.assert_allclose(d.contact.solref.numpy()[0], np.array([-0.25, -0.5]))
        np.testing.assert_allclose(d.contact.solreffriction.numpy()[0], np.array([2.0, 4.0]))
        np.testing.assert_allclose(d.contact.solimp.numpy()[0], np.array([0.1, 0.2, 0.3, 0.4, 0.5]))
        (_, _, m, d) = test_data.fixture(xml=f'\n      <mujoco>\n        <worldbody>\n          <body name="body1">\n            <freejoint/>\n            <geom name="geom1" type="sphere" size=".1"/>\n          </body>\n          <body name="body2">\n            <freejoint/>\n            <geom name="geom2" type="sphere" size=".1"/>\n          </body>\n          <body name="body3">\n            <freejoint/>\n            <geom name="geom3" type="sphere" size=".1"/>\n          </body>\n        </worldbody>\n        <contact>\n          <exclude body1="body1" body2="body2"/>\n          <pair geom1="geom2" geom2="geom3" margin="-1" gap="3" condim="6" friction="5 4 3 2 1" solref="-.25 -.5" solreffriction="2 4" solimp=".1 .2 .3 .4 .5"/>\n        </contact>\n      </mujoco>\n    ')
        np.testing.assert_equal(m.nxn_pairid.numpy()[:][:, 0], np.array([-2, -1, 0]))
        d.nacon.memset_zero()
        ek.memset_zero(d.contact.dim)
        for arr in (d.contact.includemargin, d.contact.friction, d.contact.solref, d.contact.solreffriction, d.contact.solimp):
            array_fill(arr, float('inf'))
        mjw.collision(m, d)
        self.assertEqual(d.nacon.numpy()[0], 2)
        self.assertEqual(d.contact.includemargin.numpy()[1], -1)
        self.assertEqual(d.contact.dim.numpy()[1], 6)
        np.testing.assert_allclose(d.contact.friction.numpy()[1], np.array([5, 4, 3, 2, 1]))
        np.testing.assert_allclose(d.contact.solref.numpy()[1], np.array([-0.25, -0.5]))
        np.testing.assert_allclose(d.contact.solreffriction.numpy()[1], np.array([2.0, 4.0]))
        np.testing.assert_allclose(d.contact.solimp.numpy()[1], np.array([0.1, 0.2, 0.3, 0.4, 0.5]))

    @parameterized.product(constraint=(0, DisableBit.CONSTRAINT), contact=(0, DisableBit.CONTACT))
    def test_collision_disableflags(self, constraint, contact):
        """Tests collision disableflags."""
        (mjm, mjd, m, d) = test_data.fixture('humanoid/humanoid.xml', keyframe=0, overrides={'opt.disableflags': constraint | contact})
        mujoco.mj_collision(mjm, mjd)
        mjw.collision(m, d)
        self.assertEqual(d.nacon.numpy()[0], mjd.ncon)

    def test_hfield_maxconpair(self):
        _XML = '\n    <mujoco>\n      <asset>\n        <hfield name="hfield" nrow="10" ncol="10" size="1e-1 1e-1 1 1"/>\n      </asset>\n      <worldbody>\n        <body>\n          <joint type="slide" axis="0 0 1"/>\n          <geom type="box" size="1 1 .1"/>\n        </body>\n        <geom type="hfield" hfield="hfield"/>\n      </worldbody>\n      <keyframe>\n        <key qpos=".099"/>\n      </keyframe>\n    </mujoco>\n    '
        (_, _, m, d) = test_data.fixture(xml=_XML, keyframe=0)
        mjw.collision(m, d)
        np.testing.assert_equal(d.nacon.numpy()[0], 4)

    def test_min_friction(self):
        with self.assertWarns(UserWarning):
            (_, _, _, d) = test_data.fixture(xml='\n      <mujoco>\n        <worldbody>\n          <body>\n            <geom type="sphere" size=".1" friction="0 0 0"/>\n            <joint type="slide"/>\n          </body>\n          <body>\n            <geom type="sphere" size=".1" friction="0 0 0"/>\n            <joint type="slide"/>\n          </body>\n        </worldbody>\n        <keyframe>\n          <key qpos="0 .1"/>\n        </keyframe>\n      </mujoco>\n      ', keyframe=0)
        self.assertEqual(d.nacon.numpy()[0], 1)
        np.testing.assert_allclose(d.contact.friction.numpy()[0], types.MJ_MINMU)

    @parameterized.parameters(('1', '1'), ('1', '2'), ('2', '1'))
    def test_contact_parameter_mixing(self, priority1, priority2):
        (_, mjd, m, d) = test_data.fixture(xml=f'\n    <mujoco>\n      <worldbody>\n        <geom type="plane" size="10 10 .001" friction=".01 .02 .03" priority="{priority1}" condim="1" margin=".002"/>\n        <body>\n          <geom type="sphere" size=".1" friction=".123 .456 .789" priority="{priority2}" condim="3" margin=".004"/>\n          <freejoint/>\n        </body>\n      </worldbody>\n      <keyframe>\n        <key qpos="0 0 .075 1 0 0 0"/>\n      </keyframe>\n    </mujoco>\n    ', keyframe=0)
        mjw.collision(m, d)
        nacon = d.nacon.numpy()[0]
        _assert_eq(nacon, 1, 'nacon')
        _assert_eq(d.contact.friction.numpy()[0], mjd.contact.friction[0], 'friction')
        _assert_eq(d.contact.solref.numpy()[0], mjd.contact.solref[0], 'solref')
        _assert_eq(d.contact.solimp.numpy()[0], mjd.contact.solimp[0], 'solimp')
        _assert_eq(d.contact.includemargin.numpy()[0], mjd.contact.includemargin[0], 'includemargin')
        _assert_eq(d.contact.dim.numpy()[0], mjd.contact.dim[0], 'dim')

    def test_box_box_face_penetration_depth(self):
        """Tests box-box face-to-face penetration depth calculation.

    This test validates the bugfix for box-box collision depth calculation.
    Two aligned boxes with face-to-face contact should report correct penetration depth.

    Note: MuJoCo's native collision detection has a bug in box-box face-to-face
    penetration depth calculation (it reports half the correct depth). This test
    verifies that mujoco_ektro reports the analytically correct depth.
    """
        (mjm, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <body pos="0 0 0">\n          <geom type="box" size="0.5 0.5 0.5"/>\n        </body>\n        <body pos="0 0 0.8">\n          <freejoint/>\n          <geom type="box" size="0.5 0.5 0.5"/>\n        </body>\n      </worldbody>\n      <keyframe>\n        <key qpos="0 0 0.8 1 0 0 0"/>\n      </keyframe>\n    </mujoco>\n    ', keyframe=0)
        mujoco.mj_collision(mjm, mjd)
        mjw.collision(m, d)
        expected_penetration = -0.2
        self.assertGreater(d.nacon.numpy()[0], 0, 'Should have contacts')
        self.assertGreater(mjd.ncon, 0, 'MuJoCo should have contacts')
        for i in range(d.nacon.numpy()[0]):
            mjw_dist = d.contact.dist.numpy()[i]
            self.assertAlmostEqual(mjw_dist, expected_penetration, places=2, msg=f'Contact {i}: Expected penetration {expected_penetration:.4f}, got {mjw_dist:.4f}')
    _SDF_VOLUME = {'sdf_plane': '\n        <mujoco>\n          <option sdf_iterations="10" sdf_initpoints="40"/>\n          <asset>\n            <mesh name="cube"\n             vertex="1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"/>\n          </asset>\n          <worldbody>\n            <geom size="40 40 40" type="plane"/>\n            <body pos="0 0 1" euler="45 0 0">\n              <freejoint/>\n              <geom type="sdf" mesh="cube"/>\n            </body>\n          </worldbody>\n        </mujoco>\n    ', 'sdf_sphere': '\n        <mujoco>\n          <option sdf_iterations="10" sdf_initpoints="40"/>\n          <asset>\n            <mesh name="cube"\n             vertex="1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"/>\n          </asset>\n          <worldbody>\n            <body pos="0 0 0">\n              <geom type="sphere" size="0.5"/>\n            </body>\n            <body pos="0 0 1.3" euler="30 0 0">\n              <freejoint/>\n              <geom type="sdf" mesh="cube"/>\n            </body>\n          </worldbody>\n        </mujoco>\n    ', 'sdf_sdf_two_cubes': '\n        <mujoco>\n          <option sdf_iterations="10" sdf_initpoints="40"/>\n          <asset>\n            <mesh name="cube1"\n             vertex="1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"/>\n            <mesh name="cube2"\n             vertex="1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"/>\n          </asset>\n          <worldbody>\n            <body pos="0 0 0">\n              <geom type="sdf" mesh="cube1"/>\n            </body>\n            <body pos="0 0 1.8" euler="45 0 0">\n              <freejoint/>\n              <geom type="sdf" mesh="cube2"/>\n            </body>\n          </worldbody>\n        </mujoco>\n    ', 'sdf_sdf_different_meshes': '\n        <mujoco>\n          <option sdf_iterations="10" sdf_initpoints="40"/>\n          <asset>\n            <mesh name="cube"\n             vertex="1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"/>\n            <mesh name="wedge"\n             vertex="0 0 0  1 0 0  0.5 1 0  0 0 1  1 0 1  0.5 1 1"/>\n          </asset>\n          <worldbody>\n            <body pos="0 0 0">\n              <geom type="sdf" mesh="cube"/>\n            </body>\n            <body pos="0.5 0.5 1.8" euler="30 20 0">\n              <freejoint/>\n              <geom type="sdf" mesh="wedge"/>\n            </body>\n          </worldbody>\n        </mujoco>\n    ', 'sdf_capsule': '\n        <mujoco>\n          <option sdf_iterations="10" sdf_initpoints="40"/>\n          <asset>\n            <mesh name="cube"\n             vertex="1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"/>\n          </asset>\n          <worldbody>\n            <body pos="0 0 0">\n              <geom type="capsule" size="0.3 0.6"/>\n            </body>\n            <body pos="0 0 1.5" euler="30 0 0">\n              <freejoint/>\n              <geom type="sdf" mesh="cube"/>\n            </body>\n          </worldbody>\n        </mujoco>\n    ', 'sdf_cylinder': '\n        <mujoco>\n          <option sdf_iterations="10" sdf_initpoints="40"/>\n          <asset>\n            <mesh name="cube"\n             vertex="1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"/>\n          </asset>\n          <worldbody>\n            <body pos="0 0 0">\n              <geom type="cylinder" size="0.3 0.6"/>\n            </body>\n            <body pos="0 0 1.5" euler="30 0 0">\n              <freejoint/>\n              <geom type="sdf" mesh="cube"/>\n            </body>\n          </worldbody>\n        </mujoco>\n    '}

    @parameterized.parameters(_SDF_VOLUME.keys())
    def test_sdf_volume_collision(self, fixture):
        """Tests volume SDF collisions (mesh-based octree, no plugin)."""
        (mjm, mjd, m, d) = test_data.fixture(xml=self._SDF_VOLUME[fixture])
        mujoco.mj_collision(mjm, mjd)
        mjw.collision(m, d)
        mj_ncon = mjd.ncon
        mjw_ncon = d.nacon.numpy()[0]
        self.assertEqual(mj_ncon > 0, mjw_ncon > 0, f'MJ ncon={mj_ncon}, MJW ncon={mjw_ncon}')
        for i in range(mjw_ncon):
            test_dist = d.contact.dist.numpy()[i]
            self.assertLess(test_dist, 0.1, f'Contact {i} dist={test_dist} not indicating penetration')

    def test_ccd_margin_dist(self):
        """Tests that CCD contact dist matches MuJoCo when margin > 0.

    Two ellipsoids are placed 0.05 m apart (not touching). With margin=0.01
    and gap=0.2 on each geom, the pair margin is 0.02 and pair gap is 0.4.
    CCD inflates geometries by margin, detecting contacts within the
    speculative envelope. The reported dist must equal the true geometric
    separation (≈0.05), not the margin-biased value that the inflated
    GJK/EPA would produce.
    """
        xml = f'\n    <mujoco>\n      <worldbody>\n        <body pos="0 0 0">\n          <freejoint/>\n          <geom type="ellipsoid" size="0.15 0.15 0.25" margin="0.01" gap="0.2"/>\n        </body>\n        <body pos="0 0 0.35">\n          <freejoint/>\n          <geom type="ellipsoid" size="0.1 0.1 0.05" margin="0.01" gap="0.2"/>\n        </body>\n      </worldbody>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        mujoco.mj_forward(mjm, mjd)
        mjw.forward(m, d)
        mj_ncon = mjd.ncon
        mjw_ncon = d.nacon.numpy()[0]
        self.assertGreater(mj_ncon, 0, 'Classic MuJoCo should detect speculative contacts')
        self.assertGreater(mjw_ncon, 0, 'MuJoCo Warp should detect speculative contacts')
        for i in range(mj_ncon):
            self.assertGreater(mjd.contact.dist[i], 0.0)
        for i in range(mj_ncon):
            mj_dist = mjd.contact.dist[i]
            found = False
            for j in range(mjw_ncon):
                mjw_dist = d.contact.dist.numpy()[j]
                if np.allclose(mj_dist, mjw_dist, atol=0.01, rtol=0.05):
                    found = True
                    break
            self.assertTrue(found, f'MJ contact {i} dist={mj_dist:.4f} not matched in MJW')
        self.assertEqual(mjd.nefc, 0, 'Classic MuJoCo should have no active constraints')
        self.assertEqual(d.nefc.numpy()[0], 0, 'MuJoCo Warp should have no active constraints')
if __name__ == '__main__':
    absltest.main()
