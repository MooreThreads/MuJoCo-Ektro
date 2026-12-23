# Copyright 2026 The Newton Developers
# Copyright 2026 The MuJoCo Ektro Contributors
# Copyright 2026 Moore Threads
#
# Modified by Moore Threads for MuJoCo Ektro.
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

from __future__ import annotations
"""Tests for flex element collision."""
from mujoco_ektro.conftest import (
    array_assign,
    array_fill,
    graph_capture_supported,
    device,
    device_is_gpu,
    type_is_composite,
    array_from_data,
)
import numpy as np
from absl.testing import absltest
import mujoco_ektro as mjw
from mujoco_ektro import test_data

class FlexCollisionTest(absltest.TestCase):
    """Tests for flex element collision detection."""

    def test_sphere_cloth_contact_generated(self):
        """Test that contacts are generated between sphere and cloth."""
        xml = '\n    <mujoco>\n      <option solver="CG" tolerance="1e-6" timestep=".001"/>\n      <size memory="10M"/>\n\n      <worldbody>\n        <light pos="0 0 3" dir="0 0 -1"/>\n\n        <!-- Ground plane -->\n        <geom type="plane" size="5 5 .1" pos="0 0 0"/>\n\n        <!-- Sphere positioned just above the cloth -->\n        <body pos="0 0 0.12">\n          <freejoint/>\n          <geom type="sphere" size=".1" mass="1"/>\n        </body>\n\n        <!-- Cloth (dim=2 flex) -->\n        <flexcomp type="grid" count="4 4 1" spacing=".2 .2 .1" pos="-.3 -.3 0"\n                  radius=".02" name="cloth" dim="2" mass=".5">\n          <contact condim="3" solref="0.01 1" solimp=".95 .99 .0001"\n                   selfcollide="none" conaffinity="1" contype="1"/>\n          <edge damping="0.01"/>\n        </flexcomp>\n      </worldbody>\n    </mujoco>\n    '
        (mjm, _, m, d) = test_data.fixture(xml=xml)
        self.assertEqual(mjm.nflex, 1)
        self.assertEqual(mjm.flex_dim[0], 2)
        self.assertEqual(m.nflex, 1)
        self.assertGreater(m.flex_elemnum.numpy()[0], 0)
        mjw.kinematics(m, d)
        mjw.collision(m, d)
        nacon = int(d.nacon.numpy()[0])
        self.assertGreater(nacon, 0, 'Expected contacts between sphere and cloth')

    def test_sphere_cloth_no_duplicates(self):
        """Test that duplicate/redundant contacts are filtered out."""
        (mjm, _, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <option solver="CG" tolerance="1e-6" timestep=".001"/>\n        <worldbody>\n          <!-- Sphere positioned exactly above a vertex shared by multiple elements -->\n          <body pos="0 0 0.1">\n            <freejoint/>\n            <geom type="sphere" size=".1" mass="1"/>\n          </body>\n          <!-- Cloth (dim=2 flex) -->\n          <flexcomp name="cloth" type="grid" count="3 3 1" spacing=".2 .2 .1" pos="-.2 -.2 0"\n                    radius=".02" dim="2" mass=".5">\n            <contact condim="3" selfcollide="none"/>\n          </flexcomp>\n        </worldbody>\n      </mujoco>\n      ')
        d.nacon.memset_zero()
        mjw.kinematics(m, d)
        mjw.collision(m, d)
        nacon = int(d.nacon.numpy()[0])
        self.assertGreater(nacon, 0)
        pos = d.contact.pos.numpy()[:nacon]
        for i in range(nacon):
            for j in range(i + 1, nacon):
                dist = np.linalg.norm(pos[i] - pos[j])
                self.assertGreater(dist, 0.001, f'Duplicate contacts found at positions: {pos[i]} and {pos[j]}')

    def test_flex_internal_collision(self):
        """Test that predefined element-vertex internal collisions generate contacts."""
        (mjm, _, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <worldbody>\n          <flexcomp name="cloth" type="grid" count="3 3 1" spacing=".2 .2 .1" pos="0 0 0"\n                    radius=".02" dim="2" mass=".5">\n            <contact selfcollide="none" internal="true" margin="0.05"/>\n          </flexcomp>\n        </worldbody>\n      </mujoco>\n      ')
        self.assertGreater(m.nflexevpair, 0)
        evpair = m.flex_evpair.numpy()[0]
        e = int(evpair[0])
        v = int(evpair[1])
        dim = int(m.flex_dim.numpy()[0])
        elem_data_idx = int(m.flex_elemdataadr.numpy()[0]) + e * (dim + 1)
        v_indices = m.flex_elem.numpy()[elem_data_idx:elem_data_idx + dim + 1]
        v0_global_idx = int(m.flex_vertadr.numpy()[0]) + int(v_indices[0])
        v_global_idx = int(m.flex_vertadr.numpy()[0]) + v
        p0 = d.flexvert_xpos.numpy()[0, v0_global_idx]
        xpos = d.flexvert_xpos.numpy()
        xpos[0, v_global_idx] = p0 + np.array([0.0, 0.0, 0.01])
        array_assign(d.flexvert_xpos, xpos)
        mjw.collision(m, d)
        nacon = int(d.nacon.numpy()[0])
        self.assertGreater(nacon, 0, 'Expected at least one contact from internal self-collision')
        self.assertEqual(int(d.contact.geom.numpy()[0, 0]), -1)
        self.assertEqual(int(d.contact.geom.numpy()[0, 1]), -1)
        self.assertEqual(int(d.contact.flex.numpy()[0, 0]), 0)
        self.assertEqual(int(d.contact.flex.numpy()[0, 1]), 0)
        self.assertEqual(int(d.contact.dim.numpy()[0]), 3)

    def test_flex_self_collision_1d(self):
        """Test active element self-collisions for 1D ropes (Capsule-Capsule)."""
        (mjm, _, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <worldbody>\n          <flexcomp name="rope" type="grid" count="4 1 1" spacing=".2 .2 .1" pos="0 0 0"\n                    radius=".02" dim="1" mass=".5">\n          </flexcomp>\n        </worldbody>\n      </mujoco>\n      ')
        array_assign(m.flex_selfcollide, np.array([4], dtype=np.int32))
        m.nflexevpair = 0
        v0_global_idx = int(m.flex_vertadr.numpy()[0])
        v_global_idx = int(m.flex_vertadr.numpy()[0]) + 3
        xpos = d.flexvert_xpos.numpy()
        xpos[0, v_global_idx] = xpos[0, v0_global_idx] + np.array([0.0, 0.0, 0.01])
        array_assign(d.flexvert_xpos, xpos)
        mjw.collision(m, d)
        nacon = int(d.nacon.numpy()[0])
        self.assertGreater(nacon, 0, 'Expected at least one contact from 1D self-collision')
        found = False
        for idx in range(nacon):
            g0 = int(d.contact.geom.numpy()[idx, 0])
            g1 = int(d.contact.geom.numpy()[idx, 1])
            f0 = int(d.contact.flex.numpy()[idx, 0])
            f1 = int(d.contact.flex.numpy()[idx, 1])
            e0 = int(d.contact.elem.numpy()[idx, 0])
            e1 = int(d.contact.elem.numpy()[idx, 1])
            if g0 == -1 and g1 == -1 and (f0 == 0) and (f1 == 0):
                if e0 == 0 and e1 == 2 or (e0 == 2 and e1 == 0):
                    found = True
                    self.assertGreaterEqual(int(d.contact.dim.numpy()[idx]), 3)
                    break
        self.assertTrue(found, 'Expected active element self-collision contact between element 0 and 2 not found')

    def test_flex_self_collision_2d(self):
        """Test active element self-collisions for 2D meshes (Triangle-Triangle via GJK/EPA)."""
        (mjm, _, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <worldbody>\n          <flexcomp name="cloth" type="grid" count="3 3 1" spacing=".2 .2 .1" pos="0 0 0"\n                    radius=".02" dim="2" mass=".5">\n            <contact selfcollide="auto"/>\n          </flexcomp>\n        </worldbody>\n      </mujoco>\n      ')
        elem_num = m.flex_elemnum.numpy()[0]
        dim = int(m.flex_dim.numpy()[0])
        elem_data_idx = int(m.flex_elemdataadr.numpy()[0])
        elem_verts = m.flex_elem.numpy()[elem_data_idx:elem_data_idx + elem_num * (dim + 1)].reshape(elem_num, dim + 1)
        e1 = -1
        e2 = -1
        for i in range(elem_num):
            for j in range(i + 1, elem_num):
                if len(set(elem_verts[i]) & set(elem_verts[j])) == 0:
                    e1 = i
                    e2 = j
                    break
            if e1 >= 0:
                break
        self.assertGreaterEqual(e1, 0)
        self.assertGreaterEqual(e2, 0)
        vert_adr = int(m.flex_vertadr.numpy()[0])
        xpos = d.flexvert_xpos.numpy()
        p_center1 = np.zeros(3)
        for v_idx in elem_verts[e1]:
            p_center1 += xpos[0, vert_adr + v_idx]
        p_center1 /= dim + 1
        p_center2 = np.zeros(3)
        for v_idx in elem_verts[e2]:
            p_center2 += xpos[0, vert_adr + v_idx]
        p_center2 /= dim + 1
        shift = p_center1 - p_center2 + np.array([0.0, 0.0, 0.005])
        for v_idx in elem_verts[e2]:
            xpos[0, vert_adr + v_idx] += shift
        array_assign(d.flexvert_xpos, xpos)
        mjw.collision(m, d)
        nacon = int(d.nacon.numpy()[0])
        self.assertGreater(nacon, 0, 'Expected at least one contact from 2D self-collision')
        found = False
        for idx in range(nacon):
            g0 = int(d.contact.geom.numpy()[idx, 0])
            g1 = int(d.contact.geom.numpy()[idx, 1])
            f0 = int(d.contact.flex.numpy()[idx, 0])
            f1 = int(d.contact.flex.numpy()[idx, 1])
            elem0 = int(d.contact.elem.numpy()[idx, 0])
            elem1 = int(d.contact.elem.numpy()[idx, 1])
            if g0 == -1 and g1 == -1 and (f0 == 0) and (f1 == 0):
                if elem0 == e1 and elem1 == e2 or (elem0 == e2 and elem1 == e1):
                    found = True
                    self.assertGreaterEqual(int(d.contact.dim.numpy()[idx]), 3)
                    break
        self.assertTrue(found, f'Expected active element self-collision contact between element {e1} and {e2} not found')

    def test_flex_self_collision_weld_exclusion(self):
        """Test self-collision exclusions when vertices are welded to the same body."""
        (mjm, _, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <worldbody>\n          <flexcomp name="rope" type="grid" count="4 1 1" spacing=".2 .2 .1" pos="0 0 0"\n                    radius=".02" dim="1" mass=".5">\n          </flexcomp>\n        </worldbody>\n      </mujoco>\n      ')
        array_assign(m.flex_selfcollide, np.array([4], dtype=np.int32))
        m.nflexevpair = 0
        v0_global_idx = int(m.flex_vertadr.numpy()[0])
        v_global_idx = int(m.flex_vertadr.numpy()[0]) + 3
        xpos = d.flexvert_xpos.numpy()
        xpos[0, v_global_idx] = xpos[0, v0_global_idx] + np.array([0.0, 0.0, 0.01])
        array_assign(d.flexvert_xpos, xpos)
        vertbody = m.flex_vertbodyid.numpy()
        vertbody[v0_global_idx] = 1
        vertbody[v_global_idx] = 1
        array_assign(m.flex_vertbodyid, vertbody)
        mjw.collision(m, d)
        nacon = int(d.nacon.numpy()[0])
        self.assertEqual(nacon, 0, 'Expected 0 contacts due to weld same-body exclusion')

    def test_flex_self_collision_no_adjacent_contacts(self):
        """Test that a flat cloth does not generate any self-collision contacts."""
        (_, _, m, d) = test_data.fixture(xml='\n      <mujoco model="Poncho">\n        <option solver="CG" tolerance="1e-6" jacobian="sparse"/>\n        <worldbody>\n          <flexcomp name="cloth" type="grid" count="10 10 1" spacing="0.05 0.05 0.05"\n                    radius="0.01" dim="2" rgba="1 0.5 0.5 1" pos="0 0 2" mass=".1">\n            <contact selfcollide="auto"/>\n          </flexcomp>\n        </worldbody>\n      </mujoco>\n      ')
        mjw.kinematics(m, d)
        mjw.collision(m, d)
        nacon = int(d.nacon.numpy()[0])
        self.assertEqual(nacon, 0, f'Expected 0 self-collision contacts on a flat cloth, but got {nacon}')

    def test_flex_mesh(self):
        """Test that contacts are generated between mesh and cloth."""
        xml = """
        <mujoco>
          <option solver="CG" tolerance="1e-6" timestep=".001"/>
          <size memory="10M"/>

          <asset>
            <mesh name="box" scale="0.1 0.1 0.1"
                  vertex="-1 -1 -1
                           1 -1 -1
                           1  1 -1
                           1  1  1
                           1 -1  1
                          -1  1 -1
                          -1  1  1
                          -1 -1  1"/>
          </asset>

          <worldbody>
            <light pos="0 0 3" dir="0 0 -1"/>

            <!-- Ground plane -->
            <geom type="plane" size="5 5 .1" pos="0 0 0"/>

            <!-- Mesh positioned just above the cloth -->
            <body pos="0 0 0.12">
              <freejoint/>
              <geom type="mesh" mesh="box" mass="1"/>
            </body>

            <!-- Cloth (dim=2 flex) -->
            <flexcomp type="grid" count="4 4 1" spacing=".2 .2 .1" pos="-.3 -.3 0"
                      radius=".02" name="cloth" dim="2" mass=".5">
              <contact condim="3" solref="0.01 1" solimp=".95 .99 .0001"
                       selfcollide="none" conaffinity="1" contype="1"/>
              <edge damping="0.01"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """
        mjm, _, m, d = test_data.fixture(xml=xml)

        self.assertEqual(mjm.nflex, 1)
        self.assertEqual(mjm.flex_dim[0], 2)

        self.assertEqual(m.nflex, 1)
        self.assertGreater(m.flex_elemnum.numpy()[0], 0)

        mjw.kinematics(m, d)
        mjw.collision(m, d)

        nacon = int(d.nacon.numpy()[0])

        # Mesh is just above the cloth, so there should be contacts
        self.assertGreater(nacon, 0, "Expected contacts between mesh and cloth")

    def test_flex_lookup_maps(self):
        """Test that precomputed flex lookup maps are correctly populated."""
        xml = """
        <mujoco>
          <worldbody>
            <!-- Two distinct grid flex comps to test multi-flex models -->
            <flexcomp name="cloth1" type="grid" count="3 3 1" spacing=".2 .2 .1" pos="0 0 0"
                      radius=".02" dim="2" mass=".5">
              <contact selfcollide="none" internal="true"/>
            </flexcomp>
            <flexcomp name="cloth2" type="grid" count="4 4 1" spacing=".2 .2 .1" pos="1 1 0"
                      radius=".02" dim="2" mass=".5">
              <contact selfcollide="none" internal="true"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """
        _, _, m, _ = test_data.fixture(xml=xml)

        self.assertEqual(m.nflex, 2)

        flex_elemflexid = m.flex_elemflexid.numpy()
        flex_evpairflexid = m.flex_evpairflexid.numpy()
        flex_shellflexid = m.flex_shellflexid.numpy()
        flex_vertflexid = m.flex_vertflexid.numpy()

        self.assertEqual(len(flex_elemflexid), m.nflexelem)
        self.assertEqual(len(flex_evpairflexid), m.nflexevpair)
        self.assertEqual(len(flex_shellflexid), m.nflexshelldata)
        self.assertEqual(len(flex_vertflexid), m.nflexvert)

        shell_offset = 0
        for i in range(m.nflex):
          # Elem mapping
          elem_start = m.flex_elemadr.numpy()[i]
          elem_num = m.flex_elemnum.numpy()[i]
          np.testing.assert_array_equal(
            flex_elemflexid[elem_start : elem_start + elem_num],
            i,
            err_msg=f"Element mapping mismatch for flex {i}",
          )

          # EV pair mapping
          evpair_start = m.flex_evpairadr.numpy()[i]
          evpair_num = m.flex_evpairnum.numpy()[i]
          np.testing.assert_array_equal(
            flex_evpairflexid[evpair_start : evpair_start + evpair_num],
            i,
            err_msg=f"Element-vertex pair mapping mismatch for flex {i}",
          )

          # Shell address mapping
          self.assertEqual(m.flex_shelladr.numpy()[i], shell_offset)

          # Shell mapping
          shell_num = m.flex_shellnum.numpy()[i]
          np.testing.assert_array_equal(
            flex_shellflexid[shell_offset : shell_offset + shell_num],
            i,
            err_msg=f"Shell mapping mismatch for flex {i}",
          )
          shell_offset += shell_num

          # Vert mapping
          vert_start = m.flex_vertadr.numpy()[i]
          vert_num = m.flex_vertnum.numpy()[i]
          np.testing.assert_array_equal(
            flex_vertflexid[vert_start : vert_start + vert_num],
            i,
            err_msg=f"Vertex mapping mismatch for flex {i}",
          )

    def test_sphere_cloth_pruned_by_broadphase(self):
        """Test that far-away geoms are successfully pruned by broadphase (yielding 0 contacts)."""
        xml = """
        <mujoco>
          <option solver="CG" tolerance="1e-6" timestep=".001"/>
          <size memory="10M"/>

          <worldbody>
            <light pos="0 0 3" dir="0 0 -1"/>

            <!-- Sphere positioned very far away from the cloth -->
            <body pos="10.0 10.0 10.0">
              <freejoint/>
              <geom type="sphere" size=".1" mass="1"/>
            </body>

            <!-- Cloth (dim=2 flex) -->
            <flexcomp type="grid" count="4 4 1" spacing=".2 .2 .1" pos="-.3 -.3 0"
                      radius=".02" name="cloth" dim="2" mass=".5">
              <contact condim="3" solref="0.01 1" solimp=".95 .99 .0001"
                       selfcollide="none" conaffinity="1" contype="1"/>
              <edge damping="0.01"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """
        _, _, m, d = test_data.fixture(xml=xml)

        d.nacon.memset_zero()
        mjw.kinematics(m, d)
        mjw.collision(m, d)

        self.assertEqual(d.nacon.numpy()[0], 0, "Expected 0 contacts because the sphere is very far away")

    def test_sphere_cloth_exact_bounds(self):
        """Test that the dynamic flex AABB calculation computes the exact expected bounding box."""
        xml = """
        <mujoco>
          <worldbody>
            <!-- Cloth (dim=2 flex) -->
            <flexcomp type="grid" count="4 4 1" spacing=".2 .2 .1" pos="-.3 -.3 0"
                      radius=".02" name="cloth" dim="2" mass=".5">
              <contact selfcollide="none"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """
        _, _, m, d = test_data.fixture(xml=xml)

        mjw.kinematics(m, d)
        mjw.collision(m, d)

        # Fetch computed AABB bounds
        aabb_min = d.flex_aabb_min.numpy()[0, 0]
        aabb_max = d.flex_aabb_max.numpy()[0, 0]

        # Fetch the actual vertices from flexvert_xpos
        vert_adr = m.flex_vertadr.numpy()[0]
        vert_num = m.flex_vertnum.numpy()[0]
        verts = d.flexvert_xpos.numpy()[0, vert_adr : vert_adr + vert_num]

        # Compute the expected bounds from actual vertices
        v_min = np.min(verts, axis=0)
        v_max = np.max(verts, axis=0)

        # Inflation
        radius = m.flex_radius.numpy()[0]
        margin = m.flex_margin.numpy()[0] + m.flex_gap.numpy()[0]
        inflate = radius + margin

        expected_min = v_min - inflate
        expected_max = v_max + inflate

        np.testing.assert_allclose(aabb_min, expected_min, atol=1e-5)
        np.testing.assert_allclose(aabb_max, expected_max, atol=1e-5)

    def test_plane_cloth_contact_generated(self):
        """Test that contacts are generated between plane and cloth vertices."""
        xml = """
        <mujoco>
          <option solver="CG" tolerance="1e-6" timestep=".001"/>
          <size memory="10M"/>

          <worldbody>
            <light pos="0 0 3" dir="0 0 -1"/>

            <!-- Ground plane -->
            <geom type="plane" size="5 5 .1" pos="0 0 0"/>

            <!-- Cloth (dim=2 flex) placed just above the plane -->
            <flexcomp type="grid" count="4 4 1" spacing=".2 .2 .1" pos="-.3 -.3 0.01"
                      radius=".02" name="cloth" dim="2" mass=".5">
              <contact condim="3" solref="0.01 1" solimp=".95 .99 .0001"
                       selfcollide="none" conaffinity="1" contype="1"/>
              <edge damping="0.01"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """
        _, _, m, d = test_data.fixture(xml=xml)

        mjw.kinematics(m, d)
        mjw.collision(m, d)

        nacon = int(d.nacon.numpy()[0])
        self.assertGreater(nacon, 0, "Expected contacts between plane and cloth vertices")

        # Verify that contact geom is the plane
        contact_geom = d.contact.geom.numpy()[:nacon]
        # Check that at least one contact involves geom 0 (the plane)
        plane_contacts = np.sum(contact_geom[:, 0] == 0)
        self.assertGreater(plane_contacts, 0, "Expected at least one contact with the plane")

    def test_mixed_flex_broadphase_and_narrowphase(self):
        """Test that broadphase and narrowphase run correctly with mixed 2D and 3D flexes."""
        xml = """
        <mujoco>
          <worldbody>
            <!-- 2D Cloth -->
            <flexcomp name="cloth" type="grid" count="3 3 1" spacing=".2 .2 .1" pos="0 0 0"
                      radius=".02" dim="2" mass=".5">
              <contact selfcollide="none" internal="true"/>
            </flexcomp>
            <!-- 3D Softbody -->
            <flexcomp name="softbody" type="grid" count="3 3 3" spacing=".2 .2 .2" pos="1 1 0"
                      radius=".02" dim="3" mass="1.0">
              <contact selfcollide="none" internal="true"/>
            </flexcomp>
            <!-- A sphere positioned near the cloth to generate contact -->
            <body pos="0 0 0.05">
              <joint type="free"/>
              <geom type="sphere" size="0.05"/>
            </body>
          </worldbody>
        </mujoco>
        """
        _, _, m, d = test_data.fixture(xml=xml)

        self.assertEqual(m.nflex, 2)
        self.assertEqual(m.flex_dim.numpy()[0], 2)
        self.assertEqual(m.flex_dim.numpy()[1], 3)

        mjw.kinematics(m, d)
        mjw.collision(m, d)

        nacon = int(d.nacon.numpy()[0])
        self.assertGreater(nacon, 0, "Expected contacts to be generated")
if __name__ == '__main__':
    absltest.main()
