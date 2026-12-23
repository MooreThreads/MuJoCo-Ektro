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
"""Tests for sensor functions."""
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
from mujoco_ektro import GeomType
from mujoco_ektro import test_data
from mujoco_ektro._src.collision_core import create_collision_context
from mujoco_ektro._src.collision_driver import MJ_COLLISION_TABLE
from mujoco_ektro._src.types import CollisionType
_TOLERANCE = 5e-05

def _assert_eq(a, b, name):
    tol = _TOLERANCE * 10
    err_msg = f'mismatch: {name}'
    np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)

class SensorTest(parameterized.TestCase):

    def setUp(self):
        super().setUp()
        collision_primitive = mjw._src.collision_primitive
        collision_primitive._PRIMITIVE_COLLISION_TYPES.clear()
        collision_primitive._PRIMITIVE_COLLISION_FUNC.clear()
        geom_str = {
            GeomType.PLANE: 'plane',
            GeomType.SPHERE: 'sphere',
            GeomType.CAPSULE: 'capsule',
            GeomType.ELLIPSOID: 'ellipsoid',
            GeomType.CYLINDER: 'cylinder',
            GeomType.BOX: 'box',
            GeomType.MESH: 'mesh',
        }
        for geomtype in collision_primitive._PRIMITIVE_COLLISIONS:
            if geomtype[0] == GeomType.PLANE:
                obj0 = '<geom type="plane" size="10 10 .01"/>'
            else:
                obj0 = f'''
        <body>
          <geom type="{geom_str[geomtype[0]]}" size=".1 .1 .1"/>
          <joint/>
        </body>
      '''
            if geomtype[1] == GeomType.MESH:
                obj1 = f'''
          <body>
            <geom type="{geom_str[geomtype[1]]}" mesh="mesh" size=".1 .1 .1"/>
            <joint/>
          </body>
        '''
                mesh = '''
        <asset>
          <mesh name="mesh" builtin="sphere" params="0"/>
        </asset>
        '''
            else:
                obj1 = f'''
          <body>
            <geom type="{geom_str[geomtype[1]]}" size=".1 .1 .1"/>
            <joint/>
          </body>
        '''
                mesh = ''
            _, _, m, d = test_data.fixture(xml=f'''
      <mujoco>
        {mesh}
        <worldbody>
        {obj0}
        {obj1}
        </worldbody>
      </mujoco>
      ''')
            ctx = create_collision_context(d.naconmax, device=device())
            primitive_pairs = [key for key, value in MJ_COLLISION_TABLE.items() if value == CollisionType.PRIMITIVE]
            mjw.primitive_narrowphase(m, d, ctx, primitive_pairs)

    def test_sensor(self):
        """Test sensors."""
        (_, mjd, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <option gravity="-1 -1 -1"/>\n        <worldbody>\n          <body name="body0" pos="0.1 0.2 0.3" quat=".05 .1 .15 .2">\n            <joint name="slide" type="slide"/>\n            <geom name="geom0" type="sphere" size="0.1"/>\n            <site name="site0"/>\n            <camera name="cam0"/>\n          </body>\n          <body name="body1" pos=".5 .6 .7">\n            <joint name="ballquat" type="ball"/>\n            <geom type="sphere" size="0.1"/>\n            <site name="site1" pos=".1 .2 .3"/>\n          </body>\n          <body name="body2" pos="1 1 1">\n            <freejoint/>\n            <geom type="sphere" size="0.1"/>\n            <site name="site2"/>\n          </body>\n          <body name="body3" pos="2 2 2">\n            <joint name="hinge0" type="hinge" axis="1 0 0"/>\n            <geom type="sphere" size="0.1" pos=".1 0 0"/>\n            <body pos="2 2 2">\n              <joint name="hinge1" type="hinge" axis="1 0 0"/>\n              <geom type="sphere" size="0.1" pos=".1 0 0"/>\n            </body>\n          </body>\n          <body name="body4" pos="1 0 0">\n            <joint type="ball"/>\n            <geom type="sphere" size="0.1" pos=".1 0 0"/>\n            <body>\n              <joint type="ball"/>\n              <geom type="sphere" size="0.1" pos=".1 0 0"/>\n            </body>\n          </body>\n          <body pos="10 0 0">\n            <joint type="hinge" axis="1 2 3"/>\n            <geom type="sphere" size="0.1"/>\n            <site name="force_site" pos="1 2 3"/>\n          </body>\n          <body pos="20 0 0">\n            <joint type="slide" axis="1 2 3"/>\n            <geom type="sphere" size="0.1"/>\n            <site name="torque_site" pos="1 2 3"/>\n          </body>\n          <body name="body8">\n            <joint type="hinge"/>\n            <geom type="sphere" size="0.1" pos="1 2 3"/>\n            <body name="body9">\n              <joint type="hinge"/>\n              <geom name="geom9" type="sphere" size="0.1" pos="1 2 3"/>\n              <site name="site9" pos=".2 .4 .6"/>\n            </body>\n          </body>\n          <camera name="camera"/>\n          <site name="camera_site" pos="0 0 -1"/>\n          <!-- limit pos: slide -->\n          <body pos="1 1 1">\n            <joint name="limitslide" type="slide" limited="true" range="-.5 .5" margin=".1"/>\n            <geom type="sphere" size=".1"/>\n          </body>\n          <!-- limit pos: hinge -->\n          <body pos="2 2 2">\n            <joint name="limithinge" type="hinge" limited="true" range="-.4 .4" margin=".09"/>\n            <geom type="sphere" size=".1"/>\n          </body>\n          <!-- limit pos: ball -->\n          <body pos="3 3 3">\n            <joint name="limitball" type="ball" limited="true" range="0 .1" margin=".05"/>\n            <geom type="sphere" size=".1"/>\n          </body>\n          <!-- tendon limit pos -->\n          <site name="sitetendon0" pos="5 4 4"/>\n          <body pos="4 4 4">\n            <joint type="slide" axis="1 0 0"/>\n            <geom type="sphere" size=".1"/>\n            <site name="sitetendon1"/>\n          </body>\n          <body pos="3 3 3">\n            <joint name="tendonjoint" type="hinge"/>\n            <geom type="sphere" size=".1"/>\n          </body>\n        </worldbody>\n        <tendon>\n          <spatial name="limittendon" limited="true" range="0 .5" margin=".1">\n            <site site="sitetendon0"/>\n            <site site="sitetendon1"/>\n          </spatial>\n          <fixed name="tendon">\n            <joint joint="tendonjoint" coef=".123"/>\n          </fixed>\n        </tendon>\n        <actuator>\n          <motor name="slide" joint="slide"/>\n          <motor tendon="tendon"/>\n          <motor tendon="tendon" gear="2"/>\n        </actuator>\n        <sensor>\n          <magnetometer site="site0"/>\n          <camprojection camera="camera" site="camera_site"/>\n          <camprojection camera="camera" site="camera_site" cutoff=".001"/>\n          <jointpos joint="slide"/>\n          <jointpos joint="slide" cutoff=".001"/>\n          <actuatorpos actuator="slide"/>\n          <actuatorpos actuator="slide" cutoff=".001"/>\n          <ballquat joint="ballquat"/>\n          <jointlimitpos joint="limitslide"/>\n          <jointlimitpos joint="limitslide" cutoff=".001"/>\n          <jointlimitpos joint="limithinge"/>\n          <jointlimitpos joint="limithinge" cutoff=".001"/>\n          <jointlimitpos joint="limitball"/>\n          <jointlimitpos joint="limitball" cutoff=".001"/>\n          <tendonlimitpos tendon="limittendon"/>\n          <tendonlimitpos tendon="limittendon" cutoff=".001"/>\n          <framepos objtype="body" objname="body1"/>\n          <framepos objtype="body" objname="body1" cutoff=".001"/>\n          <framepos objtype="body" objname="body1" reftype="body" refname="body0"/>\n          <framepos objtype="body" objname="body1" reftype="geom" refname="geom0"/>\n          <framepos objtype="body" objname="body1" reftype="site" refname="site0"/>\n          <framepos objtype="body" objname="body1" reftype="cam" refname="cam0"/>\n          <framepos objtype="xbody" objname="body1"/>\n          <framepos objtype="geom" objname="geom0"/>\n          <framepos objtype="site" objname="site0"/>\n          <framepos objtype="camera" objname="cam0"/>\n          <framexaxis objtype="body" objname="body1"/>\n          <framexaxis objtype="body" objname="body1" reftype="body" refname="body0"/>\n          <framexaxis objtype="body" objname="body1" reftype="geom" refname="geom0"/>\n          <framexaxis objtype="body" objname="body1" reftype="site" refname="site0"/>\n          <framexaxis objtype="body" objname="body1" reftype="cam" refname="cam0"/>\n          <framexaxis objtype="xbody" objname="body1"/>\n          <framexaxis objtype="geom" objname="geom0"/>\n          <framexaxis objtype="site" objname="site0"/>\n          <framexaxis objtype="camera" objname="cam0"/>\n          <frameyaxis objtype="body" objname="body1"/>\n          <frameyaxis objtype="body" objname="body1" reftype="body" refname="body0"/>\n          <frameyaxis objtype="body" objname="body1" reftype="geom" refname="geom0"/>\n          <frameyaxis objtype="body" objname="body1" reftype="site" refname="site0"/>\n          <frameyaxis objtype="body" objname="body1" reftype="cam" refname="cam0"/>\n          <frameyaxis objtype="xbody" objname="body1"/>\n          <frameyaxis objtype="geom" objname="geom0"/>\n          <frameyaxis objtype="site" objname="site0"/>\n          <frameyaxis objtype="camera" objname="cam0"/>\n          <framezaxis objtype="body" objname="body1"/>\n          <framezaxis objtype="body" objname="body1" reftype="body" refname="body0"/>\n          <framezaxis objtype="body" objname="body1" reftype="geom" refname="geom0"/>\n          <framezaxis objtype="body" objname="body1" reftype="site" refname="site0"/>\n          <framezaxis objtype="body" objname="body1" reftype="cam" refname="cam0"/>\n          <framezaxis objtype="xbody" objname="body1"/>\n          <framezaxis objtype="geom" objname="geom0"/>\n          <framezaxis objtype="site" objname="site0"/>\n          <framezaxis objtype="camera" objname="cam0"/>\n          <framequat objtype="body" objname="body1"/>\n          <framequat objtype="body" objname="body1" reftype="body" refname="body0"/>\n          <framequat objtype="body" objname="body1" reftype="geom" refname="geom0"/>\n          <framequat objtype="body" objname="body1" reftype="site" refname="site0"/>\n          <framequat objtype="body" objname="body1" reftype="cam" refname="cam0"/>\n          <framequat objtype="xbody" objname="body1"/>\n          <framequat objtype="geom" objname="geom0"/>\n          <framequat objtype="site" objname="site0"/>\n          <framequat objtype="camera" objname="cam0"/>\n          <subtreecom body="body3"/>\n          <subtreecom body="body3" cutoff=".001"/>\n          <e_potential/>\n          <e_potential cutoff=".001"/>\n          <e_kinetic/>\n          <e_kinetic cutoff=".001"/>\n          <clock/>\n          <clock cutoff=".001"/>\n          <velocimeter site="site2"/>\n          <velocimeter site="site2" cutoff=".001"/>\n          <gyro site="site2"/>\n          <gyro site="site2" cutoff=".001"/>\n          <jointvel joint="slide"/>\n          <jointvel joint="slide" cutoff=".001"/>\n          <actuatorvel actuator="slide"/>\n          <actuatorvel actuator="slide" cutoff=".001"/>\n          <ballangvel joint="ballquat"/>\n          <ballangvel joint="ballquat" cutoff=".001"/>\n          <jointlimitvel joint="limithinge"/>\n          <jointlimitvel joint="limithinge" cutoff=".001"/>\n          <tendonlimitvel tendon="limittendon"/>\n          <tendonlimitvel tendon="limittendon" cutoff=".001"/>\n          <framelinvel objtype="body" objname="body9"/>\n          <framelinvel objtype="body" objname="body9" cutoff=".001"/>\n          <frameangvel objtype="body" objname="body9"/>\n          <frameangvel objtype="body" objname="body9" cutoff=".001"/>\n          <framelinvel objtype="xbody" objname="body9"/>\n          <frameangvel objtype="xbody" objname="body9"/>\n          <framelinvel objtype="geom" objname="geom9"/>\n          <frameangvel objtype="geom" objname="geom9"/>\n          <framelinvel objtype="site" objname="site9"/>\n          <frameangvel objtype="site" objname="site9"/>\n          <framelinvel objtype="camera" objname="cam0"/>\n          <frameangvel objtype="camera" objname="cam0"/>\n          <framelinvel objtype="body" objname="body9" reftype="xbody" refname="body0"/>\n          <frameangvel objtype="body" objname="body9" reftype="xbody" refname="body0"/>\n          <framelinvel objtype="body" objname="body9" reftype="geom" refname="geom0"/>\n          <frameangvel objtype="body" objname="body9" reftype="geom" refname="geom0"/>\n          <framelinvel objtype="body" objname="body9" reftype="site" refname="site0"/>\n          <frameangvel objtype="body" objname="body9" reftype="site" refname="site0"/>\n          <framelinvel objtype="body" objname="body9" reftype="cam" refname="cam0"/>\n          <frameangvel objtype="body" objname="body9" reftype="cam" refname="cam0"/>\n          <subtreelinvel body="body4"/>\n          <subtreelinvel body="body4" cutoff=".001"/>\n          <subtreeangmom body="body4"/>\n          <subtreeangmom body="body4" cutoff=".001"/>\n          <accelerometer site="force_site"/>\n          <accelerometer site="force_site" cutoff=".001"/>\n          <force site="force_site"/>\n          <force site="force_site" cutoff=".001"/>\n          <torque site="torque_site"/>\n          <torque site="torque_site" cutoff=".001"/>\n          <actuatorfrc actuator="slide"/>\n          <actuatorfrc actuator="slide" cutoff=".001"/>\n          <jointactuatorfrc joint="slide"/>\n          <jointactuatorfrc joint="slide" cutoff=".001"/>\n          <jointlimitfrc joint="limitslide"/>\n          <jointlimitfrc joint="limitslide" cutoff=".001"/>\n          <jointlimitfrc joint="limithinge"/>\n          <jointlimitfrc joint="limithinge" cutoff=".001"/>\n          <jointlimitfrc joint="limitball"/>\n          <jointlimitfrc joint="limitball" cutoff=".001"/>\n          <tendonlimitfrc tendon="limittendon"/>\n          <tendonlimitfrc tendon="limittendon" cutoff=".001"/>\n          <tendonactuatorfrc tendon="tendon"/>\n          <tendonactuatorfrc tendon="tendon" cutoff=".001"/>\n          <framelinacc objtype="body" objname="body9"/>\n          <framelinacc objtype="body" objname="body9" cutoff=".001"/>\n          <frameangacc objtype="body" objname="body9"/>\n          <frameangacc objtype="body" objname="body9" cutoff=".001"/>\n          <framelinacc objtype="xbody" objname="body9"/>\n          <frameangacc objtype="xbody" objname="body9"/>\n          <framelinacc objtype="geom" objname="geom9"/>\n          <frameangacc objtype="geom" objname="geom9"/>\n          <framelinacc objtype="site" objname="site9"/>\n          <frameangacc objtype="site" objname="site9"/>\n          <framelinacc objtype="camera" objname="cam0"/>\n          <frameangacc objtype="camera" objname="cam0"/>\n        </sensor>\n        <keyframe>\n          <key qpos="1 .1 .2 .3 .4 1 1 1 1 0 0 0 .25 .35 1 0 0 0 1 0 0 0 0 0 1 1 .6 .5 1 2 3 4 .5 0" qvel="2 .2 -.1 .4 .25 .35 .45 -0.1 -0.2 -0.3 .1 -.2 -.5 -0.75 -1 .1 .2 .3 0 0 2 2 0 0 0 0 0 0 0" ctrl="3 .1 .2"/>\n        </keyframe>\n      </mujoco>\n    ', keyframe=0, qvel_noise=0.01, ctrl_noise=0.1)
        ek.memset_zero(d.sensordata)
        mjw.sensor_pos(m, d)
        mjw.sensor_vel(m, d)
        mjw.sensor_acc(m, d)
        _assert_eq(d.sensordata.numpy()[0], mjd.sensordata, 'sensordata')

    def test_rangefinder(self):
        """Test rangefinder."""
        for keyframe in range(2):
            (_, mjd, m, d) = test_data.fixture(xml='\n        <mujoco>\n          <compiler angle="degree"/>\n          <worldbody>\n            <geom type="sphere" size=".1" pos="0 0 1"/>\n            <body>\n              <joint name="joint0" type="hinge" axis="1 0 0"/>\n              <joint type="hinge" axis="0 1 0"/>\n              <joint type="hinge" axis="0 0 1"/>\n              <geom type="sphere" size="0.1"/>\n              <site name="site0" size=".1"/>\n              <site name="site1" size=".1" pos="0 0 -.2"/>\n            </body>\n          </worldbody>\n          <sensor>\n            <rangefinder site="site0"/>\n            <jointpos joint="joint0"/>\n            <rangefinder site="site1"/>\n          </sensor>\n          <keyframe>\n            <key qpos="0 0 0"/>\n            <key qpos="0 90 0"/>\n          </keyframe>\n        </mujoco>\n      ', keyframe=keyframe)
            ek.memset_zero(d.sensordata)
            mjw.sensor_pos(m, d)
            _assert_eq(d.sensordata.numpy()[0], mjd.sensordata, 'sensordata')

    def test_touch_sensor(self):
        """Test touch sensor."""
        for keyframe in range(2):
            (_, mjd, m, d) = test_data.fixture(xml='\n        <mujoco>\n          <worldbody>\n            <geom type="plane" size="10 10 .001"/>\n            <body pos="0 0 .25">\n              <geom type="sphere" size="0.1" pos=".1 0 0"/>\n              <geom type="sphere" size="0.1" pos="-.1 0 0"/>\n              <geom type="sphere" size="0.1" pos="0 0 .11"/>\n              <geom type="sphere" size="0.1" pos="0 0 10"/>\n              <site name="site_sphere" type="sphere" size=".2"/>\n              <site name="site_capsule" type="capsule" size=".2 .2"/>\n              <site name="site_ellipsoid" type="ellipsoid" size=".2 .2 .2"/>\n              <site name="site_cylinder" type="cylinder" size=".2 .2"/>\n              <site name="site_box" type="box" size=".2 .2 .2"/>\n              <freejoint/>\n            </body>\n          </worldbody>\n          <sensor>\n            <touch site="site_sphere"/>\n            <touch site="site_capsule"/>\n            <touch site="site_ellipsoid"/>\n            <touch site="site_cylinder"/>\n            <touch site="site_box"/>\n          </sensor>\n          <keyframe>\n            <key qpos="0 0 10 1 0 0 0"/>\n            <key qpos="0 0 .05 1 0 0 0"/>\n            <key qpos="0 0 0 1 0 0 0"/>\n          </keyframe>\n        </mujoco>\n      ', keyframe=keyframe)
            ek.memset_zero(d.sensordata)
            mjw.sensor_acc(m, d)
            _assert_eq(d.sensordata.numpy()[0], mjd.sensordata, 'sensordata')

    def test_tendon_sensor(self):
        """Test tendon sensors."""
        (_, mjd, m, d) = test_data.fixture('tendon/fixed.xml', keyframe=0)
        ek.memset_zero(d.sensordata)
        mjw.sensor_pos(m, d)
        mjw.sensor_vel(m, d)
        _assert_eq(d.sensordata.numpy()[0], mjd.sensordata, 'sensordata')

    @parameterized.parameters('humanoid/humanoid.xml', 'constraints.xml')
    def test_energy(self, xml):
        (mjm, mjd, m, d) = test_data.fixture(xml, qvel_noise=0.01, ctrl_noise=0.1, overrides={'opt.disableflags': DisableBit.CONSTRAINT})
        array_fill(d.energy, float('inf'))
        mujoco.mj_energyPos(mjm, mjd)
        mjw.energy_pos(m, d)
        _assert_eq(d.energy.numpy()[0][0], mjd.energy[0], 'potential energy')
        mujoco.mj_energyVel(mjm, mjd)
        mjw.energy_vel(m, d)
        _assert_eq(d.energy.numpy()[0][1], mjd.energy[1], 'kinetic energy')

    @parameterized.parameters('type="capsule" size=".1 .1" euler="0 89 89"', 'type="box" size=".1 .11 .12" euler=".02 .05 .1"')
    def test_contact_sensor(self, geom):
        """Test contact sensor."""
        contact_sensor = ''
        datas = ('found', 'force dist normal', 'torque pos tangent', 'found force torque dist pos normal tangent')
        for geoms in ('geom2="plane"', 'geom1="plane" geom2="geom"', 'geom1="geom" geom2="plane"', 'body1="plane"', 'body1="plane" body2="geom"', 'body1="geom" body2="plane"'):
            for num in (1, 5):
                for reduce in (None, 'mindist', 'maxforce'):
                    for data in datas:
                        contact_sensor += f'<contact {geoms} num="{num}"'
                        if reduce is not None:
                            contact_sensor += f' reduce="{reduce}"'
                        contact_sensor += f' data="{data}"/>'
        _MJCF = f'\n    <mujoco>\n      <compiler angle="degree"/>\n      <option cone="pyramidal"/>\n      <worldbody>\n        <body name="plane">\n          <geom name="plane" type="plane" size="10 10 .001"/>\n        </body>\n        <body name="geom">\n          <geom name="geom" {geom}/>\n          <joint type="slide" axis="0 0 1"/>\n        </body>\n        <body name="sphere">\n          <geom name="sphere" type="sphere" size=".1"/>\n          <joint type="slide" axis="0 0 1"/>\n        </body>\n      </worldbody>\n      <keyframe>\n        <key qpos=".08 1"/>\n      </keyframe>\n      <sensor>\n        {contact_sensor}\n      </sensor>\n    </mujoco>\n    '
        (_, mjd, m, d) = test_data.fixture(xml=_MJCF, keyframe=0)
        ek.memset_zero(d.sensordata)
        mjw.sensor_acc(m, d)
        sensordata = d.sensordata.numpy()[0]
        _assert_eq(sensordata, mjd.sensordata, 'sensordata')
        self.assertTrue(sensordata.any())

    def test_contact_sensor_subtree(self):
        """Test contact sensor with subtree matching semantics."""
        _MJCF = '\n    <mujoco>\n      <worldbody>\n        <geom type="plane" size="2 2 .01"/>\n        <body name="thigh" pos="-1 0 .1">\n          <joint type="slide"/>\n          <geom type="capsule" size=".1" fromto="0 0 0 .5 0 0"/>\n          <body name="shin" pos=".7 0 0">\n            <joint axis="0 1 0"/>\n            <geom type="capsule" size=".1" fromto="0 0 0 0 0 .5"/>\n            <body name="foot" pos="0 0 .7">\n              <joint axis="0 1 0"/>\n              <geom type="capsule" size=".1" fromto="0 0 0 -.7 0 0"/>\n            </body>\n          </body>\n        </body>\n      </worldbody>\n      <sensor>\n        <contact name="all" reduce="mindist"/>\n        <contact name="world" subtree1="world" reduce="mindist"/>\n        <contact name="thigh" subtree1="thigh" reduce="mindist"/>\n        <contact name="shin" subtree1="shin" reduce="mindist"/>\n        <contact name="foot" subtree1="foot" reduce="mindist"/>\n        <contact name="foot_w" subtree1="foot" body2="world" reduce="mindist"/>\n        <contact name="foot_w2" subtree1="foot" subtree2="world" reduce="mindist"/>\n      </sensor>\n      <keyframe>\n        <key qpos="-6.96651e-05 -0.0478055 -0.746498"/>\n      </keyframe>\n    </mujoco>\n    '
        (_, _, m, d) = test_data.fixture(xml=_MJCF, keyframe=0)
        ek.memset_zero(d.sensordata)
        mjw.sensor_acc(m, d)
        _assert_eq(d.sensordata.numpy()[0], np.array([4, 4, 4, 2, 1, 0, 1]), 'found')

    def test_contact_sensor_subtree_found_zero(self):
        """Test contact sensor with subtree matching semantics generates found=0."""
        _MJCF = '\n    <mujoco>\n      <worldbody>\n        <geom type="plane" size="2 2 .01"/>\n        <body name="base">\n          <joint type="slide" axis="1 0 0"/>\n          <joint type="slide" axis="0 0 1"/>\n          <geom type="capsule" size=".1" fromto="0 0 0 1 0 0"/>\n          <body name="body0">\n            <joint axis="0 1 0"/>\n            <geom type="capsule" size=".1" fromto="0 0 0 0 0 -1"/>\n          </body>\n          <body name="body1" pos="1 0 0">\n            <joint axis="0 1 0"/>\n            <geom type="capsule" size=".1" fromto="0 0 0 0 0 -1"/>\n          </body>\n        </body>\n      </worldbody>\n      <sensor>\n        <contact subtree1="base" subtree2="base"/>\n      </sensor>\n      <keyframe>\n        <key qpos="0 1 0 0"/>\n      </keyframe>\n    </mujoco>\n    '
        (_, _, m, d) = test_data.fixture(xml=_MJCF, keyframe=0)
        array_fill(d.sensordata, float('inf'))
        mjw.sensor_acc(m, d)
        _assert_eq(d.nacon.numpy()[0], 2, 'nacon')
        _assert_eq(d.sensordata.numpy()[0], 0, 'found')

    @parameterized.product(site_geom=['sphere', 'capsule', 'ellipsoid', 'cylinder', 'box'], key_pos=['0 0 10', '0 0 .09'])
    def test_contact_sensor_site(self, site_geom, key_pos):
        (_, mjd, m, d) = test_data.fixture(xml=f'\n    <mujoco>\n      <worldbody>\n        <geom type="plane" size="10 10 .001"/>\n        <site name="site" type="{site_geom}" size=".1 .2 .3"/>\n        <body>\n          <geom type="sphere" size=".1"/>\n          <freejoint/>\n        </body>\n      </worldbody>\n      <sensor>\n        <contact site="site" reduce="mindist"/>\n      </sensor>\n      <keyframe>\n        <key qpos="{key_pos} 1 0 0 0"/>\n      </keyframe>\n    </mujoco>\n    ', keyframe=0)
        ek.memset_zero(d.sensordata)
        mjw.sensor_acc(m, d)
        _assert_eq(d.sensordata.numpy()[0], mjd.sensordata, 'sensordata')

    def test_contact_sensor_netforce(self):
        """Test contact sensor with netforce reduction."""
        (_, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <geom name="plane" type="plane" size="10 10 .001"/>\n        <body>\n          <geom name="box" type="box" size=".1 .1 .1"/>\n          <freejoint/>\n        </body>\n      </worldbody>\n      <sensor>\n        <contact geom1="plane" geom2="box" data="found force torque dist pos normal tangent" reduce="netforce" num="2"/>\n        <contact geom1="box" geom2="plane" data="force torque" reduce="netforce"/>\n      </sensor>\n      <keyframe>\n        <key qpos="0 0 .09 1 0 0 0"/>\n      </keyframe>\n    </mujoco>\n    ', keyframe=0)
        ek.memset_zero(d.sensordata)
        mjw.sensor_acc(m, d)
        sensordata = d.sensordata.numpy()[0]
        _assert_eq(sensordata, mjd.sensordata, 'sensordata')
        self.assertTrue(sensordata.any())

    @parameterized.parameters(('box', 'box', 'box', 'box'), ('sphere', 'capsule', 'ellipsoid', 'cylinder'), ('capsule', 'box', 'cylinder', 'sphere'), ('capsule', 'cylinder', 'box', 'ellipsoid'), ('cylinder', 'box', 'ellipsoid', 'capsule'))
    def test_sensor_collision(self, type0, type1, type2, type3):
        """Tests collision sensors: distance, normal, fromto."""
        _MJCF = f'\n      <mujoco>\n        <worldbody>\n          <body name="obj0">\n            <geom name="obj0" type="{type0}" size=".1 .1 .1" euler="1 2 3"/>\n          </body>\n          <body name="obj1" pos="0 0 1">\n            <geom name="obj1" type="{type1}" size=".1 .1 .1" euler="-1 2 -1"/>\n          </body>\n          <body name="objobj" pos="0 0 -1">\n            <geom name="objobj0" pos=".01 0 0.005" type="{type2}" size=".09 .09 .09" euler="2 1 3"/>\n            <geom name="objobj1" pos="-.01 0 -0.0025" type="{type3}" size=".11 .11 .11" euler="3 1 2"/>\n          </body>\n        </worldbody>\n        <sensor>\n          <!-- distance geom-geom -->\n          <distance geom1="obj0" geom2="obj1" cutoff="0"/>\n          <distance geom1="obj0" geom2="obj1" cutoff="10"/>\n          <distance geom1="obj1" geom2="obj0" cutoff="0"/>\n          <distance geom1="obj1" geom2="obj0" cutoff="10"/>\n          <distance body1="obj0" body2="obj1" cutoff="10"/>\n          <distance body1="obj1" body2="obj0" cutoff="10"/>\n          <distance body1="obj0" body2="obj1" cutoff="10"/>\n          <distance body1="obj1" body2="obj0" cutoff="10"/>\n          <distance geom1="obj0" body2="obj1" cutoff="10"/>\n          <distance body1="obj1" geom2="obj0" cutoff="10"/>\n\n          <!-- normal geom-geom -->\n          <normal geom1="obj0" geom2="obj1" cutoff="0"/>\n          <normal geom1="obj0" geom2="obj1" cutoff="10"/>\n          <normal geom1="obj1" geom2="obj0" cutoff="0"/>\n          <normal geom1="obj1" geom2="obj0" cutoff="10"/>\n          <normal body1="obj0" body2="obj1" cutoff="10"/>\n          <normal body1="obj1" body2="obj0" cutoff="10"/>\n          <normal body1="obj0" body2="obj1" cutoff="10"/>\n          <normal body1="obj1" body2="obj0" cutoff="10"/>\n          <normal geom1="obj0" body2="obj1" cutoff="10"/>\n          <normal body1="obj1" geom2="obj0" cutoff="10"/>\n\n          <!-- fromto geom-geom -->\n          <fromto geom1="obj0" geom2="obj1" cutoff="0"/>\n          <fromto geom1="obj0" geom2="obj1" cutoff="10"/>\n          <fromto geom1="obj1" geom2="obj0" cutoff="0"/>\n          <fromto geom1="obj1" geom2="obj0" cutoff="10"/>\n          <fromto body1="obj0" body2="obj1" cutoff="10"/>\n          <fromto body1="obj1" body2="obj0" cutoff="10"/>\n          <fromto body1="obj0" body2="obj1" cutoff="10"/>\n          <fromto body1="obj1" body2="obj0" cutoff="10"/>\n          <fromto geom1="obj0" body2="obj1" cutoff="10"/>\n          <fromto body1="obj1" geom2="obj0" cutoff="10"/>\n\n          <!-- distance geom body -->\n          <distance geom1="obj0" body2="objobj" cutoff="0"/>\n          <distance geom1="obj0" body2="objobj" cutoff="10"/>\n          <distance body1="objobj" geom2="obj0" cutoff="0"/>\n          <distance body1="objobj" geom2="obj0" cutoff="10"/>\n          <distance body1="obj0" body2="objobj" cutoff="10"/>\n          <distance body1="objobj" body2="obj0" cutoff="10"/>\n          <distance body1="obj0" body2="objobj" cutoff="10"/>\n          <distance body1="objobj" body2="obj0" cutoff="10"/>\n          <distance geom1="obj0" body2="objobj" cutoff="10"/>\n          <distance body1="objobj" geom2="obj0" cutoff="10"/>\n\n          <!-- normal geom body -->\n          <normal geom1="obj0" body2="objobj" cutoff="0"/>\n          <normal geom1="obj0" body2="objobj" cutoff="10"/>\n          <normal body1="objobj" geom2="obj0" cutoff="0"/>\n          <normal body1="objobj" geom2="obj0" cutoff="10"/>\n          <normal body1="obj0" body2="objobj" cutoff="10"/>\n          <normal body1="objobj" body2="obj0" cutoff="10"/>\n          <normal body1="obj0" body2="objobj" cutoff="10"/>\n          <normal body1="objobj" body2="obj0" cutoff="10"/>\n          <normal geom1="obj0" body2="objobj" cutoff="10"/>\n          <normal body1="objobj" geom2="obj0" cutoff="10"/>\n\n          <!-- fromto geom body -->\n          <fromto geom1="obj0" body2="objobj" cutoff="0"/>\n          <fromto geom1="obj0" body2="objobj" cutoff="10"/>\n          <fromto body1="objobj" geom2="obj0" cutoff="0"/>\n          <fromto body1="objobj" geom2="obj0" cutoff="10"/>\n          <fromto body1="obj0" body2="objobj" cutoff="10"/>\n          <fromto body1="objobj" body2="obj0" cutoff="10"/>\n          <fromto body1="obj0" body2="objobj" cutoff="10"/>\n          <fromto body1="objobj" body2="obj0" cutoff="10"/>\n          <fromto geom1="obj0" body2="objobj" cutoff="10"/>\n          <fromto body1="objobj" geom2="obj0" cutoff="10"/>\n        </sensor>\n      </mujoco>\n      '
        (_, mjd, m, d) = test_data.fixture(xml=_MJCF)
        array_fill(d.sensordata, float('inf'))
        mjw.collision(m, d)
        mjw.sensor_pos(m, d)
        _assert_eq(d.sensordata.numpy()[0], mjd.sensordata, 'sensordata')

    @parameterized.parameters('sphere', 'capsule', 'ellipsoid', 'cylinder', 'box')
    def test_sensor_collision_plane(self, type_):
        """Tests collision sensors: distance, normal, fromto."""
        _MJCF = f'\n      <mujoco>\n        <worldbody>\n          <geom name="plane" type="plane" size="10 10 .01" euler="2 2 2"/>\n          <body name="obj" pos="0 0 1">\n            <geom name="obj" type="{type_}" size=".1 .1 .1" euler="1 2 3"/>\n          </body>\n        </worldbody>\n        <sensor>\n          <!-- distance geom-geom -->\n          <distance geom1="plane" geom2="obj" cutoff="0"/>\n          <distance geom1="plane" geom2="obj" cutoff="10"/>\n          <distance geom1="obj" geom2="plane" cutoff="0"/>\n          <distance geom1="obj" geom2="plane" cutoff="10"/>\n          <distance geom1="plane" body2="obj" cutoff="10"/>\n\n          <!-- normal geom-geom -->\n          <normal geom1="plane" geom2="obj" cutoff="0"/>\n          <normal geom1="plane" geom2="obj" cutoff="10"/>\n          <normal geom1="obj" geom2="plane" cutoff="0"/>\n          <normal geom1="obj" geom2="plane" cutoff="10"/>\n          <normal geom1="plane" body2="obj" cutoff="10"/>\n\n          <!-- fromto geom-geom -->\n          <fromto geom1="plane" geom2="obj" cutoff="0"/>\n          <fromto geom1="plane" geom2="obj" cutoff="10"/>\n          <fromto geom1="obj" geom2="plane" cutoff="0"/>\n          <fromto geom1="obj" geom2="plane" cutoff="10"/>\n          <fromto geom1="plane" body2="obj" cutoff="10"/>\n        </sensor>\n      </mujoco>\n      '
        (_, mjd, m, d) = test_data.fixture(xml=_MJCF)
        array_fill(d.sensordata, float('inf'))
        mjw.collision(m, d)
        mjw.sensor_pos(m, d)
        _assert_eq(d.sensordata.numpy()[0], mjd.sensordata, 'sensordata')

    @parameterized.parameters(0, 1)
    def test_insidesite(self, keyframe):
        (_, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <site name="refsite" type="sphere" size=".1"/>\n        <body name="body">\n          <geom name="geom" type="sphere" size=".1"/>\n          <site name="site"/>\n          <camera name="camera"/>\n          <joint type="slide" axis="1 0 0"/>\n        </body>\n      </worldbody>\n      <sensor>\n        <insidesite site="refsite" objtype="xbody" objname="body"/>\n        <insidesite site="refsite" objtype="body" objname="body"/>\n        <insidesite site="refsite" objtype="geom" objname="geom"/>\n        <insidesite site="refsite" objtype="site" objname="site"/>\n        <insidesite site="refsite" objtype="camera" objname="camera"/>\n      </sensor>\n      <keyframe>\n        <key qpos="0"/>\n        <key qpos="1"/>\n      </keyframe>\n    </mujoco>\n    ', keyframe=keyframe)
        array_fill(d.sensordata, float('inf'))
        mjw.sensor_pos(m, d)
        _assert_eq(d.sensordata.numpy()[0], mjd.sensordata, 'sensordata')

    def test_insidesite_flex_body(self):
        """Test insidesite uses subtree_com for massless flex parent bodies."""
        (_, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <site name="sensor_site" type="sphere" size="2" pos="0 0 .5"/>\n        <body name="flex_parent" pos="0 0 .5">\n          <flexcomp type="grid" count="3 3 1" spacing=".1 .1 .1"\n                    radius=".0" name="softbody" dim="2" mass="1">\n            <contact condim="3" selfcollide="none"/>\n          </flexcomp>\n        </body>\n      </worldbody>\n      <sensor>\n        <insidesite site="sensor_site" objtype="body" objname="flex_parent"/>\n      </sensor>\n    </mujoco>\n    ')
        array_fill(d.sensordata, float('inf'))
        mjw.sensor_pos(m, d)
        _assert_eq(d.sensordata.numpy()[0], mjd.sensordata, 'sensordata')

    def test_sensor_callback(self):
        """Tests sensor_callback populates user sensor data."""
        xml = '\n    <mujoco>\n      <worldbody>\n        <geom name="myplane" type="plane" size="10 10 1"/>\n      </worldbody>\n      <sensor>\n        <user objtype="geom" objname="myplane"\n              datatype="real" needstage="vel" dim="1"/>\n      </sensor>\n    </mujoco>\n    '
        (_, _, m, d) = test_data.fixture(xml=xml)

        @ek.kernel
        def _set_sensordata(sensordata_out: ek.array2d[float]):
            worldid = ek.tid()
            sensordata_out[worldid, 0] = 17.0

        def my_sensor(m, d, stage):
            if stage == 1:
                ek.launch(_set_sensordata, dim=(d.nworld,), device=device(), args=[d.sensordata])
        m.callback.sensor = my_sensor
        mjw.forward(m, d)
        self.assertEqual(d.sensordata.numpy()[0, 0], 17.0)

    def test_tactile_sensor_geom_deduplication(self):
        """Test tactile sensor deduplicates contacts by geom.

    Without deduplication, multiple contacts with the same geom cause
    the sensor value to be doubled (or more), resulting in incorrect output.
    Uses mesh-sphere vs box collision with multiccd to generate multiple contacts.
    """
        (mjm, mjd, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <option>\n          <flag multiccd="enable"/>\n        </option>\n        <asset>\n          <mesh name="sensor_mesh" builtin="sphere" params="0"/>\n        </asset>\n        <worldbody>\n          <body name="sensor_body" pos="0 0 1">\n            <freejoint/>\n            <geom name="sensor_geom" type="mesh" mesh="sensor_mesh"/>\n          </body>\n          <body>\n            <geom type="box" size=".7 .7 .3"/>\n          </body>\n        </worldbody>\n        <sensor>\n          <tactile geom="sensor_geom" mesh="sensor_mesh"/>\n        </sensor>\n        <keyframe>\n          <key qpos="0 0 1 1 0 0 0"/>\n        </keyframe>\n      </mujoco>\n      ', keyframe=0)
        ek.memset_zero(d.sensordata)
        mjw.sensor_acc(m, d)
        warp_sensordata = d.sensordata.numpy()[0]
        _assert_eq(warp_sensordata, mjd.sensordata, 'tactile_sensordata')
        self.assertTrue(warp_sensordata.any(), 'Warp sensordata should not be all zeros')
if __name__ == '__main__':
    absltest.main()
