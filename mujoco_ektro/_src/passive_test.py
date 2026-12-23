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
"""Tests for passive force functions."""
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
from mujoco_ektro import test_data
_TOLERANCE = 5e-05

def _assert_eq(a, b, name):
    tol = _TOLERANCE * 10
    err_msg = f'mismatch: {name}'
    np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)

class PassiveTest(parameterized.TestCase):

    @parameterized.product(spring=(0, DisableBit.SPRING), damper=(0, DisableBit.DAMPER), gravity=(0, DisableBit.GRAVITY))
    def test_passive(self, spring, damper, gravity):
        """Tests passive."""
        (_, mjd, m, d) = test_data.fixture('pendula.xml', qvel_noise=0.01, ctrl_noise=0.1, qfrc_noise=0.1, xfrc_noise=0.1, overrides={'opt.disableflags': DisableBit.CONTACT | spring | damper | gravity})
        for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_gravcomp, d.qfrc_passive):
            ek.memset_zero(arr)
        mjw.passive(m, d)
        _assert_eq(d.qfrc_spring.numpy()[0], mjd.qfrc_spring, 'qfrc_spring')
        _assert_eq(d.qfrc_damper.numpy()[0], mjd.qfrc_damper, 'qfrc_damper')
        _assert_eq(d.qfrc_gravcomp.numpy()[0], mjd.qfrc_gravcomp, 'qfrc_gravcomp')
        _assert_eq(d.qfrc_passive.numpy()[0], mjd.qfrc_passive, 'qfrc_passive')

    @parameterized.parameters((1, 0, 0, 0, 0), (0, 1, 0, 0, 0), (0, 0, 1, 0, 0), (0, 0, 0, 1, 0), (0, 0, 0, 0, 1), (1, 1, 1, 1, 1))
    def test_fluid(self, density, viscosity, wind0, wind1, wind2):
        """Tests fluid model."""
        (_, mjd, m, d) = test_data.fixture(xml=f'\n      <mujoco>\n        <option density="{density}" viscosity="{viscosity}" wind="{wind0} {wind1} {wind2}"/>\n        <worldbody>\n          <body>\n            <geom type="box" size=".1 .1 .1"/>\n            <freejoint/>\n          </body>\n        </worldbody>\n        <keyframe>\n          <key qvel="1 1 1 1 1 1"/>\n        </keyframe>\n      </mujoco>\n    ', keyframe=0)
        for arr in (d.qfrc_passive, d.qfrc_fluid):
            ek.memset_zero(arr)
        mjw.passive(m, d)
        _assert_eq(d.qfrc_passive.numpy()[0], mjd.qfrc_passive, 'qfrc_passive')
        _assert_eq(d.qfrc_fluid.numpy()[0], mjd.qfrc_fluid, 'qfrc_fluid')

    def test_ellipsoid_fluid(self):
        (mjm, mjd, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <option density="1.3" viscosity="0.07" wind="0.1 0.2 -0.05"/>\n        <worldbody>\n          <body>\n            <geom type="sphere" size="0.1 0.3 0.005" fluidshape="ellipsoid"/>\n            <freejoint/>\n          </body>\n        </worldbody>\n        <keyframe>\n          <key qvel="0.7 -0.3 0.4 -0.6 0.8 -0.2"/>\n        </keyframe>\n      </mujoco>\n      ', keyframe=0)
        max_err = 0.0
        for _ in range(25):
            mjw.step(m, d)
            mujoco.mj_step(mjm, mjd)
            warp_force = d.qfrc_fluid.numpy()[0]
            mj_force = mjd.qfrc_fluid
            diff = np.abs(warp_force - mj_force)
            max_err = max(max_err, float(np.max(diff)))
        self.assertLess(max_err, 0.0005)

    def test_fluid_zero_mass_body(self):
        """Tests fluid forces for zero mass body."""
        (_, mjd, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <option density="1.2" viscosity="0.1"/>\n        <worldbody>\n          <geom name="floor" type="plane" size="10 10 0.1"/>\n          <!-- empty body with freejoint but child has the mass -->\n          <body name="empty_root" pos="0 0 0.5">\n            <freejoint/>\n            <body name="child" pos="0.1 0 0">\n              <geom type="sphere" size="0.1" mass="1"/>\n            </body>\n          </body>\n        </worldbody>\n      </mujoco>\n    ')
        for arr in (d.qfrc_fluid, d.qfrc_passive):
            array_fill(arr, float('inf'))
        mjw.passive(m, d)
        _assert_eq(d.qfrc_fluid.numpy()[0], mjd.qfrc_fluid, 'qfrc_fluid')
        _assert_eq(d.qfrc_passive.numpy()[0], mjd.qfrc_passive, 'qfrc_passive')

    @parameterized.product(jacobian=(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE), gravity=(0, DisableBit.GRAVITY))
    def test_gravcomp(self, jacobian, gravity):
        """Tests gravity compensation."""
        (_, mjd, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <option gravity="1 2 3">\n          <flag contact="disable"/>\n        </option>\n        <worldbody>\n          <body gravcomp="1">\n            <geom type="sphere" size=".1" pos="1 0 0"/>\n            <joint name="joint0" type="hinge" axis="0 1 0" actuatorgravcomp="true"/>\n          </body>\n          <body gravcomp="1">\n            <geom type="sphere" size=".1"/>\n            <joint name="joint1" type="hinge" axis="1 0 0"/>\n            <joint type="hinge" axis="0 1 0"/>\n            <joint type="hinge" axis="0 0 1"/>\n          </body>\n          <body gravcomp="1">\n            <geom type="sphere" size=".1"/>\n            <joint type="hinge" axis="0 1 0"/>\n          </body>\n          <body gravcomp="0">\n            <geom type="sphere" size=".1"/>\n            <joint type="hinge" axis="0 1 0"/>\n          </body>\n        </worldbody>\n        <actuator>\n          <motor joint="joint0"/>\n          <motor joint="joint1"/>\n        </actuator>\n      </mujoco>\n    ', overrides={'opt.disableflags': DisableBit.CONTACT | gravity, 'opt.jacobian': jacobian})
        for arr in (d.qfrc_passive, d.qfrc_gravcomp, d.qfrc_actuator):
            ek.memset_zero(arr)
        mjw.passive(m, d)
        mjw.fwd_actuation(m, d)
        _assert_eq(d.qfrc_passive.numpy()[0], mjd.qfrc_passive, 'qfrc_passive')
        _assert_eq(d.qfrc_gravcomp.numpy()[0], mjd.qfrc_gravcomp, 'qfrc_gravcomp')
        _assert_eq(d.qfrc_actuator.numpy()[0], mjd.qfrc_actuator, 'qfrc_actuator')

    def test_polynomial_stiffness(self):
        """Tests polynomial stiffness."""
        xml = '\n    <mujoco model="Polynomial Stiffness">\n      <default>\n        <geom condim="3"/>\n        <site rgba="0 .8 0 .5" size=".03"/>\n        <tendon width=".01" rgba=".9 .9 .9 1" springlength="0 .3"/>\n        <default class="box">\n          <geom type="box" size=".2 .2 .2" mass="5"/>\n        </default>\n      </default>\n      <worldbody>\n        <geom type="plane" size="3 3 .01"/>\n        <light directional="true" diffuse=".4 .4 .4" specular="0 0 0" pos="0 0 5" dir="0 0 -1" castshadow="false"/>\n        <site name="anchor_linear"    pos="-1.5 0 2"/>\n        <site name="anchor_quadratic" pos="-.5  0 2"/>\n        <site name="anchor_cubic"     pos=".5   0 2"/>\n        <site name="anchor_combi"     pos="1.5  0 2"/>\n        <body name="linear" pos="-1.5 0 1.5">\n          <freejoint/>\n          <geom class="box" rgba=".2 .6 1 1"/>\n          <site name="hook_linear" pos="0 0 .2"/>\n        </body>\n        <body name="quadratic" pos="-.5 0 1.5">\n          <freejoint/>\n          <geom class="box" rgba="1 .4 .1 1"/>\n          <site name="hook_quadratic" pos="0 0 .2"/>\n        </body>\n        <body name="cubic" pos=".5 0 1.5">\n          <freejoint/>\n          <geom class="box" rgba=".2 .8 .2 1"/>\n          <site name="hook_cubic" pos="0 0 .2"/>\n        </body>\n        <body name="combi" pos="1.5 0 1.5">\n          <freejoint/>\n          <geom class="box" rgba=".8 .2 .8 1"/>\n          <site name="hook_combi" pos="0 0 .2"/>\n        </body>\n      </worldbody>\n      <tendon>\n        <spatial name="linear" stiffness="100">\n          <site site="anchor_linear"/>\n          <site site="hook_linear"/>\n        </spatial>\n        <spatial name="quadratic" stiffness="0 200">\n          <site site="anchor_quadratic"/>\n          <site site="hook_quadratic"/>\n        </spatial>\n        <spatial name="cubic" stiffness="0 0 300">\n          <site site="anchor_cubic"/>\n          <site site="hook_cubic"/>\n        </spatial>\n        <spatial name="combination" stiffness="100 -400 400">\n          <site site="anchor_combi"/>\n          <site site="hook_combi"/>\n        </spatial>\n      </tendon>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_passive):
            array_fill(arr, float('inf'))
        mjw.passive(m, d)
        _assert_eq(d.qfrc_spring.numpy()[0], mjd.qfrc_spring, 'qfrc_spring')
        _assert_eq(d.qfrc_damper.numpy()[0], mjd.qfrc_damper, 'qfrc_damper')
        _assert_eq(d.qfrc_passive.numpy()[0], mjd.qfrc_passive, 'qfrc_passive')

    def test_polynomial_stiffness_joint(self):
        """Tests polynomial stiffness for joints."""
        xml = '\n    <mujoco>\n      <worldbody>\n        <body>\n          <joint type="slide" stiffness="2 3 4"/>\n          <geom size="1" mass="1"/>\n        </body>\n      </worldbody>\n      <keyframe>\n        <key qpos="0.5"/>\n      </keyframe>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml, keyframe=0)
        array_fill(d.qfrc_spring, float('inf'))
        mjw.passive(m, d)
        _assert_eq(d.qfrc_spring.numpy()[0], mjd.qfrc_spring, 'qfrc_spring')

    def test_polynomial_damping_joint(self):
        """Tests polynomial damping for joints."""
        xml = '\n    <mujoco>\n      <worldbody>\n        <body>\n          <joint type="slide" damping="2 3 4"/>\n          <geom size="1" mass="1"/>\n        </body>\n      </worldbody>\n      <keyframe>\n        <key qvel="0.5"/>\n      </keyframe>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml, keyframe=0)
        ek.memset_zero(d.qfrc_damper)
        mjw.passive(m, d)
        _assert_eq(d.qfrc_damper.numpy()[0], mjd.qfrc_damper, 'qfrc_damper')

    def test_polynomial_stiffness_fixed_tendon(self):
        """Tests polynomial stiffness for fixed tendons."""
        xml = '\n    <mujoco>\n      <worldbody>\n        <body>\n          <joint type="slide" name="j"/>\n          <geom size="1" mass="1"/>\n        </body>\n      </worldbody>\n      <tendon>\n        <fixed stiffness="10 5 1">\n          <joint joint="j" coef="1"/>\n        </fixed>\n      </tendon>\n      <keyframe>\n        <key qpos="2"/>\n      </keyframe>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml, keyframe=0)
        array_fill(d.qfrc_spring, float('inf'))
        mjw.passive(m, d)
        _assert_eq(d.qfrc_spring.numpy()[0], mjd.qfrc_spring, 'qfrc_spring')

    def test_polynomial_damping_tendon(self):
        """Tests polynomial damping for tendons."""
        xml = '\n    <mujoco>\n      <worldbody>\n        <body>\n          <joint type="slide" name="j"/>\n          <geom size="1" mass="1"/>\n        </body>\n      </worldbody>\n      <tendon>\n        <fixed damping="10 5 1">\n          <joint joint="j" coef="1"/>\n        </fixed>\n      </tendon>\n      <keyframe>\n        <key qvel="2"/>\n      </keyframe>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml, keyframe=0)
        array_fill(d.qfrc_damper, float('inf'))
        mjw.passive(m, d)
        _assert_eq(d.qfrc_damper.numpy()[0], mjd.qfrc_damper, 'qfrc_damper')

    def test_polynomial_stiffness_energy(self):
        """Tests energy conservation with polynomial stiffness."""
        xml = '\n    <mujoco>\n      <option timestep="0.0001">\n        <flag energy="enable"/>\n      </option>\n      <worldbody>\n        <body>\n          <joint type="slide" stiffness="10 5 1"/>\n          <geom size="1" mass="1"/>\n        </body>\n      </worldbody>\n      <keyframe>\n        <key qpos="2"/>\n      </keyframe>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml, keyframe=0)
        array_fill(d.energy, float('inf'))
        mjw.forward(m, d)
        e0 = d.energy.numpy()[0]
        total_energy = e0[0] + e0[1]
        for _ in range(10):
            mjw.step(m, d)
            e = d.energy.numpy()[0]
            self.assertAlmostEqual(e[0] + e[1], total_energy, delta=0.005)
    def test_thin_ellipsoid_fluid(self):
        """Verify that thin ellipsoid geoms do not diverge due to underflow in proj_denom."""
        mjm, mjd, m, d = test_data.fixture(
            xml='''
      <mujoco>
        <option gravity="0 0 0" density="1000" viscosity="0.0013"/>
        <worldbody>
          <body>
            <freejoint/>
            <geom type="ellipsoid" size="0.0035 0.0005 0.03" mass="1" fluidshape="ellipsoid" fluidcoef="0.4 7.79 2.81 3.84 0.27"/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="2.0 1.0 0.5 0.0 0.0 0.0"/>
        </keyframe>
      </mujoco>
      ''',
            keyframe=0,
        )

        ek.memset_zero(d.qfrc_fluid)
        mjw.forward(m, d)
        np.testing.assert_allclose(d.qfrc_fluid.numpy()[0], mjd.qfrc_fluid, atol=5e-4, rtol=5e-4)
if __name__ == '__main__':
    absltest.main()
