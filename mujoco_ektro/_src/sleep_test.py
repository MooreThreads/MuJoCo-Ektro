# Copyright 2026 The Newton Developers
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
"""Tests for sleep and wake features."""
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
from mujoco_ektro._src import forward
from mujoco_ektro._src import io
from mujoco_ektro._src import sleep
from mujoco_ektro._src.sleep import _wake_tree as sleep_wake_tree
from mujoco_ektro._src import types
from mujoco_ektro._src.types import SleepState
None

class SleepTest(parameterized.TestCase):

    def setUp(self):
        super().setUp()
        io.ENABLE_ISLANDS = True

    def tearDown(self):
        io.ENABLE_ISLANDS = False
        super().tearDown()

    @parameterized.parameters(1, 2)
    def test_sleep_initiation(self, nworld):
        """Verify that a stationary body on a flat plane goes to sleep."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <option sleep_tolerance="0.01">\n          <flag sleep="enable" island="enable"/>\n        </option>\n        <worldbody>\n          <geom type="plane" size="10 10 .1"/>\n          <body name="box" pos="0 0 0.1">\n            <joint type="free"/>\n            <geom type="box" size=".1 .1 .1" mass="1.0"/>\n          </body>\n        </worldbody>\n      </mujoco>\n      ', nworld=nworld)
        qpos = d.qpos.numpy()
        for w in range(nworld):
            qpos[w, 2] = 0.1
        d.qpos = ek.array(qpos, dtype=float, device=device())
        for _ in range(15):
            mjw.step(m, d)
        tree_asleep = d.tree_asleep.numpy()
        tree_awake = d.tree_awake.numpy()
        body_awake = d.body_awake.numpy()
        for w in range(nworld):
            self.assertEqual(tree_asleep[w, 0], 0, f'Expected self-cycle (0) for tree 0 in world {w}, got {tree_asleep[w, 0]}')
            self.assertEqual(tree_awake[w, 0], 0, f'Tree in world {w} should be asleep')
            self.assertEqual(body_awake[w, 1], SleepState.ASLEEP, f'Body in world {w} should be asleep')
            qvel = d.qvel.numpy()[w]
            qacc = d.qacc.numpy()[w]
            self.assertTrue((qvel == 0.0).all(), f'World {w} qvel not zeroed')
            self.assertTrue((qacc == 0.0).all(), f'World {w} qacc not zeroed')

    @parameterized.parameters(1, 2)
    def test_collision_waking(self, nworld):
        """Verify that a moving body colliding with a sleeping body wakes it up."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <option>\n          <flag sleep="enable" island="enable"/>\n        </option>\n        <worldbody>\n          <geom type="plane" size="10 10 .1"/>\n          <body name="target" pos="0 0 0.1">\n            <joint type="free"/>\n            <geom type="sphere" size=".1" mass="1.0"/>\n          </body>\n          <body name="bullet" pos="-0.3 0 0.1">\n            <joint type="free"/>\n            <geom type="sphere" size=".1" mass="1.0"/>\n          </body>\n        </worldbody>\n      </mujoco>\n      ', nworld=nworld)
        qvel = d.qvel.numpy()
        for w in range(nworld):
            qvel[w, 6] = 20.0
        d.qvel = ek.array(qvel, dtype=float, device=device())
        tree_asleep = d.tree_asleep.numpy()
        for w in range(nworld):
            tree_asleep[w, 0] = 0
        d.tree_asleep = ek.array(tree_asleep, dtype=int, device=device())
        sleep.update_sleep(m, d)
        for w in range(nworld):
            self.assertEqual(d.tree_awake.numpy()[w, 0], 0, f'Target tree in world {w} should start asleep')
        for _ in range(5):
            mjw.step(m, d)
        for w in range(nworld):
            self.assertEqual(d.tree_awake.numpy()[w, 0], 1, f'Target tree in world {w} should have woken up upon contact')
            self.assertLess(d.tree_asleep.numpy()[w, 0], 0, f'Target tree_asleep in world {w} should be negative (awake)')

    @parameterized.parameters(1, 2)
    def test_tendon_waking(self, nworld):
        """Verify that pulling an awake body wakes up a connected sleeping body through a tendon."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <option>\n          <flag sleep="enable" island="enable"/>\n        </option>\n        <worldbody>\n          <body name="b1" pos="0 0 0.5">\n            <joint name="j1" type="slide" axis="0 0 1"/>\n            <geom type="sphere" size=".1"/>\n          </body>\n          <body name="b2" pos="1 0 0.5">\n            <joint name="j2" type="slide" axis="0 0 1"/>\n            <geom type="sphere" size=".1"/>\n          </body>\n        </worldbody>\n        <tendon>\n          <fixed name="ten" limited="true" range="0 0.9">\n            <joint joint="j1" coef="1.0"/>\n            <joint joint="j2" coef="-1.0"/>\n          </fixed>\n        </tendon>\n      </mujoco>\n      ', nworld=nworld)
        tree_asleep = d.tree_asleep.numpy()
        for w in range(nworld):
            tree_asleep[w, 1] = 1
        d.tree_asleep = ek.array(tree_asleep, dtype=int, device=device())
        sleep.update_sleep(m, d)
        qvel = d.qvel.numpy()
        for w in range(nworld):
            qvel[w, 0] = -5.0
        d.qvel = ek.array(qvel, dtype=float, device=device())
        mjw.step(m, d)
        mjw.step(m, d)
        for w in range(nworld):
            self.assertEqual(d.tree_awake.numpy()[w, 1], 1, f'b2 in world {w} should have woken up due to tendon constraint')

    @parameterized.parameters(1, 2)
    def test_equality_waking(self, nworld):
        """Verify that moving an awake body wakes up a connected sleeping body (weld equality)."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <option>\n          <flag sleep="enable" island="enable"/>\n        </option>\n        <worldbody>\n          <body name="b1" pos="0 0 0.5">\n            <joint type="free"/>\n            <geom type="sphere" size=".1"/>\n          </body>\n          <body name="b2" pos="1 0 0.5">\n            <joint type="free"/>\n            <geom type="sphere" size=".1"/>\n          </body>\n        </worldbody>\n        <equality>\n          <weld body1="b1" body2="b2"/>\n        </equality>\n      </mujoco>\n      ', nworld=nworld)
        tree_asleep = d.tree_asleep.numpy()
        for w in range(nworld):
            tree_asleep[w, 1] = 1
        d.tree_asleep = ek.array(tree_asleep, dtype=int, device=device())
        sleep.update_sleep(m, d)
        qvel = d.qvel.numpy()
        for w in range(nworld):
            qvel[w, 0] = 2.0
        d.qvel = ek.array(qvel, dtype=float, device=device())
        mjw.step(m, d)
        for w in range(nworld):
            self.assertEqual(d.tree_awake.numpy()[w, 1], 1, f'b2 in world {w} should have woken up due to weld constraint')

    @parameterized.parameters(1, 2)
    def test_waking_unaffected_by_sleeping(self, nworld):
        """Verify that sleeping trees do not affect the physical rollout trajectories of awake trees."""
        xml = '\n    <mujoco>\n      <option sleep_tolerance="0.01">\n        <flag sleep="enable" island="enable"/>\n      </option>\n      <worldbody>\n        <geom type="plane" size="10 10 .1"/>\n        <body name="b1" pos="0 0 0.1">\n          <joint type="free"/>\n          <geom type="box" size=".1 .1 .1" mass="1.0"/>\n        </body>\n        <body name="b2" pos="1 0 0.5">\n          <joint type="free"/>\n          <geom type="box" size=".1 .1 .1" mass="1.0"/>\n        </body>\n      </worldbody>\n    </mujoco>\n    '
        (_, _, m_sleep, d_sleep) = test_data.fixture(xml=xml, nworld=nworld)
        qpos_sleep = d_sleep.qpos.numpy()
        for w in range(nworld):
            qpos_sleep[w, 2] = 0.1
        d_sleep.qpos = ek.array(qpos_sleep, dtype=float, device=device())
        (_, _, m_nosleep, d_nosleep) = test_data.fixture(xml=xml, nworld=nworld)
        qpos_nosleep = d_nosleep.qpos.numpy()
        for w in range(nworld):
            qpos_nosleep[w, 2] = 0.1
        d_nosleep.qpos = ek.array(qpos_nosleep, dtype=float, device=device())
        for step_idx in range(25):
            mjw.step(m_sleep, d_sleep)
            mjw.step(m_nosleep, d_nosleep)
            qpos_s = d_sleep.qpos.numpy()
            qpos_ns = d_nosleep.qpos.numpy()
            qvel_s = d_sleep.qvel.numpy()
            qvel_ns = d_nosleep.qvel.numpy()
            for w in range(nworld):
                np.testing.assert_allclose(qpos_s[w, 7:14], qpos_ns[w, 7:14], rtol=1e-06, atol=1e-06)
                np.testing.assert_allclose(qvel_s[w, 6:12], qvel_ns[w, 6:12], rtol=1e-06, atol=1e-06)
        for w in range(nworld):
            self.assertEqual(d_sleep.tree_awake.numpy()[w, 0], 0, f'b1 in world {w} should have gone to sleep')

    @parameterized.parameters(1, 2)
    def test_settle_zero_velocity(self, nworld):
        """Verify that a moving body in zero-gravity with damping goes to sleep.

    It must settle and have exactly zero velocity.
    """
        (mjm, mjd, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <option gravity="0 0 0" sleep_tolerance="0.01">\n          <flag sleep="enable" island="enable"/>\n        </option>\n        <worldbody>\n          <body name="box" pos="0 0 0">\n            <joint type="slide" axis="1 0 0" damping="400.0"/>\n            <geom type="box" size=".1 .1 .1" mass="1.0"/>\n          </body>\n        </worldbody>\n      </mujoco>\n      ', nworld=nworld)
        qvel = d.qvel.numpy()
        for w in range(nworld):
            qvel[w, 0] = 5.0
        d.qvel = ek.array(qvel, dtype=float, device=device())
        for _ in range(25):
            mjw.step(m, d)
        for w in range(nworld):
            self.assertEqual(d.tree_awake.numpy()[w, 0], 0, f'Tree in world {w} should have gone to sleep')
            self.assertEqual(d.body_awake.numpy()[w, 1], SleepState.ASLEEP, f'Body in world {w} should have gone to sleep')
            qvel_final = d.qvel.numpy()[w]
            qacc_final = d.qacc.numpy()[w]
            self.assertEqual(qvel_final[0], 0.0, f'World {w} velocity should be exactly zeroed')
            self.assertEqual(qacc_final[0], 0.0, f'World {w} acceleration should be exactly zeroed')

    @parameterized.parameters(1, 2)
    def test_slack_tendon_sleeping(self, nworld):
        """Verify that a slack tendon does not wake connected sleeping bodies."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <option>\n          <flag sleep="enable" island="enable"/>\n        </option>\n        <worldbody>\n          <body name="b1" pos="0 0 0.5">\n            <joint name="j1" type="slide" axis="0 0 1"/>\n            <geom type="sphere" size=".1"/>\n          </body>\n          <body name="b2" pos="1 0 0.5">\n            <joint name="j2" type="slide" axis="0 0 1"/>\n            <geom type="sphere" size=".1"/>\n          </body>\n        </worldbody>\n        <tendon>\n          <fixed name="ten" limited="true" range="0 1.5">\n            <joint joint="j1" coef="1.0"/>\n            <joint joint="j2" coef="-1.0"/>\n          </fixed>\n        </tendon>\n      </mujoco>\n      ', nworld=nworld)
        tree_asleep = d.tree_asleep.numpy()
        for w in range(nworld):
            tree_asleep[w, 1] = 1
        d.tree_asleep = ek.array(tree_asleep, dtype=int, device=device())
        sleep.update_sleep(m, d)
        qvel = d.qvel.numpy()
        for w in range(nworld):
            qvel[w, 0] = 0.1
        d.qvel = ek.array(qvel, dtype=float, device=device())
        mjw.step(m, d)
        for w in range(nworld):
            self.assertEqual(d.tree_awake.numpy()[w, 1], 0, f'b2 in world {w} should remain asleep since tendon is slack')

    @parameterized.parameters(1, 2)
    def test_equality_sleep_stability(self, nworld):
        """Verify that weld-connected bodies stay asleep together without self-waking loop."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <option>\n          <flag sleep="enable" island="enable"/>\n        </option>\n        <worldbody>\n          <body name="b1" pos="0 0 0.5">\n            <joint type="free"/>\n            <geom type="sphere" size=".1"/>\n          </body>\n          <body name="b2" pos="1 0 0.5">\n            <joint type="free"/>\n            <geom type="sphere" size=".1"/>\n          </body>\n        </worldbody>\n        <equality>\n          <weld body1="b1" body2="b2"/>\n        </equality>\n      </mujoco>\n      ', nworld=nworld)
        tree_asleep = d.tree_asleep.numpy()
        for w in range(nworld):
            tree_asleep[w, 0] = 1
            tree_asleep[w, 1] = 0
        d.tree_asleep = ek.array(tree_asleep, dtype=int, device=device())
        sleep.update_sleep(m, d)
        for w in range(nworld):
            self.assertEqual(d.tree_awake.numpy()[w, 0], 0, f'b1 in world {w} should start asleep')
            self.assertEqual(d.tree_awake.numpy()[w, 1], 0, f'b2 in world {w} should start asleep')
        mjw.step(m, d)
        for w in range(nworld):
            self.assertEqual(d.tree_awake.numpy()[w, 0], 0, f'b1 in world {w} should remain asleep after a step')
            self.assertEqual(d.tree_awake.numpy()[w, 1], 0, f'b2 in world {w} should remain asleep after a step')

    def test_mj_wake_tree(self):
        """Direct unit test of cycle-traversal wake_tree function."""

        @ek.kernel
        def _test_wake_tree_kernel(ntree: int, worldid: int, target_tree: int, wakeval: int, tree_asleep_out: ek.array2d[int], woke_count_out: ek.array[int]):
            woke_count_out[0] = sleep_wake_tree(ntree, worldid, target_tree, wakeval, tree_asleep_out)
        k_awake = sleep.K_AWAKE_VAL
        asleep_init = np.array([[k_awake, 2, 1, 3]], dtype=np.int32)
        tree_asleep = ek.array(asleep_init, dtype=int, device=device())
        woke_count = ek.zeros((1,), dtype=int, device=device())
        ek.launch(_test_wake_tree_kernel, dim=1, device=device(), args=[4, 0, 0, k_awake, tree_asleep, woke_count])
        self.assertEqual(woke_count.numpy()[0], 0)
        np.testing.assert_array_equal(tree_asleep.numpy(), asleep_init)
        ek.launch(_test_wake_tree_kernel, dim=1, device=device(), args=[4, 0, 1, k_awake, tree_asleep, woke_count])
        self.assertEqual(woke_count.numpy()[0], 2)
        np.testing.assert_array_equal(tree_asleep.numpy()[0], [k_awake, k_awake, k_awake, 3])
        ek.launch(_test_wake_tree_kernel, dim=1, device=device(), args=[4, 0, 3, k_awake, tree_asleep, woke_count])
        self.assertEqual(woke_count.numpy()[0], 1)
        np.testing.assert_array_equal(tree_asleep.numpy()[0], [k_awake, k_awake, k_awake, k_awake])

    @parameterized.parameters(1, 2)
    def test_multitree_tendon_waking(self, nworld):
        """Verify pulling wakes up multiple connected sleeping bodies through a single tendon."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <option>\n          <flag sleep="enable" island="enable"/>\n        </option>\n        <worldbody>\n          <body name="b1" pos="0 0 0.5">\n            <joint name="j1" type="slide" axis="0 0 1"/>\n            <geom type="sphere" size=".1"/>\n          </body>\n          <body name="b2" pos="1 0 0.5">\n            <joint name="j2" type="slide" axis="0 0 1"/>\n            <geom type="sphere" size=".1"/>\n          </body>\n          <body name="b3" pos="2 0 0.5">\n            <joint name="j3" type="slide" axis="0 0 1"/>\n            <geom type="sphere" size=".1"/>\n          </body>\n        </worldbody>\n        <tendon>\n          <fixed name="ten" limited="true" range="0 0.9">\n            <joint joint="j1" coef="1.0"/>\n            <joint joint="j2" coef="-1.0"/>\n            <joint joint="j3" coef="0.5"/>\n          </fixed>\n        </tendon>\n      </mujoco>\n      ', nworld=nworld)
        tree_asleep = d.tree_asleep.numpy()
        for w in range(nworld):
            tree_asleep[w, 1] = 1
            tree_asleep[w, 2] = 2
        d.tree_asleep = ek.array(tree_asleep, dtype=int, device=device())
        sleep.update_sleep(m, d)
        for w in range(nworld):
            self.assertEqual(d.tree_awake.numpy()[w, 0], 1, 'b1 should start awake')
            self.assertEqual(d.tree_awake.numpy()[w, 1], 0, 'b2 should start asleep')
            self.assertEqual(d.tree_awake.numpy()[w, 2], 0, 'b3 should start asleep')
        qvel = d.qvel.numpy()
        for w in range(nworld):
            qvel[w, 0] = -5.0
        d.qvel = ek.array(qvel, dtype=float, device=device())
        mjw.step(m, d)
        mjw.step(m, d)
        for w in range(nworld):
            self.assertEqual(d.tree_awake.numpy()[w, 1], 1, 'b2 should have woken up due to tendon constraint')
            self.assertEqual(d.tree_awake.numpy()[w, 2], 1, 'b3 should have woken up due to tendon constraint')

    @parameterized.parameters(1, 2)
    def test_tendon_equality_waking(self, nworld):
        """Verify that tendon equality constraint wakes up connected sleeping bodies."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <worldbody>\n          <body name="b1" pos="0 0 0.5">\n            <joint name="j1" type="slide" axis="0 0 1"/>\n            <geom type="sphere" size=".1"/>\n          </body>\n          <body name="b2" pos="0.5 0 0.5">\n            <joint name="j2" type="slide" axis="0 0 1"/>\n            <geom type="sphere" size=".1"/>\n          </body>\n          <body name="b3" pos="1.0 0 0.5">\n            <joint name="j3" type="slide" axis="0 0 1"/>\n            <geom type="sphere" size=".1"/>\n          </body>\n          <body name="b4" pos="1.5 0 0.5">\n            <joint name="j4" type="slide" axis="0 0 1"/>\n            <geom type="sphere" size=".1"/>\n          </body>\n        </worldbody>\n        <tendon>\n          <fixed name="ten1">\n            <joint joint="j1" coef="1.0"/>\n            <joint joint="j2" coef="-1.0"/>\n          </fixed>\n          <fixed name="ten2">\n            <joint joint="j3" coef="1.0"/>\n            <joint joint="j4" coef="-1.0"/>\n          </fixed>\n        </tendon>\n        <equality>\n          <tendon tendon1="ten1" tendon2="ten2" polycoef="0 1 0 0 0"/>\n        </equality>\n      </mujoco>\n      ', nworld=nworld)
        mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
        m.opt.enableflags |= types.EnableBit.SLEEP
        tree_asleep = d.tree_asleep.numpy()
        for w in range(nworld):
            tree_asleep[w, 2] = 2
            tree_asleep[w, 3] = 3
        d.tree_asleep = ek.array(tree_asleep, dtype=int, device=device())
        sleep.update_sleep(m, d)
        for w in range(nworld):
            self.assertEqual(d.tree_awake.numpy()[w, 0], 1, 'b1 should start awake')
            self.assertEqual(d.tree_awake.numpy()[w, 1], 1, 'b2 should start awake')
            self.assertEqual(d.tree_awake.numpy()[w, 2], 0, 'b3 should start asleep')
            self.assertEqual(d.tree_awake.numpy()[w, 3], 0, 'b4 should start asleep')
        qvel = d.qvel.numpy()
        for w in range(nworld):
            qvel[w, 0] = -5.0
        d.qvel = ek.array(qvel, dtype=float, device=device())
        mjw.step(m, d)
        for w in range(nworld):
            self.assertEqual(d.tree_awake.numpy()[w, 2], 1, 'b3 should have woken up due to tendon equality constraint')
            self.assertEqual(d.tree_awake.numpy()[w, 3], 1, 'b4 should have woken up due to tendon equality constraint')

    @parameterized.parameters(1, 2)
    def test_manual_velocity_wake(self, nworld):
        """Verify that manually setting a velocity on a sleeping body wakes it up."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <option sleep_tolerance="0.01">\n          <flag sleep="enable"/>\n        </option>\n        <worldbody>\n          <geom type="plane" size="10 10 .1"/>\n          <body pos="0 0 0.1">\n            <joint type="free"/>\n            <geom type="box" size=".1 .1 .1" mass="1.0"/>\n          </body>\n        </worldbody>\n      </mujoco>\n      ', nworld=nworld)
        tree_asleep = d.tree_asleep.numpy()
        for w in range(nworld):
            tree_asleep[w, 0] = 0
        d.tree_asleep = ek.array(tree_asleep, dtype=int, device=device())
        sleep.update_sleep(m, d)
        for w in range(nworld):
            self.assertEqual(d.tree_awake.numpy()[w, 0], 0, f'Tree 0 in world {w} should start asleep')
        qvel = d.qvel.numpy()
        for w in range(nworld):
            qvel[w, 0] = 0.5
        d.qvel = ek.array(qvel, dtype=float, device=device())
        mjw.step(m, d)
        for w in range(nworld):
            self.assertEqual(d.tree_awake.numpy()[w, 0], 1, f'Tree 0 in world {w} should have woken up because of non-zero velocity')

    @parameterized.parameters(1, 2)
    def test_sleep_rerun_collision(self, nworld):
        """Verify that newly awakened bodies detect collisions in the same step."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <option>\n          <flag sleep="enable" island="enable"/>\n        </option>\n        <worldbody>\n          <geom name="floor" type="plane" size="10 10 .1"/>\n          <body name="box" pos="0 0 0.09">\n            <joint type="free"/>\n            <geom name="box_geom" type="box" size=".1 .1 .1" mass="1.0"/>\n          </body>\n          <body name="sphere" pos="0 0 0.23">\n            <joint type="free"/>\n            <geom name="sphere_geom" type="sphere" size=".05" mass="1.0"/>\n          </body>\n        </worldbody>\n      </mujoco>\n      ', nworld=nworld)
        tree_asleep = d.tree_asleep.numpy()
        for w in range(nworld):
            tree_asleep[w, 0] = 0
        d.tree_asleep = ek.array(tree_asleep, dtype=int, device=device())
        sleep.update_sleep(m, d)
        for w in range(nworld):
            self.assertEqual(d.tree_awake.numpy()[w, 0], 0, f'Box tree in world {w} should start asleep')
            self.assertEqual(d.tree_awake.numpy()[w, 1], 1, f'Sphere tree in world {w} should start awake')
        qvel = d.qvel.numpy()
        for w in range(nworld):
            qvel[w, 8] = -5.0
        d.qvel = ek.array(qvel, dtype=float, device=device())
        mjw.step(m, d)
        for w in range(nworld):
            self.assertEqual(d.tree_awake.numpy()[w, 0], 1, f'Box in world {w} should be awake after collision')
        nacon = d.nacon.numpy()[0]
        self.assertEqual(nacon, 5 * nworld, f'Expected {5 * nworld} active contacts across all worlds, but got {nacon}')

    @parameterized.parameters(1, 2)
    def test_sleep_policy_auto_never(self, nworld):
        """Verify that a tree with SleepPolicy.AUTO_NEVER never sleeps."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <option sleep_tolerance="0.01">\n          <flag sleep="enable"/>\n        </option>\n        <worldbody>\n          <geom type="plane" size="10 10 .1"/>\n          <body pos="0 0 0.1">\n            <joint name="hinge" type="hinge" axis="0 0 1"/>\n            <geom type="box" size=".1 .1 .1" mass="1.0"/>\n          </body>\n        </worldbody>\n        <actuator>\n          <motor joint="hinge"/>\n        </actuator>\n      </mujoco>\n      ', nworld=nworld)
        self.assertEqual(m.tree_sleep_policy.numpy()[0], int(types.SleepPolicy.AUTO_NEVER))
        for _ in range(15):
            mjw.step(m, d)
        for w in range(nworld):
            self.assertEqual(d.tree_awake.numpy()[w, 0], 1, f'Tree in world {w} with AUTO_NEVER policy should remain awake')

    def test_sleep_multi_world_decoupled(self):
        """Verify that sleeping states and cycles are decoupled and independent.

    They must be independent across different worlds.
    """
        (mjm, mjd, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <option sleep_tolerance="0.01">\n          <flag sleep="enable" island="enable"/>\n        </option>\n        <worldbody>\n          <geom type="plane" size="10 10 .1"/>\n          <body name="box" pos="0 0 0.1">\n            <joint type="free"/>\n            <geom type="box" size=".1 .1 .1" mass="1.0"/>\n          </body>\n        </worldbody>\n      </mujoco>\n      ', nworld=2)
        tree_asleep = d.tree_asleep.numpy()
        tree_asleep[1, 0] = 0
        d.tree_asleep = ek.array(tree_asleep, dtype=int, device=device())
        sleep.update_sleep(m, d)
        qvel = d.qvel.numpy()
        qvel[0, 0] = 0.5
        d.qvel = ek.array(qvel, dtype=float, device=device())
        self.assertEqual(d.tree_awake.numpy()[0, 0], 1, 'World 0 should start awake')
        self.assertEqual(d.tree_awake.numpy()[1, 0], 0, 'World 1 should start asleep')
        mjw.step(m, d)
        self.assertEqual(d.tree_awake.numpy()[0, 0], 1, 'World 0 should remain awake')
        self.assertEqual(d.tree_awake.numpy()[1, 0], 0, 'World 1 should remain asleep')

    def test_wake_collision_cross_world(self):
        """Verify that collisions in one world do not wake up islands in another world."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <option>\n          <flag sleep="enable" island="enable"/>\n        </option>\n        <worldbody>\n          <geom name="floor" type="plane" size="10 10 .1"/>\n          <body name="box1" pos="0 0 0.1">\n            <joint type="free"/>\n            <geom name="box1_geom" type="box" size=".1 .1 .1" mass="1.0"/>\n          </body>\n          <body name="box2" pos="1.5 0 0.1">\n            <joint type="free"/>\n            <geom name="box2_geom" type="box" size=".1 .1 .1" mass="1.0"/>\n          </body>\n        </worldbody>\n      </mujoco>\n      ', nworld=2)
        qpos = d.qpos.numpy()
        qpos[0, 0:3] = [0.0, 0.0, 0.1]
        qpos[0, 7:10] = [1.5, 0.0, 0.1]
        qpos[1, 0:3] = [0.0, 0.0, 0.1]
        qpos[1, 7:10] = [0.15, 0.0, 0.1]
        d.qpos = ek.array(qpos, dtype=float, device=device())
        tree_asleep = d.tree_asleep.numpy()
        tree_asleep[0, 0] = -1
        tree_asleep[0, 1] = 1
        tree_asleep[1, 0] = -1
        tree_asleep[1, 1] = 1
        d.tree_asleep = ek.array(tree_asleep, dtype=int, device=device())
        sleep.update_sleep(m, d)
        self.assertEqual(d.tree_awake.numpy()[0, 0], 1, 'World 0 box1 should start awake')
        self.assertEqual(d.tree_awake.numpy()[0, 1], 0, 'World 0 box2 should start asleep')
        self.assertEqual(d.tree_awake.numpy()[1, 0], 1, 'World 1 box1 should start awake')
        self.assertEqual(d.tree_awake.numpy()[1, 1], 0, 'World 1 box2 should start asleep')
        forward.fwd_position(m, d)
        self.assertEqual(d.tree_awake.numpy()[1, 1], 1, 'World 1 box2 should wake up due to collision with box1')
        self.assertEqual(d.tree_awake.numpy()[0, 1], 0, 'World 0 box2 should remain asleep (no collision with box1)')
if __name__ == '__main__':
    absltest.main()
