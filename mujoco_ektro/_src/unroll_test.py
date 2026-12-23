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
"""Unrolls trajectories within a scene and check for some coarse expected final state.

These tests are meant to catch subtle numerical / physics stability regressions.  MuJoCo has many
complex algorithms that interact in surprising ways.  Some physics bugs only arise over long
horizons of hundreds or thousands of physics steps.  These tests ought to catch some of those
regressions.
"""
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
from mujoco_ektro import test_data
from mujoco_ektro._src.io import find_keys
from mujoco_ektro._src.io import make_trajectory

class UnrollTest(parameterized.TestCase):

    @absltest.skipIf(
        not (device_is_gpu() and graph_capture_supported()),
        'Skipping test that requires GPU graph capture.',
    )
    @parameterized.parameters(ConeType.PYRAMIDAL, ConeType.ELLIPTIC)
    def test_aloha_lifts_pot(self, cone):
        """Aloha lifts a pot into the air."""
        (mjm, _, m, d) = test_data.fixture('aloha_pot/scene.xml', keyframe='lift_pot0', overrides={'opt.cone': cone})
        with ek.graph.capture(device=device()) as capture:
            mjw.step(m, d)
        for ctrl in make_trajectory(mjm, find_keys(mjm, 'lift_pot')):
            ek.copy(d.ctrl, ek.array([ctrl.astype(np.float32)], device=device()))
            capture.graph.launch()
        pot = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, 'partnet_100015')
        lid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, 'partnet_100015/link_0')
        self.assertGreater(d.xpos.numpy()[0, pot, 2], 0.069)
        self.assertGreater(d.xpos.numpy()[0, lid, 2], 0.16)
if __name__ == '__main__':
    absltest.main()
