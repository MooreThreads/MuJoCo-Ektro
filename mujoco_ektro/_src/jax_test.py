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

import os

import ektro as ek
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_ektro as mjw
from mujoco_ektro import test_data


class JAXTest(parameterized.TestCase):
    """Tests the optional Ektro/JAX integration surface."""

    @parameterized.product(xml=("pendula.xml", "humanoid/humanoid.xml"), graph_conditional=(True, False))
    def test_jax(self, xml, graph_conditional):
        os.environ["XLA_FLAGS"] = "--xla_gpu_graph_min_graph_size=1"
        os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
        try:
            import jax  # pylint: disable=import-outside-toplevel
        except ImportError:
            self.skipTest("JAX not installed")

        from jax import numpy as jp  # pylint: disable=import-outside-toplevel

        if not hasattr(ek, "jax_callable"):
            self.skipTest("Ektro JAX bridge is not available")

        if jax.default_backend() != "gpu":
            self.skipTest("JAX default backend is not GPU")

        NWORLDS = 2
        NCONTACTS = 16
        UNROLL_LENGTH = 1
        mjm, mjd, _, _ = test_data.fixture(
            xml,
            qvel_noise=0.01,
            ctrl_noise=0.1,
            overrides={"opt.iterations": 1, "opt.ls_iterations": 4},
        )
        m = mjw.put_model(mjm)
        m.opt.graph_conditional = graph_conditional
        d = mjw.put_data(mjm, mjd, nworld=NWORLDS, nconmax=NCONTACTS, njmax=4 * NCONTACTS)

        def warp_step(
            qpos_in: ek.array2d[ek.float32],
            qvel_in: ek.array2d[ek.float32],
            qpos_out: ek.array2d[ek.float32],
            qvel_out: ek.array2d[ek.float32],
        ):
            ek.copy(d.qpos, qpos_in)
            ek.copy(d.qvel, qvel_in)
            mjw.step(m, d)
            ek.copy(qpos_out, d.qpos)
            ek.copy(qvel_out, d.qvel)

        def unroll(qpos, qvel):
            def step(carry, _):
                qpos, qvel = carry
                qpos, qvel = warp_step_fn(qpos, qvel)
                return (qpos, qvel), None

            (qpos, qvel), _ = jax.lax.scan(step, (qpos, qvel), length=UNROLL_LENGTH)
            return qpos, qvel

        # Ektro currently has no public JAX FFI bridge.  Keep the reference
        # function structure above so the test remains a one-to-one port when
        # that backend contract becomes available.
        del jp, warp_step, unroll
        self.skipTest("Ektro JAX bridge requires a backend-specific integration contract")


if __name__ == "__main__":
    absltest.main()
