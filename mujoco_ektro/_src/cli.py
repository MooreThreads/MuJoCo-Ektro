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

import inspect
import time
from typing import Callable, Tuple, get_type_hints

import ektro as ek
import mujoco
import numpy as np
from absl import flags
from etils import epath

import mujoco_ektro as mjw
from mujoco_ektro._src import io
from mujoco_ektro._src import warp_util
from mujoco_ektro._src.io import load_trajectory
from mujoco_ektro._src.io import override_model
from mujoco_ektro._src.util_misc import halton


NWORLD = flags.DEFINE_integer("nworld", 8192, "number of parallel rollouts")
NSTEP = flags.DEFINE_integer("nstep", 1000, "number of steps per rollout")
NCONMAX = flags.DEFINE_integer("nconmax", None, "override maximum number of contacts per world")
NJMAX = flags.DEFINE_integer("njmax", None, "override maximum number of constraints per world")
NJMAX_NNZ = flags.DEFINE_integer("njmax_nnz", None, "override maximum number of non-zeros in constraint Jacobian")
NCCDMAX = flags.DEFINE_integer("nccdmax", None, "override maximum number of CCD contacts per world")
OVERRIDE = flags.DEFINE_multi_string("override", [], "Model overrides (notation: foo.bar = baz)", short_name="o")
KEYFRAME = flags.DEFINE_integer("keyframe", 0, "keyframe to initialize simulation")
EVENT_TRACE = flags.DEFINE_bool("event_trace", False, "print an event trace report")
NOISE_STD = flags.DEFINE_float("noise_std", 0.01, "add noise to ctrl signal (standard deviation)")
NOISE_RATE = flags.DEFINE_float("noise_rate", 0.1, "add noise to ctrl signal (noise rate)")
ENABLE_ISLANDS = flags.DEFINE_bool("enable_islands", False, "enable constraint islands solver")
DEVICE = flags.DEFINE_string("device", None, "override the default Ektro device")
REPLAY = flags.DEFINE_string("replay", None, "NPZ file with ctrl sequence to replay")
RENDER_WIDTH = flags.DEFINE_integer("render_width", 64, "render width (pixels)")
RENDER_HEIGHT = flags.DEFINE_integer("render_height", 64, "render height (pixels)")
RENDER_RGB = flags.DEFINE_bool("render_rgb", True, "render RGB image")
RENDER_DEPTH = flags.DEFINE_bool("render_depth", True, "render depth image")
RENDER_TEXTURES = flags.DEFINE_bool("render_textures", True, "use textures")
RENDER_SHADOWS = flags.DEFINE_bool("render_shadows", False, "use shadows")
RENDER_BACKFACE_CULLING = flags.DEFINE_bool("render_backface_culling", True, "enable renderer backface culling")
RENDER_SKYBOX = flags.DEFINE_bool("render_skybox", True, "render skybox texture if available")
@ek.kernel
def _ctrl_noise(
    opt_timestep: ek.array[ek.float32],
    actuator_ctrllimited: ek.array[bool],
    actuator_ctrlrange: ek.array2d[ek.vec2],
    ctrl_in: ek.array2d[ek.float32],
    ctrl_center: ek.array[ek.float32],
    step: int,
    ctrlnoisestd: float,
    ctrlnoiserate: float,
    ctrl_out: ek.array2d[ek.float32],
):
    wid, actid = ek.tid()

    if ctrlnoiserate <= 0.0:
        # A non-positive rate is the CLI's explicit no-noise setting.  Avoid
        # dividing by zero and use the supplied control center directly.
        rate = 0.0
        scale = 0.0
    else:
        rate = ek.math.exp(-opt_timestep[wid % opt_timestep.shape[0]] / ctrlnoiserate)
        scale = ctrlnoisestd * ek.math.sqrt(1.0 - rate * rate)

    midpoint = 0.0
    halfrange = 1.0
    ctrlrange = actuator_ctrlrange[wid % actuator_ctrlrange.shape[0], actid]
    is_limited = actuator_ctrllimited[actid]
    if is_limited:
        midpoint = 0.5 * (ctrlrange[1] + ctrlrange[0])
        halfrange = 0.5 * (ctrlrange[1] - ctrlrange[0])
    if ctrl_center.shape[0] > 0:
        midpoint = ctrl_center[actid]

    ctrl = rate * ctrl_in[wid, actid] + (1.0 - rate) * midpoint
    ctrl += scale * halfrange * (2.0 * halton((step + 1) * (wid + 1), actid + 2) - 1.0)

    if is_limited:
        ctrl = ek.math.clamp(ctrl, ctrlrange[0], ctrlrange[1])

    ctrl_out[wid, actid] = ctrl


def load_model(path: epath.Path) -> mujoco.MjModel:
    """Load a MuJoCo model from a path, handling resources and plugins."""
    if not path.exists():
        resource_path = epath.resource_path("mujoco_ektro") / path
        if not resource_path.exists():
            raise FileNotFoundError(f"file not found: {path}\nalso tried: {resource_path}")
        path = resource_path

    if path.suffix == ".mjb":
        return mujoco.MjModel.from_binary_path(path.as_posix())

    spec = mujoco.MjSpec.from_file(path.as_posix())
    if any(p.plugin_name.startswith("mujoco.sdf") for p in spec.plugins):
        from mujoco_ektro.test_data.collision_sdf.utils import register_sdf_plugins as register_sdf_plugins

        register_sdf_plugins(mjw)

    mjm = spec.compile()

    if OVERRIDE.value:
        override_model(mjm, OVERRIDE.value)

    return mjm


def init_structs(
  fn: Callable[..., None], mjm: mujoco.MjModel
) -> Tuple[mjw.Model, mjw.Data, mjw.RenderContext | None, list[np.ndarray] | None]:
  """Initialize device structs."""
  io.ENABLE_ISLANDS = ENABLE_ISLANDS.value

  mjd = mujoco.MjData(mjm)
  ctrls = None
  if REPLAY.value:
    ctrls = load_trajectory(REPLAY.value, mjm, mjd)
    if flags.FLAGS["nstep"].using_default_value:
      flags.FLAGS.nstep = len(ctrls)
  elif mjm.nkey > 0 and KEYFRAME.value > -1:
    mujoco.mj_resetDataKeyframe(mjm, mjd, KEYFRAME.value)
    ctrls = [mjd.ctrl.copy() for _ in range(NSTEP.value)]

  requested_device = DEVICE.value or ek.auto_backend_device()
  device = requested_device
  m = mjw.put_model(mjm, device=device)
  if OVERRIDE.value:
    override_model(m, OVERRIDE.value)
  d = mjw.put_data(
    mjm,
    mjd,
    nworld=NWORLD.value,
    nconmax=NCONMAX.value,
    njmax=NJMAX.value,
    njmax_nnz=NJMAX_NNZ.value,
    nccdmax=NCCDMAX.value,
    device=device,
  )

  if mjw.RenderContext not in get_type_hints(fn).values() and len(inspect.signature(fn).parameters) != 3:
    return m, d, None, ctrls

  rc = mjw.create_render_context(
    mjm,
    nworld=NWORLD.value,
    cam_res=(RENDER_WIDTH.value, RENDER_HEIGHT.value),
    render_rgb=RENDER_RGB.value,
    render_depth=RENDER_DEPTH.value,
    use_textures=RENDER_TEXTURES.value,
    use_shadows=RENDER_SHADOWS.value,
    enable_backface_culling=RENDER_BACKFACE_CULLING.value,
    render_skybox=RENDER_SKYBOX.value,
    m=m,
    device=device,
  )

  return m, d, rc, ctrls


def unroll(
  fn: Callable[..., None],
  m: mjw.Model,
  d: mjw.Data,
  rc: mjw.RenderContext | None,
  callback: Callable[[int, dict, float], None] | None = None,
  ctrls: list[np.ndarray] | None = None,
) -> dict:
  """Unroll a function on batched Data and return some statistics."""
  if ctrls is not None and len(ctrls) < NSTEP.value:
    raise ValueError(f"ctrl trajectory length {len(ctrls)} is shorter than nstep {NSTEP.value}")

  device = str(d.qpos.device)
  ctrl_buffer = None
  if ctrls is not None and m.nu > 0:
    ctrl_values = np.asarray(ctrls[: NSTEP.value], dtype=np.float32)
    ctrl_buffer = ek.array(ctrl_values, device=device)
  # Mirror the reference harness: capture one step into a graph and replay that
  # graph per step, so the measurement is the engine's replay throughput instead
  # of the host launch pipeline.  Devices without capture keep the eager loop.
  captured = None
  with warp_util.EventTracer(enabled=EVENT_TRACE.value) as tracer:
    jit_beg = time.perf_counter()
    fn(*(m, d) if rc is None else (m, d, rc))
    ek.synchronize(device)
    if ek.is_graph_supported(device):
      with ek.ScopedCapture(device=device) as capture:
        fn(*(m, d) if rc is None else (m, d, rc))
      captured = capture.graph
    jit_end = time.perf_counter()

    for i in range(NSTEP.value):
      if ctrls is not None and m.nu > 0:
        center = ctrl_buffer[i]
        ek.launch(
          _ctrl_noise,
          dim=(d.nworld, m.nu),
          args=[
            m.opt.timestep,
            m.actuator_ctrllimited,
            m.actuator_ctrlrange,
            d.ctrl,
            center,
            i,
            NOISE_STD.value,
            NOISE_RATE.value,
            d.ctrl,
          ],
          device=device,
        )
        ek.synchronize(device)

      run_beg = time.perf_counter()
      if captured is not None:
        ek.capture_launch(captured)
      else:
        fn(*(m, d) if rc is None else (m, d, rc))
      ek.synchronize(device)
      run_end = time.perf_counter()

      if callback:
        callback(i, tracer.trace(), run_end - run_beg)

  return jit_end - jit_beg
