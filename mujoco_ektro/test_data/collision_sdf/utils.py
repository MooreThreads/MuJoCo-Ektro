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

"""Utility functions for SDF collision handling."""

import enum
from typing import Dict

import mujoco
import ektro as ek

from mujoco_ektro._src.types import vec_pluginattr
from mujoco_ektro.test_data.collision_sdf.bolt import bolt
from mujoco_ektro.test_data.collision_sdf.bolt import bolt_sdf_grad
from mujoco_ektro.test_data.collision_sdf.gear import gear
from mujoco_ektro.test_data.collision_sdf.gear import gear_sdf_grad
from mujoco_ektro.test_data.collision_sdf.nut import nut
from mujoco_ektro.test_data.collision_sdf.nut import nut_sdf_grad
from mujoco_ektro.test_data.collision_sdf.torus import torus
from mujoco_ektro.test_data.collision_sdf.torus import torus_sdf_grad


class SDFType(enum.Enum):
  """Enum for SDF types."""

  NUT = "NUT"
  BOLT = "BOLT"
  TORUS = "TORUS"
  GEAR = "GEAR"


def register_sdf_plugins(api) -> Dict[str, int]:
  xml = """<mujoco>
        <extension>
        <plugin plugin="mujoco.sdf.nut"><instance name="n"/></plugin>
        <plugin plugin="mujoco.sdf.bolt"><instance name="b"/></plugin>
        <plugin plugin="mujoco.sdf.torus"><instance name="t"/></plugin>
        <plugin plugin="mujoco.sdf.gear"><instance name="g"/></plugin>
        </extension>
        <asset>
        <mesh name="nm"><plugin instance="n"/></mesh>
        <mesh name="bm"><plugin instance="b"/></mesh>
        <mesh name="tm"><plugin instance="t"/></mesh>
        <mesh name="gm"><plugin instance="g"/></mesh>
        </asset>
        <worldbody>
        <body><geom type="sdf" name="ng" mesh="nm"><plugin instance="n"/></geom></body>
        <body><geom type="sdf" name="bg" mesh="bm"><plugin instance="b"/></geom></body>
        <body><geom type="sdf" name="tg" mesh="tm"><plugin instance="t"/></geom></body>
        <body><geom type="sdf" name="gg" mesh="gm"><plugin instance="g"/></geom></body>
        </worldbody>
        </mujoco>"""

  try:
    m = mujoco.MjModel.from_xml_string(xml)
  except Exception as e:
    raise ValueError(f"Failed to create MuJoCo model from XML: {e}")

  sdf_types = {}

  for i in range(m.ngeom):
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i)
    if name == "ng":
      sdf_types[SDFType.NUT] = int(m.plugin[i])
    elif name == "bg":
      sdf_types[SDFType.BOLT] = int(m.plugin[i])
    elif name == "tg":
      sdf_types[SDFType.TORUS] = int(m.plugin[i])

    elif name == "gg":
      sdf_types[SDFType.GEAR] = int(m.plugin[i])

  sdf_nut = int(sdf_types[SDFType.NUT])
  sdf_bolt = int(sdf_types[SDFType.BOLT])
  sdf_torus = int(sdf_types[SDFType.TORUS])
  sdf_gear = int(sdf_types[SDFType.GEAR])

  @ek.func
  def user_sdf(p: ek.vec3, attr: vec_pluginattr, sdf_type: int) -> float:
    result = 0.0
    if sdf_type == ek.static(sdf_nut):
      result = nut(p, attr)
    elif sdf_type == ek.static(sdf_bolt):
      result = bolt(p, attr)
    elif sdf_type == ek.static(sdf_torus):
      result = torus(p, attr)
    elif sdf_type == ek.static(sdf_gear):
      result = gear(p, attr)
    return result

  @ek.func
  def user_sdf_grad(p: ek.vec3, attr: vec_pluginattr, sdf_type: int) -> ek.vec3:
    if sdf_type == ek.static(sdf_nut):
      return nut_sdf_grad(p, attr)
    elif sdf_type == ek.static(sdf_bolt):
      return bolt_sdf_grad(p, attr)
    elif sdf_type == ek.static(sdf_torus):
      return torus_sdf_grad(p, attr)
    elif sdf_type == ek.static(sdf_gear):
      return gear_sdf_grad(p, attr)
    return ek.vec3()

  api._src.collision_sdf.user_sdf = user_sdf
  api._src.collision_sdf.user_sdf_grad = user_sdf_grad

  return sdf_types
