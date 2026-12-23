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

import ektro as ek

from mujoco_ektro._src.types import vec_pluginattr


@ek.func
def torus(p: ek.vec3, attr: vec_pluginattr) -> ek.float32:
  major_radius = attr[0]
  minor_radius = attr[1]

  q = ek.math.sqrt(p[0] * p[0] + p[1] * p[1]) - major_radius
  sdf = ek.math.sqrt(q * q + p[2] * p[2]) - minor_radius
  return sdf


@ek.func
def torus_sdf_grad(p: ek.vec3, attr: vec_pluginattr) -> ek.vec3:
  grad = ek.vec3()
  major_radius = attr[0]
  minor_val = attr[1]

  len_xy = ek.math.sqrt(p[0] * p[0] + p[1] * p[1])
  q = len_xy - major_radius
  len_xy = ek.math.max(len_xy, 1e-8)
  grad_q_x = p[0] / len_xy
  grad_q_y = p[1] / len_xy
  len_qz = ek.math.sqrt(q * q + p[2] * p[2])
  denom = ek.math.max(len_qz, ek.math.max(minor_val, 1e-8))

  grad[0] = q * grad_q_x / denom
  grad[1] = q * grad_q_y / denom
  grad[2] = p[2] / denom

  return grad
