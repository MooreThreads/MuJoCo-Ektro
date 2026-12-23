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
def Fract(x: float) -> float:
  return x - ek.math.floor(x)


@ek.func
def Subtraction(a: float, b: float) -> float:
  return ek.math.max(a, -b)


@ek.func
def Union(a: float, b: float) -> float:
  return ek.math.min(a, b)


@ek.func
def Intersection(a: float, b: float) -> float:
  return ek.math.max(a, b)


@ek.func
def nut(p: ek.vec3, attr: vec_pluginattr) -> float:
  screw = 12.0
  radius2 = ek.math.sqrt(p[0] * p[0] + p[1] * p[1]) - attr[0]
  sqrt12 = ek.math.sqrt(2.0) / 2.0
  azimuth = ek.math.atan2(p[1], p[0])
  triangle = ek.math.abs(Fract(p[2] * screw - azimuth / (3.141592653589793 * 2.0)) - 0.5)
  thread2 = (radius2 - triangle / screw) * sqrt12
  cone2 = (p[2] - radius2) * sqrt12
  hole = Subtraction(thread2, cone2 + 0.5 * sqrt12)
  hole = Union(hole, -cone2 - 0.05 * sqrt12)
  k = 6.0 / 3.141592653589793 / 2.0
  angle = -ek.math.floor((ek.math.atan2(p[1], p[0])) * k + 0.5) / k
  s0 = ek.math.sin(angle)
  s1 = ek.math.sin(angle + 3.141592653589793 * 0.5)
  res0 = s1 * p[0] - s0 * p[1]
  res1 = s0 * p[0] + s1 * p[1]
  point3D0 = res0
  point3D2 = p[2]
  head = point3D0 - 0.5
  head = Intersection(head, ek.math.abs(point3D2 + 0.25) - 0.25)
  head = Intersection(head, (point3D2 + radius2 - 0.22) * sqrt12)
  return Subtraction(head, hole)


@ek.func
def nut_sdf_grad(p: ek.vec3, attr: vec_pluginattr) -> ek.vec3:
  grad = ek.vec3()
  eps = 1e-6
  f_original = nut(p, attr)
  x_plus = ek.vec3(p[0] + eps, p[1], p[2])
  f_plus = nut(x_plus, attr)
  grad[0] = (f_plus - f_original) / eps

  x_plus = ek.vec3(p[0], p[1] + eps, p[2])
  f_plus = nut(x_plus, attr)
  grad[1] = (f_plus - f_original) / eps

  x_plus = ek.vec3(p[0], p[1], p[2] + eps)
  f_plus = nut(x_plus, attr)
  grad[2] = (f_plus - f_original) / eps
  return grad
