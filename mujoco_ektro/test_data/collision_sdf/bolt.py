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
def bolt(p: ek.vec3, attr: vec_pluginattr) -> float:
  screw = 12.0
  radius = ek.math.sqrt(p[0] * p[0] + p[1] * p[1]) - attr[0]
  sqrt12 = ek.math.sqrt(2.0) / 2.0

  azimuth = ek.math.atan2(p[1], p[0])
  triangle = ek.math.abs(Fract(p[2] * screw - azimuth / 3.141592653589793 / 2.0) - 0.5)
  thread = (radius - triangle / screw) * sqrt12

  bolt_val = Subtraction(thread, 0.5 - ek.math.abs(p[2] + 0.5))
  cone = (p[2] - radius) * sqrt12

  bolt_val = Subtraction(bolt_val, cone + 1.0 * sqrt12)

  point2D = ek.vec2(p[0], p[1])
  k = 6.0 / 3.141592653589793 / 2.0
  angle = -ek.math.floor((ek.math.atan2(point2D[1], point2D[0])) * k + 0.5) / k
  s = ek.vec2(ek.math.sin(angle), ek.math.sin(angle + 3.141592653589793 * 0.5))

  res = ek.vec2(s[1] * point2D[0] - s[0] * point2D[1], s[0] * point2D[0] + s[1] * point2D[1])
  point3D = ek.vec3(res[0], res[1], p[2])
  head = point3D[0] - 0.5

  head = Intersection(head, ek.math.abs(point3D[2] + 0.25) - 0.25)
  head = Intersection(head, (point3D[2] + radius - 0.22) * sqrt12)

  return Union(bolt_val, head)


@ek.func
def bolt_sdf_grad(p: ek.vec3, attr: vec_pluginattr) -> ek.vec3:
  grad = ek.vec3()
  eps = 1e-6
  f_original = bolt(p, attr)
  x_plus = ek.vec3(p[0] + eps, p[1], p[2])
  f_plus = bolt(x_plus, attr)
  grad[0] = (f_plus - f_original) / eps

  x_plus = ek.vec3(p[0], p[1] + eps, p[2])
  f_plus = bolt(x_plus, attr)
  grad[1] = (f_plus - f_original) / eps

  x_plus = ek.vec3(p[0], p[1], p[2] + eps)
  f_plus = bolt(x_plus, attr)
  grad[2] = (f_plus - f_original) / eps
  return grad
