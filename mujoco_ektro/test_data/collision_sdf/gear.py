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
def Subtraction(a: float, b: float) -> float:
  return ek.math.max(a, -b)


@ek.func
def Intersection(a: float, b: float) -> float:
  return ek.math.max(a, b)


@ek.func
def circle(rho: float, r: float) -> float:
  return rho - r


@ek.func
def smoothUnion(a: float, b: float, k: float) -> float:
  h = ek.math.min(ek.math.max(0.5 + 0.5 * (b - a) / k, 0.0), 1.0)
  return b * (1.0 - h) + a * h - k * h * (1.0 - h)


@ek.func
def smoothIntersection(a: float, b: float, k: float) -> float:
  return Subtraction(Intersection(a, b), smoothUnion(Subtraction(a, b), Subtraction(b, a), k))


@ek.func
def extrusion(p: ek.vec3, sdf_2d: float, h: float) -> float:
  w = ek.vec2()
  w[0] = sdf_2d
  w[1] = ek.math.abs(p[2]) - h
  w_abs = ek.vec2()
  w_abs[0] = ek.math.max(w[0], 0.0)
  w_abs[1] = ek.math.max(w[1], 0.0)
  return ek.math.min(ek.math.max(w[0], w[1]), 0.0) + ek.math.sqrt(w_abs[0] * w_abs[0] + w_abs[1] * w_abs[1])


@ek.func
def mod(x: float, y: float) -> float:
  return x - y * ek.math.floor(x / y)


@ek.func
def distance2D(p: ek.vec3, attributes: vec_pluginattr) -> float:
  # see https://www.shadertoy.com/view/3lG3WR
  D = 2.8
  N = 25.0
  psi = 3.096e-5 * N * N - 6.557e-3 * N + 0.551  # pressure angle
  alpha = 0.0
  innerdiameter = -1.0

  R = D / 2.0
  rho = ek.math.sqrt(p[0] * p[0] + p[1] * p[1])
  Pd = N / D  # Diametral Pitch: teeth per unit length of diameter
  P = 3.141592653589793 / Pd  # Circular Pitch
  a = 1.0 / Pd  # Addendum: radial length of a tooth from the pitch
  # circle to the tip of the tooth.

  Do = D + 2.0 * a  # Outside Diameter
  Ro = Do / 2.0

  h = 2.2 / Pd

  innerR = Ro - h - 0.14 * D
  if innerdiameter >= 0.0:
    innerR = innerdiameter / 2.0

  # Early exit
  if innerR - rho > 0.0:
    return innerR - rho

  # Early exit
  if Ro - rho < -0.2:
    return rho - Ro

  Db = D * ek.math.cos(psi)  # Base Diameter
  Rb = Db / 2.0

  fi = ek.math.atan2(p[1], p[0]) + alpha
  alphaStride = P / R

  invAlpha = ek.math.acos(Rb / R)
  invPhi = ek.math.tan(invAlpha) - invAlpha

  shift = alphaStride / 2.0 - 2.0 * invPhi

  fia = mod(fi + shift / 2.0, alphaStride) - shift / 2.0
  fib = mod(-fi - shift + shift / 2.0, alphaStride) - shift / 2.0

  dista = -1.0e6
  distb = -1.0e6

  if Rb < rho:
    acos_rbRho = ek.math.acos(Rb / rho)

    thetaa = fia + acos_rbRho
    thetab = fib + acos_rbRho

    ta = ek.math.sqrt(rho * rho - Rb * Rb)

    # https://math.stackexchange.com/questions/1266689/distance-from-a-point-to-the-involute-of-a-circle
    dista = ta - Rb * thetaa
    distb = ta - Rb * thetab

  gearOuter = circle(rho, Ro)
  gearLowBase = circle(rho, Ro - h)
  crownBase = circle(rho, innerR)
  cogs = Intersection(dista, distb)
  baseWalls = Intersection(fia - (alphaStride - shift), fib - (alphaStride - shift))

  cogs = Intersection(baseWalls, cogs)
  cogs = smoothIntersection(gearOuter, cogs, 0.0035 * D)
  cogs = smoothUnion(gearLowBase, cogs, Rb - Ro + h)
  cogs = Subtraction(cogs, crownBase)

  return cogs


@ek.func
def gear(p: ek.vec3, attr: vec_pluginattr) -> float:
  thickness = 0.2
  return extrusion(p, distance2D(p, attr), thickness / 2.0)


@ek.func
def gear_sdf_grad(p: ek.vec3, attr: vec_pluginattr) -> ek.vec3:
  grad = ek.vec3()
  eps = 1e-6
  f_original = gear(p, attr)
  x_plus = ek.vec3(p[0] + eps, p[1], p[2])
  f_plus = gear(x_plus, attr)
  grad[0] = (f_plus - f_original) / eps

  x_plus = ek.vec3(p[0], p[1] + eps, p[2])
  f_plus = gear(x_plus, attr)
  grad[1] = (f_plus - f_original) / eps

  x_plus = ek.vec3(p[0], p[1], p[2] + eps)
  f_plus = gear(x_plus, attr)
  grad[2] = (f_plus - f_original) / eps
  return grad
