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

import ektro as ek

from mujoco_ektro._src.types import GeomType
from mujoco_ektro._src.types import MJ_MAXVAL
from mujoco_ektro._src.types import MJ_MINVAL
from mujoco_ektro._src.types import WrapType
from mujoco_ektro._src.types import vec10
from mujoco_ektro._src.types import vec6i


@ek.func
def _dot2(a: ek.vec2, b: ek.vec2) -> ek.float32:
    return a[0] * b[0] + a[1] * b[1]


@ek.func
def _dot3_util_misc(a: ek.vec3, b: ek.vec3) -> ek.float32:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@ek.func
def _norm2_util_misc(v: ek.vec2) -> ek.float32:
    return ek.math.sqrt(_dot2(v, v))


@ek.func
def _norm3_util_misc(v: ek.vec3) -> ek.float32:
    return ek.math.sqrt(_dot3_util_misc(v, v))


@ek.func
def _normalize2(v: ek.vec2) -> ek.vec2:
    norm = _norm2_util_misc(v)
    result = v
    if norm != 0.0:
        result = ek.vec2(v[0] / norm, v[1] / norm)
    return result


@ek.func
def _normalize3_util_misc(v: ek.vec3) -> ek.vec3:
    norm = _norm3_util_misc(v)
    result = v
    if norm != 0.0:
        result = ek.vec3(v[0] / norm, v[1] / norm, v[2] / norm)
    return result


@ek.func
def _cross3_util_misc(a: ek.vec3, b: ek.vec3) -> ek.vec3:
    return ek.vec3(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


@ek.func
def _mat_mul_vec3(m: ek.mat33, v: ek.vec3) -> ek.vec3:
    return ek.vec3(
        m[0, 0] * v[0] + m[0, 1] * v[1] + m[0, 2] * v[2],
        m[1, 0] * v[0] + m[1, 1] * v[1] + m[1, 2] * v[2],
        m[2, 0] * v[0] + m[2, 1] * v[1] + m[2, 2] * v[2],
    )


@ek.func
def _mat_t_mul_vec3(m: ek.mat33, v: ek.vec3) -> ek.vec3:
    return ek.vec3(
        m[0, 0] * v[0] + m[1, 0] * v[1] + m[2, 0] * v[2],
        m[0, 1] * v[0] + m[1, 1] * v[1] + m[2, 1] * v[2],
        m[0, 2] * v[0] + m[1, 2] * v[1] + m[2, 2] * v[2],
    )


@ek.func
def is_intersect(p1: ek.vec2, p2: ek.vec2, p3: ek.vec2, p4: ek.vec2) -> bool:
    det = (p4[1] - p3[1]) * (p2[0] - p1[0]) - (p4[0] - p3[0]) * (p2[1] - p1[1])
    result = False
    if ek.math.abs(det) >= MJ_MINVAL:
        a = ((p4[0] - p3[0]) * (p1[1] - p3[1]) - (p4[1] - p3[1]) * (p1[0] - p3[0])) / det
        b = ((p2[0] - p1[0]) * (p1[1] - p3[1]) - (p2[1] - p1[1]) * (p1[0] - p3[0])) / det
        result = a >= 0.0 and a <= 1.0 and b >= 0.0 and b <= 1.0
    return result


@ek.func
def _length_circle_value(p0: ek.vec2, p1: ek.vec2, ind: int, radius: ek.float32) -> ek.float32:
    p0n = _normalize2(p0)
    p1n = _normalize2(p1)
    dot = _dot2(p0n, p1n)
    angle = ek.math.acos(dot)
    cross = p0[1] * p1[0] - p0[0] * p1[1]
    if ((cross > 0.0) and (ind != 0)) or ((cross < 0.0) and (ind == 0)):
        angle = 6.283185307179586 - angle
    return radius * angle


@ek.func
def length_circle(p0: ek.vec2, p1: ek.vec2, ind: int, radius: ek.float32) -> ek.float32:
    return _length_circle_value(p0, p1, ind, radius)


@ek.func
def wrap_inside(end: ek.vec4, radius: ek.float32) -> tuple[ek.float32, ek.vec2, ek.vec2]:
    end0 = ek.vec2(end[0], end[1])
    end1 = ek.vec2(end[2], end[3])
    dif = ek.vec2(end1[0] - end0[0], end1[1] - end0[1])
    len0 = _norm2_util_misc(end0)
    len1 = _norm2_util_misc(end1)
    dd = _dot2(dif, dif)

    result = ek.float32(-1.0)
    pnt = ek.vec2(MJ_MAXVAL, MJ_MAXVAL)
    if (len0 > radius) and (len1 > radius) and (radius >= MJ_MINVAL) and (len0 >= MJ_MINVAL) and (len1 >= MJ_MINVAL):
        no_wrap = False
        if dd > MJ_MINVAL:
            a = -(_dot2(dif, end0) / dd)
            if (a > 0.0) and (a < 1.0):
                tmp = ek.vec2(end0[0] + a * dif[0], end0[1] + a * dif[1])
                if _norm2_util_misc(tmp) <= radius:
                    no_wrap = True

        if not no_wrap:
            pnt = _normalize2(ek.vec2(0.5 * (end0[0] + end1[0]), 0.5 * (end0[1] + end1[1])))
            pnt = ek.vec2(radius * pnt[0], radius * pnt[1])

            A = radius / len0
            B = radius / len1
            sq_A = A * A
            sq_B = B * B
            cosG_denom = 2.0 * len0 * len1
            if cosG_denom == 0.0:
                cosG_denom = MJ_MINVAL
            cosG = (len0 * len0 + len1 * len1 - dd) / cosG_denom

            if cosG < -1.0 + MJ_MINVAL:
                result = -1.0
            elif cosG > 1.0 - MJ_MINVAL:
                result = 0.0
            else:
                G = ek.math.acos(cosG)
                z = 1.0 - 1.0e-7
                f = ek.math.asin(A * z) + ek.math.asin(B * z) - 2.0 * ek.math.asin(z) + G
                result = 0.0

                if f <= 0.0:
                    iter_count = 0
                    while (iter_count < 20) and (ek.math.abs(f) > 1.0e-6):
                        sq_z = z * z
                        d0 = ek.math.sqrt(1.0 - sq_z * sq_A)
                        d1 = ek.math.sqrt(1.0 - sq_z * sq_B)
                        d2 = ek.math.sqrt(1.0 - sq_z)
                        if d0 < MJ_MINVAL:
                            d0 = MJ_MINVAL
                        if d1 < MJ_MINVAL:
                            d1 = MJ_MINVAL
                        if d2 < MJ_MINVAL:
                            d2 = MJ_MINVAL
                        df = A / d0 + B / d1 - 2.0 / d2

                        if df > -MJ_MINVAL:
                            iter_count = 20
                        else:
                            z1 = z - f / df
                            if z1 > z:
                                iter_count = 20
                            else:
                                z = z1
                                f = ek.math.asin(A * z) + ek.math.asin(B * z) - 2.0 * ek.math.asin(z) + G
                                if f > 1.0e-6:
                                    iter_count = 20
                                else:
                                    iter_count += 1

                    if iter_count < 20:
                        vec = end0
                        ang = ek.float32(0.0)
                        if end[0] * end[3] - end[1] * end[2] > 0.0:
                            vec = end0
                            ang = ek.math.asin(z) - ek.math.asin(A * z)
                        else:
                            vec = end1
                            ang = ek.math.asin(z) - ek.math.asin(B * z)
                        vec = _normalize2(vec)
                        pnt = ek.vec2(
                            radius * (ek.math.cos(ang) * vec[0] - ek.math.sin(ang) * vec[1]),
                            radius * (ek.math.sin(ang) * vec[0] + ek.math.cos(ang) * vec[1]),
                        )
    return result, pnt, pnt


@ek.func
def _wrap_circle(end: ek.vec4, side: ek.vec2, radius: ek.float32) -> tuple[ek.float32, ek.vec2, ek.vec2]:
    valid_side = _norm2_util_misc(side) < MJ_MAXVAL
    end0 = ek.vec2(end[0], end[1])
    end1 = ek.vec2(end[2], end[3])
    sqlen0 = _dot2(end0, end0)
    sqlen1 = _dot2(end1, end1)
    sqrad = radius * radius

    result = ek.float32(-1.0)
    pnt0 = ek.vec2(MJ_MAXVAL, MJ_MAXVAL)
    pnt1 = ek.vec2(MJ_MAXVAL, MJ_MAXVAL)

    if (sqlen0 >= sqrad) and (sqlen1 >= sqrad) and (radius >= MJ_MINVAL):
        dif = ek.vec2(end1[0] - end0[0], end1[1] - end0[1])
        dd = _dot2(dif, dif)
        if dd >= MJ_MINVAL:
            a = -(_dot2(dif, end0) / dd)
            if a < 0.0:
                a = 0.0
            elif a > 1.0:
                a = 1.0

            tmp = ek.vec2(a * dif[0] + end0[0], a * dif[1] + end0[1])
            if (_dot2(tmp, tmp) <= sqrad) or (valid_side and _dot2(side, tmp) < 0.0):
                sqrt0 = ek.math.sqrt(sqlen0 - sqrad)
                sqrt1 = ek.math.sqrt(sqlen1 - sqrad)
                denom0 = sqlen0
                denom1 = sqlen1
                if denom0 == 0.0:
                    denom0 = MJ_MINVAL
                if denom1 == 0.0:
                    denom1 = MJ_MINVAL

                sol00 = ek.vec2(
                    (end[0] * sqrad + radius * end[1] * sqrt0) / denom0,
                    (end[1] * sqrad - radius * end[0] * sqrt0) / denom0,
                )
                sol01 = ek.vec2(
                    (end[2] * sqrad - radius * end[3] * sqrt1) / denom1,
                    (end[3] * sqrad + radius * end[2] * sqrt1) / denom1,
                )
                sol10 = ek.vec2(
                    (end[0] * sqrad - radius * end[1] * sqrt0) / denom0,
                    (end[1] * sqrad + radius * end[0] * sqrt0) / denom0,
                )
                sol11 = ek.vec2(
                    (end[2] * sqrad + radius * end[3] * sqrt1) / denom1,
                    (end[3] * sqrad - radius * end[2] * sqrt1) / denom1,
                )

                good0 = ek.float32(0.0)
                good1 = ek.float32(0.0)
                if valid_side:
                    tmp0 = _normalize2(ek.vec2(sol00[0] + sol01[0], sol00[1] + sol01[1]))
                    good0 = _dot2(tmp0, side)
                    tmp1 = _normalize2(ek.vec2(sol10[0] + sol11[0], sol10[1] + sol11[1]))
                    good1 = _dot2(tmp1, side)
                else:
                    tmp0 = ek.vec2(sol00[0] - sol01[0], sol00[1] - sol01[1])
                    good0 = -_dot2(tmp0, tmp0)
                    tmp1 = ek.vec2(sol10[0] - sol11[0], sol10[1] - sol11[1])
                    good1 = -_dot2(tmp1, tmp1)

                if is_intersect(end0, sol00, end1, sol01):
                    good0 = -10000.0
                if is_intersect(end0, sol10, end1, sol11):
                    good1 = -10000.0

                ind = 1
                if good0 > good1:
                    pnt0 = sol00
                    pnt1 = sol01
                    ind = 0
                else:
                    pnt0 = sol10
                    pnt1 = sol11

                if is_intersect(end0, pnt0, end1, pnt1):
                    pnt0 = ek.vec2(MJ_MAXVAL, MJ_MAXVAL)
                    pnt1 = ek.vec2(MJ_MAXVAL, MJ_MAXVAL)
                else:
                    result = _length_circle_value(pnt0, pnt1, ind, radius)
    return result, pnt0, pnt1


@ek.func
def wrap_circle(end: ek.vec4, side: ek.vec2, radius: ek.float32) -> tuple[ek.float32, ek.vec2, ek.vec2]:
    length, pnt0, pnt1 = _wrap_circle(end, side, radius)
    return length, pnt0, pnt1


@ek.func
def wrap(
    x0: ek.vec3,
    x1: ek.vec3,
    pos: ek.vec3,
    mat: ek.mat33,
    radius: ek.float32,
    geomtype: int,
    side: ek.vec3,
) -> tuple[ek.float32, ek.vec3, ek.vec3]:
    length = ek.float32(MJ_MAXVAL)
    wpnt0 = ek.vec3(MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL)
    wpnt1 = ek.vec3(MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL)

    if (geomtype == WrapType.SPHERE) or (geomtype == WrapType.CYLINDER):
        p0 = _mat_t_mul_vec3(mat, ek.vec3(x0[0] - pos[0], x0[1] - pos[1], x0[2] - pos[2]))
        p1 = _mat_t_mul_vec3(mat, ek.vec3(x1[0] - pos[0], x1[1] - pos[1], x1[2] - pos[2]))

        if (_norm3_util_misc(p0) < MJ_MINVAL) or (_norm3_util_misc(p1) < MJ_MINVAL):
            length = -1.0
        else:
            axis0 = ek.vec3(1.0, 0.0, 0.0)
            axis1 = ek.vec3(0.0, 1.0, 0.0)

            if geomtype == WrapType.SPHERE:
                axis0 = _normalize3_util_misc(p0)
                normal = _cross3_util_misc(p0, p1)
                normal_norm = _norm3_util_misc(normal)
                if normal_norm != 0.0:
                    normal = ek.vec3(normal[0] / normal_norm, normal[1] / normal_norm, normal[2] / normal_norm)
                if normal_norm < MJ_MINVAL:
                    axis0_abs = ek.vec3(ek.math.abs(axis0[0]), ek.math.abs(axis0[1]), ek.math.abs(axis0[2]))
                    index = 0
                    if (axis0_abs[1] > axis0_abs[0]) and (axis0_abs[1] > axis0_abs[2]):
                        index = 1
                    if (axis0_abs[2] > axis0_abs[0]) and (axis0_abs[2] > axis0_abs[1]):
                        index = 2

                    axis_tmp = ek.vec3(0.0, 1.0, 1.0)
                    if index == 1:
                        axis_tmp = ek.vec3(1.0, 0.0, 1.0)
                    elif index == 2:
                        axis_tmp = ek.vec3(1.0, 1.0, 0.0)
                    normal = _normalize3_util_misc(_cross3_util_misc(axis0, axis_tmp))

                axis1 = _normalize3_util_misc(_cross3_util_misc(normal, axis0))

            end = ek.vec4(_dot3_util_misc(p0, axis0), _dot3_util_misc(p0, axis1), _dot3_util_misc(p1, axis0), _dot3_util_misc(p1, axis1))
            valid_side = _norm3_util_misc(side) < MJ_MAXVAL
            sidepnt_proj = ek.vec2(MJ_MAXVAL, MJ_MAXVAL)
            sidepnt = ek.vec3(MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL)
            if valid_side:
                sidepnt = _mat_t_mul_vec3(mat, ek.vec3(side[0] - pos[0], side[1] - pos[1], side[2] - pos[2]))
                sidepnt_proj = _normalize2(ek.vec2(_dot3_util_misc(sidepnt, axis0), _dot3_util_misc(sidepnt, axis1)))
                sidepnt_proj = ek.vec2(sidepnt_proj[0] * radius, sidepnt_proj[1] * radius)

            wlen = ek.float32(0.0)
            pnt0 = ek.vec2(0.0, 0.0)
            pnt1 = ek.vec2(0.0, 0.0)
            if valid_side and _norm3_util_misc(sidepnt) < radius:
                wlen, pnt0, pnt1 = wrap_inside(end, radius)
            else:
                wlen, pnt0, pnt1 = _wrap_circle(end, sidepnt_proj, radius)

            if wlen < 0.0:
                length = -1.0
            else:
                res0 = ek.vec3(
                    axis0[0] * pnt0[0] + axis1[0] * pnt0[1],
                    axis0[1] * pnt0[0] + axis1[1] * pnt0[1],
                    axis0[2] * pnt0[0] + axis1[2] * pnt0[1],
                )
                res1 = ek.vec3(
                    axis0[0] * pnt1[0] + axis1[0] * pnt1[1],
                    axis0[1] * pnt1[0] + axis1[1] * pnt1[1],
                    axis0[2] * pnt1[0] + axis1[2] * pnt1[1],
                )
                if geomtype == WrapType.CYLINDER:
                    L0 = ek.math.sqrt((p0[0] - res0[0]) * (p0[0] - res0[0]) + (p0[1] - res0[1]) * (p0[1] - res0[1]))
                    denom = L0 + wlen
                    L1 = ek.math.sqrt((p1[0] - res1[0]) * (p1[0] - res1[0]) + (p1[1] - res1[1]) * (p1[1] - res1[1]))
                    denom = denom + L1
                    if denom == 0.0:
                        denom = MJ_MINVAL
                    res0 = ek.vec3(res0[0], res0[1], p0[2] + (p1[2] - p0[2]) * L0 / denom)
                    res1 = ek.vec3(res1[0], res1[1], p0[2] + (p1[2] - p0[2]) * (L0 + wlen) / denom)
                    height = ek.math.abs(res1[2] - res0[2])
                    wlen = ek.math.sqrt(wlen * wlen + height * height)

                length = wlen
                out0 = _mat_mul_vec3(mat, res0)
                out1 = _mat_mul_vec3(mat, res1)
                wpnt0 = ek.vec3(out0[0] + pos[0], out0[1] + pos[1], out0[2] + pos[2])
                wpnt1 = ek.vec3(out1[0] + pos[0], out1[1] + pos[1], out1[2] + pos[2])

    return length, wpnt0, wpnt1


@ek.func
def _sigmoid(x: ek.float32) -> ek.float32:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x * x * x * (3.0 * x * (2.0 * x - 5.0) + 10.0)


@ek.func
def muscle_gain_length(length: ek.float32, lmin: ek.float32, lmax: ek.float32) -> ek.float32:
    if (lmin > length) or (length > lmax):
        return 0.0

    a = 0.5 * (lmin + 1.0)
    b = 0.5 * (1.0 + lmax)
    if length <= a:
        x = (length - lmin) / ek.math.max(MJ_MINVAL, a - lmin)
        return 0.5 * x * x
    if length <= 1.0:
        x = (1.0 - length) / ek.math.max(MJ_MINVAL, 1.0 - a)
        return 1.0 - 0.5 * x * x
    if length <= b:
        x = (length - 1.0) / ek.math.max(MJ_MINVAL, b - 1.0)
        return 1.0 - 0.5 * x * x
    x = (lmax - length) / ek.math.max(MJ_MINVAL, lmax - b)
    return 0.5 * x * x


@ek.func
def halton(index: int, base: int) -> ek.float32:
    n0 = index
    b = ek.float32(base)
    f = ek.float32(1.0) / b
    result = ek.float32(0.0)
    while n0 > 0:
        n1 = n0 // base
        remainder = n0 - n1 * base
        result += f * ek.float32(remainder)
        f /= b
        n0 = n1
    return result


@ek.func
def muscle_gain(
    length: ek.float32,
    velocity: ek.float32,
    lengthrange: ek.vec2,
    acc0: ek.float32,
    prm: vec10,
) -> ek.float32:
    range_min = prm[0]
    range_max = prm[1]
    force = prm[2]
    scale = prm[3]
    if force < 0.0:
        force = scale / ek.math.max(MJ_MINVAL, acc0)
    length_scale = (lengthrange[1] - lengthrange[0]) / ek.math.max(MJ_MINVAL, range_max - range_min)
    normalized_length = range_min + (length - lengthrange[0]) / ek.math.max(MJ_MINVAL, length_scale)
    normalized_velocity = velocity / ek.math.max(MJ_MINVAL, length_scale * prm[6])
    force_length = muscle_gain_length(normalized_length, prm[4], prm[5])
    velocity_max = prm[8]
    velocity_break = velocity_max - 1.0
    force_velocity = velocity_max
    if normalized_velocity <= -1.0:
        force_velocity = 0.0
    elif normalized_velocity <= 0.0:
        force_velocity = (normalized_velocity + 1.0) * (normalized_velocity + 1.0)
    elif normalized_velocity <= velocity_break:
        delta = velocity_break - normalized_velocity
        force_velocity = velocity_max - delta * delta / ek.math.max(MJ_MINVAL, velocity_break)
    else:
        force_velocity = velocity_max
    return -force * force_length * force_velocity


@ek.func
def muscle_bias(
    length: ek.float32,
    lengthrange: ek.vec2,
    acc0: ek.float32,
    prm: vec10,
) -> ek.float32:
    range_min = prm[0]
    range_max = prm[1]
    force = prm[2]
    scale = prm[3]
    if force < 0.0:
        force = scale / ek.math.max(MJ_MINVAL, acc0)
    length_scale = (lengthrange[1] - lengthrange[0]) / ek.math.max(MJ_MINVAL, range_max - range_min)
    normalized_length = range_min + (length - lengthrange[0]) / ek.math.max(MJ_MINVAL, length_scale)
    midpoint = 0.5 * (1.0 + prm[5])
    if normalized_length <= 1.0:
        return 0.0
    if normalized_length <= midpoint:
        x = (normalized_length - 1.0) / ek.math.max(MJ_MINVAL, midpoint - 1.0)
        return -force * prm[7] * 0.5 * x * x
    x = (normalized_length - midpoint) / ek.math.max(MJ_MINVAL, midpoint - 1.0)
    return -force * prm[7] * (0.5 + x)


@ek.func
def dcmotor_slots(dynprm: vec10, gainprm: vec10) -> vec6i:
    slots = vec6i(-1, -1, -1, -1, -1, 0)
    count = 0
    if dynprm[7] > 0.0:
        slots[0] = count
        count += 1
    if gainprm[5] > 0.0:
        slots[1] = count
        count += 1
    if dynprm[2] > 0.0:
        slots[2] = count
        count += 1
    if dynprm[5] > 0.0:
        slots[3] = count
        count += 1
    if dynprm[0] > 0.0:
        slots[4] = count
        count += 1
    slots[5] = count
    return slots


@ek.func
def lugre_stribeck(velocity: ek.float32, f_c: ek.float32, f_s: ek.float32, v_s: ek.float32) -> ek.float32:
    ratio = velocity / ek.math.max(MJ_MINVAL, v_s)
    return f_c + (f_s - f_c) * ek.math.exp(-ratio * ratio)


@ek.func
def dcmotor_voltage(
    control: ek.float32,
    length: ek.float32,
    velocity: ek.float32,
    integral: ek.float32,
    gainprm: vec10,
) -> ek.float32:
    input_mode = ek.int32(gainprm[8])
    voltage = control
    if input_mode > 0:
        if input_mode == 1:
            voltage = gainprm[4] * (control - length) + gainprm[5] * integral - gainprm[6] * velocity
        else:
            voltage = gainprm[4] * (control - velocity) + gainprm[5] * (integral - length)
    if gainprm[7] > 0.0:
        voltage = ek.math.clamp(voltage, -gainprm[7], gainprm[7])
    return voltage


@ek.func
def inside_geom(
    pos: ek.vec3,
    mat: ek.mat33,
    size: ek.vec3,
    geomtype: int,
    point: ek.vec3,
) -> bool:
    vector = point - pos
    if geomtype == int(GeomType.SPHERE):
        return ek.math.dot(vector, vector) < size[0] * size[0]
    local = ek.math.transpose(mat) @ vector
    if geomtype == int(GeomType.CAPSULE):
        z_clamped = ek.math.clamp(local[2], -size[1], size[1])
        z_delta = local[2] - z_clamped
        return local[0] * local[0] + local[1] * local[1] + z_delta * z_delta < size[0] * size[0]
    if geomtype == int(GeomType.ELLIPSOID):
        scaled = ek.math.cw_div(local, size)
        return ek.math.dot(scaled, scaled) < 1.0
    if geomtype == int(GeomType.CYLINDER):
        return abs(local[2]) < size[1] and local[0] * local[0] + local[1] * local[1] < size[0] * size[0]
    if geomtype == int(GeomType.BOX):
        return abs(local[0]) < size[0] and abs(local[1]) < size[1] and abs(local[2]) < size[2]
    if geomtype == int(GeomType.PLANE):
        return local[2] < 0.0
    return False


@ek.func
def _poly_force(linear: ek.float32, poly: ek.vec2, x: ek.float32, flg_odd: int) -> ek.float32:
    value = x
    if flg_odd == 1:
        value = ek.math.abs(x)
    return linear + poly[0] * value + poly[1] * value * value


@ek.func
def _poly_force_deriv(linear: ek.float32, poly: ek.vec2, x: ek.float32, flg_odd: int) -> ek.float32:
    value = x
    if flg_odd == 1:
        value = ek.math.abs(x)
    return linear + 2.0 * poly[0] * value + 3.0 * poly[1] * value * value


@ek.func
def poly_potential(linear: ek.float32, poly: ek.vec2, x: ek.float32, flg_odd: int) -> ek.float32:
    value = x
    if flg_odd == 1:
        value = ek.math.abs(x)
    value2 = value * value
    value3 = value2 * value
    value4 = value3 * value
    return 0.5 * linear * value2 + poly[0] * (1.0 / 3.0) * value3 + poly[1] * 0.25 * value4


@ek.func
def muscle_dynamics_timescale(
    dctrl: ek.float32,
    tau_act: ek.float32,
    tau_deact: ek.float32,
    smooth_width: ek.float32,
) -> ek.float32:
    if smooth_width < MJ_MINVAL:
        if dctrl > 0.0:
            return tau_act
        return tau_deact
    return tau_deact + (tau_act - tau_deact) * _sigmoid(dctrl / smooth_width + 0.5)


@ek.func
def muscle_dynamics(control: ek.float32, activation: ek.float32, prm: vec10) -> ek.float32:
    ctrlclamp = ek.math.clamp(control, 0.0, 1.0)
    actclamp = ek.math.clamp(activation, 0.0, 1.0)
    tau_act = prm[0] * (0.5 + 1.5 * actclamp)
    tau_deact = prm[1] / (0.5 + 1.5 * actclamp)
    dctrl = ctrlclamp - activation
    tau = muscle_dynamics_timescale(dctrl, tau_act, tau_deact, prm[2])
    return dctrl / ek.math.max(MJ_MINVAL, tau)
