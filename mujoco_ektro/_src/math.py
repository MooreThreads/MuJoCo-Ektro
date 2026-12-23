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
from mujoco_ektro._src.types import MJ_MINVAL
from mujoco_ektro._src.types import PI
from mujoco_ektro._src.types import vec10


@ek.func
def mul_quat(u: ek.vec4, v: ek.vec4) -> ek.vec4:
    return ek.vec4(
        u[0] * v[0] - u[1] * v[1] - u[2] * v[2] - u[3] * v[3],
        u[0] * v[1] + u[1] * v[0] + u[2] * v[3] - u[3] * v[2],
        u[0] * v[2] - u[1] * v[3] + u[2] * v[0] + u[3] * v[1],
        u[0] * v[3] + u[1] * v[2] - u[2] * v[1] + u[3] * v[0],
    )


@ek.func
def quat_mul_axis(q: ek.vec4, axis: ek.vec3) -> ek.vec4:
    return ek.vec4(
        -q[1] * axis[0] - q[2] * axis[1] - q[3] * axis[2],
        q[0] * axis[0] + q[2] * axis[2] - q[3] * axis[1],
        q[0] * axis[1] + q[3] * axis[0] - q[1] * axis[2],
        q[0] * axis[2] + q[1] * axis[1] - q[2] * axis[0],
    )


@ek.func
def rot_vec_quat(vec: ek.vec3, quat: ek.vec4) -> ek.vec3:
    scalar = quat[0]
    axis = ek.vec3(quat[1], quat[2], quat[3])
    return (
        2.0 * ek.math.dot(axis, vec) * axis
        + (scalar * scalar - ek.math.dot(axis, axis)) * vec
        + 2.0 * scalar * ek.math.cross(axis, vec)
    )


@ek.func
def axis_angle_to_quat(axis: ek.vec3, angle: float) -> ek.vec4:
    half_angle = angle * 0.5
    sin_half = ek.math.sin(half_angle)
    cos_half = ek.math.cos(half_angle)
    scaled_axis = axis * sin_half
    return ek.vec4(cos_half, scaled_axis[0], scaled_axis[1], scaled_axis[2])


@ek.func
def quat_to_mat(quat: ek.vec4) -> ek.mat33:
    q00 = quat[0] * quat[0]
    q01 = quat[0] * quat[1]
    q02 = quat[0] * quat[2]
    q03 = quat[0] * quat[3]
    q11 = quat[1] * quat[1]
    q12 = quat[1] * quat[2]
    q13 = quat[1] * quat[3]
    q22 = quat[2] * quat[2]
    q23 = quat[2] * quat[3]
    q33 = quat[3] * quat[3]

    return ek.mat33(
        q00 + q11 - q22 - q33,
        2.0 * (q12 - q03),
        2.0 * (q13 + q02),
        2.0 * (q12 + q03),
        q00 - q11 + q22 - q33,
        2.0 * (q23 - q01),
        2.0 * (q13 - q02),
        2.0 * (q23 + q01),
        q00 - q11 - q22 + q33,
    )


@ek.func
def quat_z2vec(vec: ek.vec3) -> ek.vec4:
    quat = ek.vec4(0.0, 0.0, 0.0, 1.0)
    norm = ek.math.length(vec)
    if norm < MJ_MINVAL:
        return quat

    vec = vec / norm
    axis = ek.vec3(-vec[1], vec[0], 0.0)
    axis_norm = ek.math.length(axis)
    if axis_norm < MJ_MINVAL:
        if vec[2] < 0.0:
            quat = ek.vec4(1.0, 0.0, 0.0, 0.0)
        return quat

    axis = axis / axis_norm
    angle = ek.math.atan2(axis_norm, vec[2])
    return axis_angle_to_quat(axis, angle)


@ek.func
def quat_inv(quat: ek.vec4) -> ek.vec4:
    return ek.vec4(quat[0], -quat[1], -quat[2], -quat[3])


@ek.func
def inert_vec(inertia: vec10, value: ek.spatial_vector) -> ek.spatial_vector:
    return ek.spatial_vector(
        inertia[0] * value[0] + inertia[3] * value[1] + inertia[4] * value[2] - inertia[8] * value[4] + inertia[7] * value[5],
        inertia[3] * value[0] + inertia[1] * value[1] + inertia[5] * value[2] + inertia[8] * value[3] - inertia[6] * value[5],
        inertia[4] * value[0] + inertia[5] * value[1] + inertia[2] * value[2] - inertia[7] * value[3] + inertia[6] * value[4],
        inertia[8] * value[1] - inertia[7] * value[2] + inertia[9] * value[3],
        inertia[6] * value[2] - inertia[8] * value[0] + inertia[9] * value[4],
        inertia[7] * value[0] - inertia[6] * value[1] + inertia[9] * value[5],
    )


@ek.func
def motion_cross(u: ek.spatial_vector, v: ek.spatial_vector) -> ek.spatial_vector:
    u0 = ek.vec3(u[0], u[1], u[2])
    u1 = ek.vec3(u[3], u[4], u[5])
    v0 = ek.vec3(v[0], v[1], v[2])
    v1 = ek.vec3(v[3], v[4], v[5])

    ang = ek.math.cross(u0, v0)
    vel = ek.math.cross(u1, v0) + ek.math.cross(u0, v1)
    return ek.spatial_vector(ang, vel)


@ek.func
def motion_cross_force(v: ek.spatial_vector, f: ek.spatial_vector) -> ek.spatial_vector:
    v0 = ek.vec3(v[0], v[1], v[2])
    v1 = ek.vec3(v[3], v[4], v[5])
    f0 = ek.vec3(f[0], f[1], f[2])
    f1 = ek.vec3(f[3], f[4], f[5])

    ang = ek.math.cross(v0, f0) + ek.math.cross(v1, f1)
    vel = ek.math.cross(v0, f1)
    return ek.spatial_vector(ang, vel)


@ek.func
def quat_to_vel(quat: ek.vec4) -> ek.vec3:
    axis = ek.vec3(quat[1], quat[2], quat[3])
    sin_half_angle = ek.math.length(axis)
    if sin_half_angle == 0.0:
        return ek.vec3(0.0, 0.0, 0.0)

    speed = 2.0 * ek.math.atan2(sin_half_angle, quat[0])
    if speed > PI:
        speed = speed - 2.0 * PI
    return axis * speed / sin_half_angle


@ek.func
def quat_sub(qa: ek.vec4, qb: ek.vec4) -> ek.vec3:
    return quat_to_vel(mul_quat(quat_inv(qb), qa))


@ek.func
def _normalize4(value: ek.vec4) -> ek.vec4:
    norm = ek.math.length(value)
    if norm == 0.0:
        return ek.vec4(0.0, 0.0, 0.0, 1.0)
    return value / norm


@ek.func
def quat_integrate(q: ek.vec4, v: ek.vec3, dt: float) -> ek.vec4:
    norm = ek.math.length(v)
    axis = ek.vec3(0.0, 0.0, 0.0)
    if norm != 0.0:
        axis = v / norm

    q_res = axis_angle_to_quat(axis, dt * norm)
    q = _normalize4(q)
    return _normalize4(mul_quat(q, q_res))


@ek.func
def orthogonals(a: ek.vec3) -> tuple[ek.vec3, ek.vec3]:
    b = ek.vec3(0.0, 0.0, 1.0)
    if -0.5 < a[1] and a[1] < 0.5:
        b = ek.vec3(0.0, 1.0, 0.0)

    b = b - a * ek.math.dot(a, b)
    b = ek.math.normalize(b)
    if ek.math.length(a) == 0.0:
        b = ek.vec3(0.0, 0.0, 0.0)
    c = ek.math.cross(a, b)
    return b, c


@ek.func
def gjk_normalize(a: ek.vec3) -> tuple[ek.vec3, bool]:
    norm = ek.math.length(a)
    if norm > 1.0e-8 and norm < 1.0e12:
        return a / norm, True
    return a, False


@ek.func
def orthonormal(normal: ek.vec3) -> ek.vec3:
    direction = ek.vec3(-normal[2] * normal[0], -normal[2] * normal[1], 1.0 - normal[2] * normal[2])
    if ek.math.abs(normal[0]) < ek.math.abs(normal[1]) and ek.math.abs(normal[0]) < ek.math.abs(normal[2]):
        direction = ek.vec3(1.0 - normal[0] * normal[0], -normal[0] * normal[1], -normal[0] * normal[2])
    elif ek.math.abs(normal[1]) < ek.math.abs(normal[2]):
        direction = ek.vec3(-normal[1] * normal[0], 1.0 - normal[1] * normal[1], -normal[1] * normal[2])

    direction, _ = gjk_normalize(direction)
    return direction


@ek.func
def orthonormal_to_z(normal: ek.vec3) -> ek.vec3:
    direction = ek.vec3(-normal[1] * normal[0], 1.0 - normal[1] * normal[1], -normal[1] * normal[2])
    if ek.math.abs(normal[0]) < ek.math.abs(normal[1]):
        direction = ek.vec3(1.0 - normal[0] * normal[0], -normal[0] * normal[1], -normal[0] * normal[2])

    direction, _ = gjk_normalize(direction)
    return direction


@ek.func
def make_frame(a: ek.vec3) -> ek.mat33:
    a = ek.math.normalize(a)
    b, c = orthogonals(a)
    return ek.mat33(
        a[0],
        a[1],
        a[2],
        b[0],
        b[1],
        b[2],
        c[0],
        c[1],
        c[2],
    )


@ek.func
def normalize_with_norm(x: ek.vec3) -> tuple[ek.vec3, ek.float32]:
    norm = ek.math.length(x)
    if norm == 0.0:
        return x, 0.0
    return x / norm, norm


@ek.func
def closest_segment_point(a: ek.vec3, b: ek.vec3, pt: ek.vec3) -> ek.vec3:
    ab = b - a
    t = ek.math.dot(pt - a, ab) / (ek.math.dot(ab, ab) + 1.0e-6)
    return a + ek.math.clamp(t, 0.0, 1.0) * ab


@ek.func
def closest_segment_point_and_dist(a: ek.vec3, b: ek.vec3, pt: ek.vec3) -> tuple[ek.vec3, ek.float32]:
    closest = closest_segment_point(a, b, pt)
    dist = ek.math.dot(pt - closest, pt - closest)
    return closest, dist


@ek.func
def closest_segment_to_segment_points(a0: ek.vec3, a1: ek.vec3, b0: ek.vec3, b1: ek.vec3) -> tuple[ek.vec3, ek.vec3]:
    dir_a = a1 - a0
    len_a = ek.math.length(dir_a)
    if len_a != 0.0:
        dir_a = dir_a / len_a

    dir_b = b1 - b0
    len_b = ek.math.length(dir_b)
    if len_b != 0.0:
        dir_b = dir_b / len_b

    half_len_a = len_a * 0.5
    half_len_b = len_b * 0.5
    a_mid = a0 + dir_a * half_len_a
    b_mid = b0 + dir_b * half_len_b
    trans = a_mid - b_mid

    dira_dot_dirb = ek.math.dot(dir_a, dir_b)
    dira_dot_trans = ek.math.dot(dir_a, trans)
    dirb_dot_trans = ek.math.dot(dir_b, trans)
    denom = 1.0 - dira_dot_dirb * dira_dot_dirb

    orig_t_a = (-dira_dot_trans + dira_dot_dirb * dirb_dot_trans) / (denom + 1.0e-6)
    orig_t_b = dirb_dot_trans + orig_t_a * dira_dot_dirb
    t_a = ek.math.clamp(orig_t_a, -half_len_a, half_len_a)
    t_b = ek.math.clamp(orig_t_b, -half_len_b, half_len_b)

    best_a = a_mid + dir_a * t_a
    best_b = b_mid + dir_b * t_b

    new_a = closest_segment_point(a0, a1, best_b)
    delta_a = best_b - new_a
    d1 = ek.math.dot(delta_a, delta_a)

    new_b = closest_segment_point(b0, b1, best_a)
    delta_b = best_a - new_b
    d2 = ek.math.dot(delta_b, delta_b)

    result_a = best_a
    result_b = new_b
    if d1 < d2:
        result_a = new_a
        result_b = best_b
    return result_a, result_b


@ek.func
def safe_div(x: ek.float32, y: ek.float32) -> ek.float32:
    denom = y
    if denom == 0.0:
        denom = MJ_MINVAL
    return x / denom


@ek.func
def upper_tri_index(n: int, i: int, j: int) -> int:
    return (i * (2 * n - i - 3)) // 2 + j - 1


@ek.func
def upper_trid_index(n: int, i: int, j: int) -> int:
    if j < i:
        old_i = i
        i = j
        j = old_i
    return (i * (2 * n - i - 1)) // 2 + j
