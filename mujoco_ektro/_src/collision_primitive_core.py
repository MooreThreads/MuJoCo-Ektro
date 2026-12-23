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

from typing import Any
from typing import Tuple

import ektro as ek

from mujoco_ektro._src.types import MJ_MAXVAL
from mujoco_ektro._src.types import MJ_MINVAL
from mujoco_ektro._src.types import mat23
from mujoco_ektro._src.types import mat43
from mujoco_ektro._src.types import vec8
from mujoco_ektro._src.collision_primitive import _axis_aligned_box_box_pos
from mujoco_ektro._src.collision_primitive import _axis_aligned_box_box_setup
from mujoco_ektro._src.collision_primitive import _box_corner_sign
from mujoco_ektro._src.collision_primitive import _plane_box_corner
from mujoco_ektro._src.collision_primitive import _plane_cylinder_contact
from mujoco_ektro._src.collision_primitive import _tri_area_sign
from mujoco_ektro._src.collision_primitive import _tri_point_segment
from mujoco_ektro._src.collision_primitive import _vec3_set_component
from mujoco_ektro._src.collision_primitive import _write_contact_pair
from mujoco_ektro._src.collision_primitive import box_triangle_geometry
from mujoco_ektro._src.collision_primitive import capsule_box_contacts
from mujoco_ektro._src.collision_primitive import capsule_box_endpoint
from mujoco_ektro._src.collision_primitive import capsule_capsule_contacts
from mujoco_ektro._src.collision_primitive import capsule_triangle_geometry
from mujoco_ektro._src.collision_primitive import cylinder_triangle_geometry
from mujoco_ektro._src.collision_primitive import plane_capsule_contacts
from mujoco_ektro._src.collision_primitive import plane_ellipsoid_geometry
from mujoco_ektro._src.collision_primitive import plane_sphere_geometry
from mujoco_ektro._src.collision_primitive import sphere_box_geometry
from mujoco_ektro._src.collision_primitive import sphere_capsule_geometry
from mujoco_ektro._src.collision_primitive import sphere_cylinder_geometry
from mujoco_ektro._src.collision_primitive import sphere_sphere_geometry
from mujoco_ektro._src.collision_primitive import sphere_triangle_geometry


mat83f = ek.matrix((8, 3), ek.float32)


@ek.func
def safe_div(x: ek.float32, y: ek.float32) -> ek.float32:
    denom = y
    if denom == 0.0:
        denom = MJ_MINVAL
    return x / denom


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
    delta = pt - closest
    return closest, ek.math.dot(delta, delta)


@ek.func
def _core_closest_segment_to_segment_points(
    a0: ek.vec3,
    a1: ek.vec3,
    b0: ek.vec3,
    b1: ek.vec3,
) -> tuple[ek.vec3, ek.vec3]:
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
    new_b = closest_segment_point(b0, b1, best_a)
    d1 = ek.math.dot(best_b - new_a, best_b - new_a)
    d2 = ek.math.dot(best_a - new_b, best_a - new_b)
    if d1 < d2:
        return new_a, best_b
    return best_a, new_b


# Keep the Warp helper name available to Python callers while using a distinct
# registered Ektro symbol (the math module defines a helper with the same name).
closest_segment_to_segment_points = _core_closest_segment_to_segment_points


@ek.func
def _compute_rotmore(face_idx: int) -> ek.mat33:
    rotmore = ek.mat33(0.0)
    if face_idx == 0:
        rotmore[0, 2] = -1.0
        rotmore[1, 1] = 1.0
        rotmore[2, 0] = 1.0
    elif face_idx == 1:
        rotmore[0, 0] = 1.0
        rotmore[1, 2] = -1.0
        rotmore[2, 1] = 1.0
    elif face_idx == 2:
        rotmore[0, 0] = 1.0
        rotmore[1, 1] = 1.0
        rotmore[2, 2] = 1.0
    elif face_idx == 3:
        rotmore[0, 2] = 1.0
        rotmore[1, 1] = 1.0
        rotmore[2, 0] = -1.0
    elif face_idx == 4:
        rotmore[0, 0] = 1.0
        rotmore[1, 2] = 1.0
        rotmore[2, 1] = -1.0
    elif face_idx == 5:
        rotmore[0, 0] = -1.0
        rotmore[1, 1] = 1.0
        rotmore[2, 2] = -1.0
    return rotmore


@ek.func
def _tri_area_sign(p1: ek.vec2, p2: ek.vec2, p3: ek.vec2) -> ek.float32:
    return ek.math.sign((p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1]))


@ek.func
def _tri_point_segment(p: ek.vec2, u: ek.vec2, v: ek.vec2) -> ek.vec2:
    uv = v - u
    up = p - u
    denom = ek.math.max(MJ_MINVAL, ek.math.dot(uv, uv))
    a = ek.math.dot(uv, up) / denom
    if a <= 0.0:
        return u
    if a >= 1.0:
        return v
    return u + a * uv


@ek.func
def plane_sphere(
    plane_normal: ek.vec3,
    plane_pos: ek.vec3,
    sphere_pos: ek.vec3,
    sphere_radius: float,
) -> tuple[ek.float32, ek.vec3]:
    dist, pos = plane_sphere_geometry(plane_normal, plane_pos, sphere_pos, sphere_radius)
    return dist, pos


@ek.func
def sphere_sphere(
    pos1: ek.vec3,
    radius1: float,
    pos2: ek.vec3,
    radius2: float,
) -> tuple[ek.float32, ek.vec3, ek.vec3]:
    dist, pos, normal = sphere_sphere_geometry(pos1, radius1, pos2, radius2)
    return dist, pos, normal


@ek.func
def plane_ellipsoid(
    plane_normal: ek.vec3,
    plane_pos: ek.vec3,
    ellipsoid_pos: ek.vec3,
    ellipsoid_rot: ek.mat33,
    ellipsoid_size: ek.vec3,
) -> tuple[ek.float32, ek.vec3, ek.vec3]:
    dist, pos, normal = plane_ellipsoid_geometry(
        plane_normal,
        plane_pos,
        ellipsoid_pos,
        ellipsoid_rot,
        ellipsoid_size,
    )
    return dist, pos, normal


@ek.func
def sphere_box(
    sphere_pos: ek.vec3,
    sphere_radius: float,
    box_pos: ek.vec3,
    box_rot: ek.mat33,
    box_size: ek.vec3,
) -> tuple[ek.float32, ek.vec3, ek.vec3]:
    dist, pos, normal = sphere_box_geometry(sphere_pos, sphere_radius, box_pos, box_rot, box_size)
    return dist, pos, normal


@ek.func
def sphere_capsule(
    sphere_pos: ek.vec3,
    sphere_radius: float,
    capsule_pos: ek.vec3,
    capsule_axis: ek.vec3,
    capsule_radius: float,
    capsule_half_length: float,
) -> tuple[ek.float32, ek.vec3, ek.vec3]:
    dist, pos, normal = sphere_capsule_geometry(
        sphere_pos,
        sphere_radius,
        capsule_pos,
        capsule_axis,
        capsule_radius,
        capsule_half_length,
    )
    return dist, pos, normal


@ek.func
def sphere_cylinder(
    sphere_pos: ek.vec3,
    sphere_radius: float,
    cylinder_pos: ek.vec3,
    cylinder_axis: ek.vec3,
    cylinder_radius: float,
    cylinder_half_height: float,
) -> tuple[ek.float32, ek.vec3, ek.vec3]:
    dist, pos, normal = sphere_cylinder_geometry(
        sphere_pos,
        sphere_radius,
        cylinder_pos,
        cylinder_axis,
        cylinder_radius,
        cylinder_half_height,
    )
    return dist, pos, normal


@ek.func
def plane_box(
    plane_normal: ek.vec3,
    plane_pos: ek.vec3,
    box_pos: ek.vec3,
    box_rot: ek.mat33,
    box_size: ek.vec3,
) -> tuple[vec8, mat83f, ek.vec3]:
    dist = vec8()
    pos = mat83f()
    for i in range(8):
        corner_sign = _box_corner_sign(i)
        corner_dist, corner_pos, _ = _plane_box_corner(
            plane_normal,
            plane_pos,
            box_pos,
            box_rot,
            box_size,
            corner_sign,
        )
        dist[i] = corner_dist
        pos[i, 0] = corner_pos[0]
        pos[i, 1] = corner_pos[1]
        pos[i, 2] = corner_pos[2]
    return dist, pos, plane_normal


@ek.func
def plane_cylinder(
    plane_normal: ek.vec3,
    plane_pos: ek.vec3,
    cylinder_center: ek.vec3,
    cylinder_axis: ek.vec3,
    cylinder_radius: float,
    cylinder_half_height: float,
) -> tuple[ek.vec4, mat43, ek.vec3]:
    dist = ek.vec4()
    pos = mat43()
    for contact_id in range(4):
        contact_dist, contact_pos, contact_normal = _plane_cylinder_contact(
            plane_normal,
            plane_pos,
            cylinder_center,
            cylinder_axis,
            cylinder_radius,
            cylinder_half_height,
            contact_id,
        )
        dist[contact_id] = contact_dist
        pos[contact_id, 0] = contact_pos[0]
        pos[contact_id, 1] = contact_pos[1]
        pos[contact_id, 2] = contact_pos[2]
    return dist, pos, plane_normal


@ek.func
def capsule_box(
    capsule_pos: ek.vec3,
    capsule_axis: ek.vec3,
    capsule_radius: float,
    capsule_half_length: float,
    box_pos: ek.vec3,
    box_rot: ek.mat33,
    box_size: ek.vec3,
) -> tuple[ek.vec2, mat23, mat23]:
    dist1, pos1, normal1, dist2, pos2, normal2 = capsule_box_contacts(
        capsule_pos,
        capsule_axis,
        capsule_radius,
        capsule_half_length,
        box_pos,
        box_rot,
        box_size,
    )
    dist = ek.vec2(dist1, dist2)
    pos = mat23(pos1[0], pos1[1], pos1[2], pos2[0], pos2[1], pos2[2])
    normal = mat23(normal1[0], normal1[1], normal1[2], normal2[0], normal2[1], normal2[2])
    return dist, pos, normal


@ek.func
def capsule_capsule(
    cap1_pos: ek.vec3,
    cap1_axis: ek.vec3,
    cap1_radius: float,
    cap1_half_length: float,
    cap2_pos: ek.vec3,
    cap2_axis: ek.vec3,
    cap2_radius: float,
    cap2_half_length: float,
    margin: float,
) -> tuple[ek.vec2, mat23, mat23]:
    dist1, pos1, normal1, dist2, pos2, normal2 = capsule_capsule_contacts(
        cap1_pos,
        cap1_axis,
        cap1_radius,
        cap1_half_length,
        cap2_pos,
        cap2_axis,
        cap2_radius,
        cap2_half_length,
        margin,
    )
    dist = ek.vec2(dist1, dist2)
    pos = mat23(pos1[0], pos1[1], pos1[2], pos2[0], pos2[1], pos2[2])
    normal = mat23(normal1[0], normal1[1], normal1[2], normal2[0], normal2[1], normal2[2])
    return dist, pos, normal


@ek.func
def plane_capsule(
    plane_normal: ek.vec3,
    plane_pos: ek.vec3,
    capsule_pos: ek.vec3,
    capsule_axis: ek.vec3,
    capsule_radius: float,
    capsule_half_length: float,
) -> tuple[ek.vec2, mat23, ek.mat33]:
    dist1, dist2, pos1, pos2, frame = plane_capsule_contacts(
        plane_normal,
        plane_pos,
        capsule_pos,
        capsule_axis,
        capsule_radius,
        capsule_half_length,
    )
    dist = ek.vec2(dist1, dist2)
    pos = mat23(pos1[0], pos1[1], pos1[2], pos2[0], pos2[1], pos2[2])
    return dist, pos, frame


@ek.func
def box_box(
    box1_pos: ek.vec3,
    box1_rot: ek.mat33,
    box1_size: ek.vec3,
    box2_pos: ek.vec3,
    box2_rot: ek.mat33,
    box2_size: ek.vec3,
    margin: float,
) -> tuple[vec8, mat83f, mat83f]:
    dist = vec8()
    pos = mat83f()
    normal_out = mat83f()
    for i in range(8):
        dist[i] = MJ_MAXVAL

    best_dist, normal, axis, plane_coord, lo0, hi0, lo1, hi1 = _axis_aligned_box_box_setup(
        box1_pos,
        box1_rot,
        box1_size,
        box2_pos,
        box2_rot,
        box2_size,
        margin,
    )
    for i in range(4):
        contact_pos = _axis_aligned_box_box_pos(axis, plane_coord, lo0, hi0, lo1, hi1, i)
        dist[i] = best_dist
        pos[i, 0] = contact_pos[0]
        pos[i, 1] = contact_pos[1]
        pos[i, 2] = contact_pos[2]
        normal_out[i, 0] = normal[0]
        normal_out[i, 1] = normal[1]
        normal_out[i, 2] = normal[2]
    return dist, pos, normal_out


@ek.func
def sphere_triangle(
    sphere_pos: ek.vec3,
    sphere_radius: float,
    t1: ek.vec3,
    t2: ek.vec3,
    t3: ek.vec3,
    tri_radius: float,
) -> tuple[ek.float32, ek.vec3, ek.vec3]:
    dist, pos, normal = sphere_triangle_geometry(sphere_pos, sphere_radius, t1, t2, t3, tri_radius)
    return dist, pos, normal


@ek.func
def box_triangle(
    box_pos: ek.vec3,
    box_rot: ek.mat33,
    box_size: ek.vec3,
    t1: ek.vec3,
    t2: ek.vec3,
    t3: ek.vec3,
    tri_radius: float,
) -> tuple[ek.vec2, mat23, mat23]:
    dist, pos, normal = box_triangle_geometry(box_pos, box_rot, box_size, t1, t2, t3, tri_radius)
    return (
        ek.vec2(dist[0], dist[1]),
        mat23(pos[0, 0], pos[0, 1], pos[0, 2], pos[1, 0], pos[1, 1], pos[1, 2]),
        mat23(normal[0, 0], normal[0, 1], normal[0, 2], normal[1, 0], normal[1, 1], normal[1, 2]),
    )


@ek.func
def capsule_triangle(
    capsule_pos: ek.vec3,
    capsule_axis: ek.vec3,
    capsule_radius: float,
    capsule_half_length: float,
    t1: ek.vec3,
    t2: ek.vec3,
    t3: ek.vec3,
    tri_radius: float,
) -> tuple[ek.vec2, mat23, mat23]:
    dist, pos, normal = capsule_triangle_geometry(
        capsule_pos,
        capsule_axis,
        capsule_radius,
        capsule_half_length,
        t1,
        t2,
        t3,
        tri_radius,
    )
    return (
        ek.vec2(dist[0], dist[1]),
        mat23(pos[0, 0], pos[0, 1], pos[0, 2], pos[1, 0], pos[1, 1], pos[1, 2]),
        mat23(normal[0, 0], normal[0, 1], normal[0, 2], normal[1, 0], normal[1, 1], normal[1, 2]),
    )


@ek.func
def cylinder_triangle(
    cylinder_pos: ek.vec3,
    cylinder_axis: ek.vec3,
    cylinder_radius: float,
    cylinder_half_height: float,
    t1: ek.vec3,
    t2: ek.vec3,
    t3: ek.vec3,
    tri_radius: float,
) -> tuple[ek.vec2, mat23, mat23]:
    dist, pos, normal = cylinder_triangle_geometry(
        cylinder_pos,
        cylinder_axis,
        cylinder_radius,
        cylinder_half_height,
        t1,
        t2,
        t3,
        tri_radius,
    )
    return (
        ek.vec2(dist[0], dist[1]),
        mat23(pos[0, 0], pos[0, 1], pos[0, 2], pos[1, 0], pos[1, 1], pos[1, 2]),
        mat23(normal[0, 0], normal[0, 1], normal[0, 2], normal[1, 0], normal[1, 1], normal[1, 2]),
    )
