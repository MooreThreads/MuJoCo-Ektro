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
from mujoco_ektro._src.collision_core import CollisionContext
from mujoco_ektro._src.collision_core import Geom
from mujoco_ektro._src.collision_core import contact_params
from mujoco_ektro._src.collision_core import geom_collision_pair
from mujoco_ektro._src.collision_core import write_contact
from mujoco_ektro._src.math import closest_segment_point
from mujoco_ektro._src.math import make_frame
from mujoco_ektro._src.math import normalize_with_norm
from mujoco_ektro._src.math import safe_div
from mujoco_ektro._src.math import upper_trid_index
from mujoco_ektro._src.types import Data
from mujoco_ektro._src.types import GeomType
from mujoco_ektro._src.types import MJ_MAXVAL
from mujoco_ektro._src.types import MJ_MINVAL
from mujoco_ektro._src.types import Model
from mujoco_ektro._src.types import mat23
from mujoco_ektro._src.types import mat43
from mujoco_ektro._src.types import vec5
from mujoco_ektro._src.warp_util import cache_kernel
from mujoco_ektro._src.warp_util import event_scope

@ek.func
def _mat43_get_row_primitive(mat: mat43, row: int) -> ek.vec3:
    return ek.vec3(mat[row, 0], mat[row, 1], mat[row, 2])


@ek.func
def _mat43_set_row_primitive(mat: mat43, row: int, value: ek.vec3) -> mat43:
    mat[row, 0] = value[0]
    mat[row, 1] = value[1]
    mat[row, 2] = value[2]
    return mat


@ek.func
def _vec4i_set(value: ek.vec4i, index: int, item: int) -> ek.vec4i:
    if index == 0:
        return ek.vec4i(item, value[1], value[2], value[3])
    if index == 1:
        return ek.vec4i(value[0], item, value[2], value[3])
    if index == 2:
        return ek.vec4i(value[0], value[1], item, value[3])
    return ek.vec4i(value[0], value[1], value[2], item)


@ek.func
def _vec4_set(value: ek.vec4, index: int, item: float) -> ek.vec4:
    if index == 0:
        return ek.vec4(item, value[1], value[2], value[3])
    if index == 1:
        return ek.vec4(value[0], item, value[2], value[3])
    if index == 2:
        return ek.vec4(value[0], value[1], item, value[3])
    return ek.vec4(value[0], value[1], value[2], item)


@ek.func
def plane_sphere_geometry(
    plane_normal: ek.vec3,
    plane_pos: ek.vec3,
    sphere_pos: ek.vec3,
    sphere_radius: float,
) -> tuple[ek.float32, ek.vec3]:
    dist = ek.math.dot(sphere_pos - plane_pos, plane_normal) - sphere_radius
    pos = sphere_pos - plane_normal * (sphere_radius + 0.5 * dist)
    return dist, pos


@ek.func
def plane_convex(plane_normal: ek.vec3, plane_pos: ek.vec3, convex: Geom) -> tuple[ek.vec4, mat43, ek.vec3]:
    huge = ek.float32(1.0e6)
    contact_dist = ek.vec4(MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL)
    contact_pos = mat43()
    contact_count = 0

    plane_pos_local = ek.math.transpose(convex.rot) @ (plane_pos - convex.pos)
    n = ek.math.transpose(convex.rot) @ plane_normal
    indices = ek.vec4i(-1, -1, -1, -1)

    max_support = ek.float32(-huge)
    a = ek.vec3()
    for i in range(convex.vertnum):
        vert = convex.vert[convex.vertadr + i]
        support = ek.math.dot(plane_pos_local - vert, n)
        if support > max_support:
            max_support = support
            indices = _vec4i_set(indices, 0, i)
            a = vert

    if max_support < 0.0:
        return contact_dist, contact_pos, plane_normal

    threshold = max_support - 1.0e-3

    b_dist = ek.float32(-huge)
    b = ek.vec3()
    for i in range(convex.vertnum):
        vert = convex.vert[convex.vertadr + i]
        support = ek.math.dot(plane_pos_local - vert, n)
        dist_mask = ek.float32(-huge)
        if support > threshold:
            dist_mask = 0.0
        diff = a - vert
        dist = ek.math.dot(diff, diff) + dist_mask
        if dist > b_dist:
            indices = _vec4i_set(indices, 1, i)
            b_dist = dist
            b = vert

    ab = ek.math.cross(n, a - b)
    c_dist = ek.float32(-huge)
    c = ek.vec3()
    for i in range(convex.vertnum):
        vert = convex.vert[convex.vertadr + i]
        support = ek.math.dot(plane_pos_local - vert, n)
        dist_mask = ek.float32(-huge)
        if support > threshold:
            dist_mask = 0.0
        ap = a - vert
        dist = ek.math.abs(ek.math.dot(ap, ab)) + dist_mask
        if dist > c_dist:
            indices = _vec4i_set(indices, 2, i)
            c_dist = dist
            c = vert

    ac = ek.math.cross(n, a - c)
    bc = ek.math.cross(n, b - c)
    d_dist = ek.float32(-huge)
    for i in range(convex.vertnum):
        vert = convex.vert[convex.vertadr + i]
        support = ek.math.dot(plane_pos_local - vert, n)
        dist_mask = ek.float32(-huge)
        if support > threshold:
            dist_mask = 0.0
        ap = a - vert
        bp = b - vert
        dist_ap = ek.math.abs(ek.math.dot(ap, ac)) + dist_mask
        dist_bp = ek.math.abs(ek.math.dot(bp, bc)) + dist_mask
        if dist_ap + dist_bp > d_dist:
            indices = _vec4i_set(indices, 3, i)
            d_dist = dist_ap + dist_bp

    for idx_rev in range(4):
        idx_pos = 3 - idx_rev
        idx = indices[idx_pos]
        count = 0
        for j in range(idx_pos + 1):
            if indices[j] == idx:
                count += 1

        if count == 1 and idx >= 0 and contact_count < 4:
            local_pos = convex.vert[convex.vertadr + idx]
            world_pos = convex.pos + convex.rot @ local_pos
            support = ek.math.dot(plane_pos_local - local_pos, n)
            dist = -support
            world_pos = world_pos - 0.5 * dist * plane_normal
            contact_dist = _vec4_set(contact_dist, contact_count, dist)
            contact_pos = _mat43_set_row_primitive(contact_pos, contact_count, world_pos)
            contact_count += 1

    return contact_dist, contact_pos, plane_normal


@ek.func
def sphere_sphere_geometry(
    pos1: ek.vec3,
    radius1: float,
    pos2: ek.vec3,
    radius2: float,
) -> tuple[ek.float32, ek.vec3, ek.vec3]:
    direction = pos2 - pos1
    center_dist = ek.math.length(direction)
    normal = ek.vec3(1.0, 0.0, 0.0)
    if center_dist != 0.0:
        normal = direction / center_dist
    dist = center_dist - (radius1 + radius2)
    pos = pos1 + normal * (radius1 + 0.5 * dist)
    return dist, pos, normal


@ek.func
def plane_capsule_contacts(
    plane_normal: ek.vec3,
    plane_pos: ek.vec3,
    capsule_pos: ek.vec3,
    capsule_axis: ek.vec3,
    capsule_radius: float,
    capsule_half_length: float,
) -> tuple[ek.float32, ek.float32, ek.vec3, ek.vec3, ek.mat33]:
    normal = plane_normal
    tangent, tangent_norm = normalize_with_norm(capsule_axis - normal * ek.math.dot(normal, capsule_axis))

    if tangent_norm < 0.5:
        if -0.5 < normal[1] and normal[1] < 0.5:
            tangent = ek.vec3(0.0, 1.0, 0.0)
        else:
            tangent = ek.vec3(0.0, 0.0, 1.0)

    bitangent = ek.math.cross(normal, tangent)
    frame = ek.mat33(
        normal[0],
        normal[1],
        normal[2],
        tangent[0],
        tangent[1],
        tangent[2],
        bitangent[0],
        bitangent[1],
        bitangent[2],
    )

    segment = capsule_axis * capsule_half_length
    dist1, pos1 = plane_sphere_geometry(normal, plane_pos, capsule_pos + segment, capsule_radius)
    dist2, pos2 = plane_sphere_geometry(normal, plane_pos, capsule_pos - segment, capsule_radius)
    return dist1, dist2, pos1, pos2, frame


@ek.func
def plane_ellipsoid_geometry(
    plane_normal: ek.vec3,
    plane_pos: ek.vec3,
    ellipsoid_pos: ek.vec3,
    ellipsoid_rot: ek.mat33,
    ellipsoid_size: ek.vec3,
) -> tuple[ek.float32, ek.vec3, ek.vec3]:
    local_normal = ek.math.transpose(ellipsoid_rot) @ plane_normal
    scaled_normal = ek.math.cw_mul(local_normal, ellipsoid_size)
    sphere_support = -ek.math.normalize(scaled_normal)
    pos = ellipsoid_pos + ellipsoid_rot @ ek.math.cw_mul(sphere_support, ellipsoid_size)
    dist = ek.math.dot(plane_normal, pos - plane_pos)
    pos = pos - plane_normal * dist * 0.5
    return dist, pos, plane_normal


@ek.func
def _plane_box_corner(
    plane_normal: ek.vec3,
    plane_pos: ek.vec3,
    box_pos: ek.vec3,
    box_rot: ek.mat33,
    box_size: ek.vec3,
    corner_sign: ek.vec3,
) -> tuple[ek.float32, ek.vec3, ek.vec3]:
    center_dist = ek.math.dot(box_pos - plane_pos, plane_normal)
    local_corner = ek.math.cw_mul(corner_sign, box_size)
    corner = box_rot @ local_corner
    cdist = center_dist + ek.math.dot(plane_normal, corner)
    pos = corner + box_pos - plane_normal * cdist * 0.5
    return cdist, pos, plane_normal


@ek.func
def _plane_cylinder_contact(
    plane_normal: ek.vec3,
    plane_pos: ek.vec3,
    cylinder_center: ek.vec3,
    cylinder_axis: ek.vec3,
    cylinder_radius: float,
    cylinder_half_height: float,
    contact_id: int,
) -> tuple[ek.float32, ek.vec3, ek.vec3]:
    n = plane_normal
    axis = cylinder_axis

    prjaxis = ek.math.dot(n, axis)
    if prjaxis > 0.0:
        axis = -axis
        prjaxis = -prjaxis

    dist0 = ek.math.dot(cylinder_center - plane_pos, n)
    vec = axis * prjaxis - n
    len_sqr = ek.math.dot(vec, vec)
    if len_sqr >= 1.0e-12:
        vec = vec * safe_div(cylinder_radius, ek.math.sqrt(len_sqr))
    else:
        vec = ek.vec3(1.0, 0.0, 0.0) * cylinder_radius

    prjvec = ek.math.dot(vec, n)
    axis = axis * cylinder_half_height
    prjaxis = prjaxis * cylinder_half_height

    dist = dist0 + prjaxis + prjvec
    pos = cylinder_center + vec + axis - n * (dist * 0.5)

    if contact_id == 1:
        dist = dist0 - prjaxis + prjvec
        pos = cylinder_center + vec - axis - n * (dist * 0.5)
    elif contact_id == 2 or contact_id == 3:
        dist = dist0 + prjaxis - prjvec * 0.5
        vec1 = ek.math.cross(vec, axis)
        vec1 = ek.math.normalize(vec1) * (cylinder_radius * ek.math.sqrt(3.0) * 0.5)
        pos = cylinder_center + vec1 + axis - vec * 0.5 - n * (dist * 0.5)
        if contact_id == 3:
            pos = cylinder_center - vec1 + axis - vec * 0.5 - n * (dist * 0.5)

    return dist, pos, n


@ek.func
def sphere_box_geometry(
    sphere_pos: ek.vec3,
    sphere_radius: float,
    box_pos: ek.vec3,
    box_rot: ek.mat33,
    box_size: ek.vec3,
) -> tuple[ek.float32, ek.vec3, ek.vec3]:
    center = ek.math.transpose(box_rot) @ (sphere_pos - box_pos)
    clamped = ek.vec3(
        ek.math.clamp(center[0], -box_size[0], box_size[0]),
        ek.math.clamp(center[1], -box_size[1], box_size[1]),
        ek.math.clamp(center[2], -box_size[2], box_size[2]),
    )
    clamped_dir, dist = normalize_with_norm(clamped - center)

    pos = ek.vec3(0.0, 0.0, 0.0)
    contact_normal = ek.vec3(0.0, 0.0, 0.0)
    contact_distance = ek.float32(0.0)

    if dist <= MJ_MINVAL:
        closest = 2.0 * (box_size[0] + box_size[1] + box_size[2])
        nearest = ek.vec3(1.0, 0.0, 0.0)

        face_dist = ek.math.abs(-box_size[0] - center[0])
        if closest > face_dist:
            closest = face_dist
            nearest = ek.vec3(1.0, 0.0, 0.0)

        face_dist = ek.math.abs(box_size[0] - center[0])
        if closest > face_dist:
            closest = face_dist
            nearest = ek.vec3(-1.0, 0.0, 0.0)

        face_dist = ek.math.abs(-box_size[1] - center[1])
        if closest > face_dist:
            closest = face_dist
            nearest = ek.vec3(0.0, 1.0, 0.0)

        face_dist = ek.math.abs(box_size[1] - center[1])
        if closest > face_dist:
            closest = face_dist
            nearest = ek.vec3(0.0, -1.0, 0.0)

        face_dist = ek.math.abs(-box_size[2] - center[2])
        if closest > face_dist:
            closest = face_dist
            nearest = ek.vec3(0.0, 0.0, 1.0)

        face_dist = ek.math.abs(box_size[2] - center[2])
        if closest > face_dist:
            closest = face_dist
            nearest = ek.vec3(0.0, 0.0, -1.0)

        pos = center + nearest * (sphere_radius - closest) * 0.5
        contact_normal = box_rot @ nearest
        contact_distance = -closest - sphere_radius
    else:
        deepest = center + clamped_dir * sphere_radius
        pos = (clamped + deepest) * 0.5
        contact_normal = box_rot @ clamped_dir
        contact_distance = dist - sphere_radius

    contact_position = box_pos + box_rot @ pos
    return contact_distance, contact_position, contact_normal


@ek.func
def _vec3_set_component(v: ek.vec3, index: int, value: float) -> ek.vec3:
    if index == 0:
        return ek.vec3(value, v[1], v[2])
    if index == 1:
        return ek.vec3(v[0], value, v[2])
    return ek.vec3(v[0], v[1], value)


@ek.func
def _box_corner_sign(index: int) -> ek.vec3:
    sx = ek.float32(-1.0)
    sy = ek.float32(-1.0)
    sz = ek.float32(-1.0)
    if (index & 1) != 0:
        sx = 1.0
    if (index & 2) != 0:
        sy = 1.0
    if (index & 4) != 0:
        sz = 1.0
    return ek.vec3(sx, sy, sz)


@ek.func
def _mat33_is_identity(value: ek.mat33) -> bool:
    return (
        value[0, 0] == 1.0
        and value[0, 1] == 0.0
        and value[0, 2] == 0.0
        and value[1, 0] == 0.0
        and value[1, 1] == 1.0
        and value[1, 2] == 0.0
        and value[2, 0] == 0.0
        and value[2, 1] == 0.0
        and value[2, 2] == 1.0
    )


@ek.func
def _axis_aligned_box_box_setup(
    box1_pos: ek.vec3,
    box1_rot: ek.mat33,
    box1_size: ek.vec3,
    box2_pos: ek.vec3,
    box2_rot: ek.mat33,
    box2_size: ek.vec3,
    margin: float,
) -> tuple[ek.float32, ek.vec3, int, ek.float32, ek.float32, ek.float32, ek.float32, ek.float32]:
    dist = ek.float32(MJ_MAXVAL)
    normal = ek.vec3(0.0, 0.0, 1.0)
    axis = 2
    plane_coord = ek.float32(0.0)
    lo0 = ek.float32(0.0)
    hi0 = ek.float32(0.0)
    lo1 = ek.float32(0.0)
    hi1 = ek.float32(0.0)

    if not _mat33_is_identity(box1_rot) or not _mat33_is_identity(box2_rot):
        return dist, normal, axis, plane_coord, lo0, hi0, lo1, hi1

    min1 = box1_pos - box1_size
    max1 = box1_pos + box1_size
    min2 = box2_pos - box2_size
    max2 = box2_pos + box2_size

    overlap_min = ek.vec3(
        ek.math.max(min1[0], min2[0]),
        ek.math.max(min1[1], min2[1]),
        ek.math.max(min1[2], min2[2]),
    )
    overlap_max = ek.vec3(
        ek.math.min(max1[0], max2[0]),
        ek.math.min(max1[1], max2[1]),
        ek.math.min(max1[2], max2[2]),
    )
    overlap = overlap_max - overlap_min

    if overlap[0] < -margin or overlap[1] < -margin or overlap[2] < -margin:
        return dist, normal, axis, plane_coord, lo0, hi0, lo1, hi1

    axis = 0
    depth = overlap[0]
    if overlap[1] < depth:
        axis = 1
        depth = overlap[1]
    if overlap[2] < depth:
        axis = 2
        depth = overlap[2]

    sign = ek.float32(1.0)
    if axis == 0:
        if box2_pos[0] < box1_pos[0]:
            sign = -1.0
        normal = ek.vec3(sign, 0.0, 0.0)
        plane1 = box1_pos[0] + sign * box1_size[0]
        plane2 = box2_pos[0] - sign * box2_size[0]
        plane_coord = 0.5 * (plane1 + plane2)
        lo0 = overlap_min[1]
        hi0 = overlap_max[1]
        lo1 = overlap_min[2]
        hi1 = overlap_max[2]
    elif axis == 1:
        if box2_pos[1] < box1_pos[1]:
            sign = -1.0
        normal = ek.vec3(0.0, sign, 0.0)
        plane1 = box1_pos[1] + sign * box1_size[1]
        plane2 = box2_pos[1] - sign * box2_size[1]
        plane_coord = 0.5 * (plane1 + plane2)
        lo0 = overlap_min[0]
        hi0 = overlap_max[0]
        lo1 = overlap_min[2]
        hi1 = overlap_max[2]
    else:
        if box2_pos[2] < box1_pos[2]:
            sign = -1.0
        normal = ek.vec3(0.0, 0.0, sign)
        plane1 = box1_pos[2] + sign * box1_size[2]
        plane2 = box2_pos[2] - sign * box2_size[2]
        plane_coord = 0.5 * (plane1 + plane2)
        lo0 = overlap_min[0]
        hi0 = overlap_max[0]
        lo1 = overlap_min[1]
        hi1 = overlap_max[1]

    dist = -depth
    return dist, normal, axis, plane_coord, lo0, hi0, lo1, hi1


@ek.func
def _axis_aligned_box_box_pos(
    axis: int,
    plane_coord: float,
    lo0: float,
    hi0: float,
    lo1: float,
    hi1: float,
    contact_id: int,
) -> ek.vec3:
    c0 = lo0
    c1 = lo1
    if (contact_id & 1) != 0:
        c0 = hi0
    if (contact_id & 2) != 0:
        c1 = hi1

    if axis == 0:
        return ek.vec3(plane_coord, c0, c1)
    if axis == 1:
        return ek.vec3(c0, plane_coord, c1)
    return ek.vec3(c0, c1, plane_coord)


@ek.func
def capsule_box_contacts(
    capsule_pos: ek.vec3,
    capsule_axis: ek.vec3,
    capsule_radius: float,
    capsule_half_length: float,
    box_pos: ek.vec3,
    box_rot: ek.mat33,
    box_size: ek.vec3,
) -> tuple[ek.float32, ek.vec3, ek.vec3, ek.float32, ek.vec3, ek.vec3]:
    box_rot_t = ek.math.transpose(box_rot)
    pos = box_rot_t @ (capsule_pos - box_pos)
    axis = box_rot_t @ capsule_axis
    halfaxis = axis * capsule_half_length

    axisdir = 0
    if halfaxis[0] > 0.0:
        axisdir += 1
    if halfaxis[1] > 0.0:
        axisdir += 2
    if halfaxis[2] > 0.0:
        axisdir += 4

    bestdist = ek.float32(1.0e32)
    bestsegmentpos = ek.float32(-12.0)
    cltype = -4
    clface = -12
    clcorner = -123
    cledge = -123
    bestboxpos = ek.float32(0.0)

    for endpoint_id in range(2):
        endpoint_sign = ek.float32(-1.0)
        candidate_cltype = -3
        if endpoint_id == 1:
            endpoint_sign = 1.0
            candidate_cltype = -1

        axis_tip = pos + halfaxis * endpoint_sign
        box_point = axis_tip
        n_out = 0
        ax_out = -1

        for j in range(3):
            if box_point[j] < -box_size[j]:
                n_out += 1
                ax_out = j
                box_point = _vec3_set_component(box_point, j, -box_size[j])
            elif box_point[j] > box_size[j]:
                n_out += 1
                ax_out = j
                box_point = _vec3_set_component(box_point, j, box_size[j])

        if n_out <= 1:
            diff = box_point - axis_tip
            dist = ek.math.dot(diff, diff)
            if dist < bestdist:
                bestdist = dist
                bestsegmentpos = endpoint_sign
                cltype = candidate_cltype
                clface = ax_out

    for i in range(8):
        for j in range(3):
            if (i & (1 << j)) != 0:
                continue

            box_pt = ek.math.cw_mul(_box_corner_sign(i), box_size)
            box_pt = _vec3_set_component(box_pt, j, 0.0)
            dif = box_pt - pos

            u = -box_size[j] * dif[j]
            v = ek.math.dot(halfaxis, dif)
            ma = box_size[j] * box_size[j]
            mb = -box_size[j] * halfaxis[j]
            mc = capsule_half_length * capsule_half_length
            det = ma * mc - mb * mb
            if ek.math.abs(det) < MJ_MINVAL:
                continue

            inv_det = 1.0 / det
            x1 = (mc * u - mb * v) * inv_det
            x2 = (ma * v - mb * u) * inv_det
            s1 = 1
            s2 = 1

            if x1 > 1.0:
                x1 = 1.0
                s1 = 2
                x2 = safe_div(v - mb, mc)
            elif x1 < -1.0:
                x1 = -1.0
                s1 = 0
                x2 = safe_div(v + mb, mc)

            if x2 > 1.0:
                x2 = 1.0
                s2 = 2
                x1 = safe_div(u - mb, ma)
            elif x2 < -1.0:
                x2 = -1.0
                s2 = 0
                x1 = safe_div(u + mb, ma)

            if x1 > 1.0:
                x1 = 1.0
                s1 = 2
            elif x1 < -1.0:
                x1 = -1.0
                s1 = 0

            dif = dif - halfaxis * x2
            dif = _vec3_set_component(dif, j, dif[j] + box_size[j] * x1)
            ct = s1 * 3 + s2

            dif_sq = ek.math.dot(dif, dif)
            if dif_sq < bestdist - MJ_MINVAL:
                bestdist = dif_sq
                bestsegmentpos = x2
                bestboxpos = x1
                c2 = ct // 6
                clcorner = i + (1 << j) * c2
                cledge = j
                cltype = ct

    if cltype == -4:
        return (
            ek.float32(MJ_MAXVAL),
            ek.vec3(0.0, 0.0, 0.0),
            ek.vec3(0.0, 0.0, 0.0),
            ek.float32(MJ_MAXVAL),
            ek.vec3(0.0, 0.0, 0.0),
            ek.vec3(0.0, 0.0, 0.0),
        )

    secondpos = ek.float32(-4.0)

    if cltype >= 0 and cltype // 3 != 1:
        c1 = axisdir ^ clcorner
        if c1 != 0 and c1 != 7:
            mul = 1
            if c1 == 1 or c1 == 2 or c1 == 4:
                mul = 1
            else:
                mul = -1
                c1 = 7 - c1

            ax = 0
            ax1 = 1
            ax2 = 2
            if c1 == 2:
                ax = 1
                ax1 = 2
                ax2 = 0
            elif c1 == 4:
                ax = 2
                ax1 = 0
                ax2 = 1

            if axis[ax] * axis[ax] > 0.5:
                m = 2.0 * safe_div(box_size[ax], ek.math.abs(halfaxis[ax]))
                secondpos = ek.math.min(1.0 - ek.float32(mul) * bestsegmentpos, m)
            else:
                m1 = safe_div(box_size[ax1], ek.math.abs(halfaxis[ax1]))
                m2 = safe_div(box_size[ax2], ek.math.abs(halfaxis[ax2]))
                m = 2.0 * ek.math.min(m1, m2)
                secondpos = -ek.math.min(1.0 + ek.float32(mul) * bestsegmentpos, m)

            secondpos = secondpos * ek.float32(mul)

    elif cltype >= 0 and cltype // 3 == 1:
        c1 = axisdir ^ clcorner
        c1 = c1 & (7 - (1 << cledge))

        if c1 == 1 or c1 == 2 or c1 == 4:
            ax = cledge
            ax1 = 1
            ax2 = 2
            if cledge == 1:
                ax1 = 2
                ax2 = 0
            elif cledge == 2:
                ax1 = 0
                ax2 = 1

            if ek.math.abs(axis[ax1]) > ek.math.abs(axis[ax2]):
                ax1 = ax2
            ax2 = 3 - ax - ax1

            mul = 1
            if (c1 & (1 << ax2)) != 0:
                mul = 1
                secondpos = 1.0 - bestsegmentpos
            else:
                mul = -1
                secondpos = 1.0 + bestsegmentpos

            e1 = 2.0 * safe_div(box_size[ax2], ek.math.abs(halfaxis[ax2]))
            secondpos = ek.math.min(e1, secondpos)

            e2 = 1.0 + bestboxpos
            if ((axisdir & (1 << ax)) != 0) == ((c1 & (1 << ax2)) != 0):
                e2 = 1.0 - bestboxpos

            e1 = box_size[ax] * safe_div(e2, ek.math.abs(halfaxis[ax]))
            secondpos = ek.math.min(e1, secondpos)
            secondpos = secondpos * ek.float32(mul)

    elif clface != -1:
        mul = 1
        if cltype != -3:
            mul = -1
        secondpos = 2.0

        tmp1 = pos - halfaxis * ek.float32(mul)
        for i in range(3):
            if i != clface:
                ha_r = safe_div(ek.float32(mul), halfaxis[i])
                e1 = (box_size[i] - tmp1[i]) * ha_r
                if 0.0 < e1 and e1 < secondpos:
                    secondpos = e1

                e1 = (-box_size[i] - tmp1[i]) * ha_r
                if 0.0 < e1 and e1 < secondpos:
                    secondpos = e1

        secondpos = secondpos * ek.float32(mul)

    s1_pos_l = pos + halfaxis * bestsegmentpos
    s1_pos_g = box_rot @ s1_pos_l + box_pos
    dist1, pos1, normal1 = sphere_box_geometry(s1_pos_g, capsule_radius, box_pos, box_rot, box_size)

    dist2 = ek.float32(MJ_MAXVAL)
    pos2 = ek.vec3(0.0, 0.0, 0.0)
    normal2 = ek.vec3(0.0, 0.0, 0.0)
    if secondpos > -3.0:
        s2_pos_l = pos + halfaxis * (secondpos + bestsegmentpos)
        s2_pos_g = box_rot @ s2_pos_l + box_pos
        dist2, pos2, normal2 = sphere_box_geometry(s2_pos_g, capsule_radius, box_pos, box_rot, box_size)

    return dist1, pos1, normal1, dist2, pos2, normal2


@ek.func
def capsule_box_endpoint(
    capsule_pos: ek.vec3,
    capsule_axis: ek.vec3,
    capsule_radius: float,
    capsule_half_length: float,
    box_pos: ek.vec3,
    box_rot: ek.mat33,
    box_size: ek.vec3,
) -> tuple[ek.float32, ek.vec3, ek.vec3, ek.float32, ek.vec3, ek.vec3]:
    endpoint = capsule_axis * capsule_half_length
    dist1, pos1, normal1 = sphere_box_geometry(
        capsule_pos + endpoint,
        capsule_radius,
        box_pos,
        box_rot,
        box_size,
    )
    dist2, pos2, normal2 = sphere_box_geometry(
        capsule_pos - endpoint,
        capsule_radius,
        box_pos,
        box_rot,
        box_size,
    )
    return dist1, pos1, normal1, dist2, pos2, normal2


@ek.func
def sphere_capsule_geometry(
    sphere_pos: ek.vec3,
    sphere_radius: float,
    capsule_pos: ek.vec3,
    capsule_axis: ek.vec3,
    capsule_radius: float,
    capsule_half_length: float,
) -> tuple[ek.float32, ek.vec3, ek.vec3]:
    segment = capsule_axis * capsule_half_length
    pt = closest_segment_point(capsule_pos - segment, capsule_pos + segment, sphere_pos)
    dist, pos, normal = sphere_sphere_geometry(sphere_pos, sphere_radius, pt, capsule_radius)
    return dist, pos, normal


@ek.func
def sphere_cylinder_geometry(
    sphere_pos: ek.vec3,
    sphere_radius: float,
    cylinder_pos: ek.vec3,
    cylinder_axis: ek.vec3,
    cylinder_radius: float,
    cylinder_half_height: float,
) -> tuple[ek.float32, ek.vec3, ek.vec3]:
    vec = sphere_pos - cylinder_pos
    x = ek.math.dot(vec, cylinder_axis)

    a_proj = cylinder_axis * x
    p_proj = vec - a_proj
    p_proj_sqr = ek.math.dot(p_proj, p_proj)

    collide_side = ek.math.abs(x) < cylinder_half_height
    collide_cap = p_proj_sqr < cylinder_radius * cylinder_radius

    if collide_side and collide_cap:
        dist_cap = cylinder_half_height - ek.math.abs(x)
        dist_radius = cylinder_radius - ek.math.sqrt(p_proj_sqr)

        if dist_cap < dist_radius:
            collide_side = False
        else:
            collide_cap = False

    dist = ek.float32(0.0)
    pos = ek.vec3(0.0, 0.0, 0.0)
    normal = ek.vec3(0.0, 0.0, 0.0)

    if collide_side:
        pos_target = cylinder_pos + a_proj
        dist, pos, normal = sphere_sphere_geometry(sphere_pos, sphere_radius, pos_target, cylinder_radius)
    elif collide_cap:
        pos_cap = cylinder_pos - cylinder_axis * cylinder_half_height
        plane_normal = -cylinder_axis
        if x > 0.0:
            pos_cap = cylinder_pos + cylinder_axis * cylinder_half_height
            plane_normal = cylinder_axis

        dist, pos = plane_sphere_geometry(plane_normal, pos_cap, sphere_pos, sphere_radius)
        normal = -plane_normal
    else:
        inv_len = safe_div(1.0, ek.math.sqrt(p_proj_sqr))
        p_proj = p_proj * (cylinder_radius * inv_len)

        cap_offset = cylinder_axis * (ek.math.sign(x) * cylinder_half_height)
        pos_corner = cylinder_pos + cap_offset + p_proj

        dist, pos, normal = sphere_sphere_geometry(sphere_pos, sphere_radius, pos_corner, 0.0)

    return dist, pos, normal


@ek.func
def _capsule_capsule_store_contact(
    contact_count: int,
    dist: float,
    pos: ek.vec3,
    normal: ek.vec3,
    dist1: float,
    pos1: ek.vec3,
    normal1: ek.vec3,
    dist2: float,
    pos2: ek.vec3,
    normal2: ek.vec3,
) -> tuple[int, ek.float32, ek.vec3, ek.vec3, ek.float32, ek.vec3, ek.vec3]:
    if contact_count == 0:
        dist1 = dist
        pos1 = pos
        normal1 = normal
    elif contact_count == 1:
        dist2 = dist
        pos2 = pos
        normal2 = normal
    contact_count += 1
    return contact_count, dist1, pos1, normal1, dist2, pos2, normal2


@ek.func
def capsule_capsule_contacts(
    cap1_pos: ek.vec3,
    cap1_axis: ek.vec3,
    cap1_radius: float,
    cap1_half_length: float,
    cap2_pos: ek.vec3,
    cap2_axis: ek.vec3,
    cap2_radius: float,
    cap2_half_length: float,
    margin: float,
) -> tuple[ek.float32, ek.vec3, ek.vec3, ek.float32, ek.vec3, ek.vec3]:
    dist1 = ek.float32(MJ_MAXVAL)
    pos1 = ek.vec3(0.0, 0.0, 0.0)
    normal1 = ek.vec3(0.0, 0.0, 0.0)
    dist2 = ek.float32(MJ_MAXVAL)
    pos2 = ek.vec3(0.0, 0.0, 0.0)
    normal2 = ek.vec3(0.0, 0.0, 0.0)

    axis1 = cap1_axis * cap1_half_length
    axis2 = cap2_axis * cap2_half_length
    diff = cap1_pos - cap2_pos

    ma = ek.math.dot(axis1, axis1)
    mb = -ek.math.dot(axis1, axis2)
    mc = ek.math.dot(axis2, axis2)
    u = -ek.math.dot(axis1, diff)
    v = ek.math.dot(axis2, diff)
    det = ma * mc - mb * mb

    if ek.math.abs(det) >= MJ_MINVAL:
        inv_det = 1.0 / det
        x1 = (mc * u - mb * v) * inv_det
        x2 = (ma * v - mb * u) * inv_det

        if x1 > 1.0:
            x1 = 1.0
            x2 = (v - mb) / mc
        elif x1 < -1.0:
            x1 = -1.0
            x2 = (v + mb) / mc

        if x2 > 1.0:
            x2 = 1.0
            x1 = ek.math.clamp((u - mb) / ma, -1.0, 1.0)
        elif x2 < -1.0:
            x2 = -1.0
            x1 = ek.math.clamp((u + mb) / ma, -1.0, 1.0)

        vec1 = cap1_pos + axis1 * x1
        vec2 = cap2_pos + axis2 * x2
        dist, pos, normal = sphere_sphere_geometry(vec1, cap1_radius, vec2, cap2_radius)
        if dist <= margin:
            dist1 = dist
            pos1 = pos
            normal1 = normal
    else:
        contact_count = 0

        vec1 = cap1_pos + axis1
        x2 = ek.math.clamp((v - mb) / mc, -1.0, 1.0)
        vec2 = cap2_pos + axis2 * x2
        dist, pos, normal = sphere_sphere_geometry(vec1, cap1_radius, vec2, cap2_radius)
        if dist <= margin:
            dist1 = dist
            pos1 = pos
            normal1 = normal
            contact_count = 1

        vec1 = cap1_pos - axis1
        x2 = ek.math.clamp((v + mb) / mc, -1.0, 1.0)
        vec2 = cap2_pos + axis2 * x2
        dist, pos, normal = sphere_sphere_geometry(vec1, cap1_radius, vec2, cap2_radius)
        if dist <= margin:
            if contact_count == 0:
                dist1 = dist
                pos1 = pos
                normal1 = normal
            else:
                dist2 = dist
                pos2 = pos
                normal2 = normal
            contact_count = contact_count + 1

        if contact_count < 2:
            vec2 = cap2_pos + axis2
            x1 = ek.math.clamp((u - mb) / ma, -1.0, 1.0)
            vec1 = cap1_pos + axis1 * x1
            dist, pos, normal = sphere_sphere_geometry(vec1, cap1_radius, vec2, cap2_radius)
            if dist <= margin:
                if contact_count == 0:
                    dist1 = dist
                    pos1 = pos
                    normal1 = normal
                else:
                    dist2 = dist
                    pos2 = pos
                    normal2 = normal
                contact_count = contact_count + 1

        if contact_count < 2:
            vec2 = cap2_pos - axis2
            x1 = ek.math.clamp((u + mb) / ma, -1.0, 1.0)
            vec1 = cap1_pos + axis1 * x1
            dist, pos, normal = sphere_sphere_geometry(vec1, cap1_radius, vec2, cap2_radius)
            if dist <= margin:
                if contact_count == 0:
                    dist1 = dist
                    pos1 = pos
                    normal1 = normal
                else:
                    dist2 = dist
                    pos2 = pos
                    normal2 = normal
                contact_count = contact_count + 1

    return dist1, pos1, normal1, dist2, pos2, normal2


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
def sphere_triangle_geometry(
    sphere_pos: ek.vec3,
    sphere_radius: float,
    t1: ek.vec3,
    t2: ek.vec3,
    t3: ek.vec3,
    tri_radius: float,
) -> tuple[ek.float32, ek.vec3, ek.vec3]:
    s = sphere_pos - t1
    a = t2 - t1
    b = t3 - t1

    n = ek.math.normalize(ek.math.cross(a, b))
    dst_s = ek.math.dot(n, s)
    p3 = s - dst_s * n

    v1 = ek.math.normalize(a)
    len_a = ek.math.length(a)
    v2 = ek.math.normalize(ek.math.cross(n, a))

    o = ek.vec2(0.0, 0.0)
    av = ek.vec2(len_a, 0.0)
    bv = ek.vec2(ek.math.dot(v1, b), ek.math.dot(v2, b))
    p = ek.vec2(ek.math.dot(v1, p3), ek.math.dot(v2, p3))

    sign1 = _tri_area_sign(p, o, av)
    sign2 = _tri_area_sign(p, av, bv)
    sign3 = _tri_area_sign(p, bv, o)

    x = ek.vec3(0.0, 0.0, 0.0)
    if sign1 == sign2 and sign2 == sign3:
        x = p3
    else:
        x0 = _tri_point_segment(p, o, av)
        x1 = _tri_point_segment(p, av, bv)
        x2 = _tri_point_segment(p, bv, o)

        d0 = ek.math.length(p - x0)
        d1 = ek.math.length(p - x1)
        d2 = ek.math.length(p - x2)

        if d0 < d1 and d0 < d2:
            x = x0[0] * v1 + x0[1] * v2
        elif d1 < d2:
            x = x1[0] * v1 + x1[1] * v2
        else:
            x = x2[0] * v1 + x2[1] * v2

    nrm = x - s
    dst = ek.math.length(nrm)
    if dst > MJ_MINVAL:
        nrm = nrm / dst
    else:
        nrm = n

    dist = dst - sphere_radius - tri_radius
    pos = sphere_pos + nrm * (sphere_radius + 0.5 * dist)
    return dist, pos, nrm


@ek.func
def _write_contact_pair(
    dist_out: ek.array2d[ek.float32],
    pos_out: ek.array3d[ek.float32],
    normal_out: ek.array3d[ek.float32],
    dist1: ek.float32,
    dist2: ek.float32,
    pos1: ek.vec3,
    pos2: ek.vec3,
    nrm1: ek.vec3,
    nrm2: ek.vec3,
):
    dist_out[0, 0] = dist1
    dist_out[0, 1] = dist2
    pos_out[0, 0, 0] = pos1[0]
    pos_out[0, 0, 1] = pos1[1]
    pos_out[0, 0, 2] = pos1[2]
    pos_out[0, 1, 0] = pos2[0]
    pos_out[0, 1, 1] = pos2[1]
    pos_out[0, 1, 2] = pos2[2]
    normal_out[0, 0, 0] = nrm1[0]
    normal_out[0, 0, 1] = nrm1[1]
    normal_out[0, 0, 2] = nrm1[2]
    normal_out[0, 1, 0] = nrm2[0]
    normal_out[0, 1, 1] = nrm2[1]
    normal_out[0, 1, 2] = nrm2[2]


@ek.func
def box_triangle_geometry(
    box_pos: ek.vec3,
    box_rot: ek.mat33,
    box_size: ek.vec3,
    t1: ek.vec3,
    t2: ek.vec3,
    t3: ek.vec3,
    tri_radius: float,
) -> tuple[ek.vec2, mat23, mat23]:
    dist1 = ek.float32(MJ_MAXVAL)
    dist2 = ek.float32(MJ_MAXVAL)
    pos1 = ek.vec3(0.0, 0.0, 0.0)
    pos2 = ek.vec3(0.0, 0.0, 0.0)
    nrm1 = ek.vec3(0.0, 0.0, 0.0)
    nrm2 = ek.vec3(0.0, 0.0, 0.0)
    cnt = 0

    box_rot_t = ek.math.transpose(box_rot)
    for vi in range(3):
        vert = t3
        if vi == 0:
            vert = t1
        elif vi == 1:
            vert = t2

        local = box_rot_t @ (vert - box_pos)
        maxaxis = 0
        maxval = ek.math.abs(local[0]) - box_size[0]
        for j in range(1, 3):
            val = ek.math.abs(local[j]) - box_size[j]
            if val > maxval:
                maxval = val
                maxaxis = j

        inside = True
        for j in range(3):
            if ek.math.abs(local[j]) > box_size[j] + tri_radius:
                inside = False

        if inside and cnt < 2:
            nrm_local = ek.vec3(0.0, 0.0, ek.math.sign(local[2]))
            if maxaxis == 0:
                nrm_local = ek.vec3(ek.math.sign(local[0]), 0.0, 0.0)
            elif maxaxis == 1:
                nrm_local = ek.vec3(0.0, ek.math.sign(local[1]), 0.0)

            nrm_global = box_rot @ nrm_local
            d = maxval - tri_radius
            p = vert - nrm_global * (tri_radius + d * 0.5)
            if cnt == 0:
                dist1 = d
                pos1 = p
                nrm1 = nrm_global
            else:
                dist2 = d
                pos2 = p
                nrm2 = nrm_global
            cnt += 1

    for i in range(8):
        if cnt >= 2:
            break

        sx = -box_size[0]
        sy = -box_size[1]
        sz = -box_size[2]
        if i == 1 or i == 3 or i == 5 or i == 7:
            sx = box_size[0]
        if i == 2 or i == 3 or i == 6 or i == 7:
            sy = box_size[1]
        if i >= 4:
            sz = box_size[2]

        corner = box_rot @ ek.vec3(sx, sy, sz) + box_pos
        d, p, n = sphere_triangle_geometry(corner, 0.0, t1, t2, t3, tri_radius)
        if d < MJ_MAXVAL:
            if cnt == 0:
                dist1 = d
                pos1 = p
                nrm1 = n
            elif cnt == 1:
                dist2 = d
                pos2 = p
                nrm2 = n
            cnt += 1

    return (
        ek.vec2(dist1, dist2),
        mat23(pos1[0], pos1[1], pos1[2], pos2[0], pos2[1], pos2[2]),
        mat23(nrm1[0], nrm1[1], nrm1[2], nrm2[0], nrm2[1], nrm2[2]),
    )


@ek.func
def capsule_triangle_geometry(
    capsule_pos: ek.vec3,
    capsule_axis: ek.vec3,
    capsule_radius: float,
    capsule_half_length: float,
    t1: ek.vec3,
    t2: ek.vec3,
    t3: ek.vec3,
    tri_radius: float,
) -> tuple[ek.vec2, mat23, mat23]:
    dist1 = ek.float32(MJ_MAXVAL)
    dist2 = ek.float32(MJ_MAXVAL)
    pos1 = ek.vec3(0.0, 0.0, 0.0)
    pos2 = ek.vec3(0.0, 0.0, 0.0)
    nrm1 = ek.vec3(0.0, 0.0, 0.0)
    nrm2 = ek.vec3(0.0, 0.0, 0.0)
    cnt = 0

    p1 = capsule_pos - capsule_axis * capsule_half_length
    p2 = capsule_pos + capsule_axis * capsule_half_length

    d, p, n = sphere_triangle_geometry(p1, capsule_radius, t1, t2, t3, tri_radius)
    if d < MJ_MAXVAL:
        dist1 = d
        pos1 = p
        nrm1 = n
        cnt = 1

    d, p, n = sphere_triangle_geometry(p2, capsule_radius, t1, t2, t3, tri_radius)
    if d < MJ_MAXVAL and cnt < 2:
        if cnt == 0:
            dist1 = d
            pos1 = p
            nrm1 = n
        else:
            dist2 = d
            pos2 = p
            nrm2 = n
        cnt += 1

    ab = p2 - p1
    ab_len_sq = 4.0 * capsule_half_length * capsule_half_length
    for vi in range(3):
        if cnt >= 2:
            break

        vert = t3
        if vi == 0:
            vert = t1
        elif vi == 1:
            vert = t2

        vec = vert - p1
        t_param = ek.math.dot(vec, ab) / ek.math.max(MJ_MINVAL, ab_len_sq)
        if t_param > MJ_MINVAL and t_param < 1.0 - MJ_MINVAL:
            closest = p1 + ab * t_param
            diff = vert - closest
            dist_raw = ek.math.length(diff)
            if dist_raw > MJ_MINVAL:
                nrm = diff / dist_raw
                d = dist_raw - capsule_radius - tri_radius
                p = (closest + vert + nrm * (capsule_radius - tri_radius)) * 0.5
                if cnt == 0:
                    dist1 = d
                    pos1 = p
                    nrm1 = nrm
                else:
                    dist2 = d
                    pos2 = p
                    nrm2 = nrm
                cnt += 1

    return (
        ek.vec2(dist1, dist2),
        mat23(pos1[0], pos1[1], pos1[2], pos2[0], pos2[1], pos2[2]),
        mat23(nrm1[0], nrm1[1], nrm1[2], nrm2[0], nrm2[1], nrm2[2]),
    )


@ek.func
def cylinder_triangle_geometry(
    cylinder_pos: ek.vec3,
    cylinder_axis: ek.vec3,
    cylinder_radius: float,
    cylinder_half_height: float,
    t1: ek.vec3,
    t2: ek.vec3,
    t3: ek.vec3,
    tri_radius: float,
) -> tuple[ek.vec2, mat23, mat23]:
    dist1 = ek.float32(MJ_MAXVAL)
    dist2 = ek.float32(MJ_MAXVAL)
    pos1 = ek.vec3(0.0, 0.0, 0.0)
    pos2 = ek.vec3(0.0, 0.0, 0.0)
    nrm1 = ek.vec3(0.0, 0.0, 0.0)
    nrm2 = ek.vec3(0.0, 0.0, 0.0)
    cnt = 0

    p1 = cylinder_pos - cylinder_axis * cylinder_half_height
    p2 = cylinder_pos + cylinder_axis * cylinder_half_height
    ab = p2 - p1
    ab_len_sq = 4.0 * cylinder_half_height * cylinder_half_height

    for vi in range(3):
        if cnt >= 2:
            break

        vert = t3
        if vi == 0:
            vert = t1
        elif vi == 1:
            vert = t2

        vec = vert - p1
        t_param = ek.math.dot(vec, ab) / ek.math.max(MJ_MINVAL, ab_len_sq)
        if t_param > MJ_MINVAL and t_param < 1.0 - MJ_MINVAL:
            closest = p1 + ab * t_param
            diff = vert - closest
            dist_raw = ek.math.length(diff)
            if dist_raw < cylinder_radius + tri_radius:
                nrm = ek.vec3(0.0, 0.0, 0.0)
                d = ek.float32(0.0)
                p = ek.vec3(0.0, 0.0, 0.0)
                if dist_raw > MJ_MINVAL:
                    nrm = diff / dist_raw
                    d = dist_raw - cylinder_radius - tri_radius
                    p = (closest + vert + nrm * (cylinder_radius - tri_radius)) * 0.5
                else:
                    dist_to_side = cylinder_radius
                    dist_to_p2 = (1.0 - t_param) * ek.math.sqrt(ab_len_sq)
                    dist_to_p1 = t_param * ek.math.sqrt(ab_len_sq)
                    tri_normal = ek.math.normalize(ek.math.cross(t2 - t1, t3 - t1))
                    cap_near = dist_to_p2 < dist_to_side or dist_to_p1 < dist_to_side
                    axis_alignment = ek.math.abs(ek.math.dot(tri_normal, cylinder_axis))
                    if cap_near and axis_alignment > 0.999999:
                        nrm = tri_normal
                        d = -cylinder_radius - tri_radius
                        p = (closest + vert + nrm * (cylinder_radius - tri_radius)) * 0.5
                    elif dist_to_p2 < dist_to_side and dist_to_p2 < dist_to_p1:
                        nrm = cylinder_axis
                        d = -dist_to_p2 - tri_radius
                        p = vert
                    elif dist_to_p1 < dist_to_side:
                        nrm = -cylinder_axis
                        d = -dist_to_p1 - tri_radius
                        p = vert
                    else:
                        nrm = tri_normal
                        d = -cylinder_radius - tri_radius
                        p = closest

                if cnt == 0:
                    dist1 = d
                    pos1 = p
                    nrm1 = nrm
                else:
                    dist2 = d
                    pos2 = p
                    nrm2 = nrm
                cnt += 1
        elif t_param <= MJ_MINVAL:
            diff = vert - p1
            signed_dist = ek.math.dot(diff, cylinder_axis)
            perp = diff - cylinder_axis * signed_dist
            perp_len = ek.math.length(perp)
            if perp_len < cylinder_radius:
                d = -signed_dist - tri_radius
                nrm = -cylinder_axis
                p = vert - nrm * (tri_radius + d * 0.5)
                if cnt == 0:
                    dist1 = d
                    pos1 = p
                    nrm1 = nrm
                else:
                    dist2 = d
                    pos2 = p
                    nrm2 = nrm
                cnt += 1
            elif perp_len < cylinder_radius + tri_radius:
                edge_dir = perp / perp_len
                edge_point = p1 + edge_dir * cylinder_radius
                diff_to_edge = vert - edge_point
                dist_raw = ek.math.length(diff_to_edge)
                if dist_raw > MJ_MINVAL:
                    nrm = diff_to_edge / dist_raw
                    d = dist_raw - tri_radius
                    p = vert - nrm * (tri_radius + d * 0.5)
                    if cnt == 0:
                        dist1 = d
                        pos1 = p
                        nrm1 = nrm
                    else:
                        dist2 = d
                        pos2 = p
                        nrm2 = nrm
                    cnt += 1
        else:
            diff = vert - p2
            signed_dist = ek.math.dot(diff, cylinder_axis)
            perp = diff - cylinder_axis * signed_dist
            perp_len = ek.math.length(perp)
            if perp_len < cylinder_radius:
                d = signed_dist - tri_radius
                nrm = cylinder_axis
                p = vert - nrm * (tri_radius + d * 0.5)
                if cnt == 0:
                    dist1 = d
                    pos1 = p
                    nrm1 = nrm
                else:
                    dist2 = d
                    pos2 = p
                    nrm2 = nrm
                cnt += 1
            elif perp_len < cylinder_radius + tri_radius:
                edge_dir = perp / perp_len
                edge_point = p2 + edge_dir * cylinder_radius
                diff_to_edge = vert - edge_point
                dist_raw = ek.math.length(diff_to_edge)
                if dist_raw > MJ_MINVAL:
                    nrm = diff_to_edge / dist_raw
                    d = dist_raw - tri_radius
                    p = vert - nrm * (tri_radius + d * 0.5)
                    if cnt == 0:
                        dist1 = d
                        pos1 = p
                        nrm1 = nrm
                    else:
                        dist2 = d
                        pos2 = p
                        nrm2 = nrm
                    cnt += 1

    # Check triangle edges against the cylinder side segment.  Vertex tests
    # alone miss the common edge/side configuration where neither endpoint is
    # inside the cylinder footprint.
    for edge_idx in range(3):
        if cnt >= 2:
            break
        u = t3
        v = t1
        if edge_idx == 0:
            u = t1
            v = t2
        elif edge_idx == 1:
            u = t2
            v = t3
        closest_axis, closest_edge = closest_segment_to_segment_points(p1, p2, u, v)
        diff = closest_edge - closest_axis
        dist_raw = ek.math.length(diff)
        if dist_raw < cylinder_radius + tri_radius and dist_raw > MJ_MINVAL:
            nrm = diff / dist_raw
            d = dist_raw - cylinder_radius - tri_radius
            p = (closest_axis + closest_edge + nrm * (cylinder_radius - tri_radius)) * 0.5
            if cnt == 0:
                dist1 = d
                pos1 = p
                nrm1 = nrm
            else:
                dist2 = d
                pos2 = p
                nrm2 = nrm
            cnt += 1

    return (
        ek.vec2(dist1, dist2),
        mat23(pos1[0], pos1[1], pos1[2], pos2[0], pos2[1], pos2[2]),
        mat23(nrm1[0], nrm1[1], nrm1[2], nrm2[0], nrm2[1], nrm2[2]),
    )


@ek.func
def plane_sphere_wrapper(
    naconmax_in: int,
    plane: Geom,
    sphere: Geom,
    worldid: int,
    margin: float,
    gap: float,
    condim: int,
    friction: vec5,
    solref: ek.vec2,
    solreffriction: ek.vec2,
    solimp: vec5,
    geoms: ek.vec2i,
    pairid: ek.vec2i,
    contact_dist_out: ek.array[ek.float32],
    contact_pos_out: ek.array[ek.vec3],
    contact_frame_out: ek.array[ek.mat33],
    contact_includemargin_out: ek.array[ek.float32],
    contact_friction_out: ek.array[vec5],
    contact_solref_out: ek.array[ek.vec2],
    contact_solreffriction_out: ek.array[ek.vec2],
    contact_solimp_out: ek.array[vec5],
    contact_dim_out: ek.array[ek.int32],
    contact_geom_out: ek.array[ek.vec2i],
    contact_efc_address_out: ek.array2d[ek.int32],
    contact_worldid_out: ek.array[ek.int32],
    contact_type_out: ek.array[ek.int32],
    contact_geomcollisionid_out: ek.array[ek.int32],
    nacon_out: ek.array[ek.int32],
):
    normal = plane.normal
    dist, pos = plane_sphere_geometry(normal, plane.pos, sphere.pos, sphere.size[0])
    write_contact(
        naconmax_in,
        0,
        dist,
        pos,
        make_frame(normal),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        worldid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )


@ek.func
def sphere_sphere_wrapper(
    naconmax_in: int,
    sphere1: Geom,
    sphere2: Geom,
    worldid: int,
    margin: float,
    gap: float,
    condim: int,
    friction: vec5,
    solref: ek.vec2,
    solreffriction: ek.vec2,
    solimp: vec5,
    geoms: ek.vec2i,
    pairid: ek.vec2i,
    contact_dist_out: ek.array[ek.float32],
    contact_pos_out: ek.array[ek.vec3],
    contact_frame_out: ek.array[ek.mat33],
    contact_includemargin_out: ek.array[ek.float32],
    contact_friction_out: ek.array[vec5],
    contact_solref_out: ek.array[ek.vec2],
    contact_solreffriction_out: ek.array[ek.vec2],
    contact_solimp_out: ek.array[vec5],
    contact_dim_out: ek.array[ek.int32],
    contact_geom_out: ek.array[ek.vec2i],
    contact_efc_address_out: ek.array2d[ek.int32],
    contact_worldid_out: ek.array[ek.int32],
    contact_type_out: ek.array[ek.int32],
    contact_geomcollisionid_out: ek.array[ek.int32],
    nacon_out: ek.array[ek.int32],
):
    dist, pos, normal = sphere_sphere_geometry(sphere1.pos, sphere1.size[0], sphere2.pos, sphere2.size[0])
    write_contact(
        naconmax_in,
        0,
        dist,
        pos,
        make_frame(normal),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        worldid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )


@ek.func
def plane_convex_wrapper(
    naconmax_in: int,
    plane: Geom,
    convex: Geom,
    worldid: int,
    margin: float,
    gap: float,
    condim: int,
    friction: vec5,
    solref: ek.vec2,
    solreffriction: ek.vec2,
    solimp: vec5,
    geoms: ek.vec2i,
    pairid: ek.vec2i,
    contact_dist_out: ek.array[ek.float32],
    contact_pos_out: ek.array[ek.vec3],
    contact_frame_out: ek.array[ek.mat33],
    contact_includemargin_out: ek.array[ek.float32],
    contact_friction_out: ek.array[vec5],
    contact_solref_out: ek.array[ek.vec2],
    contact_solreffriction_out: ek.array[ek.vec2],
    contact_solimp_out: ek.array[vec5],
    contact_dim_out: ek.array[ek.int32],
    contact_geom_out: ek.array[ek.vec2i],
    contact_efc_address_out: ek.array2d[ek.int32],
    contact_worldid_out: ek.array[ek.int32],
    contact_type_out: ek.array[ek.int32],
    contact_geomcollisionid_out: ek.array[ek.int32],
    nacon_out: ek.array[ek.int32],
):
    dist, pos, normal = plane_convex(plane.normal, plane.pos, convex)
    frame = make_frame(normal)
    i = 0
    while i < 4:
        write_contact(
            naconmax_in,
            i,
            dist[i],
            _mat43_get_row_primitive(pos, i),
            frame,
            margin,
            gap,
            condim,
            friction,
            solref,
            solreffriction,
            solimp,
            geoms,
            pairid,
            worldid,
            contact_dist_out,
            contact_pos_out,
            contact_frame_out,
            contact_includemargin_out,
            contact_friction_out,
            contact_solref_out,
            contact_solreffriction_out,
            contact_solimp_out,
            contact_dim_out,
            contact_geom_out,
            contact_efc_address_out,
            contact_worldid_out,
            contact_type_out,
            contact_geomcollisionid_out,
            nacon_out,
        )
        i += 1


@ek.func
def plane_capsule_wrapper(
    naconmax_in: int,
    plane: Geom,
    cap: Geom,
    worldid: int,
    margin: float,
    gap: float,
    condim: int,
    friction: vec5,
    solref: ek.vec2,
    solreffriction: ek.vec2,
    solimp: vec5,
    geoms: ek.vec2i,
    pairid: ek.vec2i,
    contact_dist_out: ek.array[ek.float32],
    contact_pos_out: ek.array[ek.vec3],
    contact_frame_out: ek.array[ek.mat33],
    contact_includemargin_out: ek.array[ek.float32],
    contact_friction_out: ek.array[vec5],
    contact_solref_out: ek.array[ek.vec2],
    contact_solreffriction_out: ek.array[ek.vec2],
    contact_solimp_out: ek.array[vec5],
    contact_dim_out: ek.array[ek.int32],
    contact_geom_out: ek.array[ek.vec2i],
    contact_efc_address_out: ek.array2d[ek.int32],
    contact_worldid_out: ek.array[ek.int32],
    contact_type_out: ek.array[ek.int32],
    contact_geomcollisionid_out: ek.array[ek.int32],
    nacon_out: ek.array[ek.int32],
):
    capsule_axis = ek.vec3(cap.rot[0, 2], cap.rot[1, 2], cap.rot[2, 2])
    dist1, dist2, pos1, pos2, frame = plane_capsule_contacts(
        plane.normal,
        plane.pos,
        cap.pos,
        capsule_axis,
        cap.size[0],
        cap.size[1],
    )

    write_contact(
        naconmax_in,
        0,
        dist1,
        pos1,
        frame,
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        worldid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )
    write_contact(
        naconmax_in,
        1,
        dist2,
        pos2,
        frame,
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        worldid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )


@ek.func
def plane_ellipsoid_wrapper(
    naconmax_in: int,
    plane: Geom,
    ellipsoid: Geom,
    worldid: int,
    margin: float,
    gap: float,
    condim: int,
    friction: vec5,
    solref: ek.vec2,
    solreffriction: ek.vec2,
    solimp: vec5,
    geoms: ek.vec2i,
    pairid: ek.vec2i,
    contact_dist_out: ek.array[ek.float32],
    contact_pos_out: ek.array[ek.vec3],
    contact_frame_out: ek.array[ek.mat33],
    contact_includemargin_out: ek.array[ek.float32],
    contact_friction_out: ek.array[vec5],
    contact_solref_out: ek.array[ek.vec2],
    contact_solreffriction_out: ek.array[ek.vec2],
    contact_solimp_out: ek.array[vec5],
    contact_dim_out: ek.array[ek.int32],
    contact_geom_out: ek.array[ek.vec2i],
    contact_efc_address_out: ek.array2d[ek.int32],
    contact_worldid_out: ek.array[ek.int32],
    contact_type_out: ek.array[ek.int32],
    contact_geomcollisionid_out: ek.array[ek.int32],
    nacon_out: ek.array[ek.int32],
):
    dist, pos, normal = plane_ellipsoid_geometry(
        plane.normal,
        plane.pos,
        ellipsoid.pos,
        ellipsoid.rot,
        ellipsoid.size,
    )
    write_contact(
        naconmax_in,
        0,
        dist,
        pos,
        make_frame(normal),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        worldid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )


@ek.func
def _write_plane_box_corner_contact(
    naconmax_in: int,
    plane: Geom,
    box: Geom,
    worldid: int,
    id_: int,
    corner_sign: ek.vec3,
    margin: float,
    gap: float,
    condim: int,
    friction: vec5,
    solref: ek.vec2,
    solreffriction: ek.vec2,
    solimp: vec5,
    geoms: ek.vec2i,
    pairid: ek.vec2i,
    contact_dist_out: ek.array[ek.float32],
    contact_pos_out: ek.array[ek.vec3],
    contact_frame_out: ek.array[ek.mat33],
    contact_includemargin_out: ek.array[ek.float32],
    contact_friction_out: ek.array[vec5],
    contact_solref_out: ek.array[ek.vec2],
    contact_solreffriction_out: ek.array[ek.vec2],
    contact_solimp_out: ek.array[vec5],
    contact_dim_out: ek.array[ek.int32],
    contact_geom_out: ek.array[ek.vec2i],
    contact_efc_address_out: ek.array2d[ek.int32],
    contact_worldid_out: ek.array[ek.int32],
    contact_type_out: ek.array[ek.int32],
    contact_geomcollisionid_out: ek.array[ek.int32],
    nacon_out: ek.array[ek.int32],
):
    dist, pos, normal = _plane_box_corner(
        plane.normal,
        plane.pos,
        box.pos,
        box.rot,
        box.size,
        corner_sign,
    )
    write_contact(
        naconmax_in,
        id_,
        dist,
        pos,
        make_frame(normal),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        worldid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )


@ek.func
def plane_box_wrapper(
    naconmax_in: int,
    plane: Geom,
    box: Geom,
    worldid: int,
    margin: float,
    gap: float,
    condim: int,
    friction: vec5,
    solref: ek.vec2,
    solreffriction: ek.vec2,
    solimp: vec5,
    geoms: ek.vec2i,
    pairid: ek.vec2i,
    contact_dist_out: ek.array[ek.float32],
    contact_pos_out: ek.array[ek.vec3],
    contact_frame_out: ek.array[ek.mat33],
    contact_includemargin_out: ek.array[ek.float32],
    contact_friction_out: ek.array[vec5],
    contact_solref_out: ek.array[ek.vec2],
    contact_solreffriction_out: ek.array[ek.vec2],
    contact_solimp_out: ek.array[vec5],
    contact_dim_out: ek.array[ek.int32],
    contact_geom_out: ek.array[ek.vec2i],
    contact_efc_address_out: ek.array2d[ek.int32],
    contact_worldid_out: ek.array[ek.int32],
    contact_type_out: ek.array[ek.int32],
    contact_geomcollisionid_out: ek.array[ek.int32],
    nacon_out: ek.array[ek.int32],
):
    _write_plane_box_corner_contact(
        naconmax_in,
        plane,
        box,
        worldid,
        0,
        ek.vec3(-1.0, -1.0, -1.0),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )
    _write_plane_box_corner_contact(
        naconmax_in,
        plane,
        box,
        worldid,
        1,
        ek.vec3(1.0, -1.0, -1.0),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )
    _write_plane_box_corner_contact(
        naconmax_in,
        plane,
        box,
        worldid,
        2,
        ek.vec3(-1.0, 1.0, -1.0),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )
    _write_plane_box_corner_contact(
        naconmax_in,
        plane,
        box,
        worldid,
        3,
        ek.vec3(1.0, 1.0, -1.0),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )
    _write_plane_box_corner_contact(
        naconmax_in,
        plane,
        box,
        worldid,
        4,
        ek.vec3(-1.0, -1.0, 1.0),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )
    _write_plane_box_corner_contact(
        naconmax_in,
        plane,
        box,
        worldid,
        5,
        ek.vec3(1.0, -1.0, 1.0),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )
    _write_plane_box_corner_contact(
        naconmax_in,
        plane,
        box,
        worldid,
        6,
        ek.vec3(-1.0, 1.0, 1.0),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )
    _write_plane_box_corner_contact(
        naconmax_in,
        plane,
        box,
        worldid,
        7,
        ek.vec3(1.0, 1.0, 1.0),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )


@ek.func
def _write_plane_cylinder_one_contact(
    naconmax_in: int,
    plane: Geom,
    cylinder: Geom,
    worldid: int,
    id_: int,
    margin: float,
    gap: float,
    condim: int,
    friction: vec5,
    solref: ek.vec2,
    solreffriction: ek.vec2,
    solimp: vec5,
    geoms: ek.vec2i,
    pairid: ek.vec2i,
    contact_dist_out: ek.array[ek.float32],
    contact_pos_out: ek.array[ek.vec3],
    contact_frame_out: ek.array[ek.mat33],
    contact_includemargin_out: ek.array[ek.float32],
    contact_friction_out: ek.array[vec5],
    contact_solref_out: ek.array[ek.vec2],
    contact_solreffriction_out: ek.array[ek.vec2],
    contact_solimp_out: ek.array[vec5],
    contact_dim_out: ek.array[ek.int32],
    contact_geom_out: ek.array[ek.vec2i],
    contact_efc_address_out: ek.array2d[ek.int32],
    contact_worldid_out: ek.array[ek.int32],
    contact_type_out: ek.array[ek.int32],
    contact_geomcollisionid_out: ek.array[ek.int32],
    nacon_out: ek.array[ek.int32],
):
    cylinder_axis = ek.vec3(cylinder.rot[0, 2], cylinder.rot[1, 2], cylinder.rot[2, 2])
    dist, pos, normal = _plane_cylinder_contact(
        plane.normal,
        plane.pos,
        cylinder.pos,
        cylinder_axis,
        cylinder.size[0],
        cylinder.size[1],
        id_,
    )
    write_contact(
        naconmax_in,
        id_,
        dist,
        pos,
        make_frame(normal),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        worldid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )


@ek.func
def plane_cylinder_wrapper(
    naconmax_in: int,
    plane: Geom,
    cylinder: Geom,
    worldid: int,
    margin: float,
    gap: float,
    condim: int,
    friction: vec5,
    solref: ek.vec2,
    solreffriction: ek.vec2,
    solimp: vec5,
    geoms: ek.vec2i,
    pairid: ek.vec2i,
    contact_dist_out: ek.array[ek.float32],
    contact_pos_out: ek.array[ek.vec3],
    contact_frame_out: ek.array[ek.mat33],
    contact_includemargin_out: ek.array[ek.float32],
    contact_friction_out: ek.array[vec5],
    contact_solref_out: ek.array[ek.vec2],
    contact_solreffriction_out: ek.array[ek.vec2],
    contact_solimp_out: ek.array[vec5],
    contact_dim_out: ek.array[ek.int32],
    contact_geom_out: ek.array[ek.vec2i],
    contact_efc_address_out: ek.array2d[ek.int32],
    contact_worldid_out: ek.array[ek.int32],
    contact_type_out: ek.array[ek.int32],
    contact_geomcollisionid_out: ek.array[ek.int32],
    nacon_out: ek.array[ek.int32],
):
    _write_plane_cylinder_one_contact(
        naconmax_in,
        plane,
        cylinder,
        worldid,
        0,
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )
    _write_plane_cylinder_one_contact(
        naconmax_in,
        plane,
        cylinder,
        worldid,
        1,
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )
    _write_plane_cylinder_one_contact(
        naconmax_in,
        plane,
        cylinder,
        worldid,
        2,
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )
    _write_plane_cylinder_one_contact(
        naconmax_in,
        plane,
        cylinder,
        worldid,
        3,
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )


@ek.func
def sphere_box_wrapper(
    naconmax_in: int,
    sphere: Geom,
    box: Geom,
    worldid: int,
    margin: float,
    gap: float,
    condim: int,
    friction: vec5,
    solref: ek.vec2,
    solreffriction: ek.vec2,
    solimp: vec5,
    geoms: ek.vec2i,
    pairid: ek.vec2i,
    contact_dist_out: ek.array[ek.float32],
    contact_pos_out: ek.array[ek.vec3],
    contact_frame_out: ek.array[ek.mat33],
    contact_includemargin_out: ek.array[ek.float32],
    contact_friction_out: ek.array[vec5],
    contact_solref_out: ek.array[ek.vec2],
    contact_solreffriction_out: ek.array[ek.vec2],
    contact_solimp_out: ek.array[vec5],
    contact_dim_out: ek.array[ek.int32],
    contact_geom_out: ek.array[ek.vec2i],
    contact_efc_address_out: ek.array2d[ek.int32],
    contact_worldid_out: ek.array[ek.int32],
    contact_type_out: ek.array[ek.int32],
    contact_geomcollisionid_out: ek.array[ek.int32],
    nacon_out: ek.array[ek.int32],
):
    dist, pos, normal = sphere_box_geometry(
        sphere.pos,
        sphere.size[0],
        box.pos,
        box.rot,
        box.size,
    )
    write_contact(
        naconmax_in,
        0,
        dist,
        pos,
        make_frame(normal),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        worldid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )


@ek.func
def sphere_capsule_wrapper(
    naconmax_in: int,
    sphere: Geom,
    cap: Geom,
    worldid: int,
    margin: float,
    gap: float,
    condim: int,
    friction: vec5,
    solref: ek.vec2,
    solreffriction: ek.vec2,
    solimp: vec5,
    geoms: ek.vec2i,
    pairid: ek.vec2i,
    contact_dist_out: ek.array[ek.float32],
    contact_pos_out: ek.array[ek.vec3],
    contact_frame_out: ek.array[ek.mat33],
    contact_includemargin_out: ek.array[ek.float32],
    contact_friction_out: ek.array[vec5],
    contact_solref_out: ek.array[ek.vec2],
    contact_solreffriction_out: ek.array[ek.vec2],
    contact_solimp_out: ek.array[vec5],
    contact_dim_out: ek.array[ek.int32],
    contact_geom_out: ek.array[ek.vec2i],
    contact_efc_address_out: ek.array2d[ek.int32],
    contact_worldid_out: ek.array[ek.int32],
    contact_type_out: ek.array[ek.int32],
    contact_geomcollisionid_out: ek.array[ek.int32],
    nacon_out: ek.array[ek.int32],
):
    capsule_axis = ek.vec3(cap.rot[0, 2], cap.rot[1, 2], cap.rot[2, 2])
    dist, pos, normal = sphere_capsule_geometry(
        sphere.pos,
        sphere.size[0],
        cap.pos,
        capsule_axis,
        cap.size[0],
        cap.size[1],
    )
    write_contact(
        naconmax_in,
        0,
        dist,
        pos,
        make_frame(normal),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        worldid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )


@ek.func
def sphere_cylinder_wrapper(
    naconmax_in: int,
    sphere: Geom,
    cylinder: Geom,
    worldid: int,
    margin: float,
    gap: float,
    condim: int,
    friction: vec5,
    solref: ek.vec2,
    solreffriction: ek.vec2,
    solimp: vec5,
    geoms: ek.vec2i,
    pairid: ek.vec2i,
    contact_dist_out: ek.array[ek.float32],
    contact_pos_out: ek.array[ek.vec3],
    contact_frame_out: ek.array[ek.mat33],
    contact_includemargin_out: ek.array[ek.float32],
    contact_friction_out: ek.array[vec5],
    contact_solref_out: ek.array[ek.vec2],
    contact_solreffriction_out: ek.array[ek.vec2],
    contact_solimp_out: ek.array[vec5],
    contact_dim_out: ek.array[ek.int32],
    contact_geom_out: ek.array[ek.vec2i],
    contact_efc_address_out: ek.array2d[ek.int32],
    contact_worldid_out: ek.array[ek.int32],
    contact_type_out: ek.array[ek.int32],
    contact_geomcollisionid_out: ek.array[ek.int32],
    nacon_out: ek.array[ek.int32],
):
    cylinder_axis = ek.vec3(cylinder.rot[0, 2], cylinder.rot[1, 2], cylinder.rot[2, 2])
    dist, pos, normal = sphere_cylinder_geometry(
        sphere.pos,
        sphere.size[0],
        cylinder.pos,
        cylinder_axis,
        cylinder.size[0],
        cylinder.size[1],
    )
    write_contact(
        naconmax_in,
        0,
        dist,
        pos,
        make_frame(normal),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        worldid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )


@ek.func
def capsule_box_wrapper(
    naconmax_in: int,
    cap: Geom,
    box: Geom,
    worldid: int,
    margin: float,
    gap: float,
    condim: int,
    friction: vec5,
    solref: ek.vec2,
    solreffriction: ek.vec2,
    solimp: vec5,
    geoms: ek.vec2i,
    pairid: ek.vec2i,
    contact_dist_out: ek.array[ek.float32],
    contact_pos_out: ek.array[ek.vec3],
    contact_frame_out: ek.array[ek.mat33],
    contact_includemargin_out: ek.array[ek.float32],
    contact_friction_out: ek.array[vec5],
    contact_solref_out: ek.array[ek.vec2],
    contact_solreffriction_out: ek.array[ek.vec2],
    contact_solimp_out: ek.array[vec5],
    contact_dim_out: ek.array[ek.int32],
    contact_geom_out: ek.array[ek.vec2i],
    contact_efc_address_out: ek.array2d[ek.int32],
    contact_worldid_out: ek.array[ek.int32],
    contact_type_out: ek.array[ek.int32],
    contact_geomcollisionid_out: ek.array[ek.int32],
    nacon_out: ek.array[ek.int32],
):
    capsule_axis = ek.vec3(cap.rot[0, 2], cap.rot[1, 2], cap.rot[2, 2])
    dist1, pos1, normal1, dist2, pos2, normal2 = capsule_box_contacts(
        cap.pos,
        capsule_axis,
        cap.size[0],
        cap.size[1],
        box.pos,
        box.rot,
        box.size,
    )

    write_contact(
        naconmax_in,
        0,
        dist1,
        pos1,
        make_frame(normal1),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        worldid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )
    write_contact(
        naconmax_in,
        1,
        dist2,
        pos2,
        make_frame(normal2),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        worldid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )


@ek.func
def box_box_wrapper(
    naconmax_in: int,
    box1: Geom,
    box2: Geom,
    worldid: int,
    margin: float,
    gap: float,
    condim: int,
    friction: vec5,
    solref: ek.vec2,
    solreffriction: ek.vec2,
    solimp: vec5,
    geoms: ek.vec2i,
    pairid: ek.vec2i,
    contact_dist_out: ek.array[ek.float32],
    contact_pos_out: ek.array[ek.vec3],
    contact_frame_out: ek.array[ek.mat33],
    contact_includemargin_out: ek.array[ek.float32],
    contact_friction_out: ek.array[vec5],
    contact_solref_out: ek.array[ek.vec2],
    contact_solreffriction_out: ek.array[ek.vec2],
    contact_solimp_out: ek.array[vec5],
    contact_dim_out: ek.array[ek.int32],
    contact_geom_out: ek.array[ek.vec2i],
    contact_efc_address_out: ek.array2d[ek.int32],
    contact_worldid_out: ek.array[ek.int32],
    contact_type_out: ek.array[ek.int32],
    contact_geomcollisionid_out: ek.array[ek.int32],
    nacon_out: ek.array[ek.int32],
):
    dist, normal, axis, plane_coord, lo0, hi0, lo1, hi1 = _axis_aligned_box_box_setup(
        box1.pos,
        box1.rot,
        box1.size,
        box2.pos,
        box2.rot,
        box2.size,
        margin,
    )
    frame = make_frame(normal)
    i = 0
    while i < 4:
        pos = _axis_aligned_box_box_pos(axis, plane_coord, lo0, hi0, lo1, hi1, i)
        write_contact(
            naconmax_in,
            i,
            dist,
            pos,
            frame,
            margin,
            gap,
            condim,
            friction,
            solref,
            solreffriction,
            solimp,
            geoms,
            pairid,
            worldid,
            contact_dist_out,
            contact_pos_out,
            contact_frame_out,
            contact_includemargin_out,
            contact_friction_out,
            contact_solref_out,
            contact_solreffriction_out,
            contact_solimp_out,
            contact_dim_out,
            contact_geom_out,
            contact_efc_address_out,
            contact_worldid_out,
            contact_type_out,
            contact_geomcollisionid_out,
            nacon_out,
        )
        i += 1


@ek.func
def capsule_capsule_wrapper(
    naconmax_in: int,
    cap1: Geom,
    cap2: Geom,
    worldid: int,
    margin: float,
    gap: float,
    condim: int,
    friction: vec5,
    solref: ek.vec2,
    solreffriction: ek.vec2,
    solimp: vec5,
    geoms: ek.vec2i,
    pairid: ek.vec2i,
    contact_dist_out: ek.array[ek.float32],
    contact_pos_out: ek.array[ek.vec3],
    contact_frame_out: ek.array[ek.mat33],
    contact_includemargin_out: ek.array[ek.float32],
    contact_friction_out: ek.array[vec5],
    contact_solref_out: ek.array[ek.vec2],
    contact_solreffriction_out: ek.array[ek.vec2],
    contact_solimp_out: ek.array[vec5],
    contact_dim_out: ek.array[ek.int32],
    contact_geom_out: ek.array[ek.vec2i],
    contact_efc_address_out: ek.array2d[ek.int32],
    contact_worldid_out: ek.array[ek.int32],
    contact_type_out: ek.array[ek.int32],
    contact_geomcollisionid_out: ek.array[ek.int32],
    nacon_out: ek.array[ek.int32],
):
    capsule1_axis = ek.vec3(cap1.rot[0, 2], cap1.rot[1, 2], cap1.rot[2, 2])
    capsule2_axis = ek.vec3(cap2.rot[0, 2], cap2.rot[1, 2], cap2.rot[2, 2])
    dist1, pos1, normal1, dist2, pos2, normal2 = capsule_capsule_contacts(
        cap1.pos,
        capsule1_axis,
        cap1.size[0],
        cap1.size[1],
        cap2.pos,
        capsule2_axis,
        cap2.size[0],
        cap2.size[1],
        margin,
    )

    write_contact(
        naconmax_in,
        0,
        dist1,
        pos1,
        make_frame(normal1),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        worldid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )
    write_contact(
        naconmax_in,
        1,
        dist2,
        pos2,
        make_frame(normal2),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        worldid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )


@cache_kernel
def _primitive_narrowphase(
    _enable_plane_sphere: bool,
    _enable_plane_capsule: bool,
    _enable_plane_ellipsoid: bool,
    _enable_plane_cylinder: bool,
    _enable_plane_box: bool,
    _enable_plane_mesh: bool,
    _enable_sphere_sphere: bool,
    _enable_sphere_capsule: bool,
    _enable_sphere_cylinder: bool,
    _enable_sphere_box: bool,
    _enable_capsule_capsule: bool,
    _enable_capsule_box: bool,
    _enable_box_box: bool,
):
    _enable_plane_sphere = bool(_enable_plane_sphere)
    _enable_plane_capsule = bool(_enable_plane_capsule)
    _enable_plane_ellipsoid = bool(_enable_plane_ellipsoid)
    _enable_plane_cylinder = bool(_enable_plane_cylinder)
    _enable_plane_box = bool(_enable_plane_box)
    _enable_plane_mesh = bool(_enable_plane_mesh)
    _enable_sphere_sphere = bool(_enable_sphere_sphere)
    _enable_sphere_capsule = bool(_enable_sphere_capsule)
    _enable_sphere_cylinder = bool(_enable_sphere_cylinder)
    _enable_sphere_box = bool(_enable_sphere_box)
    _enable_capsule_capsule = bool(_enable_capsule_capsule)
    _enable_capsule_box = bool(_enable_capsule_box)
    _enable_box_box = bool(_enable_box_box)

    @ek.kernel(launch_bounds=(256, 4))
    def primitive_narrowphase(
        geom_type: ek.array[ek.int32],
        geom_condim: ek.array[ek.int32],
        geom_dataid: ek.array2d[ek.int32],
        geom_priority: ek.array[ek.int32],
        geom_solmix: ek.array2d[ek.float32],
        geom_solref: ek.array2d[ek.vec2],
        geom_solimp: ek.array2d[vec5],
        geom_size: ek.array2d[ek.vec3],
        geom_friction: ek.array2d[ek.vec3],
        geom_margin: ek.array2d[ek.float32],
        geom_gap: ek.array2d[ek.float32],
        mesh_vertadr: ek.array[ek.int32],
        mesh_vertnum: ek.array[ek.int32],
        mesh_graphadr: ek.array[ek.int32],
        mesh_vert: ek.array[ek.vec3],
        mesh_graph: ek.array[ek.int32],
        mesh_polynum: ek.array[ek.int32],
        mesh_polyadr: ek.array[ek.int32],
        mesh_polynormal: ek.array[ek.vec3],
        mesh_polyvertadr: ek.array[ek.int32],
        mesh_polyvertnum: ek.array[ek.int32],
        mesh_polyvert: ek.array[ek.int32],
        mesh_polymapadr: ek.array[ek.int32],
        mesh_polymapnum: ek.array[ek.int32],
        mesh_polymap: ek.array[ek.int32],
        pair_dim: ek.array[ek.int32],
        pair_solref: ek.array2d[ek.vec2],
        pair_solreffriction: ek.array2d[ek.vec2],
        pair_solimp: ek.array2d[vec5],
        pair_margin: ek.array2d[ek.float32],
        pair_gap: ek.array2d[ek.float32],
        pair_friction: ek.array2d[vec5],
        geom_xpos_in: ek.array2d[ek.vec3],
        geom_xmat_in: ek.array2d[ek.mat33],
        naconmax_in: int,
        ncollision_in: ek.array[ek.int32],
        collision_pair_in: ek.array[ek.vec2i],
        collision_pairid_in: ek.array[ek.vec2i],
        collision_worldid_in: ek.array[ek.int32],
        contact_dist_out: ek.array[ek.float32],
        contact_pos_out: ek.array[ek.vec3],
        contact_frame_out: ek.array[ek.mat33],
        contact_includemargin_out: ek.array[ek.float32],
        contact_friction_out: ek.array[vec5],
        contact_solref_out: ek.array[ek.vec2],
        contact_solreffriction_out: ek.array[ek.vec2],
        contact_solimp_out: ek.array[vec5],
        contact_dim_out: ek.array[ek.int32],
        contact_geom_out: ek.array[ek.vec2i],
        contact_efc_address_out: ek.array2d[ek.int32],
        contact_worldid_out: ek.array[ek.int32],
        contact_type_out: ek.array[ek.int32],
        contact_geomcollisionid_out: ek.array[ek.int32],
        nacon_out: ek.array[ek.int32],
    ):
        tid = ek.tid()
        if tid >= ncollision_in[0]:
            return

        geoms = collision_pair_in[tid]
        worldid = collision_worldid_in[tid]
        _, margin, gap, condim, friction, solref, solreffriction, solimp = contact_params(
            geom_condim,
            geom_priority,
            geom_solmix,
            geom_solref,
            geom_solimp,
            geom_friction,
            geom_margin,
            geom_gap,
            pair_dim,
            pair_solref,
            pair_solreffriction,
            pair_solimp,
            pair_margin,
            pair_gap,
            pair_friction,
            collision_pair_in,
            collision_pairid_in,
            tid,
            worldid,
        )

        geom1 = geom_collision_pair(
            geom_type,
            geom_dataid,
            geom_size,
            mesh_vertadr,
            mesh_vertnum,
            mesh_graphadr,
            mesh_vert,
            mesh_graph,
            mesh_polynum,
            mesh_polyadr,
            mesh_polynormal,
            mesh_polyvertadr,
            mesh_polyvertnum,
            mesh_polyvert,
            mesh_polymapadr,
            mesh_polymapnum,
            mesh_polymap,
            geom_xpos_in,
            geom_xmat_in,
            geoms,
            worldid,
            0,
        )
        geom2 = geom_collision_pair(
            geom_type,
            geom_dataid,
            geom_size,
            mesh_vertadr,
            mesh_vertnum,
            mesh_graphadr,
            mesh_vert,
            mesh_graph,
            mesh_polynum,
            mesh_polyadr,
            mesh_polynormal,
            mesh_polyvertadr,
            mesh_polyvertnum,
            mesh_polyvert,
            mesh_polymapadr,
            mesh_polymapnum,
            mesh_polymap,
            geom_xpos_in,
            geom_xmat_in,
            geoms,
            worldid,
            1,
        )

        type1 = geom_type[geoms[0]]
        type2 = geom_type[geoms[1]]
        if ek.static(_enable_plane_sphere):
            if type1 == GeomType.PLANE and type2 == GeomType.SPHERE:
                plane_sphere_wrapper(
                    naconmax_in,
                    geom1,
                    geom2,
                    worldid,
                    margin,
                    gap,
                    condim,
                    friction,
                    solref,
                    solreffriction,
                    solimp,
                    geoms,
                    collision_pairid_in[tid],
                    contact_dist_out,
                    contact_pos_out,
                    contact_frame_out,
                    contact_includemargin_out,
                    contact_friction_out,
                    contact_solref_out,
                    contact_solreffriction_out,
                    contact_solimp_out,
                    contact_dim_out,
                    contact_geom_out,
                    contact_efc_address_out,
                    contact_worldid_out,
                    contact_type_out,
                    contact_geomcollisionid_out,
                    nacon_out,
                )
        if ek.static(_enable_plane_capsule):
            if type1 == GeomType.PLANE and type2 == GeomType.CAPSULE:
                plane_capsule_wrapper(
                    naconmax_in,
                    geom1,
                    geom2,
                    worldid,
                    margin,
                    gap,
                    condim,
                    friction,
                    solref,
                    solreffriction,
                    solimp,
                    geoms,
                    collision_pairid_in[tid],
                    contact_dist_out,
                    contact_pos_out,
                    contact_frame_out,
                    contact_includemargin_out,
                    contact_friction_out,
                    contact_solref_out,
                    contact_solreffriction_out,
                    contact_solimp_out,
                    contact_dim_out,
                    contact_geom_out,
                    contact_efc_address_out,
                    contact_worldid_out,
                    contact_type_out,
                    contact_geomcollisionid_out,
                    nacon_out,
                )
        if ek.static(_enable_plane_ellipsoid):
            if type1 == GeomType.PLANE and type2 == GeomType.ELLIPSOID:
                plane_ellipsoid_wrapper(
                    naconmax_in,
                    geom1,
                    geom2,
                    worldid,
                    margin,
                    gap,
                    condim,
                    friction,
                    solref,
                    solreffriction,
                    solimp,
                    geoms,
                    collision_pairid_in[tid],
                    contact_dist_out,
                    contact_pos_out,
                    contact_frame_out,
                    contact_includemargin_out,
                    contact_friction_out,
                    contact_solref_out,
                    contact_solreffriction_out,
                    contact_solimp_out,
                    contact_dim_out,
                    contact_geom_out,
                    contact_efc_address_out,
                    contact_worldid_out,
                    contact_type_out,
                    contact_geomcollisionid_out,
                    nacon_out,
                )
        if ek.static(_enable_plane_cylinder):
            if type1 == GeomType.PLANE and type2 == GeomType.CYLINDER:
                plane_cylinder_wrapper(
                    naconmax_in,
                    geom1,
                    geom2,
                    worldid,
                    margin,
                    gap,
                    condim,
                    friction,
                    solref,
                    solreffriction,
                    solimp,
                    geoms,
                    collision_pairid_in[tid],
                    contact_dist_out,
                    contact_pos_out,
                    contact_frame_out,
                    contact_includemargin_out,
                    contact_friction_out,
                    contact_solref_out,
                    contact_solreffriction_out,
                    contact_solimp_out,
                    contact_dim_out,
                    contact_geom_out,
                    contact_efc_address_out,
                    contact_worldid_out,
                    contact_type_out,
                    contact_geomcollisionid_out,
                    nacon_out,
                )
        if ek.static(_enable_plane_box):
            if type1 == GeomType.PLANE and type2 == GeomType.BOX:
                plane_box_wrapper(
                    naconmax_in,
                    geom1,
                    geom2,
                    worldid,
                    margin,
                    gap,
                    condim,
                    friction,
                    solref,
                    solreffriction,
                    solimp,
                    geoms,
                    collision_pairid_in[tid],
                    contact_dist_out,
                    contact_pos_out,
                    contact_frame_out,
                    contact_includemargin_out,
                    contact_friction_out,
                    contact_solref_out,
                    contact_solreffriction_out,
                    contact_solimp_out,
                    contact_dim_out,
                    contact_geom_out,
                    contact_efc_address_out,
                    contact_worldid_out,
                    contact_type_out,
                    contact_geomcollisionid_out,
                    nacon_out,
                )
        if ek.static(_enable_plane_mesh):
            if type1 == GeomType.PLANE and type2 == GeomType.MESH:
                plane_convex_wrapper(
                    naconmax_in,
                    geom1,
                    geom2,
                    worldid,
                    margin,
                    gap,
                    condim,
                    friction,
                    solref,
                    solreffriction,
                    solimp,
                    geoms,
                    collision_pairid_in[tid],
                    contact_dist_out,
                    contact_pos_out,
                    contact_frame_out,
                    contact_includemargin_out,
                    contact_friction_out,
                    contact_solref_out,
                    contact_solreffriction_out,
                    contact_solimp_out,
                    contact_dim_out,
                    contact_geom_out,
                    contact_efc_address_out,
                    contact_worldid_out,
                    contact_type_out,
                    contact_geomcollisionid_out,
                    nacon_out,
                )
        if ek.static(_enable_sphere_sphere):
            if type1 == GeomType.SPHERE and type2 == GeomType.SPHERE:
                sphere_sphere_wrapper(
                    naconmax_in,
                    geom1,
                    geom2,
                    worldid,
                    margin,
                    gap,
                    condim,
                    friction,
                    solref,
                    solreffriction,
                    solimp,
                    geoms,
                    collision_pairid_in[tid],
                    contact_dist_out,
                    contact_pos_out,
                    contact_frame_out,
                    contact_includemargin_out,
                    contact_friction_out,
                    contact_solref_out,
                    contact_solreffriction_out,
                    contact_solimp_out,
                    contact_dim_out,
                    contact_geom_out,
                    contact_efc_address_out,
                    contact_worldid_out,
                    contact_type_out,
                    contact_geomcollisionid_out,
                    nacon_out,
                )
        if ek.static(_enable_sphere_capsule):
            if type1 == GeomType.SPHERE and type2 == GeomType.CAPSULE:
                sphere_capsule_wrapper(
                    naconmax_in,
                    geom1,
                    geom2,
                    worldid,
                    margin,
                    gap,
                    condim,
                    friction,
                    solref,
                    solreffriction,
                    solimp,
                    geoms,
                    collision_pairid_in[tid],
                    contact_dist_out,
                    contact_pos_out,
                    contact_frame_out,
                    contact_includemargin_out,
                    contact_friction_out,
                    contact_solref_out,
                    contact_solreffriction_out,
                    contact_solimp_out,
                    contact_dim_out,
                    contact_geom_out,
                    contact_efc_address_out,
                    contact_worldid_out,
                    contact_type_out,
                    contact_geomcollisionid_out,
                    nacon_out,
                )
        if ek.static(_enable_sphere_cylinder):
            if type1 == GeomType.SPHERE and type2 == GeomType.CYLINDER:
                sphere_cylinder_wrapper(
                    naconmax_in,
                    geom1,
                    geom2,
                    worldid,
                    margin,
                    gap,
                    condim,
                    friction,
                    solref,
                    solreffriction,
                    solimp,
                    geoms,
                    collision_pairid_in[tid],
                    contact_dist_out,
                    contact_pos_out,
                    contact_frame_out,
                    contact_includemargin_out,
                    contact_friction_out,
                    contact_solref_out,
                    contact_solreffriction_out,
                    contact_solimp_out,
                    contact_dim_out,
                    contact_geom_out,
                    contact_efc_address_out,
                    contact_worldid_out,
                    contact_type_out,
                    contact_geomcollisionid_out,
                    nacon_out,
                )
        if ek.static(_enable_sphere_box):
            if type1 == GeomType.SPHERE and type2 == GeomType.BOX:
                sphere_box_wrapper(
                    naconmax_in,
                    geom1,
                    geom2,
                    worldid,
                    margin,
                    gap,
                    condim,
                    friction,
                    solref,
                    solreffriction,
                    solimp,
                    geoms,
                    collision_pairid_in[tid],
                    contact_dist_out,
                    contact_pos_out,
                    contact_frame_out,
                    contact_includemargin_out,
                    contact_friction_out,
                    contact_solref_out,
                    contact_solreffriction_out,
                    contact_solimp_out,
                    contact_dim_out,
                    contact_geom_out,
                    contact_efc_address_out,
                    contact_worldid_out,
                    contact_type_out,
                    contact_geomcollisionid_out,
                    nacon_out,
                )
        if ek.static(_enable_capsule_capsule):
            if type1 == GeomType.CAPSULE and type2 == GeomType.CAPSULE:
                capsule_capsule_wrapper(
                    naconmax_in,
                    geom1,
                    geom2,
                    worldid,
                    margin,
                    gap,
                    condim,
                    friction,
                    solref,
                    solreffriction,
                    solimp,
                    geoms,
                    collision_pairid_in[tid],
                    contact_dist_out,
                    contact_pos_out,
                    contact_frame_out,
                    contact_includemargin_out,
                    contact_friction_out,
                    contact_solref_out,
                    contact_solreffriction_out,
                    contact_solimp_out,
                    contact_dim_out,
                    contact_geom_out,
                    contact_efc_address_out,
                    contact_worldid_out,
                    contact_type_out,
                    contact_geomcollisionid_out,
                    nacon_out,
                )
        if ek.static(_enable_capsule_box):
            if type1 == GeomType.CAPSULE and type2 == GeomType.BOX:
                capsule_box_wrapper(
                    naconmax_in,
                    geom1,
                    geom2,
                    worldid,
                    margin,
                    gap,
                    condim,
                    friction,
                    solref,
                    solreffriction,
                    solimp,
                    geoms,
                    collision_pairid_in[tid],
                    contact_dist_out,
                    contact_pos_out,
                    contact_frame_out,
                    contact_includemargin_out,
                    contact_friction_out,
                    contact_solref_out,
                    contact_solreffriction_out,
                    contact_solimp_out,
                    contact_dim_out,
                    contact_geom_out,
                    contact_efc_address_out,
                    contact_worldid_out,
                    contact_type_out,
                    contact_geomcollisionid_out,
                    nacon_out,
                )
        if ek.static(_enable_box_box):
            if type1 == GeomType.BOX and type2 == GeomType.BOX:
                box_box_wrapper(
                    naconmax_in,
                    geom1,
                    geom2,
                    worldid,
                    margin,
                    gap,
                    condim,
                    friction,
                    solref,
                    solreffriction,
                    solimp,
                    geoms,
                    collision_pairid_in[tid],
                    contact_dist_out,
                    contact_pos_out,
                    contact_frame_out,
                    contact_includemargin_out,
                    contact_friction_out,
                    contact_solref_out,
                    contact_solreffriction_out,
                    contact_solimp_out,
                    contact_dim_out,
                    contact_geom_out,
                    contact_efc_address_out,
                    contact_worldid_out,
                    contact_type_out,
                    contact_geomcollisionid_out,
                    nacon_out,
                )

    return primitive_narrowphase


_PRIMITIVE_COLLISIONS = {
    (GeomType.PLANE, GeomType.SPHERE): plane_sphere_wrapper,
    (GeomType.PLANE, GeomType.CAPSULE): plane_capsule_wrapper,
    (GeomType.PLANE, GeomType.ELLIPSOID): plane_ellipsoid_wrapper,
    (GeomType.PLANE, GeomType.CYLINDER): plane_cylinder_wrapper,
    (GeomType.PLANE, GeomType.BOX): plane_box_wrapper,
    (GeomType.PLANE, GeomType.MESH): plane_convex_wrapper,
    (GeomType.SPHERE, GeomType.SPHERE): sphere_sphere_wrapper,
    (GeomType.SPHERE, GeomType.CAPSULE): sphere_capsule_wrapper,
    (GeomType.SPHERE, GeomType.CYLINDER): sphere_cylinder_wrapper,
    (GeomType.SPHERE, GeomType.BOX): sphere_box_wrapper,
    (GeomType.CAPSULE, GeomType.CAPSULE): capsule_capsule_wrapper,
    (GeomType.CAPSULE, GeomType.BOX): capsule_box_wrapper,
    (GeomType.BOX, GeomType.BOX): box_box_wrapper,
}


_PRIMITIVE_COLLISION_TYPES = []
_PRIMITIVE_COLLISION_FUNC = []


def _collision_table_pairs(collision_table):
    return {
        (GeomType(int(pair[0])), GeomType(int(pair[1])))
        for pair in collision_table
    }


@event_scope
def primitive_narrowphase(m: Model, d: Data, ctx: CollisionContext, collision_table) -> None:
    """Runs collision detection on primitive geom pairs discovered during broadphase.

    This function processes collision pairs involving primitive shapes that were
    identified during the broadphase stage. It computes detailed contact information
    such as distance, position, and frame, and populates the `d.contact` array.

    The primitive geom types: `PLANE`, `SPHERE`, `CAPSULE`, `CYLINDER`, and `BOX`.

    Additionally, collisions between planes and convex hulls.

    To improve performance, it dynamically builds and launches a kernel tailored to
    the specific primitive collision types present in the model, avoiding
    unnecessary checks for non-existent collision pairs.
    """
    table = _collision_table_pairs(collision_table)
    for types, func in _PRIMITIVE_COLLISIONS.items():
        idx = upper_trid_index(len(GeomType), types[0].value, types[1].value)
        has_geom_pair = bool(m.geom_pair_type_count[idx])
        if types in table:
            if has_geom_pair and types not in _PRIMITIVE_COLLISION_TYPES:
                _PRIMITIVE_COLLISION_TYPES.append(types)
                _PRIMITIVE_COLLISION_FUNC.append(func)
        elif has_geom_pair and types in _PRIMITIVE_COLLISION_TYPES:
            # A pair can switch between primitive and convex dispatch (for
            # example when native box-box CCD is disabled). Do not retain the
            # old primitive branch for the next collision call.
            stale_index = _PRIMITIVE_COLLISION_TYPES.index(types)
            _PRIMITIVE_COLLISION_TYPES.pop(stale_index)
            _PRIMITIVE_COLLISION_FUNC.pop(stale_index)

    if not _PRIMITIVE_COLLISION_TYPES:
        return

    enabled = {types: True for types in _PRIMITIVE_COLLISION_TYPES}
    kernel = _primitive_narrowphase(
        (GeomType.PLANE, GeomType.SPHERE) in enabled,
        (GeomType.PLANE, GeomType.CAPSULE) in enabled,
        (GeomType.PLANE, GeomType.ELLIPSOID) in enabled,
        (GeomType.PLANE, GeomType.CYLINDER) in enabled,
        (GeomType.PLANE, GeomType.BOX) in enabled,
        (GeomType.PLANE, GeomType.MESH) in enabled,
        (GeomType.SPHERE, GeomType.SPHERE) in enabled,
        (GeomType.SPHERE, GeomType.CAPSULE) in enabled,
        (GeomType.SPHERE, GeomType.CYLINDER) in enabled,
        (GeomType.SPHERE, GeomType.BOX) in enabled,
        (GeomType.CAPSULE, GeomType.CAPSULE) in enabled,
        (GeomType.CAPSULE, GeomType.BOX) in enabled,
        (GeomType.BOX, GeomType.BOX) in enabled,
    )
    device = str(getattr(d.geom_xpos, "device", "cpu"))
    ek.launch(
        kernel,
        args=[
            m.geom_type,
            m.geom_condim,
            m.geom_dataid,
            m.geom_priority,
            m.geom_solmix,
            m.geom_solref,
            m.geom_solimp,
            m.geom_size,
            m.geom_friction,
            m.geom_margin,
            m.geom_gap,
            m.mesh_vertadr,
            m.mesh_vertnum,
            m.mesh_graphadr,
            m.mesh_vert,
            m.mesh_graph,
            m.mesh_polynum,
            m.mesh_polyadr,
            m.mesh_polynormal,
            m.mesh_polyvertadr,
            m.mesh_polyvertnum,
            m.mesh_polyvert,
            m.mesh_polymapadr,
            m.mesh_polymapnum,
            m.mesh_polymap,
            m.pair_dim,
            m.pair_solref,
            m.pair_solreffriction,
            m.pair_solimp,
            m.pair_margin,
            m.pair_gap,
            m.pair_friction,
            d.geom_xpos,
            d.geom_xmat,
            int(d.naconmax),
            d.ncollision,
            ctx.collision_pair,
            ctx.collision_pairid,
            ctx.collision_worldid,
            d.contact.dist,
            d.contact.pos,
            d.contact.frame,
            d.contact.includemargin,
            d.contact.friction,
            d.contact.solref,
            d.contact.solreffriction,
            d.contact.solimp,
            d.contact.dim,
            d.contact.geom,
            d.contact.efc_address,
            d.contact.worldid,
            d.contact.type,
            d.contact.geomcollisionid,
            d.nacon,
        ],
        device=device,
        dim=int(d.naconmax),
    )
