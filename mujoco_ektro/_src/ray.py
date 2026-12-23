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

from dataclasses import dataclass

import ektro as ek
from mujoco_ektro._src.math import quat_to_mat
from mujoco_ektro._src.math import quat_z2vec
from mujoco_ektro._src.types import Data
from mujoco_ektro._src.types import GeomType
from mujoco_ektro._src.types import MJ_MAXVAL
from mujoco_ektro._src.types import MJ_MINVAL
from mujoco_ektro._src.types import Model
from mujoco_ektro._src.types import RenderContext
from mujoco_ektro._src.types import vec6



@dataclass(frozen=True, slots=True)
class RayContext:
    """Materialized geom resource for the formal ray context path."""

    device: str
    enabled_geom_ids: ek.EkArray

    @property
    def enabled_geom_count(self) -> int:
        return int(self.enabled_geom_ids.shape[0])


def _require_fields(obj: object, owner: str, fields: tuple[str, ...]) -> None:
    for field in fields:
        if getattr(obj, field, None) is None:
            raise ValueError(f"{owner}.{field} is required by ray.rays non-BVH contract")


@ek.func
def _safe_div_ray(num: ek.float32, den: ek.float32) -> ek.float32:
    denom = den
    if denom == 0.0:
        denom = ek.float32(MJ_MINVAL)
    return num / denom


@ek.func
def _ray_aabb_interval(
    pnt: ek.vec3,
    vec: ek.vec3,
    lower: ek.vec3,
    upper: ek.vec3,
    max_dist: ek.float32,
) -> bool:
    tmin = ek.float32(0.0)
    tmax = max_dist
    hit = True
    for axis in range(3):
        direction = vec[axis]
        origin = pnt[axis]
        if ek.math.abs(direction) <= MJ_MINVAL:
            if origin < lower[axis] or origin > upper[axis]:
                hit = False
        else:
            inv_direction = 1.0 / direction
            t0 = (lower[axis] - origin) * inv_direction
            t1 = (upper[axis] - origin) * inv_direction
            if t0 > t1:
                swap = t0
                t0 = t1
                t1 = swap
            tmin = ek.math.max(tmin, t0)
            tmax = ek.math.min(tmax, t1)
            if tmax < tmin:
                hit = False
    return hit and tmax >= 0.0 and tmin < max_dist


@ek.func
def _ray_map(pos: ek.vec3, mat: ek.mat33, pnt: ek.vec3, vec: ek.vec3) -> tuple[ek.vec3, ek.vec3]:
    mat_t = ek.math.transpose(mat)
    lpnt = mat_t @ (pnt - pos)
    lvec = mat_t @ vec
    return lpnt, lvec


@ek.func
def _ray_eliminate(
    body_weldid: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    geom_matid: ek.array[ek.int32],
    geom_group: ek.array[ek.int32],
    geom_rgba: ek.array[ek.vec4],
    mat_rgba: ek.array[ek.vec4],
    geomid: int,
    geomgroup: vec6,
    flg_static: bool,
    bodyexclude: int,
) -> bool:
    bodyid = geom_bodyid[geomid]
    matid = geom_matid[geomid]

    if bodyid == bodyexclude:
        return True
    if matid < 0 and geom_rgba[geomid][3] == 0.0:
        return True
    if matid >= 0 and mat_rgba[matid][3] == 0.0:
        return True
    if not flg_static and body_weldid[bodyid] == 0:
        return True

    if (
        geomgroup[0] == -1.0
        and geomgroup[1] == -1.0
        and geomgroup[2] == -1.0
        and geomgroup[3] == -1.0
        and geomgroup[4] == -1.0
        and geomgroup[5] == -1.0
    ):
        return False

    groupid = ek.math.min(5, ek.math.max(0, geom_group[geomid]))
    return geomgroup[groupid] == 0.0


@ek.func
def _ray_quad(a: ek.float32, b: ek.float32, c: ek.float32) -> tuple[ek.float32, ek.vec2]:
    det = b * b - a * c
    if det < MJ_MINVAL:
        return -1.0, ek.vec2(-1.0, -1.0)

    det_sqrt = ek.math.sqrt(det)
    den = _safe_div_ray(1.0, a)
    x0 = (-b - det_sqrt) * den
    x1 = (-b + det_sqrt) * den
    roots = ek.vec2(x0, x1)

    if x0 >= 0.0:
        return x0, roots
    if x1 >= 0.0:
        return x1, roots
    return -1.0, roots


@ek.func
def _ray_triangle(
    v0: ek.vec3,
    v1: ek.vec3,
    v2: ek.vec3,
    pnt: ek.vec3,
    vec: ek.vec3,
    b0: ek.vec3,
    b1: ek.vec3,
) -> tuple[ek.float32, ek.vec3]:
    dif0 = v0 - pnt
    dif1 = v1 - pnt
    dif2 = v2 - pnt

    planar_00 = ek.math.dot(dif0, b0)
    planar_01 = ek.math.dot(dif0, b1)
    planar_10 = ek.math.dot(dif1, b0)
    planar_11 = ek.math.dot(dif1, b1)
    planar_20 = ek.math.dot(dif2, b0)
    planar_21 = ek.math.dot(dif2, b1)

    same_side_0 = (planar_00 > 0.0 and planar_10 > 0.0 and planar_20 > 0.0) or (
        planar_00 < 0.0 and planar_10 < 0.0 and planar_20 < 0.0
    )
    same_side_1 = (planar_01 > 0.0 and planar_11 > 0.0 and planar_21 > 0.0) or (
        planar_01 < 0.0 and planar_11 < 0.0 and planar_21 < 0.0
    )
    if same_side_0 or same_side_1:
        return -1.0, ek.vec3(0.0, 0.0, 0.0)

    a00 = planar_00 - planar_20
    a10 = planar_10 - planar_20
    a01 = planar_01 - planar_21
    a11 = planar_11 - planar_21
    rhs = ek.vec2(-planar_20, -planar_21)

    det = a00 * a11 - a10 * a01
    if ek.math.abs(det) < MJ_MINVAL:
        return -1.0, ek.vec3(0.0, 0.0, 0.0)

    t0 = (a11 * rhs[0] - a10 * rhs[1]) / det
    t1 = (-a01 * rhs[0] + a00 * rhs[1]) / det
    if t0 < 0.0 or t1 < 0.0 or t0 + t1 > 1.0:
        return -1.0, ek.vec3(0.0, 0.0, 0.0)

    edge0 = v0 - v2
    edge1 = v1 - v2
    from_v2 = pnt - v2
    normal = ek.math.cross(edge0, edge1)
    denom = ek.math.dot(vec, normal)
    if ek.math.abs(denom) < MJ_MINVAL:
        return -1.0, ek.vec3(0.0, 0.0, 0.0)

    dist = -ek.math.dot(from_v2, normal) / denom
    if dist >= 0.0:
        normal = ek.math.normalize(normal)
        return dist, normal
    return -1.0, ek.vec3(0.0, 0.0, 0.0)


@ek.func
def _ray_triangle_with_bary(
    v0: ek.vec3,
    v1: ek.vec3,
    v2: ek.vec3,
    pnt: ek.vec3,
    vec: ek.vec3,
    b0: ek.vec3,
    b1: ek.vec3,
) -> tuple[ek.float32, ek.vec3, ek.float32, ek.float32]:
    """Triangle intersection returning the first two barycentric coordinates."""
    dif0 = v0 - pnt
    dif1 = v1 - pnt
    dif2 = v2 - pnt
    planar_00 = ek.math.dot(dif0, b0)
    planar_01 = ek.math.dot(dif0, b1)
    planar_10 = ek.math.dot(dif1, b0)
    planar_11 = ek.math.dot(dif1, b1)
    planar_20 = ek.math.dot(dif2, b0)
    planar_21 = ek.math.dot(dif2, b1)
    same_side_0 = (planar_00 > 0.0 and planar_10 > 0.0 and planar_20 > 0.0) or (
        planar_00 < 0.0 and planar_10 < 0.0 and planar_20 < 0.0
    )
    same_side_1 = (planar_01 > 0.0 and planar_11 > 0.0 and planar_21 > 0.0) or (
        planar_01 < 0.0 and planar_11 < 0.0 and planar_21 < 0.0
    )
    if same_side_0 or same_side_1:
        return -1.0, ek.vec3(0.0, 0.0, 0.0), 0.0, 0.0
    a00 = planar_00 - planar_20
    a10 = planar_10 - planar_20
    a01 = planar_01 - planar_21
    a11 = planar_11 - planar_21
    det = a00 * a11 - a10 * a01
    if ek.math.abs(det) < MJ_MINVAL:
        return -1.0, ek.vec3(0.0, 0.0, 0.0), 0.0, 0.0
    t0 = (a11 * (-planar_20) - a10 * (-planar_21)) / det
    t1 = (-a01 * (-planar_20) + a00 * (-planar_21)) / det
    if t0 < 0.0 or t1 < 0.0 or t0 + t1 > 1.0:
        return -1.0, ek.vec3(0.0, 0.0, 0.0), 0.0, 0.0
    edge0 = v0 - v2
    edge1 = v1 - v2
    normal = ek.math.cross(edge0, edge1)
    denom = ek.math.dot(vec, normal)
    if ek.math.abs(denom) < MJ_MINVAL:
        return -1.0, ek.vec3(0.0, 0.0, 0.0), 0.0, 0.0
    dist = -ek.math.dot(pnt - v2, normal) / denom
    if dist >= 0.0:
        return dist, ek.math.normalize(normal), t0, t1
    return -1.0, ek.vec3(0.0, 0.0, 0.0), 0.0, 0.0


@ek.func
def ray_plane(pos: ek.vec3, mat: ek.mat33, size: ek.vec3, pnt: ek.vec3, vec: ek.vec3) -> tuple[ek.float32, ek.vec3]:
    lpnt, lvec = _ray_map(pos, mat, pnt, vec)
    if lvec[2] > -MJ_MINVAL:
        return -1.0, ek.vec3(0.0, 0.0, 0.0)

    x = -lpnt[2] / lvec[2]
    if x < 0.0:
        return -1.0, ek.vec3(0.0, 0.0, 0.0)

    p = ek.vec2(lpnt[0] + x * lvec[0], lpnt[1] + x * lvec[1])
    in_x = size[0] <= 0.0 or ek.math.abs(p[0]) <= size[0]
    in_y = size[1] <= 0.0 or ek.math.abs(p[1]) <= size[1]
    if in_x and in_y:
        normal = ek.vec3(mat[0, 2], mat[1, 2], mat[2, 2])
        return x, normal
    return -1.0, ek.vec3(0.0, 0.0, 0.0)


@ek.func
def ray_sphere(pos: ek.vec3, dist_sqr: ek.float32, pnt: ek.vec3, vec: ek.vec3) -> tuple[ek.float32, ek.vec3]:
    dif = pnt - pos
    a = ek.math.dot(vec, vec)
    b = ek.math.dot(vec, dif)
    c = ek.math.dot(dif, dif) - dist_sqr

    sol, _roots = _ray_quad(a, b, c)
    if sol >= 0.0:
        point = pnt + vec * sol
        normal = ek.math.normalize(point - pos)
        return sol, normal
    return sol, ek.vec3(0.0, 0.0, 0.0)


@ek.func
def ray_capsule(pos: ek.vec3, mat: ek.mat33, size: ek.vec3, pnt: ek.vec3, vec: ek.vec3) -> tuple[ek.float32, ek.vec3]:
    ssz = size[0] + size[1]
    dist_sphere, _normal_sphere = ray_sphere(pos, ssz * ssz, pnt, vec)
    if dist_sphere < 0.0:
        return -1.0, ek.vec3(0.0, 0.0, 0.0)

    lpnt, lvec = _ray_map(pos, mat, pnt, vec)
    x = ek.float32(-1.0)
    part = 0

    sq_size0 = size[0] * size[0]
    a = lvec[0] * lvec[0] + lvec[1] * lvec[1]
    b = lvec[0] * lpnt[0] + lvec[1] * lpnt[1]
    c = lpnt[0] * lpnt[0] + lpnt[1] * lpnt[1] - sq_size0
    sol, _roots = _ray_quad(a, b, c)
    if sol >= 0.0 and ek.math.abs(lpnt[2] + sol * lvec[2]) <= size[1]:
        x = sol

    ldif = ek.vec3(lpnt[0], lpnt[1], lpnt[2] - size[1])
    a_cap = a + lvec[2] * lvec[2]
    b_cap = ek.math.dot(lvec, ldif)
    c_cap = ek.math.dot(ldif, ldif) - sq_size0
    _sol_top, roots_top = _ray_quad(a_cap, b_cap, c_cap)
    for i in range(2):
        root = roots_top[i]
        if root >= 0.0 and lpnt[2] + root * lvec[2] >= size[1]:
            if x < 0.0 or root < x:
                x = root
                part = 1

    ldif = ek.vec3(lpnt[0], lpnt[1], lpnt[2] + size[1])
    b_cap = ek.math.dot(lvec, ldif)
    c_cap = ek.math.dot(ldif, ldif) - sq_size0
    _sol_bottom, roots_bottom = _ray_quad(a_cap, b_cap, c_cap)
    for i in range(2):
        root = roots_bottom[i]
        if root >= 0.0 and lpnt[2] + root * lvec[2] <= -size[1]:
            if x < 0.0 or root < x:
                x = root
                part = -1

    if x < 0.0:
        return -1.0, ek.vec3(0.0, 0.0, 0.0)

    normal_z = ek.float32(0.0)
    if part != 0:
        normal_z = lpnt[2] + lvec[2] * x - size[1] * float(part)
    normal = ek.vec3(lpnt[0] + lvec[0] * x, lpnt[1] + lvec[1] * x, normal_z)
    normal = ek.math.normalize(normal)
    normal = mat @ normal
    return x, normal


@ek.func
def ray_ellipsoid(pos: ek.vec3, mat: ek.mat33, size: ek.vec3, pnt: ek.vec3, vec: ek.vec3) -> tuple[ek.float32, ek.vec3]:
    lpnt, lvec = _ray_map(pos, mat, pnt, vec)
    inv_size2 = ek.vec3(
        _safe_div_ray(1.0, size[0] * size[0]),
        _safe_div_ray(1.0, size[1] * size[1]),
        _safe_div_ray(1.0, size[2] * size[2]),
    )
    scaled_vec = ek.vec3(inv_size2[0] * lvec[0], inv_size2[1] * lvec[1], inv_size2[2] * lvec[2])
    scaled_pnt = ek.vec3(inv_size2[0] * lpnt[0], inv_size2[1] * lpnt[1], inv_size2[2] * lpnt[2])
    a = ek.math.dot(scaled_vec, lvec)
    b = ek.math.dot(scaled_vec, lpnt)
    c = ek.math.dot(scaled_pnt, lpnt) - 1.0
    sol, _roots = _ray_quad(a, b, c)
    if sol >= 0.0:
        local_hit = lpnt + lvec * sol
        normal = ek.vec3(inv_size2[0] * local_hit[0], inv_size2[1] * local_hit[1], inv_size2[2] * local_hit[2])
        normal = mat @ ek.math.normalize(normal)
        return sol, normal
    return sol, ek.vec3(0.0, 0.0, 0.0)


@ek.func
def ray_cylinder(pos: ek.vec3, mat: ek.mat33, size: ek.vec3, pnt: ek.vec3, vec: ek.vec3) -> tuple[ek.float32, ek.vec3]:
    ssz = size[0] * size[0] + size[1] * size[1]
    dist_sphere, _normal_sphere = ray_sphere(pos, ssz, pnt, vec)
    if dist_sphere < 0.0:
        return -1.0, ek.vec3(0.0, 0.0, 0.0)

    lpnt, lvec = _ray_map(pos, mat, pnt, vec)
    x = ek.float32(-1.0)
    part = 0

    if ek.math.abs(lvec[2]) > MJ_MINVAL:
        for side_index in range(2):
            side = -1
            if side_index == 1:
                side = 1
            sol = (float(side) * size[1] - lpnt[2]) / lvec[2]
            if sol >= 0.0:
                p = ek.vec2(lpnt[0] + sol * lvec[0], lpnt[1] + sol * lvec[1])
                if ek.math.dot(p, p) <= size[0] * size[0]:
                    if x < 0.0 or sol < x:
                        x = sol
                        part = side

    a = lvec[0] * lvec[0] + lvec[1] * lvec[1]
    b = lvec[0] * lpnt[0] + lvec[1] * lpnt[1]
    c = lpnt[0] * lpnt[0] + lpnt[1] * lpnt[1] - size[0] * size[0]
    sol, _roots = _ray_quad(a, b, c)
    if sol >= 0.0 and ek.math.abs(lpnt[2] + sol * lvec[2]) <= size[1]:
        if x < 0.0 or sol < x:
            x = sol
            part = 0

    if x < 0.0:
        return -1.0, ek.vec3(0.0, 0.0, 0.0)

    normal = ek.vec3(0.0, 0.0, float(part))
    if part == 0:
        normal = ek.vec3(lpnt[0] + lvec[0] * x, lpnt[1] + lvec[1] * x, 0.0)
        normal = ek.math.normalize(normal)
    normal = mat @ normal
    return x, normal


@ek.func
def _box_face_axes(axis: int) -> tuple[int, int]:
    id0 = 1
    id1 = 2
    if axis == 1:
        id0 = 0
        id1 = 2
    elif axis == 2:
        id0 = 0
        id1 = 1
    return id0, id1


@ek.func
def _box_normal(axis: int, side: int) -> ek.vec3:
    if axis == 0:
        return ek.vec3(float(side), 0.0, 0.0)
    if axis == 1:
        return ek.vec3(0.0, float(side), 0.0)
    return ek.vec3(0.0, 0.0, float(side))


@ek.func
def _ray_box_face(axis: int, side: int, lpnt: ek.vec3, lvec: ek.vec3, box_size: ek.vec3) -> ek.float32:
    axis_pnt = lpnt[2]
    axis_vec = lvec[2]
    axis_size = box_size[2]
    p0_base = lpnt[0]
    p0_vec = lvec[0]
    p0_size = box_size[0]
    p1_base = lpnt[1]
    p1_vec = lvec[1]
    p1_size = box_size[1]

    if axis == 0:
        axis_pnt = lpnt[0]
        axis_vec = lvec[0]
        axis_size = box_size[0]
        p0_base = lpnt[1]
        p0_vec = lvec[1]
        p0_size = box_size[1]
        p1_base = lpnt[2]
        p1_vec = lvec[2]
        p1_size = box_size[2]
    elif axis == 1:
        axis_pnt = lpnt[1]
        axis_vec = lvec[1]
        axis_size = box_size[1]
        p0_base = lpnt[0]
        p0_vec = lvec[0]
        p0_size = box_size[0]
        p1_base = lpnt[2]
        p1_vec = lvec[2]
        p1_size = box_size[2]

    if ek.math.abs(axis_vec) <= MJ_MINVAL:
        return -1.0

    side_sign = -1.0
    if side > 0:
        side_sign = 1.0
    sol = (side_sign * axis_size - axis_pnt) / axis_vec
    if sol < 0.0:
        return -1.0

    p0 = p0_base + sol * p0_vec
    p1 = p1_base + sol * p1_vec
    if ek.math.abs(p0) <= p0_size and ek.math.abs(p1) <= p1_size:
        return sol
    return -1.0


@ek.func
def _ray_box_face_x(side: int, lpnt: ek.vec3, lvec: ek.vec3, box_size: ek.vec3) -> ek.float32:
    side_sign = -1.0
    if side > 0:
        side_sign = 1.0
    if ek.math.abs(lvec[0]) <= MJ_MINVAL:
        return -1.0
    sol = (side_sign * box_size[0] - lpnt[0]) / lvec[0]
    if sol < 0.0:
        return -1.0
    p0 = lpnt[1] + sol * lvec[1]
    p1 = lpnt[2] + sol * lvec[2]
    if ek.math.abs(p0) <= box_size[1] and ek.math.abs(p1) <= box_size[2]:
        return sol
    return -1.0


@ek.func
def _ray_box_face_y(side: int, lpnt: ek.vec3, lvec: ek.vec3, box_size: ek.vec3) -> ek.float32:
    side_sign = -1.0
    if side > 0:
        side_sign = 1.0
    if ek.math.abs(lvec[1]) <= MJ_MINVAL:
        return -1.0
    sol = (side_sign * box_size[1] - lpnt[1]) / lvec[1]
    if sol < 0.0:
        return -1.0
    p0 = lpnt[0] + sol * lvec[0]
    p1 = lpnt[2] + sol * lvec[2]
    if ek.math.abs(p0) <= box_size[0] and ek.math.abs(p1) <= box_size[2]:
        return sol
    return -1.0


@ek.func
def _ray_box_face_z(side: int, lpnt: ek.vec3, lvec: ek.vec3, box_size: ek.vec3) -> ek.float32:
    side_sign = -1.0
    if side > 0:
        side_sign = 1.0
    if ek.math.abs(lvec[2]) <= MJ_MINVAL:
        return -1.0
    sol = (side_sign * box_size[2] - lpnt[2]) / lvec[2]
    if sol < 0.0:
        return -1.0
    p0 = lpnt[0] + sol * lvec[0]
    p1 = lpnt[1] + sol * lvec[1]
    if ek.math.abs(p0) <= box_size[0] and ek.math.abs(p1) <= box_size[1]:
        return sol
    return -1.0


@ek.func
def ray_box(pos: ek.vec3, mat: ek.mat33, size: ek.vec3, pnt: ek.vec3, vec: ek.vec3) -> tuple[ek.float32, ek.vec3]:
    dist_sphere, _normal_sphere = ray_sphere(pos, ek.math.dot(size, size), pnt, vec)
    if dist_sphere < 0.0:
        return -1.0, ek.vec3(0.0, 0.0, 0.0)

    lpnt, lvec = _ray_map(pos, mat, pnt, vec)
    x = ek.float32(-1.0)
    face_axis = -1
    face_side = -1

    for side_index in range(2):
        side = -1
        if side_index == 1:
            side = 1

        sol = _ray_box_face_x(side, lpnt, lvec, size)
        if sol >= 0.0:
            if x < 0.0 or sol < x:
                x = sol
                face_axis = 0
                face_side = side

        sol = _ray_box_face_y(side, lpnt, lvec, size)
        if sol >= 0.0:
            if x < 0.0 or sol < x:
                x = sol
                face_axis = 1
                face_side = side

        sol = _ray_box_face_z(side, lpnt, lvec, size)
        if sol >= 0.0:
            if x < 0.0 or sol < x:
                x = sol
                face_axis = 2
                face_side = side

    if x >= 0.0:
        normal = mat @ _box_normal(face_axis, face_side)
        return x, normal
    return -1.0, ek.vec3(0.0, 0.0, 0.0)


@ek.func
def ray_mesh(
    nmeshface: int,
    mesh_vertadr: ek.array[ek.int32],
    mesh_faceadr: ek.array[ek.int32],
    mesh_vert: ek.array[ek.vec3],
    mesh_face: ek.array[ek.vec3i],
    data_id: int,
    pos: ek.vec3,
    mat: ek.mat33,
    size: ek.vec3,
    pnt: ek.vec3,
    vec: ek.vec3,
) -> tuple[ek.float32, ek.vec3]:
    dist_box, _normal_box = ray_box(pos, mat, size, pnt, vec)
    if dist_box < 0.0:
        return -1.0, ek.vec3(0.0, 0.0, 0.0)

    lpnt, lvec = _ray_map(pos, mat, pnt, vec)
    if ek.math.abs(lvec[0]) < ek.math.abs(lvec[1]):
        if ek.math.abs(lvec[0]) < ek.math.abs(lvec[2]):
            b0 = ek.vec3(0.0, lvec[2], -lvec[1])
        else:
            b0 = ek.vec3(lvec[1], -lvec[0], 0.0)
    else:
        if ek.math.abs(lvec[1]) < ek.math.abs(lvec[2]):
            b0 = ek.vec3(-lvec[2], 0.0, lvec[0])
        else:
            b0 = ek.vec3(lvec[1], -lvec[0], 0.0)
    b0 = ek.math.normalize(b0)
    b1 = ek.math.normalize(ek.math.cross(lvec, b0))

    x = ek.float32(-1.0)
    normal = ek.vec3(0.0, 0.0, 0.0)
    vert_start = mesh_vertadr[data_id]
    face_start = mesh_faceadr[data_id]
    face_end = nmeshface
    if data_id + 1 < mesh_faceadr.shape[0]:
        face_end = mesh_faceadr[data_id + 1]

    for faceid in range(face_start, face_end):
        face = mesh_face[faceid]
        v0 = mesh_vert[vert_start + face[0]]
        v1 = mesh_vert[vert_start + face[1]]
        v2 = mesh_vert[vert_start + face[2]]
        dist, normal_tri = _ray_triangle(v0, v1, v2, lpnt, lvec, b0, b1)
        if dist >= 0.0 and (x < 0.0 or dist < x):
            x = dist
            normal = normal_tri
    normal = mat @ normal
    return x, normal


def ray_mesh_with_bvh(
    mesh_bvh_id: object,
    mesh_geom_id: int,
    pos: ek.vec3,
    mat: ek.mat33,
    pnt: ek.vec3,
    vec: ek.vec3,
    max_t: float,
    cull_backfaces: bool,
) -> tuple[float, ek.vec3, float, float, int, int]:
    """Reference entry for opaque mesh BVH queries.

    Ektro currently exposes mesh topology and positions but no device-side
    ``mesh_query_ray`` operation or opaque mesh handle array.  The formal
    materialized ray path uses the explicit packed BVH kernels instead.
    """
    del mesh_bvh_id, mesh_geom_id, pos, mat, pnt, vec, max_t, cull_backfaces
    raise NotImplementedError("ray_mesh_with_bvh requires an Ektro opaque mesh ray-query API")


def ray_mesh_with_bvh_anyhit(
    mesh_bvh_id: object,
    mesh_geom_id: int,
    pos: ek.vec3,
    mat: ek.mat33,
    pnt: ek.vec3,
    vec: ek.vec3,
    max_t: float,
) -> bool:
    """Reference any-hit entry unavailable without opaque mesh queries."""
    del mesh_bvh_id, mesh_geom_id, pos, mat, pnt, vec, max_t
    raise NotImplementedError("ray_mesh_with_bvh_anyhit requires an Ektro opaque mesh ray-query API")


@ek.func
def ray_flex_with_bvh(
    node_count: int,
    group_roots: ek.array[ek.int32],
    node_lower: ek.array[ek.vec3],
    node_upper: ek.array[ek.vec3],
    node_left: ek.array[ek.int32],
    node_escape: ek.array[ek.int32],
    leaf_adr: ek.array[ek.int32],
    leaf_num: ek.array[ek.int32],
    leaf_ids: ek.array[ek.int32],
    face_point: ek.array[ek.vec3],
    face_index: ek.array[ek.int32],
    face_stride: int,
    worldid: int,
    pnt: ek.vec3,
    vec: ek.vec3,
    max_dist: ek.float32,
    cull_backfaces: bool,
) -> tuple[ek.float32, ek.vec3, ek.int32]:
    """Nearest flex surface hit through the materialized flex BVH.

    Warp reaches flex surfaces through ``wp.mesh_query_ray`` on an opaque mesh
    handle; Ektro has no opaque mesh ray-query API, so this keeps the reference
    entry point and takes the materialized BVH arrays instead.  The traversal
    mirrors the staged scene traversal (group base plus escape links) and tests
    the flex triangles directly, which are already in world space.
    """

    min_dist = max_dist
    min_normal = ek.vec3(0.0, 0.0, 0.0)
    min_face = ek.int32(-1)
    b0, b1 = _ray_basis_from_dir(vec)
    group_base = worldid * node_count
    node_id = group_roots[worldid] - group_base
    for _traversal_step in range(node_count):
        if node_id == -1:
            break
        bounds_id = group_base + node_id
        if not _ray_aabb_interval(pnt, vec, node_lower[bounds_id], node_upper[bounds_id], min_dist):
            node_id = node_escape[node_id]
            continue
        if node_left[node_id] >= 0:
            node_id = node_left[node_id]
            continue
        payload_begin = leaf_adr[node_id]
        payload_count = leaf_num[node_id]
        for payload_offset in range(payload_count):
            face = leaf_ids[payload_begin + payload_offset]
            # Leaf ids are local to the world's group, while the face arrays are
            # packed per world, so index through the world's face block.
            base = (worldid * face_stride + face) * 3
            v0 = face_point[face_index[base + 0]]
            v1 = face_point[face_index[base + 1]]
            v2 = face_point[face_index[base + 2]]
            hit_dist, hit_normal = _ray_triangle(v0, v1, v2, pnt, vec, b0, b1)
            is_backface = ek.math.dot(vec, hit_normal) > 0.0
            if hit_dist >= 0.0 and (not cull_backfaces or not is_backface) and hit_dist < min_dist:
                min_dist = hit_dist
                min_normal = hit_normal
                min_face = face
        node_id = node_escape[node_id]
    if min_face < 0:
        return ek.float32(-1.0), ek.vec3(0.0, 0.0, 0.0), ek.int32(-1)
    return min_dist, min_normal, min_face


def ray_flex_with_bvh_anyhit(
    flex_bvh_id: object,
    flexid: int,
    group_root: int,
    pnt: ek.vec3,
    vec: ek.vec3,
    max_t: float,
) -> bool:
    """Reference flex any-hit entry unavailable without opaque mesh queries."""
    del flex_bvh_id, flexid, group_root, pnt, vec, max_t
    raise NotImplementedError("ray_flex_with_bvh_anyhit requires an Ektro opaque mesh ray-query API")


@ek.func
def _ray_basis_from_dir(vec: ek.vec3) -> tuple[ek.vec3, ek.vec3]:
    if ek.math.abs(vec[0]) < ek.math.abs(vec[1]):
        if ek.math.abs(vec[0]) < ek.math.abs(vec[2]):
            b0 = ek.vec3(0.0, vec[2], -vec[1])
        else:
            b0 = ek.vec3(vec[1], -vec[0], 0.0)
    else:
        if ek.math.abs(vec[1]) < ek.math.abs(vec[2]):
            b0 = ek.vec3(-vec[2], 0.0, vec[0])
        else:
            b0 = ek.vec3(vec[1], -vec[0], 0.0)
    b0 = ek.math.normalize(b0)
    b1 = ek.math.normalize(ek.math.cross(vec, b0))
    return b0, b1


@ek.func
def ray_hfield_dense(
    geom_type: ek.array[ek.int32],
    geom_dataid: ek.array2d[ek.int32],
    hfield_size: ek.array[ek.vec4],
    hfield_nrow: ek.array[ek.int32],
    hfield_ncol: ek.array[ek.int32],
    hfield_adr: ek.array[ek.int32],
    hfield_data: ek.array[ek.float32],
    pos: ek.vec3,
    mat: ek.mat33,
    pnt: ek.vec3,
    vec: ek.vec3,
    geomid: int,
    worldid: int,
) -> tuple[ek.float32, ek.vec3]:
    if geom_type[geomid] != GeomType.HFIELD:
        return -1.0, ek.vec3(0.0, 0.0, 0.0)

    hid = geom_dataid[_ray_model_wid(worldid, geom_dataid.shape[0]), geomid]
    nrow = hfield_nrow[hid]
    ncol = hfield_ncol[hid]
    size = hfield_size[hid]
    adr = hfield_adr[hid]
    lpnt, lvec = _ray_map(pos, mat, pnt, vec)
    b0, b1 = _ray_basis_from_dir(lvec)

    dx = _safe_div_ray(2.0 * size[0], float(ncol - 1))
    dy = _safe_div_ray(2.0 * size[1], float(nrow - 1))
    x = ek.float32(-1.0)
    normal = ek.vec3(0.0, 0.0, 0.0)

    for r in range(nrow - 1):
        for c in range(ncol - 1):
            v00 = ek.vec3(dx * float(c) - size[0], dy * float(r) - size[1], hfield_data[adr + r * ncol + c] * size[2])
            v10 = ek.vec3(dx * float(c + 1) - size[0], dy * float(r) - size[1], hfield_data[adr + r * ncol + c + 1] * size[2])
            v11 = ek.vec3(
                dx * float(c + 1) - size[0],
                dy * float(r + 1) - size[1],
                hfield_data[adr + (r + 1) * ncol + c + 1] * size[2],
            )
            dist, normal_tri = _ray_triangle(v00, v10, v11, lpnt, lvec, b0, b1)
            if dist >= 0.0 and (x < 0.0 or dist < x):
                x = dist
                normal = normal_tri

            v01 = ek.vec3(dx * float(c) - size[0], dy * float(r + 1) - size[1], hfield_data[adr + (r + 1) * ncol + c] * size[2])
            dist, normal_tri = _ray_triangle(v00, v11, v01, lpnt, lvec, b0, b1)
            if dist >= 0.0 and (x < 0.0 or dist < x):
                x = dist
                normal = normal_tri

    normal = mat @ normal
    return x, normal


@ek.func
def ray_hfield(
    geom_type: ek.array[ek.int32],
    geom_dataid: ek.array2d[ek.int32],
    hfield_size: ek.array[ek.vec4],
    hfield_nrow: ek.array[ek.int32],
    hfield_ncol: ek.array[ek.int32],
    hfield_adr: ek.array[ek.int32],
    hfield_data: ek.array[ek.float32],
    pos: ek.vec3,
    mat: ek.mat33,
    pnt: ek.vec3,
    vec: ek.vec3,
    id: int,
    worldid: int,
) -> tuple[ek.float32, ek.vec3]:
    """Reference-name wrapper for dense heightfield ray intersection."""

    return ray_hfield_dense(
        geom_type,
        geom_dataid,
        hfield_size,
        hfield_nrow,
        hfield_ncol,
        hfield_adr,
        hfield_data,
        pos,
        mat,
        pnt,
        vec,
        id,
        worldid,
    )


@ek.func
def ray_geom(pos: ek.vec3, mat: ek.mat33, size: ek.vec3, pnt: ek.vec3, vec: ek.vec3, geomtype: int) -> tuple[ek.float32, ek.vec3]:
    dist = ek.float32(-1.0)
    normal = ek.vec3(0.0, 0.0, 0.0)
    if geomtype == GeomType.PLANE:
        dist, normal = ray_plane(pos, mat, size, pnt, vec)
    elif geomtype == GeomType.SPHERE:
        dist, normal = ray_sphere(pos, size[0] * size[0], pnt, vec)
    elif geomtype == GeomType.CAPSULE:
        dist, normal = ray_capsule(pos, mat, size, pnt, vec)
    elif geomtype == GeomType.ELLIPSOID:
        dist, normal = ray_ellipsoid(pos, mat, size, pnt, vec)
    elif geomtype == GeomType.CYLINDER:
        dist, normal = ray_cylinder(pos, mat, size, pnt, vec)
    elif geomtype == GeomType.BOX:
        dist, normal = ray_box(pos, mat, size, pnt, vec)
    return dist, normal


@ek.func
def _ray_flex_edge(
    flex_vertadr: ek.array[ek.int32],
    flex_edge: ek.array[ek.vec2i],
    flex_radius: ek.array[ek.float32],
    flexvert_xpos_in: ek.array2d[ek.vec3],
    flexid: int,
    edgeid: int,
    worldid: int,
    pnt: ek.vec3,
    vec: ek.vec3,
) -> tuple[ek.float32, ek.vec3]:
    edge = flex_edge[edgeid]
    vert_adr = flex_vertadr[flexid]
    v0 = flexvert_xpos_in[worldid, vert_adr + edge[0]]
    v1 = flexvert_xpos_in[worldid, vert_adr + edge[1]]
    edge_vec = v1 - v0
    edge_mat = quat_to_mat(quat_z2vec(edge_vec))
    edge_size = ek.vec3(flex_radius[flexid], 0.5 * ek.math.length(edge_vec), 0.0)
    dist, normal = ray_capsule(0.5 * (v0 + v1), edge_mat, edge_size, pnt, vec)
    return dist, normal


@ek.func
def _ray_flex_face(
    flex_radius: ek.array[ek.float32],
    flexvert_xpos_in: ek.array2d[ek.vec3],
    flexvert_norm_in: ek.array2d[ek.vec3],
    flex_face_flexid: ek.array[ek.int32],
    flex_face_vertex: ek.array[ek.vec3i],
    flex_face_offset: ek.array[ek.vec3],
    faceid: int,
    worldid: int,
    pnt: ek.vec3,
    vec: ek.vec3,
    b0: ek.vec3,
    b1: ek.vec3,
) -> tuple[ek.float32, ek.vec3]:
    flexid = flex_face_flexid[faceid]
    vertex = flex_face_vertex[faceid]
    offset = flex_face_offset[faceid]
    radius = flex_radius[flexid]
    v0 = flexvert_xpos_in[worldid, vertex[0]] + flexvert_norm_in[worldid, vertex[0]] * (radius * offset[0])
    v1 = flexvert_xpos_in[worldid, vertex[1]] + flexvert_norm_in[worldid, vertex[1]] * (radius * offset[1])
    v2 = flexvert_xpos_in[worldid, vertex[2]] + flexvert_norm_in[worldid, vertex[2]] * (radius * offset[2])
    dist, normal = _ray_triangle(v0, v1, v2, pnt, vec, b0, b1)
    return dist, normal


@ek.kernel
def ray_flex_surface_kernel(
    nflexedge_render: int,
    nflexface_render: int,
    cull_backfaces: bool,
    flex_vertadr: ek.array[ek.int32],
    flex_edge: ek.array[ek.vec2i],
    flex_radius: ek.array[ek.float32],
    flexvert_xpos_in: ek.array2d[ek.vec3],
    flexvert_norm_in: ek.array2d[ek.vec3],
    flex_edge_flexid: ek.array[ek.int32],
    flex_edge_edgeid: ek.array[ek.int32],
    flex_face_flexid: ek.array[ek.int32],
    flex_face_vertex: ek.array[ek.vec3i],
    flex_face_offset: ek.array[ek.vec3],
    pnt: ek.array2d[ek.vec3],
    vec: ek.array2d[ek.vec3],
    dist_inout: ek.array2d[ek.float32],
    geomid_inout: ek.array2d[ek.int32],
    flexid_out: ek.array2d[ek.int32],
    normal_inout: ek.array2d[ek.vec3],
):
    worldid, rayid = ek.tid()
    ray_pnt = pnt[worldid, rayid]
    ray_vec = vec[worldid, rayid]
    min_dist = dist_inout[worldid, rayid]
    if min_dist < 0.0:
        min_dist = MJ_MAXVAL

    min_flexid = -1
    min_normal = normal_inout[worldid, rayid]
    edge_render_id = 0
    while edge_render_id < nflexedge_render:
        flexid = flex_edge_flexid[edge_render_id]
        edgeid = flex_edge_edgeid[edge_render_id]
        hit_dist, hit_normal = _ray_flex_edge(
            flex_vertadr,
            flex_edge,
            flex_radius,
            flexvert_xpos_in,
            flexid,
            edgeid,
            worldid,
            ray_pnt,
            ray_vec,
        )
        is_backface = ek.math.dot(ray_vec, hit_normal) > 0.0
        if hit_dist >= 0.0 and (not cull_backfaces or not is_backface) and hit_dist < min_dist:
            min_dist = hit_dist
            min_flexid = flexid
            min_normal = hit_normal
        edge_render_id = edge_render_id + 1

    b0, b1 = _ray_basis_from_dir(ray_vec)
    face_render_id = 0
    while face_render_id < nflexface_render:
        hit_dist, hit_normal = _ray_flex_face(
            flex_radius,
            flexvert_xpos_in,
            flexvert_norm_in,
            flex_face_flexid,
            flex_face_vertex,
            flex_face_offset,
            face_render_id,
            worldid,
            ray_pnt,
            ray_vec,
            b0,
            b1,
        )
        is_backface = ek.math.dot(ray_vec, hit_normal) > 0.0
        if hit_dist >= 0.0 and (not cull_backfaces or not is_backface) and hit_dist < min_dist:
            min_dist = hit_dist
            min_flexid = flex_face_flexid[face_render_id]
            min_normal = hit_normal
        face_render_id = face_render_id + 1

    flexid_out[worldid, rayid] = -1
    if min_flexid >= 0:
        dist_inout[worldid, rayid] = min_dist
        geomid_inout[worldid, rayid] = -2
        flexid_out[worldid, rayid] = min_flexid
        normal_inout[worldid, rayid] = min_normal


@ek.kernel
def ray_flex_surface_bvh_kernel(
    cull_backfaces: bool,
    node_count: int,
    group_roots: ek.array[ek.int32],
    node_lower: ek.array[ek.vec3],
    node_upper: ek.array[ek.vec3],
    node_left: ek.array[ek.int32],
    node_escape: ek.array[ek.int32],
    leaf_adr: ek.array[ek.int32],
    leaf_num: ek.array[ek.int32],
    leaf_ids: ek.array[ek.int32],
    face_point: ek.array[ek.vec3],
    face_index: ek.array[ek.int32],
    face_flexid: ek.array[ek.int32],
    face_stride: int,
    pnt: ek.array2d[ek.vec3],
    vec: ek.array2d[ek.vec3],
    dist_inout: ek.array2d[ek.float32],
    geomid_inout: ek.array2d[ek.int32],
    flexid_out: ek.array2d[ek.int32],
    normal_inout: ek.array2d[ek.vec3],
):
    """Flex surface pass through the materialized flex BVH.

    The staged renderer casts flex surfaces in a pass of their own instead of a
    single Warp megakernel, so this replaces the brush-force face scan with the
    reference BVH query (`ray_flex_with_bvh`) while keeping the same outputs.
    """

    worldid, rayid = ek.tid()
    ray_pnt = pnt[worldid, rayid]
    ray_vec = vec[worldid, rayid]
    min_dist = dist_inout[worldid, rayid]
    if min_dist < 0.0:
        min_dist = MJ_MAXVAL

    hit_dist, hit_normal, hit_face = ray_flex_with_bvh(
        node_count,
        group_roots,
        node_lower,
        node_upper,
        node_left,
        node_escape,
        leaf_adr,
        leaf_num,
        leaf_ids,
        face_point,
        face_index,
        face_stride,
        worldid,
        ray_pnt,
        ray_vec,
        min_dist,
        cull_backfaces,
    )
    flexid_out[worldid, rayid] = -1
    if hit_face < 0:
        return
    dist_inout[worldid, rayid] = hit_dist
    geomid_inout[worldid, rayid] = -2
    flexid_out[worldid, rayid] = face_flexid[hit_face]
    normal_inout[worldid, rayid] = hit_normal


def ray_flex_surface(
    *,
    nworld: int,
    total_rays: int,
    nflexedge_render: int,
    nflexface_render: int,
    cull_backfaces: bool,
    device: str,
    rc,
    pnt,
    vec,
    dist,
    geomid,
    flexid,
    normal,
    m,
    d,
) -> None:
    """Cast flex surfaces, preferring the refittable flex BVH when present."""

    if nflexedge_render <= 0 and nflexface_render <= 0:
        return
    render_flex_bvh = getattr(rc, "render_flex_bvh", None)
    # The BVH covers dimension 2/3 flex surfaces.  Dimension 1 flexes render as
    # swept capsules with no triangle payload, so a scene that has any of them
    # keeps the staged scan (which covers both kinds) instead of losing them.
    if render_flex_bvh is not None and nflexface_render > 0 and nflexedge_render == 0:
        ek.launch(
            ray_flex_surface_bvh_kernel,
            args=[
                int(bool(cull_backfaces)),
                int(render_flex_bvh.bvh.node_left.shape[0]),
                render_flex_bvh.bvh.group_roots,
                render_flex_bvh.bvh.node_lower,
                render_flex_bvh.bvh.node_upper,
                render_flex_bvh.bvh.node_left,
                render_flex_bvh.bvh.node_escape,
                render_flex_bvh.bvh.leaf_adr,
                render_flex_bvh.bvh.leaf_num,
                render_flex_bvh.bvh.leaf_ids,
                render_flex_bvh.face_point,
                render_flex_bvh.face_index,
                render_flex_bvh.face_flexid,
                int(render_flex_bvh.total_faces),
                pnt,
                vec,
                dist,
                geomid,
                flexid,
                normal,
            ],
            device=device,
            dim=(int(nworld), int(total_rays)),
        )
        return
    ek.launch(
        ray_flex_surface_kernel,
        args=[
            int(nflexedge_render),
            int(nflexface_render),
            bool(cull_backfaces),
            m.flex_vertadr,
            m.flex_edge,
            m.flex_radius,
            d.flexvert_xpos,
            rc.flexvert_norm,
            rc.flex_edge_flexid,
            rc.flex_edge_edgeid,
            rc.flex_face_flexid,
            rc.flex_face_vertex,
            rc.flex_face_offset,
            pnt,
            vec,
            dist,
            geomid,
            flexid,
            normal,
        ],
        device=device,
        dim=(int(nworld), int(total_rays)),
    )


@ek.func
def _ray_model_wid(worldid: int, rows: int) -> int:
    """Index a possibly shared model array without a per-use division.

    Ektro stores model rows either per-world or as one shared row, so the
    ``worldid % rows`` broadcast idiom only needs the division for the rare
    intermediate replication factors; the common cases are exact without it.
    """
    if rows == 1:
        return 0
    if worldid < rows:
        return worldid
    return worldid % rows


@ek.func
def _ray_eliminate_source(
    body_weldid: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    geom_matid: ek.array2d[ek.int32],
    geom_group: ek.array[ek.int32],
    geom_rgba: ek.array2d[ek.vec4],
    mat_rgba: ek.array2d[ek.vec4],
    worldid: int,
    geomid: int,
    geomgroup: vec6,
    flg_static: bool,
    bodyexclude: int,
) -> bool:
    bodyid = geom_bodyid[geomid]
    mat_wid = _ray_model_wid(worldid, geom_matid.shape[0])
    rgba_wid = _ray_model_wid(worldid, geom_rgba.shape[0])
    material_wid = _ray_model_wid(worldid, mat_rgba.shape[0])
    matid = geom_matid[mat_wid, geomid]

    if bodyid == bodyexclude:
        return True
    if matid < 0 and geom_rgba[rgba_wid, geomid][3] == 0.0:
        return True
    if matid >= 0 and mat_rgba[material_wid, matid][3] == 0.0:
        return True
    if not flg_static and body_weldid[bodyid] == 0:
        return True

    if (
        geomgroup[0] == -1.0
        and geomgroup[1] == -1.0
        and geomgroup[2] == -1.0
        and geomgroup[3] == -1.0
        and geomgroup[4] == -1.0
        and geomgroup[5] == -1.0
    ):
        return False

    groupid = ek.math.min(5, ek.math.max(0, geom_group[geomid]))
    return geomgroup[groupid] == 0.0


@ek.func
def _ray_geom_mesh(
    nmeshface: int,
    body_weldid: ek.array[ek.int32],
    geom_type: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    geom_dataid: ek.array2d[ek.int32],
    geom_matid: ek.array2d[ek.int32],
    geom_group: ek.array[ek.int32],
    geom_size: ek.array2d[ek.vec3],
    geom_rgba: ek.array2d[ek.vec4],
    mesh_vertadr: ek.array[ek.int32],
    mesh_faceadr: ek.array[ek.int32],
    mesh_vert: ek.array[ek.vec3],
    mesh_face: ek.array[ek.vec3i],
    hfield_size: ek.array[ek.vec4],
    hfield_nrow: ek.array[ek.int32],
    hfield_ncol: ek.array[ek.int32],
    hfield_adr: ek.array[ek.int32],
    hfield_data: ek.array[ek.float32],
    mat_rgba: ek.array2d[ek.vec4],
    geom_xpos_in: ek.array2d[ek.vec3],
    geom_xmat_in: ek.array2d[ek.mat33],
    worldid: int,
    pnt: ek.vec3,
    vec: ek.vec3,
    geomgroup: vec6,
    flg_static: bool,
    bodyexclude: int,
    geomid: int,
) -> tuple[ek.float32, ek.vec3]:
    dist = ek.float32(-1.0)
    normal = ek.vec3(0.0, 0.0, 0.0)
    eliminated = _ray_eliminate_source(
        body_weldid,
        geom_bodyid,
        geom_matid,
        geom_group,
        geom_rgba,
        mat_rgba,
        worldid,
        geomid,
        geomgroup,
        flg_static,
        bodyexclude,
    )
    if eliminated:
        return dist, normal

    model_wid = _ray_model_wid(worldid, geom_size.shape[0])
    data_wid = _ray_model_wid(worldid, geom_dataid.shape[0])
    geomtype = geom_type[geomid]
    pos = geom_xpos_in[worldid, geomid]
    mat = geom_xmat_in[worldid, geomid]
    size = geom_size[model_wid, geomid]

    if geomtype == GeomType.MESH:
        dist, normal = ray_mesh(
            nmeshface,
            mesh_vertadr,
            mesh_faceadr,
            mesh_vert,
            mesh_face,
            geom_dataid[data_wid, geomid],
            pos,
            mat,
            size,
            pnt,
            vec,
        )
    elif geomtype == GeomType.HFIELD:
        dist, normal = ray_hfield_dense(
            geom_type,
            geom_dataid,
            hfield_size,
            hfield_nrow,
            hfield_ncol,
            hfield_adr,
            hfield_data,
            pos,
            mat,
            pnt,
            vec,
            geomid,
            worldid,
        )
    else:
        dist, normal = ray_geom(pos, mat, size, pnt, vec, geomtype)
    return dist, normal


@ek.func
def _ray_mesh_asset_bvh(
    asset_root: ek.array[ek.int32],
    asset_node_adr: ek.array[ek.int32],
    asset_node_num: ek.array[ek.int32],
    node_lower: ek.array[ek.vec3],
    node_upper: ek.array[ek.vec3],
    node_left: ek.array[ek.int32],
    node_right: ek.array[ek.int32],
    node_escape: ek.array[ek.int32],
    leaf_adr: ek.array[ek.int32],
    leaf_num: ek.array[ek.int32],
    primitive_id: ek.array[ek.int32],
    mesh_vertadr: ek.array[ek.int32],
    mesh_vert: ek.array[ek.vec3],
    mesh_face: ek.array[ek.vec3i],
    assetid: int,
    meshid: int,
    pos: ek.vec3,
    mat: ek.mat33,
    size: ek.vec3,
    pnt: ek.vec3,
    vec: ek.vec3,
    max_dist: ek.float32,
) -> tuple[ek.float32, ek.vec3, ek.float32, ek.float32, ek.int32, ek.int32]:
    dist_box, _normal_box = ray_box(pos, mat, size, pnt, vec)
    if dist_box < 0.0:
        return -1.0, ek.vec3(0.0, 0.0, 0.0), 0.0, 0.0, -1, -1

    lpnt, lvec = _ray_map(pos, mat, pnt, vec)
    b0, b1 = _ray_basis_from_dir(lvec)
    best_dist = max_dist
    best_normal = ek.vec3(0.0, 0.0, 0.0)
    best_u = ek.float32(0.0)
    best_v = ek.float32(0.0)
    best_face = ek.int32(-1)
    found = False
    vert_start = mesh_vertadr[meshid]
    node_id = asset_root[assetid]

    for _traversal_step in range(asset_node_num[assetid]):
        if node_id == -1:
            if found:
                return best_dist, mat @ best_normal, best_u, best_v, best_face, meshid
            return -1.0, ek.vec3(0.0, 0.0, 0.0), 0.0, 0.0, -1, -1
        if not _ray_aabb_interval(
            lpnt,
            lvec,
            node_lower[node_id],
            node_upper[node_id],
            best_dist,
        ):
            node_id = node_escape[node_id]
        elif node_left[node_id] >= 0:
            node_id = node_left[node_id]
        else:
            payload_begin = leaf_adr[node_id]
            payload_count = leaf_num[node_id]
            for payload_offset in range(payload_count):
                faceid = primitive_id[payload_begin + payload_offset]
                face = mesh_face[faceid]
                v0 = mesh_vert[vert_start + face[0]]
                v1 = mesh_vert[vert_start + face[1]]
                v2 = mesh_vert[vert_start + face[2]]
                hit_dist, hit_normal, hit_u, hit_v = _ray_triangle_with_bary(v0, v1, v2, lpnt, lvec, b0, b1)
                if hit_dist >= 0.0 and (not found or hit_dist < best_dist):
                    best_dist = hit_dist
                    best_normal = hit_normal
                    best_u = hit_u
                    best_v = hit_v
                    best_face = faceid
                    found = True
            node_id = node_escape[node_id]

    if found:
        return best_dist, mat @ best_normal, best_u, best_v, best_face, meshid
    return -1.0, ek.vec3(0.0, 0.0, 0.0), 0.0, 0.0, -1, -1


@ek.func
def _ray_hfield_asset_bvh(
    asset_root: ek.array[ek.int32],
    asset_node_adr: ek.array[ek.int32],
    asset_node_num: ek.array[ek.int32],
    node_lower: ek.array[ek.vec3],
    node_upper: ek.array[ek.vec3],
    node_left: ek.array[ek.int32],
    node_right: ek.array[ek.int32],
    node_escape: ek.array[ek.int32],
    leaf_adr: ek.array[ek.int32],
    leaf_num: ek.array[ek.int32],
    primitive_id: ek.array[ek.int32],
    hfield_size: ek.array[ek.vec4],
    hfield_nrow: ek.array[ek.int32],
    hfield_ncol: ek.array[ek.int32],
    hfield_adr: ek.array[ek.int32],
    hfield_data: ek.array[ek.float32],
    assetid: int,
    hfieldid: int,
    pos: ek.vec3,
    mat: ek.mat33,
    pnt: ek.vec3,
    vec: ek.vec3,
    max_dist: ek.float32,
) -> tuple[ek.float32, ek.vec3, ek.float32, ek.float32, ek.int32, ek.int32]:
    lpnt, lvec = _ray_map(pos, mat, pnt, vec)
    b0, b1 = _ray_basis_from_dir(lvec)
    best_dist = max_dist
    best_normal = ek.vec3(0.0, 0.0, 0.0)
    best_u = ek.float32(0.0)
    best_v = ek.float32(0.0)
    best_face = ek.int32(-1)
    found = False
    nrow = hfield_nrow[hfieldid]
    ncol = hfield_ncol[hfieldid]
    size = hfield_size[hfieldid]
    address = hfield_adr[hfieldid]
    cell_width = ncol - 1
    dx = _safe_div_ray(2.0 * size[0], float(cell_width))
    dy = _safe_div_ray(2.0 * size[1], float(nrow - 1))
    node_id = asset_root[assetid]

    for _traversal_step in range(asset_node_num[assetid]):
        if node_id == -1:
            if found:
                return best_dist, mat @ best_normal, best_u, best_v, best_face, -1
            return -1.0, ek.vec3(0.0, 0.0, 0.0), 0.0, 0.0, -1, -1
        if not _ray_aabb_interval(
            lpnt,
            lvec,
            node_lower[node_id],
            node_upper[node_id],
            best_dist,
        ):
            node_id = node_escape[node_id]
        elif node_left[node_id] >= 0:
            node_id = node_left[node_id]
        else:
            payload_begin = leaf_adr[node_id]
            payload_count = leaf_num[node_id]
            for payload_offset in range(payload_count):
                encoded = primitive_id[payload_begin + payload_offset]
                cell_id = encoded // 2
                triangle_side = encoded - cell_id * 2
                row = cell_id // cell_width
                column = cell_id - row * cell_width
                row0 = row * ncol
                row1 = (row + 1) * ncol
                v00 = ek.vec3(
                    dx * float(column) - size[0],
                    dy * float(row) - size[1],
                    hfield_data[address + row0 + column] * size[2],
                )
                v10 = ek.vec3(
                    dx * float(column + 1) - size[0],
                    dy * float(row) - size[1],
                    hfield_data[address + row0 + column + 1] * size[2],
                )
                v11 = ek.vec3(
                    dx * float(column + 1) - size[0],
                    dy * float(row + 1) - size[1],
                    hfield_data[address + row1 + column + 1] * size[2],
                )
                v01 = ek.vec3(
                    dx * float(column) - size[0],
                    dy * float(row + 1) - size[1],
                    hfield_data[address + row1 + column] * size[2],
                )
                if triangle_side == 0:
                    hit_dist, hit_normal, hit_u, hit_v = _ray_triangle_with_bary(v00, v10, v11, lpnt, lvec, b0, b1)
                else:
                    hit_dist, hit_normal, hit_u, hit_v = _ray_triangle_with_bary(v00, v11, v01, lpnt, lvec, b0, b1)
                if hit_dist >= 0.0 and (not found or hit_dist < best_dist):
                    best_dist = hit_dist
                    best_normal = hit_normal
                    best_u = hit_u
                    best_v = hit_v
                    best_face = encoded
                    found = True
            node_id = node_escape[node_id]

    if found:
        return best_dist, mat @ best_normal, best_u, best_v, best_face, -1
    return -1.0, ek.vec3(0.0, 0.0, 0.0), 0.0, 0.0, -1, -1


@ek.func
def _ray_geom_mesh_bvh(
    nmeshface: int,
    mesh_asset_id: ek.array[ek.int32],
    hfield_asset_id: ek.array[ek.int32],
    asset_root: ek.array[ek.int32],
    asset_node_adr: ek.array[ek.int32],
    asset_node_num: ek.array[ek.int32],
    node_lower: ek.array[ek.vec3],
    node_upper: ek.array[ek.vec3],
    node_left: ek.array[ek.int32],
    node_right: ek.array[ek.int32],
    node_escape: ek.array[ek.int32],
    leaf_adr: ek.array[ek.int32],
    leaf_num: ek.array[ek.int32],
    primitive_id: ek.array[ek.int32],
    body_weldid: ek.array[ek.int32],
    geom_type: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    geom_dataid: ek.array2d[ek.int32],
    geom_matid: ek.array2d[ek.int32],
    geom_group: ek.array[ek.int32],
    geom_size: ek.array2d[ek.vec3],
    geom_rgba: ek.array2d[ek.vec4],
    mesh_vertadr: ek.array[ek.int32],
    mesh_faceadr: ek.array[ek.int32],
    mesh_vert: ek.array[ek.vec3],
    mesh_face: ek.array[ek.vec3i],
    hfield_size: ek.array[ek.vec4],
    hfield_nrow: ek.array[ek.int32],
    hfield_ncol: ek.array[ek.int32],
    hfield_adr: ek.array[ek.int32],
    hfield_data: ek.array[ek.float32],
    mat_rgba: ek.array2d[ek.vec4],
    geom_xpos_in: ek.array2d[ek.vec3],
    geom_xmat_in: ek.array2d[ek.mat33],
    worldid: int,
    pnt: ek.vec3,
    vec: ek.vec3,
    geomgroup: vec6,
    flg_static: bool,
    bodyexclude: int,
    geomid: int,
    current_min_dist: ek.float32,
) -> tuple[ek.float32, ek.vec3, ek.float32, ek.float32, ek.int32, ek.int32]:
    zero_normal = ek.vec3(0.0, 0.0, 0.0)
    if _ray_eliminate_source(
        body_weldid,
        geom_bodyid,
        geom_matid,
        geom_group,
        geom_rgba,
        mat_rgba,
        worldid,
        geomid,
        geomgroup,
        flg_static,
        bodyexclude,
    ):
        return -1.0, zero_normal, 0.0, 0.0, -1, -1

    model_wid = _ray_model_wid(worldid, geom_size.shape[0])
    data_wid = _ray_model_wid(worldid, geom_dataid.shape[0])
    geomtype = geom_type[geomid]
    pos = geom_xpos_in[worldid, geomid]
    mat = geom_xmat_in[worldid, geomid]
    size = geom_size[model_wid, geomid]
    dataid = geom_dataid[data_wid, geomid]

    if geomtype == GeomType.MESH:
        assetid = mesh_asset_id[dataid]
        dist, normal, bary_u, bary_v, face_idx, mesh_idx = _ray_mesh_asset_bvh(
            asset_root,
            asset_node_adr,
            asset_node_num,
            node_lower,
            node_upper,
            node_left,
            node_right,
            node_escape,
            leaf_adr,
            leaf_num,
            primitive_id,
            mesh_vertadr,
            mesh_vert,
            mesh_face,
            assetid,
            dataid,
            pos,
            mat,
            size,
            pnt,
            vec,
            current_min_dist,
        )
        return dist, normal, bary_u, bary_v, face_idx, mesh_idx
    if geomtype == GeomType.HFIELD:
        assetid = hfield_asset_id[dataid]
        dist, normal, bary_u, bary_v, face_idx, mesh_idx = _ray_hfield_asset_bvh(
            asset_root,
            asset_node_adr,
            asset_node_num,
            node_lower,
            node_upper,
            node_left,
            node_right,
            node_escape,
            leaf_adr,
            leaf_num,
            primitive_id,
            hfield_size,
            hfield_nrow,
            hfield_ncol,
            hfield_adr,
            hfield_data,
            assetid,
            dataid,
            pos,
            mat,
            pnt,
            vec,
            current_min_dist,
        )
        return dist, normal, bary_u, bary_v, face_idx, mesh_idx
    dist, normal = ray_geom(pos, mat, size, pnt, vec, geomtype)
    return dist, normal, 0.0, 0.0, -1, -1


@ek.kernel
def _ray(
    ngeom: int,
    nmeshface: int,
    body_weldid: ek.array[ek.int32],
    geom_type: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    geom_dataid: ek.array2d[ek.int32],
    geom_matid: ek.array2d[ek.int32],
    geom_group: ek.array[ek.int32],
    geom_size: ek.array2d[ek.vec3],
    geom_rgba: ek.array2d[ek.vec4],
    mesh_vertadr: ek.array[ek.int32],
    mesh_faceadr: ek.array[ek.int32],
    mesh_vert: ek.array[ek.vec3],
    mesh_face: ek.array[ek.vec3i],
    hfield_size: ek.array[ek.vec4],
    hfield_nrow: ek.array[ek.int32],
    hfield_ncol: ek.array[ek.int32],
    hfield_adr: ek.array[ek.int32],
    hfield_data: ek.array[ek.float32],
    mat_rgba: ek.array2d[ek.vec4],
    geom_xpos_in: ek.array2d[ek.vec3],
    geom_xmat_in: ek.array2d[ek.mat33],
    pnt: ek.array2d[ek.vec3],
    vec: ek.array2d[ek.vec3],
    geomgroup: vec6,
    flg_static_in: int,
    cull_backfaces_in: int,
    bodyexclude: ek.array[ek.int32],
    dist_out: ek.array2d[ek.float32],
    geomid_out: ek.array2d[ek.int32],
    normal_out: ek.array2d[ek.vec3],
):
    worldid, rayid = ek.tid()
    ray_pnt = pnt[worldid, rayid]
    ray_vec = vec[worldid, rayid]
    flg_static = flg_static_in != 0
    cull_backfaces = cull_backfaces_in != 0

    min_dist = ek.float32(MJ_MAXVAL)
    min_geomid = -1
    min_normal = ek.vec3(0.0, 0.0, 0.0)

    geomid = 0
    while geomid < ngeom:
        dist, normal = _ray_geom_mesh(
            nmeshface,
            body_weldid,
            geom_type,
            geom_bodyid,
            geom_dataid,
            geom_matid,
            geom_group,
            geom_size,
            geom_rgba,
            mesh_vertadr,
            mesh_faceadr,
            mesh_vert,
            mesh_face,
            hfield_size,
            hfield_nrow,
            hfield_ncol,
            hfield_adr,
            hfield_data,
            mat_rgba,
            geom_xpos_in,
            geom_xmat_in,
            worldid,
            ray_pnt,
            ray_vec,
            geomgroup,
            flg_static,
            bodyexclude[rayid],
            geomid,
        )
        is_backface = ek.math.dot(ray_vec, normal) > 0.0
        if dist >= 0.0 and (not cull_backfaces or not is_backface) and dist < min_dist:
            min_dist = dist
            min_geomid = geomid
            min_normal = normal
        geomid = geomid + 1

    if min_dist >= MJ_MAXVAL:
        dist_out[worldid, rayid] = -1.0
    else:
        dist_out[worldid, rayid] = min_dist
    geomid_out[worldid, rayid] = min_geomid
    normal_out[worldid, rayid] = min_normal


@ek.kernel
def _ray_bvh(
    node_count: int,
    nmeshface: int,
    body_weldid: ek.array[ek.int32],
    geom_type: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    geom_dataid: ek.array2d[ek.int32],
    geom_matid: ek.array2d[ek.int32],
    geom_group: ek.array[ek.int32],
    geom_size: ek.array2d[ek.vec3],
    geom_rgba: ek.array2d[ek.vec4],
    mesh_vertadr: ek.array[ek.int32],
    mesh_faceadr: ek.array[ek.int32],
    mesh_vert: ek.array[ek.vec3],
    mesh_face: ek.array[ek.vec3i],
    hfield_size: ek.array[ek.vec4],
    hfield_nrow: ek.array[ek.int32],
    hfield_ncol: ek.array[ek.int32],
    hfield_adr: ek.array[ek.int32],
    hfield_data: ek.array[ek.float32],
    mat_rgba: ek.array2d[ek.vec4],
    geom_xpos_in: ek.array2d[ek.vec3],
    geom_xmat_in: ek.array2d[ek.mat33],
    enabled_geom_ids: ek.array[ek.int32],
    mesh_asset_id: ek.array[ek.int32],
    hfield_asset_id: ek.array[ek.int32],
    asset_root: ek.array[ek.int32],
    asset_node_adr: ek.array[ek.int32],
    asset_node_num: ek.array[ek.int32],
    asset_node_lower: ek.array[ek.vec3],
    asset_node_upper: ek.array[ek.vec3],
    asset_node_left: ek.array[ek.int32],
    asset_node_right: ek.array[ek.int32],
    asset_node_escape: ek.array[ek.int32],
    asset_leaf_adr: ek.array[ek.int32],
    asset_leaf_num: ek.array[ek.int32],
    asset_primitive_id: ek.array[ek.int32],
    node_lower: ek.array[ek.vec3],
    node_upper: ek.array[ek.vec3],
    node_left: ek.array[ek.int32],
    node_escape: ek.array[ek.int32],
    leaf_adr: ek.array[ek.int32],
    leaf_num: ek.array[ek.int32],
    leaf_ids: ek.array[ek.int32],
    group_roots: ek.array[ek.int32],
    pnt: ek.array2d[ek.vec3],
    vec: ek.array2d[ek.vec3],
    geomgroup: vec6,
    flg_static_in: int,
    cull_backfaces_in: int,
    bodyexclude: ek.array[ek.int32],
    dist_out: ek.array2d[ek.float32],
    geomid_out: ek.array2d[ek.int32],
    normal_out: ek.array2d[ek.vec3],
):
    worldid, rayid = ek.tid()
    ray_pnt = pnt[worldid, rayid]
    ray_vec = vec[worldid, rayid]
    flg_static = flg_static_in != 0
    cull_backfaces = cull_backfaces_in != 0

    min_dist = ek.float32(MJ_MAXVAL)
    min_geomid = -1
    min_normal = ek.vec3(0.0, 0.0, 0.0)
    group_base = worldid * node_count
    node_id = group_roots[worldid] - group_base

    for _traversal_step in range(node_count):
        if node_id == -1:
            if min_dist >= MJ_MAXVAL:
                dist_out[worldid, rayid] = -1.0
            else:
                dist_out[worldid, rayid] = min_dist
            geomid_out[worldid, rayid] = min_geomid
            normal_out[worldid, rayid] = min_normal
            return
        bounds_id = group_base + node_id
        node_hit = _ray_aabb_interval(
            ray_pnt,
            ray_vec,
            node_lower[bounds_id],
            node_upper[bounds_id],
            min_dist,
        )
        if not node_hit:
            node_id = node_escape[node_id]
        elif node_left[node_id] >= 0:
            node_id = node_left[node_id]
        else:
            payload_begin = leaf_adr[node_id]
            payload_count = leaf_num[node_id]
            for payload_offset in range(payload_count):
                local_geomid = leaf_ids[payload_begin + payload_offset]
                geomid = enabled_geom_ids[local_geomid]
                dist, normal, _bary_u, _bary_v, _face_idx, _mesh_idx = _ray_geom_mesh_bvh(
                    nmeshface,
                    mesh_asset_id,
                    hfield_asset_id,
                    asset_root,
                    asset_node_adr,
                    asset_node_num,
                    asset_node_lower,
                    asset_node_upper,
                    asset_node_left,
                    asset_node_right,
                    asset_node_escape,
                    asset_leaf_adr,
                    asset_leaf_num,
                    asset_primitive_id,
                    body_weldid,
                    geom_type,
                    geom_bodyid,
                    geom_dataid,
                    geom_matid,
                    geom_group,
                    geom_size,
                    geom_rgba,
                    mesh_vertadr,
                    mesh_faceadr,
                    mesh_vert,
                    mesh_face,
                    hfield_size,
                    hfield_nrow,
                    hfield_ncol,
                    hfield_adr,
                    hfield_data,
                    mat_rgba,
                    geom_xpos_in,
                    geom_xmat_in,
                    worldid,
                    ray_pnt,
                    ray_vec,
                    geomgroup,
                    flg_static,
                    bodyexclude[rayid],
                    geomid,
                    min_dist,
                )
                is_backface = ek.math.dot(ray_vec, normal) > 0.0
                if dist >= 0.0 and (not cull_backfaces or not is_backface) and dist < min_dist:
                    min_dist = dist
                    min_geomid = geomid
                    min_normal = normal
            node_id = node_escape[node_id]

    if min_dist >= MJ_MAXVAL:
        dist_out[worldid, rayid] = -1.0
    else:
        dist_out[worldid, rayid] = min_dist
    geomid_out[worldid, rayid] = min_geomid
    normal_out[worldid, rayid] = min_normal


@ek.func
def _ray_camera_ray(
    worldid: int,
    rayid: int,
    cam_id_map: ek.array[ek.int32],
    ray_camera: ek.array[ek.int32],
    ray_adr: ek.array[ek.int32],
    local_ray: ek.array[ek.vec3],
    cam_xpos: ek.array2d[ek.vec3],
    cam_xmat: ek.array2d[ek.mat33],
) -> tuple[ek.vec3, ek.vec3]:
    """Camera ray for one packed ray, matching `_materialize_camera_rays`.

    Warp computes ``compute_ray`` inside its render megakernel; the staged
    renderer can do the same once ``use_precomputed_rays`` holds, which drops
    the per-frame materialized ray arrays and their traffic.  ``ray_camera``
    holds the active camera index, so it goes through ``cam_id_map`` exactly
    like the materialize and shade stages do.
    """
    camera_id = cam_id_map[ray_camera[rayid]]
    ray_pnt = cam_xpos[worldid, camera_id]
    ray_vec = ek.math.normalize(cam_xmat[worldid, camera_id] @ local_ray[rayid])
    return ray_pnt, ray_vec


@ek.kernel(launch_bounds=(256, 3))
def _ray_bvh_surface(
    node_count: int,
    nmeshface: int,
    body_weldid: ek.array[ek.int32],
    geom_type: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    geom_dataid: ek.array2d[ek.int32],
    geom_matid: ek.array2d[ek.int32],
    geom_group: ek.array[ek.int32],
    geom_size: ek.array2d[ek.vec3],
    geom_rgba: ek.array2d[ek.vec4],
    mesh_vertadr: ek.array[ek.int32],
    mesh_faceadr: ek.array[ek.int32],
    mesh_vert: ek.array[ek.vec3],
    mesh_face: ek.array[ek.vec3i],
    hfield_size: ek.array[ek.vec4],
    hfield_nrow: ek.array[ek.int32],
    hfield_ncol: ek.array[ek.int32],
    hfield_adr: ek.array[ek.int32],
    hfield_data: ek.array[ek.float32],
    mat_rgba: ek.array2d[ek.vec4],
    geom_xpos_in: ek.array2d[ek.vec3],
    geom_xmat_in: ek.array2d[ek.mat33],
    enabled_geom_ids: ek.array[ek.int32],
    mesh_asset_id: ek.array[ek.int32],
    hfield_asset_id: ek.array[ek.int32],
    asset_root: ek.array[ek.int32],
    asset_node_adr: ek.array[ek.int32],
    asset_node_num: ek.array[ek.int32],
    asset_node_lower: ek.array[ek.vec3],
    asset_node_upper: ek.array[ek.vec3],
    asset_node_left: ek.array[ek.int32],
    asset_node_right: ek.array[ek.int32],
    asset_node_escape: ek.array[ek.int32],
    asset_leaf_adr: ek.array[ek.int32],
    asset_leaf_num: ek.array[ek.int32],
    asset_primitive_id: ek.array[ek.int32],
    node_lower: ek.array[ek.vec3],
    node_upper: ek.array[ek.vec3],
    node_left: ek.array[ek.int32],
    node_escape: ek.array[ek.int32],
    leaf_adr: ek.array[ek.int32],
    leaf_num: ek.array[ek.int32],
    leaf_ids: ek.array[ek.int32],
    group_roots: ek.array[ek.int32],
    pnt: ek.array2d[ek.vec3],
    vec: ek.array2d[ek.vec3],
    geomgroup: vec6,
    flg_static_in: int,
    cull_backfaces_in: int,
    bodyexclude: ek.array[ek.int32],
    dist_out: ek.array2d[ek.float32],
    geomid_out: ek.array2d[ek.int32],
    normal_out: ek.array2d[ek.vec3],
    bary_u_out: ek.array2d[ek.float32],
    bary_v_out: ek.array2d[ek.float32],
    face_out: ek.array2d[ek.int32],
    mesh_id_out: ek.array2d[ek.int32],
    inline_rays: int,
    cam_id_map: ek.array[ek.int32],
    ray_camera: ek.array[ek.int32],
    ray_adr: ek.array[ek.int32],
    local_ray: ek.array[ek.vec3],
    cam_xpos: ek.array2d[ek.vec3],
    cam_xmat: ek.array2d[ek.mat33],
):
    worldid, rayid = ek.tid()
    if inline_rays != 0:
        ray_pnt, ray_vec = _ray_camera_ray(
            worldid, rayid, cam_id_map, ray_camera, ray_adr, local_ray, cam_xpos, cam_xmat
        )
    else:
        ray_pnt = pnt[worldid, rayid]
        ray_vec = vec[worldid, rayid]
    flg_static = flg_static_in != 0
    cull_backfaces = cull_backfaces_in != 0
    min_dist = ek.float32(MJ_MAXVAL)
    min_geomid = -1
    min_normal = ek.vec3(0.0, 0.0, 0.0)
    min_u = ek.float32(0.0)
    min_v = ek.float32(0.0)
    min_face = ek.int32(-1)
    min_mesh = ek.int32(-1)
    group_base = worldid * node_count
    node_id = group_roots[worldid] - group_base

    for _traversal_step in range(node_count):
        if node_id == -1:
            break
        bounds_id = group_base + node_id
        if not _ray_aabb_interval(ray_pnt, ray_vec, node_lower[bounds_id], node_upper[bounds_id], min_dist):
            node_id = node_escape[node_id]
            continue
        if node_left[node_id] >= 0:
            node_id = node_left[node_id]
            continue
        payload_begin = leaf_adr[node_id]
        payload_count = leaf_num[node_id]
        for payload_offset in range(payload_count):
            local_geomid = leaf_ids[payload_begin + payload_offset]
            geomid = enabled_geom_ids[local_geomid]
            hit_dist, hit_normal, hit_u, hit_v, hit_face, hit_mesh = _ray_geom_mesh_bvh(
                nmeshface,
                mesh_asset_id,
                hfield_asset_id,
                asset_root,
                asset_node_adr,
                asset_node_num,
                asset_node_lower,
                asset_node_upper,
                asset_node_left,
                asset_node_right,
                asset_node_escape,
                asset_leaf_adr,
                asset_leaf_num,
                asset_primitive_id,
                body_weldid,
                geom_type,
                geom_bodyid,
                geom_dataid,
                geom_matid,
                geom_group,
                geom_size,
                geom_rgba,
                mesh_vertadr,
                mesh_faceadr,
                mesh_vert,
                mesh_face,
                hfield_size,
                hfield_nrow,
                hfield_ncol,
                hfield_adr,
                hfield_data,
                mat_rgba,
                geom_xpos_in,
                geom_xmat_in,
                worldid,
                ray_pnt,
                ray_vec,
                geomgroup,
                flg_static,
                bodyexclude[rayid],
                geomid,
                min_dist,
            )
            is_backface = ek.math.dot(ray_vec, hit_normal) > 0.0
            if hit_dist >= 0.0 and (not cull_backfaces or not is_backface) and hit_dist < min_dist:
                min_dist = hit_dist
                min_geomid = geomid
                min_normal = hit_normal
                min_u = hit_u
                min_v = hit_v
                min_face = hit_face
                min_mesh = hit_mesh
        node_id = node_escape[node_id]

    if min_dist >= MJ_MAXVAL:
        dist_out[worldid, rayid] = -1.0
    else:
        dist_out[worldid, rayid] = min_dist
    geomid_out[worldid, rayid] = min_geomid
    normal_out[worldid, rayid] = min_normal
    bary_u_out[worldid, rayid] = min_u
    bary_v_out[worldid, rayid] = min_v
    face_out[worldid, rayid] = min_face
    mesh_id_out[worldid, rayid] = min_mesh


def rays(
    m: Model,
    d: Data,
    pnt: ek.array2d[ek.vec3],
    vec: ek.array2d[ek.vec3],
    geomgroup: vec6,
    flg_static: bool,
    bodyexclude: ek.array[ek.int32],
    dist: ek.array2d[ek.float32],
    geomid: ek.array2d[ek.int32],
    normal: ek.array2d[ek.vec3],
    rc: RenderContext | None = None,
    *,
    cull_backfaces: bool = False,
) -> None:
    """Ray intersection for multiple worlds and multiple rays."""

    _require_fields(
        m,
        "m",
        (
            "body_weldid",
            "geom_type",
            "geom_bodyid",
            "geom_dataid",
            "geom_matid",
            "geom_group",
            "geom_size",
            "geom_rgba",
            "mesh_vertadr",
            "mesh_faceadr",
            "mesh_vert",
            "mesh_face",
            "hfield_size",
            "hfield_nrow",
            "hfield_ncol",
            "hfield_adr",
            "hfield_data",
            "mat_rgba",
        ),
    )
    _require_fields(d, "d", ("geom_xpos", "geom_xmat"))

    nworld = int(getattr(d, "nworld", 0))
    ray_count = int(getattr(pnt, "shape")[1])
    if nworld <= 0 or ray_count <= 0:
        return

    device = str(getattr(pnt, "device", "cpu"))
    scene_args = [
        int(getattr(m, "nmeshface")),
        m.body_weldid,
        m.geom_type,
        m.geom_bodyid,
        m.geom_dataid,
        m.geom_matid,
        m.geom_group,
        m.geom_size,
        m.geom_rgba,
        m.mesh_vertadr,
        m.mesh_faceadr,
        m.mesh_vert,
        m.mesh_face,
        m.hfield_size,
        m.hfield_nrow,
        m.hfield_ncol,
        m.hfield_adr,
        m.hfield_data,
        m.mat_rgba,
        d.geom_xpos,
        d.geom_xmat,
    ]
    full_scan_ray_args = [
        pnt,
        vec,
        geomgroup,
        int(bool(flg_static)),
        int(bool(cull_backfaces)),
        bodyexclude,
        dist,
        geomid,
        normal,
    ]
    if rc is None:
        kernel = _ray
        args = [int(getattr(m, "ngeom")), *scene_args, *full_scan_ray_args]
    else:
        if int(getattr(rc, "bvh_ngeom", 0)) == 0:
            ek.fill(dist, -1.0)
            ek.fill(geomid, -1)
            ek.memset_zero(normal)
            return
        from mujoco_ektro._src.bvh import _FormalBvh
        from mujoco_ektro._src.bvh import _PackedRayAssetBvh

        formal_bvh = getattr(rc, "bvh", None)
        if not isinstance(formal_bvh, _FormalBvh):
            raise TypeError(
                "formal ray rc must be a RayContext or a RenderContext with a materialized scene BVH"
            )
        if getattr(rc, "device", None) != device:
            raise ValueError(f"formal ray context is on {getattr(rc, 'device', None)}, ray input is on {device}")
        if formal_bvh.lower.device != device:
            raise ValueError(f"formal scene BVH is on {formal_bvh.lower.device}, ray input is on {device}")
        if formal_bvh.group_count != nworld:
            raise ValueError(
                f"formal scene BVH has {formal_bvh.group_count} worlds, ray input has {nworld}"
            )
        node_count = int(formal_bvh.node_left.shape[0])
        if node_count <= 0:
            raise ValueError("formal scene BVH must contain at least one node")
        asset_bvh = getattr(rc, "ray_asset_bvh", None)
        if not isinstance(asset_bvh, _PackedRayAssetBvh):
            raise TypeError("formal RenderContext must own a packed ray asset BVH")
        if asset_bvh.node_lower.device != device:
            raise ValueError(
                f"formal asset BVH is on {asset_bvh.node_lower.device}, ray input is on {device}"
            )
        kernel = _ray_bvh
        args = [
            node_count,
            *scene_args,
            rc.enabled_geom_ids,
            asset_bvh.mesh_asset_id,
            asset_bvh.hfield_asset_id,
            asset_bvh.asset_root,
            asset_bvh.asset_node_adr,
            asset_bvh.asset_node_num,
            asset_bvh.node_lower,
            asset_bvh.node_upper,
            asset_bvh.node_left,
            asset_bvh.node_right,
            asset_bvh.node_escape,
            asset_bvh.leaf_adr,
            asset_bvh.leaf_num,
            asset_bvh.primitive_id,
            formal_bvh.node_lower,
            formal_bvh.node_upper,
            formal_bvh.node_left,
            formal_bvh.node_escape,
            formal_bvh.leaf_adr,
            formal_bvh.leaf_num,
            formal_bvh.leaf_ids,
            formal_bvh.group_roots,
            *full_scan_ray_args,
        ]

    ek.launch(kernel, args=args, device=device, dim=(nworld, ray_count))


def _rays_surface(
    m: object,
    d: object,
    pnt: object,
    vec: object,
    geomgroup: vec6,
    flg_static: bool,
    bodyexclude: object,
    dist: object,
    geomid: object,
    normal: object,
    bary_u: object,
    bary_v: object,
    face: object,
    mesh_id: object,
    rc: object,
    *,
    cull_backfaces: bool = False,
    inline_rays: bool = False,
) -> None:
    """Ray cast retaining mesh surface coordinates for the camera renderer."""
    from mujoco_ektro._src.bvh import _FormalBvh
    from mujoco_ektro._src.bvh import _PackedRayAssetBvh

    formal_bvh = getattr(rc, "bvh", None)
    asset_bvh = getattr(rc, "ray_asset_bvh", None)
    if not isinstance(formal_bvh, _FormalBvh) or not isinstance(asset_bvh, _PackedRayAssetBvh):
        raise TypeError("surface ray cast requires a materialized RenderContext BVH")
    nworld = int(getattr(d, "nworld", 0))
    ray_count = int(pnt.shape[1])
    device = str(pnt.device)
    if str(getattr(rc, "device", device)) != device:
        raise ValueError(f"formal ray context is on {getattr(rc, 'device', None)}, ray input is on {device}")
    node_count = int(formal_bvh.node_left.shape[0])
    scene_args = [
        int(getattr(m, "nmeshface")), m.body_weldid, m.geom_type, m.geom_bodyid,
        m.geom_dataid, m.geom_matid, m.geom_group, m.geom_size, m.geom_rgba,
        m.mesh_vertadr, m.mesh_faceadr, m.mesh_vert, m.mesh_face, m.hfield_size,
        m.hfield_nrow, m.hfield_ncol, m.hfield_adr, m.hfield_data, m.mat_rgba,
        d.geom_xpos, d.geom_xmat,
    ]
    args = [
        node_count, *scene_args, rc.enabled_geom_ids,
        asset_bvh.mesh_asset_id, asset_bvh.hfield_asset_id, asset_bvh.asset_root,
        asset_bvh.asset_node_adr, asset_bvh.asset_node_num, asset_bvh.node_lower,
        asset_bvh.node_upper, asset_bvh.node_left, asset_bvh.node_right,
        asset_bvh.node_escape, asset_bvh.leaf_adr, asset_bvh.leaf_num,
        asset_bvh.primitive_id, formal_bvh.node_lower, formal_bvh.node_upper,
        formal_bvh.node_left, formal_bvh.node_escape, formal_bvh.leaf_adr,
        formal_bvh.leaf_num, formal_bvh.leaf_ids, formal_bvh.group_roots,
        pnt, vec, geomgroup, int(bool(flg_static)), int(bool(cull_backfaces)),
        bodyexclude, dist, geomid, normal, bary_u, bary_v, face, mesh_id,
        int(bool(inline_rays)), rc.cam_id_map, rc.ray_camera, rc.ray_adr, rc.local_ray,
        d.cam_xpos, d.cam_xmat,
    ]
    ek.launch(_ray_bvh_surface, args=args, device=device, dim=(nworld, ray_count))


def ray(
    m: Model,
    d: Data,
    pnt: ek.array2d[ek.vec3],
    vec: ek.array2d[ek.vec3],
    geomgroup: vec6 | None = None,
    flg_static: bool = True,
    bodyexclude: int = -1,
    rc: RenderContext | None = None,
) -> tuple[ek.EkArray, ek.EkArray, ek.EkArray]:
    """Return the distance, geom id, and normal where rays intersect geoms."""

    if not isinstance(pnt, ek.EkArray) or not isinstance(vec, ek.EkArray):
        raise TypeError("formal ray pnt and vec must be Ektro arrays")
    vec3_dtype = ek.normalize_dtype(ek.vec3)
    if pnt.dtype is not vec3_dtype or vec.dtype is not vec3_dtype:
        raise TypeError("formal ray pnt and vec must have vec3 dtype")
    if len(pnt.shape) != 2 or tuple(pnt.shape) != tuple(vec.shape):
        raise ValueError(
            f"formal ray pnt and vec must have the same 2D shape, got {pnt.shape} and {vec.shape}"
        )
    if int(pnt.shape[1]) != 1:
        raise ValueError(f"ray() expects exactly one ray per world, got {pnt.shape[1]}")
    if str(pnt.device) != str(vec.device):
        raise ValueError(f"formal ray pnt is on {pnt.device}, vec is on {vec.device}")
    nworld = int(getattr(d, "nworld", 0))
    if int(pnt.shape[0]) != nworld:
        raise ValueError(f"formal ray input has {pnt.shape[0]} worlds, data has {nworld}")

    mask = geomgroup
    if mask is None:
        mask = vec6(-1.0, -1.0, -1.0, -1.0, -1.0, -1.0)
    bodyexclude_array = ek.full(
        (1,),
        int(bodyexclude),
        dtype=ek.int32,
        device=pnt.device,
    )
    dist = ek.empty((nworld, 1), dtype=ek.float32, device=pnt.device)
    geomid = ek.empty((nworld, 1), dtype=ek.int32, device=pnt.device)
    normal = ek.empty((nworld, 1), dtype=ek.vec3, device=pnt.device)
    rays(
        m,
        d,
        pnt,
        vec,
        mask,
        bool(flg_static),
        bodyexclude_array,
        dist,
        geomid,
        normal,
        rc,
    )
    return dist, geomid, normal
