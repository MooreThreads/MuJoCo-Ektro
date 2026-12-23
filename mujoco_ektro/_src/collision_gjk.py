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
from mujoco_ektro._src.collision_core import Geom
from mujoco_ektro._src.types import GeomType
from mujoco_ektro._src.types import MJ_MINVAL
from mujoco_ektro._src.types import mat43



SUPPORT_UNSUPPORTED_GRAPH = -2000000001
SUPPORT_UNSUPPORTED_GEOM = -2000000002
GJK_UNSUPPORTED_SUPPORT = -2000000101
GJK_UNSUPPORTED_HFIELD_INFLATE = -2000000102
FLOAT_MIN = -1.0e30
FLOAT_MAX = 1.0e30
MIN_DIST = 1.0e-10
MIN_DIST2 = 1.0e-10
MIN_DIST3 = 1.0e-10
MIN_DIST4 = 1.0e-17
FACE_TOL = 0.999998720000273
EDGE_TOL = 0.0015999993173334208
INTERSECT_TOL = 3.0e-7
FACE_DELETED_BIT_I32 = -2147483648
FACE_INVALID_BIT_I32 = 1073741824
FACE_INVALID_OR_DELETED_MASK_I32 = -1073741824
EPA_STATUS_OK = 0
EPA_STATUS_BOUNDARY = 1
EPA_STATUS_SCRATCH_OVERFLOW = -2000000201
EPA_STATUS_UNSUPPORTED_SUPPORT = -2000000202
EPA_STATUS_UNSUPPORTED_DIM = -2000000203
EPA_STATUS_DEGENERATE = -2000000204
EPA_STATUS_HORIZON_OVERFLOW = -2000000205
EPA_STATUS_NO_VALID_FACE = -2000000206
EPA_STATUS_REPEATED_SUPPORT = -2000000207
EPA_STATUS_EXPANSION_FAILED = -2000000208
EPA_STATUS_FALLBACK_TO_DIM3 = 1001
@ek.cls(native=True)
class SupportPoint:
    point: ek.vec3
    cached_index: ek.int32
    vertex_index: ek.int32

    def __init__(self):
        self.point = ek.vec3()
        self.cached_index = -1
        self.vertex_index = -1


@ek.cls(native=True)
class GJKResult:
    dist: ek.float32
    x1: ek.vec3
    x2: ek.vec3
    dim: ek.int32
    simplex: mat43
    simplex1: mat43
    simplex2: mat43
    simplex_index1: ek.vec4i
    simplex_index2: ek.vec4i
    separated: ek.int32
    index1: ek.int32
    index2: ek.int32

    def __init__(self):
        self.dist = FLOAT_MAX
        self.x1 = ek.vec3()
        self.x2 = ek.vec3()
        self.dim = 0
        self.simplex = mat43()
        self.simplex1 = mat43()
        self.simplex2 = mat43()
        self.simplex_index1 = ek.vec4i(-1, -1, -1, -1)
        self.simplex_index2 = ek.vec4i(-1, -1, -1, -1)
        self.separated = 0
        self.index1 = -1
        self.index2 = -1


@ek.cls(native=True)
class Polytope:
    status: ek.int32
    vert: ek.array[ek.vec3]
    vert_index: ek.array[ek.int32]
    nvert: ek.int32
    center: ek.vec3
    face: ek.array[ek.int32]
    face_pr: ek.array[ek.vec3]
    face_norm2: ek.array[ek.float32]
    nface: ek.int32
    horizon: ek.array[ek.int32]
    nhorizon: ek.int32

    def __init__(self):
        self.status = EPA_STATUS_OK
        self.vert = None
        self.vert_index = None
        self.nvert = 0
        self.center = ek.vec3()
        self.face = None
        self.face_pr = None
        self.face_norm2 = None
        self.nface = 0
        self.horizon = None
        self.nhorizon = 0


@ek.func
def _support_rotate(rot: ek.mat33, value: ek.vec3) -> ek.vec3:
    return ek.vec3(
        rot[0, 0] * value[0] + rot[0, 1] * value[1] + rot[0, 2] * value[2],
        rot[1, 0] * value[0] + rot[1, 1] * value[1] + rot[1, 2] * value[2],
        rot[2, 0] * value[0] + rot[2, 1] * value[1] + rot[2, 2] * value[2],
    )


@ek.func
def _support_rotate_inv(rot: ek.mat33, value: ek.vec3) -> ek.vec3:
    return ek.vec3(
        rot[0, 0] * value[0] + rot[1, 0] * value[1] + rot[2, 0] * value[2],
        rot[0, 1] * value[0] + rot[1, 1] * value[1] + rot[2, 1] * value[2],
        rot[0, 2] * value[0] + rot[1, 2] * value[1] + rot[2, 2] * value[2],
    )


@ek.func
def _support_sign(value: float) -> float:
    if value < 0.0:
        return -1.0
    return 1.0


@ek.func
def _support_unsupported(status: int) -> SupportPoint:
    sp = SupportPoint()
    sp.cached_index = status
    sp.vertex_index = status
    sp.point = ek.vec3()
    return sp


@ek.func
def _mesh_support_graph(geom: Geom, local_dir: ek.vec3) -> SupportPoint:
    sp = SupportPoint()
    sp.cached_index = -1
    sp.vertex_index = -1

    numvert = geom.graph[geom.graphadr]
    vert_edgeadr = geom.graphadr + 2
    vert_globalid = geom.graphadr + 2 + numvert
    edge_localid = geom.graphadr + 2 + 2 * numvert

    # The graph path caches a graph-local vertex index, matching Warp.
    imax = ek.where(geom.index > -1, geom.index, 0)
    max_dist = ek.math.dot(local_dir, geom.vert[geom.vertadr + geom.graph[vert_globalid + imax]])

    prev = -1
    while imax != prev:
        prev = imax
        edge = geom.graph[vert_edgeadr + imax]
        neighbor = geom.graph[edge_localid + edge]
        while neighbor >= 0:
            candidate_index = geom.graph[vert_globalid + neighbor]
            candidate = geom.vert[geom.vertadr + candidate_index]
            candidate_dist = ek.math.dot(candidate, local_dir)
            if candidate_dist > max_dist:
                max_dist = candidate_dist
                imax = neighbor
            edge = edge + 1
            neighbor = geom.graph[edge_localid + edge]

    sp.cached_index = imax
    sp.vertex_index = geom.graph[vert_globalid + imax]
    sp.point = geom.vert[geom.vertadr + sp.vertex_index]
    return sp


@ek.func
def support(geom: Geom, geomtype: int, dir: ek.vec3) -> SupportPoint:
    sp = SupportPoint()
    sp.cached_index = -1
    sp.vertex_index = -1

    if geomtype == GeomType.SPHERE:
        sp.point = geom.pos + dir * (geom.size[0] + 0.5 * geom.margin)
        return sp

    local_dir = _support_rotate_inv(geom.rot, dir)

    if geomtype == GeomType.BOX:
        tmp = ek.vec3(_support_sign(local_dir[0]), _support_sign(local_dir[1]), _support_sign(local_dir[2]))
        local_point = ek.math.cw_mul(tmp, geom.size)
        sp.point = _support_rotate(geom.rot, local_point) + geom.pos
        sp.vertex_index = ek.where(tmp[0] > 0.0, 1, 0)
        sp.vertex_index = sp.vertex_index + ek.where(tmp[1] > 0.0, 2, 0)
        sp.vertex_index = sp.vertex_index + ek.where(tmp[2] > 0.0, 4, 0)
    elif geomtype == GeomType.CAPSULE:
        local_point = local_dir * geom.size[0]
        local_point = ek.vec3(local_point[0], local_point[1], local_point[2] + _support_sign(local_dir[2]) * geom.size[1])
        sp.point = _support_rotate(geom.rot, local_point) + geom.pos
    elif geomtype == GeomType.ELLIPSOID:
        local_point = ek.math.cw_mul(local_dir, geom.size)
        local_point = ek.math.normalize(local_point)
        local_point = ek.math.cw_mul(local_point, geom.size)
        sp.point = _support_rotate(geom.rot, local_point) + geom.pos
    elif geomtype == GeomType.CYLINDER:
        d = ek.math.sqrt(local_dir[0] * local_dir[0] + local_dir[1] * local_dir[1])
        local_x = 0.0
        local_y = 0.0
        if d > MJ_MINVAL:
            scale = geom.size[0] / d
            local_x = local_dir[0] * scale
            local_y = local_dir[1] * scale
        local_point = ek.vec3(local_x, local_y, _support_sign(local_dir[2]) * geom.size[1])
        sp.point = _support_rotate(geom.rot, local_point) + geom.pos
    elif geomtype == GeomType.MESH:
        if geom.graphadr >= 0 and geom.vertnum >= 10:
            sp = _mesh_support_graph(geom, local_dir)
        else:
            max_dist = FLOAT_MIN
            if geom.index > -1:
                sp.cached_index = geom.index
                sp.point = geom.vert[geom.index]
                max_dist = ek.math.dot(sp.point, local_dir)

            i = 0
            while i < geom.vertnum:
                vertex_index = geom.vertadr + i
                vertex = geom.vert[vertex_index]
                dist = ek.math.dot(vertex, local_dir)
                if dist > max_dist:
                    max_dist = dist
                    sp.point = vertex
                    sp.cached_index = vertex_index
                i = i + 1

            sp.vertex_index = sp.cached_index - geom.vertadr
        sp.point = _support_rotate(geom.rot, sp.point) + geom.pos
    elif geomtype == GeomType.HFIELD:
        max_dist = FLOAT_MIN
        sp.vertex_index = ek.where(dir[2] < 0.0, -2, -3)
        i = 0
        while i < 6:
            point = ek.vec3(geom.hfprism[i, 0], geom.hfprism[i, 1], geom.hfprism[i, 2])
            dist = ek.math.dot(point, dir)
            if dist > max_dist:
                max_dist = dist
                sp.point = point
            i = i + 1
    elif geomtype == GeomType.TRIANGLE:
        t1 = ek.vec3(geom.rot[0, 0], geom.rot[0, 1], geom.rot[0, 2])
        t2 = ek.vec3(geom.rot[1, 0], geom.rot[1, 1], geom.rot[1, 2])
        t3 = ek.vec3(geom.rot[2, 0], geom.rot[2, 1], geom.rot[2, 2])
        d1 = ek.math.dot(t1, dir)
        d2 = ek.math.dot(t2, dir)
        d3 = ek.math.dot(t3, dir)
        if d1 > d2 and d1 > d3:
            sp.point = t1
        elif d2 > d3:
            sp.point = t2
        else:
            sp.point = t3
    else:
        return _support_unsupported(SUPPORT_UNSUPPORTED_GEOM)

    if geom.margin > 0.0:
        sp.point = sp.point + dir * (0.5 * geom.margin)
    return sp


def _support_pair_builder(geomtype1: int, geomtype2: int):
    """Build one two-sided support helper with both geom types captured."""

    static_geomtype1 = int(geomtype1)
    static_geomtype2 = int(geomtype2)
    geom1_is_sphere = static_geomtype1 == GeomType.SPHERE
    geom1_is_box = static_geomtype1 == GeomType.BOX
    geom1_is_capsule = static_geomtype1 == GeomType.CAPSULE
    geom1_is_ellipsoid = static_geomtype1 == GeomType.ELLIPSOID
    geom1_is_cylinder = static_geomtype1 == GeomType.CYLINDER
    geom1_is_mesh = static_geomtype1 == GeomType.MESH
    geom1_is_hfield = static_geomtype1 == GeomType.HFIELD
    geom2_is_sphere = static_geomtype2 == GeomType.SPHERE
    geom2_is_box = static_geomtype2 == GeomType.BOX
    geom2_is_capsule = static_geomtype2 == GeomType.CAPSULE
    geom2_is_ellipsoid = static_geomtype2 == GeomType.ELLIPSOID
    geom2_is_cylinder = static_geomtype2 == GeomType.CYLINDER
    geom2_is_mesh = static_geomtype2 == GeomType.MESH
    geom2_is_hfield = static_geomtype2 == GeomType.HFIELD

    @ek.func
    def support_pair(
        geom1: Geom,
        geom2: Geom,
        direction: ek.vec3,
    ) -> tuple[SupportPoint, SupportPoint]:
        sp1 = SupportPoint()
        sp1.cached_index = -1
        sp1.vertex_index = -1
        if ek.static(geom1_is_sphere):
            sp1.point = geom1.pos + direction * (geom1.size[0] + 0.5 * geom1.margin)
        else:
            local_dir1 = _support_rotate_inv(geom1.rot, direction)
            if ek.static(geom1_is_box):
                tmp1 = ek.vec3(
                    _support_sign(local_dir1[0]),
                    _support_sign(local_dir1[1]),
                    _support_sign(local_dir1[2]),
                )
                local_point1 = ek.math.cw_mul(tmp1, geom1.size)
                sp1.point = _support_rotate(geom1.rot, local_point1) + geom1.pos
                sp1.vertex_index = ek.where(tmp1[0] > 0.0, 1, 0)
                sp1.vertex_index = sp1.vertex_index + ek.where(tmp1[1] > 0.0, 2, 0)
                sp1.vertex_index = sp1.vertex_index + ek.where(tmp1[2] > 0.0, 4, 0)
            elif ek.static(geom1_is_capsule):
                local_point1 = local_dir1 * geom1.size[0]
                local_point1 = ek.vec3(
                    local_point1[0],
                    local_point1[1],
                    local_point1[2] + _support_sign(local_dir1[2]) * geom1.size[1],
                )
                sp1.point = _support_rotate(geom1.rot, local_point1) + geom1.pos
            elif ek.static(geom1_is_ellipsoid):
                local_point1 = ek.math.cw_mul(local_dir1, geom1.size)
                local_point1 = ek.math.normalize(local_point1)
                local_point1 = ek.math.cw_mul(local_point1, geom1.size)
                sp1.point = _support_rotate(geom1.rot, local_point1) + geom1.pos
            elif ek.static(geom1_is_cylinder):
                radius_dir1 = ek.math.sqrt(local_dir1[0] * local_dir1[0] + local_dir1[1] * local_dir1[1])
                local_x1 = 0.0
                local_y1 = 0.0
                if radius_dir1 > MJ_MINVAL:
                    scale1 = geom1.size[0] / radius_dir1
                    local_x1 = local_dir1[0] * scale1
                    local_y1 = local_dir1[1] * scale1
                local_point1 = ek.vec3(local_x1, local_y1, _support_sign(local_dir1[2]) * geom1.size[1])
                sp1.point = _support_rotate(geom1.rot, local_point1) + geom1.pos
            elif ek.static(geom1_is_mesh):
                if geom1.graphadr >= 0 and geom1.vertnum >= 10:
                    sp1 = _mesh_support_graph(geom1, local_dir1)
                else:
                    max_dist1 = FLOAT_MIN
                    if geom1.index > -1:
                        sp1.cached_index = geom1.index
                        sp1.point = geom1.vert[geom1.index]
                        max_dist1 = ek.math.dot(sp1.point, local_dir1)
                    vertex_id1 = 0
                    while vertex_id1 < geom1.vertnum:
                        vertex_index1 = geom1.vertadr + vertex_id1
                        vertex1 = geom1.vert[vertex_index1]
                        distance1 = ek.math.dot(vertex1, local_dir1)
                        if distance1 > max_dist1:
                            max_dist1 = distance1
                            sp1.point = vertex1
                            sp1.cached_index = vertex_index1
                        vertex_id1 = vertex_id1 + 1
                    sp1.vertex_index = sp1.cached_index - geom1.vertadr
                sp1.point = _support_rotate(geom1.rot, sp1.point) + geom1.pos
            elif ek.static(geom1_is_hfield):
                max_dist1 = FLOAT_MIN
                sp1.vertex_index = ek.where(direction[2] < 0.0, -2, -3)
                vertex_id1 = 0
                while vertex_id1 < 6:
                    point1 = ek.vec3(geom1.hfprism[vertex_id1, 0], geom1.hfprism[vertex_id1, 1], geom1.hfprism[vertex_id1, 2])
                    distance1 = ek.math.dot(point1, direction)
                    if distance1 > max_dist1:
                        max_dist1 = distance1
                        sp1.point = point1
                    vertex_id1 = vertex_id1 + 1
            else:
                sp1 = _support_unsupported(SUPPORT_UNSUPPORTED_GEOM)
            if geom1.margin > 0.0:
                sp1.point = sp1.point + direction * (0.5 * geom1.margin)

        opposite_direction = -direction
        sp2 = SupportPoint()
        sp2.cached_index = -1
        sp2.vertex_index = -1
        if ek.static(geom2_is_sphere):
            sp2.point = geom2.pos + opposite_direction * (geom2.size[0] + 0.5 * geom2.margin)
        else:
            local_dir2 = _support_rotate_inv(geom2.rot, opposite_direction)
            if ek.static(geom2_is_box):
                tmp2 = ek.vec3(
                    _support_sign(local_dir2[0]),
                    _support_sign(local_dir2[1]),
                    _support_sign(local_dir2[2]),
                )
                local_point2 = ek.math.cw_mul(tmp2, geom2.size)
                sp2.point = _support_rotate(geom2.rot, local_point2) + geom2.pos
                sp2.vertex_index = ek.where(tmp2[0] > 0.0, 1, 0)
                sp2.vertex_index = sp2.vertex_index + ek.where(tmp2[1] > 0.0, 2, 0)
                sp2.vertex_index = sp2.vertex_index + ek.where(tmp2[2] > 0.0, 4, 0)
            elif ek.static(geom2_is_capsule):
                local_point2 = local_dir2 * geom2.size[0]
                local_point2 = ek.vec3(
                    local_point2[0],
                    local_point2[1],
                    local_point2[2] + _support_sign(local_dir2[2]) * geom2.size[1],
                )
                sp2.point = _support_rotate(geom2.rot, local_point2) + geom2.pos
            elif ek.static(geom2_is_ellipsoid):
                local_point2 = ek.math.cw_mul(local_dir2, geom2.size)
                local_point2 = ek.math.normalize(local_point2)
                local_point2 = ek.math.cw_mul(local_point2, geom2.size)
                sp2.point = _support_rotate(geom2.rot, local_point2) + geom2.pos
            elif ek.static(geom2_is_cylinder):
                radius_dir2 = ek.math.sqrt(local_dir2[0] * local_dir2[0] + local_dir2[1] * local_dir2[1])
                local_x2 = 0.0
                local_y2 = 0.0
                if radius_dir2 > MJ_MINVAL:
                    scale2 = geom2.size[0] / radius_dir2
                    local_x2 = local_dir2[0] * scale2
                    local_y2 = local_dir2[1] * scale2
                local_point2 = ek.vec3(local_x2, local_y2, _support_sign(local_dir2[2]) * geom2.size[1])
                sp2.point = _support_rotate(geom2.rot, local_point2) + geom2.pos
            elif ek.static(geom2_is_mesh):
                if geom2.graphadr >= 0 and geom2.vertnum >= 10:
                    sp2 = _mesh_support_graph(geom2, local_dir2)
                else:
                    max_dist2 = FLOAT_MIN
                    if geom2.index > -1:
                        sp2.cached_index = geom2.index
                        sp2.point = geom2.vert[geom2.index]
                        max_dist2 = ek.math.dot(sp2.point, local_dir2)
                    vertex_id2 = 0
                    while vertex_id2 < geom2.vertnum:
                        vertex_index2 = geom2.vertadr + vertex_id2
                        vertex2 = geom2.vert[vertex_index2]
                        distance2 = ek.math.dot(vertex2, local_dir2)
                        if distance2 > max_dist2:
                            max_dist2 = distance2
                            sp2.point = vertex2
                            sp2.cached_index = vertex_index2
                        vertex_id2 = vertex_id2 + 1
                    sp2.vertex_index = sp2.cached_index - geom2.vertadr
                sp2.point = _support_rotate(geom2.rot, sp2.point) + geom2.pos
            elif ek.static(geom2_is_hfield):
                max_dist2 = FLOAT_MIN
                sp2.vertex_index = ek.where(opposite_direction[2] < 0.0, -2, -3)
                vertex_id2 = 0
                while vertex_id2 < 6:
                    point2 = ek.vec3(geom2.hfprism[vertex_id2, 0], geom2.hfprism[vertex_id2, 1], geom2.hfprism[vertex_id2, 2])
                    distance2 = ek.math.dot(point2, opposite_direction)
                    if distance2 > max_dist2:
                        max_dist2 = distance2
                        sp2.point = point2
                    vertex_id2 = vertex_id2 + 1
            else:
                sp2 = _support_unsupported(SUPPORT_UNSUPPORTED_GEOM)
            if geom2.margin > 0.0:
                sp2.point = sp2.point + opposite_direction * (0.5 * geom2.margin)
        return sp1, sp2

    return support_pair


@ek.func
def _support_is_unsupported(sp: SupportPoint) -> bool:
    return (
        sp.cached_index == SUPPORT_UNSUPPORTED_GRAPH
        or sp.cached_index == SUPPORT_UNSUPPORTED_GEOM
        or sp.vertex_index == SUPPORT_UNSUPPORTED_GRAPH
        or sp.vertex_index == SUPPORT_UNSUPPORTED_GEOM
    )


@ek.func
def _gjk_unsupported_result() -> GJKResult:
    result = GJKResult()
    result.dim = GJK_UNSUPPORTED_SUPPORT
    result.dist = FLOAT_MAX
    return result


@ek.func
def _gjk_cutoff_result(x1: ek.vec3, x2: ek.vec3, index1: int, index2: int) -> GJKResult:
    result = GJKResult()
    result.dim = 0
    result.dist = FLOAT_MAX
    result.x1 = x1
    result.x2 = x2
    result.simplex_index1 = ek.vec4i(-1, -1, -1, -1)
    result.simplex_index2 = ek.vec4i(-1, -1, -1, -1)
    result.separated = 1
    result.index1 = index1
    result.index2 = index2
    return result


@ek.func
def _discrete_geoms(g1: int, g2: int) -> bool:
    g1_discrete = g1 == GeomType.MESH or g1 == GeomType.BOX or g1 == GeomType.HFIELD
    g2_discrete = g2 == GeomType.MESH or g2 == GeomType.BOX or g2 == GeomType.HFIELD
    return g1_discrete and g2_discrete


@ek.func
def _mat43_get_row(mat: mat43, row: int) -> ek.vec3:
    return ek.vec3(mat[row, 0], mat[row, 1], mat[row, 2])


@ek.func
def _mat43_set_row(mat: mat43, row: int, value: ek.vec3) -> mat43:
    mat[row, 0] = value[0]
    mat[row, 1] = value[1]
    mat[row, 2] = value[2]
    return mat


@ek.func
def _linear_combine(n: int, coefs: ek.vec4, mat: mat43) -> ek.vec3:
    if n == 1:
        return coefs[0] * _mat43_get_row(mat, 0)
    if n == 2:
        return coefs[0] * _mat43_get_row(mat, 0) + coefs[1] * _mat43_get_row(mat, 1)
    if n == 3:
        return (
            coefs[0] * _mat43_get_row(mat, 0)
            + coefs[1] * _mat43_get_row(mat, 1)
            + coefs[2] * _mat43_get_row(mat, 2)
        )
    return (
        coefs[0] * _mat43_get_row(mat, 0)
        + coefs[1] * _mat43_get_row(mat, 1)
        + coefs[2] * _mat43_get_row(mat, 2)
        + coefs[3] * _mat43_get_row(mat, 3)
    )


@ek.func
def _det3(v1: ek.vec3, v2: ek.vec3, v3: ek.vec3) -> float:
    return ek.math.dot(v1, ek.math.cross(v2, v3))


@ek.func
def _same_sign(a: float, b: float) -> int:
    if a > 0.0 and b > 0.0:
        return 1
    if a < 0.0 and b < 0.0:
        return -1
    return 0


@ek.func
def _project_origin_line(v1: ek.vec3, v2: ek.vec3) -> ek.vec3:
    diff = v2 - v1
    denom = ek.math.dot(diff, diff)
    if denom == 0.0:
        return v2
    scale = -(ek.math.dot(v2, diff) / denom)
    return v2 + scale * diff


@ek.func
def _project_origin_plane(v1: ek.vec3, v2: ek.vec3, v3: ek.vec3) -> tuple[ek.vec3, int]:
    zero = ek.vec3()
    diff21 = v2 - v1
    diff31 = v3 - v1
    diff32 = v3 - v2

    n = ek.math.cross(diff32, diff21)
    nv = ek.math.dot(n, v2)
    nn = ek.math.dot(n, n)
    if nn == 0.0:
        return zero, 1
    if nv != 0.0 and nn > MJ_MINVAL:
        return (nv / nn) * n, 0

    n = ek.math.cross(diff21, diff31)
    nv = ek.math.dot(n, v1)
    nn = ek.math.dot(n, n)
    if nn == 0.0:
        return zero, 1
    if nv != 0.0 and nn > MJ_MINVAL:
        return (nv / nn) * n, 0

    n = ek.math.cross(diff31, diff32)
    nv = ek.math.dot(n, v3)
    nn = ek.math.dot(n, n)
    if nn == 0.0:
        return zero, 1
    return (nv / nn) * n, 0


@ek.func
def _same_side(p0: ek.vec3, p1: ek.vec3, p2: ek.vec3, p3: ek.vec3) -> bool:
    n = ek.math.cross(p1 - p0, p2 - p0)
    dot1 = ek.math.dot(n, p3 - p0)
    dot2 = ek.math.dot(n, -p0)
    return (dot1 > 0.0 and dot2 > 0.0) or (dot1 < 0.0 and dot2 < 0.0)


@ek.func
def _test_tetra(p0: ek.vec3, p1: ek.vec3, p2: ek.vec3, p3: ek.vec3) -> bool:
    return (
        _same_side(p0, p1, p2, p3)
        and _same_side(p1, p2, p3, p0)
        and _same_side(p2, p3, p0, p1)
        and _same_side(p3, p0, p1, p2)
    )


@ek.func
def _tri_affine_coord(v1: ek.vec3, v2: ek.vec3, v3: ek.vec3, p: ek.vec3) -> ek.vec3:
    # Signed subareas in the dominant projection. Subtract before multiplying
    # so that a narrow triangle far from the origin retains its edge lengths.
    n = ek.math.cross(v2 - v1, v3 - v1)
    axis = 2
    if ek.math.abs(n[0]) >= ek.math.abs(n[1]) and ek.math.abs(n[0]) >= ek.math.abs(n[2]):
        axis = 0
    elif ek.math.abs(n[1]) >= ek.math.abs(n[2]):
        axis = 1
    a = ek.math.cross(v2 - p, v3 - p)[axis]
    b = ek.math.cross(v3 - p, v1 - p)[axis]
    c = ek.math.cross(v1 - p, v2 - p)[axis]
    area = a + b + c
    if area == 0.0:
        return ek.vec3(-1.0, -1.0, -1.0)
    # On a shared edge, float32 roundoff can make both incident faces
    # slightly negative. Snap only roundoff-sized weights, then renormalize.
    weights = ek.vec3(a / area, b / area, c / area)
    tol = 4.0 * 1.1920928955078125e-7
    if weights[0] >= -tol and weights[1] >= -tol and weights[2] >= -tol:
        a = ek.math.max(weights[0], 0.0)
        b = ek.math.max(weights[1], 0.0)
        c = ek.math.max(weights[2], 0.0)
        return ek.vec3(a, b, c) / (a + b + c)
    return weights


@ek.func
def _tri_point_intersect(v1: ek.vec3, v2: ek.vec3, v3: ek.vec3, p: ek.vec3) -> bool:
    coordinates = _tri_affine_coord(v1, v2, v3, p)
    l1 = coordinates[0]
    l2 = coordinates[1]
    l3 = coordinates[2]
    if l1 < 0.0 or l2 < 0.0 or l3 < 0.0:
        return False
    pr = v1 * l1 + v2 * l2 + v3 * l3
    diff = pr - p
    return ek.math.sqrt(ek.math.dot(diff, diff)) < MJ_MINVAL


@ek.func
def _rotmat(axis: ek.vec3) -> ek.mat33:
    n = ek.math.sqrt(ek.math.dot(axis, axis))
    u1 = axis[0] / n
    u2 = axis[1] / n
    u3 = axis[2] / n
    sin_v = 0.86602540378
    cos_v = -0.5
    one_minus_cos = 1.0 - cos_v
    return ek.mat33(
        cos_v + u1 * u1 * one_minus_cos,
        u1 * u2 * one_minus_cos - u3 * sin_v,
        u1 * u3 * one_minus_cos + u2 * sin_v,
        u2 * u1 * one_minus_cos + u3 * sin_v,
        cos_v + u2 * u2 * one_minus_cos,
        u2 * u3 * one_minus_cos - u1 * sin_v,
        u1 * u3 * one_minus_cos - u2 * sin_v,
        u2 * u3 * one_minus_cos + u1 * sin_v,
        cos_v + u3 * u3 * one_minus_cos,
    )


@ek.func
def _ray_triangle(v1: ek.vec3, v2: ek.vec3, v3: ek.vec3, v4: ek.vec3, v5: ek.vec3) -> int:
    vol1 = _det3(v3 - v1, v4 - v1, v2 - v1)
    vol2 = _det3(v4 - v1, v5 - v1, v2 - v1)
    vol3 = _det3(v5 - v1, v3 - v1, v2 - v1)
    if vol1 >= 0.0 and vol2 >= 0.0 and vol3 >= 0.0:
        return 1
    if vol1 <= 0.0 and vol2 <= 0.0 and vol3 <= 0.0:
        return -1
    return 0


@ek.func
def _S1D(s1: ek.vec3, s2: ek.vec3) -> ek.vec2:
    p_o = _project_origin_line(s1, s2)
    mu_max = 0.0
    index = 0

    i = 0
    while i < 3:
        mu = s1[i] - s2[i]
        if ek.math.abs(mu) >= ek.math.abs(mu_max):
            mu_max = mu
            index = i
        i = i + 1

    if mu_max == 0.0:
        return ek.vec2(0.0, 1.0)

    c1 = p_o[index] - s2[index]
    c2 = s1[index] - p_o[index]
    if _same_sign(mu_max, c1) != 0 and _same_sign(mu_max, c2) != 0:
        return ek.vec2(c1 / mu_max, c2 / mu_max)
    return ek.vec2(0.0, 1.0)


@ek.func
def _S2D(s1: ek.vec3, s2: ek.vec3, s3: ek.vec3) -> ek.vec3:
    p_o, ret = _project_origin_plane(s1, s2, s3)
    if ret != 0:
        v = _S1D(s1, s2)
        return ek.vec3(v[0], v[1], 0.0)

    m_14 = s2[1] * s3[2] - s2[2] * s3[1] - s1[1] * s3[2] + s1[2] * s3[1] + s1[1] * s2[2] - s1[2] * s2[1]
    m_24 = s2[0] * s3[2] - s2[2] * s3[0] - s1[0] * s3[2] + s1[2] * s3[0] + s1[0] * s2[2] - s1[2] * s2[0]
    m_34 = s2[0] * s3[1] - s2[1] * s3[0] - s1[0] * s3[1] + s1[1] * s3[0] + s1[0] * s2[1] - s1[1] * s2[0]

    m_max = 0.0
    s1_2d = ek.vec2()
    s2_2d = ek.vec2()
    s3_2d = ek.vec2()
    p_o_2d = ek.vec2()

    mu1 = ek.math.abs(m_14)
    mu2 = ek.math.abs(m_24)
    mu3 = ek.math.abs(m_34)

    if mu1 >= mu2 and mu1 >= mu3:
        m_max = m_14
        s1_2d = ek.vec2(s1[1], s1[2])
        s2_2d = ek.vec2(s2[1], s2[2])
        s3_2d = ek.vec2(s3[1], s3[2])
        p_o_2d = ek.vec2(p_o[1], p_o[2])
    elif mu2 >= mu3:
        m_max = m_24
        s1_2d = ek.vec2(s1[0], s1[2])
        s2_2d = ek.vec2(s2[0], s2[2])
        s3_2d = ek.vec2(s3[0], s3[2])
        p_o_2d = ek.vec2(p_o[0], p_o[2])
    else:
        m_max = m_34
        s1_2d = ek.vec2(s1[0], s1[1])
        s2_2d = ek.vec2(s2[0], s2[1])
        s3_2d = ek.vec2(s3[0], s3[1])
        p_o_2d = ek.vec2(p_o[0], p_o[1])

    if m_max == 0.0:
        v = _S1D(s1, s2)
        return ek.vec3(v[0], v[1], 0.0)

    c31 = p_o_2d[0] * s2_2d[1] + p_o_2d[1] * s3_2d[0] + s2_2d[0] * s3_2d[1]
    c31 = c31 - p_o_2d[0] * s3_2d[1] - p_o_2d[1] * s2_2d[0] - s3_2d[0] * s2_2d[1]
    c32 = p_o_2d[0] * s3_2d[1] + p_o_2d[1] * s1_2d[0] + s3_2d[0] * s1_2d[1]
    c32 = c32 - p_o_2d[0] * s1_2d[1] - p_o_2d[1] * s3_2d[0] - s1_2d[0] * s3_2d[1]
    c33 = p_o_2d[0] * s1_2d[1] + p_o_2d[1] * s2_2d[0] + s1_2d[0] * s2_2d[1]
    c33 = c33 - p_o_2d[0] * s2_2d[1] - p_o_2d[1] * s1_2d[0] - s2_2d[0] * s1_2d[1]

    comp1 = _same_sign(m_max, c31)
    comp2 = _same_sign(m_max, c32)
    comp3 = _same_sign(m_max, c33)
    if comp1 != 0 and comp2 != 0 and comp3 != 0:
        return ek.vec3(c31 / m_max, c32 / m_max, c33 / m_max)

    dmin = FLOAT_MAX
    coordinates = ek.vec3()

    if comp1 == 0:
        subcoord = _S1D(s2, s3)
        x = subcoord[0] * s2 + subcoord[1] * s3
        d = ek.math.dot(x, x)
        coordinates = ek.vec3(0.0, subcoord[0], subcoord[1])
        dmin = d

    if comp2 == 0:
        subcoord = _S1D(s1, s3)
        x = subcoord[0] * s1 + subcoord[1] * s3
        d = ek.math.dot(x, x)
        if d < dmin:
            coordinates = ek.vec3(subcoord[0], 0.0, subcoord[1])
            dmin = d

    if comp3 == 0:
        subcoord = _S1D(s1, s2)
        x = subcoord[0] * s1 + subcoord[1] * s2
        d = ek.math.dot(x, x)
        if d < dmin:
            coordinates = ek.vec3(subcoord[0], subcoord[1], 0.0)
    return coordinates


@ek.func
def _S3D(s1: ek.vec3, s2: ek.vec3, s3: ek.vec3, s4: ek.vec3) -> ek.vec4:
    c41 = -_det3(s2, s3, s4)
    c42 = _det3(s1, s3, s4)
    c43 = -_det3(s1, s2, s4)
    c44 = _det3(s1, s2, s3)
    m_det = c41 + c42 + c43 + c44

    comp1 = _same_sign(m_det, c41)
    comp2 = _same_sign(m_det, c42)
    comp3 = _same_sign(m_det, c43)
    comp4 = _same_sign(m_det, c44)

    if comp1 != 0 and comp2 != 0 and comp3 != 0 and comp4 != 0 and m_det != 0.0:
        return ek.vec4(c41 / m_det, c42 / m_det, c43 / m_det, c44 / m_det)

    coordinates = ek.vec4()
    dmin = FLOAT_MAX

    if comp1 == 0:
        subcoord = _S2D(s2, s3, s4)
        x = subcoord[0] * s2 + subcoord[1] * s3 + subcoord[2] * s4
        d = ek.math.dot(x, x)
        coordinates = ek.vec4(0.0, subcoord[0], subcoord[1], subcoord[2])
        dmin = d

    if comp2 == 0:
        subcoord = _S2D(s1, s3, s4)
        x = subcoord[0] * s1 + subcoord[1] * s3 + subcoord[2] * s4
        d = ek.math.dot(x, x)
        if d < dmin:
            coordinates = ek.vec4(subcoord[0], 0.0, subcoord[1], subcoord[2])
            dmin = d

    if comp3 == 0:
        subcoord = _S2D(s1, s2, s4)
        x = subcoord[0] * s1 + subcoord[1] * s2 + subcoord[2] * s4
        d = ek.math.dot(x, x)
        if d < dmin:
            coordinates = ek.vec4(subcoord[0], subcoord[1], 0.0, subcoord[2])
            dmin = d

    if comp4 == 0:
        subcoord = _S2D(s1, s2, s3)
        x = subcoord[0] * s1 + subcoord[1] * s2 + subcoord[2] * s3
        d = ek.math.dot(x, x)
        if d < dmin:
            coordinates = ek.vec4(subcoord[0], subcoord[1], subcoord[2], 0.0)
    return coordinates


@ek.func
def _subdistance(n: int, simplex: mat43) -> ek.vec4:
    if n == 4:
        return _S3D(
            _mat43_get_row(simplex, 0),
            _mat43_get_row(simplex, 1),
            _mat43_get_row(simplex, 2),
            _mat43_get_row(simplex, 3),
        )
    if n == 3:
        coordinates3 = _S2D(
            _mat43_get_row(simplex, 0),
            _mat43_get_row(simplex, 1),
            _mat43_get_row(simplex, 2),
        )
        return ek.vec4(coordinates3[0], coordinates3[1], coordinates3[2], 0.0)
    if n == 2:
        coordinates2 = _S1D(
            _mat43_get_row(simplex, 0),
            _mat43_get_row(simplex, 1),
        )
        return ek.vec4(coordinates2[0], coordinates2[1], 0.0, 0.0)
    return ek.vec4(1.0, 0.0, 0.0, 0.0)


@ek.func
def _replace_simplex3(pt: Polytope, v1: int, v2: int, v3: int) -> GJKResult:
    result = GJKResult()
    simplex1 = mat43()
    simplex2 = mat43()
    simplex1 = _mat43_set_row(simplex1, 0, pt.vert[2 * v1])
    simplex1 = _mat43_set_row(simplex1, 1, pt.vert[2 * v2])
    simplex1 = _mat43_set_row(simplex1, 2, pt.vert[2 * v3])
    simplex2 = _mat43_set_row(simplex2, 0, pt.vert[2 * v1 + 1])
    simplex2 = _mat43_set_row(simplex2, 1, pt.vert[2 * v2 + 1])
    simplex2 = _mat43_set_row(simplex2, 2, pt.vert[2 * v3 + 1])

    simplex = mat43()
    simplex = _mat43_set_row(simplex, 0, _mat43_get_row(simplex1, 0) - _mat43_get_row(simplex2, 0))
    simplex = _mat43_set_row(simplex, 1, _mat43_get_row(simplex1, 1) - _mat43_get_row(simplex2, 1))
    simplex = _mat43_set_row(simplex, 2, _mat43_get_row(simplex1, 2) - _mat43_get_row(simplex2, 2))

    result.simplex = simplex
    result.simplex1 = simplex1
    result.simplex2 = simplex2
    result.simplex_index1 = ek.vec4i(pt.vert_index[2 * v1], pt.vert_index[2 * v2], pt.vert_index[2 * v3], -1)
    result.simplex_index2 = ek.vec4i(pt.vert_index[2 * v1 + 1], pt.vert_index[2 * v2 + 1], pt.vert_index[2 * v3 + 1], -1)
    result.dim = 3
    coords = _subdistance(3, simplex)
    result.x1 = _linear_combine(3, coords, simplex1)
    result.x2 = _linear_combine(3, coords, simplex2)
    diff = result.x1 - result.x2
    result.dist = ek.math.sqrt(ek.math.dot(diff, diff))
    return result


@ek.func
def _face_pack(v1: int, v2: int, v3: int) -> int:
    return v1 + (v2 << 10) + (v3 << 20)


@ek.func
def _get_face_verts(face: int) -> ek.vec3i:
    return ek.vec3i(face & 1023, (face >> 10) & 1023, (face >> 20) & 1023)


@ek.func
def _attach_face(pt: Polytope, idx: int, v1: int, v2: int, v3: int) -> tuple[Polytope, float]:
    if idx >= pt.face.shape[0] or idx >= pt.face_pr.shape[0] or idx >= pt.face_norm2.shape[0]:
        pt.status = EPA_STATUS_SCRATCH_OVERFLOW
        return pt, 0.0

    max_vert_pair = ek.math.max(v1, ek.math.max(v2, v3))
    if 2 * max_vert_pair + 1 >= pt.vert.shape[0]:
        pt.status = EPA_STATUS_SCRATCH_OVERFLOW
        return pt, 0.0

    p1 = pt.vert[2 * v1] - pt.vert[2 * v1 + 1]
    p2 = pt.vert[2 * v2] - pt.vert[2 * v2 + 1]
    p3 = pt.vert[2 * v3] - pt.vert[2 * v3 + 1]
    r, ret = _project_origin_plane(p3, p2, p1)
    if ret != 0:
        pt.status = EPA_STATUS_DEGENERATE
        return pt, 0.0

    # ensure projection points outward from the polytope center
    if ek.math.dot(r, p1 - pt.center) < 0.0:
        r = -r

    # A plane projection outside its triangle is not a convex combination
    # of the support pairs. Keep the face for horizon construction only.
    weights = _tri_affine_coord(p1, p2, p3, r)
    inside = weights[0] >= 0.0 and weights[1] >= 0.0 and weights[2] >= 0.0
    face = _face_pack(v1, v2, v3)
    pt.face[idx] = ek.where(inside, face, face | FACE_INVALID_BIT_I32)
    pt.face_pr[idx] = r
    pt.face_norm2[idx] = ek.math.dot(r, r)
    return pt, pt.face_norm2[idx]


@ek.func
def _epa_support(
    pt: Polytope,
    idx: int,
    geom1: Geom,
    geom2: Geom,
    geom1_type: int,
    geom2_type: int,
    dir: ek.vec3,
) -> tuple[Polytope, int, int]:
    vert_offset = 2 * idx
    if vert_offset + 1 >= pt.vert.shape[0] or vert_offset + 1 >= pt.vert_index.shape[0]:
        pt.status = EPA_STATUS_SCRATCH_OVERFLOW
        return pt, -1, -1

    sp1 = support(geom1, geom1_type, dir)
    if _support_is_unsupported(sp1):
        pt.status = EPA_STATUS_UNSUPPORTED_SUPPORT
        return pt, sp1.cached_index, -1

    sp2 = support(geom2, geom2_type, -dir)
    if _support_is_unsupported(sp2):
        pt.status = EPA_STATUS_UNSUPPORTED_SUPPORT
        return pt, sp1.cached_index, sp2.cached_index

    pt.vert[vert_offset] = sp1.point
    pt.vert_index[vert_offset] = sp1.vertex_index
    pt.vert[vert_offset + 1] = sp2.point
    pt.vert_index[vert_offset + 1] = sp2.vertex_index
    return pt, sp1.cached_index, sp2.cached_index


@ek.func
def _polytope2(
    pt: Polytope,
    result: GJKResult,
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
) -> tuple[Polytope, GJKResult]:
    fallback = GJKResult()
    if (
        pt.vert.shape[0] < 10
        or pt.vert_index.shape[0] < 10
        or pt.face.shape[0] < 6
        or pt.face_pr.shape[0] < 6
        or pt.face_norm2.shape[0] < 6
    ):
        pt.status = EPA_STATUS_SCRATCH_OVERFLOW
        return pt, fallback

    pt.status = EPA_STATUS_OK
    pt.nvert = 0
    pt.nface = 0
    pt.nhorizon = 0
    pt.center = 0.5 * (_mat43_get_row(result.simplex, 0) + _mat43_get_row(result.simplex, 1))
    diff = _mat43_get_row(result.simplex, 1) - _mat43_get_row(result.simplex, 0)

    value = FLOAT_MAX
    index = 0
    i = 0
    while i < 3:
        abs_diff = ek.math.abs(diff[i])
        if abs_diff < value:
            value = abs_diff
            index = i
        i = i + 1

    e = ek.vec3(1.0, 0.0, 0.0)
    if index == 1:
        e = ek.vec3(0.0, 1.0, 0.0)
    elif index == 2:
        e = ek.vec3(0.0, 0.0, 1.0)

    d1 = ek.math.cross(e, diff)
    d1_norm = ek.math.sqrt(ek.math.dot(d1, d1))
    if d1_norm < MJ_MINVAL:
        pt.status = EPA_STATUS_DEGENERATE
        return pt, fallback

    r = _rotmat(diff)
    d1 = d1 / d1_norm
    d2 = _support_rotate(r, d1)
    d3 = _support_rotate(r, d2)

    pt.vert[0] = _mat43_get_row(result.simplex1, 0)
    pt.vert[1] = _mat43_get_row(result.simplex2, 0)
    pt.vert[2] = _mat43_get_row(result.simplex1, 1)
    pt.vert[3] = _mat43_get_row(result.simplex2, 1)
    pt.vert_index[0] = result.simplex_index1[0]
    pt.vert_index[1] = result.simplex_index2[0]
    pt.vert_index[2] = result.simplex_index1[1]
    pt.vert_index[3] = result.simplex_index2[1]

    pt, _, _ = _epa_support(pt, 2, geom1, geom2, geomtype1, geomtype2, d1)
    if pt.status != EPA_STATUS_OK:
        return pt, fallback
    pt, _, _ = _epa_support(pt, 3, geom1, geom2, geomtype1, geomtype2, d2)
    if pt.status != EPA_STATUS_OK:
        return pt, fallback
    pt, _, _ = _epa_support(pt, 4, geom1, geom2, geomtype1, geomtype2, d3)
    if pt.status != EPA_STATUS_OK:
        return pt, fallback

    pt, norm2 = _attach_face(pt, 0, 0, 2, 3)
    if pt.status != EPA_STATUS_OK:
        return pt, fallback
    if norm2 < MIN_DIST2:
        pt.status = EPA_STATUS_FALLBACK_TO_DIM3
        return pt, _replace_simplex3(pt, 0, 2, 3)

    pt, norm2 = _attach_face(pt, 1, 0, 4, 2)
    if pt.status != EPA_STATUS_OK:
        return pt, fallback
    if norm2 < MIN_DIST2:
        pt.status = EPA_STATUS_FALLBACK_TO_DIM3
        return pt, _replace_simplex3(pt, 0, 4, 2)

    pt, norm2 = _attach_face(pt, 2, 0, 3, 4)
    if pt.status != EPA_STATUS_OK:
        return pt, fallback
    if norm2 < MIN_DIST2:
        pt.status = EPA_STATUS_FALLBACK_TO_DIM3
        return pt, _replace_simplex3(pt, 0, 3, 4)

    pt, norm2 = _attach_face(pt, 3, 1, 3, 2)
    if pt.status != EPA_STATUS_OK:
        return pt, fallback
    if norm2 < MIN_DIST2:
        pt.status = EPA_STATUS_FALLBACK_TO_DIM3
        return pt, _replace_simplex3(pt, 1, 3, 2)

    pt, norm2 = _attach_face(pt, 4, 1, 2, 4)
    if pt.status != EPA_STATUS_OK:
        return pt, fallback
    if norm2 < MIN_DIST2:
        pt.status = EPA_STATUS_FALLBACK_TO_DIM3
        return pt, _replace_simplex3(pt, 1, 2, 4)

    pt, norm2 = _attach_face(pt, 5, 1, 4, 3)
    if pt.status != EPA_STATUS_OK:
        return pt, fallback
    if norm2 < MIN_DIST2:
        pt.status = EPA_STATUS_FALLBACK_TO_DIM3
        return pt, _replace_simplex3(pt, 1, 4, 3)

    v2 = pt.vert[4] - pt.vert[5]
    v3 = pt.vert[6] - pt.vert[7]
    v4 = pt.vert[8] - pt.vert[9]
    ray = _ray_triangle(_mat43_get_row(result.simplex, 0), _mat43_get_row(result.simplex, 1), v2, v3, v4)
    if ray == 0:
        pt.status = EPA_STATUS_BOUNDARY
        return pt, fallback

    pt.nvert = 5
    pt.nface = 6
    pt.status = EPA_STATUS_OK
    return pt, fallback


@ek.func
def _polytope3(
    pt: Polytope,
    result: GJKResult,
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
) -> Polytope:
    if (
        pt.vert.shape[0] < 10
        or pt.vert_index.shape[0] < 10
        or pt.face.shape[0] < 6
        or pt.face_pr.shape[0] < 6
        or pt.face_norm2.shape[0] < 6
    ):
        pt.status = EPA_STATUS_SCRATCH_OVERFLOW
        return pt

    pt.status = EPA_STATUS_OK
    pt.nvert = 0
    pt.nface = 0
    pt.nhorizon = 0
    s0 = _mat43_get_row(result.simplex, 0)
    s1 = _mat43_get_row(result.simplex, 1)
    s2 = _mat43_get_row(result.simplex, 2)
    pt.center = (s0 + s1 + s2) * (1.0 / 3.0)
    n = ek.math.cross(s1 - s0, s2 - s0)
    if ek.math.sqrt(ek.math.dot(n, n)) < MJ_MINVAL:
        pt.status = EPA_STATUS_DEGENERATE
        return pt

    pt.vert[0] = _mat43_get_row(result.simplex1, 0)
    pt.vert[1] = _mat43_get_row(result.simplex2, 0)
    pt.vert[2] = _mat43_get_row(result.simplex1, 1)
    pt.vert[3] = _mat43_get_row(result.simplex2, 1)
    pt.vert[4] = _mat43_get_row(result.simplex1, 2)
    pt.vert[5] = _mat43_get_row(result.simplex2, 2)
    pt.vert_index[0] = result.simplex_index1[0]
    pt.vert_index[1] = result.simplex_index2[0]
    pt.vert_index[2] = result.simplex_index1[1]
    pt.vert_index[3] = result.simplex_index2[1]
    pt.vert_index[4] = result.simplex_index1[2]
    pt.vert_index[5] = result.simplex_index2[2]

    pt, _, _ = _epa_support(pt, 3, geom1, geom2, geomtype1, geomtype2, -n)
    if pt.status != EPA_STATUS_OK:
        return pt
    pt, _, _ = _epa_support(pt, 4, geom1, geom2, geomtype1, geomtype2, n)
    if pt.status != EPA_STATUS_OK:
        return pt

    v4 = pt.vert[6] - pt.vert[7]
    v5 = pt.vert[8] - pt.vert[9]
    if _tri_point_intersect(s0, s1, s2, v4):
        pt.status = EPA_STATUS_DEGENERATE
        return pt
    if _tri_point_intersect(s0, s1, s2, v5):
        pt.status = EPA_STATUS_DEGENERATE
        return pt
    # A short distance to an initial face does not imply a degenerate
    # polytope. When containment is proven, use the tetrahedron guard.
    enclosed = _test_tetra(s0, s1, s2, v4) or _test_tetra(s0, s1, s2, v5)
    min_face_dist2 = ek.where(enclosed, MIN_DIST4, MIN_DIST3)
    if result.dist > 1.0e-5 and not enclosed:
        pt.status = EPA_STATUS_DEGENERATE
        return pt

    pt, norm2 = _attach_face(pt, 0, 4, 0, 1)
    if pt.status != EPA_STATUS_OK or norm2 < min_face_dist2:
        pt.status = ek.where(pt.status == EPA_STATUS_OK, EPA_STATUS_DEGENERATE, pt.status)
        return pt
    pt, norm2 = _attach_face(pt, 1, 4, 2, 0)
    if pt.status != EPA_STATUS_OK or norm2 < min_face_dist2:
        pt.status = ek.where(pt.status == EPA_STATUS_OK, EPA_STATUS_DEGENERATE, pt.status)
        return pt
    pt, norm2 = _attach_face(pt, 2, 4, 1, 2)
    if pt.status != EPA_STATUS_OK or norm2 < min_face_dist2:
        pt.status = ek.where(pt.status == EPA_STATUS_OK, EPA_STATUS_DEGENERATE, pt.status)
        return pt
    pt, norm2 = _attach_face(pt, 3, 3, 1, 0)
    if pt.status != EPA_STATUS_OK or norm2 < min_face_dist2:
        pt.status = ek.where(pt.status == EPA_STATUS_OK, EPA_STATUS_DEGENERATE, pt.status)
        return pt
    pt, norm2 = _attach_face(pt, 4, 3, 0, 2)
    if pt.status != EPA_STATUS_OK or norm2 < min_face_dist2:
        pt.status = ek.where(pt.status == EPA_STATUS_OK, EPA_STATUS_DEGENERATE, pt.status)
        return pt
    pt, norm2 = _attach_face(pt, 5, 3, 2, 1)
    if pt.status != EPA_STATUS_OK or norm2 < min_face_dist2:
        pt.status = ek.where(pt.status == EPA_STATUS_OK, EPA_STATUS_DEGENERATE, pt.status)
        return pt

    pt.nvert = 5
    pt.nface = 6
    pt.status = EPA_STATUS_OK
    return pt


@ek.func
def _polytope4(pt: Polytope, result: GJKResult) -> tuple[Polytope, GJKResult]:
    fallback = GJKResult()
    if (
        pt.vert.shape[0] < 8
        or pt.vert_index.shape[0] < 8
        or pt.face.shape[0] < 4
        or pt.face_pr.shape[0] < 4
        or pt.face_norm2.shape[0] < 4
    ):
        pt.status = EPA_STATUS_SCRATCH_OVERFLOW
        return pt, fallback

    pt.status = EPA_STATUS_OK
    pt.nvert = 0
    pt.nface = 0
    pt.nhorizon = 0
    pt.center = 0.25 * (
        _mat43_get_row(result.simplex, 0)
        + _mat43_get_row(result.simplex, 1)
        + _mat43_get_row(result.simplex, 2)
        + _mat43_get_row(result.simplex, 3)
    )
    i = 0
    while i < 4:
        pt.vert[2 * i] = _mat43_get_row(result.simplex1, i)
        pt.vert[2 * i + 1] = _mat43_get_row(result.simplex2, i)
        pt.vert_index[2 * i] = result.simplex_index1[i]
        pt.vert_index[2 * i + 1] = result.simplex_index2[i]
        i = i + 1

    best_idx = 0
    best_dist = 0.0

    pt, _fd = _attach_face(pt, 0, 0, 1, 2)
    if pt.status != EPA_STATUS_OK:
        return pt, fallback
    if _fd < MIN_DIST4:
        pt.status = EPA_STATUS_FALLBACK_TO_DIM3
        return pt, _replace_simplex3(pt, 0, 1, 2)
    best_dist = _fd

    pt, _fd = _attach_face(pt, 1, 0, 3, 1)
    if pt.status != EPA_STATUS_OK:
        return pt, fallback
    if _fd < MIN_DIST4:
        pt.status = EPA_STATUS_FALLBACK_TO_DIM3
        return pt, _replace_simplex3(pt, 0, 3, 1)
    if _fd < best_dist:
        best_dist = _fd
        best_idx = 1

    pt, _fd = _attach_face(pt, 2, 0, 2, 3)
    if pt.status != EPA_STATUS_OK:
        return pt, fallback
    if _fd < MIN_DIST4:
        pt.status = EPA_STATUS_FALLBACK_TO_DIM3
        return pt, _replace_simplex3(pt, 0, 2, 3)
    if _fd < best_dist:
        best_dist = _fd
        best_idx = 2

    pt, _fd = _attach_face(pt, 3, 3, 2, 1)
    if pt.status != EPA_STATUS_OK:
        return pt, fallback
    if _fd < MIN_DIST4:
        pt.status = EPA_STATUS_FALLBACK_TO_DIM3
        return pt, _replace_simplex3(pt, 3, 2, 1)
    if _fd < best_dist:
        best_dist = _fd
        best_idx = 3

    if not _test_tetra(
        _mat43_get_row(result.simplex, 0),
        _mat43_get_row(result.simplex, 1),
        _mat43_get_row(result.simplex, 2),
        _mat43_get_row(result.simplex, 3),
    ):
        if best_dist > MJ_MINVAL:
            pt.status = EPA_STATUS_DEGENERATE
            return pt, fallback
        pt.status = EPA_STATUS_FALLBACK_TO_DIM3
        if best_idx == 0:
            return pt, _replace_simplex3(pt, 0, 1, 2)
        if best_idx == 1:
            return pt, _replace_simplex3(pt, 0, 3, 1)
        if best_idx == 2:
            return pt, _replace_simplex3(pt, 0, 2, 3)
        return pt, _replace_simplex3(pt, 3, 2, 1)

    pt.nvert = 4
    pt.nface = 4
    pt.status = EPA_STATUS_OK
    return pt, fallback


@ek.func
def _get_edge(edge: int) -> ek.vec2i:
    return ek.vec2i(edge & 1023, (edge >> 10) & 1023)


@ek.func
def _delete_face(face: int) -> int:
    return face | FACE_DELETED_BIT_I32


@ek.func
def _is_face_deleted(face: int) -> bool:
    return (face & FACE_DELETED_BIT_I32) != 0


@ek.func
def _is_face_invalidated(face: int) -> bool:
    return (face & FACE_INVALID_BIT_I32) != 0


@ek.func
def _invalidate_face(face: int) -> int:
    return face | FACE_INVALID_BIT_I32


@ek.func
def _is_invalid_face(face: int) -> bool:
    return (face & FACE_INVALID_OR_DELETED_MASK_I32) != 0


@ek.func
def _add_edge(pt: Polytope, e1: int, e2: int) -> Polytope:
    if pt.nhorizon < 0:
        pt.status = EPA_STATUS_HORIZON_OVERFLOW
        return pt

    lo = ek.math.min(e1, e2)
    hi = ek.math.max(e1, e2)
    edge = (lo << 10) | hi

    i = 0
    while i < pt.nhorizon:
        if edge == pt.horizon[i]:
            pt.horizon[i] = pt.horizon[pt.nhorizon - 1]
            pt.nhorizon = pt.nhorizon - 1
            return pt
        i = i + 1

    if pt.nhorizon >= pt.horizon.shape[0]:
        pt.status = EPA_STATUS_HORIZON_OVERFLOW
        return pt

    pt.horizon[pt.nhorizon] = edge
    pt.nhorizon = pt.nhorizon + 1
    return pt


@ek.func
def _epa_witness(
    pt: Polytope,
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
    face_idx: int,
) -> tuple[ek.vec3, ek.vec3, float]:
    face = _get_face_verts(pt.face[face_idx])
    v1 = pt.vert[2 * face[0]] - pt.vert[2 * face[0] + 1]
    v2 = pt.vert[2 * face[1]] - pt.vert[2 * face[1] + 1]
    v3 = pt.vert[2 * face[2]] - pt.vert[2 * face[2] + 1]
    coordinates = _tri_affine_coord(v1, v2, v3, pt.face_pr[face_idx])
    l1 = coordinates[0]
    l2 = coordinates[1]
    l3 = coordinates[2]

    x2 = pt.vert[2 * face[0] + 1] * l1
    x2 = x2 + pt.vert[2 * face[1] + 1] * l2
    x2 = x2 + pt.vert[2 * face[2] + 1] * l3

    x1 = pt.vert[2 * face[0]] * l1
    x1 = x1 + pt.vert[2 * face[1]] * l2
    x1 = x1 + pt.vert[2 * face[2]] * l3
    dist = -ek.math.sqrt(pt.face_norm2[face_idx])

    i1 = pt.vert_index[2 * face[0]]
    i2 = pt.vert_index[2 * face[1]]
    i3 = pt.vert_index[2 * face[2]]
    if geomtype1 == GeomType.HFIELD and (i1 != i2 or i1 != i3):
        n = ek.vec3(0.0, 0.0, 1.0)
        a = ek.vec3(geom1.hfprism[3, 0], geom1.hfprism[3, 1], geom1.hfprism[3, 2])
        b = ek.vec3(geom1.hfprism[4, 0], geom1.hfprism[4, 1], geom1.hfprism[4, 2])
        c = ek.vec3(geom1.hfprism[5, 0], geom1.hfprism[5, 1], geom1.hfprism[5, 2])
        if geomtype2 == GeomType.CAPSULE or geomtype2 == GeomType.SPHERE:
            radius = geom2.size[0]
            margin = geom2.margin
            geom2.margin = 0.0
            geom2.size = ek.vec3(0.0, geom2.size[1], geom2.size[2])
            sp = support(geom2, geomtype2, x2)
            x2 = sp.point - (0.5 * margin + radius) * n
            geom2.size = ek.vec3(radius, geom2.size[1], geom2.size[2])
            geom2.margin = margin
        else:
            x2 = ek.math.normalize(x2)
            sp = support(geom2, geomtype2, x2)
            x2 = sp.point

        coordinates2 = _tri_affine_coord(a, b, c, x2)
        x1_hfield = coordinates2[0] * a + coordinates2[1] * b + coordinates2[2] * c
        inside_top = coordinates2[0] > 0.0 and coordinates2[1] > 0.0 and coordinates2[2] > 0.0
        if not inside_top:
            p = c
            p = ek.where(coordinates2[1] > 0.0, b, p)
            p = ek.where(coordinates2[0] > 0.0, a, p)
            x1_hfield = x2 - ek.math.dot(x2 - p, n) * n
        diff = x1_hfield - x2
        x1 = x1_hfield
        dist = -ek.math.sqrt(ek.math.dot(diff, diff))

    return x1, x2, dist


@ek.func
def _epa_return_final_face(
    pt: Polytope,
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
    idx: int,
) -> tuple[Polytope, float, ek.vec3, ek.vec3, int]:
    if idx > -1 and not _is_face_invalidated(pt.face[idx]):
        final_status = pt.status
        x1, x2, dist = _epa_witness(pt, geom1, geom2, geomtype1, geomtype2, idx)
        pt.status = final_status
        return pt, dist, x1, x2, idx
    return pt, FLOAT_MAX, ek.vec3(), ek.vec3(), -1


@ek.func
def _epa(
    tolerance: float,
    epa_iterations: int,
    pt: Polytope,
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
    is_discrete: bool,
) -> tuple[Polytope, float, ek.vec3, ek.vec3, int]:
    upper = FLOAT_MAX
    upper2 = FLOAT_MAX
    idx = -1
    previous_idx = -1
    epsilon = ek.where(is_discrete, MJ_MINVAL, tolerance)
    nvalid = 0
    for i in range(pt.nface):
        if not _is_invalid_face(pt.face[i]):
            nvalid = nvalid + 1
    max_iterations = ek.math.min(epa_iterations, 1000)

    for iteration in range(max_iterations):
        previous_idx = idx
        idx = -1
        lower2 = FLOAT_MAX

        i = 0
        while i < pt.nface:
            if not _is_invalid_face(pt.face[i]) and pt.face_norm2[i] < lower2:
                idx = i
                lower2 = pt.face_norm2[i]
            i = i + 1

        if idx < 0:
            pt.status = EPA_STATUS_NO_VALID_FACE
            idx = previous_idx
            break
        if lower2 > upper2:
            idx = previous_idx
            break
        if lower2 <= 0.0:
            break

        lower = ek.math.sqrt(lower2)
        wi = pt.nvert
        if 2 * wi + 1 >= pt.vert.shape[0]:
            pt.status = EPA_STATUS_SCRATCH_OVERFLOW
            idx = -1
            break

        face_pr = pt.face_pr[idx]
        pt, i1, i2 = _epa_support(pt, wi, geom1, geom2, geomtype1, geomtype2, face_pr / lower)
        if pt.status != EPA_STATUS_OK:
            idx = -1
            break

        w = pt.vert[2 * wi] - pt.vert[2 * wi + 1]
        geom1.index = i1
        geom2.index = i2
        pt.nvert = pt.nvert + 1

        # dot product before normalizing for better precision
        upper_k = ek.math.dot(face_pr, w) / lower
        if upper_k < upper:
            upper = upper_k
            upper2 = upper * upper

        # A tight bound from another direction does not certify this witness.
        if upper_k - lower < epsilon:
            break

        if is_discrete:
            found_repeated = False
            i = 0
            while i < pt.nvert - 1:
                if pt.vert_index[2 * i] == pt.vert_index[2 * wi] and pt.vert_index[2 * i + 1] == pt.vert_index[2 * wi + 1]:
                    found_repeated = True
                    break
                i = i + 1
            if found_repeated:
                pt.status = EPA_STATUS_REPEATED_SUPPORT
                break

        nvalid = nvalid - 1
        pt.face[idx] = _delete_face(pt.face[idx])
        face = _get_face_verts(pt.face[idx])
        pt = _add_edge(pt, face[0], face[1])
        pt = _add_edge(pt, face[1], face[2])
        pt = _add_edge(pt, face[2], face[0])
        if pt.status == EPA_STATUS_HORIZON_OVERFLOW:
            idx = -1
            break

        i = 0
        while i < pt.nface:
            if _is_face_deleted(pt.face[i]):
                i = i + 1
                continue

            if ek.math.dot(pt.face_pr[i], w) - pt.face_norm2[i] > 1.0e-10:
                if not _is_invalid_face(pt.face[i]):
                    nvalid = nvalid - 1
                pt.face[i] = _delete_face(pt.face[i])
                face = _get_face_verts(pt.face[i])
                pt = _add_edge(pt, face[0], face[1])
                pt = _add_edge(pt, face[1], face[2])
                pt = _add_edge(pt, face[2], face[0])
                if pt.status == EPA_STATUS_HORIZON_OVERFLOW:
                    idx = -1
                    break
            i = i + 1

        if idx == -1:
            break

        i = 0
        while i < pt.nhorizon:
            edge = _get_edge(pt.horizon[i])
            pt, dist2 = _attach_face(pt, pt.nface, wi, edge[0], edge[1])
            if pt.status != EPA_STATUS_OK or dist2 == 0.0:
                if pt.status == EPA_STATUS_HORIZON_OVERFLOW or pt.status == EPA_STATUS_SCRATCH_OVERFLOW:
                    idx = -1
                elif dist2 == 0.0 and pt.status == EPA_STATUS_OK:
                    pt.status = EPA_STATUS_EXPANSION_FAILED
                break
            pt.nface = pt.nface + 1
            if dist2 >= lower2 and dist2 <= upper2 and not _is_invalid_face(pt.face[pt.nface - 1]):
                nvalid = nvalid + 1
            else:
                pt.face[pt.nface - 1] = _invalidate_face(pt.face[pt.nface - 1])
            i = i + 1

        if nvalid == 0:
            pt.status = EPA_STATUS_EXPANSION_FAILED
            break
        if idx == -1:
            break

        pt.nhorizon = 0

    pt, dist, x1, x2, idx = _epa_return_final_face(pt, geom1, geom2, geomtype1, geomtype2, idx)
    if idx > -1:
        return pt, dist, x1, x2, idx

    if pt.status == EPA_STATUS_OK:
        pt.status = EPA_STATUS_EXPANSION_FAILED
    return pt, FLOAT_MAX, ek.vec3(), ek.vec3(), -1


@ek.func
def _epa_phase_status(
    tolerance: float,
    epa_iterations: int,
    result: GJKResult,
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
    epa_vert: ek.array[ek.vec3],
    epa_vert_index: ek.array[ek.int32],
    epa_face: ek.array[ek.int32],
    epa_pr: ek.array[ek.vec3],
    epa_norm2: ek.array[ek.float32],
    epa_horizon: ek.array[ek.int32],
) -> tuple[float, int, ek.vec3, ek.vec3, int, int]:
    pt = Polytope()
    pt.status = EPA_STATUS_OK
    pt.nface = 0
    pt.nvert = 0
    pt.nhorizon = 0
    pt.vert = epa_vert
    pt.vert_index = epa_vert_index
    pt.face = epa_face
    pt.face_pr = epa_pr
    pt.face_norm2 = epa_norm2
    pt.horizon = epa_horizon

    if result.dim < 2 or result.dim == GJK_UNSUPPORTED_SUPPORT:
        pt.status = EPA_STATUS_UNSUPPORTED_DIM
        return FLOAT_MAX, 0, ek.vec3(), ek.vec3(), -1, pt.status

    if result.dim == 2:
        pt, fallback = _polytope2(pt, result, geom1, geom2, geomtype1, geomtype2)
        if pt.status == EPA_STATUS_FALLBACK_TO_DIM3:
            result = fallback
            pt.status = EPA_STATUS_OK

    if result.dim == 4:
        pt, fallback = _polytope4(pt, result)
        if pt.status == EPA_STATUS_FALLBACK_TO_DIM3:
            result = fallback
            pt.status = EPA_STATUS_OK

    if result.dim == 3:
        pt = _polytope3(pt, result, geom1, geom2, geomtype1, geomtype2)

    if pt.status != EPA_STATUS_OK:
        if pt.status == EPA_STATUS_BOUNDARY or pt.status == EPA_STATUS_DEGENERATE:
            return result.dist, 1, result.x1, result.x2, -1, pt.status
        return FLOAT_MAX, 0, ek.vec3(), ek.vec3(), -1, pt.status

    is_discrete = _discrete_geoms(geomtype1, geomtype2) and geom1.margin == 0.0 and geom2.margin == 0.0
    pt, dist, x1, x2, idx = _epa(tolerance, epa_iterations, pt, geom1, geom2, geomtype1, geomtype2, is_discrete)
    if idx == -1:
        return FLOAT_MAX, 0, ek.vec3(), ek.vec3(), -1, pt.status

    if geom1.margin != 0.0 or geom2.margin != 0.0:
        idx = -1
    if (geomtype1 != GeomType.BOX and geomtype1 != GeomType.MESH) or (
        geomtype2 != GeomType.BOX and geomtype2 != GeomType.MESH
    ):
        idx = -1
    return dist, 1, x1, x2, idx, pt.status


@ek.func
def epa_phase(
    tolerance: float,
    epa_iterations: int,
    result: GJKResult,
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
    vert: ek.array[ek.vec3],
    vert_index: ek.array[ek.int32],
    face: ek.array[ek.int32],
    face_pr: ek.array[ek.vec3],
    face_norm2: ek.array[ek.float32],
    horizon: ek.array[ek.int32],
) -> tuple[float, int, ek.vec3, ek.vec3, int]:
    dist, ncontact, x1, x2, idx, _status = _epa_phase_status(
        tolerance,
        epa_iterations,
        result,
        geom1,
        geom2,
        geomtype1,
        geomtype2,
        vert,
        vert_index,
        face,
        face_pr,
        face_norm2,
        horizon,
    )
    return dist, ncontact, x1, x2, idx


def _collision_epa_builder(
    geomtype1: int,
    geomtype2: int,
    epa_iterations: int,
    support_pair,
):
    """Build EPA helpers that reuse a pair-specialized support function."""

    static_geomtype1 = int(geomtype1)
    static_geomtype2 = int(geomtype2)
    static_epa_iterations = max(1, int(epa_iterations))
    geom1_is_hfield = static_geomtype1 == GeomType.HFIELD
    geom2_is_capsule_or_sphere = static_geomtype2 in (GeomType.CAPSULE, GeomType.SPHERE)
    static_feature_pair = static_geomtype1 in (GeomType.BOX, GeomType.MESH) and static_geomtype2 in (
        GeomType.BOX,
        GeomType.MESH,
    )
    static_box_box = static_geomtype1 == GeomType.BOX and static_geomtype2 == GeomType.BOX
    static_discrete = (
        static_geomtype1 in (GeomType.MESH, GeomType.BOX, GeomType.HFIELD)
        and static_geomtype2 in (GeomType.MESH, GeomType.BOX, GeomType.HFIELD)
    )

    @ek.func
    def epa_support_fixed(
        pt: Polytope,
        idx: int,
        geom1: Geom,
        geom2: Geom,
        direction: ek.vec3,
    ) -> tuple[Polytope, int, int]:
        vert_offset = 2 * idx
        if vert_offset + 1 >= pt.vert.shape[0] or vert_offset + 1 >= pt.vert_index.shape[0]:
            pt.status = EPA_STATUS_SCRATCH_OVERFLOW
            return pt, -1, -1

        sp1, sp2 = support_pair(geom1, geom2, direction)
        if _support_is_unsupported(sp1):
            pt.status = EPA_STATUS_UNSUPPORTED_SUPPORT
            return pt, sp1.cached_index, -1
        if _support_is_unsupported(sp2):
            pt.status = EPA_STATUS_UNSUPPORTED_SUPPORT
            return pt, sp1.cached_index, sp2.cached_index

        pt.vert[vert_offset] = sp1.point
        pt.vert_index[vert_offset] = sp1.vertex_index
        pt.vert[vert_offset + 1] = sp2.point
        pt.vert_index[vert_offset + 1] = sp2.vertex_index
        return pt, sp1.cached_index, sp2.cached_index

    @ek.func
    def polytope2_fixed(
        pt: Polytope,
        result: GJKResult,
        geom1: Geom,
        geom2: Geom,
    ) -> tuple[Polytope, GJKResult]:
        fallback = GJKResult()
        if (
            pt.vert.shape[0] < 10
            or pt.vert_index.shape[0] < 10
            or pt.face.shape[0] < 6
            or pt.face_pr.shape[0] < 6
            or pt.face_norm2.shape[0] < 6
        ):
            pt.status = EPA_STATUS_SCRATCH_OVERFLOW
            return pt, fallback

        pt.status = EPA_STATUS_OK
        pt.nvert = 0
        pt.nface = 0
        pt.nhorizon = 0
        pt.center = 0.5 * (_mat43_get_row(result.simplex, 0) + _mat43_get_row(result.simplex, 1))
        diff = _mat43_get_row(result.simplex, 1) - _mat43_get_row(result.simplex, 0)

        value = FLOAT_MAX
        index = 0
        i = 0
        while i < 3:
            abs_diff = ek.math.abs(diff[i])
            if abs_diff < value:
                value = abs_diff
                index = i
            i = i + 1

        e = ek.vec3(1.0, 0.0, 0.0)
        if index == 1:
            e = ek.vec3(0.0, 1.0, 0.0)
        elif index == 2:
            e = ek.vec3(0.0, 0.0, 1.0)

        d1 = ek.math.cross(e, diff)
        d1_norm = ek.math.sqrt(ek.math.dot(d1, d1))
        if d1_norm < MJ_MINVAL:
            pt.status = EPA_STATUS_DEGENERATE
            return pt, fallback

        r = _rotmat(diff)
        d1 = d1 / d1_norm
        d2 = _support_rotate(r, d1)
        d3 = _support_rotate(r, d2)

        pt.vert[0] = _mat43_get_row(result.simplex1, 0)
        pt.vert[1] = _mat43_get_row(result.simplex2, 0)
        pt.vert[2] = _mat43_get_row(result.simplex1, 1)
        pt.vert[3] = _mat43_get_row(result.simplex2, 1)
        pt.vert_index[0] = result.simplex_index1[0]
        pt.vert_index[1] = result.simplex_index2[0]
        pt.vert_index[2] = result.simplex_index1[1]
        pt.vert_index[3] = result.simplex_index2[1]

        pt, _, _ = epa_support_fixed(pt, 2, geom1, geom2, d1)
        if pt.status != EPA_STATUS_OK:
            return pt, fallback
        pt, _, _ = epa_support_fixed(pt, 3, geom1, geom2, d2)
        if pt.status != EPA_STATUS_OK:
            return pt, fallback
        pt, _, _ = epa_support_fixed(pt, 4, geom1, geom2, d3)
        if pt.status != EPA_STATUS_OK:
            return pt, fallback

        pt, norm2 = _attach_face(pt, 0, 0, 2, 3)
        if pt.status != EPA_STATUS_OK:
            return pt, fallback
        if norm2 < MIN_DIST2:
            pt.status = EPA_STATUS_FALLBACK_TO_DIM3
            return pt, _replace_simplex3(pt, 0, 2, 3)
        pt, norm2 = _attach_face(pt, 1, 0, 4, 2)
        if pt.status != EPA_STATUS_OK:
            return pt, fallback
        if norm2 < MIN_DIST2:
            pt.status = EPA_STATUS_FALLBACK_TO_DIM3
            return pt, _replace_simplex3(pt, 0, 4, 2)
        pt, norm2 = _attach_face(pt, 2, 0, 3, 4)
        if pt.status != EPA_STATUS_OK:
            return pt, fallback
        if norm2 < MIN_DIST2:
            pt.status = EPA_STATUS_FALLBACK_TO_DIM3
            return pt, _replace_simplex3(pt, 0, 3, 4)
        pt, norm2 = _attach_face(pt, 3, 1, 3, 2)
        if pt.status != EPA_STATUS_OK:
            return pt, fallback
        if norm2 < MIN_DIST2:
            pt.status = EPA_STATUS_FALLBACK_TO_DIM3
            return pt, _replace_simplex3(pt, 1, 3, 2)
        pt, norm2 = _attach_face(pt, 4, 1, 2, 4)
        if pt.status != EPA_STATUS_OK:
            return pt, fallback
        if norm2 < MIN_DIST2:
            pt.status = EPA_STATUS_FALLBACK_TO_DIM3
            return pt, _replace_simplex3(pt, 1, 2, 4)
        pt, norm2 = _attach_face(pt, 5, 1, 4, 3)
        if pt.status != EPA_STATUS_OK:
            return pt, fallback
        if norm2 < MIN_DIST2:
            pt.status = EPA_STATUS_FALLBACK_TO_DIM3
            return pt, _replace_simplex3(pt, 1, 4, 3)

        v2 = pt.vert[4] - pt.vert[5]
        v3 = pt.vert[6] - pt.vert[7]
        v4 = pt.vert[8] - pt.vert[9]
        ray = _ray_triangle(
            _mat43_get_row(result.simplex, 0),
            _mat43_get_row(result.simplex, 1),
            v2,
            v3,
            v4,
        )
        if ray == 0:
            pt.status = EPA_STATUS_BOUNDARY
            return pt, fallback
        pt.nvert = 5
        pt.nface = 6
        pt.status = EPA_STATUS_OK
        return pt, fallback

    @ek.func
    def polytope3_fixed(
        pt: Polytope,
        result: GJKResult,
        geom1: Geom,
        geom2: Geom,
    ) -> Polytope:
        if (
            pt.vert.shape[0] < 10
            or pt.vert_index.shape[0] < 10
            or pt.face.shape[0] < 6
            or pt.face_pr.shape[0] < 6
            or pt.face_norm2.shape[0] < 6
        ):
            pt.status = EPA_STATUS_SCRATCH_OVERFLOW
            return pt

        pt.status = EPA_STATUS_OK
        pt.nvert = 0
        pt.nface = 0
        pt.nhorizon = 0
        s0 = _mat43_get_row(result.simplex, 0)
        s1 = _mat43_get_row(result.simplex, 1)
        s2 = _mat43_get_row(result.simplex, 2)
        pt.center = (s0 + s1 + s2) * (1.0 / 3.0)
        n = ek.math.cross(s1 - s0, s2 - s0)
        if ek.math.sqrt(ek.math.dot(n, n)) < MJ_MINVAL:
            pt.status = EPA_STATUS_DEGENERATE
            return pt

        pt.vert[0] = _mat43_get_row(result.simplex1, 0)
        pt.vert[1] = _mat43_get_row(result.simplex2, 0)
        pt.vert[2] = _mat43_get_row(result.simplex1, 1)
        pt.vert[3] = _mat43_get_row(result.simplex2, 1)
        pt.vert[4] = _mat43_get_row(result.simplex1, 2)
        pt.vert[5] = _mat43_get_row(result.simplex2, 2)
        pt.vert_index[0] = result.simplex_index1[0]
        pt.vert_index[1] = result.simplex_index2[0]
        pt.vert_index[2] = result.simplex_index1[1]
        pt.vert_index[3] = result.simplex_index2[1]
        pt.vert_index[4] = result.simplex_index1[2]
        pt.vert_index[5] = result.simplex_index2[2]

        pt, _, _ = epa_support_fixed(pt, 3, geom1, geom2, -n)
        if pt.status != EPA_STATUS_OK:
            return pt
        pt, _, _ = epa_support_fixed(pt, 4, geom1, geom2, n)
        if pt.status != EPA_STATUS_OK:
            return pt

        v4 = pt.vert[6] - pt.vert[7]
        v5 = pt.vert[8] - pt.vert[9]
        if _tri_point_intersect(s0, s1, s2, v4) or _tri_point_intersect(s0, s1, s2, v5):
            pt.status = EPA_STATUS_DEGENERATE
            return pt
        # A short distance to an initial face does not imply a degenerate
        # polytope. When containment is proven, use the tetrahedron guard.
        enclosed = _test_tetra(s0, s1, s2, v4) or _test_tetra(s0, s1, s2, v5)
        min_face_dist2 = ek.where(enclosed, MIN_DIST4, MIN_DIST3)
        if result.dist > 1.0e-5 and not enclosed:
            pt.status = EPA_STATUS_DEGENERATE
            return pt

        pt, norm2 = _attach_face(pt, 0, 4, 0, 1)
        if pt.status != EPA_STATUS_OK or norm2 < min_face_dist2:
            pt.status = ek.where(pt.status == EPA_STATUS_OK, EPA_STATUS_DEGENERATE, pt.status)
            return pt
        pt, norm2 = _attach_face(pt, 1, 4, 2, 0)
        if pt.status != EPA_STATUS_OK or norm2 < min_face_dist2:
            pt.status = ek.where(pt.status == EPA_STATUS_OK, EPA_STATUS_DEGENERATE, pt.status)
            return pt
        pt, norm2 = _attach_face(pt, 2, 4, 1, 2)
        if pt.status != EPA_STATUS_OK or norm2 < min_face_dist2:
            pt.status = ek.where(pt.status == EPA_STATUS_OK, EPA_STATUS_DEGENERATE, pt.status)
            return pt
        pt, norm2 = _attach_face(pt, 3, 3, 1, 0)
        if pt.status != EPA_STATUS_OK or norm2 < min_face_dist2:
            pt.status = ek.where(pt.status == EPA_STATUS_OK, EPA_STATUS_DEGENERATE, pt.status)
            return pt
        pt, norm2 = _attach_face(pt, 4, 3, 0, 2)
        if pt.status != EPA_STATUS_OK or norm2 < min_face_dist2:
            pt.status = ek.where(pt.status == EPA_STATUS_OK, EPA_STATUS_DEGENERATE, pt.status)
            return pt
        pt, norm2 = _attach_face(pt, 5, 3, 2, 1)
        if pt.status != EPA_STATUS_OK or norm2 < min_face_dist2:
            pt.status = ek.where(pt.status == EPA_STATUS_OK, EPA_STATUS_DEGENERATE, pt.status)
            return pt
        pt.nvert = 5
        pt.nface = 6
        pt.status = EPA_STATUS_OK
        return pt

    @ek.func
    def epa_witness_fixed(
        pt: Polytope,
        geom1: Geom,
        geom2: Geom,
        face_idx: int,
    ) -> tuple[ek.vec3, ek.vec3, float]:
        face = _get_face_verts(pt.face[face_idx])
        v1 = pt.vert[2 * face[0]] - pt.vert[2 * face[0] + 1]
        v2 = pt.vert[2 * face[1]] - pt.vert[2 * face[1] + 1]
        v3 = pt.vert[2 * face[2]] - pt.vert[2 * face[2] + 1]
        coordinates = _tri_affine_coord(v1, v2, v3, pt.face_pr[face_idx])
        l1 = coordinates[0]
        l2 = coordinates[1]
        l3 = coordinates[2]
        x2 = pt.vert[2 * face[0] + 1] * l1
        x2 = x2 + pt.vert[2 * face[1] + 1] * l2
        x2 = x2 + pt.vert[2 * face[2] + 1] * l3
        x1 = pt.vert[2 * face[0]] * l1
        x1 = x1 + pt.vert[2 * face[1]] * l2
        x1 = x1 + pt.vert[2 * face[2]] * l3
        dist = -ek.math.sqrt(pt.face_norm2[face_idx])

        i1 = pt.vert_index[2 * face[0]]
        i2 = pt.vert_index[2 * face[1]]
        i3 = pt.vert_index[2 * face[2]]
        if ek.static(geom1_is_hfield):
            if i1 != i2 or i1 != i3:
                n = ek.vec3(0.0, 0.0, 1.0)
                a = ek.vec3(geom1.hfprism[3, 0], geom1.hfprism[3, 1], geom1.hfprism[3, 2])
                b = ek.vec3(geom1.hfprism[4, 0], geom1.hfprism[4, 1], geom1.hfprism[4, 2])
                c = ek.vec3(geom1.hfprism[5, 0], geom1.hfprism[5, 1], geom1.hfprism[5, 2])
                if ek.static(geom2_is_capsule_or_sphere):
                    radius = geom2.size[0]
                    margin = geom2.margin
                    geom2.margin = 0.0
                    geom2.size = ek.vec3(0.0, geom2.size[1], geom2.size[2])
                    _, support2 = support_pair(geom1, geom2, -x2)
                    x2 = support2.point - (0.5 * margin + radius) * n
                    geom2.size = ek.vec3(radius, geom2.size[1], geom2.size[2])
                    geom2.margin = margin
                else:
                    x2 = ek.math.normalize(x2)
                    _, support2 = support_pair(geom1, geom2, -x2)
                    x2 = support2.point
                coordinates2 = _tri_affine_coord(a, b, c, x2)
                x1_hfield = coordinates2[0] * a + coordinates2[1] * b + coordinates2[2] * c
                inside_top = coordinates2[0] > 0.0 and coordinates2[1] > 0.0 and coordinates2[2] > 0.0
                if not inside_top:
                    p = c
                    p = ek.where(coordinates2[1] > 0.0, b, p)
                    p = ek.where(coordinates2[0] > 0.0, a, p)
                    x1_hfield = x2 - ek.math.dot(x2 - p, n) * n
                diff = x1_hfield - x2
                x1 = x1_hfield
                dist = -ek.math.sqrt(ek.math.dot(diff, diff))
        return x1, x2, dist

    @ek.func
    def epa_return_final_face_fixed(
        pt: Polytope,
        geom1: Geom,
        geom2: Geom,
        idx: int,
    ) -> tuple[Polytope, float, ek.vec3, ek.vec3, int]:
        if idx > -1 and not _is_face_invalidated(pt.face[idx]):
            final_status = pt.status
            x1, x2, dist = epa_witness_fixed(pt, geom1, geom2, idx)
            pt.status = final_status
            return pt, dist, x1, x2, idx
        return pt, FLOAT_MAX, ek.vec3(), ek.vec3(), -1

    @ek.func
    def epa_fixed(
        tolerance: float,
        pt: Polytope,
        geom1: Geom,
        geom2: Geom,
        is_discrete: bool,
    ) -> tuple[Polytope, float, ek.vec3, ek.vec3, int]:
        upper = FLOAT_MAX
        upper2 = FLOAT_MAX
        idx = -1
        previous_idx = -1
        epsilon = ek.where(is_discrete, MJ_MINVAL, tolerance)
        nvalid = 0
        for i in range(pt.nface):
            if not _is_invalid_face(pt.face[i]):
                nvalid = nvalid + 1
        for iteration in range(static_epa_iterations):
            previous_idx = idx
            idx = -1
            lower2 = FLOAT_MAX
            i = 0
            while i < pt.nface:
                if not _is_invalid_face(pt.face[i]) and pt.face_norm2[i] < lower2:
                    idx = i
                    lower2 = pt.face_norm2[i]
                i = i + 1
            if idx < 0:
                pt.status = EPA_STATUS_NO_VALID_FACE
                idx = previous_idx
                break
            if lower2 > upper2:
                idx = previous_idx
                break
            if lower2 <= 0.0:
                break

            lower = ek.math.sqrt(lower2)
            wi = pt.nvert
            if 2 * wi + 1 >= pt.vert.shape[0]:
                pt.status = EPA_STATUS_SCRATCH_OVERFLOW
                idx = -1
                break
            face_pr = pt.face_pr[idx]
            pt, i1, i2 = epa_support_fixed(pt, wi, geom1, geom2, face_pr / lower)
            if pt.status != EPA_STATUS_OK:
                idx = -1
                break
            w = pt.vert[2 * wi] - pt.vert[2 * wi + 1]
            geom1.index = i1
            geom2.index = i2
            pt.nvert = pt.nvert + 1
            upper_k = ek.math.dot(face_pr, w) / lower
            if upper_k < upper:
                upper = upper_k
                upper2 = upper * upper
            # A tight bound from another direction does not certify this witness.
            if upper_k - lower < epsilon:
                break

            if is_discrete:
                found_repeated = False
                i = 0
                while i < pt.nvert - 1:
                    if pt.vert_index[2 * i] == pt.vert_index[2 * wi] and pt.vert_index[2 * i + 1] == pt.vert_index[2 * wi + 1]:
                        found_repeated = True
                        break
                    i = i + 1
                if found_repeated:
                    pt.status = EPA_STATUS_REPEATED_SUPPORT
                    break

            nvalid = nvalid - 1
            pt.face[idx] = _delete_face(pt.face[idx])
            face = _get_face_verts(pt.face[idx])
            pt = _add_edge(pt, face[0], face[1])
            pt = _add_edge(pt, face[1], face[2])
            pt = _add_edge(pt, face[2], face[0])
            if pt.status == EPA_STATUS_HORIZON_OVERFLOW:
                idx = -1
                break

            i = 0
            while i < pt.nface:
                if _is_face_deleted(pt.face[i]):
                    i = i + 1
                    continue
                if ek.math.dot(pt.face_pr[i], w) - pt.face_norm2[i] > 1.0e-10:
                    if not _is_invalid_face(pt.face[i]):
                        nvalid = nvalid - 1
                    pt.face[i] = _delete_face(pt.face[i])
                    face = _get_face_verts(pt.face[i])
                    pt = _add_edge(pt, face[0], face[1])
                    pt = _add_edge(pt, face[1], face[2])
                    pt = _add_edge(pt, face[2], face[0])
                    if pt.status == EPA_STATUS_HORIZON_OVERFLOW:
                        idx = -1
                        break
                i = i + 1
            if idx == -1:
                break

            i = 0
            while i < pt.nhorizon:
                edge = _get_edge(pt.horizon[i])
                pt, dist2 = _attach_face(pt, pt.nface, wi, edge[0], edge[1])
                if pt.status != EPA_STATUS_OK or dist2 == 0.0:
                    if pt.status == EPA_STATUS_HORIZON_OVERFLOW or pt.status == EPA_STATUS_SCRATCH_OVERFLOW:
                        idx = -1
                    elif dist2 == 0.0 and pt.status == EPA_STATUS_OK:
                        pt.status = EPA_STATUS_EXPANSION_FAILED
                    break
                pt.nface = pt.nface + 1
                if dist2 >= lower2 and dist2 <= upper2 and not _is_invalid_face(pt.face[pt.nface - 1]):
                    nvalid = nvalid + 1
                else:
                    pt.face[pt.nface - 1] = _invalidate_face(pt.face[pt.nface - 1])
                i = i + 1
            if nvalid == 0:
                pt.status = EPA_STATUS_EXPANSION_FAILED
                break
            if idx == -1:
                break
            pt.nhorizon = 0

        pt, dist, x1, x2, idx = epa_return_final_face_fixed(pt, geom1, geom2, idx)
        if idx > -1:
            return pt, dist, x1, x2, idx
        if pt.status == EPA_STATUS_OK:
            pt.status = EPA_STATUS_EXPANSION_FAILED
        return pt, FLOAT_MAX, ek.vec3(), ek.vec3(), -1

    @ek.func
    def epa_phase_status_fixed(
        tolerance: float,
        result: GJKResult,
        geom1: Geom,
        geom2: Geom,
        epa_vert: ek.array[ek.vec3],
        epa_vert_index: ek.array[ek.int32],
        epa_face: ek.array[ek.int32],
        epa_pr: ek.array[ek.vec3],
        epa_norm2: ek.array[ek.float32],
        epa_horizon: ek.array[ek.int32],
    ) -> tuple[float, int, ek.vec3, ek.vec3, int, int]:
        pt = Polytope()
        pt.status = EPA_STATUS_OK
        pt.nface = 0
        pt.nvert = 0
        pt.nhorizon = 0
        pt.vert = epa_vert
        pt.vert_index = epa_vert_index
        pt.face = epa_face
        pt.face_pr = epa_pr
        pt.face_norm2 = epa_norm2
        pt.horizon = epa_horizon

        if result.dim < 2 or result.dim == GJK_UNSUPPORTED_SUPPORT:
            pt.status = EPA_STATUS_UNSUPPORTED_DIM
            return FLOAT_MAX, 0, ek.vec3(), ek.vec3(), -1, pt.status
        if result.dim == 2:
            pt, fallback = polytope2_fixed(pt, result, geom1, geom2)
            if pt.status == EPA_STATUS_FALLBACK_TO_DIM3:
                result = fallback
                pt.status = EPA_STATUS_OK
        if result.dim == 4:
            pt, fallback = _polytope4(pt, result)
            if pt.status == EPA_STATUS_FALLBACK_TO_DIM3:
                result = fallback
                pt.status = EPA_STATUS_OK
        if result.dim == 3:
            pt = polytope3_fixed(pt, result, geom1, geom2)
        if pt.status != EPA_STATUS_OK:
            if pt.status == EPA_STATUS_BOUNDARY or pt.status == EPA_STATUS_DEGENERATE:
                return result.dist, 1, result.x1, result.x2, -1, pt.status
            return FLOAT_MAX, 0, ek.vec3(), ek.vec3(), -1, pt.status

        if ek.static(static_discrete):
            is_discrete = geom1.margin == 0.0 and geom2.margin == 0.0
        else:
            is_discrete = False
        pt, dist, x1, x2, idx = epa_fixed(tolerance, pt, geom1, geom2, is_discrete)
        if idx == -1:
            return FLOAT_MAX, 0, ek.vec3(), ek.vec3(), -1, pt.status
        if geom1.margin != 0.0 or geom2.margin != 0.0:
            idx = -1
        if not ek.static(static_feature_pair):
            idx = -1
        return dist, 1, x1, x2, idx, pt.status

    @ek.func
    def epa_phase_fixed(
        tolerance: float,
        result: GJKResult,
        geom1: Geom,
        geom2: Geom,
        epa_vert: ek.array[ek.vec3],
        epa_vert_index: ek.array[ek.int32],
        epa_face: ek.array[ek.int32],
        epa_pr: ek.array[ek.vec3],
        epa_norm2: ek.array[ek.float32],
        epa_horizon: ek.array[ek.int32],
    ) -> tuple[float, int, ek.vec3, ek.vec3, int]:
        dist, ncontact, x1, x2, idx, _status = epa_phase_status_fixed(
            tolerance,
            result,
            geom1,
            geom2,
            epa_vert,
            epa_vert_index,
            epa_face,
            epa_pr,
            epa_norm2,
            epa_horizon,
        )
        return dist, ncontact, x1, x2, idx

    return epa_phase_fixed


@ek.func
def _gjk_tune_dir(x_k: ek.vec3, x_norm: float, simplex: mat43, n: int, is_discrete: bool) -> ek.vec3:
    """Tune the support direction for discrete geoms when it is noisy."""
    dir_neg = x_k / x_norm
    if is_discrete:
        if x_norm < 1e-4:
            if n == 2:
                edge = _mat43_get_row(simplex, 1) - _mat43_get_row(simplex, 0)
                edge_norm2 = ek.math.dot(edge, edge)
                if edge_norm2 > MJ_MINVAL * MJ_MINVAL:
                    proj = ek.math.dot(dir_neg, edge) / edge_norm2
                    dir_neg = dir_neg - proj * edge
                    dir_norm = ek.math.sqrt(ek.math.dot(dir_neg, dir_neg))
                    if dir_norm > MJ_MINVAL:
                        dir_neg = dir_neg / dir_norm
            elif n == 3:
                e1 = _mat43_get_row(simplex, 1) - _mat43_get_row(simplex, 0)
                e2 = _mat43_get_row(simplex, 2) - _mat43_get_row(simplex, 0)
                normal = ek.math.cross(e1, e2)
                normal_norm = ek.math.sqrt(ek.math.dot(normal, normal))
                if normal_norm > MJ_MINVAL:
                    sign = 1.0
                    if ek.math.dot(dir_neg, normal) < 0.0:
                        sign = -1.0
                    dir_neg = sign * normal / normal_norm
    return dir_neg


@ek.func
def _gjk_support(
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
    x_k: ek.vec3,
    x_norm: float,
    simplex: mat43,
    n: int,
    is_discrete: bool,
) -> tuple[SupportPoint, SupportPoint]:
    dir_neg = _gjk_tune_dir(x_k, x_norm, simplex, n, is_discrete)
    sp1 = support(geom1, geomtype1, -dir_neg)
    sp2 = support(geom2, geomtype2, dir_neg)
    return sp1, sp2


@ek.func
def gjk(
    tolerance: float,
    gjk_iterations: int,
    geom1: Geom,
    geom2: Geom,
    x1_0: ek.vec3,
    x2_0: ek.vec3,
    geomtype1: int,
    geomtype2: int,
    cutoff: float,
    is_discrete: bool,
) -> GJKResult:
    simplex = mat43()
    simplex1 = mat43()
    simplex2 = mat43()
    simplex_index1 = ek.vec4i(-1, -1, -1, -1)
    simplex_index2 = ek.vec4i(-1, -1, -1, -1)
    n = 0
    coordinates = ek.vec4(1.0, 0.0, 0.0, 0.0)
    epsilon = ek.where(is_discrete, 0.0, 0.5 * tolerance * tolerance)
    min_norm = ek.where(is_discrete, MJ_MINVAL, tolerance)
    x_k = x1_0 - x2_0
    xnorm = ek.math.sqrt(ek.math.dot(x_k, x_k))
    xnorm_prev = 0.0

    for iteration in range(gjk_iterations):
        if xnorm < ek.where(n == 3, MJ_MINVAL, min_norm) or ek.math.abs(xnorm_prev - xnorm) < MJ_MINVAL:
            break

        sp1, sp2 = _gjk_support(geom1, geom2, geomtype1, geomtype2, x_k, xnorm, simplex, n, is_discrete)
        if _support_is_unsupported(sp1) or _support_is_unsupported(sp2):
            return _gjk_unsupported_result()
        simplex1 = _mat43_set_row(simplex1, n, sp1.point)
        geom1.index = sp1.cached_index
        simplex_index1[n] = sp1.vertex_index
        simplex2 = _mat43_set_row(simplex2, n, sp2.point)
        geom2.index = sp2.cached_index
        simplex_index2[n] = sp2.vertex_index
        simplex = _mat43_set_row(simplex, n, _mat43_get_row(simplex1, n) - _mat43_get_row(simplex2, n))
        simplex_n = _mat43_get_row(simplex, n)

        if ek.math.dot(x_k, x_k - simplex_n) < epsilon:
            break

        lower = ek.math.dot(x_k, simplex_n)
        if cutoff == 0.0:
            if lower > 0.0:
                return _gjk_cutoff_result(x1_0, x2_0, geom1.index, geom2.index)
        elif cutoff < FLOAT_MAX:
            if lower > 0.0 and lower >= cutoff * xnorm:
                return _gjk_cutoff_result(x1_0, x2_0, geom1.index, geom2.index)

        coordinates = _subdistance(n + 1, simplex)
        n_next = 0
        i = 0
        while i < 4:
            if coordinates[i] != 0.0:
                simplex = _mat43_set_row(simplex, n_next, _mat43_get_row(simplex, i))
                simplex1 = _mat43_set_row(simplex1, n_next, _mat43_get_row(simplex1, i))
                simplex2 = _mat43_set_row(simplex2, n_next, _mat43_get_row(simplex2, i))
                simplex_index1[n_next] = simplex_index1[i]
                simplex_index2[n_next] = simplex_index2[i]
                coordinates[n_next] = coordinates[i]
                n_next = n_next + 1
            i = i + 1
        n = n_next

        if n < 1:
            break

        x_k = _linear_combine(n, coordinates, simplex)
        # A face-interior minimum is the origin's orthogonal projection.
        # Summing three long vectors loses its direction at shallow contact,
        # which can send a smooth support query to the wrong end of a face.
        if n == 3 and not is_discrete:
            projection, degenerate = _project_origin_plane(
                _mat43_get_row(simplex, 0), _mat43_get_row(simplex, 1), _mat43_get_row(simplex, 2)
            )
            if degenerate == 0:
                x_k = projection
        xnorm_prev = xnorm
        xnorm = ek.math.sqrt(ek.math.dot(x_k, x_k))

        if n == 4:
            break

    result = GJKResult()
    result.separated = 0
    if n == 0:
        result.x1 = x1_0
        result.x2 = x2_0
    else:
        result.x1 = _linear_combine(n, coordinates, simplex1)
        result.x2 = _linear_combine(n, coordinates, simplex2)

    if xnorm > 0.0:
        sep_dir = x_k / xnorm
        sep_sp1 = support(geom1, geomtype1, -sep_dir)
        sep_sp2 = support(geom2, geomtype2, sep_dir)
        if ek.math.dot(x_k, sep_sp1.point - sep_sp2.point) > 0.0:
            result.separated = 1

    if n == 4 and result.separated == 0:
        result.dist = 0.0
    else:
        result.dist = xnorm

    result.dim = n
    result.simplex = simplex
    result.simplex1 = simplex1
    result.simplex2 = simplex2
    result.simplex_index1 = simplex_index1
    result.simplex_index2 = simplex_index2
    result.index1 = geom1.index
    result.index2 = geom2.index
    return result


@ek.func
def _inflate(
    result: GJKResult,
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
    margin1: float,
    margin2: float,
) -> tuple[float, ek.vec3, ek.vec3]:
    dist = result.dist
    x1 = result.x1
    x2 = result.x2

    if geomtype1 == GeomType.HFIELD:
        vertex0 = result.simplex_index1[0]
        is_side = False
        for i in range(result.dim):
            if result.simplex_index1[i] != vertex0:
                is_side = True
                break

        if is_side:
            normal = ek.vec3(0.0, 0.0, 1.0)
            support_point = support(geom2, geomtype2, x2)
            x2 = support_point.point - margin2 * normal
            a = ek.vec3(geom1.hfprism[3, 0], geom1.hfprism[3, 1], geom1.hfprism[3, 2])
            b = ek.vec3(geom1.hfprism[4, 0], geom1.hfprism[4, 1], geom1.hfprism[4, 2])
            c = ek.vec3(geom1.hfprism[5, 0], geom1.hfprism[5, 1], geom1.hfprism[5, 2])
            coordinates = _tri_affine_coord(a, b, c, x2)
            if coordinates[0] > 0.0 and coordinates[1] > 0.0 and coordinates[2] > 0.0:
                x1 = coordinates[0] * a + coordinates[1] * b + coordinates[2] * c
            else:
                point = c
                point = ek.where(coordinates[1] > 0.0, b, point)
                point = ek.where(coordinates[0] > 0.0, a, point)
                x1 = x2 - ek.math.dot(x2 - point, normal) * normal
            dist = -ek.math.sqrt(ek.math.dot(x1 - x2, x1 - x2))
            return dist, x1, x2

    n = ek.math.normalize(x2 - x1)

    if margin1 > 0.0:
        x1 = x1 + margin1 * n
    if margin2 > 0.0:
        x2 = x2 - margin2 * n
    dist = dist - margin1 - margin2
    return dist, x1, x2


@ek.func
def gjk_phase(
    tolerance: float,
    cutoff: float,
    gjk_iterations: int,
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
    x_1: ek.vec3,
    x_2: ek.vec3,
) -> tuple[bool, float, int, ek.vec3, ek.vec3, GJKResult, Geom, Geom]:
    orig_margin1 = geom1.margin
    orig_margin2 = geom2.margin
    orig_size1 = geom1.size
    orig_size2 = geom2.size
    full_margin1 = 0.0
    full_margin2 = 0.0
    size1 = 0.0
    size2 = 0.0
    empty = GJKResult()
    is_discrete = _discrete_geoms(geomtype1, geomtype2) and geom1.margin == 0.0 and geom2.margin == 0.0

    if geomtype1 == GeomType.SPHERE or geomtype1 == GeomType.CAPSULE:
        size1 = geom1.size[0]
        full_margin1 = size1 + 0.5 * geom1.margin
        geom1.margin = 0.0
        geom1.size = ek.vec3(0.0, geom1.size[1], geom1.size[2])

    if geomtype2 == GeomType.SPHERE or geomtype2 == GeomType.CAPSULE:
        size2 = geom2.size[0]
        full_margin2 = size2 + 0.5 * geom2.margin
        geom2.margin = 0.0
        geom2.size = ek.vec3(0.0, geom2.size[1], geom2.size[2])

    if size1 + size2 > 0.0:
        cutoff = cutoff + full_margin1 + full_margin2
        result = gjk(tolerance, gjk_iterations, geom1, geom2, x_1, x_2, geomtype1, geomtype2, cutoff, is_discrete)
        geom1.index = result.index1
        geom2.index = result.index2
        if result.dim == GJK_UNSUPPORTED_SUPPORT:
            return False, result.dist, 0, result.x1, result.x2, result, geom1, geom2

        if result.dist > tolerance:
            if result.dist == FLOAT_MAX:
                return False, result.dist, 1, result.x1, result.x2, empty, geom1, geom2
            # Keep the shallow-contact inflation path enabled for hfields too;
            # Warp uses it to retain valid contacts near a prism boundary.
            dist, x1, x2 = _inflate(result, geom1, geom2, geomtype1, geomtype2, full_margin1, full_margin2)
            return False, dist, 1, x1, x2, empty, geom1, geom2

        geom1.margin = orig_margin1
        geom1.size = orig_size1
        geom2.margin = orig_margin2
        geom2.size = orig_size2
        cutoff = cutoff - full_margin1 - full_margin2

    result = gjk(tolerance, gjk_iterations, geom1, geom2, x_1, x_2, geomtype1, geomtype2, cutoff, is_discrete)
    geom1.index = result.index1
    geom2.index = result.index2
    if result.dim == GJK_UNSUPPORTED_SUPPORT:
        return False, result.dist, 0, result.x1, result.x2, result, geom1, geom2

    if result.dist > tolerance or result.dim < 2 or result.separated != 0:
        return False, result.dist, 1, result.x1, result.x2, empty, geom1, geom2

    return True, result.dist, 1, result.x1, result.x2, result, geom1, geom2


def _collision_gjk_builder(geomtype1: int, geomtype2: int, gjk_iterations: int):
    """Build GJK and its phase with geometry types removed from the ABI."""

    support_pair = _support_pair_builder(geomtype1, geomtype2)
    static_geomtype1 = int(geomtype1)
    static_geomtype2 = int(geomtype2)
    static_gjk_iterations = max(1, int(gjk_iterations))
    geom1_has_radius = static_geomtype1 == GeomType.SPHERE or static_geomtype1 == GeomType.CAPSULE
    geom2_has_radius = static_geomtype2 == GeomType.SPHERE or static_geomtype2 == GeomType.CAPSULE
    static_discrete = (
        static_geomtype1 in (GeomType.MESH, GeomType.BOX, GeomType.HFIELD)
        and static_geomtype2 in (GeomType.MESH, GeomType.BOX, GeomType.HFIELD)
    )
    static_has_hfield = static_geomtype1 == GeomType.HFIELD or static_geomtype2 == GeomType.HFIELD

    @ek.func
    def gjk_fixed(
        tolerance: float,
        geom1: Geom,
        geom2: Geom,
        x1_0: ek.vec3,
        x2_0: ek.vec3,
        cutoff: float,
        is_discrete: bool,
    ) -> GJKResult:
        simplex = mat43()
        simplex1 = mat43()
        simplex2 = mat43()
        simplex_index1 = ek.vec4i(-1, -1, -1, -1)
        simplex_index2 = ek.vec4i(-1, -1, -1, -1)
        n = 0
        coordinates = ek.vec4(1.0, 0.0, 0.0, 0.0)
        epsilon = ek.where(is_discrete, 0.0, 0.5 * tolerance * tolerance)
        min_norm = ek.where(is_discrete, MJ_MINVAL, tolerance)
        x_k = x1_0 - x2_0
        xnorm = ek.math.sqrt(ek.math.dot(x_k, x_k))
        xnorm_prev = 0.0

        for iteration in range(static_gjk_iterations):
            if xnorm < ek.where(n == 3, MJ_MINVAL, min_norm) or ek.math.abs(xnorm_prev - xnorm) < MJ_MINVAL:
                break

            dir_neg = _gjk_tune_dir(x_k, xnorm, simplex, n, is_discrete)
            sp1, sp2 = support_pair(geom1, geom2, -dir_neg)
            if _support_is_unsupported(sp1) or _support_is_unsupported(sp2):
                return _gjk_unsupported_result()
            simplex1 = _mat43_set_row(simplex1, n, sp1.point)
            geom1.index = sp1.cached_index
            simplex_index1[n] = sp1.vertex_index
            simplex2 = _mat43_set_row(simplex2, n, sp2.point)
            geom2.index = sp2.cached_index
            simplex_index2[n] = sp2.vertex_index
            simplex = _mat43_set_row(simplex, n, _mat43_get_row(simplex1, n) - _mat43_get_row(simplex2, n))
            simplex_n = _mat43_get_row(simplex, n)

            if ek.math.dot(x_k, x_k - simplex_n) < epsilon:
                break

            lower = ek.math.dot(x_k, simplex_n)
            if cutoff == 0.0:
                if lower > 0.0:
                    return _gjk_cutoff_result(x1_0, x2_0, geom1.index, geom2.index)
            elif cutoff < FLOAT_MAX:
                if lower > 0.0 and lower >= cutoff * xnorm:
                    return _gjk_cutoff_result(x1_0, x2_0, geom1.index, geom2.index)

            coordinates = _subdistance(n + 1, simplex)
            n_next = 0
            i = 0
            while i < 4:
                if coordinates[i] != 0.0:
                    simplex = _mat43_set_row(simplex, n_next, _mat43_get_row(simplex, i))
                    simplex1 = _mat43_set_row(simplex1, n_next, _mat43_get_row(simplex1, i))
                    simplex2 = _mat43_set_row(simplex2, n_next, _mat43_get_row(simplex2, i))
                    simplex_index1[n_next] = simplex_index1[i]
                    simplex_index2[n_next] = simplex_index2[i]
                    coordinates[n_next] = coordinates[i]
                    n_next = n_next + 1
                i = i + 1
            n = n_next

            if n < 1:
                break

            x_k = _linear_combine(n, coordinates, simplex)
            # A face-interior minimum is the origin's orthogonal projection.
            # Summing three long vectors loses its direction at shallow contact,
            # which can send a smooth support query to the wrong end of a face.
            if n == 3 and not is_discrete:
                projection, degenerate = _project_origin_plane(
                    _mat43_get_row(simplex, 0), _mat43_get_row(simplex, 1), _mat43_get_row(simplex, 2)
                )
                if degenerate == 0:
                    x_k = projection
            xnorm_prev = xnorm
            xnorm = ek.math.sqrt(ek.math.dot(x_k, x_k))

            if n == 4:
                break

        result = GJKResult()
        result.separated = 0
        if n == 0:
            result.x1 = x1_0
            result.x2 = x2_0
        else:
            result.x1 = _linear_combine(n, coordinates, simplex1)
            result.x2 = _linear_combine(n, coordinates, simplex2)

        if xnorm > 0.0:
            sep_dir = x_k / xnorm
            sep_sp1, sep_sp2 = support_pair(geom1, geom2, -sep_dir)
            if ek.math.dot(x_k, sep_sp1.point - sep_sp2.point) > 0.0:
                result.separated = 1

        if n == 4 and result.separated == 0:
            result.dist = 0.0
        else:
            result.dist = xnorm

        result.dim = n
        result.simplex = simplex
        result.simplex1 = simplex1
        result.simplex2 = simplex2
        result.simplex_index1 = simplex_index1
        result.simplex_index2 = simplex_index2
        result.index1 = geom1.index
        result.index2 = geom2.index
        return result

    @ek.func
    def gjk_phase_fixed(
        tolerance: float,
        cutoff: float,
        geom1: Geom,
        geom2: Geom,
        x_1: ek.vec3,
        x_2: ek.vec3,
    ) -> tuple[bool, float, int, ek.vec3, ek.vec3, GJKResult, Geom, Geom]:
        orig_margin1 = geom1.margin
        orig_margin2 = geom2.margin
        orig_size1 = geom1.size
        orig_size2 = geom2.size
        full_margin1 = 0.0
        full_margin2 = 0.0
        size1 = 0.0
        size2 = 0.0
        empty = GJKResult()
        if ek.static(static_discrete):
            is_discrete = geom1.margin == 0.0 and geom2.margin == 0.0
        else:
            is_discrete = False

        if ek.static(geom1_has_radius):
            size1 = geom1.size[0]
            full_margin1 = size1 + 0.5 * geom1.margin
            geom1.margin = 0.0
            geom1.size = ek.vec3(0.0, geom1.size[1], geom1.size[2])

        if ek.static(geom2_has_radius):
            size2 = geom2.size[0]
            full_margin2 = size2 + 0.5 * geom2.margin
            geom2.margin = 0.0
            geom2.size = ek.vec3(0.0, geom2.size[1], geom2.size[2])

        if size1 + size2 > 0.0:
            cutoff = cutoff + full_margin1 + full_margin2
            result = gjk_fixed(tolerance, geom1, geom2, x_1, x_2, cutoff, is_discrete)
            geom1.index = result.index1
            geom2.index = result.index2
            if result.dim == GJK_UNSUPPORTED_SUPPORT:
                return False, result.dist, 0, result.x1, result.x2, result, geom1, geom2

            if result.dist > tolerance:
                if result.dist == FLOAT_MAX:
                    return False, result.dist, 1, result.x1, result.x2, empty, geom1, geom2
                if ek.static(static_has_hfield):
                    empty.dim = GJK_UNSUPPORTED_HFIELD_INFLATE
                    return False, FLOAT_MAX, 0, result.x1, result.x2, empty, geom1, geom2
                x1 = result.x1
                x2 = result.x2
                dist = result.dist
                n = ek.math.normalize(x2 - x1)
                if full_margin1 > 0.0:
                    x1 = x1 + full_margin1 * n
                if full_margin2 > 0.0:
                    x2 = x2 - full_margin2 * n
                dist = dist - full_margin1 - full_margin2
                return False, dist, 1, x1, x2, empty, geom1, geom2

            geom1.margin = orig_margin1
            geom1.size = orig_size1
            geom2.margin = orig_margin2
            geom2.size = orig_size2
            cutoff = cutoff - full_margin1 - full_margin2

        result = gjk_fixed(tolerance, geom1, geom2, x_1, x_2, cutoff, is_discrete)
        geom1.index = result.index1
        geom2.index = result.index2
        if result.dim == GJK_UNSUPPORTED_SUPPORT:
            return False, result.dist, 0, result.x1, result.x2, result, geom1, geom2
        if result.dist > tolerance or result.dim < 2 or result.separated != 0:
            return False, result.dist, 1, result.x1, result.x2, empty, geom1, geom2
        return True, result.dist, 1, result.x1, result.x2, result, geom1, geom2

    return support_pair, gjk_phase_fixed


@ek.func
def ccd(
    tolerance: float,
    cutoff: float,
    gjk_iterations: int,
    epa_iterations: int,
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
    x_1: ek.vec3,
    x_2: ek.vec3,
    vert: ek.array[ek.vec3],
    vert_index: ek.array[ek.int32],
    face: ek.array[ek.int32],
    face_pr: ek.array[ek.vec3],
    face_norm2: ek.array[ek.float32],
    horizon: ek.array[ek.int32],
) -> tuple[float, int, ek.vec3, ek.vec3, int]:
    needs_epa, dist, ncontact, x1, x2, result, _geom1_out, _geom2_out = gjk_phase(
        tolerance,
        cutoff,
        gjk_iterations,
        geom1,
        geom2,
        geomtype1,
        geomtype2,
        x_1,
        x_2,
    )
    # Ektro tuple copies of Geom drop array fields. Keep the caller's Geom
    # instead of writing the returned structs back; gjk_phase already mutated
    # size/margin in place when those fields change.
    if not needs_epa:
        if result.dim == GJK_UNSUPPORTED_SUPPORT or result.dim == GJK_UNSUPPORTED_HFIELD_INFLATE:
            return FLOAT_MAX, 0, x1, x2, -1
        return dist, ncontact, x1, x2, -1

    dist, ncontact, x1, x2, feature_idx = epa_phase(
        tolerance,
        epa_iterations,
        result,
        geom1,
        geom2,
        geomtype1,
        geomtype2,
        vert,
        vert_index,
        face,
        face_pr,
        face_norm2,
        horizon,
    )
    margin_total = geom1.margin + geom2.margin
    if margin_total > 0.0 and result.dist > 0.0:
        if result.dim < 4 and dist < -result.dist - tolerance:
            return FLOAT_MAX, 1, x1, x2, -1
        if dist < -0.5 * margin_total:
            return FLOAT_MAX, 1, x1, x2, -1
    return dist, ncontact, x1, x2, feature_idx


@ek.func
def _area4(a: ek.vec3, b: ek.vec3, c: ek.vec3, d: ek.vec3) -> float:
    area_vec = ek.math.cross(a - d, d - b) + ek.math.cross(b - c, c - a)
    return 0.5 * ek.math.sqrt(ek.math.dot(area_vec, area_vec))


@ek.func
def _polygon_quad(polygon: ek.array[ek.vec3], npolygon: int) -> ek.vec4i:
    b = 1
    c = 2
    d = 3
    res = ek.vec4i(0, b, c, d)
    m = _area4(polygon[0], polygon[b], polygon[c], polygon[d])
    a = 0
    while a < npolygon:
        while True:
            m_next = _area4(polygon[a], polygon[b], polygon[c], polygon[(d + 1) % npolygon])
            if m_next <= m:
                break
            m = m_next
            d = (d + 1) % npolygon
            res = ek.vec4i(a, b, c, d)
            while True:
                m_next = _area4(polygon[a], polygon[b], polygon[(c + 1) % npolygon], polygon[d])
                if m_next <= m:
                    break
                m = m_next
                c = (c + 1) % npolygon
                res = ek.vec4i(a, b, c, d)
            while True:
                m_next = _area4(polygon[a], polygon[(b + 1) % npolygon], polygon[c], polygon[d])
                if m_next <= m:
                    break
                m = m_next
                b = (b + 1) % npolygon
                res = ek.vec4i(a, b, c, d)
        if b == a:
            b = (b + 1) % npolygon
            if c == b:
                c = (c + 1) % npolygon
                if d == c:
                    d = (d + 1) % npolygon
        a = a + 1
    return res


@ek.func
def _feature_dim(
    face: ek.vec3i,
    vert_index: ek.array[ek.int32],
    vert: ek.array[ek.vec3],
    offset: int,
) -> tuple[int, ek.vec3i, ek.vec3, ek.vec3, ek.vec3]:
    v1i = vert_index[2 * face[0] + offset]
    v2i = vert_index[2 * face[1] + offset]
    v3i = vert_index[2 * face[2] + offset]
    f0 = vert[2 * face[0] + offset]
    f1 = vert[2 * face[1] + offset]
    f2 = vert[2 * face[2] + offset]
    feature_index = ek.vec3i(v1i, v2i, v3i)

    if v1i != v2i:
        dim = ek.where(v3i == v1i or v3i == v2i, 2, 3)
        return dim, feature_index, f0, f1, f2

    feature_index[1] = v3i
    f1 = f2
    dim = ek.where(v1i != v3i, 2, 1)
    return dim, feature_index, f0, f1, f2


@ek.func
def _aligned_faces(vert1: ek.array[ek.vec3], len1: int, vert2: ek.array[ek.vec3], len2: int) -> tuple[int, ek.vec2i]:
    res = ek.vec2i()
    i = 0
    while i < len1:
        j = 0
        while j < len2:
            if ek.math.dot(vert1[i], vert2[j]) < -FACE_TOL:
                res[0] = i
                res[1] = j
                return 1, res
            j = j + 1
        i = i + 1
    return 0, res


@ek.func
def _aligned_face_edge(edge: ek.array[ek.vec3], nedge: int, face: ek.array[ek.vec3], nface: int) -> tuple[int, ek.vec2i]:
    res = ek.vec2i()
    i = 0
    while i < nface:
        j = 0
        while j < nedge:
            if ek.math.abs(ek.math.dot(edge[j], face[i])) < EDGE_TOL:
                res[0] = j
                res[1] = i
                return 1, res
            j = j + 1
        i = i + 1
    return 0, res


@ek.func
def _intersect1(
    a1: ek.array[ek.int32],
    a2: ek.array[ek.int32],
    start1: int,
    start2: int,
    len1: int,
    len2: int,
) -> tuple[int, ek.vec2i]:
    count = 0
    res = ek.vec2i()
    i_offset = 0
    while i_offset < len1:
        i = start1 + i_offset
        j_offset = 0
        while j_offset < len2:
            j = start2 + j_offset
            if a1[i] == a2[j]:
                res[count] = a1[i]
                count = count + 1
                if count == 2:
                    return 2, res
            j_offset = j_offset + 1
        i_offset = i_offset + 1
    return count, res


@ek.func
def _intersect2(
    a1: ek.vec2i,
    a2: ek.array[ek.int32],
    start2: int,
    len1: int,
    len2: int,
) -> tuple[int, ek.vec2i]:
    count = 0
    res = ek.vec2i()
    i = 0
    while i < len1:
        j_offset = 0
        while j_offset < len2:
            j = start2 + j_offset
            if a1[i] == a2[j]:
                res[count] = a1[i]
                count = count + 1
                if count == 2:
                    return 2, res
            j_offset = j_offset + 1
        i = i + 1
    return count, res


@ek.func
def _mesh_normals(
    feature_dim: int,
    feature_index: ek.vec3i,
    mat: ek.mat33,
    vertadr: int,
    polyadr: int,
    polynormal: ek.array[ek.vec3],
    polymapadr: ek.array[ek.int32],
    polymapnum: ek.array[ek.int32],
    polymap: ek.array[ek.int32],
    normals_out: ek.array[ek.vec3],
    indices_out: ek.array[ek.int32],
) -> int:
    v1 = feature_index[0]
    v2 = feature_index[1]
    v3 = feature_index[2]
    if feature_dim == 3:
        v1_adr = polymapadr[vertadr + v1]
        v1_num = polymapnum[vertadr + v1]
        v2_adr = polymapadr[vertadr + v2]
        v2_num = polymapnum[vertadr + v2]
        v3_adr = polymapadr[vertadr + v3]
        v3_num = polymapnum[vertadr + v3]
        n, edgeset = _intersect1(polymap, polymap, v1_adr, v2_adr, v1_num, v2_num)
        if n == 0:
            return 0
        n, faceset = _intersect2(edgeset, polymap, v3_adr, n, v3_num)
        if n == 0:
            return 0
        normals_out[0] = _support_rotate(mat, polynormal[polyadr + faceset[0]])
        indices_out[0] = faceset[0]
        return 1

    if feature_dim == 2:
        v1_adr = polymapadr[vertadr + v1]
        v1_num = polymapnum[vertadr + v1]
        v2_adr = polymapadr[vertadr + v2]
        v2_num = polymapnum[vertadr + v2]
        n, edgeset = _intersect1(polymap, polymap, v1_adr, v2_adr, v1_num, v2_num)
        if n == 0:
            return 0
        i = 0
        while i < n:
            normals_out[i] = _support_rotate(mat, polynormal[polyadr + edgeset[i]])
            indices_out[i] = edgeset[i]
            i = i + 1
        return n

    if feature_dim == 1:
        v1_adr = polymapadr[vertadr + v1]
        v1_num = polymapnum[vertadr + v1]
        i = 0
        while i < v1_num:
            index = polymap[v1_adr + i]
            normals_out[i] = _support_rotate(mat, polynormal[polyadr + index])
            indices_out[i] = index
            i = i + 1
        return v1_num
    return 0


@ek.func
def _mesh_edge_normals(
    dim: int,
    mat: ek.mat33,
    pos: ek.vec3,
    vertadr: int,
    polyadr: int,
    vert: ek.array[ek.vec3],
    polyvertadr: ek.array[ek.int32],
    polyvertnum: ek.array[ek.int32],
    polyvert: ek.array[ek.int32],
    polymapadr: ek.array[ek.int32],
    polymapnum: ek.array[ek.int32],
    polymap: ek.array[ek.int32],
    v1: ek.vec3,
    v2: ek.vec3,
    v1i: int,
    normals_out: ek.array[ek.vec3],
    endverts_out: ek.array[ek.vec3],
) -> int:
    if dim == 2:
        endverts_out[0] = v2
        normals_out[0] = ek.math.normalize(v2 - v1)
        return 1

    if dim == 1:
        v1_adr = polymapadr[vertadr + v1i]
        v1_num = polymapnum[vertadr + v1i]
        i = 0
        while i < v1_num:
            idx = polymap[v1_adr + i]
            adr = polyvertadr[polyadr + idx]
            nvert = polyvertnum[polyadr + idx]
            j = 0
            while j < nvert:
                if polyvert[adr + j] == v1i:
                    k = ek.where(j == 0, nvert - 1, j - 1)
                    endverts_out[i] = _support_rotate(mat, vert[vertadr + polyvert[adr + k]]) + pos
                    normals_out[i] = ek.math.normalize(endverts_out[i] - v1)
                j = j + 1
            i = i + 1
        return v1_num
    return 0


@ek.func
def _mesh_face(
    mat: ek.mat33,
    pos: ek.vec3,
    vertadr: int,
    polyadr: int,
    vert: ek.array[ek.vec3],
    polyvertadr: ek.array[ek.int32],
    polyvertnum: ek.array[ek.int32],
    polyvert: ek.array[ek.int32],
    idx: int,
    face_out: ek.array[ek.vec3],
) -> int:
    adr = polyvertadr[polyadr + idx]
    nvert = polyvertnum[polyadr + idx]
    if nvert > face_out.shape[0]:
        return 0
    source = nvert - 1
    target = 0
    while source >= 0:
        vertex = vert[vertadr + polyvert[adr + source]]
        face_out[target] = _support_rotate(mat, vertex) + pos
        source = source - 1
        target = target + 1
    return nvert


@ek.func
def _box_normals2(mat: ek.mat33, n: ek.vec3, normal_out: ek.array[ek.vec3], index_out: ek.array[ek.int32]) -> int:
    norm2 = ek.math.dot(n, n)
    if norm2 <= MIN_DIST:
        return 0
    n = n / ek.math.sqrt(norm2)
    local_n = ek.math.normalize(
        ek.vec3(
            mat[0, 0] * n[0] + mat[1, 0] * n[1] + mat[2, 0] * n[2],
            mat[0, 1] * n[0] + mat[1, 1] * n[1] + mat[2, 1] * n[2],
            mat[0, 2] * n[0] + mat[1, 2] * n[1] + mat[2, 2] * n[2],
        )
    )
    for i in range(6):
        face_normal = ek.vec3()
        if i == 0:
            face_normal = ek.vec3(1.0, 0.0, 0.0)
        elif i == 1:
            face_normal = ek.vec3(-1.0, 0.0, 0.0)
        elif i == 2:
            face_normal = ek.vec3(0.0, 1.0, 0.0)
        elif i == 3:
            face_normal = ek.vec3(0.0, -1.0, 0.0)
        elif i == 4:
            face_normal = ek.vec3(0.0, 0.0, 1.0)
        else:
            face_normal = ek.vec3(0.0, 0.0, -1.0)
        if ek.math.dot(local_n, face_normal) > FACE_TOL:
            normal_out[0] = _support_rotate(mat, face_normal)
            index_out[0] = i
            return 1
    return 0


@ek.func
def _box_normals(
    feature_dim: int,
    feature_index: ek.vec3i,
    mat: ek.mat33,
    dir: ek.vec3,
    normal_out: ek.array[ek.vec3],
    index_out: ek.array[ek.int32],
) -> int:
    v1 = feature_index[0]
    v2 = feature_index[1]
    v3 = feature_index[2]

    if feature_dim == 3:
        c = 0
        x = 0.0
        y = 0.0
        z = 0.0
        if (v1 & 1) != 0 and (v2 & 1) != 0 and (v3 & 1) != 0:
            x = 1.0
        elif (v1 & 1) == 0 and (v2 & 1) == 0 and (v3 & 1) == 0:
            x = -1.0
        if (v1 & 2) != 0 and (v2 & 2) != 0 and (v3 & 2) != 0:
            y = 1.0
        elif (v1 & 2) == 0 and (v2 & 2) == 0 and (v3 & 2) == 0:
            y = -1.0
        if (v1 & 4) != 0 and (v2 & 4) != 0 and (v3 & 4) != 0:
            z = 1.0
        elif (v1 & 4) == 0 and (v2 & 4) == 0 and (v3 & 4) == 0:
            z = -1.0

        normal_out[0] = _support_rotate(mat, ek.vec3(x, y, z))
        sgn = x + y + z
        if x != 0.0:
            index_out[c] = 0
            c = c + 1
        if y != 0.0:
            index_out[c] = 2
            c = c + 1
        if z != 0.0:
            index_out[c] = 4
            c = c + 1
        if sgn == -1.0:
            index_out[0] = index_out[0] + 1
        if c == 1:
            return 1
        return _box_normals2(mat, dir, normal_out, index_out)

    if feature_dim == 2:
        c = 0
        x = 0.0
        y = 0.0
        z = 0.0
        if (v1 & 1) != 0 and (v2 & 1) != 0:
            x = 1.0
        elif (v1 & 1) == 0 and (v2 & 1) == 0:
            x = -1.0
        if (v1 & 2) != 0 and (v2 & 2) != 0:
            y = 1.0
        elif (v1 & 2) == 0 and (v2 & 2) == 0:
            y = -1.0
        if (v1 & 4) != 0 and (v2 & 4) != 0:
            z = 1.0
        elif (v1 & 4) == 0 and (v2 & 4) == 0:
            z = -1.0
        if x != 0.0:
            normal_out[c] = _support_rotate(mat, ek.vec3(x, 0.0, 0.0))
            index_out[c] = ek.where(x > 0.0, 0, 1)
            c = c + 1
        if y != 0.0:
            normal_out[c] = _support_rotate(mat, ek.vec3(0.0, y, 0.0))
            index_out[c] = ek.where(y > 0.0, 2, 3)
            c = c + 1
        if z != 0.0:
            normal_out[c] = _support_rotate(mat, ek.vec3(0.0, 0.0, z))
            index_out[c] = ek.where(z > 0.0, 4, 5)
            c = c + 1
        if c == 1 or c == 2:
            return c
        return _box_normals2(mat, dir, normal_out, index_out)

    if feature_dim == 1:
        x = ek.where((v1 & 1) != 0, 1.0, -1.0)
        y = ek.where((v1 & 2) != 0, 1.0, -1.0)
        z = ek.where((v1 & 4) != 0, 1.0, -1.0)
        normal_out[0] = _support_rotate(mat, ek.vec3(x, 0.0, 0.0))
        normal_out[1] = _support_rotate(mat, ek.vec3(0.0, y, 0.0))
        normal_out[2] = _support_rotate(mat, ek.vec3(0.0, 0.0, z))
        index_out[0] = ek.where(x > 0.0, 0, 1)
        index_out[1] = ek.where(y > 0.0, 2, 3)
        index_out[2] = ek.where(z > 0.0, 4, 5)
        return 3
    return 0


@ek.func
def _box_edge_normals(
    dim: int,
    mat: ek.mat33,
    pos: ek.vec3,
    size: ek.vec3,
    v1: ek.vec3,
    v2: ek.vec3,
    v1i: int,
    normal_out: ek.array[ek.vec3],
    endvert_out: ek.array[ek.vec3],
) -> int:
    if dim == 2:
        diff = v2 - v1
        norm2 = ek.math.dot(diff, diff)
        if norm2 <= MIN_DIST:
            return 0
        endvert_out[0] = v2
        normal_out[0] = diff / ek.math.sqrt(norm2)
        return 1

    if dim == 1:
        x = ek.where((v1i & 1) != 0, size[0], -size[0])
        y = ek.where((v1i & 2) != 0, size[1], -size[1])
        z = ek.where((v1i & 4) != 0, size[2], -size[2])

        end0 = _support_rotate(mat, ek.vec3(-x, y, z)) + pos
        end1 = _support_rotate(mat, ek.vec3(x, -y, z)) + pos
        end2 = _support_rotate(mat, ek.vec3(x, y, -z)) + pos
        diff0 = end0 - v1
        diff1 = end1 - v1
        diff2 = end2 - v1
        norm20 = ek.math.dot(diff0, diff0)
        norm21 = ek.math.dot(diff1, diff1)
        norm22 = ek.math.dot(diff2, diff2)
        if norm20 <= MIN_DIST or norm21 <= MIN_DIST or norm22 <= MIN_DIST:
            return 0
        endvert_out[0] = end0
        normal_out[0] = diff0 / ek.math.sqrt(norm20)
        endvert_out[1] = end1
        normal_out[1] = diff1 / ek.math.sqrt(norm21)
        endvert_out[2] = end2
        normal_out[2] = diff2 / ek.math.sqrt(norm22)
        return 3
    return 0


@ek.func
def _box_face(mat: ek.mat33, pos: ek.vec3, size: ek.vec3, idx: int, face_out: ek.array[ek.vec3]) -> int:
    x = size[0]
    y = size[1]
    z = size[2]
    if idx == 0:
        face_out[0] = _support_rotate(mat, ek.vec3(x, y, z)) + pos
        face_out[1] = _support_rotate(mat, ek.vec3(x, y, -z)) + pos
        face_out[2] = _support_rotate(mat, ek.vec3(x, -y, -z)) + pos
        face_out[3] = _support_rotate(mat, ek.vec3(x, -y, z)) + pos
        return 4
    if idx == 1:
        face_out[0] = _support_rotate(mat, ek.vec3(-x, y, -z)) + pos
        face_out[1] = _support_rotate(mat, ek.vec3(-x, y, z)) + pos
        face_out[2] = _support_rotate(mat, ek.vec3(-x, -y, z)) + pos
        face_out[3] = _support_rotate(mat, ek.vec3(-x, -y, -z)) + pos
        return 4
    if idx == 2:
        face_out[0] = _support_rotate(mat, ek.vec3(-x, y, -z)) + pos
        face_out[1] = _support_rotate(mat, ek.vec3(x, y, -z)) + pos
        face_out[2] = _support_rotate(mat, ek.vec3(x, y, z)) + pos
        face_out[3] = _support_rotate(mat, ek.vec3(-x, y, z)) + pos
        return 4
    if idx == 3:
        face_out[0] = _support_rotate(mat, ek.vec3(-x, -y, z)) + pos
        face_out[1] = _support_rotate(mat, ek.vec3(x, -y, z)) + pos
        face_out[2] = _support_rotate(mat, ek.vec3(x, -y, -z)) + pos
        face_out[3] = _support_rotate(mat, ek.vec3(-x, -y, -z)) + pos
        return 4
    if idx == 4:
        face_out[0] = _support_rotate(mat, ek.vec3(-x, y, z)) + pos
        face_out[1] = _support_rotate(mat, ek.vec3(x, y, z)) + pos
        face_out[2] = _support_rotate(mat, ek.vec3(x, -y, z)) + pos
        face_out[3] = _support_rotate(mat, ek.vec3(-x, -y, z)) + pos
        return 4
    if idx == 5:
        face_out[0] = _support_rotate(mat, ek.vec3(x, y, -z)) + pos
        face_out[1] = _support_rotate(mat, ek.vec3(-x, y, -z)) + pos
        face_out[2] = _support_rotate(mat, ek.vec3(-x, -y, -z)) + pos
        face_out[3] = _support_rotate(mat, ek.vec3(x, -y, -z)) + pos
        return 4
    return 0


@ek.func
def _plane_normal(v1: ek.vec3, v2: ek.vec3, n: ek.vec3) -> tuple[float, ek.vec3]:
    v3 = v1 + n
    res = ek.math.cross(v2 - v1, v3 - v1)
    return ek.math.dot(res, v1), res


@ek.func
def _halfspace(a: ek.vec3, n: ek.vec3, p: ek.vec3) -> bool:
    return ek.math.dot(p - a, n) > -1.0e-10


@ek.func
def _plane_intersect(pn: ek.vec3, pd: float, a: ek.vec3, b: ek.vec3) -> float:
    dotv = ek.math.dot(pn, b - a)
    if ek.math.abs(dotv) < 1.0e-10:
        return FLOAT_MAX
    return (pd - ek.math.dot(pn, a)) / dotv


@ek.func
def _polygon_clip(
    plane_normal: ek.array[ek.vec3],
    plane_dist: ek.array[ek.float32],
    face1: ek.array[ek.vec3],
    nface1: int,
    face2: ek.array[ek.vec3],
    nface2: int,
    n: ek.vec3,
    dir: ek.vec3,
    polygon_out: ek.array[ek.vec3],
    clipped_out: ek.array[ek.vec3],
) -> tuple[int, mat43, mat43]:
    witness1 = mat43()
    witness2 = mat43()
    if nface1 < 3:
        return 0, witness1, witness2

    # Ektro device functions cannot rebind array references the way Warp does
    # (`tmp = polygon_out; polygon_out = clipped_out`). Toggle the active buffer
    # instead, and keep Warp's nface/npolygon loop counts.
    i = 0
    while i < nface1 - 1:
        pdi, pni = _plane_normal(face1[i], face1[i + 1], n)
        plane_dist[i] = pdi
        plane_normal[i] = pni
        i = i + 1
    pdi, pni = _plane_normal(face1[nface1 - 1], face1[0], n)
    plane_dist[nface1 - 1] = pdi
    plane_normal[nface1 - 1] = pni

    npolygon = nface2
    nclipped = 0
    current_is_polygon = True
    i = 0
    while i < nface2:
        polygon_out[i] = face2[i]
        i = i + 1

    e = 0
    while e < nface1:
        nclipped = 0
        i = 0
        while i < npolygon:
            p = polygon_out[i]
            q = polygon_out[(i + 1) % npolygon]
            if not current_is_polygon:
                p = clipped_out[i]
                q = clipped_out[(i + 1) % npolygon]
            inside1 = _halfspace(face1[e], plane_normal[e], p)
            inside2 = _halfspace(face1[e], plane_normal[e], q)
            if not inside1 and not inside2:
                i = i + 1
                continue
            if inside1 and inside2:
                if current_is_polygon:
                    clipped_out[nclipped] = q
                else:
                    polygon_out[nclipped] = q
                nclipped = nclipped + 1
                i = i + 1
                continue
            t = _plane_intersect(plane_normal[e], plane_dist[e], p, q)
            if t > -INTERSECT_TOL and t < 1.0 + INTERSECT_TOL:
                t = ek.math.clamp(t, 0.0, 1.0)
                intersection = p + t * (q - p)
                if current_is_polygon:
                    clipped_out[nclipped] = intersection
                else:
                    polygon_out[nclipped] = intersection
                nclipped = nclipped + 1
            if inside2:
                if current_is_polygon:
                    clipped_out[nclipped] = q
                else:
                    polygon_out[nclipped] = q
                nclipped = nclipped + 1
            i = i + 1
        current_is_polygon = not current_is_polygon
        npolygon = nclipped
        e = e + 1

    if npolygon < 1:
        return 0, witness1, witness2

    # If the clipping face is an edge, retain only the farthest pair.  A
    # triangle-edge clip can otherwise emit duplicate points, which in turn
    # produces unstable multi-contact features.
    if nface2 == 2 and npolygon > 2:
        best1 = 0
        best2 = 1
        max_d = 0.0
        i = 0
        while i < npolygon:
            p_i = polygon_out[i]
            if not current_is_polygon:
                p_i = clipped_out[i]
            j = i + 1
            while j < npolygon:
                p_j = polygon_out[j]
                if not current_is_polygon:
                    p_j = clipped_out[j]
                diff = p_j - p_i
                d2 = ek.math.dot(diff, diff)
                if d2 > max_d:
                    max_d = d2
                    best1 = i
                    best2 = j
                j = j + 1
            i = i + 1
        p1 = polygon_out[best1]
        p2 = polygon_out[best2]
        if not current_is_polygon:
            p1 = clipped_out[best1]
            p2 = clipped_out[best2]
        witness2 = _mat43_set_row(witness2, 0, p1)
        witness1 = _mat43_set_row(witness1, 0, p1 - dir)
        witness2 = _mat43_set_row(witness2, 1, p2)
        witness1 = _mat43_set_row(witness1, 1, p2 - dir)
        return 2, witness1, witness2

    if npolygon > 4:
        if current_is_polygon:
            quad = _polygon_quad(polygon_out, npolygon)
            for i in range(4):
                p = polygon_out[quad[i]]
                witness2 = _mat43_set_row(witness2, i, p)
                witness1 = _mat43_set_row(witness1, i, p - dir)
        else:
            quad = _polygon_quad(clipped_out, npolygon)
            for i in range(4):
                p = clipped_out[quad[i]]
                witness2 = _mat43_set_row(witness2, i, p)
                witness1 = _mat43_set_row(witness1, i, p - dir)
        return 4, witness1, witness2

    i = 0
    while i < npolygon:
        p = polygon_out[i]
        if not current_is_polygon:
            p = clipped_out[i]
        witness2 = _mat43_set_row(witness2, i, p)
        witness1 = _mat43_set_row(witness1, i, p - dir)
        i = i + 1
    return npolygon, witness1, witness2


@ek.func
def _set_edge(vert1: ek.array[ek.vec3], vert2: ek.array[ek.vec3], start: int, end: int, offset: int, face_out: ek.array[ek.vec3]) -> int:
    face_out[0] = vert1[2 * start + offset]
    face_out[1] = vert2[end]
    return 2


@ek.func
def _multicontact_feature_branch(
    polygon: ek.array[ek.vec3],
    clipped: ek.array[ek.vec3],
    plane_normal: ek.array[ek.vec3],
    plane_dist: ek.array[ek.float32],
    idx1: ek.array[ek.int32],
    idx2: ek.array[ek.int32],
    n1: ek.array[ek.vec3],
    n2: ek.array[ek.vec3],
    endvert: ek.array[ek.vec3],
    face1: ek.array[ek.vec3],
    face2: ek.array[ek.vec3],
    epa_vert: ek.array[ek.vec3],
    epa_vert_index: ek.array[ek.int32],
    epa_face: int,
    x1: ek.vec3,
    x2: ek.vec3,
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
    mesh_vert: ek.array[ek.vec3],
    mesh_polynormal: ek.array[ek.vec3],
    mesh_polyvertadr: ek.array[ek.int32],
    mesh_polyvertnum: ek.array[ek.int32],
    mesh_polyvert: ek.array[ek.int32],
    mesh_polymapadr: ek.array[ek.int32],
    mesh_polymapnum: ek.array[ek.int32],
    mesh_polymap: ek.array[ek.int32],
) -> tuple[int, int, mat43, mat43]:
    witness1 = mat43()
    witness2 = mat43()
    witness1 = _mat43_set_row(witness1, 0, x1)
    witness2 = _mat43_set_row(witness2, 0, x2)

    geom1_supported = geomtype1 == GeomType.BOX or geomtype1 == GeomType.MESH
    geom2_supported = geomtype2 == GeomType.BOX or geomtype2 == GeomType.MESH
    if not geom1_supported or not geom2_supported:
        return 0, 1, witness1, witness2
    # epa_face packs 3x10-bit vertex indices in bits 0..29 and uses bit 31
    # (FACE_DELETED_BIT_I32, negative as signed int32) to mark expanded faces.
    # When EPA rolls back to previous_idx, the winning face already has bit 31
    # set, so negative values are valid; _get_face_verts masks bits 0..29 and
    # the bounds check below guards invalid sentinels.
    face = _get_face_verts(epa_face)
    max_face = ek.math.max(face[0], ek.math.max(face[1], face[2]))
    if 2 * max_face + 1 >= epa_vert.shape[0] or 2 * max_face + 1 >= epa_vert_index.shape[0]:
        return 4, 1, witness1, witness2

    nface1, feature_index1, feature_vertex10, feature_vertex11, _feature_vertex12 = _feature_dim(face, epa_vert_index, epa_vert, 0)
    nface2, feature_index2, feature_vertex20, feature_vertex21, _feature_vertex22 = _feature_dim(face, epa_vert_index, epa_vert, 1)
    direction = x2 - x1
    dir_norm = ek.math.sqrt(ek.math.dot(direction, direction))

    nnorms1 = 0
    if geomtype1 == GeomType.BOX:
        nnorms1 = _box_normals(nface1, feature_index1, geom1.rot, -direction, n1, idx1)
    else:
        nnorms1 = _mesh_normals(
            nface1,
            feature_index1,
            geom1.rot,
            geom1.vertadr,
            geom1.mesh_polyadr,
            mesh_polynormal,
            mesh_polymapadr,
            mesh_polymapnum,
            mesh_polymap,
            n1,
            idx1,
        )

    nnorms2 = 0
    if geomtype2 == GeomType.BOX:
        nnorms2 = _box_normals(nface2, feature_index2, geom2.rot, direction, n2, idx2)
    else:
        nnorms2 = _mesh_normals(
            nface2,
            feature_index2,
            geom2.rot,
            geom2.vertadr,
            geom2.mesh_polyadr,
            mesh_polynormal,
            mesh_polymapadr,
            mesh_polymapnum,
            mesh_polymap,
            n2,
            idx2,
        )

    is_edge_contact_geom1 = 0
    is_edge_contact_geom2 = 0
    nres, res = _aligned_faces(n1, nnorms1, n2, nnorms2)
    if nres == 0:
        if nface1 < 3 and nface1 <= nface2:
            if geomtype1 == GeomType.BOX:
                nnorms1 = _box_edge_normals(
                    nface1,
                    geom1.rot,
                    geom1.pos,
                    geom1.size,
                    feature_vertex10,
                    feature_vertex11,
                    feature_index1[0],
                    n1,
                    endvert,
                )
            else:
                nnorms1 = _mesh_edge_normals(
                    nface1,
                    geom1.rot,
                    geom1.pos,
                    geom1.vertadr,
                    geom1.mesh_polyadr,
                    mesh_vert,
                    mesh_polyvertadr,
                    mesh_polyvertnum,
                    mesh_polyvert,
                    mesh_polymapadr,
                    mesh_polymapnum,
                    mesh_polymap,
                    feature_vertex10,
                    feature_vertex11,
                    feature_index1[0],
                    n1,
                    endvert,
                )
            nres, res = _aligned_face_edge(n1, nnorms1, n2, nnorms2)
            if nres == 0:
                return 0, 1, witness1, witness2
            is_edge_contact_geom1 = 1
        elif nface2 < 3:
            if geomtype2 == GeomType.BOX:
                nnorms2 = _box_edge_normals(
                    nface2,
                    geom2.rot,
                    geom2.pos,
                    geom2.size,
                    feature_vertex20,
                    feature_vertex21,
                    feature_index2[0],
                    n2,
                    endvert,
                )
            else:
                nnorms2 = _mesh_edge_normals(
                    nface2,
                    geom2.rot,
                    geom2.pos,
                    geom2.vertadr,
                    geom2.mesh_polyadr,
                    mesh_vert,
                    mesh_polyvertadr,
                    mesh_polyvertnum,
                    mesh_polyvert,
                    mesh_polymapadr,
                    mesh_polymapnum,
                    mesh_polymap,
                    feature_vertex20,
                    feature_vertex21,
                    feature_index2[0],
                    n2,
                    endvert,
                )
            nres, res = _aligned_face_edge(n2, nnorms2, n1, nnorms1)
            if nres == 0:
                return 0, 1, witness1, witness2
            is_edge_contact_geom2 = 1
        else:
            return 0, 1, witness1, witness2

    i = res[0]
    j = res[1]
    if is_edge_contact_geom1 != 0:
        nface1 = _set_edge(epa_vert, endvert, face[0], i, 0, face1)
    else:
        ind = ek.where(is_edge_contact_geom2 != 0, idx1[j], idx1[i])
        if geomtype1 == GeomType.BOX:
            nface1 = _box_face(geom1.rot, geom1.pos, geom1.size, ind, face1)
        else:
            nface1 = _mesh_face(
                geom1.rot,
                geom1.pos,
                geom1.vertadr,
                geom1.mesh_polyadr,
                mesh_vert,
                mesh_polyvertadr,
                mesh_polyvertnum,
                mesh_polyvert,
                ind,
                face1,
            )

    if is_edge_contact_geom2 != 0:
        nface2 = _set_edge(epa_vert, endvert, face[0], i, 1, face2)
    else:
        if geomtype2 == GeomType.BOX:
            nface2 = _box_face(geom2.rot, geom2.pos, geom2.size, idx2[j], face2)
        else:
            nface2 = _mesh_face(
                geom2.rot,
                geom2.pos,
                geom2.vertadr,
                geom2.mesh_polyadr,
                mesh_vert,
                mesh_polyvertadr,
                mesh_polyvertnum,
                mesh_polyvert,
                idx2[j],
                face2,
            )

    if is_edge_contact_geom1 != 0:
        approx_dir = -dir_norm * n2[j]
        nclipped, clipped1, clipped2 = _polygon_clip(plane_normal, plane_dist, face2, nface2, face1, nface1, n2[j], approx_dir, polygon, clipped)
        return 2, nclipped, clipped2, clipped1

    if is_edge_contact_geom2 != 0:
        approx_dir = -dir_norm * n1[j]
        nclipped, clipped1, clipped2 = _polygon_clip(plane_normal, plane_dist, face1, nface1, face2, nface2, n1[j], approx_dir, polygon, clipped)
        return 3, nclipped, clipped1, clipped2

    approx_dir = dir_norm * n2[j]
    nclipped, clipped1, clipped2 = _polygon_clip(plane_normal, plane_dist, face1, nface1, face2, nface2, n1[i], approx_dir, polygon, clipped)
    return 1, nclipped, clipped1, clipped2


@ek.func
def multicontact(
    polygon: ek.array[ek.vec3],
    clipped: ek.array[ek.vec3],
    plane_normal: ek.array[ek.vec3],
    plane_dist: ek.array[ek.float32],
    idx1: ek.array[ek.int32],
    idx2: ek.array[ek.int32],
    n1: ek.array[ek.vec3],
    n2: ek.array[ek.vec3],
    endvert: ek.array[ek.vec3],
    face1: ek.array[ek.vec3],
    face2: ek.array[ek.vec3],
    epa_vert: ek.array[ek.vec3],
    epa_vert_index: ek.array[ek.int32],
    epa_face: int,
    x1: ek.vec3,
    x2: ek.vec3,
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
    mesh_vert: ek.array[ek.vec3],
    mesh_polynormal: ek.array[ek.vec3],
    mesh_polyvertadr: ek.array[ek.int32],
    mesh_polyvertnum: ek.array[ek.int32],
    mesh_polyvert: ek.array[ek.int32],
    mesh_polymapadr: ek.array[ek.int32],
    mesh_polymapnum: ek.array[ek.int32],
    mesh_polymap: ek.array[ek.int32],
) -> tuple[int, mat43, mat43]:
    _branch, ncontact, witness1, witness2 = _multicontact_feature_branch(
        polygon,
        clipped,
        plane_normal,
        plane_dist,
        idx1,
        idx2,
        n1,
        n2,
        endvert,
        face1,
        face2,
        epa_vert,
        epa_vert_index,
        epa_face,
        x1,
        x2,
        geom1,
        geom2,
        geomtype1,
        geomtype2,
        mesh_vert,
        mesh_polynormal,
        mesh_polyvertadr,
        mesh_polyvertnum,
        mesh_polyvert,
        mesh_polymapadr,
        mesh_polymapnum,
        mesh_polymap,
    )
    return ncontact, witness1, witness2
