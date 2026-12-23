# Copyright 2026 The Newton Developers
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

import dataclasses
import itertools

import ektro as ek
from mujoco_ektro._src.types import Data
from mujoco_ektro._src.types import GeomType
from mujoco_ektro._src.types import MJ_MAXVAL
from mujoco_ektro._src.types import Model
from mujoco_ektro._src.types import RenderContext

_RESOURCE_IDS = itertools.count(1)


@ek.func
def _min_vec3(a: ek.vec3, b: ek.vec3) -> ek.vec3:
    return ek.vec3(
        ek.math.min(a[0], b[0]),
        ek.math.min(a[1], b[1]),
        ek.math.min(a[2], b[2]),
    )


@ek.func
def _max_vec3(a: ek.vec3, b: ek.vec3) -> ek.vec3:
    return ek.vec3(
        ek.math.max(a[0], b[0]),
        ek.math.max(a[1], b[1]),
        ek.math.max(a[2], b[2]),
    )


@ek.func
def _compute_box_bounds(pos: ek.vec3, rot: ek.mat33, size: ek.vec3) -> tuple[ek.vec3, ek.vec3]:
    lower = ek.vec3(MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL)
    upper = ek.vec3(-MJ_MAXVAL, -MJ_MAXVAL, -MJ_MAXVAL)
    for i in range(2):
        for j in range(2):
            for k in range(2):
                local_corner = ek.vec3(
                    size[0] * (2.0 * float(i) - 1.0),
                    size[1] * (2.0 * float(j) - 1.0),
                    size[2] * (2.0 * float(k) - 1.0),
                )
                world_corner = pos + rot @ local_corner
                lower = _min_vec3(lower, world_corner)
                upper = _max_vec3(upper, world_corner)
    return lower, upper


@ek.func
def _compute_plane_bounds(pos: ek.vec3, rot: ek.mat33, size: ek.vec3) -> tuple[ek.vec3, ek.vec3]:
    size_scale = ek.math.max(size[0], size[1]) * 2.0
    if size[0] <= 0.0 or size[1] <= 0.0:
        size_scale = 1000.0

    lower = ek.vec3(MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL)
    upper = ek.vec3(-MJ_MAXVAL, -MJ_MAXVAL, -MJ_MAXVAL)
    for i in range(2):
        for j in range(2):
            local_corner = ek.vec3(
                size_scale * (2.0 * float(i) - 1.0),
                size_scale * (2.0 * float(j) - 1.0),
                0.0,
            )
            world_corner = pos + rot @ local_corner
            lower = _min_vec3(lower, world_corner)
            upper = _max_vec3(upper, world_corner)
    return lower - ek.vec3(0.01, 0.01, 0.01), upper + ek.vec3(0.01, 0.01, 0.01)


@ek.func
def _compute_sphere_bounds(pos: ek.vec3, rot: ek.mat33, size: ek.vec3) -> tuple[ek.vec3, ek.vec3]:
    radius = size[0]
    inflate = ek.vec3(radius, radius, radius)
    return pos - inflate, pos + inflate


@ek.func
def _compute_capsule_bounds(pos: ek.vec3, rot: ek.mat33, size: ek.vec3) -> tuple[ek.vec3, ek.vec3]:
    radius = size[0]
    half_length = size[1]
    z_axis = rot @ ek.vec3(0.0, 0.0, 1.0)
    world_end1 = pos - z_axis * half_length
    world_end2 = pos + z_axis * half_length
    inflate = ek.vec3(radius, radius, radius)
    return _min_vec3(world_end1, world_end2) - inflate, _max_vec3(world_end1, world_end2) + inflate


@ek.func
def _compute_ellipsoid_bounds(pos: ek.vec3, rot: ek.mat33, size: ek.vec3) -> tuple[ek.vec3, ek.vec3]:
    rot_t = ek.math.transpose(rot)
    row0 = rot_t @ ek.vec3(1.0, 0.0, 0.0)
    row1 = rot_t @ ek.vec3(0.0, 1.0, 0.0)
    row2 = rot_t @ ek.vec3(0.0, 0.0, 1.0)
    extent = ek.vec3(
        ek.math.length(ek.vec3(row0[0] * size[0], row0[1] * size[1], row0[2] * size[2])),
        ek.math.length(ek.vec3(row1[0] * size[0], row1[1] * size[1], row1[2] * size[2])),
        ek.math.length(ek.vec3(row2[0] * size[0], row2[1] * size[1], row2[2] * size[2])),
    )
    return pos - extent, pos + extent


@ek.func
def _compute_cylinder_bounds(pos: ek.vec3, rot: ek.mat33, size: ek.vec3) -> tuple[ek.vec3, ek.vec3]:
    radius = size[0]
    half_height = size[1]
    axis = rot @ ek.vec3(0.0, 0.0, 1.0)
    axis_abs = ek.vec3(ek.math.abs(axis[0]), ek.math.abs(axis[1]), ek.math.abs(axis[2]))

    basis_x = rot @ ek.vec3(1.0, 0.0, 0.0)
    basis_y = rot @ ek.vec3(0.0, 1.0, 0.0)
    extent = ek.vec3(
        radius * ek.math.sqrt(basis_x[0] * basis_x[0] + basis_y[0] * basis_y[0]) + half_height * axis_abs[0],
        radius * ek.math.sqrt(basis_x[1] * basis_x[1] + basis_y[1] * basis_y[1]) + half_height * axis_abs[1],
        radius * ek.math.sqrt(basis_x[2] * basis_x[2] + basis_y[2] * basis_y[2]) + half_height * axis_abs[2],
    )
    return pos - extent, pos + extent


@ek.kernel
def _compute_bvh_bounds(
    geom_type: ek.array[ek.int32],
    geom_dataid: ek.array2d[ek.int32],
    geom_size: ek.array2d[ek.vec3],
    geom_xpos_in: ek.array2d[ek.vec3],
    geom_xmat_in: ek.array2d[ek.mat33],
    bvh_ngeom: int,
    enabled_geom_ids: ek.array[ek.int32],
    mesh_bounds_size: ek.array[ek.vec3],
    hfield_bounds_size: ek.array[ek.vec3],
    lower_out: ek.array[ek.vec3],
    upper_out: ek.array[ek.vec3],
    group_out: ek.array[ek.int32],
):
    worldid, geom_local_id = ek.tid()
    geom_id = enabled_geom_ids[geom_local_id]
    model_wid = worldid
    data_wid = worldid
    if geom_size.shape[0] == 1:
        model_wid = 0
    if geom_dataid.shape[0] == 1:
        data_wid = 0

    pos = geom_xpos_in[worldid, geom_id]
    rot = geom_xmat_in[worldid, geom_id]
    size = geom_size[model_wid, geom_id]
    geom_kind = geom_type[geom_id]
    lower_bound = pos
    upper_bound = pos

    if geom_kind == GeomType.SPHERE:
        lower_bound, upper_bound = _compute_sphere_bounds(pos, rot, size)
    elif geom_kind == GeomType.CAPSULE:
        lower_bound, upper_bound = _compute_capsule_bounds(pos, rot, size)
    elif geom_kind == GeomType.PLANE:
        lower_bound, upper_bound = _compute_plane_bounds(pos, rot, size)
    elif geom_kind == GeomType.MESH:
        did = geom_dataid[data_wid, geom_id]
        if did >= 0:
            lower_bound, upper_bound = _compute_box_bounds(pos, rot, mesh_bounds_size[did])
    elif geom_kind == GeomType.ELLIPSOID:
        lower_bound, upper_bound = _compute_ellipsoid_bounds(pos, rot, size)
    elif geom_kind == GeomType.CYLINDER:
        lower_bound, upper_bound = _compute_cylinder_bounds(pos, rot, size)
    elif geom_kind == GeomType.BOX:
        lower_bound, upper_bound = _compute_box_bounds(pos, rot, size)
    elif geom_kind == GeomType.HFIELD:
        did = geom_dataid[data_wid, geom_id]
        if did >= 0:
            hfield_size = hfield_bounds_size[did]
            hfield_center = pos + (rot @ ek.vec3(0.0, 0.0, 1.0)) * hfield_size[2]
            lower_bound, upper_bound = _compute_box_bounds(hfield_center, rot, hfield_size)

    out_id = worldid * bvh_ngeom + geom_local_id
    lower_out[out_id] = lower_bound
    upper_out[out_id] = upper_bound
    group_out[out_id] = worldid


@ek.kernel
def _compute_flex_bvh_bounds(
    flex_vertadr: ek.array[ek.int32],
    flex_vertnum: ek.array[ek.int32],
    flex_edge: ek.array[ek.vec2i],
    flex_radius: ek.array[ek.float32],
    flexvert_xpos_in: ek.array2d[ek.vec3],
    flex_geom_flexid: ek.array[ek.int32],
    flex_geom_edgeid: ek.array[ek.int32],
    bvh_ngeom: int,
    total_bvh_size: int,
    lower_out: ek.array[ek.vec3],
    upper_out: ek.array[ek.vec3],
    group_out: ek.array[ek.int32],
):
    """Compute bounds for flex geometries in the materialized scene BVH."""

    worldid, flexlocalid = ek.tid()
    flex_id = flex_geom_flexid[flexlocalid]
    edge_id = flex_geom_edgeid[flexlocalid]
    out_idx = worldid * total_bvh_size + bvh_ngeom + flexlocalid
    radius = flex_radius[flex_id]
    if edge_id >= 0:
        edge = flex_edge[edge_id]
        vert_adr = flex_vertadr[flex_id]
        v0 = flexvert_xpos_in[worldid, vert_adr + edge[0]]
        v1 = flexvert_xpos_in[worldid, vert_adr + edge[1]]
        lower_out[out_idx] = ek.vec3(
            ek.math.min(v0[0], v1[0]) - radius,
            ek.math.min(v0[1], v1[1]) - radius,
            ek.math.min(v0[2], v1[2]) - radius,
        )
        upper_out[out_idx] = ek.vec3(
            ek.math.max(v0[0], v1[0]) + radius,
            ek.math.max(v0[1], v1[1]) + radius,
            ek.math.max(v0[2], v1[2]) + radius,
        )
    else:
        vert_adr = flex_vertadr[flex_id]
        nvert = flex_vertnum[flex_id]
        lower = ek.vec3(MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL)
        upper = ek.vec3(-MJ_MAXVAL, -MJ_MAXVAL, -MJ_MAXVAL)
        for index in range(nvert):
            value = flexvert_xpos_in[worldid, vert_adr + index]
            lower = ek.vec3(
                ek.math.min(lower[0], value[0]),
                ek.math.min(lower[1], value[1]),
                ek.math.min(lower[2], value[2]),
            )
            upper = ek.vec3(
                ek.math.max(upper[0], value[0]),
                ek.math.max(upper[1], value[1]),
                ek.math.max(upper[2], value[2]),
            )
        lower_out[out_idx] = lower - ek.vec3(radius, radius, radius)
        upper_out[out_idx] = upper + ek.vec3(radius, radius, radius)
    group_out[out_idx] = worldid


@ek.kernel
def compute_bvh_group_roots(
    group_root_in: ek.array[ek.int32],
    group_root_out: ek.array[ek.int32],
):
    group_id = ek.tid()
    group_root_out[group_id] = group_root_in[group_id]


@ek.kernel
def compute_mesh_group_roots(
    group_root_in: ek.array[ek.int32],
    group_root_out: ek.array[ek.int32],
):
    group_id = ek.tid()
    group_root_out[group_id] = group_root_in[group_id]


@ek.kernel
def accumulate_flex_vertex_normals(
    nflex: int,
    flex_dim: ek.array[ek.int32],
    flex_vertadr: ek.array[ek.int32],
    flex_elemadr: ek.array[ek.int32],
    flex_elemnum: ek.array[ek.int32],
    flex_elemdataadr: ek.array[ek.int32],
    flex_elem: ek.array[ek.int32],
    flexvert_xpos_in: ek.array2d[ek.vec3],
    flexvert_norm_out: ek.array2d[ek.vec3],
):
    worldid, elemid = ek.tid()

    flexid = 0
    for i in range(nflex):
        locid = elemid - flex_elemadr[i]
        if locid >= 0 and locid < flex_elemnum[i]:
            flexid = i

    if flex_dim[flexid] == 1 or flex_dim[flexid] == 3:
        return

    local_elemid = elemid - flex_elemadr[flexid]
    elem_base = flex_elemdataadr[flexid] + local_elemid * 3
    vert_adr = flex_vertadr[flexid]
    i0 = vert_adr + flex_elem[elem_base + 0]
    i1 = vert_adr + flex_elem[elem_base + 1]
    i2 = vert_adr + flex_elem[elem_base + 2]

    data_worldid = worldid
    if flexvert_xpos_in.shape[0] == 1:
        data_worldid = 0
    v0 = flexvert_xpos_in[data_worldid, i0]
    v1 = flexvert_xpos_in[data_worldid, i1]
    v2 = flexvert_xpos_in[data_worldid, i2]
    face_nrm = ek.math.normalize(ek.math.cross(v1 - v0, v2 - v0))

    row = flexvert_norm_out[worldid]
    ek.intrinsic.atomic_add(row, i0, face_nrm)
    ek.intrinsic.atomic_add(row, i1, face_nrm)
    ek.intrinsic.atomic_add(row, i2, face_nrm)


@ek.kernel
def normalize_vertex_normals(
    flexvert_norm_out: ek.array2d[ek.vec3],
):
    worldid, vertid = ek.tid()
    flexvert_norm_out[worldid, vertid] = ek.math.normalize(flexvert_norm_out[worldid, vertid])


@ek.kernel
def _build_flex_2d_elements(
    flex_elem: ek.array[ek.int32],
    flexvert_xpos_in: ek.array2d[ek.vec3],
    flexvert_norm_in: ek.array2d[ek.vec3],
    elem_adr: int,
    vert_adr: int,
    face_offset: int,
    radius: float,
    nfaces: int,
    face_point_out: ek.array[ek.vec3],
    face_index_out: ek.array[ek.int32],
    group_out: ek.array[ek.int32],
):
    worldid, elemid = ek.tid()
    data_worldid = worldid
    if flexvert_xpos_in.shape[0] == 1:
        data_worldid = 0

    elem_base = elem_adr + elemid * 3
    i0 = vert_adr + flex_elem[elem_base + 0]
    i1 = vert_adr + flex_elem[elem_base + 1]
    i2 = vert_adr + flex_elem[elem_base + 2]
    v0 = flexvert_xpos_in[data_worldid, i0]
    v1 = flexvert_xpos_in[data_worldid, i1]
    v2 = flexvert_xpos_in[data_worldid, i2]
    n0 = flexvert_norm_in[worldid, i0]
    n1 = flexvert_norm_in[worldid, i1]
    n2 = flexvert_norm_in[worldid, i2]

    world_face_offset = worldid * nfaces
    face_id0 = world_face_offset + face_offset + 2 * elemid
    base0 = face_id0 * 3
    face_point_out[base0 + 0] = v0 + n0 * radius
    face_point_out[base0 + 1] = v1 + n1 * radius
    face_point_out[base0 + 2] = v2 + n2 * radius
    face_index_out[base0 + 0] = base0 + 0
    face_index_out[base0 + 1] = base0 + 1
    face_index_out[base0 + 2] = base0 + 2
    group_out[face_id0] = worldid

    face_id1 = world_face_offset + face_offset + 2 * elemid + 1
    base1 = face_id1 * 3
    face_point_out[base1 + 0] = v0 - n0 * radius
    face_point_out[base1 + 1] = v1 - n1 * radius
    face_point_out[base1 + 2] = v2 - n2 * radius
    face_index_out[base1 + 0] = base1 + 0
    face_index_out[base1 + 1] = base1 + 2
    face_index_out[base1 + 2] = base1 + 1
    group_out[face_id1] = worldid


@ek.kernel
def _build_flex_2d_sides(
    flex_shell: ek.array[ek.int32],
    flexvert_xpos_in: ek.array2d[ek.vec3],
    flexvert_norm_in: ek.array2d[ek.vec3],
    shell_adr: int,
    vert_adr: int,
    face_offset: int,
    radius: float,
    nface: int,
    face_point_out: ek.array[ek.vec3],
    face_index_out: ek.array[ek.int32],
    group_out: ek.array[ek.int32],
):
    worldid, shellid = ek.tid()
    data_worldid = worldid
    if flexvert_xpos_in.shape[0] == 1:
        data_worldid = 0

    shell_base = shell_adr + 2 * shellid
    i0 = vert_adr + flex_shell[shell_base + 0]
    i1 = vert_adr + flex_shell[shell_base + 1]
    v0 = flexvert_xpos_in[data_worldid, i0]
    v1 = flexvert_xpos_in[data_worldid, i1]
    n0 = flexvert_norm_in[worldid, i0]
    n1 = flexvert_norm_in[worldid, i1]

    face_id0 = worldid * nface + face_offset + 2 * shellid
    base0 = face_id0 * 3
    face_point_out[base0 + 0] = v0 + n0 * radius
    face_point_out[base0 + 1] = v1 - n1 * radius
    face_point_out[base0 + 2] = v1 + n1 * radius
    face_index_out[base0 + 0] = base0 + 0
    face_index_out[base0 + 1] = base0 + 1
    face_index_out[base0 + 2] = base0 + 2
    group_out[face_id0] = worldid

    face_id1 = worldid * nface + face_offset + 2 * shellid + 1
    base1 = face_id1 * 3
    face_point_out[base1 + 0] = v1 - n1 * radius
    face_point_out[base1 + 1] = v0 - n0 * radius
    face_point_out[base1 + 2] = v0 + n0 * radius
    face_index_out[base1 + 0] = base1 + 0
    face_index_out[base1 + 1] = base1 + 1
    face_index_out[base1 + 2] = base1 + 2
    group_out[face_id1] = worldid


@ek.kernel
def _build_flex_3d_shells(
    flex_shell: ek.array[ek.int32],
    flexvert_xpos_in: ek.array2d[ek.vec3],
    shell_adr: int,
    vert_adr: int,
    face_offset: int,
    nface: int,
    face_point_out: ek.array[ek.vec3],
    face_index_out: ek.array[ek.int32],
    group_out: ek.array[ek.int32],
):
    worldid, shellid = ek.tid()
    data_worldid = worldid
    if flexvert_xpos_in.shape[0] == 1:
        data_worldid = 0

    shell_base = shell_adr + shellid * 3
    i0 = vert_adr + flex_shell[shell_base + 0]
    i1 = vert_adr + flex_shell[shell_base + 1]
    i2 = vert_adr + flex_shell[shell_base + 2]
    face_id = worldid * nface + face_offset + shellid
    face_base = face_id * 3
    face_point_out[face_base + 0] = flexvert_xpos_in[data_worldid, i0]
    face_point_out[face_base + 1] = flexvert_xpos_in[data_worldid, i1]
    face_point_out[face_base + 2] = flexvert_xpos_in[data_worldid, i2]
    face_index_out[face_base + 0] = face_base + 0
    face_index_out[face_base + 1] = face_base + 1
    face_index_out[face_base + 2] = face_base + 2
    group_out[face_id] = worldid


@ek.kernel
def _update_flex_2d_face_points(
    flex_vertadr: ek.array[ek.int32],
    flex_elemnum: ek.array[ek.int32],
    flex_elemdataadr: ek.array[ek.int32],
    flex_shelldataadr: ek.array[ek.int32],
    flex_elem: ek.array[ek.int32],
    flex_shell: ek.array[ek.int32],
    flex_radius: ek.array[ek.float32],
    flexvert_xpos_in: ek.array2d[ek.vec3],
    flexvert_norm_in: ek.array2d[ek.vec3],
    flex_id: int,
    nface: int,
    smooth: bool,
    face_point_out: ek.array[ek.vec3],
):
    worldid, workid = ek.tid()
    elem_adr = flex_elemdataadr[flex_id]
    vert_adr = flex_vertadr[flex_id]
    radius = flex_radius[flex_id]
    nelem = flex_elemnum[flex_id]
    world_face_offset = worldid * nface
    data_worldid = worldid
    if flexvert_xpos_in.shape[0] == 1:
        data_worldid = 0

    if workid < nelem:
        elem_base = elem_adr + workid * 3
        i0 = vert_adr + flex_elem[elem_base + 0]
        i1 = vert_adr + flex_elem[elem_base + 1]
        i2 = vert_adr + flex_elem[elem_base + 2]
        v0 = flexvert_xpos_in[data_worldid, i0]
        v1 = flexvert_xpos_in[data_worldid, i1]
        v2 = flexvert_xpos_in[data_worldid, i2]
        if smooth:
            n0 = flexvert_norm_in[worldid, i0]
            n1 = flexvert_norm_in[worldid, i1]
            n2 = flexvert_norm_in[worldid, i2]
        else:
            normal = ek.math.normalize(ek.math.cross(v1 - v0, v2 - v0))
            n0 = normal
            n1 = normal
            n2 = normal

        face_id0 = world_face_offset + 2 * workid
        base0 = face_id0 * 3
        face_point_out[base0 + 0] = v0 + radius * n0
        face_point_out[base0 + 1] = v1 + radius * n1
        face_point_out[base0 + 2] = v2 + radius * n2
        face_id1 = world_face_offset + 2 * workid + 1
        base1 = face_id1 * 3
        face_point_out[base1 + 0] = v0 - radius * n0
        face_point_out[base1 + 1] = v1 - radius * n1
        face_point_out[base1 + 2] = v2 - radius * n2
        return

    shell_id = workid - nelem
    shell_adr = flex_shelldataadr[flex_id]
    shell_base = shell_adr + 2 * shell_id
    i0 = vert_adr + flex_shell[shell_base + 0]
    i1 = vert_adr + flex_shell[shell_base + 1]
    v0 = flexvert_xpos_in[data_worldid, i0]
    v1 = flexvert_xpos_in[data_worldid, i1]
    n0 = flexvert_norm_in[worldid, i0]
    n1 = flexvert_norm_in[worldid, i1]
    face_offset = 2 * nelem
    face_id0 = world_face_offset + face_offset + 2 * shell_id
    base0 = face_id0 * 3
    face_point_out[base0 + 0] = v0 + radius * n0
    face_point_out[base0 + 1] = v1 - radius * n1
    face_point_out[base0 + 2] = v1 + radius * n1
    face_id1 = world_face_offset + face_offset + 2 * shell_id + 1
    base1 = face_id1 * 3
    face_point_out[base1 + 0] = v1 - radius * n1
    face_point_out[base1 + 1] = v0 + radius * n0
    face_point_out[base1 + 2] = v0 - radius * n0


@ek.kernel
def _update_flex_3d_face_points(
    flex_vertadr: ek.array[ek.int32],
    flex_shelldataadr: ek.array[ek.int32],
    flex_shell: ek.array[ek.int32],
    flexvert_xpos_in: ek.array2d[ek.vec3],
    flex_id: int,
    nface: int,
    face_point_out: ek.array[ek.vec3],
):
    worldid, shellid = ek.tid()
    data_worldid = worldid
    if flexvert_xpos_in.shape[0] == 1:
        data_worldid = 0
    shell_base = flex_shelldataadr[flex_id] + shellid * 3
    vert_adr = flex_vertadr[flex_id]
    i0 = vert_adr + flex_shell[shell_base + 0]
    i1 = vert_adr + flex_shell[shell_base + 1]
    i2 = vert_adr + flex_shell[shell_base + 2]
    face_base = (worldid * nface + shellid) * 3
    face_point_out[face_base + 0] = flexvert_xpos_in[data_worldid, i0]
    face_point_out[face_base + 1] = flexvert_xpos_in[data_worldid, i1]
    face_point_out[face_base + 2] = flexvert_xpos_in[data_worldid, i2]


@ek.kernel
def refit_bvh_leaf_nodes(
    lower: ek.array[ek.vec3],
    upper: ek.array[ek.vec3],
    leaf_adr: ek.array[ek.int32],
    leaf_num: ek.array[ek.int32],
    leaf_ids: ek.array[ek.int32],
    node_lower: ek.array[ek.vec3],
    node_upper: ek.array[ek.vec3],
    node_count: int,
    leaf_stride: int,
):
    group_id, node_id = ek.tid()
    count = leaf_num[node_id]
    if count <= 0:
        return

    first = leaf_adr[node_id]
    leaf_id = group_id * leaf_stride + leaf_ids[first]
    lower_value = lower[leaf_id]
    upper_value = upper[leaf_id]
    for offset in range(1, count):
        leaf_id = group_id * leaf_stride + leaf_ids[first + offset]
        lower_value = _min_vec3(lower_value, lower[leaf_id])
        upper_value = _max_vec3(upper_value, upper[leaf_id])

    node_offset = group_id * node_count + node_id
    node_lower[node_offset] = lower_value
    node_upper[node_offset] = upper_value


@ek.kernel
def refit_bvh_internal_level(
    node_left: ek.array[ek.int32],
    node_right: ek.array[ek.int32],
    level_nodes: ek.array[ek.int32],
    level_start: int,
    node_lower: ek.array[ek.vec3],
    node_upper: ek.array[ek.vec3],
    node_count: int,
):
    group_id, level_id = ek.tid()
    node_id = level_nodes[level_start + level_id]
    left = group_id * node_count + node_left[node_id]
    right = group_id * node_count + node_right[node_id]
    node_offset = group_id * node_count + node_id
    node_lower[node_offset] = _min_vec3(node_lower[left], node_lower[right])
    node_upper[node_offset] = _max_vec3(node_upper[left], node_upper[right])


@ek.kernel
def _compute_mesh_triangle_bounds(
    points: ek.array[ek.vec3],
    indices: ek.array[ek.int32],
    lower_out: ek.array[ek.vec3],
    upper_out: ek.array[ek.vec3],
):
    triangle_id = ek.tid()
    index = triangle_id * 3
    p0 = points[indices[index + 0]]
    p1 = points[indices[index + 1]]
    p2 = points[indices[index + 2]]
    lower_out[triangle_id] = _min_vec3(_min_vec3(p0, p1), p2)
    upper_out[triangle_id] = _max_vec3(_max_vec3(p0, p1), p2)


@dataclasses.dataclass
class _MaterializedBvhNode:
    left: int = -1
    right: int = -1
    leaves: tuple[int, ...] = ()


@dataclasses.dataclass
class _FormalBvh:
    lower: ek.EkArray
    upper: ek.EkArray
    group: ek.EkArray
    node_lower: ek.EkArray
    node_upper: ek.EkArray
    node_left: ek.EkArray
    node_right: ek.EkArray
    node_escape: ek.EkArray
    leaf_adr: ek.EkArray
    leaf_num: ek.EkArray
    leaf_ids: ek.EkArray
    level_adr: ek.EkArray
    level_nodes: ek.EkArray
    group_roots: ek.EkArray
    group_count: int
    leaf_stride: int
    level_offsets: tuple[int, ...]
    id: int

    def refit(self) -> None:
        node_count = int(self.node_left.shape[0])
        ek.launch(
            refit_bvh_leaf_nodes,
            args=[
                self.lower,
                self.upper,
                self.leaf_adr,
                self.leaf_num,
                self.leaf_ids,
                self.node_lower,
                self.node_upper,
                node_count,
                self.leaf_stride,
            ],
            device=self.lower.device,
            dim=(self.group_count, node_count),
        )
        for level_start, level_end in zip(self.level_offsets[:-1], self.level_offsets[1:]):
            if level_end <= level_start:
                continue
            ek.launch(
                refit_bvh_internal_level,
                args=[
                    self.node_left,
                    self.node_right,
                    self.level_nodes,
                    level_start,
                    self.node_lower,
                    self.node_upper,
                    node_count,
                ],
                device=self.lower.device,
                dim=(self.group_count, level_end - level_start),
            )


@dataclasses.dataclass(slots=True)
class _FlexSurfacePlan:
    """Host-side launch parameters for one dimension 2 or 3 flex surface."""

    flex_id: int
    dim: int
    elem_adr: int
    shell_adr: int
    vert_adr: int
    radius: float
    elem_count: int
    shell_count: int
    face_offset: int


@dataclasses.dataclass
class _RenderFlexBvh:
    """Concatenated flex render surfaces plus one refittable BVH over them.

    One BVH covers every dimension 2/3 flex of the scene: the per-flex face
    blocks are concatenated per world so a single balanced topology and a single
    ray traversal serve all of them, and ``face_flexid`` maps a leaf face back to
    the flex that owns it.
    """

    plans: tuple[_FlexSurfacePlan, ...]
    flex_elem: ek.EkArray
    flex_shell: ek.EkArray
    face_point: ek.EkArray
    face_index: ek.EkArray
    face_flexid: ek.EkArray
    lower: ek.EkArray
    upper: ek.EkArray
    group: ek.EkArray
    bvh: _FormalBvh
    total_faces: int


def _flex_surface_plans(mjm: object) -> tuple[_FlexSurfacePlan, ...]:
    """Collect the renderable flex surfaces and their per-world face offsets."""

    import numpy as np

    flex_dim = np.asarray(getattr(mjm, "flex_dim"), dtype=np.int32).reshape(-1)
    plans: list[_FlexSurfacePlan] = []
    face_offset = 0
    for flex_id, dim in enumerate(flex_dim.tolist()):
        if int(dim) < 2:
            continue
        elem_count = int(np.asarray(getattr(mjm, "flex_elemnum")).reshape(-1)[flex_id])
        shell_count = int(np.asarray(getattr(mjm, "flex_shellnum")).reshape(-1)[flex_id])
        face_count = (2 * elem_count + 2 * shell_count) if int(dim) == 2 else shell_count
        if face_count <= 0:
            continue
        plans.append(
            _FlexSurfacePlan(
                flex_id=int(flex_id),
                dim=int(dim),
                elem_adr=int(np.asarray(getattr(mjm, "flex_elemdataadr")).reshape(-1)[flex_id]),
                shell_adr=int(np.asarray(getattr(mjm, "flex_shelldataadr")).reshape(-1)[flex_id]),
                vert_adr=int(np.asarray(getattr(mjm, "flex_vertadr")).reshape(-1)[flex_id]),
                radius=float(np.asarray(getattr(mjm, "flex_radius")).reshape(-1)[flex_id]),
                elem_count=elem_count,
                shell_count=shell_count,
                face_offset=face_offset,
            )
        )
        face_offset += face_count
    return tuple(plans)


def _launch_flex_surface_faces(
    render_flex_bvh: _RenderFlexBvh,
    nworld: int,
    device: str,
    flexvert_xpos: ek.EkArray,
    flexvert_norm: ek.EkArray,
    *,
    points_only: bool = False,
) -> None:
    """Rebuild the concatenated flex faces from the current vertex positions."""

    for plan in render_flex_bvh.plans:
        if plan.dim == 2:
            ek.launch(
                _build_flex_2d_elements,
                args=[
                    render_flex_bvh.flex_elem,
                    flexvert_xpos,
                    flexvert_norm,
                    plan.elem_adr,
                    plan.vert_adr,
                    plan.face_offset,
                    plan.radius,
                    render_flex_bvh.total_faces,
                    render_flex_bvh.face_point,
                    render_flex_bvh.face_index,
                    render_flex_bvh.group,
                ],
                device=device,
                dim=(int(nworld), plan.elem_count),
            )
            ek.launch(
                _build_flex_2d_sides,
                args=[
                    render_flex_bvh.flex_shell,
                    flexvert_xpos,
                    flexvert_norm,
                    plan.shell_adr,
                    plan.vert_adr,
                    plan.face_offset + 2 * plan.elem_count,
                    plan.radius,
                    render_flex_bvh.total_faces,
                    render_flex_bvh.face_point,
                    render_flex_bvh.face_index,
                    render_flex_bvh.group,
                ],
                device=device,
                dim=(int(nworld), plan.shell_count),
            )
        else:
            ek.launch(
                _build_flex_3d_shells,
                args=[
                    render_flex_bvh.flex_shell,
                    flexvert_xpos,
                    plan.shell_adr,
                    plan.vert_adr,
                    plan.face_offset,
                    render_flex_bvh.total_faces,
                    render_flex_bvh.face_point,
                    render_flex_bvh.face_index,
                    render_flex_bvh.group,
                ],
                device=device,
                dim=(int(nworld), plan.shell_count),
            )


def _flex_int_array(model: object, name: str, device: str) -> ek.EkArray:
    """Return a flex index array from a host model or an already device model."""

    import numpy as np

    value = getattr(model, name)
    if isinstance(value, ek.EkArray):
        return value
    return ek.array(np.asarray(value, dtype=np.int32), dtype=ek.int32, device=device)


def _launch_flex_vertex_normals(
    mjm: object,
    nworld: int,
    device: str,
    flexvert_xpos: ek.EkArray,
    flexvert_norm: ek.EkArray,
) -> None:
    """Compute per-vertex flex normals used to offset the render surfaces."""

    import numpy as np

    ek.launch(
        accumulate_flex_vertex_normals,
        args=[
            int(np.asarray(getattr(mjm, "nflex")).reshape(-1)[0]),
            _flex_int_array(mjm, "flex_dim", device),
            _flex_int_array(mjm, "flex_vertadr", device),
            _flex_int_array(mjm, "flex_elemadr", device),
            _flex_int_array(mjm, "flex_elemnum", device),
            _flex_int_array(mjm, "flex_elemdataadr", device),
            _flex_int_array(mjm, "flex_elem", device),
            flexvert_xpos,
            flexvert_norm,
        ],
        device=device,
        dim=(int(nworld), int(np.asarray(getattr(mjm, "nflexelem")).reshape(-1)[0])),
    )
    ek.launch(
        normalize_vertex_normals,
        args=[flexvert_norm],
        device=device,
        dim=(int(nworld), int(flexvert_xpos.shape[1])),
    )


def build_render_flex_bvh(mjm: object, mjd: object, nworld: int, *, device: str) -> _RenderFlexBvh | None:
    """Build the concatenated flex render surfaces and their BVH, once."""

    import numpy as np

    plans = _flex_surface_plans(mjm)
    if not plans:
        return None
    nworld = int(nworld)
    total_faces = sum(_flex_plan_face_count(plan) for plan in plans)
    face_count = nworld * total_faces
    face_point = ek.array.empty((face_count * 3,), dtype=ek.vec3, device=device)
    face_index = ek.array.empty((face_count * 3,), dtype=ek.int32, device=device)
    group = ek.array.empty((face_count,), dtype=ek.int32, device=device)
    face_flexid = ek.array(
        np.repeat(
            np.array([plan.flex_id for plan in plans], dtype=np.int32),
            np.array([_flex_plan_face_count(plan) for plan in plans], dtype=np.int32),
        ),
        dtype=ek.int32,
        device=device,
    )
    flexvert_xpos_in = getattr(mjd, "flexvert_xpos")
    if isinstance(flexvert_xpos_in, ek.EkArray):
        if int(flexvert_xpos_in.shape[0]) != nworld:
            raise ValueError(
                f"flex positions have {int(flexvert_xpos_in.shape[0])} worlds, context has {nworld}"
            )
        flexvert_xpos = flexvert_xpos_in
    else:
        flexvert_xpos = ek.array(
            np.tile(
                np.asarray(flexvert_xpos_in, dtype=np.float32)[np.newaxis, :, :],
                (nworld, 1, 1),
            ),
            dtype=ek.vec3,
            device=device,
        )
    flexvert_norm = ek.zeros((nworld, int(flexvert_xpos.shape[1])), dtype=ek.vec3, device=device)
    _launch_flex_vertex_normals(mjm, nworld, device, flexvert_xpos, flexvert_norm)
    render_flex_bvh = _RenderFlexBvh(
        plans=plans,
        flex_elem=ek.array(np.asarray(getattr(mjm, "flex_elem"), dtype=np.int32), dtype=ek.int32, device=device),
        flex_shell=ek.array(np.asarray(getattr(mjm, "flex_shell"), dtype=np.int32), dtype=ek.int32, device=device),
        face_point=face_point,
        face_index=face_index,
        face_flexid=face_flexid,
        lower=ek.array.empty((face_count,), dtype=ek.vec3, device=device),
        upper=ek.array.empty((face_count,), dtype=ek.vec3, device=device),
        group=group,
        bvh=None,
        total_faces=total_faces,
    )
    _launch_flex_surface_faces(render_flex_bvh, nworld, device, flexvert_xpos, flexvert_norm)
    ek.launch(
        _compute_mesh_triangle_bounds,
        args=[face_point, face_index, render_flex_bvh.lower, render_flex_bvh.upper],
        device=device,
        dim=face_count,
    )
    render_flex_bvh.bvh = _materialize_bvh(
        render_flex_bvh.lower,
        render_flex_bvh.upper,
        group,
        leaf_size=2,
        group_ids=tuple(range(nworld)),
    )
    render_flex_bvh.bvh.refit()
    return render_flex_bvh


def _flex_plan_face_count(plan: _FlexSurfacePlan) -> int:
    if plan.dim == 2:
        return 2 * plan.elem_count + 2 * plan.shell_count
    return plan.shell_count


@dataclasses.dataclass
class _FormalMesh:
    points: ek.EkArray
    indices: ek.EkArray
    bvh: _FormalBvh
    id: int


@dataclasses.dataclass(slots=True)
class _PackedRayAssetHostNode:
    lower: object
    upper: object
    left: int = -1
    right: int = -1
    escape: int = -1
    primitive_ids: tuple[int, ...] = ()


@dataclasses.dataclass(slots=True)
class _PackedRayAssetBvh:
    """Immutable, packed second-level BVHs owned by a RenderContext."""

    asset_count: int
    node_count: int
    primitive_count: int
    mesh_asset_id: ek.EkArray
    hfield_asset_id: ek.EkArray
    asset_root: ek.EkArray
    asset_node_adr: ek.EkArray
    asset_node_num: ek.EkArray
    node_lower: ek.EkArray
    node_upper: ek.EkArray
    node_left: ek.EkArray
    node_right: ek.EkArray
    node_escape: ek.EkArray
    leaf_adr: ek.EkArray
    leaf_num: ek.EkArray
    primitive_id: ek.EkArray


def _aabb_surface_area(lower: object, upper: object) -> float:
    import numpy as np

    extent = np.maximum(np.asarray(upper, dtype=np.float64) - np.asarray(lower, dtype=np.float64), 0.0)
    return float(2.0 * (extent[0] * extent[1] + extent[1] * extent[2] + extent[2] * extent[0]))


def _build_binned_sah_topology(
    primitive_bounds: object,
    primitive_ids: object,
    leaf_size: int = 2,
) -> tuple[list[_PackedRayAssetHostNode], int]:
    """Build deterministic 8-bin SAH topology during render preparation."""

    import numpy as np

    bounds = np.asarray(primitive_bounds, dtype=np.float32).reshape((-1, 2, 3))
    ids = np.asarray(primitive_ids, dtype=np.int32).reshape(-1)
    if bounds.shape[0] != ids.shape[0] or bounds.shape[0] == 0:
        raise ValueError("packed ray asset requires one non-empty bound per primitive")
    if int(leaf_size) <= 0:
        raise ValueError(f"packed ray asset leaf_size must be positive, got {leaf_size}")

    nodes: list[_PackedRayAssetHostNode] = []

    def append_node(local_bounds: object, local_ids: object) -> int:
        local_bounds = np.asarray(local_bounds, dtype=np.float32).reshape((-1, 2, 3))
        local_ids = np.asarray(local_ids, dtype=np.int32).reshape(-1)
        node_id = len(nodes)
        nodes.append(
            _PackedRayAssetHostNode(
                lower=np.min(local_bounds[:, 0], axis=0).astype(np.float32),
                upper=np.max(local_bounds[:, 1], axis=0).astype(np.float32),
            )
        )
        if local_ids.shape[0] <= int(leaf_size):
            nodes[node_id].primitive_ids = tuple(int(value) for value in local_ids.tolist())
            return node_id

        centroids = 0.5 * (local_bounds[:, 0] + local_bounds[:, 1])
        best_cost = float("inf")
        best_axis = -1
        best_split = -1
        for axis in range(3):
            axis_min = float(np.min(centroids[:, axis]))
            axis_max = float(np.max(centroids[:, axis]))
            extent = axis_max - axis_min
            if extent <= 1.0e-12:
                continue
            bin_ids = np.minimum(
                7,
                np.floor((centroids[:, axis] - axis_min) * (8.0 / extent)).astype(np.int32),
            )
            for split in range(7):
                left_mask = bin_ids <= split
                right_mask = ~left_mask
                if not np.any(left_mask) or not np.any(right_mask):
                    continue
                left_bounds = local_bounds[left_mask]
                right_bounds = local_bounds[right_mask]
                cost = (
                    _aabb_surface_area(
                        np.min(left_bounds[:, 0], axis=0),
                        np.max(left_bounds[:, 1], axis=0),
                    )
                    * float(left_bounds.shape[0])
                    + _aabb_surface_area(
                        np.min(right_bounds[:, 0], axis=0),
                        np.max(right_bounds[:, 1], axis=0),
                    )
                    * float(right_bounds.shape[0])
                )
                if cost < best_cost:
                    best_cost = cost
                    best_axis = axis
                    best_split = split

        if best_axis < 0:
            order = np.argsort(centroids[:, 0], kind="stable")
            midpoint = local_ids.shape[0] // 2
            left_indices = order[:midpoint]
            right_indices = order[midpoint:]
        else:
            axis_min = float(np.min(centroids[:, best_axis]))
            axis_max = float(np.max(centroids[:, best_axis]))
            bin_ids = np.minimum(
                7,
                np.floor(
                    (centroids[:, best_axis] - axis_min)
                    * (8.0 / (axis_max - axis_min))
                ).astype(np.int32),
            )
            left_indices = np.flatnonzero(bin_ids <= best_split)
            right_indices = np.flatnonzero(bin_ids > best_split)
            if left_indices.size == 0 or right_indices.size == 0:
                order = np.argsort(centroids[:, best_axis], kind="stable")
                midpoint = local_ids.shape[0] // 2
                left_indices = order[:midpoint]
                right_indices = order[midpoint:]

        left = append_node(local_bounds[left_indices], local_ids[left_indices])
        right = append_node(local_bounds[right_indices], local_ids[right_indices])
        nodes[node_id].left = left
        nodes[node_id].right = right
        return node_id

    root = append_node(bounds, ids)

    def assign_escape(node_id: int, escape_id: int) -> None:
        nodes[node_id].escape = escape_id
        node = nodes[node_id]
        if node.left < 0:
            return
        assign_escape(node.left, node.right)
        assign_escape(node.right, escape_id)

    assign_escape(root, -1)
    return nodes, root


def _mesh_primitive_bounds(mjm: object, meshid: int) -> tuple[object, object]:
    import numpy as np

    meshid = int(meshid)
    vert_start = int(mjm.mesh_vertadr[meshid])
    vert_count = int(mjm.mesh_vertnum[meshid])
    face_start = int(mjm.mesh_faceadr[meshid])
    if hasattr(mjm, "mesh_facenum"):
        face_count = int(mjm.mesh_facenum[meshid])
    elif meshid + 1 < int(np.asarray(mjm.mesh_faceadr).shape[0]):
        face_count = int(mjm.mesh_faceadr[meshid + 1]) - face_start
    else:
        face_count = int(np.asarray(mjm.mesh_face).shape[0]) - face_start
    points = np.asarray(mjm.mesh_vert[vert_start : vert_start + vert_count], dtype=np.float32)
    faces = np.asarray(mjm.mesh_face[face_start : face_start + face_count], dtype=np.int32).reshape((-1, 3))
    if faces.shape[0] == 0:
        raise ValueError(f"referenced mesh asset {meshid} has no faces")
    triangles = points[faces]
    lower = np.min(triangles, axis=1)
    upper = np.max(triangles, axis=1)
    primitive_ids = np.arange(face_start, face_start + face_count, dtype=np.int32)
    return np.stack((lower, upper), axis=1), primitive_ids


def _hfield_primitive_bounds(mjm: object, hfieldid: int) -> tuple[object, object]:
    import numpy as np

    # Keep primitive ids in the encoding consumed by ``ray._ray_hfield_asset_bvh``:
    # ``cell_id * 2 + triangle_side``.  The packed bounds are built from the
    # original heightfield grid rather than the display mesh simplification.
    nr = int(mjm.hfield_nrow[hfieldid])
    nc = int(mjm.hfield_ncol[hfieldid])
    if nr < 2 or nc < 2:
        raise ValueError(f"formal hfield BVH requires at least a 2x2 grid, got {nr}x{nc}")
    size = np.asarray(mjm.hfield_size[hfieldid], dtype=np.float32)
    address = int(mjm.hfield_adr[hfieldid])
    data = np.asarray(
        mjm.hfield_data[address : address + nr * nc], dtype=np.float32
    ).reshape((nr, nc))
    dx = 2.0 * float(size[0]) / float(nc - 1)
    dy = 2.0 * float(size[1]) / float(nr - 1)
    lower_values: list[np.ndarray] = []
    upper_values: list[np.ndarray] = []
    primitive_values: list[int] = []
    for row in range(nr - 1):
        for column in range(nc - 1):
            x0 = dx * float(column) - float(size[0])
            x1 = dx * float(column + 1) - float(size[0])
            y0 = dy * float(row) - float(size[1])
            y1 = dy * float(row + 1) - float(size[1])
            z00 = float(data[row, column]) * float(size[2])
            z10 = float(data[row, column + 1]) * float(size[2])
            z11 = float(data[row + 1, column + 1]) * float(size[2])
            z01 = float(data[row + 1, column]) * float(size[2])
            cell_id = row * (nc - 1) + column
            lower_values.extend(
                (
                    np.asarray((x0, y0, min(z00, z10, z11)), dtype=np.float32),
                    np.asarray((x0, y0, min(z00, z11, z01)), dtype=np.float32),
                )
            )
            upper_values.extend(
                (
                    np.asarray((x1, y1, max(z00, z10, z11)), dtype=np.float32),
                    np.asarray((x1, y1, max(z00, z11, z01)), dtype=np.float32),
                )
            )
            primitive_values.extend((2 * cell_id, 2 * cell_id + 1))
    lower = np.asarray(lower_values, dtype=np.float32)
    upper = np.asarray(upper_values, dtype=np.float32)
    primitive_ids = np.asarray(primitive_values, dtype=np.int32)
    return np.stack((lower, upper), axis=1), primitive_ids


def _empty_packed_ray_asset_bvh(device: str, mesh_count: int, hfield_count: int) -> _PackedRayAssetBvh:
    import numpy as np

    return _PackedRayAssetBvh(
        asset_count=0,
        node_count=0,
        primitive_count=0,
        mesh_asset_id=ek.array(np.full((max(mesh_count, 1),), -1, dtype=np.int32), dtype=ek.int32, device=device),
        hfield_asset_id=ek.array(np.full((max(hfield_count, 1),), -1, dtype=np.int32), dtype=ek.int32, device=device),
        asset_root=ek.array(np.asarray([-1], dtype=np.int32), dtype=ek.int32, device=device),
        asset_node_adr=ek.array(np.asarray([0], dtype=np.int32), dtype=ek.int32, device=device),
        asset_node_num=ek.array(np.asarray([0], dtype=np.int32), dtype=ek.int32, device=device),
        node_lower=ek.array(np.zeros((1, 3), dtype=np.float32), dtype=ek.vec3, device=device),
        node_upper=ek.array(np.zeros((1, 3), dtype=np.float32), dtype=ek.vec3, device=device),
        node_left=ek.array(np.asarray([-1], dtype=np.int32), dtype=ek.int32, device=device),
        node_right=ek.array(np.asarray([-1], dtype=np.int32), dtype=ek.int32, device=device),
        node_escape=ek.array(np.asarray([-1], dtype=np.int32), dtype=ek.int32, device=device),
        leaf_adr=ek.array(np.asarray([-1], dtype=np.int32), dtype=ek.int32, device=device),
        leaf_num=ek.array(np.asarray([0], dtype=np.int32), dtype=ek.int32, device=device),
        primitive_id=ek.array(np.asarray([0], dtype=np.int32), dtype=ek.int32, device=device),
    )


def build_packed_ray_asset_bvh(
    mjm: object,
    enabled_geom_ids: object,
    device: str,
) -> _PackedRayAssetBvh:
    """Build one immutable packed BVH inventory for enabled mesh/hfield assets."""

    import numpy as np

    mesh_count = int(getattr(mjm, "nmesh", 0))
    hfield_count = int(getattr(mjm, "nhfield", 0))
    mesh_asset_id = np.full((max(mesh_count, 1),), -1, dtype=np.int32)
    hfield_asset_id = np.full((max(hfield_count, 1),), -1, dtype=np.int32)
    geom_type = np.asarray(getattr(mjm, "geom_type"), dtype=np.int32).reshape(-1)
    geom_dataid = np.asarray(getattr(mjm, "geom_dataid"), dtype=np.int32)
    if geom_dataid.ndim > 1:
        geom_dataid = geom_dataid[0]

    assets: list[tuple[str, int, object, object]] = []
    for geomid_value in np.asarray(enabled_geom_ids, dtype=np.int32).reshape(-1).tolist():
        geomid = int(geomid_value)
        kind = int(geom_type[geomid])
        if kind == GeomType.MESH:
            dataid = int(geom_dataid[geomid])
            if dataid < 0 or dataid >= mesh_count:
                raise ValueError(f"enabled mesh geom {geomid} has invalid mesh asset {dataid}")
            if mesh_asset_id[dataid] < 0:
                bounds, primitive_ids = _mesh_primitive_bounds(mjm, dataid)
                mesh_asset_id[dataid] = len(assets)
                assets.append(("mesh", dataid, bounds, primitive_ids))
        elif kind == GeomType.HFIELD:
            dataid = int(geom_dataid[geomid])
            if dataid < 0 or dataid >= hfield_count:
                raise ValueError(f"enabled hfield geom {geomid} has invalid hfield asset {dataid}")
            if hfield_asset_id[dataid] < 0:
                bounds, primitive_ids = _hfield_primitive_bounds(mjm, dataid)
                hfield_asset_id[dataid] = len(assets)
                assets.append(("hfield", dataid, bounds, primitive_ids))

    if not assets:
        return _empty_packed_ray_asset_bvh(device, mesh_count, hfield_count)

    packed_nodes: list[_PackedRayAssetHostNode] = []
    asset_root: list[int] = []
    asset_node_adr: list[int] = []
    asset_node_num: list[int] = []
    for _kind, _dataid, bounds, primitive_ids in assets:
        local_nodes, local_root = _build_binned_sah_topology(bounds, primitive_ids)
        node_offset = len(packed_nodes)
        asset_root.append(node_offset + local_root)
        asset_node_adr.append(node_offset)
        asset_node_num.append(len(local_nodes))
        for node in local_nodes:
            packed_nodes.append(
                _PackedRayAssetHostNode(
                    lower=node.lower,
                    upper=node.upper,
                    left=node.left + node_offset if node.left >= 0 else -1,
                    right=node.right + node_offset if node.right >= 0 else -1,
                    escape=node.escape + node_offset if node.escape >= 0 else -1,
                    primitive_ids=node.primitive_ids,
                )
            )

    node_lower = np.asarray([node.lower for node in packed_nodes], dtype=np.float32)
    node_upper = np.asarray([node.upper for node in packed_nodes], dtype=np.float32)
    node_left = np.asarray([node.left for node in packed_nodes], dtype=np.int32)
    node_right = np.asarray([node.right for node in packed_nodes], dtype=np.int32)
    node_escape = np.asarray([node.escape for node in packed_nodes], dtype=np.int32)
    leaf_adr = np.full((len(packed_nodes),), -1, dtype=np.int32)
    leaf_num = np.zeros((len(packed_nodes),), dtype=np.int32)
    primitive_payload: list[int] = []
    for node_id, node in enumerate(packed_nodes):
        if node.left < 0:
            leaf_adr[node_id] = len(primitive_payload)
            leaf_num[node_id] = len(node.primitive_ids)
            primitive_payload.extend(node.primitive_ids)

    return _PackedRayAssetBvh(
        asset_count=len(assets),
        node_count=len(packed_nodes),
        primitive_count=len(primitive_payload),
        mesh_asset_id=ek.array(mesh_asset_id, dtype=ek.int32, device=device),
        hfield_asset_id=ek.array(hfield_asset_id, dtype=ek.int32, device=device),
        asset_root=ek.array(np.asarray(asset_root, dtype=np.int32), dtype=ek.int32, device=device),
        asset_node_adr=ek.array(np.asarray(asset_node_adr, dtype=np.int32), dtype=ek.int32, device=device),
        asset_node_num=ek.array(np.asarray(asset_node_num, dtype=np.int32), dtype=ek.int32, device=device),
        node_lower=ek.array(node_lower, dtype=ek.vec3, device=device),
        node_upper=ek.array(node_upper, dtype=ek.vec3, device=device),
        node_left=ek.array(node_left, dtype=ek.int32, device=device),
        node_right=ek.array(node_right, dtype=ek.int32, device=device),
        node_escape=ek.array(node_escape, dtype=ek.int32, device=device),
        leaf_adr=ek.array(leaf_adr, dtype=ek.int32, device=device),
        leaf_num=ek.array(leaf_num, dtype=ek.int32, device=device),
        primitive_id=ek.array(np.asarray(primitive_payload, dtype=np.int32), dtype=ek.int32, device=device),
    )


def _validate_bvh_options(constructor: str, leaf_size: int) -> int:
    if constructor != "sah":
        raise ValueError(f"formal BVH only supports constructor='sah', got {constructor!r}")
    leaf_size = int(leaf_size)
    if leaf_size <= 0:
        raise ValueError(f"formal BVH leaf_size must be positive, got {leaf_size}")
    return leaf_size


def _append_sah_materialized_tree(
    lower: ek.EkArray,
    upper: ek.EkArray,
    group_count: int,
    leaf_stride: int,
    leaf_size: int,
    nodes: list[_MaterializedBvhNode],
) -> int:
    """Build one binned-SAH topology shared by every group.

    Warp requests the formal scene and resource BVHs with ``constructor="sah"``;
    the topology is shared by all groups, so each split uses the union of a
    leaf's bounds over the groups.  A spatially sorted split keeps a ray from
    visiting unrelated subtrees, which the midpoint split over the leaf order
    does not guarantee.
    """

    import numpy as np

    lower_np = np.asarray(lower.numpy(), dtype=np.float32).reshape((group_count, leaf_stride, 3))
    upper_np = np.asarray(upper.numpy(), dtype=np.float32).reshape((group_count, leaf_stride, 3))
    bounds = np.stack((np.min(lower_np, axis=0), np.max(upper_np, axis=0)), axis=1)
    packed_nodes, root = _build_binned_sah_topology(
        bounds,
        np.arange(leaf_stride, dtype=np.int32),
        leaf_size,
    )
    for node in packed_nodes:
        nodes.append(
            _MaterializedBvhNode(
                left=node.left,
                right=node.right,
                leaves=tuple(node.primitive_ids),
            )
        )
    return root


def _build_bvh_level_schedule(
    nodes: list[_MaterializedBvhNode],
    local_root: int,
) -> tuple[list[int], list[int], tuple[int, ...]]:
    # Depths come from the root so the schedule does not depend on the node
    # order a builder happens to emit: SAH emits parents before children while
    # a recursive midpoint split emits children first.
    depths = [0] * len(nodes)

    def assign_depth(node_id: int) -> int:
        node = nodes[node_id]
        if node.left < 0:
            return 0
        depth = 1 + max(assign_depth(node.left), assign_depth(node.right))
        depths[node_id] = depth
        return depth

    max_depth = assign_depth(local_root)

    level_nodes: list[int] = []
    level_offsets = [0]
    for depth in range(1, max_depth + 1):
        level_nodes.extend(node_id for node_id, node_depth in enumerate(depths) if node_depth == depth)
        level_offsets.append(len(level_nodes))
    return level_nodes, level_offsets, tuple(level_offsets)


def _build_bvh_escape_links(
    nodes: list[_MaterializedBvhNode],
    local_root: int,
) -> list[int]:
    node_escape = [-1] * len(nodes)

    def assign(node_id: int, escape_id: int) -> None:
        node_escape[node_id] = escape_id
        node = nodes[node_id]
        if node.leaves:
            return
        assign(node.left, node.right)
        assign(node.right, escape_id)

    assign(local_root, -1)
    return node_escape


def _materialize_bvh(
    lower: ek.EkArray,
    upper: ek.EkArray,
    group: ek.EkArray,
    leaf_size: int,
    group_ids: tuple[int, ...],
    resource_id: int | None = None,
) -> _FormalBvh:
    group_count = len(group_ids)
    if group_count <= 0:
        raise ValueError("formal BVH requires at least one group")
    if len(lower.shape) != 1 or len(upper.shape) != 1 or len(group.shape) != 1:
        raise ValueError("formal BVH leaf arrays must be one-dimensional")
    if lower.shape != upper.shape or lower.shape != group.shape:
        raise ValueError("formal BVH leaf arrays must have matching shapes")
    if int(lower.shape[0]) % group_count != 0:
        raise ValueError("formal BVH groups must have equal leaf counts")
    leaf_stride = int(lower.shape[0]) // group_count
    if leaf_stride <= 0:
        raise ValueError("formal BVH groups must contain at least one leaf")

    nodes: list[_MaterializedBvhNode] = []
    local_root = _append_sah_materialized_tree(
        lower,
        upper,
        group_count,
        leaf_stride,
        leaf_size,
        nodes,
    )
    roots = [group_index * len(nodes) + local_root for group_index in range(group_count)]

    node_left = [node.left for node in nodes]
    node_right = [node.right for node in nodes]
    node_escape = _build_bvh_escape_links(nodes, local_root)
    leaf_adr: list[int] = []
    leaf_num: list[int] = []
    leaf_ids: list[int] = []
    for node in nodes:
        if node.leaves:
            leaf_adr.append(len(leaf_ids))
            leaf_num.append(len(node.leaves))
            leaf_ids.extend(node.leaves)
        else:
            leaf_adr.append(-1)
            leaf_num.append(0)
    level_nodes, level_offsets, level_offsets_tuple = _build_bvh_level_schedule(nodes, local_root)

    if resource_id is None:
        resource_id = next(_RESOURCE_IDS)
    group_roots = ek.array(
        roots,
        dtype=ek.int32,
        device=lower.device,
    )
    return _FormalBvh(
        lower=lower,
        upper=upper,
        group=group,
        node_lower=ek.zeros((group_count * len(nodes),), dtype=ek.vec3, device=lower.device),
        node_upper=ek.zeros((group_count * len(nodes),), dtype=ek.vec3, device=lower.device),
        node_left=ek.array(node_left, dtype=ek.int32, device=lower.device),
        node_right=ek.array(node_right, dtype=ek.int32, device=lower.device),
        node_escape=ek.array(node_escape, dtype=ek.int32, device=lower.device),
        leaf_adr=ek.array(leaf_adr, dtype=ek.int32, device=lower.device),
        leaf_num=ek.array(leaf_num, dtype=ek.int32, device=lower.device),
        leaf_ids=ek.array(leaf_ids, dtype=ek.int32, device=lower.device),
        level_adr=ek.array(level_offsets, dtype=ek.int32, device=lower.device),
        level_nodes=ek.array(level_nodes, dtype=ek.int32, device=lower.device),
        group_roots=group_roots,
        group_count=group_count,
        leaf_stride=leaf_stride,
        level_offsets=level_offsets_tuple,
        id=int(resource_id),
    )


def _build_mesh_resource(
    points: object,
    indices: object,
    constructor: str,
    leaf_size: int,
    device: str,
) -> tuple[_FormalMesh, ek.vec3]:
    import numpy as np

    leaf_size = _validate_bvh_options(constructor, leaf_size)
    points = np.asarray(points, dtype=np.float32).reshape((-1, 3))
    indices = np.asarray(indices, dtype=np.int32).reshape(-1)
    pmin = np.min(points, axis=0)
    pmax = np.max(points, axis=0)
    if indices.size % 3 != 0:
        raise ValueError("formal mesh indices must contain complete triangles")
    triangle_count = indices.size // 3
    points_array = ek.array(points, dtype=ek.vec3, device=device)
    indices_array = ek.array(indices, dtype=ek.int32, device=device)
    lower_array = ek.array.empty((triangle_count,), dtype=ek.vec3, device=device)
    upper_array = ek.array.empty((triangle_count,), dtype=ek.vec3, device=device)
    group_array = ek.zeros((triangle_count,), dtype=ek.int32, device=device)
    ek.launch(
        _compute_mesh_triangle_bounds,
        args=[points_array, indices_array, lower_array, upper_array],
        device=device,
        dim=triangle_count,
    )
    resource_id = next(_RESOURCE_IDS)
    mesh_bvh = _materialize_bvh(
        lower_array,
        upper_array,
        group_array,
        leaf_size,
        (0,),
        resource_id=resource_id,
    )
    mesh_bvh.refit()
    mesh = _FormalMesh(points_array, indices_array, mesh_bvh, int(resource_id))
    return mesh, ek.vec3(0.5 * (pmax - pmin))


def build_mesh_bvh(
    mjm,
    meshid: int,
    constructor: str = "sah",
    leaf_size: int = 2,
    *,
    device: str = ek.device.cpu,
) -> tuple[_FormalMesh, ek.vec3]:
    """Build a formal materialized BVH from one MuJoCo mesh asset."""
    import numpy as np

    meshid = int(meshid)
    v_start = int(mjm.mesh_vertadr[meshid])
    v_end = v_start + int(mjm.mesh_vertnum[meshid])
    points = np.asarray(mjm.mesh_vert[v_start:v_end], dtype=np.float32)
    f_start = int(mjm.mesh_faceadr[meshid])
    if meshid + 1 >= int(mjm.mesh_faceadr.shape[0]):
        f_end = int(mjm.mesh_face.shape[0])
    else:
        f_end = int(mjm.mesh_faceadr[meshid + 1])
    indices = np.asarray(mjm.mesh_face[f_start:f_end], dtype=np.int32).reshape(-1)
    return _build_mesh_resource(points, indices, constructor, leaf_size, device)


def _optimize_hfield_mesh(
    data: object,
    nr: int,
    nc: int,
    sx: float,
    sy: float,
    sz_scale: float,
    width: float,
    height: float,
) -> tuple[object, object]:
    """Merge coplanar heightfield cells before constructing the BVH mesh."""
    import numpy as np

    data = np.asarray(data, dtype=np.float32)
    points_map: dict[tuple[int, int], int] = {}
    points_list: list[list[float]] = []
    indices_list: list[int] = []

    def get_point_index(row: int, column: int) -> int:
        key = (row, column)
        if key in points_map:
            return points_map[key]
        point_id = len(points_list)
        points_list.append(
            [
                sx * (float(column) / width - 1.0),
                sy * (float(row) / height - 1.0),
                float(data[row, column]) * sz_scale,
            ]
        )
        points_map[key] = point_id
        return point_id

    visited = np.zeros((nr - 1, nc - 1), dtype=bool)

    for row in range(nr - 1):
        for column in range(nc - 1):
            if visited[row, column]:
                continue

            z00 = data[row, column]
            z01 = data[row, column + 1]
            z10 = data[row + 1, column]
            z11 = data[row + 1, column + 1]
            if abs((z00 + z11) - (z01 + z10)) >= 1.0e-5:
                i00 = get_point_index(row, column)
                i01 = get_point_index(row, column + 1)
                i10 = get_point_index(row + 1, column)
                i11 = get_point_index(row + 1, column + 1)
                indices_list.extend((i00, i01, i11, i00, i11, i10))
                visited[row, column] = True
                continue

            slope_x = z01 - z00
            slope_y = z10 - z00
            span_x = 1
            span_y = 1

            def fits_plane(test_row: int, test_column: int) -> bool:
                if test_row >= nr - 1 or test_column >= nc - 1:
                    return False
                cz00 = data[test_row, test_column]
                cz01 = data[test_row, test_column + 1]
                cz10 = data[test_row + 1, test_column]
                cz11 = data[test_row + 1, test_column + 1]
                if abs((cz00 + cz11) - (cz01 + cz10)) >= 1.0e-5:
                    return False
                expected = z00 + (test_row - row) * slope_y + (test_column - column) * slope_x
                if abs(cz00 - expected) >= 1.0e-5:
                    return False
                return abs(cz01 - cz00 - slope_x) < 1.0e-5 and abs(cz10 - cz00 - slope_y) < 1.0e-5

            while column + span_x < nc - 1 and not visited[row, column + span_x] and fits_plane(row, column + span_x):
                span_x += 1

            while row + span_y < nr - 1:
                if all(
                    not visited[row + span_y, column + offset]
                    and fits_plane(row + span_y, column + offset)
                    for offset in range(span_x)
                ):
                    span_y += 1
                else:
                    break

            visited[row : row + span_y, column : column + span_x] = True
            top_left = get_point_index(row, column)
            top_right = get_point_index(row, column + span_x)
            bottom_left = get_point_index(row + span_y, column)
            bottom_right = get_point_index(row + span_y, column + span_x)
            indices_list.extend((top_left, top_right, bottom_right, top_left, bottom_right, bottom_left))

    return np.asarray(points_list, dtype=np.float32), np.asarray(indices_list, dtype=np.int32)


def _build_hfield_mesh_arrays(mjm, hfieldid: int) -> tuple[object, object]:
    import numpy as np

    nr = int(mjm.hfield_nrow[hfieldid])
    nc = int(mjm.hfield_ncol[hfieldid])
    if nr < 2 or nc < 2:
        raise ValueError(f"formal hfield BVH requires at least a 2x2 grid, got {nr}x{nc}")
    size = np.asarray(mjm.hfield_size[hfieldid], dtype=np.float32)
    address = int(mjm.hfield_adr[hfieldid])
    data = np.asarray(mjm.hfield_data[address : address + nr * nc], dtype=np.float32).reshape((nr, nc))
    return _optimize_hfield_mesh(
        data,
        nr,
        nc,
        float(size[0]),
        float(size[1]),
        float(size[2]),
        0.5 * max(nc - 1, 1),
        0.5 * max(nr - 1, 1),
    )


def build_hfield_bvh(
    mjm,
    hfieldid: int,
    constructor: str = "sah",
    leaf_size: int = 2,
    *,
    device: str = ek.device.cpu,
) -> tuple[_FormalMesh, ek.vec3]:
    """Build a formal materialized BVH from one MuJoCo heightfield asset."""
    points, indices = _build_hfield_mesh_arrays(mjm, int(hfieldid))
    return _build_mesh_resource(points, indices, constructor, leaf_size, device)


def build_flex_bvh(
    mjm,
    mjd,
    nworld: int,
    flex_id: int,
    constructor: str = "sah",
    leaf_size: int = 2,
    *,
    device: str = ek.device.cpu,
) -> tuple[_FormalMesh, ek.EkArray, ek.EkArray, ek.EkArray, int]:
    """Build one formal flex surface and its materialized BVH on ``device``."""

    nworld = int(nworld)
    flex_id = int(flex_id)
    leaf_size = _validate_bvh_options(constructor, leaf_size)
    if nworld <= 0:
        raise ValueError(f"formal flex BVH requires positive nworld, got {nworld}")
    if flex_id < 0 or flex_id >= int(mjm.nflex):
        raise ValueError(f"formal flex BVH flex_id out of range: {flex_id}")

    flex_dim_value = int(mjm.flex_dim[flex_id])
    nelem = int(mjm.flex_elemnum[flex_id])
    nshell = int(mjm.flex_shellnum[flex_id])
    if flex_dim_value == 2:
        nface = 2 * nelem + 2 * nshell
    elif flex_dim_value == 3:
        nface = nshell
    else:
        raise NotImplementedError(f"formal flex BVH only supports flex_dim 2 or 3, got {flex_dim_value}")
    if nface <= 0:
        raise ValueError(f"formal flex BVH requires at least one face, got {nface}")

    flex_dim = ek.array(mjm.flex_dim, dtype=ek.int32, device=device)
    flex_elemadr = ek.array(mjm.flex_elemadr, dtype=ek.int32, device=device)
    flex_elemnum = ek.array(mjm.flex_elemnum, dtype=ek.int32, device=device)
    flex_elem = ek.array(mjm.flex_elem, dtype=ek.int32, device=device)
    flex_elemdataadr = ek.array(mjm.flex_elemdataadr, dtype=ek.int32, device=device)
    flex_vertadr = ek.array(mjm.flex_vertadr, dtype=ek.int32, device=device)
    flex_shell = ek.array(mjm.flex_shell, dtype=ek.int32, device=device)
    flexvert_xpos = ek.array(mjd.flexvert_xpos[None, :, :], dtype=ek.vec3, device=device)

    nflexvert = int(mjm.nflexvert)
    face_count = nworld * nface
    face_point = ek.array.empty((face_count * 3,), dtype=ek.vec3, device=device)
    face_index = ek.array.empty((face_count * 3,), dtype=ek.int32, device=device)
    group = ek.array.empty((face_count,), dtype=ek.int32, device=device)
    flexvert_norm = ek.zeros((nworld, nflexvert), dtype=ek.vec3, device=device)

    ek.launch(
        accumulate_flex_vertex_normals,
        args=[
            int(mjm.nflex),
            flex_dim,
            flex_vertadr,
            flex_elemadr,
            flex_elemnum,
            flex_elemdataadr,
            flex_elem,
            flexvert_xpos,
            flexvert_norm,
        ],
        device=device,
        dim=(nworld, int(mjm.nflexelem)),
    )
    ek.launch(
        normalize_vertex_normals,
        args=[flexvert_norm],
        device=device,
        dim=(nworld, nflexvert),
    )

    elem_adr = int(mjm.flex_elemdataadr[flex_id])
    shell_adr = int(mjm.flex_shelldataadr[flex_id])
    vert_adr = int(mjm.flex_vertadr[flex_id])
    radius = float(mjm.flex_radius[flex_id])
    if flex_dim_value == 2:
        ek.launch(
            _build_flex_2d_elements,
            args=[
                flex_elem,
                flexvert_xpos,
                flexvert_norm,
                elem_adr,
                vert_adr,
                0,
                radius,
                nface,
                face_point,
                face_index,
                group,
            ],
            device=device,
            dim=(nworld, nelem),
        )
        ek.launch(
            _build_flex_2d_sides,
            args=[
                flex_shell,
                flexvert_xpos,
                flexvert_norm,
                shell_adr,
                vert_adr,
                2 * nelem,
                radius,
                nface,
                face_point,
                face_index,
                group,
            ],
            device=device,
            dim=(nworld, nshell),
        )
    else:
        ek.launch(
            _build_flex_3d_shells,
            args=[
                flex_shell,
                flexvert_xpos,
                shell_adr,
                vert_adr,
                0,
                nface,
                face_point,
                face_index,
                group,
            ],
            device=device,
            dim=(nworld, nshell),
        )

    lower = ek.array.empty((face_count,), dtype=ek.vec3, device=device)
    upper = ek.array.empty((face_count,), dtype=ek.vec3, device=device)
    ek.launch(
        _compute_mesh_triangle_bounds,
        args=[face_point, face_index, lower, upper],
        device=device,
        dim=face_count,
    )
    resource_id = next(_RESOURCE_IDS)
    mesh_bvh = _materialize_bvh(
        lower,
        upper,
        group,
        leaf_size,
        tuple(range(nworld)),
        resource_id=resource_id,
    )
    mesh_bvh.refit()
    flex_mesh = _FormalMesh(face_point, face_index, mesh_bvh, int(resource_id))
    group_root = ek.array.empty((nworld,), dtype=ek.int32, device=device)
    ek.launch(
        compute_mesh_group_roots,
        args=[mesh_bvh.group_roots, group_root],
        device=device,
        dim=nworld,
    )
    return flex_mesh, face_point, flex_shell, group_root, nface


def _scene_input_arrays(mjm, mjd, nworld: int, device: str) -> tuple[ek.EkArray, ...]:
    import numpy as np

    geom_type = ek.array(np.asarray(mjm.geom_type, dtype=np.int32), dtype=ek.int32, device=device)
    geom_dataid = ek.array(
        np.tile(np.asarray(mjm.geom_dataid, dtype=np.int32), (nworld, 1)),
        dtype=ek.int32,
        device=device,
    )
    geom_size = ek.array(
        np.tile(np.asarray(mjm.geom_size, dtype=np.float32)[np.newaxis, :, :], (nworld, 1, 1)),
        dtype=ek.vec3,
        device=device,
    )
    geom_xpos = ek.array(
        np.tile(np.asarray(mjd.geom_xpos, dtype=np.float32)[np.newaxis, :, :], (nworld, 1, 1)),
        dtype=ek.vec3,
        device=device,
    )
    geom_xmat = ek.array(
        np.tile(
            np.asarray(mjd.geom_xmat, dtype=np.float32).reshape((int(mjm.ngeom), 3, 3))[np.newaxis, :, :, :],
            (nworld, 1, 1, 1),
        ),
        dtype=ek.mat33,
        device=device,
    )
    return geom_type, geom_dataid, geom_size, geom_xpos, geom_xmat


def _build_scene_bvh_from_arrays(
    geom_type: ek.EkArray,
    geom_dataid: ek.EkArray,
    geom_size: ek.EkArray,
    geom_xpos: ek.EkArray,
    geom_xmat: ek.EkArray,
    rc,
    nworld: int,
) -> None:
    nworld = int(nworld)
    bvh_ngeom = int(rc.bvh_ngeom)
    if nworld <= 0 or bvh_ngeom <= 0:
        raise ValueError(f"formal scene BVH requires positive nworld and bvh_ngeom, got {nworld}, {bvh_ngeom}")
    if int(getattr(rc, "bvh_nflexgeom", 0)) != 0:
        raise NotImplementedError("formal scene BVH flex resource is not implemented")

    device = rc.lower.device
    ek.launch(
        _compute_bvh_bounds,
        args=[
            geom_type,
            geom_dataid,
            geom_size,
            geom_xpos,
            geom_xmat,
            bvh_ngeom,
            rc.enabled_geom_ids,
            rc.mesh_bounds_size,
            rc.hfield_bounds_size,
            rc.lower,
            rc.upper,
            rc.group,
        ],
        device=device,
        dim=(nworld, bvh_ngeom),
    )
    bvh = _materialize_bvh(
        rc.lower,
        rc.upper,
        rc.group,
        leaf_size=1,
        group_ids=tuple(range(nworld)),
    )
    bvh.refit()
    rc.bvh = bvh
    rc.bvh_id = bvh.id
    ek.launch(
        compute_bvh_group_roots,
        args=[bvh.group_roots, rc.group_root],
        device=device,
        dim=nworld,
    )


def build_scene_bvh(mjm, mjd, rc, nworld: int) -> None:
    """Build a formal materialized BVH from MuJoCo host scene arrays."""

    arrays = _scene_input_arrays(mjm, mjd, int(nworld), rc.lower.device)
    _build_scene_bvh_from_arrays(*arrays, rc, int(nworld))


def build_scene_bvh_from_formal(m, d, rc) -> None:
    """Build a formal materialized BVH from formal Model/Data device arrays."""

    _build_scene_bvh_from_arrays(
        m.geom_type,
        m.geom_dataid,
        m.geom_size,
        d.geom_xpos,
        d.geom_xmat,
        rc,
        int(d.nworld),
    )


def refit_scene_bvh(m, d, rc) -> None:
    """Refit scene leaf bounds and the existing formal materialized topology."""
    if int(getattr(rc, "bvh_ngeom", 0)) == 0:
        return
    if not isinstance(rc.bvh, _FormalBvh):
        raise TypeError("formal scene BVH must be built by build_scene_bvh before refit")
    if int(getattr(rc, "bvh_nflexgeom", 0)) != 0:
        raise NotImplementedError("formal scene BVH flex resource is not implemented")

    device = d.geom_xpos.device
    bvh_ngeom = int(rc.bvh_ngeom)
    ek.launch(
        _compute_bvh_bounds,
        args=[
            m.geom_type,
            m.geom_dataid,
            m.geom_size,
            d.geom_xpos,
            d.geom_xmat,
            bvh_ngeom,
            rc.enabled_geom_ids,
            rc.mesh_bounds_size,
            rc.hfield_bounds_size,
            rc.lower,
            rc.upper,
            rc.group,
        ],
        device=device,
        dim=(int(d.nworld), bvh_ngeom),
    )
    rc.bvh.refit()


def refit_render_flex_bvh(mjm: object, d: object, rc) -> None:
    """Rebuild the concatenated flex render faces and refit their BVH.

    Mirrors Warp's ``refit_flex_bvh``: the per-vertex normals are recomputed
    locally, every dimension 2/3 flex face block is rebuilt from the current
    ``flexvert_xpos``, and the shared topology is refit.  Flexes that could not
    be materialized (dimension 1, or a context built without a flex BVH) keep
    the staged brute-force scan as an equivalent fallback.
    """

    render_flex_bvh = getattr(rc, "render_flex_bvh", None)
    if render_flex_bvh is None:
        return
    device = str(rc.device)
    nworld = int(getattr(d, "nworld", 0))
    flexvert_xpos = getattr(d, "flexvert_xpos")
    flexvert_norm = ek.zeros((nworld, int(flexvert_xpos.shape[1])), dtype=ek.vec3, device=device)
    _launch_flex_vertex_normals(mjm, nworld, device, flexvert_xpos, flexvert_norm)
    _launch_flex_surface_faces(render_flex_bvh, nworld, device, flexvert_xpos, flexvert_norm)
    ek.launch(
        _compute_mesh_triangle_bounds,
        args=[
            render_flex_bvh.face_point,
            render_flex_bvh.face_index,
            render_flex_bvh.lower,
            render_flex_bvh.upper,
        ],
        device=device,
        dim=nworld * render_flex_bvh.total_faces,
    )
    render_flex_bvh.bvh.refit()


def refit_flex_bvh(m, d, rc) -> None:
    """Refit the flex BVH resources owned by a render context."""

    refit_render_flex_bvh(m, d, rc)


def refit_bvh(m: Model, d: Data, rc: RenderContext) -> None:
    """Refit the dynamic BVH structures in the render context."""

    refit_scene_bvh(m, d, rc)
    if int(getattr(m, "nflex", 0)) > 0:
        refit_flex_bvh(m, d, rc)
