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

from collections.abc import Sequence
import warnings
from typing import TYPE_CHECKING

import ektro as ek
import numpy as np

if TYPE_CHECKING:
    import mujoco

from mujoco_ektro._src import bvh
from mujoco_ektro._src import smooth
from mujoco_ektro._src.ray import ray_flex_surface
from mujoco_ektro._src.ray import rays
from mujoco_ektro._src.ray import _ray_camera_ray
from mujoco_ektro._src.ray import _ray_model_wid
from mujoco_ektro._src.ray import _rays_surface
from mujoco_ektro._src.render_util import _precompute_camera_rays
from mujoco_ektro._src.render_util import compute_ray
from mujoco_ektro._src.smooth import camlight
from mujoco_ektro._src.types import Data
from mujoco_ektro._src.types import GeomType
from mujoco_ektro._src.types import Model
from mujoco_ektro._src.types import PI
from mujoco_ektro._src.types import ObjType
from mujoco_ektro._src.types import vec6
from mujoco_ektro._src.types import RenderContext


MAX_SHININESS = 128.0
DEFAULT_MAT_SHININESS_EXPONENT = 0.5 * MAX_SHININESS
DEFAULT_MAT_SPECULAR = 0.5
DEFAULT_MAT_EMISSION = 0.0
NO_LIGHT_AMBIENT_FALLBACK = 0.3


def sample_texture(
    geom_type: ek.EkArray,
    mesh_faceadr: ek.EkArray,
    geom_id: int,
    tex_repeat: ek.vec2,
    tex: object,
    pos: ek.vec3,
    rot: ek.mat33,
    mesh_facetexcoord: ek.EkArray,
    mesh_texcoord: ek.EkArray,
    mesh_texcoord_offsets: ek.EkArray,
    hit_point: ek.vec3,
    bary_u: float,
    bary_v: float,
    f: int,
    mesh_id: int,
) -> ek.vec3:
    """Sample one Ektro material texture using the reference UV convention.

    Ektro stores a texture as a converted ``(height, width, 4)`` array rather
    than a ``Texture2D`` handle.  The staged device renderer uses the same
    bilinear sampling logic in ``_sample_material_texture``; this host entry
    point keeps the canonical helper useful for callers that pass the
    ``_FormalTextureValue`` returned by ``create_warp_texture``.
    """
    geom_types = geom_type.numpy() if hasattr(geom_type, "numpy") else np.asarray(geom_type)
    if int(np.asarray(geom_types).reshape(-1)[geom_id]) == GeomType.PLANE:
        local = np.asarray(rot).reshape((3, 3)).T @ (
            np.asarray(hit_point).reshape(3) - np.asarray(pos).reshape(3)
        )
        uv = local[:2]
    elif int(np.asarray(geom_types).reshape(-1)[geom_id]) == GeomType.MESH:
        if f < 0 or mesh_id < 0:
            return ek.vec3(0.0, 0.0, 0.0)
        face_adr_values = mesh_faceadr.numpy() if hasattr(mesh_faceadr, "numpy") else np.asarray(mesh_faceadr)
        face_adr = int(np.asarray(face_adr_values).reshape(-1)[mesh_id]) + int(f)
        face_values = (
            mesh_facetexcoord.numpy()
            if hasattr(mesh_facetexcoord, "numpy")
            else np.asarray(mesh_facetexcoord)
        )
        face = face_values[face_adr]
        texcoord = mesh_texcoord.numpy() if hasattr(mesh_texcoord, "numpy") else np.asarray(mesh_texcoord)
        offsets = (
            mesh_texcoord_offsets.numpy()
            if hasattr(mesh_texcoord_offsets, "numpy")
            else np.asarray(mesh_texcoord_offsets)
        )
        uv0, uv1, uv2 = texcoord[int(offsets[mesh_id]) + face]
        uv = uv0 * bary_u + uv1 * bary_v + uv2 * (1.0 - bary_u - bary_v)
    else:
        uv = np.zeros(2, dtype=np.float32)

    uv = np.asarray(uv, dtype=np.float32) * np.asarray(tex_repeat, dtype=np.float32)
    uv -= np.floor(uv)
    tex_array = getattr(tex, "data", tex)
    tex_array = tex_array.numpy() if hasattr(tex_array, "numpy") else np.asarray(tex_array)
    height, width = tex_array.shape[:2]
    x = float(uv[0]) * float(max(width - 1, 0))
    y = float(uv[1]) * float(max(height - 1, 0))
    x0, y0 = int(np.floor(x)), int(np.floor(y))
    x1, y1 = min(x0 + 1, width - 1), min(y0 + 1, height - 1)
    tx, ty = x - x0, y - y0
    row0 = tex_array[y0, x0, :3] * (1.0 - tx) + tex_array[y0, x1, :3] * tx
    row1 = tex_array[y1, x0, :3] * (1.0 - tx) + tex_array[y1, x1, :3] * tx
    return ek.vec3(*(row0 * (1.0 - ty) + row1 * ty))


def _make_cast_ray(geom_ray_types: tuple[int, ...], first_hit: bool = False):
    """Build the reference ray-cast factory boundary for Ektro.

    Ektro's ray backend exposes the same primitive and BVH kernels through
    ``mujoco_ektro._src.ray`` but has no callable Texture2D/BVH query object
    equivalent to Warp's factory closure.  Keep the canonical factory and
    fail at the boundary instead of silently selecting a different algorithm.
    """
    del geom_ray_types, first_hit

    def cast_ray(*args, **kwargs):
        del args, kwargs
        raise NotImplementedError("Ektro ray factory requires the staged RenderContext path")

    return cast_ray


def _make_compute_lighting(cast_ray_first_hit):
    """Build the reference lighting factory boundary for Ektro."""
    del cast_ray_first_hit

    def compute_lighting(*args, **kwargs):
        del args, kwargs
        raise NotImplementedError("Ektro lighting factory requires the staged RenderContext path")

    return compute_lighting
MATERIAL_TEXTURE_ROLE = 1
TEXTURE_SKYBOX = 2
LIGHT_SPOT = 0
LIGHT_DIRECTIONAL = 1
DEG_TO_RAD = PI / 180.0



# The source megakernel is represented by backend-neutral stages.  Keep the
# status metadata explicit so callers can distinguish staged execution from the
# reference's single-kernel launch.




@ek.func
def _clamp_color(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


@ek.func
def _to_u8(value: float) -> ek.uint8:
    return ek.cast(ek.uint8, _clamp_color(value) * 255.0 + 0.5)


@ek.func
def _pack_rgb(color: ek.vec3) -> ek.uint32:
    red = ek.cast(ek.uint32, _to_u8(color[0]))
    green = ek.cast(ek.uint32, _to_u8(color[1]))
    blue = ek.cast(ek.uint32, _to_u8(color[2]))
    return (
        (ek.uint32(255) << ek.uint32(24))
        | (red << ek.uint32(16))
        | (green << ek.uint32(8))
        | blue
    )


@ek.func
def _mul_color(left: ek.vec3, right: ek.vec3) -> ek.vec3:
    return ek.vec3(
        left[0] * right[0],
        left[1] * right[1],
        left[2] * right[2],
    )


@ek.func
def _specular_color(
    normal: ek.vec3,
    light_direction: ek.vec3,
    view_direction: ek.vec3,
    light_specular: ek.vec3,
    material_specular: float,
    material_shininess: float,
) -> ek.vec3:
    half_direction = ek.math.normalize(light_direction + view_direction)
    ndoth = ek.math.max(0.0, ek.math.dot(normal, half_direction))
    weight = material_specular * ek.math.pow(
        ndoth, material_shininess * MAX_SHININESS
    )
    return light_specular * weight


@ek.func
def _planar_depth(
    distance: float,
    ray_direction: ek.vec3,
    camera_matrix: ek.mat33,
) -> float:
    camera_ray = ek.math.transpose(camera_matrix) @ ray_direction
    return distance * (-camera_ray[2])


@ek.func
def _texture_texel(
    tex_id: int,
    x: int,
    y: int,
    tex_adr: ek.array[ek.int32],
    tex_width: ek.array[ek.int32],
    tex_nchannel: ek.array[ek.int32],
    tex_data: ek.array[ek.uint8],
) -> ek.vec3:
    channel_count = tex_nchannel[tex_id]
    offset = tex_adr[tex_id] + (y * tex_width[tex_id] + x) * channel_count
    red = ek.uint8(0)
    green = ek.uint8(0)
    blue = ek.uint8(0)
    if channel_count > 0:
        red = tex_data[offset]
    if channel_count > 1:
        green = tex_data[offset + 1]
    if channel_count > 2:
        blue = tex_data[offset + 2]
    scale = 1.0 / 255.0
    return ek.vec3(
        ek.cast(ek.float32, red) * scale,
        ek.cast(ek.float32, green) * scale,
        ek.cast(ek.float32, blue) * scale,
    )


@ek.func
def sample_skybox(
    tex_id: int,
    face_width: int,
    ray_direction: ek.vec3,
    tex_adr: ek.array[ek.int32],
    tex_width: ek.array[ek.int32],
    tex_height: ek.array[ek.int32],
    tex_nchannel: ek.array[ek.int32],
    tex_data: ek.array[ek.uint8],
) -> ek.vec3:
    rx = ray_direction[0]
    ry = ray_direction[2]
    rz = -ray_direction[1]
    arx = ek.math.abs(rx)
    ary = ek.math.abs(ry)
    arz = ek.math.abs(rz)

    face = 0
    sc = 0.0
    tc = 0.0
    ma = 1.0
    if arx >= ary and arx >= arz:
        ma = arx
        if rx > 0.0:
            face = 0
            sc = -rz
            tc = -ry
        else:
            face = 1
            sc = rz
            tc = -ry
    elif ary >= arz:
        ma = ary
        if ry > 0.0:
            face = 2
            sc = rx
            tc = rz
        else:
            face = 3
            sc = rx
            tc = -rz
    else:
        ma = arz
        if rz > 0.0:
            face = 4
            sc = rx
            tc = -ry
        else:
            face = 5
            sc = -rx
            tc = -ry

    s = (sc / ma + 1.0) * 0.5
    t = (tc / ma + 1.0) * 0.5
    t_min = 0.5 / ek.cast(ek.float32, face_width)
    if t < t_min:
        t = t_min
    if t > 1.0 - t_min:
        t = 1.0 - t_min

    width = tex_width[tex_id]
    height = tex_height[tex_id]
    x = s * ek.cast(ek.float32, width - 1)
    y = ((ek.cast(ek.float32, face) + t) / 6.0) * ek.cast(
        ek.float32, height - 1
    )
    x0 = ek.cast(ek.int32, ek.math.floor(x))
    y0 = ek.cast(ek.int32, ek.math.floor(y))
    x1 = x0 + 1
    y1 = y0 + 1
    if x1 >= width:
        x1 = width - 1
    if y1 >= height:
        y1 = height - 1
    tx = x - ek.cast(ek.float32, x0)
    ty = y - ek.cast(ek.float32, y0)

    c00 = _texture_texel(tex_id, x0, y0, tex_adr, tex_width, tex_nchannel, tex_data)
    c10 = _texture_texel(tex_id, x1, y0, tex_adr, tex_width, tex_nchannel, tex_data)
    c01 = _texture_texel(tex_id, x0, y1, tex_adr, tex_width, tex_nchannel, tex_data)
    c11 = _texture_texel(tex_id, x1, y1, tex_adr, tex_width, tex_nchannel, tex_data)
    row0 = c00 * (1.0 - tx) + c10 * tx
    row1 = c01 * (1.0 - tx) + c11 * tx
    return row0 * (1.0 - ty) + row1 * ty


@ek.func
def _light_direction_weight(
    light_type: int,
    light_position: ek.vec3,
    light_direction: ek.vec3,
    light_attenuation: ek.vec3,
    light_cutoff: float,
    light_exponent: float,
    hit_point: ek.vec3,
    light_attenuation_is_default: bool,
    has_spot_lights: bool,
) -> ek.vec4:
    direction = -light_direction
    weight = 1.0
    if light_type != LIGHT_DIRECTIONAL:
        delta = light_position - hit_point
        distance = ek.math.sqrt(ek.math.dot(delta, delta))
        direction = delta / distance
        if not light_attenuation_is_default:
            factor = ek.vec3(1.0, distance, distance * distance)
            weight = 1.0 / ek.math.dot(factor, light_attenuation)
        if has_spot_lights and light_type == LIGHT_SPOT:
            cos_theta = ek.math.dot(-direction, light_direction)
            cos_cutoff = ek.math.cos(light_cutoff * DEG_TO_RAD)
            if cos_theta < cos_cutoff:
                weight = 0.0
            else:
                weight = weight * ek.math.pow(
                    ek.math.max(cos_theta, 0.0), light_exponent
                )
    return ek.vec4(direction[0], direction[1], direction[2], weight)


@ek.func
def _sample_material_texture(
    geom_type: int,
    mesh_faceadr: ek.array[ek.int32],
    mesh_facetexcoord: ek.array[ek.vec3i],
    mesh_texcoord: ek.array[ek.vec2],
    mesh_texcoordadr: ek.array[ek.int32],
    geom_pos: ek.vec3,
    geom_rot: ek.mat33,
    hit_point: ek.vec3,
    tex_repeat: ek.vec2,
    tex_id: int,
    tex_adr: ek.array[ek.int32],
    tex_width: ek.array[ek.int32],
    tex_height: ek.array[ek.int32],
    tex_nchannel: ek.array[ek.int32],
    tex_data: ek.array[ek.uint8],
    face_idx: int,
    mesh_id: int,
    bary_u: float,
    bary_v: float,
) -> ek.vec3:
    uv = ek.vec2(0.0, 0.0)
    if geom_type == GeomType.PLANE:
        local = ek.math.transpose(geom_rot) @ (hit_point - geom_pos)
        uv = ek.vec2(local[0], local[1])
    elif geom_type == GeomType.MESH:
        if face_idx < 0 or mesh_id < 0:
            return ek.vec3(0.0, 0.0, 0.0)
        face = mesh_facetexcoord[face_idx]
        uv0 = mesh_texcoord[mesh_texcoordadr[mesh_id] + face[0]]
        uv1 = mesh_texcoord[mesh_texcoordadr[mesh_id] + face[1]]
        uv2 = mesh_texcoord[mesh_texcoordadr[mesh_id] + face[2]]
        uv = uv0 * bary_u + uv1 * bary_v + uv2 * (1.0 - bary_u - bary_v)

    u_coord = ek.cast(ek.float32, uv[0] * tex_repeat[0])
    v_coord = ek.cast(ek.float32, uv[1] * tex_repeat[1])
    u = u_coord - ek.math.floor(u_coord)
    v = v_coord - ek.math.floor(v_coord)

    width = tex_width[tex_id]
    height = tex_height[tex_id]
    x = u * ek.cast(ek.float32, width - 1)
    y = v * ek.cast(ek.float32, height - 1)
    x0 = ek.cast(ek.int32, ek.math.floor(x))
    y0 = ek.cast(ek.int32, ek.math.floor(y))
    x1 = x0 + 1
    y1 = y0 + 1
    if x1 >= width:
        x1 = width - 1
    if y1 >= height:
        y1 = height - 1

    tx = x - ek.cast(ek.float32, x0)
    ty = y - ek.cast(ek.float32, y0)
    c00 = _texture_texel(tex_id, x0, y0, tex_adr, tex_width, tex_nchannel, tex_data)
    c10 = _texture_texel(tex_id, x1, y0, tex_adr, tex_width, tex_nchannel, tex_data)
    c01 = _texture_texel(tex_id, x0, y1, tex_adr, tex_width, tex_nchannel, tex_data)
    c11 = _texture_texel(tex_id, x1, y1, tex_adr, tex_width, tex_nchannel, tex_data)
    row0 = c00 * (1.0 - tx) + c10 * tx
    row1 = c01 * (1.0 - tx) + c11 * tx
    return row0 * (1.0 - ty) + row1 * ty


@ek.kernel
def _materialize_camera_rays(
    camera_id: int,
    offset: int,
    img_w: int,
    img_h: int,
    znear: float,
    use_precomputed_rays: bool,
    cam_projection: ek.array[ek.int32],
    cam_fovy: ek.array2d[ek.float32],
    cam_sensorsize: ek.array[ek.vec2],
    cam_intrinsic: ek.array2d[ek.vec4],
    cam_xpos: ek.array2d[ek.vec3],
    cam_xmat: ek.array2d[ek.mat33],
    local_ray: ek.array[ek.vec3],
    ray_pnt: ek.array2d[ek.vec3],
    ray_vec: ek.array2d[ek.vec3],
):
    worldid, pixelid = ek.tid()
    rayid = offset + pixelid
    camera_ray = local_ray[rayid]
    if not use_precomputed_rays:
        px = pixelid % img_w
        py = pixelid // img_w
        camera_ray = compute_ray(
            cam_projection[camera_id],
            cam_fovy[_ray_model_wid(worldid, cam_fovy.shape[0]), camera_id],
            cam_sensorsize[camera_id],
            cam_intrinsic[_ray_model_wid(worldid, cam_intrinsic.shape[0]), camera_id],
            img_w,
            img_h,
            px,
            py,
            znear,
        )

    ray_pnt[worldid, rayid] = cam_xpos[worldid, camera_id]
    ray_vec[worldid, rayid] = ek.math.normalize(
        cam_xmat[worldid, camera_id] @ camera_ray
    )


@ek.kernel
def _build_shadow_rays(
    lightid: int,
    light_active: ek.array2d[bool],
    light_type: ek.array2d[ek.int32],
    light_xpos: ek.array2d[ek.vec3],
    light_xdir: ek.array2d[ek.vec3],
    ray_pnt: ek.array2d[ek.vec3],
    ray_vec: ek.array2d[ek.vec3],
    ray_dist: ek.array2d[ek.float32],
    ray_geomid: ek.array2d[ek.int32],
    ray_normal: ek.array2d[ek.vec3],
    shadow_pnt: ek.array2d[ek.vec3],
    shadow_vec: ek.array2d[ek.vec3],
):
    worldid, rayid = ek.tid()
    geomid = ray_geomid[worldid, rayid]
    active = light_active[_ray_model_wid(worldid, light_active.shape[0]), lightid]
    if geomid < 0 or not active:
        shadow_pnt[worldid, rayid] = ray_pnt[worldid, rayid]
        shadow_vec[worldid, rayid] = ek.vec3(0.0, 0.0, -1.0)
        return

    hit_point = ray_pnt[worldid, rayid] + ray_vec[worldid, rayid] * ray_dist[worldid, rayid]
    normal = ray_normal[worldid, rayid]
    shadow_pnt[worldid, rayid] = hit_point + normal * 1.0e-4
    if light_type[_ray_model_wid(worldid, light_type.shape[0]), lightid] == LIGHT_DIRECTIONAL:
        shadow_vec[worldid, rayid] = -light_xdir[worldid, lightid]
    else:
        delta = light_xpos[worldid, lightid] - hit_point
        shadow_vec[worldid, rayid] = ek.math.normalize(delta)


@ek.kernel
def _copy_shadow_distance(
    lightid: int,
    shadow_dist_in: ek.array2d[ek.float32],
    shadow_dist_out: ek.array3d[ek.float32],
):
    worldid, rayid = ek.tid()
    shadow_dist_out[worldid, rayid, lightid] = shadow_dist_in[worldid, rayid]


@ek.kernel
def _shade_pack_camera(
    nlight: int,
    use_shadows: bool,
    use_textures: bool,
    render_skybox: bool,
    use_ambient_lighting: bool,
    enable_specular: bool,
    enable_emission: bool,
    enable_per_light_ambient: bool,
    headlight_active: bool,
    headlight_ambient: ek.vec3,
    headlight_diffuse: ek.vec3,
    headlight_specular: ek.vec3,
    background_color: ek.vec3,
    cam_id_map: ek.array[ek.int32],
    ray_camera: ek.array[ek.int32],
    ray_adr: ek.array[ek.int32],
    render_rgb: ek.array[bool],
    render_depth: ek.array[bool],
    render_seg: ek.array[bool],
    rgb_adr: ek.array[ek.int32],
    depth_adr: ek.array[ek.int32],
    seg_adr: ek.array[ek.int32],
    tex_adr: ek.array[ek.int32],
    tex_width: ek.array[ek.int32],
    tex_height: ek.array[ek.int32],
    tex_nchannel: ek.array[ek.int32],
    tex_data: ek.array[ek.uint8],
    mesh_faceadr: ek.array[ek.int32],
    mesh_facetexcoord: ek.array[ek.vec3i],
    mesh_texcoord: ek.array[ek.vec2],
    mesh_texcoordadr: ek.array[ek.int32],
    skybox_tex_id: ek.array[ek.int32],
    skybox_face_width: ek.array[ek.int32],
    ray_pnt: ek.array2d[ek.vec3],
    ray_vec: ek.array2d[ek.vec3],
    cam_xmat: ek.array2d[ek.mat33],
    ray_dist: ek.array2d[ek.float32],
    ray_geomid: ek.array2d[ek.int32],
    ray_flexid: ek.array2d[ek.int32],
    ray_normal: ek.array2d[ek.vec3],
    ray_bary_u: ek.array2d[ek.float32],
    ray_bary_v: ek.array2d[ek.float32],
    ray_face: ek.array2d[ek.int32],
    ray_meshid: ek.array2d[ek.int32],
    flex_rgba: ek.array[ek.vec4],
    geom_type: ek.array[ek.int32],
    geom_matid: ek.array2d[ek.int32],
    geom_rgba: ek.array2d[ek.vec4],
    geom_xpos: ek.array2d[ek.vec3],
    geom_xmat: ek.array2d[ek.mat33],
    mat_texid: ek.array3d[ek.int32],
    mat_texrepeat: ek.array2d[ek.vec2],
    mat_rgba: ek.array2d[ek.vec4],
    mat_emission: ek.array2d[ek.float32],
    mat_specular: ek.array2d[ek.float32],
    mat_shininess: ek.array2d[ek.float32],
    light_active: ek.array2d[bool],
    light_castshadow: ek.array2d[bool],
    light_type: ek.array2d[ek.int32],
    light_attenuation: ek.array2d[ek.vec3],
    light_cutoff: ek.array2d[ek.float32],
    light_exponent: ek.array2d[ek.float32],
    light_ambient: ek.array2d[ek.vec3],
    light_diffuse: ek.array2d[ek.vec3],
    light_specular: ek.array2d[ek.vec3],
    light_xpos: ek.array2d[ek.vec3],
    light_xdir: ek.array2d[ek.vec3],
    shadow_dist: ek.array3d[ek.float32],
    light_attenuation_is_default: bool,
    has_spot_lights: bool,
    rgb_data: ek.array2d[ek.uint32],
    depth_data: ek.array2d[ek.float32],
    seg_data: ek.array2d[ek.vec2i],
    inline_rays: int,
    cam_xpos: ek.array2d[ek.vec3],
    local_ray: ek.array[ek.vec3],
):
    worldid, rayid = ek.tid()
    camera_index = ray_camera[rayid]
    local_pixel = rayid - ray_adr[camera_index]
    if inline_rays != 0:
        shade_pnt, shade_vec = _ray_camera_ray(
            worldid, rayid, cam_id_map, ray_camera, ray_adr, local_ray, cam_xpos, cam_xmat
        )
    else:
        shade_pnt = ray_pnt[worldid, rayid]
        shade_vec = ray_vec[worldid, rayid]
    geomid = ray_geomid[worldid, rayid]
    flexid = ray_flexid[worldid, rayid]
    distance = ray_dist[worldid, rayid]
    depth = distance
    if geomid != -1:
        camera_id = cam_id_map[camera_index]
        depth = _planar_depth(
            distance,
            shade_vec,
            cam_xmat[worldid, camera_id],
        )

    color = background_color
    object_id = -1
    object_type = -1
    if geomid == -1 and render_skybox:
        skybox_index = skybox_tex_id[_ray_model_wid(worldid, skybox_tex_id.shape[0])]
        face_width = skybox_face_width[_ray_model_wid(worldid, skybox_face_width.shape[0])]
        color = sample_skybox(
            skybox_index,
            face_width,
            shade_vec,
            tex_adr,
            tex_width,
            tex_height,
            tex_nchannel,
            tex_data,
        )
    if geomid != -1:
        rgba = flex_rgba[0]
        matid = -1
        if geomid == -2:
            rgba = flex_rgba[flexid]
        else:
            rgba = geom_rgba[_ray_model_wid(worldid, geom_rgba.shape[0]), geomid]
            matid = geom_matid[_ray_model_wid(worldid, geom_matid.shape[0]), geomid]
        if matid >= 0:
            material = mat_rgba[_ray_model_wid(worldid, mat_rgba.shape[0]), matid]
            rgba = ek.vec4(
                rgba[0] * material[0],
                rgba[1] * material[1],
                rgba[2] * material[2],
                rgba[3] * material[3],
            )

        base_color = ek.vec3(rgba[0], rgba[1], rgba[2])
        if use_textures and matid >= 0:
            material_world = _ray_model_wid(worldid, mat_texid.shape[0])
            texid = mat_texid[material_world, matid, MATERIAL_TEXTURE_ROLE]
            if texid >= 0:
                hit_point = shade_pnt + shade_vec * distance
                tex_color = _sample_material_texture(
                    geom_type[geomid],
                    mesh_faceadr,
                    mesh_facetexcoord,
                    mesh_texcoord,
                    mesh_texcoordadr,
                    geom_xpos[worldid, geomid],
                    geom_xmat[worldid, geomid],
                    hit_point,
                    mat_texrepeat[_ray_model_wid(worldid, mat_texrepeat.shape[0]), matid],
                    texid,
                    tex_adr,
                    tex_width,
                    tex_height,
                    tex_nchannel,
                    tex_data,
                    ray_face[worldid, rayid],
                    ray_meshid[worldid, rayid],
                    ray_bary_u[worldid, rayid],
                    ray_bary_v[worldid, rayid],
                )
                base_color = ek.vec3(
                    base_color[0] * tex_color[0],
                    base_color[1] * tex_color[1],
                    base_color[2] * tex_color[2],
                )

        material_emission = DEFAULT_MAT_EMISSION
        material_specular = DEFAULT_MAT_SPECULAR
        material_shininess = 0.5
        if matid >= 0:
            if enable_emission:
                material_emission = mat_emission[
                    _ray_model_wid(worldid, mat_emission.shape[0]), matid
                ]
            if enable_specular:
                material_specular = mat_specular[
                    _ray_model_wid(worldid, mat_specular.shape[0]), matid
                ]
                material_shininess = mat_shininess[
                    _ray_model_wid(worldid, mat_shininess.shape[0]), matid
                ]

        normal = ray_normal[worldid, rayid]
        view_direction = -shade_vec
        hit_point = shade_pnt + shade_vec * distance
        result = ek.vec3(0.0, 0.0, 0.0)
        if enable_emission:
            result = base_color * material_emission

        if use_ambient_lighting:
            if headlight_active:
                result = result + _mul_color(base_color, headlight_ambient)
            elif nlight == 0:
                result = result + base_color * NO_LIGHT_AMBIENT_FALLBACK

        lightid = 0
        while lightid < nlight:
            light_world = _ray_model_wid(worldid, light_active.shape[0])
            if light_active[light_world, lightid]:
                if use_ambient_lighting and enable_per_light_ambient:
                    result = result + _mul_color(
                        base_color,
                        light_ambient[_ray_model_wid(worldid, light_ambient.shape[0]), lightid],
                    )
                light_world = _ray_model_wid(worldid, light_type.shape[0])
                light_info = _light_direction_weight(
                    light_type[light_world, lightid],
                    light_xpos[worldid, lightid],
                    light_xdir[worldid, lightid],
                    light_attenuation[light_world, lightid],
                    light_cutoff[light_world, lightid],
                    light_exponent[light_world, lightid],
                    hit_point,
                    light_attenuation_is_default,
                    has_spot_lights,
                )
                light_direction = ek.vec3(
                    light_info[0], light_info[1], light_info[2]
                )
                light_weight = light_info[3]
                if use_shadows and light_castshadow[light_world, lightid]:
                    max_shadow_dist = 1.0e8
                    if light_type[light_world, lightid] != LIGHT_DIRECTIONAL:
                        light_delta = light_xpos[worldid, lightid] - hit_point
                        max_shadow_dist = ek.math.sqrt(ek.math.dot(light_delta, light_delta)) - 1.0e-3
                    blocked = (
                        shadow_dist[worldid, rayid, lightid] >= 0.0
                        and shadow_dist[worldid, rayid, lightid] < max_shadow_dist
                    )
                    if blocked:
                        light_weight = light_weight * NO_LIGHT_AMBIENT_FALLBACK
                facing = ek.math.max(
                    0.0, ek.math.dot(normal, light_direction)
                )
                result = result + _mul_color(
                    base_color,
                    light_diffuse[_ray_model_wid(worldid, light_diffuse.shape[0]), lightid]
                    * (facing * light_weight),
                )
                if (
                    enable_specular
                    and material_specular > 0.0
                    and material_shininess > 0.0
                ):
                    result = result + _specular_color(
                        normal,
                        light_direction,
                        view_direction,
                        light_specular[_ray_model_wid(worldid, light_specular.shape[0]), lightid],
                        material_specular,
                        material_shininess,
                    ) * light_weight
            lightid += 1

        if headlight_active:
            facing = ek.math.max(0.0, ek.math.dot(normal, view_direction))
            result = result + _mul_color(
                base_color,
                headlight_diffuse * facing,
            )
            if (
                enable_specular
                and material_specular > 0.0
                and material_shininess > 0.0
            ):
                result = result + _specular_color(
                    normal,
                    view_direction,
                    view_direction,
                    headlight_specular,
                    material_specular,
                    material_shininess,
                )

        color = result
        if geomid == -2:
            object_id = flexid
            object_type = ObjType.FLEX
        else:
            object_id = geomid
            object_type = ObjType.GEOM

    if render_rgb[camera_index]:
        rgb_data[worldid, rgb_adr[camera_index] + local_pixel] = _pack_rgb(color)

    if render_depth[camera_index]:
        depth_value = 0.0
        if geomid != -1:
            depth_value = depth
        depth_data[worldid, depth_adr[camera_index] + local_pixel] = depth_value

    if render_seg[camera_index]:
        seg_data[worldid, seg_adr[camera_index] + local_pixel] = ek.vec2i(object_id, object_type)


def _bool_tuple(values: Sequence[bool], count: int, name: str) -> tuple[bool, ...]:
    result = tuple(bool(value) for value in values)
    if len(result) != count:
        raise ValueError(f"{name} must have {count} entries, got {len(result)}")
    return result


def _active_camera_ids(mjm: object, cam_active: Sequence[bool] | None) -> tuple[int, ...]:
    ncam = int(getattr(mjm, "ncam"))
    if cam_active is None:
        return tuple(range(ncam))
    active_flags = _bool_tuple(cam_active, ncam, "cam_active")
    return tuple(index for index, active in enumerate(active_flags) if active)


def _camera_resolutions(
    mjm: object,
    camera_ids: tuple[int, ...],
    cam_res: list[tuple[int, int]] | tuple[int, int] | None,
) -> tuple[tuple[int, int], ...]:
    if cam_res is None:
        source = getattr(mjm, "cam_resolution")
        result = tuple(
            (int(source[camera_id][0]), int(source[camera_id][1]))
            for camera_id in camera_ids
        )
    elif isinstance(cam_res, tuple):
        if len(cam_res) != 2:
            raise ValueError(f"cam_res tuple must contain width and height, got {cam_res}")
        resolution = (int(cam_res[0]), int(cam_res[1]))
        result = (resolution,) * len(camera_ids)
    else:
        result = tuple((int(width), int(height)) for width, height in cam_res)

    if len(result) != len(camera_ids):
        raise ValueError(f"cam_res must have {len(camera_ids)} entries, got {len(result)}")
    if any(width <= 0 or height <= 0 for width, height in result):
        raise ValueError(f"camera resolutions must be positive, got {result}")
    return result


def _camera_output_flags(
    mjm: object,
    camera_ids: tuple[int, ...],
    values: list[bool] | bool | None,
    bit_name: str,
    name: str,
) -> tuple[bool, ...]:
    if values is None:
        import mujoco  # type: ignore[import-not-found]

        bit = int(getattr(mujoco.mjtCamOutBit, bit_name))
        outputs = getattr(mjm, "cam_output")
        return tuple(bool(int(outputs[camera_id]) & bit) for camera_id in camera_ids)
    if isinstance(values, bool):
        return (values,) * len(camera_ids)
    return _bool_tuple(values, len(camera_ids), name)


def _output_layout(
    resolutions: tuple[tuple[int, int], ...],
    flags: tuple[bool, ...],
) -> tuple[tuple[int, ...], int]:
    addresses: list[int] = []
    count = 0
    for (width, height), enabled in zip(resolutions, flags, strict=True):
        addresses.append(count if enabled else -1)
        if enabled:
            count += width * height
    return tuple(addresses), count


def _has_textured_mesh(mjm: object) -> bool:
    mat_texid = getattr(mjm, "mat_texid")
    for geomid in range(int(getattr(mjm, "ngeom"))):
        if int(getattr(mjm, "geom_type")[geomid]) != GeomType.MESH:
            continue
        matid = int(getattr(mjm, "geom_matid")[geomid])
        if matid >= 0 and int(mat_texid[matid, MATERIAL_TEXTURE_ROLE]) >= 0:
            return True
    return False


def _mesh_bounds_size_values(mjm: object) -> np.ndarray:
    nmesh = int(getattr(mjm, "nmesh"))
    result = np.zeros((max(nmesh, 1), 3), dtype=np.float32)
    for meshid in range(nmesh):
        start = int(getattr(mjm, "mesh_vertadr")[meshid])
        stop = start + int(getattr(mjm, "mesh_vertnum")[meshid])
        points = np.asarray(getattr(mjm, "mesh_vert")[start:stop], dtype=np.float32)
        result[meshid] = 0.5 * (np.max(points, axis=0) - np.min(points, axis=0))
    return result


def _hfield_bounds_size_values(mjm: object) -> np.ndarray:
    nhfield = int(getattr(mjm, "nhfield"))
    result = np.zeros((max(nhfield, 1), 3), dtype=np.float32)
    for hfieldid in range(nhfield):
        size = np.asarray(getattr(mjm, "hfield_size")[hfieldid], dtype=np.float32)
        address = int(getattr(mjm, "hfield_adr")[hfieldid])
        count = int(getattr(mjm, "hfield_nrow")[hfieldid]) * int(
            getattr(mjm, "hfield_ncol")[hfieldid]
        )
        height = np.asarray(
            getattr(mjm, "hfield_data")[address : address + count], dtype=np.float32
        )
        result[hfieldid] = (size[0], size[1], 0.5 * (np.max(height) - np.min(height)) * size[2])
    return result


def _flex_render_resources(
    mjm: object,
    nworld: int,
    device: str,
) -> tuple[int, int, bool, ek.EkArray, ...]:
    flex_dim = np.asarray(getattr(mjm, "flex_dim"), dtype=np.int32).reshape(-1)
    flex_vertadr = np.asarray(getattr(mjm, "flex_vertadr"), dtype=np.int32).reshape(-1)
    flex_edgeadr = np.asarray(getattr(mjm, "flex_edgeadr"), dtype=np.int32).reshape(-1)
    flex_edgenum = np.asarray(getattr(mjm, "flex_edgenum"), dtype=np.int32).reshape(-1)
    flex_elemnum = np.asarray(getattr(mjm, "flex_elemnum"), dtype=np.int32).reshape(-1)
    flex_elemdataadr = np.asarray(getattr(mjm, "flex_elemdataadr"), dtype=np.int32).reshape(-1)
    flex_shellnum = np.asarray(getattr(mjm, "flex_shellnum"), dtype=np.int32).reshape(-1)
    flex_shelldataadr = np.asarray(getattr(mjm, "flex_shelldataadr"), dtype=np.int32).reshape(-1)
    flex_elem = np.asarray(getattr(mjm, "flex_elem"), dtype=np.int32).reshape(-1)
    flex_shell = np.asarray(getattr(mjm, "flex_shell"), dtype=np.int32).reshape(-1)

    edge_flexids: list[int] = []
    edge_ids: list[int] = []
    face_flexids: list[int] = []
    face_vertices: list[tuple[int, int, int]] = []
    face_offsets: list[tuple[float, float, float]] = []
    for flexid, dim in enumerate(flex_dim.tolist()):
        vert_adr = int(flex_vertadr[flexid])
        if dim == 1:
            edge_adr = int(flex_edgeadr[flexid])
            for edge_local_id in range(int(flex_edgenum[flexid])):
                edge_flexids.append(flexid)
                edge_ids.append(edge_adr + edge_local_id)
            continue

        if dim == 2:
            elem_adr = int(flex_elemdataadr[flexid])
            for elem_local_id in range(int(flex_elemnum[flexid])):
                base = elem_adr + 3 * elem_local_id
                i0 = vert_adr + int(flex_elem[base + 0])
                i1 = vert_adr + int(flex_elem[base + 1])
                i2 = vert_adr + int(flex_elem[base + 2])
                face_flexids.extend((flexid, flexid))
                face_vertices.extend(((i0, i1, i2), (i0, i2, i1)))
                face_offsets.extend(((1.0, 1.0, 1.0), (-1.0, -1.0, -1.0)))

            shell_adr = int(flex_shelldataadr[flexid])
            for shell_local_id in range(int(flex_shellnum[flexid])):
                base = shell_adr + 2 * shell_local_id
                i0 = vert_adr + int(flex_shell[base + 0])
                i1 = vert_adr + int(flex_shell[base + 1])
                face_flexids.extend((flexid, flexid))
                face_vertices.extend(((i0, i1, i1), (i1, i0, i0)))
                face_offsets.extend(((1.0, -1.0, 1.0), (-1.0, -1.0, 1.0)))
            continue

        shell_adr = int(flex_shelldataadr[flexid])
        for shell_local_id in range(int(flex_shellnum[flexid])):
            base = shell_adr + 3 * shell_local_id
            face_flexids.append(flexid)
            face_vertices.append(
                (
                    vert_adr + int(flex_shell[base + 0]),
                    vert_adr + int(flex_shell[base + 1]),
                    vert_adr + int(flex_shell[base + 2]),
                )
            )
            face_offsets.append((0.0, 0.0, 0.0))

    nedge = len(edge_ids)
    nface = len(face_vertices)
    if nedge == 0:
        edge_flexids.append(0)
        edge_ids.append(0)
    if nface == 0:
        face_flexids.append(0)
        face_vertices.append((0, 0, 0))
        face_offsets.append((0.0, 0.0, 0.0))

    flex_rgba = np.asarray(getattr(mjm, "flex_rgba"), dtype=np.float32).reshape((-1, 4))
    if flex_rgba.shape[0] == 0:
        flex_rgba = np.zeros((1, 4), dtype=np.float32)

    kwargs = {"device": device}
    nflexvert = int(getattr(mjm, "nflexvert"))
    return (
        nedge,
        nface,
        bool(np.any(flex_dim == 2)),
        ek.array(flex_rgba, dtype=ek.vec4, **kwargs),
        ek.zeros((nworld, max(nflexvert, 1)), dtype=ek.vec3, **kwargs),
        ek.array(edge_flexids, dtype=ek.int32, **kwargs),
        ek.array(edge_ids, dtype=ek.int32, **kwargs),
        ek.array(face_flexids, dtype=ek.int32, **kwargs),
        ek.array(face_vertices, dtype=ek.vec3i, **kwargs),
        ek.array(face_offsets, dtype=ek.vec3, **kwargs),
    )


def _texture_arrays(
    mjm: object,
    use_textures: bool,
    device: str,
) -> tuple[ek.EkArray, ek.EkArray, ek.EkArray, ek.EkArray, ek.EkArray]:
    kwargs = {"device": device}
    ntex = int(getattr(mjm, "ntex", 0))
    if not use_textures or ntex == 0:
        return (
            ek.array([], dtype=ek.int32, **kwargs),
            ek.array([], dtype=ek.int32, **kwargs),
            ek.array([], dtype=ek.int32, **kwargs),
            ek.array([], dtype=ek.int32, **kwargs),
            ek.array([], dtype=ek.uint8, **kwargs),
        )

    tex_adr = getattr(mjm, "tex_adr")
    tex_width = getattr(mjm, "tex_width")
    tex_height = getattr(mjm, "tex_height")
    tex_nchannel = getattr(mjm, "tex_nchannel")
    tex_data = getattr(mjm, "tex_data")
    arrays = (tex_adr, tex_width, tex_height, tex_nchannel)
    if any(len(values) != ntex for values in arrays):
        raise ValueError("texture metadata count does not match mjm.ntex")

    data_count = len(tex_data)
    for texid in range(ntex):
        address = int(tex_adr[texid])
        width = int(tex_width[texid])
        height = int(tex_height[texid])
        channel_count = int(tex_nchannel[texid])
        if width <= 0 or height <= 0 or channel_count <= 0:
            raise ValueError(
                f"texture {texid} must have positive width, height, and channel count"
            )
        stop = address + width * height * channel_count
        if address < 0 or stop > data_count:
            raise ValueError(
                f"texture {texid} byte range [{address}, {stop}) exceeds tex_data length {data_count}"
            )

    return (
        ek.array(tex_adr, dtype=ek.int32, **kwargs),
        ek.array(tex_width, dtype=ek.int32, **kwargs),
        ek.array(tex_height, dtype=ek.int32, **kwargs),
        ek.array(tex_nchannel, dtype=ek.int32, **kwargs),
        ek.array(tex_data, dtype=ek.uint8, **kwargs),
    )


def _skybox_metadata(
    mjm: object,
    render_skybox: bool,
    use_textures: bool,
    device: str,
) -> tuple[bool, ek.EkArray, ek.EkArray]:
    if render_skybox and not use_textures:
        raise ValueError("render_skybox requires use_textures=True")

    texture_count = int(getattr(mjm, "ntex", 0))
    skybox_ids = tuple(
        texid
        for texid in range(texture_count)
        if int(getattr(mjm, "tex_type")[texid]) == TEXTURE_SKYBOX
    )
    if render_skybox and not skybox_ids:
        raise ValueError("render_skybox requires a skybox texture")

    if render_skybox:
        skybox_id_values = (skybox_ids[0],)
        skybox_width_values = (int(getattr(mjm, "tex_width")[skybox_ids[0]]),)
    else:
        skybox_id_values = (-1,)
        skybox_width_values = (1,)
    return (
        bool(render_skybox),
        ek.array(skybox_id_values, dtype=ek.int32, device=device),
        ek.array(skybox_width_values, dtype=ek.int32, device=device),
    )


def _light_metadata(mjm: object) -> tuple[bool, bool]:
    light_count = int(getattr(mjm, "nlight"))
    light_types = getattr(mjm, "light_type")
    attenuation = getattr(mjm, "light_attenuation")
    light_attenuation_is_default = all(
        float(attenuation[lightid][0]) == 1.0
        and float(attenuation[lightid][1]) == 0.0
        and float(attenuation[lightid][2]) == 0.0
        for lightid in range(light_count)
    )
    has_spot_lights = any(
        int(light_types[lightid]) == LIGHT_SPOT for lightid in range(light_count)
    )
    return light_attenuation_is_default, has_spot_lights


def _build_initial_scene_bvh(mjm: object, m: object | None, rc: RenderContext) -> None:
    from mujoco_ektro._src.io import put_data
    from mujoco_ektro._src.io import put_model

    scene_model = m if m is not None else put_model(mjm, device=rc.device)
    scene_data = put_data(
        mjm,
        None,
        nworld=rc.nworld,
        device=rc.device,
        nconmax=0,
        njmax=0,
    )
    qpos0 = np.asarray(getattr(mjm, "qpos0"), dtype=np.float32).reshape((1, int(getattr(mjm, "nq"))))
    scene_data.qpos = ek.array(
        np.repeat(qpos0, rc.nworld, axis=0),
        dtype=ek.float32,
        device=rc.device,
    )
    smooth.kinematics(scene_model, scene_data)
    if rc.bvh_ngeom > 0:
        bvh.build_scene_bvh_from_formal(scene_model, scene_data, rc)
    # A single refittable BVH over every dimension 2/3 flex render surface.  It
    # replaces the staged brute-force flex scan; Warp reaches the same surfaces
    # through its scene BVH plus `ray_flex_with_bvh`.  Build it even when the
    # scene has no ray-traceable geom, so flex-only scenes get the BVH too.
    rc.render_flex_bvh = bvh.build_render_flex_bvh(
        mjm,
        scene_data,
        rc.nworld,
        device=rc.device,
    )


def _device_of(value: object, name: str) -> str:
    device = getattr(value, "device", None)
    if not isinstance(device, str):
        raise TypeError(f"{name} must be an EkArray with an explicit device")
    return device


def _validate_context_devices(m: object, d: object, rc: RenderContext) -> None:
    model_device = _device_of(getattr(m, "geom_type"), "m.geom_type")
    data_device = _device_of(getattr(d, "qpos"), "d.qpos")
    if model_device != rc.device:
        raise ValueError(
            f"formal model is on {model_device}, render context is on {rc.device}"
        )
    if data_device != rc.device:
        raise ValueError(
            f"formal data is on {data_device}, render context is on {rc.device}"
        )


def _validate_skybox_metadata(rc: RenderContext) -> None:
    if not rc.render_skybox:
        return
    if rc.skybox_tex_id.device != rc.device:
        raise ValueError(
            f"skybox texture ids are on {rc.skybox_tex_id.device}, context is on {rc.device}"
        )
    if rc.skybox_face_width.device != rc.device:
        raise ValueError(
            f"skybox face widths are on {rc.skybox_face_width.device}, context is on {rc.device}"
        )
    if len(rc.skybox_tex_id.shape) != 1 or rc.skybox_tex_id.shape[0] <= 0:
        raise ValueError("skybox_tex_id must be a non-empty 1D array")
    if rc.skybox_face_width.shape != rc.skybox_tex_id.shape:
        raise ValueError("skybox metadata arrays must have the same shape")


def create_render_context(
    mjm: mujoco.MjModel,
    nworld: int = 1,
    cam_res: list[tuple[int, int]] | tuple[int, int] | None = None,
    render_rgb: list[bool] | bool | None = None,
    render_depth: list[bool] | bool | None = None,
    render_seg: list[bool] | bool | None = None,
    use_textures: bool = True,
    use_shadows: bool = False,
    use_ambient_lighting: bool = True,
    enabled_geom_groups: Sequence[int] = (0, 1, 2),
    cam_active: Sequence[bool] | None = None,
    background_color: tuple[float, float, float, float] = (0.1, 0.1, 0.2, 1.0),
    flex_render_smooth: bool = True,
    use_precomputed_rays: bool = True,
    render_skybox: bool = False,
    enable_backface_culling: bool = True,
    enable_specular: bool = True,
    enable_emission: bool = True,
    enable_per_light_ambient: bool = True,
    *,
    m: Model | None = None,
    resource_geom_groups: Sequence[int] | None = None,
    device: str | None = None,
) -> RenderContext:
    """Allocate camera outputs and scene-ray resources on ``device``."""

    if not flex_render_smooth:
        warnings.warn(
            "flex_render_smooth=False is not yet supported in mujoco_ektro; smooth normals are always used.",
            UserWarning,
            stacklevel=2,
        )
    if device is None:
        qpos0 = getattr(m, "qpos0", None)
        if qpos0 is not None and hasattr(qpos0, "device"):
            device = str(qpos0.device)
        else:
            device = str(ek.auto_backend_device())
    background_color = tuple(background_color[:3])
    if nworld <= 0:
        raise ValueError(f"nworld must be positive, got {nworld}")
    camera_ids = _active_camera_ids(mjm, cam_active)
    nrender = len(camera_ids)

    camera_resolutions = _camera_resolutions(mjm, camera_ids, cam_res)
    rgb_flags = _camera_output_flags(
        mjm, camera_ids, render_rgb, "mjCAMOUT_RGB", "render_rgb"
    )
    depth_flags = _camera_output_flags(
        mjm, camera_ids, render_depth, "mjCAMOUT_DEPTH", "render_depth"
    )
    seg_flags = _camera_output_flags(
        mjm, camera_ids, render_seg, "mjCAMOUT_SEG", "render_seg"
    )
    if nrender > 0 and not any(rgb_flags) and not any(depth_flags) and not any(seg_flags):
        raise ValueError("at least one camera output must be enabled")

    groups = tuple(int(group) for group in enabled_geom_groups)
    if any(group < 0 or group > 5 for group in groups):
        raise ValueError(f"enabled geom groups must be in [0, 5], got {groups}")
    resource_groups = groups
    if resource_geom_groups is not None:
        resource_groups = tuple(int(group) for group in resource_geom_groups)
    if any(group < 0 or group > 5 for group in resource_groups):
        raise ValueError(f"resource geom groups must be in [0, 5], got {resource_groups}")
    geom_groups = np.asarray(getattr(mjm, "geom_group"), dtype=np.int32).reshape(-1)
    enabled_geom_ids = np.flatnonzero(np.isin(geom_groups, resource_groups)).astype(np.int32)
    bvh_ngeom = int(enabled_geom_ids.size)
    bvh_size = nworld * bvh_ngeom

    if m is not None:
        model_device = _device_of(getattr(m, "geom_type"), "m.geom_type")
        if model_device != device:
            raise ValueError(
                f"formal model is on {model_device}, requested render device is {device}"
            )

    ray_offsets, total_rays = _output_layout(camera_resolutions, (True,) * nrender)
    rgb_offsets, rgb_count = _output_layout(camera_resolutions, rgb_flags)
    depth_offsets, depth_count = _output_layout(camera_resolutions, depth_flags)
    seg_offsets, seg_count = _output_layout(camera_resolutions, seg_flags)
    tex_adr, tex_width, tex_height, tex_nchannel, tex_data = _texture_arrays(
        mjm, bool(use_textures), device
    )
    mesh_texcoord = ek.array(
        np.asarray(getattr(mjm, "mesh_texcoord", np.empty((0, 2))), dtype=np.float32).reshape((-1, 2)),
        dtype=ek.vec2,
        device=device,
    )
    mesh_texcoord_offsets = ek.array(
        np.asarray(getattr(mjm, "mesh_texcoordadr", np.empty((0,))), dtype=np.int32).reshape(-1),
        dtype=ek.int32,
        device=device,
    )
    mesh_facetexcoord = ek.array(
        np.asarray(getattr(mjm, "mesh_facetexcoord", np.empty((0, 3))), dtype=np.int32).reshape((-1, 3)),
        dtype=ek.vec3i,
        device=device,
    )
    has_textured_mesh = bool(use_textures) and _has_textured_mesh(mjm)
    render_skybox_enabled, skybox_tex_id, skybox_face_width = _skybox_metadata(
        mjm, bool(render_skybox), bool(use_textures), device
    )
    light_attenuation_is_default, has_spot_lights = _light_metadata(mjm)
    (
        nflexedge_render,
        nflexface_render,
        has_flex_2d,
        flex_rgba,
        flexvert_norm,
        flex_edge_flexid,
        flex_edge_edgeid,
        flex_face_flexid,
        flex_face_vertex,
        flex_face_offset,
    ) = _flex_render_resources(mjm, nworld, device)
    ray_camera: list[int] = []
    for camera_index, (width, height) in enumerate(camera_resolutions):
        pixel_count = width * height
        ray_camera.extend([camera_index] * pixel_count)

    kwargs = {"device": device}
    local_ray = ek.zeros((total_rays,), dtype=ek.vec3, **kwargs)
    ray_asset_bvh = bvh.build_packed_ray_asset_bvh(mjm, enabled_geom_ids, device)
    context = RenderContext(
        nworld=nworld,
        nrender=nrender,
        total_rays=total_rays,
        device=device,
        use_precomputed_rays=bool(use_precomputed_rays),
        use_textures=bool(use_textures),
        use_shadows=bool(use_shadows),
        render_skybox=render_skybox_enabled,
        use_ambient_lighting=bool(use_ambient_lighting),
        enable_specular=bool(enable_specular),
        enable_emission=bool(enable_emission),
        enable_per_light_ambient=bool(enable_per_light_ambient),
        enable_backface_culling=bool(enable_backface_culling),
        znear=float(getattr(mjm.vis.map, "znear")) * float(getattr(mjm.stat, "extent")),
        cam_id_map=ek.array(camera_ids, dtype=ek.int32, **kwargs),
        cam_res=ek.array(camera_resolutions, dtype=ek.vec2i, **kwargs),
        ray_adr=ek.array(ray_offsets, dtype=ek.int32, **kwargs),
        rgb_adr=ek.array(rgb_offsets, dtype=ek.int32, **kwargs),
        depth_adr=ek.array(depth_offsets, dtype=ek.int32, **kwargs),
        seg_adr=ek.array(seg_offsets, dtype=ek.int32, **kwargs),
        ray_camera=ek.array(ray_camera, dtype=ek.int32, **kwargs),
        render_rgb=ek.array(rgb_flags, dtype=bool, **kwargs),
        render_depth=ek.array(depth_flags, dtype=bool, **kwargs),
        render_seg=ek.array(seg_flags, dtype=bool, **kwargs),
        tex_adr=tex_adr,
        tex_width=tex_width,
        tex_height=tex_height,
        tex_nchannel=tex_nchannel,
        tex_data=tex_data,
        mesh_texcoord=mesh_texcoord,
        mesh_texcoord_offsets=mesh_texcoord_offsets,
        mesh_facetexcoord=mesh_facetexcoord,
        skybox_tex_id=skybox_tex_id,
        skybox_face_width=skybox_face_width,
        local_ray=local_ray,
        ray_pnt=ek.zeros((nworld, total_rays), dtype=ek.vec3, **kwargs),
        ray_vec=ek.zeros((nworld, total_rays), dtype=ek.vec3, **kwargs),
        ray_bodyexclude=ek.array([-1] * total_rays, dtype=ek.int32, **kwargs),
        ray_dist=ek.zeros((nworld, total_rays), dtype=ek.float32, **kwargs),
        ray_geomid=ek.zeros((nworld, total_rays), dtype=ek.int32, **kwargs),
        ray_flexid=ek.zeros((nworld, total_rays), dtype=ek.int32, **kwargs),
        ray_normal=ek.zeros((nworld, total_rays), dtype=ek.vec3, **kwargs),
        ray_bary_u=ek.zeros((nworld, total_rays), dtype=ek.float32, **kwargs),
        ray_bary_v=ek.zeros((nworld, total_rays), dtype=ek.float32, **kwargs),
        ray_face=ek.full((nworld, total_rays), -1, dtype=ek.int32, **kwargs),
        ray_meshid=ek.full((nworld, total_rays), -1, dtype=ek.int32, **kwargs),
        nflexedge_render=nflexedge_render,
        nflexface_render=nflexface_render,
        has_flex_2d=has_flex_2d,
        flex_rgba=flex_rgba,
        flexvert_norm=flexvert_norm,
        flex_edge_flexid=flex_edge_flexid,
        flex_edge_edgeid=flex_edge_edgeid,
        flex_face_flexid=flex_face_flexid,
        flex_face_vertex=flex_face_vertex,
        flex_face_offset=flex_face_offset,
        bvh_ngeom=bvh_ngeom,
        bvh_nflexgeom=0,
        enabled_geom_ids=ek.array(enabled_geom_ids, dtype=ek.int32, **kwargs),
        mesh_bounds_size=ek.array(_mesh_bounds_size_values(mjm), dtype=ek.vec3, **kwargs),
        hfield_bounds_size=ek.array(_hfield_bounds_size_values(mjm), dtype=ek.vec3, **kwargs),
        lower=ek.zeros((bvh_size,), dtype=ek.vec3, **kwargs),
        upper=ek.zeros((bvh_size,), dtype=ek.vec3, **kwargs),
        group=ek.zeros((bvh_size,), dtype=ek.int32, **kwargs),
        group_root=ek.zeros((nworld,), dtype=ek.int32, **kwargs),
        bvh=None,
        bvh_id=0,
        render_flex_bvh=None,
        ray_asset_bvh=ray_asset_bvh,
        rgb_data=ek.zeros((nworld, rgb_count), dtype=ek.uint32, **kwargs),
        depth_data=ek.zeros((nworld, depth_count), dtype=ek.float32, **kwargs),
        seg_data=ek.zeros((nworld, max(seg_count, 1)), dtype=ek.vec2i, **kwargs),
        geomgroup=vec6(*(1.0 if group in groups else 0.0 for group in range(6))),
        background_color=ek.vec3(*background_color),
        headlight_active=bool(mjm.vis.headlight.active),
        headlight_ambient=ek.vec3(*mjm.vis.headlight.ambient),
        headlight_diffuse=ek.vec3(*mjm.vis.headlight.diffuse),
        headlight_specular=ek.vec3(*mjm.vis.headlight.specular),
        light_attenuation_is_default=light_attenuation_is_default,
        has_spot_lights=has_spot_lights,
        has_textured_mesh=has_textured_mesh,
        camera_ids=camera_ids,
        camera_resolutions=camera_resolutions,
        ray_offsets=ray_offsets,
    )
    _build_initial_scene_bvh(mjm, m, context)

    for camera_id, (width, height), offset in zip(
        context.camera_ids,
        context.camera_resolutions,
        context.ray_offsets,
        strict=True,
    ):
        ek.launch(
            _precompute_camera_rays,
            args=[
                offset,
                width,
                height,
                int(mjm.cam_projection[camera_id]),
                float(mjm.cam_fovy[camera_id]),
                ek.vec2(*mjm.cam_sensorsize[camera_id]),
                ek.vec4(*mjm.cam_intrinsic[camera_id]),
                context.znear,
                context.local_ray,
            ],
            device=device,
            dim=(width, height),
        )
    return context


def render(m: Model, d: Data, rc: RenderContext) -> None:
    """Render the current frame for all active cameras."""

    if not isinstance(rc, RenderContext):
        raise TypeError("render(m, d, rc) requires a RenderContext")
    _validate_context_devices(m, d, rc)
    _validate_skybox_metadata(rc)
    if int(getattr(d, "nworld")) != rc.nworld:
        raise ValueError(
            f"data has {getattr(d, 'nworld')} worlds, context has {rc.nworld}"
        )
    camlight(m, d)

    # Warp computes the camera ray inside its render megakernel.  Do the same
    # whenever the precomputed per-pixel rays are enough, which makes the
    # materialized ray arrays (and their per-frame traffic) unnecessary.  The
    # shadow and flex stages still read them, so they keep the materialized
    # fallback, as does a context without precomputed rays.
    inline_rays = bool(
        rc.use_precomputed_rays
        and not rc.use_shadows
        and int(getattr(rc, "nflexedge_render", 0)) == 0
        and int(getattr(rc, "nflexface_render", 0)) == 0
    )

    if not inline_rays:
        for camera_id, (width, height), offset in zip(
            rc.camera_ids,
            rc.camera_resolutions,
            rc.ray_offsets,
            strict=True,
        ):
            ek.launch(
                _materialize_camera_rays,
                args=[
                    camera_id,
                    offset,
                    width,
                    height,
                    rc.znear,
                    rc.use_precomputed_rays,
                    m.cam_projection,
                    m.cam_fovy,
                    m.cam_sensorsize,
                    m.cam_intrinsic,
                    d.cam_xpos,
                    d.cam_xmat,
                    rc.local_ray,
                    rc.ray_pnt,
                    rc.ray_vec,
                ],
                device=rc.device,
                dim=(rc.nworld, width * height),
            )

    if rc.bvh_ngeom > 0:
        _rays_surface(
            m=m,
            d=d,
            pnt=rc.ray_pnt,
            vec=rc.ray_vec,
            geomgroup=rc.geomgroup,
            flg_static=True,
            bodyexclude=rc.ray_bodyexclude,
            dist=rc.ray_dist,
            geomid=rc.ray_geomid,
            normal=rc.ray_normal,
            bary_u=rc.ray_bary_u,
            bary_v=rc.ray_bary_v,
            face=rc.ray_face,
            mesh_id=rc.ray_meshid,
            rc=rc,
            cull_backfaces=rc.enable_backface_culling,
            inline_rays=inline_rays,
        )
    else:
        ek.fill(rc.ray_dist, -1.0)
        ek.fill(rc.ray_geomid, -1)
        ek.memset_zero(rc.ray_normal)
        ek.fill(rc.ray_bary_u, 0.0)
        ek.fill(rc.ray_bary_v, 0.0)
        ek.fill(rc.ray_face, -1)
        ek.fill(rc.ray_meshid, -1)
    if rc.has_flex_2d and (rc.render_flex_bvh is None or rc.nflexedge_render > 0):
        # The materialized flex BVH path computes its own normals while
        # refitting, so the staged scan is the only consumer of this buffer.
        ek.memset_zero(rc.flexvert_norm)
        ek.launch(
            bvh.accumulate_flex_vertex_normals,
            args=[
                int(getattr(m, "nflex")),
                m.flex_dim,
                m.flex_vertadr,
                m.flex_elemadr,
                m.flex_elemnum,
                m.flex_elemdataadr,
                m.flex_elem,
                d.flexvert_xpos,
                rc.flexvert_norm,
            ],
            device=rc.device,
            dim=(rc.nworld, int(getattr(m, "nflexelem"))),
        )
        ek.launch(
            bvh.normalize_vertex_normals,
            args=[rc.flexvert_norm],
            device=rc.device,
            dim=(rc.nworld, int(getattr(m, "nflexvert"))),
        )

    ray_flex_surface(
        nworld=rc.nworld,
        total_rays=rc.total_rays,
        nflexedge_render=rc.nflexedge_render,
        nflexface_render=rc.nflexface_render,
        cull_backfaces=rc.enable_backface_culling,
        device=rc.device,
        rc=rc,
        pnt=rc.ray_pnt,
        vec=rc.ray_vec,
        dist=rc.ray_dist,
        geomid=rc.ray_geomid,
        flexid=rc.ray_flexid,
        normal=rc.ray_normal,
        m=m,
        d=d,
    )

    nlight = int(getattr(m, "nlight"))
    if rc.use_shadows and nlight > 0:
        # The shade stage reads `shadow_dist` only for cast-shadow lights, so the
        # per-light distance buffer is only materialized when shadows are on.
        # `ek.full` would round-trip the whole buffer through a host numpy array.
        shadow_dist = ek.empty(
            (rc.nworld, rc.total_rays, nlight),
            dtype=ek.float32,
            device=rc.device,
        )
        ek.fill(shadow_dist, -1.0)
        shadow_pnt = ek.empty((rc.nworld, rc.total_rays), dtype=ek.vec3, device=rc.device)
        shadow_vec = ek.empty((rc.nworld, rc.total_rays), dtype=ek.vec3, device=rc.device)
        shadow_hit_dist = ek.empty((rc.nworld, rc.total_rays), dtype=ek.float32, device=rc.device)
        shadow_hit_geomid = ek.empty((rc.nworld, rc.total_rays), dtype=ek.int32, device=rc.device)
        shadow_hit_flexid = ek.empty((rc.nworld, rc.total_rays), dtype=ek.int32, device=rc.device)
        shadow_hit_normal = ek.empty((rc.nworld, rc.total_rays), dtype=ek.vec3, device=rc.device)
        castshadow = np.asarray(m.light_castshadow.numpy(), dtype=bool)
        for lightid in range(nlight):
            if not bool(np.any(castshadow[:, lightid])):
                continue
            ek.launch(
                _build_shadow_rays,
                args=[
                    lightid,
                    m.light_active,
                    m.light_type,
                    d.light_xpos,
                    d.light_xdir,
                    rc.ray_pnt,
                    rc.ray_vec,
                    rc.ray_dist,
                    rc.ray_geomid,
                    rc.ray_normal,
                    shadow_pnt,
                    shadow_vec,
                ],
                device=rc.device,
                dim=(rc.nworld, rc.total_rays),
            )
            rays(
                m=m,
                d=d,
                pnt=shadow_pnt,
                vec=shadow_vec,
                geomgroup=rc.geomgroup,
                flg_static=True,
                bodyexclude=rc.ray_bodyexclude,
                dist=shadow_hit_dist,
                geomid=shadow_hit_geomid,
                normal=shadow_hit_normal,
                rc=rc,
                cull_backfaces=rc.enable_backface_culling,
            )
            ray_flex_surface(
                nworld=rc.nworld,
                total_rays=rc.total_rays,
                nflexedge_render=rc.nflexedge_render,
                nflexface_render=rc.nflexface_render,
                cull_backfaces=rc.enable_backface_culling,
                device=rc.device,
                rc=rc,
                pnt=shadow_pnt,
                vec=shadow_vec,
                dist=shadow_hit_dist,
                geomid=shadow_hit_geomid,
                flexid=shadow_hit_flexid,
                normal=shadow_hit_normal,
                m=m,
                d=d,
            )
            ek.launch(
                _copy_shadow_distance,
                args=[lightid, shadow_hit_dist, shadow_dist],
                device=rc.device,
                dim=(rc.nworld, rc.total_rays),
            )
    else:
        # `_shade_pack_camera` guards every read with `use_shadows`, so this
        # placeholder is never indexed; `empty` avoids the host round trip that
        # `ek.full` performs for a device array.
        shadow_dist = ek.empty((1, 1, 1), dtype=ek.float32, device=rc.device)

    ek.launch(
        _shade_pack_camera,
        args=[
            nlight,
            rc.use_shadows,
            rc.use_textures,
            rc.render_skybox,
            rc.use_ambient_lighting,
            rc.enable_specular,
            rc.enable_emission,
            rc.enable_per_light_ambient,
            rc.headlight_active,
            rc.headlight_ambient,
            rc.headlight_diffuse,
            rc.headlight_specular,
            rc.background_color,
            rc.cam_id_map,
            rc.ray_camera,
            rc.ray_adr,
            rc.render_rgb,
            rc.render_depth,
            rc.render_seg,
            rc.rgb_adr,
            rc.depth_adr,
            rc.seg_adr,
            rc.tex_adr,
            rc.tex_width,
            rc.tex_height,
            rc.tex_nchannel,
            rc.tex_data,
            m.mesh_faceadr,
            rc.mesh_facetexcoord,
            rc.mesh_texcoord,
            rc.mesh_texcoord_offsets,
            rc.skybox_tex_id,
            rc.skybox_face_width,
            rc.ray_pnt,
            rc.ray_vec,
            d.cam_xmat,
            rc.ray_dist,
            rc.ray_geomid,
            rc.ray_flexid,
            rc.ray_normal,
            rc.ray_bary_u,
            rc.ray_bary_v,
            rc.ray_face,
            rc.ray_meshid,
            rc.flex_rgba,
            m.geom_type,
            m.geom_matid,
            m.geom_rgba,
            d.geom_xpos,
            d.geom_xmat,
            m.mat_texid,
            m.mat_texrepeat,
            m.mat_rgba,
            m.mat_emission,
            m.mat_specular,
            m.mat_shininess,
            m.light_active,
            m.light_castshadow,
            m.light_type,
            m.light_attenuation,
            m.light_cutoff,
            m.light_exponent,
            m.light_ambient,
            m.light_diffuse,
            m.light_specular,
            d.light_xpos,
            d.light_xdir,
            shadow_dist,
            rc.light_attenuation_is_default,
            rc.has_spot_lights,
            rc.rgb_data,
            rc.depth_data,
            rc.seg_data,
            int(inline_rays),
            d.cam_xpos,
            rc.local_ray
        ],
        device=rc.device,
        dim=(rc.nworld, rc.total_rays),
    )
