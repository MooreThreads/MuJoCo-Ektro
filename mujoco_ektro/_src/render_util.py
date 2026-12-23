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

from dataclasses import dataclass

import ektro as ek
import numpy as np
from mujoco_ektro._src.types import PI
from mujoco_ektro._src.types import ProjectionType
from mujoco_ektro._src.types import RenderContext


@dataclass(frozen=True)
class _FormalTextureValue:
    data: ek.EkArray

    @property
    def id(self) -> int:
        return int(self.data.ptr)

    def __array__(self, dtype=None, copy=None):
        del copy
        return np.asarray(self.data.to_numpy(), dtype=dtype)


@ek.kernel
def _convert_texture_data(
    width: int,
    adr: int,
    nc: int,
    tex_data_in: ek.array[ek.uint8],
    tex_data_out: ek.array3d[ek.float32],
):
    x, y = ek.tid()
    offset = adr + (y * width + x) * nc
    r = ek.uint8(0)
    g = ek.uint8(0)
    b = ek.uint8(0)
    if nc > 0:
        r = tex_data_in[offset]
    if nc > 1:
        g = tex_data_in[offset + 1]
    if nc > 2:
        b = tex_data_in[offset + 2]

    scale = 1.0 / 255.0
    tex_data_out[y, x, 0] = ek.cast(ek.float32, r) * scale
    tex_data_out[y, x, 1] = ek.cast(ek.float32, g) * scale
    tex_data_out[y, x, 2] = ek.cast(ek.float32, b) * scale
    tex_data_out[y, x, 3] = 1.0


@ek.func
def compute_ray(
    projection: int,
    fovy: float,
    sensorsize: ek.vec2,
    intrinsic: ek.vec4,
    img_w: int,
    img_h: int,
    px: int,
    py: int,
    znear: float,
) -> ek.vec3:
    if projection == ProjectionType.ORTHOGRAPHIC:
        return ek.vec3(0.0, 0.0, -1.0)

    aspect = float(img_w) / float(img_h)
    sensor_h = sensorsize[1]
    sensor_w = sensorsize[0]
    left = 0.0
    right = 0.0
    top = 0.0
    bottom = 0.0

    if sensor_h != 0.0:
        fx = intrinsic[0]
        fy = intrinsic[1]
        cx = intrinsic[2]
        cy = intrinsic[3]

        target_aspect = float(img_w) / float(img_h)
        sensor_aspect = sensor_w / sensor_h
        if target_aspect > sensor_aspect:
            sensor_h = sensor_w / target_aspect
        elif target_aspect < sensor_aspect:
            sensor_w = sensor_h * target_aspect

        inv_fx_znear = znear / fx
        inv_fy_znear = znear / fy
        left = -inv_fx_znear * (sensor_w * 0.5 - cx)
        right = inv_fx_znear * (sensor_w * 0.5 + cx)
        top = inv_fy_znear * (sensor_h * 0.5 - cy)
        bottom = -inv_fy_znear * (sensor_h * 0.5 + cy)
    else:
        fovy_rad = fovy * (PI / 180.0)
        half_height = znear * ek.math.tan(0.5 * fovy_rad)
        half_width = half_height * aspect
        left = -half_width
        right = half_width
        top = half_height
        bottom = -half_height

    u = (float(px) + 0.5) / float(img_w)
    v = (float(py) + 0.5) / float(img_h)
    x = left + (right - left) * u
    y = top + (bottom - top) * v
    return ek.math.normalize(ek.vec3(x, y, -znear))


@ek.func
def pack_rgba_to_uint32(r: float, g: float, b: float, a: float) -> ek.uint32:
    """Pack RGBA values into the ABGR layout used by the render buffers."""

    return (
        (ek.cast(ek.uint32, a) << ek.uint32(24))
        | (ek.cast(ek.uint32, r) << ek.uint32(16))
        | (ek.cast(ek.uint32, g) << ek.uint32(8))
        | ek.cast(ek.uint32, b)
    )


def create_warp_texture(mjm, tex_id: int, *, device: str | None = None) -> _FormalTextureValue:
    texture_id = int(tex_id)
    tex_adr = int(np.asarray(mjm.tex_adr).reshape(-1)[texture_id])
    tex_width = int(np.asarray(mjm.tex_width).reshape(-1)[texture_id])
    tex_height = int(np.asarray(mjm.tex_height).reshape(-1)[texture_id])
    tex_nchannel = int(np.asarray(mjm.tex_nchannel).reshape(-1)[texture_id])
    device = str(device) if device is not None else str(ek.auto_backend_device())
    tex_data_in = ek.array(
        np.asarray(mjm.tex_data, dtype=np.uint8),
        dtype=ek.uint8,
        device=device,
    )
    tex_data_out = ek.empty(
        (tex_height, tex_width, 4),
        dtype=ek.float32,
        device=device,
    )
    ek.launch(
        _convert_texture_data,
        args=[tex_width, tex_adr, tex_nchannel, tex_data_in, tex_data_out],
        device=device,
        dim=(tex_width, tex_height),
    )
    return _FormalTextureValue(tex_data_out)


@ek.kernel
def _precompute_camera_rays(
    offset: int,
    img_w: int,
    img_h: int,
    projection: int,
    fovy: float,
    sensorsize: ek.vec2,
    intrinsic: ek.vec4,
    znear: float,
    ray_out: ek.array[ek.vec3],
):
    px, py = ek.tid()
    pixelid = py * img_w + px
    ray_out[offset + pixelid] = compute_ray(
        projection,
        fovy,
        sensorsize,
        intrinsic,
        img_w,
        img_h,
        px,
        py,
        znear,
    )


@ek.kernel
def unpack_rgb_kernel(
    packed: ek.array2d[ek.uint32],
    rgb_adr: ek.array[ek.int32],
    camera_index: int,
    rgb_out: ek.array3d[ek.vec3],
):
    wid, pixelid = ek.tid()
    xid = pixelid % rgb_out.shape[2]
    yid = pixelid // rgb_out.shape[2]
    value = packed[wid, rgb_adr[camera_index] + pixelid]
    scale = 1.0 / 255.0
    blue = ek.cast(ek.float32, value & ek.uint32(0xFF)) * scale
    green = ek.cast(
        ek.float32,
        (value >> ek.uint32(8)) & ek.uint32(0xFF),
    ) * scale
    red = ek.cast(
        ek.float32,
        (value >> ek.uint32(16)) & ek.uint32(0xFF),
    ) * scale
    rgb_out[wid, yid, xid] = ek.vec3(red, green, blue)


@ek.kernel
def extract_depth_kernel(
    depth_data: ek.array2d[ek.float32],
    depth_adr: ek.array[ek.int32],
    camera_index: int,
    depth_scale: float,
    depth_out: ek.array3d[ek.float32],
):
    wid, pixelid = ek.tid()
    xid = pixelid % depth_out.shape[2]
    yid = pixelid // depth_out.shape[2]
    value = depth_data[wid, depth_adr[camera_index] + pixelid] / depth_scale
    depth_out[wid, yid, xid] = ek.math.clamp(value, 0.0, 1.0)


@ek.kernel
def _extract_seg_kernel(
    seg_data: ek.array2d[ek.vec2i],
    seg_adr: ek.array[ek.int32],
    camera_index: int,
    seg_out: ek.array3d[ek.vec2i],
):
    wid, pixelid = ek.tid()
    xid = pixelid % seg_out.shape[2]
    yid = pixelid // seg_out.shape[2]
    offset = seg_adr[camera_index]
    seg_out[wid, yid, xid] = seg_data[wid, offset + pixelid]


def _validate_camera_output(rc, camera_index: int, output, name: str) -> tuple[int, int, int]:
    camera = int(camera_index)
    if camera < 0 or camera >= int(rc.nrender):
        raise IndexError(f"{name} camera_index {camera} is outside [0, {rc.nrender})")
    if not isinstance(output, ek.EkArray):
        raise TypeError(f"{name} output must be an Ektro array")
    width, height = rc.camera_resolutions[camera]
    expected = (int(rc.nworld), int(height), int(width))
    if tuple(output.shape) != expected:
        raise ValueError(f"{name} output shape must be {expected}, got {output.shape}")
    if str(output.device) != str(rc.device):
        raise ValueError(f"{name} output is on {output.device}, render context is on {rc.device}")
    return camera, int(width), int(height)


def get_rgb(rc: RenderContext, camera_index: int, rgb_out: ek.array3d[ek.vec3]) -> None:
    """Get the RGB data output from the render context buffers for a given camera index."""
    camera, width, height = _validate_camera_output(rc, camera_index, rgb_out, "get_rgb")
    if rgb_out.dtype is not ek.normalize_dtype(ek.vec3):
        raise TypeError("get_rgb output must have vec3 dtype")
    ek.launch(
        unpack_rgb_kernel,
        args=[rc.rgb_data, rc.rgb_adr, camera, rgb_out],
        device=rc.device,
        dim=(int(rc.nworld), width * height),
    )


def get_depth(rc: RenderContext, camera_index: int, depth_scale: float, depth_out: ek.array3d[ek.float32]) -> None:
    """Get the depth data output from the render context buffers for a given camera index."""
    camera, width, height = _validate_camera_output(rc, camera_index, depth_out, "get_depth")
    if depth_out.dtype is not ek.normalize_dtype(ek.float32):
        raise TypeError("get_depth output must have float32 dtype")
    scale = float(depth_scale)
    if scale == 0.0:
        raise ValueError("depth_scale must be nonzero")
    ek.launch(
        extract_depth_kernel,
        args=[rc.depth_data, rc.depth_adr, camera, scale, depth_out],
        device=rc.device,
        dim=(int(rc.nworld), width * height),
    )


def get_segmentation(rc: RenderContext, camera_index: int, seg_out: ek.array3d[ek.vec2i]) -> None:
    """Get the segmentation data from the render context buffers for a given camera index."""
    camera = int(camera_index)
    width, height = rc.camera_resolutions[camera]
    ek.launch(
        _extract_seg_kernel,
        args=[rc.seg_data, rc.seg_adr, camera, seg_out],
        device=rc.device,
        dim=(int(rc.nworld), int(width) * int(height)),
    )
