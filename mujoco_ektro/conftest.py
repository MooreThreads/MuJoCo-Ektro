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

import os

import ektro as ek
import numpy as np
from mujoco_ektro._src.types import vec10 as vec10f


def pytest_addoption(parser):
    parser.addoption("--cpu", action="store_true", default=False, help="run tests with cpu")
    parser.addoption("--device", action="store", default=None, help="run tests with an explicit Ektro device")


def pytest_configure(config):
    if config.getoption("--cpu"):
        os.environ["MUJOCO_EKTRO_TEST_DEVICE"] = "cpu"
    device = config.getoption("--device")
    if device:
        os.environ["MUJOCO_EKTRO_TEST_DEVICE"] = device

def array_from_data(data, *, shape, dtype, device=None):
    logical_shape = tuple(int(item) for item in shape)
    element_shape = tuple(getattr(dtype, "_ek_shape", ()))
    storage = np.asarray(data).reshape(logical_shape + element_shape)
    kwargs = {} if device is None else {"device": device}
    return ek.array(storage, dtype=dtype, **kwargs)


def array_assign(destination, source):
    if not isinstance(source, ek.EkArray):
        source = ek.array.from_numpy(source, dtype=destination.dtype, device=destination.device)
    if source.dtype is not destination.dtype:
        raise TypeError("array assignment requires identical dtypes")
    if source.size != destination.size:
        raise ValueError("array assignment requires identical element counts")
    if source.shape == destination.shape:
        destination.assign(source)
        return
    ek.copy(destination, source)


def type_is_composite(value):
    return bool(getattr(value, "_ek_shape", ()))


def device_is_gpu():
    return os.environ.get("MUJOCO_EKTRO_TEST_DEVICE", "cpu").split(":", 1)[0] in ("musa", "vulkan")


def device():
    return os.environ.get("MUJOCO_EKTRO_TEST_DEVICE", "cpu")


def graph_capture_supported():
    return (
        bool(ek.is_graph_supported(device()))
        and hasattr(ek, "graph")
        and callable(getattr(ek.graph, "capture", None))
    )


@ek.kernel
def fill_vec3_2d(array: ek.array2d[ek.vec3], value: ek.float32):
    row, column = ek.tid()
    array[row, column] = ek.vec3(value, value, value)


@ek.kernel
def fill_quat_2d(array: ek.array2d[ek.quat], value: ek.float32):
    row, column = ek.tid()
    array[row, column] = ek.quat(value, value, value, value)


@ek.kernel
def fill_mat33_2d(array: ek.array2d[ek.mat33], value: ek.float32):
    row, column = ek.tid()
    array[row, column] = ek.mat33(
        value,
        value,
        value,
        value,
        value,
        value,
        value,
        value,
        value,
    )


@ek.kernel
def fill_vec10f_2d(array: ek.array2d[vec10f], value: ek.float32):
    row, column = ek.tid()
    array[row, column] = vec10f(value, value, value, value, value, value, value, value, value, value)


@ek.kernel
def fill_spatial_vector_2d(array: ek.array2d[ek.spatial_vector], value: ek.float32):
    row, column = ek.tid()
    array[row, column] = ek.spatial_vector(value, value, value, value, value, value)


def array_fill(array, value):
    try:
        ek.fill(array, value)
        return
    except (TypeError, ValueError):
        pass
    if array.is_contiguous:
        source = ek.full(array.shape, value, dtype=array.dtype, device=array.device)
        ek.copy(array, source)
        return
    if array.ndim != 2:
        raise NotImplementedError(f"array fill supports only rank-2 non-contiguous views, got rank {array.ndim}")
    if array.dtype == ek.vec3:
        kernel = fill_vec3_2d
    elif array.dtype == ek.quat:
        kernel = fill_quat_2d
    elif array.dtype == ek.mat33:
        kernel = fill_mat33_2d
    elif array.dtype == vec10f:
        kernel = fill_vec10f_2d
    elif array.dtype == ek.spatial_vector:
        kernel = fill_spatial_vector_2d
    else:
        raise NotImplementedError(f"array fill does not support non-contiguous dtype {array.dtype}")
    ek.launch(kernel, args=[array, float(value)], device=array.device, dim=tuple(int(axis) for axis in array.shape))
