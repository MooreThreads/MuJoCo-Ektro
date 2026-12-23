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

import functools
import inspect
import time
import warnings

import ektro as ek
_STACK: dict | None = None
_KERNEL_CACHE: dict[tuple, object] = {}


class EventTracer:
    """Host-side event tracer compatible with MuJoCo Warp's trace shape."""

    def __init__(self, enabled: bool = True):
        global _STACK
        if _STACK is not None:
            raise ValueError("only one EventTracer can run at a time")
        if enabled:
            _STACK = {}

    def __enter__(self):
        return self

    def trace(self) -> dict:
        global _STACK
        if _STACK is None:
            return {}

        result = {}
        for key, value in _STACK.items():
            events, sub_stack = value
            saved_stack = _STACK
            _STACK = sub_stack
            sub_trace = self.trace()
            _STACK = saved_stack
            result[key] = (events, sub_trace)
        return result

    def __exit__(self, exc_type, exc_value, traceback):
        global _STACK
        _STACK = None


def _merge(a: dict, b: dict) -> dict:
    if not a or not b:
        return dict(**a, **b)
    if set(a) != set(b):
        raise ValueError("incompatible stacks")
    result = {}
    for key in a:
        a_events, a_substack = a[key]
        b_events, b_substack = b[key]
        result[key] = (a_events + b_events, _merge(a_substack, b_substack))
    return result


def event_scope(fn, name: str = ""):
    trace_name = name or getattr(fn, "__name__")

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        global _STACK
        if _STACK is None:
            return fn(*args, **kwargs)

        for frame_info in inspect.stack():
            if frame_info.function in ("capture_while", "capture_if"):
                return fn(*args, **kwargs)

        saved_stack = _STACK
        _STACK = {}
        begin = time.perf_counter()
        result = fn(*args, **kwargs)
        elapsed_ms = (time.perf_counter() - begin) * 1000.0
        sub_stack = _STACK
        _STACK = saved_stack

        prev_events, prev_substack = _STACK.get(trace_name, ((), {}))
        _STACK[trace_name] = (prev_events + (elapsed_ms,), _merge(prev_substack, sub_stack))
        return result

    return wrapper


def cache_kernel(func):
    @functools.wraps(func)
    def wrapper(*args):
        def _normalize_arg(value):
            if hasattr(value, "size"):
                return ("size", value.size)
            if isinstance(value, list):
                return tuple(_normalize_arg(item) for item in value)
            if isinstance(value, tuple):
                return tuple(_normalize_arg(item) for item in value)
            return (type(value), value)

        key = (func, tuple(_normalize_arg(arg) for arg in args))
        if key not in _KERNEL_CACHE:
            _KERNEL_CACHE[key] = func(*args)
        return _KERNEL_CACHE[key]

    return wrapper


def _has_gpu_device(devices) -> bool:
    return any(str(device).split(":", 1)[0] in ("musa", "vulkan") for device in devices)


def _is_conditional_graph_supported() -> bool | None:
    checker = getattr(ek, "is_conditional_graph_supported", None)
    if checker is None:
        return None
    return bool(checker())


def check_toolkit_driver():
    devices = ek.get_devices()
    if not _has_gpu_device(devices):
        return None

    conditional_graph_supported = _is_conditional_graph_supported()
    if conditional_graph_supported is not False:
        return None

    warnings.warn(
        """
        Conditional graph nodes are not supported by the current GPU runtime/driver.
        Model.opt.graph_conditional should be set to False.
        """,
        stacklevel=2,
    )
    return None
