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

import ektro as ek
from mujoco_ektro._src.types import Data
from mujoco_ektro._src.types import MJ_MINVAL
from mujoco_ektro._src.types import Model


@ek.kernel
def _init_ctrl_history_kernel(
    actuator_history: ek.array[ek.vec2i],
    actuator_historyadr: ek.array[ek.int32],
    ctrlid: int,
    times: ek.array[ek.float32],
    values: ek.array2d[ek.float32],
    has_times: int,
    history_out: ek.array2d[ek.float32],
):
    worldid = ek.tid()
    hist = actuator_history[ctrlid]
    nsample = hist[0]
    buf_offset = actuator_historyadr[ctrlid]
    user = history_out[worldid, buf_offset]
    history_out[worldid, buf_offset + 1] = float(nsample - 1)
    times_offset = buf_offset + 2
    values_offset = buf_offset + 2 + nsample

    i = 0
    while i < nsample:
        if has_times != 0:
            history_out[worldid, times_offset + i] = times[i]
        else:
            history_out[worldid, times_offset + i] = -1.0e30
        history_out[worldid, values_offset + i] = values[worldid, i]
        i += 1

    history_out[worldid, buf_offset] = user


@ek.kernel
def _init_sensor_history_kernel(
    sensor_history: ek.array[ek.vec2i],
    sensor_historyadr: ek.array[ek.int32],
    sensor_dim_arr: ek.array[ek.int32],
    sensorid: int,
    times: ek.array[ek.float32],
    values: ek.array2d[ek.float32],
    phase: ek.array[ek.float32],
    has_times: int,
    history_out: ek.array2d[ek.float32],
):
    worldid = ek.tid()
    hist = sensor_history[sensorid]
    nsample = hist[0]
    dim = sensor_dim_arr[sensorid]
    buf_offset = sensor_historyadr[sensorid]
    history_out[worldid, buf_offset] = phase[worldid]
    history_out[worldid, buf_offset + 1] = float(nsample - 1)
    times_offset = buf_offset + 2
    values_offset = buf_offset + 2 + nsample

    for i in range(nsample):
        if has_times != 0:
            history_out[worldid, times_offset + i] = times[i]
        else:
            history_out[worldid, times_offset + i] = -1.0e30

        for j in range(dim):
            history_out[worldid, values_offset + i * dim + j] = values[worldid, i * dim + j]


@ek.func
def _history_wrap_index(value: int, nsample: int) -> int:
    out = value
    while out >= nsample:
        out -= nsample
    return out


@ek.func
def _history_physical_index(cursor: int, n: int, logical: int) -> int:
    """Convert a logical history index to its circular buffer position."""

    return _history_wrap_index(cursor + 1 + logical, n)


@ek.func
def _history_find_index(
    history_in: ek.array2d[ek.float32],
    worldid: int,
    buf_offset: int,
    n: int,
    cursor: int,
    t: float,
) -> int:
    """Find the logical history sample whose time is the upper bracket for ``t``."""

    return _history_find_hi(history_in, worldid, buf_offset + 2, cursor, n, t)


@ek.func
def _history_find_hi(
    history_in: ek.array2d[ek.float32],
    worldid: int,
    times_offset: int,
    cursor: int,
    nsample: int,
    t: float,
) -> int:
    hi = nsample - 1
    logical = 1
    found = 0
    while logical < nsample:
        scan_phys = _history_wrap_index(cursor + 1 + logical, nsample)
        if found == 0:
            if history_in[worldid, times_offset + scan_phys] >= t:
                hi = logical
                found = 1
        logical += 1
    return hi


@ek.func
def _history_read_scalar(
    history_in: ek.array2d[ek.float32],
    worldid: int,
    buf_offset: int,
    nsample: int,
    interp_val: int,
    t: float,
) -> float:
    cursor = ek.cast(ek.int32, history_in[worldid, buf_offset + 1])
    times_offset = buf_offset + 2
    values_offset = buf_offset + 2 + nsample
    oldest_phys = _history_wrap_index(cursor + 1, nsample)
    newest_phys = cursor
    t_oldest = history_in[worldid, times_offset + oldest_phys]
    t_newest = history_in[worldid, times_offset + newest_phys]

    if t <= t_oldest + 1.0e-6:
        return history_in[worldid, values_offset + oldest_phys]
    if t >= t_newest - 1.0e-6:
        return history_in[worldid, values_offset + newest_phys]

    hi = _history_find_hi(history_in, worldid, times_offset, cursor, nsample, t)
    phys_hi = _history_wrap_index(cursor + 1 + hi, nsample)
    diff = t - history_in[worldid, times_offset + phys_hi]
    if diff < 0.0:
        diff = -diff
    if diff < 1.0e-6:
        return history_in[worldid, values_offset + phys_hi]

    phys_lo = _history_wrap_index(cursor + hi, nsample)
    if interp_val == 0:
        return history_in[worldid, values_offset + phys_lo]

    dt = history_in[worldid, times_offset + phys_hi] - history_in[worldid, times_offset + phys_lo]
    alpha = (t - history_in[worldid, times_offset + phys_lo]) / dt
    v_lo = history_in[worldid, values_offset + phys_lo]
    v_hi = history_in[worldid, values_offset + phys_hi]
    if interp_val == 1:
        return v_lo + alpha * (v_hi - v_lo)

    alpha2 = alpha * alpha
    alpha3 = alpha2 * alpha
    h00 = 2.0 * alpha3 - 3.0 * alpha2 + 1.0
    h10 = alpha3 - 2.0 * alpha2 + alpha
    h01 = -2.0 * alpha3 + 3.0 * alpha2
    h11 = alpha3 - alpha2

    m_lo = 0.0
    if hi > 1:
        phys_lo_prev = _history_wrap_index(cursor + hi - 1, nsample)
        dt_lo = history_in[worldid, times_offset + phys_hi] - history_in[worldid, times_offset + phys_lo_prev]
        m_lo = (v_hi - history_in[worldid, values_offset + phys_lo_prev]) / dt_lo

    m_hi = 0.0
    if hi < nsample - 1:
        phys_hi_next = _history_wrap_index(cursor + 1 + hi + 1, nsample)
        dt_hi = history_in[worldid, times_offset + phys_hi_next] - history_in[worldid, times_offset + phys_lo]
        m_hi = (history_in[worldid, values_offset + phys_hi_next] - v_lo) / dt_hi

    return h00 * v_lo + h10 * dt * m_lo + h01 * v_hi + h11 * dt * m_hi


@ek.func
def _history_read_vector(
    adr: int,
    history_in: ek.array2d[ek.float32],
    worldid: int,
    buf_offset: int,
    n: int,
    dim: int,
    t: float,
    interp: int,
    result_out: ek.array2d[ek.float32],
) -> int:
    """Read a vector history segment using the same interpolation as scalars."""

    cursor = ek.cast(ek.int32, history_in[worldid, buf_offset + 1])
    times_offset = buf_offset + 2
    values_offset = buf_offset + 2 + n
    oldest = _history_physical_index(cursor, n, 0)
    newest = _history_physical_index(cursor, n, n - 1)
    oldest_time = history_in[worldid, times_offset + oldest]
    newest_time = history_in[worldid, times_offset + newest]

    sample = oldest
    if t >= newest_time - 1.0e-6:
        sample = newest
    elif t > oldest_time + 1.0e-6:
        hi = _history_find_index(history_in, worldid, buf_offset, n, cursor, t)
        sample = _history_physical_index(cursor, n, hi)

    if interp == 0 or t <= oldest_time + 1.0e-6 or t >= newest_time - 1.0e-6:
        for index in range(dim):
            result_out[worldid, adr + index] = history_in[worldid, values_offset + sample * dim + index]
        return 1

    hi = _history_find_index(history_in, worldid, buf_offset, n, cursor, t)
    phys_hi = _history_physical_index(cursor, n, hi)
    phys_lo = _history_physical_index(cursor, n, hi - 1)
    dt = history_in[worldid, times_offset + phys_hi] - history_in[worldid, times_offset + phys_lo]
    alpha = (t - history_in[worldid, times_offset + phys_lo]) / dt
    for index in range(dim):
        lower = history_in[worldid, values_offset + phys_lo * dim + index]
        upper = history_in[worldid, values_offset + phys_hi * dim + index]
        result_out[worldid, adr + index] = lower + alpha * (upper - lower)
    return 1


@ek.func
def _history_insert_scalar(
    worldid: int,
    buf_offset: int,
    n: int,
    t: float,
    value: float,
    history_out: ek.array2d[ek.float32],
):
    """Insert one scalar sample into a circular history segment."""

    cursor = ek.cast(ek.int32, history_out[worldid, buf_offset + 1])
    cursor = _history_wrap_index(cursor + 1, n)
    history_out[worldid, buf_offset + 1] = float(cursor)
    history_out[worldid, buf_offset + 2 + cursor] = t
    history_out[worldid, buf_offset + 2 + n + cursor] = value


@ek.func
def _history_insert_vector(
    worldid: int,
    buf_offset: int,
    n: int,
    dim: int,
    t: float,
    src: ek.array2d[ek.float32],
    src_adr: int,
    history_out: ek.array2d[ek.float32],
):
    """Insert one vector sample into a circular history segment."""

    cursor = ek.cast(ek.int32, history_out[worldid, buf_offset + 1])
    cursor = _history_wrap_index(cursor + 1, n)
    history_out[worldid, buf_offset + 1] = float(cursor)
    history_out[worldid, buf_offset + 2 + cursor] = t
    values_offset = buf_offset + 2 + n
    for index in range(dim):
        history_out[worldid, values_offset + cursor * dim + index] = src[worldid, src_adr + index]


@ek.kernel
def _read_ctrl_kernel(
    actuator_history: ek.array[ek.vec2i],
    actuator_historyadr: ek.array[ek.int32],
    actuator_delay: ek.array[ek.float32],
    time_in: ek.array[ek.float32],
    history_in: ek.array2d[ek.float32],
    ctrl_in: ek.array2d[ek.float32],
    uid: int,
    interp: int,
    result_out: ek.array[ek.float32],
):
    worldid = ek.tid()
    hist = actuator_history[uid]
    nsample = hist[0]
    if nsample == 0:
        result_out[worldid] = ctrl_in[worldid, uid]
        return

    interp_val = interp
    if interp_val < 0:
        interp_val = hist[1]
    t = time_in[worldid] - actuator_delay[uid]
    result_out[worldid] = _history_read_scalar(
        history_in,
        worldid,
        actuator_historyadr[uid],
        nsample,
        interp_val,
        t,
    )


@ek.kernel
def _read_ctrl_delayed_kernel(
    actuator_history: ek.array[ek.vec2i],
    actuator_historyadr: ek.array[ek.int32],
    actuator_delay: ek.array[ek.float32],
    time_in: ek.array[ek.float32],
    history_in: ek.array2d[ek.float32],
    ctrl_in: ek.array2d[ek.float32],
    ctrl_out: ek.array2d[ek.float32],
):
    worldid, uid = ek.tid()
    hist = actuator_history[uid]
    nsample = hist[0]
    delay = actuator_delay[uid]
    if nsample == 0 or delay == 0.0:
        ctrl_out[worldid, uid] = ctrl_in[worldid, uid]
        return

    ctrl_out[worldid, uid] = _history_read_scalar(
        history_in,
        worldid,
        actuator_historyadr[uid],
        nsample,
        hist[1],
        time_in[worldid] - delay,
    )


@ek.kernel
def _read_sensor_kernel(
    sensor_dim: ek.array[ek.int32],
    sensor_adr: ek.array[ek.int32],
    sensor_history: ek.array[ek.vec2i],
    sensor_historyadr: ek.array[ek.int32],
    sensor_delay: ek.array[ek.float32],
    time_in: ek.array[ek.float32],
    history_in: ek.array2d[ek.float32],
    sensordata_in: ek.array2d[ek.float32],
    sid: int,
    interp: int,
    result_out: ek.array2d[ek.float32],
):
    worldid = ek.tid()
    hist = sensor_history[sid]
    nsample = hist[0]
    dim = sensor_dim[sid]
    adr = sensor_adr[sid]
    if nsample == 0:
        d = 0
        while d < dim:
            result_out[worldid, d] = sensordata_in[worldid, adr + d]
            d += 1
        return

    interp_val = interp
    if interp_val < 0:
        interp_val = hist[1]
    t = time_in[worldid] - sensor_delay[sid]
    buf_offset = sensor_historyadr[sid]
    cursor = ek.cast(ek.int32, history_in[worldid, buf_offset + 1])
    times_offset = buf_offset + 2
    values_offset = buf_offset + 2 + nsample
    oldest_phys = _history_wrap_index(cursor + 1, nsample)
    newest_phys = cursor
    t_oldest = history_in[worldid, times_offset + oldest_phys]
    t_newest = history_in[worldid, times_offset + newest_phys]

    if t <= t_oldest + 1.0e-6:
        d = 0
        while d < dim:
            result_out[worldid, d] = history_in[worldid, values_offset + oldest_phys * dim + d]
            d += 1
        return
    if t >= t_newest - 1.0e-6:
        d = 0
        while d < dim:
            result_out[worldid, d] = history_in[worldid, values_offset + newest_phys * dim + d]
            d += 1
        return

    hi = _history_find_hi(history_in, worldid, times_offset, cursor, nsample, t)
    phys_hi = _history_wrap_index(cursor + 1 + hi, nsample)
    diff = t - history_in[worldid, times_offset + phys_hi]
    if diff < 0.0:
        diff = -diff
    if diff < 1.0e-6:
        d = 0
        while d < dim:
            result_out[worldid, d] = history_in[worldid, values_offset + phys_hi * dim + d]
            d += 1
        return

    phys_lo = _history_wrap_index(cursor + hi, nsample)
    dt = history_in[worldid, times_offset + phys_hi] - history_in[worldid, times_offset + phys_lo]
    alpha = (t - history_in[worldid, times_offset + phys_lo]) / dt
    d = 0
    while d < dim:
        if interp_val == 0:
            result_out[worldid, d] = history_in[worldid, values_offset + phys_lo * dim + d]
        else:
            v_lo = history_in[worldid, values_offset + phys_lo * dim + d]
            v_hi = history_in[worldid, values_offset + phys_hi * dim + d]
            if interp_val == 1:
                result_out[worldid, d] = v_lo + alpha * (v_hi - v_lo)
            else:
                alpha2 = alpha * alpha
                alpha3 = alpha2 * alpha
                h00 = 2.0 * alpha3 - 3.0 * alpha2 + 1.0
                h10 = alpha3 - 2.0 * alpha2 + alpha
                h01 = -2.0 * alpha3 + 3.0 * alpha2
                h11 = alpha3 - alpha2
                m_lo = 0.0
                if hi > 1:
                    phys_lo_prev = _history_wrap_index(cursor + hi - 1, nsample)
                    dt_lo = history_in[worldid, times_offset + phys_hi] - history_in[
                        worldid,
                        times_offset + phys_lo_prev,
                    ]
                    m_lo = (v_hi - history_in[worldid, values_offset + phys_lo_prev * dim + d]) / dt_lo
                m_hi = 0.0
                if hi < nsample - 1:
                    phys_hi_next = _history_wrap_index(cursor + 1 + hi + 1, nsample)
                    dt_hi = history_in[worldid, times_offset + phys_hi_next] - history_in[
                        worldid,
                        times_offset + phys_lo,
                    ]
                    m_hi = (history_in[worldid, values_offset + phys_hi_next * dim + d] - v_lo) / dt_hi
                result_out[worldid, d] = h00 * v_lo + h10 * dt * m_lo + h01 * v_hi + h11 * dt * m_hi
        d += 1


@ek.kernel
def _apply_sensor_delay_kernel(
    sensor_dim: ek.array[ek.int32],
    sensor_adr: ek.array[ek.int32],
    sensor_history: ek.array[ek.vec2i],
    sensor_historyadr: ek.array[ek.int32],
    sensor_delay: ek.array[ek.float32],
    sensor_interval: ek.array[ek.vec2],
    time_in: ek.array[ek.float32],
    history_in: ek.array2d[ek.float32],
    sensor_ids: ek.array[ek.int32],
    sensordata_out: ek.array2d[ek.float32],
):
    worldid, idx = ek.tid()
    sid = sensor_ids[idx]

    hist = sensor_history[sid]
    nsample = hist[0]
    if nsample > 0:
        dim = sensor_dim[sid]
        adr = sensor_adr[sid]
        interp_val = hist[1]
        buf_offset = sensor_historyadr[sid]
        t = time_in[worldid]
        delay = sensor_delay[sid]

        should_read = 0
        read_t = t
        if delay > 0.0:
            should_read = 1
            read_t = t - delay
        else:
            interval_val = sensor_interval[sid]
            period = interval_val[0]
            if period > 0.0:
                time_prev = history_in[worldid, buf_offset]
                if time_prev + period > t:
                    should_read = 1

        if should_read != 0:
            cursor = ek.cast(ek.int32, history_in[worldid, buf_offset + 1])
            times_offset = buf_offset + 2
            values_offset = buf_offset + 2 + nsample

            oldest_phys = _history_wrap_index(cursor + 1, nsample)
            newest_phys = cursor

            t_oldest = history_in[worldid, times_offset + oldest_phys]
            t_newest = history_in[worldid, times_offset + newest_phys]

            if read_t <= t_oldest + 1.0e-6:
                for d in range(dim):
                    sensordata_out[worldid, adr + d] = history_in[
                        worldid, values_offset + oldest_phys * dim + d
                    ]
            elif read_t >= t_newest - 1.0e-6:
                for d in range(dim):
                    sensordata_out[worldid, adr + d] = history_in[
                        worldid, values_offset + newest_phys * dim + d
                    ]
            else:
                hi = nsample - 1
                found = 0
                for logical in range(1, nsample):
                    scan_phys = _history_wrap_index(cursor + 1 + logical, nsample)
                    if found == 0 and history_in[worldid, times_offset + scan_phys] >= read_t:
                        hi = logical
                        found = 1

                phys_i = _history_wrap_index(cursor + 1 + hi, nsample)

                diff = read_t - history_in[worldid, times_offset + phys_i]
                if diff < 0.0:
                    diff = -diff

                if diff < 1.0e-6:
                    for d in range(dim):
                        sensordata_out[worldid, adr + d] = history_in[
                            worldid, values_offset + phys_i * dim + d
                        ]
                else:
                    phys_lo = _history_wrap_index(cursor + hi, nsample)
                    phys_hi = phys_i

                    if interp_val == 0:
                        for d in range(dim):
                            sensordata_out[worldid, adr + d] = history_in[
                                worldid, values_offset + phys_lo * dim + d
                            ]
                    else:
                        dt = history_in[worldid, times_offset + phys_hi] - history_in[
                            worldid, times_offset + phys_lo
                        ]
                        alpha = (read_t - history_in[worldid, times_offset + phys_lo]) / dt

                        if interp_val == 1:
                            for d in range(dim):
                                v_lo = history_in[worldid, values_offset + phys_lo * dim + d]
                                v_hi = history_in[worldid, values_offset + phys_hi * dim + d]
                                sensordata_out[worldid, adr + d] = v_lo + alpha * (v_hi - v_lo)
                        else:
                            alpha2 = alpha * alpha
                            alpha3 = alpha2 * alpha
                            h00 = 2.0 * alpha3 - 3.0 * alpha2 + 1.0
                            h10 = alpha3 - 2.0 * alpha2 + alpha
                            h01 = -2.0 * alpha3 + 3.0 * alpha2
                            h11 = alpha3 - alpha2

                            for d in range(dim):
                                v_lo = history_in[worldid, values_offset + phys_lo * dim + d]
                                v_hi = history_in[worldid, values_offset + phys_hi * dim + d]

                                m_lo = 0.0
                                if hi > 1:
                                    phys_lo_prev = _history_wrap_index(cursor + hi - 1, nsample)
                                    dt_lo = (
                                        history_in[worldid, times_offset + phys_hi]
                                        - history_in[worldid, times_offset + phys_lo_prev]
                                    )
                                    m_lo = (
                                        v_hi
                                        - history_in[worldid, values_offset + phys_lo_prev * dim + d]
                                    ) / dt_lo

                                m_hi = 0.0
                                if hi < nsample - 1:
                                    phys_hi_next = _history_wrap_index(cursor + 1 + hi + 1, nsample)
                                    dt_hi = (
                                        history_in[worldid, times_offset + phys_hi_next]
                                        - history_in[worldid, times_offset + phys_lo]
                                    )
                                    m_hi = (
                                        history_in[worldid, values_offset + phys_hi_next * dim + d]
                                        - v_lo
                                    ) / dt_hi

                                sensordata_out[worldid, adr + d] = (
                                    h00 * v_lo
                                    + h10 * dt * m_lo
                                    + h01 * v_hi
                                    + h11 * dt * m_hi
                                )


@ek.kernel
def _insert_ctrl_history_kernel(
    actuator_history: ek.array[ek.vec2i],
    actuator_historyadr: ek.array[ek.int32],
    time_in: ek.array[ek.float32],
    ctrl_in: ek.array2d[ek.float32],
    history_out: ek.array2d[ek.float32],
):
    worldid, uid = ek.tid()
    hist = actuator_history[uid]
    nsample = hist[0]
    if nsample == 0:
        return

    buf_offset = actuator_historyadr[uid]
    t = time_in[worldid]
    value = ctrl_in[worldid, uid]
    cursor = ek.cast(ek.int32, history_out[worldid, buf_offset + 1])
    times_offset = buf_offset + 2
    values_offset = buf_offset + 2 + nsample
    cursor += 1
    while cursor >= nsample:
        cursor -= nsample
    history_out[worldid, buf_offset + 1] = float(cursor)
    history_out[worldid, times_offset + cursor] = t
    history_out[worldid, values_offset + cursor] = value


@ek.kernel
def _insert_sensor_history_stage(
    sensor_dim: ek.array[ek.int32],
    sensor_adr: ek.array[ek.int32],
    sensor_history: ek.array[ek.vec2i],
    sensor_historyadr: ek.array[ek.int32],
    sensor_delay: ek.array[ek.float32],
    sensor_interval: ek.array[ek.vec2],
    time_in: ek.array[ek.float32],
    sensordata_in: ek.array2d[ek.float32],
    sensor_ids: ek.array[ek.int32],
    history_out: ek.array2d[ek.float32],
):
    worldid, idx = ek.tid()
    sid = sensor_ids[idx]
    hist = sensor_history[sid]
    nsample = hist[0]
    if nsample == 0:
        return

    buf_offset = sensor_historyadr[sid]
    dim = sensor_dim[sid]
    period = sensor_interval[sid][0]
    t = time_in[worldid]
    should_insert = 1
    if period > 0.0:
        time_prev = history_out[worldid, buf_offset]
        should_insert = 0
        if time_prev + period <= t:
            history_out[worldid, buf_offset] = time_prev + period
            should_insert = 1
    if should_insert == 0:
        return

    src_adr = sensor_adr[sid]
    cursor = ek.cast(ek.int32, history_out[worldid, buf_offset + 1])
    times_offset = buf_offset + 2
    values_offset = buf_offset + 2 + nsample
    cursor += 1
    while cursor >= nsample:
        cursor -= nsample
    history_out[worldid, buf_offset + 1] = float(cursor)
    history_out[worldid, times_offset + cursor] = t
    d = 0
    while d < dim:
        history_out[worldid, values_offset + cursor * dim + d] = sensordata_in[worldid, src_adr + d]
        d += 1


def _history_device(data: object) -> str:
    history = getattr(data, "history", None)
    if not isinstance(history, ek.EkArray):
        raise ValueError("formal history requires Data.history to be an Ektro array")
    return history.device


def _history_array(value: object, name: str, device: str, rank: int) -> ek.EkArray:
    if not isinstance(value, ek.EkArray):
        raise TypeError(f"{name} must be an Ektro array")
    if value.device != device:
        raise ValueError(f"{name} is on {value.device}, expected {device}")
    if value.ndim != rank:
        raise ValueError(f"{name} must have rank {rank}, got {value.ndim}")
    if value.dtype is not ek.float32:
        raise TypeError(f"{name} must have dtype {ek.float32}, got {value.dtype}")
    return value


def _validate_history_times(times: ek.EkArray) -> None:
    t_np = times.numpy()
    for i in range(len(t_np) - 1):
        if t_np[i + 1] - t_np[i] < MJ_MINVAL:
            raise ValueError(
                f"times must be strictly increasing, got times[{i}]={t_np[i]} >= times[{i + 1}]={t_np[i + 1]}"
            )


def init_ctrl_history(
    m: Model,
    d: Data,
    ctrlid: int,
    times: ek.array[ek.float32],
    values: ek.array2d[ek.float32],
) -> None:
    """Initialize an actuator history segment using only Ektro arrays."""
    device = _history_device(d)
    values_array = _history_array(values, "values", device, 2)
    if times is None:
        times_array = ek.empty((0,), dtype=ek.float32, device=device)
        has_times = 0
    else:
        times_array = _history_array(times, "times", device, 1)
        _validate_history_times(times_array)
        has_times = 1
    ek.launch(
        _init_ctrl_history_kernel,
        args=[
            m.actuator_history,
            m.actuator_historyadr,
            int(ctrlid),
            times_array,
            values_array,
            has_times,
            d.history,
        ],
        device=device,
        dim=int(d.nworld),
    )


def init_sensor_history(
    m: Model,
    d: Data,
    sensorid: int,
    times: ek.array[ek.float32],
    values: ek.array2d[ek.float32],
    phase: ek.array[ek.float32],
) -> None:
    """Initialize a sensor history segment using only Ektro arrays."""
    device = _history_device(d)
    values_array = _history_array(values, "values", device, 2)
    phase_array = _history_array(phase, "phase", device, 1)
    if phase_array.shape != (int(d.nworld),):
        raise ValueError(f"phase must have shape ({d.nworld},), got {phase_array.shape}")
    if times is None:
        times_array = ek.empty((0,), dtype=ek.float32, device=device)
        has_times = 0
    else:
        times_array = _history_array(times, "times", device, 1)
        _validate_history_times(times_array)
        has_times = 1
    ek.launch(
        _init_sensor_history_kernel,
        args=[
            m.sensor_history,
            m.sensor_historyadr,
            m.sensor_dim,
            int(sensorid),
            times_array,
            values_array,
            phase_array,
            has_times,
            d.history,
        ],
        device=device,
        dim=int(d.nworld),
    )


def read_ctrl(
    m: Model,
    d: Data,
    ctrlid: int,
    time: ek.array[ek.float32],
    interp: int,
    result: ek.array2d[ek.float32],
) -> None:
    """Read delayed actuator history into a one-dimensional Ektro result."""
    device = _history_device(d)
    time_array = _history_array(time, "time", device, 1)
    result_array = _history_array(result, "result", device, 1)
    if time_array.shape != (int(d.nworld),) or result_array.shape != (int(d.nworld),):
        raise ValueError("time and result must both have shape (nworld,)")
    ek.launch(
        _read_ctrl_kernel,
        args=[
            m.actuator_history,
            m.actuator_historyadr,
            m.actuator_delay,
            time_array,
            d.history,
            d.ctrl,
            int(ctrlid),
            int(interp),
            result_array,
        ],
        device=device,
        dim=int(d.nworld),
    )


def read_sensor(
    m: Model,
    d: Data,
    sensorid: int,
    time: ek.array[ek.float32],
    interp: int,
    result: ek.array2d[ek.float32],
) -> None:
    """Read delayed sensor history into a two-dimensional Ektro result."""
    device = _history_device(d)
    time_array = _history_array(time, "time", device, 1)
    result_array = _history_array(result, "result", device, 2)
    if time_array.shape != (int(d.nworld),) or result_array.shape[0] != int(d.nworld):
        raise ValueError("time and result must have nworld as their first dimension")
    ek.launch(
        _read_sensor_kernel,
        args=[
            m.sensor_dim,
            m.sensor_adr,
            m.sensor_history,
            m.sensor_historyadr,
            m.sensor_delay,
            time_array,
            d.history,
            d.sensordata,
            int(sensorid),
            int(interp),
            result_array,
        ],
        device=device,
        dim=int(d.nworld),
    )


def read_ctrl_delayed(m: object, d: object, ctrl: ek.EkArray) -> None:
    """Read delayed actuator controls into ``ctrl`` for every world."""

    device = _history_device(d)
    if int(m.nhistory) == 0:
        ek.copy(ctrl, d.ctrl)
        return
    ek.launch(
        _read_ctrl_delayed_kernel,
        args=[
            m.actuator_history,
            m.actuator_historyadr,
            m.actuator_delay,
            d.time,
            d.history,
            d.ctrl,
            ctrl,
        ],
        device=device,
        dim=(int(d.nworld), int(m.nu)),
    )


def insert_ctrl_history(m: object, d: object) -> None:
    """Insert current actuator controls into the history buffer."""

    if int(m.nhistory) == 0 or int(m.nu) == 0:
        return
    device = _history_device(d)
    ek.launch(
        _insert_ctrl_history_kernel,
        args=[m.actuator_history, m.actuator_historyadr, d.time, d.ctrl, d.history],
        device=device,
        dim=(int(d.nworld), int(m.nu)),
    )


def apply_sensor_delay(m: object, d: object, sensorid: ek.EkArray) -> None:
    """Apply delayed or interval sampled sensor history values."""

    if int(m.nhistory) == 0 or int(sensorid.size) == 0:
        return
    device = _history_device(d)
    ek.launch(
        _apply_sensor_delay_kernel,
        args=[
            m.sensor_dim,
            m.sensor_adr,
            m.sensor_history,
            m.sensor_historyadr,
            m.sensor_delay,
            m.sensor_interval,
            d.time,
            d.history,
            sensorid,
            d.sensordata,
        ],
        device=device,
        dim=(int(d.nworld), int(sensorid.size)),
    )
