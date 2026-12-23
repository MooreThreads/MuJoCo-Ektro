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

import os
from collections.abc import Sequence
from enum import IntEnum
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import ektro as ek
from mujoco_ektro._src.io import put_data
from mujoco_ektro._src.io import put_model
from mujoco_ektro._src.sensor import energy_pos
from mujoco_ektro._src.sensor import energy_vel
from mujoco_ektro._src.types import Data
from mujoco_ektro._src.types import EnableBit
from mujoco_ektro._src.types import Model


def _test_data_root() -> Path:
    value = os.environ.get("MUJOCO_EKTRO_TEST_DATA")
    if value:
        return Path(value).resolve()
    return Path(__file__).resolve().parent


def _normalized_overrides(overrides: dict[str, Any] | Sequence[str]) -> dict[str, Any]:
    if isinstance(overrides, dict):
        return dict(overrides)
    result: dict[str, Any] = {}
    for item in overrides:
        key, separator, value = item.partition("=")
        if not separator:
            raise ValueError(f"invalid override: {item}")
        result[key.strip()] = value.strip()
    return result


def _coerce_override(value: Any, current: Any) -> Any:
    if isinstance(current, IntEnum):
        return type(current)(int(value))
    if isinstance(current, (int, np.integer)):
        return int(value)
    if isinstance(current, (float, np.floating)):
        return float(value)
    return value


_FORMAL_MJ_ONLY_FIELDS = frozenset({"vis.quality.offsamples"})
_FORMAL_ONLY_FIELDS = frozenset({"opt.broadphase", "opt.graph_conditional"})


def _apply_overrides(
    model: Any,
    overrides: dict[str, Any] | Sequence[str],
    *,
    skip_fields: frozenset[str] = frozenset(),
) -> None:
    for key, value in _normalized_overrides(overrides).items():
        if key in skip_fields:
            continue
        target = model
        parts = key.split(".")
        for part in parts[:-1]:
            target = getattr(target, part)
        attr = parts[-1]
        current = getattr(target, attr)
        if isinstance(current, ek.EkArray):
            scalar = float(value) if isinstance(value, str) else value
            setattr(target, attr, ek.full(current.shape, scalar, dtype=current.dtype, device=current.device))
            continue
        setattr(target, attr, _coerce_override(value, current))


def fixture(
    path: str | None = None,
    xml: str | None = None,
    keyframe: int | str | None = None,
    qpos_noise: float | None = None,
    qvel_noise: float | None = None,
    ctrl_noise: float | None = None,
    qfrc_noise: float | None = None,
    xfrc_noise: float | None = None,
    mocap_noise: float | None = None,
    overrides: dict[str, Any] | Sequence[str] = (),
    nworld: int = 1,
) -> tuple[mujoco.MjModel, mujoco.MjData, Model, Data]:
    np.random.seed(42)
    device = os.environ.get("MUJOCO_EKTRO_TEST_DEVICE", "cpu")

    if path is not None:
        source = _test_data_root() / path
        mjm = mujoco.MjModel.from_xml_path(source.as_posix())
    elif xml is not None:
        mjm = mujoco.MjModel.from_xml_string(xml)
    else:
        raise ValueError("either path or xml must be provided")

    _apply_overrides(mjm, overrides, skip_fields=_FORMAL_ONLY_FIELDS)
    mjd = mujoco.MjData(mjm)
    if keyframe is not None:
        if isinstance(keyframe, str):
            keyframe = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_KEY, keyframe)
        mujoco.mj_resetDataKeyframe(mjm, mjd, keyframe)
    else:
        mujoco.mj_resetData(mjm, mjd)

    if qpos_noise:
        mjd.qpos[:] = np.random.uniform(-qpos_noise, qpos_noise, mjm.nq)
    if qvel_noise:
        mjd.qvel[:] = np.random.uniform(-qvel_noise, qvel_noise, mjm.nv)
    if ctrl_noise:
        mjd.ctrl[:] = np.random.uniform(-ctrl_noise, ctrl_noise, size=mjm.nu)
    if qfrc_noise:
        mjd.qfrc_applied[:] = np.random.uniform(-qfrc_noise, qfrc_noise, size=mjm.nv)
    if xfrc_noise:
        mjd.xfrc_applied[:] = np.random.uniform(-xfrc_noise, xfrc_noise, size=(mjm.nbody, 6))
    if mocap_noise:
        mjd.mocap_pos[:] = np.random.uniform(-mocap_noise, mocap_noise, size=(mjm.nmocap, 3))
        mjd.mocap_quat[:] = np.random.uniform(-mocap_noise, mocap_noise, size=(mjm.nmocap, 4))

    if qpos_noise or qvel_noise or ctrl_noise or qfrc_noise or xfrc_noise:
        mujoco.mj_step(mjm, mjd, 10)

    mujoco.mj_forward(mjm, mjd)
    mjd.qacc_warmstart = mjd.qacc
    model = put_model(mjm, device=device)
    _apply_overrides(model, overrides, skip_fields=_FORMAL_MJ_ONLY_FIELDS)
    data = put_data(mjm, mjd, nworld=nworld, device=device)
    if int(model.opt.enableflags) & int(EnableBit.ENERGY):
        energy_pos(model, data)
        energy_vel(model, data)
    return mjm, mjd, model, data
