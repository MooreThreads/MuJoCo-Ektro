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
"""Tests for miscellaneous utilities."""
from mujoco_ektro.conftest import (
    array_assign,
    array_fill,
    graph_capture_supported,
    device,
    device_is_gpu,
    type_is_composite,
    array_from_data,
)
from typing import Tuple
import numpy as np
import ektro as ek
from absl.testing import absltest
from absl.testing import parameterized
from mujoco_ektro._src import util_misc
from mujoco_ektro._src.util_misc import is_intersect as util_misc_is_intersect
from mujoco_ektro._src.util_misc import length_circle as util_misc_length_circle
from mujoco_ektro._src.util_misc import wrap_circle as util_misc_wrap_circle
from mujoco_ektro._src.util_misc import wrap_inside as util_misc_wrap_inside
from mujoco_ektro._src.util_misc import wrap as util_misc_wrap
from mujoco_ektro._src.util_misc import muscle_dynamics as util_misc_muscle_dynamics
from mujoco_ektro._src.util_misc import muscle_gain_length as util_misc_muscle_gain_length
from mujoco_ektro._src.util_misc import muscle_dynamics_timescale as util_misc_muscle_dynamics_timescale
from mujoco_ektro._src.types import MJ_MAXVAL
from mujoco_ektro._src.types import MJ_MINVAL
from mujoco_ektro._src.types import WrapType
from mujoco_ektro._src.types import vec10

def _assert_eq(a, b, name):
    tol = 0.001
    err_msg = f'mismatch: {name}'
    np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)

def _is_intersect(p1: np.array, p2: np.array, p3: np.array, p4: np.array) -> bool:
    intersect = ek.empty(1, dtype=bool, device=device())

    @ek.kernel
    def is_intersect(p1: ek.vec2, p2: ek.vec2, p3: ek.vec2, p4: ek.vec2, intersect_out: ek.array[bool]):
        intersect_out[0] = util_misc_is_intersect(p1, p2, p3, p4)
    ek.launch(is_intersect, dim=(1,), device=device(), args=[ek.vec2(p1[0], p1[1]), ek.vec2(p2[0], p2[1]), ek.vec2(p3[0], p3[1]), ek.vec2(p4[0], p4[1]), intersect])
    return intersect.numpy()[0]

def _length_circle(p0: np.array, p1: np.array, ind: int, radius: float) -> float:
    length = ek.empty(1, dtype=float, device=device())

    @ek.kernel
    def length_circle(p0: ek.vec2, p1: ek.vec2, ind: int, radius: float, length_out: ek.array[float]):
        length_out[0] = util_misc_length_circle(p0, p1, ind, radius)
    ek.launch(length_circle, dim=(1,), device=device(), args=[ek.vec2(p0[0], p0[1]), ek.vec2(p1[0], p1[1]), ind, radius, length])
    return length.numpy()[0]

def _wrap_circle(end: np.array, side: np.array, radius: float) -> Tuple[float, np.array, np.array]:
    length = ek.empty(1, dtype=float, device=device())
    wpnt0 = ek.empty(1, dtype=ek.vec2, device=device())
    wpnt1 = ek.empty(1, dtype=ek.vec2, device=device())

    @ek.kernel
    def wrap_circle(end: ek.vec4, side: ek.vec2, radius: float, length_out: ek.array[float], wpnt0_out: ek.array[ek.vec2], wpnt1_out: ek.array[ek.vec2]):
        (length_, wpnt0_, wpnt1_) = util_misc_wrap_circle(end, side, radius)
        length_out[0] = length_
        wpnt0_out[0] = wpnt0_
        wpnt1_out[0] = wpnt1_
    ek.launch(wrap_circle, dim=(1,), device=device(), args=[ek.vec4(end[0], end[1], end[2], end[3]), ek.vec2(side[0], side[1]), radius, length, wpnt0, wpnt1])
    return (length.numpy()[0], wpnt0.numpy()[0], wpnt1.numpy()[0])

def _wrap_inside(end: np.array, radius: float) -> Tuple[float, np.array, np.array]:
    length = ek.empty(1, dtype=float, device=device())
    wpnt0 = ek.empty(1, dtype=ek.vec2, device=device())
    wpnt1 = ek.empty(1, dtype=ek.vec2, device=device())

    @ek.kernel
    def wrap_inside(end: ek.vec4, radius: float, length_out: ek.array[float], wpnt0_out: ek.array[ek.vec2], wpnt1_out: ek.array[ek.vec2]):
        (length_, wpnt0_, wpnt1_) = util_misc_wrap_inside(end, radius)
        length_out[0] = length_
        wpnt0_out[0] = wpnt0_
        wpnt1_out[0] = wpnt1_
    ek.launch(wrap_inside, dim=(1,), device=device(), args=[ek.vec4(end[0], end[1], end[2], end[3]), radius, length, wpnt0, wpnt1])
    return (length.numpy()[0], wpnt0.numpy()[0], wpnt1.numpy()[0])

def _wrap(x0: np.array, x1: np.array, xpos: np.array, xmat: np.array, radius: float, geomtype: int, side: np.array) -> Tuple[float, np.array, np.array]:
    length = ek.empty(1, dtype=float, device=device())
    wpnt0 = ek.empty(1, dtype=ek.vec3, device=device())
    wpnt1 = ek.empty(1, dtype=ek.vec3, device=device())

    @ek.kernel
    def wrap(x0: ek.vec3, x1: ek.vec3, pos: ek.vec3, mat: ek.mat33, radius: float, geomtype: int, side: ek.vec3, length_out: ek.array[float], wpnt0_out: ek.array[ek.vec3], wpnt1_out: ek.array[ek.vec3]):
        (length_, wpnt0_, wpnt1_) = util_misc_wrap(x0, x1, pos, mat, radius, geomtype, side)
        length_out[0] = length_
        wpnt0_out[0] = wpnt0_
        wpnt1_out[0] = wpnt1_
    ek.launch(wrap, dim=(1,), device=device(), args=[ek.vec3(x0[0], x0[1], x0[2]), ek.vec3(x1[0], x1[1], x1[2]), ek.vec3(xpos[0], xpos[1], xpos[2]), ek.mat33(xmat[0, 0], xmat[0, 1], xmat[0, 2], xmat[1, 0], xmat[1, 1], xmat[1, 2], xmat[2, 0], xmat[2, 1], xmat[2, 2]), radius, geomtype, ek.vec3(side[0], side[1], side[2]), length, wpnt0, wpnt1])
    return (length.numpy()[0], wpnt0.numpy()[0], wpnt1.numpy()[0])

def _muscle_dynamics_millard(ctrl, act, prm):
    """Compute time constant as in Millard et al. (2013) https://doi.org/10.1115/1.4023390."""
    ctrlclamp = np.clip(ctrl, 0.0, 1.0)
    actclamp = np.clip(act, 0.0, 1.0)
    if ctrlclamp > act:
        tau = prm[0] * (0.5 + 1.5 * actclamp)
    else:
        tau = prm[1] / (0.5 + 1.5 * actclamp)
    return (ctrlclamp - act) / np.maximum(MJ_MINVAL, tau)

def _muscle_dynamics(ctrl, act, prm):

    @ek.kernel
    def muscle_dynamics(control: float, activation: float, prm: vec10, dynamics_out: ek.array[float]):
        dynamics_out[0] = util_misc_muscle_dynamics(control, activation, prm)
    output = ek.empty(1, dtype=float, device=device())
    ek.launch(muscle_dynamics, dim=(1,), device=device(), args=[ctrl, act, vec10(prm[0], prm[1], prm[2], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), output])
    return output.numpy()[0]

def _muscle_gain_length(length, lmin, lmax):

    @ek.kernel
    def muscle_gain_length(length: float, lmin: float, lmax: float, gain_length_out: ek.array[float]):
        gain_length_out[0] = util_misc_muscle_gain_length(length, lmin, lmax)
    output = ek.empty(1, dtype=float, device=device())
    ek.launch(muscle_gain_length, dim=(1,), device=device(), args=[length, lmin, lmax, output])
    return output.numpy()[0]

def _muscle_dynamics_timescale(dctrl, tau_act, tau_deact, smooth_width):

    @ek.kernel
    def muscle_gain_length(dctrl: float, tau_act: float, tau_deact: float, smooth_width: float, dynamics_timescale_out: ek.array[float]):
        dynamics_timescale_out[0] = util_misc_muscle_dynamics_timescale(dctrl, tau_act, tau_deact, smooth_width)
    output = ek.empty(1, dtype=float, device=device())
    ek.launch(muscle_gain_length, dim=(1,), device=device(), args=[dctrl, tau_act, tau_deact, smooth_width, output])
    return output.numpy()[0]

class UtilMiscTest(parameterized.TestCase):

    def test_is_intersect(self):
        self.assertFalse(_is_intersect(np.array([0, 0]), np.array([1, 0]), np.array([0, 1]), np.array([1, 1])))
        self.assertTrue(_is_intersect(np.array([0, 0]), np.array([1, 0]), np.array([0.5, -1]), np.array([0.5, 1])))
        self.assertFalse(_is_intersect(np.array([0, 0]), np.array([0, 0]), np.array([0, 0]), np.array([0, 0])))

    def test_length_circle(self):
        _assert_eq(_length_circle(np.array([0, 1]), np.array([1, 0]), 0, 1.0), 0.5 * np.pi, 'length_circle')
        _assert_eq(_length_circle(np.array([0, 1]), np.array([1, 0]), 1, 1.0), 1.5 * np.pi, 'length_circle')
        _assert_eq(_length_circle(np.array([1, 0]), np.array([0, 1]), 0, 1.0), 1.5 * np.pi, 'length_circle')
        _assert_eq(_length_circle(np.array([1, 0]), np.array([0, 1]), 1, 1.0), 0.5 * np.pi, 'length_circle')

    def test_wrap_circle(self):
        (wlen, wpnt0, wpnt1) = _wrap_circle(np.array([1, 0, 0, 1]), np.array([MJ_MAXVAL, MJ_MAXVAL]), 0.1)
        _assert_eq(wlen, -1.0, 'wlen')
        _assert_eq(wpnt0, np.array([MJ_MAXVAL, MJ_MAXVAL]), 'wpnt0')
        _assert_eq(wpnt1, np.array([MJ_MAXVAL, MJ_MAXVAL]), 'wpnt1')
        (wlen, wpnt0, wpnt1) = _wrap_circle(np.array([1, 0, 0, 1]), np.array([0.0, 0.0]), 0.1)
        _assert_eq(wlen, -1.0, 'wlen')
        _assert_eq(wpnt0, np.array([MJ_MAXVAL, MJ_MAXVAL]), 'wpnt0')
        _assert_eq(wpnt1, np.array([MJ_MAXVAL, MJ_MAXVAL]), 'wpnt1')
        (wlen, wpnt0, wpnt1) = _wrap_circle(np.array([np.sqrt(2.0), 0, 0, np.sqrt(2.0)]), np.array([MJ_MAXVAL, MJ_MAXVAL]), 1.0 + 0.0005)
        _assert_eq(wlen, 0.0, 'wlen')
        _assert_eq(wpnt0, np.array([np.sqrt(2.0) / 2.0, np.sqrt(2.0) / 2.0]), 'wpnt0')
        _assert_eq(wpnt1, np.array([np.sqrt(2.0) / 2.0, np.sqrt(2.0) / 2.0]), 'wpnt1')
        (wlen, wpnt0, wpnt1) = _wrap_circle(np.array([np.sqrt(2.0), 0, 0, np.sqrt(2.0)]), np.array([0.0, 0.0]), 1.0 + 0.0005)
        _assert_eq(wlen, 0.0, 'wlen')
        _assert_eq(wpnt0, np.array([np.sqrt(2.0) / 2.0, np.sqrt(2.0) / 2.0]), 'wpnt0')
        _assert_eq(wpnt1, np.array([np.sqrt(2.0) / 2.0, np.sqrt(2.0) / 2.0]), 'wpnt1')
        (wlen, wpnt0, wpnt1) = _wrap_circle(np.array([1.0, 0, 0, 1.0]), np.array([0.0, 0.0]), 1.0)
        _assert_eq(wlen, 0.5 * np.pi, 'wlen')
        _assert_eq(wpnt0, np.array([1.0, 0.0]), 'wpnt0')
        _assert_eq(wpnt1, np.array([0.0, 1.0]), 'wpnt1')
        (wlen, wpnt0, wpnt1) = _wrap_circle(np.array([0, -100, 0, 100]), np.array([0.2, 0.0]), 0.1)
        _assert_eq(wlen, 0.0, 'wlen')
        _assert_eq(wpnt0, np.array([0.1, 0]), 'wpnt0')
        _assert_eq(wpnt1, np.array([0.1, 0]), 'wpnt1')
        (wlen, wpnt0, wpnt1) = _wrap_circle(np.array([0, -100, 0, 100]), np.array([-0.2, 0.0]), 0.1)
        _assert_eq(wlen, 0.0, 'wlen')
        _assert_eq(wpnt0, np.array([-0.1, 0]), 'wpnt0')
        _assert_eq(wpnt1, np.array([-0.1, 0]), 'wpnt1')

    def test_wrap_inside(self):
        (wlen, wpnt0, wpnt1) = _wrap_inside(np.array([1, 0, 0, 1]), 0.7071)
        _assert_eq(wlen, 0.0, 'wlen')
        _assert_eq(wpnt0, np.array([0.5, 0.5]), 'wpnt0')
        _assert_eq(wpnt1, np.array([0.5, 0.5]), 'wpnt1')
        (wlen, wpnt0, wpnt1) = _wrap_inside(np.array([0, 0, 1, 0]), 1.0)
        _assert_eq(wlen, -1.0, 'wlen')
        _assert_eq(wpnt0, np.array([MJ_MAXVAL, MJ_MAXVAL]), 'wpnt0')
        _assert_eq(wpnt1, np.array([MJ_MAXVAL, MJ_MAXVAL]), 'wpnt1')
        (wlen, wpnt0, wpnt1) = _wrap_inside(np.array([1, 0, 0, 0]), 1.0)
        _assert_eq(wlen, -1.0, 'wlen')
        _assert_eq(wpnt0, np.array([MJ_MAXVAL, MJ_MAXVAL]), 'wpnt0')
        _assert_eq(wpnt1, np.array([MJ_MAXVAL, MJ_MAXVAL]), 'wpnt1')
        (wlen, wpnt0, wpnt1) = _wrap_inside(np.array([0, 0, 0, 0]), 1.0)
        _assert_eq(wlen, -1.0, 'wlen')
        _assert_eq(wpnt0, np.array([MJ_MAXVAL, MJ_MAXVAL]), 'wpnt0')
        _assert_eq(wpnt1, np.array([MJ_MAXVAL, MJ_MAXVAL]), 'wpnt1')
        (wlen, wpnt0, wpnt1) = _wrap_inside(np.array([1, 0, 0, 0]), 2.0)
        _assert_eq(wlen, -1.0, 'wlen')
        _assert_eq(wpnt0, np.array([MJ_MAXVAL, MJ_MAXVAL]), 'wpnt0')
        _assert_eq(wpnt1, np.array([MJ_MAXVAL, MJ_MAXVAL]), 'wpnt1')
        (wlen, wpnt0, wpnt1) = _wrap_inside(np.array([0, 0, 1, 0]), 2.0)
        _assert_eq(wlen, -1.0, 'wlen')
        _assert_eq(wpnt0, np.array([MJ_MAXVAL, MJ_MAXVAL]), 'wpnt0')
        _assert_eq(wpnt1, np.array([MJ_MAXVAL, MJ_MAXVAL]), 'wpnt1')
        (wlen, wpnt0, wpnt1) = _wrap_inside(np.array([1, 1, 1, 1]), 0.1 * MJ_MINVAL)
        _assert_eq(wlen, -1.0, 'wlen')
        _assert_eq(wpnt0, np.array([MJ_MAXVAL, MJ_MAXVAL]), 'wpnt0')
        _assert_eq(wpnt1, np.array([MJ_MAXVAL, MJ_MAXVAL]), 'wpnt1')
        (wlen, wpnt0, wpnt1) = _wrap_inside(np.array([-1, 0, 1, 0]), 0.1)
        _assert_eq(wlen, -1.0, 'wlen')
        _assert_eq(wpnt0, np.array([MJ_MAXVAL, MJ_MAXVAL]), 'wpnt0')
        _assert_eq(wpnt1, np.array([MJ_MAXVAL, MJ_MAXVAL]), 'wpnt1')
        (wlen, wpnt0, wpnt1) = _wrap_inside(np.array([-1, 0.2, 1, 0.2]), 0.1)
        _assert_eq(wlen, 0.0, 'wlen')
        _assert_eq(wpnt0, np.array([0, 0.1]), 'wpnt0')
        _assert_eq(wpnt1, np.array([0, 0.1]), 'wpnt1')

    @parameterized.parameters(WrapType.SPHERE, WrapType.CYLINDER)
    def test_wrap(self, wraptype):
        x0 = np.array([1, 1, 1])
        x1 = np.array([2, 2, 2])
        xpos = np.array([0, 0, 0])
        xmat = np.eye(3)
        radius = 0.1
        side = np.array([MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL])
        (wlen, wpnt0, wpnt1) = _wrap(x0, x1, xpos, xmat, radius, wraptype, side)
        _assert_eq(wlen, -1.0, 'wlen')
        _assert_eq(wpnt0, np.array([MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL]), 'wpnt0')
        _assert_eq(wpnt1, np.array([MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL]), 'wpnt1')
        x0 = np.array([0.1, -1.0, 0.0])
        x1 = np.array([0.1, 1.0, 0.0])
        xpos = np.array([0, 0, 0])
        xmat = np.eye(3)
        radius = 0.1
        side = np.array([MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL])
        (wlen, wpnt0, wpnt1) = _wrap(x0, x1, xpos, xmat, radius, wraptype, side)
        _assert_eq(wlen, 0.0, 'wlen')
        _assert_eq(wpnt0, np.array([0.1, 0.0, 0.0]), 'wpnt0')
        _assert_eq(wpnt1, np.array([0.1, 0.0, 0.0]), 'wpnt1')
        x0 = np.array([MJ_MINVAL, -100.0, 0.0])
        x1 = np.array([MJ_MINVAL, 100.0, 0.0])
        xpos = np.array([0, 0, 0])
        xmat = np.eye(3)
        radius = 0.1
        side = np.array([radius + 10 * MJ_MINVAL, 0, 0])
        (wlen, wpnt0, wpnt1) = _wrap(x0, x1, xpos, xmat, radius, wraptype, side)
        _assert_eq(wlen, 0, 'wlen')
        _assert_eq(wpnt0, np.array([0.1, 0, 0]), 'wpnt0')
        _assert_eq(wpnt1, np.array([0.1, 0, 0]), 'wpnt1')
        x0 = np.array([0.0, -1.0, 0.0])
        x1 = np.array([0.0, 1.0, 0.0])
        xpos = np.array([0, 0, 0])
        xmat = np.eye(3)
        radius = 0.1
        wraptype = WrapType.CYLINDER
        side = np.array([0, 0, 0])
        (wlen, wpnt0, wpnt1) = _wrap(x0, x1, xpos, xmat, radius, wraptype, side)
        _assert_eq(wlen, -1.0, 'wlen')
        _assert_eq(wpnt0, np.array([MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL]), 'wpnt0')
        _assert_eq(wpnt1, np.array([MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL]), 'wpnt1')
        x0 = np.array([1.0, -1.0, 0.0])
        x1 = np.array([1.0, 1.0, 0.0])
        xpos = np.array([0, 0, 0])
        xmat = np.eye(3)
        radius = 0.1
        side = np.array([0.0, 0.0, 0.0])
        (wlen, wpnt0, wpnt1) = _wrap(x0, x1, xpos, xmat, radius, wraptype, side)
        _assert_eq(wlen, 0.0, 'wlen')
        _assert_eq(wpnt0, np.array([0.1, 0.0, 0.0]), 'wpnt0')
        _assert_eq(wpnt1, np.array([0.1, 0.0, 0.0]), 'wpnt1')

    @parameterized.product(ctrl=[-0.1, 0.0, 0.4, 0.5, 1.0, 1.1], act=[-0.1, 0.0, 0.4, 0.5, 1.0, 1.1])
    def test_muscle_dynamics_tausmooth0(self, ctrl, act):
        prm = np.array([0.01, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        actdot_old = _muscle_dynamics_millard(ctrl, act, prm)
        actdot_new = _muscle_dynamics(ctrl, act, prm)
        _assert_eq(actdot_new, actdot_old, 'actdot')

    def test_muscle_dynamics_tausmooth_positive(self):
        prm = np.array([0.01, 0.04, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        act = 0.5
        eps = 1e-06
        ctrl = 0.4 - eps
        _assert_eq(_muscle_dynamics(ctrl, act, prm), _muscle_dynamics_millard(ctrl, act, prm), 'actdot')
        ctrl = 0.6 + eps
        _assert_eq(_muscle_dynamics(ctrl, act, prm), _muscle_dynamics_millard(ctrl, act, prm), 'actdot')

    @parameterized.parameters(0.0, 0.1, 0.2, 1.0, 1.1)
    def test_muscle_dynamics_timescale(self, dctrl):
        tau_smooth = 0.2
        tau_act = 0.2
        tau_deact = 0.3
        lower = _muscle_dynamics_timescale(-dctrl, tau_act, tau_deact, tau_smooth)
        upper = _muscle_dynamics_timescale(dctrl, tau_act, tau_deact, tau_smooth)
        _assert_eq(0.5 * (lower + upper), 0.5 * (tau_act + tau_deact), 'muscle_dynamics_timescale')

    @parameterized.parameters((0.0, 0.0), (0.5, 0.0), (0.75, 0.5), (1.0, 1.0), (1.25, 0.5), (1.5, 0.0), (2.0, 0.0))
    def test_muscle_gain_length(self, input, output):
        _assert_eq(_muscle_gain_length(input, 0.5, 1.5), output, 'length-gain')
if __name__ == '__main__':
    absltest.main()
