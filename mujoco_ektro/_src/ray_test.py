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
"""Tests for ray functions."""
from mujoco_ektro.conftest import (
    array_assign,
    array_fill,
    graph_capture_supported,
    device,
    device_is_gpu,
    type_is_composite,
    array_from_data,
)
import mujoco
import numpy as np
import ektro as ek
from absl.testing import absltest
import mujoco_ektro as mjw
from mujoco_ektro import test_data
from mujoco_ektro._src.types import vec6
_TOLERANCE = 5e-05

def _assert_eq(a, b, name):
    tol = _TOLERANCE * 10
    err_msg = f'mismatch: {name}'
    np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)

class RayTest(absltest.TestCase):

    def test_ray_nothing(self):
        """Tests that ray returns -1 when nothing is hit."""
        (mjm, mjd, m, d) = test_data.fixture('ray.xml')
        pnt = array_from_data([ek.vec3(12.146, 1.865, 3.895)], dtype=ek.vec3, device=device(), shape=(1, 1))
        vec = array_from_data([ek.vec3(0.0, 0.0, -1.0)], dtype=ek.vec3, device=device(), shape=(1, 1))
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec)
        ek.synchronize(device())
        geomid_np = geomid.numpy()[0, 0]
        dist_np = dist.numpy()[0, 0]
        normal_np = normal.numpy()[0, 0]
        _assert_eq(geomid_np, -1, 'geom_id')
        _assert_eq(dist_np, -1, 'dist')
        _assert_eq(normal_np, 0, 'normal')
        rc = mjw.create_render_context(mjm, device=device())
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, rc=rc)
        ek.synchronize(device())
        bvh_geomid_np = geomid.numpy()[0, 0]
        bvh_dist_np = dist.numpy()[0, 0]
        bvh_normal_np = normal.numpy()[0, 0]
        _assert_eq(bvh_geomid_np, geomid_np, 'geom_id')
        _assert_eq(bvh_dist_np, dist_np, 'dist')
        _assert_eq(bvh_normal_np, normal_np, 'normal')

    def test_ray_plane(self):
        """Tests ray<>plane matches MuJoCo."""
        (mjm, mjd, m, d) = test_data.fixture('ray.xml')
        pnt = array_from_data([ek.vec3(2.0, 1.0, 3.0)], dtype=ek.vec3, device=device(), shape=(1, 1))
        vec = array_from_data([ek.math.normalize(ek.vec3(0.1, 0.2, -1.0))], dtype=ek.vec3, device=device(), shape=(1, 1))
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec)
        ek.synchronize(device())
        geomid_np = geomid.numpy()[0, 0]
        dist_np = dist.numpy()[0, 0]
        _assert_eq(geomid_np, 0, 'geom_id')
        (pnt_np, vec_np) = (pnt.numpy()[0, 0], vec.numpy()[0, 0])
        unused = np.zeros(1, dtype=np.int32)
        mj_dist = mujoco.mj_ray(mjm, mjd, pnt_np, vec_np, None, 1, -1, unused)
        _assert_eq(dist_np, mj_dist, 'dist')
        rc = mjw.create_render_context(mjm, device=device())
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, rc=rc)
        ek.synchronize(device())
        bvh_geomid_np = geomid.numpy()[0, 0]
        bvh_dist_np = dist.numpy()[0, 0]
        _assert_eq(bvh_geomid_np, geomid_np, 'geom_id')
        _assert_eq(bvh_dist_np, dist_np, 'dist')
        pnt = array_from_data([ek.vec3(0.0, 0.0, -0.5)], dtype=ek.vec3, device=device(), shape=(1, 1))
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec)
        ek.synchronize(device())
        geomid_np = geomid.numpy()[0, 0]
        dist_np = dist.numpy()[0, 0]
        _assert_eq(geomid_np, -1, 'geom_id')
        _assert_eq(dist_np, -1, 'dist')
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, rc=rc)
        ek.synchronize(device())
        bvh_geomid_np = geomid.numpy()[0, 0]
        bvh_dist_np = dist.numpy()[0, 0]
        _assert_eq(bvh_geomid_np, geomid_np, 'geom_id')
        _assert_eq(bvh_dist_np, dist_np, 'dist')

    def test_ray_sphere(self):
        """Tests ray<>sphere matches MuJoCo."""
        (mjm, mjd, m, d) = test_data.fixture('ray.xml')
        pnt = array_from_data([ek.vec3(0.0, 0.0, 1.6)], dtype=ek.vec3, device=device(), shape=(1, 1))
        vec = array_from_data([ek.math.normalize(ek.vec3(0.1, 0.2, -1.0))], dtype=ek.vec3, device=device(), shape=(1, 1))
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec)
        ek.synchronize(device())
        geomid_np = geomid.numpy()[0, 0]
        dist_np = dist.numpy()[0, 0]
        _assert_eq(geomid_np, 1, 'geom_id')
        (pnt_np, vec_np) = (pnt.numpy()[0, 0], vec.numpy()[0, 0])
        unused = np.zeros(1, dtype=np.int32)
        mj_dist = mujoco.mj_ray(mjm, mjd, pnt_np, vec_np, None, 1, -1, unused)
        _assert_eq(dist_np, mj_dist, 'dist')
        rc = mjw.create_render_context(mjm, device=device())
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, rc=rc)
        ek.synchronize(device())
        bvh_geomid_np = geomid.numpy()[0, 0]
        bvh_dist_np = dist.numpy()[0, 0]
        _assert_eq(bvh_geomid_np, geomid_np, 'geom_id')
        _assert_eq(bvh_dist_np, dist_np, 'dist')

    def test_ray_capsule(self):
        """Tests ray<>capsule matches MuJoCo."""
        (mjm, mjd, m, d) = test_data.fixture('ray.xml')
        pnt = array_from_data([ek.vec3(0.5, 1.0, 1.6)], dtype=ek.vec3, device=device(), shape=(1, 1))
        vec = array_from_data([ek.math.normalize(ek.vec3(0.0, 0.05, -1.0))], dtype=ek.vec3, device=device(), shape=(1, 1))
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec)
        ek.synchronize(device())
        geomid_np = geomid.numpy()[0, 0]
        dist_np = dist.numpy()[0, 0]
        _assert_eq(geomid_np, 2, 'geom_id')
        (pnt_np, vec_np) = (pnt.numpy()[0, 0], vec.numpy()[0, 0])
        unused = np.zeros(1, dtype=np.int32)
        mj_dist = mujoco.mj_ray(mjm, mjd, pnt_np, vec_np, None, 1, -1, unused)
        _assert_eq(dist_np, mj_dist, 'dist')
        rc = mjw.create_render_context(mjm, device=device())
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, rc=rc)
        ek.synchronize(device())
        bvh_geomid_np = geomid.numpy()[0, 0]
        bvh_dist_np = dist.numpy()[0, 0]
        _assert_eq(bvh_geomid_np, geomid_np, 'geom_id')
        _assert_eq(bvh_dist_np, dist_np, 'dist')
        pnt = array_from_data([ek.vec3(-0.5, 1.0, 0.05)], dtype=ek.vec3, device=device(), shape=(1, 1))
        vec = array_from_data([ek.math.normalize(ek.vec3(0.0, 0.05, 1.0))], dtype=ek.vec3, device=device(), shape=(1, 1))
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec)
        ek.synchronize(device())
        geomid_np = geomid.numpy()[0, 0]
        dist_np = dist.numpy()[0, 0]
        _assert_eq(geomid_np, 2, 'geom_id')
        (pnt_np, vec_np) = (pnt.numpy()[0, 0], vec.numpy()[0, 0])
        unused = np.zeros(1, dtype=np.int32)
        mj_dist = mujoco.mj_ray(mjm, mjd, pnt_np, vec_np, None, 1, -1, unused)
        _assert_eq(dist_np, mj_dist, 'dist')
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, rc=rc)
        ek.synchronize(device())
        bvh_geomid_np = geomid.numpy()[0, 0]
        bvh_dist_np = dist.numpy()[0, 0]
        _assert_eq(bvh_geomid_np, geomid_np, 'geom_id')
        _assert_eq(bvh_dist_np, dist_np, 'dist')
        pnt = array_from_data([ek.vec3(0.0, 1.0, 0.75)], dtype=ek.vec3, device=device(), shape=(1, 1))
        vec = array_from_data([ek.math.normalize(ek.vec3(1.0, 0.0, 0.0))], dtype=ek.vec3, device=device(), shape=(1, 1))
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec)
        ek.synchronize(device())
        geomid_np = geomid.numpy()[0, 0]
        dist_np = dist.numpy()[0, 0]
        _assert_eq(geomid_np, 2, 'geom_id')
        (pnt_np, vec_np) = (pnt.numpy()[0, 0], vec.numpy()[0, 0])
        unused = np.zeros(1, dtype=np.int32)
        mj_dist = mujoco.mj_ray(mjm, mjd, pnt_np, vec_np, None, 1, -1, unused)
        _assert_eq(dist_np, mj_dist, 'dist')
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, rc=rc)
        ek.synchronize(device())
        bvh_geomid_np = geomid.numpy()[0, 0]
        bvh_dist_np = dist.numpy()[0, 0]
        _assert_eq(bvh_geomid_np, geomid_np, 'geom_id')
        _assert_eq(bvh_dist_np, dist_np, 'dist')

    def test_ray_cylinder(self):
        """Tests ray<>cylinder matches MuJoCo."""
        (mjm, mjd, m, d) = test_data.fixture('ray.xml')
        pnt = array_from_data([ek.vec3(2.0, 0.0, 0.05)], dtype=ek.vec3, device=device(), shape=(1, 1))
        vec = array_from_data([ek.math.normalize(ek.vec3(0.0, 0.05, 1.0))], dtype=ek.vec3, device=device(), shape=(1, 1))
        mj_geomid = np.zeros(1, dtype=np.int32)
        mj_dist = mujoco.mj_ray(mjm, mjd, pnt.numpy()[0, 0], vec.numpy()[0, 0], None, 1, -1, mj_geomid)
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec)
        ek.synchronize(device())
        geomid_np = geomid.numpy()[0, 0]
        dist_np = dist.numpy()[0, 0]
        _assert_eq(geomid_np, mj_geomid[0], 'geomid')
        _assert_eq(dist_np, mj_dist, 'dist')
        rc = mjw.create_render_context(mjm, device=device())
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, rc=rc)
        ek.synchronize(device())
        bvh_geomid_np = geomid.numpy()[0, 0]
        bvh_dist_np = dist.numpy()[0, 0]
        _assert_eq(bvh_geomid_np, geomid_np, 'geom_id')
        _assert_eq(bvh_dist_np, dist_np, 'dist')

    def test_ray_box(self):
        """Tests ray<>box matches MuJoCo."""
        (mjm, mjd, m, d) = test_data.fixture('ray.xml')
        pnt = array_from_data([ek.vec3(1.0, 0.0, 1.6)], dtype=ek.vec3, device=device(), shape=(1, 1))
        vec = array_from_data([ek.math.normalize(ek.vec3(0.0, 0.05, -1.0))], dtype=ek.vec3, device=device(), shape=(1, 1))
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec)
        ek.synchronize(device())
        geomid_np = geomid.numpy()[0, 0]
        dist_np = dist.numpy()[0, 0]
        _assert_eq(geomid_np, 3, 'geom_id')
        (pnt_np, vec_np) = (pnt.numpy()[0, 0], vec.numpy()[0, 0])
        unused = np.zeros(1, dtype=np.int32)
        mj_dist = mujoco.mj_ray(mjm, mjd, pnt_np, vec_np, None, 1, -1, unused)
        _assert_eq(dist_np, mj_dist, 'dist')
        rc = mjw.create_render_context(mjm, device=device())
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, rc=rc)
        ek.synchronize(device())
        bvh_geomid_np = geomid.numpy()[0, 0]
        bvh_dist_np = dist.numpy()[0, 0]
        _assert_eq(bvh_geomid_np, geomid_np, 'geom_id')
        _assert_eq(bvh_dist_np, dist_np, 'dist')
        pnt = array_from_data([ek.vec3(1.0, 0.0, 0.05)], dtype=ek.vec3, device=device(), shape=(1, 1))
        vec = array_from_data([ek.math.normalize(ek.vec3(0.0, 0.05, 1.0))], dtype=ek.vec3, device=device(), shape=(1, 1))
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec)
        ek.synchronize(device())
        geomid_np = geomid.numpy()[0, 0]
        dist_np = dist.numpy()[0, 0]
        _assert_eq(geomid_np, 3, 'geom_id')
        (pnt_np, vec_np) = (pnt.numpy()[0, 0], vec.numpy()[0, 0])
        unused = np.zeros(1, dtype=np.int32)
        mj_dist = mujoco.mj_ray(mjm, mjd, pnt_np, vec_np, None, 1, -1, unused)
        _assert_eq(dist_np, mj_dist, 'dist')
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, rc=rc)
        ek.synchronize(device())
        bvh_geomid_np = geomid.numpy()[0, 0]
        bvh_dist_np = dist.numpy()[0, 0]
        _assert_eq(bvh_geomid_np, geomid_np, 'bvh geom_id')
        _assert_eq(bvh_dist_np, dist_np, 'bvh dist')

    def test_ray_mesh(self):
        """Tests ray<>mesh matches MuJoCo."""
        (mjm, mjd, m, d) = test_data.fixture('ray.xml')
        pnt = array_from_data([ek.vec3(2.0, 2.0, 2.0)], dtype=ek.vec3, device=device(), shape=(1, 1))
        vec = array_from_data([ek.math.normalize(ek.vec3(-1.0, -1.0, -1.0))], dtype=ek.vec3, device=device(), shape=(1, 1))
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec)
        ek.synchronize(device())
        geomid_np = geomid.numpy()[0, 0]
        dist_np = dist.numpy()[0, 0]
        _assert_eq(geomid_np, 4, 'geom_id')
        (pnt_np, vec_np) = (pnt.numpy()[0, 0], vec.numpy()[0, 0])
        unused = np.zeros(1, dtype=np.int32)
        mj_dist = mujoco.mj_ray(mjm, mjd, pnt_np, vec_np, None, 1, -1, unused)
        _assert_eq(dist_np, mj_dist, 'dist-tetrahedron')
        rc = mjw.create_render_context(mjm, device=device())
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, rc=rc)
        ek.synchronize(device())
        bvh_geomid_np = geomid.numpy()[0, 0]
        bvh_dist_np = dist.numpy()[0, 0]
        _assert_eq(bvh_geomid_np, geomid_np, 'geom_id')
        _assert_eq(bvh_dist_np, dist_np, 'dist')
        pnt = array_from_data([ek.vec3(4.0, 2.0, 2.0)], dtype=ek.vec3, device=device(), shape=(1, 1))
        vec = array_from_data([ek.math.normalize(ek.vec3(2.0, 1.0, 1.0))], dtype=ek.vec3, device=device(), shape=(1, 1))
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec)
        ek.synchronize(device())
        geomid_np = geomid.numpy()[0, 0]
        _assert_eq(geomid_np, -1, 'geom_id')
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, rc=rc)
        ek.synchronize(device())
        bvh_geomid_np = geomid.numpy()[0, 0]
        _assert_eq(bvh_geomid_np, geomid_np, 'geom_id')
        pnt = array_from_data([ek.vec3(4.0, 2.0, 2.0)], dtype=ek.vec3, device=device(), shape=(1, 1))
        vec = array_from_data([ek.math.normalize(ek.vec3(-2.0, -1.0, -1.0))], dtype=ek.vec3, device=device(), shape=(1, 1))
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec)
        ek.synchronize(device())
        geomid_np = geomid.numpy()[0, 0]
        dist_np = dist.numpy()[0, 0]
        _assert_eq(geomid_np, 5, 'geom_id')
        (pnt_np, vec_np) = (pnt.numpy()[0, 0], vec.numpy()[0, 0])
        unused = np.zeros(1, dtype=np.int32)
        mj_dist = mujoco.mj_ray(mjm, mjd, pnt_np, vec_np, None, 1, -1, unused)
        _assert_eq(dist_np, mj_dist, 'dist-dodecahedron')
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, rc=rc)
        ek.synchronize(device())
        bvh_geomid_np = geomid.numpy()[0, 0]
        bvh_dist_np = dist.numpy()[0, 0]
        _assert_eq(bvh_geomid_np, geomid_np, 'bvh geom_id')
        _assert_eq(bvh_dist_np, dist_np, 'bvh dist')

    def test_ray_hfield(self):
        (mjm, mjd, m, d) = test_data.fixture('ray.xml')
        pnt = array_from_data([ek.vec3(0.0, 2.0, 2.0)], dtype=ek.vec3, device=device(), shape=(1, 1))
        vec = array_from_data([ek.vec3(0.0, 0.0, -1.0)], dtype=ek.vec3, device=device(), shape=(1, 1))
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec)
        mj_geomid = np.zeros(1, dtype=np.int32)
        mj_dist = mujoco.mj_ray(mjm, mjd, pnt.numpy()[0, 0], vec.numpy()[0, 0], None, 1, -1, mj_geomid)
        ek.synchronize(device())
        geomid_np = geomid.numpy()[0, 0]
        dist_np = dist.numpy()[0, 0]
        _assert_eq(dist_np, mj_dist, 'dist')
        _assert_eq(geomid_np, mj_geomid[0], 'geomid')
        rc = mjw.create_render_context(mjm, device=device())
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, rc=rc)
        ek.synchronize(device())
        bvh_geomid_np = geomid.numpy()[0, 0]
        bvh_dist_np = dist.numpy()[0, 0]
        _assert_eq(bvh_geomid_np, geomid_np, 'geom_id')
        _assert_eq(bvh_dist_np, dist_np, 'bvh dist')

    def test_ray_geomgroup(self):
        """Tests ray geomgroup filter."""
        (mjm, mjd, m, d) = test_data.fixture('ray.xml')
        pnt = array_from_data([ek.vec3(2.0, 1.0, 3.0)], dtype=ek.vec3, device=device(), shape=(1, 1))
        vec = array_from_data([ek.math.normalize(ek.vec3(0.1, 0.2, -1.0))], dtype=ek.vec3, device=device(), shape=(1, 1))
        geomgroup = vec6(1, 0, 0, 0, 0, 0)
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, geomgroup=geomgroup)
        ek.synchronize(device())
        geomid_np = geomid.numpy()[0, 0]
        dist_np = dist.numpy()[0, 0]
        _assert_eq(geomid_np, 0, 'geom_id')
        (pnt_np, vec_np) = (pnt.numpy()[0, 0], vec.numpy()[0, 0])
        unused = np.zeros(1, dtype=np.int32)
        mj_dist = mujoco.mj_ray(mjm, mjd, pnt_np, vec_np, None, 1, -1, unused)
        _assert_eq(dist_np, mj_dist, 'dist')
        rc = mjw.create_render_context(mjm, device=device())
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, geomgroup=geomgroup, rc=rc)
        ek.synchronize(device())
        bvh_geomid_np = geomid.numpy()[0, 0]
        bvh_dist_np = dist.numpy()[0, 0]
        _assert_eq(bvh_geomid_np, geomid_np, 'geom_id')
        _assert_eq(bvh_dist_np, dist_np, 'dist')
        pnt = array_from_data([ek.vec3(2.0, 1.0, 3.0)], dtype=ek.vec3, device=device(), shape=(1, 1))
        vec = array_from_data([ek.math.normalize(ek.vec3(0.1, 0.2, -1.0))], dtype=ek.vec3, device=device(), shape=(1, 1))
        geomgroup = vec6(0, 0, 0, 0, 0, 0)
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, geomgroup=geomgroup)
        ek.synchronize(device())
        geomid_np = geomid.numpy()[0, 0]
        dist_np = dist.numpy()[0, 0]
        _assert_eq(geomid_np, -1, 'geom_id')
        _assert_eq(dist_np, -1, 'dist')
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, geomgroup=geomgroup, rc=rc)
        ek.synchronize(device())
        bvh_geomid_np = geomid.numpy()[0, 0]
        bvh_dist_np = dist.numpy()[0, 0]
        _assert_eq(bvh_geomid_np, geomid_np, 'geom_id')
        _assert_eq(bvh_dist_np, dist_np, 'dist')

    def test_ray_flg_static(self):
        """Tests ray flg_static filter."""
        (mjm, mjd, m, d) = test_data.fixture('ray.xml')
        pnt = array_from_data([ek.vec3(2.0, 1.0, 3.0)], dtype=ek.vec3, device=device(), shape=(1, 1))
        vec = array_from_data([ek.math.normalize(ek.vec3(0.1, 0.2, -1.0))], dtype=ek.vec3, device=device(), shape=(1, 1))
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, flg_static=False)
        ek.synchronize(device())
        geomid_np = geomid.numpy()[0, 0]
        dist_np = dist.numpy()[0, 0]
        _assert_eq(geomid_np, -1, 'geom_id')
        _assert_eq(dist_np, -1, 'dist')
        rc = mjw.create_render_context(mjm, device=device())
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, flg_static=False, rc=rc)
        ek.synchronize(device())
        bvh_geomid_np = geomid.numpy()[0, 0]
        bvh_dist_np = dist.numpy()[0, 0]
        _assert_eq(bvh_geomid_np, geomid_np, 'geom_id')
        _assert_eq(bvh_dist_np, dist_np, 'dist')

    def test_ray_bodyexclude(self):
        """Tests ray bodyexclude filter."""
        (mjm, mjd, m, d) = test_data.fixture('ray.xml')
        pnt = array_from_data([ek.vec3(2.0, 1.0, 3.0)], dtype=ek.vec3, device=device(), shape=(1, 1))
        vec = array_from_data([ek.math.normalize(ek.vec3(0.1, 0.2, -1.0))], dtype=ek.vec3, device=device(), shape=(1, 1))
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, bodyexclude=0)
        ek.synchronize(device())
        geomid_np = geomid.numpy()[0, 0]
        dist_np = dist.numpy()[0, 0]
        normal_np = normal.numpy()[0, 0]
        _assert_eq(geomid_np, -1, 'geom_id')
        _assert_eq(dist_np, -1, 'dist')
        _assert_eq(normal_np, 0, 'normal')
        rc = mjw.create_render_context(mjm, device=device())
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, bodyexclude=0, rc=rc)
        ek.synchronize(device())
        bvh_geomid_np = geomid.numpy()[0, 0]
        bvh_dist_np = dist.numpy()[0, 0]
        bvh_normal_np = normal.numpy()[0, 0]
        _assert_eq(bvh_geomid_np, geomid_np, 'geom_id')
        _assert_eq(bvh_dist_np, dist_np, 'dist')
        _assert_eq(bvh_normal_np, normal_np, 'normal')

    def test_ray_invisible(self):
        """Tests ray doesn't hit transparent geoms."""
        (mjm, mjd, m, d) = test_data.fixture('ray.xml')
        m.geom_rgba = ek.array2d([[ek.vec4(0.0, 0.0, 0.0, 0.0)] * 8], dtype=ek.vec4, device=device())
        mujoco.mj_forward(mjm, mjd)
        pnt = array_from_data([ek.vec3(2.0, 1.0, 3.0)], dtype=ek.vec3, device=device(), shape=(1, 1))
        vec = array_from_data([ek.math.normalize(ek.vec3(0.1, 0.2, -1.0))], dtype=ek.vec3, device=device(), shape=(1, 1))
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec)
        ek.synchronize(device())
        geomid_np = geomid.numpy()[0, 0]
        dist_np = dist.numpy()[0, 0]
        normal_np = normal.numpy()[0, 0]
        _assert_eq(geomid_np, -1, 'geom_id')
        _assert_eq(dist_np, -1, 'dist')
        _assert_eq(normal_np, 0, 'normal')
        rc = mjw.create_render_context(mjm, device=device())
        (dist, geomid, normal) = mjw.ray(m, d, pnt, vec, rc=rc)
        ek.synchronize(device())
        bvh_geomid_np = geomid.numpy()[0, 0]
        bvh_dist_np = dist.numpy()[0, 0]
        bvh_normal_np = normal.numpy()[0, 0]
        _assert_eq(bvh_geomid_np, geomid_np, 'geom_id')
        _assert_eq(bvh_dist_np, dist_np, 'dist')
        _assert_eq(bvh_normal_np, normal_np, 'normal')
if __name__ == '__main__':
    absltest.main()
