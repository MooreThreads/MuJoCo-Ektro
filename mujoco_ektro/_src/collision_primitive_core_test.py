# Copyright 2026 The Newton Developers
# Copyright 2026 The MuJoCo Ektro Contributors
# Copyright 2026 Moore Threads
#
# Modified by Moore Threads for MuJoCo Ektro.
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

from __future__ import annotations
"""Tests for sphere_triangle collision primitive."""
from mujoco_ektro.conftest import (
    array_assign,
    array_fill,
    graph_capture_supported,
    device,
    device_is_gpu,
    type_is_composite,
    array_from_data,
)
import numpy as np
import ektro as ek
from absl.testing import absltest
from absl.testing import parameterized
from mujoco_ektro._src import collision_primitive_core
from mujoco_ektro._src.collision_primitive_core import box_triangle
from mujoco_ektro._src.collision_primitive_core import capsule_triangle
from mujoco_ektro._src.collision_primitive_core import cylinder_triangle
from mujoco_ektro._src.types import mat23
from mujoco_ektro._src.collision_primitive_core import sphere_triangle

@ek.kernel
def sphere_triangle_kernel(sphere_pos: ek.vec3, sphere_radius: float, t1: ek.vec3, t2: ek.vec3, t3: ek.vec3, tri_radius: float, dist_out: ek.array[float], pos_out: ek.array[ek.vec3], normal_out: ek.array[ek.vec3]):
    (dist, pos, normal) = sphere_triangle(sphere_pos, sphere_radius, t1, t2, t3, tri_radius)
    dist_out[0] = dist
    pos_out[0] = pos
    normal_out[0] = normal

class SphereTriangleTest(parameterized.TestCase):
    """Tests for sphere_triangle collision."""

    def _run_sphere_triangle(self, sphere_pos: np.ndarray, sphere_radius: float, t1: np.ndarray, t2: np.ndarray, t3: np.ndarray, tri_radius: float):
        """Helper to run the sphere_triangle kernel and return results."""
        dist = ek.zeros(1, dtype=float, device=device())
        pos = ek.zeros(1, dtype=ek.vec3, device=device())
        normal = ek.zeros(1, dtype=ek.vec3, device=device())
        ek.launch(sphere_triangle_kernel, dim=1, device=device(), args=[ek.vec3(sphere_pos), sphere_radius, ek.vec3(t1), ek.vec3(t2), ek.vec3(t3), tri_radius, dist, pos, normal])
        return (dist.numpy()[0], pos.numpy()[0], normal.numpy()[0])

    def test_sphere_above_triangle_center(self):
        """Sphere directly above triangle center."""
        t1 = np.array([0.0, 0.0, 0.0])
        t2 = np.array([1.0, 0.0, 0.0])
        t3 = np.array([0.5, 1.0, 0.0])
        sphere_pos = np.array([0.5, 0.33, 0.5])
        sphere_radius = 0.2
        tri_radius = 0.0
        (dist, pos, normal) = self._run_sphere_triangle(sphere_pos, sphere_radius, t1, t2, t3, tri_radius)
        expected_dist = 0.5 - sphere_radius
        np.testing.assert_allclose(dist, expected_dist, atol=1e-05)
        np.testing.assert_allclose(normal, [0, 0, -1], atol=1e-05)

    def test_sphere_penetrating_triangle(self):
        """Sphere penetrating the triangle plane."""
        t1 = np.array([0.0, 0.0, 0.0])
        t2 = np.array([1.0, 0.0, 0.0])
        t3 = np.array([0.5, 1.0, 0.0])
        sphere_pos = np.array([0.5, 0.33, 0.1])
        sphere_radius = 0.2
        tri_radius = 0.0
        (dist, pos, normal) = self._run_sphere_triangle(sphere_pos, sphere_radius, t1, t2, t3, tri_radius)
        expected_dist = 0.1 - sphere_radius
        self.assertLess(dist, 0)
        np.testing.assert_allclose(dist, expected_dist, atol=1e-05)
        np.testing.assert_allclose(normal, [0, 0, -1], atol=1e-05)

    def test_sphere_near_edge(self):
        """Sphere center projects outside triangle, nearest point is on edge."""
        t1 = np.array([0.0, 0.0, 0.0])
        t2 = np.array([1.0, 0.0, 0.0])
        t3 = np.array([0.5, 1.0, 0.0])
        sphere_pos = np.array([0.5, -0.3, 0.3])
        sphere_radius = 0.2
        tri_radius = 0.0
        (dist, pos, normal) = self._run_sphere_triangle(sphere_pos, sphere_radius, t1, t2, t3, tri_radius)
        self.assertGreater(dist, 0)

    def test_sphere_near_vertex(self):
        """Sphere center nearest to a vertex of the triangle."""
        t1 = np.array([0.0, 0.0, 0.0])
        t2 = np.array([1.0, 0.0, 0.0])
        t3 = np.array([0.5, 1.0, 0.0])
        sphere_pos = np.array([-0.3, -0.3, 0.0])
        sphere_radius = 0.2
        tri_radius = 0.0
        (dist, pos, normal) = self._run_sphere_triangle(sphere_pos, sphere_radius, t1, t2, t3, tri_radius)
        expected_vec = sphere_pos - t1
        expected_length = np.linalg.norm(expected_vec)
        expected_dist = expected_length - sphere_radius
        np.testing.assert_allclose(dist, expected_dist, atol=1e-05)

    def test_with_triangle_radius(self):
        """Triangle with non-zero radius (flex element)."""
        t1 = np.array([0.0, 0.0, 0.0])
        t2 = np.array([1.0, 0.0, 0.0])
        t3 = np.array([0.5, 1.0, 0.0])
        sphere_pos = np.array([0.5, 0.33, 0.5])
        sphere_radius = 0.2
        tri_radius = 0.1
        (dist, pos, normal) = self._run_sphere_triangle(sphere_pos, sphere_radius, t1, t2, t3, tri_radius)
        expected_dist = 0.5 - sphere_radius - tri_radius
        np.testing.assert_allclose(dist, expected_dist, atol=1e-05)

@ek.kernel
def box_triangle_kernel(box_pos: ek.vec3, box_rot: ek.mat33, box_size: ek.vec3, t1: ek.vec3, t2: ek.vec3, t3: ek.vec3, tri_radius: float, dist_out: ek.array[ek.vec2], pos_out: ek.array[mat23], normal_out: ek.array[mat23]):
    (dist, pos, normal) = box_triangle(box_pos, box_rot, box_size, t1, t2, t3, tri_radius)
    dist_out[0] = dist
    pos_out[0] = pos
    normal_out[0] = normal

class BoxTriangleTest(parameterized.TestCase):
    """Tests for box_triangle collision."""

    def _run_box_triangle(self, box_pos: np.ndarray, box_rot: np.ndarray, box_size: np.ndarray, t1: np.ndarray, t2: np.ndarray, t3: np.ndarray, tri_radius: float):
        """Helper to run the box_triangle kernel and return results."""
        dist = ek.zeros(1, dtype=ek.vec2, device=device())
        pos = ek.zeros(1, dtype=collision_primitive_core.mat23, device=device())
        normal = ek.zeros(1, dtype=collision_primitive_core.mat23, device=device())
        ek.launch(box_triangle_kernel, dim=1, device=device(), args=[ek.vec3(box_pos), ek.mat33(box_rot[0, 0], box_rot[0, 1], box_rot[0, 2], box_rot[1, 0], box_rot[1, 1], box_rot[1, 2], box_rot[2, 0], box_rot[2, 1], box_rot[2, 2]), ek.vec3(box_size), ek.vec3(t1), ek.vec3(t2), ek.vec3(t3), tri_radius, dist, pos, normal])
        return (dist.numpy()[0], pos.numpy()[0], normal.numpy()[0])

    def test_box_above_triangle(self):
        """Box positioned above a triangle."""
        t1 = np.array([0.0, 0.0, 0.0])
        t2 = np.array([1.0, 0.0, 0.0])
        t3 = np.array([0.5, 1.0, 0.0])
        box_pos = np.array([0.5, 0.33, 0.3])
        box_rot = np.eye(3)
        box_size = np.array([0.1, 0.1, 0.1])
        tri_radius = 0.0
        (dist, pos, normal) = self._run_box_triangle(box_pos, box_rot, box_size, t1, t2, t3, tri_radius)
        self.assertLess(dist[0], collision_primitive_core.MJ_MAXVAL)

    def test_box_penetrating_triangle(self):
        """Box with corner penetrating the triangle."""
        t1 = np.array([0.0, 0.0, 0.0])
        t2 = np.array([1.0, 0.0, 0.0])
        t3 = np.array([0.5, 1.0, 0.0])
        box_pos = np.array([0.0, 0.0, 0.05])
        box_rot = np.eye(3)
        box_size = np.array([0.2, 0.2, 0.2])
        tri_radius = 0.0
        (dist, pos, normal) = self._run_box_triangle(box_pos, box_rot, box_size, t1, t2, t3, tri_radius)
        self.assertLess(dist[0], collision_primitive_core.MJ_MAXVAL)

    def test_with_triangle_radius(self):
        """Triangle with non-zero radius (flex element)."""
        t1 = np.array([0.0, 0.0, 0.0])
        t2 = np.array([1.0, 0.0, 0.0])
        t3 = np.array([0.5, 1.0, 0.0])
        box_pos = np.array([0.5, 0.33, 0.3])
        box_rot = np.eye(3)
        box_size = np.array([0.1, 0.1, 0.1])
        tri_radius = 0.05
        (dist, pos, normal) = self._run_box_triangle(box_pos, box_rot, box_size, t1, t2, t3, tri_radius)
        self.assertLess(dist[0], collision_primitive_core.MJ_MAXVAL)

@ek.kernel
def capsule_triangle_kernel(capsule_pos: ek.vec3, capsule_axis: ek.vec3, capsule_radius: float, capsule_half_length: float, t1: ek.vec3, t2: ek.vec3, t3: ek.vec3, tri_radius: float, dist_out: ek.array[ek.vec2], pos_out: ek.array[mat23], normal_out: ek.array[mat23]):
    (dist, pos, normal) = capsule_triangle(capsule_pos, capsule_axis, capsule_radius, capsule_half_length, t1, t2, t3, tri_radius)
    dist_out[0] = dist
    pos_out[0] = pos
    normal_out[0] = normal

class CapsuleTriangleTest(parameterized.TestCase):
    """Tests for capsule_triangle collision."""

    def _run_capsule_triangle(self, capsule_pos: np.ndarray, capsule_axis: np.ndarray, capsule_radius: float, capsule_half_length: float, t1: np.ndarray, t2: np.ndarray, t3: np.ndarray, tri_radius: float):
        """Helper to run the capsule_triangle kernel and return results."""
        dist = ek.zeros(1, dtype=ek.vec2, device=device())
        pos = ek.zeros(1, dtype=collision_primitive_core.mat23, device=device())
        normal = ek.zeros(1, dtype=collision_primitive_core.mat23, device=device())
        ek.launch(capsule_triangle_kernel, dim=1, device=device(), args=[ek.vec3(capsule_pos), ek.vec3(capsule_axis), capsule_radius, capsule_half_length, ek.vec3(t1), ek.vec3(t2), ek.vec3(t3), tri_radius, dist, pos, normal])
        return (dist.numpy()[0], pos.numpy()[0], normal.numpy()[0])

    def test_capsule_above_triangle_center(self):
        """Capsule directly above triangle center."""
        t1 = np.array([0.0, 0.0, 0.0])
        t2 = np.array([1.0, 0.0, 0.0])
        t3 = np.array([0.5, 1.0, 0.0])
        capsule_pos = np.array([0.5, 0.33, 0.5])
        capsule_axis = np.array([0.0, 0.0, 1.0])
        capsule_radius = 0.1
        capsule_half_length = 0.2
        tri_radius = 0.0
        (dist, pos, normal) = self._run_capsule_triangle(capsule_pos, capsule_axis, capsule_radius, capsule_half_length, t1, t2, t3, tri_radius)
        expected_dist = 0.5 - capsule_half_length - capsule_radius
        np.testing.assert_allclose(dist[0], expected_dist, atol=1e-05)

    def test_capsule_penetrating_triangle(self):
        """Capsule penetrating the triangle plane."""
        t1 = np.array([0.0, 0.0, 0.0])
        t2 = np.array([1.0, 0.0, 0.0])
        t3 = np.array([0.5, 1.0, 0.0])
        capsule_pos = np.array([0.5, 0.33, 0.2])
        capsule_axis = np.array([0.0, 0.0, 1.0])
        capsule_radius = 0.1
        capsule_half_length = 0.15
        tri_radius = 0.0
        (dist, pos, normal) = self._run_capsule_triangle(capsule_pos, capsule_axis, capsule_radius, capsule_half_length, t1, t2, t3, tri_radius)
        self.assertLess(dist[0], 0)

    def test_horizontal_capsule(self):
        """Capsule lying horizontally above the triangle."""
        t1 = np.array([0.0, 0.0, 0.0])
        t2 = np.array([1.0, 0.0, 0.0])
        t3 = np.array([0.5, 1.0, 0.0])
        capsule_pos = np.array([0.5, 0.33, 0.2])
        capsule_axis = np.array([1.0, 0.0, 0.0])
        capsule_radius = 0.1
        capsule_half_length = 0.3
        tri_radius = 0.0
        (dist, pos, normal) = self._run_capsule_triangle(capsule_pos, capsule_axis, capsule_radius, capsule_half_length, t1, t2, t3, tri_radius)
        expected_dist = 0.2 - capsule_radius
        np.testing.assert_allclose(dist[0], expected_dist, atol=1e-05)

    def test_with_triangle_radius(self):
        """Triangle with non-zero radius (flex element)."""
        t1 = np.array([0.0, 0.0, 0.0])
        t2 = np.array([1.0, 0.0, 0.0])
        t3 = np.array([0.5, 1.0, 0.0])
        capsule_pos = np.array([0.5, 0.33, 0.5])
        capsule_axis = np.array([0.0, 0.0, 1.0])
        capsule_radius = 0.1
        capsule_half_length = 0.2
        tri_radius = 0.05
        (dist, pos, normal) = self._run_capsule_triangle(capsule_pos, capsule_axis, capsule_radius, capsule_half_length, t1, t2, t3, tri_radius)
        expected_dist = 0.5 - capsule_half_length - capsule_radius - tri_radius
        np.testing.assert_allclose(dist[0], expected_dist, atol=1e-05)

@ek.kernel
def cylinder_triangle_kernel(cylinder_pos: ek.vec3, cylinder_axis: ek.vec3, cylinder_radius: float, cylinder_half_height: float, t1: ek.vec3, t2: ek.vec3, t3: ek.vec3, tri_radius: float, dist_out: ek.array[ek.vec2], pos_out: ek.array[mat23], normal_out: ek.array[mat23]):
    (dist, pos, normal) = cylinder_triangle(cylinder_pos, cylinder_axis, cylinder_radius, cylinder_half_height, t1, t2, t3, tri_radius)
    dist_out[0] = dist
    pos_out[0] = pos
    normal_out[0] = normal

class CylinderTriangleTest(parameterized.TestCase):
    """Tests for cylinder_triangle collision."""

    def _run_cylinder_triangle(self, cylinder_pos: np.ndarray, cylinder_axis: np.ndarray, cylinder_radius: float, cylinder_half_height: float, t1: np.ndarray, t2: np.ndarray, t3: np.ndarray, tri_radius: float):
        """Helper to run the cylinder_triangle kernel and return results."""
        dist = ek.zeros(1, dtype=ek.vec2, device=device())
        pos = ek.zeros(1, dtype=collision_primitive_core.mat23, device=device())
        normal = ek.zeros(1, dtype=collision_primitive_core.mat23, device=device())
        ek.launch(cylinder_triangle_kernel, dim=1, device=device(), args=[ek.vec3(cylinder_pos), ek.vec3(cylinder_axis), cylinder_radius, cylinder_half_height, ek.vec3(t1), ek.vec3(t2), ek.vec3(t3), tri_radius, dist, pos, normal])
        return (dist.numpy()[0], pos.numpy()[0], normal.numpy()[0])

    def test_cylinder_above_triangle(self):
        """Cylinder positioned above the triangle with vertex inside cylinder."""
        t1 = np.array([0.0, 0.0, 0.0])
        t2 = np.array([1.0, 0.0, 0.0])
        t3 = np.array([0.5, 1.0, 0.0])
        cylinder_pos = np.array([0.0, 0.0, 0.3])
        cylinder_axis = np.array([0.0, 0.0, 1.0])
        cylinder_radius = 0.2
        cylinder_half_height = 0.2
        tri_radius = 0.0
        (dist, pos, normal) = self._run_cylinder_triangle(cylinder_pos, cylinder_axis, cylinder_radius, cylinder_half_height, t1, t2, t3, tri_radius)
        self.assertLess(dist[0], collision_primitive_core.MJ_MAXVAL)

    def test_cylinder_penetrating_triangle(self):
        """Cylinder with cap overlapping the triangle plane."""
        t1 = np.array([0.0, 0.0, 0.0])
        t2 = np.array([1.0, 0.0, 0.0])
        t3 = np.array([0.5, 1.0, 0.0])
        cylinder_pos = np.array([0.0, 0.0, -0.05])
        cylinder_axis = np.array([0.0, 0.0, 1.0])
        cylinder_radius = 0.5
        cylinder_half_height = 0.1
        tri_radius = 0.0
        (dist, _, _) = self._run_cylinder_triangle(cylinder_pos, cylinder_axis, cylinder_radius, cylinder_half_height, t1, t2, t3, tri_radius)
        self.assertLess(dist[0], collision_primitive_core.MJ_MAXVAL)

    def test_horizontal_cylinder(self):
        """Cylinder lying horizontally with triangle vertex near its side."""
        t1 = np.array([0.5, 0.0, 0.2])
        t2 = np.array([1.0, 0.0, 0.2])
        t3 = np.array([0.75, 0.5, 0.2])
        cylinder_pos = np.array([0.5, 0.0, 0.2])
        cylinder_axis = np.array([1.0, 0.0, 0.0])
        cylinder_radius = 0.15
        cylinder_half_height = 0.5
        tri_radius = 0.05
        (dist, pos, normal) = self._run_cylinder_triangle(cylinder_pos, cylinder_axis, cylinder_radius, cylinder_half_height, t1, t2, t3, tri_radius)
        self.assertLess(dist[0], collision_primitive_core.MJ_MAXVAL)

    def test_with_triangle_radius(self):
        """Triangle with non-zero radius (flex element)."""
        t1 = np.array([0.0, 0.0, 0.0])
        t2 = np.array([1.0, 0.0, 0.0])
        t3 = np.array([0.5, 1.0, 0.0])
        cylinder_pos = np.array([0.0, 0.0, 0.3])
        cylinder_axis = np.array([0.0, 0.0, 1.0])
        cylinder_radius = 0.2
        cylinder_half_height = 0.2
        tri_radius = 0.05
        (dist, pos, normal) = self._run_cylinder_triangle(cylinder_pos, cylinder_axis, cylinder_radius, cylinder_half_height, t1, t2, t3, tri_radius)
        self.assertLess(dist[0], collision_primitive_core.MJ_MAXVAL)
if __name__ == '__main__':
    absltest.main()
