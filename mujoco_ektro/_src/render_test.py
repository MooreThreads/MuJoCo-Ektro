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
"""Tests for render functions."""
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
from absl.testing import parameterized
import mujoco_ektro as mjw
from mujoco_ektro import test_data
try:
    mujoco.Renderer(mujoco.MjModel.from_xml_string('<mujoco/>'))
    _HAS_RENDERER = True
except Exception:
    _HAS_RENDERER = False

def _assert_eq(a, b, name):
    tol = 0.0005
    err_msg = f'mismatch: {name}'
    np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)

def _unpack_rgb(packed):
    r = (packed >> 16 & 255).astype(np.uint8)
    g = (packed >> 8 & 255).astype(np.uint8)
    b = (packed & 255).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)

class RenderTest(parameterized.TestCase):

    @parameterized.parameters(2, 512)
    def test_render(self, nworld: int):
        (mjm, mjd, m, d) = test_data.fixture('primitives.xml', nworld=nworld)
        rc = mjw.create_render_context(mjm, nworld=nworld, cam_res=(32, 32), render_rgb=True, render_depth=True, device=device())
        mjw.render(m, d, rc)
        rgb = rc.rgb_data.numpy()
        depth = rc.depth_data.numpy()
        self.assertGreater(np.count_nonzero(rgb), 0)
        self.assertGreater(np.count_nonzero(depth), 0)
        self.assertNotEqual(np.unique(rgb).shape[0], 1)
        self.assertNotEqual(np.unique(depth).shape[0], 1)

    def test_render_humanoid(self):
        (mjm, mjd, m, d) = test_data.fixture('humanoid/humanoid.xml')
        rc = mjw.create_render_context(mjm, cam_res=(32, 32), render_rgb=True, render_depth=True, device=device())
        mjw.render(m, d, rc)
        rgb = rc.rgb_data.numpy()
        self.assertNotEqual(np.unique(rgb).shape[0], 1)

    @absltest.skipIf(not device_is_gpu(), 'Skipping test that requires GPU.')
    @absltest.skipIf(not graph_capture_supported(), 'formal Ektro graph capture API is not available')
    def test_render_graph_capture(self):
        (mjm, mjd, m, d) = test_data.fixture('humanoid/humanoid.xml')
        rc = mjw.create_render_context(mjm, cam_res=(32, 32), render_rgb=True, render_depth=True, device=device())
        mjw.render(m, d, rc)
        rgb_np = rc.rgb_data.numpy()
        with ek.graph.capture(device=device()) as capture:
            mjw.render(m, d, rc)
        capture.graph.launch()
        _assert_eq(rgb_np, rc.rgb_data.numpy(), 'rgb_data')

    @parameterized.parameters(2, 512)
    def test_render_segmentation(self, nworld: int):
        (mjm, mjd, m, d) = test_data.fixture('primitives.xml', nworld=nworld)
        rc = mjw.create_render_context(mjm, nworld=nworld, cam_res=(32, 32), render_rgb=False, render_depth=False, render_seg=True, device=device())
        mjw.render(m, d, rc)
        seg = rc.seg_data.numpy()
        geom_mask = seg[..., 1] == int(mjw.ObjType.GEOM)
        self.assertTrue(np.any(geom_mask), 'Expected at least one geom hit')
        self.assertGreater(np.unique(seg[..., 0][geom_mask]).shape[0], 1)

    def test_render_rgb_and_segmentation(self):
        (mjm, mjd, m, d) = test_data.fixture('primitives.xml', nworld=2)
        rc = mjw.create_render_context(mjm, nworld=2, cam_res=(32, 32), render_rgb=True, render_seg=True, device=device())
        mjw.render(m, d, rc)
        rgb = rc.rgb_data.numpy()
        seg = rc.seg_data.numpy()
        self.assertGreater(np.count_nonzero(rgb), 0)
        self.assertTrue(np.any(seg[..., 1] == int(mjw.ObjType.GEOM)))

    def test_render_spot_light_with_attenuation(self):
        """Kernel runs under `has_spot_lights=True` and non-default attenuation."""
        xml = '\n    <mujoco>\n      <visual>\n        <headlight active="0"/>\n      </visual>\n      <worldbody>\n        <camera pos="0 -2 0.8" xyaxes="1 0 0 0 0.5 1" resolution="32 32"/>\n        <light pos="0 0 2.5" dir="0 0 -1" cutoff="25" exponent="10"\n               attenuation="1 0.1 0.05" diffuse="1 0.9 0.7"/>\n        <geom type="plane" size="2 2 0.1" rgba="0.7 0.7 0.7 1"/>\n        <geom pos="0 0 0.3" size="0.3" rgba="0.8 0.8 0.8 1"/>\n      </worldbody>\n    </mujoco>\n    '
        (mjm, _, m, d) = test_data.fixture(xml=xml)
        rc = mjw.create_render_context(mjm, cam_res=(32, 32), render_rgb=True, device=device())
        self.assertTrue(rc.has_spot_lights, 'fixture must trigger `has_spot_lights`')
        self.assertFalse(rc.light_attenuation_is_default, 'fixture must trigger non-default attenuation')
        mjw.render(m, d, rc)
        rgb = _unpack_rgb(rc.rgb_data.numpy()[0]).reshape(32, 32, 3)
        self.assertGreater(int(rgb.max()), 10, 'spot light should illuminate the floor cone')

    def test_render_with_features_disabled(self):
        """Kernel compiles + runs with static options disabled."""
        xml = '\n    <mujoco>\n      <asset>\n        <material name="m" specular="0.7" emission="0.3" rgba="0.4 0.5 0.8 1"/>\n      </asset>\n      <worldbody>\n        <camera pos="0 -2 0.5" xyaxes="1 0 0 0 0.3 1" resolution="32 32"/>\n        <light pos="0 0 3" dir="0 0 -1" directional="true"\n               diffuse="0.6 0.6 0.6" ambient="0.15 0.15 0.15"/>\n        <geom type="sphere" pos="0 0 0.3" size="0.3" material="m"/>\n      </worldbody>\n    </mujoco>\n    '
        (mjm, _, m, d) = test_data.fixture(xml=xml)
        rc = mjw.create_render_context(mjm, cam_res=(32, 32), render_rgb=True, enable_specular=False, enable_emission=False, enable_per_light_ambient=False, device=device())
        mjw.render(m, d, rc)
        rgb = _unpack_rgb(rc.rgb_data.numpy()[0]).reshape(32, 32, 3)
        self.assertGreater(int(rgb.max()), 10, 'directional light + headlight should still light the scene')

    def test_render_per_world_mat_texid_batch_size(self):
        """Tests render uses per-world material texture IDs allocated by put_model."""
        nworld = 2
        mjm = mujoco.MjModel.from_xml_string('''
      <mujoco>
        <asset>
          <texture name="red" type="2d" builtin="flat" width="4" height="4"
            rgb1="1 0 0" rgb2="1 0 0"/>
          <texture name="green" type="2d" builtin="flat" width="4" height="4"
            rgb1="0 1 0" rgb2="0 1 0"/>
          <material name="mat" texture="red" rgba="1 1 1 1"/>
        </asset>
        <worldbody>
          <camera pos="0 0 2" xyaxes="1 0 0 0 1 0"/>
          <geom type="plane" size="2 2 0.1" material="mat"/>
        </worldbody>
      </mujoco>
      ''')
        mjd = mujoco.MjData(mjm)
        mujoco.mj_forward(mjm, mjd)
        m = mjw.put_model(mjm, batch_sizes={'mat_texid': nworld}, device=device())
        d = mjw.put_data(mjm, mjd, nworld=nworld, device=device())

        red_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_TEXTURE, 'red')
        green_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_TEXTURE, 'green')
        mat_texid = m.mat_texid.numpy()
        mat_texid[:, 0, 1] = [red_id, green_id]
        array_assign(m.mat_texid, mat_texid)

        rc = mjw.create_render_context(
            mjm,
            nworld=nworld,
            cam_res=(16, 16),
            render_rgb=True,
            use_textures=True,
            enable_specular=False,
            enable_emission=False,
            device=device(),
        )
        mjw.render(m, d, rc)
        rgb = _unpack_rgb(rc.rgb_data.numpy()).reshape(nworld, 16, 16, 3).mean(axis=(1, 2))

        self.assertGreater(rgb[0, 0], rgb[0, 1] + 0.1)
        self.assertGreater(rgb[1, 1], rgb[1, 0] + 0.1)

        mat_texid[:, 0, 1] = [green_id, red_id]
        array_assign(m.mat_texid, mat_texid)
        mjw.render(m, d, rc)
        rgb = _unpack_rgb(rc.rgb_data.numpy()).reshape(nworld, 16, 16, 3).mean(axis=(1, 2))

        self.assertGreater(rgb[0, 1], rgb[0, 0] + 0.1)
        self.assertGreater(rgb[1, 0], rgb[1, 1] + 0.1)

    def test_disable_ambient_lighting(self):
        xml = '\n    <mujoco>\n      <visual>\n        <headlight active="0" ambient="0 0 0" diffuse="0 0 0" specular="0 0 0"/>\n      </visual>\n      <worldbody>\n        <camera name="cam" pos="0 -3 1" xyaxes="1 0 0 0 0.25 1" resolution="32 32" output="rgb"/>\n        <geom type="sphere" pos="0 0 0.5" size="0.5" rgba="1 0 0 1"/>\n      </worldbody>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        self.assertEqual(mjm.nlight, 0)
        self.assertEqual(m.nlight, 0)
        rc = mjw.create_render_context(mjm, cam_res=(32, 32), render_rgb=True, render_seg=True, device=device())
        mjw.render(m, d, rc)
        seg = rc.seg_data.numpy()[0]
        geom_mask = seg[:, 1] == int(mjw.ObjType.GEOM)
        self.assertTrue(np.any(geom_mask), 'Expected at least one geom hit')
        rgb = _unpack_rgb(rc.rgb_data.numpy()[0])
        self.assertGreater(np.count_nonzero(rgb[geom_mask]), 0)
        rc = mjw.create_render_context(mjm, cam_res=(32, 32), render_rgb=True, render_seg=True, use_ambient_lighting=False, device=device())
        mjw.render(m, d, rc)
        seg = rc.seg_data.numpy()[0]
        geom_mask = seg[:, 1] == int(mjw.ObjType.GEOM)
        rgb = _unpack_rgb(rc.rgb_data.numpy()[0])
        np.testing.assert_array_equal(rgb[geom_mask], 0)

    @absltest.skipIf(not _HAS_RENDERER, 'MuJoCo rendering requires OpenGL')
    def test_segmentation_matches_mujoco(self):
        """Segmentation should match native MuJoCo's `(object_id, object_type)` output."""
        (mjm, mjd, m, d) = test_data.fixture('primitives.xml', nworld=1, overrides={'vis.quality.offsamples': 0})
        (cam_w, cam_h) = (32, 32)
        rc = mjw.create_render_context(mjm, nworld=1, cam_res=(cam_w, cam_h), render_seg=[True], device=device())
        mjw.render(m, d, rc)
        warp_seg_np = rc.seg_data.numpy()[0].reshape(-1, 2)
        with mujoco.Renderer(mjm, height=cam_h, width=cam_w) as renderer:
            renderer.update_scene(mjd, camera=0)
            renderer.enable_segmentation_rendering()
            mj_seg = renderer.render().reshape(-1, 2)
        np.testing.assert_array_equal(warp_seg_np, mj_seg)

    @absltest.skipIf(not _HAS_RENDERER, 'MuJoCo rendering requires OpenGL')
    def test_depth_matches_mujoco(self):
        """Depth values should match native MuJoCo (planar depth, not Euclidean)."""
        (mjm, mjd, m, d) = test_data.fixture('primitives.xml', nworld=1, overrides={'vis.quality.offsamples': 0})
        (cam_w, cam_h) = (32, 32)
        rc = mjw.create_render_context(mjm, nworld=1, cam_res=(cam_w, cam_h), render_rgb=[False], render_depth=[True], device=device())
        mjw.render(m, d, rc)
        warp_depth = rc.depth_data.numpy()[0]
        with mujoco.Renderer(mjm, height=cam_h, width=cam_w) as renderer:
            renderer.update_scene(mjd, camera=0)
            renderer.enable_depth_rendering()
            mj_depth = renderer.render().flatten()
        valid = (warp_depth > 0) & (mj_depth > 0)
        np.testing.assert_allclose(warp_depth[valid], mj_depth[valid], atol=0.01, rtol=0.01)
    _BACKFACE_CULL_SCENE = '\n    <mujoco>\n      <visual>\n        <map znear="0.001" />\n      </visual>{asset}\n      <worldbody>\n        <camera xyaxes="1 0 0 0 0 1" />\n        <geom name="enclosure" {enclosure} />\n        <geom name="marker" type="box" size="0.5 0.5 0.5" pos="0 5 0" />\n      </worldbody>\n    </mujoco>'
    _MESH_ASSET = '\n  <asset>\n    <mesh name="tetra" vertex="1 1 1  1 -1 -1  -1 1 -1  -1 -1 1" />\n  </asset>'
    _BACKFACE_CULL_PRIMITIVES = (('sphere', '', 'type="sphere" size="1"'), ('ellipsoid', '', 'type="ellipsoid" size="1 1 1"'), ('capsule', '', 'type="capsule" size="0.5 0.5"'), ('cylinder', '', 'type="cylinder" size="1 1"'), ('box', '', 'type="box" size="1 1 1"'), ('mesh', _MESH_ASSET, 'type="mesh" mesh="tetra"'))

    @parameterized.named_parameters(*_BACKFACE_CULL_PRIMITIVES)
    def test_backface_cull_camera_inside_primitive(self, asset: str, enclosure: str):
        """Camera inside a geom must not render that geom's back face."""
        xml = self._BACKFACE_CULL_SCENE.format(asset=asset, enclosure=enclosure)
        (mjm, mjd, m, d) = test_data.fixture(xml=xml, nworld=1)
        (cam_w, cam_h) = (16, 16)
        rc = mjw.create_render_context(mjm, nworld=1, cam_res=(cam_w, cam_h), render_rgb=True, render_depth=True, render_seg=True, device=device())
        mjw.render(m, d, rc)
        seg = rc.seg_data.numpy()[0]
        depth = rc.depth_data.numpy()[0]
        geom_mask = seg[..., 1] == int(mjw.ObjType.GEOM)
        hit_ids = seg[..., 0][geom_mask]
        enclosure_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, 'enclosure')
        marker_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, 'marker')
        self.assertFalse(np.any(hit_ids == enclosure_id), 'enclosing geom should be backface-culled but appeared in segmentation')
        self.assertTrue(np.any(hit_ids == marker_id), 'camera should see through the enclosing geom to the marker box')
        marker_depth = depth.reshape(cam_h, cam_w)[seg[..., 0].reshape(cam_h, cam_w) == marker_id]
        if marker_depth.size > 0:
            self.assertGreater(float(np.min(marker_depth)), 1.0)

    @absltest.skipIf(not _HAS_RENDERER, 'MuJoCo rendering requires OpenGL')
    @parameterized.named_parameters(*_BACKFACE_CULL_PRIMITIVES)
    def test_backface_cull_matches_mujoco(self, asset: str, enclosure: str):
        """Backface-cull behavior must match native MuJoCo for every geom type."""
        xml = self._BACKFACE_CULL_SCENE.format(asset=asset, enclosure=enclosure)
        (mjm, mjd, m, d) = test_data.fixture(xml=xml, nworld=1, overrides={'vis.quality.offsamples': 0})
        (cam_w, cam_h) = (16, 16)
        rc = mjw.create_render_context(mjm, nworld=1, cam_res=(cam_w, cam_h), render_seg=[True], device=device())
        mjw.render(m, d, rc)
        warp_seg = rc.seg_data.numpy()[0].reshape(-1, 2)
        with mujoco.Renderer(mjm, height=cam_h, width=cam_w) as renderer:
            renderer.update_scene(mjd, camera=0)
            renderer.enable_segmentation_rendering()
            mj_seg = renderer.render().reshape(-1, 2)
        np.testing.assert_array_equal(warp_seg, mj_seg)

    @parameterized.named_parameters(*_BACKFACE_CULL_PRIMITIVES)
    def test_backface_cull_disabled_keeps_enclosure(self, asset: str, enclosure: str):
        """When `enable_backface_culling=False`, the enclosure must reappear."""
        xml = self._BACKFACE_CULL_SCENE.format(asset=asset, enclosure=enclosure)
        (mjm, mjd, m, d) = test_data.fixture(xml=xml, nworld=1)
        (cam_w, cam_h) = (16, 16)
        rc = mjw.create_render_context(mjm, nworld=1, cam_res=(cam_w, cam_h), render_seg=True, enable_backface_culling=False, device=device())
        mjw.render(m, d, rc)
        seg = rc.seg_data.numpy()[0]
        geom_mask = seg[..., 1] == int(mjw.ObjType.GEOM)
        hit_ids = seg[..., 0][geom_mask]
        self.assertTrue(np.any(hit_ids == mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, 'enclosure')), 'with cull disabled, enclosing geom should appear in segmentation')

    def test_per_world_skybox_textures(self):
        """Verifies that different skybox textures can be assigned to different worlds."""
        (mjm, mjd, m, d) = test_data.fixture('skybox/checker.xml', nworld=2)
        rc = mjw.create_render_context(mjm, nworld=2, cam_res=(32, 32), render_rgb=True, render_skybox=True, device=device())
        tex_ids = np.array([0, 1], dtype=np.int32)
        widths = np.array([mjm.tex_width[0], mjm.tex_width[1]], dtype=np.int32)
        rc.skybox_tex_id = ek.array(tex_ids, dtype=int, device=device())
        rc.skybox_face_width = ek.array(widths, dtype=int, device=device())
        mjw.render(m, d, rc)
        rgb = rc.rgb_data.numpy()
        rgb_w0 = _unpack_rgb(rgb[0])
        rgb_w1 = _unpack_rgb(rgb[1])
        self.assertFalse(np.array_equal(rgb_w0, rgb_w1))
if __name__ == '__main__':
    absltest.main()
