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
"""Tests for io functions."""
from mujoco_ektro.conftest import (
    array_assign,
    array_fill,
    graph_capture_supported,
    device,
    device_is_gpu,
    type_is_composite,
    array_from_data,
)
import dataclasses
from unittest import mock
import mujoco
import numpy as np
import ektro as ek
from absl.testing import absltest
from absl.testing import parameterized
import mujoco_ektro as mjw
from mujoco_ektro import ConeType
from mujoco_ektro import IntegratorType
from mujoco_ektro import test_data
from mujoco_ektro._src import types
from mujoco_ektro._src import warp_util
from mujoco_ektro._src.io import put_model
from mujoco_ektro import set_length_range

def _allocate_worlds(candidates: list[tuple[int, float]], nworld: int) -> list[int]:
    """Assign worlds contiguously by prm fraction (largest remainder method).

  Returns list of length nworld with candidate indices (not mesh IDs).
  """
    total_prm = sum((prm for (_, prm) in candidates))
    if total_prm <= 0:
        total_prm = len(candidates)
        candidates = [(mid, 1.0) for (mid, _) in candidates]
    quotas = [prm / total_prm * nworld for (_, prm) in candidates]
    floors = [int(q) for q in quotas]
    remainders = [(quotas[i] - floors[i], i) for i in range(len(candidates))]
    allocated = sum(floors)
    remainders.sort(key=lambda x: -x[0])
    for j in range(nworld - allocated):
        floors[remainders[j][1]] += 1
    assignment = []
    for (idx, count) in enumerate(floors):
        assignment.extend([idx] * count)
    return assignment

def _populate_dependent_fields(m, spec, padded_model, dataid_table, nworld, geom_variants, body_variants):
    """Compile each unique variant and set per-world dependent fields.

  Updates: geom_size, geom_aabb, geom_rbound, geom_pos, body_mass,
  body_subtreemass, body_inertia, body_invweight0, body_ipos, body_iquat.

  Saves and restores spec state so the spec is not left mutated.
  """
    unique_rows = {}
    for w in range(nworld):
        key = tuple(dataid_table[w])
        if key not in unique_rows:
            unique_rows[key] = w
    if len(unique_rows) <= 1:
        return
    spec_geoms = list(spec.geoms)
    saved_geom_state = {}
    for (idx, g) in enumerate(spec_geoms):
        saved_geom_state[idx] = (g.meshname, g.contype, g.conaffinity, g.mass)
    geom_id_to_spec_idx = {}
    for (idx, g) in enumerate(spec_geoms):
        if g.name:
            gid = mujoco.mj_name2id(padded_model, mujoco.mjtObj.mjOBJ_GEOM, g.name)
            if gid >= 0:
                geom_id_to_spec_idx[gid] = idx
    body_geom_order = {}
    for (idx, g) in enumerate(spec_geoms):
        if not g.name and g.type == mujoco.mjtGeom.mjGEOM_MESH:
            for b in spec.bodies:
                if any((bg is g for bg in b.geoms)):
                    if b.name not in body_geom_order:
                        body_geom_order[b.name] = []
                    body_geom_order[b.name].append(idx)
                    break
    for (body_name, spec_indices) in body_geom_order.items():
        body_id = mujoco.mj_name2id(padded_model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        unnamed_model_geoms = [gid for gid in range(padded_model.ngeom) if padded_model.geom_bodyid[gid] == body_id and padded_model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH and (mujoco.mj_id2name(padded_model, mujoco.mjtObj.mjOBJ_GEOM, gid) == '')]
        for (k, spec_idx) in enumerate(spec_indices):
            if k < len(unnamed_model_geoms):
                geom_id_to_spec_idx[unnamed_model_geoms[k]] = spec_idx
    compiled_variants = {}
    for (key, first_world) in unique_rows.items():
        for (geom_id, candidates) in geom_variants.items():
            mesh_id = dataid_table[first_world, geom_id]
            if mesh_id >= 0 and geom_id in geom_id_to_spec_idx:
                mesh_name = mujoco.mj_id2name(padded_model, mujoco.mjtObj.mjOBJ_MESH, mesh_id)
                geom = spec_geoms[geom_id_to_spec_idx[geom_id]]
                geom.meshname = mesh_name
        for (body_name, variants) in body_variants.items():
            body = next((b for b in spec.bodies if b.name == body_name))
            mesh_geoms = [g for g in body.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH]
            body_id = mujoco.mj_name2id(padded_model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            mesh_geom_ids = [gid for gid in range(padded_model.ngeom) if padded_model.geom_bodyid[gid] == body_id and padded_model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH]
            for (var_meshes, _) in variants:
                if len(mesh_geom_ids) > 0 and len(var_meshes) > 0:
                    if dataid_table[first_world, mesh_geom_ids[0]] == var_meshes[0]:
                        for (k, geom) in enumerate(mesh_geoms):
                            if k < len(var_meshes):
                                mesh_name = mujoco.mj_id2name(padded_model, mujoco.mjtObj.mjOBJ_MESH, var_meshes[k])
                                geom.meshname = mesh_name
                                geom.contype = 1
                                geom.conaffinity = 1
                            else:
                                geom.contype = 0
                                geom.conaffinity = 0
                                geom.mass = 0
                        break
        compiled_variants[key] = spec.compile()
    for (idx, g) in enumerate(spec_geoms):
        if idx in saved_geom_state:
            (meshname, contype, conaffinity, mass) = saved_geom_state[idx]
            g.meshname = meshname
            g.contype = contype
            g.conaffinity = conaffinity
            g.mass = mass
    ngeom = padded_model.ngeom
    nbody = padded_model.nbody
    geom_size = np.zeros((nworld, ngeom, 3), dtype=np.float32)
    geom_rbound = np.zeros((nworld, ngeom), dtype=np.float32)
    geom_aabb = np.zeros((nworld, ngeom, 2, 3), dtype=np.float32)
    geom_pos = np.zeros((nworld, ngeom, 3), dtype=np.float32)
    body_mass = np.zeros((nworld, nbody), dtype=np.float32)
    body_subtreemass = np.zeros((nworld, nbody), dtype=np.float32)
    body_inertia = np.zeros((nworld, nbody, 3), dtype=np.float32)
    body_invweight0 = np.zeros((nworld, nbody, 2), dtype=np.float32)
    body_ipos = np.zeros((nworld, nbody, 3), dtype=np.float32)
    body_iquat = np.zeros((nworld, nbody, 4), dtype=np.float32)
    for w in range(nworld):
        key = tuple(dataid_table[w])
        ref = compiled_variants[key]
        geom_size[w] = ref.geom_size
        geom_rbound[w] = ref.geom_rbound
        geom_aabb[w] = ref.geom_aabb.reshape(ngeom, 2, 3)
        geom_pos[w] = ref.geom_pos
        body_mass[w] = ref.body_mass
        body_subtreemass[w] = ref.body_subtreemass
        body_inertia[w] = ref.body_inertia
        body_invweight0[w] = ref.body_invweight0
        body_ipos[w] = ref.body_ipos
        body_iquat[w] = ref.body_iquat
    m.geom_size = ek.array(geom_size, dtype=ek.vec3, device=device())
    m.geom_rbound = ek.array(geom_rbound, dtype=float, device=device())
    m.geom_aabb = ek.array(geom_aabb, dtype=ek.vec3, device=device())
    m.geom_pos = ek.array(geom_pos, dtype=ek.vec3, device=device())
    m.body_mass = ek.array(body_mass, dtype=float, device=device())
    m.body_subtreemass = ek.array(body_subtreemass, dtype=float, device=device())
    m.body_inertia = ek.array(body_inertia, dtype=ek.vec3, device=device())
    m.body_invweight0 = ek.array(body_invweight0, dtype=ek.vec2, device=device())
    m.body_ipos = ek.array(body_ipos, dtype=ek.vec3, device=device())
    m.body_iquat = ek.array(body_iquat, dtype=ek.quat, device=device())

def per_world_mesh(spec: mujoco.MjSpec, nworld: int):
    """Per-world mesh randomization from custom/tuple annotations.

  Returns:
    Tuple of (Model, padded MjModel).
  """
    spec = spec.copy()
    model = spec.compile()
    if model.ntuple == 0:
        return (put_model(model, device=device()), model)
    body_names = {b.name for b in spec.bodies if b.name}
    padded = False
    for tuple_id in range(model.ntuple):
        tuple_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TUPLE, tuple_id)
        if tuple_name not in body_names:
            continue
        start = model.tuple_adr[tuple_id]
        size = model.tuple_size[tuple_id]
        max_geoms = 0
        max_variant_meshes = []
        for i in range(size):
            if model.tuple_objtype[start + i] != mujoco.mjtObj.mjOBJ_TUPLE:
                continue
            var_tuple_id = model.tuple_objid[start + i]
            var_start = model.tuple_adr[var_tuple_id]
            var_size = model.tuple_size[var_tuple_id]
            var_meshes = []
            for j in range(var_size):
                if model.tuple_objtype[var_start + j] == mujoco.mjtObj.mjOBJ_MESH:
                    var_meshes.append(model.tuple_objid[var_start + j])
            if len(var_meshes) > max_geoms:
                max_geoms = len(var_meshes)
                max_variant_meshes = var_meshes
        body = next((b for b in spec.bodies if b.name == tuple_name))
        current_mesh_geoms = [g for g in body.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH]
        if max_geoms > len(current_mesh_geoms):
            for k in range(len(current_mesh_geoms), max_geoms):
                mesh_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, max_variant_meshes[k])
                geom = body.add_geom()
                geom.type = mujoco.mjtGeom.mjGEOM_MESH
                geom.meshname = mesh_name
                geom.contype = 0
                geom.conaffinity = 0
            padded = True
    if padded:
        model = spec.compile()
    m = put_model(model, device=device())
    geom_names = {g.name for g in spec.geoms}
    body_names = {b.name for b in spec.bodies if b.name}
    ambiguous = geom_names & body_names
    geom_names = geom_names - ambiguous
    ngeom = model.ngeom
    base_dataid = model.geom_dataid.copy()
    dataid_table = np.tile(base_dataid, (nworld, 1))
    geom_variants = {}
    body_variants = {}
    for tuple_id in range(model.ntuple):
        tuple_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TUPLE, tuple_id)
        if tuple_name not in geom_names:
            continue
        start = model.tuple_adr[tuple_id]
        size = model.tuple_size[tuple_id]
        if any((model.tuple_objtype[start + i] == mujoco.mjtObj.mjOBJ_TUPLE for i in range(size))):
            continue
        candidates = []
        for i in range(size):
            if model.tuple_objtype[start + i] != mujoco.mjtObj.mjOBJ_MESH:
                continue
            mesh_id = model.tuple_objid[start + i]
            prm = model.tuple_objprm[start + i]
            candidates.append((mesh_id, prm))
        if not candidates:
            continue
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, tuple_name)
        geom_variants[geom_id] = candidates
        assignment = _allocate_worlds(candidates, nworld)
        for w in range(nworld):
            dataid_table[w, geom_id] = candidates[assignment[w]][0]
    for tuple_id in range(model.ntuple):
        tuple_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TUPLE, tuple_id)
        if tuple_name not in body_names:
            continue
        start = model.tuple_adr[tuple_id]
        size = model.tuple_size[tuple_id]
        variants = []
        for i in range(size):
            if model.tuple_objtype[start + i] != mujoco.mjtObj.mjOBJ_TUPLE:
                continue
            var_tuple_id = model.tuple_objid[start + i]
            prm = model.tuple_objprm[start + i]
            var_start = model.tuple_adr[var_tuple_id]
            var_size = model.tuple_size[var_tuple_id]
            var_meshes = []
            for j in range(var_size):
                if model.tuple_objtype[var_start + j] == mujoco.mjtObj.mjOBJ_MESH:
                    var_meshes.append(model.tuple_objid[var_start + j])
            variants.append((var_meshes, prm))
        if not variants:
            continue
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tuple_name)
        mesh_geom_ids = [gid for gid in range(ngeom) if model.geom_bodyid[gid] == body_id and model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH]
        body_variants[tuple_name] = variants
        prm_candidates = [(0, prm) for (_, prm) in variants]
        assignment = _allocate_worlds(prm_candidates, nworld)
        for w in range(nworld):
            variant_idx = assignment[w]
            var_meshes = variants[variant_idx][0]
            for (k, geom_id) in enumerate(mesh_geom_ids):
                if k < len(var_meshes):
                    dataid_table[w, geom_id] = var_meshes[k]
                else:
                    dataid_table[w, geom_id] = -1
    if not geom_variants and (not body_variants):
        return (m, model)
    m.geom_dataid = ek.array(dataid_table, dtype=int, device=device())
    _populate_dependent_fields(m, spec, model, dataid_table, nworld, geom_variants, body_variants)
    return (m, model)

def _assert_eq(a, b, name):
    tol = 0.0005
    err_msg = f'mismatch: {name}'
    np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)
_IO_TEST_MODELS = ('pendula.xml', 'collision_sdf/tactile.xml', 'flex/floppy.xml', 'actuation/tendon_force_limit.xml', 'hfield/hfield.xml')
_CAMERA_TEST_XML = '\n<mujoco>\n  <worldbody>\n    <light pos="0 0 3" dir="0 0 -1"/>\n    <camera name="cam1" pos="0 -3 2" xyaxes="1 0 0 0 0.6 0.8" resolution="64 64" output="rgb"/>\n    <camera name="cam2" pos="0 3 2" xyaxes="-1 0 0 0 0.6 0.8" resolution="32 32" output="depth"/>\n    <camera name="cam3" pos="3 0 2" xyaxes="0 1 0 -0.6 0 0.8" resolution="16 16" output="rgb depth"/>\n    <geom type="plane" size="5 5 0.1"/>\n    <geom type="sphere" size="0.5" pos="0 0 1"/>\n  </worldbody>\n</mujoco>\n'
_MESH_RANDOMIZE_XML = '\n<mujoco>\n  <asset>\n    <mesh name="cube_small" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>\n    <mesh name="cube_large" vertex="0 0 0  2 0 0  0 2 0  0 0 2"/>\n    <mesh name="object_A_0" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>\n    <mesh name="object_A_1" vertex="1 0 0  2 0 0  1 1 0  1 0 1"/>\n    <mesh name="object_A_2" vertex="0 1 0  1 1 0  0 2 0  0 1 1"/>\n    <mesh name="object_B_0" vertex="0 0 0  3 0 0  0 3 0  0 0 3"/>\n    <mesh name="object_B_1" vertex="3 0 0  6 0 0  3 3 0  3 0 3"/>\n  </asset>\n  <worldbody>\n    <body pos="0 0 2">\n      <freejoint/>\n      <geom name="cube" type="mesh" mesh="cube_small"/>\n    </body>\n    <body name="object" pos="0 0 1">\n      <freejoint/>\n      <geom name="object_col_0" type="mesh" mesh="object_B_0"/>\n      <geom name="object_col_1" type="mesh" mesh="object_B_1"/>\n    </body>\n  </worldbody>\n  <custom>\n    <tuple name="cube">\n      <element objtype="mesh" objname="cube_small" prm="0.5"/>\n      <element objtype="mesh" objname="cube_large" prm="0.5"/>\n    </tuple>\n    <tuple name="object_A">\n      <element objtype="mesh" objname="object_A_0" prm="0"/>\n      <element objtype="mesh" objname="object_A_1" prm="0"/>\n      <element objtype="mesh" objname="object_A_2" prm="0"/>\n    </tuple>\n    <tuple name="object_B">\n      <element objtype="mesh" objname="object_B_0" prm="0"/>\n      <element objtype="mesh" objname="object_B_1" prm="0"/>\n    </tuple>\n    <tuple name="object">\n      <element objtype="tuple" objname="object_A" prm="0.6"/>\n      <element objtype="tuple" objname="object_B" prm="0.4"/>\n    </tuple>\n  </custom>\n</mujoco>\n'

class IOTest(parameterized.TestCase):

    def test_make_put_data(self):
        """Tests that make_data and put_data are producing the same shapes for all arrays."""
        (mjm, _, _, d) = test_data.fixture('pendula.xml')
        md = mjw.make_data(mjm, device=device())
        self.assertEqual(len(d.__dict__), len(md.__dict__))
        for (attr, val) in md.__dict__.items():
            if isinstance(val, ek.EkArray):
                self.assertEqual(val.shape, getattr(d, attr).shape, f'{attr} shape mismatch')

    @parameterized.parameters(*_IO_TEST_MODELS)
    def test_put_data_sizes(self, xml):
        EXPECTED_SIZES = {'pendula.xml': (48, 64), 'collision_sdf/tactile.xml': (64, 256), 'flex/floppy.xml': (256, 512), 'actuation/tendon_force_limit.xml': (48, 64), 'actuation/tendon_force_limit.xml': (48, 64), 'hfield/hfield.xml': (96, 384)}
        (_, _, _, d) = test_data.fixture(xml)
        (nconmax_expected, njmax_expected) = EXPECTED_SIZES[xml]
        self.assertEqual(d.naconmax, nconmax_expected)
        self.assertEqual(d.njmax, njmax_expected)

    def test_get_data_into_m(self):
        mjm = mujoco.MjModel.from_xml_string('\n      <mujoco>\n        <worldbody>\n          <body pos="0 0 0" >\n            <geom type="box" pos="0 0 0" size=".5 .5 .5" />\n            <joint type="hinge" />\n          </body>\n          <body pos="0 0 0.1">\n            <geom type="sphere" size="0.5"/>\n            <freejoint/>\n          </body>\n        </worldbody>\n      </mujoco>\n    ')
        mjd = mujoco.MjData(mjm)
        mujoco.mj_forward(mjm, mjd)
        mjd_ref = mujoco.MjData(mjm)
        mujoco.mj_forward(mjm, mjd_ref)
        m = mjw.put_model(mjm, device=device())
        d = mjw.put_data(mjm, mjd, device=device())
        mjd.M.fill(-123)
        mjw.get_data_into(mjd, mjm, d)
        np.testing.assert_allclose(mjd.qLD, mjd_ref.qLD)
        np.testing.assert_allclose(mjd.M, mjd_ref.M)

    @parameterized.named_parameters(dict(testcase_name='nworld=1', nworld=1, world_id=0), dict(testcase_name='nworld=2_world_id=1', nworld=2, world_id=1))
    def test_get_data_into(self, nworld, world_id):
        (mjm, mjd, _, d) = test_data.fixture('humanoid/humanoid.xml', keyframe=0, nworld=nworld)
        mujoco.mj_resetDataKeyframe(mjm, mjd, 2)
        array_fill(d.time, 0.12345)
        mjw.get_data_into(mjd, mjm, d, world_id=world_id)
        self.assertEqual(mjd.ncon, 8)
        self.assertEqual(mjd.nefc, 32)
        self.assertEqual(d.solver_niter.numpy()[world_id], mjd.solver_niter[0])
        self.assertEqual(d.nacon.numpy()[0], mjd.ncon * nworld)
        self.assertEqual(d.ne.numpy()[world_id], mjd.ne)
        self.assertEqual(d.nf.numpy()[world_id], mjd.nf)
        self.assertEqual(d.nl.numpy()[world_id], mjd.nl)
        self.assertEqual(d.nisland.numpy()[world_id], mjd.nisland)
        _assert_eq(d.time.numpy()[world_id], mjd.time, 'time')
        for field in ['energy', 'qpos', 'qvel', 'act', 'qacc_warmstart', 'ctrl', 'qfrc_applied', 'xfrc_applied', 'eq_active', 'mocap_pos', 'mocap_quat', 'qacc', 'act_dot', 'xpos', 'xquat', 'xmat', 'xipos', 'ximat', 'xanchor', 'xaxis', 'geom_xpos', 'geom_xmat', 'site_xpos', 'site_xmat', 'cam_xpos', 'cam_xmat', 'light_xpos', 'light_xdir', 'subtree_com', 'cdof', 'cinert', 'flexvert_xpos', 'flexedge_length', 'flexedge_velocity', 'actuator_length', 'crb', 'ten_velocity', 'actuator_velocity', 'cvel', 'cdof_dot', 'qfrc_bias', 'qfrc_spring', 'qfrc_damper', 'qfrc_gravcomp', 'qfrc_fluid', 'qfrc_passive', 'subtree_linvel', 'subtree_angmom', 'actuator_force', 'qfrc_actuator', 'qfrc_smooth', 'qacc_smooth', 'qfrc_constraint', 'qfrc_inverse', 'cacc', 'cfrc_int', 'cfrc_ext', 'ten_length', 'ten_J', 'ten_wrapadr', 'ten_wrapnum', 'wrap_obj', 'wrap_xpos', 'sensordata']:
            _assert_eq(getattr(d, field).numpy()[world_id].reshape(-1), getattr(mjd, field).reshape(-1), field)
        actuator_moment_dense = np.zeros((mjm.nu, mjm.nv))
        mujoco.mju_sparse2dense(actuator_moment_dense, mjd.actuator_moment, mjd.moment_rownnz, mjd.moment_rowadr, mjd.moment_colind)
        wp_actuator_moment = np.zeros((mjm.nu, mjm.nv))
        mujoco.mju_sparse2dense(wp_actuator_moment, d.actuator_moment.numpy()[world_id], d.moment_rownnz.numpy()[world_id], d.moment_rowadr.numpy()[world_id], d.moment_colind.numpy()[world_id])
        _assert_eq(wp_actuator_moment.reshape(-1), actuator_moment_dense.reshape(-1), 'actuator_moment')
        ncon = int(d.nacon.numpy()[0] / nworld)
        for field in ['dist', 'pos', 'frame', 'includemargin', 'friction', 'solref', 'solreffriction', 'solimp', 'dim', 'geom']:
            _assert_eq(getattr(d.contact, field).numpy()[world_id * ncon:world_id * ncon + ncon].reshape(-1), getattr(mjd.contact, field).reshape(-1), field)
        nefc = d.nefc.numpy()[world_id]
        for field in ['type', 'id', 'pos', 'margin', 'D', 'vel', 'aref', 'frictionloss', 'state', 'force']:
            _assert_eq(getattr(d.efc, field).numpy()[world_id, :nefc].reshape(-1), getattr(mjd, 'efc_' + field).reshape(-1), field)

    @parameterized.product(xml=_IO_TEST_MODELS, cone=list(ConeType), integrator=list(IntegratorType))
    def test_get_data_into_io_test_models(self, xml, cone, integrator):
        """Tests get_data_into for field coverage across diverse model types."""
        (mjm, _, m, d) = test_data.fixture(xml, nworld=2, overrides={'opt.cone': cone, 'opt.integrator': integrator})
        mjw.step(m, d)
        for world_id in range(2):
            mjd = mujoco.MjData(mjm)
            mjw.get_data_into(mjd, mjm, d, world_id=world_id)
            for field in ['qpos', 'qvel', 'qacc', 'ctrl', 'act', 'flexvert_xpos', 'flexedge_length', 'flexedge_velocity', 'ten_length', 'ten_velocity', 'actuator_length', 'actuator_velocity', 'actuator_force', 'xpos', 'xquat', 'geom_xpos', 'tree_island']:
                if field == 'tree_island' and d.nisland.numpy()[0] == 0:
                    continue
                if getattr(mjd, field).size > 0:
                    _assert_eq(getattr(mjd, field).reshape(-1), getattr(d, field).numpy()[world_id].reshape(-1), f'{field} (model: {xml}, world: {world_id})')
            if xml == 'flex/floppy.xml':
                _assert_eq(mjd.flexedge_J.reshape(-1), d.flexedge_J.numpy()[world_id].reshape(-1), f'flexedge_J (world: {world_id})')

    def test_ellipsoid_fluid_model(self):
        mjm = mujoco.MjModel.from_xml_string('\n    <mujoco>\n      <option density="1.1" viscosity="0.05"/>\n      <worldbody>\n        <body>\n          <geom type="sphere" size=".15" fluidshape="ellipsoid"/>\n          <freejoint/>\n        </body>\n      </worldbody>\n    </mujoco>\n    ')
        m = mjw.put_model(mjm, device=device())
        np.testing.assert_allclose(m.geom_fluid.numpy(), mjm.geom_fluid)
        self.assertTrue(m.has_fluid)
        body_has = m.body_fluid_ellipsoid.numpy()
        self.assertTrue(body_has[mjm.geom_bodyid[0]])
        self.assertFalse(body_has[0])

    def test_jacobian_auto(self):
        mjm = mujoco.MjModel.from_xml_string('\n      <mujoco>\n        <option jacobian="auto"/>\n        <worldbody>\n          <replicate count="11">\n          <body>\n            <geom type="sphere" size=".1"/>\n            <freejoint/>\n            </body>\n          </replicate>\n        </worldbody>\n      </mujoco>\n    ')
        mjw.put_model(mjm, device=device())

    def test_put_data_qLD(self):
        mjm = mujoco.MjModel.from_xml_string('\n    <mujoco>\n      <worldbody>\n        <body>\n          <geom type="sphere" size="1"/>\n          <joint type="hinge"/>\n        </body>\n      </worldbody>\n    </mujoco>\n    ')
        mjd = mujoco.MjData(mjm)
        d = mjw.put_data(mjm, mjd, device=device())
        self.assertTrue((d.qLD.numpy() == 0.0).all())
        mujoco.mj_forward(mjm, mjd)
        mjd.M[:] = 0.0
        d = mjw.put_data(mjm, mjd, device=device())
        self.assertTrue((d.qLD.numpy() == 0.0).all())
        mujoco.mj_forward(mjm, mjd)
        mjd.qLD[:] = 0.0
        mjd.M[:] = 0.0
        d = mjw.put_data(mjm, mjd, device=device())
        self.assertTrue((d.qLD.numpy() == 0.0).all())

    def test_static_geom_collision_with_put_data(self):
        """Test that static geoms (ground plane) work correctly with put_data."""
        mjm = mujoco.MjModel.from_xml_string('\n      <mujoco>\n        <option timestep="0.02"/>\n        <worldbody>\n          <geom name="ground" type="plane" pos="0 0 0" size="0 0 1"/>\n          <body name="box" pos="0 0 0.6">\n            <freejoint/>\n            <geom name="box" type="box" size="0.5 0.5 0.5"/>\n          </body>\n        </worldbody>\n      </mujoco>\n    ')
        mjd = mujoco.MjData(mjm)
        m = mjw.put_model(mjm, device=device())
        d = mjw.put_data(mjm, mjd, nconmax=16, njmax=16, device=device())
        for _ in range(30):
            mjw.step(m, d)
        box_z = d.xpos.numpy()[0, 1, 2]
        self.assertGreater(box_z, 0.4, msg=f'Box fell through ground plane (z={box_z}, should be > 0.4)')

    def test_make_data_nccdmax_exceeds_nconmax(self):
        mjm = mujoco.MjModel.from_xml_string('<mujoco/>')
        with self.assertRaises(ValueError, msg='nccdmax.*nconmax'):
            mjw.make_data(mjm, nconmax=16, nccdmax=17, device=device())

    def test_make_data_naccdmax_exceeds_naconmax(self):
        mjm = mujoco.MjModel.from_xml_string('<mujoco/>')
        with self.assertRaises(ValueError, msg='naccdmax.*naconmax'):
            mjw.make_data(mjm, nconmax=16, naconmax=16, naccdmax=17, device=device())

    def test_make_data_naccdmax_default(self):
        mjm = mujoco.MjModel.from_xml_string('<mujoco/>')
        data = mjw.make_data(mjm, naconmax=5, njmax=3, naccdmax=None, device=device())
        self.assertEqual(data.naccdmax, 5, 'naccdmax=None should default to naconmax')

    def test_put_data_naccdmax_default(self):
        mjm = mujoco.MjModel.from_xml_string('<mujoco/>')
        mjd = mujoco.MjData(mjm)
        data = mjw.put_data(mjm, mjd, naconmax=5, njmax=3, naccdmax=None, device=device())
        self.assertEqual(data.naccdmax, 5, 'naccdmax=None should default to naconmax')

    def test_make_data_naccdmax_from_nccdmax(self):
        mjm = mujoco.MjModel.from_xml_string('<mujoco/>')
        data = mjw.make_data(mjm, nconmax=5, nccdmax=3, device=device())
        self.assertEqual(data.naccdmax, 3, 'naccdmax from nccdmax')

    def test_put_data_naccdmax_from_nccdmax(self):
        mjm = mujoco.MjModel.from_xml_string('<mujoco/>')
        mjd = mujoco.MjData(mjm)
        data = mjw.put_data(mjm, mjd, nconmax=5, nccdmax=3, device=device())
        self.assertEqual(data.naccdmax, 3, 'naccdmax from nccdmax')

    def test_make_data_naccdmax_from_nccdmax_nworld(self):
        mjm = mujoco.MjModel.from_xml_string('<mujoco/>')
        data = mjw.make_data(mjm, nworld=3, nconmax=7, nccdmax=5, device=device())
        self.assertEqual(data.naccdmax, 15, 'naccdmax from nccdmax and nworld')

    def test_put_data_nccdmax_exceeds_nconmax(self):
        mjm = mujoco.MjModel.from_xml_string('<mujoco/>')
        mjd = mujoco.MjData(mjm)
        with self.assertRaises(ValueError, msg='nccdmax.*nconmax'):
            mjw.put_data(mjm, mjd, nconmax=16, nccdmax=17, device=device())

    def test_put_data_naccdmax_exceeds_naconmax(self):
        mjm = mujoco.MjModel.from_xml_string('<mujoco/>')
        mjd = mujoco.MjData(mjm)
        with self.assertRaises(ValueError, msg='naccdmax.*naconmax'):
            mjw.put_data(mjm, mjd, nconmax=16, naconmax=16, naccdmax=17, device=device())

    def test_noslip_solver(self):
        with self.assertRaises(NotImplementedError):
            test_data.fixture(xml='\n      <mujoco>\n        <option noslip_iterations="1"/>\n      </mujoco>\n      ')

    @parameterized.parameters(*_IO_TEST_MODELS)
    def test_reset_data(self, xml):
        reset_datafield = ['ne', 'nf', 'nl', 'nefc', 'time', 'energy', 'qpos', 'qvel', 'act', 'ctrl', 'eq_active', 'qfrc_applied', 'xfrc_applied', 'qacc', 'qacc_warmstart', 'act_dot', 'sensordata', 'mocap_pos', 'mocap_quat', 'M', 'tree_asleep', 'tree_awake', 'body_awake', 'body_awake_ind', 'dof_awake_ind', 'ntree_awake', 'nbody_awake', 'nv_awake']
        (mjm, mjd, m, d) = test_data.fixture(xml)
        naconmax = d.naconmax
        for arr in reset_datafield:
            attr = getattr(d, arr)
            if attr.dtype == float:
                array_fill(attr, float('nan'))
            else:
                array_fill(attr, -1)
        for arr in d.contact.__dataclass_fields__:
            attr = getattr(d.contact, arr)
            if attr.dtype == float:
                array_fill(attr, float('nan'))
            else:
                array_fill(attr, -1)
        mujoco.mj_resetData(mjm, mjd)
        ek.copy(d.nacon, ek.array([naconmax], dtype=int, device=device()))
        mjw.reset_data(m, d)
        for arr in reset_datafield:
            d_arr = getattr(d, arr).numpy()
            for i in range(d_arr.shape[0]):
                di_arr = d_arr[i]
                if arr == 'M':
                    di_arr = di_arr.reshape(-1)[:mjd.M.size]
                _assert_eq(di_arr, getattr(mjd, arr), arr)
        _assert_eq(d.nacon.numpy(), 0, 'nacon')
        for arr in d.contact.__dataclass_fields__:
            if arr == 'efc_address':
                _assert_eq(getattr(d.contact, arr).numpy(), -1, arr)
            else:
                _assert_eq(getattr(d.contact, arr).numpy(), 0.0, arr)

    def test_reset_data_world(self):
        """Tests per-world reset."""
        _MJCF = '\n    <mujoco>\n      <worldbody>\n        <body>\n          <geom type="sphere" size="1"/>\n          <joint type="slide"/>\n        </body>\n      </worldbody>\n    </mujoco>\n    '
        mjm = mujoco.MjModel.from_xml_string(_MJCF)
        m = mjw.put_model(mjm, device=device())
        d = mjw.make_data(mjm, nworld=2, device=device())
        qvel = ek.array(np.array([[1.0], [2.0]]), dtype=float, device=device())
        ek.copy(d.qvel, qvel)
        mjw.reset_data(m, d)
        _assert_eq(d.qvel.numpy()[0], 0.0, 'qvel[0]')
        _assert_eq(d.qvel.numpy()[1], 0.0, 'qvel[1]')
        ek.copy(d.qvel, qvel)
        reset10 = ek.array(np.array([True, False]), dtype=bool, device=device())
        mjw.reset_data(m, d, reset=reset10)
        _assert_eq(d.qvel.numpy()[0], 0.0, 'qvel[0]')
        _assert_eq(d.qvel.numpy()[1], 2.0, 'qvel[1]')
        ek.copy(d.qvel, qvel)
        reset00 = ek.array(np.array([False, False], dtype=bool), device=device())
        mjw.reset_data(m, d, reset=reset00)
        _assert_eq(d.qvel.numpy()[0], 1.0, 'qvel[0]')
        _assert_eq(d.qvel.numpy()[1], 2.0, 'qvel[1]')

    def test_sdf(self):
        """Tests that an SDF can be loaded."""
        (mjm, mjd, m, d) = test_data.fixture('collision_sdf/cow.xml')
        self.assertIsInstance(m.oct_aabb, ek.EkArray)
        self.assertEqual(m.oct_aabb.dtype, ek.vec3)
        self.assertEqual(len(m.oct_aabb.shape), 2)
        if m.oct_aabb.size > 0:
            self.assertEqual(m.oct_aabb.shape[1], 2)

    def test_implicit_integrator_fluid_model(self):
        """Tests for implicit integrator with fluid model."""
        with self.assertRaises(NotImplementedError):
            test_data.fixture(xml='\n        <mujoco>\n          <option viscosity="1" density="1" integrator="implicitfast"/>\n          <worldbody>\n            <body>\n              <geom type="sphere" size=".1"/>\n              <freejoint/>\n            </body>\n          </worldbody>\n        </mujoco>\n        ')

    def test_plugin(self):
        with self.assertRaises(NotImplementedError):
            test_data.fixture(xml='\n      <mujoco>\n        <extension>\n          <plugin plugin="mujoco.pid"/>\n          <plugin plugin="mujoco.sensor.touch_grid"/>\n          <plugin plugin="mujoco.elasticity.cable"/>\n        </extension>\n        <worldbody>\n          <geom type="plane" size="10 10 .001"/>\n          <body>\n            <joint name="joint" type="slide"/>\n            <geom type="sphere" size=".1"/>\n            <site name="site"/>\n          </body>\n          <composite type="cable" curve="s" count="41 1 1" size="1" offset="-.3 0 .6" initial="none">\n            <plugin plugin="mujoco.elasticity.cable">\n              <config key="twist" value="1e7"/>\n              <config key="bend" value="4e6"/>\n              <config key="vmax" value="0.05"/>\n            </plugin>\n            <joint kind="main" damping=".015"/>\n            <geom type="capsule" size=".005" rgba=".8 .2 .1 .1" condim="1"/>\n          </composite>\n        </worldbody>\n        <actuator>\n          <plugin plugin="mujoco.pid" joint="joint"/>\n        </actuator>\n        <sensor>\n          <plugin plugin="mujoco.sensor.touch_grid" objtype="site" objname="site">\n            <config key="size" value="7 7"/>\n            <config key="fov" value="45 45"/>\n            <config key="gamma" value="0"/>\n            <config key="nchannel" value="3"/>\n          </plugin>\n        </sensor>\n      </mujoco>\n      ')

    def test_contact_sensor_maxmatch(self):
        (_, _, m, _) = test_data.fixture(xml='\n    <mujoco>\n    </mujoco>\n    ')
        self.assertEqual(m.opt.contact_sensor_maxmatch, 64)
        (_, _, m, _) = test_data.fixture(xml='\n    <mujoco>\n      <custom>\n        <numeric data="5" name="contact_sensor_maxmatch"/>\n      </custom>\n    </mujoco>\n    ')
        self.assertEqual(m.opt.contact_sensor_maxmatch, 5)

    def test_set_const_qpos0_modification(self):
        """Test set_const recomputes fields after qpos0 modification."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <body name="link1">\n          <joint name="j1" type="hinge" axis="0 0 1"/>\n          <geom name="g1" type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>\n          <site name="s1" pos="0.1 0 0"/>\n          <body name="link2" pos="0.5 0 0">\n            <joint name="j2" type="hinge" axis="0 0 1"/>\n            <geom name="g2" type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>\n            <site name="s2" pos="0.4 0 0"/>\n          </body>\n        </body>\n      </worldbody>\n      <tendon>\n        <spatial name="tendon1">\n          <site site="s1"/>\n          <site site="s2"/>\n        </spatial>\n      </tendon>\n    </mujoco>\n    ')
        mjm.qpos0[:] = [0.3, 0.5]
        m.qpos0.numpy()[0, :] = [0.3, 0.5]
        mujoco.mj_setConst(mjm, mjd)
        mjw.set_const(m, d)
        _assert_eq(m.dof_invweight0.numpy()[0], mjm.dof_invweight0, 'dof_invweight0')
        _assert_eq(m.tendon_invweight0.numpy()[0], mjm.tendon_invweight0, 'tendon_invweight0')
        _assert_eq(m.tendon_length0.numpy()[0], mjm.tendon_length0, 'tendon_length0')

    def test_set_const_body_mass_modification(self):
        """Test set_const recomputes fields after body_mass modification."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <body name="link1">\n          <joint name="j1" type="hinge" axis="0 0 1"/>\n          <geom name="g1" type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>\n          <body name="link2" pos="0.5 0 0">\n            <joint name="j2" type="hinge" axis="0 0 1"/>\n            <geom name="g2" type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>\n          </body>\n        </body>\n      </worldbody>\n      <actuator>\n        <motor name="motor1" joint="j1" gear="1"/>\n        <motor name="motor2" joint="j2" gear="1"/>\n      </actuator>\n    </mujoco>\n    ')
        new_mass = 3.0
        mjm.body_mass[1] = new_mass
        body_mass_np = m.body_mass.numpy()
        body_mass_np[0, 1] = new_mass
        ek.copy(m.body_mass, ek.array(body_mass_np, dtype=m.body_mass.dtype, device=device()))
        mujoco.mj_setConst(mjm, mjd)
        mjw.set_const(m, d)
        _assert_eq(m.dof_invweight0.numpy()[0], mjm.dof_invweight0, 'dof_invweight0')
        _assert_eq(m.body_subtreemass.numpy()[0], mjm.body_subtreemass, 'body_subtreemass')
        _assert_eq(m.actuator_acc0.numpy()[0], mjm.actuator_acc0, 'actuator_acc0')
        _assert_eq(m.body_invweight0.numpy()[0, 1, 0], mjm.body_invweight0[1, 0], 'body_invweight0')

    @parameterized.named_parameters(dict(testcase_name='dense', jacobian='dense'), dict(testcase_name='sparse', jacobian='sparse'))
    def test_set_const_meaninertia(self, jacobian):
        """Test meaninertia computation matches MuJoCo after qpos0/mass changes."""
        (mjm, mjd, m, d) = test_data.fixture(xml=f'\n    <mujoco>\n      <option jacobian="{jacobian}"/>\n      <worldbody>\n        <body name="link1">\n          <joint name="j1" type="hinge" axis="0 0 1"/>\n          <geom name="g1" type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>\n          <body name="link2" pos="0.5 0 0">\n            <joint name="j2" type="hinge" axis="0 0 1"/>\n            <geom name="g2" type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>\n          </body>\n        </body>\n      </worldbody>\n    </mujoco>\n    ')
        _assert_eq(m.stat.meaninertia.numpy()[0], mjm.stat.meaninertia, 'meaninertia initial')
        new_qpos0 = np.array([0.5, 0.3])
        mjm.qpos0[:] = new_qpos0
        qpos0_np = m.qpos0.numpy()
        qpos0_np[0, :] = new_qpos0
        ek.copy(m.qpos0, ek.array(qpos0_np, dtype=m.qpos0.dtype, device=device()))
        mujoco.mj_setConst(mjm, mjd)
        mjw.set_const(m, d)
        _assert_eq(m.stat.meaninertia.numpy()[0], mjm.stat.meaninertia, 'meaninertia after qpos0 change')
        new_mass = 3.0
        mjm.body_mass[1] = new_mass
        body_mass_np = m.body_mass.numpy()
        body_mass_np[0, 1] = new_mass
        ek.copy(m.body_mass, ek.array(body_mass_np, dtype=m.body_mass.dtype, device=device()))
        mujoco.mj_setConst(mjm, mjd)
        mjw.set_const(m, d)
        _assert_eq(m.stat.meaninertia.numpy()[0], mjm.stat.meaninertia, 'meaninertia after mass change')

    def test_set_const_freejoint(self):
        """Test set_const with freejoint (6 DOFs with special averaging)."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <body name="floating" pos="0 0 1">\n          <freejoint/>\n          <geom name="box" type="box" size="0.1 0.2 0.3" mass="2.0"/>\n        </body>\n      </worldbody>\n    </mujoco>\n    ')
        new_mass = 5.0
        mjm.body_mass[1] = new_mass
        body_mass_np = m.body_mass.numpy()
        body_mass_np[0, 1] = new_mass
        ek.copy(m.body_mass, ek.array(body_mass_np, dtype=m.body_mass.dtype, device=device()))
        mujoco.mj_setConst(mjm, mjd)
        mjw.set_const(m, d)
        _assert_eq(m.dof_invweight0.numpy()[0], mjm.dof_invweight0, 'dof_invweight0')
        _assert_eq(m.body_invweight0.numpy()[0, 1], mjm.body_invweight0[1], 'body_invweight0')

    def test_set_const_balljoint(self):
        """Test set_const with ball joint (3 DOFs with averaging)."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <body name="arm">\n          <joint name="ball" type="ball"/>\n          <geom name="box" type="box" size="0.1 0.2 0.3" mass="2.0"/>\n        </body>\n      </worldbody>\n    </mujoco>\n    ')
        new_inertia = np.array([0.1, 0.2, 0.3])
        mjm.body_inertia[1] = new_inertia
        body_inertia_np = m.body_inertia.numpy()
        body_inertia_np[0, 1] = new_inertia
        ek.copy(m.body_inertia, ek.array(body_inertia_np, dtype=m.body_inertia.dtype, device=device()))
        mujoco.mj_setConst(mjm, mjd)
        mjw.set_const(m, d)
        _assert_eq(m.dof_invweight0.numpy()[0], mjm.dof_invweight0, 'dof_invweight0')

    def test_set_const_static_body(self):
        """Test set_const with static body (welded to world)."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <body name="static_body" pos="1 0 0">\n          <geom name="static_geom" type="box" size="0.1 0.1 0.1" mass="1.0"/>\n        </body>\n        <body name="dynamic_body">\n          <joint name="slide" type="slide" axis="1 0 0"/>\n          <geom name="dynamic_geom" type="sphere" size="0.1" mass="2.0"/>\n        </body>\n      </worldbody>\n    </mujoco>\n    ')
        mujoco.mj_setConst(mjm, mjd)
        mjw.set_const(m, d)
        _assert_eq(m.body_invweight0.numpy()[0, 1], [0.0, 0.0], 'body_invweight0')
        self.assertGreater(m.body_invweight0.numpy()[0, 2, 0], 0.0)
        _assert_eq(m.dof_invweight0.numpy()[0], mjm.dof_invweight0, 'dof_invweight0')

    def test_set_const_preserves_qpos(self):
        """Test that qpos is restored after set_const."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <body name="mass">\n          <joint name="slide" type="slide" axis="1 0 0"/>\n          <geom name="mass_geom" type="sphere" size="0.1" mass="1.0"/>\n        </body>\n      </worldbody>\n    </mujoco>\n    ')
        mjd.qpos[0] = 0.5
        mujoco.mj_forward(mjm, mjd)
        d.qpos.numpy()[0, 0] = 0.5
        qpos_before = d.qpos.numpy().copy()
        mjw.set_const(m, d)
        _assert_eq(d.qpos.numpy(), qpos_before, 'qpos')

    @parameterized.parameters('<worldbody><geom type="sphere" size=".1" condim="3" friction="0 0.1 0.1"/></worldbody>', '<worldbody><geom type="sphere" size=".1" condim="4" friction="1 0 0.1"/></worldbody>', '<worldbody><geom type="sphere" size=".1" condim="6" friction="1 1 0"/></worldbody>', '\n      <worldbody>\n        <geom name="g1" type="sphere" size=".1"/>\n        <geom name="g2" type="sphere" size=".1" pos="0.5 0 0"/>\n      </worldbody>\n      <contact>\n        <pair geom1="g1" geom2="g2" condim="3" friction="0 1 1 1 1"/>\n      </contact>\n    ', '\n      <worldbody>\n        <geom name="g1" type="sphere" size=".1"/>\n        <geom name="g2" type="sphere" size=".1" pos="0.5 0 0"/>\n      </worldbody>\n      <contact>\n        <pair geom1="g1" geom2="g2" condim="4" friction="1 0 0 1 1"/>\n      </contact>\n    ', '\n      <worldbody>\n        <geom name="g1" type="sphere" size=".1"/>\n        <geom name="g2" type="sphere" size=".1" pos="0.5 0 0"/>\n      </worldbody>\n      <contact>\n        <pair geom1="g1" geom2="g2" condim="6" friction="1 1 1 0 0"/>\n      </contact>\n    ')
    def test_small_friction_warning(self, xml):
        """Tests that a warning is raised for small friction values."""
        with self.assertWarns(UserWarning):
            mjw.put_model(mujoco.MjModel.from_xml_string(f'<mujoco>{xml}</mujoco>'), device=device())

    @parameterized.product(active=['true', 'false'], make_data=[True, False])
    def test_eq_active(self, active, make_data):
        (mjm, mjd, m, d) = test_data.fixture(xml=f'\n    <mujoco>\n      <worldbody>\n        <body name="body1">\n          <joint/>\n          <geom size=".1"/>\n        </body>\n        <body name="body2">\n          <joint/>\n          <geom size=".1"/>\n        </body>\n      </worldbody>\n      <equality>\n        <weld body1="body1" body2="body2" active="{active}"/>\n      </equality>\n    </mujoco>\n    ')
        if make_data:
            d = mjw.make_data(mjm, device=device())
        _assert_eq(d.eq_active.numpy()[0], mjd.eq_active, 'eq_active')

    def test_tree_structure_fields(self):
        """Tests that tree structure fields match between types.Model and mjModel."""
        (mjm, _, m, _) = test_data.fixture('pendula.xml')
        for field in ['ntree', 'tree_dofadr', 'tree_dofnum', 'tree_bodynum', 'body_treeid', 'dof_treeid']:
            m_val = getattr(m, field)
            mjm_val = getattr(mjm, field)
            if isinstance(m_val, ek.EkArray):
                m_val = m_val.numpy()
            np.testing.assert_array_equal(m_val, mjm_val, err_msg=f'mismatch: {field}')

    def test_model_batched_fields(self):
        """Test Model batched fields."""
        nworld = 2
        (mjm, _, m, d) = test_data.fixture('humanoid/humanoid.xml', keyframe=0, nworld=nworld)
        for f in dataclasses.fields(m):
            if not hasattr(mjm, f.name):
                continue
            if isinstance(f.type, ek.EkArray) or type(f.type).__name__ == '_ArrayAnnotation':
                arr = getattr(m, f.name)
                mj_arr = getattr(mjm, f.name)
                if 0 in mj_arr.shape + arr.shape:
                    continue
                if hasattr(arr, '_is_batched') and arr._is_batched:
                    assert arr.shape[0] == 1
                    if f.name in 'cam_mat0':
                        mj_arr = mj_arr.reshape((-1, 3, 3))
                    setattr(m, f.name, ek.array(np.tile(mj_arr, (nworld,) + arr.shape[1:]), dtype=f.type.dtype, device=device()))
        mjw.forward(m, d)
        mjw.reset_data(m, d)
        mjw.forward(m, d)

    def test_put_model_batch_sizes(self):
        """Test put_model can allocate selected batched Model fields per world."""
        mjm = mujoco.MjModel.from_xml_string('''
      <mujoco>
        <asset>
          <texture name="red" type="2d" builtin="flat" width="4" height="4" rgb1="1 0 0" rgb2="1 0 0"/>
          <texture name="green" type="2d" builtin="flat" width="4" height="4" rgb1="0 1 0" rgb2="0 1 0"/>
          <material name="mat" texture="red" rgba="0.5 0.6 0.7 1"/>
        </asset>
        <worldbody>
          <geom type="sphere" size="0.1" material="mat"/>
        </worldbody>
      </mujoco>
      ''')

        m_default = mjw.put_model(mjm, device=device())
        m = mjw.put_model(mjm, batch_sizes={'mat_texid': 3, 'geom_size': 2, 'mat_rgba': 4}, device=device())

        nrole = int(mujoco.mjtTextureRole.mjNTEXROLE)
        self.assertEqual(tuple(m.mat_texid.shape), (3, mjm.nmat, nrole))
        self.assertEqual(tuple(m.geom_size.shape), (2, mjm.ngeom))
        self.assertEqual(tuple(m.mat_rgba.shape), (4, mjm.nmat))
        self.assertGreater(m.mat_texid.strides[0], 0)
        self.assertGreater(m.geom_size.strides[0], 0)
        self.assertGreater(m.mat_rgba.strides[0], 0)

        np.testing.assert_array_equal(m.mat_texid.numpy(), np.repeat(m_default.mat_texid.numpy(), 3, axis=0))
        np.testing.assert_allclose(m.geom_size.numpy(), np.repeat(m_default.geom_size.numpy(), 2, axis=0))
        np.testing.assert_allclose(m.mat_rgba.numpy(), np.repeat(m_default.mat_rgba.numpy(), 4, axis=0))

        self.assertEqual(m.geom_pos.shape[0], 1)
        self.assertEqual(m.geom_pos.strides[0], 0)

        red_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_TEXTURE, 'red')
        green_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_TEXTURE, 'green')
        mat_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_MATERIAL, 'mat')
        rgb_role = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)

        mat_texid = m.mat_texid.numpy()
        mat_texid[:, mat_id, rgb_role] = [red_id, green_id, red_id]
        array_assign(m.mat_texid, mat_texid)
        np.testing.assert_array_equal(m.mat_texid.numpy()[:, mat_id, rgb_role], [red_id, green_id, red_id])

    def test_put_model_batch_sizes_errors(self):
        """Test invalid put_model batch_sizes requests are rejected."""
        mjm = mujoco.MjModel.from_xml_string('''
      <mujoco>
        <worldbody>
          <geom type="sphere" size="0.1"/>
        </worldbody>
      </mujoco>
      ''')

        with self.assertRaisesRegex(ValueError, 'not a batched array field'):
            mjw.put_model(mjm, batch_sizes={'missing': 2}, device=device())
        with self.assertRaisesRegex(ValueError, 'not a batched array field'):
            mjw.put_model(mjm, batch_sizes={'nmat': 2}, device=device())
        with self.assertRaisesRegex(ValueError, 'not a batched array field'):
            mjw.put_model(mjm, batch_sizes={'geom_type': 2}, device=device())
        with self.assertRaisesRegex(ValueError, 'must be positive'):
            mjw.put_model(mjm, batch_sizes={'mat_texid': 0}, device=device())

    def test_set_fixed_body_subtreemass(self):
        """Test body_subtreemass accumulation for multi-level tree."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <body name="root">\n          <joint name="j1" type="hinge" axis="0 0 1"/>\n          <geom name="g1" type="sphere" size="0.1" mass="1.0"/>\n          <body name="child1" pos="0.5 0 0">\n            <joint name="j2" type="hinge" axis="0 0 1"/>\n            <geom name="g2" type="sphere" size="0.1" mass="2.0"/>\n            <body name="grandchild1" pos="0.5 0 0">\n              <joint name="j3" type="hinge" axis="0 0 1"/>\n              <geom name="g3" type="sphere" size="0.1" mass="3.0"/>\n            </body>\n          </body>\n          <body name="child2" pos="0 0.5 0">\n            <joint name="j4" type="hinge" axis="0 0 1"/>\n            <geom name="g4" type="sphere" size="0.1" mass="4.0"/>\n          </body>\n        </body>\n      </worldbody>\n    </mujoco>\n    ')
        mjm.body_mass[1] = 10.0
        mjm.body_mass[2] = 20.0
        mjm.body_mass[3] = 30.0
        mjm.body_mass[4] = 40.0
        body_mass_np = m.body_mass.numpy()
        body_mass_np[0, 1] = 10.0
        body_mass_np[0, 2] = 20.0
        body_mass_np[0, 3] = 30.0
        body_mass_np[0, 4] = 40.0
        ek.copy(m.body_mass, ek.array(body_mass_np, dtype=m.body_mass.dtype, device=device()))
        mujoco.mj_setConst(mjm, mjd)
        mjw.set_const(m, d)
        _assert_eq(m.body_subtreemass.numpy()[0], mjm.body_subtreemass, 'body_subtreemass')
        np.testing.assert_allclose(m.body_subtreemass.numpy()[0, 1], 100.0, rtol=1e-06)
        np.testing.assert_allclose(m.body_subtreemass.numpy()[0, 2], 50.0, rtol=1e-06)
        np.testing.assert_allclose(m.body_subtreemass.numpy()[0, 3], 30.0, rtol=1e-06)
        np.testing.assert_allclose(m.body_subtreemass.numpy()[0, 4], 40.0, rtol=1e-06)

    def test_set_fixed_ngravcomp(self):
        """Test ngravcomp counting with gravcomp bodies."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <body name="body1" gravcomp="1">\n          <joint name="j1" type="hinge" axis="0 0 1"/>\n          <geom name="g1" type="sphere" size="0.1" mass="1.0"/>\n        </body>\n        <body name="body2" pos="1 0 0" gravcomp="0">\n          <joint name="j2" type="hinge" axis="0 0 1"/>\n          <geom name="g2" type="sphere" size="0.1" mass="1.0"/>\n        </body>\n        <body name="body3" pos="2 0 0" gravcomp="1">\n          <joint name="j3" type="hinge" axis="0 0 1"/>\n          <geom name="g3" type="sphere" size="0.1" mass="1.0"/>\n        </body>\n      </worldbody>\n    </mujoco>\n    ')
        mujoco.mj_setConst(mjm, mjd)
        mjw.set_const(m, d)
        self.assertEqual(m.ngravcomp, mjm.ngravcomp)
        self.assertEqual(m.ngravcomp, 2)

    def test_set_const_camera_light_positions(self):
        """Test camera and light reference position computations."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <body name="body1" pos="1 2 3">\n          <joint name="j1" type="hinge" axis="0 0 1"/>\n          <geom name="g1" type="sphere" size="0.1" mass="1.0"/>\n          <camera name="cam1" pos="0.1 0.2 0.3"/>\n          <light name="light1" pos="0.4 0.5 0.6" dir="0 0 -1"/>\n        </body>\n        <body name="body2" pos="4 5 6">\n          <joint name="j2" type="hinge" axis="0 0 1"/>\n          <geom name="g2" type="sphere" size="0.1" mass="1.0"/>\n        </body>\n      </worldbody>\n    </mujoco>\n    ')
        mujoco.mj_setConst(mjm, mjd)
        mjw.set_const(m, d)
        _assert_eq(m.cam_pos0.numpy()[0, 0], mjm.cam_pos0[0], 'cam_pos0')
        _assert_eq(m.cam_poscom0.numpy()[0, 0], mjm.cam_poscom0[0], 'cam_poscom0')
        _assert_eq(m.cam_mat0.numpy()[0, 0].flatten(), mjm.cam_mat0[0], 'cam_mat0')
        _assert_eq(m.light_pos0.numpy()[0, 0], mjm.light_pos0[0], 'light_pos0')
        _assert_eq(m.light_poscom0.numpy()[0, 0], mjm.light_poscom0[0], 'light_poscom0')
        _assert_eq(m.light_dir0.numpy()[0, 0], mjm.light_dir0[0], 'light_dir0')

    def test_set_const_idempotent(self):
        """Test calling set_const twice gives same results."""
        (_, _, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <body name="link1">\n          <joint name="j1" type="hinge" axis="0 0 1"/>\n          <geom name="g1" type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>\n          <body name="link2" pos="0.5 0 0">\n            <joint name="j2" type="hinge" axis="0 0 1"/>\n            <geom name="g2" type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>\n          </body>\n        </body>\n      </worldbody>\n      <actuator>\n        <motor name="motor1" joint="j1" gear="1"/>\n      </actuator>\n    </mujoco>\n    ')
        mjw.set_const(m, d)
        dof_invweight0_1 = m.dof_invweight0.numpy().copy()
        body_invweight0_1 = m.body_invweight0.numpy().copy()
        body_subtreemass_1 = m.body_subtreemass.numpy().copy()
        actuator_acc0_1 = m.actuator_acc0.numpy().copy()
        mjw.set_const(m, d)
        _assert_eq(m.dof_invweight0.numpy(), dof_invweight0_1, 'dof_invweight0')
        _assert_eq(m.body_invweight0.numpy(), body_invweight0_1, 'body_invweight0')
        _assert_eq(m.body_subtreemass.numpy(), body_subtreemass_1, 'body_subtreemass')
        _assert_eq(m.actuator_acc0.numpy(), actuator_acc0_1, 'actuator_acc0')

    def test_set_const_full_pipeline(self):
        """Test complete set_const matches MuJoCo for complex model."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <body name="torso" pos="0 0 1">\n          <freejoint/>\n          <geom name="torso_geom" type="box" size="0.1 0.2 0.3" mass="10.0"/>\n          <body name="arm" pos="0.2 0 0">\n            <joint name="shoulder" type="ball"/>\n            <geom name="arm_geom" type="capsule" fromto="0 0 0 0.3 0 0" size="0.05" mass="2.0"/>\n            <site name="arm_site" pos="0.15 0 0"/>\n            <body name="forearm" pos="0.3 0 0">\n              <joint name="elbow" type="hinge" axis="0 1 0"/>\n              <geom name="forearm_geom" type="capsule" fromto="0 0 0 0.25 0 0" size="0.04" mass="1.0"/>\n              <site name="hand_site" pos="0.25 0 0"/>\n            </body>\n          </body>\n          <body name="leg" pos="0 0 -0.3">\n            <joint name="hip" type="hinge" axis="0 1 0"/>\n            <geom name="leg_geom" type="capsule" fromto="0 0 0 0 0 -0.4" size="0.06" mass="3.0"/>\n          </body>\n        </body>\n      </worldbody>\n      <tendon>\n        <spatial name="arm_tendon">\n          <site site="arm_site"/>\n          <site site="hand_site"/>\n        </spatial>\n      </tendon>\n      <actuator>\n        <motor name="elbow_motor" joint="elbow" gear="1"/>\n        <motor name="hip_motor" joint="hip" gear="1"/>\n      </actuator>\n    </mujoco>\n    ')
        mjm.qpos0[7:11] = [0.9, 0.1, 0.1, 0.1]
        mjm.qpos0[11] = 0.5
        mjm.qpos0[12] = 0.3
        qpos0_np = m.qpos0.numpy()
        qpos0_np[0, 7:11] = [0.9, 0.1, 0.1, 0.1]
        qpos0_np[0, 11] = 0.5
        qpos0_np[0, 12] = 0.3
        ek.copy(m.qpos0, ek.array(qpos0_np, dtype=m.qpos0.dtype, device=device()))
        mujoco.mj_setConst(mjm, mjd)
        mjw.set_const(m, d)
        _assert_eq(m.body_subtreemass.numpy()[0], mjm.body_subtreemass, 'body_subtreemass')
        _assert_eq(m.dof_invweight0.numpy()[0], mjm.dof_invweight0, 'dof_invweight0')
        _assert_eq(m.tendon_invweight0.numpy()[0], mjm.tendon_invweight0, 'tendon_invweight0')
        _assert_eq(m.tendon_length0.numpy()[0], mjm.tendon_length0, 'tendon_length0')
        _assert_eq(m.actuator_acc0.numpy()[0], mjm.actuator_acc0, 'actuator_acc0')
        for i in range(mjm.nbody):
            _assert_eq(m.body_invweight0.numpy()[0, i], mjm.body_invweight0[i], f'body_invweight0[{i}]')

    @absltest.skipIf(not device_is_gpu(), 'Skipping test that requires GPU.')
    @absltest.skipIf(not graph_capture_supported(), 'formal Ektro graph capture API is not available')
    def test_set_const_graph_capture(self):
        """Test that set_const_0 is compatible with GPU graph capture."""
        (_, _, m, d) = test_data.fixture('humanoid/humanoid.xml', keyframe=0)
        with ek.graph.capture(device=device()) as capture:
            mjw.set_const_0(m, d)
        capture.graph.launch()

    def test_set_const_actuator_acc0_per_world(self):
        """Test actuator_acc0 has 2D shape [nworld, nu] and values match MuJoCo."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <body name="link1">\n          <joint name="j1" type="hinge" axis="0 0 1"/>\n          <geom name="g1" type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <motor name="motor1" joint="j1" gear="1"/>\n      </actuator>\n    </mujoco>\n    ')
        mujoco.mj_setConst(mjm, mjd)
        mjw.set_const(m, d)
        acc0_np = m.actuator_acc0.numpy()
        self.assertEqual(acc0_np.ndim, 2)
        self.assertEqual(acc0_np.shape, (1, mjm.nu))
        _assert_eq(acc0_np[0], mjm.actuator_acc0, 'actuator_acc0')

    def test_set_const_dampratio(self):
        """Test dampratio resolution for position actuator matches MuJoCo."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <body>\n          <joint name="j1" type="hinge" axis="0 0 1"/>\n          <geom type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>\n          <body pos="0.5 0 0">\n            <joint name="j2" type="hinge" axis="0 0 1"/>\n            <geom type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>\n          </body>\n        </body>\n      </worldbody>\n      <actuator>\n        <position joint="j1" kp="100" dampratio="1.0"/>\n        <position joint="j2" kp="50" dampratio="0.5"/>\n      </actuator>\n    </mujoco>\n    ')
        new_dampratio = [2.0, 0.8]
        for i in range(mjm.nu):
            mjm.actuator_biasprm[i, 2] = new_dampratio[i]
        mujoco.mj_setConst(mjm, mjd)
        bp = m.actuator_biasprm.numpy()
        for i in range(mjm.nu):
            bp[0, i, 2] = new_dampratio[i]
        ek.copy(m.actuator_biasprm, ek.array(bp, dtype=m.actuator_biasprm.dtype, device=device()))
        mjw.set_const(m, d)
        biasprm_np = m.actuator_biasprm.numpy()
        for i in range(mjm.nu):
            _assert_eq(biasprm_np[0, i, 2], mjm.actuator_biasprm[i, 2], f'actuator_biasprm[{i}][2]')

    def test_set_const_dampratio_explicit_kv(self):
        """Test actuator with explicit negative kv is NOT modified by dampratio."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <body>\n          <joint name="j1" type="hinge" axis="0 0 1"/>\n          <geom type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <general joint="j1" gainprm="100"\n                 biastype="affine" biasprm="0 -100 -10"/>\n      </actuator>\n    </mujoco>\n    ')
        mujoco.mj_setConst(mjm, mjd)
        mjw.set_const(m, d)
        biasprm_np = m.actuator_biasprm.numpy()
        _assert_eq(biasprm_np[0, 0, 2], mjm.actuator_biasprm[0, 2], 'actuator_biasprm[0][2]')

    def test_set_length_range_joint_limited(self):
        """Test set_length_range for joint-limited actuator matches joint range."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <body>\n          <joint name="j1" type="hinge" axis="0 0 1" limited="true" range="-90 90"/>\n          <geom type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <motor joint="j1" gear="2"/>\n      </actuator>\n    </mujoco>\n    ')
        set_length_range(m, d)
        lr_np = m.actuator_lengthrange.numpy()
        expected_lo = mjm.jnt_range[0, 0] * 2.0
        expected_hi = mjm.jnt_range[0, 1] * 2.0
        np.testing.assert_allclose(lr_np[0, 0, 0], expected_lo, atol=1e-05)
        np.testing.assert_allclose(lr_np[0, 0, 1], expected_hi, atol=1e-05)

    def test_set_length_range_tendon_limited(self):
        """Test set_length_range for tendon-limited actuator matches tendon range."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <body>\n          <joint type="hinge" axis="0 0 1"/>\n          <geom type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>\n          <site name="s1" pos="0.1 0 0"/>\n          <body pos="0.5 0 0">\n            <joint type="hinge" axis="0 0 1"/>\n            <geom type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>\n            <site name="s2" pos="0.4 0 0"/>\n          </body>\n        </body>\n      </worldbody>\n      <tendon>\n        <spatial name="t1" limited="true" range="0.1 0.5">\n          <site site="s1"/>\n          <site site="s2"/>\n        </spatial>\n      </tendon>\n      <actuator>\n        <motor tendon="t1" gear="1"/>\n      </actuator>\n    </mujoco>\n    ')
        set_length_range(m, d)
        lr_np = m.actuator_lengthrange.numpy()
        expected_lo = mjm.tendon_range[0, 0]
        expected_hi = mjm.tendon_range[0, 1]
        np.testing.assert_allclose(lr_np[0, 0, 0], expected_lo, atol=1e-05)
        np.testing.assert_allclose(lr_np[0, 0, 1], expected_hi, atol=1e-05)

    def test_domain_randomize_cranklength(self):
        """Test cranklength can be modified per-world after put_model (2D)."""
        (mjm, mjd, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <body>\n          <joint name="j1" type="hinge" axis="0 0 1"/>\n          <geom type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <motor joint="j1" gear="1"/>\n      </actuator>\n    </mujoco>\n    ')
        cl_np = m.actuator_cranklength.numpy()
        self.assertEqual(cl_np.ndim, 2)
        self.assertEqual(cl_np.shape, (1, mjm.nu))
        cl_np[0, 0] = 0.42
        ek.copy(m.actuator_cranklength, ek.array(cl_np, dtype=m.actuator_cranklength.dtype, device=device()))
        cl_read = m.actuator_cranklength.numpy()
        np.testing.assert_allclose(cl_read[0, 0], 0.42, atol=1e-06)

    @parameterized.parameters(1, 4)
    def test_bvh_creation(self, nworld):
        """Test that the BVH is created correctly for single world and multiple worlds."""
        (mjm, mjd, m, d) = test_data.fixture('primitives.xml', nworld=nworld)
        rc = mjw.create_render_context(mjm, nworld=nworld, cam_res=(64, 64), use_textures=False, device=device())
        self.assertIsNotNone(rc)
        self.assertEqual(rc.nrender, mjm.ncam)
        self.assertEqual(rc.lower.shape, (nworld * rc.bvh_ngeom,), 'lower')
        self.assertEqual(rc.upper.shape, (nworld * rc.bvh_ngeom,), 'upper')
        self.assertEqual(rc.group.shape, (nworld * rc.bvh_ngeom,), 'group')
        self.assertEqual(rc.group_root.shape, (nworld,), 'group_root')
        self.assertIsNotNone(rc.bvh_id)
        self.assertNotEqual(rc.bvh_id, 0, 'bvh_id')
        group_np = rc.group.numpy()
        _assert_eq(group_np, np.repeat(np.arange(nworld), rc.bvh_ngeom), 'render context group values')

    def test_output_buffers(self):
        """Test that the output rgb and depth buffers have correct shapes and addresses."""
        (mjm, mjd, m, d) = test_data.fixture(xml=_CAMERA_TEST_XML)
        (width, height) = (32, 24)
        rc = mjw.create_render_context(mjm, cam_res=(width, height), render_rgb=True, render_depth=True, device=device())
        expected_total = 3 * width * height
        self.assertEqual(rc.nrender, 3, 'nrender')
        self.assertEqual(rc.rgb_data.shape, (1, expected_total), 'rgb_data')
        self.assertEqual(rc.depth_data.shape, (1, expected_total), 'depth_data')
        rgb_adr = rc.rgb_adr.numpy()
        depth_adr = rc.depth_adr.numpy()
        _assert_eq(rgb_adr, [0, width * height, 2 * width * height], 'rgb_adr')
        _assert_eq(depth_adr, [0, width * height, 2 * width * height], 'depth_adr')

    def test_heterogeneous_camera(self):
        """Tests render context with different resolutions and output."""
        (mjm, mjd, m, d) = test_data.fixture(xml=_CAMERA_TEST_XML)
        cam_res = [(64, 64), (32, 32), (16, 16)]
        rc = mjw.create_render_context(mjm, cam_res=cam_res, render_rgb=True, render_depth=True, device=device())
        self.assertEqual(rc.nrender, 3, 'nrender')
        _assert_eq(rc.cam_res.numpy(), cam_res, 'cam_res')
        expected_total = 64 * 64 + 32 * 32 + 16 * 16
        self.assertEqual(rc.rgb_data.shape, (1, expected_total), 'rgb_data')
        self.assertEqual(rc.depth_data.shape, (1, expected_total), 'depth_data')
        rgb_adr = rc.rgb_adr.numpy()
        depth_adr = rc.depth_adr.numpy()
        _assert_eq(rgb_adr, [0, 64 * 64, 64 * 64 + 32 * 32], 'rgb_adr')
        _assert_eq(depth_adr, [0, 64 * 64, 64 * 64 + 32 * 32], 'depth_adr')
        rc_xml = mjw.create_render_context(mjm, render_rgb=True, render_depth=True, device=device())
        self.assertEqual(rc.rgb_data.shape, rc_xml.rgb_data.shape, 'rgb_data')
        self.assertEqual(rc.depth_data.shape, rc_xml.depth_data.shape, 'depth_data')
        _assert_eq(rc.rgb_adr.numpy(), rc_xml.rgb_adr.numpy(), 'rgb_adr')
        _assert_eq(rc.depth_adr.numpy(), rc_xml.depth_adr.numpy(), 'depth_adr')

    def test_cam_active_filtering(self):
        (mjm, mjd, m, d) = test_data.fixture(xml=_CAMERA_TEST_XML)
        (width, height) = (32, 32)
        rc = mjw.create_render_context(mjm, cam_res=(width, height), cam_active=[True, False, True], device=device())
        self.assertEqual(rc.nrender, 2, 'nrender')
        expected_total = 2 * width * height
        self.assertEqual(rc.rgb_data.shape, (1, expected_total), 'rgb_data')

    def test_rgb_only_and_depth_only(self):
        """Test that disabling rgb or depth correctly reduces the shape and invalidates the address."""
        (mjm, mjd, m, d) = test_data.fixture(xml=_CAMERA_TEST_XML)
        (width, height) = (32, 32)
        pixels = width * height
        rc = mjw.create_render_context(mjm, cam_res=(width, height), render_rgb=[True, False, True], render_depth=[False, True, True], device=device())
        self.assertEqual(rc.rgb_data.shape, (1, 2 * pixels), 'rgb_data')
        self.assertEqual(rc.depth_data.shape, (1, 2 * pixels), 'depth_data')
        _assert_eq(rc.rgb_adr.numpy(), [0, -1, pixels], 'rgb_adr')
        _assert_eq(rc.depth_adr.numpy(), [-1, 0, pixels], 'depth_adr')
        _assert_eq(rc.render_rgb.numpy(), [True, False, True], 'render_rgb')
        _assert_eq(rc.render_depth.numpy(), [False, True, True], 'render_depth')
        rc_xml = mjw.create_render_context(mjm, cam_res=(width, height), device=device())
        self.assertEqual(rc.rgb_data.shape, rc_xml.rgb_data.shape, 'rgb_data')
        self.assertEqual(rc.depth_data.shape, rc_xml.depth_data.shape, 'depth_data')
        _assert_eq(rc.rgb_adr.numpy(), rc_xml.rgb_adr.numpy(), 'rgb_adr')
        _assert_eq(rc.depth_adr.numpy(), rc_xml.depth_adr.numpy(), 'depth_adr')
        _assert_eq(rc.render_rgb.numpy(), rc_xml.render_rgb.numpy(), 'render_rgb')
        _assert_eq(rc.render_depth.numpy(), rc_xml.render_depth.numpy(), 'render_depth')

    def test_segmentation_from_camera_output(self):
        """Segmentation auto-detected from camera output attribute in XML."""
        xml = '\n    <mujoco>\n      <worldbody>\n        <light pos="0 0 3" dir="0 0 -1"/>\n        <geom type="plane" size="10 10 0.1"/>\n        <geom type="sphere" size="0.2" pos="0 0 0.5" rgba="1 0 0 1"/>\n        <flexcomp type="grid" count="2 2 1" spacing="0.1 0.1 0.1" pos="-0.1 -0.1 0.7"\n                  radius="0.02" name="cloth" dim="2" mass="0.1">\n          <contact condim="3" solref="0.01 1" solimp=".95 .99 .0001"\n                   selfcollide="none" conaffinity="1" contype="1"/>\n          <edge damping="0.01"/>\n        </flexcomp>\n        <camera name="cam" pos="0 -1 0.5" xyaxes="1 0 0 0 0 1"\n                resolution="32 32" output="segmentation"/>\n      </worldbody>\n    </mujoco>\n    '
        mjm = mujoco.MjModel.from_xml_string(xml)
        self.assertEqual(mjm.nflex, 1, 'nflex')
        rc = mjw.create_render_context(mjm, nworld=1, cam_res=(32, 32), device=device())
        pixels = 32 * 32
        self.assertEqual(rc.seg_data.shape, (1, pixels), 'seg_data')
        _assert_eq(rc.seg_adr.numpy(), [0], 'seg_adr')
        _assert_eq(rc.render_seg.numpy(), [True], 'render_seg')

    def test_render_context_with_textures(self):
        (mjm, mjd, m, d) = test_data.fixture('mug/mug.xml')
        rc = mjw.create_render_context(mjm, render_rgb=True, render_depth=True, use_textures=True, device=device())
        self.assertTrue(rc.use_textures, 'use_textures')
        self.assertEqual(rc.textures.shape, (mjm.ntex,), 'textures')

    def test_render_context_lighting_flags(self):
        (mjm, _, _, _) = test_data.fixture(xml='\n      <mujoco>\n        <visual>\n          <headlight active="0" ambient="0.2 0.3 0.4" diffuse="0.5 0.6 0.7" specular="0.8 0.9 1.0"/>\n        </visual>\n        <worldbody>\n          <light pos="0 0 3" dir="0 0 -1" attenuation="1 0.1 0.05" cutoff="25"/>\n          <geom type="sphere" size="0.3"/>\n        </worldbody>\n      </mujoco>\n      ')
        rc = mjw.create_render_context(mjm, cam_res=(32, 32), render_rgb=True, use_shadows=False, use_ambient_lighting=False, enable_specular=False, enable_emission=False, enable_per_light_ambient=False, device=device())
        self.assertFalse(rc.use_shadows)
        self.assertFalse(rc.use_ambient_lighting)
        self.assertFalse(rc.enable_specular)
        self.assertFalse(rc.enable_emission)
        self.assertFalse(rc.enable_per_light_ambient)
        self.assertFalse(rc.headlight_active)
        self.assertFalse(rc.light_attenuation_is_default)
        self.assertTrue(rc.has_spot_lights)
        _assert_eq(np.asarray(rc.headlight_ambient), mjm.vis.headlight.ambient, 'headlight_ambient')
        _assert_eq(np.asarray(rc.headlight_diffuse), mjm.vis.headlight.diffuse, 'headlight_diffuse')
        _assert_eq(np.asarray(rc.headlight_specular), mjm.vis.headlight.specular, 'headlight_specular')

    def test_check_toolkit_driver_warns(self):
        """Tests that check_toolkit_driver warns."""
        with mock.patch('mujoco_ektro._src.warp_util._has_gpu_device', return_value=True):
            with mock.patch('mujoco_ektro._src.warp_util._is_conditional_graph_supported', return_value=False):
                with self.assertWarns(UserWarning):
                    warp_util.check_toolkit_driver()

    def test_put_data_nefc_zero_dense(self):
        """put_data succeeds for dense models with nefc=0 and non-empty efc_J."""
        mjm = mujoco.MjModel.from_xml_string('\n      <mujoco>\n        <worldbody>\n          <body pos="0 0 1">\n            <freejoint/>\n            <geom type="box" size="0.1 0.1 0.1" mass="1.0"/>\n            <site name="s1" pos="0 0 0.1"/>\n            <body pos="0.3 0 0">\n              <joint type="hinge" axis="0 0 1"/>\n              <geom type="sphere" size="0.05" mass="0.2"/>\n              <site name="s2" pos="0 0 -0.05"/>\n            </body>\n          </body>\n        </worldbody>\n        <tendon>\n          <spatial limited="true" range="0 0.5"\n            damping="2.0" stiffness="10.0" frictionloss="0.5">\n            <site site="s1"/>\n            <site site="s2"/>\n          </spatial>\n        </tendon>\n      </mujoco>\n    ')
        mjd = mujoco.MjData(mjm)
        mujoco.mj_forward(mjm, mjd)
        self.assertFalse(mujoco.mj_isSparse(mjm))
        self.assertEqual(mjd.nefc, 0)
        m = mjw.put_model(mjm, device=device())
        d = mjw.put_data(mjm, mjd, device=device())
        if m.is_sparse:
            self.assertEqual(d.efc.J.shape[2], d.njmax * m.nv)
        else:
            self.assertEqual(d.efc.J.shape[2], m.nv_pad)

    def test_mesh_randomize_geom_level(self):
        """Test per-world mesh assignment for geom-level tuples."""
        nworld = 4
        spec = mujoco.MjSpec.from_string(_MESH_RANDOMIZE_XML)
        mjm = spec.compile()
        (m, _) = per_world_mesh(spec, nworld)
        cube_geom_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, 'cube')
        cube_s_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_MESH, 'cube_small')
        cube_l_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_MESH, 'cube_large')
        dataid = m.geom_dataid.numpy()
        self.assertEqual(dataid.shape, (nworld, m.ngeom))
        self.assertEqual(dataid[0, cube_geom_id], cube_s_id)
        self.assertEqual(dataid[1, cube_geom_id], cube_s_id)
        self.assertEqual(dataid[2, cube_geom_id], cube_l_id)
        self.assertEqual(dataid[3, cube_geom_id], cube_l_id)

    def test_mesh_randomize_dependent_fields(self):
        """Test that dependent per-world fields match compiled variant values."""
        nworld = 4
        spec = mujoco.MjSpec.from_string(_MESH_RANDOMIZE_XML)
        mjm = spec.compile()
        (m, _) = per_world_mesh(spec, nworld)
        cube_geom_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, 'cube')
        cube_body_id = mjm.geom_bodyid[cube_geom_id]
        geom = next((g for g in spec.geoms if g.name == 'cube'))
        geom.meshname = 'cube_small'
        ref_s = spec.compile()
        geom.meshname = 'cube_large'
        ref_l = spec.compile()
        geom_size = m.geom_size.numpy()
        geom_rbound = m.geom_rbound.numpy()
        body_mass = m.body_mass.numpy()
        np.testing.assert_allclose(geom_size[0, cube_geom_id], ref_s.geom_size[cube_geom_id], atol=1e-06)
        np.testing.assert_allclose(geom_rbound[0, cube_geom_id], ref_s.geom_rbound[cube_geom_id], atol=1e-06)
        np.testing.assert_allclose(body_mass[0, cube_body_id], ref_s.body_mass[cube_body_id], atol=1e-06)
        np.testing.assert_allclose(geom_size[2, cube_geom_id], ref_l.geom_size[cube_geom_id], atol=1e-06)
        np.testing.assert_allclose(geom_rbound[2, cube_geom_id], ref_l.geom_rbound[cube_geom_id], atol=1e-06)
        np.testing.assert_allclose(body_mass[2, cube_body_id], ref_l.body_mass[cube_body_id], atol=1e-06)
        self.assertNotAlmostEqual(float(geom_rbound[0, cube_geom_id]), float(geom_rbound[2, cube_geom_id]))

    def test_mesh_randomize_body_level(self):
        """Test per-world mesh assignment for body-level tuples with padding."""
        nworld = 10
        spec = mujoco.MjSpec.from_string(_MESH_RANDOMIZE_XML)
        mjm = spec.compile()
        self.assertEqual(mjm.ngeom, 3)
        (m, _) = per_world_mesh(spec, nworld)
        self.assertEqual(m.ngeom, 4)
        padded_mjm = spec.compile()
        dataid = m.geom_dataid.numpy()
        object_A_0_id = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_MESH, 'object_A_0')
        object_A_1_id = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_MESH, 'object_A_1')
        object_A_2_id = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_MESH, 'object_A_2')
        object_B_0_id = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_MESH, 'object_B_0')
        object_B_1_id = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_MESH, 'object_B_1')
        object_col_0 = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_GEOM, 'object_col_0')
        object_col_1 = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_GEOM, 'object_col_1')
        object_col_2 = m.ngeom - 1
        for w in range(6):
            self.assertEqual(dataid[w, object_col_0], object_A_0_id)
            self.assertEqual(dataid[w, object_col_1], object_A_1_id)
            self.assertEqual(dataid[w, object_col_2], object_A_2_id)
        for w in range(6, 10):
            self.assertEqual(dataid[w, object_col_0], object_B_0_id)
            self.assertEqual(dataid[w, object_col_1], object_B_1_id)
            self.assertEqual(dataid[w, object_col_2], -1)

    def test_mesh_randomize_backward_compat(self):
        """Models without tuples: per_world_mesh is a no-op."""
        spec = mujoco.MjSpec.from_string('\n    <mujoco>\n      <worldbody>\n        <body>\n          <freejoint/>\n          <geom type="sphere" size="0.1"/>\n        </body>\n      </worldbody>\n    </mujoco>\n    ')
        mjm = spec.compile()
        (m, _) = per_world_mesh(spec, nworld=4)
        dataid = m.geom_dataid.numpy()
        self.assertEqual(dataid.shape[0], 1)
        self.assertEqual(dataid.shape[1], mjm.ngeom)

    def test_allocate_worlds_rounding(self):
        """Largest remainder: prm=[0.5, 0.5], nworld=3 sums to exactly 3."""
        candidates = [(0, 0.5), (1, 0.5)]
        assignment = _allocate_worlds(candidates, nworld=3)
        self.assertEqual(len(assignment), 3)
        self.assertGreaterEqual(assignment.count(0), 1)
        self.assertGreaterEqual(assignment.count(1), 1)

    def test_allocate_worlds_uniform(self):
        """Uniform fallback: prm=[0, 0, 0] assigns each at least 1 world."""
        candidates = [(0, 0.0), (1, 0.0), (2, 0.0)]
        assignment = _allocate_worlds(candidates, nworld=5)
        self.assertEqual(len(assignment), 5)
        for idx in range(3):
            self.assertGreaterEqual(assignment.count(idx), 1)

    def test_allocate_worlds_single_candidate(self):
        """Single candidate gets all worlds."""
        candidates = [(0, 1.0)]
        assignment = _allocate_worlds(candidates, nworld=10)
        self.assertEqual(len(assignment), 10)
        self.assertTrue(all((a == 0 for a in assignment)))

    def test_mesh_randomize_nworld_1(self):
        """Body-level randomization with nworld=1 doesn't crash."""
        spec = mujoco.MjSpec.from_string(_MESH_RANDOMIZE_XML)
        mjm = spec.compile()
        (m, padded_mjm) = per_world_mesh(spec, nworld=1)
        dataid = m.geom_dataid.numpy()
        self.assertEqual(dataid.shape[0], 1)
        d = mjw.make_data(padded_mjm, device=device())
        mjw.forward(m, d)

    def test_mesh_randomize_equal_variant_geoms(self):
        """No padding when all body variants have the same geom count."""
        xml = '\n    <mujoco>\n      <asset>\n        <mesh name="a0" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>\n        <mesh name="a1" vertex="1 0 0  2 0 0  1 1 0  1 0 1"/>\n        <mesh name="b0" vertex="0 0 0  3 0 0  0 3 0  0 0 3"/>\n        <mesh name="b1" vertex="3 0 0  6 0 0  3 3 0  3 0 3"/>\n      </asset>\n      <worldbody>\n        <body name="obj" pos="0 0 1">\n          <freejoint/>\n          <geom name="obj_0" type="mesh" mesh="a0"/>\n          <geom name="obj_1" type="mesh" mesh="a1"/>\n        </body>\n      </worldbody>\n      <custom>\n        <tuple name="var_a">\n          <element objtype="mesh" objname="a0" prm="0"/>\n          <element objtype="mesh" objname="a1" prm="0"/>\n        </tuple>\n        <tuple name="var_b">\n          <element objtype="mesh" objname="b0" prm="0"/>\n          <element objtype="mesh" objname="b1" prm="0"/>\n        </tuple>\n        <tuple name="obj">\n          <element objtype="tuple" objname="var_a" prm="0.5"/>\n          <element objtype="tuple" objname="var_b" prm="0.5"/>\n        </tuple>\n      </custom>\n    </mujoco>\n    '
        spec = mujoco.MjSpec.from_string(xml)
        mjm = spec.compile()
        original_ngeom = mjm.ngeom
        (m, _) = per_world_mesh(spec, nworld=4)
        self.assertEqual(m.ngeom, original_ngeom)

    def test_mesh_randomize_mixed_geom_and_body(self):
        """Both geom-level and body-level tuples in the same model."""
        nworld = 10
        spec = mujoco.MjSpec.from_string(_MESH_RANDOMIZE_XML)
        mjm = spec.compile()
        (m, _) = per_world_mesh(spec, nworld)
        dataid = m.geom_dataid.numpy()
        self.assertEqual(dataid.shape[0], nworld)
        padded_mjm = spec.compile()
        cube_geom_id = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_GEOM, 'cube')
        cube_s_id = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_MESH, 'cube_small')
        cube_l_id = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_MESH, 'cube_large')
        cube_variants = set(dataid[:, cube_geom_id])
        self.assertIn(cube_s_id, cube_variants)
        self.assertIn(cube_l_id, cube_variants)
        object_col_0 = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_GEOM, 'object_col_0')
        object_A_0_id = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_MESH, 'object_A_0')
        object_B_0_id = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_MESH, 'object_B_0')
        object_variants = set(dataid[:, object_col_0])
        self.assertIn(object_A_0_id, object_variants)
        self.assertIn(object_B_0_id, object_variants)

    def test_mesh_randomize_idempotent(self):
        """Calling per_world_mesh twice on the same spec produces same result."""
        nworld = 4
        spec = mujoco.MjSpec.from_string(_MESH_RANDOMIZE_XML)
        mjm = spec.compile()
        (m1, _) = per_world_mesh(spec, nworld)
        dataid1 = m1.geom_dataid.numpy().copy()
        spec2 = mujoco.MjSpec.from_string(_MESH_RANDOMIZE_XML)
        mjm2 = spec2.compile()
        (m2, _) = per_world_mesh(spec2, nworld)
        dataid2 = m2.geom_dataid.numpy()
        np.testing.assert_array_equal(dataid1, dataid2)

    def test_mesh_randomize_spec_not_mutated(self):
        """Spec is restored to original state after per_world_mesh."""
        nworld = 4
        spec = mujoco.MjSpec.from_string(_MESH_RANDOMIZE_XML)
        mjm = spec.compile()
        orig_meshnames = {g.name: g.meshname for g in spec.geoms if g.name}
        (m, _) = per_world_mesh(spec, nworld)
        for g in spec.geoms:
            if g.name and g.name in orig_meshnames:
                self.assertEqual(g.meshname, orig_meshnames[g.name], f'meshname for geom {g.name} was mutated')

    def test_mesh_randomize_body_ipos_iquat(self):
        """Per-world body_ipos, body_iquat, geom_pos are propagated."""
        nworld = 4
        spec = mujoco.MjSpec.from_string(_MESH_RANDOMIZE_XML)
        mjm = spec.compile()
        (m, _) = per_world_mesh(spec, nworld)
        body_ipos = m.body_ipos.numpy()
        self.assertEqual(body_ipos.shape[0], nworld)
        body_iquat = m.body_iquat.numpy()
        self.assertEqual(body_iquat.shape[0], nworld)
        geom_pos = m.geom_pos.numpy()
        self.assertEqual(geom_pos.shape[0], nworld)

    def test_margin_multiccd_box_box(self):
        """MULTICCD + box-box with margin raises NotImplementedError."""
        mjm = mujoco.MjModel.from_xml_string('\n      <mujoco>\n        <worldbody>\n          <body>\n            <freejoint/>\n            <geom type="box" size=".1 .1 .1" margin="0.01"/>\n          </body>\n          <body pos="0 0 .5">\n            <freejoint/>\n            <geom type="box" size=".1 .1 .1"/>\n          </body>\n        </worldbody>\n      </mujoco>\n    ')
        with self.assertRaises(NotImplementedError):
            mjw.put_model(mjm, device=device())

    def test_margin_multiccd_box_mesh(self):
        """MULTICCD + box-mesh with margin raises NotImplementedError."""
        mjm = mujoco.MjModel.from_xml_string('\n      <mujoco>\n        <worldbody>\n          <body>\n            <freejoint/>\n            <geom type="box" size=".1 .1 .1" margin="0.01"/>\n          </body>\n          <body pos="0 0 .5">\n            <freejoint/>\n            <geom type="mesh" mesh="m"/>\n          </body>\n        </worldbody>\n        <asset>\n          <mesh name="m" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/>\n        </asset>\n      </mujoco>\n    ')
        with self.assertRaises(NotImplementedError):
            mjw.put_model(mjm, device=device())

    def test_margin_multiccd_mesh_mesh(self):
        """MULTICCD + mesh-mesh with margin raises NotImplementedError."""
        mjm = mujoco.MjModel.from_xml_string('\n      <mujoco>\n        <worldbody>\n          <body>\n            <freejoint/>\n            <geom type="mesh" mesh="m" margin="0.01"/>\n          </body>\n          <body pos="0 0 .5">\n            <freejoint/>\n            <geom type="mesh" mesh="m"/>\n          </body>\n        </worldbody>\n        <asset>\n          <mesh name="m" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/>\n        </asset>\n      </mujoco>\n    ')
        with self.assertRaises(NotImplementedError):
            mjw.put_model(mjm, device=device())

    def test_margin_box_box_nativeccd_disabled(self):
        """Box-box with margin and NATIVECCD disabled succeeds without error."""
        mjm = mujoco.MjModel.from_xml_string('\n      <mujoco>\n        <worldbody>\n          <body>\n            <freejoint/>\n            <geom type="box" size=".1 .1 .1" margin="0.01"/>\n          </body>\n          <body pos="0 0 .5">\n            <freejoint/>\n            <geom type="box" size=".1 .1 .1"/>\n          </body>\n        </worldbody>\n      </mujoco>\n    ')
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_NATIVECCD
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MULTICCD
        mjw.put_model(mjm, device=device())

    def test_margin_pair_box_box(self):
        """Pair with margin on box-box raises NotImplementedError."""
        with self.assertRaises(NotImplementedError):
            mjw.put_model(mujoco.MjModel.from_xml_string('\n        <mujoco>\n          <worldbody>\n            <body>\n              <freejoint/>\n              <geom name="b1" type="box" size=".1 .1 .1"/>\n            </body>\n            <body pos="0 0 .5">\n              <freejoint/>\n              <geom name="b2" type="box" size=".1 .1 .1"/>\n            </body>\n          </worldbody>\n          <contact>\n            <pair geom1="b1" geom2="b2" margin="0.01"/>\n          </contact>\n        </mujoco>\n      '), device=device())

    @parameterized.parameters(*_IO_TEST_MODELS)
    def test_kernel_recompilation(self, xml):
        """Test that subsequent steps do not trigger kernel recompilation."""
        (_, _, m, d) = test_data.fixture(xml)
        mjw.step(m, d)
        ek.synchronize(device())
        created_kernels = []
        original_init = ek.Kernel.__init__

        def _tracking_init(self_kernel, *args, **kwargs):
            res = original_init(self_kernel, *args, **kwargs)
            created_kernels.append(self_kernel.key)
            return res
        with mock.patch.object(ek.Kernel, '__init__', _tracking_init):
            mjw.step(m, d)
            ek.synchronize(device())
            self.assertEmpty(created_kernels, f'Kernels were re-created on a subsequent step call: {created_kernels}')

    def test_flex_equality_sleep_error(self):
        """Verify loading flex equality with sleep raises NotImplementedError."""
        xml = '\n    <mujoco>\n      <worldbody>\n        <body name="b1"/>\n        <body name="b2"/>\n      </worldbody>\n      <equality>\n        <weld body1="b1" body2="b2"/>\n      </equality>\n    </mujoco>\n    '
        mjm = mujoco.MjModel.from_xml_string(xml)
        mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
        mjm.eq_type[0] = mujoco.mjtEq.mjEQ_FLEX
        with self.assertRaises(NotImplementedError):
            mjw.put_model(mjm, device=device())

    @parameterized.parameters(mujoco.mjtSleepPolicy.mjSLEEP_NEVER, mujoco.mjtSleepPolicy.mjSLEEP_ALLOWED, mujoco.mjtSleepPolicy.mjSLEEP_INIT)
    def test_tree_sleep_policy_error(self, policy):
        """Verify loading a model with an unsupported sleep policy raises NotImplementedError."""
        xml = '\n    <mujoco>\n      <worldbody>\n        <body>\n          <geom type="sphere" size="1"/>\n          <joint type="slide"/>\n        </body>\n      </worldbody>\n    </mujoco>\n    '
        (mjm, _, _, _) = test_data.fixture(xml=xml)
        mjm.tree_sleep_policy[0] = policy
        with self.assertRaises(NotImplementedError):
            mjw.put_model(mjm, device=device())

    def test_reset_data_sleep(self):
        """Verify resetting sleep-related fields on a multi-world setup."""
        (mjm, _, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <body>\n          <geom type="sphere" size="1"/>\n          <joint type="slide"/>\n        </body>\n      </worldbody>\n    </mujoco>\n    ', nworld=2)
        tree_asleep = np.array([[5], [10]], dtype=np.int32)
        ek.copy(d.tree_asleep, ek.array(tree_asleep, dtype=int, device=device()))
        tree_awake = np.array([[0], [0]], dtype=np.int32)
        ek.copy(d.tree_awake, ek.array(tree_awake, dtype=int, device=device()))
        body_awake = np.full((2, 2), types.SleepState.ASLEEP, dtype=np.int32)
        ek.copy(d.body_awake, ek.array(body_awake, dtype=int, device=device()))
        reset0 = ek.array([True, False], dtype=bool, device=device())
        mjw.reset_data(m, d, reset=reset0)
        np.testing.assert_array_equal(d.tree_asleep.numpy()[0], [-(1 + types.MJ_MINAWAKE)])
        np.testing.assert_array_equal(d.tree_awake.numpy()[0], [1])
        np.testing.assert_array_equal(d.body_awake.numpy()[0], [types.SleepState.STATIC, types.SleepState.AWAKE])
        np.testing.assert_array_equal(d.tree_asleep.numpy()[1], [10])
        np.testing.assert_array_equal(d.tree_awake.numpy()[1], [0])
        np.testing.assert_array_equal(d.body_awake.numpy()[1], [types.SleepState.ASLEEP, types.SleepState.ASLEEP])

    def test_ls_parallel_deprecation(self):
        (_, _, m, _) = test_data.fixture(xml='<mujoco/>')
        with self.assertRaises(TypeError):
            types.Option(timestep=ek.array([0.01], dtype=float, device=device()), ls_parallel=True)
        with self.assertRaises(AttributeError):
            _ = m.opt.ls_parallel
        with self.assertRaises(AttributeError):
            _ = m.opt.ls_parallel_min_step
        with self.assertRaises(AttributeError):
            m.opt.ls_parallel = False
        with self.assertRaises(AttributeError):
            m.opt.ls_parallel_min_step = 0.0
        from mujoco_ektro._src.io import override_model
        with self.assertRaisesRegex(ValueError, 'ls_parallel was removed in MuJoCo Warp 3.9.1'):
            override_model(m, {'opt.ls_parallel': True})
        with self.assertRaisesRegex(ValueError, 'ls_parallel_min_step was removed in MuJoCo Warp 3.9.1'):
            override_model(m, {'opt.ls_parallel_min_step': 0.01})

    def test_put_model_geom_active(self):
        """Tests geom_active validation and default broadcast mask on put_model / make_data."""
        host = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size=".1"/></worldbody></mujoco>')
        with self.assertRaisesRegex(ValueError, 'geom_active'):
            mjw.put_model(host, device=device(), geom_active=np.ones((2, 2)))
        model = mjw.put_model(host, device=device(), geom_active=np.ones((2, 1), dtype=bool))
        with self.assertRaisesRegex(ValueError, 'nworld=3'):
            mjw.make_data(model, device=device(), nworld=3, nconmax=8, njmax=16)
        default = mjw.put_model(host, device=device())
        np.testing.assert_array_equal(default.geom_active.numpy(), [[True]])

    def test_default_and_inherited_device(self):
        """Tests default auto-device resolution, Model device inheritance, and flex_render_smooth warning."""
        host = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><camera pos="0 0 2"/><geom size=".1"/></worldbody></mujoco>'
        )
        host_data = mujoco.MjData(host)
        target = device()
        model = mjw.put_model(host, device=target)
        data_make = mjw.make_data(model)
        data_put = mjw.put_data(model, host_data)
        self.assertEqual(str(data_make.qpos.device), str(model.qpos0.device))
        self.assertEqual(str(data_put.qpos.device), str(model.qpos0.device))
        with self.assertWarns(UserWarning):
            rc = mjw.create_render_context(host, m=model, flex_render_smooth=False)
        self.assertEqual(str(rc.device), str(model.qpos0.device))
        auto_model = mjw.put_model(host)
        self.assertEqual(str(auto_model.qpos0.device), str(ek.auto_backend_device()))
if __name__ == '__main__':
    absltest.main()
