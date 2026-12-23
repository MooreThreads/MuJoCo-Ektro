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
from mujoco_ektro._src import types as mj_types
from mujoco_ektro._src.types import ConstraintType
from mujoco_ektro._src.types import Data
from mujoco_ektro._src.types import EqType
from mujoco_ektro._src.types import Model
from mujoco_ektro._src.types import ObjType

def _runtime_device(d: Data) -> str:
    return str(getattr(d.qpos, "device", "cpu"))


def _island_discovery_reachable(m: Model) -> bool:
    return int(m.ntree) > 1


def _island_mapping_reachable(m: Model, d: Data) -> bool:
    return _island_discovery_reachable(m) and int(m.nv) > 0 and int(d.njmax) > 0










@ek.kernel
def _compute_efc_tree(
    nv: int,
    body_treeid: ek.array[ek.int32],
    jnt_dofadr: ek.array[ek.int32],
    dof_treeid: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    eq_type: ek.array[ek.int32],
    eq_obj1id: ek.array[ek.int32],
    eq_obj2id: ek.array[ek.int32],
    eq_objtype: ek.array[ek.int32],
    is_sparse: bool,
    nefc_in: ek.array[ek.int32],
    contact_geom_in: ek.array[ek.vec2i],
    efc_type_in: ek.array2d[ek.int32],
    efc_id_in: ek.array2d[ek.int32],
    efc_J_in: ek.array3d[ek.float32],
    efc_J_rownnz_in: ek.array2d[ek.int32],
    efc_J_rowadr_in: ek.array2d[ek.int32],
    efc_J_colind_in: ek.array3d[ek.int32],
    njmax_in: int,
    efc_tree_out: ek.array2d[ek.int32],
):
    wid, efcid = ek.tid()
    active_count = ek.math.min(njmax_in, nefc_in[wid])
    if efcid < active_count:
        efc_type = efc_type_in[wid, efcid]
        efc_id = efc_id_in[wid, efcid]
        tree = -1
        use_generic = False

        if efc_type == ConstraintType.EQUALITY:
            eq_kind = eq_type[efc_id]
            if (eq_kind == EqType.CONNECT) or (eq_kind == EqType.WELD):
                body1 = eq_obj1id[efc_id]
                body2 = eq_obj2id[efc_id]
                if eq_objtype[efc_id] == ObjType.SITE:
                    body1 = site_bodyid[body1]
                    body2 = site_bodyid[body2]
                tree1 = body_treeid[body1]
                tree2 = body_treeid[body2]
                if tree1 >= 0:
                    tree = tree1
                else:
                    tree = tree2
            else:
                use_generic = True
        elif efc_type == ConstraintType.FRICTION_DOF:
            tree = dof_treeid[efc_id]
        elif efc_type == ConstraintType.LIMIT_JOINT:
            tree = dof_treeid[jnt_dofadr[efc_id]]
        elif (
            (efc_type == ConstraintType.CONTACT_FRICTIONLESS)
            or (efc_type == ConstraintType.CONTACT_PYRAMIDAL)
            or (efc_type == ConstraintType.CONTACT_ELLIPTIC)
        ):
            geom_pair = contact_geom_in[efc_id]
            geom1 = geom_pair[0]
            geom2 = geom_pair[1]
            if (geom1 < 0) or (geom2 < 0):
                use_generic = True
            else:
                tree1 = body_treeid[geom_bodyid[geom1]]
                tree2 = body_treeid[geom_bodyid[geom2]]
                if tree1 >= 0:
                    tree = tree1
                else:
                    tree = tree2
        else:
            use_generic = True

        if use_generic:
            count = nv
            rowadr = 0
            if is_sparse:
                count = efc_J_rownnz_in[wid, efcid]
                rowadr = efc_J_rowadr_in[wid, efcid]
            tree = -1
            for index in range(0, count):
                dof = index
                if is_sparse:
                    sparseid = rowadr + index
                    dof = efc_J_colind_in[wid, 0, sparseid]
                elif efc_J_in[wid, efcid, dof] == 0.0:
                    continue

                candidate = dof_treeid[dof]
                if candidate >= 0:
                    tree = candidate
                    break

        efc_tree_out[wid, efcid] = tree


@ek.func
def _mark_tree_edge(
    tree_tree_out: ek.array3d[ek.int32],
    wid: int,
    tree0_in: int,
    tree1_in: int,
):
    tree0 = tree0_in
    tree1 = tree1_in
    if (tree0 < 0) and (tree1 >= 0):
        tree0 = tree1
        tree1 = -1

    if tree0 >= 0:
        if (tree1 < 0) or (tree0 == tree1):
            tree_tree_out[wid, tree0, tree0] = ek.math.max(tree_tree_out[wid, tree0, tree0], 1)
        else:
            first = ek.math.min(tree0, tree1)
            second = ek.math.max(tree0, tree1)
            tree_tree_out[wid, first, second] = ek.math.max(tree_tree_out[wid, first, second], 1)
            tree_tree_out[wid, second, first] = ek.math.max(tree_tree_out[wid, second, first], 1)


@ek.kernel
def _tree_edges(
    nv: int,
    body_treeid: ek.array[ek.int32],
    jnt_dofadr: ek.array[ek.int32],
    dof_treeid: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    eq_type: ek.array[ek.int32],
    eq_obj1id: ek.array[ek.int32],
    eq_obj2id: ek.array[ek.int32],
    eq_objtype: ek.array[ek.int32],
    is_sparse: bool,
    nefc_in: ek.array[ek.int32],
    contact_geom_in: ek.array[ek.vec2i],
    efc_type_in: ek.array2d[ek.int32],
    efc_id_in: ek.array2d[ek.int32],
    efc_J_rownnz_in: ek.array2d[ek.int32],
    efc_J_rowadr_in: ek.array2d[ek.int32],
    efc_J_colind_in: ek.array3d[ek.int32],
    efc_J_in: ek.array3d[ek.float32],
    njmax_in: int,
    tree_tree_out: ek.array3d[ek.int32],
):
    wid, efcid = ek.tid()
    active_count = ek.math.min(njmax_in, nefc_in[wid])
    for efcid in range(0, active_count):
        efc_type = efc_type_in[wid, efcid]
        efc_id = efc_id_in[wid, efcid]
        tree0 = -1
        tree1 = -1
        use_generic = False

        if efc_type == ConstraintType.EQUALITY:
            eq_kind = eq_type[efc_id]
            if (eq_kind == EqType.CONNECT) or (eq_kind == EqType.WELD):
                body1 = eq_obj1id[efc_id]
                body2 = eq_obj2id[efc_id]
                if eq_objtype[efc_id] == ObjType.SITE:
                    body1 = site_bodyid[body1]
                    body2 = site_bodyid[body2]
                tree0 = body_treeid[body1]
                tree1 = body_treeid[body2]
            else:
                use_generic = True
        elif efc_type == ConstraintType.FRICTION_DOF:
            tree0 = dof_treeid[efc_id]
        elif efc_type == ConstraintType.LIMIT_JOINT:
            tree0 = dof_treeid[jnt_dofadr[efc_id]]
        elif (
            (efc_type == ConstraintType.CONTACT_FRICTIONLESS)
            or (efc_type == ConstraintType.CONTACT_PYRAMIDAL)
            or (efc_type == ConstraintType.CONTACT_ELLIPTIC)
        ):
            geom_pair = contact_geom_in[efc_id]
            geom1 = geom_pair[0]
            geom2 = geom_pair[1]
            if (geom1 >= 0) and (geom2 >= 0):
                tree0 = body_treeid[geom_bodyid[geom1]]
                tree1 = body_treeid[geom_bodyid[geom2]]
            else:
                use_generic = True
        else:
            use_generic = True

        if not use_generic:
            _mark_tree_edge(tree_tree_out, wid, tree0, tree1)
        else:
            first_tree = -1
            has_cross_edge = False
            count = nv
            rowadr = 0
            if is_sparse:
                count = efc_J_rownnz_in[wid, efcid]
                rowadr = efc_J_rowadr_in[wid, efcid]

            for index in range(0, count):
                dof = index
                if is_sparse:
                    sparseid = rowadr + index
                    dof = efc_J_colind_in[wid, 0, sparseid]
                elif efc_J_in[wid, efcid, dof] == 0.0:
                    continue

                tree = dof_treeid[dof]
                if tree >= 0:
                    if first_tree == -1:
                        first_tree = tree
                    elif tree != first_tree:
                        _mark_tree_edge(tree_tree_out, wid, first_tree, tree)
                        has_cross_edge = True

            if (first_tree >= 0) and (not has_cross_edge):
                _mark_tree_edge(tree_tree_out, wid, first_tree, first_tree)


@ek.kernel
def _flood_fill(
    ntree: int,
    tree_tree_in: ek.array3d[ek.int32],
    nisland_out: ek.array[ek.int32],
    tree_island_out: ek.array2d[ek.int32],
    stack_out: ek.array2d[ek.int32],
):
    wid = ek.tid()
    nisland = 0
    for treeid in range(0, ntree):
        if tree_island_out[wid, treeid] != -1:
            continue

        has_edge = False
        for neighbor in range(0, ntree):
            if tree_tree_in[wid, treeid, neighbor] != 0:
                has_edge = True
                break
        if not has_edge:
            continue

        stack_count = 0
        stack_out[wid, stack_count] = treeid
        stack_count = stack_count + 1

        while stack_count > 0:
            stack_count = stack_count - 1
            current = stack_out[wid, stack_count]
            if tree_island_out[wid, current] != -1:
                continue

            tree_island_out[wid, current] = nisland
            for neighbor in range(0, ntree):
                if tree_tree_in[wid, current, neighbor] == 0:
                    continue
                if tree_island_out[wid, neighbor] != -1:
                    continue
                stack_out[wid, stack_count] = neighbor
                stack_count = stack_count + 1

        nisland = nisland + 1
    nisland_out[wid] = nisland


@ek.kernel
def _init_dof_arrays(
    dof_island_out: ek.array2d[ek.int32],
    map_dof2idof_out: ek.array2d[ek.int32],
    map_idof2dof_out: ek.array2d[ek.int32],
    idof_islandid_out: ek.array2d[ek.int32],
):
    wid, dofid = ek.tid()
    dof_island_out[wid, dofid] = -1
    map_dof2idof_out[wid, dofid] = 0
    map_idof2dof_out[wid, dofid] = 0
    idof_islandid_out[wid, dofid] = -1


@ek.kernel
def _init_efc_arrays(
    efc_island_out: ek.array2d[ek.int32],
    map_efc2iefc_out: ek.array2d[ek.int32],
    map_iefc2efc_out: ek.array2d[ek.int32],
    iefc_islandid_out: ek.array2d[ek.int32],
    efc_tree_out: ek.array2d[ek.int32],
):
    wid, efcid = ek.tid()
    efc_island_out[wid, efcid] = -1
    map_efc2iefc_out[wid, efcid] = 0
    map_iefc2efc_out[wid, efcid] = 0
    iefc_islandid_out[wid, efcid] = -1
    efc_tree_out[wid, efcid] = -1


@ek.kernel
def _init_island_arrays(
    island_idofadr_out: ek.array2d[ek.int32],
    island_nv_out: ek.array2d[ek.int32],
    island_nefc_out: ek.array2d[ek.int32],
    island_ne_out: ek.array2d[ek.int32],
    island_nf_out: ek.array2d[ek.int32],
    island_iefcadr_out: ek.array2d[ek.int32],
    nidof_out: ek.array[ek.int32],
):
    wid, islandid = ek.tid()
    island_idofadr_out[wid, islandid] = 0
    island_nv_out[wid, islandid] = 0
    island_nefc_out[wid, islandid] = 0
    island_ne_out[wid, islandid] = 0
    island_nf_out[wid, islandid] = 0
    island_iefcadr_out[wid, islandid] = 0
    if islandid == 0:
        nidof_out[wid] = 0


@ek.kernel
def _gather_dof_arrays(
    qacc_in: ek.array2d[ek.float32],
    qacc_smooth_in: ek.array2d[ek.float32],
    qfrc_smooth_in: ek.array2d[ek.float32],
    nidof_in: ek.array[ek.int32],
    map_idof2dof_in: ek.array2d[ek.int32],
    iacc_out: ek.array2d[ek.float32],
    iacc_smooth_out: ek.array2d[ek.float32],
    ifrc_smooth_out: ek.array2d[ek.float32],
):
    wid, idofid = ek.tid()
    if idofid < nidof_in[wid]:
        dof = map_idof2dof_in[wid, idofid]
        iacc_out[wid, idofid] = qacc_in[wid, dof]
        iacc_smooth_out[wid, idofid] = qacc_smooth_in[wid, dof]
        ifrc_smooth_out[wid, idofid] = qfrc_smooth_in[wid, dof]


@ek.kernel
def _gather_efc_and_jacobian(
    is_sparse: bool,
    nefc_in: ek.array[ek.int32],
    efc_D_in: ek.array2d[ek.float32],
    efc_type_in: ek.array2d[ek.int32],
    efc_id_in: ek.array2d[ek.int32],
    efc_frictionloss_in: ek.array2d[ek.float32],
    efc_aref_in: ek.array2d[ek.float32],
    efc_J_in: ek.array3d[ek.float32],
    efc_J_rownnz_in: ek.array2d[ek.int32],
    efc_J_rowadr_in: ek.array2d[ek.int32],
    efc_J_colind_in: ek.array3d[ek.int32],
    iefc_J_rowadr_in: ek.array2d[ek.int32],
    njmax_in: int,
    map_iefc2efc_in: ek.array2d[ek.int32],
    map_idof2dof_in: ek.array2d[ek.int32],
    map_dof2idof_in: ek.array2d[ek.int32],
    nidof_in: ek.array[ek.int32],
    iefc_D_out: ek.array2d[ek.float32],
    iefc_type_out: ek.array2d[ek.int32],
    iefc_id_out: ek.array2d[ek.int32],
    iefc_frictionloss_out: ek.array2d[ek.float32],
    iefc_aref_out: ek.array2d[ek.float32],
    iefc_J_out: ek.array3d[ek.float32],
    iefc_J_colind_out: ek.array3d[ek.int32],
):
    wid, iefcid = ek.tid()
    active_count = ek.math.min(njmax_in, nefc_in[wid])
    if iefcid < active_count:
        efcid = map_iefc2efc_in[wid, iefcid]
        iefc_D_out[wid, iefcid] = efc_D_in[wid, efcid]
        iefc_type_out[wid, iefcid] = efc_type_in[wid, efcid]
        iefc_id_out[wid, iefcid] = efc_id_in[wid, efcid]
        iefc_frictionloss_out[wid, iefcid] = efc_frictionloss_in[wid, efcid]
        iefc_aref_out[wid, iefcid] = efc_aref_in[wid, efcid]

        if is_sparse:
            rownnz = efc_J_rownnz_in[wid, efcid]
            rowadr_in = efc_J_rowadr_in[wid, efcid]
            rowadr_out = iefc_J_rowadr_in[wid, iefcid]
            for index in range(0, rownnz):
                sparseid_in = rowadr_in + index
                sparseid_out = rowadr_out + index
                dof = efc_J_colind_in[wid, 0, sparseid_in]
                idof = map_dof2idof_in[wid, dof]
                iefc_J_out[wid, 0, sparseid_out] = efc_J_in[wid, 0, sparseid_in]
                iefc_J_colind_out[wid, 0, sparseid_out] = idof
        else:
            nid = nidof_in[wid]
            for idof in range(0, nid):
                dof = map_idof2dof_in[wid, idof]
                iefc_J_out[wid, iefcid, idof] = efc_J_in[wid, efcid, dof]


@ek.kernel
def _island_count_dofs(
    dof_treeid: ek.array[ek.int32],
    tree_island_in: ek.array2d[ek.int32],
    dof_island_out: ek.array2d[ek.int32],
    island_nv_out: ek.array2d[ek.int32],
):
    wid, dofid = ek.tid()
    treeid = dof_treeid[dofid]
    island_id = tree_island_in[wid, treeid]
    dof_island_out[wid, dofid] = island_id
    if island_id >= 0:
        ek.intrinsic.atomic_add(island_nv_out[wid], island_id, 1)


@ek.kernel
def _island_count_constraints(
    nefc_in: ek.array[ek.int32],
    njmax_in: int,
    efc_tree_in: ek.array2d[ek.int32],
    tree_island_in: ek.array2d[ek.int32],
    efc_type_in: ek.array2d[ek.int32],
    efc_island_out: ek.array2d[ek.int32],
    island_nefc_out: ek.array2d[ek.int32],
    island_ne_out: ek.array2d[ek.int32],
    island_nf_out: ek.array2d[ek.int32],
):
    wid, efcid = ek.tid()
    active_count = ek.math.min(njmax_in, nefc_in[wid])
    if efcid >= active_count:
        return
    efc_tree = efc_tree_in[wid, efcid]
    if efc_tree < 0:
        efc_island_out[wid, efcid] = -1
    else:
        island_id = tree_island_in[wid, efc_tree]
        efc_island_out[wid, efcid] = island_id
        if island_id >= 0:
            ek.intrinsic.atomic_add(island_nefc_out[wid], island_id, 1)
            efc_type = efc_type_in[wid, efcid]
            if efc_type == ConstraintType.EQUALITY:
                ek.intrinsic.atomic_add(island_ne_out[wid], island_id, 1)
            elif (efc_type == ConstraintType.FRICTION_DOF) or (efc_type == ConstraintType.FRICTION_TENDON):
                ek.intrinsic.atomic_add(island_nf_out[wid], island_id, 1)


@ek.kernel
def _island_map_dofs(
    nv: int,
    dof_island_in: ek.array2d[ek.int32],
    island_idofadr_in: ek.array2d[ek.int32],
    nidof_in: ek.array[ek.int32],
    island_nv_inout: ek.array2d[ek.int32],
    island_dofadr_out: ek.array2d[ek.int32],
    map_dof2idof_out: ek.array2d[ek.int32],
    map_idof2dof_out: ek.array2d[ek.int32],
    idof_islandid_out: ek.array2d[ek.int32],
    unconstrained_cnt_inout: ek.array2d[ek.int32],
):
    wid, dofid = ek.tid()
    dofid = ek.int32(dofid)
    nidof = nidof_in[wid]
    island_id = dof_island_in[wid, dofid]
    idof = ek.int32(0)
    if island_id >= 0:
        # Derive the local index from the stable DOF order. Atomic allocation
        # is not ordered on MUSA, while MuJoCo's mapping is deterministic.
        local_idx = ek.int32(0)
        for previous in range(nv):
            if previous < dofid and dof_island_in[wid, previous] == island_id:
                local_idx = local_idx + 1
        ek.intrinsic.atomic_add(island_nv_inout[wid], island_id, 1)
        idof = island_idofadr_in[wid, island_id] + local_idx
        idof_islandid_out[wid, idof] = island_id
    else:
        cnt = ek.int32(0)
        for previous in range(nv):
            if previous < dofid and dof_island_in[wid, previous] < 0:
                cnt = cnt + 1
        idof = nidof + cnt

    map_dof2idof_out[wid, dofid] = idof
    map_idof2dof_out[wid, idof] = dofid


@ek.kernel
def _island_min_dofadr(
    nv: int,
    dof_island_in: ek.array2d[ek.int32],
    island_dofadr_out: ek.array2d[ek.int32],
):
    worldid = ek.tid()
    for dofid in range(nv):
        islandid = dof_island_in[worldid, dofid]
        if islandid >= 0 and dofid < island_dofadr_out[worldid, islandid]:
            island_dofadr_out[worldid, islandid] = dofid


@ek.kernel
def _island_map_constraints(
    nefc_in: ek.array[ek.int32],
    njmax_in: int,
    efc_island_in: ek.array2d[ek.int32],
    island_iefcadr_in: ek.array2d[ek.int32],
    island_ne_in: ek.array2d[ek.int32],
    island_nf_in: ek.array2d[ek.int32],
    efc_type_in: ek.array2d[ek.int32],
    island_ne_mapped_inout: ek.array2d[ek.int32],
    island_nf_mapped_inout: ek.array2d[ek.int32],
    island_nother_mapped_inout: ek.array2d[ek.int32],
    island_nefc_inout: ek.array2d[ek.int32],
    map_efc2iefc_out: ek.array2d[ek.int32],
    map_iefc2efc_out: ek.array2d[ek.int32],
    iefc_islandid_out: ek.array2d[ek.int32],
):
    wid, efcid = ek.tid()
    active_count = ek.math.min(njmax_in, nefc_in[wid])
    if efcid >= active_count:
        return

    island_id = efc_island_in[wid, efcid]
    if island_id < 0:
        return

    efc_type = efc_type_in[wid, efcid]
    local_idx = 0
    iefcid = 0
    if efc_type == ConstraintType.EQUALITY:
        local_idx = ek.intrinsic.atomic_add(island_ne_mapped_inout[wid], island_id, 1)
        iefcid = island_iefcadr_in[wid, island_id] + local_idx
    elif (efc_type == ConstraintType.FRICTION_DOF) or (efc_type == ConstraintType.FRICTION_TENDON):
        local_idx = ek.intrinsic.atomic_add(island_nf_mapped_inout[wid], island_id, 1)
        iefcid = island_iefcadr_in[wid, island_id] + island_ne_in[wid, island_id] + local_idx
    else:
        local_idx = ek.intrinsic.atomic_add(island_nother_mapped_inout[wid], island_id, 1)
        iefcid = island_iefcadr_in[wid, island_id] + island_ne_in[wid, island_id] + island_nf_in[wid, island_id] + local_idx

    ek.intrinsic.atomic_add(island_nefc_inout[wid], island_id, 1)
    map_efc2iefc_out[wid, efcid] = iefcid
    map_iefc2efc_out[wid, iefcid] = efcid
    iefc_islandid_out[wid, iefcid] = island_id


@ek.kernel
def _island_map_constraints_serial(
    nefc_in: ek.array[ek.int32],
    njmax_in: int,
    efc_island_in: ek.array2d[ek.int32],
    island_iefcadr_in: ek.array2d[ek.int32],
    island_ne_in: ek.array2d[ek.int32],
    island_nf_in: ek.array2d[ek.int32],
    efc_type_in: ek.array2d[ek.int32],
    island_ne_mapped_inout: ek.array2d[ek.int32],
    island_nf_mapped_inout: ek.array2d[ek.int32],
    island_nother_mapped_inout: ek.array2d[ek.int32],
    island_nefc_inout: ek.array2d[ek.int32],
    map_efc2iefc_out: ek.array2d[ek.int32],
    map_iefc2efc_out: ek.array2d[ek.int32],
    iefc_islandid_out: ek.array2d[ek.int32],
):
    wid = ek.tid()
    active_count = ek.math.min(njmax_in, nefc_in[wid])
    efcid = 0
    while efcid < active_count:
        island_id = efc_island_in[wid, efcid]
        if island_id >= 0:
            efc_type = efc_type_in[wid, efcid]
            local_idx = 0
            iefcid = 0
            if efc_type == ConstraintType.EQUALITY:
                local_idx = island_ne_mapped_inout[wid, island_id]
                island_ne_mapped_inout[wid, island_id] = local_idx + 1
                iefcid = island_iefcadr_in[wid, island_id] + local_idx
            elif (efc_type == ConstraintType.FRICTION_DOF) or (efc_type == ConstraintType.FRICTION_TENDON):
                local_idx = island_nf_mapped_inout[wid, island_id]
                island_nf_mapped_inout[wid, island_id] = local_idx + 1
                iefcid = island_iefcadr_in[wid, island_id] + island_ne_in[wid, island_id] + local_idx
            else:
                local_idx = island_nother_mapped_inout[wid, island_id]
                island_nother_mapped_inout[wid, island_id] = local_idx + 1
                iefcid = (
                    island_iefcadr_in[wid, island_id]
                    + island_ne_in[wid, island_id]
                    + island_nf_in[wid, island_id]
                    + local_idx
                )
            island_nefc_inout[wid, island_id] = island_nefc_inout[wid, island_id] + 1
            map_efc2iefc_out[wid, efcid] = iefcid
            map_iefc2efc_out[wid, iefcid] = efcid
            iefc_islandid_out[wid, iefcid] = island_id
        efcid = efcid + 1


@ek.kernel
def _island_scan_sizes(
    nisland_in: ek.array[ek.int32],
    island_idofadr_out: ek.array2d[ek.int32],
    island_nv_inout: ek.array2d[ek.int32],
    island_nefc_inout: ek.array2d[ek.int32],
    island_iefcadr_out: ek.array2d[ek.int32],
    nidof_out: ek.array[ek.int32],
):
    wid = ek.tid()
    nisland = nisland_in[wid]
    if nisland == 0:
        nidof_out[wid] = 0
    else:
        island_idofadr_out[wid, 0] = 0
        island_iefcadr_out[wid, 0] = 0
        for islandid in range(1, nisland):
            island_idofadr_out[wid, islandid] = (
                island_idofadr_out[wid, islandid - 1] + island_nv_inout[wid, islandid - 1]
            )
            island_iefcadr_out[wid, islandid] = (
                island_iefcadr_out[wid, islandid - 1] + island_nefc_inout[wid, islandid - 1]
            )

        last_island = nisland - 1
        nidof_out[wid] = island_idofadr_out[wid, last_island] + island_nv_inout[wid, last_island]

        for islandid in range(0, island_nv_inout.shape[1]):
            if islandid < nisland:
                island_nv_inout[wid, islandid] = 0
                island_nefc_inout[wid, islandid] = 0


@ek.kernel
def _island_scan_sparse_rows(
    nisland_in: ek.array[ek.int32],
    efc_J_rownnz_in: ek.array2d[ek.int32],
    island_nefc_in: ek.array2d[ek.int32],
    island_iefcadr_in: ek.array2d[ek.int32],
    map_iefc2efc_in: ek.array2d[ek.int32],
    iefc_J_rownnz_out: ek.array2d[ek.int32],
    iefc_J_rowadr_out: ek.array2d[ek.int32],
):
    wid = ek.tid()
    nisland = nisland_in[wid]
    if nisland > 0:
        last_island = nisland - 1
        total_gathered_efc = island_iefcadr_in[wid, last_island] + island_nefc_in[wid, last_island]
        running_rowadr = 0
        for iefcid in range(0, total_gathered_efc):
            efcid = map_iefc2efc_in[wid, iefcid]
            rownnz = efc_J_rownnz_in[wid, efcid]
            iefc_J_rowadr_out[wid, iefcid] = running_rowadr
            iefc_J_rownnz_out[wid, iefcid] = rownnz
            running_rowadr = running_rowadr + rownnz


@ek.kernel
def _scatter_dof_arrays(
    qacc_smooth_in: ek.array2d[ek.float32],
    qfrc_smooth_in: ek.array2d[ek.float32],
    dof_island_in: ek.array2d[ek.int32],
    iacc_in: ek.array2d[ek.float32],
    ifrc_constraint_in: ek.array2d[ek.float32],
    iMa_in: ek.array2d[ek.float32],
    map_dof2idof_in: ek.array2d[ek.int32],
    scatter_Ma: bool,
    qacc_out: ek.array2d[ek.float32],
    qfrc_constraint_out: ek.array2d[ek.float32],
    Ma_out: ek.array2d[ek.float32],
):
    wid, dofid = ek.tid()
    if dof_island_in[wid, dofid] < 0:
        qacc_out[wid, dofid] = qacc_smooth_in[wid, dofid]
        qfrc_constraint_out[wid, dofid] = 0.0
        if scatter_Ma:
            Ma_out[wid, dofid] = qfrc_smooth_in[wid, dofid]
    else:
        idof = map_dof2idof_in[wid, dofid]
        qacc_out[wid, dofid] = iacc_in[wid, idof]
        qfrc_constraint_out[wid, dofid] = ifrc_constraint_in[wid, idof]
        if scatter_Ma:
            Ma_out[wid, dofid] = iMa_in[wid, idof]


@ek.kernel
def _scatter_efc_arrays(
    nefc_in: ek.array[ek.int32],
    njmax_in: int,
    map_iefc2efc_in: ek.array2d[ek.int32],
    iefc_force_in: ek.array2d[ek.float32],
    iefc_state_in: ek.array2d[ek.int32],
    efc_force_out: ek.array2d[ek.float32],
    efc_state_out: ek.array2d[ek.int32],
):
    wid, iefcid = ek.tid()
    active_count = ek.math.min(njmax_in, nefc_in[wid])
    if iefcid < active_count:
        efcid = map_iefc2efc_in[wid, iefcid]
        efc_force_out[wid, efcid] = iefc_force_in[wid, iefcid]
        efc_state_out[wid, efcid] = iefc_state_in[wid, iefcid]


def tree_edges(m: Model, d: Data, tree_tree: ek.array3d[ek.int32]) -> None:
    """Compute tree adjacency for active constraints."""
    device = _runtime_device(d)
    ek.memset_zero(tree_tree)
    ek.launch(
        _tree_edges,
        args=[
            int(m.nv),
            m.body_treeid,
            m.jnt_dofadr,
            m.dof_treeid,
            m.geom_bodyid,
            m.site_bodyid,
            m.eq_type,
            m.eq_obj1id,
            m.eq_obj2id,
            m.eq_objtype,
            bool(m.is_sparse),
            d.nefc,
            d.contact.geom,
            d.efc.type,
            d.efc.id,
            d.efc.J_rownnz,
            d.efc.J_rowadr,
            d.efc.J_colind,
            d.efc.J,
            int(d.njmax),
            tree_tree,
        ],
        device=device,
        dim=(int(d.nworld), int(d.njmax)),
    )


def _flood_fill_core(
    m: Model,
    d: Data,
    tree_tree: ek.array3d[ek.int32],
    stack: ek.array2d[ek.int32],
) -> None:
    device = _runtime_device(d)
    nworld = int(d.nworld)
    ntree = int(m.ntree)
    ek.launch(
        _flood_fill,
        args=[
            ntree,
            tree_tree,
            d.nisland,
            d.tree_island,
            stack,
        ],
        device=device,
        dim=nworld,
    )


def flood_fill(m: Model, d: Data, tree_tree: ek.array3d[ek.int32]) -> None:
    """Label connected tree components that participate in constraints."""
    device = _runtime_device(d)
    nworld = int(d.nworld)
    ntree = int(m.ntree)
    d.tree_island = ek.full((nworld, ntree), -1, dtype=ek.int32, device=device)
    stack = ek.empty((nworld, ntree * ntree), dtype=ek.int32, device=device)
    _flood_fill_core(m, d, tree_tree, stack)


def _island_core(
    m: Model,
    d: Data,
    tree_tree: ek.array3d[ek.int32],
    stack: ek.array2d[ek.int32],
) -> None:
    tree_edges(m, d, tree_tree)
    _flood_fill_core(m, d, tree_tree, stack)


def island(m: Model, d: Data) -> None:
    """Discover constraint islands."""
    device = _runtime_device(d)
    nworld = int(d.nworld)
    ntree = int(m.ntree)
    if ntree == 0:
        ek.memset_zero(d.nisland)
        return

    tree_tree = ek.zeros((nworld, ntree, ntree), dtype=ek.int32, device=device)
    d.tree_island = ek.full((nworld, ntree), -1, dtype=ek.int32, device=device)
    stack = ek.empty((nworld, ntree * ntree), dtype=ek.int32, device=device)
    _island_core(m, d, tree_tree, stack)




def _compute_island_mapping_core(
    m: Model,
    d: Data,
    *,
    efc_tree: ek.array2d[ek.int32],
    unconstrained_count: ek.array2d[ek.int32],
    ne_mapped: ek.array2d[ek.int32],
    nf_mapped: ek.array2d[ek.int32],
    nother_mapped: ek.array2d[ek.int32],
) -> None:
    device = _runtime_device(d)
    nworld = int(d.nworld)
    ntree = int(m.ntree)
    nv = int(m.nv)
    njmax = int(d.njmax)
    if ntree == 0 or nv == 0 or njmax == 0:
        return

    ek.launch(
        _init_island_arrays,
        args=[
            d.island_idofadr,
            d.island_nv,
            d.island_nefc,
            d.island_ne,
            d.island_nf,
            d.island_efcadr,
            d.nidof,
        ],
        device=device,
        dim=(nworld, ntree),
    )
    ek.launch(
        _init_dof_arrays,
        args=[
            d.dof_island,
            d.map_dof2idof,
            d.map_idof2dof,
            d.dof_islandid,
        ],
        device=device,
        dim=(nworld, nv),
    )

    ek.launch(
        _init_efc_arrays,
        args=[
            d.efc.island,
            d.map_efc2iefc,
            d.map_iefc2efc,
            d.efc_islandid,
            efc_tree,
        ],
        device=device,
        dim=(nworld, njmax),
    )
    ek.launch(
        _compute_efc_tree,
        args=[
            nv,
            m.body_treeid,
            m.jnt_dofadr,
            m.dof_treeid,
            m.geom_bodyid,
            m.site_bodyid,
            m.eq_type,
            m.eq_obj1id,
            m.eq_obj2id,
            m.eq_objtype,
            bool(m.is_sparse),
            d.nefc,
            d.contact.geom,
            d.efc.type,
            d.efc.id,
            d.efc.J,
            d.efc.J_rownnz,
            d.efc.J_rowadr,
            d.efc.J_colind,
            njmax,
            efc_tree,
        ],
        device=device,
        dim=(nworld, njmax),
    )
    ek.launch(
        _island_count_dofs,
        args=[m.dof_treeid, d.tree_island, d.dof_island, d.island_nv],
        device=device,
        dim=(nworld, nv),
    )
    ek.launch(
        _island_count_constraints,
        args=[
            d.nefc,
            njmax,
            efc_tree,
            d.tree_island,
            d.efc.type,
            d.efc.island,
            d.island_nefc,
            d.island_ne,
            d.island_nf,
        ],
        device=device,
        dim=(nworld, njmax),
    )
    ek.launch(
        _island_scan_sizes,
        args=[
            d.nisland,
            d.island_idofadr,
            d.island_nv,
            d.island_nefc,
            d.island_efcadr,
            d.nidof,
        ],
        device=device,
        dim=nworld,
    )

    ek.memset_zero(unconstrained_count)
    ek.fill(d.island_dofadr, nv)
    ek.launch(
        _island_map_dofs,
        args=[
            nv,
            d.dof_island,
            d.island_idofadr,
            d.nidof,
            d.island_nv,
            d.island_dofadr,
            d.map_dof2idof,
            d.map_idof2dof,
            d.dof_islandid,
            unconstrained_count,
        ],
        device=device,
        dim=(nworld, nv),
    )
    ek.launch(
        _island_min_dofadr,
        args=[nv, d.dof_island, d.island_dofadr],
        device=device,
        dim=nworld,
    )

    ek.memset_zero(ne_mapped)
    ek.memset_zero(nf_mapped)
    ek.memset_zero(nother_mapped)
    map_kernel = _island_map_constraints
    map_dim = (nworld, njmax)
    if nworld == 1:
        map_kernel = _island_map_constraints_serial
        map_dim = nworld
    ek.launch(
        map_kernel,
        args=[
            d.nefc,
            njmax,
            d.efc.island,
            d.island_efcadr,
            d.island_ne,
            d.island_nf,
            d.efc.type,
            ne_mapped,
            nf_mapped,
            nother_mapped,
            d.island_nefc,
            d.map_efc2iefc,
            d.map_iefc2efc,
            d.efc_islandid,
        ],
        device=device,
        dim=map_dim,
    )

    if bool(m.is_sparse):
        ek.launch(
            _island_scan_sparse_rows,
            args=[
                d.nisland,
                d.efc.J_rownnz,
                d.island_nefc,
                d.island_efcadr,
                d.map_iefc2efc,
                d.efc.iJ_rownnz,
                d.efc.iJ_rowadr,
            ],
            device=device,
            dim=nworld,
        )


def compute_island_mapping(m: Model, d: Data, ctx: object | None = None) -> None:
    """Compute DOF and constraint mappings for island-local solver arrays."""

    # The official ABI carries the solver context, but all mapping state lives in Data.
    del ctx

    device = _runtime_device(d)
    nworld = int(d.nworld)
    ntree = int(m.ntree)
    njmax = int(d.njmax)
    if ntree == 0 or int(m.nv) == 0 or njmax == 0:
        return
    _compute_island_mapping_core(
        m,
        d,
        efc_tree=ek.empty((nworld, njmax), dtype=ek.int32, device=device),
        unconstrained_count=ek.empty((nworld, 1), dtype=ek.int32, device=device),
        ne_mapped=ek.empty((nworld, ntree), dtype=ek.int32, device=device),
        nf_mapped=ek.empty((nworld, ntree), dtype=ek.int32, device=device),
        nother_mapped=ek.empty((nworld, ntree), dtype=ek.int32, device=device),
    )




def gather_island_inputs(m: Model, d: Data, ctx: object | None = None) -> None:
    """Gather global constraint and DOF arrays into island-local order."""

    # The official ABI carries the solver context, but gathered arrays live in Data.
    del ctx

    device = _runtime_device(d)
    nworld = int(d.nworld)
    nv = int(m.nv)
    njmax = int(d.njmax)
    if nv == 0 or njmax == 0:
        return

    ek.launch(
        _gather_efc_and_jacobian,
        args=[
            bool(m.is_sparse),
            d.nefc,
            d.efc.D,
            d.efc.type,
            d.efc.id,
            d.efc.frictionloss,
            d.efc.aref,
            d.efc.J,
            d.efc.J_rownnz,
            d.efc.J_rowadr,
            d.efc.J_colind,
            d.efc.iJ_rowadr,
            njmax,
            d.map_iefc2efc,
            d.map_idof2dof,
            d.map_dof2idof,
            d.nidof,
            d.efc.iD,
            d.efc.itype,
            d.efc.iid,
            d.efc.ifrictionloss,
            d.efc.iaref,
            d.efc.iJ,
            d.efc.iJ_colind,
        ],
        device=device,
        dim=(nworld, njmax),
    )
    ek.launch(
        _gather_dof_arrays,
        args=[
            d.qacc,
            d.qacc_smooth,
            d.qfrc_smooth,
            d.nidof,
            d.map_idof2dof,
            d.iqacc,
            d.iqacc_smooth,
            d.iqfrc_smooth,
        ],
        device=device,
        dim=(nworld, nv),
    )


def scatter_island_results(
    m: Model,
    d: Data,
    ctx: object | None = None,
    scatter_Ma: bool = False,
) -> None:
    """Scatter island-local solver outputs back to global Data arrays."""

    device = _runtime_device(d)
    nworld = int(d.nworld)
    nv = int(m.nv)
    njmax = int(d.njmax)
    Ma_in = d.efc.Ma
    if ctx is not None:
        Ma_in = getattr(ctx, "Ma")
    ek.launch(
        _scatter_dof_arrays,
        args=[
            d.qacc_smooth,
            d.qfrc_smooth,
            d.dof_island,
            d.iqacc,
            d.iqfrc_constraint,
            Ma_in,
            d.map_dof2idof,
            scatter_Ma,
            d.qacc,
            d.qfrc_constraint,
            d.efc.Ma,
        ],
        device=device,
        dim=(nworld, nv),
    )
    ek.launch(
        _scatter_efc_arrays,
        args=[
            d.nefc,
            njmax,
            d.map_iefc2efc,
            d.efc.iforce,
            d.efc.istate,
            d.efc.force,
            d.efc.state,
        ],
        device=device,
        dim=(nworld, njmax),
    )
