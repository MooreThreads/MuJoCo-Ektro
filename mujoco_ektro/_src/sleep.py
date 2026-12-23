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
from mujoco_ektro._src.types import EqType
from mujoco_ektro._src.types import DisableBit
from mujoco_ektro._src.types import EnableBit
from mujoco_ektro._src.types import MJ_MINAWAKE
from mujoco_ektro._src.types import ObjType
from mujoco_ektro._src.types import SleepPolicy
from mujoco_ektro._src.types import SleepState
from mujoco_ektro._src.types import WrapType


K_AWAKE_VAL = -(1 + MJ_MINAWAKE)


@ek.func
def _wake_tree(
    ntree: int,
    wid: int,
    treeid: int,
    wakeval: int,
    tree_asleep_out: ek.array2d[ek.int32],
) -> int:
    asleep_val = tree_asleep_out[wid, treeid]
    if asleep_val < 0:
        if wakeval < asleep_val:
            tree_asleep_out[wid, treeid] = wakeval
        return 0

    nwoke = 0
    current = treeid
    for _step in range(ntree + 1):
        next_tree = tree_asleep_out[wid, current]
        if next_tree < 0 or next_tree >= ntree:
            break
        tree_asleep_out[wid, current] = wakeval
        nwoke = nwoke + 1
        current = next_tree
        if current == treeid:
            break
    return nwoke


@ek.func
def _wake_tree_count(
    ntree: int,
    wid: int,
    treeid: int,
    tree_asleep_in: ek.array2d[ek.int32],
) -> int:
    if tree_asleep_in[wid, treeid] < 0:
        return 0

    nwoke = 0
    current = treeid
    for _step in range(ntree + 1):
        next_tree = tree_asleep_in[wid, current]
        if next_tree < 0 or next_tree >= ntree:
            break
        nwoke = nwoke + 1
        current = next_tree
        if current == treeid:
            break
    return nwoke


@ek.func
def _sleep_cycle(
    tree_asleep_out: ek.array2d[ek.int32],
    ntree: int,
    wid: int,
    treeid: int,
) -> int:
    if treeid < 0 or treeid >= ntree:
        return -1

    smallest = treeid
    current = treeid
    for _step in range(ntree + 1):
        next_tree = tree_asleep_out[wid, current]
        if next_tree < 0 or next_tree >= ntree:
            return -1
        if next_tree < smallest:
            smallest = next_tree
        current = next_tree
        if current == treeid:
            break
    return smallest


@ek.func
def _tree_can_sleep(
    nbody: int,
    body_treeid: ek.array[ek.int32],
    dof_length: ek.array[ek.float32],
    tree_dofadr: ek.array[ek.int32],
    tree_dofnum: ek.array[ek.int32],
    tree_sleep_policy: ek.array[ek.int32],
    qvel_in: ek.array2d[ek.float32],
    qfrc_applied_in: ek.array2d[ek.float32],
    xfrc_applied_in: ek.array2d[ek.spatial_vector],
    wid: int,
    treeid: int,
    sleep_tolerance: float,
) -> bool:
    if tree_sleep_policy[treeid] == SleepPolicy.AUTO_NEVER:
        return False

    for bodyid in range(nbody):
        if body_treeid[bodyid] == treeid:
            xfrc = xfrc_applied_in[wid, bodyid]
            for i in range(6):
                if xfrc[i] != 0.0:
                    return False

    dofadr = tree_dofadr[treeid]
    dofnum = tree_dofnum[treeid]
    for dof_offset in range(dofnum):
        if qfrc_applied_in[wid, dofadr + dof_offset] != 0.0:
            return False

    for dof_offset in range(dofnum):
        dofid = dofadr + dof_offset
        v = qvel_in[wid, dofid]
        if sleep_tolerance > 0.0:
            weighted = dof_length[dofid] * v
            if ek.math.abs(weighted) >= sleep_tolerance:
                return False
        elif v != 0.0:
            return False
    return True


@ek.func
def _tendon_limit_active(
    tendon_limited: ek.array[ek.int32],
    tendon_range: ek.array2d[ek.vec2],
    tendon_margin: ek.array2d[ek.float32],
    ten_length_in: ek.array2d[ek.float32],
    wid: int,
    tenid: int,
) -> bool:
    if tendon_limited[tenid] == 0:
        return False

    margin_wid = wid % tendon_margin.shape[0]
    range_wid = wid % tendon_range.shape[0]
    length = ten_length_in[wid, tenid]
    margin = tendon_margin[margin_wid, tenid]
    limit_range = tendon_range[range_wid, tenid]
    if length - limit_range[0] < margin:
        return True
    if limit_range[1] - length < margin:
        return True
    return False


@ek.func
def _wrap_tree(
    body_treeid: ek.array[ek.int32],
    jnt_bodyid: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    wrap_type: ek.array[ek.int32],
    wrap_objid: ek.array[ek.int32],
    wrapid: int,
) -> int:
    wrap_kind = wrap_type[wrapid]
    objid = wrap_objid[wrapid]
    treeid = -1
    if wrap_kind == WrapType.JOINT:
        treeid = body_treeid[jnt_bodyid[objid]]
    elif wrap_kind == WrapType.SITE:
        treeid = body_treeid[site_bodyid[objid]]
    elif wrap_kind == WrapType.SPHERE or wrap_kind == WrapType.CYLINDER:
        treeid = body_treeid[geom_bodyid[objid]]
    return treeid


@ek.func
def _tendon_wake_val(
    body_treeid: ek.array[ek.int32],
    jnt_bodyid: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    tendon_adr: ek.array[ek.int32],
    tendon_num: ek.array[ek.int32],
    wrap_type: ek.array[ek.int32],
    wrap_objid: ek.array[ek.int32],
    tree_awake_in: ek.array2d[ek.int32],
    wid: int,
    tenid: int,
    tree_asleep_out: ek.array2d[ek.int32],
) -> int:
    if tenid < 0:
        return 0

    wakeval = 0
    adr = tendon_adr[tenid]
    num = tendon_num[tenid]
    for i in range(num):
        treeid = _wrap_tree(body_treeid, jnt_bodyid, geom_bodyid, site_bodyid, wrap_type, wrap_objid, adr + i)
        if treeid >= 0 and tree_awake_in[wid, treeid] == SleepState.AWAKE:
            val = tree_asleep_out[wid, treeid]
            if wakeval == 0 or val < wakeval:
                wakeval = val
    return wakeval


@ek.func
def _wake_tendon_trees(
    ntree: int,
    body_treeid: ek.array[ek.int32],
    jnt_bodyid: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    tendon_adr: ek.array[ek.int32],
    tendon_num: ek.array[ek.int32],
    wrap_type: ek.array[ek.int32],
    wrap_objid: ek.array[ek.int32],
    tree_awake_in: ek.array2d[ek.int32],
    wid: int,
    tenid: int,
    wakeval: int,
    tree_asleep_out: ek.array2d[ek.int32],
    nwoke_out: ek.array[ek.int32],
):
    if tenid < 0:
        return

    adr = tendon_adr[tenid]
    num = tendon_num[tenid]
    for i in range(num):
        treeid = _wrap_tree(body_treeid, jnt_bodyid, geom_bodyid, site_bodyid, wrap_type, wrap_objid, adr + i)
        if treeid >= 0 and tree_awake_in[wid, treeid] == SleepState.ASLEEP:
            woke = _wake_tree(ntree, wid, treeid, wakeval, tree_asleep_out)
            if woke > 0:
                ek.intrinsic.atomic_add(nwoke_out, wid, woke)


@ek.kernel
def _zero_sleep_counters(
    ntree_awake_out: ek.array[ek.int32],
    nbody_awake_out: ek.array[ek.int32],
    nv_awake_out: ek.array[ek.int32],
):
    worldid = ek.tid()
    ntree_awake_out[worldid] = 0
    nbody_awake_out[worldid] = 0
    nv_awake_out[worldid] = 0


@ek.kernel
def _update_sleep_trees(
    tree_asleep_in: ek.array2d[ek.int32],
    ntree_awake_out: ek.array[ek.int32],
    tree_awake_out: ek.array2d[ek.int32],
):
    worldid, treeid = ek.tid()
    is_awake = 0
    if tree_asleep_in[worldid, treeid] < 0:
        is_awake = 1
    tree_awake_out[worldid, treeid] = is_awake
    if is_awake == 1:
        ek.intrinsic.atomic_add(ntree_awake_out, worldid, 1)


@ek.kernel
def _update_sleep_bodies(
    body_parentid: ek.array[ek.int32],
    body_rootid: ek.array[ek.int32],
    body_mocapid: ek.array[ek.int32],
    body_treeid: ek.array[ek.int32],
    tree_awake_in: ek.array2d[ek.int32],
    flg_staticawake: int,
    nbody_awake_out: ek.array[ek.int32],
    body_awake_out: ek.array2d[ek.int32],
    body_awake_ind_out: ek.array2d[ek.int32],
):
    worldid, bodyid = ek.tid()
    _ = body_parentid[0]
    tree = body_treeid[bodyid]
    state = SleepState.ASLEEP
    if tree < 0:
        root = body_rootid[bodyid]
        mocap = body_mocapid[root]
        state = SleepState.STATIC
        if mocap >= 0 or flg_staticawake != 0:
            state = SleepState.AWAKE
    elif tree_awake_in[worldid, tree] == 1:
        state = SleepState.AWAKE

    body_awake_out[worldid, bodyid] = state
    if state != SleepState.ASLEEP:
        idx = ek.intrinsic.atomic_add(nbody_awake_out, worldid, 1)
        body_awake_ind_out[worldid, idx] = bodyid


@ek.kernel
def _update_sleep_dofs(
    body_treeid: ek.array[ek.int32],
    dof_bodyid: ek.array[ek.int32],
    body_awake_in: ek.array2d[ek.int32],
    nv_awake_out: ek.array[ek.int32],
    dof_awake_ind_out: ek.array2d[ek.int32],
):
    worldid, dofid = ek.tid()
    bodyid = dof_bodyid[dofid]
    if body_treeid[bodyid] >= 0 and body_awake_in[worldid, bodyid] == SleepState.AWAKE:
        idx = ek.intrinsic.atomic_add(nv_awake_out, worldid, 1)
        dof_awake_ind_out[worldid, idx] = dofid


@ek.kernel
def _sweep_awake_trees(
    nbody: int,
    body_treeid: ek.array[ek.int32],
    dof_length: ek.array[ek.float32],
    tree_dofadr: ek.array[ek.int32],
    tree_dofnum: ek.array[ek.int32],
    tree_sleep_policy: ek.array[ek.int32],
    qvel_in: ek.array2d[ek.float32],
    qfrc_applied_in: ek.array2d[ek.float32],
    xfrc_applied_in: ek.array2d[ek.spatial_vector],
    opt_sleep_tolerance: ek.array[ek.float32],
    tree_asleep_out: ek.array2d[ek.int32],
):
    wid, treeid = ek.tid()
    asleep_val = tree_asleep_out[wid, treeid]
    if asleep_val < 0:
        tolerance = opt_sleep_tolerance[wid % opt_sleep_tolerance.shape[0]]
        if _tree_can_sleep(
            nbody,
            body_treeid,
            dof_length,
            tree_dofadr,
            tree_dofnum,
            tree_sleep_policy,
            qvel_in,
            qfrc_applied_in,
            xfrc_applied_in,
            wid,
            treeid,
            tolerance,
        ):
            if asleep_val < -1:
                tree_asleep_out[wid, treeid] = asleep_val + 1
        else:
            tree_asleep_out[wid, treeid] = K_AWAKE_VAL


@ek.kernel
def _wake_kernel(
    nbody: int,
    ntree: int,
    body_treeid: ek.array[ek.int32],
    dof_length: ek.array[ek.float32],
    tree_dofadr: ek.array[ek.int32],
    tree_dofnum: ek.array[ek.int32],
    tree_sleep_policy: ek.array[ek.int32],
    qvel_in: ek.array2d[ek.float32],
    qfrc_applied_in: ek.array2d[ek.float32],
    xfrc_applied_in: ek.array2d[ek.spatial_vector],
    tree_awake_in: ek.array2d[ek.int32],
    tree_asleep_out: ek.array2d[ek.int32],
    nwoke_out: ek.array[ek.int32],
):
    wid, treeid = ek.tid()
    if tree_asleep_out[wid, treeid] >= 0:
        can_sleep = _tree_can_sleep(
            nbody,
            body_treeid,
            dof_length,
            tree_dofadr,
            tree_dofnum,
            tree_sleep_policy,
            qvel_in,
            qfrc_applied_in,
            xfrc_applied_in,
            wid,
            treeid,
            0.0,
        )
        if tree_awake_in[wid, treeid] == SleepState.AWAKE or not can_sleep:
            woke = _wake_tree(ntree, wid, treeid, K_AWAKE_VAL, tree_asleep_out)
            if woke > 0:
                ek.intrinsic.atomic_add(nwoke_out, wid, woke)


@ek.kernel
def _wake_collision_kernel(
    ntree: int,
    body_treeid: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    tree_awake_in: ek.array2d[ek.int32],
    contact_geom_in: ek.array[ek.vec2i],
    contact_worldid_in: ek.array[ek.int32],
    nacon_in: ek.array[ek.int32],
    tree_asleep_original: ek.array2d[ek.int32],
    tree_asleep_out: ek.array2d[ek.int32],
    skip_out: ek.array[ek.int32],
):
    conid = ek.tid()
    if conid >= nacon_in[0]:
        return

    geom_pair = contact_geom_in[conid]
    geom1 = geom_pair[0]
    geom2 = geom_pair[1]
    if geom1 < 0 or geom2 < 0:
        return

    tree1 = body_treeid[geom_bodyid[geom1]]
    tree2 = body_treeid[geom_bodyid[geom2]]
    if tree1 < 0 or tree2 < 0:
        return

    wid = contact_worldid_in[conid]
    awake1 = tree_awake_in[wid, tree1]
    awake2 = tree_awake_in[wid, tree2]
    if awake1 == awake2:
        return

    sleeping_tree = tree2
    wakeval = tree_asleep_out[wid, tree1]
    if awake1 == SleepState.ASLEEP:
        sleeping_tree = tree1
        wakeval = tree_asleep_out[wid, tree2]

    woke = _wake_tree(ntree, wid, sleeping_tree, wakeval, tree_asleep_out)
    woke_original = _wake_tree_count(ntree, wid, sleeping_tree, tree_asleep_original)
    if woke_original > 0:
        ek.intrinsic.atomic_add(skip_out, 0, woke_original)
    elif woke > 0:
        ek.intrinsic.atomic_add(skip_out, 0, woke)


@ek.kernel
def _wake_tendon_kernel(
    ntree: int,
    ntendon: int,
    body_treeid: ek.array[ek.int32],
    jnt_bodyid: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    tendon_adr: ek.array[ek.int32],
    tendon_num: ek.array[ek.int32],
    tendon_limited: ek.array[ek.int32],
    tendon_range: ek.array2d[ek.vec2],
    tendon_margin: ek.array2d[ek.float32],
    wrap_type: ek.array[ek.int32],
    wrap_objid: ek.array[ek.int32],
    ten_length_in: ek.array2d[ek.float32],
    tree_awake_in: ek.array2d[ek.int32],
    tree_asleep_out: ek.array2d[ek.int32],
    nwoke_out: ek.array[ek.int32],
):
    wid, tenid = ek.tid()
    any_awake = 0
    wakeval = K_AWAKE_VAL
    adr = tendon_adr[tenid]
    num = tendon_num[tenid]

    for i in range(num):
        treeid = _wrap_tree(body_treeid, jnt_bodyid, geom_bodyid, site_bodyid, wrap_type, wrap_objid, adr + i)
        if treeid >= 0 and tree_awake_in[wid, treeid] == SleepState.AWAKE:
            any_awake = 1
            val = tree_asleep_out[wid, treeid]
            if val < wakeval:
                wakeval = val

    if any_awake == 1 and _tendon_limit_active(tendon_limited, tendon_range, tendon_margin, ten_length_in, wid, tenid):
        _wake_tendon_trees(
            ntree,
            body_treeid,
            jnt_bodyid,
            geom_bodyid,
            site_bodyid,
            tendon_adr,
            tendon_num,
            wrap_type,
            wrap_objid,
            tree_awake_in,
            wid,
            tenid,
            wakeval,
            tree_asleep_out,
            nwoke_out,
        )


@ek.kernel
def _wake_equality_kernel(
    ntree: int,
    neq: int,
    body_treeid: ek.array[ek.int32],
    jnt_bodyid: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    eq_type: ek.array[ek.int32],
    eq_obj1id: ek.array[ek.int32],
    eq_obj2id: ek.array[ek.int32],
    eq_objtype: ek.array[ek.int32],
    tendon_adr: ek.array[ek.int32],
    tendon_num: ek.array[ek.int32],
    wrap_type: ek.array[ek.int32],
    wrap_objid: ek.array[ek.int32],
    eq_active_in: ek.array2d[bool],
    tree_awake_in: ek.array2d[ek.int32],
    tree_asleep_out: ek.array2d[ek.int32],
    nwoke_out: ek.array[ek.int32],
):
    wid, eqid = ek.tid()
    if not eq_active_in[wid, eqid]:
        return

    eqtype = eq_type[eqid]
    id1 = eq_obj1id[eqid]
    id2 = eq_obj2id[eqid]
    if eqtype == EqType.CONNECT or eqtype == EqType.WELD or eqtype == EqType.JOINT:
        tree1 = -1
        tree2 = -1
        if eqtype == EqType.CONNECT or eqtype == EqType.WELD:
            if eq_objtype[eqid] == ObjType.BODY:
                tree1 = body_treeid[id1]
                tree2 = body_treeid[id2]
            else:
                tree1 = body_treeid[site_bodyid[id1]]
                tree2 = body_treeid[site_bodyid[id2]]
        elif eqtype == EqType.JOINT:
            if id1 >= 0:
                tree1 = body_treeid[jnt_bodyid[id1]]
            if id2 >= 0:
                tree2 = body_treeid[jnt_bodyid[id2]]

        state1 = SleepState.STATIC
        state2 = SleepState.STATIC
        if tree1 >= 0:
            state1 = tree_awake_in[wid, tree1]
        if tree2 >= 0:
            state2 = tree_awake_in[wid, tree2]

        if state1 != SleepState.ASLEEP and state2 != SleepState.ASLEEP:
            return
        if state1 == SleepState.STATIC or state2 == SleepState.STATIC:
            return
        if tree1 == tree2:
            return

        if state1 == SleepState.ASLEEP and state2 == SleepState.ASLEEP:
            cycle1 = _sleep_cycle(tree_asleep_out, ntree, wid, tree1)
            cycle2 = _sleep_cycle(tree_asleep_out, ntree, wid, tree2)
            if cycle1 != cycle2:
                woke1 = _wake_tree(ntree, wid, tree1, K_AWAKE_VAL, tree_asleep_out)
                woke2 = _wake_tree(ntree, wid, tree2, K_AWAKE_VAL, tree_asleep_out)
                if woke1 + woke2 > 0:
                    ek.intrinsic.atomic_add(nwoke_out, wid, woke1 + woke2)
        else:
            sleeping_tree = tree1
            if state1 != SleepState.ASLEEP:
                sleeping_tree = tree2
            woke = _wake_tree(ntree, wid, sleeping_tree, K_AWAKE_VAL, tree_asleep_out)
            if woke > 0:
                ek.intrinsic.atomic_add(nwoke_out, wid, woke)

    elif eqtype == EqType.TENDON:
        wake1 = _tendon_wake_val(
            body_treeid,
            jnt_bodyid,
            geom_bodyid,
            site_bodyid,
            tendon_adr,
            tendon_num,
            wrap_type,
            wrap_objid,
            tree_awake_in,
            wid,
            id1,
            tree_asleep_out,
        )
        wake2 = _tendon_wake_val(
            body_treeid,
            jnt_bodyid,
            geom_bodyid,
            site_bodyid,
            tendon_adr,
            tendon_num,
            wrap_type,
            wrap_objid,
            tree_awake_in,
            wid,
            id2,
            tree_asleep_out,
        )

        if wake1 < 0 or wake2 < 0:
            wakeval = K_AWAKE_VAL
            if wake1 < 0 and wake1 < wakeval:
                wakeval = wake1
            if wake2 < 0 and wake2 < wakeval:
                wakeval = wake2
            _wake_tendon_trees(
                ntree,
                body_treeid,
                jnt_bodyid,
                geom_bodyid,
                site_bodyid,
                tendon_adr,
                tendon_num,
                wrap_type,
                wrap_objid,
                tree_awake_in,
                wid,
                id1,
                wakeval,
                tree_asleep_out,
                nwoke_out,
            )
            _wake_tendon_trees(
                ntree,
                body_treeid,
                jnt_bodyid,
                geom_bodyid,
                site_bodyid,
                tendon_adr,
                tendon_num,
                wrap_type,
                wrap_objid,
                tree_awake_in,
                wid,
                id2,
                wakeval,
                tree_asleep_out,
                nwoke_out,
            )


@ek.kernel
def _check_island_can_sleep(
    ntree: int,
    nisland_in: ek.array[ek.int32],
    tree_asleep_in: ek.array2d[ek.int32],
    tree_island_in: ek.array2d[ek.int32],
    island_can_sleep_out: ek.array2d[ek.int32],
):
    worldid, treeid = ek.tid()
    nisland = nisland_in[worldid]
    island_id = tree_island_in[worldid, treeid]
    if island_id >= 0 and island_id < nisland:
        if tree_asleep_in[worldid, treeid] < -1:
            island_can_sleep_out[worldid, island_id] = 0


@ek.kernel
def _build_cycles(
    ntree: int,
    tree_dofadr: ek.array[ek.int32],
    tree_dofnum: ek.array[ek.int32],
    nisland_in: ek.array[ek.int32],
    tree_island_in: ek.array2d[ek.int32],
    island_can_sleep_in: ek.array2d[ek.int32],
    tree_asleep_out: ek.array2d[ek.int32],
    qvel_out: ek.array2d[ek.float32],
    qacc_out: ek.array2d[ek.float32],
    nslept_out: ek.array[ek.int32],
):
    worldid = ek.tid()
    num_islands = nisland_in[worldid]

    for island_id in range(num_islands):
        if island_can_sleep_in[worldid, island_id] == 1:
            first_tree = -1
            prev_tree = -1
            count = 0
            for treeid in range(ntree):
                if tree_island_in[worldid, treeid] == island_id:
                    if first_tree == -1:
                        first_tree = treeid
                    if prev_tree != -1:
                        tree_asleep_out[worldid, prev_tree] = treeid
                    prev_tree = treeid
                    count = count + 1

                    dofadr = tree_dofadr[treeid]
                    dofnum = tree_dofnum[treeid]
                    for dof_offset in range(dofnum):
                        qvel_out[worldid, dofadr + dof_offset] = 0.0
                        qacc_out[worldid, dofadr + dof_offset] = 0.0

            if first_tree != -1:
                tree_asleep_out[worldid, prev_tree] = first_tree
                nslept_out[worldid] = nslept_out[worldid] + count

    for treeid in range(ntree):
        island_id = tree_island_in[worldid, treeid]
        if island_id < 0 or island_id >= num_islands:
            if tree_asleep_out[worldid, treeid] == -1:
                tree_asleep_out[worldid, treeid] = treeid
                nslept_out[worldid] = nslept_out[worldid] + 1

            if tree_asleep_out[worldid, treeid] >= 0:
                dofadr = tree_dofadr[treeid]
                dofnum = tree_dofnum[treeid]
                for dof_offset in range(dofnum):
                    qvel_out[worldid, dofadr + dof_offset] = 0.0
                    qacc_out[worldid, dofadr + dof_offset] = 0.0


def _runtime_device(d: object) -> str:
    device = getattr(getattr(d, "qpos", None), "device", None)
    if device is None:
        raise ValueError("sleep runtime requires formal Data.qpos with an explicit device")
    return str(device)


def _is_ektro_array(value: object | None) -> bool:
    return isinstance(value, ek.EkArray)


def _new_int_workspace(shape: tuple[int, ...], *, fill: int, device: str):
    workspace = ek.empty(shape, dtype=ek.int32, device=device)
    ek.fill(workspace, fill)
    return workspace


def update_sleep(m, d, flg_staticawake: int = 0) -> None:
    """Computes sleeping arrays from tree_asleep."""

    device = _runtime_device(d)
    nworld = int(d.nworld)
    ek.launch(
        _zero_sleep_counters,
        args=[d.ntree_awake, d.nbody_awake, d.nv_awake],
        device=device,
        dim=nworld,
    )
    ek.launch(
        _update_sleep_trees,
        args=[d.tree_asleep, d.ntree_awake, d.tree_awake],
        device=device,
        dim=(nworld, int(m.ntree)),
    )
    ek.launch(
        _update_sleep_bodies,
        args=[
            m.body_parentid,
            m.body_rootid,
            m.body_mocapid,
            m.body_treeid,
            d.tree_awake,
            flg_staticawake,
            d.nbody_awake,
            d.body_awake,
            d.body_awake_ind,
        ],
        device=device,
        dim=(nworld, int(m.nbody)),
    )
    ek.launch(
        _update_sleep_dofs,
        args=[
            m.body_treeid,
            m.dof_bodyid,
            d.body_awake,
            d.nv_awake,
            d.dof_awake_ind,
        ],
        device=device,
        dim=(nworld, int(m.nv)),
    )


def update_sleep_trees(m, d) -> None:
    """Lightweight update of tree_awake only."""

    device = _runtime_device(d)
    nworld = int(d.nworld)
    ek.launch(
        _zero_sleep_counters,
        args=[d.ntree_awake, d.nbody_awake, d.nv_awake],
        device=device,
        dim=nworld,
    )
    ek.launch(
        _update_sleep_trees,
        args=[d.tree_asleep, d.ntree_awake, d.tree_awake],
        device=device,
        dim=(nworld, int(m.ntree)),
    )


def _wake_core(m, d, nwoke) -> None:
    device = _runtime_device(d)
    ek.memset_zero(nwoke)
    ek.launch(
        _wake_kernel,
        args=[
            int(m.nbody),
            int(m.ntree),
            m.body_treeid,
            m.dof_length,
            m.tree_dofadr,
            m.tree_dofnum,
            m.tree_sleep_policy,
            d.qvel,
            d.qfrc_applied,
            d.xfrc_applied,
            d.tree_awake,
            d.tree_asleep,
            nwoke,
        ],
        device=device,
        dim=(int(d.nworld), int(m.ntree)),
    )


def wake(m, d) -> None:
    """Wakes sleeping trees due to user changes or perturbations."""

    nwoke = ek.zeros((int(d.nworld),), dtype=ek.int32, device=_runtime_device(d))
    _wake_core(m, d, nwoke)




def _wake_collision_core(m, d, skip_out) -> None:
    device = _runtime_device(d)
    snapshot = getattr(d, "_tree_asleep_snapshot", None)
    if snapshot is None:
        raise ValueError("Data._tree_asleep_snapshot is required by sleep.wake_collision")
    ek.copy(snapshot, d.tree_asleep)
    ek.launch(
        _wake_collision_kernel,
        args=[
            int(m.ntree),
            m.body_treeid,
            m.geom_bodyid,
            d.tree_awake,
            d.contact.geom,
            d.contact.worldid,
            d.nacon,
            snapshot,
            d.tree_asleep,
            skip_out,
        ],
        device=device,
        dim=int(d.naconmax),
    )


def wake_collision(m, d, skip: object | None = None) -> None:
    """Wakes sleeping trees that touch awake trees."""

    device = _runtime_device(d)
    if skip is None:
        skip_out = ek.zeros((1,), dtype=ek.int32, device=device)
    elif _is_ektro_array(skip):
        skip_out = skip
    else:
        raise TypeError("sleep.wake_collision skip must be None or a formal Ektro int32 array")
    _wake_collision_core(m, d, skip_out)




def _wake_tendon_core(m, d, nwoke) -> None:

    if int(m.ntendon) == 0:
        return

    device = _runtime_device(d)
    ek.memset_zero(nwoke)
    ek.launch(
        _wake_tendon_kernel,
        args=[
            int(m.ntree),
            int(m.ntendon),
            m.body_treeid,
            m.jnt_bodyid,
            m.geom_bodyid,
            m.site_bodyid,
            m.tendon_adr,
            m.tendon_num,
            m.tendon_limited,
            m.tendon_range,
            m.tendon_margin,
            m.wrap_type,
            m.wrap_objid,
            d.ten_length,
            d.tree_awake,
            d.tree_asleep,
            nwoke,
        ],
        device=device,
        dim=(int(d.nworld), int(m.ntendon)),
    )


def wake_tendon(m, d) -> None:
    """Wakes sleeping trees with constrained tendons."""

    if int(m.ntendon) == 0:
        return
    nwoke = ek.zeros((int(d.nworld),), dtype=ek.int32, device=_runtime_device(d))
    _wake_tendon_core(m, d, nwoke)




def _wake_equality_core(m, d, nwoke) -> None:

    if int(m.neq) == 0:
        return

    device = _runtime_device(d)
    ek.memset_zero(nwoke)
    ek.launch(
        _wake_equality_kernel,
        args=[
            int(m.ntree),
            int(m.neq),
            m.body_treeid,
            m.jnt_bodyid,
            m.geom_bodyid,
            m.site_bodyid,
            m.eq_type,
            m.eq_obj1id,
            m.eq_obj2id,
            m.eq_objtype,
            m.tendon_adr,
            m.tendon_num,
            m.wrap_type,
            m.wrap_objid,
            d.eq_active,
            d.tree_awake,
            d.tree_asleep,
            nwoke,
        ],
        device=device,
        dim=(int(d.nworld), int(m.neq)),
    )


def wake_equality(m, d) -> None:
    """Wakes sleeping trees connected by equality constraints."""

    if int(m.neq) == 0:
        return
    nwoke = ek.zeros((int(d.nworld),), dtype=ek.int32, device=_runtime_device(d))
    _wake_equality_core(m, d, nwoke)




def _sleep_core(m, d, island_can_sleep: object, nslept: object) -> None:
    ntree = int(m.ntree)
    nworld = int(d.nworld)
    if ntree <= 0 or nworld <= 0:
        return

    device = _runtime_device(d)
    ek.launch(
        _sweep_awake_trees,
        args=[
            int(m.nbody),
            m.body_treeid,
            m.dof_length,
            m.tree_dofadr,
            m.tree_dofnum,
            m.tree_sleep_policy,
            d.qvel,
            d.qfrc_applied,
            d.xfrc_applied,
            m.opt.sleep_tolerance,
            d.tree_asleep,
        ],
        device=device,
        dim=(nworld, ntree),
    )

    ek.fill(island_can_sleep, 1)
    ek.memset_zero(nslept)
    ek.launch(
        _check_island_can_sleep,
        args=[ntree, d.nisland, d.tree_asleep, d.tree_island, island_can_sleep],
        device=device,
        dim=(nworld, ntree),
    )

    ek.launch(
        _build_cycles,
        args=[
            ntree,
            m.tree_dofadr,
            m.tree_dofnum,
            d.nisland,
            d.tree_island,
            island_can_sleep,
            d.tree_asleep,
            d.qvel,
            d.qacc,
            nslept,
        ],
        device=device,
        dim=nworld,
    )


def sleep(m, d) -> None:
    """Puts trees to sleep according to velocity tolerance."""

    ntree = int(m.ntree)
    nworld = int(d.nworld)
    if ntree <= 0 or nworld <= 0:
        return
    device = _runtime_device(d)
    island_can_sleep = _new_int_workspace((nworld, ntree), fill=1, device=device)
    nslept = ek.zeros((nworld,), dtype=ek.int32, device=device)
    _sleep_core(m, d, island_can_sleep, nslept)
