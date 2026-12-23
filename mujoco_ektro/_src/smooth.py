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

import weakref

import ektro as ek
from mujoco_ektro._src.math import PI
from mujoco_ektro._src.math import normalize_with_norm
from mujoco_ektro._src.math import quat_to_vel
from mujoco_ektro._src.support import contact_force_fn
from mujoco_ektro._src.support import jac_dof
from mujoco_ektro._src.util_misc import MJ_MAXVAL as UTIL_MJ_MAXVAL
from mujoco_ektro._src.util_misc import wrap as _wrap_geom
from mujoco_ektro._src.types import CamLightType
from mujoco_ektro._src.types import ConeType
from mujoco_ektro._src.types import Data
from mujoco_ektro._src.types import DisableBit
from mujoco_ektro._src.types import EqType
from mujoco_ektro._src.types import MJ_MINVAL
from mujoco_ektro._src.types import ObjType
from mujoco_ektro._src.types import JointType
from mujoco_ektro._src.types import Model
from mujoco_ektro._src.types import TrnType
from mujoco_ektro._src.types import WrapType
from mujoco_ektro._src.types import StaticModelMetadata
from mujoco_ektro._src.types import TileSet
from mujoco_ektro._src.types import vec10
from mujoco_ektro._src.types import vec11
from mujoco_ektro._src.types import vec5
from mujoco_ektro._src.warp_util import cache_kernel
from mujoco_ektro._src.warp_util import event_scope


_TRANSMISSION_MOMENT_NNZ_CACHE: dict[
    tuple[int, str, int], tuple[weakref.ReferenceType[Data], ek.EkArray]
] = {}


@ek.func
def _max_int(a: int, b: int) -> int:
    if a > b:
        return a
    return b


@ek.func
def _bool_to_int(flag: bool) -> int:
    if flag:
        return 1
    return 0


@ek.func
def _norm3_smooth(value: ek.vec3) -> ek.float32:
    return ek.math.sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2])


@ek.func
def _safe_div_smooth(num: ek.float32, den: ek.float32) -> ek.float32:
    if den != 0.0:
        return num / den
    return num / MJ_MINVAL


@ek.func
def _safe_div_vec3_smooth(num: ek.vec3, den: ek.float32) -> ek.vec3:
    if den != 0.0:
        return num / den
    return num / MJ_MINVAL


@ek.func
def _normalize3_smooth(value: ek.vec3) -> ek.vec3:
    norm = _norm3_smooth(value)
    if norm == 0.0:
        return value
    return value / norm


@ek.func
def _normalize4_smooth(value: ek.quat) -> ek.quat:
    norm = ek.math.length(value)
    if norm == 0.0:
        return ek.quat(1.0, 0.0, 0.0, 0.0)
    return value / norm


@ek.func
def _quat_inv_wxyz_smooth(q: ek.quat) -> ek.quat:
    return ek.quat(q[0], -q[1], -q[2], -q[3])


@ek.func
def _as_vec4_from_quat_smooth(q: ek.quat) -> ek.vec4:
    return ek.vec4(q[0], q[1], q[2], q[3])


@ek.func
def _quat_to_vel_wxyz_smooth(q: ek.quat) -> ek.vec3:
    return quat_to_vel(_as_vec4_from_quat_smooth(q))


@ek.func
def _mul_quat_wxyz_smooth(left: ek.quat, right: ek.quat) -> ek.quat:
    return ek.quat(
        left[0] * right[0] - left[1] * right[1] - left[2] * right[2] - left[3] * right[3],
        left[0] * right[1] + left[1] * right[0] + left[2] * right[3] - left[3] * right[2],
        left[0] * right[2] - left[1] * right[3] + left[2] * right[0] + left[3] * right[1],
        left[0] * right[3] + left[1] * right[2] - left[2] * right[1] + left[3] * right[0],
    )


@ek.func
def _quat_sub_wxyz_smooth(qa: ek.quat, qb: ek.quat) -> ek.vec3:
    qdif = _mul_quat_wxyz_smooth(_quat_inv_wxyz_smooth(qb), qa)
    return _quat_to_vel_wxyz_smooth(qdif)


@ek.func
def _axis_angle_to_quat_wxyz_smooth(axis: ek.vec3, angle: ek.float32) -> ek.quat:
    half_angle = angle * 0.5
    sin_half = ek.math.sin(half_angle)
    return ek.quat(ek.math.cos(half_angle), axis[0] * sin_half, axis[1] * sin_half, axis[2] * sin_half)


@ek.func
def _rot_vec_quat_wxyz_smooth(value: ek.vec3, quat: ek.quat) -> ek.vec3:
    qv = ek.vec3(quat[1], quat[2], quat[3])
    t = 2.0 * ek.math.cross(qv, value)
    return value + quat[0] * t + ek.math.cross(qv, t)


@ek.func
def _quat_to_mat_wxyz(q: ek.quat) -> ek.mat33:
    w = q[0]
    x = q[1]
    y = q[2]
    z = q[3]
    return ek.mat33(
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - w * z),
        2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),
        2.0 * (y * z + w * x),
        1.0 - 2.0 * (x * x + y * y),
    )


@ek.func
def _spatial_dot(left: ek.spatial_vector, right: ek.spatial_vector) -> ek.float32:
    return (
        left[0] * right[0]
        + left[1] * right[1]
        + left[2] * right[2]
        + left[3] * right[3]
        + left[4] * right[4]
        + left[5] * right[5]
    )


@ek.func
def _inert_vec_smooth(inertia: vec10, value: ek.spatial_vector) -> ek.spatial_vector:
    return ek.spatial_vector(
        inertia[0] * value[0] + inertia[3] * value[1] + inertia[4] * value[2] - inertia[8] * value[4] + inertia[7] * value[5],
        inertia[3] * value[0] + inertia[1] * value[1] + inertia[5] * value[2] + inertia[8] * value[3] - inertia[6] * value[5],
        inertia[4] * value[0] + inertia[5] * value[1] + inertia[2] * value[2] - inertia[7] * value[3] + inertia[6] * value[4],
        inertia[8] * value[1] - inertia[7] * value[2] + inertia[9] * value[3],
        inertia[6] * value[2] - inertia[8] * value[0] + inertia[9] * value[4],
        inertia[7] * value[0] - inertia[6] * value[1] + inertia[9] * value[5],
    )


@ek.func
def _inert_dot(inertia: vec10, left: ek.spatial_vector, right: ek.spatial_vector) -> ek.float32:
    buf0 = inertia[0] * left[0] + inertia[3] * left[1] + inertia[4] * left[2] - inertia[8] * left[4] + inertia[7] * left[5]
    buf1 = inertia[3] * left[0] + inertia[1] * left[1] + inertia[5] * left[2] + inertia[8] * left[3] - inertia[6] * left[5]
    buf2 = inertia[4] * left[0] + inertia[5] * left[1] + inertia[2] * left[2] - inertia[7] * left[3] + inertia[6] * left[4]
    buf3 = inertia[8] * left[1] - inertia[7] * left[2] + inertia[9] * left[3]
    buf4 = inertia[6] * left[2] - inertia[8] * left[0] + inertia[9] * left[4]
    buf5 = inertia[7] * left[0] - inertia[6] * left[1] + inertia[9] * left[5]
    return (
        right[0] * buf0
        + right[1] * buf1
        + right[2] * buf2
        + right[3] * buf3
        + right[4] * buf4
        + right[5] * buf5
    )


@ek.func
def _motion_cross(left: ek.spatial_vector, right: ek.spatial_vector) -> ek.spatial_vector:
    left_ang = ek.math.spatial_top(left)
    left_lin = ek.math.spatial_bottom(left)
    right_ang = ek.math.spatial_top(right)
    right_lin = ek.math.spatial_bottom(right)
    return ek.spatial_vector(
        ek.math.cross(left_ang, right_ang),
        ek.math.cross(left_lin, right_ang) + ek.math.cross(left_ang, right_lin),
    )


@ek.func
def _motion_cross_force(motion: ek.spatial_vector, force: ek.spatial_vector) -> ek.spatial_vector:
    motion_ang = ek.math.spatial_top(motion)
    motion_lin = ek.math.spatial_bottom(motion)
    force_ang = ek.math.spatial_top(force)
    force_lin = ek.math.spatial_bottom(force)
    return ek.spatial_vector(
        ek.math.cross(motion_ang, force_ang) + ek.math.cross(motion_lin, force_lin),
        ek.math.cross(motion_ang, force_lin),
    )


@ek.func
def _jac_dof_jacp_smooth(
    body_rootid: ek.array[ek.int32],
    body_isdofancestor: ek.array2d[ek.int32],
    subtree_com_in: ek.array2d[ek.vec3],
    cdof_in: ek.array2d[ek.spatial_vector],
    point: ek.vec3,
    bodyid: int,
    dofid: int,
    worldid: int,
) -> ek.vec3:
    if body_isdofancestor[bodyid, dofid] == 0:
        return ek.vec3(0.0, 0.0, 0.0)

    rootid = body_rootid[bodyid]
    offset = point - subtree_com_in[worldid, rootid]
    cdof = cdof_in[worldid, dofid]
    return ek.math.spatial_bottom(cdof) + ek.math.cross(ek.math.spatial_top(cdof), offset)


@ek.func
def _jac_dof_jacr_smooth(
    body_isdofancestor: ek.array2d[ek.int32],
    cdof_in: ek.array2d[ek.spatial_vector],
    bodyid: int,
    dofid: int,
    worldid: int,
) -> ek.vec3:
    if body_isdofancestor[bodyid, dofid] == 0:
        return ek.vec3(0.0, 0.0, 0.0)
    return ek.math.spatial_top(cdof_in[worldid, dofid])


@ek.func
def _accumulate_jac_dot_chain(
    body_parentid: ek.array[ek.int32],
    body_dofnum: ek.array[ek.int32],
    body_dofadr: ek.array[ek.int32],
    jnt_type: ek.array[ek.int32],
    jnt_dofadr: ek.array[ek.int32],
    dof_jntid: ek.array[ek.int32],
    ten_J_colind: ek.array[ek.int32],
    cdof_in: ek.array2d[ek.spatial_vector],
    cvel_in: ek.array2d[ek.spatial_vector],
    cdof_dot_in: ek.array2d[ek.spatial_vector],
    offset: ek.vec3,
    pvel_lin: ek.vec3,
    dpnt: ek.vec3,
    dvel: ek.vec3,
    bodyid: int,
    rowadr: int,
    rownnz: int,
    scale: ek.float32,
    worldid: int,
    ten_Jdot_out: ek.array2d[ek.float32],
):
    ptr = rownnz - 1
    bid = bodyid
    for _body_step in range(body_parentid.shape[0]):
        if bid <= 0:
            break
        bdofadr = body_dofadr[bid]
        bdofnum = body_dofnum[bid]
        for k_rev in range(bdofnum):
            dofid = bdofadr + bdofnum - 1 - k_rev
            while ptr >= 0:
                sparseid_scan = rowadr + ptr
                if ten_J_colind[sparseid_scan] <= dofid:
                    break
                ptr -= 1

            if ptr >= 0 and ten_J_colind[rowadr + ptr] == dofid:
                cdof = cdof_in[worldid, dofid]
                cdof_dot = cdof_dot_in[worldid, dofid]
                dofjntid = dof_jntid[dofid]
                jnttype = jnt_type[dofjntid]
                jntdofadr = jnt_dofadr[dofjntid]
                if jnttype == JointType.BALL or (jnttype == JointType.FREE and dofid >= jntdofadr + 3):
                    cdof_dot = _motion_cross(cvel_in[worldid, bid], cdof)

                cdof_ang = ek.math.spatial_top(cdof)
                cdof_lin = ek.math.spatial_bottom(cdof)
                cdof_dot_ang = ek.math.spatial_top(cdof_dot)
                cdof_dot_lin = ek.math.spatial_bottom(cdof_dot)
                jacp_dot = cdof_dot_lin + ek.math.cross(cdof_dot_ang, offset) + ek.math.cross(cdof_ang, pvel_lin)
                jacp = cdof_lin + ek.math.cross(cdof_ang, offset)
                value = (ek.math.dot(jacp_dot, dpnt) + ek.math.dot(jacp, dvel)) * scale
                if value != 0.0:
                    ek.intrinsic.atomic_add(ten_Jdot_out[worldid], rowadr + ptr, value)
        bid = body_parentid[bid]


@ek.func
def _accumulate_jac_chain(
    body_parentid: ek.array[ek.int32],
    body_dofnum: ek.array[ek.int32],
    body_dofadr: ek.array[ek.int32],
    ten_J_colind: ek.array[ek.int32],
    cdof_in: ek.array2d[ek.spatial_vector],
    offset: ek.vec3,
    vec: ek.vec3,
    bodyid: int,
    rowadr: int,
    rownnz: int,
    scale: ek.float32,
    worldid: int,
    ten_J_out: ek.array2d[ek.float32],
):
    ptr = rownnz - 1
    bid = bodyid
    for _body_step in range(body_parentid.shape[0]):
        if bid <= 0:
            break
        bdofadr = body_dofadr[bid]
        bdofnum = body_dofnum[bid]
        for k_rev in range(bdofnum):
            dofid = bdofadr + bdofnum - 1 - k_rev
            while ptr >= 0:
                sparseid_scan = rowadr + ptr
                if ten_J_colind[sparseid_scan] <= dofid:
                    break
                ptr -= 1

            if ptr >= 0 and ten_J_colind[rowadr + ptr] == dofid:
                cdof = cdof_in[worldid, dofid]
                cdof_ang = ek.math.spatial_top(cdof)
                cdof_lin = ek.math.spatial_bottom(cdof)
                jacp = cdof_lin + ek.math.cross(cdof_ang, offset)
                value = ek.math.dot(jacp, vec) * scale
                if value != 0.0:
                    ek.intrinsic.atomic_add(ten_J_out[worldid], rowadr + ptr, value)
        bid = body_parentid[bid]


@ek.kernel
def _kinematics_branch(
    qpos0: ek.array2d[ek.float32],
    body_parentid: ek.array[ek.int32],
    body_mocapid: ek.array[ek.int32],
    body_jntnum: ek.array[ek.int32],
    body_jntadr: ek.array[ek.int32],
    body_pos: ek.array2d[ek.vec3],
    body_quat: ek.array2d[ek.quat],
    jnt_type: ek.array[ek.int32],
    jnt_qposadr: ek.array[ek.int32],
    jnt_pos: ek.array2d[ek.vec3],
    jnt_axis: ek.array2d[ek.vec3],
    body_branches: ek.array[ek.int32],
    body_branch_start: ek.array[ek.int32],
    qpos_in: ek.array2d[ek.float32],
    mocap_pos_in: ek.array2d[ek.vec3],
    mocap_quat_in: ek.array2d[ek.quat],
    xpos_out: ek.array2d[ek.vec3],
    xquat_out: ek.array2d[ek.quat],
    xanchor_out: ek.array2d[ek.vec3],
    xaxis_out: ek.array2d[ek.vec3],
):
    wid, branchid = ek.tid()
    start = body_branch_start[branchid]
    end = body_branch_start[branchid + 1]
    qpos = qpos_in[wid]
    index = start
    while index < end:
        bodyid = body_branches[index]
        pid = body_parentid[bodyid]
        jntadr = body_jntadr[bodyid]
        jntnum = body_jntnum[bodyid]

        if jntnum == 1 and jnt_type[jntadr] == JointType.FREE:
            qadr = jnt_qposadr[jntadr]
            xpos_out[wid, bodyid] = ek.vec3(qpos[qadr], qpos[qadr + 1], qpos[qadr + 2])
            xquat_out[wid, bodyid] = _normalize4_smooth(
                ek.quat(qpos[qadr + 3], qpos[qadr + 4], qpos[qadr + 5], qpos[qadr + 6])
            )
            xanchor_out[wid, jntadr] = xpos_out[wid, bodyid]
            xaxis_out[wid, jntadr] = jnt_axis[wid % jnt_axis.shape[0], jntadr]
            index += 1
            continue

        body_wid = wid % body_pos.shape[0]
        jnt_pos_wid = wid % jnt_pos.shape[0]
        mocapid = body_mocapid[bodyid]
        xpos = body_pos[body_wid, bodyid]
        xquat = body_quat[wid % body_quat.shape[0], bodyid]
        if mocapid >= 0:
            xpos = mocap_pos_in[wid, mocapid]
            xquat = mocap_quat_in[wid, mocapid]

        if pid >= 0:
            parent_xquat = xquat_out[wid, pid]
            xpos = _rot_vec_quat_wxyz_smooth(xpos, parent_xquat) + xpos_out[wid, pid]
            xquat = _mul_quat_wxyz_smooth(parent_xquat, xquat)

        for _j in range(jntnum):
            qadr = jnt_qposadr[jntadr]
            jnt_axis_ = jnt_axis[wid % jnt_axis.shape[0], jntadr]
            xanchor = _rot_vec_quat_wxyz_smooth(jnt_pos[jnt_pos_wid, jntadr], xquat) + xpos
            xaxis = _rot_vec_quat_wxyz_smooth(jnt_axis_, xquat)
            jnt_type_ = jnt_type[jntadr]

            if jnt_type_ == JointType.BALL:
                qloc = _normalize4_smooth(ek.quat(qpos[qadr], qpos[qadr + 1], qpos[qadr + 2], qpos[qadr + 3]))
                xquat = _mul_quat_wxyz_smooth(xquat, qloc)
                xpos = xanchor - _rot_vec_quat_wxyz_smooth(jnt_pos[jnt_pos_wid, jntadr], xquat)
            elif jnt_type_ == JointType.SLIDE:
                xpos = xpos + xaxis * (qpos[qadr] - qpos0[wid % qpos0.shape[0], qadr])
            elif jnt_type_ == JointType.HINGE:
                qloc_ = _axis_angle_to_quat_wxyz_smooth(jnt_axis_, qpos[qadr] - qpos0[wid % qpos0.shape[0], qadr])
                xquat = _mul_quat_wxyz_smooth(xquat, qloc_)
                xpos = xanchor - _rot_vec_quat_wxyz_smooth(jnt_pos[jnt_pos_wid, jntadr], xquat)

            xanchor_out[wid, jntadr] = xanchor
            xaxis_out[wid, jntadr] = xaxis
            jntadr += 1

        xpos_out[wid, bodyid] = xpos
        xquat_out[wid, bodyid] = _normalize4_smooth(xquat)
        index += 1


@ek.kernel
def _compute_body_matrices(
    xquat_in: ek.array2d[ek.quat],
    xmat_out: ek.array2d[ek.mat33],
):
    wid, bodyid = ek.tid()
    xmat_out[wid, bodyid] = _quat_to_mat_wxyz(xquat_in[wid, bodyid])


@ek.kernel
def _compute_body_inertial_frames(
    body_ipos: ek.array2d[ek.vec3],
    body_iquat: ek.array2d[ek.quat],
    xpos_in: ek.array2d[ek.vec3],
    xquat_in: ek.array2d[ek.quat],
    xipos_out: ek.array2d[ek.vec3],
    ximat_out: ek.array2d[ek.mat33],
):
    wid, bodyid = ek.tid()
    ipos_wid = wid % body_ipos.shape[0]
    iquat_wid = wid % body_iquat.shape[0]
    xquat = xquat_in[wid, bodyid]
    xipos_out[wid, bodyid] = xpos_in[wid, bodyid] + _rot_vec_quat_wxyz_smooth(body_ipos[ipos_wid, bodyid], xquat)
    ximat_out[wid, bodyid] = _quat_to_mat_wxyz(_mul_quat_wxyz_smooth(xquat, body_iquat[iquat_wid, bodyid]))


@ek.kernel
def _geom_local_to_global(
    geom_bodyid: ek.array[ek.int32],
    geom_pos: ek.array2d[ek.vec3],
    geom_quat: ek.array2d[ek.quat],
    xpos_in: ek.array2d[ek.vec3],
    xquat_in: ek.array2d[ek.quat],
    geom_xpos_out: ek.array2d[ek.vec3],
    geom_xmat_out: ek.array2d[ek.mat33],
):
    wid, geomid = ek.tid()
    bodyid = geom_bodyid[geomid]
    # Fixed-base actors can be repositioned independently in each world.
    if bodyid == 0:
        return

    xpos = xpos_in[wid, bodyid]
    xquat = xquat_in[wid, bodyid]
    geom_wid = wid % geom_pos.shape[0]
    geom_xpos_out[wid, geomid] = xpos + _rot_vec_quat_wxyz_smooth(geom_pos[geom_wid, geomid], xquat)
    geom_xmat_out[wid, geomid] = _quat_to_mat_wxyz(_mul_quat_wxyz_smooth(xquat, geom_quat[wid % geom_quat.shape[0], geomid]))


@ek.kernel
def _site_local_to_global(
    site_bodyid: ek.array[ek.int32],
    site_pos: ek.array2d[ek.vec3],
    site_quat: ek.array2d[ek.quat],
    xpos_in: ek.array2d[ek.vec3],
    xquat_in: ek.array2d[ek.quat],
    site_xpos_out: ek.array2d[ek.vec3],
    site_xmat_out: ek.array2d[ek.mat33],
):
    wid, siteid = ek.tid()
    bodyid = site_bodyid[siteid]
    xpos = xpos_in[wid, bodyid]
    xquat = xquat_in[wid, bodyid]
    site_pos_wid = wid % site_pos.shape[0]
    site_quat_wid = wid % site_quat.shape[0]
    site_xpos_out[wid, siteid] = xpos + _rot_vec_quat_wxyz_smooth(site_pos[site_pos_wid, siteid], xquat)
    site_xmat_out[wid, siteid] = _quat_to_mat_wxyz(
        _mul_quat_wxyz_smooth(xquat, site_quat[site_quat_wid, siteid])
    )


@ek.kernel
def _subtree_com_init(
    body_mass: ek.array2d[ek.float32],
    xipos_in: ek.array2d[ek.vec3],
    subtree_com_out: ek.array2d[ek.vec3],
):
    wid, bodyid = ek.tid()
    subtree_com_out[wid, bodyid] = xipos_in[wid, bodyid] * body_mass[wid % body_mass.shape[0], bodyid]


@ek.kernel
def _subtree_com_acc(
    body_parentid: ek.array[ek.int32],
    subtree_com_in: ek.array2d[ek.vec3],
    body_tree_: ek.array[ek.int32],
    subtree_com_out: ek.array2d[ek.vec3],
):
    wid, nodeid = ek.tid()
    bodyid = body_tree_[nodeid]
    pid = body_parentid[bodyid]
    if bodyid != 0:
        ek.intrinsic.atomic_add(subtree_com_out[wid], pid, subtree_com_in[wid, bodyid])


@ek.kernel
def _subtree_div(
    body_subtreemass: ek.array2d[ek.float32],
    subtree_com_in: ek.array2d[ek.vec3],
    subtree_com_out: ek.array2d[ek.vec3],
):
    wid, bodyid = ek.tid()
    mass = body_subtreemass[wid % body_subtreemass.shape[0], bodyid]
    if mass != 0.0:
        subtree_com_out[wid, bodyid] = subtree_com_in[wid, bodyid] / mass


@ek.kernel
def _cinert(
    body_rootid: ek.array[ek.int32],
    body_mass: ek.array2d[ek.float32],
    body_inertia: ek.array2d[ek.vec3],
    xipos_in: ek.array2d[ek.vec3],
    ximat_in: ek.array2d[ek.mat33],
    subtree_com_in: ek.array2d[ek.vec3],
    cinert_out: ek.array2d[vec10],
):
    wid, bodyid = ek.tid()
    mass_wid = wid % body_mass.shape[0]
    inertia_wid = wid % body_inertia.shape[0]
    mat = ximat_in[wid, bodyid]
    inert = body_inertia[inertia_wid, bodyid]
    mass = body_mass[mass_wid, bodyid]
    dif = xipos_in[wid, bodyid] - subtree_com_in[wid, body_rootid[bodyid]]

    res = vec10()
    res[0] = mat[0, 0] * inert[0] * mat[0, 0] + mat[0, 1] * inert[1] * mat[0, 1] + mat[0, 2] * inert[2] * mat[0, 2]
    res[1] = mat[1, 0] * inert[0] * mat[1, 0] + mat[1, 1] * inert[1] * mat[1, 1] + mat[1, 2] * inert[2] * mat[1, 2]
    res[2] = mat[2, 0] * inert[0] * mat[2, 0] + mat[2, 1] * inert[1] * mat[2, 1] + mat[2, 2] * inert[2] * mat[2, 2]
    res[3] = mat[0, 0] * inert[0] * mat[1, 0] + mat[0, 1] * inert[1] * mat[1, 1] + mat[0, 2] * inert[2] * mat[1, 2]
    res[4] = mat[0, 0] * inert[0] * mat[2, 0] + mat[0, 1] * inert[1] * mat[2, 1] + mat[0, 2] * inert[2] * mat[2, 2]
    res[5] = mat[1, 0] * inert[0] * mat[2, 0] + mat[1, 1] * inert[1] * mat[2, 1] + mat[1, 2] * inert[2] * mat[2, 2]
    res[0] += mass * (dif[1] * dif[1] + dif[2] * dif[2])
    res[1] += mass * (dif[0] * dif[0] + dif[2] * dif[2])
    res[2] += mass * (dif[0] * dif[0] + dif[1] * dif[1])
    res[3] -= mass * dif[0] * dif[1]
    res[4] -= mass * dif[0] * dif[2]
    res[5] -= mass * dif[1] * dif[2]
    res[6] = mass * dif[0]
    res[7] = mass * dif[1]
    res[8] = mass * dif[2]
    res[9] = mass
    cinert_out[wid, bodyid] = res


@ek.kernel
def _cdof(
    body_rootid: ek.array[ek.int32],
    jnt_type: ek.array[ek.int32],
    jnt_dofadr: ek.array[ek.int32],
    jnt_bodyid: ek.array[ek.int32],
    xmat_in: ek.array2d[ek.mat33],
    xanchor_in: ek.array2d[ek.vec3],
    xaxis_in: ek.array2d[ek.vec3],
    subtree_com_in: ek.array2d[ek.vec3],
    cdof_out: ek.array2d[ek.spatial_vector],
):
    wid, jntid = ek.tid()
    bodyid = jnt_bodyid[jntid]
    dofid = jnt_dofadr[jntid]
    offset = subtree_com_in[wid, body_rootid[bodyid]] - xanchor_in[wid, jntid]
    jnt_type_ = jnt_type[jntid]
    if jnt_type_ == JointType.FREE:
        cdof_out[wid, dofid + 0] = ek.spatial_vector(0.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        cdof_out[wid, dofid + 1] = ek.spatial_vector(0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        cdof_out[wid, dofid + 2] = ek.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        xmat = ek.math.transpose(xmat_in[wid, bodyid])
        axis0 = ek.vec3(xmat[0, 0], xmat[0, 1], xmat[0, 2])
        axis1 = ek.vec3(xmat[1, 0], xmat[1, 1], xmat[1, 2])
        axis2 = ek.vec3(xmat[2, 0], xmat[2, 1], xmat[2, 2])
        lin0 = ek.math.cross(axis0, offset)
        lin1 = ek.math.cross(axis1, offset)
        lin2 = ek.math.cross(axis2, offset)
        cdof_out[wid, dofid + 3] = ek.spatial_vector(axis0[0], axis0[1], axis0[2], lin0[0], lin0[1], lin0[2])
        cdof_out[wid, dofid + 4] = ek.spatial_vector(axis1[0], axis1[1], axis1[2], lin1[0], lin1[1], lin1[2])
        cdof_out[wid, dofid + 5] = ek.spatial_vector(axis2[0], axis2[1], axis2[2], lin2[0], lin2[1], lin2[2])
        return

    if jnt_type_ == JointType.BALL:
        xmat = ek.math.transpose(xmat_in[wid, bodyid])
        axis0 = ek.vec3(xmat[0, 0], xmat[0, 1], xmat[0, 2])
        axis1 = ek.vec3(xmat[1, 0], xmat[1, 1], xmat[1, 2])
        axis2 = ek.vec3(xmat[2, 0], xmat[2, 1], xmat[2, 2])
        lin0 = ek.math.cross(axis0, offset)
        lin1 = ek.math.cross(axis1, offset)
        lin2 = ek.math.cross(axis2, offset)
        cdof_out[wid, dofid + 0] = ek.spatial_vector(axis0[0], axis0[1], axis0[2], lin0[0], lin0[1], lin0[2])
        cdof_out[wid, dofid + 1] = ek.spatial_vector(axis1[0], axis1[1], axis1[2], lin1[0], lin1[1], lin1[2])
        cdof_out[wid, dofid + 2] = ek.spatial_vector(axis2[0], axis2[1], axis2[2], lin2[0], lin2[1], lin2[2])
        return

    xaxis = xaxis_in[wid, jntid]
    if jnt_type_ == JointType.SLIDE:
        cdof_out[wid, dofid] = ek.spatial_vector(0.0, 0.0, 0.0, xaxis[0], xaxis[1], xaxis[2])
        return
    lin = ek.math.cross(xaxis, offset)
    cdof_out[wid, dofid] = ek.spatial_vector(xaxis[0], xaxis[1], xaxis[2], lin[0], lin[1], lin[2])


@ek.kernel
def _crb_accumulate(
    body_parentid: ek.array[ek.int32],
    crb_in: ek.array2d[vec10],
    body_tree_: ek.array[ek.int32],
    crb_out: ek.array2d[vec10],
):
    wid, nodeid = ek.tid()
    bodyid = body_tree_[nodeid]
    pid = body_parentid[bodyid]
    if pid == 0:
        return
    ek.intrinsic.atomic_add(crb_out[wid], pid, crb_in[wid, bodyid])


@ek.kernel
def _M(
    dof_bodyid: ek.array[ek.int32],
    dof_parentid: ek.array[ek.int32],
    dof_armature: ek.array2d[ek.float32],
    M_rownnz: ek.array[ek.int32],
    M_rowadr: ek.array[ek.int32],
    cdof_in: ek.array2d[ek.spatial_vector],
    crb_in: ek.array2d[vec10],
    M_out: ek.array2d[ek.float32],
):
    wid, dofid = ek.tid()
    bodyid = dof_bodyid[dofid]
    madr_ij = M_rowadr[dofid] + M_rownnz[dofid] - 1
    M_out[wid, madr_ij] = dof_armature[wid % dof_armature.shape[0], dofid]
    cdof_i = cdof_in[wid, dofid]
    inertia = crb_in[wid, bodyid]
    rownnz = M_rownnz[dofid]
    steps = 0
    while steps < rownnz:
        M_out[wid, madr_ij] += _inert_dot(inertia, cdof_i, cdof_in[wid, dofid])
        madr_ij -= 1
        dofid = dof_parentid[dofid]
        steps += 1


@ek.kernel
def _qLD_acc(
    M_rownnz: ek.array[ek.int32],
    M_rowadr: ek.array[ek.int32],
    qLD_updates_: ek.array[ek.vec3i],
    L_in: ek.array2d[ek.float32],
    L_out: ek.array2d[ek.float32],
):
    worldid, nodeid = ek.tid()
    update = qLD_updates_[nodeid]
    i = update[0]
    k = update[1]
    Madr_ki = update[2]
    Madr_i = M_rowadr[i]
    diag_k = M_rowadr[k] + M_rownnz[k] - 1
    tmp = L_out[worldid, Madr_ki] / L_out[worldid, diag_k]
    row_i = L_out[worldid]
    for j in range(M_rownnz[i]):
        value = L_in[worldid, M_rowadr[k] + j] * tmp
        ek.intrinsic.atomic_sub(row_i, Madr_i + j, value)
    L_out[worldid, Madr_ki] = tmp


@ek.kernel
def _qLDiag_div(
    M_rownnz: ek.array[ek.int32],
    M_rowadr: ek.array[ek.int32],
    L_in: ek.array2d[ek.float32],
    D_out: ek.array2d[ek.float32],
):
    worldid, dofid = ek.tid()
    diag_i = M_rowadr[dofid] + M_rownnz[dofid] - 1
    D_out[worldid, dofid] = 1.0 / L_in[worldid, diag_i]


@cache_kernel
def _qld_factorize_cooperative_kernel_builder(matrix_size):
    MATRIX_SIZE = ek.static(int(matrix_size))

    @ek.kernel
    def _qld_factorize_cooperative_kernel(
        qLD_block_adr: ek.array[ek.int32],
        M_in: ek.array2d[ek.float32],
        block_elemid: ek.array[ek.int32],
        block_dof: ek.array[ek.int32],
        L_out: ek.array2d[ek.float32],
    ):
        """Factor a shared-memory dense qLD block for any supported block size."""
        worldid, blockid = ek.intrinsic.workgroup_id()
        _, lid = ek.intrinsic.local_id()
        lanes = ek.int32(ek.tile.group_size())
        # Shared storage is a capacity class, not a model-size specialization.
        matrix = ek.intrinsic.shared_array(ek.float32, 2304)
        start = block_dof[blockid]
        block_base = qLD_block_adr[start]
        row_steps = (MATRIX_SIZE - lid + lanes - 1) // lanes
        for row_step in range(row_steps):
            row = lid + row_step * lanes
            for col in range(row + 1):
                flat = row * MATRIX_SIZE + col
                elemid = block_elemid[blockid * MATRIX_SIZE * MATRIX_SIZE + flat]
                value = ek.float32(0.0)
                if elemid >= 0 and elemid < M_in.shape[1]:
                    value = M_in[worldid, elemid]
                matrix[flat] = value
        ek.intrinsic.syncthreads()

        for col in range(MATRIX_SIZE):
            if lid == 0:
                diag = matrix[col * MATRIX_SIZE + col]
                diag_odd = ek.float32(0.0)
                for pair in range(col // 2):
                    even = matrix[col * MATRIX_SIZE + 2 * pair]
                    odd = matrix[col * MATRIX_SIZE + 2 * pair + 1]
                    diag = diag - even * even
                    diag_odd = diag_odd - odd * odd
                if col - 2 * (col // 2) == 1:
                    tail = matrix[col * MATRIX_SIZE + col - 1]
                    diag = diag - tail * tail
                matrix[col * MATRIX_SIZE + col] = ek.math.sqrt(diag + diag_odd)
            ek.intrinsic.syncthreads()
            first_row = col + 1 + lid
            update_steps = (MATRIX_SIZE - first_row + lanes - 1) // lanes
            for update_step in range(update_steps):
                row = first_row + update_step * lanes
                value = matrix[row * MATRIX_SIZE + col]
                value_odd = ek.float32(0.0)
                for pair in range(col // 2):
                    value = value - matrix[row * MATRIX_SIZE + 2 * pair] * matrix[col * MATRIX_SIZE + 2 * pair]
                    value_odd = value_odd - matrix[row * MATRIX_SIZE + 2 * pair + 1] * matrix[
                        col * MATRIX_SIZE + 2 * pair + 1
                    ]
                if col - 2 * (col // 2) == 1:
                    value = value - matrix[row * MATRIX_SIZE + col - 1] * matrix[col * MATRIX_SIZE + col - 1]
                matrix[row * MATRIX_SIZE + col] = (value + value_odd) / matrix[col * MATRIX_SIZE + col]
            ek.intrinsic.syncthreads()

        for row_step in range(row_steps):
            row = lid + row_step * lanes
            for col in range(row + 1):
                flat = row * MATRIX_SIZE + col
                L_out[worldid, block_base + flat] = matrix[flat]

    return _qld_factorize_cooperative_kernel

@cache_kernel
def _qld_solve_cooperative_kernel_builder(matrix_size):
    MATRIX_SIZE = ek.static(int(matrix_size))

    @ek.kernel
    def _qld_solve_cooperative_kernel(
        qLD_block_adr: ek.array[ek.int32],
        block_dof: ek.array[ek.int32],
        L_in: ek.array2d[ek.float32],
        y: ek.array2d[ek.float32],
        x_out: ek.array2d[ek.float32],
    ):
        """Solve one shared-memory dense qLD block for any supported block size."""
        worldid, blockid = ek.intrinsic.workgroup_id()
        _, lid = ek.intrinsic.local_id()
        lanes = ek.int32(ek.tile.group_size())
        # Shared storage is a capacity class, not a model-size specialization.
        matrix = ek.intrinsic.shared_array(ek.float32, 2304)
        vector = ek.intrinsic.shared_array(ek.float32, 48)
        start = block_dof[blockid]
        block_base = qLD_block_adr[start]
        load_steps = (MATRIX_SIZE * MATRIX_SIZE - lid + lanes - 1) // lanes
        for load_step in range(load_steps):
            flat = lid + load_step * lanes
            matrix[flat] = L_in[worldid, block_base + flat]
        vector_steps = (MATRIX_SIZE - lid + lanes - 1) // lanes
        for vector_step in range(vector_steps):
            index = lid + vector_step * lanes
            if index < MATRIX_SIZE:
                vector[index] = y[worldid, start + index]
        ek.intrinsic.syncthreads()

        # Triangular solves.  Lane zero advances the pivot and the other lanes update
        # independent rows, matching the cooperative solver Cholesky: leaving the
        # whole substitution on one lane makes it an O(m^2) shared-memory dependent
        # chain that dominates the kernel.
        for pivot in range(MATRIX_SIZE):
            if lid == 0:
                vector[pivot] = vector[pivot] / matrix[pivot * MATRIX_SIZE + pivot]
            ek.intrinsic.syncthreads()
            solved = vector[pivot]
            for lane_round in range(2):
                row = pivot + 1 + lid + lane_round * lanes
                if row < MATRIX_SIZE:
                    vector[row] = vector[row] - matrix[row * MATRIX_SIZE + pivot] * solved
            ek.intrinsic.syncthreads()
        for reverse in range(MATRIX_SIZE):
            pivot = MATRIX_SIZE - 1 - reverse
            if lid == 0:
                vector[pivot] = vector[pivot] / matrix[pivot * MATRIX_SIZE + pivot]
            ek.intrinsic.syncthreads()
            solved = vector[pivot]
            for lane_round in range(2):
                row = lid + lane_round * lanes
                if row < pivot:
                    vector[row] = vector[row] - matrix[pivot * MATRIX_SIZE + row] * solved
            ek.intrinsic.syncthreads()
        for vector_step in range(vector_steps):
            index = lid + vector_step * lanes
            if index < MATRIX_SIZE:
                x_out[worldid, start + index] = vector[index]

    return _qld_solve_cooperative_kernel

@cache_kernel
def _qld_factorize_solve_cooperative_kernel_builder(matrix_size):
    MATRIX_SIZE = ek.static(int(matrix_size))

    @ek.kernel
    def _qld_factorize_solve_cooperative_kernel(
        qLD_block_adr: ek.array[ek.int32],
        M_in: ek.array2d[ek.float32],
        block_elemid: ek.array[ek.int32],
        block_dof: ek.array[ek.int32],
        y: ek.array2d[ek.float32],
        x_out: ek.array2d[ek.float32],
        L_out: ek.array2d[ek.float32],
        store_factor: bool,
    ):
        """Factor and solve one shared-memory dense qLD block."""
        worldid, blockid = ek.intrinsic.workgroup_id()
        _, lid = ek.intrinsic.local_id()
        lanes = ek.int32(ek.tile.group_size())
        # Shared storage is a capacity class, not a model-size specialization.
        matrix = ek.intrinsic.shared_array(ek.float32, 2304)
        vector = ek.intrinsic.shared_array(ek.float32, 48)
        start = block_dof[blockid]
        block_base = qLD_block_adr[start]
        row_steps = (MATRIX_SIZE - lid + lanes - 1) // lanes
        for row_step in range(row_steps):
            row = lid + row_step * lanes
            for col in range(row + 1):
                flat = row * MATRIX_SIZE + col
                elemid = block_elemid[blockid * MATRIX_SIZE * MATRIX_SIZE + flat]
                value = ek.float32(0.0)
                if elemid >= 0 and elemid < M_in.shape[1]:
                    value = M_in[worldid, elemid]
                matrix[flat] = value
        vector_steps = (MATRIX_SIZE - lid + lanes - 1) // lanes
        for vector_step in range(vector_steps):
            index = lid + vector_step * lanes
            if index < MATRIX_SIZE:
                vector[index] = y[worldid, start + index]
        ek.intrinsic.syncthreads()

        for col in range(MATRIX_SIZE):
            if lid == 0:
                diag = matrix[col * MATRIX_SIZE + col]
                diag_odd = ek.float32(0.0)
                for pair in range(col // 2):
                    even = matrix[col * MATRIX_SIZE + 2 * pair]
                    odd = matrix[col * MATRIX_SIZE + 2 * pair + 1]
                    diag = diag - even * even
                    diag_odd = diag_odd - odd * odd
                if col - 2 * (col // 2) == 1:
                    tail = matrix[col * MATRIX_SIZE + col - 1]
                    diag = diag - tail * tail
                matrix[col * MATRIX_SIZE + col] = ek.math.sqrt(diag + diag_odd)
            ek.intrinsic.syncthreads()
            first_row = col + 1 + lid
            update_steps = (MATRIX_SIZE - first_row + lanes - 1) // lanes
            for update_step in range(update_steps):
                row = first_row + update_step * lanes
                value = matrix[row * MATRIX_SIZE + col]
                value_odd = ek.float32(0.0)
                for pair in range(col // 2):
                    value = value - matrix[row * MATRIX_SIZE + 2 * pair] * matrix[col * MATRIX_SIZE + 2 * pair]
                    value_odd = value_odd - matrix[row * MATRIX_SIZE + 2 * pair + 1] * matrix[
                        col * MATRIX_SIZE + 2 * pair + 1
                    ]
                if col - 2 * (col // 2) == 1:
                    value = value - matrix[row * MATRIX_SIZE + col - 1] * matrix[col * MATRIX_SIZE + col - 1]
                matrix[row * MATRIX_SIZE + col] = (value + value_odd) / matrix[col * MATRIX_SIZE + col]
            ek.intrinsic.syncthreads()

        # Triangular solves.  Lane zero advances the pivot and the other lanes update
        # independent rows, matching the cooperative solver Cholesky: leaving the
        # whole substitution on one lane makes it an O(m^2) shared-memory dependent
        # chain that dominates the kernel.
        for pivot in range(MATRIX_SIZE):
            if lid == 0:
                vector[pivot] = vector[pivot] / matrix[pivot * MATRIX_SIZE + pivot]
            ek.intrinsic.syncthreads()
            solved = vector[pivot]
            for lane_round in range(2):
                row = pivot + 1 + lid + lane_round * lanes
                if row < MATRIX_SIZE:
                    vector[row] = vector[row] - matrix[row * MATRIX_SIZE + pivot] * solved
            ek.intrinsic.syncthreads()
        for reverse in range(MATRIX_SIZE):
            pivot = MATRIX_SIZE - 1 - reverse
            if lid == 0:
                vector[pivot] = vector[pivot] / matrix[pivot * MATRIX_SIZE + pivot]
            ek.intrinsic.syncthreads()
            solved = vector[pivot]
            for lane_round in range(2):
                row = lid + lane_round * lanes
                if row < pivot:
                    vector[row] = vector[row] - matrix[pivot * MATRIX_SIZE + row] * solved
            ek.intrinsic.syncthreads()

        if store_factor:
            for row_step in range(row_steps):
                row = lid + row_step * lanes
                for col in range(row + 1):
                    flat = row * MATRIX_SIZE + col
                    L_out[worldid, block_base + flat] = matrix[flat]
        for vector_step in range(vector_steps):
            index = lid + vector_step * lanes
            if index < MATRIX_SIZE:
                x_out[worldid, start + index] = vector[index]

    return _qld_factorize_solve_cooperative_kernel

@cache_kernel
def _tile_cholesky_factorize_block(tile: TileSet):
    """Factor one packed dense diagonal block gathered from the CSR matrix."""
    TILE_SIZE = ek.static(int(tile.size))
    BLOCK_AREA = ek.static(int(tile.size) * int(tile.size))

    if int(tile.size) <= 32:
        @ek.kernel
        def kernel(
            qLD_block_adr: ek.array[ek.int32],
            M_in: ek.array2d[ek.float32],
            block_elemid: ek.array[ek.int32],
            block_dof: ek.array[ek.int32],
            L_out: ek.array2d[ek.float32],
        ):
            worldid, blockid = ek.tid()
            start = block_dof[blockid]
            elemid = ek.tile.load(block_elemid, shape=(BLOCK_AREA,), offset=blockid * BLOCK_AREA)
            block = ek.tile.load_indexed(M_in[worldid], elemid)
            factor = ek.tile.cholesky(
                ek.tile.reshape(block, (TILE_SIZE, TILE_SIZE)),
                fill_mode=ek.FillMode.LOWER,
            )
            ek.tile.store(
                L_out[worldid],
                ek.tile.reshape(factor, (BLOCK_AREA,)),
                offset=qLD_block_adr[start],
            )

        return kernel

    BLOCK_SIZE = ek.static(32)
    TAIL_SIZE = ek.static(int(tile.size) - 32)
    MAIN_AREA = ek.static(32 * 32)
    TAIL_MAIN_AREA = ek.static((int(tile.size) - 32) * 32)
    TAIL_AREA = ek.static((int(tile.size) - 32) * (int(tile.size) - 32))

    @ek.kernel
    def kernel(
        qLD_block_adr: ek.array[ek.int32],
        M_in: ek.array2d[ek.float32],
        block_elemid: ek.array[ek.int32],
        block_dof: ek.array[ek.int32],
        L_out: ek.array2d[ek.float32],
    ):
        worldid, blockid = ek.tid()
        start = block_dof[blockid]
        block_base = qLD_block_adr[start]

        # Load the complete CSR gather map once. All algebra below operates on
        # <=32x32 public tiles, while tile.view supplies the static sub-blocks.
        elemid = ek.tile.load(
            block_elemid,
            shape=(BLOCK_AREA,),
            offset=blockid * BLOCK_AREA,
            bounds_check=False,
        )
        block = ek.tile.load_indexed(M_in[worldid], elemid, bounds_check=True)
        dense = ek.tile.reshape(block, (TILE_SIZE, TILE_SIZE))

        a_00 = ek.tile.view(dense, offset=(0, 0), shape=(BLOCK_SIZE, BLOCK_SIZE))
        u_00 = ek.tile.cholesky(a_00, fill_mode=ek.FillMode.UPPER)
        ek.tile.store_strided(
            L_out[worldid],
            offset=block_base,
            stride=TILE_SIZE,
            tile=u_00,
            bounds_check=False,
        )

        a_10 = ek.tile.view(dense, offset=(BLOCK_SIZE, 0), shape=(TAIL_SIZE, BLOCK_SIZE))
        u_01 = ek.tile.lower_solve(ek.tile.transpose(u_00), ek.tile.transpose(a_10))
        ek.tile.store_strided(
            L_out[worldid],
            offset=block_base + BLOCK_SIZE,
            stride=TILE_SIZE,
            tile=u_01,
            bounds_check=False,
        )

        a_11 = ek.tile.view(dense, offset=(BLOCK_SIZE, BLOCK_SIZE), shape=(TAIL_SIZE, TAIL_SIZE))
        a_11 = ek.tile.map(ek.math.sub, a_11, ek.tile.matmul(ek.tile.transpose(u_01), u_01))
        u_11 = ek.tile.cholesky(a_11, fill_mode=ek.FillMode.UPPER)
        ek.tile.store_strided(
            L_out[worldid],
            offset=block_base + BLOCK_SIZE * TILE_SIZE + BLOCK_SIZE,
            stride=TILE_SIZE,
            tile=u_11,
            bounds_check=False,
        )

    return kernel


@cache_kernel
def _tile_cholesky_solve_block(tile: TileSet):
    """Solve one packed dense diagonal block."""
    TILE_SIZE = ek.static(int(tile.size))
    BLOCK_AREA = ek.static(int(tile.size) * int(tile.size))

    if int(tile.size) <= 32:
        @ek.kernel
        def kernel(
            qLD_block_adr: ek.array[ek.int32],
            block_dof: ek.array[ek.int32],
            L_in: ek.array2d[ek.float32],
            y: ek.array2d[ek.float32],
            x: ek.array2d[ek.float32],
        ):
            worldid, blockid = ek.tid()
            start = block_dof[blockid]
            factor_flat = ek.tile.load(
                L_in[worldid],
                shape=(BLOCK_AREA,),
                offset=qLD_block_adr[start],
                bounds_check=False,
            )
            factor = ek.tile.reshape(factor_flat, (TILE_SIZE, TILE_SIZE))
            rhs = ek.tile.load(y, shape=(TILE_SIZE,), offset=(worldid, start))
            sol = ek.tile.cholesky_solve(factor, rhs, fill_mode=ek.FillMode.LOWER)
            ek.tile.store(x, sol, offset=(worldid, start))

        return kernel

    BLOCK_SIZE = ek.static(32)
    TAIL_SIZE = ek.static(int(tile.size) - 32)
    MAIN_AREA = ek.static(32 * 32)
    TAIL_MAIN_AREA = ek.static((int(tile.size) - 32) * 32)
    TAIL_AREA = ek.static((int(tile.size) - 32) * (int(tile.size) - 32))

    @ek.kernel
    def kernel(
        qLD_block_adr: ek.array[ek.int32],
        block_dof: ek.array[ek.int32],
        L_in: ek.array2d[ek.float32],
        y: ek.array2d[ek.float32],
        x: ek.array2d[ek.float32],
    ):
        worldid, blockid = ek.tid()
        start = block_dof[blockid]
        block_base = qLD_block_adr[start]

        u_00 = ek.tile.load_strided(
            L_in[worldid],
            shape=(BLOCK_SIZE, BLOCK_SIZE),
            offset=block_base,
            stride=TILE_SIZE,
            bounds_check=False,
        )
        u_01 = ek.tile.load_strided(
            L_in[worldid],
            shape=(BLOCK_SIZE, TAIL_SIZE),
            offset=block_base + BLOCK_SIZE,
            stride=TILE_SIZE,
            bounds_check=False,
        )
        u_11 = ek.tile.load_strided(
            L_in[worldid],
            shape=(TAIL_SIZE, TAIL_SIZE),
            offset=block_base + BLOCK_SIZE * TILE_SIZE + BLOCK_SIZE,
            stride=TILE_SIZE,
            bounds_check=False,
        )

        l_00 = ek.tile.transpose(u_00)
        l_10 = ek.tile.transpose(u_01)
        l_11 = ek.tile.transpose(u_11)

        rhs_0 = ek.tile.load(y, shape=(BLOCK_SIZE,), offset=(worldid, start))
        y_0 = ek.tile.lower_solve(l_00, rhs_0)
        rhs_1 = ek.tile.load(y, shape=(TAIL_SIZE,), offset=(worldid, start + BLOCK_SIZE))
        rhs_1 = ek.tile.map(
            ek.math.sub,
            rhs_1,
            ek.tile.reshape(
                ek.tile.matmul(l_10, ek.tile.reshape(y_0, (BLOCK_SIZE, 1))),
                (TAIL_SIZE,),
            ),
        )
        y_1 = ek.tile.lower_solve(l_11, rhs_1)

        x_1 = ek.tile.upper_solve(ek.tile.transpose(l_11), y_1)
        rhs_0 = ek.tile.map(
            ek.math.sub,
            y_0,
            ek.tile.reshape(
                ek.tile.matmul(ek.tile.transpose(l_10), ek.tile.reshape(x_1, (TAIL_SIZE, 1))),
                (BLOCK_SIZE,),
            ),
        )
        x_0 = ek.tile.upper_solve(ek.tile.transpose(l_00), rhs_0)
        ek.tile.store(x, x_0, offset=(worldid, start))
        ek.tile.store(x, x_1, offset=(worldid, start + BLOCK_SIZE))

    return kernel


@cache_kernel
def _tile_cholesky_factorize_solve_block(tile: TileSet):
    """Factor and solve one packed dense diagonal block in a single launch."""
    TILE_SIZE = ek.static(int(tile.size))
    BLOCK_AREA = ek.static(int(tile.size) * int(tile.size))

    if int(tile.size) <= 32:
        @ek.kernel
        def kernel(
            qLD_block_adr: ek.array[ek.int32],
            M_in: ek.array2d[ek.float32],
            block_elemid: ek.array[ek.int32],
            block_dof: ek.array[ek.int32],
            y: ek.array2d[ek.float32],
            x: ek.array2d[ek.float32],
            L_out: ek.array2d[ek.float32],
        ):
            worldid, blockid = ek.tid()
            start = block_dof[blockid]
            elemid = ek.tile.load(block_elemid, shape=(BLOCK_AREA,), offset=blockid * BLOCK_AREA)
            block = ek.tile.load_indexed(M_in[worldid], elemid)
            factor = ek.tile.cholesky(
                ek.tile.reshape(block, (TILE_SIZE, TILE_SIZE)),
                fill_mode=ek.FillMode.LOWER,
            )
            ek.tile.store(
                L_out[worldid],
                ek.tile.reshape(factor, (BLOCK_AREA,)),
                offset=qLD_block_adr[start],
            )
            rhs = ek.tile.load(y, shape=(TILE_SIZE,), offset=(worldid, start))
            sol = ek.tile.cholesky_solve(factor, rhs, fill_mode=ek.FillMode.LOWER)
            ek.tile.store(x, sol, offset=(worldid, start))

        return kernel

    BLOCK_SIZE = ek.static(32)
    TAIL_SIZE = ek.static(int(tile.size) - 32)
    MAIN_AREA = ek.static(32 * 32)
    TAIL_MAIN_AREA = ek.static((int(tile.size) - 32) * 32)
    TAIL_AREA = ek.static((int(tile.size) - 32) * (int(tile.size) - 32))

    @ek.kernel
    def kernel(
        qLD_block_adr: ek.array[ek.int32],
        M_in: ek.array2d[ek.float32],
        block_elemid: ek.array[ek.int32],
        block_dof: ek.array[ek.int32],
        y: ek.array2d[ek.float32],
        x: ek.array2d[ek.float32],
        L_out: ek.array2d[ek.float32],
    ):
        worldid, blockid = ek.tid()
        start = block_dof[blockid]
        block_base = qLD_block_adr[start]
        elemid = ek.tile.load(
            block_elemid,
            shape=(BLOCK_AREA,),
            offset=blockid * BLOCK_AREA,
            bounds_check=False,
        )
        block = ek.tile.load_indexed(M_in[worldid], elemid, bounds_check=True)
        dense = ek.tile.reshape(block, (TILE_SIZE, TILE_SIZE))

        a_00 = ek.tile.view(dense, offset=(0, 0), shape=(BLOCK_SIZE, BLOCK_SIZE))
        u_00 = ek.tile.cholesky(a_00, fill_mode=ek.FillMode.UPPER)
        ek.tile.store_strided(
            L_out[worldid],
            offset=block_base,
            stride=TILE_SIZE,
            tile=u_00,
            bounds_check=False,
        )

        a_10 = ek.tile.view(dense, offset=(BLOCK_SIZE, 0), shape=(TAIL_SIZE, BLOCK_SIZE))
        u_01 = ek.tile.lower_solve(ek.tile.transpose(u_00), ek.tile.transpose(a_10))
        ek.tile.store_strided(
            L_out[worldid],
            offset=block_base + BLOCK_SIZE,
            stride=TILE_SIZE,
            tile=u_01,
            bounds_check=False,
        )

        a_11 = ek.tile.view(dense, offset=(BLOCK_SIZE, BLOCK_SIZE), shape=(TAIL_SIZE, TAIL_SIZE))
        a_11 = ek.tile.map(ek.math.sub, a_11, ek.tile.matmul(ek.tile.transpose(u_01), u_01))
        u_11 = ek.tile.cholesky(a_11, fill_mode=ek.FillMode.UPPER)
        ek.tile.store_strided(
            L_out[worldid],
            offset=block_base + BLOCK_SIZE * TILE_SIZE + BLOCK_SIZE,
            stride=TILE_SIZE,
            tile=u_11,
            bounds_check=False,
        )

        l_00 = ek.tile.transpose(u_00)
        l_10 = ek.tile.transpose(u_01)
        l_11 = ek.tile.transpose(u_11)

        rhs_0 = ek.tile.load(y, shape=(BLOCK_SIZE,), offset=(worldid, start))
        y_0 = ek.tile.lower_solve(l_00, rhs_0)
        rhs_1 = ek.tile.load(y, shape=(TAIL_SIZE,), offset=(worldid, start + BLOCK_SIZE))
        rhs_1 = ek.tile.map(
            ek.math.sub,
            rhs_1,
            ek.tile.reshape(
                ek.tile.matmul(l_10, ek.tile.reshape(y_0, (BLOCK_SIZE, 1))),
                (TAIL_SIZE,),
            ),
        )
        y_1 = ek.tile.lower_solve(l_11, rhs_1)

        x_1 = ek.tile.upper_solve(ek.tile.transpose(l_11), y_1)
        rhs_0 = ek.tile.map(
            ek.math.sub,
            y_0,
            ek.tile.reshape(
                ek.tile.matmul(ek.tile.transpose(l_10), ek.tile.reshape(x_1, (TAIL_SIZE, 1))),
                (BLOCK_SIZE,),
            ),
        )
        x_0 = ek.tile.upper_solve(ek.tile.transpose(l_00), rhs_0)
        ek.tile.store(x, x_0, offset=(worldid, start))
        ek.tile.store(x, x_1, offset=(worldid, start + BLOCK_SIZE))

    return kernel


@cache_kernel
def _solve_LD_sparse_fused(nv: int, nlevels: int):
    NV = ek.static(int(nv))
    NLEVELS = ek.static(int(nlevels))

    @ek.kernel
    def _solve_LD_sparse_fused_kernel(
        L: ek.array2d[ek.float32],
        D: ek.array2d[ek.float32],
        all_updates: ek.array[ek.vec3i],
        level_offsets: ek.array[ek.int32],
        y: ek.array2d[ek.float32],
        x_out: ek.array2d[ek.float32],
    ):
        worldid, _programid = ek.tid()
        dofid = 0
        while dofid < NV:
            x_out[worldid, dofid] = y[worldid, dofid]
            dofid = dofid + 1

        for level in range(NLEVELS):
            level_idx = NLEVELS - 1 - level
            level_offset = level_offsets[level_idx]
            level_size = level_offsets[level_idx + 1] - level_offset
            u = 0
            while u < level_size:
                update = all_updates[level_offset + u]
                i = update[0]
                k = update[1]
                Madr_ki = update[2]
                x_out[worldid, i] = x_out[worldid, i] - L[worldid, Madr_ki] * x_out[worldid, k]
                u = u + 1

        dofid = 0
        while dofid < NV:
            x_out[worldid, dofid] = x_out[worldid, dofid] * D[worldid, dofid]
            dofid = dofid + 1

        for level in range(NLEVELS):
            level_idx = level
            level_offset = level_offsets[level_idx]
            level_size = level_offsets[level_idx + 1] - level_offset
            u = 0
            while u < level_size:
                update = all_updates[level_offset + u]
                i = update[0]
                k = update[1]
                Madr_ki = update[2]
                x_out[worldid, k] = x_out[worldid, k] - L[worldid, Madr_ki] * x_out[worldid, i]
                u = u + 1

    return _solve_LD_sparse_fused_kernel


@cache_kernel
def _factor_solve_lu_sparse_fused(nv: int):
    @ek.kernel
    def _factor_solve_lu_sparse_fused_kernel(
        D_rownnz: ek.array[ek.int32],
        D_rowadr: ek.array[ek.int32],
        D_diag: ek.array[ek.int32],
        D_colind: ek.array[ek.int32],
        qfrc: ek.array2d[ek.float32],
        qacc_out: ek.array2d[ek.float32],
        qLU_out: ek.array2d[ek.float32],
    ):
        wid = ek.tid()

        for i in range(nv):
            qacc_out[wid, i] = ek.float32(D_rownnz[i])

        for rev in range(nv):
            i = nv - 1 - rev
            rem_i = ek.int32(qacc_out[wid, i])
            rowadr_i = D_rowadr[i]
            ii = rowadr_i + rem_i - 1
            qacc_out[wid, i] = ek.float32(rem_i - 1)
            LUii = qLU_out[wid, ii]

            for j in range(i):
                rem_j = ek.int32(qacc_out[wid, j])
                rowadr_j = D_rowadr[j]
                ji = rowadr_j + rem_j - 1
                if D_colind[ji] == i:
                    rem_j -= 1
                    qacc_out[wid, j] = ek.float32(rem_j)
                    LUji = qLU_out[wid, ji] / LUii
                    qLU_out[wid, ji] = LUji

                    icnt = rowadr_i
                    jcnt = rowadr_j
                    jend = rowadr_j + rem_j
                    for _pair in range(jend - rowadr_j):
                        if jcnt >= jend:
                            break
                        col_i = D_colind[icnt]
                        col_j = D_colind[jcnt]
                        if col_i == col_j:
                            qLU_out[wid, jcnt] -= qLU_out[wid, icnt] * LUji
                            icnt += 1
                            jcnt += 1
                        elif col_i > col_j:
                            jcnt += 1
                        else:
                            icnt += 1

        for rev in range(nv):
            i = nv - 1 - rev
            diag_i = D_diag[i]
            rowadr_i = D_rowadr[i]
            acc = qfrc[wid, i]
            for adr in range(rowadr_i + diag_i + 1, rowadr_i + D_rownnz[i]):
                col = D_colind[adr]
                acc -= qLU_out[wid, adr] * qacc_out[wid, col]
            qacc_out[wid, i] = acc

        for i in range(nv):
            diag_i = D_diag[i]
            rowadr_i = D_rowadr[i]
            acc = qacc_out[wid, i]
            for adr in range(rowadr_i, rowadr_i + diag_i):
                col = D_colind[adr]
                acc -= qLU_out[wid, adr] * qacc_out[wid, col]
            qacc_out[wid, i] = acc / qLU_out[wid, rowadr_i + diag_i]



    return _factor_solve_lu_sparse_fused_kernel


@ek.kernel
def _joint_tendon(
    jnt_qposadr: ek.array[ek.int32],
    jnt_dofadr: ek.array[ek.int32],
    ten_J_rownnz: ek.array[ek.int32],
    ten_J_rowadr: ek.array[ek.int32],
    ten_J_colind: ek.array[ek.int32],
    wrap_objid: ek.array[ek.int32],
    wrap_prm: ek.array[ek.float32],
    tendon_jnt_adr: ek.array[ek.int32],
    wrap_jnt_adr: ek.array[ek.int32],
    qpos_in: ek.array2d[ek.float32],
    ten_J_out: ek.array2d[ek.float32],
    ten_length_out: ek.array2d[ek.float32],
):
    wid, wrapid = ek.tid()

    tenid = tendon_jnt_adr[wrapid]
    wrapjntid = wrap_jnt_adr[wrapid]
    wrapobjid = wrap_objid[wrapjntid]
    prm = wrap_prm[wrapjntid]

    length = prm * qpos_in[wid, jnt_qposadr[wrapobjid]]
    ek.intrinsic.atomic_add(ten_length_out[wid], tenid, length)

    dofadr = jnt_dofadr[wrapobjid]
    rowadr = ten_J_rowadr[tenid]
    rownnz = ten_J_rownnz[tenid]
    k = 0
    while k < rownnz:
        sparseid = rowadr + k
        if ten_J_colind[sparseid] == dofadr:
            ten_J_out[wid, sparseid] = prm
            break
        k += 1


@ek.kernel
def _spatial_site_tendon(
    body_parentid: ek.array[ek.int32],
    body_rootid: ek.array[ek.int32],
    body_dofnum: ek.array[ek.int32],
    body_dofadr: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    ten_J_rownnz: ek.array[ek.int32],
    ten_J_rowadr: ek.array[ek.int32],
    ten_J_colind: ek.array[ek.int32],
    wrap_objid: ek.array[ek.int32],
    tendon_site_pair_adr: ek.array[ek.int32],
    wrap_site_pair_adr: ek.array[ek.int32],
    wrap_pulley_scale: ek.array[ek.float32],
    site_xpos_in: ek.array2d[ek.vec3],
    subtree_com_in: ek.array2d[ek.vec3],
    cdof_in: ek.array2d[ek.spatial_vector],
    ten_J_out: ek.array2d[ek.float32],
    ten_length_out: ek.array2d[ek.float32],
):
    wid, elementid = ek.tid()
    site_pair_adr = wrap_site_pair_adr[elementid]
    tenid = tendon_site_pair_adr[elementid]
    pulley_scale = wrap_pulley_scale[site_pair_adr]

    id0 = wrap_objid[site_pair_adr]
    id1 = wrap_objid[site_pair_adr + 1]
    pnt0 = site_xpos_in[wid, id0]
    pnt1 = site_xpos_in[wid, id1]
    diff = pnt1 - pnt0
    length = _norm3_smooth(diff)
    vec = diff
    if length != 0.0:
        vec = diff / length
    ek.intrinsic.atomic_add(ten_length_out[wid], tenid, length * pulley_scale)

    if length < MJ_MINVAL:
        vec = ek.vec3(1.0, 0.0, 0.0)

    body0 = site_bodyid[id0]
    body1 = site_bodyid[id1]
    if body0 == body1:
        return

    rownnz = ten_J_rownnz[tenid]
    rowadr = ten_J_rowadr[tenid]
    offset0 = pnt0 - subtree_com_in[wid, body_rootid[body0]]
    offset1 = pnt1 - subtree_com_in[wid, body_rootid[body1]]
    _accumulate_jac_chain(
        body_parentid,
        body_dofnum,
        body_dofadr,
        ten_J_colind,
        cdof_in,
        offset0,
        vec,
        body0,
        rowadr,
        rownnz,
        -pulley_scale,
        wid,
        ten_J_out,
    )
    _accumulate_jac_chain(
        body_parentid,
        body_dofnum,
        body_dofadr,
        ten_J_colind,
        cdof_in,
        offset1,
        vec,
        body1,
        rowadr,
        rownnz,
        pulley_scale,
        wid,
        ten_J_out,
    )


@ek.kernel
def _spatial_geom_tendon(
    body_parentid: ek.array[ek.int32],
    body_rootid: ek.array[ek.int32],
    body_dofnum: ek.array[ek.int32],
    body_dofadr: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    geom_size: ek.array2d[ek.vec3],
    site_bodyid: ek.array[ek.int32],
    ten_J_rownnz: ek.array[ek.int32],
    ten_J_rowadr: ek.array[ek.int32],
    ten_J_colind: ek.array[ek.int32],
    wrap_type: ek.array[ek.int32],
    wrap_objid: ek.array[ek.int32],
    wrap_prm: ek.array[ek.float32],
    tendon_geom_adr: ek.array[ek.int32],
    wrap_geom_adr: ek.array[ek.int32],
    wrap_pulley_scale: ek.array[ek.float32],
    geom_xpos_in: ek.array2d[ek.vec3],
    geom_xmat_in: ek.array2d[ek.mat33],
    site_xpos_in: ek.array2d[ek.vec3],
    subtree_com_in: ek.array2d[ek.vec3],
    cdof_in: ek.array2d[ek.spatial_vector],
    ten_J_out: ek.array2d[ek.float32],
    ten_length_out: ek.array2d[ek.float32],
    wrap_geom_xpos_out: ek.array2d[ek.spatial_vector],
):
    wid, elementid = ek.tid()

    wrap_adr = wrap_geom_adr[elementid]
    tenid = tendon_geom_adr[elementid]
    pulley_scale = wrap_pulley_scale[wrap_adr]

    site0_id = wrap_objid[wrap_adr - 1]
    geom_id = wrap_objid[wrap_adr]
    site1_id = wrap_objid[wrap_adr + 1]
    site_pnt0 = site_xpos_in[wid, site0_id]
    site_pnt1 = site_xpos_in[wid, site1_id]
    geom_pos = geom_xpos_in[wid, geom_id]
    geom_mat = geom_xmat_in[wid, geom_id]
    geom_radius = geom_size[wid % geom_size.shape[0], geom_id][0]
    geom_type = wrap_type[wrap_adr]

    # find wrap object sidesite (if it exists)
    sideid = ek.int32(ek.math.round(wrap_prm[wrap_adr]))
    side = ek.vec3(UTIL_MJ_MAXVAL, UTIL_MJ_MAXVAL, UTIL_MJ_MAXVAL)
    if sideid >= 0:
        side = site_xpos_in[wid, sideid]

    geom_length, geom_pnt0, geom_pnt1 = _wrap_geom(
        site_pnt0,
        site_pnt1,
        geom_pos,
        geom_mat,
        geom_radius,
        geom_type,
        side,
    )
    wrap_geom_xpos_out[wid, elementid] = ek.spatial_vector(
        geom_pnt0[0],
        geom_pnt0[1],
        geom_pnt0[2],
        geom_pnt1[0],
        geom_pnt1[1],
        geom_pnt1[2],
    )

    rownnz = ten_J_rownnz[tenid]
    rowadr = ten_J_rowadr[tenid]
    body_site0 = site_bodyid[site0_id]
    body_geom = geom_bodyid[geom_id]
    body_site1 = site_bodyid[site1_id]

    if geom_length >= 0.0:
        diff_site_geom = geom_pnt0 - site_pnt0
        len_site_geom = _norm3_smooth(diff_site_geom)
        vec_site_geom = diff_site_geom
        if len_site_geom != 0.0:
            vec_site_geom = diff_site_geom / len_site_geom

        diff_geom_site = site_pnt1 - geom_pnt1
        len_geom_site = _norm3_smooth(diff_geom_site)
        vec_geom_site = diff_geom_site
        if len_geom_site != 0.0:
            vec_geom_site = diff_geom_site / len_geom_site

        total_length = len_site_geom + geom_length + len_geom_site
        if total_length != 0.0:
            ek.intrinsic.atomic_add(ten_length_out[wid], tenid, total_length * pulley_scale)

        if len_site_geom < MJ_MINVAL:
            vec_site_geom = ek.vec3(1.0, 0.0, 0.0)
        if len_geom_site < MJ_MINVAL:
            vec_geom_site = ek.vec3(1.0, 0.0, 0.0)

        if body_site0 != body_geom:
            offset_site0 = site_pnt0 - subtree_com_in[wid, body_rootid[body_site0]]
            offset_geom0 = geom_pnt0 - subtree_com_in[wid, body_rootid[body_geom]]
            _accumulate_jac_chain(
                body_parentid,
                body_dofnum,
                body_dofadr,
                ten_J_colind,
                cdof_in,
                offset_site0,
                vec_site_geom,
                body_site0,
                rowadr,
                rownnz,
                -pulley_scale,
                wid,
                ten_J_out,
            )
            _accumulate_jac_chain(
                body_parentid,
                body_dofnum,
                body_dofadr,
                ten_J_colind,
                cdof_in,
                offset_geom0,
                vec_site_geom,
                body_geom,
                rowadr,
                rownnz,
                pulley_scale,
                wid,
                ten_J_out,
            )

        if body_geom != body_site1:
            offset_geom1 = geom_pnt1 - subtree_com_in[wid, body_rootid[body_geom]]
            offset_site1 = site_pnt1 - subtree_com_in[wid, body_rootid[body_site1]]
            _accumulate_jac_chain(
                body_parentid,
                body_dofnum,
                body_dofadr,
                ten_J_colind,
                cdof_in,
                offset_geom1,
                vec_geom_site,
                body_geom,
                rowadr,
                rownnz,
                -pulley_scale,
                wid,
                ten_J_out,
            )
            _accumulate_jac_chain(
                body_parentid,
                body_dofnum,
                body_dofadr,
                ten_J_colind,
                cdof_in,
                offset_site1,
                vec_geom_site,
                body_site1,
                rowadr,
                rownnz,
                pulley_scale,
                wid,
                ten_J_out,
            )
        return

    diff_site_site = site_pnt1 - site_pnt0
    len_site_site = _norm3_smooth(diff_site_site)
    vec_site_site = diff_site_site
    if len_site_site != 0.0:
        vec_site_site = diff_site_site / len_site_site
    if len_site_site != 0.0:
        ek.intrinsic.atomic_add(ten_length_out[wid], tenid, len_site_site * pulley_scale)
    if len_site_site < MJ_MINVAL:
        vec_site_site = ek.vec3(1.0, 0.0, 0.0)

    if body_site0 != body_site1:
        offset_site0 = site_pnt0 - subtree_com_in[wid, body_rootid[body_site0]]
        offset_site1 = site_pnt1 - subtree_com_in[wid, body_rootid[body_site1]]
        _accumulate_jac_chain(
            body_parentid,
            body_dofnum,
            body_dofadr,
            ten_J_colind,
            cdof_in,
            offset_site0,
            vec_site_site,
            body_site0,
            rowadr,
            rownnz,
            -pulley_scale,
            wid,
            ten_J_out,
        )
        _accumulate_jac_chain(
            body_parentid,
            body_dofnum,
            body_dofadr,
            ten_J_colind,
            cdof_in,
            offset_site1,
            vec_site_site,
            body_site1,
            rowadr,
            rownnz,
            pulley_scale,
            wid,
            ten_J_out,
        )


@ek.func
def _write_wrap_point(
    wrap_obj_out: ek.array2d[ek.vec2i],
    wrap_xpos_out: ek.array2d[ek.spatial_vector],
    wid: int,
    wrap_index: int,
    obj_marker: int,
    point: ek.vec3,
):
    rowid = wrap_index // 2
    colid = wrap_index - rowid * 2
    old_xpos = wrap_xpos_out[wid, rowid]
    old_obj = wrap_obj_out[wid, rowid]
    if colid == 0:
        wrap_xpos_out[wid, rowid] = ek.spatial_vector(
            point[0],
            point[1],
            point[2],
            old_xpos[3],
            old_xpos[4],
            old_xpos[5],
        )
        wrap_obj_out[wid, rowid] = ek.vec2i(obj_marker, old_obj[1])
        return

    wrap_xpos_out[wid, rowid] = ek.spatial_vector(
        old_xpos[0],
        old_xpos[1],
        old_xpos[2],
        point[0],
        point[1],
        point[2],
    )
    wrap_obj_out[wid, rowid] = ek.vec2i(old_obj[0], obj_marker)


@ek.kernel
def _spatial_tendon_wrap(
    ntendon: int,
    tendon_adr: ek.array[ek.int32],
    tendon_num: ek.array[ek.int32],
    wrap_type: ek.array[ek.int32],
    wrap_objid: ek.array[ek.int32],
    site_xpos_in: ek.array2d[ek.vec3],
    wrap_geom_xpos_in: ek.array2d[ek.spatial_vector],
    ten_wrapadr_out: ek.array2d[ek.int32],
    ten_wrapnum_out: ek.array2d[ek.int32],
    wrap_obj_out: ek.array2d[ek.vec2i],
    wrap_xpos_out: ek.array2d[ek.spatial_vector],
):
    wid = ek.tid()
    wrapcount = 0
    wrapgeomid = 0
    for tenid in range(ntendon):
        adr = tendon_adr[tenid]
        tendonnum = tendon_num[tenid]
        ten_wrapadr_out[wid, tenid] = wrapcount
        wrapnum = 0

        if wrap_type[adr] == WrapType.JOINT:
            ten_wrapnum_out[wid, tenid] = 0
            continue

        j = 0
        while j < tendonnum - 1:
            type0 = wrap_type[adr + j]
            type1 = wrap_type[adr + j + 1]
            id0 = wrap_objid[adr + j]
            id1 = wrap_objid[adr + j + 1]

            if type0 == WrapType.PULLEY or type1 == WrapType.PULLEY:
                if type0 == WrapType.PULLEY:
                    _write_wrap_point(wrap_obj_out, wrap_xpos_out, wid, wrapcount, -2, ek.vec3(0.0, 0.0, 0.0))
                    wrapnum += 1
                    wrapcount += 1
                j += 1
                continue

            site0 = site_xpos_in[wid, id0]
            if type1 == WrapType.SPHERE or type1 == WrapType.CYLINDER:
                geom_points = wrap_geom_xpos_in[wid, wrapgeomid]
                geom_pnt0 = ek.math.spatial_top(geom_points)
                geom_pnt1 = ek.math.spatial_bottom(geom_points)
                wrapgeomid += 1
                wrapid = id1
                id1 = wrap_objid[adr + j + 2]

                if _norm3_smooth(geom_pnt0) < UTIL_MJ_MAXVAL:
                    _write_wrap_point(wrap_obj_out, wrap_xpos_out, wid, wrapcount, -1, site0)
                    _write_wrap_point(wrap_obj_out, wrap_xpos_out, wid, wrapcount + 1, wrapid, geom_pnt0)
                    _write_wrap_point(wrap_obj_out, wrap_xpos_out, wid, wrapcount + 2, wrapid, geom_pnt1)
                    wrapnum += 3
                    wrapcount += 3
                    j += 2
                else:
                    _write_wrap_point(wrap_obj_out, wrap_xpos_out, wid, wrapcount, -1, site0)
                    wrapnum += 1
                    wrapcount += 1
                    j += 2
            else:
                _write_wrap_point(wrap_obj_out, wrap_xpos_out, wid, wrapcount, -1, site0)
                wrapnum += 1
                wrapcount += 1
                j += 1

            last_before_pulley = False
            if j + 1 < tendonnum:
                last_before_pulley = wrap_type[adr + j + 1] == WrapType.PULLEY
            if j == tendonnum - 1 or last_before_pulley:
                site1 = site_xpos_in[wid, id1]
                _write_wrap_point(wrap_obj_out, wrap_xpos_out, wid, wrapcount, -1, site1)
                wrapnum += 1
                wrapcount += 1

        ten_wrapnum_out[wid, tenid] = wrapnum


@ek.kernel
def _tendon_armature(
    dof_parentid: ek.array[ek.int32],
    ten_J_rownnz: ek.array[ek.int32],
    ten_J_rowadr: ek.array[ek.int32],
    ten_J_colind: ek.array[ek.int32],
    tendon_armature: ek.array2d[ek.float32],
    M_rownnz: ek.array[ek.int32],
    M_rowadr: ek.array[ek.int32],
    ten_J_in: ek.array2d[ek.float32],
    M_out: ek.array2d[ek.float32],
):
    tendon_dim = tendon_armature.shape[1]
    sparse_dim = ten_J_in.shape[1] // tendon_dim
    wid, tenid, dofid_sparse = ek.tid()

    armature = tendon_armature[wid % tendon_armature.shape[0], tenid]
    if armature == 0.0:
        return

    rownnz = ten_J_rownnz[tenid]
    if dofid_sparse >= rownnz:
        return

    rowadr = ten_J_rowadr[tenid]
    sparseid_i = rowadr + dofid_sparse
    dofid = ten_J_colind[sparseid_i]
    ten_Ji = ten_J_in[wid, sparseid_i]
    if ten_Ji == 0.0:
        return

    madr_ij = M_rowadr[dofid] + M_rownnz[dofid] - 1
    dofidi = dofid
    ptr = dofid_sparse
    while dofid >= 0:
        ten_Jj = ek.float32(0.0)
        if dofid == dofidi:
            ten_Jj = ten_Ji
        else:
            for _scan in range(ptr + 1):
                sparseid = rowadr + ptr
                if ten_J_colind[sparseid] <= dofid:
                    break
                ptr -= 1
            if ptr >= 0 and ten_J_colind[rowadr + ptr] == dofid:
                ten_Jj = ten_J_in[wid, rowadr + ptr]

        mij = armature * ten_Jj * ten_Ji
        ek.intrinsic.atomic_add(M_out[wid], madr_ij, mij)
        madr_ij -= 1
        dofid = dof_parentid[dofid]


@ek.kernel
def _transmission(
    # Model:
    nv: int,
    body_parentid: ek.array[ek.int32],
    body_rootid: ek.array[ek.int32],
    body_weldid: ek.array[ek.int32],
    body_dofnum: ek.array[ek.int32],
    body_dofadr: ek.array[ek.int32],
    jnt_type: ek.array[ek.int32],
    jnt_qposadr: ek.array[ek.int32],
    jnt_dofadr: ek.array[ek.int32],
    dof_bodyid: ek.array[ek.int32],
    dof_parentid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    site_quat: ek.array2d[ek.quat],
    ten_J_rownnz: ek.array[ek.int32],
    ten_J_rowadr: ek.array[ek.int32],
    ten_J_colind: ek.array[ek.int32],
    actuator_trntype: ek.array[ek.int32],
    actuator_trnid: ek.array[ek.vec2i],
    actuator_gear: ek.array2d[ek.spatial_vector],
    actuator_cranklength: ek.array2d[ek.float32],
    body_isdofancestor: ek.array2d[ek.int32],
    # Data in:
    qpos_in: ek.array2d[ek.float32],
    xquat_in: ek.array2d[ek.quat],
    site_xpos_in: ek.array2d[ek.vec3],
    site_xmat_in: ek.array2d[ek.mat33],
    subtree_com_in: ek.array2d[ek.vec3],
    cdof_in: ek.array2d[ek.spatial_vector],
    ten_J_in: ek.array2d[ek.float32],
    ten_length_in: ek.array2d[ek.float32],
    # In:
    moment_nnz: ek.array[ek.int32],
    # Data out:
    actuator_length_out: ek.array2d[ek.float32],
    moment_rownnz_out: ek.array2d[ek.int32],
    moment_rowadr_out: ek.array2d[ek.int32],
    moment_colind_out: ek.array2d[ek.int32],
    actuator_moment_out: ek.array2d[ek.float32],
):
    worldid, actid = ek.tid()
    nnz = 0
    rowadr = 0
    da = 0
    ptr = 0
    sparseid = 0
    ok = 1
    sdet = 0.0
    length = 0.0
    dldv = ek.vec3(0.0, 0.0, 0.0)
    dlda = ek.vec3(0.0, 0.0, 0.0)
    wrench_translation = ek.vec3(0.0, 0.0, 0.0)
    wrench_rotation = ek.vec3(0.0, 0.0, 0.0)
    jacp = ek.vec3(0.0, 0.0, 0.0)
    jacr = ek.vec3(0.0, 0.0, 0.0)
    jacS = ek.vec3(0.0, 0.0, 0.0)
    jacA = ek.vec3(0.0, 0.0, 0.0)
    jac = ek.vec3(0.0, 0.0, 0.0)
    jacpref = ek.vec3(0.0, 0.0, 0.0)
    jacrref = ek.vec3(0.0, 0.0, 0.0)
    moment = 0.0
    trntype = actuator_trntype[actid]
    actuator_gear_id = worldid % actuator_gear.shape[0]
    gear = actuator_gear[actuator_gear_id, actid]
    if trntype == ek.int32(TrnType.JOINT) or trntype == ek.int32(TrnType.JOINTINPARENT):
        qpos = qpos_in[worldid]
        jntid = actuator_trnid[actid][0]
        jnt_typ = jnt_type[jntid]
        qadr = jnt_qposadr[jntid]
        vadr = jnt_dofadr[jntid]
        if jnt_typ == ek.int32(JointType.FREE):
            moment_rownnz_out[worldid, actid] = 6
            rowadr = ek.intrinsic.atomic_add(moment_nnz, worldid, 6)
            moment_rowadr_out[worldid, actid] = rowadr
            moment_colind_out[worldid, rowadr + 0] = vadr + 0
            moment_colind_out[worldid, rowadr + 1] = vadr + 1
            moment_colind_out[worldid, rowadr + 2] = vadr + 2
            moment_colind_out[worldid, rowadr + 3] = vadr + 3
            moment_colind_out[worldid, rowadr + 4] = vadr + 4
            moment_colind_out[worldid, rowadr + 5] = vadr + 5
            actuator_length_out[worldid, actid] = 0.0
            if trntype == ek.int32(TrnType.JOINTINPARENT):
                quat = ek.math.normalize(ek.quat(qpos[qadr + 3], qpos[qadr + 4], qpos[qadr + 5], qpos[qadr + 6]))
                quat_neg = _quat_inv_wxyz_smooth(quat)
                gearaxis = _rot_vec_quat_wxyz_smooth(ek.math.spatial_bottom(gear), quat_neg)
                actuator_moment_out[worldid, rowadr + 0] = gear[0]
                actuator_moment_out[worldid, rowadr + 1] = gear[1]
                actuator_moment_out[worldid, rowadr + 2] = gear[2]
                actuator_moment_out[worldid, rowadr + 3] = gearaxis[0]
                actuator_moment_out[worldid, rowadr + 4] = gearaxis[1]
                actuator_moment_out[worldid, rowadr + 5] = gearaxis[2]
            else:
                actuator_moment_out[worldid, rowadr + 0] = gear[0]
                actuator_moment_out[worldid, rowadr + 1] = gear[1]
                actuator_moment_out[worldid, rowadr + 2] = gear[2]
                actuator_moment_out[worldid, rowadr + 3] = gear[3]
                actuator_moment_out[worldid, rowadr + 4] = gear[4]
                actuator_moment_out[worldid, rowadr + 5] = gear[5]
        elif jnt_typ == ek.int32(JointType.BALL):
            q = ek.quat(qpos[qadr + 0], qpos[qadr + 1], qpos[qadr + 2], qpos[qadr + 3])
            q = ek.math.normalize(q)
            axis_angle = _quat_to_vel_wxyz_smooth(q)
            gearaxis = ek.math.spatial_top(gear)  # [:3]
            if trntype == ek.int32(TrnType.JOINTINPARENT):
                quat_neg = _quat_inv_wxyz_smooth(q)
                gearaxis = _rot_vec_quat_wxyz_smooth(gearaxis, quat_neg)
            actuator_length_out[worldid, actid] = ek.math.dot(axis_angle, gearaxis)

            nnz = 3
            moment_rownnz_out[worldid, actid] = nnz
            rowadr = ek.intrinsic.atomic_add(moment_nnz, worldid, nnz)
            moment_rowadr_out[worldid, actid] = rowadr

            for i in range(3):
                sparseid = rowadr + i
                moment_colind_out[worldid, sparseid] = vadr + i
                actuator_moment_out[worldid, sparseid] = gearaxis[i]
        elif jnt_typ == ek.int32(JointType.SLIDE) or jnt_typ == ek.int32(JointType.HINGE):
            actuator_length_out[worldid, actid] = qpos[qadr] * gear[0]

            nnz = 1
            moment_rownnz_out[worldid, actid] = nnz
            rowadr = ek.intrinsic.atomic_add(moment_nnz, worldid, nnz)
            moment_rowadr_out[worldid, actid] = rowadr
            moment_colind_out[worldid, rowadr] = vadr
            actuator_moment_out[worldid, rowadr] = gear[0]
        else:
            ok = 0  # Warp prints unrecognized joint type
    elif trntype == ek.int32(TrnType.SLIDERCRANK):
        # get data
        trnid = actuator_trnid[actid]
        id = trnid[0]
        idslider = trnid[1]
        gear0 = gear[0]
        rod = actuator_cranklength[worldid % actuator_cranklength.shape[0], actid]
        site_xmat = site_xmat_in[worldid, idslider]
        axis = ek.vec3(site_xmat[0, 2], site_xmat[1, 2], site_xmat[2, 2])
        site_xpos_id = site_xpos_in[worldid, id]
        site_xpos_idslider = site_xpos_in[worldid, idslider]
        vec = site_xpos_id - site_xpos_idslider

        # compute length and determinant
        #  length = a' * v - sqrt(det);  det = (a' * v)^2 + r^2 - v' * v
        av = ek.math.dot(vec, axis)
        det = av * av + rod * rod - ek.math.dot(vec, vec)
        ok = 1
        if det <= 0.0:
            ok = 0
            sdet = 0.0
            length = av
        else:
            sdet = ek.math.sqrt(det)
            length = av - sdet

        actuator_length_out[worldid, actid] = length * gear0

        # compute derivatives of length w.r.t. vec and axis
        if ok == 1:
            scale = 1.0 - _safe_div_smooth(av, sdet)
            dldv = axis * scale + _safe_div_vec3_smooth(vec, sdet)
            dlda = vec * scale
        else:
            dldv = axis
            dlda = vec

        # count dofs
        b1 = body_weldid[site_bodyid[id]]
        b2 = body_weldid[site_bodyid[idslider]]
        da1_init = ek.int32(-1)
        da2_init = ek.int32(-1)
        if b1 > 0:
            da1_init = body_dofadr[b1] + body_dofnum[b1] - 1
        if b2 > 0:
            da2_init = body_dofadr[b2] + body_dofnum[b2] - 1

        da1 = da1_init
        da2 = da2_init
        ndof = ek.int32(0)
        while da1 >= 0 or da2 >= 0:
            da = _max_int(da1, da2)
            ndof += 1
            if da1 == da:
                da1 = dof_parentid[da1]
            if da2 == da:
                da2 = dof_parentid[da2]

        moment_rownnz_out[worldid, actid] = ndof
        rowadr = ek.intrinsic.atomic_add(moment_nnz, worldid, ndof)
        moment_rowadr_out[worldid, actid] = rowadr

        # traverse dofs
        da1 = da1_init
        da2 = da2_init

        ptr = ndof - 1
        while da1 >= 0 or da2 >= 0:
            da = _max_int(da1, da2)

            # get Jacobians of axis(jacA) and vec(jac)
            jacp, jacr = jac_dof(
                body_parentid,
                body_rootid,
                dof_bodyid,
                body_isdofancestor,
                subtree_com_in,
                cdof_in,
                site_xpos_idslider,
                site_bodyid[idslider],
                da,
                worldid,
            )
            jacS = jacp
            jacA = ek.math.cross(jacr, axis)
            jac, _ = jac_dof(
                body_parentid,
                body_rootid,
                dof_bodyid,
                body_isdofancestor,
                subtree_com_in,
                cdof_in,
                site_xpos_id,
                site_bodyid[id],
                da,
                worldid,
            )
            jac -= jacS

            # apply the chain rule
            moment = ek.math.dot(dlda, jacA) + ek.math.dot(dldv, jac)
            sparseid = rowadr + ptr
            moment_colind_out[worldid, sparseid] = da
            actuator_moment_out[worldid, sparseid] = moment * gear0
            ptr -= 1

            if da1 == da:
                da1 = dof_parentid[da1]
            if da2 == da:
                da2 = dof_parentid[da2]
    elif trntype == ek.int32(TrnType.TENDON):
        tenid = actuator_trnid[actid][0]

        gear0 = gear[0]
        actuator_length_out[worldid, actid] = ten_length_in[worldid, tenid] * gear0

        rownnz_ten = ten_J_rownnz[tenid]
        rowadr_ten = ten_J_rowadr[tenid]

        rowadr_mom = ek.intrinsic.atomic_add(moment_nnz, worldid, rownnz_ten)
        moment_rownnz_out[worldid, actid] = rownnz_ten
        moment_rowadr_out[worldid, actid] = rowadr_mom

        for k in range(rownnz_ten):
            sparseid_ten = rowadr_ten + k
            sparseid_mom = rowadr_mom + k
            moment_colind_out[worldid, sparseid_mom] = ten_J_colind[sparseid_ten]
            actuator_moment_out[worldid, sparseid_mom] = ten_J_in[worldid, sparseid_ten] * gear0
    elif trntype == ek.int32(TrnType.BODY):
        # cannot compute meaningful length, set to zero
        actuator_length_out[worldid, actid] = 0.0

        # initialize moment
        rowadr = ek.intrinsic.atomic_add(moment_nnz, worldid, nv)
        moment_rownnz_out[worldid, actid] = nv
        moment_rowadr_out[worldid, actid] = rowadr
        for i in range(nv):
            sparseid = rowadr + i
            moment_colind_out[worldid, sparseid] = i
            actuator_moment_out[worldid, sparseid] = 0.0

        # moment computed by _transmission_body_moment and _transmission_body_moment_scale
    elif trntype == ek.int32(TrnType.SITE):
        trnid = actuator_trnid[actid]
        siteid = trnid[0]
        refid = trnid[1]

        gear = actuator_gear[actuator_gear_id, actid]
        site_quat_id = worldid % site_quat.shape[0]
        gear_translation = ek.math.spatial_top(gear)
        gear_rotational = ek.math.spatial_bottom(gear)

        # reference site undefined
        if refid == -1:
            # wrench: gear expressed in global frame
            site_xmat = site_xmat_in[worldid, siteid]
            wrench_translation = ek.math.mul(site_xmat, gear_translation)
            wrench_rotation = ek.math.mul(site_xmat, gear_rotational)

            # count dofs
            b1 = body_weldid[site_bodyid[siteid]]
            da_init = ek.int32(-1)
            if b1 > 0:
                da_init = body_dofadr[b1] + body_dofnum[b1] - 1

            da = da_init
            ndof = ek.int32(0)
            while da >= 0:
                ndof += 1
                da = dof_parentid[da]

            moment_rownnz_out[worldid, actid] = ndof
            rowadr = ek.intrinsic.atomic_add(moment_nnz, worldid, ndof)
            moment_rowadr_out[worldid, actid] = rowadr
            actuator_length_out[worldid, actid] = 0.0

            # traverse dofs
            da = da_init
            ptr = ndof - 1
            while da >= 0:
                jacp, jacr = jac_dof(
                    body_parentid,
                    body_rootid,
                    dof_bodyid,
                    body_isdofancestor,
                    subtree_com_in,
                    cdof_in,
                    site_xpos_in[worldid, siteid],
                    site_bodyid[siteid],
                    da,
                    worldid,
                )
                moment = ek.math.dot(jacp, wrench_translation) + ek.math.dot(jacr, wrench_rotation)
                sparseid = rowadr + ptr
                moment_colind_out[worldid, sparseid] = da
                actuator_moment_out[worldid, sparseid] = moment
                ptr -= 1
                da = dof_parentid[da]
        # reference site defined
        else:
            # initialize last dof address for each body
            bodyid = site_bodyid[siteid]
            bodyrefid = site_bodyid[refid]
            b0 = body_weldid[bodyid]
            b1 = body_weldid[bodyrefid]
            dofadr0 = body_dofadr[b0] + body_dofnum[b0] - 1
            dofadr1 = body_dofadr[b1] + body_dofnum[b1] - 1

            # find common ancestral dof, if any
            dofadr_common = -1
            if dofadr0 >= 0 and dofadr1 >= 0:
                # traverse up the tree until common ancestral dof is found
                while dofadr0 != dofadr1:
                    if dofadr0 < dofadr1:
                        dofadr1 = dof_parentid[dofadr1]
                    else:
                        dofadr0 = dof_parentid[dofadr0]

                    if dofadr0 == -1 or dofadr1 == -1:
                        # reached tree root, no common ancestral dof
                        break

                # found common ancestral dof
                if dofadr0 == dofadr1:
                    dofadr_common = dofadr0

            translational_transmission = not (gear[0] == 0.0 and gear[1] == 0.0 and gear[2] == 0.0)
            rotational_transmission = not (gear[3] == 0.0 and gear[4] == 0.0 and gear[5] == 0.0)

            site_xpos = site_xpos_in[worldid, siteid]
            ref_xpos = site_xpos_in[worldid, refid]
            ref_xmat = site_xmat_in[worldid, refid]

            length = ek.float32(0.0)

            if translational_transmission:
                # vec: site position in reference site frame
                vec = ek.math.mul(ek.math.transpose(ref_xmat), (site_xpos - ref_xpos))
                length += ek.math.dot(vec, gear_translation)

                wrench_translation = ek.math.mul(ref_xmat, gear_translation)

            if rotational_transmission:
                # get site and refsite quats from parent bodies (avoid converting matrix to quat)
                quat = _mul_quat_wxyz_smooth(site_quat[site_quat_id, siteid], xquat_in[worldid, bodyid])
                refquat = _mul_quat_wxyz_smooth(site_quat[site_quat_id, refid], xquat_in[worldid, bodyrefid])

                # convert difference to expmap (axis-angle)
                vec = _quat_sub_wxyz_smooth(quat, refquat)
                length += ek.math.dot(vec, gear_rotational)

                wrench_rotation = ek.math.mul(ref_xmat, gear_rotational)

            actuator_length_out[worldid, actid] = length

            # count dofs
            da1_init = ek.int32(-1)
            da2_init = ek.int32(-1)
            if b0 > 0:
                da1_init = body_dofadr[b0] + body_dofnum[b0] - 1
            if b1 > 0:
                da2_init = body_dofadr[b1] + body_dofnum[b1] - 1

            da1 = da1_init
            da2 = da2_init
            ndof = ek.int32(0)
            while da1 >= 0 or da2 >= 0:
                da = _max_int(da1, da2)
                if da1 == da and da2 == da:
                    break
                ndof += 1
                if da1 == da:
                    da1 = dof_parentid[da1]
                if da2 == da:
                    da2 = dof_parentid[da2]

            moment_rownnz_out[worldid, actid] = ndof
            rowadr = ek.intrinsic.atomic_add(moment_nnz, worldid, ndof)
            moment_rowadr_out[worldid, actid] = rowadr

            # traverse dofs
            da1 = da1_init
            da2 = da2_init

            ptr = ndof - 1
            while da1 >= 0 or da2 >= 0:
                da = _max_int(da1, da2)
                if da1 == da and da2 == da:
                    break

                jacp, jacr = jac_dof(
                    body_parentid,
                    body_rootid,
                    dof_bodyid,
                    body_isdofancestor,
                    subtree_com_in,
                    cdof_in,
                    site_xpos,
                    site_bodyid[siteid],
                    da,
                    worldid,
                )
                jacpref, jacrref = jac_dof(
                    body_parentid,
                    body_rootid,
                    dof_bodyid,
                    body_isdofancestor,
                    subtree_com_in,
                    cdof_in,
                    ref_xpos,
                    site_bodyid[refid],
                    da,
                    worldid,
                )

                moment = ek.float32(0.0)
                if translational_transmission:
                    moment += ek.math.dot(jacp - jacpref, wrench_translation)
                if rotational_transmission:
                    moment += ek.math.dot(jacr - jacrref, wrench_rotation)

                sparseid = rowadr + ptr
                moment_colind_out[worldid, sparseid] = da
                actuator_moment_out[worldid, sparseid] = moment
                ptr -= 1

                if da1 == da:
                    da1 = dof_parentid[da1]
                if da2 == da:
                    da2 = dof_parentid[da2]
    else:
        ok = 0  # Warp prints unhandled transmission type


@ek.kernel
def _transmission_body_moment(
    # Model:
    opt_cone: int,
    body_parentid: ek.array[ek.int32],
    body_rootid: ek.array[ek.int32],
    dof_bodyid: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    actuator_trnid: ek.array[ek.vec2i],
    body_isdofancestor: ek.array2d[ek.int32],
    actuator_trntype_body_adr: ek.array[ek.int32],
    # Data in:
    subtree_com_in: ek.array2d[ek.vec3],
    cdof_in: ek.array2d[ek.spatial_vector],
    moment_rowadr_in: ek.array2d[ek.int32],
    contact_dist_in: ek.array[ek.float32],
    contact_pos_in: ek.array[ek.vec3],
    contact_frame_in: ek.array[ek.mat33],
    contact_includemargin_in: ek.array[ek.float32],
    contact_dim_in: ek.array[ek.int32],
    contact_geom_in: ek.array[ek.vec2i],
    contact_efc_address_in: ek.array2d[ek.int32],
    contact_worldid_in: ek.array[ek.int32],
    efc_J_rownnz_in: ek.array2d[ek.int32],
    efc_J_rowadr_in: ek.array2d[ek.int32],
    efc_J_colind_in: ek.array3d[ek.int32],
    efc_J_in: ek.array3d[ek.float32],
    nacon_in: ek.array[ek.int32],
    # In:
    efc_is_sparse: bool,
    # Data out:
    actuator_moment_out: ek.array2d[ek.float32],
    # Out:
    actuator_trntype_body_ncon_out: ek.array2d[ek.int32],
):
    trnbodyid, conid, dofid = ek.tid()
    actid = actuator_trntype_body_adr[trnbodyid]
    bodyid = actuator_trnid[actid][0]

    if conid >= nacon_in[0]:
        return

    worldid = contact_worldid_in[conid]

    # get geom ids
    geom = contact_geom_in[conid]
    g1 = geom[0]
    g2 = geom[1]

    # contact involving flex, continue
    if g1 < 0 or g2 < 0:
        return

    # get body ids
    b1 = geom_bodyid[g1]
    b2 = geom_bodyid[g2]

    # irrelevant contact, continue
    if b1 != bodyid and b2 != bodyid:
        return

    contact_exclude = _bool_to_int(contact_dist_in[conid] >= contact_includemargin_in[conid])
    jacp1 = ek.vec3(0.0, 0.0, 0.0)
    jacp2 = ek.vec3(0.0, 0.0, 0.0)
    colind = 0

    if dofid == 0:
        ek.intrinsic.atomic_add(actuator_trntype_body_ncon_out[worldid], trnbodyid, 1)

    rowadr = moment_rowadr_in[worldid, actid]

    # mark contact normals in efc_force
    if contact_exclude == 0:
        contact_dim = contact_dim_in[conid]
        contact_efc_address = contact_efc_address_in[conid]

        if contact_dim == 1 or opt_cone == ek.int32(ConeType.ELLIPTIC):
            efcid0 = contact_efc_address[0]
            if efc_is_sparse:
                rownnz = efc_J_rownnz_in[worldid, efcid0]
                if dofid < rownnz:
                    efc_rowadr = efc_J_rowadr_in[worldid, efcid0]
                    efc_sparseid = efc_rowadr + dofid
                    colind = efc_J_colind_in[worldid, 0, efc_sparseid]
                    ek.intrinsic.atomic_add(actuator_moment_out[worldid], rowadr + colind, efc_J_in[worldid, 0, efc_sparseid])
                else:
                    return
            else:
                colind = dofid
                ek.intrinsic.atomic_add(actuator_moment_out[worldid], rowadr + colind, efc_J_in[worldid, efcid0, dofid])
        else:
            npyramid = contact_dim - 1  # number of frictional directions
            efc_force = 0.5 / ek.float32(npyramid)

            for j in range(2 * npyramid):
                efcid = contact_efc_address[j]
                if efc_is_sparse:
                    rownnz = efc_J_rownnz_in[worldid, efcid]
                    if dofid < rownnz:
                        efc_rowadr = efc_J_rowadr_in[worldid, efcid]
                        efc_sparseid = efc_rowadr + dofid
                        colind = efc_J_colind_in[worldid, 0, efc_sparseid]
                        ek.intrinsic.atomic_add(actuator_moment_out[worldid], rowadr + colind, efc_J_in[worldid, 0, efc_sparseid] * efc_force)
                    else:
                        return
                else:
                    colind = dofid
                    ek.intrinsic.atomic_add(actuator_moment_out[worldid], rowadr + colind, efc_J_in[worldid, efcid, dofid] * efc_force)

    # excluded contact in gap: get Jacobian, accumulate
    elif contact_exclude == 1:
        contact_pos = contact_pos_in[conid]
        contact_frame = contact_frame_in[conid]
        normal = ek.vec3(contact_frame[0, 0], contact_frame[0, 1], contact_frame[0, 2])

        # get Jacobian difference
        efcid0 = contact_efc_address_in[conid][0]
        if efc_is_sparse and efcid0 >= 0:
            # contact has valid efc row: use sparse pattern
            if dofid >= efc_J_rownnz_in[worldid, efcid0]:
                return
            sparseid = efc_J_rowadr_in[worldid, efcid0] + dofid
            colind = efc_J_colind_in[worldid, 0, sparseid]
        else:
            # excluded contact with no efc row or dense: use dofid directly
            colind = dofid

        jacp1, _ = jac_dof(
            body_parentid, body_rootid, dof_bodyid, body_isdofancestor, subtree_com_in, cdof_in, contact_pos, b1, colind, worldid
        )
        jacp2, _ = jac_dof(
            body_parentid, body_rootid, dof_bodyid, body_isdofancestor, subtree_com_in, cdof_in, contact_pos, b2, colind, worldid
        )

        jacdif = jacp2 - jacp1

        # project Jacobian along the normal of the contact frame
        ek.intrinsic.atomic_add(actuator_moment_out[worldid], rowadr + colind, ek.math.dot(normal, jacdif))


@ek.kernel
def _transmission_body_moment_scale(
    # Model:
    actuator_trntype_body_adr: ek.array[ek.int32],
    # Data in:
    moment_rowadr_in: ek.array2d[ek.int32],
    # In:
    actuator_trntype_body_ncon_in: ek.array2d[ek.int32],
    # Data out:
    actuator_moment_out: ek.array2d[ek.float32],
):
    worldid, trnbodyid, dofid = ek.tid()

    ncon = actuator_trntype_body_ncon_in[worldid, trnbodyid]

    if ncon > 0:
        actid = actuator_trntype_body_adr[trnbodyid]
        rowadr = moment_rowadr_in[worldid, actid]
        actuator_moment_out[worldid, rowadr + dofid] /= -ek.float32(ncon)

@ek.kernel
def _tendon_dot(
    body_parentid: ek.array[ek.int32],
    body_rootid: ek.array[ek.int32],
    body_dofnum: ek.array[ek.int32],
    body_dofadr: ek.array[ek.int32],
    jnt_type: ek.array[ek.int32],
    jnt_dofadr: ek.array[ek.int32],
    dof_jntid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    tendon_adr: ek.array[ek.int32],
    tendon_num: ek.array[ek.int32],
    ten_J_rownnz: ek.array[ek.int32],
    ten_J_rowadr: ek.array[ek.int32],
    ten_J_colind: ek.array[ek.int32],
    tendon_armature: ek.array2d[ek.float32],
    wrap_type: ek.array[ek.int32],
    wrap_objid: ek.array[ek.int32],
    wrap_prm: ek.array[ek.float32],
    site_xpos_in: ek.array2d[ek.vec3],
    subtree_com_in: ek.array2d[ek.vec3],
    cdof_in: ek.array2d[ek.spatial_vector],
    cvel_in: ek.array2d[ek.spatial_vector],
    cdof_dot_in: ek.array2d[ek.spatial_vector],
    ten_Jdot_out: ek.array2d[ek.float32],
):
    wid, tenid = ek.tid()
    armature = tendon_armature[wid % tendon_armature.shape[0], tenid]
    if armature == 0.0:
        return

    adr = tendon_adr[tenid]
    if wrap_type[adr] == WrapType.JOINT:
        return

    divisor = ek.float32(1.0)
    wrap_count = tendon_num[tenid]
    wrap_index = 0
    while wrap_index < wrap_count - 1:
        type0 = wrap_type[adr + wrap_index]
        type1 = wrap_type[adr + wrap_index + 1]
        id0 = wrap_objid[adr + wrap_index]
        id1 = wrap_objid[adr + wrap_index + 1]

        if type0 == WrapType.PULLEY or type1 == WrapType.PULLEY:
            if type0 == WrapType.PULLEY:
                divisor = wrap_prm[adr + wrap_index]
            wrap_index += 1
            continue

        wpnt0 = site_xpos_in[wid, id0]
        wbody0 = site_bodyid[id0]
        cvel0 = cvel_in[wid, wbody0]
        subtree_com0 = subtree_com_in[wid, body_rootid[wbody0]]
        offset0 = wpnt0 - subtree_com0
        pvel_lin0 = ek.math.spatial_bottom(cvel0) - ek.math.cross(offset0, ek.math.spatial_top(cvel0))

        if type1 == WrapType.SPHERE or type1 == WrapType.CYLINDER:
            return

        wbody1 = site_bodyid[id1]
        wpnt1 = site_xpos_in[wid, id1]
        cvel1 = cvel_in[wid, wbody1]
        subtree_com1 = subtree_com_in[wid, body_rootid[wbody1]]
        offset1 = wpnt1 - subtree_com1
        pvel_lin1 = ek.math.spatial_bottom(cvel1) - ek.math.cross(offset1, ek.math.spatial_top(cvel1))

        if wbody0 != wbody1:
            diff = wpnt1 - wpnt0
            norm = _norm3_smooth(diff)
            dpnt = diff
            if norm != 0.0:
                dpnt = diff / norm
            wvel0 = ek.math.spatial_bottom(cvel0) - ek.math.cross(wpnt0 - subtree_com0, ek.math.spatial_top(cvel0))
            wvel1 = ek.math.spatial_bottom(cvel1) - ek.math.cross(wpnt1 - subtree_com1, ek.math.spatial_top(cvel1))
            dvel = wvel1 - wvel0
            dot = ek.math.dot(dpnt, dvel)
            dvel = dvel + dpnt * (-dot)
            if norm > MJ_MINVAL:
                dvel = dvel / norm
            else:
                dvel = ek.vec3(0.0, 0.0, 0.0)

            rownnz = ten_J_rownnz[tenid]
            rowadr = ten_J_rowadr[tenid]
            inv_divisor = _safe_div_smooth(1.0, divisor)
            _accumulate_jac_dot_chain(
                body_parentid,
                body_dofnum,
                body_dofadr,
                jnt_type,
                jnt_dofadr,
                dof_jntid,
                ten_J_colind,
                cdof_in,
                cvel_in,
                cdof_dot_in,
                offset0,
                pvel_lin0,
                dpnt,
                dvel,
                wbody0,
                rowadr,
                rownnz,
                -inv_divisor,
                wid,
                ten_Jdot_out,
            )
            _accumulate_jac_dot_chain(
                body_parentid,
                body_dofnum,
                body_dofadr,
                jnt_type,
                jnt_dofadr,
                dof_jntid,
                ten_J_colind,
                cdof_in,
                cvel_in,
                cdof_dot_in,
                offset1,
                pvel_lin1,
                dpnt,
                dvel,
                wbody1,
                rowadr,
                rownnz,
                inv_divisor,
                wid,
                ten_Jdot_out,
            )
        wrap_index += 1


@ek.kernel
def _tendon_bias_coef(
    ten_J_rownnz: ek.array[ek.int32],
    ten_J_rowadr: ek.array[ek.int32],
    ten_J_colind: ek.array[ek.int32],
    tendon_armature: ek.array2d[ek.float32],
    qvel_in: ek.array2d[ek.float32],
    ten_Jdot_in: ek.array2d[ek.float32],
    ten_bias_coef_out: ek.array2d[ek.float32],
):
    tendon_dim = tendon_armature.shape[1]
    sparse_dim = ten_Jdot_in.shape[1] // tendon_dim
    wid, tenid, sparse_lane = ek.tid()

    armature = tendon_armature[wid % tendon_armature.shape[0], tenid]
    if armature == 0.0:
        return
    rownnz = ten_J_rownnz[tenid]
    if sparse_lane >= rownnz:
        return

    sparseid = ten_J_rowadr[tenid] + sparse_lane
    ten_Jdot = ten_Jdot_in[wid, sparseid]
    if ten_Jdot == 0.0:
        return

    dofid = ten_J_colind[sparseid]
    ek.intrinsic.atomic_add(ten_bias_coef_out[wid], tenid, ten_Jdot * qvel_in[wid, dofid])


@ek.kernel
def _tendon_bias_qfrc(
    ten_J_rownnz: ek.array[ek.int32],
    ten_J_rowadr: ek.array[ek.int32],
    ten_J_colind: ek.array[ek.int32],
    tendon_armature: ek.array2d[ek.float32],
    ten_J_in: ek.array2d[ek.float32],
    ten_bias_coef_in: ek.array2d[ek.float32],
    qfrc_out: ek.array2d[ek.float32],
):
    tendon_dim = tendon_armature.shape[1]
    sparse_dim = ten_J_in.shape[1] // tendon_dim
    wid, tenid, sparse_lane = ek.tid()

    armature = tendon_armature[wid % tendon_armature.shape[0], tenid]
    if armature == 0.0:
        return
    rownnz = ten_J_rownnz[tenid]
    if sparse_lane >= rownnz:
        return

    sparseid = ten_J_rowadr[tenid] + sparse_lane
    ten_J = ten_J_in[wid, sparseid]
    if ten_J == 0.0:
        return

    dofid = ten_J_colind[sparseid]
    ek.intrinsic.atomic_add(qfrc_out[wid], dofid, ten_J * armature * ten_bias_coef_in[wid, tenid])


@ek.kernel
def _comvel_root(cvel_out: ek.array2d[ek.spatial_vector]):
    wid, elementid = ek.tid()
    cvel_out[wid, 0][elementid] = 0.0


@ek.kernel
def _comvel_branch(
    body_parentid: ek.array[ek.int32],
    body_jntnum: ek.array[ek.int32],
    body_jntadr: ek.array[ek.int32],
    body_dofadr: ek.array[ek.int32],
    jnt_type: ek.array[ek.int32],
    body_branches: ek.array[ek.int32],
    body_branch_start: ek.array[ek.int32],
    qvel_in: ek.array2d[ek.float32],
    cdof_in: ek.array2d[ek.spatial_vector],
    cvel_out: ek.array2d[ek.spatial_vector],
    cdof_dot_out: ek.array2d[ek.spatial_vector],
):
    wid, branchid = ek.tid()
    start = body_branch_start[branchid]
    end = body_branch_start[branchid + 1]

    i = start
    while i < end:
        bodyid = body_branches[i]
        parentid = body_parentid[bodyid]
        cvel = cvel_out[wid, parentid]
        dofid = body_dofadr[bodyid]
        jntid = body_jntadr[bodyid]
        jntnum = body_jntnum[bodyid]

        if jntnum == 0:
            cvel_out[wid, bodyid] = cvel
        else:
            for j in range(jntnum):
                kind = jnt_type[jntid + j]
                if kind == JointType.FREE:
                    cvel += cdof_in[wid, dofid + 0] * qvel_in[wid, dofid + 0]
                    cvel += cdof_in[wid, dofid + 1] * qvel_in[wid, dofid + 1]
                    cvel += cdof_in[wid, dofid + 2] * qvel_in[wid, dofid + 2]
                    cdof_dot_out[wid, dofid + 0] = ek.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                    cdof_dot_out[wid, dofid + 1] = ek.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                    cdof_dot_out[wid, dofid + 2] = ek.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                    cdof_dot_out[wid, dofid + 3] = _motion_cross(cvel, cdof_in[wid, dofid + 3])
                    cdof_dot_out[wid, dofid + 4] = _motion_cross(cvel, cdof_in[wid, dofid + 4])
                    cdof_dot_out[wid, dofid + 5] = _motion_cross(cvel, cdof_in[wid, dofid + 5])
                    cvel += cdof_in[wid, dofid + 3] * qvel_in[wid, dofid + 3]
                    cvel += cdof_in[wid, dofid + 4] * qvel_in[wid, dofid + 4]
                    cvel += cdof_in[wid, dofid + 5] * qvel_in[wid, dofid + 5]
                    dofid += 6
                elif kind == JointType.BALL:
                    cdof_dot_out[wid, dofid + 0] = _motion_cross(cvel, cdof_in[wid, dofid + 0])
                    cdof_dot_out[wid, dofid + 1] = _motion_cross(cvel, cdof_in[wid, dofid + 1])
                    cdof_dot_out[wid, dofid + 2] = _motion_cross(cvel, cdof_in[wid, dofid + 2])
                    cvel += cdof_in[wid, dofid + 0] * qvel_in[wid, dofid + 0]
                    cvel += cdof_in[wid, dofid + 1] * qvel_in[wid, dofid + 1]
                    cvel += cdof_in[wid, dofid + 2] * qvel_in[wid, dofid + 2]
                    dofid += 3
                else:
                    cdof_dot_out[wid, dofid] = _motion_cross(cvel, cdof_in[wid, dofid])
                    cvel += cdof_in[wid, dofid] * qvel_in[wid, dofid]
                    dofid += 1
            cvel_out[wid, bodyid] = cvel
        i += 1


@ek.kernel
def _cam_local_to_global(
    cam_mode: ek.array[ek.int32],
    cam_bodyid: ek.array[ek.int32],
    cam_targetbodyid: ek.array[ek.int32],
    cam_pos: ek.array2d[ek.vec3],
    cam_quat: ek.array2d[ek.quat],
    cam_poscom0: ek.array2d[ek.vec3],
    cam_pos0: ek.array2d[ek.vec3],
    cam_mat0: ek.array2d[ek.mat33],
    xpos_in: ek.array2d[ek.vec3],
    xquat_in: ek.array2d[ek.quat],
    subtree_com_in: ek.array2d[ek.vec3],
    cam_xpos_out: ek.array2d[ek.vec3],
    cam_xmat_out: ek.array2d[ek.mat33],
):
    wid, camid = ek.tid()
    mode = cam_mode[camid]
    targetid = cam_targetbodyid[camid]
    is_target = mode == CamLightType.TARGETBODY or mode == CamLightType.TARGETBODYCOM
    bodyid = cam_bodyid[camid]
    cam_wid = wid % cam_pos.shape[0]
    cam_quat_wid = wid % cam_quat.shape[0]

    if is_target and targetid < 0:
        xpos = xpos_in[wid, bodyid]
        xquat = xquat_in[wid, bodyid]
        cam_xpos_out[wid, camid] = xpos + _rot_vec_quat_wxyz_smooth(cam_pos[cam_wid, camid], xquat)
        cam_xmat_out[wid, camid] = _quat_to_mat_wxyz(_mul_quat_wxyz_smooth(xquat, cam_quat[cam_quat_wid, camid]))
        return

    if mode == CamLightType.TRACK:
        cam_xmat_out[wid, camid] = cam_mat0[wid % cam_mat0.shape[0], camid]
        cam_xpos_out[wid, camid] = xpos_in[wid, bodyid] + cam_pos0[wid % cam_pos0.shape[0], camid]
        return

    if mode == CamLightType.TRACKCOM:
        cam_xmat_out[wid, camid] = cam_mat0[wid % cam_mat0.shape[0], camid]
        cam_xpos_out[wid, camid] = subtree_com_in[wid, bodyid] + cam_poscom0[wid % cam_poscom0.shape[0], camid]
        return

    xpos = xpos_in[wid, bodyid]
    xquat = xquat_in[wid, bodyid]
    cam_xpos = xpos + _rot_vec_quat_wxyz_smooth(cam_pos[cam_wid, camid], xquat)
    cam_xpos_out[wid, camid] = cam_xpos
    if is_target:
        pos = xpos_in[wid, targetid]
        if mode == CamLightType.TARGETBODYCOM:
            pos = subtree_com_in[wid, targetid]
        mat_3 = _normalize3_smooth(cam_xpos - pos)
        mat_1 = _normalize3_smooth(ek.math.cross(ek.vec3(0.0, 0.0, 1.0), mat_3))
        mat_2 = _normalize3_smooth(ek.math.cross(mat_3, mat_1))
        cam_xmat_out[wid, camid] = ek.mat33(
            mat_1[0],
            mat_2[0],
            mat_3[0],
            mat_1[1],
            mat_2[1],
            mat_3[1],
            mat_1[2],
            mat_2[2],
            mat_3[2],
        )
        return

    cam_xmat_out[wid, camid] = _quat_to_mat_wxyz(_mul_quat_wxyz_smooth(xquat, cam_quat[cam_quat_wid, camid]))


@ek.kernel
def _light_local_to_global(
    light_mode: ek.array[ek.int32],
    light_bodyid: ek.array[ek.int32],
    light_targetbodyid: ek.array[ek.int32],
    light_pos: ek.array2d[ek.vec3],
    light_dir: ek.array2d[ek.vec3],
    light_poscom0: ek.array2d[ek.vec3],
    light_pos0: ek.array2d[ek.vec3],
    light_dir0: ek.array2d[ek.vec3],
    xpos_in: ek.array2d[ek.vec3],
    xquat_in: ek.array2d[ek.quat],
    subtree_com_in: ek.array2d[ek.vec3],
    light_xpos_out: ek.array2d[ek.vec3],
    light_xdir_out: ek.array2d[ek.vec3],
):
    wid, lightid = ek.tid()
    mode = light_mode[lightid]
    targetid = light_targetbodyid[lightid]
    is_target = mode == CamLightType.TARGETBODY or mode == CamLightType.TARGETBODYCOM
    bodyid = light_bodyid[lightid]
    light_wid = wid % light_pos.shape[0]
    light_dir_wid = wid % light_dir.shape[0]

    if is_target and targetid < 0:
        xpos = xpos_in[wid, bodyid]
        xquat = xquat_in[wid, bodyid]
        light_xpos_out[wid, lightid] = xpos + _rot_vec_quat_wxyz_smooth(light_pos[light_wid, lightid], xquat)
        light_xdir_out[wid, lightid] = _rot_vec_quat_wxyz_smooth(light_dir[light_dir_wid, lightid], xquat)
        return

    if mode == CamLightType.TRACK:
        light_xdir_out[wid, lightid] = _normalize3_smooth(light_dir0[wid % light_dir0.shape[0], lightid])
        light_xpos_out[wid, lightid] = xpos_in[wid, bodyid] + light_pos0[wid % light_pos0.shape[0], lightid]
        return

    if mode == CamLightType.TRACKCOM:
        light_xdir_out[wid, lightid] = _normalize3_smooth(light_dir0[wid % light_dir0.shape[0], lightid])
        light_xpos_out[wid, lightid] = subtree_com_in[wid, bodyid] + light_poscom0[wid % light_poscom0.shape[0], lightid]
        return

    xpos = xpos_in[wid, bodyid]
    xquat = xquat_in[wid, bodyid]
    light_xpos = xpos + _rot_vec_quat_wxyz_smooth(light_pos[light_wid, lightid], xquat)
    light_xpos_out[wid, lightid] = light_xpos
    if is_target:
        pos = xpos_in[wid, targetid]
        if mode == CamLightType.TARGETBODYCOM:
            pos = subtree_com_in[wid, targetid]
        light_xdir_out[wid, lightid] = _normalize3_smooth(pos - light_xpos)
        return

    light_xdir_out[wid, lightid] = _normalize3_smooth(_rot_vec_quat_wxyz_smooth(light_dir[light_dir_wid, lightid], xquat))


@ek.kernel
def _flex_vertices(
    nflex: int,
    flex_vertadr: ek.array[ek.int32],
    flex_vertnum: ek.array[ek.int32],
    flex_vertbodyid: ek.array[ek.int32],
    flex_vert: ek.array[ek.vec3],
    flex_centered: ek.array[bool],
    xpos_in: ek.array2d[ek.vec3],
    xmat_in: ek.array2d[ek.mat33],
    flexvert_xpos_out: ek.array2d[ek.vec3],
):
    wid, vertid = ek.tid()
    flexid = 0
    for i in range(nflex):
        locid = vertid - flex_vertadr[i]
        if locid >= 0 and locid < flex_vertnum[i]:
            flexid = i
            break

    bodyid = flex_vertbodyid[vertid]
    xpos = xpos_in[wid, bodyid]
    if flex_centered[flexid]:
        flexvert_xpos_out[wid, vertid] = xpos
        return
    flexvert_xpos_out[wid, vertid] = xmat_in[wid, bodyid] @ flex_vert[vertid] + xpos


@ek.kernel
def _flex_edges(
    nflex: int,
    body_rootid: ek.array[ek.int32],
    body_dofnum: ek.array[ek.int32],
    body_dofadr: ek.array[ek.int32],
    flex_vertadr: ek.array[ek.int32],
    flex_edgeadr: ek.array[ek.int32],
    flex_edgenum: ek.array[ek.int32],
    flex_vertbodyid: ek.array[ek.int32],
    flex_edge: ek.array[ek.vec2i],
    flexedge_J_rowadr: ek.array[ek.int32],
    flexedge_J_colind: ek.array[ek.int32],
    qvel_in: ek.array2d[ek.float32],
    subtree_com_in: ek.array2d[ek.vec3],
    cdof_in: ek.array2d[ek.spatial_vector],
    flexvert_xpos_in: ek.array2d[ek.vec3],
    flexedge_J_out: ek.array2d[ek.float32],
    flexedge_length_out: ek.array2d[ek.float32],
    flexedge_velocity_out: ek.array2d[ek.float32],
):
    wid, edgeid = ek.tid()
    flexid = 0
    for i in range(nflex):
        locid = edgeid - flex_edgeadr[i]
        if locid >= 0 and locid < flex_edgenum[i]:
            flexid = i
            break

    vbase = flex_vertadr[flexid]
    edge_pair = flex_edge[edgeid]
    vbase0 = vbase + edge_pair[0]
    vbase1 = vbase + edge_pair[1]
    pos1 = flexvert_xpos_in[wid, vbase0]
    pos2 = flexvert_xpos_in[wid, vbase1]
    vec = pos2 - pos1
    edge_length = _norm3_smooth(vec)
    edge = vec
    if edge_length != 0.0:
        edge = vec / edge_length
    flexedge_length_out[wid, edgeid] = edge_length

    b1 = flex_vertbodyid[vbase0]
    b2 = flex_vertbodyid[vbase1]
    dofnum1 = body_dofnum[b1]
    dofnum2 = body_dofnum[b2]
    vel = ek.float32(0.0)

    if dofnum1 > 0:
        dofi = body_dofadr[b1]
        offset1 = pos1 - subtree_com_in[wid, body_rootid[b1]]
        for k in range(dofnum1):
            cdof = cdof_in[wid, dofi + k]
            jacp1 = ek.math.spatial_bottom(cdof) + ek.math.cross(ek.math.spatial_top(cdof), offset1)
            vel = vel - ek.math.dot(jacp1, edge) * qvel_in[wid, dofi + k]

    if dofnum2 > 0:
        dofj = body_dofadr[b2]
        offset2 = pos2 - subtree_com_in[wid, body_rootid[b2]]
        for k in range(dofnum2):
            cdof = cdof_in[wid, dofj + k]
            jacp2 = ek.math.spatial_bottom(cdof) + ek.math.cross(ek.math.spatial_top(cdof), offset2)
            vel = vel + ek.math.dot(jacp2, edge) * qvel_in[wid, dofj + k]

    flexedge_velocity_out[wid, edgeid] = vel
    rowadr = flexedge_J_rowadr[edgeid]
    nnz_offset = 0

    if dofnum1 > 0:
        dofi = body_dofadr[b1]
        offset1 = pos1 - subtree_com_in[wid, body_rootid[b1]]
        for k in range(dofnum1):
            cdof = cdof_in[wid, dofi + k]
            jacp1 = ek.math.spatial_bottom(cdof) + ek.math.cross(ek.math.spatial_top(cdof), offset1)
            flexedge_J_out[wid, rowadr + nnz_offset + k] = ek.math.dot(-jacp1, edge)
        nnz_offset = nnz_offset + dofnum1

    if dofnum2 > 0:
        dofj = body_dofadr[b2]
        offset2 = pos2 - subtree_com_in[wid, body_rootid[b2]]
        for k in range(dofnum2):
            cdof = cdof_in[wid, dofj + k]
            jacp2 = ek.math.spatial_bottom(cdof) + ek.math.cross(ek.math.spatial_top(cdof), offset2)
            flexedge_J_out[wid, rowadr + nnz_offset + k] = ek.math.dot(jacp2, edge)


@ek.kernel
def _subtree_vel_forward(
    body_rootid: ek.array[ek.int32],
    body_mass: ek.array2d[ek.float32],
    body_inertia: ek.array2d[ek.vec3],
    xipos_in: ek.array2d[ek.vec3],
    ximat_in: ek.array2d[ek.mat33],
    subtree_com_in: ek.array2d[ek.vec3],
    cvel_in: ek.array2d[ek.spatial_vector],
    subtree_linvel_out: ek.array2d[ek.vec3],
    subtree_angmom_out: ek.array2d[ek.vec3],
    subtree_bodyvel_out: ek.array2d[ek.spatial_vector],
):
    wid, bodyid = ek.tid()

    cvel = cvel_in[wid, bodyid]
    ang = ek.math.spatial_top(cvel)
    lin = ek.math.spatial_bottom(cvel)
    xipos = xipos_in[wid, bodyid]
    ximat = ximat_in[wid, bodyid]
    subtree_com_root = subtree_com_in[wid, body_rootid[bodyid]]

    lin = lin - ek.math.cross(xipos - subtree_com_root, ang)
    subtree_linvel_out[wid, bodyid] = body_mass[wid % body_mass.shape[0], bodyid] * lin

    dv = ek.math.transpose(ximat) @ ang
    inertia = body_inertia[wid % body_inertia.shape[0], bodyid]
    dv = ek.vec3(dv[0] * inertia[0], dv[1] * inertia[1], dv[2] * inertia[2])
    subtree_angmom_out[wid, bodyid] = ximat @ dv
    subtree_bodyvel_out[wid, bodyid] = ek.spatial_vector(
        ang[0],
        ang[1],
        ang[2],
        lin[0],
        lin[1],
        lin[2],
    )


@ek.kernel
def _linear_momentum(
    body_parentid: ek.array[ek.int32],
    body_subtreemass: ek.array2d[ek.float32],
    subtree_linvel_in: ek.array2d[ek.vec3],
    body_tree_: ek.array[ek.int32],
    subtree_linvel_out: ek.array2d[ek.vec3],
):
    wid, nodeid = ek.tid()
    bodyid = body_tree_[nodeid]
    if bodyid != 0:
        pid = body_parentid[bodyid]
        ek.intrinsic.atomic_add(subtree_linvel_out[wid], pid, subtree_linvel_in[wid, bodyid])
    mass = body_subtreemass[wid % body_subtreemass.shape[0], bodyid]
    subtree_linvel_out[wid, bodyid] = subtree_linvel_out[wid, bodyid] / ek.math.max(MJ_MINVAL, mass)


@ek.kernel
def _angular_momentum(
    body_parentid: ek.array[ek.int32],
    body_mass: ek.array2d[ek.float32],
    body_subtreemass: ek.array2d[ek.float32],
    xipos_in: ek.array2d[ek.vec3],
    subtree_com_in: ek.array2d[ek.vec3],
    subtree_linvel_in: ek.array2d[ek.vec3],
    subtree_bodyvel_in: ek.array2d[ek.spatial_vector],
    body_tree_: ek.array[ek.int32],
    subtree_angmom_out: ek.array2d[ek.vec3],
):
    wid, nodeid = ek.tid()
    bodyid = body_tree_[nodeid]
    if bodyid == 0:
        return

    pid = body_parentid[bodyid]
    xipos = xipos_in[wid, bodyid]
    com = subtree_com_in[wid, bodyid]
    com_parent = subtree_com_in[wid, pid]
    vel = subtree_bodyvel_in[wid, bodyid]
    linvel = subtree_linvel_in[wid, bodyid]
    linvel_parent = subtree_linvel_in[wid, pid]
    mass = body_mass[wid % body_mass.shape[0], bodyid]
    subtreemass = body_subtreemass[wid % body_subtreemass.shape[0], bodyid]

    dx = xipos - com
    dv = ek.math.spatial_bottom(vel) - linvel
    dp = dv * mass
    body_angmom = subtree_angmom_out[wid, bodyid] + ek.math.cross(dx, dp)
    subtree_angmom_out[wid, bodyid] = body_angmom

    row = subtree_angmom_out[wid]
    ek.intrinsic.atomic_add(row, pid, body_angmom)

    dx = com - com_parent
    dv = (linvel - linvel_parent) * subtreemass
    ek.intrinsic.atomic_add(row, pid, ek.math.cross(dx, dv))


@ek.kernel
def _cacc_world(
    gravity: ek.array[ek.vec3],
    cacc_out: ek.array2d[ek.spatial_vector],
):
    wid = ek.tid()
    grav = gravity[wid % gravity.shape[0]]
    cacc_out[wid, 0] = ek.spatial_vector(0.0, 0.0, 0.0, -grav[0], -grav[1], -grav[2])


@ek.kernel
def _cacc_branch(
    body_parentid: ek.array[ek.int32],
    body_dofnum: ek.array[ek.int32],
    body_dofadr: ek.array[ek.int32],
    body_branches: ek.array[ek.int32],
    body_branch_start: ek.array[ek.int32],
    qvel_in: ek.array2d[ek.float32],
    qacc_in: ek.array2d[ek.float32],
    cdof_in: ek.array2d[ek.spatial_vector],
    cdof_dot_in: ek.array2d[ek.spatial_vector],
    flg_acc: bool,
    cacc_out: ek.array2d[ek.spatial_vector],
):
    wid, branchid = ek.tid()
    start = body_branch_start[branchid]
    end = body_branch_start[branchid + 1]

    bodyid = body_branches[start]
    parentid = body_parentid[bodyid]
    cacc = cacc_out[wid, parentid]
    i = start
    while i < end:
        bodyid = body_branches[i]
        dofnum = body_dofnum[bodyid]
        dofadr = body_dofadr[bodyid]
        for j in range(dofnum):
            dofid = dofadr + j
            cacc += cdof_dot_in[wid, dofid] * qvel_in[wid, dofid]
            if flg_acc:
                cacc += cdof_in[wid, dofid] * qacc_in[wid, dofid]
        cacc_out[wid, bodyid] = cacc
        i += 1


@ek.kernel
def _cfrc(
    cinert_in: ek.array2d[vec10],
    cvel_in: ek.array2d[ek.spatial_vector],
    cacc_in: ek.array2d[ek.spatial_vector],
    cfrc_ext_in: ek.array2d[ek.spatial_vector],
    flg_cfrc_ext: bool,
    cfrc_int_out: ek.array2d[ek.spatial_vector],
):
    wid, bodyid = ek.tid()
    if bodyid == 0:
        cfrc_int_out[wid, 0] = ek.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return

    cinert = cinert_in[wid, bodyid]
    cvel = cvel_in[wid, bodyid]
    force = _inert_vec_smooth(cinert, cacc_in[wid, bodyid])
    force += _motion_cross_force(cvel, _inert_vec_smooth(cinert, cvel))
    if flg_cfrc_ext:
        force -= cfrc_ext_in[wid, bodyid]
    cfrc_int_out[wid, bodyid] = force


@ek.kernel
def _cfrc_backward(
    body_parentid: ek.array[ek.int32],
    cfrc_int_in: ek.array2d[ek.spatial_vector],
    body_tree_: ek.array[ek.int32],
    cfrc_int_out: ek.array2d[ek.spatial_vector],
):
    wid, nodeid = ek.tid()
    bodyid = body_tree_[nodeid]
    parentid = body_parentid[bodyid]
    if bodyid != 0:
        ek.intrinsic.atomic_add(cfrc_int_out[wid], parentid, cfrc_int_in[wid, bodyid])


@ek.kernel
def _qfrc_bias(
    dof_bodyid: ek.array[ek.int32],
    cdof_in: ek.array2d[ek.spatial_vector],
    cfrc_int_in: ek.array2d[ek.spatial_vector],
    qfrc_bias_out: ek.array2d[ek.float32],
):
    wid, dofid = ek.tid()
    bodyid = dof_bodyid[dofid]
    qfrc_bias_out[wid, dofid] = _spatial_dot(cdof_in[wid, dofid], cfrc_int_in[wid, bodyid])


@ek.kernel
def _cfrc_ext(
    body_rootid: ek.array[ek.int32],
    xfrc_applied_in: ek.array2d[ek.spatial_vector],
    xipos_in: ek.array2d[ek.vec3],
    subtree_com_in: ek.array2d[ek.vec3],
    cfrc_ext_out: ek.array2d[ek.spatial_vector],
):
    wid, bodyid = ek.tid()
    if bodyid == 0:
        cfrc_ext_out[wid, 0] = ek.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return

    xfrc_applied = xfrc_applied_in[wid, bodyid]
    force = ek.math.spatial_top(xfrc_applied)
    torque = ek.math.spatial_bottom(xfrc_applied)
    subtree_com = subtree_com_in[wid, body_rootid[bodyid]]
    offset = subtree_com - xipos_in[wid, bodyid]
    torque = torque - ek.math.cross(offset, force)
    cfrc_ext_out[wid, bodyid] = ek.spatial_vector(
        torque[0],
        torque[1],
        torque[2],
        force[0],
        force[1],
        force[2],
    )


@ek.kernel
def _count_equality_constraints(
    eq_type: ek.array[ek.int32],
    ne_in: ek.array[ek.int32],
    efc_type_in: ek.array2d[ek.int32],
    efc_id_in: ek.array2d[ek.int32],
    ne_connect_out: ek.array[ek.int32],
    ne_weld_out: ek.array[ek.int32],
):
    wid, efcid = ek.tid()
    if efcid >= ne_in[wid]:
        return
    eq_id = efc_id_in[wid, efcid]
    eq_constraint_type = eq_type[eq_id]
    if eq_constraint_type == EqType.CONNECT:
        ek.intrinsic.atomic_add(ne_connect_out, wid, 1)
    elif eq_constraint_type == EqType.WELD:
        ek.intrinsic.atomic_add(ne_weld_out, wid, 1)


@ek.kernel
def _cfrc_ext_equality(
    body_rootid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    site_pos: ek.array2d[ek.vec3],
    eq_obj1id: ek.array[ek.int32],
    eq_obj2id: ek.array[ek.int32],
    eq_objtype: ek.array[ek.int32],
    eq_data: ek.array2d[vec11],
    xpos_in: ek.array2d[ek.vec3],
    xmat_in: ek.array2d[ek.mat33],
    subtree_com_in: ek.array2d[ek.vec3],
    efc_id_in: ek.array2d[ek.int32],
    efc_force_in: ek.array2d[ek.float32],
    ne_connect_in: ek.array[ek.int32],
    ne_weld_in: ek.array[ek.int32],
    cfrc_ext_out: ek.array2d[ek.spatial_vector],
):
    wid, eqid = ek.tid()
    ne_connect = ne_connect_in[wid]
    ne_weld = ne_weld_in[wid]
    is_connect = 3 * eqid < ne_connect
    if not is_connect and 6 * eqid >= 2 * ne_connect + ne_weld:
        return

    efcid = 3 * eqid
    cfrc_torque = ek.vec3(0.0, 0.0, 0.0)
    if not is_connect:
        efcid = 6 * eqid - ne_connect
        cfrc_torque = ek.vec3(
            efc_force_in[wid, efcid + 3],
            efc_force_in[wid, efcid + 4],
            efc_force_in[wid, efcid + 5],
        )

    cfrc_force = ek.vec3(
        efc_force_in[wid, efcid + 0],
        efc_force_in[wid, efcid + 1],
        efc_force_in[wid, efcid + 2],
    )
    eq_model_id = efc_id_in[wid, efcid]
    eq_data_ = eq_data[wid % eq_data.shape[0], eq_model_id]
    body_semantic = eq_objtype[eq_model_id] == ObjType.BODY

    obj1 = eq_obj1id[eq_model_id]
    obj2 = eq_obj2id[eq_model_id]
    bodyid1 = site_bodyid[obj1]
    bodyid2 = site_bodyid[obj2]
    if body_semantic:
        bodyid1 = obj1
        bodyid2 = obj2

    if bodyid1 != 0:
        site_wid = wid % site_pos.shape[0]
        offset = site_pos[site_wid, obj1]
        if body_semantic and is_connect:
            offset = ek.vec3(eq_data_[0], eq_data_[1], eq_data_[2])
        elif body_semantic:
            offset = ek.vec3(eq_data_[3], eq_data_[4], eq_data_[5])
        pos = xmat_in[wid, bodyid1] @ offset + xpos_in[wid, bodyid1]
        dif = subtree_com_in[wid, body_rootid[bodyid1]] - pos
        torque = cfrc_torque - ek.math.cross(dif, cfrc_force)
        cfrc_com = ek.spatial_vector(
            torque[0],
            torque[1],
            torque[2],
            cfrc_force[0],
            cfrc_force[1],
            cfrc_force[2],
        )
        ek.intrinsic.atomic_add(cfrc_ext_out[wid], bodyid1, cfrc_com)

    if bodyid2 != 0:
        site_wid = wid % site_pos.shape[0]
        offset = site_pos[site_wid, obj2]
        if body_semantic and is_connect:
            offset = ek.vec3(eq_data_[3], eq_data_[4], eq_data_[5])
        elif body_semantic:
            offset = ek.vec3(eq_data_[0], eq_data_[1], eq_data_[2])
        pos = xmat_in[wid, bodyid2] @ offset + xpos_in[wid, bodyid2]
        dif = subtree_com_in[wid, body_rootid[bodyid2]] - pos
        torque = cfrc_torque - ek.math.cross(dif, cfrc_force)
        cfrc_com = ek.spatial_vector(
            torque[0],
            torque[1],
            torque[2],
            cfrc_force[0],
            cfrc_force[1],
            cfrc_force[2],
        )
        ek.intrinsic.atomic_sub(cfrc_ext_out[wid], bodyid2, cfrc_com)


@ek.func
def transform_force(force: ek.vec3, torque: ek.vec3, offset: ek.vec3) -> ek.spatial_vector:
    torque = torque - ek.math.cross(offset, force)
    return ek.spatial_vector(
        torque[0],
        torque[1],
        torque[2],
        force[0],
        force[1],
        force[2],
    )


@ek.func
def _transform_spatial_force(force: ek.spatial_vector, offset: ek.vec3) -> ek.spatial_vector:
    force_top = ek.math.spatial_top(force)
    force_bottom = ek.math.spatial_bottom(force)
    return transform_force(force_top, force_bottom, offset)


@ek.kernel
def _cfrc_ext_contact(
    opt_cone: int,
    body_rootid: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    subtree_com_in: ek.array2d[ek.vec3],
    contact_pos_in: ek.array[ek.vec3],
    contact_frame_in: ek.array[ek.mat33],
    contact_friction_in: ek.array[vec5],
    contact_dim_in: ek.array[ek.int32],
    contact_geom_in: ek.array[ek.vec2i],
    contact_efc_address_in: ek.array2d[ek.int32],
    contact_worldid_in: ek.array[ek.int32],
    efc_force_in: ek.array2d[ek.float32],
    njmax_in: int,
    nacon_in: ek.array[ek.int32],
    cfrc_ext_out: ek.array2d[ek.spatial_vector],
):
    contactid = ek.tid()
    if contactid >= nacon_in[0]:
        return

    geom = contact_geom_in[contactid]
    id1 = geom_bodyid[geom[0]]
    id2 = geom_bodyid[geom[1]]
    if id1 == 0 and id2 == 0:
        return

    wid = contact_worldid_in[contactid]
    force = contact_force_fn(
        opt_cone,
        contact_frame_in,
        contact_friction_in,
        contact_dim_in,
        contact_efc_address_in,
        efc_force_in,
        njmax_in,
        nacon_in,
        wid,
        contactid,
        True,
    )
    pos = contact_pos_in[contactid]
    if id1 != 0:
        com1 = subtree_com_in[wid, body_rootid[id1]]
        ek.intrinsic.atomic_sub(cfrc_ext_out[wid], id1, _transform_spatial_force(force, com1 - pos))
    if id2 != 0:
        com2 = subtree_com_in[wid, body_rootid[id2]]
        ek.intrinsic.atomic_add(cfrc_ext_out[wid], id2, _transform_spatial_force(force, com2 - pos))


def _runtime_device(d: Data) -> str:
    device = getattr(d.qpos, "device", None)
    if device is None:
        raise ValueError("d.qpos.device is required by the formal smooth runtime")
    return str(device)


def _require_array(value: object | None, name: str) -> object:
    if value is None:
        raise ValueError(f"{name} is required by smooth.tendon spatial tendon contract")
    return value


def kinematics(m: Model, d: Data) -> None:
    """Compute forward kinematics for all bodies, sites, geoms, and flex elements."""
    device = _runtime_device(d)
    nworld = int(d.nworld)
    ek.launch(
        _kinematics_branch,
        args=[
            m.qpos0,
            m.body_parentid,
            m.body_mocapid,
            m.body_jntnum,
            m.body_jntadr,
            m.body_pos,
            m.body_quat,
            m.jnt_type,
            m.jnt_qposadr,
            m.jnt_pos,
            m.jnt_axis,
            m.body_branches,
            m.body_branch_start,
            d.qpos,
            d.mocap_pos,
            d.mocap_quat,
            d.xpos,
            d.xquat,
            d.xanchor,
            d.xaxis,
        ],
        device=device,
        dim=(nworld, int(m.nbranch)),
    )
    ek.launch(_compute_body_matrices, args=[d.xquat, d.xmat], device=device, dim=(nworld, int(m.nbody)))
    ek.launch(
        _compute_body_inertial_frames,
        args=[m.body_ipos, m.body_iquat, d.xpos, d.xquat, d.xipos, d.ximat],
        device=device,
        dim=(nworld, int(m.nbody)),
    )
    ek.launch(
        _geom_local_to_global,
        args=[m.geom_bodyid, m.geom_pos, m.geom_quat, d.xpos, d.xquat, d.geom_xpos, d.geom_xmat],
        device=device,
        dim=(nworld, int(m.ngeom)),
    )
    ek.launch(
        _site_local_to_global,
        args=[m.site_bodyid, m.site_pos, m.site_quat, d.xpos, d.xquat, d.site_xpos, d.site_xmat],
        device=device,
        dim=(nworld, int(m.nsite)),
    )


def com_pos(m: Model, d: Data) -> None:
    """Compute subtree center of mass positions."""
    device = _runtime_device(d)
    nworld = int(d.nworld)
    ek.launch(_subtree_com_init, args=[m.body_mass, d.xipos, d.subtree_com], device=device, dim=(nworld, int(m.nbody)))
    for body_tree in reversed(m.body_tree):
        ek.launch(
            _subtree_com_acc,
            args=[m.body_parentid, d.subtree_com, body_tree, d.subtree_com],
            device=device,
            dim=(nworld, int(body_tree.shape[0])),
        )
    ek.launch(_subtree_div, args=[m.body_subtreemass, d.subtree_com, d.subtree_com], device=device, dim=(nworld, int(m.nbody)))
    ek.launch(
        _cinert,
        args=[m.body_rootid, m.body_mass, m.body_inertia, d.xipos, d.ximat, d.subtree_com, d.cinert],
        device=device,
        dim=(nworld, int(m.nbody)),
    )
    ek.launch(
        _cdof,
        args=[m.body_rootid, m.jnt_type, m.jnt_dofadr, m.jnt_bodyid, d.xmat, d.xanchor, d.xaxis, d.subtree_com, d.cdof],
        device=device,
        dim=(nworld, int(m.njnt)),
    )


def camlight(m: Model, d: Data) -> None:
    """Compute camera and light positions and orientations."""
    device = _runtime_device(d)
    nworld = int(d.nworld)
    ek.launch(
        _cam_local_to_global,
        args=[
            m.cam_mode,
            m.cam_bodyid,
            m.cam_targetbodyid,
            m.cam_pos,
            m.cam_quat,
            m.cam_poscom0,
            m.cam_pos0,
            m.cam_mat0,
            d.xpos,
            d.xquat,
            d.subtree_com,
            d.cam_xpos,
            d.cam_xmat,
        ],
        device=device,
        dim=(nworld, int(m.ncam)),
    )
    ek.launch(
        _light_local_to_global,
        args=[
            m.light_mode,
            m.light_bodyid,
            m.light_targetbodyid,
            m.light_pos,
            m.light_dir,
            m.light_poscom0,
            m.light_pos0,
            m.light_dir0,
            d.xpos,
            d.xquat,
            d.subtree_com,
            d.light_xpos,
            d.light_xdir,
        ],
        device=device,
        dim=(nworld, int(m.nlight)),
    )


def flex(m: Model, d: Data) -> None:
    """Compute flex element positions, velocities, and edge lengths."""
    device = _runtime_device(d)
    nworld = int(d.nworld)
    if int(m.nflexvert) > 0:
        ek.launch(
            _flex_vertices,
            args=[m.nflex, m.flex_vertadr, m.flex_vertnum, m.flex_vertbodyid, m.flex_vert, m.flex_centered, d.xpos, d.xmat, d.flexvert_xpos],
            device=device,
            dim=(nworld, int(m.nflexvert)),
        )
    if int(m.nflexedge) > 0:
        ek.launch(
            _flex_edges,
            args=[
                m.nflex,
                m.body_rootid,
                m.body_dofnum,
                m.body_dofadr,
                m.flex_vertadr,
                m.flex_edgeadr,
                m.flex_edgenum,
                m.flex_vertbodyid,
                m.flex_edge,
                m.flexedge_J_rowadr,
                m.flexedge_J_colind,
                d.qvel,
                d.subtree_com,
                d.cdof,
                d.flexvert_xpos,
                d.flexedge_J,
                d.flexedge_length,
                d.flexedge_velocity,
            ],
            device=device,
            dim=(nworld, int(m.nflexedge)),
        )


def crb(m: Model, d: Data) -> None:
    """Compute composite rigid body inertias and the joint-space inertia matrix."""
    device = _runtime_device(d)
    nworld = int(d.nworld)
    ek.copy(d.crb, d.cinert)
    for body_tree in reversed(m.body_tree):
        ek.launch(
            _crb_accumulate,
            args=[m.body_parentid, d.crb, body_tree, d.crb],
            device=device,
            dim=(nworld, int(body_tree.size)),
        )
    ek.memset_zero(d.M)
    ek.launch(
        _M,
        args=[m.dof_bodyid, m.dof_parentid, m.dof_armature, m.M_rownnz, m.M_rowadr, d.cdof, d.crb, d.M],
        device=device,
        dim=(nworld, int(m.nv)),
    )


def _factor_i_sparse(m: Model, d: Data, M: ek.array2d[ek.float32], L: ek.array2d[ek.float32], D: ek.array2d[ek.float32]):
    """Sparse L'*D*L factorization of inertia-like matrix M, assumed spd."""
    device = str(M.device)
    block_total = int(getattr(m, "qLD_block_total", 0))
    L_ldl = L[:, block_total:] if block_total > 0 else L
    ek.copy(L_ldl, M)
    for i in reversed(range(len(m.qLD_updates))):
        qLD_updates = m.qLD_updates[i]
        ek.launch(
            _qLD_acc,
            args=[m.M_rownnz, m.M_rowadr, qLD_updates, L_ldl, L_ldl],
            device=device,
            dim=(int(d.nworld), int(qLD_updates.size)),
        )
    ek.launch(
        _qLDiag_div,
        args=[m.M_rownnz, m.M_rowadr, L_ldl, D],
        device=device,
        dim=(int(d.nworld), int(m.nv)),
    )


@ek.kernel
def _factor_simple(
    M_rownnz: ek.array[ek.int32],
    M_rowadr: ek.array[ek.int32],
    M_in: ek.array2d[ek.float32],
    simple_dofs: ek.array[ek.int32],
    D_out: ek.array2d[ek.float32],
):
    worldid, simpleid = ek.tid()
    dofid = simple_dofs[simpleid]
    diag = M_rowadr[dofid] + M_rownnz[dofid] - 1
    D_out[worldid, dofid] = 1.0 / M_in[worldid, diag]


def _factor_block_dense(m: Model, d: Data, M: ek.array2d[ek.float32], L: ek.array2d[ek.float32]):
    """Factor dense blocks into the packed qLD block region."""
    device = str(M.device)
    for tile in m.M_tiles:
        # Use one shared-memory capacity class for small dense blocks; larger
        # blocks retain the public tile fallback instead of creating size-specific kernels.
        block_dim = 32 if int(tile.size) <= 16 else min(64, max(32, int(m.block_dim.cholesky_factorize)))
        if not device.startswith("cpu") and int(tile.size) <= 48:
            ek.launch(
                _qld_factorize_cooperative_kernel_builder(int(tile.size)),
                args=[m.qLD_block_adr, M, tile.elemid, tile.adr, L],
                device=device,
                dim=(int(d.nworld), int(tile.adr.size)),
                tile_group_size=block_dim,
            )
        else:
            ek.launch(
                _tile_cholesky_factorize_block(tile),
                args=[m.qLD_block_adr, M, tile.elemid, tile.adr, L],
                device=device,
                dim=(int(d.nworld), int(tile.adr.size)),
                tile_group_size=block_dim,
            )


def _factor_i_dense(m: Model, d: Data, M: ek.array2d[ek.float32], L: ek.array2d[ek.float32]):
    """Dense Cholesky factorization of inertia-like matrix M, assumed spd."""
    _factor_block_dense(m, d, M, L)


def factor_m(m: Model, d: Data) -> None:
    """Factorization of inertia-like matrix M, assumed spd."""
    if bool(getattr(m, "qLD_has_dense", False)):
        _factor_block_dense(m, d, d.M, d.qLD)
    if bool(getattr(m, "qLD_has_sparse", True)):
        _factor_i_sparse(m, d, d.M, d.qLD, d.qLDiagInv)
    if bool(getattr(m, "qLD_has_simple", False)):
        ek.launch(
            _factor_simple,
            args=[m.M_rownnz, m.M_rowadr, d.M, m.qLD_simple_dofs, d.qLDiagInv],
            device=_runtime_device(d),
            dim=(int(d.nworld), int(m.qLD_simple_dofs.size)),
        )


def _solve_LD_sparse(
    m: Model,
    d: Data,
    L: ek.array2d[ek.float32],
    D: ek.array2d[ek.float32],
    x: ek.array2d[ek.float32],
    y: ek.array2d[ek.float32],
) -> None:
    """Computes sparse backsubstitution: x = inv(L'*D*L)*y."""
    nlevels = len(m.qLD_updates)
    device = str(L.device)
    block_total = int(getattr(m, "qLD_block_total", 0))
    L_ldl = L[:, block_total:] if block_total > 0 else L
    # Warp launches dim=(nworld, block_dim) with block_dim=m.block_dim.solve_LD_sparse_fused.
    # Ektro runtime-index atomic_sub loses colliding updates inside a tile, so keep one
    # lane per world until that intrinsic is fixed. Host dim stays (d.nworld, 1).
    dim_block = 1
    ek.launch(
        _solve_LD_sparse_fused(int(m.nv), nlevels),
        args=[L_ldl, D, m.qLD_all_updates, m.qLD_level_offsets, y, x],
        device=device,
        dim=(int(d.nworld), 1),
    )


@ek.kernel
def _solve_simple(
    simple_dofs: ek.array[ek.int32],
    D: ek.array2d[ek.float32],
    y: ek.array2d[ek.float32],
    x_out: ek.array2d[ek.float32],
):
    worldid, simpleid = ek.tid()
    dofid = simple_dofs[simpleid]
    x_out[worldid, dofid] = D[worldid, dofid] * y[worldid, dofid]


def _solve_block_dense(m: Model, d: Data, L: ek.array2d[ek.float32], x: ek.array2d[ek.float32], y: ek.array2d[ek.float32]):
    device = str(L.device)
    for tile in m.M_tiles:
        block_dim = int(m.block_dim.cholesky_solve) if int(tile.size) <= 40 else 32
        if not device.startswith("cpu") and int(tile.size) <= 48:
            ek.launch(
                _qld_solve_cooperative_kernel_builder(int(tile.size)),
                args=[m.qLD_block_adr, tile.adr, L, y, x],
                device=device,
                dim=(int(d.nworld), int(tile.adr.size)),
                tile_group_size=block_dim,
            )
        else:
            ek.launch(
                _tile_cholesky_solve_block(tile),
                args=[m.qLD_block_adr, tile.adr, L, y, x],
                device=device,
                dim=(int(d.nworld), int(tile.adr.size)),
                tile_group_size=block_dim,
            )


def _solve_LD_dense(
    m: Model,
    d: Data,
    L: ek.array2d[ek.float32],
    x: ek.array2d[ek.float32],
    y: ek.array2d[ek.float32],
) -> None:
    """Computes dense backsubstitution: x = inv(U.T @ U) * y."""
    _solve_block_dense(m, d, L, x, y)


def solve_LD(
    m: Model,
    d: Data,
    L: ek.array2d[ek.float32],
    D: ek.array2d[ek.float32],
    x: ek.array2d[ek.float32],
    y: ek.array2d[ek.float32],
) -> None:
    """Computes backsubstitution for the inertia factorization."""
    if bool(getattr(m, "qLD_has_dense", False)):
        _solve_block_dense(m, d, L, x, y)
    if bool(getattr(m, "qLD_has_sparse", True)):
        _solve_LD_sparse(m, d, L, D, x, y)
    if bool(getattr(m, "qLD_has_simple", False)):
        ek.launch(
            _solve_simple,
            args=[m.qLD_simple_dofs, D, y, x],
            device=_runtime_device(d),
            dim=(int(d.nworld), int(m.qLD_simple_dofs.size)),
        )


def solve_m(
    m: Model,
    d: Data,
    x: ek.array2d[ek.float32],
    y: ek.array2d[ek.float32],
) -> None:
    """Computes backsubstitution: x = qLD * y."""
    solve_LD(m, d, d.qLD, d.qLDiagInv, x, y)


def _factor_solve_i_dense(
    m: Model,
    d: Data,
    M: ek.array2d[ek.float32],
    x: ek.array2d[ek.float32],
    y: ek.array2d[ek.float32],
    L: ek.array2d[ek.float32],
) -> None:
    _factor_solve_block_dense(m, d, M, x, y, L)


@ek.kernel
def _factor_solve_simple(
    M_rownnz: ek.array[ek.int32],
    M_rowadr: ek.array[ek.int32],
    M_in: ek.array2d[ek.float32],
    simple_dofs: ek.array[ek.int32],
    y: ek.array2d[ek.float32],
    D_out: ek.array2d[ek.float32],
    x_out: ek.array2d[ek.float32],
):
    worldid, simpleid = ek.tid()
    dofid = simple_dofs[simpleid]
    diag = M_rowadr[dofid] + M_rownnz[dofid] - 1
    inv = 1.0 / M_in[worldid, diag]
    D_out[worldid, dofid] = inv
    x_out[worldid, dofid] = inv * y[worldid, dofid]


def _factor_solve_block_dense(
    m: Model,
    d: Data,
    M: ek.array2d[ek.float32],
    x: ek.array2d[ek.float32],
    y: ek.array2d[ek.float32],
    L: ek.array2d[ek.float32],
    store_factor: bool = True,
):
    device = str(M.device)
    for tile in m.M_tiles:
        # A 64-lane group covers the shared-capacity class (up to 48 rows)
        # without launching idle lanes from larger model defaults.
        block_dim = 32 if int(tile.size) <= 16 else min(64, max(32, int(m.block_dim.cholesky_factorize_solve)))
        if not device.startswith("cpu") and int(tile.size) <= 48:
            # Built per compile-time block size, like the solver's Cholesky
            # capacity classes.
            ek.launch(
                _qld_factorize_solve_cooperative_kernel_builder(int(tile.size)),
                args=[m.qLD_block_adr, M, tile.elemid, tile.adr, y, x, L, store_factor],
                device=device,
                dim=(int(d.nworld), int(tile.adr.size)),
                tile_group_size=block_dim,
            )
        else:
            ek.launch(
                _tile_cholesky_factorize_solve_block(tile),
                args=[m.qLD_block_adr, M, tile.elemid, tile.adr, y, x, L],
                device=device,
                dim=(int(d.nworld), int(tile.adr.size)),
                tile_group_size=block_dim,
            )


def factor_solve_i(
    m: Model,
    d: Data,
    M: ek.array2d[ek.float32],
    L: ek.array2d[ek.float32],
    D: ek.array2d[ek.float32],
    x: ek.array2d[ek.float32],
    y: ek.array2d[ek.float32],
) -> None:
    """Factorizes and solves the inertia-like linear system."""
    if bool(getattr(m, "qLD_has_dense", False)):
        _factor_solve_block_dense(m, d, M, x, y, L)
    if bool(getattr(m, "qLD_has_sparse", True)):
        _factor_i_sparse(m, d, M, L, D)
        _solve_LD_sparse(m, d, L, D, x, y)
    if bool(getattr(m, "qLD_has_simple", False)):
        ek.launch(
            _factor_solve_simple,
            args=[m.M_rownnz, m.M_rowadr, M, m.qLD_simple_dofs, y, D, x],
            device=_runtime_device(d),
            dim=(int(d.nworld), int(m.qLD_simple_dofs.size)),
        )


def _factor_solve_i_no_factor_output(
    m: Model,
    d: Data,
    M: ek.array2d[ek.float32],
    L: ek.array2d[ek.float32],
    D: ek.array2d[ek.float32],
    x: ek.array2d[ek.float32],
    y: ek.array2d[ek.float32],
) -> None:
    """Solve a temporary inertia system without persisting its factor."""
    if bool(getattr(m, "qLD_has_dense", False)):
        _factor_solve_block_dense(m, d, M, x, y, L, store_factor=False)
    if bool(getattr(m, "qLD_has_sparse", True)):
        _factor_i_sparse(m, d, M, L, D)
        _solve_LD_sparse(m, d, L, D, x, y)
    if bool(getattr(m, "qLD_has_simple", False)):
        ek.launch(
            _factor_solve_simple,
            args=[m.M_rownnz, m.M_rowadr, M, m.qLD_simple_dofs, y, D, x],
            device=_runtime_device(d),
            dim=(int(d.nworld), int(m.qLD_simple_dofs.size)),
        )


def factor_solve_lu(
    m: Model,
    d: Data,
    qLU: ek.array2d[ek.float32],
    qacc: ek.array2d[ek.float32],
    qfrc: ek.array2d[ek.float32],
) -> None:
    """Factorize and solve non-symmetric implicit system: qacc = A \\ qfrc."""
    ek.launch(
        _factor_solve_lu_sparse_fused(int(m.nv)),
        args=[m.D_rownnz, m.D_rowadr, m.D_diag, m.D_colind, qfrc, qacc, qLU],
        device=str(qLU.device),
        dim=int(d.nworld),
    )


def _tendon_wrap_counts(m: Model) -> tuple[int, int, int, int, int]:
    plan = getattr(m, "_static_model_metadata", None)
    if plan is None:
        raise ValueError("Model._static_model_metadata is required by smooth.tendon")
    if not plan.tendon_validated:
        raise NotImplementedError("smooth.tendon model validation failed during put_model")
    return plan.tendon_wrap_counts


def _tendon_core(m: Model, d: Data, wrap_geom_xpos) -> None:
    if int(m.ntendon) == 0:
        return

    joint_wrap_count, site_pair_count, site_wrap_count, pulley_wrap_count, geom_wrap_count = _tendon_wrap_counts(m)
    ek.memset_zero(d.ten_length)
    ek.memset_zero(d.ten_J)

    device = _runtime_device(d)
    nworld = int(d.nworld)
    ek.launch(
        _joint_tendon,
        args=[
            m.jnt_qposadr,
            m.jnt_dofadr,
            m.ten_J_rownnz,
            m.ten_J_rowadr,
            m.ten_J_colind,
            m.wrap_objid,
            m.wrap_prm,
            m.tendon_jnt_adr,
            m.wrap_jnt_adr,
            d.qpos,
            d.ten_J,
            d.ten_length,
        ],
        device=device,
        dim=(nworld, joint_wrap_count),
    )
    ek.launch(
        _spatial_site_tendon,
        args=[
            m.body_parentid,
            m.body_rootid,
            m.body_dofnum,
            m.body_dofadr,
            m.site_bodyid,
            m.ten_J_rownnz,
            m.ten_J_rowadr,
            m.ten_J_colind,
            m.wrap_objid,
            m.tendon_site_pair_adr,
            m.wrap_site_pair_adr,
            m.wrap_pulley_scale,
            d.site_xpos,
            d.subtree_com,
            d.cdof,
            d.ten_J,
            d.ten_length,
        ],
        device=device,
        dim=(nworld, site_pair_count),
    )
    ek.memset_zero(wrap_geom_xpos)
    ek.launch(
        _spatial_geom_tendon,
        args=[
            m.body_parentid,
            m.body_rootid,
            m.body_dofnum,
            m.body_dofadr,
            m.geom_bodyid,
            m.geom_size,
            m.site_bodyid,
            m.ten_J_rownnz,
            m.ten_J_rowadr,
            m.ten_J_colind,
            m.wrap_type,
            m.wrap_objid,
            m.wrap_prm,
            m.tendon_geom_adr,
            m.wrap_geom_adr,
            m.wrap_pulley_scale,
            _require_array(d.geom_xpos, "d.geom_xpos"),
            _require_array(d.geom_xmat, "d.geom_xmat"),
            d.site_xpos,
            d.subtree_com,
            d.cdof,
            d.ten_J,
            d.ten_length,
            wrap_geom_xpos,
        ],
        device=device,
        dim=(nworld, geom_wrap_count),
    )
    if site_wrap_count + pulley_wrap_count + geom_wrap_count == 0:
        return

    ten_wrapadr = _require_array(d.ten_wrapadr, "d.ten_wrapadr")
    ten_wrapnum = _require_array(d.ten_wrapnum, "d.ten_wrapnum")
    wrap_obj = _require_array(d.wrap_obj, "d.wrap_obj")
    wrap_xpos = _require_array(d.wrap_xpos, "d.wrap_xpos")
    ek.memset_zero(wrap_obj)
    ek.memset_zero(wrap_xpos)
    ek.launch(
        _spatial_tendon_wrap,
        args=[
            int(m.ntendon),
            m.tendon_adr,
            m.tendon_num,
            m.wrap_type,
            m.wrap_objid,
            d.site_xpos,
            wrap_geom_xpos,
            ten_wrapadr,
            ten_wrapnum,
            wrap_obj,
            wrap_xpos,
        ],
        device=device,
        dim=nworld,
    )


def tendon(m: Model, d: Data) -> None:
    """Compute tendon length/J for supported fixed joint and site-only tendons."""

    if int(m.ntendon) == 0:
        return
    geom_wrap_count = int(_tendon_wrap_counts(m)[4])
    scratch = ek.zeros(
        (int(d.nworld), max(1, geom_wrap_count)),
        dtype=ek.spatial_vector,
        device=_runtime_device(d),
    )
    _tendon_core(m, d, scratch)


def tendon_armature(m: Model, d: Data) -> None:
    """Add tendon armature contribution into the already-built mass matrix."""
    tendon_dim = int(m.ntendon)
    if tendon_dim == 0:
        return

    sparse_dim = int(m.max_ten_J_rownnz)
    ek.launch(
        _tendon_armature,
        args=[
            m.dof_parentid,
            m.ten_J_rownnz,
            m.ten_J_rowadr,
            m.ten_J_colind,
            m.tendon_armature,
            m.M_rownnz,
            m.M_rowadr,
            d.ten_J,
            d.M,
        ],
        device=_runtime_device(d),
        dim=(int(d.nworld), tendon_dim, sparse_dim),
    )


def _raise_unsupported_transmission(reason: str, actid: int, detail: str) -> None:
    raise NotImplementedError(f"smooth.transmission {reason}; actuator {actid} {detail}")


def _validate_joint_tendon_transmission(m: Model) -> None:
    plan = getattr(m, "_static_model_metadata", None)
    if plan is None:
        raise ValueError("Model._static_model_metadata is required by smooth.transmission")
    if not plan.transmission_validated:
        raise NotImplementedError("smooth.transmission model validation failed during put_model")


@event_scope
def transmission(m: Model, d: Data):
    """Computes actuator/transmission lengths and moments.

    Updates the actuator length and moments for all actuators in the model, including joint
    and tendon transmissions.
    """
    device = _runtime_device(d)
    # TODO(team): investigate pre-computing moment_rownnz, moment_rowadr, moment_colind
    cache_key = (id(d), device, int(d.nworld))
    cached_nnz = _TRANSMISSION_MOMENT_NNZ_CACHE.get(cache_key)
    if cached_nnz is not None and cached_nnz[0]() is d:
        moment_nnz = cached_nnz[1]
    else:
        moment_nnz = ek.zeros((d.nworld,), dtype=ek.int32, device=device)
        _TRANSMISSION_MOMENT_NNZ_CACHE[cache_key] = (
            weakref.ref(
                d,
                lambda ref, key=cache_key, cache=_TRANSMISSION_MOMENT_NNZ_CACHE: cache.pop(key, None),
            ),
            moment_nnz,
        )

    # The transmission kernel uses this counter as a per-step atomic cursor.
    ek.memset_zero(moment_nnz)
    ek.launch(
        _transmission,
        args=[
            m.nv,
            m.body_parentid,
            m.body_rootid,
            m.body_weldid,
            m.body_dofnum,
            m.body_dofadr,
            m.jnt_type,
            m.jnt_qposadr,
            m.jnt_dofadr,
            m.dof_bodyid,
            m.dof_parentid,
            m.site_bodyid,
            m.site_quat,
            m.ten_J_rownnz,
            m.ten_J_rowadr,
            m.ten_J_colind,
            m.actuator_trntype,
            m.actuator_trnid,
            m.actuator_gear,
            m.actuator_cranklength,
            m.body_isdofancestor,
            d.qpos,
            d.xquat,
            d.site_xpos,
            d.site_xmat,
            d.subtree_com,
            d.cdof,
            d.ten_J,
            d.ten_length,
            moment_nnz,
            d.actuator_length,
            d.moment_rownnz,
            d.moment_rowadr,
            d.moment_colind,
            d.actuator_moment,
        ],
        device=device,
        dim=(d.nworld, m.nu),
    )

    if m.nacttrnbody:
        # compute moments
        ncon = ek.zeros((d.nworld, m.nacttrnbody), dtype=ek.int32, device=device)

        ek.launch(
            _transmission_body_moment,
            args=[
                m.opt.cone,
                m.body_parentid,
                m.body_rootid,
                m.dof_bodyid,
                m.geom_bodyid,
                m.actuator_trnid,
                m.body_isdofancestor,
                m.actuator_trntype_body_adr,
                d.subtree_com,
                d.cdof,
                d.moment_rowadr,
                d.contact.dist,
                d.contact.pos,
                d.contact.frame,
                d.contact.includemargin,
                d.contact.dim,
                d.contact.geom,
                d.contact.efc_address,
                d.contact.worldid,
                d.efc.J_rownnz,
                d.efc.J_rowadr,
                d.efc.J_colind,
                d.efc.J,
                d.nacon,
                m.is_sparse,
                d.actuator_moment,
                ncon,
            ],
            device=device,
            dim=(m.nacttrnbody, d.naconmax, m.nv),
        )

        # scale moments
        ek.launch(
            _transmission_body_moment_scale,
            args=[
                m.actuator_trntype_body_adr,
                d.moment_rowadr,
                ncon,
                d.actuator_moment,
            ],
            device=device,
            dim=(d.nworld, m.nacttrnbody, m.nv),
        )

def com_vel(m: Model, d: Data) -> None:
    """Compute body spatial velocities and cdof_dot."""
    device = _runtime_device(d)
    nworld = int(d.nworld)
    ek.launch(_comvel_root, args=[d.cvel], device=device, dim=(nworld, 6))
    ek.launch(
        _comvel_branch,
        args=[
            m.body_parentid,
            m.body_jntnum,
            m.body_jntadr,
            m.body_dofadr,
            m.jnt_type,
            m.body_branches,
            m.body_branch_start,
            d.qvel,
            d.cdof,
            d.cvel,
            d.cdof_dot,
        ],
        device=device,
        dim=(nworld, int(m.nbranch)),
    )


def _subtree_vel_core(m: Model, d: Data, subtree_bodyvel) -> None:
    device = _runtime_device(d)
    nworld = int(d.nworld)
    ek.memset_zero(subtree_bodyvel)
    ek.launch(
        _subtree_vel_forward,
        args=[
            m.body_rootid,
            m.body_mass,
            m.body_inertia,
            d.xipos,
            d.ximat,
            d.subtree_com,
            d.cvel,
            d.subtree_linvel,
            d.subtree_angmom,
            subtree_bodyvel,
        ],
        device=device,
        dim=(nworld, int(m.nbody)),
    )
    for body_tree in reversed(m.body_tree):
        ek.launch(
            _linear_momentum,
            args=[m.body_parentid, m.body_subtreemass, d.subtree_linvel, body_tree, d.subtree_linvel],
            device=device,
            dim=(nworld, int(getattr(body_tree, "size", 0))),
        )
    for body_tree in reversed(m.body_tree):
        ek.launch(
            _angular_momentum,
            args=[
                m.body_parentid,
                m.body_mass,
                m.body_subtreemass,
                d.xipos,
                d.subtree_com,
                d.subtree_linvel,
                subtree_bodyvel,
                body_tree,
                d.subtree_angmom,
            ],
            device=device,
            dim=(nworld, int(getattr(body_tree, "size", 0))),
        )


def subtree_vel(m: Model, d: Data) -> None:
    """Compute subtree linear velocity and angular momentum for velocity sensors."""

    scratch = ek.zeros(
        (int(d.nworld), int(m.nbody)),
        dtype=ek.spatial_vector,
        device=_runtime_device(d),
    )
    _subtree_vel_core(m, d, scratch)


def _rne_cacc_world(m: Model, d: Data) -> None:
    """Initialize recursive accelerations with gravity."""
    device = _runtime_device(d)
    if int(m.opt.disableflags) & int(DisableBit.GRAVITY):
        ek.memset_zero(d.cacc)
    else:
        ek.launch(_cacc_world, args=[m.opt.gravity, d.cacc], device=device, dim=int(d.nworld))


def _rne_cacc_forward(m: Model, d: Data, flg_acc: bool = False) -> None:
    """Propagate recursive accelerations through the body branches."""
    ek.launch(
        _cacc_branch,
        args=[
            m.body_parentid,
            m.body_dofnum,
            m.body_dofadr,
            m.body_branches,
            m.body_branch_start,
            d.qvel,
            d.qacc,
            d.cdof,
            d.cdof_dot,
            flg_acc,
            d.cacc,
        ],
        device=_runtime_device(d),
        dim=(int(d.nworld), int(m.nbranch)),
    )


def _rne_cfrc(m: Model, d: Data, flg_cfrc_ext: bool = False) -> None:
    """Compute internal body forces from recursive accelerations."""
    ek.launch(
        _cfrc,
        args=[d.cinert, d.cvel, d.cacc, d.cfrc_ext, flg_cfrc_ext, d.cfrc_int],
        device=_runtime_device(d),
        dim=(int(d.nworld), int(m.nbody)),
    )


def _rne_cfrc_backward(m: Model, d: Data) -> None:
    """Accumulate internal body forces from children toward the root."""
    for body_tree in reversed(m.body_tree):
        ek.launch(
            _cfrc_backward,
            args=[m.body_parentid, d.cfrc_int, body_tree, d.cfrc_int],
            device=_runtime_device(d),
            dim=(int(d.nworld), int(body_tree.shape[0])),
        )




def rne(m: Model, d: Data, flg_acc: bool = False) -> None:
    """Compute bias forces and internal body forces with recursive Newton-Euler."""

    nworld = int(d.nworld)
    _rne_cacc_world(m, d)
    _rne_cacc_forward(m, d, flg_acc)
    _rne_cfrc(m, d)
    _rne_cfrc_backward(m, d)
    device = _runtime_device(d)
    ek.launch(
        _qfrc_bias,
        args=[m.dof_bodyid, d.cdof, d.cfrc_int, d.qfrc_bias],
        device=device,
        dim=(nworld, int(m.nv)),
    )


def _rne_postconstraint_core(m: Model, d: Data, ne_connect, ne_weld) -> None:
    device = _runtime_device(d)
    nworld = int(d.nworld)
    ek.launch(
        _cfrc_ext,
        args=[m.body_rootid, d.xfrc_applied, d.xipos, d.subtree_com, d.cfrc_ext],
        device=device,
        dim=(nworld, int(m.nbody)),
    )

    if int(m.neq) > 0:
        if ne_connect is None or ne_weld is None:
            raise ValueError("smooth equality count workspace is required")
        ek.memset_zero(ne_connect)
        ek.memset_zero(ne_weld)
        ek.launch(
            _count_equality_constraints,
            args=[m.eq_type, d.ne, d.efc.type, d.efc.id, ne_connect, ne_weld],
            device=device,
            dim=(nworld, int(d.njmax)),
        )
        ek.launch(
            _cfrc_ext_equality,
            args=[
                m.body_rootid,
                m.site_bodyid,
                m.site_pos,
                m.eq_obj1id,
                m.eq_obj2id,
                m.eq_objtype,
                m.eq_data,
                d.xpos,
                d.xmat,
                d.subtree_com,
                d.efc.id,
                d.efc.force,
                ne_connect,
                ne_weld,
                d.cfrc_ext,
            ],
            device=device,
            dim=(nworld, int(m.neq)),
        )

    ek.launch(
        _cfrc_ext_contact,
        args=[
            int(m.opt.cone),
            m.body_rootid,
            m.geom_bodyid,
            d.subtree_com,
            d.contact.pos,
            d.contact.frame,
            d.contact.friction,
            d.contact.dim,
            d.contact.geom,
            d.contact.efc_address,
            d.contact.worldid,
            d.efc.force,
            int(d.njmax),
            d.nacon,
            d.cfrc_ext,
        ],
        device=device,
        dim=int(d.naconmax),
    )

    if int(m.opt.disableflags) & int(DisableBit.GRAVITY):
        ek.memset_zero(d.cacc)
    else:
        ek.launch(_cacc_world, args=[m.opt.gravity, d.cacc], device=device, dim=nworld)
    ek.launch(
        _cacc_branch,
        args=[
            m.body_parentid,
            m.body_dofnum,
            m.body_dofadr,
            m.body_branches,
            m.body_branch_start,
            d.qvel,
            d.qacc,
            d.cdof,
            d.cdof_dot,
            True,
            d.cacc,
        ],
        device=device,
        dim=(nworld, int(m.nbranch)),
    )
    ek.launch(
        _cfrc,
        args=[d.cinert, d.cvel, d.cacc, d.cfrc_ext, True, d.cfrc_int],
        device=device,
        dim=(nworld, int(m.nbody)),
    )
    for body_tree in reversed(m.body_tree):
        ek.launch(
            _cfrc_backward,
            args=[m.body_parentid, d.cfrc_int, body_tree, d.cfrc_int],
            device=device,
            dim=(nworld, int(body_tree.shape[0])),
        )


def rne_postconstraint(m: Model, d: Data) -> None:
    """Compute postconstraint recursive Newton-Euler fields for acceleration sensors."""

    ne_connect = None
    ne_weld = None
    if int(m.neq) > 0:
        device = _runtime_device(d)
        shape = (int(d.nworld),)
        ne_connect = ek.zeros(shape, dtype=ek.int32, device=device)
        ne_weld = ek.zeros(shape, dtype=ek.int32, device=device)
    _rne_postconstraint_core(m, d, ne_connect, ne_weld)




def _tendon_bias_core(m: Model, d: Data, qfrc: ek.array2d[ek.float32], ten_Jdot, ten_bias_coef) -> None:
    tendon_dim = int(m.ntendon)
    if tendon_dim == 0:
        return

    device = _runtime_device(d)
    nworld = int(d.nworld)
    sparse_dim = int(m.max_ten_J_rownnz)
    ek.memset_zero(ten_Jdot)
    ek.launch(
        _tendon_dot,
        args=[
            m.body_parentid,
            m.body_rootid,
            m.body_dofnum,
            m.body_dofadr,
            m.jnt_type,
            m.jnt_dofadr,
            m.dof_jntid,
            m.site_bodyid,
            m.tendon_adr,
            m.tendon_num,
            m.ten_J_rownnz,
            m.ten_J_rowadr,
            m.ten_J_colind,
            m.tendon_armature,
            m.wrap_type,
            m.wrap_objid,
            m.wrap_prm,
            d.site_xpos,
            d.subtree_com,
            d.cdof,
            d.cvel,
            d.cdof_dot,
            ten_Jdot,
        ],
        device=device,
        dim=(nworld, tendon_dim),
    )

    ek.memset_zero(ten_bias_coef)
    sparse_dim_total = nworld * tendon_dim * sparse_dim
    ek.launch(
        _tendon_bias_coef,
        args=[
            m.ten_J_rownnz,
            m.ten_J_rowadr,
            m.ten_J_colind,
            m.tendon_armature,
            d.qvel,
            ten_Jdot,
            ten_bias_coef,
        ],
        device=device,
        dim=(nworld, tendon_dim, sparse_dim),
    )
    ek.launch(
        _tendon_bias_qfrc,
        args=[
            m.ten_J_rownnz,
            m.ten_J_rowadr,
            m.ten_J_colind,
            m.tendon_armature,
            d.ten_J,
            ten_bias_coef,
            qfrc,
        ],
        device=device,
        dim=(nworld, tendon_dim, sparse_dim),
    )


def tendon_bias(m: Model, d: Data, qfrc: ek.array2d[ek.float32]) -> None:
    """Add tendon armature bias into qfrc for supported models."""

    if int(m.ntendon) == 0:
        return
    device = _runtime_device(d)
    ten_Jdot = ek.zeros((int(d.nworld), int(m.nJten)), dtype=ek.float32, device=device)
    ten_bias_coef = ek.zeros((int(d.nworld), int(m.ntendon)), dtype=ek.float32, device=device)
    _tendon_bias_core(m, d, qfrc, ten_Jdot, ten_bias_coef)
