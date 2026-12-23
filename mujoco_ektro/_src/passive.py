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

import ektro as ek
from mujoco_ektro._src import support
from mujoco_ektro._src.types import Data
from mujoco_ektro._src.types import DisableBit
from mujoco_ektro._src.types import GeomType
from mujoco_ektro._src.types import JointType
from mujoco_ektro._src.types import MJ_MINVAL
from mujoco_ektro._src.types import Model
from mujoco_ektro._src.math import PI
from mujoco_ektro._src.util_misc import _poly_force

def _runtime_device(d: Data) -> str:
    return str(getattr(d.qpos, "device", "cpu"))


@ek.func
def _pow2(val: ek.float32) -> ek.float32:
    return val * val


@ek.func
def _pow4(val: ek.float32) -> ek.float32:
    sq = val * val
    return sq * sq


@ek.func
def _norm3_passive(value: ek.vec3) -> ek.float32:
    return ek.math.sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2])


@ek.func
def _geom_semiaxes(size: ek.vec3, geom_type: int) -> ek.vec3:
    if geom_type == GeomType.SPHERE:
        radius = size[0]
        return ek.vec3(radius, radius, radius)
    if geom_type == GeomType.CAPSULE:
        radius = size[0]
        half_length = size[1]
        return ek.vec3(radius, radius, half_length + radius)
    if geom_type == GeomType.CYLINDER:
        radius = size[0]
        half_length = size[1]
        return ek.vec3(radius, radius, half_length)
    return size


@ek.func
def _ellipsoid_max_moment(size: ek.vec3, dir: int) -> ek.float32:
    d0 = size[dir]
    d1 = size[(dir + 1) % 3]
    d2 = size[(dir + 2) % 3]
    return (8.0 / 15.0 * PI) * d0 * _pow4(ek.math.max(d1, d2))


@ek.func
def _has_wind(wind: ek.vec3) -> bool:
    return wind[0] != 0.0 or wind[1] != 0.0 or wind[2] != 0.0


@ek.func
def _normalize4_passive(value: ek.vec4) -> ek.vec4:
    norm = ek.math.sqrt(
        value[0] * value[0]
        + value[1] * value[1]
        + value[2] * value[2]
        + value[3] * value[3]
    )
    if norm == 0.0:
        return ek.vec4(value[0], value[1], value[2], value[3])
    return value / norm


@ek.func
def _mul_quat_wxyz_passive(left: ek.vec4, right: ek.vec4) -> ek.vec4:
    return ek.vec4(
        left[0] * right[0] - left[1] * right[1] - left[2] * right[2] - left[3] * right[3],
        left[0] * right[1] + left[1] * right[0] + left[2] * right[3] - left[3] * right[2],
        left[0] * right[2] - left[1] * right[3] + left[2] * right[0] + left[3] * right[1],
        left[0] * right[3] + left[1] * right[2] - left[2] * right[1] + left[3] * right[0],
    )


@ek.func
def _quat_to_vel_wxyz_passive(quat: ek.vec4) -> ek.vec3:
    axis = ek.vec3(quat[1], quat[2], quat[3])
    sin_a_2 = _norm3_passive(axis)
    if sin_a_2 == 0.0:
        return ek.vec3(0.0, 0.0, 0.0)

    speed = 2.0 * ek.math.atan2(sin_a_2, quat[0])
    if speed > PI:
        speed = speed - 2.0 * PI
    return axis * (speed / sin_a_2)


@ek.func
def _quat_sub_wxyz_passive(left: ek.vec4, right: ek.vec4) -> ek.vec3:
    neg_right = ek.vec4(right[0], -right[1], -right[2], -right[3])
    return _quat_to_vel_wxyz_passive(_mul_quat_wxyz_passive(neg_right, left))


@ek.func
def _zero_joint_range(out: ek.array2d[ek.float32], wid: int, dofid: int, jnttype: int):
    if jnttype == JointType.FREE:
        for offset in range(6):
            out[wid, dofid + offset] = 0.0
    elif jnttype == JointType.BALL:
        for offset in range(3):
            out[wid, dofid + offset] = 0.0
    else:
        out[wid, dofid] = 0.0


@ek.func
def _flex_edge_vertex(dim: int, edge_index: int, side: int) -> int:
    if dim == 1:
        if edge_index == 0:
            return side
        return 0

    if dim == 3:
        if edge_index == 0:
            if side == 0:
                return 0
            return 1
        if edge_index == 1:
            if side == 0:
                return 1
            return 2
        if edge_index == 2:
            if side == 0:
                return 2
            return 0
        if edge_index == 3:
            if side == 0:
                return 2
            return 3
        if edge_index == 4:
            if side == 0:
                return 0
            return 3
        if edge_index == 5:
            if side == 0:
                return 1
            return 3
        return 0

    if edge_index == 0:
        if side == 0:
            return 1
        return 2
    if edge_index == 1:
        if side == 0:
            return 2
        return 0
    if edge_index == 2:
        if side == 0:
            return 0
        return 1
    return 0


@ek.kernel
def _gravity_force(
    opt_gravity: ek.array[ek.vec3],
    body_parentid: ek.array[ek.int32],
    body_rootid: ek.array[ek.int32],
    body_mass: ek.array2d[ek.float32],
    body_gravcomp: ek.array2d[ek.float32],
    dof_bodyid: ek.array[ek.int32],
    body_isdofancestor: ek.array2d[ek.int32],
    xipos_in: ek.array2d[ek.vec3],
    subtree_com_in: ek.array2d[ek.vec3],
    cdof_in: ek.array2d[ek.spatial_vector],
    qfrc_gravcomp_out: ek.array2d[ek.float32],
):
    wid, body_lane, dofid = ek.tid()
    bodyid = body_lane + 1

    gravcomp = body_gravcomp[wid % body_gravcomp.shape[0], bodyid]
    if gravcomp == 0.0:
        return
    gravity = opt_gravity[wid % opt_gravity.shape[0]]
    mass = body_mass[wid % body_mass.shape[0], bodyid]
    force = gravity * (-mass * gravcomp)
    pos = xipos_in[wid, bodyid]
    jac, _ = jac_dof(
        body_parentid,
        body_rootid,
        dof_bodyid,
        body_isdofancestor,
        subtree_com_in,
        cdof_in,
        pos,
        bodyid,
        dofid,
        wid,
    )
    ek.intrinsic.atomic_add(qfrc_gravcomp_out[wid], dofid, ek.math.dot(jac, force))


@ek.kernel
def _fluid_force(
    opt_wind: ek.array[ek.vec3],
    opt_density: ek.array[ek.float32],
    opt_viscosity: ek.array[ek.float32],
    body_rootid: ek.array[ek.int32],
    body_geomnum: ek.array[ek.int32],
    body_geomadr: ek.array[ek.int32],
    body_mass: ek.array2d[ek.float32],
    body_inertia: ek.array2d[ek.vec3],
    geom_type: ek.array[ek.int32],
    geom_size: ek.array2d[ek.vec3],
    geom_fluid: ek.array2d[ek.float32],
    body_fluid_ellipsoid: ek.array[bool],
    xipos_in: ek.array2d[ek.vec3],
    ximat_in: ek.array2d[ek.mat33],
    geom_xpos_in: ek.array2d[ek.vec3],
    geom_xmat_in: ek.array2d[ek.mat33],
    subtree_com_in: ek.array2d[ek.vec3],
    cvel_in: ek.array2d[ek.spatial_vector],
    fluid_applied_out: ek.array2d[ek.spatial_vector],
):
    wid, bodyid = ek.tid()
    zero_force = ek.spatial_vector(ek.vec3(0.0, 0.0, 0.0), ek.vec3(0.0, 0.0, 0.0))

    if bodyid == 0:
        fluid_applied_out[wid, bodyid] = zero_force
        return

    mass = body_mass[wid % body_mass.shape[0], bodyid]
    if mass < MJ_MINVAL:
        fluid_applied_out[wid, bodyid] = zero_force
        return

    wind = opt_wind[wid % opt_wind.shape[0]]
    density = opt_density[wid % opt_density.shape[0]]
    viscosity = opt_viscosity[wid % opt_viscosity.shape[0]]

    xipos = xipos_in[wid, bodyid]
    rot = ximat_in[wid, bodyid]
    rot_t = ek.math.transpose(rot)
    cvel = cvel_in[wid, bodyid]
    ang_global = ek.math.spatial_top(cvel)
    lin_global = ek.math.spatial_bottom(cvel)
    subtree_root = subtree_com_in[wid, body_rootid[bodyid]]
    lin_com = lin_global - ek.math.cross(xipos - subtree_root, ang_global)

    if body_fluid_ellipsoid[bodyid]:
        force_global = ek.vec3(0.0, 0.0, 0.0)
        torque_global = ek.vec3(0.0, 0.0, 0.0)
        start = body_geomadr[bodyid]
        count = body_geomnum[bodyid]

        for i in range(count):
            geomid = start + i
            coef = geom_fluid[geomid, 0]
            if coef > 0.0:
                size = geom_size[wid % geom_size.shape[0], geomid]
                semiaxes = _geom_semiaxes(size, geom_type[geomid])
                geom_rot = geom_xmat_in[wid, geomid]
                geom_rot_t = ek.math.transpose(geom_rot)
                geom_pos = geom_xpos_in[wid, geomid]

                lin_point = lin_com + ek.math.cross(ang_global, geom_pos - xipos)
                l_ang = geom_rot_t @ ang_global
                l_lin = geom_rot_t @ lin_point
                if _has_wind(wind):
                    l_lin = l_lin - (geom_rot_t @ wind)

                lfrc_torque = ek.vec3(0.0, 0.0, 0.0)
                lfrc_force = ek.vec3(0.0, 0.0, 0.0)
                if density > 0.0:
                    virtual_mass = ek.vec3(geom_fluid[geomid, 6], geom_fluid[geomid, 7], geom_fluid[geomid, 8])
                    virtual_inertia = ek.vec3(geom_fluid[geomid, 9], geom_fluid[geomid, 10], geom_fluid[geomid, 11])
                    virtual_lin_mom = ek.vec3(
                        density * virtual_mass[0] * l_lin[0],
                        density * virtual_mass[1] * l_lin[1],
                        density * virtual_mass[2] * l_lin[2],
                    )
                    virtual_ang_mom = ek.vec3(
                        density * virtual_inertia[0] * l_ang[0],
                        density * virtual_inertia[1] * l_ang[1],
                        density * virtual_inertia[2] * l_ang[2],
                    )
                    lfrc_force = lfrc_force + ek.math.cross(virtual_lin_mom, l_ang)
                    lfrc_torque = lfrc_torque + ek.math.cross(virtual_lin_mom, l_lin)
                    lfrc_torque = lfrc_torque + ek.math.cross(virtual_ang_mom, l_ang)

                magnus_coef = geom_fluid[geomid, 5]
                kutta_coef = geom_fluid[geomid, 4]
                blunt_drag_coef = geom_fluid[geomid, 1]
                slender_drag_coef = geom_fluid[geomid, 2]
                ang_drag_coef = geom_fluid[geomid, 3]
                volume = (4.0 / 3.0 * PI) * semiaxes[0] * semiaxes[1] * semiaxes[2]
                d_max = ek.math.max(ek.math.max(semiaxes[0], semiaxes[1]), semiaxes[2])
                d_min = ek.math.min(ek.math.min(semiaxes[0], semiaxes[1]), semiaxes[2])
                d_mid = semiaxes[0] + semiaxes[1] + semiaxes[2] - d_max - d_min
                a_max = PI * d_max * d_mid
                lin_speed = ek.math.length(l_lin)
                magnus_force = ek.math.cross(l_ang, l_lin) * (magnus_coef * density * volume)

                s12 = semiaxes[1] * semiaxes[2]
                s20 = semiaxes[2] * semiaxes[0]
                s01 = semiaxes[0] * semiaxes[1]
                proj_denom = _pow4(s12) * _pow2(l_lin[0])
                proj_denom = proj_denom + _pow4(s20) * _pow2(l_lin[1])
                proj_denom = proj_denom + _pow4(s01) * _pow2(l_lin[2])
                proj_num = _pow2(s12 * l_lin[0])
                proj_num = proj_num + _pow2(s20 * l_lin[1])
                proj_num = proj_num + _pow2(s01 * l_lin[2])

                a_proj = PI * ek.math.sqrt(proj_denom / ek.math.max(MJ_MINVAL, proj_num))
                cos_alpha = proj_num / ek.math.max(MJ_MINVAL, lin_speed * proj_denom)

                norm = ek.vec3(
                    _pow2(s12) * l_lin[0],
                    _pow2(s20) * l_lin[1],
                    _pow2(s01) * l_lin[2],
                )
                kutta_force = ek.vec3(0.0, 0.0, 0.0)
                if density > 0.0 and kutta_coef != 0.0 and lin_speed > MJ_MINVAL:
                    kutta_circ = ek.math.cross(norm, l_lin) * (kutta_coef * density * cos_alpha * a_proj)
                    kutta_force = ek.math.cross(kutta_circ, l_lin)

                eq_sphere_d = (2.0 / 3.0) * (semiaxes[0] + semiaxes[1] + semiaxes[2])
                lin_visc_force_coef = (3.0 * PI) * eq_sphere_d
                lin_visc_torq_coef = PI * eq_sphere_d * eq_sphere_d * eq_sphere_d
                i_max = (8.0 / 15.0 * PI) * d_mid * _pow4(d_max)
                ii0 = _ellipsoid_max_moment(semiaxes, 0)
                ii1 = _ellipsoid_max_moment(semiaxes, 1)
                ii2 = _ellipsoid_max_moment(semiaxes, 2)
                mom_visc = ek.vec3(
                    l_ang[0] * (ang_drag_coef * ii0 + slender_drag_coef * (i_max - ii0)),
                    l_ang[1] * (ang_drag_coef * ii1 + slender_drag_coef * (i_max - ii1)),
                    l_ang[2] * (ang_drag_coef * ii2 + slender_drag_coef * (i_max - ii2)),
                )
                drag_lin_coef = viscosity * lin_visc_force_coef
                drag_lin_coef = drag_lin_coef + density * lin_speed * (
                    a_proj * blunt_drag_coef + slender_drag_coef * (a_max - a_proj)
                )
                drag_ang_coef = viscosity * lin_visc_torq_coef + density * ek.math.length(mom_visc)
                lfrc_torque = lfrc_torque - drag_ang_coef * l_ang
                lfrc_force = lfrc_force + magnus_force + kutta_force - drag_lin_coef * l_lin
                lfrc_torque = lfrc_torque * coef
                lfrc_force = lfrc_force * coef

                torque_global = torque_global + (geom_rot @ lfrc_torque)
                force_global = force_global + (geom_rot @ lfrc_force)

        fluid_applied_out[wid, bodyid] = ek.spatial_vector(force_global, torque_global)
        return

    l_ang = rot_t @ ang_global
    l_lin = rot_t @ lin_com
    if _has_wind(wind):
        l_lin = l_lin - (rot_t @ wind)

    lfrc_torque = ek.vec3(0.0, 0.0, 0.0)
    lfrc_force = ek.vec3(0.0, 0.0, 0.0)
    has_viscosity = viscosity > 0.0
    has_density = density > 0.0
    box0 = 0.0
    box1 = 0.0
    box2 = 0.0

    if has_viscosity or has_density:
        inertia = body_inertia[wid % body_inertia.shape[0], bodyid]
        scale = 6.0 / mass
        box0 = ek.math.sqrt(ek.math.max(MJ_MINVAL, inertia[1] + inertia[2] - inertia[0]) * scale)
        box1 = ek.math.sqrt(ek.math.max(MJ_MINVAL, inertia[0] + inertia[2] - inertia[1]) * scale)
        box2 = ek.math.sqrt(ek.math.max(MJ_MINVAL, inertia[0] + inertia[1] - inertia[2]) * scale)

    if has_viscosity:
        diam = (box0 + box1 + box2) / 3.0
        lfrc_torque = -l_ang * (diam * diam * diam) * PI * viscosity
        lfrc_force = -3.0 * l_lin * diam * PI * viscosity

    if has_density:
        lfrc_force = lfrc_force - ek.vec3(
            0.5 * density * box1 * box2 * ek.math.abs(l_lin[0]) * l_lin[0],
            0.5 * density * box0 * box2 * ek.math.abs(l_lin[1]) * l_lin[1],
            0.5 * density * box0 * box1 * ek.math.abs(l_lin[2]) * l_lin[2],
        )

        scale = density / 64.0
        box0_pow4 = _pow4(box0)
        box1_pow4 = _pow4(box1)
        box2_pow4 = _pow4(box2)
        lfrc_torque = lfrc_torque - ek.vec3(
            box0 * (box1_pow4 + box2_pow4) * ek.math.abs(l_ang[0]) * l_ang[0] * scale,
            box1 * (box0_pow4 + box2_pow4) * ek.math.abs(l_ang[1]) * l_ang[1] * scale,
            box2 * (box0_pow4 + box1_pow4) * ek.math.abs(l_ang[2]) * l_ang[2] * scale,
        )

    torque_global = rot @ lfrc_torque
    force_global = rot @ lfrc_force
    fluid_applied_out[wid, bodyid] = ek.spatial_vector(force_global, torque_global)


def _fluid_core(m: Model, d: Data, fluid_applied) -> None:
    device = _runtime_device(d)
    nworld = int(d.nworld)
    nbody = int(m.nbody)
    nv = int(m.nv)
    if nworld <= 0 or nbody <= 0 or nv <= 0:
        return

    ek.launch(
        _fluid_force,
        args=[
            m.opt.wind,
            m.opt.density,
            m.opt.viscosity,
            m.body_rootid,
            m.body_geomnum,
            m.body_geomadr,
            m.body_mass,
            m.body_inertia,
            m.geom_type,
            m.geom_size,
            m.geom_fluid,
            m.body_fluid_ellipsoid,
            d.xipos,
            d.ximat,
            d.geom_xpos,
            d.geom_xmat,
            d.subtree_com,
            d.cvel,
            fluid_applied,
        ],
        device=device,
        dim=(nworld, nbody),
    )
    support.apply_ft(m, d, fluid_applied, d.qfrc_fluid, False)


def _fluid_workspace_reachable(m: Model, d: Data) -> bool:
    return bool(m.has_fluid) and int(d.nworld) > 0 and int(m.nbody) > 0 and int(m.nv) > 0


def _fluid(m: Model, d: Data) -> None:
    if not _fluid_workspace_reachable(m, d):
        return
    fluid_applied = ek.array.empty(
        (int(d.nworld), int(m.nbody)),
        dtype=ek.spatial_vector,
        device=_runtime_device(d),
    )
    _fluid_core(m, d, fluid_applied)


@ek.kernel
def _qfrc_passive(
    jnt_actgravcomp: ek.array[ek.int32],
    dof_jntid: ek.array[ek.int32],
    has_fluid: bool,
    qfrc_spring_in: ek.array2d[ek.float32],
    qfrc_damper_in: ek.array2d[ek.float32],
    qfrc_gravcomp_in: ek.array2d[ek.float32],
    qfrc_fluid_in: ek.array2d[ek.float32],
    gravcomp: bool,
    qfrc_passive_out: ek.array2d[ek.float32],
):
    wid, dofid = ek.tid()

    qfrc_passive = qfrc_spring_in[wid, dofid]
    qfrc_passive = qfrc_passive + qfrc_damper_in[wid, dofid]
    if gravcomp and jnt_actgravcomp[dof_jntid[dofid]] == 0:
        qfrc_passive = qfrc_passive + qfrc_gravcomp_in[wid, dofid]
    if has_fluid:
        qfrc_passive = qfrc_passive + qfrc_fluid_in[wid, dofid]

    qfrc_passive_out[wid, dofid] = qfrc_passive


@ek.kernel
def _spring_damper_dof_passive(
    opt_disableflags: int,
    qpos_spring: ek.array2d[ek.float32],
    jnt_type: ek.array[ek.int32],
    jnt_qposadr: ek.array[ek.int32],
    jnt_dofadr: ek.array[ek.int32],
    jnt_stiffness: ek.array2d[ek.float32],
    jnt_stiffnesspoly: ek.array2d[ek.vec2],
    dof_damping: ek.array2d[ek.float32],
    dof_dampingpoly: ek.array2d[ek.vec2],
    qpos_in: ek.array2d[ek.float32],
    qvel_in: ek.array2d[ek.float32],
    qfrc_spring_out: ek.array2d[ek.float32],
    qfrc_damper_out: ek.array2d[ek.float32],
):
    wid, jntid = ek.tid()
    dofid = jnt_dofadr[jntid]
    jnttype = jnt_type[jntid]
    stiffness = jnt_stiffness[wid % jnt_stiffness.shape[0], jntid]
    spoly = jnt_stiffnesspoly[wid % jnt_stiffnesspoly.shape[0], jntid]
    damping = dof_damping[wid % dof_damping.shape[0], dofid]
    dpoly = dof_dampingpoly[wid % dof_dampingpoly.shape[0], dofid]

    has_stiffness = (
        stiffness != 0.0 or spoly[0] != 0.0 or spoly[1] != 0.0
    ) and (opt_disableflags & DisableBit.SPRING) == 0
    has_damping = (
        damping != 0.0 or dpoly[0] != 0.0 or dpoly[1] != 0.0
    ) and (opt_disableflags & DisableBit.DAMPER) == 0

    if not has_stiffness:
        _zero_joint_range(qfrc_spring_out, wid, dofid, jnttype)
    if not has_damping:
        _zero_joint_range(qfrc_damper_out, wid, dofid, jnttype)
    if not has_stiffness and not has_damping:
        return

    qposid = jnt_qposadr[jntid]
    qpos_spring_id = wid % qpos_spring.shape[0]
    if jnttype == JointType.FREE:
        if has_stiffness:
            diff = ek.vec3(
                qpos_in[wid, qposid] - qpos_spring[qpos_spring_id, qposid],
                qpos_in[wid, qposid + 1] - qpos_spring[qpos_spring_id, qposid + 1],
                qpos_in[wid, qposid + 2] - qpos_spring[qpos_spring_id, qposid + 2],
            )
            k = _poly_force(stiffness, spoly, _norm3_passive(diff), 0)
            qfrc_spring_out[wid, dofid] = -k * diff[0]
            qfrc_spring_out[wid, dofid + 1] = -k * diff[1]
            qfrc_spring_out[wid, dofid + 2] = -k * diff[2]

            rot = _normalize4_passive(
                ek.vec4(
                    qpos_in[wid, qposid + 3],
                    qpos_in[wid, qposid + 4],
                    qpos_in[wid, qposid + 5],
                    qpos_in[wid, qposid + 6],
                )
            )
            ref = ek.vec4(
                qpos_spring[qpos_spring_id, qposid + 3],
                qpos_spring[qpos_spring_id, qposid + 4],
                qpos_spring[qpos_spring_id, qposid + 5],
                qpos_spring[qpos_spring_id, qposid + 6],
            )
            rot_diff = _quat_sub_wxyz_passive(rot, ref)
            k_rot = _poly_force(stiffness, spoly, _norm3_passive(rot_diff), 0)
            qfrc_spring_out[wid, dofid + 3] = -k_rot * rot_diff[0]
            qfrc_spring_out[wid, dofid + 4] = -k_rot * rot_diff[1]
            qfrc_spring_out[wid, dofid + 5] = -k_rot * rot_diff[2]

        if has_damping:
            for offset in range(6):
                velocity = qvel_in[wid, dofid + offset]
                qfrc_damper_out[wid, dofid + offset] = -velocity * _poly_force(damping, dpoly, velocity, 1)
    elif jnttype == JointType.BALL:
        if has_stiffness:
            rot = _normalize4_passive(
                ek.vec4(
                    qpos_in[wid, qposid],
                    qpos_in[wid, qposid + 1],
                    qpos_in[wid, qposid + 2],
                    qpos_in[wid, qposid + 3],
                )
            )
            ref = ek.vec4(
                qpos_spring[qpos_spring_id, qposid],
                qpos_spring[qpos_spring_id, qposid + 1],
                qpos_spring[qpos_spring_id, qposid + 2],
                qpos_spring[qpos_spring_id, qposid + 3],
            )
            diff = _quat_sub_wxyz_passive(rot, ref)
            k = _poly_force(stiffness, spoly, _norm3_passive(diff), 0)
            qfrc_spring_out[wid, dofid] = -k * diff[0]
            qfrc_spring_out[wid, dofid + 1] = -k * diff[1]
            qfrc_spring_out[wid, dofid + 2] = -k * diff[2]

        if has_damping:
            for offset in range(3):
                velocity = qvel_in[wid, dofid + offset]
                qfrc_damper_out[wid, dofid + offset] = -velocity * _poly_force(damping, dpoly, velocity, 1)
    else:
        if has_stiffness:
            diff = qpos_in[wid, qposid] - qpos_spring[qpos_spring_id, qposid]
            qfrc_spring_out[wid, dofid] = -diff * _poly_force(stiffness, spoly, diff, 0)
        if has_damping:
            velocity = qvel_in[wid, dofid]
            qfrc_damper_out[wid, dofid] = -velocity * _poly_force(damping, dpoly, velocity, 1)


@ek.kernel
def _spring_damper_tendon_passive(
    ten_J_rownnz: ek.array[ek.int32],
    ten_J_rowadr: ek.array[ek.int32],
    ten_J_colind: ek.array[ek.int32],
    tendon_stiffness: ek.array2d[ek.float32],
    tendon_stiffnesspoly: ek.array2d[ek.vec2],
    tendon_damping: ek.array2d[ek.float32],
    tendon_dampingpoly: ek.array2d[ek.vec2],
    tendon_lengthspring: ek.array2d[ek.vec2],
    ten_J_in: ek.array2d[ek.float32],
    ten_length_in: ek.array2d[ek.float32],
    ten_velocity_in: ek.array2d[ek.float32],
    dsbl_spring: bool,
    dsbl_damper: bool,
    qfrc_spring_out: ek.array2d[ek.float32],
    qfrc_damper_out: ek.array2d[ek.float32],
):
    wid, tenid, dofid_sparse = ek.tid()

    stiffness = tendon_stiffness[wid % tendon_stiffness.shape[0], tenid]
    spoly = tendon_stiffnesspoly[wid % tendon_stiffnesspoly.shape[0], tenid]
    damping = tendon_damping[wid % tendon_damping.shape[0], tenid]
    dpoly = tendon_dampingpoly[wid % tendon_dampingpoly.shape[0], tenid]

    has_stiffness = (stiffness != 0.0 or spoly[0] != 0.0 or spoly[1] != 0.0) and not dsbl_spring
    has_damping = (damping != 0.0 or dpoly[0] != 0.0 or dpoly[1] != 0.0) and not dsbl_damper
    if not has_stiffness and not has_damping:
        return

    rownnz = ten_J_rownnz[tenid]
    if dofid_sparse >= rownnz:
        return

    sparseid = ten_J_rowadr[tenid] + dofid_sparse
    jacobian = ten_J_in[wid, sparseid]
    dofid = ten_J_colind[sparseid]

    if has_stiffness:
        length = ten_length_in[wid, tenid]
        lengthspring = tendon_lengthspring[wid % tendon_lengthspring.shape[0], tenid]
        lower = lengthspring[0]
        upper = lengthspring[1]
        x = ek.float32(0.0)
        if length > upper:
            x = length - upper
        elif length < lower:
            x = length - lower
        frc_spring = -x * _poly_force(stiffness, spoly, x, 0)
        ek.intrinsic.atomic_add(qfrc_spring_out[wid], dofid, jacobian * frc_spring)

    if has_damping:
        velocity = ten_velocity_in[wid, tenid]
        frc_damper = -velocity * _poly_force(damping, dpoly, velocity, 1)
        ek.intrinsic.atomic_add(qfrc_damper_out[wid], dofid, jacobian * frc_damper)


@ek.kernel
def _flex_bending(
    nflex: int,
    body_dofadr: ek.array[ek.int32],
    flex_dim: ek.array[ek.int32],
    flex_vertadr: ek.array[ek.int32],
    flex_edgeadr: ek.array[ek.int32],
    flex_edgenum: ek.array[ek.int32],
    flex_bendingadr: ek.array[ek.int32],
    flex_vertbodyid: ek.array[ek.int32],
    flex_edge: ek.array[ek.vec2i],
    flex_edgeflap: ek.array[ek.vec2i],
    flex_bending: ek.array[ek.float32],
    flexvert_xpos_in: ek.array2d[ek.vec3],
    qfrc_spring_out: ek.array2d[ek.float32],
):
    wid, edgeid = ek.tid()
    flexid = -1
    for i in range(nflex):
        local_id = edgeid - flex_edgeadr[i]
        if local_id >= 0 and local_id < flex_edgenum[i]:
            flexid = i
            break
    if flexid < 0:
        return

    bending_adr = flex_bendingadr[flexid]
    if bending_adr < 0:
        return
    if flex_dim[flexid] != 2:
        return
    edge = flex_edge[edgeid]
    edge_flap = flex_edgeflap[edgeid]
    if edge_flap[1] == -1:
        return

    vertex_base = flex_vertadr[flexid]
    v0 = vertex_base + edge[0]
    v1 = vertex_base + edge[1]
    v2 = vertex_base + edge_flap[0]
    v3 = vertex_base + edge_flap[1]

    vertices = ek.intrinsic.local_array(ek.int32, 4)
    frc = ek.intrinsic.local_array(ek.float32, 12)
    force = ek.intrinsic.local_array(ek.float32, 12)
    vertices[0] = v0
    vertices[1] = v1
    vertices[2] = v2
    vertices[3] = v3
    for index in range(12):
        frc[index] = 0.0
        force[index] = 0.0

    bending_scale = flex_bending[bending_adr + 16]
    if bending_scale != 0.0:
        xpos0 = flexvert_xpos_in[wid, v0]
        xpos1 = flexvert_xpos_in[wid, v1]
        xpos2 = flexvert_xpos_in[wid, v2]
        xpos3 = flexvert_xpos_in[wid, v3]
        frc1 = ek.math.cross(xpos2 - xpos0, xpos3 - xpos0)
        frc2 = ek.math.cross(xpos3 - xpos0, xpos1 - xpos0)
        frc3 = ek.math.cross(xpos1 - xpos0, xpos2 - xpos0)
        frc0 = -(frc1 + frc2 + frc3)
        for axis in range(3):
            frc[axis] = frc0[axis]
            frc[3 + axis] = frc1[axis]
            frc[6 + axis] = frc2[axis]
            frc[9 + axis] = frc3[axis]

    for i in range(4):
        for axis in range(3):
            accum = ek.float32(0.0)
            for j in range(4):
                xpos = flexvert_xpos_in[wid, vertices[j]]
                accum = accum + flex_bending[bending_adr + 4 * i + j] * xpos[axis]
            force[i * 3 + axis] = -(accum + bending_scale * frc[i * 3 + axis])

    for i in range(4):
        bodyid = flex_vertbodyid[vertices[i]]
        dofadr = body_dofadr[bodyid]
        for axis in range(3):
            ek.intrinsic.atomic_add(qfrc_spring_out[wid], dofadr + axis, force[i * 3 + axis])


@ek.kernel
def _flex_elasticity(
    nflex: int,
    opt_timestep: ek.array[ek.float32],
    body_dofadr: ek.array[ek.int32],
    flex_dim: ek.array[ek.int32],
    flex_vertadr: ek.array[ek.int32],
    flex_edgeadr: ek.array[ek.int32],
    flex_elemadr: ek.array[ek.int32],
    flex_elemnum: ek.array[ek.int32],
    flex_elemdataadr: ek.array[ek.int32],
    flex_stiffnessadr: ek.array[ek.int32],
    flex_elemedgeadr: ek.array[ek.int32],
    flex_vertbodyid: ek.array[ek.int32],
    flex_elem: ek.array[ek.int32],
    flex_elemedge: ek.array[ek.int32],
    flexedge_length0: ek.array[ek.float32],
    flex_stiffness: ek.array[ek.float32],
    flex_damping: ek.array[ek.float32],
    flexvert_xpos_in: ek.array2d[ek.vec3],
    flexedge_length_in: ek.array2d[ek.float32],
    flexedge_velocity_in: ek.array2d[ek.float32],
    dsbl_damper: bool,
    qfrc_spring_out: ek.array2d[ek.float32],
):
    wid, elemid = ek.tid()
    timestep = opt_timestep[wid % opt_timestep.shape[0]]

    flexid = -1
    for i in range(nflex):
        locid = elemid - flex_elemadr[i]
        if locid >= 0 and locid < flex_elemnum[i]:
            flexid = i
            break
    if flexid < 0:
        return

    stiffness_adr_base = flex_stiffnessadr[flexid]
    if stiffness_adr_base < 0:
        return
    if flex_stiffness[stiffness_adr_base] == 0.0:
        return

    local_elemid = elemid - flex_elemadr[flexid]
    dim = flex_dim[flexid]
    nvert = dim + 1
    nedge = nvert * (nvert - 1) // 2
    kD = ek.float32(0.0)
    if timestep > 0.0 and not dsbl_damper:
        kD = flex_damping[flexid] / timestep

    elem_data_adr = flex_elemdataadr[flexid] + local_elemid * (dim + 1)
    vertex_base = flex_vertadr[flexid]
    gradient = ek.intrinsic.local_array(ek.float32, 36)
    elongation = ek.intrinsic.local_array(ek.float32, 6)
    metric = ek.intrinsic.local_array(ek.float32, 36)
    force = ek.intrinsic.local_array(ek.float32, 18)

    for index in range(36):
        gradient[index] = 0.0
        metric[index] = 0.0
    for index in range(6):
        elongation[index] = 0.0
    for index in range(18):
        force[index] = 0.0

    for edge_index in range(6):
        if edge_index < nedge:
            vert0 = flex_elem[elem_data_adr + _flex_edge_vertex(dim, edge_index, 0)]
            vert1 = flex_elem[elem_data_adr + _flex_edge_vertex(dim, edge_index, 1)]
            xpos0 = flexvert_xpos_in[wid, vertex_base + vert0]
            xpos1 = flexvert_xpos_in[wid, vertex_base + vert1]
            for axis in range(3):
                gradient[edge_index * 6 + axis] = xpos0[axis] - xpos1[axis]
                gradient[edge_index * 6 + 3 + axis] = xpos1[axis] - xpos0[axis]

    for edge_index in range(6):
        if edge_index < nedge:
            elem_edge_index = flex_elemedge[
                flex_elemedgeadr[flexid] + local_elemid * nedge + edge_index
            ]
            edge_offset = flex_edgeadr[flexid] + elem_edge_index
            velocity = flexedge_velocity_in[wid, edge_offset]
            deformed = flexedge_length_in[wid, edge_offset]
            reference = flexedge_length0[edge_offset]
            previous = deformed - velocity * timestep
            deformed_sq = deformed * deformed
            previous_sq = previous * previous
            reference_sq = reference * reference
            elongation[edge_index] = deformed_sq - reference_sq + (deformed_sq - previous_sq) * kD

    stiffness_size = nedge * (nedge + 1) // 2
    stiffness_adr = stiffness_adr_base + local_elemid * stiffness_size
    metric_index = 0
    for edge1 in range(6):
        if edge1 < nedge:
            for edge2 in range(6):
                if edge2 >= edge1 and edge2 < nedge:
                    value = flex_stiffness[stiffness_adr + metric_index]
                    metric[edge1 * 6 + edge2] = value
                    metric[edge2 * 6 + edge1] = value
                    metric_index = metric_index + 1

    for flat in range(216):
        axis = flat % 3
        tmp = flat // 3
        side = tmp % 2
        tmp = tmp // 2
        edge2 = tmp % 6
        edge1 = tmp // 6
        if edge1 < nedge and edge2 < nedge:
            vertex_index = _flex_edge_vertex(dim, edge2, side)
            delta = elongation[edge1] * gradient[edge2 * 6 + 3 * side + axis] * metric[edge1 * 6 + edge2]
            force[vertex_index * 3 + axis] = force[vertex_index * 3 + axis] - delta

    for vertex_index in range(4):
        if vertex_index < nvert:
            vertex = flex_elem[elem_data_adr + vertex_index]
            bodyid = flex_vertbodyid[vertex_base + vertex]
            dofadr = body_dofadr[bodyid]
            for axis in range(3):
                ek.intrinsic.atomic_add(qfrc_spring_out[wid], dofadr + axis, force[vertex_index * 3 + axis])


def _passive_core(m: Model, d: Data, fluid_applied) -> None:
    """Compute the currently supported passive force subset."""
    device = _runtime_device(d)
    nworld = int(d.nworld)
    ek.memset_zero(d.qfrc_spring)
    ek.memset_zero(d.qfrc_damper)
    ek.memset_zero(d.qfrc_gravcomp)
    ek.memset_zero(d.qfrc_fluid)
    ek.memset_zero(d.qfrc_passive)

    disableflags = int(m.opt.disableflags)
    dsbl_spring = bool(disableflags & DisableBit.SPRING)
    dsbl_damper = bool(disableflags & DisableBit.DAMPER)
    if dsbl_spring and dsbl_damper:
        return

    ek.launch(
        _spring_damper_dof_passive,
        args=[
            disableflags,
            m.qpos_spring,
            m.jnt_type,
            m.jnt_qposadr,
            m.jnt_dofadr,
            m.jnt_stiffness,
            m.jnt_stiffnesspoly,
            m.dof_damping,
            m.dof_dampingpoly,
            d.qpos,
            d.qvel,
            d.qfrc_spring,
            d.qfrc_damper,
        ],
        device=device,
        dim=(nworld, int(m.njnt)),
    )
    if int(m.ntendon) > 0 and int(m.max_ten_J_rownnz) > 0:
        ek.launch(
            _spring_damper_tendon_passive,
            args=[
                m.ten_J_rownnz,
                m.ten_J_rowadr,
                m.ten_J_colind,
                m.tendon_stiffness,
                m.tendon_stiffnesspoly,
                m.tendon_damping,
                m.tendon_dampingpoly,
                m.tendon_lengthspring,
                d.ten_J,
                d.ten_length,
                d.ten_velocity,
                dsbl_spring,
                dsbl_damper,
                d.qfrc_spring,
                d.qfrc_damper,
            ],
            device=device,
            dim=(nworld, int(m.ntendon), int(m.max_ten_J_rownnz)),
        )

    if not dsbl_spring:
        flex_elem_dim = int(m.nflexelem)
        if flex_elem_dim > 0 and int(m.nflex) > 0:
            ek.launch(
                _flex_elasticity,
                args=[
                    int(m.nflex),
                    m.opt.timestep,
                    m.body_dofadr,
                    m.flex_dim,
                    m.flex_vertadr,
                    m.flex_edgeadr,
                    m.flex_elemadr,
                    m.flex_elemnum,
                    m.flex_elemdataadr,
                    m.flex_stiffnessadr,
                    m.flex_elemedgeadr,
                    m.flex_vertbodyid,
                    m.flex_elem,
                    m.flex_elemedge,
                    m.flexedge_length0,
                    m.flex_stiffness,
                    m.flex_damping,
                    d.flexvert_xpos,
                    d.flexedge_length,
                    d.flexedge_velocity,
                    dsbl_damper,
                    d.qfrc_spring,
                ],
                device=device,
                dim=(nworld, flex_elem_dim),
            )

        flex_edge_dim = int(m.nflexedge)
        if flex_edge_dim > 0 and nworld > 0:
            ek.launch(
                _flex_bending,
                args=[
                    int(m.nflex),
                    m.body_dofadr,
                    m.flex_dim,
                    m.flex_vertadr,
                    m.flex_edgeadr,
                    m.flex_edgenum,
                    m.flex_bendingadr,
                    m.flex_vertbodyid,
                    m.flex_edge,
                    m.flex_edgeflap,
                    m.flex_bending,
                    d.flexvert_xpos,
                    d.qfrc_spring,
                ],
                device=device,
                dim=(nworld, flex_edge_dim),
            )

    body_dim = int(m.nbody) - 1
    dof_dim = int(m.nv)
    gravcomp = int(m.ngravcomp) != 0 and (disableflags & DisableBit.GRAVITY) == 0
    if gravcomp:
        ek.launch(
            _gravity_force,
            args=[
                m.opt.gravity,
                m.body_parentid,
                m.body_rootid,
                m.body_mass,
                m.body_gravcomp,
                m.dof_bodyid,
                m.body_isdofancestor,
                d.xipos,
                d.subtree_com,
                d.cdof,
                d.qfrc_gravcomp,
            ],
            device=device,
            dim=(nworld, body_dim, dof_dim),
        )

    if bool(m.has_fluid):
        if fluid_applied is None:
            raise ValueError("passive fluid workspace is required when m.has_fluid is enabled")
        _fluid_core(m, d, fluid_applied)

    ek.launch(
        _qfrc_passive,
        args=[
            m.jnt_actgravcomp,
            m.dof_jntid,
            bool(m.has_fluid),
            d.qfrc_spring,
            d.qfrc_damper,
            d.qfrc_gravcomp,
            d.qfrc_fluid,
            gravcomp,
            d.qfrc_passive,
        ],
        device=device,
        dim=(nworld, dof_dim),
    )


def passive(m: Model, d: Data) -> None:
    """Compute all passive forces."""

    fluid_applied = None
    if _fluid_workspace_reachable(m, d):
        fluid_applied = ek.array.empty(
            (int(d.nworld), int(m.nbody)),
            dtype=ek.spatial_vector,
            device=_runtime_device(d),
        )
    _passive_core(m, d, fluid_applied)
