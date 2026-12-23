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
from mujoco_ektro._src import history
from mujoco_ektro._src import ray
from mujoco_ektro._src import smooth
from mujoco_ektro._src import support
from mujoco_ektro._src.types import Data
from mujoco_ektro._src.types import ConeType
from mujoco_ektro._src.types import ContactType
from mujoco_ektro._src.types import DisableBit
from mujoco_ektro._src.types import EnableBit
from mujoco_ektro._src.types import GeomType
from mujoco_ektro._src.types import JointType
from mujoco_ektro._src.types import MJ_MAXVAL
from mujoco_ektro._src.types import MJ_MINVAL
from mujoco_ektro._src.types import Model
from mujoco_ektro._src.types import ObjType
from mujoco_ektro._src.types import Stage
from mujoco_ektro._src.types import SensorType
from mujoco_ektro._src.types import TrnType
from mujoco_ektro._src.types import vec5
from mujoco_ektro._src.types import vec6
from mujoco_ektro._src.math import PI
from mujoco_ektro._src.util_misc import poly_potential
from mujoco_ektro._src.warp_util import cache_kernel

_SENSOR_POS_WORKSPACE_CACHE: dict[tuple, tuple[weakref.ReferenceType[Data], tuple[object, ...]]] = {}
_SENSOR_VEL_WORKSPACE_CACHE: dict[tuple, tuple[weakref.ReferenceType[Data], tuple[object, ...]]] = {}
_SENSOR_ACC_WORKSPACE_CACHE: dict[tuple, tuple[weakref.ReferenceType[Data], tuple[object, ...]]] = {}



@ek.func
def _joint_pos(jnt_qposadr: ek.array[ek.int32], qpos_in: ek.array2d[ek.float32], worldid: int, objid: int) -> ek.float32:
    return qpos_in[worldid, jnt_qposadr[objid]]


@ek.func
def _tendon_pos(ten_length_in: ek.array2d[ek.float32], worldid: int, objid: int) -> ek.float32:
    return ten_length_in[worldid, objid]


@ek.func
def _actuator_pos(actuator_length_in: ek.array2d[ek.float32], worldid: int, objid: int) -> ek.float32:
    return actuator_length_in[worldid, objid]


@ek.func
def _ball_quat(jnt_qposadr: ek.array[ek.int32], qpos_in: ek.array2d[ek.float32], worldid: int, objid: int) -> ek.quat:
    adr = jnt_qposadr[objid]
    value = ek.quat(qpos_in[worldid, adr], qpos_in[worldid, adr + 1], qpos_in[worldid, adr + 2], qpos_in[worldid, adr + 3])
    return ek.math.normalize(value)


@ek.func
def _clock(time_in: ek.array[ek.float32], worldid: int) -> ek.float32:
    return time_in[worldid]


@ek.func
def _joint_vel(jnt_dofadr: ek.array[ek.int32], qvel_in: ek.array2d[ek.float32], worldid: int, objid: int) -> ek.float32:
    return qvel_in[worldid, jnt_dofadr[objid]]


@ek.func
def _tendon_vel(ten_velocity_in: ek.array2d[ek.float32], worldid: int, objid: int) -> ek.float32:
    return ten_velocity_in[worldid, objid]


@ek.func
def _actuator_vel(actuator_velocity_in: ek.array2d[ek.float32], worldid: int, objid: int) -> ek.float32:
    return actuator_velocity_in[worldid, objid]


@ek.func
def _ball_ang_vel(jnt_dofadr: ek.array[ek.int32], qvel_in: ek.array2d[ek.float32], worldid: int, objid: int) -> ek.vec3:
    adr = jnt_dofadr[objid]
    return ek.vec3(qvel_in[worldid, adr], qvel_in[worldid, adr + 1], qvel_in[worldid, adr + 2])


@ek.func
def _subtree_linvel(subtree_linvel_in: ek.array2d[ek.vec3], worldid: int, objid: int) -> ek.vec3:
    return subtree_linvel_in[worldid, objid]


@ek.func
def _subtree_angmom(subtree_angmom_in: ek.array2d[ek.vec3], worldid: int, objid: int) -> ek.vec3:
    return subtree_angmom_in[worldid, objid]


@ek.func
def _actuator_force(actuator_force_in: ek.array2d[ek.float32], worldid: int, objid: int) -> ek.float32:
    return actuator_force_in[worldid, objid]


@ek.func
def _joint_actuator_force(jnt_dofadr: ek.array[ek.int32], qfrc_actuator_in: ek.array2d[ek.float32], worldid: int, objid: int) -> ek.float32:
    return qfrc_actuator_in[worldid, jnt_dofadr[objid]]


@ek.func
def _force(site_bodyid: ek.array[ek.int32], site_xmat_in: ek.array2d[ek.mat33], cfrc_int_in: ek.array2d[ek.spatial_vector], worldid: int, objid: int) -> ek.vec3:
    bodyid = site_bodyid[objid]
    return ek.math.transpose(site_xmat_in[worldid, objid]) @ ek.math.spatial_bottom(cfrc_int_in[worldid, bodyid])


@ek.func
def _torque(
    body_rootid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    site_xpos_in: ek.array2d[ek.vec3],
    site_xmat_in: ek.array2d[ek.mat33],
    subtree_com_in: ek.array2d[ek.vec3],
    cfrc_int_in: ek.array2d[ek.spatial_vector],
    worldid: int,
    objid: int,
) -> ek.vec3:
    bodyid = site_bodyid[objid]
    force = cfrc_int_in[worldid, bodyid]
    offset = site_xpos_in[worldid, objid] - subtree_com_in[worldid, body_rootid[bodyid]]
    value = ek.math.spatial_top(force) - ek.math.cross(offset, ek.math.spatial_bottom(force))
    return ek.math.transpose(site_xmat_in[worldid, objid]) @ value


@ek.func
def _cvel_offset(
    body_rootid: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    cam_bodyid: ek.array[ek.int32],
    xpos_in: ek.array2d[ek.vec3],
    xipos_in: ek.array2d[ek.vec3],
    geom_xpos_in: ek.array2d[ek.vec3],
    site_xpos_in: ek.array2d[ek.vec3],
    cam_xpos_in: ek.array2d[ek.vec3],
    subtree_com_in: ek.array2d[ek.vec3],
    cvel_in: ek.array2d[ek.spatial_vector],
    worldid: int,
    objtype: int,
    objid: int,
) -> tuple[ek.spatial_vector, ek.vec3]:
    bodyid = 0
    pos = ek.vec3(0.0, 0.0, 0.0)
    if objtype == ObjType.BODY:
        bodyid = objid
        pos = xipos_in[worldid, objid]
    elif objtype == ObjType.XBODY:
        bodyid = objid
        pos = xpos_in[worldid, objid]
    elif objtype == ObjType.GEOM:
        bodyid = geom_bodyid[objid]
        pos = geom_xpos_in[worldid, objid]
    elif objtype == ObjType.SITE:
        bodyid = site_bodyid[objid]
        pos = site_xpos_in[worldid, objid]
    elif objtype == ObjType.CAMERA:
        bodyid = cam_bodyid[objid]
        pos = cam_xpos_in[worldid, objid]
    return cvel_in[worldid, bodyid], pos - subtree_com_in[worldid, body_rootid[bodyid]]


@ek.func
def _check_match(body_parentid: ek.array[ek.int32], body: int, geom: int, objtype: int, objid: int) -> bool:
    if objtype == ObjType.UNKNOWN or objtype == ObjType.SITE:
        return True
    if objtype == ObjType.GEOM:
        return objid == geom
    if objtype == ObjType.BODY:
        return objid == body
    if objtype == ObjType.XBODY:
        while body > objid:
            body = body_parentid[body]
        return body == objid
    return False


@ek.func
def _transform_spatial(vec: ek.spatial_vector, dif: ek.vec3) -> ek.vec3:
    return ek.math.spatial_bottom(vec) - ek.math.cross(dif, ek.math.spatial_top(vec))

MAX_CONTACT_MATCH = 64
TACTILE_WELD_GEOM_CAPACITY = 50
@ek.func
def _norm3_sensor(value: ek.vec3) -> ek.float32:
    return ek.math.sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2])


@ek.func
def _normalize4_sensor(value: ek.quat) -> ek.quat:
    norm = ek.math.length(value)
    if norm == 0.0:
        return ek.quat(value[0], value[1], value[2], value[3])
    return value / norm


@ek.func
def _mul_quat_wxyz_sensor(left: ek.quat, right: ek.quat) -> ek.quat:
    return ek.quat(
        left[0] * right[0] - left[1] * right[1] - left[2] * right[2] - left[3] * right[3],
        left[0] * right[1] + left[1] * right[0] + left[2] * right[3] - left[3] * right[2],
        left[0] * right[2] - left[1] * right[3] + left[2] * right[0] + left[3] * right[1],
        left[0] * right[3] + left[1] * right[2] - left[2] * right[1] + left[3] * right[0],
    )


@ek.func
def _quat_to_vel_wxyz_sensor(quat: ek.vec4) -> ek.vec3:
    axis = ek.vec3(quat[1], quat[2], quat[3])
    sin_a_2 = _norm3_sensor(axis)
    if sin_a_2 == 0.0:
        return ek.vec3(0.0, 0.0, 0.0)

    speed = 2.0 * ek.math.atan2(sin_a_2, quat[0])
    if speed > PI:
        speed = speed - 2.0 * PI
    return axis * (speed / sin_a_2)


@ek.func
def _quat_sub_wxyz_sensor(left: ek.quat, right: ek.quat) -> ek.vec3:
    neg_right = ek.quat(right[0], -right[1], -right[2], -right[3])
    quat = _mul_quat_wxyz_sensor(neg_right, left)
    return _quat_to_vel_wxyz_sensor(ek.vec4(quat[0], quat[1], quat[2], quat[3]))


@ek.func
def _quat_inv_wxyz_sensor(value: ek.quat) -> ek.quat:
    return ek.quat(value[0], -value[1], -value[2], -value[3])


@ek.func
def _mul_float(lhs: ek.float32, rhs: ek.float32) -> ek.float32:
    return lhs * rhs


@ek.func
def _write_scalar_2d(
    sensor_type: ek.array[ek.int32],
    sensor_datatype: ek.array[ek.int32],
    sensor_adr: ek.array[ek.int32],
    sensor_cutoff: ek.array[ek.float32],
    sensorid: int,
    value: float,
    sensordata_out: ek.array2d[ek.float32],
    worldid: int,
):
    adr = sensor_adr[sensorid]
    cutoff = sensor_cutoff[sensorid]

    if cutoff <= 0.0 or sensor_type[sensorid] == 41:
        sensordata_out[worldid, adr] = value
        return

    datatype = sensor_datatype[sensorid]
    if datatype == 0:
        if value < -cutoff:
            sensordata_out[worldid, adr] = -cutoff
            return
        if value > cutoff:
            sensordata_out[worldid, adr] = cutoff
            return
        sensordata_out[worldid, adr] = value
        return

    if datatype == 1 and value > cutoff:
        sensordata_out[worldid, adr] = cutoff
        return

    sensordata_out[worldid, adr] = value


@ek.func
def _write_scalar(
    sensor_type: ek.array[ek.int32],
    sensor_datatype: ek.array[ek.int32],
    sensor_adr: ek.array[ek.int32],
    sensor_cutoff: ek.array[ek.float32],
    sensorid: int,
    sensor: ek.float32,
    out: ek.array[ek.float32],
):
    adr = sensor_adr[sensorid]
    cutoff = sensor_cutoff[sensorid]
    if cutoff > 0.0 and sensor_type[sensorid] != 41:
        if sensor_datatype[sensorid] == 0:
            out[adr] = ek.math.clamp(sensor, -cutoff, cutoff)
            return
        if sensor_datatype[sensorid] == 1:
            out[adr] = ek.math.min(sensor, cutoff)
            return
    out[adr] = sensor


@ek.func
def _write_vector(
    sensor_type: ek.array[ek.int32],
    sensor_datatype: ek.array[ek.int32],
    sensor_adr: ek.array[ek.int32],
    sensor_cutoff: ek.array[ek.float32],
    sensorid: int,
    sensordim: int,
    sensor: ek.spatial_vector,
    out: ek.array[ek.float32],
):
    """Write a vector sensor value using the reference Warp clipping rules."""
    adr = sensor_adr[sensorid]
    cutoff = sensor_cutoff[sensorid]
    if cutoff > 0.0 and sensor_type[sensorid] != 41:
        datatype = sensor_datatype[sensorid]
        if datatype == 0:
            for i in range(sensordim):
                out[adr + i] = ek.math.clamp(sensor[i], -cutoff, cutoff)
            return
        if datatype == 1:
            for i in range(sensordim):
                out[adr + i] = ek.math.min(sensor[i], cutoff)
            return
    for i in range(sensordim):
        out[adr + i] = sensor[i]


@ek.func
def _write_vec3_2d(
    sensor_type: ek.array[ek.int32],
    sensor_datatype: ek.array[ek.int32],
    sensor_adr: ek.array[ek.int32],
    sensor_cutoff: ek.array[ek.float32],
    sensorid: int,
    value: ek.vec3,
    sensordata_out: ek.array2d[ek.float32],
    worldid: int,
):
    adr = sensor_adr[sensorid]
    cutoff = sensor_cutoff[sensorid]

    if cutoff > 0.0 and sensor_type[sensorid] != 41:
        datatype = sensor_datatype[sensorid]
        if datatype == 0:
            for i in range(3):
                item = value[i]
                if item < -cutoff:
                    item = -cutoff
                if item > cutoff:
                    item = cutoff
                sensordata_out[worldid, adr + i] = item
            return

        if datatype == 1:
            for i in range(3):
                item = value[i]
                if item > cutoff:
                    item = cutoff
                sensordata_out[worldid, adr + i] = item
            return

    sensordata_out[worldid, adr] = value[0]
    sensordata_out[worldid, adr + 1] = value[1]
    sensordata_out[worldid, adr + 2] = value[2]


@ek.func
def _write_vec2_2d(
    sensor_type: ek.array[ek.int32],
    sensor_datatype: ek.array[ek.int32],
    sensor_adr: ek.array[ek.int32],
    sensor_cutoff: ek.array[ek.float32],
    sensorid: int,
    value: ek.vec2,
    sensordata_out: ek.array2d[ek.float32],
    worldid: int,
):
    adr = sensor_adr[sensorid]
    cutoff = sensor_cutoff[sensorid]

    if cutoff > 0.0 and sensor_type[sensorid] != SensorType.GEOMFROMTO:
        datatype = sensor_datatype[sensorid]
        if datatype == 0:
            for i in range(2):
                item = value[i]
                if item < -cutoff:
                    item = -cutoff
                if item > cutoff:
                    item = cutoff
                sensordata_out[worldid, adr + i] = item
            return

        if datatype == 1:
            for i in range(2):
                item = value[i]
                if item > cutoff:
                    item = cutoff
                sensordata_out[worldid, adr + i] = item
            return

    sensordata_out[worldid, adr] = value[0]
    sensordata_out[worldid, adr + 1] = value[1]


@ek.func
def _write_vec4_2d(
    sensor_type: ek.array[ek.int32],
    sensor_datatype: ek.array[ek.int32],
    sensor_adr: ek.array[ek.int32],
    sensor_cutoff: ek.array[ek.float32],
    sensorid: int,
    value: ek.quat,
    sensordata_out: ek.array2d[ek.float32],
    worldid: int,
):
    adr = sensor_adr[sensorid]
    cutoff = sensor_cutoff[sensorid]

    if cutoff > 0.0 and sensor_type[sensorid] != SensorType.GEOMFROMTO:
        datatype = sensor_datatype[sensorid]
        if datatype == 0:
            for i in range(4):
                item = value[i]
                if item < -cutoff:
                    item = -cutoff
                if item > cutoff:
                    item = cutoff
                sensordata_out[worldid, adr + i] = item
            return

        if datatype == 1:
            for i in range(4):
                item = value[i]
                if item > cutoff:
                    item = cutoff
                sensordata_out[worldid, adr + i] = item
            return

    for i in range(4):
        sensordata_out[worldid, adr + i] = value[i]


@ek.func
def _write_vec6_values_2d(
    sensor_type: ek.array[ek.int32],
    sensor_datatype: ek.array[ek.int32],
    sensor_adr: ek.array[ek.int32],
    sensor_cutoff: ek.array[ek.float32],
    sensorid: int,
    v0: float,
    v1: float,
    v2: float,
    v3: float,
    v4: float,
    v5: float,
    sensordata_out: ek.array2d[ek.float32],
    worldid: int,
):
    adr = sensor_adr[sensorid]
    cutoff = sensor_cutoff[sensorid]

    if cutoff > 0.0 and sensor_type[sensorid] != SensorType.GEOMFROMTO:
        datatype = sensor_datatype[sensorid]
        if datatype == 0:
            values = ek.spatial_vector(v0, v1, v2, v3, v4, v5)
            for i in range(6):
                item = values[i]
                if item < -cutoff:
                    item = -cutoff
                if item > cutoff:
                    item = cutoff
                sensordata_out[worldid, adr + i] = item
            return

        if datatype == 1:
            values = ek.spatial_vector(v0, v1, v2, v3, v4, v5)
            for i in range(6):
                item = values[i]
                if item > cutoff:
                    item = cutoff
                sensordata_out[worldid, adr + i] = item
            return

    sensordata_out[worldid, adr] = v0
    sensordata_out[worldid, adr + 1] = v1
    sensordata_out[worldid, adr + 2] = v2
    sensordata_out[worldid, adr + 3] = v3
    sensordata_out[worldid, adr + 4] = v4
    sensordata_out[worldid, adr + 5] = v5


@ek.func
def _top3(value: ek.spatial_vector) -> ek.vec3:
    return ek.vec3(value[0], value[1], value[2])


@ek.func
def _bottom3(value: ek.spatial_vector) -> ek.vec3:
    return ek.vec3(value[3], value[4], value[5])


@ek.func
def _object_bodyid(
    geom_bodyid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    cam_bodyid: ek.array[ek.int32],
    objtype: int,
    objid: int,
) -> int:
    if objtype == ObjType.BODY or objtype == ObjType.XBODY:
        return objid
    if objtype == ObjType.GEOM:
        return geom_bodyid[objid]
    if objtype == ObjType.SITE:
        return site_bodyid[objid]
    if objtype == ObjType.CAMERA:
        return cam_bodyid[objid]
    return 0


@ek.func
def _object_pos(
    xpos_in: ek.array2d[ek.vec3],
    xipos_in: ek.array2d[ek.vec3],
    geom_xpos_in: ek.array2d[ek.vec3],
    site_xpos_in: ek.array2d[ek.vec3],
    cam_xpos_in: ek.array2d[ek.vec3],
    worldid: int,
    objtype: int,
    objid: int,
) -> ek.vec3:
    if objtype == ObjType.BODY:
        return xipos_in[worldid, objid]
    if objtype == ObjType.XBODY:
        return xpos_in[worldid, objid]
    if objtype == ObjType.GEOM:
        return geom_xpos_in[worldid, objid]
    if objtype == ObjType.SITE:
        return site_xpos_in[worldid, objid]
    if objtype == ObjType.CAMERA:
        return cam_xpos_in[worldid, objid]
    return ek.vec3(0.0, 0.0, 0.0)


@ek.func
def _object_mat(
    xmat_in: ek.array2d[ek.mat33],
    ximat_in: ek.array2d[ek.mat33],
    geom_xmat_in: ek.array2d[ek.mat33],
    site_xmat_in: ek.array2d[ek.mat33],
    cam_xmat_in: ek.array2d[ek.mat33],
    worldid: int,
    objtype: int,
    objid: int,
) -> ek.mat33:
    if objtype == ObjType.BODY:
        return ximat_in[worldid, objid]
    if objtype == ObjType.XBODY:
        return xmat_in[worldid, objid]
    if objtype == ObjType.GEOM:
        return geom_xmat_in[worldid, objid]
    if objtype == ObjType.SITE:
        return site_xmat_in[worldid, objid]
    if objtype == ObjType.CAMERA:
        return cam_xmat_in[worldid, objid]
    return ek.mat33(
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    )


@ek.func
def _cvel_for_object(
    geom_bodyid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    cam_bodyid: ek.array[ek.int32],
    cvel_in: ek.array2d[ek.spatial_vector],
    worldid: int,
    objtype: int,
    objid: int,
) -> ek.spatial_vector:
    bodyid = _object_bodyid(geom_bodyid, site_bodyid, cam_bodyid, objtype, objid)
    return cvel_in[worldid, bodyid]


@ek.func
def _offset_for_object(
    body_rootid: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    cam_bodyid: ek.array[ek.int32],
    xpos_in: ek.array2d[ek.vec3],
    xipos_in: ek.array2d[ek.vec3],
    geom_xpos_in: ek.array2d[ek.vec3],
    site_xpos_in: ek.array2d[ek.vec3],
    cam_xpos_in: ek.array2d[ek.vec3],
    subtree_com_in: ek.array2d[ek.vec3],
    worldid: int,
    objtype: int,
    objid: int,
) -> ek.vec3:
    bodyid = _object_bodyid(geom_bodyid, site_bodyid, cam_bodyid, objtype, objid)
    pos = _object_pos(
        xpos_in,
        xipos_in,
        geom_xpos_in,
        site_xpos_in,
        cam_xpos_in,
        worldid,
        objtype,
        objid,
    )
    return pos - subtree_com_in[worldid, body_rootid[bodyid]]


@ek.func
def _velocimeter(
    body_rootid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    site_xpos_in: ek.array2d[ek.vec3],
    site_xmat_in: ek.array2d[ek.mat33],
    subtree_com_in: ek.array2d[ek.vec3],
    cvel_in: ek.array2d[ek.spatial_vector],
    worldid: int,
    objid: int,
) -> ek.vec3:
    bodyid = site_bodyid[objid]
    pos = site_xpos_in[worldid, objid]
    rot = site_xmat_in[worldid, objid]
    cvel = cvel_in[worldid, bodyid]
    ang = _top3(cvel)
    lin = _bottom3(cvel)
    subtree_com = subtree_com_in[worldid, body_rootid[bodyid]]
    return ek.math.transpose(rot) @ (lin - ek.math.cross(pos - subtree_com, ang))


@ek.func
def _gyro(
    site_bodyid: ek.array[ek.int32],
    site_xmat_in: ek.array2d[ek.mat33],
    cvel_in: ek.array2d[ek.spatial_vector],
    worldid: int,
    objid: int,
) -> ek.vec3:
    bodyid = site_bodyid[objid]
    rot = site_xmat_in[worldid, objid]
    return ek.math.transpose(rot) @ _top3(cvel_in[worldid, bodyid])


@ek.func
def _frame_linvel(
    body_rootid: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    cam_bodyid: ek.array[ek.int32],
    xpos_in: ek.array2d[ek.vec3],
    xmat_in: ek.array2d[ek.mat33],
    xipos_in: ek.array2d[ek.vec3],
    ximat_in: ek.array2d[ek.mat33],
    geom_xpos_in: ek.array2d[ek.vec3],
    geom_xmat_in: ek.array2d[ek.mat33],
    site_xpos_in: ek.array2d[ek.vec3],
    site_xmat_in: ek.array2d[ek.mat33],
    cam_xpos_in: ek.array2d[ek.vec3],
    cam_xmat_in: ek.array2d[ek.mat33],
    subtree_com_in: ek.array2d[ek.vec3],
    cvel_in: ek.array2d[ek.spatial_vector],
    worldid: int,
    objid: int,
    objtype: int,
    refid: int,
    reftype: int,
) -> ek.vec3:
    cvel = _cvel_for_object(geom_bodyid, site_bodyid, cam_bodyid, cvel_in, worldid, objtype, objid)
    offset = _offset_for_object(
        body_rootid,
        geom_bodyid,
        site_bodyid,
        cam_bodyid,
        xpos_in,
        xipos_in,
        geom_xpos_in,
        site_xpos_in,
        cam_xpos_in,
        subtree_com_in,
        worldid,
        objtype,
        objid,
    )
    xlinvel = _bottom3(cvel) - ek.math.cross(offset, _top3(cvel))
    if refid <= -1:
        return xlinvel

    xpos = _object_pos(xpos_in, xipos_in, geom_xpos_in, site_xpos_in, cam_xpos_in, worldid, objtype, objid)
    xposref = _object_pos(xpos_in, xipos_in, geom_xpos_in, site_xpos_in, cam_xpos_in, worldid, reftype, refid)
    xmatref = _object_mat(xmat_in, ximat_in, geom_xmat_in, site_xmat_in, cam_xmat_in, worldid, reftype, refid)
    cvelref = _cvel_for_object(geom_bodyid, site_bodyid, cam_bodyid, cvel_in, worldid, reftype, refid)
    offsetref = _offset_for_object(
        body_rootid,
        geom_bodyid,
        site_bodyid,
        cam_bodyid,
        xpos_in,
        xipos_in,
        geom_xpos_in,
        site_xpos_in,
        cam_xpos_in,
        subtree_com_in,
        worldid,
        reftype,
        refid,
    )
    cangvelref = _top3(cvelref)
    xlinvelref = _bottom3(cvelref) - ek.math.cross(offsetref, cangvelref)
    rel_vel = xlinvel - xlinvelref + ek.math.cross(xpos - xposref, cangvelref)
    return ek.math.transpose(xmatref) @ rel_vel


@ek.func
def _frame_angvel(
    body_rootid: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    cam_bodyid: ek.array[ek.int32],
    xpos_in: ek.array2d[ek.vec3],
    xmat_in: ek.array2d[ek.mat33],
    xipos_in: ek.array2d[ek.vec3],
    ximat_in: ek.array2d[ek.mat33],
    geom_xpos_in: ek.array2d[ek.vec3],
    geom_xmat_in: ek.array2d[ek.mat33],
    site_xpos_in: ek.array2d[ek.vec3],
    site_xmat_in: ek.array2d[ek.mat33],
    cam_xpos_in: ek.array2d[ek.vec3],
    cam_xmat_in: ek.array2d[ek.mat33],
    subtree_com_in: ek.array2d[ek.vec3],
    cvel_in: ek.array2d[ek.spatial_vector],
    worldid: int,
    objid: int,
    objtype: int,
    refid: int,
    reftype: int,
) -> ek.vec3:
    cvel = _cvel_for_object(geom_bodyid, site_bodyid, cam_bodyid, cvel_in, worldid, objtype, objid)
    cangvel = _top3(cvel)
    if refid <= -1:
        return cangvel

    xmatref = _object_mat(xmat_in, ximat_in, geom_xmat_in, site_xmat_in, cam_xmat_in, worldid, reftype, refid)
    cvelref = _cvel_for_object(geom_bodyid, site_bodyid, cam_bodyid, cvel_in, worldid, reftype, refid)
    return ek.math.transpose(xmatref) @ (cangvel - _top3(cvelref))


@ek.func
def _sensor_touch_site_contains(
    site_type_value: int,
    size: ek.vec3,
    local_pos: ek.vec3,
) -> bool:
    if site_type_value == GeomType.SPHERE:
        return ek.math.dot(local_pos, local_pos) <= size[0] * size[0]

    if site_type_value == GeomType.CAPSULE:
        z = local_pos[2]
        half_length = size[1]
        if z > half_length:
            z = half_length
        if z < -half_length:
            z = -half_length
        radial = ek.vec3(local_pos[0], local_pos[1], local_pos[2] - z)
        return ek.math.dot(radial, radial) <= size[0] * size[0]

    if site_type_value == GeomType.ELLIPSOID:
        x = local_pos[0] / size[0]
        y = local_pos[1] / size[1]
        z = local_pos[2] / size[2]
        return x * x + y * y + z * z <= 1.0

    if site_type_value == GeomType.CYLINDER:
        xy = local_pos[0] * local_pos[0] + local_pos[1] * local_pos[1]
        return xy <= size[0] * size[0] and ek.math.abs(local_pos[2]) <= size[1]

    if site_type_value == GeomType.BOX:
        return (
            ek.math.abs(local_pos[0]) <= size[0]
            and ek.math.abs(local_pos[1]) <= size[1]
            and ek.math.abs(local_pos[2]) <= size[2]
        )

    return False


@ek.func
def _inside_geom_strict(
    pos: ek.vec3,
    mat: ek.mat33,
    size: ek.vec3,
    geomtype: int,
    point: ek.vec3,
) -> bool:
    vec = point - pos
    if geomtype == GeomType.SPHERE:
        return ek.math.dot(vec, vec) < size[0] * size[0]

    local = ek.vec3(
        mat[0, 0] * vec[0] + mat[1, 0] * vec[1] + mat[2, 0] * vec[2],
        mat[0, 1] * vec[0] + mat[1, 1] * vec[1] + mat[2, 1] * vec[2],
        mat[0, 2] * vec[0] + mat[1, 2] * vec[1] + mat[2, 2] * vec[2],
    )

    if geomtype == GeomType.CAPSULE:
        z = local[2]
        if z > size[1]:
            z = size[1]
        if z < -size[1]:
            z = -size[1]
        dz = local[2] - z
        return local[0] * local[0] + local[1] * local[1] + dz * dz < size[0] * size[0]

    if geomtype == GeomType.ELLIPSOID:
        x = local[0] / size[0]
        y = local[1] / size[1]
        z = local[2] / size[2]
        return x * x + y * y + z * z < 1.0

    if geomtype == GeomType.CYLINDER:
        return (
            ek.math.abs(local[2]) < size[1]
            and local[0] * local[0] + local[1] * local[1] < size[0] * size[0]
        )

    if geomtype == GeomType.BOX:
        return (
            ek.math.abs(local[0]) < size[0]
            and ek.math.abs(local[1]) < size[1]
            and ek.math.abs(local[2]) < size[2]
        )

    if geomtype == GeomType.PLANE:
        return local[2] < 0.0

    return False


@ek.func
def _check_contact_match(
    body_parentid: ek.array[ek.int32],
    body: int,
    geom: int,
    objtype: int,
    objid: int,
) -> bool:
    if objtype == ObjType.UNKNOWN:
        return True
    if objtype == ObjType.SITE:
        return True
    if objtype == ObjType.GEOM:
        return objid == geom
    if objtype == ObjType.BODY:
        return objid == body
    if objtype == ObjType.XBODY:
        check_body = body
        while check_body > objid:
            check_body = body_parentid[check_body]
        return check_body == objid
    return False


@ek.func
def _pyramid_pair(
    pyramid: ek.array2d[ek.float32],
    worldid: int,
    njmax: int,
    adr: int,
) -> ek.vec2:
    dir1 = 0.0
    dir2 = 0.0
    if adr < njmax:
        dir1 = pyramid[worldid, adr]
    if adr + 1 < njmax:
        dir2 = pyramid[worldid, adr + 1]
    return ek.vec2(dir1, dir2)


@ek.func
def _contact_force_magnitude(
    opt_cone: int,
    contact_friction_in: ek.array[vec5],
    contact_dim_in: ek.array[ek.int32],
    contact_efc_address_in: ek.array2d[ek.int32],
    efc_force_in: ek.array2d[ek.float32],
    njmax_in: int,
    nacon_in: ek.array[ek.int32],
    worldid: int,
    contactid: int,
) -> ek.float32:
    condim = contact_dim_in[contactid]
    efc_address = contact_efc_address_in[contactid, 0]
    if contactid < 0 or contactid > nacon_in[0] or efc_address < 0:
        return 0.0

    force0 = 0.0
    force1 = 0.0
    force2 = 0.0

    if opt_cone == ConeType.PYRAMIDAL:
        if condim == 1:
            force0 = efc_force_in[worldid, efc_address]
        else:
            mu = contact_friction_in[contactid]
            pair0 = _pyramid_pair(efc_force_in, worldid, njmax_in, efc_address)
            force0 = force0 + pair0[0] + pair0[1]
            force1 = (pair0[0] - pair0[1]) * mu[0]

            if condim > 2:
                pair1 = _pyramid_pair(efc_force_in, worldid, njmax_in, efc_address + 2)
                force0 = force0 + pair1[0] + pair1[1]
                force2 = (pair1[0] - pair1[1]) * mu[1]

            if condim > 3:
                pair2 = _pyramid_pair(efc_force_in, worldid, njmax_in, efc_address + 4)
                force0 = force0 + pair2[0] + pair2[1]

            if condim > 4:
                pair3 = _pyramid_pair(efc_force_in, worldid, njmax_in, efc_address + 6)
                force0 = force0 + pair3[0] + pair3[1]

            if condim > 5:
                pair4 = _pyramid_pair(efc_force_in, worldid, njmax_in, efc_address + 8)
                force0 = force0 + pair4[0] + pair4[1]
    else:
        if contact_efc_address_in[contactid, 0] < njmax_in:
            force0 = efc_force_in[worldid, contact_efc_address_in[contactid, 0]]
        if condim > 1 and contact_efc_address_in[contactid, 1] < njmax_in:
            force1 = efc_force_in[worldid, contact_efc_address_in[contactid, 1]]
        if condim > 2 and contact_efc_address_in[contactid, 2] < njmax_in:
            force2 = efc_force_in[worldid, contact_efc_address_in[contactid, 2]]

    return force0 * force0 + force1 * force1 + force2 * force2


@ek.func
def _contact_force6(
    opt_cone: int,
    contact_friction_in: ek.array[vec5],
    contact_dim_in: ek.array[ek.int32],
    contact_efc_address_in: ek.array2d[ek.int32],
    efc_force_in: ek.array2d[ek.float32],
    njmax_in: int,
    nacon_in: ek.array[ek.int32],
    worldid: int,
    contactid: int,
) -> ek.spatial_vector:
    condim = contact_dim_in[contactid]
    efc_address = contact_efc_address_in[contactid, 0]
    if contactid < 0 or contactid > nacon_in[0] or efc_address < 0:
        return ek.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    force0 = 0.0
    force1 = 0.0
    force2 = 0.0
    force3 = 0.0
    force4 = 0.0
    force5 = 0.0

    if opt_cone == ConeType.PYRAMIDAL:
        if condim == 1:
            force0 = efc_force_in[worldid, efc_address]
        else:
            mu = contact_friction_in[contactid]
            pair0 = _pyramid_pair(efc_force_in, worldid, njmax_in, efc_address)
            force0 = force0 + pair0[0] + pair0[1]
            force1 = (pair0[0] - pair0[1]) * mu[0]

            if condim > 2:
                pair1 = _pyramid_pair(efc_force_in, worldid, njmax_in, efc_address + 2)
                force0 = force0 + pair1[0] + pair1[1]
                force2 = (pair1[0] - pair1[1]) * mu[1]

            if condim > 3:
                pair2 = _pyramid_pair(efc_force_in, worldid, njmax_in, efc_address + 4)
                force0 = force0 + pair2[0] + pair2[1]
                force3 = (pair2[0] - pair2[1]) * mu[2]

            if condim > 4:
                pair3 = _pyramid_pair(efc_force_in, worldid, njmax_in, efc_address + 6)
                force0 = force0 + pair3[0] + pair3[1]
                force4 = (pair3[0] - pair3[1]) * mu[3]

            if condim > 5:
                pair4 = _pyramid_pair(efc_force_in, worldid, njmax_in, efc_address + 8)
                force0 = force0 + pair4[0] + pair4[1]
                force5 = (pair4[0] - pair4[1]) * mu[4]
    else:
        if contact_efc_address_in[contactid, 0] < njmax_in:
            force0 = efc_force_in[worldid, contact_efc_address_in[contactid, 0]]
        if condim > 1 and contact_efc_address_in[contactid, 1] < njmax_in:
            force1 = efc_force_in[worldid, contact_efc_address_in[contactid, 1]]
        if condim > 2 and contact_efc_address_in[contactid, 2] < njmax_in:
            force2 = efc_force_in[worldid, contact_efc_address_in[contactid, 2]]
        if condim > 3 and contact_efc_address_in[contactid, 3] < njmax_in:
            force3 = efc_force_in[worldid, contact_efc_address_in[contactid, 3]]

    return ek.spatial_vector(force0, force1, force2, force3, force4, force5)


@ek.func
def _accelerometer(
    body_rootid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    site_xpos_in: ek.array2d[ek.vec3],
    site_xmat_in: ek.array2d[ek.mat33],
    subtree_com_in: ek.array2d[ek.vec3],
    cvel_in: ek.array2d[ek.spatial_vector],
    cacc_in: ek.array2d[ek.spatial_vector],
    worldid: int,
    objid: int,
) -> ek.vec3:
    bodyid = site_bodyid[objid]
    rot_t = ek.math.transpose(site_xmat_in[worldid, objid])
    cvel = cvel_in[worldid, bodyid]
    cacc = cacc_in[worldid, bodyid]
    dif = site_xpos_in[worldid, objid] - subtree_com_in[worldid, body_rootid[bodyid]]
    ang = rot_t @ _top3(cvel)
    lin = rot_t @ (_bottom3(cvel) - ek.math.cross(dif, _top3(cvel)))
    acc = rot_t @ (_bottom3(cacc) - ek.math.cross(dif, _top3(cacc)))
    return acc + ek.math.cross(ang, lin)


@ek.func
def _force_sensor(
    site_bodyid: ek.array[ek.int32],
    site_xmat_in: ek.array2d[ek.mat33],
    cfrc_int_in: ek.array2d[ek.spatial_vector],
    worldid: int,
    objid: int,
) -> ek.vec3:
    bodyid = site_bodyid[objid]
    return ek.math.transpose(site_xmat_in[worldid, objid]) @ _bottom3(cfrc_int_in[worldid, bodyid])


@ek.func
def _torque_sensor(
    body_rootid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    site_xpos_in: ek.array2d[ek.vec3],
    site_xmat_in: ek.array2d[ek.mat33],
    subtree_com_in: ek.array2d[ek.vec3],
    cfrc_int_in: ek.array2d[ek.spatial_vector],
    worldid: int,
    objid: int,
) -> ek.vec3:
    bodyid = site_bodyid[objid]
    cfrc_int = cfrc_int_in[worldid, bodyid]
    dif = site_xpos_in[worldid, objid] - subtree_com_in[worldid, body_rootid[bodyid]]
    torque = _top3(cfrc_int) - ek.math.cross(dif, _bottom3(cfrc_int))
    return ek.math.transpose(site_xmat_in[worldid, objid]) @ torque


@ek.func
def _framelinacc(
    body_rootid: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    cam_bodyid: ek.array[ek.int32],
    xpos_in: ek.array2d[ek.vec3],
    xipos_in: ek.array2d[ek.vec3],
    geom_xpos_in: ek.array2d[ek.vec3],
    site_xpos_in: ek.array2d[ek.vec3],
    cam_xpos_in: ek.array2d[ek.vec3],
    subtree_com_in: ek.array2d[ek.vec3],
    cvel_in: ek.array2d[ek.spatial_vector],
    cacc_in: ek.array2d[ek.spatial_vector],
    worldid: int,
    objid: int,
    objtype: int,
) -> ek.vec3:
    bodyid = _object_bodyid(geom_bodyid, site_bodyid, cam_bodyid, objtype, objid)
    pos = _object_pos(xpos_in, xipos_in, geom_xpos_in, site_xpos_in, cam_xpos_in, worldid, objtype, objid)
    offset = pos - subtree_com_in[worldid, body_rootid[bodyid]]
    cvel = cvel_in[worldid, bodyid]
    cacc = cacc_in[worldid, bodyid]
    ang = _top3(cvel)
    lin = _bottom3(cvel) - ek.math.cross(offset, ang)
    acc = _bottom3(cacc) - ek.math.cross(offset, _top3(cacc))
    return acc + ek.math.cross(ang, lin)


@ek.func
def _frameangacc(
    geom_bodyid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    cam_bodyid: ek.array[ek.int32],
    cacc_in: ek.array2d[ek.spatial_vector],
    worldid: int,
    objid: int,
    objtype: int,
) -> ek.vec3:
    bodyid = _object_bodyid(geom_bodyid, site_bodyid, cam_bodyid, objtype, objid)
    return _top3(cacc_in[worldid, bodyid])


@ek.func
def _upper_tri_index_sensor(n: int, i: int, j: int) -> int:
    return (i * (2 * n - i - 3)) // 2 + j - 1


@ek.func
def _magnetometer(
    opt_magnetic: ek.array[ek.vec3],
    site_xmat_in: ek.array2d[ek.mat33],
    worldid: int,
    objid: int,
) -> ek.vec3:
    magnetic = opt_magnetic[worldid % opt_magnetic.shape[0]]
    return ek.math.transpose(site_xmat_in[worldid, objid]) @ magnetic


@ek.func
def _cam_projection(
    cam_fovy: ek.array2d[ek.float32],
    cam_resolution: ek.array[ek.vec2i],
    cam_sensorsize: ek.array[ek.vec2],
    cam_intrinsic: ek.array2d[ek.vec4],
    site_xpos_in: ek.array2d[ek.vec3],
    cam_xpos_in: ek.array2d[ek.vec3],
    cam_xmat_in: ek.array2d[ek.mat33],
    worldid: int,
    objid: int,
    refid: int,
) -> ek.vec2:
    sensorsize = cam_sensorsize[refid]
    intrinsic = cam_intrinsic[worldid % cam_intrinsic.shape[0], refid]
    fovy = cam_fovy[worldid % cam_fovy.shape[0], refid]
    res = cam_resolution[refid]
    target = site_xpos_in[worldid, objid]
    cam_pos = cam_xpos_in[worldid, refid]
    cam_mat = cam_xmat_in[worldid, refid]
    rel = target - cam_pos
    cam_coord = ek.vec3(
        cam_mat[0, 0] * rel[0] + cam_mat[1, 0] * rel[1] + cam_mat[2, 0] * rel[2],
        cam_mat[0, 1] * rel[0] + cam_mat[1, 1] * rel[1] + cam_mat[2, 1] * rel[2],
        cam_mat[0, 2] * rel[0] + cam_mat[1, 2] * rel[1] + cam_mat[2, 2] * rel[2],
    )

    fx = 0.0
    fy = 0.0
    if sensorsize[0] != 0.0 and sensorsize[1] != 0.0:
        fx = intrinsic[0] / (sensorsize[0] + MJ_MINVAL) * float(res[0])
        fy = intrinsic[1] / (sensorsize[1] + MJ_MINVAL) * float(res[1])
    else:
        f = 0.5 / ek.math.tan(fovy * (PI / 360.0)) * float(res[1])
        fx = f
        fy = f

    denom = cam_coord[2]
    if ek.math.abs(denom) < MJ_MINVAL:
        if denom < 0.0:
            denom = -MJ_MINVAL
        else:
            denom = MJ_MINVAL
    return ek.vec2(-fx * cam_coord[0] / denom + 0.5 * float(res[0]), fy * cam_coord[1] / denom + 0.5 * float(res[1]))


@ek.func
def _frame_pos(
    xpos_in: ek.array2d[ek.vec3],
    xmat_in: ek.array2d[ek.mat33],
    xipos_in: ek.array2d[ek.vec3],
    ximat_in: ek.array2d[ek.mat33],
    geom_xpos_in: ek.array2d[ek.vec3],
    geom_xmat_in: ek.array2d[ek.mat33],
    site_xpos_in: ek.array2d[ek.vec3],
    site_xmat_in: ek.array2d[ek.mat33],
    cam_xpos_in: ek.array2d[ek.vec3],
    cam_xmat_in: ek.array2d[ek.mat33],
    worldid: int,
    objid: int,
    objtype: int,
    refid: int,
    reftype: int,
) -> ek.vec3:
    xpos = _object_pos(xpos_in, xipos_in, geom_xpos_in, site_xpos_in, cam_xpos_in, worldid, objtype, objid)
    if refid == -1:
        return xpos

    xpos_ref = ek.vec3(0.0, 0.0, 0.0)
    xmat_ref = ek.mat33(
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    )
    if reftype == ObjType.BODY:
        xpos_ref = xipos_in[worldid, refid]
        xmat_ref = ximat_in[worldid, refid]
    elif objtype == ObjType.XBODY:
        xpos_ref = xpos_in[worldid, refid]
        xmat_ref = xmat_in[worldid, refid]
    elif reftype == ObjType.GEOM:
        xpos_ref = geom_xpos_in[worldid, refid]
        xmat_ref = geom_xmat_in[worldid, refid]
    elif reftype == ObjType.SITE:
        xpos_ref = site_xpos_in[worldid, refid]
        xmat_ref = site_xmat_in[worldid, refid]
    elif reftype == ObjType.CAMERA:
        xpos_ref = cam_xpos_in[worldid, refid]
        xmat_ref = cam_xmat_in[worldid, refid]

    return ek.math.transpose(xmat_ref) @ (xpos - xpos_ref)


@ek.func
def _frame_axis(
    xmat_in: ek.array2d[ek.mat33],
    ximat_in: ek.array2d[ek.mat33],
    geom_xmat_in: ek.array2d[ek.mat33],
    site_xmat_in: ek.array2d[ek.mat33],
    cam_xmat_in: ek.array2d[ek.mat33],
    worldid: int,
    objid: int,
    objtype: int,
    refid: int,
    reftype: int,
    frame_axis: int,
) -> ek.vec3:
    xmat = _object_mat(xmat_in, ximat_in, geom_xmat_in, site_xmat_in, cam_xmat_in, worldid, objtype, objid)
    axis = ek.vec3(xmat[0, frame_axis], xmat[1, frame_axis], xmat[2, frame_axis])
    if refid == -1:
        return axis

    xmat_ref = _object_mat(xmat_in, ximat_in, geom_xmat_in, site_xmat_in, cam_xmat_in, worldid, reftype, refid)
    return ek.math.transpose(xmat_ref) @ axis


@ek.func
def _object_quat_wxyz(
    body_iquat: ek.array2d[ek.quat],
    geom_bodyid: ek.array[ek.int32],
    geom_quat: ek.array2d[ek.quat],
    site_bodyid: ek.array[ek.int32],
    site_quat: ek.array2d[ek.quat],
    cam_bodyid: ek.array[ek.int32],
    cam_quat: ek.array2d[ek.quat],
    xquat_in: ek.array2d[ek.quat],
    worldid: int,
    objid: int,
    objtype: int,
) -> ek.quat:
    body_iquat_id = worldid % body_iquat.shape[0]
    geom_quat_id = worldid % geom_quat.shape[0]
    site_quat_id = worldid % site_quat.shape[0]
    cam_quat_id = worldid % cam_quat.shape[0]

    if objtype == ObjType.BODY:
        return _mul_quat_wxyz_sensor(xquat_in[worldid, objid], body_iquat[body_iquat_id, objid])
    if objtype == ObjType.XBODY:
        return xquat_in[worldid, objid]
    if objtype == ObjType.GEOM:
        return _mul_quat_wxyz_sensor(xquat_in[worldid, geom_bodyid[objid]], geom_quat[geom_quat_id, objid])
    if objtype == ObjType.SITE:
        return _mul_quat_wxyz_sensor(xquat_in[worldid, site_bodyid[objid]], site_quat[site_quat_id, objid])
    if objtype == ObjType.CAMERA:
        return _mul_quat_wxyz_sensor(xquat_in[worldid, cam_bodyid[objid]], cam_quat[cam_quat_id, objid])
    return ek.quat(1.0, 0.0, 0.0, 0.0)


@ek.func
def _frame_quat(
    body_iquat: ek.array2d[ek.quat],
    geom_bodyid: ek.array[ek.int32],
    geom_quat: ek.array2d[ek.quat],
    site_bodyid: ek.array[ek.int32],
    site_quat: ek.array2d[ek.quat],
    cam_bodyid: ek.array[ek.int32],
    cam_quat: ek.array2d[ek.quat],
    xquat_in: ek.array2d[ek.quat],
    worldid: int,
    objid: int,
    objtype: int,
    refid: int,
    reftype: int,
) -> ek.quat:
    quat = _object_quat_wxyz(
        body_iquat,
        geom_bodyid,
        geom_quat,
        site_bodyid,
        site_quat,
        cam_bodyid,
        cam_quat,
        xquat_in,
        worldid,
        objid,
        objtype,
    )
    if refid == -1:
        return quat

    refquat = _object_quat_wxyz(
        body_iquat,
        geom_bodyid,
        geom_quat,
        site_bodyid,
        site_quat,
        cam_bodyid,
        cam_quat,
        xquat_in,
        worldid,
        refid,
        reftype,
    )
    return _mul_quat_wxyz_sensor(_quat_inv_wxyz_sensor(refquat), quat)


@ek.func
def _subtree_com(subtree_com_in: ek.array2d[ek.vec3], worldid: int, objid: int) -> ek.vec3:
    return subtree_com_in[worldid, objid]


@ek.func
def _rot_vec_quat_wxyz_sensor(value: ek.vec3, quat: ek.quat) -> ek.vec3:
    qv = ek.vec3(quat[1], quat[2], quat[3])
    t = 2.0 * ek.math.cross(qv, value)
    return value + quat[0] * t + ek.math.cross(qv, t)


@ek.func
def _sign_sensor(value: float) -> float:
    if value > 0.0:
        return 1.0
    if value < 0.0:
        return -1.0
    return 0.0


@ek.func
def _box_sdf_sensor(pos: ek.vec3, size: ek.vec3) -> ek.float32:
    a = ek.vec3(ek.math.abs(pos[0]) - size[0], ek.math.abs(pos[1]) - size[1], ek.math.abs(pos[2]) - size[2])
    if a[0] >= 0.0 or a[1] >= 0.0 or a[2] >= 0.0:
        b0 = 0.0
        b1 = 0.0
        b2 = 0.0
        if a[0] > 0.0:
            b0 = a[0]
        if a[1] > 0.0:
            b1 = a[1]
        if a[2] > 0.0:
            b2 = a[2]
        max_a = a[0]
        if a[1] > max_a:
            max_a = a[1]
        if a[2] > max_a:
            max_a = a[2]
        min_max_a = max_a
        if min_max_a > 0.0:
            min_max_a = 0.0
        return _norm3_sensor(ek.vec3(b0, b1, b2)) + min_max_a

    field = ek.vec3(-size[0] / a[0], -size[1] / a[1], -size[2] / a[2])
    norm = _norm3_sensor(field)
    if norm > 0.0:
        field = field / norm
    field = ek.vec3(field[0] * _sign_sensor(pos[0]), field[1] * _sign_sensor(pos[1]), field[2] * _sign_sensor(pos[2]))

    t0 = 1.0e30
    t1 = 1.0e30
    t2 = 1.0e30
    if field[0] != 0.0:
        t0 = -a[0] / ek.math.abs(field[0])
    if field[1] != 0.0:
        t1 = -a[1] / ek.math.abs(field[1])
    if field[2] != 0.0:
        t2 = -a[2] / ek.math.abs(field[2])
    min_t = t0
    if t1 < min_t:
        min_t = t1
    if t2 < min_t:
        min_t = t2
    return -min_t * _norm3_sensor(field)


@ek.func
def _transform_spatial_tactile(value: ek.spatial_vector, offset: ek.vec3) -> ek.vec3:
    return _bottom3(value) - ek.math.cross(offset, _top3(value))


@ek.kernel
def _energy_pos_zero(energy_out: ek.array[ek.vec2]):
    worldid = ek.tid()
    energy = energy_out[worldid]
    energy_out[worldid] = ek.vec2(0.0, energy[1])


@ek.kernel
def _energy_pos_gravity(
    opt_gravity: ek.array[ek.vec3],
    body_mass: ek.array2d[ek.float32],
    xipos_in: ek.array2d[ek.vec3],
    energy_out: ek.array[ek.vec2],
):
    worldid, body_slot = ek.tid()
    bodyid = body_slot + 1
    gravity = opt_gravity[worldid % opt_gravity.shape[0]]
    mass = body_mass[worldid % body_mass.shape[0], bodyid]
    potential = -mass * ek.math.dot(gravity, xipos_in[worldid, bodyid])
    ek.intrinsic.atomic_add(energy_out, worldid, ek.vec2(potential, 0.0))


@ek.kernel
def _energy_pos_passive_joint(
    qpos_spring: ek.array2d[ek.float32],
    jnt_type: ek.array[ek.int32],
    jnt_qposadr: ek.array[ek.int32],
    jnt_stiffness: ek.array2d[ek.float32],
    jnt_stiffnesspoly: ek.array2d[ek.vec2],
    qpos_in: ek.array2d[ek.float32],
    energy_out: ek.array[ek.vec2],
):
    njnt = jnt_type.shape[0]
    worldid, jntid = ek.tid()

    stiffness = jnt_stiffness[worldid % jnt_stiffness.shape[0], jntid]
    spoly = jnt_stiffnesspoly[worldid % jnt_stiffnesspoly.shape[0], jntid]
    if stiffness == 0.0 and spoly[0] == 0.0 and spoly[1] == 0.0:
        return

    padr = jnt_qposadr[jntid]
    jnttype = jnt_type[jntid]
    qpos_spring_id = worldid % qpos_spring.shape[0]
    potential = 0.0

    if jnttype == JointType.FREE:
        diff_pos = ek.vec3(
            qpos_in[worldid, padr] - qpos_spring[qpos_spring_id, padr],
            qpos_in[worldid, padr + 1] - qpos_spring[qpos_spring_id, padr + 1],
            qpos_in[worldid, padr + 2] - qpos_spring[qpos_spring_id, padr + 2],
        )
        quat = _normalize4_sensor(
            ek.quat(
                qpos_in[worldid, padr + 3],
                qpos_in[worldid, padr + 4],
                qpos_in[worldid, padr + 5],
                qpos_in[worldid, padr + 6],
            )
        )
        ref = ek.quat(
            qpos_spring[qpos_spring_id, padr + 3],
            qpos_spring[qpos_spring_id, padr + 4],
            qpos_spring[qpos_spring_id, padr + 5],
            qpos_spring[qpos_spring_id, padr + 6],
        )
        diff_rot = _quat_sub_wxyz_sensor(quat, ref)
        potential = poly_potential(stiffness, spoly, _norm3_sensor(diff_pos), 0)
        potential += poly_potential(stiffness, spoly, _norm3_sensor(diff_rot), 0)
    elif jnttype == JointType.BALL:
        quat = _normalize4_sensor(
            ek.quat(
                qpos_in[worldid, padr],
                qpos_in[worldid, padr + 1],
                qpos_in[worldid, padr + 2],
                qpos_in[worldid, padr + 3],
            )
        )
        ref = ek.quat(
            qpos_spring[qpos_spring_id, padr],
            qpos_spring[qpos_spring_id, padr + 1],
            qpos_spring[qpos_spring_id, padr + 2],
            qpos_spring[qpos_spring_id, padr + 3],
        )
        diff = _quat_sub_wxyz_sensor(quat, ref)
        potential = poly_potential(stiffness, spoly, _norm3_sensor(diff), 0)
    elif jnttype == JointType.SLIDE or jnttype == JointType.HINGE:
        diff = qpos_in[worldid, padr] - qpos_spring[qpos_spring_id, padr]
        potential = poly_potential(stiffness, spoly, diff, 0)
    else:
        return

    ek.intrinsic.atomic_add(energy_out, worldid, ek.vec2(potential, 0.0))


@ek.kernel
def _energy_pos_passive_tendon(
    tendon_stiffness: ek.array2d[ek.float32],
    tendon_stiffnesspoly: ek.array2d[ek.vec2],
    tendon_lengthspring: ek.array2d[ek.vec2],
    ten_length_in: ek.array2d[ek.float32],
    energy_out: ek.array[ek.vec2],
):
    worldid, tenid = ek.tid()
    stiffness = tendon_stiffness[worldid % tendon_stiffness.shape[0], tenid]
    spoly = tendon_stiffnesspoly[worldid % tendon_stiffnesspoly.shape[0], tenid]
    if stiffness == 0.0 and spoly[0] == 0.0 and spoly[1] == 0.0:
        return

    length = ten_length_in[worldid, tenid]
    lengthspring = tendon_lengthspring[worldid % tendon_lengthspring.shape[0], tenid]
    displacement = 0.0
    if length > lengthspring[1]:
        displacement = length - lengthspring[1]
    elif length < lengthspring[0]:
        displacement = length - lengthspring[0]

    potential = poly_potential(stiffness, spoly, displacement, 0)
    ek.intrinsic.atomic_add(energy_out, worldid, ek.vec2(potential, 0.0))


@cache_kernel
def _energy_vel_kinetic(nv: int):
    NV = ek.static(int(nv))

    @ek.kernel
    def energy_vel_kinetic(
        qvel_in: ek.array2d[ek.float32],
        Mqvel: ek.array2d[ek.float32],
        energy_out: ek.array[ek.vec2],
    ):
        worldid = ek.intrinsic.workgroup_id()
        qvel_tile = ek.tile.load(qvel_in, shape=(NV,), offset=(worldid, 0))
        Mqvel_tile = ek.tile.load(Mqvel, shape=(NV,), offset=(worldid, 0))
        product_tile = ek.tile.map(_mul_float, qvel_tile, Mqvel_tile)
        quadratic_tile = ek.tile.sum(product_tile)
        quadratic = ek.tile.extract(quadratic_tile, 0)
        energy = energy_out[worldid]
        energy_out[worldid] = ek.vec2(energy[0], 0.5 * quadratic)

    return energy_vel_kinetic




@ek.kernel
def _sensor_pos(
    ngeom: int,
    opt_magnetic: ek.array[ek.vec3],
    body_geomnum: ek.array[ek.int32],
    body_geomadr: ek.array[ek.int32],
    body_iquat: ek.array2d[ek.quat],
    body_mass: ek.array2d[ek.float32],
    body_subtreemass: ek.array2d[ek.float32],
    jnt_qposadr: ek.array[ek.int32],
    geom_type: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    geom_quat: ek.array2d[ek.quat],
    site_type: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    site_size: ek.array[ek.vec3],
    site_quat: ek.array2d[ek.quat],
    cam_bodyid: ek.array[ek.int32],
    cam_quat: ek.array2d[ek.quat],
    cam_fovy: ek.array2d[ek.float32],
    cam_resolution: ek.array[ek.vec2i],
    cam_sensorsize: ek.array[ek.vec2],
    cam_intrinsic: ek.array2d[ek.vec4],
    sensor_type: ek.array[ek.int32],
    sensor_datatype: ek.array[ek.int32],
    sensor_objtype: ek.array[ek.int32],
    sensor_objid: ek.array[ek.int32],
    sensor_reftype: ek.array[ek.int32],
    sensor_refid: ek.array[ek.int32],
    sensor_adr: ek.array[ek.int32],
    sensor_cutoff: ek.array[ek.float32],
    nxn_pairid: ek.array[ek.vec2i],
    sensor_pos_adr: ek.array[ek.int32],
    rangefinder_sensor_adr: ek.array[ek.int32],
    time_in: ek.array[ek.float32],
    energy_in: ek.array[ek.vec2],
    qpos_in: ek.array2d[ek.float32],
    xpos_in: ek.array2d[ek.vec3],
    xquat_in: ek.array2d[ek.quat],
    xmat_in: ek.array2d[ek.mat33],
    xipos_in: ek.array2d[ek.vec3],
    ximat_in: ek.array2d[ek.mat33],
    geom_xpos_in: ek.array2d[ek.vec3],
    geom_xmat_in: ek.array2d[ek.mat33],
    site_xpos_in: ek.array2d[ek.vec3],
    site_xmat_in: ek.array2d[ek.mat33],
    cam_xpos_in: ek.array2d[ek.vec3],
    cam_xmat_in: ek.array2d[ek.mat33],
    subtree_com_in: ek.array2d[ek.vec3],
    ten_length_in: ek.array2d[ek.float32],
    actuator_length_in: ek.array2d[ek.float32],
    rangefinder_dist_in: ek.array2d[ek.float32],
    sensor_collision_in: ek.array4d[ek.float32],
    sensordata_out: ek.array2d[ek.float32],
):
    worldid, posid = ek.tid()
    sensorid = sensor_pos_adr[posid]
    sensortype = sensor_type[sensorid]
    objid = sensor_objid[sensorid]

    if sensortype == SensorType.MAGNETOMETER:
        vec = _magnetometer(opt_magnetic, site_xmat_in, worldid, objid)
        _write_vec3_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, vec, sensordata_out, worldid)
    elif sensortype == SensorType.CAMPROJECTION:
        vec2 = _cam_projection(
            cam_fovy,
            cam_resolution,
            cam_sensorsize,
            cam_intrinsic,
            site_xpos_in,
            cam_xpos_in,
            cam_xmat_in,
            worldid,
            objid,
            sensor_refid[sensorid],
        )
        _write_vec2_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, vec2, sensordata_out, worldid)
    elif sensortype == SensorType.RANGEFINDER:
        val = rangefinder_dist_in[worldid, rangefinder_sensor_adr[sensorid]]
        _write_scalar_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, val, sensordata_out, worldid)
    elif sensortype == SensorType.JOINTPOS:
        val = qpos_in[worldid, jnt_qposadr[objid]]
        _write_scalar_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, val, sensordata_out, worldid)
    elif sensortype == SensorType.TENDONPOS:
        val = ten_length_in[worldid, objid]
        _write_scalar_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, val, sensordata_out, worldid)
    elif sensortype == SensorType.ACTUATORPOS:
        val = actuator_length_in[worldid, objid]
        _write_scalar_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, val, sensordata_out, worldid)
    elif sensortype == SensorType.BALLQUAT:
        adr = jnt_qposadr[objid]
        quat = _normalize4_sensor(ek.quat(qpos_in[worldid, adr], qpos_in[worldid, adr + 1], qpos_in[worldid, adr + 2], qpos_in[worldid, adr + 3]))
        _write_vec4_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, quat, sensordata_out, worldid)
    elif sensortype == SensorType.FRAMEPOS:
        vec = _frame_pos(
            xpos_in,
            xmat_in,
            xipos_in,
            ximat_in,
            geom_xpos_in,
            geom_xmat_in,
            site_xpos_in,
            site_xmat_in,
            cam_xpos_in,
            cam_xmat_in,
            worldid,
            objid,
            sensor_objtype[sensorid],
            sensor_refid[sensorid],
            sensor_reftype[sensorid],
        )
        _write_vec3_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, vec, sensordata_out, worldid)
    elif sensortype == SensorType.FRAMEXAXIS or sensortype == SensorType.FRAMEYAXIS or sensortype == SensorType.FRAMEZAXIS:
        axis = 0
        if sensortype == SensorType.FRAMEYAXIS:
            axis = 1
        if sensortype == SensorType.FRAMEZAXIS:
            axis = 2
        vec = _frame_axis(
            xmat_in,
            ximat_in,
            geom_xmat_in,
            site_xmat_in,
            cam_xmat_in,
            worldid,
            objid,
            sensor_objtype[sensorid],
            sensor_refid[sensorid],
            sensor_reftype[sensorid],
            axis,
        )
        _write_vec3_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, vec, sensordata_out, worldid)
    elif sensortype == SensorType.FRAMEQUAT:
        quat = _frame_quat(
            body_iquat,
            geom_bodyid,
            geom_quat,
            site_bodyid,
            site_quat,
            cam_bodyid,
            cam_quat,
            xquat_in,
            worldid,
            objid,
            sensor_objtype[sensorid],
            sensor_refid[sensorid],
            sensor_reftype[sensorid],
        )
        _write_vec4_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, quat, sensordata_out, worldid)
    elif sensortype == SensorType.SUBTREECOM:
        _write_vec3_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, subtree_com_in[worldid, objid], sensordata_out, worldid)
    elif sensortype == SensorType.GEOMDIST or sensortype == SensorType.GEOMNORMAL or sensortype == SensorType.GEOMFROMTO:
        objtype = sensor_objtype[sensorid]
        reftype = sensor_reftype[sensorid]
        refid = sensor_refid[sensorid]
        dist = sensor_cutoff[sensorid]
        p0 = ek.vec3(0.0, 0.0, 0.0)
        p1 = ek.vec3(0.0, 0.0, 0.0)
        flip = False

        n1 = 1
        id1 = objid
        if objtype == ObjType.BODY:
            n1 = body_geomnum[objid]
            id1 = body_geomadr[objid]
        n2 = 1
        id2 = refid
        if reftype == ObjType.BODY:
            n2 = body_geomnum[refid]
            id2 = body_geomadr[refid]

        for geom1 in range(n1):
            geomid1 = id1 + geom1
            for geom2 in range(n2):
                geomid2 = id2 + geom2
                pairid = 0
                if geomid1 <= geomid2:
                    pairid = _upper_tri_index_sensor(ngeom, geomid1, geomid2)
                else:
                    pairid = _upper_tri_index_sensor(ngeom, geomid2, geomid1)
                collisionid = nxn_pairid[pairid][1]

                for i in range(8):
                    dist_new = sensor_collision_in[worldid, collisionid, i, 0]
                    if dist_new < dist:
                        dist = dist_new
                        if sensortype == SensorType.GEOMNORMAL or sensortype == SensorType.GEOMFROMTO:
                            p0 = ek.vec3(
                                sensor_collision_in[worldid, collisionid, i, 1],
                                sensor_collision_in[worldid, collisionid, i, 2],
                                sensor_collision_in[worldid, collisionid, i, 3],
                            )
                            p1 = ek.vec3(
                                sensor_collision_in[worldid, collisionid, i, 4],
                                sensor_collision_in[worldid, collisionid, i, 5],
                                sensor_collision_in[worldid, collisionid, i, 6],
                            )

                        if geom_type[geomid1] > geom_type[geomid2]:
                            flip = True
                        elif geom_type[geomid1] == geom_type[geomid2]:
                            flip = geomid1 > geomid2
                        else:
                            flip = False

        if sensortype == SensorType.GEOMDIST:
            _write_scalar_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, dist, sensordata_out, worldid)
        elif sensortype == SensorType.GEOMNORMAL:
            normal = ek.vec3(0.0, 0.0, 0.0)
            if dist <= sensor_cutoff[sensorid]:
                diff = p1 - p0
                norm = _norm3_sensor(diff)
                if norm > 0.0:
                    normal = diff / norm
                if flip:
                    normal = -normal
            _write_vec3_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, normal, sensordata_out, worldid)
        else:
            if dist <= sensor_cutoff[sensorid]:
                if flip:
                    _write_vec6_values_2d(
                        sensor_type,
                        sensor_datatype,
                        sensor_adr,
                        sensor_cutoff,
                        sensorid,
                        p1[0],
                        p1[1],
                        p1[2],
                        p0[0],
                        p0[1],
                        p0[2],
                        sensordata_out,
                        worldid,
                    )
                else:
                    _write_vec6_values_2d(
                        sensor_type,
                        sensor_datatype,
                        sensor_adr,
                        sensor_cutoff,
                        sensorid,
                        p0[0],
                        p0[1],
                        p0[2],
                        p1[0],
                        p1[1],
                        p1[2],
                        sensordata_out,
                        worldid,
                    )
            else:
                _write_vec6_values_2d(
                    sensor_type,
                    sensor_datatype,
                    sensor_adr,
                    sensor_cutoff,
                    sensorid,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    sensordata_out,
                    worldid,
                )
    elif sensortype == SensorType.INSIDESITE:
        objtype = sensor_objtype[sensorid]
        xpos = ek.vec3(0.0, 0.0, 0.0)
        if objtype == ObjType.XBODY:
            xpos = xpos_in[worldid, objid]
        elif objtype == ObjType.BODY:
            if objid > 0:
                body_mass_id = worldid % body_mass.shape[0]
                if body_mass[body_mass_id, objid] < MJ_MINVAL and body_subtreemass[body_mass_id, objid] >= MJ_MINVAL:
                    xpos = subtree_com_in[worldid, objid]
                else:
                    xpos = xipos_in[worldid, objid]
            else:
                xpos = xipos_in[worldid, objid]
        elif objtype == ObjType.GEOM:
            xpos = geom_xpos_in[worldid, objid]
        elif objtype == ObjType.SITE:
            xpos = site_xpos_in[worldid, objid]
        elif objtype == ObjType.CAMERA:
            xpos = cam_xpos_in[worldid, objid]
        refid = sensor_refid[sensorid]
        val = 0.0
        if _inside_geom_strict(site_xpos_in[worldid, refid], site_xmat_in[worldid, refid], site_size[refid], site_type[refid], xpos):
            val = 1.0
        _write_scalar_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, val, sensordata_out, worldid)
    elif sensortype == SensorType.E_POTENTIAL:
        _write_scalar_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, energy_in[worldid][0], sensordata_out, worldid)
    elif sensortype == SensorType.E_KINETIC:
        _write_scalar_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, energy_in[worldid][1], sensordata_out, worldid)
    elif sensortype == SensorType.CLOCK:
        _write_scalar_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, time_in[worldid], sensordata_out, worldid)


@ek.kernel
def _sensor_rangefinder_init(
    sensor_objid: ek.array[ek.int32],
    sensor_rangefinder_adr: ek.array[ek.int32],
    site_xpos_in: ek.array2d[ek.vec3],
    site_xmat_in: ek.array2d[ek.mat33],
    pnt_out: ek.array2d[ek.vec3],
    vec_out: ek.array2d[ek.vec3],
):
    worldid, rfid = ek.tid()
    sensorid = sensor_rangefinder_adr[rfid]
    objid = sensor_objid[sensorid]
    site_xmat = site_xmat_in[worldid, objid]

    pnt_out[worldid, rfid] = site_xpos_in[worldid, objid]
    vec_out[worldid, rfid] = ek.vec3(site_xmat[0, 2], site_xmat[1, 2], site_xmat[2, 2])


@ek.kernel
def _sensor_collision(
    ngeom: int,
    nxn_pairid: ek.array[ek.vec2i],
    contact_dist_in: ek.array[ek.float32],
    contact_pos_in: ek.array[ek.vec3],
    contact_frame_in: ek.array[ek.mat33],
    contact_geom_in: ek.array[ek.vec2i],
    contact_worldid_in: ek.array[ek.int32],
    contact_type_in: ek.array[ek.int32],
    contact_geomcollisionid_in: ek.array[ek.int32],
    nacon_in: ek.array[ek.int32],
    sensor_collision_out: ek.array4d[ek.float32],
):
    conid = ek.tid()
    if conid >= nacon_in[0]:
        return

    if (contact_type_in[conid] & ContactType.SENSOR) == 0:
        return

    geom = contact_geom_in[conid]
    geom0 = geom[0]
    geom1 = geom[1]
    pairid = (geom0 * (2 * ngeom - geom0 - 3)) // 2 + geom1 - 1
    if geom0 > geom1:
        pairid = (geom1 * (2 * ngeom - geom1 - 3)) // 2 + geom0 - 1

    worldid = contact_worldid_in[conid]
    collisionid = nxn_pairid[pairid][1]
    geomcollisionid = contact_geomcollisionid_in[conid]

    dist = contact_dist_in[conid]
    pos = contact_pos_in[conid]
    frame = contact_frame_in[conid]
    normal = ek.vec3(frame[0, 0], frame[0, 1], frame[0, 2])
    pnt1 = pos - 0.5 * dist * normal
    pnt2 = pos + 0.5 * dist * normal

    sensor_collision_out[worldid, collisionid, geomcollisionid, 0] = dist
    sensor_collision_out[worldid, collisionid, geomcollisionid, 1] = pnt1[0]
    sensor_collision_out[worldid, collisionid, geomcollisionid, 2] = pnt1[1]
    sensor_collision_out[worldid, collisionid, geomcollisionid, 3] = pnt1[2]
    sensor_collision_out[worldid, collisionid, geomcollisionid, 4] = pnt2[0]
    sensor_collision_out[worldid, collisionid, geomcollisionid, 5] = pnt2[1]
    sensor_collision_out[worldid, collisionid, geomcollisionid, 6] = pnt2[2]


@ek.kernel
def _contact_match(
    opt_cone: int,
    opt_contact_sensor_maxmatch: int,
    body_parentid: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    site_type: ek.array[ek.int32],
    site_size: ek.array[ek.vec3],
    sensor_objtype: ek.array[ek.int32],
    sensor_objid: ek.array[ek.int32],
    sensor_reftype: ek.array[ek.int32],
    sensor_refid: ek.array[ek.int32],
    sensor_intprm: ek.array2d[ek.int32],
    sensor_contact_adr: ek.array[ek.int32],
    site_xpos_in: ek.array2d[ek.vec3],
    site_xmat_in: ek.array2d[ek.mat33],
    contact_dist_in: ek.array[ek.float32],
    contact_pos_in: ek.array[ek.vec3],
    contact_frame_in: ek.array[ek.mat33],
    contact_friction_in: ek.array[vec5],
    contact_dim_in: ek.array[ek.int32],
    contact_geom_in: ek.array[ek.vec2i],
    contact_efc_address_in: ek.array2d[ek.int32],
    contact_worldid_in: ek.array[ek.int32],
    contact_type_in: ek.array[ek.int32],
    efc_force_in: ek.array2d[ek.float32],
    njmax_in: int,
    nacon_in: ek.array[ek.int32],
    sensor_contact_nmatch_out: ek.array2d[ek.int32],
    sensor_contact_matchid_out: ek.array3d[ek.int32],
    sensor_contact_criteria_out: ek.array3d[ek.float32],
    sensor_contact_direction_out: ek.array3d[ek.float32],
):
    contactsensorid, contactid = ek.tid()
    sensorid = sensor_contact_adr[contactsensorid]

    if contactid >= nacon_in[0]:
        return

    if (contact_type_in[contactid] & ContactType.CONSTRAINT) == 0:
        return

    objtype = sensor_objtype[sensorid]
    objid = sensor_objid[sensorid]
    reftype = sensor_reftype[sensorid]
    refid = sensor_refid[sensorid]
    reduce = sensor_intprm[sensorid, 1]
    worldid = contact_worldid_in[contactid]

    if objtype == ObjType.SITE:
        if not _inside_geom_strict(
            site_xpos_in[worldid, objid],
            site_xmat_in[worldid, objid],
            site_size[objid],
            site_type[objid],
            contact_pos_in[contactid],
        ):
            return

    direction = 1.0
    if objtype != ObjType.UNKNOWN or reftype != ObjType.UNKNOWN:
        geom = contact_geom_in[contactid]
        geom1 = geom[0]
        geom2 = geom[1]
        body1 = geom_bodyid[geom1]
        body2 = geom_bodyid[geom2]

        match11 = _check_contact_match(body_parentid, body1, geom1, objtype, objid)
        match12 = _check_contact_match(body_parentid, body2, geom2, objtype, objid)
        match21 = _check_contact_match(body_parentid, body1, geom1, reftype, refid)
        match22 = _check_contact_match(body_parentid, body2, geom2, reftype, refid)

        if not match11 and not match12:
            return
        if not match21 and not match22:
            return

        if objtype != ObjType.UNKNOWN and reftype != ObjType.UNKNOWN:
            regular = match11 and match22
            reverse = match12 and match21
            if not regular and not reverse:
                return
            if reverse and not regular:
                direction = -1.0
        elif objtype != ObjType.UNKNOWN:
            if not match11:
                direction = -1.0
        elif reftype != ObjType.UNKNOWN:
            if not match22:
                direction = -1.0

    row = sensor_contact_nmatch_out[worldid]
    contactmatchid = ek.intrinsic.atomic_add(row, contactsensorid, 1)
    if contactmatchid >= opt_contact_sensor_maxmatch:
        return

    sensor_contact_matchid_out[worldid, contactsensorid, contactmatchid] = contactid

    if reduce == 0:
        # Match slot order is otherwise the atomic_add return value. MUSA does
        # not issue those atomics in contactid order, so sort by contactid.
        sensor_contact_criteria_out[worldid, contactsensorid, contactmatchid] = ek.float32(contactid)
    elif reduce == 1:
        sensor_contact_criteria_out[worldid, contactsensorid, contactmatchid] = contact_dist_in[contactid]
    elif reduce == 2:
        force_magnitude = _contact_force_magnitude(
            opt_cone,
            contact_friction_in,
            contact_dim_in,
            contact_efc_address_in,
            efc_force_in,
            njmax_in,
            nacon_in,
            worldid,
            contactid,
        )
        sensor_contact_criteria_out[worldid, contactsensorid, contactmatchid] = -force_magnitude

    sensor_contact_direction_out[worldid, contactsensorid, contactmatchid] = direction


@ek.kernel
def _sensor_vel(
    body_rootid: ek.array[ek.int32],
    jnt_dofadr: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    cam_bodyid: ek.array[ek.int32],
    sensor_type: ek.array[ek.int32],
    sensor_datatype: ek.array[ek.int32],
    sensor_objtype: ek.array[ek.int32],
    sensor_objid: ek.array[ek.int32],
    sensor_reftype: ek.array[ek.int32],
    sensor_refid: ek.array[ek.int32],
    sensor_adr: ek.array[ek.int32],
    sensor_cutoff: ek.array[ek.float32],
    sensor_vel_adr: ek.array[ek.int32],
    qvel_in: ek.array2d[ek.float32],
    xpos_in: ek.array2d[ek.vec3],
    xmat_in: ek.array2d[ek.mat33],
    xipos_in: ek.array2d[ek.vec3],
    ximat_in: ek.array2d[ek.mat33],
    geom_xpos_in: ek.array2d[ek.vec3],
    geom_xmat_in: ek.array2d[ek.mat33],
    site_xpos_in: ek.array2d[ek.vec3],
    site_xmat_in: ek.array2d[ek.mat33],
    cam_xpos_in: ek.array2d[ek.vec3],
    cam_xmat_in: ek.array2d[ek.mat33],
    subtree_com_in: ek.array2d[ek.vec3],
    ten_velocity_in: ek.array2d[ek.float32],
    actuator_velocity_in: ek.array2d[ek.float32],
    cvel_in: ek.array2d[ek.spatial_vector],
    subtree_linvel_in: ek.array2d[ek.vec3],
    subtree_angmom_in: ek.array2d[ek.vec3],
    sensordata_out: ek.array2d[ek.float32],
):
    worldid, velid = ek.tid()
    sensorid = sensor_vel_adr[velid]
    sensortype = sensor_type[sensorid]
    objid = sensor_objid[sensorid]

    if sensortype == SensorType.VELOCIMETER:
        vec = _velocimeter(
            body_rootid,
            site_bodyid,
            site_xpos_in,
            site_xmat_in,
            subtree_com_in,
            cvel_in,
            worldid,
            objid,
        )
        _write_vec3_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, vec, sensordata_out, worldid)
    elif sensortype == SensorType.GYRO:
        vec = _gyro(site_bodyid, site_xmat_in, cvel_in, worldid, objid)
        _write_vec3_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, vec, sensordata_out, worldid)
    elif sensortype == SensorType.JOINTVEL:
        _write_scalar_2d(
            sensor_type,
            sensor_datatype,
            sensor_adr,
            sensor_cutoff,
            sensorid,
            qvel_in[worldid, jnt_dofadr[objid]],
            sensordata_out,
            worldid,
        )
    elif sensortype == SensorType.TENDONVEL:
        _write_scalar_2d(
            sensor_type,
            sensor_datatype,
            sensor_adr,
            sensor_cutoff,
            sensorid,
            ten_velocity_in[worldid, objid],
            sensordata_out,
            worldid,
        )
    elif sensortype == SensorType.ACTUATORVEL:
        _write_scalar_2d(
            sensor_type,
            sensor_datatype,
            sensor_adr,
            sensor_cutoff,
            sensorid,
            actuator_velocity_in[worldid, objid],
            sensordata_out,
            worldid,
        )
    elif sensortype == SensorType.BALLANGVEL:
        adr = jnt_dofadr[objid]
        vec = ek.vec3(qvel_in[worldid, adr], qvel_in[worldid, adr + 1], qvel_in[worldid, adr + 2])
        _write_vec3_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, vec, sensordata_out, worldid)
    elif sensortype == SensorType.FRAMELINVEL:
        vec = _frame_linvel(
            body_rootid,
            geom_bodyid,
            site_bodyid,
            cam_bodyid,
            xpos_in,
            xmat_in,
            xipos_in,
            ximat_in,
            geom_xpos_in,
            geom_xmat_in,
            site_xpos_in,
            site_xmat_in,
            cam_xpos_in,
            cam_xmat_in,
            subtree_com_in,
            cvel_in,
            worldid,
            objid,
            sensor_objtype[sensorid],
            sensor_refid[sensorid],
            sensor_reftype[sensorid],
        )
        _write_vec3_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, vec, sensordata_out, worldid)
    elif sensortype == SensorType.FRAMEANGVEL:
        vec = _frame_angvel(
            body_rootid,
            geom_bodyid,
            site_bodyid,
            cam_bodyid,
            xpos_in,
            xmat_in,
            xipos_in,
            ximat_in,
            geom_xpos_in,
            geom_xmat_in,
            site_xpos_in,
            site_xmat_in,
            cam_xpos_in,
            cam_xmat_in,
            subtree_com_in,
            cvel_in,
            worldid,
            objid,
            sensor_objtype[sensorid],
            sensor_refid[sensorid],
            sensor_reftype[sensorid],
        )
        _write_vec3_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, vec, sensordata_out, worldid)
    elif sensortype == SensorType.SUBTREELINVEL:
        _write_vec3_2d(
            sensor_type,
            sensor_datatype,
            sensor_adr,
            sensor_cutoff,
            sensorid,
            subtree_linvel_in[worldid, objid],
            sensordata_out,
            worldid,
        )
    elif sensortype == SensorType.SUBTREEANGMOM:
        _write_vec3_2d(
            sensor_type,
            sensor_datatype,
            sensor_adr,
            sensor_cutoff,
            sensorid,
            subtree_angmom_in[worldid, objid],
            sensordata_out,
            worldid,
        )


@ek.kernel
def _sensor_acc(
    opt_cone: int,
    body_rootid: ek.array[ek.int32],
    jnt_dofadr: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    cam_bodyid: ek.array[ek.int32],
    sensor_type: ek.array[ek.int32],
    sensor_datatype: ek.array[ek.int32],
    sensor_objtype: ek.array[ek.int32],
    sensor_objid: ek.array[ek.int32],
    sensor_intprm: ek.array2d[ek.int32],
    sensor_dim: ek.array[ek.int32],
    sensor_adr: ek.array[ek.int32],
    sensor_cutoff: ek.array[ek.float32],
    sensor_acc_adr: ek.array[ek.int32],
    sensor_adr_to_contact_adr: ek.array[ek.int32],
    xpos_in: ek.array2d[ek.vec3],
    xipos_in: ek.array2d[ek.vec3],
    geom_xpos_in: ek.array2d[ek.vec3],
    site_xpos_in: ek.array2d[ek.vec3],
    site_xmat_in: ek.array2d[ek.mat33],
    cam_xpos_in: ek.array2d[ek.vec3],
    subtree_com_in: ek.array2d[ek.vec3],
    cvel_in: ek.array2d[ek.spatial_vector],
    actuator_force_in: ek.array2d[ek.float32],
    qfrc_actuator_in: ek.array2d[ek.float32],
    cacc_in: ek.array2d[ek.spatial_vector],
    cfrc_int_in: ek.array2d[ek.spatial_vector],
    contact_dist_in: ek.array[ek.float32],
    contact_pos_in: ek.array[ek.vec3],
    contact_frame_in: ek.array[ek.mat33],
    contact_friction_in: ek.array[vec5],
    contact_dim_in: ek.array[ek.int32],
    contact_efc_address_in: ek.array2d[ek.int32],
    efc_force_in: ek.array2d[ek.float32],
    njmax_in: int,
    nacon_in: ek.array[ek.int32],
    sensor_contact_nmatch_in: ek.array2d[ek.int32],
    sensor_contact_matchid_in: ek.array3d[ek.int32],
    sensor_contact_direction_in: ek.array3d[ek.float32],
    sensordata_out: ek.array2d[ek.float32],
):
    worldid, accid = ek.tid()
    sensorid = sensor_acc_adr[accid]
    sensortype = sensor_type[sensorid]
    objid = sensor_objid[sensorid]

    if sensortype == SensorType.CONTACT:
        dataspec = sensor_intprm[sensorid, 0]
        dim = sensor_dim[sensorid]
        reduce = sensor_intprm[sensorid, 1]
        found = (dataspec & 1) != 0
        force = (dataspec & 2) != 0
        torque = (dataspec & 4) != 0
        dist = (dataspec & 8) != 0
        pos = (dataspec & 16) != 0
        normal = (dataspec & 32) != 0
        tangent = (dataspec & 64) != 0

        size = 0
        if found:
            size += 1
        if force:
            size += 3
        if torque:
            size += 3
        if dist:
            size += 1
        if pos:
            size += 3
        if normal:
            size += 3
        if tangent:
            size += 3

        num = dim // size
        adr = sensor_adr[sensorid]
        contactsensorid = sensor_adr_to_contact_adr[sensorid]
        nmatch = sensor_contact_nmatch_in[worldid, contactsensorid]

        if reduce == 3:
            net_pos = ek.vec3(0.0, 0.0, 0.0)
            net_force = ek.vec3(0.0, 0.0, 0.0)
            net_torque = ek.vec3(0.0, 0.0, 0.0)
            total_force_magnitude = 0.0
            for i in range(nmatch):
                cid = sensor_contact_matchid_in[worldid, contactsensorid, i]
                direction = sensor_contact_direction_in[worldid, contactsensorid, i]
                contact_forcetorque = _contact_force6(
                    opt_cone,
                    contact_friction_in,
                    contact_dim_in,
                    contact_efc_address_in,
                    efc_force_in,
                    njmax_in,
                    nacon_in,
                    worldid,
                    cid,
                )
                force_local_unsigned = _top3(contact_forcetorque)
                weight = _norm3_sensor(force_local_unsigned)
                contact_pos = contact_pos_in[cid]
                net_pos = net_pos + weight * contact_pos
                total_force_magnitude += weight

                force_local = direction * force_local_unsigned
                torque_local = direction * _bottom3(contact_forcetorque)
                frame_t = ek.math.transpose(contact_frame_in[cid])
                force_global = frame_t @ force_local
                torque_global = frame_t @ torque_local
                net_force = net_force + force_global
                net_torque = net_torque + torque_global + ek.math.cross(contact_pos, force_global)

            denom = total_force_magnitude
            if denom < MJ_MINVAL:
                denom = MJ_MINVAL
            net_pos = net_pos / denom
            net_torque = net_torque - ek.math.cross(net_pos, net_force)

            adr_slot = adr
            if found:
                sensordata_out[worldid, adr_slot] = float(nmatch)
                adr_slot += 1
            if force:
                sensordata_out[worldid, adr_slot] = net_force[0]
                sensordata_out[worldid, adr_slot + 1] = net_force[1]
                sensordata_out[worldid, adr_slot + 2] = net_force[2]
                adr_slot += 3
            if torque:
                sensordata_out[worldid, adr_slot] = net_torque[0]
                sensordata_out[worldid, adr_slot + 1] = net_torque[1]
                sensordata_out[worldid, adr_slot + 2] = net_torque[2]
                adr_slot += 3
            if dist:
                sensordata_out[worldid, adr_slot] = 0.0
                adr_slot += 1
            if pos:
                sensordata_out[worldid, adr_slot] = net_pos[0]
                sensordata_out[worldid, adr_slot + 1] = net_pos[1]
                sensordata_out[worldid, adr_slot + 2] = net_pos[2]
                adr_slot += 3
            if normal:
                sensordata_out[worldid, adr_slot] = 1.0
                sensordata_out[worldid, adr_slot + 1] = 0.0
                sensordata_out[worldid, adr_slot + 2] = 0.0
                adr_slot += 3
            if tangent:
                sensordata_out[worldid, adr_slot] = 0.0
                sensordata_out[worldid, adr_slot + 1] = 1.0
                sensordata_out[worldid, adr_slot + 2] = 0.0
        else:
            nslots = nmatch
            if nslots > num:
                nslots = num
            for i in range(nslots):
                cid = sensor_contact_matchid_in[worldid, contactsensorid, i]
                direction = sensor_contact_direction_in[worldid, contactsensorid, i]
                adr_slot = adr + i * size

                if found:
                    sensordata_out[worldid, adr_slot] = float(nmatch)
                    adr_slot += 1
                contact_forcetorque = ek.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                if force or torque:
                    contact_forcetorque = _contact_force6(
                        opt_cone,
                        contact_friction_in,
                        contact_dim_in,
                        contact_efc_address_in,
                        efc_force_in,
                        njmax_in,
                        nacon_in,
                        worldid,
                        cid,
                    )
                if force:
                    sensordata_out[worldid, adr_slot] = contact_forcetorque[0]
                    sensordata_out[worldid, adr_slot + 1] = contact_forcetorque[1]
                    sensordata_out[worldid, adr_slot + 2] = direction * contact_forcetorque[2]
                    adr_slot += 3
                if torque:
                    sensordata_out[worldid, adr_slot] = contact_forcetorque[3]
                    sensordata_out[worldid, adr_slot + 1] = contact_forcetorque[4]
                    sensordata_out[worldid, adr_slot + 2] = direction * contact_forcetorque[5]
                    adr_slot += 3
                if dist:
                    sensordata_out[worldid, adr_slot] = contact_dist_in[cid]
                    adr_slot += 1
                if pos:
                    contact_pos = contact_pos_in[cid]
                    sensordata_out[worldid, adr_slot] = contact_pos[0]
                    sensordata_out[worldid, adr_slot + 1] = contact_pos[1]
                    sensordata_out[worldid, adr_slot + 2] = contact_pos[2]
                    adr_slot += 3
                if normal:
                    frame = contact_frame_in[cid]
                    sensordata_out[worldid, adr_slot] = direction * frame[0, 0]
                    sensordata_out[worldid, adr_slot + 1] = direction * frame[0, 1]
                    sensordata_out[worldid, adr_slot + 2] = direction * frame[0, 2]
                    adr_slot += 3
                if tangent:
                    frame = contact_frame_in[cid]
                    sensordata_out[worldid, adr_slot] = direction * frame[1, 0]
                    sensordata_out[worldid, adr_slot + 1] = direction * frame[1, 1]
                    sensordata_out[worldid, adr_slot + 2] = direction * frame[1, 2]

            for i in range(nmatch, num):
                for j in range(size):
                    sensordata_out[worldid, adr + i * size + j] = 0.0
    elif sensortype == SensorType.ACCELEROMETER:
        vec = _accelerometer(
            body_rootid,
            site_bodyid,
            site_xpos_in,
            site_xmat_in,
            subtree_com_in,
            cvel_in,
            cacc_in,
            worldid,
            objid,
        )
        _write_vec3_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, vec, sensordata_out, worldid)
    elif sensortype == SensorType.FORCE:
        vec = _force_sensor(site_bodyid, site_xmat_in, cfrc_int_in, worldid, objid)
        _write_vec3_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, vec, sensordata_out, worldid)
    elif sensortype == SensorType.TORQUE:
        vec = _torque_sensor(body_rootid, site_bodyid, site_xpos_in, site_xmat_in, subtree_com_in, cfrc_int_in, worldid, objid)
        _write_vec3_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, vec, sensordata_out, worldid)
    elif sensortype == SensorType.ACTUATORFRC:
        _write_scalar_2d(
            sensor_type,
            sensor_datatype,
            sensor_adr,
            sensor_cutoff,
            sensorid,
            actuator_force_in[worldid, objid],
            sensordata_out,
            worldid,
        )
    elif sensortype == SensorType.JOINTACTFRC:
        _write_scalar_2d(
            sensor_type,
            sensor_datatype,
            sensor_adr,
            sensor_cutoff,
            sensorid,
            qfrc_actuator_in[worldid, jnt_dofadr[objid]],
            sensordata_out,
            worldid,
        )
    elif sensortype == SensorType.FRAMELINACC:
        vec = _framelinacc(
            body_rootid,
            geom_bodyid,
            site_bodyid,
            cam_bodyid,
            xpos_in,
            xipos_in,
            geom_xpos_in,
            site_xpos_in,
            cam_xpos_in,
            subtree_com_in,
            cvel_in,
            cacc_in,
            worldid,
            objid,
            sensor_objtype[sensorid],
        )
        _write_vec3_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, vec, sensordata_out, worldid)
    elif sensortype == SensorType.FRAMEANGACC:
        vec = _frameangacc(geom_bodyid, site_bodyid, cam_bodyid, cacc_in, worldid, objid, sensor_objtype[sensorid])
        _write_vec3_2d(sensor_type, sensor_datatype, sensor_adr, sensor_cutoff, sensorid, vec, sensordata_out, worldid)


@ek.kernel
def _preprocess_tactile_contacts(
    body_weldid: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    contact_geom_in: ek.array[ek.vec2i],
    contact_worldid_in: ek.array[ek.int32],
    nacon_in: ek.array[ek.int32],
    weld_geom_count_out: ek.array2d[ek.int32],
    weld_geom_list_out: ek.array3d[ek.int32],
):
    conid = ek.tid()
    ncon = nacon_in[0]
    if conid >= ncon:
        return

    worldid = contact_worldid_in[conid]
    contact_geom = contact_geom_in[conid]
    geom1 = contact_geom[0]
    geom2 = contact_geom[1]
    weld1 = body_weldid[geom_bodyid[geom1]]
    weld2 = body_weldid[geom_bodyid[geom2]]

    row = weld_geom_count_out[worldid]
    idx1 = ek.intrinsic.atomic_add(row, weld1, 1)
    if idx1 < 50:
        weld_geom_list_out[worldid, weld1, idx1] = geom2

    idx2 = ek.intrinsic.atomic_add(row, weld2, 1)
    if idx2 < 50:
        weld_geom_list_out[worldid, weld2, idx2] = geom1


def _assert_prefix(name: str, actual: list[int], expected: list[int]) -> None:
    prefix = actual[: len(expected)]
    if prefix != expected:
        raise AssertionError(f"{name} expected prefix {expected}, got {prefix}; full={actual}")






@ek.kernel
def _limit_frc(
    sensor_type: ek.array[ek.int32],
    sensor_datatype: ek.array[ek.int32],
    sensor_objid: ek.array[ek.int32],
    sensor_adr: ek.array[ek.int32],
    sensor_cutoff: ek.array[ek.float32],
    sensor_limitfrc_adr: ek.array[ek.int32],
    ne_in: ek.array[ek.int32],
    nf_in: ek.array[ek.int32],
    nl_in: ek.array[ek.int32],
    efc_type_in: ek.array2d[ek.int32],
    efc_id_in: ek.array2d[ek.int32],
    efc_force_in: ek.array2d[ek.float32],
    sensordata_out: ek.array2d[ek.float32],
):
    worldid, efcid, limitfrcid = ek.tid()

    limit_start = ne_in[worldid] + nf_in[worldid]
    limit_end = limit_start + nl_in[worldid]
    if efcid < limit_start or efcid >= limit_end:
        return

    sensorid = sensor_limitfrc_adr[limitfrcid]
    if efc_id_in[worldid, efcid] != sensor_objid[sensorid]:
        return

    efc_type = efc_type_in[worldid, efcid]
    if efc_type != 3 and efc_type != 4:
        return

    _write_scalar_2d(
        sensor_type,
        sensor_datatype,
        sensor_adr,
        sensor_cutoff,
        sensorid,
        efc_force_in[worldid, efcid],
        sensordata_out,
        worldid,
    )


@ek.kernel
def _limit_pos(
    sensor_type: ek.array[ek.int32],
    sensor_datatype: ek.array[ek.int32],
    sensor_objid: ek.array[ek.int32],
    sensor_adr: ek.array[ek.int32],
    sensor_cutoff: ek.array[ek.float32],
    sensor_limitpos_adr: ek.array[ek.int32],
    ne_in: ek.array[ek.int32],
    nf_in: ek.array[ek.int32],
    nl_in: ek.array[ek.int32],
    efc_type_in: ek.array2d[ek.int32],
    efc_id_in: ek.array2d[ek.int32],
    efc_pos_in: ek.array2d[ek.float32],
    efc_margin_in: ek.array2d[ek.float32],
    sensordata_out: ek.array2d[ek.float32],
):
    worldid, efcid, limitposid = ek.tid()

    limit_start = ne_in[worldid] + nf_in[worldid]
    limit_end = limit_start + nl_in[worldid]
    if efcid < limit_start or efcid >= limit_end:
        return

    sensorid = sensor_limitpos_adr[limitposid]
    if efc_id_in[worldid, efcid] != sensor_objid[sensorid]:
        return

    efc_type = efc_type_in[worldid, efcid]
    if efc_type != 3 and efc_type != 4:
        return

    _write_scalar_2d(
        sensor_type,
        sensor_datatype,
        sensor_adr,
        sensor_cutoff,
        sensorid,
        efc_pos_in[worldid, efcid] - efc_margin_in[worldid, efcid],
        sensordata_out,
        worldid,
    )


@ek.kernel
def _limit_vel(
    sensor_type: ek.array[ek.int32],
    sensor_datatype: ek.array[ek.int32],
    sensor_objid: ek.array[ek.int32],
    sensor_adr: ek.array[ek.int32],
    sensor_cutoff: ek.array[ek.float32],
    sensor_limitvel_adr: ek.array[ek.int32],
    ne_in: ek.array[ek.int32],
    nf_in: ek.array[ek.int32],
    nl_in: ek.array[ek.int32],
    efc_type_in: ek.array2d[ek.int32],
    efc_id_in: ek.array2d[ek.int32],
    efc_vel_in: ek.array2d[ek.float32],
    sensordata_out: ek.array2d[ek.float32],
):
    worldid, efcid, limitvelid = ek.tid()

    limit_start = ne_in[worldid] + nf_in[worldid]
    limit_end = limit_start + nl_in[worldid]
    if efcid < limit_start or efcid >= limit_end:
        return

    sensorid = sensor_limitvel_adr[limitvelid]
    if efc_id_in[worldid, efcid] != sensor_objid[sensorid]:
        return

    efc_type = efc_type_in[worldid, efcid]
    if efc_type != 3 and efc_type != 4:
        return

    _write_scalar_2d(
        sensor_type,
        sensor_datatype,
        sensor_adr,
        sensor_cutoff,
        sensorid,
        efc_vel_in[worldid, efcid],
        sensordata_out,
        worldid,
    )


@ek.kernel
def _tendon_actuator_force(
    actuator_trntype: ek.array[ek.int32],
    actuator_trnid: ek.array[ek.vec2i],
    sensor_objid: ek.array[ek.int32],
    sensor_adr: ek.array[ek.int32],
    sensor_tendonactfrc_adr: ek.array[ek.int32],
    actuator_force_in: ek.array2d[ek.float32],
    sensordata_out: ek.array2d[ek.float32],
):
    worldid, tenactfrcid, actid = ek.tid()
    sensorid = sensor_tendonactfrc_adr[tenactfrcid]
    trnid = actuator_trnid[actid]

    if actuator_trntype[actid] != TrnType.TENDON:
        return
    if trnid[0] != sensor_objid[sensorid]:
        return

    row = sensordata_out[worldid]
    ek.intrinsic.atomic_add(row, sensor_adr[sensorid], actuator_force_in[worldid, actid])


@ek.kernel
def _sensor_touch(
    opt_cone: int,
    geom_bodyid: ek.array[ek.int32],
    site_type: ek.array[ek.int32],
    site_bodyid: ek.array[ek.int32],
    site_size: ek.array[ek.vec3],
    sensor_objid: ek.array[ek.int32],
    sensor_adr: ek.array[ek.int32],
    sensor_touch_adr: ek.array[ek.int32],
    site_xpos_in: ek.array2d[ek.vec3],
    site_xmat_in: ek.array2d[ek.mat33],
    contact_pos_in: ek.array[ek.vec3],
    contact_frame_in: ek.array[ek.mat33],
    contact_dim_in: ek.array[ek.int32],
    contact_geom_in: ek.array[ek.vec2i],
    contact_efc_address_in: ek.array2d[ek.int32],
    contact_worldid_in: ek.array[ek.int32],
    efc_force_in: ek.array2d[ek.float32],
    nacon_in: ek.array[ek.int32],
    sensordata_out: ek.array2d[ek.float32],
):
    conid, sensortouchadrid = ek.tid()
    if conid >= nacon_in[0]:
        return

    sensorid = sensor_touch_adr[sensortouchadrid]
    objid = sensor_objid[sensorid]
    bodyid = site_bodyid[objid]
    geom = contact_geom_in[conid]
    conbody0 = geom_bodyid[geom[0]]
    conbody1 = geom_bodyid[geom[1]]
    if bodyid != conbody0 and bodyid != conbody1:
        return

    worldid = contact_worldid_in[conid]
    efc_address0 = contact_efc_address_in[conid, 0]
    if efc_address0 < 0:
        return

    normalforce = efc_force_in[worldid, efc_address0]
    if opt_cone == ConeType.PYRAMIDAL and contact_dim_in[conid] == 3:
        normalforce += efc_force_in[worldid, contact_efc_address_in[conid, 1]]
        normalforce += efc_force_in[worldid, contact_efc_address_in[conid, 2]]
        normalforce += efc_force_in[worldid, contact_efc_address_in[conid, 3]]

    if normalforce <= 0.0:
        return

    rel = contact_pos_in[conid] - site_xpos_in[worldid, objid]
    local_pos = ek.math.transpose(site_xmat_in[worldid, objid]) @ rel
    if not _sensor_touch_site_contains(site_type[objid], site_size[objid], local_pos):
        return

    row = sensordata_out[worldid]
    ek.intrinsic.atomic_add(row, sensor_adr[sensorid], normalforce)


@ek.kernel
def _sensor_tactile(
    body_rootid: ek.array[ek.int32],
    body_weldid: ek.array[ek.int32],
    geom_type: ek.array[ek.int32],
    geom_bodyid: ek.array[ek.int32],
    geom_size: ek.array2d[ek.vec3],
    mesh_vertadr: ek.array[ek.int32],
    mesh_vertnum: ek.array[ek.int32],
    mesh_normaladr: ek.array[ek.int32],
    mesh_normalnum: ek.array[ek.int32],
    mesh_vert: ek.array[ek.vec3],
    mesh_normal: ek.array[ek.vec3],
    mesh_quat: ek.array[ek.quat],
    sensor_objid: ek.array[ek.int32],
    sensor_refid: ek.array[ek.int32],
    sensor_dim: ek.array[ek.int32],
    sensor_adr: ek.array[ek.int32],
    taxel_vertadr: ek.array[ek.int32],
    taxel_sensorid: ek.array[ek.int32],
    geom_xpos_in: ek.array2d[ek.vec3],
    geom_xmat_in: ek.array2d[ek.mat33],
    subtree_com_in: ek.array2d[ek.vec3],
    cvel_in: ek.array2d[ek.spatial_vector],
    weld_geom_count_in: ek.array2d[ek.int32],
    weld_geom_list_in: ek.array3d[ek.int32],
    sensordata_out: ek.array2d[ek.float32],
):
    worldid, taxelid = ek.tid()
    sensorid = taxel_sensorid[taxelid]
    meshid = sensor_objid[sensorid]
    parent_geom = sensor_refid[sensorid]
    parent_body = geom_bodyid[parent_geom]
    parent_weld = body_weldid[parent_body]

    geom_count = weld_geom_count_in[worldid, parent_weld]
    if geom_count == 0:
        return

    vertid = taxel_vertadr[taxelid] - mesh_vertadr[meshid]
    pos = mesh_vert[vertid + mesh_vertadr[meshid]]
    xpos = geom_xmat_in[worldid, parent_geom] @ pos + geom_xpos_in[worldid, parent_geom]

    has_frame = mesh_normalnum[meshid] == 3 * mesh_vertnum[meshid]
    normal_stride = 1
    if has_frame:
        normal_stride = 3
    offset = mesh_normaladr[meshid] + normal_stride * vertid
    quat = mesh_quat[meshid]
    tang1 = ek.vec3(0.0, 0.0, 0.0)
    tang2 = ek.vec3(0.0, 0.0, 0.0)
    if has_frame:
        tang1 = _rot_vec_quat_wxyz_sensor(mesh_normal[offset + 1], quat)
        tang2 = _rot_vec_quat_wxyz_sensor(mesh_normal[offset + 2], quat)

    for g in range(50):
        if g >= geom_count:
            break

        geom = weld_geom_list_in[worldid, parent_weld, g]
        if geom < 0:
            continue

        is_dup = False
        for j in range(g):
            if weld_geom_list_in[worldid, parent_weld, j] == geom:
                is_dup = True
                break
        if is_dup:
            continue

        if geom_type[geom] != GeomType.BOX:
            continue

        body = geom_bodyid[geom]
        tmp = xpos - geom_xpos_in[worldid, geom]
        lpos = ek.math.transpose(geom_xmat_in[worldid, geom]) @ tmp
        depth = _box_sdf_sensor(lpos, geom_size[worldid % geom_size.shape[0], geom])
        if depth > 0.0:
            depth = 0.0
        if depth >= 0.0:
            continue

        vel_sensor = _transform_spatial_tactile(
            cvel_in[worldid, parent_weld],
            xpos - subtree_com_in[worldid, body_rootid[parent_weld]],
        )
        vel_other = _transform_spatial_tactile(
            cvel_in[worldid, body],
            geom_xpos_in[worldid, geom] - subtree_com_in[worldid, body_rootid[body]],
        )
        vel_rel = vel_sensor - vel_other

        force0 = -depth
        force1 = 0.0
        force2 = 0.0
        if has_frame:
            force1 = ek.math.abs(ek.math.dot(vel_rel, tang1))
            force2 = ek.math.abs(ek.math.dot(vel_rel, tang2))

        dim = sensor_dim[sensorid] // 3
        row = sensordata_out[worldid]
        ek.intrinsic.atomic_max(row, sensor_adr[sensorid] + vertid, force0)
        ek.intrinsic.atomic_add(row, sensor_adr[sensorid] + dim + vertid, force1)
        ek.intrinsic.atomic_add(row, sensor_adr[sensorid] + 2 * dim + vertid, force2)

@ek.kernel
def _tendon_actuator_force_cutoff(
    sensor_type: ek.array[ek.int32],
    sensor_datatype: ek.array[ek.int32],
    sensor_adr: ek.array[ek.int32],
    sensor_cutoff: ek.array[ek.float32],
    sensor_tendonactfrc_adr: ek.array[ek.int32],
    sensordata_in: ek.array2d[ek.float32],
    sensordata_out: ek.array2d[ek.float32],
):
    worldid, tenactfrcid = ek.tid()
    sensorid = sensor_tendonactfrc_adr[tenactfrcid]
    adr = sensor_adr[sensorid]
    val = sensordata_in[worldid, adr]
    _write_scalar_2d(
        sensor_type,
        sensor_datatype,
        sensor_adr,
        sensor_cutoff,
        sensorid,
        val,
        sensordata_out,
        worldid,
    )


_SENSOR_POS_SUPPORTED = frozenset(
    {
        SensorType.MAGNETOMETER,
        SensorType.CAMPROJECTION,
        SensorType.JOINTPOS,
        SensorType.TENDONPOS,
        SensorType.ACTUATORPOS,
        SensorType.BALLQUAT,
        SensorType.FRAMEPOS,
        SensorType.FRAMEQUAT,
        SensorType.FRAMEXAXIS,
        SensorType.FRAMEYAXIS,
        SensorType.FRAMEZAXIS,
        SensorType.SUBTREECOM,
        SensorType.INSIDESITE,
        SensorType.RANGEFINDER,
        SensorType.GEOMDIST,
        SensorType.GEOMNORMAL,
        SensorType.GEOMFROMTO,
        SensorType.E_POTENTIAL,
        SensorType.E_KINETIC,
        SensorType.CLOCK,
    }
)
_SENSOR_POS_RANGEFINDER = frozenset({SensorType.RANGEFINDER})
_SENSOR_POS_COLLISION = frozenset({SensorType.GEOMDIST, SensorType.GEOMNORMAL, SensorType.GEOMFROMTO})
_SENSOR_LIMIT_POS_SUPPORTED = frozenset({SensorType.JOINTLIMITPOS, SensorType.TENDONLIMITPOS})

_SENSOR_VEL_SUPPORTED = frozenset(
    {
        SensorType.VELOCIMETER,
        SensorType.GYRO,
        SensorType.JOINTVEL,
        SensorType.TENDONVEL,
        SensorType.ACTUATORVEL,
        SensorType.BALLANGVEL,
        SensorType.FRAMELINVEL,
        SensorType.FRAMEANGVEL,
        SensorType.SUBTREELINVEL,
        SensorType.SUBTREEANGMOM,
        SensorType.USER,
    }
)
_SENSOR_LIMIT_VEL_SUPPORTED = frozenset({SensorType.JOINTLIMITVEL, SensorType.TENDONLIMITVEL})

_SENSOR_ACC_STAGE_SUPPORTED = frozenset(
    {
        SensorType.TOUCH,
        SensorType.CONTACT,
        SensorType.TACTILE,
        SensorType.ACTUATORFRC,
        SensorType.JOINTACTFRC,
        SensorType.TENDONACTFRC,
        SensorType.JOINTLIMITFRC,
        SensorType.TENDONLIMITFRC,
        SensorType.ACCELEROMETER,
        SensorType.FORCE,
        SensorType.TORQUE,
        SensorType.FRAMELINACC,
        SensorType.FRAMEANGACC,
    }
)
_SENSOR_ACC_KERNEL_TYPES = frozenset(
    {SensorType.CONTACT, SensorType.ACTUATORFRC, SensorType.JOINTACTFRC, SensorType.ACCELEROMETER}
)
_SENSOR_TOUCH_SUPPORTED = frozenset({SensorType.TOUCH})
_SENSOR_TENDONACTFRC_SUPPORTED = frozenset({SensorType.TENDONACTFRC})
_SENSOR_LIMIT_FRC_SUPPORTED = frozenset({SensorType.JOINTLIMITFRC, SensorType.TENDONLIMITFRC})
_EMPTY_SENSOR_TYPES = frozenset()


def _runtime_device(d: Data) -> str:
    device = getattr(d.qpos, "device", None)
    if device is None:
        raise ValueError("d.qpos.device is required by the formal sensor runtime")
    return str(device)


def _array_size(value: object | None) -> int:
    if value is None:
        return 0
    if hasattr(value, "size"):
        return int(getattr(value, "size"))
    return len(value)  # type: ignore[arg-type]


def _as_quat_array(value: object | None, *, device: str, name: str) -> object:
    if value is None:
        raise ValueError(f"{name} is required by the sensor_pos quaternion ABI")
    if not isinstance(value, ek.EkArray):
        raise TypeError(f"{name} must be an Ektro array in the formal sensor runtime")
    if getattr(value, "dtype", None) != ek.quat:
        raise TypeError(f"{name} must have dtype ek.quat in the formal sensor runtime")
    if str(getattr(value, "device", None)) != device:
        raise ValueError(f"{name} must be on runtime device {device}")
    return value


def _sensor_types_for_ids(m: Model, sensor_ids: object | None, stage: str) -> frozenset[int]:
    if _array_size(sensor_ids) == 0:
        return _EMPTY_SENSOR_TYPES
    plan = getattr(m, "_static_model_metadata", None)
    if plan is None:
        raise ValueError("Model._static_model_metadata is required by the formal sensor runtime")
    if stage == "sensor_pos":
        return plan.sensor_pos_types
    if stage == "sensor_pos limit":
        return plan.sensor_limitpos_types
    if stage == "sensor_vel":
        return plan.sensor_vel_types
    if stage == "sensor_vel limit":
        return plan.sensor_limitvel_types
    if stage == "sensor_acc":
        return plan.sensor_acc_types
    if stage == "sensor_acc touch":
        return plan.sensor_touch_types
    if stage == "sensor_acc tendon actuator force":
        return plan.sensor_tendonactfrc_types
    if stage == "sensor_acc limit force":
        return plan.sensor_limitfrc_types
    raise ValueError(f"unknown sensor runtime stage {stage!r}")


def _validate_stage_types(
    m: Model,
    sensor_ids: object | None,
    allowed: frozenset[int],
    stage: str,
) -> set[int]:
    types = _sensor_types_for_ids(m, sensor_ids, stage)
    for sensor_type in types:
        if sensor_type not in allowed:
            raise NotImplementedError(f"{stage} unsupported sensor type: {sensor_type}")
    return types


def _sensor_disabled(m: Model) -> bool:
    return bool(int(m.opt.disableflags) & int(DisableBit.SENSOR))


_BOOL_DTYPE = ek.normalize_dtype(bool)


def _sensorized(m: Model) -> bool:
    return int(m.nsensor) > 0 or int(m.nsensordata) > 0




def _sensor_contact_route(m: Model) -> tuple[int, int, bool] | None:
    plan = getattr(m, "_static_model_metadata", None)
    if plan is None:
        raise ValueError("Model._static_model_metadata is required by sensor workspace planning")
    if not _sensorized(m) or not (plan.sensor_acc_types & _SENSOR_ACC_KERNEL_TYPES):
        return None
    is_contact = SensorType.CONTACT in plan.sensor_acc_types
    contact_count = max(1, int(m.nsensorcontact))
    maxmatch = MAX_CONTACT_MATCH
    return contact_count, maxmatch, is_contact












def _require_sensordata(d: Data, stage: str) -> None:
    if d.sensordata is None:
        raise ValueError(f"d.sensordata is required by {stage}")


def _require_energy(d: Data, stage: str) -> None:
    if d.energy is None:
        raise ValueError(f"d.energy is required by {stage}")


def _run_sensor_callback(m: Model, d: Data, stage: Stage) -> None:
    callback = m.callback.sensor
    if callback is None:
        return
    callback(m, d, stage)


def _require_efc_fields(d: Data, stage: str, fields: tuple[str, ...]) -> None:
    if d.efc is None:
        raise ValueError(f"d.efc is required by {stage}")
    for field in fields:
        if getattr(d.efc, field, None) is None:
            raise ValueError(f"d.efc.{field} is required by {stage}")


def _require_contact_fields(d: Data, stage: str, fields: tuple[str, ...]) -> None:
    if d.contact is None:
        raise ValueError(f"d.contact is required by {stage}")
    for field in fields:
        if getattr(d.contact, field, None) is None:
            raise ValueError(f"d.contact.{field} is required by {stage}")


def _require_data_fields(d: Data, stage: str, fields: tuple[str, ...]) -> None:
    for field in fields:
        if getattr(d, field, None) is None:
            raise ValueError(f"d.{field} is required by {stage}")


def _require_model_fields(m: Model, stage: str, fields: tuple[str, ...]) -> None:
    for field in fields:
        if getattr(m, field, None) is None:
            raise ValueError(f"m.{field} is required by {stage}")


def _mul_m_for_energy(m: Model, d: Data, device: str) -> object:
    nworld = int(d.nworld)
    mv = ek.zeros((nworld, int(m.nv)), dtype=ek.float32, device=device)
    support.mul_m(m, d, mv, d.qvel)
    return mv




def _apply_sensor_delay_core(m: Model, d: Data, sensor_ids: object | None, fresh) -> None:
    if int(m.nhistory) == 0 or _array_size(sensor_ids) == 0:
        return
    if d.history is None:
        raise ValueError("d.history is required by sensor history delay")

    device = _runtime_device(d)
    ek.copy(fresh, d.sensordata)
    dim = (int(d.nworld), _array_size(sensor_ids))
    ek.launch(
        history._apply_sensor_delay_kernel,
        args=[
            m.sensor_dim,
            m.sensor_adr,
            m.sensor_history,
            m.sensor_historyadr,
            m.sensor_delay,
            m.sensor_interval,
            d.time,
            d.history,
            sensor_ids,
            d.sensordata,
        ],
        device=device,
        dim=dim,
    )
    ek.launch(
        history._insert_sensor_history_stage,
        args=[
            m.sensor_dim,
            m.sensor_adr,
            m.sensor_history,
            m.sensor_historyadr,
            m.sensor_delay,
            m.sensor_interval,
            d.time,
            fresh,
            sensor_ids,
            d.history,
        ],
        device=device,
        dim=dim,
    )


def _apply_sensor_delay(m: Model, d: Data, sensor_ids: object | None) -> None:
    if int(m.nhistory) == 0 or _array_size(sensor_ids) == 0:
        return
    _apply_sensor_delay_core(m, d, sensor_ids, ek.zeros_like(d.sensordata))




def _prepare_sensor_collision_core(m: Model, d: Data, *, device: str, nworld: int, sensor_collision) -> object:
    collision_size = int(getattr(m, "nsensorcollision", 0))
    ek.fill(sensor_collision, 1.0e32)
    if collision_size <= 0 or int(d.naconmax) <= 0:
        return sensor_collision

    _require_contact_fields(
        d,
        "sensor_pos geom collision",
        ("dist", "pos", "frame", "geom", "worldid", "type", "geomcollisionid"),
    )
    _require_data_fields(d, "sensor_pos geom collision", ("nacon",))
    ek.launch(
        _sensor_collision,
        args=[
            int(m.ngeom),
            m.nxn_pairid,
            d.contact.dist,
            d.contact.pos,
            d.contact.frame,
            d.contact.geom,
            d.contact.worldid,
            d.contact.type,
            d.contact.geomcollisionid,
            d.nacon,
            sensor_collision,
        ],
        device=device,
        dim=int(d.naconmax),
    )
    return sensor_collision


def _prepare_sensor_collision(m: Model, d: Data, *, device: str, nworld: int) -> object:
    collision_size = int(getattr(m, "nsensorcollision", 0))
    scratch = ek.full(
        (nworld, max(1, collision_size), 8, 7),
        1.0e32,
        dtype=ek.float32,
        device=device,
    )
    return _prepare_sensor_collision_core(
        m,
        d,
        device=device,
        nworld=nworld,
        sensor_collision=scratch,
    )




def _prepare_rangefinder_dist_core(
    m: Model,
    d: Data,
    *,
    device: str,
    nworld: int,
    rangefinder_dist,
    rangefinder_pnt,
    rangefinder_vec,
    rangefinder_geomid,
    rangefinder_normal,
) -> object:
    rangefinder_count = int(getattr(m, "nrangefinder", 0))
    rangefinder_adr_size = _array_size(m.sensor_rangefinder_adr)
    if rangefinder_count <= 0 and rangefinder_adr_size <= 0:
        ek.fill(rangefinder_dist, 0.0)
        return rangefinder_dist

    if rangefinder_count <= 0 or rangefinder_adr_size != rangefinder_count:
        raise ValueError("m.nrangefinder must match len(m.sensor_rangefinder_adr)")
    _require_model_fields(
        m,
        "sensor_pos rangefinder",
        ("sensor_objid", "rangefinder_sensor_adr", "sensor_rangefinder_bodyid"),
    )

    if rangefinder_pnt is None or rangefinder_vec is None:
        raise ValueError("sensor rangefinder point/vector workspace is required")
    ek.fill(rangefinder_dist, -1.0)
    ek.memset_zero(rangefinder_pnt)
    ek.memset_zero(rangefinder_vec)
    _require_data_fields(d, "sensor_pos rangefinder", ("site_xpos", "site_xmat"))
    ek.launch(
        _sensor_rangefinder_init,
        args=[
            m.sensor_objid,
            m.sensor_rangefinder_adr,
            d.site_xpos,
            d.site_xmat,
            rangefinder_pnt,
            rangefinder_vec,
        ],
        device=device,
        dim=(nworld, rangefinder_adr_size),
    )
    if int(m.ngeom) > 0:
        if rangefinder_geomid is None or rangefinder_normal is None:
            raise ValueError("sensor rangefinder geom/normal workspace is required")
        ek.fill(rangefinder_geomid, -1)
        ek.memset_zero(rangefinder_normal)
        ray.rays(
            m,
            d,
            rangefinder_pnt,
            rangefinder_vec,
            vec6(MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL),
            True,
            m.sensor_rangefinder_bodyid,
            rangefinder_dist,
            rangefinder_geomid,
            rangefinder_normal,
        )
    return rangefinder_dist


def _prepare_rangefinder_dist(m: Model, d: Data, *, device: str, nworld: int) -> object:
    rangefinder_count = int(getattr(m, "nrangefinder", 0))
    dist = ek.full((nworld, max(1, rangefinder_count)), 0.0, dtype=ek.float32, device=device)
    pnt = vec = geomid = normal = None
    if rangefinder_count > 0:
        pnt = ek.zeros((nworld, rangefinder_count), dtype=ek.vec3, device=device)
        vec = ek.zeros((nworld, rangefinder_count), dtype=ek.vec3, device=device)
        if int(m.ngeom) > 0:
            geomid = ek.full((nworld, rangefinder_count), -1, dtype=ek.int32, device=device)
            normal = ek.zeros((nworld, rangefinder_count), dtype=ek.vec3, device=device)
    return _prepare_rangefinder_dist_core(
        m,
        d,
        device=device,
        nworld=nworld,
        rangefinder_dist=dist,
        rangefinder_pnt=pnt,
        rangefinder_vec=vec,
        rangefinder_geomid=geomid,
        rangefinder_normal=normal,
    )




def _contact_sensor_maxmatch(m: Model) -> int:
    maxmatch = int(m.opt.contact_sensor_maxmatch)
    if maxmatch <= 0:
        maxmatch = MAX_CONTACT_MATCH
    return maxmatch


def _contact_sort_required(m: Model) -> bool:
    plan = getattr(m, "_static_model_metadata", None)
    if plan is None:
        raise ValueError("Model._static_model_metadata is required by sensor contact reduction")
    return bool(plan.contact_sort_required)


@cache_kernel
def _contact_sort(maxmatch: int):
    MAXMATCH = ek.static(int(maxmatch))

    @ek.kernel
    def contact_sort(
        sensor_intprm: ek.array2d[ek.int32],
        sensor_contact_adr: ek.array[ek.int32],
        sensor_contact_nmatch_in: ek.array2d[ek.int32],
        sensor_contact_matchid_in: ek.array3d[ek.int32],
        sensor_contact_criteria_in: ek.array3d[ek.float32],
        sensor_contact_matchid_out: ek.array3d[ek.int32],
    ):
        worldid, contactsensorid = ek.intrinsic.workgroup_id()
        sensorid = sensor_contact_adr[contactsensorid]
        reduce = sensor_intprm[sensorid, 1]
        if reduce == 3:
            return

        nmatch = sensor_contact_nmatch_in[worldid, contactsensorid]
        if nmatch <= 1:
            return

        criteria = ek.tile.load(
            sensor_contact_criteria_in,
            shape=(MAXMATCH,),
            offset=(worldid, contactsensorid, 0),
        )
        matchid = ek.tile.load(
            sensor_contact_matchid_in,
            shape=(MAXMATCH,),
            offset=(worldid, contactsensorid, 0),
        )
        sorted_matchid = ek.tile.sort_by_key(criteria, matchid)
        ek.tile.store(sensor_contact_matchid_out, sorted_matchid, offset=(worldid, contactsensorid, 0))

    return contact_sort


def _prepare_sensor_contact_matches_core(
    m: Model,
    d: Data,
    *,
    device: str,
    nworld: int,
    sensor_contact_nmatch,
    sensor_contact_matchid,
    sensor_contact_criteria,
    sensor_contact_direction,
) -> tuple[object, object, object]:
    contact_count = int(getattr(m, "nsensorcontact", 0))
    contact_adr_size = _array_size(m.sensor_contact_adr)
    if contact_count <= 0 or contact_adr_size <= 0:
        raise ValueError("CONTACT sensors require m.sensor_contact_adr metadata")
    if contact_count != contact_adr_size:
        raise ValueError("m.nsensorcontact must match len(m.sensor_contact_adr)")

    _require_model_fields(m, "sensor_acc CONTACT", ("sensor_contact_adr", "sensor_adr_to_contact_adr"))
    maxmatch = _contact_sensor_maxmatch(m)
    ek.memset_zero(sensor_contact_nmatch)
    ek.fill(sensor_contact_matchid, -1)
    ek.fill(sensor_contact_criteria, 1.0e32)
    ek.memset_zero(sensor_contact_direction)

    if int(d.naconmax) <= 0:
        return sensor_contact_nmatch, sensor_contact_matchid, sensor_contact_direction
    sort_required = _contact_sort_required(m)

    _require_model_fields(
        m,
        "sensor_acc CONTACT",
        (
            "body_parentid",
            "geom_bodyid",
            "site_type",
            "site_size",
            "sensor_objtype",
            "sensor_objid",
            "sensor_reftype",
            "sensor_refid",
            "sensor_intprm",
        ),
    )
    _require_data_fields(d, "sensor_acc CONTACT", ("site_xpos", "site_xmat", "nacon"))
    _require_contact_fields(
        d,
        "sensor_acc CONTACT",
        ("dist", "pos", "frame", "friction", "dim", "geom", "efc_address", "worldid", "type"),
    )
    _require_efc_fields(d, "sensor_acc CONTACT", ("force",))
    ek.launch(
        _contact_match,
        args=[
            int(m.opt.cone),
            maxmatch,
            m.body_parentid,
            m.geom_bodyid,
            m.site_type,
            m.site_size,
            m.sensor_objtype,
            m.sensor_objid,
            m.sensor_reftype,
            m.sensor_refid,
            m.sensor_intprm,
            m.sensor_contact_adr,
            d.site_xpos,
            d.site_xmat,
            d.contact.dist,
            d.contact.pos,
            d.contact.frame,
            d.contact.friction,
            d.contact.dim,
            d.contact.geom,
            d.contact.efc_address,
            d.contact.worldid,
            d.contact.type,
            d.efc.force,
            int(d.njmax),
            d.nacon,
            sensor_contact_nmatch,
            sensor_contact_matchid,
            sensor_contact_criteria,
            sensor_contact_direction,
        ],
        device=device,
        dim=(contact_adr_size, int(d.naconmax)),
    )
    if sort_required:
        ek.launch(
            _contact_sort(maxmatch),
            args=[
                m.sensor_intprm,
                m.sensor_contact_adr,
                sensor_contact_nmatch,
                sensor_contact_matchid,
                sensor_contact_criteria,
                sensor_contact_matchid,
            ],
            device=device,
            dim=(nworld, contact_adr_size),
            tile_group_size=int(m.block_dim.contact_sort),
        )
    return sensor_contact_nmatch, sensor_contact_matchid, sensor_contact_direction


def _prepare_sensor_contact_matches(
    m: Model,
    d: Data,
    *,
    device: str,
    nworld: int,
) -> tuple[object, object, object]:
    contact_count = int(getattr(m, "nsensorcontact", 0))
    maxmatch = _contact_sensor_maxmatch(m)
    nmatch = ek.zeros((nworld, contact_count), dtype=ek.int32, device=device)
    matchid = ek.full((nworld, contact_count, maxmatch), -1, dtype=ek.int32, device=device)
    criteria = ek.full((nworld, contact_count, maxmatch), 1.0e32, dtype=ek.float32, device=device)
    direction = ek.zeros((nworld, contact_count, maxmatch), dtype=ek.float32, device=device)
    return _prepare_sensor_contact_matches_core(
        m,
        d,
        device=device,
        nworld=nworld,
        sensor_contact_nmatch=nmatch,
        sensor_contact_matchid=matchid,
        sensor_contact_criteria=criteria,
        sensor_contact_direction=direction,
    )




def _validate_tactile_metadata(m: Model, d: Data, acc_types: set[int]) -> int:
    if SensorType.TACTILE not in acc_types:
        return 0

    taxel_count = int(getattr(m, "nsensortaxel", 0))
    taxel_size = _array_size(m.taxel_sensorid)
    if taxel_count <= 0 and taxel_size <= 0:
        return 0
    if taxel_count != taxel_size:
        raise ValueError("m.nsensortaxel must match len(m.taxel_sensorid)")
    if int(d.naconmax) <= 0:
        return 0
    return taxel_count


def _run_tactile_core(
    m: Model,
    d: Data,
    *,
    device: str,
    nworld: int,
    acc_types: set[int],
    weld_geom_count,
    weld_geom_list,
) -> None:
    taxel_count = _validate_tactile_metadata(m, d, acc_types)
    if taxel_count == 0:
        return
    nbody = int(m.nbody)
    if nbody <= 0:
        raise ValueError("m.nbody must be positive for sensor_acc TACTILE")

    _require_model_fields(
        m,
        "sensor_acc TACTILE",
        (
            "body_rootid",
            "body_weldid",
            "geom_type",
            "geom_bodyid",
            "geom_size",
            "mesh_vertadr",
            "mesh_vertnum",
            "mesh_normaladr",
            "mesh_normalnum",
            "mesh_vert",
            "mesh_normal",
            "mesh_quat",
            "sensor_objid",
            "sensor_refid",
            "sensor_dim",
            "sensor_adr",
            "taxel_vertadr",
            "taxel_sensorid",
        ),
    )
    _require_data_fields(d, "sensor_acc TACTILE", ("nacon", "geom_xpos", "geom_xmat", "subtree_com", "cvel"))
    _require_contact_fields(d, "sensor_acc TACTILE", ("geom", "worldid"))

    if weld_geom_count is None or weld_geom_list is None:
        raise ValueError("sensor tactile weld workspace is required")
    ek.memset_zero(weld_geom_count)
    ek.fill(weld_geom_list, -1)
    ek.launch(
        _preprocess_tactile_contacts,
        args=[
            m.body_weldid,
            m.geom_bodyid,
            d.contact.geom,
            d.contact.worldid,
            d.nacon,
            weld_geom_count,
            weld_geom_list,
        ],
        device=device,
        dim=int(d.naconmax),
    )
    ek.launch(
        _sensor_tactile,
        args=[
            m.body_rootid,
            m.body_weldid,
            m.geom_type,
            m.geom_bodyid,
            m.geom_size,
            m.mesh_vertadr,
            m.mesh_vertnum,
            m.mesh_normaladr,
            m.mesh_normalnum,
            m.mesh_vert,
            m.mesh_normal,
            m.mesh_quat,
            m.sensor_objid,
            m.sensor_refid,
            m.sensor_dim,
            m.sensor_adr,
            m.taxel_vertadr,
            m.taxel_sensorid,
            d.geom_xpos,
            d.geom_xmat,
            d.subtree_com,
            d.cvel,
            weld_geom_count,
            weld_geom_list,
            d.sensordata,
        ],
        device=device,
        dim=(nworld, taxel_count),
    )


def _run_tactile_host(m: Model, d: Data, *, device: str, nworld: int, acc_types: set[int]) -> None:
    taxel_count = _validate_tactile_metadata(m, d, acc_types)
    if taxel_count == 0:
        return
    nbody = int(m.nbody)
    weld_geom_count = ek.zeros((nworld, nbody), dtype=ek.int32, device=device)
    weld_geom_list = ek.full(
        (nworld, nbody, TACTILE_WELD_GEOM_CAPACITY),
        -1,
        dtype=ek.int32,
        device=device,
    )
    _run_tactile_core(
        m,
        d,
        device=device,
        nworld=nworld,
        acc_types=acc_types,
        weld_geom_count=weld_geom_count,
        weld_geom_list=weld_geom_list,
    )




def energy_pos(m: Model, d: Data) -> None:
    """Compute position-dependent energy for energy sensors and bookkeeping."""

    _require_energy(d, "sensor.energy_pos")
    device = _runtime_device(d)
    nworld = int(d.nworld)
    ek.launch(_energy_pos_zero, args=[d.energy], device=device, dim=nworld)

    if not (int(m.opt.disableflags) & int(DisableBit.GRAVITY)):
        _require_model_fields(m, "sensor.energy_pos gravity", ("body_mass",))
        _require_data_fields(d, "sensor.energy_pos gravity", ("xipos",))
        ek.launch(
            _energy_pos_gravity,
            args=[m.opt.gravity, m.body_mass, d.xipos, d.energy],
            device=device,
            dim=(nworld, int(m.nbody) - 1),
        )

    if int(m.opt.disableflags) & int(DisableBit.SPRING):
        return

    if int(m.njnt) > 0:
        _require_model_fields(
            m,
            "sensor.energy_pos passive joint",
            ("qpos_spring", "jnt_type", "jnt_qposadr", "jnt_stiffness", "jnt_stiffnesspoly"),
        )
        _require_data_fields(d, "sensor.energy_pos passive joint", ("qpos",))
        ek.launch(
            _energy_pos_passive_joint,
            args=[
                m.qpos_spring,
                m.jnt_type,
                m.jnt_qposadr,
                m.jnt_stiffness,
                m.jnt_stiffnesspoly,
                d.qpos,
                d.energy,
            ],
            device=device,
            dim=(nworld, int(m.njnt)),
        )

    if int(m.ntendon) == 0:
        return

    _require_model_fields(
        m,
        "sensor.energy_pos passive tendon",
        ("tendon_stiffness", "tendon_stiffnesspoly", "tendon_lengthspring"),
    )
    _require_data_fields(d, "sensor.energy_pos passive tendon", ("ten_length",))
    ek.launch(
        _energy_pos_passive_tendon,
        args=[m.tendon_stiffness, m.tendon_stiffnesspoly, m.tendon_lengthspring, d.ten_length, d.energy],
        device=device,
        dim=(nworld, int(m.ntendon)),
    )


def _energy_vel_core(m: Model, d: Data, mv) -> None:
    _require_energy(d, "sensor.energy_vel")
    nv = int(m.nv)

    device = _runtime_device(d)
    ek.launch(
        _energy_vel_kinetic(nv),
        args=[d.qvel, mv, d.energy],
        device=device,
        dim=int(d.nworld),
        tile_group_size=int(m.block_dim.energy_vel_kinetic),
    )


def energy_vel(m: Model, d: Data) -> None:
    """Compute velocity-dependent kinetic energy for energy sensors and bookkeeping."""

    device = _runtime_device(d)
    _energy_vel_core(m, d, _mul_m_for_energy(m, d, device))




def _sensor_pos_core(
    m: Model,
    d: Data,
    *,
    runtime: object | None,
    rangefinder_dist,
    rangefinder_pnt,
    rangefinder_vec,
    rangefinder_geomid,
    rangefinder_normal,
    sensor_collision,
    energy_mv,
    energy_skip,
    fresh,
) -> None:
    _require_sensordata(d, "sensor_pos")
    if _sensor_disabled(m):
        return

    pos_types = _sensor_types_for_ids(m, m.sensor_pos_adr, "sensor_pos")
    collision_types = pos_types & _SENSOR_POS_COLLISION
    if collision_types and int(getattr(m, "nsensorcollision", 0)) <= 0:
        raise ValueError("m.nsensorcollision must be positive for sensor_pos geom collision sensors")
    _validate_stage_types(m, m.sensor_pos_adr, _SENSOR_POS_SUPPORTED, "sensor_pos")
    _validate_stage_types(m, m.sensor_limitpos_adr, _SENSOR_LIMIT_POS_SUPPORTED, "sensor_pos limit")

    device = _runtime_device(d)
    nworld = int(d.nworld)
    if bool(m.sensor_e_potential) or SensorType.E_POTENTIAL in pos_types:
        energy_pos(m, d)
    if bool(m.sensor_e_kinetic) or SensorType.E_KINETIC in pos_types:
        energy_vel(m, d)

    rangefinder_dist = _prepare_rangefinder_dist_core(
        m,
        d,
        device=device,
        nworld=nworld,
        rangefinder_dist=rangefinder_dist,
        rangefinder_pnt=rangefinder_pnt,
        rangefinder_vec=rangefinder_vec,
        rangefinder_geomid=rangefinder_geomid,
        rangefinder_normal=rangefinder_normal,
    )
    sensor_collision = _prepare_sensor_collision_core(
        m,
        d,
        device=device,
        nworld=nworld,
        sensor_collision=sensor_collision,
    )
    body_iquat = _as_quat_array(m.body_iquat, device=device, name="m.body_iquat")
    geom_quat = _as_quat_array(m.geom_quat, device=device, name="m.geom_quat")
    site_quat = _as_quat_array(m.site_quat, device=device, name="m.site_quat")
    cam_quat = _as_quat_array(m.cam_quat, device=device, name="m.cam_quat")
    xquat = _as_quat_array(d.xquat, device=device, name="d.xquat")
    sensor_pos_size = _array_size(m.sensor_pos_adr)
    if sensor_pos_size > 0:
        ek.launch(
            _sensor_pos,
            args=[
                int(m.ngeom),
                m.opt.magnetic,
                m.body_geomnum,
                m.body_geomadr,
                body_iquat,
                m.body_mass,
                m.body_subtreemass,
                m.jnt_qposadr,
                m.geom_type,
                m.geom_bodyid,
                geom_quat,
                m.site_type,
                m.site_bodyid,
                m.site_size,
                site_quat,
                m.cam_bodyid,
                cam_quat,
                m.cam_fovy,
                m.cam_resolution,
                m.cam_sensorsize,
                m.cam_intrinsic,
                m.sensor_type,
                m.sensor_datatype,
                m.sensor_objtype,
                m.sensor_objid,
                m.sensor_reftype,
                m.sensor_refid,
                m.sensor_adr,
                m.sensor_cutoff,
                m.nxn_pairid,
                m.sensor_pos_adr,
                m.rangefinder_sensor_adr,
                d.time,
                d.energy,
                d.qpos,
                d.xpos,
                xquat,
                d.xmat,
                d.xipos,
                d.ximat,
                d.geom_xpos,
                d.geom_xmat,
                d.site_xpos,
                d.site_xmat,
                d.cam_xpos,
                d.cam_xmat,
                d.subtree_com,
                d.ten_length,
                d.actuator_length,
                rangefinder_dist,
                sensor_collision,
                d.sensordata,
            ],
            device=device,
            dim=(nworld, sensor_pos_size),
        )

    limitpos_size = _array_size(m.sensor_limitpos_adr)
    if limitpos_size > 0:
        _require_efc_fields(d, "sensor_pos limit position", ("type", "id", "pos", "margin"))
        ek.launch(
            _limit_pos,
            args=[
                m.sensor_type,
                m.sensor_datatype,
                m.sensor_objid,
                m.sensor_adr,
                m.sensor_cutoff,
                m.sensor_limitpos_adr,
                d.ne,
                d.nf,
                d.nl,
                d.efc.type,
                d.efc.id,
                d.efc.pos,
                d.efc.margin,
                d.sensordata,
            ],
            device=device,
            dim=(nworld, int(d.njmax), limitpos_size),
        )
    _apply_sensor_delay_core(m, d, m.sensor_pos_adr, fresh)
    _apply_sensor_delay_core(m, d, m.sensor_limitpos_adr, fresh)
    _run_sensor_callback(m, d, Stage.POS)


def sensor_pos(m: Model, d: Data) -> None:
    """Compute position-dependent sensor values."""

    _require_sensordata(d, "sensor_pos")
    if _sensor_disabled(m):
        return
    device = _runtime_device(d)
    nworld = int(d.nworld)
    rangefinder_count = int(m.nrangefinder)
    plan = m._static_model_metadata
    has_energy = bool(m.sensor_e_kinetic) or SensorType.E_KINETIC in plan.sensor_pos_types
    key = (
        id(d), device, nworld, rangefinder_count, int(m.ngeom), int(m.nsensorcollision),
        int(m.nv), int(m.nhistory), has_energy,
    )
    cached = _SENSOR_POS_WORKSPACE_CACHE.get(key)
    if cached is not None and cached[0]() is d:
        (
            rangefinder_dist,
            rangefinder_pnt,
            rangefinder_vec,
            rangefinder_geomid,
            rangefinder_normal,
            sensor_collision,
            energy_mv,
            energy_skip,
            fresh,
        ) = cached[1]
    else:
        rangefinder_dist = ek.empty(
            (nworld, max(1, rangefinder_count)), dtype=ek.float32, device=device
        )
        rangefinder_pnt = rangefinder_vec = rangefinder_geomid = rangefinder_normal = None
        if rangefinder_count > 0:
            rangefinder_pnt = ek.empty((nworld, rangefinder_count), dtype=ek.vec3, device=device)
            rangefinder_vec = ek.empty((nworld, rangefinder_count), dtype=ek.vec3, device=device)
            if int(m.ngeom) > 0:
                rangefinder_geomid = ek.empty((nworld, rangefinder_count), dtype=ek.int32, device=device)
                rangefinder_normal = ek.empty((nworld, rangefinder_count), dtype=ek.vec3, device=device)
        sensor_collision = ek.empty(
            (nworld, max(1, int(m.nsensorcollision)), 8, 7), dtype=ek.float32, device=device
        )
        energy_mv = energy_skip = None
        if has_energy:
            energy_mv = ek.empty((nworld, int(m.nv)), dtype=ek.float32, device=device)
            energy_skip = ek.empty((nworld,), dtype=_BOOL_DTYPE, device=device)
        fresh = ek.empty(d.sensordata.shape, dtype=d.sensordata.dtype, device=device) if int(m.nhistory) > 0 else None
        workspace = (
            rangefinder_dist, rangefinder_pnt, rangefinder_vec, rangefinder_geomid,
            rangefinder_normal, sensor_collision, energy_mv, energy_skip, fresh,
        )
        _SENSOR_POS_WORKSPACE_CACHE[key] = (
            weakref.ref(d, lambda ref, key=key, cache=_SENSOR_POS_WORKSPACE_CACHE: cache.pop(key, None)),
            workspace,
        )
    _sensor_pos_core(
        m,
        d,
        runtime=None,
        rangefinder_dist=rangefinder_dist,
        rangefinder_pnt=rangefinder_pnt,
        rangefinder_vec=rangefinder_vec,
        rangefinder_geomid=rangefinder_geomid,
        rangefinder_normal=rangefinder_normal,
        sensor_collision=sensor_collision,
        energy_mv=energy_mv,
        energy_skip=energy_skip,
        fresh=fresh,
    )




def _sensor_vel_core(m: Model, d: Data, *, subtree_bodyvel, fresh) -> None:
    _require_sensordata(d, "sensor_vel")
    if _sensor_disabled(m):
        return
    _validate_stage_types(m, m.sensor_vel_adr, _SENSOR_VEL_SUPPORTED, "sensor_vel")
    _validate_stage_types(m, m.sensor_limitvel_adr, _SENSOR_LIMIT_VEL_SUPPORTED, "sensor_vel limit")
    if bool(m.sensor_subtree_vel):
        if subtree_bodyvel is None:
            raise ValueError("smooth subtree velocity workspace is required")
        smooth._subtree_vel_core(m, d, subtree_bodyvel)

    device = _runtime_device(d)
    nworld = int(d.nworld)
    ek.launch(
        _sensor_vel,
        args=[
            m.body_rootid,
            m.jnt_dofadr,
            m.geom_bodyid,
            m.site_bodyid,
            m.cam_bodyid,
            m.sensor_type,
            m.sensor_datatype,
            m.sensor_objtype,
            m.sensor_objid,
            m.sensor_reftype,
            m.sensor_refid,
            m.sensor_adr,
            m.sensor_cutoff,
            m.sensor_vel_adr,
            d.qvel,
            d.xpos,
            d.xmat,
            d.xipos,
            d.ximat,
            d.geom_xpos,
            d.geom_xmat,
            d.site_xpos,
            d.site_xmat,
            d.cam_xpos,
            d.cam_xmat,
            d.subtree_com,
            d.ten_velocity,
            d.actuator_velocity,
            d.cvel,
            d.subtree_linvel,
            d.subtree_angmom,
            d.sensordata,
        ],
        device=device,
        dim=(nworld, _array_size(m.sensor_vel_adr)),
    )

    limitvel_size = _array_size(m.sensor_limitvel_adr)
    if limitvel_size > 0:
        _require_efc_fields(d, "sensor_vel limit velocity", ("type", "id", "vel"))
        ek.launch(
            _limit_vel,
            args=[
                m.sensor_type,
                m.sensor_datatype,
                m.sensor_objid,
                m.sensor_adr,
                m.sensor_cutoff,
                m.sensor_limitvel_adr,
                d.ne,
                d.nf,
                d.nl,
                d.efc.type,
                d.efc.id,
                d.efc.vel,
                d.sensordata,
            ],
            device=device,
            dim=(nworld, int(d.njmax), limitvel_size),
        )
    _apply_sensor_delay_core(m, d, m.sensor_vel_adr, fresh)
    _apply_sensor_delay_core(m, d, m.sensor_limitvel_adr, fresh)
    _run_sensor_callback(m, d, Stage.VEL)


def sensor_vel(m: Model, d: Data) -> None:
    """Compute velocity-dependent sensor values."""

    _require_sensordata(d, "sensor_vel")
    if _sensor_disabled(m):
        return
    device = _runtime_device(d)
    nworld = int(d.nworld)
    key = (id(d), device, nworld, int(m.nbody), bool(m.sensor_subtree_vel), int(m.nhistory))
    cached = _SENSOR_VEL_WORKSPACE_CACHE.get(key)
    if cached is not None and cached[0]() is d:
        subtree_bodyvel, fresh = cached[1]
    else:
        subtree_bodyvel = (
            ek.empty((nworld, int(m.nbody)), dtype=ek.spatial_vector, device=device)
            if bool(m.sensor_subtree_vel) else None
        )
        fresh = ek.empty(d.sensordata.shape, dtype=d.sensordata.dtype, device=device) if int(m.nhistory) > 0 else None
        _SENSOR_VEL_WORKSPACE_CACHE[key] = (
            weakref.ref(d, lambda ref, key=key, cache=_SENSOR_VEL_WORKSPACE_CACHE: cache.pop(key, None)),
            (subtree_bodyvel, fresh),
        )
    _sensor_vel_core(m, d, subtree_bodyvel=subtree_bodyvel, fresh=fresh)




def _sensor_acc_core(
    m: Model,
    d: Data,
    *,
    ne_connect,
    ne_weld,
    tactile_weld_geom_count,
    tactile_weld_geom_list,
    sensor_contact_nmatch,
    sensor_contact_matchid,
    sensor_contact_criteria,
    sensor_contact_direction,
    fresh,
) -> None:
    _require_sensordata(d, "sensor_acc")
    if _sensor_disabled(m):
        return

    acc_types = _validate_stage_types(m, m.sensor_acc_adr, _SENSOR_ACC_STAGE_SUPPORTED, "sensor_acc")

    _validate_stage_types(m, m.sensor_touch_adr, _SENSOR_TOUCH_SUPPORTED, "sensor_acc touch")
    _validate_stage_types(
        m,
        m.sensor_tendonactfrc_adr,
        _SENSOR_TENDONACTFRC_SUPPORTED,
        "sensor_acc tendon actuator force",
    )
    _validate_stage_types(m, m.sensor_limitfrc_adr, _SENSOR_LIMIT_FRC_SUPPORTED, "sensor_acc limit force")
    if bool(m.sensor_rne_postconstraint):
        smooth._rne_postconstraint_core(m, d, ne_connect, ne_weld)
    device = _runtime_device(d)
    nworld = int(d.nworld)

    touch_size = _array_size(m.sensor_touch_adr)
    if touch_size > 0:
        _require_efc_fields(d, "sensor_acc touch", ("force",))
        _require_contact_fields(d, "sensor_acc touch", ("pos", "dim", "geom", "efc_address", "worldid"))
        ek.launch(
            _sensor_touch,
            args=[
                int(m.opt.cone),
                m.geom_bodyid,
                m.site_type,
                m.site_bodyid,
                m.site_size,
                m.sensor_objid,
                m.sensor_adr,
                m.sensor_touch_adr,
                d.site_xpos,
                d.site_xmat,
                d.contact.pos,
                d.contact.frame,
                d.contact.dim,
                d.contact.geom,
                d.contact.efc_address,
                d.contact.worldid,
                d.efc.force,
                d.nacon,
                d.sensordata,
            ],
            device=device,
            dim=(int(d.naconmax), touch_size),
        )

    _run_tactile_core(
        m,
        d,
        device=device,
        nworld=nworld,
        acc_types=acc_types,
        weld_geom_count=tactile_weld_geom_count,
        weld_geom_list=tactile_weld_geom_list,
    )

    if acc_types & _SENSOR_ACC_KERNEL_TYPES:
        _require_data_fields(
            d,
            "sensor_acc _sensor_acc",
            (
                "xpos",
                "xipos",
                "geom_xpos",
                "site_xpos",
                "site_xmat",
                "cam_xpos",
                "subtree_com",
                "cvel",
                "actuator_force",
                "qfrc_actuator",
                "cacc",
                "cfrc_int",
            ),
        )
        _require_efc_fields(d, "sensor_acc _sensor_acc", ("force",))
        _require_contact_fields(
            d,
            "sensor_acc _sensor_acc",
            ("dist", "pos", "frame", "friction", "dim", "efc_address"),
        )
        if SensorType.CONTACT in acc_types:
            sensor_contact_nmatch, sensor_contact_matchid, sensor_contact_direction = _prepare_sensor_contact_matches_core(
                m,
                d,
                device=device,
                nworld=nworld,
                sensor_contact_nmatch=sensor_contact_nmatch,
                sensor_contact_matchid=sensor_contact_matchid,
                sensor_contact_criteria=sensor_contact_criteria,
                sensor_contact_direction=sensor_contact_direction,
            )
        else:
            ek.memset_zero(sensor_contact_nmatch)
            ek.fill(sensor_contact_matchid, -1)
            ek.memset_zero(sensor_contact_direction)
        ek.launch(
            _sensor_acc,
            args=[
                int(m.opt.cone),
                m.body_rootid,
                m.jnt_dofadr,
                m.geom_bodyid,
                m.site_bodyid,
                m.cam_bodyid,
                m.sensor_type,
                m.sensor_datatype,
                m.sensor_objtype,
                m.sensor_objid,
                m.sensor_intprm,
                m.sensor_dim,
                m.sensor_adr,
                m.sensor_cutoff,
                m.sensor_acc_adr,
                m.sensor_adr_to_contact_adr,
                d.xpos,
                d.xipos,
                d.geom_xpos,
                d.site_xpos,
                d.site_xmat,
                d.cam_xpos,
                d.subtree_com,
                d.cvel,
                d.actuator_force,
                d.qfrc_actuator,
                d.cacc,
                d.cfrc_int,
                d.contact.dist,
                d.contact.pos,
                d.contact.frame,
                d.contact.friction,
                d.contact.dim,
                d.contact.efc_address,
                d.efc.force,
                int(d.njmax),
                d.nacon,
                sensor_contact_nmatch,
                sensor_contact_matchid,
                sensor_contact_direction,
                d.sensordata,
            ],
            device=device,
            dim=(nworld, _array_size(m.sensor_acc_adr)),
        )

    tendonactfrc_size = _array_size(m.sensor_tendonactfrc_adr)
    if tendonactfrc_size > 0:
        _require_data_fields(d, "sensor_acc tendon actuator force", ("actuator_force",))
        ek.launch(
            _tendon_actuator_force,
            args=[
                m.actuator_trntype,
                m.actuator_trnid,
                m.sensor_objid,
                m.sensor_adr,
                m.sensor_tendonactfrc_adr,
                d.actuator_force,
                d.sensordata,
            ],
            device=device,
            dim=(nworld, tendonactfrc_size, int(m.nu)),
        )
        ek.launch(
            _tendon_actuator_force_cutoff,
            args=[
                m.sensor_type,
                m.sensor_datatype,
                m.sensor_adr,
                m.sensor_cutoff,
                m.sensor_tendonactfrc_adr,
                d.sensordata,
                d.sensordata,
            ],
            device=device,
            dim=(nworld, tendonactfrc_size),
        )

    limitfrc_size = _array_size(m.sensor_limitfrc_adr)
    if limitfrc_size > 0:
        _require_efc_fields(d, "sensor_acc limit force", ("type", "id", "force"))
        ek.launch(
            _limit_frc,
            args=[
                m.sensor_type,
                m.sensor_datatype,
                m.sensor_objid,
                m.sensor_adr,
                m.sensor_cutoff,
                m.sensor_limitfrc_adr,
                d.ne,
                d.nf,
                d.nl,
                d.efc.type,
                d.efc.id,
                d.efc.force,
                d.sensordata,
            ],
            device=device,
            dim=(nworld, int(d.njmax), limitfrc_size),
        )
    _apply_sensor_delay_core(m, d, m.sensor_acc_adr, fresh)
    _apply_sensor_delay_core(m, d, m.sensor_limitfrc_adr, fresh)
    _run_sensor_callback(m, d, Stage.ACC)


def sensor_acc(m: Model, d: Data) -> None:
    """Compute acceleration-dependent sensor values."""

    _require_sensordata(d, "sensor_acc")
    if _sensor_disabled(m):
        return
    device = _runtime_device(d)
    nworld = int(d.nworld)
    plan = m._static_model_metadata
    contact_route = _sensor_contact_route(m)
    key = (
        id(d), device, nworld, int(m.nbody), int(m.neq), bool(m.sensor_rne_postconstraint),
        int(m.nsensortaxel), int(d.naconmax), contact_route, int(m.nhistory),
    )
    cached = _SENSOR_ACC_WORKSPACE_CACHE.get(key)
    if cached is not None and cached[0]() is d:
        (
            ne_connect, ne_weld, tactile_weld_geom_count, tactile_weld_geom_list,
            contact_nmatch, contact_matchid, contact_criteria, contact_direction, fresh,
        ) = cached[1]
    else:
        ne_connect = ne_weld = None
        if bool(m.sensor_rne_postconstraint) and int(m.neq) > 0:
            ne_connect = ek.empty((nworld,), dtype=ek.int32, device=device)
            ne_weld = ek.empty((nworld,), dtype=ek.int32, device=device)
        tactile_weld_geom_count = tactile_weld_geom_list = None
        if SensorType.TACTILE in plan.sensor_acc_types and int(m.nsensortaxel) > 0 and int(d.naconmax) > 0:
            tactile_weld_geom_count = ek.empty((nworld, int(m.nbody)), dtype=ek.int32, device=device)
            tactile_weld_geom_list = ek.empty(
                (nworld, int(m.nbody), TACTILE_WELD_GEOM_CAPACITY), dtype=ek.int32, device=device
            )
        contact_nmatch = contact_matchid = contact_criteria = contact_direction = None
        if contact_route is not None:
            contact_count, maxmatch, is_contact = contact_route
            contact_nmatch = ek.empty((nworld, contact_count), dtype=ek.int32, device=device)
            contact_matchid = ek.empty((nworld, contact_count, maxmatch), dtype=ek.int32, device=device)
            contact_direction = ek.empty((nworld, contact_count, maxmatch), dtype=ek.float32, device=device)
            if is_contact:
                contact_criteria = ek.empty((nworld, contact_count, maxmatch), dtype=ek.float32, device=device)
        fresh = ek.empty(d.sensordata.shape, dtype=d.sensordata.dtype, device=device) if int(m.nhistory) > 0 else None
        workspace = (
            ne_connect, ne_weld, tactile_weld_geom_count, tactile_weld_geom_list,
            contact_nmatch, contact_matchid, contact_criteria, contact_direction, fresh,
        )
        _SENSOR_ACC_WORKSPACE_CACHE[key] = (
            weakref.ref(d, lambda ref, key=key, cache=_SENSOR_ACC_WORKSPACE_CACHE: cache.pop(key, None)),
            workspace,
        )
    _sensor_acc_core(
        m,
        d,
        ne_connect=ne_connect,
        ne_weld=ne_weld,
        tactile_weld_geom_count=tactile_weld_geom_count,
        tactile_weld_geom_list=tactile_weld_geom_list,
        sensor_contact_nmatch=contact_nmatch,
        sensor_contact_matchid=contact_matchid,
        sensor_contact_criteria=contact_criteria,
        sensor_contact_direction=contact_direction,
        fresh=fresh,
    )




    def __getattr__(self, name: str) -> object:
        return None
