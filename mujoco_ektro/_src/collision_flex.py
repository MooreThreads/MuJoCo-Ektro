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

"""Flex collision detection (geom vs flex triangles)."""
from typing import Tuple
import ektro as ek
from mujoco_ektro._src.collision_primitive_core import box_triangle
from mujoco_ektro._src.collision_primitive_core import capsule_capsule
from mujoco_ektro._src.collision_primitive_core import capsule_triangle
from mujoco_ektro._src.collision_primitive_core import cylinder_triangle
from mujoco_ektro._src.collision_primitive_core import sphere_box
from mujoco_ektro._src.collision_primitive_core import sphere_capsule
from mujoco_ektro._src.collision_primitive_core import sphere_cylinder
from mujoco_ektro._src.collision_primitive_core import sphere_sphere
from mujoco_ektro._src.collision_primitive_core import sphere_triangle
from mujoco_ektro._src.collision_core import Geom
from mujoco_ektro._src.collision_gjk import ccd
from mujoco_ektro._src.math import make_frame
from mujoco_ektro._src.types import MJ_MAX_EPAFACES
from mujoco_ektro._src.types import MJ_MAX_EPAHORIZON
from mujoco_ektro._src.types import MJ_MAXVAL
from mujoco_ektro._src.types import MJ_MINMU
from mujoco_ektro._src.types import MJ_MINVAL
from mujoco_ektro._src.types import mat23
from mujoco_ektro._src.types import ContactType
from mujoco_ektro._src.types import Data
from mujoco_ektro._src.types import GeomType
from mujoco_ektro._src.types import Model
from mujoco_ektro._src.types import vec5

@ek.func
def _flex_element_aabb_filter(box1_min: ek.vec3, box1_max: ek.vec3, box2_min: ek.vec3, box2_max: ek.vec3) -> bool:
    """Return True if the two AABBs do NOT intersect (discard pair)."""
    if box1_max[0] < box2_min[0] or box1_min[0] > box2_max[0]:
        return True
    if box1_max[1] < box2_min[1] or box1_min[1] > box2_max[1]:
        return True
    if box1_max[2] < box2_min[2] or box1_min[2] > box2_max[2]:
        return True
    return False

@ek.kernel
def _flex_broadphase_bounds(flex_margin: ek.array[float], flex_gap: ek.array[float], flex_vertadr: ek.array[int], flex_vertnum: ek.array[int], flex_radius: ek.array[float], flexvert_xpos_in: ek.array2d[ek.vec3], flex_aabb_min_out: ek.array2d[ek.vec3], flex_aabb_max_out: ek.array2d[ek.vec3]):
    (worldid, flexid) = ek.tid()
    start = flex_vertadr[flexid]
    num = flex_vertnum[flexid]
    if num == 0:
        return
    min_bound = ek.vec3(MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL)
    max_bound = ek.vec3(-MJ_MAXVAL, -MJ_MAXVAL, -MJ_MAXVAL)
    for i in range(num):
        pos = flexvert_xpos_in[worldid, start + i]
        min_bound = ek.math.min(min_bound, pos)
        max_bound = ek.math.max(max_bound, pos)
    margin = flex_margin[flexid] + flex_gap[flexid]
    bound = flex_radius[flexid] + margin
    inflate = ek.vec3(bound, bound, bound)
    flex_aabb_min_out[worldid, flexid] = min_bound - inflate
    flex_aabb_max_out[worldid, flexid] = max_bound + inflate

@ek.func
def _flex_triangle_geom_broadphase(ngeom: int, geom_type: ek.array[int], geom_aabb: ek.array3d[ek.vec3], geom_margin: ek.array2d[float], geom_xpos_in: ek.array2d[ek.vec3], geom_xmat_in: ek.array2d[ek.mat33], naconmax_in: int, worldid: int, element_or_shell_id: int, flexid: int, geomid: int, t1: ek.vec3, t2: ek.vec3, t3: ek.vec3, tri_radius: float, tri_margin: float, flex_aabb_min_val: ek.vec3, flex_aabb_max_val: ek.vec3, ncollision_out: ek.array[int], collision_pair_out: ek.array[ek.vec2i], collision_worldid_out: ek.array[int]):
    gtype = geom_type[geomid]
    if gtype != int(GeomType.SPHERE) and gtype != int(GeomType.CAPSULE) and (gtype != int(GeomType.BOX)) and (gtype != int(GeomType.CYLINDER)) and (gtype != int(GeomType.MESH)):
        return
    geom_margin_val = geom_margin[worldid % geom_margin.shape[0], geomid]
    margin = geom_margin_val + tri_margin
    aabb_id = worldid % geom_aabb.shape[0]
    geom_center_local = geom_aabb[aabb_id, geomid, 0]
    geom_half_size_local = geom_aabb[aabb_id, geomid, 1]
    geom_pos = geom_xpos_in[worldid, geomid]
    geom_rot = geom_xmat_in[worldid, geomid]
    geom_center_global = geom_rot @ geom_center_local + geom_pos
    geom_half_size_global = ek.vec3(ek.math.abs(geom_rot[0, 0]) * geom_half_size_local[0] + ek.math.abs(geom_rot[0, 1]) * geom_half_size_local[1] + ek.math.abs(geom_rot[0, 2]) * geom_half_size_local[2], ek.math.abs(geom_rot[1, 0]) * geom_half_size_local[0] + ek.math.abs(geom_rot[1, 1]) * geom_half_size_local[1] + ek.math.abs(geom_rot[1, 2]) * geom_half_size_local[2], ek.math.abs(geom_rot[2, 0]) * geom_half_size_local[0] + ek.math.abs(geom_rot[2, 1]) * geom_half_size_local[1] + ek.math.abs(geom_rot[2, 2]) * geom_half_size_local[2])
    inflate = ek.vec3(margin, margin, margin)
    geom_box_min = geom_center_global - geom_half_size_global - inflate
    geom_box_max = geom_center_global + geom_half_size_global + inflate
    if _flex_element_aabb_filter(geom_box_min, geom_box_max, flex_aabb_min_val, flex_aabb_max_val):
        return
    tri_min = ek.math.min(t1, ek.math.min(t2, t3)) - ek.vec3(tri_radius, tri_radius, tri_radius)
    tri_max = ek.math.max(t1, ek.math.max(t2, t3)) + ek.vec3(tri_radius, tri_radius, tri_radius)
    if _flex_element_aabb_filter(geom_box_min, geom_box_max, tri_min, tri_max):
        return
    normal = ek.math.normalize(ek.math.cross(t2 - t1, t3 - t1))
    signed_dist = ek.math.dot(geom_pos - t1, normal)
    r_extent = float(0.0)
    if gtype == int(GeomType.SPHERE):
        r_extent = geom_half_size_local[0]
    elif gtype == int(GeomType.CAPSULE):
        r_extent = geom_half_size_local[0] + geom_half_size_local[1]
    elif gtype == int(GeomType.CYLINDER):
        r_extent = ek.math.sqrt(geom_half_size_local[0] * geom_half_size_local[0] + geom_half_size_local[1] * geom_half_size_local[1])
    elif gtype == int(GeomType.BOX):
        r_extent = ek.math.length(geom_half_size_local)
    elif gtype == int(GeomType.MESH):
        r_extent = ek.math.length(geom_half_size_local)
    if ek.math.abs(signed_dist) > r_extent + margin + tri_radius:
        return
    idx = ek.intrinsic.atomic_add(ncollision_out, 0, 1)
    if idx >= naconmax_in:
        return
    collision_pair_out[idx] = ek.vec2i(element_or_shell_id, geomid)
    collision_worldid_out[idx] = worldid

@ek.kernel
def _flex_broadphase_unified(ngeom: int, nflex: int, geom_type: ek.array[int], geom_size: ek.array2d[ek.vec3], geom_aabb: ek.array3d[ek.vec3], geom_rbound: ek.array2d[float], geom_margin: ek.array2d[float], flex_margin: ek.array[float], flex_dim: ek.array[int], flex_vertadr: ek.array[int], flex_radius: ek.array[float], geom_xpos_in: ek.array2d[ek.vec3], geom_xmat_in: ek.array2d[ek.mat33], flexvert_xpos_in: ek.array2d[ek.vec3], naconmax_in: int, flex_aabb_min_in: ek.array2d[ek.vec3], flex_aabb_max_in: ek.array2d[ek.vec3], triadr: ek.array[int], tridataadr: ek.array[int], tri: ek.array[int], pairs_filtered: ek.array[ek.vec2i], triflexid: ek.array[int], ncollision_out: ek.array[int], collision_pair_out: ek.array[ek.vec2i], collision_worldid_out: ek.array[int]):
    (worldid, pairid) = ek.tid()
    pair = pairs_filtered[pairid]
    tri_id = pair[0]
    geomid = pair[1]
    flexid = triflexid[tri_id]
    vert_adr = flex_vertadr[flexid]
    tri_radius = flex_radius[flexid]
    tri_margin = flex_margin[flexid]
    tri_data_idx = tridataadr[flexid] + (tri_id - triadr[flexid]) * 3
    v0_local = tri[tri_data_idx]
    v1_local = tri[tri_data_idx + 1]
    v2_local = tri[tri_data_idx + 2]
    t1 = flexvert_xpos_in[worldid, vert_adr + v0_local]
    t2 = flexvert_xpos_in[worldid, vert_adr + v1_local]
    t3 = flexvert_xpos_in[worldid, vert_adr + v2_local]
    _flex_triangle_geom_broadphase(ngeom, geom_type, geom_aabb, geom_margin, geom_xpos_in, geom_xmat_in, naconmax_in, worldid, tri_id, flexid, geomid, t1, t2, t3, tri_radius, tri_margin, flex_aabb_min_in[worldid, flexid], flex_aabb_max_in[worldid, flexid], ncollision_out, collision_pair_out, collision_worldid_out)

@ek.kernel
def _flex_broadphase_plane(ngeom: int, geom_type: ek.array[int], geom_margin: ek.array2d[float], flex_margin: ek.array[float], flex_vertadr: ek.array[int], flex_radius: ek.array[float], flexvert_geom_pair_filtered: ek.array[ek.vec2i], flex_vertflexid: ek.array[int], geom_xpos_in: ek.array2d[ek.vec3], geom_xmat_in: ek.array2d[ek.mat33], flexvert_xpos_in: ek.array2d[ek.vec3], naconmax_in: int, flex_aabb_min_in: ek.array2d[ek.vec3], flex_aabb_max_in: ek.array2d[ek.vec3], ncollision_out: ek.array[int], collision_pair_out: ek.array[ek.vec2i], collision_worldid_out: ek.array[int]):
    (worldid, pairid) = ek.tid()
    pair = flexvert_geom_pair_filtered[pairid]
    vertid = pair[0]
    geomid = pair[1]
    flexid = flex_vertflexid[vertid]
    radius = flex_radius[flexid]
    flex_margin_val = flex_margin[flexid]
    vert = flexvert_xpos_in[worldid, vertid]
    flex_aabb_min = flex_aabb_min_in[worldid, flexid]
    flex_aabb_max = flex_aabb_max_in[worldid, flexid]
    gtype = geom_type[geomid]
    if gtype != int(GeomType.PLANE):
        return
    margin = geom_margin[worldid % geom_margin.shape[0], geomid] + flex_margin_val
    geom_pos = geom_xpos_in[worldid, geomid]
    geom_rot = geom_xmat_in[worldid, geomid]
    plane_normal = ek.vec3(geom_rot[0, 2], geom_rot[1, 2], geom_rot[2, 2])
    flex_center = 0.5 * (flex_aabb_min + flex_aabb_max)
    flex_half_size = 0.5 * (flex_aabb_max - flex_aabb_min)
    proj_half = ek.math.abs(flex_half_size[0] * plane_normal[0]) + ek.math.abs(flex_half_size[1] * plane_normal[1]) + ek.math.abs(flex_half_size[2] * plane_normal[2])
    diff_center = flex_center - geom_pos
    dist_center = ek.math.dot(diff_center, plane_normal)
    if dist_center - proj_half > margin:
        return
    diff = vert - geom_pos
    signed_dist = ek.math.dot(diff, plane_normal)
    dist = signed_dist - radius
    if dist < margin:
        idx = ek.intrinsic.atomic_add(ncollision_out, 0, 1)
        if idx >= naconmax_in:
            return
        collision_pair_out[idx] = ek.vec2i(vertid, geomid)
        collision_worldid_out[idx] = worldid

@ek.func
def _write_flex_contact(geom_condim: ek.array[int], geom_priority: ek.array[int], geom_solmix: ek.array2d[float], geom_solref: ek.array2d[ek.vec2], geom_solimp: ek.array2d[vec5], geom_friction: ek.array2d[ek.vec3], geom_gap: ek.array2d[float], flex_condim: ek.array[int], flex_priority: ek.array[int], flex_solmix: ek.array[float], flex_solref: ek.array[ek.vec2], flex_solimp: ek.array[vec5], flex_friction: ek.array[ek.vec3], flex_margin: ek.array[float], flex_gap: ek.array[float], naconmax_in: int, collisionid: int, dist: float, pos: ek.vec3, normal: ek.vec3, margin: float, geomid: int, flexid: int, elemid: int, vertid: int, worldid: int, contact_dist_out: ek.array[float], contact_pos_out: ek.array[ek.vec3], contact_frame_out: ek.array[ek.mat33], contact_includemargin_out: ek.array[float], contact_friction_out: ek.array[vec5], contact_solref_out: ek.array[ek.vec2], contact_solreffriction_out: ek.array[ek.vec2], contact_solimp_out: ek.array[vec5], contact_dim_out: ek.array[int], contact_geom_out: ek.array[ek.vec2i], contact_flex_out: ek.array[ek.vec2i], contact_vert_out: ek.array[ek.vec2i], contact_worldid_out: ek.array[int], contact_type_out: ek.array[int], contact_geomcollisionid_out: ek.array[int], nacon_out: ek.array[int]):
    (condim, gap, solref, solimp, friction) = _mix_flex_contact_params(geom_condim[geomid], geom_priority[geomid], geom_solmix[worldid % geom_solmix.shape[0], geomid], geom_solref[worldid % geom_solref.shape[0], geomid], geom_solimp[worldid % geom_solimp.shape[0], geomid], geom_friction[worldid % geom_friction.shape[0], geomid], geom_gap[worldid % geom_gap.shape[0], geomid], flex_condim[flexid], flex_priority[flexid], flex_solmix[flexid], flex_solref[flexid], flex_solimp[flexid], flex_friction[flexid], flex_gap[flexid])
    c_idx = ek.intrinsic.atomic_add(nacon_out, 0, 1)
    if c_idx < naconmax_in:
        frame = make_frame(normal)
        contact_dist_out[c_idx] = dist
        contact_pos_out[c_idx] = pos
        contact_frame_out[c_idx] = frame
        contact_includemargin_out[c_idx] = margin
        contact_friction_out[c_idx] = friction
        contact_solref_out[c_idx] = solref
        contact_solreffriction_out[c_idx] = solref
        contact_solimp_out[c_idx] = solimp
        contact_dim_out[c_idx] = condim
        contact_geom_out[c_idx] = ek.vec2i(geomid, -1)
        contact_flex_out[c_idx] = ek.vec2i(flexid, elemid)
        contact_vert_out[c_idx] = ek.vec2i(vertid, -1)
        contact_worldid_out[c_idx] = worldid
        contact_type_out[c_idx] = ContactType.CONSTRAINT
        contact_geomcollisionid_out[c_idx] = collisionid

@ek.func
def _mix_flex_contact_params(a_condim: int, a_priority: int, a_solmix: float, a_solref: ek.vec2, a_solimp: vec5, a_friction: ek.vec3, a_gap: float, b_condim: int, b_priority: int, b_solmix: float, b_solref: ek.vec2, b_solimp: vec5, b_friction: ek.vec3, b_gap: float) -> Tuple[int, float, ek.vec2, vec5, vec5]:
    """Mix contact parameters between geom and flex, matching mj_contactParam."""
    gap = a_gap + b_gap
    condim = a_condim
    solref = a_solref
    solimp = a_solimp
    fri = a_friction
    if a_priority > b_priority:
        condim = a_condim
        solref = a_solref
        solimp = a_solimp
        fri = a_friction
    elif a_priority < b_priority:
        condim = b_condim
        solref = b_solref
        solimp = b_solimp
        fri = b_friction
    else:
        condim = ek.math.max(a_condim, b_condim)
        if a_solmix >= MJ_MINVAL and b_solmix >= MJ_MINVAL:
            mix = a_solmix / (a_solmix + b_solmix)
        elif a_solmix < MJ_MINVAL and b_solmix < MJ_MINVAL:
            mix = 0.5
        elif a_solmix < MJ_MINVAL:
            mix = 0.0
        else:
            mix = 1.0
        if a_solref[0] > 0.0 and b_solref[0] > 0.0:
            solref = ek.vec2(mix * a_solref[0] + (1.0 - mix) * b_solref[0], mix * a_solref[1] + (1.0 - mix) * b_solref[1])
        else:
            solref = ek.vec2(ek.math.min(a_solref[0], b_solref[0]), ek.math.min(a_solref[1], b_solref[1]))
        solimp = vec5(mix * a_solimp[0] + (1.0 - mix) * b_solimp[0], mix * a_solimp[1] + (1.0 - mix) * b_solimp[1], mix * a_solimp[2] + (1.0 - mix) * b_solimp[2], mix * a_solimp[3] + (1.0 - mix) * b_solimp[3], mix * a_solimp[4] + (1.0 - mix) * b_solimp[4])
        fri = ek.vec3(ek.math.max(a_friction[0], b_friction[0]), ek.math.max(a_friction[1], b_friction[1]), ek.math.max(a_friction[2], b_friction[2]))
    friction = vec5(ek.math.max(ek.float32(MJ_MINMU), fri[0]), ek.math.max(ek.float32(MJ_MINMU), fri[0]), ek.math.max(ek.float32(MJ_MINMU), fri[1]), ek.math.max(ek.float32(MJ_MINMU), fri[2]), ek.math.max(ek.float32(MJ_MINMU), fri[2]))
    return (condim, gap, solref, solimp, friction)

@ek.func
def _write_candidate_contact(max_candidates: int, dist: float, pos: ek.vec3, nrm: ek.vec3, geom: int, flexid: int, elemid: int, vertid: int, worldid: int, cand_dist_out: ek.array[float], cand_pos_out: ek.array[ek.vec3], cand_nrm_out: ek.array[ek.vec3], cand_geom_out: ek.array[ek.vec2i], cand_flex_out: ek.array[ek.vec2i], cand_elem_out: ek.array[ek.vec2i], cand_vert_out: ek.array[ek.vec2i], cand_worldid_out: ek.array[int], cand_type_out: ek.array[int], cand_geomcollisionid_out: ek.array[int], ncand_out: ek.array[int]):
    if dist >= MJ_MAXVAL:
        return
    candid = ek.intrinsic.atomic_add(ncand_out, 0, 1)
    if candid >= max_candidates:
        return
    cand_dist_out[candid] = dist
    cand_pos_out[candid] = pos
    cand_nrm_out[candid] = nrm
    if geom >= 0:
        cand_geom_out[candid] = ek.vec2i(geom, -1)
        cand_flex_out[candid] = ek.vec2i(-1, flexid)
        cand_elem_out[candid] = ek.vec2i(-1, elemid)
        cand_vert_out[candid] = ek.vec2i(-1, vertid)
    elif geom == -2:
        cand_geom_out[candid] = ek.vec2i(-1, -1)
        cand_flex_out[candid] = ek.vec2i(flexid, flexid)
        cand_elem_out[candid] = ek.vec2i(elemid, vertid)
        cand_vert_out[candid] = ek.vec2i(-1, -1)
    else:
        cand_geom_out[candid] = ek.vec2i(-1, -1)
        cand_flex_out[candid] = ek.vec2i(flexid, flexid)
        cand_elem_out[candid] = ek.vec2i(-1, elemid)
        cand_vert_out[candid] = ek.vec2i(vertid, -1)
    cand_worldid_out[candid] = worldid
    cand_type_out[candid] = 1
    cand_geomcollisionid_out[candid] = 0

@ek.func
def _collide_geom_triangle_detect(max_candidates: int, gtype: int, pos: ek.vec3, rot: ek.mat33, size_val: ek.vec3, t1: ek.vec3, t2: ek.vec3, t3: ek.vec3, tri_radius: float, margin: float, geomid: int, flexid: int, elemid: int, vertex_id: int, worldid: int, cand_dist_out: ek.array[float], cand_pos_out: ek.array[ek.vec3], cand_nrm_out: ek.array[ek.vec3], cand_geom_out: ek.array[ek.vec2i], cand_flex_out: ek.array[ek.vec2i], cand_elem_out: ek.array[ek.vec2i], cand_vert_out: ek.array[ek.vec2i], cand_worldid_out: ek.array[int], cand_type_out: ek.array[int], cand_geomcollisionid_out: ek.array[int], ncand_out: ek.array[int]):
    if gtype == int(GeomType.SPHERE):
        sphere_radius = size_val[0]
        (dist, contact_pos, nrm) = sphere_triangle(pos, sphere_radius, t1, t2, t3, tri_radius)
        if dist < margin:
            _write_candidate_contact(max_candidates, dist, contact_pos, nrm, geomid, flexid, elemid, vertex_id, worldid, cand_dist_out, cand_pos_out, cand_nrm_out, cand_geom_out, cand_flex_out, cand_elem_out, cand_vert_out, cand_worldid_out, cand_type_out, cand_geomcollisionid_out, ncand_out)
        return
    dists = ek.vec2(MJ_MAXVAL, MJ_MAXVAL)
    poss = mat23(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    nrms = mat23(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if gtype == int(GeomType.CAPSULE):
        cap_radius = size_val[0]
        cap_half_len = size_val[1]
        cap_axis = ek.vec3(rot[0, 2], rot[1, 2], rot[2, 2])
        (dists, poss, nrms) = capsule_triangle(pos, cap_axis, cap_radius, cap_half_len, t1, t2, t3, tri_radius)
    elif gtype == int(GeomType.BOX):
        (dists, poss, nrms) = box_triangle(pos, rot, size_val, t1, t2, t3, tri_radius)
    elif gtype == int(GeomType.CYLINDER):
        cyl_radius = size_val[0]
        cyl_half_height = size_val[1]
        cyl_axis = ek.vec3(rot[0, 2], rot[1, 2], rot[2, 2])
        (dists, poss, nrms) = cylinder_triangle(pos, cyl_axis, cyl_radius, cyl_half_height, t1, t2, t3, tri_radius)
    if dists[0] < margin:
        p1 = ek.vec3(poss[0, 0], poss[0, 1], poss[0, 2])
        n1 = ek.vec3(nrms[0, 0], nrms[0, 1], nrms[0, 2])
        _write_candidate_contact(max_candidates, dists[0], p1, n1, geomid, flexid, elemid, vertex_id, worldid, cand_dist_out, cand_pos_out, cand_nrm_out, cand_geom_out, cand_flex_out, cand_elem_out, cand_vert_out, cand_worldid_out, cand_type_out, cand_geomcollisionid_out, ncand_out)
    if dists[1] < margin:
        p2 = ek.vec3(poss[1, 0], poss[1, 1], poss[1, 2])
        n2 = ek.vec3(nrms[1, 0], nrms[1, 1], nrms[1, 2])
        _write_candidate_contact(max_candidates, dists[1], p2, n2, geomid, flexid, elemid, vertex_id, worldid, cand_dist_out, cand_pos_out, cand_nrm_out, cand_geom_out, cand_flex_out, cand_elem_out, cand_vert_out, cand_worldid_out, cand_type_out, cand_geomcollisionid_out, ncand_out)

@ek.func
def _collide_mesh_triangle(mesh_vertadr: ek.array[int], mesh_vertnum: ek.array[int], mesh_graphadr: ek.array[int], mesh_vert: ek.array[ek.vec3], mesh_graph: ek.array[int], mesh_pos: ek.array[ek.vec3], mesh_polynormal: ek.array[ek.vec3], mesh_polyvertadr: ek.array[int], mesh_polyvert: ek.array[int], mesh_polymapadr: ek.array[int], mesh_polymapnum: ek.array[int], mesh_polymap: ek.array[int], max_candidates: int, mesh_geom_pos: ek.vec3, geom_rot: ek.mat33, geom_size_val: ek.vec3, t1: ek.vec3, t2: ek.vec3, t3: ek.vec3, tri_radius: float, margin: float, geomid: int, flexid: int, elemid: int, v0_local: int, v1_local: int, v2_local: int, worldid: int, did: int, epa_vert: ek.array[ek.vec3], epa_vert_index: ek.array[int], epa_face: ek.array[int], epa_pr: ek.array[ek.vec3], epa_norm2: ek.array[float], epa_horizon: ek.array[int], tolerance: float, ccd_iterations: int, cand_dist_out: ek.array[float], cand_pos_out: ek.array[ek.vec3], cand_nrm_out: ek.array[ek.vec3], cand_geom_out: ek.array[ek.vec2i], cand_flex_out: ek.array[ek.vec2i], cand_elem_out: ek.array[ek.vec2i], cand_vert_out: ek.array[ek.vec2i], cand_worldid_out: ek.array[int], cand_type_out: ek.array[int], cand_geomcollisionid_out: ek.array[int], ncand_out: ek.array[int]):
    geom1 = Geom()
    geom1.pos = mesh_geom_pos
    geom1.rot = geom_rot
    geom1.size = geom_size_val
    geom1.margin = 0.0
    geom1.index = -1
    geom1.vertadr = ek.where(did >= 0, mesh_vertadr[did], -1)
    geom1.vertnum = ek.where(did >= 0, mesh_vertnum[did], -1)
    geom1.graphadr = ek.where(did >= 0, mesh_graphadr[did], -1)
    geom1.vert = mesh_vert
    geom1.graph = mesh_graph
    geom2 = Geom()
    geom2.pos = ek.vec3(0.0, 0.0, 0.0)
    geom2.rot = ek.mat33(t1[0], t1[1], t1[2], t2[0], t2[1], t2[2], t3[0], t3[1], t3[2])
    geom2.margin = 0.0
    geom2.index = -1
    centroid = (t1 + t2 + t3) * (1.0 / 3.0)
    r_geom = ek.math.length(geom_size_val)
    d1 = ek.math.length(t1 - centroid)
    d2 = ek.math.length(t2 - centroid)
    d3 = ek.math.length(t3 - centroid)
    r_tri = ek.math.max(d1, ek.math.max(d2, d3))
    geom_center = mesh_geom_pos
    if did >= 0:
        geom_center = mesh_geom_pos + geom_rot @ mesh_pos[did]
    if ek.math.length(centroid - geom_center) <= r_geom + r_tri + margin + tri_radius + 0.04:
        (dist, ncontact, w1, w2, idx) = ccd(tolerance, margin + tri_radius, ccd_iterations, ccd_iterations, geom1, geom2, int(GeomType.MESH), int(GeomType.TRIANGLE), mesh_geom_pos, centroid, epa_vert, epa_vert_index, epa_face, epa_pr, epa_norm2, epa_horizon)
        if ncontact > 0 and dist < margin + tri_radius:
            if not _inside_triangle(w2, t1, t2, t3, 0.2):
                return
            if dist < 0.0:
                gjk_normal = ek.math.normalize(w1 - w2)
            else:
                gjk_normal = ek.math.normalize(w2 - w1)
            best_normal = gjk_normal
            if idx >= 0:
                f_verts = ek.vec3i(epa_face[idx] & 1023, epa_face[idx] >> 10 & 1023, epa_face[idx] >> 20 & 1023)
                sv0 = epa_vert_index[2 * f_verts[0]]
                w1_local = ek.math.transpose(geom_rot) @ (w1 - mesh_geom_pos)
                min_plane_dist = float(10000000000.0)
                best_normal_local = ek.math.transpose(geom_rot) @ gjk_normal
                best_poly_idx = ek.int32(-1)
                v_offset = mesh_vertadr[did]
                v_global_idx = v_offset + sv0
                polymap_start = mesh_polymapadr[v_global_idx]
                npolygons = mesh_polymapnum[v_global_idx]
                for k in range(npolygons):
                    poly_idx = ek.cast(ek.int32, mesh_polymap[polymap_start + k])
                    normal_local = mesh_polynormal[poly_idx]
                    v0_local_idx = mesh_polyvert[mesh_polyvertadr[poly_idx]]
                    v0_mesh_local = mesh_vert[v_offset + v0_local_idx]
                    dist_to_plane = ek.math.abs(ek.math.dot(w1_local - v0_mesh_local, normal_local))
                    if dist_to_plane < min_plane_dist:
                        min_plane_dist = dist_to_plane
                        best_normal_local = normal_local
                        best_poly_idx = ek.cast(ek.int32, poly_idx)
                if best_poly_idx >= 0:
                    vert_start = mesh_polyvertadr[best_poly_idx]
                    v0_idx = mesh_polyvert[vert_start]
                    v1_idx = mesh_polyvert[vert_start + 1]
                    v2_idx = mesh_polyvert[vert_start + 2]
                    v0_mesh_local = mesh_vert[v_offset + v0_idx]
                    v1_mesh_local = mesh_vert[v_offset + v1_idx]
                    v2_mesh_local = mesh_vert[v_offset + v2_idx]
                    if min_plane_dist > 0.005 or not _inside_triangle(w1_local, v0_mesh_local, v1_mesh_local, v2_mesh_local, 0.05):
                        return
                best_normal = ek.math.normalize(geom_rot @ best_normal_local)
            normal = ek.where(ek.math.dot(best_normal, gjk_normal) >= 0.0, best_normal, -best_normal)
            contact_pos = 0.5 * (w1 + w2)
            dist_v0 = ek.math.dot(t1 - w1, normal) - tri_radius
            dist_v1 = ek.math.dot(t2 - w1, normal) - tri_radius
            dist_v2 = ek.math.dot(t3 - w1, normal) - tri_radius
            min_dist = ek.math.min(dist_v0, ek.math.min(dist_v1, dist_v2))
            if min_dist < margin:
                deepest_vert = v0_local
                pos = t1 - normal * (tri_radius + 0.5 * dist_v0)
                if dist_v1 < dist_v0 and dist_v1 < dist_v2:
                    deepest_vert = v1_local
                    pos = t2 - normal * (tri_radius + 0.5 * dist_v1)
                elif dist_v2 < dist_v0 and dist_v2 < dist_v1:
                    deepest_vert = v2_local
                    pos = t3 - normal * (tri_radius + 0.5 * dist_v2)
                _write_candidate_contact(max_candidates, min_dist, pos, normal, geomid, flexid, elemid, -1, worldid, cand_dist_out, cand_pos_out, cand_nrm_out, cand_geom_out, cand_flex_out, cand_elem_out, cand_vert_out, cand_worldid_out, cand_type_out, cand_geomcollisionid_out, ncand_out)
    return

@ek.kernel
def _flex_plane_narrowphase(ngeom: int, nflexvert: int, geom_type: ek.array[int], geom_condim: ek.array[int], geom_priority: ek.array[int], geom_solmix: ek.array2d[float], geom_solref: ek.array2d[ek.vec2], geom_solimp: ek.array2d[vec5], geom_friction: ek.array2d[ek.vec3], geom_margin: ek.array2d[float], geom_gap: ek.array2d[float], flex_condim: ek.array[int], flex_priority: ek.array[int], flex_solmix: ek.array[float], flex_solref: ek.array[ek.vec2], flex_solimp: ek.array[vec5], flex_friction: ek.array[ek.vec3], flex_margin: ek.array[float], flex_gap: ek.array[float], flex_vertadr: ek.array[int], flex_radius: ek.array[float], flex_vertflexid: ek.array[int], geom_xpos_in: ek.array2d[ek.vec3], geom_xmat_in: ek.array2d[ek.mat33], flexvert_xpos_in: ek.array2d[ek.vec3], nworld_in: int, naconmax_in: int, ncollision_in: ek.array[int], collision_pair_in: ek.array[ek.vec2i], collision_worldid_in: ek.array[int], contact_dist_out: ek.array[float], contact_pos_out: ek.array[ek.vec3], contact_frame_out: ek.array[ek.mat33], contact_includemargin_out: ek.array[float], contact_friction_out: ek.array[vec5], contact_solref_out: ek.array[ek.vec2], contact_solreffriction_out: ek.array[ek.vec2], contact_solimp_out: ek.array[vec5], contact_dim_out: ek.array[int], contact_geom_out: ek.array[ek.vec2i], contact_flex_out: ek.array[ek.vec2i], contact_vert_out: ek.array[ek.vec2i], contact_worldid_out: ek.array[int], contact_type_out: ek.array[int], contact_geomcollisionid_out: ek.array[int], nacon_out: ek.array[int]):
    collisionid = ek.tid()
    if collisionid >= ncollision_in[0] or collisionid >= collision_pair_in.shape[0]:
        return
    pair = collision_pair_in[collisionid]
    geomid = pair[1]
    gtype = geom_type[geomid]
    if gtype != int(GeomType.PLANE):
        return
    vertid = pair[0]
    worldid = collision_worldid_in[collisionid]
    flexid = flex_vertflexid[vertid]
    radius = flex_radius[flexid]
    flex_margin_val = flex_margin[flexid]
    local_vertid = vertid - flex_vertadr[flexid]
    vert = flexvert_xpos_in[worldid, vertid]
    plane_pos = geom_xpos_in[worldid, geomid]
    plane_rot = geom_xmat_in[worldid, geomid]
    plane_normal = ek.vec3(plane_rot[0, 2], plane_rot[1, 2], plane_rot[2, 2])
    margin = geom_margin[worldid % geom_margin.shape[0], geomid] + flex_margin_val
    diff = vert - plane_pos
    signed_dist = ek.math.dot(diff, plane_normal)
    dist = signed_dist - radius
    if dist < margin:
        contact_pos = vert - plane_normal * (dist * 0.5 + radius)
        _write_flex_contact(geom_condim, geom_priority, geom_solmix, geom_solref, geom_solimp, geom_friction, geom_gap, flex_condim, flex_priority, flex_solmix, flex_solref, flex_solimp, flex_friction, flex_margin, flex_gap, naconmax_in, collisionid, dist, contact_pos, plane_normal, margin, geomid, flexid, -1, local_vertid, worldid, contact_dist_out, contact_pos_out, contact_frame_out, contact_includemargin_out, contact_friction_out, contact_solref_out, contact_solreffriction_out, contact_solimp_out, contact_dim_out, contact_geom_out, contact_flex_out, contact_vert_out, contact_worldid_out, contact_type_out, contact_geomcollisionid_out, nacon_out)

@ek.kernel
def _flex_geom_vertex_narrowphase_detect(ngeom: int, nflexvert: int, geom_type: ek.array[int], geom_contype: ek.array[int], geom_conaffinity: ek.array[int], geom_size: ek.array2d[ek.vec3], geom_margin: ek.array2d[float], flex_contype: ek.array[int], flex_conaffinity: ek.array[int], flex_margin: ek.array[float], flex_dim: ek.array[int], flex_vertadr: ek.array[int], flex_radius: ek.array[float], flex_vertflexid: ek.array[int], geom_xpos_in: ek.array2d[ek.vec3], geom_xmat_in: ek.array2d[ek.mat33], flexvert_xpos_in: ek.array2d[ek.vec3], nworld_in: int, max_candidates: int, cand_dist_out: ek.array[float], cand_pos_out: ek.array[ek.vec3], cand_nrm_out: ek.array[ek.vec3], cand_geom_out: ek.array[ek.vec2i], cand_flex_out: ek.array[ek.vec2i], cand_elem_out: ek.array[ek.vec2i], cand_vert_out: ek.array[ek.vec2i], cand_worldid_out: ek.array[int], cand_type_out: ek.array[int], cand_geomcollisionid_out: ek.array[int], ncand_out: ek.array[int]):
    (worldid, vertid) = ek.tid()
    flexid = flex_vertflexid[vertid]
    if flex_dim[flexid] >= 2:
        return
    radius = flex_radius[flexid]
    flex_margin_val = flex_margin[flexid]
    local_vertid = vertid - flex_vertadr[flexid]
    v_pos = flexvert_xpos_in[worldid, vertid]
    for geomid in range(ngeom):
        gtype = geom_type[geomid]
        if gtype != int(GeomType.SPHERE) and gtype != int(GeomType.CAPSULE) and (gtype != int(GeomType.BOX)) and (gtype != int(GeomType.CYLINDER)):
            continue
        g_contype = geom_contype[geomid]
        g_conaffinity = geom_conaffinity[geomid]
        f_contype = flex_contype[flexid]
        f_conaffinity = flex_conaffinity[flexid]
        if not (g_contype & f_conaffinity or f_contype & g_conaffinity):
            continue
        geom_margin_val = geom_margin[worldid % geom_margin.shape[0], geomid]
        margin = geom_margin_val + flex_margin_val
        geom_pos = geom_xpos_in[worldid, geomid]
        geom_rot = geom_xmat_in[worldid, geomid]
        geom_size_val = geom_size[worldid % geom_size.shape[0], geomid]
        dist = MJ_MAXVAL
        contact_pos = ek.vec3(0.0)
        nrm = ek.vec3(0.0)
        if gtype == int(GeomType.SPHERE):
            sphere_radius = geom_size_val[0]
            (dist, contact_pos, nrm) = sphere_sphere(v_pos, radius, geom_pos, sphere_radius)
        elif gtype == int(GeomType.CAPSULE):
            cap_radius = geom_size_val[0]
            cap_half_len = geom_size_val[1]
            cap_axis = ek.vec3(geom_rot[0, 2], geom_rot[1, 2], geom_rot[2, 2])
            (dist, contact_pos, nrm) = sphere_capsule(v_pos, radius, geom_pos, cap_axis, cap_radius, cap_half_len)
        elif gtype == int(GeomType.BOX):
            (dist, contact_pos, nrm) = sphere_box(v_pos, radius, geom_pos, geom_rot, geom_size_val)
        elif gtype == int(GeomType.CYLINDER):
            cyl_radius = geom_size_val[0]
            cyl_half_height = geom_size_val[1]
            cyl_axis = ek.vec3(geom_rot[0, 2], geom_rot[1, 2], geom_rot[2, 2])
            (dist, contact_pos, nrm) = sphere_cylinder(v_pos, radius, geom_pos, cyl_axis, cyl_radius, cyl_half_height)
        if dist < margin:
            _write_candidate_contact(max_candidates, dist, contact_pos, nrm, geomid, flexid, -1, local_vertid, worldid, cand_dist_out, cand_pos_out, cand_nrm_out, cand_geom_out, cand_flex_out, cand_elem_out, cand_vert_out, cand_worldid_out, cand_type_out, cand_geomcollisionid_out, ncand_out)

@ek.func
def _sphere_tetrahedron(sphere_pos: ek.vec3, sphere_radius: float, t0: ek.vec3, t1: ek.vec3, t2: ek.vec3, t3: ek.vec3, tri_radius: float) -> Tuple[float, ek.vec3, ek.vec3]:
    (d0, p0, n0) = sphere_triangle(sphere_pos, sphere_radius, t0, t1, t2, tri_radius)
    (d1, p1, n1) = sphere_triangle(sphere_pos, sphere_radius, t0, t2, t3, tri_radius)
    (d2, p2, n2) = sphere_triangle(sphere_pos, sphere_radius, t0, t3, t1, tri_radius)
    (d3, p3, n3) = sphere_triangle(sphere_pos, sphere_radius, t1, t3, t2, tri_radius)
    min_d = d0
    min_p = p0
    min_n = n0
    if d1 < min_d:
        min_d = d1
        min_p = p1
        min_n = n1
    if d2 < min_d:
        min_d = d2
        min_p = p2
        min_n = n2
    if d3 < min_d:
        min_d = d3
        min_p = p3
        min_n = n3
    return (min_d, min_p, min_n)

@ek.func
def _plane_vertex(pos_v: ek.vec3, rad: float, t0: ek.vec3, t1: ek.vec3, t2: ek.vec3) -> Tuple[bool, float, ek.vec3, ek.vec3]:
    e1 = t1 - t0
    e2 = t2 - t0
    ev = pos_v - t0
    nrm = ek.math.normalize(ek.math.cross(e1, e2))
    dst = ek.math.dot(ev, nrm)
    if dst >= 0.0 or dst <= -2.0 * rad:
        return (False, 0.0, ek.vec3(0.0), ek.vec3(0.0))
    dist = -dst - 2.0 * rad
    nrm_out = -nrm
    contact_pos = pos_v - nrm * (0.5 * dst)
    return (True, dist, contact_pos, nrm_out)

@ek.kernel
def _flex_internal_collisions_detect(nflex: int, flex_margin: ek.array[float], flex_internal: ek.array[int], flex_dim: ek.array[int], flex_vertadr: ek.array[int], flex_elemdataadr: ek.array[int], flex_evpairadr: ek.array[int], flex_evpairnum: ek.array[int], flex_elem: ek.array[int], flex_evpair: ek.array[ek.vec2i], flex_radius: ek.array[float], flex_evpairflexid: ek.array[int], flexvert_xpos_in: ek.array2d[ek.vec3], max_candidates: int, cand_dist_out: ek.array[float], cand_pos_out: ek.array[ek.vec3], cand_nrm_out: ek.array[ek.vec3], cand_geom_out: ek.array[ek.vec2i], cand_flex_out: ek.array[ek.vec2i], cand_elem_out: ek.array[ek.vec2i], cand_vert_out: ek.array[ek.vec2i], cand_worldid_out: ek.array[int], cand_type_out: ek.array[int], cand_geomcollisionid_out: ek.array[int], ncand_out: ek.array[int]):
    (worldid, pair_idx) = ek.tid()
    flexid = flex_evpairflexid[pair_idx]
    if flex_internal[flexid] == 0:
        return
    ev = flex_evpair[pair_idx]
    e = ev[0]
    v = ev[1]
    dim = flex_dim[flexid]
    radius = flex_radius[flexid]
    margin = flex_margin[flexid]
    vert_adr = flex_vertadr[flexid]
    sphere_pos = flexvert_xpos_in[worldid, vert_adr + v]
    elem_data_idx = flex_elemdataadr[flexid] + e * (dim + 1)
    v0_local = flex_elem[elem_data_idx]
    p0 = flexvert_xpos_in[worldid, vert_adr + v0_local]
    dist = float(MJ_MAXVAL)
    contact_pos = ek.vec3(0.0)
    nrm = ek.vec3(0.0)
    if dim == 1:
        v1_local = flex_elem[elem_data_idx + 1]
        p1 = flexvert_xpos_in[worldid, vert_adr + v1_local]
        capsule_pos = 0.5 * (p0 + p1)
        capsule_axis = ek.math.normalize(p1 - p0)
        capsule_half_len = 0.5 * ek.math.length(p1 - p0)
        (dist, contact_pos, nrm) = sphere_capsule(sphere_pos, radius, capsule_pos, capsule_axis, radius, capsule_half_len)
    elif dim == 2:
        v1_local = flex_elem[elem_data_idx + 1]
        v2_local = flex_elem[elem_data_idx + 2]
        p1 = flexvert_xpos_in[worldid, vert_adr + v1_local]
        p2 = flexvert_xpos_in[worldid, vert_adr + v2_local]
        (dist, contact_pos, nrm) = sphere_triangle(sphere_pos, radius, p0, p1, p2, radius)
    elif dim == 3:
        v1_local = flex_elem[elem_data_idx + 1]
        v2_local = flex_elem[elem_data_idx + 2]
        v3_local = flex_elem[elem_data_idx + 3]
        p1 = flexvert_xpos_in[worldid, vert_adr + v1_local]
        p2 = flexvert_xpos_in[worldid, vert_adr + v2_local]
        p3 = flexvert_xpos_in[worldid, vert_adr + v3_local]
        (dist, contact_pos, nrm) = _sphere_tetrahedron(sphere_pos, radius, p0, p1, p2, p3, radius)
    if dist < margin:
        _write_candidate_contact(max_candidates, dist, contact_pos, nrm, -1, flexid, e, v, worldid, cand_dist_out, cand_pos_out, cand_nrm_out, cand_geom_out, cand_flex_out, cand_elem_out, cand_vert_out, cand_worldid_out, cand_type_out, cand_geomcollisionid_out, ncand_out)

@ek.kernel
def _flex_tet_internal_collisions_detect(nflex: int, flex_dim: ek.array[int], flex_vertadr: ek.array[int], flex_elemadr: ek.array[int], flex_elemnum: ek.array[int], flex_elemdataadr: ek.array[int], flex_elem: ek.array[int], flex_radius: ek.array[float], flex_elemflexid: ek.array[int], flexvert_xpos_in: ek.array2d[ek.vec3], max_candidates: int, cand_dist_out: ek.array[float], cand_pos_out: ek.array[ek.vec3], cand_nrm_out: ek.array[ek.vec3], cand_geom_out: ek.array[ek.vec2i], cand_flex_out: ek.array[ek.vec2i], cand_elem_out: ek.array[ek.vec2i], cand_vert_out: ek.array[ek.vec2i], cand_worldid_out: ek.array[int], cand_type_out: ek.array[int], cand_geomcollisionid_out: ek.array[int], ncand_out: ek.array[int]):
    (worldid, elemid) = ek.tid()
    flexid = flex_elemflexid[elemid]
    if flex_dim[flexid] != 3:
        return
    radius = flex_radius[flexid]
    vert_adr = flex_vertadr[flexid]
    local_elemid = elemid - flex_elemadr[flexid]
    elem_data_idx = flex_elemdataadr[flexid] + local_elemid * 4
    v0 = flex_elem[elem_data_idx]
    v1 = flex_elem[elem_data_idx + 1]
    v2 = flex_elem[elem_data_idx + 2]
    v3 = flex_elem[elem_data_idx + 3]
    p0 = flexvert_xpos_in[worldid, vert_adr + v0]
    p1 = flexvert_xpos_in[worldid, vert_adr + v1]
    p2 = flexvert_xpos_in[worldid, vert_adr + v2]
    p3 = flexvert_xpos_in[worldid, vert_adr + v3]
    (ok0, dist0, pos0, nrm0) = _plane_vertex(p3, radius, p0, p1, p2)
    if ok0:
        _write_candidate_contact(max_candidates, dist0, pos0, nrm0, -1, flexid, local_elemid, v3, worldid, cand_dist_out, cand_pos_out, cand_nrm_out, cand_geom_out, cand_flex_out, cand_elem_out, cand_vert_out, cand_worldid_out, cand_type_out, cand_geomcollisionid_out, ncand_out)
    (ok1, dist1, pos1, nrm1) = _plane_vertex(p1, radius, p0, p2, p3)
    if ok1:
        _write_candidate_contact(max_candidates, dist1, pos1, nrm1, -1, flexid, local_elemid, v1, worldid, cand_dist_out, cand_pos_out, cand_nrm_out, cand_geom_out, cand_flex_out, cand_elem_out, cand_vert_out, cand_worldid_out, cand_type_out, cand_geomcollisionid_out, ncand_out)
    (ok2, dist2, pos2, nrm2) = _plane_vertex(p2, radius, p0, p3, p1)
    if ok2:
        _write_candidate_contact(max_candidates, dist2, pos2, nrm2, -1, flexid, local_elemid, v2, worldid, cand_dist_out, cand_pos_out, cand_nrm_out, cand_geom_out, cand_flex_out, cand_elem_out, cand_vert_out, cand_worldid_out, cand_type_out, cand_geomcollisionid_out, ncand_out)
    (ok3, dist3, pos3, nrm3) = _plane_vertex(p0, radius, p1, p3, p2)
    if ok3:
        _write_candidate_contact(max_candidates, dist3, pos3, nrm3, -1, flexid, local_elemid, v0, worldid, cand_dist_out, cand_pos_out, cand_nrm_out, cand_geom_out, cand_flex_out, cand_elem_out, cand_vert_out, cand_worldid_out, cand_type_out, cand_geomcollisionid_out, ncand_out)

@ek.func
def _inside_triangle(P: ek.vec3, A: ek.vec3, B: ek.vec3, C: ek.vec3, tol: float) -> bool:
    v0 = B - A
    v1 = C - A
    v2 = P - A
    d00 = ek.math.dot(v0, v0)
    d01 = ek.math.dot(v0, v1)
    d11 = ek.math.dot(v1, v1)
    d20 = ek.math.dot(v2, v0)
    d21 = ek.math.dot(v2, v1)
    denom = d00 * d11 - d01 * d01
    if ek.math.abs(denom) < 1e-12:
        return False
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    return u >= -tol and v >= -tol and (w >= -tol) and (u <= 1.0 + tol) and (v <= 1.0 + tol) and (w <= 1.0 + tol)

@ek.func
def _exclude_self_collision(flex_vertbodyid: ek.array[int], v1: ek.vec4i, n1: int, v2: ek.vec4i, n2: int, vert_adr: int) -> bool:
    for i in range(n1):
        idx1 = v1[i]
        if idx1 >= 0:
            b1 = flex_vertbodyid[vert_adr + idx1]
            for j in range(n2):
                idx2 = v2[j]
                if idx1 == idx2:
                    return True
                if idx2 >= 0 and b1 >= 0:
                    b2 = flex_vertbodyid[vert_adr + idx2]
                    if b1 == b2:
                        return True
    return False

@ek.func
def _get_element_vertices(flex_elem: ek.array[int], dim: int, elem_data_idx: int) -> ek.vec4i:
    v0 = flex_elem[elem_data_idx]
    v1 = flex_elem[elem_data_idx + 1]
    v2 = int(-1)
    v3 = int(-1)
    if dim >= 2:
        v2 = flex_elem[elem_data_idx + 2]
    if dim >= 3:
        v3 = flex_elem[elem_data_idx + 3]
    return ek.vec4i(v0, v1, v2, v3)

@ek.func
def _elements_overlap(flexvert_xpos_in: ek.array2d[ek.vec3], dim: int, radius: float, v1_indices: ek.vec4i, v2_indices: ek.vec4i, vert_adr: int, worldid: int) -> bool:
    p1_0 = flexvert_xpos_in[worldid, vert_adr + v1_indices[0]]
    p1_1 = flexvert_xpos_in[worldid, vert_adr + v1_indices[1]]
    min1 = ek.math.min(p1_0, p1_1)
    max1 = ek.math.max(p1_0, p1_1)
    if dim >= 2:
        p1_2 = flexvert_xpos_in[worldid, vert_adr + v1_indices[2]]
        min1 = ek.math.min(min1, p1_2)
        max1 = ek.math.max(max1, p1_2)
    if dim >= 3:
        p1_3 = flexvert_xpos_in[worldid, vert_adr + v1_indices[3]]
        min1 = ek.math.min(min1, p1_3)
        max1 = ek.math.max(max1, p1_3)
    p2_0 = flexvert_xpos_in[worldid, vert_adr + v2_indices[0]]
    p2_1 = flexvert_xpos_in[worldid, vert_adr + v2_indices[1]]
    min2 = ek.math.min(p2_0, p2_1)
    max2 = ek.math.max(p2_0, p2_1)
    if dim >= 2:
        p2_2 = flexvert_xpos_in[worldid, vert_adr + v2_indices[2]]
        min2 = ek.math.min(min2, p2_2)
        max2 = ek.math.max(max2, p2_2)
    if dim >= 3:
        p2_3 = flexvert_xpos_in[worldid, vert_adr + v2_indices[3]]
        min2 = ek.math.min(min2, p2_3)
        max2 = ek.math.max(max2, p2_3)
    rbound = 2.0 * radius
    if min1[0] - rbound > max2[0] or max1[0] + rbound < min2[0]:
        return False
    if min1[1] - rbound > max2[1] or max1[1] + rbound < min2[1]:
        return False
    if min1[2] - rbound > max2[2] or max1[2] + rbound < min2[2]:
        return False
    return True

@ek.kernel
def _flex_active_element_collisions_detect(nflex: int, opt_ccd_tolerance: ek.array[float], flex_selfcollide: ek.array[int], flex_dim: ek.array[int], flex_vertadr: ek.array[int], flex_elemadr: ek.array[int], flex_elemnum: ek.array[int], flex_elemdataadr: ek.array[int], flex_vertbodyid: ek.array[int], flex_elem: ek.array[int], flex_radius: ek.array[float], flex_elemflexid: ek.array[int], flexvert_xpos_in: ek.array2d[ek.vec3], max_candidates: int, gjk_iterations: int, epa_iterations: int, n_total_elems: int, workspace_verts_out: ek.array[ek.vec3], epa_vert_out: ek.array2d[ek.vec3], epa_vert_index_out: ek.array2d[int], epa_face_out: ek.array2d[int], epa_pr_out: ek.array2d[ek.vec3], epa_norm2_out: ek.array2d[float], epa_horizon_out: ek.array2d[int], cand_dist_out: ek.array[float], cand_pos_out: ek.array[ek.vec3], cand_nrm_out: ek.array[ek.vec3], cand_geom_out: ek.array[ek.vec2i], cand_flex_out: ek.array[ek.vec2i], cand_elem_out: ek.array[ek.vec2i], cand_vert_out: ek.array[ek.vec2i], cand_worldid_out: ek.array[int], cand_type_out: ek.array[int], cand_geomcollisionid_out: ek.array[int], ncand_out: ek.array[int]):
    (worldid, elem1_global) = ek.tid()
    flexid = flex_elemflexid[elem1_global]
    if flex_selfcollide[flexid] == 0:
        return
    radius = flex_radius[flexid]
    dim = flex_dim[flexid]
    vert_adr = flex_vertadr[flexid]
    elem_adr = flex_elemadr[flexid]
    elem_num = flex_elemnum[flexid]
    e1 = elem1_global - elem_adr
    elem_data_idx1 = flex_elemdataadr[flexid] + e1 * (dim + 1)
    v1_indices = _get_element_vertices(flex_elem, dim, elem_data_idx1)
    unique_thread_id = worldid * n_total_elems + elem1_global
    offset1 = unique_thread_id * 8
    for idx in range(dim + 1):
        workspace_verts_out[offset1 + idx] = flexvert_xpos_in[worldid, vert_adr + v1_indices[idx]]
    for e2 in range(e1 + 1, elem_num):
        elem_data_idx2 = flex_elemdataadr[flexid] + e2 * (dim + 1)
        v2_indices = _get_element_vertices(flex_elem, dim, elem_data_idx2)
        if _exclude_self_collision(flex_vertbodyid, v1_indices, dim + 1, v2_indices, dim + 1, vert_adr):
            continue
        overlap = _elements_overlap(flexvert_xpos_in, dim, radius, v1_indices, v2_indices, vert_adr, worldid)
        if not overlap:
            continue
        if dim == 1:
            p0 = workspace_verts_out[offset1]
            p1 = workspace_verts_out[offset1 + 1]
            cap1_pos = 0.5 * (p0 + p1)
            cap1_axis = ek.math.normalize(p1 - p0)
            cap1_half_len = 0.5 * ek.math.length(p1 - p0)
            p2_0 = flexvert_xpos_in[worldid, vert_adr + v2_indices[0]]
            p2_1 = flexvert_xpos_in[worldid, vert_adr + v2_indices[1]]
            cap2_pos = 0.5 * (p2_0 + p2_1)
            cap2_axis = ek.math.normalize(p2_1 - p2_0)
            cap2_half_len = 0.5 * ek.math.length(p2_1 - p2_0)
            margin = 0.0
            (contact_dist, contact_pos, contact_normal) = capsule_capsule(cap1_pos, cap1_axis, radius, cap1_half_len, cap2_pos, cap2_axis, radius, cap2_half_len, margin)
            for c in range(2):
                d_val = contact_dist[c]
                if d_val < 0.0:
                    _write_candidate_contact(max_candidates, d_val, contact_pos[c], contact_normal[c], -2, flexid, e1, e2, worldid, cand_dist_out, cand_pos_out, cand_nrm_out, cand_geom_out, cand_flex_out, cand_elem_out, cand_vert_out, cand_worldid_out, cand_type_out, cand_geomcollisionid_out, ncand_out)
        else:
            offset2 = unique_thread_id * 8 + 4
            for idx in range(dim + 1):
                workspace_verts_out[offset2 + idx] = flexvert_xpos_in[worldid, vert_adr + v2_indices[idx]]
            geom1 = Geom()
            geom1.pos = ek.vec3(0.0)
            geom1.rot = ek.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
            geom1.size = ek.vec3(0.0)
            geom1.margin = 2.0 * radius
            geom1.vert = workspace_verts_out
            geom1.vertadr = offset1
            geom1.vertnum = dim + 1
            geom1.graphadr = -1
            geom1.index = -1
            geom2 = Geom()
            geom2.pos = ek.vec3(0.0)
            geom2.rot = ek.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
            geom2.size = ek.vec3(0.0)
            geom2.margin = 2.0 * radius
            geom2.vert = workspace_verts_out
            geom2.vertadr = offset2
            geom2.vertnum = dim + 1
            geom2.graphadr = -1
            geom2.index = -1
            center1 = ek.vec3(0.0)
            for idx in range(dim + 1):
                center1 += workspace_verts_out[offset1 + idx]
            center1 = center1 / float(dim + 1)
            center2 = ek.vec3(0.0)
            for idx in range(dim + 1):
                center2 += workspace_verts_out[offset2 + idx]
            center2 = center2 / float(dim + 1)
            tol = opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]]
            (dist, ncontact, w1, w2, _) = ccd(tol, 2.0 * radius, gjk_iterations, epa_iterations, geom1, geom2, int(GeomType.MESH), int(GeomType.MESH), center1, center2, epa_vert_out[unique_thread_id], epa_vert_index_out[unique_thread_id], epa_face_out[unique_thread_id], epa_pr_out[unique_thread_id], epa_norm2_out[unique_thread_id], epa_horizon_out[unique_thread_id])
            phys_dist = dist
            if ncontact > 0 and phys_dist < 0.0:
                p1_0 = workspace_verts_out[offset1]
                p1_1 = workspace_verts_out[offset1 + 1]
                p1_2 = workspace_verts_out[offset1 + 2]
                p2_0 = workspace_verts_out[offset2]
                p2_1 = workspace_verts_out[offset2 + 1]
                p2_2 = workspace_verts_out[offset2 + 2]
                if not (_inside_triangle(w1, p1_0, p1_1, p1_2, 0.2) and _inside_triangle(w2, p2_0, p2_1, p2_2, 0.2)):
                    continue
                pos = 0.5 * (w1 + w2)
                nrm = ek.math.normalize(w1 - w2)
                _write_candidate_contact(max_candidates, phys_dist, pos, nrm, -2, flexid, e1, e2, worldid, cand_dist_out, cand_pos_out, cand_nrm_out, cand_geom_out, cand_flex_out, cand_elem_out, cand_vert_out, cand_worldid_out, cand_type_out, cand_geomcollisionid_out, ncand_out)

@ek.kernel
def _flex_narrowphase_unified(ngeom: int, nflex: int, opt_ccd_tolerance: ek.array[float], geom_type: ek.array[int], geom_condim: ek.array[int], geom_dataid: ek.array2d[int], geom_priority: ek.array[int], geom_solmix: ek.array2d[float], geom_solref: ek.array2d[ek.vec2], geom_solimp: ek.array2d[vec5], geom_size: ek.array2d[ek.vec3], geom_friction: ek.array2d[ek.vec3], geom_margin: ek.array2d[float], geom_gap: ek.array2d[float], flex_condim: ek.array[int], flex_priority: ek.array[int], flex_solmix: ek.array[float], flex_solref: ek.array[ek.vec2], flex_solimp: ek.array[vec5], flex_friction: ek.array[ek.vec3], flex_margin: ek.array[float], flex_gap: ek.array[float], flex_dim: ek.array[int], flex_vertadr: ek.array[int], flex_radius: ek.array[float], mesh_vertadr: ek.array[int], mesh_vertnum: ek.array[int], mesh_graphadr: ek.array[int], mesh_vert: ek.array[ek.vec3], mesh_graph: ek.array[int], mesh_pos: ek.array[ek.vec3], mesh_polynormal: ek.array[ek.vec3], mesh_polyvertadr: ek.array[int], mesh_polyvert: ek.array[int], mesh_polymapadr: ek.array[int], mesh_polymapnum: ek.array[int], mesh_polymap: ek.array[int], geom_xpos_in: ek.array2d[ek.vec3], geom_xmat_in: ek.array2d[ek.mat33], flexvert_xpos_in: ek.array2d[ek.vec3], nworld_in: int, naconmax_in: int, naccdmax_in: int, ncollision_in: ek.array[int], triadr: ek.array[int], flex_tridataadr: ek.array[int], flex_tri: ek.array[int], flex_triflexid: ek.array[int], collision_pair_in: ek.array[ek.vec2i], collision_worldid_in: ek.array[int], epa_vert: ek.array2d[ek.vec3], epa_vert_index: ek.array2d[int], epa_face: ek.array2d[int], epa_pr: ek.array2d[ek.vec3], epa_norm2: ek.array2d[float], epa_horizon: ek.array2d[int], nccd: ek.array[int], ccd_iterations: int, max_candidates: int, cand_dist_out: ek.array[float], cand_pos_out: ek.array[ek.vec3], cand_nrm_out: ek.array[ek.vec3], cand_geom_out: ek.array[ek.vec2i], cand_flex_out: ek.array[ek.vec2i], cand_elem_out: ek.array[ek.vec2i], cand_vert_out: ek.array[ek.vec2i], cand_worldid_out: ek.array[int], cand_type_out: ek.array[int], cand_geomcollisionid_out: ek.array[int], ncand_out: ek.array[int]):
    collisionid = ek.tid()
    if collisionid >= ncollision_in[0] or collisionid >= collision_pair_in.shape[0]:
        return
    pair = collision_pair_in[collisionid]
    tri_id = pair[0]
    geomid = pair[1]
    gtype = geom_type[geomid]
    if gtype != int(GeomType.SPHERE) and gtype != int(GeomType.CAPSULE) and (gtype != int(GeomType.BOX)) and (gtype != int(GeomType.CYLINDER)) and (gtype != int(GeomType.MESH)):
        return
    worldid = collision_worldid_in[collisionid]
    flexid = flex_triflexid[tri_id]
    vert_adr = flex_vertadr[flexid]
    tri_radius = flex_radius[flexid]
    tri_margin = flex_margin[flexid]
    local_tri_id = tri_id - triadr[flexid]
    tri_data_idx = flex_tridataadr[flexid] + local_tri_id * 3
    v0_local = flex_tri[tri_data_idx]
    v1_local = flex_tri[tri_data_idx + 1]
    v2_local = flex_tri[tri_data_idx + 2]
    t1 = flexvert_xpos_in[worldid, vert_adr + v0_local]
    t2 = flexvert_xpos_in[worldid, vert_adr + v1_local]
    t3 = flexvert_xpos_in[worldid, vert_adr + v2_local]
    geom_margin_val = geom_margin[worldid % geom_margin.shape[0], geomid]
    margin = geom_margin_val + tri_margin
    geom_pos = geom_xpos_in[worldid, geomid]
    geom_rot = geom_xmat_in[worldid, geomid]
    geom_size_val = geom_size[worldid % geom_size.shape[0], geomid]
    if gtype == int(GeomType.MESH):
        ccdid = ek.intrinsic.atomic_add(nccd, 0, 1)
        if ccdid >= naccdmax_in:
            return
        else:
            did = geom_dataid[worldid % geom_dataid.shape[0], geomid]
            tolerance = opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]]
            _collide_mesh_triangle(mesh_vertadr, mesh_vertnum, mesh_graphadr, mesh_vert, mesh_graph, mesh_pos, mesh_polynormal, mesh_polyvertadr, mesh_polyvert, mesh_polymapadr, mesh_polymapnum, mesh_polymap, max_candidates, geom_pos, geom_rot, geom_size_val, t1, t2, t3, tri_radius, margin, geomid, flexid, local_tri_id, v0_local, v1_local, v2_local, worldid, did, epa_vert[ccdid], epa_vert_index[ccdid], epa_face[ccdid], epa_pr[ccdid], epa_norm2[ccdid], epa_horizon[ccdid], tolerance, ccd_iterations, cand_dist_out, cand_pos_out, cand_nrm_out, cand_geom_out, cand_flex_out, cand_elem_out, cand_vert_out, cand_worldid_out, cand_type_out, cand_geomcollisionid_out, ncand_out)
    else:
        _collide_geom_triangle_detect(max_candidates, gtype, geom_pos, geom_rot, geom_size_val, t1, t2, t3, tri_radius, margin, geomid, flexid, local_tri_id, -1, worldid, cand_dist_out, cand_pos_out, cand_nrm_out, cand_geom_out, cand_flex_out, cand_elem_out, cand_vert_out, cand_worldid_out, cand_type_out, cand_geomcollisionid_out, ncand_out)

@ek.kernel
def _filter_flex_candidates(max_candidates: int, ncand: ek.array[int], epsilon: float, cand_dist: ek.array[float], cand_pos: ek.array[ek.vec3], cand_geom: ek.array[ek.vec2i], cand_flex: ek.array[ek.vec2i], cand_worldid: ek.array[int], cand_active_out: ek.array[int]):
    i = ek.tid()
    limit = ncand[0]
    if i >= limit:
        return
    geom_i = cand_geom[i][0]
    flex_i = cand_flex[i][1]
    world_i = cand_worldid[i]
    pos_i = cand_pos[i]
    dist_i = cand_dist[i]
    keep = int(1)
    for j in range(max_candidates):
        if j >= limit:
            break
        if j == i:
            continue
        geom_j = cand_geom[j][0]
        if geom_i >= 0 and geom_j >= 0 and (geom_j == geom_i) or (geom_i < 0 and geom_j < 0):
            flex_j = cand_flex[j][1]
            if flex_j == flex_i:
                world_j = cand_worldid[j]
                if world_j == world_i:
                    pos_j = cand_pos[j]
                    dist_j = cand_dist[j]
                    diff = pos_i - pos_j
                    if ek.math.dot(diff, diff) < epsilon * epsilon:
                        if dist_j < dist_i:
                            keep = 0
                        elif dist_j == dist_i and j < i:
                            keep = 0
    cand_active_out[i] = keep

@ek.kernel
def _write_filtered_contacts(geom_type: ek.array[int], geom_condim: ek.array[int], geom_priority: ek.array[int], geom_solmix: ek.array2d[float], geom_solref: ek.array2d[ek.vec2], geom_solimp: ek.array2d[vec5], geom_friction: ek.array2d[ek.vec3], geom_margin: ek.array2d[float], geom_gap: ek.array2d[float], flex_condim: ek.array[int], flex_priority: ek.array[int], flex_solmix: ek.array[float], flex_solref: ek.array[ek.vec2], flex_solimp: ek.array[vec5], flex_friction: ek.array[ek.vec3], flex_margin: ek.array[float], flex_gap: ek.array[float], flex_dim: ek.array[int], naconmax_in: int, ncand: ek.array[int], cand_dist: ek.array[float], cand_pos: ek.array[ek.vec3], cand_nrm: ek.array[ek.vec3], cand_geom: ek.array[ek.vec2i], cand_flex: ek.array[ek.vec2i], cand_elem: ek.array[ek.vec2i], cand_vert: ek.array[ek.vec2i], cand_worldid: ek.array[int], cand_type: ek.array[int], cand_geomcollisionid: ek.array[int], cand_active: ek.array[int], contact_dist_out: ek.array[float], contact_pos_out: ek.array[ek.vec3], contact_frame_out: ek.array[ek.mat33], contact_includemargin_out: ek.array[float], contact_friction_out: ek.array[vec5], contact_solref_out: ek.array[ek.vec2], contact_solreffriction_out: ek.array[ek.vec2], contact_solimp_out: ek.array[vec5], contact_dim_out: ek.array[int], contact_geom_out: ek.array[ek.vec2i], contact_flex_out: ek.array[ek.vec2i], contact_elem_out: ek.array[ek.vec2i], contact_vert_out: ek.array[ek.vec2i], contact_worldid_out: ek.array[int], contact_type_out: ek.array[int], contact_geomcollisionid_out: ek.array[int], nacon_out: ek.array[int]):
    i = ek.tid()
    if i >= ncand[0]:
        return
    if cand_active[i] == 0:
        return
    geomid = cand_geom[i][0]
    worldid = cand_worldid[i]
    condim = int(0)
    margin = float(0.0)
    gap = float(0.0)
    solref = ek.vec2(0.0, 0.0)
    solimp = vec5(0.0, 0.0, 0.0, 0.0, 0.0)
    friction = vec5(0.0, 0.0, 0.0, 0.0, 0.0)
    if geomid >= 0:
        flexid = cand_flex[i][1]
        geom_margin_val = geom_margin[worldid % geom_margin.shape[0], geomid]
        tri_margin = flex_margin[flexid]
        margin = geom_margin_val + tri_margin
        (condim, gap, solref, solimp, friction) = _mix_flex_contact_params(geom_condim[geomid], geom_priority[geomid], geom_solmix[worldid % geom_solmix.shape[0], geomid], geom_solref[worldid % geom_solref.shape[0], geomid], geom_solimp[worldid % geom_solimp.shape[0], geomid], geom_friction[worldid % geom_friction.shape[0], geomid], geom_gap[worldid % geom_gap.shape[0], geomid], flex_condim[flexid], flex_priority[flexid], flex_solmix[flexid], flex_solref[flexid], flex_solimp[flexid], flex_friction[flexid], flex_gap[flexid])
    else:
        flex1 = cand_flex[i][0]
        flex2 = cand_flex[i][1]
        margin = 0.0
        gap = 0.0
        (mixed_condim, _, solref, solimp, friction) = _mix_flex_contact_params(flex_condim[flex1], flex_priority[flex1], flex_solmix[flex1], flex_solref[flex1], flex_solimp[flex1], flex_friction[flex1], 0.0, flex_condim[flex2], flex_priority[flex2], flex_solmix[flex2], flex_solref[flex2], flex_solimp[flex2], flex_friction[flex2], 0.0)
        if cand_vert[i][0] >= 0 and flex_dim[flex1] == 3:
            condim = 1
        else:
            condim = mixed_condim
    if cand_dist[i] >= margin:
        return
    id_ = ek.intrinsic.atomic_add(nacon_out, 0, 1)
    if id_ >= naconmax_in:
        return
    contact_dist_out[id_] = cand_dist[i]
    contact_pos_out[id_] = cand_pos[i]
    contact_frame_out[id_] = make_frame(cand_nrm[i])
    if geomid >= 0 and geom_type[geomid] == int(GeomType.PLANE):
        contact_includemargin_out[id_] = margin - gap
    else:
        contact_includemargin_out[id_] = margin
    contact_friction_out[id_] = friction
    contact_solref_out[id_] = solref
    contact_solreffriction_out[id_] = solref
    contact_solimp_out[id_] = solimp
    contact_dim_out[id_] = condim
    contact_geom_out[id_] = cand_geom[i]
    contact_flex_out[id_] = cand_flex[i]
    contact_elem_out[id_] = cand_elem[i]
    contact_vert_out[id_] = cand_vert[i]
    contact_worldid_out[id_] = cand_worldid[i]
    contact_type_out[id_] = cand_type[i]
    contact_geomcollisionid_out[id_] = cand_geomcollisionid[i]

def flex_broadphase(m: Model, d: Data):
    """Precompute dynamic flex object bounding boxes."""
    device = str(d.flexvert_xpos.device)
    ek.launch(_flex_broadphase_bounds, device=device, dim=(d.nworld, m.nflex), args=[m.flex_margin, m.flex_gap, m.flex_vertadr, m.flex_vertnum, m.flex_radius, d.flexvert_xpos, d.flex_aabb_min, d.flex_aabb_max])

def flex_collision(m: Model, d: Data, ctx):
    """Runs collision detection between geoms and flex elements."""
    if m.nflex == 0:
        return
    device = str(d.flexvert_xpos.device)
    cand_dist = ek.empty(d.naconmax, dtype=float, device=device)
    cand_pos = ek.empty(d.naconmax, dtype=ek.vec3, device=device)
    cand_nrm = ek.empty(d.naconmax, dtype=ek.vec3, device=device)
    cand_geom = ek.empty(d.naconmax, dtype=ek.vec2i, device=device)
    cand_flex = ek.empty(d.naconmax, dtype=ek.vec2i, device=device)
    cand_elem = ek.empty(d.naconmax, dtype=ek.vec2i, device=device)
    cand_vert = ek.empty(d.naconmax, dtype=ek.vec2i, device=device)
    cand_worldid = ek.empty(d.naconmax, dtype=int, device=device)
    cand_type = ek.empty(d.naconmax, dtype=int, device=device)
    cand_geomcollisionid = ek.empty(d.naconmax, dtype=int, device=device)
    ncand = ek.zeros(1, dtype=int, device=device)
    epa_iterations = m.opt.ccd_iterations
    if m.nmesh > 0:
        mesh_epa_vert = ek.empty(shape=(d.naccdmax, 10 + 2 * epa_iterations), dtype=ek.vec3, device=device)
        mesh_epa_vert_index = ek.empty(shape=(d.naccdmax, 10 + 2 * epa_iterations), dtype=int, device=device)
        mesh_epa_face = ek.empty(shape=(d.naccdmax, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=int, device=device)
        mesh_epa_pr = ek.empty(shape=(d.naccdmax, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=ek.vec3, device=device)
        mesh_epa_norm2 = ek.empty(shape=(d.naccdmax, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=float, device=device)
        mesh_epa_horizon = ek.empty(shape=(d.naccdmax, MJ_MAX_EPAHORIZON), dtype=int, device=device)
        mesh_nccd = ek.zeros(1, dtype=int, device=device)
    else:
        mesh_epa_vert = ek.empty(shape=(1, 1), dtype=ek.vec3, device=device)
        mesh_epa_vert_index = ek.empty(shape=(1, 1), dtype=int, device=device)
        mesh_epa_face = ek.empty(shape=(1, 1), dtype=int, device=device)
        mesh_epa_pr = ek.empty(shape=(1, 1), dtype=ek.vec3, device=device)
        mesh_epa_norm2 = ek.empty(shape=(1, 1), dtype=float, device=device)
        mesh_epa_horizon = ek.empty(shape=(1, 1), dtype=int, device=device)
        mesh_nccd = ek.zeros(1, dtype=int, device=device)
    ncollision_dim2 = ek.zeros(1, dtype=int, device=device)
    ncollision_dim3 = ek.zeros(1, dtype=int, device=device)
    ncollision_plane = ek.zeros(1, dtype=int, device=device)
    flex_broadphase(m, d)
    if m.flexelem_geom_pair_filtered.shape[0] > 0:
        ek.launch(_flex_broadphase_unified, device=device, dim=(d.nworld, m.flexelem_geom_pair_filtered.shape[0]), args=[m.ngeom, m.nflex, m.geom_type, m.geom_size, m.geom_aabb, m.geom_rbound, m.geom_margin, m.flex_margin, m.flex_dim, m.flex_vertadr, m.flex_radius, d.geom_xpos, d.geom_xmat, d.flexvert_xpos, d.naconmax, d.flex_aabb_min, d.flex_aabb_max, m.flex_elemadr, m.flex_elemdataadr, m.flex_elem, m.flexelem_geom_pair_filtered, m.flex_elemflexid, ncollision_dim2, ctx.collision_pair, ctx.collision_worldid])
        ek.launch(_flex_narrowphase_unified, device=device, dim=d.naconmax, args=[m.ngeom, m.nflex, m.opt.ccd_tolerance, m.geom_type, m.geom_condim, m.geom_dataid, m.geom_priority, m.geom_solmix, m.geom_solref, m.geom_solimp, m.geom_size, m.geom_friction, m.geom_margin, m.geom_gap, m.flex_condim, m.flex_priority, m.flex_solmix, m.flex_solref, m.flex_solimp, m.flex_friction, m.flex_margin, m.flex_gap, m.flex_dim, m.flex_vertadr, m.flex_radius, m.mesh_vertadr, m.mesh_vertnum, m.mesh_graphadr, m.mesh_vert, m.mesh_graph, m.mesh_pos, m.mesh_polynormal, m.mesh_polyvertadr, m.mesh_polyvert, m.mesh_polymapadr, m.mesh_polymapnum, m.mesh_polymap, d.geom_xpos, d.geom_xmat, d.flexvert_xpos, d.nworld, d.naconmax, d.naccdmax, ncollision_dim2, m.flex_elemadr, m.flex_elemdataadr, m.flex_elem, m.flex_elemflexid, ctx.collision_pair, ctx.collision_worldid, mesh_epa_vert, mesh_epa_vert_index, mesh_epa_face, mesh_epa_pr, mesh_epa_norm2, mesh_epa_horizon, mesh_nccd, epa_iterations, d.naconmax, cand_dist, cand_pos, cand_nrm, cand_geom, cand_flex, cand_elem, cand_vert, cand_worldid, cand_type, cand_geomcollisionid, ncand])
    if m.flexshell_geom_pair_filtered.shape[0] > 0:
        ek.launch(_flex_broadphase_unified, device=device, dim=(d.nworld, m.flexshell_geom_pair_filtered.shape[0]), args=[m.ngeom, m.nflex, m.geom_type, m.geom_size, m.geom_aabb, m.geom_rbound, m.geom_margin, m.flex_margin, m.flex_dim, m.flex_vertadr, m.flex_radius, d.geom_xpos, d.geom_xmat, d.flexvert_xpos, d.naconmax, d.flex_aabb_min, d.flex_aabb_max, m.flex_shelladr, m.flex_shelldataadr, m.flex_shell, m.flexshell_geom_pair_filtered, m.flex_shellflexid, ncollision_dim3, ctx.collision_pair, ctx.collision_worldid])
        ek.launch(_flex_narrowphase_unified, device=device, dim=d.naconmax, args=[m.ngeom, m.nflex, m.opt.ccd_tolerance, m.geom_type, m.geom_condim, m.geom_dataid, m.geom_priority, m.geom_solmix, m.geom_solref, m.geom_solimp, m.geom_size, m.geom_friction, m.geom_margin, m.geom_gap, m.flex_condim, m.flex_priority, m.flex_solmix, m.flex_solref, m.flex_solimp, m.flex_friction, m.flex_margin, m.flex_gap, m.flex_dim, m.flex_vertadr, m.flex_radius, m.mesh_vertadr, m.mesh_vertnum, m.mesh_graphadr, m.mesh_vert, m.mesh_graph, m.mesh_pos, m.mesh_polynormal, m.mesh_polyvertadr, m.mesh_polyvert, m.mesh_polymapadr, m.mesh_polymapnum, m.mesh_polymap, d.geom_xpos, d.geom_xmat, d.flexvert_xpos, d.nworld, d.naconmax, d.naccdmax, ncollision_dim3, m.flex_shelladr, m.flex_shelldataadr, m.flex_shell, m.flex_shellflexid, ctx.collision_pair, ctx.collision_worldid, mesh_epa_vert, mesh_epa_vert_index, mesh_epa_face, mesh_epa_pr, mesh_epa_norm2, mesh_epa_horizon, mesh_nccd, epa_iterations, d.naconmax, cand_dist, cand_pos, cand_nrm, cand_geom, cand_flex, cand_elem, cand_vert, cand_worldid, cand_type, cand_geomcollisionid, ncand])
    if m.flexvert_geom_pair_filtered.shape[0] > 0:
        ek.launch(_flex_broadphase_plane, device=device, dim=(d.nworld, m.flexvert_geom_pair_filtered.shape[0]), args=[m.ngeom, m.geom_type, m.geom_margin, m.flex_margin, m.flex_vertadr, m.flex_radius, m.flexvert_geom_pair_filtered, m.flex_vertflexid, d.geom_xpos, d.geom_xmat, d.flexvert_xpos, d.naconmax, d.flex_aabb_min, d.flex_aabb_max, ncollision_plane, ctx.collision_pair, ctx.collision_worldid])
        ek.launch(_flex_plane_narrowphase, device=device, dim=d.naconmax, args=[m.ngeom, m.nflexvert, m.geom_type, m.geom_condim, m.geom_priority, m.geom_solmix, m.geom_solref, m.geom_solimp, m.geom_friction, m.geom_margin, m.geom_gap, m.flex_condim, m.flex_priority, m.flex_solmix, m.flex_solref, m.flex_solimp, m.flex_friction, m.flex_margin, m.flex_gap, m.flex_vertadr, m.flex_radius, m.flex_vertflexid, d.geom_xpos, d.geom_xmat, d.flexvert_xpos, d.nworld, d.naconmax, ncollision_plane, ctx.collision_pair, ctx.collision_worldid, d.contact.dist, d.contact.pos, d.contact.frame, d.contact.includemargin, d.contact.friction, d.contact.solref, d.contact.solreffriction, d.contact.solimp, d.contact.dim, d.contact.geom, d.contact.flex, d.contact.vert, d.contact.worldid, d.contact.type, d.contact.geomcollisionid, d.nacon])
    if m.nflexvert > 0:
        ek.launch(_flex_geom_vertex_narrowphase_detect, device=device, dim=(d.nworld, m.nflexvert), args=[m.ngeom, m.nflexvert, m.geom_type, m.geom_contype, m.geom_conaffinity, m.geom_size, m.geom_margin, m.flex_contype, m.flex_conaffinity, m.flex_margin, m.flex_dim, m.flex_vertadr, m.flex_radius, m.flex_vertflexid, d.geom_xpos, d.geom_xmat, d.flexvert_xpos, d.nworld, d.naconmax, cand_dist, cand_pos, cand_nrm, cand_geom, cand_flex, cand_elem, cand_vert, cand_worldid, cand_type, cand_geomcollisionid, ncand])
    if m.nflexevpair > 0:
        ek.launch(_flex_internal_collisions_detect, device=device, dim=(d.nworld, m.nflexevpair), args=[m.nflex, m.flex_margin, m.flex_internal, m.flex_dim, m.flex_vertadr, m.flex_elemdataadr, m.flex_evpairadr, m.flex_evpairnum, m.flex_elem, m.flex_evpair, m.flex_radius, m.flex_evpairflexid, d.flexvert_xpos, d.naconmax, cand_dist, cand_pos, cand_nrm, cand_geom, cand_flex, cand_elem, cand_vert, cand_worldid, cand_type, cand_geomcollisionid, ncand])
    if m.nflexelem > 0:
        ek.launch(_flex_tet_internal_collisions_detect, device=device, dim=(d.nworld, m.nflexelem), args=[m.nflex, m.flex_dim, m.flex_vertadr, m.flex_elemadr, m.flex_elemnum, m.flex_elemdataadr, m.flex_elem, m.flex_radius, m.flex_elemflexid, d.flexvert_xpos, d.naconmax, cand_dist, cand_pos, cand_nrm, cand_geom, cand_flex, cand_elem, cand_vert, cand_worldid, cand_type, cand_geomcollisionid, ncand])
    selfcollide_enabled = m.has_flex_selfcollide
    if selfcollide_enabled and m.nflexelem > 0:
        workspace_verts = ek.empty(d.nworld * m.nflexelem * 8, dtype=ek.vec3, device=device)
        epa_iterations = m.opt.ccd_iterations
        if m.max_flex_dim > 1:
            epa_vert = ek.empty(shape=(d.nworld * m.nflexelem, 10 + 2 * epa_iterations), dtype=ek.vec3, device=device)
            epa_vert_index = ek.empty(shape=(d.nworld * m.nflexelem, 10 + 2 * epa_iterations), dtype=int, device=device)
            epa_face = ek.empty(shape=(d.nworld * m.nflexelem, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=int, device=device)
            epa_pr = ek.empty(shape=(d.nworld * m.nflexelem, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=ek.vec3, device=device)
            epa_norm2 = ek.empty(shape=(d.nworld * m.nflexelem, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=float, device=device)
            epa_horizon = ek.empty(shape=(d.nworld * m.nflexelem, MJ_MAX_EPAHORIZON), dtype=int, device=device)
        else:
            epa_vert = ek.empty(shape=(1, 1), dtype=ek.vec3, device=device)
            epa_vert_index = ek.empty(shape=(1, 1), dtype=int, device=device)
            epa_face = ek.empty(shape=(1, 1), dtype=int, device=device)
            epa_pr = ek.empty(shape=(1, 1), dtype=ek.vec3, device=device)
            epa_norm2 = ek.empty(shape=(1, 1), dtype=float, device=device)
            epa_horizon = ek.empty(shape=(1, 1), dtype=int, device=device)
        ek.launch(_flex_active_element_collisions_detect, device=device, dim=(d.nworld, m.nflexelem), args=[m.nflex, m.opt.ccd_tolerance, m.flex_selfcollide, m.flex_dim, m.flex_vertadr, m.flex_elemadr, m.flex_elemnum, m.flex_elemdataadr, m.flex_vertbodyid, m.flex_elem, m.flex_radius, m.flex_elemflexid, d.flexvert_xpos, d.naconmax, m.opt.ccd_iterations, epa_iterations, m.nflexelem, workspace_verts, epa_vert, epa_vert_index, epa_face, epa_pr, epa_norm2, epa_horizon, cand_dist, cand_pos, cand_nrm, cand_geom, cand_flex, cand_elem, cand_vert, cand_worldid, cand_type, cand_geomcollisionid, ncand])
    cand_active = ek.empty(d.naconmax, dtype=int, device=device)
    ek.launch(_filter_flex_candidates, device=device, dim=d.naconmax, args=[d.naconmax, ncand, 0.001, cand_dist, cand_pos, cand_geom, cand_flex, cand_worldid, cand_active])
    ek.launch(_write_filtered_contacts, device=device, dim=d.naconmax, args=[m.geom_type, m.geom_condim, m.geom_priority, m.geom_solmix, m.geom_solref, m.geom_solimp, m.geom_friction, m.geom_margin, m.geom_gap, m.flex_condim, m.flex_priority, m.flex_solmix, m.flex_solref, m.flex_solimp, m.flex_friction, m.flex_margin, m.flex_gap, m.flex_dim, d.naconmax, ncand, cand_dist, cand_pos, cand_nrm, cand_geom, cand_flex, cand_elem, cand_vert, cand_worldid, cand_type, cand_geomcollisionid, cand_active, d.contact.dist, d.contact.pos, d.contact.frame, d.contact.includemargin, d.contact.friction, d.contact.solref, d.contact.solreffriction, d.contact.solimp, d.contact.dim, d.contact.geom, d.contact.flex, d.contact.elem, d.contact.vert, d.contact.worldid, d.contact.type, d.contact.geomcollisionid, d.nacon])
