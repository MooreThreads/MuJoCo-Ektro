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

from dataclasses import dataclass
from typing import Any

import ektro as ek
from mujoco_ektro._src.types import ContactType
from mujoco_ektro._src.types import GeomType
from mujoco_ektro._src.types import MJ_MINMU
from mujoco_ektro._src.types import MJ_MINVAL
from mujoco_ektro._src.types import mat63
from mujoco_ektro._src.types import vec5


@ek.cls(native=True)
class Geom:
    pos: ek.vec3
    rot: ek.mat33
    size: ek.vec3
    normal: ek.vec3
    hfprism: mat63
    vertadr: ek.int32
    vertnum: ek.int32
    graphadr: ek.int32
    mesh_polynum: ek.int32
    mesh_polyadr: ek.int32
    index: ek.int32
    margin: ek.float32
    vert: ek.array[ek.vec3]
    graph: ek.array[ek.int32]
    mesh_polynormal: ek.array[ek.vec3]
    mesh_polyvertadr: ek.array[ek.int32]
    mesh_polyvertnum: ek.array[ek.int32]
    mesh_polyvert: ek.array[ek.int32]
    mesh_polymapadr: ek.array[ek.int32]
    mesh_polymapnum: ek.array[ek.int32]
    mesh_polymap: ek.array[ek.int32]

    def __init__(self):
        self.pos = ek.vec3()
        self.rot = ek.mat33()
        self.size = ek.vec3()
        self.normal = ek.vec3()
        self.hfprism = mat63()
        self.vertadr = -1
        self.vertnum = -1
        self.graphadr = -1
        self.mesh_polynum = -1
        self.mesh_polyadr = -1
        self.index = -1
        self.margin = 0.0
        self.vert = None
        self.graph = None
        self.mesh_polynormal = None
        self.mesh_polyvertadr = None
        self.mesh_polyvertnum = None
        self.mesh_polyvert = None
        self.mesh_polymapadr = None
        self.mesh_polymapnum = None
        self.mesh_polymap = None


@ek.func
def _safe_div_collision_core(num: float, denom: float) -> float:
    if ek.math.abs(denom) < MJ_MINVAL:
        return 0.0
    return num / denom


@ek.func
def _mix_contact_friction(friction: ek.vec3) -> vec5:
    return vec5(
        ek.math.max(MJ_MINMU, friction[0]),
        ek.math.max(MJ_MINMU, friction[0]),
        ek.math.max(MJ_MINMU, friction[1]),
        ek.math.max(MJ_MINMU, friction[2]),
        ek.math.max(MJ_MINMU, friction[2]),
    )


@ek.func
def contact_params(
    geom_condim: ek.array[ek.int32],
    geom_priority: ek.array[ek.int32],
    geom_solmix: ek.array2d[ek.float32],
    geom_solref: ek.array2d[ek.vec2],
    geom_solimp: ek.array2d[vec5],
    geom_friction: ek.array2d[ek.vec3],
    geom_margin: ek.array2d[ek.float32],
    geom_gap: ek.array2d[ek.float32],
    pair_dim: ek.array[ek.int32],
    pair_solref: ek.array2d[ek.vec2],
    pair_solreffriction: ek.array2d[ek.vec2],
    pair_solimp: ek.array2d[vec5],
    pair_margin: ek.array2d[ek.float32],
    pair_gap: ek.array2d[ek.float32],
    pair_friction: ek.array2d[vec5],
    collision_pair_in: ek.array[ek.vec2i],
    collision_pairid_in: ek.array[ek.vec2i],
    cid: int,
    worldid: int,
) -> tuple[ek.vec2i, ek.float32, ek.float32, ek.int32, vec5, ek.vec2, ek.vec2, vec5]:
    geoms = collision_pair_in[cid]
    pairid = collision_pairid_in[cid][0]

    margin = ek.float32(0.0)
    gap = ek.float32(0.0)
    condim = ek.int32(0)
    friction = vec5(0.0, 0.0, 0.0, 0.0, 0.0)
    solref = ek.vec2(0.0, 0.0)
    solreffriction = ek.vec2(0.0, 0.0)
    solimp = vec5(0.0, 0.0, 0.0, 0.0, 0.0)

    if pairid > -1:
        pair_row = worldid % pair_margin.shape[0]
        margin = pair_margin[pair_row, pairid]
        gap = pair_gap[pair_row, pairid]
        condim = pair_dim[pairid]
        friction = pair_friction[worldid % pair_friction.shape[0], pairid]
        solref = pair_solref[worldid % pair_solref.shape[0], pairid]
        solreffriction = pair_solreffriction[worldid % pair_solreffriction.shape[0], pairid]
        solimp = pair_solimp[worldid % pair_solimp.shape[0], pairid]
    else:
        g1 = geoms[0]
        g2 = geoms[1]
        solmix_id = worldid % geom_solmix.shape[0]
        friction_id = worldid % geom_friction.shape[0]
        solref_id = worldid % geom_solref.shape[0]
        solimp_id = worldid % geom_solimp.shape[0]
        margin_id = worldid % geom_margin.shape[0]
        gap_id = worldid % geom_gap.shape[0]

        solmix1 = geom_solmix[solmix_id, g1]
        solmix2 = geom_solmix[solmix_id, g2]
        condim1 = geom_condim[g1]
        condim2 = geom_condim[g2]
        priority1 = geom_priority[g1]
        priority2 = geom_priority[g2]

        mix = ek.float32(0.5)
        max_geom_friction = geom_friction[friction_id, g1]
        if priority1 > priority2:
            mix = 1.0
            condim = condim1
        elif priority2 > priority1:
            mix = 0.0
            condim = condim2
            max_geom_friction = geom_friction[friction_id, g2]
        else:
            mix = _safe_div_collision_core(solmix1, solmix1 + solmix2)
            if solmix1 < MJ_MINVAL and solmix2 < MJ_MINVAL:
                mix = 0.5
            elif solmix1 < MJ_MINVAL:
                mix = 0.0
            elif solmix2 < MJ_MINVAL:
                mix = 1.0
            condim = ek.math.max(condim1, condim2)
            friction1 = geom_friction[friction_id, g1]
            friction2 = geom_friction[friction_id, g2]
            max_geom_friction = ek.vec3(
                ek.math.max(friction1[0], friction2[0]),
                ek.math.max(friction1[1], friction2[1]),
                ek.math.max(friction1[2], friction2[2]),
            )

        friction = _mix_contact_friction(max_geom_friction)

        solref1 = geom_solref[solref_id, g1]
        solref2 = geom_solref[solref_id, g2]
        if solref1[0] > 0.0 and solref2[0] > 0.0:
            solref = ek.vec2(
                mix * solref1[0] + (1.0 - mix) * solref2[0],
                mix * solref1[1] + (1.0 - mix) * solref2[1],
            )
        else:
            solref = ek.vec2(ek.math.min(solref1[0], solref2[0]), ek.math.min(solref1[1], solref2[1]))

        solimp1 = geom_solimp[solimp_id, g1]
        solimp2 = geom_solimp[solimp_id, g2]
        solimp = vec5(
            mix * solimp1[0] + (1.0 - mix) * solimp2[0],
            mix * solimp1[1] + (1.0 - mix) * solimp2[1],
            mix * solimp1[2] + (1.0 - mix) * solimp2[2],
            mix * solimp1[3] + (1.0 - mix) * solimp2[3],
            mix * solimp1[4] + (1.0 - mix) * solimp2[4],
        )
        margin = geom_margin[margin_id, g1] + geom_margin[margin_id, g2]
        gap = geom_gap[gap_id, g1] + geom_gap[gap_id, g2]

    return geoms, margin, gap, condim, friction, solref, solreffriction, solimp


@ek.func
def write_contact(
    naconmax_in: int,
    id_: int,
    dist_in: float,
    pos_in: ek.vec3,
    frame_in: ek.mat33,
    margin_in: float,
    gap_in: float,
    condim_in: int,
    friction_in: vec5,
    solref_in: ek.vec2,
    solreffriction_in: ek.vec2,
    solimp_in: vec5,
    geoms_in: ek.vec2i,
    pairid_in: ek.vec2i,
    worldid_in: int,
    contact_dist_out: ek.array[ek.float32],
    contact_pos_out: ek.array[ek.vec3],
    contact_frame_out: ek.array[ek.mat33],
    contact_includemargin_out: ek.array[ek.float32],
    contact_friction_out: ek.array[vec5],
    contact_solref_out: ek.array[ek.vec2],
    contact_solreffriction_out: ek.array[ek.vec2],
    contact_solimp_out: ek.array[vec5],
    contact_dim_out: ek.array[ek.int32],
    contact_geom_out: ek.array[ek.vec2i],
    contact_efc_address_out: ek.array2d[ek.int32],
    contact_worldid_out: ek.array[ek.int32],
    contact_type_out: ek.array[ek.int32],
    contact_geomcollisionid_out: ek.array[ek.int32],
    nacon_out: ek.array[ek.int32],
) -> ek.int32:
    active = dist_in < margin_in
    detected = dist_in < margin_in + gap_in
    skip = (pairid_in[0] == -2 or detected == False) and pairid_in[1] == -1
    contact_type = ek.int32(0)
    if pairid_in[0] >= -1 and detected:
        contact_type += ContactType.CONSTRAINT
    if pairid_in[1] >= 0:
        contact_type += ContactType.SENSOR
    cid = -1
    if not skip:
        cid = ek.intrinsic.atomic_add(nacon_out, 0, 1)
    if cid >= 0 and cid < naconmax_in:
        contact_dist_out[cid] = dist_in
        contact_pos_out[cid] = pos_in
        contact_frame_out[cid] = frame_in
        contact_includemargin_out[cid] = margin_in
        contact_friction_out[cid] = friction_in
        contact_solref_out[cid] = solref_in
        contact_solreffriction_out[cid] = solreffriction_in
        contact_solimp_out[cid] = solimp_in
        contact_dim_out[cid] = condim_in
        contact_geom_out[cid] = geoms_in
        contact_worldid_out[cid] = worldid_in
        contact_type_out[cid] = contact_type
        contact_geomcollisionid_out[cid] = id_
        i = 0
        while i < contact_efc_address_out.shape[1]:
            contact_efc_address_out[cid, i] = -1
            i += 1

    if active and cid >= 0 and cid < naconmax_in:
        return 1
    return 0


@ek.func
def _fill_mesh_geom(
    geom: Geom,
    dataid: int,
    mesh_vertadr: ek.array[ek.int32],
    mesh_vertnum: ek.array[ek.int32],
    mesh_graphadr: ek.array[ek.int32],
    mesh_vert: ek.array[ek.vec3],
    mesh_graph: ek.array[ek.int32],
    mesh_polynum: ek.array[ek.int32],
    mesh_polyadr: ek.array[ek.int32],
    mesh_polynormal: ek.array[ek.vec3],
    mesh_polyvertadr: ek.array[ek.int32],
    mesh_polyvertnum: ek.array[ek.int32],
    mesh_polyvert: ek.array[ek.int32],
    mesh_polymapadr: ek.array[ek.int32],
    mesh_polymapnum: ek.array[ek.int32],
    mesh_polymap: ek.array[ek.int32],
) -> Geom:
    if dataid >= 0:
        geom.vertadr = mesh_vertadr[dataid]
        geom.vertnum = mesh_vertnum[dataid]
        geom.graphadr = mesh_graphadr[dataid]
        geom.mesh_polynum = mesh_polynum[dataid]
        geom.mesh_polyadr = mesh_polyadr[dataid]
    else:
        geom.vertadr = -1
        geom.vertnum = -1
        geom.graphadr = -1
        geom.mesh_polynum = -1
        geom.mesh_polyadr = -1

    geom.vert = mesh_vert
    geom.graph = mesh_graph
    geom.mesh_polynormal = mesh_polynormal
    geom.mesh_polyvertadr = mesh_polyvertadr
    geom.mesh_polyvertnum = mesh_polyvertnum
    geom.mesh_polyvert = mesh_polyvert
    geom.mesh_polymapadr = mesh_polymapadr
    geom.mesh_polymapnum = mesh_polymapnum
    geom.mesh_polymap = mesh_polymap
    return geom


@ek.func
def geom_collision_pair(
    geom_type: ek.array[ek.int32],
    geom_dataid: ek.array2d[ek.int32],
    geom_size: ek.array2d[ek.vec3],
    mesh_vertadr: ek.array[ek.int32],
    mesh_vertnum: ek.array[ek.int32],
    mesh_graphadr: ek.array[ek.int32],
    mesh_vert: ek.array[ek.vec3],
    mesh_graph: ek.array[ek.int32],
    mesh_polynum: ek.array[ek.int32],
    mesh_polyadr: ek.array[ek.int32],
    mesh_polynormal: ek.array[ek.vec3],
    mesh_polyvertadr: ek.array[ek.int32],
    mesh_polyvertnum: ek.array[ek.int32],
    mesh_polyvert: ek.array[ek.int32],
    mesh_polymapadr: ek.array[ek.int32],
    mesh_polymapnum: ek.array[ek.int32],
    mesh_polymap: ek.array[ek.int32],
    geom_xpos_in: ek.array2d[ek.vec3],
    geom_xmat_in: ek.array2d[ek.mat33],
    geoms: ek.vec2i,
    worldid: int,
    slot: int,
) -> Geom:
    geom = Geom()
    g = geoms[0]
    if slot != 0:
        g = geoms[1]

    geom.pos = geom_xpos_in[worldid, g]
    geom.rot = geom_xmat_in[worldid, g]
    geom.size = geom_size[worldid % geom_size.shape[0], g]
    geom.normal = ek.vec3(geom.rot[0, 2], geom.rot[1, 2], geom.rot[2, 2])

    dataid_setid = worldid % geom_dataid.shape[0]
    if geom_type[g] == GeomType.MESH:
        geom = _fill_mesh_geom(
            geom,
            geom_dataid[dataid_setid, g],
            mesh_vertadr,
            mesh_vertnum,
            mesh_graphadr,
            mesh_vert,
            mesh_graph,
            mesh_polynum,
            mesh_polyadr,
            mesh_polynormal,
            mesh_polyvertadr,
            mesh_polyvertnum,
            mesh_polyvert,
            mesh_polymapadr,
            mesh_polymapnum,
            mesh_polymap,
        )

    geom.index = -1
    geom.margin = 0.0
    return geom


@dataclass(slots=True)
class CollisionContext:
    collision_pair: Any
    collision_pairid: Any
    collision_worldid: Any


def create_collision_context(naconmax: int, *, device: str = "cpu") -> CollisionContext:
    return CollisionContext(
        collision_pair=ek.array.empty((naconmax,), dtype=ek.vec2i, device=device),
        collision_pairid=ek.array.empty((naconmax,), dtype=ek.vec2i, device=device),
        collision_worldid=ek.array.empty((naconmax,), dtype=ek.int32, device=device),
    )
