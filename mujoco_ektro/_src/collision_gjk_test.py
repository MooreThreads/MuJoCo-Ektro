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
from mujoco_ektro import Data
from mujoco_ektro import GeomType
from mujoco_ektro import Model
from mujoco_ektro import test_data
from mujoco_ektro._src.collision_core import Geom
from mujoco_ektro._src.collision_gjk import ccd
from mujoco_ektro._src.collision_gjk import multicontact
from mujoco_ektro._src.collision_gjk import support
from mujoco_ektro._src.types import MJ_MAX_EPAFACES
from mujoco_ektro._src.types import MJ_MAX_EPAHORIZON
from mujoco_ektro._src.types import mat63

def _geom_dist(m: Model, d: Data, gid1: int, gid2: int, multiccd=False, margin=0.0, pos1: ek.vec3 | None=None, pos2: ek.vec3 | None=None, mat1: ek.mat33 | None=None, mat2: ek.mat33 | None=None):
    nmaxpolygon = 10 if multiccd else 0
    nmaxmeshdeg = 10 if multiccd else 0
    epa_vert = ek.empty(10 + 2 * m.opt.ccd_iterations, dtype=ek.vec3, device=device())
    epa_vert_index = ek.empty(10 + 2 * m.opt.ccd_iterations, dtype=int, device=device())
    epa_face = ek.empty(6 + MJ_MAX_EPAFACES * m.opt.ccd_iterations, dtype=int, device=device())
    epa_pr = ek.empty(6 + MJ_MAX_EPAFACES * m.opt.ccd_iterations, dtype=ek.vec3, device=device())
    epa_norm2 = ek.empty(6 + MJ_MAX_EPAFACES * m.opt.ccd_iterations, dtype=float, device=device())
    epa_horizon = ek.empty(MJ_MAX_EPAHORIZON, dtype=int, device=device())
    multiccd_polygon = ek.empty(2 * nmaxpolygon, dtype=ek.vec3, device=device())
    multiccd_clipped = ek.empty(2 * nmaxpolygon, dtype=ek.vec3, device=device())
    multiccd_pnormal = ek.empty(nmaxpolygon, dtype=ek.vec3, device=device())
    multiccd_pdist = ek.empty(nmaxpolygon, dtype=float, device=device())
    multiccd_idx1 = ek.empty(nmaxmeshdeg, dtype=int, device=device())
    multiccd_idx2 = ek.empty(nmaxmeshdeg, dtype=int, device=device())
    multiccd_n1 = ek.empty(nmaxmeshdeg, dtype=ek.vec3, device=device())
    multiccd_n2 = ek.empty(nmaxmeshdeg, dtype=ek.vec3, device=device())
    multiccd_endvert = ek.empty(nmaxmeshdeg, dtype=ek.vec3, device=device())
    multiccd_face1 = ek.empty(nmaxpolygon, dtype=ek.vec3, device=device())
    multiccd_face2 = ek.empty(nmaxpolygon, dtype=ek.vec3, device=device())

    @ek.kernel
    def _ccd_kernel(geom_type: ek.array[int], geom_dataid: ek.array2d[int], geom_size: ek.array2d[ek.vec3], mesh_vertadr: ek.array[int], mesh_vertnum: ek.array[int], mesh_vert: ek.array[ek.vec3], mesh_polynum: ek.array[int], mesh_polyadr: ek.array[int], mesh_polynormal: ek.array[ek.vec3], mesh_polyvertadr: ek.array[int], mesh_polyvertnum: ek.array[int], mesh_polyvert: ek.array[int], mesh_polymapadr: ek.array[int], mesh_polymapnum: ek.array[int], mesh_polymap: ek.array[int], geom_xpos_in: ek.array2d[ek.vec3], geom_xmat_in: ek.array2d[ek.mat33], gid1: int, gid2: int, iterations: int, tolerance: ek.array[float], vert: ek.array[ek.vec3], vert_index: ek.array[int], face: ek.array[int], face_pr: ek.array[ek.vec3], face_norm2: ek.array[float], horizon: ek.array[int], polygon: ek.array[ek.vec3], clipped: ek.array[ek.vec3], pnormal: ek.array[ek.vec3], pdist: ek.array[float], idx1: ek.array[int], idx2: ek.array[int], n1: ek.array[ek.vec3], n2: ek.array[ek.vec3], endvert: ek.array[ek.vec3], face1: ek.array[ek.vec3], face2: ek.array[ek.vec3], dist_out: ek.array[float], ncon_out: ek.array[int], pos_out: ek.array[ek.vec3]):
        worldid = ek.tid()
        geom1 = Geom()
        geom1.index = -1
        geomtype1 = geom_type[gid1]
        if ek.static(pos1 is None):
            geom1.pos = geom_xpos_in[worldid, gid1]
        else:
            geom1.pos = pos1
        if ek.static(mat1 is None):
            geom1.rot = geom_xmat_in[worldid, gid1]
        else:
            geom1.rot = mat1
        geom1.size = geom_size[worldid % geom_size.shape[0], gid1]
        geom1.margin = margin
        geom1.graphadr = -1
        geom1.mesh_polyadr = -1
        dataid1 = geom_dataid[0, gid1]
        if dataid1 >= 0 and geom_type[gid1] == GeomType.MESH:
            geom1.vertadr = mesh_vertadr[dataid1]
            geom1.vertnum = mesh_vertnum[dataid1]
            geom1.mesh_polynum = mesh_polynum[dataid1]
            geom1.mesh_polyadr = mesh_polyadr[dataid1]
            geom1.vert = mesh_vert
            geom1.mesh_polynormal = mesh_polynormal
            geom1.mesh_polyvertadr = mesh_polyvertadr
            geom1.mesh_polyvertnum = mesh_polyvertnum
            geom1.mesh_polyvert = mesh_polyvert
            geom1.mesh_polymapadr = mesh_polymapadr
            geom1.mesh_polymapnum = mesh_polymapnum
            geom1.mesh_polymap = mesh_polymap
        geom2 = Geom()
        geom2.index = -1
        geomtype2 = geom_type[gid2]
        if ek.static(pos2 is None):
            geom2.pos = geom_xpos_in[worldid, gid2]
        else:
            geom2.pos = pos2
        if ek.static(mat2 is None):
            geom2.rot = geom_xmat_in[worldid, gid2]
        else:
            geom2.rot = mat2
        geom2.size = geom_size[worldid % geom_size.shape[0], gid2]
        geom2.margin = margin
        geom2.graphadr = -1
        geom2.mesh_polyadr = -1
        dataid2 = geom_dataid[0, gid2]
        if dataid2 >= 0 and geom_type[gid2] == GeomType.MESH:
            geom2.vertadr = mesh_vertadr[dataid2]
            geom2.vertnum = mesh_vertnum[dataid2]
            geom2.mesh_polynum = mesh_polynum[dataid2]
            geom2.mesh_polyadr = mesh_polyadr[dataid2]
            geom2.vert = mesh_vert
            geom2.mesh_polynormal = mesh_polynormal
            geom2.mesh_polyvertadr = mesh_polyvertadr
            geom2.mesh_polyvertnum = mesh_polyvertnum
            geom2.mesh_polyvert = mesh_polyvert
            geom2.mesh_polymapadr = mesh_polymapadr
            geom2.mesh_polymapnum = mesh_polymapnum
            geom2.mesh_polymap = mesh_polymap
        (dist, ncon, x1, x2, idx) = ccd(tolerance[0], 1e+30, iterations, iterations, geom1, geom2, geomtype1, geomtype2, geom1.pos, geom2.pos, vert, vert_index, face, face_pr, face_norm2, horizon)
        if ek.static(multiccd):
            (ncon, witness1, witness2) = multicontact(polygon, clipped, pnormal, pdist, idx1, idx2, n1, n2, endvert, face1, face2, vert, vert_index, face[idx], x1, x2, geom1, geom2, geomtype1, geomtype2, mesh_vert, mesh_polynormal, mesh_polyvertadr, mesh_polyvertnum, mesh_polyvert, mesh_polymapadr, mesh_polymapnum, mesh_polymap)
            dist_out[0] = dist
            ncon_out[0] = ncon
            pos_out[0] = witness1[0]
            pos_out[1] = witness2[0]
        else:
            dist_out[0] = dist
            ncon_out[0] = ncon
            pos_out[0] = x1
            pos_out[1] = x2
    dist_out = ek.empty((1,), dtype=float, device=device())
    ncon_out = ek.empty((1,), dtype=int, device=device())
    pos_out = ek.empty((2,), dtype=ek.vec3, device=device())
    ek.launch(_ccd_kernel, dim=1, device=device(), args=[m.geom_type, m.geom_dataid, m.geom_size, m.mesh_vertadr, m.mesh_vertnum, m.mesh_vert, m.mesh_polynum, m.mesh_polyadr, m.mesh_polynormal, m.mesh_polyvertadr, m.mesh_polyvertnum, m.mesh_polyvert, m.mesh_polymapadr, m.mesh_polymapnum, m.mesh_polymap, d.geom_xpos, d.geom_xmat, gid1, gid2, m.opt.ccd_iterations, m.opt.ccd_tolerance, epa_vert, epa_vert_index, epa_face, epa_pr, epa_norm2, epa_horizon, multiccd_polygon, multiccd_clipped, multiccd_pnormal, multiccd_pdist, multiccd_idx1, multiccd_idx2, multiccd_n1, multiccd_n2, multiccd_endvert, multiccd_face1, multiccd_face2, dist_out, ncon_out, pos_out])
    return (dist_out.numpy()[0], ncon_out.numpy()[0], pos_out.numpy()[0], pos_out.numpy()[1])

class GJKTest(parameterized.TestCase):
    """Tests for GJK/EPA."""

    def test_spheres_distance(self):
        """Test distance between two spheres."""
        (_, _, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <worldbody>\n          <geom name="geom1" type="sphere" pos="-1.5 0 0" size="1"/>\n          <geom name="geom2" type="sphere" pos="1.5 0 0" size="1"/>\n        </worldbody>\n       </mujoco>\n       ')
        (dist, _, x1, x2) = _geom_dist(m, d, 0, 1)
        self.assertEqual(1.0, dist)
        self.assertEqual(-0.5, x1[0])
        self.assertEqual(0.5, x2[0])

    def test_spheres_touching(self):
        """Test two touching spheres have zero distance."""
        (_, _, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <worldbody>\n          <geom type="sphere" pos="-1 0 0" size="1"/>\n          <geom type="sphere" pos="1 0 0" size="1"/>\n        </worldbody>\n       </mujoco>\n       ')
        (dist, _, _, _) = _geom_dist(m, d, 0, 1)
        self.assertEqual(0.0, dist)

    def test_box_mesh_distance(self):
        """Test distance between a mesh and box."""
        (_, _, m, d) = test_data.fixture(xml='\n      <mujoco model="MuJoCo Model">\n        <asset>\n          <mesh name="smallbox" scale="0.1 0.1 0.1"\n                vertex="-1 -1 -1\n                         1 -1 -1\n                         1  1 -1\n                         1  1  1\n                         1 -1  1\n                        -1  1 -1\n                        -1  1  1\n                        -1 -1  1"/>\n         </asset>\n         <worldbody>\n           <geom pos="0 0 .90" type="box" size="0.5 0.5 0.1"/>\n           <geom pos="0 0 1.2" type="mesh" mesh="smallbox"/>\n          </worldbody>\n       </mujoco>\n       ')
        (dist, _, _, _) = _geom_dist(m, d, 0, 1)
        self.assertAlmostEqual(0.1, dist)

    def test_sphere_sphere_contact(self):
        """Test penetration depth between two spheres."""
        (_, _, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <worldbody>\n          <geom type="sphere" pos="-1 0 0" size="3"/>\n          <geom type="sphere" pos=" 3 0 0" size="3"/>\n        </worldbody>\n      </mujoco>\n      ')
        (dist, _, _, _) = _geom_dist(m, d, 0, 1, 0)
        self.assertAlmostEqual(-2, dist)

    def test_box_box_contact(self):
        """Test penetration between two boxes."""
        (_, _, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <worldbody>\n          <geom type="box" pos="-1 0 0" size="2.5 2.5 2.5"/>\n          <geom type="box" pos="1.5 0 0" size="1 1 1"/>\n        </worldbody>\n      </mujoco>\n      ')
        (dist, _, x1, x2) = _geom_dist(m, d, 0, 1)
        diff = x1 - x2
        normal = diff / np.linalg.norm(diff)
        self.assertAlmostEqual(-1, dist)
        self.assertAlmostEqual(normal[0], 1)
        self.assertAlmostEqual(normal[1], 0)
        self.assertAlmostEqual(normal[2], 0)

    def test_mesh_mesh_contact(self):
        """Test penetration between two meshes."""
        (_, _, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <asset>\n        <mesh name="box" scale=".5 .5 .1"\n              vertex="-1 -1 -1\n                       1 -1 -1\n                       1  1 -1\n                       1  1  1\n                       1 -1  1\n                      -1  1 -1\n                      -1  1  1\n                      -1 -1  1"/>\n        <mesh name="smallbox" scale=".1 .1 .1"\n              vertex="-1 -1 -1\n                       1 -1 -1\n                       1  1 -1\n                       1  1  1\n                       1 -1  1\n                      -1  1 -1\n                      -1  1  1\n                      -1 -1  1"/>\n      </asset>\n\n      <worldbody>\n        <geom pos="0 0 .09" type="mesh" mesh="smallbox"/>\n        <geom pos="0 0 -.1" type="mesh" mesh="box"/>\n      </worldbody>\n    </mujoco>\n    ')
        (dist, _, _, _) = _geom_dist(m, d, 0, 1)
        self.assertAlmostEqual(-0.01, dist)

    def test_mesh_mesh_contact2(self):
        """Test penetration between two meshes for degenerate geometries."""
        _, _, m, d = test_data.fixture(
            xml="""
    <mujoco>
      <asset>
        <mesh name="mesh" vertex="-0.0611590669 -0.13801524  -0.158372656
     0.0620514415  0.135089189 -0.159879193
    -0.105518319  -0.100999095 -0.188289702
    -0.107238553  -0.102976903  0.1569262
    -0.0851279497 -0.122304708  0.156887323
    -0.0590926372 -0.104567274 -0.242715642"/>
      </asset>
      <worldbody>
        <geom name="geom1" type="mesh" mesh="mesh" pos="-0.141666584 0 0"
              quat="0.5425650813 0.0029009761 0.0001424328 0.8400087479"/>
        <geom name="geom2" type="mesh" mesh="mesh" pos="0.141666584 0 0"
              quat="0.5425650813 0.0029009761 0.0001424328 0.8400087479"/>
      </worldbody>
    </mujoco>
    """
        )
        dist, ncon, _, _ = _geom_dist(m, d, 0, 1)
        self.assertEqual(1, ncon)
        self.assertAlmostEqual(-0.0031312597856874586, dist)

    def test_cylinder_cylinder_contact(self):
        """Test penetration between two cylinder."""
        (_, _, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <worldbody>\n          <geom pos="0 0 0" type="cylinder" size="1 .5"/>\n          <geom pos="1.999 0 0" type="cylinder" size="1 .5"/>\n        </worldbody>\n      </mujoco>\n    ')
        (dist, _, _, _) = _geom_dist(m, d, 0, 1)
        self.assertAlmostEqual(-0.001, dist)

    def test_box_box_shallow_penetration(self):
        """Test box-box contact for shallow penetration from a settling scene."""
        _, _, m, d = test_data.fixture(
            xml="""
    <mujoco>
      <worldbody>
        <geom type="box" size="0.2 0.2 0.2" pos="0 0 0.19972974"/>
        <geom type="box" size="0.1 0.1 0.1" pos="0 0 0.49947918"/>
      </worldbody>
    </mujoco>
    """
        )
        dist, ncon, _, _ = _geom_dist(m, d, 0, 1, True)
        self.assertEqual(4, ncon)
        self.assertAlmostEqual(-0.00025054812, dist)

    def test_box_edge(self):
        """Test box edge."""
        (_, _, m, d) = test_data.fixture(xml='\n    <mujoco>\n      <worldbody>\n        <geom pos="0 0 2" type="box" name="box2" size="1 1 1"/>\n        <geom pos="0 0 4.4" euler="0 90 40" type="box" name="box3" size="1 1 1"/>\n      </worldbody>\n    </mujoco>')
        (_, ncon, _, _) = _geom_dist(m, d, 0, 1, multiccd=True)
        self.assertEqual(ncon, 2)

    def test_box_box_ccd(self):
        """Test box box."""
        (_, _, m, d) = test_data.fixture(xml='\n       <mujoco>\n         <worldbody>\n           <geom name="geom1" type="box" pos="0 0 1.9" size="1 1 1"/>\n           <geom name="geom2" type="box" pos="0 0 0" size="10 10 1"/>\n         </worldbody>\n       </mujoco>\n       ')
        (_, ncon, _, _) = _geom_dist(m, d, 0, 1, multiccd=True)
        self.assertEqual(ncon, 4)

    def test_mesh_mesh_ccd(self):
        """Test mesh-mesh multiccd."""
        (_, _, m, d) = test_data.fixture(xml='\n       <mujoco>\n         <asset>\n           <mesh name="smallbox"\n                 vertex="-1 -1 -1 1 -1 -1 1 1 -1 1 1 1 1 -1 1 -1 1 -1 -1 1 1 -1 -1 1"/>\n         </asset>\n         <worldbody>\n           <geom pos="0 0 2" type="mesh" name="box1" mesh="smallbox"/>\n          <geom pos="0 1 3.99" euler="0 0 40" type="mesh" name="box2" mesh="smallbox"/>\n         </worldbody>\n       </mujoco>\n       ')
        (_, ncon, _, _) = _geom_dist(m, d, 0, 1, multiccd=True)
        self.assertEqual(ncon, 4)

    def test_box_box_ccd2(self):
        """Test box-box multiccd 2."""
        (_, _, m, d) = test_data.fixture(xml='\n       <mujoco>\n         <worldbody>\n           <geom size="1 1 1" pos="0 0 2" type="box"/>\n          <geom size="1 1 1" pos="0 1 3.99" euler="0 0 40" type="box"/>\n         </worldbody>\n       </mujoco>\n       ')
        (_, ncon, _, _) = _geom_dist(m, d, 0, 1, multiccd=True)
        self.assertEqual(ncon, 4)

    def test_sphere_mesh_margin(self):
        """Test sphere-mesh margin."""
        (_, _, m, d) = test_data.fixture(xml='\n       <mujoco>\n         <asset>\n           <mesh name="box" scale=".2 .2 .2"\n                 vertex="-1 -1 -1 1 -1 -1 1 1 -1 1 1 1 1 -1 1 -1 1 -1 -1 1 1 -1 -1 1"/>\n         </asset>\n         <worldbody>\n           <geom type="sphere" pos="0 0 .349" size=".1"/>\n           <geom type="mesh" mesh="box"/>\n         </worldbody>\n       </mujoco>\n       ')
        (dist, _, _, _) = _geom_dist(m, d, 0, 1, multiccd=False, margin=0.05)
        self.assertAlmostEqual(dist, -0.001)

    def test_cylinder_box(self):
        """Test cylinder box collision."""
        (_, _, m, d) = test_data.fixture(xml='\n       <mujoco>\n         <worldbody>\n           <geom type="box" size="1 1 0.1"/>\n           <geom type="cylinder" size=".1 .2 .3"/>\n         </worldbody>\n       </mujoco>\n       ', overrides=['opt.ccd_iterations=50'])
        pos = ek.vec3(0.00015228791744448245, -0.0007498112972825766, 0.29839199781417847)
        rot = ek.mat33(0.9999697208404541, 0.007763711269944906, -0.0004343330510891974, -0.007763855624943972, 0.9999698400497437, -0.0003309515886940062, 0.00043175052269361913, 0.0003343136631883681, 0.9999998807907104)
        (dist, _, _, _) = _geom_dist(m, d, 0, 1, pos2=pos, mat2=rot)
        self.assertAlmostEqual(dist, -0.0016624178339902445)

    def test_cylinder_box_side_witness(self):
        """Test cylinder side resting on a box face: EPA ends on coplanar faces that tie for closest."""
        # MuJoCo Warp v4.1.0 shifts geom1 to the origin in its collision driver.
        _, _, m, d = test_data.fixture(
            xml="""
       <mujoco>
         <worldbody>
           <geom type="cylinder" size=".05 .12"/>
           <geom type="box" size=".5 .5 .5" pos="-0.5415780544281006 -0.02145402319729328 0.49598589539527893"/>
         </worldbody>
       </mujoco>
       """
        )

        dist, _, x1, x2 = _geom_dist(m, d, 0, 1)
        self.assertLess(dist, 0.0)

        # witnesses must lie where the cylinder side overlaps the box face: z in [-0.004, 0.12]
        for x in (x1, x2):
            self.assertBetween(x[2], 0.49598589539527893 - 0.5 - 1e-4, 0.12 + 1e-4)

    def test_box_box_float(self):
        """Test box-box under float32."""
        (_, _, m, d) = test_data.fixture(xml='\n       <mujoco>\n         <worldbody>\n          <geom size=".025 .025 .025" type="box"/>\n          <geom size=".025 .025 .025" type="box"/>\n         </worldbody>\n       </mujoco>\n       ')
        pos1 = ek.vec3(-0.17624500393867493, -0.12375499308109283, 0.12499777972698212)
        rot1 = ek.mat33(1.0, -1.84385418045e-09, -2.5833372774287e-07, 1.84391857339e-09, 1.0, 2.4928382913458e-07, 2.5833372774287e-07, -2.4928382913458e-07, 1.0)
        pos2 = ek.vec3(-0.17624500393867493, -0.12375499308109283, 0.1749955713748932)
        rot2 = ek.mat33(1.0, -1.84292525685e-09, 1.2980596864054e-07, 1.84294413064e-09, 1.0, -1.4602545661546e-07, -1.2980596864054e-07, 1.4602545661546e-07, 1.0)
        (dist, ncon, _, _) = _geom_dist(m, d, 0, 1, multiccd=False, pos1=pos1, mat1=rot1, pos2=pos2, mat2=rot2)
        self.assertEqual(ncon, 1)
        self.assertLess(dist, 0.0001)

    def test_box_box_horizon(self):
        """Test box-box with EPA horizon with 13 edges."""
        (_, _, m, d) = test_data.fixture(xml='\n       <mujoco>\n         <worldbody>\n          <geom size=".025 .025 .025" type="box"/>\n          <geom size=".025 .025 .025" type="box"/>\n         </worldbody>\n       </mujoco>\n       ')
        pos1 = ek.vec3(0.065118454396725, -0.125125020742416, 0.1249635592103)
        rot1 = ek.mat33(0.996357858181, 0.085266821086407, -0.000942531623878, -0.085266284644604, 0.996358215808868, 0.000591202871874, 0.000989508931525, -0.000508683384396, 0.999999582767487)
        pos2 = ek.vec3(0.065104484558105, -0.124979749321938, 0.174992129206657)
        rot2 = ek.mat33(0.996556758880615, -0.082913912832737, -0.000453041866422, 0.082915119826794, 0.996536433696747, 0.006357696373016, -7.566876593e-05, -0.006373368669301, 0.999979794025421)
        (dist, _, _, _) = _geom_dist(m, d, 0, 1, multiccd=False, pos1=pos1, mat1=rot1, pos2=pos2, mat2=rot2)
        self.assertAlmostEqual(dist, -0.00011578822, 6)

    def test_box_box_rotation(self):
        """Test box-box with slight rotation which should give 4 contacts."""
        (_, _, m, d) = test_data.fixture(xml='\n       <mujoco>\n         <worldbody>\n          <geom size=".025 .025 .025" type="box"/>\n          <geom size=".025 .025 .025" type="box"/>\n         </worldbody>\n       </mujoco>\n       ')
        pos1 = ek.vec3(0.015344001352787, -0.195344015955925, 0.174637570977211)
        rot1 = ek.mat33(1.0, 2.9901e-11, 4.057303613e-06, -6.2404e-11, 1.0, 8.010840247e-06, -4.057303613e-06, -8.010840247e-06, 1.0)
        pos2 = ek.vec3(0.015344001352787, -0.195344015955925, 0.224056228995323)
        rot2 = ek.mat33(1.0, 2.9692e-11, -3.355821491e-06, -5.7016e-11, 1.0, -8.142159459e-06, 3.355821491e-06, 8.142159459e-06, 1.0)
        (_, ncon, _, _) = _geom_dist(m, d, 0, 1, multiccd=True, pos1=pos1, mat1=rot1, pos2=pos2, mat2=rot2)
        self.assertEqual(ncon, 4)

    def test_box_box_diagonal(self):
        """Test box-box where multiccd has a diagonal edge as a face."""
        (_, _, m, d) = test_data.fixture(xml='\n       <mujoco>\n         <worldbody>\n          <geom size="0.50 0.50 0.10" type="box"/>\n          <geom size=".025 .025 .025" type="box"/>\n         </worldbody>\n       </mujoco>\n       ')
        pos2 = ek.vec3(0.135535001754761, -0.195535004138947, 0.124984227120876)
        rot2 = ek.mat33(1.0, 4.8563e-11, -1.35524601e-07, -4.8577e-11, 1.0, -1.03374248e-07, 1.35524601e-07, 1.03374248e-07, 1.0)
        (dist, ncon, _, _) = _geom_dist(m, d, 0, 1, multiccd=True, pos2=pos2, mat2=rot2)
        self.assertAlmostEqual(dist, -1.5778851595232846e-05)
        self.assertEqual(ncon, 4)

    def test_box_box_max(self):
        """Box-box collision needing 16 iterations of EPA."""
        (_, _, m, d) = test_data.fixture(xml='\n       <mujoco>\n         <worldbody>\n           <geom name="geom1" type="box" size=".018 .018 .01"/>\n           <geom name="geom2" type="box" size=".020 .020 .04"/>\n         </worldbody>\n       </mujoco>\n       ')
        rot1 = ek.mat33(0.837859571, 0.3184406757, -0.4433811009, 0.5328434706, -0.3006005287, 0.7910227776, 0.118613258, -0.8990187645, -0.4215400815)
        pos1 = ek.vec3(6.0405082703, 21.473400116, 0.036854844)
        rot2 = ek.mat33(-0.6420212388, -0.0727036372, -0.7632319927, 0.3801730871, -0.8946756721, -0.234572202, -0.6657907367, -0.4407605529, 0.6020406485)
        pos2 = ek.vec3(6.0641078949, 21.4842395782, 0.0212156791)
        (dist, _, _, _) = _geom_dist(m, d, 0, 1, multiccd=True, pos1=pos1, mat1=rot1, pos2=pos2, mat2=rot2)
        self.assertAlmostEqual(dist, -0.03636224)

    def test_box_box_max2(self):
        """Box-box collision that triggers GJK to converge very slowly."""
        (_, _, m, d) = test_data.fixture(xml='\n       <mujoco>\n         <worldbody>\n           <geom name="geom1" type="box" size=".5 .5 .1"/>\n           <geom name="geom2" type="box" size=".025 .025 .025"/>\n         </worldbody>\n       </mujoco>\n       ')
        rot2 = ek.mat33(0.9999999404, 0.0004342802, -0.0001755831, -0.0004346797, 0.9999973178, -0.0022819033, 0.0001745916, 0.0022819792, 0.999997437)
        pos2 = ek.vec3(0.088566646, 0.0911745951, 0.1250119805)
        (dist, _, _, _) = _geom_dist(m, d, 0, 1, multiccd=True, pos2=pos2, mat2=rot2)
        self.assertAlmostEqual(dist, -4.9374998e-05)  # aligned with Warp v3.10.0.3: dist = -4.936969499999555e-05 - MJC 64 bit precision

    def test_box_edge_flipped(self):
        """Test flipped box edge contact points."""
        (_, _, m, d) = test_data.fixture(xml='\n      <mujoco>\n        <worldbody>\n          <geom name="geom1" pos="1.10164554 -0.11389316 0.74"\n                quat="-0.348312918 0 0 0.937378318" type="box" size="0.65 0.48 0.04"/>\n          <geom name="geom2" type="box" size="0.1 1.2 1.4" pos="1.4 0 1.425"/>\n        </worldbody>\n      </mujoco>\n      ')
        (_, ncon, x1, x2) = _geom_dist(m, d, 0, 1, multiccd=True)
        self.assertEqual(ncon, 2)
        np.testing.assert_allclose(x1, np.array([1.907368, -0.052973, 0.7]), atol=0.0001)
        np.testing.assert_allclose(x2, np.array([1.3, -0.052973, 0.7]), atol=0.0001)

    @parameterized.parameters(0.0, 0.1)
    def test_hfield_support(self, margin: float):
        """Test support function for height field geoms."""
        eps = 0.001
        prism = mat63(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0 + margin, 1.0, 0.0, 1.0 + margin, 0.5, 1.0, 1.0 + margin)

        @ek.kernel
        def _support_kernel(hfprism_in: mat63, eps_in: float, support_point: ek.array[ek.vec3]):
            geom = Geom()
            geom.pos = ek.vec3(0.0, 0.0, 0.0)
            geom.rot = ek.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
            geom.hfprism = hfprism_in
            geom.margin = 0.0
            sp = support(geom, GeomType.HFIELD, ek.vec3(eps_in, eps_in, 1.0))
            support_point[0] = sp.point
            sp = support(geom, GeomType.HFIELD, ek.vec3(-eps_in, -eps_in, -1.0))
            support_point[1] = sp.point
            sp = support(geom, GeomType.HFIELD, ek.vec3(1.0, eps_in, eps_in))
            support_point[2] = sp.point
            sp = support(geom, GeomType.HFIELD, ek.vec3(eps_in, 1.0, eps_in))
            support_point[3] = sp.point
        support_point = ek.empty(4, dtype=ek.vec3, device=device())
        ek.launch(_support_kernel, dim=1, device=device(), args=[prism, eps, support_point])
        result = support_point.numpy()
        np.testing.assert_allclose(result[0], prism[5], rtol=1e-05)
        np.testing.assert_allclose(result[1], prism[0], rtol=1e-05)
        np.testing.assert_allclose(result[2], prism[4], rtol=1e-05)
        np.testing.assert_allclose(result[3], prism[5], rtol=1e-05)
if __name__ == '__main__':
    absltest.main()
