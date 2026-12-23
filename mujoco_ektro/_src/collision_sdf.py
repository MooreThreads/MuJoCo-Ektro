# Copyright 2025 The Physics-Next Project Developers
# Copyright 2025 The Newton Developers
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

import ektro as ek
from mujoco_ektro._src.collision_core import CollisionContext
from mujoco_ektro._src.collision_core import contact_params
from mujoco_ektro._src.collision_core import geom_collision_pair
from mujoco_ektro._src.collision_core import write_contact
from mujoco_ektro._src.math import make_frame
from mujoco_ektro._src.ray import ray_mesh
from mujoco_ektro._src.types import Data
from mujoco_ektro._src.types import GeomType
from mujoco_ektro._src.types import MJ_MINVAL
from mujoco_ektro._src.types import Model
from mujoco_ektro._src.types import vec5
from mujoco_ektro._src.types import vec8
from mujoco_ektro._src.types import vec8i
from mujoco_ektro._src.types import vec128
from mujoco_ektro._src.util_misc import halton
from mujoco_ektro._src.warp_util import event_scope

@ek.cls(native=True)
class OptimizationParams:
    rel_mat: ek.mat33
    rel_pos: ek.vec3
    attr1: vec128
    attr2: vec128

    def __init__(self):
        self.rel_mat = ek.mat33()
        self.rel_pos = ek.vec3()
        self.attr1 = vec128(0.0)
        self.attr2 = vec128(0.0)


@ek.cls(native=True)
class AABB:
    min: ek.vec3
    max: ek.vec3

    def __init__(self):
        self.min = ek.vec3()
        self.max = ek.vec3()


@ek.cls(native=True)
class VolumeData:
    center: ek.vec3
    half_size: ek.vec3
    oct_aabb: ek.array2d[ek.vec3]
    oct_child: ek.array[vec8i]
    oct_coeff: ek.array[vec8]
    root: ek.int32
    valid: ek.int32

    def __init__(self):
        self.center = ek.vec3()
        self.half_size = ek.vec3()
        self.oct_aabb = None
        self.oct_child = None
        self.oct_coeff = None
        self.root = 0
        self.valid = False


@ek.cls(native=True)
class MeshData:
    nmeshface: ek.int32
    mesh_vertadr: ek.array[ek.int32]
    mesh_vert: ek.array[ek.vec3]
    mesh_faceadr: ek.array[ek.int32]
    mesh_face: ek.array[ek.vec3i]
    data_id: ek.int32
    pos: ek.vec3
    mat: ek.mat33
    size: ek.vec3
    pnt: ek.vec3
    vec: ek.vec3
    valid: ek.int32

    def __init__(self):
        self.nmeshface = 0
        self.mesh_vertadr = None
        self.mesh_vert = None
        self.mesh_faceadr = None
        self.mesh_face = None
        self.data_id = -1
        self.pos = ek.vec3()
        self.mat = ek.mat33()
        self.size = ek.vec3()
        self.pnt = ek.vec3()
        self.vec = ek.vec3()
        self.valid = False



@ek.func
def _sign_collision_sdf(value: float) -> float:
    if value > 0.0:
        return 1.0
    if value < 0.0:
        return -1.0
    return 0.0


@ek.func
def _norm2_collision_sdf(value: ek.vec2) -> float:
    return ek.math.sqrt(value[0] * value[0] + value[1] * value[1])


@ek.func
def _norm3_collision_sdf(value: ek.vec3) -> float:
    return ek.math.sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2])


@ek.func
def _dot3_collision_sdf(a: ek.vec3, b: ek.vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@ek.func
def _dot8(a: vec8, b: vec8) -> float:
    result = 0.0
    index = 0
    while index < 8:
        result += a[index] * b[index]
        index += 1
    return result


@ek.func
def _cross3_collision_sdf(a: ek.vec3, b: ek.vec3) -> ek.vec3:
    return ek.vec3(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


@ek.func
def _normalize3_collision_sdf(value: ek.vec3) -> ek.vec3:
    norm = _norm3_collision_sdf(value)
    if norm == 0.0:
        return value
    return value / norm


@ek.func
def _max3(value: ek.vec3) -> float:
    return ek.math.max(ek.math.max(value[0], value[1]), value[2])


@ek.func
def _min3(value: ek.vec3) -> float:
    return ek.math.min(ek.math.min(value[0], value[1]), value[2])


@ek.func
def _abs3(value: ek.vec3) -> ek.vec3:
    return ek.vec3(ek.math.abs(value[0]), ek.math.abs(value[1]), ek.math.abs(value[2]))


@ek.func
def _max_vec3_scalar(value: ek.vec3, scalar: float) -> ek.vec3:
    return ek.vec3(
        ek.math.max(value[0], scalar),
        ek.math.max(value[1], scalar),
        ek.math.max(value[2], scalar),
    )


@ek.func
def _mat33_vec_mul(matrix: ek.mat33, vector: ek.vec3) -> ek.vec3:
    return ek.vec3(
        matrix[0, 0] * vector[0] + matrix[0, 1] * vector[1] + matrix[0, 2] * vector[2],
        matrix[1, 0] * vector[0] + matrix[1, 1] * vector[1] + matrix[1, 2] * vector[2],
        matrix[2, 0] * vector[0] + matrix[2, 1] * vector[1] + matrix[2, 2] * vector[2],
    )


@ek.func
def _mat33_transpose_vec_mul(matrix: ek.mat33, vector: ek.vec3) -> ek.vec3:
    return ek.vec3(
        matrix[0, 0] * vector[0] + matrix[1, 0] * vector[1] + matrix[2, 0] * vector[2],
        matrix[0, 1] * vector[0] + matrix[1, 1] * vector[1] + matrix[2, 1] * vector[2],
        matrix[0, 2] * vector[0] + matrix[1, 2] * vector[1] + matrix[2, 2] * vector[2],
    )


@ek.func
def _mat33_transpose_mat_mul(a: ek.mat33, b: ek.mat33) -> ek.mat33:
    return ek.mat33(
        a[0, 0] * b[0, 0] + a[1, 0] * b[1, 0] + a[2, 0] * b[2, 0],
        a[0, 0] * b[0, 1] + a[1, 0] * b[1, 1] + a[2, 0] * b[2, 1],
        a[0, 0] * b[0, 2] + a[1, 0] * b[1, 2] + a[2, 0] * b[2, 2],
        a[0, 1] * b[0, 0] + a[1, 1] * b[1, 0] + a[2, 1] * b[2, 0],
        a[0, 1] * b[0, 1] + a[1, 1] * b[1, 1] + a[2, 1] * b[2, 1],
        a[0, 1] * b[0, 2] + a[1, 1] * b[1, 2] + a[2, 1] * b[2, 2],
        a[0, 2] * b[0, 0] + a[1, 2] * b[1, 0] + a[2, 2] * b[2, 0],
        a[0, 2] * b[0, 1] + a[1, 2] * b[1, 1] + a[2, 2] * b[2, 1],
        a[0, 2] * b[0, 2] + a[1, 2] * b[1, 2] + a[2, 2] * b[2, 2],
    )


@ek.func
def sdf_halton(index: int, base: int) -> float:
    n0 = index
    base_float = float(base)
    factor = 1.0 / base_float
    value = 0.0

    while n0 > 0:
        n1 = n0 // base
        remainder = n0 - n1 * base
        value += factor * float(remainder)
        factor /= base_float
        n0 = n1

    return value


@ek.func
def sdf_make_frame(normal_in: ek.vec3) -> ek.mat33:
    normal = _normalize3_collision_sdf(normal_in)
    y = ek.vec3(0.0, 1.0, 0.0)
    z = ek.vec3(0.0, 0.0, 1.0)
    basis = z
    if normal[1] > -0.5 and normal[1] < 0.5:
        basis = y
    basis = basis - normal * _dot3_collision_sdf(normal, basis)
    basis = _normalize3_collision_sdf(basis)
    if _norm3_collision_sdf(normal) == 0.0:
        basis = ek.vec3(0.0, 0.0, 0.0)
    tangent = _cross3_collision_sdf(normal, basis)
    return ek.mat33(
        normal[0],
        normal[1],
        normal[2],
        basis[0],
        basis[1],
        basis[2],
        tangent[0],
        tangent[1],
        tangent[2],
    )


@ek.func
def transform_aabb(aabb_pos: ek.vec3, aabb_size: ek.vec3, pos: ek.vec3, ori: ek.mat33) -> AABB:
    aabb_min = ek.vec3(1000000000.0, 1000000000.0, 1000000000.0)
    aabb_max = ek.vec3(-1000000000.0, -1000000000.0, -1000000000.0)

    index = 0
    while index < 8:
        x = -aabb_size[0]
        y = -aabb_size[1]
        z = -aabb_size[2]
        if (index & 1) != 0:
            x = aabb_size[0]
        if (index & 2) != 0:
            y = aabb_size[1]
        if (index & 4) != 0:
            z = aabb_size[2]

        frame_vec = _mat33_vec_mul(ori, ek.vec3(x, y, z) + aabb_pos) + pos
        aabb_min = ek.vec3(
            ek.math.min(aabb_min[0], frame_vec[0]),
            ek.math.min(aabb_min[1], frame_vec[1]),
            ek.math.min(aabb_min[2], frame_vec[2]),
        )
        aabb_max = ek.vec3(
            ek.math.max(aabb_max[0], frame_vec[0]),
            ek.math.max(aabb_max[1], frame_vec[1]),
            ek.math.max(aabb_max[2], frame_vec[2]),
        )
        index += 1

    result = AABB()
    result.min = aabb_min
    result.max = aabb_max
    return result


@ek.func
def _sdf_oct_leaf_weights(coord: ek.vec3, grad: bool) -> tuple[vec8, vec8, vec8]:
    rx = vec8(0.0)
    ry = vec8(0.0)
    rz = vec8(0.0)
    index = 0
    while index < 8:
        cx = 1.0 - coord[0]
        cy = 1.0 - coord[1]
        cz = 1.0 - coord[2]
        if (index & 1) != 0:
            cx = coord[0]
        if (index & 2) != 0:
            cy = coord[1]
        if (index & 4) != 0:
            cz = coord[2]

        if not grad:
            rx[index] = cx * cy * cz
        else:
            sx = -1.0
            sy = -1.0
            sz = -1.0
            if (index & 1) != 0:
                sx = 1.0
            if (index & 2) != 0:
                sy = 1.0
            if (index & 4) != 0:
                sz = 1.0
            rx[index] = sx * cy * cz
            ry[index] = cx * sy * cz
            rz[index] = cx * cy * sz
        index += 1

    return rx, ry, rz


@ek.func
def _sdf_oct_is_leaf(child: vec8i) -> bool:
    index = 0
    while index < 8:
        if child[index] != -1:
            return False
        index += 1
    return True


@ek.func
def find_oct(
    oct_child: ek.array[vec8i],
    oct_aabb: ek.array2d[ek.vec3],
    p: ek.vec3,
    grad: bool,
    root: int,
) -> tuple[int, vec8, vec8, vec8]:
    stack = root
    niter = 100
    rx = vec8(0.0)
    ry = vec8(0.0)
    rz = vec8(0.0)
    eps = 1.0e-6

    while niter > 0:
        niter -= 1
        node = stack
        if node == -1:
            return -1, rx, ry, rz

        vmin = oct_aabb[node, 0] - oct_aabb[node, 1]
        vmax = oct_aabb[node, 0] + oct_aabb[node, 1]

        outside = (
            p[0] + eps < vmin[0]
            or p[0] - eps > vmax[0]
            or p[1] + eps < vmin[1]
            or p[1] - eps > vmax[1]
            or p[2] + eps < vmin[2]
            or p[2] - eps > vmax[2]
        )
        if outside:
            continue

        coord = ek.vec3(
            (p[0] - vmin[0]) / (vmax[0] - vmin[0]),
            (p[1] - vmin[1]) / (vmax[1] - vmin[1]),
            (p[2] - vmin[2]) / (vmax[2] - vmin[2]),
        )
        child = oct_child[node]
        if _sdf_oct_is_leaf(child):
            rx, ry, rz = _sdf_oct_leaf_weights(coord, grad)
            return node, rx, ry, rz

        x = 0
        y = 0
        z = 0
        if coord[0] >= 0.5:
            x = 1
        if coord[1] >= 0.5:
            y = 1
        if coord[2] >= 0.5:
            z = 1
        child_index = child[4 * z + 2 * y + x]
        if child_index != -1:
            stack = child_index + root
        else:
            stack = -1

    return -1, rx, ry, rz


@ek.func
def box_project(center: ek.vec3, half_size: ek.vec3, xyz: ek.vec3) -> tuple[float, ek.vec3]:
    r = xyz - center
    q = ek.vec3(
        ek.math.abs(r[0]) - half_size[0],
        ek.math.abs(r[1]) - half_size[1],
        ek.math.abs(r[2]) - half_size[2],
    )

    if q[0] <= 0.0 and q[1] <= 0.0 and q[2] <= 0.0:
        return 0.0, xyz

    dist_sqr = 0.0
    eps = 1.0e-4
    point = ek.vec3(xyz[0], xyz[1], xyz[2])

    if q[0] >= 0.0:
        dist_sqr += q[0] * q[0]
        if r[0] > 0.0:
            point[0] -= q[0] + eps
        else:
            point[0] += q[0] + eps
    if q[1] >= 0.0:
        dist_sqr += q[1] * q[1]
        if r[1] > 0.0:
            point[1] -= q[1] + eps
        else:
            point[1] += q[1] + eps
    if q[2] >= 0.0:
        dist_sqr += q[2] * q[2]
        if r[2] > 0.0:
            point[2] -= q[2] + eps
        else:
            point[2] += q[2] + eps

    return ek.math.sqrt(dist_sqr), point


@ek.func
def _sample_volume_sdf_arrays(
    oct_child: ek.array[vec8i],
    oct_aabb: ek.array2d[ek.vec3],
    oct_coeff: ek.array[vec8],
    root: int,
    xyz: ek.vec3,
) -> float:
    center = oct_aabb[root, 0]
    half_size = oct_aabb[root, 1]
    dist0, point = box_project(center, half_size, xyz)
    node, rx, _, _ = find_oct(oct_child, oct_aabb, point, False, root)
    return dist0 + _dot8(rx, oct_coeff[node])


@ek.func
def _sample_volume_grad_arrays(
    oct_child: ek.array[vec8i],
    oct_aabb: ek.array2d[ek.vec3],
    oct_coeff: ek.array[vec8],
    root: int,
    xyz: ek.vec3,
) -> ek.vec3:
    center = oct_aabb[root, 0]
    half_size = oct_aabb[root, 1]
    dist0, point = box_project(center, half_size, xyz)
    if dist0 > 0.0:
        h = 1.0e-4
        f = _sample_volume_sdf_arrays(oct_child, oct_aabb, oct_coeff, root, xyz)
        grad_x = (_sample_volume_sdf_arrays(oct_child, oct_aabb, oct_coeff, root, xyz + ek.vec3(h, 0.0, 0.0)) - f) / h
        grad_y = (_sample_volume_sdf_arrays(oct_child, oct_aabb, oct_coeff, root, xyz + ek.vec3(0.0, h, 0.0)) - f) / h
        grad_z = (_sample_volume_sdf_arrays(oct_child, oct_aabb, oct_coeff, root, xyz + ek.vec3(0.0, 0.0, h)) - f) / h
        return ek.vec3(grad_x, grad_y, grad_z)

    node, rx, ry, rz = find_oct(oct_child, oct_aabb, point, True, root)
    return ek.vec3(
        _dot8(rx, oct_coeff[node]),
        _dot8(ry, oct_coeff[node]),
        _dot8(rz, oct_coeff[node]),
    )


@ek.func
def sample_volume_sdf(xyz: ek.vec3, volume_data: VolumeData) -> float:
    return _sample_volume_sdf_arrays(
        volume_data.oct_child, volume_data.oct_aabb, volume_data.oct_coeff, volume_data.root, xyz
    )


@ek.func
def sample_volume_grad(xyz: ek.vec3, volume_data: VolumeData) -> ek.vec3:
    return _sample_volume_grad_arrays(
        volume_data.oct_child, volume_data.oct_aabb, volume_data.oct_coeff, volume_data.root, xyz
    )


@ek.func
def get_sdf_params(
    oct_child: ek.array[vec8i],
    oct_aabb: ek.array2d[ek.vec3],
    oct_coeff: ek.array[vec8],
    mesh_octadr: ek.array[ek.int32],
    plugin: ek.array[ek.int32],
    plugin_attr: ek.array[vec128],
    g_type: int,
    g_size: ek.vec3,
    plugin_id: int,
    mesh_id: int,
) -> tuple[vec128, ek.int32, VolumeData, MeshData]:
    attributes = vec128(0.0)
    attributes[0] = g_size[0]
    attributes[1] = g_size[1]
    attributes[2] = g_size[2]
    plugin_index = ek.int32(-1)
    volume_data = VolumeData()
    if g_type == GeomType.SDF and plugin_id != -1:
        attributes = plugin_attr[plugin_id]
        plugin_index = plugin[plugin_id]
    elif g_type == GeomType.SDF and mesh_id != -1:
        octadr = mesh_octadr[mesh_id]
        volume_data.center = oct_aabb[octadr, 0]
        volume_data.half_size = oct_aabb[octadr, 1]
        volume_data.root = octadr
        volume_data.oct_aabb = oct_aabb
        volume_data.oct_child = oct_child
        volume_data.oct_coeff = oct_coeff
        volume_data.valid = 1
    elif g_type == GeomType.MESH and mesh_id != -1 and mesh_octadr[mesh_id] != -1:
        octadr = mesh_octadr[mesh_id]
        volume_data.center = oct_aabb[octadr, 0]
        volume_data.half_size = oct_aabb[octadr, 1]
        volume_data.root = octadr
        volume_data.oct_aabb = oct_aabb
        volume_data.oct_child = oct_child
        volume_data.oct_coeff = oct_coeff
        volume_data.valid = 1
    return attributes, plugin_index, volume_data, MeshData()


@ek.func
def user_sdf(p: ek.vec3, attr: vec128, sdf_type: int) -> ek.float32:
    return 0.0


@ek.func
def user_sdf_grad(p: ek.vec3, attr: vec128, sdf_type: int) -> ek.vec3:
    return ek.vec3(0.0, 0.0, 0.0)


@ek.func
def sdf(
    type: int,
    p: ek.vec3,
    attr: vec128,
    sdf_type: int,
    volume_data: VolumeData,
    mesh_data: MeshData,
) -> ek.float32:
    attr_vec3 = ek.vec3(attr[0], attr[1], attr[2])
    if type == GeomType.PLANE:
        return p[2]
    if type == GeomType.SPHERE:
        return sphere(p, attr_vec3)
    if type == GeomType.CAPSULE:
        return capsule(p, attr_vec3)
    if type == GeomType.CYLINDER:
        return cylinder(p, attr_vec3)
    if type == GeomType.BOX:
        return box(p, attr_vec3)
    if type == GeomType.ELLIPSOID:
        return ellipsoid(p, attr_vec3)
    if type == GeomType.MESH and mesh_data.valid != 0:
        mesh_data.pnt = p
        mesh_data.vec = -ek.math.normalize(p)
        dist, _normal = ray_mesh(
            mesh_data.nmeshface,
            mesh_data.mesh_vertadr,
            mesh_data.mesh_faceadr,
            mesh_data.mesh_vert,
            mesh_data.mesh_face,
            mesh_data.data_id,
            mesh_data.pos,
            mesh_data.mat,
            mesh_data.size,
            mesh_data.pnt,
            mesh_data.vec,
        )
        if dist > ek.math.length(p):
            dist, _normal = ray_mesh(
                mesh_data.nmeshface,
                mesh_data.mesh_vertadr,
                mesh_data.mesh_faceadr,
                mesh_data.mesh_vert,
                mesh_data.mesh_face,
                mesh_data.data_id,
                mesh_data.pos,
                mesh_data.mat,
                mesh_data.size,
                mesh_data.pnt,
                -mesh_data.vec,
            )
            return -dist
        return dist
    if type == GeomType.SDF:
        if sdf_type == -1:
            return sample_volume_sdf(p, volume_data)
        return user_sdf(p, attr, sdf_type)
    if type == GeomType.MESH and volume_data.valid != 0:
        return sample_volume_sdf(p, volume_data)
    return 0.0


@ek.func
def sdf_grad(
    type: int,
    p: ek.vec3,
    attr: vec128,
    sdf_type: int,
    volume_data: VolumeData,
    mesh_data: MeshData,
) -> ek.vec3:
    attr_vec3 = ek.vec3(attr[0], attr[1], attr[2])
    if type == GeomType.PLANE:
        return ek.vec3(0.0, 0.0, 1.0)
    if type == GeomType.SPHERE:
        return grad_sphere(p)
    if type == GeomType.CAPSULE:
        return grad_capsule(p, attr_vec3)
    if type == GeomType.CYLINDER:
        return grad_cylinder(p, attr_vec3)
    if type == GeomType.BOX:
        return grad_box(p, attr_vec3)
    if type == GeomType.ELLIPSOID:
        return grad_ellipsoid(p, attr_vec3)
    if type == GeomType.MESH and mesh_data.valid != 0:
        mesh_data.pnt = p
        mesh_data.vec = -ek.math.normalize(p)
        dist, _normal = ray_mesh(
            mesh_data.nmeshface,
            mesh_data.mesh_vertadr,
            mesh_data.mesh_faceadr,
            mesh_data.mesh_vert,
            mesh_data.mesh_face,
            mesh_data.data_id,
            mesh_data.pos,
            mesh_data.mat,
            mesh_data.size,
            mesh_data.pnt,
            mesh_data.vec,
        )
        if dist > ek.math.length(p):
            return ek.vec3(1.0)
        return ek.vec3(-1.0)
    if type == GeomType.SDF:
        if sdf_type == -1:
            return sample_volume_grad(p, volume_data)
        return user_sdf_grad(p, attr, sdf_type)
    if type == GeomType.MESH and volume_data.valid != 0:
        return sample_volume_grad(p, volume_data)
    return ek.vec3(0.0, 0.0, 0.0)


@ek.func
def clearance(
    type1: int,
    p1: ek.vec3,
    p2: ek.vec3,
    s1: vec128,
    s2: vec128,
    sdf_type1: int,
    sdf_type2: int,
    sdf_intersection: bool,
    volume_data1: VolumeData,
    volume_data2: VolumeData,
    mesh_data1: MeshData,
    mesh_data2: MeshData,
) -> ek.float32:
    sdf1 = sdf(type1, p1, s1, sdf_type1, volume_data1, mesh_data1)
    sdf2 = sdf(GeomType.SDF, p2, s2, sdf_type2, volume_data2, mesh_data2)
    if sdf_intersection:
        return ek.math.max(sdf1, sdf2)
    return sdf1 + sdf2 + ek.math.abs(ek.math.max(sdf1, sdf2))


@ek.func
def compute_grad(
    type1: int,
    p1: ek.vec3,
    p2: ek.vec3,
    params: OptimizationParams,
    sdf_type1: int,
    sdf_type2: int,
    sdf_intersection: bool,
    volume_data1: VolumeData,
    volume_data2: VolumeData,
    mesh_data1: MeshData,
    mesh_data2: MeshData,
) -> ek.vec3:
    value1 = sdf(type1, p1, params.attr1, sdf_type1, volume_data1, mesh_data1)
    value2 = sdf(GeomType.SDF, p2, params.attr2, sdf_type2, volume_data2, mesh_data2)
    grad1 = ek.math.transpose(params.rel_mat) @ sdf_grad(type1, p1, params.attr1, sdf_type1, volume_data1, mesh_data1)
    grad2 = sdf_grad(GeomType.SDF, p2, params.attr2, sdf_type2, volume_data2, mesh_data2)
    if sdf_intersection:
        if value1 > value2:
            return grad1
        return grad2
    gradient = grad2 + grad1
    max_grad = grad1
    if value2 >= value1:
        max_grad = grad2
    return gradient + max_grad * ek.math.sign(ek.math.max(value1, value2))


@ek.func
def gradient_step(
    type1: int,
    x: ek.vec3,
    params: OptimizationParams,
    sdf_type1: int,
    sdf_type2: int,
    niter: int,
    sdf_intersection: bool,
    volume_data1: VolumeData,
    volume_data2: VolumeData,
    mesh_data1: MeshData,
    mesh_data2: MeshData,
) -> tuple[ek.float32, ek.vec3]:
    amin = 1.0e-4
    rho = 0.5
    c = 0.1
    dist = ek.float32(1.0e10)
    for _iteration in range(niter):
        alpha = ek.float32(2.0)
        x2 = x
        x1 = params.rel_mat @ x2 + params.rel_pos
        grad = compute_grad(type1, x1, x2, params, sdf_type1, sdf_type2, sdf_intersection, volume_data1, volume_data2, mesh_data1, mesh_data2)
        dist0 = clearance(type1, x1, x2, params.attr1, params.attr2, sdf_type1, sdf_type2, sdf_intersection, volume_data1, volume_data2, mesh_data1, mesh_data2)
        grad_dot = ek.math.dot(grad, grad)
        if grad_dot < 1.0e-12:
            return dist0, x
        wolfe = -c * alpha * grad_dot
        for _line_search in range(32):
            alpha = alpha * rho
            wolfe = wolfe * rho
            x = x2 - grad * alpha
            x1 = params.rel_mat @ x + params.rel_pos
            dist = clearance(type1, x1, x, params.attr1, params.attr2, sdf_type1, sdf_type2, sdf_intersection, volume_data1, volume_data2, mesh_data1, mesh_data2)
            if alpha <= amin or dist - dist0 <= wolfe:
                break
        if dist > dist0:
            return dist, x
    return dist, x


@ek.func
def gradient_descent(
    type1: int,
    x0_initial: ek.vec3,
    attr1: vec128,
    attr2: vec128,
    pos1: ek.vec3,
    rot1: ek.mat33,
    pos2: ek.vec3,
    rot2: ek.mat33,
    sdf_type1: int,
    sdf_type2: int,
    sdf_iterations: int,
    volume_data1: VolumeData,
    volume_data2: VolumeData,
    mesh_data1: MeshData,
    mesh_data2: MeshData,
) -> tuple[ek.float32, ek.vec3, ek.vec3]:
    params = OptimizationParams()
    params.rel_mat = ek.math.transpose(rot1) @ rot2
    params.rel_pos = ek.math.transpose(rot1) @ (pos2 - pos1)
    params.attr1 = attr1
    params.attr2 = attr2
    dist, x = gradient_step(type1, x0_initial, params, sdf_type1, sdf_type2, sdf_iterations, False, volume_data1, volume_data2, mesh_data1, mesh_data2)
    dist, x = gradient_step(type1, x, params, sdf_type1, sdf_type2, 1, True, volume_data1, volume_data2, mesh_data1, mesh_data2)
    x1 = params.rel_mat @ x + params.rel_pos
    grad1 = ek.math.normalize(ek.math.transpose(params.rel_mat) @ sdf_grad(type1, x1, params.attr1, sdf_type1, volume_data1, mesh_data1))
    grad2 = ek.math.normalize(sdf_grad(GeomType.SDF, x, params.attr2, sdf_type2, volume_data2, mesh_data2))
    normal = ek.math.normalize(grad1 - grad2)
    position = rot2 @ x + pos2
    normal = rot2 @ normal
    return dist, position - normal * dist / 2.0, normal


@ek.func
def radial_field(a: ek.vec3, x: ek.vec3, size: ek.vec3) -> ek.vec3:
    field = ek.vec3(-size[0] / a[0], -size[1] / a[1], -size[2] / a[2])
    field = _normalize3_collision_sdf(field)
    return ek.vec3(
        field[0] * _sign_collision_sdf(x[0]),
        field[1] * _sign_collision_sdf(x[1]),
        field[2] * _sign_collision_sdf(x[2]),
    )


@ek.func
def sphere(p: ek.vec3, size: ek.vec3) -> float:
    return _norm3_collision_sdf(p) - size[0]


@ek.func
def box(p: ek.vec3, size: ek.vec3) -> float:
    a = _abs3(p) - size
    if a[0] >= 0.0 or a[1] >= 0.0 or a[2] >= 0.0:
        b = _max_vec3_scalar(a, 0.0)
        return _norm3_collision_sdf(b) + ek.math.min(_max3(a), 0.0)
    b = radial_field(a, p, size)
    t = ek.vec3(-a[0] / ek.math.abs(b[0]), -a[1] / ek.math.abs(b[1]), -a[2] / ek.math.abs(b[2]))
    return -_min3(t) * _norm3_collision_sdf(b)


@ek.func
def ellipsoid(p: ek.vec3, size: ek.vec3) -> float:
    scaled_p = ek.vec3(p[0] / size[0], p[1] / size[1], p[2] / size[2])
    k0 = _norm3_collision_sdf(scaled_p)
    k1 = _norm3_collision_sdf(ek.vec3(p[0] / (size[0] * size[0]), p[1] / (size[1] * size[1]), p[2] / (size[2] * size[2])))
    denom = 1.0e-12
    if k1 != 0.0:
        denom = k1
    return k0 * (k0 - 1.0) / denom


@ek.func
def capsule(p: ek.vec3, size: ek.vec3) -> float:
    radius = size[0]
    half_height = size[1]
    pz_clamped = ek.math.clamp(p[2], -half_height, half_height)
    diff = ek.vec3(p[0], p[1], p[2] - pz_clamped)
    return _norm3_collision_sdf(diff) - radius


@ek.func
def cylinder(p: ek.vec3, size: ek.vec3) -> float:
    radius = size[0]
    half_height = size[1]
    dx = _norm2_collision_sdf(ek.vec2(p[0], p[1])) - radius
    dy = ek.math.abs(p[2]) - half_height
    outside = _norm2_collision_sdf(ek.vec2(ek.math.max(dx, 0.0), ek.math.max(dy, 0.0)))
    return ek.math.min(ek.math.max(dx, dy), 0.0) + outside


@ek.func
def grad_sphere(p: ek.vec3) -> ek.vec3:
    norm = _norm3_collision_sdf(p)
    if norm > 1.0e-9:
        return p / norm
    return ek.vec3(0.0, 0.0, 0.0)


@ek.func
def grad_box(p: ek.vec3, size: ek.vec3) -> ek.vec3:
    a = _abs3(p) - size
    if _max3(a) < 0.0:
        return radial_field(a, p, size)

    b = _max_vec3_scalar(a, 0.0)
    c = _norm3_collision_sdf(b)
    g = ek.vec3(
        b[0] / c * p[0] / ek.math.abs(p[0]),
        b[1] / c * p[1] / ek.math.abs(p[1]),
        b[2] / c * p[2] / ek.math.abs(p[2]),
    )
    if a[0] <= 0.0:
        g = ek.vec3(0.0, g[1], g[2])
    if a[1] <= 0.0:
        g = ek.vec3(g[0], 0.0, g[2])
    if a[2] <= 0.0:
        g = ek.vec3(g[0], g[1], 0.0)
    return g


@ek.func
def grad_ellipsoid(p: ek.vec3, size: ek.vec3) -> ek.vec3:
    a = ek.vec3(p[0] / size[0], p[1] / size[1], p[2] / size[2])
    b = ek.vec3(a[0] / size[0], a[1] / size[1], a[2] / size[2])
    k0 = _norm3_collision_sdf(a)
    k1 = _norm3_collision_sdf(b)
    inv_k0 = 1.0 / k0
    inv_k1 = 1.0 / k1
    gk0 = b * inv_k0
    gk1 = ek.vec3(
        b[0] * inv_k1 / (size[0] * size[0]),
        b[1] * inv_k1 / (size[1] * size[1]),
        b[2] * inv_k1 / (size[2] * size[2]),
    )
    df_dk0 = (2.0 * k0 - 1.0) * inv_k1
    df_dk1 = k0 * (k0 - 1.0) * inv_k1 * inv_k1
    raw_grad = gk0 * df_dk0 - gk1 * df_dk1
    return raw_grad / _norm3_collision_sdf(raw_grad)


@ek.func
def grad_capsule(p: ek.vec3, size: ek.vec3) -> ek.vec3:
    half_height = size[1]
    pz_clamped = ek.math.clamp(p[2], -half_height, half_height)
    diff = ek.vec3(p[0], p[1], p[2] - pz_clamped)
    norm = _norm3_collision_sdf(diff)
    if norm > MJ_MINVAL:
        return diff / norm
    return ek.vec3(0.0, 0.0, 0.0)


@ek.func
def grad_cylinder(p: ek.vec3, size: ek.vec3) -> ek.vec3:
    radius = size[0]
    half_height = size[1]
    radial_dist = _norm2_collision_sdf(ek.vec2(p[0], p[1]))
    u = ek.vec3(0.0, 0.0, 0.0)
    if radial_dist > MJ_MINVAL:
        u = ek.vec3(p[0] / radial_dist, p[1] / radial_dist, 0.0)
    w = ek.vec3(0.0, 0.0, _sign_collision_sdf(p[2]))
    dx = radial_dist - radius
    dy = ek.math.abs(p[2]) - half_height

    if dx > 0.0 and dy > 0.0:
        v_len = _norm2_collision_sdf(ek.vec2(dx, dy))
        if v_len > MJ_MINVAL:
            return u * (dx / v_len) + w * (dy / v_len)
        return ek.vec3(0.0, 0.0, 0.0)
    if dx > 0.0:
        return u
    if dy > 0.0:
        return w
    if dx > dy:
        return u
    return w


@ek.func
def _primitive_sdf(geom_type: int, p: ek.vec3, size: ek.vec3) -> float:
    if geom_type == GeomType.PLANE:
        return p[2]
    if geom_type == GeomType.SPHERE:
        return sphere(p, size)
    if geom_type == GeomType.CAPSULE:
        return capsule(p, size)
    if geom_type == GeomType.CYLINDER:
        return cylinder(p, size)
    if geom_type == GeomType.BOX:
        return box(p, size)
    if geom_type == GeomType.ELLIPSOID:
        return ellipsoid(p, size)
    return 0.0


@ek.func
def _primitive_sdf_grad(geom_type: int, p: ek.vec3, size: ek.vec3) -> ek.vec3:
    if geom_type == GeomType.PLANE:
        return ek.vec3(0.0, 0.0, 1.0)
    if geom_type == GeomType.SPHERE:
        return grad_sphere(p)
    if geom_type == GeomType.CAPSULE:
        return grad_capsule(p, size)
    if geom_type == GeomType.CYLINDER:
        return grad_cylinder(p, size)
    if geom_type == GeomType.BOX:
        return grad_box(p, size)
    if geom_type == GeomType.ELLIPSOID:
        return grad_ellipsoid(p, size)
    return ek.vec3(0.0, 0.0, 0.0)


@ek.func
def _sdf_is_supported_primitive(geom_type: int) -> bool:
    if geom_type == GeomType.PLANE:
        return True
    if geom_type == GeomType.SPHERE:
        return True
    if geom_type == GeomType.CAPSULE:
        return True
    if geom_type == GeomType.CYLINDER:
        return True
    return False


@ek.func
def _sdf_primitive_volume_clearance(
    geom_type: int,
    p1: ek.vec3,
    p2: ek.vec3,
    size1: ek.vec3,
    sdf_intersection: bool,
    oct_child: ek.array[vec8i],
    oct_aabb: ek.array2d[ek.vec3],
    oct_coeff: ek.array[vec8],
    volume_root2: int,
) -> float:
    sdf1 = _primitive_sdf(geom_type, p1, size1)
    sdf2 = _sample_volume_sdf_arrays(oct_child, oct_aabb, oct_coeff, volume_root2, p2)
    if sdf_intersection:
        return ek.math.max(sdf1, sdf2)
    return sdf1 + sdf2 + ek.math.abs(ek.math.max(sdf1, sdf2))


@ek.func
def _sdf_primitive_volume_compute_grad(
    geom_type: int,
    p1: ek.vec3,
    p2: ek.vec3,
    rel_mat: ek.mat33,
    size1: ek.vec3,
    sdf_intersection: bool,
    oct_child: ek.array[vec8i],
    oct_aabb: ek.array2d[ek.vec3],
    oct_coeff: ek.array[vec8],
    volume_root2: int,
) -> ek.vec3:
    sdf1 = _primitive_sdf(geom_type, p1, size1)
    sdf2 = _sample_volume_sdf_arrays(oct_child, oct_aabb, oct_coeff, volume_root2, p2)
    grad1 = _primitive_sdf_grad(geom_type, p1, size1)
    grad2 = _sample_volume_grad_arrays(oct_child, oct_aabb, oct_coeff, volume_root2, p2)
    grad1_transformed = _mat33_transpose_vec_mul(rel_mat, grad1)

    if sdf_intersection:
        if sdf1 > sdf2:
            return grad1_transformed
        return grad2

    gradient = grad2 + grad1_transformed
    max_val = ek.math.max(sdf1, sdf2)
    max_grad = grad2
    if sdf1 > sdf2:
        max_grad = grad1_transformed
    return gradient + max_grad * ek.math.sign(max_val)


@ek.func
def _sdf_primitive_volume_gradient_step(
    geom_type: int,
    x_in: ek.vec3,
    rel_mat: ek.mat33,
    rel_pos: ek.vec3,
    size1: ek.vec3,
    niter: int,
    sdf_intersection: bool,
    oct_child: ek.array[vec8i],
    oct_aabb: ek.array2d[ek.vec3],
    oct_coeff: ek.array[vec8],
    volume_root2: int,
) -> tuple[float, ek.vec3]:
    amin = 1.0e-4
    rho = 0.5
    c = 0.1
    dist = 1.0e10
    x = x_in

    for _iteration in range(niter):
        alpha = 2.0
        x2 = x
        x1 = _mat33_vec_mul(rel_mat, x2) + rel_pos
        grad = _sdf_primitive_volume_compute_grad(
            geom_type,
            x1,
            x2,
            rel_mat,
            size1,
            sdf_intersection,
            oct_child,
            oct_aabb,
            oct_coeff,
            volume_root2,
        )
        dist0 = _sdf_primitive_volume_clearance(
            geom_type,
            x1,
            x,
            size1,
            sdf_intersection,
            oct_child,
            oct_aabb,
            oct_coeff,
            volume_root2,
        )
        grad_dot = _dot3_collision_sdf(grad, grad)
        if grad_dot < 1.0e-12:
            return dist0, x

        wolfe = -c * alpha * grad_dot
        while True:
            alpha *= rho
            wolfe *= rho
            x = x2 - grad * alpha
            x1 = _mat33_vec_mul(rel_mat, x) + rel_pos
            dist = _sdf_primitive_volume_clearance(
                geom_type,
                x1,
                x,
                size1,
                sdf_intersection,
                oct_child,
                oct_aabb,
                oct_coeff,
                volume_root2,
            )
            if alpha <= amin or dist - dist0 <= wolfe:
                break

        if dist > dist0:
            return dist, x

    return dist, x


@ek.func
def sdf_primitive_volume_gradient_descent(
    geom_type: int,
    x0_initial: ek.vec3,
    size1: ek.vec3,
    pos1: ek.vec3,
    rot1: ek.mat33,
    pos2: ek.vec3,
    rot2: ek.mat33,
    sdf_iterations: int,
    oct_child: ek.array[vec8i],
    oct_aabb: ek.array2d[ek.vec3],
    oct_coeff: ek.array[vec8],
    volume_root2: int,
) -> tuple[float, ek.vec3, ek.vec3]:
    rel_mat = _mat33_transpose_mat_mul(rot1, rot2)
    rel_pos = _mat33_transpose_vec_mul(rot1, pos2 - pos1)
    dist, x = _sdf_primitive_volume_gradient_step(
        geom_type,
        x0_initial,
        rel_mat,
        rel_pos,
        size1,
        sdf_iterations,
        False,
        oct_child,
        oct_aabb,
        oct_coeff,
        volume_root2,
    )
    dist, x = _sdf_primitive_volume_gradient_step(
        geom_type,
        x,
        rel_mat,
        rel_pos,
        size1,
        1,
        True,
        oct_child,
        oct_aabb,
        oct_coeff,
        volume_root2,
    )

    p1 = _mat33_vec_mul(rel_mat, x) + rel_pos
    grad1 = _primitive_sdf_grad(geom_type, p1, size1)
    grad1 = _mat33_transpose_vec_mul(rel_mat, grad1)
    grad1 = _normalize3_collision_sdf(grad1)
    grad2 = _sample_volume_grad_arrays(oct_child, oct_aabb, oct_coeff, volume_root2, x)
    grad2 = _normalize3_collision_sdf(grad2)
    normal = _normalize3_collision_sdf(grad1 - grad2)
    pos = _mat33_vec_mul(rot2, x) + pos2
    normal = _mat33_vec_mul(rot2, normal)
    pos = pos - normal * dist / 2.0
    return dist, pos, normal


@ek.func
def _sdf_volume_clearance(
    p1: ek.vec3,
    p2: ek.vec3,
    sdf_intersection: bool,
    oct_child: ek.array[vec8i],
    oct_aabb: ek.array2d[ek.vec3],
    oct_coeff: ek.array[vec8],
    volume_root1: int,
    volume_root2: int,
) -> float:
    sdf1 = _sample_volume_sdf_arrays(oct_child, oct_aabb, oct_coeff, volume_root1, p1)
    sdf2 = _sample_volume_sdf_arrays(oct_child, oct_aabb, oct_coeff, volume_root2, p2)
    if sdf_intersection:
        return ek.math.max(sdf1, sdf2)
    return sdf1 + sdf2 + ek.math.abs(ek.math.max(sdf1, sdf2))


@ek.func
def _sdf_volume_compute_grad(
    p1: ek.vec3,
    p2: ek.vec3,
    rel_mat: ek.mat33,
    sdf_intersection: bool,
    oct_child: ek.array[vec8i],
    oct_aabb: ek.array2d[ek.vec3],
    oct_coeff: ek.array[vec8],
    volume_root1: int,
    volume_root2: int,
) -> ek.vec3:
    sdf1 = _sample_volume_sdf_arrays(oct_child, oct_aabb, oct_coeff, volume_root1, p1)
    sdf2 = _sample_volume_sdf_arrays(oct_child, oct_aabb, oct_coeff, volume_root2, p2)
    grad1 = _sample_volume_grad_arrays(oct_child, oct_aabb, oct_coeff, volume_root1, p1)
    grad2 = _sample_volume_grad_arrays(oct_child, oct_aabb, oct_coeff, volume_root2, p2)
    grad1_transformed = _mat33_transpose_vec_mul(rel_mat, grad1)

    if sdf_intersection:
        if sdf1 > sdf2:
            return grad1_transformed
        return grad2

    gradient = grad2 + grad1_transformed
    max_val = ek.math.max(sdf1, sdf2)
    max_grad = grad2
    if sdf1 > sdf2:
        max_grad = grad1_transformed
    return gradient + max_grad * ek.math.sign(max_val)


@ek.func
def _sdf_volume_gradient_step(
    x_in: ek.vec3,
    rel_mat: ek.mat33,
    rel_pos: ek.vec3,
    niter: int,
    sdf_intersection: bool,
    oct_child: ek.array[vec8i],
    oct_aabb: ek.array2d[ek.vec3],
    oct_coeff: ek.array[vec8],
    volume_root1: int,
    volume_root2: int,
) -> tuple[float, ek.vec3]:
    amin = 1.0e-4
    rho = 0.5
    c = 0.1
    dist = 1.0e10
    x = x_in

    for _iteration in range(niter):
        alpha = 2.0
        x2 = x
        x1 = _mat33_vec_mul(rel_mat, x2) + rel_pos
        grad = _sdf_volume_compute_grad(
            x1,
            x2,
            rel_mat,
            sdf_intersection,
            oct_child,
            oct_aabb,
            oct_coeff,
            volume_root1,
            volume_root2,
        )
        dist0 = _sdf_volume_clearance(
            x1,
            x2,
            sdf_intersection,
            oct_child,
            oct_aabb,
            oct_coeff,
            volume_root1,
            volume_root2,
        )
        grad_dot = _dot3_collision_sdf(grad, grad)
        if grad_dot < 1.0e-12:
            return dist0, x

        wolfe = -c * alpha * grad_dot
        while True:
            alpha *= rho
            wolfe *= rho
            x = x2 - grad * alpha
            x1 = _mat33_vec_mul(rel_mat, x) + rel_pos
            dist = _sdf_volume_clearance(
                x1,
                x,
                sdf_intersection,
                oct_child,
                oct_aabb,
                oct_coeff,
                volume_root1,
                volume_root2,
            )
            if alpha <= amin or dist - dist0 <= wolfe:
                break

        if dist > dist0:
            return dist, x

    return dist, x


@ek.func
def _sdf_volume_volume_gradient_descent(
    x0_initial: ek.vec3,
    pos1: ek.vec3,
    rot1: ek.mat33,
    pos2: ek.vec3,
    rot2: ek.mat33,
    sdf_iterations: int,
    oct_child: ek.array[vec8i],
    oct_aabb: ek.array2d[ek.vec3],
    oct_coeff: ek.array[vec8],
    volume_root1: int,
    volume_root2: int,
) -> tuple[float, ek.vec3, ek.vec3]:
    rel_mat = _mat33_transpose_mat_mul(rot1, rot2)
    rel_pos = _mat33_transpose_vec_mul(rot1, pos2 - pos1)
    dist, x = _sdf_volume_gradient_step(
        x0_initial,
        rel_mat,
        rel_pos,
        sdf_iterations,
        False,
        oct_child,
        oct_aabb,
        oct_coeff,
        volume_root1,
        volume_root2,
    )
    dist, x = _sdf_volume_gradient_step(
        x,
        rel_mat,
        rel_pos,
        1,
        True,
        oct_child,
        oct_aabb,
        oct_coeff,
        volume_root1,
        volume_root2,
    )

    p1 = _mat33_vec_mul(rel_mat, x) + rel_pos
    grad1 = _sample_volume_grad_arrays(oct_child, oct_aabb, oct_coeff, volume_root1, p1)
    grad1 = _mat33_transpose_vec_mul(rel_mat, grad1)
    grad1 = _normalize3_collision_sdf(grad1)
    grad2 = _sample_volume_grad_arrays(oct_child, oct_aabb, oct_coeff, volume_root2, x)
    grad2 = _normalize3_collision_sdf(grad2)
    normal = _normalize3_collision_sdf(grad1 - grad2)
    pos = _mat33_vec_mul(rot2, x) + pos2
    normal = _mat33_vec_mul(rot2, normal)
    pos = pos - normal * dist / 2.0
    return dist, pos, normal


@ek.kernel(launch_bounds=(256, 4))
def _sdf_narrowphase(
    nmeshface: int,
    oct_child: ek.array[vec8i],
    oct_aabb: ek.array2d[ek.vec3],
    oct_coeff: ek.array[vec8],
    geom_type: ek.array[ek.int32],
    geom_condim: ek.array[ek.int32],
    geom_dataid: ek.array2d[ek.int32],
    geom_priority: ek.array[ek.int32],
    geom_solmix: ek.array2d[ek.float32],
    geom_solref: ek.array2d[ek.vec2],
    geom_solimp: ek.array2d[vec5],
    geom_size: ek.array2d[ek.vec3],
    geom_aabb: ek.array3d[ek.vec3],
    geom_friction: ek.array2d[ek.vec3],
    geom_margin: ek.array2d[ek.float32],
    geom_gap: ek.array2d[ek.float32],
    mesh_vertadr: ek.array[ek.int32],
    mesh_vertnum: ek.array[ek.int32],
    mesh_faceadr: ek.array[ek.int32],
    mesh_octadr: ek.array[ek.int32],
    mesh_graphadr: ek.array[ek.int32],
    mesh_vert: ek.array[ek.vec3],
    mesh_face: ek.array[ek.vec3i],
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
    pair_dim: ek.array[ek.int32],
    pair_solref: ek.array2d[ek.vec2],
    pair_solreffriction: ek.array2d[ek.vec2],
    pair_solimp: ek.array2d[vec5],
    pair_margin: ek.array2d[ek.float32],
    pair_gap: ek.array2d[ek.float32],
    pair_friction: ek.array2d[vec5],
    plugin: ek.array[ek.int32],
    plugin_attr: ek.array[vec128],
    geom_plugin_index: ek.array[ek.int32],
    geom_xpos_in: ek.array2d[ek.vec3],
    geom_xmat_in: ek.array2d[ek.mat33],
    naconmax_in: int,
    ncollision_in: ek.array[ek.int32],
    collision_pair_in: ek.array[ek.vec2i],
    collision_pairid_in: ek.array[ek.vec2i],
    collision_worldid_in: ek.array[ek.int32],
    sdf_initpoints: int,
    sdf_iterations: int,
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
):
    i, contact_tid = ek.tid()
    if i >= sdf_initpoints:
        return
    if contact_tid >= ncollision_in[0]:
        return
    geoms = collision_pair_in[contact_tid]
    g2 = geoms[1]
    type2 = geom_type[g2]
    if type2 != GeomType.SDF:
        return
    worldid = collision_worldid_in[contact_tid]
    _, margin, gap, condim, friction, solref, solreffriction, solimp = contact_params(
        geom_condim,
        geom_priority,
        geom_solmix,
        geom_solref,
        geom_solimp,
        geom_friction,
        geom_margin,
        geom_gap,
        pair_dim,
        pair_solref,
        pair_solreffriction,
        pair_solimp,
        pair_margin,
        pair_gap,
        pair_friction,
        collision_pair_in,
        collision_pairid_in,
        contact_tid,
        worldid,
    )
    geom1 = geom_collision_pair(
        geom_type,
        geom_dataid,
        geom_size,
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
        geom_xpos_in,
        geom_xmat_in,
        geoms,
        worldid,
        0,
    )
    geom2 = geom_collision_pair(
        geom_type,
        geom_dataid,
        geom_size,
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
        geom_xpos_in,
        geom_xmat_in,
        geoms,
        worldid,
        1,
    )

    aabb_id = worldid % geom_aabb.shape[0]
    g1 = geoms[0]
    type1 = geom_type[g1]

    g1_plugin = geom_plugin_index[g1]
    g2_plugin = geom_plugin_index[g2]

    g1_to_g2_rot = ek.math.transpose(geom1.rot) @ geom2.rot
    g1_to_g2_pos = ek.math.transpose(geom1.rot) @ (geom2.pos - geom1.pos)
    aabb_pos = geom_aabb[aabb_id, g1, 0]
    aabb_size = geom_aabb[aabb_id, g1, 1]
    identity = ek.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    aabb1 = transform_aabb(aabb_pos, aabb_size, ek.vec3(0.0), identity)
    aabb_pos = geom_aabb[aabb_id, g2, 0]
    aabb_size = geom_aabb[aabb_id, g2, 1]
    aabb2 = transform_aabb(aabb_pos, aabb_size, g1_to_g2_pos, g1_to_g2_rot)
    aabb_intersection = AABB()
    aabb_intersection.min = ek.math.max(aabb1.min, aabb2.min)
    aabb_intersection.max = ek.math.min(aabb1.max, aabb2.max)

    pos2 = geom2.pos
    rot2 = geom2.rot
    pos1 = geom1.pos
    rot1 = geom1.rot

    dataid_setid = worldid % geom_dataid.shape[0]

    attr1, g1_plugin_id, volume_data1, mesh_data1 = get_sdf_params(
        oct_child,
        oct_aabb,
        oct_coeff,
        mesh_octadr,
        plugin,
        plugin_attr,
        type1,
        geom1.size,
        g1_plugin,
        geom_dataid[dataid_setid, g1],
    )

    attr2, g2_plugin_id, volume_data2, mesh_data2 = get_sdf_params(
        oct_child,
        oct_aabb,
        oct_coeff,
        mesh_octadr,
        plugin,
        plugin_attr,
        type2,
        geom2.size,
        g2_plugin,
        geom_dataid[dataid_setid, g2],
    )

    mesh_data1.nmeshface = nmeshface
    mesh_data1.mesh_vertadr = mesh_vertadr
    mesh_data1.mesh_vert = mesh_vert
    mesh_data1.mesh_faceadr = mesh_faceadr
    mesh_data1.mesh_face = mesh_face
    mesh_data1.data_id = geom_dataid[dataid_setid, g1]
    mesh_data1.pos = geom1.pos
    mesh_data1.mat = geom1.rot
    mesh_data1.size = geom1.size
    mesh_data1.pnt = ek.vec3(-1.0)
    mesh_data1.vec = ek.vec3(0.0)
    mesh_data1.valid = 1

    mesh_data2.nmeshface = nmeshface
    mesh_data2.mesh_vertadr = mesh_vertadr
    mesh_data2.mesh_vert = mesh_vert
    mesh_data2.mesh_faceadr = mesh_faceadr
    mesh_data2.mesh_face = mesh_face
    mesh_data2.data_id = geom_dataid[dataid_setid, g2]
    mesh_data2.pos = geom2.pos
    mesh_data2.mat = geom2.rot
    mesh_data2.size = geom2.size
    mesh_data2.pnt = ek.vec3(-1.0)
    mesh_data2.vec = ek.vec3(0.0)
    mesh_data2.valid = 1

    x_g2 = ek.vec3(
        aabb_intersection.min[0] + (aabb_intersection.max[0] - aabb_intersection.min[0]) * halton(i, 2),
        aabb_intersection.min[1] + (aabb_intersection.max[1] - aabb_intersection.min[1]) * halton(i, 3),
        aabb_intersection.min[2] + (aabb_intersection.max[2] - aabb_intersection.min[2]) * halton(i, 5),
    )
    x = geom1.rot @ x_g2 + geom1.pos
    x0_initial = ek.math.transpose(rot2) @ (x - pos2)
    dist, pos, n = gradient_descent(
        type1,
        x0_initial,
        attr1,
        attr2,
        pos1,
        rot1,
        pos2,
        rot2,
        g1_plugin_id,
        g2_plugin_id,
        sdf_iterations,
        volume_data1,
        volume_data2,
        mesh_data1,
        mesh_data2,
    )
    write_contact(
        naconmax_in,
        0,
        dist,
        pos,
        make_frame(n),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        collision_pairid_in[contact_tid],
        worldid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
    )


@event_scope
def sdf_narrowphase(m: Model, d: Data, ctx: CollisionContext) -> None:
    """Run narrowphase collision detection for SDF geom pairs."""
    ek.launch(
        _sdf_narrowphase,
        args=[
            m.nmeshface,
            m.oct_child,
            m.oct_aabb,
            m.oct_coeff,
            m.geom_type,
            m.geom_condim,
            m.geom_dataid,
            m.geom_priority,
            m.geom_solmix,
            m.geom_solref,
            m.geom_solimp,
            m.geom_size,
            m.geom_aabb,
            m.geom_friction,
            m.geom_margin,
            m.geom_gap,
            m.mesh_vertadr,
            m.mesh_vertnum,
            m.mesh_faceadr,
            m.mesh_octadr,
            m.mesh_graphadr,
            m.mesh_vert,
            m.mesh_face,
            m.mesh_graph,
            m.mesh_polynum,
            m.mesh_polyadr,
            m.mesh_polynormal,
            m.mesh_polyvertadr,
            m.mesh_polyvertnum,
            m.mesh_polyvert,
            m.mesh_polymapadr,
            m.mesh_polymapnum,
            m.mesh_polymap,
            m.pair_dim,
            m.pair_solref,
            m.pair_solreffriction,
            m.pair_solimp,
            m.pair_margin,
            m.pair_gap,
            m.pair_friction,
            m.plugin,
            m.plugin_attr,
            m.geom_plugin_index,
            d.geom_xpos,
            d.geom_xmat,
            int(d.naconmax),
            d.ncollision,
            ctx.collision_pair,
            ctx.collision_pairid,
            ctx.collision_worldid,
            int(m.opt.sdf_initpoints),
            int(m.opt.sdf_iterations),
            d.contact.dist,
            d.contact.pos,
            d.contact.frame,
            d.contact.includemargin,
            d.contact.friction,
            d.contact.solref,
            d.contact.solreffriction,
            d.contact.solimp,
            d.contact.dim,
            d.contact.geom,
            d.contact.efc_address,
            d.contact.worldid,
            d.contact.type,
            d.contact.geomcollisionid,
            d.nacon,
        ],
        device=d.qpos.device,
        dim=(m.opt.sdf_initpoints, d.naconmax),
    )
