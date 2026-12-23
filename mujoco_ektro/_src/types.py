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

from dataclasses import dataclass
from dataclasses import field
from dataclasses import fields
from enum import IntEnum
from enum import IntFlag
from typing import Any
from typing import Callable
from typing import get_type_hints

import ektro as ek
MJ_MINVAL = 1.0e-15
MJ_MAXVAL = 1.0e10
MJ_MINIMP = 0.0001
MJ_MAXIMP = 0.9999
MJ_MAXCONPAIR = 50
MJ_MINMU = 1.0e-5
MJ_MINAWAKE = 10
PI = 3.141592653589793
MJ_MAX_EPAHORIZON = 24
MJ_MAX_EPAFACES = 5

# Maximum M block size where dense tile-Cholesky beats sparse LDL.
M_BLOCK_DENSE_MAX = 64

TILE_SIZE_JTDAJ_SPARSE = 16
TILE_SIZE_JTDAJ_DENSE = 16

_NPLUGINATTR = 128

vec2 = ek.vec2
vec3 = ek.vec3
vec5f = ek.vector(5, ek.float32)
vec6f = ek.vector(6, ek.float32)
vec6i = ek.vector(6, ek.int32)
vec8f = ek.vector(8, ek.float32)
vec8i = ek.vector(8, ek.int32)
vec10f = ek.vector(10, ek.float32)
vec11f = ek.vector(11, ek.float32)
vec_pluginattr = ek.vector(_NPLUGINATTR, ek.float32)
mat23f = ek.matrix((2, 3), ek.float32)
mat43f = ek.matrix((4, 3), ek.float32)
mat63f = ek.matrix((6, 3), ek.float32)

# Compatibility spellings used by the reference modules.
vec5 = vec5f
vec6 = vec6f
vec8 = vec8f
vec10 = vec10f
vec11 = vec11f
vec128 = vec_pluginattr
mat23 = mat23f
mat43 = mat43f
mat63 = mat63f


@dataclass
class BlockDim:
    """Formal block-dimension tuning contract for tiled kernels."""

    segmented_sort: int = 128
    actuator_velocity: int = 32
    ray: int = 64
    contact_sort: int = 64
    energy_vel_kinetic: int = 32
    cholesky_factorize: int = 96
    cholesky_factorize_solve: int = 128
    cholesky_solve: int = 64
    solve_LD_sparse_fused: int = 128
    update_gradient_cholesky: int = 64
    update_gradient_cholesky_blocked: int = 64
    update_gradient_JTDAJ_sparse: int = 64
    update_gradient_JTDAJ_dense: int = 128
    linesearch_iterative: int = 32
    update_gradient_grad: int = 256
    solve_beta_accumulate: int = 256
    solve_search_update_cg: int = 256
    solve_init_search_cg: int = 256
    contact_jac_tiled: int = 32
    qderiv_actuator_dense: int = 32
    render: int = 64


class BroadphaseType(IntEnum):
    NXN = 0
    SAP_TILE = 1
    SAP_SEGMENTED = 2


class BroadphaseFilter(IntFlag):
    PLANE = 1
    SPHERE = 2
    AABB = 4
    OBB = 8


class CamLightType(IntEnum):
    FIXED = 0
    TRACK = 1
    TRACKCOM = 2
    TARGETBODY = 3
    TARGETBODYCOM = 4


class ProjectionType(IntEnum):
    PERSPECTIVE = 0
    ORTHOGRAPHIC = 1


class Stage(IntEnum):
    """Computation stage passed to sensor callbacks."""

    POS = 1
    VEL = 2
    ACC = 3


class DataType(IntFlag):
    REAL = 0
    POSITIVE = 1


class ConeType(IntEnum):
    PYRAMIDAL = 0
    ELLIPTIC = 1


class DisableBit(IntFlag):
    CONSTRAINT = 1 << 0
    EQUALITY = 1 << 1
    FRICTIONLOSS = 1 << 2
    LIMIT = 1 << 3
    CONTACT = 1 << 4
    SPRING = 1 << 5
    DAMPER = 1 << 6
    GRAVITY = 1 << 7
    CLAMPCTRL = 1 << 8
    WARMSTART = 1 << 9
    FILTERPARENT = 1 << 10
    ACTUATION = 1 << 11
    REFSAFE = 1 << 12
    SENSOR = 1 << 13
    EULERDAMP = 1 << 15
    NATIVECCD = 1 << 17
    ISLAND = 1 << 18
    MULTICCD = 1 << 19


class EnableBit(IntFlag):
    ENERGY = 1 << 1
    INVDISCRETE = 1 << 3
    SLEEP = 1 << 4


class SleepPolicy(IntEnum):
    AUTO = 0
    AUTO_NEVER = 1
    AUTO_ALLOWED = 2


class IntegratorType(IntEnum):
    EULER = 0
    RK4 = 1
    IMPLICIT = 2
    IMPLICITFAST = 3


class SolverType(IntEnum):
    CG = 1
    NEWTON = 2


class CollisionType(IntEnum):
    PRIMITIVE = 0
    CONVEX = 1
    SDF = 2


class SleepState(IntEnum):
    STATIC = -1
    ASLEEP = 0
    AWAKE = 1


class WrapType(IntEnum):
    NONE = 0
    JOINT = 1
    PULLEY = 2
    SITE = 3
    SPHERE = 4
    CYLINDER = 5


class TrnType(IntEnum):
    JOINT = 0
    JOINTINPARENT = 1
    SLIDERCRANK = 2
    TENDON = 3
    SITE = 4
    BODY = 5


@dataclass(frozen=True)
class StaticModelMetadata:
    """Immutable host-side dispatch metadata built during model import."""

    has_dof_damping: bool = False
    sensor_pos_types: frozenset[int] = frozenset()
    sensor_limitpos_types: frozenset[int] = frozenset()
    sensor_vel_types: frozenset[int] = frozenset()
    sensor_limitvel_types: frozenset[int] = frozenset()
    sensor_acc_types: frozenset[int] = frozenset()
    sensor_touch_types: frozenset[int] = frozenset()
    sensor_tendonactfrc_types: frozenset[int] = frozenset()
    sensor_limitfrc_types: frozenset[int] = frozenset()
    contact_sort_required: bool = False
    tendon_wrap_counts: tuple[int, int, int, int, int] = (0, 0, 0, 0, 0)
    tendon_validated: bool = False
    transmission_validated: bool = False
    sparse_mass_metadata_ready: bool = False


class GeomType(IntEnum):
    PLANE = 0
    HFIELD = 1
    SPHERE = 2
    CAPSULE = 3
    ELLIPSOID = 4
    CYLINDER = 5
    BOX = 6
    MESH = 7
    SDF = 8
    FLEX = 105
    # Internal triangle primitive used by flex/mesh narrowphase.
    TRIANGLE = 999


class DynType(IntEnum):
    NONE = 0
    INTEGRATOR = 1
    FILTER = 2
    FILTEREXACT = 3
    MUSCLE = 4
    DCMOTOR = 5
    USER = 6


class GainType(IntEnum):
    FIXED = 0
    AFFINE = 1
    MUSCLE = 2
    DCMOTOR = 3
    USER = 4


class BiasType(IntEnum):
    NONE = 0
    AFFINE = 1
    MUSCLE = 2
    DCMOTOR = 3
    USER = 4


class JointType(IntEnum):
    FREE = 0
    BALL = 1
    SLIDE = 2
    HINGE = 3


class ConstraintType(IntEnum):
    EQUALITY = 0
    FRICTION_DOF = 1
    FRICTION_TENDON = 2
    LIMIT_JOINT = 3
    LIMIT_TENDON = 4
    CONTACT_FRICTIONLESS = 5
    CONTACT_PYRAMIDAL = 6
    CONTACT_ELLIPTIC = 7


class ConstraintState(IntEnum):
    SATISFIED = 0
    QUADRATIC = 1
    LINEARNEG = 2
    LINEARPOS = 3
    CONE = 4


class SensorType(IntEnum):
    TOUCH = 0
    ACCELEROMETER = 1
    VELOCIMETER = 2
    GYRO = 3
    FORCE = 4
    TORQUE = 5
    MAGNETOMETER = 6
    RANGEFINDER = 7
    CAMPROJECTION = 8
    JOINTPOS = 9
    JOINTVEL = 10
    TENDONPOS = 11
    TENDONVEL = 12
    ACTUATORPOS = 13
    ACTUATORVEL = 14
    ACTUATORFRC = 15
    JOINTACTFRC = 16
    TENDONACTFRC = 17
    BALLQUAT = 18
    BALLANGVEL = 19
    JOINTLIMITPOS = 20
    JOINTLIMITVEL = 21
    JOINTLIMITFRC = 22
    TENDONLIMITPOS = 23
    TENDONLIMITVEL = 24
    TENDONLIMITFRC = 25
    FRAMEPOS = 26
    FRAMEQUAT = 27
    FRAMEXAXIS = 28
    FRAMEYAXIS = 29
    FRAMEZAXIS = 30
    FRAMELINVEL = 31
    FRAMEANGVEL = 32
    FRAMELINACC = 33
    FRAMEANGACC = 34
    SUBTREECOM = 35
    SUBTREELINVEL = 36
    SUBTREEANGMOM = 37
    INSIDESITE = 38
    GEOMDIST = 39
    GEOMNORMAL = 40
    GEOMFROMTO = 41
    CONTACT = 42
    E_POTENTIAL = 43
    E_KINETIC = 44
    CLOCK = 45
    TACTILE = 46
    USER = 48


class EqType(IntEnum):
    CONNECT = 0
    WELD = 1
    JOINT = 2
    TENDON = 3
    FLEX = 4


class ContactType(IntFlag):
    CONSTRAINT = 1
    SENSOR = 2


class ObjType(IntEnum):
    UNKNOWN = 0
    BODY = 1
    XBODY = 2
    GEOM = 5
    SITE = 6
    CAMERA = 7
    FLEX = 12


class State(IntFlag):
    TIME = 1 << 0
    QPOS = 1 << 1
    QVEL = 1 << 2
    ACT = 1 << 3
    HISTORY = 1 << 4
    WARMSTART = 1 << 5
    CTRL = 1 << 6
    QFRC_APPLIED = 1 << 7
    XFRC_APPLIED = 1 << 8
    EQ_ACTIVE = 1 << 9
    MOCAP_POS = 1 << 10
    MOCAP_QUAT = 1 << 11
    NSTATE = 14
    PHYSICS = QPOS | QVEL | ACT | HISTORY
    FULLPHYSICS = 8223
    USER = 8128
    INTEGRATION = 16383
    USERDATA = 1 << 12


@dataclass(slots=True)
class Callback:
    passive: Callable | None = None
    control: Callable | None = None
    act_dyn: Callable | None = None
    act_gain: Callable | None = None
    act_bias: Callable | None = None
    sensor: Callable | None = None
    contactfilter: Callable | None = None
    sdf_narrowphase: Callable | None = None


class ArraySpec:
    shape: tuple[Any, ...] = ()
    dtype: Any = None
    ndim: int = 0


def _annotation_dtype(dtype: Any) -> Any:
    if dtype is float:
        return ek.float32
    if dtype is int:
        return ek.int32
    return dtype


def array(*shape_and_dtype: Any, dtype: Any | None = None) -> type[ArraySpec]:
    if dtype is None:
        if not shape_and_dtype:
            raise TypeError("array() requires shape tokens and dtype")
        *shape, dtype_value = shape_and_dtype
    else:
        shape = list(shape_and_dtype)
        dtype_value = dtype
    shape_tokens = tuple(shape)
    return type(
        "ArraySpecAnnotation",
        (ArraySpec,),
        {
            "shape": shape_tokens,
            "dtype": _annotation_dtype(dtype_value),
            "ndim": len(shape_tokens),
        },
    )


@dataclass(frozen=True, slots=True)
class TileSet:
    adr: ek.array[ek.int32]
    size: int
    elemid: ek.array[ek.int32] = None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TileSet):
            return False
        return (
            self.size == other.size
            and _tile_set_array_key(self.adr) == _tile_set_array_key(other.adr)
            and _tile_set_array_key(self.elemid) == _tile_set_array_key(other.elemid)
        )

    def __hash__(self) -> int:
        return hash((_tile_set_array_key(self.adr), self.size, _tile_set_array_key(self.elemid)))


@dataclass
class Statistic:
    """Formal model statistics contract."""

    meaninertia: array("*", float) = None


@dataclass
class Option:
    """Physics options.

    Attributes:
      timestep: simulation timestep
      impratio: ratio of friction to normal contact impedance
      tolerance: main solver tolerance
      ls_tolerance: CG and Newton linesearch tolerance
      noslip_tolerance: no-slip solver tolerance
      ccd_tolerance: convex collision detection tolerance
      sleep_tolerance: sleep velocity tolerance
      gravity: gravitational acceleration
      wind: wind for lift drag and viscosity
      magnetic: global magnetic flux
      density: density of medium
      viscosity: viscosity of medium
      o_margin: default geom margin
      o_solref: default constraint solver reference
      o_solimp: default constraint solver impedance
      o_friction: default contact friction
      integrator: integration mode
      cone: friction cone type
      jacobian: Jacobian type
      solver: solver algorithm
      iterations: number of main solver iterations
      ls_iterations: maximum linesearch iterations
      noslip_iterations: number of no-slip solver iterations
      ccd_iterations: number of convex collision detection iterations
      disableflags: standard feature disable bit flags
      enableflags: optional feature enable bit flags
      disableactuator: actuator disable bit mask
      sdf_initpoints: number of SDF gradient descent starting points
      sdf_iterations: maximum SDF gradient descent iterations
      impratio_invsqrt: inverse square root of impedance ratio
      broadphase: broadphase type
      broadphase_filter: broadphase filter bit flags
      graph_conditional: whether to use graph conditional execution
      run_collision_detection: whether the physics step runs collision detection
      contact_sensor_maxmatch: maximum contact sensor matching candidates
    """

    timestep: array("*", float) = None
    impratio: array("*", float) = None
    tolerance: array("*", float) = None
    ls_tolerance: array("*", float) = None
    noslip_tolerance: array("*", float) = None
    ccd_tolerance: array("*", float) = None
    sleep_tolerance: array("*", float) = None
    gravity: array("*", ek.vec3) = None
    wind: array("*", ek.vec3) = None
    magnetic: array("*", ek.vec3) = None
    density: array("*", float) = None
    viscosity: array("*", float) = None
    o_margin: array("*", float) = None
    o_solref: array("*", ek.vec2) = None
    o_solimp: array("*", vec5) = None
    o_friction: array("*", vec5) = None
    integrator: int = IntegratorType.EULER
    cone: int = ConeType.PYRAMIDAL
    jacobian: int = 0
    solver: int = SolverType.CG
    iterations: int = 0
    ls_iterations: int = 0
    noslip_iterations: int = 0
    ccd_iterations: int = 0
    disableflags: int = 0
    enableflags: int = 0
    disableactuator: int = 0
    sdf_initpoints: int = 0
    sdf_iterations: int = 0
    impratio_invsqrt: array("*", float) = None
    broadphase: BroadphaseType = BroadphaseType.NXN
    broadphase_filter: BroadphaseFilter = BroadphaseFilter.PLANE | BroadphaseFilter.SPHERE | BroadphaseFilter.OBB
    graph_conditional: bool = False
    run_collision_detection: bool = True
    contact_sensor_maxmatch: int = -1

    @property
    def ls_parallel(self) -> bool:
        raise AttributeError("ls_parallel is not part of the formal MuJoCo-Ektro option contract.")

    @ls_parallel.setter
    def ls_parallel(self, value: bool) -> None:
        raise AttributeError("ls_parallel is not part of the formal MuJoCo-Ektro option contract.")

    @property
    def ls_parallel_min_step(self) -> float:
        raise AttributeError("ls_parallel_min_step is not part of the formal MuJoCo-Ektro option contract.")

    @ls_parallel_min_step.setter
    def ls_parallel_min_step(self, value: float) -> None:
        raise AttributeError("ls_parallel_min_step is not part of the formal MuJoCo-Ektro option contract.")


@dataclass(slots=True)
class RenderContext:
    """Materialized SOA resources for the formal staged camera renderer."""

    nworld: int
    nrender: int
    total_rays: int
    device: str
    use_precomputed_rays: bool
    use_textures: bool
    use_shadows: bool
    render_skybox: bool
    use_ambient_lighting: bool
    enable_specular: bool
    enable_emission: bool
    enable_per_light_ambient: bool
    enable_backface_culling: bool
    znear: float
    cam_id_map: ek.EkArray
    cam_res: ek.EkArray
    ray_adr: ek.EkArray
    rgb_adr: ek.EkArray
    depth_adr: ek.EkArray
    seg_adr: ek.EkArray
    ray_camera: ek.EkArray
    render_rgb: ek.EkArray
    render_depth: ek.EkArray
    render_seg: ek.EkArray
    tex_adr: ek.EkArray
    tex_width: ek.EkArray
    tex_height: ek.EkArray
    tex_nchannel: ek.EkArray
    tex_data: ek.EkArray
    mesh_texcoord: ek.EkArray
    mesh_texcoord_offsets: ek.EkArray
    mesh_facetexcoord: ek.EkArray
    skybox_tex_id: ek.EkArray
    skybox_face_width: ek.EkArray
    local_ray: ek.EkArray
    ray_pnt: ek.EkArray
    ray_vec: ek.EkArray
    ray_bodyexclude: ek.EkArray
    ray_dist: ek.EkArray
    ray_geomid: ek.EkArray
    ray_flexid: ek.EkArray
    ray_normal: ek.EkArray
    ray_bary_u: ek.EkArray
    ray_bary_v: ek.EkArray
    ray_face: ek.EkArray
    ray_meshid: ek.EkArray
    nflexedge_render: int
    nflexface_render: int
    has_flex_2d: bool
    flex_rgba: ek.EkArray
    flexvert_norm: ek.EkArray
    flex_edge_flexid: ek.EkArray
    flex_edge_edgeid: ek.EkArray
    flex_face_flexid: ek.EkArray
    flex_face_vertex: ek.EkArray
    flex_face_offset: ek.EkArray
    bvh_ngeom: int
    bvh_nflexgeom: int
    enabled_geom_ids: ek.EkArray
    mesh_bounds_size: ek.EkArray
    hfield_bounds_size: ek.EkArray
    lower: ek.EkArray
    upper: ek.EkArray
    group: ek.EkArray
    group_root: ek.EkArray
    bvh: object | None
    bvh_id: int
    render_flex_bvh: object | None
    ray_asset_bvh: object
    rgb_data: ek.EkArray
    depth_data: ek.EkArray
    seg_data: ek.EkArray
    geomgroup: object
    background_color: object
    headlight_active: bool
    headlight_ambient: object
    headlight_diffuse: object
    headlight_specular: object
    light_attenuation_is_default: bool
    has_spot_lights: bool
    has_textured_mesh: bool
    camera_ids: tuple[int, ...]
    camera_resolutions: tuple[tuple[int, int], ...]
    ray_offsets: tuple[int, ...]

    @property
    def textures(self) -> ek.EkArray:
        """Return the one-entry-per-texture inventory owned by this context."""

        return self.tex_adr



@dataclass
class Model:
    """Model definition and parameters.

    Attributes:
      nq: number of generalized coordinates
      nv: number of degrees of freedom
      nu: number of actuators/controls
      na: number of activation states
      nbody: number of bodies
      noct: number of total octree cells in all meshes
      njnt: number of joints
      ntree: number of kinematic trees
      nM: number of non-zeros in sparse inertia matrix
      nC: number of non-zeros in sparse body-dof matrix
      nD: number of non-zeros in sparse derivative matrix
      ngeom: number of geoms
      nsite: number of sites
      ncam: number of cameras
      nlight: number of lights
      nflex: number of flexes
      nflexvert: number of vertices in all flexes
      nflexedge: number of edges in all flexes
      nflexelem: number of elements in all flexes
      nflexelemdata: number of element vertex ids in all flexes
      nflexstiffness: number of stiffness parameters in all flexes
      nflexbending: number of bending parameters in all flexes
      nflexelemedge: number of element edge ids in all flexes
      nflexshelldata: number of shell fragment vertex ids in all flexes
      nflexevpair: number of element-vertex pairs in all flexes
      nJfe: number of non-zeros in sparse flexedge Jacobian
      nmesh: number of meshes
      nmeshvert: number of vertices for all meshes
      nmeshnormal: number of normals in all meshes
      nmeshface: number of faces for all meshes
      nmeshgraph: number of ints in mesh auxiliary data
      nmeshpoly: number of polygons in all meshes
      nmeshpolyvert: number of vertices in all polygons
      nmeshpolymap: number of polygons in vertex map
      nhfield: number of heightfields
      nhfielddata: size of elevation data
      nmat: number of materials
      npair: number of predefined geom pairs
      nexclude: number of excluded geom pairs
      neq: number of equality constraints
      ntendon: number of tendons
      nJten: number of non-zeros in sparse tendon Jacobian
      nwrap: number of wrap objects in all tendon paths
      nsensor: number of sensors
      nmocap: number of mocap bodies
      nplugin: number of plugin instances
      nJmom: number of non-zeros in actuator_moment
      ngravcomp: number of bodies with nonzero gravcomp
      nuserdata: number of custom user parameters
      nsensordata: number of elements in sensor data vector
      nhistory: number of history buffer entries
      opt: physics options
      stat: model statistics
      qpos0: qpos values at default pose                       (*, nq)
      qpos_spring: reference pose for springs                  (*, nq)
      body_parentid: id of body's parent                       (nbody,)
      body_rootid: id of root above body                       (nbody,)
      body_weldid: id of body that this body is welded to      (nbody,)
      body_mocapid: id of mocap data; -1: none                 (nbody,)
      body_jntnum: number of joints for this body              (nbody,)
      body_jntadr: start addr of joints; -1: no joints         (nbody,)
      body_dofnum: number of motion degrees of freedom         (nbody,)
      body_dofadr: start addr of dofs; -1: no dofs             (nbody,)
      body_treeid: id of body's tree; -1: static               (nbody,)
      body_geomnum: number of geoms                            (nbody,)
      body_geomadr: start addr of geoms; -1: no geoms          (nbody,)
      body_pos: position offset rel. to parent body            (*, nbody, 3)
      body_quat: orientation offset rel. to parent body        (*, nbody, 4)
      body_ipos: local position of center of mass              (*, nbody, 3)
      body_iquat: local orientation of inertia ellipsoid       (*, nbody, 4)
      body_mass: mass                                          (*, nbody,)
      body_subtreemass: mass of subtree starting at this body  (*, nbody,)
      body_inertia: diagonal inertia in ipos/iquat frame       (*, nbody, 3)
      body_invweight0: mean inv inert in qpos0 (trn, rot)      (*, nbody, 2)
      body_gravcomp: antigravity force, units of body weight   (*, nbody)
      body_contype: OR over all geom contypes                  (nbody,)
      body_conaffinity: OR over all geom conaffinities         (nbody,)
      oct_child: octree children                               (noct, 8)
      oct_aabb: octree axis-aligned bounding boxes             (noct, 2, 3)
      oct_coeff: octree interpolation coefficients             (noct, 8)
      jnt_type: type of joint (JointType)                      (njnt,)
      jnt_qposadr: start addr in 'qpos' for joint's data       (njnt,)
      jnt_dofadr: start addr in 'qvel' for joint's data        (njnt,)
      jnt_bodyid: id of joint's body                           (njnt,)
      jnt_limited: does joint have limits                      (njnt,)
      jnt_actfrclimited: does joint have actuator force limits (njnt,)
      jnt_actgravcomp: is gravcomp force applied via actuators (njnt,)
      jnt_solref: constraint solver reference: limit           (*, njnt, mjNREF)
      jnt_solimp: constraint solver impedance: limit           (*, njnt, mjNIMP)
      jnt_pos: local anchor position                           (*, njnt, 3)
      jnt_axis: local joint axis                               (*, njnt, 3)
      jnt_stiffness: stiffness coefficient                     (*, njnt)
      jnt_stiffnesspoly: high-order stiffness coefficients     (*, njnt, 2)
      jnt_range: joint limits                                  (*, njnt, 2)
      jnt_actfrcrange: range of total actuator force           (*, njnt, 2)
      jnt_margin: min distance for limit detection             (*, njnt)
      dof_bodyid: id of dof's body                             (nv,)
      dof_jntid: id of dof's joint                             (nv,)
      dof_parentid: id of dof's parent; -1: none               (nv,)
      dof_treeid: id of dof's tree                             (nv,)
      dof_Madr: dof address in M-diagonal                      (nv,)
      dof_solref: constraint solver reference: frictionloss    (*, nv, NREF)
      dof_solimp: constraint solver impedance: frictionloss    (*, nv, NIMP)
      dof_frictionloss: dof friction loss                      (*, nv)
      dof_armature: dof armature inertia/mass                  (*, nv)
      dof_damping: damping coefficient                         (*, nv)
      dof_dampingpoly: high-order damping coefficients         (*, nv, 2)
      dof_invweight0: diag. inverse inertia in qpos0           (*, nv)
      dof_length: dof length for weighting velocity norm       (nv,)
      tree_bodynum: number of bodies in tree (incl. root)      (ntree,)
      tree_dofadr: start address of tree's dofs                (ntree,)
      tree_dofnum: number of dofs in tree                      (ntree,)
      tree_sleep_policy: tree sleep policy (SleepPolicy)       (ntree,)
      geom_type: geometric type (GeomType)                     (ngeom,)
      geom_contype: geom contact type                          (ngeom,)
      geom_conaffinity: geom contact affinity                  (ngeom,)
      geom_condim: contact dimensionality (1, 3, 4, 6)         (ngeom,)
      geom_bodyid: id of geom's body                           (ngeom,)
      geom_dataid: id of geom's mesh/hfield; -1: none          (*, ngeom)
      geom_matid: material id for rendering                    (*, ngeom,)
      geom_group: geom group inclusion/exclusion mask          (ngeom,)
      geom_priority: geom contact priority                     (ngeom,)
      geom_solmix: mixing coef for solref/imp in geom pair     (*, ngeom,)
      geom_solref: constraint solver reference: contact        (*, ngeom, mjNREF)
      geom_solimp: constraint solver impedance: contact        (*, ngeom, mjNIMP)
      geom_size: geom-specific size parameters                 (*, ngeom, 3)
      geom_aabb: bounding box, (center, size)                  (*, ngeom, 2, 3)
      geom_rbound: radius of bounding sphere                   (*, ngeom,)
      geom_pos: local position offset rel. to body             (*, ngeom, 3)
      geom_quat: local orientation offset rel. to body         (*, ngeom, 4)
      geom_friction: friction for (slide, spin, roll)          (*, ngeom, 3)
      geom_margin: detect contact if dist<margin               (*, ngeom,)
      geom_gap: additional contact detection buffer            (*, ngeom,)
      geom_fluid: fluid interaction parameters                 (ngeom, mjNFLUID)
      geom_rgba: rgba when material is omitted                 (*, ngeom, 4)
      site_type: geom type for rendering (GeomType)            (nsite,)
      site_bodyid: id of site's body                           (nsite,)
      site_size: geom size for rendering                       (nsite, 3)
      site_pos: local position offset rel. to body             (*, nsite, 3)
      site_quat: local orientation offset rel. to body         (*, nsite, 4)
      cam_mode: camera tracking mode (CamLightType)            (ncam,)
      cam_bodyid: id of camera's body                          (ncam,)
      cam_targetbodyid: id of targeted body; -1: none          (ncam,)
      cam_pos: position rel. to body frame                     (*, ncam, 3)
      cam_quat: orientation rel. to body frame                 (*, ncam, 4)
      cam_poscom0: global position rel. to sub-com in qpos0    (*, ncam, 3)
      cam_pos0: global position rel. to body in qpos0          (*, ncam, 3)
      cam_mat0: global orientation in qpos0                    (*, ncam, 3, 3)
      cam_projection: projection type (ProjectionType)         (ncam,)
      cam_fovy: y field-of-view (ortho ? len : deg)            (*, ncam)
      cam_resolution: resolution: pixels [width, height]       (ncam, 2)
      cam_sensorsize: sensor size: length [width, height]      (ncam, 2)
      cam_intrinsic: [focal length; principal point]           (*, ncam, 4)
      light_mode: light tracking mode (CamLightType)           (nlight,)
      light_bodyid: id of light's body                         (nlight,)
      light_targetbodyid: id of targeted body; -1: none        (nlight,)
      light_type: spot, directional, etc. (mjtLightType)       (*, nlight)
      light_castshadow: does light cast shadows                (*, nlight)
      light_active: is light active                            (*, nlight)
      light_pos: position rel. to body frame                   (*, nlight, 3)
      light_dir: direction rel. to body frame                  (*, nlight, 3)
      light_poscom0: global position rel. to sub-com in qpos0  (*, nlight, 3)
      light_pos0: global position rel. to body in qpos0        (*, nlight, 3)
      light_dir0: global direction in qpos0                    (*, nlight, 3)
      light_attenuation: OpenGL constant/linear/quadratic      (*, nlight, 3)
      light_cutoff: spotlight half-cone angle in degrees       (*, nlight)
      light_exponent: spotlight angular falloff exponent       (*, nlight)
      light_ambient: ambient RGB                               (*, nlight, 3)
      light_diffuse: diffuse RGB                               (*, nlight, 3)
      light_specular: specular RGB                             (*, nlight, 3)
      flex_contype: flex contact type                          (nflex,)
      flex_conaffinity: flex contact affinity                  (nflex,)
      flex_condim: contact dimensionality (1, 3, 4, 6)         (nflex,)
      flex_priority: geom contact priority                     (nflex,)
      flex_solmix: mixing coef for solref/imp in geom pair     (nflex,)
      flex_solref: constraint solver reference: contact        (nflex, mjNREF)
      flex_solimp: constraint solver impedance: contact        (nflex, mjNIMP)
      flex_friction: friction for (slide, spin, roll)          (nflex, 3)
      flex_margin: detect contact if dist<margin               (nflex,)
      flex_gap: include in solver if dist<margin-gap           (nflex,)
      flex_internal: internal collision enabled                (nflex,)
      flex_selfcollide: self-collision mode                    (nflex,)
      flex_dim: 1: lines, 2: triangles, 3: tetrahedra          (nflex,)
      flex_vertadr: first vertex address                       (nflex,)
      flex_vertnum: number of vertices                         (nflex,)
      flex_edgeadr: first edge address                         (nflex,)
      flex_edgenum: number of edges                            (nflex,)
      flex_elemadr: first element address                      (nflex,)
      flex_elemnum: number of elements                         (nflex,)
      flex_elemdataadr: first element vertex id address        (nflex,)
      flex_stiffnessadr: stiffness matrix address               (nflex,)
      flex_elemedgeadr: first element edge id address          (nflex,)
      flex_bendingadr: first bending data address              (nflex,)
      flex_shellnum: number of shells                          (nflex,)
      flex_shelldataadr: first shell data address              (nflex,)
      flex_evpairadr: first element-vertex pair address        (nflex,)
      flex_evpairnum: number of element-vertex pairs           (nflex,)
      flex_vertbodyid: vertex body ids                         (nflexvert,)
      flex_edge: edge vertex ids (2 per edge)                  (nflexedge, 2)
      flex_edgeflap: adjacent vertex ids (dim=2 only)          (nflexedge, 2)
      flex_elem: element vertex ids (dim+1 per elem)           (nflexelemdata,)
      flex_elemedge: element edge ids                          (nflexelemedge,)
      flex_shell: shell fragment vertex ids (dim per frag)     (nflexshelldata,)
      flex_evpair: element-vertex pair indices                 (nflexevpair, 2)
      flex_vert: vertex local positions                        (nflexvert, 3)
      flexedge_length0: edge lengths in qpos0                  (nflexedge,)
      flexedge_invweight0: inv. inertia for the edge           (nflexedge,)
      flex_radius: radius around primitive element             (nflex,)
      flex_stiffness: finite element stiffness matrix          (nflexstiffness,)
      flex_bending: bending stiffness                          (nflexbending,)
      flex_damping: Rayleigh's damping coefficient             (nflex,)
      flex_centered: flex vertices are centered at body origin (nflex,)
      flexedge_J_rownnz: number of nonzeros in Jacobian row    (nflexedge,)
      flexedge_J_rowadr: row start address in colind array     (nflexedge,)
      flexedge_J_colind: column indices in sparse Jacobian     (nJfe,)
      mesh_vertadr: first vertex address                       (nmesh,)
      mesh_vertnum: number of vertices                         (nmesh,)
      mesh_faceadr: first face address                         (nmesh,)
      mesh_octadr: octree address for each mesh                (nmesh,)
      mesh_normaladr: first normal address                     (nmesh,)
      mesh_normalnum: number of normals                        (nmesh,)
      mesh_graphadr: graph data address; -1: no graph          (nmesh,)
      mesh_vert: vertex positions for all meshes               (nmeshvert, 3)
      mesh_normal: normals for all meshes                      (nmeshnormal, 3)
      mesh_face: face indices for all meshes                   (nface, 3)
      mesh_graph: convex graph data                            (nmeshgraph,)
      mesh_pos: translation applied to asset vertices          (nmesh, 3)
      mesh_quat: rotation applied to asset vertices            (nmesh, 4)
      mesh_polynum: number of polygons per mesh                (nmesh,)
      mesh_polyadr: first polygon address per mesh             (nmesh,)
      mesh_polynormal: all polygon normals                     (nmeshpoly, 3)
      mesh_polyvertadr: polygon vertex start address           (nmeshpoly,)
      mesh_polyvertnum: number of vertices per polygon         (nmeshpoly,)
      mesh_polyvert: all polygon vertices                      (nmeshpolyvert,)
      mesh_polymapadr: first polygon address per vertex        (nmeshvert,)
      mesh_polymapnum: number of polygons per vertex           (nmeshvert,)
      mesh_polymap: vertex to polygon map                      (nmeshpolymap,)
      hfield_size: (x, y, z_top, z_bottom)                     (nhfield, 4)
      hfield_nrow: number of rows in grid                      (nhfield,)
      hfield_ncol: number of columns in grid                   (nhfield,)
      hfield_adr: start address in hfield_data                 (nhfield,)
      hfield_data: elevation data                              (nhfielddata,)
      mat_texid: texture id for rendering                      (*, nmat, mjNTEXROLE)
      mat_texrepeat: texture repeat for rendering              (*, nmat, 2)
      mat_emission: emission scalar (self-illumination)        (*, nmat)
      mat_specular: specular reflection scalar                 (*, nmat)
      mat_shininess: shininess in [0, 1], mapped to GL [0, 128](*, nmat)
      mat_rgba: rgba                                           (*, nmat, 4)
      pair_dim: contact dimensionality                         (npair,)
      pair_geom1: id of geom1                                  (npair,)
      pair_geom2: id of geom2                                  (npair,)
      pair_solref: solver reference: contact normal            (*, npair, mjNREF)
      pair_solreffriction: solver reference: contact friction  (*, npair, mjNREF)
      pair_solimp: solver impedance: contact                   (*, npair, mjNIMP)
      pair_margin: detect contact if dist<margin               (*, npair,)
      pair_gap: additional contact detection buffer            (*, npair,)
      pair_friction: tangent1, 2, spin, roll1, 2               (*, npair, 5)
      exclude_signature: body1 << 16 + body2                   (nexclude,)
      eq_type: constraint type (EqType)                        (neq,)
      eq_obj1id: id of object 1                                (neq,)
      eq_obj2id: id of object 2                                (neq,)
      eq_objtype: type of both objects (ObjType)               (neq,)
      eq_active0: initial enable/disable constraint state      (neq,)
      eq_solref: constraint solver reference                   (*, neq, mjNREF)
      eq_solimp: constraint solver impedance                   (*, neq, mjNIMP)
      eq_data: numeric data for constraint                     (*, neq, mjNEQDATA)
      tendon_adr: address of first object in tendon's path     (ntendon,)
      tendon_num: number of objects in tendon's path           (ntendon,)
      ten_J_rownnz: number of non-zeros in each tendon row     (ntendon,)
      ten_J_rowadr: row start address for sparse ten_J         (ntendon,)
      ten_J_colind: column indices in sparse ten_J             (nJten,)
      tendon_limited: does tendon have length limits           (ntendon,)
      tendon_actfrclimited: does ten have actuator force limit (ntendon,)
      tendon_solref_lim: constraint solver reference: limit    (*, ntendon, mjNREF)
      tendon_solimp_lim: constraint solver impedance: limit    (*, ntendon, mjNIMP)
      tendon_solref_fri: constraint solver reference: friction (*, ntendon, mjNREF)
      tendon_solimp_fri: constraint solver impedance: friction (*, ntendon, mjNIMP)
      tendon_range: tendon length limits                       (*, ntendon, 2)
      tendon_actfrcrange: range of total actuator force        (*, ntendon, 2)
      tendon_margin: min distance for limit detection          (*, ntendon)
      tendon_stiffness: stiffness coefficient                  (*, ntendon)
      tendon_stiffnesspoly: high-order stiffness coefficients  (*, ntendon, 2)
      tendon_damping: damping coefficient                      (*, ntendon)
      tendon_dampingpoly: high-order damping coefficients      (*, ntendon, 2)
      tendon_armature: inertia associated with tendon velocity (*, ntendon)
      tendon_frictionloss: loss due to friction                (*, ntendon)
      tendon_lengthspring: spring resting length range         (*, ntendon, 2)
      tendon_length0: tendon length in qpos0                   (*, ntendon)
      tendon_invweight0: inv. weight in qpos0                  (*, ntendon)
      wrap_type: wrap object type (WrapType)                   (nwrap,)
      wrap_objid: object id: geom, site, joint                 (nwrap,)
      wrap_prm: divisor, joint coef, or site id                (nwrap,)
      actuator_trntype: transmission type (TrnType)            (nu,)
      actuator_dyntype: dynamics type (DynType)                (nu,)
      actuator_gaintype: gain type (GainType)                  (nu,)
      actuator_biastype: bias type (BiasType)                  (nu,)
      actuator_trnid: transmission id: joint, tendon, site     (nu, 2)
      actuator_actadr: first activation address; -1: stateless (nu,)
      actuator_actnum: number of activation variables          (nu,)
      actuator_history: history buffer sizes                   (nu, 2)
      actuator_historyadr: history buffer address              (nu,)
      actuator_delay: delay in seconds                         (nu,)
      actuator_ctrllimited: is control limited                 (nu,)
      actuator_forcelimited: is force limited                  (nu,)
      actuator_actlimited: is activation limited               (nu,)
      actuator_dynprm: dynamics parameters                     (*, nu, mjNDYN)
      actuator_gainprm: gain parameters                        (*, nu, mjNGAIN)
      actuator_biasprm: bias parameters                        (*, nu, mjNBIAS)
      actuator_actearly: step activation before force          (nu,)
      actuator_ctrlrange: range of controls                    (*, nu, 2)
      actuator_forcerange: range of forces                     (*, nu, 2)
      actuator_actrange: range of activations                  (*, nu, 2)
      actuator_gear: scale length and transmitted force        (*, nu, 6)
      actuator_cranklength: crank length for slider-crank      (*, nu)
      actuator_acc0: acceleration from unit force in qpos0     (*, nu)
      actuator_lengthrange: feasible actuator length range     (*, nu, 2)
      sensor_type: sensor type (SensorType)                    (nsensor,)
      sensor_datatype: numeric data type (DataType)            (nsensor,)
      sensor_objtype: type of sensorized object (ObjType)      (nsensor,)
      sensor_objid: id of sensorized object                    (nsensor,)
      sensor_reftype: type of reference frame (ObjType)        (nsensor,)
      sensor_refid: id of reference frame; -1: global frame    (nsensor,)
      sensor_intprm: sensor parameters                         (nsensor, mjNSENS)
      sensor_dim: number of scalar outputs                     (nsensor,)
      sensor_adr: address in sensor array                      (nsensor,)
      sensor_cutoff: cutoff for real and positive; 0: ignore   (nsensor,)
      sensor_history: history buffer sizes                     (nsensor, 2)
      sensor_historyadr: history buffer address                (nsensor,)
      sensor_delay: delay in seconds                           (nsensor,)
      sensor_interval: sensor interval and phase               (nsensor, 2)
      plugin: globally registered plugin slot number           (nplugin,)
      plugin_attr: config attributes of geom plugin            (nplugin, _NPLUGINATTR)
      M_rownnz: number of non-zeros in each row of M           (nv,)
      M_rowadr: index of each row in M                         (nv,)
      M_colind: column indices of non-zeros in M               (nC,)
      mapM2M: index mapping from M (legacy) to M (CSR)         (nC)
      D_rownnz: non-zeros per row in D-structure               (nv,)
      D_rowadr: row start addresses in D-structure             (nv,)
      D_diag: diagonal element index within each row           (nv,)
      D_colind: column indices in D-structure                  (nD,)
      mapM2D: index mapping from M to D                        (nD,)
      mapD2M: index mapping from D to M                        (nC,)

    warp only fields:
      callback: custom physics callbacks
      nbranch: number of branches (leaf-to-root paths)
      nv_pad: number of degrees of freedom + padding
      nacttrnbody: number of actuators with body transmission
      nsensorcollision: number of unique collisions for
                        geom distance sensors
      nsensortaxel: number of taxels in all tactile sensors
      nsensorcontact: number of contact sensors
      nrangefinder: number of rangefinder sensors
      nmaxcondim: maximum condim across geoms, pairs, and flexes
      nmaxpyramid: maximum number of pyramid directions
      nmaxpolygon: maximum number of verts per polygon
      nmaxmeshdeg: maximum number of polygons per vert
      is_sparse: constraint Jacobian/Hessian layout (sparse vs dense). Does not affect M, whose
        factorization is a per-block decision -- see qLD_* and m_block_layout
      qLD_has_dense: any M block factors as a packed dense block
      qLD_has_simple: any M block is simple (diagonal -> 1/diag, no factorization)
      qLD_has_sparse: any M block factors via sparse LDL (oversized block / tendon armature)
      qLD_block_total: packed length of the dense region per world (also the offset of the LDL region)
      qLD_block_adr: packed offset of each dof's diagonal block; 0 if sparse  (nv,)
      qLD_dof_dense: per-dof flag, 1 if the dof's block is dense (packed)     (nv,)
      qLD_dof_simple: per-dof flag, 1 if the dof's block is simple (diagonal) (nv,)
      qLD_simple_dofs: indices of the simple (diagonal) dofs                  (nsimple,)
      has_fluid: True if wind, density, or viscosity are non-zero at put_model time
      has_sdf_geom: whether the model contains SDF geoms
      has_flex_selfcollide: whether any flex has self-collision enabled
      max_flex_dim: maximum flex dimension in the model
      block_dim: block dim options
      body_tree: list of body ids by tree level
      body_branches: flattened body ids for all branches
      body_branch_start: start index in body_branches for each branch   (nbranch + 1,)
      mocap_bodyid: id of body for mocap                       (nmocap,)
      body_fluid_ellipsoid: does body use ellipsoid fluid      (nbody,)
      jnt_limited_slide_hinge_adr: limited/slide/hinge jntadr
      jnt_limited_ball_adr: limited/ball jntadr
      body_isdofancestor: precomputed mask of which DOFs affect each body
      dof_tri_row: dof upper triangle row (used in solver)
      dof_tri_col: dof upper triangle col (used in solver)
      nxn_geom_pair: collision pair geom ids [-2, ngeom-1]
      nxn_geom_pair_filtered: valid collision pair geom ids
                              [-1, ngeom - 1]
      nxn_pairid: contact pair id, -1 if not predefined,
                    -2 if skipped
                  collision id, else -1
      nxn_pairid_filtered: active subset of nxn_pairid
      geom_pair_type_count: count of max number of each
                            potential collision
      geom_plugin_index: geom index in plugin array            (ngeom,)
      eq_connect_adr: eq_* addresses of type `CONNECT`
      eq_wld_adr: eq_* addresses of type `WELD`
      eq_jnt_adr: eq_* addresses of type `JOINT`
      eq_ten_adr: eq_* addresses of type `TENDON`
      eq_flex_adr: eq * addresses of type `FLEX
      tendon_jnt_adr: joint tendon address
      tendon_site_pair_adr: site pair tendon address
      tendon_geom_adr: geom tendon address
      tendon_limited_adr: addresses for limited tendons
      max_ten_J_rownnz: maximum number of non-zeros in a tendon row
      jtcj_max_pairs: bound on a contact's support-pair count, sizes the elliptic-cone JTCJ launch
      ten_wrapadr_site: wrap object starting address for sites
      ten_wrapnum_site: number of site wrap objects per tendon
      wrap_jnt_adr: addresses for joint tendon wrap object
      wrap_site_adr: addresses for site tendon wrap object
      wrap_site_pair_adr: first address for site wrap pair
      wrap_geom_adr: addresses for geom tendon wrap object
      wrap_pulley_scale: pulley scaling                        (nwrap,)
      actuator_trntype_body_adr: addresses for actuators
                                 with body transmission
      sensor_pos_adr: addresses for position sensors
      sensor_limitpos_adr: address for limit position sensors
      sensor_vel_adr: addresses for velocity sensors
                      (excluding limit velocity sensors)
      sensor_limitvel_adr: address for limit velocity sensors
      sensor_acc_adr: addresses for acceleration sensors
      sensor_rangefinder_adr: addresses for rangefinder sensors
      rangefinder_sensor_adr: map sensor id to rangefinder id
                      (excluding touch sensors)
                      (excluding limit force sensors)
      sensor_collision_start_adr: address for sensor's first
                                  item in collision
      collision_sensor_adr: map sensor id to collision id      (nsensor,)
      sensor_touch_adr: addresses for touch sensors
      sensor_limitfrc_adr: address for limit force sensors
      sensor_e_potential: evaluate energy_pos
      sensor_e_kinetic: evaluate energy_vel
      sensor_tendonactfrc_adr: address for tendonactfrc sensor
      sensor_subtree_vel: evaluate subtree_vel
      sensor_contact_adr: addresses for contact sensors        (nsensorcontact,)
      sensor_adr_to_contact_adr: map sensor adr to contact adr (nsensor,)
      sensor_rne_postconstraint: evaluate rne_postconstraint
      sensor_rangefinder_bodyid: bodyid for rangefinder        (nrangefinder,)
      taxel_vertadr: tactile sensor vertex address             (nsensortaxel,)
      taxel_sensorid: address for tactile sensors
      M_tiles: tiling configuration
      qLD_updates: tuple of index triples for sparse factorization
      qLD_all_updates: tuple of all levels concatenated
      qLD_level_offsets: tuple of start offsets for each level
      M_fullm_i: sparse mass matrix addressing
      M_fullm_j: sparse mass matrix addressing
      M_elemid: (row, col) -> CSR madr addresses; -1 if not a chain ancestor
      M_hinit_i: row index of each CSR M entry; for densifying M into the dense Newton H (nC,)
      M_fullm_upper_i: upper-triangle row indices for solver h seeding
      M_fullm_upper_j: upper-triangle column indices for solver h seeding
      M_fullm_upper_elemid: source elemid into M_fullm_i/M_fullm_j
      qD_fullm_i: D-structure row indices for RNE derivatives
      qD_fullm_j: D-structure column indices for RNE derivatives
      M_mulm_rowadr: sparse matmul row pointers
      M_mulm_col: sparse matmul column indices
      M_mulm_madr: sparse matmul matrix addresses
      flexelem_geom_pair_filtered: conaffinity-filtered element vs geom pairs (*, 2)
      flexshell_geom_pair_filtered: conaffinity-filtered shell vs geom pairs  (*, 2)
      flexvert_geom_pair_filtered: conaffinity-filtered vertex vs geom pairs  (*, 2)
      flex_elemflexid: maps each element index directly to its flexid         (nflexelem,)
      flex_shellflexid: maps each shell index directly to its flexid          (nflexshelldata,)
      flex_evpairflexid: maps each element-vertex pair directly to its flexid (nflexevpair,)
      flex_vertflexid: maps each vertex index directly to its flexid          (nflexvert,)
      flex_shelladr: maps each flex to its start shell index                  (nflex,)
      geom_active: collision eligibility by world                             (*, ngeom)
    """

    nq: int = 0
    nv: int = 0
    nu: int = 0
    na: int = 0
    nbody: int = 0
    noct: int = 0
    njnt: int = 0
    ntree: int = 0
    nM: int = 0
    nC: int = 0
    nD: int = 0
    ngeom: int = 0
    nsite: int = 0
    ncam: int = 0
    nlight: int = 0
    nflex: int = 0
    nflexvert: int = 0
    nflexedge: int = 0
    nflexelem: int = 0
    nflexelemdata: int = 0
    nflexstiffness: int = 0
    nflexbending: int = 0
    nflexelemedge: int = 0
    nflexshelldata: int = 0
    nflexevpair: int = 0
    nJfe: int = 0
    nmesh: int = 0
    nmeshvert: int = 0
    nmeshnormal: int = 0
    nmeshface: int = 0
    nmeshgraph: int = 0
    nmeshpoly: int = 0
    nmeshpolyvert: int = 0
    nmeshpolymap: int = 0
    nhfield: int = 0
    nhfielddata: int = 0
    nmat: int = 0
    npair: int = 0
    nexclude: int = 0
    neq: int = 0
    ntendon: int = 0
    nJten: int = 0
    nwrap: int = 0
    nsensor: int = 0
    nmocap: int = 0
    nplugin: int = 0
    nJmom: int = 0
    ngravcomp: int = 0
    nuserdata: int = 0
    nsensordata: int = 0
    nhistory: int = 0
    opt: Option = field(default_factory=Option)
    stat: Statistic = field(default_factory=Statistic)
    qpos0: array("*", "nq", float) = None
    qpos_spring: array("*", "nq", float) = None
    body_parentid: array("nbody", int) = None
    body_rootid: array("nbody", int) = None
    body_weldid: array("nbody", int) = None
    body_mocapid: array("nbody", int) = None
    body_jntnum: array("nbody", int) = None
    body_jntadr: array("nbody", int) = None
    body_dofnum: array("nbody", int) = None
    body_dofadr: array("nbody", int) = None
    body_treeid: array("nbody", int) = None
    body_geomnum: array("nbody", int) = None
    body_geomadr: array("nbody", int) = None
    body_pos: array("*", "nbody", ek.vec3) = None
    body_quat: array("*", "nbody", ek.quat) = None
    body_ipos: array("*", "nbody", ek.vec3) = None
    body_iquat: array("*", "nbody", ek.quat) = None
    body_mass: array("*", "nbody", float) = None
    body_subtreemass: array("*", "nbody", float) = None
    body_inertia: array("*", "nbody", ek.vec3) = None
    body_invweight0: array("*", "nbody", ek.vec2) = None
    body_gravcomp: array("*", "nbody", float) = None
    body_contype: array("nbody", int) = None
    body_conaffinity: array("nbody", int) = None
    oct_child: array("noct", vec8i) = None
    oct_aabb: array("noct", 2, ek.vec3) = None
    oct_coeff: array("noct", vec8) = None
    jnt_type: array("njnt", int) = None
    jnt_qposadr: array("njnt", int) = None
    jnt_dofadr: array("njnt", int) = None
    jnt_bodyid: array("njnt", int) = None
    jnt_limited: array("njnt", int) = None
    jnt_actfrclimited: array("njnt", bool) = None
    jnt_actgravcomp: array("njnt", int) = None
    jnt_solref: array("*", "njnt", ek.vec2) = None
    jnt_solimp: array("*", "njnt", vec5) = None
    jnt_pos: array("*", "njnt", ek.vec3) = None
    jnt_axis: array("*", "njnt", ek.vec3) = None
    jnt_stiffness: array("*", "njnt", float) = None
    jnt_stiffnesspoly: array("*", "njnt", ek.vec2) = None
    jnt_range: array("*", "njnt", ek.vec2) = None
    jnt_actfrcrange: array("*", "njnt", ek.vec2) = None
    jnt_margin: array("*", "njnt", float) = None
    dof_bodyid: array("nv", int) = None
    dof_jntid: array("nv", int) = None
    dof_parentid: array("nv", int) = None
    dof_treeid: array("nv", int) = None
    dof_Madr: array("nv", int) = None
    dof_solref: array("*", "nv", ek.vec2) = None
    dof_solimp: array("*", "nv", vec5) = None
    dof_frictionloss: array("*", "nv", float) = None
    dof_armature: array("*", "nv", float) = None
    dof_damping: array("*", "nv", float) = None
    dof_dampingpoly: array("*", "nv", ek.vec2) = None
    dof_invweight0: array("*", "nv", float) = None
    dof_length: array("nv", float) = None
    tree_bodynum: array("ntree", int) = None
    tree_dofadr: array("ntree", int) = None
    tree_dofnum: array("ntree", int) = None
    tree_sleep_policy: array("ntree", int) = None
    geom_type: array("ngeom", int) = None
    geom_contype: array("ngeom", int) = None
    geom_conaffinity: array("ngeom", int) = None
    geom_condim: array("ngeom", int) = None
    geom_bodyid: array("ngeom", int) = None
    geom_dataid: array("*", "ngeom", int) = None
    geom_matid: array("*", "ngeom", int) = None
    geom_group: array("ngeom", int) = None
    geom_priority: array("ngeom", int) = None
    geom_solmix: array("*", "ngeom", float) = None
    geom_solref: array("*", "ngeom", ek.vec2) = None
    geom_solimp: array("*", "ngeom", vec5) = None
    geom_size: array("*", "ngeom", ek.vec3) = None
    geom_aabb: array("*", "ngeom", 2, ek.vec3) = None
    geom_rbound: array("*", "ngeom", float) = None
    geom_pos: array("*", "ngeom", ek.vec3) = None
    geom_quat: array("*", "ngeom", ek.quat) = None
    geom_friction: array("*", "ngeom", ek.vec3) = None
    geom_margin: array("*", "ngeom", float) = None
    geom_gap: array("*", "ngeom", float) = None
    geom_fluid: array("ngeom", 12, float) = None
    geom_rgba: array("*", "ngeom", ek.vec4) = None
    site_type: array("nsite", int) = None
    site_bodyid: array("nsite", int) = None
    site_size: array("nsite", ek.vec3) = None
    site_pos: array("*", "nsite", ek.vec3) = None
    site_quat: array("*", "nsite", ek.quat) = None
    cam_mode: array("ncam", int) = None
    cam_bodyid: array("ncam", int) = None
    cam_targetbodyid: array("ncam", int) = None
    cam_pos: array("*", "ncam", ek.vec3) = None
    cam_quat: array("*", "ncam", ek.quat) = None
    cam_poscom0: array("*", "ncam", ek.vec3) = None
    cam_pos0: array("*", "ncam", ek.vec3) = None
    cam_mat0: array("*", "ncam", ek.mat33) = None
    cam_projection: array("ncam", int) = None
    cam_fovy: array("*", "ncam", float) = None
    cam_resolution: array("ncam", ek.vec2i) = None
    cam_sensorsize: array("ncam", ek.vec2) = None
    cam_intrinsic: array("*", "ncam", ek.vec4) = None
    light_mode: array("nlight", int) = None
    light_bodyid: array("nlight", int) = None
    light_targetbodyid: array("nlight", int) = None
    light_type: array("*", "nlight", int) = None
    light_castshadow: array("*", "nlight", bool) = None
    light_active: array("*", "nlight", bool) = None
    light_pos: array("*", "nlight", ek.vec3) = None
    light_dir: array("*", "nlight", ek.vec3) = None
    light_poscom0: array("*", "nlight", ek.vec3) = None
    light_pos0: array("*", "nlight", ek.vec3) = None
    light_dir0: array("*", "nlight", ek.vec3) = None
    light_attenuation: array("*", "nlight", ek.vec3) = None
    light_cutoff: array("*", "nlight", float) = None
    light_exponent: array("*", "nlight", float) = None
    light_ambient: array("*", "nlight", ek.vec3) = None
    light_diffuse: array("*", "nlight", ek.vec3) = None
    light_specular: array("*", "nlight", ek.vec3) = None
    flex_contype: array("nflex", int) = None
    flex_conaffinity: array("nflex", int) = None
    flex_condim: array("nflex", int) = None
    flex_priority: array("nflex", int) = None
    flex_solmix: array("nflex", float) = None
    flex_solref: array("nflex", ek.vec2) = None
    flex_solimp: array("nflex", vec5) = None
    flex_friction: array("nflex", ek.vec3) = None
    flex_margin: array("nflex", float) = None
    flex_gap: array("nflex", float) = None
    flex_internal: array("nflex", int) = None
    flex_selfcollide: array("nflex", int) = None
    flex_dim: array("nflex", int) = None
    flex_vertadr: array("nflex", int) = None
    flex_vertnum: array("nflex", int) = None
    flex_edgeadr: array("nflex", int) = None
    flex_edgenum: array("nflex", int) = None
    flex_elemadr: array("nflex", int) = None
    flex_elemnum: array("nflex", int) = None
    flex_elemdataadr: array("nflex", int) = None
    flex_stiffnessadr: array("nflex", int) = None
    flex_elemedgeadr: array("nflex", int) = None
    flex_bendingadr: array("nflex", int) = None
    flex_shellnum: array("nflex", int) = None
    flex_shelldataadr: array("nflex", int) = None
    flex_evpairadr: array("nflex", int) = None
    flex_evpairnum: array("nflex", int) = None
    flex_vertbodyid: array("nflexvert", int) = None
    flex_edge: array("nflexedge", ek.vec2i) = None
    flex_edgeflap: array("nflexedge", ek.vec2i) = None
    flex_elem: array("nflexelemdata", int) = None
    flex_elemedge: array("nflexelemedge", int) = None
    flex_shell: array("nflexshelldata", int) = None
    flex_evpair: array("nflexevpair", ek.vec2i) = None
    flex_vert: array("nflexvert", ek.vec3) = None
    flexedge_length0: array("nflexedge", float) = None
    flexedge_invweight0: array("nflexedge", float) = None
    flex_radius: array("nflex", float) = None
    flex_stiffness: array("nflexstiffness", float) = None
    flex_bending: array("nflexbending", float) = None
    flex_damping: array("nflex", float) = None
    flex_centered: array("nflex", bool) = None
    flexedge_J_rownnz: array("nflexedge", int) = None
    flexedge_J_rowadr: array("nflexedge", int) = None
    flexedge_J_colind: array("nJfe", int) = None
    mesh_vertadr: array("nmesh", int) = None
    mesh_vertnum: array("nmesh", int) = None
    mesh_faceadr: array("nmesh", int) = None
    mesh_octadr: array("nmesh", int) = None
    mesh_normaladr: array("nmesh", int) = None
    mesh_normalnum: array("nmesh", int) = None
    mesh_graphadr: array("nmesh", int) = None
    mesh_vert: array("nmeshvert", ek.vec3) = None
    mesh_normal: array("nmeshnormal", ek.vec3) = None
    mesh_face: array("nmeshface", ek.vec3i) = None
    mesh_graph: array("nmeshgraph", int) = None
    mesh_pos: array("nmesh", ek.vec3) = None
    mesh_quat: array("nmesh", ek.quat) = None
    mesh_polynum: array("nmesh", int) = None
    mesh_polyadr: array("nmesh", int) = None
    mesh_polynormal: array("nmeshpoly", ek.vec3) = None
    mesh_polyvertadr: array("nmeshpoly", int) = None
    mesh_polyvertnum: array("nmeshpoly", int) = None
    mesh_polyvert: array("nmeshpolyvert", int) = None
    mesh_polymapadr: array("nmeshvert", int) = None
    mesh_polymapnum: array("nmeshvert", int) = None
    mesh_polymap: array("nmeshpolymap", int) = None
    hfield_size: array("nhfield", ek.vec4) = None
    hfield_nrow: array("nhfield", int) = None
    hfield_ncol: array("nhfield", int) = None
    hfield_adr: array("nhfield", int) = None
    hfield_data: array("nhfielddata", float) = None
    mat_texid: array("*", "nmat", 10, int) = None
    mat_texrepeat: array("*", "nmat", ek.vec2) = None
    mat_emission: array("*", "nmat", float) = None
    mat_specular: array("*", "nmat", float) = None
    mat_shininess: array("*", "nmat", float) = None
    mat_rgba: array("*", "nmat", ek.vec4) = None
    pair_dim: array("npair", int) = None
    pair_geom1: array("npair", int) = None
    pair_geom2: array("npair", int) = None
    pair_solref: array("*", "npair", ek.vec2) = None
    pair_solreffriction: array("*", "npair", ek.vec2) = None
    pair_solimp: array("*", "npair", vec5) = None
    pair_margin: array("*", "npair", float) = None
    pair_gap: array("*", "npair", float) = None
    pair_friction: array("*", "npair", vec5) = None
    exclude_signature: array("nexclude", int) = None
    eq_type: array("neq", int) = None
    eq_obj1id: array("neq", int) = None
    eq_obj2id: array("neq", int) = None
    eq_objtype: array("neq", int) = None
    eq_active0: array("neq", bool) = None
    eq_solref: array("*", "neq", ek.vec2) = None
    eq_solimp: array("*", "neq", vec5) = None
    eq_data: array("*", "neq", vec11) = None
    tendon_adr: array("ntendon", int) = None
    tendon_num: array("ntendon", int) = None
    ten_J_rownnz: array("ntendon", int) = None
    ten_J_rowadr: array("ntendon", int) = None
    ten_J_colind: array("nJten", int) = None
    tendon_limited: array("ntendon", int) = None
    tendon_actfrclimited: array("ntendon", bool) = None
    tendon_solref_lim: array("*", "ntendon", ek.vec2) = None
    tendon_solimp_lim: array("*", "ntendon", vec5) = None
    tendon_solref_fri: array("*", "ntendon", ek.vec2) = None
    tendon_solimp_fri: array("*", "ntendon", vec5) = None
    tendon_range: array("*", "ntendon", ek.vec2) = None
    tendon_actfrcrange: array("*", "ntendon", ek.vec2) = None
    tendon_margin: array("*", "ntendon", float) = None
    tendon_stiffness: array("*", "ntendon", float) = None
    tendon_stiffnesspoly: array("*", "ntendon", ek.vec2) = None
    tendon_damping: array("*", "ntendon", float) = None
    tendon_dampingpoly: array("*", "ntendon", ek.vec2) = None
    tendon_armature: array("*", "ntendon", float) = None
    tendon_frictionloss: array("*", "ntendon", float) = None
    tendon_lengthspring: array("*", "ntendon", ek.vec2) = None
    tendon_length0: array("*", "ntendon", float) = None
    tendon_invweight0: array("*", "ntendon", float) = None
    wrap_type: array("nwrap", int) = None
    wrap_objid: array("nwrap", int) = None
    wrap_prm: array("nwrap", float) = None
    actuator_trntype: array("nu", int) = None
    actuator_dyntype: array("nu", int) = None
    actuator_gaintype: array("nu", int) = None
    actuator_biastype: array("nu", int) = None
    actuator_trnid: array("nu", ek.vec2i) = None
    actuator_actadr: array("nu", int) = None
    actuator_actnum: array("nu", int) = None
    actuator_history: array("nu", ek.vec2i) = None
    actuator_historyadr: array("nu", int) = None
    actuator_delay: array("nu", float) = None
    actuator_ctrllimited: array("nu", bool) = None
    actuator_forcelimited: array("nu", bool) = None
    actuator_actlimited: array("nu", bool) = None
    actuator_dynprm: array("*", "nu", vec10) = None
    actuator_gainprm: array("*", "nu", vec10) = None
    actuator_biasprm: array("*", "nu", vec10) = None
    actuator_actearly: array("nu", bool) = None
    actuator_ctrlrange: array("*", "nu", ek.vec2) = None
    actuator_forcerange: array("*", "nu", ek.vec2) = None
    actuator_actrange: array("*", "nu", ek.vec2) = None
    actuator_gear: array("*", "nu", ek.spatial_vector) = None
    actuator_cranklength: array("*", "nu", float) = None
    actuator_acc0: array("*", "nu", float) = None
    actuator_lengthrange: array("*", "nu", ek.vec2) = None
    sensor_type: array("nsensor", int) = None
    sensor_datatype: array("nsensor", int) = None
    sensor_objtype: array("nsensor", int) = None
    sensor_objid: array("nsensor", int) = None
    sensor_reftype: array("nsensor", int) = None
    sensor_refid: array("nsensor", int) = None
    sensor_intprm: array("nsensor", 3, int) = None
    sensor_dim: array("nsensor", int) = None
    sensor_adr: array("nsensor", int) = None
    sensor_cutoff: array("nsensor", float) = None
    sensor_history: array("nsensor", ek.vec2i) = None
    sensor_historyadr: array("nsensor", int) = None
    sensor_delay: array("nsensor", float) = None
    sensor_interval: array("nsensor", ek.vec2) = None
    plugin: array("nplugin", int) = None
    plugin_attr: array("nplugin", vec128) = None
    M_rownnz: array("nv", int) = None
    M_rowadr: array("nv", int) = None
    M_colind: array("nC", int) = None
    mapM2M: array("nC", int) = None
    D_rownnz: array("nv", int) = None
    D_rowadr: array("nv", int) = None
    D_diag: array("nv", int) = None
    D_colind: array("nD", int) = None
    mapM2D: array("nD", int) = None
    mapD2M: array("nC", int) = None
    callback: Callback = field(default_factory=Callback)
    nbranch: int = 0
    nv_pad: int = 0
    nacttrnbody: int = 0
    nsensorcollision: int = 0
    nsensortaxel: int = 0
    nsensorcontact: int = 0
    nrangefinder: int = 0
    nmaxcondim: int = 0
    nmaxpyramid: int = 0
    nmaxpolygon: int = 0
    nmaxmeshdeg: int = 0
    is_sparse: bool = False
    qLD_has_dense: bool = False
    qLD_has_simple: bool = False
    qLD_has_sparse: bool = False
    qLD_block_total: int = 0
    qLD_block_adr: ek.array[ek.int32] = None
    qLD_dof_dense: ek.array[ek.int32] = None
    qLD_dof_simple: ek.array[ek.int32] = None
    qLD_simple_dofs: ek.array[ek.int32] = None
    has_fluid: bool = False
    has_sdf_geom: bool = False
    has_flex_selfcollide: bool = False
    max_flex_dim: int = 0
    block_dim: BlockDim = field(default_factory=BlockDim)
    body_tree: tuple[ek.array[ek.int32], ...] = field(default_factory=tuple)
    body_branches: ek.array[ek.int32] = None
    body_branch_start: ek.array[ek.int32] = None
    mocap_bodyid: array("nmocap", int) = None
    body_fluid_ellipsoid: array("nbody", bool) = None
    jnt_limited_slide_hinge_adr: ek.array[ek.int32] = None
    jnt_limited_ball_adr: ek.array[ek.int32] = None
    body_isdofancestor: array("nbody", "nv_pad", int) = None
    dof_tri_row: ek.array[ek.int32] = None
    dof_tri_col: ek.array[ek.int32] = None
    nxn_geom_pair: ek.array[ek.vec2i] = None
    nxn_geom_pair_filtered: ek.array[ek.vec2i] = None
    nxn_pairid: ek.array[ek.vec2i] = None
    nxn_pairid_filtered: ek.array[ek.vec2i] = None
    geom_pair_type_count: tuple[int, ...] = field(default_factory=tuple)
    geom_plugin_index: array("ngeom", int) = None
    eq_connect_adr: ek.array[ek.int32] = None
    eq_wld_adr: ek.array[ek.int32] = None
    eq_jnt_adr: ek.array[ek.int32] = None
    eq_ten_adr: ek.array[ek.int32] = None
    eq_flex_adr: ek.array[ek.int32] = None
    tendon_jnt_adr: ek.array[ek.int32] = None
    tendon_site_pair_adr: ek.array[ek.int32] = None
    tendon_geom_adr: ek.array[ek.int32] = None
    tendon_limited_adr: ek.array[ek.int32] = None
    max_ten_J_rownnz: int = 0
    jtcj_max_pairs: int = 0
    ten_wrapadr_site: ek.array[ek.int32] = None
    ten_wrapnum_site: ek.array[ek.int32] = None
    wrap_jnt_adr: ek.array[ek.int32] = None
    wrap_site_adr: ek.array[ek.int32] = None
    wrap_site_pair_adr: ek.array[ek.int32] = None
    wrap_geom_adr: ek.array[ek.int32] = None
    wrap_pulley_scale: array("nwrap", float) = None
    actuator_trntype_body_adr: ek.array[ek.int32] = None
    sensor_pos_adr: ek.array[ek.int32] = None
    sensor_limitpos_adr: ek.array[ek.int32] = None
    sensor_vel_adr: ek.array[ek.int32] = None
    sensor_limitvel_adr: ek.array[ek.int32] = None
    sensor_acc_adr: ek.array[ek.int32] = None
    sensor_rangefinder_adr: ek.array[ek.int32] = None
    rangefinder_sensor_adr: ek.array[ek.int32] = None
    sensor_collision_start_adr: ek.array[ek.int32] = None
    collision_sensor_adr: array("nsensor", int) = None
    sensor_touch_adr: ek.array[ek.int32] = None
    sensor_limitfrc_adr: ek.array[ek.int32] = None
    sensor_e_potential: bool = False
    sensor_e_kinetic: bool = False
    sensor_tendonactfrc_adr: ek.array[ek.int32] = None
    sensor_subtree_vel: bool = False
    sensor_contact_adr: array("nsensorcontact", int) = None
    sensor_adr_to_contact_adr: array("nsensor", int) = None
    sensor_rne_postconstraint: bool = False
    sensor_rangefinder_bodyid: array("nrangefinder", int) = None
    taxel_vertadr: array("nsensortaxel", int) = None
    taxel_sensorid: ek.array[ek.int32] = None
    M_tiles: tuple[TileSet, ...] = field(default_factory=tuple)
    qLD_updates: tuple[ek.array[ek.vec3i], ...] = field(default_factory=tuple)
    qLD_all_updates: ek.array[ek.vec3i] = None
    qLD_level_offsets: ek.array[ek.int32] = None
    M_fullm_i: ek.array[ek.int32] = None
    M_fullm_j: ek.array[ek.int32] = None
    M_elemid: ek.array2d[ek.int32] = None
    M_hinit_i: ek.array[ek.int32] = None
    M_fullm_upper_i: ek.array[ek.int32] = None
    M_fullm_upper_j: ek.array[ek.int32] = None
    M_fullm_upper_elemid: ek.array[ek.int32] = None
    qD_fullm_i: ek.array[ek.int32] = None
    qD_fullm_j: ek.array[ek.int32] = None
    M_mulm_rowadr: ek.array[ek.int32] = None
    M_mulm_col: ek.array[ek.int32] = None
    M_mulm_madr: ek.array[ek.int32] = None
    flexelem_geom_pair_filtered: ek.array[ek.vec2i] = None
    flexshell_geom_pair_filtered: ek.array[ek.vec2i] = None
    flexvert_geom_pair_filtered: ek.array[ek.vec2i] = None
    flex_elemflexid: array("nflexelem", int) = None
    flex_shellflexid: array("nflexshelldata", int) = None
    flex_evpairflexid: array("nflexevpair", int) = None
    flex_vertflexid: array("nflexvert", int) = None
    flex_shelladr: array("nflex", int) = None
    # Collision eligibility by world, broadcast from one all-true row for ordinary models.
    geom_active: array("*", "ngeom", bool) = None


@dataclass
class Data:
    """Dynamic state that updates each step.

    Attributes:
      solver_niter: number of solver iterations                   (nworld,)
      ne: number of equality constraints                          (nworld,)
      nf: number of friction constraints                          (nworld,)
      nl: number of limit constraints                             (nworld,)
      nefc: number of constraints                                 (nworld,)
      nisland: number of constraint islands                       (nworld,)
      nidof: total DOFs in islands                                (nworld,)
      ntree_awake: number of awake trees                          (nworld,)
      nbody_awake: number of awake bodies                         (nworld,)
      nv_awake: number of awake dofs                              (nworld,)
      time: simulation time                                       (nworld,)
      energy: potential, kinetic energy                           (nworld, 2)
      qpos: position                                              (nworld, nq)
      qvel: velocity                                              (nworld, nv)
      act: actuator activation                                    (nworld, na)
      history: history buffer for delays                          (nworld, nhistory)
      qacc_warmstart: acceleration used for warmstart             (nworld, nv)
      ctrl: control                                               (nworld, nu)
      qfrc_applied: applied generalized force                     (nworld, nv)
      xfrc_applied: applied Cartesian force/torque                (nworld, nbody, 6)
      eq_active: enable/disable constraints                       (nworld, neq)
      mocap_pos: position of mocap bodies                         (nworld, nmocap, 3)
      mocap_quat: orientation of mocap bodies                     (nworld, nmocap, 4)
      qacc: acceleration                                          (nworld, nv)
      act_dot: time-derivative of actuator activation             (nworld, na)
      userdata: custom user data                                  (nworld, nuserdata)
      sensordata: sensor data array                               (nworld, nsensordata,)
      tree_asleep: tree asleep counter; >=0: asleep cycle         (nworld, ntree)
      xpos: Cartesian position of body frame                      (nworld, nbody, 3)
      xquat: Cartesian orientation of body frame                  (nworld, nbody, 4)
      xmat: Cartesian orientation of body frame                   (nworld, nbody, 3, 3)
      xipos: Cartesian position of body com                       (nworld, nbody, 3)
      ximat: Cartesian orientation of body inertia                (nworld, nbody, 3, 3)
      xanchor: Cartesian position of joint anchor                 (nworld, njnt, 3)
      xaxis: Cartesian joint axis                                 (nworld, njnt, 3)
      geom_xpos: Cartesian geom position                          (nworld, ngeom, 3)
      geom_xmat: Cartesian geom orientation                       (nworld, ngeom, 3, 3)
      site_xpos: Cartesian site position                          (nworld, nsite, 3)
      site_xmat: Cartesian site orientation                       (nworld, nsite, 3, 3)
      cam_xpos: Cartesian camera position                         (nworld, ncam, 3)
      cam_xmat: Cartesian camera orientation                      (nworld, ncam, 3, 3)
      light_xpos: Cartesian light position                        (nworld, nlight, 3)
      light_xdir: Cartesian light direction                       (nworld, nlight, 3)
      subtree_com: center of mass of each subtree                 (nworld, nbody, 3)
      cdof: com-based motion axis of each dof (rot:lin)           (nworld, nv, 6)
      cinert: com-based body inertia and mass                     (nworld, nbody, 10)
      flexvert_xpos: cartesian flex vertex positions              (nworld, nflexvert, 3)
      flexedge_J: edge length Jacobian                            (nworld, nJfe)
      flexedge_length: flex edge lengths                          (nworld, nflexedge)
      ten_wrapadr: start address of tendon's path                 (nworld, ntendon)
      ten_wrapnum: number of wrap points in path                  (nworld, ntendon)
      ten_J: tendon Jacobian                                      (nworld, nJten)
      ten_length: tendon lengths                                  (nworld, ntendon)
      wrap_obj: geomid; -1: site; -2: pulley                      (nworld, nwrap, 2)
      wrap_xpos: Cartesian 3D points in all paths                 (nworld, nwrap, 6)
      actuator_length: actuator lengths                           (nworld, nu)
      moment_rownnz: number of non-zeros in actuator_moment row   (nworld, nu)
      moment_rowadr: row start address in actuator_moment         (nworld, nu)
      moment_colind: column indices in sparse actuator_moment     (nworld, nJmom)
      actuator_moment: actuator moments                           (nworld, nJmom)
      crb: com-based composite inertia and mass                   (nworld, nbody, 10)
      M: total inertia                                            (nworld, nv_pad, nv_pad) if dense
                                                                  (nworld, nC) CSR packed mass entries
      qLD: packed block/CSR factorization                         (nworld, qLD_block_total+nC)
      qLDiagInv: 1/diag(D)                                        (nworld, nv)
      tree_awake: is tree awake; 0: asleep; 1: awake              (nworld, ntree)
      body_awake: body sleep state (SleepState)                   (nworld, nbody)
      body_awake_ind: indices of awake/static bodies              (nworld, nbody)
      dof_awake_ind: indices of awake dofs                        (nworld, nv)
      flexedge_velocity: flex edge velocities                     (nworld, nflexedge)
      ten_velocity: tendon velocities                             (nworld, ntendon)
      actuator_velocity: actuator velocities                      (nworld, nu)
      cvel: com-based velocity (rot:lin)                          (nworld, nbody, 6)
      cdof_dot: time-derivative of cdof (rot:lin)                 (nworld, nv, 6)
      qfrc_bias: C(qpos,qvel)                                     (nworld, nv)
      qfrc_spring: passive spring force                           (nworld, nv)
      qfrc_damper: passive damper force                           (nworld, nv)
      qfrc_gravcomp: passive gravity compensation force           (nworld, nv)
      qfrc_fluid: passive fluid force                             (nworld, nv)
      qfrc_passive: total passive force                           (nworld, nv)
      subtree_linvel: linear velocity of subtree com              (nworld, nbody, 3)
      subtree_angmom: angular momentum about subtree com          (nworld, nbody, 3)
      qLU: sparse LU factorization of (M - dt*qDeriv)             (nworld, nD)
      actuator_force: actuator force in actuation space           (nworld, nu)
      qfrc_actuator: actuator force                               (nworld, nv)
      qfrc_smooth: net unconstrained force                        (nworld, nv)
      qacc_smooth: unconstrained acceleration                     (nworld, nv)
      qfrc_constraint: constraint force                           (nworld, nv)
      qfrc_inverse: net external force; should equal:             (nworld, nv)
                    qfrc_applied + J.T @ xfrc_applied
                    + qfrc_actuator
      cacc: com-based acceleration                                (nworld, nbody, 6)
      cfrc_int: com-based interaction force with parent           (nworld, nbody, 6)
      cfrc_ext: com-based external force on body                  (nworld, nbody, 6)
      contact: contact data
      efc: constraint data
      tree_island: island ID per tree (-1 if unconstrained)       (nworld, ntree)
      dof_island: island ID per DOF (-1 if unconstrained)         (nworld, nv)
      island_dofadr: island start address in dof vector           (nworld, ntree)
      island_idofadr: island start address in idof vector          (nworld, ntree)
      island_nv: DOFs per island                                  (nworld, ntree)
      island_nefc: constraints per island                         (nworld, ntree)
      island_ne: equality constraints per island                  (nworld, ntree)
      island_nf: friction constraints per island                  (nworld, ntree)
      island_efcadr: island start address in efc vector           (nworld, ntree)
      map_dof2idof: global DOF -> island-local DOF                (nworld, nv)
      map_idof2dof: island-local DOF -> global DOF                (nworld, nv)
      map_efc2iefc: global EFC -> island-local EFC                (nworld, njmax)
      map_iefc2efc: island-local EFC -> global EFC                (nworld, njmax)
      dof_islandid: island ID per island-DOF                      (nworld, nv)
      efc_islandid: island ID per island-EFC                      (nworld, njmax)
      iqacc: island-local qacc                                    (nworld, nv)
      iqacc_smooth: island-local qacc_smooth                      (nworld, nv)
      iqfrc_smooth: island-local qfrc_smooth                      (nworld, nv)
      iqfrc_constraint: island-local qfrc_constraint              (nworld, nv)

      warp only fields:
      nworld: number of worlds
      naconmax: maximum number of contacts (shared across all worlds)
      naccdmax: maximum number of contacts for CCD (all worlds)
      njmax: maximum number of constraints per world
      njmax_pad: njmax rounded up to the nearest multiple of TILE_SIZE_JTDAJ
      njmax_nnz: number of non-zeros in constraint Jacobian
      nacon: number of detected contacts (across all worlds)      (1,)
      ncollision: collision count from broadphase                 (1,)
      flex_aabb_min: dynamic flex object bounding box min         (nworld, nflex, 3)
      flex_aabb_max: dynamic flex object bounding box max         (nworld, nflex, 3)
    """

    solver_niter: array("nworld", int) = None
    ne: array("nworld", int) = None
    nf: array("nworld", int) = None
    nl: array("nworld", int) = None
    nefc: array("nworld", int) = None
    nisland: array("nworld", int) = None
    nidof: array("nworld", int) = None
    ntree_awake: array("nworld", int) = None
    nbody_awake: array("nworld", int) = None
    nv_awake: array("nworld", int) = None
    time: array("nworld", float) = None
    energy: array("nworld", ek.vec2) = None
    qpos: array("nworld", "nq", float) = None
    qvel: array("nworld", "nv", float) = None
    act: array("nworld", "na", float) = None
    history: array("nworld", "nhistory", float) = None
    qacc_warmstart: array("nworld", "nv", float) = None
    ctrl: array("nworld", "nu", float) = None
    qfrc_applied: array("nworld", "nv", float) = None
    xfrc_applied: array("nworld", "nbody", ek.spatial_vector) = None
    eq_active: array("nworld", "neq", bool) = None
    mocap_pos: array("nworld", "nmocap", ek.vec3) = None
    mocap_quat: array("nworld", "nmocap", ek.quat) = None
    qacc: array("nworld", "nv", float) = None
    act_dot: array("nworld", "na", float) = None
    userdata: array("nworld", "nuserdata", float) = None
    sensordata: array("nworld", "nsensordata", float) = None
    tree_asleep: array("nworld", "ntree", int) = None
    xpos: array("nworld", "nbody", ek.vec3) = None
    xquat: array("nworld", "nbody", ek.quat) = None
    xmat: array("nworld", "nbody", ek.mat33) = None
    xipos: array("nworld", "nbody", ek.vec3) = None
    ximat: array("nworld", "nbody", ek.mat33) = None
    xanchor: array("nworld", "njnt", ek.vec3) = None
    xaxis: array("nworld", "njnt", ek.vec3) = None
    geom_xpos: array("nworld", "ngeom", ek.vec3) = None
    geom_xmat: array("nworld", "ngeom", ek.mat33) = None
    site_xpos: array("nworld", "nsite", ek.vec3) = None
    site_xmat: array("nworld", "nsite", ek.mat33) = None
    cam_xpos: array("nworld", "ncam", ek.vec3) = None
    cam_xmat: array("nworld", "ncam", ek.mat33) = None
    light_xpos: array("nworld", "nlight", ek.vec3) = None
    light_xdir: array("nworld", "nlight", ek.vec3) = None
    subtree_com: array("nworld", "nbody", ek.vec3) = None
    cdof: array("nworld", "nv", ek.spatial_vector) = None
    cinert: array("nworld", "nbody", vec10) = None
    flexvert_xpos: array("nworld", "nflexvert", ek.vec3) = None
    flexedge_J: array("nworld", "nJfe", float) = None
    flexedge_length: array("nworld", "nflexedge", float) = None
    ten_wrapadr: array("nworld", "ntendon", int) = None
    ten_wrapnum: array("nworld", "ntendon", int) = None
    ten_J: array("nworld", "nJten", float) = None
    ten_length: array("nworld", "ntendon", float) = None
    wrap_obj: array("nworld", "nwrap", ek.vec2i) = None
    wrap_xpos: array("nworld", "nwrap", ek.spatial_vector) = None
    actuator_length: array("nworld", "nu", float) = None
    moment_rownnz: array("nworld", "nu", int) = None
    moment_rowadr: array("nworld", "nu", int) = None
    moment_colind: array("nworld", "nJmom", int) = None
    actuator_moment: array("nworld", "nJmom", float) = None
    crb: array("nworld", "nbody", vec10) = None
    M: ek.array2d[ek.float32] = None
    qLD: ek.array2d[ek.float32] = None
    qLDiagInv: array("nworld", "nv", float) = None
    tree_awake: array("nworld", "ntree", int) = None
    body_awake: array("nworld", "nbody", int) = None
    body_awake_ind: array("nworld", "nbody", int) = None
    dof_awake_ind: array("nworld", "nv", int) = None
    flexedge_velocity: array("nworld", "nflexedge", float) = None
    ten_velocity: array("nworld", "ntendon", float) = None
    actuator_velocity: array("nworld", "nu", float) = None
    cvel: array("nworld", "nbody", ek.spatial_vector) = None
    cdof_dot: array("nworld", "nv", ek.spatial_vector) = None
    qfrc_bias: array("nworld", "nv", float) = None
    qfrc_spring: array("nworld", "nv", float) = None
    qfrc_damper: array("nworld", "nv", float) = None
    qfrc_gravcomp: array("nworld", "nv", float) = None
    qfrc_fluid: array("nworld", "nv", float) = None
    qfrc_passive: array("nworld", "nv", float) = None
    subtree_linvel: array("nworld", "nbody", ek.vec3) = None
    subtree_angmom: array("nworld", "nbody", ek.vec3) = None
    qLU: array("nworld", "nD", float) = None
    actuator_force: array("nworld", "nu", float) = None
    qfrc_actuator: array("nworld", "nv", float) = None
    qfrc_smooth: array("nworld", "nv", float) = None
    qacc_smooth: array("nworld", "nv", float) = None
    qfrc_constraint: array("nworld", "nv", float) = None
    qfrc_inverse: array("nworld", "nv", float) = None
    cacc: array("nworld", "nbody", ek.spatial_vector) = None
    cfrc_int: array("nworld", "nbody", ek.spatial_vector) = None
    cfrc_ext: array("nworld", "nbody", ek.spatial_vector) = None
    contact: Contact = None
    efc: Constraint = None
    tree_island: array("nworld", "ntree", int) = None
    dof_island: array("nworld", "nv", int) = None
    island_dofadr: array("nworld", "ntree", int) = None
    island_idofadr: array("nworld", "ntree", int) = None
    island_nv: array("nworld", "ntree", int) = None
    island_nefc: array("nworld", "ntree", int) = None
    island_ne: array("nworld", "ntree", int) = None
    island_nf: array("nworld", "ntree", int) = None
    island_efcadr: array("nworld", "ntree", int) = None
    map_dof2idof: array("nworld", "nv", int) = None
    map_idof2dof: array("nworld", "nv", int) = None
    map_efc2iefc: array("nworld", "njmax", int) = None
    map_iefc2efc: array("nworld", "njmax", int) = None
    dof_islandid: array("nworld", "nv", int) = None
    efc_islandid: array("nworld", "njmax", int) = None
    iqacc: ek.array2d[ek.float32] = None
    iqacc_smooth: ek.array2d[ek.float32] = None
    iqfrc_smooth: ek.array2d[ek.float32] = None
    iqfrc_constraint: ek.array2d[ek.float32] = None
    nworld: int = 0
    naconmax: int = 0
    naccdmax: int = 0
    njmax: int = 0
    njmax_pad: int = 0
    njmax_nnz: int = 0
    nacon: array(1, int) = None
    ncollision: array(1, int) = None
    flex_aabb_min: array("nworld", "nflex", ek.vec3) = None
    flex_aabb_max: array("nworld", "nflex", ek.vec3) = None

    def __setattr__(self, name: str, value: object) -> None:
        # Keep the allocated field storage when a caller replaces a state array.
        # Ektro's MUSA allocator can recycle a detached array while another Data
        # instance is being created; copying into the existing field preserves
        # the Data storage contract used by the reference tests.
        current = self.__dict__.get(name)
        if (
            isinstance(current, ek.EkArray)
            and isinstance(value, ek.EkArray)
            and current.shape == value.shape
            and current.dtype == value.dtype
        ):
            current.assign(value)
            return
        object.__setattr__(self, name, value)


@dataclass
class InverseContext:
    """Workspace arrays for inverse dynamics."""

    Jaref: ek.array2d[ek.float32]
    search_dot: ek.array[ek.float32]
    done: ek.array[bool]
    changed_efc_ids: ek.array2d[ek.int32]
    changed_efc_count: ek.array[ek.int32]


@dataclass
class IslandSolverContext:
    """Workspace arrays for the island constraint solver."""

    Jaref: ek.array2d[ek.float32]
    jv: ek.array2d[ek.float32]
    search: ek.array2d[ek.float32]
    mv: ek.array2d[ek.float32]
    grad: ek.array2d[ek.float32]
    Mgrad: ek.array2d[ek.float32]
    prev_grad: ek.array2d[ek.float32]
    prev_Mgrad: ek.array2d[ek.float32]
    h: ek.array3d[ek.float32]
    cost: ek.array2d[ek.float32]
    prev_cost: ek.array2d[ek.float32]
    gauss: ek.array2d[ek.float32]
    search_dot: ek.array2d[ek.float32]
    grad_dot: ek.array2d[ek.float32]
    done: ek.array2d[bool]
    solver_niter: ek.array2d[ek.int32]
    beta: ek.array2d[ek.float32]
    beta_den: ek.array2d[ek.float32]
    alpha: ek.array2d[ek.float32]
    Ma: ek.array2d[ek.float32]


@dataclass
class SolverContext:
    """Workspace arrays for the dense constraint solver."""

    Jaref: ek.array2d[ek.float32]
    search_dot: ek.array[ek.float32]
    done: ek.array[bool]
    grad: ek.array2d[ek.float32]
    grad_dot: ek.array[ek.float32]
    Mgrad: ek.array2d[ek.float32]
    search: ek.array2d[ek.float32]
    mv: ek.array2d[ek.float32]
    jv: ek.array2d[ek.float32]
    quad: ek.array2d[ek.vec3]
    alpha: ek.array[ek.float32]
    improvement: ek.array[ek.float32]
    prev_grad: ek.array2d[ek.float32]
    prev_Mgrad: ek.array2d[ek.float32]
    beta: ek.array[ek.float32]
    beta_den: ek.array[ek.float32]
    h: ek.array3d[ek.float32]
    hfactor: ek.array3d[ek.float32]
    changed_efc_ids: ek.array2d[ek.int32]
    changed_efc_count: ek.array[ek.int32]


@dataclass
class Contact:
    """Minimal formal contact contract.

    Attributes:
      dist: contact distances.
      pos: contact positions.
      frame: contact frames.
      includemargin: contact inclusion margins.
      friction: contact friction parameters.
      solref: contact solver reference.
      solreffriction: contact friction solver reference.
      solimp: contact solver impedance.
      dim: contact dimensionality.
      geom: contact geom pairs.
      flex: contact flex pairs.
      elem: contact element pairs.
      vert: contact vertex pairs.
      efc_address: contact constraint addresses.
      worldid: contact world ids.
      type: contact type flags.
      geomcollisionid: per-geom collision contact id.
    """

    dist: array("naconmax", float) = None
    pos: array("naconmax", ek.vec3) = None
    frame: array("naconmax", ek.mat33) = None
    includemargin: array("naconmax", float) = None
    friction: array("naconmax", vec5) = None
    solref: array("naconmax", ek.vec2) = None
    solreffriction: array("naconmax", ek.vec2) = None
    solimp: array("naconmax", vec5) = None
    dim: array("naconmax", int) = None
    geom: array("naconmax", ek.vec2i) = None
    flex: array("naconmax", ek.vec2i) = None
    elem: array("naconmax", ek.vec2i) = None
    vert: array("naconmax", ek.vec2i) = None
    efc_address: array("naconmax", "nmaxpyramid", int) = None
    worldid: array("naconmax", int) = None
    type: array("naconmax", int) = None
    geomcollisionid: array("naconmax", int) = None


@dataclass
class Constraint:
    """Minimal formal constraint contract.

    Attributes:
      type: constraint type array.
      id: constraint object id array.
      J_rownnz: constraint Jacobian row non-zero counts.
      J_rowadr: constraint Jacobian row addresses.
      J_colind: constraint Jacobian column indices.
      J: constraint Jacobian values.
      pos: constraint position.
      margin: constraint margin.
      D: constraint mass.
      vel: constraint velocity.
      aref: reference pseudo-acceleration.
      frictionloss: friction loss.
      force: constraint force.
      state: constraint state.
      island: constraint island id.
      Ma: mass matrix times acceleration.
      Jqvel: constraint velocity projection.
      itype: island constraint type.
      iid: island constraint id.
      iJ_rownnz: island Jacobian row non-zero counts.
      iJ_rowadr: island Jacobian row addresses.
      iJ_colind: island Jacobian column indices.
      iJ: island Jacobian values.
      iD: island constraint mass.
      iaref: island reference pseudo-acceleration.
      ifrictionloss: island friction loss.
      iforce: island constraint force.
      istate: island constraint state.
    """

    type: array("nworld", "njmax", int) = None
    id: array("nworld", "njmax", int) = None
    J_rownnz: array("nworld", "njmax", int) = None
    J_rowadr: array("nworld", "njmax", int) = None
    J_colind: ek.array3d[ek.int32] = None
    J: ek.array3d[ek.float32] = None
    pos: array("nworld", "njmax", float) = None
    margin: array("nworld", "njmax", float) = None
    D: array("nworld", "njmax_pad", float) = None
    vel: array("nworld", "njmax", float) = None
    aref: array("nworld", "njmax", float) = None
    frictionloss: array("nworld", "njmax", float) = None
    force: array("nworld", "njmax", float) = None
    state: array("nworld", "njmax_pad", int) = None
    island: array("nworld", "njmax", int) = None
    Ma: array("nworld", "nv", float) = None
    Jqvel: array("nworld", "njmax", float) = None
    itype: array("nworld", "njmax", int) = None
    iid: array("nworld", "njmax", int) = None
    iJ_rownnz: array("nworld", "njmax", int) = None
    iJ_rowadr: array("nworld", "njmax", int) = None
    iJ_colind: ek.array3d[ek.int32] = None
    iJ: ek.array3d[ek.float32] = None
    iD: array("nworld", "njmax_pad", float) = None
    iaref: array("nworld", "njmax", float) = None
    ifrictionloss: array("nworld", "njmax", float) = None
    iforce: array("nworld", "njmax", float) = None
    istate: array("nworld", "njmax_pad", int) = None


def _flatten_key(value: Any) -> tuple[Any, ...]:
    if isinstance(value, (list, tuple)):
        result: tuple[Any, ...] = ()
        for item in value:
            result += _flatten_key(item)
        return result
    return (value,)


def _array_key(value: Any) -> tuple[Any, ...] | str:
    if hasattr(value, "shape"):
        shape = getattr(value, "shape", ())
        try:
            shape_key = tuple(int(dim) for dim in shape)
        except TypeError:
            shape_key = (repr(shape),)
        return (
            type(value).__qualname__,
            id(value),
            shape_key,
            repr(getattr(value, "dtype", None)),
            str(getattr(value, "device", None)),
        )
    if isinstance(value, (list, tuple)):
        return _flatten_key(value)
    return (type(value).__qualname__, id(value), repr(value))


def _tile_set_array_key(value: Any) -> tuple[Any, ...] | str:
    """Build the value key required by TileSet's host metadata equality contract."""

    if hasattr(value, "shape"):
        shape = getattr(value, "shape", ())
        try:
            shape_key = tuple(int(dim) for dim in shape)
        except TypeError:
            shape_key = (repr(shape),)
        return (
            type(value).__qualname__,
            shape_key,
            repr(getattr(value, "dtype", None)),
            str(getattr(value, "device", None)),
            _flatten_key(value.to_list()),
        )
    if isinstance(value, (list, tuple)):
        return _flatten_key(value)
    return (type(value).__qualname__, repr(value))


def _materialize_dataclass_annotations(*dataclass_types: type) -> None:
    for dataclass_type in dataclass_types:
        annotations = get_type_hints(dataclass_type)
        dataclass_type.__annotations__ = annotations
        for dataclass_field in fields(dataclass_type):
            dataclass_field.type = annotations[dataclass_field.name]


_materialize_dataclass_annotations(
    BlockDim,
    Callback,
    TileSet,
    Statistic,
    Option,
    StaticModelMetadata,
    Model,
    Data,
    Contact,
    Constraint,
    RenderContext,
    InverseContext,
    IslandSolverContext,
    SolverContext,
)
