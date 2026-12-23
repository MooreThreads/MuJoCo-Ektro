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

"""Public API for MuJoCo Ektro."""

from importlib import metadata

try:
  __version__ = metadata.version("mujoco_ektro")
except metadata.PackageNotFoundError:
  __version__ = "unknown"

# isort: off
from mujoco_ektro._src.forward import step as step
from mujoco_ektro._src.types import Model as Model
from mujoco_ektro._src.types import Data as Data
# isort: on


from mujoco_ektro._src.bvh import refit_bvh as refit_bvh
from mujoco_ektro._src.collision_driver import collision as collision
from mujoco_ektro._src.collision_driver import nxn_broadphase as nxn_broadphase
from mujoco_ektro._src.collision_driver import sap_broadphase as sap_broadphase
from mujoco_ektro._src.collision_primitive import primitive_narrowphase as primitive_narrowphase
from mujoco_ektro._src.collision_sdf import sdf_narrowphase as sdf_narrowphase
from mujoco_ektro._src.constraint import make_constraint as make_constraint
from mujoco_ektro._src.derivative import deriv_smooth_vel as deriv_smooth_vel
from mujoco_ektro._src.forward import euler as euler
from mujoco_ektro._src.forward import forward as forward
from mujoco_ektro._src.forward import fwd_acceleration as fwd_acceleration
from mujoco_ektro._src.forward import fwd_actuation as fwd_actuation
from mujoco_ektro._src.forward import fwd_position as fwd_position
from mujoco_ektro._src.forward import fwd_velocity as fwd_velocity
from mujoco_ektro._src.forward import implicit as implicit
from mujoco_ektro._src.forward import rungekutta4 as rungekutta4
from mujoco_ektro._src.forward import step1 as step1
from mujoco_ektro._src.forward import step2 as step2
from mujoco_ektro._src.history import init_ctrl_history as init_ctrl_history
from mujoco_ektro._src.history import init_sensor_history as init_sensor_history
from mujoco_ektro._src.history import read_ctrl as read_ctrl
from mujoco_ektro._src.history import read_sensor as read_sensor
from mujoco_ektro._src.inverse import inverse as inverse
from mujoco_ektro._src.io import create_render_context as create_render_context
from mujoco_ektro._src.io import get_data_into as get_data_into
from mujoco_ektro._src.io import make_data as make_data
from mujoco_ektro._src.io import put_data as put_data
from mujoco_ektro._src.io import put_model as put_model
from mujoco_ektro._src.io import reset_data as reset_data
from mujoco_ektro._src.io import set_const as set_const
from mujoco_ektro._src.io import set_const_0 as set_const_0
from mujoco_ektro._src.io import set_const_fixed as set_const_fixed
from mujoco_ektro._src.io import set_length_range as set_length_range
from mujoco_ektro._src.island import island as island
from mujoco_ektro._src.passive import passive as passive
from mujoco_ektro._src.ray import ray as ray
from mujoco_ektro._src.ray import rays as rays
from mujoco_ektro._src.render import render as render
from mujoco_ektro._src.render_util import get_depth as get_depth
from mujoco_ektro._src.render_util import get_rgb as get_rgb
from mujoco_ektro._src.render_util import get_segmentation as get_segmentation
from mujoco_ektro._src.sensor import energy_pos as energy_pos
from mujoco_ektro._src.sensor import energy_vel as energy_vel
from mujoco_ektro._src.sensor import sensor_acc as sensor_acc
from mujoco_ektro._src.sensor import sensor_pos as sensor_pos
from mujoco_ektro._src.sensor import sensor_vel as sensor_vel
from mujoco_ektro._src.smooth import camlight as camlight
from mujoco_ektro._src.smooth import com_pos as com_pos
from mujoco_ektro._src.smooth import com_vel as com_vel
from mujoco_ektro._src.smooth import crb as crb
from mujoco_ektro._src.smooth import factor_m as factor_m
from mujoco_ektro._src.smooth import flex as flex
from mujoco_ektro._src.smooth import kinematics as kinematics
from mujoco_ektro._src.smooth import rne as rne
from mujoco_ektro._src.smooth import rne_postconstraint as rne_postconstraint
from mujoco_ektro._src.smooth import solve_m as solve_m
from mujoco_ektro._src.smooth import subtree_vel as subtree_vel
from mujoco_ektro._src.smooth import tendon as tendon
from mujoco_ektro._src.smooth import transmission as transmission
from mujoco_ektro._src.solver import solve as solve
from mujoco_ektro._src.support import contact_force as contact_force
from mujoco_ektro._src.support import get_state as get_state
from mujoco_ektro._src.support import jac as jac
from mujoco_ektro._src.support import mul_m as mul_m
from mujoco_ektro._src.support import set_state as set_state
from mujoco_ektro._src.support import xfrc_accumulate as xfrc_accumulate
from mujoco_ektro._src.types import BiasType as BiasType
from mujoco_ektro._src.types import BroadphaseFilter as BroadphaseFilter
from mujoco_ektro._src.types import BroadphaseType as BroadphaseType
from mujoco_ektro._src.types import Callback as Callback
from mujoco_ektro._src.types import ConeType as ConeType
from mujoco_ektro._src.types import Constraint as Constraint
from mujoco_ektro._src.types import Contact as Contact
from mujoco_ektro._src.types import DisableBit as DisableBit
from mujoco_ektro._src.types import DynType as DynType
from mujoco_ektro._src.types import EnableBit as EnableBit
from mujoco_ektro._src.types import GainType as GainType
from mujoco_ektro._src.types import GeomType as GeomType
from mujoco_ektro._src.types import IntegratorType as IntegratorType
from mujoco_ektro._src.types import JointType as JointType
from mujoco_ektro._src.types import ObjType as ObjType
from mujoco_ektro._src.types import Option as Option
from mujoco_ektro._src.types import RenderContext as RenderContext
from mujoco_ektro._src.types import SolverType as SolverType
from mujoco_ektro._src.types import State as State
from mujoco_ektro._src.types import Statistic as Statistic
from mujoco_ektro._src.types import TrnType as TrnType

__all__ = [
  "__version__",
  "step",
  "Model",
  "Data",
  "refit_bvh",
  "collision",
  "nxn_broadphase",
  "sap_broadphase",
  "primitive_narrowphase",
  "sdf_narrowphase",
  "make_constraint",
  "deriv_smooth_vel",
  "euler",
  "forward",
  "fwd_acceleration",
  "fwd_actuation",
  "fwd_position",
  "fwd_velocity",
  "implicit",
  "rungekutta4",
  "step1",
  "step2",
  "init_ctrl_history",
  "init_sensor_history",
  "read_ctrl",
  "read_sensor",
  "inverse",
  "create_render_context",
  "get_data_into",
  "make_data",
  "put_data",
  "put_model",
  "reset_data",
  "set_const",
  "set_const_0",
  "set_const_fixed",
  "set_length_range",
  "island",
  "passive",
  "ray",
  "rays",
  "render",
  "get_depth",
  "get_rgb",
  "get_segmentation",
  "energy_pos",
  "energy_vel",
  "sensor_acc",
  "sensor_pos",
  "sensor_vel",
  "camlight",
  "com_pos",
  "com_vel",
  "crb",
  "factor_m",
  "flex",
  "kinematics",
  "rne",
  "rne_postconstraint",
  "solve_m",
  "subtree_vel",
  "tendon",
  "transmission",
  "solve",
  "contact_force",
  "get_state",
  "jac",
  "mul_m",
  "set_state",
  "xfrc_accumulate",
  "BiasType",
  "BroadphaseFilter",
  "BroadphaseType",
  "Callback",
  "ConeType",
  "Constraint",
  "Contact",
  "DisableBit",
  "DynType",
  "EnableBit",
  "GainType",
  "GeomType",
  "IntegratorType",
  "JointType",
  "ObjType",
  "Option",
  "RenderContext",
  "SolverType",
  "State",
  "Statistic",
  "TrnType",
]
