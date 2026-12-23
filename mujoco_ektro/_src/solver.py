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

from math import ceil
import weakref

import ektro as ek
from ektro._src.runtime.graph import capture_if as _capture_if
from ektro._src.runtime.graph import capture_is_active as _capture_is_active
from mujoco_ektro._src import island as island_stage
from mujoco_ektro._src import smooth
from mujoco_ektro._src import support
from mujoco_ektro._src.block_cholesky import create_blocked_cholesky_factorize_solve_func
from mujoco_ektro._src.block_cholesky import create_blocked_cholesky_solve_func
from mujoco_ektro._src import types as mj_types
from mujoco_ektro._src.types import Data
from mujoco_ektro._src.types import ConstraintState
from mujoco_ektro._src.types import ConstraintType
from mujoco_ektro._src.types import Model
from mujoco_ektro._src.types import MJ_MINVAL
from mujoco_ektro._src.types import SolverType
from mujoco_ektro._src.types import TILE_SIZE_JTDAJ_DENSE
from mujoco_ektro._src.types import vec5
from mujoco_ektro._src.warp_util import cache_kernel

_BLOCK_CHOLESKY_DIM = 32
# Shared densify buffer for the lane-parallel dense JTDAJ kernel. 64*64 floats
# stay under the Ektro tile-matrix 1024-element cap's sibling limit. Larger
# nv_pad falls back to a global-memory lane loop in the same kernel.
_JTDAJ_SHARED_NV_MAX = 64
_JTDAJ_CHUNK = 16
# Cooperative line-search reduction keeps one shared vec3 per lane and reduces
# it with a lane-parallel shared-memory tree, so the group width only has to fit
# the shared workspace.  The capacity matches Warp's `linesearch_iterative`
# block dimension (`io.py` sets 512); narrower accelerator configurations use
# their configured width, and CPU keeps the elementwise kernel.
_LINESEARCH_TILE_GROUP = 512
_LINESEARCH_TILE_GROUP_MIN = 8
_DENSE_CTX_CACHE: dict[tuple, tuple[weakref.ReferenceType[Data], dict[str, object]]] = {}
_ISLAND_CTX_CACHE: dict[tuple, tuple[weakref.ReferenceType[Data], dict[str, object]]] = {}


class _SolverContext:
    def __init__(self, **values: object) -> None:
        for name, value in values.items():
            setattr(self, name, value)

    def __getitem__(self, name: str) -> object:
        return getattr(self, name)

    def __setitem__(self, name: str, value: object) -> None:
        setattr(self, name, value)


def _solver_workspace_route(m: Model, d: Data) -> str | None:
    if _has_no_solver_work(m, d):
        return None
    _require_supported_solver_branch(m)
    uses_island = _uses_island_solver(m)
    sparse_global = bool(m.is_sparse) and uses_island and not (
        int(m.opt.enableflags) & int(mj_types.EnableBit.SLEEP)
    )
    if uses_island and not sparse_global:
        return "island"
    return "dense"




def _has_no_solver_work(m: Model, d: Data) -> bool:
    return int(d.njmax) == 0 or int(m.nv) == 0


def _runtime_device(d: Data) -> str:
    device = getattr(d.qpos, "device", None)
    if device is None:
        raise RuntimeError("formal solver Data.qpos must expose its Ektro device")
    return str(device)

def _run_solver_iterations(
    m: Model,
    d: Data,
    ctx: dict[str, object] | _SolverContext,
    iteration,
) -> None:
    """Runs solver iterations without reading device convergence state during capture."""
    iterations = int(m.opt.iterations)
    if iterations <= 0:
        return

    if _capture_is_active():
        device = _runtime_device(d)
        # Warp runs the captured solver body as a conditional while loop whenever
        # graph_conditional is set, for batched and single-world solves alike: the
        # device-wide `nsolving` counter stops the node as soon as the last world
        # converges, so a converged batch does not replay the whole iteration
        # budget.  The masked fixed-count graph stays as the capability fallback
        # (the iteration kernels already mask converged worlds with ctx.done, so
        # it is numerically equivalent, just longer).
        if bool(m.opt.graph_conditional) and ek.is_conditional_graph_supported(device):
            ek.capture_while(ctx["nsolving"], lambda: iteration())
        else:
            for _ in range(iterations):
                iteration()
        return

    # Match Warp capture_while outside capture: check this solve's counter
    # before every iteration.  Explicitly disabling graph_conditional keeps
    # Warp's fixed-budget execution without convergence readbacks.
    if bool(m.opt.graph_conditional):
        for _ in range(iterations):
            if ctx["nsolving"].item() == 0:
                break
            iteration()
        return
    for _ in range(iterations):
        iteration()


def _no_constraint_solve(d: Data) -> None:
    ek.memset_zero(d.qfrc_constraint)
    ek.memset_zero(d.solver_niter)
    ek.copy(d.efc.Ma, d.qfrc_smooth)
    ek.copy(d.qacc, d.qacc_smooth)


def _uses_island_solver(m: Model) -> bool:
    # The CPU Ektro backend cannot safely compile the parallel island kernels;
    # keep the reference dense route there. MUSA uses the tuple launch domain.
    return (
        int(m.ntree) > 1
        and not (int(m.opt.disableflags) & int(mj_types.DisableBit.ISLAND))
        and not str(getattr(getattr(m, "qpos0", None), "device", "cpu")).startswith("cpu")
    )


def _prepare_sparse_island_global_route(m: Model, d: Data) -> bool:
    if not bool(m.is_sparse) or not _uses_island_solver(m):
        return False
    if int(m.opt.enableflags) & int(mj_types.EnableBit.SLEEP):
        return False
    island_stage.compute_island_mapping(m, d)
    return True


def _is_supported_solver(m: Model) -> bool:
    solver = int(m.opt.solver)
    return solver == int(mj_types.SolverType.NEWTON) or solver == int(mj_types.SolverType.CG)


def _require_supported_solver_branch(m: Model) -> None:
    if _is_supported_solver(m):
        return

    if _uses_island_solver(m):
        raise NotImplementedError("solver.solve dense island slice supports only SolverType.NEWTON or SolverType.CG")

    raise NotImplementedError("solver.solve dense slice supports only SolverType.NEWTON or SolverType.CG")


def solve(m: Model, d: Data) -> None:
    """Solve constraints using static host routing and device-resident dynamic state."""

    if _has_no_solver_work(m, d):
        _no_constraint_solve(d)
        return

    _require_supported_solver_branch(m)
    sparse_island_global_route = _prepare_sparse_island_global_route(m, d)
    if not _uses_island_solver(m) or sparse_island_global_route:
        if int(m.opt.solver) == int(mj_types.SolverType.CG):
            _solve_dense_cg(m, d)
            return
        _solve_dense_newton(m, d)
        return

    island_stage.compute_island_mapping(m, d)
    island_stage.gather_island_inputs(m, d)
    if int(m.opt.solver) == int(mj_types.SolverType.CG):
        ctx = _solve_island_dense_cg(m, d)
    else:
        ctx = _solve_island_dense_newton(m, d)
    island_stage.scatter_island_results(
        m,
        d,
        ctx,
        scatter_Ma=int(m.opt.integrator) != int(mj_types.IntegratorType.RK4),
    )




def _dense_ctx_key(m: Model, d: Data) -> tuple:
    nv = int(m.nv)
    nv_pad = int(m.nv_pad) if int(m.nv_pad) > 0 else nv
    return (
        id(m),
        id(d),
        int(d.nworld),
        nv,
        nv_pad,
        int(d.njmax),
        int(m.opt.solver),
        int(m.opt.cone),
        bool(m.is_sparse),
        _runtime_device(d),
    )


def _new_dense_newton_context(m: Model, d: Data) -> dict[str, object]:
    key = _dense_ctx_key(m, d)
    cached = _DENSE_CTX_CACHE.get(key)
    if cached is not None and cached[0]() is d:
        return cached[1]
    device = _runtime_device(d)
    nworld = int(d.nworld)
    nv = int(m.nv)
    nv_pad = int(m.nv_pad) if int(m.nv_pad) > 0 else nv
    njmax = int(d.njmax)
    alloc_h = int(m.opt.solver) == int(mj_types.SolverType.NEWTON)
    alloc_hfactor = alloc_h
    alloc_jtcj_hcone = (
        alloc_h
        and not bool(m.is_sparse)
        and int(m.opt.cone) == int(mj_types.ConeType.ELLIPTIC)
    )
    ctx = {
        "Jaref": ek.zeros((nworld, njmax), dtype=ek.float32, device=device),
        "search_dot": ek.zeros((nworld,), dtype=ek.float32, device=device),
        "done": ek.zeros((nworld,), dtype=bool, device=device),
        "grad": ek.zeros((nworld, nv_pad), dtype=ek.float32, device=device),
        "grad_dot": ek.zeros((nworld,), dtype=ek.float32, device=device),
        "Mgrad": ek.zeros((nworld, nv_pad), dtype=ek.float32, device=device),
        "prev_grad": ek.zeros((nworld, nv), dtype=ek.float32, device=device),
        "prev_Mgrad": ek.zeros((nworld, nv), dtype=ek.float32, device=device),
        "search": ek.zeros((nworld, nv), dtype=ek.float32, device=device),
        "mv": ek.zeros((nworld, nv), dtype=ek.float32, device=device),
        "jv": ek.zeros((nworld, njmax), dtype=ek.float32, device=device),
        "quad": ek.zeros((nworld, njmax), dtype=ek.vec3, device=device),
        "improvement": ek.zeros((nworld,), dtype=ek.float32, device=device),
        "beta": ek.zeros((nworld,), dtype=ek.float32, device=device),
        "beta_den": ek.zeros((nworld,), dtype=ek.float32, device=device),
        "h": ek.zeros((nworld, nv_pad, nv_pad) if alloc_h else (nworld, 0, 0), dtype=ek.float32, device=device),
        "hfactor": ek.zeros(
            (nworld, nv_pad, nv_pad) if alloc_hfactor else (nworld, 0, 0),
            dtype=ek.float32,
            device=device,
        ),
        "jtcj_hcone": ek.zeros(
            (int(d.naconmax), 22) if alloc_jtcj_hcone else (0, 0),
            dtype=ek.float32,
            device=device,
        ),
        "changed_efc_ids": ek.zeros((nworld, njmax if alloc_h else 0), dtype=ek.int32, device=device),
        "changed_efc_count": ek.zeros((nworld,) if alloc_h else (0,), dtype=ek.int32, device=device),
        "nsolving": ek.array([nworld], dtype=ek.int32, device=device),
    }
    _DENSE_CTX_CACHE[key] = (
        weakref.ref(
            d,
            lambda ref, key=key, cache=_DENSE_CTX_CACHE: cache.pop(key, None),
        ),
        ctx,
    )
    return ctx


def _jtcj_launch_blocks(device: str, naconmax: int, jtcj_second_dim: int) -> tuple[int, int]:
    """Match Warp's SM-capped JTCJ grid. Ektro has no sm_count query, so GPU uses a workstation default."""
    if naconmax <= 0 or jtcj_second_dim <= 0:
        return 0, 1
    if device.startswith("cpu"):
        dim_block = naconmax
    else:
        sm_count = 80
        dim_block = int(ceil((sm_count * 6 * 256) / jtcj_second_dim))
        if dim_block < 1:
            dim_block = 1
        if dim_block > naconmax:
            dim_block = naconmax
    nblocks_perblock = int((naconmax + dim_block - 1) / dim_block)
    return dim_block, nblocks_perblock


def _mul_m_solver(m: Model, d: Data, vec, done, out, *, check_skip: bool) -> None:
    support.mul_m(m, d, out, vec, skip=done if check_skip else None)


def _initialize_solver_qacc(m: Model, d: Data) -> None:
    if _capture_is_active() and not bool(m.is_sparse):
        return
    if int(m.opt.disableflags) & int(mj_types.DisableBit.WARMSTART):
        ek.copy(d.qacc, d.qacc_smooth)
        return
    ek.copy(d.qacc, d.qacc_warmstart)


def _init_context_dense(
    m: Model,
    d: Data,
    ctx: dict[str, object] | _SolverContext,
    *,
    defer_qfrc: bool = False,
) -> None:
    device = _runtime_device(d)
    has_grad_dot = "grad_dot" in ctx if isinstance(ctx, dict) else hasattr(ctx, "grad_dot")
    use_graph_init = _capture_is_active() and not bool(m.is_sparse) and has_grad_dot
    if use_graph_init:
        ek.launch(
            _solve_init_efc_graph,
            args=[
                d.solver_niter,
                ctx["search_dot"],
                ctx["grad_dot"],
                ctx["done"],
                ctx["nsolving"],
                int(d.nworld),
            ],
            device=device,
            dim=int(d.nworld),
        )
    else:
        # Initialize the three per-world solver state arrays in one device
        # pass.  Separate memsets add avoidable launch and memory traffic to
        # every physics step; the graph path keeps its dedicated initializer.
        ek.launch(
            _solve_init_efc,
            args=[d.solver_niter, ctx["search_dot"], ctx["done"]],
            device=device,
            dim=int(d.nworld),
        )
    if use_graph_init:
        ek.launch(
            _solve_init_jaref_mul_m_graph,
            args=[
                int(m.nv),
                d.nefc,
                int(
                    (int(m.opt.disableflags) & int(mj_types.DisableBit.WARMSTART))
                    == 0
                ),
                d.qacc_warmstart,
                d.qacc_smooth,
                d.qacc,
                d.efc.J,
                d.efc.aref,
                ctx["Jaref"],
                m.M_mulm_rowadr,
                m.M_mulm_col,
                m.M_mulm_madr,
                d.M,
                d.efc.Ma,
            ],
            device=device,
            dim=(int(d.nworld), max(int(d.njmax), int(m.nv))),
        )
    else:
        ek.launch(
            _solve_init_jaref_kernel,
            args=[
                int(bool(m.is_sparse)),
                int(m.nv),
                d.nefc,
                d.qacc,
                d.efc.J_rownnz,
                d.efc.J_rowadr,
                d.efc.J_colind,
                d.efc.J,
                d.efc.aref,
                ctx["Jaref"],
            ],
            device=device,
            dim=(int(d.nworld), int(d.njmax)),
        )
        _mul_m_solver(m, d, d.qacc, ctx["done"], d.efc.Ma, check_skip=False)
    _update_constraint_dense(m, d, ctx, defer_qfrc=defer_qfrc)


def _init_context_dense_newton(m: Model, d: Data, ctx: dict[str, object]) -> None:
    _init_context_dense(
        m,
        d,
        ctx,
        defer_qfrc=_capture_is_active() and not bool(m.is_sparse),
    )
    _update_gradient_dense_newton(m, d, ctx)


def _update_constraint_dense(
    m: Model,
    d: Data,
    ctx: dict[str, object] | _SolverContext,
    *,
    track_changes: bool = False,
    defer_qfrc: bool = False,
) -> None:
    device = _runtime_device(d)
    if track_changes:
        ek.memset_zero(ctx["changed_efc_count"])
    ek.launch(
        _update_constraint_efc,
        args=[
            int(track_changes),
            m.opt.impratio_invsqrt,
            d.ne,
            d.nf,
            d.nefc,
            d.contact.friction,
            d.contact.dim,
            d.contact.efc_address,
            d.efc.type,
            d.efc.id,
            d.efc.D,
            d.efc.frictionloss,
            d.nacon,
            ctx["Jaref"],
            ctx["done"],
            d.efc.force,
            d.efc.state,
            ctx["changed_efc_ids"],
            ctx["changed_efc_count"],
        ],
        device=device,
        dim=(int(d.nworld), int(d.njmax)),
    )
    if bool(m.is_sparse):
        # The grouped accumulator is a per-world dof vector, so the shared cost
        # of covering every capacity class up to the wide bound is negligible.
        use_grouped_sparse = (
            not device.startswith("cpu") and int(m.nv) <= _CHOLESKY_COOPERATIVE_WIDE_CAPACITY
        )
        if use_grouped_sparse:
            ek.launch(
                _update_constraint_qfrc_sparse_grouped,
                args=[
                    int(m.nv),
                    int(d.njmax),
                    d.nefc,
                    d.efc.J_rownnz,
                    d.efc.J_rowadr,
                    d.efc.J_colind,
                    d.efc.J,
                    d.efc.force,
                    ctx["done"],
                    d.qfrc_constraint,
                ],
                device=device,
                dim=int(d.nworld),
                tile_group_size=64,
            )
            return
        ek.launch(
            _update_constraint_zero_qfrc_sparse,
            args=[int(m.nv), ctx["done"], d.qfrc_constraint],
            device=device,
            dim=(int(d.nworld), int(m.nv)),
        )
        qfrc_args = [
            d.nefc,
            d.efc.J_rownnz,
            d.efc.J_rowadr,
            d.efc.J_colind,
            d.efc.J,
            d.efc.force,
            ctx["done"],
            d.qfrc_constraint,
        ]
        ek.launch(
            _update_constraint_init_qfrc_constraint_sparse,
            args=qfrc_args,
            device=device,
            dim=(int(d.nworld), int(d.njmax)),
        )
        return
    if not defer_qfrc:
        ek.launch(
            _update_constraint_init_qfrc_constraint_dense,
            args=[
                d.nefc,
                d.efc.J,
                d.efc.force,
                int(d.njmax),
                ctx["done"],
                d.qfrc_constraint,
            ],
            device=device,
            dim=(int(d.nworld), int(m.nv)),
        )


def _update_gradient_dense_newton_grad(m: Model, d: Data, ctx: dict[str, object]) -> None:
    device = _runtime_device(d)
    if _capture_is_active() and not bool(m.is_sparse):
        ek.launch(
            _update_gradient_grad_constraint_graph,
            args=[
                d.nefc,
                d.efc.J,
                d.efc.force,
                int(d.njmax),
                d.qfrc_smooth,
                d.efc.Ma,
                ctx["done"],
                ctx["grad"],
                ctx["grad_dot"],
                d.qfrc_constraint,
            ],
            device=device,
            dim=(int(d.nworld), int(m.nv)),
        )
        return
    if not device.startswith("cpu"):
        # One cooperative group computes the gradient and its dot product.  The
        # group width is selected from the runtime nv class, with the scalar
        # route below retained for CPU and unsupported accelerator sizes.
        tile_group_size = max(32, min(256, ((int(m.nv) + 31) // 32) * 32))
        ek.launch(
            _update_gradient_grad_tiled,
            args=[
                int(m.nv),
                d.qfrc_smooth,
                d.qfrc_constraint,
                d.efc.Ma,
                ctx["done"],
                ctx["grad"],
                ctx["grad_dot"],
            ],
            device=device,
            dim=int(d.nworld),
            tile_group_size=tile_group_size,
        )
        return
    ek.launch(
        _update_gradient_zero_grad_dot,
        args=[ctx["done"], ctx["grad_dot"]],
        device=device,
        dim=int(d.nworld),
    )
    ek.launch(
        _update_gradient_grad,
        args=[
            d.qfrc_smooth,
            d.qfrc_constraint,
            d.efc.Ma,
            ctx["done"],
            ctx["grad"],
            ctx["grad_dot"],
        ],
        device=device,
        dim=(int(d.nworld), int(m.nv)),
    )


def _build_full_hessian_dense_newton(m: Model, d: Data, ctx: dict[str, object]) -> None:
    device = _runtime_device(d)
    nv = int(m.nv)
    nv_pad = int(m.nv_pad) if int(m.nv_pad) > 0 else int(m.nv)
    if bool(m.is_sparse):
        ek.launch(
            _update_gradient_init_h_sparse,
            args=[int(m.nv), m.M_elemid, d.M, ctx["done"], ctx["h"]],
            device=device,
            dim=(int(d.nworld), nv_pad, nv_pad),
        )
        # One shared-memory group per world accumulates J^T D J.  The packed
        # upper workspace is selected from the runtime nv class (the same
        # shared-memory capacity classes as the cooperative Cholesky), with the
        # elementwise kernel retained for CPU and larger sizes.
        grouped_jtdaj = 0
        if not device.startswith("cpu"):
            if int(m.nv) <= _JTDAJ_SHARED_NV_MAX:
                grouped_jtdaj = _JTDAJ_SHARED_NV_MAX
            elif int(m.nv) <= _CHOLESKY_COOPERATIVE_MID_CAPACITY:
                grouped_jtdaj = _CHOLESKY_COOPERATIVE_MID_CAPACITY
            elif int(m.nv) <= _CHOLESKY_COOPERATIVE_WIDE_CAPACITY:
                grouped_jtdaj = _CHOLESKY_COOPERATIVE_WIDE_CAPACITY
        jtdaj_args = [
            int(m.nv),
            d.nefc,
            d.efc.J_rownnz,
            d.efc.J_rowadr,
            d.efc.J_colind,
            d.efc.J,
            d.efc.D,
            d.efc.state,
            ctx["done"],
            ctx["h"],
        ]
        grouped_jtdaj_kernel = {
            _JTDAJ_SHARED_NV_MAX: _JTDAJ_sparse_grouped,
            _CHOLESKY_COOPERATIVE_MID_CAPACITY: _JTDAJ_sparse_grouped_mid_kernel,
            _CHOLESKY_COOPERATIVE_WIDE_CAPACITY: _JTDAJ_sparse_grouped_wide_kernel,
        }.get(grouped_jtdaj)
        if grouped_jtdaj_kernel is not None:
            # Every grouped capacity class uses a 128-lane group: the wider group
            # spreads the packed-workspace load/copy-back and keeps the
            # per-constraint shared atomics fed.  Measured over the previous
            # 64-lane group: `aloha_clutter` +9.7%, `three_humanoids` +7.4%,
            # `unitree_g1_flat` +0.9%, `unitree_g1_hfield` +1.0%.
            grouped_lanes = 128
            ek.launch(
                grouped_jtdaj_kernel,
                args=[jtdaj_args[0], int(d.njmax), *jtdaj_args[1:]],
                device=device,
                dim=int(d.nworld),
                tile_group_size=grouped_lanes,
            )
        else:
            ek.launch(
                _JTDAJ_sparse,
                args=jtdaj_args[1:],
                device=device,
                dim=(int(d.nworld), int(d.njmax)),
            )
    else:
        # Warp launches this as one program/world with block_dim lanes. Ektro
        # uses a shared tile for the physical nv x nv matrix on accelerators;
        # CPU has no shared_array, so it keeps the serial padded-shape loop.
        use_tiled = (not device.startswith("cpu")) and nv_pad <= _JTDAJ_SHARED_NV_MAX
        jtdaj_size = nv if use_tiled else nv_pad
        jtdaj_args = [
            jtdaj_size,
            int(m.M_colind.shape[0]),
            m.M_colind,
            m.M_hinit_i,
            d.nefc,
            d.M,
            d.efc.J,
            d.efc.D,
            d.efc.state,
            ctx["done"],
            ctx["h"],
        ]
        if use_tiled:
            # The tiled kernel is built per (nv_pad, nC) like Warp's factory,
            # so those two are template constants instead of launch arguments.
            ek.launch(
                _update_gradient_JTDAJ_dense_tiled(jtdaj_size, int(m.M_colind.shape[0])),
                args=jtdaj_args[2:],
                device=device,
                dim=int(d.nworld),
                tile_group_size=int(m.block_dim.update_gradient_JTDAJ_dense),
            )
        else:
            ek.launch(
                _update_gradient_JTDAJ_dense_serial,
                args=jtdaj_args,
                device=device,
                dim=int(d.nworld),
            )
    if int(m.opt.cone) == int(mj_types.ConeType.ELLIPTIC) and int(d.naconmax) > 0:
        jtcj_second_dim = int(m.jtcj_max_pairs) if bool(m.is_sparse) else int(m.dof_tri_row.size)
        dim_block, nblocks_perblock = _jtcj_launch_blocks(device, int(d.naconmax), jtcj_second_dim)
        if bool(m.is_sparse):
            ek.launch(
                _update_gradient_JTCJ_sparse,
                args=[
                    m.opt.impratio_invsqrt,
                    d.contact.dist,
                    d.contact.includemargin,
                    d.contact.friction,
                    d.contact.dim,
                    d.contact.efc_address,
                    d.contact.worldid,
                    d.efc.J_rownnz,
                    d.efc.J_rowadr,
                    d.efc.J_colind,
                    d.efc.J,
                    d.efc.D,
                    d.efc.state,
                    int(d.naconmax),
                    d.nacon,
                    ctx["Jaref"],
                    ctx["done"],
                    nblocks_perblock,
                    dim_block,
                    ctx["h"],
                ],
                device=device,
                dim=(dim_block, int(m.jtcj_max_pairs)),
            )
        else:
            jtcj_args = [
                m.opt.impratio_invsqrt,
                m.dof_tri_row,
                m.dof_tri_col,
                d.contact.dist,
                d.contact.includemargin,
                d.contact.friction,
                d.contact.dim,
                d.contact.efc_address,
                d.contact.worldid,
                d.efc.J,
                d.efc.D,
                d.efc.state,
                int(d.naconmax),
                d.nacon,
                ctx["Jaref"],
                ctx["jtcj_hcone"],
                ctx["done"],
                nblocks_perblock,
                dim_block,
                ctx["h"],
            ]

            hcone_args = [
                m.opt.impratio_invsqrt,
                d.contact.dist,
                d.contact.includemargin,
                d.contact.friction,
                d.contact.dim,
                d.contact.efc_address,
                d.contact.worldid,
                d.efc.D,
                d.efc.state,
                int(d.naconmax),
                d.nacon,
                ctx["Jaref"],
                ctx["done"],
                ctx["jtcj_hcone"],
            ]

            def launch_dense_jtcj() -> None:
                ek.launch(
                    _update_gradient_JTCJ_dense_hcone,
                    args=hcone_args,
                    device=device,
                    dim=int(d.naconmax),
                )
                ek.launch(
                    _update_gradient_JTCJ_dense,
                    args=jtcj_args,
                    device=device,
                    dim=(dim_block, int(m.dof_tri_row.shape[0])),
                )

            # The pair kernel masks inactive contacts itself.  Keeping this as
            # a regular graph node avoids a nested conditional node per Newton
            # iteration while preserving the same nacon-dependent work.
            launch_dense_jtcj()


def _factor_solve_dense_newton(
    m: Model,
    d: Data,
    ctx: dict[str, object] | _SolverContext,
    *,
    skip_unchanged: bool,
) -> None:
    device = _runtime_device(d)
    nv = int(m.nv)
    nv_pad = int(m.nv_pad) if int(m.nv_pad) > 0 else nv
    use_sparse_shared = bool(m.is_sparse) and not device.startswith("cpu") and nv_pad <= _JTDAJ_SHARED_NV_MAX
    # The padded rows/columns are an independent identity block.  Solving the
    # physical nv x nv principal block avoids doing work on padding while
    # preserving the same result in the unpadded qacc/Mgrad entries.
    matrix_size = nv if (use_sparse_shared or not device.startswith("cpu")) else nv_pad
    # Every cooperative capacity class shares the same argument list and only
    # differs in its static shared workspace and lane group.
    factor_solve_args = [
        nv,
        matrix_size,
        int(skip_unchanged),
        ctx["grad"],
        ctx["h"],
        ctx["changed_efc_count"],
        ctx["done"],
        ctx["hfactor"],
        ctx["Mgrad"],
    ]
    if not device.startswith("cpu") and 8 <= matrix_size <= _CHOLESKY_COOPERATIVE_NARROW_CAPACITY:
        # Built per compile-time shape, like Warp's
        # `_update_gradient_cholesky_blocked(tile_size, matrix_size)` factory.
        ek.launch(
            _update_gradient_cholesky_cooperative_narrow_kernel_builder(*factor_solve_args[:3]),
            args=factor_solve_args[3:],
            device=device,
            dim=int(d.nworld),
            tile_group_size=_CHOLESKY_COOPERATIVE_NARROW_CAPACITY,
        )
        return
    if (
        not device.startswith("cpu")
        and _CHOLESKY_COOPERATIVE_NARROW_CAPACITY < matrix_size <= _CHOLESKY_COOPERATIVE_COMPACT_CAPACITY
    ):
        # Built per compile-time shape, like Warp's
        # `_update_gradient_cholesky_blocked(tile_size, matrix_size)` factory.
        ek.launch(
            _update_gradient_cholesky_cooperative_compact_kernel_builder(*factor_solve_args[:3]),
            args=factor_solve_args[3:],
            device=device,
            dim=int(d.nworld),
            tile_group_size=_CHOLESKY_COOPERATIVE_COMPACT_CAPACITY,
        )
        return
    if (
        not device.startswith("cpu")
        and _JTDAJ_SHARED_NV_MAX < matrix_size <= _CHOLESKY_COOPERATIVE_MID_CAPACITY
    ):
        # Built per compile-time shape, like Warp's
        # `_update_gradient_cholesky_blocked(tile_size, matrix_size)` factory.
        ek.launch(
            _update_gradient_cholesky_cooperative_mid_kernel_builder(*factor_solve_args[:3]),
            args=factor_solve_args[3:],
            device=device,
            dim=int(d.nworld),
            tile_group_size=128,
        )
        return
    if (
        not device.startswith("cpu")
        and _CHOLESKY_COOPERATIVE_MID_CAPACITY < matrix_size <= _CHOLESKY_COOPERATIVE_WIDE_CAPACITY
    ):
        # Built per compile-time shape, like Warp's
        # `_update_gradient_cholesky_blocked(tile_size, matrix_size)` factory.
        # The wide class covers up to 144 columns, so a 256-lane group keeps the
        # per-pivot row update to a single lane round (measured +1.1% over 128 on
        # `aloha_clutter`, while the 96-capacity mid class is 1.5% faster at 128).
        ek.launch(
            _update_gradient_cholesky_cooperative_wide_kernel_builder(*factor_solve_args[:3]),
            args=factor_solve_args[3:],
            device=device,
            dim=int(d.nworld),
            tile_group_size=256,
        )
        return
    if nv <= _BLOCK_CHOLESKY_DIM:
        ek.launch(
            _update_gradient_cholesky(nv),
            args=[ctx["grad"], ctx["h"], ctx["done"], ctx["Mgrad"]],
            device=device,
            dim=int(d.nworld),
            tile_group_size=int(m.block_dim.update_gradient_cholesky),
        )
        return
    ek.launch(
        _padding_h,
        args=[nv, ctx["done"], ctx["h"]],
        device=device,
        dim=(int(d.nworld), max(nv_pad - nv, 0)),
    )
    if skip_unchanged:
        ek.launch(
            _update_gradient_cholesky_blocked_skip_unchanged(TILE_SIZE_JTDAJ_DENSE, nv_pad),
            args=[ctx["done"], ctx["grad"], ctx["h"], ctx["changed_efc_count"], ctx["hfactor"], ctx["Mgrad"]],
            device=device,
            dim=int(d.nworld),
            tile_group_size=int(m.block_dim.update_gradient_cholesky_blocked),
        )
        return
    ek.launch(
        _update_gradient_cholesky_blocked(TILE_SIZE_JTDAJ_DENSE, nv_pad),
        args=[ctx["done"], ctx["grad"], ctx["h"], ctx["hfactor"], ctx["Mgrad"]],
        device=device,
        dim=int(d.nworld),
        tile_group_size=int(m.block_dim.update_gradient_cholesky_blocked),
    )


def _update_gradient_dense_newton(m: Model, d: Data, ctx: dict[str, object] | _SolverContext) -> None:
    _update_gradient_dense_newton_grad(m, d, ctx)
    _build_full_hessian_dense_newton(m, d, ctx)
    _factor_solve_dense_newton(m, d, ctx, skip_unchanged=False)


def _update_gradient_dense_newton_incremental(
    m: Model,
    d: Data,
    ctx: dict[str, object] | _SolverContext,
) -> None:
    device = _runtime_device(d)
    _update_gradient_dense_newton_grad(m, d, ctx)
    if bool(m.is_sparse):
        # Warp applies the changed-constraint delta straight into the upper
        # triangle of H with one thread per (world, changed efc).  Ektro used to
        # stage the whole H through a shared tile group first, because the
        # global atomic target materialized an 80-byte array view per update;
        # with the direct-pointer atomic lowering the reference form is faster
        # (measured +21% on unitree_g1_flat, +10% on unitree_g1_hfield).
        ek.launch(
            _update_gradient_h_incremental_sparse,
            args=[
                d.efc.J_rownnz,
                d.efc.J_rowadr,
                d.efc.J_colind,
                d.efc.J,
                d.efc.D,
                d.efc.state,
                ctx["changed_efc_ids"],
                ctx["changed_efc_count"],
                ctx["h"],
            ],
            device=device,
            dim=(int(d.nworld), int(ctx["changed_efc_ids"].shape[1])),
        )
    else:
        tri_dim = int(m.nv) * (int(m.nv) + 1) // 2
        ek.launch(
            _update_gradient_h_incremental,
            args=[
                d.efc.J,
                d.efc.D,
                d.efc.state,
                ctx["changed_efc_ids"],
                ctx["changed_efc_count"],
                ctx["h"],
            ],
            device=device,
            dim=(int(d.nworld), tri_dim),
        )
    _factor_solve_dense_newton(m, d, ctx, skip_unchanged=True)


def _update_gradient_dense_cg(m: Model, d: Data, ctx: dict[str, object]) -> None:
    device = _runtime_device(d)
    if device.startswith("cpu"):
        # CPU has no tile collective, so the gradient and its reduction stay on
        # the elementwise kernel pair.
        ek.launch(
            _update_gradient_zero_grad_dot,
            args=[ctx["done"], ctx["grad_dot"]],
            device=device,
            dim=int(d.nworld),
        )
        ek.launch(
            _update_gradient_grad,
            args=[
                d.qfrc_smooth,
                d.qfrc_constraint,
                d.efc.Ma,
                ctx["done"],
                ctx["grad"],
                ctx["grad_dot"],
            ],
            device=device,
            dim=(int(d.nworld), int(m.nv)),
        )
    else:
        # Same cooperative group as the Newton gradient: the width follows the
        # runtime nv class and stays inside the shared reduction capacity.
        ek.launch(
            _update_gradient_grad_tiled,
            args=[
                int(m.nv),
                d.qfrc_smooth,
                d.qfrc_constraint,
                d.efc.Ma,
                ctx["done"],
                ctx["grad"],
                ctx["grad_dot"],
            ],
            device=device,
            dim=int(d.nworld),
            tile_group_size=max(32, min(256, ((int(m.nv) + 31) // 32) * 32)),
        )
    smooth.solve_m(m, d, ctx["Mgrad"], ctx["grad"])


def _init_search_dense_newton(m: Model, d: Data, ctx: dict[str, object]) -> None:
    ek.launch(
        _solve_init_search,
        args=[ctx["Mgrad"], ctx["search"], ctx["search_dot"]],
        device=_runtime_device(d),
        dim=(int(d.nworld), int(m.nv)),
    )


def _init_search_dense_cg(m: Model, d: Data, ctx: dict[str, object]) -> None:
    device = _runtime_device(d)
    if device.startswith("cpu"):
        ek.memset_zero(ctx["search_dot"])
        ek.launch(
            _solve_init_search_cg,
            args=[
                ctx["grad"],
                ctx["Mgrad"],
                ctx["search"],
                ctx["search_dot"],
                ctx["prev_grad"],
                ctx["prev_Mgrad"],
            ],
            device=device,
            dim=(int(d.nworld), int(m.nv)),
        )
        return
    ek.launch(
        _solve_init_search_cg_tiled,
        args=[
            int(m.nv),
            ctx["grad"],
            ctx["Mgrad"],
            ctx["search"],
            ctx["search_dot"],
            ctx["prev_grad"],
            ctx["prev_Mgrad"],
        ],
        device=device,
        dim=int(d.nworld),
        tile_group_size=int(m.block_dim.solve_init_search_cg),
    )


def _linesearch_dense(m: Model, d: Data, ctx: dict[str, object], fuse_jv: bool | None = None) -> None:
    _mul_m_solver(m, d, ctx["search"], ctx["done"], ctx["mv"], check_skip=True)
    if fuse_jv is None:
        # The tile owner can compute sparse J@search in the same pass as the
        # line search.  Keep this capacity-based fusion for eager and graph
        # execution alike; splitting it only for sparse eager runs adds a
        # producer launch without changing the numerical algorithm.
        # Fuse J@search while the packed DoF vector fits the common 64-lane
        # reduction capacity. This is a capacity class, not an exact nv
        # specialization.
        fuse_jv = int(m.nv_pad) <= 64
    device = _runtime_device(d)
    if not fuse_jv:
        dofs_per_thread = 20 if int(m.nv_pad) > 64 else 50
        threads_per_efc = ceil(int(m.nv) / dofs_per_thread) if int(m.nv) > 0 else 1
        if threads_per_efc > 1:
            ek.launch(
                _linesearch_zero_jv,
                args=[d.nefc, ctx["done"], ctx["jv"]],
                device=device,
                dim=(int(d.nworld), int(d.njmax)),
            )
        ek.launch(
            _linesearch_jv_fused_kernel,
            args=[
                int(bool(m.is_sparse)),
                int(m.nv),
                int(dofs_per_thread),
                int(d.njmax),
                d.nefc,
                d.efc.J_rownnz,
                d.efc.J_rowadr,
                d.efc.J_colind,
                d.efc.J,
                ctx["search"],
                ctx["done"],
                ctx["jv"],
            ],
            device=device,
            dim=(int(d.nworld), int(d.njmax), int(threads_per_efc)),
        )
    _linesearch_iterative(m, d, ctx, fuse_jv)


def _linesearch_iterative(m: Model, d: Data, ctx: dict[str, object], fuse_jv: bool) -> None:
    """Run the reference iterative line-search owner with explicit fusion."""
    device = _runtime_device(d)
    configured = int(m.block_dim.linesearch_iterative)
    # Use the cooperative tile implementation when the configured line-search
    # width is wide enough for a shared-memory reduction group.  CPU and
    # narrower configurations keep the original elementwise kernel.
    use_tiled = not device.startswith("cpu") and configured >= _LINESEARCH_TILE_GROUP_MIN
    block_dim = min(configured, _LINESEARCH_TILE_GROUP) if use_tiled else configured
    is_elliptic = int(int(m.opt.cone) == int(mj_types.ConeType.ELLIPTIC))
    # The tiled kernel is built per compile-time configuration (Warp's
    # `_linesearch_iterative_kernel` factory), so those scalars are its
    # template constants instead of launch arguments.  The elementwise kernel
    # keeps taking them and emulates the reference workgroup width from an
    # explicit argument.
    if use_tiled:
        line_search_kernel = _linesearch_iterative_tile(
            int(bool(m.is_sparse)),
            int(bool(fuse_jv)),
            int(m.opt.ls_iterations),
            int(m.nv),
        )
        line_search_args = [is_elliptic]
    else:
        line_search_kernel = _linesearch_iterative_kernel
        line_search_args = [
            is_elliptic,
            int(bool(m.is_sparse)),
            int(bool(fuse_jv)),
            int(m.opt.ls_iterations),
            int(m.nv),
            block_dim,
        ]
    line_search_args.extend(
        [
            m.opt.tolerance,
            m.opt.ls_tolerance,
            m.opt.impratio_invsqrt,
            m.stat.meaninertia,
            d.ne,
            d.nf,
            d.nefc,
            d.qfrc_smooth,
            d.contact.friction,
            d.contact.dim,
            d.contact.efc_address,
            d.efc.type,
            d.efc.id,
            d.efc.J_rownnz,
            d.efc.J_rowadr,
            d.efc.J_colind,
            d.efc.J,
            d.efc.D,
            d.efc.frictionloss,
            int(d.njmax),
            d.nacon,
            ctx["search"],
            ctx["search_dot"],
            ctx["mv"],
            ctx["jv"],
            ctx["done"],
            d.qacc,
            d.efc.Ma,
            ctx["Jaref"],
            ctx["jv"],
            ctx["quad"],
            ctx["improvement"],
        ]
    )
    ek.launch(
        line_search_kernel,
        args=line_search_args,
        device=device,
        dim=int(d.nworld),
        tile_group_size=block_dim if use_tiled else None,
    )


def _solver_iteration_dense_newton(m: Model, d: Data, ctx: dict[str, object]) -> None:
    _linesearch_dense(m, d, ctx)
    incremental = int(m.opt.solver) == int(mj_types.SolverType.NEWTON) and int(m.opt.cone) != int(mj_types.ConeType.ELLIPTIC)
    use_sparse_child_graph = (
        _capture_is_active()
        and bool(m.is_sparse)
        and bool(m.opt.graph_conditional)
        and ek.is_conditional_graph_supported(_runtime_device(d))
    )
    if use_sparse_child_graph:
        # Isolate sparse producer/consumer dependencies in conditional child
        # graphs while the global solver condition is active.
        _capture_if(
            ctx["nsolving"],
            lambda: _update_constraint_dense(m, d, ctx, track_changes=incremental),
            _allow_nested=True,
        )
    else:
        _update_constraint_dense(
            m,
            d,
            ctx,
            track_changes=incremental,
            defer_qfrc=_capture_is_active() and not bool(m.is_sparse),
        )
    if incremental:
        if use_sparse_child_graph:
            _capture_if(
                ctx["nsolving"],
                lambda: _update_gradient_dense_newton_incremental(m, d, ctx),
                _allow_nested=True,
            )
        else:
            _update_gradient_dense_newton_incremental(m, d, ctx)
    else:
        _update_gradient_dense_newton(m, d, ctx)
    device = _runtime_device(d)
    use_tiled_search = not device.startswith("cpu")
    if use_tiled_search:
        ek.launch(
            _solve_search_update_newton_tiled,
            args=[
                int(m.opt.solver),
                int(m.nv),
                ctx["Mgrad"],
                ctx["search"],
                ctx["beta"],
                ctx["done"],
                ctx["search"],
                ctx["search_dot"],
            ],
            device=device,
            dim=int(d.nworld),
            tile_group_size=min(256, max(32, int(m.block_dim.solve_search_update_cg))),
        )
    else:
        ek.memset_zero(ctx["search_dot"])
        ek.launch(
            _solve_search_update,
            args=[
                int(m.opt.solver),
                ctx["Mgrad"],
                ctx["search"],
                ctx["beta"],
                ctx["done"],
                ctx["search"],
                ctx["search_dot"],
            ],
            device=device,
            dim=(int(d.nworld), int(m.nv)),
        )
    ek.launch(
        _solve_done,
        args=[
            int(m.nv),
            m.opt.tolerance,
            int(m.opt.iterations),
            m.stat.meaninertia,
            ctx["grad_dot"],
            ctx["improvement"],
            ctx["done"],
            d.solver_niter,
            ctx["nsolving"],
            ctx["done"],
        ],
        device=device,
        dim=int(d.nworld),
    )


def _solver_iteration_dense_cg(m: Model, d: Data, ctx: dict[str, object]) -> None:
    device = _runtime_device(d)
    _linesearch_dense(m, d, ctx)
    _update_constraint_dense(m, d, ctx)
    _update_gradient_dense_cg(m, d, ctx)
    ek.launch(
        _solve_beta_zero,
        args=[
            ctx["beta"],
            ctx["beta_den"],
        ],
        device=device,
        dim=int(d.nworld),
    )
    if device.startswith("cpu"):
        # CPU keeps the elementwise plus atomic reduction pair because Ektro has
        # no tile collective there; _solve_beta_zero above already reset the
        # accumulators the atomics add into.
        ek.launch(
            _solve_beta_accumulate,
            args=[
                ctx["grad"],
                ctx["Mgrad"],
                ctx["prev_grad"],
                ctx["prev_Mgrad"],
                ctx["done"],
                ctx["beta"],
                ctx["beta_den"],
            ],
            device=device,
            dim=(int(d.nworld), int(m.nv)),
        )
    else:
        ek.launch(
            _solve_beta_accumulate_tiled,
            args=[
                int(m.nv),
                ctx["grad"],
                ctx["Mgrad"],
                ctx["prev_grad"],
                ctx["prev_Mgrad"],
                ctx["done"],
                ctx["beta"],
                ctx["beta_den"],
            ],
            device=device,
            dim=int(d.nworld),
            tile_group_size=int(m.block_dim.solve_beta_accumulate),
        )
    ek.launch(
        _solve_cg_finalize,
        args=[
            int(m.nv),
            m.opt.tolerance,
            int(m.opt.iterations),
            m.stat.meaninertia,
            ctx["beta"],
            ctx["beta_den"],
            ctx["improvement"],
            ctx["done"],
            ctx["grad_dot"],
            d.solver_niter,
            ctx["beta"],
            ctx["nsolving"],
            ctx["done"],
        ],
        device=device,
        dim=int(d.nworld),
    )
    if device.startswith("cpu"):
        ek.memset_zero(ctx["search_dot"])
        ek.launch(
            _solve_search_update,
            args=[
                int(m.opt.solver),
                ctx["Mgrad"],
                ctx["search"],
                ctx["beta"],
                ctx["done"],
                ctx["search"],
                ctx["search_dot"],
            ],
            device=device,
            dim=(int(d.nworld), int(m.nv)),
        )
    else:
        ek.launch(
            _solve_search_update_cg_tiled,
            args=[
                int(m.nv),
                ctx["grad"],
                ctx["Mgrad"],
                ctx["search"],
                ctx["beta"],
                ctx["done"],
                ctx["search"],
                ctx["search_dot"],
                ctx["prev_grad"],
                ctx["prev_Mgrad"],
            ],
            device=device,
            dim=int(d.nworld),
            tile_group_size=int(m.block_dim.solve_search_update_cg),
        )


def _solve_dense_newton_core(m: Model, d: Data, ctx: dict[str, object] | _SolverContext) -> None:
    _initialize_solver_qacc(m, d)
    if not (_capture_is_active() and not bool(m.is_sparse)):
        ek.fill(ctx["nsolving"], int(d.nworld))
    _init_context_dense_newton(m, d, ctx)
    _init_search_dense_newton(m, d, ctx)
    _run_solver_iterations(
        m,
        d,
        ctx,
        lambda: _solver_iteration_dense_newton(m, d, ctx),
    )


def _solve_dense_newton(m: Model, d: Data) -> None:
    _solve_dense_newton_core(m, d, _new_dense_newton_context(m, d))


def _solve_dense_cg_core(m: Model, d: Data, ctx: dict[str, object] | _SolverContext) -> None:
    _initialize_solver_qacc(m, d)
    if not (_capture_is_active() and not bool(m.is_sparse)):
        ek.fill(ctx["nsolving"], int(d.nworld))
    _init_context_dense(m, d, ctx)
    _update_gradient_dense_cg(m, d, ctx)
    _init_search_dense_cg(m, d, ctx)
    _run_solver_iterations(m, d, ctx, lambda: _solver_iteration_dense_cg(m, d, ctx))


def _solve_dense_cg(m: Model, d: Data) -> None:
    _solve_dense_cg_core(m, d, _new_dense_newton_context(m, d))


def _create_solver_context(m: Model, d: Data) -> _SolverContext:
    return _SolverContext(**_new_dense_newton_context(m, d))


def create_inverse_context(m: Model, d: Data) -> _SolverContext:
    device = _runtime_device(d)
    nworld = int(d.nworld)
    njmax = int(d.njmax)
    return _SolverContext(
        Jaref=ek.empty((nworld, njmax), dtype=ek.float32, device=device),
        search_dot=ek.empty((nworld,), dtype=ek.float32, device=device),
        done=ek.empty((nworld,), dtype=bool, device=device),
        changed_efc_ids=ek.empty((nworld, 0), dtype=ek.int32, device=device),
        changed_efc_count=ek.empty((0,), dtype=ek.int32, device=device),
    )


def init_context(m: Model, d: Data, ctx: _SolverContext, grad: bool = True) -> None:
    _init_context_dense(
        m,
        d,
        ctx,
        defer_qfrc=(
            _capture_is_active()
            and not bool(m.is_sparse)
            and int(m.opt.solver) != int(mj_types.SolverType.CG)
        ),
    )
    if not grad:
        return
    if int(m.opt.solver) == int(mj_types.SolverType.CG):
        _update_gradient_dense_cg(m, d, ctx)
        return
    _update_gradient_dense_newton(m, d, ctx)


def _solve(m: Model, d: Data, ctx: _SolverContext) -> None:
    _initialize_solver_qacc(m, d)
    init_context(m, d, ctx, grad=True)
    if int(m.opt.solver) == int(mj_types.SolverType.CG):
        ek.fill(ctx["nsolving"], int(d.nworld))
        _init_search_dense_cg(m, d, ctx)
        _run_solver_iterations(m, d, ctx, lambda: _solver_iteration_dense_cg(m, d, ctx))
        return

    if not (_capture_is_active() and not bool(m.is_sparse)):
        ek.fill(ctx["nsolving"], int(d.nworld))
    _init_search_dense_newton(m, d, ctx)
    _run_solver_iterations(
        m,
        d,
        ctx,
        lambda: _solver_iteration_dense_newton(m, d, ctx),
    )


def _linesearch(m: Model, d: Data, ctx: _SolverContext) -> None:
    _linesearch_dense(m, d, ctx)


def _update_constraint(
    m: Model,
    d: Data,
    ctx: _SolverContext,
    track_changes: bool = False,
) -> None:
    _update_constraint_dense(m, d, ctx, track_changes=track_changes)


def _update_gradient(m: Model, d: Data, ctx: _SolverContext) -> None:
    if int(m.opt.solver) == int(mj_types.SolverType.CG):
        _update_gradient_dense_cg(m, d, ctx)
        return
    _update_gradient_dense_newton(m, d, ctx)


def _update_gradient_incremental(m: Model, d: Data, ctx: _SolverContext) -> None:
    _update_gradient_dense_newton_incremental(m, d, ctx)


def _island_ctx_key(m: Model, d: Data) -> tuple:
    return (
        id(m),
        id(d),
        int(d.nworld),
        int(m.nv),
        int(m.ntree),
        int(d.njmax),
        _runtime_device(d),
    )


def _new_island_context(m: Model, d: Data) -> dict[str, object]:
    key = _island_ctx_key(m, d)
    cached = _ISLAND_CTX_CACHE.get(key)
    if cached is not None and cached[0]() is d:
        return cached[1]
    device = _runtime_device(d)
    nworld = int(d.nworld)
    nv = int(m.nv)
    ntree = int(m.ntree)
    njmax = int(d.njmax)
    ctx = {
        "cost": ek.zeros((nworld, ntree), dtype=ek.float32, device=device),
        "prev_cost": ek.zeros((nworld, ntree), dtype=ek.float32, device=device),
        "gauss": ek.zeros((nworld, ntree), dtype=ek.float32, device=device),
        "search_dot": ek.zeros((nworld, ntree), dtype=ek.float32, device=device),
        "grad_dot": ek.zeros((nworld, ntree), dtype=ek.float32, device=device),
        "done": ek.zeros((nworld, ntree), dtype=bool, device=device),
        "solver_niter": ek.zeros((nworld, ntree), dtype=ek.int32, device=device),
        "Jaref": ek.zeros((nworld, njmax), dtype=ek.float32, device=device),
        "Ma": ek.zeros((nworld, nv), dtype=ek.float32, device=device),
        "grad": ek.zeros((nworld, nv), dtype=ek.float32, device=device),
        "Mgrad": ek.zeros((nworld, nv), dtype=ek.float32, device=device),
        "prev_grad": ek.zeros((nworld, nv), dtype=ek.float32, device=device),
        "prev_Mgrad": ek.zeros((nworld, nv), dtype=ek.float32, device=device),
        "search": ek.zeros((nworld, nv), dtype=ek.float32, device=device),
        "mv": ek.zeros((nworld, nv), dtype=ek.float32, device=device),
        "jv": ek.zeros((nworld, njmax), dtype=ek.float32, device=device),
        "alpha": ek.zeros((nworld, ntree), dtype=ek.float32, device=device),
        "beta": ek.zeros((nworld, ntree), dtype=ek.float32, device=device),
        "beta_den": ek.zeros((nworld, ntree), dtype=ek.float32, device=device),
        "h": ek.zeros((nworld, nv, nv), dtype=ek.float32, device=device),
        "nsolving": ek.zeros((1,), dtype=ek.int32, device=device),
    }
    _ISLAND_CTX_CACHE[key] = (
        weakref.ref(
            d,
            lambda ref, key=key, cache=_ISLAND_CTX_CACHE: cache.pop(key, None),
        ),
        ctx,
    )
    return ctx


def _create_island_solver_context(m: Model, d: Data) -> _SolverContext:
    return _SolverContext(**_new_island_context(m, d))


def _gather_initial_iqacc(m: Model, d: Data, done) -> None:
    device = _runtime_device(d)
    if int(m.opt.disableflags) & int(mj_types.DisableBit.WARMSTART):
        ek.copy(d.iqacc, d.iqacc_smooth)
        return

    ek.launch(
        _gather_warmstart_island,
        args=[
            d.nidof,
            d.qacc_warmstart,
            d.map_idof2dof,
            d.iqacc,
        ],
        device=device,
        dim=(int(d.nworld), int(m.nv)),
    )


def _mul_m_island_dense(m: Model, d: Data, vec, done, out, *, check_skip: bool) -> None:
    support.mul_m_island(
        m,
        d,
        out,
        vec,
        d.nidof,
        d.map_idof2dof,
        d.map_dof2idof,
        d.dof_islandid,
        island_done=done if check_skip else None,
    )


def _init_context_island_dense(m: Model, d: Data, ctx: dict[str, object]) -> None:
    device = _runtime_device(d)
    ek.memset_zero(d.solver_niter)
    ek.memset_zero(ctx["nsolving"])
    enable_sleep = int(m.opt.enableflags) & int(mj_types.EnableBit.SLEEP)
    ek.launch(
        _solve_init_efc_island,
        args=[
            int(d.nworld),
            int(m.ntree),
            int(m.ntree),
            int(enable_sleep != 0),
            d.nisland,
            d.tree_awake,
            d.tree_island,
            ctx["cost"],
            ctx["search_dot"],
            ctx["done"],
            ctx["solver_niter"],
            ctx["nsolving"],
        ],
        device=device,
        dim=(int(d.nworld), int(m.ntree)),
    )
    _gather_initial_iqacc(m, d, ctx["done"])
    ek.launch(
        _solve_init_jaref_island,
        args=[
            int(bool(m.is_sparse)),
            d.nefc,
            d.island_idofadr,
            d.island_nv,
            int(d.njmax),
            d.efc.iJ_rownnz,
            d.efc.iJ_rowadr,
            d.efc.iJ_colind,
            d.efc.iJ,
            d.iqacc,
            d.efc.iaref,
            d.efc_islandid,
            ctx["done"],
            ctx["Jaref"],
        ],
        device=device,
        dim=(int(d.nworld), int(d.njmax)),
    )
    _mul_m_island_dense(m, d, d.iqacc, ctx["done"], ctx["Ma"], check_skip=False)
    _update_constraint_island(m, d, ctx)


def _init_context_island_dense_newton(m: Model, d: Data, ctx: dict[str, object]) -> None:
    _init_context_island_dense(m, d, ctx)
    _update_gradient_incremental_island(m, d, ctx)


def _update_constraint_island(m: Model, d: Data, ctx: dict[str, object]) -> None:
    device = _runtime_device(d)
    ek.copy(ctx["prev_cost"], ctx["cost"])
    ek.memset_zero(ctx["cost"])
    ek.memset_zero(ctx["gauss"])
    ek.launch(
        _update_constraint_efc_island,
        args=[
            m.opt.impratio_invsqrt,
            d.nefc,
            d.contact.friction,
            d.contact.dim,
            d.contact.efc_address,
            d.island_nefc,
            d.island_ne,
            d.island_nf,
            d.island_efcadr,
            d.map_efc2iefc,
            int(d.njmax),
            d.nacon,
            d.efc.itype,
            d.efc.iid,
            d.efc.iD,
            d.efc.ifrictionloss,
            ctx["Jaref"],
            d.efc_islandid,
            ctx["done"],
            d.efc.iforce,
            d.efc.istate,
            ctx["cost"],
        ],
        device=device,
        dim=(int(d.nworld), int(d.njmax)),
    )
    if bool(m.is_sparse):
        ek.memset_zero(d.iqfrc_constraint)
        ek.launch(
            _update_constraint_init_qfrc_constraint_sparse_island,
            args=[
                d.nefc,
                int(d.njmax),
                d.efc.iJ_rownnz,
                d.efc.iJ_rowadr,
                d.efc.iJ_colind,
                d.efc.iJ,
                d.efc.iforce,
                d.efc_islandid,
                ctx["done"],
                d.iqfrc_constraint,
            ],
            device=device,
            dim=(int(d.nworld), int(d.njmax)),
        )
    else:
        ek.launch(
            _update_constraint_init_qfrc_constraint_dense_island,
            args=[
                d.nefc,
                d.nidof,
                d.island_nefc,
                d.island_efcadr,
                int(d.njmax),
                d.efc.iJ,
                d.efc.iforce,
                d.dof_islandid,
                ctx["done"],
                d.iqfrc_constraint,
            ],
            device=device,
            dim=(int(d.nworld), int(m.nv)),
        )
    ek.launch(
        _update_constraint_gauss_cost_island,
        args=[
            d.nidof,
            d.iqacc,
            d.iqfrc_smooth,
            d.iqacc_smooth,
            ctx["Ma"],
            d.dof_islandid,
            ctx["done"],
            ctx["gauss"],
            ctx["cost"],
        ],
        device=device,
        dim=(int(d.nworld), int(m.nv)),
    )


def _update_gradient_incremental_island(m: Model, d: Data, ctx: dict[str, object]) -> None:
    device = _runtime_device(d)
    ek.memset_zero(ctx["grad_dot"])
    ek.memset_zero(ctx["h"])
    ek.launch(
        _update_gradient_grad_island,
        args=[
            d.nidof,
            d.iqfrc_smooth,
            d.iqfrc_constraint,
            ctx["Ma"],
            d.dof_islandid,
            ctx["done"],
            ctx["grad"],
            ctx["grad_dot"],
        ],
        device=device,
        dim=(int(d.nworld), int(m.nv)),
    )
    ek.launch(
        _update_gradient_JTDAJ_island,
        args=[
            int(bool(m.is_sparse)),
            d.nefc,
            int(d.njmax),
            d.island_idofadr,
            d.island_nv,
            d.efc.iJ_rownnz,
            d.efc.iJ_rowadr,
            d.efc.iJ_colind,
            d.efc.iJ,
            d.efc.iD,
            d.efc.istate,
            d.efc_islandid,
            ctx["done"],
            ctx["h"],
        ],
        device=device,
        dim=(int(d.nworld), int(d.njmax)),
    )
    ek.launch(
        _update_gradient_set_h_M_sparse_island,
        args=[
            m.M_fullm_i,
            m.M_fullm_j,
            m.M_elemid,
            d.M,
            d.dof_island,
            d.map_dof2idof,
            ctx["done"],
            ctx["h"],
        ],
        device=device,
        dim=(int(d.nworld), int(m.M_fullm_i.shape[0])),
    )
    if int(m.opt.cone) == int(mj_types.ConeType.ELLIPTIC) and int(d.naconmax) > 0:
        ek.launch(
            _update_gradient_JTCJ_island,
            args=[
                m.opt.impratio_invsqrt,
                int(bool(m.is_sparse)),
                d.nacon,
                d.contact.friction,
                d.contact.dim,
                d.contact.efc_address,
                d.contact.worldid,
                d.island_idofadr,
                int(d.naconmax),
                d.nidof,
                d.map_efc2iefc,
                d.island_nv,
                d.efc.iJ_rownnz,
                d.efc.iJ_rowadr,
                d.efc.iJ_colind,
                d.efc.iJ,
                d.efc.iD,
                d.efc.istate,
                ctx["Jaref"],
                d.efc_islandid,
                ctx["done"],
                ctx["h"],
            ],
            device=device,
            dim=int(d.naconmax),
        )
    ek.launch(
        _cholesky_factorize_solve_island,
        args=[
            d.nisland,
            d.island_idofadr,
            d.island_nv,
            ctx["grad"],
            ctx["h"],
            ctx["done"],
            ctx["Mgrad"],
        ],
        device=device,
        dim=(int(d.nworld), int(m.ntree)),
    )


def _update_gradient_island(m: Model, d: Data, ctx: dict[str, object]) -> None:
    device = _runtime_device(d)
    ek.memset_zero(ctx["grad_dot"])
    ek.launch(
        _update_gradient_grad_island,
        args=[
            d.nidof,
            d.iqfrc_smooth,
            d.iqfrc_constraint,
            ctx["Ma"],
            d.dof_islandid,
            ctx["done"],
            ctx["grad"],
            ctx["grad_dot"],
        ],
        device=device,
        dim=(int(d.nworld), int(m.nv)),
    )
    support.solve_m_island(
        m,
        d,
        ctx["Mgrad"],
        ctx["grad"],
        d.nidof,
        d.map_idof2dof,
    )


def _init_search_island_dense(m: Model, d: Data, ctx: dict[str, object]) -> None:
    ek.memset_zero(ctx["search_dot"])
    ek.launch(
        _solve_init_search_island,
        args=[
            d.nidof,
            ctx["Mgrad"],
            d.dof_islandid,
            ctx["done"],
            ctx["search"],
            ctx["search_dot"],
        ],
        device=_runtime_device(d),
        dim=(int(d.nworld), int(m.nv)),
    )


def _linesearch_island(m: Model, d: Data, ctx: dict[str, object]) -> None:
    device = _runtime_device(d)
    _mul_m_island_dense(m, d, ctx["search"], ctx["done"], ctx["mv"], check_skip=True)
    ek.launch(
        _linesearch_jv_island,
        args=[
            int(bool(m.is_sparse)),
            d.nefc,
            d.nidof,
            d.island_idofadr,
            d.island_nv,
            int(d.njmax),
            d.efc.iJ_rownnz,
            d.efc.iJ_rowadr,
            d.efc.iJ_colind,
            d.efc.iJ,
            ctx["search"],
            d.efc_islandid,
            ctx["done"],
            ctx["jv"],
        ],
        device=device,
        dim=(int(d.nworld), int(d.njmax)),
    )
    ek.launch(
        _linesearch_kernel_island,
        args=[
            m.opt.tolerance,
            m.opt.ls_tolerance,
            int(m.opt.ls_iterations),
            m.opt.impratio_invsqrt,
            m.stat.meaninertia,
            d.nefc,
            d.nisland,
            d.contact.friction,
            d.contact.dim,
            d.contact.efc_address,
            d.nidof,
            d.island_nv,
            d.island_ne,
            d.island_nf,
            d.island_efcadr,
            d.island_nefc,
            d.map_efc2iefc,
            int(d.njmax),
            d.nacon,
            d.island_idofadr,
            d.efc.itype,
            d.efc.iid,
            d.efc.iD,
            d.efc.ifrictionloss,
            ctx["Jaref"],
            ctx["jv"],
            ctx["mv"],
            ctx["search"],
            d.iqfrc_smooth,
            ctx["Ma"],
            ctx["search_dot"],
            ctx["gauss"],
            ctx["done"],
            ctx["alpha"],
        ],
        device=device,
        dim=(int(d.nworld), int(m.ntree)),
    )
    ek.launch(
        _linesearch_qacc_ma_island,
        args=[
            d.nidof,
            ctx["search"],
            ctx["mv"],
            ctx["alpha"],
            d.dof_islandid,
            ctx["done"],
            d.iqacc,
            ctx["Ma"],
        ],
        device=device,
        dim=(int(d.nworld), int(m.nv)),
    )
    ek.launch(
        _linesearch_jaref_island,
        args=[
            d.nefc,
            int(d.njmax),
            ctx["jv"],
            ctx["alpha"],
            d.efc_islandid,
            ctx["done"],
            ctx["Jaref"],
        ],
        device=device,
        dim=(int(d.nworld), int(d.njmax)),
    )


def _solver_iteration_island_dense_newton(m: Model, d: Data, ctx: dict[str, object]) -> None:
    _linesearch_island(m, d, ctx)
    _update_constraint_island(m, d, ctx)
    _update_gradient_incremental_island(m, d, ctx)
    ek.memset_zero(ctx["search_dot"])
    ek.launch(
        _solve_search_update_island,
        args=[
            int(m.opt.solver),
            d.nidof,
            ctx["Mgrad"],
            ctx["search"],
            ctx["beta"],
            d.dof_islandid,
            ctx["done"],
            ctx["search"],
            ctx["search_dot"],
        ],
        device=_runtime_device(d),
        dim=(int(d.nworld), int(m.nv)),
    )
    ek.memset_zero(d.solver_niter)
    ek.launch(
        _solve_done_island,
        args=[
            m.opt.tolerance,
            int(m.opt.iterations),
            m.stat.meaninertia,
            d.nisland,
            d.island_nv,
            ctx["grad_dot"],
            ctx["cost"],
            ctx["prev_cost"],
            ctx["done"],
            d.solver_niter,
            ctx["done"],
            ctx["solver_niter"],
            ctx["nsolving"],
        ],
        device=_runtime_device(d),
        dim=(int(d.nworld), int(m.ntree)),
    )


def _solver_iteration_island_dense_cg(m: Model, d: Data, ctx: dict[str, object]) -> None:
    device = _runtime_device(d)
    _linesearch_island(m, d, ctx)
    ek.launch(
        _solve_prev_grad_Mgrad_island,
        args=[
            d.nidof,
            ctx["grad"],
            ctx["Mgrad"],
            d.dof_islandid,
            ctx["done"],
            ctx["prev_grad"],
            ctx["prev_Mgrad"],
        ],
        device=device,
        dim=(int(d.nworld), int(m.nv)),
    )
    _update_constraint_island(m, d, ctx)
    _update_gradient_island(m, d, ctx)
    ek.launch(
        _solve_beta_island_zero,
        args=[
            d.nisland,
            ctx["beta"],
            ctx["beta_den"],
        ],
        device=device,
        dim=(int(d.nworld), int(m.ntree)),
    )
    ek.launch(
        _solve_beta_island_accumulate,
        args=[
            d.nidof,
            d.dof_islandid,
            ctx["grad"],
            ctx["Mgrad"],
            ctx["prev_grad"],
            ctx["prev_Mgrad"],
            ctx["done"],
            ctx["beta"],
            ctx["beta_den"],
        ],
        device=device,
        dim=(int(d.nworld), int(m.nv)),
    )
    ek.launch(
        _solve_beta_island_finalize,
        args=[
            d.nisland,
            ctx["beta"],
            ctx["beta_den"],
            ctx["done"],
            ctx["beta"],
        ],
        device=device,
        dim=(int(d.nworld), int(m.ntree)),
    )
    ek.memset_zero(ctx["search_dot"])
    ek.launch(
        _solve_search_update_island,
        args=[
            int(m.opt.solver),
            d.nidof,
            ctx["Mgrad"],
            ctx["search"],
            ctx["beta"],
            d.dof_islandid,
            ctx["done"],
            ctx["search"],
            ctx["search_dot"],
        ],
        device=device,
        dim=(int(d.nworld), int(m.nv)),
    )
    ek.memset_zero(d.solver_niter)
    ek.launch(
        _solve_done_island,
        args=[
            m.opt.tolerance,
            int(m.opt.iterations),
            m.stat.meaninertia,
            d.nisland,
            d.island_nv,
            ctx["grad_dot"],
            ctx["cost"],
            ctx["prev_cost"],
            ctx["done"],
            d.solver_niter,
            ctx["done"],
            ctx["solver_niter"],
            ctx["nsolving"],
        ],
        device=device,
        dim=(int(d.nworld), int(m.ntree)),
    )


def _solve_island_dense_newton_core(m: Model, d: Data, ctx: _SolverContext) -> _SolverContext:
    _init_context_island_dense_newton(m, d, ctx)
    _init_search_island_dense(m, d, ctx)
    _run_solver_iterations(m, d, ctx, lambda: _solver_iteration_island_dense_newton(m, d, ctx))
    return ctx


def _solve_island_dense_newton(m: Model, d: Data) -> _SolverContext:
    return _solve_island_dense_newton_core(m, d, _create_island_solver_context(m, d))


def _solve_island_dense_cg_core(m: Model, d: Data, ctx: _SolverContext) -> _SolverContext:
    _init_context_island_dense(m, d, ctx)
    _update_gradient_island(m, d, ctx)
    _init_search_island_dense(m, d, ctx)
    _run_solver_iterations(m, d, ctx, lambda: _solver_iteration_island_dense_cg(m, d, ctx))
    return ctx


def _solve_island_dense_cg(m: Model, d: Data) -> _SolverContext:
    return _solve_island_dense_cg_core(m, d, _create_island_solver_context(m, d))


def _init_context_island(
    m: Model,
    d: Data,
    ctx: dict[str, object],
    nsolving: object | None = None,
) -> None:
    """Initialize the reference island solver context."""
    if nsolving is not None:
        ctx["nsolving"] = nsolving
    if int(m.opt.solver) == int(mj_types.SolverType.NEWTON):
        _init_context_island_dense_newton(m, d, ctx)
    else:
        _init_context_island_dense(m, d, ctx)


def _solver_iteration(m: Model, d: Data, ctx: dict[str, object], nsolving: object | None = None) -> None:
    """Run one dense solver iteration using the selected solver type."""
    if nsolving is not None:
        ctx["nsolving"] = nsolving
    if int(m.opt.solver) == int(mj_types.SolverType.NEWTON):
        _solver_iteration_dense_newton(m, d, ctx)
    else:
        _solver_iteration_dense_cg(m, d, ctx)


def _solver_iteration_island(m: Model, d: Data, ctx: dict[str, object], nsolving: object | None = None) -> None:
    """Run one island solver iteration using the selected solver type."""
    if nsolving is not None:
        ctx["nsolving"] = nsolving
    if int(m.opt.solver) == int(mj_types.SolverType.NEWTON):
        _solver_iteration_island_dense_newton(m, d, ctx)
    else:
        _solver_iteration_island_dense_cg(m, d, ctx)


def _solve_island(m: Model, d: Data, ctx: _SolverContext) -> _SolverContext:
    """Solve the island branch with the reference owner name."""
    if int(m.opt.solver) == int(mj_types.SolverType.NEWTON):
        return _solve_island_dense_newton_core(m, d, ctx)
    return _solve_island_dense_cg_core(m, d, ctx)


def _cholesky_factorize_solve(
    m: Model,
    d: Data,
    ctx: dict[str, object] | _SolverContext,
    skip_unchanged: bool = False,
) -> None:
    """Cholesky factorize ctx.h and solve for Mgrad."""
    _factor_solve_dense_newton(m, d, ctx, skip_unchanged=skip_unchanged)


def _cholesky_factorize_solve_island_flow(
    m: Model,
    d: Data,
    ctx: _SolverContext,
    skip_unchanged: bool = False,
) -> None:
    """Update an island Newton Hessian through the formal Cholesky route."""
    del skip_unchanged
    _update_gradient_incremental_island(m, d, ctx)


@ek.func
def _safe_div_solver(x: ek.float32, y: ek.float32) -> ek.float32:
    denom = y
    if y == ek.float32(0.0):
        denom = ek.float32(MJ_MINVAL)
    return x / denom


@ek.func
def _in_bracket(x: ek.vec3, y: ek.vec3) -> bool:
    return (x[1] < y[1] and y[1] < 0.0) or (x[1] > y[1] and y[1] > 0.0)


@ek.func
def _line_search_iterative_reduce_vec3_tree(
    cost: ek.intrinsic.local_array[ek.float32],
    grad: ek.intrinsic.local_array[ek.float32],
    hess: ek.intrinsic.local_array[ek.float32],
    lane_count: int,
) -> ek.vec3:
    step = 1
    # The reduction inputs are bounded by the local arrays (512 entries).  A
    # fixed upper bound avoids a device while loop while retaining the runtime
    # lane-count condition for smaller models.
    for _ in range(10):
        if step < lane_count:
            stride = step * 2
            lane_count_inner = (lane_count - step + stride - 1) // stride
            for lane_index in range(lane_count_inner):
                lane = lane_index * stride
                cost[lane] = cost[lane] + cost[lane + step]
                grad[lane] = grad[lane] + grad[lane + step]
                hess[lane] = hess[lane] + hess[lane + step]
            step = stride
    return ek.vec3(cost[0], grad[0], hess[0])


@ek.func
def _eval_pt(quad: ek.vec3, alpha: ek.float32) -> ek.vec3:
    aq2 = alpha * quad[2]
    return ek.vec3(
        alpha * aq2 + alpha * quad[1] + quad[0],
        2.0 * aq2 + quad[1],
        2.0 * quad[2],
    )


@ek.func
def _eval_cost(quad: ek.vec3, alpha: ek.float32) -> ek.float32:
    return alpha * alpha * quad[2] + alpha * quad[1] + quad[0]


@ek.func
def _eval_pt_3alphas(
    quad: ek.vec3,
    lo_alpha: ek.float32,
    hi_alpha: ek.float32,
    mid_alpha: ek.float32,
) -> tuple[ek.vec3, ek.vec3, ek.vec3]:
    return _eval_pt(quad, lo_alpha), _eval_pt(quad, hi_alpha), _eval_pt(quad, mid_alpha)


@ek.func
def _eval_pt_direct_cost_alpha_zero(jaref: ek.float32, d: ek.float32) -> ek.float32:
    return 0.5 * d * jaref * jaref


@ek.func
def _active_check(tid: int, threshold: int) -> ek.float32:
    if tid >= threshold:
        return 0.0
    return 1.0


@ek.func
def _state_check(D: ek.float32, state: int) -> ek.float32:
    if state == ConstraintState.QUADRATIC:
        return D
    return 0.0


@ek.func
def _eval_pt_direct_alpha_zero(jaref: ek.float32, jv: ek.float32, d: ek.float32) -> ek.vec3:
    jvD = jv * d
    return ek.vec3(0.5 * d * jaref * jaref, jvD * jaref, jv * jvD)


@ek.func
def _eval_pt_direct(jaref: ek.float32, jv: ek.float32, d: ek.float32, alpha: ek.float32) -> ek.vec3:
    x = jaref + alpha * jv
    jvD = jv * d
    return ek.vec3(0.5 * d * x * x, jvD * x, jv * jvD)


@ek.func
def _eval_pt_direct_3alphas(
    jaref: ek.float32,
    jv: ek.float32,
    d: ek.float32,
    lo_alpha: ek.float32,
    hi_alpha: ek.float32,
    mid_alpha: ek.float32,
) -> tuple[ek.vec3, ek.vec3, ek.vec3]:
    return (
        _eval_pt_direct(jaref, jv, d, lo_alpha),
        _eval_pt_direct(jaref, jv, d, hi_alpha),
        _eval_pt_direct(jaref, jv, d, mid_alpha),
    )


@ek.func
def _eval_pt_direct_shifted(jaref: ek.float32, jv: ek.float32, d: ek.float32, alpha: ek.float32, offset: ek.float32) -> ek.vec3:
    jvD = jv * d
    hessian = jv * jvD
    alpha_h = alpha * hessian
    return ek.vec3(alpha * (jvD * jaref + 0.5 * alpha_h) + offset, jvD * jaref + alpha_h, hessian)


@ek.func
def _eval_pt_direct_shifted_3alphas(
    jaref: ek.float32,
    jv: ek.float32,
    d: ek.float32,
    lo_alpha: ek.float32,
    hi_alpha: ek.float32,
    mid_alpha: ek.float32,
    offset: ek.float32,
) -> tuple[ek.vec3, ek.vec3, ek.vec3]:
    jvD = jv * d
    grad0 = jvD * jaref
    hessian = jv * jvD
    lo_ah = lo_alpha * hessian
    hi_ah = hi_alpha * hessian
    mid_ah = mid_alpha * hessian
    return (
        ek.vec3(lo_alpha * (grad0 + 0.5 * lo_ah) + offset, grad0 + lo_ah, hessian),
        ek.vec3(hi_alpha * (grad0 + 0.5 * hi_ah) + offset, grad0 + hi_ah, hessian),
        ek.vec3(mid_alpha * (grad0 + 0.5 * mid_ah) + offset, grad0 + mid_ah, hessian),
    )


@ek.func
def _shift_cost(pt: ek.vec3, cost0: ek.float32) -> ek.vec3:
    return ek.vec3(pt[0] - cost0, pt[1], pt[2])


@ek.func
def _eval_frictionloss_pt(x: ek.float32, f: ek.float32, rf: ek.float32, jv: ek.float32, d: ek.float32) -> ek.vec3:
    if -rf < x and x < rf:
        jvD = jv * d
        return ek.vec3(0.5 * d * x * x, jvD * x, jv * jvD)
    if x <= -rf:
        return ek.vec3(f * (-0.5 * rf - x), -f * jv, 0.0)
    return ek.vec3(f * (-0.5 * rf + x), f * jv, 0.0)


@ek.func
def _eval_frictionloss_cost(x: ek.float32, f: ek.float32, rf: ek.float32, d: ek.float32) -> ek.float32:
    if -rf < x and x < rf:
        return 0.5 * d * x * x
    if x <= -rf:
        return f * (-0.5 * rf - x)
    return f * (-0.5 * rf + x)


@ek.func
def _eval_frictionloss_pt_one(
    x: ek.float32,
    f: ek.float32,
    rf: ek.float32,
    half_d: ek.float32,
    jvD: ek.float32,
    hessian: ek.float32,
    f_jv: ek.float32,
) -> ek.vec3:
    if -rf < x and x < rf:
        return ek.vec3(half_d * x * x, jvD * x, hessian)
    if x <= -rf:
        return ek.vec3(f * (ek.float32(-0.5) * rf - x), -f_jv, ek.float32(0.0))
    return ek.vec3(f * (ek.float32(-0.5) * rf + x), f_jv, ek.float32(0.0))


@ek.func
def _eval_frictionloss_pt_3alphas(
    x_lo: ek.float32,
    x_hi: ek.float32,
    x_mid: ek.float32,
    f: ek.float32,
    rf: ek.float32,
    jv: ek.float32,
    d: ek.float32,
) -> tuple[ek.vec3, ek.vec3, ek.vec3]:
    jvD = jv * d
    half_d = ek.float32(0.5) * d
    hessian = jv * jvD
    f_jv = f * jv
    return (
        _eval_frictionloss_pt_one(x_lo, f, rf, half_d, jvD, hessian, f_jv),
        _eval_frictionloss_pt_one(x_hi, f, rf, half_d, jvD, hessian, f_jv),
        _eval_frictionloss_pt_one(x_mid, f, rf, half_d, jvD, hessian, f_jv),
    )


@ek.func
def _eval_elliptic(mu: ek.float32, quad: ek.vec3, quad1: ek.vec3, quad2: ek.vec3, alpha: ek.float32) -> ek.vec3:
    u0 = quad1[0]
    v0 = quad1[1]
    uu = quad1[2]
    uv = quad2[0]
    vv = quad2[1]
    dm = quad2[2]
    N = u0 + alpha * v0
    Tsqr = uu + alpha * (ek.float32(2.0) * uv + alpha * vv)
    out = ek.vec3(ek.float32(0.0), ek.float32(0.0), ek.float32(0.0))

    if Tsqr <= ek.float32(0.0):
        if N < ek.float32(0.0):
            out = _eval_pt(quad, alpha)
    else:
        T = ek.math.sqrt(Tsqr)
        if N >= mu * T:
            out = ek.vec3(ek.float32(0.0), ek.float32(0.0), ek.float32(0.0))
        elif mu * N + T <= ek.float32(0.0):
            out = _eval_pt(quad, alpha)
        else:
            N1 = v0
            # Reuse the shared numerator without changing the reference
            # divisions, so the cone derivatives stay bit-comparable.
            uv_alpha = uv + alpha * vv
            T1 = uv_alpha / T
            T2 = vv / T - uv_alpha * T1 / (T * T)
            diff = N - mu * T
            slope = N1 - mu * T1
            out = ek.vec3(
                ek.float32(0.5) * dm * diff * diff,
                dm * diff * slope,
                dm * (slope * slope + diff * (-mu * T2)),
            )
    return out


@ek.func
def _eval_elliptic_cost(mu: ek.float32, quad: ek.vec3, quad1: ek.vec3, quad2: ek.vec3, alpha: ek.float32) -> ek.float32:
    N = quad1[0] + alpha * quad1[1]
    Tsqr = quad1[2] + alpha * (ek.float32(2.0) * quad2[0] + alpha * quad2[1])
    cost = ek.float32(0.0)
    if Tsqr <= ek.float32(0.0):
        if N < ek.float32(0.0):
            cost = _eval_pt(quad, alpha)[0]
    else:
        T = ek.math.sqrt(Tsqr)
        if N >= mu * T:
            cost = ek.float32(0.0)
        elif mu * N + T <= ek.float32(0.0):
            cost = _eval_pt(quad, alpha)[0]
        else:
            diff = N - mu * T
            cost = ek.float32(0.5) * quad2[2] * diff * diff
    return cost


@ek.func
def _rescale(nv: int, meaninertia: ek.float32, value: ek.float32) -> ek.float32:
    return value / (meaninertia * ek.float32(nv))


@ek.func
def _island_asleep(
    ntree: int,
    worldid: int,
    islandid: int,
    tree_awake_in: ek.array2d[ek.int32],
    tree_island_in: ek.array2d[ek.int32],
) -> int:
    treeid = 0
    while treeid < ntree:
        if tree_island_in[worldid, treeid] == islandid:
            if tree_awake_in[worldid, treeid] == 1:
                return 0
        treeid += 1
    return 1


@ek.func
def _min_int(a: int, b: int) -> int:
    if a < b:
        return a
    return b


@ek.func
def _state_weight(D: ek.float32, state: int) -> ek.float32:
    if state == ConstraintState.QUADRATIC:
        return D
    return ek.float32(0.0)


@ek.func
def _u_at(idx: int, u0: ek.float32, u1: ek.float32, u2: ek.float32, u3: ek.float32, u4: ek.float32, u5: ek.float32) -> ek.float32:
    out = u0
    if idx == 1:
        out = u1
    elif idx == 2:
        out = u2
    elif idx == 3:
        out = u3
    elif idx == 4:
        out = u4
    elif idx == 5:
        out = u5
    return out


@ek.func
def _hcone(
    dim1id: int,
    dim2id: int,
    mu: ek.float32,
    mu2: ek.float32,
    n: ek.float32,
    t: ek.float32,
    ttt: ek.float32,
    dm: ek.float32,
    fri: vec5,
    u0: ek.float32,
    u1: ek.float32,
    u2: ek.float32,
    u3: ek.float32,
    u4: ek.float32,
    u5: ek.float32,
) -> ek.float32:
    ui = _u_at(dim1id, u0, u1, u2, u3, u4, u5)
    uj = _u_at(dim2id, u0, u1, u2, u3, u4, u5)
    hcone = ek.float32(0.0)
    if dim1id == 0 and dim2id == 0:
        hcone = ek.float32(1.0)
    elif dim1id == 0:
        hcone = -_safe_div_solver(mu, t) * uj
    elif dim2id == 0:
        hcone = -_safe_div_solver(mu, t) * ui
    else:
        hcone = mu * _safe_div_solver(n, ttt) * ui * uj
        if dim1id == dim2id:
            hcone = hcone + mu2 - mu * _safe_div_solver(n, t)

    fri1 = mu
    if dim1id > 0:
        fri1 = fri[dim1id - 1]
    fri2 = mu
    if dim2id > 0:
        fri2 = fri[dim2id - 1]
    return hcone * dm * fri1 * fri2


@ek.func
def _contact_tangent_u(
    condim: int,
    conid: int,
    wid: int,
    contact_efc_address_in: ek.array2d[ek.int32],
    contact_friction_in: ek.array[vec5],
    Jaref_in: ek.array2d[ek.float32],
) -> tuple[ek.float32, ek.float32, ek.float32, ek.float32, ek.float32, ek.float32]:
    fri = contact_friction_in[conid]
    u1 = ek.float32(0.0)
    u2 = ek.float32(0.0)
    u3 = ek.float32(0.0)
    u4 = ek.float32(0.0)
    u5 = ek.float32(0.0)
    tt = ek.float32(0.0)
    # MuJoCo contact dimensions are bounded by six.  A fixed loop lets the
    # device compiler unroll this small helper while retaining the runtime
    # condition for all supported contact types.
    for j in range(1, 6):
        if j < condim:
            efcidj = contact_efc_address_in[conid, j]
            if efcidj < 0:
                # A contact may be only partially allocated when the EFC
                # capacity is exhausted.  Its missing tangent rows are
                # represented by -1 and must not be used as array indices.
                return u1, u2, u3, u4, u5, tt
            uj = Jaref_in[wid, efcidj] * fri[j - 1]
            if j == 1:
                u1 = uj
            elif j == 2:
                u2 = uj
            elif j == 3:
                u3 = uj
            elif j == 4:
                u4 = uj
            elif j == 5:
                u5 = uj
            tt = tt + uj * uj
    return u1, u2, u3, u4, u5, tt




@ek.func
def _eval_constraint(
    is_equality: bool,
    is_friction: bool,
    is_elliptic: bool,
    jaref: ek.float32,
    D: ek.float32,
    frictionloss: ek.float32,
    efcid: int,
    efcid0: int,
    jaref0: ek.float32,
    D0: ek.float32,
    mu: ek.float32,
    ufrictionj: ek.float32,
    TT: ek.float32,
) -> ek.vec3:
    if is_equality:
        force = -D * jaref
        cost = ek.float32(0.5) * D * jaref * jaref
        return ek.vec3(force, ek.float32(1.0), cost)

    if is_friction:
        rf = _safe_div_solver(frictionloss, D)
        if jaref <= -rf:
            return ek.vec3(
                frictionloss,
                ek.float32(2.0),
                -frictionloss * (ek.float32(0.5) * rf + jaref),
            )
        if jaref >= rf:
            return ek.vec3(
                -frictionloss,
                ek.float32(3.0),
                -frictionloss * (ek.float32(0.5) * rf - jaref),
            )
        return ek.vec3(-D * jaref, ek.float32(1.0), ek.float32(0.5) * D * jaref * jaref)

    if is_elliptic:
        N = jaref0 * mu
        T = ek.float32(0.0)
        if TT > ek.float32(0.0):
            T = ek.math.sqrt(TT)

        if (N >= mu * T) or ((T <= ek.float32(0.0)) and (N >= ek.float32(0.0))):
            return ek.vec3(0.0, ek.float32(0.0), 0.0)
        if (mu * N + T <= ek.float32(0.0)) or ((T <= ek.float32(0.0)) and (N < ek.float32(0.0))):
            return ek.vec3(-D * jaref, ek.float32(1.0), ek.float32(0.5) * D * jaref * jaref)

        dm = _safe_div_solver(D0, mu * mu * (ek.float32(1.0) + mu * mu))
        nmt = N - mu * T
        force_normal = -dm * nmt * mu
        if efcid == efcid0:
            return ek.vec3(force_normal, ek.float32(4.0), ek.float32(0.5) * dm * nmt * nmt)
        force_tangent = -_safe_div_solver(force_normal, T) * ufrictionj
        return ek.vec3(force_tangent, ek.float32(4.0), 0.0)

    if jaref >= ek.float32(0.0):
        return ek.vec3(0.0, ek.float32(0.0), 0.0)
    return ek.vec3(-D * jaref, ek.float32(1.0), ek.float32(0.5) * D * jaref * jaref)


@ek.func
def _line_search_iterative_quad_elliptic(
    efcid: int,
    worldid: int,
    impratio_invsqrt: ek.float32,
    nacon: int,
    contact_friction_in: ek.array[vec5],
    contact_dim_in: ek.array[ek.int32],
    contact_efc_address_in: ek.array2d[ek.int32],
    efc_type_in: ek.array2d[ek.int32],
    efc_id_in: ek.array2d[ek.int32],
    efc_D_in: ek.array2d[ek.float32],
    ctx_Jaref_out: ek.array2d[ek.float32],
    ctx_jv_out: ek.array2d[ek.float32],
    ctx_quad_out: ek.array2d[ek.vec3],
) -> int:
    if efc_type_in[worldid, efcid] != ConstraintType.CONTACT_ELLIPTIC:
        return 0
    conid = efc_id_in[worldid, efcid]
    if conid < 0 or conid >= nacon:
        return 0
    efcid0 = contact_efc_address_in[conid, 0]
    if efcid0 < 0 or efcid != efcid0:
        return 0

    jaref0 = ctx_Jaref_out[worldid, efcid]
    jv0 = ctx_jv_out[worldid, efcid]
    d0 = efc_D_in[worldid, efcid]
    jvD = jv0 * d0
    quad = ek.vec3(ek.float32(0.5) * jaref0 * jaref0 * d0, jvD * jaref0, ek.float32(0.5) * jv0 * jvD)
    friction = contact_friction_in[conid]
    mu = friction[0] * impratio_invsqrt
    u0 = jaref0 * mu
    v0 = jv0 * mu
    uu = ek.float32(0.0)
    uv = ek.float32(0.0)
    vv = ek.float32(0.0)

    condim = contact_dim_in[conid]
    if condim == 3:
        # Three-dimensional cones are common, so avoid looping over the
        # unused fourth through sixth tangent slots.  Other contact
        # dimensions retain the bounded generic path below.
        efcid1 = contact_efc_address_in[conid, 1]
        efcid2 = contact_efc_address_in[conid, 2]
        if efcid1 < 0 or efcid2 < 0:
            return 0
        jv1 = ctx_jv_out[worldid, efcid1]
        jaref1 = ctx_Jaref_out[worldid, efcid1]
        d1 = efc_D_in[worldid, efcid1]
        DJ1 = d1 * jaref1
        quad = quad + ek.vec3(
            ek.float32(0.5) * jaref1 * DJ1,
            jv1 * DJ1,
            ek.float32(0.5) * jv1 * d1 * jv1,
        )
        friction1 = friction[0]
        u1 = jaref1 * friction1
        v1 = jv1 * friction1
        uu = uu + u1 * u1
        uv = uv + u1 * v1
        vv = vv + v1 * v1
        jv2 = ctx_jv_out[worldid, efcid2]
        jaref2 = ctx_Jaref_out[worldid, efcid2]
        d2 = efc_D_in[worldid, efcid2]
        DJ2 = d2 * jaref2
        quad = quad + ek.vec3(
            ek.float32(0.5) * jaref2 * DJ2,
            jv2 * DJ2,
            ek.float32(0.5) * jv2 * d2 * jv2,
        )
        friction2 = friction[1]
        u2 = jaref2 * friction2
        v2 = jv2 * friction2
        uu = uu + u2 * u2
        uv = uv + u2 * v2
        vv = vv + v2 * v2
    else:
        # Contact dimensions are bounded by six.  A bounded loop gives MUSA
        # a fixed trip count while retaining every valid MuJoCo contact type.
        for j in range(1, 6):
            if j < condim:
                efcidj = contact_efc_address_in[conid, j]
                if efcidj < 0:
                    return 0
                jvj = ctx_jv_out[worldid, efcidj]
                jarefj = ctx_Jaref_out[worldid, efcidj]
                dj = efc_D_in[worldid, efcidj]
                DJj = dj * jarefj
                quad = quad + ek.vec3(
                    ek.float32(0.5) * jarefj * DJj,
                    jvj * DJj,
                    ek.float32(0.5) * jvj * dj * jvj,
                )
                frictionj = friction[j - 1]
                uj = jarefj * frictionj
                vj = jvj * frictionj
                uu = uu + uj * uj
                uv = uv + uj * vj
                vv = vv + vj * vj

    ctx_quad_out[worldid, efcid] = quad
    efcid1 = contact_efc_address_in[conid, 1]
    if efcid1 < 0:
        return 0
    ctx_quad_out[worldid, efcid1] = ek.vec3(u0, v0, uu)
    mu2 = mu * mu
    efcid2 = contact_efc_address_in[conid, 2]
    if efcid2 < 0:
        return 0
    ctx_quad_out[worldid, efcid2] = ek.vec3(
        uv,
        vv,
        _safe_div_solver(d0, mu2 * (ek.float32(1.0) + mu2)),
    )
    return 0


@ek.func
def _eval_elliptic_cost_island(
    opt_impratio_invsqrt: ek.float32,
    contact_friction_in: ek.array[vec5],
    contact_dim_in: ek.array[ek.int32],
    contact_efc_address_in: ek.array2d[ek.int32],
    map_efc2iefc_in: ek.array2d[ek.int32],
    alpha: ek.float32,
    conid: int,
    iefc_D_in: ek.array2d[ek.float32],
    Jaref_in: ek.array2d[ek.float32],
    jv_in: ek.array2d[ek.float32],
    worldid: int,
) -> ek.vec3:
    zero = ek.vec3(ek.float32(0.0), ek.float32(0.0), ek.float32(0.0))
    dim = contact_dim_in[conid]
    friction = contact_friction_in[conid]
    mu = friction[0] * opt_impratio_invsqrt

    efcid0_global = contact_efc_address_in[conid, 0]
    if efcid0_global < 0:
        return zero
    ic0 = map_efc2iefc_in[worldid, efcid0_global]
    if ic0 < 0:
        return zero
    d0 = iefc_D_in[worldid, ic0]
    jaref0 = Jaref_in[worldid, ic0]
    jv0 = jv_in[worldid, ic0]

    jvD = jv0 * d0
    quad = ek.vec3(ek.float32(0.5) * jaref0 * jaref0 * d0, jvD * jaref0, ek.float32(0.5) * jv0 * jvD)
    u0 = jaref0 * mu
    v0 = jv0 * mu
    uu = ek.float32(0.0)
    uv = ek.float32(0.0)
    vv = ek.float32(0.0)

    for j in range(1, 6):
        if j < dim:
            efcidj_global = contact_efc_address_in[conid, j]
            if efcidj_global < 0:
                return zero
            icj = map_efc2iefc_in[worldid, efcidj_global]
            if icj < 0:
                return zero
            jarefj = Jaref_in[worldid, icj]
            jvj = jv_in[worldid, icj]
            dj = iefc_D_in[worldid, icj]
            DJj = dj * jarefj
            quad = quad + ek.vec3(
                ek.float32(0.5) * jarefj * DJj,
                jvj * DJj,
                ek.float32(0.5) * jvj * dj * jvj,
            )

            frictionj = friction[j - 1]
            uj = jarefj * frictionj
            vj = jvj * frictionj
            uu = uu + uj * uj
            uv = uv + uj * vj
            vv = vv + vj * vj

    mu2 = mu * mu
    dm = _safe_div_solver(d0, mu2 * (ek.float32(1.0) + mu2))
    quad1 = ek.vec3(u0, v0, uu)
    quad2 = ek.vec3(uv, vv, dm)
    return _eval_elliptic(mu, quad, quad1, quad2, alpha)


@ek.func
def _efc_eval_pyramidal(
    efcid: int,
    alpha: ek.float32,
    ne: int,
    nf: int,
    D: ek.float32,
    frictionloss: ek.float32,
    jaref: ek.float32,
    jv: ek.float32,
) -> ek.vec3:
    if efcid >= ne + nf:
        x = ek.math.fma(alpha, jv, jaref)
        quad0 = _eval_pt_direct_cost_alpha_zero(jaref, D)
        cost0 = ek.where(jaref < ek.float32(0.0), quad0, ek.float32(0.0))
        if x < ek.float32(0.0):
            return _eval_pt_direct_shifted(jaref, jv, D, alpha, quad0 - cost0)
        return ek.vec3(-cost0, ek.float32(0.0), ek.float32(0.0))
    if efcid >= ne:
        rf = _safe_div_solver(frictionloss, D)
        x = ek.math.fma(alpha, jv, jaref)
        return _shift_cost(
            _eval_frictionloss_pt(x, frictionloss, rf, jv, D),
            _eval_frictionloss_cost(jaref, frictionloss, rf, D),
        )
    return _eval_pt_direct_shifted(jaref, jv, D, alpha, ek.float32(0.0))


@ek.func
def _efc_eval_3alphas_pyramidal(
    efcid: int,
    lo_alpha: ek.float32,
    hi_alpha: ek.float32,
    mid_alpha: ek.float32,
    ne: int,
    nf: int,
    D: ek.float32,
    frictionloss: ek.float32,
    jaref: ek.float32,
    jv: ek.float32,
) -> tuple[ek.vec3, ek.vec3, ek.vec3]:
    if efcid >= ne + nf:
        x_lo = ek.math.fma(lo_alpha, jv, jaref)
        x_hi = ek.math.fma(hi_alpha, jv, jaref)
        x_mid = ek.math.fma(mid_alpha, jv, jaref)
        quad0 = _eval_pt_direct_cost_alpha_zero(jaref, D)
        cost0 = ek.where(jaref < ek.float32(0.0), quad0, ek.float32(0.0))
        offset = quad0 - cost0
        inactive = ek.vec3(-cost0, ek.float32(0.0), ek.float32(0.0))
        r_lo = inactive
        r_hi = inactive
        r_mid = inactive
        if x_lo < ek.float32(0.0):
            r_lo = _eval_pt_direct_shifted(jaref, jv, D, lo_alpha, offset)
        if x_hi < ek.float32(0.0):
            r_hi = _eval_pt_direct_shifted(jaref, jv, D, hi_alpha, offset)
        if x_mid < ek.float32(0.0):
            r_mid = _eval_pt_direct_shifted(jaref, jv, D, mid_alpha, offset)
        return (r_lo, r_hi, r_mid)
    if efcid >= ne:
        x_lo = ek.math.fma(lo_alpha, jv, jaref)
        x_hi = ek.math.fma(hi_alpha, jv, jaref)
        x_mid = ek.math.fma(mid_alpha, jv, jaref)
        rf = _safe_div_solver(frictionloss, D)
        cost0 = _eval_frictionloss_cost(jaref, frictionloss, rf, D)
        r_lo, r_hi, r_mid = _eval_frictionloss_pt_3alphas(x_lo, x_hi, x_mid, frictionloss, rf, jv, D)
        return (_shift_cost(r_lo, cost0), _shift_cost(r_hi, cost0), _shift_cost(r_mid, cost0))
    r_lo, r_hi, r_mid = _eval_pt_direct_shifted_3alphas(
        jaref,
        jv,
        D,
        lo_alpha,
        hi_alpha,
        mid_alpha,
        ek.float32(0.0),
    )
    return (r_lo, r_hi, r_mid)


@ek.func
def _efc_eval_iterative(
    is_elliptic: int,
    efcid: int,
    worldid: int,
    alpha: ek.float32,
    ne: int,
    nf: int,
    impratio_invsqrt: ek.float32,
    nacon: int,
    contact_friction_in: ek.array[vec5],
    contact_efc_address_in: ek.array2d[ek.int32],
    efc_type_in: ek.array2d[ek.int32],
    efc_id_in: ek.array2d[ek.int32],
    efc_D_in: ek.array2d[ek.float32],
    efc_frictionloss_in: ek.array2d[ek.float32],
    ctx_Jaref_out: ek.array2d[ek.float32],
    ctx_jv_out: ek.array2d[ek.float32],
    ctx_quad_out: ek.array2d[ek.vec3],
) -> ek.vec3:
    if is_elliptic != 0 and efcid >= ne + nf and efc_type_in[worldid, efcid] == ConstraintType.CONTACT_ELLIPTIC:
        conid = efc_id_in[worldid, efcid]
        if conid >= 0 and conid < nacon:
            efcid0 = contact_efc_address_in[conid, 0]
            if efcid0 >= 0 and efcid == efcid0:
                friction = contact_friction_in[conid]
                mu = friction[0] * impratio_invsqrt
                efcid1 = contact_efc_address_in[conid, 1]
                efcid2 = contact_efc_address_in[conid, 2]
                if efcid1 >= 0 and efcid2 >= 0:
                    return _shift_cost(
                        _eval_elliptic(
                            mu,
                            ctx_quad_out[worldid, efcid],
                            ctx_quad_out[worldid, efcid1],
                            ctx_quad_out[worldid, efcid2],
                            alpha,
                        ),
                        _eval_elliptic_cost(
                            mu,
                            ctx_quad_out[worldid, efcid],
                            ctx_quad_out[worldid, efcid1],
                            ctx_quad_out[worldid, efcid2],
                            ek.float32(0.0),
                        ),
                    )
        return ek.vec3(ek.float32(0.0), ek.float32(0.0), ek.float32(0.0))
    jaref = ctx_Jaref_out[worldid, efcid]
    jv = ctx_jv_out[worldid, efcid]
    D = efc_D_in[worldid, efcid]
    return _efc_eval_pyramidal(
        efcid,
        alpha,
        ne,
        nf,
        D,
        efc_frictionloss_in[worldid, efcid],
        jaref,
        jv,
    )


@ek.func
def _efc_eval_3alphas_iterative(
    is_elliptic: int,
    efcid: int,
    worldid: int,
    lo_alpha: ek.float32,
    hi_alpha: ek.float32,
    mid_alpha: ek.float32,
    ne: int,
    nf: int,
    impratio_invsqrt: ek.float32,
    nacon: int,
    contact_friction_in: ek.array[vec5],
    contact_efc_address_in: ek.array2d[ek.int32],
    efc_type_in: ek.array2d[ek.int32],
    efc_id_in: ek.array2d[ek.int32],
    efc_D_in: ek.array2d[ek.float32],
    efc_frictionloss_in: ek.array2d[ek.float32],
    ctx_Jaref_out: ek.array2d[ek.float32],
    ctx_jv_out: ek.array2d[ek.float32],
    ctx_quad_out: ek.array2d[ek.vec3],
) -> tuple[ek.vec3, ek.vec3, ek.vec3]:
    zero = ek.vec3(ek.float32(0.0), ek.float32(0.0), ek.float32(0.0))
    if is_elliptic != 0 and efcid >= ne + nf and efc_type_in[worldid, efcid] == ConstraintType.CONTACT_ELLIPTIC:
        conid = efc_id_in[worldid, efcid]
        if conid >= 0 and conid < nacon:
            efcid0 = contact_efc_address_in[conid, 0]
            if efcid0 >= 0 and efcid == efcid0:
                friction = contact_friction_in[conid]
                mu = friction[0] * impratio_invsqrt
                efcid1 = contact_efc_address_in[conid, 1]
                efcid2 = contact_efc_address_in[conid, 2]
                if efcid1 >= 0 and efcid2 >= 0:
                    quad = ctx_quad_out[worldid, efcid]
                    quad1 = ctx_quad_out[worldid, efcid1]
                    quad2 = ctx_quad_out[worldid, efcid2]
                    cost0 = _eval_elliptic_cost(mu, quad, quad1, quad2, ek.float32(0.0))
                    return (
                        _shift_cost(_eval_elliptic(mu, quad, quad1, quad2, lo_alpha), cost0),
                        _shift_cost(_eval_elliptic(mu, quad, quad1, quad2, hi_alpha), cost0),
                        _shift_cost(_eval_elliptic(mu, quad, quad1, quad2, mid_alpha), cost0),
                    )
        return (zero, zero, zero)
    jaref = ctx_Jaref_out[worldid, efcid]
    jv = ctx_jv_out[worldid, efcid]
    D = efc_D_in[worldid, efcid]
    r_lo, r_hi, r_mid = _efc_eval_3alphas_pyramidal(
        efcid,
        lo_alpha,
        hi_alpha,
        mid_alpha,
        ne,
        nf,
        D,
        efc_frictionloss_in[worldid, efcid],
        jaref,
        jv,
    )
    return (r_lo, r_hi, r_mid)


@ek.func
def _compute_efc_eval_pt_pyramidal(
    efcid: int,
    alpha: ek.float32,
    ne: int,
    nf: int,
    efc_D: ek.float32,
    efc_frictionloss: ek.array[ek.float32],
    ctx_Jaref: ek.float32,
    ctx_jv: ek.float32,
) -> ek.vec3:
    return _efc_eval_pyramidal(
        efcid,
        alpha,
        ne,
        nf,
        efc_D,
        efc_frictionloss[efcid],
        ctx_Jaref,
        ctx_jv,
    )


@ek.func
def _compute_efc_eval_pt_alpha_zero_pyramidal(
    efcid: int,
    ne: int,
    nf: int,
    efc_D: ek.float32,
    efc_frictionloss: ek.array[ek.float32],
    ctx_Jaref: ek.float32,
    ctx_jv: ek.float32,
) -> ek.vec3:
    if efcid >= ne + nf:
        if ctx_Jaref < 0.0:
            return _eval_pt_direct_alpha_zero(ctx_Jaref, ctx_jv, efc_D)
        return ek.vec3(0.0, 0.0, 0.0)
    if efcid >= ne:
        frictionloss = efc_frictionloss[efcid]
        rf = _safe_div_solver(frictionloss, efc_D)
        return _eval_frictionloss_pt(ctx_Jaref, frictionloss, rf, ctx_jv, efc_D)
    return _eval_pt_direct_alpha_zero(ctx_Jaref, ctx_jv, efc_D)


@ek.func
def _compute_efc_eval_pt_3alphas_pyramidal(
    efcid: int,
    lo_alpha: ek.float32,
    hi_alpha: ek.float32,
    mid_alpha: ek.float32,
    ne: int,
    nf: int,
    efc_D: ek.float32,
    efc_frictionloss: ek.array[ek.float32],
    ctx_Jaref: ek.float32,
    ctx_jv: ek.float32,
) -> tuple[ek.vec3, ek.vec3, ek.vec3]:
    return _efc_eval_3alphas_pyramidal(
        efcid,
        lo_alpha,
        hi_alpha,
        mid_alpha,
        ne,
        nf,
        efc_D,
        efc_frictionloss[efcid],
        ctx_Jaref,
        ctx_jv,
    )


@ek.func
def _compute_efc_eval_pt_elliptic(
    efcid: int,
    alpha: ek.float32,
    ne: int,
    nf: int,
    impratio_invsqrt: ek.float32,
    efc_type: int,
    efc_D_in: ek.array[ek.float32],
    efc_frictionloss: ek.array[ek.float32],
    ctx_Jaref: ek.float32,
    ctx_jv: ek.float32,
    ctx_quad: ek.vec3,
    contact_friction: vec5,
    efc_address0: int,
    quad1: ek.vec3,
    quad2: ek.vec3,
) -> ek.vec3:
    if efcid >= ne + nf and efc_type == ConstraintType.CONTACT_ELLIPTIC:
        if efcid != efc_address0:
            return ek.vec3(0.0, 0.0, 0.0)
        mu = contact_friction[0] * impratio_invsqrt
        cost0 = _eval_elliptic_cost(mu, ctx_quad, quad1, quad2, 0.0)
        return _shift_cost(_eval_elliptic(mu, ctx_quad, quad1, quad2, alpha), cost0)
    D = efc_D_in[efcid]
    if efcid >= ne + nf:
        quad0 = _eval_pt_direct_cost_alpha_zero(ctx_Jaref, D)
        cost0 = ek.where(ctx_Jaref < 0.0, quad0, 0.0)
        if ctx_Jaref + alpha * ctx_jv < 0.0:
            return _eval_pt_direct_shifted(ctx_Jaref, ctx_jv, D, alpha, quad0 - cost0)
        return ek.vec3(-cost0, 0.0, 0.0)
    if efcid >= ne:
        f = efc_frictionloss[efcid]
        rf = _safe_div_solver(f, D)
        return _shift_cost(
            _eval_frictionloss_pt(ctx_Jaref + alpha * ctx_jv, f, rf, ctx_jv, D),
            _eval_frictionloss_cost(ctx_Jaref, f, rf, D),
        )
    return _eval_pt_direct_shifted(ctx_Jaref, ctx_jv, D, alpha, 0.0)


@ek.func
def _compute_efc_eval_pt_alpha_zero_elliptic(
    efcid: int,
    ne: int,
    nf: int,
    impratio_invsqrt: ek.float32,
    efc_type: int,
    efc_D_in: ek.array[ek.float32],
    efc_frictionloss: ek.array[ek.float32],
    ctx_Jaref: ek.float32,
    ctx_jv: ek.float32,
    ctx_quad: ek.vec3,
    contact_friction: vec5,
    efc_address0: int,
    quad1: ek.vec3,
    quad2: ek.vec3,
) -> ek.vec3:
    if efcid >= ne + nf and efc_type == ConstraintType.CONTACT_ELLIPTIC:
        if efcid != efc_address0:
            return ek.vec3(0.0, 0.0, 0.0)
        mu = contact_friction[0] * impratio_invsqrt
        return _eval_elliptic(mu, ctx_quad, quad1, quad2, 0.0)
    D = efc_D_in[efcid]
    if efcid >= ne + nf:
        if ctx_Jaref < 0.0:
            return _eval_pt_direct_alpha_zero(ctx_Jaref, ctx_jv, D)
        return ek.vec3(0.0, 0.0, 0.0)
    if efcid >= ne:
        f = efc_frictionloss[efcid]
        return _eval_frictionloss_pt(ctx_Jaref, f, _safe_div_solver(f, D), ctx_jv, D)
    return _eval_pt_direct_alpha_zero(ctx_Jaref, ctx_jv, D)


@ek.func
def _compute_efc_eval_pt_3alphas_elliptic(
    efcid: int,
    lo_alpha: ek.float32,
    hi_alpha: ek.float32,
    mid_alpha: ek.float32,
    ne: int,
    nf: int,
    impratio_invsqrt: ek.float32,
    efc_type: int,
    efc_D_in: ek.array[ek.float32],
    efc_frictionloss: ek.array[ek.float32],
    ctx_Jaref: ek.float32,
    ctx_jv: ek.float32,
    ctx_quad: ek.vec3,
    contact_friction: vec5,
    efc_address0: int,
    quad1: ek.vec3,
    quad2: ek.vec3,
) -> tuple[ek.vec3, ek.vec3, ek.vec3]:
    if efcid >= ne + nf and efc_type == ConstraintType.CONTACT_ELLIPTIC:
        if efcid != efc_address0:
            zero = ek.vec3(0.0, 0.0, 0.0)
            return zero, zero, zero
        mu = contact_friction[0] * impratio_invsqrt
        cost0 = _eval_elliptic_cost(mu, ctx_quad, quad1, quad2, 0.0)
        return (
            _shift_cost(_eval_elliptic(mu, ctx_quad, quad1, quad2, lo_alpha), cost0),
            _shift_cost(_eval_elliptic(mu, ctx_quad, quad1, quad2, hi_alpha), cost0),
            _shift_cost(_eval_elliptic(mu, ctx_quad, quad1, quad2, mid_alpha), cost0),
        )
    D = efc_D_in[efcid]
    if efcid >= ne + nf:
        quad0 = _eval_pt_direct_cost_alpha_zero(ctx_Jaref, D)
        cost0 = ek.where(ctx_Jaref < 0.0, quad0, 0.0)
        offset = quad0 - cost0
        inactive = ek.vec3(-cost0, 0.0, 0.0)
        x_lo = ctx_Jaref + lo_alpha * ctx_jv
        x_hi = ctx_Jaref + hi_alpha * ctx_jv
        x_mid = ctx_Jaref + mid_alpha * ctx_jv
        lo = inactive
        hi = inactive
        mid = inactive
        if x_lo < 0.0:
            lo = _eval_pt_direct_shifted(ctx_Jaref, ctx_jv, D, lo_alpha, offset)
        if x_hi < 0.0:
            hi = _eval_pt_direct_shifted(ctx_Jaref, ctx_jv, D, hi_alpha, offset)
        if x_mid < 0.0:
            mid = _eval_pt_direct_shifted(ctx_Jaref, ctx_jv, D, mid_alpha, offset)
        return lo, hi, mid
    if efcid >= ne:
        f = efc_frictionloss[efcid]
        rf = _safe_div_solver(f, D)
        cost0 = _eval_frictionloss_cost(ctx_Jaref, f, rf, D)
        lo, hi, mid = _eval_frictionloss_pt_3alphas(
            ctx_Jaref + lo_alpha * ctx_jv,
            ctx_Jaref + hi_alpha * ctx_jv,
            ctx_Jaref + mid_alpha * ctx_jv,
            f,
            rf,
            ctx_jv,
            D,
        )
        return _shift_cost(lo, cost0), _shift_cost(hi, cost0), _shift_cost(mid, cost0)
    return _eval_pt_direct_shifted_3alphas(
        ctx_Jaref,
        ctx_jv,
        D,
        lo_alpha,
        hi_alpha,
        mid_alpha,
        0.0,
    )


@ek.func
def _line_search_iterative_eval_alpha(
    is_elliptic: int,
    block_dim_in: int,
    quad_gauss: ek.vec3,
    alpha: ek.float32,
    worldid: int,
    ne: int,
    nf: int,
    nefc: int,
    impratio_invsqrt: ek.float32,
    nacon: int,
    contact_friction_in: ek.array[vec5],
    contact_efc_address_in: ek.array2d[ek.int32],
    efc_type_in: ek.array2d[ek.int32],
    efc_id_in: ek.array2d[ek.int32],
    efc_D_in: ek.array2d[ek.float32],
    efc_frictionloss_in: ek.array2d[ek.float32],
    ctx_Jaref_out: ek.array2d[ek.float32],
    ctx_jv_out: ek.array2d[ek.float32],
    ctx_quad_out: ek.array2d[ek.vec3],
) -> ek.vec3:
    lane_cost = ek.intrinsic.local_array(ek.float32, 512)
    lane_grad = ek.intrinsic.local_array(ek.float32, 512)
    lane_hess = ek.intrinsic.local_array(ek.float32, 512)
    for lane in range(block_dim_in):
        local = ek.vec3(ek.float32(0.0), ek.float32(0.0), ek.float32(0.0))
        for efc_step in range((nefc + block_dim_in - 1) // block_dim_in):
            efcid = lane + efc_step * block_dim_in
            if efcid < nefc:
                local = local + _efc_eval_iterative(
                    is_elliptic,
                    efcid,
                    worldid,
                    alpha,
                    ne,
                    nf,
                    impratio_invsqrt,
                    nacon,
                    contact_friction_in,
                    contact_efc_address_in,
                    efc_type_in,
                    efc_id_in,
                    efc_D_in,
                    efc_frictionloss_in,
                    ctx_Jaref_out,
                    ctx_jv_out,
                    ctx_quad_out,
                )
        lane_cost[lane] = local[0]
        lane_grad[lane] = local[1]
        lane_hess[lane] = local[2]
    return _eval_pt(quad_gauss, alpha) + _line_search_iterative_reduce_vec3_tree(
        lane_cost,
        lane_grad,
        lane_hess,
        block_dim_in,
    )


@ek.func
def _line_search_iterative_eval_3alphas(
    is_elliptic: int,
    block_dim_in: int,
    quad_gauss: ek.vec3,
    lo_alpha: ek.float32,
    hi_alpha: ek.float32,
    mid_alpha: ek.float32,
    worldid: int,
    ne: int,
    nf: int,
    nefc: int,
    impratio_invsqrt: ek.float32,
    nacon: int,
    contact_friction_in: ek.array[vec5],
    contact_efc_address_in: ek.array2d[ek.int32],
    efc_type_in: ek.array2d[ek.int32],
    efc_id_in: ek.array2d[ek.int32],
    efc_D_in: ek.array2d[ek.float32],
    efc_frictionloss_in: ek.array2d[ek.float32],
    ctx_Jaref_out: ek.array2d[ek.float32],
    ctx_jv_out: ek.array2d[ek.float32],
    ctx_quad_out: ek.array2d[ek.vec3],
) -> tuple[ek.vec3, ek.vec3, ek.vec3]:
    lo_cost = ek.intrinsic.local_array(ek.float32, 512)
    lo_grad = ek.intrinsic.local_array(ek.float32, 512)
    lo_hess = ek.intrinsic.local_array(ek.float32, 512)
    hi_cost = ek.intrinsic.local_array(ek.float32, 512)
    hi_grad = ek.intrinsic.local_array(ek.float32, 512)
    hi_hess = ek.intrinsic.local_array(ek.float32, 512)
    mid_cost = ek.intrinsic.local_array(ek.float32, 512)
    mid_grad = ek.intrinsic.local_array(ek.float32, 512)
    mid_hess = ek.intrinsic.local_array(ek.float32, 512)
    for lane in range(block_dim_in):
        local_lo = ek.vec3(ek.float32(0.0), ek.float32(0.0), ek.float32(0.0))
        local_hi = ek.vec3(ek.float32(0.0), ek.float32(0.0), ek.float32(0.0))
        local_mid = ek.vec3(ek.float32(0.0), ek.float32(0.0), ek.float32(0.0))
        for efc_step in range((nefc + block_dim_in - 1) // block_dim_in):
            efcid = lane + efc_step * block_dim_in
            if efcid < nefc:
                r_lo, r_hi, r_mid = _efc_eval_3alphas_iterative(
                    is_elliptic,
                    efcid,
                    worldid,
                    lo_alpha,
                    hi_alpha,
                    mid_alpha,
                    ne,
                    nf,
                    impratio_invsqrt,
                    nacon,
                    contact_friction_in,
                    contact_efc_address_in,
                    efc_type_in,
                    efc_id_in,
                    efc_D_in,
                    efc_frictionloss_in,
                    ctx_Jaref_out,
                    ctx_jv_out,
                    ctx_quad_out,
                )
                local_lo = local_lo + r_lo
                local_hi = local_hi + r_hi
                local_mid = local_mid + r_mid
        lo_cost[lane] = local_lo[0]
        lo_grad[lane] = local_lo[1]
        lo_hess[lane] = local_lo[2]
        hi_cost[lane] = local_hi[0]
        hi_grad[lane] = local_hi[1]
        hi_hess[lane] = local_hi[2]
        mid_cost[lane] = local_mid[0]
        mid_grad[lane] = local_mid[1]
        mid_hess[lane] = local_mid[2]
    total_lo = _eval_pt(quad_gauss, lo_alpha) + _line_search_iterative_reduce_vec3_tree(lo_cost, lo_grad, lo_hess, block_dim_in)
    total_hi = _eval_pt(quad_gauss, hi_alpha) + _line_search_iterative_reduce_vec3_tree(hi_cost, hi_grad, hi_hess, block_dim_in)
    total_mid = _eval_pt(quad_gauss, mid_alpha) + _line_search_iterative_reduce_vec3_tree(mid_cost, mid_grad, mid_hess, block_dim_in)
    return (total_lo, total_hi, total_mid)


@ek.kernel
def _solve_init_search(
    ctx_Mgrad_in: ek.array2d[ek.float32],
    ctx_search_out: ek.array2d[ek.float32],
    ctx_search_dot_out: ek.array[ek.float32],
):
    worldid, dofid = ek.tid()
    search = -ctx_Mgrad_in[worldid, dofid]
    ctx_search_out[worldid, dofid] = search
    ek.intrinsic.atomic_add(ctx_search_dot_out, worldid, search * search)


@ek.kernel
def _solve_search_update(
    opt_solver: int,
    ctx_Mgrad_in: ek.array2d[ek.float32],
    ctx_search_in: ek.array2d[ek.float32],
    ctx_beta_in: ek.array[ek.float32],
    ctx_done_in: ek.array[bool],
    ctx_search_out: ek.array2d[ek.float32],
    ctx_search_dot_out: ek.array[ek.float32],
):
    worldid, dofid = ek.tid()
    if ctx_done_in[worldid]:
        return
    search = -ctx_Mgrad_in[worldid, dofid]
    if opt_solver == SolverType.CG:
        search = search + ctx_beta_in[worldid] * ctx_search_in[worldid, dofid]
    ctx_search_out[worldid, dofid] = search
    ek.intrinsic.atomic_add(ctx_search_dot_out, worldid, search * search)


@ek.kernel
def _solve_search_update_newton_tiled(
    opt_solver: int,
    nv: int,
    ctx_Mgrad_in: ek.array2d[ek.float32],
    ctx_search_in: ek.array2d[ek.float32],
    ctx_beta_in: ek.array[ek.float32],
    ctx_done_in: ek.array[bool],
    ctx_search_out: ek.array2d[ek.float32],
    ctx_search_dot_out: ek.array[ek.float32],
):
    wid = ek.tid()
    lane = ek.intrinsic.local_id()
    tile_group = ek.tile.group_size()
    shared_dot = ek.intrinsic.shared_array(ek.float32, 256)
    if ctx_done_in[wid]:
        if lane == 0:
            ctx_search_dot_out[wid] = ek.float32(0.0)
        return
    beta = ctx_beta_in[wid]
    local = ek.float32(0.0)
    num_steps = (nv - lane + tile_group - 1) // tile_group
    for step in range(num_steps):
        dofid = lane + step * tile_group
        if dofid < nv:
            mgrad = ctx_Mgrad_in[wid, dofid]
            search = -mgrad
            if opt_solver == SolverType.CG:
                search = search + beta * ctx_search_in[wid, dofid]
            ctx_search_out[wid, dofid] = search
            local = local + search * search
    if lane < tile_group:
        shared_dot[lane] = local
    ek.intrinsic.syncthreads()
    if lane == 0:
        total = ek.float32(0.0)
        for reduced in range(tile_group):
            total = total + shared_dot[reduced]
        ctx_search_dot_out[wid] = total


@ek.kernel
def _solve_zero_search_dot(ctx_done_in: ek.array[bool], ctx_search_dot_out: ek.array[ek.float32]):
    worldid = ek.tid()
    if ctx_done_in[worldid]:
        return
    ctx_search_dot_out[worldid] = 0.0


@ek.kernel
def _solve_beta_zero(ctx_beta_num_out: ek.array[ek.float32], ctx_beta_den_out: ek.array[ek.float32]):
    worldid = ek.tid()
    ctx_beta_num_out[worldid] = 0.0
    ctx_beta_den_out[worldid] = 0.0


@ek.kernel
def _solve_init_efc(solver_niter_out: ek.array[ek.int32], ctx_search_dot_out: ek.array[ek.float32], ctx_done_out: ek.array[bool]):
    worldid = ek.tid()
    solver_niter_out[worldid] = 0
    ctx_search_dot_out[worldid] = 0.0
    ctx_done_out[worldid] = False


@ek.kernel
def _solve_init_efc_graph(
    solver_niter_out: ek.array[ek.int32],
    ctx_search_dot_out: ek.array[ek.float32],
    ctx_grad_dot_out: ek.array[ek.float32],
    ctx_done_out: ek.array[bool],
    nsolving_out: ek.array[ek.int32],
    nworld: int,
):
    worldid = ek.tid()
    solver_niter_out[worldid] = 0
    ctx_search_dot_out[worldid] = 0.0
    ctx_grad_dot_out[worldid] = 0.0
    ctx_done_out[worldid] = False
    if worldid == 0:
        nsolving_out[0] = nworld


@ek.kernel
def _solve_init_search_island(
    nidof_in: ek.array[ek.int32],
    Mgrad_in: ek.array2d[ek.float32],
    idof_islandid_in: ek.array2d[ek.int32],
    island_done_in: ek.array2d[bool],
    search_out: ek.array2d[ek.float32],
    island_search_dot_out: ek.array2d[ek.float32],
):
    worldid, idofid = ek.tid()
    if idofid >= nidof_in[worldid]:
        return
    islandid = idof_islandid_in[worldid, idofid]
    if islandid >= 0 and not island_done_in[worldid, islandid]:
        search = -Mgrad_in[worldid, idofid]
        search_out[worldid, idofid] = search
        ek.intrinsic.atomic_add(island_search_dot_out[worldid], islandid, search * search)


@ek.kernel
def _solve_beta_island_zero(
    nisland_in: ek.array[ek.int32],
    island_beta_num_out: ek.array2d[ek.float32],
    island_beta_den_out: ek.array2d[ek.float32],
):
    worldid, islandid = ek.tid()
    if islandid >= nisland_in[worldid]:
        return
    island_beta_num_out[worldid, islandid] = 0.0
    island_beta_den_out[worldid, islandid] = 0.0


@ek.kernel
def _linesearch_zero_jv(nefc_in: ek.array[ek.int32], ctx_done_in: ek.array[bool], ctx_jv_out: ek.array2d[ek.float32]):
    worldid, efcid = ek.tid()
    if ctx_done_in[worldid] or efcid >= nefc_in[worldid]:
        return
    ctx_jv_out[worldid, efcid] = 0.0


@ek.kernel
def _solve_init_efc_island(
    nworld: int,
    island_dim: int,
    ntree: int,
    enable_sleep: int,
    nisland_in: ek.array[ek.int32],
    tree_awake_in: ek.array2d[ek.int32],
    tree_island_in: ek.array2d[ek.int32],
    island_cost_out: ek.array2d[ek.float32],
    island_search_dot_out: ek.array2d[ek.float32],
    island_done_out: ek.array2d[bool],
    island_solver_niter_out: ek.array2d[ek.int32],
    nsolving_out: ek.array[ek.int32],
):
    wid, islandid = ek.tid()
    if wid >= nworld or islandid >= island_dim:
        return
    if islandid >= nisland_in[wid]:
        return

    asleep = 0
    if enable_sleep != 0:
        asleep = _island_asleep(ntree, wid, islandid, tree_awake_in, tree_island_in)
    island_cost_out[wid, islandid] = 0.0
    island_search_dot_out[wid, islandid] = 0.0
    island_done_out[wid, islandid] = asleep == 1
    island_solver_niter_out[wid, islandid] = 0
    if asleep == 0:
        ek.intrinsic.atomic_add(nsolving_out, 0, 1)


@ek.kernel
def _solve_done(
    nv: int,
    opt_tolerance: ek.array[ek.float32],
    opt_iterations: int,
    stat_meaninertia: ek.array[ek.float32],
    ctx_grad_dot_in: ek.array[ek.float32],
    ctx_improvement_in: ek.array[ek.float32],
    ctx_done_in: ek.array[bool],
    solver_niter_out: ek.array[ek.int32],
    nsolving_out: ek.array[ek.int32],
    ctx_done_out: ek.array[bool],
):
    wid = ek.tid()
    if ctx_done_in[wid]:
        return

    solver_niter_out[wid] = solver_niter_out[wid] + 1
    tolerance = opt_tolerance[wid % opt_tolerance.shape[0]]
    meaninertia = stat_meaninertia[wid % stat_meaninertia.shape[0]]
    improvement = _rescale(nv, meaninertia, ctx_improvement_in[wid])
    gradient = _rescale(nv, meaninertia, ek.math.sqrt(ctx_grad_dot_in[wid]))
    done = improvement < tolerance or gradient < tolerance
    if done or solver_niter_out[wid] == opt_iterations:
        ctx_done_out[wid] = True
        ek.intrinsic.atomic_sub(nsolving_out, 0, 1)
    ctx_grad_dot_in[wid] = 0.0


@ek.kernel
def _solve_done_island(
    opt_tolerance: ek.array[ek.float32],
    opt_iterations: int,
    stat_meaninertia: ek.array[ek.float32],
    nisland_in: ek.array[ek.int32],
    island_nv_in: ek.array2d[ek.int32],
    island_grad_dot_in: ek.array2d[ek.float32],
    island_cost_in: ek.array2d[ek.float32],
    island_prev_cost_in: ek.array2d[ek.float32],
    island_done_in: ek.array2d[bool],
    solver_niter_out: ek.array[ek.int32],
    island_done_out: ek.array2d[bool],
    island_solver_niter_out: ek.array2d[ek.int32],
    nsolving_out: ek.array[ek.int32],
):
    wid, islandid = ek.tid()
    nworld = island_done_in.shape[0]
    island_dim = island_done_in.shape[1]
    if wid >= nworld or islandid >= island_dim:
        return
    if islandid >= nisland_in[wid]:
        return

    niter = island_solver_niter_out[wid, islandid]
    if not island_done_in[wid, islandid]:
        island_solver_niter_out[wid, islandid] = niter + 1
        niter = island_solver_niter_out[wid, islandid]
        inv = island_nv_in[wid, islandid]
        tolerance = opt_tolerance[wid % opt_tolerance.shape[0]]
        meaninertia = stat_meaninertia[wid % stat_meaninertia.shape[0]]
        improvement = _rescale(inv, meaninertia, island_prev_cost_in[wid, islandid] - island_cost_in[wid, islandid])
        gradient = _rescale(inv, meaninertia, ek.math.sqrt(island_grad_dot_in[wid, islandid]))
        done = improvement < tolerance or gradient < tolerance
        if done or niter >= opt_iterations:
            island_done_out[wid, islandid] = True
            ek.intrinsic.atomic_sub(nsolving_out, 0, 1)
    ek.intrinsic.atomic_max(solver_niter_out, wid, niter)


@ek.kernel
def _update_constraint_init_cost(
    cost_in: ek.array[ek.float32],
    done_in: ek.array[bool],
    gauss_out: ek.array[ek.float32],
    cost_out: ek.array[ek.float32],
    prev_cost_out: ek.array[ek.float32],
):
    tid = ek.tid()
    if done_in[tid]:
        return
    prev_cost_out[tid] = cost_in[tid]
    cost_out[tid] = 0.0
    gauss_out[tid] = 0.0


@ek.kernel
def _update_constraint_efc(
    track_changes: int,
    opt_impratio_invsqrt: ek.array[ek.float32],
    ne_in: ek.array[ek.int32],
    nf_in: ek.array[ek.int32],
    nefc_in: ek.array[ek.int32],
    contact_friction_in: ek.array[vec5],
    contact_dim_in: ek.array[ek.int32],
    contact_efc_address_in: ek.array2d[ek.int32],
    efc_type_in: ek.array2d[ek.int32],
    efc_id_in: ek.array2d[ek.int32],
    efc_D_in: ek.array2d[ek.float32],
    efc_frictionloss_in: ek.array2d[ek.float32],
    nacon_in: ek.array[ek.int32],
    ctx_Jaref_in: ek.array2d[ek.float32],
    ctx_done_in: ek.array[bool],
    efc_force_out: ek.array2d[ek.float32],
    efc_state_out: ek.array2d[ek.int32],
    changed_ids_out: ek.array2d[ek.int32],
    changed_count_out: ek.array[ek.int32],
):
    wid, efcid = ek.tid()
    if efcid >= nefc_in[wid]:
        return
    if ctx_done_in[wid]:
        return

    old_quad = False
    if track_changes != 0:
        old_quad = efc_state_out[wid, efcid] == ConstraintState.QUADRATIC

    D = efc_D_in[wid, efcid]
    jaref = ctx_Jaref_in[wid, efcid]
    ne = ne_in[wid]
    nf = nf_in[wid]
    is_equality = efcid < ne
    is_friction = (not is_equality) and (efcid < ne + nf)
    is_elliptic = efc_type_in[wid, efcid] == ConstraintType.CONTACT_ELLIPTIC
    frictionloss = ek.float32(0.0)
    if is_friction:
        frictionloss = efc_frictionloss_in[wid, efcid]

    efcid0 = -1
    jaref0 = ek.float32(0.0)
    D0 = ek.float32(0.0)
    mu = ek.float32(0.0)
    ufrictionj = ek.float32(0.0)
    TT = ek.float32(0.0)

    if is_elliptic:
        conid = efc_id_in[wid, efcid]
        if conid < 0 or conid >= nacon_in[0]:
            return
        efcid0 = contact_efc_address_in[conid, 0]
        if efcid0 < 0:
            return
        dim = contact_dim_in[conid]
        friction = contact_friction_in[conid]
        mu = friction[0] * opt_impratio_invsqrt[wid % opt_impratio_invsqrt.shape[0]]
        jaref0 = ctx_Jaref_in[wid, efcid0]
        D0 = efc_D_in[wid, efcid0]
        j = 1
        while j < dim:
            efcidj = contact_efc_address_in[conid, j]
            if efcidj < 0:
                return
            frictionj = friction[j - 1]
            uj = ctx_Jaref_in[wid, efcidj] * frictionj
            TT = TT + uj * uj
            if efcid == efcidj:
                ufrictionj = uj * frictionj
            j += 1

    res = _eval_constraint(
        is_equality,
        is_friction,
        is_elliptic,
        jaref,
        D,
        frictionloss,
        efcid,
        efcid0,
        jaref0,
        D0,
        mu,
        ufrictionj,
        TT,
    )
    new_state = int(res[1])
    efc_force_out[wid, efcid] = res[0]
    efc_state_out[wid, efcid] = new_state

    if track_changes != 0:
        new_quad = new_state == ConstraintState.QUADRATIC
        if old_quad != new_quad:
            idx = ek.intrinsic.atomic_add(changed_count_out, wid, 1)
            changed_ids_out[wid, idx] = efcid


@ek.kernel
def _update_constraint_efc_island(
    opt_impratio_invsqrt: ek.array[ek.float32],
    nefc_in: ek.array[ek.int32],
    contact_friction_in: ek.array[vec5],
    contact_dim_in: ek.array[ek.int32],
    contact_efc_address_in: ek.array2d[ek.int32],
    island_nefc_in: ek.array2d[ek.int32],
    island_ne_in: ek.array2d[ek.int32],
    island_nf_in: ek.array2d[ek.int32],
    island_efcadr_in: ek.array2d[ek.int32],
    map_efc2iefc_in: ek.array2d[ek.int32],
    njmax_in: int,
    nacon_in: ek.array[ek.int32],
    iefc_type_in: ek.array2d[ek.int32],
    iefc_id_in: ek.array2d[ek.int32],
    iefc_D_in: ek.array2d[ek.float32],
    iefc_frictionloss_in: ek.array2d[ek.float32],
    Jaref_in: ek.array2d[ek.float32],
    iefc_islandid_in: ek.array2d[ek.int32],
    island_done_in: ek.array2d[bool],
    iefc_force_out: ek.array2d[ek.float32],
    iefc_state_out: ek.array2d[ek.int32],
    island_cost_out: ek.array2d[ek.float32],
):
    wid, iefcid = ek.tid()
    if iefcid >= nefc_in[wid] or iefcid >= njmax_in:
        return
    islandid = iefc_islandid_in[wid, iefcid]
    if islandid < 0:
        return
    if island_done_in[wid, islandid]:
        return

    iefcadr = island_efcadr_in[wid, islandid]
    local_iefcid = iefcid - iefcadr
    ine = island_ne_in[wid, islandid]
    inf = island_nf_in[wid, islandid]
    is_equality = local_iefcid < ine
    is_friction = (not is_equality) and (local_iefcid < ine + inf)
    is_elliptic = iefc_type_in[wid, iefcid] == ConstraintType.CONTACT_ELLIPTIC
    D = iefc_D_in[wid, iefcid]
    jaref = Jaref_in[wid, iefcid]
    frictionloss = ek.float32(0.0)
    if is_friction:
        frictionloss = iefc_frictionloss_in[wid, iefcid]

    ic0 = -1
    jaref0 = ek.float32(0.0)
    D0 = ek.float32(0.0)
    mu = ek.float32(0.0)
    ufrictionj = ek.float32(0.0)
    TT = ek.float32(0.0)

    if is_elliptic:
        conid = iefc_id_in[wid, iefcid]
        if conid < 0 or conid >= nacon_in[0]:
            return
        efcid0_global = contact_efc_address_in[conid, 0]
        if efcid0_global < 0:
            return
        ic0 = map_efc2iefc_in[wid, efcid0_global]
        dim = contact_dim_in[conid]
        friction = contact_friction_in[conid]
        mu = friction[0] * opt_impratio_invsqrt[wid % opt_impratio_invsqrt.shape[0]]
        jaref0 = Jaref_in[wid, ic0]
        D0 = iefc_D_in[wid, ic0]
        j = 1
        while j < dim:
            efcidj_global = contact_efc_address_in[conid, j]
            if efcidj_global < 0:
                return
            icj = map_efc2iefc_in[wid, efcidj_global]
            frictionj = friction[j - 1]
            uj = Jaref_in[wid, icj] * frictionj
            TT = TT + uj * uj
            if iefcid == icj:
                ufrictionj = uj * frictionj
            j += 1

    res = _eval_constraint(
        is_equality,
        is_friction,
        is_elliptic,
        jaref,
        D,
        frictionloss,
        iefcid,
        ic0,
        jaref0,
        D0,
        mu,
        ufrictionj,
        TT,
    )
    iefc_force_out[wid, iefcid] = res[0]
    iefc_state_out[wid, iefcid] = int(res[1])
    cost = res[2]
    if cost != 0.0:
        cost_row = island_cost_out[wid]
        ek.intrinsic.atomic_add(cost_row, islandid, cost)


@ek.kernel
def _update_constraint_init_qfrc_constraint_dense(
    nefc_in: ek.array[ek.int32],
    efc_J_in: ek.array3d[ek.float32],
    efc_force_in: ek.array2d[ek.float32],
    njmax_in: int,
    ctx_done_in: ek.array[bool],
    qfrc_constraint_out: ek.array2d[ek.float32],
):
    worldid, dofid = ek.tid()
    acc = ek.float32(0.0)
    limit = _min_int(njmax_in, nefc_in[worldid])
    efcid = 0
    while efcid < limit:
        acc = acc + efc_J_in[worldid, efcid, dofid] * efc_force_in[worldid, efcid]
        efcid = efcid + 1
    qfrc_constraint_out[worldid, dofid] = acc




@ek.kernel
def _update_constraint_qfrc_sparse_grouped(
    nv: int,
    njmax_in: int,
    nefc_in: ek.array[ek.int32],
    efc_J_rownnz_in: ek.array2d[ek.int32],
    efc_J_rowadr_in: ek.array2d[ek.int32],
    efc_J_colind_in: ek.array3d[ek.int32],
    efc_J_in: ek.array3d[ek.float32],
    efc_force_in: ek.array2d[ek.float32],
    ctx_done_in: ek.array[bool],
    qfrc_constraint_out: ek.array2d[ek.float32],
):
    wid = ek.tid()
    lane = ek.intrinsic.local_id()
    group_size = ek.tile.group_size()
    shared_qfrc = ek.intrinsic.shared_array(ek.float32, 144)
    # Converged worlds keep their last constraint force.  Return before the
    # first barrier so inactive tiles do not need a separate reset launch.
    if ctx_done_in[wid]:
        return

    # A world can report more active constraints than the allocated njmax when
    # its capacity is saturated; clamp before indexing the efc arrays.
    limit = _min_int(njmax_in, nefc_in[wid])
    dof_slots = (nv + group_size - 1) // group_size
    for slot in range(dof_slots):
        dofid = lane + slot * group_size
        if dofid < nv:
            shared_qfrc[dofid] = 0.0
    ek.intrinsic.syncthreads()

    row_slots = (limit + group_size - 1) // group_size
    for slot in range(row_slots):
        efcid = lane + slot * group_size
        if efcid < limit:
            force = efc_force_in[wid, efcid]
            rowadr = efc_J_rowadr_in[wid, efcid]
            rownnz = efc_J_rownnz_in[wid, efcid]
            for offset in range(rownnz):
                sparseid = rowadr + offset
                dofid = efc_J_colind_in[wid, 0, sparseid]
                value = efc_J_in[wid, 0, sparseid] * force
                ek.intrinsic.atomic_add(shared_qfrc, dofid, value)
    ek.intrinsic.syncthreads()

    for slot in range(dof_slots):
        dofid = lane + slot * group_size
        if dofid < nv:
            qfrc_constraint_out[wid, dofid] = shared_qfrc[dofid]


@ek.kernel
def _update_constraint_zero_qfrc_sparse(
    nv: int,
    ctx_done_in: ek.array[bool],
    qfrc_constraint_out: ek.array2d[ek.float32],
):
    """Zero qfrc_constraint for active worlds only.

    The fixed-count solver loop keeps iterating after a world converges, so a
    converged world must keep the constraint force accumulated in its last
    active iteration.  Resetting only active worlds gives the sparse atomic
    accumulation the same semantics as the grouped kernel, which never touches
    converged worlds.
    """
    worldid, dofid = ek.tid()
    if dofid >= nv:
        return
    if ctx_done_in[worldid]:
        return
    qfrc_constraint_out[worldid, dofid] = ek.float32(0.0)


@ek.kernel
def _update_constraint_init_qfrc_constraint_sparse(
    nefc_in: ek.array[ek.int32],
    efc_J_rownnz_in: ek.array2d[ek.int32],
    efc_J_rowadr_in: ek.array2d[ek.int32],
    efc_J_colind_in: ek.array3d[ek.int32],
    efc_J_in: ek.array3d[ek.float32],
    efc_force_in: ek.array2d[ek.float32],
    ctx_done_in: ek.array[bool],
    qfrc_constraint_out: ek.array2d[ek.float32],
):
    worldid, efcid = ek.tid()
    if ctx_done_in[worldid]:
        return
    if efcid >= nefc_in[worldid]:
        return
    force = efc_force_in[worldid, efcid]
    rowadr = efc_J_rowadr_in[worldid, efcid]
    rownnz = efc_J_rownnz_in[worldid, efcid]
    for offset in range(rownnz):
        sparseid = rowadr + offset
        colind = efc_J_colind_in[worldid, 0, sparseid]
        qfrc_row = qfrc_constraint_out[worldid]
        ek.intrinsic.atomic_add(qfrc_row, colind, efc_J_in[worldid, 0, sparseid] * force)




@ek.kernel
def _update_constraint_init_qfrc_constraint_dense_island(
    nefc_in: ek.array[ek.int32],
    nidof_in: ek.array[ek.int32],
    island_nefc_in: ek.array2d[ek.int32],
    island_efcadr_in: ek.array2d[ek.int32],
    njmax_in: int,
    iefc_J_in: ek.array3d[ek.float32],
    iefc_force_in: ek.array2d[ek.float32],
    idof_islandid_in: ek.array2d[ek.int32],
    island_done_in: ek.array2d[bool],
    ifrc_constraint_out: ek.array2d[ek.float32],
):
    worldid, idofid = ek.tid()
    if idofid >= nidof_in[worldid]:
        ifrc_constraint_out[worldid, idofid] = 0.0
        return
    islandid = idof_islandid_in[worldid, idofid]
    if islandid < 0:
        return
    acc = ek.float32(0.0)
    iefc_start = island_efcadr_in[worldid, islandid]
    limit = _min_int(njmax_in, nefc_in[worldid])
    for offset in range(island_nefc_in[worldid, islandid]):
        iefc = iefc_start + offset
        if iefc < limit:
            acc = acc + iefc_J_in[worldid, iefc, idofid] * iefc_force_in[worldid, iefc]
    ifrc_constraint_out[worldid, idofid] = acc


@ek.kernel
def _update_constraint_init_qfrc_constraint_sparse_island(
    nefc_in: ek.array[ek.int32],
    njmax_in: int,
    iefc_J_rownnz_in: ek.array2d[ek.int32],
    iefc_J_rowadr_in: ek.array2d[ek.int32],
    iefc_J_colind_in: ek.array3d[ek.int32],
    iefc_J_in: ek.array3d[ek.float32],
    iefc_force_in: ek.array2d[ek.float32],
    iefc_islandid_in: ek.array2d[ek.int32],
    island_done_in: ek.array2d[bool],
    ifrc_constraint_out: ek.array2d[ek.float32],
):
    worldid, iefcid = ek.tid()
    limit = _min_int(njmax_in, nefc_in[worldid])
    if iefcid >= limit:
        return
    islandid = iefc_islandid_in[worldid, iefcid]
    if islandid >= 0:
        rownnz = iefc_J_rownnz_in[worldid, iefcid]
        rowadr = iefc_J_rowadr_in[worldid, iefcid]
        force = iefc_force_in[worldid, iefcid]
        for k in range(rownnz):
            adr = rowadr + k
            idof = iefc_J_colind_in[worldid, 0, adr]
            ek.intrinsic.atomic_add(ifrc_constraint_out[worldid], idof, iefc_J_in[worldid, 0, adr] * force)


@ek.kernel
def _update_constraint_gauss_cost_island(
    nidof_in: ek.array[ek.int32],
    iacc_in: ek.array2d[ek.float32],
    ifrc_smooth_in: ek.array2d[ek.float32],
    iacc_smooth_in: ek.array2d[ek.float32],
    iMa_in: ek.array2d[ek.float32],
    idof_islandid_in: ek.array2d[ek.int32],
    island_done_in: ek.array2d[bool],
    island_gauss_out: ek.array2d[ek.float32],
    island_cost_out: ek.array2d[ek.float32],
):
    worldid, idof = ek.tid()
    if idof >= nidof_in[worldid]:
        return
    islandid = idof_islandid_in[worldid, idof]
    if islandid >= 0 and not island_done_in[worldid, islandid]:
        dq = iacc_in[worldid, idof] - iacc_smooth_in[worldid, idof]
        df = iMa_in[worldid, idof] - ifrc_smooth_in[worldid, idof]
        gauss = 0.5 * df * dq
        ek.intrinsic.atomic_add(island_gauss_out[worldid], islandid, gauss)
        ek.intrinsic.atomic_add(island_cost_out[worldid], islandid, gauss)


@ek.kernel
def _update_gradient_zero_grad_dot(ctx_done_in: ek.array[bool], ctx_grad_dot_out: ek.array[ek.float32]):
    worldid = ek.tid()
    if ctx_done_in[worldid]:
        return
    ctx_grad_dot_out[worldid] = 0.0


@ek.kernel
def _update_gradient_grad(
    qfrc_smooth_in: ek.array2d[ek.float32],
    qfrc_constraint_in: ek.array2d[ek.float32],
    efc_Ma_in: ek.array2d[ek.float32],
    ctx_done_in: ek.array[bool],
    ctx_grad_out: ek.array2d[ek.float32],
    ctx_grad_dot_out: ek.array[ek.float32],
):
    worldid, dofid = ek.tid()
    if ctx_done_in[worldid]:
        return
    grad = efc_Ma_in[worldid, dofid] - qfrc_smooth_in[worldid, dofid] - qfrc_constraint_in[worldid, dofid]
    ctx_grad_out[worldid, dofid] = grad
    ek.intrinsic.atomic_add(ctx_grad_dot_out, worldid, grad * grad)


@ek.kernel
def _update_gradient_grad_constraint_graph(
    nefc_in: ek.array[ek.int32],
    efc_J_in: ek.array3d[ek.float32],
    efc_force_in: ek.array2d[ek.float32],
    njmax_in: int,
    qfrc_smooth_in: ek.array2d[ek.float32],
    efc_Ma_in: ek.array2d[ek.float32],
    ctx_done_in: ek.array[bool],
    ctx_grad_out: ek.array2d[ek.float32],
    ctx_grad_dot_out: ek.array[ek.float32],
    qfrc_constraint_out: ek.array2d[ek.float32],
):
    worldid, dofid = ek.tid()
    limit = _min_int(njmax_in, nefc_in[worldid])
    qfrc_constraint = ek.float32(0.0)
    for efcid in range(njmax_in):
        if efcid < limit:
            qfrc_constraint = qfrc_constraint + efc_J_in[worldid, efcid, dofid] * efc_force_in[worldid, efcid]
    qfrc_constraint_out[worldid, dofid] = qfrc_constraint
    if ctx_done_in[worldid]:
        return
    grad = efc_Ma_in[worldid, dofid] - qfrc_smooth_in[worldid, dofid] - qfrc_constraint
    ctx_grad_out[worldid, dofid] = grad
    ek.intrinsic.atomic_add(ctx_grad_dot_out, worldid, grad * grad)




@ek.kernel
def _update_gradient_grad_island(
    nidof_in: ek.array[ek.int32],
    ifrc_smooth_in: ek.array2d[ek.float32],
    ifrc_constraint_in: ek.array2d[ek.float32],
    iMa_in: ek.array2d[ek.float32],
    idof_islandid_in: ek.array2d[ek.int32],
    island_done_in: ek.array2d[bool],
    grad_out: ek.array2d[ek.float32],
    island_grad_dot_out: ek.array2d[ek.float32],
):
    worldid, idof = ek.tid()
    if idof >= nidof_in[worldid]:
        return
    islandid = idof_islandid_in[worldid, idof]
    if islandid >= 0 and not island_done_in[worldid, islandid]:
        grad = iMa_in[worldid, idof] - ifrc_smooth_in[worldid, idof] - ifrc_constraint_in[worldid, idof]
        grad_out[worldid, idof] = grad
        ek.intrinsic.atomic_add(island_grad_dot_out[worldid], islandid, grad * grad)


@ek.kernel
def _padding_h(nv: int, ctx_done_in: ek.array[bool], ctx_h_out: ek.array3d[ek.float32]):
    worldid, elementid = ek.tid()
    if ctx_done_in[worldid]:
        return
    if elementid >= ctx_h_out.shape[1] - nv:
        return
    dofid = nv + elementid
    ctx_h_out[worldid, dofid, dofid] = 1.0


@ek.kernel
def _update_gradient_init_h_sparse(
    nv: int,
    M_elemid: ek.array2d[ek.int32],
    M_in: ek.array2d[ek.float32],
    ctx_done_in: ek.array[bool],
    ctx_h_out: ek.array3d[ek.float32],
):
    worldid, row, col = ek.tid()
    if ctx_done_in[worldid] or col < row:
        return
    if row >= nv or col >= nv:
        ctx_h_out[worldid, row, col] = ek.float32(0.0)
        return
    elemid = M_elemid[col, row]
    value = ek.float32(0.0)
    if elemid >= 0:
        value = M_in[worldid, elemid]
    ctx_h_out[worldid, row, col] = value


@ek.kernel
def _update_gradient_h_incremental(
    efc_J_in: ek.array3d[ek.float32],
    efc_D_in: ek.array2d[ek.float32],
    efc_state_in: ek.array2d[ek.int32],
    changed_ids_in: ek.array2d[ek.int32],
    changed_count_in: ek.array[ek.int32],
    ctx_h_out: ek.array3d[ek.float32],
):
    worldid, elementid = ek.tid()
    n_changes = changed_count_in[worldid]
    if n_changes == 0:
        return
    col = (ek.cast(ek.int32, ek.math.sqrt(ek.float32(1.0 + 8.0 * elementid))) - 1) // 2
    row = elementid - (col * (col + 1)) // 2
    delta = ek.float32(0.0)
    for change_idx in range(n_changes):
        efcid = changed_ids_in[worldid, change_idx]
        jrow = efc_J_in[worldid, efcid, row]
        jcol = efc_J_in[worldid, efcid, col]
        if jrow == 0.0 or jcol == 0.0:
            continue
        value = efc_D_in[worldid, efcid] * jrow * jcol
        if efc_state_in[worldid, efcid] != ConstraintState.QUADRATIC:
            value = -value
        delta = delta + value
    if delta != 0.0:
        ctx_h_out[worldid, row, col] = ctx_h_out[worldid, row, col] + delta


@ek.kernel
def _update_gradient_h_incremental_sparse(
    efc_J_rownnz_in: ek.array2d[ek.int32],
    efc_J_rowadr_in: ek.array2d[ek.int32],
    efc_J_colind_in: ek.array3d[ek.int32],
    efc_J_in: ek.array3d[ek.float32],
    efc_D_in: ek.array2d[ek.float32],
    efc_state_in: ek.array2d[ek.int32],
    changed_ids_in: ek.array2d[ek.int32],
    changed_count_in: ek.array[ek.int32],
    ctx_h_out: ek.array3d[ek.float32],
):
    worldid, change_idx = ek.tid()
    if change_idx >= changed_count_in[worldid]:
        return
    efcid = changed_ids_in[worldid, change_idx]
    sign = efc_D_in[worldid, efcid]
    if efc_state_in[worldid, efcid] != ConstraintState.QUADRATIC:
        sign = -sign
    rownnz = efc_J_rownnz_in[worldid, efcid]
    rowadr = efc_J_rowadr_in[worldid, efcid]
    for ii in range(rownnz):
        sparse_i = rowadr + ii
        ji = efc_J_in[worldid, 0, sparse_i]
        row_i = efc_J_colind_in[worldid, 0, sparse_i]
        for jj in range(ii + 1):
            sparse_j = rowadr + jj
            jj_value = efc_J_in[worldid, 0, sparse_j]
            row_j = efc_J_colind_in[worldid, 0, sparse_j]
            if row_i <= row_j:
                ek.intrinsic.atomic_add(ctx_h_out[worldid, row_i], row_j, sign * ji * jj_value)
            else:
                ek.intrinsic.atomic_add(ctx_h_out[worldid, row_j], row_i, sign * ji * jj_value)


@ek.kernel
def _update_gradient_set_h_M_sparse_island(
    M_fullm_i: ek.array[ek.int32],
    M_fullm_j: ek.array[ek.int32],
    M_elemid: ek.array2d[ek.int32],
    M_in: ek.array2d[ek.float32],
    dof_island_in: ek.array2d[ek.int32],
    map_dof2idof_in: ek.array2d[ek.int32],
    island_done_in: ek.array2d[bool],
    ih_out: ek.array3d[ek.float32],
):
    worldid, elementid = ek.tid()
    i_global = M_fullm_i[elementid]
    j_global = M_fullm_j[elementid]
    madr = M_elemid[i_global, j_global]
    if madr < 0:
        return
    island_i = dof_island_in[worldid, i_global]
    island_j = dof_island_in[worldid, j_global]
    if island_i < 0 or island_j < 0 or island_i != island_j or island_done_in[worldid, island_i]:
        return
    idof_i = map_dof2idof_in[worldid, i_global]
    idof_j = map_dof2idof_in[worldid, j_global]
    value = M_in[worldid, madr]
    ih_out[worldid, idof_i, idof_j] = ih_out[worldid, idof_i, idof_j] + value
    if idof_i != idof_j:
        ih_out[worldid, idof_j, idof_i] = ih_out[worldid, idof_j, idof_i] + value


@ek.func
def _packed_upper_index(row: int, col: int, capacity: int) -> int:
    """Packed index of upper-triangular element ``(row, col)`` with ``row <= col``.

    ``row`` is always non-negative here, so the halving is an arithmetic shift:
    Ektro lowers ``// 2`` to ``ek::floor_div`` with a sign fixup, which costs
    several instructions on an inner-loop index computation.
    """
    return row * capacity - ((row * (row - 1)) >> 1) + (col - row)


@ek.kernel
def _JTDAJ_sparse_grouped(
    nv: int,
    njmax_in: int,
    nefc_in: ek.array[ek.int32],
    efc_J_rownnz_in: ek.array2d[ek.int32],
    efc_J_rowadr_in: ek.array2d[ek.int32],
    efc_J_colind_in: ek.array3d[ek.int32],
    efc_J_in: ek.array3d[ek.float32],
    efc_D_in: ek.array2d[ek.float32],
    efc_state_in: ek.array2d[ek.int32],
    ctx_done_in: ek.array[bool],
    h_out: ek.array3d[ek.float32],
):
    """Compute sparse J^T D J with one shared-memory group per world."""
    wid = ek.tid()
    lane = ek.intrinsic.local_id()
    group_size = ek.tile.group_size()
    shared_h = ek.intrinsic.shared_array(ek.float32, 4096)

    matrix_size = nv * nv
    matrix_slots = (matrix_size + group_size - 1) // group_size
    for slot in range(matrix_slots):
        flat = lane + slot * group_size
        if flat < matrix_size:
            row = flat // nv
            col = flat - row * nv
            shared_h[flat] = ek.float32(0.0)
            if col >= row:
                shared_h[flat] = h_out[wid, row, col]
    ek.intrinsic.syncthreads()

    if not ctx_done_in[wid]:
        # Saturated worlds report more active constraints than the allocated
        # njmax; clamp before indexing the efc arrays.
        limit = _min_int(njmax_in, nefc_in[wid])
        row_slots = (limit + group_size - 1) // group_size
        for slot in range(row_slots):
            efcid = lane + slot * group_size
            if efcid < limit:
                D = _state_weight(efc_D_in[wid, efcid], efc_state_in[wid, efcid])
                if D != 0.0:
                    rownnz = efc_J_rownnz_in[wid, efcid]
                    rowadr = efc_J_rowadr_in[wid, efcid]
                    for ii in range(rownnz):
                        sparseidi = rowadr + ii
                        Ji = efc_J_in[wid, 0, sparseidi]
                        colindi = efc_J_colind_in[wid, 0, sparseidi]
                        for jj in range(ii, rownnz):
                            sparseidj = rowadr + jj
                            Jj = efc_J_in[wid, 0, sparseidj]
                            colindj = efc_J_colind_in[wid, 0, sparseidj]
                            row = ek.math.min(colindi, colindj)
                            col = ek.math.max(colindi, colindj)
                            ek.intrinsic.atomic_add(
                                shared_h,
                                row * nv + col,
                                Ji * Jj * D,
                            )
    ek.intrinsic.syncthreads()

    for slot in range(matrix_slots):
        flat = lane + slot * group_size
        if flat < matrix_size:
            row = flat // nv
            col = flat - row * nv
            if col >= row:
                h_out[wid, row, col] = shared_h[flat]


@ek.kernel
def _JTDAJ_sparse_grouped_mid_kernel(
    nv: int,
    njmax_in: int,
    nefc_in: ek.array[ek.int32],
    efc_J_rownnz_in: ek.array2d[ek.int32],
    efc_J_rowadr_in: ek.array2d[ek.int32],
    efc_J_colind_in: ek.array3d[ek.int32],
    efc_J_in: ek.array3d[ek.float32],
    efc_D_in: ek.array2d[ek.float32],
    efc_state_in: ek.array2d[ek.int32],
    ctx_done_in: ek.array[bool],
    h_out: ek.array3d[ek.float32],
):
    """Compute sparse J^T D J with one shared-memory group per world.

    The accumulator is packed as an upper triangle so the group covers matrix
    sizes up to the capacity class without a full nv*nv workspace."""
    wid = ek.tid()
    lane = ek.intrinsic.local_id()
    group_size = ek.tile.group_size()
    shared_h = ek.intrinsic.shared_array(ek.float32, 4656)

    matrix_size = nv * nv
    matrix_slots = (matrix_size + group_size - 1) // group_size
    for slot in range(matrix_slots):
        flat = lane + slot * group_size
        if flat < matrix_size:
            row = flat // nv
            col = flat - row * nv
            if col >= row:
                shared_h[_packed_upper_index(row, col, 96)] = h_out[wid, row, col]
    ek.intrinsic.syncthreads()

    if not ctx_done_in[wid]:
        # Saturated worlds report more active constraints than the allocated
        # njmax; clamp before indexing the efc arrays.
        limit = _min_int(njmax_in, nefc_in[wid])
        row_slots = (limit + group_size - 1) // group_size
        for slot in range(row_slots):
            efcid = lane + slot * group_size
            if efcid < limit:
                D = _state_weight(efc_D_in[wid, efcid], efc_state_in[wid, efcid])
                if D != 0.0:
                    rownnz = efc_J_rownnz_in[wid, efcid]
                    rowadr = efc_J_rowadr_in[wid, efcid]
                    for ii in range(rownnz):
                        sparseidi = rowadr + ii
                        Ji = efc_J_in[wid, 0, sparseidi]
                        colindi = efc_J_colind_in[wid, 0, sparseidi]
                        for jj in range(ii, rownnz):
                            sparseidj = rowadr + jj
                            Jj = efc_J_in[wid, 0, sparseidj]
                            colindj = efc_J_colind_in[wid, 0, sparseidj]
                            row = ek.math.min(colindi, colindj)
                            col = ek.math.max(colindi, colindj)
                            ek.intrinsic.atomic_add(
                                shared_h,
                                _packed_upper_index(row, col, 96),
                                Ji * Jj * D,
                            )
    ek.intrinsic.syncthreads()

    for slot in range(matrix_slots):
        flat = lane + slot * group_size
        if flat < matrix_size:
            row = flat // nv
            col = flat - row * nv
            if col >= row:
                h_out[wid, row, col] = shared_h[_packed_upper_index(row, col, 96)]




@ek.kernel
def _JTDAJ_sparse_grouped_wide_kernel(
    nv: int,
    njmax_in: int,
    nefc_in: ek.array[ek.int32],
    efc_J_rownnz_in: ek.array2d[ek.int32],
    efc_J_rowadr_in: ek.array2d[ek.int32],
    efc_J_colind_in: ek.array3d[ek.int32],
    efc_J_in: ek.array3d[ek.float32],
    efc_D_in: ek.array2d[ek.float32],
    efc_state_in: ek.array2d[ek.int32],
    ctx_done_in: ek.array[bool],
    h_out: ek.array3d[ek.float32],
):
    """Compute sparse J^T D J with one shared-memory group per world.

    The accumulator is packed as an upper triangle so the group covers matrix
    sizes up to the capacity class without a full nv*nv workspace; the 144 class covers nv up to 144."""
    wid = ek.tid()
    lane = ek.intrinsic.local_id()
    group_size = ek.tile.group_size()
    shared_h = ek.intrinsic.shared_array(ek.float32, 10440)

    matrix_size = nv * nv
    matrix_slots = (matrix_size + group_size - 1) // group_size
    for slot in range(matrix_slots):
        flat = lane + slot * group_size
        if flat < matrix_size:
            row = flat // nv
            col = flat - row * nv
            if col >= row:
                shared_h[_packed_upper_index(row, col, 144)] = h_out[wid, row, col]
    ek.intrinsic.syncthreads()

    if not ctx_done_in[wid]:
        # Saturated worlds report more active constraints than the allocated
        # njmax; clamp before indexing the efc arrays.
        limit = _min_int(njmax_in, nefc_in[wid])
        row_slots = (limit + group_size - 1) // group_size
        for slot in range(row_slots):
            efcid = lane + slot * group_size
            if efcid < limit:
                D = _state_weight(efc_D_in[wid, efcid], efc_state_in[wid, efcid])
                if D != 0.0:
                    rownnz = efc_J_rownnz_in[wid, efcid]
                    rowadr = efc_J_rowadr_in[wid, efcid]
                    for ii in range(rownnz):
                        sparseidi = rowadr + ii
                        Ji = efc_J_in[wid, 0, sparseidi]
                        colindi = efc_J_colind_in[wid, 0, sparseidi]
                        for jj in range(ii, rownnz):
                            sparseidj = rowadr + jj
                            Jj = efc_J_in[wid, 0, sparseidj]
                            colindj = efc_J_colind_in[wid, 0, sparseidj]
                            row = ek.math.min(colindi, colindj)
                            col = ek.math.max(colindi, colindj)
                            ek.intrinsic.atomic_add(
                                shared_h,
                                _packed_upper_index(row, col, 144),
                                Ji * Jj * D,
                            )
    ek.intrinsic.syncthreads()

    for slot in range(matrix_slots):
        flat = lane + slot * group_size
        if flat < matrix_size:
            row = flat // nv
            col = flat - row * nv
            if col >= row:
                h_out[wid, row, col] = shared_h[_packed_upper_index(row, col, 144)]
@ek.kernel
def _JTDAJ_sparse(
    nefc_in: ek.array[ek.int32],
    efc_J_rownnz_in: ek.array2d[ek.int32],
    efc_J_rowadr_in: ek.array2d[ek.int32],
    efc_J_colind_in: ek.array3d[ek.int32],
    efc_J_in: ek.array3d[ek.float32],
    efc_D_in: ek.array2d[ek.float32],
    efc_state_in: ek.array2d[ek.int32],
    ctx_done_in: ek.array[bool],
    h_out: ek.array3d[ek.float32],
):
    wid, efcid = ek.tid()
    if ctx_done_in[wid] or efcid >= nefc_in[wid]:
        return
    D = _state_weight(efc_D_in[wid, efcid], efc_state_in[wid, efcid])
    if D == 0.0:
        return
    rownnz = efc_J_rownnz_in[wid, efcid]
    rowadr = efc_J_rowadr_in[wid, efcid]
    for i in range(rownnz):
        sparseidi = rowadr + i
        Ji = efc_J_in[wid, 0, sparseidi]
        colindi = efc_J_colind_in[wid, 0, sparseidi]
        for j in range(i, rownnz):
            sparseidj = rowadr + j
            Jj = efc_J_in[wid, 0, sparseidj]
            colindj = efc_J_colind_in[wid, 0, sparseidj]
            row = ek.math.min(colindi, colindj)
            col = ek.math.max(colindi, colindj)
            hrow = h_out[wid, row]
            ek.intrinsic.atomic_add(hrow, col, Ji * Jj * D)




@ek.kernel
def _update_gradient_JTDAJ_dense_serial(
    nv_pad: int,
    nC: int,
    M_colind: ek.array[ek.int32],
    M_hinit_i: ek.array[ek.int32],
    nefc_in: ek.array[ek.int32],
    M_in: ek.array2d[ek.float32],
    efc_J_in: ek.array3d[ek.float32],
    efc_D_in: ek.array2d[ek.float32],
    efc_state_in: ek.array2d[ek.int32],
    ctx_done_in: ek.array[bool],
    h_out: ek.array3d[ek.float32],
):
    wid = ek.tid()
    if ctx_done_in[wid]:
        return
    for i in range(nv_pad):
        for j in range(nv_pad):
            acc = ek.float32(0.0)
            for elemid in range(nC):
                if M_hinit_i[elemid] == j and M_colind[elemid] == i:
                    acc = M_in[wid, elemid]
                    break
            for efcid in range(nefc_in[wid]):
                D = _state_weight(efc_D_in[wid, efcid], efc_state_in[wid, efcid])
                acc = acc + efc_J_in[wid, efcid, i] * D * efc_J_in[wid, efcid, j]
            h_out[wid, i, j] = acc


@cache_kernel
def _update_gradient_JTDAJ_dense_tiled(nv_pad: int, nC: int):
    """Build the tiled dense J^T D J accumulate for one compile-time shape.

    Mirrors Warp's ``_update_gradient_JTDAJ_dense_tiled(nv_pad, tile_size,
    njmax, nC)`` factory: ``nv_pad`` and ``nC`` become compile-time constants,
    so the lane-strided loop bounds fold and the ``e // nv_pad`` index
    arithmetic strength-reduces instead of emitting an integer division per
    entry.
    """
    NV_PAD = ek.static(int(nv_pad))
    NC = ek.static(int(nC))

    @ek.kernel
    def _update_gradient_JTDAJ_dense_tiled_kernel(
        M_colind: ek.array[ek.int32],
        M_hinit_i: ek.array[ek.int32],
        nefc_in: ek.array[ek.int32],
        M_in: ek.array2d[ek.float32],
        efc_J_in: ek.array3d[ek.float32],
        efc_D_in: ek.array2d[ek.float32],
        efc_state_in: ek.array2d[ek.int32],
        ctx_done_in: ek.array[bool],
        h_out: ek.array3d[ek.float32],
    ):
        # Warp: one tiled program per world. Lanes densify CSR M into a shared
        # NV_PAD x NV_PAD tile, then accumulate J^T D J over constraint chunks.
        # Ektro cannot express Warp's NV_PAD x NV_PAD tile matmul, so this keeps
        # the same launch geometry and does the algebra with lane-strided loops.
        wid = ek.intrinsic.workgroup_id()
        lid = ek.int32(ek.intrinsic.local_id())
        lanes = ek.int32(ek.tile.group_size())
        if ctx_done_in[wid]:
            return

        nflat = NV_PAD * NV_PAD
        h_shared = ek.intrinsic.shared_array(ek.float32, 4096)
        j_shared = ek.intrinsic.shared_array(ek.float32, 1024)
        d_shared = ek.intrinsic.shared_array(ek.float32, 16)
        nflat_iters = (nflat + lanes - 1) // lanes

        for it in range(nflat_iters):
            e = it * lanes + lid
            if e < nflat:
                h_shared[e] = ek.float32(0.0)
        ek.intrinsic.syncthreads()
        # Densify M's upper triangle into the shared tile.  The CSR column indices
        # of one row are unique, so every entry lands in a distinct slot and the
        # loop parallelizes across lanes like Warp's tile_scatter_add.
        NC_iters = (NC + lanes - 1) // lanes
        for it in range(NC_iters):
            e = it * lanes + lid
            if e < NC:
                row = M_hinit_i[e]
                col = M_colind[e]
                h_shared[col * NV_PAD + row] = M_in[wid, e]
        ek.intrinsic.syncthreads()

        nefc = nefc_in[wid]
        nchunks = (nefc + _JTDAJ_CHUNK - 1) // _JTDAJ_CHUNK
        for c in range(nchunks):
            chunk = c * _JTDAJ_CHUNK
            nload = nefc - chunk
            if nload > _JTDAJ_CHUNK:
                nload = _JTDAJ_CHUNK
            nJ_iters = (_JTDAJ_CHUNK * NV_PAD + lanes - 1) // lanes
            nD_iters = (_JTDAJ_CHUNK + lanes - 1) // lanes
            for it in range(nJ_iters):
                e = it * lanes + lid
                if e < _JTDAJ_CHUNK * NV_PAD:
                    efc_local = e // NV_PAD
                    dof = e - efc_local * NV_PAD
                    efcid = chunk + efc_local
                    val = ek.float32(0.0)
                    if efc_local < nload:
                        val = efc_J_in[wid, efcid, dof]
                    j_shared[efc_local * _JTDAJ_SHARED_NV_MAX + dof] = val
            for it in range(nD_iters):
                e = it * lanes + lid
                if e < _JTDAJ_CHUNK:
                    val = ek.float32(0.0)
                    if e < nload:
                        efcid = chunk + e
                        val = _state_weight(efc_D_in[wid, efcid], efc_state_in[wid, efcid])
                    d_shared[e] = val
            ek.intrinsic.syncthreads()

            for it in range(nflat_iters):
                e = it * lanes + lid
                if e < nflat:
                    i = e // NV_PAD
                    j = e - i * NV_PAD
                    acc = ek.float32(0.0)
                    for k in range(_JTDAJ_CHUNK):
                        # d_shared is fully initialized for every chunk; entries
                        # beyond nload are already zero.
                        D = d_shared[k]
                        acc = acc + j_shared[k * _JTDAJ_SHARED_NV_MAX + i] * D * j_shared[k * _JTDAJ_SHARED_NV_MAX + j]
                    h_shared[e] = h_shared[e] + acc
            ek.intrinsic.syncthreads()

        for it in range(nflat_iters):
            e = it * lanes + lid
            if e < nflat:
                i = e // NV_PAD
                j = e - i * NV_PAD
                h_out[wid, i, j] = h_shared[e]

    return _update_gradient_JTDAJ_dense_tiled_kernel


@ek.kernel
def _update_gradient_JTDAJ_island(
    is_sparse: int,
    nefc_in: ek.array[ek.int32],
    njmax_in: int,
    island_idofadr_in: ek.array2d[ek.int32],
    island_nv_in: ek.array2d[ek.int32],
    iefc_J_rownnz_in: ek.array2d[ek.int32],
    iefc_J_rowadr_in: ek.array2d[ek.int32],
    iefc_J_colind_in: ek.array3d[ek.int32],
    iefc_J_in: ek.array3d[ek.float32],
    iefc_D_in: ek.array2d[ek.float32],
    iefc_state_in: ek.array2d[ek.int32],
    iefc_islandid_in: ek.array2d[ek.int32],
    island_done_in: ek.array2d[bool],
    ih_out: ek.array3d[ek.float32],
):
    wid, iefcid = ek.tid()
    if iefcid >= ek.math.min(njmax_in, nefc_in[wid]):
        return
    islandid = iefc_islandid_in[wid, iefcid]
    if islandid < 0 or island_done_in[wid, islandid]:
        return
    if iefc_state_in[wid, iefcid] != ConstraintState.QUADRATIC:
        return
    D = iefc_D_in[wid, iefcid]
    if is_sparse != 0:
        rownnz = iefc_J_rownnz_in[wid, iefcid]
        rowadr = iefc_J_rowadr_in[wid, iefcid]
        for k1 in range(rownnz):
            adr1 = rowadr + k1
            Ji = iefc_J_in[wid, 0, adr1]
            i = iefc_J_colind_in[wid, 0, adr1]
            for k2 in range(k1 + 1):
                adr2 = rowadr + k2
                Jj = iefc_J_in[wid, 0, adr2]
                j = iefc_J_colind_in[wid, 0, adr2]
                h = Ji * Jj * D
                row_i = ih_out[wid, i]
                ek.intrinsic.atomic_add(row_i, j, h)
                if i != j:
                    row_j = ih_out[wid, j]
                    ek.intrinsic.atomic_add(row_j, i, h)
    else:
        idofadr = island_idofadr_in[wid, islandid]
        inv = island_nv_in[wid, islandid]
        for ii in range(inv):
            i = idofadr + ii
            Ji = iefc_J_in[wid, iefcid, i]
            if Ji != 0.0:
                for jj in range(ii + 1):
                    j = idofadr + jj
                    Jj = iefc_J_in[wid, iefcid, j]
                    if Jj != 0.0:
                        h = Ji * Jj * D
                        row_i = ih_out[wid, i]
                        ek.intrinsic.atomic_add(row_i, j, h)
                        if i != j:
                            row_j = ih_out[wid, j]
                            ek.intrinsic.atomic_add(row_j, i, h)


@ek.kernel
def _update_gradient_JTCJ_dense_hcone(
    opt_impratio_invsqrt: ek.array[ek.float32],
    contact_dist_in: ek.array[ek.float32],
    contact_includemargin_in: ek.array[ek.float32],
    contact_friction_in: ek.array[vec5],
    contact_dim_in: ek.array[ek.int32],
    contact_efc_address_in: ek.array2d[ek.int32],
    contact_worldid_in: ek.array[ek.int32],
    efc_D_in: ek.array2d[ek.float32],
    efc_state_in: ek.array2d[ek.int32],
    naconmax_in: int,
    nacon_in: ek.array[ek.int32],
    ctx_Jaref_in: ek.array2d[ek.float32],
    ctx_done_in: ek.array[bool],
    hcone_out: ek.array2d[ek.float32],
):
    """Build contact-level elliptic Hessian coefficients once per contact."""
    conid = ek.tid()
    if conid >= ek.math.min(nacon_in[0], naconmax_in):
        return

    # Slot 21 is a producer-side validity flag.  Coefficients in slots 0..20
    # are written only for valid pairs; the consumer never reads stale slots
    # when this flag is zero.
    hcone_out[conid, 21] = ek.float32(0.0)

    wid = contact_worldid_in[conid]
    if ctx_done_in[wid]:
        return
    condim = contact_dim_in[conid]
    if condim == 1 or contact_dist_in[conid] - contact_includemargin_in[conid] >= 0.0:
        return
    efcid0 = contact_efc_address_in[conid, 0]
    if efcid0 < 0:
        return
    invalid = 0
    for dimcheck in range(1, 6):
        if dimcheck < condim and contact_efc_address_in[conid, dimcheck] < 0:
            invalid = 1
    if invalid != 0 or efc_state_in[wid, efcid0] != ConstraintState.CONE:
        return

    fri = contact_friction_in[conid]
    mu = fri[0] * opt_impratio_invsqrt[wid % opt_impratio_invsqrt.shape[0]]
    mu2 = mu * mu
    dm = _safe_div_solver(efc_D_in[wid, efcid0], mu2 * (1.0 + mu2))
    if dm == 0.0:
        return

    n = ctx_Jaref_in[wid, efcid0] * mu
    u1, u2, u3, u4, u5, tt = _contact_tangent_u(
        condim,
        conid,
        wid,
        contact_efc_address_in,
        contact_friction_in,
        ctx_Jaref_in,
    )
    t = ek.float32(0.0)
    if tt > 0.0:
        t = ek.math.sqrt(tt)
    t = ek.math.max(t, ek.float32(MJ_MINVAL))
    ttt = ek.math.max(t * t * t, ek.float32(MJ_MINVAL))
    mu_over_t = _safe_div_solver(mu, t)
    mu_n_over_ttt = mu * _safe_div_solver(n, ttt)
    mu2_minus_mu_n_over_t = mu2 - mu * _safe_div_solver(n, t)

    for dim1id in range(6):
        if dim1id < condim:
            ui = _u_at(dim1id, n, u1, u2, u3, u4, u5)
            for dim2id in range(6):
                if dim2id <= dim1id and dim2id < condim:
                    uj = _u_at(dim2id, n, u1, u2, u3, u4, u5)
                    if dim1id == 0 and dim2id == 0:
                        value = ek.float32(1.0)
                    elif dim1id == 0:
                        value = -mu_over_t * uj
                    elif dim2id == 0:
                        value = -mu_over_t * ui
                    else:
                        value = mu_n_over_ttt * ui * uj
                        if dim1id == dim2id:
                            value = value + mu2_minus_mu_n_over_t
                    fri1 = mu
                    if dim1id > 0:
                        fri1 = fri[dim1id - 1]
                    fri2 = mu
                    if dim2id > 0:
                        fri2 = fri[dim2id - 1]
                    pairid = dim1id * (dim1id + 1) // 2 + dim2id
                    hcone_out[conid, pairid] = value * dm * fri1 * fri2
    hcone_out[conid, 21] = ek.float32(1.0)


@ek.kernel
def _update_gradient_JTCJ_dense(
    opt_impratio_invsqrt: ek.array[ek.float32],
    dof_tri_row: ek.array[ek.int32],
    dof_tri_col: ek.array[ek.int32],
    contact_dist_in: ek.array[ek.float32],
    contact_includemargin_in: ek.array[ek.float32],
    contact_friction_in: ek.array[vec5],
    contact_dim_in: ek.array[ek.int32],
    contact_efc_address_in: ek.array2d[ek.int32],
    contact_worldid_in: ek.array[ek.int32],
    efc_J_in: ek.array3d[ek.float32],
    efc_D_in: ek.array2d[ek.float32],
    efc_state_in: ek.array2d[ek.int32],
    naconmax_in: int,
    nacon_in: ek.array[ek.int32],
    ctx_Jaref_in: ek.array2d[ek.float32],
    ctx_jtcj_hcone_in: ek.array2d[ek.float32],
    ctx_done_in: ek.array[bool],
    nblocks_perblock: int,
    dim_block: int,
    ctx_h_out: ek.array3d[ek.float32],
):
    conid_start, elementid = ek.tid()
    dof1id = dof_tri_row[elementid]
    dof2id = dof_tri_col[elementid]
    for block in range(nblocks_perblock):
        conid = conid_start + block * dim_block
        if conid >= ek.math.min(nacon_in[0], naconmax_in):
            return
        if ctx_jtcj_hcone_in[conid, 21] == ek.float32(0.0):
            continue
        wid = contact_worldid_in[conid]
        if ctx_done_in[wid]:
            continue
        efcid0 = contact_efc_address_in[conid, 0]
        if efcid0 < 0:
            continue
        condim = contact_dim_in[conid]

        h = ek.float32(0.0)
        if condim == 3:
            # Three-dimensional contact cones are the common case, and the
            # six symmetric entries can be evaluated without the nested
            # runtime dimension loops.  Keep the same accumulation order as
            # the generic path so the floating-point result remains close.
            efcid1 = contact_efc_address_in[conid, 1]
            efcid2 = contact_efc_address_in[conid, 2]
            j0_1 = efc_J_in[wid, efcid0, dof1id]
            j0_2 = efc_J_in[wid, efcid0, dof2id]
            j1_1 = efc_J_in[wid, efcid1, dof1id]
            j1_2 = efc_J_in[wid, efcid1, dof2id]
            j2_1 = efc_J_in[wid, efcid2, dof1id]
            j2_2 = efc_J_in[wid, efcid2, dof2id]
            hcone = ctx_jtcj_hcone_in[conid, 0]
            h = h + hcone * j0_1 * j0_2
            hcone = ctx_jtcj_hcone_in[conid, 1]
            h = h + hcone * j1_1 * j0_2
            h = h + hcone * j1_2 * j0_1
            hcone = ctx_jtcj_hcone_in[conid, 2]
            h = h + hcone * j1_1 * j1_2
            hcone = ctx_jtcj_hcone_in[conid, 3]
            h = h + hcone * j2_1 * j0_2
            h = h + hcone * j2_2 * j0_1
            hcone = ctx_jtcj_hcone_in[conid, 4]
            h = h + hcone * j2_1 * j1_2
            h = h + hcone * j2_2 * j1_1
            hcone = ctx_jtcj_hcone_in[conid, 5]
            h = h + hcone * j2_1 * j2_2
        else:
            for dim1id in range(6):
                if dim1id < condim:
                    efcid1 = efcid0
                    if dim1id > 0:
                        efcid1 = contact_efc_address_in[conid, dim1id]
                    J11 = efc_J_in[wid, efcid1, dof1id]
                    J12 = efc_J_in[wid, efcid1, dof2id]
                    for dim2id in range(6):
                        if dim2id <= dim1id and dim2id < condim:
                            efcid2 = efcid0
                            if dim2id > 0:
                                efcid2 = contact_efc_address_in[conid, dim2id]
                            pairid = dim1id * (dim1id + 1) // 2 + dim2id
                            hcone = ctx_jtcj_hcone_in[conid, pairid]
                            if hcone != 0.0:
                                J21 = efc_J_in[wid, efcid2, dof1id]
                                J22 = efc_J_in[wid, efcid2, dof2id]
                                h = h + hcone * J11 * J22
                                if dim1id != dim2id:
                                    h = h + hcone * J12 * J21
        hrow = ctx_h_out[wid, dof1id]
        ek.intrinsic.atomic_add(hrow, dof2id, h)


@ek.kernel
def _update_gradient_JTCJ_sparse(
    opt_impratio_invsqrt: ek.array[ek.float32],
    contact_dist_in: ek.array[ek.float32],
    contact_includemargin_in: ek.array[ek.float32],
    contact_friction_in: ek.array[vec5],
    contact_dim_in: ek.array[ek.int32],
    contact_efc_address_in: ek.array2d[ek.int32],
    contact_worldid_in: ek.array[ek.int32],
    efc_J_rownnz_in: ek.array2d[ek.int32],
    efc_J_rowadr_in: ek.array2d[ek.int32],
    efc_J_colind_in: ek.array3d[ek.int32],
    efc_J_in: ek.array3d[ek.float32],
    efc_D_in: ek.array2d[ek.float32],
    efc_state_in: ek.array2d[ek.int32],
    naconmax_in: int,
    nacon_in: ek.array[ek.int32],
    ctx_Jaref_in: ek.array2d[ek.float32],
    ctx_done_in: ek.array[bool],
    nblocks_perblock: int,
    dim_block: int,
    ctx_h_out: ek.array3d[ek.float32],
):
    conid_start, pairid = ek.tid()
    for block in range(nblocks_perblock):
        conid = conid_start + block * dim_block
        if conid >= ek.math.min(nacon_in[0], naconmax_in):
            return
        wid = contact_worldid_in[conid]
        if ctx_done_in[wid]:
            continue
        condim = contact_dim_in[conid]
        if condim == 1 or contact_dist_in[conid] - contact_includemargin_in[conid] >= 0.0:
            continue
        efcid0 = contact_efc_address_in[conid, 0]
        if efcid0 < 0:
            continue
        invalid = 0
        for dimcheck in range(1, 6):
            if dimcheck < condim and contact_efc_address_in[conid, dimcheck] < 0:
                invalid = 1
        if invalid != 0:
            continue
        if efc_state_in[wid, efcid0] != ConstraintState.CONE:
            continue

        rownnz = efc_J_rownnz_in[wid, efcid0]
        npairs = rownnz * (rownnz + 1) // 2
        if pairid >= npairs:
            continue
        pos1 = 0
        rem = pairid
        while rem >= rownnz - pos1:
            rem = rem - (rownnz - pos1)
            pos1 += 1
        pos2 = pos1 + rem
        rowadr0 = efc_J_rowadr_in[wid, efcid0]
        dofa = efc_J_colind_in[wid, 0, rowadr0 + pos1]
        dofb = efc_J_colind_in[wid, 0, rowadr0 + pos2]
        dof1id = ek.math.min(dofa, dofb)
        dof2id = ek.math.max(dofa, dofb)

        fri = contact_friction_in[conid]
        mu = fri[0] * opt_impratio_invsqrt[wid % opt_impratio_invsqrt.shape[0]]
        mu2 = mu * mu
        dm = _safe_div_solver(efc_D_in[wid, efcid0], mu2 * (1.0 + mu2))
        if dm == 0.0:
            continue

        n = ctx_Jaref_in[wid, efcid0] * mu
        u1, u2, u3, u4, u5, tt = _contact_tangent_u(condim, conid, wid, contact_efc_address_in, contact_friction_in, ctx_Jaref_in)
        t = ek.float32(0.0)
        if tt > 0.0:
            t = ek.math.sqrt(tt)
        t = ek.math.max(t, ek.float32(MJ_MINVAL))
        ttt = ek.math.max(t * t * t, ek.float32(MJ_MINVAL))

        h = ek.float32(0.0)
        for dim1id in range(condim):
            rowadr1 = rowadr0
            if dim1id > 0:
                rowadr1 = efc_J_rowadr_in[wid, contact_efc_address_in[conid, dim1id]]
            J11 = efc_J_in[wid, 0, rowadr1 + pos1]
            J12 = efc_J_in[wid, 0, rowadr1 + pos2]
            for dim2id in range(dim1id + 1):
                rowadr2 = rowadr0
                if dim2id > 0:
                    rowadr2 = efc_J_rowadr_in[wid, contact_efc_address_in[conid, dim2id]]
                hcone = _hcone(dim1id, dim2id, mu, mu2, n, t, ttt, dm, fri, n, u1, u2, u3, u4, u5)
                if hcone != 0.0:
                    h = h + hcone * J11 * efc_J_in[wid, 0, rowadr2 + pos2]
                    if dim1id != dim2id:
                        h = h + hcone * J12 * efc_J_in[wid, 0, rowadr2 + pos1]
        hrow = ctx_h_out[wid, dof1id]
        ek.intrinsic.atomic_add(hrow, dof2id, h)


@ek.func
def _JTCJ_island_sparse_contribution(
    wid: int,
    ic1: int,
    ic2: int,
    dim1id: int,
    dim2id: int,
    hcone: ek.float32,
    iefc_J_rownnz_in: ek.array2d[ek.int32],
    iefc_J_rowadr_in: ek.array2d[ek.int32],
    iefc_J_colind_in: ek.array3d[ek.int32],
    iefc_J_in: ek.array3d[ek.float32],
    ih_out: ek.array3d[ek.float32],
):
    if dim1id == dim2id:
        rownnz = iefc_J_rownnz_in[wid, ic1]
        rowadr = iefc_J_rowadr_in[wid, ic1]
        for k1 in range(rownnz):
            adr1 = rowadr + k1
            J1 = iefc_J_in[wid, 0, adr1]
            i = iefc_J_colind_in[wid, 0, adr1]
            for k2 in range(k1 + 1):
                adr2 = rowadr + k2
                J2 = iefc_J_in[wid, 0, adr2]
                j2 = iefc_J_colind_in[wid, 0, adr2]
                val = hcone * J1 * J2
                row_i = ih_out[wid, i]
                ek.intrinsic.atomic_add(row_i, j2, val)
                if i != j2:
                    row_j = ih_out[wid, j2]
                    ek.intrinsic.atomic_add(row_j, i, val)
        return

    rownnz1 = iefc_J_rownnz_in[wid, ic1]
    rowadr1 = iefc_J_rowadr_in[wid, ic1]
    rownnz2 = iefc_J_rownnz_in[wid, ic2]
    rowadr2 = iefc_J_rowadr_in[wid, ic2]
    for k1 in range(rownnz1):
        adr1 = rowadr1 + k1
        J1 = iefc_J_in[wid, 0, adr1]
        i = iefc_J_colind_in[wid, 0, adr1]
        for k2 in range(rownnz2):
            adr2 = rowadr2 + k2
            J2 = iefc_J_in[wid, 0, adr2]
            j2 = iefc_J_colind_in[wid, 0, adr2]
            val = hcone * J1 * J2
            row_i = ih_out[wid, i]
            if i == j2:
                ek.intrinsic.atomic_add(row_i, j2, val * 2.0)
            else:
                ek.intrinsic.atomic_add(row_i, j2, val)
                row_j = ih_out[wid, j2]
                ek.intrinsic.atomic_add(row_j, i, val)


@ek.func
def _JTCJ_island_dense_contribution(
    wid: int,
    ic1: int,
    ic2: int,
    dim1id: int,
    dim2id: int,
    hcone: ek.float32,
    inv: int,
    idofadr: int,
    iefc_J_in: ek.array3d[ek.float32],
    ih_out: ek.array3d[ek.float32],
):
    for i in range(inv):
        idofi = idofadr + i
        J1i = iefc_J_in[wid, ic1, idofi]
        if J1i != 0.0:
            for jj in range(i + 1):
                idofj = idofadr + jj
                J2j = iefc_J_in[wid, ic2, idofj]
                if J2j != 0.0:
                    val = hcone * J1i * J2j
                    row_i = ih_out[wid, idofi]
                    ek.intrinsic.atomic_add(row_i, idofj, val)
                    if i != jj:
                        row_j = ih_out[wid, idofj]
                        ek.intrinsic.atomic_add(row_j, idofi, val)

    if dim1id == dim2id:
        return

    for i in range(inv):
        idofi = idofadr + i
        J2i = iefc_J_in[wid, ic2, idofi]
        if J2i != 0.0:
            for jj in range(i + 1):
                idofj = idofadr + jj
                J1j = iefc_J_in[wid, ic1, idofj]
                if J1j != 0.0:
                    val = hcone * J2i * J1j
                    row_i = ih_out[wid, idofi]
                    ek.intrinsic.atomic_add(row_i, idofj, val)
                    if i != jj:
                        row_j = ih_out[wid, idofj]
                        ek.intrinsic.atomic_add(row_j, idofi, val)


@ek.kernel
def _update_gradient_JTCJ_island(
    opt_impratio_invsqrt: ek.array[ek.float32],
    is_sparse: int,
    nacon_in: ek.array[ek.int32],
    contact_friction_in: ek.array[vec5],
    contact_dim_in: ek.array[ek.int32],
    contact_efc_address_in: ek.array2d[ek.int32],
    contact_worldid_in: ek.array[ek.int32],
    island_idofadr_in: ek.array2d[ek.int32],
    naconmax_in: int,
    nidof_in: ek.array[ek.int32],
    map_efc2iefc_in: ek.array2d[ek.int32],
    island_nv_in: ek.array2d[ek.int32],
    iefc_J_rownnz_in: ek.array2d[ek.int32],
    iefc_J_rowadr_in: ek.array2d[ek.int32],
    iefc_J_colind_in: ek.array3d[ek.int32],
    iefc_J_in: ek.array3d[ek.float32],
    iefc_D_in: ek.array2d[ek.float32],
    iefc_state_in: ek.array2d[ek.int32],
    Jaref_in: ek.array2d[ek.float32],
    iefc_islandid_in: ek.array2d[ek.int32],
    island_done_in: ek.array2d[bool],
    ih_out: ek.array3d[ek.float32],
):
    conid = ek.tid()
    if conid >= ek.math.min(naconmax_in, nacon_in[0]):
        return
    wid = contact_worldid_in[conid]
    condim = contact_dim_in[conid]
    if condim == 1:
        return
    efcid0_global = contact_efc_address_in[conid, 0]
    if efcid0_global < 0:
        return
    ic0 = map_efc2iefc_in[wid, efcid0_global]
    if iefc_state_in[wid, ic0] != ConstraintState.CONE:
        return
    islandid = iefc_islandid_in[wid, ic0]
    if islandid < 0 or island_done_in[wid, islandid]:
        return

    inv = island_nv_in[wid, islandid]
    idofadr = island_idofadr_in[wid, islandid]
    fri = contact_friction_in[conid]
    mu = fri[0] * opt_impratio_invsqrt[wid % opt_impratio_invsqrt.shape[0]]
    mu2 = mu * mu
    dm = _safe_div_solver(iefc_D_in[wid, ic0], mu2 * (1.0 + mu2))
    if dm == 0.0:
        return

    n = Jaref_in[wid, ic0] * mu
    u0 = n
    u1 = ek.float32(0.0)
    u2 = ek.float32(0.0)
    u3 = ek.float32(0.0)
    u4 = ek.float32(0.0)
    u5 = ek.float32(0.0)
    tt = ek.float32(0.0)
    j = 1
    while j < condim:
        efcidj_global = contact_efc_address_in[conid, j]
        if efcidj_global < 0:
            return
        icj = map_efc2iefc_in[wid, efcidj_global]
        uj = Jaref_in[wid, icj] * fri[j - 1]
        if j == 1:
            u1 = uj
        elif j == 2:
            u2 = uj
        elif j == 3:
            u3 = uj
        elif j == 4:
            u4 = uj
        elif j == 5:
            u5 = uj
        tt = tt + uj * uj
        j += 1

    t = ek.float32(0.0)
    if tt > 0.0:
        t = ek.math.sqrt(tt)
    t = ek.math.max(t, ek.float32(MJ_MINVAL))
    ttt = ek.math.max(t * t * t, ek.float32(MJ_MINVAL))

    for dim1id in range(condim):
        ic1 = ic0
        if dim1id > 0:
            efcid1_global = contact_efc_address_in[conid, dim1id]
            if efcid1_global < 0:
                return
            ic1 = map_efc2iefc_in[wid, efcid1_global]
        for dim2id in range(dim1id + 1):
            ic2 = ic0
            if dim2id > 0:
                efcid2_global = contact_efc_address_in[conid, dim2id]
                if efcid2_global < 0:
                    return
                ic2 = map_efc2iefc_in[wid, efcid2_global]
            hcone = _hcone(dim1id, dim2id, mu, mu2, n, t, ttt, dm, fri, u0, u1, u2, u3, u4, u5)
            if hcone != 0.0:
                if is_sparse != 0:
                    _JTCJ_island_sparse_contribution(wid, ic1, ic2, dim1id, dim2id, hcone, iefc_J_rownnz_in, iefc_J_rowadr_in, iefc_J_colind_in, iefc_J_in, ih_out)
                else:
                    _JTCJ_island_dense_contribution(wid, ic1, ic2, dim1id, dim2id, hcone, inv, idofadr, iefc_J_in, ih_out)


@ek.kernel
def _gather_warmstart_island(
    nidof_in: ek.array[ek.int32],
    qacc_warmstart_in: ek.array2d[ek.float32],
    map_idof2dof_in: ek.array2d[ek.int32],
    iacc_out: ek.array2d[ek.float32],
):
    worldid, idofid = ek.tid()
    if idofid >= nidof_in[worldid]:
        return
    dofid = map_idof2dof_in[worldid, idofid]
    iacc_out[worldid, idofid] = qacc_warmstart_in[worldid, dofid]


@ek.kernel
def _linesearch_jv_island(
    is_sparse: int,
    nefc_in: ek.array[ek.int32],
    nidof_in: ek.array[ek.int32],
    island_idofadr_in: ek.array2d[ek.int32],
    island_nv_in: ek.array2d[ek.int32],
    njmax_in: int,
    iefc_J_rownnz_in: ek.array2d[ek.int32],
    iefc_J_rowadr_in: ek.array2d[ek.int32],
    iefc_J_colind_in: ek.array3d[ek.int32],
    iefc_J_in: ek.array3d[ek.float32],
    search_in: ek.array2d[ek.float32],
    iefc_islandid_in: ek.array2d[ek.int32],
    island_done_in: ek.array2d[bool],
    jv_out: ek.array2d[ek.float32],
):
    worldid, iefcid = ek.tid()
    limit = _min_int(njmax_in, nefc_in[worldid])
    if iefcid >= limit:
        return
    islandid = iefc_islandid_in[worldid, iefcid]
    if islandid < 0 or island_done_in[worldid, islandid]:
        return
    acc = ek.float32(0.0)
    if is_sparse != 0:
        rownnz = iefc_J_rownnz_in[worldid, iefcid]
        rowadr = iefc_J_rowadr_in[worldid, iefcid]
        for k in range(rownnz):
            adr = rowadr + k
            idof = iefc_J_colind_in[worldid, 0, adr]
            acc = acc + iefc_J_in[worldid, 0, adr] * search_in[worldid, idof]
    else:
        idofadr = island_idofadr_in[worldid, islandid]
        inv = island_nv_in[worldid, islandid]
        for i in range(inv):
            idof = idofadr + i
            acc = acc + iefc_J_in[worldid, iefcid, idof] * search_in[worldid, idof]
    jv_out[worldid, iefcid] = acc


@ek.kernel
def _linesearch_qacc_ma_island(
    nidof_in: ek.array[ek.int32],
    search_in: ek.array2d[ek.float32],
    mv_in: ek.array2d[ek.float32],
    island_alpha_in: ek.array2d[ek.float32],
    idof_islandid_in: ek.array2d[ek.int32],
    island_done_in: ek.array2d[bool],
    iacc_out: ek.array2d[ek.float32],
    iMa_out: ek.array2d[ek.float32],
):
    worldid, idof = ek.tid()
    if idof >= nidof_in[worldid]:
        return
    islandid = idof_islandid_in[worldid, idof]
    if islandid >= 0 and not island_done_in[worldid, islandid]:
        alpha = island_alpha_in[worldid, islandid]
        iacc_out[worldid, idof] = iacc_out[worldid, idof] + alpha * search_in[worldid, idof]
        iMa_out[worldid, idof] = iMa_out[worldid, idof] + alpha * mv_in[worldid, idof]


@ek.kernel
def _linesearch_jaref_island(
    nefc_in: ek.array[ek.int32],
    njmax_in: int,
    jv_in: ek.array2d[ek.float32],
    island_alpha_in: ek.array2d[ek.float32],
    iefc_islandid_in: ek.array2d[ek.int32],
    island_done_in: ek.array2d[bool],
    Jaref_out: ek.array2d[ek.float32],
):
    worldid, iefcid = ek.tid()
    limit = _min_int(njmax_in, nefc_in[worldid])
    if iefcid >= limit:
        return
    islandid = iefc_islandid_in[worldid, iefcid]
    if islandid >= 0 and not island_done_in[worldid, islandid]:
        alpha = island_alpha_in[worldid, islandid]
        Jaref_out[worldid, iefcid] = Jaref_out[worldid, iefcid] + alpha * jv_in[worldid, iefcid]




@ek.func
def _linesearch_island_eval_rows(
    alpha: ek.float32,
    worldid: int,
    iefcadr: int,
    isle_nefc_end: int,
    nefc_limit: int,
    ine: int,
    inf: int,
    impratio_invsqrt: ek.float32,
    nacon: int,
    contact_friction_in: ek.array[vec5],
    contact_dim_in: ek.array[ek.int32],
    contact_efc_address_in: ek.array2d[ek.int32],
    map_efc2iefc_in: ek.array2d[ek.int32],
    iefc_type_in: ek.array2d[ek.int32],
    iefc_id_in: ek.array2d[ek.int32],
    iefc_D_in: ek.array2d[ek.float32],
    iefc_frictionloss_in: ek.array2d[ek.float32],
    Jaref_in: ek.array2d[ek.float32],
    jv_in: ek.array2d[ek.float32],
) -> ek.vec3:
    result = ek.vec3(0.0, 0.0, 0.0)
    iefcid = iefcadr
    while iefcid < isle_nefc_end:
        if iefcid >= nefc_limit:
            return result

        local_iefcid = iefcid - iefcadr
        D = iefc_D_in[worldid, iefcid]
        ja = Jaref_in[worldid, iefcid]
        jv_val = jv_in[worldid, iefcid]
        if local_iefcid < ine:
            result = result + _eval_pt_direct_shifted(ja, jv_val, D, alpha, 0.0)
        elif local_iefcid < ine + inf:
            frictionloss = iefc_frictionloss_in[worldid, iefcid]
            rf = _safe_div_solver(frictionloss, D)
            cost0 = _eval_frictionloss_cost(ja, frictionloss, rf, D)
            result = result + _shift_cost(_eval_frictionloss_pt(ja + alpha * jv_val, frictionloss, rf, jv_val, D), cost0)
        elif iefc_type_in[worldid, iefcid] == ConstraintType.CONTACT_ELLIPTIC:
            conid = iefc_id_in[worldid, iefcid]
            if conid >= 0 and conid < nacon:
                efcid0_global = contact_efc_address_in[conid, 0]
                if efcid0_global >= 0:
                    ic0 = map_efc2iefc_in[worldid, efcid0_global]
                else:
                    ic0 = -1
                if ic0 >= 0 and iefcid == ic0:
                    cost0 = _eval_elliptic_cost_island(
                        impratio_invsqrt,
                        contact_friction_in,
                        contact_dim_in,
                        contact_efc_address_in,
                        map_efc2iefc_in,
                        ek.float32(0.0),
                        conid,
                        iefc_D_in,
                        Jaref_in,
                        jv_in,
                        worldid,
                    )[0]
                    result = result + _shift_cost(
                        _eval_elliptic_cost_island(
                            impratio_invsqrt,
                            contact_friction_in,
                            contact_dim_in,
                            contact_efc_address_in,
                            map_efc2iefc_in,
                            alpha,
                            conid,
                            iefc_D_in,
                            Jaref_in,
                            jv_in,
                            worldid,
                        ),
                        cost0,
                    )
        else:
            x_a = ja + alpha * jv_val
            quad0 = _eval_pt_direct_cost_alpha_zero(ja, D)
            cost0 = ek.float32(0.0)
            if ja < 0.0:
                cost0 = quad0
            if x_a < 0.0:
                result = result + _eval_pt_direct_shifted(ja, jv_val, D, alpha, quad0 - cost0)
            else:
                result = result + ek.vec3(-cost0, 0.0, 0.0)
        iefcid += 1
    return result


@ek.kernel
def _linesearch_kernel_island(
    opt_tolerance: ek.array[ek.float32],
    opt_ls_tolerance: ek.array[ek.float32],
    opt_ls_iterations: int,
    opt_impratio_invsqrt: ek.array[ek.float32],
    stat_meaninertia: ek.array[ek.float32],
    nefc_in: ek.array[ek.int32],
    nisland_in: ek.array[ek.int32],
    contact_friction_in: ek.array[vec5],
    contact_dim_in: ek.array[ek.int32],
    contact_efc_address_in: ek.array2d[ek.int32],
    nidof_in: ek.array[ek.int32],
    island_nv_in: ek.array2d[ek.int32],
    island_ne_in: ek.array2d[ek.int32],
    island_nf_in: ek.array2d[ek.int32],
    island_efcadr_in: ek.array2d[ek.int32],
    island_nefc_in: ek.array2d[ek.int32],
    map_efc2iefc_in: ek.array2d[ek.int32],
    njmax_in: int,
    nacon_in: ek.array[ek.int32],
    island_idofadr_in: ek.array2d[ek.int32],
    iefc_type_in: ek.array2d[ek.int32],
    iefc_id_in: ek.array2d[ek.int32],
    iefc_D_in: ek.array2d[ek.float32],
    iefc_frictionloss_in: ek.array2d[ek.float32],
    Jaref_in: ek.array2d[ek.float32],
    jv_in: ek.array2d[ek.float32],
    mv_in: ek.array2d[ek.float32],
    search_in: ek.array2d[ek.float32],
    ifrc_smooth_in: ek.array2d[ek.float32],
    iMa_in: ek.array2d[ek.float32],
    island_search_dot_in: ek.array2d[ek.float32],
    island_gauss_in: ek.array2d[ek.float32],
    island_done_in: ek.array2d[bool],
    island_alpha_out: ek.array2d[ek.float32],
):
    worldid, islandid = ek.tid()
    if islandid >= nisland_in[worldid]:
        island_alpha_out[worldid, islandid] = 0.0
        return
    if island_done_in[worldid, islandid]:
        island_alpha_out[worldid, islandid] = 0.0
        return

    nefc_limit = _min_int(njmax_in, nefc_in[worldid])
    tolerance = opt_tolerance[worldid % opt_tolerance.shape[0]]
    ls_tolerance = opt_ls_tolerance[worldid % opt_ls_tolerance.shape[0]]
    meaninertia = stat_meaninertia[worldid % stat_meaninertia.shape[0]]
    impratio_invsqrt = opt_impratio_invsqrt[worldid % opt_impratio_invsqrt.shape[0]]
    nacon = nacon_in[0]
    iefcadr = island_efcadr_in[worldid, islandid]
    ine = island_ne_in[worldid, islandid]
    inf = island_nf_in[worldid, islandid]
    inv = island_nv_in[worldid, islandid]
    idofadr = island_idofadr_in[worldid, islandid]
    isle_nefc_end = iefcadr + island_nefc_in[worldid, islandid]

    quad_gauss_1 = ek.float32(0.0)
    quad_gauss_2 = ek.float32(0.0)
    i = 0
    while i < inv:
        idof = idofadr + i
        search = search_in[worldid, idof]
        quad_gauss_1 = quad_gauss_1 + search * (iMa_in[worldid, idof] - ifrc_smooth_in[worldid, idof])
        quad_gauss_2 = quad_gauss_2 + 0.5 * search * mv_in[worldid, idof]
        i += 1
    quad_gauss = ek.vec3(0.0, quad_gauss_1, quad_gauss_2)

    snorm = ek.math.sqrt(island_search_dot_in[worldid, islandid])
    scale = meaninertia * ek.float32(inv)
    gtol = ek.math.max(tolerance * ls_tolerance * snorm * scale, ek.float32(1.0e-6))

    p0 = ek.vec3(quad_gauss[0], quad_gauss[1], 2.0 * quad_gauss[2])
    p0 = p0 + _linesearch_island_eval_rows(
        0.0,
        worldid,
        iefcadr,
        isle_nefc_end,
        nefc_limit,
        ine,
        inf,
        impratio_invsqrt,
        nacon,
        contact_friction_in,
        contact_dim_in,
        contact_efc_address_in,
        map_efc2iefc_in,
        iefc_type_in,
        iefc_id_in,
        iefc_D_in,
        iefc_frictionloss_in,
        Jaref_in,
        jv_in,
    )
    p0 = ek.vec3(0.0, p0[1], p0[2])

    lo_alpha_in = -_safe_div_solver(p0[1], p0[2])
    lo_in = _eval_pt(quad_gauss, lo_alpha_in)
    lo_in = lo_in + _linesearch_island_eval_rows(
        lo_alpha_in,
        worldid,
        iefcadr,
        isle_nefc_end,
        nefc_limit,
        ine,
        inf,
        impratio_invsqrt,
        nacon,
        contact_friction_in,
        contact_dim_in,
        contact_efc_address_in,
        map_efc2iefc_in,
        iefc_type_in,
        iefc_id_in,
        iefc_D_in,
        iefc_frictionloss_in,
        Jaref_in,
        jv_in,
    )

    alpha = ek.float32(0.0)
    if ek.math.abs(lo_in[1]) < gtol and lo_in[0] < 0.0:
        alpha = lo_alpha_in
    else:
        lo_less = lo_in[1] < p0[1]
        lo = p0
        lo_alpha = ek.float32(0.0)
        hi = lo_in
        hi_alpha = lo_alpha_in
        if lo_less:
            lo = lo_in
            lo_alpha = lo_alpha_in
            hi = p0
            hi_alpha = 0.0

        iteration = 0
        while iteration < opt_ls_iterations:
            lo_next_alpha = lo_alpha - _safe_div_solver(lo[1], lo[2])
            hi_next_alpha = hi_alpha - _safe_div_solver(hi[1], hi[2])
            mid_alpha = 0.5 * (lo_alpha + hi_alpha)

            lo_next = _eval_pt(quad_gauss, lo_next_alpha)
            hi_next = _eval_pt(quad_gauss, hi_next_alpha)
            mid = _eval_pt(quad_gauss, mid_alpha)
            lo_next = lo_next + _linesearch_island_eval_rows(
                lo_next_alpha,
                worldid,
                iefcadr,
                isle_nefc_end,
                nefc_limit,
                ine,
                inf,
                impratio_invsqrt,
                nacon,
                contact_friction_in,
                contact_dim_in,
                contact_efc_address_in,
                map_efc2iefc_in,
                iefc_type_in,
                iefc_id_in,
                iefc_D_in,
                iefc_frictionloss_in,
                Jaref_in,
                jv_in,
            )
            hi_next = hi_next + _linesearch_island_eval_rows(
                hi_next_alpha,
                worldid,
                iefcadr,
                isle_nefc_end,
                nefc_limit,
                ine,
                inf,
                impratio_invsqrt,
                nacon,
                contact_friction_in,
                contact_dim_in,
                contact_efc_address_in,
                map_efc2iefc_in,
                iefc_type_in,
                iefc_id_in,
                iefc_D_in,
                iefc_frictionloss_in,
                Jaref_in,
                jv_in,
            )
            mid = mid + _linesearch_island_eval_rows(
                mid_alpha,
                worldid,
                iefcadr,
                isle_nefc_end,
                nefc_limit,
                ine,
                inf,
                impratio_invsqrt,
                nacon,
                contact_friction_in,
                contact_dim_in,
                contact_efc_address_in,
                map_efc2iefc_in,
                iefc_type_in,
                iefc_id_in,
                iefc_D_in,
                iefc_frictionloss_in,
                Jaref_in,
                jv_in,
            )

            swap_lo = False
            if _in_bracket(lo, lo_next):
                lo = lo_next
                lo_alpha = lo_next_alpha
                swap_lo = True
            if _in_bracket(lo, mid):
                lo = mid
                lo_alpha = mid_alpha
                swap_lo = True
            if _in_bracket(lo, hi_next):
                lo = hi_next
                lo_alpha = hi_next_alpha
                swap_lo = True

            swap_hi = False
            if _in_bracket(hi, hi_next):
                hi = hi_next
                hi_alpha = hi_next_alpha
                swap_hi = True
            if _in_bracket(hi, mid):
                hi = mid
                hi_alpha = mid_alpha
                swap_hi = True
            if _in_bracket(hi, lo_next):
                hi = lo_next
                hi_alpha = lo_next_alpha
                swap_hi = True

            if lo[0] < 0.0 or hi[0] < 0.0:
                if lo[0] < hi[0]:
                    alpha = lo_alpha
                else:
                    alpha = hi_alpha

            if (not swap_lo and not swap_hi) or (lo[1] < 0.0 and lo[1] > -gtol) or (hi[1] > 0.0 and hi[1] < gtol):
                break
            iteration += 1

    island_alpha_out[worldid, islandid] = alpha


@ek.func
def _line_search_block_reduce_vec3_tree(
    values: ek.intrinsic.shared_array[ek.float32],
    cost_offset: int,
    grad_offset: int,
    hess_offset: int,
    reduction_width: int,
) -> ek.vec3:
    """Reduce one vec3 per lane with a lane-parallel shared-memory tree.

    Every lane in the workgroup must call this, and the caller must have written
    its own partial and synchronized beforehand.  Level `step` folds the block
    at `lane + step` into the block at `lane`; the `lane + step < width` guard
    keeps trailing blocks out of the fold, so widths that are not a power of two
    are covered as well.  The tree covers the full 512-lane capacity, and the
    result is copied into registers before the closing barrier so the caller can
    reuse the same scratch for the next reduction.  Levels beyond the reduction
    width are skipped entirely, so a narrow workgroup does not pay for barriers
    it cannot use.
    """
    lane = ek.intrinsic.local_id()
    step = 1
    for _reduce_level in range(9):
        if step < reduction_width:
            if lane % (step * 2) == 0 and lane + step < reduction_width:
                values[cost_offset + lane] = values[cost_offset + lane] + values[cost_offset + lane + step]
                values[grad_offset + lane] = values[grad_offset + lane] + values[grad_offset + lane + step]
                values[hess_offset + lane] = values[hess_offset + lane] + values[hess_offset + lane + step]
            ek.intrinsic.syncthreads()
        step = step * 2
    result = ek.vec3(values[cost_offset], values[grad_offset], values[hess_offset])
    ek.intrinsic.syncthreads()
    return result


@cache_kernel
def _linesearch_iterative_tile(
    is_sparse: int,
    fuse_jv: int,
    ls_iterations: int,
    nv: int,
):
    """Build the tiled iterative line search for one compile-time configuration.

    Mirrors Warp's ``_linesearch_iterative_kernel(ls_iterations, cone_type,
    fuse_jv, is_sparse)`` kernel factory: the configuration scalars become
    compile-time constants so the per-constraint loops lose their runtime
    branches and bound checks.  ``is_elliptic`` stays a runtime argument
    because the shared point-evaluation helpers switch on it.
    """
    IS_SPARSE = ek.static(int(is_sparse))
    FUSE_JV = ek.static(int(fuse_jv))
    LS_ITERATIONS = ek.static(int(ls_iterations))
    NV = ek.static(int(nv))

    @ek.kernel
    def _linesearch_iterative_tile_kernel(
        is_elliptic: int,
        opt_tolerance: ek.array[ek.float32],
        opt_ls_tolerance: ek.array[ek.float32],
        opt_impratio_invsqrt: ek.array[ek.float32],
        stat_meaninertia: ek.array[ek.float32],
        ne_in: ek.array[ek.int32],
        nf_in: ek.array[ek.int32],
        nefc_in: ek.array[ek.int32],
        qfrc_smooth_in: ek.array2d[ek.float32],
        contact_friction_in: ek.array[vec5],
        contact_dim_in: ek.array[ek.int32],
        contact_efc_address_in: ek.array2d[ek.int32],
        efc_type_in: ek.array2d[ek.int32],
        efc_id_in: ek.array2d[ek.int32],
        efc_J_rownnz_in: ek.array2d[ek.int32],
        efc_J_rowadr_in: ek.array2d[ek.int32],
        efc_J_colind_in: ek.array3d[ek.int32],
        efc_J_in: ek.array3d[ek.float32],
        efc_D_in: ek.array2d[ek.float32],
        efc_frictionloss_in: ek.array2d[ek.float32],
        njmax_in: int,
        nacon_in: ek.array[ek.int32],
        ctx_search_in: ek.array2d[ek.float32],
        ctx_search_dot_in: ek.array[ek.float32],
        ctx_mv_in: ek.array2d[ek.float32],
        ctx_jv_in: ek.array2d[ek.float32],
        ctx_done_in: ek.array[bool],
        qacc_out: ek.array2d[ek.float32],
        efc_Ma_out: ek.array2d[ek.float32],
        ctx_Jaref_out: ek.array2d[ek.float32],
        ctx_jv_out: ek.array2d[ek.float32],
        ctx_quad_out: ek.array2d[ek.vec3],
        ctx_improvement_out: ek.array[ek.float32],
    ):
        worldid = ek.tid()
        lane = ek.intrinsic.local_id()
        group_size = ek.tile.group_size()
        # One three-component scratch buffer is reused by every vec3 reduction: the
        # tree helper returns in registers and closes with a barrier, so the next
        # reduction can overwrite the same region.
        shared_reduce = ek.intrinsic.shared_array(ek.float32, 1536)
        if ctx_done_in[worldid]:
            return

        ne = ne_in[worldid]
        nf = nf_in[worldid]
        nefc = _min_int(njmax_in, nefc_in[worldid])
        impratio_invsqrt = opt_impratio_invsqrt[worldid % opt_impratio_invsqrt.shape[0]]
        nacon = nacon_in[0]
        efc_steps = (nefc + group_size - 1) // group_size
        dof_steps = (nv + group_size - 1) // group_size

        if lane < group_size:
            for efc_step in range(efc_steps):
                efcid = lane + efc_step * group_size
                if efcid < nefc:
                    if ek.static(FUSE_JV != 0):
                        acc = ek.float32(0.0)
                        if ek.static(IS_SPARSE != 0):
                            rownnz = efc_J_rownnz_in[worldid, efcid]
                            rowadr = efc_J_rowadr_in[worldid, efcid]
                            for k in range(rownnz):
                                sid = rowadr + k
                                dofid = efc_J_colind_in[worldid, 0, sid]
                                acc = acc + efc_J_in[worldid, 0, sid] * ctx_search_in[worldid, dofid]
                        else:
                            for dofid in range(NV):
                                acc = acc + efc_J_in[worldid, efcid, dofid] * ctx_search_in[worldid, dofid]
                        ctx_jv_out[worldid, efcid] = acc
                    else:
                        ctx_jv_out[worldid, efcid] = ctx_jv_in[worldid, efcid]
        ek.intrinsic.syncthreads()

        if is_elliptic != 0:
            if lane < group_size:
                for efc_step in range(efc_steps):
                    efcid = lane + efc_step * group_size
                    if efcid < nefc:
                        _line_search_iterative_quad_elliptic(
                            efcid,
                            worldid,
                            impratio_invsqrt,
                            nacon,
                            contact_friction_in,
                            contact_dim_in,
                            contact_efc_address_in,
                            efc_type_in,
                            efc_id_in,
                            efc_D_in,
                            ctx_Jaref_out,
                            ctx_jv_out,
                            ctx_quad_out,
                        )
            ek.intrinsic.syncthreads()

        local_q1 = ek.float32(0.0)
        local_q2 = ek.float32(0.0)
        if lane < group_size:
            for dof_step in range(dof_steps):
                dofid = lane + dof_step * group_size
                if dofid < nv:
                    search = ctx_search_in[worldid, dofid]
                    local_q1 = local_q1 + search * (efc_Ma_out[worldid, dofid] - qfrc_smooth_in[worldid, dofid])
                    local_q2 = local_q2 + ek.float32(0.5) * search * ctx_mv_in[worldid, dofid]
        if lane < group_size:
            shared_reduce[lane] = ek.float32(0.0)
            shared_reduce[group_size + lane] = local_q1
            shared_reduce[2 * group_size + lane] = local_q2
        ek.intrinsic.syncthreads()
        quad_gauss_sum = _line_search_block_reduce_vec3_tree(
            shared_reduce, 0, group_size, 2 * group_size, group_size
        )
        quad_gauss = ek.vec3(ek.float32(0.0), quad_gauss_sum[1], quad_gauss_sum[2])
        local_p0 = ek.vec3(ek.float32(0.0), ek.float32(0.0), ek.float32(0.0))
        if lane < group_size:
            for efc_step in range(efc_steps):
                efcid = lane + efc_step * group_size
                if efcid < nefc:
                    local_p0 = local_p0 + _efc_eval_iterative(
                        is_elliptic,
                        efcid,
                        worldid,
                        ek.float32(0.0),
                        ne,
                        nf,
                        impratio_invsqrt,
                        nacon,
                        contact_friction_in,
                        contact_efc_address_in,
                        efc_type_in,
                        efc_id_in,
                        efc_D_in,
                        efc_frictionloss_in,
                        ctx_Jaref_out,
                        ctx_jv_out,
                        ctx_quad_out,
                    )
        if lane < group_size:
            shared_reduce[lane] = local_p0[0]
            shared_reduce[group_size + lane] = local_p0[1]
            shared_reduce[2 * group_size + lane] = local_p0[2]
        ek.intrinsic.syncthreads()
        p0_sum = _line_search_block_reduce_vec3_tree(
            shared_reduce, 0, group_size, 2 * group_size, group_size
        )
        p0 = _eval_pt(quad_gauss, ek.float32(0.0)) + p0_sum
        p0 = ek.vec3(ek.float32(0.0), p0[1], p0[2])
        lo_alpha_in = -_safe_div_solver(p0[1], p0[2])

        local_lo_in = ek.vec3(ek.float32(0.0), ek.float32(0.0), ek.float32(0.0))
        if lane < group_size:
            for efc_step in range(efc_steps):
                efcid = lane + efc_step * group_size
                if efcid < nefc:
                    local_lo_in = local_lo_in + _efc_eval_iterative(
                        is_elliptic,
                        efcid,
                        worldid,
                        lo_alpha_in,
                        ne,
                        nf,
                        impratio_invsqrt,
                        nacon,
                        contact_friction_in,
                        contact_efc_address_in,
                        efc_type_in,
                        efc_id_in,
                        efc_D_in,
                        efc_frictionloss_in,
                        ctx_Jaref_out,
                        ctx_jv_out,
                        ctx_quad_out,
                    )
        if lane < group_size:
            shared_reduce[lane] = local_lo_in[0]
            shared_reduce[group_size + lane] = local_lo_in[1]
            shared_reduce[2 * group_size + lane] = local_lo_in[2]
        ek.intrinsic.syncthreads()
        lo_sum = _line_search_block_reduce_vec3_tree(
            shared_reduce, 0, group_size, 2 * group_size, group_size
        )
        lo_in = _eval_pt(quad_gauss, lo_alpha_in) + lo_sum

        tolerance = opt_tolerance[worldid % opt_tolerance.shape[0]]
        ls_tolerance = opt_ls_tolerance[worldid % opt_ls_tolerance.shape[0]]
        meaninertia = stat_meaninertia[worldid % stat_meaninertia.shape[0]]
        snorm = ek.math.sqrt(ctx_search_dot_in[worldid])
        scale = meaninertia * ek.float32(nv)
        gtol = ek.math.max(tolerance * ls_tolerance * snorm * scale, ek.float32(1.0e-6))
        alpha = ek.float32(0.0)
        improvement = ek.float32(0.0)
        if ek.math.abs(lo_in[1]) < gtol and lo_in[0] < ek.float32(0.0):
            alpha = lo_alpha_in
            improvement = -lo_in[0]
        else:
            lo = p0
            lo_alpha = ek.float32(0.0)
            hi = lo_in
            hi_alpha = lo_alpha_in
            if lo_in[1] < p0[1]:
                lo = lo_in
                lo_alpha = lo_alpha_in
                hi = p0
                hi_alpha = ek.float32(0.0)

            for _ls_iteration in range(LS_ITERATIONS):
                lo_next_alpha = lo_alpha - _safe_div_solver(lo[1], lo[2])
                hi_next_alpha = hi_alpha - _safe_div_solver(hi[1], hi[2])
                mid_alpha = ek.float32(0.5) * (lo_alpha + hi_alpha)
                local_lo = ek.vec3(ek.float32(0.0), ek.float32(0.0), ek.float32(0.0))
                local_hi = ek.vec3(ek.float32(0.0), ek.float32(0.0), ek.float32(0.0))
                local_mid = ek.vec3(ek.float32(0.0), ek.float32(0.0), ek.float32(0.0))
                if lane < group_size:
                    for efc_step in range(efc_steps):
                        efcid = lane + efc_step * group_size
                        if efcid < nefc:
                            row_lo, row_hi, row_mid = _efc_eval_3alphas_iterative(
                                is_elliptic,
                                efcid,
                                worldid,
                                lo_next_alpha,
                                hi_next_alpha,
                                mid_alpha,
                                ne,
                                nf,
                                impratio_invsqrt,
                                nacon,
                                contact_friction_in,
                                contact_efc_address_in,
                                efc_type_in,
                                efc_id_in,
                                efc_D_in,
                                efc_frictionloss_in,
                                ctx_Jaref_out,
                                ctx_jv_out,
                                ctx_quad_out,
                            )
                            local_lo = local_lo + row_lo
                            local_hi = local_hi + row_hi
                            local_mid = local_mid + row_mid
                if lane < group_size:
                    shared_reduce[lane] = local_lo[0]
                    shared_reduce[group_size + lane] = local_lo[1]
                    shared_reduce[2 * group_size + lane] = local_lo[2]
                ek.intrinsic.syncthreads()
                lo_next_sum = _line_search_block_reduce_vec3_tree(
                    shared_reduce, 0, group_size, 2 * group_size, group_size
                )
                lo_next = _eval_pt(quad_gauss, lo_next_alpha) + lo_next_sum
                if lane < group_size:
                    shared_reduce[lane] = local_hi[0]
                    shared_reduce[group_size + lane] = local_hi[1]
                    shared_reduce[2 * group_size + lane] = local_hi[2]
                ek.intrinsic.syncthreads()
                hi_next_sum = _line_search_block_reduce_vec3_tree(
                    shared_reduce, 0, group_size, 2 * group_size, group_size
                )
                hi_next = _eval_pt(quad_gauss, hi_next_alpha) + hi_next_sum
                if lane < group_size:
                    shared_reduce[lane] = local_mid[0]
                    shared_reduce[group_size + lane] = local_mid[1]
                    shared_reduce[2 * group_size + lane] = local_mid[2]
                ek.intrinsic.syncthreads()
                mid_sum = _line_search_block_reduce_vec3_tree(
                    shared_reduce, 0, group_size, 2 * group_size, group_size
                )
                mid = _eval_pt(quad_gauss, mid_alpha) + mid_sum

                swap_lo = 0
                if _in_bracket(lo, lo_next):
                    lo = lo_next
                    lo_alpha = lo_next_alpha
                    swap_lo = 1
                if _in_bracket(lo, mid):
                    lo = mid
                    lo_alpha = mid_alpha
                    swap_lo = 1
                if _in_bracket(lo, hi_next):
                    lo = hi_next
                    lo_alpha = hi_next_alpha
                    swap_lo = 1

                swap_hi = 0
                if _in_bracket(hi, hi_next):
                    hi = hi_next
                    hi_alpha = hi_next_alpha
                    swap_hi = 1
                if _in_bracket(hi, mid):
                    hi = mid
                    hi_alpha = mid_alpha
                    swap_hi = 1
                if _in_bracket(hi, lo_next):
                    hi = lo_next
                    hi_alpha = lo_next_alpha
                    swap_hi = 1

                ls_done = (swap_lo == 0 and swap_hi == 0) or (lo[1] < ek.float32(0.0) and lo[1] > -gtol) or (hi[1] > ek.float32(0.0) and hi[1] < gtol)
                # Warp adopts this iteration's better bracket endpoint whenever
                # either endpoint has a negative cost; keeping a running best
                # instead changes the accepted step and the Newton iteration
                # count, so match the reference exactly.
                improved = lo[0] < ek.float32(0.0) or hi[0] < ek.float32(0.0)
                lo_better = lo[0] < hi[0]
                best_alpha = ek.where(lo_better, lo_alpha, hi_alpha)
                best_delta = ek.where(lo_better, lo[0], hi[0])
                if improved:
                    alpha = best_alpha
                    improvement = -best_delta
                if ls_done:
                    break

        if lane < group_size:
            for dof_step in range(dof_steps):
                dofid = lane + dof_step * group_size
                if dofid < nv:
                    qacc_out[worldid, dofid] = qacc_out[worldid, dofid] + alpha * ctx_search_in[worldid, dofid]
                    efc_Ma_out[worldid, dofid] = efc_Ma_out[worldid, dofid] + alpha * ctx_mv_in[worldid, dofid]
            for efc_step in range(efc_steps):
                efcid = lane + efc_step * group_size
                if efcid < nefc:
                    ctx_Jaref_out[worldid, efcid] = ctx_Jaref_out[worldid, efcid] + alpha * ctx_jv_out[worldid, efcid]
        if lane == 0:
            ctx_improvement_out[worldid] = improvement


    return _linesearch_iterative_tile_kernel


@ek.kernel
def _linesearch_iterative_kernel(
    is_elliptic: int,
    is_sparse: int,
    fuse_jv: int,
    ls_iterations: int,
    nv: int,
    block_dim_in: int,
    opt_tolerance: ek.array[ek.float32],
    opt_ls_tolerance: ek.array[ek.float32],
    opt_impratio_invsqrt: ek.array[ek.float32],
    stat_meaninertia: ek.array[ek.float32],
    ne_in: ek.array[ek.int32],
    nf_in: ek.array[ek.int32],
    nefc_in: ek.array[ek.int32],
    qfrc_smooth_in: ek.array2d[ek.float32],
    contact_friction_in: ek.array[vec5],
    contact_dim_in: ek.array[ek.int32],
    contact_efc_address_in: ek.array2d[ek.int32],
    efc_type_in: ek.array2d[ek.int32],
    efc_id_in: ek.array2d[ek.int32],
    efc_J_rownnz_in: ek.array2d[ek.int32],
    efc_J_rowadr_in: ek.array2d[ek.int32],
    efc_J_colind_in: ek.array3d[ek.int32],
    efc_J_in: ek.array3d[ek.float32],
    efc_D_in: ek.array2d[ek.float32],
    efc_frictionloss_in: ek.array2d[ek.float32],
    njmax_in: int,
    nacon_in: ek.array[ek.int32],
    ctx_search_in: ek.array2d[ek.float32],
    ctx_search_dot_in: ek.array[ek.float32],
    ctx_mv_in: ek.array2d[ek.float32],
    ctx_jv_in: ek.array2d[ek.float32],
    ctx_done_in: ek.array[bool],
    qacc_out: ek.array2d[ek.float32],
    efc_Ma_out: ek.array2d[ek.float32],
    ctx_Jaref_out: ek.array2d[ek.float32],
    ctx_jv_out: ek.array2d[ek.float32],
    ctx_quad_out: ek.array2d[ek.vec3],
    ctx_improvement_out: ek.array[ek.float32],
):
    worldid = ek.tid()
    if ctx_done_in[worldid]:
        return

    ne = ne_in[worldid]
    nf = nf_in[worldid]
    nefc = _min_int(njmax_in, nefc_in[worldid])
    active_lanes = _min_int(block_dim_in, nefc)
    if active_lanes < 1:
        active_lanes = 1
    impratio_invsqrt = opt_impratio_invsqrt[worldid % opt_impratio_invsqrt.shape[0]]
    nacon = nacon_in[0]

    # With fuse_jv disabled, the preceding J@search launch already populated
    # ctx_jv_in and callers pass that same array as ctx_jv_out.
    for efcid in range(nefc):
        if fuse_jv != 0:
            acc = ek.float32(0.0)
            if is_sparse != 0:
                rownnz = efc_J_rownnz_in[worldid, efcid]
                rowadr = efc_J_rowadr_in[worldid, efcid]
                for k in range(rownnz):
                    sid = rowadr + k
                    dofid = efc_J_colind_in[worldid, 0, sid]
                    acc = acc + efc_J_in[worldid, 0, sid] * ctx_search_in[worldid, dofid]
            else:
                for dofid in range(nv):
                    acc = acc + efc_J_in[worldid, efcid, dofid] * ctx_search_in[worldid, dofid]
            ctx_jv_out[worldid, efcid] = acc

    if is_elliptic != 0:
        for efcid in range(nefc):
            _line_search_iterative_quad_elliptic(
                efcid,
                worldid,
                impratio_invsqrt,
                nacon,
                contact_friction_in,
                contact_dim_in,
                contact_efc_address_in,
                efc_type_in,
                efc_id_in,
                efc_D_in,
                ctx_Jaref_out,
                ctx_jv_out,
                ctx_quad_out,
            )

    gauss_cost = ek.intrinsic.local_array(ek.float32, 512)
    gauss_q1 = ek.intrinsic.local_array(ek.float32, 512)
    gauss_q2 = ek.intrinsic.local_array(ek.float32, 512)
    for lane in range(active_lanes):
        local_q1 = ek.float32(0.0)
        local_q2 = ek.float32(0.0)
        num_steps = (nv - lane + active_lanes - 1) // active_lanes
        for step in range(num_steps):
            dofid = lane + step * active_lanes
            search = ctx_search_in[worldid, dofid]
            local_q1 = local_q1 + search * (efc_Ma_out[worldid, dofid] - qfrc_smooth_in[worldid, dofid])
            local_q2 = local_q2 + ek.float32(0.5) * search * ctx_mv_in[worldid, dofid]
        gauss_cost[lane] = ek.float32(0.0)
        gauss_q1[lane] = local_q1
        gauss_q2[lane] = local_q2
    quad_gauss = _line_search_iterative_reduce_vec3_tree(
        gauss_cost,
        gauss_q1,
        gauss_q2,
        active_lanes,
    )

    tolerance = opt_tolerance[worldid % opt_tolerance.shape[0]]
    ls_tolerance = opt_ls_tolerance[worldid % opt_ls_tolerance.shape[0]]
    meaninertia = stat_meaninertia[worldid % stat_meaninertia.shape[0]]
    snorm = ek.math.sqrt(ctx_search_dot_in[worldid])
    scale = meaninertia * ek.float32(nv)
    gtol = ek.math.max(tolerance * ls_tolerance * snorm * scale, ek.float32(1.0e-6))
    p0 = _line_search_iterative_eval_alpha(
        is_elliptic,
        active_lanes,
        quad_gauss,
        ek.float32(0.0),
        worldid,
        ne,
        nf,
        nefc,
        impratio_invsqrt,
        nacon,
        contact_friction_in,
        contact_efc_address_in,
        efc_type_in,
        efc_id_in,
        efc_D_in,
        efc_frictionloss_in,
        ctx_Jaref_out,
        ctx_jv_out,
        ctx_quad_out,
    )
    p0 = ek.vec3(ek.float32(0.0), p0[1], p0[2])
    lo_alpha_in = -_safe_div_solver(p0[1], p0[2])
    lo_in = _line_search_iterative_eval_alpha(
        is_elliptic,
        active_lanes,
        quad_gauss,
        lo_alpha_in,
        worldid,
        ne,
        nf,
        nefc,
        impratio_invsqrt,
        nacon,
        contact_friction_in,
        contact_efc_address_in,
        efc_type_in,
        efc_id_in,
        efc_D_in,
        efc_frictionloss_in,
        ctx_Jaref_out,
        ctx_jv_out,
        ctx_quad_out,
    )

    alpha = ek.float32(0.0)
    improvement = ek.float32(0.0)
    if ek.math.abs(lo_in[1]) < gtol and lo_in[0] < ek.float32(0.0):
        alpha = lo_alpha_in
        improvement = -lo_in[0]
    else:
        lo = p0
        lo_alpha = ek.float32(0.0)
        hi = lo_in
        hi_alpha = lo_alpha_in
        if lo_in[1] < p0[1]:
            lo = lo_in
            lo_alpha = lo_alpha_in
            hi = p0
            hi_alpha = ek.float32(0.0)

        for _ls_iteration in range(ls_iterations):
            lo_next_alpha = lo_alpha - _safe_div_solver(lo[1], lo[2])
            hi_next_alpha = hi_alpha - _safe_div_solver(hi[1], hi[2])
            mid_alpha = ek.float32(0.5) * (lo_alpha + hi_alpha)
            lo_next, hi_next, mid = _line_search_iterative_eval_3alphas(
                is_elliptic,
                active_lanes,
                quad_gauss,
                lo_next_alpha,
                hi_next_alpha,
                mid_alpha,
                worldid,
                ne,
                nf,
                nefc,
                impratio_invsqrt,
                nacon,
                contact_friction_in,
                contact_efc_address_in,
                efc_type_in,
                efc_id_in,
                efc_D_in,
                efc_frictionloss_in,
                ctx_Jaref_out,
                ctx_jv_out,
                ctx_quad_out,
            )

            swap_lo = 0
            if _in_bracket(lo, lo_next):
                lo = lo_next
                lo_alpha = lo_next_alpha
                swap_lo = 1
            if _in_bracket(lo, mid):
                lo = mid
                lo_alpha = mid_alpha
                swap_lo = 1
            if _in_bracket(lo, hi_next):
                lo = hi_next
                lo_alpha = hi_next_alpha
                swap_lo = 1

            swap_hi = 0
            if _in_bracket(hi, hi_next):
                hi = hi_next
                hi_alpha = hi_next_alpha
                swap_hi = 1
            if _in_bracket(hi, mid):
                hi = mid
                hi_alpha = mid_alpha
                swap_hi = 1
            if _in_bracket(hi, lo_next):
                hi = lo_next
                hi_alpha = lo_next_alpha
                swap_hi = 1

            ls_done = (swap_lo == 0 and swap_hi == 0) or (lo[1] < ek.float32(0.0) and lo[1] > -gtol) or (hi[1] > ek.float32(0.0) and hi[1] < gtol)
            improved = lo[0] < ek.float32(0.0) or hi[0] < ek.float32(0.0)
            lo_better = lo[0] < hi[0]
            best_alpha = ek.where(lo_better, lo_alpha, hi_alpha)
            best_delta = ek.where(lo_better, lo[0], hi[0])
            if improved:
                alpha = best_alpha
                improvement = -best_delta
            if ls_done:
                break

    for dofid in range(nv):
        qacc_out[worldid, dofid] = qacc_out[worldid, dofid] + alpha * ctx_search_in[worldid, dofid]
        efc_Ma_out[worldid, dofid] = efc_Ma_out[worldid, dofid] + alpha * ctx_mv_in[worldid, dofid]

    for efcid in range(nefc):
        ctx_Jaref_out[worldid, efcid] = ctx_Jaref_out[worldid, efcid] + alpha * ctx_jv_out[worldid, efcid]
    ctx_improvement_out[worldid] = improvement


@ek.kernel
def _solve_prev_grad_Mgrad_island(
    nidof_in: ek.array[ek.int32],
    grad_in: ek.array2d[ek.float32],
    Mgrad_in: ek.array2d[ek.float32],
    idof_islandid_in: ek.array2d[ek.int32],
    island_done_in: ek.array2d[bool],
    prev_grad_out: ek.array2d[ek.float32],
    prev_Mgrad_out: ek.array2d[ek.float32],
):
    worldid, idof = ek.tid()
    if idof >= nidof_in[worldid]:
        return
    islandid = idof_islandid_in[worldid, idof]
    if islandid >= 0 and not island_done_in[worldid, islandid]:
        prev_grad_out[worldid, idof] = grad_in[worldid, idof]
        prev_Mgrad_out[worldid, idof] = Mgrad_in[worldid, idof]


@ek.kernel
def _solve_beta_island_accumulate(
    nidof_in: ek.array[ek.int32],
    idof_islandid_in: ek.array2d[ek.int32],
    grad_in: ek.array2d[ek.float32],
    Mgrad_in: ek.array2d[ek.float32],
    prev_grad_in: ek.array2d[ek.float32],
    prev_Mgrad_in: ek.array2d[ek.float32],
    island_done_in: ek.array2d[bool],
    island_beta_num_out: ek.array2d[ek.float32],
    island_beta_den_out: ek.array2d[ek.float32],
):
    worldid, idof = ek.tid()
    if idof >= nidof_in[worldid]:
        return
    islandid = idof_islandid_in[worldid, idof]
    if islandid >= 0 and not island_done_in[worldid, islandid]:
        pMg = prev_Mgrad_in[worldid, idof]
        num = grad_in[worldid, idof] * (Mgrad_in[worldid, idof] - pMg)
        den = prev_grad_in[worldid, idof] * pMg
        ek.intrinsic.atomic_add(island_beta_num_out[worldid], islandid, num)
        ek.intrinsic.atomic_add(island_beta_den_out[worldid], islandid, den)


@ek.kernel
def _solve_beta_island_finalize(
    nisland_in: ek.array[ek.int32],
    island_beta_num_in: ek.array2d[ek.float32],
    island_beta_den_in: ek.array2d[ek.float32],
    island_done_in: ek.array2d[bool],
    island_beta_out: ek.array2d[ek.float32],
):
    worldid, islandid = ek.tid()
    if islandid >= nisland_in[worldid]:
        return
    if island_done_in[worldid, islandid]:
        island_beta_out[worldid, islandid] = 0.0
    else:
        den = ek.math.max(ek.float32(MJ_MINVAL), island_beta_den_in[worldid, islandid])
        island_beta_out[worldid, islandid] = ek.math.max(ek.float32(0.0), island_beta_num_in[worldid, islandid] / den)


@ek.kernel
def _solve_search_update_island(
    opt_solver: int,
    nidof_in: ek.array[ek.int32],
    Mgrad_in: ek.array2d[ek.float32],
    search_in: ek.array2d[ek.float32],
    island_beta_in: ek.array2d[ek.float32],
    idof_islandid_in: ek.array2d[ek.int32],
    island_done_in: ek.array2d[bool],
    search_out: ek.array2d[ek.float32],
    island_search_dot_out: ek.array2d[ek.float32],
):
    worldid, idof = ek.tid()
    if idof >= nidof_in[worldid]:
        return
    islandid = idof_islandid_in[worldid, idof]
    if islandid >= 0 and not island_done_in[worldid, islandid]:
        search = -Mgrad_in[worldid, idof]
        if opt_solver == SolverType.CG:
            search = search + island_beta_in[worldid, islandid] * search_in[worldid, idof]
        search_out[worldid, idof] = search
        ek.intrinsic.atomic_add(island_search_dot_out[worldid], islandid, search * search)


@ek.kernel
def _solve_cg_finalize(
    nv: int,
    opt_tolerance: ek.array[ek.float32],
    opt_iterations: int,
    stat_meaninertia: ek.array[ek.float32],
    ctx_beta_num_in: ek.array[ek.float32],
    ctx_beta_den_in: ek.array[ek.float32],
    ctx_improvement_in: ek.array[ek.float32],
    ctx_done_in: ek.array[bool],
    ctx_grad_dot_in: ek.array[ek.float32],
    solver_niter_out: ek.array[ek.int32],
    ctx_beta_out: ek.array[ek.float32],
    nsolving_out: ek.array[ek.int32],
    ctx_done_out: ek.array[bool],
):
    wid = ek.tid()
    if ctx_done_in[wid]:
        return
    ctx_beta_out[wid] = ek.math.max(
        ek.float32(0.0),
        ctx_beta_num_in[wid] / ek.math.max(ek.float32(MJ_MINVAL), ctx_beta_den_in[wid]),
    )
    solver_niter_out[wid] = solver_niter_out[wid] + 1
    tolerance = opt_tolerance[wid % opt_tolerance.shape[0]]
    meaninertia = stat_meaninertia[wid % stat_meaninertia.shape[0]]
    improvement = _rescale(nv, meaninertia, ctx_improvement_in[wid])
    gradient = _rescale(nv, meaninertia, ek.math.sqrt(ctx_grad_dot_in[wid]))
    if improvement < tolerance or gradient < tolerance or solver_niter_out[wid] == opt_iterations:
        ctx_done_out[wid] = True
        ek.intrinsic.atomic_sub(nsolving_out, 0, 1)


@ek.kernel
def _solve_init_jaref_kernel(
    is_sparse: int,
    nv: int,
    nefc_in: ek.array[ek.int32],
    qacc_in: ek.array2d[ek.float32],
    rownnz_in: ek.array2d[ek.int32],
    rowadr_in: ek.array2d[ek.int32],
    colind_in: ek.array3d[ek.int32],
    J_in: ek.array3d[ek.float32],
    aref_in: ek.array2d[ek.float32],
    Jaref_out: ek.array2d[ek.float32],
):
    wid, efcid = ek.tid()
    if efcid >= nefc_in[wid]:
        return
    acc = ek.float32(0.0)
    if is_sparse != 0:
        rownnz = rownnz_in[wid, efcid]
        rowadr = rowadr_in[wid, efcid]
        k = 0
        while k < rownnz:
            sid = rowadr + k
            dofid = colind_in[wid, 0, sid]
            acc = acc + J_in[wid, 0, sid] * qacc_in[wid, dofid]
            k += 1
    else:
        dofid = 0
        while dofid < nv:
            acc = acc + J_in[wid, efcid, dofid] * qacc_in[wid, dofid]
            dofid += 1
    Jaref_out[wid, efcid] = acc - aref_in[wid, efcid]


@ek.kernel
def _solve_init_jaref_mul_m_graph(
    nv: int,
    nefc_in: ek.array[ek.int32],
    use_warmstart: int,
    qacc_warmstart_in: ek.array2d[ek.float32],
    qacc_smooth_in: ek.array2d[ek.float32],
    qacc_out: ek.array2d[ek.float32],
    J_in: ek.array3d[ek.float32],
    aref_in: ek.array2d[ek.float32],
    Jaref_out: ek.array2d[ek.float32],
    M_mulm_rowadr: ek.array[ek.int32],
    M_mulm_col: ek.array[ek.int32],
    M_mulm_madr: ek.array[ek.int32],
    M_in: ek.array2d[ek.float32],
    Ma_out: ek.array2d[ek.float32],
):
    wid, idx = ek.tid()
    if idx < nv:
        qacc = qacc_warmstart_in[wid, idx]
        if use_warmstart == 0:
            qacc = qacc_smooth_in[wid, idx]
        qacc_out[wid, idx] = qacc
        acc = ek.float32(0.0)
        start = M_mulm_rowadr[idx]
        end = M_mulm_rowadr[idx + 1]
        for k in range(start, end):
            col = M_mulm_col[k]
            qacc_col = qacc_warmstart_in[wid, col]
            if use_warmstart == 0:
                qacc_col = qacc_smooth_in[wid, col]
            acc = acc + M_in[wid, M_mulm_madr[k]] * qacc_col
        Ma_out[wid, idx] = acc
    if idx < nefc_in[wid]:
        acc = ek.float32(0.0)
        for dofid in range(nv):
            qacc = qacc_warmstart_in[wid, dofid]
            if use_warmstart == 0:
                qacc = qacc_smooth_in[wid, dofid]
            acc = acc + J_in[wid, idx, dofid] * qacc
        Jaref_out[wid, idx] = acc - aref_in[wid, idx]




@ek.kernel
def _solve_init_jaref_island(
    is_sparse: int,
    nefc_in: ek.array[ek.int32],
    island_idofadr_in: ek.array2d[ek.int32],
    island_nv_in: ek.array2d[ek.int32],
    njmax_in: int,
    rownnz_in: ek.array2d[ek.int32],
    rowadr_in: ek.array2d[ek.int32],
    colind_in: ek.array3d[ek.int32],
    J_in: ek.array3d[ek.float32],
    iacc_in: ek.array2d[ek.float32],
    aref_in: ek.array2d[ek.float32],
    islandid_in: ek.array2d[ek.int32],
    done_in: ek.array2d[bool],
    Jaref_out: ek.array2d[ek.float32],
):
    wid, efcid = ek.tid()
    limit = _min_int(njmax_in, nefc_in[wid])
    if efcid >= limit:
        return
    islandid = islandid_in[wid, efcid]
    if islandid < 0 or done_in[wid, islandid]:
        return
    acc = ek.float32(0.0)
    if is_sparse != 0:
        rownnz = rownnz_in[wid, efcid]
        rowadr = rowadr_in[wid, efcid]
        for k in range(rownnz):
            sid = rowadr + k
            idof = colind_in[wid, 0, sid]
            acc = acc + J_in[wid, 0, sid] * iacc_in[wid, idof]
    else:
        idofadr = island_idofadr_in[wid, islandid]
        inv = island_nv_in[wid, islandid]
        for i in range(inv):
            idof = idofadr + i
            acc = acc + J_in[wid, efcid, idof] * iacc_in[wid, idof]
    Jaref_out[wid, efcid] = acc - aref_in[wid, efcid]


@ek.kernel
def _linesearch_jv_fused_kernel(
    is_sparse: int,
    nv: int,
    dofs_per_thread: int,
    efc_dim: int,
    nefc_in: ek.array[ek.int32],
    rownnz_in: ek.array2d[ek.int32],
    rowadr_in: ek.array2d[ek.int32],
    colind_in: ek.array3d[ek.int32],
    J_in: ek.array3d[ek.float32],
    search_in: ek.array2d[ek.float32],
    done_in: ek.array[bool],
    jv_out: ek.array2d[ek.float32],
):
    wid, efcid, dofstart = ek.tid()
    if efcid >= nefc_in[wid]:
        return
    if done_in[wid]:
        return

    acc = ek.float32(0.0)
    if is_sparse != 0:
        # Sparse rows are handled by lane zero, matching Warp's fused path.
        if dofstart == 0:
            rownnz = rownnz_in[wid, efcid]
            rowadr = rowadr_in[wid, efcid]
            for k in range(rownnz):
                sid = rowadr + k
                dofid = colind_in[wid, 0, sid]
                acc = acc + J_in[wid, 0, sid] * search_in[wid, dofid]
            jv_out[wid, efcid] = acc
        return

    if dofs_per_thread >= nv:
        for dofid in range(nv):
            acc = acc + J_in[wid, efcid, dofid] * search_in[wid, dofid]
        jv_out[wid, efcid] = acc
        return

    for i in range(dofs_per_thread):
        dofid = dofstart * dofs_per_thread + i
        if dofid < nv:
            acc = acc + J_in[wid, efcid, dofid] * search_in[wid, dofid]
    ek.intrinsic.atomic_add(jv_out[wid], efcid, acc)


@cache_kernel
def _update_gradient_cholesky(tile_size: int):
    """Reference-named small dense Cholesky load/factor/solve/store kernel."""

    TILE_SIZE = ek.static(int(tile_size))

    @ek.kernel
    def _update_gradient_cholesky_kernel(
        ctx_grad_in: ek.array2d[ek.float32],
        h_in: ek.array3d[ek.float32],
        ctx_done_in: ek.array[bool],
        ctx_Mgrad_out: ek.array2d[ek.float32],
    ):
        wid = ek.tid()
        if ctx_done_in[wid]:
            return
        mat_tile = ek.tile.load(
            h_in[wid],
            shape=(TILE_SIZE, TILE_SIZE),
            bounds_check=False,
        )
        fact_tile = ek.tile.cholesky(mat_tile, fill_mode=ek.FillMode.UPPER)
        input_tile = ek.tile.load(
            ctx_grad_in[wid],
            shape=TILE_SIZE,
            bounds_check=False,
        )
        output_tile = ek.tile.cholesky_solve(
            fact_tile,
            input_tile,
            fill_mode=ek.FillMode.UPPER,
        )
        ek.tile.store(ctx_Mgrad_out[wid], output_tile, bounds_check=False)

    return _update_gradient_cholesky_kernel


# Static shared memory budgets for the packed-upper factor capacity classes:
# 32 needs 32 * 33 // 2 = 528 floats, 64 needs 64 * 65 // 2 = 2080, 96 needs
# 96 * 97 // 2 = 4656 and 144 needs 144 * 145 // 2 = 10440, which are the
# literals used by the kernels below.  The 64 class replaces the unpacked
# 64x64 workspace (4096 floats) that every size up to 64 used to allocate.
_CHOLESKY_COOPERATIVE_NARROW_CAPACITY = 32
_CHOLESKY_COOPERATIVE_COMPACT_CAPACITY = 64
_CHOLESKY_COOPERATIVE_MID_CAPACITY = 96
_CHOLESKY_COOPERATIVE_WIDE_CAPACITY = 144


@cache_kernel
def _update_gradient_cholesky_cooperative_narrow_kernel_builder(nv, matrix_size, reuse_factor):
    NV = ek.static(int(nv))
    MATRIX_SIZE = ek.static(int(matrix_size))
    REUSE_FACTOR = ek.static(int(reuse_factor))
    # The dispatch caps matrix_size at this class's capacity and launches
    # that capacity as the lane group, so one round covers every row.
    LANE_ROUNDS = 1

    @ek.kernel
    def _update_gradient_cholesky_cooperative_narrow_kernel(
        ctx_grad_in: ek.array2d[ek.float32],
        ctx_h_in: ek.array3d[ek.float32],
        changed_count_in: ek.array[ek.int32],
        ctx_done_in: ek.array[bool],
        ctx_hfactor_out: ek.array3d[ek.float32],
        ctx_Mgrad_out: ek.array2d[ek.float32],
    ):
        """Packed-upper cooperative factor/solve for matrices up to 32.

        Packed-upper cooperative factor/solve; the factor lives in a packed upper
        triangle so the shared workspace matches the capacity class.  The capacity is
        a general shared-memory budget, not a model or exact ``NV``; matrices beyond
        it keep the existing blocked fallback.
        """
        wid = ek.intrinsic.workgroup_id()
        lane = ek.intrinsic.local_id()
        group_size = ek.tile.group_size()
        if ctx_done_in[wid]:
            return

        factor = ek.intrinsic.shared_array(ek.float32, 528)
        rhs = ek.intrinsic.shared_array(ek.float32, 32)
        # Schur-complement pivot scale, published by lane 0 while every lane keeps
        # its own copy in a register.  It lives outside the packed factor: the
        # redundant diagonal read at the top of each column would otherwise race
        # with the lane-0 store into the same slot.
        pivot_scale = ek.intrinsic.shared_array(ek.float32, 32)
        use_cached = REUSE_FACTOR != 0 and changed_count_in[wid] == 0

        # One lane round covers every column of this capacity class.
        for lane_round in range(LANE_ROUNDS):
            col_base = lane + lane_round * group_size
            if col_base < MATRIX_SIZE:
                for row in range(col_base + 1):
                    if use_cached:
                        value = ctx_hfactor_out[wid, row, col_base]
                    else:
                        value = ctx_h_in[wid, row, col_base]
                    if col_base >= NV:
                        value = ek.where(row == col_base, ek.float32(1.0), ek.float32(0.0))
                    factor[_packed_upper_index(row, col_base, 32)] = value

        for lane_round in range(LANE_ROUNDS):
            rhs_index = lane + lane_round * group_size
            if rhs_index < MATRIX_SIZE:
                rhs[rhs_index] = ctx_grad_in[wid, rhs_index]
        ek.intrinsic.syncthreads()

        if not use_cached:
            for pivot in range(MATRIX_SIZE):
                # Every lane computes the pivot diagonal redundantly from the
                # broadcast shared factor, like Warp's scalar Cholesky
                # (`scalar_cholesky_impl`): the row update then divides by the
                # register value, so one barrier per column suffices instead of the
                # previous diagonal-write/read pair.  Warp reads the diagonal from
                # its input tile and writes the factor to a second one; here the
                # factor is packed in place, so the scale goes to `pivot_scale`
                # (a slot no lane reads back in this loop) and only reaches the
                # packed diagonal after the last column.
                diag = factor[_packed_upper_index(pivot, pivot, 32)]
                diag_odd = ek.float32(0.0)
                # Two independent accumulators keep the shared-memory dependent
                # chain from serializing: GPU codegen emits "#pragma unroll 1" for these
                # runtime-bound loops, so the ILP has to come from the body.
                for pair in range(pivot // 2):
                    even = factor[_packed_upper_index(2 * pair, pivot, 32)]
                    odd = factor[_packed_upper_index(2 * pair + 1, pivot, 32)]
                    diag = diag - even * even
                    diag_odd = diag_odd - odd * odd
                if pivot - 2 * (pivot // 2) == 1:
                    tail = factor[_packed_upper_index(pivot - 1, pivot, 32)]
                    diag = diag - tail * tail
                diag_sqrt = ek.math.sqrt(ek.math.max(ek.float32(MJ_MINVAL), diag + diag_odd))
                if lane == 0:
                    pivot_scale[pivot] = diag_sqrt

                for lane_round in range(LANE_ROUNDS):
                    row = pivot + 1 + lane + lane_round * group_size
                    if row < MATRIX_SIZE:
                        value = factor[_packed_upper_index(pivot, row, 32)]
                        value_odd = ek.float32(0.0)
                        for pair in range(pivot // 2):
                            value = value - factor[_packed_upper_index(2 * pair, pivot, 32)] * factor[
                                _packed_upper_index(2 * pair, row, 32)
                            ]
                            value_odd = value_odd - factor[
                                _packed_upper_index(2 * pair + 1, pivot, 32)
                            ] * factor[_packed_upper_index(2 * pair + 1, row, 32)]
                        if pivot - 2 * (pivot // 2) == 1:
                            value = value - factor[_packed_upper_index(pivot - 1, pivot, 32)] * factor[
                                _packed_upper_index(pivot - 1, row, 32)
                            ]
                        factor[_packed_upper_index(pivot, row, 32)] = (value + value_odd) / diag_sqrt
                ek.intrinsic.syncthreads()

            # Publish the pivot scales into the packed diagonal, which is what the
            # cached factor and both substitution passes read.  The column loop
            # only ever accumulates the raw diagonal, so this is the first write
            # to those slots.
            for lane_round in range(LANE_ROUNDS):
                pivot = lane + lane_round * group_size
                if pivot < MATRIX_SIZE:
                    factor[_packed_upper_index(pivot, pivot, 32)] = pivot_scale[pivot]
            ek.intrinsic.syncthreads()

            for lane_round in range(LANE_ROUNDS):
                col_base = lane + lane_round * group_size
                if col_base < MATRIX_SIZE:
                    for row in range(col_base + 1):
                        ctx_hfactor_out[wid, row, col_base] = factor[
                            _packed_upper_index(row, col_base, 32)
                        ]
            ek.intrinsic.syncthreads()

        # Solve L*y = grad.  Lane zero advances the pivot; all other lanes update
        # independent rows in parallel.
        for pivot in range(MATRIX_SIZE):
            if lane == 0:
                rhs[pivot] = rhs[pivot] / ek.math.max(
                    ek.float32(MJ_MINVAL), factor[_packed_upper_index(pivot, pivot, 32)]
                )
            ek.intrinsic.syncthreads()
            solved = rhs[pivot]
            for lane_round in range(LANE_ROUNDS):
                row = pivot + 1 + lane + lane_round * group_size
                if row < MATRIX_SIZE:
                    rhs[row] = rhs[row] - factor[_packed_upper_index(pivot, row, 32)] * solved
            ek.intrinsic.syncthreads()

        # Solve U*x = y in reverse order.
        for reverse in range(MATRIX_SIZE):
            pivot = MATRIX_SIZE - 1 - reverse
            if lane == 0:
                rhs[pivot] = rhs[pivot] / ek.math.max(
                    ek.float32(MJ_MINVAL), factor[_packed_upper_index(pivot, pivot, 32)]
                )
            ek.intrinsic.syncthreads()
            solved = rhs[pivot]
            for lane_round in range(LANE_ROUNDS):
                row = lane + lane_round * group_size
                if row < pivot:
                    rhs[row] = rhs[row] - factor[_packed_upper_index(row, pivot, 32)] * solved
            ek.intrinsic.syncthreads()

        for lane_round in range(LANE_ROUNDS):
            out_index = lane + lane_round * group_size
            if out_index < MATRIX_SIZE:
                ctx_Mgrad_out[wid, out_index] = rhs[out_index]

    return _update_gradient_cholesky_cooperative_narrow_kernel

@cache_kernel
def _update_gradient_cholesky_cooperative_compact_kernel_builder(nv, matrix_size, reuse_factor):
    NV = ek.static(int(nv))
    MATRIX_SIZE = ek.static(int(matrix_size))
    REUSE_FACTOR = ek.static(int(reuse_factor))
    # The dispatch caps matrix_size at this class's capacity and launches
    # that capacity as the lane group, so one round covers every row.
    LANE_ROUNDS = 1

    @ek.kernel
    def _update_gradient_cholesky_cooperative_compact_kernel(
        ctx_grad_in: ek.array2d[ek.float32],
        ctx_h_in: ek.array3d[ek.float32],
        changed_count_in: ek.array[ek.int32],
        ctx_done_in: ek.array[bool],
        ctx_hfactor_out: ek.array3d[ek.float32],
        ctx_Mgrad_out: ek.array2d[ek.float32],
    ):
        """Packed-upper cooperative factor/solve for matrices up to 64.

        Packed-upper cooperative factor/solve; the factor lives in a packed upper
        triangle so the shared workspace matches the capacity class.  The capacity is
        a general shared-memory budget, not a model or exact ``NV``; matrices beyond
        it keep the existing blocked fallback.
        """
        wid = ek.intrinsic.workgroup_id()
        lane = ek.intrinsic.local_id()
        group_size = ek.tile.group_size()
        if ctx_done_in[wid]:
            return

        factor = ek.intrinsic.shared_array(ek.float32, 2080)
        rhs = ek.intrinsic.shared_array(ek.float32, 64)
        # Schur-complement pivot scale, published by lane 0 while every lane keeps
        # its own copy in a register.  It lives outside the packed factor: the
        # redundant diagonal read at the top of each column would otherwise race
        # with the lane-0 store into the same slot.
        pivot_scale = ek.intrinsic.shared_array(ek.float32, 64)
        use_cached = REUSE_FACTOR != 0 and changed_count_in[wid] == 0

        # One lane round covers every column of this capacity class.
        for lane_round in range(LANE_ROUNDS):
            col_base = lane + lane_round * group_size
            if col_base < MATRIX_SIZE:
                for row in range(col_base + 1):
                    if use_cached:
                        value = ctx_hfactor_out[wid, row, col_base]
                    else:
                        value = ctx_h_in[wid, row, col_base]
                    if col_base >= NV:
                        value = ek.where(row == col_base, ek.float32(1.0), ek.float32(0.0))
                    factor[_packed_upper_index(row, col_base, 64)] = value

        for lane_round in range(LANE_ROUNDS):
            rhs_index = lane + lane_round * group_size
            if rhs_index < MATRIX_SIZE:
                rhs[rhs_index] = ctx_grad_in[wid, rhs_index]
        ek.intrinsic.syncthreads()

        if not use_cached:
            for pivot in range(MATRIX_SIZE):
                # Every lane computes the pivot diagonal redundantly from the
                # broadcast shared factor, like Warp's scalar Cholesky
                # (`scalar_cholesky_impl`): the row update then divides by the
                # register value, so one barrier per column suffices instead of the
                # previous diagonal-write/read pair.  Warp reads the diagonal from
                # its input tile and writes the factor to a second one; here the
                # factor is packed in place, so the scale goes to `pivot_scale`
                # (a slot no lane reads back in this loop) and only reaches the
                # packed diagonal after the last column.
                diag = factor[_packed_upper_index(pivot, pivot, 64)]
                diag_odd = ek.float32(0.0)
                # Two independent accumulators keep the shared-memory dependent
                # chain from serializing: GPU codegen emits "#pragma unroll 1" for these
                # runtime-bound loops, so the ILP has to come from the body.
                for pair in range(pivot // 2):
                    even = factor[_packed_upper_index(2 * pair, pivot, 64)]
                    odd = factor[_packed_upper_index(2 * pair + 1, pivot, 64)]
                    diag = diag - even * even
                    diag_odd = diag_odd - odd * odd
                if pivot - 2 * (pivot // 2) == 1:
                    tail = factor[_packed_upper_index(pivot - 1, pivot, 64)]
                    diag = diag - tail * tail
                diag_sqrt = ek.math.sqrt(ek.math.max(ek.float32(MJ_MINVAL), diag + diag_odd))
                if lane == 0:
                    pivot_scale[pivot] = diag_sqrt

                for lane_round in range(LANE_ROUNDS):
                    row = pivot + 1 + lane + lane_round * group_size
                    if row < MATRIX_SIZE:
                        value = factor[_packed_upper_index(pivot, row, 64)]
                        value_odd = ek.float32(0.0)
                        for pair in range(pivot // 2):
                            value = value - factor[_packed_upper_index(2 * pair, pivot, 64)] * factor[
                                _packed_upper_index(2 * pair, row, 64)
                            ]
                            value_odd = value_odd - factor[
                                _packed_upper_index(2 * pair + 1, pivot, 64)
                            ] * factor[_packed_upper_index(2 * pair + 1, row, 64)]
                        if pivot - 2 * (pivot // 2) == 1:
                            value = value - factor[_packed_upper_index(pivot - 1, pivot, 64)] * factor[
                                _packed_upper_index(pivot - 1, row, 64)
                            ]
                        factor[_packed_upper_index(pivot, row, 64)] = (value + value_odd) / diag_sqrt
                ek.intrinsic.syncthreads()

            # Publish the pivot scales into the packed diagonal, which is what the
            # cached factor and both substitution passes read.  The column loop
            # only ever accumulates the raw diagonal, so this is the first write
            # to those slots.
            for lane_round in range(LANE_ROUNDS):
                pivot = lane + lane_round * group_size
                if pivot < MATRIX_SIZE:
                    factor[_packed_upper_index(pivot, pivot, 64)] = pivot_scale[pivot]
            ek.intrinsic.syncthreads()

            for lane_round in range(LANE_ROUNDS):
                col_base = lane + lane_round * group_size
                if col_base < MATRIX_SIZE:
                    for row in range(col_base + 1):
                        ctx_hfactor_out[wid, row, col_base] = factor[
                            _packed_upper_index(row, col_base, 64)
                        ]
            ek.intrinsic.syncthreads()

        # Solve L*y = grad.  Lane zero advances the pivot; all other lanes update
        # independent rows in parallel.
        for pivot in range(MATRIX_SIZE):
            if lane == 0:
                rhs[pivot] = rhs[pivot] / ek.math.max(
                    ek.float32(MJ_MINVAL), factor[_packed_upper_index(pivot, pivot, 64)]
                )
            ek.intrinsic.syncthreads()
            solved = rhs[pivot]
            for lane_round in range(LANE_ROUNDS):
                row = pivot + 1 + lane + lane_round * group_size
                if row < MATRIX_SIZE:
                    rhs[row] = rhs[row] - factor[_packed_upper_index(pivot, row, 64)] * solved
            ek.intrinsic.syncthreads()

        # Solve U*x = y in reverse order.
        for reverse in range(MATRIX_SIZE):
            pivot = MATRIX_SIZE - 1 - reverse
            if lane == 0:
                rhs[pivot] = rhs[pivot] / ek.math.max(
                    ek.float32(MJ_MINVAL), factor[_packed_upper_index(pivot, pivot, 64)]
                )
            ek.intrinsic.syncthreads()
            solved = rhs[pivot]
            for lane_round in range(LANE_ROUNDS):
                row = lane + lane_round * group_size
                if row < pivot:
                    rhs[row] = rhs[row] - factor[_packed_upper_index(row, pivot, 64)] * solved
            ek.intrinsic.syncthreads()

        for lane_round in range(LANE_ROUNDS):
            out_index = lane + lane_round * group_size
            if out_index < MATRIX_SIZE:
                ctx_Mgrad_out[wid, out_index] = rhs[out_index]

    return _update_gradient_cholesky_cooperative_compact_kernel

@cache_kernel
def _update_gradient_cholesky_cooperative_mid_kernel_builder(nv, matrix_size, reuse_factor):
    NV = ek.static(int(nv))
    MATRIX_SIZE = ek.static(int(matrix_size))
    REUSE_FACTOR = ek.static(int(reuse_factor))
    # The dispatch caps matrix_size at this class's capacity and launches
    # that capacity as the lane group, so one round covers every row.
    LANE_ROUNDS = 1

    @ek.kernel
    def _update_gradient_cholesky_cooperative_mid_kernel(
        ctx_grad_in: ek.array2d[ek.float32],
        ctx_h_in: ek.array3d[ek.float32],
        changed_count_in: ek.array[ek.int32],
        ctx_done_in: ek.array[bool],
        ctx_hfactor_out: ek.array3d[ek.float32],
        ctx_Mgrad_out: ek.array2d[ek.float32],
    ):
        """Packed-upper cooperative factor/solve for matrices up to 96.

        Packed-upper cooperative factor/solve; the factor lives in a packed upper
        triangle so the shared workspace matches the capacity class.  The capacity is
        a general shared-memory budget, not a model or exact ``NV``; matrices beyond
        it keep the existing blocked fallback.
        """
        wid = ek.intrinsic.workgroup_id()
        lane = ek.intrinsic.local_id()
        group_size = ek.tile.group_size()
        if ctx_done_in[wid]:
            return

        factor = ek.intrinsic.shared_array(ek.float32, 4656)
        rhs = ek.intrinsic.shared_array(ek.float32, 96)
        use_cached = REUSE_FACTOR != 0 and changed_count_in[wid] == 0

        # One lane round covers every column of this capacity class.
        for lane_round in range(LANE_ROUNDS):
            col_base = lane + lane_round * group_size
            if col_base < MATRIX_SIZE:
                for row in range(col_base + 1):
                    if use_cached:
                        value = ctx_hfactor_out[wid, row, col_base]
                    else:
                        value = ctx_h_in[wid, row, col_base]
                    if col_base >= NV:
                        value = ek.where(row == col_base, ek.float32(1.0), ek.float32(0.0))
                    factor[_packed_upper_index(row, col_base, 96)] = value

        for lane_round in range(LANE_ROUNDS):
            rhs_index = lane + lane_round * group_size
            if rhs_index < MATRIX_SIZE:
                rhs[rhs_index] = ctx_grad_in[wid, rhs_index]
        ek.intrinsic.syncthreads()

        if not use_cached:
            for pivot in range(MATRIX_SIZE):
                if lane == 0:
                    diag = factor[_packed_upper_index(pivot, pivot, 96)]
                    diag_1 = ek.float32(0.0)
                    diag_2 = ek.float32(0.0)
                    diag_3 = ek.float32(0.0)
                    # Four independent accumulators keep the shared-memory dependent
                    # chain from serializing: GPU codegen emits "#pragma unroll 1" for these
                    # runtime-bound loops, so the ILP has to come from the body.
                    for quad in range(pivot >> 2):
                        even = factor[_packed_upper_index(4 * quad, pivot, 96)]
                        odd = factor[_packed_upper_index(4 * quad + 1, pivot, 96)]
                        diag = diag - even * even
                        diag_1 = diag_1 - odd * odd
                        diag_2 = diag_2 - factor[_packed_upper_index(4 * quad + 2, pivot, 96)] * factor[
                            _packed_upper_index(4 * quad + 2, pivot, 96)
                        ]
                        diag_3 = diag_3 - factor[_packed_upper_index(4 * quad + 3, pivot, 96)] * factor[
                            _packed_upper_index(4 * quad + 3, pivot, 96)
                        ]
                    for tail in range(pivot - 4 * (pivot >> 2)):
                        element = factor[_packed_upper_index(4 * (pivot >> 2) + tail, pivot, 96)]
                        diag = diag - element * element
                    factor[_packed_upper_index(pivot, pivot, 96)] = ek.math.sqrt(
                        ek.math.max(ek.float32(MJ_MINVAL), diag + diag_1 + diag_2 + diag_3)
                    )
                ek.intrinsic.syncthreads()

                for lane_round in range(LANE_ROUNDS):
                    row = pivot + 1 + lane + lane_round * group_size
                    if row < MATRIX_SIZE:
                        value = factor[_packed_upper_index(pivot, row, 96)]
                        value_1 = ek.float32(0.0)
                        value_2 = ek.float32(0.0)
                        value_3 = ek.float32(0.0)
                        for quad in range(pivot >> 2):
                            value = value - factor[_packed_upper_index(4 * quad, pivot, 96)] * factor[
                                _packed_upper_index(4 * quad, row, 96)
                            ]
                            value_1 = value_1 - factor[_packed_upper_index(4 * quad + 1, pivot, 96)] * factor[
                                _packed_upper_index(4 * quad + 1, row, 96)
                            ]
                            value_2 = value_2 - factor[_packed_upper_index(4 * quad + 2, pivot, 96)] * factor[
                                _packed_upper_index(4 * quad + 2, row, 96)
                            ]
                            value_3 = value_3 - factor[_packed_upper_index(4 * quad + 3, pivot, 96)] * factor[
                                _packed_upper_index(4 * quad + 3, row, 96)
                            ]
                        for tail in range(pivot - 4 * (pivot >> 2)):
                            element = 4 * (pivot >> 2) + tail
                            value = value - factor[_packed_upper_index(element, pivot, 96)] * factor[
                                _packed_upper_index(element, row, 96)
                            ]
                        factor[_packed_upper_index(pivot, row, 96)] = (value + value_1 + value_2 + value_3) / ek.math.max(
                            ek.float32(MJ_MINVAL), factor[_packed_upper_index(pivot, pivot, 96)]
                        )
                ek.intrinsic.syncthreads()

            for lane_round in range(LANE_ROUNDS):
                col_base = lane + lane_round * group_size
                if col_base < MATRIX_SIZE:
                    for row in range(col_base + 1):
                        ctx_hfactor_out[wid, row, col_base] = factor[
                            _packed_upper_index(row, col_base, 96)
                        ]
            ek.intrinsic.syncthreads()

        # Solve L*y = grad.  Lane zero advances the pivot; all other lanes update
        # independent rows in parallel.
        for pivot in range(MATRIX_SIZE):
            if lane == 0:
                rhs[pivot] = rhs[pivot] / ek.math.max(
                    ek.float32(MJ_MINVAL), factor[_packed_upper_index(pivot, pivot, 96)]
                )
            ek.intrinsic.syncthreads()
            solved = rhs[pivot]
            for lane_round in range(LANE_ROUNDS):
                row = pivot + 1 + lane + lane_round * group_size
                if row < MATRIX_SIZE:
                    rhs[row] = rhs[row] - factor[_packed_upper_index(pivot, row, 96)] * solved
            ek.intrinsic.syncthreads()

        # Solve U*x = y in reverse order.
        for reverse in range(MATRIX_SIZE):
            pivot = MATRIX_SIZE - 1 - reverse
            if lane == 0:
                rhs[pivot] = rhs[pivot] / ek.math.max(
                    ek.float32(MJ_MINVAL), factor[_packed_upper_index(pivot, pivot, 96)]
                )
            ek.intrinsic.syncthreads()
            solved = rhs[pivot]
            for lane_round in range(LANE_ROUNDS):
                row = lane + lane_round * group_size
                if row < pivot:
                    rhs[row] = rhs[row] - factor[_packed_upper_index(row, pivot, 96)] * solved
            ek.intrinsic.syncthreads()

        for lane_round in range(LANE_ROUNDS):
            out_index = lane + lane_round * group_size
            if out_index < MATRIX_SIZE:
                ctx_Mgrad_out[wid, out_index] = rhs[out_index]

    return _update_gradient_cholesky_cooperative_mid_kernel

@cache_kernel
def _update_gradient_cholesky_cooperative_wide_kernel_builder(nv, matrix_size, reuse_factor):
    NV = ek.static(int(nv))
    MATRIX_SIZE = ek.static(int(matrix_size))
    REUSE_FACTOR = ek.static(int(reuse_factor))
    # The dispatch launches this class with a 256-lane group, which always
    # covers every row of the 144-column capacity, so one round suffices.
    LANE_ROUNDS = 1

    @ek.kernel
    def _update_gradient_cholesky_cooperative_wide_kernel(
        ctx_grad_in: ek.array2d[ek.float32],
        ctx_h_in: ek.array3d[ek.float32],
        changed_count_in: ek.array[ek.int32],
        ctx_done_in: ek.array[bool],
        ctx_hfactor_out: ek.array3d[ek.float32],
        ctx_Mgrad_out: ek.array2d[ek.float32],
    ):
        """Packed-upper cooperative factor/solve for matrices up to 144.

        Packed-upper cooperative factor/solve; the factor lives in a packed upper
        triangle so the shared workspace matches the capacity class.  The capacity is
        a general shared-memory budget, not a model or exact ``NV``; matrices beyond
        it keep the existing blocked fallback.
        """
        wid = ek.intrinsic.workgroup_id()
        lane = ek.intrinsic.local_id()
        group_size = ek.tile.group_size()
        if ctx_done_in[wid]:
            return

        factor = ek.intrinsic.shared_array(ek.float32, 10440)
        rhs = ek.intrinsic.shared_array(ek.float32, 144)
        use_cached = REUSE_FACTOR != 0 and changed_count_in[wid] == 0

        # One lane round covers every column of this capacity class.
        for lane_round in range(LANE_ROUNDS):
            col_base = lane + lane_round * group_size
            if col_base < MATRIX_SIZE:
                for row in range(col_base + 1):
                    if use_cached:
                        value = ctx_hfactor_out[wid, row, col_base]
                    else:
                        value = ctx_h_in[wid, row, col_base]
                    if col_base >= NV:
                        value = ek.where(row == col_base, ek.float32(1.0), ek.float32(0.0))
                    factor[_packed_upper_index(row, col_base, 144)] = value

        for lane_round in range(LANE_ROUNDS):
            rhs_index = lane + lane_round * group_size
            if rhs_index < MATRIX_SIZE:
                rhs[rhs_index] = ctx_grad_in[wid, rhs_index]
        ek.intrinsic.syncthreads()

        if not use_cached:
            for pivot in range(MATRIX_SIZE):
                if lane == 0:
                    diag = factor[_packed_upper_index(pivot, pivot, 144)]
                    diag_1 = ek.float32(0.0)
                    diag_2 = ek.float32(0.0)
                    diag_3 = ek.float32(0.0)
                    # Four independent accumulators keep the shared-memory dependent
                    # chain from serializing: GPU codegen emits "#pragma unroll 1" for these
                    # runtime-bound loops, so the ILP has to come from the body.  This
                    # class only fits two blocks per SM, so extra in-flight work is
                    # what hides the shared load latency.
                    for quad in range(pivot >> 2):
                        even = factor[_packed_upper_index(4 * quad, pivot, 144)]
                        odd = factor[_packed_upper_index(4 * quad + 1, pivot, 144)]
                        diag = diag - even * even
                        diag_1 = diag_1 - odd * odd
                        diag_2 = diag_2 - factor[_packed_upper_index(4 * quad + 2, pivot, 144)] * factor[
                            _packed_upper_index(4 * quad + 2, pivot, 144)
                        ]
                        diag_3 = diag_3 - factor[_packed_upper_index(4 * quad + 3, pivot, 144)] * factor[
                            _packed_upper_index(4 * quad + 3, pivot, 144)
                        ]
                    for tail in range(pivot - 4 * (pivot >> 2)):
                        element = factor[_packed_upper_index(4 * (pivot >> 2) + tail, pivot, 144)]
                        diag = diag - element * element
                    factor[_packed_upper_index(pivot, pivot, 144)] = ek.math.sqrt(
                        ek.math.max(ek.float32(MJ_MINVAL), diag + diag_1 + diag_2 + diag_3)
                    )
                ek.intrinsic.syncthreads()

                for lane_round in range(LANE_ROUNDS):
                    row = pivot + 1 + lane + lane_round * group_size
                    if row < MATRIX_SIZE:
                        value = factor[_packed_upper_index(pivot, row, 144)]
                        value_1 = ek.float32(0.0)
                        value_2 = ek.float32(0.0)
                        value_3 = ek.float32(0.0)
                        for quad in range(pivot >> 2):
                            value = value - factor[_packed_upper_index(4 * quad, pivot, 144)] * factor[
                                _packed_upper_index(4 * quad, row, 144)
                            ]
                            value_1 = value_1 - factor[_packed_upper_index(4 * quad + 1, pivot, 144)] * factor[
                                _packed_upper_index(4 * quad + 1, row, 144)
                            ]
                            value_2 = value_2 - factor[_packed_upper_index(4 * quad + 2, pivot, 144)] * factor[
                                _packed_upper_index(4 * quad + 2, row, 144)
                            ]
                            value_3 = value_3 - factor[_packed_upper_index(4 * quad + 3, pivot, 144)] * factor[
                                _packed_upper_index(4 * quad + 3, row, 144)
                            ]
                        for tail in range(pivot - 4 * (pivot >> 2)):
                            element = 4 * (pivot >> 2) + tail
                            value = value - factor[_packed_upper_index(element, pivot, 144)] * factor[
                                _packed_upper_index(element, row, 144)
                            ]
                        factor[_packed_upper_index(pivot, row, 144)] = (value + value_1 + value_2 + value_3) / ek.math.max(
                            ek.float32(MJ_MINVAL), factor[_packed_upper_index(pivot, pivot, 144)]
                        )
                ek.intrinsic.syncthreads()

            for lane_round in range(LANE_ROUNDS):
                col_base = lane + lane_round * group_size
                if col_base < MATRIX_SIZE:
                    for row in range(col_base + 1):
                        ctx_hfactor_out[wid, row, col_base] = factor[
                            _packed_upper_index(row, col_base, 144)
                        ]
            ek.intrinsic.syncthreads()

        # Solve L*y = grad.  Lane zero advances the pivot; all other lanes update
        # independent rows in parallel.
        for pivot in range(MATRIX_SIZE):
            if lane == 0:
                rhs[pivot] = rhs[pivot] / ek.math.max(
                    ek.float32(MJ_MINVAL), factor[_packed_upper_index(pivot, pivot, 144)]
                )
            ek.intrinsic.syncthreads()
            solved = rhs[pivot]
            for lane_round in range(LANE_ROUNDS):
                row = pivot + 1 + lane + lane_round * group_size
                if row < MATRIX_SIZE:
                    rhs[row] = rhs[row] - factor[_packed_upper_index(pivot, row, 144)] * solved
            ek.intrinsic.syncthreads()

        # Solve U*x = y in reverse order.
        for reverse in range(MATRIX_SIZE):
            pivot = MATRIX_SIZE - 1 - reverse
            if lane == 0:
                rhs[pivot] = rhs[pivot] / ek.math.max(
                    ek.float32(MJ_MINVAL), factor[_packed_upper_index(pivot, pivot, 144)]
                )
            ek.intrinsic.syncthreads()
            solved = rhs[pivot]
            for lane_round in range(LANE_ROUNDS):
                row = lane + lane_round * group_size
                if row < pivot:
                    rhs[row] = rhs[row] - factor[_packed_upper_index(row, pivot, 144)] * solved
            ek.intrinsic.syncthreads()

        for lane_round in range(LANE_ROUNDS):
            out_index = lane + lane_round * group_size
            if out_index < MATRIX_SIZE:
                ctx_Mgrad_out[wid, out_index] = rhs[out_index]

    return _update_gradient_cholesky_cooperative_wide_kernel

@cache_kernel
def _update_gradient_cholesky_blocked(tile_size: int, matrix_size: int):
    """Reference-named blocked Cholesky factor/solve factory."""

    blocked_func = create_blocked_cholesky_factorize_solve_func(
        int(tile_size),
        int(matrix_size),
    )

    @ek.kernel
    def _update_gradient_cholesky_blocked_kernel(
        ctx_done_in: ek.array[bool],
        ctx_grad_in: ek.array2d[ek.float32],
        ctx_h_in: ek.array3d[ek.float32],
        ctx_hfactor: ek.array3d[ek.float32],
        ctx_Mgrad_out: ek.array2d[ek.float32],
    ):
        wid = ek.tid()
        if ctx_done_in[wid]:
            return
        blocked_func(
            ctx_h_in[wid],
            ctx_grad_in[wid],
            matrix_size,
            ctx_hfactor[wid],
            ctx_Mgrad_out[wid],
        )

    return _update_gradient_cholesky_blocked_kernel


@cache_kernel
def _update_gradient_cholesky_blocked_skip_unchanged(tile_size: int, matrix_size: int):
    """Blocked Cholesky factory that reuses a cached factor when unchanged."""

    factorize_solve_func = create_blocked_cholesky_factorize_solve_func(
        int(tile_size),
        int(matrix_size),
    )
    solve_func = create_blocked_cholesky_solve_func(
        int(tile_size),
        int(matrix_size),
    )

    @ek.kernel
    def _update_gradient_cholesky_blocked_skip_unchanged_kernel(
        ctx_done_in: ek.array[bool],
        ctx_grad_in: ek.array2d[ek.float32],
        ctx_h_in: ek.array3d[ek.float32],
        changed_count_in: ek.array[ek.int32],
        ctx_hfactor: ek.array3d[ek.float32],
        ctx_Mgrad_out: ek.array2d[ek.float32],
    ):
        wid = ek.tid()
        if ctx_done_in[wid]:
            return
        if changed_count_in[wid] > 0:
            factorize_solve_func(
                ctx_h_in[wid],
                ctx_grad_in[wid],
                matrix_size,
                ctx_hfactor[wid],
                ctx_Mgrad_out[wid],
            )
        else:
            solve_func(
                ctx_hfactor[wid],
                ctx_grad_in[wid],
                matrix_size,
                ctx_Mgrad_out[wid],
            )

    return _update_gradient_cholesky_blocked_skip_unchanged_kernel


@ek.kernel
def _cholesky_factorize_solve_island(

    nisland_in: ek.array[ek.int32],
    island_idofadr_in: ek.array2d[ek.int32],
    island_nv_in: ek.array2d[ek.int32],
    grad_in: ek.array2d[ek.float32],
    ih_in: ek.array3d[ek.float32],
    island_done_in: ek.array2d[bool],
    Mgrad_out: ek.array2d[ek.float32],
):
    wid, islandid = ek.tid()
    if islandid >= nisland_in[wid] or island_done_in[wid, islandid]:
        return
    inv = island_nv_in[wid, islandid]
    adr = island_idofadr_in[wid, islandid]
    for i in range(inv):
        for j in range(i + 1):
            s = ih_in[wid, adr + i, adr + j]
            for k in range(j):
                s = s - ih_in[wid, adr + i, adr + k] * ih_in[wid, adr + j, adr + k]
            if i == j:
                ih_in[wid, adr + i, adr + j] = ek.math.sqrt(ek.math.max(ek.float32(1.0e-6), s))
            else:
                div = ih_in[wid, adr + j, adr + j]
                ih_in[wid, adr + i, adr + j] = s / ek.math.max(ek.float32(1.0e-6), div)
    for i in range(inv):
        s = grad_in[wid, adr + i]
        for k in range(i):
            s = s - ih_in[wid, adr + i, adr + k] * Mgrad_out[wid, adr + k]
        Mgrad_out[wid, adr + i] = s / ek.math.max(ek.float32(1.0e-6), ih_in[wid, adr + i, adr + i])
    for rev in range(inv):
        i = inv - 1 - rev
        s = Mgrad_out[wid, adr + i]
        for k in range(i + 1, inv):
            s = s - ih_in[wid, adr + k, adr + i] * Mgrad_out[wid, adr + k]
        Mgrad_out[wid, adr + i] = s / ek.math.max(ek.float32(MJ_MINVAL), ih_in[wid, adr + i, adr + i])


@ek.kernel
def _solve_init_search_cg_tiled(
    nv: int,
    grad_in: ek.array2d[ek.float32],
    Mgrad_in: ek.array2d[ek.float32],
    search_out: ek.array2d[ek.float32],
    search_dot_out: ek.array[ek.float32],
    prev_grad_out: ek.array2d[ek.float32],
    prev_Mgrad_out: ek.array2d[ek.float32],
):
    wid = ek.tid()
    lane = ek.intrinsic.local_id()
    group_size = ek.intrinsic.workgroup_size()
    local_search_dot = ek.float32(0.0)
    for step in range((nv + group_size - 1) // group_size):
        dofid = lane + step * group_size
        if dofid < nv:
            mgrad = Mgrad_in[wid, dofid]
            search = -mgrad
            search_out[wid, dofid] = search
            prev_grad_out[wid, dofid] = grad_in[wid, dofid]
            prev_Mgrad_out[wid, dofid] = mgrad
            local_search_dot = local_search_dot + search * search
    search_dot_tile = ek.tile.from_value(local_search_dot, preserve_type=True)
    search_dot_sum = ek.tile.sum_fast(search_dot_tile)
    if lane == 0:
        search_dot_out[wid] = ek.tile.extract(search_dot_sum, 0)


@ek.kernel
def _solve_init_search_cg(
    grad_in: ek.array2d[ek.float32],
    Mgrad_in: ek.array2d[ek.float32],
    search_out: ek.array2d[ek.float32],
    search_dot_out: ek.array[ek.float32],
    prev_grad_out: ek.array2d[ek.float32],
    prev_Mgrad_out: ek.array2d[ek.float32],
):
    wid, dofid = ek.tid()
    mgrad = Mgrad_in[wid, dofid]
    search = -mgrad
    search_out[wid, dofid] = search
    prev_grad_out[wid, dofid] = grad_in[wid, dofid]
    prev_Mgrad_out[wid, dofid] = mgrad
    ek.intrinsic.atomic_add(search_dot_out, wid, search * search)


@ek.kernel
def _solve_search_update_cg_tiled(
    nv: int,
    grad_in: ek.array2d[ek.float32],
    Mgrad_in: ek.array2d[ek.float32],
    search_in: ek.array2d[ek.float32],
    beta_in: ek.array[ek.float32],
    done_in: ek.array[bool],
    search_out: ek.array2d[ek.float32],
    search_dot_out: ek.array[ek.float32],
    prev_grad_out: ek.array2d[ek.float32],
    prev_Mgrad_out: ek.array2d[ek.float32],
):
    wid = ek.tid()
    lane = ek.intrinsic.local_id()
    group_size = ek.intrinsic.workgroup_size()
    active = not done_in[wid]
    beta = beta_in[wid]
    local_search_dot = ek.float32(0.0)
    for step in range((nv + group_size - 1) // group_size):
        dofid = lane + step * group_size
        if active and dofid < nv:
            mgrad = Mgrad_in[wid, dofid]
            search = -mgrad + beta * search_in[wid, dofid]
            search_out[wid, dofid] = search
            prev_grad_out[wid, dofid] = grad_in[wid, dofid]
            prev_Mgrad_out[wid, dofid] = mgrad
            local_search_dot = local_search_dot + search * search
    search_dot_tile = ek.tile.from_value(local_search_dot, preserve_type=True)
    search_dot_sum = ek.tile.sum_fast(search_dot_tile)
    if active and lane == 0:
        search_dot_out[wid] = ek.tile.extract(search_dot_sum, 0)


@ek.kernel
def _solve_beta_accumulate(
    ctx_grad_in: ek.array2d[ek.float32],
    ctx_Mgrad_in: ek.array2d[ek.float32],
    ctx_prev_grad_in: ek.array2d[ek.float32],
    ctx_prev_Mgrad_in: ek.array2d[ek.float32],
    ctx_done_in: ek.array[bool],
    ctx_beta_num_out: ek.array[ek.float32],
    ctx_beta_den_out: ek.array[ek.float32],
):
    wid, dofid = ek.tid()
    if ctx_done_in[wid]:
        return
    prev_mgrad = ctx_prev_Mgrad_in[wid, dofid]
    ek.intrinsic.atomic_add(
        ctx_beta_num_out,
        wid,
        ctx_grad_in[wid, dofid] * (ctx_Mgrad_in[wid, dofid] - prev_mgrad),
    )
    ek.intrinsic.atomic_add(ctx_beta_den_out, wid, ctx_prev_grad_in[wid, dofid] * prev_mgrad)


@ek.kernel
def _solve_beta_accumulate_tiled(
    nv: int,
    ctx_grad_in: ek.array2d[ek.float32],
    ctx_Mgrad_in: ek.array2d[ek.float32],
    ctx_prev_grad_in: ek.array2d[ek.float32],
    ctx_prev_Mgrad_in: ek.array2d[ek.float32],
    ctx_done_in: ek.array[bool],
    ctx_beta_num_out: ek.array[ek.float32],
    ctx_beta_den_out: ek.array[ek.float32],
):
    wid = ek.tid()
    lane = ek.intrinsic.local_id()
    group_size = ek.intrinsic.workgroup_size()
    active = not ctx_done_in[wid]
    local_num = ek.float32(0.0)
    local_den = ek.float32(0.0)
    for step in range((nv + group_size - 1) // group_size):
        dofid = lane + step * group_size
        if active and dofid < nv:
            prev_mgrad = ctx_prev_Mgrad_in[wid, dofid]
            local_num = local_num + ctx_grad_in[wid, dofid] * (ctx_Mgrad_in[wid, dofid] - prev_mgrad)
            local_den = local_den + ctx_prev_grad_in[wid, dofid] * prev_mgrad
    num_tile = ek.tile.from_value(local_num, preserve_type=True)
    num_sum = ek.tile.sum_fast(num_tile)
    den_tile = ek.tile.from_value(local_den, preserve_type=True)
    den_sum = ek.tile.sum_fast(den_tile)
    if active and lane == 0:
        ctx_beta_num_out[wid] = ek.tile.extract(num_sum, 0)
        ctx_beta_den_out[wid] = ek.tile.extract(den_sum, 0)


@ek.kernel
def _update_gradient_grad_tiled(
    nv: int,
    qfrc_smooth_in: ek.array2d[ek.float32],
    qfrc_constraint_in: ek.array2d[ek.float32],
    Ma_in: ek.array2d[ek.float32],
    done_in: ek.array[bool],
    grad_out: ek.array2d[ek.float32],
    grad_dot_out: ek.array[ek.float32],
):
    wid = ek.tid()
    lane = ek.intrinsic.local_id()
    group_size = ek.intrinsic.workgroup_size()
    active = not done_in[wid]
    local_dot = ek.float32(0.0)
    for step in range((nv + group_size - 1) // group_size):
        dofid = lane + step * group_size
        if active and dofid < nv:
            grad = Ma_in[wid, dofid] - qfrc_smooth_in[wid, dofid] - qfrc_constraint_in[wid, dofid]
            grad_out[wid, dofid] = grad
            local_dot = local_dot + grad * grad
    dot_tile = ek.tile.from_value(local_dot, preserve_type=True)
    dot_sum = ek.tile.sum_fast(dot_tile)
    if active and lane == 0:
        grad_dot_out[wid] = ek.tile.extract(dot_sum, 0)
