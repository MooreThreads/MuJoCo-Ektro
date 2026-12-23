# MuJoCo Ektro

English | [简体中文](README_zh.md)

## Overview

**MuJoCo Ektro** (`mujoco_ektro`) is an Ektro-native port of [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) for massively parallel, GPU- and CPU-accelerated robotics physics simulation and ray-traced rendering.

Derived from upstream MuJoCo Warp `3.10.0` (commit [`a3f6bde0`](https://github.com/google-deepmind/mujoco_warp/commit/a3f6bde0708c1d1c4e54cb723ff20e9e9ac329c0)) and re-targeted onto **Ektro**'s portable kernel, array, tile, and graph-capture runtime, MuJoCo Ektro runs independently without depending on `warp` or `mujoco_warp`:

- **Ektro** owns the compute language, device arrays, kernel/tile compilation, graph capture, and multi-backend runtime across MUSA, Vulkan, and CPU.
- **MuJoCo Ektro** preserves MuJoCo Warp's public Python API (`import mujoco_ektro as mjw`), `Model`/`Data` data layout, kernel launch conventions, CLI tools, and unit tests under a single top-level package (`mujoco_ektro`).

With MuJoCo Ektro you can build batched physics simulation, RL training, and synthetic data generation pipelines featuring:

- **Batched Rigid & Deformable Dynamics**: Forward and inverse dynamics (`step`, `step1`, `step2`, `forward`, `inverse`) with semi-implicit Euler, RK4, Implicit, and ImplicitFast integrators, sparse and dense mass-matrix factorization, tendons, actuators, passive/fluid forces, and flex deformable bodies.
- **Collision Detection Pipeline**: NXN and sweep-and-prune (SAP) broadphase, primitive narrowphase, GJK/EPA convex & heightfield narrowphase with MultiCCD, flex collision, and custom SDF narrowphase plugins.
- **Constraint & Island Solvers**: Pyramidal and elliptic friction cones, Newton and CG solvers with tiled/cooperative Cholesky and iterative line search, constraint island discovery, sleeping/waking trees, and graph-capture execution.
- **Ray Casting & Batched Rendering**: Materialized BVH construction/refit (`refit_bvh`), multi-world ray queries (`ray`, `rays`), and staged RGB / depth / segmentation rendering (`create_render_context`, `render`, `get_rgb`, `get_depth`, `get_segmentation`) with textures, shadows, and skybox support.
- **Sensors, History & Tooling**: Position/velocity/acceleration sensors, delayed control/sensor history buffers, state serialization (`get_state`/`set_state`), Jacobians (`jac`), plus `mujoco-ektro-testspeed`, `mujoco-ektro-viewer`, and `mujoco-ektro-record` CLIs.

## Examples

MuJoCo Ektro simulates many kinds of physical systems, from rigid bodies with contacts to soft bodies, cloth, signed distance fields, and more.

Run the commands below from the repository root after [installation](#installation--deployment). Some scenes download assets from GitHub on first use. The native viewer (`--view`) requires a graphical session with OpenGL support.

The previews below come from [MuJoCo Warp 3.10.0](https://github.com/google-deepmind/mujoco_warp/tree/v3.10.0/benchmarks).

<table>
  <tr>
    <td align="center" width="33%">
      <img width="320" src="benchmarks/unitree_g1/rollout_flat.webp" alt="Unitree G1">
      <br><b>python benchmarks/run.py -f unitree_g1_flat --view</b>
    </td>
    <td align="center" width="33%">
      <img width="320" src="benchmarks/unitree_g1/rollout_hfield.webp" alt="Unitree G1 Heightfield">
      <br><b>python benchmarks/run.py -f unitree_g1_hfield --view</b>
    </td>
    <td align="center" width="33%">
      <img width="320" src="benchmarks/myosim/rollout.webp" alt="MyoArm">
      <br><b>python benchmarks/run.py -f myoarm --view</b>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <img width="320" src="benchmarks/aloha/rollout_clutter.webp" alt="ALOHA Clutter">
      <br><b>python benchmarks/run.py -f aloha_clutter --view</b>
    </td>
    <td align="center" width="33%">
      <img width="320" src="benchmarks/aloha/rollout_pot.webp" alt="ALOHA Pot">
      <br><b>python benchmarks/run.py -f aloha_pot --view</b>
    </td>
    <td align="center" width="33%">
      <img width="320" src="benchmarks/aloha/rollout_sdf.webp" alt="ALOHA SDF">
      <br><b>python benchmarks/run.py -f aloha_sdf --view</b>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <img width="320" src="benchmarks/aloha/rollout_cloth.webp" alt="ALOHA Cloth">
      <br><b>python benchmarks/run.py -f aloha_cloth --view</b>
    </td>
    <td align="center" width="33%">
      <img width="320" src="benchmarks/humanoid/rollout_three_humanoids.webp" alt="Three Humanoids">
      <br><b>python benchmarks/run.py -f three_humanoids --view</b>
    </td>
    <td align="center" width="33%">
      <img width="320" src="benchmarks/cloth/rollout.webp" alt="Cloth">
      <br><b>python benchmarks/run.py -f cloth --view</b>
    </td>
  </tr>
</table>

## Current Version Summary (`3.10.0`)

Version `3.10.0` aligns with upstream MuJoCo Warp `3.10.0` across all 90 top-level public API exports (`mujoco_ektro.__all__`), 29 test suites, and benchmark scenes:

| Area | Public API / Highlights |
| :--- | :--- |
| **Model & Data IO** | `put_model`, `make_data`, `put_data`, `get_data_into`, `reset_data`, `set_const`, `set_const_0`, `set_const_fixed`, `set_length_range`, batched `batch_sizes` model fields |
| **Dynamics & Integrators** | `step`, `step1`, `step2`, `forward`, `fwd_position`, `fwd_velocity`, `fwd_actuation`, `fwd_acceleration`, `euler`, `implicit`, `rungekutta4`, `inverse`, `passive`, `deriv_smooth_vel` |
| **Kinematics & Mass Matrix** | `kinematics`, `com_pos`, `com_vel`, `camlight`, `flex`, `tendon`, `transmission`, `crb`, `factor_m`, `solve_m`, `rne`, `rne_postconstraint`, `subtree_vel` |
| **Collision Detection** | `collision`, `nxn_broadphase`, `sap_broadphase`, `primitive_narrowphase`, `sdf_narrowphase`, convex/hfield GJK+EPA+MultiCCD, flex collision, `Callback.contactfilter` |
| **Constraints, Islands & Solver** | `make_constraint`, `island`, `solve`, Newton & CG solvers, dense/sparse & cooperative Cholesky, sleeping/waking support |
| **Sensors & History** | `sensor_pos`, `sensor_vel`, `sensor_acc`, `energy_pos`, `energy_vel`, `init_ctrl_history`, `init_sensor_history`, `read_ctrl`, `read_sensor` |
| **Ray Casting & Rendering** | `create_render_context`, `refit_bvh`, `ray`, `rays`, `render`, `get_rgb`, `get_depth`, `get_segmentation` |
| **Support & Types** | `contact_force`, `get_state`, `set_state`, `jac`, `mul_m`, `xfrc_accumulate`, `Model`, `Data`, `Option`, `Callback`, `RenderContext`, and MuJoCo enum/flag types |
| **CLI & Benchmarks** | `mujoco-ektro-testspeed`, `mujoco-ektro-viewer` (MuJoCo native & `mjviser`), `mujoco-ektro-record`, and benchmark suite under `benchmarks/` |

### Notes & Extensions Relative to Upstream `3.10.0`

- **Per-world rigid collision mask (Ektro extension)**: `put_model(..., geom_active=...)` and `Model.geom_active` allow disabling rigid geom slots per world in broadphase for heterogeneous batched scenes (applies to rigid contacts only; not supported when `nflex > 0` and does not affect rendering or ray queries).
- **Direct `Model` reuse & partial `reset_data`**: `make_data` / `put_data` also accept an existing `mujoco_ektro.Model` (inheriting its device when `device=None`), and partial `reset_data(m, d, reset=...)` compacts surviving contacts in place while updating `d.efc.id`.
- **Current limitations**:
  - `ektro` JAX FFI bridge is not yet available (`jax_test.py` is skipped).
  - `create_render_context(..., flex_render_smooth=False)` currently emits a `UserWarning` and renders smooth normals.
  - `mujoco-ektro-viewer` uses eager stepping for RK4 (graph capture is used for other integrators when supported by the backend).

## Installation & Deployment

Install Git and [uv](https://docs.astral.sh/uv/getting-started/installation/) on x86_64 Linux. For GPU acceleration, check the [driver requirements](#supported-environment). The commands below use Python 3.12 and install the simulation package, web viewer, recording tools, and test dependencies.

```bash
git clone https://github.com/MooreThreads/MuJoCo-Ektro.git
cd MuJoCo-Ektro
uv sync --all-extras --python 3.12
```

uv creates `.venv` and fetches `ektro-lang==1.0.0` from the [Moore Threads package index](https://dl.mthreads.com/repo/api/pypi/pypi/simple/). All other dependencies use the default index. Run the following verification commands from the repository root.

For a minimal installation, omit `--all-extras`. To install individual features, replace it with `--extra viewer` or `--extra record`.

### Quick Verification

Verify the installation and run a minimal simulation step:

```bash
uv run python - <<'PYTHON'
import mujoco
import mujoco_ektro as mjw

xml = '<mujoco><worldbody><body pos="0 0 1"><freejoint/><geom size="0.1"/></body></worldbody></mujoco>'
model = mjw.put_model(mujoco.MjModel.from_xml_string(xml))
data = mjw.make_data(model, nworld=4)
mjw.step(model, data)
print(mjw.__version__, data.qpos.device, data.qpos.shape)
PYTHON
```

Run these commands from the source checkout. The speed test requires a MUSA or Vulkan GPU. Recording requires an OpenGL context.

```bash
uv run mujoco-ektro-testspeed benchmarks/humanoid/humanoid.xml --nworld=1024 --nstep=100
uv run mujoco-ektro-viewer benchmarks/humanoid/humanoid.xml
uv run mujoco-ektro-record benchmarks/humanoid/humanoid.xml --output humanoid.gif --nstep=200
```

### Running Tests

Choose a backend available on your machine.

```bash
# MUSA backend
uv run pytest --device=musa:0 mujoco_ektro/_src/io_test.py

# Vulkan backend
uv run pytest --device=vulkan:0 mujoco_ektro/_src/io_test.py

# CPU backend
uv run pytest --cpu mujoco_ektro/_src/io_test.py
```

See [benchmarks/README.md](benchmarks/README.md) for running the benchmark suite.

## Supported Environment

MuJoCo Ektro executes a unified Ektro kernel and algorithm path across all supported compute backends:

| Backend | Hardware / Target | Software / Driver Requirement | Device Argument Example |
| :--- | :--- | :--- | :--- |
| **CPU** | x86_64 Linux | Python >= 3.10 | `device="cpu"` |
| **MUSA** | Moore Threads MTT S5000 | Linux DDK 5.2.0 | `device="musa"` / `device="musa:0"` |
| **Vulkan** | Vulkan-capable GPUs (Linux) | Vulkan 1.4 loader, vendor ICD, and driver | `device="vulkan"` / `device="vulkan:0"` |

- **Operating System**: Linux (x86_64)
- **Python**: 3.10 – 3.12

## License

MuJoCo Ektro is licensed under the **Apache License, Version 2.0** (`Apache-2.0`). See [LICENSE.txt](LICENSE.txt) for the Moore Threads copyright and license terms.

See [NOTICE](NOTICE) for attribution to [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) (The Newton Developers) and [THIRD_PARTY_NOTICE.md](THIRD_PARTY_NOTICE.md) for the Ektro and MuJoCo Warp license texts.
