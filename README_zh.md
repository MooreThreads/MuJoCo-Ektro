# MuJoCo Ektro

[English](README.md) | 简体中文

## 概览

**MuJoCo Ektro**（`mujoco_ektro`）是 [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) 的 Ektro 原生后端移植版本，面向大规模并行 GPU / CPU 机器人物理仿真与光线追踪渲染。

本项目基于上游 MuJoCo Warp `3.10.0`（commit [`a3f6bde0`](https://github.com/google-deepmind/mujoco_warp/commit/a3f6bde0708c1d1c4e54cb723ff20e9e9ac329c0)）移植并构建在 **Ektro** 的跨后端 kernel、设备数组、tile 与图捕获（Graph Capture）运行时之上，可在不依赖 `warp` 或 `mujoco_warp` 的情况下独立运行：

- **Ektro** 负责计算语言、设备数组、kernel / tile 编译、计算图捕获以及覆盖 MUSA、Vulkan 与 CPU 的多后端运行时。
- **MuJoCo Ektro** 在统一的顶层 Python 包（`mujoco_ektro`）下保持与 MuJoCo Warp 一致的公开 Python API（`import mujoco_ektro as mjw`）、`Model`/`Data` 数据布局、kernel launch 约定、CLI 工具与单元测试。

基于 MuJoCo Ektro，你可以在 GPU 与 CPU 上构建大规模并行仿真、强化学习训练与合成数据生成管线：

- **批量刚体与软体动力学**：支持正逆动力学（`step`、`step1`、`step2`、`forward`、`inverse`），包含半隐式 Euler、RK4、Implicit、ImplicitFast 积分器，稀疏与稠密质量矩阵分解、肌腱（tendon）、执行器、被动/流体力以及 flex 可变形体。
- **完整碰撞检测管线**：支持 NXN 与扫掠裁剪（SAP）宽相、基础几何体窄相、带 MultiCCD 的 GJK/EPA 凸包与高度场（heightfield）窄相、flex 碰撞以及自定义 SDF 窄相插件。
- **约束与分岛求解器**：支持金字塔与椭圆摩擦锥、带 tiled / cooperative Cholesky 与迭代线搜索的 Newton / CG 求解器、约束分岛（island）、休眠/唤醒树（sleep/wake）以及条件计算图执行。
- **射线查询与批量渲染**：支持物化 BVH 构建与动态更新（`refit_bvh`）、多环境射线求交（`ray`、`rays`）以及分阶段 RGB / 深度 / 分割图渲染（`create_render_context`、`render`、`get_rgb`、`get_depth`、`get_segmentation`），支持纹理、阴影与天空盒。
- **传感器、历史缓存与工具链**：覆盖位置/速度/加速度传感器、延迟控制与传感器历史缓存、状态读写（`get_state`/`set_state`）、雅可比计算（`jac`），并提供 `mujoco-ektro-testspeed`、`mujoco-ektro-viewer` 与 `mujoco-ektro-record` 命令行工具。

## 示例

MuJoCo Ektro 支持从带接触的刚体到软体、布料、带符号距离场（SDF）等多种物理系统的仿真。

请先完成[安装与部署](#安装与部署)，再从仓库根目录执行下列命令。部分场景首次运行时会从 GitHub 下载资源。原生查看器（`--view`）需要支持 OpenGL 的图形桌面环境。

以下预览图来自 [MuJoCo Warp 3.10.0](https://github.com/google-deepmind/mujoco_warp/tree/v3.10.0/benchmarks)。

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

## 当前版本摘要（`3.10.0`）

`3.10.0` 版本对齐上游 MuJoCo Warp `3.10.0`，覆盖全部 90 个顶层公开 API 导出（`mujoco_ektro.__all__`）、29 个测试模块与完整 benchmark 场景：

| 模块 / 领域 | 公开 API 与核心能力 |
| :--- | :--- |
| **模型与数据 IO** | `put_model`、`make_data`、`put_data`、`get_data_into`、`reset_data`、`set_const`、`set_const_0`、`set_const_fixed`、`set_length_range`，支持 `batch_sizes` 批量模型字段 |
| **动力学与积分器** | `step`、`step1`、`step2`、`forward`、`fwd_position`、`fwd_velocity`、`fwd_actuation`、`fwd_acceleration`、`euler`、`implicit`、`rungekutta4`、`inverse`、`passive`、`deriv_smooth_vel` |
| **运动学与质量矩阵** | `kinematics`、`com_pos`、`com_vel`、`camlight`、`flex`、`tendon`、`transmission`、`crb`、`factor_m`、`solve_m`、`rne`、`rne_postconstraint`、`subtree_vel` |
| **碰撞检测** | `collision`、`nxn_broadphase`、`sap_broadphase`、`primitive_narrowphase`、`sdf_narrowphase`、凸包/高度场 GJK+EPA+MultiCCD、flex 碰撞、`Callback.contactfilter` |
| **约束、分岛与求解器** | `make_constraint`、`island`、`solve`、Newton 与 CG 求解器、稠密/稀疏与 cooperative Cholesky、休眠/唤醒支持 |
| **传感器与历史缓存** | `sensor_pos`、`sensor_vel`、`sensor_acc`、`energy_pos`、`energy_vel`、`init_ctrl_history`、`init_sensor_history`、`read_ctrl`、`read_sensor` |
| **射线查询与渲染** | `create_render_context`、`refit_bvh`、`ray`、`rays`、`render`、`get_rgb`、`get_depth`、`get_segmentation` |
| **辅助接口与类型** | `contact_force`、`get_state`、`set_state`、`jac`、`mul_m`、`xfrc_accumulate`、`Model`、`Data`、`Option`、`Callback`、`RenderContext` 及 MuJoCo 枚举/位标志 |
| **命令行与基准测试** | `mujoco-ektro-testspeed`、`mujoco-ektro-viewer`（MuJoCo 原生与 `mjviser`）、`mujoco-ektro-record` 及 `benchmarks/` 基准测试集 |

### 相对上游 `3.10.0` 的扩展与已知限制

- **逐环境刚体碰撞掩码（Ektro 扩展）**：`put_model(..., geom_active=...)` 与 `Model.geom_active` 支持在宽相按 world 启用/禁用刚体几何槽位，便于多环境异构场景共享同一计算图（仅覆盖刚体接触，不支持 `nflex > 0`，不影响渲染与射线查询）。
- **直接复用 `Model` 与局部 `reset_data`**：`make_data` / `put_data` 支持直接传入已创建的 `mujoco_ektro.Model`（`device=None` 时自动继承其所在设备）；局部 `reset_data(m, d, reset=...)` 会原地紧缩未重置 world 的接触池并同步更新 `d.efc.id`。
- **当前限制**：
  - Ektro 暂未提供 JAX FFI 桥接（`jax_test.py` 默认跳过）。
  - `create_render_context(..., flex_render_smooth=False)` 当前会发出 `UserWarning` 并继续使用平滑法线渲染。
  - `mujoco-ektro-viewer` 在 RK4 积分器下采用图外（eager）执行，其他积分器在后端支持时默认启用图捕获。

## 安装与部署

在 x86_64 Linux 上安装 Git 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。使用 GPU 加速前，请先核对[驱动要求](#支持环境)。以下命令使用 Python 3.12，安装仿真包、Web 查看器、录屏工具和测试依赖。

```bash
git clone https://github.com/MooreThreads/MuJoCo-Ektro.git
cd MuJoCo-Ektro
uv sync --all-extras --python 3.12
```

uv 会创建 `.venv`，并从[摩尔线程公共软件源](https://dl.mthreads.com/repo/api/pypi/pypi/simple/) 获取 `ektro-lang==1.0.0`。其余依赖使用默认源。请在仓库根目录执行下方验证命令。

仅需核心功能时，省略 `--all-extras`。按需安装 Web 查看器或录屏依赖时，将其替换为 `--extra viewer` 或 `--extra record`。

### 快速验证

确认安装成功并执行最小多环境步进验证：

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

请在源码仓库根目录运行以下命令。性能测试需要 MUSA 或 Vulkan GPU，录屏需要 OpenGL 上下文。

```bash
uv run mujoco-ektro-testspeed benchmarks/humanoid/humanoid.xml --nworld=1024 --nstep=100
uv run mujoco-ektro-viewer benchmarks/humanoid/humanoid.xml
uv run mujoco-ektro-record benchmarks/humanoid/humanoid.xml --output humanoid.gif --nstep=200
```

### 运行单元测试

选择本机可用的后端运行单元测试。

```bash
# MUSA 后端
uv run pytest --device=musa:0 mujoco_ektro/_src/io_test.py

# Vulkan 后端
uv run pytest --device=vulkan:0 mujoco_ektro/_src/io_test.py

# CPU 后端
uv run pytest --cpu mujoco_ektro/_src/io_test.py
```

基准测试集使用方法见 [benchmarks/README.md](benchmarks/README.md)。

## 支持环境

MuJoCo Ektro 在所有支持的计算后端上均运行同一套 Ektro kernel 算法路径：

| 后端 | 硬件 / 目标平台 | 软件 / 驱动要求 | 设备参数示例 |
| :--- | :--- | :--- | :--- |
| **CPU** | x86_64 Linux | Python >= 3.10 | `device="cpu"` |
| **MUSA** | 摩尔线程 MTT S5000 | Linux DDK 5.2.0 | `device="musa"` / `device="musa:0"` |
| **Vulkan** | 支持 Vulkan 的 GPU（Linux） | Vulkan 1.4 Loader、厂商 ICD 与驱动 | `device="vulkan"` / `device="vulkan:0"` |

- **操作系统**：Linux (x86_64)
- **Python 版本**：3.10 – 3.12

## 开源协议

MuJoCo Ektro 采用 **Apache License, Version 2.0**（`Apache-2.0`）开源协议。摩尔线程的版权声明及完整许可条款见 [LICENSE.txt](LICENSE.txt)。

上游 [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)（The Newton Developers）的版权归属说明见 [NOTICE](NOTICE)。Ektro 和 MuJoCo Warp 的第三方声明及许可条款见 [THIRD_PARTY_NOTICE.md](THIRD_PARTY_NOTICE.md)。
