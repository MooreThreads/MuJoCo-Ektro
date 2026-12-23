# Contributing to MuJoCo Ektro

Thank you for your interest in contributing to MuJoCo Ektro!

## Development Setup

Follow the [installation instructions](README.md#installation--deployment) for your backend. From the repository root, install the editable package and development dependencies with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv sync --all-extras --python 3.12
```

## Coding & API Conventions

- Keep the public API surface in `mujoco_ektro/__init__.py` (`__all__`) aligned with upstream MuJoCo Warp `3.10.0`.
- Preserve kernel names, parameter order, and launch geometry (`dim` and `tile_group_size`) across backends; keep MUSA, Vulkan, and CPU on a single unified algorithm path whenever possible.
- All new Python source files under `mujoco_ektro/` must include the Apache-2.0 license header.
- Do not introduce a runtime dependency on `warp` or `mujoco_warp`.

## Running Tests

Run tests on both an accelerator backend (MUSA or Vulkan) and CPU:

```bash
# Accelerator backend (e.g. MUSA or Vulkan)
uv run pytest --device=musa:0 mujoco_ektro/_src/io_test.py
uv run pytest --device=vulkan:0 mujoco_ektro/_src/io_test.py

# CPU backend
uv run pytest --cpu mujoco_ektro/_src/io_test.py
```

When testing on MUSA, verify that no `*.mudmp` core dump files are generated in the working directory.

## Pull Requests

- Keep commits focused and use clear, imperative English commit subjects.
- Include unit tests covering any bug fix or behavioral change and report which backends were verified.
- By submitting a pull request, you agree that your contribution is licensed under the Apache License, Version 2.0.
