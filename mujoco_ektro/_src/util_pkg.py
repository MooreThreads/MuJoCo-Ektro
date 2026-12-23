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

import importlib
import importlib.metadata
import operator
import re


def _parse_version(version_str: str) -> tuple[tuple[int, int | str], ...]:
    version_str = version_str.split("-", 1)[0]
    parts = version_str.split(".")
    return tuple([(0, int(part)) if part.isdigit() else (-1, part) for part in parts] + [(0, 0)])


def check_version(spec: str) -> bool:
    match = re.match(r"^([a-zA-Z0-9_\-]+)(>=|<=|>|<|==|!=)(.+)$", spec)
    if not match:
        raise ValueError(f"Invalid version spec '{spec}'. Expected format: 'package>=version'")

    package_name, op, version_str = match.groups()
    required_version = _parse_version(version_str)

    try:
        installed_str = importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError as exc:
        try:
            module = importlib.import_module(package_name)
            installed_str = module.__version__
        except (ImportError, AttributeError):
            raise exc

    installed_version = _parse_version(installed_str)
    ops = {
        ">=": operator.ge,
        "<=": operator.le,
        ">": operator.gt,
        "<": operator.lt,
        "==": operator.eq,
        "!=": operator.ne,
    }
    return ops[op](installed_version, required_version)
