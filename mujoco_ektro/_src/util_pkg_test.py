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
"""Tests for package version utilities."""
from mujoco_ektro.conftest import (
    array_assign,
    array_fill,
    graph_capture_supported,
    device,
    device_is_gpu,
    type_is_composite,
    array_from_data,
)
import importlib.metadata
from unittest import mock
from absl.testing import absltest
from absl.testing import parameterized
from mujoco_ektro._src import util_pkg

class ParseVersionTest(parameterized.TestCase):
    """Tests for version string parsing."""

    @parameterized.parameters(('1.0.0', ((0, 1), (0, 0), (0, 0), (0, 0))), ('3.5.0', ((0, 3), (0, 5), (0, 0), (0, 0))), ('1.20.0', ((0, 1), (0, 20), (0, 0), (0, 0))), ('3.5.0.dev869102767', ((0, 3), (0, 5), (0, 0), (-1, 'dev869102767'), (0, 0))), ('3.5.0-foobar', ((0, 3), (0, 5), (0, 0), (0, 0))), ('1.0.0-alpha', ((0, 1), (0, 0), (0, 0), (0, 0))), ('3.9.0-newton', ((0, 3), (0, 9), (0, 0), (0, 0))))
    def test_parse_version(self, version_str, expected):
        self.assertEqual(util_pkg._parse_version(version_str), expected)

class CheckVersionTest(parameterized.TestCase):
    """Tests for check_version function."""

    @parameterized.parameters(('pkg>=1.0.0', '1.0.0', True), ('pkg>=1.0.0', '1.0.1', True), ('pkg>=1.0.0', '2.0.0', True), ('pkg>=1.0.0', '0.9.0', False), ('pkg<=1.0.0', '1.0.0', True), ('pkg<=1.0.0', '0.9.0', True), ('pkg<=1.0.0', '1.0.1', False), ('pkg>1.0.0', '1.0.1', True), ('pkg>1.0.0', '1.0.0', False), ('pkg<1.0.0', '0.9.0', True), ('pkg<1.0.0', '1.0.0', False), ('pkg==1.0.0', '1.0.0', True), ('pkg==1.0.0', '1.0.1', False), ('pkg!=1.0.0', '1.0.1', True), ('pkg!=1.0.0', '1.0.0', False), ('pkg>=3.5.0', '3.5.0.dev869102767', False), ('pkg>3.5.0', '3.5.0.dev869102767', False), ('pkg>=3.5.0', '3.5.0', True), ('pkg>=3.5.0.dev', '3.5.0', True), ('pkg>=3.5.0', '3.5.0-foobar', True), ('pkg>=3.9.0', '3.9.0-newton', True))
    def test_check_version(self, spec, installed_version, expected):
        with mock.patch('importlib.metadata.version', return_value=installed_version):
            self.assertEqual(util_pkg.check_version(spec), expected)

    @parameterized.parameters('numpy', '>=1.0.0', 'numpy~=1.0.0', '')
    def test_check_version_invalid_spec(self, spec):
        with self.assertRaises(ValueError):
            util_pkg.check_version(spec)

    def test_check_version_fallback_to_dunder_version(self):
        """Test fallback to __version__ when metadata lookup fails."""
        fake_module = mock.MagicMock()
        fake_module.__version__ = '2.0.0'
        with mock.patch('importlib.metadata.version', side_effect=importlib.metadata.PackageNotFoundError('pkg')), mock.patch('importlib.import_module', return_value=fake_module):
            self.assertTrue(util_pkg.check_version('pkg>=1.5.0'))
            self.assertFalse(util_pkg.check_version('pkg>=3.0.0'))

    def test_check_version_package_not_found(self):
        """Test that PackageNotFoundError is raised when both lookups fail."""
        with mock.patch('importlib.metadata.version', side_effect=importlib.metadata.PackageNotFoundError('nonexistent')), mock.patch('importlib.import_module', side_effect=ImportError):
            with self.assertRaises(importlib.metadata.PackageNotFoundError):
                util_pkg.check_version('nonexistent>=1.0.0')
if __name__ == '__main__':
    absltest.main()
