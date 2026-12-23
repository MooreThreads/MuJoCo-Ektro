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
"""Tests for actuator and sensor delay."""
from mujoco_ektro.conftest import (
    array_assign,
    array_fill,
    graph_capture_supported,
    device,
    device_is_gpu,
    type_is_composite,
    array_from_data,
)
import mujoco
import numpy as np
import ektro as ek
from absl.testing import absltest
from absl.testing import parameterized
from mujoco_ektro import State
from mujoco_ektro import get_data_into
from mujoco_ektro import get_state
from mujoco_ektro import init_ctrl_history
from mujoco_ektro import init_sensor_history
from mujoco_ektro import read_ctrl
from mujoco_ektro import read_sensor
from mujoco_ektro import set_state
from mujoco_ektro import step
from mujoco_ektro import test_data
_TOLERANCE = 1e-08

class PublicAPITest(absltest.TestCase):
    """Test public delay API functions against MuJoCo C reference."""

    def test_read_ctrl(self):
        """Test read_ctrl matches mj_readCtrl."""
        xml = '\n    <mujoco>\n      <option timestep="0.01"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1" mass="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <motor joint="slide" delay="0.02" nsample="3" interp="linear"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        for ctrl_val in [10.0, 20.0, 30.0]:
            mjd.ctrl[0] = ctrl_val
            ek.copy(d.ctrl, ek.array(np.full((1, 1), ctrl_val), dtype=float, device=device()))
            mujoco.mj_step(mjm, mjd)
            step(m, d)
        time_arr = d.time
        warp_result = ek.empty(d.nworld, dtype=float, device=device())
        read_ctrl(m, d, 0, time_arr, interp=-1, result=warp_result)
        mj_result = mujoco.mj_readCtrl(mjm, mjd, 0, mjd.time, -1)
        np.testing.assert_allclose(warp_result.numpy()[0], mj_result, atol=_TOLERANCE, err_msg='read_ctrl mismatch')
        warp_result_zoh = ek.empty(d.nworld, dtype=float, device=device())
        read_ctrl(m, d, 0, time_arr, interp=0, result=warp_result_zoh)
        mj_result_zoh = mujoco.mj_readCtrl(mjm, mjd, 0, mjd.time, 0)
        np.testing.assert_allclose(warp_result_zoh.numpy()[0], mj_result_zoh, atol=_TOLERANCE, err_msg='read_ctrl ZOH mismatch')

    def test_read_sensor(self):
        """Test read_sensor matches mj_readSensor."""
        xml = '\n    <mujoco>\n      <option timestep="0.01" gravity="0 0 0"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1"/>\n        </body>\n      </worldbody>\n      <sensor>\n        <jointpos joint="slide" delay="0.02" nsample="3" interp="linear"/>\n      </sensor>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        for i in range(4):
            qpos_val = float((i + 1) * 10)
            mjd.qpos[0] = qpos_val
            ek.copy(d.qpos, ek.array(np.full((1, 1), qpos_val), dtype=float, device=device()))
            mujoco.mj_step(mjm, mjd)
            step(m, d)
        dim = mjm.sensor_dim[0]
        time_arr = d.time
        result = ek.empty((d.nworld, dim), dtype=float, device=device())
        read_sensor(m, d, 0, time_arr, interp=-1, result=result)
        mj_result_buf = np.zeros(dim)
        ptr = mujoco.mj_readSensor(mjm, mjd, 0, mjd.time, mj_result_buf, -1)
        mj_val = ptr if ptr is not None else mj_result_buf
        np.testing.assert_allclose(result.numpy()[0], mj_val, atol=_TOLERANCE, err_msg='read_sensor mismatch')

    def test_read_sensor_arbitrary_times(self):
        """Read sensor at arbitrary query times, compare against C."""
        xml = '\n    <mujoco>\n      <option timestep="0.01" gravity="0 0 0"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1"/>\n        </body>\n      </worldbody>\n      <sensor>\n        <jointpos joint="slide" nsample="5"/>\n      </sensor>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        for (i, qval) in enumerate([1.0, 2.0, 3.0]):
            mjd.qpos[0] = qval
            ek.copy(d.qpos, ek.array(np.full((1, 1), qval), dtype=float, device=device()))
            mujoco.mj_step(mjm, mjd)
            step(m, d)
        dim = mjm.sensor_dim[0]
        for (query_time, expected) in [(0.0, 1.0), (0.01, 2.0), (0.02, 3.0)]:
            time_arr = ek.array([query_time], dtype=float, device=device())
            result = ek.empty((1, dim), dtype=float, device=device())
            read_sensor(m, d, 0, time_arr, interp=0, result=result)
            mj_result_buf = np.zeros(dim)
            ptr = mujoco.mj_readSensor(mjm, mjd, 0, query_time, mj_result_buf, 0)
            mj_val = ptr if ptr is not None else mj_result_buf
            np.testing.assert_allclose(result.numpy()[0], mj_val, atol=_TOLERANCE, err_msg=f'read_sensor mismatch at t={query_time}')

    def test_read_sensor_second_index(self):
        """Test read_sensor for sensor index > 0 (OOB bug regression test)."""
        xml = '\n    <mujoco>\n      <option timestep="0.01" gravity="0 0 0"/>\n      <worldbody>\n        <body>\n          <joint name="slide1" type="slide" axis="1 0 0"/>\n          <joint name="slide2" type="slide" axis="0 1 0"/>\n          <geom size="0.1"/>\n        </body>\n      </worldbody>\n      <sensor>\n        <jointpos joint="slide1" delay="0.02" nsample="3"/>\n        <jointpos joint="slide2" delay="0.02" nsample="3"/>\n      </sensor>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        for i in range(4):
            qpos_val = float((i + 1) * 10)
            mjd.qpos[0] = qpos_val
            mjd.qpos[1] = qpos_val * 2
            ek.copy(d.qpos, ek.array(np.array([[qpos_val, qpos_val * 2]]), dtype=float, device=device()))
            mujoco.mj_step(mjm, mjd)
            step(m, d)
        dim = mjm.sensor_dim[1]
        time_arr = d.time
        result = ek.empty((1, dim), dtype=float, device=device())
        read_sensor(m, d, 1, time_arr, interp=-1, result=result)
        mj_result_buf = np.zeros(dim)
        ptr = mujoco.mj_readSensor(mjm, mjd, 1, mjd.time, mj_result_buf, -1)
        mj_val = ptr if ptr is not None else mj_result_buf
        np.testing.assert_allclose(result.numpy()[0], mj_val, atol=_TOLERANCE, err_msg='read_sensor mismatch for sensor index 1 (OOB regression)')

    def test_init_ctrl_history(self):
        """Test init_ctrl_history sets buffer correctly."""
        xml = '\n    <mujoco>\n      <option timestep="0.01"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1" mass="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <motor joint="slide" delay="0.02" nsample="3"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        custom_times = np.array([0.1, 0.2, 0.3])
        custom_values = np.array([100.0, 200.0, 300.0])
        times_wp = ek.array(custom_times, dtype=float, device=device())
        values_wp = ek.array(custom_values.reshape(1, -1), dtype=float, device=device())
        init_ctrl_history(m, d, 0, times_wp, values_wp)
        mujoco.mj_initCtrlHistory(mjm, mjd, 0, custom_times, custom_values)
        query_time = 0.23
        time_arr = ek.array([query_time], dtype=float, device=device())
        warp_result = ek.empty(d.nworld, dtype=float, device=device())
        read_ctrl(m, d, 0, time_arr, interp=0, result=warp_result)
        mj_result = mujoco.mj_readCtrl(mjm, mjd, 0, query_time, 0)
        np.testing.assert_allclose(warp_result.numpy()[0], mj_result, atol=_TOLERANCE, err_msg='init_ctrl_history read mismatch')

    def test_init_sensor_history(self):
        """Test init_sensor_history sets buffer correctly."""
        xml = '\n    <mujoco>\n      <option timestep="0.01" gravity="0 0 0"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1"/>\n        </body>\n      </worldbody>\n      <sensor>\n        <jointpos joint="slide" delay="0.02" nsample="3"/>\n      </sensor>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        dim = mjm.sensor_dim[0]
        custom_times = np.array([0.1, 0.2, 0.3])
        custom_values = np.array([100.0, 200.0, 300.0])
        phase = 0.05
        times_wp = ek.array(custom_times, dtype=float, device=device())
        values_wp = ek.array(custom_values.reshape(1, -1), dtype=float, device=device())
        phase_wp = ek.array([phase], dtype=float, device=device())
        init_sensor_history(m, d, 0, times_wp, values_wp, phase=phase_wp)
        mujoco.mj_initSensorHistory(mjm, mjd, 0, custom_times, custom_values, phase)
        query_time = 0.23
        time_arr = ek.array([query_time], dtype=float, device=device())
        result = ek.empty((1, dim), dtype=float, device=device())
        read_sensor(m, d, 0, time_arr, interp=0, result=result)
        mj_result_buf = np.zeros(dim)
        ptr = mujoco.mj_readSensor(mjm, mjd, 0, query_time, mj_result_buf, 0)
        mj_val = ptr if ptr is not None else mj_result_buf
        np.testing.assert_allclose(result.numpy()[0], mj_val, atol=_TOLERANCE, err_msg='init_sensor_history read mismatch')

    def test_actuator_history_only(self):
        """Actuator with delay=0 records history but applies ctrl immediately."""
        xml = '\n    <mujoco>\n      <option timestep="0.01"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1" mass="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <motor joint="slide" delay="0.0" nsample="3"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        self.assertGreater(m.nhistory, 0)
        for ctrl_val in [10.0, 20.0, 30.0]:
            ek.copy(d.ctrl, ek.array(np.full((1, 1), ctrl_val), dtype=float, device=device()))
            step(m, d)
            np.testing.assert_allclose(d.actuator_force.numpy()[0, 0], ctrl_val, atol=_TOLERANCE)
        result = ek.empty(d.nworld, dtype=float, device=device())
        time_arr = ek.array([0.015], dtype=float, device=device())
        read_ctrl(m, d, 0, time_arr, interp=0, result=result)
        np.testing.assert_allclose(result.numpy()[0], 20.0, atol=_TOLERANCE)

    def test_sensor_history_only(self):
        """Sensor with delay=0 records history but reports current value."""
        xml = '\n    <mujoco>\n      <option timestep="0.01" gravity="0 0 0"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1"/>\n        </body>\n      </worldbody>\n      <sensor>\n        <jointpos joint="slide" delay="0.0" nsample="5"/>\n      </sensor>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        self.assertGreater(m.nhistory, 0)
        ek.copy(d.qpos, ek.array(np.full((1, 1), 10.0), dtype=float, device=device()))
        step(m, d)
        np.testing.assert_allclose(d.sensordata.numpy()[0, 0], 10.0, atol=_TOLERANCE)
        time_arr = ek.array([d.time.numpy()[0] - 0.005], dtype=float, device=device())
        result = ek.empty((d.nworld, 1), dtype=float, device=device())
        read_sensor(m, d, 0, time_arr, interp=0, result=result)
        np.testing.assert_allclose(result.numpy()[0, 0], 10.0, atol=_TOLERANCE)

class MultiWorldDelayTest(parameterized.TestCase):
    """Test delay with nworld > 1 and varying delay values."""

    @parameterized.parameters(1, 2)
    def test_actuator_delay(self, nworld):
        for (delay, nsample, nzero) in ((0.02, 2, 2), (0.04, 5, 4)):
            xml = f'\n      <mujoco>\n        <option timestep="0.01"/>\n        <worldbody>\n          <body>\n            <joint name="slide" type="slide"/>\n            <geom size="0.1" mass="1"/>\n          </body>\n        </worldbody>\n        <actuator>\n          <motor joint="slide" delay="{delay}" nsample="{nsample}"/>\n        </actuator>\n      </mujoco>\n      '
            (mjm, mjd, m, d) = test_data.fixture(xml=xml, nworld=nworld)
            ek.copy(d.ctrl, ek.array(np.full((nworld, 1), 10.0), dtype=float, device=device()))
            for i in range(nzero):
                step(m, d)
                for w in range(nworld):
                    act_force = d.actuator_force.numpy()[w, 0]
                    np.testing.assert_allclose(act_force, 0.0, atol=_TOLERANCE, err_msg=f'nworld={nworld} delay={delay} world={w} step {i}')
            step(m, d)
            for w in range(nworld):
                act_force = d.actuator_force.numpy()[w, 0]
                np.testing.assert_allclose(act_force, 10.0, atol=_TOLERANCE, err_msg=f'nworld={nworld} delay={delay} world={w} step {nzero}')

    @parameterized.parameters(1, 2)
    def test_sensor_delay(self, nworld):
        for (delay, nsample, expected) in ((0.02, 3, [0.0, 0.0, 10.0, 20.0]), (0.04, 5, [0.0, 0.0, 0.0, 0.0, 10.0])):
            xml = f'\n      <mujoco>\n        <option timestep="0.01" gravity="0 0 0"/>\n        <worldbody>\n          <body>\n            <joint name="slide" type="slide"/>\n            <geom size="0.1"/>\n          </body>\n        </worldbody>\n        <sensor>\n          <jointpos joint="slide" delay="{delay}" nsample="{nsample}"/>\n        </sensor>\n      </mujoco>\n      '
            (mjm, mjd, m, d) = test_data.fixture(xml=xml, nworld=nworld)
            for i in range(len(expected)):
                qpos_val = float((i + 1) * 10)
                ek.copy(d.qpos, ek.array(np.full((nworld, 1), qpos_val), dtype=float, device=device()))
                step(m, d)
                for w in range(nworld):
                    sdata = d.sensordata.numpy()[w, 0]
                    np.testing.assert_allclose(sdata, expected[i], atol=_TOLERANCE, err_msg=f'nworld={nworld} delay={delay} world={w} step {i}')

class MultiActuatorSensorDelayTest(absltest.TestCase):
    """Test delay with multiple actuators/sensors with different delays."""

    def test_multi_actuator_delay(self):
        """2 actuators with different delays."""
        xml = '\n    <mujoco>\n      <option timestep="0.01"/>\n      <worldbody>\n        <body>\n          <joint name="slide1" type="slide" axis="1 0 0"/>\n          <joint name="slide2" type="slide" axis="0 1 0"/>\n          <geom size="0.1" mass="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <motor joint="slide1" delay="0.02" nsample="2"/>\n        <motor joint="slide2" delay="0.03" nsample="3"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        mjd.ctrl[:] = 10.0
        ek.copy(d.ctrl, ek.array(np.full((1, 2), 10.0), dtype=float, device=device()))
        for i in range(5):
            mujoco.mj_step(mjm, mjd)
            step(m, d)
            mj_force = mjd.actuator_force.copy()
            warp_force = d.actuator_force.numpy()[0]
            np.testing.assert_allclose(warp_force, mj_force, atol=_TOLERANCE, err_msg=f'actuator_force mismatch at step {i}')

    def test_multi_sensor_delay(self):
        """2 sensors with different delays."""
        xml = '\n    <mujoco>\n      <option timestep="0.01" gravity="0 0 0"/>\n      <worldbody>\n        <body>\n          <joint name="slide1" type="slide" axis="1 0 0"/>\n          <joint name="slide2" type="slide" axis="0 1 0"/>\n          <geom size="0.1"/>\n        </body>\n      </worldbody>\n      <sensor>\n        <jointpos joint="slide1" delay="0.02" nsample="3"/>\n        <jointpos joint="slide2" delay="0.03" nsample="4"/>\n      </sensor>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        for i in range(5):
            qpos_val = float((i + 1) * 10)
            mjd.qpos[:] = qpos_val
            ek.copy(d.qpos, ek.array(np.full((1, mjm.nq), qpos_val), dtype=float, device=device()))
            mujoco.mj_step(mjm, mjd)
            step(m, d)
            mj_sdata = mjd.sensordata.copy()
            warp_sdata = d.sensordata.numpy()[0, :mjm.nsensordata]
            np.testing.assert_allclose(warp_sdata, mj_sdata, atol=_TOLERANCE, err_msg=f'sensordata mismatch at step {i}')

class InterpolationTest(parameterized.TestCase):
    """Test linear and cubic interpolation against MuJoCo C reference."""

    @parameterized.parameters(('linear', 1, 0.015, 3), ('cubic', 2, 0.015, 5))
    def test_actuator_interp(self, interp_name, interp_val, delay, nsample):
        xml = f'\n    <mujoco>\n      <option timestep="0.01"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1" mass="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <motor joint="slide" delay="{delay}" nsample="{nsample}"\n               interp="{interp_name}"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        self.assertEqual(mjm.actuator_history[0, 1], interp_val)
        for i in range(6):
            ctrl_val = float((i + 1) * 10)
            mjd.ctrl[0] = ctrl_val
            ek.copy(d.ctrl, ek.array(np.full((1, 1), ctrl_val), dtype=float, device=device()))
            mujoco.mj_step(mjm, mjd)
            step(m, d)
            mj_force = mjd.actuator_force[0]
            warp_force = d.actuator_force.numpy()[0, 0]
            np.testing.assert_allclose(warp_force, mj_force, atol=_TOLERANCE, err_msg=f'{interp_name} interp mismatch at step {i}')

    @parameterized.parameters(('linear', 1, 0.015, 3), ('cubic', 2, 0.015, 5))
    def test_sensor_interp(self, interp_name, interp_val, delay, nsample):
        xml = f'\n    <mujoco>\n      <option timestep="0.01" gravity="0 0 0"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1"/>\n        </body>\n      </worldbody>\n      <sensor>\n        <jointpos joint="slide" delay="{delay}" nsample="{nsample}"\n                  interp="{interp_name}"/>\n      </sensor>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        self.assertEqual(mjm.sensor_history[0, 1], interp_val)
        for i in range(6):
            qpos_val = float((i + 1) * 10)
            mjd.qpos[0] = qpos_val
            ek.copy(d.qpos, ek.array(np.full((1, 1), qpos_val), dtype=float, device=device()))
            mujoco.mj_step(mjm, mjd)
            step(m, d)
            mj_sdata = mjd.sensordata[0]
            warp_sdata = d.sensordata.numpy()[0, 0]
            np.testing.assert_allclose(warp_sdata, mj_sdata, atol=_TOLERANCE, err_msg=f'{interp_name} interp mismatch at step {i}')

    def test_read_ctrl_cubic(self):
        """read_ctrl with cubic interpolation, compared to MuJoCo C."""
        xml = '\n    <mujoco>\n      <option timestep="0.01"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1" mass="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <motor joint="slide" delay="0.015" nsample="5" interp="cubic"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        for ctrl_val in [10.0, 20.0, 30.0, 40.0, 50.0]:
            mjd.ctrl[0] = ctrl_val
            ek.copy(d.ctrl, ek.array(np.full((1, 1), ctrl_val), dtype=float, device=device()))
            mujoco.mj_step(mjm, mjd)
            step(m, d)
        time_arr = d.time
        warp_result = ek.empty(d.nworld, dtype=float, device=device())
        read_ctrl(m, d, 0, time_arr, interp=2, result=warp_result)
        mj_result = mujoco.mj_readCtrl(mjm, mjd, 0, mjd.time, 2)
        np.testing.assert_allclose(warp_result.numpy()[0], mj_result, atol=_TOLERANCE, err_msg='read_ctrl cubic interp mismatch')

class SensorFeatureTest(absltest.TestCase):
    """Test sensor-specific features: interval and multi-dimensional sensors."""

    def test_sensor_delay_interval(self):
        """Combined delay + interval, matching SensorDelayInterval C test."""
        xml = '\n    <mujoco>\n      <option timestep="0.01" gravity="0 0 0"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1"/>\n        </body>\n      </worldbody>\n      <sensor>\n        <jointpos joint="slide" delay="0.02" interval="0.03 0" nsample="5"/>\n      </sensor>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        self.assertEqual(mjm.sensor_history[0, 0], 5)
        np.testing.assert_allclose(mjm.sensor_delay[0], 0.02, atol=1e-10)
        mjd.qpos[0] = 5.0
        ek.copy(d.qpos, ek.array(np.full((1, 1), 5.0), dtype=float, device=device()))
        for i in range(3):
            mujoco.mj_step(mjm, mjd)
            step(m, d)
            np.testing.assert_allclose(d.sensordata.numpy()[0, 0], mjd.sensordata[0], atol=_TOLERANCE, err_msg=f'step {i}')

    def test_sensor_delay_multi_dim(self):
        """3D ballangvel with delay, matching SensorDelayMultiDim C test."""
        xml = '\n    <mujoco>\n      <option timestep="0.01"/>\n      <worldbody>\n        <body>\n          <joint name="ball" type="ball"/>\n          <geom size="0.1"/>\n        </body>\n      </worldbody>\n      <sensor>\n        <ballangvel joint="ball" delay="0.02" nsample="2"/>\n      </sensor>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        self.assertEqual(mjm.sensor_dim[0], 3)
        mjd.qvel[:] = [1.0, 2.0, 3.0]
        ek.copy(d.qvel, ek.array(np.array([[1.0, 2.0, 3.0]]), dtype=float, device=device()))
        for _ in range(4):
            mujoco.mj_step(mjm, mjd)
            step(m, d)
            warp_sdata = d.sensordata.numpy()[0, :3]
            np.testing.assert_allclose(warp_sdata, mjd.sensordata[:3], atol=_TOLERANCE)

class MonotonicityCheckTest(absltest.TestCase):
    """Test strict monotonicity check in init functions."""

    def test_init_ctrl_history_monotonicity(self):
        xml = '\n    <mujoco>\n      <option timestep="0.01"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1" mass="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <motor joint="slide" delay="0.02" nsample="3"/>\n      </actuator>\n    </mujoco>\n    '
        (_, _, m, d) = test_data.fixture(xml=xml)
        values = ek.array(np.full((1, 3), 1.0), dtype=float, device=device())
        for bad in ([0.1, 0.05, 0.2], [0.1, 0.1, 0.2]):
            with self.assertRaises(ValueError):
                init_ctrl_history(m, d, 0, ek.array(bad, dtype=float, device=device()), values)
        init_ctrl_history(m, d, 0, ek.array([0.1, 0.2, 0.3], dtype=float, device=device()), values)

    def test_init_sensor_history_monotonicity(self):
        xml = '\n    <mujoco>\n      <option timestep="0.01" gravity="0 0 0"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1"/>\n        </body>\n      </worldbody>\n      <sensor>\n        <jointpos joint="slide" delay="0.02" nsample="3"/>\n      </sensor>\n    </mujoco>\n    '
        (_, _, m, d) = test_data.fixture(xml=xml)
        values = ek.array(np.full((1, 3), 1.0), dtype=float, device=device())
        phase = ek.array([0.0], dtype=float, device=device())
        with self.assertRaises(ValueError):
            init_sensor_history(m, d, 0, ek.array([0.3, 0.2, 0.1], dtype=float, device=device()), values, phase=phase)

class BufferMechanicsTest(parameterized.TestCase):
    """Test buffer mechanics: save/restore, out-of-order insertion."""

    @parameterized.parameters(1, 2)
    def test_state_save_restore_actuator(self, nworld):
        """Save/restore history state gives identical actuator delay results."""
        xml = '\n    <mujoco>\n      <option timestep="0.01"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1" mass="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <motor joint="slide" delay="0.02" nsample="3"/>\n      </actuator>\n    </mujoco>\n    '
        (_, _, m, d) = test_data.fixture(xml=xml, nworld=nworld)
        ek.copy(d.ctrl, ek.array(np.full((nworld, 1), 10.0), dtype=float, device=device()))
        for _ in range(3):
            step(m, d)
        saved_history = ek.empty_like(d.history)
        ek.copy(saved_history, d.history)
        saved_time = d.time.numpy().copy()
        saved_qpos = d.qpos.numpy().copy()
        saved_qvel = d.qvel.numpy().copy()
        saved_qacc_warmstart = d.qacc_warmstart.numpy().copy()
        ek.copy(d.ctrl, ek.array(np.full((nworld, 1), 20.0), dtype=float, device=device()))
        for _ in range(3):
            step(m, d)
        force_after = d.actuator_force.numpy().copy()
        ek.copy(d.history, saved_history)
        ek.copy(d.time, ek.array(saved_time, dtype=float, device=device()))
        ek.copy(d.qpos, ek.array(saved_qpos, dtype=float, device=device()))
        ek.copy(d.qvel, ek.array(saved_qvel, dtype=float, device=device()))
        ek.copy(d.qacc_warmstart, ek.array(saved_qacc_warmstart, dtype=float, device=device()))
        ek.copy(d.ctrl, ek.array(np.full((nworld, 1), 20.0), dtype=float, device=device()))
        for _ in range(3):
            step(m, d)
        force_restored = d.actuator_force.numpy().copy()
        np.testing.assert_allclose(force_after, force_restored, atol=_TOLERANCE, err_msg=f'nworld={nworld}: force mismatch after state restore')

    @parameterized.parameters(1, 2)
    def test_state_save_restore_sensor(self, nworld):
        """Save/restore history state gives identical sensor delay results."""
        xml = '\n    <mujoco>\n      <option timestep="0.01" gravity="0 0 0"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <motor joint="slide"/>\n      </actuator>\n      <sensor>\n        <jointpos joint="slide" delay="0.02" nsample="3"/>\n      </sensor>\n    </mujoco>\n    '
        (_, _, m, d) = test_data.fixture(xml=xml, nworld=nworld)
        ek.copy(d.ctrl, ek.array(np.full((nworld, 1), 5.0), dtype=float, device=device()))
        for _ in range(3):
            step(m, d)
        saved_history = ek.empty_like(d.history)
        ek.copy(saved_history, d.history)
        saved_time = d.time.numpy().copy()
        saved_qpos = d.qpos.numpy().copy()
        saved_qvel = d.qvel.numpy().copy()
        saved_qacc_warmstart = d.qacc_warmstart.numpy().copy()
        ek.copy(d.ctrl, ek.array(np.full((nworld, 1), 10.0), dtype=float, device=device()))
        for _ in range(3):
            step(m, d)
        sensor_after = d.sensordata.numpy().copy()
        ek.copy(d.history, saved_history)
        ek.copy(d.time, ek.array(saved_time, dtype=float, device=device()))
        ek.copy(d.qpos, ek.array(saved_qpos, dtype=float, device=device()))
        ek.copy(d.qvel, ek.array(saved_qvel, dtype=float, device=device()))
        ek.copy(d.qacc_warmstart, ek.array(saved_qacc_warmstart, dtype=float, device=device()))
        ek.copy(d.ctrl, ek.array(np.full((nworld, 1), 10.0), dtype=float, device=device()))
        for _ in range(3):
            step(m, d)
        sensor_restored = d.sensordata.numpy().copy()
        np.testing.assert_allclose(sensor_after, sensor_restored, atol=_TOLERANCE, err_msg=f'nworld={nworld}: sensor mismatch after state restore')

    @parameterized.parameters(1, 2)
    def test_insert_and_read_at_middle_time(self, nworld):
        """Insert values at specific times, then read at a time between them."""
        xml = '\n    <mujoco>\n      <option timestep="0.01"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1" mass="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <motor joint="slide" delay="0.02" nsample="5" interp="linear"/>\n      </actuator>\n    </mujoco>\n    '
        (_, _, m, d) = test_data.fixture(xml=xml, nworld=nworld)
        times = ek.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=float, device=device())
        values = ek.array(np.tile([1.0, 2.0, 3.0, 4.0, 5.0], (nworld, 1)), dtype=float, device=device())
        init_ctrl_history(m, d, 0, times, values)
        delay = 0.02
        for (read_t, expected) in [(0.25, 2.5), (0.35, 3.5)]:
            query_time = ek.array(np.full(nworld, read_t + delay), dtype=float, device=device())
            result = ek.empty((nworld,), dtype=float, device=device())
            read_ctrl(m, d, 0, query_time, 1, result)
            for w in range(nworld):
                np.testing.assert_allclose(result.numpy()[w], expected, atol=_TOLERANCE, err_msg=f'nworld={nworld}, world={w}: read at t={read_t}')

    def test_init_replace_on_collision(self):
        """Initializing with same times replaces values (exact match path)."""
        xml = '\n    <mujoco>\n      <option timestep="0.01"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1" mass="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <motor joint="slide" delay="0.02" nsample="3"/>\n      </actuator>\n    </mujoco>\n    '
        (_, _, m, d) = test_data.fixture(xml=xml)
        times = ek.array([0.1, 0.2, 0.3], dtype=float, device=device())
        delay = 0.02
        query = ek.array([0.2 + delay], dtype=float, device=device())
        result = ek.empty((1,), dtype=float, device=device())
        init_ctrl_history(m, d, 0, times, ek.array(np.array([[1.0, 2.0, 3.0]]), dtype=float, device=device()))
        read_ctrl(m, d, 0, query, 0, result)
        np.testing.assert_allclose(result.numpy()[0], 2.0, atol=_TOLERANCE)
        init_ctrl_history(m, d, 0, times, ek.array(np.array([[10.0, 20.0, 30.0]]), dtype=float, device=device()))
        read_ctrl(m, d, 0, query, 0, result)
        np.testing.assert_allclose(result.numpy()[0], 20.0, atol=_TOLERANCE)

class StressWrapTest(parameterized.TestCase):
    """Stress test: many steps to exercise circular buffer wrapping."""

    @parameterized.parameters(1, 2)
    def test_long_actuator_delay_wrapping(self, nworld):
        """25 steps with nsample=5 to exercise full circular buffer wrapping.

    Compare each step's actuator_force against MuJoCo C reference.
    Uses nsample=5 (more than minimum) to exercise wrapping with excess slots.
    """
        xml = '\n    <mujoco>\n      <option timestep="0.01"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1" mass="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <motor joint="slide" delay="0.02" nsample="5"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml, nworld=nworld)
        nsteps = 25
        for step_i in range(nsteps):
            ctrl_val = float((step_i + 1) * 3.0)
            mjd.ctrl[0] = ctrl_val
            mujoco.mj_step(mjm, mjd)
            ek.copy(d.ctrl, ek.array(np.full((nworld, 1), ctrl_val), dtype=float, device=device()))
            step(m, d)
            mj_force = mjd.actuator_force[0]
            warp_force = d.actuator_force.numpy()[0, 0]
            np.testing.assert_allclose(warp_force, mj_force, atol=_TOLERANCE, err_msg=f'nworld={nworld}, step {step_i}: force {warp_force} vs C {mj_force}')

    @parameterized.parameters(1, 2)
    def test_long_sensor_delay_wrapping(self, nworld):
        """25 steps with nsample=5 to exercise full sensor circular buffer wrapping."""
        xml = '\n    <mujoco>\n      <option timestep="0.01" gravity="0 0 0"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1" mass="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <motor joint="slide"/>\n      </actuator>\n      <sensor>\n        <jointpos joint="slide" delay="0.02" nsample="5"/>\n      </sensor>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml, nworld=nworld)
        nsteps = 25
        for step_i in range(nsteps):
            ctrl_val = float((step_i + 1) * 2.0)
            mjd.ctrl[0] = ctrl_val
            mujoco.mj_step(mjm, mjd)
            ek.copy(d.ctrl, ek.array(np.full((nworld, 1), ctrl_val), dtype=float, device=device()))
            step(m, d)
            mj_sensor = mjd.sensordata[0]
            warp_sensor = d.sensordata.numpy()[0, 0]
            np.testing.assert_allclose(warp_sensor, mj_sensor, atol=_TOLERANCE, err_msg=f'nworld={nworld}, step {step_i}: sensor {warp_sensor} vs C {mj_sensor}')

class ActivationDelayTest(parameterized.TestCase):
    """Test combining activation dynamics with actuator delay."""

    @parameterized.parameters(1, 2)
    def test_filter_with_delay(self, nworld):
        """Actuator with dyntype=filter and delay should match C reference.

    The activation dynamics da/dt = (u-a)/tau are independent of delay,
    but the ctrl signal fed to dynamics is the delayed ctrl.
    """
        xml = '\n    <mujoco>\n      <option timestep="0.01"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1" mass="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <general joint="slide" dyntype="filter" dynprm="0.05"\n                 gainprm="1" biastype="none"\n                 delay="0.02" nsample="3"/>\n      </actuator>\n    </mujoco>\n    '
        mjm = mujoco.MjModel.from_xml_string(xml)
        mjd = mujoco.MjData(mjm)
        (_, _, m, d) = test_data.fixture(xml=xml, nworld=nworld)
        nsteps = 15
        for step_i in range(nsteps):
            ctrl_val = 1.0
            mjd.ctrl[0] = ctrl_val
            mujoco.mj_step(mjm, mjd)
            ek.copy(d.ctrl, ek.array(np.full((nworld, 1), ctrl_val), dtype=float, device=device()))
            step(m, d)
            mj_act = mjd.act[0]
            warp_act = d.act.numpy()[0, 0]
            np.testing.assert_allclose(warp_act, mj_act, atol=_TOLERANCE, err_msg=f'nworld={nworld}, step {step_i}: act {warp_act} vs C {mj_act}')
            mj_force = mjd.actuator_force[0]
            warp_force = d.actuator_force.numpy()[0, 0]
            np.testing.assert_allclose(warp_force, mj_force, atol=_TOLERANCE, err_msg=f'nworld={nworld}, step {step_i}: force {warp_force} vs C {mj_force}')

    @parameterized.parameters(1, 2)
    def test_integrator_with_delay(self, nworld):
        """Actuator with dyntype=integrator and delay should match C reference."""
        xml = '\n    <mujoco>\n      <option timestep="0.01"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1" mass="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <general joint="slide" dyntype="integrator"\n                 gainprm="1" biastype="none"\n                 delay="0.02" nsample="3"/>\n      </actuator>\n    </mujoco>\n    '
        mjm = mujoco.MjModel.from_xml_string(xml)
        mjd = mujoco.MjData(mjm)
        (_, _, m, d) = test_data.fixture(xml=xml, nworld=nworld)
        nsteps = 10
        for step_i in range(nsteps):
            ctrl_val = 5.0
            mjd.ctrl[0] = ctrl_val
            mujoco.mj_step(mjm, mjd)
            ek.copy(d.ctrl, ek.array(np.full((nworld, 1), ctrl_val), dtype=float, device=device()))
            step(m, d)
            mj_act = mjd.act[0]
            warp_act = d.act.numpy()[0, 0]
            np.testing.assert_allclose(warp_act, mj_act, atol=_TOLERANCE, err_msg=f'nworld={nworld}, step {step_i}: act {warp_act} vs C {mj_act}')

class StateParityTest(absltest.TestCase):
    """Test state parity features for get_state, set_state, and get_data_into."""

    def test_get_data_into_history(self):
        """Test get_data_into copies history from device back to host."""
        xml = '\n    <mujoco>\n      <option timestep="0.01"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1" mass="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <motor joint="slide" delay="0.02" nsample="3"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, mjd, m, d) = test_data.fixture(xml=xml)
        ek.copy(d.ctrl, ek.array(np.full((1, 1), 100.0), dtype=float, device=device()))
        step(m, d)
        dev_history = d.history.numpy()[0]
        self.assertTrue((dev_history != 0.0).any())
        get_data_into(mjd, mjm, d, world_id=0)
        np.testing.assert_allclose(mjd.history, dev_history, atol=_TOLERANCE)

    def test_state_history_get_set(self):
        """Test get_state and set_state correctly serialize/deserialize HISTORY."""
        xml = '\n    <mujoco>\n      <option timestep="0.01"/>\n      <worldbody>\n        <body>\n          <joint name="slide" type="slide"/>\n          <geom size="0.1" mass="1"/>\n        </body>\n      </worldbody>\n      <actuator>\n        <motor joint="slide" delay="0.02" nsample="3"/>\n      </actuator>\n    </mujoco>\n    '
        (mjm, _, m, d) = test_data.fixture(xml=xml)
        ek.copy(d.ctrl, ek.array(np.full((1, 1), 50.0), dtype=float, device=device()))
        step(m, d)
        state_size = mujoco.mj_stateSize(mjm, State.PHYSICS.value)
        state_wp = ek.empty((1, state_size), dtype=float, device=device())
        get_state(m, d, state_wp, State.PHYSICS.value)
        state_np = state_wp.numpy()[0]
        self.assertTrue((state_np != 0.0).any())
        (_, _, _, d2) = test_data.fixture(xml=xml)
        set_state(m, d2, state_wp, State.PHYSICS.value)
        np.testing.assert_allclose(d2.history.numpy(), d.history.numpy(), atol=_TOLERANCE)
if __name__ == '__main__':
    absltest.main()
