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

"""Step parity with MuJoCo C on models the fused and native paths take (with the MJW_* flags on)."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw

_XML = """
<mujoco>
  <option timestep="0.005" integrator="implicitfast" jacobian="{jacobian}"/>
  <worldbody>
    <geom type="plane" size="5 5 .1" priority="1" solref="0.004 1"/>
    <body pos="0 0 .3">
      <freejoint/>
      <geom type="capsule" size=".05 .1" solref="-1000 -10" mass="1"/>
      <body pos="0 .2 0">
        <joint type="hinge" axis="1 0 0" range="-0.05 0.05" margin="0.1"/>
        <geom type="capsule" size=".05 .1" mass="1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


class NativeTest(parameterized.TestCase):
  @parameterized.parameters("sparse", "auto")
  def test_limits_within_margin_and_priority_solref(self, jacobian):
    """Both limit rows of a range within twice the margin; the higher-priority geom's solref."""
    mjm = mujoco.MjModel.from_xml_string(_XML.format(jacobian=jacobian))
    mjd = mujoco.MjData(mjm)
    mjd.qpos[2] = 0.04
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=4, nconmax=16, njmax=32)
    for _ in range(3):
      mjw.step(m, d)
      mujoco.mj_step(mjm, mjd)
    self.assertEqual(d.nl.numpy()[0], mjd.nl)
    np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, atol=5e-3)

  def test_capture_first(self):
    """A step captured without an eager call first matches the eager step."""
    mjm = mujoco.MjModel.from_xml_string(_XML.format(jacobian="sparse"))
    mjd = mujoco.MjData(mjm)
    mjd.qpos[2] = 0.04
    mujoco.mj_forward(mjm, mjd)
    out = []
    for capture in (False, True):
      m = mjw.put_model(mjm)
      d = mjw.put_data(mjm, mjd, nworld=4, nconmax=16, njmax=32)
      if capture and wp.get_device().is_cuda:
        with wp.ScopedCapture() as cp:
          mjw.step(m, d)
        for _ in range(3):
          wp.capture_launch(cp.graph)
      else:
        for _ in range(3):
          mjw.step(m, d)
      out.append(d.qpos.numpy().copy())
    np.testing.assert_allclose(out[1], out[0], atol=1e-5)


if __name__ == "__main__":
  absltest.main()
