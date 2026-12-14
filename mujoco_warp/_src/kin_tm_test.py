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
"""Tests for kin_cn's tree mode (kin_tm)."""

from unittest import mock

import numpy as np
import warp as wp
from absl.testing import absltest

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import smooth

_ARM = """
<body pos="{x} 0 .5">
  <freejoint/>
  <geom type="capsule" fromto="0 0 0 .2 0 0" size=".03"/>
  <site name="s{i}" pos=".1 0 0"/>
  <body pos=".2 0 0">
    <joint name="a{i}" type="hinge" axis="0 1 0" damping=".1" stiffness=".5"/>
    <geom type="capsule" fromto="0 0 0 .2 0 0" size=".03"/>
    <body pos=".2 0 0">
      <joint name="b{i}" type="hinge" axis="0 0 1" range="-1 1"/>
      <joint name="c{i}" type="slide" axis="1 0 0"/>
      <geom type="box" size=".05 .05 .05"/>
    </body>
  </body>
</body>
"""

_XML = f"""
<mujoco>
  <option gravity="0 0 -9.81"/>
  <worldbody>
    <geom type="plane" size="5 5 .1"/>
    <site name="w" pos="1 1 1"/>
    {"".join(_ARM.format(x=i, i=i) for i in range(3))}
    <body pos="0 2 .5">
      <joint type="ball"/>
      <geom type="sphere" size=".1"/>
      <body pos=".2 0 0"><joint type="hinge" axis="1 0 0"/><geom type="sphere" size=".05"/></body>
    </body>
  </worldbody>
  <actuator>
    {"".join(f'<motor joint="a{i}" gear="2"/><position joint="b{i}" kp="5"/>' for i in range(3))}
  </actuator>
</mujoco>
"""


class KinTmTest(absltest.TestCase):
  def test_tree_mode(self):
    """The kinematics per tree match those per world, the world body's aggregates included."""
    mjm, mjd, m, d = test_data.fixture(xml=_XML, qvel_noise=0.5, ctrl_noise=0.5, nworld=3)
    self.assertIsNotNone(m._kin_tm)
    self.assertEqual(sorted((c.nt, c.nbody) for c in m._kin_tm), [(1, 3), (3, 4)])
    xfrc = d.xfrc_applied.numpy()
    xfrc[:, 1:] = 0.1
    d.xfrc_applied.assign(xfrc)
    out = []
    for tm in (True, False):
      with (
        mock.patch.object(smooth, "_KIN_FUSED", True),
        mock.patch.object(smooth, "tm_classes", smooth.tm_classes if tm else lambda m, d: None),
      ):
        dd = mjw.put_data(mjm, mjd, nworld=3)
        dd.xfrc_applied.assign(xfrc)
        for arr in (
          dd.subtree_com,
          dd.cdof,
          dd.crb,
          dd.qfrc_bias,
          dd.geom_xpos,
          dd.site_xpos,
          dd.qM if hasattr(dd, "qM") else dd.M,
        ):
          arr.fill_(wp.inf)
        mjw.forward(m, dd)
        out.append(
          {
            k: getattr(dd, k).numpy()
            for k in (
              "xpos",
              "xquat",
              "subtree_com",
              "cdof",
              "cinert",
              "crb",
              "M",
              "qfrc_bias",
              "qfrc_smooth",
              "qacc_smooth",
              "geom_xpos",
              "site_xpos",
              "actuator_force",
            )
          }
        )
    for k in out[0]:
      np.testing.assert_allclose(out[0][k], out[1][k], rtol=1e-5, atol=1e-5, err_msg=k)


if __name__ == "__main__":
  absltest.main()
