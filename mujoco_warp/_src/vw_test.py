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
"""Tests for the virtual worlds experiment (vw.py)."""

from unittest import mock

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp._src import constraint
from mujoco_warp._src import island
from mujoco_warp._src import kin_cn
from mujoco_warp._src import smooth
from mujoco_warp._src import vw

_ARM = """
<body pos="{x} 0 .045">
  <freejoint/>
  <geom type="capsule" fromto="0 0 0 .2 0 0" size=".05" friction=".8"/>
  <body pos=".2 0 0">
    <joint type="hinge" axis="0 1 0" range="-.3 .3" damping=".2"/>
    <geom type="capsule" fromto="0 0 0 .2 0 0" size=".04"/>
    <body pos=".2 0 0">
      <joint type="hinge" axis="0 0 1" range="-.2 .2"/>
      <geom type="box" size=".05 .05 .05"/>
    </body>
  </body>
</body>
"""


def _xml(xs) -> str:
  arms = "".join(_ARM.format(x=x) for x in (xs if isinstance(xs, tuple) else (0.0, xs, 2 * xs)))
  opt = '<option tolerance="1e-12"/>'  # (both paths to convergence: float32 stops early at different iterates)
  return f'<mujoco>{opt}<worldbody><geom type="plane" size="5 5 .1"/>{arms}</worldbody></mujoco>'


class VWTest(parameterized.TestCase):
  def setUp(self):
    super().setUp()
    vw.install()
    # (collision after the kinematics: the tree-mode kinematics, writing the limit rows)
    self.enter_context(mock.patch.object(smooth, "_SPLIT_COL", 0))

  def tearDown(self):
    vw.uninstall()
    super().tearDown()

  # apart: the virtual-world lane; touching: the island lane for the touching trees
  @parameterized.product(
    case=(((0.0, 1.5, 3.0), (0, 0, 0)), ((0.0, 0.3, 2.0), (1, 1, 0)), ((0.0, 0.3, 0.6), (1, 1, 1))), islands=(False, True)
  )
  def test_matches_island_path(self, case, islands):
    if not wp.get_device().is_cuda:
      self.skipTest("CUDA only")
    gap, coupled = case
    if islands:  # (the island solver, in island order, also for this small model)
      self.enter_context(mock.patch.object(island, "MIN_NV", 0))
      self.enter_context(mock.patch.object(constraint, "_ISLANDS", True))
    mjm = mujoco.MjModel.from_xml_string(_xml(gap))
    self.assertTrue(vw.eligible(mjm))
    mjd = mujoco.MjData(mjm)
    mjd.qvel[:] = np.random.default_rng(0).normal(0.0, 0.5, mjm.nv)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=4, nconmax=64, njmax=96)
    for _ in range(5):
      mjw.step(m, d)
    qpos = d.qpos.numpy()
    for j in np.nonzero(mjm.jnt_limited)[0]:  # (past their limits: limit rows in every tree)
      qpos[:, mjm.jnt_qposadr[j]] = mjm.jnt_range[j, 1] + 0.02
    wp.copy(d.qpos, wp.array(qpos, dtype=float))
    mjw.forward(m, d)
    qacc = d.qacc.numpy().copy()
    nefc = d.nefc.numpy().copy()

    vw.register(m, mjm)
    for _ in range(2):  # (the second forward: the kinematics writes the virtual worlds' rows)
      mjw.forward(m, d)
    _, d_v, lanes = vw._get(m, d)
    np.testing.assert_array_equal(lanes.coupled.numpy().reshape(4, 3)[0], coupled)
    if any(coupled) and not all(coupled):  # (the island lane: the coupled trees' rows only, no island for others)
      self.assertTrue(np.all(d.nefc.numpy() < nefc))
      if islands and d.island_order:  # (models the island solver takes: sparse)
        self.assertTrue(np.all(d.tree_island.numpy()[:, np.array(coupled) == 0] == -1))
        self.assertTrue(np.all(d.tree_island.numpy()[:, np.array(coupled) == 1] >= 0))
    if not any(coupled):  # (limit and contact rows in every virtual world)
      self.assertGreater(d_v.nl.numpy().sum(), 0)
      self.assertTrue(np.all(d_v.nefc.numpy() > d_v.nl.numpy()))
      if smooth.tm_classes(m, d) and kin_cn.frc_supported(m, d):
        self.assertTrue(getattr(d_v, "_kin_rows_done", 0) & 2)  # (by the tree-mode kinematics)
    np.testing.assert_allclose(d.qacc.numpy(), qacc, rtol=1e-3, atol=1e-3 * np.abs(qacc).max())

  def test_step_matches_island_path(self):
    if not wp.get_device().is_cuda:
      self.skipTest("CUDA only")
    mjm = mujoco.MjModel.from_xml_string(_xml(1.5))
    mjd = mujoco.MjData(mjm)
    mjd.qvel[:] = np.random.default_rng(1).normal(0.0, 0.5, mjm.nv)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=4, nconmax=64, njmax=96)
    for _ in range(5):
      mjw.step(m, d)
    state = [wp.clone(a) for a in (d.qpos, d.qvel, d.qacc_warmstart, d.time)]

    def steps(n):
      for a, b in zip((d.qpos, d.qvel, d.qacc_warmstart, d.time), state):
        wp.copy(a, b)
      for _ in range(n):
        mjw.step(m, d)
      return d.qvel.numpy().copy()

    qvel = steps(3)
    vw.register(m, mjm)
    self.enter_context(mock.patch.object(vw, "_EPRE", True))
    np.testing.assert_allclose(steps(3), qvel, rtol=1e-3, atol=1e-4 * np.abs(qvel).max())

  def test_not_eligible(self):
    mjm = mujoco.MjModel.from_xml_string(_xml(1.5).replace('range="-.2 .2"', 'range="-.2 .21"', 1))
    self.assertFalse(vw.eligible(mjm))


if __name__ == "__main__":
  absltest.main()
