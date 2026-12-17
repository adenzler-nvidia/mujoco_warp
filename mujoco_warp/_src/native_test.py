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

  @parameterized.product(nbox=(7, 32), grow=(False, True))
  def test_large_solve_coupled_trees(self, nbox, grow):
    """Touching trees (a stack of free boxes, 42 and 192 dofs) solve coupled: as the generic solver.

    grow: the factor's shared capacity grown to fit the coupled envelope (else global scratch).
    """
    from mujoco_warp._src import solver_cb  # noqa: PLC0415

    boxes = "".join(
      f'<body pos="{0.05 * (i % 2)} 0 {0.099 + 0.199 * i}"><freejoint/><geom type="box" size=".1 .1 .1"/></body>'
      for i in range(nbox)
    )
    mjm = mujoco.MjModel.from_xml_string(
      f'<mujoco><option jacobian="sparse"/><worldbody><geom type="plane" size="5 5 .1"/>{boxes}</worldbody></mujoco>'
    )
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=2, nconmax=8 * nbox, njmax=24 * nbox)
    self.assertTrue(solver_cb.supported(m, d))
    on = solver_cb._ON, solver_cb._GROW
    out = []
    try:
      solver_cb._ON, solver_cb._GROW = False, grow
      for _ in range(20):  # (the stack settles: every box touches the next)
        mjw.step(m, d)
      state = {k: getattr(d, k).numpy().copy() for k in ("qpos", "qvel", "qacc_warmstart")}
      for cb in (False, True):
        solver_cb._ON = cb
        for k, v in state.items():
          getattr(d, k).assign(v)
        mjw.forward(m, d)
        out.append(d.qacc.numpy().copy())
    finally:
      solver_cb._ON, solver_cb._GROW = on
    self.assertGreater(d.nacon.numpy()[0], 2 * nbox)
    np.testing.assert_allclose(out[1], out[0], rtol=1e-3, atol=1e-3)

  def test_solver_tune(self):
    """Past _TUNE_NV dofs the first eager solve times solver_cb against the generic solve and keeps its pick;
    the timing call leaves solver_cb's result."""
    from unittest import mock  # noqa: PLC0415

    from mujoco_warp._src import solver  # noqa: PLC0415
    from mujoco_warp._src import solver_cb  # noqa: PLC0415

    nbox = 12  # (72 dofs)
    boxes = "".join(
      f'<body pos="{0.05 * (i % 2)} 0 {0.099 + 0.199 * i}"><freejoint/><geom type="box" size=".1 .1 .1"/></body>'
      for i in range(nbox)
    )
    mjm = mujoco.MjModel.from_xml_string(
      f'<mujoco><option jacobian="sparse"/><worldbody><geom type="plane" size="5 5 .1"/>{boxes}</worldbody></mujoco>'
    )
    mjd = mujoco.MjData(mjm)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=4, nconmax=8 * nbox, njmax=24 * nbox)
    if not (solver._FUSED and solver_cb.supported(m, d)):
      self.skipTest("solver_cb off (MJW_FUSED)")
    tune = solver._TUNE
    solver._TUNE = True
    self.addCleanup(setattr, solver, "_TUNE", tune)
    # (the world solvers: sm_120 takes the island solver past 64 dofs, constraint._island_nv)
    from mujoco_warp._src import constraint  # noqa: PLC0415

    patcher = mock.patch.object(constraint, "_ISLAND_NV", "100000")
    patcher.start()
    self.addCleanup(patcher.stop)
    self.assertGreater(m.nv, solver._TUNE_NV)
    for _ in range(10):  # (the stack settles: contacts)
      mjw.step(m, d)
    solver._TUNED.pop(id(m.M_colind), None)
    state = {k: getattr(d, k).numpy().copy() for k in ("qpos", "qvel", "qacc_warmstart")}

    def restore():
      for k, v in state.items():
        getattr(d, k).assign(v)

    mjw.forward(m, d)  # (times both, keeps solver_cb's result)
    tuned = d.qacc.numpy().copy()
    e = solver._TUNED[id(m.M_colind)]
    self.assertIn(e[4], ("cb", "generic"))
    self.assertGreater(e[2], 0.0)
    self.assertGreater(e[3], 0.0)
    calls = []
    orig = solver_cb.solve
    with mock.patch.object(solver_cb, "solve", lambda *a, **k: (calls.append(1), orig(*a, **k))[1]):
      for pick in ("cb", "generic"):
        e[4] = pick
        restore()
        calls.clear()
        mjw.forward(m, d)
        self.assertEqual(bool(calls), pick == "cb")
        self.assertEqual(solver._takes_cb(m, d), pick == "cb")
        if pick == "cb":
          np.testing.assert_allclose(d.qacc.numpy(), tuned, rtol=1e-4, atol=1e-4)  # (solver_cb run twice: 1e-5)

  def test_euler_damping_blocks(self):
    """Euler's implicit damping on a tree's gathered block (the damping added as M is gathered): as MuJoCo C."""
    from mujoco_warp._src import solver_fused  # noqa: PLC0415

    def limb(k, damping):
      return (
        f'<body pos=".3 0 0"><joint type="hinge" axis="0 1 {k % 2}" damping="{damping}"/>'
        '<geom type="capsule" fromto="0 0 0 .3 0 0" size=".05"/>'
      )

    mjm = mujoco.MjModel.from_xml_string(
      '<mujoco><option integrator="Euler" timestep="0.01"/><worldbody><body pos="0 0 1"><freejoint/><geom size=".1"/>'
      + limb(0, 2)
      + limb(1, 3)
      + "</body></body>"
      + limb(1, 1)
      + limb(0, 4)
      + "</body></body></body></worldbody></mujoco>"
    )
    mjd = mujoco.MjData(mjm)
    mjd.qvel[6:] = [2.0, -3.0, 1.0, -1.0]
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=2)
    self.assertTrue(solver_fused.chol_solve_blocks_supported(m, d))
    for _ in range(5):
      mjw.step(m, d)
      mujoco.mj_step(mjm, mjd)
    np.testing.assert_allclose(d.qvel.numpy()[0], mjd.qvel, atol=2e-3)

  def test_equality_rows_captured(self):
    """A model with rows the native solve can't take (an equality) steps in a graph as eagerly, without NaN."""
    xml = """
    <mujoco>
      <option jacobian="sparse"/>
      <worldbody>
        <geom type="plane" size="5 5 .1"/>
        <body name="a" pos="0 0 .3"><freejoint/><geom type="box" size=".1 .1 .1"/></body>
        <body name="b" pos=".3 0 .3"><freejoint/><geom type="box" size=".1 .1 .1"/></body>
      </worldbody>
      <equality><connect body1="a" body2="b" anchor=".15 0 0"/></equality>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    out = []
    for capture in (False, True):
      m = mjw.put_model(mjm)
      d = mjw.put_data(mjm, mjd, nworld=4, nconmax=16, njmax=48)
      if capture and wp.get_device().is_cuda:
        mjw.step(m, d)
        with wp.ScopedCapture() as cp:
          mjw.step(m, d)
        for _ in range(29):
          wp.capture_launch(cp.graph)
      else:
        for _ in range(30):
          mjw.step(m, d)
      out.append(d.qacc.numpy().copy())
    self.assertTrue(np.isfinite(out[0]).all() and np.isfinite(out[1]).all())
    np.testing.assert_allclose(out[1], out[0], rtol=1e-3, atol=1e-3)

  @parameterized.parameters((12, True), (12, False), (125, True))
  def test_kinematics_contact_count(self, nbody, native):
    """Fused kinematics with the native kernel or the Warp one (which zeroes no counters), and a model too large
    for either kernel's static shared memory: contacts as MuJoCo C."""
    from mujoco_warp._src import kin_cn  # noqa: PLC0415

    b = "".join(
      f'<body pos="{(i % 10) * 0.3} {(i // 10) * 0.3} 0.095"><freejoint/><geom type="sphere" size=".1"/></body>'
      for i in range(nbody)
    )
    mjm = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><geom type="plane" size="5 5 .1"/>{b}</worldbody></mujoco>')
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    on = kin_cn._KIN_NATIVE
    try:
      kin_cn._KIN_NATIVE = native
      m = mjw.put_model(mjm)
      d = mjw.put_data(mjm, mjd, nworld=2, nconmax=2 * nbody, njmax=8 * nbody)
      for _ in range(2):
        mjw.forward(m, d)
    finally:
      kin_cn._KIN_NATIVE = on
    self.assertEqual(d.nacon.numpy()[0], 2 * mjd.ncon)

  def test_lean_spatial_tendon(self):
    """Lean mode keeps the outputs a spatial tendon reads (site frames): the same trajectory as without it."""
    from mujoco_warp._src import smooth  # noqa: PLC0415

    xml = """
    <mujoco>
      <worldbody>
        <site name="s0" pos="0 0 .1"/>
        <body name="a" pos="0 0 0">
          <joint type="hinge" axis="0 1 0"/>
          <geom type="capsule" size=".02" fromto="0 0 0 .3 0 0"/>
          <site name="s1" pos=".2 0 .02"/>
          <body pos=".3 0 0">
            <joint type="hinge" axis="0 1 0"/>
            <geom type="capsule" size=".02" fromto="0 0 0 .3 0 0"/>
            <site name="s2" pos=".2 0 .02"/>
          </body>
        </body>
      </worldbody>
      <tendon><spatial name="t"><site site="s0"/><site site="s1"/><site site="s2"/></spatial></tendon>
      <actuator><motor tendon="t" gear="20"/></actuator>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjd = mujoco.MjData(mjm)
    mjd.ctrl[:] = 1.0
    mujoco.mj_forward(mjm, mjd)
    out = []
    on = smooth._LEAN
    try:
      for lean in (False, True):
        smooth._LEAN = lean
        m = mjw.put_model(mjm)
        d = mjw.put_data(mjm, mjd, nworld=2)
        for _ in range(10):
          mjw.step(m, d)
        out.append(d.qpos.numpy().copy())
    finally:
      smooth._LEAN = on
    np.testing.assert_allclose(out[1], out[0], rtol=1e-4, atol=1e-5)

  @parameterized.parameters("dense", "sparse")
  def test_large_solve_elliptic(self, jacobian):
    """Elliptic cones (condim 3, 4 and 6) in solver_cb: the generic solver's qacc and iterations."""
    from mujoco_warp._src import solver_cb  # noqa: PLC0415

    boxes = "".join(
      f'<body pos="{0.3 * i} {0.02 * i} {0.099 + 0.2 * (i % 2)}"><freejoint/>'
      f'<geom type="box" size=".1 .1 .1" condim="{(3, 4, 6)[i % 3]}" friction="1 .02 .01"/></body>'
      for i in range(8)
    )
    mjm = mujoco.MjModel.from_xml_string(
      f'<mujoco><option cone="elliptic" impratio="5" jacobian="{jacobian}"/><worldbody>'
      f'<geom type="plane" size="5 5 .1"/>{boxes}</worldbody></mujoco>'
    )
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=4, nconmax=64, njmax=128)
    d.qvel.assign(np.random.default_rng(0).normal(scale=0.05, size=(4, mjm.nv)).astype(np.float32))
    self.assertTrue(solver_cb.supported(m, d))
    on = solver_cb._ON
    out = []
    try:
      solver_cb._ON = False
      for _ in range(10):
        mjw.step(m, d)
      state = {k: getattr(d, k).numpy().copy() for k in ("qpos", "qvel", "qacc_warmstart")}
      for cb in (False, True):
        solver_cb._ON = cb
        for k, v in state.items():
          getattr(d, k).assign(v)
        mjw.forward(m, d)
        out.append((d.qacc.numpy().copy(), d.solver_niter.numpy().copy()))
    finally:
      solver_cb._ON = on
    self.assertGreater(d.nefc.numpy().min(), 10)
    np.testing.assert_allclose(out[1][0], out[0][0], rtol=1e-3, atol=1e-3)
    np.testing.assert_array_equal(out[1][1], out[0][1])

  @parameterized.parameters((64, "sparse"), (4, "sparse"), (4, "dense"))
  def test_native_solve_elliptic(self, ncs, jacobian):
    """Elliptic cones in the native solve (its fallback worlds, ncs=4, with lean contact rows): the generic qacc."""
    from mujoco_warp._src import smooth  # noqa: PLC0415
    from mujoco_warp._src import solver_ce  # noqa: PLC0415

    boxes = "".join(
      f'<body pos="{0.3 * i} {0.02 * i} {0.099 + 0.2 * (i % 2)}"><freejoint/><geom type="box" size=".1 .1 .1"/></body>'
      for i in range(5)
    )
    mjm = mujoco.MjModel.from_xml_string(
      f'<mujoco><option cone="elliptic" impratio="5" jacobian="{jacobian}"/><worldbody>'
      f'<geom type="plane" size="5 5 .1"/>{boxes}</worldbody></mujoco>'
    )
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=4, nconmax=64, njmax=128)
    d.qvel.assign(np.random.default_rng(0).normal(scale=0.05, size=(4, mjm.nv)).astype(np.float32))
    if not solver_ce.supported(m, d):
      self.skipTest("native solve off")
    on, n0, lean, lb = solver_ce._ON, solver_ce.NCS, smooth._LEAN, solver_ce._LIST_BLOCKS
    out = []
    try:
      solver_ce._ON = False
      for _ in range(10):
        mjw.step(m, d)
      state = {k: getattr(d, k).numpy().copy() for k in ("qpos", "qvel", "qacc_warmstart")}
      solver_ce.NCS = ncs
      smooth._LEAN = ncs < 64  # (the fallback reads the contact rows solver_ce fills)
      solver_ce._LIST_BLOCKS = 0  # (one block strides over the fallback worlds)
      for ce in (False, True):
        solver_ce._ON = ce
        for k, v in state.items():
          getattr(d, k).assign(v)
        mjw.forward(m, d)
        out.append((d.qacc.numpy().copy(), d.solver_niter.numpy().copy()))
    finally:
      solver_ce._ON, solver_ce.NCS, smooth._LEAN, solver_ce._LIST_BLOCKS = on, n0, lean, lb
    self.assertGreater(d.nefc.numpy().min(), 10)
    np.testing.assert_allclose(out[1][0], out[0][0], rtol=1e-3, atol=1e-3)
    np.testing.assert_array_equal(out[1][1], out[0][1])

  @parameterized.parameters(
    ("pyramidal", "sparse", (3, 4, 6), 5, 0),
    ("pyramidal", "dense", (1, 3), 5, 0),
    ("elliptic", "sparse", (3, 4, 6), 5, 0),
    ("elliptic", "dense", (3, 6), 5, 0),
    ("pyramidal", "sparse", (3,), 9, 2),
    ("elliptic", "sparse", (3, 4), 9, 2),
  )
  def test_native_solve_rows(self, cone, jacobian, condims, nbox, extra):
    """Equality, tendon, ball-limit, friction rows, condim 1-6, 64 dofs: the native solve's qacc."""
    from mujoco_warp._src import solver_ce  # noqa: PLC0415

    boxes = "".join(
      f'<body pos="{0.3 * i} {0.02 * i} {0.099 + 0.2 * (i % 2)}"><freejoint/>'
      f'<geom type="box" size=".1 .1 .1" condim="{condims[i % len(condims)]}" friction="1 .02 .01"/></body>'
      for i in range(nbox)
    )
    hinges = "".join(
      f'<body pos="2 {0.3 * k} .5"><joint axis="0 1 0"/><geom type="sphere" size=".05" contype="0" conaffinity="0"/></body>'
      for k in range(extra)
    )
    cap = 'type="capsule" size=".03" fromto="0 0 0 .2 0 0"'
    mjm = mujoco.MjModel.from_xml_string(f"""<mujoco><option cone="{cone}" impratio="2" jacobian="{jacobian}"/>
      <worldbody><geom type="plane" size="5 5 .1"/>{boxes}{hinges}
        <body name="a" pos="0 -1 .5"><joint type="ball" range="0 20" limited="true"/><geom {cap}/>
          <body name="b" pos=".2 0 0"><joint name="j1" axis="0 1 0" range="-10 10" frictionloss=".2"/><geom {cap}/>
            <body name="c" pos=".2 0 0"><joint name="j2" axis="0 1 0"/><geom {cap}/></body></body></body>
        <body name="e" pos="1 -1 .5"><joint name="j3" axis="0 1 0"/><joint name="j4" axis="1 0 0"/><geom type="sphere" size=".05"/>
          <body name="f" pos=".2 0 0"><joint axis="0 1 0"/><geom type="sphere" size=".05"/></body></body>
      </worldbody>
      <tendon><fixed limited="true" range="-.1 .1" frictionloss=".1"><joint joint="j1" coef="1"/><joint joint="j2" coef="-.5"/></fixed></tendon>
      <equality><connect body1="c" body2="e" anchor=".2 0 0"/><joint joint1="j4" joint2="j3" polycoef="0 .5 0 0 0"/><weld body1="f" body2="b"/></equality>
    </mujoco>""")
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=8, nconmax=96, njmax=128)
    rng = np.random.default_rng(0)
    d.qvel.assign(rng.normal(scale=0.3, size=(8, mjm.nv)).astype(np.float32))
    # (the world solve: sm_120 takes the island solver past 32 dofs of small trees, constraint._island_nv)
    from unittest import mock  # noqa: PLC0415

    from mujoco_warp._src import constraint  # noqa: PLC0415

    patcher = mock.patch.object(constraint, "_ISLAND_NV", "100000")
    patcher.start()
    self.addCleanup(patcher.stop)
    ell_nv = solver_ce._ELL_NV_MAX
    solver_ce._ELL_NV_MAX = 64  # (the native solve's elliptic path past 40 dofs too)
    if not solver_ce.preferred(m, d):
      solver_ce._ELL_NV_MAX = ell_nv
      self.skipTest("native solve off")
    on = solver_ce._ON
    out = []
    try:
      solver_ce._ON = False
      for _ in range(20):
        mjw.step(m, d)
      qvel = d.qvel.numpy()
      qvel[:, : 6 * nbox] += rng.normal(scale=1.0, size=(8, 6 * nbox))  # (the boxes slide: cone zones)
      d.qvel.assign(qvel)
      state = {k: getattr(d, k).numpy().copy() for k in ("qpos", "qvel", "qacc_warmstart")}
      for ce in (False, True):
        solver_ce._ON = ce
        for k, v in state.items():
          getattr(d, k).assign(v)
        mjw.forward(m, d)
        out.append((d.qacc.numpy().copy(), d.solver_niter.numpy().copy()))
      fallback = solver_ce._BUF[id(d.qacc)][5].numpy()
    finally:
      solver_ce._ON, solver_ce._ELL_NV_MAX = on, ell_nv
    self.assertEqual(fallback.sum(), 0)
    self.assertGreater(d.ne.numpy().min(), 0)
    np.testing.assert_allclose(out[1][0], out[0][0], rtol=1e-3, atol=1e-3)
    np.testing.assert_array_equal(out[1][1], out[0][1])

  @parameterized.parameters((4, True), (40, False))
  def test_cb_envelope_gate(self, nlimb, ok):
    """solver_cb's envelope factor only where M's envelope stays near its tree sparsity (a torso with many limbs
    fills it)."""
    limb = '<body><joint axis="1 0 0"/><geom size=".05"/><body><joint axis="1 0 0"/><geom size=".05"/></body></body>'
    mjm = mujoco.MjModel.from_xml_string(
      f"<mujoco><worldbody><body><freejoint/><geom size='.1'/>{limb * nlimb}</body></worldbody></mujoco>"
    )
    self.assertEqual(mjw.put_model(mjm)._cb_env_ok, ok)

  @parameterized.parameters(
    (25, 232, 'type="capsule" fromto="0 0 0 .1 0 0"'),
    (36, 232, 'type="sphere" pos=".05 0 0"'),  # (one contact a link)
  )
  def test_rows_past_native(self, n, njmax, geom):
    """A step with more rows than the native solve holds (its fallback: solve_fused, njmax off a multiple of 32;
    past 40 dofs solver_cb, reading the record contacts' efc.J): MuJoCo's."""
    body, close = "", ""
    for i in range(n):
      j = "<freejoint/>" if i == 0 else f'<joint type="hinge" axis="{"0 0 1" if i % 2 else "0 1 0"}"/>'
      body += f'<body pos="{"0 0 .019" if i == 0 else ".1 0 0"}">{j}<geom {geom} size=".02"/>'
      close += "</body>"
    mjm = mujoco.MjModel.from_xml_string(
      f'<mujoco><option timestep="0.002"/><worldbody><geom type="plane" size="5 5 .1"/>{body}{close}</worldbody></mujoco>'
    )
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    self.assertGreater(mjd.nefc, 128)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=2, nconmax=2 * n + 8, njmax=njmax)
    mjw.step(m, d)
    mujoco.mj_step(mjm, mjd)
    np.testing.assert_allclose(d.qvel.numpy()[0], mjd.qvel, atol=1e-3)

  @parameterized.parameters(("pyramidal", 6), ("elliptic", 6), ("pyramidal", 8))
  def test_native_solve_steps(self, cone, nbox):
    """Steps through the native solve (records written by the contact rows, counts zeroed each step): the
    generic solver's trajectory."""
    from mujoco_warp._src import solver_ce  # noqa: PLC0415

    # (three geoms a body: past 128 listed pairs, the per-world broadphase that zeroes the row counts)
    geoms = '<geom type="box" size=".1 .1 .1"/><geom type="sphere" size=".06" pos="0 0 .1"/><geom type="sphere" size=".06" pos="0 0 -.1"/>'
    boxes = "".join(f'<body pos="{0.3 * i} 0 {0.2 + 0.3 * (i % 2)}"><freejoint/>{geoms}</body>' for i in range(nbox))
    arm = (
      '<body pos="0 -1 .3"><joint name="a" axis="0 1 0" range="-.2 .2"/><geom type="capsule" size=".03" fromto="0 0 0 .2 0 0"/>'
      '<body pos=".2 0 0"><joint name="b" axis="0 1 0" range="-.3 .3"/><geom type="capsule" size=".03" fromto="0 0 0 .2 0 0"/>'
      "</body></body>"
    )
    mjm = mujoco.MjModel.from_xml_string(
      f'<mujoco><option cone="{cone}" jacobian="sparse"/><worldbody><geom type="plane" size="5 5 .1"/>{boxes}{arm}'
      '</worldbody><equality><joint joint1="a" joint2="b" polycoef="0 .5 0 0 0"/></equality></mujoco>'
    )
    mjd = mujoco.MjData(mjm)
    mjd.qvel[-2:] = 3.0
    mujoco.mj_forward(mjm, mjd)
    out = []
    on = solver_ce._ON
    try:
      for ce in (False, True):
        solver_ce._ON = ce
        m = mjw.put_model(mjm)
        d = mjw.put_data(mjm, mjd, nworld=4, nconmax=96, njmax=192)
        if ce and not solver_ce.preferred(m, d):
          self.skipTest("native solve off")
        for _ in range(30):
          mjw.step(m, d)
        out.append(d.qpos.numpy().copy())
    finally:
      solver_ce._ON = on
    np.testing.assert_allclose(out[1], out[0], atol=1e-4)

  def test_implicitfast_past_warp_rows(self):
    """implicitfast's native kernel past 40 dofs (tail rows a lane each): the generic integrator's trajectory."""
    from mujoco_warp._src import forward  # noqa: PLC0415

    n = 42  # (a free body and 42 hinges: 48 dofs)
    chain = (
      "".join(
        f'<body pos="0 0 -.05"><joint name="j{i}" axis="{"1 0 0" if i % 2 else "0 1 0"}" damping=".05" range="-.3 .3"/>'
        '<geom type="capsule" size=".01 .02" mass=".05"/>'
        for i in range(n)
      )
      + "</body>" * n
    )
    acts = "".join(f'<position joint="j{i}" kp="2" kv=".1"/>' for i in range(0, n, 3))
    mjm = mujoco.MjModel.from_xml_string(
      '<mujoco><option integrator="implicitfast" timestep=".004"/><worldbody><geom type="plane" size="5 5 .1"/>'
      f'<body pos="0 0 2.3"><freejoint/><geom type="box" size=".1 .1 .1"/>{chain}</body></worldbody>'
      f"<actuator>{acts}</actuator></mujoco>"
    )
    self.assertEqual(mjm.nv, 48)
    mjd = mujoco.MjData(mjm)
    mjd.ctrl[:] = np.linspace(-0.2, 0.2, mjm.nu)
    mjd.qvel[6:] = np.sin(np.arange(n))
    out = []
    on = forward._IMPL_FUSED, forward._WARP_CHOL
    try:
      for fused in (False, True):
        forward._IMPL_FUSED = fused
        m = mjw.put_model(mjm)
        d = mjw.put_data(mjm, mjd, nworld=2, nconmax=32, njmax=128)
        self.assertEqual(forward.implicitfast_fused_supported(m, d), fused)
        for _ in range(20):
          mjw.step(m, d)
        out.append(d.qvel.numpy().copy())
    finally:
      forward._IMPL_FUSED, forward._WARP_CHOL = on
    # (the chain's M has condition ~2e6: float32 factor orders differ by ~1e-3 after 20 steps)
    np.testing.assert_allclose(out[1], out[0], rtol=1e-3, atol=3e-3)

  @parameterized.parameters(False, True)
  def test_native_solve_wide_tree(self, weld):
    """Past 40 dofs (a lane per tail row, M in its sparse order) the record solve, its fallback worlds (here: an
    inactive weld activated in half of them) on solver_cb: the generic solver's trajectory."""
    from mujoco_warp._src import constraint  # noqa: PLC0415
    from mujoco_warp._src import smooth  # noqa: PLC0415
    from mujoco_warp._src import solver  # noqa: PLC0415
    from mujoco_warp._src import solver_c  # noqa: PLC0415
    from mujoco_warp._src import solver_cn  # noqa: PLC0415

    def limb(k, n):
      if n == 0:
        return '<geom type="sphere" size=".04"/>'
      axis = "1 0 0" if (k + n) % 2 else "0 1 0"
      return (
        f'<body pos="0 0 -.06"><joint axis="{axis}" range="-.5 .5" damping=".1"/>'
        f'<geom type="capsule" size=".02 .03"/>{limb(k, n - 1)}</body>'
      )

    limbs = "".join(f'<body pos="{0.12 * (k % 3) - 0.12} {0.1 * (k // 3) - 0.05} 0">{limb(k, 7)}</body>' for k in range(6))
    eq = '<equality><weld body1="torso" active="false"/></equality>' if weld else ""
    mjm = mujoco.MjModel.from_xml_string(
      '<mujoco><option jacobian="sparse"/><worldbody><geom type="plane" size="5 5 .1"/>'
      f'<body name="torso" pos="0 0 .5"><freejoint/><geom type="box" size=".2 .1 .05"/>{limbs}</body></worldbody>'
      f"{eq}</mujoco>"
    )
    self.assertEqual(mjm.nv, 48)
    mjd = mujoco.MjData(mjm)
    mjd.qvel[6:] = np.sin(np.arange(42))
    nworld = 4
    out = []
    fused = solver._FUSED
    if not (fused and constraint._CONTACT_FUSED and smooth._LEAN):  # (the record solve reads lean records)
      self.skipTest("the fused paths are off (MJW_FUSED, MJW_CONTACT_FUSED, MJW_LEAN)")
    try:
      for on in (False, True):
        solver._FUSED = on
        m = mjw.put_model(mjm)
        d = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=32, njmax=128)
        active = np.array([[weld and w % 2 == 0] for w in range(nworld)])
        if on:
          self.assertTrue(solver_c.records_safe(m))
          self.assertIsNotNone(m._msp)
          self.assertGreater(m.nv, solver_cn._SPARSEM_NV)
          # (captured with the welds inactive: the fallback's conditional body is recorded without having run, and
          # may neither allocate nor read the host)
          with wp.ScopedCapture() as cap:
            mjw.step(m, d)
          if weld:
            d.eq_active.assign(active)
          for _ in range(60):
            wp.capture_launch(cap.graph)
          fallback = solver_c._FALLBACK[id(d.qacc)][2].numpy()[0]
        else:
          if weld:
            d.eq_active.assign(active)
          for _ in range(60):
            mjw.step(m, d)
        out.append(d.qvel.numpy().copy())
    finally:
      solver._FUSED = fused
    self.assertGreater(d.nacon.numpy()[0], 0)
    self.assertEqual(fallback > 0, weld)
    np.testing.assert_allclose(out[1], out[0], atol=2e-3)

  @parameterized.parameters(("pyramidal", 8), ("elliptic", 8), ("pyramidal", 4))
  def test_blown_up_world_stops(self, cone, nbox):
    """A world whose state blew up (non-finite line search) stops at once instead of iterating to the limit."""
    boxes = "".join(f'<body pos="{0.3 * i} 0 .099"><freejoint/><geom type="box" size=".1 .1 .1"/></body>' for i in range(nbox))
    mjm = mujoco.MjModel.from_xml_string(
      f'<mujoco><option cone="{cone}" jacobian="sparse"/><worldbody><geom type="plane" size="5 5 .1"/>{boxes}'
      "</worldbody></mujoco>"
    )
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=2, nconmax=64, njmax=128)
    qvel = np.zeros((2, mjm.nv), np.float32)
    qvel[1] = 3.0e18
    d.qvel.assign(qvel)
    mjw.forward(m, d)
    self.assertLess(d.solver_niter.numpy()[1], mjm.opt.iterations)

  def test_broadphase_many_pairs(self):
    """The per-world broadphase for many pairs (planes, spheres, boxes, capsules, a margin): main's contacts."""
    from mujoco_warp._src import collision_driver  # noqa: PLC0415

    kinds = ('type="sphere" size=".05"', 'type="box" size=".04 .05 .06"', 'type="capsule" size=".03 .05"')
    bodies = "".join(
      f'<body pos="{0.09 * (i % 10)} {0.09 * (i // 10 % 10)} {0.06 + 0.1 * (i // 100)}" euler="{7 * i} {11 * i} 0">'
      f'<freejoint/><geom {kinds[i % 3]} margin="{0.01 * (i % 2)}"/></body>'
      for i in range(110)
    )
    mjm = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><geom type="plane" size="5 5 .1"/>{bodies}</worldbody></mujoco>')
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    self.assertGreater(m.nxn_geom_pair_filtered.shape[0], collision_driver._BP_SAPW_MINPAIR)
    out = []
    on = collision_driver._BP_SAPW
    try:
      for sapw in (False, True):
        collision_driver._BP_SAPW = sapw
        d = mjw.put_data(mjm, mjd, nworld=3, nconmax=512, njmax=2048)
        self.assertEqual(collision_driver.sap_world_supported(m, d), sapw)
        mjw.forward(m, d)
        n = d.nacon.numpy()[0]
        g, w, dist = d.contact.geom.numpy()[:n], d.contact.worldid.numpy()[:n], d.contact.dist.numpy()[:n]
        out.append(sorted((int(a), int(b), int(c), round(float(e), 5)) for (a, b), c, e in zip(g, w, dist)))
    finally:
      collision_driver._BP_SAPW = on
    self.assertGreater(len(out[0]), 100)
    self.assertEqual(out[1], out[0])

  def test_broadphase_world(self):
    """The per-world nxn broadphase (a warp per world, without the fused narrowphase): main's contacts."""
    from mujoco_warp._src import collision_driver  # noqa: PLC0415

    bodies = "".join(
      f'<body pos="{0.09 * (i % 5)} {0.09 * (i // 5)} .06"><freejoint/><geom type="sphere" size=".05"/></body>'
      for i in range(20)
    )
    mjm = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><geom type="plane" size="5 5 .1"/>{bodies}</worldbody></mujoco>')
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    nworld = wp.get_device().sm_count
    out = []
    on = collision_driver._BP_WORLD, collision_driver._BP_FUSED
    try:
      collision_driver._BP_FUSED = False
      for world in (False, True):
        collision_driver._BP_WORLD = world
        d = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=64, njmax=256)
        self.assertEqual(collision_driver.nxn_broadphase_world_supported(m, d, False), world)
        mjw.forward(m, d)
        n = d.nacon.numpy()[0]
        g, w, dist = d.contact.geom.numpy()[:n], d.contact.worldid.numpy()[:n], d.contact.dist.numpy()[:n]
        out.append(sorted((int(a), int(b), int(c), round(float(e), 5)) for (a, b), c, e in zip(g, w, dist)))
    finally:
      collision_driver._BP_WORLD, collision_driver._BP_FUSED = on
    self.assertGreater(len(out[0]), 20 * nworld)
    self.assertEqual(out[1], out[0])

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
