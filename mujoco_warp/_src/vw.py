# Copyright 2025 The Newton Developers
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

"""Experiment: virtual worlds (VW), the constraint and solve phase of identical, uncoupled trees per tree.

A model whose trees are identical copies runs its rows and Newton solve as nworld * ntree worlds of one tree (the
single-robot fused kernels), its islands being its trees. See ~/agent-exp/sol-all/VW_DESIGN.md.
"""

import mujoco
import numpy as np


def _set(obj, name, value):
  try:
    setattr(obj, name, value)
  except (AttributeError, TypeError, ValueError):
    pass


def tree_mjmodel(mjm: mujoco.MjModel, tree: int = 0) -> mujoco.MjModel:
  """A model of the world body's geoms and one tree of mjm (primitive geoms only), as compiled values."""
  spec = mujoco.MjSpec()
  # options
  for name in dir(mjm.opt):
    if name.startswith("_"):
      continue
    v = getattr(mjm.opt, name)
    if callable(v):
      continue
    _set(spec.option, name, v)
  spec.option.jacobian = mujoco.mjtJacobian.mjJAC_AUTO  # (the tree's own size picks it)
  spec.compiler.autolimits = False
  spec.compiler.degree = False  # (compiled values: radians)
  spec.compiler.balanceinertia = False
  spec.compiler.boundmass = 0.0
  spec.compiler.boundinertia = 0.0
  spec.compiler.settotalmass = -1.0

  def add_geom(parent, g):
    if mjm.geom_type[g] in (mujoco.mjtGeom.mjGEOM_MESH, mujoco.mjtGeom.mjGEOM_HFIELD, mujoco.mjtGeom.mjGEOM_SDF):
      raise NotImplementedError("vw.tree_mjmodel: primitive geoms only")
    sg = parent.add_geom()
    sg.type = mujoco.mjtGeom(mjm.geom_type[g])
    sg.size = mjm.geom_size[g].copy()
    sg.pos = mjm.geom_pos[g].copy()
    sg.quat = mjm.geom_quat[g].copy()
    sg.friction = mjm.geom_friction[g].copy()
    sg.condim = int(mjm.geom_condim[g])
    sg.solref = mjm.geom_solref[g].copy()
    sg.solimp = mjm.geom_solimp[g].copy()
    _set(sg, "solmix", float(getattr(mjm, "geom_solmix", np.full(mjm.ngeom, 1.0))[g]))
    sg.margin = float(mjm.geom_margin[g])
    sg.gap = float(mjm.geom_gap[g])
    sg.priority = int(mjm.geom_priority[g])
    sg.contype = int(mjm.geom_contype[g])
    sg.conaffinity = int(mjm.geom_conaffinity[g])
    sg.group = int(mjm.geom_group[g])
    sg.mass = 0.0  # (the body's inertial is explicit)
    sg.density = 0.0
    return sg

  for g in np.nonzero(mjm.geom_bodyid == 0)[0]:
    add_geom(spec.worldbody, g)

  bodies = [b for b in range(1, mjm.nbody) if mjm.body_treeid[b] == tree]
  made = {0: spec.worldbody}
  for b in bodies:
    parent = made[int(mjm.body_parentid[b])]
    sb = parent.add_body()
    sb.pos = mjm.body_pos[b].copy()
    sb.quat = mjm.body_quat[b].copy()
    sb.mass = float(mjm.body_mass[b])
    sb.ipos = mjm.body_ipos[b].copy()
    sb.iquat = mjm.body_iquat[b].copy()
    sb.inertia = mjm.body_inertia[b].copy()
    sb.explicitinertial = True
    sb.gravcomp = float(mjm.body_gravcomp[b])
    made[b] = sb
    for j in range(mjm.body_jntadr[b], mjm.body_jntadr[b] + mjm.body_jntnum[b]):
      jt = mujoco.mjtJoint(mjm.jnt_type[j])
      sj = sb.add_freejoint() if jt == mujoco.mjtJoint.mjJNT_FREE else sb.add_joint()
      if jt != mujoco.mjtJoint.mjJNT_FREE:
        sj.type = jt
        sj.axis = mjm.jnt_axis[j].copy()
        sj.pos = mjm.jnt_pos[j].copy()
        sj.range = mjm.jnt_range[j].copy()
        sj.limited = mujoco.mjtLimited.mjLIMITED_TRUE if mjm.jnt_limited[j] else mujoco.mjtLimited.mjLIMITED_FALSE
        qa = mjm.jnt_qposadr[j]
        sj.ref = float(mjm.qpos0[qa])
        sj.springref = float(mjm.qpos_spring[qa])
      sj.stiffness = np.array([mjm.jnt_stiffness[j], *mjm.jnt_stiffnesspoly[j]])
      sj.margin = float(mjm.jnt_margin[j])
      sj.solref_limit = mjm.jnt_solref[j].copy()
      sj.solimp_limit = mjm.jnt_solimp[j].copy()
      da = mjm.jnt_dofadr[j]
      sj.damping = np.array([mjm.dof_damping[da], *mjm.dof_dampingpoly[da]])
      sj.armature = float(mjm.dof_armature[da])
      sj.frictionloss = float(mjm.dof_frictionloss[da])
      sj.solref_friction = mjm.dof_solref[da].copy()
      sj.solimp_friction = mjm.dof_solimp[da].copy()
    for g in range(mjm.body_geomadr[b], mjm.body_geomadr[b] + mjm.body_geomnum[b]):
      add_geom(sb, g)
  return spec.compile()


# --- warp side -------------------------------------------------------------------------------------------------------

import dataclasses  # noqa: E402

import warp as wp  # noqa: E402

from mujoco_warp._src import types  # noqa: E402


def eligible(mjm: mujoco.MjModel) -> bool:
  """Identical trees (dofs, qpos, bodies, geoms contiguous per tree, equal counts), one tree per world body child,
  primitive geoms, no equality, tendon or flex rows."""
  nt = mjm.ntree
  if nt < 2 or mjm.neq or mjm.ntendon or mjm.nflex or mjm.npair or mjm.nexclude:
    return False
  if np.any(np.isin(mjm.geom_type, (mujoco.mjtGeom.mjGEOM_MESH, mujoco.mjtGeom.mjGEOM_HFIELD, mujoco.mjtGeom.mjGEOM_SDF))):
    return False
  if mjm.nv % nt or mjm.nq % nt or (mjm.nbody - 1) % nt:
    return False
  nvt, nbt = mjm.nv // nt, (mjm.nbody - 1) // nt
  if not np.array_equal(mjm.dof_treeid, np.repeat(np.arange(nt), nvt)):
    return False
  if not np.array_equal(mjm.body_treeid[1:], np.repeat(np.arange(nt), nbt)):
    return False
  # (identical structure: the trees' tables equal tree 0's with offsets)
  t0 = slice(0, nvt)
  for t in range(1, nt):
    s = slice(t * nvt, (t + 1) * nvt)
    if not (
      np.array_equal(mjm.dof_parentid[s] - np.where(mjm.dof_parentid[s] >= 0, t * nvt, 0), mjm.dof_parentid[t0])
      and np.allclose(mjm.dof_armature[s], mjm.dof_armature[t0])
      and np.allclose(mjm.dof_damping[s], mjm.dof_damping[t0])
    ):
      return False
  ngw = int(np.sum(mjm.geom_bodyid == 0))
  if (mjm.ngeom - ngw) % nt or np.any(np.nonzero(mjm.geom_bodyid == 0)[0] >= ngw):
    return False
  return True


@dataclasses.dataclass
class VW:
  """A model's virtual worlds: its tree model and the geom map (world geom -> local geom, its tree)."""

  ntree: int
  mjm_v: mujoco.MjModel
  m_v: types.Model
  geom_local: wp.array  # (ngeom,) local geom id
  geom_tree: wp.array  # (ngeom,) tree, -1 for the world body's geoms
  nbt: int  # bodies per tree


def build(mjm: mujoco.MjModel) -> VW:
  from mujoco_warp._src import io  # noqa: PLC0415

  nt = mjm.ntree
  mjm_v = tree_mjmodel(mjm, 0)
  m_v = io.put_model(mjm_v)
  ngw = int(np.sum(mjm.geom_bodyid == 0))
  ngt = (mjm.ngeom - ngw) // nt
  gl = np.arange(mjm.ngeom, dtype=np.int32)
  gt = np.full(mjm.ngeom, -1, np.int32)
  for g in range(ngw, mjm.ngeom):
    gt[g] = mjm.body_treeid[mjm.geom_bodyid[g]]
    gl[g] = ngw + (g - ngw) % ngt
  return VW(nt, mjm_v, m_v, wp.array(gl, dtype=int), wp.array(gt, dtype=int), (mjm.nbody - 1) // nt)


def _view(a: wp.array, nt: int) -> wp.array:
  """a (nworld, n, ...) as (nworld * nt, n / nt, ...), contiguous."""
  shape = (a.shape[0] * nt, a.shape[1] // nt) + tuple(a.shape[2:])
  return a.reshape(shape)


def data(vw: VW, d: types.Data) -> types.Data:
  """The virtual worlds' Data: views of d's per-DOF, M and qpos arrays; its own rows, contacts and counters."""
  from mujoco_warp._src import io  # noqa: PLC0415

  nt = vw.ntree
  d_v = io.put_data(
    vw.mjm_v, mujoco.MjData(vw.mjm_v), nworld=d.nworld * nt, nconmax=-(-d.naconmax // (d.nworld * nt)), njmax=d.njmax // nt
  )
  views = {}
  for name in ("qpos", "qvel", "qacc", "qacc_warmstart", "qacc_smooth", "qfrc_smooth", "qfrc_constraint", "M", "cdof"):
    views[name] = _view(getattr(d, name), nt)
  d_v = dataclasses.replace(d_v, **views)
  d_v.efc = dataclasses.replace(d_v.efc, Ma=_view(d.efc.Ma, nt))
  return d_v


@wp.kernel
def _remap_contacts(
  # In:
  nt: int,
  nbt: int,
  geom_local: wp.array[int],
  geom_tree: wp.array[int],
  nacon_in: wp.array[int],
  dist_in: wp.array[float],
  pos_in: wp.array[wp.vec3],
  frame_in: wp.array[wp.mat33],
  includemargin_in: wp.array[float],
  friction_in: wp.array[types.vec5],
  solref_in: wp.array[wp.vec2],
  solreffriction_in: wp.array[wp.vec2],
  solimp_in: wp.array[types.vec5],
  dim_in: wp.array[int],
  geom_in: wp.array[wp.vec2i],
  worldid_in: wp.array[int],
  type_in: wp.array[int],
  # Out:
  nacon_out: wp.array[int],
  dist_out: wp.array[float],
  pos_out: wp.array[wp.vec3],
  frame_out: wp.array[wp.mat33],
  includemargin_out: wp.array[float],
  friction_out: wp.array[types.vec5],
  solref_out: wp.array[wp.vec2],
  solreffriction_out: wp.array[wp.vec2],
  solimp_out: wp.array[types.vec5],
  dim_out: wp.array[int],
  geom_out: wp.array[wp.vec2i],
  worldid_out: wp.array[int],
  type_out: wp.array[int],
  cross_out: wp.array[int],
):
  c = wp.tid()
  if c == 0:
    nacon_out[0] = nacon_in[0]
  if c >= nacon_in[0]:
    return
  g = geom_in[c]
  t0 = geom_tree[g[0]]
  t1 = geom_tree[g[1]]
  if t0 >= 0 and t1 >= 0 and t0 != t1:
    cross_out[0] = 1
  t = wp.max(t0, t1)
  dist_out[c] = dist_in[c]
  pos_out[c] = pos_in[c]
  frame_out[c] = frame_in[c]
  includemargin_out[c] = includemargin_in[c]
  friction_out[c] = friction_in[c]
  solref_out[c] = solref_in[c]
  solreffriction_out[c] = solreffriction_in[c]
  solimp_out[c] = solimp_in[c]
  dim_out[c] = dim_in[c]
  geom_out[c] = wp.vec2i(geom_local[g[0]], geom_local[g[1]])
  worldid_out[c] = worldid_in[c] * nt + wp.max(t, 0)
  type_out[c] = type_in[c]


@wp.kernel
def _gather_bodies(
  nt: int,
  nbt: int,
  subtree_com_in: wp.array2d[wp.vec3],
  xpos_in: wp.array2d[wp.vec3],
  xquat_in: wp.array2d[wp.quat],
  subtree_com_out: wp.array2d[wp.vec3],
  xpos_out: wp.array2d[wp.vec3],
  xquat_out: wp.array2d[wp.quat],
):
  u, b = wp.tid()
  w = u // nt
  t = u - w * nt
  bg = wp.where(b == 0, 0, 1 + t * nbt + (b - 1))
  subtree_com_out[u, b] = subtree_com_in[w, bg]
  xpos_out[u, b] = xpos_in[w, bg]
  xquat_out[u, b] = xquat_in[w, bg]


def prepare(vw: VW, d: types.Data, d_v: types.Data, cross: wp.array):
  """The virtual worlds' contacts and body frames from d's (world) ones; cross: any contact between two trees."""
  c, cv = d.contact, d_v.contact
  wp.launch(
    _remap_contacts,
    dim=d.naconmax,
    inputs=[
      vw.ntree,
      vw.nbt,
      vw.geom_local,
      vw.geom_tree,
      d.nacon,
      c.dist,
      c.pos,
      c.frame,
      c.includemargin,
      c.friction,
      c.solref,
      c.solreffriction,
      c.solimp,
      c.dim,
      c.geom,
      c.worldid,
      c.type,
    ],
    outputs=[
      d_v.nacon,
      cv.dist,
      cv.pos,
      cv.frame,
      cv.includemargin,
      cv.friction,
      cv.solref,
      cv.solreffriction,
      cv.solimp,
      cv.dim,
      cv.geom,
      cv.worldid,
      cv.type,
      cross,
    ],
  )
  wp.launch(
    _gather_bodies,
    dim=(d_v.nworld, vw.m_v.nbody),
    inputs=[vw.ntree, vw.nbt, d.subtree_com, d.xpos, d.xquat],
    outputs=[d_v.subtree_com, d_v.xpos, d_v.xquat],
  )


# --- step hook (experiment) ------------------------------------------------------------------------------------------

_VW = {}  # id(m) -> VW | None
_DV = {}  # id(d.qacc) -> (d, d_v, cross)


def _get(m: types.Model, d: types.Data):
  mjm = getattr(m, "_vw_mjm", None)
  if mjm is None or wp.get_device().is_cpu or d.njmax % mjm.ntree:
    return None
  if id(m) not in _VW:
    _VW[id(m)] = build(mjm) if eligible(mjm) else None
  V = _VW[id(m)]
  if V is None:
    return None
  ent = _DV.get(id(d.qacc))
  if ent is None or ent[0] is not d:
    ent = _DV[id(d.qacc)] = (d, data(V, d), wp.zeros(1, dtype=int))
  return V, ent[1], ent[2]


def install():
  """Route make_constraint / solve of models registered with register() through their virtual worlds."""
  from mujoco_warp._src import constraint  # noqa: PLC0415
  from mujoco_warp._src import solver  # noqa: PLC0415
  from mujoco_warp._src import solver_fused  # noqa: PLC0415

  global _mc0
  mc0, solve0 = constraint.make_constraint, solver.solve
  _mc0 = mc0
  globals()["_solve0"] = solve0

  def make_constraint(m, d, *a, **k):
    g = _get(m, d) if not a and not k else None
    if g is None:
      return mc0(m, d, *a, **k)
    V, d_v, cross = g
    cross.zero_()
    prepare(V, d, d_v, cross)
    d_v._in_forward = getattr(d, "_in_forward", False)
    for _ in range(int(__import__("os").environ.get("VW_REP", "1"))):
      mc0(V.m_v, d_v)
    d._vw_rows = True

  def solve(m, d, *a, **k):
    if not getattr(d, "_vw_rows", False):
      return solve0(m, d, *a, **k)
    d._vw_rows = False
    _, d_v, _ = _get(m, d)
    step = solver_fused._STEP
    solver_fused._STEP = False  # (no fused Euler tail on the views)
    try:
      solve0(_VW[id(m)].m_v, d_v)
    finally:
      solver_fused._STEP = step

  constraint.make_constraint, solver.solve = make_constraint, solve


def register(m: types.Model, mjm: mujoco.MjModel):
  m._vw_mjm = mjm
