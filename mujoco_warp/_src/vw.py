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

"""Experiment: virtual worlds (VW), the rows and solve of identical, uncoupled trees per tree.

A model whose trees are identical copies runs its rows and Newton solve as nworld * ntree worlds of
one tree (the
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
  """A model of the world body's geoms and one tree of mjm (primitive geoms), as compiled values."""
  spec = mujoco.MjSpec()
  # options
  for name in dir(mjm.opt):
    if name.startswith("_"):
      continue
    v = getattr(mjm.opt, name)
    if callable(v):
      continue
    _set(spec.option, name, v)
  spec.option.jacobian = getattr(mujoco.mjtJacobian, __import__("os").environ.get("VWJAC", "mjJAC_AUTO"))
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


# --- warp side ---

import dataclasses  # noqa: E402

import warp as wp  # noqa: E402

from mujoco_warp._src import types  # noqa: E402


def eligible(mjm: mujoco.MjModel) -> bool:
  """Identical trees, contiguous per tree, primitive geoms, no equality, tendon or flex rows."""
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
  # (identical trees: every table the rows and the solve read equals tree 0's, indices shifted)
  ngw0 = int(np.sum(mjm.geom_bodyid == 0))
  ngt = (mjm.ngeom - ngw0) // nt if (mjm.ngeom - ngw0) % nt == 0 else 0
  njt = mjm.njnt // nt if mjm.njnt % nt == 0 else 0
  if not ngt or not njt:
    return False
  per = {
    "dof": (
      nvt,
      "dof_parentid dof_jntid dof_bodyid dof_armature dof_damping dof_frictionloss dof_solref dof_solimp dof_invweight0",
    ),
    "jnt": (njt, "jnt_type jnt_qposadr jnt_dofadr jnt_bodyid jnt_limited jnt_range jnt_margin jnt_solref jnt_solimp"),
    "body": (nbt, "body_parentid body_jntnum body_dofnum body_geomnum body_mass body_inertia body_invweight0"),
    "geom": (
      ngt,
      "geom_type geom_size geom_bodyid geom_friction geom_condim geom_solref geom_solimp geom_margin "
      "geom_gap geom_priority geom_contype geom_conaffinity",
    ),
  }
  base = {"dof": 0, "jnt": 0, "body": 1, "geom": ngw0}
  shift = {
    "dof_parentid": nvt,
    "dof_jntid": njt,
    "dof_bodyid": nbt,
    "jnt_qposadr": mjm.nq // nt,
    "jnt_dofadr": nvt,
    "jnt_bodyid": nbt,
    "body_parentid": nbt,
    "geom_bodyid": nbt,
  }
  for kind, (n, names) in per.items():
    for name in names.split():
      a = getattr(mjm, name)
      a0 = a[base[kind] : base[kind] + n]
      for t in range(1, nt):
        at = a[base[kind] + t * n : base[kind] + (t + 1) * n]
        if name in shift:
          at = np.where(at > 0 if name == "body_parentid" else at >= 0, at - t * shift[name], at)
        if not np.allclose(at, a0, rtol=1e-6, atol=1e-9):
          return False
  ngw = int(np.sum(mjm.geom_bodyid == 0))
  if (mjm.ngeom - ngw) % nt or np.any(np.nonzero(mjm.geom_bodyid == 0)[0] >= ngw):
    return False
  return True


@dataclasses.dataclass
class VW:
  """A model's virtual worlds: its tree model and the geom map (world geom -> local geom, tree)."""

  ntree: int
  mjm_v: mujoco.MjModel
  m_v: types.Model
  geom_local: wp.array  # (ngeom,) local geom id
  geom_tree: wp.array  # (ngeom,) tree, -1 for the world body's geoms
  nbt: int  # bodies per tree


def build(mjm: mujoco.MjModel) -> VW | None:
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
  if mjm.nM != nt * mjm_v.nM:
    return None
  return VW(nt, mjm_v, m_v, wp.array(gl, dtype=int), wp.array(gt, dtype=int), (mjm.nbody - 1) // nt)


def _view(a: wp.array, nt: int) -> wp.array:
  """Array a (nworld, n, ...) as (nworld * nt, n / nt, ...), contiguous."""
  shape = (a.shape[0] * nt, a.shape[1] // nt) + tuple(a.shape[2:])
  return a.reshape(shape)


def data(vw: VW, d: types.Data) -> types.Data:
  """The virtual worlds' Data: views of d's per-DOF, M and qpos arrays, its own rows."""
  from mujoco_warp._src import io  # noqa: PLC0415

  nt = vw.ntree
  d_v = io.put_data(vw.mjm_v, mujoco.MjData(vw.mjm_v), nworld=d.nworld * nt, nconmax=1, njmax=d.njmax // nt)
  views = {}
  outs = () if _LANE else ("qacc", "qfrc_constraint")  # (lanes: the solve's outputs merged per tree, merge())
  for name in ("qpos", "qvel", "qacc_warmstart", "qacc_smooth", "qfrc_smooth", "M", "cdof") + outs:
    views[name] = _view(getattr(d, name), nt)
  # (contacts: d's, but their world and geoms in the virtual worlds' indexing)
  # (dist: a view of its own, the key of per-Data contact buffers, e.g. constraint.contact_hand's)
  c = d.contact
  dist = wp.array(ptr=c.dist.ptr, dtype=c.dist.dtype, shape=c.dist.shape, device=c.dist.device, copy=False)
  own = {"worldid": wp.empty_like(c.worldid), "geom": wp.empty_like(c.geom), "efc_address": wp.empty_like(c.efc_address)}
  if _LANE:  # (contacts of trees the island lane solves: not constraints here)
    own["type"] = wp.empty_like(c.type)
  views["contact"] = dataclasses.replace(c, dist=dist, **own)
  views["nacon"] = d.nacon
  views["naconmax"] = d.naconmax
  d_v = dataclasses.replace(d_v, **views)
  if not _LANE:
    d_v.efc = dataclasses.replace(d_v.efc, Ma=_view(d.efc.Ma, nt))
  return d_v


@wp.kernel
def _remap_contacts(
  # In:
  nt: int,
  geom_local: wp.array[int],
  geom_tree: wp.array[int],
  nacon_in: wp.array[int],
  geom_in: wp.array[wp.vec2i],
  worldid_in: wp.array[int],
  # Out:
  geom_out: wp.array[wp.vec2i],
  worldid_out: wp.array[int],
  cross_out: wp.array[int],
):
  c = wp.tid()
  if c >= nacon_in[0]:
    return
  g = geom_in[c]
  t0 = geom_tree[g[0]]
  t1 = geom_tree[g[1]]
  if t0 >= 0 and t1 >= 0 and t0 != t1:
    cross_out[0] = 1
  geom_out[c] = wp.vec2i(geom_local[g[0]], geom_local[g[1]])
  worldid_out[c] = worldid_in[c] * nt + wp.max(wp.max(t0, t1), 0)


@wp.kernel
def _gather_roots(
  nt: int,
  nbt: int,
  subtree_com_in: wp.array2d[wp.vec3],
  subtree_com_out: wp.array2d[wp.vec3],
):
  u, b = wp.tid()  # (b: the world body and the tree's root, body 1)
  w = u // nt
  t = u - w * nt
  subtree_com_out[u, b] = subtree_com_in[w, wp.where(b == 0, 0, 1 + t * nbt)]


@wp.kernel
def _classify(
  nt: int,
  geom_tree: wp.array[int],
  nacon_in: wp.array[int],
  dist_in: wp.array[float],
  includemargin_in: wp.array[float],
  type_in: wp.array[int],
  geom_in: wp.array[wp.vec2i],
  worldid_in: wp.array[int],
  coupled_out: wp.array[int],
  any_out: wp.array[int],
):
  c = wp.tid()
  if c >= nacon_in[0]:
    return
  if (type_in[c] & int(types.ContactType.CONSTRAINT)) == 0 or dist_in[c] - includemargin_in[c] >= 0.0:
    return
  g = geom_in[c]
  t0 = geom_tree[g[0]]
  t1 = geom_tree[g[1]]
  if t0 >= 0 and t1 >= 0 and t0 != t1:
    w = worldid_in[c]
    coupled_out[w * nt + t0] = 1
    coupled_out[w * nt + t1] = 1
    any_out[0] = 1


@wp.kernel
def _split(
  nt: int,
  geom_local: wp.array[int],
  geom_tree: wp.array[int],
  coupled_in: wp.array[int],
  nacon_in: wp.array[int],
  type_in: wp.array[int],
  geom_in: wp.array[wp.vec2i],
  worldid_in: wp.array[int],
  geom_v_out: wp.array[wp.vec2i],
  worldid_v_out: wp.array[int],
  type_v_out: wp.array[int],
  type_i_out: wp.array[int],
):
  c = wp.tid()
  if c >= nacon_in[0]:
    return
  g = geom_in[c]
  t0 = geom_tree[g[0]]
  t1 = geom_tree[g[1]]
  w = worldid_in[c]
  coupled = (t0 >= 0 and coupled_in[w * nt + t0] != 0) or (t1 >= 0 and coupled_in[w * nt + t1] != 0)
  ty = type_in[c]
  off = ty & ~int(types.ContactType.CONSTRAINT)
  type_v_out[c] = wp.where(coupled, off, ty)
  type_i_out[c] = wp.where(coupled, ty, off)
  geom_v_out[c] = wp.vec2i(geom_local[g[0]], geom_local[g[1]])
  worldid_v_out[c] = w * nt + wp.max(wp.max(t0, t1), 0)


@wp.kernel
def _skip_awake(nt: int, nbt: int, coupled_in: wp.array[int], awake_out: wp.array2d[int]):
  w, b = wp.tid()
  if b == 0:
    awake_out[w, b] = int(types.SleepState.STATIC)
    return
  t = (b - 1) // nbt
  awake_out[w, b] = wp.where(coupled_in[w * nt + t] != 0, int(types.SleepState.AWAKE), int(types.SleepState.ASLEEP))


@wp.kernel
def _merge(
  nt: int,
  nvt: int,
  coupled_in: wp.array[int],
  qacc_v: wp.array2d[float],
  ma_v: wp.array2d[float],
  qfrc_v: wp.array2d[float],
  qacc_out: wp.array2d[float],
  ma_out: wp.array2d[float],
  qfrc_out: wp.array2d[float],
):
  u, i = wp.tid()
  if coupled_in[u] != 0:
    return
  w = u // nt
  j = (u - w * nt) * nvt + i
  qacc_out[w, j] = qacc_v[u, i]
  ma_out[w, j] = ma_v[u, i]
  qfrc_out[w, j] = qfrc_v[u, i]


@wp.kernel
def _drop_coupled(
  coupled_in: wp.array[int], ne_out: wp.array[int], nf_out: wp.array[int], nl_out: wp.array[int], nefc_out: wp.array[int]
):
  u = wp.tid()
  if coupled_in[u] != 0:
    ne_out[u] = 0
    nf_out[u] = 0
    nl_out[u] = 0
    nefc_out[u] = 0


class Lanes:
  """Per-tree lane buffers: coupled trees, island-lane contact types, asleep marks."""

  def __init__(self, d: types.Data, nt: int, nbody: int):
    self.coupled = wp.zeros(d.nworld * nt, dtype=int)
    self.any = wp.zeros(1, dtype=int)
    self.type_i = wp.empty_like(d.contact.type)
    self.awake = wp.empty((d.nworld, nbody), dtype=int)


def prepare_lanes(vw: VW, d: types.Data, d_v: types.Data, ln: Lanes):
  """Classifies the trees and splits the contacts between the lanes."""
  ln.coupled.zero_()
  ln.any.zero_()
  c = d.contact
  wp.launch(
    _classify,
    dim=d.naconmax,
    inputs=[vw.ntree, vw.geom_tree, d.nacon, c.dist, c.includemargin, c.type, c.geom, c.worldid],
    outputs=[ln.coupled, ln.any],
  )
  wp.launch(
    _split,
    dim=d.naconmax,
    inputs=[vw.ntree, vw.geom_local, vw.geom_tree, ln.coupled, d.nacon, c.type, c.geom, c.worldid],
    outputs=[d_v.contact.geom, d_v.contact.worldid, d_v.contact.type, ln.type_i],
  )
  wp.launch(_gather_roots, dim=(d_v.nworld, 2), inputs=[vw.ntree, vw.nbt, d.subtree_com], outputs=[d_v.subtree_com])


def prepare(vw: VW, d: types.Data, d_v: types.Data, cross: wp.array):
  """The virtual worlds' contact worlds, geoms, root coms; cross: a cross-tree contact."""
  wp.launch(
    _remap_contacts,
    dim=d.naconmax,
    inputs=[vw.ntree, vw.geom_local, vw.geom_tree, d.nacon, d.contact.geom, d.contact.worldid],
    outputs=[d_v.contact.geom, d_v.contact.worldid, cross],
  )
  wp.launch(_gather_roots, dim=(d_v.nworld, 2), inputs=[vw.ntree, vw.nbt, d.subtree_com], outputs=[d_v.subtree_com])


# --- step hook ---

_VW = {}  # id(m) -> VW | None
_KIN_ROWS = __import__("os").environ.get("MJW_VW_KROWS", "1") == "1"
_FALLBACK = __import__("os").environ.get("MJW_VW_FALLBACK", "1") == "1"  # (cross-tree contacts: the island path)
_LANE = __import__("os").environ.get("MJW_VW_LANE", "1") == "1"
_DROP = __import__("os").environ.get("MJW_VW_DROP", "1") == "1"  # (per-tree lanes, else per-step fallback)
_EPRE = __import__("os").environ.get("MJW_VW_EPRE", "0") == "1"  # (the solve does euler's damping solve: +0.6..1%)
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
    ent = _DV[id(d.qacc)] = (d, data(V, d), Lanes(d, V.ntree, m.nbody) if _LANE else wp.zeros(1, dtype=int))
    if _KIN_ROWS:
      d._vw = (V.m_v, ent[1])  # (the tree-mode kinematics writes the virtual worlds' limit and friction rows)
  return V, ent[1], ent[2]


_DEBUG = __import__("os").environ.get("MJW_VW_DEBUG") == "1"
_ORIG = None
_ALLOC = {}  # id(d.qacc) -> {(file, line, n): array}
_ALLOC_FN = ("empty", "zeros", "empty_like", "zeros_like", "clone", "full")


class _allocs:
  """Allocations through wp.<fn> by call site: recorded (made) or served (refilled)."""

  def __init__(self, cache: dict, record: bool):
    self.cache, self.record, self.n, self.orig = cache, record, {}, {}

  def __enter__(self):
    import sys  # noqa: PLC0415

    for fn in _ALLOC_FN:
      self.orig[fn] = f0 = getattr(wp, fn)

      def wrap(*a, _fn=fn, _f0=f0, **k):
        fr = sys._getframe(1)
        site = (fr.f_code.co_filename, fr.f_lineno)
        i = self.n.get(site, 0)
        self.n[site] = i + 1
        key = site + (i,)
        if self.record:
          arr = self.cache[key] = _f0(*a, **k)
          return arr
        arr = self.cache.get(key)
        if arr is None:  # (not in the eager run, e.g. a conditional body it skipped: fine if it allocates nothing)
          arr = _f0(*a, **k)
          if arr.size and _DEBUG:
            print("vw: unrecorded allocation", site, arr.shape, flush=True)
          return arr
        if _fn in ("zeros", "zeros_like"):
          arr.zero_()
        elif _fn == "full":
          arr.fill_(k.get("value", a[1] if len(a) > 1 else 0))
        elif _fn == "clone":
          wp.copy(arr, a[0])
        return arr

      setattr(wp, fn, wrap)
    return self

  def __exit__(self, *exc):
    for fn, f0 in self.orig.items():
      setattr(wp, fn, f0)


@wp.kernel
def _epre_take(qe_in: wp.array2d[float], fallback_in: wp.array[int], qe_out: wp.array2d[float], skip_out: wp.array2d[int]):
  u, i = wp.tid()
  if fallback_in:
    if fallback_in[u] != 0:
      return
  qe_out[u, i] = qe_in[u, i]
  if i == 0:
    skip_out[u, 0] = 1


def _restoring(objs, fn):
  """Runs fn, then restores the objects' private host-side flags and the fused tail result."""
  from mujoco_warp._src import solver_fused  # noqa: PLC0415

  snap = [{n: v for n, v in vars(o).items() if n.startswith("_")} for o in objs]
  tail = solver_fused._TAIL_RESULT
  try:
    fn()
  finally:
    for o, sn in zip(objs, snap):
      for n in [n for n in vars(o) if n.startswith("_") and n not in sn]:
        delattr(o, n)
      for n, v in sn.items():
        setattr(o, n, v)
    solver_fused._TAIL_RESULT = tail


def _solve_lanes(m, d, V, d_v, ln, in_fwd, mc0, solve0, a, k):
  """The virtual-world lane for every tree, the island lane for coupled ones, the per-tree merge."""
  from mujoco_warp._src import forward  # noqa: PLC0415
  from mujoco_warp._src import solver_fused  # noqa: PLC0415

  d_v._in_forward = in_fwd
  mc0(V.m_v, d_v)
  if _DROP:  # (the island lane solves the coupled trees: their rows here would be wasted work)
    wp.launch(_drop_coupled, dim=d_v.nworld, inputs=[ln.coupled], outputs=[d_v.ne, d_v.nf, d_v.nl, d_v.nefc])
  step = solver_fused._STEP
  solver_fused._STEP = False  # (no fused integration tail on the views)
  try:
    solve0(V.m_v, d_v)
  finally:
    solver_fused._STEP = step

  def island_lane():
    pre = forward._EULER_PRE
    forward._EULER_PRE = False  # (forward.euler's damping solve over the merged qacc)
    typ = d.contact.type
    if __import__("os").environ.get("MJW_VW_DBG_ALLTYPE") != "1":
      d.contact.type = ln.type_i  # (the contacts of uncoupled trees are not constraints here)
    if __import__("os").environ.get("MJW_VW_DBG_NOSKIP") != "1":
      d._row_skip_awake = ln.awake  # (nor their friction and limit rows)
    try:
      mc0(m, d)
      solve0(m, d, *a, **k)
    finally:
      forward._EULER_PRE = pre
      d.contact.type = typ
      d._row_skip_awake = None

  wp.launch(_skip_awake, dim=(d.nworld, m.nbody), inputs=[V.ntree, V.nbt, ln.coupled], outputs=[ln.awake])
  if not _FALLBACK:
    pass
  elif __import__("os").environ.get("MJW_VW_NOCOND") == "1":  # (debug: the island lane every step)
    _restoring((d,), island_lane)
  elif not d.qacc.device.is_capturing:
    _restoring((d,), lambda: wp.capture_if(ln.any, on_true=island_lane))
  else:  # (no allocations in a conditional body: the lane's, made by an eager run, served from a cache)
    cache = _ALLOC.setdefault(id(d.qacc), {})
    from warp._src import context as wpc  # noqa: PLC0415

    g = wpc.capture_pause()
    try:
      with _allocs(cache, record=True):
        _restoring((d, d_v), island_lane)
      wp.synchronize_device(d.qacc.device)
    finally:
      wpc.capture_resume(g)

    def body():
      with _allocs(cache, record=False):
        island_lane()

    _restoring((d,), lambda: wp.capture_if(ln.any, on_true=body))
  wp.launch(
    _merge,
    dim=(d_v.nworld, V.m_v.nv),
    inputs=[V.ntree, V.m_v.nv, ln.coupled, d_v.qacc, d_v.efc.Ma, d_v.qfrc_constraint],
    outputs=[d.qacc, d.efc.Ma, d.qfrc_constraint],
  )


def install():
  """Route make_constraint / solve of models registered with register() through virtual worlds."""
  from mujoco_warp._src import constraint  # noqa: PLC0415
  from mujoco_warp._src import solver  # noqa: PLC0415
  from mujoco_warp._src import solver_fused  # noqa: PLC0415

  global _mc0, _ORIG
  if _ORIG is not None:
    return
  mc0, solve0 = constraint.make_constraint, solver.solve
  _mc0 = mc0
  globals()["_solve0"] = solve0

  def make_constraint(m, d, *a, **k):
    g = _get(m, d) if not a and not k else None
    if g is None:
      return mc0(m, d, *a, **k)
    V, d_v, cross = g
    side = getattr(d, "_split_side", None)  # (collision on a side stream: joined before the rows)
    d._split_side = None
    if side is not None:
      wp.get_stream(d.nefc.device).wait_stream(side)
    if _LANE:
      prepare_lanes(V, d, d_v, cross)
    else:
      cross.zero_()
      prepare(V, d, d_v, cross)
    d_v._np_lean = getattr(d, "_np_lean", False)  # (the narrowphase left the contact parameters to the rows)
    d._vw_rows = True  # (the rows with the solve: the island path's or the virtual worlds', by cross)

  def solve(m, d, *a, **k):
    if not getattr(d, "_vw_rows", False):
      return solve0(m, d, *a, **k)
    d._vw_rows = False
    V, d_v, cross = _get(m, d)
    in_fwd = getattr(d, "_in_forward", False)
    if _LANE:
      return _solve_lanes(m, d, V, d_v, cross, in_fwd, mc0, solve0, a, k)

    def island_path():
      from mujoco_warp._src import forward  # noqa: PLC0415

      pre = forward._EULER_PRE
      forward._EULER_PRE = False  # (forward.euler's damping solve, the same after either branch)
      try:
        mc0(m, d)
        solve0(m, d, *a, **k)
      finally:
        forward._EULER_PRE = pre

    from mujoco_warp._src import forward  # noqa: PLC0415

    epre = _EPRE and in_fwd and solver_fused._STEP and forward.euler_pre_ok(m, d)
    if epre:  # (the virtual worlds' solve does forward.euler's damping solve of their trees: euler_pre_ok's path)
      qe, damp, skip = forward.euler_bufs(m, d)
      skip.zero_()
      forward.euler_damp_deriv(m, d, damp)

    def vw_path():
      d_v._in_forward = in_fwd
      mc0(V.m_v, d_v)
      step = solver_fused._STEP
      solver_fused._STEP = False  # (no fused integration tail on the views)
      d_v._tail_epre = epre
      try:
        solve0(V.m_v, d_v)
      finally:
        solver_fused._STEP = step
        d_v._tail_epre = False
      tail = getattr(d_v, "_cn_tail", None)
      d_v._cn_tail = None
      if epre and tail is not None:
        wp.launch(
          _epre_take,
          dim=(d_v.nworld, V.m_v.nv),
          inputs=[tail[0], tail[2]],
          outputs=[_view(qe, V.ntree), _view(skip, V.ntree)],
        )

    if epre:
      d._euler_pre = True  # (blocks of the trees the solve took skip forward.euler's block solve)
    if not _FALLBACK:
      vw_path()
    elif not d.qacc.device.is_capturing:
      wp.capture_if(cross, on_true=island_path, on_false=vw_path)
    else:  # (no allocations in a conditional body: each branch's, made by an eager run, served from a cache)
      caches = _ALLOC.setdefault(id(d.qacc), ({}, {}))
      from warp._src import context as wpc  # noqa: PLC0415

      g = wpc.capture_pause()
      try:
        objs = (d, d_v)
        snap = [{n: v for n, v in vars(o).items() if n.startswith("_")} for o in objs]
        tail = solver_fused._TAIL_RESULT
        for fn, cache in zip((island_path, vw_path), caches):
          with _allocs(cache, record=True):
            fn()
          for o, sn in zip(objs, snap):  # (the host-side flags the run consumed, for the captured branches)
            for n in [n for n in vars(o) if n.startswith("_") and n not in sn]:
              delattr(o, n)
            for n, v in sn.items():
              setattr(o, n, v)
          solver_fused._TAIL_RESULT = tail
        wp.synchronize_device(d.qacc.device)
      finally:
        wpc.capture_resume(g)

      def served(fn, cache):
        def body():
          with _allocs(cache, record=False):
            fn()

        return body

      wp.capture_if(cross, on_true=served(island_path, caches[0]), on_false=served(vw_path, caches[1]))

  _ORIG = (mc0, solve0)
  constraint.make_constraint, solver.solve = make_constraint, solve


def uninstall():
  from mujoco_warp._src import constraint  # noqa: PLC0415
  from mujoco_warp._src import solver  # noqa: PLC0415

  global _ORIG
  if _ORIG is not None:
    constraint.make_constraint, solver.solve = _ORIG
    _ORIG = None
  _VW.clear()
  _DV.clear()
  _ALLOC.clear()


def register(m: types.Model, mjm: mujoco.MjModel):
  m._vw_mjm = mjm
