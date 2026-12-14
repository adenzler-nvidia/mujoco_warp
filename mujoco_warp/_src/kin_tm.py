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
"""kin_cn's tree mode: the model's kinematic trees as classes of equal structure (kin_cn._tm_src).

A class holds its trees' local structural tables (body 0 the world) and per tree the offsets of its entities in the
model; put_model builds them (m._kin_tm) for models whose every moving body is in a tree with contiguous entities.
"""

import os
import types as pytypes

import mujoco
import numpy as np
import warp as wp

from mujoco_warp._src import types

_ON = os.environ.get("MJW_KIN_TM", "1") == "1"


def _ranges(ids: np.ndarray, n: int, owner: np.ndarray, ntree: int):
  """Per tree the [start, end) of the entities whose owner tree is t, or None if any tree's are not contiguous."""
  out = []
  for t in range(ntree):
    idx = np.nonzero(owner == t)[0]
    if idx.size == 0:
      out.append((0, 0))
      continue
    if idx[-1] - idx[0] + 1 != idx.size:
      return None
    out.append((int(idx[0]), int(idx[-1]) + 1))
  return out


def build(mjm: mujoco.MjModel, m: types.Model):
  """The tree classes of the model (list of namespaces), or None where tree mode does not apply."""
  if not _ON or mjm.ntree < 2 or mjm.nmocap or mjm.ntendon or mjm.nflex:
    return None
  nbody = mjm.nbody
  btree = mjm.body_treeid
  if np.any(btree[1:] < 0):  # (static bodies: none, their frames would need a pass of their own)
    return None
  ntree = mjm.ntree
  br = _ranges(np.arange(nbody), nbody, btree, ntree)
  if br is None:
    return None
  jtree = btree[mjm.jnt_bodyid]
  dtree = btree[mjm.dof_bodyid]
  gtree = np.where(mjm.geom_bodyid > 0, btree[mjm.geom_bodyid], -1)
  stree = np.where(mjm.site_bodyid > 0, btree[mjm.site_bodyid], -1)
  nact = mjm.actuator_trntype.shape[0]
  if nact and not np.all(np.isin(mjm.actuator_trntype, (mujoco.mjtTrn.mjTRN_JOINT, mujoco.mjtTrn.mjTRN_JOINTINPARENT))):
    return None
  atree = jtree[mjm.actuator_trnid[:, 0]] if nact else np.zeros(0, dtype=int)
  jr, dr = _ranges(None, 0, jtree, ntree), _ranges(None, 0, dtree, ntree)
  gr, sr, ar = _ranges(None, 0, gtree, ntree), _ranges(None, 0, stree, ntree), _ranges(None, 0, atree, ntree)
  if None in (jr, dr, gr, sr, ar):
    return None
  # geoms / sites outside the trees: on the world body only (static: kin_tm.world_frames)
  cadr = mjm.actuator_ctrladr if hasattr(mjm, "actuator_ctrladr") else np.arange(nact)
  if nact and np.any(np.asarray(getattr(mjm, "actuator_ctrlnum", np.ones(nact))) != 1):
    return None
  M_rowadr, M_rownnz, M_colind = np.asarray(mjm.M_rowadr), np.asarray(mjm.M_rownnz), np.asarray(mjm.M_colind)
  hinit = np.asarray(m.M_hinit_i.numpy())
  jact_all = np.asarray(m.jnt_actuatorid.numpy())
  jnt_act = np.asarray(m._jnt_act.numpy())
  classes = {}
  for t in range(ntree):
    b0, b1 = br[t]
    j0, j1 = jr[t]
    d0, d1 = dr[t]
    g0, g1 = gr[t]
    s0, s1 = sr[t]
    a0, a1 = ar[t]
    if b1 - b0 == 0 or d1 - d0 == 0:
      return None
    if mjm.body_parentid[b0] != 0:
      return None
    q0 = int(mjm.jnt_qposadr[j0]) if j1 > j0 else 0
    c0 = int(cadr[a0]) if a1 > a0 else 0
    if a1 > a0 and not np.array_equal(cadr[a0:a1], np.arange(c0, c0 + a1 - a0)):
      return None
    m0 = int(M_rowadr[d0])
    m1 = int(M_rowadr[d1 - 1] + M_rownnz[d1 - 1])
    ob = b0 - 1

    def lb(x):  # (a global body index as local: 0 the world)
      x = np.asarray(x)
      return np.where(x == 0, 0, x - ob)

    def lrel(x, o):
      x = np.asarray(x)
      return np.where(x >= 0, x - o, x)

    loc = {}
    loc["body_parentid"] = np.concatenate([[0], lb(mjm.body_parentid[b0:b1])])
    loc["body_rootid"] = np.concatenate([[0], lb(mjm.body_rootid[b0:b1])])
    loc["body_weldid"] = np.concatenate([[0], lb(mjm.body_weldid[b0:b1])])
    loc["body_mocapid"] = np.full(b1 - b0 + 1, -1)
    loc["body_jntnum"] = np.concatenate([[0], mjm.body_jntnum[b0:b1]])
    loc["body_jntadr"] = np.concatenate([[-1], lrel(mjm.body_jntadr[b0:b1], j0)])
    loc["body_dofadr"] = np.concatenate([[-1], lrel(mjm.body_dofadr[b0:b1], d0)])
    loc["jnt_type"] = mjm.jnt_type[j0:j1]
    loc["jnt_qposadr"] = mjm.jnt_qposadr[j0:j1] - q0
    loc["jnt_dofadr"] = mjm.jnt_dofadr[j0:j1] - d0
    loc["jnt_bodyid"] = lb(mjm.jnt_bodyid[j0:j1])
    loc["jnt_actuatorid"] = lrel(jact_all[j0:j1], a0)
    loc["jnt_act"] = lrel(jnt_act[j0:j1], a0)
    loc["dof_bodyid"] = lb(mjm.dof_bodyid[d0:d1])
    loc["dof_jntid"] = mjm.dof_jntid[d0:d1] - j0
    loc["dof_parentid"] = lrel(mjm.dof_parentid[d0:d1], d0)
    loc["geom_bodyid"] = lb(mjm.geom_bodyid[g0:g1])
    loc["site_bodyid"] = lb(mjm.site_bodyid[s0:s1])
    loc["actuator_trntype"] = mjm.actuator_trntype[a0:a1]
    loc["actuator_trnid"] = np.stack([mjm.actuator_trnid[a0:a1, 0] - j0, mjm.actuator_trnid[a0:a1, 1]], axis=1)
    loc["actuator_ctrladr"] = cadr[a0:a1] - c0
    loc["M_rownnz"] = M_rownnz[d0:d1]
    loc["M_rowadr"] = M_rowadr[d0:d1] - m0
    loc["M_colind"] = M_colind[m0:m1] - d0
    loc["M_hinit_i"] = hinit[m0:m1] - d0
    nbl = b1 - b0 + 1
    sub = np.ones(nbl, dtype=np.int64)
    for b in range(nbl - 1, 0, -1):
      sub[loc["body_parentid"][b]] += sub[b]
    loc["body_subtreenum"] = sub
    key = tuple((k, np.asarray(v).astype(np.int64).tobytes()) for k, v in sorted(loc.items()))
    offs = dict(B=ob, J=j0, D=d0, Q=q0, G=g0, S=s0, A=a0, C=c0, M=m0)
    cl = classes.get(key)
    if cl is None:
      cl = classes[key] = dict(loc=loc, trees=[], offs={k: [] for k in offs})
    cl["trees"].append(t)
    for k, v in offs.items():
      cl["offs"][k].append(v)
  m._kin_tm_world = (
    wp.array(np.nonzero(mjm.body_parentid[1:] == 0)[0].astype(np.int32) + 1, dtype=int),
    wp.array(np.nonzero(mjm.geom_bodyid == 0)[0].astype(np.int32), dtype=int),
    wp.array(np.nonzero(mjm.site_bodyid == 0)[0].astype(np.int32), dtype=int),
  )
  return [_namespace(mjm, v) for v in classes.values()]


@wp.kernel(module="unique", enable_backward=False)
def _world(
  # Model:
  body_mass: wp.array2d[float],
  body_subtreemass: wp.array2d[float],
  geom_pos: wp.array2d[wp.vec3],
  geom_quat: wp.array2d[wp.quat],
  site_pos: wp.array2d[wp.vec3],
  site_quat: wp.array2d[wp.quat],
  # In:
  roots: wp.array[int],
  wgeoms: wp.array[int],
  wsites: wp.array[int],
  cfrc: bool,
  # Data in:
  xipos_in: wp.array2d[wp.vec3],
  # Data out:
  subtree_com_out: wp.array2d[wp.vec3],
  cfrc_int_out: wp.array2d[wp.spatial_vector],
  geom_xpos_out: wp.array2d[wp.vec3],
  geom_xquat_out: wp.array2d[wp.quat],
  site_xpos_out: wp.array2d[wp.vec3],
  site_xquat_out: wp.array2d[wp.quat],
):
  """The world body's aggregates over the trees, and the frames of its geoms and sites (tree mode skips them)."""
  worldid = wp.tid()
  mid = worldid % body_mass.shape[0]
  smid = worldid % body_subtreemass.shape[0]
  com = body_mass[mid, 0] * xipos_in[worldid, 0]
  frc = wp.spatial_vector()
  for i in range(roots.shape[0]):
    r = roots[i]
    com += body_subtreemass[smid, r] * subtree_com_out[worldid, r]
    if cfrc:
      frc += cfrc_int_out[worldid, r]
  sm = body_subtreemass[smid, 0]
  if sm < types.MJ_MINVAL:
    com = xipos_in[worldid, 0]
  else:
    com = com / sm
  subtree_com_out[worldid, 0] = com
  if cfrc:
    cfrc_int_out[worldid, 0] = frc
  for i in range(wgeoms.shape[0]):
    g = wgeoms[i]
    geom_xpos_out[worldid, g] = geom_pos[worldid % geom_pos.shape[0], g]
    geom_xquat_out[worldid, g] = geom_quat[worldid % geom_quat.shape[0], g]
  for i in range(wsites.shape[0]):
    s = wsites[i]
    site_xpos_out[worldid, s] = site_pos[worldid % site_pos.shape[0], s]
    site_xquat_out[worldid, s] = site_quat[worldid % site_quat.shape[0], s]


def world(m: types.Model, d: types.Data, cfrc: bool):
  roots, wgeoms, wsites = m._kin_tm_world
  wp.launch(
    _world,
    dim=d.nworld,
    inputs=[
      m.body_mass,
      m.body_subtreemass,
      m.geom_pos,
      m.geom_quat,
      m.site_pos,
      m.site_quat,
      roots,
      wgeoms,
      wsites,
      cfrc,
      d.xipos,
    ],
    outputs=[d.subtree_com, d.cfrc_int, d.geom_xpos, d.geom_xquat, d.site_xpos, d.site_xquat],
  )


def _namespace(mjm, cl):
  """A class as the namespace smooth._launch_kinematics_fused reads in place of the model's structure."""
  loc = cl["loc"]
  ns = pytypes.SimpleNamespace()
  ns.nt = len(cl["trees"])
  ns.offs = {k: np.asarray(v, dtype=np.int64) for k, v in cl["offs"].items()}
  ns.nbody = len(loc["body_parentid"])
  ns.njnt = len(loc["jnt_type"])
  ns.nv = len(loc["dof_bodyid"])
  ns.ngeom = len(loc["geom_bodyid"])
  ns.nsite = len(loc["site_bodyid"])
  ns.nactuator = len(loc["actuator_trntype"])
  for k, v in loc.items():
    dt = wp.vec2i if k == "actuator_trnid" else int
    ns.__dict__[k] = wp.array(np.asarray(v).astype(np.int32), dtype=dt)
  # tree levels (smooth._kin_levels): depth per body and the number of levels
  par = loc["body_parentid"]
  depth = np.zeros(ns.nbody, dtype=np.int64)
  for b in range(1, ns.nbody):
    depth[b] = depth[par[b]] + 1
  ns.body_depth = wp.array(depth.astype(np.int32), dtype=int)
  ns.nlevel = int(depth.max()) + 1
  # io's kin_cn tables (m._kin_aux: BPK records and VPJ ancestors; m._kin_pack) on the local structure
  anc = np.full(ns.nbody, -1, dtype=np.int64)
  ns.vpj = 0
  if 1 < ns.nbody <= 32:
    steps = max(1, int(np.ceil(np.log2(max(int(depth.max()), 1) + 1))))
    if steps <= 4:
      ns.vpj = steps
      for b in range(ns.nbody):
        word = 0
        for s in range(4):
          x = b
          for _ in range(1 << s):
            x = int(par[x]) if x > 0 else -1
            if x < 0:
              break
          word |= (x if x > 0 else 255) << (8 * s)
        anc[b] = word
  jt, jn, ja = loc["jnt_type"], loc["body_jntnum"], loc["body_jntadr"]
  ns.ppj_ok = bool(ns.vpj and all(jn[b] == 0 or (jn[b] == 1 and jt[ja[b]] in (0, 2, 3)) for b in range(1, ns.nbody)))
  bpk = np.zeros((ns.nbody, 4), dtype=np.int64)
  for b in range(ns.nbody):
    j_, n_ = int(ja[b]), int(jn[b])
    t_ = int(jt[j_]) if n_ >= 1 else -1
    q_ = int(loc["jnt_qposadr"][j_]) if n_ >= 1 else -1
    bpk[b] = [
      int(par[b]) | int(depth[b]) << 16,
      (j_ & 0xFFFF) | n_ << 16,
      (int(loc["body_dofadr"][b]) & 0xFFFFFF) | (t_ + 1) << 24,
      q_,
    ]
  ns.bpk_ok = True
  ns.aux = wp.array(
    np.concatenate([bpk.reshape(-1).astype(np.uint32).view(np.int32), anc.astype(np.uint32).view(np.int32)]), dtype=int
  )
  ns.pack = None
  if ns.nv and ns.njnt < 256 and ns.nactuator < 254 and ns.nv < 256:
    jid = loc["dof_jntid"]
    pack = jid | (loc["jnt_act"][jid] + 1) << 8 | (loc["jnt_actuatorid"][jid] + 2) << 16
    mdiag = loc["M_rowadr"] + loc["M_rownnz"] - 1
    mpair = loc["M_hinit_i"] | loc["M_colind"] << 8
    ns.pack = (
      wp.array(pack.astype(np.int32), dtype=int),
      wp.array(mdiag.astype(np.int32), dtype=int),
      wp.array(mpair.astype(np.int32), dtype=int),
      None,
    )
  return ns
