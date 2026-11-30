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
"""Newton solve for elliptic cones with the native one-warp solve (solver_cn, ELL).

A kernel copies each contact's generic frame rows (normal, tangents) into the native solve's
records. Worlds it can't hold (too many rows or contacts, other condims) go to solver_cb.
"""

import os

import warp as wp

from mujoco_warp._src import types
from mujoco_warp._src.warp_util import taped

_ON = os.environ.get("MJW_CE", "1") == "1"
NCS = 64  # contact slots per world (solver_cn: a 7-bit count)


@wp.kernel
def _records(
  # In:
  ncs: int,
  hk: int,
  # Data in:
  nacon_in: wp.array[int],
  contact_worldid_in: wp.array[int],
  contact_dim_in: wp.array[int],
  contact_friction_in: wp.array[types.vec5],
  contact_efc_address_in: wp.array2d[int],
  efc_J_rownnz_in: wp.array2d[int],
  efc_J_rowadr_in: wp.array2d[int],
  efc_J_colind_in: wp.array3d[int],
  efc_J_in: wp.array3d[float],
  # Out:
  hcount_out: wp.array[int],
  hmeta_out: wp.array2d[wp.vec4],
  hmask_out: wp.array2d[wp.uint64],
  hJ_out: wp.array2d[float],
):
  """A contact's record: frame rows on its support (ascending dofs), (first row, rows, friction)."""
  conid = wp.tid()
  if conid >= wp.min(nacon_in[0], contact_dim_in.shape[0]):
    return
  w = contact_worldid_in[conid]
  dim = contact_dim_in[conid]
  r0 = contact_efc_address_in[conid, 0]
  ok = r0 >= 0 and (dim == 1 or dim == 3)
  if ok:
    for j in range(1, dim):
      if contact_efc_address_in[conid, j] != r0 + j:
        ok = False
  nnz = int(0)
  if ok:
    nnz = efc_J_rownnz_in[w, r0]
    ok = nnz <= hk
  if not ok:  # (rows dropped by an overflow, other dimensions, a larger support: the world falls back)
    wp.atomic_add(hcount_out, w, ncs + 1)
    return
  c = wp.atomic_add(hcount_out, w, 1)
  if c >= ncs:
    return
  adr = efc_J_rowadr_in[w, r0]
  mask = wp.uint64(0)
  for q in range(nnz):
    mask = mask | (wp.uint64(1) << wp.uint64(efc_J_colind_in[w, 0, adr + q]))
  base = c * 3 * hk
  for i in range(3 * hk):
    hJ_out[w, base + i] = 0.0
  for k in range(wp.min(dim, 3)):
    ak = efc_J_rowadr_in[w, r0 + k]
    for q in range(nnz):
      col = efc_J_colind_in[w, 0, ak + q]
      idx = int(0)
      for q2 in range(nnz):
        if efc_J_colind_in[w, 0, ak + q2] < col:
          idx += 1
      hJ_out[w, base + k * hk + idx] = efc_J_in[w, 0, ak + q]
  fr = contact_friction_in[conid]
  hmeta_out[w, c] = wp.vec4(float(r0), float(wp.where(dim == 1, 1, 3)), fr[0], fr[1])
  hmask_out[w, c] = mask


def supported(m: types.Model, d: types.Data) -> bool:
  from mujoco_warp._src import constraint  # noqa: PLC0415
  from mujoco_warp._src import solver  # noqa: PLC0415
  from mujoco_warp._src import solver_cb  # noqa: PLC0415

  return (
    _ON
    and solver._FUSED
    and d.qacc.device.is_cuda
    and not taped()
    and m.opt.solver == types.SolverType.NEWTON
    and m.opt.cone == types.ConeType.ELLIPTIC
    and m.is_sparse
    and m.nv <= 40
    and not (m.opt.enableflags & types.EnableBit.SLEEP)
    and m.opt.integrator != types.IntegratorType.DISCRETE
    and m.opt.noslip_iterations == 0
    and not m.opt.deterministic
    and bool(getattr(m, "_fb_safe", False))  # (no equality, ball-limit or tendon rows; condims 1 and 3)
    and id(m.body_tree) in constraint._CONTACT_K
    and solver_cb.supported(m, d, min_nv=1)  # (the fallback)
  )


_BUF = {}


def solve(m: types.Model, d: types.Data):
  from mujoco_warp._src import constraint  # noqa: PLC0415
  from mujoco_warp._src import smooth  # noqa: PLC0415
  from mujoco_warp._src import solver_c  # noqa: PLC0415
  from mujoco_warp._src import solver_cb  # noqa: PLC0415
  from mujoco_warp._src import solver_cn  # noqa: PLC0415

  hk = constraint._CONTACT_K[id(m.body_tree)][0]
  hk = (hk + 3) // 4 * 4  # (whole float4 quads per frame row: solver_cn JV4)
  key = id(d.qacc)
  if key not in _BUF or _BUF[key][0] is not d.qacc or _BUF[key][4].shape[1] != NCS * 3 * hk:
    dev = d.qacc.device
    _BUF[key] = (
      d.qacc,
      wp.zeros(d.nworld, dtype=int, device=dev),
      wp.zeros((d.nworld, NCS), dtype=wp.vec4, device=dev),
      wp.zeros((d.nworld, NCS), dtype=wp.uint64, device=dev),
      wp.zeros((d.nworld, NCS * 3 * hk), dtype=float, device=dev),
      wp.zeros(d.nworld, dtype=int, device=dev),
      wp.zeros(2, dtype=int, device=dev),
    )
  hcount, hmeta, hmask, hJ, fallback, any_fallback = _BUF[key][1:]
  hcount.zero_()
  any_fallback.zero_()
  wp.launch(
    _records,
    dim=d.naconmax,
    inputs=[
      NCS,
      hk,
      d.nacon,
      d.contact.worldid,
      d.contact.dim,
      d.contact.friction,
      d.contact.efc_address,
      d.efc.J_rownnz,
      d.efc.J_rowadr,
      d.efc.J_colind,
      d.efc.J,
    ],
    outputs=[hcount, hmeta, hmask, hJ],
  )
  warmstart = not (m.opt.disableflags & types.DisableBit.WARMSTART)
  nr = min(solver_c.NR_MAX, (d.njmax + 31) // 32 * 32)
  run_qs = not smooth.skip_qacc_smooth(m, d)
  solver_cn.launch(
    m, d, nr, hk, NCS, warmstart, run_qs, (hcount, hmeta, hmask, hJ), NCS, fallback, any_fallback, None, ell=True
  )
  # fallback worlds: solver_cb's other blocks exit at once (a conditional node is a full barrier)
  solver_cb.solve(m, d, worlds=fallback)
  if getattr(d, "_warm_done", False):  # (the fallback worlds' warmstart changed)
    wp.copy(d.qacc_warmstart, d.qacc)
