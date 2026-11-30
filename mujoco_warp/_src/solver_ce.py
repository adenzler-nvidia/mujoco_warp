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
"""Newton solve of the generic constraint rows in the native one-warp solve (solver_cn DIR / ELL).

A kernel turns the rows into the native solve's records: one object's rows (a contact, an
equality) in threes on their support, elliptic cones as cone records (condim 4 / 6: a head and a
continuation record); single +-1 entry rows stay rows. Worlds it can't hold (too many rows or
records, supports past HK) go to solver_cb or solver_fused.
"""

import os

import warp as wp

from mujoco_warp._src import types
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import taped

_ON = os.environ.get("MJW_CE", "1") == "1"
NCS = 64  # record slots per world (solver_cn: a 7-bit count)
_RUN = 12  # longest run of one object's rows (pyramidal condim 6: 10)

_T_CF = int(types.ConstraintType.CONTACT_FRICTIONLESS)
_T_CE = int(types.ConstraintType.CONTACT_ELLIPTIC)


@wp.func_native("return __popcll(x);")
def _popc(x: wp.uint64) -> int: ...


@cache_kernel
def _rows_kernel(sparse: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def rows(
    # In:
    ncs: int,
    hk: int,
    # Data in:
    nefc_in: wp.array[int],
    contact_dim_in: wp.array[int],
    contact_friction_in: wp.array[types.vec5],
    efc_type_in: wp.array2d[int],
    efc_id_in: wp.array2d[int],
    efc_J_rownnz_in: wp.array2d[int],
    efc_J_rowadr_in: wp.array2d[int],
    efc_J_colind_in: wp.array3d[int],
    efc_J_in: wp.array3d[float],
    # Out:
    hcount_out: wp.array[int],
    hmeta_out: wp.array2d[wp.vec4],
    hmask_out: wp.array2d[wp.uint64],
    hJ_out: wp.array2d[float],
    rowcode_out: wp.array2d[int],
    hcone_out: wp.array2d[wp.vec4],
  ):
    w, r = wp.tid()
    if r == 0 and nefc_in[w] > efc_type_in.shape[1]:  # (rows past njmax dropped, e.g. a truncated cone: the fallback)
      wp.atomic_add(hcount_out, w, ncs + 1)
    if r >= wp.min(nefc_in[w], efc_type_in.shape[1]):
      return
    t = efc_type_in[w, r]
    oid = efc_id_in[w, r]
    contact = t >= _T_CF
    # the row's place in its object's run of rows
    j = int(0)
    while j < _RUN and r - j - 1 >= 0 and efc_type_in[w, r - j - 1] == t and efc_id_in[w, r - j - 1] == oid:
      j += 1
    n = int(1)
    while n < 3 and r + n < nefc_in[w] and efc_type_in[w, r + n] == t and efc_id_in[w, r + n] == oid:
      n += 1
    single = not contact and j == 0 and n == 1
    nnz = int(0)
    c0 = int(-1)
    v0 = float(0.0)
    if wp.static(sparse):
      nnz = efc_J_rownnz_in[w, r]
      if nnz > 0:
        c0 = efc_J_colind_in[w, 0, efc_J_rowadr_in[w, r]]
        v0 = efc_J_in[w, 0, efc_J_rowadr_in[w, r]]
    else:
      for k in range(efc_J_in.shape[2]):
        v = efc_J_in[w, r, k]
        if v != 0.0:
          if nnz == 0:
            c0 = k
            v0 = v
          nnz += 1
    if single and nnz == 1 and (v0 == 1.0 or v0 == -1.0):
      rowcode_out[w, r] = wp.where(v0 > 0.0, -1, -65) - c0
      return
    rowcode_out[w, r] = 1
    if j % 3 != 0:  # (the record of the run's row r - j % 3)
      return
    meta = wp.vec4(float(r), float(n), -1.0, -1.0)
    ntot = n  # (rows written: a cone of condim 4 / 6 takes a head and a continuation record)
    cone = False
    fr = types.vec5(0.0)
    if t == _T_CE:
      if j > 0:
        return
      dim = contact_dim_in[oid]
      if dim >= 3:
        cone = True
        ntot = dim
        fr = contact_friction_in[oid]
        meta = wp.vec4(float(r), 3.0, fr[0], fr[1])
    if r + ntot > wp.min(nefc_in[w], efc_type_in.shape[1]):  # (a cone cut by njmax: its world falls back)
      return
    # the rows' support: the union of their entries
    mask = wp.uint64(0)
    for i in range(ntot):
      if wp.static(sparse):
        adr = efc_J_rowadr_in[w, r + i]
        for q in range(efc_J_rownnz_in[w, r + i]):
          if efc_J_in[w, 0, adr + q] != 0.0:
            mask = mask | (wp.uint64(1) << wp.uint64(efc_J_colind_in[w, 0, adr + q]))
      else:
        for k in range(efc_J_in.shape[2]):
          if efc_J_in[w, r + i, k] != 0.0:
            mask = mask | (wp.uint64(1) << wp.uint64(k))
    nsup = _popc(mask)
    if nsup > hk:
      wp.atomic_add(hcount_out, w, ncs + 1)
      return
    nslot = wp.where(ntot > 3, 2, 1)
    c = wp.atomic_add(hcount_out, w, nslot)
    if c + nslot > ncs:
      return
    # zeros past the rows' entries up to the quads the solve reads (and the one past them its unconditional
    # gather may index)
    nz = wp.min(hk, (nsup + 4) // 4 * 4)
    for i in range(3 * nslot):
      for k in range(nz):
        hJ_out[w, c * 3 * hk + i * hk + k] = 0.0
    for i in range(ntot):
      base = c * 3 * hk  # (rows past 3: the next slot's)
      if wp.static(sparse):
        adr = efc_J_rowadr_in[w, r + i]
        for q in range(efc_J_rownnz_in[w, r + i]):
          v = efc_J_in[w, 0, adr + q]
          if v != 0.0:
            col = wp.uint64(efc_J_colind_in[w, 0, adr + q])
            hJ_out[w, base + i * hk + _popc(mask & ((wp.uint64(1) << col) - wp.uint64(1)))] = v
      else:
        pos = int(0)
        for k in range(efc_J_in.shape[2]):
          if (mask >> wp.uint64(k)) & wp.uint64(1) != wp.uint64(0):
            hJ_out[w, base + i * hk + pos] = efc_J_in[w, r + i, k]
            pos += 1
    hmeta_out[w, c] = meta
    hmask_out[w, c] = mask
    if cone:
      hcone_out[w, c] = wp.vec4(fr[2], fr[3], fr[4], wp.where(ntot > 3, float(c + 1), -1.0))
    if ntot > 3:
      hmeta_out[w, c + 1] = wp.vec4(float(r + 3), float(ntot - 3), -2.0, float(c))
      hmask_out[w, c + 1] = mask

  return rows


def hk_of(m: types.Model) -> int:
  from mujoco_warp._src import constraint  # noqa: PLC0415

  hk = max(constraint._CONTACT_K[id(m.body_tree)][0], constraint._ROW_K.get(id(m.body_tree), 0))
  return (hk + 3) // 4 * 4  # (whole float4 quads per row: solver_cn JV4)


def _fallback_solver(m: types.Model, d: types.Data):
  from mujoco_warp._src import solver_cb  # noqa: PLC0415
  from mujoco_warp._src import solver_fused  # noqa: PLC0415

  if solver_cb.supported(m, d, min_nv=1):
    return "cb"
  if solver_fused.supported(m, d):
    return "fused"
  return None


def supported(m: types.Model, d: types.Data) -> bool:
  from mujoco_warp._src import constraint  # noqa: PLC0415
  from mujoco_warp._src import solver  # noqa: PLC0415

  return (
    _ON
    and solver._FUSED
    and d.qacc.device.is_cuda
    and not taped()
    and m.opt.solver == types.SolverType.NEWTON
    and 0 < m.nv <= 40
    and not (m.opt.enableflags & types.EnableBit.SLEEP)
    and m.opt.integrator != types.IntegratorType.DISCRETE
    and m.opt.noslip_iterations == 0
    and not m.opt.deterministic
    and not m.nflex
    and id(m.body_tree) in constraint._CONTACT_K
    and id(m.body_tree) in constraint._ROW_K
    and hk_of(m) <= 32
    and _fallback_solver(m, d) is not None
  )


def preferred(m: types.Model, d: types.Data) -> bool:
  """Elliptic models, and pyramidal ones the contact records (solver_c) can't take."""
  if not supported(m, d):
    return False
  if m.opt.cone == types.ConeType.ELLIPTIC:
    return True
  from mujoco_warp._src import constraint  # noqa: PLC0415
  from mujoco_warp._src import solver_c  # noqa: PLC0415

  maxcondim = constraint._CONTACT_K[id(m.body_tree)][1]
  return not (solver_c._fb_static_safe(m) and m.is_sparse and maxcondim <= 3)


_BUF = {}


def solve(m: types.Model, d: types.Data, prof: wp.array | None = None):
  from mujoco_warp._src import smooth  # noqa: PLC0415
  from mujoco_warp._src import solver_c  # noqa: PLC0415
  from mujoco_warp._src import solver_cb  # noqa: PLC0415
  from mujoco_warp._src import solver_cn  # noqa: PLC0415
  from mujoco_warp._src import solver_fused  # noqa: PLC0415

  hk = hk_of(m)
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
      wp.zeros((d.nworld, d.njmax), dtype=int, device=dev),
      wp.zeros((d.nworld, NCS), dtype=wp.vec4, device=dev),
    )
  hcount, hmeta, hmask, hJ, fallback, any_fallback, rowcode, hcone = _BUF[key][1:]
  hcount.zero_()
  any_fallback.zero_()
  wp.launch(
    _rows_kernel(m.is_sparse),
    dim=(d.nworld, d.njmax),
    inputs=[
      NCS,
      hk,
      d.nefc,
      d.contact.dim,
      d.contact.friction,
      d.efc.type,
      d.efc.id,
      d.efc.J_rownnz,
      d.efc.J_rowadr,
      d.efc.J_colind,
      d.efc.J,
    ],
    outputs=[hcount, hmeta, hmask, hJ, rowcode, hcone],
  )
  warmstart = not (m.opt.disableflags & types.DisableBit.WARMSTART)
  nr = min(solver_c.NR_MAX, (d.njmax + 31) // 32 * 32)
  run_qs = not smooth.skip_qacc_smooth(m, d)
  ell = 2 if m.opt.cone == types.ConeType.ELLIPTIC else 1
  solver_cn.launch(
    m,
    d,
    nr,
    hk,
    NCS,
    warmstart,
    run_qs,
    (hcount, hmeta, hmask, hJ),
    NCS,
    fallback,
    any_fallback,
    None,
    prof,
    ell=ell,
    rowcode=rowcode,
    hcone=hcone,
  )
  # fallback worlds: the other worlds' blocks exit at once (a conditional node is a full barrier)
  if _fallback_solver(m, d) == "cb":
    solver_cb.solve(m, d, worlds=fallback)
  else:
    solver_fused.solve_fused(m, d, worlds=fallback, order=False)
  if getattr(d, "_warm_done", False):  # (the fallback worlds' warmstart changed)
    wp.copy(d.qacc_warmstart, d.qacc)
