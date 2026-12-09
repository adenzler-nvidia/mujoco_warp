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

from mujoco_warp._src import fastpath
from mujoco_warp._src import types
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import taped

_ON = os.environ.get("MJW_CE", "1") == "1"
NCS = 64  # record slots per world (solver_cn: a 7-bit count)
NV_MAX = int(os.environ.get("MJW_CE_NV_MAX", "64"))  # (solver_cn: two dofs per lane, 64-bit supports)
_ELL_NV_MAX = int(os.environ.get("MJW_CE_ELL_NV_MAX", "40"))  # (elliptic models past this: solver_cb)
_RUN = 12  # longest run of one object's rows (pyramidal condim 6: 10)

_T_CF = int(types.ConstraintType.CONTACT_FRICTIONLESS)
_T_CE = int(types.ConstraintType.CONTACT_ELLIPTIC)


@wp.func_native("return __popcll(x);")
def _popc(x: wp.uint64) -> int: ...


@wp.func_native("""
const unsigned lo = (unsigned)x, hi = (unsigned)(x >> 32);
const int plo = __popc(lo);
return e < plo ? __fns(lo, 0, e + 1) : 32 + __fns(hi, 0, e - plo + 1);""")
def _select(x: wp.uint64, e: int) -> int: ...


@wp.func_native("return __shfl_sync(0xffu << (threadIdx.x & 24), v, 0, 8);")
def _grp_bcast(v: int) -> int: ...


_CL = 8  # lanes per contact (an aligned part of a warp)


_CREC = os.environ.get("MJW_CE_CREC", "1") == "1"  # (contact records from the kinematics, not from the rows)


@cache_kernel
def _contact_records_kernel(elliptic: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def contact_records(
    # Model:
    body_rootid: wp.array[int],
    body_weldid: wp.array[int],
    body_dofmask: wp.array[wp.uint64],
    geom_bodyid: wp.array[int],
    # Data in:
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    nacon_in: wp.array[int],
    contact_pos_in: wp.array[wp.vec3],
    contact_frame_in: wp.array[wp.mat33],
    contact_friction_in: wp.array[types.vec5],
    contact_dim_in: wp.array[int],
    contact_geom_in: wp.array[wp.vec2i],
    contact_efc_address_in: wp.array2d[int],
    contact_worldid_in: wp.array[int],
    # In:
    ncs: int,
    hk: int,
    # Out:
    hcount_out: wp.array[int],
    hmeta_out: wp.array2d[wp.vec4],
    hmask_out: wp.array2d[wp.uint64],
    hJ_out: wp.array2d[float],
    hcone_out: wp.array2d[wp.vec4],
  ):
    """A contact's records from its frame and the bodies' dofs (_efc_contact_*'s rows, no efc.J)."""
    tid = wp.tid()
    conid = tid // _CL
    lane = tid % _CL
    if conid >= wp.min(nacon_in[0], contact_dim_in.shape[0]):  # (uniform in the group)
      return
    r0 = contact_efc_address_in[conid, 0]
    if r0 < 0:
      return
    w = contact_worldid_in[conid]
    dim = contact_dim_in[conid]
    ndim = dim
    if wp.static(not elliptic):
      ndim = wp.where(dim == 1, 1, 2 * (dim - 1))
    if contact_efc_address_in[conid, ndim - 1] < 0:  # (rows cut by njmax: the fallback)
      if lane == 0:
        wp.atomic_add(hcount_out, w, ncs + 1)
      return
    geom = contact_geom_in[conid]
    b1 = body_weldid[geom_bodyid[geom[0]]]
    b2 = body_weldid[geom_bodyid[geom[1]]]
    mask = body_dofmask[b1] ^ body_dofmask[b2]
    nsup = _popc(mask)
    if nsup > hk:
      if lane == 0:
        wp.atomic_add(hcount_out, w, ncs + 1)
      return
    cone = wp.static(elliptic) and dim >= 3
    # (pyramids of condim 1 / 3: frame rows, solver_cn forms the edges; condim 4 / 6: the edges)
    pyr = wp.static(not elliptic) and dim <= 3
    nslot = wp.where(pyr, 1, (ndim + 2) // 3)
    nrec = wp.where(pyr, dim, ndim)  # (rows in the records)
    c = int(0)
    if lane == 0:
      c = wp.atomic_add(hcount_out, w, nslot)
    c = _grp_bcast(c)
    if c + nslot > ncs:
      return
    base = c * 3 * hk
    nz = wp.min(hk, (nsup + 4) // 4 * 4)
    for i in range(3 * nslot):
      for k in range(wp.where(i < nrec, nsup, 0) + lane, nz, _CL):
        hJ_out[w, base + i * hk + k] = 0.0
    frame = contact_frame_in[conid]
    f0 = wp.vec3(frame[0, 0], frame[0, 1], frame[0, 2])
    f1 = wp.vec3(frame[1, 0], frame[1, 1], frame[1, 2])
    f2 = wp.vec3(frame[2, 0], frame[2, 1], frame[2, 2])
    cpos = contact_pos_in[conid]
    fr = contact_friction_in[conid]
    # (a support dof is on one chain: its side's Jacobian, signed, is support.jac_dof's difference)
    o1 = cpos - subtree_com_in[w, body_rootid[b1]]
    o2 = cpos - subtree_com_in[w, body_rootid[b2]]
    m2 = body_dofmask[b2]
    for pos in range(lane, nsup, _CL):
      dof = _select(mask, pos)
      cd = cdof_in[w, dof]
      ang = wp.spatial_top(cd)
      on2 = (m2 >> wp.uint64(dof)) & wp.uint64(1) != wp.uint64(0)
      jp = wp.spatial_bottom(cd) + wp.cross(ang, wp.where(on2, o2, o1))
      dp = wp.where(on2, jp, -jp)
      dr = wp.where(on2, ang, -ang)
      jn = wp.dot(f0, dp)
      if wp.static(elliptic) or pyr:
        hJ_out[w, base + pos] = jn
        if dim > 1:
          hJ_out[w, base + hk + pos] = wp.dot(f1, dp)
          hJ_out[w, base + 2 * hk + pos] = wp.dot(f2, dp)
        if dim > 3:
          hJ_out[w, base + 3 * hk + pos] = wp.dot(f0, dr)
        if dim > 4:
          hJ_out[w, base + 4 * hk + pos] = wp.dot(f1, dr)
          hJ_out[w, base + 5 * hk + pos] = wp.dot(f2, dr)
      else:
        if ndim == 1:
          hJ_out[w, base + pos] = jn
        for dimid in range(ndim):
          if ndim > 1:
            d2 = dimid / 2 + 1
            ji = float(0.0)
            if d2 == 1:
              ji = wp.dot(f1, dp)
            elif d2 == 2:
              ji = wp.dot(f2, dp)
            elif d2 == 3:
              ji = wp.dot(f0, dr)
            elif d2 == 4:
              ji = wp.dot(f1, dr)
            else:
              ji = wp.dot(f2, dr)
            mu = fr[d2 - 1]
            hJ_out[w, base + dimid * hk + pos] = wp.where(dimid % 2 == 0, jn + ji * mu, jn - ji * mu)
    if lane != 0:
      return
    if pyr:
      hmeta_out[w, c] = wp.vec4(float(r0), float(ndim), wp.where(dim > 1, fr[0], 0.0), wp.where(dim > 1, fr[1], 0.0))
    elif cone:
      hmeta_out[w, c] = wp.vec4(float(r0), 3.0, fr[0], fr[1])
      hcone_out[w, c] = wp.vec4(fr[2], fr[3], fr[4], wp.where(dim > 3, float(c + 1), -1.0))
      if dim > 3:
        hmeta_out[w, c + 1] = wp.vec4(float(r0 + 3), float(dim - 3), -2.0, float(c))
    else:
      for sl in range(nslot):
        hmeta_out[w, c + sl] = wp.vec4(float(r0 + 3 * sl), float(wp.min(3, ndim - 3 * sl)), -1.0, -1.0)
    for sl in range(nslot):
      hmask_out[w, c + sl] = mask

  return contact_records


@cache_kernel
def _contact_jac_fill_kernel(elliptic: bool, sparse: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def contact_jac_fill(
    # Model:
    nv: int,
    body_rootid: wp.array[int],
    body_weldid: wp.array[int],
    body_dofmask: wp.array[wp.uint64],
    geom_bodyid: wp.array[int],
    # Data in:
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    nacon_in: wp.array[int],
    contact_pos_in: wp.array[wp.vec3],
    contact_frame_in: wp.array[wp.mat33],
    contact_friction_in: wp.array[types.vec5],
    contact_dim_in: wp.array[int],
    contact_geom_in: wp.array[wp.vec2i],
    contact_efc_address_in: wp.array2d[int],
    contact_worldid_in: wp.array[int],
    efc_J_rownnz_in: wp.array2d[int],
    efc_J_rowadr_in: wp.array2d[int],
    # In:
    fallback_in: wp.array[int],
    # Data out:
    efc_J_colind_out: wp.array3d[int],
    efc_J_out: wp.array3d[float],
  ):
    """The fallback worlds' contact rows of efc.J (lean_jac: _efc_contact_* left them out)."""
    conid = wp.tid()  # (a thread per contact: most worlds have no fallback, their threads exit at once)
    if conid >= wp.min(nacon_in[0], contact_dim_in.shape[0]):
      return
    w = contact_worldid_in[conid]
    if fallback_in[w] == 0:
      return
    dim = contact_dim_in[conid]
    ndim = dim
    if wp.static(not elliptic):
      ndim = wp.where(dim == 1, 1, 2 * (dim - 1))
    geom = contact_geom_in[conid]
    b1 = body_weldid[geom_bodyid[geom[0]]]
    b2 = body_weldid[geom_bodyid[geom[1]]]
    mask = body_dofmask[b1] ^ body_dofmask[b2]
    m2 = body_dofmask[b2]
    nsup = _popc(mask)
    frame = contact_frame_in[conid]
    f0 = wp.vec3(frame[0, 0], frame[0, 1], frame[0, 2])
    f1 = wp.vec3(frame[1, 0], frame[1, 1], frame[1, 2])
    f2 = wp.vec3(frame[2, 0], frame[2, 1], frame[2, 2])
    cpos = contact_pos_in[conid]
    fr = contact_friction_in[conid]
    o1 = cpos - subtree_com_in[w, body_rootid[b1]]
    o2 = cpos - subtree_com_in[w, body_rootid[b2]]
    nk = nsup
    if wp.static(not sparse):
      nk = nv
    for k in range(nk):
      dof = k
      on = True
      if wp.static(sparse):
        dof = _select(mask, k)
      else:
        on = (mask >> wp.uint64(k)) & wp.uint64(1) != wp.uint64(0)
      dp = wp.vec3(0.0)
      dr = wp.vec3(0.0)
      if on:
        cd = cdof_in[w, dof]
        ang = wp.spatial_top(cd)
        on2 = (m2 >> wp.uint64(dof)) & wp.uint64(1) != wp.uint64(0)
        jp = wp.spatial_bottom(cd) + wp.cross(ang, wp.where(on2, o2, o1))
        dp = wp.where(on2, jp, -jp)
        dr = wp.where(on2, ang, -ang)
      jn = wp.dot(f0, dp)
      for dimid in range(ndim):
        row = contact_efc_address_in[conid, dimid]
        if row < 0:
          continue
        j = float(0.0)
        if wp.static(elliptic):
          if dimid == 0:
            j = jn
          elif dimid == 1:
            j = wp.dot(f1, dp)
          elif dimid == 2:
            j = wp.dot(f2, dp)
          elif dimid == 3:
            j = wp.dot(f0, dr)
          elif dimid == 4:
            j = wp.dot(f1, dr)
          else:
            j = wp.dot(f2, dr)
        else:
          j = jn
          if ndim > 1:
            d2 = dimid / 2 + 1
            ji = float(0.0)
            if d2 == 1:
              ji = wp.dot(f1, dp)
            elif d2 == 2:
              ji = wp.dot(f2, dp)
            elif d2 == 3:
              ji = wp.dot(f0, dr)
            elif d2 == 4:
              ji = wp.dot(f1, dr)
            else:
              ji = wp.dot(f2, dr)
            mu = fr[d2 - 1]
            j = wp.where(dimid % 2 == 0, jn + ji * mu, jn - ji * mu)
        if wp.static(sparse):
          q = efc_J_rowadr_in[w, row] + efc_J_rownnz_in[w, row] - 1 - k  # (_efc_contact_fused: descending dofs)
          efc_J_colind_out[w, 0, q] = dof
          efc_J_out[w, 0, q] = j
        else:
          efc_J_out[w, row, dof] = j

  return contact_jac_fill


_LEAN_JAC = os.environ.get("MJW_CE_LEANJ", "1") == "1"


def lean_jac(m: types.Model, d: types.Data) -> bool:
  """Lean: the contact rows skip efc.J (records come from the kinematics, the fallback fills it)."""
  from mujoco_warp._src import smooth  # noqa: PLC0415

  return (
    _LEAN_JAC
    and _CREC
    and smooth._LEAN
    and getattr(d, "_in_forward", False)  # (a solve follows: make_constraint alone keeps efc.J)
    and getattr(m, "_body_dofmask", None) is not None
    and not m.nacttrnbody
    and not m.nflex
    and not m.flg_surfacevel
    and m.opt.noslip_iterations == 0
    and preferred(m, d)
  )


@cache_kernel
def _rows_kernel(sparse: bool, crec: bool = False):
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
    if wp.static(crec):  # (contact rows: their records, a fallback without one)
      if contact:
        rowcode_out[w, r] = 1
        return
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
    # zeros past the entries up to the quads the solve reads (and the one past them its
    # unconditional gather may index)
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


def fill_contact_jac(m: types.Model, d: types.Data, worlds: wp.array):
  """The contact rows' efc.J of the listed worlds (a lean step left them to the record solve)."""
  wp.launch(
    _contact_jac_fill_kernel(m.opt.cone == types.ConeType.ELLIPTIC, m.is_sparse),
    dim=d.naconmax,
    inputs=[
      m.nv,
      m.body_rootid,
      m.body_weldid,
      m._body_dofmask,
      m.geom_bodyid,
      d.subtree_com,
      d.cdof,
      d.nacon,
      d.contact.pos,
      d.contact.frame,
      d.contact.friction,
      d.contact.dim,
      d.contact.geom,
      d.contact.efc_address,
      d.contact.worldid,
      d.efc.J_rownnz,
      d.efc.J_rowadr,
      worlds,
    ],
    outputs=[d.efc.J_colind, d.efc.J],
  )


def _fallback_solver(m: types.Model, d: types.Data):
  from mujoco_warp._src import solver_cb  # noqa: PLC0415
  from mujoco_warp._src import solver_fused  # noqa: PLC0415

  if solver_cb.supported(m, d, min_nv=1, dense=True):
    return "cb"
  if solver_fused.supported(m, d):
    return "fused"
  return None


def supported(m: types.Model, d: types.Data) -> bool:
  if fastpath.generic_only(m):
    return False
  from mujoco_warp._src import constraint  # noqa: PLC0415
  from mujoco_warp._src import solver  # noqa: PLC0415

  return (
    _ON
    and solver._FUSED
    and d.qacc.device.is_cuda
    and not taped()
    and m.opt.solver == types.SolverType.NEWTON
    and 0 < m.nv <= NV_MAX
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
    # (past 40 dofs, cones refactoring every iteration, solver_cb's multi-warp factor is faster on
    # Blackwell: two_humanoids elliptic (54 dofs) 3.86M steps/s there vs 3.36M here; +10% on L40S)
    from mujoco_warp._src import solver_cb  # noqa: PLC0415

    return m.nv <= _ELL_NV_MAX or not solver_cb.supported(m, d)
  from mujoco_warp._src import constraint  # noqa: PLC0415
  from mujoco_warp._src import solver_c  # noqa: PLC0415
  from mujoco_warp._src import solver_fused  # noqa: PLC0415

  maxcondim = constraint._CONTACT_K[id(m.body_tree)][1]
  return not (solver_c.records_safe(m) and m.is_sparse and maxcondim <= 3 and solver_fused.hand_supported(m, d))


_BUF = {}
_LIST = os.environ.get("MJW_CE_LIST", "1") == "1"
_LIST_BLOCKS = int(os.environ.get("MJW_CE_LIST_BLOCKS", "4"))  # (per SM)
_LIST_BUF = {}


def _list(d: types.Data):
  key = id(d.qacc)
  if key not in _LIST_BUF or _LIST_BUF[key][0] is not d.qacc:
    _LIST_BUF[key] = (d.qacc, wp.empty(d.nworld, dtype=int, device=d.qacc.device), wp.zeros(1, dtype=int, device=d.qacc.device))
  return _LIST_BUF[key][1:]


@wp.kernel(enable_backward=False)
def _fb_list(fallback_in: wp.array[int], list_out: wp.array[int], count_out: wp.array[int]):
  w = wp.tid()
  if fallback_in[w] != 0:
    list_out[wp.atomic_add(count_out, 0, 1)] = w


def _buffers(m: types.Model, d: types.Data):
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
  return _BUF[key][1:]


def solve(m: types.Model, d: types.Data, prof: wp.array | None = None):
  from mujoco_warp._src import smooth  # noqa: PLC0415
  from mujoco_warp._src import solver_c  # noqa: PLC0415
  from mujoco_warp._src import solver_cb  # noqa: PLC0415
  from mujoco_warp._src import solver_cn  # noqa: PLC0415
  from mujoco_warp._src import solver_fused  # noqa: PLC0415

  hk = hk_of(m)
  hcount, hmeta, hmask, hJ, fallback, any_fallback, rowcode, hcone = _buffers(m, d)
  hcount.zero_()
  any_fallback.zero_()
  crec = _CREC and getattr(m, "_body_dofmask", None) is not None and m.nv <= 64
  if crec:
    wp.launch(
      _contact_records_kernel(m.opt.cone == types.ConeType.ELLIPTIC),
      dim=d.naconmax * _CL,
      inputs=[
        m.body_rootid,
        m.body_weldid,
        m._body_dofmask,
        m.geom_bodyid,
        d.subtree_com,
        d.cdof,
        d.nacon,
        d.contact.pos,
        d.contact.frame,
        d.contact.friction,
        d.contact.dim,
        d.contact.geom,
        d.contact.efc_address,
        d.contact.worldid,
        NCS,
        hk,
      ],
      outputs=[hcount, hmeta, hmask, hJ, hcone],
    )
  wp.launch(
    _rows_kernel(m.is_sparse, crec),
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
  if lean_jac(m, d):
    fill_contact_jac(m, d, fallback)
  if _fallback_solver(m, d) == "cb":
    if _LIST:  # (a list of the fallback worlds: few blocks, not a block per world that exits)
      lst, cnt = _list(d)
      cnt.zero_()
      wp.launch(_fb_list, dim=d.nworld, inputs=[fallback], outputs=[lst, cnt])
      nb = max(1, min(d.nworld, _LIST_BLOCKS * d.qacc.device.sm_count))
      solver_cb.solve(m, d, wlist=(lst, cnt, nb))
    else:
      solver_cb.solve(m, d, worlds=fallback)
  else:
    solver_fused.solve_fused(m, d, worlds=fallback, order=False)
  if getattr(d, "_warm_done", False):  # (the fallback worlds' warmstart changed)
    wp.copy(d.qacc_warmstart, d.qacc)
