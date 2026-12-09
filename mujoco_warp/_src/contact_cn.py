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

"""Experiment: constraint._efc_contact_fused's slim path (pyramidal, Newton, lean records) as native CUDA.

Same lane groups (8 lanes per contact), reservations and outputs. The rows of a contact are frame 0 +- mu_i frame i, so
their J qvel comes from the three frame projections.
"""

import os

import warp as wp

from mujoco_warp._src import fastpath
from mujoco_warp._src import types
from mujoco_warp._src.warp_util import cache_kernel

_NATIVE = os.environ.get("MJW_CF_NATIVE", "1") == "1"
_LEANROWS = os.environ.get("MJW_CF_LEANROWS", "1") == "1"
_NL = int(os.environ.get("MJW_CF_NL", "8"))
_BAKE = os.environ.get("MJW_CF_BAKE", "1") == "1"  # experiment
_LEANREC = os.environ.get("MJW_CF_LEANREC", "1") == "1"
_NP_LEAN = os.environ.get("MJW_NP_LEAN", "1") == "1"
_PREC = os.environ.get("MJW_CF_PREC", "1") == "1"
_JU = os.environ.get("MJW_CF_JU", "1") == "1" and os.environ.get("MJW_CF_PADJ", "1") == "1"  # (QJ0 rides on JU)


def _dofl_on():
  from mujoco_warp._src import constraint  # noqa: PLC0415

  return constraint._DOFL and _JU


_HOIST = (
  os.environ.get("MJW_CF_HOIST", "0") == "1"
)  # experiment (slower: 80 registers)  # experiment: static pair records (io m._contact_prec)


def np_lean(m: types.Model, d: types.Data) -> bool:
  """Lean: the narrowphase skips contact friction / solref / solimp / addresses; this step's native rows need none."""
  if fastpath.generic_only(m) or not fastpath.default_mixing(m):
    return False
  from mujoco_warp._src import constraint  # noqa: PLC0415
  from mujoco_warp._src import smooth  # noqa: PLC0415

  hand = constraint.hand_mode(m, d)
  return (
    _NP_LEAN
    and _NATIVE
    and constraint._CF_SLIM
    and smooth.lean_of(m)
    and _LEANROWS
    and hand == (True, True)
    and m.opt.cone == types.ConeType.PYRAMIDAL
    and not m.flg_adhesion
    and getattr(m, "_geom_pair_table", None) is not None
    and (m.nsensor == 0 or bool(m.opt.disableflags & types.DisableBit.SENSOR))
    and _native_solve_follows(m, d)
  )


@wp.kernel(enable_backward=False)
def _leanrec_fallback_rows(
  ct_pyramidal: int,
  ct_frictionless: int,
  fallback_in: wp.array[int],
  hcount_in: wp.array[int],
  hmeta_in: wp.array2d[wp.vec4],
  hmask_in: wp.array2d[wp.uint64],
  efc_type_out: wp.array2d[int],
  efc_id_out: wp.array2d[int],
  efc_frictionloss_out: wp.array2d[float],
  efc_J_rowadr_out: wp.array2d[int],
  efc_J_rownnz_out: wp.array2d[int],
):
  # LEANREC: the record rows' fields contact_cn left out, for the worlds the fallback solve takes
  w, q = wp.tid()
  c = q // 4
  i = q - 4 * c
  if fallback_in[w] == 0 or c >= wp.min(hcount_in[w], hmeta_in.shape[1]):
    return
  meta = hmeta_in[w, c]
  if i >= int(meta[1]):
    return
  r = int(meta[0]) + i
  ext = _rec_ext(hmeta_in, w, c)
  rownnz = _popc64(hmask_in[w, c])
  efc_frictionloss_out[w, r] = 0.0
  efc_type_out[w, r] = wp.where((ext[1] >> 28) == 1, ct_frictionless, ct_pyramidal)
  efc_id_out[w, r] = ext[1] & 0x0FFFFFFF
  efc_J_rowadr_out[w, r] = ext[0] + i * rownnz
  efc_J_rownnz_out[w, r] = rownnz


@wp.func_native(
  "const char* p = (const char*)&hmeta.data[0] + (size_t)w * hmeta.strides[0] + (size_t)c * hmeta.strides[1];"
  "return wp::vec2i(*(const int*)(p + 24), *(const int*)(p + 28));"
)
def _rec_ext(hmeta: wp.array2d[wp.vec4], w: int, c: int) -> wp.vec2i: ...


@wp.func_native("return __popcll(x);")
def _popc64(x: wp.uint64) -> int: ...


@wp.kernel(enable_backward=False)
def _leanrec_fallback_rows_list(
  nb: int,
  ct_pyramidal: int,
  ct_frictionless: int,
  list_in: wp.array[int],
  count_in: wp.array[int],
  hcount_in: wp.array[int],
  hmeta_in: wp.array2d[wp.vec4],
  hmask_in: wp.array2d[wp.uint64],
  efc_type_out: wp.array2d[int],
  efc_id_out: wp.array2d[int],
  efc_frictionloss_out: wp.array2d[float],
  efc_J_rowadr_out: wp.array2d[int],
  efc_J_rownnz_out: wp.array2d[int],
):
  b, lane = wp.tid()
  k = b
  while k < count_in[0]:
    w = list_in[k]
    nc = wp.min(hcount_in[w], hmeta_in.shape[1])
    q = lane
    while q < 4 * nc:
      c = q // 4
      i = q - 4 * c
      meta = hmeta_in[w, c]
      if i < int(meta[1]):
        r = int(meta[0]) + i
        ext = _rec_ext(hmeta_in, w, c)
        rownnz = _popc64(hmask_in[w, c])
        efc_frictionloss_out[w, r] = 0.0
        efc_type_out[w, r] = wp.where((ext[1] >> 28) == 1, ct_frictionless, ct_pyramidal)
        efc_id_out[w, r] = ext[1] & 0x0FFFFFFF
        efc_J_rowadr_out[w, r] = ext[0] + i * rownnz
        efc_J_rownnz_out[w, r] = rownnz
      q += 32
    k += nb


def fallback_rows_list(m: types.Model, d: types.Data, lst: wp.array, count: wp.array, nb: int):
  """fallback_rows for the worlds lst[:count[0]], nb blocks of 32 (nothing to do: they exit at once)."""
  from mujoco_warp._src import constraint  # noqa: PLC0415

  hand = constraint.contact_hand(m, d)
  wp.launch_tiled(
    _leanrec_fallback_rows_list,
    dim=nb,
    inputs=[
      nb,
      int(types.ConstraintType.CONTACT_PYRAMIDAL),
      int(types.ConstraintType.CONTACT_FRICTIONLESS),
      lst,
      count,
      hand[0],
      hand[1],
      hand[2],
    ],
    outputs=[d.efc.type, d.efc.id, d.efc.frictionloss, d.efc.J_rowadr, d.efc.J_rownnz],
    block_dim=32,
  )


def fallback_rows(m: types.Model, d: types.Data, fallback: wp.array, max_blocks: int = 0):
  """For the worlds in fallback: the record rows' fields a LEANREC contact_cn left out (solver_c's fallback branch)."""
  from mujoco_warp._src import constraint  # noqa: PLC0415

  hand = constraint.contact_hand(m, d)
  wp.launch(
    _leanrec_fallback_rows,
    dim=(d.nworld, 4 * constraint.HAND_NCS),
    inputs=[
      int(types.ConstraintType.CONTACT_PYRAMIDAL),
      int(types.ConstraintType.CONTACT_FRICTIONLESS),
      fallback,
      hand[0],
      hand[1],
      hand[2],
    ],
    outputs=[d.efc.type, d.efc.id, d.efc.frictionloss, d.efc.J_rowadr, d.efc.J_rownnz],
    max_blocks=max_blocks,
  )


def _native_solve_follows(m: types.Model, d: types.Data) -> bool:
  from mujoco_warp._src import constraint  # noqa: PLC0415
  from mujoco_warp._src import solver_c  # noqa: PLC0415

  return (
    getattr(d, "_in_forward", False)
    and solver_c.supported(m, d)
    and solver_c._NATIVE
    and m.nv <= 40
    and not constraint.crows_active(m, d)
    and d.njmax > 0
    and not (m.opt.disableflags & types.DisableBit.CONSTRAINT)
    and m.opt.noslip_iterations == 0
  )  # experiment: lanes per contact (4, 8)


_SRC = r"""
#define NL {NL}
#define PADJ {PADJ}
#define NTHBIT {NTHBIT}
#define CDOF2 {CDOF2}
#define NPLEAN {NPLEAN}
#define PREC {PREC}
#define ATOM2 {ATOM2}
#define HGEO {HGEO}
#define HDOFL {HDOFL}
#define NTH2 {NTH2}
#define POW2 {POW2}
#define QJ0 {QJ0}
#define JU {JU}
#define MINMU {MINMU}f
#define LEANREC {LEANREC}
#define NLB {NLB}
#define LEANROWS {LEANROWS}
#define HK {HK}
#define CON_CONSTRAINT {CON_CONSTRAINT}
#define T_PYR {T_PYR}
#define T_FL {T_FL}
#define MINVAL {MINVAL}f
#define MINIMP {MINIMP}f
#define MAXIMP {MAXIMP}f
#define DSBL_REFSAFE {DSBL_REFSAFE}
#define A1(T, a, i) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0]))
#define A2(T, a, i, j) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1]))
#define A3(T, a, i, j, k) \
  (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1] + (size_t)(k) * (a).strides[2]))
const int lane = tid & (NL - 1);
const unsigned gm = ((1u << NL) - 1u) << (threadIdx.x & (32 - NL));
const int ncon = min(nacon_in.data[0], naconmax);
for (int conid = tid >> NLB; conid < ncon; conid += per_pass) {{
  const float incl = A1(float, includemargin_in, conid);
  const float pos = A1(float, dist_in, conid) - incl;
  if (!(A1(int, type_in, conid) & CON_CONSTRAINT) || !(pos < 0.f)) {{
#if NPLEAN  // (the narrowphase left the addresses to us)
    for (int dim = lane; dim < efc_address_out.shape[1]; dim += NL) A2(int, efc_address_out, conid, dim) = -1;
#endif
    continue;
  }}
  const int condim = A1(int, dim_in, conid);
  const int ndim = condim == 1 ? 1 : 2 * (condim - 1);
  const int w = A1(int, worldid_in, conid);
  const int* gg = &A1(int, geom_in, conid);
#if PREC  // (the pair's static handles in one 48-byte record: io m._contact_prec)
  const int4* rp_ = reinterpret_cast<const int4*>(&A2(int, prec, gg[0] * ngeom_t + gg[1], 0));
  const int4 ra_ = rp_[0], rb_ = rp_[1], rc_ = rp_[2];
  const int gb1 = ra_.x, gb2 = ra_.y, body1 = ra_.z, body2 = ra_.w;
#else
  const int gb1 = A1(int, geom_bodyid, gg[0]), gb2 = A1(int, geom_bodyid, gg[1]);
  const int body1 = A1(int, body_weldid, gb1), body2 = A1(int, body_weldid, gb2);
#endif
#if NPLEAN
  // collision_core.contact_material_params (geom pairs only: np_lean): friction[0], solref, solimp
  float pf0, psr[2], psi[5];
#if PREC
  const int pid = rb_.z;
#else
  const int pid = A1(int, geom_pair_table, gg[0] * ngeom_t + gg[1]);
#endif
  if (pid >= 0) {{  // an explicit pair's parameters (contact_material_params' pairid > -1 branch)
    pf0 = fmaxf(MINMU, A2(float, pair_friction, w % pair_friction.shape[0], pid));
    const float* r = &A2(float, pair_solref, w % pair_solref.shape[0], pid);
    psr[0] = r[0];
    psr[1] = r[1];
    const float* im = &A2(float, pair_solimp, w % pair_solimp.shape[0], pid);
    for (int q = 0; q < 5; q++) psi[q] = im[q];
  }} else {{
    const int g1 = gg[0], g2 = gg[1];
    const int fr = w % geom_friction.shape[0];
    const int rf = w % geom_solref.shape[0], im = w % geom_solimp.shape[0];
    const int p1 = A1(int, geom_priority, g1), p2 = A1(int, geom_priority, g2);
    const float f1 = A2(float, geom_friction, fr, g1), f2 = A2(float, geom_friction, fr, g2);
    float mix;
    if (p1 > p2) {{ mix = 1.f; pf0 = f1; }}
    else if (p2 > p1) {{ mix = 0.f; pf0 = f2; }}
    else {{
      mix = 0.5f;
      pf0 = fmaxf(f1, f2);
    }}
    pf0 = fmaxf(MINMU, pf0);
    const float* r1 = &A2(float, geom_solref, rf, g1);
    const float* r2 = &A2(float, geom_solref, rf, g2);
    if (p1 != p2) {{  // (the higher-priority geom's solref, as mj_contactParam)
      const float* rw = p1 > p2 ? r1 : r2;
      psr[0] = rw[0];
      psr[1] = rw[1];
    }} else if (r1[0] > 0.f && r2[0] > 0.f) {{
      psr[0] = mix * r1[0] + (1.f - mix) * r2[0];
      psr[1] = mix * r1[1] + (1.f - mix) * r2[1];
    }} else {{
      psr[0] = fminf(r1[0], r2[0]);
      psr[1] = fminf(r1[1], r2[1]);
    }}
    const float* i1 = &A2(float, geom_solimp, im, g1);
    const float* i2 = &A2(float, geom_solimp, im, g2);
    for (int q = 0; q < 5; q++) psi[q] = mix * i1[q] + (1.f - mix) * i2[q];
  }}
#endif

  // the support: the dofs on exactly one of the two chains (ancestor dof masks), ascending
#if PREC
  const unsigned long long smask = (unsigned long long)(unsigned)rc_.x | ((unsigned long long)(unsigned)rc_.y << 32);
  const unsigned long long bm2 = (unsigned long long)(unsigned)rc_.z | ((unsigned long long)(unsigned)rc_.w << 32);
#else
  const unsigned long long bm2 = A1(unsigned long long, body_dofmask, body2);
  const unsigned long long smask = A1(unsigned long long, body_dofmask, body1) ^ bm2;
#endif
  const int rownnz = __popcll(smask);

  // storage, rows, record slot (constraint._reserve_efc_nnz; no jtdaj: the fused solvers do not read it)
  int rowadr = 0, base = 0, hs = -1;
  bool nnz_bad = false;
#if ATOM2  // (storage and rows reserved at once, lanes 0 and 1; storage overflow leaves the rows inert)
  {{
    const int nr0 = min(ndim, njmax - nefc_out.data[w]);
    int v = 0;
    if (lane == 0 && nr0 > 0) v = atomicAdd(&efc_nnz_out.data[w], nr0 * rownnz);
    if (lane == 1) v = atomicAdd(&nefc_out.data[w], ndim);
    rowadr = __shfl_sync(gm, v, 0, NL);
    base = __shfl_sync(gm, v, 1, NL);
    nnz_bad = nr0 > 0 && rowadr + nr0 * rownnz > njmax_nnz;
    if (lane == 0 && !nnz_bad && base + ndim <= njmax) {{
      hs = atomicAdd(&hcount_out.data[w], 1);
      if (hs >= hncs || rownnz > HK) hs = -1;
    }}
  }}
  if (0) {{
#else
  if (lane == 0) {{
#endif
    const int nr = min(ndim, njmax - nefc_out.data[w]);
    if (nr > 0) {{
      rowadr = atomicAdd(&efc_nnz_out.data[w], nr * rownnz);
      if (rowadr + nr * rownnz > njmax_nnz) rowadr = -1;
    }}
    if (rowadr >= 0) {{
      base = atomicAdd(&nefc_out.data[w], ndim);
      if (base + ndim <= njmax) {{
        hs = atomicAdd(&hcount_out.data[w], 1);
        if (hs >= hncs || rownnz > HK) hs = -1;
      }}
    }}
  }}
  rowadr = __shfl_sync(gm, rowadr, 0, NL);
  base = __shfl_sync(gm, base, 0, NL);
  hs = __shfl_sync(gm, hs, 0, NL);
  if (nnz_bad) {{  // (ATOM2: rows taken without J storage: inert, no contact address)
    const int nb_ = min(ndim, njmax - base);
    for (int dim = lane; dim < efc_address_out.shape[1]; dim += NL) A2(int, efc_address_out, conid, dim) = -1;
    for (int dim = lane; dim < nb_; dim += NL) {{
      A2(int, J_rowadr_out, w, base + dim) = 0;
      A2(int, J_rownnz_out, w, base + dim) = 0;
      A2(float, D_out, w, base + dim) = 0.f;
      A2(float, aref_out, w, base + dim) = 0.f;
      A2(int, type_out, w, base + dim) = T_PYR;
      A2(int, id_out, w, base + dim) = conid;
      A2(float, frictionloss_out, w, base + dim) = 0.f;
    }}
    continue;
  }}
  if (rowadr < 0) {{
    for (int dim = lane; dim < ndim; dim += NL) A2(int, efc_address_out, conid, dim) = -1;
    continue;
  }}
  if (base + ndim > njmax) {{  // (constraint._reject_contact_efc: a contact straddling njmax is dropped whole)
    for (int dim = lane; dim < efc_address_out.shape[1]; dim += NL) A2(int, efc_address_out, conid, dim) = -1;
    for (int dim = lane; dim < njmax - base; dim += NL) {{
      A2(int, J_rownnz_out, w, base + dim) = 0;
      A2(int, J_rowadr_out, w, base + dim) = njmax_nnz;
      A2(float, D_out, w, base + dim) = 0.f;
      A2(float, aref_out, w, base + dim) = 0.f;
      A2(int, type_out, w, base + dim) = -1;
      A2(int, id_out, w, base + dim) = -1;
    }}
    continue;
  }}
  const int nrow = ndim;
#if NPLEAN
  for (int dim = ndim + lane; dim < efc_address_out.shape[1]; dim += NL) A2(int, efc_address_out, conid, dim) = -1;
#endif
  for (int dim = lane; dim < ndim; dim += NL) {{
    const int efcid = base + dim;
    if (dim < nrow) {{
      A2(int, efc_address_out, conid, dim) = efcid;
      if (!(LEANREC && hs >= 0)) {{  // (LEANREC: a record's layout fields only for a fallback world: solver_cn)
        A2(int, J_rowadr_out, w, efcid) = rowadr + dim * rownnz;
        A2(int, J_rownnz_out, w, efcid) = rownnz;
      }}
    }} else {{
      A2(int, efc_address_out, conid, dim) = -1;
    }}
  }}

  // Jacobian: lane k the nonzeros k, k + NL, ...; a dof of the merged chain is on exactly one body's chain
  const float* P = &A1(float, pos_in, conid);
  const float* F = &A2(float, frame_in, conid, 0);
#if NPLEAN
  const float mu1 = condim > 1 ? pf0 : 0.f, mu2 = mu1;  // (friction = (f0, f0, ...): pyramidal condim 3)
#else
  const float mu1 = condim > 1 ? A2(float, friction2d_in, conid, 0) : 0.f;
  const float mu2 = condim > 1 ? A2(float, friction2d_in, conid, 1) : 0.f;
#endif
#if PREC
  const float* c1 = &A2(float, subtree_com_in, w, rb_.x);
  const float* c2 = &A2(float, subtree_com_in, w, rb_.y);
#else
  const float* c1 = &A2(float, subtree_com_in, w, A1(int, body_rootid, body1));
  const float* c2 = &A2(float, subtree_com_in, w, A1(int, body_rootid, body2));
#endif
  float a0 = 0.f, a1 = 0.f, a2 = 0.f;
  float b0 = 0.f, b1 = 0.f, b2 = 0.f;  // (QJ0: J qacc_warmstart, the solve's first residual)
#if NTHBIT  // (the kc-th dof of the chain mask directly, no bit walks)
  auto nth = [](unsigned long long mk, int n) {{
    const unsigned lo = (unsigned)mk;
    const int pl = __popc(lo);
#if NTH2  // (MJW_CF_NTH2: the n-th set bit by a popc bisection, no __fns)
    unsigned x = n < pl ? lo : (unsigned)(mk >> 32);
    int k = n < pl ? n : n - pl, pos = n < pl ? 0 : 32, c;
    c = __popc(x & 0xffffu); if (k >= c) {{ k -= c; x >>= 16; pos += 16; }}
    c = __popc(x & 0xffu); if (k >= c) {{ k -= c; x >>= 8; pos += 8; }}
    c = __popc(x & 0xfu); if (k >= c) {{ k -= c; x >>= 4; pos += 4; }}
    c = __popc(x & 0x3u); if (k >= c) {{ k -= c; x >>= 2; pos += 2; }}
    return pos + (k >= (int)(x & 1u) ? 1 : 0);
#else
    return n < pl ? (int)__fns(lo, 0, n + 1) : 32 + (int)__fns((unsigned)(mk >> 32), 0, n - pl + 1);
#endif
  }};
#else
  unsigned long long rest = smask;
  for (int q = 0; q < lane && rest; q++) rest &= rest - 1;  // this lane's first entry
#endif
  // (PADJ: a record's frame rows in full, zeros past the support, each sector by one store: no partial sectors)
#if JU && PADJ  // (record contacts: the HK / NL entries' loads first, all in flight, then their rows)
  if (hs >= 0) {{
    constexpr int NU = (HK + NL - 1) / NL;
    float cdu[NU][6], qvu[NU], qau[NU];
    int dofu[NU];
#pragma unroll
    for (int u = 0; u < NU; u++) {{
      const int kc = lane + u * NL;
      dofu[u] = -1;
      qvu[u] = 0.f;
      qau[u] = 0.f;
      for (int q = 0; q < 6; q++) cdu[u][q] = 0.f;
      if (kc < rownnz) {{
        const int dof = nth(smask, kc);
        dofu[u] = dof;
        const float2* cd2 = reinterpret_cast<const float2*>(&A2(float, cdof_in, w, dof));
        const float2 ca = cd2[0], cb = cd2[1], cc = cd2[2];
        cdu[u][0] = ca.x; cdu[u][1] = ca.y; cdu[u][2] = cb.x; cdu[u][3] = cb.y; cdu[u][4] = cc.x; cdu[u][5] = cc.y;
        qvu[u] = A2(float, qvel_in, w, dof);
        if (QJ0) qau[u] = A2(float, qacc0_in, w, dof);
      }}
    }}
#pragma unroll
    for (int u = 0; u < NU; u++) {{
      const int kc = lane + u * NL;
      if (kc >= HK) break;
      float j0 = 0.f, j1 = 0.f, j2 = 0.f;
      if (dofu[u] >= 0) {{
        const float* cd = cdu[u];
        const bool on2 = (bm2 >> dofu[u]) & 1ull;
        const float* c = on2 ? c2 : c1;
        const float o0 = P[0] - c[0], o1 = P[1] - c[1], o2 = P[2] - c[2];
        const float sg = on2 ? 1.f : -1.f;
        const float jp0 = sg * (cd[3] + cd[1] * o2 - cd[2] * o1);
        const float jp1 = sg * (cd[4] + cd[2] * o0 - cd[0] * o2);
        const float jp2 = sg * (cd[5] + cd[0] * o1 - cd[1] * o0);
        j0 = F[0] * jp0 + F[1] * jp1 + F[2] * jp2;
        if (condim > 1) {{
          j1 = F[3] * jp0 + F[4] * jp1 + F[5] * jp2;
          j2 = F[6] * jp0 + F[7] * jp1 + F[8] * jp2;
        }}
        a0 += j0 * qvu[u];
        a1 += j1 * qvu[u];
        a2 += j2 * qvu[u];
        b0 += j0 * qau[u];
        b1 += j1 * qau[u];
        b2 += j2 * qau[u];
      }}
      float* hj = &A2(float, hJ_out, w, hs * 3 * HK + kc);
      hj[0] = j0;
      hj[HK] = j1;
      hj[2 * HK] = j2;
    }}
#if HDOFL  // (the support's dofs as bytes, ascending, 0 past the support: the solve's J v without bit walks), 16-byte stores
    {{
      static_assert(HK % 16 == 0 && NL % 4 == 0, "HDOFL: whole 16-byte words");
      unsigned wv[NU];
#pragma unroll
      for (int u = 0; u < NU; u++) {{
        const unsigned b = dofu[u] >= 0 ? (unsigned)dofu[u] : 0u;
        unsigned x = 0u;
#pragma unroll
        for (int t = 0; t < 4; t++) x |= (__shfl_sync(gm, b, (lane & ~3) + t, NL) & 255u) << (8 * t);
        wv[u] = x;
      }}
#pragma unroll
      for (int q4 = 0; q4 < HK / 16; q4++) {{
        unsigned qw[4];
#pragma unroll
        for (int t = 0; t < 4; t++) qw[t] = __shfl_sync(gm, wv[(16 * q4 + 4 * t) / NL], (16 * q4 + 4 * t) % NL, NL);
        if (lane == 0)
          reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&A2(float, hgeo_out, w, 0)) + hs * HK)[q4] =
            make_uint4(qw[0], qw[1], qw[2], qw[3]);
      }}
    }}
#endif
  }} else
#endif
  for (int kc = lane, kmax = (PADJ && hs >= 0) ? HK : rownnz; kc < kmax; kc += NL) {{  // kc: ascending index, nnz: the (descending) sparse order
    float j0 = 0.f, j1 = 0.f, j2 = 0.f;
    if (kc < rownnz) {{
      const int nnz = rownnz - 1 - kc;
#if NTHBIT
      const int dof = nth(smask, kc);
#else
      const int dof = __ffsll((long long)rest) - 1;
      for (int q = 0; q < NL && rest; q++) rest &= rest - 1;
#endif
#if CDOF2  // (a cdof row: 24 bytes, 8-byte aligned)
      const float2* cd2 = reinterpret_cast<const float2*>(&A2(float, cdof_in, w, dof));
      const float2 ca = cd2[0], cb = cd2[1], cc = cd2[2];
      const float cd[6] = {{ca.x, ca.y, cb.x, cb.y, cc.x, cc.y}};
#else
      const float* cd = &A2(float, cdof_in, w, dof);  // (angular, linear)
#endif
      const bool on2 = (bm2 >> dof) & 1ull;
      const float* c = on2 ? c2 : c1;
      const float o0 = P[0] - c[0], o1 = P[1] - c[1], o2 = P[2] - c[2];
      const float sg = on2 ? 1.f : -1.f;
      const float jp0 = sg * (cd[3] + cd[1] * o2 - cd[2] * o1);
      const float jp1 = sg * (cd[4] + cd[2] * o0 - cd[0] * o2);
      const float jp2 = sg * (cd[5] + cd[0] * o1 - cd[1] * o0);
      j0 = F[0] * jp0 + F[1] * jp1 + F[2] * jp2;
      if (condim > 1) {{
        j1 = F[3] * jp0 + F[4] * jp1 + F[5] * jp2;
        j2 = F[6] * jp0 + F[7] * jp1 + F[8] * jp2;
      }}
      const float qv = A2(float, qvel_in, w, dof);
      a0 += j0 * qv;
      a1 += j1 * qv;
      a2 += j2 * qv;
      if (hs < 0) {{
        for (int dimid = 0; dimid < nrow; dimid++) {{
          float J = j0;
          if (condim > 1) {{
            const float t = dimid < 2 ? j1 * mu1 : j2 * mu2;
            J = (dimid & 1) ? j0 - t : j0 + t;
          }}
          const int sp = rowadr + dimid * rownnz + nnz;
          A3(int, J_colind_out, w, 0, sp) = dof;
          A3(float, J_out, w, 0, sp) = J;
        }}
      }}
    }}
    if (hs >= 0) {{  // (one store per sector of the frame rows: the support's entries and the zeros after them)
      float* hj = &A2(float, hJ_out, w, hs * 3 * HK + kc);
      hj[0] = j0;
      hj[HK] = j1;
      hj[2 * HK] = j2;
    }}
  }}
  for (int o = NL / 2; o > 0; o >>= 1) {{
    a0 += __shfl_xor_sync(gm, a0, o, NL);
    a1 += __shfl_xor_sync(gm, a1, o, NL);
    a2 += __shfl_xor_sync(gm, a2, o, NL);
#if QJ0
    b0 += __shfl_xor_sync(gm, b0, o, NL);
    b1 += __shfl_xor_sync(gm, b1, o, NL);
    b2 += __shfl_xor_sync(gm, b2, o, NL);
#endif
  }}
#if QJ0
  if (hs >= 0 && lane == NL - 1) *reinterpret_cast<float4*>(&A2(float, hjq_out, w, 4 * hs)) = make_float4(b0, b1, b2, 0.f);
#endif
#if HGEO && !HDOFL
  if (hs >= 0 && lane >= 2 && lane < 7) {{  // (the slot's geometry: the solve's J' f from cdof, MJW_CN_JTF2)
    const float o1x = P[0] - c1[0], o1y = P[1] - c1[1], o1z = P[2] - c1[2];
    const float o2x = P[0] - c2[0], o2y = P[1] - c2[1], o2z = P[2] - c2[2];
    float4 v;
    if (lane == 2) v = make_float4(F[0], F[1], F[2], F[3]);
    else if (lane == 3) v = make_float4(F[4], F[5], F[6], F[7]);
    else if (lane == 4) v = make_float4(F[8], o1x, o1y, o1z);
    else if (lane == 5) v = make_float4(o2x, o2y, o2z, __int_as_float((int)(bm2 & 0xffffffffull)));
    else v = make_float4(__int_as_float((int)(bm2 >> 32)), 0.f, 0.f, 0.f);
    reinterpret_cast<float4*>(&A2(float, hgeo_out, w, hs * 20))[lane - 2] = v;
  }}
#endif
  if (hs >= 0 && lane < 2) {{  // the slot's 32-byte record (meta, mask) by one store
    float4* dst;
    float4 v;
    if (lane == 0) {{
      dst = &A2(float4, hmeta_out, w, hs);
      v = make_float4((float)base, (float)nrow, mu1, mu2);
    }} else {{
      dst = (float4*)&A2(unsigned long long, hmask_out, w, hs);
      v = make_float4(__int_as_float((int)(smask & 0xffffffffull)), __int_as_float((int)(smask >> 32)),
                      __int_as_float(rowadr), __int_as_float(conid | (condim << 28)));
    }}
    *dst = v;
  }}

  // rows (constraint._efc_row, _contact_kbimp; not discrete)
  const float dt = A1(float, opt_timestep, w % opt_timestep.shape[0]);
  const float iri = A1(float, opt_impratio_invsqrt, w % opt_impratio_invsqrt.shape[0]);
  const int bw = w % body_invweight0.shape[0];
  float invw = A2(float, body_invweight0, bw, gb1) + A2(float, body_invweight0, bw, gb2);
  if (condim > 1) {{
#if NPLEAN
    const float f0 = pf0;
#else
    const float f0 = A1(float, friction_in, conid);
#endif
    invw = invw + f0 * f0 * invw;
    invw = invw * 2.f * f0 * f0 * iri * iri;
  }}
#if NPLEAN
  const float* sr = psr;
  const float* si = psi;
#else
  const float* sr = &A1(float, solref_in, conid);
  const float* si = &A1(float, solimp_in, conid);
#endif
  float timeconst = sr[0];
  const float dampratio = sr[1];
  if (!(disableflags & DSBL_REFSAFE)) timeconst = fmaxf(timeconst, 2.f * dt);
  const float dmin = fminf(fmaxf(si[0], MINIMP), MAXIMP), dmax = fminf(fmaxf(si[1], MINIMP), MAXIMP);
  const float width = fmaxf(MINVAL, si[2]), mid = fminf(fmaxf(si[3], MINIMP), MAXIMP), power = fmaxf(1.f, si[4]);
  const float dmax_sq = dmax * dmax;
  const float k = sr[0] <= 0.f ? -sr[0] / fmaxf(MINVAL, dmax_sq)
                               : 1.f / fmaxf(MINVAL, dmax_sq * timeconst * timeconst * dampratio * dampratio);
  const float b = sr[1] <= 0.f ? -sr[1] / fmaxf(MINVAL, dmax) : 2.f / fmaxf(MINVAL, dmax * timeconst);
  const float imp_x = fabsf(pos) / width;
  float imp;
  if (dmin == dmax || si[2] <= MINVAL) imp = 0.5f * (dmin + dmax);
  else if (imp_x <= 0.f) imp = dmin;
  else if (imp_x >= 1.f) imp = dmax;
  else if (power == 1.f) imp = dmin + imp_x * (dmax - dmin);
#if POW2  // (MJW_CF_POW2: the common power 2 without powf)
  else if (power == 2.f && imp_x <= mid) imp = fminf(fmaxf(dmin + (imp_x * imp_x / mid) * (dmax - dmin), dmin), dmax);
  else if (power == 2.f) {{
    const float u = 1.f - imp_x;
    imp = fminf(fmaxf(dmin + (1.f - (u * u / (1.f - mid))) * (dmax - dmin), dmin), dmax);
  }}
#endif
  else if (imp_x <= mid) imp = fminf(fmaxf(dmin + (1.f / powf(mid, power - 1.f)) * powf(imp_x, power) * (dmax - dmin), dmin), dmax);
  else imp = fminf(fmaxf(dmin + (1.f - (1.f / powf(1.f - mid, power - 1.f)) * powf(1.f - imp_x, power)) * (dmax - dmin), dmin), dmax);
  const float D = 1.f / fmaxf(invw * (1.f - imp) / imp, MINVAL);
  const int type = condim == 1 ? T_FL : T_PYR;
  for (int dimid = lane; dimid < nrow; dimid += NL) {{
    const int efcid = base + dimid;
    float jqv = a0;
    if (condim > 1) {{
      const float t = dimid < 2 ? a1 * mu1 : a2 * mu2;
      jqv = (dimid & 1) ? a0 - t : a0 + t;
    }}
#if !LEANROWS
    A2(float, Jqvel_out, w, efcid) = jqv;
    A2(float, pos_out, w, efcid) = pos + incl;
    A2(float, margin_out, w, efcid) = incl;
    A2(float, vel_out, w, efcid) = jqv;
#endif
    A2(float, D_out, w, efcid) = D;
    A2(float, aref_out, w, efcid) = -k * imp * pos - b * jqv;
    if (LEANREC && hs >= 0) continue;
    A2(int, type_out, w, efcid) = type;
    A2(int, id_out, w, efcid) = conid;
    A2(float, frictionloss_out, w, efcid) = 0.f;
  }}
}}
"""


def _hoist(src: str) -> str:
  """The rows' parameters and the contact's geometry loads ahead of the reservations (in flight during the atomics)."""
  a = src.index("  // rows (constraint._efc_row")
  b = src.index("  for (int dimid = lane; dimid < nrow; dimid += NL) {{", a)
  rows = src[a:b]
  src = src[:a] + src[b:]
  pre = (
    rows
    + """  float P[3], F[9], c1[3], c2[3];
  {{
    const float* P_ = &A1(float, pos_in, conid);
    const float* F_ = &A2(float, frame_in, conid, 0);
#if PREC
    const float* c1_ = &A2(float, subtree_com_in, w, rb_.x);
    const float* c2_ = &A2(float, subtree_com_in, w, rb_.y);
#else
    const float* c1_ = &A2(float, subtree_com_in, w, A1(int, body_rootid, body1));
    const float* c2_ = &A2(float, subtree_com_in, w, A1(int, body_rootid, body2));
#endif
    for (int q = 0; q < 3; q++) {{ P[q] = P_[q]; c1[q] = c1_[q]; c2[q] = c2_[q]; }}
    for (int q = 0; q < 9; q++) F[q] = F_[q];
  }}
"""
  )
  k = src.index("  // storage, rows, record slot")
  src = src[:k] + pre + src[k:]
  for old in (
    "  const float* P = &A1(float, pos_in, conid);\n",
    "  const float* F = &A2(float, frame_in, conid, 0);\n",
  ):
    assert src.count(old) == 1, old
    src = src.replace(old, "")
  i = src.index("#if PREC\n  const float* c1 = &A2(float, subtree_com_in, w, rb_.x);")
  j = src.index("#endif\n", i) + len("#endif\n")
  return src[:i] + src[j:]


@cache_kernel
def _contact_rows_native(
  hk: int,
  lean_rows: bool = False,
  nl: int = 8,
  leanrec: bool = False,
  nplean: bool = False,
  layout: tuple = (),
  prec_on: bool = False,
  hgeo_on: bool = False,
  qj0_on: bool = False,
):
  src = _hoist(_SRC) if _HOIST else _SRC
  src = src.format(
    HK=hk,
    NL=nl,
    PADJ=int(os.environ.get("MJW_CF_PADJ", "1") == "1"),
    NTHBIT=int(os.environ.get("MJW_CF_NTHBIT", "1") == "1"),
    CDOF2=int(os.environ.get("MJW_CF_CDOF2", "1") == "1"),
    NPLEAN=int(nplean),
    PREC=int(prec_on),
    ATOM2=int(os.environ.get("MJW_CF_ATOM2", "0") == "1"),
    HGEO=int(hgeo_on),
    HDOFL=int(hgeo_on and _dofl_on()),
    NTH2=int(os.environ.get("MJW_CF_NTH2", "1") == "1"),
    POW2=int(os.environ.get("MJW_CF_POW2", "1") == "1"),
    QJ0=int(qj0_on),
    JU=int(os.environ.get("MJW_CF_JU", "1") == "1"),
    MINMU=repr(float(types.MJ_MINMU)),
    LEANREC=int(leanrec),
    NLB=nl.bit_length() - 1,
    LEANROWS=int(lean_rows),
    CON_CONSTRAINT=int(types.ContactType.CONSTRAINT),
    T_PYR=int(types.ConstraintType.CONTACT_PYRAMIDAL),
    T_FL=int(types.ConstraintType.CONTACT_FRICTIONLESS),
    MINVAL=repr(float(types.MJ_MINVAL)),
    MINIMP=repr(float(types.MJ_MINIMP)),
    MAXIMP=repr(float(types.MJ_MAXIMP)),
    DSBL_REFSAFE=int(types.DisableBit.REFSAFE),
  )
  if layout:
    from mujoco_warp._src import kin_cn  # noqa: PLC0415

    src = kin_cn._bake(src, layout)

  @wp.func_native(src)
  def rows(
    tid: int,
    opt_timestep: wp.array[float],
    disableflags: int,
    opt_impratio_invsqrt: wp.array[float],
    body_rootid: wp.array[int],
    body_weldid: wp.array[int],
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    body_invweight0: wp.array2d[wp.vec2],
    body_dofmask: wp.array[wp.uint64],
    geom_bodyid: wp.array[int],
    qvel_in: wp.array2d[float],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    njmax: int,
    njmax_nnz: int,
    naconmax: int,
    nacon_in: wp.array[int],
    dist_in: wp.array[float],
    dim_in: wp.array[int],
    includemargin_in: wp.array[float],
    worldid_in: wp.array[int],
    geom_in: wp.array[wp.vec2i],
    type_in: wp.array[int],
    pos_in: wp.array[wp.vec3],
    frame_in: wp.array2d[wp.vec3],
    friction2d_in: wp.array2d[float],
    friction_in: wp.array[types.vec5],
    solref_in: wp.array[wp.vec2],
    solimp_in: wp.array[types.vec5],
    per_pass: int,
    nefc_out: wp.array[int],
    efc_address_out: wp.array2d[int],
    J_rownnz_out: wp.array2d[int],
    J_rowadr_out: wp.array2d[int],
    J_colind_out: wp.array3d[int],
    J_out: wp.array3d[float],
    Jqvel_out: wp.array2d[float],
    type_out: wp.array2d[int],
    id_out: wp.array2d[int],
    pos_out: wp.array2d[float],
    margin_out: wp.array2d[float],
    D_out: wp.array2d[float],
    vel_out: wp.array2d[float],
    aref_out: wp.array2d[float],
    frictionloss_out: wp.array2d[float],
    efc_nnz_out: wp.array[int],
    hcount_out: wp.array[int],
    hmeta_out: wp.array2d[wp.vec4],
    hmask_out: wp.array2d[wp.uint64],
    hJ_out: wp.array2d[float],
    hncs: int,
    geom_priority: wp.array[int],
    geom_friction: wp.array2d[wp.vec3],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[types.vec5],
    geom_pair_table: wp.array[int],
    ngeom_t: int,
    pair_friction: wp.array2d[types.vec5],
    pair_solref: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[types.vec5],
    prec: wp.array2d[int],
    hgeo_out: wp.array2d[float],
    qacc0_in: wp.array2d[float],
    hjq_out: wp.array2d[float],
  ): ...

  @wp.kernel(module="unique", enable_backward=False, grid_stride=False)
  def kernel(
    opt_timestep: wp.array[float],
    disableflags: int,
    opt_impratio_invsqrt: wp.array[float],
    body_rootid: wp.array[int],
    body_weldid: wp.array[int],
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    body_invweight0: wp.array2d[wp.vec2],
    body_dofmask: wp.array[wp.uint64],
    geom_bodyid: wp.array[int],
    qvel_in: wp.array2d[float],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    njmax: int,
    njmax_nnz: int,
    naconmax: int,
    nacon_in: wp.array[int],
    dist_in: wp.array[float],
    dim_in: wp.array[int],
    includemargin_in: wp.array[float],
    worldid_in: wp.array[int],
    geom_in: wp.array[wp.vec2i],
    type_in: wp.array[int],
    pos_in: wp.array[wp.vec3],
    frame_in: wp.array2d[wp.vec3],
    friction2d_in: wp.array2d[float],
    friction_in: wp.array[types.vec5],
    solref_in: wp.array[wp.vec2],
    solimp_in: wp.array[types.vec5],
    per_pass: int,
    nefc_out: wp.array[int],
    efc_address_out: wp.array2d[int],
    J_rownnz_out: wp.array2d[int],
    J_rowadr_out: wp.array2d[int],
    J_colind_out: wp.array3d[int],
    J_out: wp.array3d[float],
    Jqvel_out: wp.array2d[float],
    type_out: wp.array2d[int],
    id_out: wp.array2d[int],
    pos_out: wp.array2d[float],
    margin_out: wp.array2d[float],
    D_out: wp.array2d[float],
    vel_out: wp.array2d[float],
    aref_out: wp.array2d[float],
    frictionloss_out: wp.array2d[float],
    efc_nnz_out: wp.array[int],
    hcount_out: wp.array[int],
    hmeta_out: wp.array2d[wp.vec4],
    hmask_out: wp.array2d[wp.uint64],
    hJ_out: wp.array2d[float],
    hncs: int,
    geom_priority: wp.array[int],
    geom_friction: wp.array2d[wp.vec3],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[types.vec5],
    geom_pair_table: wp.array[int],
    ngeom_t: int,
    pair_friction: wp.array2d[types.vec5],
    pair_solref: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[types.vec5],
    prec: wp.array2d[int],
    hgeo_out: wp.array2d[float],
    qacc0_in: wp.array2d[float],
    hjq_out: wp.array2d[float],
  ):
    tid = wp.tid()
    rows(
      tid,
      opt_timestep,
      disableflags,
      opt_impratio_invsqrt,
      body_rootid,
      body_weldid,
      body_dofnum,
      body_dofadr,
      body_invweight0,
      body_dofmask,
      geom_bodyid,
      qvel_in,
      subtree_com_in,
      cdof_in,
      njmax,
      njmax_nnz,
      naconmax,
      nacon_in,
      dist_in,
      dim_in,
      includemargin_in,
      worldid_in,
      geom_in,
      type_in,
      pos_in,
      frame_in,
      friction2d_in,
      friction_in,
      solref_in,
      solimp_in,
      per_pass,
      nefc_out,
      efc_address_out,
      J_rownnz_out,
      J_rowadr_out,
      J_colind_out,
      J_out,
      Jqvel_out,
      type_out,
      id_out,
      pos_out,
      margin_out,
      D_out,
      vel_out,
      aref_out,
      frictionloss_out,
      efc_nnz_out,
      hcount_out,
      hmeta_out,
      hmask_out,
      hJ_out,
      hncs,
      geom_priority,
      geom_friction,
      geom_solref,
      geom_solimp,
      geom_pair_table,
      ngeom_t,
      pair_friction,
      pair_solref,
      pair_solimp,
      prec,
      hgeo_out,
      qacc0_in,
      hjq_out,
    )

  return kernel


def launch(m: types.Model, d: types.Data, hk: int, per_pass: int, efc_nnz, frame2d, friction2d, hand, hncs: int, dim: int):
  # lean (MJW_CF_LEANROWS): no efc pos / margin / vel / Jqvel for the contact rows (no solver reads them; sensors can)
  lean_rows = _LEANROWS and (m.nsensor == 0 or bool(m.opt.disableflags & types.DisableBit.SENSOR))
  # lean: a record contact's type / id / frictionloss / J layout only for a world the native solve hands to the fallback
  leanrec = _LEANREC and lean_rows and _native_solve_follows(m, d)
  d._leanrec = leanrec
  nplean = bool(getattr(d, "_np_lean", False))  # (this step's narrowphase left contact parameters / addresses to us)
  d._np_lean = False
  d._hgeo_ok = d._hjq_ok = False
  from mujoco_warp._src import contact_cw  # noqa: PLC0415

  if contact_cw.applicable(m, d, hk, nplean):  # (experiment: a warp per world, no atomics)
    contact_cw.launch(m, d, hk, efc_nnz, frame2d, hand, hncs, lean_rows, leanrec)
    return
  prec = getattr(m, "_contact_prec", None) if _PREC else None
  from mujoco_warp._src import constraint  # noqa: PLC0415

  hgeo = constraint.contact_geo(m, d)
  d._hgeo_ok = hgeo is not None
  hjq = constraint.contact_jq0(m, d) if _JU else None
  d._hjq_ok = hjq is not None
  kernel = _contact_rows_native(hk, lean_rows, _NL, leanrec, nplean, (), prec is not None, hgeo is not None, hjq is not None)
  args = [
    m.opt.timestep,
    int(m.opt.disableflags),
    m.opt.impratio_invsqrt,
    m.body_rootid,
    m.body_weldid,
    m.body_dofnum,
    m.body_dofadr,
    m.body_invweight0,
    m._body_dofmask,
    m.geom_bodyid,
    d.qvel,
    d.subtree_com,
    d.cdof,
    d.njmax,
    d.njmax_nnz,
    d.naconmax,
    d.nacon,
    d.contact.dist,
    d.contact.dim,
    d.contact.includemargin,
    d.contact.worldid,
    d.contact.geom,
    d.contact.type,
    d.contact.pos,
    frame2d,
    friction2d,
    d.contact.friction,
    d.contact.solref,
    d.contact.solimp,
    per_pass,
    d.nefc,
    d.contact.efc_address,
    d.efc.J_rownnz,
    d.efc.J_rowadr,
    d.efc.J_colind,
    d.efc.J,
    d.efc.Jqvel,
    d.efc.type,
    d.efc.id,
    d.efc.pos,
    d.efc.margin,
    d.efc.D,
    d.efc.vel,
    d.efc.aref,
    d.efc.frictionloss,
    efc_nnz,
    *hand,
    hncs,
    m.geom_priority,
    m.geom_friction,
    m.geom_solref,
    m.geom_solimp,
    getattr(m, "_geom_pair_table", None),
    m.ngeom,
    m.pair_friction,
    m.pair_solref,
    m.pair_solimp,
    prec,
    hgeo,
    d.qacc_warmstart if hjq is not None else None,
    hjq,
  ]
  if _BAKE:  # (array layouts as compile-time constants, kin_cn._bake)
    from mujoco_warp._src import kin_cn  # noqa: PLC0415

    kernel = _contact_rows_native(
      hk,
      lean_rows,
      _NL,
      leanrec,
      nplean,
      kin_cn.layout_of(kernel, args),
      prec is not None,
      hgeo is not None,
      hjq is not None,
    )
  wp.launch(kernel, dim=dim // 8 * _NL, inputs=args)
