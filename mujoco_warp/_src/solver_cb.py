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
"""Newton solve for up to NV_MAX dofs, a few warps per world, on the generic sparse rows.

The Hessian's factor is a packed lower triangle in shared memory, kept within each row's envelope (its first
nonzero column): M and the rows couple only the trees they touch, so decoupled trees (islands) factor as
separate blocks in lockstep and coupled ones as one larger block, with no change of code path. Rows that change
state after the first factorization update the factor (rank 1) instead of refactoring it.
"""

import os

import numpy as np
import warp as wp

from mujoco_warp._src import types
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import taped

NV_MAX = int(os.environ.get("MJW_CB_NV_MAX", "512"))  # (and the per-dof vectors fit the static shared memory)
NJ_MAX = int(os.environ.get("MJW_CB_NJ_MAX", "1024"))  # (rows per lane in registers: at most 4 with 8 warps)
_ON = os.environ.get("MJW_CB", "1") == "1"
_MIN_NV = int(os.environ.get("MJW_CB_MIN_NV", "41"))  # (below: the native and fused solves)
_LS_MAX = 40
_PREFER = os.environ.get("MJW_CB_PREFER", "0") == "1"  # (experiment: models with rows the native solve can't take; myoarm +34%)
_NWARP = int(os.environ.get("MJW_CB_WARPS", "0"))  # (warps per world; 0: _nwarp)


def _vec_bytes(nv: int, njmax: int, ell: bool) -> int:
  """Static shared memory besides the factor (the per-dof vectors, the elliptic rows, the rest)."""
  return 4 * ((14 + _nwarp(njmax)) * nv + 4 * njmax * ell + _SPF * (not _UPD) * _CAP * nv) + 1024


def _cap_env(nv: int, njmax: int, ell: bool, envcap: int) -> int:
  """The factor's shared capacity within the 48 KB static limit (1: the factor in global scratch)."""
  return envcap if 4 * envcap + _vec_bytes(nv, njmax, ell) <= 48 * 1024 else 1


_GROW = os.environ.get("MJW_CB_GROW", "1") == "1"
# the factor's pointer: "dup" the code after it twice, shared and global (per world); "spill" shared, the worlds
# whose envelope exceeds it in a second launch; "gen" one generic pointer (generic loads throughout)
_SL = os.environ.get("MJW_CB_SL", "dup")
_SLS = _SL == "spill"
_SPF = os.environ.get("MJW_CB_SPF", "0") == "1"  # experiment: the leaf-first sparse factor (elimination-tree levels)
_JTFF = os.environ.get("MJW_CB_JTFF", "1") == "1"  # (J' f over the warp's rows' entries flattened)
_ENVSCAN = os.environ.get("MJW_CB_ENVSCAN", "1") == "1"  # (the envelope's blocks and offsets by warp scans)
_ROWB = os.environ.get("MJW_CB_ROWB", "1") == "1"  # (the rows balanced over the warps)
_HSHFL = os.environ.get("MJW_CB_HSHFL", "1") == "1"  # (H from a row's entries loaded once, paired by shuffles)


def _sl_src(sls: bool) -> str:
  head, tail = _SRC.split("@SL@\n")
  if sls:
    return head + (
      "if (sEnv > ENVCAP) {  // (the world goes to the launch with the factor in global scratch)\n"
      "  if (tid == 0) A1(int, spill_list, atomicAdd(&A1(int, spill_count, 0), 1)) = w;\n"
      "  return;\n}\nfloat* const sL = sLe;\n" + tail
    )
  if _SL == "dup":  # (each copy's loads and stores in their own address space)
    return (
      head
      + "if (sEnv <= ENVCAP) {\nfloat* const sL = sLe;\n"
      + tail
      + "} else {\nfloat* const sL = &A2(float, L_scr, w, 0);\n"
      + tail.replace("woodbury_retry", "woodbury_retry_g")
      + "}\n"
    )
  return head + "float* const sL = sEnv <= ENVCAP ? sLe : &A2(float, L_scr, w, 0);\n" + tail


def _smem(nv: int, njmax: int, ell: bool, envcap: int) -> int:
  """The static shared memory (without the M and Jacobian caches), from above: sW1 included, 256 bytes spare."""
  nwarp = _nwarp(njmax)
  spf = _SPF  # (Woodbury's columns in place of the rank-1 updates)
  return (
    4 * (envcap + (14 + nwarp) * nv + 1 + 8 * (_CAP + 1) + 4 * nwarp + 4 + 4 * njmax * ell + spf * (not _UPD) * _CAP * nv)
    + 6
    + 256
  )


def _minb(nv: int, njmax: int, ell: bool, envcap: int) -> int:
  """Worlds per SM: the registers (>= 80 per thread) and the shared memory (100 KB per SM, 1 KB per block)."""
  return min(65536 // (80 * 32 * _nwarp(njmax)), 100 * 1024 // (_smem(nv, njmax, ell, envcap) + 1024))


def _grow_env(nv: int, njmax: int, ell: bool, envcap: int) -> int:
  """The factor's shared capacity grown into the shared memory the worlds per SM leave (coupled trees' envelopes)."""
  b = _minb(nv, njmax, ell, envcap)
  if not _GROW or _CACHE or envcap <= 1 or b < 1:
    return envcap
  room = min(100 * 1024 // b - 1024 - _smem(nv, njmax, ell, envcap), 48 * 1024 - 4 * envcap - _vec_bytes(nv, njmax, ell))
  return min(nv * (nv + 1) // 2, envcap + max(0, room) // 4)


def _nwarp(njmax: int) -> int:
  """Warps per world: 4, 8 above 256 rows (each lane keeps its rows in registers: at most 4 then)."""
  return _NWARP or (8 if njmax > 256 else 4)


# worlds per SM the registers must allow (__launch_bounds__): as many as the shared memory does (-1: that estimate)
_MINB = int(os.environ.get("MJW_CB_MINB", "-1"))
_CAP = int(os.environ.get("MJW_CB_CAP", "8"))  # (changed rows taken by updates of the factor; more refactor)
_UPAR = os.environ.get("MJW_CB_UPAR", "0") == "1"  # experiment (neutral on three_humanoids): side-by-side block updates
_ENVCAP = os.environ.get("MJW_CB_ENV", "1") == "1"  # (the factor packed by its envelope: more worlds per SM)
_UPD = os.environ.get("MJW_CB_UPD", "1") == "1"  # (rank-1 updates of the factor; 0: Woodbury)
_CACHE = os.environ.get("MJW_CB_CACHE", "0") == "1"  # (M and J entries in shared memory: fewer worlds per SM)
_JC = int(os.environ.get("MJW_CB_JC", "1024"))  # (Jacobian entries cached per world; more: global reads)

_SRC = r"""
#define FULL 0xffffffffu
#define NT (32 * NWARP)
#define A1(T, a, i) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0]))
#define A2(T, a, i, j) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1]))
#define A3(T, a, i, j, k) \
  (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1] + (size_t)(k) * (a).strides[2]))
#define TRI(i, j) (sRo[i] + (j))  // (the factor's rows packed by their envelopes)
#define S_SAT @S_SAT@
#define S_QUAD @S_QUAD@
#define S_LNEG @S_LNEG@
#define S_LPOS @S_LPOS@
#define S_CONE @S_CONE@
#define T_ELL @T_ELL@
#define MINVAL @MINVAL@f
#define NOISE_EPS 9.5367432e-7f
const int tid = threadIdx.x, lane = tid & 31, wrp = tid >> 5;
if (world_list.data) __syncthreads();  // (a list: this block's previous world is done with the shared memory)
const int w = world_list.data ? A1(int, world_list, wid) : wid;
if (world_mask.data && !A1(int, world_mask, w)) return;  // (solver_ce: only the native solve's fallback worlds)
long long tp = clock64();
#define PMARK(k) do { if (prof_out.data) { __syncthreads(); long long tn = clock64(); if (tid == 0) A2(long long, prof_out, w, k) += tn - tp; tp = tn; } } while (0)
__shared__ float sLe[ENVCAP];  // (the factor when its envelope fits, else L_scr)
__shared__ int sRo[NV], sEnv;
__shared__ int sNnz, sVo;  // (SPF: the factor's entries, where its values start)
__shared__ float sV[7 * NV];
__shared__ float sY[NV];
__shared__ float sJTFw[NWARP * NV];  // (J' f per warp: its rows without atomics)
__shared__ int sF[NV];
__shared__ float sID[NV];  // (1 / the factor's diagonal)
__shared__ int sCS[NV], sCE[NV];  // (per column its envelope block's first and last column)
__shared__ int sT, sNch;
__shared__ float sRed[4 * NWARP];
__shared__ int sWr[CAP + 1], sWn[CAP + 1], sWa[CAP + 1];  // (the changed rows: index, entries, their start)
__shared__ float sWs[CAP + 1], sWd[CAP + 1];  // (their sign and sqrt(D))
__shared__ float sC[(CAP + 1) * (CAP + 1)];
__shared__ int sZr[CAP + 1], sWz[CAP + 1], sNewc[CAP + 1];  // (cached Z columns' rows; per changed row its column)
__shared__ float sZ[(CAP > 0 && !UPD ? CAP : 1) * NV];
__shared__ float sW1[UPD ? NV : 1];
__shared__ int sUd[CAP + 1], sUf[CAP + 1], sUc[CAP + 1], sU0[CAP + 1], sUe[CAP + 1], sUn, sUm;  // (UPAR: a round's updates)
__shared__ float sUr[2 * (CAP + 1)];
__shared__ float sMv[NMC];  // (M's entries when they fit)
__shared__ float sJv[JC];  // (the world's Jacobian entries when they fit)
__shared__ short sJc[JC];
// (ELL: per row J qacc - aref, J p, its cone coefficient (the normal row: mu, a tangent row: its friction) and D)
__shared__ float sXe[ELL ? NJ : 1], sPe[ELL ? NJ : 1], sCe[ELL ? NJ : 1], sDe[ELL ? NJ : 1];
float* const QACC = sV;
float* const MA = sV + NV;
float* const QSM = sV + 2 * NV;
float* const GRAD = sV + 3 * NV;
float* const P = sV + 4 * NV;
float* const MP = sV + 5 * NV;
float* const JTF = sV + 6 * NV;
float* const Y = sY;
auto wsum = [](float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
  return v;
};
// block sums (uniform results)
auto bsum3 = [&](float a, float b, float c) {
  a = wsum(a); b = wsum(b); c = wsum(c);
  if (lane == 0) { sRed[wrp] = a; sRed[NWARP + wrp] = b; sRed[2 * NWARP + wrp] = c; }
  __syncthreads();
  float3 r = make_float3(0.f, 0.f, 0.f);
  for (int k = 0; k < NWARP; k++) { r.x += sRed[k]; r.y += sRed[NWARP + k]; r.z += sRed[2 * NWARP + k]; }
  __syncthreads();
  return r;
};
auto bsum = [&](float a) { return bsum3(a, 0.f, 0.f).x; };
const int nefc = min(A1(int, nefc_in, w), NJ);
// a thread's rows: ROWB a contiguous run of ceil(nefc / NWARP) per warp (balanced over the warps, coalesced), else
// row r on thread r % NT; a slot past the warp's run gets no row
const int RK = (nefc + NWARP - 1) / NWARP;
#if ROWB
#define RID(t) (lane + 32 * (t) < RK ? wrp * RK + lane + 32 * (t) : (1 << 30))
#else
#define RID(t) (tid + NT * (t))
#endif
const int ne = min(A1(int, ne_in, w), nefc);
const int nf = min(A1(int, nf_in, w), nefc - ne);
const float tol = A1(float, opt_tolerance, w % opt_tolerance.shape[0]);
const float ls_tol = A1(float, opt_ls_tolerance, w % opt_ls_tolerance.shape[0]);
const int lsmax = min(LS_MAX, max(1, opt_ls_iterations));
const int nM = M_hinit_i.shape[0];
// the world's rows: their Jacobian entries in shared memory when they fit (jc), else read from global
#if DENSE
const bool jc = false;
#else
int used = 0;
for (int r = tid; r < nefc; r += NT) used = max(used, A2(int, J_rowadr, w, r) + A2(int, J_rownnz, w, r));
if (tid == 0) sT = 0;
__syncthreads();
atomicMax(&sT, used);
const bool jc = JC > 1 && __syncthreads_and(used <= JC);
const int jused = sT;
if (jc)
  for (int q = tid; q < jused; q += NT) {
    sJv[q] = A3(float, J_in, w, 0, q);
    sJc[q] = (short)A3(int, J_colind, w, 0, q);
  }
#endif
const bool mc = nM <= NMC;
if (mc)
  for (int k = tid; k < nM; k += NT) sMv[k] = A2(float, M_in, w, k);
__syncthreads();
#if DENSE  // (row r: entries r NV .. r NV + NV - 1)
#define JV(q) A3(float, J_in, w, (q) / NV, (q) % NV)
#define JC_(q) ((q) % NV)
#define RADR(r) ((r) * NV)
#else
#define JV(q) (jc ? sJv[q] : A3(float, J_in, w, 0, q))
#define JC_(q) (jc ? (int)sJc[q] : A3(int, J_colind, w, 0, q))
#define RADR(r) A2(int, J_rowadr, w, r)
#endif
#define MV(k) (mc ? sMv[k] : A2(float, M_in, w, k))

// M x into out: thread t the rows t, t + NT, ..: row i's lower CSR entries, then column i below the diagonal
// (M_tadr / M_tk / M_tm: per dof the rows k > i of its column and their entries), no atomics
auto mulm = [&](const float* x, float* out) {
  __syncthreads();
  for (int i = tid; i < NV; i += NT) {
    const int a = A1(int, M_rowadr, i), n = A1(int, M_rownnz, i);
    float s = 0.f;
    for (int q = 0; q < n; q++) s += MV(a + q) * x[A1(int, M_colind, a + q)];
    for (int q = A1(int, M_tadr, i); q < A1(int, M_tadr, i + 1); q++) s += MV(A1(int, M_tm, q)) * x[A1(int, M_tk, q)];
    out[i] = s;
  }
  __syncthreads();
};
// J x for a row of n entries from a (sparse)
auto jrow = [&](int n, int a, const float* x) {
  float s = 0.f;
  for (int q = 0; q < n; q++) s += JV(a + q) * x[JC_(a + q)];
  return s;
};
auto kind = [&](int r) { return r < ne ? 0 : (r < ne + nf ? 1 : 2); };
// piecewise row: force-side derivative ds, curvature dd, zone
auto piece = [](float x, float D, float f, int kd, float& ds, float& dd) {
  if (kd == 1) {
    const float rf = f / fmaxf(D, MINVAL);
    if (x <= -rf) { ds = -f; dd = 0.f; return S_LNEG; }
    if (x >= rf) { ds = f; dd = 0.f; return S_LPOS; }
  } else if (kd == 2) {
    if (x >= 0.f) { ds = 0.f; dd = 0.f; return S_SAT; }
  }
  ds = D * x; dd = D;
  return S_QUAD;
};
// cost(x0 + dx) - cost(x0) without float32 cancellation (solver._eval_frictionloss_cost_diff, _eval_pt_direct_shifted)
auto dcost = [](float x0, float dx, float D, float f, int kd) {
  const float x = x0 + dx;
  if (kd == 0) return 0.5f * D * dx * (x + x0);
  if (kd == 1) {
    const float rf = f / fmaxf(D, MINVAL);
    const bool q0 = -rf < x0 && x0 < rf, q1 = -rf < x && x < rf;
    if (q0 && q1) return 0.5f * D * dx * (x + x0);
    if (x0 <= -rf && x <= -rf) return -f * dx;
    if (x0 >= rf && x >= rf) return f * dx;
    if (q0) {
      const float gap = x >= rf ? rf - x0 : rf + x0;
      return (x >= rf ? f * dx : -f * dx) - 0.5f * D * gap * gap;
    }
    if (q1) {
      const float ax = fabsf(x);
      if (x * x0 >= 0.f) {
        const float gap = rf - ax;
        return (x0 >= rf ? f * dx : -f * dx) + 0.5f * D * gap * gap;
      }
      return -(f * (fabsf(x0) - rf) + 0.5f * D * (rf - ax) * (rf + ax));
    }
    return (x >= rf ? f : -f) * (x + x0);
  }
  if (x >= 0.f) return x0 < 0.f ? -0.5f * D * x0 * x0 : 0.f;
  return x0 < 0.f ? 0.5f * D * dx * (x + x0) : 0.5f * D * x * x;
};

#if ELL
auto sdiv = [](float a, float b) { return a / (b != 0.f ? b : MINVAL); };
// an elliptic row's zone and force at the rows' current J qacc - aref (solver._eval_constraint)
auto ellrow = [&](int r, int e0, int dim, float x, float D, float& f) {
  const float mu = sCe[e0], x0 = sXe[e0], D0 = sDe[e0];
  float TT = 0.f, uf = 0.f;
  for (int j = 1; j < dim; j++) {
    const float uj = sXe[e0 + j] * sCe[e0 + j];
    TT += uj * uj;
    if (e0 + j == r) uf = uj * sCe[e0 + j];
  }
  const float N = x0 * mu, T = TT <= 0.f ? 0.f : sqrtf(TT);
  if (N >= mu * T || (T <= 0.f && N >= 0.f)) { f = 0.f; return S_SAT; }
  if (mu * N + T <= 0.f || (T <= 0.f && N < 0.f)) { f = -D * x; return S_QUAD; }
  const float dm = sdiv(D0, mu * mu * (1.f + mu * mu));
  const float fn = -dm * (N - mu * T) * mu;
  f = r == e0 ? fn : -sdiv(fn, T) * uf;
  return S_CONE;
};
// the cone Hessian's virtual row `slot` of a contact (solver._cone_virtual_row): coefficients over its rows, weight
auto cone_row = [&](int slot, int dim, int e0, float* coef, float& weight) {
  const float mu = sCe[e0], x0 = sXe[e0], D0 = sDe[e0];
  float u[6], tt = 0.f;
#pragma unroll
  for (int j = 0; j < 6; j++) {
    coef[j] = 0.f;
    u[j] = j >= 1 && j < dim ? sXe[e0 + j] * sCe[e0 + j] : 0.f;
    tt += u[j] * u[j];
  }
  const float mu2 = mu * mu, dm = sdiv(D0, mu2 * (1.f + mu2));
  weight = 0.f;
  if (dm == 0.f) return;
  const float tn = fmaxf(sqrtf(tt), MINVAL), inv_t = sdiv(1.f, tn);
  float uu = 0.f;
#pragma unroll
  for (int j = 0; j < 6; j++) { u[j] *= inv_t; uu += u[j] * u[j]; }
  const float sc = mu2 * (1.f - x0 * inv_t);
  if (slot == 0) {
    coef[0] = mu;
#pragma unroll
    for (int j = 1; j < 6; j++) if (j < dim) coef[j] = -mu * u[j] * sCe[e0 + j];
    weight = dm;
    return;
  }
  const float rr = sqrtf(uu);
  float v[6];
#pragma unroll
  for (int j = 0; j < 6; j++) v[j] = rr > 0.f ? u[j] / rr : (j == 1 ? 1.f : 0.f);
  v[1] += v[1] >= 0.f ? 1.f : -1.f;
  float vv = 0.f;
#pragma unroll
  for (int j = 0; j < 6; j++) vv += v[j] * v[j];
  int col = slot + 1;
  weight = dm * sc;
  if (slot == dim - 1) { col = 1; weight = dm * sc * (1.f - uu); }
  float vcol = 0.f;
#pragma unroll
  for (int j = 1; j < 6; j++) if (j == col) vcol = v[j];
  const float scl = -2.f * vcol / vv;
#pragma unroll
  for (int j = 1; j < 6; j++) if (j < dim) coef[j] = (scl * v[j] + (j == col ? 1.f : 0.f)) * sCe[e0 + j];
};
// line search along p for a contact: the reference at alpha 0, then (cost(a) - cost(0), slope, curvature) at a
// (solver._eval_elliptic_reference, _eval_elliptic_shifted); q: quad, q1: (u0, v0, u_perp^2), q2: (u_par, |v|, dm)
auto ellref = [](float mu, const float* q, const float* q1, const float* q2, float& T0, float& r0) {
  const float uu = q2[0] * q2[0] + q1[2];
  T0 = r0 = 0.f;
  if (uu <= 0.f) return q1[0] < 0.f ? S_QUAD : S_SAT;
  T0 = sqrtf(uu);
  if (q1[0] >= mu * T0) return S_SAT;
  if (mu * q1[0] + T0 <= 0.f) return S_QUAD;
  r0 = q1[0] - mu * T0;
  return S_CONE;
};
auto ellshift = [](float mu, const float* q, const float* q1, const float* q2, float a, float cost0, float T0, float r0,
                   int st0, int& st) {
  const float u0 = q1[0], v0 = q1[1], ups = q1[2], upar = q2[0], vn = q2[1], dm = q2[2];
  const float N = u0 + a * v0, wpar = upar + a * vn, Tsqr = wpar * wpar + ups;
  auto quadr = [&]() {  // (_eval_elliptic_quadratic_shifted)
    const float aq2 = a * q[2];
    float cost = a * (aq2 + q[1]);
    if (st0 == S_CONE) { const float b = mu * u0 + T0; cost += 0.5f * dm * b * b; }
    else if (st0 == S_SAT) cost = 0.5f * dm * (1.f + mu * mu) * (N * N + fmaxf(Tsqr, 0.f));
    return make_float3(cost, 2.f * aq2 + q[1], 2.f * q[2]);
  };
  if (Tsqr <= 0.f) {
    if (N < 0.f) { st = S_QUAD; return quadr(); }
  } else {
    const float T = sqrtf(Tsqr);
    if (N >= mu * T) {
    } else if (mu * N + T <= 0.f) {
      st = S_QUAD;
      return quadr();
    } else {
      const float Ti = 1.f / T, T1 = wpar * vn * Ti, T2 = (ups / Tsqr) * (vn * vn * Ti);
      const float r = N - mu * T, r1 = v0 - mu * T1;
      float cost;
      if (st0 == S_CONE) {
        const float Td = a * vn * (upar + wpar) / (T + T0), rd = a * v0 - mu * Td;
        cost = 0.5f * dm * rd * (2.f * r0 + rd);
      } else if (st0 == S_QUAD) {
        const float aq2 = a * q[2], b = mu * N + T;
        cost = a * (aq2 + q[1]) - 0.5f * dm * b * b;
      } else {
        cost = 0.5f * dm * r * r;
      }
      st = S_CONE;
      return make_float3(cost, dm * r * r1, dm * (r1 * r1 - r * mu * T2));
    }
  }
  st = S_SAT;
  return make_float3(-cost0, 0.f, 0.f);
};
#endif

// init: qacc, Ma, the inertia scale, the rows' J qacc - aref
float tr = 0.f;
for (int i = tid; i < NV; i += NT) {
  float q = A2(float, qacc_warmstart_in, w, i);
  if (RUN_QS && (nefc == 0 || !WARMSTART)) q = A2(float, qacc_smooth_in, w, i);
  QACC[i] = q;
  QSM[i] = A2(float, qfrc_smooth_in, w, i);
  tr += A2(float, M_in, w, A1(int, M_rowadr, i) + A1(int, M_rownnz, i) - 1);
}
const float scale = 1.f / fmaxf(MINVAL, bsum(tr));
mulm(QACC, MA);
float rx[RT], rD[RT], rf[RT];
int rs[RT], rcm[RT], rn[RT], ra[RT];  // (per row: zone, first column, entries, their start)
int rk[RT], re0[RT], rdim[RT];  // (kind: 0 equality, 1 friction, 2 limit / contact, 3 elliptic contact, 4 dropped;
                                // an elliptic row's contact: its first row, its dimension)
#pragma unroll
for (int t = 0; t < RT; t++) {
  const int r = RID(t);
  rx[t] = rD[t] = rf[t] = 0.f;
  rs[t] = S_SAT;
  rn[t] = ra[t] = rcm[t] = 0;
  rk[t] = 2;
  re0[t] = rdim[t] = 0;
  if (r < nefc) {
#if DENSE
    const int n = NV, a = r * NV;
#else
    const int n = A2(int, J_rownnz, w, r), a = A2(int, J_rowadr, w, r);
#endif
    rn[t] = n;
    ra[t] = a;
    rx[t] = jrow(n, a, QACC) - A2(float, efc_aref_in, w, r);
    rD[t] = A2(float, efc_D_in, w, r);
    rf[t] = kind(r) == 1 ? A2(float, efc_frictionloss_in, w, r) : 0.f;
    rk[t] = kind(r);
#if DENSE
    rcm[t] = 0;
#else
    int cm = NV;
    for (int q = 0; q < n; q++) cm = min(cm, JC_(a + q));
    rcm[t] = cm;
#endif
#if ELL
    float c = 0.f;
    if (A2(int, efc_type_in, w, r) == T_ELL) {
      // (solver._update_constraint_efc: rows of a contact cut by an overflow are dropped)
      const int con = A2(int, efc_id_in, w, r);
      rk[t] = 4;
      if (con < min(A1(int, nacon_in, 0), contact_dim_in.shape[0])) {
        const int e0 = A2(int, contact_efc_address_in, con, 0), dim = A1(int, contact_dim_in, con);
        bool ok = e0 >= 0 && dim >= 2 && dim <= 6;
        for (int j = 1; ok && j < dim; j++) ok = A2(int, contact_efc_address_in, con, j) == e0 + j;
        if (ok) {
          rk[t] = 3;
          re0[t] = e0;
          rdim[t] = dim;
          const float* fr = &A1(float, contact_friction_in, con);
          c = r == e0 ? fr[0] * A1(float, opt_impratio_invsqrt, w % opt_impratio_invsqrt.shape[0]) : fr[r - e0 - 1];
        }
      }
    }
    sXe[r] = rx[t];
    sCe[r] = c;
    sDe[r] = rD[t];
#endif
  }
}

// the envelope (each row's first nonzero column) from M and every row, active or not: fixed for this solve, so
// the factor of one iteration's active set updates within it; and its independent blocks (a split at s where no
// row from s on reaches left of s: decoupled trees, as islands), whose columns are factored in lockstep
#if SPF
// leaf-first sparse factor, H = L' D L (L unit lower, eliminated from the last dof, as MuJoCo factors M: its chains
// fill nothing): H's pattern from M and every row, active or not, per row a bitset; one warp eliminates, merging each
// row into its elimination-tree parent (its last column) and taking the levels; a row is [diagonal, columns up]
#if BITSH
float* const sB = sLe;
#else
float* const sB = &A2(float, L_scr, w, 0);
#endif
unsigned* const bB = (unsigned*)sB;
for (int e = tid; e < NV * SW; e += NT) bB[e] = 0u;
for (int i = tid; i < NV; i += NT) {
  sCS[i] = 0;  // (the level)
  sF[i] = 0;  // (per level its rows, then their end)
}
if (tid == 0) sT = 0;
__syncthreads();
for (int q = tid; q < nM; q += NT) {
  const int e = A1(int, M_tri, q), r = e >> 16, c = e & 0xffff;
  if (c < r) atomicOr(&bB[r * SW + (c >> 5)], 1u << (c & 31));
}
#pragma unroll
for (int t = 0; t < RT; t++) {  // (each warp its rows one at a time, the lanes over the strictly lower pairs)
  for (unsigned b = __ballot_sync(FULL, rn[t] > 1); b; b &= b - 1) {
    const int l = __ffs(b) - 1;
    const int n = __shfl_sync(FULL, rn[t], l), a = __shfl_sync(FULL, ra[t], l);
    for (int pq = lane; pq < n * (n - 1) / 2; pq += 32) {
      int pa = (int)((sqrtf((float)(8 * pq + 1)) + 1.f) * 0.5f);
      if (pa * (pa - 1) / 2 > pq) pa--;
      if ((pa + 1) * pa / 2 <= pq) pa++;
      const int pb = pq - pa * (pa - 1) / 2;
      int ca = JC_(a + pa), cb = JC_(a + pb);
      if (ca < cb) { const int x = ca; ca = cb; cb = x; }
      if (ca != cb) atomicOr(&bB[ca * SW + (cb >> 5)], 1u << (cb & 31));
    }
  }
}
__syncthreads();
// only rows with entries beyond M's (the dof's ancestors: from rows coupling branches or trees) change anything when
// merged into their parent (ancestors less the parent are the parent's): warp 0 merges those, from the last
for (int i = tid; i < NV; i += NT) {
  int c = 0;
  for (int x = 0; x < SW; x++) c += __popc(bB[i * SW + x]);
  sCE[i] = c > A1(int, M_rownnz, i) - 1;
}
__syncthreads();
if (wrp == 0) {
  int hi = NV;
  for (int base = ((NV - 1) / 32) * 32; base >= 0; base -= 32) {
    for (;;) {
      const int i = base + lane;
      const unsigned bm = __ballot_sync(FULL, i < hi && i < NV && i > 0 && sCE[i]);
      if (!bm) break;
      const int k = base + 31 - __clz(bm);
      hi = k;
      const unsigned wd = lane < SW ? bB[k * SW + lane] : 0u;
      const unsigned nz = __ballot_sync(FULL, wd != 0u);
      if (nz) {
        const int top = 31 - __clz(nz);
        const unsigned tw = __shfl_sync(FULL, wd, top);
        const int pr = top * 32 + 31 - __clz(tw);
        unsigned mm = wd, nw = 0u;
        if (lane == top) mm &= ~(1u << (pr & 31));
        if (lane < SW) {
          nw = bB[pr * SW + lane] | mm;
          bB[pr * SW + lane] = nw;
        }
        int c = __popc(nw);
        for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(FULL, c, o);
        if (lane == 0 && c > A1(int, M_rownnz, pr) - 1) sCE[pr] = 1;
      }
      __syncwarp();
    }
  }
}
__syncthreads();
// the elimination tree (a row's parent: its last column), the depths by pointer jumping; levels deepest first
for (int i = tid; i < NV; i += NT) {
  int pr = -1;
  for (int x = SW - 1; x >= 0 && pr < 0; x--) {
    const unsigned m = bB[i * SW + x];
    if (m) pr = x * 32 + 31 - __clz(m);
  }
  sF[i] = pr;
  sCS[i] = pr >= 0 ? 1 : 0;
}
if (tid == 0) sT = 0;
__syncthreads();
for (int r = 1; r < NV; r <<= 1) {
  int np_[NDL], nd_[NDL];
#pragma unroll
  for (int u = 0; u < NDL; u++) {
    const int i = tid + NT * u;
    if (i < NV) {
      const int pr = sF[i];
      nd_[u] = sCS[i] + (pr >= 0 ? sCS[pr] : 0);
      np_[u] = pr >= 0 ? sF[pr] : -1;
    }
  }
  __syncthreads();
#pragma unroll
  for (int u = 0; u < NDL; u++) {
    const int i = tid + NT * u;
    if (i < NV) {
      sF[i] = np_[u];
      sCS[i] = nd_[u];
    }
  }
  __syncthreads();
}
for (int i = tid; i < NV; i += NT) atomicMax(&sT, sCS[i]);
__syncthreads();
const int mxd = sT;
for (int i = tid; i < NV; i += NT) sF[i] = 0;
__syncthreads();
unsigned short* const pB = (unsigned short*)(sB + NV * SW);
for (int i = tid; i < NV; i += NT) {
  int c = 0;
  for (int x = 0; x < SW; x++) {
    pB[i * SW + x] = (unsigned short)c;
    c += __popc(bB[i * SW + x]);
  }
  sRo[i] = c + 1;
  sCS[i] = mxd - sCS[i];  // (the level)
  atomicAdd(&sF[sCS[i]], 1);
}
if (tid == 0) sT = mxd + 1;
__syncthreads();
if (wrp == 0) {  // (exclusive scans: the rows' starts, the levels' starts)
  int off = 0, lo = 0;
  for (int base = 0; base < NV; base += 32) {
    const int i = base + lane;
    const int x0 = i < NV ? sRo[i] : 0, y0 = i < NV ? sF[i] : 0;
    int x = x0, y = y0;
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(FULL, x, o), v = __shfl_up_sync(FULL, y, o);
      if (lane >= o) {
        x += u;
        y += v;
      }
    }
    if (i < NV) {
      sRo[i] = off + x - x0;
      sF[i] = lo + y - y0;
    }
    off += __shfl_sync(FULL, x, 31);
    lo += __shfl_sync(FULL, y, 31);
  }
  if (lane == 0) {
    sNnz = off;
    sVo = BW + (off + 1) / 2;
    sEnv = BITSH ? sVo + off : ENVCAP + 1;
  }
}
__syncthreads();
for (int i = tid; i < NV; i += NT) sCE[atomicAdd(&sF[sCS[i]], 1)] = i;  // (then sF[l]: level l's end)
#else
for (int i = tid; i < NV; i += NT) sF[i] = A1(int, M_first, i);
__syncthreads();
#pragma unroll
for (int t = 0; t < RT; t++)
  for (int q = 0; q < rn[t]; q++) atomicMin(&sF[JC_(ra[t] + q)], rcm[t]);
__syncthreads();
#if ENVSCAN
if (wrp == 0) {  // (the serial version below by warp scans over chunks of 32, with carries)
  int carry = NV;
  for (int base = ((NV - 1) / 32) * 32; base >= 0; base -= 32) {  // splits: suffix minimum of the envelope
    const int i = base + lane;
    int v = i < NV ? sF[i] : NV;
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_down_sync(FULL, v, o);
      if (lane + o < 32) v = min(v, u);
    }
    v = min(v, carry);
    if (i < NV) sCS[i] = v >= i ? 1 : 0;
    carry = __shfl_sync(FULL, v, 0);
  }
  __syncwarp();
  int cmax = -1, Tm = 0, off = 0;
  for (int base = 0; base < NV; base += 32) {  // block starts, lengths, row offsets: prefix scans
    const int i = base + lane;
    int bs = (i < NV && sCS[i]) ? i : -1;
    const int wd = i < NV ? i - sF[i] + 1 : 0;
    int x = wd;
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(FULL, bs, o), y = __shfl_up_sync(FULL, x, o);
      if (lane >= o) {
        bs = max(bs, u);
        x += y;
      }
    }
    bs = max(bs, cmax);
    if (i < NV) {
      sCS[i] = bs;
      sRo[i] = off + x - wd - sF[i];
      Tm = max(Tm, i - bs + 1);
    }
    cmax = __shfl_sync(FULL, bs, 31);
    off += __shfl_sync(FULL, x, 31);
  }
  for (int o = 16; o > 0; o >>= 1) Tm = max(Tm, __shfl_xor_sync(FULL, Tm, o));
  __syncwarp();
  int c2 = NV;
  for (int base = ((NV - 1) / 32) * 32; base >= 0; base -= 32) {  // block ends: the next block's start - 1
    const int i = base + lane;
    int v = (i + 1 < NV && sCS[i + 1] == i + 1) ? i + 1 : NV;
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_down_sync(FULL, v, o);
      if (lane + o < 32) v = min(v, u);
    }
    v = min(v, c2);
    __syncwarp();
    if (i < NV) sCE[i] = v - 1;
    c2 = __shfl_sync(FULL, v, 0);
  }
  if (lane == 0) {
    sT = Tm;
    sEnv = off;
  }
}
#else
if (tid == 0) {
  int mn = NV, cs = NV, len = 0, T = 0;
  for (int i = NV - 1; i >= 0; i--) {  // (suffix minimum of the envelope: a split where it reaches i)
    mn = min(mn, sF[i]);
    sCS[i] = mn >= i ? 1 : 0;
  }
  for (int i = 0; i < NV; i++) {
    if (sCS[i]) { cs = i; len = 0; }
    sCS[i] = cs;
    len++;
    T = max(T, len);
  }
  for (int i = 0; i < NV; i++) sCE[i] = (i + 1 == NV || sCS[i + 1] != sCS[i]) ? i : -1;
  for (int i = NV - 1, e = NV - 1; i >= 0; i--) {
    if (sCE[i] >= 0) e = i;
    sCE[i] = e;
  }
  sT = T;
  int off = 0;
  for (int i = 0; i < NV; i++) {
    sRo[i] = off - sF[i];
    off += i - sF[i] + 1;
  }
  sEnv = off;
}
#endif
#endif
__syncthreads();
const int T = sT;
@SL@
#if SPF
#if BITSH
if (sL != sLe) {  // (the factor in global scratch: the pattern with it)
  for (int e = tid; e < BW; e += NT) sL[e] = sLe[e];
  __syncthreads();
}
#endif
const int vo = sVo;
const unsigned* const bS = (const unsigned*)sL;
const unsigned short* const pS = (const unsigned short*)(sL + NV * SW);
unsigned short* const cS = (unsigned short*)(sL + BW);
for (int i = tid; i < NV; i += NT) {  // (each row's columns: diagonal, then up)
  int a = sRo[i];
  cS[a++] = (unsigned short)i;
  for (int x = 0; x < SW; x++)
    for (unsigned m = bS[i * SW + x]; m; m &= m - 1) cS[a++] = (unsigned short)(x * 32 + __ffs(m) - 1);
}
__syncthreads();
auto hpos = [&](int i, int j) -> int {  // (i >= j: the entry's place in row i)
  return i == j ? sRo[i] : sRo[i] + 1 + pS[i * SW + (j >> 5)] + __popc(bS[i * SW + (j >> 5)] & ((1u << (j & 31)) - 1u));
};
auto rcnt = [&](int i) -> int { return pS[i * SW + SW - 1] + __popc(bS[i * SW + SW - 1]); };
#define HE(a_, b_) (vo + ((a_) >= (b_) ? hpos((a_), (b_)) : hpos((b_), (a_))))
#else
#define HE(a_, b_) ((a_) >= (b_) ? TRI((a_), (b_)) : TRI((b_), (a_)))
int ucs[NDL], uce[NDL], ufi[NDL], uro[NDL];
#pragma unroll
for (int u = 0; u < NDL; u++) {
  const int i = tid + NT * u;
  ucs[u] = i < NV ? sCS[i] : 0;
  uce[u] = i < NV ? sCE[i] : 0;
  ufi[u] = i < NV ? sF[i] : NV;
  uro[u] = i < NV ? sRo[i] : 0;
}
#endif
#if SPF
// H x = b, H = L' D L (in place allowed): L' from the leaves (each row into its columns), D, L from the roots
auto solve1 = [&](const float* bvec, float* xvec) {
  if (bvec != xvec)
    for (int i = tid; i < NV; i += NT) xvec[i] = bvec[i];
  __syncthreads();
  for (int lv = 0; lv < T; lv++) {
    for (int qq = (lv ? sF[lv - 1] : 0) + wrp; qq < sF[lv]; qq += NWARP) {
      const int kr = sCE[qq], a0 = sRo[kr] + 1, n = rcnt(kr);
      const float yk = xvec[kr];
      if (yk != 0.f)
        for (int q = lane; q < n; q += 32) atomicAdd(&xvec[cS[a0 + q]], -sL[vo + a0 + q] * yk);
    }
    __syncthreads();
  }
  for (int i = tid; i < NV; i += NT) xvec[i] *= sID[i];
  __syncthreads();
  for (int lv = T - 1; lv >= 0; lv--) {
    for (int qq = (lv ? sF[lv - 1] : 0) + wrp; qq < sF[lv]; qq += NWARP) {
      const int kr = sCE[qq], a0 = sRo[kr] + 1, n = rcnt(kr);
      float sacc = 0.f;
      for (int q = lane; q < n; q += 32) sacc += sL[vo + a0 + q] * xvec[cS[a0 + q]];
      for (int o = 16; o > 0; o >>= 1) sacc += __shfl_xor_sync(FULL, sacc, o);
      if (lane == 0) xvec[kr] -= sacc;
    }
    __syncthreads();
  }
};
#else
// L L' x = b (in place allowed), the envelope blocks in lockstep: forward (column-wise), then backward (column k of
// L' is row k of L from its envelope start; block b's step t its column e_b - t)
auto solve1 = [&](const float* bvec, float* xvec) {
  float yv[NDL];
#pragma unroll
  for (int u = 0; u < NDL; u++) yv[u] = tid + NT * u < NV ? bvec[tid + NT * u] : 0.f;
  __syncthreads();
  for (int t = 0; t < T; t++) {
#pragma unroll
    for (int u = 0; u < NDL; u++) {
      const int i = tid + NT * u;
      if (i < NV && i == ucs[u] + t) {
        yv[u] *= sID[i];
        xvec[i] = yv[u];
      }
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < NDL; u++) {
      const int i = tid + NT * u;
      const int kk = ucs[u] + t;
      if (i < NV && kk < i && ufi[u] <= kk) yv[u] -= sL[uro[u] + kk] * xvec[kk];
    }
    __syncthreads();
  }
  for (int t = 0; t < T; t++) {
#pragma unroll
    for (int u = 0; u < NDL; u++) {
      const int i = tid + NT * u;
      if (i < NV && i == uce[u] - t) {
        yv[u] *= sID[i];
        xvec[i] = yv[u];
      }
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < NDL; u++) {
      const int i = tid + NT * u;
      const int kk = uce[u] - t;
      if (i < NV && i < kk && kk >= ucs[u] && i >= sF[kk]) yv[u] -= sL[TRI(kk, i)] * xvec[kk];
    }
    __syncthreads();
  }
#pragma unroll
  for (int u = 0; u < NDL; u++)
    if (tid + NT * u < NV) xvec[tid + NT * u] = yv[u];
  __syncthreads();
};
#endif
int fq[RT];  // (the rows quadratic in the current factor)
#pragma unroll
for (int t = 0; t < RT; t++) fq[t] = 0;

int niter = 0, first = 1, fcone = 0;
float improvement = 0.f, alpha = 1.f;
for (;;) {
  // zones and forces at the current point, J' f (each warp its rows into its own copy), the gradient
  for (int i = tid; i < NWARP * NV; i += NT) sJTFw[i] = 0.f;
  __syncthreads();
  float* const jtfw = sJTFw + wrp * NV;
#pragma unroll
  for (int t = 0; t < RT; t++) {
    const int r = RID(t);
    float fo = 0.f;
    if (r < nefc) {
#if ELL
      if (rk[t] >= 3) {
        rs[t] = rk[t] == 3 ? ellrow(r, re0[t], rdim[t], rx[t], rD[t], fo) : S_SAT;
      } else
#endif
      {
        float ds, dd;
        rs[t] = piece(rx[t], rD[t], rf[t], rk[t], ds, dd);
        fo = -ds;
      }
    }
#if JTFF
    {  // (the warp's rows' entries flattened, lane e of each round the e-th: its row by a search over the offsets)
      const int mine = fo != 0.f ? rn[t] : 0;
      int inc = mine;
      for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(FULL, inc, o);
        if (lane >= o) inc += u;
      }
      const int tot = __shfl_sync(FULL, inc, 31), ex = inc - mine;
      for (int e0 = 0; e0 < tot; e0 += 32) {
        const int e = e0 + lane;
        int own = 0;  // (the last lane whose offset is <= e: the offsets are non-decreasing)
        for (int st = 16; st > 0; st >>= 1) {
          const int x = __shfl_sync(FULL, ex, min(own + st, 31));
          if (own + st < 32 && x <= e) own += st;
        }
        const float f = __shfl_sync(FULL, fo, own);
        const int a = __shfl_sync(FULL, ra[t], own), q = e - __shfl_sync(FULL, ex, own);
        if (e < tot) atomicAdd(&jtfw[JC_(a + q)], f * JV(a + q));
      }
      __syncwarp();
    }
#else
    for (unsigned b = __ballot_sync(FULL, fo != 0.f); b; b &= b - 1) {  // (the warp's rows one at a time)
      const int l = __ffs(b) - 1;
      const float f = __shfl_sync(FULL, fo, l);
      const int n = __shfl_sync(FULL, rn[t], l), a = __shfl_sync(FULL, ra[t], l);
      for (int q = lane; q < n; q += 32) jtfw[JC_(a + q)] += f * JV(a + q);
      __syncwarp();
    }
#endif
  }
  __syncthreads();
  float gd = 0.f;
  for (int i = tid; i < NV; i += NT) {
    float s = 0.f;
    for (int k = 0; k < NWARP; k++) s += sJTFw[k * NV + i];
    JTF[i] = s;
    const float g = MA[i] - QSM[i] - s;
    GRAD[i] = g;
    gd += g * g;
  }
  const float grad_dot = bsum(gd);
  if (!first) {
    niter++;
    if (alpha == 0.f) break;
    if (improvement > 0.f && scale * improvement < tol) break;
    if (scale * sqrtf(grad_dot) < tol) break;
    if (niter >= opt_iterations) {
      if (tid == 0) atomicOr(&overflow_io.data[w], OVF_IT);
      break;
    }
  }
  if (opt_iterations == 0) break;
  PMARK(0);

  // the rows whose quadratic state differs from the factor's: CAP of them or fewer are folded into the solve
  // (Woodbury on the factored H), more refactor
  int nch = 0;
  if (!first) {
    if (tid == 0) sNch = 0;
    __syncthreads();
#pragma unroll
    for (int t = 0; t < RT; t++) {
      const int r = RID(t);
      const int q = r < nefc && rs[t] == S_QUAD;
      if (q != fq[t]) {
        const int slot = atomicAdd(&sNch, 1);
        if (slot < CAP) {
          sWr[slot] = r;
          sWs[slot] = q ? 1.f : -1.f;
          sWd[slot] = sqrtf(rD[t]);
          sWn[slot] = rn[t];
          sWa[slot] = ra[t];
        }
      }
    }
    __syncthreads();
    nch = sNch;
  }
  bool refac = first || nch > CAP;
#if ELL
  // (the cone Hessian moves with every step: a factor with cone rows is rebuilt)
  int ncone_ = 0;
#pragma unroll
  for (int t = 0; t < RT; t++) ncone_ |= RID(t) < nefc && rs[t] == S_CONE;
  const int ncone = __syncthreads_or(ncone_);
  refac = refac || ncone || fcone;
#endif
  int k = refac ? 0 : nch;
woodbury_retry:
  if (refac) {
    for (int z = tid; z < CAP; z += NT) sZr[z] = -1;
    // H = M + sum over quadratic rows D J' J
#if SPF
    for (int e = tid; e < sNnz; e += NT) sL[vo + e] = 0.f;
#else
    for (int e = tid; e < sEnv; e += NT) sL[e] = 0.f;
#endif
    __syncthreads();
    for (int q = tid; q < nM; q += NT) {
      const int e = A1(int, M_tri, q);
      sL[HE(e >> 16, e & 0xffff)] = MV(q);
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < RT; t++) {  // (each warp its rows one at a time, the lanes over the row's entry pairs)
      fq[t] = RID(t) < nefc && rs[t] == S_QUAD;
      for (unsigned b = __ballot_sync(FULL, fq[t]); b; b &= b - 1) {
        const int l = __ffs(b) - 1;
        const float D = __shfl_sync(FULL, rD[t], l);
        const int n = __shfl_sync(FULL, rn[t], l), a = __shfl_sync(FULL, ra[t], l);
        if (HSHFL && n <= 32) {  // (the row's entries loaded once, lane q its q-th; the pairs by shuffles)
          int cq = 0, roq = 0;
          float vq = 0.f;
          if (lane < n) {
            cq = JC_(a + lane);
            vq = sqrtf(D) * JV(a + lane);
#if !SPF
            roq = sRo[cq];
#endif
          }
          const int np = n * (n + 1) / 2;
          for (int p0 = 0; p0 < np; p0 += 32) {  // (all lanes: the shuffles need them)
            const int pq = min(p0 + lane, np - 1);
            int pa = (int)((sqrtf((float)(8 * pq + 1)) - 1.f) * 0.5f);
            if ((pa + 1) * (pa + 2) / 2 <= pq) pa++;
            if (pa * (pa + 1) / 2 > pq) pa--;
            const int pb = pq - pa * (pa + 1) / 2;
            const int ca = __shfl_sync(FULL, cq, pa), cb = __shfl_sync(FULL, cq, pb);
            const int ra_ = __shfl_sync(FULL, roq, pa), rb_ = __shfl_sync(FULL, roq, pb);
            const float v = __shfl_sync(FULL, vq, pa) * __shfl_sync(FULL, vq, pb);
            if (p0 + lane < np) {
#if SPF
              const int e = HE(ca, cb);
#else
              const int e = ca >= cb ? ra_ + cb : rb_ + ca;
#endif
              if (NWARP == 1) sL[e] += v;
              else atomicAdd(&sL[e], v);  // (other warps' rows may share the entry)
            }
          }
        } else {
          for (int pq = lane; pq < n * (n + 1) / 2; pq += 32) {
            int pa = (int)((sqrtf((float)(8 * pq + 1)) - 1.f) * 0.5f);
            if ((pa + 1) * (pa + 2) / 2 <= pq) pa++;
            if (pa * (pa + 1) / 2 > pq) pa--;
            const int pb = pq - pa * (pa + 1) / 2;
            const int ca = JC_(a + pa), cb = JC_(a + pb);
            const int e = HE(ca, cb);
            const float v = D * JV(a + pa) * JV(a + pb);
            if (NWARP == 1) sL[e] += v;
            else atomicAdd(&sL[e], v);  // (other warps' rows may share the entry)
          }
        }
        __syncwarp();
      }
    }
#if ELL
    fcone = ncone;
    if (ncone) {  // (each warp its contacts in the cone zone one at a time: their dim virtual rows, weighted)
      float* const vr = sJTFw + wrp * NV;
#pragma unroll
      for (int t = 0; t < RT; t++) {
        const int r = RID(t);
        const bool pc = r < nefc && rk[t] == 3 && re0[t] == r && rs[t] == S_CONE;
        for (unsigned b = __ballot_sync(FULL, pc); b; b &= b - 1) {
          const int l = __ffs(b) - 1;
          const int e0 = __shfl_sync(FULL, r, l), dim = __shfl_sync(FULL, rdim[t], l);
          const int n = __shfl_sync(FULL, rn[t], l), a = __shfl_sync(FULL, ra[t], l);
          for (int sl = 0; sl < dim; sl++) {
            float coef[6], wgt;
            cone_row(sl, dim, e0, coef, wgt);
            for (int q = lane; q < n; q += 32) {  // (a contact's rows share their columns)
              float v = 0.f;
#pragma unroll
              for (int j = 0; j < 6; j++) if (j < dim) v += coef[j] * JV(RADR(e0 + j) + q);
              vr[q] = v;
            }
            __syncwarp();
            for (int pq = lane; pq < n * (n + 1) / 2; pq += 32) {
              int pa = (int)((sqrtf((float)(8 * pq + 1)) - 1.f) * 0.5f);
              if ((pa + 1) * (pa + 2) / 2 <= pq) pa++;
              if (pa * (pa + 1) / 2 > pq) pa--;
              const int pb = pq - pa * (pa + 1) / 2;
              const int ca = JC_(a + pa), cb = JC_(a + pb);
              const int e = HE(ca, cb);
              const float v = wgt * vr[pa] * vr[pb];
              if (NWARP == 1) sL[e] += v;
              else atomicAdd(&sL[e], v);
            }
            __syncwarp();
          }
        }
      }
    }
#endif
    __syncthreads();
    PMARK(1);
    // Cholesky in place within the envelope, left-looking (column k from the finished columns), the blocks in
    // lockstep; each row's owner keeps its sum of squares, so the pivot needs no reduction
#if SPF
    // L' D L in place, the elimination tree's levels from the leaves: each row's entries update the rows of its
    // columns (all on higher levels), a warp per row
    const long long tf0 = prof_out.data ? clock64() : 0;
    for (int lv = 0; lv < T; lv++) {
      for (int qq = (lv ? sF[lv - 1] : 0) + wrp; qq < sF[lv]; qq += NWARP) {
        const int kr = sCE[qq], a0 = sRo[kr], n = rcnt(kr);
        const float dk = fmaxf(sL[vo + a0], MINVAL), idk = 1.f / dk;
        if (n <= 32) {
          int cq = 0;
          float vq = 0.f;
          if (lane < n) {
            cq = cS[a0 + 1 + lane];
            vq = sL[vo + a0 + 1 + lane];
          }
          const int np = n * (n + 1) / 2;
          for (int p0 = 0; p0 < np; p0 += 32) {  // (all lanes: the shuffles need them)
            const int pq = min(p0 + lane, np - 1);
            int pa = (int)((sqrtf((float)(8 * pq + 1)) - 1.f) * 0.5f);
            if ((pa + 1) * (pa + 2) / 2 <= pq) pa++;
            if (pa * (pa + 1) / 2 > pq) pa--;
            const int pb = pq - pa * (pa + 1) / 2;
            const int ca = __shfl_sync(FULL, cq, pa), cb = __shfl_sync(FULL, cq, pb);
            const float v = __shfl_sync(FULL, vq, pa) * __shfl_sync(FULL, vq, pb) * idk;
            if (p0 + lane < np) atomicAdd(&sL[vo + hpos(ca, cb)], -v);
          }
          __syncwarp();
          if (lane < n) sL[vo + a0 + 1 + lane] = vq * idk;
        } else {
          for (int pq = lane; pq < n * (n + 1) / 2; pq += 32) {
            int pa = (int)((sqrtf((float)(8 * pq + 1)) - 1.f) * 0.5f);
            if ((pa + 1) * (pa + 2) / 2 <= pq) pa++;
            if (pa * (pa + 1) / 2 > pq) pa--;
            const int pb = pq - pa * (pa + 1) / 2;
            const float v = sL[vo + a0 + 1 + pa] * sL[vo + a0 + 1 + pb] * idk;
            atomicAdd(&sL[vo + hpos(cS[a0 + 1 + pa], cS[a0 + 1 + pb])], -v);
          }
          __syncwarp();
          for (int q = lane; q < n; q += 32) sL[vo + a0 + 1 + q] *= idk;
        }
        if (lane == 0) {
          sL[vo + a0] = dk;
          sID[kr] = idk;
        }
      }
      __syncthreads();
    }
#else
    float usq[NDL];
#pragma unroll
    for (int u = 0; u < NDL; u++) usq[u] = 0.f;
    const long long tf0 = prof_out.data ? clock64() : 0;
    for (int t = 0; t < T; t++) {
#pragma unroll
      for (int u = 0; u < NDL; u++) {  // the pivots of this step
        const int i = tid + NT * u;
        if (i < NV && i == ucs[u] + t) {
          const float dkk = sqrtf(fmaxf(sL[uro[u] + i] - usq[u], MINVAL));
          sL[uro[u] + i] = dkk;
          sID[i] = 1.f / dkk;
        }
      }
      __syncthreads();
#pragma unroll
      for (int u = 0; u < NDL; u++) {  // the rows below them
        const int i = tid + NT * u;
        const int kk = ucs[u] + t;
        if (i < NV && kk < i && ufi[u] <= kk) {
          const float* Li = sL + uro[u];
          const float* Lk = &sL[TRI(kk, 0)];
          float e0 = Li[kk], e1 = 0.f, e2 = 0.f, e3 = 0.f;
          int j = max(ufi[u], sF[kk]);
          for (; j + 3 < kk; j += 4) {  // (four chains in flight)
            e0 -= Li[j] * Lk[j];
            e1 -= Li[j + 1] * Lk[j + 1];
            e2 -= Li[j + 2] * Lk[j + 2];
            e3 -= Li[j + 3] * Lk[j + 3];
          }
          for (; j < kk; j++) e0 -= Li[j] * Lk[j];
          const float v = ((e0 + e1) + (e2 + e3)) * sID[kk];
          sL[uro[u] + kk] = v;
          usq[u] += v * v;
        }
      }
      __syncthreads();
    }
#endif
    if (prof_out.data && tid == 0) {
      A2(long long, prof_out, w, 7) += 1;
      if (prof_out.shape[1] > 8) A2(long long, prof_out, w, 8) += clock64() - tf0;  // (the full factorizations' cycles)
    }
  } else if (!UPD && prof_out.data && tid == 0) {
    A2(long long, prof_out, w, 6) += k;
  }
#if UPD
  // rank-1 updates (downdates) of the factor by the changed rows' sqrt(D) J, one sweep over each row's columns
  // from its first one to its envelope block's end; the factor keeps them (no capacity), a failed downdate refactors
  if (k > 0) {
#if SPF
    // L' D L + sg w w' (w = sqrt(D) J' of a changed row, sg its sign), one warp along the elimination tree from the
    // row's first-eliminated column (its columns form a clique in H: they are on one path) to the root
    if (tid == 0) sNch = 1;
    __syncthreads();
    if (wrp == 0) {
      for (int c = 0; c < k; c++) {
        for (int i = lane; i < NV; i += 32) sW1[i] = 0.f;
        __syncwarp();
        int c0 = -1;
        for (int q = lane; q < sWn[c]; q += 32) {
          const int col = JC_(sWa[c] + q);
          sW1[col] = sWd[c] * JV(sWa[c] + q);
          c0 = max(c0, col);
        }
        for (int o = 16; o > 0; o >>= 1) c0 = max(c0, __shfl_xor_sync(FULL, c0, o));
        __syncwarp();
        float alpha = sWs[c];
        bool ok = true;
        for (int j = c0; j >= 0;) {
          const int a0 = sRo[j], n = rcnt(j);
          const float pj = sW1[j];
          if (pj != 0.f) {
            const float dj = sL[vo + a0], dn = dj + alpha * pj * pj;
            if (!(dn > 1.0e-6f * dj)) {
              ok = false;
              break;
            }
            const float beta = alpha * pj / dn;
            alpha = alpha * dj / dn;
            for (int q = lane; q < n; q += 32) {
              const int i = cS[a0 + 1 + q];
              const float l = sL[vo + a0 + 1 + q], wi = sW1[i] - pj * l;
              sW1[i] = wi;
              sL[vo + a0 + 1 + q] = l + beta * wi;
            }
            __syncwarp();
            if (lane == 0) {
              sL[vo + a0] = dn;
              sID[j] = 1.f / dn;
            }
          }
          j = n > 0 ? cS[a0 + n] : -1;  // (the parent: the row's last column)
        }
        __syncwarp();
        if (!ok) {
          if (lane == 0) sNch = 0;
          break;
        }
      }
    }
    __syncthreads();
#elif UPAR
    // rounds of at most one update per envelope block (their columns are disjoint), in lockstep; in a block in order
    if (tid < k) {  // (each update's first column, one thread each)
      int c0 = NV;
      for (int q = 0; q < sWn[tid]; q++) c0 = min(c0, JC_(sWa[tid] + q));
      sUf[tid] = c0;
      sUd[tid] = 0;
    }
    __syncthreads();
    for (;;) {
      if (tid == 0) {
        int ns = 0, mx = 0;
        for (int c = 0; c < k; c++) {
          if (sUd[c]) continue;
          const int c0 = sUf[c], ce = sCE[c0];
          bool taken = false;
          for (int j = 0; j < ns; j++) taken |= sUe[j] == ce;
          if (taken) continue;
          sUc[ns] = c, sU0[ns] = c0, sUe[ns] = ce;
          mx = max(mx, ce - c0 + 1);
          sUd[c] = 1;
          ns++;
        }
        sUn = ns;
        sUm = mx;
        sNch = 1;
      }
      for (int i = tid; i < NV; i += NT) sW1[i] = 0.f;
      __syncthreads();
      const int ns = sUn, nsteps = sUm;
      if (ns == 0) break;
      for (int j = 0; j < ns; j++) {
        const int c = sUc[j];
        for (int q = tid; q < sWn[c]; q += NT) sW1[JC_(sWa[c] + q)] = sWd[c] * JV(sWa[c] + q);
      }
      __syncthreads();
      float wv[NDL], sgu[NDL];
      int ju[NDL], c0u[NDL];
#pragma unroll
      for (int u = 0; u < NDL; u++) {
        const int i = tid + NT * u;
        wv[u] = i < NV ? sW1[i] : 0.f;
        ju[u] = -1;
        for (int j = 0; j < ns; j++)
          if (i < NV && sUe[j] == uce[u]) ju[u] = j;
        c0u[u] = ju[u] >= 0 ? sU0[ju[u]] : NV;
        sgu[u] = ju[u] >= 0 ? sWs[sUc[ju[u]]] : 0.f;
      }
      for (int st = 0; st < nsteps; st++) {
#pragma unroll
        for (int u = 0; u < NDL; u++) {
          const int kk = c0u[u] + st;
          if (ju[u] >= 0 && tid + NT * u == kk) {
            const float lkk = sL[uro[u] + kk], wk = wv[u];
            const float r2 = lkk * lkk + sgu[u] * wk * wk;
            if (r2 <= 1.0e-6f * lkk * lkk) sNch = 0;
            const float r = sqrtf(fmaxf(r2, MINVAL));
            sUr[2 * ju[u]] = r / lkk;
            sUr[2 * ju[u] + 1] = wk / lkk;
            sL[uro[u] + kk] = r;
            sID[kk] = 1.f / r;
          }
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < NDL; u++) {
          const int i = tid + NT * u, kk = c0u[u] + st;
          if (ju[u] >= 0 && i > kk && kk <= uce[u] && ufi[u] <= kk) {
            const float cc = sUr[2 * ju[u]], ss = sUr[2 * ju[u] + 1];
            const float l = (sL[uro[u] + kk] + sgu[u] * ss * wv[u]) / cc;
            sL[uro[u] + kk] = l;
            wv[u] = cc * wv[u] - ss * l;
          }
        }
        __syncthreads();
      }
      if (!sNch) break;
    }
#else
    for (int c = 0; c < k; c++) {
      for (int i = tid; i < NV; i += NT) sW1[i] = 0.f;
      __syncthreads();
      for (int q = tid; q < sWn[c]; q += NT) sW1[JC_(sWa[c] + q)] = sWd[c] * JV(sWa[c] + q);
      if (tid == 0) sNch = 1;
      __syncthreads();
      const float sg = sWs[c];
      float wv[NDL];
#pragma unroll
      for (int u = 0; u < NDL; u++) wv[u] = tid + NT * u < NV ? sW1[tid + NT * u] : 0.f;
      int c0 = NV;
      for (int q = 0; q < sWn[c]; q++) c0 = min(c0, JC_(sWa[c] + q));
      const int ce = sCE[c0];
      for (int kk = c0; kk <= ce; kk++) {
#pragma unroll
        for (int u = 0; u < NDL; u++) {
          if (tid + NT * u == kk) {
            const float lkk = sL[uro[u] + kk], wk = wv[u];
            const float r2 = lkk * lkk + sg * wk * wk;
            if (r2 <= 1.0e-6f * lkk * lkk) sNch = 0;
            const float r = sqrtf(fmaxf(r2, MINVAL));
            sRed[0] = r / lkk;
            sRed[1] = wk / lkk;
            sL[uro[u] + kk] = r;
            sID[kk] = 1.f / r;
          }
        }
        __syncthreads();
        const float cc = sRed[0], ss = sRed[1];
#pragma unroll
        for (int u = 0; u < NDL; u++) {
          const int i = tid + NT * u;
          if (i < NV && i > kk && i <= ce && ufi[u] <= kk) {
            const float l = (sL[uro[u] + kk] + sg * ss * wv[u]) / cc;
            sL[uro[u] + kk] = l;
            wv[u] = cc * wv[u] - ss * l;
          }
        }
        __syncthreads();
      }
      if (!sNch) break;
    }
#endif
    if (!sNch) {  // (a downdate lost definiteness: refactor)
      refac = true;
      k = 0;
      __syncthreads();
      goto woodbury_retry;
    }
#pragma unroll
    for (int t = 0; t < RT; t++) fq[t] = RID(t) < nefc && rs[t] == S_QUAD;
    if (prof_out.data && tid == 0) A2(long long, prof_out, w, 6) += k;
    k = 0;
  }
#endif
  // the changed rows' Z = H^-1 U columns are kept while the factor is: only rows new to the set are solved for
  int m = 0;
  if (k > 0) {
    if (tid == 0) {
      int used_s = 0;
      for (int c = 0; c < k; c++) {
        sWz[c] = -1;
        for (int z = 0; z < CAP; z++)
          if (sZr[z] == sWr[c]) { sWz[c] = z; used_s |= 1 << z; }
      }
      int nn = 0;
      for (int c = 0; c < k; c++)
        if (sWz[c] < 0) {
          int z = 0;
          while (used_s >> z & 1) z++;  // (a slot no changed row holds: at most k <= CAP are held)
          used_s |= 1 << z;
          sZr[z] = sWr[c];
          sWz[c] = z;
          sNewc[nn++] = c;
        }
      for (int z = 0; z < CAP; z++)
        if (!(used_s >> z & 1)) sZr[z] = -1;
      sNch = nn;
    }
    __syncthreads();
    m = sNch;
  }
  PMARK(2);
  // y = H^-1 grad, then the new changed rows' Z = H^-1 sqrt(D) J' (one solve each, kept while the factor is)
  solve1(GRAD, Y);
  for (int j = 0; j < m; j++) {
    const int c = sNewc[j];
    float* const zc = &sZ[sWz[c] * NV];
    for (int i = tid; i < NV; i += NT) zc[i] = 0.f;
    __syncthreads();
    for (int q = tid; q < sWn[c]; q += NT) zc[JC_(sWa[c] + q)] = sWd[c] * JV(sWa[c] + q);
    __syncthreads();
    solve1(zc, zc);
  }
  float yv[NDL];
#pragma unroll
  for (int u = 0; u < NDL; u++) yv[u] = tid + NT * u < NV ? Y[tid + NT * u] : 0.f;
  if (k > 0) {
    // x = y - Z (S + U' Z)^-1 U' y, S the changed rows' signs (+1 entering, -1 leaving)
    __syncthreads();
    for (int e = tid; e < k * (k + 1); e += NT) {  // (C row-major k x k, then U' y; sparse dots over u's support)
      const int ci = e < k * k ? e / k : e - k * k;
      const float* zc = e < k * k ? &sZ[sWz[e % k] * NV] : Y;
      float sacc = 0.f;
      for (int q = 0; q < sWn[ci]; q++) sacc += JV(sWa[ci] + q) * zc[JC_(sWa[ci] + q)];
      sacc *= sWd[ci];
      if (e < k * k && e % k == ci) sacc += sWs[ci];
      sC[e] = sacc;
    }
    __syncthreads();
    if (tid == 0) {  // (Gaussian elimination with partial pivoting on the k x k capacitance)
      float* C = sC;
      float* rr = sC + k * k;
      int ok = 1;
      for (int c = 0; c < k && ok; c++) {
        int pr = c;
        for (int rw = c + 1; rw < k; rw++)
          if (fabsf(C[rw * k + c]) > fabsf(C[pr * k + c])) pr = rw;
        if (fabsf(C[pr * k + c]) < 1.0e-6f) { ok = 0; break; }
        if (pr != c) {
          for (int j = 0; j < k; j++) { const float x = C[c * k + j]; C[c * k + j] = C[pr * k + j]; C[pr * k + j] = x; }
          const float x = rr[c]; rr[c] = rr[pr]; rr[pr] = x;
        }
        const float ip = 1.f / C[c * k + c];
        for (int rw = c + 1; rw < k; rw++) {
          const float f = C[rw * k + c] * ip;
          for (int j = c; j < k; j++) C[rw * k + j] -= f * C[c * k + j];
          rr[rw] -= f * rr[c];
        }
      }
      if (ok)
        for (int c = k - 1; c >= 0; c--) {
          float x = rr[c];
          for (int j = c + 1; j < k; j++) x -= C[c * k + j] * rr[j];
          rr[c] = x / C[c * k + c];
        }
      sNch = ok;
    }
    __syncthreads();
    if (!sNch) {  // (ill-conditioned: refactor)
      refac = true;
      k = 0;
      __syncthreads();
      goto woodbury_retry;
    }
#pragma unroll
    for (int u = 0; u < NDL; u++) {
      const int i = tid + NT * u;
      if (i < NV) {
        float x = yv[u];
        for (int c = 0; c < k; c++) x -= sZ[sWz[c] * NV + i] * sC[k * k + c];
        yv[u] = x;
      }
    }
  }
  float dec = 0.f, sn = 0.f;
#pragma unroll
  for (int u = 0; u < NDL; u++) {
    const int i = tid + NT * u;
    if (i < NV) {
      const float x = yv[u];
      P[i] = -x;
      dec += GRAD[i] * x;
      sn += x * x;
    }
  }
  const float3 ds_ = bsum3(dec, sn, 0.f);
  const float decrement = ds_.x, snorm = sqrtf(ds_.y);
  PMARK(3);
  if (!first && scale * 0.5f * decrement < tol) break;
  first = 0;

  // line search setup: M p, J p, the quadratic terms along p (the smooth part and the equality rows)
  mulm(P, MP);
  float rj[RT];
  float lg1 = 0.f, lg2 = 0.f;
  for (int i = tid; i < NV; i += NT) {
    lg1 += P[i] * (MA[i] - QSM[i]);
    lg2 += 0.5f * P[i] * MP[i];
  }
#pragma unroll
  for (int t = 0; t < RT; t++) {
    const int r = RID(t);
    rj[t] = 0.f;
    if (r < nefc) {
      rj[t] = jrow(rn[t], ra[t], P);
      if (r < ne) {
        const float jvD = rj[t] * rD[t];
        lg1 += jvD * rx[t];
        lg2 += 0.5f * rj[t] * jvD;
      }
    }
  }
  const float3 qa_ = bsum3(lg1, lg2, 0.f);
  const float qa1 = qa_.x, qa2 = qa_.y;
#if ELL
  // per contact (its first row): the quadratic terms of its rows along p and the cone geometry (solver line search)
  float eq_[RT][3], eq1[RT][3], eq2[RT][3], ec0[RT], eT0[RT], er0[RT];
  int est[RT];
#pragma unroll
  for (int t = 0; t < RT; t++) {
    const int r = RID(t);
    if (r < nefc) sPe[r] = rj[t];
  }
  __syncthreads();
#pragma unroll
  for (int t = 0; t < RT; t++) {
    const int r = RID(t);
    est[t] = -1;
    ec0[t] = eT0[t] = er0[t] = 0.f;
    if (r < nefc && rk[t] == 3 && re0[t] == r) {
      const int dim = rdim[t];
      const float mu = sCe[r];
      float q0 = 0.f, qq1 = 0.f, qq2 = 0.f, ut[5], vt[5], uu = 0.f, uv = 0.f, vv = 0.f, det = 0.f;
      for (int j = 0; j < dim; j++) {
        const float x = sXe[r + j], jv = sPe[r + j], D = sDe[r + j];
        q0 += 0.5f * x * x * D;
        qq1 += jv * D * x;
        qq2 += 0.5f * jv * jv * D;
      }
#pragma unroll
      for (int j = 1; j < 6; j++) {
        if (j < dim) {
          const float uj = sXe[r + j] * sCe[r + j], vj = sPe[r + j] * sCe[r + j];
#pragma unroll
          for (int k2 = 0; k2 < 5; k2++)
            if (k2 < j - 1) { const float djk = uj * vt[k2] - ut[k2] * vj; det += djk * djk; }
          ut[j - 1] = uj;
          vt[j - 1] = vj;
          uu += uj * uj;
          uv += uj * vj;
          vv += vj * vj;
        }
      }
      float vn = 0.f, upar = 0.f, ups = uu;
      if (vv > 0.f) { vn = sqrtf(vv); upar = uv / vn; ups = det / vv; }
      eq_[t][0] = q0; eq_[t][1] = qq1; eq_[t][2] = qq2;
      eq1[t][0] = sXe[r] * mu; eq1[t][1] = rj[t] * mu; eq1[t][2] = ups;
      eq2[t][0] = upar; eq2[t][1] = vn; eq2[t][2] = rD[t] / (mu * mu * (1.f + mu * mu));
      est[t] = ellref(mu, eq_[t], eq1[t], eq2[t], eT0[t], er0[t]);
      ec0[t] = est[t] == S_QUAD ? q0 : (est[t] == S_CONE ? 0.5f * eq2[t][2] * er0[t] * er0[t] : 0.f);
    }
  }
#endif
  // exact line search: 1-D Newton with bisection on the bracket, from alpha 1 (the Newton step: slope -decrement),
  // stopping when a Newton step kept every row on its piece, or at main's tolerance or the slope's rounding noise
  const float gtol = tol * ls_tol * snorm / scale;
  float gtol_acc = gtol;
  float alpha_ls = 1.f, a_lo = 0.f, a_hi = 1.0e30f;
  float wprev = 1.0e30f, f_lo = 0.f, f_hi = 0.f;
  int side = 0;
  int zprev = 0, newton = 1, nev = 0;
#pragma unroll
  for (int t = 0; t < RT; t++) {
    const int r = RID(t);
#if ELL
    if (rk[t] >= 3 && est[t] < 0) continue;
#endif
    if (r >= ne && r < nefc) zprev |= rs[t] << (3 * t);
  }
  if (-decrement >= 0.f) alpha_ls = 0.f;
  else for (int k = 1; k <= LS_MAX; k++) {
    float fd = 0.f, fdd = 0.f, fa = 0.f;
    int z = 0, curved = 0;
#pragma unroll
    for (int t = 0; t < RT; t++) {
      const int r = RID(t);
#if ELL
      if (rk[t] >= 3) {
        if (est[t] >= 0) {
          int st;
          const float3 e3 = ellshift(sCe[r], eq_[t], eq1[t], eq2[t], alpha_ls, ec0[t], eT0[t], er0[t], est[t], st);
          z |= st << (3 * t);
          curved |= st == S_CONE;  // (not piecewise quadratic: no exact stop)
          fd += e3.y;
          fa += fabsf(e3.y);
          fdd += e3.z;
        }
      } else
#endif
      if (r >= ne && r < nefc) {
        float ds, dd;
        const int s = piece(rx[t] + alpha_ls * rj[t], rD[t], rf[t], rk[t], ds, dd);
        z |= s << (3 * t);
        fd += ds * rj[t];
        fa += fabsf(ds * rj[t]);
        fdd += dd * rj[t] * rj[t];
      }
    }
    if (__syncthreads_and(newton && z == zprev && !curved)) break;
    if (++nev > lsmax) {
      if (tid == 0) atomicOr(&overflow_io.data[w], OVF_LS);
      break;
    }
    const float3 f3 = bsum3(fd, fdd, fa);
    fd = f3.x + qa1 + 2.f * qa2 * alpha_ls;
    fdd = f3.y + 2.f * qa2;
    if (nev == 1) gtol_acc = fmaxf(gtol, NOISE_EPS * (f3.z + fabsf(qa1) + fabsf(2.f * qa2 * alpha_ls)));
    if (fabsf(fd) < gtol_acc) break;
    if (fd < 0.f) { a_lo = alpha_ls; f_lo = fd; f_hi *= side < 0 ? 0.5f : 1.f; side = -1; }
    else { a_hi = alpha_ls; f_hi = fd; f_lo *= side > 0 ? 0.5f : 1.f; side = 1; }
    float nx = alpha_ls - fd / fmaxf(fdd, MINVAL);
    newton = nx > a_lo && nx < a_hi;
    // (curved cone zones: Newton can stall at one end of the bracket; when the last step did not halve it,
    // regula falsi on the bracket's slopes, Illinois-weighted)
    if (ELL && __syncthreads_or(curved) && a_hi < 1.0e29f && a_hi - a_lo > 0.5f * wprev) {
      newton = 0;
      const float sx = a_lo - f_lo * (a_hi - a_lo) / fmaxf(f_hi - f_lo, MINVAL);
      if (sx > a_lo && sx < a_hi) nx = sx;
      else nx = 0.5f * (a_lo + a_hi);
    } else if (!newton) nx = a_hi < 1.0e29f ? 0.5f * (a_lo + a_hi) : 2.f * fmaxf(alpha_ls, 1.0e-6f);
    wprev = a_hi < 1.0e29f ? a_hi - a_lo : 1.0e30f;
    if (ELL && nx == alpha_ls) break;  // (the bracket below float resolution, e.g. at a sharp cone zone change)
    zprev = z;
    alpha_ls = nx;
  }
  float dc = 0.f;
#pragma unroll
  for (int t = 0; t < RT; t++) {
    const int r = RID(t);
#if ELL
    if (rk[t] >= 3) {
      int st;
      if (est[t] >= 0) dc += ellshift(sCe[r], eq_[t], eq1[t], eq2[t], alpha_ls, ec0[t], eT0[t], er0[t], est[t], st).x;
    } else
#endif
    if (r >= ne && r < nefc) dc += dcost(rx[t], alpha_ls * rj[t], rD[t], rf[t], rk[t]);
  }
  improvement = -(bsum(dc) + qa1 * alpha_ls + qa2 * alpha_ls * alpha_ls);
  alpha = alpha_ls;
  if (!(improvement > 0.f)) {  // (also NaN: a world that blew up stops instead of iterating to the limit)
    alpha = 0.f;
    improvement = 0.f;
  }
  PMARK(4);
  for (int i = tid; i < NV; i += NT) {
    QACC[i] += alpha * P[i];
    MA[i] += alpha * MP[i];
  }
#pragma unroll
  for (int t = 0; t < RT; t++) {
    rx[t] += alpha * rj[t];
#if ELL
    if (RID(t) < nefc) sXe[RID(t)] = rx[t];
#endif
  }
  __syncthreads();
  PMARK(5);
}

// outputs
for (int i = tid; i < NV; i += NT) {
  A2(float, qacc_out, w, i) = QACC[i];
  A2(float, efc_Ma_out, w, i) = MA[i];
  A2(float, qfrc_constraint_out, w, i) = JTF[i];
}
#pragma unroll
for (int t = 0; t < RT; t++) {
  const int r = RID(t);
  if (r < nefc) {
    float ds, dd, f;
    int s;
#if ELL
    if (rk[t] >= 3) {
      f = 0.f;
      s = rk[t] == 3 ? ellrow(r, re0[t], rdim[t], rx[t], rD[t], f) : S_SAT;
    } else
#endif
    {
      s = piece(rx[t], rD[t], rf[t], rk[t], ds, dd);
      f = -ds;
    }
    A2(float, efc_force_out, w, r) = f;
    A2(int, efc_state_out, w, r) = s;
  }
}
if (tid == 0) A1(int, solver_niter_out, w) = niter;
"""


def supported(m: types.Model, d: types.Data, min_nv: int = _MIN_NV, dense: bool = False) -> bool:
  """dense: also dense pyramidal models (its rows take dense Jacobians; the generic solver is faster there)."""
  return (
    _ON
    # (smaller elliptic models stay with the generic solver: upstream's sharpa_wave (34 dofs) 1.26M -> 1.00M steps/s
    # and aloha_pot (23) 2.59M -> 2.44M here on RTX PRO 4500)
    and min_nv <= m.nv <= NV_MAX
    and d.njmax <= NJ_MAX
    and _vec_bytes(m.nv, d.njmax, m.opt.cone == types.ConeType.ELLIPTIC) <= 47 * 1024
    and (m.is_sparse or m.opt.cone == types.ConeType.ELLIPTIC or dense)
    and d.qacc.device.is_cuda
    and not taped()
    and m.opt.solver == types.SolverType.NEWTON
    and m.opt.integrator != types.IntegratorType.DISCRETE
    and not (m.opt.enableflags & types.EnableBit.SLEEP)
    and not m.opt.deterministic
  )


def preferred(m: types.Model, d: types.Data) -> bool:
  """Whether to solve here ahead of the native solve: the model has rows that solve can't take (equality, tendon,
  ball-limit rows: every world would fall back), and contact rows then stay generic (constraint.hand_mode)."""
  if not (_PREFER and supported(m, d, min_nv=1)):
    return False
  from mujoco_warp._src import solver_c  # noqa: PLC0415

  return not solver_c._fb_static_safe(m)


@cache_kernel
def _solve_cb(
  nv: int,
  njmax: int,
  nm: int,
  warmstart: bool,
  run_qacc_smooth: bool,
  envcap: int,
  ell: bool,
  dense: bool,
  sls: bool = False,
  spf: bool = False,
):
  nwarp = _nwarp(njmax)
  nt = 32 * nwarp
  rt = (njmax + nt - 1) // nt
  ntri = nv * (nv + 1) // 2
  # shared budget (48 KB static): the factor, the vectors, then M's entries and the Jacobian entries if they fit
  left = 48 * 1024 - 4 * (envcap + (11 + nwarp + 2 * _CAP) * nv) - 512
  nmc = nm if 4 * nm <= min(4096, left // 3) and _CACHE else 1
  left -= 4 * nmc
  jc = max(1, min(_JC, left // 6)) if _CACHE else 1
  # (100 KB shared per SM (sm_89, sm_120), 1 KB reserved per block; without the bound the compiler takes registers for
  # fewer worlds than fit: three_humanoids 2300 vs 3270 us per step on RTX PRO 6000)
  smem = 4 * (envcap + (13 + nwarp) * nv + nmc + 8 * (_CAP + 1) + 4 * nwarp + 4 + 4 * njmax * ell) + 6 * jc  # (a lower bound)
  smem += 4 * _CAP * nv if spf and not _UPD else 0  # (SPF: Woodbury's columns in place of the rank-1 updates)
  sw = (nv + 31) // 32
  bw = nv * sw + (nv * sw + 1) // 2  # (SPF: the pattern's bitsets and per-word prefix counts)
  minb = _MINB if _MINB >= 0 else min(65536 // (80 * nt), 100 * 1024 // (smem + 1024))  # (>= 80 registers)
  src = (
    f"#define NV {nv}\n#define NTRI {ntri}\n#define ENVCAP {envcap}\n#define NJ {njmax}\n#define RT {rt}\n#define NDL {(nv + nt - 1) // nt}\n"
    f"#define ELL {int(ell)}\n#define DENSE {int(dense)}\n#define NWARP {nwarp}\n#define CAP {_CAP}\n#define UPD {int(_UPD)}\n#define UPAR {int(_UPAR and not spf)}\n"
    f"#define NMC {nmc}\n#define JC {jc}\n#define SLS {int(sls)}\n#define HSHFL {int(_HSHFL)}\n#define ROWB {int(_ROWB)}\n#define ENVSCAN {int(_ENVSCAN)}\n#define JTFF {int(_JTFF)}\n"
    f"#define SPF {int(spf)}\n#define SW {sw}\n#define BW {bw}\n#define BITSH {int(spf and 2 * bw <= envcap)}\n"
    f"#define LS_MAX {_LS_MAX}\n#define WARMSTART {int(warmstart)}\n#define RUN_QS {int(run_qacc_smooth)}\n"
    f"#define OVF_IT {int(types.OverflowType.ITERATIONS)}\n#define OVF_LS {int(types.OverflowType.LS_ITERATIONS)}\n"
  )
  src += (
    _sl_src(sls)
    .replace("@S_SAT@", str(int(types.ConstraintState.SATISFIED.value)))
    .replace("@S_QUAD@", str(int(types.ConstraintState.QUADRATIC.value)))
    .replace("@S_LNEG@", str(int(types.ConstraintState.LINEARNEG.value)))
    .replace("@S_LPOS@", str(int(types.ConstraintState.LINEARPOS.value)))
    .replace("@S_CONE@", str(int(types.ConstraintState.CONE.value)))
    .replace("@T_ELL@", str(int(types.ConstraintType.CONTACT_ELLIPTIC.value)))
    .replace("@MINVAL@", repr(float(types.MJ_MINVAL)))
  )

  @wp.func_native(src)
  def solve_world(
    wid: int,
    opt_tolerance: wp.array[float],
    opt_ls_tolerance: wp.array[float],
    opt_iterations: int,
    opt_ls_iterations: int,
    M_rownnz: wp.array[int],
    M_rowadr: wp.array[int],
    M_colind: wp.array[int],
    M_hinit_i: wp.array[int],
    M_first: wp.array[int],
    M_tri: wp.array[int],
    M_tadr: wp.array[int],
    M_tk: wp.array[int],
    M_tm: wp.array[int],
    M_in: wp.array2d[float],
    ne_in: wp.array[int],
    nf_in: wp.array[int],
    nefc_in: wp.array[int],
    J_rownnz: wp.array2d[int],
    J_rowadr: wp.array2d[int],
    J_colind: wp.array3d[int],
    J_in: wp.array3d[float],
    efc_D_in: wp.array2d[float],
    efc_aref_in: wp.array2d[float],
    efc_frictionloss_in: wp.array2d[float],
    efc_type_in: wp.array2d[int],
    efc_id_in: wp.array2d[int],
    opt_impratio_invsqrt: wp.array[float],
    nacon_in: wp.array[int],
    contact_dim_in: wp.array[int],
    contact_friction_in: wp.array[types.vec5],
    contact_efc_address_in: wp.array2d[int],
    qfrc_smooth_in: wp.array2d[float],
    qacc_warmstart_in: wp.array2d[float],
    qacc_smooth_in: wp.array2d[float],
    qacc_out: wp.array2d[float],
    efc_Ma_out: wp.array2d[float],
    efc_force_out: wp.array2d[float],
    efc_state_out: wp.array2d[int],
    qfrc_constraint_out: wp.array2d[float],
    solver_niter_out: wp.array[int],
    overflow_io: wp.array[int],
    L_scr: wp.array2d[float],
    world_mask: wp.array[int],
    world_list: wp.array[int],
    prof_out: wp.array2d[wp.int64],
    spill_list: wp.array[int],
    spill_count: wp.array[int],
  ): ...

  @wp.kernel(
    module="unique",
    enable_backward=False,
    module_options={"fast_math": True},
    launch_bounds=(nt, minb) if minb > 0 else None,
  )
  def kernel(
    opt_tolerance: wp.array[float],
    opt_ls_tolerance: wp.array[float],
    opt_iterations: int,
    opt_ls_iterations: int,
    M_rownnz: wp.array[int],
    M_rowadr: wp.array[int],
    M_colind: wp.array[int],
    M_hinit_i: wp.array[int],
    M_first: wp.array[int],
    M_tri: wp.array[int],
    M_tadr: wp.array[int],
    M_tk: wp.array[int],
    M_tm: wp.array[int],
    M_in: wp.array2d[float],
    ne_in: wp.array[int],
    nf_in: wp.array[int],
    nefc_in: wp.array[int],
    J_rownnz: wp.array2d[int],
    J_rowadr: wp.array2d[int],
    J_colind: wp.array3d[int],
    J_in: wp.array3d[float],
    efc_D_in: wp.array2d[float],
    efc_aref_in: wp.array2d[float],
    efc_frictionloss_in: wp.array2d[float],
    efc_type_in: wp.array2d[int],
    efc_id_in: wp.array2d[int],
    opt_impratio_invsqrt: wp.array[float],
    nacon_in: wp.array[int],
    contact_dim_in: wp.array[int],
    contact_friction_in: wp.array[types.vec5],
    contact_efc_address_in: wp.array2d[int],
    qfrc_smooth_in: wp.array2d[float],
    qacc_warmstart_in: wp.array2d[float],
    qacc_smooth_in: wp.array2d[float],
    qacc_out: wp.array2d[float],
    efc_Ma_out: wp.array2d[float],
    efc_force_out: wp.array2d[float],
    efc_state_out: wp.array2d[int],
    qfrc_constraint_out: wp.array2d[float],
    solver_niter_out: wp.array[int],
    overflow_io: wp.array[int],
    L_scr: wp.array2d[float],
    world_mask: wp.array[int],
    world_list: wp.array[int],
    world_count: wp.array[int],
    nblk: int,
    prof_out: wp.array2d[wp.int64],
    spill_list: wp.array[int],
    spill_count: wp.array[int],
  ):
    wid, lane = wp.tid()
    n = int(1)
    if world_list:  # (a list of worlds: the blocks stride over it)
      n = (world_count[0] - wid + nblk - 1) // nblk
    for it in range(n):
      solve_world(
        wid + it * nblk,
        opt_tolerance,
        opt_ls_tolerance,
        opt_iterations,
        opt_ls_iterations,
        M_rownnz,
        M_rowadr,
        M_colind,
        M_hinit_i,
        M_first,
        M_tri,
        M_tadr,
        M_tk,
        M_tm,
        M_in,
        ne_in,
        nf_in,
        nefc_in,
        J_rownnz,
        J_rowadr,
        J_colind,
        J_in,
        efc_D_in,
        efc_aref_in,
        efc_frictionloss_in,
        efc_type_in,
        efc_id_in,
        opt_impratio_invsqrt,
        nacon_in,
        contact_dim_in,
        contact_friction_in,
        contact_efc_address_in,
        qfrc_smooth_in,
        qacc_warmstart_in,
        qacc_smooth_in,
        qacc_out,
        efc_Ma_out,
        efc_force_out,
        efc_state_out,
        qfrc_constraint_out,
        solver_niter_out,
        overflow_io,
        L_scr,
        world_mask,
        world_list,
        prof_out,
        spill_list,
        spill_count,
      )

  return kernel


_M_AUX = {}


def _m_aux(m: types.Model):
  """Per dof the first column of its row of M (the envelope M alone gives), and M's columns below the diagonal:
  per dof i the rows k > i with an entry (i, k) and their addresses (CSR offsets, rows, addresses)."""
  key = id(m.M_colind)
  if key not in _M_AUX or _M_AUX[key][0] is not m.M_colind:
    colind = m.M_colind.numpy()
    rowadr = m.M_rowadr.numpy()
    rownnz = m.M_rownnz.numpy()
    first = np.array([colind[rowadr[i]] for i in range(m.nv)], dtype=np.int32)
    cols = [[] for _ in range(m.nv)]
    for k in range(m.nv):
      for q in range(rowadr[k], rowadr[k] + rownnz[k]):
        if colind[q] != k:
          cols[colind[q]].append((k, q))
    tadr = np.zeros(m.nv + 1, dtype=np.int32)
    for i in range(m.nv):
      tadr[i + 1] = tadr[i] + len(cols[i])
    tk = np.array([k for c in cols for k, _ in c] or [0], dtype=np.int32)
    tm = np.array([q for c in cols for _, q in c] or [0], dtype=np.int32)
    dev = m.M_colind.device
    hinit = m.M_hinit_i.numpy()
    tri = np.array([hinit[q] << 16 | colind[q] for q in range(len(hinit))] or [0], dtype=np.int32)
    # shared capacity for the factor: M's envelope plus the two largest trees coupled by a contact (more: L_scr)
    menv = int(sum(i - first[i] + 1 for i in range(m.nv)))
    sizes = [0, 0] + sorted(np.diff([i for i in range(m.nv) if first[i] == i] + [m.nv]).tolist())
    envcap = min(m.nv * (m.nv + 1) // 2, menv + sizes[-1] * sizes[-2]) if _ENVCAP else m.nv * (m.nv + 1) // 2
    _M_AUX[key] = (m.M_colind, tuple(wp.array(a, dtype=int, device=dev) for a in (first, tri, tadr, tk, tm)), envcap)
  return _M_AUX[key][1], _M_AUX[key][2]


_SCR = {}  # id(d.qacc): (d.qacc, the factor's global scratch)
PROF = None  # (cycles per phase and world: zones, H, factor, solve, LS setup + search, update)


def solve(m: types.Model, d: types.Data, worlds: wp.array | None = None, wlist=None):
  """wlist: (worlds, their count, blocks): the blocks stride over the listed worlds only."""
  from mujoco_warp._src import smooth  # noqa: PLC0415

  warmstart = not (m.opt.disableflags & types.DisableBit.WARMSTART)
  aux, envcap = _m_aux(m)
  if not m.is_sparse:  # (dense rows: the full triangle)
    envcap = m.nv * (m.nv + 1) // 2
  ell = m.opt.cone == types.ConeType.ELLIPTIC
  envcap = _grow_env(m.nv, d.njmax, ell, _cap_env(m.nv, d.njmax, ell, envcap))
  ntri = m.nv * (m.nv + 1) // 2
  # (the factor in shared memory; the worlds whose envelope exceeds it go to a second launch, the factor in global)
  spf = _SPF and m.is_sparse
  sls = _SLS and wlist is None and worlds is None and 1 < envcap < ntri and not spf
  args = (m.nv, d.njmax, m.M_hinit_i.shape[0], warmstart, not smooth.skip_qacc_smooth(m, d), envcap, ell, not m.is_sparse)
  sw = (m.nv + 31) // 32
  nscr = m.nv * sw + (m.nv * sw + 1) // 2 + ntri + (ntri + 1) // 2 + 8 if spf else ntri  # (SPF: pattern, columns, values)
  scr = None
  if envcap < ntri or spf:  # (kept off Data: its array set stays the one put_data made)
    key = id(d.qacc)
    if key not in _SCR or _SCR[key][0] is not d.qacc or _SCR[key][1].shape != (d.nworld, nscr):
      _SCR[key] = (
        d.qacc,
        wp.empty((d.nworld, nscr), dtype=float, device=d.qacc.device),
        wp.empty(d.nworld, dtype=int, device=d.qacc.device),
        wp.zeros(1, dtype=int, device=d.qacc.device),
      )
    scr, spill_list, spill_count = _SCR[key][1:]

  def launch(kernel, dim, scr, wmask, wl, wc, nblk, sl, sc):
    wp.launch_tiled(
      kernel,
      dim=dim,
      inputs=[
        m.opt.tolerance,
        m.opt.ls_tolerance,
        m.opt.iterations,
        m.opt.ls_iterations,
        m.M_rownnz,
        m.M_rowadr,
        m.M_colind,
        m.M_hinit_i,
        *aux,
        d.M,
        d.ne,
        d.nf,
        d.nefc,
        d.efc.J_rownnz,
        d.efc.J_rowadr,
        d.efc.J_colind,
        d.efc.J,
        d.efc.D,
        d.efc.aref,
        d.efc.frictionloss,
        d.efc.type,
        d.efc.id,
        m.opt.impratio_invsqrt,
        d.nacon,
        d.contact.dim,
        d.contact.friction,
        d.contact.efc_address,
        d.qfrc_smooth,
        d.qacc_warmstart,
        d.qacc_smooth,
        d.qacc,
        d.efc.Ma,
        d.efc.force,
        d.efc.state,
        d.qfrc_constraint,
        d.solver_niter,
        d.overflow,
        scr,
        wmask,
        wl,
        wc,
        nblk,
        PROF,
        sl,
        sc,
      ],
      block_dim=32 * _nwarp(d.njmax),
    )

  if sls:
    spill_count.zero_()
    launch(_solve_cb(*args, True), d.nworld, None, None, None, None, 0, spill_list, spill_count)
    nb = min(d.nworld, max(1, _minb(m.nv, d.njmax, ell, envcap)) * d.qacc.device.sm_count)  # (a full wave)
    launch(_solve_cb(*args), nb, scr, None, spill_list, spill_count, nb, None, None)
  elif wlist is None:
    launch(_solve_cb(*args, False, spf), d.nworld, scr, worlds, None, None, 0, None, None)
  else:
    launch(_solve_cb(*args, False, spf), wlist[2], scr, worlds, wlist[0], wlist[1], wlist[2], None, None)
