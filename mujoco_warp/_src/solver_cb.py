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

NV_MAX = 128
NJ_MAX = 256  # (rows per lane in registers: at most 8)
_ON = os.environ.get("MJW_CB", "1") == "1"
_MIN_NV = int(os.environ.get("MJW_CB_MIN_NV", "41"))  # (below: the native and fused solves)
_LS_MAX = 40
_PREFER = os.environ.get("MJW_CB_PREFER", "0") == "1"  # (experiment: models with rows the native solve can't take; myoarm +34%)
_NWARP = int(os.environ.get("MJW_CB_WARPS", "4"))  # (warps per world)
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
#define MINVAL @MINVAL@f
#define NOISE_EPS 9.5367432e-7f
const int tid = threadIdx.x, lane = tid & 31, wrp = tid >> 5;
const int w = wid;
long long tp = clock64();
#define PMARK(k) do { if (prof_out.data) { __syncthreads(); long long tn = clock64(); if (tid == 0) A2(long long, prof_out, w, k) += tn - tp; tp = tn; } } while (0)
__shared__ float sLe[ENVCAP];  // (the factor when its envelope fits, else L_scr)
__shared__ int sRo[NV], sEnv;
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
const int ne = min(A1(int, ne_in, w), nefc);
const int nf = min(A1(int, nf_in, w), nefc - ne);
const float tol = A1(float, opt_tolerance, w % opt_tolerance.shape[0]);
const float ls_tol = A1(float, opt_ls_tolerance, w % opt_ls_tolerance.shape[0]);
const int lsmax = min(LS_MAX, max(1, opt_ls_iterations));
const int nM = M_hinit_i.shape[0];
// the world's rows: their Jacobian entries in shared memory when they fit (jc), else read from global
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
const bool mc = nM <= NMC;
if (mc)
  for (int k = tid; k < nM; k += NT) sMv[k] = A2(float, M_in, w, k);
__syncthreads();
#define JV(q) (jc ? sJv[q] : A3(float, J_in, w, 0, q))
#define JC_(q) (jc ? (int)sJc[q] : A3(int, J_colind, w, 0, q))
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
#pragma unroll
for (int t = 0; t < RT; t++) {
  const int r = tid + NT * t;
  rx[t] = rD[t] = rf[t] = 0.f;
  rs[t] = S_SAT;
  rn[t] = ra[t] = rcm[t] = 0;
  if (r < nefc) {
    const int n = A2(int, J_rownnz, w, r), a = A2(int, J_rowadr, w, r);
    rn[t] = n;
    ra[t] = a;
    rx[t] = jrow(n, a, QACC) - A2(float, efc_aref_in, w, r);
    rD[t] = A2(float, efc_D_in, w, r);
    rf[t] = kind(r) == 1 ? A2(float, efc_frictionloss_in, w, r) : 0.f;
    int cm = NV;
    for (int q = 0; q < n; q++) cm = min(cm, JC_(a + q));
    rcm[t] = cm;
  }
}

// the envelope (each row's first nonzero column) from M and every row, active or not: fixed for this solve, so
// the factor of one iteration's active set updates within it; and its independent blocks (a split at s where no
// row from s on reaches left of s: decoupled trees, as islands), whose columns are factored in lockstep
for (int i = tid; i < NV; i += NT) sF[i] = A1(int, M_first, i);
__syncthreads();
#pragma unroll
for (int t = 0; t < RT; t++)
  for (int q = 0; q < rn[t]; q++) atomicMin(&sF[JC_(ra[t] + q)], rcm[t]);
__syncthreads();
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
__syncthreads();
const int T = sT;
float* const sL = sEnv <= ENVCAP ? sLe : &A2(float, L_scr, w, 0);
int ucs[NDL], uce[NDL], ufi[NDL], uro[NDL];
#pragma unroll
for (int u = 0; u < NDL; u++) {
  const int i = tid + NT * u;
  ucs[u] = i < NV ? sCS[i] : 0;
  uce[u] = i < NV ? sCE[i] : 0;
  ufi[u] = i < NV ? sF[i] : NV;
  uro[u] = i < NV ? sRo[i] : 0;
}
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
int fq[RT];  // (the rows quadratic in the current factor)
#pragma unroll
for (int t = 0; t < RT; t++) fq[t] = 0;

int niter = 0, first = 1;
float improvement = 0.f, alpha = 1.f;
for (;;) {
  // zones and forces at the current point, J' f (each warp its rows into its own copy), the gradient
  for (int i = tid; i < NWARP * NV; i += NT) sJTFw[i] = 0.f;
  __syncthreads();
  float* const jtfw = sJTFw + wrp * NV;
#pragma unroll
  for (int t = 0; t < RT; t++) {
    const int r = tid + NT * t;
    float fo = 0.f;
    if (r < nefc) {
      float ds, dd;
      rs[t] = piece(rx[t], rD[t], rf[t], kind(r), ds, dd);
      fo = -ds;
    }
    for (unsigned b = __ballot_sync(FULL, fo != 0.f); b; b &= b - 1) {  // (the warp's rows one at a time)
      const int l = __ffs(b) - 1;
      const float f = __shfl_sync(FULL, fo, l);
      const int n = __shfl_sync(FULL, rn[t], l), a = __shfl_sync(FULL, ra[t], l);
      for (int q = lane; q < n; q += 32) jtfw[JC_(a + q)] += f * JV(a + q);
      __syncwarp();
    }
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
      const int r = tid + NT * t;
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
  int k = refac ? 0 : nch;
woodbury_retry:
  if (refac) {
    for (int z = tid; z < CAP; z += NT) sZr[z] = -1;
    // H = M + sum over quadratic rows D J' J
    for (int e = tid; e < sEnv; e += NT) sL[e] = 0.f;
    __syncthreads();
    for (int q = tid; q < nM; q += NT) {
      const int e = A1(int, M_tri, q);
      sL[TRI(e >> 16, e & 0xffff)] = MV(q);
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < RT; t++) {  // (each warp its rows one at a time, the lanes over the row's entry pairs)
      fq[t] = tid + NT * t < nefc && rs[t] == S_QUAD;
      for (unsigned b = __ballot_sync(FULL, fq[t]); b; b &= b - 1) {
        const int l = __ffs(b) - 1;
        const float D = __shfl_sync(FULL, rD[t], l);
        const int n = __shfl_sync(FULL, rn[t], l), a = __shfl_sync(FULL, ra[t], l);
        for (int pq = lane; pq < n * (n + 1) / 2; pq += 32) {
          int pa = (int)((sqrtf((float)(8 * pq + 1)) - 1.f) * 0.5f);
          if ((pa + 1) * (pa + 2) / 2 <= pq) pa++;
          if (pa * (pa + 1) / 2 > pq) pa--;
          const int pb = pq - pa * (pa + 1) / 2;
          const int ca = JC_(a + pa), cb = JC_(a + pb);
          const int e = ca >= cb ? TRI(ca, cb) : TRI(cb, ca);
          const float v = D * JV(a + pa) * JV(a + pb);
          if (NWARP == 1) sL[e] += v;
          else atomicAdd(&sL[e], v);  // (other warps' rows may share the entry)
        }
        __syncwarp();
      }
    }
    __syncthreads();
    PMARK(1);
    // Cholesky in place within the envelope, left-looking (column k from the finished columns), the blocks in
    // lockstep; each row's owner keeps its sum of squares, so the pivot needs no reduction
    float usq[NDL];
#pragma unroll
    for (int u = 0; u < NDL; u++) usq[u] = 0.f;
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
    if (prof_out.data && tid == 0) A2(long long, prof_out, w, 7) += 1;
  } else if (!UPD && prof_out.data && tid == 0) {
    A2(long long, prof_out, w, 6) += k;
  }
#if UPD
  // rank-1 updates (downdates) of the factor by the changed rows' sqrt(D) J, one sweep over each row's columns
  // from its first one to its envelope block's end; the factor keeps them (no capacity), a failed downdate refactors
  if (k > 0) {
#if UPAR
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
    for (int t = 0; t < RT; t++) fq[t] = tid + NT * t < nefc && rs[t] == S_QUAD;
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
    const int r = tid + NT * t;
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
  // exact line search: 1-D Newton with bisection on the bracket, from alpha 1 (the Newton step: slope -decrement),
  // stopping when a Newton step kept every row on its piece, or at main's tolerance or the slope's rounding noise
  const float gtol = tol * ls_tol * snorm / scale;
  float gtol_acc = gtol;
  float alpha_ls = 1.f, a_lo = 0.f, a_hi = 1.0e30f;
  int zprev = 0, newton = 1, nev = 0;
#pragma unroll
  for (int t = 0; t < RT; t++) {
    const int r = tid + NT * t;
    if (r >= ne && r < nefc) zprev |= rs[t] << (3 * t);
  }
  if (-decrement >= 0.f) alpha_ls = 0.f;
  else for (int k = 1; k <= LS_MAX; k++) {
    float fd = 0.f, fdd = 0.f, fa = 0.f;
    int z = 0;
#pragma unroll
    for (int t = 0; t < RT; t++) {
      const int r = tid + NT * t;
      if (r >= ne && r < nefc) {
        float ds, dd;
        const int s = piece(rx[t] + alpha_ls * rj[t], rD[t], rf[t], kind(r), ds, dd);
        z |= s << (3 * t);
        fd += ds * rj[t];
        fa += fabsf(ds * rj[t]);
        fdd += dd * rj[t] * rj[t];
      }
    }
    if (__syncthreads_and(newton && z == zprev)) break;
    if (++nev > lsmax) {
      if (tid == 0) atomicOr(&overflow_io.data[w], OVF_LS);
      break;
    }
    const float3 f3 = bsum3(fd, fdd, fa);
    fd = f3.x + qa1 + 2.f * qa2 * alpha_ls;
    fdd = f3.y + 2.f * qa2;
    if (nev == 1) gtol_acc = fmaxf(gtol, NOISE_EPS * (f3.z + fabsf(qa1) + fabsf(2.f * qa2 * alpha_ls)));
    if (fabsf(fd) < gtol_acc) break;
    if (fd < 0.f) a_lo = alpha_ls;
    else a_hi = alpha_ls;
    float nx = alpha_ls - fd / fmaxf(fdd, MINVAL);
    newton = nx > a_lo && nx < a_hi;
    if (!newton) nx = a_hi < 1.0e29f ? 0.5f * (a_lo + a_hi) : 2.f * fmaxf(alpha_ls, 1.0e-6f);
    zprev = z;
    alpha_ls = nx;
  }
  float dc = 0.f;
#pragma unroll
  for (int t = 0; t < RT; t++) {
    const int r = tid + NT * t;
    if (r >= ne && r < nefc) dc += dcost(rx[t], alpha_ls * rj[t], rD[t], rf[t], kind(r));
  }
  improvement = -(bsum(dc) + qa1 * alpha_ls + qa2 * alpha_ls * alpha_ls);
  alpha = alpha_ls;
  if (improvement <= 0.f) {
    alpha = 0.f;
    improvement = 0.f;
  }
  PMARK(4);
  for (int i = tid; i < NV; i += NT) {
    QACC[i] += alpha * P[i];
    MA[i] += alpha * MP[i];
  }
#pragma unroll
  for (int t = 0; t < RT; t++) rx[t] += alpha * rj[t];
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
  const int r = tid + NT * t;
  if (r < nefc) {
    float ds, dd;
    const int s = piece(rx[t], rD[t], rf[t], kind(r), ds, dd);
    A2(float, efc_force_out, w, r) = -ds;
    A2(int, efc_state_out, w, r) = s;
  }
}
if (tid == 0) A1(int, solver_niter_out, w) = niter;
"""


def supported(m: types.Model, d: types.Data, min_nv: int = _MIN_NV) -> bool:
  return (
    _ON
    and min_nv <= m.nv <= NV_MAX
    and d.njmax <= NJ_MAX
    and m.is_sparse
    and d.qacc.device.is_cuda
    and not taped()
    and m.opt.solver == types.SolverType.NEWTON
    and m.opt.cone == types.ConeType.PYRAMIDAL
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
def _solve_cb(nv: int, njmax: int, nm: int, warmstart: bool, run_qacc_smooth: bool, envcap: int):
  nt = 32 * _NWARP
  rt = (njmax + nt - 1) // nt
  ntri = nv * (nv + 1) // 2
  # shared budget (48 KB static): the factor, the vectors, then M's entries and the Jacobian entries if they fit
  left = 48 * 1024 - 4 * (envcap + (11 + _NWARP + 2 * _CAP) * nv) - 512
  nmc = nm if 4 * nm <= min(4096, left // 3) and _CACHE else 1
  left -= 4 * nmc
  jc = max(1, min(_JC, left // 6)) if _CACHE else 1
  # (100 KB shared per SM (sm_89, sm_120), 1 KB reserved per block; without the bound the compiler takes registers for
  # fewer worlds than fit: three_humanoids 2300 vs 3270 us per step on RTX PRO 6000)
  smem = 4 * (envcap + (13 + _NWARP) * nv + nmc + 8 * (_CAP + 1) + 4 * _NWARP + 4) + 6 * jc  # (a lower bound)
  minb = _MINB if _MINB >= 0 else min(65536 // (80 * nt), 100 * 1024 // (smem + 1024))  # (>= 80 registers)
  src = (
    f"#define NV {nv}\n#define NTRI {ntri}\n#define ENVCAP {envcap}\n#define NJ {njmax}\n#define RT {rt}\n#define NDL {(nv + nt - 1) // nt}\n"
    f"#define NWARP {_NWARP}\n#define CAP {_CAP}\n#define UPD {int(_UPD)}\n#define UPAR {int(_UPAR)}\n"
    f"#define NMC {nmc}\n#define JC {jc}\n"
    f"#define LS_MAX {_LS_MAX}\n#define WARMSTART {int(warmstart)}\n#define RUN_QS {int(run_qacc_smooth)}\n"
    f"#define OVF_IT {int(types.OverflowType.ITERATIONS)}\n#define OVF_LS {int(types.OverflowType.LS_ITERATIONS)}\n"
  )
  src += (
    _SRC.replace("@S_SAT@", str(int(types.ConstraintState.SATISFIED.value)))
    .replace("@S_QUAD@", str(int(types.ConstraintState.QUADRATIC.value)))
    .replace("@S_LNEG@", str(int(types.ConstraintState.LINEARNEG.value)))
    .replace("@S_LPOS@", str(int(types.ConstraintState.LINEARPOS.value)))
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
    prof_out: wp.array2d[wp.int64],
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
    prof_out: wp.array2d[wp.int64],
  ):
    wid, lane = wp.tid()
    solve_world(
      wid,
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
      prof_out,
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


PROF = None  # (cycles per phase and world: zones, H, factor, solve, LS setup + search, update)


def solve(m: types.Model, d: types.Data):
  from mujoco_warp._src import smooth  # noqa: PLC0415

  warmstart = not (m.opt.disableflags & types.DisableBit.WARMSTART)
  aux, envcap = _m_aux(m)
  kernel = _solve_cb(m.nv, d.njmax, m.M_hinit_i.shape[0], warmstart, not smooth.skip_qacc_smooth(m, d), envcap)
  ntri = m.nv * (m.nv + 1) // 2
  scr = getattr(d, "_cb_L", None)
  if envcap < ntri and (scr is None or scr.shape != (d.nworld, ntri)):
    scr = d._cb_L = wp.empty((d.nworld, ntri), dtype=float, device=d.qacc.device)
  wp.launch_tiled(
    kernel,
    dim=d.nworld,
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
      scr if envcap < ntri else None,
      PROF,
    ],
    block_dim=32 * _NWARP,
  )
