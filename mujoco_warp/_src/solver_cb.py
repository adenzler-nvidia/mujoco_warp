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
"""Newton solve for up to NV_MAX dofs, one warp per world, on the generic sparse rows.

The Hessian and its factor are a packed lower triangle in shared memory. The factorization keeps each row's
envelope (its first nonzero column): M and the active rows couple only the trees they touch, so decoupled trees
(islands) factor as separate blocks and coupled ones as one larger block, with no change of code path.
"""

import os

import numpy as np
import warp as wp

from mujoco_warp._src import types
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import taped

NV_MAX = 128
NJ_MAX = 256  # (rows per lane in registers: at most 8)
_ON = os.environ.get("MJW_CB", "0") == "1"  # (experiment: off until it beats the generic solver)
_MIN_NV = int(os.environ.get("MJW_CB_MIN_NV", "41"))  # (below: the native and fused solves)
_LS_MAX = 40
_CACHE = os.environ.get("MJW_CB_CACHE", "1") == "1"  # (M and J entries in shared memory: fewer worlds per SM)
_JC = int(os.environ.get("MJW_CB_JC", "1024"))  # (Jacobian entries cached per world; more: global reads)

_SRC = r"""
#define FULL 0xffffffffu
#define A1(T, a, i) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0]))
#define A2(T, a, i, j) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1]))
#define A3(T, a, i, j, k) \
  (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1] + (size_t)(k) * (a).strides[2]))
#define TRI(i, j) ((i) * ((i) + 1) / 2 + (j))
#define S_SAT @S_SAT@
#define S_QUAD @S_QUAD@
#define S_LNEG @S_LNEG@
#define S_LPOS @S_LPOS@
#define MINVAL @MINVAL@f
#define NOISE_EPS 9.5367432e-7f
const int lane = threadIdx.x & 31;
const int w = wid;
long long tp = clock64();
#define PMARK(k) do { if (prof_out.data) { long long tn = clock64(); if (lane == 0) A2(long long, prof_out, w, k) += tn - tp; tp = tn; } } while (0)
__shared__ float sL[NTRI];
__shared__ float sV[8 * NV];
__shared__ int sF[NV];
__shared__ float sID[NV];  // (1 / the factor's diagonal)
__shared__ int sCS[NV], sCE[NV];  // (per column its envelope block's first and last column)
__shared__ int sT;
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
float* const Y = sV + 7 * NV;
auto wsum = [](float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
  return v;
};
const int nefc = min(A1(int, nefc_in, w), NJ);
const int ne = min(A1(int, ne_in, w), nefc);
const int nf = min(A1(int, nf_in, w), nefc - ne);
const float tol = A1(float, opt_tolerance, w % opt_tolerance.shape[0]);
const float ls_tol = A1(float, opt_ls_tolerance, w % opt_ls_tolerance.shape[0]);
const int lsmax = min(LS_MAX, max(1, opt_ls_iterations));
const int nM = M_hinit_i.shape[0];
// the world's rows: their Jacobian entries in shared memory when they fit (jc), else read from global
int used = 0;
for (int r = lane; r < nefc; r += 32) used = max(used, A2(int, J_rowadr, w, r) + A2(int, J_rownnz, w, r));
for (int o = 16; o > 0; o >>= 1) used = max(used, __shfl_xor_sync(FULL, used, o));
const bool jc = used <= JC;
if (jc)
  for (int q = lane; q < used; q += 32) {
    sJv[q] = A3(float, J_in, w, 0, q);
    sJc[q] = (short)A3(int, J_colind, w, 0, q);
  }
const bool mc = nM <= NMC;
if (mc)
  for (int k = lane; k < nM; k += 32) sMv[k] = A2(float, M_in, w, k);
__syncwarp();
#define JV(q) (jc ? sJv[q] : A3(float, J_in, w, 0, q))
#define JC_(q) (jc ? (int)sJc[q] : A3(int, J_colind, w, 0, q))
#define MV(k) (mc ? sMv[k] : A2(float, M_in, w, k))

// M x into out: lane l the rows l, l + 32, ..: row i's lower CSR entries, then column i below the diagonal
// (M_tadr / M_tk / M_tm: per dof the rows k > i of its column and their entries), no atomics
auto mulm = [&](const float* x, float* out) {
  __syncwarp();
  for (int i = lane; i < NV; i += 32) {
    const int a = A1(int, M_rowadr, i), n = A1(int, M_rownnz, i);
    float s = 0.f;
    for (int q = 0; q < n; q++) s += MV(a + q) * x[A1(int, M_colind, a + q)];
    for (int q = A1(int, M_tadr, i); q < A1(int, M_tadr, i + 1); q++) s += MV(A1(int, M_tm, q)) * x[A1(int, M_tk, q)];
    out[i] = s;
  }
  __syncwarp();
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
for (int i = lane; i < NV; i += 32) {
  float q = A2(float, qacc_warmstart_in, w, i);
  if (RUN_QS && (nefc == 0 || !WARMSTART)) q = A2(float, qacc_smooth_in, w, i);
  QACC[i] = q;
  QSM[i] = A2(float, qfrc_smooth_in, w, i);
  tr += A2(float, M_in, w, A1(int, M_rowadr, i) + A1(int, M_rownnz, i) - 1);
}
const float scale = 1.f / fmaxf(MINVAL, wsum(tr));
__syncwarp();
mulm(QACC, MA);
float rx[RT], rD[RT], rf[RT];
int rs[RT], rcm[RT], rn[RT], ra[RT];  // (per row: zone, first column, entries, their start)
#pragma unroll
for (int t = 0; t < RT; t++) {
  const int r = lane + 32 * t;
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

int niter = 0, first = 1;
float improvement = 0.f, alpha = 1.f;
for (;;) {
  // zones and forces at the current point, J' f, the gradient
  for (int i = lane; i < NV; i += 32) JTF[i] = 0.f;
  __syncwarp();
  float fo[RT];
#pragma unroll
  for (int t = 0; t < RT; t++) {
    const int r = lane + 32 * t;
    fo[t] = 0.f;
    if (r < nefc) {
      float ds, dd;
      rs[t] = piece(rx[t], rD[t], rf[t], kind(r), ds, dd);
      fo[t] = -ds;
    }
    // (rows one at a time, the lanes over its entries: distinct columns, no atomics)
    for (unsigned b = __ballot_sync(FULL, fo[t] != 0.f); b; b &= b - 1) {
      const int l = __ffs(b) - 1, r2 = l + 32 * t;
      const float f = __shfl_sync(FULL, fo[t], l);
      const int n = __shfl_sync(FULL, rn[t], l), a = __shfl_sync(FULL, ra[t], l);
      for (int q = lane; q < n; q += 32) {
        const int c = JC_(a + q);
        JTF[c] += f * JV(a + q);
      }
      __syncwarp();
    }
  }
  __syncwarp();
  float gd = 0.f;
  for (int i = lane; i < NV; i += 32) {
    const float g = MA[i] - QSM[i] - JTF[i];
    GRAD[i] = g;
    gd += g * g;
  }
  const float grad_dot = wsum(gd);
  if (!first) {
    niter++;
    if (alpha == 0.f) break;
    if (improvement > 0.f && scale * improvement < tol) break;
    if (scale * sqrtf(grad_dot) < tol) break;
    if (niter >= opt_iterations) {
      if (lane == 0) atomicOr(&overflow_io.data[w], OVF_IT);
      break;
    }
  }
  if (opt_iterations == 0) break;

  PMARK(0);
  // H = M + sum over quadratic rows D J' J, each row's envelope (its first nonzero column)
  for (int e = lane; e < NTRI; e += 32) sL[e] = 0.f;
  for (int i = lane; i < NV; i += 32) sF[i] = A1(int, M_first, i);
  __syncwarp();
  for (int k = lane; k < nM; k += 32) sL[A1(int, M_tri, k)] = MV(k);
  __syncwarp();
#pragma unroll
  for (int t = 0; t < RT; t++) {  // (rows one at a time, the lanes over its entry pairs: distinct entries of H)
    for (unsigned b = __ballot_sync(FULL, lane + 32 * t < nefc && rs[t] == S_QUAD); b; b &= b - 1) {
      const int l = __ffs(b) - 1, r = l + 32 * t;
      const float D = __shfl_sync(FULL, rD[t], l);
      const int cm = __shfl_sync(FULL, rcm[t], l);
      const int n = __shfl_sync(FULL, rn[t], l), a = __shfl_sync(FULL, ra[t], l);
      for (int q = lane; q < n; q += 32) atomicMin(&sF[JC_(a + q)], cm);
      for (int pq = lane; pq < n * (n + 1) / 2; pq += 32) {
        int pa = (int)((sqrtf((float)(8 * pq + 1)) - 1.f) * 0.5f);
        if ((pa + 1) * (pa + 2) / 2 <= pq) pa++;
        if (pa * (pa + 1) / 2 > pq) pa--;
        const int pb = pq - pa * (pa + 1) / 2;
        const int ca = JC_(a + pa), cb = JC_(a + pb);
        const int e = ca >= cb ? TRI(ca, cb) : TRI(cb, ca);
        sL[e] += D * JV(a + pa) * JV(a + pb);
      }
      __syncwarp();
    }
  }
  __syncwarp();

  PMARK(1);
  // the envelope's independent blocks: a split at s where no row from s on reaches left of s (decoupled trees, as
  // islands); their columns are factored in lockstep, step t the column s_b + t of every block b
  if (lane == 0) {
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
    sT = T;
  }
  __syncwarp();
  const int T = sT;
  int ucs[NDL], ufi[NDL];
  float usq[NDL];
#pragma unroll
  for (int u = 0; u < NDL; u++) {
    const int i = lane + 32 * u;
    ucs[u] = i < NV ? sCS[i] : 0;
    ufi[u] = i < NV ? sF[i] : NV;
    usq[u] = 0.f;
  }
  // Cholesky in place within the envelope, left-looking (column k from the finished columns); each row's owner
  // keeps its sum of squares, so the pivot needs no reduction
  for (int t = 0; t < T; t++) {
#pragma unroll
    for (int u = 0; u < NDL; u++) {  // the pivots of this step
      const int i = lane + 32 * u;
      if (i < NV && i == ucs[u] + t) {
        const float dkk = sqrtf(fmaxf(sL[TRI(i, i)] - usq[u], MINVAL));
        sL[TRI(i, i)] = dkk;
        sID[i] = 1.f / dkk;
      }
    }
    __syncwarp();
#pragma unroll
    for (int u = 0; u < NDL; u++) {  // the rows below them
      const int i = lane + 32 * u;
      const int k = ucs[u] + t;
      if (i < NV && k < i && ufi[u] <= k) {
        const float* Li = &sL[TRI(i, 0)];
        const float* Lk = &sL[TRI(k, 0)];
        float e0 = Li[k], e1 = 0.f, e2 = 0.f, e3 = 0.f;
        int j = max(ufi[u], sF[k]);
        for (; j + 3 < k; j += 4) {  // (four chains in flight)
          e0 -= Li[j] * Lk[j];
          e1 -= Li[j + 1] * Lk[j + 1];
          e2 -= Li[j + 2] * Lk[j + 2];
          e3 -= Li[j + 3] * Lk[j + 3];
        }
        for (; j < k; j++) e0 -= Li[j] * Lk[j];
        const float v = ((e0 + e1) + (e2 + e3)) * sID[k];
        sL[TRI(i, k)] = v;
        usq[u] += v * v;
      }
    }
    __syncwarp();
  }
  PMARK(2);
  // L L' x = grad, the blocks in lockstep: forward (column-wise), then backward
  float yv[NDL];
#pragma unroll
  for (int u = 0; u < NDL; u++) {
    const int i = lane + 32 * u;
    yv[u] = i < NV ? GRAD[i] : 0.f;
  }
  for (int t = 0; t < T; t++) {
#pragma unroll
    for (int u = 0; u < NDL; u++) {
      const int i = lane + 32 * u;
      if (i < NV && i == ucs[u] + t) {
        yv[u] *= sID[i];
        Y[i] = yv[u];
      }
    }
    __syncwarp();
#pragma unroll
    for (int u = 0; u < NDL; u++) {
      const int i = lane + 32 * u;
      const int k = ucs[u] + t;
      if (i < NV && k < i && ufi[u] <= k) yv[u] -= sL[TRI(i, k)] * Y[k];
    }
  }
  // backward: column k of L' is row k of L, entries from its envelope start; block b's step t its column e_b - 1 - t
  // (rows i < k of the block, i >= sF[k])
#pragma unroll
  for (int u = 0; u < NDL; u++) {
    const int i = lane + 32 * u;
    if (i < NV) Y[i] = yv[u];
  }
  __syncwarp();
  if (lane == 0) {  // (block ends)
    for (int i = 0; i < NV; i++) sCE[i] = (i + 1 == NV || sCS[i + 1] != sCS[i]) ? i : -1;
    for (int i = NV - 1, e = NV - 1; i >= 0; i--) {
      if (sCE[i] >= 0) e = i;
      sCE[i] = e;
    }
  }
  __syncwarp();
  int uce[NDL];
#pragma unroll
  for (int u = 0; u < NDL; u++) {
    const int i = lane + 32 * u;
    uce[u] = i < NV ? sCE[i] : 0;
  }
  for (int t = 0; t < T; t++) {
#pragma unroll
    for (int u = 0; u < NDL; u++) {
      const int i = lane + 32 * u;
      if (i < NV && i == uce[u] - t) {
        yv[u] *= sID[i];
        Y[i] = yv[u];
      }
    }
    __syncwarp();
#pragma unroll
    for (int u = 0; u < NDL; u++) {
      const int i = lane + 32 * u;
      const int k = uce[u] - t;
      if (i < NV && i < k && k >= ucs[u] && i >= sF[k]) yv[u] -= sL[TRI(k, i)] * Y[k];
    }
    __syncwarp();
  }
#pragma unroll
  for (int u = 0; u < NDL; u++)
    if (lane + 32 * u < NV) Y[lane + 32 * u] = yv[u];
  __syncwarp();
  float dec = 0.f, sn = 0.f;
  for (int i = lane; i < NV; i += 32) {
    const float x = Y[i];
    P[i] = -x;
    dec += GRAD[i] * x;
    sn += x * x;
  }
  const float decrement = wsum(dec), snorm = sqrtf(wsum(sn));
  if (!first && scale * 0.5f * decrement < tol) break;
  first = 0;
  __syncwarp();

  PMARK(3);
  // line search setup: M p, J p, the quadratic terms along p (the smooth part and the equality rows)
  mulm(P, MP);
  float rj[RT];
  float lg1 = 0.f, lg2 = 0.f;
  for (int i = lane; i < NV; i += 32) {
    lg1 += P[i] * (MA[i] - QSM[i]);
    lg2 += 0.5f * P[i] * MP[i];
  }
#pragma unroll
  for (int t = 0; t < RT; t++) {
    const int r = lane + 32 * t;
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
  const float qa1 = wsum(lg1), qa2 = wsum(lg2);
  // exact line search: 1-D Newton with bisection on the bracket, from alpha 1 (the Newton step: slope -decrement),
  // stopping when a Newton step kept every row on its piece, or at main's tolerance or the slope's rounding noise
  const float gtol = tol * ls_tol * snorm / scale;
  float gtol_acc = gtol;
  float alpha_ls = 1.f, a_lo = 0.f, a_hi = 1.0e30f;
  int zprev = 0, newton = 1, nev = 0;
#pragma unroll
  for (int t = 0; t < RT; t++) {
    const int r = lane + 32 * t;
    if (r >= ne && r < nefc) zprev |= rs[t] << (3 * t);
  }
  if (-decrement >= 0.f) alpha_ls = 0.f;
  else for (int k = 1; k <= LS_MAX; k++) {
    float fd = 0.f, fdd = 0.f, fa = 0.f;
    int z = 0;
#pragma unroll
    for (int t = 0; t < RT; t++) {
      const int r = lane + 32 * t;
      if (r >= ne && r < nefc) {
        float ds, dd;
        const int s = piece(rx[t] + alpha_ls * rj[t], rD[t], rf[t], kind(r), ds, dd);
        z |= s << (3 * t);
        fd += ds * rj[t];
        fa += fabsf(ds * rj[t]);
        fdd += dd * rj[t] * rj[t];
      }
    }
    if (__all_sync(FULL, newton && z == zprev)) break;
    if (++nev > lsmax) {
      if (lane == 0) atomicOr(&overflow_io.data[w], OVF_LS);
      break;
    }
    fd = wsum(fd) + qa1 + 2.f * qa2 * alpha_ls;
    fdd = wsum(fdd) + 2.f * qa2;
    if (nev == 1) gtol_acc = fmaxf(gtol, NOISE_EPS * (wsum(fa) + fabsf(qa1) + fabsf(2.f * qa2 * alpha_ls)));
    if (fabsf(fd) < gtol_acc) break;
    if (fd < 0.f) a_lo = alpha_ls;
    else a_hi = alpha_ls;
    float nx = alpha_ls - fd / fmaxf(fdd, MINVAL);
    newton = nx > a_lo && nx < a_hi;
    if (!newton) nx = a_hi < 1.0e29f ? 0.5f * (a_lo + a_hi) : 2.f * fmaxf(alpha_ls, 1.0e-6f);
    zprev = z;
    alpha_ls = nx;
  }
  PMARK(4);
  float dc = 0.f;
#pragma unroll
  for (int t = 0; t < RT; t++) {
    const int r = lane + 32 * t;
    if (r >= ne && r < nefc) dc += dcost(rx[t], alpha_ls * rj[t], rD[t], rf[t], kind(r));
  }
  improvement = -(wsum(dc) + qa1 * alpha_ls + qa2 * alpha_ls * alpha_ls);
  alpha = alpha_ls;
  if (improvement <= 0.f) {
    alpha = 0.f;
    improvement = 0.f;
  }
  for (int i = lane; i < NV; i += 32) {
    QACC[i] += alpha * P[i];
    MA[i] += alpha * MP[i];
  }
#pragma unroll
  for (int t = 0; t < RT; t++) rx[t] += alpha * rj[t];
  __syncwarp();
  PMARK(5);
}

// outputs
for (int i = lane; i < NV; i += 32) {
  A2(float, qacc_out, w, i) = QACC[i];
  A2(float, efc_Ma_out, w, i) = MA[i];
  A2(float, qfrc_constraint_out, w, i) = JTF[i];
}
#pragma unroll
for (int t = 0; t < RT; t++) {
  const int r = lane + 32 * t;
  if (r < nefc) {
    float ds, dd;
    const int s = piece(rx[t], rD[t], rf[t], kind(r), ds, dd);
    A2(float, efc_force_out, w, r) = -ds;
    A2(int, efc_state_out, w, r) = s;
  }
}
if (lane == 0) A1(int, solver_niter_out, w) = niter;
"""


def supported(m: types.Model, d: types.Data) -> bool:
  return (
    _ON
    and _MIN_NV <= m.nv <= NV_MAX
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


@cache_kernel
def _solve_cb(nv: int, njmax: int, nm: int, warmstart: bool, run_qacc_smooth: bool):
  rt = (njmax + 31) // 32
  ntri = nv * (nv + 1) // 2
  # shared budget (48 KB static): the factor, the vectors, then M's entries and the Jacobian entries if they fit
  left = 48 * 1024 - 4 * (ntri + 10 * nv) - 512
  nmc = nm if 4 * nm <= min(4096, left // 3) and _CACHE else 1
  left -= 4 * nmc
  jc = max(1, min(_JC, left // 6)) if _CACHE else 1
  src = (
    f"#define NV {nv}\n#define NTRI {ntri}\n#define NJ {njmax}\n#define RT {rt}\n#define NDL {(nv + 31) // 32}\n"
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
    prof_out: wp.array2d[wp.int64],
  ): ...

  @wp.kernel(module="unique", enable_backward=False, module_options={"fast_math": True})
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
    tri = np.array([hinit[q] * (hinit[q] + 1) // 2 + colind[q] for q in range(len(hinit))] or [0], dtype=np.int32)
    _M_AUX[key] = (m.M_colind, tuple(wp.array(a, dtype=int, device=dev) for a in (first, tri, tadr, tk, tm)))
  return _M_AUX[key][1]


PROF = None  # (cycles per phase and world: zones, H, factor, solve, LS setup + search, update)


def solve(m: types.Model, d: types.Data):
  from mujoco_warp._src import smooth  # noqa: PLC0415

  warmstart = not (m.opt.disableflags & types.DisableBit.WARMSTART)
  kernel = _solve_cb(m.nv, d.njmax, m.M_hinit_i.shape[0], warmstart, not smooth.skip_qacc_smooth(m, d))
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
      *_m_aux(m),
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
      PROF,
    ],
    block_dim=32,
  )
