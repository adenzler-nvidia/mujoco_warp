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
"""The island solver's dense one-tile groups solved by one warp each, start to end (native CUDA).

island_solver solves a group in kernels that meet in global memory (_init_rows, _dense_rows_h, the
megakernel, _scatter_back); here a warp holds the group's M and H rows, vectors and row states in
registers and runs the whole Newton iteration, as solver_cn does for a world. Groups it takes are
marked done, so the other kernels skip them; _scatter_back writes their results as the others'.
"""

import os

import warp as wp

from mujoco_warp._src import island
from mujoco_warp._src import solver_cn
from mujoco_warp._src import types
from mujoco_warp._src.warp_util import cache_kernel

_ON = os.environ.get("MJW_ISL_CN", "1") == "1"
_RT = int(os.environ.get("MJW_ISL_CN_RT", "2"))  # (rows per lane: groups with more rows stay with the megakernel)
_WPB = int(os.environ.get("MJW_ISL_CN_WPB", "4"))
_BLOCKS_PER_SM = int(os.environ.get("MJW_ISL_CN_BPS", "16"))
_MAXREG = os.environ.get("MJW_ISL_CN_MAXREG")
_MSH = os.environ.get("MJW_ISL_CN_MSH")


def _msh_regs(arch: int) -> tuple[bool, int]:
  """M's rows in shared memory (else registers) and the register cap.

  RTX PRO 6000 (sm_120): shared, 128 (h16 -13%; registers +6%); L40S: registers, 168 (h16 -8%).
  """
  msh = arch >= 100 if _MSH is None else _MSH == "1"
  regs = (128 if msh else 168) if _MAXREG is None else int(_MAXREG)
  return msh, regs


_JC = int(os.environ.get("MJW_ISL_CN_JC", "0"))  # (rows of J in shared memory; 0: none)
_INCH = os.environ.get("MJW_ISL_CN_INCH", "1") == "1"  # (H by the rows that changed after the first assembly)

_SRC = r"""
#define NV {NV}
#define DALIGN {DALIGN}
#define NTRI {NTRI}
#define NH {NV}
#define NT 0
#define NT1 1
#define NTB1 1
#define TROW 0
#define HV 1
#define HS 4
#define FSHFL 0
#define FSHRINK {FSHRINK}
#define FSEG {FSEG}
#define TBLK 0
#define BROLL 0
#define BPF 0
#define FPAIR {FPAIR}
#define RT {RT}
#define WPB {WPB}
#define INCH {INCH}
#define CREC {CREC}
#define DLIM {DLIM}
#define SER {SER}
#define DSTG {DSTG}
#define DSTG_CAP ((NTRI + 3) / 4 * 4 / 32)
#define JHF {JHF}
#define DJACI {DJACI}
#define EUL {EUL}
#define PF8 {PF8}
#define JR8 {JR8}
#define JSH {JSH}
#define JC {JC}
#define HSJ {HSJ}
#define JRS {JRS}
#define MSH {MSH}
#define HV4 {HV4}
#define JV4 {JV4}
#define RSQ_(x) (1.f / sqrtf(x))
#define FDIV_(a, b) ((a) / (b))
#define MINVAL {MINVAL}f
#define NOISE_EPS 9.5367432e-7f
#define FULL 0xffffffffu
#define UNI(c) __all_sync(FULL, (c))
#define S_QUAD {S_QUAD}
#define S_SAT {S_SAT}
#define S_LNEG {S_LNEG}
#define S_LPOS {S_LPOS}
#define OVF_IT {OVF_IT}
#define OVF_LS {OVF_LS}
#define LS_MAX 40
#define TRI(i, j) ((i) * ((i) + 1) / 2 + (j))
#define AT(T, a, i, j) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1]))
#define AT1(T, a, i) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0]))
{HELPERS}
__shared__ __align__(16) float sLa[WPB][(NTRI + 3) / 4 * 4];
__shared__ float sya[WPB][NV];
__shared__ __align__(16) float sbxa[WPB][2 * (HS + 32)];
__shared__ __align__(16) float sva[WPB][NV];
__shared__ __align__(16) float sJa[WPB][2 * NV];
#define JS (NV + 1)
#if SER  // (single-entry rows: limits and DOF friction as a column and a sign, not dense rows; the row kernels' code)
__shared__ unsigned sSEa[WPB][RT];
unsigned* const sSE = sSEa[threadIdx.x >> 5];
#define SEBIT(r) ((sSE[(r) >> 5] >> ((r) & 31)) & 1u)
#else
#define SEBIT(r) 0u
#endif
#if DJACI
__shared__ float sRja[WPB][32 * RT];
__shared__ unsigned sRma[WPB][RT];
float* const sRj = sRja[threadIdx.x >> 5];
unsigned* const sRm = sRma[threadIdx.x >> 5];  // (bit r % 32 of word r / 32: row r's J qacc - aref in sRj)
#define RFLAG(r) ((sRm[(r) >> 5] >> ((r) & 31)) & 1u)
#endif
#if JSH
__shared__ float sJca[WPB][JC * JS];
float* const sJc = sJca[threadIdx.x >> 5];
#endif
float* const sJ = sJa[threadIdx.x >> 5];
#if INCH
__shared__ float sHa[WPB][NTRI];
float* const sH = sHa[threadIdx.x >> 5];  // (H's last assembly: the next one adds the rows that changed)
#else
float* const sH = nullptr;
#endif
#if MSH
__shared__ float sMa[WPB][NTRI];
float* const sM = sMa[threadIdx.x >> 5];  // (M's block)
#else
float* const sM = sLa[threadIdx.x >> 5];  // (M built in the factor's space, its rows then in registers)
#endif
float* const sv = sva[threadIdx.x >> 5];
float* const sL = sLa[threadIdx.x >> 5];
float* const sy = sya[threadIdx.x >> 5];
float* const sbx = sbxa[threadIdx.x >> 5];
const int lane = threadIdx.x & 31;
const int ngroup = AT1(int, group_count, 1);
for (int p = gwarp; p < ngroup; p += nwarp) {{
  const int u = AT(int, group_list, 1, p);
  const int w = u / ntree;
  const int* gd = (const int*)((char*)group_dense.data + (size_t)u * group_dense.strides[0]);
  const int n = gd[0], jadr = gd[1], nrow = gd[2], row0 = gd[3];
  if (n == 0 || n > NV || nrow > 32 * RT) continue;  // (sparse rows, or too many: the megakernel's)
  const int stride = (n + DALIGN - 1) / DALIGN * DALIGN;
  const int vbase = AT1(int, vbase_in, u);
  const float* J = (const float*)((char*)efc_J.data + (size_t)w * efc_J.strides[0]) + jadr;
  // (rows of 16-byte aligned starts: float4 loads; the row stride is a multiple of 4)
  const bool al16 = (((size_t)J) & 15) == 0;
#if JSH  // (the group's first JC rows in shared memory: every pass reads them there)
  for (int r = 0; r < min(nrow, JC); r++)
    if (lane < NV) sJc[r * JS + lane] = lane < n ? J[r * stride + lane] : 0.f;
  __syncwarp();
#define JV(r, c) ((r) < JC ? sJc[(r) * JS + (c)] : J[(r) * stride + (c)])
#else
#define JV(r, c) J[(r) * stride + (c)]
#endif
  const float scale = AT1(float, scale_in, u);
  const float tol = AT1(float, opt_tolerance, w % opt_tolerance.shape[0]);
  const float ls_tol = AT1(float, opt_ls_tolerance, w % opt_ls_tolerance.shape[0]);
  const int lsmax = min(LS_MAX, max(1, opt_ls_iterations));

  // M's block (the group's trees' CSR entries, contiguous per tree), identity on padding
  for (int e = lane; e < NTRI; e += 32) sM[e] = 0.f;
  __syncwarp();
  for (int c = 0; c < n;) {{
    const int tree = AT1(int, dof_treeid, AT(int, row2dof, w, vbase + c));
    const int dofadr = AT1(int, tree_dofadr, tree), nd = AT1(int, tree_dofnum, tree);
    const int beg = AT1(int, M_rowadr, dofadr);
    const int nent = AT1(int, M_rowadr, dofadr + nd - 1) + AT1(int, M_rownnz, dofadr + nd - 1) - beg;
    const int base = c - dofadr;
    for (int ent = lane; ent < nent; ent += 32) {{
      const int ec = beg + ent;
      const int a = AT1(int, M_colind, ec) + base, b = AT1(int, M_hinit_i, ec) + base;
      sM[a > b ? TRI(a, b) : TRI(b, a)] = AT(float, M_in, w, ec);
    }}
    c += nd;
  }}
  __syncwarp();
  if (lane >= n && lane < NV) sM[TRI(lane, lane)] = 1.f;
  __syncwarp();
  // the lane's row of M (in registers unless MSH)
#define MROW(j) (lane < NV ? sM[lane >= (j) ? TRI(lane, (j)) : TRI((j), lane)] : 0.f)
#if !MSH
  float Mr[NV];
#pragma unroll
  for (int j = 0; j < NV; j++) Mr[j] = MROW(j);
#define MR(j) Mr[j]
#else
#define MR(j) MROW(j)
#endif

  const bool dl = lane < n;
  float qacc = dl ? AT(float, qacc_io, w, vbase + lane) : 0.f;
  float Ma = dl ? AT(float, Ma_io, w, vbase + lane) : 0.f;
  const float qs = dl ? AT(float, qfrc_smooth_in, w, vbase + lane) : 0.f;

  // the rows: lane r % 32, slot r / 32
  float jar[RT], rD[RT], rF[RT], frc_r[RT];
  int kr[RT], st[RT];
  unsigned inh = 0u;  // (the lane's rows in sH, bit t)
#if SER  // (a single-entry row's code in sRj, which DJACI fills only for contact rows)
  if (lane < RT) sSE[lane] = 0u;
#define SECOL(code) ((int)fabsf(code) - 1)
#endif
#pragma unroll
  for (int t = 0; t < RT; t++) {{
    const int r = lane + 32 * t;
    jar[t] = rD[t] = rF[t] = frc_r[t] = 0.f;
    kr[t] = 2;
    st[t] = S_SAT;
  }}
  // the lane's rows' J v, v on the lanes (through shared memory: broadcast vector loads)
  const unsigned* rskip = nullptr;  // (bits of the rows whose J v is not wanted: chunks of them skipped)
  auto rows_dot = [&](float v, float* out) {{
    if (JR8) {{  // (coalesced: 8 rows at a time, lane c's entries; their sums by a reduce-scatter onto 4 lanes each)
#pragma unroll
      for (int t = 0; t < RT; t++) out[t] = 0.f;
      for (int r0 = 0; r0 < nrow; r0 += 8) {{  // (uniform)
        unsigned seb = 0u;
#if SER
        seb = (sSE[r0 >> 5] >> (r0 & 31)) & 255u;
#endif
        {{
          const unsigned bits = (rskip ? (rskip[r0 >> 5] >> (r0 & 31)) & 255u : 0u) | seb;
          const unsigned need = nrow - r0 >= 8 ? 255u : (1u << (nrow - r0)) - 1u;
          if ((bits & need) == need) continue;  // (uniform: shared memory)
        }}
        float p[8];
#pragma unroll
        for (int j = 0; j < 8; j++) p[j] = dl && r0 + j < nrow && !((seb >> j) & 1u) ? JV(r0 + j, lane) * v : 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {{  // (lanes with bit 16 keep rows 4-7)
          const bool up = lane & 16;
          const float send = up ? p[j] : p[j + 4];
          p[j] = (up ? p[j + 4] : p[j]) + __shfl_xor_sync(FULL, send, 16);
        }}
#pragma unroll
        for (int j = 0; j < 2; j++) {{
          const bool up = lane & 8;
          const float send = up ? p[j] : p[j + 2];
          p[j] = (up ? p[j + 2] : p[j]) + __shfl_xor_sync(FULL, send, 8);
        }}
        {{
          const bool up = lane & 4;
          const float send = up ? p[0] : p[1];
          p[0] = (up ? p[1] : p[0]) + __shfl_xor_sync(FULL, send, 4);
        }}
        p[0] += __shfl_xor_sync(FULL, p[0], 2);
        p[0] += __shfl_xor_sync(FULL, p[0], 1);
        // (row r0 + j's sum on the lanes whose bits 16, 8, 4 are j's bits 4, 2, 1)
        const int o0 = r0 & 31, jl = lane - o0;
        const int src = ((jl >> 2) & 1) * 16 + ((jl >> 1) & 1) * 8 + (jl & 1) * 4;
        const float x = __shfl_sync(FULL, p[0], src & 31);
        if (jl >= 0 && jl < 8 && r0 + jl < nrow) out[r0 >> 5] = x;
      }}
#if SER
#pragma unroll
      for (int t = 0; t < RT; t++) {{
        const bool se = SEBIT(lane + 32 * t);
        const float code = se ? sRj[lane + 32 * t] : 0.f;
        const float vs = __shfl_sync(FULL, v, se ? SECOL(code) : 0);
        if (se) out[t] = code < 0.f ? -vs : vs;
      }}
#endif
      return;
    }}
    if (JRS) {{  // (coalesced: lane c's column of 32 rows, the row sums by a reduce-scatter: lane r row r)
#pragma unroll
      for (int t = 0; t < RT; t++) {{
        out[t] = 0.f;
        if (32 * t >= nrow) continue;  // (uniform)
        float p[32];
#pragma unroll
        for (int r = 0; r < 32; r++) p[r] = dl && 32 * t + r < nrow ? JV(32 * t + r, lane) * v : 0.f;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {{
          const bool up = lane & o;
#pragma unroll
          for (int i = 0; i < o; i++) {{
            const float send = up ? p[i] : p[i + o];
            p[i] = (up ? p[i + o] : p[i]) + __shfl_xor_sync(FULL, send, o);
          }}
        }}
        out[t] = p[0];
      }}
      return;
    }}
    if (!(JV4 && al16)) {{  // (a shuffle per column, every lane's rows)
#pragma unroll
      for (int t = 0; t < RT; t++) out[t] = 0.f;
      for (int c = 0; c < n; c++) {{
        const float vc = __shfl_sync(FULL, v, c);
#pragma unroll
        for (int t = 0; t < RT; t++) {{
          const int r = lane + 32 * t;
          if (r < nrow && !(rskip && ((rskip[r >> 5] >> (r & 31)) & 1u)) && !SEBIT(r)) out[t] += JV(r, c) * vc;
        }}
      }}
#if SER
#pragma unroll
      for (int t = 0; t < RT; t++) {{
        const bool se = SEBIT(lane + 32 * t);
        const float code = se ? sRj[lane + 32 * t] : 0.f;
        const float vs = __shfl_sync(FULL, v, se ? SECOL(code) : 0);
        if (se) out[t] = code < 0.f ? -vs : vs;
      }}
#endif
      return;
    }}
    if (lane < NV) sv[lane] = lane < n ? v : 0.f;
    __syncwarp();
#pragma unroll
    for (int t = 0; t < RT; t++) {{
      const int r = lane + 32 * t;
      float acc = 0.f;
      if (r < nrow) {{
        const float* Jr = J + r * stride;
#pragma unroll
        for (int q = 0; q < NV / 4; q++) {{
          if (4 * q >= stride) break;
          const float4 a = *reinterpret_cast<const float4*>(Jr + 4 * q);
          const float4 b = *reinterpret_cast<const float4*>(sv + 4 * q);
          acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }}
      }}
      out[t] = acc;
    }}
    __syncwarp();
  }};
#pragma unroll
  for (int t = 0; t < RT; t++) {{
    const int r = lane + 32 * t;
    if (r < nrow) {{
#if DJACI
      if (RFLAG(r)) {{  // (a contact row of this warp's: its J qacc - aref in sRj)
        kr[t] = 2;
        rD[t] = AT(float, efc_D, w, row0 + r);
        continue;
      }}
#endif
      const int ty = AT(int, efc_type, w, row0 + r);
      kr[t] = ty == CT_EQUALITY ? 0 : ((ty == CT_FRICTION_DOF || ty == CT_FRICTION_TENDON) ? 1 : 2);
#if SER
      if (ty == CT_LIMIT_JOINT || ty == CT_FRICTION_DOF) {{  // (the row kernels' code: sign (column + 1))
        sRj[r] = JV(r, 0);
        atomicOr(&sSE[t], 1u << lane);
      }}
#endif
      rD[t] = AT(float, efc_D, w, row0 + r);
      rF[t] = kr[t] == 1 ? AT(float, efc_frictionloss, w, row0 + r) : 0.f;
    }}
  }}
  __syncwarp();  // (SER's row bits)
  {{
    float jv[RT];
#if DJACI
    rskip = sRm;
#endif
    rows_dot(qacc, jv);
    rskip = nullptr;
#pragma unroll
    for (int t = 0; t < RT; t++) {{
      const int r = lane + 32 * t;
#if DJACI
      if (r < nrow && RFLAG(r)) {{
        jar[t] = sRj[r];
        continue;
      }}
#endif
      if (r < nrow) jar[t] = jv[t] - AT(float, efc_aref, w, row0 + r);
    }}
  }}

  int niter = 0;
  bool converged = false;
  float id0 = 1.f, id1 = 1.f;  // (the factor's inverse diagonal: kept for solves with the same factor)
  float improvement = 0.f, alpha = 1.f, frc = 0.f, grad = 0.f;
  while (true) {{
    // the rows' forces and states, J' f, the gradient
#pragma unroll
    for (int t = 0; t < RT; t++) {{
      const int r = lane + 32 * t;
      if (r < nrow) {{
        float ds, dd;
        st[t] = piece(jar[t], rD[t], rF[t], kr[t], ds, dd);
        frc_r[t] = -ds;
      }}
    }}
#if JHF && PF8 && HSJ  // (J' f and H's rows in one pass over the rows: each row loaded once, rows without force or change not)
    frc = 0.f;
    float H[NV];
    int flips = 0;
#pragma unroll
    for (int j = 0; j < NV; j++) H[j] = INCH && niter > 0 ? (j <= lane && lane < NV ? sH[TRI(lane, j)] : 0.f) : MR(j);
#pragma unroll
    for (int t = 0; t < RT; t++) {{
      if (32 * t >= nrow) break;
      const int nr = min(32, nrow - 32 * t);
      const bool q = st[t] == S_QUAD;
      float dq = q ? rD[t] : 0.f;
      if (INCH && niter > 0) dq = q == ((inh >> t) & 1u) ? 0.f : (q ? rD[t] : -rD[t]);
      inh = q ? inh | (1u << t) : inh & ~(1u << t);
      for (int rr0 = 0; rr0 < nr; rr0 += 8) {{
        float jj[8], dd[8], ff[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {{
          dd[j] = __shfl_sync(FULL, dq, (rr0 + j) & 31);
          ff[j] = __shfl_sync(FULL, frc_r[t], (rr0 + j) & 31);
          if (rr0 + j >= nr) dd[j] = ff[j] = 0.f;
          jj[j] = dl && (dd[j] != 0.f || ff[j] != 0.f) ? JV(32 * t + rr0 + j, lane) : 0.f;
        }}
#pragma unroll
        for (int j = 0; j < 8; j++) frc += jj[j] * ff[j];
#pragma unroll
        for (int j = 0; j < 8; j++) {{
          if (dd[j] == 0.f) continue;  // (uniform)
          flips++;
          const float ad = jj[j] * dd[j];
          float* const b = sJ + (flips & 1) * NV;
          if (lane < NV) b[lane] = jj[j];
          __syncwarp();
#pragma unroll
          for (int q = 0; q < NV / 4; q++) {{
            const float4 v = *reinterpret_cast<const float4*>(b + 4 * q);
            H[4 * q] += ad * v.x;
            H[4 * q + 1] += ad * v.y;
            H[4 * q + 2] += ad * v.z;
            H[4 * q + 3] += ad * v.w;
          }}
        }}
      }}
    }}
    grad = dl ? Ma - qs - frc : 0.f;
#else
    frc = 0.f;
#if SER  // (the single-entry rows' forces on their columns, through shared memory)
    if (lane < NV) sv[lane] = 0.f;
    __syncwarp();
#pragma unroll
    for (int t = 0; t < RT; t++)
      if (SEBIT(lane + 32 * t) && frc_r[t] != 0.f) {{
        const float code = sRj[lane + 32 * t];
        atomicAdd(&sv[SECOL(code)], code < 0.f ? -frc_r[t] : frc_r[t]);
      }}
    __syncwarp();
    if (lane < NV) frc = sv[lane];
    __syncwarp();
#endif
#pragma unroll
    for (int t = 0; t < RT; t++) {{
      if (32 * t >= nrow) break;
      const int nr = min(32, nrow - 32 * t);
#if PF8  // (8 rows' loads issued together)
      for (int rr0 = 0; rr0 < nr; rr0 += 8) {{
        float jj[8];
#pragma unroll
        for (int j = 0; j < 8; j++) jj[j] = dl && rr0 + j < nr && !SEBIT(32 * t + rr0 + j) ? JV(32 * t + rr0 + j, lane) : 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++) frc += jj[j] * __shfl_sync(FULL, frc_r[t], (rr0 + j) & 31);
      }}
#else
      for (int rr = 0; rr < nr; rr++) {{
        const float f = __shfl_sync(FULL, frc_r[t], rr);
        if (dl) frc += JV(32 * t + rr, lane) * f;
      }}
#endif
    }}
    grad = dl ? Ma - qs - frc : 0.f;
    // H = M + J' D J over the quadratic rows (after the first: sH and the rows that changed); the
    // factor and H^-1 grad
    float H[NV];
    int flips = 0;
#pragma unroll
    for (int j = 0; j < NV; j++) H[j] = INCH && niter > 0 ? (j <= lane && lane < NV ? sH[TRI(lane, j)] : 0.f) : MR(j);
#if SER  // (the single-entry rows' D on the diagonal, through shared memory; added as H is stored)
    float hdiag = 0.f;
    if (lane < NV) sv[lane] = 0.f;
    __syncwarp();
#endif
#pragma unroll
    for (int t = 0; t < RT; t++) {{
      if (32 * t >= nrow) break;
      const int nr = min(32, nrow - 32 * t);
      const bool q = st[t] == S_QUAD;
      float dq = q ? rD[t] : 0.f;
      if (INCH && niter > 0) dq = q == ((inh >> t) & 1u) ? 0.f : (q ? rD[t] : -rD[t]);
      inh = q ? inh | (1u << t) : inh & ~(1u << t);
#if SER
      {{
        const bool se = SEBIT(lane + 32 * t) && dq != 0.f;
        if (se) atomicAdd(&sv[SECOL(sRj[lane + 32 * t])], dq);
        flips += __popc(__ballot_sync(FULL, se));
      }}
#endif
#if PF8 && HSJ  // (8 rows at a time: the loads of the rows that enter issued together)
      for (int rr0 = 0; rr0 < nr; rr0 += 8) {{
        float jj[8], dd[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {{
          dd[j] = __shfl_sync(FULL, dq, (rr0 + j) & 31);
          if (rr0 + j >= nr || SEBIT(32 * t + rr0 + j)) dd[j] = 0.f;
          jj[j] = dl && dd[j] != 0.f ? JV(32 * t + rr0 + j, lane) : 0.f;
        }}
#pragma unroll
        for (int j = 0; j < 8; j++) {{
          if (dd[j] == 0.f) continue;  // (uniform)
          flips++;
          const float ad = jj[j] * dd[j];
          float* const b = sJ + (flips & 1) * NV;
          if (lane < NV) b[lane] = jj[j];
          __syncwarp();
#pragma unroll
          for (int q = 0; q < NV / 4; q++) {{
            const float4 v = *reinterpret_cast<const float4*>(b + 4 * q);
            H[4 * q] += ad * v.x;
            H[4 * q + 1] += ad * v.y;
            H[4 * q + 2] += ad * v.z;
            H[4 * q + 3] += ad * v.w;
          }}
        }}
      }}
      if (0)
#endif
      for (int rr = 0; rr < nr; rr++) {{
        const float d = __shfl_sync(FULL, dq, rr);
        if (d == 0.f) continue;  // (uniform)
        flips++;
        const float* Jr = J + (32 * t + rr) * stride;
        const float ad = dl ? JV(32 * t + rr, lane) * d : 0.f;
        if (HSJ) {{  // (the row through shared memory, two buffers: broadcast vector loads, not a shuffle per entry)
          float* const b = sJ + (flips & 1) * NV;
          if (lane < NV) b[lane] = dl ? JV(32 * t + rr, lane) : 0.f;
          __syncwarp();
#pragma unroll
          for (int q = 0; q < NV / 4; q++) {{
            const float4 v = *reinterpret_cast<const float4*>(b + 4 * q);
            H[4 * q] += ad * v.x;
            H[4 * q + 1] += ad * v.y;
            H[4 * q + 2] += ad * v.z;
            H[4 * q + 3] += ad * v.w;
          }}
        }} else if (HV4 && al16) {{  // (the row by uniform vector loads, not a shuffle per entry)
#pragma unroll
          for (int q = 0; q < NV / 4; q++) {{
            if (4 * q >= stride) break;
            const float4 v = *reinterpret_cast<const float4*>(Jr + 4 * q);
            H[4 * q] += ad * v.x;
            H[4 * q + 1] += ad * v.y;
            H[4 * q + 2] += ad * v.z;
            H[4 * q + 3] += ad * v.w;
          }}
        }} else {{
          const float a = dl ? JV(32 * t + rr, lane) : 0.f;
#pragma unroll
          for (int j = 0; j < NV; j++) H[j] += ad * __shfl_sync(FULL, a, j);
        }}
      }}
    }}
#endif
#if SER
    __syncwarp();
    hdiag = lane < NV ? sv[lane] : 0.f;
#else
    const float hdiag = 0.f;
#endif
    float x0, x1;
    if (INCH && niter > 0 && flips == 0) {{  // (H as last time: its factor's solves alone)
      float y = lane < NV ? grad : 0.f;
      for (int k = 0; k < NV; k++) {{
        const float yk = __shfl_sync(FULL, y * id0, k);
        if (lane == k) y = yk;
        else if (lane > k && lane < NV) y -= sL[TRI(lane, k)] * yk;
      }}
      for (int kb = NV - 1; kb >= 0; kb--) {{
        const float xk = __shfl_sync(FULL, y * id0, kb);
        if (lane == kb) y = xk;
        else if (lane < kb) y -= sL[TRI(kb, lane)] * xk;
      }}
      x0 = lane < NV ? y : 0.f;
    }} else {{
#pragma unroll
      for (int j = 0; j < NV; j++)
        if (j <= lane && lane < NV) {{
          const float hj = H[j] + (j == lane ? hdiag : 0.f);
          sL[TRI(lane, j)] = hj;
          if (INCH) sH[TRI(lane, j)] = hj;
        }}
      if (lane < NV) sy[lane] = grad;
      __syncwarp();
      id0 = 1.f;
      {{
{FACTOR}
      }}
    }}
    const float search = dl ? -x0 : 0.f;
    const float decrement = wsum(dl ? grad * x0 : 0.f);
    if (niter > 0) {{
      const float grad_dot = wsum(grad * grad);
      converged = alpha == 0.f || (improvement > 0.f && scale * improvement < tol) ||
                  scale * sqrtf(grad_dot) < tol || scale * 0.5f * decrement < tol;
      if (converged) break;
    }}
    if (niter >= opt_iterations) break;

    // the line search along the search direction: 1-D Newton with bisection on the bracket (solver_cn's)
    float Mv = 0.f;
#pragma unroll
    for (int j = 0; j < NV; j++) Mv += MR(j) * __shfl_sync(FULL, search, j);
    float jv[RT];
    rows_dot(search, jv);
    const float qa1 = wsum(search * (Ma - qs)), qa2 = wsum(0.5f * search * Mv);
    const float snorm = sqrtf(wsum(search * search));
    const float gtol = tol * ls_tol * snorm / scale;
    float gtol_acc = gtol;
    float alpha_ls = 0.f, a_lo = 0.f, a_hi = 1.0e30f;
    unsigned zprev = 0u;
    int newton = 0, nev = 0;
    for (int k = 0; k <= LS_MAX; k++) {{
      float fd = 0.f, fdd = 0.f, fa = 0.f;
      unsigned z = 0u;
#pragma unroll
      for (int t = 0; t < RT; t++) {{
        const int r = lane + 32 * t;
        if (r < nrow) {{
          float ds, dd;
          const int s = piece(jar[t] + alpha_ls * jv[t], rD[t], rF[t], kr[t], ds, dd);
          z |= (unsigned)s << (3 * t);
          fd += ds * jv[t];
          fa += fabsf(ds * jv[t]);
          fdd += dd * jv[t] * jv[t];
        }}
      }}
      if (__all_sync(FULL, newton && z == zprev)) break;
      if (++nev > lsmax) {{
        if (OVF_LS && lane == 0) atomicOr(&AT1(int, overflow_io, w), OVF_LS);
        break;
      }}
      fd = wsum(fd) + qa1 + 2.f * qa2 * alpha_ls;
      fdd = wsum(fdd) + 2.f * qa2;
      if (nev == 1) gtol_acc = fmaxf(gtol, NOISE_EPS * (wsum(fa) + fabsf(qa1) + fabsf(2.f * qa2 * alpha_ls)));
      if (k == 0 && fd >= 0.f) break;
      if (fabsf(fd) < gtol_acc) break;
      if (fd < 0.f) a_lo = alpha_ls;
      else a_hi = alpha_ls;
      float nx = alpha_ls - FDIV_(fd, fmaxf(fdd, MINVAL));
      newton = nx > a_lo && nx < a_hi;
      if (!newton) nx = a_hi < 1.0e29f ? 0.5f * (a_lo + a_hi) : 2.f * fmaxf(alpha_ls, 1.0e-6f);
      zprev = z;
      alpha_ls = nx;
    }}
    alpha = alpha_ls;
    // the cost change, and the step
    float dc = alpha * qa1 + alpha * alpha * qa2;
    float dcr = 0.f;
#pragma unroll
    for (int t = 0; t < RT; t++) {{
      const int r = lane + 32 * t;
      if (r < nrow) {{
        dcr += dcost(jar[t], alpha * jv[t], rD[t], rF[t], kr[t]);
        jar[t] += alpha * jv[t];
      }}
    }}
    improvement = -(dc + wsum(dcr));
    qacc += alpha * search;
    Ma += alpha * Mv;
    niter++;
  }}

  // the results: rows, J' f, the group's state for _scatter_back (as unstable: it takes frc)
#pragma unroll
  for (int t = 0; t < RT; t++) {{
    const int r = lane + 32 * t;
    if (r < nrow) {{
      AT(float, efc_force_out, w, row0 + r) = frc_r[t];
      AT(int, efc_state_out, w, row0 + r) = st[t];
    }}
  }}
  if (dl) {{
    AT(float, qacc_io, w, vbase + lane) = qacc;
    AT(float, Ma_io, w, vbase + lane) = Ma;
    AT(float, frc_out, w, vbase + lane) = frc;
  }}
  if (lane == 0) {{
    AT1(int, niter_out, u) = niter;
    AT1(bool, state_changed_out, u) = true;
    AT1(bool, done_out, u) = true;
    atomicMax(&AT1(int, solver_niter_out, w), niter);
    if (!converged && opt_iterations > 0) atomicOr(&AT1(int, overflow_io, w), OVF_IT);
  }}
  __syncwarp();
}}
"""


_DIRECT = [  # (_direct_src: the groups straight from island_layout's buffers and Data's arrays, no island_solver context)
  (
    """const int ngroup = AT1(int, group_count, 1);
for (int p = gwarp; p < ngroup; p += nwarp) {{
  const int u = AT(int, group_list, 1, p);
  const int w = u / ntree;""",
    """const int total = qacc0_in.shape[0] * ntree;
for (int u = gwarp; u < total; u += nwarp) {{
  const int w = u / ntree, gg = u - (u / ntree) * ntree;
  if (gg >= AT1(int, ngroup_in, w) || AT(bool, group_asleep_in, w, gg)) continue;""",
  ),
  (
    "  const int vbase = AT1(int, vbase_in, u);",
    "  const int dofl = lane < n ? AT(int, map_idof2dof, w, AT(int, group_idofadr_in, w, gg) + lane) : -1;",
  ),
  ("  const float scale = AT1(float, scale_in, u);\n", ""),
  (
    "    const int tree = AT1(int, dof_treeid, AT(int, row2dof, w, vbase + c));",
    "    const int tree = AT1(int, dof_treeid, __shfl_sync(FULL, dofl, c));",
  ),
  (
    """  if (lane >= n && lane < NV) sM[TRI(lane, lane)] = 1.f;
  __syncwarp();""",
    """  if (lane >= n && lane < NV) sM[TRI(lane, lane)] = 1.f;
  __syncwarp();
  // (MuJoCo's convergence scale of an island: its inertia trace)
  const float scale = 1.f / fmaxf(MINVAL, wsum(lane < n ? sM[TRI(lane, lane)] : 0.f));""",
  ),
  (
    """  float qacc = dl ? AT(float, qacc_io, w, vbase + lane) : 0.f;
  float Ma = dl ? AT(float, Ma_io, w, vbase + lane) : 0.f;
  const float qs = dl ? AT(float, qfrc_smooth_in, w, vbase + lane) : 0.f;""",
    """  float qacc = dl ? AT(float, qacc0_in, w, dofl) : 0.f;
  float Ma = 0.f;
#pragma unroll
  for (int j = 0; j < NV; j++) Ma += MR(j) * __shfl_sync(FULL, qacc, j);
  const float qs = dl ? AT(float, qfrc_smooth_in, w, dofl) : 0.f;""",
  ),
  (
    """    AT(float, qacc_io, w, vbase + lane) = qacc;
    AT(float, Ma_io, w, vbase + lane) = Ma;
    AT(float, frc_out, w, vbase + lane) = frc;
  }}
  if (lane == 0) {{
    AT1(int, niter_out, u) = niter;
    AT1(bool, state_changed_out, u) = true;
    AT1(bool, done_out, u) = true;""",
    """    AT(float, qacc_io, w, dofl) = qacc;
    AT(float, Ma_io, w, dofl) = Ma;
    AT(float, frc_out, w, dofl) = frc;
  }}
#if EUL  // (forward.euler's implicit damping on the group's trees: (M + h D) qacc_e = M qacc; its block solve skips them)
  {{
    const float hdt = AT1(float, opt_timestep, w % opt_timestep.shape[0]);
    const float dd = dl ? AT(float, eul_damp, w, dofl) : 0.f;
#pragma unroll
    for (int j = 0; j < NV; j++)
      if (j <= lane && lane < NV) sL[TRI(lane, j)] = MR(j) + (j == lane ? hdt * dd : 0.f);
    if (lane < NV) sy[lane] = Ma;
    __syncwarp();
    float x0, x1;
    id0 = 1.f;
    {{
EULFACTOR
    }}
    if (dl) {{
      AT(float, eul_qacc, w, dofl) = x0;
      AT(int, eul_skip, w, dofl) = 1;
    }}
  }}
#endif
  if (lane == 0) {{""",
  ),
]


def _direct_src(src: str, djac: bool = False) -> str:
  for a, b in _DIRECT:
    assert src.count(a) == 1, a
    src = src.replace(a, b)
  if djac:  # (the group's contact rows first, as contact_jac_group's, which then skips the group)
    a = "  if (n == 0 || n > NV || nrow > 32 * RT) continue;  // (sparse rows, or too many: the megakernel's)\n"
    assert src.count(a) == 1
    src = src.replace(a, a + "  {{\n    const int g = gg;\n    const int dn = n;\n" + _jacg_body() + "  }}\n  __syncwarp();\n")
  return src


def _jacg_body() -> str:
  a = _JACG_SRC.index("  const bool dj = dn > 0;")
  b = _JACG_SRC.rindex("}}")  # (the group loop's end)
  return _JACG_SRC[a:b]


def _helpers() -> str:
  a = solver_cn._SRC.index("auto wsum = [](float v) {{")
  b = solver_cn._SRC.index("#if CPAIR == 1", a)
  return solver_cn._SRC[a:b]


def _isl_fseg(nv: int) -> int:
  return int(os.environ.get("MJW_ISL_CN_FSEG", "0"))


@cache_kernel
def _group_newton(
  nv: int,
  rt: int,
  wpb: int,
  direct: bool = False,
  arch: int = 120,
  djac: bool = False,
  rowsf: bool = False,
  leanr: bool = False,
  eul: bool = False,
  ser: bool = False,
  dlim: bool = False,
  crec: bool = False,
):
  msh, maxreg = _msh_regs(arch)
  src = (
    (_direct_src(_SRC, djac) if direct else _SRC)
    .replace("EULFACTOR", "{FACTOR}")
    .format(
      NV=nv,
      NTRI=nv * (nv + 1) // 2,
      RT=rt,
      DALIGN=island.DENSE_ALIGN,
      WPB=wpb,
      INCH=int(_INCH),
      CREC=int(crec and direct and djac),
      DLIM=int(dlim and direct and djac),
      SER=int(ser and direct),
      DSTG=int(direct and djac and os.environ.get("MJW_ISL_CN_DSTG", "0") == "1"),  # (+0.6..1.1%: shuffles were cheaper)
      FSHRINK=int(os.environ.get("MJW_ISL_CN_FSHRINK", "0") == "1"),
      FSEG=_isl_fseg(nv),
      FPAIR=int(
        os.environ.get("MJW_ISL_CN_FPAIR", "0") == "1"
        and _isl_fseg(nv) % 2 == 0
        and _isl_fseg(nv) > 0
        and nv % _isl_fseg(nv) == 0
      ),
      JHF=int(_JHF),  # (humanoids +1.8%: registers; h8c -2%)
      DJACI=int(direct and djac and (arch >= 100 if _DJACI_ENV is None else _DJACI_ENV == "1") and _FRM and rowsf),
      EUL=int(eul and direct),
      PF8=int(_PF8),
      JR8=int(os.environ.get("MJW_ISL_CN_JR8", "1" if arch >= 100 else "0") == "1"),  # (sm_120 -2..-4%, L40S +2%)
      JSH=int(_JC > 0),
      JC=max(_JC, 1),
      HSJ=int(_HSJ),
      JRS=int(os.environ.get("MJW_ISL_CN_JRS", "0") == "1"),
      MSH=int(msh),
      HV4=int(os.environ.get("MJW_ISL_CN_HV4", "0") == "1"),
      JV4=int(_JV4),
      MINVAL=repr(float(types.MJ_MINVAL)),
      S_QUAD=int(types.ConstraintState.QUADRATIC),
      S_SAT=int(types.ConstraintState.SATISFIED),
      S_LNEG=int(types.ConstraintState.LINEARNEG),
      S_LPOS=int(types.ConstraintState.LINEARPOS),
      OVF_IT=int(types.OverflowType.ITERATIONS),
      OVF_LS=int(types.OverflowType.LS_ITERATIONS),
      HELPERS=_helpers(),
      FACTOR=solver_cn._factor_src().replace("{{", "{").replace("}}", "}"),
    )
  )
  src = (
    _jac_defines(False, 3, rowsf, leanr, False)
    + "#define PTR1(T, a, i) ((const T*)((char*)(a).data + (size_t)(i) * (a).strides[0]))\n"
    "#define PTR2(T, a, i, j) ((const T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1]))\n"
    f"#define CT_EQUALITY {int(types.ConstraintType.EQUALITY)}\n"
    f"#define CT_FRICTION_DOF {int(types.ConstraintType.FRICTION_DOF)}\n"
    f"#define CT_FRICTION_TENDON {int(types.ConstraintType.FRICTION_TENDON)}\n"
    f"#define CT_LIMIT_JOINT {int(types.ConstraintType.LIMIT_JOINT)}\n" + src
  )

  @wp.func_native(src)
  def group_newton(
    gwarp: int,
    nwarp: int,
    ntree: int,
    opt_tolerance: wp.array[float],
    opt_ls_tolerance: wp.array[float],
    opt_iterations: int,
    opt_ls_iterations: int,
    dof_treeid: wp.array[int],
    tree_dofadr: wp.array[int],
    tree_dofnum: wp.array[int],
    M_rownnz: wp.array[int],
    M_rowadr: wp.array[int],
    M_colind: wp.array[int],
    M_hinit_i: wp.array[int],
    M_in: wp.array2d[float],
    efc_type: wp.array2d[int],
    efc_J: wp.array3d[float],
    efc_D: wp.array2d[float],
    efc_aref: wp.array2d[float],
    efc_frictionloss: wp.array2d[float],
    group_count: wp.array[int],
    group_list: wp.array2d[int],
    group_dense: wp.array[wp.vec4i],
    vbase_in: wp.array[int],
    row2dof: wp.array2d[int],
    scale_in: wp.array[float],
    qfrc_smooth_in: wp.array2d[float],
    qacc_io: wp.array2d[float],
    Ma_io: wp.array2d[float],
    frc_out: wp.array2d[float],
    efc_force_out: wp.array2d[float],
    efc_state_out: wp.array2d[int],
    niter_out: wp.array[int],
    state_changed_out: wp.array[bool],
    done_out: wp.array[bool],
    solver_niter_out: wp.array[int],
    overflow_io: wp.array[int],
    ngroup_in: wp.array[int],
    group_asleep_in: wp.array2d[bool],
    group_idofadr_in: wp.array2d[int],
    map_idof2dof: wp.array2d[int],
    qacc0_in: wp.array2d[float],
    body_rootid: wp.array[int],
    geom_bodyid: wp.array[int],
    dof_bodyid: wp.array[int],
    body_subtree_last: wp.array[int],
    qvel: wp.array2d[float],
    subtree_com: wp.array2d[wp.vec3],
    cdof: wp.array2d[wp.spatial_vector],
    efc_id: wp.array2d[int],
    island_nefc: wp.array2d[int],
    island_iefcadr: wp.array2d[int],
    njmax: int,
    contact_dim: wp.array[int],
    contact_geom: wp.array[wp.vec2i],
    contact_pos: wp.array[wp.vec3],
    contact_frame: wp.array[wp.mat33],
    contact_friction: wp.array[types.vec5],
    island_rowadr: wp.array2d[int],
    group_idofadr: wp.array2d[int],
    group_nv: wp.array2d[int],
    group_island0: wp.array2d[int],
    group_nisland: wp.array2d[int],
    efc_Jqvel: wp.array2d[float],
    opt_timestep: wp.array[float],
    opt_impratio_invsqrt: wp.array[float],
    disableflags: int,
    body_invweight0: wp.array2d[wp.vec2],
    contact_dist: wp.array[float],
    contact_includemargin: wp.array[float],
    contact_solref: wp.array[wp.vec2],
    contact_solimp: wp.array[types.vec5],
    efc_idout: wp.array2d[int],
    efc_vel: wp.array2d[float],
    efc_pos: wp.array2d[float],
    efc_margin: wp.array2d[float],
    cvel: wp.array2d[wp.spatial_vector],
    eul_damp: wp.array2d[float],
    eul_qacc: wp.array2d[float],
    eul_skip: wp.array2d[int],
    jnt_dofadr: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_range: wp.array2d[wp.vec2],
    jnt_margin: wp.array2d[float],
    jnt_solref: wp.array2d[wp.vec2],
    jnt_solimp: wp.array2d[types.vec5],
    qpos: wp.array2d[float],
    dof_invweight0: wp.array2d[float],
    dof_frictionloss: wp.array2d[float],
    dof_solref: wp.array2d[wp.vec2],
    dof_solimp: wp.array2d[types.vec5],
    map_dof2idof: wp.array2d[int],
    crec: wp.array2d[wp.vec4],
  ): ...

  @wp.kernel(module="unique", enable_backward=False, module_options={"fast_math": True}, cuda_max_registers=maxreg or None)
  def kernel(
    ntree: int,
    opt_tolerance: wp.array[float],
    opt_ls_tolerance: wp.array[float],
    opt_iterations: int,
    opt_ls_iterations: int,
    dof_treeid: wp.array[int],
    tree_dofadr: wp.array[int],
    tree_dofnum: wp.array[int],
    M_rownnz: wp.array[int],
    M_rowadr: wp.array[int],
    M_colind: wp.array[int],
    M_hinit_i: wp.array[int],
    M_in: wp.array2d[float],
    efc_type: wp.array2d[int],
    efc_J: wp.array3d[float],
    efc_D: wp.array2d[float],
    efc_aref: wp.array2d[float],
    efc_frictionloss: wp.array2d[float],
    group_count: wp.array[int],
    group_list: wp.array2d[int],
    group_dense: wp.array[wp.vec4i],
    vbase_in: wp.array[int],
    row2dof: wp.array2d[int],
    scale_in: wp.array[float],
    qfrc_smooth_in: wp.array2d[float],
    nblock: int,
    qacc_io: wp.array2d[float],
    Ma_io: wp.array2d[float],
    frc_out: wp.array2d[float],
    efc_force_out: wp.array2d[float],
    efc_state_out: wp.array2d[int],
    niter_out: wp.array[int],
    state_changed_out: wp.array[bool],
    done_out: wp.array[bool],
    solver_niter_out: wp.array[int],
    overflow_io: wp.array[int],
    ngroup_in: wp.array[int],
    group_asleep_in: wp.array2d[bool],
    group_idofadr_in: wp.array2d[int],
    map_idof2dof: wp.array2d[int],
    qacc0_in: wp.array2d[float],
    body_rootid: wp.array[int],
    geom_bodyid: wp.array[int],
    dof_bodyid: wp.array[int],
    body_subtree_last: wp.array[int],
    qvel: wp.array2d[float],
    subtree_com: wp.array2d[wp.vec3],
    cdof: wp.array2d[wp.spatial_vector],
    efc_id: wp.array2d[int],
    island_nefc: wp.array2d[int],
    island_iefcadr: wp.array2d[int],
    njmax: int,
    contact_dim: wp.array[int],
    contact_geom: wp.array[wp.vec2i],
    contact_pos: wp.array[wp.vec3],
    contact_frame: wp.array[wp.mat33],
    contact_friction: wp.array[types.vec5],
    island_rowadr: wp.array2d[int],
    group_idofadr: wp.array2d[int],
    group_nv: wp.array2d[int],
    group_island0: wp.array2d[int],
    group_nisland: wp.array2d[int],
    efc_Jqvel: wp.array2d[float],
    opt_timestep: wp.array[float],
    opt_impratio_invsqrt: wp.array[float],
    disableflags: int,
    body_invweight0: wp.array2d[wp.vec2],
    contact_dist: wp.array[float],
    contact_includemargin: wp.array[float],
    contact_solref: wp.array[wp.vec2],
    contact_solimp: wp.array[types.vec5],
    efc_idout: wp.array2d[int],
    efc_vel: wp.array2d[float],
    efc_pos: wp.array2d[float],
    efc_margin: wp.array2d[float],
    cvel: wp.array2d[wp.spatial_vector],
    eul_damp: wp.array2d[float],
    eul_qacc: wp.array2d[float],
    eul_skip: wp.array2d[int],
    jnt_dofadr: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_range: wp.array2d[wp.vec2],
    jnt_margin: wp.array2d[float],
    jnt_solref: wp.array2d[wp.vec2],
    jnt_solimp: wp.array2d[types.vec5],
    qpos: wp.array2d[float],
    dof_invweight0: wp.array2d[float],
    dof_frictionloss: wp.array2d[float],
    dof_solref: wp.array2d[wp.vec2],
    dof_solimp: wp.array2d[types.vec5],
    map_dof2idof: wp.array2d[int],
    crec: wp.array2d[wp.vec4],
  ):
    blk, lane = wp.tid()
    group_newton(
      blk * wp.static(wpb) + lane // 32,
      nblock * wp.static(wpb),
      ntree,
      opt_tolerance,
      opt_ls_tolerance,
      opt_iterations,
      opt_ls_iterations,
      dof_treeid,
      tree_dofadr,
      tree_dofnum,
      M_rownnz,
      M_rowadr,
      M_colind,
      M_hinit_i,
      M_in,
      efc_type,
      efc_J,
      efc_D,
      efc_aref,
      efc_frictionloss,
      group_count,
      group_list,
      group_dense,
      vbase_in,
      row2dof,
      scale_in,
      qfrc_smooth_in,
      qacc_io,
      Ma_io,
      frc_out,
      efc_force_out,
      efc_state_out,
      niter_out,
      state_changed_out,
      done_out,
      solver_niter_out,
      overflow_io,
      ngroup_in,
      group_asleep_in,
      group_idofadr_in,
      map_idof2dof,
      qacc0_in,
      body_rootid,
      geom_bodyid,
      dof_bodyid,
      body_subtree_last,
      qvel,
      subtree_com,
      cdof,
      efc_id,
      island_nefc,
      island_iefcadr,
      njmax,
      contact_dim,
      contact_geom,
      contact_pos,
      contact_frame,
      contact_friction,
      island_rowadr,
      group_idofadr,
      group_nv,
      group_island0,
      group_nisland,
      efc_Jqvel,
      opt_timestep,
      opt_impratio_invsqrt,
      disableflags,
      body_invweight0,
      contact_dist,
      contact_includemargin,
      contact_solref,
      contact_solimp,
      efc_idout,
      efc_vel,
      efc_pos,
      efc_margin,
      cvel,
      eul_damp,
      eul_qacc,
      eul_skip,
      jnt_dofadr,
      jnt_qposadr,
      jnt_range,
      jnt_margin,
      jnt_solref,
      jnt_solimp,
      qpos,
      dof_invweight0,
      dof_frictionloss,
      dof_solref,
      dof_solimp,
      map_dof2idof,
      crec,
    )

  return kernel


def supported(m: types.Model, d: types.Data) -> bool:
  return (
    _ON
    and d.qacc.device.is_cuda
    and m.opt.cone == types.ConeType.PYRAMIDAL
    and m.opt.iterations > 0
    and 0 < island.dense_width(m) <= 32
  )


def solve(m: types.Model, d: types.Data, ctx: types.IslandContext, g: types.IslandGroups):
  """Solves the listed one-tile groups with dense rows (marks them done)."""
  flat = d.nworld * m.ntree
  nblock = max(1, min((flat + _WPB - 1) // _WPB, d.qacc.device.sm_count * _BLOCKS_PER_SM))
  wp.launch_tiled(
    _group_newton(island.dense_width(m), _RT, _WPB, False, d.qacc.device.arch),
    dim=nblock,
    inputs=[
      m.ntree,
      m.opt.tolerance,
      m.opt.ls_tolerance,
      m.opt.iterations,
      m.opt.ls_iterations,
      m.dof_treeid,
      m.tree_dofadr,
      m.tree_dofnum,
      m.M_rownnz,
      m.M_rowadr,
      m.M_colind,
      m.M_hinit_i,
      d.M,
      d.efc.type,
      d.efc.J,
      d.efc.D,
      d.efc.aref,
      d.efc.frictionloss,
      ctx.group_count,
      ctx.group_list,
      g.group_dense.reshape(flat),
      ctx.vbase.reshape(flat),
      ctx.row2dof,
      ctx.scale.reshape(flat),
      ctx.qfrc_smooth,
      nblock,
    ],
    outputs=[
      ctx.qacc,
      ctx.Ma,
      ctx.frc,
      d.efc.force,
      d.efc.state,
      ctx.niter.reshape(flat),
      ctx.state_changed.reshape(flat),
      ctx.done.reshape(flat),
      d.solver_niter,
      d.overflow,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      0,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      0,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
    ],
    block_dim=32 * _WPB,
  )


def direct_cap(m: types.Model, d: types.Data) -> int:
  """Rows of the dense groups solve_direct takes (0: off): island_solver lists none of them."""
  return 32 * _RT if (_DIRECT_ON and supported(m, d)) else 0


_SER = os.environ.get("MJW_ISL_CN_SER", "0") == "1"  # (+6..8%: the code paths in every row loop cost more than the dense rows)
_JHF = os.environ.get("MJW_ISL_CN_JHF", "0") == "1"
_PF8 = os.environ.get("MJW_ISL_CN_PF8", "1") == "1"
_HSJ = os.environ.get("MJW_ISL_CN_HSJ", "1") == "1"
_JV4 = os.environ.get("MJW_ISL_CN_JV4", "0") == "1"


def ser_ok(m: types.Model, d: types.Data) -> bool:
  """Whether solve_direct's groups take their limit and DOF friction rows as a column and a sign (SER).

  The row kernels then write that code in place of the dense row, and island_world leaves the rows unzeroed:
  every non-contact row must be single-entry (io m._ser_model), and the solve's paths those of the code.
  """
  return (
    _SER
    and not dlim_ok(m, d)
    and bool(getattr(m, "_ser_model", False))
    and direct_cap(m, d) > 0
    and _lean_rows(m, d)
    and djac_ok(m, d)
    and (d.qacc.device.arch >= 100 if _DJACI_ENV is None else _DJACI_ENV == "1")  # (its codes in DJACI's sRj)
    and not _JV4
    and _PF8
    and _HSJ
    and not _JHF
  )


_CREC = os.environ.get("MJW_ISL_CN_CREC", "0") == "1"  # (+3..5%: the records cost the contact rows kernel more than DJAC saves)
_CREC_BUF = {}


def crec_ok(m: types.Model, d: types.Data) -> bool:
  """Whether the contact rows' kernel writes a record per dense group's contact for island_cn's DJAC (CREC)."""
  return _CREC and _FRM and _FRS and djac_ok(m, d) and _lean_rows(m, d) and m.opt.cone == types.ConeType.PYRAMIDAL


def crec_buffer(m: types.Model, d: types.Data) -> wp.array:
  e = _CREC_BUF.get(id(d.qacc))
  if e is None or e[0] is not d.qacc:
    e = _CREC_BUF[id(d.qacc)] = (d.qacc, wp.empty((max(1, d.naconmax), 8), dtype=wp.vec4, device=d.qacc.device))
  return e[1]


_DLIM = os.environ.get("MJW_ISL_CN_DLIM", "1") == "1"


def dlim_ok(m: types.Model, d: types.Data) -> bool:
  """Whether solve_direct's groups compute their limit and DOF friction rows (DLIM): the row kernels write only
  their type and id, island_world leaves the rows unzeroed (every non-contact row single-entry, io m._ser_model)."""
  return (
    _DLIM
    and bool(getattr(m, "_ser_model", False))
    and m.opt.integrator != types.IntegratorType.DISCRETE
    and direct_cap(m, d) > 0
    and _lean_rows(m, d)
    and djac_ok(m, d)
  )


def _lean_rows(m: types.Model, d: types.Data) -> bool:
  from mujoco_warp._src import constraint  # noqa: PLC0415

  return constraint._island_lean_rows(m, d)


def djac_ok(m: types.Model, d: types.Data) -> bool:
  """Whether solve_direct computes its groups' contact rows (contact_jac_group skips them)."""
  return _DJAC and direct_cap(m, d) > 0 and _JACG and getattr(m, "_body_subtree_last", None) is not None and rows_fused(m)


def solve_direct(m: types.Model, d: types.Data, g: types.IslandGroups):
  """Solves the awake dense groups of up to direct_cap rows from island_layout's buffers."""
  flat = d.nworld * m.ntree
  nblock = max(1, min((flat + _WPB - 1) // _WPB, d.qacc.device.sm_count * _BLOCKS_PER_SM))
  qacc0 = d.qacc_smooth if m.opt.disableflags & types.DisableBit.WARMSTART else d.qacc_warmstart
  djac = bool(getattr(d, "_isl_djac", False)) and djac_ok(m, d)
  from mujoco_warp._src import forward  # noqa: PLC0415

  eul = _EUL and forward.euler_pre_ok(m, d)
  eulb = (None, None, None)
  if eul:  # (forward.euler's damping solve of these groups' trees here: M is at hand)
    qe, damp, skip = forward.euler_bufs(m, d)
    skip.zero_()
    forward.euler_damp_deriv(m, d, damp)
    eulb = (damp, qe, skip)
    d._euler_pre = True
  leanr = bool(getattr(d, "_isl_leanr", False))
  wp.launch_tiled(
    _group_newton(
      island.dense_width(m),
      _RT,
      _WPB,
      True,
      d.qacc.device.arch,
      djac,
      rows_fused(m),
      leanr,
      eul,
      ser_ok(m, d),
      dlim_ok(m, d),
      crec_ok(m, d),
    ),
    dim=nblock,
    inputs=[
      m.ntree,
      m.opt.tolerance,
      m.opt.ls_tolerance,
      m.opt.iterations,
      m.opt.ls_iterations,
      m.dof_treeid,
      m.tree_dofadr,
      m.tree_dofnum,
      m.M_rownnz,
      m.M_rowadr,
      m.M_colind,
      m.M_hinit_i,
      d.M,
      d.efc.type,
      d.efc.J,
      d.efc.D,
      d.efc.aref,
      d.efc.frictionloss,
      None,
      None,
      g.group_dense.reshape(flat),
      None,
      None,
      None,
      d.qfrc_smooth,
      nblock,
    ],
    outputs=[
      d.qacc,
      d.efc.Ma,
      d.qfrc_constraint,
      d.efc.force,
      d.efc.state,
      None,
      None,
      None,
      d.solver_niter,
      d.overflow,
      g.ngroup,
      g.group_asleep,
      g.group_idofadr,
      d.map_idof2dof,
      qacc0,
      m._geom_rootid,
      m.geom_bodyid,
      m.dof_bodyid,
      m._body_subtree_last if djac else None,
      d.qvel,
      d.subtree_com,
      d.cdof,
      d.efc.id,
      d.island_nefc,
      d.island_iefcadr,
      d.njmax,
      d.contact.dim,
      d.contact.geom,
      d.contact.pos,
      d.contact.frame,
      d.contact.friction,
      g.island_rowadr,
      g.group_idofadr,
      g.group_nv,
      g.group_island0,
      g.group_nisland,
      d.efc.Jqvel,
      m.opt.timestep,
      m.opt.impratio_invsqrt,
      int(m.opt.disableflags),
      m.body_invweight0,
      d.contact.dist,
      d.contact.includemargin,
      d.contact.solref,
      d.contact.solimp,
      d.efc.id,
      d.efc.vel,
      d.efc.pos,
      d.efc.margin,
      d.cvel,
      *eulb,
      m.jnt_dofadr,
      m.jnt_qposadr,
      m.jnt_range,
      m.jnt_margin,
      m.jnt_solref,
      m.jnt_solimp,
      d.qpos,
      m.dof_invweight0,
      m.dof_frictionloss,
      m.dof_solref,
      m.dof_solimp,
      d.map_dof2idof,
      crec_buffer(m, d) if crec_ok(m, d) else None,
    ],
    block_dim=32 * _WPB,
  )


_JAC_ON = os.environ.get("MJW_ISL_CN_JAC", "1") == "1"
_SPCOND = os.environ.get("MJW_ISL_CN_SPCOND", "1") == "1"  # (any_sparse: the sparse jac conditional)
_JQV = os.environ.get("MJW_ISL_CN_JQV", "0") == "1"  # (contact J qvel from cvel: the cvel writes cost more, +1%)
_EUL = (
  os.environ.get("MJW_ISL_CN_EUL", "0") == "1"
)  # (forward.euler's damping solve here: +0.5..1%, the solve's warps are scarce)
_FRM = os.environ.get("MJW_ISL_CN_FRM", "1") == "1"  # (contact rows from the frame rows, computed once)
_DJACI_ENV = os.environ.get(
  "MJW_ISL_CN_DJACI"
)  # (sm_100+: -0.5..-1.1%; L40S +1.7%)  # (DJAC rows' J qacc - aref and D for the first pass)
_FRS = os.environ.get("MJW_ISL_CN_FRS", "1") == "1"  # (FRM's frame sums by one reduce-scatter)
_DJAC = os.environ.get("MJW_ISL_CN_DJAC", "1") == "1"  # (solve_direct computes its contact rows)
_DIRECT_ON = os.environ.get("MJW_ISL_CN_DIRECT", "1") == "1"  # (solve_direct: groups beside island_solver's)

_JAC_SRC = r"""
#define FULL 0xffffffffu
#define DALIGN {DALIGN}
#define AT(T, a, i, j) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1]))
#define AT1(T, a, i) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0]))
#define PTR1(T, a, i) ((const T*)((char*)(a).data + (size_t)(i) * (a).strides[0]))
#define PTR2(T, a, i, j) ((const T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1]))
auto wsum = [](float v) {{
  v += __shfl_xor_sync(FULL, v, 16);
  v += __shfl_xor_sync(FULL, v, 8);
  v += __shfl_xor_sync(FULL, v, 4);
  v += __shfl_xor_sync(FULL, v, 2);
  v += __shfl_xor_sync(FULL, v, 1);
  return v;
}};
const int lane = threadIdx.x & 31;
const int ncon = min(AT1(int, nacon, 0), naconmax);
// a warp per contact: its group's DOFs on the lanes, its rows in the group's dense block
for (int conid = gwarp; conid < ncon; conid += nwarp) {{
  const int efcid0 = AT(int, contact_efc_address, conid, 0);
  if (efcid0 < 0 || efcid0 >= njmax) continue;
  const int w = AT1(int, contact_worldid, conid);
  const int grp = AT(int, efc_group, w, efcid0);
  if (grp < 0) continue;
  const int* gd = PTR2(int, group_dense, w, grp);
  const int dn = gd[0];
  if (dn == 0) continue;  // (sparse rows: _efc_contact_jac_sparse's)
  const int stride = (dn + DALIGN - 1) / DALIGN * DALIGN, adr0 = gd[1], rowadr = gd[3];
  const int nv = AT(int, group_nv, w, grp), idofadr = AT(int, group_idofadr, w, grp);
  const int dof = lane < nv ? AT(int, map_idof2dof, w, idofadr + lane) : -1;
  const int condim = AT1(int, contact_dim, conid);
  const int* geom = PTR1(int, contact_geom, conid);
  const int b1 = AT1(int, geom_bodyid, geom[0]), b2 = AT1(int, geom_bodyid, geom[1]);
  const float* pos = PTR1(float, contact_pos, conid);
  const float* c1 = PTR2(float, subtree_com, w, AT1(int, body_rootid, b1));
  const float* c2 = PTR2(float, subtree_com, w, AT1(int, body_rootid, b2));
  float cd[6] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f}}, qv = 0.f;
  int a1 = 0, a2 = 0;
  if (dof >= 0) {{
    const float* c = PTR2(float, cdof, w, dof);
#pragma unroll
    for (int i = 0; i < 6; i++) cd[i] = c[i];
    qv = AT(float, qvel, w, dof);
    a1 = AT(int, body_isdofancestor, b1, dof);
    a2 = AT(int, body_isdofancestor, b2, dof);
  }}
  float jp[3], jr[3], f[9], mu[5];
  {{
    float p1[3] = {{0.f, 0.f, 0.f}}, p2[3] = {{0.f, 0.f, 0.f}};
    const float o1[3] = {{pos[0] - c1[0], pos[1] - c1[1], pos[2] - c1[2]}};
    const float o2[3] = {{pos[0] - c2[0], pos[1] - c2[1], pos[2] - c2[2]}};
    // (cdof: angular, then linear; jacp = linear + angular x offset)
    if (a1) {{
      p1[0] = cd[3] + cd[1] * o1[2] - cd[2] * o1[1];
      p1[1] = cd[4] + cd[2] * o1[0] - cd[0] * o1[2];
      p1[2] = cd[5] + cd[0] * o1[1] - cd[1] * o1[0];
    }}
    if (a2) {{
      p2[0] = cd[3] + cd[1] * o2[2] - cd[2] * o2[1];
      p2[1] = cd[4] + cd[2] * o2[0] - cd[0] * o2[2];
      p2[2] = cd[5] + cd[0] * o2[1] - cd[1] * o2[0];
    }}
#pragma unroll
    for (int i = 0; i < 3; i++) {{
      jp[i] = p2[i] - p1[i];
      jr[i] = (a2 ? cd[i] : 0.f) - (a1 ? cd[i] : 0.f);
    }}
    const float* fr = PTR1(float, contact_frame, conid);
#pragma unroll
    for (int i = 0; i < 9; i++) f[i] = fr[i];
    const float* fm = PTR1(float, contact_friction, conid);
#pragma unroll
    for (int i = 0; i < 5; i++) mu[i] = fm[i];
  }}
  float* const Jw = (float*)((char*)efc_J.data + (size_t)w * efc_J.strides[0]) + adr0;
  const int nrow = ELLIPTIC ? condim : (condim == 1 ? 1 : 2 * (condim - 1));
  for (int dimid = 0; dimid < nrow; dimid++) {{
    const int efcid = AT(int, contact_efc_address, conid, dimid);
    if (efcid < 0 || efcid >= njmax) continue;
    float J;
#if ELLIPTIC
    if (NMAXCONDIM <= 3 || dimid < 3) J = jp[0] * f[3 * dimid] + jp[1] * f[3 * dimid + 1] + jp[2] * f[3 * dimid + 2];
    else J = jr[0] * f[3 * (dimid - 3)] + jr[1] * f[3 * (dimid - 3) + 1] + jr[2] * f[3 * (dimid - 3) + 2];
#else
    J = jp[0] * f[0] + jp[1] * f[1] + jp[2] * f[2];
    if (NMAXCONDIM > 1 && condim > 1) {{
      const int d2 = dimid / 2 + 1;
      const float s = mu[d2 - 1] * (1.f - 2.f * (float)(dimid & 1));
      const float* v = d2 <= 2 ? jp : jr;
      const int fi = d2 <= 2 ? 3 * d2 : 3 * (d2 - 3);
      J += s * (v[0] * f[fi] + v[1] * f[fi + 1] + v[2] * f[fi + 2]);
    }}
#endif
    if (lane < stride) Jw[(size_t)(efcid - rowadr) * stride + lane] = J;
    const float jq = wsum(J * qv);
    if (lane == 0) AT(float, efc_Jqvel, w, efcid) = jq;
  }}
}}
"""


@wp.kernel(module="unique", enable_backward=False)
def _zero_rejected_rows(
  # Data in:
  nefc_in: wp.array[int],
  efc_id_in: wp.array2d[int],
  efc_type_in: wp.array2d[int],
  # In:
  efc_group_in: wp.array2d[int],
  group_dense_in: wp.array2d[wp.vec4i],
  # Data out:
  efc_J_out: wp.array3d[float],
):
  worldid, efcid = wp.tid()
  if efcid >= nefc_in[worldid] or efc_id_in[worldid, efcid] >= 0 or efc_type_in[worldid, efcid] != -1:
    return
  g = efc_group_in[worldid, efcid]
  if g < 0:
    return
  dense = group_dense_in[worldid, g]
  if dense[0] == 0:
    return
  stride = island.dense_stride(dense[0])
  for c in range(stride):
    efc_J_out[worldid, 0, dense[1] + (efcid - dense[3]) * stride + c] = 0.0


@wp.kernel(module="unique", enable_backward=False)
def _any_sparse(
  # In:
  ngroup_in: wp.array[int],
  group_dense_in: wp.array2d[wp.vec4i],
  group_nefc_in: wp.array2d[int],
  # Out:
  flag_out: wp.array[int],
):
  worldid, g = wp.tid()
  if g < ngroup_in[worldid] and group_dense_in[worldid, g][0] == 0 and group_nefc_in[worldid, g] > 0:
    flag_out[0] = 1


_FLAGS = {}  # id(d.qacc) -> (d.qacc, flag)


def sparse_cond(m: types.Model, d: types.Data) -> bool:
  """Whether the sparse contact rows' kernel runs behind a graph conditional on any_sparse."""
  dev = d.qacc.device
  if not (_JACG and _SPCOND and m.opt.graph_conditional and jac_supported(m) and dev.is_cuda):
    return False
  # (a conditional node only on the capturing stream itself: Warp would synchronize a side stream)
  return not dev.is_capturing or dev.captures.get(dev.stream) is not None


def any_sparse(m: types.Model, d: types.Data, g: types.IslandGroups) -> wp.array:
  """A flag (1 element): whether any world has a group with sparse rows."""
  e = _FLAGS.get(id(d.qacc))
  if e is None or e[0] is not d.qacc:
    e = _FLAGS[id(d.qacc)] = (d.qacc, wp.zeros(1, dtype=int, device=d.qacc.device))
  e[1].zero_()
  wp.launch(_any_sparse, dim=(d.nworld, m.ntree), inputs=[g.ngroup, g.group_dense, g.group_nefc], outputs=[e[1]])
  return e[1]


def jac_supported(m: types.Model) -> bool:
  return _JAC_ON and 0 < island.dense_width(m) <= 32


@cache_kernel
def _contact_jac(elliptic: bool, nmaxcondim: int):
  src = (
    f"#define ELLIPTIC {int(elliptic)}\n#define NMAXCONDIM {nmaxcondim}\n"
    f"#define ROW_CLASSES {island.ROW_CLASSES}\n#define ROW_CONTACT {island.ROW_CONTACT}\n"
    + _JAC_SRC.format(DALIGN=island.DENSE_ALIGN)
  )

  @wp.func_native(src)
  def jac(
    gwarp: int,
    nwarp: int,
    nworld: int,
    ntree: int,
    body_rootid: wp.array[int],
    geom_bodyid: wp.array[int],
    body_isdofancestor: wp.array2d[int],
    qvel: wp.array2d[float],
    subtree_com: wp.array2d[wp.vec3],
    cdof: wp.array2d[wp.spatial_vector],
    efc_group: wp.array2d[int],
    map_idof2dof: wp.array2d[int],
    njmax: int,
    nacon: wp.array[int],
    naconmax: int,
    contact_worldid: wp.array[int],
    contact_dim: wp.array[int],
    contact_geom: wp.array[wp.vec2i],
    contact_pos: wp.array[wp.vec3],
    contact_frame: wp.array[wp.mat33],
    contact_friction: wp.array[types.vec5],
    contact_efc_address: wp.array2d[int],
    group_dense: wp.array2d[wp.vec4i],
    group_idofadr: wp.array2d[int],
    group_nv: wp.array2d[int],
    efc_J: wp.array3d[float],
    efc_Jqvel: wp.array2d[float],
  ): ...

  @wp.kernel(module="unique", enable_backward=False, module_options={"fast_math": True})
  def kernel(
    nworld: int,
    ntree: int,
    nblock: int,
    body_rootid: wp.array[int],
    geom_bodyid: wp.array[int],
    body_isdofancestor: wp.array2d[int],
    qvel: wp.array2d[float],
    subtree_com: wp.array2d[wp.vec3],
    cdof: wp.array2d[wp.spatial_vector],
    efc_group: wp.array2d[int],
    map_idof2dof: wp.array2d[int],
    njmax: int,
    nacon: wp.array[int],
    naconmax: int,
    contact_worldid: wp.array[int],
    contact_dim: wp.array[int],
    contact_geom: wp.array[wp.vec2i],
    contact_pos: wp.array[wp.vec3],
    contact_frame: wp.array[wp.mat33],
    contact_friction: wp.array[types.vec5],
    contact_efc_address: wp.array2d[int],
    group_dense: wp.array2d[wp.vec4i],
    group_idofadr: wp.array2d[int],
    group_nv: wp.array2d[int],
    efc_J: wp.array3d[float],
    efc_Jqvel: wp.array2d[float],
  ):
    blk, lane = wp.tid()
    jac(
      blk * 4 + lane // 32,
      nblock * 4,
      nworld,
      ntree,
      body_rootid,
      geom_bodyid,
      body_isdofancestor,
      qvel,
      subtree_com,
      cdof,
      efc_group,
      map_idof2dof,
      njmax,
      nacon,
      naconmax,
      contact_worldid,
      contact_dim,
      contact_geom,
      contact_pos,
      contact_frame,
      contact_friction,
      contact_efc_address,
      group_dense,
      group_idofadr,
      group_nv,
      efc_J,
      efc_Jqvel,
    )

  return kernel


def contact_jac(m: types.Model, d: types.Data, g: types.IslandGroups, island_rowadr: wp.array):
  """The dense groups' contact rows and J qvel (island order), a warp per group."""
  nblock = max(1, min((d.naconmax + 3) // 4, d.qacc.device.sm_count * 16))
  wp.launch_tiled(
    _contact_jac(m.opt.cone == types.ConeType.ELLIPTIC, int(m.nmaxcondim)),
    dim=nblock,
    inputs=[
      d.nworld,
      m.ntree,
      nblock,
      m.body_rootid,
      m.geom_bodyid,
      m.body_isdofancestor,
      d.qvel,
      d.subtree_com,
      d.cdof,
      g.efc_group,
      d.map_idof2dof,
      d.njmax,
      d.nacon,
      d.naconmax,
      d.contact.worldid,
      d.contact.dim,
      d.contact.geom,
      d.contact.pos,
      d.contact.frame,
      d.contact.friction,
      d.contact.efc_address,
      g.group_dense,
      g.group_idofadr,
      g.group_nv,
    ],
    outputs=[d.efc.J, d.efc.Jqvel],
    block_dim=128,
  )
  # rejected contacts' rows (no contact): zero in the dense blocks, as _efc_contact_jac_dense
  wp.launch(
    _zero_rejected_rows,
    dim=(d.nworld, d.njmax),
    inputs=[d.nefc, d.efc.id, d.efc.type, g.efc_group, g.group_dense],
    outputs=[d.efc.J],
  )


_JACG = os.environ.get("MJW_ISL_CN_JACG", "1") == "1"
_ROWSF = (
  os.environ.get("MJW_ISL_CN_ROWSF", "1") == "1"
)  # (the dense groups' contact rows' D, aref with their J)  # (contact rows a warp per group, contacts prefetched by lane)

_JACG_SRC = r"""
#define FULL 0xffffffffu
#define DALIGN {DALIGN}
#define AT(T, a, i, j) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1]))
#define AT1(T, a, i) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0]))
#define PTR1(T, a, i) ((const T*)((char*)(a).data + (size_t)(i) * (a).strides[0]))
#define PTR2(T, a, i, j) ((const T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1]))
auto wsum = [](float v) {{
  v += __shfl_xor_sync(FULL, v, 16);
  v += __shfl_xor_sync(FULL, v, 8);
  v += __shfl_xor_sync(FULL, v, 4);
  v += __shfl_xor_sync(FULL, v, 2);
  v += __shfl_xor_sync(FULL, v, 1);
  return v;
}};
const int lane = threadIdx.x & 31;
const int total = nworld * ntree;
#if SKIPT  // (no group island_cn.solve_direct leaves: island_world's flag)
if (listed.data && !AT1(int, listed, 0)) return;
#endif
for (int u = gwarp; u < total; u += nwarp) {{
  const int w = u / ntree, g = u - (u / ntree) * ntree;
  const int* gd = PTR2(int, group_dense, w, g);
  const int dn = gd[0];
  // (ROWSF: the sparse groups' contact rows too, their impedance from J qvel; _efc_contact_update does not run)
  if (dn == 0 && (!ROWSF || g >= AT1(int, ngroup, w))) continue;
#if SKIPT  // (island_cn.solve_direct's groups: it computes their rows itself, DJAC)
  if (dn > 0 && gd[2] <= SKIPT && g < AT1(int, ngroup, w) && !AT(bool, group_asleep, w, g)) continue;
#endif
  const bool dj = dn > 0;
  const int stride = (dn + DALIGN - 1) / DALIGN * DALIGN, adr0 = gd[1], rowadr = gd[3];
  const int nv = AT(int, group_nv, w, g), idofadr = AT(int, group_idofadr, w, g);
  const int island0 = AT(int, group_island0, w, g), nisl = AT(int, group_nisland, w, g);
  // the lane's DOF: its cdof and qvel, and its body's subtree (bodies in depth-first order: a range)
  const int dof = dj && lane < nv ? AT(int, map_idof2dof, w, idofadr + lane) : -1;
  float cd[6] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f}}, qv = 0.f, qa = 0.f;
  int sb0 = 1 << 30, sb1 = -1;
#if DJACI  // (the rows' J qacc - aref and D here, for the solve's first pass: sRf marks them)
  if (lane < RT) sRm[lane] = 0u;
  __syncwarp();
#endif
  if (dof >= 0) {{
    const float* c = PTR2(float, cdof, w, dof);
#pragma unroll
    for (int i = 0; i < 6; i++) cd[i] = c[i];
    qv = AT(float, qvel, w, dof);
#if DJACI
    qa = AT(float, qacc0_in, w, dof);
#endif
    sb0 = AT1(int, dof_bodyid, dof);
    sb1 = AT1(int, body_subtree_last, sb0);
  }}
  float* const Jw = (float*)((char*)efc_J.data + (size_t)w * efc_J.strides[0]) + adr0;
  for (int k = 0; k < nisl; k++) {{
    const int isl = island0 + k;
    const int start = AT(int, island_rowadr, w, isl * ROW_CLASSES + ROW_CONTACT);
    const int end = min(AT(int, island_iefcadr, w, isl) + AT(int, island_nefc, w, isl), njmax);
#if DLIM  // (the island's limit and DOF friction rows here: the row kernels wrote only their type and id)
    if (dj) {{
      const int o0 = AT(int, island_rowadr, w, isl * ROW_CLASSES + ROW_OTHER), o1 = min(start, end);
      for (int c0 = o0; c0 < o1; c0 += 32) {{
        const int r = c0 + lane;
        const bool in = r < o1;
        const int ty = in ? AT(int, efc_type, w, r) : -1;
        const int id = in ? AT(int, efc_id, w, r) : -1;
        int col = -1;
        float sg = 1.f;
        if (ty == CT_LIMIT_JOINT || ty == CT_FRICTION_DOF) {{
          const bool lim = ty == CT_LIMIT_JOINT;
          const int dofr = lim ? AT1(int, jnt_dofadr, id) : id;
          float pos = 0.f, fl = 0.f;
          const float* sr;
          const float* si;
          if (lim) {{  // (constraint._limit_slide_hinge: a joint's second row is its upper side)
            const float qp = AT(float, qpos, w, AT1(int, jnt_qposadr, id));
            const float* rg = PTR2(float, jnt_range, w % jnt_range.shape[0], id);
            const float mg = AT(float, jnt_margin, w % jnt_margin.shape[0], id);
            const bool second =
              r - 1 >= o0 && AT(int, efc_id, w, r - 1) == id && AT(int, efc_type, w, r - 1) == CT_LIMIT_JOINT;
            const bool lo = qp - rg[0] < mg && !second;
            sg = lo ? 1.f : -1.f;
            pos = (lo ? qp - rg[0] : rg[1] - qp) - mg;
            sr = PTR2(float, jnt_solref, w % jnt_solref.shape[0], id);
            si = PTR2(float, jnt_solimp, w % jnt_solimp.shape[0], id);
          }} else {{
            fl = AT(float, dof_frictionloss, w % dof_frictionloss.shape[0], id);
            sr = PTR2(float, dof_solref, w % dof_solref.shape[0], id);
            si = PTR2(float, dof_solimp, w % dof_solimp.shape[0], id);
          }}
          // constraint._contact_kbimp, _efc_row (not discrete)
          const float dt = AT1(float, opt_timestep, w % opt_timestep.shape[0]);
          float timeconst = sr[0];
          const float dampratio = sr[1];
          if (!(disableflags & DSBL_REFSAFE)) timeconst = fmaxf(timeconst, 2.f * dt);
          const float dmin = fminf(fmaxf(si[0], MINIMP), MAXIMP), dmax = fminf(fmaxf(si[1], MINIMP), MAXIMP);
          const float width = fmaxf(MINVAL, si[2]), mid = fminf(fmaxf(si[3], MINIMP), MAXIMP), power = fmaxf(1.f, si[4]);
          const float dmax_sq = dmax * dmax;
          const float kk = !lim ? 0.f
                                : (sr[0] <= 0.f ? -sr[0] / fmaxf(MINVAL, dmax_sq)
                                                : 1.f / fmaxf(MINVAL, dmax_sq * timeconst * timeconst * dampratio * dampratio));
          const float bb = sr[1] <= 0.f ? -sr[1] / fmaxf(MINVAL, dmax) : 2.f / fmaxf(MINVAL, dmax * timeconst);
          const float imp_x = fabsf(pos) / width;
          float imp;
          if (dmin == dmax || si[2] <= MINVAL) imp = 0.5f * (dmin + dmax);
          else if (imp_x <= 0.f) imp = dmin;
          else if (imp_x >= 1.f) imp = dmax;
          else if (power == 1.f) imp = dmin + imp_x * (dmax - dmin);
          else if (imp_x <= mid) imp = fminf(fmaxf(dmin + (1.f / powf(mid, power - 1.f)) * powf(imp_x, power) * (dmax - dmin), dmin), dmax);
          else imp = fminf(fmaxf(dmin + (1.f - (1.f / powf(1.f - mid, power - 1.f)) * powf(1.f - imp_x, power)) * (dmax - dmin), dmin), dmax);
          const float invw = AT(float, dof_invweight0, w % dof_invweight0.shape[0], dofr);
          const float vel = sg * AT(float, qvel, w, dofr);
          AT(float, efc_D, w, r) = 1.f / fmaxf(invw * (1.f - imp) / imp, MINVAL);
          AT(float, efc_aref, w, r) = -kk * imp * pos - bb * vel;
          AT(float, efc_frictionloss, w, r) = fl;
          col = AT(int, map_dof2idof, w, dofr) - idofadr;
        }}
        // the rows' J, a row at a time over the lanes (whole rows: island_world leaves them unzeroed)
        for (unsigned mrow = __ballot_sync(FULL, in); mrow; mrow &= mrow - 1) {{
          const int s = __ffs(mrow) - 1;
          const int cs = __shfl_sync(FULL, col, s);
          const float gs = __shfl_sync(FULL, sg, s);
          if (lane < stride) Jw[(size_t)(c0 + s - rowadr) * stride + lane] = lane == cs ? gs : 0.f;
        }}
      }}
    }}
#endif
    for (int c0 = start; c0 < end; c0 += 32) {{
      // the chunk's rows: a contact's first row starts it (its rows are contiguous)
      const int r = c0 + lane;
      const int id = r < end ? AT(int, efc_id, w, r) : -2;
      const int idp = r - 1 >= start && r < end ? AT(int, efc_id, w, r - 1) : -3;
      const bool first = id >= 0 && id != idp;
      const unsigned zmask = __ballot_sync(FULL, r < end && id < 0);
      unsigned fmask = __ballot_sync(FULL, first);
      // the lane's contact (if it starts one): loaded by all such lanes at once
      float pos[3], fr[9], mu[5], o1[3], o2[3], dv[3] = {{0.f, 0.f, 0.f}}, dw[3] = {{0.f, 0.f, 0.f}};
      float rD = 0.f, rki = 0.f, rb = 0.f, rpos = 0.f, rincl = 0.f;
      int condim = 0, b1 = 0, b2 = 0;
#if CREC  // (the contact rows' kernel's record: one load chain, constraint._efc_contact_init)
      if (first) {{
        const float4* q4 = reinterpret_cast<const float4*>(&AT(float, crec, id, 0));
        const float4 v0 = q4[0], v1 = q4[1], v2 = q4[2], v3 = q4[3], v4 = q4[4], v5 = q4[5], v6 = q4[6];
        o1[0] = v0.x; o1[1] = v0.y; o1[2] = v0.z; o2[0] = v0.w; o2[1] = v1.x; o2[2] = v1.y;
        fr[0] = v1.z; fr[1] = v1.w; fr[2] = v2.x; fr[3] = v2.y; fr[4] = v2.z; fr[5] = v2.w; fr[6] = v3.x; fr[7] = v3.y;
        fr[8] = v3.z;
        mu[0] = v3.w; mu[1] = v4.x; mu[2] = v4.y; mu[3] = v4.z; mu[4] = v4.w;
        condim = (int)v5.x; b1 = (int)v5.y; b2 = (int)v5.z;
        rD = v5.w; rki = v6.x; rb = v6.y; rpos = v6.z; rincl = v6.w;
      }}
      if (0) {{
#else
      if (first) {{
#endif
        condim = AT1(int, contact_dim, id);
        const int* geom = PTR1(int, contact_geom, id);
        b1 = AT1(int, geom_bodyid, geom[0]);
        b2 = AT1(int, geom_bodyid, geom[1]);
        const float* p = PTR1(float, contact_pos, id);
        const float* f = PTR1(float, contact_frame, id);
        const float* fm = PTR1(float, contact_friction, id);
#pragma unroll
        for (int i = 0; i < 3; i++) pos[i] = p[i];
#pragma unroll
        for (int i = 0; i < 9; i++) fr[i] = f[i];
#pragma unroll
        for (int i = 0; i < 5; i++) mu[i] = fm[i];
        // (body_rootid: per geom, its body's root (io m._geom_rootid): beside geom_bodyid, not after it)
        const float* c1 = PTR2(float, subtree_com, w, AT1(int, body_rootid, geom[0]));
        const float* c2 = PTR2(float, subtree_com, w, AT1(int, body_rootid, geom[1]));
#pragma unroll
        for (int i = 0; i < 3; i++) {{
          o1[i] = pos[i] - c1[i];
          o2[i] = pos[i] - c2[i];
        }}
#if JQV  // (J qvel from the bodies' velocities at the contact: cvel's linear part + angular x offset)
        {{
          const float* v1 = PTR2(float, cvel, w, b1);
          const float* v2 = PTR2(float, cvel, w, b2);
          dw[0] = v2[0] - v1[0]; dw[1] = v2[1] - v1[1]; dw[2] = v2[2] - v1[2];
          dv[0] = (v2[3] + v2[1] * o2[2] - v2[2] * o2[1]) - (v1[3] + v1[1] * o1[2] - v1[2] * o1[1]);
          dv[1] = (v2[4] + v2[2] * o2[0] - v2[0] * o2[2]) - (v1[4] + v1[2] * o1[0] - v1[0] * o1[2]);
          dv[2] = (v2[5] + v2[0] * o2[1] - v2[1] * o2[0]) - (v1[5] + v1[0] * o1[1] - v1[1] * o1[0]);
        }}
#endif
#if ROWSF  // (the rows' impedance per contact: constraint._efc_contact_update, _efc_row; pyramidal, not discrete)
        {{
          const float dt = AT1(float, opt_timestep, w % opt_timestep.shape[0]);
          const float iri = AT1(float, opt_impratio_invsqrt, w % opt_impratio_invsqrt.shape[0]);
          const int bw = w % body_invweight0.shape[0];
          float invw = AT(float, body_invweight0, bw, b1) + AT(float, body_invweight0, bw, b2);
          if (condim > 1) {{
            invw = invw + mu[0] * mu[0] * invw;
            invw = invw * 2.f * mu[0] * mu[0] * iri * iri;
          }}
          const float* sr = PTR1(float, contact_solref, id);
          const float* si = PTR1(float, contact_solimp, id);
          rincl = AT1(float, contact_includemargin, id);
          rpos = AT1(float, contact_dist, id) - rincl;
          float timeconst = sr[0];
          const float dampratio = sr[1];
          if (!(disableflags & DSBL_REFSAFE)) timeconst = fmaxf(timeconst, 2.f * dt);
          const float dmin = fminf(fmaxf(si[0], MINIMP), MAXIMP), dmax = fminf(fmaxf(si[1], MINIMP), MAXIMP);
          const float width = fmaxf(MINVAL, si[2]), mid = fminf(fmaxf(si[3], MINIMP), MAXIMP), power = fmaxf(1.f, si[4]);
          const float dmax_sq = dmax * dmax;
          const float k = sr[0] <= 0.f ? -sr[0] / fmaxf(MINVAL, dmax_sq)
                                       : 1.f / fmaxf(MINVAL, dmax_sq * timeconst * timeconst * dampratio * dampratio);
          rb = sr[1] <= 0.f ? -sr[1] / fmaxf(MINVAL, dmax) : 2.f / fmaxf(MINVAL, dmax * timeconst);
          const float imp_x = fabsf(rpos) / width;
          float imp;
          if (dmin == dmax || si[2] <= MINVAL) imp = 0.5f * (dmin + dmax);
          else if (imp_x <= 0.f) imp = dmin;
          else if (imp_x >= 1.f) imp = dmax;
          else if (power == 1.f) imp = dmin + imp_x * (dmax - dmin);
          else if (imp_x <= mid) imp = fminf(fmaxf(dmin + (1.f / powf(mid, power - 1.f)) * powf(imp_x, power) * (dmax - dmin), dmin), dmax);
          else imp = fminf(fmaxf(dmin + (1.f - (1.f / powf(1.f - mid, power - 1.f)) * powf(1.f - imp_x, power)) * (dmax - dmin), dmin), dmax);
          rD = 1.f / fmaxf(invw * (1.f - imp) / imp, MINVAL);
          rki = k * imp;
        }}
#endif
      }}
#if DSTG  // (the contacts' data through shared memory (sL, free until the factor): broadcast loads, not a shuffle each)
      const bool stg = __popc(fmask) <= DSTG_CAP;
      if (stg && first) {{
        float* q = sL + 32 * __popc(fmask & ((1u << lane) - 1u));
#pragma unroll
        for (int i = 0; i < 9; i++) q[i] = fr[i];
#pragma unroll
        for (int i = 0; i < 3; i++) {{
          q[9 + i] = o1[i];
          q[12 + i] = o2[i];
        }}
#pragma unroll
        for (int i = 0; i < 5; i++) q[15 + i] = mu[i];
        q[20] = __int_as_float(condim);
        q[21] = __int_as_float(b1);
        q[22] = __int_as_float(b2);
        q[23] = __int_as_float(id);
        q[24] = rD;
        q[25] = rki;
        q[26] = rb;
        q[27] = rpos;
        q[28] = rincl;
      }}
      __syncwarp();
      int slot = 0;
#endif
      while (fmask) {{
        const int s = __ffs(fmask) - 1;
        fmask &= fmask - 1;
        int cdim, B1, B2, cid;
        float O1[3], O2[3], F[9], MU[5], DV[3], DW[3], RD, RKI, RB, RPOS, RINCL;
#pragma unroll
        for (int i = 0; i < 3; i++) {{
          DV[i] = JQV ? __shfl_sync(FULL, dv[i], s) : 0.f;
          DW[i] = JQV ? __shfl_sync(FULL, dw[i], s) : 0.f;
        }}
#if DSTG
        if (stg) {{
          const float4* q4 = reinterpret_cast<const float4*>(sL + 32 * slot++);
          const float4 v0 = q4[0], v1 = q4[1], v2 = q4[2], v3 = q4[3], v4 = q4[4], v5 = q4[5], v6 = q4[6], v7 = q4[7];
          F[0] = v0.x; F[1] = v0.y; F[2] = v0.z; F[3] = v0.w; F[4] = v1.x; F[5] = v1.y; F[6] = v1.z; F[7] = v1.w;
          F[8] = v2.x; O1[0] = v2.y; O1[1] = v2.z; O1[2] = v2.w; O2[0] = v3.x; O2[1] = v3.y; O2[2] = v3.z;
          MU[0] = v3.w; MU[1] = v4.x; MU[2] = v4.y; MU[3] = v4.z; MU[4] = v4.w;
          cdim = __float_as_int(v5.x); B1 = __float_as_int(v5.y); B2 = __float_as_int(v5.z); cid = __float_as_int(v5.w);
          RD = v6.x; RKI = v6.y; RB = v6.z; RPOS = v6.w; RINCL = v7.x;
        }} else
#endif
        {{
          cdim = __shfl_sync(FULL, condim, s);
          B1 = __shfl_sync(FULL, b1, s);
          B2 = __shfl_sync(FULL, b2, s);
#pragma unroll
          for (int i = 0; i < 3; i++) {{
            O1[i] = __shfl_sync(FULL, o1[i], s);
            O2[i] = __shfl_sync(FULL, o2[i], s);
          }}
#pragma unroll
          for (int i = 0; i < 9; i++) F[i] = __shfl_sync(FULL, fr[i], s);
#pragma unroll
          for (int i = 0; i < 5; i++) MU[i] = __shfl_sync(FULL, mu[i], s);
          cid = __shfl_sync(FULL, id, s);
          RD = __shfl_sync(FULL, rD, s);
          RKI = __shfl_sync(FULL, rki, s);
          RB = __shfl_sync(FULL, rb, s);
          RPOS = __shfl_sync(FULL, rpos, s);
          RINCL = __shfl_sync(FULL, rincl, s);
        }}
        const bool a1 = sb0 <= B1 && B1 <= sb1, a2 = sb0 <= B2 && B2 <= sb1;
        float jp[3], jr[3];
        {{
          // (cdof: angular, then linear; jacp = linear + angular x offset)
          const float p1x = cd[3] + cd[1] * O1[2] - cd[2] * O1[1], p1y = cd[4] + cd[2] * O1[0] - cd[0] * O1[2];
          const float p1z = cd[5] + cd[0] * O1[1] - cd[1] * O1[0];
          const float p2x = cd[3] + cd[1] * O2[2] - cd[2] * O2[1], p2y = cd[4] + cd[2] * O2[0] - cd[0] * O2[2];
          const float p2z = cd[5] + cd[0] * O2[1] - cd[1] * O2[0];
          jp[0] = (a2 ? p2x : 0.f) - (a1 ? p1x : 0.f);
          jp[1] = (a2 ? p2y : 0.f) - (a1 ? p1y : 0.f);
          jp[2] = (a2 ? p2z : 0.f) - (a1 ? p1z : 0.f);
#pragma unroll
          for (int i = 0; i < 3; i++) jr[i] = (a2 ? cd[i] : 0.f) - (a1 ? cd[i] : 0.f);
        }}
        const int efc0 = c0 + s;
        const int nrow = ELLIPTIC ? cdim : (cdim == 1 ? 1 : 2 * (cdim - 1));
#if FRM && !JQV && FRS && NMAXCONDIM <= 3 && !ELLIPTIC  // (FRM's frame sums, J qvel and J qacc, by one reduce-scatter)
        float g[3];
#pragma unroll
        for (int k = 0; k < 3; k++) g[k] = jp[0] * F[3 * k] + jp[1] * F[3 * k + 1] + jp[2] * F[3 * k + 2];
        float myjq = 0.f, myja = 0.f;
        if (dj) {{
          float x[8] = {{g[0] * qv, g[1] * qv, g[2] * qv, 0.f, g[0] * qa, g[1] * qa, g[2] * qa, 0.f}};
#pragma unroll
          for (int j = 0; j < 4; j++) {{
            const bool up = lane & 16;
            const float send = up ? x[j] : x[j + 4];
            x[j] = (up ? x[j + 4] : x[j]) + __shfl_xor_sync(FULL, send, 16);
          }}
#pragma unroll
          for (int j = 0; j < 2; j++) {{
            const bool up = lane & 8;
            const float send = up ? x[j] : x[j + 2];
            x[j] = (up ? x[j + 2] : x[j]) + __shfl_xor_sync(FULL, send, 8);
          }}
          {{
            const bool up = lane & 4;
            const float send = up ? x[0] : x[1];
            x[0] = (up ? x[1] : x[0]) + __shfl_xor_sync(FULL, send, 4);
          }}
          x[0] += __shfl_xor_sync(FULL, x[0], 2);
          x[0] += __shfl_xor_sync(FULL, x[0], 1);
          // (sum v on the lanes whose bits 16, 8, 4 are v's bits 4, 2, 1); a row lane takes its row's
          const int d2 = cdim > 1 ? min(lane / 2 + 1, 2) : 0;
          const float sg = cdim > 1 ? MU[d2 - 1] * (1.f - 2.f * (float)(lane & 1)) : 0.f;
          auto own = [](int v) {{ return 16 * ((v >> 2) & 1) + 8 * ((v >> 1) & 1) + 4 * (v & 1); }};
          const float q0 = __shfl_sync(FULL, x[0], 0), qd = __shfl_sync(FULL, x[0], own(d2));
          myjq = q0 + sg * qd;
#if DJACI
          const float a0 = __shfl_sync(FULL, x[0], own(4)), ad = __shfl_sync(FULL, x[0], own(4 + d2));
          myja = a0 + sg * ad;
#endif
        }}
        for (int dimid = 0; dimid < (dj ? nrow : 0); dimid++) {{
          const int efcid = efc0 + dimid;
          if (efcid >= end) break;
          float J = g[0];
          if (NMAXCONDIM > 1 && cdim > 1) {{
            const int d2 = dimid / 2 + 1;
            J += MU[d2 - 1] * (1.f - 2.f * (float)(dimid & 1)) * (d2 == 1 ? g[1] : g[2]);
          }}
          if (lane < stride) Jw[(size_t)(efcid - rowadr) * stride + lane] = J;
#if !ROWSF
          if (lane == dimid) AT(float, efc_Jqvel, w, efcid) = myjq;
#endif
        }}
#elif FRM && !JQV  // (the contact's frame rows once: a pyramid row is g0 +- mu gd, its J qvel from the frames' sums)
        float g[NMAXCONDIM], qg[NMAXCONDIM], ag[NMAXCONDIM];
#pragma unroll
        for (int k = 0; k < NMAXCONDIM; k++) {{
          const float* v = k < 3 ? jp : jr;
          const int fi = 3 * (k < 3 ? k : k - 3);
          g[k] = v[0] * F[fi] + v[1] * F[fi + 1] + v[2] * F[fi + 2];
          qg[k] = dj && k < cdim ? wsum(g[k] * qv) : 0.f;
#if DJACI
          ag[k] = dj && k < cdim ? wsum(g[k] * qa) : 0.f;
#endif
        }}
        auto pick = [&](const float* x, int i) {{
          float y = x[0];
#pragma unroll
          for (int k = 1; k < NMAXCONDIM; k++) y = i == k ? x[k] : y;
          return y;
        }};
        float myjq = 0.f, myja = 0.f;
        for (int dimid = 0; dimid < (dj ? nrow : 0); dimid++) {{
          const int efcid = efc0 + dimid;
          if (efcid >= end) break;
#if ELLIPTIC
          const float J = pick(g, dimid), jq = pick(qg, dimid), ja = pick(ag, dimid);
#else
          float J = g[0], jq = qg[0], ja = ag[0];
          if (NMAXCONDIM > 1 && cdim > 1) {{
            const int d2 = dimid / 2 + 1;
            const float sg = MU[d2 - 1] * (1.f - 2.f * (float)(dimid & 1));
            J += sg * pick(g, d2);
            jq += sg * pick(qg, d2);
            ja += sg * pick(ag, d2);
          }}
#endif
          if (lane < stride) Jw[(size_t)(efcid - rowadr) * stride + lane] = J;
#if ROWSF
          if (lane == dimid) {{
            myjq = jq;
            myja = ja;
          }}
#else
          if (lane == 0) AT(float, efc_Jqvel, w, efcid) = jq;
#endif
        }}
#else
        float myjq = 0.f;
        for (int dimid = 0; dimid < (dj ? nrow : 0); dimid++) {{
          const int efcid = efc0 + dimid;
          if (efcid >= end) break;
          float J;
#if ELLIPTIC
          if (NMAXCONDIM <= 3 || dimid < 3) J = jp[0] * F[3 * dimid] + jp[1] * F[3 * dimid + 1] + jp[2] * F[3 * dimid + 2];
          else J = jr[0] * F[3 * (dimid - 3)] + jr[1] * F[3 * (dimid - 3) + 1] + jr[2] * F[3 * (dimid - 3) + 2];
#else
          J = jp[0] * F[0] + jp[1] * F[1] + jp[2] * F[2];
          if (NMAXCONDIM > 1 && cdim > 1) {{
            const int d2 = dimid / 2 + 1;
            const float sg = MU[d2 - 1] * (1.f - 2.f * (float)(dimid & 1));
            const float* v = d2 <= 2 ? jp : jr;
            const int fi = d2 <= 2 ? 3 * d2 : 3 * (d2 - 3);
            J += sg * (v[0] * F[fi] + v[1] * F[fi + 1] + v[2] * F[fi + 2]);
          }}
#endif
          if (lane < stride) Jw[(size_t)(efcid - rowadr) * stride + lane] = J;
#if JQV
          float jq;
#if ELLIPTIC
          if (NMAXCONDIM <= 3 || dimid < 3) jq = DV[0] * F[3 * dimid] + DV[1] * F[3 * dimid + 1] + DV[2] * F[3 * dimid + 2];
          else jq = DW[0] * F[3 * (dimid - 3)] + DW[1] * F[3 * (dimid - 3) + 1] + DW[2] * F[3 * (dimid - 3) + 2];
#else
          jq = DV[0] * F[0] + DV[1] * F[1] + DV[2] * F[2];
          if (NMAXCONDIM > 1 && cdim > 1) {{
            const int d2 = dimid / 2 + 1;
            const float sg = MU[d2 - 1] * (1.f - 2.f * (float)(dimid & 1));
            const float* v = d2 <= 2 ? DV : DW;
            const int fi = d2 <= 2 ? 3 * d2 : 3 * (d2 - 3);
            jq += sg * (v[0] * F[fi] + v[1] * F[fi + 1] + v[2] * F[fi + 2]);
          }}
#endif
#else
          const float jq = wsum(J * qv);
#endif
#if ROWSF
          if (lane == dimid) myjq = jq;
#else
          if (lane == 0) AT(float, efc_Jqvel, w, efcid) = jq;
#endif
        }}
#endif
#if ROWSF  // (the contact's rows' scalars, a lane each: consecutive rows)
        if (lane < nrow && efc0 + lane < end) {{
          const int efcid = efc0 + lane;
          if (!dj) myjq = AT(float, efc_Jqvel, w, efcid);  // (sparse rows: _efc_contact_jac_sparse's)
          AT(float, efc_D, w, efcid) = RD;
          AT(float, efc_aref, w, efcid) = -RKI * RPOS - RB * myjq;
#if DJACI && FRM && !JQV
          if (dj && efcid - rowadr < 32 * RT) {{
            sRj[efcid - rowadr] = myja + RKI * RPOS + RB * myjq;
            atomicOr(&sRm[(efcid - rowadr) >> 5], 1u << ((efcid - rowadr) & 31));
          }}
#endif
          AT(int, efc_type, w, efcid) = cdim == 1 ? T_FL : T_PYR;
          AT(int, efc_idout, w, efcid) = cid;
          AT(float, efc_frictionloss, w, efcid) = 0.f;
#if !LEANR
          AT(float, efc_Jqvel, w, efcid) = myjq;
          AT(float, efc_vel, w, efcid) = myjq;
          AT(float, efc_pos, w, efcid) = RPOS + RINCL;
          AT(float, efc_margin, w, efcid) = RINCL;
#endif
        }}
#endif
      }}
#if DSTG
      __syncwarp();  // (the next chunk restages)
#endif
      // rows of contacts rejected at njmax: zero
      unsigned zm = dj ? zmask : 0u;
      while (zm) {{
        const int s = __ffs(zm) - 1;
        zm &= zm - 1;
        if (lane < stride) Jw[(size_t)(c0 + s - rowadr) * stride + lane] = 0.f;
      }}
    }}
  }}
}}
"""


def _jac_defines(elliptic: bool, nmaxcondim: int, rowsf: bool, leanr: bool, jqv: bool, skipt: int = 0) -> str:
  return (
    f"#define JQV {int(jqv)}\n#define FRM {int(_FRM)}\n#define FRS {int(_FRS)}\n#define ELLIPTIC {int(elliptic)}\n#define NMAXCONDIM {nmaxcondim}\n#define ROWSF {int(rowsf)}\n"
    f"#define LEANR {int(leanr)}\n#define SKIPT {skipt}\n"
    f"#define MINIMP {float(types.MJ_MINIMP)!r}f\n#define MAXIMP {float(types.MJ_MAXIMP)!r}f\n"
    f"#define DSBL_REFSAFE {int(types.DisableBit.REFSAFE)}\n#define T_FL {int(types.ConstraintType.CONTACT_FRICTIONLESS)}\n"
    f"#define T_PYR {int(types.ConstraintType.CONTACT_PYRAMIDAL)}\n"
    f"#define ROW_CLASSES {island.ROW_CLASSES}\n#define ROW_CONTACT {island.ROW_CONTACT}\n#define ROW_OTHER {island.ROW_OTHER}\n"
  )


def _contact_jac_group(
  elliptic: bool, nmaxcondim: int, rowsf: bool = False, leanr: bool = False, jqv: bool = False, skipt: int = 0
):
  return _contact_jac_group_k(elliptic, nmaxcondim, rowsf, leanr, jqv, skipt)


@cache_kernel
def _contact_jac_group_k(elliptic: bool, nmaxcondim: int, rowsf: bool, leanr: bool, jqv: bool, skipt: int):
  src = (
    f"#define MINVAL {float(types.MJ_MINVAL)!r}f\n"
    + _jac_defines(elliptic, nmaxcondim, rowsf, leanr, jqv, skipt)
    + _JACG_SRC.format(DALIGN=island.DENSE_ALIGN)
  )

  @wp.func_native(src)
  def jac(
    gwarp: int,
    nwarp: int,
    nworld: int,
    ntree: int,
    body_rootid: wp.array[int],
    geom_bodyid: wp.array[int],
    dof_bodyid: wp.array[int],
    body_subtree_last: wp.array[int],
    qvel: wp.array2d[float],
    subtree_com: wp.array2d[wp.vec3],
    cdof: wp.array2d[wp.spatial_vector],
    efc_id: wp.array2d[int],
    island_nefc: wp.array2d[int],
    island_iefcadr: wp.array2d[int],
    map_idof2dof: wp.array2d[int],
    njmax: int,
    contact_dim: wp.array[int],
    contact_geom: wp.array[wp.vec2i],
    contact_pos: wp.array[wp.vec3],
    contact_frame: wp.array[wp.mat33],
    contact_friction: wp.array[types.vec5],
    island_rowadr: wp.array2d[int],
    group_dense: wp.array2d[wp.vec4i],
    group_idofadr: wp.array2d[int],
    group_nv: wp.array2d[int],
    group_island0: wp.array2d[int],
    group_nisland: wp.array2d[int],
    ngroup: wp.array[int],
    group_asleep: wp.array2d[bool],
    listed: wp.array[int],
    efc_J: wp.array3d[float],
    efc_Jqvel: wp.array2d[float],
    opt_timestep: wp.array[float],
    opt_impratio_invsqrt: wp.array[float],
    disableflags: int,
    body_invweight0: wp.array2d[wp.vec2],
    contact_dist: wp.array[float],
    contact_includemargin: wp.array[float],
    contact_solref: wp.array[wp.vec2],
    contact_solimp: wp.array[types.vec5],
    efc_D: wp.array2d[float],
    efc_aref: wp.array2d[float],
    efc_type: wp.array2d[int],
    efc_idout: wp.array2d[int],
    efc_frictionloss: wp.array2d[float],
    efc_vel: wp.array2d[float],
    efc_pos: wp.array2d[float],
    efc_margin: wp.array2d[float],
    cvel: wp.array2d[wp.spatial_vector],
  ): ...

  @wp.kernel(module="unique", enable_backward=False, module_options={"fast_math": True})
  def kernel(
    nworld: int,
    ntree: int,
    nblock: int,
    body_rootid: wp.array[int],
    geom_bodyid: wp.array[int],
    dof_bodyid: wp.array[int],
    body_subtree_last: wp.array[int],
    qvel: wp.array2d[float],
    subtree_com: wp.array2d[wp.vec3],
    cdof: wp.array2d[wp.spatial_vector],
    efc_id: wp.array2d[int],
    island_nefc: wp.array2d[int],
    island_iefcadr: wp.array2d[int],
    map_idof2dof: wp.array2d[int],
    njmax: int,
    contact_dim: wp.array[int],
    contact_geom: wp.array[wp.vec2i],
    contact_pos: wp.array[wp.vec3],
    contact_frame: wp.array[wp.mat33],
    contact_friction: wp.array[types.vec5],
    island_rowadr: wp.array2d[int],
    group_dense: wp.array2d[wp.vec4i],
    group_idofadr: wp.array2d[int],
    group_nv: wp.array2d[int],
    group_island0: wp.array2d[int],
    group_nisland: wp.array2d[int],
    ngroup: wp.array[int],
    group_asleep: wp.array2d[bool],
    listed: wp.array[int],
    efc_J: wp.array3d[float],
    efc_Jqvel: wp.array2d[float],
    opt_timestep: wp.array[float],
    opt_impratio_invsqrt: wp.array[float],
    disableflags: int,
    body_invweight0: wp.array2d[wp.vec2],
    contact_dist: wp.array[float],
    contact_includemargin: wp.array[float],
    contact_solref: wp.array[wp.vec2],
    contact_solimp: wp.array[types.vec5],
    efc_D: wp.array2d[float],
    efc_aref: wp.array2d[float],
    efc_type: wp.array2d[int],
    efc_idout: wp.array2d[int],
    efc_frictionloss: wp.array2d[float],
    efc_vel: wp.array2d[float],
    efc_pos: wp.array2d[float],
    efc_margin: wp.array2d[float],
    cvel: wp.array2d[wp.spatial_vector],
  ):
    blk, lane = wp.tid()
    jac(
      blk * 4 + lane // 32,
      nblock * 4,
      nworld,
      ntree,
      body_rootid,
      geom_bodyid,
      dof_bodyid,
      body_subtree_last,
      qvel,
      subtree_com,
      cdof,
      efc_id,
      island_nefc,
      island_iefcadr,
      map_idof2dof,
      njmax,
      contact_dim,
      contact_geom,
      contact_pos,
      contact_frame,
      contact_friction,
      island_rowadr,
      group_dense,
      group_idofadr,
      group_nv,
      group_island0,
      group_nisland,
      ngroup,
      group_asleep,
      listed,
      efc_J,
      efc_Jqvel,
      opt_timestep,
      opt_impratio_invsqrt,
      disableflags,
      body_invweight0,
      contact_dist,
      contact_includemargin,
      contact_solref,
      contact_solimp,
      efc_D,
      efc_aref,
      efc_type,
      efc_idout,
      efc_frictionloss,
      efc_vel,
      efc_pos,
      efc_margin,
      cvel,
    )

  return kernel


def rows_fused(m: types.Model) -> bool:
  """Whether contact_jac_group writes the contact rows' impedance (no _efc_contact_update)."""
  return _ROWSF and m.opt.cone == types.ConeType.PYRAMIDAL and not m.flg_adhesion


def contact_jac_group(m: types.Model, d: types.Data, g: types.IslandGroups, island_rowadr: wp.array, leanr: bool = False):
  """contact_jac a warp per group: its contacts loaded by its lanes at once, rows by contact."""
  rowsf = rows_fused(m)
  d._isl_leanr = leanr  # (solve_direct's rows, DJAC: the same outputs)
  # (lean forward: the solve follows and writes these rows; make_constraint alone leaves them)
  skipt = direct_cap(m, d) if (leanr and djac_ok(m, d)) else 0
  d._isl_djac = skipt > 0
  flat = d.nworld * m.ntree
  nblock = max(1, min((flat + 3) // 4, d.qacc.device.sm_count * 16))
  wp.launch_tiled(
    _contact_jac_group(
      m.opt.cone == types.ConeType.ELLIPTIC,
      int(m.nmaxcondim),
      rowsf,
      leanr,
      _JQV and bool(getattr(d, "_cvel_ok", False)),
      skipt,
    ),
    dim=nblock,
    inputs=[
      d.nworld,
      m.ntree,
      nblock,
      m._geom_rootid,
      m.geom_bodyid,
      m.dof_bodyid,
      m._body_subtree_last,
      d.qvel,
      d.subtree_com,
      d.cdof,
      d.efc.id,
      d.island_nefc,
      d.island_iefcadr,
      d.map_idof2dof,
      d.njmax,
      d.contact.dim,
      d.contact.geom,
      d.contact.pos,
      d.contact.frame,
      d.contact.friction,
      island_rowadr,
      g.group_dense,
      g.group_idofadr,
      g.group_nv,
      g.group_island0,
      g.group_nisland,
      g.ngroup,
      g.group_asleep,
      island.listed_flag(d),
    ],
    outputs=[
      d.efc.J,
      d.efc.Jqvel,
      m.opt.timestep,
      m.opt.impratio_invsqrt,
      int(m.opt.disableflags),
      m.body_invweight0,
      d.contact.dist,
      d.contact.includemargin,
      d.contact.solref,
      d.contact.solimp,
      d.efc.D,
      d.efc.aref,
      d.efc.type,
      d.efc.id,
      d.efc.frictionloss,
      d.efc.vel,
      d.efc.pos,
      d.efc.margin,
      d.cvel,
    ],
    block_dim=128,
  )
