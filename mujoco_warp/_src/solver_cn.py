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
"""Experiment: solver_c's per-world Newton solve as native CUDA (MJW_C_NATIVE=1).

Same rows, records, fallback and launch as solver_c; the kernel body is one func_native function so
that the register allocation follows the source (NablaEngine's k_post fits 168 registers). The
factorization is left-looking in shared memory (few registers) instead of the broadcast variant.
"""

import os

import warp as wp

from mujoco_warp._src import types
from mujoco_warp._src.warp_util import cache_kernel

# experiment: the cost change inside the line search, as main (L40S mjlab G1 +1.8%, Blackwell neutral)
_LSF = os.environ.get("MJW_CN_LSF", "0") == "1"
# experiment: MuJoCo C's warm-start convergence check (L40S +0.5%, Blackwell -0.3%; few worlds start converged)
_CERT = os.environ.get("MJW_CN_CERT", "0") == "1"
_OVF = os.environ.get("MJW_CN_OVF", "1") == "1"  # (iteration overflow flags; 0: compiled out, experiment)
# the solve's register cap (0: none; -1: _maxreg; Warp 1.20's 129, 2-3% slower on sm_89 and sm_120)
_MAXREG = int(os.environ.get("MJW_CN_MAXREG", "-1"))
_WIDE_NV = 40


def _maxreg(nv: int) -> int:
  """Past 40 dofs the spills cost more than the worlds per SM fewer registers give.

  L40S, 168 vs 128 registers: two_humanoids -6%, g1_with_hands -5%, Newton g1 -2%; t1 (29 dofs) +8%.
  """
  if _MAXREG >= 0:
    return _MAXREG
  return 168 if nv > _WIDE_NV else 128


# M (packed) per world in global memory (L1 / L2) rather than shared: more worlds per SM
_MGLOBAL = os.environ.get("MJW_CN_MGLOBAL") == "1"
_DUMMYW = os.environ.get("MJW_CN_DUMMYW") == "1"


_DOFS = os.environ.get("MJW_CN_DOFS", "1") == "1"  # experiment: dof bytes per slot, written by the solve's init


def _HK_OF(m):
  from mujoco_warp._src import constraint  # noqa: PLC0415

  return constraint._CONTACT_K[id(m.body_tree)][0]


def _dofl():
  from mujoco_warp._src import constraint  # noqa: PLC0415
  from mujoco_warp._src import contact_cn  # noqa: PLC0415

  return constraint._DOFL and contact_cn._JU


_WEXT = float(os.environ.get("MJW_CN_WEXT", "0"))  # experiment: warmstart qacc + b (qacc - previous qacc)
# the support pair table: 0 shared memory, 1 constant memory (divergent reads: slow), 2 per-lane registers
_CPAIR = int(os.environ.get("MJW_CN_CPAIR", "0"))
# the assembly's pairs in sets of 3 sharing a column b (NablaEngine's layout): G_b once per set, J rows staged only
_HSET = os.environ.get("MJW_CN_HSET", "1") == "1"
# with _HSET and hk <= 32: the member's J entries by shuffle from the lanes that loaded them (no staging, no syncs)
# per-world values made provably warp-uniform by votes (no divergence checks around the shuffles they guard)
_UNI = os.environ.get("MJW_CN_UNI") == "1"  # (measured +1%: off)
_PREFETCH = os.environ.get("MJW_CN_PREFETCH", "1") == "1"  # the assembly loads the next member's J ahead
_INITOPT = int(os.environ.get("MJW_CN_INITOPT", "0"))  # bits: 1 matvec accumulators, 2 M gather unroll, 4 row loads
_UNROLL = int(os.environ.get("MJW_CN_UNROLL", "4"))  # unroll of the J loads in rows_jv and the J'f gather
_HSHFL = os.environ.get("MJW_CN_HSHFL", "1") == "1"
_LS_MAX = 40

_SRC = r"""
#define PROF {PROF}
#define PROF2 {PROF2}
#if PROF && PROF2
// only the factorization's start and end (least perturbation of the production code)
#define MARK(ph) do {{ if ((ph) == 2 || (ph) == 3) {{ __syncwarp(); long long _t = clock64(); if ((ph) == 3 && lane == 0) prof_out.data[(size_t)w * prof_out.shape[1] + 3] += _t - t0; t0 = _t; }} }} while (0)
#elif PROF
#define MARK(ph) do {{ __syncwarp(); long long _t = clock64(); if (lane == 0) prof_out.data[(size_t)w * prof_out.shape[1] + (ph)] += _t - t0; t0 = _t; }} while (0)
#else
#define MARK(ph) do {{}} while (0)
#endif
// assembly sub-phases (copy, single-entry rows, contact coefficients, groups): their own clock, not t0
#if PROF && !PROF2
#define SUBMARK(ph) do {{ __syncwarp(); long long _t = clock64(); if (lane == 0) prof_out.data[(size_t)w * prof_out.shape[1] + (ph)] += _t - ts; ts = _t; }} while (0)
#else
#define SUBMARK(ph) do {{}} while (0)
#endif
#define MGLOBAL {MGLOBAL}
#define HSET {HSET}
#define NSET {NSET}
#define HSLOT {HSLOT}
#define HSHFL {HSHFL}
#define UNROLL {UNROLL}
#define INITOPT {INITOPT}
#define PREFETCH {PREFETCH}
#if {UNI}
#define UNI(c) __all_sync(FULL, (c))
#define UNI_INT(x, bits) uni_int((x), (bits))
#else
#define UNI(c) (c)
#define UNI_INT(x, bits) (x)
#endif
#define CPAIR {CPAIR}
#define NV {NV}
#define NH {NH}
#define NT {NT}
#define NT1 {NT1}
#define NTB1 {NTB1}
#define TROW {TROW}
#define HV {HV}
#define HS {HS}
#define NTRI {NTRI}
#define NR {NR}
#define RT {RT}
#define SPAD {SPAD}
#define GJALIAS {GJALIAS}
#define JVG {JVG}
#define MV2 {MV2}
#define JTF2 {JTF2}
#define JTF3 {JTF3}
#define WEXT {WEXT}
#define WEXTB {WEXTB}f
#define JTF4 {JTF4}
#define DOFL {DOFL}
#define DOFR {DOFR}
#define DOFS {DOFS}
#define PW {PW}
#define QJ0 {QJ0}
#define GUNC {GUNC}
#define JVU {JVU}
#define PREF {PREF}
#define MBACK {MBACK}
#define FSHFL {FSHFL}
#define FSHRINK {FSHRINK}
#define FSEG {FSEG}
#define TBLK {TBLK}
#define BROLL {BROLL}
#define BPF {BPF}
#define CAPU {CAPU}
#define MUNR {MUNR}
#define SDD {SDD}
#define PREFB {PREFB}
#define GALIAS {GALIAS}
#define FLRK {FLRK}
#define QSR {QSR}
#define MV3 {MV3}
#define ROT {ROT}
#define DUMMYW {DUMMYW}
#define LSC {LSC}
#define ELL {ELL}
#define DIR {DIR}  // (records of rows as they are (solver_ce), and without ELL pyramids: frictions z >= 0)
#if DIR
#define PYR(m) (!ELL && (m).z >= 0.f)
#else
#define PYR(m) true
#endif
#define S_CONE {S_CONE}
#define CONVX {CONVX}
#define PWARP {PWARP}
#define NRS {NRS}
#define PW_STRIDE {PW_STRIDE}
#define NVH (NV < 32 ? NV : 32)
// (lanes past the head (y unchanged above the block) and the block's own lanes (set) need no L row)
#if TBLK
#define BWDSOLVE(Y, NB) \
  _Pragma("unroll 1") for (int kt = (NB) - 1; kt >= 0; kt -= 4) {{ \
    float yq[4], ib[4], lq[4]; \
    _Pragma("unroll") for (int q = 0; q < 4; q++) {{ \
      yq[q] = __shfl_sync(FULL, Y, (kt - q) & 31); \
      ib[q] = kt - q >= 0 ? __shfl_sync(FULL, id0, (kt - q) & 31) : 0.f; \
      lq[q] = (lane < kt - 3 && kt - q >= 0) ? sL[TRI(kt - q, lane)] : 0.f; \
    }} \
    const float a10 = kt >= 1 ? sL[TRI(kt, kt - 1)] : 0.f; \
    const float a20 = kt >= 2 ? sL[TRI(kt, kt - 2)] : 0.f, a21 = kt >= 2 ? sL[TRI(kt - 1, kt - 2)] : 0.f; \
    const float a30 = kt >= 3 ? sL[TRI(kt, kt - 3)] : 0.f, a31 = kt >= 3 ? sL[TRI(kt - 1, kt - 3)] : 0.f; \
    const float a32 = kt >= 3 ? sL[TRI(kt - 2, kt - 3)] : 0.f; \
    const float x0 = yq[0] * ib[0]; \
    const float x1 = (yq[1] - a10 * x0) * ib[1]; \
    const float x2 = (yq[2] - a20 * x0 - a21 * x1) * ib[2]; \
    const float x3 = (yq[3] - a30 * x0 - a31 * x1 - a32 * x2) * ib[3]; \
    const int ql = kt - lane; \
    const float xs = ql == 0 ? x0 : (ql == 1 ? x1 : (ql == 2 ? x2 : x3)); \
    if (ql >= 0 && ql < 4) Y = xs; \
    else if (ql >= 4) Y -= lq[0] * x0 + lq[1] * x1 + lq[2] * x2 + lq[3] * x3; \
  }}
#endif
#define RSQ {RSQ}
#if RSQ  // (MJW_CN_RSQ: the factorizations' pivots and the line search's Newton steps by the approximate MUFU forms)
#define RSQ_(x) rsqrtf(x)
#define RCP_(x) __frcp_rn(x)
#define FDIV_(a, b) __fdividef(a, b)
#else
#define RSQ_(x) (1.f / sqrtf(x))
#define RCP_(x) (1.f / (x))
#define FDIV_(a, b) ((a) / (b))
#endif
#define FPAIR {FPAIR}
#define HSETG {HSETG}
#define XINV {XINV}  // experiment (MJW_CN_XINV): an explicit inverse instead of the Cholesky factor
#define XCW 36
#if XINV
static_assert(NV > 32 && NV <= XCW, "XINV: 32 < nv <= 36");
#endif
#define JV4 {JV4}
#define JVL {JVL}
#define STALE {STALE}
#define SPARSEM {SPARSEM}
#define SPMVU {SPMVU}
#define LEANOUT {LEANOUT}
#define NMS {NMS}
#define CAP {CAP}  // experiment (MJW_CN_CAP): directions for up to KCAP rows changed since the factorization
#define KCAP {KCAP}
#define CAPDISP {CAPDISP}
#define CAPMIN 1.0e-7f
#if XINV
static_assert(!CAP || KCAP * XCW <= 128, "XINV: the capacitance vectors in sbx");
#endif
#if CAP
static_assert(KCAP * KCAP + KCAP <= 72, "capacitance scratch");
#endif
#define UPD {UPD}  // experiment (MJW_CN_UPD): rank-1 factor updates for up to KUPD changed quadratic rows
#define KUPD {KUPD}
#define UPD_EPS {UPD_EPS}f
#define HK {HK}
#define NPAIR {NPAIR}
#define HPAIRS {HPAIRS}
#define NJ {NJ}
#define NJBITS {NJBITS}
#define HJW {HJW}
#define LS_MAX {LS_MAX}
#define OVF_IT {OVF_IT}
#define LSF {LSF}
#define CERT {CERT}
#define NOISE_EPS 9.5367432e-7f  // (solver._ALPHA_NOISE_EPS: 8 float32 eps)
#define OVF_LS {OVF_LS}
#define WARMSTART {WARMSTART}
#define RUN_QS {RUN_QS}
#define MINVAL {MINVAL}f
#define S_QUAD {S_QUAD}
#define S_SAT {S_SAT}
#define S_LNEG {S_LNEG}
#define S_LPOS {S_LPOS}
#define V_QACC 0
#define V_MA (NV)
#if GALIAS  // (MJW_CN_GALIAS: J'f, the gradient and M p share a slot: J'f dies into the gradient, the
            // gradient's last read (the decrement) precedes M p)
#define V_P (2 * NV)
#define V_GRAD (3 * NV)
#define V_MP (3 * NV)
#define V_JTF (3 * NV)
#define NVSLOT 4
#else
#define V_GRAD (2 * NV)  // (qfrc_smooth from global)
#define V_P (3 * NV)
#define V_MP (4 * NV)
#define V_JTF (4 * NV)
#define NVSLOT 5
#endif
#define FULL 0xffffffffu
#if CPAIR == 1
#define sPair cPair
#endif
#define TRI(i, j) ((i) * ((i) + 1) / 2 + (j))
#define ROW(T, a, i) ((T*)((char*)(a).data + (size_t)(i) * (a).strides[0]))
#define AT(T, a, i, j) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1]))
#define AT1(T, a, i) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0]))
#define CROWS {CROWS}
#define TAIL {TAIL}
#define WARMOUT {WARMOUT}
#define VEC4 {VEC4}
#define MSCAT {MSCAT}
#define TACT {TACT}
#define TDAMP {TDAMP}
#define TEPRE {TEPRE}
#define J_BALL {J_BALL}
#define J_FREE {J_FREE}
#define TRN_JOINT {TRN_JOINT}
#define TRN_JOINTINPARENT {TRN_JOINTINPARENT}
#define MINIMP {MINIMP}f
#define MAXIMP {MAXIMP}f
#define DSBL_REFSAFE {DSBL_REFSAFE}
#define CT_PYRAMIDAL {CT_PYRAMIDAL}
#define CT_FRICTIONLESS {CT_FRICTIONLESS}

#if PWARP  // (MJW_CN_PWARP: PWARP warps per block, each its own world, from a queue; per-warp slices of dynamic shared
           // memory: one 1 KB block reservation per PWARP worlds instead of per world)
static_assert(GJALIAS && !MGLOBAL && !SPARSEM && !SPAD && !JTF4 && !(CPAIR == 0 && !HSET), "PWARP: the default layout");
#define A16(x) (((x) + 15) / 16 * 16)
#define PO_L A16(4 * NTRI)
#define PO_V (PO_L + A16(4 * NTRI))
#define PO_JAR (PO_V + A16(4 * NVSLOT * NV))
#define PO_JV (PO_JAR + A16(4 * NRS))
#define PO_D (PO_JV + A16(4 * NRS))
#define PO_MAP (PO_D + (SDD ? A16(4 * NRS) : 0))
#define PO_ZP (PO_MAP + A16(NR))
#define PO_GD (PO_ZP + A16(((NR + 63) / 64) * 32))
#define PO_END (PO_GD + A16(HK))
static_assert(PO_END <= PW_STRIDE, "PW_STRIDE");
extern __shared__ __align__(16) unsigned char pw_dsm[];
unsigned char* const pw_b = pw_dsm + (threadIdx.x >> 5) * PW_STRIDE;
float* const sM = (float*)pw_b;
float* const sL = (float*)(pw_b + PO_L);
float* const sV = (float*)(pw_b + PO_V);
float* const sJar = (float*)(pw_b + PO_JAR);
float* const sJv = (float*)(pw_b + PO_JV);
#if SDD
float* const sDd = (float*)(pw_b + PO_D);
#endif
signed char* const sMap = (signed char*)(pw_b + PO_MAP);
unsigned char* const sZp = pw_b + PO_ZP;
unsigned char* const sGd = pw_b + PO_GD;
#define sGJ sJv
#define sbx sJv
#else
#if MGLOBAL
#define sM Mrow
#else
#if SPARSEM  // (M in its own sparse order: rows are ancestor chains, subtrees contiguous; io: m._msp)
__shared__ __align__(16) float sM[NMS];
#else
__shared__ __align__(16) float sM[NTRI];
#endif
#endif
__shared__ __align__(16) float sL[NTRI];
#if SPAD
volatile __shared__ float spad[SPAD];  // experiment (MJW_CN_SPAD): occupancy sensitivity
#endif
#if GJALIAS  // (the assembly's staging and the factorization's broadcast live in sJv: dead from the gradient to the
             // line search's J p, MJW_CN_GJALIAS)
__shared__ float sV[NVSLOT * NV], sJar[NRS];
__shared__ __align__(16) float sJv[NRS];
#else
__shared__ float sV[NVSLOT * NV], sJar[NRS], sJv[NRS];
#endif
// the assembly's staging (sGJ) and the factorization's column broadcast (sbx) never live together
#define NGJ ((HSET ? 3 : 6) * HK)
#if GJALIAS
#define sGJ sJv
#define sbx sJv
static_assert(!FPAIR || NR >= 128, "FPAIR: two double-buffered columns in sJv");
#else
__shared__ __align__(16) float sGJbx[(NGJ > 2 * (HS + 32)) ? (NGJ > 128 ? NGJ : 128) : (FPAIR ? 128 : 2 * (HS + 32))];
#define sGJ sGJbx
#define sbx sGJbx
#endif
// sMap: the contact slot (>= 0), or a single-entry row: -1 - dof (entry +1), -65 - dof (entry -1)
#if SDD  // (MJW_CN_SDD: the rows' D in shared memory: +512 B)
__shared__ float sDd[NRS];
#endif
__shared__ signed char sMap[NR];
// row states, two rows per byte (rows r, r + 32 of one lane: only the owner lane writes them)
__shared__ unsigned char sZp[((NR + 63) / 64) * 32];
__shared__ unsigned char sGd[HK];
#endif  // (PWARP)
#define ZIDX(r) (((r) & 31) + 32 * ((r) >> 6))
#define ZSH(r) (4 * (((r) >> 5) & 1))
#define ZGET(r) ((int)((sZp[ZIDX(r)] >> ZSH(r)) & 15) - 1)
#define ZSET(r, v) (sZp[ZIDX(r)] = (unsigned char)((sZp[ZIDX(r)] & ~(15 << ZSH(r))) | (((v) + 1) << ZSH(r))))
#if JTF4
__shared__ float sW[PW * 9];  // (JTF4: the patches' force and torques about each side's reference)
#endif
#define sDof(r) ((-1 - sMap[r]) & 63)
#define sCoef(r) (sMap[r] >= -64 ? 1.f : -1.f)
#if CPAIR == 0 && !HSET
__shared__ unsigned short sPair[NPAIR];
#endif


auto wsum = [](float v) {{
  v += __shfl_xor_sync(FULL, v, 16);
  v += __shfl_xor_sync(FULL, v, 8);
  v += __shfl_xor_sync(FULL, v, 4);
  v += __shfl_xor_sync(FULL, v, 2);
  v += __shfl_xor_sync(FULL, v, 1);
  return v;
}};
// (state, cost derivative, curvature) of a row at x (kind 0: equality, 1: friction, 2: inequality)
auto piece = [](float x, float D, float f, int kind, float& ds, float& dd) {{
  if (kind == 1) {{
    float rf = f / fmaxf(D, MINVAL);
    if (x <= -rf) {{ ds = -f; dd = 0.f; return S_LNEG; }}
    if (x >= rf) {{ ds = f; dd = 0.f; return S_LPOS; }}
  }} else if (kind == 2) {{
    if (x >= 0.f) {{ ds = 0.f; dd = 0.f; return S_SAT; }}
  }}
  ds = D * x; dd = D;
  return S_QUAD;
}};
// cost(x0 + dx) - cost(x0) without float32 cancellation (solver._eval_frictionloss_cost_diff, _eval_pt_direct_shifted)
auto dcost = [](float x0, float dx, float D, float f, int kind) {{
  const float x = x0 + dx;
  if (kind == 1) {{
    const float rf = f / fmaxf(D, MINVAL);
    const bool q0 = -rf < x0 && x0 < rf, q1 = -rf < x && x < rf;
    if (q0 && q1) return 0.5f * D * dx * (x + x0);
    if (x0 <= -rf && x <= -rf) return -f * dx;
    if (x0 >= rf && x >= rf) return f * dx;
    if (q0) {{
      const float gap = x >= rf ? rf - x0 : rf + x0;
      return (x >= rf ? f * dx : -f * dx) - 0.5f * D * gap * gap;
    }}
    if (q1) {{
      const float ax = fabsf(x);
      if (x * x0 >= 0.f) {{
        const float gap = rf - ax;
        return (x0 >= rf ? f * dx : -f * dx) + 0.5f * D * gap * gap;
      }}
      return -(f * (fabsf(x0) - rf) + 0.5f * D * (rf - ax) * (rf + ax));
    }}
    return (x >= rf ? f : -f) * (x + x0);
  }}
  if (x >= 0.f) return x0 < 0.f ? -0.5f * D * x0 * x0 : 0.f;
  return x0 < 0.f ? 0.5f * D * dx * (x + x0) : 0.5f * D * x * x;
}};
auto cost = [](float x, float D, float f, int kind) {{
  if (kind == 1) {{
    float rf = f / fmaxf(D, MINVAL);
    if (x <= -rf) return -f * x - 0.5f * rf * f;
    if (x >= rf) return f * x - 0.5f * rf * f;
  }} else if (kind == 2) {{
    if (x >= 0.f) return 0.f;
  }}
  return 0.5f * D * x * x;
}};

#if CPAIR == 1
static __constant__ unsigned short cPair[NPAIR] = {{{PAIRS}}};
#endif
#if DUMMYW  // (probe MJW_CN_DUMMYW: 64-thread blocks, the second warp idle: the occupancy a two-warp solve starts from)
if (threadIdx.x >= 32) return;
#endif
const int lane = threadIdx.x & 31;
long long t0 = clock64(), t_start = t0;
auto uni_int = [](int x, int bits) {{
  int u = 0;
  for (int b = 0; b < bits; b++) u |= (int)(__any_sync(FULL, (x >> b) & 1) != 0) << b;
  return u;
}};
#if PWARP
#define PW_EXIT continue
for (;;) {{
int pw_q = 0;
if (lane == 0) pw_q = atomicAdd(&pw_ctr.data[0], 1);
pw_q = __shfl_sync(FULL, pw_q, 0);
if (pw_q >= nefc_in.shape[0]) break;
#define wid pw_q
#else
#define PW_EXIT return
#endif
int w = wid;
if (order_in.data) w = order_in.data[wid];
#if SPAD
if (w < 0) spad[lane] = 0.f;  // (keeps the padding)
#endif
const int nefc = UNI_INT(min(nefc_in.data[w], NJ), NJBITS);
const int ne = UNI_INT(min(ne_in.data[w], NJ), NJBITS);
const int nf = UNI_INT(min(nf_in.data[w], NJ), NJBITS);
const int ncw = UNI_INT(min(hcount_in.data[w], 127), 7);
#if PREFB  // (solver_c: the worlds with more rows than NR are solved on a side stream)
if (nefc > NR || ncw > hncs) {{  // (solver_c._fb_mark's predicate)
  if (lane == 0) fallback_out.data[w] = 0;
  PW_EXIT;
}}
#endif
const float tol = opt_tolerance.data[w % opt_tolerance.shape[0]];
const float ls_tol = opt_ls_tolerance.data[w % opt_ls_tolerance.shape[0]];
const int lsmax = min(LS_MAX, max(1, opt_ls_iterations));
auto kind = [&](int r) {{ return r < ne ? 0 : (r < ne + nf ? 1 : 2); }};
// (MJW_CN_FLR: the frictionloss loaded for friction rows only)
#if FLRK
#define FLR(r, kr) ((kr) == 1 ? FL[r] : 0.f)
#else
#define FLR(r, kr) FL[r]
#endif

#if MGLOBAL
float* Mrow = ROW(float, Mg, w);
#endif
const float* QSM = ROW(const float, qfrc_smooth_in, w);
const float* Dg = ROW(const float, efc_D_in, w);
#if SDD
#pragma unroll 1
for (int r = lane; r < min(nefc, NRS); r += 32) sDd[r] = Dg[r];  // (rows past NRS: Dg)
__syncwarp();
#define DR(r) ((r) < NRS ? sDd[(r) < NRS ? (r) : 0] : Dg[r])
#else
#define DR(r) Dg[r]
#endif
#if NRS < NR  // (MJW_CN_NRS: rows past NRS, the rare heavy worlds', in global scratch: shared memory for NRS rows)
float* const gJv = ROW(float, rowx_io, w);
float* const gJar = gJv + (NR - NRS);
#define JVR(r) ((r) < NRS ? sJv[(r) < NRS ? (r) : 0] : gJv[(r) >= NRS ? (r) - NRS : 0])
#define JARR(r) ((r) < NRS ? sJar[(r) < NRS ? (r) : 0] : gJar[(r) >= NRS ? (r) - NRS : 0])
#define JVW(r, v) do {{ const int _r = (r); const float _v = (v); if (_r < NRS) sJv[_r] = _v; else gJv[_r - NRS] = _v; }} while (0)
#define JARW(r, v) do {{ const int _r = (r); const float _v = (v); if (_r < NRS) sJar[_r] = _v; else gJar[_r - NRS] = _v; }} while (0)
#else
#define JVR(r) sJv[r]
#define JARR(r) sJar[r]
#define JVW(r, v) (sJv[r] = (v))
#define JARW(r, v) (sJar[r] = (v))
#endif
const float* FL = ROW(const float, efc_frictionloss_in, w);
// the slot records (strided: constraint.contact_hand packs meta and mask)
#define META(c) AT(const float4, hmeta_in, w, c)
#define MASK(c) AT(const unsigned long long, hmask_in, w, c)
const float* HJ = ROW(const float, hJ_in, w);
// DOFS: the slot's dof bytes, the record's bytes 32..63 (meta and mask take the first 32)
#define DOFB(c) reinterpret_cast<const unsigned*>(reinterpret_cast<const unsigned char*>(&MASK(c)) + 16)
#if JTF2 || JTF4 || DOFL
const float* HGEO = ROW(const float, hgeo_in, w);
#endif
#if QJ0
const float* HJQ = ROW(const float, hjq_in, w);
#endif
// PREF: the contact records' lines prefetched into L1 ahead of a pass over them (issued, then other work)
auto prefetch_records = [&]() {{
#if PREF > 0
  const int nl = (ncw * 3 * HK * 4 + 127) / 128;
  for (int l = lane; l < nl; l += 32) asm volatile("prefetch.global.L1 [%0];" ::"l"(HJ + 32 * l));
  if (lane < (ncw * 16 + 127) / 128) asm volatile("prefetch.global.L1 [%0];" ::"l"((const char*)&META(0) + 128 * lane));
  if (lane < (ncw * 8 + 127) / 128) asm volatile("prefetch.global.L1 [%0];" ::"l"((const char*)&MASK(0) + 128 * lane));
#endif
}};

#if CROWS
// the contact records' Jacobians and the rows' J qvel / aref (the rest: constraint._contact_fold_reserve);
// 4 lanes per contact, lane k of a group takes the support entries k, k + 4, ... (ascending dofs)
{{
  float* HJw = ROW(float, hJ_in, w);
#define METAw(c) AT(float4, hmeta_in, w, c)
#define MASKw(c) AT(unsigned long long, hmask_in, w, c)
  const int ncr = min(ncw, hncs);
  const int grp = lane >> 2, sub = lane & 3;
  const unsigned gmask = 0xfu << (lane & 28);
  const float* qvw = ROW(const float, qvel_in, w);
  for (int c0 = 0; c0 < ncr; c0 += 8) {{
    const int c = c0 + grp;
    if (c < ncr) {{  // (uniform within the group)
      const int4 rec = ROW(const int4, hconid_in, w)[c];  // (contact, body1, body2, condim)
      const int conid = rec.x, body1 = rec.y, body2 = rec.z, condim = rec.w;
      const float4 meta = METAw(c);
      const float2 ab = ROW(const float2, hab_in, w)[c];
      const int base = (int)meta.x, nrow = (int)meta.y;
      const unsigned long long bm1 = AT1(unsigned long long, body_dofmask, body1);
      const unsigned long long bm2 = AT1(unsigned long long, body_dofmask, body2);
      const unsigned long long smask = bm1 ^ bm2;  // dofs on exactly one of the two chains
      const int rownnz = __popcll(smask);
      const float* cp = &AT1(float, contact_pos_in, conid);
      const float* fr = &AT1(float, contact_frame_in, conid);  // 3 x 3, rows: normal, tangents
      const float* com1 = &AT(float, subtree_com_in, w, AT1(int, body_rootid, body1));
      const float* com2 = &AT(float, subtree_com_in, w, AT1(int, body_rootid, body2));
      float o1[3] = {{cp[0] - com1[0], cp[1] - com1[1], cp[2] - com1[2]}};
      float o2[3] = {{cp[0] - com2[0], cp[1] - com2[1], cp[2] - com2[2]}};
      float vn = 0.f, v1 = 0.f, v2 = 0.f;
      unsigned long long rest = smask;
      for (int q = 0; q < sub && rest; q++) rest &= rest - 1;  // this lane's first entry
      for (int kc = sub; kc < rownnz; kc += 4) {{
        const int dofid = __ffsll((long long)rest) - 1;
        const float* cd = &AT(float, cdof_in, w, dofid);  // (angular, linear)
        const float qv = qvw[dofid];
        float jd[3] = {{0.f, 0.f, 0.f}};
        if ((bm2 >> dofid) & 1ull) {{
          jd[0] += cd[3] + cd[1] * o2[2] - cd[2] * o2[1];
          jd[1] += cd[4] + cd[2] * o2[0] - cd[0] * o2[2];
          jd[2] += cd[5] + cd[0] * o2[1] - cd[1] * o2[0];
        }}
        if ((bm1 >> dofid) & 1ull) {{
          jd[0] -= cd[3] + cd[1] * o1[2] - cd[2] * o1[1];
          jd[1] -= cd[4] + cd[2] * o1[0] - cd[0] * o1[2];
          jd[2] -= cd[5] + cd[0] * o1[1] - cd[1] * o1[0];
        }}
        float a0 = fr[0] * jd[0] + fr[1] * jd[1] + fr[2] * jd[2], a1 = 0.f, a2 = 0.f;
        if (condim > 1) {{
          a1 = fr[3] * jd[0] + fr[4] * jd[1] + fr[5] * jd[2];
          a2 = fr[6] * jd[0] + fr[7] * jd[1] + fr[8] * jd[2];
        }}
        float* J = HJw + c * 3 * HK + kc;
        J[0] = a0;
        J[HK] = a1;
        J[2 * HK] = a2;
        vn += a0 * qv;
        v1 += a1 * qv;
        v2 += a2 * qv;
        for (int q = 0; q < 4 && rest; q++) rest &= rest - 1;  // the lane's next entry
      }}
      for (int off = 2; off > 0; off >>= 1) {{
        vn += __shfl_xor_sync(gmask, vn, off, 4);
        v1 += __shfl_xor_sync(gmask, v1, off, 4);
        v2 += __shfl_xor_sync(gmask, v2, off, 4);
      }}
      if (sub == 0) MASKw(c) = rownnz > HK ? 0ull : smask;
      for (int r = sub; r < nrow; r += 4) {{  // aref = aref0 - b J qvel (_efc_row, not discrete)
        float Jqv = vn;
        if (condim > 1) {{
          float vi = r < 2 ? v1 : v2, mi = r < 2 ? meta.z : meta.w;
          Jqv = (r & 1) ? vn - mi * vi : vn + mi * vi;
        }}
        AT(float, efc_aref_out, w, base + r) = ab.x - ab.y * Jqv;
        AT(float, efc_Jqvel_out, w, base + r) = Jqv;
        AT(float, efc_vel_out, w, base + r) = Jqv;
      }}
    }}
  }}
  __syncwarp();
}}
#endif
#if DIR
// a record of rows as they are: its quadratic rows' D on the diagonal (k0 C00, k2 C11, k4 C22)
auto dir_block = [&](int c, float* k) {{
  const float4 m = META(c);
  const int r0 = (int)m.x, nr = (int)m.y;
  for (int j = 0; j < 6; j++) k[j] = 0.f;
  if (PYR(m)) {{  // (pyramid edges n +- mu t)
    const float d0 = ZGET(r0) == S_QUAD ? DR(r0) : 0.f;
    const float d1 = nr > 1 && ZGET(r0 + 1) == S_QUAD ? DR(r0 + 1) : 0.f;
    const float d2 = nr > 2 && ZGET(r0 + 2) == S_QUAD ? DR(r0 + 2) : 0.f;
    const float d3 = nr > 3 && ZGET(r0 + 3) == S_QUAD ? DR(r0 + 3) : 0.f;
    k[0] = d0 + d1 + d2 + d3; k[1] = m.z * (d0 - d1); k[2] = m.z * m.z * (d0 + d1);
    k[3] = m.w * (d2 - d3); k[4] = m.w * m.w * (d2 + d3);
    return;
  }}
  for (int j = 0; j < 3; j++)
    if (j < nr && ZGET(r0 + j) == S_QUAD) k[2 * j] = DR(r0 + j);
}};
#endif
#if ELL
// elliptic cones (solver._eval_constraint, _cone_virtual_row, _eval_elliptic_shifted): a contact's head record
// holds its frame rows r0 (normal), r0 + 1, r0 + 2 (tangents), META (r0, 3, friction1, friction2); condim 4 / 6:
// the rows past 3 in a continuation record (META (r0 + 3, n - 3, -2, head slot)) on the same support, HCONE of the
// head (friction3..5, continuation slot or -1); mu = friction1 impratio^-1/2
const float IMPR = opt_impratio_invsqrt.data[w % opt_impratio_invsqrt.shape[0]];
#define HCONE(c) AT(const float4, hcone_in, w, c)
#define ISCONE(c) (META(c).z >= 0.f && (int)META(c).y >= 3)
#define ISCONT(c) (META(c).z == -2.f)
// the head's continuation slot or -1 (HCONE may be stale: the continuation must name the head)
#define CONT(c) ([&](int _c) {{ const int _b = (int)HCONE(_c).w; \
  return _b >= 0 && _b < ncw && ISCONT(_b) && (int)META(_b).w == _c ? _b : -1; }}(c))
auto sdiv = [](float a, float b) {{ return a / (b != 0.f ? b : MINVAL); }};
// the cone's rows and their frictions (fr[i - 1]: row r0 + i)
auto cone_of = [&](int c, int& r0, float* fr) {{
  const float4 m = META(c), h = HCONE(c);
  r0 = (int)m.x;
  fr[0] = m.z; fr[1] = m.w; fr[2] = h.x; fr[3] = h.y; fr[4] = h.z;
  const int cb = CONT(c);
  return 3 + (cb >= 0 ? (int)META(cb).y : 0);
}};
// a row's zone and force at the rows' current J qacc - aref
auto ell_row = [&](int r, int c, float x, float D, float& f) {{
  if (ISCONT(c)) c = (int)META(c).w;
  if (!ISCONE(c)) {{ float ds, dd; const int kr = kind(r); const int z = piece(x, D, FLR(r, kr), kr, ds, dd); f = -ds; return z; }}
  int r0;
  float fr[5];
  const int n = cone_of(c, r0, fr);
  const float mu = fr[0] * IMPR;
  float TT = 0.f;
  for (int i = 1; i < n; i++) {{ const float u = JARR(r0 + i) * fr[i - 1]; TT += u * u; }}
  const float N = JARR(r0) * mu, T = TT <= 0.f ? 0.f : sqrtf(TT);
  if (N >= mu * T || (T <= 0.f && N >= 0.f)) {{ f = 0.f; return S_SAT; }}
  if (mu * N + T <= 0.f || (T <= 0.f && N < 0.f)) {{ f = -D * x; return S_QUAD; }}
  const float fn = -sdiv(DR(r0), mu * mu * (1.f + mu * mu)) * (N - mu * T) * mu;
  if (r == r0) f = fn;
  else {{ const float fi = fr[r - r0 - 1]; f = -sdiv(fn, T) * (JARR(r) * fi * fi); }}
  return S_CONE;
}};
// the cone's virtual Hessian rows (_cone_virtual_row): coefficients over its rows cf[slot][row], weights ws[slot]
auto cone_vrows = [&](int n, float mu, float D0, float x0, const float* u, float tt, const float* fr, float* cf, float* ws) {{
#pragma unroll
  for (int sl = 0; sl < 6; sl++) {{
    ws[sl] = 0.f;
#pragma unroll
    for (int j = 0; j < 6; j++) cf[sl * 6 + j] = 0.f;
  }}
  const float mu2 = mu * mu, dm = sdiv(D0, mu2 * (1.f + mu2));
  if (dm == 0.f) return;
  const float t = fmaxf(sqrtf(tt), MINVAL), it = sdiv(1.f, t);
  float uh[6], uu = 0.f;
#pragma unroll
  for (int j = 1; j < 6; j++) {{ uh[j] = u[j] * it; uu += uh[j] * uh[j]; }}
  const float sc = mu2 * (1.f - x0 * it);
  cf[0 * 6 + 0] = mu;
#pragma unroll
  for (int j = 1; j < 6; j++) cf[0 * 6 + j] = j < n ? -mu * uh[j] * fr[j - 1] : 0.f;
  ws[0] = dm;
  // Householder reflector mapping e_1 to -+u/|u| (e_1 if u = 0)
  const float rr = sqrtf(uu);
  float v[6] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};
  if (rr > 0.f) {{
#pragma unroll
    for (int j = 1; j < 6; j++) v[j] = uh[j] / rr;
  }} else v[1] = 1.f;
  v[1] += v[1] >= 0.f ? 1.f : -1.f;
  float vv = 0.f;
#pragma unroll
  for (int j = 1; j < 6; j++) vv += v[j] * v[j];
  const float ivv = -2.f / vv;
#pragma unroll
  for (int sl = 1; sl < 6; sl++) {{
    if (sl < n) {{
      const int col = sl == n - 1 ? 1 : sl + 1;
      ws[sl] = sl == n - 1 ? dm * sc * (1.f - uu) : dm * sc;
      float vc = 0.f;
#pragma unroll
      for (int j = 1; j < 6; j++) vc = j == col ? v[j] : vc;
      const float scl = ivv * vc;
#pragma unroll
      for (int j = 1; j < 6; j++) cf[sl * 6 + j] = j < n ? (scl * v[j] + (j == col ? 1.f : 0.f)) * fr[j - 1] : 0.f;
    }}
  }}
}};
// the cone's Hessian state: u (tangents scaled), TT, and the zone of its normal row
auto cone_u = [&](int r0, int n, const float* fr, float* u) {{
  float tt = 0.f;
  u[0] = 0.f;
  for (int j = 1; j < 6; j++) {{ u[j] = j < n ? JARR(r0 + j) * fr[j - 1] : 0.f; tt += u[j] * u[j]; }}
  return tt;
}};
// the record's Hessian block in its rows (symmetric 3 x 3: k0 C00, k1 C01, k2 C11, k3 C02, k4 C22, k5 C12); cones of
// condim 4 / 6 in their cone zone: zero here, cone_hess adds them
auto ell_block = [&](int c, float* k) {{
  if (!ISCONE(c)) {{ dir_block(c, k); return; }}
  for (int j = 0; j < 6; j++) k[j] = 0.f;
  int r0;
  float fr[5];
  const int n = cone_of(c, r0, fr);
  const int z = ZGET(r0);
  if (z == S_QUAD) {{ k[0] = DR(r0); k[2] = DR(r0 + 1); k[4] = DR(r0 + 2); return; }}
  if (z != S_CONE || n > 3) return;
  const float mu = fr[0] * IMPR;
  float u[6], cf[36], ws[6];
  const float tt = cone_u(r0, n, fr, u);
  cone_vrows(3, mu, DR(r0), JARR(r0), u, tt, fr, cf, ws);
#pragma unroll
  for (int sl = 0; sl < 3; sl++) {{
    const float wt = ws[sl];
    k[0] += wt * cf[sl * 6 + 0] * cf[sl * 6 + 0]; k[1] += wt * cf[sl * 6 + 0] * cf[sl * 6 + 1]; k[2] += wt * cf[sl * 6 + 1] * cf[sl * 6 + 1];
    k[3] += wt * cf[sl * 6 + 0] * cf[sl * 6 + 2]; k[4] += wt * cf[sl * 6 + 2] * cf[sl * 6 + 2]; k[5] += wt * cf[sl * 6 + 1] * cf[sl * 6 + 2];
  }}
}};
// the line search for a cone (its first row): its terms along the direction (ell_pre, once per search), then
// cost(a) - cost(0), slope, curvature at a and the zone at a in st (ell_eval)
struct EllC {{ float mu, q1, q2, u0, v0, upar, vn, ups, dm, T0, rr0, cost0; int st0; }};
auto ell_pre = [&](int c, EllC& e) {{
  int r0;
  float fr[5];
  const int n = cone_of(c, r0, fr);
  const float mu = fr[0] * IMPR;
  float q0 = 0.f, q1 = 0.f, q2 = 0.f;
  for (int j = 0; j < n; j++) {{
    const float x = JARR(r0 + j), jv = JVR(r0 + j), D = DR(r0 + j);
    q0 += 0.5f * x * x * D; q1 += jv * D * x; q2 += 0.5f * jv * jv * D;
  }}
  const float u0 = JARR(r0) * mu, v0 = JVR(r0) * mu;
  float ut[5], vt[5], uu = 0.f, uv = 0.f, vvv = 0.f, det = 0.f;
  for (int j = 1; j < n; j++) {{
    const float uj = JARR(r0 + j) * fr[j - 1], vj = JVR(r0 + j) * fr[j - 1];
    for (int k = 0; k < j - 1; k++) {{ const float djk = uj * vt[k] - ut[k] * vj; det += djk * djk; }}
    ut[j - 1] = uj; vt[j - 1] = vj;
    uu += uj * uj; uv += uj * vj; vvv += vj * vj;
  }}
  float vn = 0.f, upar = 0.f, ups = uu;
  if (vvv > 0.f) {{ vn = sqrtf(vvv); upar = uv / vn; ups = det / vvv; }}
  const float dm = DR(r0) / (mu * mu * (1.f + mu * mu));
  // reference at 0 (_eval_elliptic_reference)
  int st0;
  float T0 = 0.f, rr0 = 0.f, cost0 = 0.f;
  const float uu0 = upar * upar + ups;
  if (uu0 <= 0.f) st0 = u0 < 0.f ? S_QUAD : S_SAT;
  else {{
    T0 = sqrtf(uu0);
    if (u0 >= mu * T0) st0 = S_SAT;
    else if (mu * u0 + T0 <= 0.f) st0 = S_QUAD;
    else {{ rr0 = u0 - mu * T0; st0 = S_CONE; }}
  }}
  cost0 = st0 == S_QUAD ? q0 : (st0 == S_CONE ? 0.5f * dm * rr0 * rr0 : 0.f);
  e.mu = mu; e.q1 = q1; e.q2 = q2; e.u0 = u0; e.v0 = v0; e.upar = upar; e.vn = vn; e.ups = ups; e.dm = dm;
  e.T0 = T0; e.rr0 = rr0; e.cost0 = cost0; e.st0 = st0;
}};
auto ell_eval = [&](const EllC& e, float a, int& st) {{
  const float mu = e.mu, q1 = e.q1, q2 = e.q2, u0 = e.u0, v0 = e.v0, upar = e.upar, vn = e.vn, ups = e.ups;
  const float dm = e.dm, T0 = e.T0, rr0 = e.rr0, cost0 = e.cost0;
  const int st0 = e.st0;
  // shifted (_eval_elliptic_shifted)
  const float N = u0 + a * v0, wpar = upar + a * vn, Tsqr = wpar * wpar + ups;
  auto quadr = [&]() {{
    const float aq2 = a * q2;
    float cst = a * (aq2 + q1);
    if (st0 == S_CONE) {{ const float b = mu * u0 + T0; cst += 0.5f * dm * b * b; }}
    else if (st0 == S_SAT) cst = 0.5f * dm * (1.f + mu * mu) * (N * N + fmaxf(Tsqr, 0.f));
    return make_float3(cst, 2.f * aq2 + q1, 2.f * q2);
  }};
  if (Tsqr <= 0.f) {{
    if (N < 0.f) {{ st = S_QUAD; return quadr(); }}
  }} else {{
    const float T = sqrtf(Tsqr);
    if (N >= mu * T) {{
    }} else if (mu * N + T <= 0.f) {{
      st = S_QUAD;
      return quadr();
    }} else {{
      const float Ti = 1.f / T, T1 = wpar * vn * Ti, T2 = (ups / Tsqr) * (vn * vn * Ti);
      const float r = N - mu * T, r1 = v0 - mu * T1;
      float cst;
      if (st0 == S_CONE) {{
        const float Td = a * vn * (upar + wpar) / (T + T0), rd = a * v0 - mu * Td;
        cst = 0.5f * dm * rd * (2.f * rr0 + rd);
      }} else if (st0 == S_QUAD) {{
        const float aq2 = a * q2, b = mu * N + T;
        cst = a * (aq2 + q1) - 0.5f * dm * b * b;
      }} else {{
        cst = 0.5f * dm * r * r;
      }}
      st = S_CONE;
      return make_float3(cst, dm * r * r1, dm * (r1 * r1 - r * mu * T2));
    }}
  }}
  st = S_SAT;
  return make_float3(-cost0, 0.f, 0.f);
}};
auto ell_ls = [&](int c, float a, int& st) {{
  EllC e;
  ell_pre(c, e);
  return ell_eval(e, a, st);
}};
// cones of condim 4 / 6 in their cone zone: H += sum_s w_s v_s v_s' (v_s: virtual rows over the support), into sL
// after the support groups; lane k holds the entries k of the cone's rows, then one column of pairs per step
auto cone_hess = [&]() {{
#if PROF
  const long long tch0 = clock64();
#endif
  for (int c0 = 0; c0 < ncw; c0 += 32) {{
    bool on = false;
    if (c0 + lane < ncw) {{
      const float4 m = META(c0 + lane);
      on = m.z >= 0.f && (int)m.y >= 3 && CONT(c0 + lane) >= 0 && ZGET((int)m.x) == S_CONE;
    }}
    for (unsigned bits = __ballot_sync(FULL, on); bits; bits &= bits - 1) {{
      const int c = c0 + __ffs(bits) - 1;
      int r0;
      float fr[5];
      const int n = cone_of(c, r0, fr);
      const int cb = CONT(c);
      const unsigned long long mk = MASK(c);
      const int nsup = __popcll(mk);
      for (int dd = lane; dd < NV; dd += 32)
        if ((mk >> dd) & 1ull) sGd[__popcll(mk & ((1ull << dd) - 1ull))] = (unsigned char)dd;
      const float* JA = HJ + 3 * c * HK;
      const float* JB = HJ + 3 * cb * HK;
      float jk[6];
#pragma unroll
      for (int i = 0; i < 6; i++)
        jk[i] = (lane < nsup && i < n) ? (i < 3 ? JA[i * HK + lane] : JB[(i - 3) * HK + lane]) : 0.f;
      const float mu = fr[0] * IMPR;
      float u[6], cf[36], vk[6], ws[6];
      const float tt = cone_u(r0, n, fr, u);
      cone_vrows(n, mu, DR(r0), JARR(r0), u, tt, fr, cf, ws);
#pragma unroll
      for (int sl = 0; sl < 6; sl++) {{
        vk[sl] = 0.f;
#pragma unroll
        for (int i = 0; i < 6; i++) vk[sl] += cf[sl * 6 + i] * jk[i];
      }}
      __syncwarp();
      for (int b = 0; b < nsup; b++) {{
        float h = 0.f;
#pragma unroll
        for (int sl = 0; sl < 6; sl++) h += ws[sl] * vk[sl] * __shfl_sync(FULL, vk[sl], b);
        if (lane >= b && lane < nsup) sL[TRI(sGd[lane], sGd[b])] += h;
      }}
      __syncwarp();
    }}
  }}
#if PROF
  if (lane == 0 && prof_out.shape[1] > 29) prof_out.data[(size_t)w * prof_out.shape[1] + 28] += clock64() - tch0;
#endif
}};
// a cone's row (head or continuation record)
#define ELLC(r) (sMap[r] >= 0 && (ISCONE(sMap[r]) || ISCONT(sMap[r])))
// a cone's first row (its line search term)
#define ELLH(r) (ISCONE(sMap[r]) && (int)META(sMap[r]).x == (r))
#endif
// rows: contact rows by their record's slot, the others must have one Jacobian entry
int bad = nefc > NR || ncw > hncs;
if (!bad) {{
  for (int r = lane; r < NR; r += 32) sMap[r] = -1;
#if CPAIR == 0 && !HSET
  for (int q = lane; q < NPAIR; q += 32) {{  // support pair q -> (a, b), a >= b
    int a = (int)((sqrtf((float)(8 * q + 1)) - 1.f) * 0.5f);
    if ((a + 1) * (a + 2) / 2 <= q) a++;
    if (a * (a + 1) / 2 > q) a--;
    sPair[q] = (unsigned short)(a | (q - a * (a + 1) / 2) << 8);
  }}
#endif
  __syncwarp();
  for (int c = lane; c < ncw; c += 32) {{
    float4 m = META(c);
    for (int i = 0; i < (int)m.y; i++) sMap[(int)m.x + i] = c;
  }}
  __syncwarp();
  const int* Jnnz = ROW(const int, efc_J_rownnz_in, w);
  const int* Jadr = ROW(const int, efc_J_rowadr_in, w);
  const int* Jcol = ROW(const int, efc_J_colind_in, w);
  const float* Jval = ROW(const float, efc_J_in, w);
#if INITOPT & 4
#pragma unroll
#else
#pragma unroll 1
#endif
  for (int t = 0; t < RT; t++) {{  // (unrolled: the load chains of a lane's rows in flight together)
    int r = lane + 32 * t;
#if DIR  // (solver_ce: the rows without a record, coded by its kernel: one +-1 entry, or 1: the fallback)
    if (r < nefc && sMap[r] < 0) {{
      const int code = AT(const int, rowcode_in, w, r);
      if (code >= 0) bad = 1;
      else sMap[r] = (signed char)code;
    }}
    continue;
#endif
    if (r < nefc && sMap[r] < 0) {{
      if (Jnnz[r] != 1) bad = 1;
      else {{
        int adr = Jadr[r];
        float cf = Jval[adr];  // joint limits, dof friction: +-1 (others: the fallback)
        if (cf != 1.f && cf != -1.f) bad = 1;
        else sMap[r] = (signed char)((cf > 0.f ? -1 : -65) - Jcol[adr]);
      }}
    }}
  }}
}}
if (__any_sync(FULL, bad)) {{
  if (lane == 0) {{ fallback_out.data[w] = 1; any_fallback_out.data[0] = 1; }}
  PW_EXIT;
}}
if (lane == 0) fallback_out.data[w] = 0;

// M (packed) and the inverse trace that scales the termination tests
float tr = 0.f;
const float* Mw = ROW(const float, M_in, w);
#if SPARSEM
for (int k = lane; k < M_in.shape[1]; k += 32) {{
  const float v = Mw[k];
  sM[k] = v;
  if (madr_tri_d.data[k] < 0) tr += v;
}}
#elif MSCAT && !MGLOBAL
#if VEC4  // (16-byte shared stores)
for (int e = lane; e < NTRI / 4; e += 32) reinterpret_cast<float4*>(sM)[e] = make_float4(0.f, 0.f, 0.f, 0.f);
for (int e = 4 * (NTRI / 4) + lane; e < NTRI; e += 32) sM[e] = 0.f;
#else
for (int e = lane; e < NTRI; e += 32) sM[e] = 0.f;  // (then M's entries, loaded in order, into their places)
#endif
__syncwarp();
#if MUNR == 1  // (MJW_CN_MUNR: the M entries' loads of several rounds in flight)
#pragma unroll 4
#elif MUNR == 2
#pragma unroll 12
#endif
for (int k = lane; k < M_in.shape[1]; k += 32) {{
  const int p = madr_tri_d.data[k];
  const float v = Mw[k];
  if (p < 0) {{ sM[-1 - p] = v; tr += v; }}
  else sM[p] = v;
}}
#else
#if INITOPT & 2
#pragma unroll 4
#endif
for (int e = lane; e < NTRI; e += 32) {{
  int madr = tri_madr.data[e];
  float v = 0.f;
  if (madr != -1) {{
    if (madr < -1) {{ v = Mw[-2 - madr]; tr += v; }}
    else v = Mw[madr];
  }}
  sM[e] = v;
}}
#endif
const float scale = RCP_(fmaxf(MINVAL, wsum(tr)));
for (int i = lane; i < NV; i += 32) {{
  float q = ROW(const float, qacc_warmstart_in, w)[i];
  if (RUN_QS && (nefc == 0 || !WARMSTART)) q = ROW(const float, qacc_smooth_in, w)[i];
  sV[V_QACC + i] = q;
}}
__syncwarp();

#if SPARSEM
auto matvec = [&](int off, int out) {{  // row i: its ancestor chain, then column i over the subtree's rows
  for (int i = lane; i < NV; i += 32) {{
    const int hd = msp_in.data[i], ra = hd & 4095, nz = (hd >> 12) & 127, sb = hd >> 19;
    const float* v = sV + off;
    float s0 = 0.f, s1 = 0.f;
#if SPMVU  // (the index loads of several entries in flight)
#pragma unroll 4
#endif
    for (int t = 0; t < nz; t++) s0 += sM[ra + t] * v[msp_in.data[NV + ra + t]];
#if SPMVU
#pragma unroll 4
#endif
    for (int k = i + 1; k < i + sb; k++) s1 += sM[(msp_in.data[k] & 4095) + nz - 1] * v[k];
    sV[out + i] = s0 + s1;
  }}
}};
#elif MV2 && NV > 32 && NV <= 64  // rows < 32 one per lane; the NT tail rows split over the lanes by column, warp sums
auto matvec = [&](int off, int out) {{
  float s = 0.f;
  for (int j = 0; j < NV; j++) s += sM[j <= lane ? TRI(lane, j) : TRI(j, lane)] * sV[off + j];
  sV[out + lane] = s;
#pragma unroll
  for (int t = 0; t < NT; t++) {{
    const int r = 32 + t;
    float p = sM[TRI(r, lane)] * sV[off + lane];
    if (lane + 32 < NV) p += sM[lane + 32 <= r ? TRI(r, lane + 32) : TRI(lane + 32, r)] * sV[off + lane + 32];
    p = wsum(p);
    if (lane == 0) sV[out + r] = p;
  }}
}};
#elif MV3 && NV <= 64  // (MJW_CN_MV3: both of a lane's rows in one pass over the columns, v loaded once per column)
auto matvec = [&](int off, int out) {{
  const int a = lane < NV ? lane : NV - 1, b = lane + 32 < NV ? lane + 32 : NV - 1;
  const int ba = a * (a + 1) / 2, bb = b * (b + 1) / 2;
  float s0 = 0.f, s1 = 0.f;
#if MV3 == 1
#pragma unroll
#else
#pragma unroll MV3
#endif
  for (int j = 0; j < NV; j++) {{
    const float v = sV[off + j];
    s0 += sM[j <= a ? ba + j : j * (j + 1) / 2 + a] * v;
    if (NV > 32) s1 += sM[j <= b ? bb + j : j * (j + 1) / 2 + b] * v;
  }}
  if (lane < NV) sV[out + lane] = s0;
  if (NV > 32 && lane + 32 < NV) sV[out + lane + 32] = s1;
}};
#elif !(INITOPT & 1)
auto matvec = [&](int off, int out) {{
  for (int i = lane; i < NV; i += 32) {{
    float s = 0.f;
    for (int j = 0; j < NV; j++) s += sM[j <= i ? TRI(i, j) : TRI(j, i)] * sV[off + j];
    sV[out + i] = s;
  }}
}};
#else
auto matvec = [&](int off, int out) {{
  for (int i = lane; i < NV; i += 32) {{  // row i (contiguous) left of the diagonal, column i below it
    const float* Mi = sM + TRI(i, 0);
    const float* v = sV + off;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    int j = 0;
    for (; j + 4 <= i + 1; j += 4) {{
      s0 += Mi[j] * v[j];
      s1 += Mi[j + 1] * v[j + 1];
      s2 += Mi[j + 2] * v[j + 2];
      s3 += Mi[j + 3] * v[j + 3];
    }}
    for (; j <= i; j++) s0 += Mi[j] * v[j];
#pragma unroll 4
    for (j = i + 1; j < NV; j++) s1 += sM[TRI(j, i)] * v[j];
    sV[out + i] = (s0 + s1) + (s2 + s3);
  }}
}};
#endif
#if DOFS  // (MJW_CN_DOFS: the slots' support dofs as bytes, written once per substep for the J v passes)
for (int c = lane; c < ncw; c += 32) {{
  unsigned long long mk = MASK(c);
  unsigned* dst = const_cast<unsigned*>(DOFB(c));
#pragma unroll 1
  for (int q = 0; q < HK / 4; q++) {{
    unsigned x = 0u;
#pragma unroll
    for (int t = 0; t < 4; t++) {{
      x |= (mk ? (unsigned)(__ffsll(mk) - 1) : 0u) << (8 * t);
      mk &= mk - 1;
    }}
    dst[q] = x;
  }}
}}
__syncwarp();
#endif
#if DOFR  // (MJW_CN_DOFR: this lane's contact's support dofs as bytes, once per substep: J v without bit walks)
unsigned dlr[HK / 4];
{{
  unsigned long long mk = lane < ncw ? MASK(lane) : 0ull;
#pragma unroll
  for (int q = 0; q < HK / 4; q++) {{
    unsigned x = 0u;
#pragma unroll
    for (int t = 0; t < 4; t++) {{
      x |= (mk ? (unsigned)(__ffsll(mk) - 1) : 0u) << (8 * t);
      mk &= mk - 1;
    }}
    dlr[q] = x;
  }}
}}
#endif
// a contact's rows from its record's frame rows (normal, tangents): pyramid edges n +- mu t, or (DIR) the rows
#define JV_PYR(m, un, u1, u2) do {{ const int _r0 = (int)(m).x, _nr = (int)(m).y; const float _u1 = (u1) * (m).z, _u2 = (u2) * (m).w; \
  JVW(_r0, (un) + _u1); if (_nr > 1) JVW(_r0 + 1, (un) - _u1); if (_nr > 2) JVW(_r0 + 2, (un) + _u2); if (_nr > 3) JVW(_r0 + 3, (un) - _u2); }} while (0)
#if DIR
#define JV_OUT(m, un, u1, u2) do {{ if (PYR(m)) JV_PYR(m, un, u1, u2); else {{ \
  const int _r0 = (int)(m).x, _nr = (int)(m).y; JVW(_r0, un); if (_nr > 1) JVW(_r0 + 1, u1); if (_nr > 2) JVW(_r0 + 2, u2); }} }} while (0)
#else
#define JV_OUT(m, un, u1, u2) JV_PYR(m, un, u1, u2)
#endif
auto rows_jv = [&](int off) {{  // J v for every row into sJv
#if JVG  // 8 lanes per contact over its support entries (coalesced record loads), sums by shuffles in the group
  const int jg = lane / JVL, jl = lane % JVL;
  for (int c0 = 0; c0 < ncw; c0 += 32 / JVL) {{
    const int c = c0 + jg;
    float un = 0.f, u1 = 0.f, u2 = 0.f;
    float4 m = make_float4(0.f, 0.f, 0.f, 0.f);
    if (c < ncw) {{
      m = META(c);
      const unsigned long long mk = MASK(c);
      const float* J = HJ + 3 * c * HK;
      const unsigned lo = (unsigned)mk, hi = (unsigned)(mk >> 32);
      const int plo = __popc(lo), nsup = plo + __popc(hi);
#pragma unroll
      for (int t = 0; t < (HK + JVL - 1) / JVL; t++) {{
        const int k = jl + JVL * t;
        if (k < nsup) {{
          const int dof = k < plo ? __fns(lo, 0, k + 1) : 32 + __fns(hi, 0, k - plo + 1);
          const float v = sV[off + dof];
          un += J[k] * v;
          u1 += J[HK + k] * v;
          u2 += J[2 * HK + k] * v;
        }}
      }}
    }}
#pragma unroll
    for (int o = JVL / 2; o > 0; o >>= 1) {{
      un += __shfl_xor_sync(FULL, un, o);
      u1 += __shfl_xor_sync(FULL, u1, o);
      u2 += __shfl_xor_sync(FULL, u2, o);
    }}
    if (c < ncw && jl == 0) {{
      JV_OUT(m, un, u1, u2);
    }}
  }}
#elif JV4 && HK % 4 == 0
  // lane per contact (one pass, every load in flight), the record's frame rows as float4 (records: 16-byte aligned,
  // zeros past the support up to the sector, contact_cn PADJ)
  for (int c = lane; c < ncw; c += 32) {{
    const float4 m = META(c);
    unsigned long long mk = MASK(c);
    const float4* J4 = reinterpret_cast<const float4*>(HJ + 3 * c * HK);
    const int nq = (__popcll(mk) + 3) >> 2;
    float un = 0.f, u1 = 0.f, u2 = 0.f;
#pragma unroll
    for (int q = 0; q < HK / 4; q++) {{
      if (JVU || q < nq) {{  // (JVU: every quad, zeros past the support: no branch between the quads' loads)
        const float4 a = J4[q], b = J4[HK / 4 + q], e = J4[HK / 2 + q];
        float v[4];
#if DOFL || DOFS  // (the support's dof bytes, from contact rows or written at init)
#if DOFS
        const unsigned dq = DOFB(c)[q];
#else
        const unsigned dq = reinterpret_cast<const unsigned*>(reinterpret_cast<const unsigned char*>(HGEO) + c * HK)[q];
#endif
#pragma unroll
        for (int t = 0; t < 4; t++) v[t] = sV[off + ((dq >> (8 * t)) & 255u)];
#elif DOFR
        if (c == lane) {{
#pragma unroll
          for (int t = 0; t < 4; t++) v[t] = sV[off + ((dlr[q] >> (8 * t)) & 255u)];
        }} else {{
#pragma unroll
          for (int t = 0; t < 4; t++) {{
            v[t] = mk ? sV[off + __ffsll(mk) - 1] : 0.f;
            mk &= mk - 1;
          }}
        }}
#else
#pragma unroll
        for (int t = 0; t < 4; t++) {{
          v[t] = mk ? sV[off + __ffsll(mk) - 1] : 0.f;
          mk &= mk - 1;
        }}
#endif
        un += a.x * v[0] + a.y * v[1] + a.z * v[2] + a.w * v[3];
        u1 += b.x * v[0] + b.y * v[1] + b.z * v[2] + b.w * v[3];
        u2 += e.x * v[0] + e.y * v[1] + e.z * v[2] + e.w * v[3];
      }}
    }}
    JV_OUT(m, un, u1, u2);
  }}
#else
  for (int c = lane; c < ncw; c += 32) {{
    float4 m = META(c);
    unsigned long long mk = MASK(c);
    const float* J = HJ + 3 * c * HK;
    float un = 0.f, u1 = 0.f, u2 = 0.f;
#if UNROLL == 0
    for (int k = 0; mk; k++) {{
#else
    const int nsup = __popcll(mk);
#pragma unroll UNROLL
    for (int k = 0; k < nsup; k++) {{  // (unrolled: the J loads of several dofs in flight)
#endif
      float v = sV[off + __ffsll(mk) - 1];
      mk &= mk - 1;
      un += J[k] * v;
      u1 += J[HK + k] * v;
      u2 += J[2 * HK + k] * v;
    }}
    JV_OUT(m, un, u1, u2);
  }}
#endif
  for (int r = lane; r < nefc; r += 32)
    if (sMap[r] < 0) JVW(r, sCoef(r) * sV[off + sDof(r)]);
  __syncwarp();
}};

#if ROT  // (MJW_CN_ROT: the loop entered at the line search's M p and J p with p = qacc: one copy of each pass)
for (int i = lane; i < NV; i += 32) sV[V_P + i] = sV[V_QACC + i];
__syncwarp();
#else
matvec(V_QACC, V_MA);
#endif
#if ROT
#elif QJ0  // (the record contacts' J qacc_warmstart from contact rows: no pass over the records here)
for (int c = lane; c < ncw; c += 32) {{
  const float4 m = META(c);
  const float4 q = *reinterpret_cast<const float4*>(HJQ + 4 * c);
  const int r0 = (int)m.x, nr = (int)m.y;
  const float un = q.x, u1 = q.y * m.z, u2 = q.z * m.w;
  JVW(r0, un + u1);
  if (nr > 1) JVW(r0 + 1, un - u1);
  if (nr > 2) JVW(r0 + 2, un + u2);
  if (nr > 3) JVW(r0 + 3, un - u2);
}}
for (int r = lane; r < nefc; r += 32)
  if (sMap[r] < 0) JVW(r, sCoef(r) * sV[V_QACC + sDof(r)]);
__syncwarp();
#else
rows_jv(V_QACC);
#endif
const float* AREF = ROW(const float, efc_aref_in, w);
#if !ROT
for (int r = lane; r < nefc; r += 32) {{
  JARW(r, JVR(r) - AREF[r]);
  ZSET(r, -1);
}}
__syncwarp();
#endif

MARK(0);
#if HSET
#if HSETG  // (global, not constant: lanes read different entries, and the compiler may reload rSet in the loop)
static __device__ unsigned int cHset[NSET] = {{{HSETS}}};  // a0 | a1 << 8 | a2 << 16 | b << 24 (255: none)
#define HSETLD(i) __ldg(&cHset[i])
#else
static __constant__ unsigned int cHset[NSET] = {{{HSETS}}};
#define HSETLD(i) cHset[i]
#endif
static __constant__ unsigned char cHcnt[HK + 1] = {{{HCNT}}};  // sets taking part for a support of n dofs
unsigned int rSet[HSLOT];
#pragma unroll
for (int s = 0; s < HSLOT; s++) rSet[s] = lane + 32 * s < NSET ? HSETLD(lane + 32 * s) : 0xffffffffu;
#endif
#if CPAIR == 2
unsigned short rPair[HPAIRS];  // this lane's support pairs q = lane + 32 jj -> (a, b), a >= b
#pragma unroll
for (int jj = 0; jj < HPAIRS; jj++) {{
  int q = lane + 32 * jj;
  int a = (int)((sqrtf((float)(8 * q + 1)) - 1.f) * 0.5f);
  if ((a + 1) * (a + 2) / 2 <= q) a++;
  if (a * (a + 1) / 2 > q) a--;
  rPair[jj] = (unsigned short)(a | (q - a * (a + 1) / 2) << 8);
}}
#define PAIR(jj, q) rPair[jj]
#else
#define PAIR(jj, q) sPair[q]
#endif
const int i0 = lane, i1 = lane + 32;
#if QSR  // (MJW_CN_QSR: the lane's qfrc_smooth entries in registers, loaded once)
const float QS0 = i0 < NV ? QSM[i0] : 0.f, QS1 = i1 < NV ? QSM[i1] : 0.f;
#else
#define QS0 QSM[i0]
#define QS1 QSM[i1]
#endif
int niter = 0, first = 1;
#if PROF  // (slot 23: why the loop ended, 1 alpha 0, 2 improvement, 3 gradient, 4 cap, 5 decrement, 6 exact step)
#define WHY(c) do {{ if (lane == 0) prof_out.data[(size_t)w * prof_out.shape[1] + 23] = (c); }} while (0)
#else
#define WHY(c) do {{}} while (0)
#endif
#if CONVX  // (MJW_CN_CONVX: after a full Newton step that kept every zone the gradient is 0 up to rounding: stop
           // without the zones, J'f and gradient pass that would confirm it)
int convx = 0;
#endif
#if LSC  // (MJW_CN_LSC: the line search's last evaluation is the next iteration's zones and forces)
int zvalid = 0, c_chg = 0, c_nchg = 0;
unsigned c_qf = 0u;
#endif
unsigned h0q = 0u;  // (CAP: bit t, row lane + 32 t quadratic in the factored H)
#if ELL
int fcone = 0;  // (the factored H has cone blocks)
#endif
float id0 = 1.f, id1 = 1.f;
float improvement = 0.f, alpha = 1.f;
#if ROT
int initp = 1;
#endif
#pragma unroll 1  // (a compile-time iteration count, e.g. Warp's graph specialization, must not unroll the solve)
for (int it = ROT ? -1 : 0; it <= opt_iterations; it++) {{
#if ROT
 if (!initp) {{
#endif
#if CONVX
  if (UNI(convx)) {{
    niter++;
    WHY(6);
    for (int i = lane; i < NV; i += 32) {{
      sV[V_GRAD + i] = 0.f;  // (for the outputs: J'f = Ma - qfrc_smooth)
#if !GALIAS
      sV[V_JTF + i] = sV[V_MA + i] - QSM[i];
#endif
    }}
    __syncwarp();
    break;
  }}
#endif
  if (PREF & 2) prefetch_records();  // (for J' f, during the zones)
  // zones and forces at the current point (forces to sJv), J' f, whether a zone changed
  int chg = 0, nchg = 0;
  unsigned qf = 0u;  // (UPD: this lane's rows, bit t: row lane + 32 t, whose quadratic membership changed)
#if LSC
  if (zvalid) {{
    chg = c_chg;
    nchg = c_nchg;
    qf = c_qf;
    zvalid = 0;
  }} else
#endif
#if ELL
  int ncone_ = 0;
#endif
  for (int r = lane; r < nefc; r += 32) {{
    float ds, dd;
    const int kr = kind(r);
    int z;
#if ELL
    if (sMap[r] >= 0) {{
      float f;
      z = ell_row(r, sMap[r], JARR(r), DR(r), f);
      ds = -f;
      ncone_ |= z == S_CONE;
    }} else
#endif
    z = piece(JARR(r), DR(r), FLR(r, kr), kr, ds, dd);
    if (z != ZGET(r)) {{ chg = 1; nchg++; }}
    if ((z == S_QUAD) != (ZGET(r) == S_QUAD)) qf |= 1u << (r >> 5);
    ZSET(r, z);
    JVW(r, -ds);
  }}
#if ELL
  const int ncone = __any_sync(FULL, ncone_);
#endif
  const int changed = __any_sync(FULL, chg);
  for (int i = lane; i < NV; i += 32) sV[V_JTF + i] = 0.f;
  __syncwarp();
  // single-entry rows (few active: one at a time on lane 0)
  for (int t = 0; t < RT && 32 * t < nefc; t++) {{
    int r = lane + 32 * t;
    unsigned bits = __ballot_sync(FULL, r < nefc && sMap[r] < 0 && JVR(r) != 0.f);
    if (lane == 0)
      while (bits) {{
        int rr = __ffs(bits) - 1 + 32 * t;
        bits &= bits - 1;
        sV[V_JTF + sDof(rr)] += sCoef(rr) * JVR(rr);
      }}
  }}
  __syncwarp();
#if PROF  // (slots 24: J' f gather, 25: M p, 26: J p of the line search)
#define PCLK(sl, t0_) do {{ __syncwarp(); const long long _t = clock64(); if (lane == 0) prof_out.data[(size_t)w * prof_out.shape[1] + (sl)] += _t - (t0_); }} while (0)
  long long tg0 = clock64();
#else
#define PCLK(sl, t0_) do {{}} while (0)
#endif
#if JTF3
  // contacts (MJW_CN_JTF3): a lane per contact, its support entries h' J added into J'f by shared atomics (one pass
  // over the contacts in parallel instead of a loop over them on every lane)
  const float acc0 = 0.f, acc1 = 0.f;
  __syncwarp();
  for (int c = lane; c < ncw; c += 32) {{
    const float4 m = META(c);
    const int r0 = (int)m.x, nr = (int)m.y;
    const float f0 = JVR(r0), f1 = nr > 1 ? JVR(r0 + 1) : 0.f, f2 = nr > 2 ? JVR(r0 + 2) : 0.f, f3 = nr > 3 ? JVR(r0 + 3) : 0.f;
    const float h0 = f0 + f1 + f2 + f3, h1 = m.z * (f0 - f1), h2 = m.w * (f2 - f3);
    unsigned long long mk = MASK(c);
    const float4* J4 = reinterpret_cast<const float4*>(HJ + 3 * c * HK);
    const int nq = (__popcll(mk) + 3) >> 2;
#pragma unroll
    for (int q = 0; q < HK / 4; q++) {{
      if (q < nq) {{
        const float4 a = J4[q], b = J4[HK / 4 + q], e = J4[HK / 2 + q];
        const float av[4] = {{a.x, a.y, a.z, a.w}}, bv[4] = {{b.x, b.y, b.z, b.w}}, ev[4] = {{e.x, e.y, e.z, e.w}};
#pragma unroll
        for (int t = 0; t < 4; t++) {{
          if (mk) {{
            atomicAdd(&sV[V_JTF + __ffsll(mk) - 1], h0 * av[t] + h1 * bv[t] + h2 * ev[t]);
            mk &= mk - 1;
          }}
        }}
      }}
    }}
  }}
  __syncwarp();
#elif JTF4
  // contacts (MJW_CN_JTF4): by patches (contacts with the same support and side masks): the members' world
  // forces and torques about each side's reference summed into sW by shared atomics, then per patch the dof
  // lanes add sign (cdof_ang . torque + cdof_lin . force)
  float acc0 = 0.f, acc1 = 0.f;
  float cda[6];
#pragma unroll
  for (int k = 0; k < 6; k++) cda[k] = i0 < NV ? (&AT(const float, cdof_in, w, i0))[k] : 0.f;
  for (int c0 = 0; c0 < ncw; c0 += 32) {{
    const int hc = c0 + lane;
    const bool con = hc < ncw;
    unsigned long long hm = 0ull, b2 = 0ull;
    float pv[9];
#pragma unroll
    for (int k = 0; k < 9; k++) pv[k] = 0.f;
    if (con) {{
      const float4 m = META(hc);
      const int r0 = (int)m.x, nr = (int)m.y;
      const float f0 = JVR(r0), f1 = nr > 1 ? JVR(r0 + 1) : 0.f, f2 = nr > 2 ? JVR(r0 + 2) : 0.f, f3 = nr > 3 ? JVR(r0 + 3) : 0.f;
      const float g0 = f0 + f1 + f2 + f3, g1 = m.z * (f0 - f1), g2 = m.w * (f2 - f3);
      hm = MASK(hc);
      const float4* G = reinterpret_cast<const float4*>(HGEO + hc * 20);
      const float4 q0 = G[0], q1 = G[1], q2 = G[2], q3 = G[3], q4 = G[4];
      const float fx = g0 * q0.x + g1 * q0.w + g2 * q1.z;
      const float fy = g0 * q0.y + g1 * q1.x + g2 * q1.w;
      const float fz = g0 * q0.z + g1 * q1.y + g2 * q2.x;
      pv[0] = fx; pv[1] = fy; pv[2] = fz;
      pv[3] = q2.z * fz - q2.w * fy; pv[4] = q2.w * fx - q2.y * fz; pv[5] = q2.y * fy - q2.z * fx;  // o1 x f
      pv[6] = q3.y * fz - q3.z * fy; pv[7] = q3.z * fx - q3.x * fz; pv[8] = q3.x * fy - q3.y * fx;  // o2 x f
      b2 = (unsigned long long)__float_as_uint(q4.x) << 32 | __float_as_uint(q3.w);
    }}
    const unsigned uq = ~0u - lane;  // (unique keys for the idle lanes)
    const unsigned grp = __match_any_sync(FULL, con ? hm : (unsigned long long)uq) &
                         __match_any_sync(FULL, con ? b2 : (unsigned long long)uq);
    const int ld = __ffs(grp) - 1;
    unsigned leads = __ballot_sync(FULL, con && ld == lane);
    const unsigned glo = (unsigned)hm, ghi = (unsigned)(hm >> 32), blo = (unsigned)b2;
    while (leads) {{  // (uniform) rounds of up to PW patches
      unsigned rest = leads;
      for (int k = 0; k < PW && rest; k++) rest &= rest - 1;
      const unsigned take = leads & ~rest;
      leads = rest;
      for (int e = lane; e < PW * 9; e += 32) sW[e] = 0.f;
      __syncwarp();
      if (con && ((take >> ld) & 1u)) {{
        const int sl = __popc(take & ((1u << ld) - 1u));
#pragma unroll
        for (int k = 0; k < 9; k++) atomicAdd(&sW[sl * 9 + k], pv[k]);
      }}
      __syncwarp();
      int sl = 0;
      for (unsigned tk = take; tk; tk &= tk - 1, sl++) {{
        const int l = __ffs(tk) - 1;
        const unsigned lo = __shfl_sync(FULL, glo, l), bl = __shfl_sync(FULL, blo, l);
        const float* W = sW + sl * 9;
        const bool on2 = (bl >> lane) & 1u;
        const float v = cda[3] * W[0] + cda[4] * W[1] + cda[5] * W[2] +
                        (on2 ? cda[0] * W[6] + cda[1] * W[7] + cda[2] * W[8] : cda[0] * W[3] + cda[1] * W[4] + cda[2] * W[5]);
        acc0 += ((lo >> lane) & 1u) ? (on2 ? v : -v) : 0.f;
#if NV > 32
        const unsigned hi = __shfl_sync(FULL, ghi, l);
        if (hi) {{  // (uniform: rare)
          const unsigned bh = __shfl_sync(FULL, (unsigned)(b2 >> 32), l);
          if (((hi >> lane) & 1u) && i1 < NV) {{
            const float* cb = &AT(const float, cdof_in, w, i1);
            const bool h2 = (bh >> lane) & 1u;
            const float u = cb[3] * W[0] + cb[4] * W[1] + cb[5] * W[2] +
                            (h2 ? cb[0] * W[6] + cb[1] * W[7] + cb[2] * W[8] : cb[0] * W[3] + cb[1] * W[4] + cb[2] * W[5]);
            acc1 += h2 ? u : -u;
          }}
        }}
#endif
      }}
      __syncwarp();
    }}
  }}
#elif JTF2
  // contacts (MJW_CN_JTF2): per contact the force F' h and its torques about each side's root subtree com, o x force;
  // the lane of dof d adds sign (cdof_ang . torque + cdof_lin . force) of the contacts whose support holds d
  float acc0 = 0.f, acc1 = 0.f;
  float cda[6], cdb[6];
#pragma unroll
  for (int k = 0; k < 6; k++) {{
    cda[k] = i0 < NV ? (&AT(const float, cdof_in, w, i0))[k] : 0.f;
    cdb[k] = i1 < NV ? (&AT(const float, cdof_in, w, i1))[k] : 0.f;
  }}
  for (int c0 = 0; c0 < ncw; c0 += 32) {{
    const int hc = c0 + lane;
    unsigned glo = 0, ghi = 0, blo = 0, bhi = 0;
    float fx = 0.f, fy = 0.f, fz = 0.f, ta0 = 0.f, ta1 = 0.f, ta2 = 0.f, tb0 = 0.f, tb1 = 0.f, tb2 = 0.f;
    if (hc < ncw) {{
      const float4 m = META(hc);
      const int r0 = (int)m.x, nr = (int)m.y;
      const float f0 = JVR(r0), f1 = nr > 1 ? JVR(r0 + 1) : 0.f, f2 = nr > 2 ? JVR(r0 + 2) : 0.f, f3 = nr > 3 ? JVR(r0 + 3) : 0.f;
      const float g0 = f0 + f1 + f2 + f3, g1 = m.z * (f0 - f1), g2 = m.w * (f2 - f3);
      const unsigned long long hm = MASK(hc);
      glo = (unsigned)hm;
      ghi = (unsigned)(hm >> 32);
      const float4* G = reinterpret_cast<const float4*>(HGEO + hc * 20);
      const float4 q0 = G[0], q1 = G[1], q2 = G[2], q3 = G[3], q4 = G[4];
      fx = g0 * q0.x + g1 * q0.w + g2 * q1.z;
      fy = g0 * q0.y + g1 * q1.x + g2 * q1.w;
      fz = g0 * q0.z + g1 * q1.y + g2 * q2.x;
      ta0 = q2.z * fz - q2.w * fy; ta1 = q2.w * fx - q2.y * fz; ta2 = q2.y * fy - q2.z * fx;
      tb0 = q3.y * fz - q3.z * fy; tb1 = q3.z * fx - q3.x * fz; tb2 = q3.x * fy - q3.y * fx;
      blo = __float_as_uint(q3.w);
      bhi = __float_as_uint(q4.x);
    }}
    const int nblk = min(32, ncw - c0);
#if UNROLL > 0
#pragma unroll UNROLL
#endif
    for (int i = 0; i < nblk; i++) {{
      const unsigned lo = __shfl_sync(FULL, glo, i), bl = __shfl_sync(FULL, blo, i);
      const float hx = __shfl_sync(FULL, fx, i), hy = __shfl_sync(FULL, fy, i), hz = __shfl_sync(FULL, fz, i);
      const float a0 = __shfl_sync(FULL, ta0, i), a1 = __shfl_sync(FULL, ta1, i), a2 = __shfl_sync(FULL, ta2, i);
      const float b0 = __shfl_sync(FULL, tb0, i), b1 = __shfl_sync(FULL, tb1, i), b2 = __shfl_sync(FULL, tb2, i);
      if ((lo >> lane) & 1u) {{
        const bool on2 = (bl >> lane) & 1u;
        const float v = cda[3] * hx + cda[4] * hy + cda[5] * hz +
                        (on2 ? cda[0] * b0 + cda[1] * b1 + cda[2] * b2 : cda[0] * a0 + cda[1] * a1 + cda[2] * a2);
        acc0 += on2 ? v : -v;
      }}
#if NV > 32
      const unsigned hi = __shfl_sync(FULL, ghi, i), bh = __shfl_sync(FULL, bhi, i);
      if ((hi >> lane) & 1u) {{
        const bool on2 = (bh >> lane) & 1u;
        const float v = cdb[3] * hx + cdb[4] * hy + cdb[5] * hz +
                        (on2 ? cdb[0] * b0 + cdb[1] * b1 + cdb[2] * b2 : cdb[0] * a0 + cdb[1] * a1 + cdb[2] * a2);
        acc1 += on2 ? v : -v;
      }}
#endif
    }}
  }}
#else
  // contacts: gathered per dof over the supports
  float acc0 = 0.f, acc1 = 0.f;
  for (int c0 = 0; c0 < ncw; c0 += 32) {{
    int hc = c0 + lane;
    unsigned glo = 0, ghi = 0;
    float g0 = 0.f, g1 = 0.f, g2 = 0.f;
    if (hc < ncw) {{
      float4 m = META(hc);
      int r0 = (int)m.x, nr = (int)m.y;
      float f0 = JVR(r0), f1 = nr > 1 ? JVR(r0 + 1) : 0.f, f2 = nr > 2 ? JVR(r0 + 2) : 0.f, f3 = nr > 3 ? JVR(r0 + 3) : 0.f;
      if (PYR(m)) {{
        g0 = f0 + f1 + f2 + f3;
        g1 = m.z * (f0 - f1);
        g2 = m.w * (f2 - f3);
      }} else {{
        g0 = f0;
        g1 = f1;
        g2 = f2;
      }}
      unsigned long long hm = MASK(hc);
      glo = (unsigned)hm;
      ghi = (unsigned)(hm >> 32);
    }}
    int nblk = min(32, ncw - c0);
#if UNROLL > 0
#pragma unroll UNROLL
#endif
    for (int i = 0; i < nblk; i++) {{
      unsigned lo = __shfl_sync(FULL, glo, i);
      float h0 = __shfl_sync(FULL, g0, i), h1 = __shfl_sync(FULL, g1, i), h2 = __shfl_sync(FULL, g2, i);
#if GUNC  // (unconditional loads, the support bit as a factor: no branch, the iterations' loads overlap)
      const float on = (float)((lo >> lane) & 1u);
      const float* J = HJ + (c0 + i) * 3 * HK + min(__popc(lo & ((1u << lane) - 1u)), HK - 1);
      acc0 += on * (h0 * J[0] + h1 * J[HK] + h2 * J[2 * HK]);
#else
      if ((lo >> lane) & 1u) {{
        const float* J = HJ + (c0 + i) * 3 * HK + __popc(lo & ((1u << lane) - 1u));
        acc0 += h0 * J[0] + h1 * J[HK] + h2 * J[2 * HK];
      }}
#endif
    }}
#if NV > 32
    for (unsigned hb = __ballot_sync(FULL, ghi != 0u); hb; hb &= hb - 1) {{
      int i = __ffs(hb) - 1;
      unsigned lo = __shfl_sync(FULL, glo, i), hi = __shfl_sync(FULL, ghi, i);
      float h0 = __shfl_sync(FULL, g0, i), h1 = __shfl_sync(FULL, g1, i), h2 = __shfl_sync(FULL, g2, i);
      if ((hi >> lane) & 1u) {{
        const float* J = HJ + (c0 + i) * 3 * HK + __popc(lo) + __popc(hi & ((1u << lane) - 1u));
        acc1 += h0 * J[0] + h1 * J[HK] + h2 * J[2 * HK];
      }}
    }}
#endif
  }}
#endif
  PCLK(24, tg0);
  float gd = 0.f;
  if (i0 < NV) {{
    float jtf = sV[V_JTF + i0] + acc0;
    sV[V_JTF + i0] = jtf;
    float g = sV[V_MA + i0] - QS0 - jtf;
    sV[V_GRAD + i0] = g;
    gd += g * g;
  }}
  if (i1 < NV) {{
    float jtf = sV[V_JTF + i1] + acc1;
    sV[V_JTF + i1] = jtf;
    float g = sV[V_MA + i1] - QS1 - jtf;
    sV[V_GRAD + i1] = g;
    gd += g * g;
  }}
  const float grad_dot = wsum(gd);
  MARK(1);
  if (opt_iterations == 0) break;
  if (!first) {{
    niter++;
#if PROF  // (slot 23: why the loop ended, 1 alpha 0, 2 improvement, 3 gradient, 4 cap, 5 decrement)
#define WHY(c) do {{ if (lane == 0) prof_out.data[(size_t)w * prof_out.shape[1] + 23] = (c); }} while (0)
#else
#define WHY(c) do {{}} while (0)
#endif
    if (UNI(alpha == 0.f)) {{ WHY(1); break; }}
    if (UNI(improvement > 0.f && scale * improvement < tol)) {{ WHY(2); break; }}
    if (UNI(scale * sqrtf(grad_dot) < tol)) {{ WHY(3); break; }}
    if (niter >= opt_iterations) {{
      WHY(4);
      if (OVF_IT && lane == 0) atomicOr(&overflow_io.data[w], OVF_IT);  // (as solver._solve: the cap without convergence)
      break;
    }}
  }}

  float x0, x1;
#if XINV  // X = H^-1 in sL (symmetric, lower triangle): o[j] = X v_j, v_0 the gradient, v_j > 0 in sbx (stride XCW)
#define XMV(NQ) do {{ \
  _Pragma("unroll") for (int j = 0; j <= (NQ); j++) {{ o0[j] = 0.f; o1[j] = 0.f; }} \
  _Pragma("unroll 5") for (int m = 0; m < NV; m++) {{ \
    const float xa = sL[m <= i0 ? TRI(i0, m) : TRI(m, i0)]; \
    const float xb = i1 < NV ? sL[m <= i1 ? TRI(i1, m) : TRI(m, i1)] : 0.f; \
    _Pragma("unroll") for (int j = 0; j <= (NQ); j++) {{ \
      const float vm = j == 0 ? sV[V_GRAD + m] : sbx[XCW * (j - 1) + m]; \
      o0[j] += xa * vm; \
      o1[j] += xb * vm; \
    }} \
  }} \
}} while (0)
#endif
#if CAP
  // H differs from the factored H0 by the rows whose quadratic membership changed since: up to KCAP of them, the
  // direction from H0's factor by the capacitance (Woodbury) form, k + 1 right-hand sides per triangular solve
  int refactor = first, capdone = 0;
  {{
    unsigned cq = 0u;
#pragma unroll
    for (int t = 0; t < RT; t++) {{
      const int r = lane + 32 * t;
      if (r < nefc && ZGET(r) == S_QUAD) cq |= 1u << t;
    }}
    const unsigned df = cq ^ h0q;
    unsigned qb[RT];
    int nq = 0;
#pragma unroll
    for (int t = 0; t < RT; t++) {{
      qb[t] = __ballot_sync(FULL, (df >> t) & 1u);
      nq += __popc(qb[t]);
    }}
    if (nq > KCAP) refactor = 1;
#if ELL  // (cone blocks move with every step, and their rows change as frame blocks: refactor)
    {{
      int cch = 0;
#pragma unroll
      for (int t = 0; t < RT; t++) {{
        const int r = lane + 32 * t;
        if (((df >> t) & 1u) && r < nefc && ELLC(r)) cch = 1;
      }}
      if (__any_sync(FULL, cch) || ncone || fcone) refactor = 1;
    }}
#endif
    if (!refactor && nq > 0) {{
#if PROF  // (slots 20, 21, 22: the vectors, the forward solves, the capacitance)
#define CSUB(sl) do {{ __syncwarp(); long long _t = clock64(); if (lane == 0) prof_out.data[(size_t)w * prof_out.shape[1] + (sl)] += _t - tc; tc = _t; }} while (0)
      long long tc = clock64();
#else
#define CSUB(sl) do {{}} while (0)
#endif
      float cx0[KCAP + 1], cx1[KCAP + 1], sg[KCAP + 1];
      cx0[0] = i0 < NV ? sV[V_GRAD + i0] : 0.f;
      cx1[0] = i1 < NV ? sV[V_GRAD + i1] : 0.f;
      sg[0] = 0.f;
#pragma unroll
      for (int j = 1; j <= KCAP; j++) {{
        cx0[j] = 0.f;
        cx1[j] = 0.f;
        sg[j] = 0.f;
        if (j <= nq) {{
          int r = -1;
#pragma unroll
          for (int t = 0; t < RT; t++)
            if (r < 0 && qb[t]) {{ r = __ffs(qb[t]) - 1 + 32 * t; qb[t] &= qb[t] - 1; }}
          sg[j] = ZGET(r) == S_QUAD ? 1.f : -1.f;
          const float sd = sqrtf(DR(r));
          const int mp = sMap[r];
          if (mp < 0) {{
            const int dof = sDof(r);
            const float v = sd * sCoef(r);
            if (lane == (dof & 31)) {{
              if (dof < 32) cx0[j] = v;
              else cx1[j] = v;
            }}
          }} else {{
            const float4 m = META(mp);
            const unsigned long long mk = MASK(mp);
            const int q = r - (int)m.x;
            float a0 = 1.f, a1 = 0.f, a2 = 0.f;
            if (!PYR(m)) {{
              a0 = q == 0 ? 1.f : 0.f;
              a1 = q == 1 ? 1.f : 0.f;
              a2 = q == 2 ? 1.f : 0.f;
            }} else if ((int)m.y > 1) {{
              if (q < 2) a1 = (q & 1) ? -m.z : m.z;
              else a2 = (q & 1) ? -m.w : m.w;
            }}
            const float* J = HJ + 3 * mp * HK;
            if (i0 < NV && ((mk >> i0) & 1ull)) {{
              const int pp = __popcll(mk & ((1ull << i0) - 1ull));
              cx0[j] = sd * (a0 * J[pp] + a1 * J[HK + pp] + a2 * J[2 * HK + pp]);
            }}
            if (i1 < NV && ((mk >> i1) & 1ull)) {{
              const int pp = __popcll(mk & ((1ull << i1) - 1ull));
              cx1[j] = sd * (a0 * J[pp] + a1 * J[HK + pp] + a2 * J[2 * HK + pp]);
            }}
          }}
        }}
      }}
      CSUB(20);
      // per count NQ (compile time: no branches between the right-hand sides, their chains interleave):
      // L0^-1 [g u_1 .. u_NQ] (unused columns zero), the capacitance S = diag(s) + V'V (unused: identity) and
      // V'y on every lane, S t = V'y by LDL' in registers, y - V t
#if TBLK  // (MJW_CN_TBLK: 4 columns per step, the 4x4 diagonal block solved on every lane: one shuffle round trip per block)
#define CAPFWD(NQ) \
  _Pragma("unroll 1") for (int kt = 0; kt < NVH; kt += 4) {{ \
    float ib[4], lb[6], l0q[4], l1q[4]; \
    _Pragma("unroll") for (int q = 0; q < 4; q++) {{ \
      ib[q] = kt + q < NVH ? __shfl_sync(FULL, id0, (kt + q) & 31) : 0.f; \
      l0q[q] = (i0 > kt + 3 && i0 < NV && kt + q < NVH) ? sL[TRI(i0, kt + q)] : 0.f; \
      l1q[q] = (i1 < NV && kt + q < NVH) ? sL[TRI(i1, kt + q)] : 0.f; \
    }} \
    lb[0] = kt + 1 < NVH ? sL[TRI(kt + 1, kt)] : 0.f; \
    lb[1] = kt + 2 < NVH ? sL[TRI(kt + 2, kt)] : 0.f; \
    lb[2] = kt + 2 < NVH ? sL[TRI(kt + 2, kt + 1)] : 0.f; \
    lb[3] = kt + 3 < NVH ? sL[TRI(kt + 3, kt)] : 0.f; \
    lb[4] = kt + 3 < NVH ? sL[TRI(kt + 3, kt + 1)] : 0.f; \
    lb[5] = kt + 3 < NVH ? sL[TRI(kt + 3, kt + 2)] : 0.f; \
    const int ql = i0 - kt; \
    _Pragma("unroll") for (int j = 0; j <= (NQ); j++) {{ \
      float bq[4]; \
      _Pragma("unroll") for (int q = 0; q < 4; q++) bq[q] = __shfl_sync(FULL, cx0[j], (kt + q) & 31); \
      const float x0 = bq[0] * ib[0]; \
      const float x1 = (bq[1] - lb[0] * x0) * ib[1]; \
      const float x2 = (bq[2] - lb[1] * x0 - lb[2] * x1) * ib[2]; \
      const float x3 = (bq[3] - lb[3] * x0 - lb[4] * x1 - lb[5] * x2) * ib[3]; \
      const float xs = ql == 0 ? x0 : (ql == 1 ? x1 : (ql == 2 ? x2 : x3)); \
      cx0[j] = (ql >= 0 && ql < 4) ? xs : cx0[j] - (l0q[0] * x0 + l0q[1] * x1 + l0q[2] * x2 + l0q[3] * x3); \
      cx1[j] -= l1q[0] * x0 + l1q[1] * x1 + l1q[2] * x2 + l1q[3] * x3; \
    }} \
  }}
#else
#if CAPU == 4
#define CAPFWD_PRAGMA _Pragma("unroll 4")
#elif CAPU == 8
#define CAPFWD_PRAGMA _Pragma("unroll 8")
#elif CAPU == 0
#define CAPFWD_PRAGMA _Pragma("unroll")
#else
#define CAPFWD_PRAGMA _Pragma("unroll 1")
#endif
#define CAPFWD(NQ) \
  CAPFWD_PRAGMA for (int k = 0; k < (NV < 32 ? NV : 32); k++) {{ \
    const float l0 = (i0 > k && i0 < NV) ? sL[TRI(i0, k)] : 0.f; \
    const float l1 = i1 < NV ? sL[TRI(i1, k)] : 0.f; \
    _Pragma("unroll") for (int j = 0; j <= (NQ); j++) {{ \
      const float xk = __shfl_sync(FULL, cx0[j] * id0, k); \
      cx0[j] = i0 == k ? xk : cx0[j] - l0 * xk; \
      cx1[j] -= l1 * xk; \
    }} \
  }}
#endif
#define CAPSOLVE(NQ) do {{ \
  CAPFWD(NQ) \
  _Pragma("unroll 1") for (int k = 32; k < NV; k++) {{ \
    const float l1 = (i1 > k && i1 < NV) ? sL[TRI(i1, k)] : 0.f; \
    _Pragma("unroll") for (int j = 0; j <= (NQ); j++) {{ \
      const float xk = __shfl_sync(FULL, cx1[j] * id1, k - 32); \
      cx1[j] = i1 == k ? xk : cx1[j] - l1 * xk; \
    }} \
  }} \
  CSUB(21); \
  y0 = cx0[0]; \
  y1 = cx1[0]; \
  float Sm[(NQ) * ((NQ) + 1) / 2], cv[NQ]; \
  _Pragma("unroll") for (int a = 0; a < (NQ); a++) {{ \
    cv[a] = wsum(cx0[a + 1] * cx0[0] + cx1[a + 1] * cx1[0]); \
    _Pragma("unroll") for (int b = 0; b <= a; b++) \
      Sm[TRI(a, b)] = wsum(cx0[a + 1] * cx0[b + 1] + cx1[a + 1] * cx1[b + 1]) + (a == b ? sg[a + 1] : 0.f); \
  }} \
  _Pragma("unroll") for (int q = 0; q < (NQ); q++) {{ \
    const float piv = Sm[TRI(q, q)]; \
    bad |= !(fabsf(piv) > CAPMIN); \
    const float ip = RCP_(piv); \
    _Pragma("unroll") for (int a = q + 1; a < (NQ); a++) {{ \
      const float f = Sm[TRI(a, q)] * ip; \
      _Pragma("unroll") for (int b = q + 1; b <= a; b++) Sm[TRI(a, b)] -= f * Sm[TRI(b, q)]; \
      cv[a] -= f * cv[q]; \
    }} \
    _Pragma("unroll") for (int a = q + 1; a < (NQ); a++) Sm[TRI(a, q)] *= ip; \
    cv[q] *= ip; \
  }} \
  _Pragma("unroll") for (int qb2 = 0; qb2 < (NQ); qb2++) {{ \
    const int q = (NQ) - 1 - qb2; \
    _Pragma("unroll") for (int a = q + 1; a < (NQ); a++) cv[q] -= Sm[TRI(a, q)] * cv[a]; \
  }} \
  _Pragma("unroll") for (int j = 0; j < (NQ); j++) {{ \
    y0 -= cx0[j + 1] * cv[j]; \
    y1 -= cx1[j + 1] * cv[j]; \
  }} \
}} while (0)
#if XINV
#undef CAPSOLVE
#define CAPSOLVE(NQ) do {{ \
  float o0[(NQ) + 1], o1[(NQ) + 1]; \
  XMV(NQ); \
  CSUB(21); \
  y0 = o0[0]; \
  y1 = o1[0]; \
  float Sm[(NQ) * ((NQ) + 1) / 2], cv[NQ]; \
  _Pragma("unroll") for (int a = 0; a < (NQ); a++) {{ \
    cv[a] = wsum(cx0[a + 1] * o0[0] + cx1[a + 1] * o1[0]); \
    _Pragma("unroll") for (int b = 0; b <= a; b++) \
      Sm[TRI(a, b)] = wsum(cx0[a + 1] * o0[b + 1] + cx1[a + 1] * o1[b + 1]) + (a == b ? sg[a + 1] : 0.f); \
  }} \
  _Pragma("unroll") for (int q = 0; q < (NQ); q++) {{ \
    const float piv = Sm[TRI(q, q)]; \
    bad |= !(fabsf(piv) > CAPMIN); \
    const float ip = RCP_(piv); \
    _Pragma("unroll") for (int a = q + 1; a < (NQ); a++) {{ \
      const float f = Sm[TRI(a, q)] * ip; \
      _Pragma("unroll") for (int b = q + 1; b <= a; b++) Sm[TRI(a, b)] -= f * Sm[TRI(b, q)]; \
      cv[a] -= f * cv[q]; \
    }} \
    _Pragma("unroll") for (int a = q + 1; a < (NQ); a++) Sm[TRI(a, q)] *= ip; \
    cv[q] *= ip; \
  }} \
  _Pragma("unroll") for (int qb2 = 0; qb2 < (NQ); qb2++) {{ \
    const int q = (NQ) - 1 - qb2; \
    _Pragma("unroll") for (int a = q + 1; a < (NQ); a++) cv[q] -= Sm[TRI(a, q)] * cv[a]; \
  }} \
  _Pragma("unroll") for (int j = 0; j < (NQ); j++) {{ \
    y0 -= o0[j + 1] * cv[j]; \
    y1 -= o1[j + 1] * cv[j]; \
  }} \
}} while (0)
#pragma unroll
      for (int j = 1; j <= KCAP; j++) {{
        sbx[XCW * (j - 1) + lane] = cx0[j];
        if (lane < XCW - 32) sbx[XCW * (j - 1) + 32 + lane] = cx1[j];
      }}
      __syncwarp();
#endif
      int bad = 0;
      float y0, y1;
#pragma unroll
      for (int j = 1; j <= KCAP; j++)
        if (j > nq) sg[j] = 1.f;
#if CAPDISP == 0  // (one body for every count: less code, fewer instruction-cache misses)
      CAPSOLVE(KCAP);
#elif CAPDISP == 1
      if (nq <= 2) CAPSOLVE(2);
      else CAPSOLVE(KCAP);
#else
      if (nq <= 1) CAPSOLVE(1);
#if KCAP >= 2
      else if (nq <= 2) CAPSOLVE(2);
#endif
#if KCAP > 4
      else if (nq <= 4) CAPSOLVE(4);
#endif
#if KCAP > 2
      else CAPSOLVE(KCAP);
#endif
#endif
#undef CAPSOLVE
      bad = __any_sync(FULL, bad);
      CSUB(22);
#undef CSUB
      if (!bad) {{
        MARK(2);
#if !XINV
        // L0^-T: the tail rows' columns, then the head's
        for (int kb = NV - 1; kb >= 32; kb--) {{
          const float xk = __shfl_sync(FULL, y1 * id1, kb - 32);
          if (i1 == kb) y1 = xk;
          else if (i1 < kb) y1 -= sL[TRI(kb, i1)] * xk;
          y0 -= sL[TRI(kb, i0)] * xk;
        }}
#if TBLK
        BWDSOLVE(y0, NVH)
#else
#if BPF
        {{
          float ln = lane < NVH - 1 ? sL[TRI(NVH - 1, lane)] : 0.f;
#pragma unroll 1
          for (int kb = NVH - 1; kb >= 0; kb--) {{
            const float lk = ln;
            ln = (kb > 0 && lane < kb - 1) ? sL[TRI(kb - 1, lane)] : 0.f;
            const float xk = __shfl_sync(FULL, y0 * id0, kb);
            if (lane == kb) y0 = xk;
            else if (lane < kb) y0 -= lk * xk;
          }}
        }}
#else
#if BROLL
#pragma unroll BROLL
#endif
        for (int kb = (NV < 32 ? NV : 32) - 1; kb >= 0; kb--) {{
          const float xk = __shfl_sync(FULL, y0 * id0, kb);
          if (lane == kb) y0 = xk;
          else if (lane < kb) y0 -= sL[TRI(kb, lane)] * xk;
        }}
#endif
#endif
#endif
        x0 = y0;
        x1 = y1;
        capdone = 1;
#if PROF
        if (lane == 0) prof_out.data[(size_t)w * prof_out.shape[1] + 18] += 1;
#endif
        MARK(3);
      }} else
        refactor = 1;
      __syncwarp();
    }}
    if (refactor) h0q = cq;  // (the refactorization below factors the current zones' H)
#if ELL
    if (refactor) fcone = ncone;
#endif
  }}
  if (UNI(refactor)) {{
#elif UPD
  // H changes only with the rows entering / leaving the quadratic zone: few of them, rank-1 updates of the factor
  // (additions first), else (or when a downdate loses too much: r^2 <= UPD_EPS L_kk^2) assembly and factorization
  int refactor = first;
  {{
    unsigned qb[RT];
    int nq = 0;
#pragma unroll
    for (int t = 0; t < RT; t++) {{
      qb[t] = __ballot_sync(FULL, (qf >> t) & 1u);
      nq += __popc(qb[t]);
    }}
#if !STALE
    if (!first && nq > KUPD) refactor = 1;
#endif
#if STALE  // experiment: up to STALE rows changed, the last factor stays (inexact Newton, exact gradient and line search)
    if (!first && nq > STALE) refactor = 1;
#if PROF
    if (lane == 0 && !first && nq > 0 && nq <= STALE) prof_out.data[(size_t)w * prof_out.shape[1] + 18] += 1;
#endif
#endif
#if KUPD > 0
    if (!first && nq > 0 && nq <= KUPD) {{
      // the changed rows' vectors sqrt(D) j (additions first), then all of them in one wavefront over the columns:
      // vector j at column k - j (independent rotations per step; vector j - 1 left column k a step earlier)
      unsigned ab[RT], rb[RT];
#pragma unroll
      for (int t = 0; t < RT; t++) {{
        const int r = lane + 32 * t;
        const unsigned q = __ballot_sync(FULL, r < nefc && ZGET(r) == S_QUAD);
        ab[t] = qb[t] & q;
        rb[t] = qb[t] & ~q;
      }}
      float u0[KUPD], u1[KUPD];
      unsigned down = 0u;
#pragma unroll
      for (int j = 0; j < KUPD; j++) {{
        u0[j] = 0.f;
        u1[j] = 0.f;
        if (j < nq) {{
          int r = -1;
#pragma unroll
          for (int t = 0; t < RT; t++)
            if (r < 0 && ab[t]) {{ r = __ffs(ab[t]) - 1 + 32 * t; ab[t] &= ab[t] - 1; }}
          if (r < 0) {{
            down |= 1u << j;
#pragma unroll
            for (int t = 0; t < RT; t++)
              if (r < 0 && rb[t]) {{ r = __ffs(rb[t]) - 1 + 32 * t; rb[t] &= rb[t] - 1; }}
          }}
          const float sd = sqrtf(DR(r));
          const int mp = sMap[r];
          if (mp < 0) {{
            const int dof = sDof(r);
            if (lane == (dof & 31)) {{
              if (dof < 32) u0[j] = sd;
              else u1[j] = sd;
            }}
          }} else {{
            const float4 m = META(mp);
            const unsigned long long mk = MASK(mp);
            const int q = r - (int)m.x;
            float a0 = 1.f, a1 = 0.f, a2 = 0.f;
            if (!PYR(m)) {{
              a0 = q == 0 ? 1.f : 0.f;
              a1 = q == 1 ? 1.f : 0.f;
              a2 = q == 2 ? 1.f : 0.f;
            }} else if ((int)m.y > 1) {{
              if (q < 2) a1 = (q & 1) ? -m.z : m.z;
              else a2 = (q & 1) ? -m.w : m.w;
            }}
            const float* J = HJ + 3 * mp * HK;
            if (i0 < NV && ((mk >> i0) & 1ull)) {{
              const int p = __popcll(mk & ((1ull << i0) - 1ull));
              u0[j] = sd * (a0 * J[p] + a1 * J[HK + p] + a2 * J[2 * HK + p]);
            }}
            if (i1 < NV && ((mk >> i1) & 1ull)) {{
              const int p = __popcll(mk & ((1ull << i1) - 1ull));
              u1[j] = sd * (a0 * J[p] + a1 * J[HK + p] + a2 * J[2 * HK + p]);
            }}
          }}
        }}
      }}
      int bad = 0;
{UPDSWEEP}
      const int ok = !__any_sync(FULL, bad);
      if (!ok) refactor = 1;
#if PROF
      if (lane == 0) prof_out.data[(size_t)w * prof_out.shape[1] + (ok ? 18 : 19)] += 1;
#endif
      __syncwarp();
      MARK(2);
    }}
#endif
  }}
  if (UNI(refactor)) {{
#else
  if (UNI(changed || first)) {{
#endif
#if PROF
    {{  // (slot 16: rows that changed zone over the refactorizations after the first, 17: those with at most 2)
      const int tc = __reduce_add_sync(FULL, nchg);
      if (lane == 0) {{
        prof_out.data[(size_t)w * prof_out.shape[1] + 8] += 1;
        if (!first) {{
          prof_out.data[(size_t)w * prof_out.shape[1] + 16] += tc;
          prof_out.data[(size_t)w * prof_out.shape[1] + 17] += tc <= 2;
        }}
      }}
    }}
#endif
#if PROF
    long long ts = clock64();
#endif
    // H = M + the quadratic rows: single-entry rows on the diagonal, contacts per support group
#if SPARSEM
    for (int e = lane; e < NTRI / 4; e += 32) reinterpret_cast<float4*>(sL)[e] = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int e = 4 * (NTRI / 4) + lane; e < NTRI; e += 32) sL[e] = 0.f;
    __syncwarp();
    for (int k = lane; k < M_in.shape[1]; k += 32) {{
      const int p = madr_tri_d.data[k];
      sL[p < 0 ? -1 - p : p] = sM[k];
    }}
#elif VEC4
    for (int e = lane; e < NTRI / 4; e += 32) reinterpret_cast<float4*>(sL)[e] = reinterpret_cast<const float4*>(sM)[e];
    for (int e = 4 * (NTRI / 4) + lane; e < NTRI; e += 32) sL[e] = sM[e];
#else
    for (int e = lane; e < NTRI; e += 32) sL[e] = sM[e];
#endif
    __syncwarp();
    SUBMARK(12);
    for (int t = 0; t < RT && 32 * t < nefc; t++) {{
      int r = lane + 32 * t;
      unsigned bits = __ballot_sync(FULL, r < nefc && sMap[r] < 0 && ZGET(r) == S_QUAD);
      if (lane == 0)
        while (bits) {{
          int rr = __ffs(bits) - 1 + 32 * t;
          bits &= bits - 1;
          float cf = sCoef(rr);
          int de = TRI(sDof(rr), sDof(rr));
          sL[de] += DR(rr) * cf * cf;
        }}
    }}
    __syncwarp();
    SUBMARK(13);
    for (int hc0 = 0; hc0 < ncw; hc0 += 32) {{
      int hc = hc0 + lane;
      float k0 = 0.f, k1 = 0.f, k2 = 0.f, k3 = 0.f, k4 = 0.f;
#if DIR
      float k5 = 0.f;
#else
      const float k5 = 0.f;
#endif
      unsigned long long hm = 0ull;
#if DIR
      if (hc < ncw) {{
        float kk[6];
#if ELL
        ell_block(hc, kk);
#else
        dir_block(hc, kk);
#endif
        k0 = kk[0]; k1 = kk[1]; k2 = kk[2]; k3 = kk[3]; k4 = kk[4]; k5 = kk[5];
        hm = MASK(hc);
      }}
      if (0) {{
#else
      if (hc < ncw) {{
#endif
        float4 m = META(hc);
        int r0 = (int)m.x, nr = (int)m.y;
        float d0 = ZGET(r0) == S_QUAD ? DR(r0) : 0.f;
        float d1 = nr > 1 && ZGET(r0 + 1) == S_QUAD ? DR(r0 + 1) : 0.f;
        float d2 = nr > 2 && ZGET(r0 + 2) == S_QUAD ? DR(r0 + 2) : 0.f;
        float d3 = nr > 3 && ZGET(r0 + 3) == S_QUAD ? DR(r0 + 3) : 0.f;
        k0 = d0 + d1 + d2 + d3;
        k1 = m.z * (d0 - d1);
        k2 = m.z * m.z * (d0 + d1);
        k3 = m.w * (d2 - d3);
        k4 = m.w * m.w * (d2 + d3);
        hm = MASK(hc);
      }}
      SUBMARK(14);
      bool hact = k0 != 0.f || (DIR && (k2 != 0.f || k4 != 0.f));  // (DIR: any of the rows)
      unsigned grp = __match_any_sync(FULL, hact ? hm : ~0ull - (unsigned long long)lane);
      for (unsigned lead = __ballot_sync(FULL, hact && __ffs(grp) - 1 == lane); lead; lead &= lead - 1) {{
        int hgl = __ffs(lead) - 1;
        unsigned gm = __ballot_sync(FULL, (grp >> hgl) & 1u);  // (a vote: uniform)
        unsigned long long mk = (unsigned long long)__shfl_sync(FULL, (unsigned)(hm >> 32), hgl) << 32 |
                                __shfl_sync(FULL, (unsigned)hm, hgl);
        int nsup = UNI_INT(__popcll(mk), 7), npairs = nsup * (nsup + 1) / 2;
        for (int dd = lane; dd < NV; dd += 32)  // the support's dofs, ascending
          if ((mk >> dd) & 1ull) sGd[__popcll(mk & ((1ull << dd) - 1ull))] = (unsigned char)dd;
#if HSET
        float hs[3 * HSLOT];
#pragma unroll
        for (int jj = 0; jj < 3 * HSLOT; jj++) hs[jj] = 0.f;
#else
        float hv[HPAIRS];
#pragma unroll
        for (int jj = 0; jj < HPAIRS; jj++) hv[jj] = 0.f;
#endif
        // the member's J rows: lane k < 32 holds entry k, loaded one member ahead (hides the L2 latency
        // behind the previous member's pairs); entries past 32 load in place
        float pjn = 0.f, pj1 = 0.f, pj2 = 0.f;
        if (PREFETCH && lane < nsup) {{
          const float* J = HJ + (hc0 + __ffs(gm) - 1) * 3 * HK;
          pjn = J[lane];
          pj1 = J[HK + lane];
          pj2 = J[2 * HK + lane];
        }}
        for (; gm; ) {{
          int ci = __ffs(gm) - 1;
          gm &= gm - 1;
          float q0 = __shfl_sync(FULL, k0, ci), q1 = __shfl_sync(FULL, k1, ci), q2 = __shfl_sync(FULL, k2, ci);
          float q3 = __shfl_sync(FULL, k3, ci), q4 = __shfl_sync(FULL, k4, ci);
#if ELL
          const float q5 = __shfl_sync(FULL, k5, ci);  // (the tangents' coupling: 0 for pyramids)
#else
          const float q5 = 0.f;
#endif
          const float* J = HJ + (hc0 + ci) * 3 * HK;
#if HSET && HSHFL
#if !PREFETCH
          if (lane < nsup) {{
            pjn = J[lane];
            pj1 = J[HK + lane];
            pj2 = J[2 * HK + lane];
          }}
#endif
          const float cjn = pjn, cj1 = pj1, cj2 = pj2;  // this member's entry lane (lanes < nsup)
          if (PREFETCH && gm && lane < nsup) {{  // the next member's entries
            const float* Jn = HJ + (hc0 + __ffs(gm) - 1) * 3 * HK;
            pjn = Jn[lane];
            pj1 = Jn[HK + lane];
            pj2 = Jn[2 * HK + lane];
          }}
          const int nset = cHcnt[nsup];
#pragma unroll
          for (int s = 0; s < HSLOT; s++) {{
            if (32 * s >= nset) break;  // (uniform)
            int b = (rSet[s] >> 24) & 31;
            float jb0 = __shfl_sync(FULL, cjn, b), jb1 = __shfl_sync(FULL, cj1, b), jb2 = __shfl_sync(FULL, cj2, b);
            float g0 = q0 * jb0 + q1 * jb1 + q3 * jb2, g1 = q1 * jb0 + q2 * jb1 + q5 * jb2, g2 = q3 * jb0 + q5 * jb1 + q4 * jb2;
#pragma unroll
            for (int t = 0; t < 3; t++) {{
              int a = (rSet[s] >> (8 * t)) & 255;
              float ja0 = __shfl_sync(FULL, cjn, a & 31), ja1 = __shfl_sync(FULL, cj1, a & 31), ja2 = __shfl_sync(FULL, cj2, a & 31);
              if (a < nsup && (rSet[s] >> 24) < nsup) hs[3 * s + t] += ja0 * g0 + ja1 * g1 + ja2 * g2;
            }}
          }}
          (void)J;
#else
          __syncwarp();
          for (int k = lane; k < nsup; k += 32) {{  // the member's J (and G = C J for the pair layout)
            float jn = pjn, j1 = pj1, j2 = pj2;
            if (k >= 32) {{
              jn = J[k];
              j1 = J[HK + k];
              j2 = J[2 * HK + k];
            }}
            sGJ[k] = jn;
            sGJ[HK + k] = j1;
            sGJ[2 * HK + k] = j2;
#if !HSET
            sGJ[3 * HK + k] = q0 * jn + q1 * j1 + q3 * j2;
            sGJ[4 * HK + k] = q1 * jn + q2 * j1 + q5 * j2;
            sGJ[5 * HK + k] = q3 * jn + q5 * j1 + q4 * j2;
#endif
          }}
          __syncwarp();
          if (gm && lane < nsup) {{  // the next member's entries
            const float* Jn = HJ + (hc0 + __ffs(gm) - 1) * 3 * HK;
            pjn = Jn[lane];
            pj1 = Jn[HK + lane];
            pj2 = Jn[2 * HK + lane];
          }}
#endif
#if HSET && !HSHFL
#pragma unroll
          for (int s = 0; s < HSLOT; s++) {{
            int b = rSet[s] >> 24;
            if (b < nsup) {{
              float jb0 = sGJ[b], jb1 = sGJ[HK + b], jb2 = sGJ[2 * HK + b];
              float g0 = q0 * jb0 + q1 * jb1 + q3 * jb2, g1 = q1 * jb0 + q2 * jb1 + q5 * jb2, g2 = q3 * jb0 + q5 * jb1 + q4 * jb2;
#pragma unroll
              for (int t = 0; t < 3; t++) {{
                int a = (rSet[s] >> (8 * t)) & 255;
                if (a < nsup) hs[3 * s + t] += sGJ[a] * g0 + sGJ[HK + a] * g1 + sGJ[2 * HK + a] * g2;
              }}
            }}
          }}
#elif !HSET
#pragma unroll
          for (int jj = 0; jj < HPAIRS; jj++) {{
            int q = lane + 32 * jj;
            if (q < npairs) {{
              int pp = PAIR(jj, q), pa = pp & 255, pb = pp >> 8;
              hv[jj] += sGJ[pa] * sGJ[3 * HK + pb] + sGJ[HK + pa] * sGJ[4 * HK + pb] + sGJ[2 * HK + pa] * sGJ[5 * HK + pb];
            }}
          }}
#endif
        }}
#if HSET
#pragma unroll
        for (int s = 0; s < HSLOT; s++) {{
          int b = rSet[s] >> 24;
          if (b < nsup) {{
#pragma unroll
            for (int t = 0; t < 3; t++) {{
              int a = (rSet[s] >> (8 * t)) & 255;
              if (a < nsup) sL[TRI(sGd[a], sGd[b])] += hs[3 * s + t];
            }}
          }}
        }}
#else
#pragma unroll
        for (int jj = 0; jj < HPAIRS; jj++) {{
          int q = lane + 32 * jj;
          if (q < npairs) {{
            int pp = PAIR(jj, q);
            int he = TRI(sGd[pp & 255], sGd[pp >> 8]);
            sL[he] += hv[jj];
          }}
        }}
#endif
        __syncwarp();
      }}
    }}
#if ELL
    cone_hess();
#endif
    SUBMARK(15);
    MARK(2);
#if XINV
    {{
      // P1: X = H^-1 into sL. Jacobi scaling (unit diagonal: every sweep pivot d <= 1, so the pivot row's
      // a + c (1/d - 1) loses nothing), then the symmetric sweep over full rows in registers (lane r: row r < 32
      // with its tail columns; the tail block on every lane); X = -S A S
      float ar[NV], tb[NT][NT], st[NT];
      const float s0 = rsqrtf(fmaxf(sL[TRI(lane, lane)], MINVAL));
#pragma unroll
      for (int t = 0; t < NT; t++) st[t] = rsqrtf(fmaxf(sL[TRI(32 + t, 32 + t)], MINVAL));
#pragma unroll
      for (int j = 0; j < 32; j++) {{
        const float sj = __shfl_sync(FULL, s0, j);
        ar[j] = sL[j <= lane ? TRI(lane, j) : TRI(j, lane)] * (s0 * sj);
      }}
#pragma unroll
      for (int t = 0; t < NT; t++) {{
        ar[32 + t] = sL[TRI(32 + t, lane)] * (s0 * st[t]);
#pragma unroll
        for (int u = 0; u <= t; u++) tb[t][u] = tb[u][t] = sL[TRI(32 + t, 32 + u)] * (st[t] * st[u]);
      }}
      __syncwarp();
#pragma unroll
      for (int k = 0; k < NV; k++) {{
        float* c = sbx + (k & 1) * XCW;
        c[lane] = ar[k];
        if (k < 32 && lane == k) {{
#pragma unroll
          for (int t = 0; t < NT; t++) c[32 + t] = ar[32 + t];
        }}
        __syncwarp();
        float cv[XCW];
#pragma unroll
        for (int q = 0; q < XCW / 4; q++) {{
          const float4 v = *reinterpret_cast<const float4*>(&c[4 * q]);
          cv[4 * q] = v.x; cv[4 * q + 1] = v.y; cv[4 * q + 2] = v.z; cv[4 * q + 3] = v.w;
        }}
        if (k >= 32) {{
#pragma unroll
          for (int u = 0; u < NT; u++) cv[32 + u] = tb[u][k - 32];
        }}
        const float id = RCP_(fmaxf(cv[k], MINVAL));
        const float aik = ar[k];
        const bool piv = k < 32 && lane == k;
        const float f = piv ? id - 1.f : -aik * id;
#pragma unroll
        for (int j = 0; j < NV; j++)
          if (j != k) ar[j] = fmaf(cv[j], f, ar[j]);
        ar[k] = piv ? -id : aik * id;
        if (k < 32) {{
#pragma unroll
          for (int t = 0; t < NT; t++) {{
            const float ct = cv[32 + t] * id;
#pragma unroll
            for (int u = 0; u < NT; u++) tb[t][u] = fmaf(-ct, cv[32 + u], tb[t][u]);
          }}
        }} else {{
          const int pp = k - 32;
          float cp[NT];
#pragma unroll
          for (int u = 0; u < NT; u++) cp[u] = tb[u][pp];
#pragma unroll
          for (int t = 0; t < NT; t++)
#pragma unroll
            for (int u = 0; u < NT; u++)
              if (t != pp && u != pp) tb[t][u] = fmaf(-cp[t] * id, cp[u], tb[t][u]);
#pragma unroll
          for (int u = 0; u < NT; u++)
            if (u != pp) tb[pp][u] = tb[u][pp] = cp[u] * id;
          tb[pp][pp] = -id;
        }}
      }}
#pragma unroll
      for (int j = 0; j < 32; j++) {{
        const float sj = __shfl_sync(FULL, s0, j);
        if (j <= lane) sL[TRI(lane, j)] = -ar[j] * (s0 * sj);
      }}
#pragma unroll
      for (int t = 0; t < NT; t++) {{
        sL[TRI(32 + t, lane)] = -ar[32 + t] * (s0 * st[t]);
        if (lane == 0) {{
#pragma unroll
          for (int u = 0; u <= t; u++) sL[TRI(32 + t, 32 + u)] = -tb[t][u] * (st[t] * st[u]);
        }}
      }}
      __syncwarp();
      float o0[1], o1[1];
      XMV(0);
      x0 = o0[0];
      x1 = i1 < NV ? o1[0] : 0.f;
    }}
    MARK(3);
#else
    // factorization in registers (lane r: row r < NH, shifted left one entry per step; the NT tail rows
    // transposed, their own block on every lane; column k broadcast through sbx), with the forward solve
    float win[NH];
#pragma unroll
    for (int m = 0; m < NH; m++) win[m] = m <= lane && lane < NH ? sL[TRI(lane, m)] : 0.f;
#if TROW  // (a long tail: lane t holds tail row t's block row and right-hand side instead of every lane the block)
    float T[NT1], tbr[NT1], btr = lane < NT ? sV[V_GRAD + NH + lane] : 0.f;
#pragma unroll
    for (int tt = 0; tt < NT; tt++) {{
      T[tt] = lane < NH ? sL[TRI(NH + tt, lane)] : 0.f;
      tbr[tt] = lane < NT && tt <= lane ? sL[TRI(NH + lane, NH + tt)] : 0.f;
    }}
#else
    float T[NT1], TB[NTB1], bt[NT1];
#pragma unroll
    for (int tt = 0; tt < NT; tt++) {{
      T[tt] = lane < NH ? sL[TRI(NH + tt, lane)] : 0.f;
      bt[tt] = sV[V_GRAD + NH + tt];
#pragma unroll
      for (int tu = 0; tu <= tt; tu++) TB[TRI(tt, tu)] = sL[TRI(NH + tt, NH + tu)];
    }}
#endif
    float y = lane < NH ? sV[V_GRAD + lane] : 0.f;
    __syncwarp();
    float dn = win[0];
#if FPAIR
    // two columns per step: both pivots, the y and tail entries by shuffles, every lane derives column k + 1's
    // multipliers itself; one broadcast round trip and a rank-2 window update per pair
#pragma unroll
    for (int seg = 0; seg < NH / FSEG; seg++)
#pragma unroll 1
    for (int k = seg * FSEG; k < (seg + 1) * FSEG; k += 2) {{
#define WB2 (NH - 2 - seg * FSEG)
      const int bo = ((k >> 1) & 1) * 64;
      const float dk = __shfl_sync(FULL, win[0], k);
      const float ak1 = __shfl_sync(FULL, win[0], k + 1);
      const float dk1 = __shfl_sync(FULL, win[1], k + 1);
      const float yk = __shfl_sync(FULL, y, k), yk1 = __shfl_sync(FULL, y, k + 1);
      float lt0[NT1], lt1[NT1];
#pragma unroll
      for (int tt = 0; tt < NT; tt++) {{
        lt0[tt] = __shfl_sync(FULL, T[tt], k);
        lt1[tt] = __shfl_sync(FULL, T[tt], k + 1);
      }}
      const float inv0 = RSQ_(fmaxf(dk, MINVAL));
      const float l10 = ak1 * inv0;
      const float inv1 = RSQ_(fmaxf(dk1 - l10 * l10, MINVAL));
      const float y0k = yk * inv0;
      const float y1k = (yk1 - l10 * y0k) * inv1;
#pragma unroll
      for (int tt = 0; tt < NT; tt++) {{
        lt0[tt] *= inv0;
        lt1[tt] = (lt1[tt] - lt0[tt] * l10) * inv1;
      }}
      const float l0 = lane > k && lane < NH ? win[0] * inv0 : 0.f;
      const float l1 = lane > k + 1 && lane < NH ? (win[1] - l0 * l10) * inv1 : 0.f;
      if (lane > k && lane < NH) sL[TRI(lane, k)] = l0;
      if (lane > k + 1 && lane < NH) {{
        sL[TRI(lane, k + 1)] = l1;
        sbx[bo + lane - k - 2] = l0;
        sbx[bo + 32 + lane - k - 2] = l1;
      }}
      // (selects, not branches: lanes k and k + 1 take the pivots' values)
      const bool p0 = lane == k, p1 = lane == k + 1;
      id0 = p0 ? inv0 : (p1 ? inv1 : id0);
      y = p0 ? y0k : (p1 ? y1k : y - (l0 * y0k + l1 * y1k));
      float a0 = 0.f, a1 = 0.f;  // (this lane's tail row's multipliers)
      if (lane < NT) {{
        a0 = lt0[0];
        a1 = lt1[0];
#pragma unroll
        for (int tt = 1; tt < NT; tt++)
          if (lane == tt) {{ a0 = lt0[tt]; a1 = lt1[tt]; }}
        sL[TRI(NH + lane, k)] = a0;
        sL[TRI(NH + lane, k + 1)] = a1;
      }}
#pragma unroll
      for (int tt = 0; tt < NT; tt++) {{
        T[tt] = p0 ? lt0[tt] : (p1 ? lt1[tt] : T[tt] - (lt0[tt] * l0 + lt1[tt] * l1));
#if TROW  // (lane t: its tail row's block entries and right-hand side)
        if (tt <= lane) tbr[tt] -= a0 * lt0[tt] + a1 * lt1[tt];
#else
        bt[tt] -= lt0[tt] * y0k + lt1[tt] * y1k;
#pragma unroll
        for (int tu = 0; tu <= tt; tu++) TB[TRI(tt, tu)] -= lt0[tt] * lt0[tu] + lt1[tt] * lt1[tu];
#endif
      }}
#if TROW
      btr -= a0 * y0k + a1 * y1k;
#endif
      __syncwarp();
#pragma unroll
      for (int grp = 0; grp < (NH + 1) / 4; grp++) {{
        if (4 * grp >= WB2) break;
        const float4 c = *reinterpret_cast<const float4*>(&sbx[bo + 4 * grp]);
        const float4 e = *reinterpret_cast<const float4*>(&sbx[bo + 32 + 4 * grp]);
        const float cc[4] = {{c.x, c.y, c.z, c.w}}, ee[4] = {{e.x, e.y, e.z, e.w}};
#pragma unroll
        for (int jj = 0; jj < 4; jj++)
          if (4 * grp + jj < WB2) win[4 * grp + jj] = win[4 * grp + jj + 2] - l0 * cc[jj] - l1 * ee[jj];
      }}
    }}
#undef WB2
#else
#if FSEG  // (segments of FSEG columns, each with a compile-time window bound: FSHRINK's saving, less code)
#pragma unroll
    for (int seg = 0; seg < (NH + FSEG - 1) / FSEG; seg++)
#pragma unroll 1
    for (int k = seg * FSEG; k < ((seg + 1) * FSEG < NH ? (seg + 1) * FSEG : NH); k++) {{
#define WBOUND (NH - 1 - seg * FSEG)
#else
#if FSHRINK  // (compile-time columns: the window updates past the head block's last column drop out)
#pragma unroll
#define WBOUND (NH - 1 - k)
#else
#define WBOUND (NH - 1)
#endif
    for (int k = 0; k < NH; k++) {{
#endif
      const int bo = (k & 1) * (HS + 32);
      float dkk = fmaxf(__shfl_sync(FULL, dn, k), MINVAL);
      float inv = RSQ_(dkk);
      float l = 0.f;
      if (lane > k && lane < NH) {{
        l = win[0] * inv;
        sL[TRI(lane, k)] = l;
        sbx[bo + HS + lane - k - 1] = l;
      }}
      if (lane == k) {{
        id0 = inv;
        y *= inv;
        sbx[bo + NT] = y;
#pragma unroll
        for (int tt = 0; tt < NT; tt++) {{
          float lt = T[tt] * inv;
          T[tt] = lt;
          sL[TRI(NH + tt, k)] = lt;
          sbx[bo + tt] = lt;
        }}
      }}
#if NH > 1
      dn = win[1] - l * l;
#endif
#if FSHFL  // (the next step's multiplier column entry by shuffle: the broadcast below leaves the critical path)
      const float l1 = __shfl_sync(FULL, l, (k + 1) & 31);
#endif
      __syncwarp();
#if TROW
      {{
        const float yk = sbx[bo + NT];
        y -= l * yk;
        const float myl = lane < NT ? sbx[bo + lane] : 0.f;  // (this lane's tail row's multiplier)
        btr -= myl * yk;
#pragma unroll
        for (int tt = 0; tt < NT; tt++) {{
          const float h = sbx[bo + tt];
          T[tt] -= h * l;
          tbr[tt] -= tt <= lane ? myl * h : 0.f;
        }}
      }}
#else
      float hdr[HS];
#pragma unroll
      for (int hv = 0; hv < HV; hv++) {{
        float4 c4 = *reinterpret_cast<const float4*>(&sbx[bo + 4 * hv]);
        hdr[4 * hv] = c4.x; hdr[4 * hv + 1] = c4.y; hdr[4 * hv + 2] = c4.z; hdr[4 * hv + 3] = c4.w;
      }}
      float yk = hdr[NT];
      y -= l * yk;
#pragma unroll
      for (int tt = 0; tt < NT; tt++) {{
        T[tt] -= hdr[tt] * l;
        bt[tt] -= hdr[tt] * yk;
#pragma unroll
        for (int tu = 0; tu <= tt; tu++) TB[TRI(tt, tu)] -= hdr[tt] * hdr[tu];
      }}
#endif
#if FSHFL
      const float w0 = win[1] - l * l1;
#endif
#pragma unroll
      for (int grp = 0; grp < (NH + 2) / 4; grp++) {{
        if (4 * grp >= WBOUND) break;  // (window entries m >= NH - 1 - k: columns past the head)
        float4 c = *reinterpret_cast<const float4*>(&sbx[bo + HS + 4 * grp]);
        float cc[4] = {{c.x, c.y, c.z, c.w}};
#pragma unroll
        for (int jj = 0; jj < 4; jj++)
          if (4 * grp + jj < WBOUND && !(FSHFL && grp == 0 && jj == 0))
            win[4 * grp + jj] = win[4 * grp + jj + 1] - l * cc[jj];
      }}
#if FSHFL
      win[0] = w0;
#endif
      win[NH - 1] = 0.f;
    }}
#undef WBOUND
#endif
#if TROW
    // the tail block: lane t its row; right-looking, the column through sbx; forward and backward
    __syncwarp();
#pragma unroll
    for (int k = 0; k < NT; k++) {{
      const float inv = RSQ_(fmaxf(__shfl_sync(FULL, tbr[k], k), MINVAL));
      const float lk = lane > k && lane < NT ? tbr[k] * inv : 0.f;
      if (lane > k && lane < NT) sL[TRI(NH + lane, NH + k)] = lk;
      if (lane == k) {{ id1 = inv; btr *= inv; }}
      const float yk = __shfl_sync(FULL, btr, k);
      btr -= lk * yk;
      sbx[lane] = lk;
      __syncwarp();
#pragma unroll
      for (int u = k + 1; u < NT; u++) tbr[u] -= u <= lane ? lk * sbx[u] : 0.f;
      __syncwarp();
    }}
    for (int kb = NT - 1; kb >= 0; kb--) {{
      const float xk = __shfl_sync(FULL, btr * id1, kb);
      if (lane == kb) btr = xk;
      else if (lane < kb) btr -= sL[TRI(NH + kb, NH + lane)] * xk;
    }}
#pragma unroll
    for (int tt = 0; tt < NT; tt++) y -= T[tt] * __shfl_sync(FULL, btr, tt);
#else
    // the tail block (every lane), forward and backward
    float xt[NT1];
#pragma unroll
    for (int tt = 0; tt < NT; tt++) {{
      float isq = RSQ_(fmaxf(TB[TRI(tt, tt)], MINVAL));
      if (lane == tt) id1 = isq;
#pragma unroll
      for (int tv = tt + 1; tv < NT; tv++) {{
        float lv = TB[TRI(tv, tt)] * isq;
        TB[TRI(tv, tt)] = lv;
        if (lane == 0) sL[TRI(NH + tv, NH + tt)] = lv;
      }}
#pragma unroll
      for (int tv = tt + 1; tv < NT; tv++)
#pragma unroll
        for (int tu = tt + 1; tu <= tv; tu++) TB[TRI(tv, tu)] -= TB[TRI(tv, tt)] * TB[TRI(tu, tt)];
      float yt = bt[tt];
#pragma unroll
      for (int tu = 0; tu < tt; tu++) yt -= TB[TRI(tt, tu)] * xt[tu];
      xt[tt] = yt * isq;
      bt[tt] = isq;
    }}
#pragma unroll
    for (int ttb = 0; ttb < NT; ttb++) {{
      int tt = NT - 1 - ttb;
      float xv = xt[tt];
#pragma unroll
      for (int tv = tt + 1; tv < NT; tv++) xv -= TB[TRI(tv, tt)] * xt[tv];
      xt[tt] = xv * bt[tt];
    }}
#pragma unroll
    for (int tt = 0; tt < NT; tt++) y -= T[tt] * xt[tt];
#endif
    __syncwarp();
#if TBLK
    BWDSOLVE(y, NH)
#else
#if BPF  // (MJW_CN_BPF: rolled, the next row's entry loaded a step ahead: less code, the load off the chain)
    {{
      float ln = lane < NH - 1 ? sL[TRI(NH - 1, lane)] : 0.f;
#pragma unroll 1
      for (int kb = NH - 1; kb >= 0; kb--) {{
        const float lk = ln;
        ln = (kb > 0 && lane < kb - 1) ? sL[TRI(kb - 1, lane)] : 0.f;
        const float xk = __shfl_sync(FULL, y * id0, kb);
        if (lane == kb) y = xk;
        else if (lane < kb) y -= lk * xk;
      }}
    }}
#else
#if BROLL
#pragma unroll BROLL
#endif
    for (int kb = NH - 1; kb >= 0; kb--) {{
      float xk = __shfl_sync(FULL, y * id0, kb);
      if (lane == kb) y = xk;
      else if (lane < kb) y -= sL[TRI(kb, lane)] * xk;
    }}
#endif
#endif
    x0 = lane < NH ? y : 0.f;
#if TROW
    x1 = lane < NT ? btr : 0.f;
#else
    x1 = 0.f;
#pragma unroll
    for (int tt = 0; tt < NT; tt++)
      if (lane == tt) x1 = xt[tt];
#endif
    __syncwarp();
    MARK(3);
#endif
  }} else
#if CAP
  if (!capdone)
#endif
  {{
    // unchanged zones: the same H, reuse its factor
#if XINV
    float o0[1], o1[1];
    XMV(0);
    x0 = o0[0];
    x1 = i1 < NV ? o1[0] : 0.f;
#else
    x0 = i0 < NV ? sV[V_GRAD + i0] : 0.f;
    x1 = i1 < NV ? sV[V_GRAD + i1] : 0.f;
    for (int k = 0; k < NV; k++) {{
      float xk = k < 32 ? __shfl_sync(FULL, x0 * id0, k) : __shfl_sync(FULL, x1 * id1, k - 32);
      if (i0 > k && i0 < NV) x0 -= sL[TRI(i0, k)] * xk;
      if (i1 > k && i1 < NV) x1 -= sL[TRI(i1, k)] * xk;
      if (i0 == k) x0 = xk;
      if (i1 == k) x1 = xk;
    }}
    for (int kb = NV - 1; kb >= 0; kb--) {{
      float xk = kb < 32 ? __shfl_sync(FULL, x0 * id0, kb) : __shfl_sync(FULL, x1 * id1, kb - 32);
      if (i0 < kb) x0 -= sL[TRI(kb, i0)] * xk;
      if (i1 < kb) x1 -= sL[TRI(kb, i1)] * xk;
      if (i0 == kb) x0 = xk;
      if (i1 == kb) x1 = xk;
    }}
#endif
    MARK(3);
  }}
  float dec = 0.f, sn = 0.f;
  if (i0 < NV) {{ sV[V_P + i0] = -x0; dec += sV[V_GRAD + i0] * x0; sn += x0 * x0; }}
  if (i1 < NV) {{ sV[V_P + i1] = -x1; dec += sV[V_GRAD + i1] * x1; sn += x1 * x1; }}
  const float decrement = wsum(dec);
  const float snorm = sqrtf(wsum(sn));
  MARK(4);
  // (CERT: as MuJoCo C, a converged warm start stops before the first line search: decrement and gradient)
  if (UNI((!first || (CERT && scale * sqrtf(grad_dot) < tol)) && scale * 0.5f * decrement < tol)) {{ WHY(first ? 7 : 5); break; }}
  first = 0;
  __syncwarp();
#if ROT
 }}
#endif

  // line search setup: M p, J p, the quadratic terms along p
#if PROF
  long long tm0 = clock64();
#endif
  if (PREF & 1) prefetch_records();  // (the M p product hides their latency before J p reads them)
  matvec(V_P, V_MP);
#if PROF
  PCLK(25, tm0);
  long long tj0 = clock64();
#endif
  rows_jv(V_P);
  PCLK(26, tj0);
#if ROT
  if (initp) {{  // (the entry pass: Ma = M qacc, Jar = J qacc - aref)
    for (int i = lane; i < NV; i += 32) sV[V_MA + i] = sV[V_MP + i];
    for (int r = lane; r < nefc; r += 32) {{
      JARW(r, JVR(r) - AREF[r]);
      ZSET(r, -1);
    }}
    __syncwarp();
    initp = 0;
    continue;
  }}
#endif
  float lg1 = 0.f, lg2 = 0.f;
  for (int i = lane; i < NV; i += 32) {{
    float p = sV[V_P + i];
    lg1 += p * (sV[V_MA + i] - (i == i0 ? QS0 : QS1));
    lg2 += 0.5f * p * sV[V_MP + i];
  }}
  float rx[RT], rj[RT], rD[RT];
#pragma unroll
  for (int t = 0; t < RT; t++) {{
    int r = lane + 32 * t;
    rx[t] = rj[t] = rD[t] = 0.f;
    if (r < nefc) {{
      rx[t] = JARR(r);
      rj[t] = JVR(r);
      rD[t] = DR(r);
      if (r < ne) {{  // equality rows: always quadratic, part of the Gauss term
        float jvD = rj[t] * rD[t];
        lg1 += jvD * rx[t];
        lg2 += 0.5f * rj[t] * jvD;
      }}
    }}
  }}
  const float qa1 = wsum(lg1), qa2 = wsum(lg2);
#if ELL  // (the lane's cone rows as bits, and its first cone's terms along p: the searches' evaluations reuse them)
  unsigned ellm = 0u, ellh = 0u;
  int tc = -1;
  EllC ec;
#pragma unroll
  for (int t = 0; t < RT; t++) {{
    const int r = lane + 32 * t;
    if (r < nefc && ELLC(r)) {{
      ellm |= 1u << t;
      if (ELLH(r)) {{
        ellh |= 1u << t;
        if (tc < 0) {{ tc = t; ell_pre(sMap[r], ec); }}
      }}
    }}
  }}
#endif
  MARK(5);
  if (PREF & 4) prefetch_records();  // (for the next iteration's J' f, during the line search)
  // exact line search: 1-D Newton with bisection fallback on the bracket, stopping when a Newton step
  // kept every row on its piece
  float alpha_ls = 0.f, a_lo = 0.f, a_hi = 1.0e30f, d0 = 0.f;
  float wprev = 1.0e30f, f_lo = 0.f, f_hi = 0.f;
  int side = 0;
  int zprev = 0, newton = 0;
  // (solver._linesearch's stop: the slope within tol * ls_tolerance * |p| / scale, or its rounding noise)
  const float gtol = tol * ls_tol * snorm / scale;
  float gtol_acc = gtol;
  int nev = 0;
#if LSF
  float dcl = 0.f, alpha_ev = -1.f;
#endif
#if LSC
  // (no evaluation at alpha 0: the zones there are the stored ones, the slope is -decrement, and for the Newton
  // direction of this zone set the curvature is +decrement: the first trial is alpha 1)
  int zs[RT];
  float fz[RT];
  int k0 = 0;
#if CONVX
  int ls_acc1 = 0;
#endif
  if ((LSC & 1) && UNI(-decrement < 0.f)) {{
#pragma unroll
    for (int t = 0; t < RT; t++) {{
      const int r = lane + 32 * t;
      if (r >= ne && r < nefc) zprev |= ZGET(r) << (3 * t);
    }}
    d0 = -decrement;
    alpha_ls = 1.f;
    newton = 1;
    k0 = 1;
  }}
  for (int k = k0; k <= LS_MAX; k++) {{
#else
  for (int k = 0; k <= LS_MAX; k++) {{
#endif
    float fd = 0.f, fdd = 0.f, fa = 0.f;
    int z = 0, curved = 0;
#if LSF
    dcl = 0.f;
    alpha_ev = alpha_ls;
#endif
#pragma unroll
    for (int t = 0; t < RT; t++) {{
      int r = lane + 32 * t;
#if ELL
      if ((ellm >> t) & 1u) {{  // (a cone's cost on its first row; not piecewise quadratic in the cone zone)
        if ((ellh >> t) & 1u) {{
          int st;
          const float3 e = t == tc ? ell_eval(ec, alpha_ls, st) : ell_ls(sMap[r], alpha_ls, st);
          z |= st << (3 * t);
          curved |= st == S_CONE;
          fd += e.y;
          fa += fabsf(e.y);
          fdd += e.z;
        }}
        continue;
      }}
#endif
      if (r >= ne && r < nefc) {{
        float ds, dd;
        const int kr = kind(r);
        int s = piece(rx[t] + alpha_ls * rj[t], rD[t], FLR(r, kr), kr, ds, dd);
#if LSF  // (the cost change at every evaluation, as main's search: no pass after it)
        dcl += dcost(rx[t], alpha_ls * rj[t], rD[t], FLR(r, kr), kr);
#endif
        z |= s << (3 * t);
        fd += ds * rj[t];
        fa += fabsf(ds * rj[t]);
        fdd += dd * rj[t] * rj[t];
#if LSC & 2
        zs[t] = s;
        fz[t] = -ds;
#endif
      }}
    }}
    if (__all_sync(FULL, newton && z == zprev && !curved)) {{
#if CONVX
      ls_acc1 = k == k0 && k0 == 1;  // (alpha 1 kept every row on its piece: the zone set's exact minimizer)
#endif
      break;
    }}
    if (++nev > lsmax) {{  // (as solver._linesearch: ls_iterations evaluations without convergence)
      if (OVF_LS && lane == 0) atomicOr(&overflow_io.data[w], OVF_LS);
      break;
    }}
    fd = wsum(fd) + qa1 + 2.f * qa2 * alpha_ls;
    fdd = wsum(fdd) + 2.f * qa2;
    if (nev == 1) {{  // (the slope sums' float32 rounding noise, as solver._linesearch's: below it is not descent)
      gtol_acc = fmaxf(gtol, NOISE_EPS * (wsum(fa) + fabsf(qa1) + fabsf(2.f * qa2 * alpha_ls)));
    }}
    if (k == 0) {{
      d0 = fd;
      if (UNI(d0 >= 0.f)) break;
    }}
    if (UNI(fabsf(fd) < gtol_acc)) break;
    if (fd < 0.f) {{ a_lo = alpha_ls; f_lo = fd; f_hi *= side < 0 ? 0.5f : 1.f; side = -1; }}
    else {{ a_hi = alpha_ls; f_hi = fd; f_lo *= side > 0 ? 0.5f : 1.f; side = 1; }}
    float nx = alpha_ls - FDIV_(fd, fmaxf(fdd, MINVAL));
    newton = nx > a_lo && nx < a_hi;
    // (curved cone zones: Newton can stall at one end of the bracket; when the last step did not halve it,
    // regula falsi on the bracket's slopes, Illinois-weighted)
    if (ELL && __any_sync(FULL, curved) && a_hi < 1.0e29f && a_hi - a_lo > 0.5f * wprev) {{
      newton = 0;
      const float sx = a_lo - f_lo * (a_hi - a_lo) / fmaxf(f_hi - f_lo, MINVAL);
      if (sx > a_lo && sx < a_hi) nx = sx;
      else nx = 0.5f * (a_lo + a_hi);
    }} else if (!newton) nx = a_hi < 1.0e29f ? 0.5f * (a_lo + a_hi) : 2.f * fmaxf(alpha_ls, 1.0e-6f);
    wprev = a_hi < 1.0e29f ? a_hi - a_lo : 1.0e30f;
    if (ELL && UNI(nx == alpha_ls)) break;  // (the bracket below float resolution, e.g. at a sharp cone zone change)
    zprev = z;
    alpha_ls = nx;
  }}
#if PROF
  if (lane == 0 && prof_out.shape[1] > 30) prof_out.data[(size_t)w * prof_out.shape[1] + 30] += nev;
#endif
  MARK(6);
  float dc = 0.f;
#if LSC & 4  // (one pass after the line search: the cost change, and the zones and forces at the new point)
  int zn4[RT];
  float fn4[RT];
#endif
#if LSF && !(LSC & 4)
  if (UNI(alpha_ev == alpha_ls)) dc = dcl;  // (the search ended on an evaluated point)
  else
#endif
#pragma unroll
  for (int t = 0; t < RT; t++) {{
    int r = lane + 32 * t;
#if ELL
    if ((ellm >> t) & 1u) {{
      if ((ellh >> t) & 1u) {{
        int st;
        dc += (t == tc ? ell_eval(ec, alpha_ls, st) : ell_ls(sMap[r], alpha_ls, st)).x;
      }}
      continue;
    }}
#endif
    if (r >= ne && r < nefc) {{
      int kr = kind(r);
      float fl = FLR(r, kr);
      dc += dcost(rx[t], alpha_ls * rj[t], rD[t], fl, kr);
#if LSC & 4
      float ds4, dd4;
      zn4[t] = piece(rx[t] + alpha_ls * rj[t], rD[t], fl, kr, ds4, dd4);
      fn4[t] = -ds4;
#endif
    }}
#if LSC & 4
    else if (r < ne) {{  // (equality rows: quadratic)
      zn4[t] = S_QUAD;
      fn4[t] = -rD[t] * (rx[t] + alpha_ls * rj[t]);
    }}
#endif
  }}
  improvement = -(wsum(dc) + qa1 * alpha_ls + qa2 * alpha_ls * alpha_ls);
  alpha = alpha_ls;
  if (!(improvement > 0.f)) {{  // (also NaN)
    alpha = 0.f;
    improvement = 0.f;
  }}
  for (int i = lane; i < NV; i += 32) {{
    sV[V_QACC + i] += alpha * sV[V_P + i];
    sV[V_MA + i] += alpha * sV[V_MP + i];
  }}
#if LSC & 4
  if (UNI(alpha > 0.f)) {{  // (alpha = alpha_ls: the new point's zones and forces from the pass above)
    c_chg = 0;
    c_nchg = 0;
    c_qf = 0u;
#pragma unroll
    for (int t = 0; t < RT; t++) {{
      const int r = lane + 32 * t;
      if (r < nefc) {{
        JARW(r, rx[t] + alpha * rj[t]);
        const int zo = ZGET(r);
        if (zn4[t] != zo) {{ c_chg = 1; c_nchg++; }}
        if ((zn4[t] == S_QUAD) != (zo == S_QUAD)) c_qf |= 1u << t;
        ZSET(r, zn4[t]);
        JVW(r, fn4[t]);
      }}
    }}
    zvalid = 1;
  }}
#else
#pragma unroll
  for (int t = 0; t < RT; t++) {{
    int r = lane + 32 * t;
    if (r < nefc) JARW(r, rx[t] + alpha * rj[t]);
  }}
#endif
#if CONVX
  convx = ls_acc1 && alpha == 1.f;
#endif
#if (LSC & 2) && !(LSC & 4)
  if (UNI(alpha > 0.f && alpha == alpha_ls && (k0 == 1 || alpha_ls != 0.f))) {{  // (the last evaluation was at alpha)
    c_chg = 0;
    c_nchg = 0;
    c_qf = 0u;
#pragma unroll
    for (int t = 0; t < RT; t++) {{
      const int r = lane + 32 * t;
      if (r < nefc) {{
        int zn;
        float fn;
        if (r < ne) {{  // (equality rows: quadratic, not in the line search's loop)
          zn = S_QUAD;
          fn = -rD[t] * (rx[t] + alpha * rj[t]);
        }} else {{
          zn = zs[t];
          fn = fz[t];
        }}
        const int zo = ZGET(r);
        if (zn != zo) {{ c_chg = 1; c_nchg++; }}
        if ((zn == S_QUAD) != (zo == S_QUAD)) c_qf |= 1u << t;
        ZSET(r, zn);
        JVW(r, fn);
      }}
    }}
    zvalid = 1;
  }}
#endif
  __syncwarp();
  MARK(7);
}}

// outputs
#if MBACK && MSCAT && !MGLOBAL && !SPARSEM  // (M rewritten from shared: recent in L2 for implicitfast, not a DRAM read)
{{
  float* Mo = (float*)Mw;
  for (int k = lane; k < M_in.shape[1]; k += 32) {{
    const int p = madr_tri_d.data[k];
    Mo[k] = sM[p < 0 ? -1 - p : p];
  }}
}}
#endif
for (int i = lane; i < NV; i += 32) {{
  ROW(float, qacc_out, w)[i] = sV[V_QACC + i];
#if WARMOUT && WEXT  // (extrapolated from the last two qaccs: MJW_CN_WEXT)
  {{
    const float e = sV[V_QACC + i], pr = ROW(float, qprev_io, w)[i];
    ROW(float, qprev_io, w)[i] = e;
    ROW(float, qacc_warmstart_in, w)[i] = e + WEXTB * (e - pr);
  }}
#elif WARMOUT  // (this step's warmstart copy: _advance skips it; read above by this world only)
  ROW(float, qacc_warmstart_in, w)[i] = sV[V_QACC + i];
#endif
  ROW(float, efc_Ma_out, w)[i] = sV[V_MA + i];
#if !LEANOUT
#if GALIAS  // (every exit follows a gradient: J'f = Ma - qfrc_smooth - grad)
  ROW(float, qfrc_constraint_out, w)[i] = sV[V_MA + i] - QSM[i] - sV[V_GRAD + i];
#else
  ROW(float, qfrc_constraint_out, w)[i] = sV[V_JTF + i];
#endif
#endif
}}
#if !LEANOUT  // (solver_cn.lean_out: nothing reads the constraint forces and states)
int* ST = ROW(int, efc_state_out, w);
float* FO = ROW(float, efc_force_out, w);
for (int r = lane; r < nefc; r += 32) {{
  float ds, dd;
#if ELL
  if (sMap[r] >= 0) {{
    float f;
    ST[r] = ell_row(r, sMap[r], JARR(r), DR(r), f);
    FO[r] = f;
    continue;
  }}
#endif
  ST[r] = piece(JARR(r), DR(r), FL[r], kind(r), ds, dd);
  FO[r] = -ds;
}}
#endif
if (lane == 0) solver_niter_out.data[w] = niter;
#if TAIL
{{  // implicitfast (forward._implicitfast_fused_launch) into qvel_next / qpos_next: (M - h qDeriv) qacc' = M qacc
  const float dt = AT1(float, opt_timestep, w % opt_timestep.shape[0]);
  for (int e = lane; e < NTRI; e += 32) sL[e] = 0.f;
  __syncwarp();
#if TACT
  for (int a = lane; a < vel_in.shape[1]; a += 32) {{
    float vel = AT(float, vel_in, w, a);
    if (vel != 0.f) {{
      int rownnz = AT(int, moment_rownnz_in, w, a), rowadr = AT(int, moment_rowadr_in, w, a);
      for (int i = 0; i < rownnz; i++) {{
        float mi = AT(float, actuator_moment_in, w, rowadr + i);
        int dofi = AT(int, moment_colind_in, w, rowadr + i);
        for (int j = 0; j <= i; j++) {{
          float mj = AT(float, actuator_moment_in, w, rowadr + j);
          int dofj = AT(int, moment_colind_in, w, rowadr + j);
          if (mi != 0.f && mj != 0.f && AT(int, M_elemid, dofi, dofj) >= 0)
            atomicAdd(&sL[TRI(max(dofi, dofj), min(dofi, dofj))], mi * mj * vel);
        }}
      }}
    }}
  }}
  __syncwarp();
#endif
  for (int e = lane; e < NTRI; e += 32) sL[e] = sM[e] - dt * sL[e];  // (sM: zero off the sparsity of M)
#if TDAMP
  __syncwarp();
  for (int i = lane; i < NV; i += 32) {{  // + h (damping derivative) on the diagonal (util_misc.dof_damping_total)
    int jnt = AT1(int, dof_jntid, i), act = AT1(int, jnt_actuatorid, jnt);
    float damping = 0.f, p0 = 0.f, p1 = 0.f;
    for (int k = act >= 0 ? act : 0; k < (act >= 0 ? act + 1 : (act < -1 ? actuator_trntype.shape[0] : 0)); k++) {{
      if (act < -1) {{
        int tt = AT1(int, actuator_trntype, k);
        if (AT1(int, actuator_trnid, k) != jnt || !(tt == TRN_JOINT || tt == TRN_JOINTINPARENT)) continue;
      }}
      float gear = AT(float, actuator_gear, w % actuator_gear.shape[0], k);
      float g2 = gear * gear;
      damping += AT(float, actuator_damping, w % actuator_damping.shape[0], k) * g2;
      const float* dp = &AT(float, actuator_dampingpoly, w % actuator_dampingpoly.shape[0], k);
      p0 += dp[0] * g2;
      p1 += dp[1] * g2;
    }}
    damping += AT(float, dof_damping, w % dof_damping.shape[0], i);
    const float* dq = &AT(float, dof_dampingpoly, w % dof_dampingpoly.shape[0], i);
    p0 += dq[0];
    p1 += dq[1];
    float x = fabsf(AT(float, qvel_in, w, i));
    sL[TRI(i, i)] += dt * (damping + 2.f * p0 * x + 3.f * p1 * x * x);
  }}
#endif
  float* sy = sV + V_GRAD;
  for (int i = lane; i < NV; i += 32) sy[i] = sV[V_MA + i];
  __syncwarp();
  float id0 = 1.f, id1 = 1.f, x0, x1;
  {{
{TAILFACTOR}
  }}
  if (lane < NH) sy[lane] = x0;
  if (lane < NT) sy[NH + lane] = x1;
  __syncwarp();
#if TEPRE  // (forward.euler's damping solve, (M + h D) qacc_e = M qacc: qacc_e into qvel_next, no integration)
  for (int i = lane; i < NV; i += 32) ROW(float, qvel_next_out, w)[i] = sy[i];
  if (0)
#endif
  {{
  float* qvn = ROW(float, qvel_next_out, w);
  for (int i = lane; i < NV; i += 32) qvn[i] = AT(float, qvel_in, w, i) + dt * sy[i];
  float* qp = ROW(float, qpos_next_out, w);
  for (int i = lane; i < qpos_in.shape[1]; i += 32) qp[i] = AT(float, qpos_in, w, i);
  __syncwarp();
  const float* qv = qvn;
  auto quat_integrate = [&](float* q, const float* v) {{
    float n = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    float ax[3] = {{0.f, 0.f, 0.f}};
    if (n > 0.f) {{ ax[0] = v[0] / n; ax[1] = v[1] / n; ax[2] = v[2] / n; }}
    float ang = dt * n, s = sinf(0.5f * ang), c = cosf(0.5f * ang);
    float r[4] = {{c, ax[0] * s, ax[1] * s, ax[2] * s}};
    float qn = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    float u[4] = {{q[0], q[1], q[2], q[3]}};
    if (qn > 0.f) {{ u[0] /= qn; u[1] /= qn; u[2] /= qn; u[3] /= qn; }}
    float o[4] = {{u[0] * r[0] - u[1] * r[1] - u[2] * r[2] - u[3] * r[3], u[0] * r[1] + u[1] * r[0] + u[2] * r[3] - u[3] * r[2],
                  u[0] * r[2] - u[1] * r[3] + u[2] * r[0] + u[3] * r[1], u[0] * r[3] + u[1] * r[2] - u[2] * r[1] + u[3] * r[0]}};
    float on = sqrtf(o[0] * o[0] + o[1] * o[1] + o[2] * o[2] + o[3] * o[3]);
    if (on > 0.f) {{ o[0] /= on; o[1] /= on; o[2] /= on; o[3] /= on; }}
    q[0] = o[0]; q[1] = o[1]; q[2] = o[2]; q[3] = o[3];
  }};
  for (int jn = lane; jn < jnt_type.shape[0]; jn += 32) {{
    int t = AT1(int, jnt_type, jn), qa = AT1(int, jnt_qposadr, jn), da = AT1(int, jnt_dofadr, jn);
    if (t == J_FREE) {{
      for (int k = 0; k < 3; k++) qp[qa + k] += dt * qv[da + k];
      quat_integrate(qp + qa + 3, qv + da + 3);
    }} else if (t == J_BALL) {{
      quat_integrate(qp + qa, qv + da);
    }} else {{
      qp[qa] += dt * qv[da];
    }}
  }}
  }}
}}
#endif
#if PROF
if (lane == 0) {{
  prof_out.data[(size_t)w * prof_out.shape[1] + 9] = clock64() - t_start;
  prof_out.data[(size_t)w * prof_out.shape[1] + 10] = nefc;
  prof_out.data[(size_t)w * prof_out.shape[1] + 11] = niter;
}}
#endif
#if PWARP
}}  // (the world queue)
#undef wid
if (lane == 0 && atomicAdd(&pw_ctr.data[1], 1) == (int)(gridDim.x * (blockDim.x >> 5)) - 1) {{  // (the last warp out)
  pw_ctr.data[0] = 0;
  pw_ctr.data[1] = 0;
}}
#endif
"""


def _upd_sweep(nv: int, kupd: int) -> str:
  """The rank-1 updates' wavefront, unrolled: vector j at column k = step - j, compile-time k (no branches)."""
  out = []
  for ts in range(nv + kupd - 1):
    for j in range(kupd):
      k = ts - j
      if not 0 <= k < nv:
        continue
      h, kl = ("0", k) if k < 32 else ("1", k - 32)
      out.append(f"""      if ({j} < nq) {{
        const float idk = __shfl_sync(FULL, id{h}, {kl}), vk = __shfl_sync(FULL, u{h}[{j}], {kl});
        const float sg = (down >> {j}) & 1u ? -1.f : 1.f, sn = vk * idk, tq0 = fmaf(sg * sn, sn, 1.f);
        bad |= tq0 <= UPD_EPS;
        const float tq = fmaxf(tq0, UPD_EPS), cinv = rsqrtf(tq), c = tq * cinv, ss = sg * sn;
        if (lane == {kl}) id{h} *= cinv;""")
      for row, u in (("i0", "u0"), ("i1", "u1")):
        if (k < 31 and row == "i0") or (row == "i1" and 32 + 31 > k and nv > 32):
          out.append(f"""        if ({row} > {k} && {row} < NV) {{
          const float ln = fmaf(ss, {u}[{j}], sL[TRI({row}, {k})]) * cinv;
          {u}[{j}] = fmaf(c, {u}[{j}], -sn * ln);
          sL[TRI({row}, {k})] = ln;
        }}""")
      out.append("      }")
  return "\n".join(out)


@cache_kernel
def _solve_cn(
  nv: int,
  njmax: int,
  nr: int,
  hk: int,
  ncs: int,
  warmstart: bool,
  run_qacc_smooth: bool,
  prof: bool = False,
  crows: bool = False,
  tail: int = 0,
  warmout: bool = False,
  sparsem: bool = False,
  nm: int = 0,
  leanout: bool = False,
  maxreg: int = 0,
  jtf2: bool = False,
  qj0: bool = False,
  dofs: bool = False,
  prefb: bool = False,
  pwarp: int = 0,
  pw_stride: int = 0,
  nrs: int = 0,
  ell: int = 0,
  layout: tuple = (),
):
  """tail: bit 0 the implicitfast tail with actuation, bit 1 with dampers (2: neither), 0: none.

  ell (solver_ce): records of rows as they are (1), and elliptic cones (2); no contact rows, geometry or warmstart
  J q variants."""
  assert not (ell and (crows or jtf2 or qj0 or tail)), "solver_cn ELL: frame-row records only"

  npair = hk * (hk + 1) // 2
  nh = min(nv, 32)
  nt = nv - nh
  hv = (nt + 1 + 3) // 4
  pairs = [a | (b << 8) for a in range(hk) for b in range(a + 1)]
  sets = []  # (a0, a1, a2, b): rows a >= b of column b in threes (255: none)
  for b in range(hk):
    rows = list(range(b, hk))
    for i in range(0, len(rows), 3):
      chunk = (rows[i : i + 3] + [255, 255])[:3]
      sets.append(chunk[0] | chunk[1] << 8 | chunk[2] << 16 | b << 24)
  # a set takes part iff its first row is in the support: first rows ascending, so a support of n dofs
  # uses the first sets (one per lane while there are at most 32)
  sets.sort(key=lambda x: (x & 255, x >> 24))
  hslot = (len(sets) + 31) // 32
  hcnt = [sum(1 for x in sets if (x & 255) < n) for n in range(hk + 1)]
  src = _SRC.format(
    CROWS=int(crows),
    TAIL=int(tail > 0),
    WARMOUT=int(warmout),
    WEXT=int(_WEXT != 0.0),
    WEXTB=repr(float(_WEXT)),
    VEC4=int(_VEC4),
    MSCAT=int(_MSCAT),
    TACT=int(tail & 1),
    TDAMP=int((tail >> 1) & 1),
    TEPRE=int((tail >> 3) & 1),
    J_BALL=int(types.JointType.BALL),
    J_FREE=int(types.JointType.FREE),
    TRN_JOINT=int(types.TrnType.JOINT),
    TRN_JOINTINPARENT=int(types.TrnType.JOINTINPARENT),
    TAILFACTOR=_factor_src().replace("{{", "{").replace("}}", "}") if tail else "",
    MINIMP=repr(float(types.MJ_MINIMP)),
    MAXIMP=repr(float(types.MJ_MAXIMP)),
    DSBL_REFSAFE=int(types.DisableBit.REFSAFE),
    CT_PYRAMIDAL=int(types.ConstraintType.CONTACT_PYRAMIDAL),
    CT_FRICTIONLESS=int(types.ConstraintType.CONTACT_FRICTIONLESS),
    MGLOBAL=int(_MGLOBAL),
    HSET=int(_HSET),
    NSET=len(sets),
    HSLOT=hslot,
    HSETS=", ".join(f"{x}u" for x in sets),
    HSHFL=int(_HSHFL and hk <= 32),
    UNROLL=_UNROLL,
    INITOPT=_INITOPT,
    PREFETCH=int(_PREFETCH),
    UNI=int(_UNI),
    HCNT=", ".join(map(str, hcnt)),
    CPAIR=int(_CPAIR),
    PAIRS=", ".join(map(str, pairs)),
    NH=nh,
    NT=nt,
    NT1=max(nt, 1),
    NTB1=max(nt * (nt + 1) // 2, 1),
    TROW=int(nt > _TROW_MIN),
    HV=hv,
    HS=4 * hv,
    PROF=int(prof),
    PROF2=int(os.environ.get("MJW_CN_PROF2") == "1"),
    NV=nv,
    NTRI=nv * (nv + 1) // 2,
    NR=nr,
    RT=nr // 32,
    UPD=int((_UPD >= 0 or _STALE > 0) and _CAP <= 0),
    CAP=int(_CAP > 0 or ell),  # (ELL: its refactor rule lives there)
    KCAP=max(_CAP, 1),
    CAPDISP=int(os.environ.get("MJW_CN_CAPDISP", "2")),
    STALE=_STALE,
    SPAD=int(__import__("os").environ.get("MJW_CN_SPAD", "0")),
    GJALIAS=int(
      __import__("os").environ.get("MJW_CN_GJALIAS", "1") == "1"
      and (nrs or nr) >= max(3 * hk if _HSET else 6 * hk, 2 * (4 * hv + 32))
    ),
    JVG=int(__import__("os").environ.get("MJW_CN_JVG", "0") == "1"),
    FSHFL=int(_FSHFL),
    FSHRINK=int(_FSHRINK),
    FSEG=_FSEG,
    TBLK=int(os.environ.get("MJW_CN_TBLK", "0") == "1"),  # (slower: +5% solve)
    BROLL=int(os.environ.get("MJW_CN_BROLL", "0")),  # (the backward solves' unroll: 0 full)
    BPF=int(os.environ.get("MJW_CN_BPF", "0") == "1"),  # (step +1.5%)
    CAPU=int(os.environ.get("MJW_CN_CAPU", "1")),
    MUNR=int(os.environ.get("MJW_CN_MUNR", "0")),  # (neutral)
    SDD=int(_sdd_on(pwarp)),  # (with GALIAS: 12 worlds per SM at NR 128)
    PREFB=int(prefb),
    GALIAS=int(os.environ.get("MJW_CN_GALIAS", "1") == "1"),
    FLRK=int(os.environ.get("MJW_CN_FLR", "1") == "1"),
    QSR=int(os.environ.get("MJW_CN_QSR", "1") == "1"),
    MV3=int(os.environ.get("MJW_CN_MV3", "7")),  # (1: full unroll, k > 1: unroll k)
    ROT=int(os.environ.get("MJW_CN_ROT", "0") == "1" and not qj0 and not ell),  # (+0.5%)
    DUMMYW=int(_DUMMYW),
    LSC=0 if ell == 2 else int(os.environ.get("MJW_CN_LSC", "1")),
    CONVX=int(os.environ.get("MJW_CN_CONVX", "1") == "1" and os.environ.get("MJW_CN_LSC", "1") != "0" and ell != 2),
    ELL=int(ell == 2),
    DIR=int(ell >= 1),
    S_CONE=int(types.ConstraintState.CONE.value),  # (bit 0: start at alpha 1, bit 1: carry the zones: +2-4%)
    PWARP=pwarp,
    NRS=nrs if nrs else nr,
    PW_STRIDE=pw_stride,
    RSQ=int(os.environ.get("MJW_CN_RSQ", "0") == "1"),  # (neutral)
    HSETG=int(os.environ.get("MJW_CN_HSETG", "1") == "1"),
    XINV=int(os.environ.get("MJW_CN_XINV", "0") == "1" and 32 < nv <= 36),
    FPAIR=int(
      _FPAIR and nv > 32 and _FSEG > 0 and _FSEG % 2 == 0 and 32 % _FSEG == 0
    ),  # (slower: the solve is latency- and register-bound)
    MV2=int(__import__("os").environ.get("MJW_CN_MV2", "0") == "1"),  # (neutral)
    PREF=int(os.environ.get("MJW_CN_PREF", "0")),
    JTF2=int(jtf2 and not _dofl() and os.environ.get("MJW_CN_JTF4", "1") != "1"),
    JTF4=int(jtf2 and not _dofl() and os.environ.get("MJW_CN_JTF4", "1") == "1"),
    DOFL=int(jtf2 and _dofl()),
    DOFR=int(os.environ.get("MJW_CN_DOFR", "0") == "1"),  # (+5%: registers)
    DOFS=int(dofs),
    PW=int(os.environ.get("MJW_CN_PW", "8")),
    JTF3=int(os.environ.get("MJW_CN_JTF3", "0") == "1" and not jtf2),  # (gather 3x slower: shared atomics)
    QJ0=int(qj0),
    GUNC=int(os.environ.get("MJW_CN_GUNC", "1") == "1"),
    JVU=int(os.environ.get("MJW_CN_JVU", "0") == "1"),  # (J p 8.7k -> 9.9k cycles)
    MBACK=int(__import__("os").environ.get("MJW_CN_MBACK", "0") == "1"),  # (solve +4%, implicitfast unchanged)
    JVL=int(__import__("os").environ.get("MJW_CN_JVL", "4")),
    JV4=int(__import__("os").environ.get("MJW_CN_JV4", "1") == "1"),
    SPARSEM=int(sparsem),
    SPMVU=int(os.environ.get("MJW_CN_SPMVU", "0") == "1"),
    LEANOUT=int(leanout),
    NMS=max(4, (nm + 3) // 4 * 4),
    UPDSWEEP=_upd_sweep(nv, _UPD) if _UPD > 0 else "",
    KUPD=max(_UPD, 0),
    UPD_EPS=_UPD_EPS,
    HK=hk,
    NPAIR=npair,
    HPAIRS=(npair + 31) // 32,
    NJ=njmax,
    NJBITS=max(1, njmax.bit_length()),
    HJW=ncs * 3 * hk,
    LS_MAX=_LS_MAX,
    LSF=int(_LSF),
    CERT=int(_CERT),
    OVF_IT=int(types.OverflowType.ITERATIONS) if _OVF else 0,
    OVF_LS=int(types.OverflowType.LS_ITERATIONS) if _OVF else 0,
    WARMSTART=int(warmstart),
    RUN_QS=int(run_qacc_smooth),
    MINVAL=repr(float(types.MJ_MINVAL)),
    S_QUAD=int(types.ConstraintState.QUADRATIC.value),
    S_SAT=int(types.ConstraintState.SATISFIED.value),
    S_LNEG=int(types.ConstraintState.LINEARNEG.value),
    S_LPOS=int(types.ConstraintState.LINEARPOS.value),
  )

  if layout:
    from mujoco_warp._src import kin_cn  # noqa: PLC0415

    src = kin_cn._bake(src, layout)

  @wp.func_native(src)
  def solve_world(
    wid: int,
    opt_tolerance: wp.array[float],
    opt_iterations: int,
    opt_ls_tolerance: wp.array[float],
    opt_ls_iterations: int,
    tri_madr: wp.array[int],
    Mg: wp.array2d[float],
    M_in: wp.array2d[float],
    ne_in: wp.array[int],
    nf_in: wp.array[int],
    nefc_in: wp.array[int],
    efc_J_rownnz_in: wp.array2d[int],
    efc_J_rowadr_in: wp.array2d[int],
    efc_J_colind_in: wp.array3d[int],
    efc_J_in: wp.array3d[float],
    efc_D_in: wp.array2d[float],
    efc_aref_in: wp.array2d[float],
    efc_frictionloss_in: wp.array2d[float],
    hcount_in: wp.array[int],
    hmeta_in: wp.array2d[wp.vec4],
    hmask_in: wp.array2d[wp.uint64],
    hJ_in: wp.array2d[float],
    hncs: int,
    qfrc_smooth_in: wp.array2d[float],
    qacc_warmstart_in: wp.array2d[float],
    qacc_smooth_in: wp.array2d[float],
    qacc_out: wp.array2d[float],
    efc_Ma_out: wp.array2d[float],
    efc_force_out: wp.array2d[float],
    efc_state_out: wp.array2d[int],
    qfrc_constraint_out: wp.array2d[float],
    solver_niter_out: wp.array[int],
    fallback_out: wp.array[int],
    any_fallback_out: wp.array[int],
    order_in: wp.array[int],
    prof_out: wp.array2d[wp.int64],
    hconid_in: wp.array2d[wp.vec4i],
    hab_in: wp.array2d[wp.vec2],
    contact_dist_in: wp.array[float],
    contact_dim_in: wp.array[int],
    contact_includemargin_in: wp.array[float],
    contact_geom_in: wp.array[wp.vec2i],
    contact_pos_in: wp.array[wp.vec3],
    contact_frame_in: wp.array[wp.mat33],
    contact_friction_in: wp.array[types.vec5],
    contact_solref_in: wp.array[wp.vec2],
    contact_solimp_in: wp.array[types.vec5],
    geom_bodyid: wp.array[int],
    body_weldid: wp.array[int],
    body_dofadr: wp.array[int],
    body_dofnum: wp.array[int],
    body_rootid: wp.array[int],
    dof_parentid: wp.array[int],
    body_isdofancestor: wp.array2d[int],
    body_dofmask: wp.array[wp.uint64],
    body_invweight0: wp.array2d[wp.vec2],
    opt_timestep: wp.array[float],
    opt_impratio_invsqrt: wp.array[float],
    rowcode_in: wp.array2d[int],
    hcone_in: wp.array2d[wp.vec4],
    disableflags: int,
    qvel_in: wp.array2d[float],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    efc_type_out: wp.array2d[int],
    efc_id_out: wp.array2d[int],
    efc_pos_out: wp.array2d[float],
    efc_margin_out: wp.array2d[float],
    efc_vel_out: wp.array2d[float],
    efc_Jqvel_out: wp.array2d[float],
    efc_D_out: wp.array2d[float],
    efc_aref_out: wp.array2d[float],
    efc_frictionloss_out: wp.array2d[float],
    jnt_type: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_dofadr: wp.array[int],
    jnt_actuatorid: wp.array[int],
    dof_jntid: wp.array[int],
    dof_damping: wp.array2d[float],
    dof_dampingpoly: wp.array2d[wp.vec2],
    actuator_trntype: wp.array[int],
    actuator_trnid: wp.array[wp.vec2i],
    actuator_damping: wp.array2d[float],
    actuator_dampingpoly: wp.array2d[wp.vec2],
    actuator_gear: wp.array2d[wp.spatial_vector],
    M_elemid: wp.array2d[int],
    moment_rownnz_in: wp.array2d[int],
    moment_rowadr_in: wp.array2d[int],
    moment_colind_in: wp.array2d[int],
    actuator_moment_in: wp.array2d[float],
    vel_in: wp.array2d[float],
    qpos_in: wp.array2d[float],
    qvel_next_out: wp.array2d[float],
    qpos_next_out: wp.array2d[float],
    madr_tri_d: wp.array[int],
    msp_in: wp.array[int],
    hgeo_in: wp.array2d[float],
    hjq_in: wp.array2d[float],
    qprev_io: wp.array2d[float],
    pw_ctr: wp.array[int],
    rowx_io: wp.array2d[float],
    overflow_io: wp.array[int],
  ): ...

  @wp.kernel(
    module="unique",
    enable_backward=False,
    module_options={"fast_math": True, "lineinfo": os.environ.get("MJW_CN_LINEINFO") == "1"},
    **_NOSPEC,
    cuda_max_registers=maxreg or None,
  )
  def kernel(
    opt_tolerance: wp.array[float],
    opt_iterations: int,
    opt_ls_tolerance: wp.array[float],
    opt_ls_iterations: int,
    tri_madr: wp.array[int],
    Mg: wp.array2d[float],
    M_in: wp.array2d[float],
    ne_in: wp.array[int],
    nf_in: wp.array[int],
    nefc_in: wp.array[int],
    efc_J_rownnz_in: wp.array2d[int],
    efc_J_rowadr_in: wp.array2d[int],
    efc_J_colind_in: wp.array3d[int],
    efc_J_in: wp.array3d[float],
    efc_D_in: wp.array2d[float],
    efc_aref_in: wp.array2d[float],
    efc_frictionloss_in: wp.array2d[float],
    hcount_in: wp.array[int],
    hmeta_in: wp.array2d[wp.vec4],
    hmask_in: wp.array2d[wp.uint64],
    hJ_in: wp.array2d[float],
    hncs: int,
    qfrc_smooth_in: wp.array2d[float],
    qacc_warmstart_in: wp.array2d[float],
    qacc_smooth_in: wp.array2d[float],
    qacc_out: wp.array2d[float],
    efc_Ma_out: wp.array2d[float],
    efc_force_out: wp.array2d[float],
    efc_state_out: wp.array2d[int],
    qfrc_constraint_out: wp.array2d[float],
    solver_niter_out: wp.array[int],
    fallback_out: wp.array[int],
    any_fallback_out: wp.array[int],
    order_in: wp.array[int],
    prof_out: wp.array2d[wp.int64],
    hconid_in: wp.array2d[wp.vec4i],
    hab_in: wp.array2d[wp.vec2],
    contact_dist_in: wp.array[float],
    contact_dim_in: wp.array[int],
    contact_includemargin_in: wp.array[float],
    contact_geom_in: wp.array[wp.vec2i],
    contact_pos_in: wp.array[wp.vec3],
    contact_frame_in: wp.array[wp.mat33],
    contact_friction_in: wp.array[types.vec5],
    contact_solref_in: wp.array[wp.vec2],
    contact_solimp_in: wp.array[types.vec5],
    geom_bodyid: wp.array[int],
    body_weldid: wp.array[int],
    body_dofadr: wp.array[int],
    body_dofnum: wp.array[int],
    body_rootid: wp.array[int],
    dof_parentid: wp.array[int],
    body_isdofancestor: wp.array2d[int],
    body_dofmask: wp.array[wp.uint64],
    body_invweight0: wp.array2d[wp.vec2],
    opt_timestep: wp.array[float],
    opt_impratio_invsqrt: wp.array[float],
    rowcode_in: wp.array2d[int],
    hcone_in: wp.array2d[wp.vec4],
    disableflags: int,
    qvel_in: wp.array2d[float],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    efc_type_out: wp.array2d[int],
    efc_id_out: wp.array2d[int],
    efc_pos_out: wp.array2d[float],
    efc_margin_out: wp.array2d[float],
    efc_vel_out: wp.array2d[float],
    efc_Jqvel_out: wp.array2d[float],
    efc_D_out: wp.array2d[float],
    efc_aref_out: wp.array2d[float],
    efc_frictionloss_out: wp.array2d[float],
    jnt_type: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_dofadr: wp.array[int],
    jnt_actuatorid: wp.array[int],
    dof_jntid: wp.array[int],
    dof_damping: wp.array2d[float],
    dof_dampingpoly: wp.array2d[wp.vec2],
    actuator_trntype: wp.array[int],
    actuator_trnid: wp.array[wp.vec2i],
    actuator_damping: wp.array2d[float],
    actuator_dampingpoly: wp.array2d[wp.vec2],
    actuator_gear: wp.array2d[wp.spatial_vector],
    M_elemid: wp.array2d[int],
    moment_rownnz_in: wp.array2d[int],
    moment_rowadr_in: wp.array2d[int],
    moment_colind_in: wp.array2d[int],
    actuator_moment_in: wp.array2d[float],
    vel_in: wp.array2d[float],
    qpos_in: wp.array2d[float],
    qvel_next_out: wp.array2d[float],
    qpos_next_out: wp.array2d[float],
    madr_tri_d: wp.array[int],
    msp_in: wp.array[int],
    hgeo_in: wp.array2d[float],
    hjq_in: wp.array2d[float],
    qprev_io: wp.array2d[float],
    pw_ctr: wp.array[int],
    rowx_io: wp.array2d[float],
    overflow_io: wp.array[int],
  ):
    wid, lane = wp.tid()
    solve_world(
      wid,
      opt_tolerance,
      opt_iterations,
      opt_ls_tolerance,
      opt_ls_iterations,
      tri_madr,
      Mg,
      M_in,
      ne_in,
      nf_in,
      nefc_in,
      efc_J_rownnz_in,
      efc_J_rowadr_in,
      efc_J_colind_in,
      efc_J_in,
      efc_D_in,
      efc_aref_in,
      efc_frictionloss_in,
      hcount_in,
      hmeta_in,
      hmask_in,
      hJ_in,
      hncs,
      qfrc_smooth_in,
      qacc_warmstart_in,
      qacc_smooth_in,
      qacc_out,
      efc_Ma_out,
      efc_force_out,
      efc_state_out,
      qfrc_constraint_out,
      solver_niter_out,
      fallback_out,
      any_fallback_out,
      order_in,
      prof_out,
      hconid_in,
      hab_in,
      contact_dist_in,
      contact_dim_in,
      contact_includemargin_in,
      contact_geom_in,
      contact_pos_in,
      contact_frame_in,
      contact_friction_in,
      contact_solref_in,
      contact_solimp_in,
      geom_bodyid,
      body_weldid,
      body_dofadr,
      body_dofnum,
      body_rootid,
      dof_parentid,
      body_isdofancestor,
      body_dofmask,
      body_invweight0,
      opt_timestep,
      opt_impratio_invsqrt,
      rowcode_in,
      hcone_in,
      disableflags,
      qvel_in,
      subtree_com_in,
      cdof_in,
      efc_type_out,
      efc_id_out,
      efc_pos_out,
      efc_margin_out,
      efc_vel_out,
      efc_Jqvel_out,
      efc_D_out,
      efc_aref_out,
      efc_frictionloss_out,
      jnt_type,
      jnt_qposadr,
      jnt_dofadr,
      jnt_actuatorid,
      dof_jntid,
      dof_damping,
      dof_dampingpoly,
      actuator_trntype,
      actuator_trnid,
      actuator_damping,
      actuator_dampingpoly,
      actuator_gear,
      M_elemid,
      moment_rownnz_in,
      moment_rowadr_in,
      moment_colind_in,
      actuator_moment_in,
      vel_in,
      qpos_in,
      qvel_next_out,
      qpos_next_out,
      madr_tri_d,
      msp_in,
      hgeo_in,
      hjq_in,
      qprev_io,
      pw_ctr,
      rowx_io,
      overflow_io,
    )

  return kernel


_MG = {}


def _mg(m: types.Model, d: types.Data):
  if not _MGLOBAL:
    return None
  key = id(d.qacc)
  if key not in _MG or _MG[key][0] is not d.qacc:
    ntri4 = (m.nv * (m.nv + 1) // 2 + 3) // 4 * 4  # (16-byte rows: VEC4)
    _MG[key] = (d.qacc, wp.empty((d.nworld, ntri4), dtype=float, device=d.qacc.device))
  return _MG[key][1]


_WARMOUT = __import__("os").environ.get("MJW_CN_WARMOUT", "0") == "1"  # experiment (solve +6% at 4096 worlds)


_LEANOUT = os.environ.get("MJW_CN_LEANOUT", "0") == "1"  # experiment (slower: +1-2% at 8k+)


def lean_out(m: types.Model, d: types.Data) -> bool:
  """Lean mode: whether the solve may skip qfrc_constraint and the rows' forces and states (nothing reads them)."""
  from mujoco_warp._src import smooth  # noqa: PLC0415

  return (
    _LEANOUT
    and smooth._LEAN
    and (m.nsensor == 0 or bool(m.opt.disableflags & types.DisableBit.SENSOR))
    and m.opt.noslip_iterations == 0
    and not m.opt.run_rne_postconstraint
    and not (m.opt.enableflags & types.EnableBit.ENERGY)
  )


def warm_out_ok(m: types.Model, d: types.Data, side: bool = False) -> bool:
  """Whether this step's qacc_warmstart is written early (instead of _advance's copy of qacc)."""
  from mujoco_warp._src import solver_fused  # noqa: PLC0415

  return (
    (_WARMOUT or side)
    and solver_fused._STEP
    and m.opt.integrator in (types.IntegratorType.EULER, types.IntegratorType.IMPLICITFAST)
    and not (m.opt.enableflags & types.EnableBit.SLEEP)
  )


def launch(
  m: types.Model,
  d: types.Data,
  nr: int,
  hk: int,
  ncs: int,
  warmstart: bool,
  run_qacc_smooth: bool,
  hand,
  slots,
  fallback,
  any_fallback,
  order,
  prof=None,
  pre=False,
  ell=0,
  rowcode=None,
  hcone=None,
):
  from mujoco_warp._src import constraint  # noqa: PLC0415

  crows = constraint.crows_active(m, d) and not ell
  hgeo = (
    constraint.contact_geo(m, d) if getattr(d, "_hgeo_ok", False) and not ell else None
  )  # (this step's contact rows wrote it)
  # (the slots' dof bytes in the records' unused second half, written at init)
  dofs = _DOFS and not ell and constraint.contact_hand(m, d) is not None and _HK_OF(m) % 4 == 0 and _HK_OF(m) <= 32
  hjq = constraint.contact_jq0(m, d) if (getattr(d, "_hjq_ok", False) and not run_qacc_smooth and not ell) else None
  hconid, hab = (constraint.crows_buffers(d)[i] if crows else None for i in (0, 3))
  tail, tail_in = _tail(m, d, fallback, any_fallback) if not ell else (0, [None] * 21)
  warmout = warm_out_ok(m, d) and not tail
  qprev = None
  if warmout and _WEXT != 0.0:
    qprev = getattr(d, "_qprev", None)
    if qprev is None or qprev.shape != d.qacc.shape:
      qprev = d._qprev = wp.clone(d.qacc_warmstart)
  d._warm_done = warmout
  sparsem = (_SPARSEM == "1" if _SPARSEM is not None else m.nv > _SPARSEM_NV) and getattr(m, "_msp", None) is not None
  sparsem = sparsem and not _MGLOBAL
  nrs = _nrs(nr, bool(_pw_config(m, d, nr, hk, sparsem)[0]))  # (rows in shared memory; past them, global scratch)
  rowx = None
  if nrs < nr:
    key = (id(d.qacc), "rowx", nr - nrs)
    if key not in _PW_BUF or _PW_BUF[key][0] is not d.qacc:
      _PW_BUF[key] = (d.qacc, wp.empty((d.nworld, 2 * (nr - nrs)), dtype=float, device=d.qacc.device))
    rowx = _PW_BUF[key][1]
  cn_fac = (
    m.nv,
    d.njmax,
    nr,
    hk,
    ncs,
    warmstart,
    run_qacc_smooth,
    prof is not None,
    crows,
    tail,
    warmout,
    sparsem,
    m.nM,
    lean_out(m, d),
    _maxreg(m.nv),
    hgeo is not None,
    hjq is not None,
    dofs,
    pre,
    *_pw_config(m, d, nr, hk, sparsem),
    nrs,
    ell,
  )
  pwarp = cn_fac[-4]
  pw_ctr = None
  if pwarp:
    key = (id(d.qacc), "pwq")
    if key not in _PW_BUF or _PW_BUF[key][0] is not d.qacc:
      _PW_BUF[key] = (d.qacc, wp.zeros(2, dtype=int, device=d.qacc.device))
    pw_ctr = _PW_BUF[key][1]
  kernel = _solve_cn(*cn_fac)
  cn_args = [
    m.opt.tolerance,
    m.opt.iterations,
    m.opt.ls_tolerance,
    m.opt.ls_iterations,
    m._tri_madr,
    _mg(m, d),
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
    *hand,
    slots,
    d.qfrc_smooth,
    d.qacc_warmstart,
    d.qacc_smooth,
    d.qacc,
    d.efc.Ma,
    d.efc.force,
    d.efc.state,
    d.qfrc_constraint,
    d.solver_niter,
    fallback,
    any_fallback,
    order,
    prof,
    hconid,
    hab,
    d.contact.dist,
    d.contact.dim,
    d.contact.includemargin,
    d.contact.geom,
    d.contact.pos,
    d.contact.frame,
    d.contact.friction,
    d.contact.solref,
    d.contact.solimp,
    m.geom_bodyid,
    m.body_weldid,
    m.body_dofadr,
    m.body_dofnum,
    m.body_rootid,
    m.dof_parentid,
    m.body_isdofancestor,
    m._body_dofmask,
    m.body_invweight0,
    m.opt.timestep,
    m.opt.impratio_invsqrt,
    rowcode,
    hcone,
    int(m.opt.disableflags),
    d.qvel,
    d.subtree_com,
    d.cdof,
    d.efc.type,
    d.efc.id,
    d.efc.pos,
    d.efc.margin,
    d.efc.vel,
    d.efc.Jqvel,
    d.efc.D,
    d.efc.aref,
    d.efc.frictionloss,
    *tail_in,
    m._madr_tri_d,
    m._msp if sparsem else None,
    hgeo,
    hjq,
    qprev,
    pw_ctr,
    rowx,
    d.overflow,
  ]
  if _BAKE_SOLVE:  # (array layouts as compile-time constants)
    from mujoco_warp._src import kin_cn  # noqa: PLC0415

    kernel = _solve_cn(*cn_fac, kin_cn.layout_of(kernel, cn_args))
  if pwarp:  # (one block of pwarp warps per SM, dynamic shared memory for their slices)
    from warp._src.context import runtime  # noqa: PLC0415

    dev = d.qacc.device
    while True:
      nbytes = pwarp * cn_fac[-3]
      hooks = kernel.module.load(dev, block_dim=32 * pwarp).get_kernel_hooks(kernel)  # (the launch's block size)
      if hooks.forward_smem_bytes == nbytes or runtime.core.wp_cuda_configure_kernel_shared_memory(hooks.forward, nbytes):
        hooks.forward_smem_bytes = nbytes
        break
      if pwarp <= 1:
        raise RuntimeError(f"solver_cn: {nbytes} bytes of dynamic shared memory")
      # (the kernel's static shared memory leaves less: one warp fewer)
      pwarp -= 1
      cn_fac = (*cn_fac[:-4], pwarp, *cn_fac[-3:])
      kernel = _solve_cn(*cn_fac)
    wp.launch_tiled(kernel, dim=dev.sm_count * _PW_BLOCKS, inputs=cn_args, block_dim=32 * pwarp)
    return
  wp.launch_tiled(kernel, dim=d.nworld, inputs=cn_args, block_dim=64 if _DUMMYW else 32)


# experiment: warps (worlds) per persistent block, -1: as many as fit; default: on for sm_120 (Blackwell: solve -7%,
# step -5%), off below (L40S: the extra warps slow each other on the shared-memory pipe, +3%)
_PWARP = int(os.environ["MJW_CN_PWARP"]) if "MJW_CN_PWARP" in os.environ else None


def _jtf4_possible() -> bool:
  from mujoco_warp._src import constraint  # noqa: PLC0415

  return constraint._JTF4 or constraint._JTF2


def _sdd_on(pwarp: int) -> bool:
  """The rows' D in shared memory: default on, off with persistent warps (one more world per SM instead)."""
  env = os.environ.get("MJW_CN_SDD")
  return env == "1" if env is not None else not pwarp


# experiment: rows kept in shared memory, the rest in global scratch (0: all NR); default 96 with persistent warps
# (Blackwell: 14 -> 15 worlds per SM, step -2.5%), all NR otherwise (L40S: 13 worlds per SM do not pay)
_NRS = int(os.environ["MJW_CN_NRS"]) if "MJW_CN_NRS" in os.environ else None


def _nrs(nr: int, pw: bool) -> int:
  n = _NRS if _NRS is not None else (96 if pw else 0)
  return min(n, nr) if n > 0 else nr


_PW_BLOCKS = int(os.environ.get("MJW_CN_PW_BLOCKS", "1"))  # (persistent blocks per SM)
_PW_BUF = {}


def _pw_config(m: types.Model, d: types.Data, nr: int, hk: int, sparsem: bool) -> tuple[int, int]:
  """(warps per block, bytes per warp) of the persistent solve, or (0, 0)."""
  nrs = _nrs(nr, True)
  pwarp_env = _PWARP if _PWARP is not None else (-1 if d.qacc.device.arch >= 120 else 0)
  if pwarp_env == 0 or sparsem or _MGLOBAL or _DUMMYW or os.environ.get("MJW_CN_SPAD", "0") != "0":
    return 0, 0
  # (the layout the per-warp slices support: GJALIAS's condition, set staging, no JTF4)
  hv = (max(m.nv - 32, 0) + 1 + 3) // 4
  gjalias = os.environ.get("MJW_CN_GJALIAS", "1") == "1" and nrs >= max(3 * hk if _HSET else 6 * hk, 2 * (4 * hv + 32))
  if not gjalias or (_CPAIR == 0 and not _HSET) or os.environ.get("MJW_CN_JTF4", "1") == "1" and _jtf4_possible():
    return 0, 0
  a16 = lambda x: (x + 15) // 16 * 16  # noqa: E731
  nv = m.nv
  ntri = nv * (nv + 1) // 2
  nvslot = 4 if os.environ.get("MJW_CN_GALIAS", "1") == "1" else 5
  stride = 2 * a16(4 * ntri) + a16(4 * nvslot * nv) + 2 * a16(4 * nrs) + (a16(4 * nrs) if _sdd_on(1) else 0)
  stride += a16(nr) + a16((nr + 63) // 64 * 32) + a16(hk)
  dev = d.qacc.device
  cap = int(getattr(dev, "max_shared_memory_per_block", 0) or 101376)
  regs = _maxreg(nv) or 255
  fit = min(cap // (stride * _PW_BLOCKS), 65536 // (32 * regs * _PW_BLOCKS), 32)
  pw = fit if pwarp_env < 0 else min(pwarp_env, fit)
  return (pw, stride) if pw > 0 else (0, 0)


_TAIL = os.environ.get("MJW_CN_TAIL", "0") == "1"
_TROW_MIN = int(os.environ.get("MJW_CN_TROW_MIN", "8"))  # (tails past this many rows: a row per lane, not replicated)
# experiment (Warp's graph-specialize prototype): the solver and implicitfast kernels opt out
_NOSPEC = {"specialize": False} if os.environ.get("MJW_CN_NOSPEC") == "1" else {}
_BAKE_IMPL = os.environ.get("MJW_CN_BAKE_IMPL", "0") == "1"  # experiment: implicitfast with baked layouts (+2%)
_BAKE_SOLVE = os.environ.get("MJW_CN_BAKE_SOLVE", "0") == "1"  # experiment: the solve with baked layouts
_FSHFL = os.environ.get("MJW_CN_FSHFL", "0") == "1"  # experiment: factorization multiplier by shuffle (solve; slower)
_FSHRINK = os.environ.get("MJW_CN_FSHRINK", "0") == "1"  # experiment: unrolled columns, shrinking window (solve; +16%)
_FPAIR = os.environ.get("MJW_CN_FPAIR", "0") == "1"  # experiment: the solve's factorization two columns per step
_FSEG = int(os.environ.get("MJW_CN_FSEG", "8"))  # experiment: the solve's columns in segments with a static window bound
_FSHRINK_IMPL = os.environ.get("MJW_CN_FSHRINK_IMPL", "1") == "1"  # experiment: the same in implicitfast
_FSHFL_IMPL = os.environ.get("MJW_CN_FSHFL_IMPL", "0") == "1"  # experiment: the same in implicitfast (slower)
# M in its sparse order: fewer shared bytes, more worlds per SM; pays past 40 dofs (the long tail's factor), not below
_SPARSEM = os.environ.get("MJW_CN_SPARSEM")
_SPARSEM_NV = 40
_VEC4 = os.environ.get("MJW_CN_VEC4", "1") == "1"  # experiment: 16-byte shared copies of the packed triangles
# experiment: -1 off, 0 refactor only when rows enter / leave the quadratic zone, k > 0 also rank-1 updates of the
# factor for up to k such rows (slower: a rank-2 update costs about a refactorization)
_UPD = int(os.environ.get("MJW_CN_UPD", "-1"))
_CAP = int(os.environ.get("MJW_CN_CAP", "4"))  # experiment: capacitance directions for up to this many changed rows
_STALE = int(os.environ.get("MJW_CN_STALE", "0"))  # experiment: keep the factor for up to this many changed rows
_UPD_EPS = repr(float(os.environ.get("MJW_CN_UPD_EPS", "1e-2")))  # experiment: downdate precision floor
_MSCAT = (
  os.environ.get("MJW_CN_MSCAT", "1") == "1"
)  # experiment: M loaded in order and scattered  # experiment: implicitfast in the solve's tail when stepping
_TAIL_BUF = {}


def _tail(m: types.Model, d: types.Data, fallback, any_fallback):
  """(tail flags, tail inputs) of the implicitfast tail; sets d._cn_tail for forward.implicit."""
  from mujoco_warp._src import derivative  # noqa: PLC0415
  from mujoco_warp._src import forward  # noqa: PLC0415
  from mujoco_warp._src import solver_fused  # noqa: PLC0415

  d._cn_tail = None
  # (experiment, vw.py: forward.euler's damping solve, its result in qvel_next, for the euler_pre path)
  epre = bool(getattr(d, "_tail_epre", False)) and not _MGLOBAL and m.opt.integrator == types.IntegratorType.EULER
  if epre:
    key = id(d.qvel)
    if key not in _TAIL_BUF or _TAIL_BUF[key][0] is not d.qvel:
      _TAIL_BUF[key] = (d.qvel, wp.empty_like(d.qvel), wp.empty_like(d.qpos))
    qvel_next, qpos_next = _TAIL_BUF[key][1:]
    d._cn_tail = (qvel_next, qpos_next, fallback, any_fallback)
    return 2 | 4 | 8, [
      m.jnt_type, m.jnt_qposadr, m.jnt_dofadr, m.jnt_actuatorid, m.dof_jntid, m.dof_damping, m.dof_dampingpoly,
      m.actuator_trntype, m.actuator_trnid, m.actuator_damping, m.actuator_dampingpoly, m.actuator_gear, m.M_elemid,
      d.moment_rownnz, d.moment_rowadr, d.moment_colind, d.actuator_moment, None, d.qpos, qvel_next, qpos_next,
    ]  # fmt: skip
  on = (
    _TAIL
    and not _MGLOBAL
    and solver_fused._STEP
    and m.opt.integrator == types.IntegratorType.IMPLICITFAST
    and forward._IMPL_NATIVE
    and forward.implicitfast_fused_supported(m, d)
    and (m.opt.disableflags & (types.DisableBit.ACTUATION | types.DisableBit.SPRING | types.DisableBit.DAMPER))
    != (types.DisableBit.ACTUATION | types.DisableBit.SPRING | types.DisableBit.DAMPER)
  )
  if not on:
    return 0, [None] * 21
  actuation = m.nactuator > 0 and not (m.opt.disableflags & types.DisableBit.ACTUATION)
  damper = not (m.opt.disableflags & types.DisableBit.DAMPER)
  vel = getattr(d, "_kin_velderiv", None)
  if actuation and vel is None:
    vel = derivative.actuator_vel_deriv(m, d)
  d._kin_velderiv = vel  # (also for the fallback worlds' implicitfast)
  key = id(d.qvel)
  if key not in _TAIL_BUF or _TAIL_BUF[key][0] is not d.qvel:
    _TAIL_BUF[key] = (d.qvel, wp.empty_like(d.qvel), wp.empty_like(d.qpos))
  qvel_next, qpos_next = _TAIL_BUF[key][1:]
  d._cn_tail = (qvel_next, qpos_next, fallback, any_fallback)
  return int(actuation) | (int(damper) << 1) | 4, [
    m.jnt_type,
    m.jnt_qposadr,
    m.jnt_dofadr,
    m.jnt_actuatorid,
    m.dof_jntid,
    m.dof_damping,
    m.dof_dampingpoly,
    m.actuator_trntype,
    m.actuator_trnid,
    m.actuator_damping,
    m.actuator_dampingpoly,
    m.actuator_gear,
    m.M_elemid,
    d.moment_rownnz,
    d.moment_rowadr,
    d.moment_colind,
    d.actuator_moment,
    vel,
    d.qpos,
    qvel_next,
    qpos_next,
  ]


# ---- implicitfast as native CUDA (forward._implicitfast_fused's logic; MJW_IMPL_NATIVE)


def _factor_src() -> str:
  """The factorization + forward / backward solve of _SRC on sL with the right-hand side in sy."""
  a = _SRC.index("    // factorization in registers")
  b = _SRC.index("    MARK(3);", a)
  src = _SRC[a:b].replace("sV[V_GRAD + NH + tt]", "sy[NH + tt]").replace("sV[V_GRAD + lane]", "sy[lane]")
  src = src.replace("sV[V_GRAD + NH + lane]", "sy[NH + lane]")
  assert "sV[" not in src
  return src


_IMPL_SRC = r"""
#define NV {NV}
#define WPB {WPB}
#define NTRI {NTRI}
#define NH {NH}
#define NT {NT}
#define NT1 {NT1}
#define NTB1 {NTB1}
#define TROW {TROW}
#define HV {HV}
#define HS {HS}
#define FSHFL {FSHFL}
#define FSHRINK {FSHRINK}
#define FSEG 0
#define TBLK {TBLK}
#define BROLL {BROLL}
#define BPF {BPF}
// (lanes past the head (y unchanged above the block) and the block's own lanes (set) need no L row)
#if TBLK
#define BWDSOLVE(Y, NB) \
  _Pragma("unroll 1") for (int kt = (NB) - 1; kt >= 0; kt -= 4) {{ \
    float yq[4], ib[4], lq[4]; \
    _Pragma("unroll") for (int q = 0; q < 4; q++) {{ \
      yq[q] = __shfl_sync(FULL, Y, (kt - q) & 31); \
      ib[q] = kt - q >= 0 ? __shfl_sync(FULL, id0, (kt - q) & 31) : 0.f; \
      lq[q] = (lane < kt - 3 && kt - q >= 0) ? sL[TRI(kt - q, lane)] : 0.f; \
    }} \
    const float a10 = kt >= 1 ? sL[TRI(kt, kt - 1)] : 0.f; \
    const float a20 = kt >= 2 ? sL[TRI(kt, kt - 2)] : 0.f, a21 = kt >= 2 ? sL[TRI(kt - 1, kt - 2)] : 0.f; \
    const float a30 = kt >= 3 ? sL[TRI(kt, kt - 3)] : 0.f, a31 = kt >= 3 ? sL[TRI(kt - 1, kt - 3)] : 0.f; \
    const float a32 = kt >= 3 ? sL[TRI(kt - 2, kt - 3)] : 0.f; \
    const float x0 = yq[0] * ib[0]; \
    const float x1 = (yq[1] - a10 * x0) * ib[1]; \
    const float x2 = (yq[2] - a20 * x0 - a21 * x1) * ib[2]; \
    const float x3 = (yq[3] - a30 * x0 - a31 * x1 - a32 * x2) * ib[3]; \
    const int ql = kt - lane; \
    const float xs = ql == 0 ? x0 : (ql == 1 ? x1 : (ql == 2 ? x2 : x3)); \
    if (ql >= 0 && ql < 4) Y = xs; \
    else if (ql >= 4) Y -= lq[0] * x0 + lq[1] * x1 + lq[2] * x2 + lq[3] * x3; \
  }}
#endif
#if {RSQ}
#define RSQ_(x) rsqrtf(x)
#else
#define RSQ_(x) (1.f / sqrtf(x))
#endif
#define FPAIR 0
#define MINVAL {MINVAL}f
#define FULL 0xffffffffu
#define TRI(i, j) ((i) * ((i) + 1) / 2 + (j))
#define AT(T, a, i, j) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1]))
#define AT1(T, a, i) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0]))
#define J_HINGE {J_HINGE}
#define J_SLIDE {J_SLIDE}
#define J_BALL {J_BALL}
#define J_FREE {J_FREE}
#define TRN_JOINT {TRN_JOINT}
#define TRN_JOINTINPARENT {TRN_JOINTINPARENT}
__shared__ __align__(16) float sLa[WPB][(NTRI + 3) / 4 * 4];  // (WPB worlds per block, a warp each)
__shared__ float sya[WPB][NV];
__shared__ __align__(16) float sbxa[WPB][2 * (HS + 32)];
float* const sL = sLa[threadIdx.x >> 5];
float* const sy = sya[threadIdx.x >> 5];
float* const sbx = sbxa[threadIdx.x >> 5];
const int lane = threadIdx.x & 31;
const int w = wid;
const float dt = AT1(float, opt_timestep, w % opt_timestep.shape[0]);

// qDeriv (packed lower triangle in sL): the actuators' velocity derivatives on their moments
for (int e = lane; e < NTRI / 4; e += 32) reinterpret_cast<float4*>(sL)[e] = make_float4(0.f, 0.f, 0.f, 0.f);
for (int e = 4 * (NTRI / 4) + lane; e < NTRI; e += 32) sL[e] = 0.f;
__syncwarp();
#if {ACTUATION} && !{IDIAG}
for (int a = lane; a < vel_in.shape[1]; a += 32) {{
  float vel = AT(float, vel_in, w, a);
  if (vel != 0.f) {{
    int rownnz = AT(int, moment_rownnz_in, w, a), rowadr = AT(int, moment_rowadr_in, w, a);
    for (int i = 0; i < rownnz; i++) {{
      float mi = AT(float, actuator_moment_in, w, rowadr + i);
      int dofi = AT(int, moment_colind_in, w, rowadr + i);
      for (int j = 0; j <= i; j++) {{
        float mj = AT(float, actuator_moment_in, w, rowadr + j);
        int dofj = AT(int, moment_colind_in, w, rowadr + j);
        if (mi != 0.f && mj != 0.f && AT(int, M_elemid, dofi, dofj) >= 0)
          atomicAdd(&sL[TRI(max(dofi, dofj), min(dofi, dofj))], mi * mj * vel);
      }}
    }}
  }}
}}
__syncwarp();
#endif
#if {IDIAG}
__syncwarp();
for (int k = lane; k < M_in.shape[1]; k += 32) sL[AT1(int, madr_tri, k)] = AT(float, M_in, w, k);  // (zeros above)
#else
// A = M - h qDeriv on the sparsity of M (tri_madr: -1 none, diagonal -2 - address)
for (int e = lane; e < NTRI; e += 32) {{
  int madr = AT1(int, tri_madr, e);
  float av = 0.f;
  if (madr != -1) {{
    if (madr < -1) madr = -2 - madr;
    av = AT(float, M_in, w, madr) - dt * sL[e];
  }}
  sL[e] = av;
}}
#endif
#if {IDIAG}
__syncwarp();
for (int i = lane; i < NV; i += 32) sL[TRI(i, i)] += dt * AT(float, idiag_in, w, i);  // (smooth: native kinematics)
#elif {DAMPER}
__syncwarp();
for (int i = lane; i < NV; i += 32) {{  // + h (damping derivative) on the diagonal (util_misc.dof_damping_total)
  int jnt = AT1(int, dof_jntid, i), act = AT1(int, jnt_actuatorid, jnt);
  float damping = 0.f, p0 = 0.f, p1 = 0.f;
  for (int k = act >= 0 ? act : 0; k < (act >= 0 ? act + 1 : (act < -1 ? actuator_trntype.shape[0] : 0)); k++) {{
    if (act < -1) {{
      int tt = AT1(int, actuator_trntype, k);
      if (AT1(int, actuator_trnid, k) != jnt || !(tt == TRN_JOINT || tt == TRN_JOINTINPARENT)) continue;
    }}
    float gear = AT(float, actuator_gear, w % actuator_gear.shape[0], k);
    float g2 = gear * gear;
    damping += AT(float, actuator_damping, w % actuator_damping.shape[0], k) * g2;
    const float* dp = &AT(float, actuator_dampingpoly, w % actuator_dampingpoly.shape[0], k);
    p0 += dp[0] * g2;
    p1 += dp[1] * g2;
  }}
  damping += AT(float, dof_damping, w % dof_damping.shape[0], i);
  const float* dq = &AT(float, dof_dampingpoly, w % dof_dampingpoly.shape[0], i);
  p0 += dq[0];
  p1 += dq[1];
  float x = fabsf(AT(float, qvel, w, i));
  sL[TRI(i, i)] += dt * (damping + 2.f * p0 * x + 3.f * p1 * x * x);
}}
#endif
for (int i = lane; i < NV; i += 32) sy[i] = AT(float, efc_Ma_in, w, i);
__syncwarp();

// qacc = A^-1 M qacc_constraint
float id0 = 1.f, id1 = 1.f, x0, x1;
{{
{FACTOR}
}}
if (lane < NH) sy[lane] = x0;
if (lane < NT) sy[NH + lane] = x1;
__syncwarp();
// qvel += h qacc, then the positions with the new velocities (forward._next_position_jnt)
for (int i = lane; i < NV; i += 32) AT(float, qvel, w, i) += dt * sy[i];
__syncwarp();
float* qp = &AT(float, qpos, w, 0);
const float* qv = &AT(float, qvel, w, 0);
auto quat_integrate = [&](float* q, const float* v) {{
  float n = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  float ax[3] = {{0.f, 0.f, 0.f}};
  if (n > 0.f) {{ ax[0] = v[0] / n; ax[1] = v[1] / n; ax[2] = v[2] / n; }}
  float ang = dt * n, s = sinf(0.5f * ang), c = cosf(0.5f * ang);
  float r[4] = {{c, ax[0] * s, ax[1] * s, ax[2] * s}};
  float qn = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  float u[4] = {{q[0], q[1], q[2], q[3]}};
  if (qn > 0.f) {{ u[0] /= qn; u[1] /= qn; u[2] /= qn; u[3] /= qn; }}
  float o[4] = {{u[0] * r[0] - u[1] * r[1] - u[2] * r[2] - u[3] * r[3], u[0] * r[1] + u[1] * r[0] + u[2] * r[3] - u[3] * r[2],
                u[0] * r[2] - u[1] * r[3] + u[2] * r[0] + u[3] * r[1], u[0] * r[3] + u[1] * r[2] - u[2] * r[1] + u[3] * r[0]}};
  float on = sqrtf(o[0] * o[0] + o[1] * o[1] + o[2] * o[2] + o[3] * o[3]);
  if (on > 0.f) {{ o[0] /= on; o[1] /= on; o[2] /= on; o[3] /= on; }}
  q[0] = o[0]; q[1] = o[1]; q[2] = o[2]; q[3] = o[3];
}};
for (int jn = lane; jn < jnt_type.shape[0]; jn += 32) {{
  int t = AT1(int, jnt_type, jn), qa = AT1(int, jnt_qposadr, jn), da = AT1(int, jnt_dofadr, jn);
  if (t == J_FREE) {{
    for (int k = 0; k < 3; k++) qp[qa + k] += dt * qv[da + k];
    quat_integrate(qp + qa + 3, qv + da + 3);
  }} else if (t == J_BALL) {{
    quat_integrate(qp + qa, qv + da);
  }} else {{
    qp[qa] += dt * qv[da];
  }}
}}
"""


@cache_kernel
def _implicitfast_native(
  nv: int, actuation: bool, damper: bool, masked: bool = False, idiag: bool = False, layout: tuple = (), wpb: int = 1
):
  nh = min(nv, 32)
  nt = nv - nh
  hv = (nt + 1 + 3) // 4
  src = _IMPL_SRC.format(
    NV=nv,
    NTRI=nv * (nv + 1) // 2,
    NH=nh,
    NT=nt,
    NT1=max(nt, 1),
    NTB1=max(nt * (nt + 1) // 2, 1),
    TROW=int(nt > _TROW_MIN),
    HV=hv,
    HS=4 * hv,
    MINVAL=repr(float(types.MJ_MINVAL)),
    J_HINGE=int(types.JointType.HINGE),
    J_SLIDE=int(types.JointType.SLIDE),
    J_BALL=int(types.JointType.BALL),
    J_FREE=int(types.JointType.FREE),
    TRN_JOINT=int(types.TrnType.JOINT),
    TRN_JOINTINPARENT=int(types.TrnType.JOINTINPARENT),
    ACTUATION=int(actuation),
    DAMPER=int(damper),
    IDIAG=int(idiag),
    WPB=wpb,
    FACTOR=_factor_src().replace("{{", "{").replace("}}", "}"),
    FSHFL=int(_FSHFL_IMPL),
    FSHRINK=int(_FSHRINK_IMPL),
    TBLK=int(os.environ.get("MJW_CN_TBLK", "0") == "1"),  # (slower: +5% solve)
    BROLL=int(os.environ.get("MJW_CN_BROLL", "0")),  # (the backward solves' unroll: 0 full)
    BPF=int(os.environ.get("MJW_CN_BPF", "0") == "1"),  # (step +1.5%)
    RSQ=int(os.environ.get("MJW_CN_RSQ", "0") == "1"),  # (neutral)
  )
  if layout:
    from mujoco_warp._src import kin_cn  # noqa: PLC0415

    src = kin_cn._bake(src, layout)

  @wp.func_native(src)
  def implicit_world(
    wid: int,
    opt_timestep: wp.array[float],
    jnt_type: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_dofadr: wp.array[int],
    jnt_actuatorid: wp.array[int],
    dof_jntid: wp.array[int],
    dof_damping: wp.array2d[float],
    dof_dampingpoly: wp.array2d[wp.vec2],
    actuator_trntype: wp.array[int],
    actuator_trnid: wp.array[wp.vec2i],
    actuator_damping: wp.array2d[float],
    actuator_dampingpoly: wp.array2d[wp.vec2],
    actuator_gear: wp.array2d[wp.spatial_vector],
    M_elemid: wp.array2d[int],
    tri_madr: wp.array[int],
    M_in: wp.array2d[float],
    efc_Ma_in: wp.array2d[float],
    moment_rownnz_in: wp.array2d[int],
    moment_rowadr_in: wp.array2d[int],
    moment_colind_in: wp.array2d[int],
    actuator_moment_in: wp.array2d[float],
    vel_in: wp.array2d[float],
    qvel: wp.array2d[float],
    qpos: wp.array2d[float],
    idiag_in: wp.array2d[float],
    madr_tri: wp.array[int],
  ): ...

  @wp.kernel(
    module="unique",
    enable_backward=False,
    module_options={"fast_math": True, "lineinfo": os.environ.get("MJW_CN_LINEINFO") == "1"},
    **_NOSPEC,
  )
  def kernel(
    opt_timestep: wp.array[float],
    jnt_type: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_dofadr: wp.array[int],
    jnt_actuatorid: wp.array[int],
    dof_jntid: wp.array[int],
    dof_damping: wp.array2d[float],
    dof_dampingpoly: wp.array2d[wp.vec2],
    actuator_trntype: wp.array[int],
    actuator_trnid: wp.array[wp.vec2i],
    actuator_damping: wp.array2d[float],
    actuator_dampingpoly: wp.array2d[wp.vec2],
    actuator_gear: wp.array2d[wp.spatial_vector],
    M_elemid: wp.array2d[int],
    tri_madr: wp.array[int],
    M_in: wp.array2d[float],
    efc_Ma_in: wp.array2d[float],
    moment_rownnz_in: wp.array2d[int],
    moment_rowadr_in: wp.array2d[int],
    moment_colind_in: wp.array2d[int],
    actuator_moment_in: wp.array2d[float],
    vel_in: wp.array2d[float],
    qvel: wp.array2d[float],
    qpos: wp.array2d[float],
    mask: wp.array[int],
    qvel_next: wp.array2d[float],
    qpos_next: wp.array2d[float],
    idiag_in: wp.array2d[float],
    madr_tri: wp.array[int],
    qacc_in: wp.array2d[float],
    qacc_warm_out: wp.array2d[float],
    qprev_io: wp.array2d[float],
    wext: float,
  ):
    wb, lane32 = wp.tid()
    wid = wb * wp.static(wpb) + lane32 // 32
    if wid >= qvel.shape[0]:
      return
    lane = lane32 % 32
    if qacc_warm_out:  # (forward._advance's warmstart copy: qacc is final, the next solve reads it)
      for i in range(lane, wp.static(nv), 32):
        e = qacc_in[wid, i]
        if qprev_io:  # (extrapolated from the last two qaccs, MJW_CN_WEXT)
          qacc_warm_out[wid, i] = e + wext * (e - qprev_io[wid, i])
          qprev_io[wid, i] = e
        else:
          qacc_warm_out[wid, i] = e
    if wp.static(masked):  # (the solve's tail integrated the worlds it kept: copy those)
      if mask[wid] == 0:
        for i in range(lane, wp.static(nv), 32):
          qvel[wid, i] = qvel_next[wid, i]
        for i in range(lane, qpos.shape[1], 32):
          qpos[wid, i] = qpos_next[wid, i]
        return
    implicit_world(
      wid,
      opt_timestep,
      jnt_type,
      jnt_qposadr,
      jnt_dofadr,
      jnt_actuatorid,
      dof_jntid,
      dof_damping,
      dof_dampingpoly,
      actuator_trntype,
      actuator_trnid,
      actuator_damping,
      actuator_dampingpoly,
      actuator_gear,
      M_elemid,
      tri_madr,
      M_in,
      efc_Ma_in,
      moment_rownnz_in,
      moment_rowadr_in,
      moment_colind_in,
      actuator_moment_in,
      vel_in,
      qvel,
      qpos,
      idiag_in,
      madr_tri,
    )

  return kernel


_BLK_SRC = r"""
#define GPF {GPF}
#define EADV {EADV}
#define J_FREE {J_FREE}
#define J_BALL {J_BALL}
#define NV {NV}
#define WPB {WPB}
#define NTRI {NTRI}
#define NH {NH}
#define NT {NT}
#define NT1 {NT1}
#define NTB1 {NTB1}
#define TROW {TROW}
#define HV {HV}
#define HS {HS}
#define FSHFL {FSHFL}
#define FSHRINK {FSHRINK}
#define FSEG 0
#define TBLK 0
#define BROLL 0
#define BPF 0
#define RSQ_(x) (1.f / sqrtf(x))
#define FPAIR 0
#define MINVAL {MINVAL}f
#define FULL 0xffffffffu
#define TRI(i, j) ((i) * ((i) + 1) / 2 + (j))
#define AT(T, a, i, j) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1]))
#define AT1(T, a, i) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0]))
// (WPB worlds per block, a warp each: past the SM's resident block limit for 32-thread blocks)
__shared__ __align__(16) float sLa[WPB][(NTRI + 3) / 4 * 4];
__shared__ float sya[WPB][NV];
__shared__ __align__(16) float sbxa[WPB][2 * (HS + 32)];
float* const sL = sLa[threadIdx.x >> 5];
float* const sy = sya[threadIdx.x >> 5];
float* const sbx = sbxa[threadIdx.x >> 5];
const int lane = threadIdx.x & 31;
const int start = AT1(int, block_dof, blk), nc = M_in.shape[1];
if (skip_io.data && AT(int, skip_io, w, start)) {{  // (solved already: island_cn's Euler solve; the flag is for one step)
  __syncwarp();
  if (lane == 0) AT(int, skip_io, w, start) = 0;
  return;
}}
const float dt = AT1(float, opt_timestep, w % opt_timestep.shape[0]);
const int* eid = &AT1(int, block_elemid, blk * NV * NV);
#if GPF  // (every entry's index, then every value: the gathers' loads in flight together)
#define GK ((NTRI + 31) / 32)
{{
  int gi[GK], gj[GK], gx[GK];
  float gv[GK];
#pragma unroll
  for (int k = 0; k < GK; k++) {{
    const int e = lane + 32 * k;
    int i = (int)((sqrtf((float)(8 * e + 1)) - 1.f) * 0.5f);
    while (TRI(i, 0) > e) i--;
    while (TRI(i + 1, 0) <= e) i++;
    gi[k] = i;
    gj[k] = e - TRI(i, 0);
    gx[k] = e < NTRI ? eid[i * NV + gj[k]] : nc;
  }}
#pragma unroll
  for (int k = 0; k < GK; k++) gv[k] = gx[k] < nc ? AT(float, M_in, w, gx[k]) : 0.f;
#pragma unroll
  for (int k = 0; k < GK; k++) {{
    const int e = lane + 32 * k;
    if (e >= NTRI) break;
    float v = gv[k];
    if (diag_in.data && gi[k] == gj[k]) v += dt * AT(float, diag_in, w % diag_in.shape[0], start + gi[k]);
    sL[e] = v;
  }}
}}
#else
for (int e = lane; e < NTRI; e += 32) {{
  int i = (int)((sqrtf((float)(8 * e + 1)) - 1.f) * 0.5f);
  while (TRI(i, 0) > e) i--;
  while (TRI(i + 1, 0) <= e) i++;
  int j = e - TRI(i, 0), idx = eid[i * NV + j];
  float v = idx < nc ? AT(float, M_in, w, idx) : 0.f;
  if (diag_in.data && i == j) v += dt * AT(float, diag_in, w % diag_in.shape[0], start + i);
  sL[e] = v;
}}
#endif
for (int i = lane; i < NV; i += 32) sy[i] = AT(float, y_in, w, start + i);
__syncwarp();
float id0 = 1.f, id1 = 1.f, x0, x1;
{{
{FACTOR}
}}
#if EADV  // (forward.euler's advance on the block: qvel += h x, then its joints' positions with the new velocities)
if (lane < NH) sy[lane] = x0;
if (lane < NT) sy[NH + lane] = x1;
__syncwarp();
for (int i = lane; i < NV; i += 32) {{
  const float v = AT(float, qvel_io, w, start + i) + dt * sy[i];
  AT(float, qvel_io, w, start + i) = v;
  sy[i] = v;
}}
__syncwarp();
{{
  float* qp = &AT(float, qpos_io, w, 0);
  auto quat_integrate = [&](float* q, const float* v) {{
    float n = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    float ax[3] = {{0.f, 0.f, 0.f}};
    if (n > 0.f) {{ ax[0] = v[0] / n; ax[1] = v[1] / n; ax[2] = v[2] / n; }}
    float ang = dt * n, s = sinf(0.5f * ang), c = cosf(0.5f * ang);
    float r[4] = {{c, ax[0] * s, ax[1] * s, ax[2] * s}};
    float qn = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    float u[4] = {{q[0], q[1], q[2], q[3]}};
    if (qn > 0.f) {{ u[0] /= qn; u[1] /= qn; u[2] /= qn; u[3] /= qn; }}
    float o[4] = {{u[0] * r[0] - u[1] * r[1] - u[2] * r[2] - u[3] * r[3], u[0] * r[1] + u[1] * r[0] + u[2] * r[3] - u[3] * r[2],
                  u[0] * r[2] - u[1] * r[3] + u[2] * r[0] + u[3] * r[1], u[0] * r[3] + u[1] * r[2] - u[2] * r[1] + u[3] * r[0]}};
    float on = sqrtf(o[0] * o[0] + o[1] * o[1] + o[2] * o[2] + o[3] * o[3]);
    if (on > 0.f) {{ o[0] /= on; o[1] /= on; o[2] /= on; o[3] /= on; }}
    q[0] = o[0]; q[1] = o[1]; q[2] = o[2]; q[3] = o[3];
  }};
  const int j0 = AT1(int, block_jnt, 2 * blk), nj = AT1(int, block_jnt, 2 * blk + 1);
  for (int jj = lane; jj < nj; jj += 32) {{
    const int jn = j0 + jj;
    const int t = AT1(int, jnt_type, jn), qa = AT1(int, jnt_qposadr, jn), da = AT1(int, jnt_dofadr, jn) - start;
    if (t == J_FREE) {{
      for (int k = 0; k < 3; k++) qp[qa + k] += dt * sy[da + k];
      quat_integrate(qp + qa + 3, sy + da + 3);
    }} else if (t == J_BALL) {{
      quat_integrate(qp + qa, sy + da);
    }} else {{
      qp[qa] += dt * sy[da];
    }}
  }}
}}
#else
if (lane < NH) AT(float, x_out, w, start + lane) = x0;
if (lane < NT) AT(float, x_out, w, start + NH + lane) = x1;
#endif
"""


@cache_kernel
def chol_block_native(n: int, wpb: int = 1, arch: int = 0, eadv: bool = False):
  """Solves (M + timestep diag) x = y on dense blocks of size n <= 64, a warp each.

  _solve_cn's factor: the tail past 32 rows a row per lane, not replicated as in solver_fused._warp_chol.
  """
  nh = min(n, 32)
  nt = n - nh
  hv = (nt + 1 + 3) // 4
  src = _BLK_SRC.format(
    NV=n,
    NTRI=n * (n + 1) // 2,
    NH=nh,
    NT=nt,
    NT1=max(nt, 1),
    NTB1=max(nt * (nt + 1) // 2, 1),
    TROW=int(nt > _TROW_MIN),
    HV=hv,
    HS=4 * hv,
    MINVAL=repr(float(types.MJ_MINVAL)),
    FSHRINK=int(os.environ.get("MJW_BLK_FSHRINK", str(int(_FSHRINK_IMPL and n <= 56)))),  # (s3's 59: -5..-14% off)
    FSHFL=int(os.environ.get("MJW_BLK_FSHFL", "0")),
    WPB=wpb,
    GPF=int(os.environ.get("MJW_BLK_GPF", "1" if arch >= 100 else "0") == "1"),  # (sm_120: s3 -5%, G1s -3%; L40S +1-4%)
    EADV=int(eadv),
    J_FREE=int(types.JointType.FREE),
    J_BALL=int(types.JointType.BALL),
    FACTOR=_factor_src().replace("{{", "{").replace("}}", "}"),
  )

  @wp.func_native(src)
  def block_solve(
    w: int,
    blk: int,
    opt_timestep: wp.array[float],
    M_in: wp.array2d[float],
    block_elemid: wp.array[int],
    block_dof: wp.array[int],
    y_in: wp.array2d[float],
    diag_in: wp.array2d[float],
    x_out: wp.array2d[float],
    skip_io: wp.array2d[int],
    jnt_type: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_dofadr: wp.array[int],
    block_jnt: wp.array[int],
    qvel_io: wp.array2d[float],
    qpos_io: wp.array2d[float],
  ): ...

  @wp.kernel(
    module="unique",
    enable_backward=False,
    module_options={"fast_math": True},
    # (80 for blocks of at most 32: h16 -0.6%, legs -3%, but h1 +1.6%, G1 +0.5%)
    cuda_max_registers=int(os.environ.get("MJW_BLK_MAXREG", "0")) or None,
  )
  def kernel(
    opt_timestep: wp.array[float],
    M_in: wp.array2d[float],
    block_elemid: wp.array[int],
    block_dof: wp.array[int],
    y_in: wp.array2d[float],
    diag_in: wp.array2d[float],
    x_out: wp.array2d[float],
    skip_io: wp.array2d[int],
    jnt_type: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_dofadr: wp.array[int],
    block_jnt: wp.array[int],
    qvel_io: wp.array2d[float],
    qpos_io: wp.array2d[float],
  ):
    wb, blk, lane = wp.tid()
    w = wb * wp.static(wpb) + lane // 32
    if w >= y_in.shape[0]:
      return
    block_solve(
      w,
      blk,
      opt_timestep,
      M_in,
      block_elemid,
      block_dof,
      y_in,
      diag_in,
      x_out,
      skip_io,
      jnt_type,
      jnt_qposadr,
      jnt_dofadr,
      block_jnt,
      qvel_io,
      qpos_io,
    )

  return kernel
