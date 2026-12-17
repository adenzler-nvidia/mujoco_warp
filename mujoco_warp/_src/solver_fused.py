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
"""Prototype: the whole Newton solve of a world in one warp, in one launch.

Each world runs its own iteration loop and exits when it converges, so converged worlds cost nothing
and there is one launch per solve. The line search is MuJoCo Warp's (_linesearch_iterative_kernel).

Register budget: only J qacc - aref and the state of the lane's rows (row lane + 32 t) persist in
registers; the rest of a row (kind, D, frictionloss, J's nonzeros) is re-read from global memory
(L1) when used. The Hessian's constraint part C = sum of D J_r' J_r over the quadratic rows, the
factor (packed lower triangle, in place of H), M and the dof vectors live in shared memory.

Limits: Newton with pyramidal cones, nv <= 40 (the factor's rows past 32 are replicated on all
lanes), CUDA only.
"""

import functools
import os

import numpy as np
import warp as wp

from mujoco_warp._src import fastpath
from mujoco_warp._src import math as smath
from mujoco_warp._src import smooth
from mujoco_warp._src import types
from mujoco_warp._src import warp_util
from mujoco_warp._src.warp_util import cache_kernel

_QUADRATIC = int(types.ConstraintState.QUADRATIC.value)
_SATISFIED = int(types.ConstraintState.SATISFIED.value)
_LINEARNEG = int(types.ConstraintState.LINEARNEG.value)
_LINEARPOS = int(types.ConstraintState.LINEARPOS.value)
NV_MAX = 40

_ORDER = os.environ.get("MJW_FUSED_ORDER", "1") == "1"
_LINEINFO = os.environ.get("MJW_FUSED_LINEINFO") == "1"
_MAXREG = int(os.environ.get("MJW_FUSED_MAXREG", "0"))
_GLOBAL_M = os.environ.get("MJW_FUSED_GLOBAL_M") == "1"
_COMPACT_JV = os.environ.get("MJW_COMPACT_JV") == "1"
_LANE_MASK = os.environ.get("MJW_FUSED_LANE_MASK", "1") == "1"
# line search: "mjw" MuJoCo Warp's iterative search; "exact" NablaEngine's 1-D Newton on the piecewise
# quadratic cost (exact minimizer along p, two warp sums per step, little state)
_LS_EXACT = os.environ.get("MJW_FUSED_LS", "mjw") == "exact"
_LS_EXACT_MAX = 40
# flat loads of the per-row arrays (contiguous, row stride njmax at compile time): Warp's runtime-strided
# indexing makes the compiler hoist one 64-bit address per unrolled row slot and array
_FLAT_MODE = os.environ.get("MJW_FUSED_FLAT", "1")  # 1 native flat loads, 0 2-D indexing, view a[w][r], flat1d
_FLAT = _FLAT_MODE == "1"
_VIEW = _FLAT_MODE == "view"
_FLAT1D = _FLAT_MODE == "flat1d"  # 1-D arrays indexed w * njmax + r (pure Warp)
# C (the constraint part of H) in a global scratch instead of shared memory (more worlds per SM)
_GLOBAL_C = os.environ.get("MJW_FUSED_GLOBAL_C", "0") == "1"
# row state (J qacc - aref, zone) in shared memory between phases instead of register slots
_ROWSH = os.environ.get("MJW_FUSED_ROWSH", "1") == "1"
_PAD_SHARED = int(
  os.environ.get("MJW_FUSED_PAD_SHARED", "0")
)  # experiment: bytes of unused shared memory  # M in a global scratch (smaller shared)
# J' f: "seq" walks the rows with a force one at a time, the lanes on its nonzeros (no atomics: shared
# float atomics are CAS loops whose divergence costs the rest of the kernel its convergence); "atomic"
# scatters every lane's rows with shared atomics
_JTF_SEQ = os.environ.get("MJW_FUSED_JTF", "seq") == "seq"
# J' f of the contact rows per contact from the compact contact Jacobians (NablaEngine's rows_jtf):
# frame forces from the pyramid rows' forces, then one update over the support per contact
_CJTF = os.environ.get("MJW_FUSED_CJTF") == "1"
# with lean records: C updated per changed contact on its support (J' dC J, dC the 5 pyramid coefficients)
_HAND_ASM = os.environ.get("MJW_FUSED_HAND_ASM") == "1"
# with lean records: the contacts' part of H added at every factorization, grouped by support
# (NablaEngine's hessian); C keeps the other rows
_HAND_FULL = os.environ.get("MJW_FUSED_HAND_FULL") == "1"
# experiment: the factorization as a separate (not inlined) function, NablaEngine's __noinline__
# chol_solve_bcast; slower here (MJW_FUSED_FACTOR_INLINE=0)
_FACTOR_INLINE = False if os.environ.get("MJW_FUSED_FACTOR_INLINE") == "0" else None
# experiment: phases compiled out (results wrong) to attribute register use
STUB = set(os.environ.get("MJW_FUSED_STUB", "").split(","))
# experiment: phases run twice (same results) to measure their in-kernel wall cost
_DBL = set(os.environ.get("MJW_FUSED_DOUBLE", "").split(","))
REP_FACTOR, REP_LSSETUP, REP_LS = (2 if k in _DBL else 0 if k in STUB else 1 for k in ("factor", "lssetup", "ls"))
REP_LS_EXACT = REP_LS if _LS_EXACT else 0
REP_LS = 0 if _LS_EXACT else REP_LS
REP_JTF, REP_JV, REP_STAGE = (2 if k in _DBL else 1 for k in ("jtf", "jv", "stage"))


@wp.func_native(
  """
float v = x;
v += __shfl_xor_sync(0xffffffffu, v, 16);
v += __shfl_xor_sync(0xffffffffu, v, 8);
v += __shfl_xor_sync(0xffffffffu, v, 4);
v += __shfl_xor_sync(0xffffffffu, v, 2);
v += __shfl_xor_sync(0xffffffffu, v, 1);
return v;
"""
)
def _warp_sum(x: float) -> float: ...


_vec8 = wp.types.vector(length=8, dtype=float)


@wp.func_native(
  """
const unsigned full = 0xffffffffu;
const int lane = threadIdx.x & 31;
float v[8];
for (int i = 0; i < 8; i++) v[i] = x[i];
// halving butterfly: each step keeps half the values and adds the partner's other half
bool hi = lane & 16;
for (int i = 0; i < 4; i++) { float s = hi ? v[i] : v[i + 4]; float k = hi ? v[i + 4] : v[i]; v[i] = k + __shfl_xor_sync(full, s, 16); }
hi = lane & 8;
for (int i = 0; i < 2; i++) { float s = hi ? v[i] : v[i + 2]; float k = hi ? v[i + 2] : v[i]; v[i] = k + __shfl_xor_sync(full, s, 8); }
hi = lane & 4;
{ float s = hi ? v[0] : v[1]; float k = hi ? v[1] : v[0]; v[0] = k + __shfl_xor_sync(full, s, 4); }
v[0] += __shfl_xor_sync(full, v[0], 2);
v[0] += __shfl_xor_sync(full, v[0], 1);
// sum j sits on the lanes with bits (16, 8, 4) = j's bits (4, 2, 1)
wp::vec_t<8, wp::float32> r;
for (int j = 0; j < 8; j++) r[j] = __shfl_sync(full, v[0], ((j & 4) << 2) | ((j & 2) << 2) | ((j & 1) << 2));
return r;
"""
)
def _warp_sum8(x: _vec8) -> _vec8: ...


@wp.func
def _warp_sum333(a: wp.vec3, b: wp.vec3, c: wp.vec3) -> wp.mat33:
  """Rows: the warp sums of a, b and c (17 + 5 shuffles instead of 45)."""
  s = _warp_sum8(_vec8(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1]))
  return wp.mat33(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], _warp_sum(c[2]))


@wp.func
def _warp_sum3(v: wp.vec3) -> wp.vec3:
  return wp.vec3(_warp_sum(v[0]), _warp_sum(v[1]), _warp_sum(v[2]))


@wp.func_native("return __any_sync(0xffffffffu, p);")
def _warp_any(p: int) -> int: ...


@wp.func_native("return __all_sync(0xffffffffu, p);")
def _warp_all(p: int) -> int: ...


@wp.func_native("return __shfl_sync(0xffffffffu, x, src);")
def _shfl_f(x: float, src: int) -> float: ...


@wp.func_native("return __ballot_sync(0xffffffffu, p);")
def _ballot(p: int) -> wp.uint32: ...


@wp.func_native("return __popc(x & ((1u << lane) - 1u));")
def _rank_below(x: wp.uint32, lane: int) -> int: ...


@wp.func_native("return __popc(x);")
def _popc(x: wp.uint32) -> int: ...


@wp.func_native("return __shfl_sync(0xffffffffu, x, src);")
def _shfl_u(x: wp.uint32, src: int) -> wp.uint32: ...


@wp.func_native(
  "unsigned lo = (unsigned)m, hi = (unsigned)(m >> 32); int c = __popc(lo);\n"
  "return k < c ? (int)__fns(lo, 0, k + 1) : 32 + (int)__fns(hi, 0, k - c + 1);"
)
def _nth_bit64(m: wp.uint64, k: int) -> int: ...


@wp.func_native("return __match_any_sync(0xffffffffu, k);")
def _match_any64(k: wp.uint64) -> wp.uint32: ...


@wp.func_native("return ((unsigned long long)hi << 32) | lo;")
def _mk64(lo: wp.uint32, hi: wp.uint32) -> wp.uint64: ...


@wp.func_native("return (unsigned)m;")
def _lo32(m: wp.uint64) -> wp.uint32: ...


@wp.func_native("return (unsigned)(m >> 32);")
def _hi32(m: wp.uint64) -> wp.uint32: ...


@wp.func_native("return __ffs(x) - 1;")
def _ffs(x: wp.uint32) -> int: ...


@wp.func_native("return x & (x - 1u);")
def _clear_low32(x: wp.uint32) -> wp.uint32: ...


@wp.func_native("__syncwarp();")
def _syncwarp(): ...


@wp.func_native("return threadIdx.x & 31;")
def _lane_id() -> int: ...


# Warp votes for values that are the same on every lane: the compiler then treats branches and loop
# bounds on them as uniform, without divergence checks around the shuffles they contain (NablaEngine's
# UNIFORM). MJW_FUSED_UNIFORM=0 disables them.
_UNIFORM = os.environ.get("MJW_FUSED_UNIFORM", "1") == "1"
if _UNIFORM:

  @wp.func_native("return __all_sync(0xffffffffu, c);")
  def _uni(c: int) -> int: ...

  @wp.func_native("int u = 0;\nfor (int b = 0; b < bits; b++) u |= (int)__any_sync(0xffffffffu, (x >> b) & 1) << b;\nreturn u;")
  def _uni_int(x: int, bits: int) -> int: ...

else:

  @wp.func
  def _uni(c: int) -> int:
    return c

  @wp.func
  def _uni_int(x: int, bits: int) -> int:
    return x


@wp.func_native("return ((m >> i) & 1ull) ? __popcll(m & ((1ull << i) - 1ull)) : -1;")
def _bit_rank(m: wp.uint64, i: int) -> int: ...


@wp.func_native("return __ffsll((long long)m) - 1;")
def _low_bit(m: wp.uint64) -> int: ...


@wp.func_native("return m & (m - 1ull);")
def _clear_low(m: wp.uint64) -> wp.uint64: ...


@wp.func_native("return __popcll(m);")
def _popc64(m: wp.uint64) -> int: ...


@wp.func_native("return clock64();")
def _clock() -> wp.int64: ...


PHASES = ["init", "constraint+grad", "assembly", "factor", "trisolve", "ls setup", "ls loop", "update"]
_P_FACTORS = 8  # prof column: factorizations
_P_TOTAL = 9  # prof column: cycles of the world
_P_NEFC = 10
_P_NITER = 11
NPROF = 12


@cache_kernel
def _solve_fused(
  nv: int,
  njmax: int,
  sparse: bool,
  warmstart: bool,
  run_qacc_smooth: bool,
  prof: bool,
  compact: bool = False,
  jnnz: int = 0,
  flat: bool = True,
  hand_k: int = 0,
  hand_lean: bool = False,
  impl_tail: bool = False,
  impl_act: bool = False,
  impl_damper: bool = False,
  persist: int = 0,
):
  from mujoco_warp._src import solver as S  # noqa: PLC0415 (solver imports this module)

  ev_zero = S._compute_efc_eval_pt_alpha_zero_pyramidal
  ev_one4 = S._compute_efc_eval_pt_pyramidal

  @wp.func
  def ev_one(
    efcid: int, alpha: float, ne: int, nf: int, efc_D: float, efc_frictionloss: wp.array[float], jaref: float, jv: float
  ) -> wp.vec3:
    # (cost(alpha) - cost(0), grad, hessian of the row; the fourth component is cost(0))
    v = ev_one4(efcid, alpha, ne, nf, efc_D, efc_frictionloss, jaref, jv)
    return wp.vec3(v[0], v[1], v[2])

  ev_three = S._compute_efc_eval_pt_3alphas_pyramidal
  ev_quad = S._eval_pt
  ev_quad3 = S._eval_pt_3alphas
  in_bracket = S._in_bracket
  NOISE_EPS = S._ALPHA_NOISE_EPS

  NV = nv
  NJ = njmax
  SPARSE = sparse
  PROF = prof
  RT = (njmax + 31) // 32  # row slots per lane: row lane + 32 t
  NTRI = NV * (NV + 1) // 2
  NH = min(NV, 32)  # factor rows in register windows
  NT = NV - NH  # tail rows (nv > 32), replicated on all lanes
  HV = (NT + 1 + 3) // 4  # float4 loads of the broadcast header (tail entries and y_k)
  HS = 4 * HV
  # assembly: 4 x 4 tiles of the lower triangle, at most TPL per lane (tile lane + 32 b); rows are
  # staged as dense rows of stride NVP in chunks of CH in the (free) factor buffer
  NB = (NV + 3) // 4
  NVP = 4 * NB
  NTILE = NB * (NB + 1) // 2
  TPL = (NTILE + 31) // 32
  CH = min(32, NTRI // NVP)
  vecw = wp.types.vector(length=NH, dtype=float)
  vect = wp.types.vector(length=max(NT, 1), dtype=float)
  vectb = wp.types.vector(length=max(NT * (NT + 1) // 2, 1), dtype=float)
  vect1 = wp.types.vector(length=NT + 1, dtype=float)
  veca = wp.types.vector(length=16 * TPL, dtype=float)
  rowf = wp.types.vector(length=RT, dtype=float)
  rowi = wp.types.vector(length=RT, dtype=int)
  V_QACC, V_MA, V_QSM, V_GRAD, V_P, V_MP, V_JTF = (k * NV for k in range(7))
  # compact contact Jacobians (constraint.contact_compact): a world's contacts (at most NCMAX, else
  # the row path) are listed in shared memory; their frame forces use sR's [2 NJ, 2 NJ + 3 NCMAX)
  IMPL_TAIL = impl_tail  # implicitfast integration after the solve (step only; see forward.step)
  if impl_tail:
    from mujoco_warp._src import forward as F  # noqa: PLC0415
    from mujoco_warp._src import util_misc  # noqa: PLC0415

    next_position_jnt = F._next_position_jnt
    dof_damping_total = util_misc.dof_damping_total
    poly_force_deriv = util_misc._poly_force_deriv
  HAND = hand_k > 0 and _JTF_SEQ  # per-world contact records (constraint.contact_hand)
  HASM = HAND and hand_lean and _HAND_ASM and not _HAND_FULL
  HFULL = HAND and hand_lean and _HAND_FULL
  HLEAN = HAND and hand_lean  # contact rows with a record have no efc.J: J v and staging from the records
  HK = max(hand_k, 1)
  HPAIRS = (HK * (HK + 1) // 2 + 31) // 32
  vecp = wp.types.vector(length=max(HPAIRS, 1), dtype=float)
  vecpi = wp.types.vector(length=max(HPAIRS, 1), dtype=int)
  NCS = 64  # constraint.HAND_NCS
  CJTF = compact and _CJTF and _JTF_SEQ and not HAND
  COMPACT = compact and not CJTF and not HAND  # (the per-dof gather variant)
  COMPACT_JV = compact and _COMPACT_JV  # J v of the contact rows from the compact Jacobians too
  NCMAX = min(64, NJ // 3)
  T_PYR = int(types.ConstraintType.CONTACT_PYRAMIDAL.value)
  T_FRL = int(types.ConstraintType.CONTACT_FRICTIONLESS.value)

  # shared buffers (one world per block); op 0 reads, 1 writes, 2 adds atomically
  @wp.func_native(f"__shared__ float buf[{NTRI}]; if (op == 1) buf[i] = v; return buf[i];")
  def sL(op: int, i: int, v: float) -> float: ...  # H, then its factor; assembly staging

  @wp.func_native(
    f"__shared__ float buf[{NTRI}]; if (op == 1) buf[i] = v; else if (op == 2) atomicAdd(&buf[i], v); return buf[i];"
  )
  def sC(op: int, i: int, v: float) -> float: ...  # C, the constraint part of H (the tail: qDeriv)

  @wp.func_native(f"__shared__ float buf[{1 if _GLOBAL_M else NTRI}]; if (op == 1) buf[i] = v; return buf[i];")
  def sM(op: int, i: int, v: float) -> float: ...

  @wp.func_native(
    f"__shared__ float buf[{7 * NV}]; if (op == 1) buf[i] = v; else if (op == 2) atomicAdd(&buf[i], v); return buf[i];"
  )
  def sV(op: int, i: int, v: float) -> float: ...

  @wp.func_native(
    f"__shared__ float buf[{32 + _PAD_SHARED // 4}]; if (op == 1) buf[i] = v; else if (op == 3) buf[{32 + _PAD_SHARED // 4} - 1] = v; return buf[i];"
  )
  def sb(op: int, i: int, v: float) -> float: ...  # signs of the staged rows (op 3: touches the padding)

  # line search rows: jaref at r, jv at O_JV + r, D at O_D + r; with the row state in shared memory
  # (ROWSH) jaref is read from it and the buffer holds jv and D only
  RSH_LS = _ROWSH and not COMPACT
  O_JV = 0 if RSH_LS else NJ
  O_D = NJ if RSH_LS else 2 * NJ

  @wp.func_native(f"__shared__ float buf[{(2 if RSH_LS else 3) * NJ}]; if (op == 1) buf[i] = v; return buf[i];")
  def sR(op: int, i: int, v: float) -> float: ...

  @wp.func
  def ls_jaref(r: int) -> float:
    if wp.static(RSH_LS):
      return sX(0, r, 0.0)
    return sR(0, r, 0.0)

  @wp.func_native(f"__shared__ int buf[{NCMAX}]; if (op == 1) buf[i] = v; return buf[i];")
  def sCi(op: int, i: int, v: int) -> int: ...  # the world's contacts (conid)

  @wp.func
  def contact_rows(
    c: int,
    nefc: int,
    contact_efc_address_in: wp.array2d[int],
    contact_dim_in: wp.array[int],
    contact_friction_in: wp.array2d[float],
  ) -> wp.vec4:
    """(conid, first row, rows below nefc, condim) of the world's contact c."""
    cid = sCi(0, c, 0)
    r0 = contact_efc_address_in[cid, 0]
    condim = contact_dim_in[cid]
    nr = 1
    if condim > 1:
      nr = 4
    return wp.vec4(float(cid), float(r0), float(wp.min(nr, nefc - r0)), float(condim))

  @wp.func
  def contact_jv(
    lane: int,
    ncw: int,
    nefc: int,
    off: int,
    contact_efc_address_in: wp.array2d[int],
    contact_dim_in: wp.array[int],
    contact_friction_in: wp.array2d[float],
    cJ_in: wp.array3d[float],
    cmask_in: wp.array[wp.uint64],
  ):
    """J v of the contact rows into sR[NJ + r], v the shared dof vector at off."""
    for c in range(lane, ncw, 32):
      info = contact_rows(c, nefc, contact_efc_address_in, contact_dim_in, contact_friction_in)
      cid = int(info[0])
      r0 = int(info[1])
      nr = int(info[2])
      mk = cmask_in[cid]
      u0 = float(0.0)
      u1 = float(0.0)
      u2 = float(0.0)
      tangent = info[3] > 1.0
      for k in range(_popc64(mk)):
        v = sV(0, off + _low_bit(mk), 0.0)
        mk = _clear_low(mk)
        u0 += cJ_in[cid, 0, k] * v
        if tangent:
          u1 += cJ_in[cid, 1, k] * v
          u2 += cJ_in[cid, 2, k] * v
      if tangent:
        mu1 = contact_friction_in[cid, 0] * u1
        mu2 = contact_friction_in[cid, 1] * u2
        sR(1, NJ + r0, u0 + mu1)
        if nr > 1:
          sR(1, NJ + r0 + 1, u0 - mu1)
        if nr > 2:
          sR(1, NJ + r0 + 2, u0 + mu2)
        if nr > 3:
          sR(1, NJ + r0 + 3, u0 - mu2)
      else:
        sR(1, NJ + r0, u0)

  # Cholesky broadcast, two halves of HS + 32: [0, NT) the tail rows' L[NH + t][k], NT y_k,
  # HS + (j - k - 1) L[j][k]; op 1 writes v[0] at i, 0 reads 4 at i (16-byte aligned)
  sbx_src = (
    f"__shared__ __align__(16) float buf[{2 * (HS + 32)}];\n"
    "if (op == 1) { buf[i] = v[0]; return v; }\n"
    "float4 c = *reinterpret_cast<const float4*>(&buf[i]);\n"
    "return wp::vec4(c.x, c.y, c.z, c.w);"
  )

  @wp.func_native(sbx_src)
  def sbx(op: int, i: int, v: wp.vec4) -> wp.vec4: ...

  @wp.func
  def tri(i: int, j: int) -> int:
    return i * (i + 1) // 2 + j

  @wp.func_native(f"float* c = ((float*)a.data) + (long long)w * {NTRI} + e; if (op == 1) *c = v; return *c;")
  def cg(op: int, a: wp.array2d[float], w: int, e: int, v: float) -> float: ...

  @wp.func
  def cget(Cg: wp.array2d[float], w: int, e: int) -> float:
    if wp.static(_GLOBAL_C):
      return cg(0, Cg, w, e, 0.0)
    return sC(0, e, 0.0)

  @wp.func
  def cset(Cg: wp.array2d[float], w: int, e: int, v: float):
    if wp.static(_GLOBAL_C):
      cg(1, Cg, w, e, v)
    else:
      sC(1, e, v)

  # (32 RT: rows lane + 32 t past njmax are written too)
  @wp.func_native(f"__shared__ float buf[{32 * RT if _ROWSH else 1}]; if (op == 1) buf[i] = v; return buf[i];")
  def sX(op: int, i: int, v: float) -> float: ...

  @wp.func_native(
    f"__shared__ signed char buf[{32 * RT if _ROWSH else 1}]; if (op == 1) buf[i] = (signed char)v; return buf[i];"
  )
  def sS(op: int, i: int, v: int) -> int: ...

  @wp.func
  def xget(rx: rowf, t: int, lane: int) -> float:
    if wp.static(_ROWSH):
      return sX(0, lane + 32 * t, 0.0)
    return rx[t]

  @wp.func
  def xset(rx: rowf, t: int, lane: int, v: float) -> rowf:
    if wp.static(_ROWSH):
      sX(1, lane + 32 * t, v)
      return rx
    out = rx
    out[t] = v
    return out

  @wp.func
  def sget(rs: rowi, t: int, lane: int) -> int:
    if wp.static(_ROWSH):
      return sS(0, lane + 32 * t, 0)
    return rs[t]

  @wp.func
  def sset(rs: rowi, t: int, lane: int, v: int) -> rowi:
    if wp.static(_ROWSH):
      sS(1, lane + 32 * t, v)
      return rs
    out = rs
    out[t] = v
    return out

  @wp.func_native(f"return ((const float*)a.data)[(long long)w * {NCS * 3 * HK} + i];")
  def ldhj(a: wp.array2d[float], w: int, i: int) -> float: ...

  @wp.func_native(
    f"__shared__ signed char buf[{32 * RT if HLEAN else 1}]; if (op == 1) buf[i] = (signed char)v; return buf[i];"
  )
  def sMap(op: int, i: int, v: int) -> int: ...  # row -> its contact's slot (-1: the row path)

  @wp.func
  def hand_jv(
    lane: int,
    w: int,
    ncw: int,
    off: int,
    hmeta_in: wp.array2d[wp.vec4],
    hmask_in: wp.array2d[wp.uint64],
    hJ_in: wp.array2d[float],
  ):
    """J v of the rows with a contact record into sR[O_JV + r] (v the shared dof vector at off)."""
    for q in range(lane, 3 * ncw, 32):  # one (contact, frame direction) per lane; dots to O_D + q
      c = q // 3
      mk = hmask_in[w, c]
      jb = q * HK
      u = float(0.0)
      for k in range(_popc64(mk)):
        u += ldhj(hJ_in, w, jb + k) * sV(0, off + _low_bit(mk), 0.0)
        mk = _clear_low(mk)
      sR(1, O_D + q, u)
    _syncwarp()
    for c in range(lane, ncw, 32):  # the pyramid rows n + mu1 t1, n - mu1 t1, n + mu2 t2, n - mu2 t2
      meta = hmeta_in[w, c]
      r0 = int(meta[0])
      nr = int(meta[1])
      un = sR(0, O_D + 3 * c, 0.0)
      u1 = meta[2] * sR(0, O_D + 3 * c + 1, 0.0)
      u2 = meta[3] * sR(0, O_D + 3 * c + 2, 0.0)
      sR(1, O_JV + r0, un + u1)
      if nr > 1:
        sR(1, O_JV + r0 + 1, un - u1)
      if nr > 2:
        sR(1, O_JV + r0 + 2, un + u2)
      if nr > 3:
        sR(1, O_JV + r0 + 3, un - u2)
    _syncwarp()

  @wp.func
  def mget(Mg: wp.array2d[float], w: int, e: int) -> float:
    if wp.static(_GLOBAL_M):
      return cg(0, Mg, w, e, 0.0)
    return sM(0, e, 0.0)

  @wp.func
  def trim(i: int, j: int) -> int:
    a = wp.max(i, j)
    return a * (a + 1) // 2 + wp.min(i, j)

  @wp.func
  def row_kind(r: int, ne: int, nf: int) -> int:
    if r < ne:
      return 0
    if r < ne + nf:
      return 1
    return 2

  # experiment (MJW_FUSED_FLATVAR): "strides" runtime strides without the negative-index wrap,
  # "wrap" the compile-time stride with Warp's wrap; default: compile-time stride, no wrap
  _fv = os.environ.get("MJW_FUSED_FLATVAR", "inner")
  if _fv == "strides":
    _l2 = "*(const {t}*)((const char*)a.data + (long long)w * a.strides[0] + (long long)r * a.strides[1])"
    _l3 = "*(const {t}*)((const char*)a.data + (long long)w * a.strides[0] + (long long)i * a.strides[2])"
  elif _fv == "inner":  # contiguous: the innermost stride is sizeof(T), the outer ones runtime
    _l2 = "*(const {t}*)((const char*)a.data + (long long)w * a.strides[0] + (long long)r * sizeof({t}))"
    _l3 = "*(const {t}*)((const char*)a.data + (long long)w * a.strides[0] + (long long)i * sizeof({t}))"
  elif _fv == "wrap":
    _l2 = f"((const {{t}}*)a.data)[(long long)w * {NJ} + (r < 0 ? r + a.shape[1] : r)]"
    _l3 = "((const {t}*)a.data)[(long long)w * a.shape[2] + (i < 0 ? i + a.shape[2] : i)]"
  else:
    _l2 = f"((const {{t}}*)a.data)[(long long)w * {NJ} + r]"
    _l3 = "((const {t}*)a.data)[(long long)w * a.shape[2] + i]"

  @wp.func_native("return " + _l2.format(t="float") + ";")
  def ldrf(a: wp.array2d[float], w: int, r: int) -> float: ...

  @wp.func_native("return " + _l2.format(t="int") + ";")
  def ldri(a: wp.array2d[int], w: int, r: int) -> int: ...

  @wp.func_native("return " + _l3.format(t="float") + ";")
  def ldjf(a: wp.array3d[float], w: int, i: int) -> float: ...

  @wp.func_native("return " + _l3.format(t="int") + ";")
  def ldji(a: wp.array3d[int], w: int, i: int) -> int: ...

  FLAT = _FLAT and flat  # the native contiguous loads (innermost stride sizeof(T))
  JNNZ = jnnz  # row stride of the 1-D J (flat1d)
  ROWF = wp.array[float] if _FLAT1D else wp.array2d[float]
  ROWI = wp.array[int] if _FLAT1D else wp.array2d[int]
  JF = wp.array[float] if _FLAT1D else wp.array3d[float]
  JI = wp.array[int] if _FLAT1D else wp.array3d[int]

  @wp.func
  def _fl_view(a: ROWF, w: int) -> wp.array[float]:
    if wp.static(_FLAT1D):
      return a  # (unused: flat1d needs MJW_FUSED_LS=exact)
    return a[w]

  @wp.func
  def rowval(a: ROWF, w: int, r: int) -> float:
    if wp.static(FLAT):
      return ldrf(a, w, r)
    if wp.static(_FLAT1D):
      return a[w * NJ + r]
    if wp.static(_VIEW):
      aw = a[w]
      return aw[r]
    if wp.static(not FLAT and not _VIEW and not _FLAT1D):
      return a[w, r]
    return 0.0

  @wp.func
  def rowint(a: ROWI, w: int, r: int) -> int:
    if wp.static(FLAT):
      return ldri(a, w, r)
    if wp.static(_FLAT1D):
      return a[w * NJ + r]
    if wp.static(_VIEW):
      aw = a[w]
      return aw[r]
    if wp.static(not FLAT and not _VIEW and not _FLAT1D):
      return a[w, r]
    return 0

  @wp.func
  def row_nnz(rownnz: ROWI, w: int, r: int) -> int:
    if wp.static(SPARSE):
      return rowint(rownnz, w, r)
    return NV

  @wp.func
  def row_adr(rowadr: ROWI, w: int, r: int) -> int:
    if wp.static(SPARSE):
      return rowint(rowadr, w, r)
    return 0

  @wp.func
  def row_col(rowadr: int, colind: JI, w: int, k: int) -> int:
    if wp.static(SPARSE):
      if wp.static(FLAT):
        return ldji(colind, w, rowadr + k)
      if wp.static(_FLAT1D):
        return colind[w * JNNZ + rowadr + k]
      if wp.static(_VIEW):
        cw = colind[w, 0]
        return cw[rowadr + k]
      if wp.static(not FLAT and not _VIEW and not _FLAT1D):
        return colind[w, 0, rowadr + k]
    return k

  @wp.func
  def row_val(rowadr: int, J: JF, w: int, r: int, k: int) -> float:
    if wp.static(SPARSE):
      if wp.static(FLAT):
        return ldjf(J, w, rowadr + k)
      if wp.static(_FLAT1D):
        return J[w * JNNZ + rowadr + k]
      if wp.static(_VIEW):
        jw = J[w, 0]
        return jw[rowadr + k]
      if wp.static(not FLAT and not _VIEW and not _FLAT1D):
        return J[w, 0, rowadr + k]
    if wp.static(not SPARSE):
      return J[w, r, k]
    return 0.0

  @wp.func
  def row_dot(rowadr: int, nnz: int, colind: JI, J: JF, w: int, r: int, off: int) -> float:
    """J_r . v for the shared dof vector at offset off."""
    s = float(0.0)
    for k in range(nnz):
      s += row_val(rowadr, J, w, r, k) * sV(0, off + row_col(rowadr, colind, w, k), 0.0)
    return s

  @wp.func
  def row_piece(x: float, D: float, f: float, kind: int) -> wp.vec2:
    """(state, -force) of a row at x = J qacc - aref; kind 0 eq, 1 friction, 2 ineq."""
    if kind == 1:
      rf = f / wp.max(D, types.MJ_MINVAL)
      if x <= -rf:
        return wp.vec2(float(_LINEARNEG), -f)
      if x >= rf:
        return wp.vec2(float(_LINEARPOS), f)
    elif kind == 2:
      if x >= 0.0:
        return wp.vec2(float(_SATISFIED), 0.0)
    return wp.vec2(float(_QUADRATIC), D * x)

  @wp.func
  def ls_piece(x: float, D: float, f: float, kind: int) -> wp.vec3:
    """(zone, cost derivative, curvature) of a row at x: zone 0 inactive, 1 quadratic, 2 / 3 linear friction."""
    if kind == 1:
      rf = f / wp.max(D, types.MJ_MINVAL)
      if x <= -rf:
        return wp.vec3(2.0, -f, 0.0)
      if x >= rf:
        return wp.vec3(3.0, f, 0.0)
    elif kind == 2:
      if x >= 0.0:
        return wp.vec3(0.0, 0.0, 0.0)
    return wp.vec3(1.0, D * x, D)

  @wp.func
  def ls_cost(x: float, D: float, f: float, kind: int) -> float:
    if kind == 1:
      rf = f / wp.max(D, types.MJ_MINVAL)
      if x <= -rf:
        return -f * x - 0.5 * rf * f
      if x >= rf:
        return f * x - 0.5 * rf * f
    elif kind == 2:
      if x >= 0.0:
        return 0.0
    return 0.5 * D * x * x

  @wp.func
  def mark(prof_out: wp.array2d[wp.int64], w: int, lane: int, phase: int, t0: wp.int64) -> wp.int64:
    if wp.static(PROF):
      _syncwarp()
      t = _clock()
      if lane == 0:
        prof_out[w, phase] = prof_out[w, phase] + (t - t0)
      return t
    return t0

  @wp.func(inline=_FACTOR_INLINE)
  def factor_solve(lane: int, nh: int) -> wp.vec4:
    """Factorizes H (in sL) in place and solves L L' x = grad: (x0, x1, id0, id1) of the lane."""
    id0 = float(1.0)
    id1 = float(1.0)
    x0 = float(0.0)
    x1 = float(0.0)
    if wp.static("factor" not in STUB):
      win = vecw()
      for m in range(wp.static(NH)):
        if m <= lane and lane < NH:
          win[m] = sL(0, tri(lane, m), 0.0)
      T = vect()  # lane j: A[NH + tt][j]
      TB = vectb()  # the tail block
      bt = vect()  # its right-hand side
      for tt in range(wp.static(NT)):
        if lane < NH:
          T[tt] = sL(0, tri(NH + tt, lane), 0.0)
        bt[tt] = sV(0, V_GRAD + NH + tt, 0.0)
        for tu in range(wp.static(NT)):
          if wp.static(tu <= tt):
            TB[wp.static(tt * (tt + 1) // 2 + tu)] = sL(0, tri(NH + tt, NH + tu), 0.0)
      y = float(0.0)
      if lane < NH:
        y = sV(0, V_GRAD + lane, 0.0)
      _syncwarp()
      dn = win[0]  # lane k's pivot at step k
      if wp.static("kloop" not in STUB):
        for k in range(nh):
          bo = (k & 1) * (HS + 32)
          dkk = wp.max(_shfl_f(dn, k), types.MJ_MINVAL)
          inv = 1.0 / wp.sqrt(dkk)
          l = float(0.0)
          if lane > k and lane < NH:
            l = win[0] * inv
            sL(1, tri(lane, k), l)
            sbx(1, bo + HS + lane - k - 1, wp.vec4(l, 0.0, 0.0, 0.0))
          if lane == k:
            id0 = inv
            y = y * inv
            sbx(1, bo + NT, wp.vec4(y, 0.0, 0.0, 0.0))
            for tt in range(wp.static(NT)):
              lt = T[tt] * inv
              T[tt] = lt
              sL(1, tri(NH + tt, k), lt)
              sbx(1, bo + tt, wp.vec4(lt, 0.0, 0.0, 0.0))
          if wp.static(NH > 1):
            dn = win[1] - l * l
          _syncwarp()
          hdr = vect1()
          for hv in range(wp.static(HV)):
            c4 = sbx(0, bo + 4 * hv, wp.vec4())
            for jj in range(wp.static(4)):
              if wp.static(4 * hv + jj <= NT):
                hdr[wp.static(4 * hv + jj)] = c4[jj]
          yk = hdr[NT]
          y = y - l * yk
          for tt in range(wp.static(NT)):
            T[tt] = T[tt] - hdr[tt] * l
            bt[tt] = bt[tt] - hdr[tt] * yk
            for tu in range(wp.static(NT)):
              if wp.static(tu <= tt):
                TB[wp.static(tt * (tt + 1) // 2 + tu)] = TB[wp.static(tt * (tt + 1) // 2 + tu)] - hdr[tt] * hdr[tu]
          for grp in range(wp.static((NH + 2) // 4)):
            c = sbx(0, bo + HS + 4 * grp, wp.vec4())
            for jj in range(wp.static(4)):
              if wp.static(4 * grp + jj < NH - 1):
                win[wp.static(4 * grp + jj)] = win[wp.static(4 * grp + jj + 1)] - l * c[jj]
          win[NH - 1] = 0.0
      # the tail block (factor, forward, backward), replicated on every lane; lane 0 stores it
      xt = vect()
      if wp.static("tail" not in STUB):
        for tt in range(wp.static(NT)):
          dtt = wp.max(TB[wp.static(tt * (tt + 1) // 2 + tt)], types.MJ_MINVAL)
          isq = 1.0 / wp.sqrt(dtt)
          if lane == tt:
            id1 = isq
          for tv_ in range(wp.static(NT)):
            if wp.static(tv_ > tt):
              lv = TB[wp.static(tv_ * (tv_ + 1) // 2 + tt)] * isq
              TB[wp.static(tv_ * (tv_ + 1) // 2 + tt)] = lv
              if lane == 0:
                sL(1, tri(NH + tv_, NH + tt), lv)
          for tv_ in range(wp.static(NT)):
            for tu in range(wp.static(NT)):
              if wp.static(tv_ > tt and tu > tt and tu <= tv_):
                TB[wp.static(tv_ * (tv_ + 1) // 2 + tu)] = (
                  TB[wp.static(tv_ * (tv_ + 1) // 2 + tu)]
                  - TB[wp.static(tv_ * (tv_ + 1) // 2 + tt)] * TB[wp.static(tu * (tu + 1) // 2 + tt)]
                )
          yt = bt[tt]
          for tu in range(wp.static(NT)):
            if wp.static(tu < tt):
              yt = yt - TB[wp.static(tt * (tt + 1) // 2 + tu)] * xt[tu]
          xt[tt] = yt * isq
          bt[tt] = isq
        for ttb in range(wp.static(NT)):
          tt = wp.static(NT - 1) - ttb
          xv = xt[tt]
          for tv_ in range(wp.static(NT)):
            if tv_ > tt:
              xv = xv - TB[tv_ * (tv_ + 1) // 2 + tt] * xt[tv_]
          xt[tt] = xv * bt[tt]
        for tt in range(wp.static(NT)):
          y = y - T[tt] * xt[tt]
      _syncwarp()
      # backward on rows < NH, column by column
      if wp.static("bwd" not in STUB):
        for kk in range(nh):
          kb = nh - 1 - kk
          xk = _shfl_f(y * id0, kb)
          if lane == kb:
            y = xk
          elif lane < kb:
            y = y - sL(0, tri(kb, lane), 0.0) * xk
      if lane < NH:
        x0 = y
      for tt in range(wp.static(NT)):
        if lane == tt:
          x1 = xt[tt]
      _syncwarp()
    return wp.vec4(x0, x1, id0, id1)

  @wp.func(inline=_TAIL_INLINE)
  def impl_tail_fn(
    w: int,
    lane: int,
    nh: int,
    Mg: wp.array2d[float],
    M_elemid: wp.array2d[int],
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
    moment_rownnz_in: wp.array2d[int],
    moment_rowadr_in: wp.array2d[int],
    moment_colind_in: wp.array2d[int],
    actuator_moment_in: wp.array2d[float],
    impl_vel_in: wp.array2d[float],
    qvel_in: wp.array2d[float],
    qpos_in: wp.array2d[float],
    qvel_next_out: wp.array2d[float],
    qpos_next_out: wp.array2d[float],
  ):
    # implicitfast (NablaEngine's k_post): A = M - h qDeriv, A x = M qacc, then the next qvel, qpos
    # (to scratch arrays: forward's later stages still read the current state)
    dt = opt_timestep[w % opt_timestep.shape[0]]
    _syncwarp()
    for e in range(lane, NTRI, 32):
      sC(1, e, 0.0)
    _syncwarp()
    if wp.static(impl_act):
      for a in range(lane, impl_vel_in.shape[1], 32):
        vel = impl_vel_in[w, a]
        if vel != 0.0:
          mrn = moment_rownnz_in[w, a]
          mra = moment_rowadr_in[w, a]
          for i in range(mrn):
            mi = actuator_moment_in[w, mra + i]
            dofi = moment_colind_in[w, mra + i]
            for j in range(i + 1):
              mj = actuator_moment_in[w, mra + j]
              dofj = moment_colind_in[w, mra + j]
              if mi != 0.0 and mj != 0.0 and M_elemid[dofi, dofj] >= 0:
                sC(2, tri(wp.max(dofi, dofj), wp.min(dofi, dofj)), mi * mj * vel)
      _syncwarp()
    for e in range(lane, NTRI, 32):
      i = int((wp.sqrt(float(8 * e + 1)) - 1.0) * 0.5)
      if (i + 1) * (i + 2) // 2 <= e:
        i += 1
      j = e - i * (i + 1) // 2
      q = sC(0, e, 0.0)
      if wp.static(impl_damper):
        if i == j:
          damping, dpoly = dof_damping_total(
            jnt_actuatorid,
            dof_jntid,
            dof_damping,
            dof_dampingpoly,
            actuator_trntype,
            actuator_trnid,
            actuator_damping,
            actuator_dampingpoly,
            actuator_gear,
            w,
            i,
          )
          q -= poly_force_deriv(damping, dpoly, qvel_in[w, i], 1)
      sL(1, e, mget(Mg, w, e) - dt * q)
    for i in range(lane, NV, 32):
      sV(1, V_GRAD + i, sV(0, V_MA + i, 0.0))
    _syncwarp()
    fsi = factor_solve(lane, nh)
    if lane < NH:
      qvel_next_out[w, lane] = qvel_in[w, lane] + dt * fsi[0]
    if wp.static(NT > 0):
      if lane < NT:
        qvel_next_out[w, NH + lane] = qvel_in[w, NH + lane] + dt * fsi[1]
    _syncwarp()
    for jn in range(lane, jnt_type.shape[0], 32):
      next_position_jnt(dt, jnt_type[jn], jnt_qposadr[jn], jnt_dofadr[jn], qpos_in[w], qvel_next_out[w], 1.0, qpos_next_out[w])

  @wp.kernel(
    module="unique",
    enable_backward=False,
    module_options={"fast_math": True, "lineinfo": _LINEINFO},
    cuda_max_registers=_MAXREG if _MAXREG > 0 else None,
  )
  def kernel(
    # Model:
    opt_tolerance: wp.array[float],
    opt_ls_tolerance: wp.array[float],
    opt_iterations: int,
    opt_ls_iterations: int,
    M_elemid: wp.array2d[int],
    Mg: wp.array2d[float],
    Cg: wp.array2d[float],
    # Data in:
    M_in: wp.array2d[float],
    ne_in: wp.array[int],
    nf_in: wp.array[int],
    nefc_in: wp.array[int],
    efc_J_rownnz_in: ROWI,
    efc_J_rowadr_in: ROWI,
    efc_J_colind_in: JI,
    efc_J_in: JF,
    efc_D_in: ROWF,
    efc_aref_in: ROWF,
    efc_frictionloss_in: ROWF,
    efc_type_in: wp.array2d[int],
    efc_id_in: wp.array2d[int],
    contact_efc_address_in: wp.array2d[int],
    contact_dim_in: wp.array[int],
    contact_friction_in: wp.array2d[float],
    cJ_in: wp.array3d[float],
    cmask_in: wp.array[wp.uint64],
    cdof_in: wp.array2d[int],
    hcount_in: wp.array[int],
    hmeta_in: wp.array2d[wp.vec4],
    hmask_in: wp.array2d[wp.uint64],
    hJ_in: wp.array2d[float],
    hncs: int,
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
    moment_rownnz_in: wp.array2d[int],
    moment_rowadr_in: wp.array2d[int],
    moment_colind_in: wp.array2d[int],
    actuator_moment_in: wp.array2d[float],
    impl_vel_in: wp.array2d[float],
    qvel_in: wp.array2d[float],
    qpos_in: wp.array2d[float],
    qvel_next_out: wp.array2d[float],
    qpos_next_out: wp.array2d[float],
    qfrc_smooth_in: wp.array2d[float],
    qacc_warmstart_in: wp.array2d[float],
    qacc_smooth_in: wp.array2d[float],
    # Data out:
    qacc_out: wp.array2d[float],
    efc_Ma_out: wp.array2d[float],
    efc_force_out: wp.array2d[float],
    efc_state_out: wp.array2d[int],
    qfrc_constraint_out: wp.array2d[float],
    solver_niter_out: wp.array[int],
    prof_out: wp.array2d[wp.int64],
    order_in: wp.array[int],
    worlds_in: wp.array[int],
    overflow_io: wp.array[int],
  ):
    w, lane = wp.tid()
    if wp.static(_LANE_MASK):
      lane = _lane_id()  # bounded by 32: lane-strided loops stay short instead of unrolled with a remainder
    # (persist > 0: persist blocks over the list order_in of worlds_in[0] worlds; else one world per block)
    wb = w
    nrep = int(1)
    if wp.static(persist > 0):
      nrep = (worlds_in[0] - wb + wp.static(max(persist, 1)) - 1) // wp.static(max(persist, 1))
    for rep in range(nrep):
      if wp.static(persist > 0):
        w = order_in[wb + rep * wp.static(max(persist, 1))]
      else:
        if order_in:
          w = order_in[w]
        if worlds_in:
          if worlds_in[w] == 0:  # (solver_c solved it)
            continue
      t_start = _clock()
      t0 = t_start
      nefc = _uni_int(wp.min(nefc_in[w], NJ), wp.static(NJ.bit_length()))
      ne = _uni_int(wp.min(ne_in[w], NJ), wp.static(NJ.bit_length()))
      nf = _uni_int(wp.min(nf_in[w], NJ), wp.static(NJ.bit_length()))
      tol = opt_tolerance[w % opt_tolerance.shape[0]]
      ls_tol = opt_ls_tolerance[w % opt_ls_tolerance.shape[0]]
      i0 = lane
      i1 = lane + 32
      # runtime loop bounds (= NV, NH): constant trip counts get fully unrolled, and the unrolled
      # elimination loop alone spills on sm_89
      nv = M_elemid.shape[0]
      nh = wp.min(nv, NH)

      # M (packed) in shared memory, C = 0, and the inverse trace that scales the termination tests
      tr = float(0.0)
      for e in range(lane, NTRI, 32):
        i = int((wp.sqrt(float(8 * e + 1)) - 1.0) * 0.5)
        j = e - i * (i + 1) // 2
        adr = M_elemid[i, j]
        v = float(0.0)
        if adr >= 0:
          v = M_in[w, adr]
        if wp.static(_GLOBAL_M):
          cg(1, Mg, w, e, v)
        else:
          sM(1, e, v)
        cset(Cg, w, e, 0.0)
        if i == j:
          tr += v
      scale = 1.0 / wp.max(types.MJ_MINVAL, _warp_sum(tr))
      if wp.static(_PAD_SHARED > 0):
        if lane == 99:
          sb(3, 0, scale)

      for i in range(lane, NV, 32):
        q = qacc_warmstart_in[w, i]
        if wp.static(run_qacc_smooth):
          use_smooth = bool(nefc == 0)
          if wp.static(not warmstart):
            use_smooth = True
          if use_smooth:
            q = qacc_smooth_in[w, i]
        sV(1, V_QACC + i, q)
        sV(1, V_QSM + i, qfrc_smooth_in[w, i])
      _syncwarp()
      for i in range(lane, NV, 32):
        s = float(0.0)
        for j in range(nv):
          s += mget(Mg, w, trim(i, j)) * sV(0, V_QACC + j, 0.0)
        sV(1, V_MA + i, s)

      # the world's contacts with compact Jacobians; crow bit t: row lane + 32 t is one of their rows
      ncw = int(0)
      crow = int(0)
      if wp.static(COMPACT):
        bad = int(0)
        for t in range(wp.static(RT)):
          r = lane + 32 * t
          first = int(0)
          cid = int(0)
          if r < nefc:
            ty = efc_type_in[w, r]
            if ty == T_PYR or ty == T_FRL:
              crow = crow | (1 << t)
              cid = efc_id_in[w, r]
              if contact_efc_address_in[cid, 0] == r:
                first = 1
                if cmask_in[cid] == wp.uint64(0):
                  bad = 1
          bal = _ballot(first)
          idx = ncw + _rank_below(bal, lane)
          if first != 0 and idx < NCMAX:
            sCi(1, idx, cid)
          ncw += _popc(bal)
        ncw = _uni_int(ncw, wp.static(NJ.bit_length()))
        if _uni(int(_warp_any(bad) != 0 or ncw > NCMAX)) != 0:
          ncw = 0
          crow = 0
        _syncwarp()
        if wp.static(COMPACT_JV):
          contact_jv(lane, ncw, nefc, V_QACC, contact_efc_address_in, contact_dim_in, contact_friction_in, cJ_in, cmask_in)
          _syncwarp()

      if wp.static(HAND):
        ncw = _uni_int(hcount_in[w], 8)
        if wp.static(HLEAN):
          ncw = wp.min(ncw, hncs)  # the contacts beyond have efc.J rows
          for r in range(lane, NJ, 32):
            sMap(1, r, -1)
          _syncwarp()
          for c in range(lane, ncw, 32):
            meta = hmeta_in[w, c]
            for i in range(int(meta[1])):
              sMap(1, int(meta[0]) + i, c)
          _syncwarp()
          hand_jv(lane, w, ncw, V_QACC, hmeta_in, hmask_in, hJ_in)
        elif ncw > hncs:
          ncw = 0  # (overflow: the row path)
      if wp.static(CJTF):
        # the world's contacts (conid by first row) in shared memory; ncw = 0: the row path for all rows
        bad = int(0)
        for t in range(wp.static(RT)):
          r = lane + 32 * t
          first = int(0)
          cid = int(0)
          if r < nefc:
            ty = rowint(efc_type_in, w, r)
            if ty == T_PYR or ty == T_FRL:
              cid = rowint(efc_id_in, w, r)
              if contact_efc_address_in[cid, 0] == r:
                first = 1
                if cmask_in[cid] == wp.uint64(0):
                  bad = 1
          bal = _ballot(first)
          idx = ncw + _rank_below(bal, lane)
          if first != 0 and idx < NCMAX:
            sCi(1, idx, cid)
          ncw += _popc(bal)
        ncw = _uni_int(ncw, wp.static(NJ.bit_length()))
        if _uni(int(_warp_any(bad) != 0 or ncw > NCMAX)) != 0:
          ncw = 0
        _syncwarp()

      rx = rowf()  # J qacc - aref
      rs = rowi()  # state; -1: not yet set
      for t in range(wp.static(RT)):
        r = lane + 32 * t
        rs = sset(rs, t, lane, -1)
        if r < nefc:
          if wp.static(COMPACT_JV) and (crow >> t) & 1:
            rx = xset(rx, t, lane, sR(0, NJ + r, 0.0) - rowval(efc_aref_in, w, r))
          elif wp.static(HLEAN) and sMap(0, r, 0) >= 0:
            rx = xset(rx, t, lane, sR(0, O_JV + r, 0.0) - rowval(efc_aref_in, w, r))
          else:
            adr = row_adr(efc_J_rowadr_in, w, r)
            rx = xset(
              rx,
              t,
              lane,
              row_dot(adr, row_nnz(efc_J_rownnz_in, w, r), efc_J_colind_in, efc_J_in, w, r, V_QACC) - rowval(efc_aref_in, w, r),
            )
      _syncwarp()

      t0 = mark(prof_out, w, lane, 0, t0)
      niter = int(0)
      first = int(1)
      id0 = float(1.0)  # reciprocal factor diagonals on the owner lanes (dof k on lane k % 32)
      id1 = float(1.0)
      improvement = float(0.0)
      alpha = float(1.0)
      for it in range(opt_iterations + 1):
        # forces and states at the current point, J' f, and whether the quadratic set changed
        for i in range(lane, NV, 32):
          sV(1, V_JTF + i, 0.0)
        _syncwarp()
        rdel = rowi()  # +1 entered / -1 left the quadratic set
        rf = rowf()  # forces
        chg = int(0)
        for t in range(wp.static(RT)):
          r = lane + 32 * t
          if r < nefc:
            kind = row_kind(r, ne, nf)
            pc = row_piece(xget(rx, t, lane), rowval(efc_D_in, w, r), rowval(efc_frictionloss_in, w, r), kind)
            state = int(pc[0])
            if state == _QUADRATIC and sget(rs, t, lane) != _QUADRATIC:
              rdel[t] = 1
              chg = 1
            elif state != _QUADRATIC and sget(rs, t, lane) == _QUADRATIC:
              rdel[t] = -1
              chg = 1
            rs = sset(rs, t, lane, state)
            force = -pc[1]
            rf[t] = force
            if wp.static(CJTF or HAND):
              sR(1, O_JV + r, force)
            if (crow >> t) & 1:
              sR(1, NJ + r, force)
            elif wp.static("scatter" not in STUB and not _JTF_SEQ):
              if force != 0.0:
                # staggered start: rows share leading columns (e.g. a floating base)
                nnz = row_nnz(efc_J_rownnz_in, w, r)
                adr = row_adr(efc_J_rowadr_in, w, r)
                for _rj in range(wp.static(REP_JTF)):
                  k = lane % wp.max(nnz, 1)
                  for _kq in range(nnz):
                    sV(
                      2,
                      V_JTF + row_col(adr, efc_J_colind_in, w, k),
                      row_val(adr, efc_J_in, w, r, k) * force * wp.static(1.0 / REP_JTF),
                    )
                    k += 1
                    if k == nnz:
                      k = 0
        if wp.static(_JTF_SEQ and "scatter" not in STUB):
          for t in range(wp.static(RT)):
            if 32 * t < nefc:
              r_own = lane + 32 * t
              skip = int(0)
              if wp.static(HLEAN):
                if r_own < nefc:
                  skip = int(sMap(0, r_own, 0) >= 0)
              elif wp.static(CJTF or HAND):
                if ncw > 0 and r_own < nefc:
                  ty = rowint(efc_type_in, w, r_own)
                  skip = int(ty == T_PYR or ty == T_FRL)
              bits = _ballot(int(r_own < nefc and rf[t] != 0.0 and ((crow >> t) & 1) == 0 and skip == 0))
              while bits != wp.uint32(0):
                src = _ffs(bits)
                bits = _clear_low32(bits)
                f = _shfl_f(rf[t], src)
                r = src + 32 * t
                nnz = row_nnz(efc_J_rownnz_in, w, r)
                adr = row_adr(efc_J_rowadr_in, w, r)
                for k in range(lane, nnz, 32):
                  jc = V_JTF + row_col(adr, efc_J_colind_in, w, k)
                  sV(1, jc, sV(0, jc, 0.0) + row_val(adr, efc_J_in, w, r, k) * f)
                _syncwarp()
        if wp.static(HAND):
          if ncw > 0:
            # contact J' f gathered per dof (lane i: dofs i, i + 32) over the supports: lane c of a block of
            # 32 contacts forms contact c's frame forces, shuffled to all lanes with its support mask
            _syncwarp()
            acc0 = float(0.0)
            acc1 = float(0.0)
            for c0 in range(0, ncw, 32):
              hc = c0 + lane
              glo = wp.uint32(0)
              ghi = wp.uint32(0)
              g0 = float(0.0)
              g1 = float(0.0)
              g2 = float(0.0)
              if hc < ncw:
                meta = hmeta_in[w, hc]
                hr0 = int(meta[0])
                hnr = int(meta[1])
                f0 = sR(0, O_JV + hr0, 0.0)
                f1 = float(0.0)
                f2 = float(0.0)
                f3 = float(0.0)
                if hnr > 1:
                  f1 = sR(0, O_JV + hr0 + 1, 0.0)
                if hnr > 2:
                  f2 = sR(0, O_JV + hr0 + 2, 0.0)
                if hnr > 3:
                  f3 = sR(0, O_JV + hr0 + 3, 0.0)
                g0 = f0 + f1 + f2 + f3
                g1 = meta[2] * (f0 - f1)
                g2 = meta[3] * (f2 - f3)
                hm = hmask_in[w, hc]
                glo = _lo32(hm)
                ghi = _hi32(hm)
              nblk = wp.min(32, ncw - c0)
              for i in range(nblk):
                lo = _shfl_u(glo, i)
                hf0 = _shfl_f(g0, i)
                hf1 = _shfl_f(g1, i)
                hf2 = _shfl_f(g2, i)
                if (lo >> wp.uint32(lane)) & wp.uint32(1):
                  kk = _rank_below(lo, lane)
                  jb = (c0 + i) * 3 * HK + kk
                  acc0 += hf0 * ldhj(hJ_in, w, jb) + hf1 * ldhj(hJ_in, w, jb + HK) + hf2 * ldhj(hJ_in, w, jb + 2 * HK)
              if wp.static(NV > 32):
                hb = _ballot(int(ghi != wp.uint32(0)))
                while hb != wp.uint32(0):
                  i = _ffs(hb)
                  hb = _clear_low32(hb)
                  lo = _shfl_u(glo, i)
                  hi = _shfl_u(ghi, i)
                  hf0 = _shfl_f(g0, i)
                  hf1 = _shfl_f(g1, i)
                  hf2 = _shfl_f(g2, i)
                  if (hi >> wp.uint32(lane)) & wp.uint32(1):
                    kk = _popc(lo) + _rank_below(hi, lane)
                    jb = (c0 + i) * 3 * HK + kk
                    acc1 += hf0 * ldhj(hJ_in, w, jb) + hf1 * ldhj(hJ_in, w, jb + HK) + hf2 * ldhj(hJ_in, w, jb + 2 * HK)
            if lane < NV:
              sV(1, V_JTF + lane, sV(0, V_JTF + lane, 0.0) + acc0)
            if lane + 32 < NV:
              sV(1, V_JTF + lane + 32, sV(0, V_JTF + lane + 32, 0.0) + acc1)
            _syncwarp()
        if wp.static(CJTF):
          if ncw > 0:
            _syncwarp()
            for cc in range(ncw):
              cid = sCi(0, cc, 0)
              r0 = contact_efc_address_in[cid, 0]
              nr = wp.min(4, nefc - r0)
              f0 = sR(0, O_JV + r0, 0.0)
              ft0 = f0
              ft1 = float(0.0)
              ft2 = float(0.0)
              if contact_dim_in[cid] > 1:
                f1 = float(0.0)
                f2 = float(0.0)
                f3 = float(0.0)
                if nr > 1:
                  f1 = sR(0, O_JV + r0 + 1, 0.0)
                if nr > 2:
                  f2 = sR(0, O_JV + r0 + 2, 0.0)
                if nr > 3:
                  f3 = sR(0, O_JV + r0 + 3, 0.0)
                ft0 = f0 + f1 + f2 + f3
                ft1 = contact_friction_in[cid, 0] * (f0 - f1)
                ft2 = contact_friction_in[cid, 1] * (f2 - f3)
              nsup = _popc64(cmask_in[cid])
              for k in range(lane, nsup, 32):
                jc = V_JTF + cdof_in[cid, k]
                g = ft0 * cJ_in[cid, 0, k] + ft1 * cJ_in[cid, 1, k] + ft2 * cJ_in[cid, 2, k]
                sV(1, jc, sV(0, jc, 0.0) + g)
              _syncwarp()
        changed = _warp_any(chg)
        _syncwarp()
        if wp.static(COMPACT):
          if ncw > 0:
            # contact forces per frame direction, then J' f gathered per dof over the supports
            for cc in range(lane, ncw, 32):
              info = contact_rows(cc, nefc, contact_efc_address_in, contact_dim_in, contact_friction_in)
              cid = int(info[0])
              r0 = int(info[1])
              nr = int(info[2])
              f0 = sR(0, NJ + r0, 0.0)
              f1 = float(0.0)
              f2 = float(0.0)
              f3 = float(0.0)
              if nr > 1:
                f1 = sR(0, NJ + r0 + 1, 0.0)
              if nr > 2:
                f2 = sR(0, NJ + r0 + 2, 0.0)
              if nr > 3:
                f3 = sR(0, NJ + r0 + 3, 0.0)
              ft1 = float(0.0)
              ft2 = float(0.0)
              if info[3] > 1.0:
                ft1 = contact_friction_in[cid, 0] * (f0 - f1)
                ft2 = contact_friction_in[cid, 1] * (f2 - f3)
              sR(1, 2 * NJ + 3 * cc, f0 + f1 + f2 + f3)
              sR(1, 2 * NJ + 3 * cc + 1, ft1)
              sR(1, 2 * NJ + 3 * cc + 2, ft2)
            _syncwarp()
            for i in range(lane, NV, 32):
              jtf_c = float(0.0)
              for cc in range(ncw):
                cid = sCi(0, cc, 0)
                k = _bit_rank(cmask_in[cid], i)
                if k >= 0:
                  jtf_c += sR(0, 2 * NJ + 3 * cc, 0.0) * cJ_in[cid, 0, k]
                  ft1 = sR(0, 2 * NJ + 3 * cc + 1, 0.0)
                  ft2 = sR(0, 2 * NJ + 3 * cc + 2, 0.0)
                  if ft1 != 0.0 or ft2 != 0.0:
                    jtf_c += ft1 * cJ_in[cid, 1, k] + ft2 * cJ_in[cid, 2, k]
              sV(1, V_JTF + i, sV(0, V_JTF + i, 0.0) + jtf_c)
            _syncwarp()

        # gradient = Ma - qfrc_smooth - J' f
        gd = float(0.0)
        for i in range(lane, NV, 32):
          g = sV(0, V_MA + i, 0.0) - sV(0, V_QSM + i, 0.0) - sV(0, V_JTF + i, 0.0)
          sV(1, V_GRAD + i, g)
          gd += g * g
        grad_dot = _warp_sum(gd)

        if opt_iterations == 0:
          break
        if first == 0:
          niter += 1
          if _uni(int(alpha == 0.0)) != 0:
            break
          if _uni(int(improvement > 0.0 and scale * improvement < tol)) != 0:
            break
          if _uni(int(scale * wp.sqrt(grad_dot) < tol)) != 0:
            break
          if niter >= opt_iterations:
            if lane == 0:  # (as solver._solve: the cap without convergence)
              wp.atomic_or(overflow_io, w, int(types.OverflowType.ITERATIONS))
            break

        t0 = mark(prof_out, w, lane, 1, t0)
        x0 = float(0.0)
        x1 = float(0.0)
        if _uni(int(changed != 0 or first != 0)) != 0:
          if wp.static(PROF):
            if lane == 0:
              prof_out[w, _P_FACTORS] = prof_out[w, _P_FACTORS] + wp.int64(1)
          # C += the rows that entered (+) / left (-) the quadratic set, staged in chunks of CH as
          # dense rows scaled by sqrt(D) in the (free) factor buffer; lane l owns the 4 x 4 tiles
          # l + 32 b of the lower triangle and accumulates them in registers during the assembly.
          if wp.static("assembly" not in STUB and HASM):
            # contact rows: curvature changes (+-D) to O_D, the contacts with one get J' dC J on their
            # support's lower triangle; they leave the dense staging below
            for t in range(wp.static(RT)):
              r = lane + 32 * t
              if r < nefc:
                if sMap(0, r, 0) >= 0:
                  sR(1, O_D + r, float(rdel[t]) * rowval(efc_D_in, w, r))
                  rdel[t] = 0
            _syncwarp()
            for hc0 in range(0, ncw, 32):
              hc = hc0 + lane
              hch = int(0)
              if hc < ncw:
                meta = hmeta_in[w, hc]
                for i in range(int(meta[1])):
                  if sR(0, O_D + int(meta[0]) + i, 0.0) != 0.0:
                    hch = 1
              hbits = _ballot(hch)
              while hbits != wp.uint32(0):
                ci = hc0 + _ffs(hbits)
                hbits = _clear_low32(hbits)
                meta = hmeta_in[w, ci]
                r0 = int(meta[0])
                nr = int(meta[1])
                d0 = sR(0, O_D + r0, 0.0)
                d1 = float(0.0)
                d2 = float(0.0)
                d3 = float(0.0)
                if nr > 1:
                  d1 = sR(0, O_D + r0 + 1, 0.0)
                if nr > 2:
                  d2 = sR(0, O_D + r0 + 2, 0.0)
                if nr > 3:
                  d3 = sR(0, O_D + r0 + 3, 0.0)
                k0 = d0 + d1 + d2 + d3
                k1 = meta[2] * (d0 - d1)
                k2 = meta[2] * meta[2] * (d0 + d1)
                k3 = meta[3] * (d2 - d3)
                k4 = meta[3] * meta[3] * (d2 + d3)
                mk = hmask_in[w, ci]
                nsup = _popc64(mk)
                jb = 3 * ci * HK
                for pq in range(lane, nsup * (nsup + 1) // 2, 32):
                  pa = int((wp.sqrt(float(8 * pq + 1)) - 1.0) * 0.5)
                  if (pa + 1) * (pa + 2) // 2 <= pq:
                    pa += 1
                  pb = pq - pa * (pa + 1) // 2
                  jnb = ldhj(hJ_in, w, jb + pb)
                  j1b = ldhj(hJ_in, w, jb + HK + pb)
                  j2b = ldhj(hJ_in, w, jb + 2 * HK + pb)
                  hv = (
                    ldhj(hJ_in, w, jb + pa) * (k0 * jnb + k1 * j1b + k3 * j2b)
                    + ldhj(hJ_in, w, jb + HK + pa) * (k1 * jnb + k2 * j1b)
                    + ldhj(hJ_in, w, jb + 2 * HK + pa) * (k3 * jnb + k4 * j2b)
                  )
                  he = tri(_nth_bit64(mk, pa), _nth_bit64(mk, pb))
                  cset(Cg, w, he, cget(Cg, w, he) + hv)
                _syncwarp()
          if wp.static(HFULL):
            for t in range(wp.static(RT)):
              if lane + 32 * t < nefc:
                if sMap(0, lane + 32 * t, 0) >= 0:
                  rdel[t] = 0
          if wp.static("assembly" not in STUB):
            acc = veca()
            for t in range(wp.static(RT)):
              if 32 * t < nefc:
                mask = _ballot(rdel[t])
                nq = _uni_int(_popc(mask), 6)
                for c0 in range(0, nq, CH):
                  nc = wp.min(CH, nq - c0)
                  _syncwarp()
                  for e in range(lane, nc * NVP, 32):
                    sL(1, e, 0.0)
                  _syncwarp()
                  if rdel[t] != 0:
                    slot = _rank_below(mask, lane) - c0
                    if slot >= 0 and slot < nc:
                      r = lane + 32 * t
                      sb(1, slot, float(rdel[t]))
                      adr = row_adr(efc_J_rowadr_in, w, r)
                      sD = wp.sqrt(rowval(efc_D_in, w, r))
                      hcs = int(-1)
                      if wp.static(HLEAN):
                        hcs = sMap(0, r, 0)
                      if hcs >= 0:
                        meta = hmeta_in[w, hcs]
                        di = r - int(meta[0])
                        hmu = meta[2]
                        if di >= 2:
                          hmu = meta[3]
                        if di % 2 == 1:
                          hmu = -hmu
                        jb0 = 3 * hcs * HK
                        jba = jb0 + (1 + di // 2) * HK
                        mk = hmask_in[w, hcs]
                        for k in range(_popc64(mk)):
                          sL(1, slot * NVP + _low_bit(mk), sD * (ldhj(hJ_in, w, jb0 + k) + hmu * ldhj(hJ_in, w, jba + k)))
                          mk = _clear_low(mk)
                      else:
                        for _rs in range(wp.static(REP_STAGE)):
                          for k in range(row_nnz(efc_J_rownnz_in, w, r)):
                            sL(1, slot * NVP + row_col(adr, efc_J_colind_in, w, k), sD * row_val(adr, efc_J_in, w, r, k))
                  _syncwarp()
                  for b in range(wp.static(TPL)):
                    tile = lane + 32 * b
                    if tile < NTILE:
                      ti = int((wp.sqrt(float(8 * tile + 1)) - 1.0) * 0.5)
                      oi = 4 * ti
                      oj = 4 * (tile - ti * (ti + 1) // 2)
                      for qr in range(nc):
                        sg = sb(0, qr, 0.0)
                        a0 = sg * sL(0, qr * NVP + oi, 0.0)
                        a1 = sg * sL(0, qr * NVP + oi + 1, 0.0)
                        a2 = sg * sL(0, qr * NVP + oi + 2, 0.0)
                        a3 = sg * sL(0, qr * NVP + oi + 3, 0.0)
                        for jj in range(4):
                          bj = sL(0, qr * NVP + oj + jj, 0.0)
                          acc[16 * b + jj] = acc[16 * b + jj] + a0 * bj
                          acc[16 * b + 4 + jj] = acc[16 * b + 4 + jj] + a1 * bj
                          acc[16 * b + 8 + jj] = acc[16 * b + 8 + jj] + a2 * bj
                          acc[16 * b + 12 + jj] = acc[16 * b + 12 + jj] + a3 * bj
            for b in range(wp.static(TPL)):
              tile = lane + 32 * b
              if tile < NTILE:
                ti = int((wp.sqrt(float(8 * tile + 1)) - 1.0) * 0.5)
                oi = 4 * ti
                oj = 4 * (tile - ti * (ti + 1) // 2)
                for ii in range(4):
                  for jj in range(4):
                    i = oi + ii
                    j = oj + jj
                    if i < NV and j <= i:
                      cset(Cg, w, tri(i, j), cget(Cg, w, tri(i, j)) + acc[16 * b + 4 * ii + jj])
            _syncwarp()
          for _rep_fac in range(wp.static(REP_FACTOR)):  # (ablation: H rebuilt with the factor)
            # H = M + C into the factor buffer
            for e in range(lane, NTRI, 32):
              sL(1, e, mget(Mg, w, e) + cget(Cg, w, e))
            _syncwarp()
            if wp.static(HFULL):
              # the quadratic contact rows: per contact the 5 pyramid coefficients (lane c), then per group of
              # contacts with the same support J' C J on the support's lower triangle, summed in registers
              for hc0 in range(0, ncw, 32):
                hc = hc0 + lane
                k0 = float(0.0)
                k1 = float(0.0)
                k2 = float(0.0)
                k3 = float(0.0)
                k4 = float(0.0)
                hm = wp.uint64(0)
                if hc < ncw:
                  meta = hmeta_in[w, hc]
                  r0 = int(meta[0])
                  nr = int(meta[1])
                  dd0 = float(0.0)
                  dd1 = float(0.0)
                  dd2 = float(0.0)
                  dd3 = float(0.0)
                  if sS(0, r0, 0) == _QUADRATIC:
                    dd0 = rowval(efc_D_in, w, r0)
                  if nr > 1:
                    if sS(0, r0 + 1, 0) == _QUADRATIC:
                      dd1 = rowval(efc_D_in, w, r0 + 1)
                  if nr > 2:
                    if sS(0, r0 + 2, 0) == _QUADRATIC:
                      dd2 = rowval(efc_D_in, w, r0 + 2)
                  if nr > 3:
                    if sS(0, r0 + 3, 0) == _QUADRATIC:
                      dd3 = rowval(efc_D_in, w, r0 + 3)
                  k0 = dd0 + dd1 + dd2 + dd3
                  k1 = meta[2] * (dd0 - dd1)
                  k2 = meta[2] * meta[2] * (dd0 + dd1)
                  k3 = meta[3] * (dd2 - dd3)
                  k4 = meta[3] * meta[3] * (dd2 + dd3)
                  hm = hmask_in[w, hc]
                hact = int(k0 != 0.0)
                hkey = hm
                if hact == 0:
                  hkey = ~wp.uint64(0) - wp.uint64(lane)  # (inactive lanes: groups of their own)
                grp = _match_any64(hkey)
                lead = _ballot(int(hact != 0 and _ffs(grp) == lane))
                while lead != wp.uint32(0):
                  hgl = _ffs(lead)
                  lead = _clear_low32(lead)
                  gm = _shfl_u(grp, hgl)
                  mk = _mk64(_shfl_u(_lo32(hm), hgl), _shfl_u(_hi32(hm), hgl))
                  nsup = _popc64(mk)
                  npairs = nsup * (nsup + 1) // 2
                  hv = vecp()
                  hpa = vecpi()
                  hpb = vecpi()
                  for jj in range(wp.static(HPAIRS)):
                    pq = lane + 32 * jj
                    pa = int((wp.sqrt(float(8 * pq + 1)) - 1.0) * 0.5)
                    if (pa + 1) * (pa + 2) // 2 <= pq:
                      pa += 1
                    hpa[jj] = pa
                    hpb[jj] = pq - pa * (pa + 1) // 2
                  while gm != wp.uint32(0):
                    ci = _ffs(gm)
                    gm = _clear_low32(gm)
                    q0 = _shfl_f(k0, ci)
                    q1 = _shfl_f(k1, ci)
                    q2 = _shfl_f(k2, ci)
                    q3 = _shfl_f(k3, ci)
                    q4 = _shfl_f(k4, ci)
                    jb = 3 * (hc0 + ci) * HK
                    for jj in range(wp.static(HPAIRS)):
                      if lane + 32 * jj < npairs:
                        pa = hpa[jj]
                        pb = hpb[jj]
                        jnb = ldhj(hJ_in, w, jb + pb)
                        j1b = ldhj(hJ_in, w, jb + HK + pb)
                        j2b = ldhj(hJ_in, w, jb + 2 * HK + pb)
                        hv[jj] = hv[jj] + (
                          ldhj(hJ_in, w, jb + pa) * (q0 * jnb + q1 * j1b + q3 * j2b)
                          + ldhj(hJ_in, w, jb + HK + pa) * (q1 * jnb + q2 * j1b)
                          + ldhj(hJ_in, w, jb + 2 * HK + pa) * (q3 * jnb + q4 * j2b)
                        )
                  for jj in range(wp.static(HPAIRS)):
                    if lane + 32 * jj < npairs:
                      he = tri(_nth_bit64(mk, hpa[jj]), _nth_bit64(mk, hpb[jj]))
                      sL(1, he, sL(0, he, 0.0) + hv[jj])
                  _syncwarp()

            t0 = mark(prof_out, w, lane, 2, t0)
            # Cholesky (in place, packed lower triangle) with the forward substitution L y = grad fused
            # in. Lane r keeps row r < NH in a register window (win[m] = A[r][k + m] at step k, shifted
            # so indices stay static); step k broadcasts column k of L and y_k through a double-buffered
            # shared buffer read as float4. The tail rows NH.. are replicated on all lanes.
            fs = factor_solve(lane, nh)
            x0 = fs[0]
            x1 = fs[1]
            id0 = fs[2]
            id1 = fs[3]
          t0 = mark(prof_out, w, lane, 3, t0)
        else:
          # unchanged quadratic set: reuse the factor
          if wp.static("reuse" not in STUB):
            if i0 < NV:
              x0 = sV(0, V_GRAD + i0, 0.0)
            if i1 < NV:
              x1 = sV(0, V_GRAD + i1, 0.0)
            for k in range(nv):
              xk = float(0.0)
              if k < 32:
                xk = _shfl_f(x0 * id0, k)
              else:
                xk = _shfl_f(x1 * id1, k - 32)
              if i0 > k and i0 < NV:
                x0 -= sL(0, tri(i0, k), 0.0) * xk
              if i1 > k and i1 < NV:
                x1 -= sL(0, tri(i1, k), 0.0) * xk
              if i0 == k:
                x0 = xk
              if i1 == k:
                x1 = xk
            for kk in range(nv):
              kb = nv - 1 - kk
              xk = float(0.0)
              if kb < 32:
                xk = _shfl_f(x0 * id0, kb)
              else:
                xk = _shfl_f(x1 * id1, kb - 32)
              if i0 < kb:
                x0 -= sL(0, tri(kb, i0), 0.0) * xk
              if i1 < kb:
                x1 -= sL(0, tri(kb, i1), 0.0) * xk
              if i0 == kb:
                x0 = xk
              if i1 == kb:
                x1 = xk
        dec = float(0.0)
        sn = float(0.0)
        if i0 < NV:
          sV(1, V_P + i0, -x0)
          dec += sV(0, V_GRAD + i0, 0.0) * x0
          sn += x0 * x0
        if i1 < NV:
          sV(1, V_P + i1, -x1)
          dec += sV(0, V_GRAD + i1, 0.0) * x1
          sn += x1 * x1
        decrement = _warp_sum(dec)
        snorm = wp.sqrt(_warp_sum(sn))
        if first == 0:
          if _uni(int(scale * 0.5 * decrement < tol)) != 0:
            break
        first = 0
        _syncwarp()

        t0 = mark(prof_out, w, lane, 4, t0)
        # line search setup: M p, J p, and the rows for the rolled evaluation loops
        rj = rowf()
        for _rep_ss in range(wp.static(REP_LSSETUP)):
          lg1 = float(0.0)
          lg2 = float(0.0)
          for i in range(lane, NV, 32):
            mp = float(0.0)
            for j in range(nv):
              mp += mget(Mg, w, trim(i, j)) * sV(0, V_P + j, 0.0)
            sV(1, V_MP + i, mp)
            p = sV(0, V_P + i, 0.0)
            lg1 += p * (sV(0, V_MA + i, 0.0) - sV(0, V_QSM + i, 0.0))
            lg2 += 0.5 * p * mp
          if wp.static(COMPACT_JV):
            contact_jv(lane, ncw, nefc, V_P, contact_efc_address_in, contact_dim_in, contact_friction_in, cJ_in, cmask_in)
            _syncwarp()
          if wp.static(HLEAN):
            hand_jv(lane, w, ncw, V_P, hmeta_in, hmask_in, hJ_in)
          for t in range(wp.static(RT)):
            r = lane + 32 * t
            if r < nefc:
              jv = float(0.0)
              if wp.static(COMPACT_JV) and (crow >> t) & 1:
                jv = sR(0, NJ + r, 0.0)
              elif wp.static(HLEAN) and sMap(0, r, 0) >= 0:
                jv = sR(0, O_JV + r, 0.0)
              else:
                adr = row_adr(efc_J_rowadr_in, w, r)
                for _rv in range(wp.static(REP_JV)):
                  jv += row_dot(adr, row_nnz(efc_J_rownnz_in, w, r), efc_J_colind_in, efc_J_in, w, r, V_P)
                jv = jv * wp.static(1.0 / REP_JV)
              rj[t] = jv
              if r < ne:  # equality rows: always quadratic, part of the Gauss term
                jvD = jv * rowval(efc_D_in, w, r)
                lg1 += jvD * xget(rx, t, lane)
                lg2 += 0.5 * jv * jvD
              elif wp.static(not _LS_EXACT):  # (the exact search keeps its rows in registers)
                if wp.static(not RSH_LS):
                  sR(1, r, xget(rx, t, lane))
                sR(1, O_JV + r, jv)
                sR(1, O_D + r, rowval(efc_D_in, w, r))
        gtol = wp.max(tol * ls_tol * snorm / scale, 1.0e-6)
        _syncwarp()

        t0 = mark(prof_out, w, lane, 5, t0)
        # MuJoCo Warp's line search (_linesearch_iterative_kernel, pyramidal cones), with the block
        # reductions as warp sums over the rows
        alpha_ls = float(0.0)
        impr_ls = float(0.0)
        for _rep_ls in range(wp.static(REP_LS)):
          fl_w = _fl_view(efc_frictionloss_in, w)
          lp0 = wp.vec3(0.0)
          for r in range(ne + lane, nefc, 32):
            lp0 += ev_zero(r, ne, nf, sR(0, O_D + r, 0.0), fl_w, ls_jaref(r), sR(0, O_JV + r, 0.0))
          qg = wp.vec3(0.0, _warp_sum(lg1), _warp_sum(lg2))
          p0s = _warp_sum3(lp0)
          p0 = wp.vec3(qg[0], qg[1], 2.0 * qg[2]) + p0s
          p0_delta = wp.vec3(0.0, p0[1], p0[2])
          q1_abs = wp.sqrt(2.0 * wp.max(p0s[0], 0.0) * wp.max(p0s[2], 0.0)) + wp.abs(qg[1])
          gtol_accept = wp.max(gtol, NOISE_EPS * q1_abs)
          ls_converged = _uni(int(wp.abs(p0[1]) < NOISE_EPS * q1_abs)) != 0
          lo_alpha_in = -smath.safe_div(p0[1], p0[2])
          lo_in = wp.vec3(0.0)
          if not ls_converged:
            l1 = wp.vec3(0.0)
            for r in range(ne + lane, nefc, 32):
              l1 += ev_one(r, lo_alpha_in, ne, nf, sR(0, O_D + r, 0.0), fl_w, ls_jaref(r), sR(0, O_JV + r, 0.0))
            lo_in = ev_quad(qg, lo_alpha_in) + _warp_sum3(l1)
            if _uni(int(wp.abs(lo_in[1]) < gtol_accept and lo_in[0] < 0.0)) != 0:
              ls_converged = True
              alpha_ls = lo_alpha_in
              impr_ls = -lo_in[0]
          if not ls_converged:
            lo_less = lo_in[1] < p0[1]
            blo = wp.where(lo_less, lo_in, p0_delta)
            blo_alpha = wp.where(lo_less, lo_alpha_in, 0.0)
            bhi = wp.where(lo_less, p0_delta, lo_in)
            bhi_alpha = wp.where(lo_less, 0.0, lo_alpha_in)
            ls_cap = int(1)
            for _ls in range(opt_ls_iterations):
              lo_next_alpha = blo_alpha - smath.safe_div(blo[1], blo[2])
              hi_next_alpha = bhi_alpha - smath.safe_div(bhi[1], bhi[2])
              mid_alpha = 0.5 * (blo_alpha + bhi_alpha)
              a_lo = wp.vec3(0.0)
              a_hi = wp.vec3(0.0)
              a_mid = wp.vec3(0.0)
              for r in range(ne + lane, nefc, 32):
                r_lo, r_hi, r_mid = ev_three(
                  r,
                  lo_next_alpha,
                  hi_next_alpha,
                  mid_alpha,
                  ne,
                  nf,
                  sR(0, O_D + r, 0.0),
                  fl_w,
                  ls_jaref(r),
                  sR(0, O_JV + r, 0.0),
                )
                a_lo += r_lo
                a_hi += r_hi
                a_mid += r_mid
              g_lo, g_hi, g_mid = ev_quad3(qg, lo_next_alpha, hi_next_alpha, mid_alpha)
              sums = _warp_sum333(a_lo, a_hi, a_mid)
              lo_next = g_lo + sums[0]
              hi_next = g_hi + sums[1]
              mid = g_mid + sums[2]
              conv_lo = wp.abs(lo_next[1]) < gtol_accept and lo_next[0] < 0.0
              conv_hi = wp.abs(hi_next[1]) < gtol_accept and hi_next[0] < 0.0
              conv_mid = wp.abs(mid[1]) < gtol_accept and mid[0] < 0.0
              converged = _uni(int(conv_lo or conv_hi or conv_mid)) != 0
              swap_lo = False
              swap_hi = False
              if converged:
                conv_pt = wp.vec3(types.MJ_MAXVAL, 0.0, 0.0)
                conv_alpha = float(0.0)
                if conv_lo and lo_next[0] < conv_pt[0]:
                  conv_pt = lo_next
                  conv_alpha = lo_next_alpha
                if conv_hi and hi_next[0] < conv_pt[0]:
                  conv_pt = hi_next
                  conv_alpha = hi_next_alpha
                if conv_mid and mid[0] < conv_pt[0]:
                  conv_pt = mid
                  conv_alpha = mid_alpha
                blo = conv_pt
                blo_alpha = conv_alpha
                bhi = conv_pt
                bhi_alpha = conv_alpha
              else:
                s1 = in_bracket(blo, lo_next)
                blo = wp.where(s1, lo_next, blo)
                blo_alpha = wp.where(s1, lo_next_alpha, blo_alpha)
                s2 = in_bracket(blo, mid)
                blo = wp.where(s2, mid, blo)
                blo_alpha = wp.where(s2, mid_alpha, blo_alpha)
                s3 = in_bracket(blo, hi_next)
                blo = wp.where(s3, hi_next, blo)
                blo_alpha = wp.where(s3, hi_next_alpha, blo_alpha)
                swap_lo = s1 or s2 or s3
                h1 = in_bracket(bhi, hi_next) or (bhi[1] < 0.0 and hi_next[1] > 0.0)
                bhi = wp.where(h1, hi_next, bhi)
                bhi_alpha = wp.where(h1, hi_next_alpha, bhi_alpha)
                h2 = in_bracket(bhi, mid)
                bhi = wp.where(h2, mid, bhi)
                bhi_alpha = wp.where(h2, mid_alpha, bhi_alpha)
                h3 = in_bracket(bhi, lo_next)
                bhi = wp.where(h3, lo_next, bhi)
                bhi_alpha = wp.where(h3, lo_next_alpha, bhi_alpha)
                swap_hi = h1 or h2 or h3
              ls_done = (
                converged
                or (not swap_lo and not swap_hi)
                or (blo[0] < 0.0 and blo[1] < 0.0 and blo[1] > -gtol)
                or (bhi[0] < 0.0 and bhi[1] > 0.0 and bhi[1] < gtol)
              )
              improved = blo[0] < 0.0 or bhi[0] < 0.0
              lo_better = blo[0] < bhi[0]
              alpha_ls = wp.where(improved, wp.where(lo_better, blo_alpha, bhi_alpha), alpha_ls)
              impr_ls = wp.where(improved, -wp.where(lo_better, blo[0], bhi[0]), impr_ls)
              if _uni(int(ls_done)) != 0:
                ls_cap = 0
                break
            if ls_cap != 0 and lane == 0:
              wp.atomic_or(overflow_io, w, int(types.OverflowType.LS_ITERATIONS))

        for _rep_lx in range(wp.static(REP_LS_EXACT)):
          # NablaEngine's exact line search: 1-D Newton with bisection fallback on the bracket, stopping when a
          # Newton step kept every row on its piece (then it is the exact minimizer)
          qa1 = _warp_sum(lg1)  # cost(alpha) - cost(0) = qa1 alpha + qa2 alpha^2 + rows (r >= ne)
          qa2 = _warp_sum(lg2)
          alpha_ls = float(0.0)
          lo = float(0.0)
          hi = float(1.0e30)
          d0 = float(0.0)
          zprev = int(0)
          newton = int(0)
          for k in range(_LS_EXACT_MAX + 1):
            fd = float(0.0)
            fdd = float(0.0)
            z = int(0)
            for t in range(wp.static(RT)):
              r = lane + 32 * t
              if r >= ne and r < nefc:
                jv = rj[t]
                lpc = ls_piece(
                  xget(rx, t, lane) + alpha_ls * jv,
                  rowval(efc_D_in, w, r),
                  rowval(efc_frictionloss_in, w, r),
                  row_kind(r, ne, nf),
                )
                z = z | (int(lpc[0]) << (2 * t))
                fd += lpc[1] * jv
                fdd += lpc[2] * jv * jv
            if _warp_all(int(newton != 0 and z == zprev)) != 0:
              break
            if k == _LS_EXACT_MAX:
              break
            lsum = _warp_sum3(wp.vec3(fd, fdd, 0.0))
            fd = lsum[0] + qa1 + 2.0 * qa2 * alpha_ls
            fdd = lsum[1] + 2.0 * qa2
            if k == 0:
              d0 = fd
              if d0 >= 0.0:
                break
            if wp.abs(fd) <= 1.0e-7 * wp.abs(d0):
              break
            if fd < 0.0:
              lo = alpha_ls
            else:
              hi = alpha_ls
            nx = alpha_ls - fd / wp.max(fdd, types.MJ_MINVAL)
            newton = int(nx > lo and nx < hi)
            if newton == 0:
              if hi < 1.0e29:
                nx = 0.5 * (lo + hi)
              else:
                nx = 2.0 * wp.max(alpha_ls, 1.0e-6)
            zprev = z
            alpha_ls = nx
          # the cost decrease of the step (MuJoCo Warp's improvement)
          dc = float(0.0)
          if alpha_ls > 0.0:
            for t in range(wp.static(RT)):
              r = lane + 32 * t
              if r >= ne and r < nefc:
                Dr = rowval(efc_D_in, w, r)
                fr = rowval(efc_frictionloss_in, w, r)
                kr = row_kind(r, ne, nf)
                dc += ls_cost(xget(rx, t, lane) + alpha_ls * rj[t], Dr, fr, kr) - ls_cost(xget(rx, t, lane), Dr, fr, kr)
            impr_ls = -(_warp_sum(dc) + qa1 * alpha_ls + qa2 * alpha_ls * alpha_ls)

        t0 = mark(prof_out, w, lane, 6, t0)
        improvement = impr_ls
        alpha = alpha_ls
        if not (improvement > 0.0):  # (also NaN)
          alpha = 0.0
          improvement = 0.0
        for i in range(lane, NV, 32):
          sV(1, V_QACC + i, sV(0, V_QACC + i, 0.0) + alpha * sV(0, V_P + i, 0.0))
          sV(1, V_MA + i, sV(0, V_MA + i, 0.0) + alpha * sV(0, V_MP + i, 0.0))
        for t in range(wp.static(RT)):
          rx = xset(rx, t, lane, xget(rx, t, lane) + alpha * rj[t])
        _syncwarp()
        t0 = mark(prof_out, w, lane, 7, t0)

      # outputs
      for i in range(lane, NV, 32):
        qacc_out[w, i] = sV(0, V_QACC + i, 0.0)
        efc_Ma_out[w, i] = sV(0, V_MA + i, 0.0)
        qfrc_constraint_out[w, i] = sV(0, V_JTF + i, 0.0)
      for t in range(wp.static(RT)):
        r = lane + 32 * t
        if r < nefc:
          pc = row_piece(xget(rx, t, lane), rowval(efc_D_in, w, r), rowval(efc_frictionloss_in, w, r), row_kind(r, ne, nf))
          efc_state_out[w, r] = int(pc[0])
          efc_force_out[w, r] = -pc[1]
      if lane == 0:
        solver_niter_out[w] = niter
        if wp.static(PROF):
          prof_out[w, _P_TOTAL] = _clock() - t_start
          prof_out[w, _P_NEFC] = wp.int64(nefc)
          prof_out[w, _P_NITER] = wp.int64(niter)

      if wp.static(IMPL_TAIL):
        impl_tail_fn(
          w,
          lane,
          nh,
          Mg,
          M_elemid,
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
          moment_rownnz_in,
          moment_rowadr_in,
          moment_colind_in,
          actuator_moment_in,
          impl_vel_in,
          qvel_in,
          qpos_in,
          qvel_next_out,
          qpos_next_out,
        )

  return kernel


def supported(m: types.Model, d: types.Data, nv_max: int = NV_MAX) -> bool:
  if fastpath.generic_only(m):
    return False
  return (
    d.qacc.device.is_cuda
    and not warp_util.taped()
    and m.opt.solver == types.SolverType.NEWTON
    and m.opt.cone == types.ConeType.PYRAMIDAL
    and m.opt.integrator != types.IntegratorType.DISCRETE
    and m.nv <= nv_max
    and not (m.opt.enableflags & types.EnableBit.SLEEP)
    # J' f is scattered with shared-memory atomics
    and not (m.opt.deterministic & types.DeterminismType.ATOMICS)
  )


HAND_NV_MAX = 64  # (the contact records' dof masks and solver_cn: the hand mode's native solve)


def hand_supported(m: types.Model, d: types.Data) -> bool:
  """Whether the contact-record (hand) mode takes the model: past NV_MAX, solver_c's native solve with solver_cb for
  the worlds it can't take."""
  if m.nv <= NV_MAX:
    return supported(m, d)
  from mujoco_warp._src import solver_c  # noqa: PLC0415
  from mujoco_warp._src import solver_cb  # noqa: PLC0415

  return (
    _HAND_WIDE
    and solver_c._NATIVE
    # (njmax well past the native solve's rows: most worlds may fall back, where solver_cb alone is 3x faster)
    and d.njmax <= _HAND_WIDE_NJ
    and supported(m, d, HAND_NV_MAX)
    and solver_cb.supported(m, d, min_nv=1, dense=True)
  )


_HAND_WIDE = __import__("os").environ.get("MJW_HAND_WIDE", "1") == "1"
_HAND_WIDE_NJ = int(__import__("os").environ.get("MJW_HAND_WIDE_NJ", "256"))
_NBUCKET = 16


@wp.kernel
def _order_count(njmax: int, nefc_in: wp.array[int], count_out: wp.array[int]):
  w = wp.tid()
  b = _NBUCKET - 1 - wp.min(nefc_in[w] * _NBUCKET // (njmax + 1), _NBUCKET - 1)
  wp.atomic_add(count_out, b, 1)


@wp.kernel
def _order_scatter(
  njmax: int, nefc_in: wp.array[int], count_in: wp.array[int], cursor_out: wp.array[int], order_out: wp.array[int]
):
  w = wp.tid()
  b = _NBUCKET - 1 - wp.min(nefc_in[w] * _NBUCKET // (njmax + 1), _NBUCKET - 1)
  offset = int(0)
  for i in range(b):
    offset += count_in[i]
  order_out[offset + wp.atomic_add(cursor_out, b, 1)] = w


_ORDER1 = os.environ.get("MJW_ORDER1", "1") == "1"
_ORDER_BLOCK = 1024


@wp.func_native(
  """
  __shared__ int cnt[16], cur[16];
  const int t = threadIdx.x, n = nefc_in.shape[0];
  if (t < 16) cnt[t] = 0;
  __syncthreads();
  for (int w = t; w < n; w += blockDim.x) {
    const int b = 15 - min(nefc_in.data[w] * 16 / (njmax + 1), 15);
    atomicAdd(&cnt[b], 1);
  }
  __syncthreads();
  if (t == 0) {
    int o = 0;
    for (int b = 0; b < 16; b++) { cur[b] = o; o += cnt[b]; }
  }
  __syncthreads();
  for (int w = t; w < n; w += blockDim.x) {
    const int b = 15 - min(nefc_in.data[w] * 16 / (njmax + 1), 15);
    order_out.data[atomicAdd(&cur[b], 1)] = w;
  }
  """
)
def _order_block(njmax: int, nefc_in: wp.array[int], order_out: wp.array[int]): ...


@wp.kernel(enable_backward=False)
def _order_one(njmax: int, nefc_in: wp.array[int], order_out: wp.array[int]):
  _order_block(njmax, nefc_in, order_out)


_ORDER_KEY = os.environ.get("MJW_ORDER_KEY", "1") == "1"  # experiment: cost nefc (niter + 1), scaled to its max
_ORDER_NB = int(os.environ.get("MJW_ORDER_NB", "64"))
_ORDER_VAR = int(os.environ.get("MJW_ORDER_VAR", "0"))  # experiment: 1 + 4 records, 2 (niter + 1)^2, 3 64 buckets


@cache_kernel
def _order_cost(var: int, nb: int = 32):
  @wp.func_native(
    """
  constexpr int NB = """
    + str(nb)
    + """;
  constexpr int VAR = """
    + str(var % 4)
    + """;
  constexpr int NC = 8192;  // costs kept in shared memory up to this many worlds
  __shared__ int cnt[NB], cur[NB], mx;
  __shared__ int sc[NC];
  const int t = threadIdx.x, n = nefc_in.shape[0], lane = t & 31;
  bool sc_ok = false;
  auto cost = [&](int w) {
    if (w < NC && sc_ok) return sc[w];
    const int it = niter_in.data[w] + 1;
    int c = min(nefc_in.data[w], njmax);
    if (VAR == 1 && hcount_in.data) c += 4 * min(hcount_in.data[w], 64);
    return VAR == 2 ? c * it * it : c * it;
  };
  if (t < NB) cnt[t] = 0;
  if (t == 0) mx = 1;
  int m = 1;
  for (int w = t; w < n; w += blockDim.x) {
    const int c = cost(w);
    if (w < NC) sc[w] = c;
    m = max(m, c);
  }
  for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
  __syncthreads();
  if (lane == 0) atomicMax(&mx, m);
  sc_ok = true;
  __syncthreads();
  const long long m1 = (long long)mx + 1;
  auto bucket = [&](int w) { return NB - 1 - (int)min((long long)cost(w) * NB / m1, (long long)NB - 1); };
  for (int w = t; w < n; w += blockDim.x) atomicAdd(&cnt[bucket(w)], 1);
  __syncthreads();
  if (t < 32) {  // exclusive prefix over the buckets, NB / 32 per lane
    constexpr int PL = (NB + 31) / 32;
    int v[PL], s = 0;
    for (int k = 0; k < PL; k++) { v[k] = lane * PL + k < NB ? cnt[lane * PL + k] : 0; s += v[k]; }
    int incl = s;
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += y; }
    int o = incl - s;
    for (int k = 0; k < PL; k++) if (lane * PL + k < NB) { cur[lane * PL + k] = o; o += v[k]; }
  }
  __syncthreads();
  for (int w = t; w < n; w += blockDim.x) order_out.data[atomicAdd(&cur[bucket(w)], 1)] = w;
  """
  )
  def block(
    njmax: int, nefc_in: wp.array[int], niter_in: wp.array[int], hcount_in: wp.array[int], order_out: wp.array[int]
  ): ...

  @wp.kernel(enable_backward=False, module="unique")
  def kernel(njmax: int, nefc_in: wp.array[int], niter_in: wp.array[int], hcount_in: wp.array[int], order_out: wp.array[int]):
    block(njmax, nefc_in, niter_in, hcount_in, order_out)

  return kernel


_ORDER_MB = os.environ.get("MJW_ORDER_MB", "1") == "1"  # experiment: many blocks, the last one scatters
_ORDER_MB_NB = 128


@wp.func_native(
  """
  constexpr int NB = """
  + str(_ORDER_MB_NB)
  + """;
  const int n = nefc_in.shape[0], w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w < n) {  // cost nefc (niter + 1), buckets of a fixed width over its bound, heaviest first
    const int c = min(nefc_in.data[w], njmax) * (niter_in.data[w] + 1);
    const int b = NB - 1 - min(c / width, NB - 1);
    key_out.data[w] = (b << 24) | atomicAdd(&hist.data[b], 1);
  }
  """
)
def _order_mb_key(
  njmax: int, width: int, nefc_in: wp.array[int], niter_in: wp.array[int], hist: wp.array[int], key_out: wp.array[int]
): ...


@wp.kernel(enable_backward=False, module="unique")
def _order_mb1(
  njmax: int, width: int, nefc_in: wp.array[int], niter_in: wp.array[int], hist: wp.array[int], key_out: wp.array[int]
):
  _order_mb_key(njmax, width, nefc_in, niter_in, hist, key_out)


@wp.kernel(enable_backward=False, module="unique")
def _order_mb1_fb(
  njmax: int,
  width: int,
  nefc_in: wp.array[int],
  niter_in: wp.array[int],
  hist: wp.array[int],
  nr: int,
  hcount_in: wp.array[int],
  hncs: int,
  key_out: wp.array[int],
  prefb_out: wp.array[int],
  list_out: wp.array[int],
  count_out: wp.array[int],
):
  """_order_mb1 and solver_c._fb_mark in one kernel (the fallback worlds known one kernel earlier)."""
  _order_mb_key(njmax, width, nefc_in, niter_in, hist, key_out)
  w = wp.tid()
  if w < nefc_in.shape[0]:
    fb = nefc_in[w] > nr or wp.min(hcount_in[w], 127) > hncs
    prefb_out[w] = wp.where(fb, 1, 0)
    if fb:
      list_out[wp.atomic_add(count_out, 0, 1)] = w


@wp.func_native(
  """
  constexpr int NB = """
  + str(_ORDER_MB_NB)
  + """;
  __shared__ int pre[NB];
  __shared__ int lastb;
  const int t = threadIdx.x, n = key_in.shape[0], w = blockIdx.x * blockDim.x + t;
  if (t < 32) {  // exclusive prefix over the buckets (every block), NB / 32 per lane
    constexpr int PL = NB / 32;
    int v[PL], sum = 0;
    for (int k = 0; k < PL; k++) { v[k] = hist.data[t * PL + k]; sum += v[k]; }
    int incl = sum;
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, incl, o); if (t >= o) incl += y; }
    int o = incl - sum;
    for (int k = 0; k < PL; k++) { pre[t * PL + k] = o; o += v[k]; }
  }
  __syncthreads();
  if (w < n) {
    const int k = key_in.data[w];
    order_out.data[pre[k >> 24] + (k & 0xffffff)] = w;
  }
  __syncthreads();
  if (t == 0) lastb = atomicAdd(&done.data[0], 1) == (int)gridDim.x - 1;
  __syncthreads();
  if (lastb) {  // (every block has read the histogram: ready it for the next call)
    if (t < NB) hist.data[t] = 0;
    if (t == 0) done.data[0] = 0;
  }
  """
)
def _order_mb_scatter(key_in: wp.array[int], hist: wp.array[int], done: wp.array[int], order_out: wp.array[int]): ...


@wp.kernel(enable_backward=False, module="unique")
def _order_mb2(key_in: wp.array[int], hist: wp.array[int], done: wp.array[int], order_out: wp.array[int]):
  _order_mb_scatter(key_in, hist, done, order_out)


_ORDER_MB_BUF = {}


def order_mb_fb_ok(d: types.Data, m: types.Model | None) -> bool:
  """Whether _order takes the two-kernel path that can also mark the fallback worlds (fb=...)."""
  return _ORDER_MB and _ORDER_KEY and _ORDER_VAR == 0 and m is not None and d.nefc.device.is_cuda and d.nworld < (1 << 24)


def _order(d: types.Data, m: types.Model | None = None, nefc: wp.array | None = None, fb=None, mid=None) -> wp.array:
  """Worlds in buckets of decreasing nefc: the longest solves start first.

  fb: (nr, hcount, hncs, prefb, list, count) also marks the fallback worlds (order_mb_fb_ok);
  mid: called between the two kernels (the fallback chain, concurrent with the second).
  """
  n = d.nworld
  if order_mb_fb_ok(d, m):
    key = id(d.nefc)
    if key not in _ORDER_MB_BUF or _ORDER_MB_BUF[key][0] is not d.nefc:
      dev = d.nefc.device
      _ORDER_MB_BUF[key] = (
        d.nefc,
        wp.zeros(_ORDER_MB_NB, dtype=int, device=dev),
        wp.zeros(1, dtype=int, device=dev),
        wp.empty(n, dtype=int, device=dev),
      )
    _, hist, done, keys = _ORDER_MB_BUF[key]
    order = wp.empty(n, dtype=int)
    width = max(1, (d.njmax * (int(m.opt.iterations) + 1) + _ORDER_MB_NB - 1) // _ORDER_MB_NB)
    nb = (n + 255) // 256 * 256
    if fb is None:
      wp.launch(
        _order_mb1,
        dim=nb,
        inputs=[d.njmax, width, d.nefc if nefc is None else nefc, d.solver_niter, hist],
        outputs=[keys],
        block_dim=256,
      )
    else:
      wp.launch(
        _order_mb1_fb,
        dim=nb,
        inputs=[d.njmax, width, d.nefc if nefc is None else nefc, d.solver_niter, hist, fb[0], fb[1], fb[2]],
        outputs=[keys, fb[3], fb[4], fb[5]],
        block_dim=256,
      )
    if mid is not None:
      mid()
    wp.launch(_order_mb2, dim=nb, inputs=[keys, hist, done], outputs=[order], block_dim=256)
    return order
  if _ORDER1 and d.nefc.device.is_cuda:  # (one block: shared-memory histogram, no global atomics or memset)
    order = wp.empty(n, dtype=int)
    if _ORDER_KEY:  # (the previous solve's iterations: d.solver_niter)
      from mujoco_warp._src import constraint  # noqa: PLC0415

      hand = constraint.contact_hand(m, d) if (_ORDER_VAR == 1 and m is not None) else None
      wp.launch(
        _order_cost(_ORDER_VAR, _ORDER_NB),
        dim=_ORDER_BLOCK,
        inputs=[d.njmax, d.nefc, d.solver_niter, hand[0] if hand else None],
        outputs=[order],
        block_dim=_ORDER_BLOCK,
      )
      return order
    wp.launch(_order_one, dim=_ORDER_BLOCK, inputs=[d.njmax, d.nefc], outputs=[order], block_dim=_ORDER_BLOCK)
    return order
  counts = wp.zeros(2 * _NBUCKET, dtype=int)
  order = wp.empty(n, dtype=int)
  wp.launch(_order_count, dim=n, inputs=[d.njmax, d.nefc], outputs=[counts[:_NBUCKET]])
  wp.launch(_order_scatter, dim=n, inputs=[d.njmax, d.nefc, counts[:_NBUCKET]], outputs=[counts[_NBUCKET:], order])
  return order


def _friction2d(d: types.Data) -> wp.array2d[float]:
  f = d.contact.friction
  return wp.array(ptr=f.ptr, dtype=float, shape=(f.shape[0], 5), device=f.device, copy=False)


# set by forward.step around its forward pass: the solve may then also integrate (implicitfast)
_STEP = False
_TAIL_RESULT = None  # (qvel_next, qpos_next) of the last solve that integrated
_TAIL_BUF = {}
_IMPL_TAIL = os.environ.get("MJW_IMPL_TAIL") == "1"
_TAIL_INLINE = None if os.environ.get("MJW_IMPL_TAIL_INLINE") == "1" else False


def _impl_tail(m: types.Model, d: types.Data) -> bool:
  from mujoco_warp._src import forward  # noqa: PLC0415

  dis = m.opt.disableflags & (types.DisableBit.ACTUATION | types.DisableBit.SPRING | types.DisableBit.DAMPER)
  return (
    _IMPL_TAIL
    and _STEP
    and not _GLOBAL_C
    and not _GLOBAL_M
    and dis != (types.DisableBit.ACTUATION | types.DisableBit.SPRING | types.DisableBit.DAMPER)
    and forward.implicitfast_supported(m, d)
  )


def solve_fused(
  m: types.Model,
  d: types.Data,
  prof: wp.array | None = None,
  worlds: wp.array | None = None,
  order: bool = True,
  max_blocks: int = 0,
  persist: tuple | None = None,
):
  """Newton solve, one warp per world for the whole solve (see module docstring)."""
  if not supported(m, d):
    raise NotImplementedError("solve_fused: unsupported model or options")
  nv, nworld, njmax = m.nv, d.nworld, d.njmax
  warmstart = not (m.opt.disableflags & types.DisableBit.WARMSTART)
  # heaviest worlds first only pays when the worlds take several waves of blocks
  waves = d.nworld / max(1, 8 * d.qacc.device.sm_count)
  order = _order(d) if order and _ORDER and waves > 2.0 else None
  from mujoco_warp._src import constraint  # noqa: PLC0415

  compact = constraint.contact_compact(m, d)
  hand = constraint.contact_hand(m, d)
  rows = [d.efc.J_rownnz, d.efc.J_rowadr, d.efc.J_colind, d.efc.J, d.efc.D, d.efc.aref, d.efc.frictionloss]
  flat_ok = all(a.strides[-1] == wp.types.type_size_in_bytes(a.dtype) for a in rows)
  if _FLAT1D:
    rows = [a.flatten() for a in rows]
  global _TAIL_RESULT
  tail = _impl_tail(m, d)
  impl_act = tail and m.nactuator > 0 and not (m.opt.disableflags & types.DisableBit.ACTUATION)
  impl_damper = tail and not (m.opt.disableflags & types.DisableBit.DAMPER)
  impl_vel = None
  qnext = (None, None)
  if tail:
    from mujoco_warp._src import derivative  # noqa: PLC0415

    impl_vel = derivative.actuator_vel_deriv(m, d) if impl_act else None
    key = id(d.qvel)
    if key not in _TAIL_BUF or _TAIL_BUF[key][0] is not d.qvel:  # (ids of freed arrays are reused)
      _TAIL_BUF[key] = (d.qvel, wp.empty_like(d.qvel), wp.empty_like(d.qpos))
    qnext = _TAIL_BUF[key][1:]
  _TAIL_RESULT = qnext if tail else None
  kernel = _solve_fused(
    nv,
    njmax,
    bool(m.is_sparse),
    warmstart,
    not smooth.skip_qacc_smooth(m, d),
    prof is not None,
    compact is not None,
    d.efc.J.shape[2] if _FLAT1D else 0,
    flat_ok,
    hand[3].shape[1] // (3 * constraint.HAND_NCS) if hand else 0,
    hand is not None and constraint.hand_mode(m, d)[1],
    tail,
    impl_act,
    impl_damper,
    persist[2] if persist else 0,
  )
  wp.launch_tiled(
    kernel,
    dim=persist[2] if persist else nworld,
    inputs=[
      m.opt.tolerance,
      m.opt.ls_tolerance,
      m.opt.iterations,
      m.opt.ls_iterations,
      m.M_elemid,
      wp.empty((nworld, nv * (nv + 1) // 2), dtype=float) if _GLOBAL_M else None,
      wp.empty((nworld, nv * (nv + 1) // 2), dtype=float) if _GLOBAL_C else None,
      d.M,
      d.ne,
      d.nf,
      d.nefc,
      *rows,
      d.efc.type,
      d.efc.id,
      d.contact.efc_address,
      d.contact.dim,
      _friction2d(d),
      compact[0] if compact else None,
      compact[1] if compact else None,
      compact[2] if compact else None,
      *(hand if hand else (None, None, None, None)),
      constraint.hand_slots(d),
      m.opt.timestep,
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
      d.moment_rownnz,
      d.moment_rowadr,
      d.moment_colind,
      d.actuator_moment,
      impl_vel,
      d.qvel,
      d.qpos,
      qnext[0],
      qnext[1],
      d.qfrc_smooth,
      d.qacc_warmstart,
      d.qacc_smooth,
    ],
    outputs=[
      d.qacc,
      d.efc.Ma,
      d.efc.force,
      d.efc.state,
      d.qfrc_constraint,
      d.solver_niter,
      prof,
      persist[0] if persist else order,
      persist[1] if persist else worlds,
      d.overflow,
    ],
    block_dim=32,
    max_blocks=max_blocks,
  )


@functools.lru_cache(maxsize=None)
def _warp_chol(n: int):
  """Shared buffers sL (packed lower n x n), sy (n) and factor_solve for one-warp Cholesky solves."""
  NV = n
  NTRI = NV * (NV + 1) // 2
  NH = min(NV, 32)
  NT = NV - NH
  HV = (NT + 1 + 3) // 4
  HS = 4 * HV
  vecw = wp.types.vector(length=NH, dtype=float)
  vect = wp.types.vector(length=max(NT, 1), dtype=float)
  vectb = wp.types.vector(length=max(NT * (NT + 1) // 2, 1), dtype=float)
  vect1 = wp.types.vector(length=NT + 1, dtype=float)

  @wp.func_native(
    f"__shared__ float buf[{NTRI}]; if (op == 1) buf[i] = v; else if (op == 2) atomicAdd(&buf[i], v); return buf[i];"
  )
  def sL(op: int, i: int, v: float) -> float: ...

  @wp.func_native(f"__shared__ float buf[{NV}]; if (op == 1) buf[i] = v; return buf[i];")
  def sy(op: int, i: int, v: float) -> float: ...

  sbx_src = (
    f"__shared__ __align__(16) float buf[{2 * (HS + 32)}];\n"
    "if (op == 1) { buf[i] = v[0]; return v; }\n"
    "float4 c = *reinterpret_cast<const float4*>(&buf[i]);\n"
    "return wp::vec4(c.x, c.y, c.z, c.w);"
  )

  @wp.func_native(sbx_src)
  def sbx(op: int, i: int, v: wp.vec4) -> wp.vec4: ...

  @wp.func
  def tri(i: int, j: int) -> int:
    return i * (i + 1) // 2 + j

  @wp.func
  def factor_solve(lane: int, nh: int):
    """Factors sL in place (packed lower) and solves for sy; the solution is left in sy."""
    win = vecw()
    for m in range(wp.static(NH)):
      if m <= lane and lane < NH:
        win[m] = sL(0, tri(lane, m), 0.0)
    T = vect()
    TB = vectb()
    bt = vect()
    for tt in range(wp.static(NT)):
      if lane < NH:
        T[tt] = sL(0, tri(NH + tt, lane), 0.0)
      bt[tt] = sy(0, NH + tt, 0.0)
      for tu in range(wp.static(NT)):
        if wp.static(tu <= tt):
          TB[wp.static(tt * (tt + 1) // 2 + tu)] = sL(0, tri(NH + tt, NH + tu), 0.0)
    y = float(0.0)
    if lane < NH:
      y = sy(0, lane, 0.0)
    id0 = float(1.0)
    _syncwarp()
    dn = win[0]
    for k in range(nh):
      bo = (k & 1) * (HS + 32)
      dkk = wp.max(_shfl_f(dn, k), types.MJ_MINVAL)
      inv = 1.0 / wp.sqrt(dkk)
      l = float(0.0)
      if lane > k and lane < NH:
        l = win[0] * inv
        sL(1, tri(lane, k), l)
        sbx(1, bo + HS + lane - k - 1, wp.vec4(l, 0.0, 0.0, 0.0))
      if lane == k:
        id0 = inv
        y = y * inv
        sbx(1, bo + NT, wp.vec4(y, 0.0, 0.0, 0.0))
        for tt in range(wp.static(NT)):
          lt = T[tt] * inv
          T[tt] = lt
          sbx(1, bo + tt, wp.vec4(lt, 0.0, 0.0, 0.0))
      if wp.static(NH > 1):
        dn = win[1] - l * l
      _syncwarp()
      hdr = vect1()
      for hv in range(wp.static(HV)):
        c4 = sbx(0, bo + 4 * hv, wp.vec4())
        for jj in range(wp.static(4)):
          if wp.static(4 * hv + jj <= NT):
            hdr[wp.static(4 * hv + jj)] = c4[jj]
      yk = hdr[NT]
      y = y - l * yk
      for tt in range(wp.static(NT)):
        T[tt] = T[tt] - hdr[tt] * l
        bt[tt] = bt[tt] - hdr[tt] * yk
        for tu in range(wp.static(NT)):
          if wp.static(tu <= tt):
            TB[wp.static(tt * (tt + 1) // 2 + tu)] = TB[wp.static(tt * (tt + 1) // 2 + tu)] - hdr[tt] * hdr[tu]
      for grp in range(wp.static((NH + 2) // 4)):
        c = sbx(0, bo + HS + 4 * grp, wp.vec4())
        for jj in range(wp.static(4)):
          if wp.static(4 * grp + jj < NH - 1):
            win[wp.static(4 * grp + jj)] = win[wp.static(4 * grp + jj + 1)] - l * c[jj]
      win[NH - 1] = 0.0
    xt = vect()
    for tt in range(wp.static(NT)):
      dtt = wp.max(TB[wp.static(tt * (tt + 1) // 2 + tt)], types.MJ_MINVAL)
      isq = 1.0 / wp.sqrt(dtt)
      for tv_ in range(wp.static(NT)):
        if wp.static(tv_ > tt):
          TB[wp.static(tv_ * (tv_ + 1) // 2 + tt)] = TB[wp.static(tv_ * (tv_ + 1) // 2 + tt)] * isq
      for tv_ in range(wp.static(NT)):
        for tu in range(wp.static(NT)):
          if wp.static(tv_ > tt and tu > tt and tu <= tv_):
            TB[wp.static(tv_ * (tv_ + 1) // 2 + tu)] = (
              TB[wp.static(tv_ * (tv_ + 1) // 2 + tu)]
              - TB[wp.static(tv_ * (tv_ + 1) // 2 + tt)] * TB[wp.static(tu * (tu + 1) // 2 + tt)]
            )
      yt = bt[tt]
      for tu in range(wp.static(NT)):
        if wp.static(tu < tt):
          yt = yt - TB[wp.static(tt * (tt + 1) // 2 + tu)] * xt[tu]
      xt[tt] = yt * isq
      bt[tt] = isq
    for ttb in range(wp.static(NT)):
      tt = wp.static(NT - 1) - ttb
      xv = xt[tt]
      for tv_ in range(wp.static(NT)):
        if tv_ > tt:
          xv = xv - TB[tv_ * (tv_ + 1) // 2 + tt] * xt[tv_]
      xt[tt] = xv * bt[tt]
    for tt in range(wp.static(NT)):
      y = y - T[tt] * xt[tt]
    _syncwarp()
    for kk in range(nh):
      kb = nh - 1 - kk
      xk = _shfl_f(y * id0, kb)
      if lane == kb:
        y = xk
      elif lane < kb:
        y = y - sL(0, tri(kb, lane), 0.0) * xk
    _syncwarp()
    if lane < NH:
      sy(1, lane, y)
    for tt in range(wp.static(NT)):
      if lane == tt:
        sy(1, NH + tt, xt[tt])
    _syncwarp()

  return dict(NV=NV, NTRI=NTRI, NH=NH, sL=sL, sy=sy, tri=tri, factor_solve=factor_solve)


@cache_kernel
def _chol_solve_block(n: int):
  """Solves A x = y for a dense SPD block of size n <= NV_MAX gathered by elemid, one warp each."""
  C = _warp_chol(n)
  NV, NTRI, NH, sL, sy, factor_solve = (C[k] for k in ("NV", "NTRI", "NH", "sL", "sy", "factor_solve"))

  @wp.kernel(module="unique", enable_backward=False, module_options={"fast_math": True})
  def kernel(
    opt_timestep: wp.array[float],
    M_in: wp.array2d[float],
    block_elemid: wp.array[int],
    block_dof: wp.array[int],
    y_in: wp.array2d[float],
    diag_in: wp.array2d[float],
    x_out: wp.array2d[float],
  ):
    w, blk, lane = wp.tid()
    start = block_dof[blk]
    nc = M_in.shape[1]
    nh = wp.min(block_dof.shape[0] * 0 + NV, NH)  # runtime bound (= NH): keeps the loop rolled
    for e in range(lane, NTRI, 32):
      i = int((wp.sqrt(float(8 * e + 1)) - 1.0) * 0.5)
      j = e - i * (i + 1) // 2
      idx = block_elemid[blk * NV * NV + i * NV + j]
      v = float(0.0)
      if idx < nc:
        v = M_in[w, idx]
      if diag_in and i == j:  # (+ timestep diag: euler's implicit damping)
        v += opt_timestep[w % opt_timestep.shape[0]] * diag_in[w, start + i]
      sL(1, e, v)
    for i in range(lane, NV, 32):
      sy(1, i, y_in[w, start + i])
    _syncwarp()
    factor_solve(lane, nh)
    for i in range(lane, NV, 32):
      x_out[w, start + i] = sy(0, i, 0.0)

  return kernel


_BLK_NATIVE = os.environ.get("MJW_BLK_NATIVE", "1") == "1"  # (blocks past NV_MAX: solver_cn's native factor)
_BLK_MAX = HAND_NV_MAX if _BLK_NATIVE else NV_MAX
_BLK_NATIVE_MIN = os.environ.get("MJW_BLK_NATIVE_MIN")
_BLK_WPB_ENV = os.environ.get("MJW_BLK_WPB")


def blk_wpb(device) -> int:
  """Worlds (warps) per block of the one-warp-per-world kernels: 2 where an SM holds few blocks (sm_86 16, sm_89
  24: humanoid's block solve -17% on L40S), else 1 (sm_120's 32 blocks don't bind: 2 is +4-7%)."""
  if _BLK_WPB_ENV is not None:
    return int(_BLK_WPB_ENV)
  return 2 if device.is_cuda and device.arch in (86, 87, 89) else 1


def _blk_native(n: int, device) -> bool:
  """solver_cn's factor rather than _warp_chol: it doesn't shift a row window every pivot (humanoid's 27 dofs:
  -17% RTX PRO 6000, -19% L40S); on L40S 36-40 dofs keep the warp Cholesky (+4% native)."""
  if _BLK_NATIVE_MIN is not None:
    return n >= int(_BLK_NATIVE_MIN)
  return _BLK_NATIVE and (n > NV_MAX or n <= 35 or device.arch >= 120)


def chol_blocks_native_all(m: types.Model, d: types.Data) -> bool:
  """Whether chol_solve_blocks with a diagonal takes the native solve for every block (its skip flags)."""
  return chol_solve_blocks_supported(m, d) and all(_blk_native(t.size, d.qacc.device) for t in m.M_tiles)


def chol_solve_blocks_supported(m: types.Model, d: types.Data) -> bool:
  """Whether factor_solve_i's matrix is only dense blocks of size <= _BLK_MAX."""
  if not d.qacc.device.is_cuda or not m.M_tiles:
    return False
  return all(t.size <= _BLK_MAX and (t.elemid.size > 0 or _BLK_NATIVE) for t in m.M_tiles)


def _tile_elemid(m: types.Model, tile) -> wp.array:
  """The tile's gather indices; scalar tiles (factor_solve_i's native layout) carry theirs from put_model."""
  return tile.elemid if tile.elemid.size > 0 else tile._elemid_scalar


_BLK_JNT = {}  # id(tile.adr) -> (tile.adr, per block its first joint and joint count; None: joints not contiguous)


def _block_jnt(m: types.Model, tile):
  e = _BLK_JNT.get(id(tile.adr))
  if e is None or e[0] is not tile.adr:
    import numpy as np  # noqa: PLC0415

    jda = m.jnt_dofadr.numpy()
    out, ok = [], True
    for start in tile.adr.numpy():
      js = np.nonzero((jda >= start) & (jda < start + tile.size))[0]
      if js.size and (js[-1] - js[0] + 1 != js.size):
        ok = False
      out += [int(js[0]) if js.size else 0, int(js.size)]
    e = _BLK_JNT[id(tile.adr)] = (
      tile.adr,
      wp.array(np.array(out, np.int32), dtype=int, device=tile.adr.device) if ok else None,
    )
  return e[1]


def chol_blocks_advance_ok(m: types.Model, d: types.Data) -> bool:
  """Whether the Euler block solves can advance qvel and qpos themselves (every block native, its joints contiguous)."""
  # (blocks past 32 DOFs: their solves' registers already spill, the advance's add to it: a 54-DOF tree +4%)
  return chol_blocks_native_all(m, d) and all(t.size <= 32 and _block_jnt(m, t) is not None for t in m.M_tiles)


def chol_solve_blocks(
  m: types.Model,
  d: types.Data,
  M: wp.array2d[float],
  x: wp.array2d[float],
  y: wp.array2d[float],
  diag=None,
  skip=None,
  eadv: bool = False,
):
  """Solves (M + timestep diag) x = y on the dense gathered blocks of M (factor_solve_i without the factor)."""
  for tile in m.M_tiles:
    if tile.elemid.size == 0 and M is d.M and diag is None:  # (qacc_smooth: scalar tiles keep d.qLD, d.qLDiagInv)
      wp.launch(
        smooth._small_cholesky_factorize_solve_block(tile.size, False),
        dim=(d.nworld, tile.adr.size),
        inputs=[m.dof_treeid, m.M_rowadr, m.qLD_block_adr, M, d.tree_awake, tile.adr, y],
        outputs=[d.qLDiagInv, x, d.qLD],
        block_dim=m.block_dim.small_cholesky,
      )
      continue
    if _blk_native(tile.size, d.qacc.device):
      from mujoco_warp._src import solver_cn  # noqa: PLC0415

      wpb = blk_wpb(d.qacc.device)
      kernel = solver_cn.chol_block_native(tile.size, wpb, d.qacc.device.arch, eadv)
      wp.launch_tiled(
        kernel,
        dim=((d.nworld + wpb - 1) // wpb, tile.adr.size),
        inputs=[m.opt.timestep, M, _tile_elemid(m, tile), tile.adr, y, diag],
        outputs=[
          x,
          skip,
          m.jnt_type if eadv else None,
          m.jnt_qposadr if eadv else None,
          m.jnt_dofadr if eadv else None,
          _block_jnt(m, tile) if eadv else None,
          d.qvel if eadv else None,
          d.qpos if eadv else None,
        ],
        block_dim=32 * wpb,
      )
      continue
    kernel = _chol_solve_block(tile.size)
    wp.launch_tiled(
      kernel,
      dim=(d.nworld, tile.adr.size),
      inputs=[m.opt.timestep, M, _tile_elemid(m, tile), tile.adr, y, diag],
      outputs=[x],
      block_dim=32,
    )
