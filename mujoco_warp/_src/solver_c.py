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
"""Experiment: Newton solve, one warp per world, in NablaEngine's structure (MJW_SOLVER_C=1).

Rows are of two kinds only: contact rows, whose Jacobians come from the per-world contact records
(constraint.contact_hand, lean), and rows with a single Jacobian entry (dof limits, dof friction),
described by (dof, coefficient). The world's state lives in shared memory; the exact line search
keeps the rows in registers. Worlds with other rows, more rows than NR or more contacts than the
records hold are solved by solver_fused (flagged in fallback_out).
"""

import os

import warp as wp

from mujoco_warp._src import types
from mujoco_warp._src.solver_fused import _ballot
from mujoco_warp._src.solver_fused import _bit_rank
from mujoco_warp._src.solver_fused import _clear_low
from mujoco_warp._src.solver_fused import _clear_low32
from mujoco_warp._src.solver_fused import _clock
from mujoco_warp._src.solver_fused import _ffs
from mujoco_warp._src.solver_fused import _hi32
from mujoco_warp._src.solver_fused import _lane_id
from mujoco_warp._src.solver_fused import _lo32
from mujoco_warp._src.solver_fused import _low_bit
from mujoco_warp._src.solver_fused import _match_any64
from mujoco_warp._src.solver_fused import _mk64
from mujoco_warp._src.solver_fused import _nth_bit64
from mujoco_warp._src.solver_fused import _popc
from mujoco_warp._src.solver_fused import _popc64
from mujoco_warp._src.solver_fused import _rank_below
from mujoco_warp._src.solver_fused import _shfl_f
from mujoco_warp._src.solver_fused import _shfl_u
from mujoco_warp._src.solver_fused import _syncwarp
from mujoco_warp._src.solver_fused import _uni
from mujoco_warp._src.solver_fused import _uni_int
from mujoco_warp._src.solver_fused import _warp_all
from mujoco_warp._src.solver_fused import _warp_any
from mujoco_warp._src.solver_fused import _warp_sum
from mujoco_warp._src.solver_fused import _warp_sum3
from mujoco_warp._src.warp_util import cache_kernel

_QUADRATIC = int(types.ConstraintState.QUADRATIC.value)
_SATISFIED = int(types.ConstraintState.SATISFIED.value)
_LINEARNEG = int(types.ConstraintState.LINEARNEG.value)
_LINEARPOS = int(types.ConstraintState.LINEARPOS.value)

_C = os.environ.get("MJW_SOLVER_C", "1") == "1"
NR_MAX = int(os.environ.get("MJW_C_NR", "128"))  # rows in shared memory
_ORDER_STALE = os.environ.get("MJW_C_ORDER_STALE", "0") == "1"  # experiment: the previous substep's order


@wp.kernel
def _iota(out: wp.array[int]):
  i = wp.tid()
  out[i] = i


_FBPRE = os.environ.get("MJW_C_FBPRE", "0") == "1"  # experiment: the too-many-rows worlds on a side stream


@wp.kernel
def _fb_mark(
  nefc_in: wp.array[int],
  nr: int,
  hcount_in: wp.array[int],
  hncs: int,
  prefb_out: wp.array[int],
  list_out: wp.array[int],
  count_out: wp.array[int],
):
  w = wp.tid()
  fb = nefc_in[w] > nr or wp.min(hcount_in[w], 127) > hncs
  prefb_out[w] = wp.where(fb, 1, 0)
  if fb and list_out:
    list_out[wp.atomic_add(count_out, 0, 1)] = w


_ORDER_SIDE = os.environ.get("MJW_C_ORDER_SIDE", "0") == "1"  # experiment: the world order off the critical path


def _pre_order_on(m: types.Model, d: types.Data) -> bool:
  from mujoco_warp._src import solver_fused  # noqa: PLC0415

  waves = d.nworld / max(1, 8 * d.qacc.device.sm_count)
  return (
    _ORDER_SIDE
    and _ORDER
    and waves > _ORDER_WAVES
    and _NATIVE
    and m.nv <= 40
    and d.nefc.device.is_cuda
    and solver_fused._ORDER_MB
    and m.opt.solver == types.SolverType.NEWTON
    and supported(m, d)
  )


@wp.kernel
def _order_ccount(
  nacon_in: wp.array[int],
  type_in: wp.array[int],
  dist_in: wp.array[float],
  includemargin_in: wp.array[float],
  dim_in: wp.array[int],
  worldid_in: wp.array[int],
  nefc_io: wp.array[int],
):
  c = wp.tid()
  if c >= nacon_in[0]:
    return
  if (type_in[c] & int(types.ContactType.CONSTRAINT)) == 0 or not (dist_in[c] - includemargin_in[c] < 0.0):
    return
  dm = dim_in[c]
  wp.atomic_add(nefc_io, worldid_in[c], wp.where(dm == 1, 1, 2 * (dm - 1)))


def pre_order_begin(m: types.Model, d: types.Data) -> bool:
  """After the kinematics (nefc: the limit rows): snapshot nefc on a side stream before the contact rows add to it."""
  if not _pre_order_on(m, d):
    return False
  from mujoco_warp._src import smooth  # noqa: PLC0415

  key = (id(d.qacc), "pord")
  if key not in _FALLBACK or _FALLBACK[key][0] is not d.qacc:
    _FALLBACK[key] = (d.qacc, wp.empty(d.nworld, dtype=int, device=d.qacc.device))
  est = _FALLBACK[key][1]
  main = wp.get_stream(d.qacc.device)
  side = smooth._side_stream(d.qacc.device, 5)
  side.wait_stream(main)
  with wp.ScopedStream(side):
    wp.copy(est, d.nefc)
  d._pre_order_est = (est, side)
  return True


def pre_order_end(m: types.Model, d: types.Data):
  """After the narrowphase: the rows each contact will take added to the snapshot, then the order, on the side stream;
  the contact rows wait for the snapshot only (solve_c joins the order)."""
  est, side = d._pre_order_est
  from mujoco_warp._src import solver_fused  # noqa: PLC0415

  d._pre_order_est = None
  main = wp.get_stream(d.qacc.device)
  main.wait_stream(side)  # (the snapshot precedes the rows' increments)
  side.wait_stream(main)  # (the contacts)
  with wp.ScopedStream(side):
    c = d.contact
    wp.launch(_order_ccount, dim=d.naconmax, inputs=[d.nacon, c.type, c.dist, c.includemargin, c.dim, c.worldid], outputs=[est])
    order = solver_fused._order(d, m, nefc=est)
  d._pre_order = (order, side)


_FBSIDE = os.environ.get("MJW_C_FBSIDE", "1") == "1"
_FB_MB = os.environ.get("MJW_C_FB_MB", "1") == "1"
_FB_LIST = os.environ.get("MJW_C_FB_LIST", "1") == "1"  # (persistent fallback kernels over a compact list)
_FB_NB = int(os.environ.get("MJW_C_FB_NB", "1024"))  # (their blocks: 32 took 10x on models whose worlds mostly fall back)
_FB_FIRST = os.environ.get("MJW_C_FB_FIRST", "1") == "1"  # (the native solve waits until the fallback is launched)
_FB_MID = os.environ.get("MJW_C_FB_MID", "1") == "1"  # (experiment: the fallback chain between the order kernels)


_FB_SAFE = {}


def _fb_static_safe(m: types.Model) -> bool:
  if getattr(m, "_fb_safe", None) is not None:  # (put_model: also known during a first capture)
    return m._fb_safe and m.opt.cone == types.ConeType.PYRAMIDAL
  key = id(m.jnt_type)
  if key not in _FB_SAFE:
    if wp.get_device(m.jnt_type.device).is_capturing:
      return False  # (no host reads while capturing: the conditional path)
    _FB_SAFE[key] = _fb_static_safe_eval(m)
  return _FB_SAFE[key]


def records_safe(m: types.Model) -> bool:
  """Whether the record solve takes the model statically (no rows it can't take), up to equalities that start
  inactive: the native solve sends a world that activates one to the fallback."""
  rec = getattr(m, "_rec_safe", None)
  if rec is None:
    return _fb_static_safe(m)
  return rec and m.opt.cone == types.ConeType.PYRAMIDAL


def _fb_static_safe_eval(m: types.Model) -> bool:
  """Whether every row the native solve can see is a contact record or a +-1 single-entry row (joint limits, dof
  friction): then only too many rows or slots send a world to the fallback, and both are known before the solve."""
  import numpy as np  # noqa: PLC0415

  jt = m.jnt_type.numpy() if hasattr(m.jnt_type, "numpy") else np.asarray(m.jnt_type)
  lim = m.jnt_limited.numpy() if hasattr(m.jnt_limited, "numpy") else np.asarray(m.jnt_limited)
  ball_lim = bool(np.any((jt == int(types.JointType.BALL)) & (lim != 0)))
  ten_rows = m.ntendon > 0 and (bool(np.any(m.tendon_limited.numpy() != 0)) or bool(np.any(m.tendon_frictionloss.numpy() != 0)))
  condim = set(np.unique(m.geom_condim.numpy()).tolist()) | (set(np.unique(m.pair_dim.numpy()).tolist()) if m.npair else set())
  return (
    m.neq == 0
    and not ball_lim
    and not ten_rows
    and condim <= {1, 3}
    and m.opt.cone == types.ConeType.PYRAMIDAL
    and not (m.opt.disableflags & types.DisableBit.CONTACT and False)
  )


_MAXREG = int(os.environ.get("MJW_C_MAXREG", "0"))
_ORDER = os.environ.get("MJW_C_ORDER", "1") == "1"
_ORDER_WAVES = float(os.environ.get("MJW_C_ORDER_WAVES", "1.2"))  # ordering above this many waves (at 8 per SM)
_LS_MAX = 40
STUB = set(os.environ.get("MJW_C_STUB", "").split(","))  # experiment: phases compiled out (results wrong)
# M (packed) in a per-world global scratch instead of shared memory (more worlds per SM)
_MGLOBAL = os.environ.get("MJW_C_MGLOBAL") == "1"
# assembly: the member's J and C J staged in shared memory (coalesced loads, no dof search per pair)
_HSTAGE = os.environ.get("MJW_C_HSTAGE", "1") == "1"
_HCHUNK = int(os.environ.get("MJW_C_HCHUNK", "1"))  # group members staged together (1: one at a time)
_COPY_UNROLL = os.environ.get("MJW_C_COPY_UNROLL", "1") == "1"
# the Hessian assembly inlined (MJW_C_HESS_INLINE=0: a separate function)
_LINEINFO = os.environ.get("MJW_C_LINEINFO") == "1"
_OPQ = set(os.environ.get("MJW_C_OPQ", "").split(","))  # where w / lane are made opaque (experiment, neutral)
_NCSH = int(os.environ.get("MJW_C_NCSH", "0"))
_SEAL = set(os.environ.get("MJW_C_SEAL", "").split(","))  # experiment: opaque loop state at phase boundaries
_NATIVE = os.environ.get("MJW_C_NATIVE", "1") == "1"  # experiment: the kernel body as native CUDA (solver_cn)
_LSREG = os.environ.get("MJW_C_LSREG", "1") == "1"  # experiment: line search rows cached in registers
_PAD = int(
  os.environ.get("MJW_C_PAD", "0")
)  # experiment: extra shared bytes per world (fewer worlds per SM)  # contact records cached in shared memory per world
_FACTOR_INLINE = False if os.environ.get("MJW_C_FACTOR_INLINE") == "0" else None
_HESS_INLINE = False if os.environ.get("MJW_C_HESS_INLINE") == "0" else None

PHASES = ["init", "constraint+grad", "assembly", "factor", "trisolve", "ls setup", "ls loop", "update"]
_P_FACTORS = 8
_P_TOTAL = 9
_P_NEFC = 10
_P_NITER = 11
NPROF = 28  # 18, 19: factor updates done / abandoned; 12..15: assembly sub-phases (M copy, single-entry rows, contact coefficients, groups); 16, 17: zone changes


@wp.func_native('int r; asm volatile("mov.b32 %0, %1;" : "=r"(r) : "r"(x)); return r;')
def _opq(x: int) -> int: ...


@wp.func_native('float r; asm volatile("mov.b32 %0, %1;" : "=f"(r) : "f"(x)); return r;')
def _opqf(x: float) -> float: ...


@cache_kernel
def _solve_c(nv: int, njmax: int, nr: int, hk: int, ncs: int, warmstart: bool, run_qacc_smooth: bool, prof: bool):
  NV = nv
  NJ = njmax
  NR = nr  # row capacity (multiple of 32)
  RT = NR // 32
  HK = hk
  NCS = ncs
  NCSH = _NCSH
  PROF = prof
  NTRI = NV * (NV + 1) // 2
  NH = min(NV, 32)
  NT = NV - NH
  HV = (NT + 1 + 3) // 4
  HS = 4 * HV
  vecw = wp.types.vector(length=NH, dtype=float)
  vect = wp.types.vector(length=max(NT, 1), dtype=float)
  vectb = wp.types.vector(length=max(NT * (NT + 1) // 2, 1), dtype=float)
  vect1 = wp.types.vector(length=NT + 1, dtype=float)
  rowf = wp.types.vector(length=RT, dtype=float)
  HPAIRS = (HK * (HK + 1) // 2 + 31) // 32
  NCOPY = (NTRI + 31) // 32
  veccp = wp.types.vector(length=NCOPY, dtype=float)
  vecp = wp.types.vector(length=max(HPAIRS, 1), dtype=float)
  vecpi = wp.types.vector(length=max(HPAIRS, 1), dtype=int)
  # dof vectors: the Mp (line search, update) and J'f (forces .. gradient, outputs) never live together
  V_QACC, V_MA, V_QSM, V_GRAD, V_P, V_MP = (k * NV for k in range(6))
  V_JTF = V_MP

  @wp.func_native(f"__shared__ float buf[{1 if _MGLOBAL else NTRI}]; if (op == 1) buf[i] = v; return buf[i];")
  def sM_(op: int, i: int, v: float) -> float: ...

  @wp.func_native(f"float* c = ((float*)a.data) + (long long)w * {NTRI} + i; if (op == 1) *c = v; return *c;")
  def gM(op: int, a: wp.array2d[float], w: int, i: int, v: float) -> float: ...

  @wp.func
  def mget(Mg: wp.array2d[float], w: int, i: int) -> float:
    if wp.static(_MGLOBAL):
      return gM(0, Mg, w, i, 0.0)
    return sM_(0, i, 0.0)

  @wp.func
  def mset(Mg: wp.array2d[float], w: int, i: int, v: float):
    if wp.static(_MGLOBAL):
      gM(1, Mg, w, i, v)
    else:
      sM_(1, i, v)

  @wp.func_native(f"__shared__ float buf[{max(_PAD // 4, 1)}]; buf[i] = v; return buf[{max(_PAD // 4, 1) - 1}];")
  def sPad(i: int, v: float) -> float: ...

  @wp.func_native(f"__shared__ float buf[{NTRI}]; if (op == 1) buf[i] = v; return buf[i];")
  def sL(op: int, i: int, v: float) -> float: ...

  @wp.func_native(f"__shared__ float buf[{6 * NV}]; if (op == 1) buf[i] = v; return buf[i];")
  def sV(op: int, i: int, v: float) -> float: ...

  @wp.func_native(f"__shared__ float buf[{NR}]; if (op == 1) buf[i] = v; return buf[i];")
  def sJar(op: int, i: int, v: float) -> float: ...  # J qacc - aref

  @wp.func_native(f"__shared__ float buf[{NR}]; if (op == 1) buf[i] = v; return buf[i];")
  def sJv(op: int, i: int, v: float) -> float: ...  # forces (constraint phase), J p (line search)

  @wp.func_native(f"__shared__ float buf[{NR}]; if (op == 1) buf[i] = v; return buf[i];")
  def sCoef(op: int, i: int, v: float) -> float: ...  # single-entry rows: the entry

  @wp.func_native(f"__shared__ signed char buf[{NR}]; if (op == 1) buf[i] = (signed char)v; return buf[i];")
  def sZ(op: int, i: int, v: int) -> int: ...  # row state

  @wp.func_native(f"__shared__ signed char buf[{NR}]; if (op == 1) buf[i] = (signed char)v; return buf[i];")
  def sMap(op: int, i: int, v: int) -> int: ...  # row -> its contact's slot, -1: single-entry row

  @wp.func_native(f"__shared__ unsigned char buf[{NR}]; if (op == 1) buf[i] = (unsigned char)v; return buf[i];")
  def sDof(op: int, i: int, v: int) -> int: ...  # single-entry rows: the dof

  @wp.func_native(
    f"__shared__ float buf[{6 * HK * max(_HCHUNK, 1) if _HSTAGE else 1}]; if (op == 1) buf[i] = v; return buf[i];"
  )
  def sGJ(op: int, i: int, v: float) -> float: ...  # assembly: a contact's frame rows J and G = C J

  @wp.func_native(
    f"__shared__ unsigned char buf[{HK if _HSTAGE else 1}]; if (op == 1) buf[i] = (unsigned char)v; return buf[i];"
  )
  def sGd(op: int, i: int, v: int) -> int: ...  # assembly: the group's support dofs

  sbx_src = (
    f"__shared__ __align__(16) float buf[{2 * (HS + 32)}];\n"
    "if (op == 1) { buf[i] = v[0]; return v; }\n"
    "float4 c = *reinterpret_cast<const float4*>(&buf[i]);\n"
    "return wp::vec4(c.x, c.y, c.z, c.w);"
  )

  @wp.func_native(sbx_src)
  def sbx(op: int, i: int, v: wp.vec4) -> wp.vec4: ...

  @wp.func_native(f"return ((const float*)a.data)[(long long)w * {NJ} + r];")
  def ldr(a: wp.array2d[float], w: int, r: int) -> float: ...

  @wp.func_native(f"return ((const int*)a.data)[(long long)w * {NJ} + r];")
  def ldri(a: wp.array2d[int], w: int, r: int) -> int: ...

  @wp.func_native("return ((const float*)a.data)[(long long)w * a.shape[2] + i];")
  def ldjf(a: wp.array3d[float], w: int, i: int) -> float: ...

  @wp.func_native("return ((const int*)a.data)[(long long)w * a.shape[2] + i];")
  def ldji(a: wp.array3d[int], w: int, i: int) -> int: ...

  @wp.func_native(f"return ((const float*)a.data)[(long long)w * {NCS * 3 * HK} + i];")
  def ldhj(a: wp.array2d[float], w: int, i: int) -> float: ...

  # the world's first NCSH contact records in shared memory (staged at init), the others from global
  NSH = NCSH * 3 * HK

  @wp.func_native(f"__shared__ float buf[{max(NSH, 1)}]; if (op == 1) buf[i] = v; return buf[i];")
  def sHJ(op: int, i: int, v: float) -> float: ...

  @wp.func
  def hj(a: wp.array2d[float], w: int, i: int) -> float:
    if wp.static(NSH > 0):
      if i < NSH:
        return sHJ(0, i, 0.0)
    return ldhj(a, w, i)

  @wp.func
  def tri(i: int, j: int) -> int:
    return i * (i + 1) // 2 + j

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

  @wp.func
  def piece(x: float, D: float, f: float, kind: int) -> wp.vec3:
    """(state, cost derivative, curvature) of a row at x."""
    if kind == 1:
      rf = f / wp.max(D, types.MJ_MINVAL)
      if x <= -rf:
        return wp.vec3(float(_LINEARNEG), -f, 0.0)
      if x >= rf:
        return wp.vec3(float(_LINEARPOS), f, 0.0)
    elif kind == 2:
      if x >= 0.0:
        return wp.vec3(float(_SATISFIED), 0.0, 0.0)
    return wp.vec3(float(_QUADRATIC), D * x, D)

  @wp.func
  def cost(x: float, D: float, f: float, kind: int) -> float:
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

  @wp.func
  def rows_jv(
    lane: int,
    w: int,
    nefc: int,
    ncw: int,
    off: int,
    hmeta_in: wp.array2d[wp.vec4],
    hmask_in: wp.array2d[wp.uint64],
    hJ_in: wp.array2d[float],
  ):
    """J v for every row into sJv (v the shared dof vector at off)."""
    for c in range(lane, ncw, 32):  # contacts: the 3 frame dots, then the pyramid rows
      meta = hmeta_in[w, c]
      mk = hmask_in[w, c]
      jb = 3 * c * HK
      un = float(0.0)
      u1 = float(0.0)
      u2 = float(0.0)
      for k in range(_popc64(mk)):
        v = sV(0, off + _low_bit(mk), 0.0)
        mk = _clear_low(mk)
        un += hj(hJ_in, w, jb + k) * v
        u1 += hj(hJ_in, w, jb + HK + k) * v
        u2 += hj(hJ_in, w, jb + 2 * HK + k) * v
      r0 = int(meta[0])
      nr = int(meta[1])
      u1 *= meta[2]
      u2 *= meta[3]
      sJv(1, r0, un + u1)
      if nr > 1:
        sJv(1, r0 + 1, un - u1)
      if nr > 2:
        sJv(1, r0 + 2, un + u2)
      if nr > 3:
        sJv(1, r0 + 3, un - u2)
    for r in range(lane, nefc, 32):  # single-entry rows
      if sMap(0, r, 0) < 0:
        sJv(1, r, sCoef(0, r, 0.0) * sV(0, off + sDof(0, r, 0), 0.0))
    _syncwarp()

  @wp.func
  def matvec(Mg: wp.array2d[float], w: int, lane: int, nv: int, off: int, out: int):
    for i in range(lane, NV, 32):
      s = float(0.0)
      for j in range(nv):
        s += mget(Mg, w, trim(i, j)) * sV(0, off + j, 0.0)
      sV(1, out + i, s)

  @wp.func(inline=_FACTOR_INLINE)
  def factor_solve(lane: int, nh: int) -> wp.vec4:
    """Factorizes H (in sL) in place and solves L L' x = grad: (x0, x1, id0, id1) of the lane."""
    id0 = float(1.0)
    id1 = float(1.0)
    x0 = float(0.0)
    x1 = float(0.0)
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
      bt[tt] = sV(0, V_GRAD + NH + tt, 0.0)
      for tu in range(wp.static(NT)):
        if wp.static(tu <= tt):
          TB[wp.static(tt * (tt + 1) // 2 + tu)] = sL(0, tri(NH + tt, NH + tu), 0.0)
    y = float(0.0)
    if lane < NH:
      y = sV(0, V_GRAD + lane, 0.0)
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
    xt = vect()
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

  @wp.func(inline=_HESS_INLINE)
  def hessian(
    Mg: wp.array2d[float],
    lane: int,
    w: int,
    nefc: int,
    ncw: int,
    efc_D_in: wp.array2d[float],
    hmeta_in: wp.array2d[wp.vec4],
    hmask_in: wp.array2d[wp.uint64],
    hJ_in: wp.array2d[float],
    prof_out: wp.array2d[wp.int64],
  ):
    # H = M + the quadratic rows: single-entry rows on the diagonal, contacts per support group
    t0 = _clock()
    if wp.static(_COPY_UNROLL):
      # all loads first, then the stores (NablaEngine's L = M)
      mv = veccp()
      for k in range(wp.static(NCOPY)):
        if wp.static(32 * k < NTRI):
          if lane + 32 * k < NTRI:
            mv[k] = mget(Mg, w, lane + 32 * k)
      for k in range(wp.static(NCOPY)):
        if wp.static(32 * k < NTRI):
          if lane + 32 * k < NTRI:
            sL(1, lane + 32 * k, mv[k])
    else:
      for e in range(lane, wp.static(0 if "hcopy" in STUB else NTRI), 32):
        sL(1, e, mget(Mg, w, e))
    t0 = mark(prof_out, w, lane, 12, t0)
    for t in range(wp.static(0 if "hsing" in STUB else RT)):
      if 32 * t < nefc:
        r_own = lane + 32 * t
        sq = int(0)
        if r_own < nefc:
          if sMap(0, r_own, 0) < 0 and sZ(0, r_own, 0) == _QUADRATIC:
            sq = 1
        bits = _ballot(sq)
        while bits != wp.uint32(0):
          src = _ffs(bits)
          bits = _clear_low32(bits)
          r = src + 32 * t
          if lane == 0:
            cf = sCoef(0, r, 0.0)
            de = tri(sDof(0, r, 0), sDof(0, r, 0))
            sL(1, de, sL(0, de, 0.0) + ldr(efc_D_in, w, r) * cf * cf)
    t0 = mark(prof_out, w, lane, 13, t0)
    for hc0 in range(0, wp.static(0 if "hess" in STUB else 1) * ncw, 32):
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
        if sZ(0, r0, 0) == _QUADRATIC:
          dd0 = ldr(efc_D_in, w, r0)
        if nr > 1:
          if sZ(0, r0 + 1, 0) == _QUADRATIC:
            dd1 = ldr(efc_D_in, w, r0 + 1)
        if nr > 2:
          if sZ(0, r0 + 2, 0) == _QUADRATIC:
            dd2 = ldr(efc_D_in, w, r0 + 2)
        if nr > 3:
          if sZ(0, r0 + 3, 0) == _QUADRATIC:
            dd3 = ldr(efc_D_in, w, r0 + 3)
        k0 = dd0 + dd1 + dd2 + dd3
        k1 = meta[2] * (dd0 - dd1)
        k2 = meta[2] * meta[2] * (dd0 + dd1)
        k3 = meta[3] * (dd2 - dd3)
        k4 = meta[3] * meta[3] * (dd2 + dd3)
        hm = hmask_in[w, hc]
      hact = int(k0 != 0.0)
      hkey = hm
      if hact == 0:
        hkey = ~wp.uint64(0) - wp.uint64(lane)
      grp = _match_any64(hkey)
      lead = _ballot(int(hact != 0 and _ffs(grp) == lane))
      t0 = mark(prof_out, w, lane, 14, t0)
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
        if wp.static(_HSTAGE):
          # the support's dofs once per group
          for dd in range(lane, NV, 32):  # dof dd at its rank among the support's set bits
            rk = _bit_rank(mk, dd)
            if rk >= 0:
              sGd(1, rk, dd)
        if wp.static(_HCHUNK > 1):
          # up to HCHUNK members at a time: their J and C J staged together (one load latency, one sync)
          while gm != wp.uint32(0):
            # the next chunk: lane k < 32 of the chunk's lanes; members by their lane in the contact block
            chunk = wp.uint32(0)
            for _cj in range(wp.static(_HCHUNK)):
              if gm != wp.uint32(0):
                chunk = chunk | (gm & (~gm + wp.uint32(1)))
                gm = _clear_low32(gm)
            nmem = _popc(chunk)
            _syncwarp()
            # one pass: lane q -> (member, support position); the member's coefficients by shuffle (every
            # lane takes part in each shuffle: uniform trip count)
            for qb in range(0, nmem * nsup, 32):
              q = qb + lane
              mi = q // wp.max(nsup, 1)
              k = q - mi * nsup
              cm = chunk
              for _sk in range(wp.min(mi, wp.static(_HCHUNK))):
                cm = _clear_low32(cm)
              ci = _ffs(cm) & 31
              q0 = _shfl_f(k0, ci)
              q1 = _shfl_f(k1, ci)
              q2 = _shfl_f(k2, ci)
              q3 = _shfl_f(k3, ci)
              q4 = _shfl_f(k4, ci)
              if q < nmem * nsup:
                jb = 3 * (hc0 + ci) * HK
                jn = hj(hJ_in, w, jb + k)
                j1 = hj(hJ_in, w, jb + HK + k)
                j2 = hj(hJ_in, w, jb + 2 * HK + k)
                ob = mi * 6 * HK
                sGJ(1, ob + k, jn)
                sGJ(1, ob + HK + k, j1)
                sGJ(1, ob + 2 * HK + k, j2)
                sGJ(1, ob + 3 * HK + k, q0 * jn + q1 * j1 + q3 * j2)
                sGJ(1, ob + 4 * HK + k, q1 * jn + q2 * j1)
                sGJ(1, ob + 5 * HK + k, q3 * jn + q4 * j2)
            _syncwarp()
            for mi in range(nmem):
              ob = mi * 6 * HK
              for jj in range(wp.static(HPAIRS)):
                if lane + 32 * jj < npairs:
                  pa = hpa[jj]
                  pb = hpb[jj]
                  hv[jj] = hv[jj] + (
                    sGJ(0, ob + pa, 0.0) * sGJ(0, ob + 3 * HK + pb, 0.0)
                    + sGJ(0, ob + HK + pa, 0.0) * sGJ(0, ob + 4 * HK + pb, 0.0)
                    + sGJ(0, ob + 2 * HK + pa, 0.0) * sGJ(0, ob + 5 * HK + pb, 0.0)
                  )
        else:
          while gm != wp.uint32(0):
            ci = _ffs(gm)
            gm = _clear_low32(gm)
            q0 = _shfl_f(k0, ci)
            q1 = _shfl_f(k1, ci)
            q2 = _shfl_f(k2, ci)
            q3 = _shfl_f(k3, ci)
            q4 = _shfl_f(k4, ci)
            jb = 3 * (hc0 + ci) * HK
            if wp.static(_HSTAGE):
              # the member's frame rows J (coalesced) and G = C J into shared memory, then the pairs
              _syncwarp()
              for k in range(lane, wp.static(0 if "gstage" in STUB else 1) * nsup, 32):
                jn = hj(hJ_in, w, jb + k)
                j1 = hj(hJ_in, w, jb + HK + k)
                j2 = hj(hJ_in, w, jb + 2 * HK + k)
                sGJ(1, k, jn)
                sGJ(1, HK + k, j1)
                sGJ(1, 2 * HK + k, j2)
                sGJ(1, 3 * HK + k, q0 * jn + q1 * j1 + q3 * j2)
                sGJ(1, 4 * HK + k, q1 * jn + q2 * j1)
                sGJ(1, 5 * HK + k, q3 * jn + q4 * j2)
              _syncwarp()
              for jj in range(wp.static(0 if "gpairs" in STUB else HPAIRS)):
                if lane + 32 * jj < npairs:
                  pa = hpa[jj]
                  pb = hpb[jj]
                  hv[jj] = hv[jj] + (
                    sGJ(0, pa, 0.0) * sGJ(0, 3 * HK + pb, 0.0)
                    + sGJ(0, HK + pa, 0.0) * sGJ(0, 4 * HK + pb, 0.0)
                    + sGJ(0, 2 * HK + pa, 0.0) * sGJ(0, 5 * HK + pb, 0.0)
                  )
            else:
              for jj in range(wp.static(HPAIRS)):
                if lane + 32 * jj < npairs:
                  pa = hpa[jj]
                  pb = hpb[jj]
                  jnb = hj(hJ_in, w, jb + pb)
                  j1b = hj(hJ_in, w, jb + HK + pb)
                  j2b = hj(hJ_in, w, jb + 2 * HK + pb)
                  hv[jj] = hv[jj] + (
                    hj(hJ_in, w, jb + pa) * (q0 * jnb + q1 * j1b + q3 * j2b)
                    + hj(hJ_in, w, jb + HK + pa) * (q1 * jnb + q2 * j1b)
                    + hj(hJ_in, w, jb + 2 * HK + pa) * (q3 * jnb + q4 * j2b)
                  )
        for jj in range(wp.static(0 if "grmw" in STUB else HPAIRS)):
          if lane + 32 * jj < npairs:
            if wp.static(_HSTAGE):
              he = tri(sGd(0, hpa[jj], 0), sGd(0, hpb[jj], 0))
            else:
              he = tri(_nth_bit64(mk, hpa[jj]), _nth_bit64(mk, hpb[jj]))
            sL(1, he, sL(0, he, 0.0) + hv[jj])
        _syncwarp()
    t0 = mark(prof_out, w, lane, 15, t0)

  @wp.kernel(
    module="unique",
    enable_backward=False,
    module_options={"fast_math": True, "lineinfo": _LINEINFO},
    cuda_max_registers=_MAXREG or None,
  )
  def kernel(
    # Model:
    opt_tolerance: wp.array[float],
    opt_ls_tolerance: wp.array[float],
    opt_iterations: int,
    opt_ls_iterations: int,
    tri_madr: wp.array[int],
    Mg: wp.array2d[float],
    # Data in:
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
    # Data out:
    qacc_out: wp.array2d[float],
    efc_Ma_out: wp.array2d[float],
    efc_force_out: wp.array2d[float],
    efc_state_out: wp.array2d[int],
    qfrc_constraint_out: wp.array2d[float],
    solver_niter_out: wp.array[int],
    fallback_out: wp.array[int],
    any_fallback_out: wp.array[int],
    prof_out: wp.array2d[wp.int64],
    order_in: wp.array[int],
    overflow_io: wp.array[int],
  ):
    w, lane = wp.tid()
    lane = _lane_id()
    if order_in:
      w = order_in[w]
    t_start = _clock()
    t0 = t_start
    nefc = _uni_int(wp.min(nefc_in[w], NJ), wp.static(NJ.bit_length()))
    ne = _uni_int(wp.min(ne_in[w], NJ), wp.static(NJ.bit_length()))
    nf = _uni_int(wp.min(nf_in[w], NJ), wp.static(NJ.bit_length()))
    ncw = _uni_int(hcount_in[w], 8)
    tol = opt_tolerance[w % opt_tolerance.shape[0]]
    ls_tol = opt_ls_tolerance[w % opt_ls_tolerance.shape[0]]
    nv = tri_madr.shape[0] * 0 + NV  # runtime bounds (= NV, NH): keep the factorization loops rolled
    nh = wp.min(nv, NH)

    # rows: contact rows by their record's slot, the others must have one Jacobian entry
    bad = int(nefc > NR or ncw > hncs)
    if bad == 0:
      for r in range(lane, NR, 32):
        sMap(1, r, -1)
      _syncwarp()
      for c in range(lane, ncw, 32):
        meta = hmeta_in[w, c]
        for i in range(int(meta[1])):
          sMap(1, int(meta[0]) + i, c)
      _syncwarp()
      for r in range(lane, nefc, 32):
        if sMap(0, r, 0) < 0:
          if ldri(efc_J_rownnz_in, w, r) != 1:
            bad = 1
          else:
            adr = ldri(efc_J_rowadr_in, w, r)
            sDof(1, r, ldji(efc_J_colind_in, w, adr))
            sCoef(1, r, ldjf(efc_J_in, w, adr))
    if _uni(int(_warp_any(bad) == 0)) == 0:
      if lane == 0:
        fallback_out[w] = 1
        any_fallback_out[0] = 1
      return
    if lane == 0:
      fallback_out[w] = 0

    # M (packed) and the inverse trace that scales the termination tests
    tr = float(0.0)
    for e in range(lane, NTRI, 32):
      madr = tri_madr[e]
      v = float(0.0)
      if madr != -1:
        if madr < -1:
          madr = -2 - madr
          v = M_in[w, madr]
          tr += v
        else:
          v = M_in[w, madr]
      mset(Mg, w, e, v)
    scale = 1.0 / wp.max(types.MJ_MINVAL, _warp_sum(tr))
    if wp.static(_PAD > 0):
      if scale < 0.0:  # never (opaque to the compiler)
        scale = sPad(lane, scale)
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
    for i in range(lane, wp.min(ncw, wp.static(NCSH)) * 3 * HK, 32):
      sHJ(1, i, ldhj(hJ_in, w, i))
    _syncwarp()
    matvec(Mg, w, lane, nv, V_QACC, V_MA)
    rows_jv(lane, w, nefc, ncw, V_QACC, hmeta_in, hmask_in, hJ_in)
    for r in range(lane, nefc, 32):
      sJar(1, r, sJv(0, r, 0.0) - ldr(efc_aref_in, w, r))
      sZ(1, r, -1)
    _syncwarp()

    t0 = mark(prof_out, w, lane, 0, t0)
    niter = int(0)
    first = int(1)
    id0 = float(1.0)
    id1 = float(1.0)
    improvement = float(0.0)
    alpha = float(1.0)
    i0 = lane
    i1 = lane + 32
    for it in range(opt_iterations + 1):
      if wp.static("top" in _OPQ):
        w = _opq(w)
      if wp.static("lane" in _OPQ):
        lane = _opq(lane)
        nefc = _opq(nefc)
      # zones and forces at the current point (forces to sJv), J' f, whether a zone changed
      chg = int(0)
      for r in range(lane, nefc, 32):
        pc = piece(sJar(0, r, 0.0), ldr(efc_D_in, w, r), ldr(efc_frictionloss_in, w, r), row_kind(r, ne, nf))
        z = int(pc[0])
        if z != sZ(0, r, 0):
          chg = 1
        sZ(1, r, z)
        sJv(1, r, -pc[1])
      changed = _uni(int(_warp_any(chg) != 0))
      for i in range(lane, NV, 32):
        sV(1, V_JTF + i, 0.0)
      _syncwarp()
      # single-entry rows (few active: one at a time on lane 0)
      for t in range(wp.static(RT)):
        if 32 * t < nefc:
          r_own = lane + 32 * t
          sing = int(0)
          if r_own < nefc:
            if sMap(0, r_own, 0) < 0 and sJv(0, r_own, 0.0) != 0.0:
              sing = 1
          bits = _ballot(sing)
          while bits != wp.uint32(0):
            src = _ffs(bits)
            bits = _clear_low32(bits)
            r = src + 32 * t
            if lane == 0:
              di = V_JTF + sDof(0, r, 0)
              sV(1, di, sV(0, di, 0.0) + sCoef(0, r, 0.0) * sJv(0, r, 0.0))
      _syncwarp()
      # contacts: gathered per dof over the supports (NablaEngine's rows_jtf)
      acc0 = float(0.0)
      acc1 = float(0.0)
      for c0 in range(0, wp.static(0 if "jtf" in STUB else 1) * ncw, 32):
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
          f0 = sJv(0, hr0, 0.0)
          f1 = float(0.0)
          f2 = float(0.0)
          f3 = float(0.0)
          if hnr > 1:
            f1 = sJv(0, hr0 + 1, 0.0)
          if hnr > 2:
            f2 = sJv(0, hr0 + 2, 0.0)
          if hnr > 3:
            f3 = sJv(0, hr0 + 3, 0.0)
          g0 = f0 + f1 + f2 + f3
          g1 = meta[2] * (f0 - f1)
          g2 = meta[3] * (f2 - f3)
          hm = hmask_in[w, hc]
          glo = _lo32(hm)
          ghi = _hi32(hm)
        nblk = wp.min(32, ncw - c0)
        for i in range(nblk):
          lo = _shfl_u(glo, i)
          h0 = _shfl_f(g0, i)
          h1 = _shfl_f(g1, i)
          h2 = _shfl_f(g2, i)
          if (lo >> wp.uint32(lane)) & wp.uint32(1):
            kk = _rank_below(lo, lane)
            jb = (c0 + i) * 3 * HK + kk
            acc0 += h0 * hj(hJ_in, w, jb) + h1 * hj(hJ_in, w, jb + HK) + h2 * hj(hJ_in, w, jb + 2 * HK)
        if wp.static(NV > 32):
          hb = _ballot(int(ghi != wp.uint32(0)))
          while hb != wp.uint32(0):
            i = _ffs(hb)
            hb = _clear_low32(hb)
            lo = _shfl_u(glo, i)
            hi = _shfl_u(ghi, i)
            h0 = _shfl_f(g0, i)
            h1 = _shfl_f(g1, i)
            h2 = _shfl_f(g2, i)
            if (hi >> wp.uint32(lane)) & wp.uint32(1):
              kk = _popc(lo) + _rank_below(hi, lane)
              jb = (c0 + i) * 3 * HK + kk
              acc1 += h0 * hj(hJ_in, w, jb) + h1 * hj(hJ_in, w, jb + HK) + h2 * hj(hJ_in, w, jb + 2 * HK)
      gd = float(0.0)
      if i0 < NV:
        jtf = sV(0, V_JTF + i0, 0.0) + acc0
        sV(1, V_JTF + i0, jtf)
        g = sV(0, V_MA + i0, 0.0) - sV(0, V_QSM + i0, 0.0) - jtf
        sV(1, V_GRAD + i0, g)
        gd += g * g
      if i1 < NV:
        jtf = sV(0, V_JTF + i1, 0.0) + acc1
        sV(1, V_JTF + i1, jtf)
        g = sV(0, V_MA + i1, 0.0) - sV(0, V_QSM + i1, 0.0) - jtf
        sV(1, V_GRAD + i1, g)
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
      if wp.static("pre" in _SEAL):
        w = _opq(w)
        lane = _opq(lane)
        nefc = _opq(nefc)
        ne = _opq(ne)
        nf = _opq(nf)
        ncw = _opq(ncw)
        nv = _opq(nv)
        nh = _opq(nh)
        niter = _opq(niter)
        first = _opq(first)
        changed = _opq(changed)
        i0 = _opq(i0)
        i1 = _opq(i1)
        tol = _opqf(tol)
        ls_tol = _opqf(ls_tol)
        scale = _opqf(scale)
        improvement = _opqf(improvement)
        alpha = _opqf(alpha)
        id0 = _opqf(id0)
        id1 = _opqf(id1)
      x0 = float(0.0)
      x1 = float(0.0)
      if changed != 0 or first != 0:
        if wp.static(PROF):
          if lane == 0:
            prof_out[w, _P_FACTORS] = prof_out[w, _P_FACTORS] + wp.int64(1)
        if wp.static("hess" in _OPQ):
          hessian(Mg, _opq(lane), _opq(w), _opq(nefc), _opq(ncw), efc_D_in, hmeta_in, hmask_in, hJ_in, prof_out)
        else:
          hessian(Mg, lane, w, nefc, ncw, efc_D_in, hmeta_in, hmask_in, hJ_in, prof_out)
        t0 = mark(prof_out, w, lane, 2, t0)
        fs = wp.vec4(0.0, 0.0, 1.0, 1.0)
        if wp.static("factor" not in STUB):
          if wp.static("fac" in _OPQ):
            fs = factor_solve(_opq(lane), _opq(nh))
          else:
            fs = factor_solve(lane, nh)
        x0 = fs[0]
        x1 = fs[1]
        id0 = fs[2]
        id1 = fs[3]
        t0 = mark(prof_out, w, lane, 3, t0)
      else:
        # unchanged zones: the same H, reuse its factor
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
      if wp.static("post" in _SEAL):
        w = _opq(w)
        lane = _opq(lane)
        nefc = _opq(nefc)
        ne = _opq(ne)
        nf = _opq(nf)
        ncw = _opq(ncw)
        nv = _opq(nv)
        nh = _opq(nh)
        niter = _opq(niter)
        first = _opq(first)
        changed = _opq(changed)
        i0 = _opq(i0)
        i1 = _opq(i1)
        tol = _opqf(tol)
        ls_tol = _opqf(ls_tol)
        scale = _opqf(scale)
        improvement = _opqf(improvement)
        alpha = _opqf(alpha)
        id0 = _opqf(id0)
        id1 = _opqf(id1)
        x0 = _opqf(x0)
        x1 = _opqf(x1)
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
      if first == 0:
        if _uni(int(scale * 0.5 * decrement < tol)) != 0:
          break
      first = 0
      _syncwarp()

      t0 = mark(prof_out, w, lane, 4, t0)
      if wp.static("ls" in _OPQ):
        w = _opq(w)
      if wp.static("lsl" in _OPQ):
        lane = _opq(lane)
        nefc = _opq(nefc)
        ne = _opq(ne)
        nf = _opq(nf)
        ncw = _opq(ncw)
      # line search setup: M p, J p, the quadratic terms along p
      matvec(Mg, w, lane, nv, V_P, V_MP)
      if wp.static("rowsjv" not in STUB):
        rows_jv(lane, w, nefc, ncw, V_P, hmeta_in, hmask_in, hJ_in)
      lg1 = float(0.0)
      lg2 = float(0.0)
      for i in range(lane, NV, 32):
        p = sV(0, V_P + i, 0.0)
        lg1 += p * (sV(0, V_MA + i, 0.0) - sV(0, V_QSM + i, 0.0))
        lg2 += 0.5 * p * sV(0, V_MP + i, 0.0)
      rx = rowf()
      rj = rowf()
      rD = rowf()
      for t in range(wp.static(RT)):
        r = lane + 32 * t
        if r < nefc:
          if wp.static(_LSREG):
            rx[t] = sJar(0, r, 0.0)
            rj[t] = sJv(0, r, 0.0)
            rD[t] = ldr(efc_D_in, w, r)
          if r < ne:  # equality rows: always quadratic, part of the Gauss term
            jve = sJv(0, r, 0.0)
            jvD = jve * ldr(efc_D_in, w, r)
            lg1 += jvD * sJar(0, r, 0.0)
            lg2 += 0.5 * jve * jvD
      t0 = mark(prof_out, w, lane, 5, t0)

      # NablaEngine's exact line search: 1-D Newton with bisection fallback on the bracket, stopping when
      # a Newton step kept every row on its piece (then it is the exact minimizer)
      qa1 = _warp_sum(lg1)
      qa2 = _warp_sum(lg2)
      alpha_ls = float(0.0)
      a_lo = float(0.0)
      a_hi = float(1.0e30)
      d0 = float(0.0)
      zprev = int(0)
      newton = int(0)
      for k in range(wp.static(0 if "ls" in STUB else _LS_MAX + 1)):
        fd = float(0.0)
        fdd = float(0.0)
        z = int(0)
        for t in range(wp.static(RT)):
          r = lane + 32 * t
          if r >= ne and r < nefc:
            jv = float(0.0)
            xv = float(0.0)
            dv = float(0.0)
            if wp.static(_LSREG):
              jv = rj[t]
              xv = rx[t]
              dv = rD[t]
            else:
              jv = sJv(0, r, 0.0)
              xv = sJar(0, r, 0.0)
              dv = ldr(efc_D_in, w, r)
            lpc = piece(xv + alpha_ls * jv, dv, ldr(efc_frictionloss_in, w, r), row_kind(r, ne, nf))
            z = z | (int(lpc[0]) << (3 * t))
            fd += lpc[1] * jv
            fdd += lpc[2] * jv * jv
        if _warp_all(int(newton != 0 and z == zprev)) != 0:
          break
        if k == _LS_MAX:
          if lane == 0:
            wp.atomic_or(overflow_io, w, int(types.OverflowType.LS_ITERATIONS))
          break
        lsum = _warp_sum3(wp.vec3(fd, fdd, 0.0))
        fd = lsum[0] + qa1 + 2.0 * qa2 * alpha_ls
        fdd = lsum[1] + 2.0 * qa2
        if k == 0:
          d0 = fd
          if _uni(int(d0 >= 0.0)) != 0:
            break
        if _uni(int(wp.abs(fd) <= 1.0e-7 * wp.abs(d0))) != 0:
          break
        if fd < 0.0:
          a_lo = alpha_ls
        else:
          a_hi = alpha_ls
        nx = alpha_ls - fd / wp.max(fdd, types.MJ_MINVAL)
        newton = int(nx > a_lo and nx < a_hi)
        if newton == 0:
          if a_hi < 1.0e29:
            nx = 0.5 * (a_lo + a_hi)
          else:
            nx = 2.0 * wp.max(alpha_ls, 1.0e-6)
        zprev = z
        alpha_ls = nx
      dc = float(0.0)
      for t in range(wp.static(RT)):
        r = lane + 32 * t
        if r >= ne and r < nefc:
          fl = ldr(efc_frictionloss_in, w, r)
          kr = row_kind(r, ne, nf)
          jv = float(0.0)
          xv = float(0.0)
          dv = float(0.0)
          if wp.static(_LSREG):
            jv = rj[t]
            xv = rx[t]
            dv = rD[t]
          else:
            jv = sJv(0, r, 0.0)
            xv = sJar(0, r, 0.0)
            dv = ldr(efc_D_in, w, r)
          dc += cost(xv + alpha_ls * jv, dv, fl, kr) - cost(xv, dv, fl, kr)
      improvement = -(_warp_sum(dc) + qa1 * alpha_ls + qa2 * alpha_ls * alpha_ls)
      alpha = alpha_ls
      if not (improvement > 0.0):  # (also NaN)
        alpha = 0.0
        improvement = 0.0
      t0 = mark(prof_out, w, lane, 6, t0)
      for i in range(lane, NV, 32):
        sV(1, V_QACC + i, sV(0, V_QACC + i, 0.0) + alpha * sV(0, V_P + i, 0.0))
        sV(1, V_MA + i, sV(0, V_MA + i, 0.0) + alpha * sV(0, V_MP + i, 0.0))
      for t in range(wp.static(RT)):
        r = lane + 32 * t
        if r < nefc:
          if wp.static(_LSREG):
            sJar(1, r, rx[t] + alpha * rj[t])
          else:
            sJar(1, r, sJar(0, r, 0.0) + alpha * sJv(0, r, 0.0))
      _syncwarp()
      t0 = mark(prof_out, w, lane, 7, t0)

    # outputs
    if wp.static("out" in _OPQ):
      w = _opq(w)
    for i in range(lane, NV, 32):
      qacc_out[w, i] = sV(0, V_QACC + i, 0.0)
      efc_Ma_out[w, i] = sV(0, V_MA + i, 0.0)
      qfrc_constraint_out[w, i] = sV(0, V_JTF + i, 0.0)
    for r in range(lane, nefc, 32):
      pc = piece(sJar(0, r, 0.0), ldr(efc_D_in, w, r), ldr(efc_frictionloss_in, w, r), row_kind(r, ne, nf))
      efc_state_out[w, r] = int(pc[0])
      efc_force_out[w, r] = -pc[1]
    if lane == 0:
      solver_niter_out[w] = niter
      if wp.static(PROF):
        prof_out[w, _P_TOTAL] = _clock() - t_start
        prof_out[w, _P_NEFC] = wp.int64(nefc)
        prof_out[w, _P_NITER] = wp.int64(niter)

  return kernel


def supported(m: types.Model, d: types.Data) -> bool:
  from mujoco_warp._src import constraint  # noqa: PLC0415
  from mujoco_warp._src import solver_fused  # noqa: PLC0415

  return _C and solver_fused.hand_supported(m, d) and constraint.hand_mode(m, d) == (True, True) and m.is_sparse


_FALLBACK = {}
_FB_ZERO_KIN = os.environ.get("MJW_FB_ZERO_KIN", "1") == "1"  # experiment: the native kinematics zeroes any_fallback


def fallback_flag(m: types.Model, d: types.Data):
  """The any-fallback flag of solve_c if this step's solve is native (the kinematics kernel zeroes it), else None."""
  if not (_FB_ZERO_KIN and _NATIVE and m.nv <= 40 and supported(m, d)):
    return None
  key = id(d.qacc)
  if key not in _FALLBACK or _FALLBACK[key][0] is not d.qacc:
    _FALLBACK[key] = (d.qacc, wp.zeros(d.nworld, dtype=int, device=d.qacc.device), wp.zeros(2, dtype=int, device=d.qacc.device))
  return _FALLBACK[key][2]


_MG = {}


def _mg(m: types.Model, d: types.Data):
  if not _MGLOBAL:
    return None
  key = id(d.qacc)
  if key not in _MG or _MG[key][0] is not d.qacc:
    _MG[key] = (d.qacc, wp.empty((d.nworld, m.nv * (m.nv + 1) // 2), dtype=float, device=d.qacc.device))
  return _MG[key][1]


def _fb_solve(m: types.Model, d: types.Data, worlds: wp.array, persist: tuple | None = None, max_blocks: int = 0):
  """The worlds the native solve can't take: solve_fused, or past its dofs solver_cb on the generic rows."""
  from mujoco_warp._src import constraint  # noqa: PLC0415
  from mujoco_warp._src import solver_cb  # noqa: PLC0415
  from mujoco_warp._src import solver_ce  # noqa: PLC0415
  from mujoco_warp._src import solver_fused  # noqa: PLC0415

  if constraint.hand_mode(m, d)[1] and not _fb_static_safe(m):  # (lean, rows the records can't take: the
    solver_ce.fill_contact_jac(m, d, worlds)  # fallback reads the record contacts' efc.J, which lean skipped)
  if m.nv <= solver_fused.NV_MAX:
    solver_fused.solve_fused(m, d, worlds=None if persist else worlds, order=False, max_blocks=max_blocks, persist=persist)
    return
  if constraint.hand_mode(m, d)[1] and _fb_static_safe(m):  # (solver_cb reads the record contacts' efc.J)
    solver_ce.fill_contact_jac(m, d, worlds)
  if persist is not None:
    solver_cb.solve(m, d, wlist=persist)
  else:
    solver_cb.solve(m, d, worlds=worlds)


def solve_c(m: types.Model, d: types.Data, prof: wp.array | None = None):
  """Newton solve (see module docstring); the worlds it cannot take go to solver_fused."""
  from mujoco_warp._src import constraint  # noqa: PLC0415
  from mujoco_warp._src import smooth  # noqa: PLC0415
  from mujoco_warp._src import solver_fused  # noqa: PLC0415

  hand = constraint.contact_hand(m, d)
  key = id(d.qacc)
  if key not in _FALLBACK or _FALLBACK[key][0] is not d.qacc:  # (ids of freed arrays are reused)
    _FALLBACK[key] = (d.qacc, wp.zeros(d.nworld, dtype=int, device=d.qacc.device), wp.zeros(2, dtype=int, device=d.qacc.device))
  fallback, any_fallback = _FALLBACK[key][1], _FALLBACK[key][2]
  fb_zeroed = getattr(d, "_fb_zeroed", False)  # (this step's native kinematics zeroed it: fallback_flag)
  if not fb_zeroed:
    any_fallback.zero_()
  d._fb_zeroed = False
  njmax = d.njmax
  nr = min(NR_MAX, (njmax + 31) // 32 * 32)
  hk = hand[3].shape[1] // (3 * constraint.HAND_NCS)
  warmstart = not (m.opt.disableflags & types.DisableBit.WARMSTART)
  # heaviest worlds first when they take several waves (solver_fused._order)
  waves = d.nworld / max(1, 8 * d.qacc.device.sm_count)
  pre_o = getattr(d, "_pre_order", None)
  d._pre_order = None
  stale = _ORDER and waves > _ORDER_WAVES and _ORDER_STALE and d.nefc.device.is_cuda and _NATIVE and m.nv <= 40

  def _world_order():
    if stale:  # (the order from the previous substep's rows and iterations, computed off the critical path below)
      key3 = (id(d.qacc), "ord")
      if key3 not in _FALLBACK or _FALLBACK[key3][0] is not d.qacc:
        buf = wp.empty(d.nworld, dtype=int, device=d.qacc.device)
        wp.launch(_iota, dim=d.nworld, outputs=[buf])
        _FALLBACK[key3] = (d.qacc, buf)
      return _FALLBACK[key3][1]
    if pre_o is not None:  # (computed next to the contact rows: join it)
      wp.get_stream(d.qacc.device).wait_stream(pre_o[1])
      return pre_o[0]
    if _ORDER and waves > _ORDER_WAVES:
      return solver_fused._order(d, m)
    return None

  native = _NATIVE and m.nv <= solver_fused.HAND_NV_MAX
  if m.nv > solver_fused.NV_MAX:  # (the fallback is solver_cb: its tables before any conditional body runs it)
    from mujoco_warp._src import solver_cb  # noqa: PLC0415

    solver_cb.prepare(m, d)
  order = None if native else _world_order()  # (native: after the fallback chain is launched, which it overlaps)
  if native:  # (the factorization's tail block in registers; 6-bit dofs in the row map)
    from mujoco_warp._src import solver_cn  # noqa: PLC0415

    # worlds with more rows than the native solve holds: solved concurrently on a side stream (the native solve
    # skips them) instead of after it under a conditional node (a full barrier)
    # FBSIDE: the worlds the native solve can't take, known before it (more rows than NR or slots), solved on a
    # side stream by grid-stride launches that cost little when there are none: no conditional node (a full barrier)
    # (rows from put_data or the generic contact rows: the native solve may flag any world)
    fbside = _FBSIDE and _fb_static_safe(m) and getattr(d, "_rows_native", False)
    pre = (_FBPRE and nr < njmax) or fbside
    side = None
    ev_fb = []
    order = None
    if pre:
      from mujoco_warp._src import smooth  # noqa: PLC0415

      key2 = (id(d.qacc), "pre")
      if key2 not in _FALLBACK or _FALLBACK[key2][0] is not d.qacc:
        _FALLBACK[key2] = (d.qacc, wp.zeros(d.nworld, dtype=int, device=d.qacc.device))
      prefb = _FALLBACK[key2][1]
      leanrec_pre = bool(getattr(d, "_leanrec", False))
      main = wp.get_stream(d.qacc.device)
      side = smooth._side_stream(d.qacc.device, 3)
      if fbside and _FB_LIST:  # (a compact list: the persistent fallback kernels exit at once when it is empty)
        key4 = (id(d.qacc), "fbl")
        if key4 not in _FALLBACK or _FALLBACK[key4][0] is not d.qacc:
          _FALLBACK[key4] = (d.qacc, wp.empty(d.nworld, dtype=int, device=d.qacc.device))
        lst = _FALLBACK[key4][1]
        cnt = any_fallback[1:2]  # (the list count next to the flag: zeroed with it)
        nb = min(_FB_NB, d.nworld) if _FB_NB > 0 else 2 * d.qacc.device.sm_count

        def _fallback_chain():  # (on the side stream from here; the marks are done)
          side.wait_stream(main)
          with wp.ScopedStream(side):
            if leanrec_pre:
              from mujoco_warp._src import contact_cn  # noqa: PLC0415

              contact_cn.fallback_rows_list(m, d, lst, cnt, nb)
            # the native solve starts after this point: the fallback's few blocks are dispatched first instead of
            # after the native solve's last wave (where its worlds would be the critical path)
            if _FB_FIRST:
              ev_fb.append(side.record_event())
            _fb_solve(m, d, worlds=prefb, persist=(lst, cnt, nb))

        marks = (nr, hand[0], constraint.hand_slots(d), prefb, lst, cnt)
        mb_order = not stale and pre_o is None and _ORDER and waves > _ORDER_WAVES and solver_fused.order_mb_fb_ok(d, m)
        if not fb_zeroed:
          cnt.zero_()
        if mb_order:  # (the marks in the order's first kernel, the chain next to its second)
          order = solver_fused._order(d, m, fb=marks, mid=_fallback_chain if _FB_MID else None)
          if not _FB_MID:
            _fallback_chain()
        else:
          side.wait_stream(main)
          with wp.ScopedStream(side):
            wp.launch(_fb_mark, dim=d.nworld, inputs=[d.nefc, nr, hand[0], marks[2]], outputs=[prefb, lst, cnt])
          _fallback_chain()
          order = _world_order()
      else:
        side.wait_stream(main)
        with wp.ScopedStream(side):
          wp.launch(_fb_mark, dim=d.nworld, inputs=[d.nefc, nr, hand[0], constraint.hand_slots(d)], outputs=[prefb, None, None])
          mb = 2 * d.qacc.device.sm_count if (fbside and _FB_MB) else 0
          if leanrec_pre:
            from mujoco_warp._src import contact_cn  # noqa: PLC0415

            contact_cn.fallback_rows(m, d, prefb, max_blocks=mb)
          _fb_solve(m, d, worlds=prefb, max_blocks=mb)
        order = _world_order()
    else:
      order = _world_order()
    for ev in ev_fb:
      wp.get_stream(d.qacc.device).wait_event(ev)
    solver_cn.launch(
      m,
      d,
      nr,
      hk,
      constraint.HAND_NCS,
      warmstart,
      not smooth.skip_qacc_smooth(m, d),
      hand,
      constraint.hand_slots(d),
      fallback,
      any_fallback,
      order,
      prof,
      pre,
    )
    warm = bool(getattr(d, "_warm_done", False))
    leanrec = bool(getattr(d, "_leanrec", False))  # (contact_cn left record rows' fields to the fallback worlds)
    d._leanrec = False

    def _fallback():
      if leanrec:
        from mujoco_warp._src import contact_cn  # noqa: PLC0415

        contact_cn.fallback_rows(m, d, fallback)
      _fb_solve(m, d, worlds=fallback)
      if warm:  # (the native solve wrote every world's warmstart: the fallback worlds' qacc changed)
        wp.copy(d.qacc_warmstart, d.qacc)

    if side is not None:  # (joined before the conditional: a capture cannot pause with unjoined work)
      wp.get_stream(d.qacc.device).wait_stream(side)
      if warm:  # (the native solve wrote every world's warmstart: the side worlds' qacc changed)
        wp.copy(d.qacc_warmstart, d.qacc)
    if not fbside and os.environ.get("MJW_C_NOCOND") != "1":  # (NOCOND: probe, unsafe with fallback worlds)
      wp.capture_if(any_fallback[0:1], on_true=_fallback)
    if stale:  # (the next substep's order on a side stream, after the conditional (a capture cannot pause with unjoined work), joined at the step's end: forward._advance)
      from mujoco_warp._src import smooth  # noqa: PLC0415

      main = wp.get_stream(d.qacc.device)
      side_o = smooth._side_stream(d.qacc.device, 4)
      side_o.wait_stream(main)
      with wp.ScopedStream(side_o):
        nxt = solver_fused._order(d, m)
        wp.copy(order, nxt)
      d._side_order = side_o
    return
  kernel = _solve_c(m.nv, njmax, nr, hk, constraint.HAND_NCS, warmstart, not smooth.skip_qacc_smooth(m, d), prof is not None)
  wp.launch_tiled(
    kernel,
    dim=d.nworld,
    inputs=[
      m.opt.tolerance,
      m.opt.ls_tolerance,
      m.opt.iterations,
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
      constraint.hand_slots(d),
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
      fallback,
      any_fallback,
      prof,
      order,
      d.overflow,
    ],
    block_dim=32,
  )
  # the worlds it could not take (a conditional graph node: no launch when there are none)
  # (no world ordering there: a conditional body cannot allocate)
  wp.capture_if(any_fallback[0:1], on_true=lambda: solver_fused.solve_fused(m, d, worlds=fallback, order=False))
