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
and there is one launch per solve.

Placement: the factor's columns, the search direction and J' f live in shared memory (cross-lane
store-load chains); the factor rows < 32 are register windows during the factorization, and the
factor diagonal and the triangular-solve vectors live in registers (lane l owns dofs l and l + 32);
M, J and the per-row arrays stay in global memory (read-mostly). After the first factorization,
rows entering / leaving the quadratic set are rank-1 updates / downdates of the factor.

Limits: Newton with pyramidal cones (equality, friction loss, limit and contact rows), nv <= 64, at
most 64 nonzeros per Jacobian row. The line search is exact (safeguarded 1-D Newton on the piecewise
quadratic), not MuJoCo's.
"""

import warp as wp

from mujoco_warp._src import math as smath
from mujoco_warp._src import smooth
from mujoco_warp._src import types
from mujoco_warp._src.warp_util import cache_kernel

_QUADRATIC = int(types.ConstraintState.QUADRATIC.value)
_SATISFIED = int(types.ConstraintState.SATISFIED.value)
_LINEARNEG = int(types.ConstraintState.LINEARNEG.value)
_LINEARPOS = int(types.ConstraintState.LINEARPOS.value)
_LS_MAX = 50
NV_MAX = 40  # the factor's tail rows past 32 are replicated on all lanes: O((nv - 32)^2) registers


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


@wp.func_native("return __any_sync(0xffffffffu, p);")
def _warp_any(p: int) -> int: ...


@wp.func_native("return __shfl_sync(0xffffffffu, x, src);")
def _shfl_f(x: float, src: int) -> float: ...


@wp.func_native("return __shfl_sync(0xffffffffu, x, src);")
def _shfl_i(x: int, src: int) -> int: ...


@wp.func
def _warp_sum3(v: wp.vec3) -> wp.vec3:
  return wp.vec3(_warp_sum(v[0]), _warp_sum(v[1]), _warp_sum(v[2]))


@wp.func_native("return __ballot_sync(0xffffffffu, p);")
def _ballot(p: int) -> wp.uint32: ...


@wp.func_native("return __popc(x & ((1u << lane) - 1u));")
def _rank_below(x: wp.uint32, lane: int) -> int: ...


@wp.func_native("return __popc(x);")
def _popc(x: wp.uint32) -> int: ...


@wp.func_native("__syncwarp();")
def _syncwarp(): ...


@wp.func_native("return clock64();")
def _clock() -> wp.int64: ...


PHASES = ["init", "constraint+grad", "assembly", "factor", "trisolve", "ls setup", "ls loop", "update"]
_P_FACTORS = 8  # prof column: factorizations
_P_TOTAL = 9  # prof column: cycles of the world
_P_NEFC = 10
_P_NITER = 11
NPROF = 12


@cache_kernel
def _solve_fused(nv: int, njmax: int, sparse: bool, warmstart: bool, run_qacc_smooth: bool, prof: bool, ls_mujoco: bool):
  NV = nv
  LS_MUJOCO = ls_mujoco
  from mujoco_warp._src import solver as S  # noqa: PLC0415 (solver imports this module)

  ev_zero = S._compute_efc_eval_pt_alpha_zero_pyramidal
  ev_one = S._compute_efc_eval_pt_pyramidal
  ev_three = S._compute_efc_eval_pt_3alphas_pyramidal
  ev_quad = S._eval_pt
  ev_quad3 = S._eval_pt_3alphas
  in_bracket = S._in_bracket
  NOISE_EPS = S._ALPHA_NOISE_EPS
  SPARSE = sparse
  PROF = prof
  RT = (njmax + 31) // 32  # row slots per lane: row lane + 32 t
  NTRI = NV * (NV + 1) // 2
  # row stride of the shared factor: odd, so a column read across lanes is free of bank conflicts
  LD = NV if NV % 2 else NV + 1
  NH = min(NV, 32)  # rows in register windows
  NT = NV - NH  # tail rows (nv > 32), column-distributed in registers
  HV = (NT + 1 + 3) // 4  # float4 loads of the broadcast header (tail entries and y_k)
  HS = 4 * HV
  vecw = wp.types.vector(length=NH, dtype=float)
  vect = wp.types.vector(length=max(NT, 1), dtype=float)
  vectb = wp.types.vector(length=max(NT * (NT + 1) // 2, 1), dtype=float)
  vect1 = wp.types.vector(length=NT + 1, dtype=float)
  rowf = wp.types.vector(length=RT, dtype=float)
  rowi = wp.types.vector(length=RT, dtype=int)
  # assembly: 4 x 4 tiles of the lower triangle, at most two per lane (tile lane + 32 b)
  NB = (NV + 3) // 4
  NVP = 4 * NB  # staged row stride
  NTILE = NB * (NB + 1) // 2
  TPL = (NTILE + 31) // 32
  vece = wp.types.vector(length=16 * TPL, dtype=float)
  # dof vectors in one shared buffer
  V_QACC, V_MA, V_QSM, V_GRAD, V_P, V_MP, V_JTF = (k * NV for k in range(7))

  # Shared buffers (one world per block). op 0 reads, 1 writes, 2 adds atomically.
  # the factor; during the assembly also the staging of up to 32 rows of stride NVP
  @wp.func_native(
    f"__shared__ float buf[{max(NV * LD, 32 * NVP)}]; if (op == 1) buf[i] = v; "
    "else if (op == 2) atomicAdd(&buf[i], v); return buf[i];"
  )
  def sL(op: int, i: int, v: float) -> float: ...

  @wp.func_native("__shared__ float buf[64]; if (op == 1) buf[i] = v; return buf[i];")
  def sb(op: int, i: int, v: float) -> float: ...

  # Cholesky broadcast buffer, two halves of HS + 32: [0, NT) the tail rows' L[NH + t][k], NT y_k,
  # HS + (j - k - 1) L[j][k]. op 1 writes v[0] at i, 0 reads 4 at i (16-byte aligned).
  sbx_src = (
    f"__shared__ __align__(16) float buf[{2 * (HS + 32)}];\n"
    "if (op == 1) { buf[i] = v[0]; return v; }\n"
    "float4 c = *reinterpret_cast<const float4*>(&buf[i]);\n"
    "return wp::vec4(c.x, c.y, c.z, c.w);"
  )

  # MuJoCo line search rows (jaref, jv, D, frictionloss at k * NJ + r), read in rolled loops
  NJ = njmax

  @wp.func_native(f"__shared__ float buf[{4 * NJ if ls_mujoco else 4}]; if (op == 1) buf[i] = v; return buf[i];")
  def sR(op: int, i: int, v: float) -> float: ...

  @wp.func_native(sbx_src)
  def sbx(op: int, i: int, v: wp.vec4) -> wp.vec4: ...

  @wp.func_native(f"__shared__ float buf[{NTRI}]; if (op == 1) buf[i] = v; return buf[i];")
  def sM(op: int, i: int, v: float) -> float: ...

  @wp.func_native(
    f"__shared__ float buf[{7 * NV}]; if (op == 1) buf[i] = v; else if (op == 2) atomicAdd(&buf[i], v); return buf[i];"
  )
  def sV(op: int, i: int, v: float) -> float: ...

  @wp.func
  def tri(i: int, j: int) -> int:
    a = wp.max(i, j)
    return a * (a + 1) // 2 + wp.min(i, j)

  @wp.func
  def row_col(rowadr: int, colind: wp.array3d[int], w: int, k: int) -> int:
    if wp.static(SPARSE):
      return colind[w, 0, rowadr + k]
    return k

  @wp.func
  def row_val(rowadr: int, J: wp.array3d[float], w: int, r: int, k: int) -> float:
    if wp.static(SPARSE):
      return J[w, 0, rowadr + k]
    return J[w, r, k]

  @wp.func
  def row_dot(rowadr: int, nnz: int, colind: wp.array3d[int], J: wp.array3d[float], w: int, r: int, off: int) -> float:
    """J_r . v for the shared dof vector at offset off."""
    s = float(0.0)
    for k in range(nnz):
      s += row_val(rowadr, J, w, r, k) * sV(0, off + row_col(rowadr, colind, w, k), 0.0)
    return s

  @wp.func
  def row_piece(x: float, D: float, f: float, kind: int) -> wp.vec4:
    """(state, cost, cost', cost'') of a row at x = J qacc - aref; kind 0 eq, 1 friction, 2 ineq."""
    if kind == 0:
      return wp.vec4(float(_QUADRATIC), 0.5 * D * x * x, D * x, D)
    if kind == 1:
      rf = f / wp.max(D, types.MJ_MINVAL)
      if x <= -rf:
        return wp.vec4(float(_LINEARNEG), f * (-0.5 * rf - x), -f, 0.0)
      if x >= rf:
        return wp.vec4(float(_LINEARPOS), f * (-0.5 * rf + x), f, 0.0)
      return wp.vec4(float(_QUADRATIC), 0.5 * D * x * x, D * x, D)
    if x < 0.0:
      return wp.vec4(float(_QUADRATIC), 0.5 * D * x * x, D * x, D)
    return wp.vec4(float(_SATISFIED), 0.0, 0.0, 0.0)

  @wp.func
  def mark(prof_out: wp.array2d[wp.int64], w: int, lane: int, phase: int, t0: wp.int64) -> wp.int64:
    if wp.static(PROF):
      _syncwarp()
      t = _clock()
      if lane == 0:
        prof_out[w, phase] = prof_out[w, phase] + (t - t0)
      return t
    return t0

  @wp.kernel(
    module="unique", enable_backward=False, module_options={"fast_math": True, "max_unroll": 64, "lineinfo": _LINEINFO}
  )
  def kernel(
    # Model:
    opt_tolerance: wp.array[float],
    opt_ls_tolerance: wp.array[float],
    opt_iterations: int,
    opt_ls_iterations: int,
    M_elemid: wp.array2d[int],
    tri_ij: wp.array[int],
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
  ):
    w, lane = wp.tid()
    if order_in:
      w = order_in[w]
    t_start = _clock()
    t0 = t_start
    nefc = wp.min(nefc_in[w], njmax)
    ne = ne_in[w]
    nf = nf_in[w]
    tol = opt_tolerance[w % opt_tolerance.shape[0]]
    ls_tol = opt_ls_tolerance[w % opt_ls_tolerance.shape[0]]
    i0 = lane
    i1 = lane + 32

    # packed M in shared memory, and the inverse trace that scales the termination tests
    for _dbl_init in range(wp.static(DBL_INIT)):
      tr = float(0.0)
      for e in range(lane, NTRI, 32):
        i = int((wp.sqrt(float(8 * e + 1)) - 1.0) * 0.5)
        j = e - i * (i + 1) // 2
        adr = M_elemid[i, j]
        v = float(0.0)
        if adr >= 0:
          v = M_in[w, adr]
        sM(1, e, v)
        if i == j:
          tr += v
      scale = 1.0 / wp.max(types.MJ_MINVAL, _warp_sum(tr))

      for i in range(lane, NV, 32):
        q = qacc_warmstart_in[w, i]
        if wp.static(run_qacc_smooth):
          use_smooth = nefc == 0
          if wp.static(not warmstart):
            use_smooth = True
          if use_smooth:
            q = qacc_smooth_in[w, i]
        sV(1, V_QACC + i, q)
        sV(1, V_QSM + i, qfrc_smooth_in[w, i])
      _syncwarp()
      for i in range(lane, NV, 32):
        s = float(0.0)
        for j in range(NV):
          s += sM(0, tri(i, j), 0.0) * sV(0, V_QACC + j, 0.0)
        sV(1, V_MA + i, s)

      # the lane's rows stay in registers for the whole solve
      rx = rowf()  # J qacc - aref
      rj = rowf()  # J search
      rD = rowf()
      rF = rowf()  # frictionloss (friction rows)
      rk = rowi()  # kind: 0 eq, 1 friction, 2 ineq; -1 past nefc
      rs = rowi()  # state
      rdel = rowi()  # +1 entered / -1 left the quadratic set at the last state update
      rn = rowi()  # nonzeros
      ra = rowi()  # address of the row's nonzeros
      for t in range(wp.static(RT)):
        r = lane + 32 * t
        rk[t] = -1
        if r < nefc:
          kind = int(2)
          if r < ne:
            kind = 0
          elif r < ne + nf:
            kind = 1
          rk[t] = kind
          rD[t] = efc_D_in[w, r]
          if kind == 1:
            rF[t] = efc_frictionloss_in[w, r]
          if wp.static(SPARSE):
            rn[t] = efc_J_rownnz_in[w, r]
            ra[t] = efc_J_rowadr_in[w, r]
          else:
            rn[t] = NV
          rx[t] = row_dot(ra[t], rn[t], efc_J_colind_in, efc_J_in, w, r, V_QACC) - efc_aref_in[w, r]
          rs[t] = -1
          if wp.static(LS_MUJOCO):
            sR(1, 2 * NJ + r, rD[t])
            sR(1, 3 * NJ + r, rF[t])
      _syncwarp()

    t0 = mark(prof_out, w, lane, 0, t0)
    niter = int(0)
    first = int(1)
    # factor diagonal reciprocals on the owner lanes (dof k on lane k % 32)
    id0 = float(1.0)
    id1 = float(1.0)
    improvement = float(0.0)
    alpha = float(1.0)
    acc = vece()
    for it in range(opt_iterations + 1):
      # forces and states at the current point, J' f, and whether the quadratic set changed
      for i in range(lane, NV, 32):
        sV(1, V_JTF + i, 0.0)
      _syncwarp()
      chg = int(0)
      for t in range(wp.static(RT)):
        rdel[t] = 0
        if rk[t] >= 0:
          r = lane + 32 * t
          pc = row_piece(rx[t], rD[t], rF[t], rk[t])
          state = int(pc[0])
          if state == _QUADRATIC and rs[t] != _QUADRATIC:
            rdel[t] = 1
            chg = 1
          elif state != _QUADRATIC and rs[t] == _QUADRATIC:
            rdel[t] = -1
            chg = 1
          rs[t] = state
          force = -pc[2]
          if force != 0.0:
            # staggered start: rows share leading columns (e.g. a floating base)
            nnz = rn[t]
            k = lane % wp.max(nnz, 1)
            for kq in range(nnz):
              sV(2, V_JTF + row_col(ra[t], efc_J_colind_in, w, k), row_val(ra[t], efc_J_in, w, r, k) * force)
              k += 1
              if k == nnz:
                k = 0
      changed = _warp_any(chg)
      if wp.static(DBL_JTF > 1):  # ablation: the J' f scatter once more (same result)
        _syncwarp()
        for i in range(lane, NV, 32):
          sV(1, V_JTF + i, 0.0)
        _syncwarp()
        for t in range(wp.static(RT)):
          if rk[t] >= 0:
            pc = row_piece(rx[t], rD[t], rF[t], rk[t])
            force = -pc[2]
            if force != 0.0:
              nnz = rn[t]
              k = lane % wp.max(nnz, 1)
              for kq in range(nnz):
                sV(2, V_JTF + row_col(ra[t], efc_J_colind_in, w, k), row_val(ra[t], efc_J_in, w, lane + 32 * t, k) * force)
                k += 1
                if k == nnz:
                  k = 0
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
        if alpha == 0.0:
          break
        if improvement > 0.0 and scale * improvement < tol:
          break
        if scale * wp.sqrt(grad_dot) < tol:
          break
        if niter >= opt_iterations:
          break

      t0 = mark(prof_out, w, lane, 1, t0)
      x0 = float(0.0)
      x1 = float(0.0)
      if changed != 0 or first != 0:
        if wp.static(PROF):
          if lane == 0:
            prof_out[w, _P_FACTORS] = prof_out[w, _P_FACTORS] + wp.int64(1)
        # H = M + C, C = sum over quadratic rows of D J_r' J_r kept in registers across iterations
        # (lane l owns the lower-triangle entries l + 32 k) and updated with the rows that entered
        # or left the quadratic set: per row slot, those rows are packed into the (free) factor
        # buffer as dense rows scaled by sqrt(D), their signs in sb, then read by all lanes.
        for t in range(wp.static(RT)):
          if 32 * t < nefc:
            mask = _ballot(rdel[t])
            nq = _popc(mask)
            if nq > 0:
              for e in range(lane, nq * NVP, 32):
                sL(1, e, 0.0)
              _syncwarp()
              if rdel[t] != 0:
                slot = _rank_below(mask, lane)
                sb(1, slot, float(rdel[t]))
                base = slot * NVP
                sD = wp.sqrt(rD[t])
                for k in range(rn[t]):
                  sL(1, base + row_col(ra[t], efc_J_colind_in, w, k), sD * row_val(ra[t], efc_J_in, w, lane + 32 * t, k))
              _syncwarp()
              for b in range(wp.static(TPL)):
                tile = lane + 32 * b
                if tile < NTILE:
                  ti = int((wp.sqrt(float(8 * tile + 1)) - 1.0) * 0.5)
                  oi = 4 * ti
                  oj = 4 * (tile - ti * (ti + 1) // 2)
                  for qr in range(nq):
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
              _syncwarp()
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
                  sL(1, i * LD + j, sM(0, i * (i + 1) // 2 + j, 0.0) + acc[16 * b + 4 * ii + jj])
        _syncwarp()

        t0 = mark(prof_out, w, lane, 2, t0)
        # Cholesky with the forward substitution L y = grad fused in. Lane r keeps row r < NH in
        # a register window (win[m] = A[r][k + m] at step k, shifted so indices stay static). Step
        # k broadcasts column k of L and y_k through a double-buffered shared buffer read as float4:
        # [0, 4) the tail rows' L[NH + t][k] and y_k, 4 + (j - k - 1) L[j][k] for k < j < NH.
        # Column k of L goes to row k of the shared factor buffer.
        for _dbl_factor in range(wp.static(DBL_FACTOR)):
          win = vecw()
          for m in range(wp.static(NH)):
            if m <= lane and lane < NH:
              win[m] = sL(0, lane * LD + m, 0.0)
          # tail rows: lane j keeps T[tt] = A[NH + tt][j]; the tail block and its y are on all lanes
          T = vect()
          TB = vectb()
          bt = vect()
          for tt in range(wp.static(NT)):
            if lane < NH:
              T[tt] = sL(0, (NH + tt) * LD + lane, 0.0)
            bt[tt] = sV(0, V_GRAD + NH + tt, 0.0)
            for tu in range(wp.static(NT)):
              if wp.static(tu <= tt):
                TB[wp.static(tt * (tt + 1) // 2 + tu)] = sL(0, (NH + tt) * LD + NH + tu, 0.0)
          y = float(0.0)
          if lane < NH:
            y = sV(0, V_GRAD + lane, 0.0)
          _syncwarp()
          dn = win[0]  # lane k's pivot at step k
          for k in range(wp.min(NV, NH)):
            bo = (k & 1) * (HS + 32)
            dkk = wp.max(_shfl_f(dn, k), types.MJ_MINVAL)
            inv = 1.0 / wp.sqrt(dkk)
            l = float(0.0)
            if lane > k and lane < NH:
              l = win[0] * inv
              sL(1, k * LD + lane, l)
              sbx(1, bo + HS + lane - k - 1, wp.vec4(l, 0.0, 0.0, 0.0))
            if lane == k:
              id0 = inv
              y = y * inv
              sbx(1, bo + NT, wp.vec4(y, 0.0, 0.0, 0.0))
              for tt in range(wp.static(NT)):
                lt = T[tt] * inv
                T[tt] = lt
                sL(1, k * LD + NH + tt, lt)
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
          # the tail block (factor, forward and backward), replicated on every lane; lane 0 stores it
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
                  sL(1, (NH + tt) * LD + NH + tv_, lv)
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
          for kk in range(wp.static(NH)):
            kb = wp.static(NH - 1) - kk
            xk = _shfl_f(y * id0, kb)
            if lane == kb:
              y = xk
            elif lane < kb:
              y = y - sL(0, lane * LD + kb, 0.0) * xk
          if lane < NH:
            x0 = y
          for tt in range(wp.static(NT)):
            if lane == tt:
              x1 = xt[tt]
          _syncwarp()
        t0 = mark(prof_out, w, lane, 3, t0)
      else:
        if i0 < NV:
          x0 = sV(0, V_GRAD + i0, 0.0)
        if i1 < NV:
          x1 = sV(0, V_GRAD + i1, 0.0)
        for k in range(wp.static(NV)):
          xk = float(0.0)
          if k < 32:
            xk = _shfl_f(x0 * id0, k)
          else:
            xk = _shfl_f(x1 * id1, k - 32)
          if i0 > k and i0 < NV:
            x0 -= sL(0, k * LD + i0, 0.0) * xk
          if i1 > k and i1 < NV:
            x1 -= sL(0, k * LD + i1, 0.0) * xk
          if i0 == k:
            x0 = xk
          if i1 == k:
            x1 = xk
        for kk in range(wp.static(NV)):
          kb = NV - 1 - kk
          xk = float(0.0)
          if kb < 32:
            xk = _shfl_f(x0 * id0, kb)
          else:
            xk = _shfl_f(x1 * id1, kb - 32)
          if i0 < kb:
            x0 -= sL(0, i0 * LD + kb, 0.0) * xk
          if i1 < kb:
            x1 -= sL(0, i1 * LD + kb, 0.0) * xk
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
        if scale * 0.5 * decrement < tol:
          break
      first = 0
      _syncwarp()

      t0 = mark(prof_out, w, lane, 4, t0)
      # exact line search along p: Mp, Jp, then the 1-D piecewise quadratic
      for _dbl_jv in range(wp.static(DBL_JV)):
        g1 = float(0.0)
        g2 = float(0.0)
        for i in range(lane, NV, 32):
          mp = float(0.0)
          for j in range(NV):
            mp += sM(0, tri(i, j), 0.0) * sV(0, V_P + j, 0.0)
          sV(1, V_MP + i, mp)
          p = sV(0, V_P + i, 0.0)
          g1 += p * (sV(0, V_MA + i, 0.0) - sV(0, V_QSM + i, 0.0))
          g2 += p * mp
        g1 = _warp_sum(g1)
        g2 = _warp_sum(g2)
        for t in range(wp.static(RT)):
          if rk[t] >= 0:
            rj[t] = row_dot(ra[t], rn[t], efc_J_colind_in, efc_J_in, w, lane + 32 * t, V_P)
        gtol = wp.max(tol * ls_tol * snorm / scale, 1.0e-6)

      t0 = mark(prof_out, w, lane, 5, t0)
      for _dbl_ls in range(wp.static(DBL_LS)):
        alpha_ls = float(0.0)
        impr_ls = float(0.0)
        if wp.static(LS_MUJOCO):
          # MuJoCo Warp's line search (_linesearch_iterative_kernel, pyramidal cones), with the block
          # reductions as warp sums over the lanes' rows
          fl_w = efc_frictionloss_in[w]
          lg1 = float(0.0)
          lg2 = float(0.0)
          for i in range(lane, NV, 32):
            p = sV(0, V_P + i, 0.0)
            lg1 += p * (sV(0, V_MA + i, 0.0) - sV(0, V_QSM + i, 0.0))
            lg2 += 0.5 * p * sV(0, V_MP + i, 0.0)
          lp0 = wp.vec3(0.0)
          for t in range(wp.static(RT)):
            if rk[t] == 0:
              jvD = rj[t] * rD[t]
              lg1 += jvD * rx[t]
              lg2 += 0.5 * rj[t] * jvD
            elif rk[t] > 0:
              sR(1, lane + 32 * t, rx[t])
              sR(1, NJ + lane + 32 * t, rj[t])
          _syncwarp()
          for r in range(ne + lane, nefc, 32):
            lp0 += ev_zero(r, ne, nf, sR(0, 2 * NJ + r, 0.0), fl_w, sR(0, r, 0.0), sR(0, NJ + r, 0.0))
          qg = wp.vec3(0.0, _warp_sum(lg1), _warp_sum(lg2))
          p0s = _warp_sum3(lp0)
          p0 = wp.vec3(qg[0], qg[1], 2.0 * qg[2]) + p0s
          p0_delta = wp.vec3(0.0, p0[1], p0[2])
          q1_abs = wp.sqrt(2.0 * wp.max(p0s[0], 0.0) * wp.max(p0s[2], 0.0)) + wp.abs(qg[1])
          gtol_accept = wp.max(gtol, NOISE_EPS * q1_abs)
          ls_converged = wp.abs(p0[1]) < NOISE_EPS * q1_abs
          lo_alpha_in = -smath.safe_div(p0[1], p0[2])
          lo_in = wp.vec3(0.0)
          if not ls_converged:
            l1 = wp.vec3(0.0)
            for r in range(ne + lane, nefc, 32):
              l1 += ev_one(r, lo_alpha_in, ne, nf, sR(0, 2 * NJ + r, 0.0), fl_w, sR(0, r, 0.0), sR(0, NJ + r, 0.0))
            lo_in = ev_quad(qg, lo_alpha_in) + _warp_sum3(l1)
            if wp.abs(lo_in[1]) < gtol_accept and lo_in[0] < 0.0:
              ls_converged = True
              alpha_ls = lo_alpha_in
              impr_ls = -lo_in[0]
          if not ls_converged:
            lo_less = lo_in[1] < p0[1]
            blo = wp.where(lo_less, lo_in, p0_delta)
            blo_alpha = wp.where(lo_less, lo_alpha_in, 0.0)
            bhi = wp.where(lo_less, p0_delta, lo_in)
            bhi_alpha = wp.where(lo_less, 0.0, lo_alpha_in)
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
                  sR(0, 2 * NJ + r, 0.0),
                  fl_w,
                  sR(0, r, 0.0),
                  sR(0, NJ + r, 0.0),
                )
                a_lo += r_lo
                a_hi += r_hi
                a_mid += r_mid
              g_lo, g_hi, g_mid = ev_quad3(qg, lo_next_alpha, hi_next_alpha, mid_alpha)
              lo_next = g_lo + _warp_sum3(a_lo)
              hi_next = g_hi + _warp_sum3(a_hi)
              mid = g_mid + _warp_sum3(a_mid)
              conv_lo = wp.abs(lo_next[1]) < gtol_accept and lo_next[0] < 0.0
              conv_hi = wp.abs(hi_next[1]) < gtol_accept and hi_next[0] < 0.0
              conv_mid = wp.abs(mid[1]) < gtol_accept and mid[0] < 0.0
              converged = conv_lo or conv_hi or conv_mid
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
              if ls_done:
                break
        else:
          a = float(0.0)
          f0 = float(0.0)
          fa = float(0.0)
          lo = float(0.0)
          hi = float(1.0e30)
          for ls in range(_LS_MAX + 1):
            cost = a * g1 + 0.5 * a * a * g2
            d1 = g1 + a * g2
            d2 = g2
            cs = float(0.0)
            ds = float(0.0)
            hs = float(0.0)
            for t in range(wp.static(RT)):
              if rk[t] >= 0:
                jvr = rj[t]
                pc = row_piece(rx[t] + a * jvr, rD[t], rF[t], rk[t])
                cs += pc[1]
                ds += pc[2] * jvr
                hs += pc[3] * jvr * jvr
            cost += _warp_sum(cs)
            d1 += _warp_sum(ds)
            d2 += _warp_sum(hs)
            if ls == 0:
              f0 = cost
            fa = cost
            if wp.abs(d1) < gtol or ls == _LS_MAX:
              break
            if d1 < 0.0:
              lo = a
            else:
              hi = a
            anew = a - d1 / wp.max(d2, types.MJ_MINVAL)
            if anew <= lo or anew >= hi:
              if hi < 1.0e30:
                anew = 0.5 * (lo + hi)
              else:
                anew = 2.0 * wp.max(a, 1.0)
            if anew == a:
              break
            a = anew
          alpha_ls = a
          impr_ls = f0 - fa

      t0 = mark(prof_out, w, lane, 6, t0)
      improvement = impr_ls
      alpha = alpha_ls
      if improvement <= 0.0:
        alpha = 0.0
        improvement = 0.0
      for i in range(lane, NV, 32):
        sV(1, V_QACC + i, sV(0, V_QACC + i, 0.0) + alpha * sV(0, V_P + i, 0.0))
        sV(1, V_MA + i, sV(0, V_MA + i, 0.0) + alpha * sV(0, V_MP + i, 0.0))
      for t in range(wp.static(RT)):
        rx[t] = rx[t] + alpha * rj[t]
      _syncwarp()
      t0 = mark(prof_out, w, lane, 7, t0)

    # outputs
    for i in range(lane, NV, 32):
      qacc_out[w, i] = sV(0, V_QACC + i, 0.0)
      efc_Ma_out[w, i] = sV(0, V_MA + i, 0.0)
      qfrc_constraint_out[w, i] = sV(0, V_JTF + i, 0.0)
    for t in range(wp.static(RT)):
      if rk[t] >= 0:
        r = lane + 32 * t
        pc = row_piece(rx[t], rD[t], rF[t], rk[t])
        efc_state_out[w, r] = int(pc[0])
        efc_force_out[w, r] = -pc[2]
    if lane == 0:
      solver_niter_out[w] = niter
      if wp.static(PROF):
        prof_out[w, _P_TOTAL] = _clock() - t_start
        prof_out[w, _P_NEFC] = wp.int64(nefc)
        prof_out[w, _P_NITER] = wp.int64(niter)

  return kernel


_ORDER = __import__("os").environ.get("MJW_FUSED_ORDER", "1") == "1"
_LINEINFO = __import__("os").environ.get("MJW_FUSED_LINEINFO") == "1"
# ablation: phases run twice (same results) to measure their in-kernel wall cost
_DBL = set(__import__("os").environ.get("MJW_FUSED_DOUBLE", "").split(","))
DBL_INIT, DBL_FACTOR, DBL_JV, DBL_LS, DBL_JTF = (2 if k in _DBL else 1 for k in ("init", "factor", "jv", "ls", "jtf"))
_LS = __import__("os").environ.get("MJW_FUSED_LS", "mujoco")  # mujoco | exact
_TRI_IJ = {}


def _tri_ij(nv: int) -> wp.array:
  """(i << 8 | j) of the packed lower-triangle entry e = i (i + 1) / 2 + j."""
  if nv not in _TRI_IJ:
    _TRI_IJ[nv] = wp.array([i << 8 | j for i in range(nv) for j in range(i + 1)], dtype=int)
  return _TRI_IJ[nv]


def supported(m: types.Model, d: types.Data) -> bool:
  return (
    d.qacc.device.is_cuda
    and m.opt.solver == types.SolverType.NEWTON
    and m.opt.cone == types.ConeType.PYRAMIDAL
    and m.opt.integrator != types.IntegratorType.DISCRETE
    and m.nv <= NV_MAX
    and not (m.opt.enableflags & types.EnableBit.SLEEP)
    # J' f is scattered with shared-memory atomics
    and not (m.opt.deterministic & types.DeterminismType.ATOMICS)
  )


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


def _order(d: types.Data) -> wp.array:
  """Worlds in buckets of decreasing nefc: the longest solves start first."""
  n = d.nworld
  counts = wp.zeros(2 * _NBUCKET, dtype=int)
  order = wp.empty(n, dtype=int)
  wp.launch(_order_count, dim=n, inputs=[d.njmax, d.nefc], outputs=[counts[:_NBUCKET]])
  wp.launch(_order_scatter, dim=n, inputs=[d.njmax, d.nefc, counts[:_NBUCKET]], outputs=[counts[_NBUCKET:], order])
  return order


def solve_fused(m: types.Model, d: types.Data, prof: wp.array | None = None):
  """Newton solve, one warp per world for the whole solve (see module docstring)."""
  if m.opt.solver != types.SolverType.NEWTON or m.opt.cone != types.ConeType.PYRAMIDAL:
    raise NotImplementedError("solve_fused: Newton with pyramidal cones only")
  if m.nv > NV_MAX:
    raise NotImplementedError(f"solve_fused: nv <= {NV_MAX}")
  nv, nworld, njmax = m.nv, d.nworld, d.njmax
  warmstart = not (m.opt.disableflags & types.DisableBit.WARMSTART)
  # heaviest worlds first only pays when the worlds take several waves of blocks
  waves = d.nworld / max(1, 8 * d.qacc.device.sm_count)
  order = _order(d) if _ORDER and waves > 2.0 else None
  kernel = _solve_fused(
    nv, njmax, bool(m.is_sparse), warmstart, not smooth.skip_qacc_smooth(m, d), prof is not None, _LS == "mujoco"
  )
  wp.launch_tiled(
    kernel,
    dim=nworld,
    inputs=[
      m.opt.tolerance,
      m.opt.ls_tolerance,
      m.opt.iterations,
      m.opt.ls_iterations,
      m.M_elemid,
      _tri_ij(nv),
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
    ],
    outputs=[d.qacc, d.efc.Ma, d.efc.force, d.efc.state, d.qfrc_constraint, d.solver_niter, prof, order],
    block_dim=32,
  )
