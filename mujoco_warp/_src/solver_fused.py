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
def _solve_fused(nv: int, njmax: int, sparse: bool, warmstart: bool, run_qacc_smooth: bool, prof: bool):
  NV = nv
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

  @wp.kernel(module="unique", enable_backward=False, module_options={"fast_math": True, "max_unroll": 64})
  def kernel(
    # Model:
    opt_tolerance: wp.array[float],
    opt_ls_tolerance: wp.array[float],
    opt_iterations: int,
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

      t0 = mark(prof_out, w, lane, 6, t0)
      improvement = f0 - fa
      alpha = a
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
_TRI_IJ = {}


def _tri_ij(nv: int) -> wp.array:
  """(i << 8 | j) of the packed lower-triangle entry e = i (i + 1) / 2 + j."""
  if nv not in _TRI_IJ:
    _TRI_IJ[nv] = wp.array([i << 8 | j for i in range(nv) for j in range(i + 1)], dtype=int)
  return _TRI_IJ[nv]


def supported(m: types.Model, d: types.Data) -> bool:
  return (
    m.opt.solver == types.SolverType.NEWTON
    and m.opt.cone == types.ConeType.PYRAMIDAL
    and m.opt.integrator != types.IntegratorType.DISCRETE
    and m.nv <= NV_MAX
    and not (m.opt.enableflags & types.EnableBit.SLEEP)
    # J' f is scattered with shared-memory atomics
    and not (m.opt.deterministic & types.DeterminismType.ATOMICS)
  )


def _order(d: types.Data) -> wp.array:
  """Worlds by decreasing nefc: the longest solves start first."""
  n = d.nworld
  keys = wp.empty(2 * n, dtype=int)
  vals = wp.empty(2 * n, dtype=int)
  wp.launch(_order_keys, dim=n, inputs=[d.nefc], outputs=[keys, vals])
  wp.utils.radix_sort_pairs(keys, vals, n)
  return vals


@wp.kernel
def _order_keys(nefc_in: wp.array[int], keys_out: wp.array[int], vals_out: wp.array[int]):
  w = wp.tid()
  keys_out[w] = -nefc_in[w]
  vals_out[w] = w


def solve_fused(m: types.Model, d: types.Data, prof: wp.array | None = None):
  """Newton solve, one warp per world for the whole solve (see module docstring)."""
  if m.opt.solver != types.SolverType.NEWTON or m.opt.cone != types.ConeType.PYRAMIDAL:
    raise NotImplementedError("solve_fused: Newton with pyramidal cones only")
  if m.nv > NV_MAX:
    raise NotImplementedError(f"solve_fused: nv <= {NV_MAX}")
  nv, nworld, njmax = m.nv, d.nworld, d.njmax
  warmstart = not (m.opt.disableflags & types.DisableBit.WARMSTART)
  order = _order(d) if _ORDER else None
  kernel = _solve_fused(nv, njmax, bool(m.is_sparse), warmstart, not smooth.skip_qacc_smooth(m, d), prof is not None)
  wp.launch_tiled(
    kernel,
    dim=nworld,
    inputs=[
      m.opt.tolerance,
      m.opt.ls_tolerance,
      m.opt.iterations,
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
