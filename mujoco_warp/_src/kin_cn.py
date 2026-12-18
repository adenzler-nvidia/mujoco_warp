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
"""Experiment: smooth._kinematics_fused as native CUDA (MJW_KIN_NATIVE).

The same stages, outputs and launch as the Warp kernel (one warp per world): body poses by tree level,
inertial frames, subtree com, cinert, cdof, crb, M (one entry per lane), geom and site frames.
"""

import os
import re

import warp as wp

from mujoco_warp._src import fastpath
from mujoco_warp._src import types
from mujoco_warp._src.warp_util import cache_kernel

_KIN_NATIVE = os.environ.get("MJW_KIN_NATIVE", "1") == "1"
# com_vel and rne (bias forces) in the same kernel; smooth.com_vel_rne then skips its launch
_KIN_VEL = os.environ.get("MJW_KIN_VEL", "1") == "1"
# actuation, passive forces and qfrc_smooth in the same kernel (inside forward._forward only; see frc_supported)
_KIN_FRC = os.environ.get("MJW_KIN_FRC", "1") == "1"
_KIN_SKIP = int(os.environ.get("MJW_KIN_SKIP", "117"))


def skip64_ok(m: types.Model | None = None, d: types.Data | None = None) -> bool:
  """SKIP bit 64 needs implicitfast's diagonal from here and the native implicitfast (no moments, no vel_deriv).

  With a model: also that its step takes the native implicitfast (or another integrator).
  """
  ok = os.environ.get("MJW_IDIAG", "1") == "1" and os.environ.get("MJW_IMPL_NATIVE", "1") == "1"
  if ok and m is not None and m.opt.integrator != types.IntegratorType.EULER:
    from mujoco_warp._src import forward  # noqa: PLC0415

    ok = m.opt.integrator == types.IntegratorType.IMPLICITFAST and forward.implicitfast_fused_supported(m, d)
  return ok


_KIN_ROWS = os.environ.get("MJW_KIN_ROWS", "1") == "1"  # experiment: friction / limit rows here (rows_supported)


def rows_supported(m: types.Model, d: types.Data) -> int:
  """Bits of the rows the native kinematics writes (1 dof friction, 2 limits), 0: none (make_constraint's kernels)."""
  from mujoco_warp._src import constraint  # noqa: PLC0415
  from mujoco_warp._src import solver  # noqa: PLC0415
  from mujoco_warp._src import solver_fused  # noqa: PLC0415

  dis = m.opt.disableflags
  ok = (
    _KIN_ROWS
    and m.is_sparse
    and m.neq == 0
    and m.ntendon == 0
    and m.nflex == 0
    and m.jnt_limited_ball_adr.size == 0
    and d.njmax > 0
    and not (dis & types.DisableBit.CONSTRAINT)
    and not (m.opt.enableflags & types.EnableBit.SLEEP)
    and m.opt.integrator != types.IntegratorType.DISCRETE
    and solver._FUSED
    and solver_fused.supported(m, d)
    and constraint.contact_fused_supported(m, d)
  )
  if not ok:
    return 0
  return (
    4 | int(not (dis & types.DisableBit.FRICTIONLOSS)) | (int(not (dis & types.DisableBit.LIMIT)) << 1)
  )  # experiment (lean): outputs not to write, see SKIP


def native_ok(m: types.Model) -> bool:
  """Whether the kernel's static shared memory (worst case over its layouts) fits the 48 KB static limit."""
  return _KIN_NATIVE and 4 * (53 * m.nbody + 20 * m.nv + 6 * m.njnt + m.nu) <= 48 * 1024


def frc_supported(m: types.Model, d: types.Data) -> bool:
  dis = m.opt.disableflags
  return (
    not fastpath.generic_only(m)
    and _KIN_FRC
    and m._frc_ok
    and m.nhistory == 0
    and not m.has_fluid
    and not m.flg_adhesion
    and not (m.opt.enableflags & types.EnableBit.SLEEP)
    and m.opt.integrator != types.IntegratorType.DISCRETE
    and not (m.callback.control or m.callback.act_dyn or m.callback.act_gain or m.callback.act_bias or m.callback.passive)
    and not (dis & types.DisableBit.ACTUATION)
  )


_SRC = r"""
#define NBODY @NBODY@
#define NBK @NBK@
#define NJNT @NJNT@
#define NV @NV@
#define WITH_COM @WITH_COM@
#define LEAN @LEAN@
#define SITES @SITES@
#define KPAD @KPAD@
#define FLATW @FLATW@
#define GEOMMODE @GEOMMODE@
#define VEL @VEL@
#define GRAV @GRAV@
#define VWRITE @VWRITE@
#define CVELW @CVELW@
#define SKIP @SKIP@  // experiment (MJW_KIN_SKIP): outputs not to write, bits 1 crb, 4 cinert, 16 force-stage extras, 32 xpos / xquat, 64
// actuator moments, vel_deriv, dof_frictionadr, qfrc_bias with the force stage (implicitfast takes IDIAG)
#define FRC @FRC@
#define ACT @ACT@
#define CLAMPCTRL @CLAMPCTRL@
#define SPRING @SPRING@
#define DAMPER @DAMPER@
#define NU @NU@
#define B_AFFINE @B_AFFINE@
#define ROWS @ROWS@
#define LOCALT @LOCALT@  // experiment (MJW_KIN_LOCALT): single hinge / slide bodies' local transforms up front
#define PERSIST @PERSIST@
#define PACK @PACK@
#define SUM2 @SUM2@  // experiment (MJW_KIN_SUM2): subtree sums with 8-byte shared loads
#if SUM2
#define T6ADD(t, j) do { for (int k = 0; k < 6; k += 2) { \
  const float2 x = *reinterpret_cast<const float2*>(&sh[O_FRC + 10 * (j) + k]); t[k] += x.x; t[k + 1] += x.y; } } while (0)
#else
#define T6ADD(t, j) do { for (int k = 0; k < 6; k++) t[k] += sh[O_FRC + 10 * (j) + k]; } while (0)
#endif
// RS: subtree (= contiguous body range [b, b + n)) sums by doubling, lane = body: V holds window sums of 2^l bodies,
// the range takes the windows of n's set bits, lowest first (no loops over subtrees; V is consumed)
#define RSUM(V, S, N, K) do { \
  for (int t_ = 0; t_ < (K); t_++) (S)[t_] = 0.f; \
  _Pragma("unroll") for (int sl = 0; sl < RS; sl++) { \
    const int src_ = lane + ((N) & ((1 << sl) - 1)); \
    const bool on_ = ((N) >> sl) & 1; \
    _Pragma("unroll") for (int t_ = 0; t_ < (K); t_++) { \
      const float x_ = __shfl_sync(FULL, (V)[t_], src_ & 31); \
      if (on_) (S)[t_] += x_; \
      const float y_ = __shfl_down_sync(FULL, (V)[t_], 1 << sl); \
      if (lane + (1 << sl) < 32) (V)[t_] += y_; \
    } \
  } \
} while (0)
#define MONE @MONE@
#define COMPACT2 @COMPACT2@
#define O_QV @O_QV@
// L2HINT (bits: 1 cdof and subtree com for contact rows, 2 M, 4 geom positions): hand-offs read later this substep
// stored with an L2 evict-last policy (kin_cn.l2hint: only while they fit the L2)
#define L2HINT @L2HINT@
#define RS @RS@  // experiment (MJW_KIN_RS): subtree sums by doubling in RS levels (lane = body), 0: loops
#define MPF @MPF@
#define QVPF @QVPF@
#define NVB_ ((NV_REAL + 31) / 32 > 0 ? (NV_REAL + 31) / 32 : 1)  // (dof rounds, at least one)
#define LPF @LPF@
#define FPF @FPF@  // experiment (MJW_KIN_FPF): the force stage's index chains and joint state at the start  // experiment (MJW_KIN_LPF): the rows' loads at the kernel start
#define BPK @BPK@
#define FTF @FTF@  // experiment (MJW_KIN_FTF): J' xfrc_applied as wrenches off the body forces (no xipos output)  // experiment (MJW_KIN_BPK): the bodies' topology from one static record each  // experiment (MJW_KIN_QVPF): qvel prefetched at the kernel start  // experiment (MJW_KIN_MPF): M's entry pairs prefetched
#define PPJ @PPJ@  // experiment (MJW_KIN_PPJ): poses by pointer jumping in PPJ steps (lane = body)
#define VPJ @VPJ@  // experiment (MJW_KIN_VPJ): cvel / cacc by pointer jumping in VPJ steps (lane = body)
#define SSK @SSK@  // experiment (MJW_KIN_SSK): crb by a static schedule of SSK ops per lane
#define STK(bit, p, v) do { if (L2HINT & (bit)) { unsigned long long _pol; \
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(_pol)); \
  asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(p), "f"(v), "l"(_pol) : "memory"); } \
  else *(p) = (v); } while (0)  // experiment (MJW_KIN_MONE): M written in one in-order pass  // experiment (MJW_KIN_PACK): model tables packed per dof / M entry (2: with the total armature)
#define KPROF @KPROF@  // experiment (MJW_KIN_PROF): stage clocks of lane 0 into kprof_out
#define KMARK(i) if (KPROF && threadIdx.x == 0 && kprof_out.data) kprof_out.data[(size_t)w * kprof_out.shape[1] + (i)] = clock64();
#define FULL 0xffffffffu
#define RFRIC @RFRIC@
#define RLIM @RLIM@
#define DSBL_REFSAFE @DSBL_REFSAFE@
#define MINVAL @MINVAL@f
#define MINIMP @MINIMP@f
#define MAXIMP @MAXIMP@f
#define T_FRICDOF @T_FRICDOF@
#define T_LIMJNT @T_LIMJNT@
#define ABL @ABL@  // experiment (timing only, results wrong): 1 skip the velocity level loop, 2 forces, 4 bias sums
#define O_VACC @O_VACC@
#define NSH @NSH@
#define O_XIPOS 0
#define O_XIQUAT (O_XIPOS + 3 * NBODY)
#define O_SCOM (O_XIQUAT + 4 * NBODY)
#define O_CIN (O_SCOM + 3 * NBODY)
#define O_CRB @O_CRB@
#define O_CDOF @O_CDOF@
#define O_XANC @O_XANC@
#define O_XAX @O_XAX@
#define O_F @O_F@
#define O_FRC @O_FRC@
#define KW2 @KW2@  // experiment (MJW_KIN_KW2): two warps per world (_kw2_src)
#define J_FREE @J_FREE@
#define J_BALL @J_BALL@
#define J_SLIDE @J_SLIDE@
#define J_HINGE @J_HINGE@
#define TRN_JOINT @TRN_JOINT@
#define TRN_JOINTINPARENT @TRN_JOINTINPARENT@
#define MINVAL @MINVAL@f
#define AT(T, a, i, j) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1]))
#define AT1(T, a, i) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0]))
#define BAT(T, a, i) AT(T, a, w % (a).shape[0], i)  // batched model field

__shared__ float sP[3 * NBODY], sQ[4 * NBODY];
float rbias[(NV + 31) / 32];  // qfrc_bias of this lane's dofs (bias sums -> force stage)
#if KW2
float rpre[(NV + 31) / 32];  // qfrc_smooth + qfrc_bias of this lane's dofs
const int warp = threadIdx.x >> 5;
#endif
#if VEL
#if COMPACT2  // (the velocity and force stages' qvel in the space crb leaves after M)
#define qv (sh + O_QV)
#else
__shared__ float qv[NV];  // (the velocity and force stages)
#endif
#endif
#if WITH_COM
__shared__ __align__(16) float sh[NSH];
#if KPAD
volatile __shared__ float kpad[KPAD];  // experiment (MJW_KIN_PAD): occupancy sensitivity
#endif
#endif
const int lane = threadIdx.x & 31;
#if PERSIST  // (each warp loops over worlds: the model data it keeps, kin_cn._PERSIST)
for (int w = wid; w < qpos_in.shape[0]; w += gridDim.x) {
#else
const int w = wid;
#endif
#if KPAD
if (w < 0) kpad[lane] = 0.f;  // (keeps the padding)
#endif
const float* qpos = &AT(float, qpos_in, w, 0);
if (w == 0 && lane == 0 && any_fallback_out.data) {  // (solver_c.fallback_flag: the flag and the list count)
  any_fallback_out.data[0] = 0;
  if (any_fallback_out.shape[0] > 1) any_fallback_out.data[1] = 0;
}
KMARK(0);
if (w == 0 && lane == 0 && ncollision_out.data) {  // (collision follows: smooth._col_counters)
  ncollision_out.data[0] = 0;
  nacon_out.data[0] = 0;
}

// quaternions (w, x, y, z) as in mujoco_warp's math
auto rot = [](const float* q, const float* v, float* r) {  // math.rot_vec_quat
  float s = q[0], u0 = q[1], u1 = q[2], u2 = q[3];
  float ud = u0 * v[0] + u1 * v[1] + u2 * v[2], uu = u0 * u0 + u1 * u1 + u2 * u2, c = s * s - uu;
  float r0 = 2.f * (ud * u0) + c * v[0], r1 = 2.f * (ud * u1) + c * v[1], r2 = 2.f * (ud * u2) + c * v[2];
  r[0] = r0 + 2.f * s * (u1 * v[2] - u2 * v[1]);
  r[1] = r1 + 2.f * s * (u2 * v[0] - u0 * v[2]);
  r[2] = r2 + 2.f * s * (u0 * v[1] - u1 * v[0]);
};
auto qmul = [](const float* u, const float* v, float* o) {  // math.mul_quat
  float o0 = u[0] * v[0] - u[1] * v[1] - u[2] * v[2] - u[3] * v[3];
  float o1 = u[0] * v[1] + u[1] * v[0] + u[2] * v[3] - u[3] * v[2];
  float o2 = u[0] * v[2] - u[1] * v[3] + u[2] * v[0] + u[3] * v[1];
  float o3 = u[0] * v[3] + u[1] * v[2] - u[2] * v[1] + u[3] * v[0];
  o[0] = o0; o[1] = o1; o[2] = o2; o[3] = o3;
};
auto qnorm = [](float* q) {  // wp.normalize(quat)
  float l = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (l > 0.f) { float il = 1.f / l; q[0] *= il; q[1] *= il; q[2] *= il; q[3] *= il; }
  else { q[0] = 0.f; q[1] = 0.f; q[2] = 0.f; q[3] = 1.f; }
};
auto qmat = [](const float* q, float* m) {  // math.quat_to_mat (row-major)
  float q00 = q[0] * q[0], q01 = q[0] * q[1], q02 = q[0] * q[2], q03 = q[0] * q[3];
  float q11 = q[1] * q[1], q12 = q[1] * q[2], q13 = q[1] * q[3], q22 = q[2] * q[2], q23 = q[2] * q[3], q33 = q[3] * q[3];
  m[0] = q00 + q11 - q22 - q33; m[1] = 2.f * (q12 - q03); m[2] = 2.f * (q13 + q02);
  m[3] = 2.f * (q12 + q03); m[4] = q00 - q11 + q22 - q33; m[5] = 2.f * (q23 - q01);
  m[6] = 2.f * (q13 - q02); m[7] = 2.f * (q23 + q01); m[8] = q00 - q11 - q22 + q33;
};
auto st3 = [](float* d, const float* s) { d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; };
auto st4 = [](float* d, const float* s) { d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3]; };

if (lane == 0) {
  st3(sP, &AT(float, xpos_out, w, 0));  // (the world body's pose)
  st4(sQ, &AT(float, xquat_out, w, 0));
}
__syncwarp();

#if FTF
float wft[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};  // (lane b: body b's applied wrench about its root's subtree com)
// (xfrc_applied: force, torque; the wrench about the root subtree com: torque + offset x force, force)
#define FTF_WRENCH() do { \
  if (lane > 0 && lane < NBODY) { \
    const float* ft = &AT(float, xfrc_applied_in, w, lane); \
    const float f0 = ft[0], f1 = ft[1], f2 = ft[2]; \
    if (f0 != 0.f || f1 != 0.f || f2 != 0.f || ft[3] != 0.f || ft[4] != 0.f || ft[5] != 0.f) { \
      const int root = AT1(int, body_rootid, lane); \
      const float o0 = sh[O_XIPOS + 3 * lane] - sh[O_SCOM + 3 * root], o1 = sh[O_XIPOS + 3 * lane + 1] - sh[O_SCOM + 3 * root + 1], \
                  o2 = sh[O_XIPOS + 3 * lane + 2] - sh[O_SCOM + 3 * root + 2]; \
      wft[0] = ft[3] + (o1 * f2 - o2 * f1); \
      wft[1] = ft[4] + (o2 * f0 - o0 * f2); \
      wft[2] = ft[5] + (o0 * f1 - o1 * f0); \
      wft[3] = f0; \
      wft[4] = f1; \
      wft[5] = f2; \
    } \
  } \
} while (0)
#endif
#if VEL && !KW2 && QVPF  // (the velocities' loads issued at the start, read at the velocity stage)
float qvpf[NVB_];
#pragma unroll
for (int r = 0; r < NVB_; r++) qvpf[r] = lane + 32 * r < NV_REAL ? AT(float, qvel_in, w, lane + 32 * r) : 0.f;
#endif
#if ROWS && LPF  // (the rows' joint state and parameters loaded at the start: in flight during the kinematics)
#if RLIM
int lpj = 0;
float lpq = 0.f, lpr0 = 0.f, lpr1 = 0.f, lpm = 0.f;
if (lane < jnt_limited_slide_hinge_adr.shape[0]) {
  lpj = AT1(int, jnt_limited_slide_hinge_adr, lane);
  const float* rg = &BAT(float, jnt_range, lpj);
  lpr0 = rg[0];
  lpr1 = rg[1];
  lpq = qpos[AT1(int, jnt_qposadr, lpj)];
  lpm = BAT(float, jnt_margin, lpj);
}
#endif
#if RFRIC
float lpfl[NVB_];
#pragma unroll
for (int r = 0; r < NVB_; r++) lpfl[r] = lane + 32 * r < NV_REAL ? BAT(float, dof_frictionloss, lane + 32 * r) : 0.f;
#endif
#endif
#if FRC && FPF  // (the force stage's dependent index chains and joint state, loaded at the start)
int fpa_dof = 0, fpa_ua = 0;
float fpa_q = 0.f, fpa_c = 0.f;
if (lane < NU) {
  const int jnt = (&AT1(int, actuator_trnid, lane))[0];
  fpa_dof = AT1(int, jnt_dofadr, jnt);
  fpa_q = qpos[AT1(int, jnt_qposadr, jnt)];
#if ACT
  fpa_ua = AT1(int, actuator_ctrladr, lane);
  fpa_c = AT(float, ctrl_in, w, fpa_ua);
#endif
}
int fpd_pk[NVB_], fpd_jt[NVB_];
float fpd_q[NVB_];
#pragma unroll
for (int r = 0; r < NVB_; r++) {
  const int d = lane + 32 * r;
  fpd_pk[r] = 0;
  fpd_jt[r] = -1;
  fpd_q[r] = 0.f;
  if (d < NV_REAL) {
    fpd_pk[r] = AT1(int, dof_jntid, d);
#if PACK
    const int jnt = fpd_pk[r] & 255;
#else
    const int jnt = fpd_pk[r];
#endif
#if SPRING
    fpd_jt[r] = AT1(int, jnt_type, jnt);
    fpd_q[r] = qpos[AT1(int, jnt_qposadr, jnt)];
#endif
  }
}
#endif
// lane l owns bodies l + 32 k: model data and joint state up front, the level loop waits on parents only
int o_pid[NBK], o_lev[NBK], o_kind[NBK], o_jntadr[NBK], o_jntnum[NBK], o_jtype[NBK], o_dofadr[NBK];
float o_pos[NBK][3], o_quat[NBK][4], o_jpos[NBK][3], o_jaxis[NBK][3], o_q[NBK][4], o_qp[NBK][3];
#pragma unroll
for (int kk = 0; kk < NBK; kk++) {
  const int b = lane + 32 * kk;
  o_lev[kk] = -1;
  if (b > 0 && b < NBODY) {
#if BPK  // (one 16-byte static record: io m._kin_aux)
    const int4 bp = reinterpret_cast<const int4*>(ssched.data)[b];
    o_lev[kk] = bp.x >> 16;
    o_pid[kk] = bp.x & 0xFFFF;
    const int ja = bp.y & 0xFFFF, jn = bp.y >> 16;
#else
    o_lev[kk] = AT1(int, body_depth, b);
    o_pid[kk] = AT1(int, body_parentid, b);
    const int ja = AT1(int, body_jntadr, b), jn = AT1(int, body_jntnum, b);
#endif
    o_jntadr[kk] = ja;
    o_jntnum[kk] = jn;
#if VEL
#if BPK
    o_dofadr[kk] = bp.z & 0xFFFFFF;
#else
    o_dofadr[kk] = AT1(int, body_dofadr, b);
#endif
#endif
    o_kind[kk] = 0;
    int jt = -1;
    if (jn >= 1) {
#if BPK
      jt = (bp.z >> 24) - 1;
      const int qa = bp.w;
#else
      jt = AT1(int, jnt_type, ja);
      const int qa = AT1(int, jnt_qposadr, ja);
#endif
      o_jtype[kk] = jt;
      st3(o_jaxis[kk], &BAT(float, jnt_axis, ja));
      st3(o_jpos[kk], &BAT(float, jnt_pos, ja));
      if (jt == J_FREE) {
        st3(o_qp[kk], qpos + qa);
        st4(o_q[kk], qpos + qa + 3);
      } else if (jt == J_BALL) {
        st4(o_q[kk], qpos + qa);
      } else {
        o_q[kk][0] = qpos[qa] - BAT(float, qpos0, qa);
        o_q[kk][1] = o_q[kk][2] = o_q[kk][3] = 0.f;
      }
    }
    if (jn == 1 && jt == J_FREE) o_kind[kk] = 1;
    else {
      if (jn >= 1) o_kind[kk] = 2;
      const int mid = AT1(int, body_mocapid, b);
      if (mid >= 0) {
        st3(o_pos[kk], &AT(float, mocap_pos_in, w, mid));
        st4(o_quat[kk], &AT(float, mocap_quat_in, w, mid));
      } else {
        st3(o_pos[kk], &BAT(float, body_pos, b));
        st4(o_quat[kk], &BAT(float, body_quat, b));
      }
#if LOCALT
      if (jn == 1 && (jt == J_HINGE || jt == J_SLIDE)) {  // the local transform, off the level chain (kind 3)
        float bq[4], a[3], ax[3];
        st4(bq, o_quat[kk]);
        rot(bq, o_jpos[kk], a);
        a[0] += o_pos[kk][0]; a[1] += o_pos[kk][1]; a[2] += o_pos[kk][2];
        rot(bq, o_jaxis[kk], ax);
        const float q0 = o_q[kk][0];
        if (jt == J_HINGE) {
          float sn, cs;
          sincosf(q0 * 0.5f, &sn, &cs);
          const float aq[4] = {cs, o_jaxis[kk][0] * sn, o_jaxis[kk][1] * sn, o_jaxis[kk][2] * sn};
          float t[3];
          qmul(bq, aq, o_quat[kk]);
          rot(o_quat[kk], o_jpos[kk], t);
          o_pos[kk][0] = a[0] - t[0]; o_pos[kk][1] = a[1] - t[1]; o_pos[kk][2] = a[2] - t[2];
        } else {
          o_pos[kk][0] += ax[0] * q0; o_pos[kk][1] += ax[1] * q0; o_pos[kk][2] += ax[2] * q0;
        }
        st3(o_jpos[kk], a);  // (anchor and axis in the parent's frame)
        st3(o_jaxis[kk], ax);
        o_kind[kk] = 3;
      }
#endif
    }
  }
}

KMARK(1);
#if PPJ
{  // poses by pointer jumping: lane b composes its local transform with the windows above it (io m._kin_aux)
  const int b = lane;
  const bool live = o_lev[0] > 0;
  float q[4] = {1.f, 0.f, 0.f, 0.f}, p[3] = {0.f, 0.f, 0.f};
  if (live) {
    if (o_kind[0] == 1) {
      st3(p, o_qp[0]);
      st4(q, o_q[0]);
      qnorm(q);
    } else {
      st3(p, o_pos[0]);
      st4(q, o_quat[0]);
    }
  }
  const unsigned anc = live ? (unsigned)ssched.data[4 * NBODY + b] : 0xffffffffu;
#pragma unroll
  for (int st = 0; st < PPJ; st++) {
    const int src = (anc >> (8 * st)) & 255;
    float qs[4], ps[3];
    for (int t = 0; t < 4; t++) qs[t] = __shfl_sync(FULL, q[t], src & 31);
    for (int t = 0; t < 3; t++) ps[t] = __shfl_sync(FULL, p[t], src & 31);
    if (src != 255) {
      float r[3], qn[4];
      rot(qs, p, r);
      p[0] = ps[0] + r[0]; p[1] = ps[1] + r[1]; p[2] = ps[2] + r[2];
      qmul(qs, q, qn);
      st4(q, qn);
    }
  }
  qnorm(q);
  if (live) {
    st3(sP + 3 * b, p);
    st4(sQ + 4 * b, q);
    if (!(SKIP & 32)) {
      st3(&AT(float, xpos_out, w, b), p);
      st4(&AT(float, xquat_out, w, b), q);
    }
    if (o_kind[0] == 1) {
      const int ja = o_jntadr[0];
#if !LEAN
      st3(&AT(float, xanchor_out, w, ja), p);
      st3(&AT(float, xaxis_out, w, ja), o_jaxis[0]);
#endif
#if WITH_COM
      st3(sh + O_XANC + 3 * ja, p);
      st3(sh + O_XAX + 3 * ja, o_jaxis[0]);
#endif
    }
  }
  __syncwarp();
}
if (0)
#endif
for (int lev = 1; lev < nlevel; lev++) {
#pragma unroll
  for (int kk = 0; kk < NBK; kk++) {
    if (o_lev[kk] != lev) continue;
    const int b = lane + 32 * kk;
    const int ja = o_jntadr[kk];
    float xpos[3], xquat[4];
    if (o_kind[kk] == 1) {
      st3(xpos, o_qp[kk]);
      st4(xquat, o_q[kk]);
      qnorm(xquat);
#if !LEAN
      st3(&AT(float, xanchor_out, w, ja), xpos);
      st3(&AT(float, xaxis_out, w, ja), o_jaxis[kk]);
#endif
#if WITH_COM
      st3(sh + O_XANC + 3 * ja, xpos);
      st3(sh + O_XAX + 3 * ja, o_jaxis[kk]);
#endif
    } else {
      const int pid = o_pid[kk];
      const float* pq = sQ + 4 * pid;
      rot(pq, o_pos[kk], xpos);
      xpos[0] += sP[3 * pid]; xpos[1] += sP[3 * pid + 1]; xpos[2] += sP[3 * pid + 2];
      qmul(pq, o_quat[kk], xquat);
      for (int j = 0; j < (o_kind[kk] == 3 ? 0 : o_jntnum[kk]); j++) {
        int jt = o_jtype[kk];
        float jaxis[3], jpos[3], q[4];
        st3(jaxis, o_jaxis[kk]);
        st3(jpos, o_jpos[kk]);
        st4(q, o_q[kk]);
        if (j > 0) {  // further joints of the body: not preloaded
          const int jj = ja + j, qa = AT1(int, jnt_qposadr, jj);
          jt = AT1(int, jnt_type, jj);
          st3(jaxis, &BAT(float, jnt_axis, jj));
          st3(jpos, &BAT(float, jnt_pos, jj));
          if (jt == J_BALL) st4(q, qpos + qa);
          else { q[0] = qpos[qa] - BAT(float, qpos0, qa); q[1] = q[2] = q[3] = 0.f; }
        }
        float xanchor[3], xaxis[3], t[3];
        rot(xquat, jpos, xanchor);
        xanchor[0] += xpos[0]; xanchor[1] += xpos[1]; xanchor[2] += xpos[2];
        rot(xquat, jaxis, xaxis);
        if (jt == J_BALL) {
          qnorm(q);
          qmul(xquat, q, xquat);
          rot(xquat, jpos, t);
          xpos[0] = xanchor[0] - t[0]; xpos[1] = xanchor[1] - t[1]; xpos[2] = xanchor[2] - t[2];
        } else if (jt == J_SLIDE) {
          xpos[0] += xaxis[0] * q[0]; xpos[1] += xaxis[1] * q[0]; xpos[2] += xaxis[2] * q[0];
        } else if (jt == J_HINGE) {
          float s = sinf(q[0] * 0.5f), c = cosf(q[0] * 0.5f);
          float aq[4] = {c, jaxis[0] * s, jaxis[1] * s, jaxis[2] * s};
          qmul(xquat, aq, xquat);
          rot(xquat, jpos, t);
          xpos[0] = xanchor[0] - t[0]; xpos[1] = xanchor[1] - t[1]; xpos[2] = xanchor[2] - t[2];
        }
#if !LEAN
        st3(&AT(float, xanchor_out, w, ja + j), xanchor);
        st3(&AT(float, xaxis_out, w, ja + j), xaxis);
#endif
#if WITH_COM
        st3(sh + O_XANC + 3 * (ja + j), xanchor);
        st3(sh + O_XAX + 3 * (ja + j), xaxis);
#endif
      }
      qnorm(xquat);
    }
    st3(sP + 3 * b, xpos);
    st4(sQ + 4 * b, xquat);
    if (!(SKIP & 32)) {
      st3(&AT(float, xpos_out, w, b), xpos);
      st4(&AT(float, xquat_out, w, b), xquat);
    }
  }
  __syncwarp();
}

#if LOCALT && (WITH_COM || !LEAN)
#pragma unroll
for (int kk = 0; kk < NBK; kk++) {  // kind 3: anchors and axes from the parents' frames
  if (o_lev[kk] < 1 || o_kind[kk] != 3) continue;
  const int pid = o_pid[kk], ja = o_jntadr[kk];
  float xanchor[3], xaxis[3];
  rot(sQ + 4 * pid, o_jpos[kk], xanchor);
  xanchor[0] += sP[3 * pid]; xanchor[1] += sP[3 * pid + 1]; xanchor[2] += sP[3 * pid + 2];
  rot(sQ + 4 * pid, o_jaxis[kk], xaxis);
#if !LEAN
  st3(&AT(float, xanchor_out, w, ja), xanchor);
  st3(&AT(float, xaxis_out, w, ja), xaxis);
#endif
#if WITH_COM
  st3(sh + O_XANC + 3 * ja, xanchor);
  st3(sh + O_XAX + 3 * ja, xaxis);
#endif
}
#endif
KMARK(2);
// gravity compensation switched on after put_model (forward._frc_gravcomp reads xipos)
const bool GRAVC = FTF && AT1(int, flg_gravcomp, 0) != 0;
for (int b = lane; b < NBODY; b += 32) {  // inertial frames
  float xipos[3], xiquat[4];
  rot(sQ + 4 * b, &BAT(float, body_ipos, b), xipos);
  xipos[0] += sP[3 * b]; xipos[1] += sP[3 * b + 1]; xipos[2] += sP[3 * b + 2];
  qmul(sQ + 4 * b, &BAT(float, body_iquat, b), xiquat);
  if ((!(FLATW && WITH_COM) && GEOMMODE != 1 && !FTF) || (FTF && GRAVC)) st3(&AT(float, xipos_out, w, b), xipos);
#if !LEAN
  st4(&AT(float, xiquat_out, w, b), xiquat);
#endif
#if WITH_COM
  st3(sh + O_XIPOS + 3 * b, xipos);
  st4(sh + O_XIQUAT + 4 * b, xiquat);
#endif
}

#if WITH_COM
{
  const int mid = w % body_mass.shape[0], smid = w % body_subtreemass.shape[0];
  __syncwarp();
  KMARK(3);
#if FLATW  // (flat copies of contiguous shared blocks: whole sectors per store, no partial-sector fills)
  for (int e = lane; e < (FTF ? 0 : 3 * NBODY); e += 32) (&AT(float, xipos_out, w, 0))[e] = sh[O_XIPOS + e];
#endif
#if RS
  {  // subtree com: mass-weighted position sums over the range by doubling
    const int b = lane;
    const int n = b < NBODY ? (b == 0 ? NBODY : AT1(int, body_subtreenum, b)) : 0;
    float v[3] = {0.f, 0.f, 0.f}, S[3];
    if (b < NBODY) {
      const float mb = AT(float, body_mass, mid, b);
      v[0] = sh[O_XIPOS + 3 * b] * mb; v[1] = sh[O_XIPOS + 3 * b + 1] * mb; v[2] = sh[O_XIPOS + 3 * b + 2] * mb;
    }
    RSUM(v, S, n, 3);
    if (b < NBODY) {
      const float sm = AT(float, body_subtreemass, smid, b);
      if (sm < MINVAL) st3(S, sh + O_XIPOS + 3 * b);
      else { S[0] /= sm; S[1] /= sm; S[2] /= sm; }
    }
    __syncwarp();
    if (b < NBODY) {
      st3(sh + O_SCOM + 3 * b, S);
      if (!FLATW) st3(&AT(float, subtree_com_out, w, b), S);
    }
  }
  if (0)
#endif
  for (int b = lane + 1; b < NBODY; b += 32) {  // subtree com over the contiguous subtree range
    float com[3] = {0.f, 0.f, 0.f};
    const int n = AT1(int, body_subtreenum, b);
    for (int j = b; j < b + n; j++) {
      float mj = AT(float, body_mass, mid, j);
      com[0] += sh[O_XIPOS + 3 * j] * mj; com[1] += sh[O_XIPOS + 3 * j + 1] * mj; com[2] += sh[O_XIPOS + 3 * j + 2] * mj;
    }
    float sm = AT(float, body_subtreemass, smid, b);
    if (sm < MINVAL) st3(com, sh + O_XIPOS + 3 * b);
    else { com[0] /= sm; com[1] /= sm; com[2] /= sm; }
    st3(sh + O_SCOM + 3 * b, com);
    if (!FLATW) st3(&AT(float, subtree_com_out, w, b), com);
  }
  __syncwarp();
  if (!RS && lane == 0) {
    float m0 = AT(float, body_mass, mid, 0);
    float com[3] = {sh[O_XIPOS] * m0, sh[O_XIPOS + 1] * m0, sh[O_XIPOS + 2] * m0};
    for (int r = 1; r < NBODY; r += AT1(int, body_subtreenum, r)) {
      float sm = AT(float, body_subtreemass, smid, r);
      com[0] += sh[O_SCOM + 3 * r] * sm; com[1] += sh[O_SCOM + 3 * r + 1] * sm; com[2] += sh[O_SCOM + 3 * r + 2] * sm;
    }
    float sm = AT(float, body_subtreemass, smid, 0);
    if (sm < MINVAL) st3(com, sh + O_XIPOS);
    else { com[0] /= sm; com[1] /= sm; com[2] /= sm; }
    st3(sh + O_SCOM, com);
    if (!FLATW) st3(&AT(float, subtree_com_out, w, 0), com);
  }
  __syncwarp();
#if FLATW
  for (int e = lane; e < 3 * NBODY; e += 32) STK(1, &(&AT(float, subtree_com_out, w, 0))[e], sh[O_SCOM + e]);
#endif
#if FTF && !KW2  // (two warps: warp 1 takes them at the start of its velocity stage)
  FTF_WRENCH();
#endif
  KMARK(4);
  for (int b = lane; b < NBODY; b += 32) {  // cinert
    float m[9];
    qmat(sh + O_XIQUAT + 4 * b, m);
    const float* in = &BAT(float, body_inertia, b);
    float mass = AT(float, body_mass, mid, b);
    const int root = AT1(int, body_rootid, b);
    float dif[3] = {sh[O_XIPOS + 3 * b] - sh[O_SCOM + 3 * root], sh[O_XIPOS + 3 * b + 1] - sh[O_SCOM + 3 * root + 1],
                    sh[O_XIPOS + 3 * b + 2] - sh[O_SCOM + 3 * root + 2]};
    float r0[3] = {m[0] * in[0], m[1] * in[1], m[2] * in[2]};
    float r1[3] = {m[3] * in[0], m[4] * in[1], m[5] * in[2]};
    float r2[3] = {m[6] * in[0], m[7] * in[1], m[8] * in[2]};
    float res[10];
    res[0] = (r0[0] * m[0] + r0[1] * m[1] + r0[2] * m[2]) + mass * (dif[1] * dif[1] + dif[2] * dif[2]);
    res[1] = (r1[0] * m[3] + r1[1] * m[4] + r1[2] * m[5]) + mass * (dif[0] * dif[0] + dif[2] * dif[2]);
    res[2] = (r2[0] * m[6] + r2[1] * m[7] + r2[2] * m[8]) + mass * (dif[0] * dif[0] + dif[1] * dif[1]);
    res[3] = (r0[0] * m[3] + r0[1] * m[4] + r0[2] * m[5]) - mass * dif[0] * dif[1];
    res[4] = (r0[0] * m[6] + r0[1] * m[7] + r0[2] * m[8]) - mass * dif[0] * dif[2];
    res[5] = (r1[0] * m[6] + r1[1] * m[7] + r1[2] * m[8]) - mass * dif[1] * dif[2];
    res[6] = mass * dif[0];
    res[7] = mass * dif[1];
    res[8] = mass * dif[2];
    res[9] = mass;
    float* co = &AT(float, cinert_out, w, b);
    for (int k = 0; k < 10; k++) {
      sh[O_CIN + 10 * b + k] = res[k];
      if (!(SKIP & 4)) co[k] = res[k];
    }
  }
  for (int jn = lane; jn < NJNT_REAL; jn += 32) {  // cdof
    const int b = AT1(int, jnt_bodyid, jn), dof = AT1(int, jnt_dofadr, jn), jt = AT1(int, jnt_type, jn);
    const int root = AT1(int, body_rootid, b);
    const float* xa = sh + O_XAX + 3 * jn;
    float off[3] = {sh[O_SCOM + 3 * root] - sh[O_XANC + 3 * jn], sh[O_SCOM + 3 * root + 1] - sh[O_XANC + 3 * jn + 1],
                    sh[O_SCOM + 3 * root + 2] - sh[O_XANC + 3 * jn + 2]};
    auto cd = [&](int d, const float* a, const float* l) {
      float* c = sh + O_CDOF + 6 * d;
      c[0] = a[0]; c[1] = a[1]; c[2] = a[2]; c[3] = l[0]; c[4] = l[1]; c[5] = l[2];
    };
    auto crs = [](const float* a, const float* b, float* r) {
      r[0] = a[1] * b[2] - a[2] * b[1]; r[1] = a[2] * b[0] - a[0] * b[2]; r[2] = a[0] * b[1] - a[1] * b[0];
    };
    if (jt == J_FREE || jt == J_BALL) {
      float m[9], cols[3][3], cr[3];
      qmat(sQ + 4 * b, m);  // rows of transpose(xmat): the columns of xmat
      for (int k = 0; k < 3; k++) { cols[k][0] = m[k]; cols[k][1] = m[3 + k]; cols[k][2] = m[6 + k]; }
      int d0 = dof;
      if (jt == J_FREE) {
        const float z[3] = {0.f, 0.f, 0.f}, e0[3] = {1.f, 0.f, 0.f}, e1[3] = {0.f, 1.f, 0.f}, e2[3] = {0.f, 0.f, 1.f};
        cd(dof, z, e0); cd(dof + 1, z, e1); cd(dof + 2, z, e2);
        d0 = dof + 3;
      }
      for (int k = 0; k < 3; k++) { crs(cols[k], off, cr); cd(d0 + k, cols[k], cr); }
    } else if (jt == J_SLIDE) {
      const float z[3] = {0.f, 0.f, 0.f};
      cd(dof, z, xa);
    } else if (jt == J_HINGE) {
      float cr[3];
      crs(xa, off, cr);
      cd(dof, xa, cr);
    }
  }
  __syncwarp();
#if FLATW
  for (int e = lane; e < 6 * NV_REAL; e += 32) STK(1, &(&AT(float, cdof_out, w, 0))[e], sh[O_CDOF + e]);
#else
  for (int d = lane; d < NV_REAL; d += 32) {
    float* co = &AT(float, cdof_out, w, d);
    for (int k = 0; k < 6; k++) co[k] = sh[O_CDOF + 6 * d + k];
  }
#endif
  KMARK(5);
#if SSK > 0  // crb by a static balanced schedule (io m._kin_ssched): lane-uniform op lists, no subtree loops
  {
    float2 acc = make_float2(0.f, 0.f);
    int dst = -1;
#pragma unroll 5
    for (int k = 0; k < SSK; k++) {
      const int e = __ldg(&ssched.data[5 * NBODY + k * 32 + lane]);
      const int src = e & 0xFFFF;
      if (src != 0xFFFF) {
        const float2 v = *reinterpret_cast<const float2*>(&sh[O_CIN + src]);
        const bool st = e < 0;
        if (st && dst >= 0) { sh[O_CRB + dst] = acc.x; sh[O_CRB + dst + 1] = acc.y; }
        acc = st ? v : make_float2(acc.x + v.x, acc.y + v.y);
        dst = st ? src : dst;
      }
    }
    if (dst >= 0) { sh[O_CRB + dst] = acc.x; sh[O_CRB + dst + 1] = acc.y; }
  }
  __syncwarp();
  if (!(SKIP & 1))
    for (int e = lane; e < 10 * NBODY; e += 32) (&AT(float, crb_out, w, 0))[e] = sh[O_CRB + e];
  if (0)
#endif
#if RS
  {  // crb: the cinert range sums by doubling (the world body: its own)
    const int b = lane;
    const int n = b < NBODY ? (b == 0 ? 1 : AT1(int, body_subtreenum, b)) : 0;
    float v[10], S[10];
    for (int k = 0; k < 10; k++) v[k] = b < NBODY ? sh[O_CIN + 10 * b + k] : 0.f;
    RSUM(v, S, n, 10);
    __syncwarp();
    if (b < NBODY) {
      float* co = &AT(float, crb_out, w, b);
      for (int k = 0; k < 10; k++) {
        sh[O_CRB + 10 * b + k] = S[k];
        if (!(SKIP & 1)) co[k] = S[k];
      }
    }
  }
  if (0)
#endif
  for (int b = lane; b < NBODY; b += 32) {  // crb
    float crb[10];
    for (int k = 0; k < 10; k++) crb[k] = sh[O_CIN + 10 * b + k];
    if (b != 0) {
      const int n = AT1(int, body_subtreenum, b);
      for (int j = b + 1; j < b + n; j++)
#if SUM2  // (even offsets: 8-byte shared loads, the same sums in the same order)
        for (int k = 0; k < 10; k += 2) {
          const float2 x = *reinterpret_cast<const float2*>(&sh[O_CIN + 10 * j + k]);
          crb[k] += x.x;
          crb[k + 1] += x.y;
        }
#else
        for (int k = 0; k < 10; k++) crb[k] += sh[O_CIN + 10 * j + k];
#endif
    }
    float* co = &AT(float, crb_out, w, b);
    for (int k = 0; k < 10; k++) {
      sh[O_CRB + 10 * b + k] = crb[k];
      if (!(SKIP & 1)) co[k] = crb[k];
    }
  }
  __syncwarp();
  KMARK(6);
#if VEL
#if FTF && KW2  // (before cvel takes the inertial frames' space)
  FTF_WRENCH();
#endif
  // com_vel and rne (flg_acc = False), as smooth._velocity_fused: cvel / cacc down the tree (in the dead inertial
  // frame and joint scratch), body forces in place of cinert, qfrc_bias from their subtree sums
  {
    float* svel = sh + O_XIPOS;
    float* sacc = sh + O_VACC;
#if !KW2 && QVPF
#pragma unroll
    for (int r = 0; r < NVB_; r++)
      if (lane + 32 * r < NV_REAL) qv[lane + 32 * r] = qvpf[r];
#else
    for (int d = lane; d < NV_REAL; d += 32) qv[d] = AT(float, qvel_in, w, d);
#endif
    auto mcross = [](const float* u, const float* v, float* r) {  // math.motion_cross
      r[0] = u[1] * v[2] - u[2] * v[1]; r[1] = u[2] * v[0] - u[0] * v[2]; r[2] = u[0] * v[1] - u[1] * v[0];
      r[3] = (u[4] * v[2] - u[5] * v[1]) + (u[1] * v[5] - u[2] * v[4]);
      r[4] = (u[5] * v[0] - u[3] * v[2]) + (u[2] * v[3] - u[0] * v[5]);
      r[5] = (u[3] * v[1] - u[4] * v[0]) + (u[0] * v[4] - u[1] * v[3]);
    };
    if (lane == 0) {
      for (int k = 0; k < 6; k++) { svel[k] = 0.f; sacc[k] = 0.f; }
#if GRAV
      const float* g = &AT1(float, opt_gravity, w % opt_gravity.shape[0]);
      sacc[3] = -g[0]; sacc[4] = -g[1]; sacc[5] = -g[2];
#endif
#if VWRITE
      for (int k = 0; k < 6; k++) { (&AT(float, cvel_out, w, 0))[k] = svel[k]; (&AT(float, cacc_out, w, 0))[k] = sacc[k]; }
#endif
    }
    __syncwarp();
#if VPJ
    {  // lane b: its joints' increment, then the chain's sum by doubling (ancestors 1, 2, 4, .. levels up: io m._kin_aux)
      const int b = lane;
      const bool live = b > 0 && b < NBODY && o_lev[0] > 0;
      const unsigned anc = live ? (unsigned)ssched.data[4 * NBODY + b] : 0xffffffffu;
      const int pid = live ? o_pid[0] : 0;
      auto pjump = [&](float* v) {
#pragma unroll
        for (int st = 0; st < VPJ; st++) {
          const int src = (anc >> (8 * st)) & 255;
#pragma unroll
          for (int t = 0; t < 6; t++) {
            const float x = __shfl_sync(FULL, v[t], src & 31);
            if (src != 255) v[t] += x;
          }
        }
      };
      float V[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      if (live) {
        int dof = o_dofadr[0];
        for (int j = o_jntadr[0]; j < o_jntadr[0] + o_jntnum[0]; j++) {
          const int jt = j == o_jntadr[0] ? o_jtype[0] : AT1(int, jnt_type, j);
          const int nd = jt == J_FREE ? 6 : (jt == J_BALL ? 3 : 1);
          for (int k = 0; k < nd; k++) {
            const float* c = sh + O_CDOF + 6 * (dof + k);
            for (int t = 0; t < 6; t++) V[t] += c[t] * qv[dof + k];
          }
          dof += nd;
        }
      }
      pjump(V);
      // the parent's velocity (lane pid after the jumps), then the joints as the level loop does them
      float cv[6], ca[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, cdd[6];
      for (int t = 0; t < 6; t++) cv[t] = __shfl_sync(FULL, V[t], pid & 31);
      if (live) {
        if (pid == 0)
          for (int t = 0; t < 6; t++) cv[t] = 0.f;
        int dof = o_dofadr[0];
        for (int j = o_jntadr[0]; j < o_jntadr[0] + o_jntnum[0]; j++) {
          const int jt = j == o_jntadr[0] ? o_jtype[0] : AT1(int, jnt_type, j);
          const int nd = jt == J_FREE ? 6 : (jt == J_BALL ? 3 : 1);
          const int lin = jt == J_FREE ? 3 : 0;
          for (int k = 0; k < lin; k++) {
            const float* c = sh + O_CDOF + 6 * (dof + k);
            for (int t = 0; t < 6; t++) cv[t] += c[t] * qv[dof + k];
          }
          for (int k = lin; k < nd; k++) {
            mcross(cv, sh + O_CDOF + 6 * (dof + k), cdd);
            for (int t = 0; t < 6; t++) ca[t] += cdd[t] * qv[dof + k];
          }
          for (int k = lin; k < nd; k++) {
            const float* c = sh + O_CDOF + 6 * (dof + k);
            for (int t = 0; t < 6; t++) cv[t] += c[t] * qv[dof + k];
          }
          dof += nd;
        }
      }
      pjump(ca);
      float g0[6];
      for (int t = 0; t < 6; t++) g0[t] = sacc[t];  // (the world's: gravity)
      __syncwarp();
      if (live)
        for (int t = 0; t < 6; t++) { svel[6 * b + t] = cv[t]; sacc[6 * b + t] = g0[t] + ca[t]; }
#if CVELW  // (cvel for the contact rows' J qvel: island_cn.contact_jac_group)
      if (live)
        for (int t = 0; t < 6; t++) (&AT(float, cvel_out, w, b))[t] = cv[t];
#endif
      __syncwarp();
    }
    if (0)
#endif
    for (int lev = 1; lev < ((ABL & 1) ? 1 : nlevel); lev++) {
#pragma unroll
      for (int kk = 0; kk < NBK; kk++) {
        if (o_lev[kk] != lev) continue;
        const int b = lane + 32 * kk, pid = o_pid[kk];
        float cv[6], ca[6], cdd[6];
        for (int k = 0; k < 6; k++) { cv[k] = svel[6 * pid + k]; ca[k] = sacc[6 * pid + k]; }
        int dof = o_dofadr[kk];
        for (int j = o_jntadr[kk]; j < o_jntadr[kk] + o_jntnum[kk]; j++) {
          const int jt = j == o_jntadr[kk] ? o_jtype[kk] : AT1(int, jnt_type, j);  // (the first joint preloaded)
          const int nd = jt == J_FREE ? 6 : (jt == J_BALL ? 3 : 1);
          const int lin = jt == J_FREE ? 3 : 0;  // free: the translations first (no cdof_dot)
          for (int k = 0; k < lin; k++) {
            const float* c = sh + O_CDOF + 6 * (dof + k);
#if VWRITE
            for (int t = 0; t < 6; t++) (&AT(float, cdof_dot_out, w, dof + k))[t] = 0.f;
#endif
            for (int t = 0; t < 6; t++) cv[t] += c[t] * qv[dof + k];
          }
          for (int k = lin; k < nd; k++) {
            mcross(cv, sh + O_CDOF + 6 * (dof + k), cdd);
#if VWRITE
            for (int t = 0; t < 6; t++) (&AT(float, cdof_dot_out, w, dof + k))[t] = cdd[t];
#endif
            for (int t = 0; t < 6; t++) ca[t] += cdd[t] * qv[dof + k];
          }
          for (int k = lin; k < nd; k++) {
            const float* c = sh + O_CDOF + 6 * (dof + k);
            for (int t = 0; t < 6; t++) cv[t] += c[t] * qv[dof + k];
          }
          dof += nd;
        }
        for (int k = 0; k < 6; k++) { svel[6 * b + k] = cv[k]; sacc[6 * b + k] = ca[k]; }
#if VWRITE
        for (int k = 0; k < 6; k++) { (&AT(float, cvel_out, w, b))[k] = cv[k]; (&AT(float, cacc_out, w, b))[k] = ca[k]; }
#elif CVELW
        for (int k = 0; k < 6; k++) (&AT(float, cvel_out, w, b))[k] = cv[k];
#endif
      }
      __syncwarp();
    }
    for (int b = lane; b < ((ABL & 2) ? 0 : NBODY); b += 32) {  // body forces into the cinert slots
      const float* ci = sh + O_CIN + 10 * b;
      float* fo = sh + O_FRC + 10 * b;  // (one warp: in place of cinert)
      float f[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      if (b > 0) {
        float in[10];
        for (int k = 0; k < 10; k++) in[k] = ci[k];
        auto ivec = [&](const float* v, float* o) {  // math.inert_vec
          o[0] = in[0] * v[0] + in[3] * v[1] + in[4] * v[2] - in[8] * v[4] + in[7] * v[5];
          o[1] = in[3] * v[0] + in[1] * v[1] + in[5] * v[2] + in[8] * v[3] - in[6] * v[5];
          o[2] = in[4] * v[0] + in[5] * v[1] + in[2] * v[2] - in[7] * v[3] + in[6] * v[4];
          o[3] = in[8] * v[1] - in[7] * v[2] + in[9] * v[3];
          o[4] = in[6] * v[2] - in[8] * v[0] + in[9] * v[4];
          o[5] = in[7] * v[0] - in[6] * v[1] + in[9] * v[5];
        };
        const float* cv = svel + 6 * b;
        float ic[6];
        ivec(sacc + 6 * b, f);
        ivec(cv, ic);
        // math.motion_cross_force(cvel, I cvel)
        f[0] += (cv[1] * ic[2] - cv[2] * ic[1]) + (cv[4] * ic[5] - cv[5] * ic[4]);
        f[1] += (cv[2] * ic[0] - cv[0] * ic[2]) + (cv[5] * ic[3] - cv[3] * ic[5]);
        f[2] += (cv[0] * ic[1] - cv[1] * ic[0]) + (cv[3] * ic[4] - cv[4] * ic[3]);
        f[3] += cv[1] * ic[5] - cv[2] * ic[4];
        f[4] += cv[2] * ic[3] - cv[0] * ic[5];
        f[5] += cv[0] * ic[4] - cv[1] * ic[3];
      }
#if FTF  // (qfrc_smooth = ... - cdof . subtree sums of (f - wrench): J' xfrc_applied included)
      for (int k = 0; k < 6; k++) fo[k] = f[k] - wft[k];
#else
      for (int k = 0; k < 6; k++) fo[k] = f[k];
#endif
    }
    __syncwarp();
#if VWRITE
    for (int b = lane + 1; b < NBODY; b += 32) {  // cfrc_int: subtree sums
      float t6[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      for (int j = b; j < b + AT1(int, body_subtreenum, b); j++)
        T6ADD(t6, j);
      for (int k = 0; k < 6; k++) (&AT(float, cfrc_int_out, w, b))[k] = t6[k];
    }
    if (lane == 0) {
      float t6[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      for (int r = 1; r < NBODY; r += AT1(int, body_subtreenum, r))
        for (int j = r; j < r + AT1(int, body_subtreenum, r); j++)
          T6ADD(t6, j);
      for (int k = 0; k < 6; k++) (&AT(float, cfrc_int_out, w, 0))[k] = t6[k];
    }
#endif
#if RS
    float F6[6];  // (lane b: its subtree's force sum)
    {
      const int b = lane;
      const int n = b < NBODY ? AT1(int, body_subtreenum, b) : 0;
      float v[6];
      for (int k = 0; k < 6; k++) v[k] = b < NBODY ? sh[O_FRC + 10 * b + k] : 0.f;
      RSUM(v, F6, n, 6);
    }
#endif
#pragma unroll
    for (int d0 = 0; d0 < ((ABL & 4) ? 0 : NV_REAL); d0 += 32) {  // qfrc_bias = cdof . (subtree sum of the body forces)
      const int d = d0 + lane;
#if RS
      const int b = d < NV_REAL ? AT1(int, dof_bodyid, d) : 0;
      float t6[6];
      for (int k = 0; k < 6; k++) t6[k] = __shfl_sync(FULL, F6[k], b & 31);
      if (d >= NV_REAL) continue;
#else
      if (d >= NV_REAL) continue;
      const int b = AT1(int, dof_bodyid, d);
      float t6[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      for (int j = b; j < b + AT1(int, body_subtreenum, b); j++)
        T6ADD(t6, j);
#endif
      const float* c = sh + O_CDOF + 6 * d;
      const float bias = c[0] * t6[0] + c[1] * t6[1] + c[2] * t6[2] + c[3] * t6[3] + c[4] * t6[4] + c[5] * t6[5];
      rbias[d0 >> 5] = bias;  // (the force stage's lane for dof d is this one)
      if (!(SKIP & 64) || !FRC) AT(float, qfrc_bias_out, w, d) = bias;
    }
    __syncwarp();
  }
#endif

  KMARK(7);
#if FRC
  // actuation, passive forces and qfrc_smooth for the supported subset (kin_cn.frc_supported): joint transmissions on
  // hinge / slide joints, at most one actuator per joint, dyntype none, fixed gain, affine or no bias; dof springs on
  // hinge / slide joints, dof dampers; no gravcomp, tendons, plasticity (forward.fwd_actuation, passive.passive)
  {
#if COMPACT2  // (the actuator forces over the dead cinert / body forces)
    float* sAF = sh + O_CIN;
#else
    __shared__ float sAF[NU > 0 ? NU : 1];
#endif
    for (int a = lane; a < NU; a += 32) {
#if FPF
      const int dof = fpa_dof;
      const float gear = BAT(float, actuator_gear, a);
      const float len = fpa_q * gear, vel = gear * qv[dof];
#else
      const int jnt = (&AT1(int, actuator_trnid, a))[0];
      const int dof = AT1(int, jnt_dofadr, jnt), qa = AT1(int, jnt_qposadr, jnt);
      const float gear = BAT(float, actuator_gear, a);
      const float len = AT(float, qpos_in, w, qa) * gear, vel = gear * qv[dof];
#endif
      if (!(SKIP & 16)) {
      AT(float, actuator_length_out, w, a) = len;
      }
      if (!(SKIP & 64)) {
        AT(int, moment_rownnz_out, w, a) = 1;
        AT(int, moment_rowadr_out, w, a) = a;
        AT(int, moment_colind_out, w, a) = dof;
        AT(float, actuator_moment_out, w, a) = gear;
      }
      if (!(SKIP & 16)) {
      AT(float, actuator_velocity_out, w, a) = vel;
      }
      float force = 0.f;
#if ACT
#if FPF
      const int ua = fpa_ua;
      float c = fpa_c;
#else
      const int ua = AT1(int, actuator_ctrladr, a);
      float c = AT(float, ctrl_in, w, ua);
#endif
#if CLAMPCTRL
      if (AT1(bool, actuator_ctrllimited, ua)) {
        const float* cr = &BAT(float, actuator_ctrlrange, ua);
        c = fminf(fmaxf(c, cr[0]), cr[1]);
      }
#endif
      const float* gp = &BAT(float, actuator_gainprm, a);
      float bias = 0.f;
      if (AT1(int, actuator_biastype, a) == B_AFFINE) {
        const float* bp = &BAT(float, actuator_biasprm, a);
        bias = bp[0] + bp[1] * len + bp[2] * vel;
      }
      force = gp[0] * c + bias;
      if (AT1(bool, actuator_forcelimited, a)) {
        const float* fr = &BAT(float, actuator_forcerange, a);
        force = fminf(fmaxf(force, fr[0]), fr[1]);
      }
#endif
      if (!(SKIP & 16)) AT(float, actuator_force_out, w, a) = force;  // (lean: nothing reads it)
      sAF[a] = force;
    }
    __syncwarp();
#pragma unroll
    for (int kd = 0; kd < NVB_; kd++) {
      const int d = lane + 32 * kd;
      if (d >= NV_REAL) continue;
#if FPF && PACK
      const int pk = fpd_pk[kd], jnt = pk & 255, act = ((pk >> 16) & 255) - 2;
#elif PACK  // (io: m._kin_pack, in dof_jntid's place)
      const int pk = AT1(int, dof_jntid, d), jnt = pk & 255, act = ((pk >> 16) & 255) - 2;
#else
      const int jnt = AT1(int, dof_jntid, d), act = AT1(int, jnt_actuatorid, jnt);
#endif
      float qa = 0.f, idg = 0.f;  // idg: implicitfast's diagonal (h idg on M's), see IDIAG
#if ACT
#if PACK
      const int ja = ((pk >> 8) & 255) - 1;
#else
      const int ja = AT1(int, jnt_act, jnt);  // (jnt_actuatorid: only actuators with damping / armature)
#endif
      if (ja >= 0) qa = BAT(float, actuator_gear, ja) * sAF[ja];
      const float qa0 = qa;
      if (AT1(bool, jnt_actfrclimited, jnt)) {
        const float* fr = &BAT(float, jnt_actfrcrange, jnt);
        qa = fminf(fmaxf(qa, fr[0]), fr[1]);
        if (qa0 <= fr[0] || qa0 >= fr[1]) idg = 1.f;  // (clamped: no velocity derivative)
      }
      if (ja >= 0 && idg == 0.f) {  // - gear^2 (the bias' velocity term), as the vel_deriv loop below
        float vd = AT1(int, actuator_biastype, ja) == B_AFFINE ? (&BAT(float, actuator_biasprm, ja))[2] : 0.f;
        if (vd != 0.f && AT1(bool, actuator_forcelimited, ja)) {
          const float* fr = &BAT(float, actuator_forcerange, ja);
          if (sAF[ja] <= fr[0] || sAF[ja] >= fr[1]) vd = 0.f;
        }
        const float g = BAT(float, actuator_gear, ja);
        idg = -g * g * vd;
      } else {
        idg = 0.f;
      }
#endif
      if (!(SKIP & 16)) {
      AT(float, qfrc_actuator_out, w, d) = qa;
      }
      float damper = 0.f, spring = 0.f;
#if DAMPER
      float damping = BAT(float, dof_damping, d), p0 = (&BAT(float, dof_dampingpoly, d))[0], p1 = (&BAT(float, dof_dampingpoly, d))[1];
      if (act >= 0) {
        const float g = BAT(float, actuator_gear, act), g2 = g * g;
        damping += BAT(float, actuator_damping, act) * g2;
        p0 += (&BAT(float, actuator_dampingpoly, act))[0] * g2;
        p1 += (&BAT(float, actuator_dampingpoly, act))[1] * g2;
      }
      if (damping != 0.f || p0 != 0.f || p1 != 0.f) {
        const float v = qv[d], x = fabsf(v);
        damper = -v * (damping + p0 * x + p1 * x * x);
        idg += damping + 2.f * p0 * x + 3.f * p1 * x * x;
      }
#endif
      if (idiag_out.data) AT(float, idiag_out, w, d) = idg;
#if SPRING
#if FPF
      const int jt = fpd_jt[kd];
#else
      const int jt = AT1(int, jnt_type, jnt);
#endif
      if (jt == J_HINGE || jt == J_SLIDE) {
        const float st = BAT(float, jnt_stiffness, jnt), s0 = (&BAT(float, jnt_stiffnesspoly, jnt))[0], s1 = (&BAT(float, jnt_stiffnesspoly, jnt))[1];
        if (st != 0.f || s0 != 0.f || s1 != 0.f) {
          const int qa2 = AT1(int, jnt_qposadr, jnt);
#if FPF
          const float fdif = fpd_q[kd] - BAT(float, qpos_spring, qa2);
#else
          const float fdif = AT(float, qpos_in, w, qa2) - BAT(float, qpos_spring, qa2);
#endif
          spring = -fdif * (st + s0 * fdif + s1 * fdif * fdif);
        }
      }
#endif
      if (!(SKIP & 16)) {
      AT(float, qfrc_damper_out, w, d) = damper;
      AT(float, qfrc_spring_out, w, d) = spring;
      }
#if GRAV
      if (!(SKIP & 16)) {
      AT(float, qfrc_gravcomp_out, w, d) = 0.f;
      }
#endif
      const float passive = spring + damper;
      if (!(SKIP & 16)) {
      AT(float, qfrc_passive_out, w, d) = passive;
      }
#if KW2  // (the bias comes later on this warp)
      rpre[kd] = passive + qa + AT(float, qfrc_applied_in, w, d);
#else
      AT(float, qfrc_smooth_out, w, d) = passive - rbias[kd] + qa + AT(float, qfrc_applied_in, w, d);
#endif
    }
    __syncwarp();
#if ACT
    for (int a = lane; a < NU; a += 32) {  // derivative._qderiv_actuator_passive_vel (fixed gain: the bias' velocity term)
      float vd = AT1(int, actuator_biastype, a) == B_AFFINE ? (&BAT(float, actuator_biasprm, a))[2] : 0.f;
      if (vd != 0.f && AT1(bool, actuator_forcelimited, a)) {
        const float* fr = &BAT(float, actuator_forcerange, a);
        if (sAF[a] <= fr[0] || sAF[a] >= fr[1]) vd = 0.f;
      }
      const int jnt = (&AT1(int, actuator_trnid, a))[0];
      if (vd != 0.f && AT1(bool, jnt_actfrclimited, jnt)) {
        const float* fr = &BAT(float, jnt_actfrcrange, jnt);
        const float qa = BAT(float, actuator_gear, a) * sAF[a];  // (the joint's only actuator; clamped at a bound iff this is)
        if (qa <= fr[0] || qa >= fr[1]) vd = 0.f;
      }
      if (!(SKIP & 64)) AT(float, vel_deriv_out, w, a) = vd;
    }
#endif
  }
#endif
  KMARK(8);
  // M: F_i = crb cdof_i per dof and the diagonal, then the other entries one per lane
#if MONE
#if COMPACT2  // (the diagonal in registers: lane d % 32, broadcast by shuffle in the in-order pass)
  float dg0 = 0.f, dg1 = 0.f;
#define sMd_SET(d, v) do { if ((d) < 32) dg0 = (v); else dg1 = (v); } while (0)
#else
  __shared__ float sMd[NV];
#define sMd_SET(d, v) (sMd[d] = (v))
#endif
#endif
  for (int d = lane; d < NV_REAL; d += 32) {
    const float* i = sh + O_CRB + 10 * AT1(int, dof_bodyid, d);
    const float* v = sh + O_CDOF + 6 * d;
    float f[6];
    f[0] = i[0] * v[0] + i[3] * v[1] + i[4] * v[2] - i[8] * v[4] + i[7] * v[5];
    f[1] = i[3] * v[0] + i[1] * v[1] + i[5] * v[2] + i[8] * v[3] - i[6] * v[5];
    f[2] = i[4] * v[0] + i[5] * v[1] + i[2] * v[2] - i[7] * v[3] + i[6] * v[4];
    f[3] = i[8] * v[1] - i[7] * v[2] + i[9] * v[3];
    f[4] = i[6] * v[2] - i[8] * v[0] + i[9] * v[4];
    f[5] = i[7] * v[0] - i[6] * v[1] + i[9] * v[5];
    for (int k = 0; k < 6; k++) sh[O_F + 6 * d + k] = f[k];
    // armature (util_misc.dof_armature_total)
#if PACK == 2  // (the total armature in dof_armature's place, the diagonal's address in M_rownnz's)
    AT(float, M_out, w, AT1(int, M_rownnz, d)) = BAT(float, dof_armature, d) + (v[0] * f[0] + v[1] * f[1] + v[2] * f[2] + v[3] * f[3] + v[4] * f[4] + v[5] * f[5]);
  }
#else
#if PACK
    const int pk = AT1(int, dof_jntid, d), jn = pk & 255, act = ((pk >> 16) & 255) - 2;
#else
    const int jn = AT1(int, dof_jntid, d), act = AT1(int, jnt_actuatorid, jn);
#endif
    float arm = 0.f;
    if (act >= 0) {
      float g = AT(float, actuator_gear, w % actuator_gear.shape[0], act);
      arm = AT(float, actuator_armature, w % actuator_armature.shape[0], act) * g * g;
    } else if (act < -1) {
      for (int k = 0; k < actuator_trntype.shape[0]; k++) {
        int tt = AT1(int, actuator_trntype, k);
        if (AT1(int, actuator_trnid, k) != jn || !(tt == TRN_JOINT || tt == TRN_JOINTINPARENT)) continue;
        float g = AT(float, actuator_gear, w % actuator_gear.shape[0], k);
        arm += AT(float, actuator_armature, w % actuator_armature.shape[0], k) * g * g;
      }
    }
    float dot = v[0] * f[0] + v[1] * f[1] + v[2] * f[2] + v[3] * f[3] + v[4] * f[4] + v[5] * f[5];
#if MONE  // (the diagonal into the single in-order pass below: whole sectors, each written once)
    sMd_SET(d, (BAT(float, dof_armature, d) + arm) + dot);
#elif PACK
    AT(float, M_out, w, AT1(int, M_rownnz, d)) = (BAT(float, dof_armature, d) + arm) + dot;
#else
    AT(float, M_out, w, AT1(int, M_rowadr, d) + AT1(int, M_rownnz, d) - 1) = (BAT(float, dof_armature, d) + arm) + dot;
#endif
  }
#endif
  __syncwarp();
#if COMPACT2
  for (int mb = 0; mb < M_colind.shape[0]; mb += 32) {  // (uniform trip count: the diagonal shuffles)
    const int madr = mb + lane, inb = madr < M_colind.shape[0];
#if PACK
    const int mp = inb ? AT1(int, M_hinit_i, madr) : 0, mi = mp & 255, mj = mp >> 8;
#else
    const int mi = inb ? AT1(int, M_hinit_i, madr) : 0, mj = inb ? AT1(int, M_colind, madr) : 0;
#endif
    const float d0 = __shfl_sync(FULL, dg0, mi & 31), d1 = __shfl_sync(FULL, dg1, mi & 31);
    if (!inb) continue;
#elif MPF && defined(SH0_M_colind) && PACK  // (every round's entry pair loaded up front, all in flight)
  constexpr int NMR = (SH0_M_colind + 31) / 32;
  int mpr[NMR];
#pragma unroll
  for (int r = 0; r < NMR; r++) mpr[r] = lane + 32 * r < SH0_M_colind ? AT1(int, M_hinit_i, lane + 32 * r) : 0;
#pragma unroll
  for (int r = 0; r < NMR; r++) {
    const int madr = lane + 32 * r;
    if (madr >= SH0_M_colind) break;
    const int mp = mpr[r], mi = mp & 255, mj = mp >> 8;
#else
  for (int madr = lane; madr < M_colind.shape[0]; madr += 32) {
#if PACK
    const int mp = AT1(int, M_hinit_i, madr), mi = mp & 255, mj = mp >> 8;
#else
    const int mi = AT1(int, M_hinit_i, madr), mj = AT1(int, M_colind, madr);
#endif
#endif
    if (mj != mi) {
      const float* a = sh + O_CDOF + 6 * mj;
      const float* f = sh + O_F + 6 * mi;
      STK(2, &AT(float, M_out, w, madr), a[0] * f[0] + a[1] * f[1] + a[2] * f[2] + a[3] * f[3] + a[4] * f[4] + a[5] * f[5]);
    }
#if COMPACT2
    else STK(2, &AT(float, M_out, w, madr), mi < 32 ? d0 : d1);
#elif MONE
    else STK(2, &AT(float, M_out, w, madr), sMd[mi]);
#endif
  }
}
#endif

KMARK(9);
#if GEOMMODE == 2
// (geom frames: a concurrent geoms-only kernel, smooth.split_collision)
#elif FLATW && WITH_COM
// geom frames, all geoms (a static geom's is its own value again): quaternions as one float4 store each, positions
// staged in the dead joint scratch and copied flat (whole sectors)
{
#if defined(ST1_geom_xpos_out) && ST1_geom_xpos_out == 16ll  // (padded to 16 bytes: io MJW_PAD, one store each)
  const bool stage = false;
#define PADXPOS 1
#else
  const bool stage = 3 * ngeom <= 6 * NJNT;
#define PADXPOS 0
#endif
  __syncwarp();
  for (int g = lane; g < ngeom; g += 32) {
    const int b = AT1(int, geom_bodyid, g);
    float p[3], q[4];
    rot(sQ + 4 * b, &BAT(float, geom_pos, g), p);
    p[0] += sP[3 * b]; p[1] += sP[3 * b + 1]; p[2] += sP[3 * b + 2];
    qmul(sQ + 4 * b, &BAT(float, geom_quat, g), q);
    if (PADXPOS) *(float4*)&AT(float, geom_xpos_out, w, g) = make_float4(p[0], p[1], p[2], 0.f);
    else if (stage) st3(sh + O_XANC + 3 * g, p);
    else st3(&AT(float, geom_xpos_out, w, g), p);
    *(float4*)&AT(float, geom_xquat_out, w, g) = make_float4(q[0], q[1], q[2], q[3]);
  }
  if (stage) {
    __syncwarp();
    for (int e = lane; e < 3 * ngeom; e += 32) STK(4, &(&AT(float, geom_xpos_out, w, 0))[e], sh[O_XANC + e]);
  }
}
#else
for (int g = lane; g < ngeom; g += 32) {  // geom frames (bodies that move)
  const int b = AT1(int, geom_bodyid, g);
  if (AT1(int, body_weldid, b) != 0 || AT1(int, body_mocapid, AT1(int, body_rootid, b)) != -1) {
    float p[3], q[4];
    rot(sQ + 4 * b, &BAT(float, geom_pos, g), p);
    p[0] += sP[3 * b]; p[1] += sP[3 * b + 1]; p[2] += sP[3 * b + 2];
    qmul(sQ + 4 * b, &BAT(float, geom_quat, g), q);
    st3(&AT(float, geom_xpos_out, w, g), p);
    st4(&AT(float, geom_xquat_out, w, g), q);
  }
}
#endif
#if SITES
for (int s = lane; s < nsite; s += 32) {  // site frames
  const int b = AT1(int, site_bodyid, s);
  float p[3], q[4];
  rot(sQ + 4 * b, &BAT(float, site_pos, s), p);
  p[0] += sP[3 * b]; p[1] += sP[3 * b + 1]; p[2] += sP[3 * b + 2];
  qmul(sQ + 4 * b, &BAT(float, site_quat, s), q);
  st3(&AT(float, site_xpos_out, w, s), p);
  st4(&AT(float, site_xquat_out, w, s), q);
}
#endif
KMARK(10);
#if ROWS
// constraint rows ahead of the contacts (kin_cn.rows_supported): the counters, then dof friction and hinge / slide limit
// rows in that order (constraint._friction_dof, _limit_slide_hinge); every lane walks the active rows in the same
// order, as the kernels' atomics would book them
{
  const float dt = AT1(float, opt_timestep, w % opt_timestep.shape[0]);
  auto kbimp = [&](const float* sr, const float* si, float pos, float& k, float& b, float& imp) {
    float timeconst = sr[0];
    if (!(r_disableflags & DSBL_REFSAFE)) timeconst = fmaxf(timeconst, 2.f * dt);
    const float dmin = fminf(fmaxf(si[0], MINIMP), MAXIMP), dmax = fminf(fmaxf(si[1], MINIMP), MAXIMP);
    const float width = fmaxf(MINVAL, si[2]), mid = fminf(fmaxf(si[3], MINIMP), MAXIMP), power = fmaxf(1.f, si[4]);
    const float dmax_sq = dmax * dmax;
    k = sr[0] <= 0.f ? -sr[0] / fmaxf(MINVAL, dmax_sq) : 1.f / fmaxf(MINVAL, dmax_sq * timeconst * timeconst * sr[1] * sr[1]);
    b = sr[1] <= 0.f ? -sr[1] / fmaxf(MINVAL, dmax) : 2.f / fmaxf(MINVAL, dmax * timeconst);
    const float x = fabsf(pos) / width;
    if (dmin == dmax || si[2] <= MINVAL) imp = 0.5f * (dmin + dmax);
    else if (x <= 0.f) imp = dmin;
    else if (x >= 1.f) imp = dmax;
    else if (power == 1.f) imp = dmin + x * (dmax - dmin);
    else if (x <= mid) imp = fminf(fmaxf(dmin + (1.f / powf(mid, power - 1.f)) * powf(x, power) * (dmax - dmin), dmin), dmax);
    else imp = fminf(fmaxf(dmin + (1.f - (1.f / powf(1.f - mid, power - 1.f)) * powf(1.f - x, power)) * (dmax - dmin), dmin), dmax);
  };
  int nefc = 0, nnz = 0, nf = 0, nl = 0;
  // book the rows of the active lanes (bits) in lane order; this lane's row: efcid (-1: dropped), rowadr
  auto book = [&](unsigned bits, int& cnt, int& efcid, int& rowadr) {
    efcid = -1;
    rowadr = 0;
    for (; bits; bits &= bits - 1) {
      const int l = __ffs(bits) - 1;
      int ra = 0;
      bool ok = true;
      if (r_njmax - nefc > 0) {  // (_reserve_efc_nnz: storage for rows below njmax)
        ra = nnz;
        nnz += 1;
        if (ra + 1 > r_njmax_nnz) ok = false;
      }
      if (!ok) continue;
      cnt++;
      const int e = nefc++;
      if (l == lane && e < r_njmax) { efcid = e; rowadr = ra; }
    }
  };
#if RFRIC
#if LPF
#pragma unroll
#endif
  for (int d0 = 0; d0 < NV_REAL; d0 += 32) {
    const int d = d0 + lane;
#if LPF
    const float fl = lpfl[d0 / 32];
#else
    const float fl = d < NV_REAL ? BAT(float, dof_frictionloss, d) : 0.f;
#endif
    int efcid, rowadr;
    book(__ballot_sync(FULL, fl > 0.f), nf, efcid, rowadr);
    if (d < NV_REAL && !(SKIP & 64)) AT(int, dof_frictionadr_out, w, d) = efcid;
    if (efcid >= 0) {
      AT(int, efc_J_rownnz_out, w, efcid) = 1;
      AT(int, efc_J_rowadr_out, w, efcid) = rowadr;
      *(int*)((char*)efc_J_colind_out.data + (size_t)w * efc_J_colind_out.strides[0] + (size_t)rowadr * efc_J_colind_out.strides[2]) = d;
      *(float*)((char*)efc_J_out.data + (size_t)w * efc_J_out.strides[0] + (size_t)rowadr * efc_J_out.strides[2]) = 1.f;
      const float vel = AT(float, qvel_in, w, d);
      float k, b, imp;
      kbimp(&BAT(float, dof_solref, d), &BAT(float, dof_solimp, d), 0.f, k, b, imp);
      const float invw = BAT(float, dof_invweight0, d);
      AT(float, efc_D_out, w, efcid) = 1.f / fmaxf(invw * (1.f - imp) / imp, MINVAL);
      AT(float, efc_aref_out, w, efcid) = -b * vel;  // (friction: no stiffness)
      AT(float, efc_vel_out, w, efcid) = vel;
      AT(float, efc_pos_out, w, efcid) = 0.f;
      AT(float, efc_margin_out, w, efcid) = 0.f;
      AT(float, efc_frictionloss_out, w, efcid) = fl;
      AT(int, efc_type_out, w, efcid) = T_FRICDOF;
      AT(int, efc_id_out, w, efcid) = d;
    }
  }
#endif
#if RLIM
  // (as constraint._limit_slide_hinge: one row per side within the margin, lower side first; both when the range
  // is narrower than twice the margin)
  for (int j0 = 0; j0 < jnt_limited_slide_hinge_adr.shape[0]; j0 += 32) {
    const int jl = j0 + lane;
    int jnt = 0;
    float dmn = 0.f, dmx = 0.f, mg = 0.f;
    bool lower = false, upper = false;
#if LPF
    if (j0 == 0) {
      if (jl < jnt_limited_slide_hinge_adr.shape[0]) {
        jnt = lpj;
        mg = lpm;
        dmn = lpq - lpr0;
        dmx = lpr1 - lpq;
        lower = dmn < mg;
        upper = dmx < mg;
      }
    } else
#endif
    if (jl < jnt_limited_slide_hinge_adr.shape[0]) {
      jnt = AT1(int, jnt_limited_slide_hinge_adr, jl);
      const float* rg = &BAT(float, jnt_range, jnt);
      const float q = AT(float, qpos_in, w, AT1(int, jnt_qposadr, jnt));
      mg = BAT(float, jnt_margin, jnt);
      dmn = q - rg[0];
      dmx = rg[1] - q;
      lower = dmn < mg;
      upper = dmx < mg;
    }
    const int nrow = (int)lower + (int)upper;
    int efc2[2] = {-1, -1}, adr2[2] = {0, 0};
    for (unsigned bits = __ballot_sync(FULL, nrow > 0); bits; bits &= bits - 1) {  // (book's order, per joint)
      const int l = __ffs(bits) - 1;
      const int nl_ = __shfl_sync(FULL, nrow, l);
      for (int k = 0; k < nl_; k++) {
        int ra = 0;
        bool ok = true;
        if (r_njmax - nefc > 0) {  // (_reserve_efc_nnz: storage for rows below njmax)
          ra = nnz;
          nnz += 1;
          if (ra + 1 > r_njmax_nnz) ok = false;
        }
        if (!ok) continue;
        nl++;
        const int e = nefc++;
        if (l == lane && e < r_njmax) { efc2[k] = e; adr2[k] = ra; }
      }
    }
    for (int k = 0; k < nrow; k++) {
      const int efcid = efc2[k], rowadr = adr2[k];
      if (efcid < 0) continue;
      const bool lo = lower && k == 0;
      const float J = lo ? 1.f : -1.f;
      const float pos = (lo ? dmn : dmx) - mg;
      const int dof = AT1(int, jnt_dofadr, jnt);
      AT(int, efc_J_rownnz_out, w, efcid) = 1;
      AT(int, efc_J_rowadr_out, w, efcid) = rowadr;
      *(int*)((char*)efc_J_colind_out.data + (size_t)w * efc_J_colind_out.strides[0] + (size_t)rowadr * efc_J_colind_out.strides[2]) = dof;
      *(float*)((char*)efc_J_out.data + (size_t)w * efc_J_out.strides[0] + (size_t)rowadr * efc_J_out.strides[2]) = J;
      const float vel = J * AT(float, qvel_in, w, dof);
      float k_, b, imp;
      kbimp(&BAT(float, jnt_solref, jnt), &BAT(float, jnt_solimp, jnt), pos, k_, b, imp);
      const float invw = BAT(float, dof_invweight0, dof);
      AT(float, efc_D_out, w, efcid) = 1.f / fmaxf(invw * (1.f - imp) / imp, MINVAL);
      AT(float, efc_aref_out, w, efcid) = -k_ * imp * pos - b * vel;
      AT(float, efc_vel_out, w, efcid) = vel;
      AT(float, efc_pos_out, w, efcid) = pos + mg;
      AT(float, efc_margin_out, w, efcid) = mg;
      AT(float, efc_frictionloss_out, w, efcid) = 0.f;
      AT(int, efc_type_out, w, efcid) = T_LIMJNT;
      AT(int, efc_id_out, w, efcid) = jnt;
    }
  }
#endif
  if (lane == 0) {
    AT1(int, ne_out, w) = 0;
    AT1(int, nf_out, w) = nf;
    AT1(int, nl_out, w) = nl;
    AT1(int, nefc_out, w) = nefc;
    AT1(int, jtdaj_nblock_out, w) = 0;
    AT1(int, efc_nnz_out, w) = nnz;
    if (hcount_out.data) AT1(int, hcount_out, w) = 0;
  }
}
#endif
__syncwarp();
KMARK(11);
#if PERSIST
__syncthreads();
}
#endif
"""


# experiment: two warps per world up to this many worlds per SM (-1: all on Blackwell, else 32; measured on
# L40S and RTX PRO 6000 Blackwell: above 32 worlds per SM it costs 1-2% on the one and saves 3-5% on the other)
_KW2 = float(os.environ.get("MJW_KIN_KW2", "-1"))
_PERSIST = int(os.environ.get("MJW_KIN_PERSIST", "0"))  # experiment: persistent warps, this many blocks per SM


_PACK = os.environ.get("MJW_KIN_PACK", "1") == "1"  # experiment


def pack_level(m) -> int:
  """kin_cn PACK: 0 off, 1 packed indices, 2 also the total armature (io: m._kin_pack)."""
  p = getattr(m, "_kin_pack", None)
  if not _PACK or p is None:
    return 0
  return 2 if p[3] is not None else 1


_L2HINT = int(os.environ.get("MJW_KIN_L2HINT", "7"))  # experiment: bits as the L2HINT define
_L2HINT_FRAC = float(os.environ.get("MJW_KIN_L2HINT_FRAC", "0.35"))  # experiment: of the L2 (more displaces others)


_L2 = {}


def _l2_size(dev) -> int:
  """The device's L2 bytes (driver attribute 38), 0 if unknown."""
  if dev.ordinal not in _L2:
    import ctypes  # noqa: PLC0415

    v = ctypes.c_int(0)
    try:
      cu = ctypes.CDLL("libcuda.so.1")
      h = ctypes.c_int(0)
      if cu.cuDeviceGet(ctypes.byref(h), dev.ordinal) == 0:
        cu.cuDeviceGetAttribute(ctypes.byref(v), 38, h)
    except OSError:
      pass
    _L2[dev.ordinal] = v.value
  return _L2[dev.ordinal]


def l2hint(m, d) -> int:
  """kin_cn L2HINT bits whose hinted data per substep fits a fraction of the L2."""
  dev = d.qpos.device
  if not _L2HINT or not dev.is_cuda or dev.arch < 80:
    return 0
  l2 = _l2_size(dev)
  per = {1: 4 * (6 * m.nv + 3 * m.nbody), 2: 4 * m.nM, 4: 4 * 3 * m.ngeom}
  bits, tot = 0, 0
  for b in (1, 2, 4):
    if _L2HINT & b and tot + per[b] * d.nworld <= _L2HINT_FRAC * l2:
      bits |= b
      tot += per[b] * d.nworld
  return bits


_BAKE = os.environ.get("MJW_KIN_BAKE", "1") == "1"  # experiment


def layout_of(kernel, args) -> tuple:
  """(name, shape, strides) of every array argument, for _bake (None arrays: zeros)."""
  out = []
  for a, v in zip(kernel.adj.args, args):
    if isinstance(v, wp.array):
      sh, st = tuple(v.shape) + (0,) * (4 - v.ndim), tuple(v.strides) + (0,) * (4 - v.ndim)
      out.append((a.label, sh, st, v.ptr if _BAKE_PTR else None))
    elif v is None and hasattr(a.type, "ndim"):
      out.append((a.label, (0, 0, 0, 0), (0, 0, 0, 0)))
  return tuple(out)


_BAKE_PTR = os.environ.get("MJW_BAKE_PTR", "1") == "1"  # experiment: data pointers as constants too


def _bake(src: str, layout) -> str:
  """Array shapes and strides as compile-time constants: only the data pointers are read from the parameters."""
  defs = []
  ptrs = []
  for e in layout:
    name, sh, st = e[:3]
    for k in range(4):
      defs.append(f"#define SH{k}_{name} {sh[k]}")
      defs.append(f"#define ST{k}_{name} {st[k]}ll")
    if len(e) > 3 and e[3] is not None:  # (BAKE_PTR: the data pointer too; no parameter loads)
      defs.append(f"#define DP_{name} ((decltype({name}.data)){e[3]}ull)")
      ptrs.append(name)
    else:
      defs.append(f"#define DP_{name} ({name}.data)")
  if _BAKE_PTR:
    src = re.sub(r"\(a\)\.data\b", r"DP_##a", src)
  if ptrs:
    src = re.sub(r"\b(" + "|".join(ptrs) + r")\.data\b", r"DP_\1", src)
  src = re.sub(r"\(a\)\.strides\[(\d)\]", r"ST\1_##a", src)  # (in the access macros)
  src = re.sub(r"\(a\)\.shape\[(\d)\]", r"SH\1_##a", src)
  src = re.sub(r"\b([A-Za-z_]\w*)\.shape\[(\d)\]", r"SH\2_\1", src)
  src = re.sub(r"\b([A-Za-z_]\w*)\.strides\[(\d)\]", r"ST\2_\1", src)
  return "\n".join(defs) + "\n" + src


def persist_grid(d) -> int:
  """Blocks of the persistent kinematics kernel (0: one per world)."""
  if not _PERSIST or not d.qpos.device.is_cuda:
    return 0
  g = _PERSIST * d.qpos.device.sm_count
  return g if g < d.nworld else 0


_KW2_MINB = int(os.environ.get("MJW_KIN_KW2_MINB", "14"))  # experiment: __launch_bounds__ min blocks per SM


_WPB_ENV = os.environ.get("MJW_KIN_WPB")
_MINB = int(os.environ.get("MJW_KIN_MINB", "0"))  # experiment: __launch_bounds__ resident warps per SM


def wpb_of(d, frc: bool, nbody: int = 0) -> int:
  """Worlds per block (solver_fused.blk_wpb); one with two warps per world or persistent warps."""
  from mujoco_warp._src import solver_fused  # noqa: PLC0415

  if kw2_on(d, frc) or persist_grid(d):
    return 1
  if _WPB_ENV is not None:
    return int(_WPB_ENV)
  # (sm_120: 4 worlds per block, past its 24 resident blocks: humanoid -1.5%, apollo -2.8%; s1's 64 bodies +3.4%)
  small = nbody <= int(os.environ.get("MJW_KIN_WPB4_NBODY", "36"))  # (myoarm 40: +0.7%)
  return 4 if d.qpos.device.is_cuda and d.qpos.device.arch >= 120 and small else solver_fused.blk_wpb(d.qpos.device)


def kw2_on(d, frc: bool) -> bool:
  dev = d.qpos.device
  if not (frc and dev.is_cuda):
    return False
  # (two warps per world only while the worlds leave SMs idle: RTX PRO 6000 at 8192 worlds, one warp is 7-13%
  # faster on the G1s and multi-humanoids)
  lim = _KW2 if _KW2 >= 0 else 32.0
  return d.nworld <= lim * dev.sm_count


_COMPACT = os.environ.get("MJW_KIN_COMPACT", "1") == "1"  # experiment


_COMPACT2 = os.environ.get("MJW_KIN_COMPACT2", "0") == "1"  # experiment (16 blocks per SM, slower than 15)
_MONE = os.environ.get("MJW_KIN_MONE", "1") == "1"


_WPB_DECLS = (  # (the per-world shared arrays: a slice per warp when blocks hold several worlds)
  ("__shared__ float sP[3 * NBODY], sQ[4 * NBODY];", (("sP", "3 * NBODY"), ("sQ", "4 * NBODY")), ""),
  ("__shared__ float qv[NV];", (("qv", "NV"),), ""),
  ("__shared__ __align__(16) float sh[NSH];", (("sh", "(NSH + 3) / 4 * 4"),), "__align__(16) "),
  ("__shared__ float sAF[NU > 0 ? NU : 1];", (("sAF", "NU > 0 ? NU : 1"),), ""),
  ("__shared__ float sMd[NV];", (("sMd", "NV"),), ""),
)


def _wpb_src(src: str, wpb: int) -> str:
  """wpb worlds per block, one warp each: every shared array a [wpb] slice by warp."""
  for decl, arrs, align in _WPB_DECLS:
    if decl not in src:
      continue
    new = " ".join(f"__shared__ {align}float {n}_wpb[{wpb}][{size}];" for n, size in arrs)
    new += " " + " ".join(f"float* const {n} = {n}_wpb[threadIdx.x >> 5];" for n, _ in arrs)
    src = src.replace(decl, new)
  return src


def _compact_src(src: str) -> str:
  """One warp, compact shared layout: M right after crb (crb then dead before the velocity stage reuses its space)."""
  i6, i7, i8, i9 = (src.index(k) for k in ("  KMARK(6);", "  KMARK(7);", "  KMARK(8);", "KMARK(9);"))
  vel, frc, mm = src[i6:i7], src[i7:i8], src[i8:i9]
  tail = "}\n#endif\n"
  body = mm.rstrip()
  assert body.endswith(tail.rstrip())
  body = body[: -len(tail.rstrip())] + "\n"
  return src[:i6] + body + vel + frc + tail + "\n" + src[i9:]


def _kw2_src(src: str) -> str:
  """Two warps per world: warp 0 frames, crb, M, geoms; warp 1 forces, rows, then com_vel / rne."""
  cut = [
    src.index(k)
    for k in (
      "KMARK(1);",
      "  KMARK(5);",
      "  KMARK(6);",
      "  KMARK(7);",
      "  KMARK(8);",
      "KMARK(9);",
      "KMARK(10);",
      "__syncwarp();\nKMARK(11);",
    )
  ]
  p0, chain, crb, vel, frc, mm, geoms, rows, end = (src[a:b] for a, b in zip([0] + cut, cut + [len(src)]))
  opened = "#if WITH_COM\n{\n"
  assert chain.count(opened) == 1 and mm.rstrip().endswith("}\n#endif")
  chain = chain.replace(opened, "")  # (WITH_COM: the stage block's scope spans both warps' parts)
  mm = mm.rstrip()[: -len("}\n#endif")] + "\n"
  qv = "for (int d = lane; d < NV_REAL; d += 32) qv[d] = AT(float, qvel_in, w, d);\n__syncwarp();\n"
  smooth = "for (int d = lane; d < NV_REAL; d += 32) AT(float, qfrc_smooth_out, w, d) = rpre[d >> 5] - rbias[d >> 5];\n"
  return (
    p0
    + "if (warp == 0) {\n"
    + chain
    + "} else {\n"
    + qv
    + frc
    + rows
    + "}\n__syncthreads();\n"
    + "if (warp == 0) {\n"
    + crb
    + mm
    + geoms
    + "} else {\n"
    + vel
    + smooth
    + "}\n"
    + end
  )


@cache_kernel
def _kinematics_native(
  nbody: int,
  njnt: int,
  nv: int,
  with_com: bool,
  lean: bool,
  vel: bool = False,
  grav: bool = True,
  vwrite: bool = False,
  frc: bool = False,
  nu: int = 0,
  act: bool = True,
  clampctrl: bool = True,
  spring: bool = True,
  damper: bool = True,
  rows: int = 0,
  geom_mode: int = 0,
  kw2: bool = False,
  persist: bool = False,
  pack: int = 0,
  l2hint: int = 0,
  ssk: int = 0,
  vpj: int = 0,
  ppj: int = 0,
  bpk: bool = False,
  ftf: bool = False,
  layout: tuple = (),
  sites: bool = True,
  skip64: bool = True,
  wpb: int = 1,
  tm: tuple | None = None,
  cvelw: bool = False,
):
  """tm: tree mode (kin_tm), (trees, ((kind, per-tree offsets), ...))."""
  kw2 = kw2 and frc and vel and with_com and geom_mode != 1
  if kw2 or persist:
    wpb = 1
  njnt1 = max(njnt, 1)
  nv1 = max(nv, 1)
  o_xanc = 3 * nbody + 4 * nbody + 3 * nbody + 10 * nbody + 10 * nbody + 6 * nv1
  o_xax = o_xanc + 3 * njnt1
  o_f = 3 * nbody + 4 * nbody + 3 * nbody if 6 * nv1 <= 10 * nbody else o_xax + 3 * njnt1  # (the dead cinert scratch)
  nsh = max(o_xax + 3 * njnt1, o_f + 6 * nv1)
  o_vacc = o_xanc  # cacc in the dead joint scratch (and beyond it)
  if vel:
    nsh = max(nsh, o_vacc + 6 * nbody)
    assert 6 * nbody <= 3 * nbody + 4 * nbody + 3 * nbody  # cvel in the dead inertial frame / subtree com scratch
  o_frc = 3 * nbody + 4 * nbody + 3 * nbody  # (one warp: the body forces in place of cinert)
  o_crb, o_cdof = o_frc + 10 * nbody, o_frc + 20 * nbody
  compact = _COMPACT and with_com and vel and not kw2 and geom_mode != 1
  if compact:  # (M before the velocity stage: crb over the dead frames, M's F and cacc over the dead joint scratch)
    o_crb, o_cdof = 0, o_frc + 10 * nbody
    o_xanc = o_cdof + 6 * nv1
    o_xax = o_xanc + 3 * njnt1
    o_f = o_vacc = o_xanc
    nsh = max(o_xax + 3 * njnt1, o_xanc + 6 * nv1, o_xanc + 6 * nbody)
  # COMPACT2: qvel after cvel in the frames / crb space, actuator forces over cinert, the M diagonal in registers
  o_qv = 6 * nbody
  compact2 = compact and _COMPACT2 and o_qv + nv1 <= 10 * nbody and nu <= 10 * nbody and _MONE and nv1 <= 64
  if kw2:  # (concurrent stages: M's F, the body forces and cacc in their own space)
    o_f, o_frc, o_vacc = nsh, nsh + 6 * nv1, nsh + 6 * nv1 + 10 * nbody
    nsh = o_vacc + 6 * nbody
  subs = {
    "NBODY": nbody,
    "NBK": (nbody + 31) // 32,
    "NJNT": njnt1,
    "NV": nv1,
    "WITH_COM": int(with_com),
    "LEAN": int(lean),
    "SITES": int(sites or not lean),
    "VEL": int(vel and with_com),
    "GRAV": int(grav),
    "VWRITE": int(vwrite),
    "CVELW": int(cvelw and vel and with_com),
    "SKIP": (_KIN_SKIP & ~(0 if skip64 and skip64_ok() else 64)) if lean else 0,
    "KPAD": int(os.environ.get("MJW_KIN_PAD", "0")),
    "FLATW": int(os.environ.get("MJW_KIN_FLATW", "1") == "1"),
    "GEOMMODE": geom_mode,
    "LOCALT": int(os.environ.get("MJW_KIN_LOCALT", "1") == "1"),
    "PERSIST": int(persist),
    "PACK": pack,
    "SUM2": int(os.environ.get("MJW_KIN_SUM2", "1") == "1" and o_frc % 2 == 0 and (3 + 4 + 3) * nbody % 2 == 0),
    "L2HINT": l2hint,
    "SSK": ssk if (3 + 4 + 3) * nbody % 2 == 0 else 0,
    "VPJ": vpj if (nbody <= 32 and vel and not vwrite) else 0,
    "MPF": int(os.environ.get("MJW_KIN_MPF", "1") == "1"),
    "QVPF": int(os.environ.get("MJW_KIN_QVPF", "1") == "1"),
    "LPF": int(os.environ.get("MJW_KIN_LPF", "1") == "1"),
    "FPF": int(os.environ.get("MJW_KIN_FPF", "1") == "1" and nu <= 32),
    "BPK": int(bpk),
    "FTF": int(ftf and vel and with_com and nbody <= 32 and geom_mode != 1),
    "PPJ": ppj if (nbody <= 32 and os.environ.get("MJW_KIN_LOCALT", "1") == "1") else 0,
    "RS": nbody.bit_length() if (_RS and 1 < nbody <= 32 and with_com and geom_mode != 1) else 0,
    "COMPACT2": int(compact2),
    "O_QV": o_qv,
    "MONE": int(_MONE),
    "KPROF": int(os.environ.get("MJW_KIN_PROF", "0") == "1"),
    "ROWS": int(rows > 0),
    "RFRIC": int(rows & 1),
    "RLIM": int((rows >> 1) & 1),
    "DSBL_REFSAFE": int(types.DisableBit.REFSAFE),
    "MINVAL": repr(float(types.MJ_MINVAL)),
    "MINIMP": repr(float(types.MJ_MINIMP)),
    "MAXIMP": repr(float(types.MJ_MAXIMP)),
    "T_FRICDOF": int(types.ConstraintType.FRICTION_DOF),
    "T_LIMJNT": int(types.ConstraintType.LIMIT_JOINT),
    "FRC": int(frc and vel and with_com),
    "ACT": int(act),
    "CLAMPCTRL": int(clampctrl),
    "SPRING": int(spring),
    "DAMPER": int(damper),
    "NU": nu,
    "B_AFFINE": int(types.BiasType.AFFINE),
    "ABL": int(os.environ.get("MJW_KIN_ABL", "0")),
    "O_VACC": o_vacc,
    "NSH": nsh,
    "O_F": o_f,
    "O_CRB": o_crb,
    "O_CDOF": o_cdof,
    "O_XANC": o_xanc,
    "O_XAX": o_xax,
    "O_FRC": o_frc,
    "KW2": int(kw2),
    "J_FREE": int(types.JointType.FREE),
    "J_BALL": int(types.JointType.BALL),
    "J_SLIDE": int(types.JointType.SLIDE),
    "J_HINGE": int(types.JointType.HINGE),
    "TRN_JOINT": int(types.TrnType.JOINT),
    "TRN_JOINTINPARENT": int(types.TrnType.JOINTINPARENT),
    "MINVAL": repr(float(types.MJ_MINVAL)),
  }
  src = _kw2_src(_SRC) if kw2 else (_compact_src(_SRC) if compact else _SRC)
  nt = 1
  if tm:
    # (rows in tree mode: a virtual world's, vw.py, its local dofs and joints)
    assert not kw2 and not persist and (not rows or (len(tm) > 2 and tm[2]))
    nt = tm[0]
    src = _tm_src(src, nt, dict(tm[1]))
    if rows:
      src = _tm_vw_rows(src)
  if layout:
    src = _bake(src, layout)
  src = src.replace("NJNT_REAL", str(njnt)).replace("NV_REAL", str(nv))
  if wpb > 1:
    src = _wpb_src(src, wpb)
  for k, v in subs.items():
    src = src.replace(f"@{k}@", str(v))
  assert "@" not in src

  @wp.func_native(src)
  def kin_world(
    wid: int,
    ngeom: int,
    nsite: int,
    qpos0: wp.array2d[float],
    body_parentid: wp.array[int],
    body_rootid: wp.array[int],
    body_weldid: wp.array[int],
    body_mocapid: wp.array[int],
    body_jntnum: wp.array[int],
    body_jntadr: wp.array[int],
    body_pos: wp.array2d[wp.vec3],
    body_quat: wp.array2d[wp.quat],
    body_ipos: wp.array2d[wp.vec3],
    body_iquat: wp.array2d[wp.quat],
    jnt_type: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_pos: wp.array2d[wp.vec3],
    jnt_axis: wp.array2d[wp.vec3],
    geom_bodyid: wp.array[int],
    geom_pos: wp.array2d[wp.vec3],
    geom_quat: wp.array2d[wp.quat],
    site_bodyid: wp.array[int],
    site_pos: wp.array2d[wp.vec3],
    site_quat: wp.array2d[wp.quat],
    body_depth: wp.array[int],
    nlevel: int,
    body_mass: wp.array2d[float],
    body_subtreemass: wp.array2d[float],
    body_subtreenum: wp.array[int],
    body_inertia: wp.array2d[wp.vec3],
    jnt_dofadr: wp.array[int],
    jnt_bodyid: wp.array[int],
    jnt_actuatorid: wp.array[int],
    dof_bodyid: wp.array[int],
    dof_jntid: wp.array[int],
    dof_parentid: wp.array[int],
    dof_armature: wp.array2d[float],
    actuator_trntype: wp.array[int],
    actuator_trnid: wp.array[wp.vec2i],
    actuator_armature: wp.array2d[float],
    actuator_gear: wp.array2d[wp.spatial_vector],
    M_rownnz: wp.array[int],
    M_rowadr: wp.array[int],
    M_colind: wp.array[int],
    M_hinit_i: wp.array[int],
    flg_gravcomp: wp.array[int],
    qpos_in: wp.array2d[float],
    mocap_pos_in: wp.array2d[wp.vec3],
    mocap_quat_in: wp.array2d[wp.quat],
    xpos_out: wp.array2d[wp.vec3],
    xquat_out: wp.array2d[wp.quat],
    xanchor_out: wp.array2d[wp.vec3],
    xaxis_out: wp.array2d[wp.vec3],
    xipos_out: wp.array2d[wp.vec3],
    xiquat_out: wp.array2d[wp.quat],
    geom_xpos_out: wp.array2d[wp.vec3],
    geom_xquat_out: wp.array2d[wp.quat],
    site_xpos_out: wp.array2d[wp.vec3],
    site_xquat_out: wp.array2d[wp.quat],
    subtree_com_out: wp.array2d[wp.vec3],
    cinert_out: wp.array2d[types.vec10],
    cdof_out: wp.array2d[wp.spatial_vector],
    crb_out: wp.array2d[types.vec10],
    M_out: wp.array2d[float],
    opt_gravity: wp.array[wp.vec3],
    body_dofadr: wp.array[int],
    qvel_in: wp.array2d[float],
    cvel_out: wp.array2d[wp.spatial_vector],
    cdof_dot_out: wp.array2d[wp.spatial_vector],
    cacc_out: wp.array2d[wp.spatial_vector],
    cfrc_int_out: wp.array2d[wp.spatial_vector],
    qfrc_bias_out: wp.array2d[float],
    ctrl_in: wp.array2d[float],
    qfrc_applied_in: wp.array2d[float],
    qpos_spring: wp.array2d[float],
    jnt_stiffness: wp.array2d[float],
    jnt_stiffnesspoly: wp.array2d[wp.vec2],
    dof_damping: wp.array2d[float],
    dof_dampingpoly: wp.array2d[wp.vec2],
    actuator_damping: wp.array2d[float],
    actuator_dampingpoly: wp.array2d[wp.vec2],
    jnt_actfrclimited: wp.array[bool],
    jnt_actfrcrange: wp.array2d[wp.vec2],
    actuator_ctrladr: wp.array[int],
    actuator_ctrllimited: wp.array[bool],
    actuator_ctrlrange: wp.array2d[wp.vec2],
    actuator_gainprm: wp.array2d[types.vec10],
    actuator_biasprm: wp.array2d[types.vec10],
    actuator_biastype: wp.array[int],
    actuator_forcelimited: wp.array[bool],
    actuator_forcerange: wp.array2d[wp.vec2],
    actuator_length_out: wp.array2d[float],
    moment_rownnz_out: wp.array2d[int],
    moment_rowadr_out: wp.array2d[int],
    moment_colind_out: wp.array2d[int],
    actuator_moment_out: wp.array2d[float],
    actuator_velocity_out: wp.array2d[float],
    actuator_force_out: wp.array2d[float],
    qfrc_actuator_out: wp.array2d[float],
    qfrc_spring_out: wp.array2d[float],
    qfrc_damper_out: wp.array2d[float],
    qfrc_gravcomp_out: wp.array2d[float],
    qfrc_passive_out: wp.array2d[float],
    qfrc_smooth_out: wp.array2d[float],
    vel_deriv_out: wp.array2d[float],
    jnt_act: wp.array[int],
    idiag_out: wp.array2d[float],
    opt_timestep: wp.array[float],
    r_disableflags: int,
    r_njmax: int,
    r_njmax_nnz: int,
    dof_frictionloss: wp.array2d[float],
    dof_solref: wp.array2d[wp.vec2],
    dof_solimp: wp.array2d[types.vec5],
    dof_invweight0: wp.array2d[float],
    jnt_limited_slide_hinge_adr: wp.array[int],
    jnt_range: wp.array2d[wp.vec2],
    jnt_margin: wp.array2d[float],
    jnt_solref: wp.array2d[wp.vec2],
    jnt_solimp: wp.array2d[types.vec5],
    ne_out: wp.array[int],
    nf_out: wp.array[int],
    nl_out: wp.array[int],
    nefc_out: wp.array[int],
    jtdaj_nblock_out: wp.array[int],
    efc_nnz_out: wp.array[int],
    hcount_out: wp.array[int],
    dof_frictionadr_out: wp.array2d[int],
    efc_J_rownnz_out: wp.array2d[int],
    efc_J_rowadr_out: wp.array2d[int],
    efc_J_colind_out: wp.array3d[int],
    efc_J_out: wp.array3d[float],
    efc_type_out: wp.array2d[int],
    efc_id_out: wp.array2d[int],
    efc_pos_out: wp.array2d[float],
    efc_margin_out: wp.array2d[float],
    efc_D_out: wp.array2d[float],
    efc_vel_out: wp.array2d[float],
    efc_aref_out: wp.array2d[float],
    efc_frictionloss_out: wp.array2d[float],
    any_fallback_out: wp.array[int],
    ncollision_out: wp.array[int],
    nacon_out: wp.array[int],
    kprof_out: wp.array2d[wp.int64],
    ssched: wp.array[int],
    xfrc_applied_in: wp.array2d[wp.spatial_vector],
  ): ...

  # no grid-stride loop: the compiler would keep loop-invariant addresses live through the whole body (222 vs 72
  # registers on sm_89 with the force stage)
  # (two warps: a register cap, else the concurrent geoms-only kernel's blocks find no room; smooth.split_collision)
  lb = (64, _KW2_MINB) if kw2 and _KW2_MINB else None
  if not kw2 and _MINB:  # (experiment: a register cap for more resident warps)
    lb = (32 * wpb, max(1, _MINB // wpb))

  @wp.kernel(module="unique", enable_backward=False, grid_stride=False, launch_bounds=lb)
  def kernel(
    ngeom: int,
    nsite: int,
    qpos0: wp.array2d[float],
    body_parentid: wp.array[int],
    body_rootid: wp.array[int],
    body_weldid: wp.array[int],
    body_mocapid: wp.array[int],
    body_jntnum: wp.array[int],
    body_jntadr: wp.array[int],
    body_pos: wp.array2d[wp.vec3],
    body_quat: wp.array2d[wp.quat],
    body_ipos: wp.array2d[wp.vec3],
    body_iquat: wp.array2d[wp.quat],
    jnt_type: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_pos: wp.array2d[wp.vec3],
    jnt_axis: wp.array2d[wp.vec3],
    geom_bodyid: wp.array[int],
    geom_pos: wp.array2d[wp.vec3],
    geom_quat: wp.array2d[wp.quat],
    site_bodyid: wp.array[int],
    site_pos: wp.array2d[wp.vec3],
    site_quat: wp.array2d[wp.quat],
    body_depth: wp.array[int],
    nlevel: int,
    body_mass: wp.array2d[float],
    body_subtreemass: wp.array2d[float],
    body_subtreenum: wp.array[int],
    body_inertia: wp.array2d[wp.vec3],
    jnt_dofadr: wp.array[int],
    jnt_bodyid: wp.array[int],
    jnt_actuatorid: wp.array[int],
    dof_bodyid: wp.array[int],
    dof_jntid: wp.array[int],
    dof_parentid: wp.array[int],
    dof_armature: wp.array2d[float],
    actuator_trntype: wp.array[int],
    actuator_trnid: wp.array[wp.vec2i],
    actuator_armature: wp.array2d[float],
    actuator_gear: wp.array2d[wp.spatial_vector],
    M_rownnz: wp.array[int],
    M_rowadr: wp.array[int],
    M_colind: wp.array[int],
    M_hinit_i: wp.array[int],
    flg_gravcomp: wp.array[int],
    qpos_in: wp.array2d[float],
    mocap_pos_in: wp.array2d[wp.vec3],
    mocap_quat_in: wp.array2d[wp.quat],
    xpos_out: wp.array2d[wp.vec3],
    xquat_out: wp.array2d[wp.quat],
    xanchor_out: wp.array2d[wp.vec3],
    xaxis_out: wp.array2d[wp.vec3],
    xipos_out: wp.array2d[wp.vec3],
    xiquat_out: wp.array2d[wp.quat],
    geom_xpos_out: wp.array2d[wp.vec3],
    geom_xquat_out: wp.array2d[wp.quat],
    site_xpos_out: wp.array2d[wp.vec3],
    site_xquat_out: wp.array2d[wp.quat],
    subtree_com_out: wp.array2d[wp.vec3],
    cinert_out: wp.array2d[types.vec10],
    cdof_out: wp.array2d[wp.spatial_vector],
    crb_out: wp.array2d[types.vec10],
    M_out: wp.array2d[float],
    opt_gravity: wp.array[wp.vec3],
    body_dofadr: wp.array[int],
    qvel_in: wp.array2d[float],
    cvel_out: wp.array2d[wp.spatial_vector],
    cdof_dot_out: wp.array2d[wp.spatial_vector],
    cacc_out: wp.array2d[wp.spatial_vector],
    cfrc_int_out: wp.array2d[wp.spatial_vector],
    qfrc_bias_out: wp.array2d[float],
    ctrl_in: wp.array2d[float],
    qfrc_applied_in: wp.array2d[float],
    qpos_spring: wp.array2d[float],
    jnt_stiffness: wp.array2d[float],
    jnt_stiffnesspoly: wp.array2d[wp.vec2],
    dof_damping: wp.array2d[float],
    dof_dampingpoly: wp.array2d[wp.vec2],
    actuator_damping: wp.array2d[float],
    actuator_dampingpoly: wp.array2d[wp.vec2],
    jnt_actfrclimited: wp.array[bool],
    jnt_actfrcrange: wp.array2d[wp.vec2],
    actuator_ctrladr: wp.array[int],
    actuator_ctrllimited: wp.array[bool],
    actuator_ctrlrange: wp.array2d[wp.vec2],
    actuator_gainprm: wp.array2d[types.vec10],
    actuator_biasprm: wp.array2d[types.vec10],
    actuator_biastype: wp.array[int],
    actuator_forcelimited: wp.array[bool],
    actuator_forcerange: wp.array2d[wp.vec2],
    actuator_length_out: wp.array2d[float],
    moment_rownnz_out: wp.array2d[int],
    moment_rowadr_out: wp.array2d[int],
    moment_colind_out: wp.array2d[int],
    actuator_moment_out: wp.array2d[float],
    actuator_velocity_out: wp.array2d[float],
    actuator_force_out: wp.array2d[float],
    qfrc_actuator_out: wp.array2d[float],
    qfrc_spring_out: wp.array2d[float],
    qfrc_damper_out: wp.array2d[float],
    qfrc_gravcomp_out: wp.array2d[float],
    qfrc_passive_out: wp.array2d[float],
    qfrc_smooth_out: wp.array2d[float],
    vel_deriv_out: wp.array2d[float],
    jnt_act: wp.array[int],
    idiag_out: wp.array2d[float],
    opt_timestep: wp.array[float],
    r_disableflags: int,
    r_njmax: int,
    r_njmax_nnz: int,
    dof_frictionloss: wp.array2d[float],
    dof_solref: wp.array2d[wp.vec2],
    dof_solimp: wp.array2d[types.vec5],
    dof_invweight0: wp.array2d[float],
    jnt_limited_slide_hinge_adr: wp.array[int],
    jnt_range: wp.array2d[wp.vec2],
    jnt_margin: wp.array2d[float],
    jnt_solref: wp.array2d[wp.vec2],
    jnt_solimp: wp.array2d[types.vec5],
    ne_out: wp.array[int],
    nf_out: wp.array[int],
    nl_out: wp.array[int],
    nefc_out: wp.array[int],
    jtdaj_nblock_out: wp.array[int],
    efc_nnz_out: wp.array[int],
    hcount_out: wp.array[int],
    dof_frictionadr_out: wp.array2d[int],
    efc_J_rownnz_out: wp.array2d[int],
    efc_J_rowadr_out: wp.array2d[int],
    efc_J_colind_out: wp.array3d[int],
    efc_J_out: wp.array3d[float],
    efc_type_out: wp.array2d[int],
    efc_id_out: wp.array2d[int],
    efc_pos_out: wp.array2d[float],
    efc_margin_out: wp.array2d[float],
    efc_D_out: wp.array2d[float],
    efc_vel_out: wp.array2d[float],
    efc_aref_out: wp.array2d[float],
    efc_frictionloss_out: wp.array2d[float],
    any_fallback_out: wp.array[int],
    ncollision_out: wp.array[int],
    nacon_out: wp.array[int],
    kprof_out: wp.array2d[wp.int64],
    ssched: wp.array[int],
    xfrc_applied_in: wp.array2d[wp.spatial_vector],
  ):
    wid, lane = wp.tid()
    if wp.static(wpb > 1):
      wid = wid * wp.static(wpb) + lane // 32
      if wid >= qpos_in.shape[0] * wp.static(nt):
        return
    kin_world(
      wid,
      ngeom,
      nsite,
      qpos0,
      body_parentid,
      body_rootid,
      body_weldid,
      body_mocapid,
      body_jntnum,
      body_jntadr,
      body_pos,
      body_quat,
      body_ipos,
      body_iquat,
      jnt_type,
      jnt_qposadr,
      jnt_pos,
      jnt_axis,
      geom_bodyid,
      geom_pos,
      geom_quat,
      site_bodyid,
      site_pos,
      site_quat,
      body_depth,
      nlevel,
      body_mass,
      body_subtreemass,
      body_subtreenum,
      body_inertia,
      jnt_dofadr,
      jnt_bodyid,
      jnt_actuatorid,
      dof_bodyid,
      dof_jntid,
      dof_parentid,
      dof_armature,
      actuator_trntype,
      actuator_trnid,
      actuator_armature,
      actuator_gear,
      M_rownnz,
      M_rowadr,
      M_colind,
      M_hinit_i,
      flg_gravcomp,
      qpos_in,
      mocap_pos_in,
      mocap_quat_in,
      xpos_out,
      xquat_out,
      xanchor_out,
      xaxis_out,
      xipos_out,
      xiquat_out,
      geom_xpos_out,
      geom_xquat_out,
      site_xpos_out,
      site_xquat_out,
      subtree_com_out,
      cinert_out,
      cdof_out,
      crb_out,
      M_out,
      opt_gravity,
      body_dofadr,
      qvel_in,
      cvel_out,
      cdof_dot_out,
      cacc_out,
      cfrc_int_out,
      qfrc_bias_out,
      ctrl_in,
      qfrc_applied_in,
      qpos_spring,
      jnt_stiffness,
      jnt_stiffnesspoly,
      dof_damping,
      dof_dampingpoly,
      actuator_damping,
      actuator_dampingpoly,
      jnt_actfrclimited,
      jnt_actfrcrange,
      actuator_ctrladr,
      actuator_ctrllimited,
      actuator_ctrlrange,
      actuator_gainprm,
      actuator_biasprm,
      actuator_biastype,
      actuator_forcelimited,
      actuator_forcerange,
      actuator_length_out,
      moment_rownnz_out,
      moment_rowadr_out,
      moment_colind_out,
      actuator_moment_out,
      actuator_velocity_out,
      actuator_force_out,
      qfrc_actuator_out,
      qfrc_spring_out,
      qfrc_damper_out,
      qfrc_gravcomp_out,
      qfrc_passive_out,
      qfrc_smooth_out,
      vel_deriv_out,
      jnt_act,
      idiag_out,
      opt_timestep,
      r_disableflags,
      r_njmax,
      r_njmax_nnz,
      dof_frictionloss,
      dof_solref,
      dof_solimp,
      dof_invweight0,
      jnt_limited_slide_hinge_adr,
      jnt_range,
      jnt_margin,
      jnt_solref,
      jnt_solimp,
      ne_out,
      nf_out,
      nl_out,
      nefc_out,
      jtdaj_nblock_out,
      efc_nnz_out,
      hcount_out,
      dof_frictionadr_out,
      efc_J_rownnz_out,
      efc_J_rowadr_out,
      efc_J_colind_out,
      efc_J_out,
      efc_type_out,
      efc_id_out,
      efc_pos_out,
      efc_margin_out,
      efc_D_out,
      efc_vel_out,
      efc_aref_out,
      efc_frictionloss_out,
      any_fallback_out,
      ncollision_out,
      nacon_out,
      kprof_out,
      ssched,
      xfrc_applied_in,
    )

  return kernel


_SSK = os.environ.get("MJW_KIN_SSK", "0") == "1"  # experiment (slower: per-op table loads and shared stores)


def ssk_of(m) -> int:
  """kin_cn SSK: ops per lane of crb's static schedule (io m._kin_ssched), 0: the subtree loops."""
  t = getattr(m, "_kin_ssched", None)
  return t if (_SSK and t is not None) else 0


_VPJ = os.environ.get("MJW_KIN_VPJ", "1") == "1"  # experiment


def bpk_of(m) -> bool:
  return os.environ.get("MJW_KIN_BPK", "1") == "1" and getattr(m, "_kin_bpk_ok", False)


def ppj_of(m) -> int:
  """kin_cn PPJ: pointer-jumping steps of the pose stage (io m._kin_vpj, m._kin_ppj_ok), 0: the level loop."""
  return getattr(m, "_kin_vpj", 0) if (_PPJ and getattr(m, "_kin_ppj_ok", False)) else 0


_PPJ = os.environ.get("MJW_KIN_PPJ", "1") == "1"  # experiment


def vpj_of(m) -> int:
  """kin_cn VPJ: pointer-jumping steps of the velocity stage (io m._kin_vpj), 0: the level loop."""
  return getattr(m, "_kin_vpj", 0) if _VPJ else 0


_RS = os.environ.get("MJW_KIN_RS", "1") == "1"  # experiment


_FTF = os.environ.get("MJW_KIN_FTF", "1") == "1"  # experiment


def ftf_of(m, d, frc: bool, vel: bool) -> bool:
  """kin_cn FTF: J' xfrc_applied in the kinematics kernel (lean, no sensors, no qfrc_bias output, one warp)."""
  sensors = m.nsensor > 0 and not (m.opt.disableflags & types.DisableBit.SENSOR)
  return (
    _FTF
    and frc
    and vel
    and m.nbody <= 32
    and not sensors
    and bool(_KIN_SKIP & 64)
    and skip64_ok(m, d)
    and getattr(d, "_kin_geom_mode", 0) != 1
  )


# ------------------------------------------------------------------------------------------------------------------
# Tree mode (TM): the kernel per kinematic tree rather than per world. A class of trees with the same structure runs
# as one launch of nworld x ntree warps; the structural tables (parents, addresses, M's sparsity) are the class's own,
# local to its tree (body 0 the world), and the per-entity parameters and data are the model's and Data's arrays at
# the tree's offsets (kinds below). Multi-robot scenes then run their trees side by side, as many small worlds.

# entity kind of every array the kernel indexes by entity (offset by the tree's first entity of that kind); arrays
# not listed are structural (the class's local tables) or global
_TM_KIND = {}
for _k, _names in {
  "B": "xpos_out xquat_out xipos_out xiquat_out subtree_com_out cinert_out crb_out cvel_out cacc_out cfrc_int_out "
  "xfrc_applied_in body_mass body_subtreemass body_pos body_quat body_ipos body_iquat body_inertia",
  "J": "xanchor_out xaxis_out jnt_axis jnt_pos jnt_range jnt_margin jnt_solref jnt_solimp jnt_stiffness "
  "jnt_stiffnesspoly jnt_actfrcrange jnt_actfrclimited",
  "D": "qvel_in cdof_out cdof_dot_out qfrc_bias_out qfrc_actuator_out qfrc_damper_out qfrc_spring_out qfrc_gravcomp_out "
  "qfrc_passive_out qfrc_applied_in qfrc_smooth_out idiag_out dof_armature dof_damping dof_dampingpoly "
  "dof_frictionloss dof_invweight0 dof_solref dof_solimp",
  "Q": "qpos_in qpos0 qpos_spring",
  "G": "geom_xpos_out geom_xquat_out geom_pos geom_quat",
  "S": "site_xpos_out site_xquat_out site_pos site_quat",
  "A": "actuator_length_out actuator_velocity_out actuator_force_out vel_deriv_out moment_rownnz_out moment_rowadr_out "
  "moment_colind_out actuator_moment_out actuator_gear actuator_armature actuator_biasprm actuator_gainprm "
  "actuator_forcerange actuator_damping actuator_dampingpoly actuator_biastype actuator_forcelimited",
  "C": "ctrl_in actuator_ctrllimited actuator_ctrlrange",
  "M": "M_out",
}.items():
  for _n in _names.split():
    _TM_KIND[_n] = _k
TM_KINDS = "BJDQGSACM"


def _tm_calls(src: str, macro: str):
  """(start, end, args) of every call of the macro (a whole word), args split at top-level commas."""
  out = []
  for mt in re.finditer(r"(?<![A-Za-z0-9_])" + macro + r"\(", src):
    i, depth, args, a0 = mt.end(), 1, [], mt.end()
    while depth:
      c = src[i]
      if c == "(":
        depth += 1
      elif c == ")":
        depth -= 1
        if depth == 0:
          args.append(src[a0:i])
      elif c == "," and depth == 1:
        args.append(src[a0:i])
        a0 = i + 1
      i += 1
    out.append((mt.start(), i, args))
  return out


_VW_OUT = (
  "efc_J_rownnz_out efc_J_rowadr_out efc_J_colind_out efc_J_out efc_type_out efc_id_out efc_D_out efc_aref_out "
  "efc_vel_out efc_pos_out efc_margin_out efc_frictionloss_out dof_frictionadr_out ne_out nf_out nl_out nefc_out "
  "jtdaj_nblock_out efc_nnz_out hcount_out"
).split()


def _tm_vw_rows(src: str) -> str:
  """Tree mode with rows: the rows and counters in the virtual worlds' arrays (the tree's VW, not its world)."""
  for n in _VW_OUT:
    src = re.sub(r"(AT1?\((?:int|float), " + n + r", )w([,)])", r"\1VW\2", src)
    src = src.replace(f"(size_t)w * {n}.strides[0]", f"(size_t)VW * {n}.strides[0]")
  return src


def _tm_src(src: str, nt: int, offs) -> str:
  """The kernel source in tree mode: entity indices offset by the tree's (offs: kind -> per-tree offsets)."""
  # (hand-made changes first: the world counters on the first virtual world, global values of the moment rows,
  # no world-body aggregates, flat copies of body rows without the world body)
  rep = [
    ("const int w = wid;", "const int VW = wid, w = VW / NT_, TT = VW - w * NT_;\nTM_OFFSETS"),
    ("if (w == 0 && lane == 0 && any_fallback_out.data)", "if (VW == 0 && lane == 0 && any_fallback_out.data)"),
    ("if (w == 0 && lane == 0 && ncollision_out.data)", "if (VW == 0 && lane == 0 && ncollision_out.data)"),
    ("AT(int, moment_rowadr_out, w, a) = a;", "AT(int, moment_rowadr_out, w, a) = OA_ + a;"),
    ("AT(int, moment_colind_out, w, a) = dof;", "AT(int, moment_colind_out, w, a) = OD_ + dof;"),
    ("if (!FLATW) st3(&AT(float, subtree_com_out, w, 0), com);", ""),
    ("for (int k = 0; k < 6; k++) (&AT(float, cfrc_int_out, w, 0))[k] = t6[k];", ""),
    (
      "(&AT(float, xipos_out, w, 0))[e] = sh[O_XIPOS + e];",
      "{ if (e >= 3) (&AT(float, xipos_out, w, OB_ + e / 3))[e % 3] = sh[O_XIPOS + e]; }",
    ),
    (
      "STK(1, &(&AT(float, subtree_com_out, w, 0))[e], sh[O_SCOM + e]);",
      "{ if (e >= 3) STK(1, &(&AT(float, subtree_com_out, w, OB_ + e / 3))[e % 3], sh[O_SCOM + e]); }",
    ),
    (
      "(&AT(float, crb_out, w, 0))[e] = sh[O_CRB + e];",
      "{ if (e >= 10) (&AT(float, crb_out, w, OB_ + e / 10))[e % 10] = sh[O_CRB + e]; }",
    ),
  ]
  for a, b in rep:
    assert src.count(a) >= 1, a
    src = src.replace(a, b)
  # entity indices: BAT(T, a, i) and AT1(T, a, i) on the index, AT(T, a, w, i) on the second
  for macro, pos in (("AT", 3), ("AT1", 2), ("BAT", 2)):
    calls = _tm_calls(src, macro)
    for s, e, args in reversed(calls):
      if len(args) <= pos:
        continue
      kind = _TM_KIND.get(args[1].strip())
      if kind is None or "OB_ + e /" in args[pos]:
        continue
      idx = args[pos].strip()
      new = f"TMB_({idx})" if kind == "B" else f"(({idx}) + O{kind}_)"
      args = args[:pos] + [" " + new] + args[pos + 1 :]
      src = src[:s] + macro + "(" + ",".join(args) + ")" + src[e:]
  tabs = []
  loads = []
  for k in TM_KINDS:
    tabs.append(f"static __device__ const int cO{k}_[{nt}] = {{{', '.join(str(int(x)) for x in offs[k])}}};")
    loads.append(f"const int O{k}_ = cO{k}_[TT];")
  head = f"#define NT_ {nt}\n#define TMB_(l) ((l) ? (l) + OB_ : 0)  // (local body 0: the world)\n" + "\n".join(tabs) + "\n"
  return head + src.replace("TM_OFFSETS", " ".join(loads))
