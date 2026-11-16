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

"""Experiment: constraint._efc_contact_fused's slim path (pyramidal, Newton, lean records) as native CUDA.

Same lane groups (8 lanes per contact), reservations and outputs. The rows of a contact are frame 0 +- mu_i frame i, so
their J qvel comes from the three frame projections.
"""

import os

import warp as wp

from mujoco_warp._src import types
from mujoco_warp._src.warp_util import cache_kernel

_NATIVE = os.environ.get("MJW_CF_NATIVE", "1") == "1"
_LEANROWS = os.environ.get("MJW_CF_LEANROWS", "1") == "1"
_NL = int(os.environ.get("MJW_CF_NL", "8"))  # experiment: lanes per contact (4, 8)

_SRC = r"""
#define NL {NL}
#define EXP {EXP}
#define NLB {NLB}
#define LEANROWS {LEANROWS}
#define HK {HK}
#define CON_CONSTRAINT {CON_CONSTRAINT}
#define T_PYR {T_PYR}
#define T_FL {T_FL}
#define MINVAL {MINVAL}f
#define MINIMP {MINIMP}f
#define MAXIMP {MAXIMP}f
#define DSBL_REFSAFE {DSBL_REFSAFE}
#define A1(T, a, i) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0]))
#define A2(T, a, i, j) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1]))
#define A3(T, a, i, j, k) \
  (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1] + (size_t)(k) * (a).strides[2]))
const int lane = tid & (NL - 1);
const unsigned gm = ((1u << NL) - 1u) << (threadIdx.x & (32 - NL));
const int ncon = min(nacon_in.data[0], naconmax);
for (int conid = tid >> NLB; conid < ncon; conid += per_pass) {{
  if (!(A1(int, type_in, conid) & CON_CONSTRAINT)) continue;
  const float incl = A1(float, includemargin_in, conid);
  const float pos = A1(float, dist_in, conid) - incl;
  if (!(pos < 0.f)) continue;
  const int condim = A1(int, dim_in, conid);
  const int ndim = condim == 1 ? 1 : 2 * (condim - 1);
  const int w = A1(int, worldid_in, conid);
  const int* gg = &A1(int, geom_in, conid);
  const int gb1 = A1(int, geom_bodyid, gg[0]), gb2 = A1(int, geom_bodyid, gg[1]);
  const int body1 = A1(int, body_weldid, gb1), body2 = A1(int, body_weldid, gb2);

  // the support: the dofs on exactly one of the two chains (ancestor dof masks), ascending
  const unsigned long long bm2 = A1(unsigned long long, body_dofmask, body2);
  const unsigned long long smask = A1(unsigned long long, body_dofmask, body1) ^ bm2;
  const int rownnz = __popcll(smask);

  // storage, rows, record slot (constraint._reserve_efc_nnz; no jtdaj: the fused solvers do not read it)
  int rowadr = 0, base = 0, hs = -1;
  if (lane == 0) {{
    const int nr = min(ndim, njmax - nefc_out.data[w]);
    if (nr > 0 && !EXP) {{
      rowadr = atomicAdd(&efc_nnz_out.data[w], nr * rownnz);
      if (rowadr + nr * rownnz > njmax_nnz) rowadr = -1;
    }}
    if (rowadr >= 0) {{
      base = atomicAdd(&nefc_out.data[w], ndim);
      if (base < njmax) {{
        hs = atomicAdd(&hcount_out.data[w], 1);
        if (hs >= hncs || rownnz > HK) hs = -1;
      }}
    }}
  }}
  rowadr = __shfl_sync(gm, rowadr, 0, NL);
  base = __shfl_sync(gm, base, 0, NL);
  hs = __shfl_sync(gm, hs, 0, NL);
  if (rowadr < 0) {{
    for (int dim = lane; dim < ndim; dim += NL) A2(int, efc_address_out, conid, dim) = -1;
    continue;
  }}
  const int nrow = min(ndim, njmax - base);
  for (int dim = lane; dim < ndim; dim += NL) {{
    const int efcid = base + dim;
    if (dim < nrow) {{
      A2(int, efc_address_out, conid, dim) = efcid;
      A2(int, J_rowadr_out, w, efcid) = rowadr + dim * rownnz;
      A2(int, J_rownnz_out, w, efcid) = rownnz;
    }} else {{
      A2(int, efc_address_out, conid, dim) = -1;
    }}
  }}

  // Jacobian: lane k the nonzeros k, k + NL, ...; a dof of the merged chain is on exactly one body's chain
  const float* P = &A1(float, pos_in, conid);
  const float* F = &A2(float, frame_in, conid, 0);
  const float mu1 = condim > 1 ? A2(float, friction2d_in, conid, 0) : 0.f;
  const float mu2 = condim > 1 ? A2(float, friction2d_in, conid, 1) : 0.f;
  const float* c1 = &A2(float, subtree_com_in, w, A1(int, body_rootid, body1));
  const float* c2 = &A2(float, subtree_com_in, w, A1(int, body_rootid, body2));
  float a0 = 0.f, a1 = 0.f, a2 = 0.f;
  unsigned long long rest = smask;
  for (int q = 0; q < lane && rest; q++) rest &= rest - 1;  // this lane's first entry
  for (int kc = lane; kc < rownnz; kc += NL) {{  // kc: ascending index, nnz: the (descending) sparse order
    const int nnz = rownnz - 1 - kc;
    const int dof = __ffsll((long long)rest) - 1;
    for (int q = 0; q < NL && rest; q++) rest &= rest - 1;
    const float* cd = &A2(float, cdof_in, w, dof);  // (angular, linear)
    const bool on2 = (bm2 >> dof) & 1ull;
    const float* c = on2 ? c2 : c1;
    const float o0 = P[0] - c[0], o1 = P[1] - c[1], o2 = P[2] - c[2];
    const float sg = on2 ? 1.f : -1.f;
    const float jp0 = sg * (cd[3] + cd[1] * o2 - cd[2] * o1);
    const float jp1 = sg * (cd[4] + cd[2] * o0 - cd[0] * o2);
    const float jp2 = sg * (cd[5] + cd[0] * o1 - cd[1] * o0);
    const float j0 = F[0] * jp0 + F[1] * jp1 + F[2] * jp2;
    float j1 = 0.f, j2 = 0.f;
    if (condim > 1) {{
      j1 = F[3] * jp0 + F[4] * jp1 + F[5] * jp2;
      j2 = F[6] * jp0 + F[7] * jp1 + F[8] * jp2;
    }}
    const float qv = A2(float, qvel_in, w, dof);
    a0 += j0 * qv;
    a1 += j1 * qv;
    a2 += j2 * qv;
    if (hs >= 0) {{
      float* hj = &A2(float, hJ_out, w, hs * 3 * HK + kc);
      hj[0] = j0;
      hj[HK] = j1;
      hj[2 * HK] = j2;
    }} else {{
      for (int dimid = 0; dimid < nrow; dimid++) {{
        float J = j0;
        if (condim > 1) {{
          const float t = dimid < 2 ? j1 * mu1 : j2 * mu2;
          J = (dimid & 1) ? j0 - t : j0 + t;
        }}
        const int sp = rowadr + dimid * rownnz + nnz;
        A3(int, J_colind_out, w, 0, sp) = dof;
        A3(float, J_out, w, 0, sp) = J;
      }}
    }}
  }}
  for (int o = NL / 2; o > 0; o >>= 1) {{
    a0 += __shfl_xor_sync(gm, a0, o, NL);
    a1 += __shfl_xor_sync(gm, a1, o, NL);
    a2 += __shfl_xor_sync(gm, a2, o, NL);
  }}
  if (hs >= 0 && lane == 0) {{
    A2(unsigned long long, hmask_out, w, hs) = smask;
    A2(float4, hmeta_out, w, hs) = make_float4((float)base, (float)nrow, mu1, mu2);
  }}

  // rows (constraint._efc_row, _contact_kbimp; not discrete)
  const float dt = A1(float, opt_timestep, w % opt_timestep.shape[0]);
  const float iri = A1(float, opt_impratio_invsqrt, w % opt_impratio_invsqrt.shape[0]);
  const int bw = w % body_invweight0.shape[0];
  float invw = A2(float, body_invweight0, bw, gb1) + A2(float, body_invweight0, bw, gb2);
  if (condim > 1) {{
    const float f0 = A1(float, friction_in, conid);
    invw = invw + f0 * f0 * invw;
    invw = invw * 2.f * f0 * f0 * iri * iri;
  }}
  const float* sr = &A1(float, solref_in, conid);
  const float* si = &A1(float, solimp_in, conid);
  float timeconst = sr[0];
  const float dampratio = sr[1];
  if (!(disableflags & DSBL_REFSAFE)) timeconst = fmaxf(timeconst, 2.f * dt);
  const float dmin = fminf(fmaxf(si[0], MINIMP), MAXIMP), dmax = fminf(fmaxf(si[1], MINIMP), MAXIMP);
  const float width = fmaxf(MINVAL, si[2]), mid = fminf(fmaxf(si[3], MINIMP), MAXIMP), power = fmaxf(1.f, si[4]);
  const float dmax_sq = dmax * dmax;
  const float k = sr[0] <= 0.f ? -sr[0] / fmaxf(MINVAL, dmax_sq)
                               : 1.f / fmaxf(MINVAL, dmax_sq * timeconst * timeconst * dampratio * dampratio);
  const float b = sr[1] <= 0.f ? -sr[1] / fmaxf(MINVAL, dmax) : 2.f / fmaxf(MINVAL, dmax * timeconst);
  const float imp_x = fabsf(pos) / width;
  float imp;
  if (dmin == dmax || si[2] <= MINVAL) imp = 0.5f * (dmin + dmax);
  else if (imp_x <= 0.f) imp = dmin;
  else if (imp_x >= 1.f) imp = dmax;
  else if (power == 1.f) imp = dmin + imp_x * (dmax - dmin);
  else if (imp_x <= mid) imp = fminf(fmaxf(dmin + (1.f / powf(mid, power - 1.f)) * powf(imp_x, power) * (dmax - dmin), dmin), dmax);
  else imp = fminf(fmaxf(dmin + (1.f - (1.f / powf(1.f - mid, power - 1.f)) * powf(1.f - imp_x, power)) * (dmax - dmin), dmin), dmax);
  const float D = 1.f / fmaxf(invw * (1.f - imp) / imp, MINVAL);
  const int type = condim == 1 ? T_FL : T_PYR;
  for (int dimid = lane; dimid < nrow; dimid += NL) {{
    const int efcid = base + dimid;
    float jqv = a0;
    if (condim > 1) {{
      const float t = dimid < 2 ? a1 * mu1 : a2 * mu2;
      jqv = (dimid & 1) ? a0 - t : a0 + t;
    }}
#if !LEANROWS
    A2(float, Jqvel_out, w, efcid) = jqv;
    A2(float, pos_out, w, efcid) = pos + incl;
    A2(float, margin_out, w, efcid) = incl;
    A2(float, vel_out, w, efcid) = jqv;
#endif
    A2(int, type_out, w, efcid) = type;
    A2(int, id_out, w, efcid) = conid;
    A2(float, D_out, w, efcid) = D;
    A2(float, aref_out, w, efcid) = -k * imp * pos - b * jqv;
    A2(float, frictionloss_out, w, efcid) = 0.f;
  }}
}}
"""


_SRC_WORLD = r"""
#define NL {NL}
#define EXP {EXP}
#define NLB {NLB}
#define LEANROWS {LEANROWS}
#define HK {HK}
#define CON_CONSTRAINT {CON_CONSTRAINT}
#define T_PYR {T_PYR}
#define T_FL {T_FL}
#define MINVAL {MINVAL}f
#define MINIMP {MINIMP}f
#define MAXIMP {MAXIMP}f
#define DSBL_REFSAFE {DSBL_REFSAFE}
#define A1(T, a, i) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0]))
#define A2(T, a, i, j) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1]))
#define A3(T, a, i, j, k) \
  (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1] + (size_t)(k) * (a).strides[2]))

#define CAP {CAP}
#define FULL {FULL}
// one warp per world over its contacts (_world_list), NG = 32 / NL at a time; the rows, storage and record slots
// booked in list order by every lane (no atomics); a world with more than CAP contacts scans all contacts
const int lane = tid & (NL - 1);
const int grp = (tid & 31) >> NLB;
const unsigned gm = ((1u << NL) - 1u) << (threadIdx.x & (32 - NL));
const int w = tid >> 5;
if (w >= nefc_out.shape[0]) return;
const int ncon = min(nacon_in.data[0], naconmax);
const int nlist = wcnt.data[w];
const bool scan = nlist > CAP;
const int ncand = scan ? ncon : nlist;
int nefc = nefc_out.data[w], nnzc = efc_nnz_out.data[w], hc = hcount_out.data[w];
for (int r0 = 0; r0 < ncand; r0 += 32 / NL) {{
  __syncwarp();
  const int ci = r0 + grp;
  int conid = -1;
  if (ci < ncand) conid = scan ? ci : A2(int, wlist, w, ci);
  bool valid = conid >= 0;
  if (valid && scan) valid = A1(int, worldid_in, conid) == w;
  if (valid) valid = (A1(int, type_in, conid) & CON_CONSTRAINT) != 0;
  float incl = 0.f, pos = 0.f;
  int condim = 1, body1 = 0, body2 = 0, gb1 = 0, gb2 = 0;
  if (valid) {{
    incl = A1(float, includemargin_in, conid);
    pos = A1(float, dist_in, conid) - incl;
    valid = pos < 0.f;
    condim = A1(int, dim_in, conid);
    const int* gg = &A1(int, geom_in, conid);
    gb1 = A1(int, geom_bodyid, gg[0]);
    gb2 = A1(int, geom_bodyid, gg[1]);
    body1 = A1(int, body_weldid, gb1);
    body2 = A1(int, body_weldid, gb2);
  }}
  const int ndim = condim == 1 ? 1 : 2 * (condim - 1);
  const unsigned long long bm2 = A1(unsigned long long, body_dofmask, body2);
  const unsigned long long smask = A1(unsigned long long, body_dofmask, body1) ^ bm2;
  const int rownnz = __popcll(smask);
  int rowadr = 0, base = 0, hs = -1;
  for (int g2 = 0; g2 < 32 / NL; g2++) {{  // (constraint._reserve_efc_nnz and the atomics' order: the groups')
    const int v = __shfl_sync(FULL, (int)valid, g2 * NL), nd = __shfl_sync(FULL, ndim, g2 * NL);
    const int rn = __shfl_sync(FULL, rownnz, g2 * NL);
    if (!v) continue;
    int ra = 0, bs = 0, h = -1;
    const int nr = min(nd, njmax - nefc);
    if (nr > 0) {{
      ra = nnzc;
      nnzc += nr * rn;
      if (ra + nr * rn > njmax_nnz) ra = -1;
    }}
    if (ra >= 0) {{
      bs = nefc;
      nefc += nd;
      if (bs < njmax) {{
        h = hc++;
        if (h >= hncs || rn > HK) h = -1;
      }}
    }}
    if (g2 == grp) {{ rowadr = ra; base = bs; hs = h; }}
  }}
  if (!valid) continue;
  if (rowadr < 0) {{
    for (int dim = lane; dim < ndim; dim += NL) A2(int, efc_address_out, conid, dim) = -1;
    continue;
  }}
  const int nrow = min(ndim, njmax - base);
  for (int dim = lane; dim < ndim; dim += NL) {{
    const int efcid = base + dim;
    if (dim < nrow) {{
      A2(int, efc_address_out, conid, dim) = efcid;
      A2(int, J_rowadr_out, w, efcid) = rowadr + dim * rownnz;
      A2(int, J_rownnz_out, w, efcid) = rownnz;
    }} else {{
      A2(int, efc_address_out, conid, dim) = -1;
    }}
  }}

  // Jacobian: lane k the nonzeros k, k + NL, ...; a dof of the merged chain is on exactly one body's chain
  const float* P = &A1(float, pos_in, conid);
  const float* F = &A2(float, frame_in, conid, 0);
  const float mu1 = condim > 1 ? A2(float, friction2d_in, conid, 0) : 0.f;
  const float mu2 = condim > 1 ? A2(float, friction2d_in, conid, 1) : 0.f;
  const float* c1 = &A2(float, subtree_com_in, w, A1(int, body_rootid, body1));
  const float* c2 = &A2(float, subtree_com_in, w, A1(int, body_rootid, body2));
  float a0 = 0.f, a1 = 0.f, a2 = 0.f;
  unsigned long long rest = smask;
  for (int q = 0; q < lane && rest; q++) rest &= rest - 1;  // this lane's first entry
  for (int kc = lane; kc < rownnz; kc += NL) {{  // kc: ascending index, nnz: the (descending) sparse order
    const int nnz = rownnz - 1 - kc;
    const int dof = __ffsll((long long)rest) - 1;
    for (int q = 0; q < NL && rest; q++) rest &= rest - 1;
    const float* cd = &A2(float, cdof_in, w, dof);  // (angular, linear)
    const bool on2 = (bm2 >> dof) & 1ull;
    const float* c = on2 ? c2 : c1;
    const float o0 = P[0] - c[0], o1 = P[1] - c[1], o2 = P[2] - c[2];
    const float sg = on2 ? 1.f : -1.f;
    const float jp0 = sg * (cd[3] + cd[1] * o2 - cd[2] * o1);
    const float jp1 = sg * (cd[4] + cd[2] * o0 - cd[0] * o2);
    const float jp2 = sg * (cd[5] + cd[0] * o1 - cd[1] * o0);
    const float j0 = F[0] * jp0 + F[1] * jp1 + F[2] * jp2;
    float j1 = 0.f, j2 = 0.f;
    if (condim > 1) {{
      j1 = F[3] * jp0 + F[4] * jp1 + F[5] * jp2;
      j2 = F[6] * jp0 + F[7] * jp1 + F[8] * jp2;
    }}
    const float qv = A2(float, qvel_in, w, dof);
    a0 += j0 * qv;
    a1 += j1 * qv;
    a2 += j2 * qv;
    if (hs >= 0) {{
      float* hj = &A2(float, hJ_out, w, hs * 3 * HK + kc);
      hj[0] = j0;
      hj[HK] = j1;
      hj[2 * HK] = j2;
    }} else {{
      for (int dimid = 0; dimid < nrow; dimid++) {{
        float J = j0;
        if (condim > 1) {{
          const float t = dimid < 2 ? j1 * mu1 : j2 * mu2;
          J = (dimid & 1) ? j0 - t : j0 + t;
        }}
        const int sp = rowadr + dimid * rownnz + nnz;
        A3(int, J_colind_out, w, 0, sp) = dof;
        A3(float, J_out, w, 0, sp) = J;
      }}
    }}
  }}
  for (int o = NL / 2; o > 0; o >>= 1) {{
    a0 += __shfl_xor_sync(gm, a0, o, NL);
    a1 += __shfl_xor_sync(gm, a1, o, NL);
    a2 += __shfl_xor_sync(gm, a2, o, NL);
  }}
  if (hs >= 0 && lane == 0) {{
    A2(unsigned long long, hmask_out, w, hs) = smask;
    A2(float4, hmeta_out, w, hs) = make_float4((float)base, (float)nrow, mu1, mu2);
  }}

  // rows (constraint._efc_row, _contact_kbimp; not discrete)
  const float dt = A1(float, opt_timestep, w % opt_timestep.shape[0]);
  const float iri = A1(float, opt_impratio_invsqrt, w % opt_impratio_invsqrt.shape[0]);
  const int bw = w % body_invweight0.shape[0];
  float invw = A2(float, body_invweight0, bw, gb1) + A2(float, body_invweight0, bw, gb2);
  if (condim > 1) {{
    const float f0 = A1(float, friction_in, conid);
    invw = invw + f0 * f0 * invw;
    invw = invw * 2.f * f0 * f0 * iri * iri;
  }}
  const float* sr = &A1(float, solref_in, conid);
  const float* si = &A1(float, solimp_in, conid);
  float timeconst = sr[0];
  const float dampratio = sr[1];
  if (!(disableflags & DSBL_REFSAFE)) timeconst = fmaxf(timeconst, 2.f * dt);
  const float dmin = fminf(fmaxf(si[0], MINIMP), MAXIMP), dmax = fminf(fmaxf(si[1], MINIMP), MAXIMP);
  const float width = fmaxf(MINVAL, si[2]), mid = fminf(fmaxf(si[3], MINIMP), MAXIMP), power = fmaxf(1.f, si[4]);
  const float dmax_sq = dmax * dmax;
  const float k = sr[0] <= 0.f ? -sr[0] / fmaxf(MINVAL, dmax_sq)
                               : 1.f / fmaxf(MINVAL, dmax_sq * timeconst * timeconst * dampratio * dampratio);
  const float b = sr[1] <= 0.f ? -sr[1] / fmaxf(MINVAL, dmax) : 2.f / fmaxf(MINVAL, dmax * timeconst);
  const float imp_x = fabsf(pos) / width;
  float imp;
  if (dmin == dmax || si[2] <= MINVAL) imp = 0.5f * (dmin + dmax);
  else if (imp_x <= 0.f) imp = dmin;
  else if (imp_x >= 1.f) imp = dmax;
  else if (power == 1.f) imp = dmin + imp_x * (dmax - dmin);
  else if (imp_x <= mid) imp = fminf(fmaxf(dmin + (1.f / powf(mid, power - 1.f)) * powf(imp_x, power) * (dmax - dmin), dmin), dmax);
  else imp = fminf(fmaxf(dmin + (1.f - (1.f / powf(1.f - mid, power - 1.f)) * powf(1.f - imp_x, power)) * (dmax - dmin), dmin), dmax);
  const float D = 1.f / fmaxf(invw * (1.f - imp) / imp, MINVAL);
  const int type = condim == 1 ? T_FL : T_PYR;
  for (int dimid = lane; dimid < nrow; dimid += NL) {{
    const int efcid = base + dimid;
    float jqv = a0;
    if (condim > 1) {{
      const float t = dimid < 2 ? a1 * mu1 : a2 * mu2;
      jqv = (dimid & 1) ? a0 - t : a0 + t;
    }}
#if !LEANROWS
    A2(float, Jqvel_out, w, efcid) = jqv;
    A2(float, pos_out, w, efcid) = pos + incl;
    A2(float, margin_out, w, efcid) = incl;
    A2(float, vel_out, w, efcid) = jqv;
#endif
    A2(int, type_out, w, efcid) = type;
    A2(int, id_out, w, efcid) = conid;
    A2(float, D_out, w, efcid) = D;
    A2(float, aref_out, w, efcid) = -k * imp * pos - b * jqv;
    A2(float, frictionloss_out, w, efcid) = 0.f;
  }}
}}
__syncwarp();
if ((tid & 31) == 0) {{
  nefc_out.data[w] = nefc;
  efc_nnz_out.data[w] = nnzc;
  hcount_out.data[w] = hc;
  wcnt.data[w] = 0;  // (the next step's _world_list starts from zero)
}}
"""


@cache_kernel
def _contact_rows_native(hk: int, lean_rows: bool = False, nl: int = 8, world: bool = False):
  src = (_SRC_WORLD if world else _SRC).format(
    CAP=_CAP,
    FULL="0xffffffffu",
    HK=hk,
    NL=nl,
    EXP=int(os.environ.get("MJW_CF_EXP", "0")),
    NLB=nl.bit_length() - 1,
    LEANROWS=int(lean_rows),
    CON_CONSTRAINT=int(types.ContactType.CONSTRAINT),
    T_PYR=int(types.ConstraintType.CONTACT_PYRAMIDAL),
    T_FL=int(types.ConstraintType.CONTACT_FRICTIONLESS),
    MINVAL=repr(float(types.MJ_MINVAL)),
    MINIMP=repr(float(types.MJ_MINIMP)),
    MAXIMP=repr(float(types.MJ_MAXIMP)),
    DSBL_REFSAFE=int(types.DisableBit.REFSAFE),
  )

  @wp.func_native(src)
  def rows(
    tid: int,
    opt_timestep: wp.array[float],
    disableflags: int,
    opt_impratio_invsqrt: wp.array[float],
    body_rootid: wp.array[int],
    body_weldid: wp.array[int],
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    body_invweight0: wp.array2d[wp.vec2],
    body_dofmask: wp.array[wp.uint64],
    geom_bodyid: wp.array[int],
    qvel_in: wp.array2d[float],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    njmax: int,
    njmax_nnz: int,
    naconmax: int,
    nacon_in: wp.array[int],
    dist_in: wp.array[float],
    dim_in: wp.array[int],
    includemargin_in: wp.array[float],
    worldid_in: wp.array[int],
    geom_in: wp.array[wp.vec2i],
    type_in: wp.array[int],
    pos_in: wp.array[wp.vec3],
    frame_in: wp.array2d[wp.vec3],
    friction2d_in: wp.array2d[float],
    friction_in: wp.array[types.vec5],
    solref_in: wp.array[wp.vec2],
    solimp_in: wp.array[types.vec5],
    per_pass: int,
    nefc_out: wp.array[int],
    efc_address_out: wp.array2d[int],
    J_rownnz_out: wp.array2d[int],
    J_rowadr_out: wp.array2d[int],
    J_colind_out: wp.array3d[int],
    J_out: wp.array3d[float],
    Jqvel_out: wp.array2d[float],
    type_out: wp.array2d[int],
    id_out: wp.array2d[int],
    pos_out: wp.array2d[float],
    margin_out: wp.array2d[float],
    D_out: wp.array2d[float],
    vel_out: wp.array2d[float],
    aref_out: wp.array2d[float],
    frictionloss_out: wp.array2d[float],
    efc_nnz_out: wp.array[int],
    hcount_out: wp.array[int],
    hmeta_out: wp.array2d[wp.vec4],
    hmask_out: wp.array2d[wp.uint64],
    hJ_out: wp.array2d[float],
    hncs: int,
    wcnt: wp.array[int],
    wlist: wp.array2d[int],
  ): ...

  @wp.kernel(module="unique", enable_backward=False, grid_stride=False)
  def kernel(
    opt_timestep: wp.array[float],
    disableflags: int,
    opt_impratio_invsqrt: wp.array[float],
    body_rootid: wp.array[int],
    body_weldid: wp.array[int],
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    body_invweight0: wp.array2d[wp.vec2],
    body_dofmask: wp.array[wp.uint64],
    geom_bodyid: wp.array[int],
    qvel_in: wp.array2d[float],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    njmax: int,
    njmax_nnz: int,
    naconmax: int,
    nacon_in: wp.array[int],
    dist_in: wp.array[float],
    dim_in: wp.array[int],
    includemargin_in: wp.array[float],
    worldid_in: wp.array[int],
    geom_in: wp.array[wp.vec2i],
    type_in: wp.array[int],
    pos_in: wp.array[wp.vec3],
    frame_in: wp.array2d[wp.vec3],
    friction2d_in: wp.array2d[float],
    friction_in: wp.array[types.vec5],
    solref_in: wp.array[wp.vec2],
    solimp_in: wp.array[types.vec5],
    per_pass: int,
    nefc_out: wp.array[int],
    efc_address_out: wp.array2d[int],
    J_rownnz_out: wp.array2d[int],
    J_rowadr_out: wp.array2d[int],
    J_colind_out: wp.array3d[int],
    J_out: wp.array3d[float],
    Jqvel_out: wp.array2d[float],
    type_out: wp.array2d[int],
    id_out: wp.array2d[int],
    pos_out: wp.array2d[float],
    margin_out: wp.array2d[float],
    D_out: wp.array2d[float],
    vel_out: wp.array2d[float],
    aref_out: wp.array2d[float],
    frictionloss_out: wp.array2d[float],
    efc_nnz_out: wp.array[int],
    hcount_out: wp.array[int],
    hmeta_out: wp.array2d[wp.vec4],
    hmask_out: wp.array2d[wp.uint64],
    hJ_out: wp.array2d[float],
    hncs: int,
    wcnt: wp.array[int],
    wlist: wp.array2d[int],
  ):
    tid = wp.tid()
    rows(
      tid,
      opt_timestep,
      disableflags,
      opt_impratio_invsqrt,
      body_rootid,
      body_weldid,
      body_dofnum,
      body_dofadr,
      body_invweight0,
      body_dofmask,
      geom_bodyid,
      qvel_in,
      subtree_com_in,
      cdof_in,
      njmax,
      njmax_nnz,
      naconmax,
      nacon_in,
      dist_in,
      dim_in,
      includemargin_in,
      worldid_in,
      geom_in,
      type_in,
      pos_in,
      frame_in,
      friction2d_in,
      friction_in,
      solref_in,
      solimp_in,
      per_pass,
      nefc_out,
      efc_address_out,
      J_rownnz_out,
      J_rowadr_out,
      J_colind_out,
      J_out,
      Jqvel_out,
      type_out,
      id_out,
      pos_out,
      margin_out,
      D_out,
      vel_out,
      aref_out,
      frictionloss_out,
      efc_nnz_out,
      hcount_out,
      hmeta_out,
      hmask_out,
      hJ_out,
      hncs,
      wcnt,
      wlist,
    )

  return kernel


_WORLD = os.environ.get("MJW_CF_WORLD", "1") == "1"  # experiment: one warp per world over its contact list
_CAP = int(os.environ.get("MJW_CF_CAP", "128"))
_WBUF = {}


@wp.kernel(enable_backward=False)
def _world_list(
  naconmax: int,
  nacon_in: wp.array[int],
  type_in: wp.array[int],
  dist_in: wp.array[float],
  includemargin_in: wp.array[float],
  worldid_in: wp.array[int],
  wcnt_out: wp.array[int],
  wlist_out: wp.array2d[int],
):
  cid = wp.tid()
  if cid >= wp.min(nacon_in[0], naconmax):
    return
  if not (type_in[cid] & types.ContactType.CONSTRAINT):
    return
  if not (dist_in[cid] - includemargin_in[cid] < 0.0):
    return
  w = worldid_in[cid]
  k = wp.atomic_add(wcnt_out, w, 1)  # kernel_analyzer: ignore[atomic]
  if k < wlist_out.shape[1]:
    wlist_out[w, k] = cid


def _world_buffers(d: types.Data):
  key = id(d.nefc)
  if key not in _WBUF or _WBUF[key][0] is not d.nefc:
    dev = d.nefc.device
    _WBUF[key] = (d.nefc, wp.zeros(d.nworld, dtype=int, device=dev), wp.zeros((d.nworld, _CAP), dtype=int, device=dev))
  return _WBUF[key][1:]


def launch(m: types.Model, d: types.Data, hk: int, per_pass: int, efc_nnz, frame2d, friction2d, hand, hncs: int, dim: int):
  # lean (MJW_CF_LEANROWS): no efc pos / margin / vel / Jqvel for the contact rows (no solver reads them; sensors can)
  lean_rows = _LEANROWS and (m.nsensor == 0 or bool(m.opt.disableflags & types.DisableBit.SENSOR))
  wcnt, wlist = _world_buffers(d) if _WORLD else (None, None)
  if _WORLD:
    wp.launch(
      _world_list,
      dim=d.naconmax,
      inputs=[d.naconmax, d.nacon, d.contact.type, d.contact.dist, d.contact.includemargin, d.contact.worldid],
      outputs=[wcnt, wlist],
    )
  wp.launch(
    _contact_rows_native(hk, lean_rows, _NL, _WORLD),
    dim=32 * d.nworld if _WORLD else dim // 8 * _NL,
    inputs=[
      m.opt.timestep,
      int(m.opt.disableflags),
      m.opt.impratio_invsqrt,
      m.body_rootid,
      m.body_weldid,
      m.body_dofnum,
      m.body_dofadr,
      m.body_invweight0,
      m._body_dofmask,
      m.geom_bodyid,
      d.qvel,
      d.subtree_com,
      d.cdof,
      d.njmax,
      d.njmax_nnz,
      d.naconmax,
      d.nacon,
      d.contact.dist,
      d.contact.dim,
      d.contact.includemargin,
      d.contact.worldid,
      d.contact.geom,
      d.contact.type,
      d.contact.pos,
      frame2d,
      friction2d,
      d.contact.friction,
      d.contact.solref,
      d.contact.solimp,
      per_pass,
      d.nefc,
      d.contact.efc_address,
      d.efc.J_rownnz,
      d.efc.J_rowadr,
      d.efc.J_colind,
      d.efc.J,
      d.efc.Jqvel,
      d.efc.type,
      d.efc.id,
      d.efc.pos,
      d.efc.margin,
      d.efc.D,
      d.efc.vel,
      d.efc.aref,
      d.efc.frictionloss,
      efc_nnz,
      *hand,
      hncs,
      wcnt,
      wlist,
    ],
  )
