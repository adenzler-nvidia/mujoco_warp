"""Contact rows per world (experiment, MJW_CW): one warp per world over its active contacts.

contact_cn's kernel takes NL lanes per contact in the order the narrowphase emitted them; each contact walks a chain of
dependent loads (contact -> geom -> body -> weld body -> dof masks) and three dependent atomics per world (J storage,
rows, record slot). Here a bucket pass lists every world's active contacts; then one warp per world reads its contacts
in parallel (a lane each), takes their static handles from one 48-byte pair record (io: m._contact_prec), reserves
rows / storage / record slots by warp prefix sums (no atomics, a deterministic order) and computes the record
Jacobians HK lanes per contact, the owner's header broadcast by shuffles.
"""

import os

import warp as wp

from mujoco_warp._src import types
from mujoco_warp._src.warp_util import cache_kernel

_ON = os.environ.get("MJW_CW", "0") == "1"  # (slower: per-world latency; see ANALYSIS_8K)
_G = int(os.environ.get("MJW_CW_G", "8"))  # lanes per world (32 / G worlds per warp)
_MINB = int(os.environ.get("MJW_CW_MINB", "0"))  # experiment: __launch_bounds__ min blocks (of 128) per SM
_LB = (128, _MINB) if _MINB else None


def applicable(m: types.Model, d: types.Data, hk: int, nplean: bool) -> bool:
  return _ON and nplean and getattr(m, "_contact_prec", None) is not None and hk in (4, 8, 16, 32) and d.qpos.device.is_cuda


@wp.kernel(module="unique", enable_backward=False)
def _bucket(
  naconmax: int,
  nacon_in: wp.array[int],
  dist_in: wp.array[float],
  includemargin_in: wp.array[float],
  type_in: wp.array[int],
  worldid_in: wp.array[int],
  wcnt_out: wp.array[int],
  wlist_out: wp.array2d[int],
  efc_address_out: wp.array2d[int],
):
  c = wp.tid()
  if c >= wp.min(nacon_in[0], naconmax):
    return
  k = int(-1)
  if (type_in[c] & int(types.ContactType.CONSTRAINT)) != 0 and dist_in[c] - includemargin_in[c] < 0.0:
    w = worldid_in[c]
    k = wp.atomic_add(wcnt_out, w, 1)  # kernel_analyzer: ignore[atomic]
    if k < wlist_out.shape[1]:
      wlist_out[w, k] = c
      return
  for i in range(efc_address_out.shape[1]):  # (no rows: inactive, or over the world's list capacity)
    efc_address_out[c, i] = -1


_SRC = r"""
#define HK {HK}
#define G {G}
#define LEANREC {LEANREC}
#define LEANROWS {LEANROWS}
#define MINMU {MINMU}f
#define T_PYR {T_PYR}
#define T_FL {T_FL}
#define MINVAL {MINVAL}f
#define MINIMP {MINIMP}f
#define MAXIMP {MAXIMP}f
#define DSBL_REFSAFE {DSBL_REFSAFE}
#define FULL 0xffffffffu
#define RW (HK < G ? HK : G)
#define A1(T, a, i) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0]))
#define A2(T, a, i, j) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1]))
#define A3(T, a, i, j, k) \
  (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1] + (size_t)(k) * (a).strides[2]))
// G lanes per world (32 / G worlds per warp); a lane per contact, then per Jacobian entry
const int lane = tid & 31, gl = lane & (G - 1), gbase = lane & ~(G - 1);
const int w = tid / G;
const bool wv = w < nworld;
const unsigned lt = (1u << gl) - 1u;
auto gbits = [&](bool pr) {{ return (unsigned)((__ballot_sync(FULL, pr) >> gbase) & (G == 32 ? FULL : ((1u << G) - 1u))); }};
auto scan = [&](int v) {{  // inclusive prefix sum over the world's lanes
  for (int o = 1; o < G; o <<= 1) {{
    const int y = __shfl_up_sync(FULL, v, o, G);
    if (gl >= o) v += y;
  }}
  return v;
}};
auto last = [&](int v) {{ return __shfl_sync(FULL, v, G - 1, G); }};
auto nth = [](unsigned long long mk, int n) {{
  const unsigned lo = (unsigned)mk;
  const int pl = __popc(lo);
  return n < pl ? (int)__fns(lo, 0, n + 1) : 32 + (int)__fns((unsigned)(mk >> 32), 0, n - pl + 1);
}};
const int ncw = wv ? min(wcnt.data[w], wlist.shape[1]) : 0;
int nefc0 = 0, nnz0 = 0, hc0 = 0;
float dt = 0.f, iri = 0.f;
int bw = 0;
if (wv) {{
  nefc0 = nefc_out.data[w];
  nnz0 = efc_nnz_out.data[w];
  hc0 = hcount_out.data[w];
  dt = A1(float, opt_timestep, w % opt_timestep.shape[0]);
  iri = A1(float, opt_impratio_invsqrt, w % opt_impratio_invsqrt.shape[0]);
  bw = w % body_invweight0.shape[0];
}}
for (int c0 = 0; __any_sync(FULL, c0 < ncw); c0 += G) {{
  const int c = c0 + gl;
  const bool valid = c < ncw;
  // a lane per contact: its fields and its pair record, every load independent of the others
  int conid = 0, condim = 1, g0 = 0, g1 = 0;
  float incl = 0.f, dist = 0.f, P[3] = {{0.f, 0.f, 0.f}}, F[9];
  for (int q = 0; q < 9; q++) F[q] = 0.f;
  int4 ra = make_int4(0, 0, 0, 0), rb = ra, rc = ra;
  if (valid) {{
    conid = A2(int, wlist, w, c);
    incl = A1(float, includemargin_in, conid);
    dist = A1(float, dist_in, conid);
    condim = A1(int, dim_in, conid);
    const int2 gg = *reinterpret_cast<const int2*>(&A1(int, geom_in, conid));
    g0 = gg.x;
    g1 = gg.y;
    const float* pp = &A1(float, pos_in, conid);
    P[0] = pp[0]; P[1] = pp[1]; P[2] = pp[2];
    const float* ff = &A2(float, frame_in, conid, 0);
    for (int q = 0; q < 9; q++) F[q] = ff[q];
    const int4* rp = reinterpret_cast<const int4*>(&A2(int, prec, g0 * ngeom_t + g1, 0));
    ra = rp[0];
    rb = rp[1];
    rc = rp[2];
  }}
  const float pos = dist - incl;
  const int gb1 = ra.x, gb2 = ra.y, pid = rb.z;
  const unsigned long long smask = (unsigned long long)(unsigned)rc.x | ((unsigned long long)(unsigned)rc.y << 32);
  const unsigned long long bm2 = (unsigned long long)(unsigned)rc.z | ((unsigned long long)(unsigned)rc.w << 32);
  const int ndim = valid ? (condim == 1 ? 1 : 2 * (condim - 1)) : 0;
  const int rownnz = __popcll(smask);
  // reservations by prefix sums (the atomic kernel's semantics: rows reserved only when the J storage fits)
  int base = nefc0 + scan(ndim) - ndim;
  int nr = valid ? min(ndim, njmax - base) : 0;
  int nnz = nr > 0 ? nr * rownnz : 0;
  int rowadr = nnz0 + scan(nnz) - nnz;
  int add_nefc, add_nnz;
  if (__any_sync(FULL, nr > 0 && rowadr + nnz > njmax_nnz)) {{  // (storage overflow: the contacts one at a time)
    int nf = nefc0, nz = nnz0;
    for (int k = 0; k < G; k++) {{
      const int kd = __shfl_sync(FULL, ndim, k, G), kr = __shfl_sync(FULL, rownnz, k, G);
      if (kd == 0) continue;
      const int knr = min(kd, njmax - nf);
      int kadr = 0, kb = 0;
      if (knr > 0) {{
        kadr = nz;
        nz += knr * kr;
        if (kadr + knr * kr > njmax_nnz) kadr = -1;
      }}
      if (kadr >= 0) {{
        kb = nf;
        nf += kd;
      }}
      if (gl == k) {{
        rowadr = kadr;
        base = kb;
        nr = knr;
      }}
    }}
    add_nefc = nf - nefc0;
    add_nnz = nz - nnz0;
  }} else {{
    add_nefc = last(base + ndim) - nefc0;
    add_nnz = last(rowadr + nnz) - nnz0;
  }}
  const bool straddle = valid && rowadr >= 0 && base + ndim > njmax;  // (constraint._reject_contact_efc)
  const bool rows_ok = valid && rowadr >= 0 && !straddle;
  const int sreq = rows_ok ? 1 : 0;
  int hs = hc0 + scan(sreq) - sreq;
  const int add_hc = last(hs + sreq) - hc0;
  if (!sreq || hs >= hncs || rownnz > HK) hs = -1;
  nefc0 += add_nefc;
  nnz0 += add_nnz;
  hc0 += add_hc;
  const int nrow = rows_ok ? ndim : 0;
  for (int dim = 0; straddle && dim < njmax - base; dim++) {{  // (a contact straddling njmax is dropped whole)
    A2(int, J_rownnz_out, w, base + dim) = 0;
    A2(int, J_rowadr_out, w, base + dim) = njmax_nnz;
    A2(float, D_out, w, base + dim) = 0.f;
    A2(float, aref_out, w, base + dim) = 0.f;
    A2(int, type_out, w, base + dim) = -1;
    A2(int, id_out, w, base + dim) = -1;
  }}

  // addresses (every slot of the contact: the narrowphase left them to us)
  if (valid) {{
    for (int dim = 0; dim < efc_address_out.shape[1]; dim++) {{
      const bool on = rows_ok && dim < nrow;
      A2(int, efc_address_out, conid, dim) = on ? base + dim : -1;
      if (on && !(LEANREC && hs >= 0)) {{
        A2(int, J_rowadr_out, w, base + dim) = rowadr + dim * rownnz;
        A2(int, J_rownnz_out, w, base + dim) = rownnz;
      }}
    }}
  }}

  // the rows' parameters (collision_core.contact_material_params, constraint._efc_row / _contact_kbimp)
  float mu1 = 0.f, Dr = 0.f, karef = 0.f, bref = 0.f;
  float o1[3] = {{0.f, 0.f, 0.f}}, o2[3] = {{0.f, 0.f, 0.f}};
  if (rows_ok && nrow > 0) {{
    float pf0, psr[2], psi[5];
    if (pid >= 0) {{
      pf0 = fmaxf(MINMU, A2(float, pair_friction, w % pair_friction.shape[0], pid));
      const float* r = &A2(float, pair_solref, w % pair_solref.shape[0], pid);
      psr[0] = r[0];
      psr[1] = r[1];
      const float* im = &A2(float, pair_solimp, w % pair_solimp.shape[0], pid);
      for (int q = 0; q < 5; q++) psi[q] = im[q];
    }} else {{
      const int fr = w % geom_friction.shape[0];
      const int rf = w % geom_solref.shape[0], im = w % geom_solimp.shape[0];
      const int p1 = A1(int, geom_priority, g0), p2 = A1(int, geom_priority, g1);
      const float f1 = A2(float, geom_friction, fr, g0), f2 = A2(float, geom_friction, fr, g1);
      float mix;
      if (p1 > p2) {{ mix = 1.f; pf0 = f1; }}
      else if (p2 > p1) {{ mix = 0.f; pf0 = f2; }}
      else {{
        mix = 0.5f;
        pf0 = fmaxf(f1, f2);
      }}
      pf0 = fmaxf(MINMU, pf0);
      const float* r1 = &A2(float, geom_solref, rf, g0);
      const float* r2 = &A2(float, geom_solref, rf, g1);
      if (p1 != p2) {{  // (the higher-priority geom's solref, as mj_contactParam)
        const float* rw = p1 > p2 ? r1 : r2;
        psr[0] = rw[0];
        psr[1] = rw[1];
      }} else if (r1[0] > 0.f && r2[0] > 0.f) {{
        psr[0] = mix * r1[0] + (1.f - mix) * r2[0];
        psr[1] = mix * r1[1] + (1.f - mix) * r2[1];
      }} else {{
        psr[0] = fminf(r1[0], r2[0]);
        psr[1] = fminf(r1[1], r2[1]);
      }}
      const float* i1 = &A2(float, geom_solimp, im, g0);
      const float* i2 = &A2(float, geom_solimp, im, g1);
      for (int q = 0; q < 5; q++) psi[q] = mix * i1[q] + (1.f - mix) * i2[q];
    }}
    mu1 = condim > 1 ? pf0 : 0.f;
    const float* c1 = &A2(float, subtree_com_in, w, rb.x);
    const float* c2 = &A2(float, subtree_com_in, w, rb.y);
    for (int q = 0; q < 3; q++) {{
      o1[q] = P[q] - c1[q];
      o2[q] = P[q] - c2[q];
    }}
    float invw = A2(float, body_invweight0, bw, gb1) + A2(float, body_invweight0, bw, gb2);
    if (condim > 1) {{
      invw = invw + pf0 * pf0 * invw;
      invw = invw * 2.f * pf0 * pf0 * iri * iri;
    }}
    float timeconst = psr[0];
    const float dampratio = psr[1];
    if (!(disableflags & DSBL_REFSAFE)) timeconst = fmaxf(timeconst, 2.f * dt);
    const float dmin = fminf(fmaxf(psi[0], MINIMP), MAXIMP), dmax = fminf(fmaxf(psi[1], MINIMP), MAXIMP);
    const float width = fmaxf(MINVAL, psi[2]), mid = fminf(fmaxf(psi[3], MINIMP), MAXIMP), power = fmaxf(1.f, psi[4]);
    const float dmax_sq = dmax * dmax;
    const float kk = psr[0] <= 0.f ? -psr[0] / fmaxf(MINVAL, dmax_sq)
                                   : 1.f / fmaxf(MINVAL, dmax_sq * timeconst * timeconst * dampratio * dampratio);
    bref = psr[1] <= 0.f ? -psr[1] / fmaxf(MINVAL, dmax) : 2.f / fmaxf(MINVAL, dmax * timeconst);
    const float imp_x = fabsf(pos) / width;
    float imp;
    if (dmin == dmax || psi[2] <= MINVAL) imp = 0.5f * (dmin + dmax);
    else if (imp_x <= 0.f) imp = dmin;
    else if (imp_x >= 1.f) imp = dmax;
    else if (power == 1.f) imp = dmin + imp_x * (dmax - dmin);
    else if (imp_x <= mid) imp = fminf(fmaxf(dmin + (1.f / powf(mid, power - 1.f)) * powf(imp_x, power) * (dmax - dmin), dmin), dmax);
    else imp = fminf(fmaxf(dmin + (1.f - (1.f / powf(1.f - mid, power - 1.f)) * powf(1.f - imp_x, power)) * (dmax - dmin), dmin), dmax);
    Dr = 1.f / fmaxf(invw * (1.f - imp) / imp, MINVAL);
    karef = -kk * imp * pos;
  }}

  // record Jacobians: entry i of the world's records on lane i mod G (zeros past the support); J qvel summed in
  // aligned RW-lane segments, accumulated by the owner over the passes
  float a0 = 0.f, a1 = 0.f, a2 = 0.f;
  const unsigned rbits = gbits(hs >= 0);
  const int nit = __popc(rbits) * HK;
  const int myj = hs >= 0 ? __popc(rbits & lt) : -1;
  for (int it0 = 0; __any_sync(FULL, it0 < nit); it0 += G) {{
    const int i = it0 + gl, j = i / HK, kc = i % HK;
    const bool act = i < nit;
    const int own = act ? gbase + (int)__fns(rbits, 0, j + 1) : lane;
    float fo[9], oo1[3], oo2[3];
    for (int q = 0; q < 9; q++) fo[q] = __shfl_sync(FULL, F[q], own);
    for (int q = 0; q < 3; q++) {{
      oo1[q] = __shfl_sync(FULL, o1[q], own);
      oo2[q] = __shfl_sync(FULL, o2[q], own);
    }}
    const unsigned smo_lo = __shfl_sync(FULL, (unsigned)smask, own), smo_hi = __shfl_sync(FULL, (unsigned)(smask >> 32), own);
    const unsigned bmo_lo = __shfl_sync(FULL, (unsigned)bm2, own), bmo_hi = __shfl_sync(FULL, (unsigned)(bm2 >> 32), own);
    const int hso = __shfl_sync(FULL, hs, own), cdo = __shfl_sync(FULL, condim, own);
    const unsigned long long smo = (unsigned long long)smo_lo | ((unsigned long long)smo_hi << 32);
    float j0v = 0.f, j1v = 0.f, j2v = 0.f, qv = 0.f;
    if (act && kc < __popcll(smo)) {{
      const unsigned long long bmo = (unsigned long long)bmo_lo | ((unsigned long long)bmo_hi << 32);
      const int dof = nth(smo, kc);
      const float2* cd2 = reinterpret_cast<const float2*>(&A2(float, cdof_in, w, dof));
      const float2 ca = cd2[0], cb = cd2[1], cc = cd2[2];
      qv = A2(float, qvel_in, w, dof);
      const bool on2 = (bmo >> dof) & 1ull;
      const float ox = on2 ? oo2[0] : oo1[0], oy = on2 ? oo2[1] : oo1[1], oz = on2 ? oo2[2] : oo1[2];
      const float sg = on2 ? 1.f : -1.f;
      const float jp0 = sg * (cb.y + ca.y * oz - cb.x * oy);
      const float jp1 = sg * (cc.x + cb.x * ox - ca.x * oz);
      const float jp2 = sg * (cc.y + ca.x * oy - ca.y * ox);
      j0v = fo[0] * jp0 + fo[1] * jp1 + fo[2] * jp2;
      if (cdo > 1) {{
        j1v = fo[3] * jp0 + fo[4] * jp1 + fo[5] * jp2;
        j2v = fo[6] * jp0 + fo[7] * jp1 + fo[8] * jp2;
      }}
    }}
    if (act) {{
      float* hj = &A2(float, hJ_out, w, hso * 3 * HK + kc);
      hj[0] = j0v;
      hj[HK] = j1v;
      hj[2 * HK] = j2v;
    }}
    float p0 = j0v * qv, p1 = j1v * qv, p2 = j2v * qv;
    for (int o = RW / 2; o > 0; o >>= 1) {{
      p0 += __shfl_xor_sync(FULL, p0, o);
      p1 += __shfl_xor_sync(FULL, p1, o);
      p2 += __shfl_xor_sync(FULL, p2, o);
    }}
    const bool mine = myj >= 0 && myj * HK < it0 + G && (myj + 1) * HK > it0;
    const int src = mine ? gbase + max(myj * HK - it0, 0) : lane;
    const float s0 = __shfl_sync(FULL, p0, src), s1 = __shfl_sync(FULL, p1, src), s2 = __shfl_sync(FULL, p2, src);
    if (mine) {{ a0 += s0; a1 += s1; a2 += s2; }}
  }}
  // contacts with rows but no record slot: the sparse rows, the world's lanes on one contact at a time
  for (unsigned nb = gbits(rows_ok && hs < 0 && nrow > 0); __any_sync(FULL, nb != 0u); nb &= nb - 1) {{
    const int k = nb ? __ffs(nb) - 1 : 0;
    const int own = gbase + k;
    float fo[9], oo1[3], oo2[3];
    for (int q = 0; q < 9; q++) fo[q] = __shfl_sync(FULL, F[q], own);
    for (int q = 0; q < 3; q++) {{
      oo1[q] = __shfl_sync(FULL, o1[q], own);
      oo2[q] = __shfl_sync(FULL, o2[q], own);
    }}
    const unsigned long long smo = (unsigned long long)__shfl_sync(FULL, (unsigned)smask, own) |
                                   ((unsigned long long)__shfl_sync(FULL, (unsigned)(smask >> 32), own) << 32);
    const unsigned long long bmo = (unsigned long long)__shfl_sync(FULL, (unsigned)bm2, own) |
                                   ((unsigned long long)__shfl_sync(FULL, (unsigned)(bm2 >> 32), own) << 32);
    const int nnzo = __popcll(smo), cdo = __shfl_sync(FULL, condim, own), adr = __shfl_sync(FULL, rowadr, own);
    const int nro = __shfl_sync(FULL, nrow, own);
    const float m1 = __shfl_sync(FULL, mu1, own);
    float p0 = 0.f, p1 = 0.f, p2 = 0.f;
    if (nb) {{
      for (int kc = gl; kc < nnzo; kc += G) {{
        const int dof = nth(smo, kc);
        const float* cd = &A2(float, cdof_in, w, dof);
        const bool on2 = (bmo >> dof) & 1ull;
        const float* o = on2 ? oo2 : oo1;
        const float sg = on2 ? 1.f : -1.f;
        const float jp0 = sg * (cd[3] + cd[1] * o[2] - cd[2] * o[1]);
        const float jp1 = sg * (cd[4] + cd[2] * o[0] - cd[0] * o[2]);
        const float jp2 = sg * (cd[5] + cd[0] * o[1] - cd[1] * o[0]);
        const float j0v = fo[0] * jp0 + fo[1] * jp1 + fo[2] * jp2;
        float j1v = 0.f, j2v = 0.f;
        if (cdo > 1) {{
          j1v = fo[3] * jp0 + fo[4] * jp1 + fo[5] * jp2;
          j2v = fo[6] * jp0 + fo[7] * jp1 + fo[8] * jp2;
        }}
        const float qv = A2(float, qvel_in, w, dof);
        p0 += j0v * qv;
        p1 += j1v * qv;
        p2 += j2v * qv;
        for (int dimid = 0; dimid < nro; dimid++) {{
          float J = j0v;
          if (cdo > 1) {{
            const float t = dimid < 2 ? j1v * m1 : j2v * m1;
            J = (dimid & 1) ? j0v - t : j0v + t;
          }}
          const int sp = adr + dimid * nnzo + (nnzo - 1 - kc);
          A3(int, J_colind_out, w, 0, sp) = dof;
          A3(float, J_out, w, 0, sp) = J;
        }}
      }}
    }}
    for (int o = G / 2; o > 0; o >>= 1) {{
      p0 += __shfl_xor_sync(FULL, p0, o);
      p1 += __shfl_xor_sync(FULL, p1, o);
      p2 += __shfl_xor_sync(FULL, p2, o);
    }}
    if (nb && gl == k) {{ a0 = p0; a1 = p1; a2 = p2; }}
  }}
  if (hs >= 0) {{  // the slot's 32-byte record (meta, mask)
    A2(float4, hmeta_out, w, hs) = make_float4((float)base, (float)nrow, mu1, mu1);
    *(float4*)&A2(unsigned long long, hmask_out, w, hs) =
      make_float4(__int_as_float((int)(smask & 0xffffffffull)), __int_as_float((int)(smask >> 32)),
                  __int_as_float(rowadr), __int_as_float(conid | (condim << 28)));
  }}
  // rows: the contact's lane
  if (rows_ok && nrow > 0) {{
    const int type = condim == 1 ? T_FL : T_PYR;
    for (int dimid = 0; dimid < nrow; dimid++) {{
      const int efcid = base + dimid;
      float jqv = a0;
      if (condim > 1) {{
        const float t = dimid < 2 ? a1 * mu1 : a2 * mu1;
        jqv = (dimid & 1) ? a0 - t : a0 + t;
      }}
#if !LEANROWS
      A2(float, Jqvel_out, w, efcid) = jqv;
      A2(float, pos_out, w, efcid) = pos + incl;
      A2(float, margin_out, w, efcid) = incl;
      A2(float, vel_out, w, efcid) = jqv;
#endif
      A2(float, D_out, w, efcid) = Dr;
      A2(float, aref_out, w, efcid) = karef - bref * jqv;
      if (LEANREC && hs >= 0) continue;
      A2(int, type_out, w, efcid) = type;
      A2(int, id_out, w, efcid) = conid;
      A2(float, frictionloss_out, w, efcid) = 0.f;
    }}
  }}
}}
if (wv && gl == 0) {{
  nefc_out.data[w] = nefc0;
  efc_nnz_out.data[w] = nnz0;
  hcount_out.data[w] = hc0;
  wcnt.data[w] = 0;  // (the bucket pass of the next step counts from zero)
}}
"""


@cache_kernel
def _rows_world(hk: int, lean_rows: bool, leanrec: bool, layout: tuple = ()):
  src = _SRC.format(
    HK=hk,
    G=_G,
    LEANREC=int(leanrec),
    LEANROWS=int(lean_rows),
    MINMU=repr(float(types.MJ_MINMU)),
    T_PYR=int(types.ConstraintType.CONTACT_PYRAMIDAL),
    T_FL=int(types.ConstraintType.CONTACT_FRICTIONLESS),
    MINVAL=repr(float(types.MJ_MINVAL)),
    MINIMP=repr(float(types.MJ_MINIMP)),
    MAXIMP=repr(float(types.MJ_MAXIMP)),
    DSBL_REFSAFE=int(types.DisableBit.REFSAFE),
  )
  if layout:
    from mujoco_warp._src import kin_cn  # noqa: PLC0415

    src = kin_cn._bake(src, layout)

  @wp.func_native(src)
  def rows(
    tid: int,
    nworld: int,
    opt_timestep: wp.array[float],
    disableflags: int,
    opt_impratio_invsqrt: wp.array[float],
    body_invweight0: wp.array2d[wp.vec2],
    qvel_in: wp.array2d[float],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    njmax: int,
    njmax_nnz: int,
    dist_in: wp.array[float],
    dim_in: wp.array[int],
    includemargin_in: wp.array[float],
    geom_in: wp.array[wp.vec2i],
    pos_in: wp.array[wp.vec3],
    frame_in: wp.array2d[wp.vec3],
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
    geom_priority: wp.array[int],
    geom_friction: wp.array2d[wp.vec3],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[types.vec5],
    pair_friction: wp.array2d[types.vec5],
    pair_solref: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[types.vec5],
    prec: wp.array2d[int],
    ngeom_t: int,
    wcnt: wp.array[int],
    wlist: wp.array2d[int],
  ): ...

  @wp.kernel(module="unique", enable_backward=False, grid_stride=False, launch_bounds=_LB)
  def kernel(
    nworld: int,
    opt_timestep: wp.array[float],
    disableflags: int,
    opt_impratio_invsqrt: wp.array[float],
    body_invweight0: wp.array2d[wp.vec2],
    qvel_in: wp.array2d[float],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    njmax: int,
    njmax_nnz: int,
    dist_in: wp.array[float],
    dim_in: wp.array[int],
    includemargin_in: wp.array[float],
    geom_in: wp.array[wp.vec2i],
    pos_in: wp.array[wp.vec3],
    frame_in: wp.array2d[wp.vec3],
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
    geom_priority: wp.array[int],
    geom_friction: wp.array2d[wp.vec3],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[types.vec5],
    pair_friction: wp.array2d[types.vec5],
    pair_solref: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[types.vec5],
    prec: wp.array2d[int],
    ngeom_t: int,
    wcnt: wp.array[int],
    wlist: wp.array2d[int],
  ):
    tid = wp.tid()
    rows(
      tid,
      nworld,
      opt_timestep,
      disableflags,
      opt_impratio_invsqrt,
      body_invweight0,
      qvel_in,
      subtree_com_in,
      cdof_in,
      njmax,
      njmax_nnz,
      dist_in,
      dim_in,
      includemargin_in,
      geom_in,
      pos_in,
      frame_in,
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
      geom_priority,
      geom_friction,
      geom_solref,
      geom_solimp,
      pair_friction,
      pair_solref,
      pair_solimp,
      prec,
      ngeom_t,
      wcnt,
      wlist,
    )

  return kernel


_BUF = {}


def _lists(d: types.Data):
  key = id(d.nefc)
  if key not in _BUF or _BUF[key][0] is not d.nefc:
    cap = min(d.naconmax, max(64, 2 * ((d.naconmax + d.nworld - 1) // d.nworld)))
    dev = d.nefc.device
    _BUF[key] = (d.nefc, wp.zeros(d.nworld, dtype=int, device=dev), wp.zeros((d.nworld, cap), dtype=int, device=dev))
  return _BUF[key][1], _BUF[key][2]


def launch(m: types.Model, d: types.Data, hk: int, efc_nnz, frame2d, hand, hncs: int, lean_rows: bool, leanrec: bool):
  wcnt, wlist = _lists(d)
  wp.launch(
    _bucket,
    dim=d.naconmax,
    inputs=[d.naconmax, d.nacon, d.contact.dist, d.contact.includemargin, d.contact.type, d.contact.worldid],
    outputs=[wcnt, wlist, d.contact.efc_address],
  )
  args = [
    d.nworld,
    m.opt.timestep,
    int(m.opt.disableflags),
    m.opt.impratio_invsqrt,
    m.body_invweight0,
    d.qvel,
    d.subtree_com,
    d.cdof,
    d.njmax,
    d.njmax_nnz,
    d.contact.dist,
    d.contact.dim,
    d.contact.includemargin,
    d.contact.geom,
    d.contact.pos,
    frame2d,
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
    m.geom_priority,
    m.geom_friction,
    m.geom_solref,
    m.geom_solimp,
    m.pair_friction,
    m.pair_solref,
    m.pair_solimp,
    m._contact_prec.reshape((-1, 12)),
    m.ngeom,
    wcnt,
    wlist,
  ]
  kernel = _rows_world(hk, lean_rows, leanrec)
  from mujoco_warp._src import kin_cn  # noqa: PLC0415

  kernel = _rows_world(hk, lean_rows, leanrec, kin_cn.layout_of(kernel, args))
  wp.launch(kernel, dim=(d.nworld * _G + 127) // 128 * 128, inputs=args, block_dim=128)
