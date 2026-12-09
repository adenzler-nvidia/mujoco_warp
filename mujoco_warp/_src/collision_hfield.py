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
"""Height field CCD with a thread per prism.

ccd_hfield_kernel runs a candidate's prisms in sequence, so a step waits on the candidates with the
most prisms (and EPAs). Here the candidates that pass the filter get a range of prisms (survivors),
each prism runs GJK on its own thread, the prisms that need EPA run it on a thread each from a pool
of EPA scratch rows, and a thread per survivor reduces its prisms' results in prism order as
ccd_hfield_kernel does. A survivor whose prisms don't fit the buffers runs ccd_hfield_kernel.
"""

import os

import warp as wp

from mujoco_warp._src.collision_core import contact_params
from mujoco_warp._src.collision_core import geom_collision_pair
from mujoco_warp._src.collision_core import write_contact
from mujoco_warp._src.collision_gjk import epa_phase
from mujoco_warp._src.collision_gjk import epa_phase_warp
from mujoco_warp._src.collision_gjk import gjk_phase
from mujoco_warp._src.math import make_frame
from mujoco_warp._src.math import quat_to_mat
from mujoco_warp._src.types import MJ_MAX_EPAFACES
from mujoco_warp._src.types import MJ_MAX_EPAHORIZON
from mujoco_warp._src.types import MJ_MAXCONPAIR
from mujoco_warp._src.types import MJ_MAXVAL
from mujoco_warp._src.types import GeomType
from mujoco_warp._src.types import OverflowType
from mujoco_warp._src.types import mat63
from mujoco_warp._src.types import vec5
from mujoco_warp._src.types import vec12
from mujoco_warp._src.warp_util import cache_kernel

ENABLED = os.environ.get("MJW_HF_PAR", "1") == "1"
_PRISMS_PER_CONTACT = int(os.environ.get("MJW_HF_PRISMS", "4"))  # prism buffer: naconmax times this
_EPA_WARPS_PER_SM = int(os.environ.get("MJW_HF_EPA_WARPS", "8"))  # EPA workers (and scratch rows) per SM
_EPA_WARP = os.environ.get("MJW_HF_EPA_WARP", "1") == "1"
_EPA_G = int(os.environ.get("MJW_HF_EPA_G", "4"))  # (lanes per EPA: a power of two up to 32)
_PRISM_BLOCK = int(os.environ.get("MJW_HF_PRISM_BLOCK", "64"))
_BOUND = os.environ.get("MJW_HF_BOUND", "1") == "1"
_SAT = os.environ.get("MJW_HF_SAT", "1") == "1"

# counters: survivors, prisms, EPA prisms, deep survivors, prisms to run GJK on
_NSURV, _NPRISM, _NEPA, _NDEEP, _NGJK = 0, 1, 2, 3, 4


@wp.func_native("return __ballot_sync(0xffffffffu, p);")
def _ballot(p: int) -> wp.uint32: ...


@wp.func_native("return __popc(x & ((1u << lane) - 1u));")
def _rank(x: wp.uint32, lane: int) -> int: ...


@wp.func_native("return __popc(x);")
def _popc(x: wp.uint32) -> int: ...


@wp.func_native("return __shfl_sync(0xffffffffu, v, 0);")
def _bcast0(v: int) -> int: ...


@wp.func
def _seg_dist(a: wp.vec3, b: wp.vec3, p: wp.vec3) -> float:
  ab = b - a
  t = wp.clamp(wp.dot(p - a, ab) / wp.max(wp.dot(ab, ab), 1.0e-30), 0.0, 1.0)
  return wp.length(a + t * ab - p)


@wp.func
def _hf_geoms(
  # Model:
  geom_type: wp.array[int],
  geom_dataid: wp.array2d[int],
  geom_size: wp.array2d[wp.vec3],
  mesh_vertadr: wp.array[int],
  mesh_vertnum: wp.array[int],
  mesh_graphadr: wp.array[int],
  mesh_hullvertadr: wp.array[int],
  mesh_vert: wp.array[wp.vec3],
  mesh_graph: wp.array[int],
  mesh_hullblk: wp.array[wp.vec2i],
  mesh_hulledge_vert: wp.array[vec12],
  mesh_hulledge_id: wp.array[wp.vec4i],
  mesh_polynum: wp.array[int],
  mesh_polyadr: wp.array[int],
  mesh_polynormal: wp.array[wp.vec3],
  mesh_polyvertadr: wp.array[int],
  mesh_polyvertnum: wp.array[int],
  mesh_polyvert: wp.array[int],
  mesh_polymapadr: wp.array[int],
  mesh_polymapnum: wp.array[int],
  mesh_polymap: wp.array[int],
  mesh_graphvert: wp.array[wp.vec3],
  # Data in:
  geom_xpos_in: wp.array2d[wp.vec3],
  geom_xquat_in: wp.array2d[wp.quat],
  # In:
  geoms: wp.vec2i,
  worldid: int,
  margin: float,
):
  """The pair's geoms in the height field frame, as ccd_hfield_kernel sets them up."""
  geom1, geom2 = geom_collision_pair(
    geom_type,
    geom_dataid,
    geom_size,
    mesh_vertadr,
    mesh_vertnum,
    mesh_graphadr,
    mesh_hullvertadr,
    mesh_vert,
    mesh_graph,
    mesh_hullblk,
    mesh_hulledge_vert,
    mesh_hulledge_id,
    mesh_polynum,
    mesh_polyadr,
    mesh_polynormal,
    mesh_polyvertadr,
    mesh_polyvertnum,
    mesh_polyvert,
    mesh_polymapadr,
    mesh_polymapnum,
    mesh_polymap,
    mesh_graphvert,
    geom_xpos_in,
    geom_xquat_in,
    geoms,
    worldid,
  )
  hf_pos = geom_xpos_in[worldid, geoms[0]]
  hf_mat = quat_to_mat(geom_xquat_in[worldid, geoms[0]])
  hf_matT = wp.transpose(hf_mat)
  geom2.pos = hf_matT @ (geom2.pos - hf_pos)
  geom2.rot = hf_matT @ geom2.rot
  geom1.pos = wp.vec3(0.0, 0.0, 0.0)
  geom1.rot = wp.identity(n=3, dtype=float)
  geom2.margin = margin
  return geom1, geom2, hf_pos, hf_mat


@wp.func
def _hf_prism(
  # Model:
  hfield_size: wp.array[wp.vec4],
  hfield_nrow: wp.array[int],
  hfield_ncol: wp.array[int],
  hfield_adr: wp.array[int],
  hfield_data: wp.array[float],
  # In:
  hfdataid: int,
  grid: wp.vec4i,
  q: int,
  margin: float,
) -> mat63:
  """Prism q of a survivor's subgrid (cmin, rmin, prisms per row, -), as ccd_hfield_kernel."""
  nrow = hfield_nrow[hfdataid]
  ncol = hfield_ncol[hfdataid]
  size = hfield_size[hfdataid]
  dx = (2.0 * size[0]) / float(ncol - 1)
  dy = (2.0 * size[1]) / float(nrow - 1)
  adr = hfield_adr[hfdataid]
  r = grid[1] + q / grid[2]
  k = q % grid[2] + 2  # (the prism after adding the row strip's vertex k: vertices k - 2, k - 1, k)
  prism = mat63()
  for t in range(3):
    j = k - 2 + t
    c = grid[0] + j / 2
    rr = r + 1 - j % 2
    x = dx * float(c) - size[0]
    y = dy * float(rr) - size[1]
    z = hfield_data[adr + rr * ncol + c] * size[2] + margin
    prism[t, 0] = x
    prism[t, 1] = y
    prism[t, 2] = -size[3]
    prism[t + 3, 0] = x
    prism[t + 3, 1] = y
    prism[t + 3, 2] = z
  return prism


@cache_kernel
def survivors_kernel_builder(geomtype1: int, geomtype2: int, geomgeomid: int, warn_overflow: int):
  from mujoco_warp._src.collision_convex import _hfield_filter  # noqa: PLC0415

  @wp.kernel(module="unique", enable_backward=False)
  def survivors(
    # Model:
    geom_type: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_size: wp.array2d[wp.vec3],
    geom_rbound: wp.array2d[float],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    mesh_vertadr: wp.array[int],
    mesh_vertnum: wp.array[int],
    mesh_graphadr: wp.array[int],
    mesh_hullvertadr: wp.array[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
    mesh_hullblk: wp.array[wp.vec2i],
    mesh_hulledge_vert: wp.array[vec12],
    mesh_hulledge_id: wp.array[wp.vec4i],
    hfield_size: wp.array[wp.vec4],
    hfield_nrow: wp.array[int],
    hfield_ncol: wp.array[int],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    mesh_graphvert: wp.array[wp.vec3],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    naconmax_in: int,
    naccdmax_in: int,
    ncollision_in: wp.array[int],
    # In:
    nthread: int,
    prism_cap: int,
    collision_order_in: wp.array[int],
    collision_pair_in: wp.array[wp.vec2i],
    collision_pairid_in: wp.array[wp.vec2i],
    collision_worldid_in: wp.array[int],
    nccd_in: wp.array[int],
    # Data out:
    overflow_out: wp.array[int],
    # Out:
    count_out: wp.array[int],
    sv_col_out: wp.array[int],
    sv_ccd_out: wp.array[int],
    sv_grid_out: wp.array[wp.vec4i],
    sv_start_out: wp.array[int],
    sv_zmg_out: wp.array[wp.vec3],
    sv_deep_out: wp.array[int],
    pr_owner_out: wp.array[int],
    deep_col_out: wp.array[int],
    deep_ccd_out: wp.array[int],
    sv_seg_out: wp.array[wp.spatial_vector],
    sv_rad_out: wp.array[float],
  ):
    for icol in range(wp.tid(), wp.min(ncollision_in[0], naconmax_in), nthread):
      collisionid = icol
      if collision_order_in:  # (_pair_order)
        collisionid = collision_order_in[icol]
      geoms = collision_pair_in[collisionid]
      g1 = geoms[0]
      g2 = geoms[1]
      if geom_type[g1] != geomtype1 or geom_type[g2] != geomtype2:
        continue
      worldid = collision_worldid_in[collisionid]
      no_hf_collision, xmin, xmax, ymin, ymax, zmin, zmax = _hfield_filter(
        geom_type,
        geom_dataid,
        geom_size,
        geom_rbound,
        geom_margin,
        mesh_vertadr,
        mesh_vertnum,
        mesh_graphadr,
        mesh_hullvertadr,
        mesh_vert,
        mesh_graph,
        mesh_hullblk,
        mesh_hulledge_vert,
        mesh_hulledge_id,
        hfield_size,
        mesh_graphvert,
        geom_xpos_in,
        geom_xquat_in,
        worldid,
        g1,
        g2,
      )
      if no_hf_collision:
        continue
      ccdid = wp.atomic_add(nccd_in, wp.static(geomgeomid), 1)  # kernel_analyzer: ignore[atomic]
      if ccdid >= naccdmax_in:
        if wp.static(bool(warn_overflow & OverflowType.CCD)):
          wp.printf(
            "CCD overflow - please increase naccdmax beyond %u\n"
            "To disable the print warning: m.opt.warn_overflow &= ~mjw.OverflowType.CCD (or = 0 for all)\n",
            naccdmax_in,
          )
        wp.atomic_or(overflow_out, worldid, wp.static(OverflowType.CCD))
        continue

      pairid = collision_pairid_in[collisionid][0]
      if pairid > -1:
        margin = pair_margin[worldid % pair_margin.shape[0], pairid]
        gap = pair_gap[worldid % pair_gap.shape[0], pairid]
      else:
        margin = geom_margin[worldid % geom_margin.shape[0], g1] + geom_margin[worldid % geom_margin.shape[0], g2]
        gap = geom_gap[worldid % geom_gap.shape[0], g1] + geom_gap[worldid % geom_gap.shape[0], g2]

      hfdataid = geom_dataid[worldid % geom_dataid.shape[0], g1]
      nrow = hfield_nrow[hfdataid]
      ncol = hfield_ncol[hfdataid]
      size = hfield_size[hfdataid]
      x_scale = 0.5 * float(ncol - 1) / size[0]
      y_scale = 0.5 * float(nrow - 1) / size[1]
      cmin = wp.max(0, int(wp.floor((xmin + size[0]) * x_scale)))
      cmax = wp.min(ncol - 1, int(wp.ceil((xmax + size[0]) * x_scale)))
      rmin = wp.max(0, int(wp.floor((ymin + size[1]) * y_scale)))
      rmax = wp.min(nrow - 1, int(wp.ceil((ymax + size[1]) * y_scale)))
      nper = 2 * wp.max(cmax - cmin, 0)
      nprism = nper * wp.max(rmax - rmin, 0)

      s = wp.atomic_add(count_out, _NSURV, 1)  # kernel_analyzer: ignore[atomic]
      start = wp.atomic_add(count_out, _NPRISM, nprism)  # kernel_analyzer: ignore[atomic]
      sv_col_out[s] = collisionid
      sv_ccd_out[s] = ccdid
      sv_grid_out[s] = wp.vec4i(cmin, rmin, nper, nprism)
      sv_start_out[s] = start
      sv_zmg_out[s] = wp.vec3(zmin, margin, gap)
      deep = int(0)
      if start + nprism > prism_cap:
        deep = 1
        d = wp.atomic_add(count_out, _NDEEP, 1)  # kernel_analyzer: ignore[atomic]
        deep_col_out[d] = collisionid
        deep_ccd_out[d] = ccdid
      sv_deep_out[s] = deep
      if deep:
        for q in range(start, wp.min(start + nprism, prism_cap)):
          pr_owner_out[q] = -1
        continue
      for q in range(start, start + nprism):
        pr_owner_out[q] = s
      # geom2's bound in the height field frame: segment and radius (prisms beyond it skip GJK)
      hf_mat = quat_to_mat(geom_xquat_in[worldid, g1])
      pos2 = wp.transpose(hf_mat) @ (geom_xpos_in[worldid, g2] - geom_xpos_in[worldid, g1])
      if wp.static(geomtype2 == GeomType.CAPSULE):
        axis = wp.transpose(hf_mat) @ (quat_to_mat(geom_xquat_in[worldid, g2]) @ wp.vec3(0.0, 0.0, 1.0))
        size2 = geom_size[worldid % geom_size.shape[0], g2]
        sv_seg_out[s] = wp.spatial_vector(pos2 - size2[1] * axis, pos2 + size2[1] * axis)
        sv_rad_out[s] = size2[0] + margin
      else:
        sv_seg_out[s] = wp.spatial_vector(pos2, pos2)
        sv_rad_out[s] = geom_rbound[worldid % geom_rbound.shape[0], g2] + margin

  return survivors


@wp.kernel(module="unique", enable_backward=False)
def _heights(
  # Model:
  geom_dataid: wp.array2d[int],
  hfield_size: wp.array[wp.vec4],
  hfield_nrow: wp.array[int],
  hfield_ncol: wp.array[int],
  hfield_adr: wp.array[int],
  hfield_data: wp.array[float],
  # In:
  nthread: int,
  prism_cap: int,
  collision_pair_in: wp.array[wp.vec2i],
  collision_worldid_in: wp.array[int],
  count_in: wp.array[int],
  sv_col_in: wp.array[int],
  sv_grid_in: wp.array[wp.vec4i],
  sv_start_in: wp.array[int],
  sv_zmg_in: wp.array[wp.vec3],
  sv_seg_in: wp.array[wp.spatial_vector],
  sv_rad_in: wp.array[float],
  pr_owner_in: wp.array[int],
  # Out:
  count_out: wp.array[int],
  pr_dist_out: wp.array[float],
  gjk_list_out: wp.array[int],
):
  """Prisms to run GJK on: above the lowest point of geom2 (as ccd_hfield_kernel) and near it."""
  tid = wp.tid()
  lane = tid % 32
  n = wp.min(count_in[_NPRISM], prism_cap)
  for base in range(tid - lane, n, nthread):
    q = base + lane
    run = int(0)
    if q < n:
      s = pr_owner_in[q]
      if s >= 0:
        pr_dist_out[q] = MJ_MAXVAL
        collisionid = sv_col_in[s]
        worldid = collision_worldid_in[collisionid]
        zmg = sv_zmg_in[s]
        prism = _hf_prism(
          hfield_size,
          hfield_nrow,
          hfield_ncol,
          hfield_adr,
          hfield_data,
          geom_dataid[worldid % geom_dataid.shape[0], collision_pair_in[collisionid][0]],
          sv_grid_in[s],
          q - sv_start_in[s],
          zmg[1],
        )
        if not (prism[3, 2] < zmg[0] and prism[4, 2] < zmg[0] and prism[5, 2] < zmg[0]):
          run = 1
          if wp.static(_BOUND):
            c = (prism[0] + prism[1] + prism[2] + prism[3] + prism[4] + prism[5]) * wp.static(1.0 / 6.0)
            rp = float(0.0)
            for i in range(6):
              rp = wp.max(rp, wp.length(prism[i] - c))
            seg = sv_seg_in[s]
            r = sv_rad_in[s]
            gap = zmg[2]
            sa = wp.vec3(seg[0], seg[1], seg[2])
            sb = wp.vec3(seg[3], seg[4], seg[5])
            thr = gap + 1.0e-3 * (rp + r) + 1.0e-6
            d = _seg_dist(sa, sb, c) - rp - r
            if d > thr:
              run = 0
            elif wp.static(_SAT):
              # separating axes: x, y, z and the top face's normal (the geom above the surface)
              nt = wp.cross(prism[4] - prism[3], prism[5] - prism[3])
              nl = wp.length(nt)
              for ax in range(4):
                u = wp.vec3(0.0)
                if ax < 3:
                  u[ax] = 1.0
                elif nl > 0.0:
                  u = nt / nl
                pmin = float(MJ_MAXVAL)
                pmax = float(-MJ_MAXVAL)
                for v in range(6):
                  pv = wp.dot(prism[v], u)
                  pmin = wp.min(pmin, pv)
                  pmax = wp.max(pmax, pv)
                smin = wp.min(wp.dot(sa, u), wp.dot(sb, u)) - r
                smax = wp.max(wp.dot(sa, u), wp.dot(sb, u)) + r
                if smin - pmax > thr or pmin - smax > thr:
                  run = 0
    m = _ballot(run)
    if m != wp.uint32(0):
      g0 = int(0)
      if lane == 0:
        g0 = wp.atomic_add(count_out, _NGJK, _popc(m))  # kernel_analyzer: ignore[atomic]
      g0 = _bcast0(g0)
      if run:
        gjk_list_out[g0 + _rank(m, lane)] = q


@cache_kernel
def prisms_kernel_builder(geomtype1: int, geomtype2: int, gjk_iterations: int):
  @wp.kernel(module="unique", enable_backward=False)
  def prisms(
    # Model:
    opt_ccd_tolerance: wp.array[float],
    geom_type: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_size: wp.array2d[wp.vec3],
    mesh_vertadr: wp.array[int],
    mesh_vertnum: wp.array[int],
    mesh_graphadr: wp.array[int],
    mesh_hullvertadr: wp.array[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
    mesh_hullblk: wp.array[wp.vec2i],
    mesh_hulledge_vert: wp.array[vec12],
    mesh_hulledge_id: wp.array[wp.vec4i],
    mesh_polynum: wp.array[int],
    mesh_polyadr: wp.array[int],
    mesh_polynormal: wp.array[wp.vec3],
    mesh_polyvertadr: wp.array[int],
    mesh_polyvertnum: wp.array[int],
    mesh_polyvert: wp.array[int],
    mesh_polymapadr: wp.array[int],
    mesh_polymapnum: wp.array[int],
    mesh_polymap: wp.array[int],
    mesh_graphvert: wp.array[wp.vec3],
    hfield_size: wp.array[wp.vec4],
    hfield_nrow: wp.array[int],
    hfield_ncol: wp.array[int],
    hfield_adr: wp.array[int],
    hfield_data: wp.array[float],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    # In:
    nthread: int,
    prism_cap: int,
    epa_cap: int,
    collision_pair_in: wp.array[wp.vec2i],
    collision_worldid_in: wp.array[int],
    sv_col_in: wp.array[int],
    sv_grid_in: wp.array[wp.vec4i],
    sv_start_in: wp.array[int],
    sv_zmg_in: wp.array[wp.vec3],
    pr_owner_in: wp.array[int],
    gjk_list_in: wp.array[int],
    sv_ccd_in: wp.array[int],
    # Out:
    count_out: wp.array[int],
    sv_deep_out: wp.array[int],
    deep_col_out: wp.array[int],
    deep_ccd_out: wp.array[int],
    pr_dist_out: wp.array[float],
    pr_pos_out: wp.array[wp.vec3],
    pr_normal_out: wp.array[wp.vec3],
    epa_prism_out: wp.array[int],
  ):
    for g in range(wp.tid(), wp.min(count_out[_NGJK], prism_cap), nthread):
      q = gjk_list_in[g]
      s = pr_owner_in[q]
      collisionid = sv_col_in[s]
      geoms = collision_pair_in[collisionid]
      worldid = collision_worldid_in[collisionid]
      zmg = sv_zmg_in[s]
      margin = zmg[1]
      prism = _hf_prism(
        hfield_size,
        hfield_nrow,
        hfield_ncol,
        hfield_adr,
        hfield_data,
        geom_dataid[worldid % geom_dataid.shape[0], geoms[0]],
        sv_grid_in[s],
        q - sv_start_in[s],
        margin,
      )
      geom1, geom2, hf_pos, hf_mat = _hf_geoms(
        geom_type,
        geom_dataid,
        geom_size,
        mesh_vertadr,
        mesh_vertnum,
        mesh_graphadr,
        mesh_hullvertadr,
        mesh_vert,
        mesh_graph,
        mesh_hullblk,
        mesh_hulledge_vert,
        mesh_hulledge_id,
        mesh_polynum,
        mesh_polyadr,
        mesh_polynormal,
        mesh_polyvertadr,
        mesh_polyvertnum,
        mesh_polyvert,
        mesh_polymapadr,
        mesh_polymapnum,
        mesh_polymap,
        mesh_graphvert,
        geom_xpos_in,
        geom_xquat_in,
        geoms,
        worldid,
        margin,
      )
      geom1.polyvert = prism
      x1 = geom1.pos + geom1.rot @ (prism[0] + prism[1] + prism[2] + prism[3] + prism[4] + prism[5]) * wp.static(1.0 / 6.0)
      needs_epa, dist, ncontact, w1, w2, _res, _g1, _g2 = gjk_phase(
        opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]],
        0.0,
        gjk_iterations,
        geom1,
        geom2,
        geomtype1,
        geomtype2,
        x1,
        geom2.pos,
      )
      if needs_epa:
        e = wp.atomic_add(count_out, _NEPA, 1)  # kernel_analyzer: ignore[atomic]
        if e < epa_cap:
          epa_prism_out[e] = q
        elif wp.atomic_exch(sv_deep_out, s, 1) == 0:  # kernel_analyzer: ignore[atomic]
          d = wp.atomic_add(count_out, _NDEEP, 1)  # kernel_analyzer: ignore[atomic]
          deep_col_out[d] = collisionid
          deep_ccd_out[d] = sv_ccd_in[s]
        continue
      # skip prisms not in contact: ccd reports ncontact == 1 for separated geoms
      if ncontact == 0 or dist >= margin + zmg[2]:
        continue
      pr_dist_out[q] = dist
      pr_pos_out[q] = hf_mat @ (0.5 * (w1 + w2)) + hf_pos
      frame_local = make_frame(w1 - w2)
      pr_normal_out[q] = hf_mat @ wp.vec3(frame_local[0, 0], frame_local[0, 1], frame_local[0, 2])

  return prisms


@cache_kernel
def epa_kernel_builder(
  geomtype1: int, geomtype2: int, gjk_iterations: int, epa_iterations: int, warn_overflow: int, warp: bool, gsize: int
):
  """EPA of the listed prisms: a thread each, or a group of gsize lanes each (warp)."""

  @wp.kernel(module="unique", enable_backward=False)
  def epa(
    # Model:
    opt_ccd_tolerance: wp.array[float],
    geom_type: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_size: wp.array2d[wp.vec3],
    mesh_vertadr: wp.array[int],
    mesh_vertnum: wp.array[int],
    mesh_graphadr: wp.array[int],
    mesh_hullvertadr: wp.array[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
    mesh_hullblk: wp.array[wp.vec2i],
    mesh_hulledge_vert: wp.array[vec12],
    mesh_hulledge_id: wp.array[wp.vec4i],
    mesh_polynum: wp.array[int],
    mesh_polyadr: wp.array[int],
    mesh_polynormal: wp.array[wp.vec3],
    mesh_polyvertadr: wp.array[int],
    mesh_polyvertnum: wp.array[int],
    mesh_polyvert: wp.array[int],
    mesh_polymapadr: wp.array[int],
    mesh_polymapnum: wp.array[int],
    mesh_polymap: wp.array[int],
    mesh_graphvert: wp.array[wp.vec3],
    hfield_size: wp.array[wp.vec4],
    hfield_nrow: wp.array[int],
    hfield_ncol: wp.array[int],
    hfield_adr: wp.array[int],
    hfield_data: wp.array[float],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    # In:
    nthread: int,
    epa_cap: int,
    collision_pair_in: wp.array[wp.vec2i],
    collision_worldid_in: wp.array[int],
    count_in: wp.array[int],
    sv_col_in: wp.array[int],
    sv_grid_in: wp.array[wp.vec4i],
    sv_start_in: wp.array[int],
    sv_zmg_in: wp.array[wp.vec3],
    pr_owner_in: wp.array[int],
    epa_prism_in: wp.array[int],
    epa_vert_in: wp.array2d[wp.vec3],
    epa_vert_index_in: wp.array2d[int],
    epa_face_in: wp.array2d[int],
    epa_pr_in: wp.array2d[wp.vec3],
    epa_norm2_in: wp.array2d[float],
    epa_horizon_in: wp.array2d[int],
    # Data out:
    overflow_out: wp.array[int],
    # Out:
    pr_dist_out: wp.array[float],
    pr_pos_out: wp.array[wp.vec3],
    pr_normal_out: wp.array[wp.vec3],
  ):
    lane = int(0)
    first = int(0)
    if wp.static(warp):
      # (a group of gsize lanes per prism)
      bid, lane = wp.tid()
      first = bid * wp.static(32 // gsize) + lane / wp.static(gsize)
    else:
      first = wp.tid()
    for e in range(first, wp.min(count_in[_NEPA], epa_cap), nthread):
      q = epa_prism_in[e]
      s = pr_owner_in[q]
      collisionid = sv_col_in[s]
      geoms = collision_pair_in[collisionid]
      worldid = collision_worldid_in[collisionid]
      zmg = sv_zmg_in[s]
      margin = zmg[1]
      prism = _hf_prism(
        hfield_size,
        hfield_nrow,
        hfield_ncol,
        hfield_adr,
        hfield_data,
        geom_dataid[worldid % geom_dataid.shape[0], geoms[0]],
        sv_grid_in[s],
        q - sv_start_in[s],
        margin,
      )
      geom1, geom2, hf_pos, hf_mat = _hf_geoms(
        geom_type,
        geom_dataid,
        geom_size,
        mesh_vertadr,
        mesh_vertnum,
        mesh_graphadr,
        mesh_hullvertadr,
        mesh_vert,
        mesh_graph,
        mesh_hullblk,
        mesh_hulledge_vert,
        mesh_hulledge_id,
        mesh_polynum,
        mesh_polyadr,
        mesh_polynormal,
        mesh_polyvertadr,
        mesh_polyvertnum,
        mesh_polyvert,
        mesh_polymapadr,
        mesh_polymapnum,
        mesh_polymap,
        mesh_graphvert,
        geom_xpos_in,
        geom_xquat_in,
        geoms,
        worldid,
        margin,
      )
      geom1.polyvert = prism
      x1 = geom1.pos + geom1.rot @ (prism[0] + prism[1] + prism[2] + prism[3] + prism[4] + prism[5]) * wp.static(1.0 / 6.0)
      tolerance = opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]]
      _needs, _d, _n, _x1, _x2, result, ga, gb = gjk_phase(
        tolerance, 0.0, gjk_iterations, geom1, geom2, geomtype1, geomtype2, x1, geom2.pos
      )
      if wp.static(warp):
        dist, ncontact, w1, w2, _idx = epa_phase_warp(
          tolerance,
          epa_iterations,
          result,
          ga,
          gb,
          geomtype1,
          geomtype2,
          epa_vert_in[first],
          epa_vert_index_in[first],
          epa_face_in[first],
          epa_pr_in[first],
          epa_norm2_in[first],
          epa_horizon_in[first],
          wp.static(bool(warn_overflow & OverflowType.EPA_HORIZON)),
          worldid,
          lane,
          wp.static(gsize),
          overflow_out,
        )
      else:
        dist, ncontact, w1, w2, _idx = epa_phase(
          tolerance,
          epa_iterations,
          result,
          ga,
          gb,
          geomtype1,
          geomtype2,
          epa_vert_in[first],
          epa_vert_index_in[first],
          epa_face_in[first],
          epa_pr_in[first],
          epa_norm2_in[first],
          epa_horizon_in[first],
          wp.static(bool(warn_overflow & OverflowType.EPA_HORIZON)),
          worldid,
          overflow_out,
        )
      if lane % wp.static(gsize) != 0 or ncontact == 0 or dist >= margin + zmg[2]:
        continue
      pr_dist_out[q] = dist
      pr_pos_out[q] = hf_mat @ (0.5 * (w1 + w2)) + hf_pos
      frame_local = make_frame(w1 - w2)
      pr_normal_out[q] = hf_mat @ wp.vec3(frame_local[0, 0], frame_local[0, 1], frame_local[0, 2])

  return epa


@wp.func
def _hit_limit(pr_dist: wp.array[float], start: int, n: int):
  """(end, hit count, overflow): ccd_hfield_kernel stops at a prism after MJ_MAXCONPAIR hits."""
  count = int(0)
  for q in range(start, start + n):
    if count >= MJ_MAXCONPAIR:
      return q, count, 1
    if pr_dist[q] < MJ_MAXVAL:
      count += 1
  return start + n, count, 0


@cache_kernel
def reduce_kernel_builder(geomtype1: int, geomtype2: int, warn_overflow: int):
  @wp.kernel(module="unique", enable_backward=False)
  def reduce(
    # Model:
    opt_fricmix: int,
    opt_solmix: int,
    geom_condim: wp.array[int],
    geom_priority: wp.array[int],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    geom_friction: wp.array2d[wp.vec3],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    geom_adhesion: wp.array2d[float],
    pair_dim: wp.array[int],
    pair_solref: wp.array2d[wp.vec2],
    pair_solreffriction: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[vec5],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    pair_adhesion: wp.array2d[float],
    pair_friction: wp.array2d[vec5],
    # Data in:
    naconmax_in: int,
    # In:
    nthread: int,
    collision_pair_in: wp.array[wp.vec2i],
    collision_pairid_in: wp.array[wp.vec2i],
    collision_worldid_in: wp.array[int],
    count_in: wp.array[int],
    sv_col_in: wp.array[int],
    sv_grid_in: wp.array[wp.vec4i],
    sv_start_in: wp.array[int],
    sv_deep_in: wp.array[int],
    pr_dist_in: wp.array[float],
    pr_pos_in: wp.array[wp.vec3],
    pr_normal_in: wp.array[wp.vec3],
    # Data out:
    contact_dist_out: wp.array[float],
    contact_pos_out: wp.array[wp.vec3],
    contact_frame_out: wp.array[wp.mat33],
    contact_includemargin_out: wp.array[float],
    contact_friction_out: wp.array[vec5],
    contact_solref_out: wp.array[wp.vec2],
    contact_solreffriction_out: wp.array[wp.vec2],
    contact_solimp_out: wp.array[vec5],
    contact_dim_out: wp.array[int],
    contact_geom_out: wp.array[wp.vec2i],
    contact_efc_address_out: wp.array2d[int],
    contact_worldid_out: wp.array[int],
    contact_type_out: wp.array[int],
    contact_geomcollisionid_out: wp.array[int],
    contact_adhesion_out: wp.array[float],
    nacon_out: wp.array[int],
    overflow_out: wp.array[int],
  ):
    for s in range(wp.tid(), count_in[_NSURV], nthread):
      if sv_deep_in[s]:
        continue
      collisionid = sv_col_in[s]
      worldid = collision_worldid_in[collisionid]
      start = sv_start_in[s]
      end, count, noverflow = _hit_limit(pr_dist_in, start, sv_grid_in[s][3])
      if noverflow > 0:
        if wp.static(bool(warn_overflow & OverflowType.HFIELD)):
          wp.printf(
            "height field collision overflow, number of collisions >= %u - please adjust resolution: \n"
            "decrease the number of hfield rows/cols or modify size of colliding geom\n"
            "To disable the print warning: m.opt.warn_overflow &= ~mjw.OverflowType.HFIELD (or = 0 for all)\n",
            MJ_MAXCONPAIR,
          )
        wp.atomic_or(overflow_out, worldid, OverflowType.HFIELD)
      if count == 0:
        continue

      # contact 0: minimum distance (the first)
      min_id = int(-1)
      min_dist = float(MJ_MAXVAL)
      for q in range(start, end):
        dq = pr_dist_in[q]
        if dq < MJ_MAXVAL and dq < min_dist:
          min_dist = dq
          min_id = q
      min_pos = pr_pos_in[min_id]
      min_normal = pr_normal_in[min_id]

      geoms = collision_pair_in[collisionid]
      collision_pairid = collision_pairid_in[collisionid]
      _, margin, gap, condim, friction, solref, solreffriction, solimp, adhesion = contact_params(
        opt_fricmix,
        opt_solmix,
        geom_condim,
        geom_priority,
        geom_solref,
        geom_solimp,
        geom_friction,
        geom_margin,
        geom_gap,
        geom_adhesion,
        pair_dim,
        pair_solref,
        pair_solreffriction,
        pair_solimp,
        pair_margin,
        pair_gap,
        pair_adhesion,
        pair_friction,
        collision_pair_in,
        collision_pairid_in,
        collisionid,
        worldid,
      )

      # contacts 1..3 as ccd_hfield_kernel: the first maximizer of each distance among the rest
      MIN_DIST_TO_NEXT_CONTACT = 1.0e-3
      id1 = int(-1)
      id2 = int(-1)
      pos1 = wp.vec3(0.0)
      dist_min1 = wp.vec3(0.0)
      vec_min2 = wp.vec3(0.0)
      vec_12 = wp.vec3(0.0)
      cid = min_id
      for which in range(4):
        if which > 0:
          cid = int(-1)
          best = float(-MJ_MAXVAL)
          for q in range(start, end):
            if pr_dist_in[q] < MJ_MAXVAL and q != min_id and q != id1 and q != id2:
              hf_pos = pr_pos_in[q]
              if which == 1:
                dq = wp.norm_l2(hf_pos - min_pos)
              elif which == 2:
                dq = wp.abs(wp.dot(hf_pos - min_pos, dist_min1))
              else:
                dq = wp.abs(wp.dot(hf_pos - min_pos, vec_min2)) + wp.abs(wp.dot(pos1 - hf_pos, vec_12))
              if dq > best:
                cid = q
                best = dq
          if cid == -1 or (0.0 < best and best < MIN_DIST_TO_NEXT_CONTACT):
            break
        cpos = pr_pos_in[cid]
        write_contact(
          naconmax_in,
          which,
          pr_dist_in[cid],
          cpos,
          make_frame(pr_normal_in[cid]),
          margin,
          gap,
          condim,
          friction,
          solref,
          solreffriction,
          solimp,
          adhesion,
          geoms,
          collision_pairid,
          worldid,
          contact_dist_out,
          contact_pos_out,
          contact_frame_out,
          contact_includemargin_out,
          contact_friction_out,
          contact_solref_out,
          contact_solreffriction_out,
          contact_solimp_out,
          contact_dim_out,
          contact_geom_out,
          contact_efc_address_out,
          contact_worldid_out,
          contact_type_out,
          contact_geomcollisionid_out,
          contact_adhesion_out,
          nacon_out,
        )
        if which == 1:
          id1 = cid
          pos1 = cpos
          dist_min1 = wp.cross(min_normal, min_pos - pos1)
        elif which == 2:
          id2 = cid
          vec_min2 = wp.cross(min_normal, min_pos - cpos)
          vec_12 = wp.cross(min_normal, pos1 - cpos)

  return reduce


_BUF = {}


def _buffers(d, ctx, epa_iterations: int):
  key = id(d.contact.dist)
  b = _BUF.get(key)
  if b is not None and b["ref"] is d.contact.dist and b["epa_iterations"] == epa_iterations:
    return b
  dev = d.contact.dist.device
  n = d.naconmax
  pc = max(1024, _PRISMS_PER_CONTACT * n)
  sm = dev.sm_count if dev.is_cuda else 1
  ne = (_EPA_WARPS_PER_SM * (32 // _EPA_G) if _EPA_WARP else 128) * sm  # (a scratch row per EPA worker)
  b = dict(
    ref=d.contact.dist,
    epa_iterations=epa_iterations,
    prism_cap=pc,
    epa_cap=pc,
    epa_workers=ne,
    count=wp.zeros(5, dtype=int, device=dev),
    gjk_list=wp.zeros(pc, dtype=int, device=dev),
    sv_col=wp.zeros(n, dtype=int, device=dev),
    sv_ccd=wp.zeros(n, dtype=int, device=dev),
    sv_grid=wp.zeros(n, dtype=wp.vec4i, device=dev),
    sv_start=wp.zeros(n, dtype=int, device=dev),
    sv_zmg=wp.zeros(n, dtype=wp.vec3, device=dev),
    sv_deep=wp.zeros(n, dtype=int, device=dev),
    sv_seg=wp.zeros(n, dtype=wp.spatial_vector, device=dev),
    sv_rad=wp.zeros(n, dtype=float, device=dev),
    deep_col=wp.zeros(n, dtype=int, device=dev),
    deep_ccd=wp.zeros(n, dtype=int, device=dev),
    pr_owner=wp.zeros(pc, dtype=int, device=dev),
    pr_dist=wp.zeros(pc, dtype=float, device=dev),
    pr_pos=wp.zeros(pc, dtype=wp.vec3, device=dev),
    pr_normal=wp.zeros(pc, dtype=wp.vec3, device=dev),
    epa_prism=wp.zeros(pc, dtype=int, device=dev),
    epa_vert=wp.zeros((ne, 10 + 2 * epa_iterations), dtype=wp.vec3, device=dev),
    epa_vert_index=wp.zeros((ne, 10 + 2 * epa_iterations), dtype=int, device=dev),
    epa_face=wp.zeros((ne, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=int, device=dev),
    epa_pr=wp.zeros((ne, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=wp.vec3, device=dev),
    epa_norm2=wp.zeros((ne, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=float, device=dev),
    epa_horizon=wp.zeros((ne, MJ_MAX_EPAHORIZON), dtype=int, device=dev),
  )
  if not wp.get_device(dev).is_capturing:
    _BUF[key] = b
  return b


def supported(d) -> bool:
  return ENABLED and not d.ncollision.device.is_cpu


def launch(m, d, ctx, order, g1: int, g2: int, geomgeomid: int, epa_iterations: int, contact_outputs, fallback):
  """Height field CCD for one geom type pair; fallback(order, count, ccdid): ccd_hfield_kernel."""
  b = _buffers(d, ctx, epa_iterations)
  sm = d.ncollision.device.sm_count
  warn = int(m.opt.warn_overflow)
  b["count"].zero_()
  nt1 = min(d.naconmax, 2048 * sm)
  wp.launch(
    survivors_kernel_builder(g1, g2, geomgeomid, warn),
    dim=nt1,
    inputs=[
      m.geom_type,
      m.geom_dataid,
      m.geom_size,
      m.geom_rbound,
      m.geom_margin,
      m.geom_gap,
      m.mesh_vertadr,
      m.mesh_vertnum,
      m.mesh_graphadr,
      m.mesh_hullvertadr,
      m.mesh_vert,
      m.mesh_graph,
      m.mesh_hullblk,
      m.mesh_hulledge_vert,
      m.mesh_hulledge_id,
      m.hfield_size,
      m.hfield_nrow,
      m.hfield_ncol,
      m.pair_margin,
      m.pair_gap,
      m.mesh_graphvert,
      d.geom_xpos,
      d.geom_xquat,
      d.naconmax,
      d.naccdmax,
      d.ncollision,
      nt1,
      b["prism_cap"],
      order,
      ctx.collision_pair,
      ctx.collision_pairid,
      ctx.collision_worldid,
      ctx.nccd,
    ],
    outputs=[
      d.overflow,
      b["count"],
      b["sv_col"],
      b["sv_ccd"],
      b["sv_grid"],
      b["sv_start"],
      b["sv_zmg"],
      b["sv_deep"],
      b["pr_owner"],
      b["deep_col"],
      b["deep_ccd"],
      b["sv_seg"],
      b["sv_rad"],
    ],
  )
  nth = min(b["prism_cap"], 2048 * sm)
  wp.launch(
    _heights,
    dim=nth,
    inputs=[
      m.geom_dataid,
      m.hfield_size,
      m.hfield_nrow,
      m.hfield_ncol,
      m.hfield_adr,
      m.hfield_data,
      nth,
      b["prism_cap"],
      ctx.collision_pair,
      ctx.collision_worldid,
      b["count"],
      b["sv_col"],
      b["sv_grid"],
      b["sv_start"],
      b["sv_zmg"],
      b["sv_seg"],
      b["sv_rad"],
      b["pr_owner"],
    ],
    outputs=[b["count"], b["pr_dist"], b["gjk_list"]],
  )
  geo = [
    m.opt.ccd_tolerance,
    m.geom_type,
    m.geom_dataid,
    m.geom_size,
    m.mesh_vertadr,
    m.mesh_vertnum,
    m.mesh_graphadr,
    m.mesh_hullvertadr,
    m.mesh_vert,
    m.mesh_graph,
    m.mesh_hullblk,
    m.mesh_hulledge_vert,
    m.mesh_hulledge_id,
    m.mesh_polynum,
    m.mesh_polyadr,
    m.mesh_polynormal,
    m.mesh_polyvertadr,
    m.mesh_polyvertnum,
    m.mesh_polyvert,
    m.mesh_polymapadr,
    m.mesh_polymapnum,
    m.mesh_polymap,
    m.mesh_graphvert,
    m.hfield_size,
    m.hfield_nrow,
    m.hfield_ncol,
    m.hfield_adr,
    m.hfield_data,
    d.geom_xpos,
    d.geom_xquat,
  ]
  nt2 = min(b["prism_cap"], 2048 * sm)
  wp.launch(
    prisms_kernel_builder(g1, g2, m.opt.ccd_iterations),
    dim=nt2,
    block_dim=_PRISM_BLOCK,
    inputs=[
      *geo,
      nt2,
      b["prism_cap"],
      b["epa_cap"],
      ctx.collision_pair,
      ctx.collision_worldid,
      b["sv_col"],
      b["sv_grid"],
      b["sv_start"],
      b["sv_zmg"],
      b["pr_owner"],
      b["gjk_list"],
      b["sv_ccd"],
    ],
    outputs=[
      b["count"],
      b["sv_deep"],
      b["deep_col"],
      b["deep_ccd"],
      b["pr_dist"],
      b["pr_pos"],
      b["pr_normal"],
      b["epa_prism"],
    ],
  )
  nt3 = b["epa_workers"]
  if _EPA_WARP:
    nblk = nt3 // (32 // _EPA_G)
    launch_epa = lambda k, inputs, outputs: wp.launch_tiled(k, dim=nblk, inputs=inputs, outputs=outputs, block_dim=32)  # noqa: E731
  else:
    launch_epa = lambda k, inputs, outputs: wp.launch(k, dim=nt3, inputs=inputs, outputs=outputs)  # noqa: E731
  launch_epa(
    epa_kernel_builder(g1, g2, m.opt.ccd_iterations, epa_iterations, warn, _EPA_WARP, _EPA_G),
    inputs=[
      *geo,
      nt3,
      b["epa_cap"],
      ctx.collision_pair,
      ctx.collision_worldid,
      b["count"],
      b["sv_col"],
      b["sv_grid"],
      b["sv_start"],
      b["sv_zmg"],
      b["pr_owner"],
      b["epa_prism"],
      b["epa_vert"],
      b["epa_vert_index"],
      b["epa_face"],
      b["epa_pr"],
      b["epa_norm2"],
      b["epa_horizon"],
    ],
    outputs=[d.overflow, b["pr_dist"], b["pr_pos"], b["pr_normal"]],
  )
  nt4 = min(d.naconmax, 1024 * sm)
  wp.launch(
    reduce_kernel_builder(g1, g2, warn),
    dim=nt4,
    inputs=[
      m.opt.fricmix,
      m.opt.solmix,
      m.geom_condim,
      m.geom_priority,
      m.geom_solref,
      m.geom_solimp,
      m.geom_friction,
      m.geom_margin,
      m.geom_gap,
      m.geom_adhesion,
      m.pair_dim,
      m.pair_solref,
      m.pair_solreffriction,
      m.pair_solimp,
      m.pair_margin,
      m.pair_gap,
      m.pair_adhesion,
      m.pair_friction,
      d.naconmax,
      nt4,
      ctx.collision_pair,
      ctx.collision_pairid,
      ctx.collision_worldid,
      b["count"],
      b["sv_col"],
      b["sv_grid"],
      b["sv_start"],
      b["sv_deep"],
      b["pr_dist"],
      b["pr_pos"],
      b["pr_normal"],
    ],
    outputs=[*contact_outputs, d.overflow],
  )
  # survivors whose prisms didn't fit: in sequence (count index _NDEEP)
  if not os.environ.get("MJW_HF_NOFB"):
    # (a small grid: the list is usually empty, and ccd_hfield_kernel threads zero a large frame)
    fallback(b["deep_col"], b["count"][_NDEEP : _NDEEP + 1], b["deep_ccd"], grid=32 * sm)
  if os.environ.get("MJW_HF_DBG") and not wp.get_device(d.ncollision.device).is_capturing:
    print("HFDBG", g1, g2, b["count"].numpy())


__all__ = ["launch", "supported", "GeomType"]
