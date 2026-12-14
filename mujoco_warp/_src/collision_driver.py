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

import dataclasses
import os
from typing import Optional

import numpy as np
import warp as wp

from mujoco_warp._src import history
from mujoco_warp._src import sleep
from mujoco_warp._src import sort
from mujoco_warp._src.collision_convex import convex_narrowphase
from mujoco_warp._src.collision_convex import prepare_convex_context
from mujoco_warp._src.collision_core import CollisionContext
from mujoco_warp._src.collision_core import contact_margin_gap
from mujoco_warp._src.collision_core import contact_material_params
from mujoco_warp._src.collision_core import create_collision_context
from mujoco_warp._src.collision_core import geom_collision_pair
from mujoco_warp._src.collision_core import sap_binary_search
from mujoco_warp._src.collision_core import sap_range
from mujoco_warp._src.collision_core import speculative_enabled
from mujoco_warp._src.collision_flex import flex_collision
from mujoco_warp._src.collision_primitive import primitive_narrowphase
from mujoco_warp._src.collision_sdf import prepare_sdf_context
from mujoco_warp._src.collision_sdf import sdf_narrowphase
from mujoco_warp._src.collision_speculative import geom_step_motion
from mujoco_warp._src.collision_speculative import pair_min_size
from mujoco_warp._src.collision_speculative import prepare_speculative_context
from mujoco_warp._src.collision_speculative import speculative_begin_pass
from mujoco_warp._src.collision_speculative import speculative_narrowphase
from mujoco_warp._src.math import quat_to_mat
from mujoco_warp._src.math import upper_tri_index
from mujoco_warp._src.math import upper_trid_index
from mujoco_warp._src.types import MJ_MAXVAL
from mujoco_warp._src.types import MJ_MINVAL
from mujoco_warp._src.types import BroadphaseFilter
from mujoco_warp._src.types import BroadphaseType
from mujoco_warp._src.types import CollisionType
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DeterminismType
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import EnableBit
from mujoco_warp._src.types import GeomType
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import SensorType
from mujoco_warp._src.types import SleepState
from mujoco_warp._src.types import mat23
from mujoco_warp._src.types import mat63
from mujoco_warp._src.types import vec5
from mujoco_warp._src.types import vec6
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import event_scope

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# Corresponding table to MuJoCo's mjCOLLISIONFUNC table in engine_collision_driver.c
MJ_COLLISION_TABLE = {
  (GeomType.PLANE, GeomType.SPHERE): CollisionType.PRIMITIVE,
  (GeomType.PLANE, GeomType.CAPSULE): CollisionType.PRIMITIVE,
  (GeomType.PLANE, GeomType.ELLIPSOID): CollisionType.PRIMITIVE,
  (GeomType.PLANE, GeomType.CYLINDER): CollisionType.PRIMITIVE,
  (GeomType.PLANE, GeomType.BOX): CollisionType.PRIMITIVE,
  (GeomType.PLANE, GeomType.MESH): CollisionType.PRIMITIVE,
  (GeomType.HFIELD, GeomType.SPHERE): CollisionType.CONVEX,
  (GeomType.HFIELD, GeomType.CAPSULE): CollisionType.CONVEX,
  (GeomType.HFIELD, GeomType.ELLIPSOID): CollisionType.CONVEX,
  (GeomType.HFIELD, GeomType.CYLINDER): CollisionType.CONVEX,
  (GeomType.HFIELD, GeomType.BOX): CollisionType.CONVEX,
  (GeomType.HFIELD, GeomType.MESH): CollisionType.CONVEX,
  (GeomType.SPHERE, GeomType.SPHERE): CollisionType.PRIMITIVE,
  (GeomType.SPHERE, GeomType.CAPSULE): CollisionType.PRIMITIVE,
  (GeomType.SPHERE, GeomType.ELLIPSOID): CollisionType.CONVEX,
  (GeomType.SPHERE, GeomType.CYLINDER): CollisionType.PRIMITIVE,
  (GeomType.SPHERE, GeomType.BOX): CollisionType.PRIMITIVE,
  (GeomType.SPHERE, GeomType.MESH): CollisionType.CONVEX,
  (GeomType.CAPSULE, GeomType.CAPSULE): CollisionType.PRIMITIVE,
  (GeomType.CAPSULE, GeomType.ELLIPSOID): CollisionType.CONVEX,
  (GeomType.CAPSULE, GeomType.CYLINDER): CollisionType.CONVEX,
  (GeomType.CAPSULE, GeomType.BOX): CollisionType.PRIMITIVE,
  (GeomType.CAPSULE, GeomType.MESH): CollisionType.CONVEX,
  (GeomType.ELLIPSOID, GeomType.ELLIPSOID): CollisionType.CONVEX,
  (GeomType.ELLIPSOID, GeomType.CYLINDER): CollisionType.CONVEX,
  (GeomType.ELLIPSOID, GeomType.BOX): CollisionType.CONVEX,
  (GeomType.ELLIPSOID, GeomType.MESH): CollisionType.CONVEX,
  (GeomType.CYLINDER, GeomType.CYLINDER): CollisionType.CONVEX,
  (GeomType.CYLINDER, GeomType.BOX): CollisionType.CONVEX,
  (GeomType.CYLINDER, GeomType.MESH): CollisionType.CONVEX,
  (GeomType.BOX, GeomType.BOX): CollisionType.CONVEX,  # overwritten by NATIVECCD disable flag
  (GeomType.BOX, GeomType.MESH): CollisionType.CONVEX,
  (GeomType.MESH, GeomType.MESH): CollisionType.CONVEX,
}


# TODO(team): Implement narrowphase flex collision support for:
#             - HFIELD
#             - SDF
MJ_FLEX_COLLISION_TABLE = {
  (GeomType.PLANE, GeomType.FLEX): CollisionType.PRIMITIVE,
  (GeomType.SPHERE, GeomType.FLEX): CollisionType.PRIMITIVE,
  (GeomType.CAPSULE, GeomType.FLEX): CollisionType.PRIMITIVE,
  (GeomType.BOX, GeomType.FLEX): CollisionType.PRIMITIVE,
  (GeomType.CYLINDER, GeomType.FLEX): CollisionType.CONVEX,
  (GeomType.MESH, GeomType.FLEX): CollisionType.CONVEX,
  (GeomType.ELLIPSOID, GeomType.FLEX): CollisionType.CONVEX,
}


# experiment: no grid-stride loop for the per-world broadphase and the primitive narrowphase
_NOGS_COL = False if os.environ.get("MJW_NOGS_COL", "1") == "1" else None


@wp.func
def _plane_filter(
  # In:
  rbound_other: float,
  margin1: float,
  margin2: float,
  xpos_plane: wp.vec3,
  xpos_other: wp.vec3,
  xmat_plane: wp.mat33,
  dx_other: wp.vec3,
  swept: bool,
) -> bool:
  normal = xmat_plane[:, 2]
  dist = wp.dot(xpos_other - xpos_plane, normal)
  if swept:
    dist = wp.min(dist, dist + wp.dot(normal, dx_other))
  return dist <= rbound_other + margin1 + margin2


@wp.func
def _sphere_filter(
  # In:
  size1: float,
  size2: float,
  margin1: float,
  margin2: float,
  xpos1: wp.vec3,
  xpos2: wp.vec3,
  dx1: wp.vec3,
  dx2: wp.vec3,
  swept: bool,
) -> bool:
  bound = size1 + size2 + margin1 + margin2
  dif = xpos2 - xpos1
  if swept:
    v = dx2 - dx1
    vv = wp.dot(v, v)
    if vv > MJ_MINVAL:
      dif = dif + wp.clamp(-wp.dot(dif, v) / vv, 0.0, 1.0) * v
  return wp.dot(dif, dif) <= bound * bound


# TODO(team): improve performance by precomputing bounding box
@wp.func
def _aabb_filter(
  # In:
  center1: wp.vec3,
  center2: wp.vec3,
  size1: wp.vec3,
  size2: wp.vec3,
  margin1: float,
  margin2: float,
  xpos1: wp.vec3,
  xpos2: wp.vec3,
  xmat1: wp.mat33,
  xmat2: wp.mat33,
) -> bool:
  """Axis aligned boxes collision.

  references: see Ericson, Real-time Collision Detection section 4.2.
              filterBox: filter contact based on global AABBs.
  """
  center1 = xmat1 @ center1 + xpos1
  center2 = xmat2 @ center2 + xpos2

  margin = margin1 + margin2

  max_x1 = -MJ_MAXVAL
  max_y1 = -MJ_MAXVAL
  max_z1 = -MJ_MAXVAL
  min_x1 = MJ_MAXVAL
  min_y1 = MJ_MAXVAL
  min_z1 = MJ_MAXVAL

  max_x2 = -MJ_MAXVAL
  max_y2 = -MJ_MAXVAL
  max_z2 = -MJ_MAXVAL
  min_x2 = MJ_MAXVAL
  min_y2 = MJ_MAXVAL
  min_z2 = MJ_MAXVAL

  sign = wp.vec2(-1.0, 1.0)

  for i in range(2):
    for j in range(2):
      for k in range(2):
        corner1 = wp.vec3(sign[i] * size1[0], sign[j] * size1[1], sign[k] * size1[2])
        pos1 = xmat1 @ corner1

        corner2 = wp.vec3(sign[i] * size2[0], sign[j] * size2[1], sign[k] * size2[2])
        pos2 = xmat2 @ corner2

        if pos1[0] > max_x1:
          max_x1 = pos1[0]

        if pos1[1] > max_y1:
          max_y1 = pos1[1]

        if pos1[2] > max_z1:
          max_z1 = pos1[2]

        if pos1[0] < min_x1:
          min_x1 = pos1[0]

        if pos1[1] < min_y1:
          min_y1 = pos1[1]

        if pos1[2] < min_z1:
          min_z1 = pos1[2]

        if pos2[0] > max_x2:
          max_x2 = pos2[0]

        if pos2[1] > max_y2:
          max_y2 = pos2[1]

        if pos2[2] > max_z2:
          max_z2 = pos2[2]

        if pos2[0] < min_x2:
          min_x2 = pos2[0]

        if pos2[1] < min_y2:
          min_y2 = pos2[1]

        if pos2[2] < min_z2:
          min_z2 = pos2[2]

  if center1[0] + max_x1 + margin < center2[0] + min_x2:
    return False
  if center1[1] + max_y1 + margin < center2[1] + min_y2:
    return False
  if center1[2] + max_z1 + margin < center2[2] + min_z2:
    return False
  if center2[0] + max_x2 + margin < center1[0] + min_x1:
    return False
  if center2[1] + max_y2 + margin < center1[1] + min_y1:
    return False
  if center2[2] + max_z2 + margin < center1[2] + min_z1:
    return False

  return True


# TODO(team): improve performance by precomputing bounding box
@wp.func
def _obb_filter_rel(
  # In:
  center1: wp.vec3,
  center2: wp.vec3,
  size1: wp.vec3,
  size2: wp.vec3,
  margin1: float,
  margin2: float,
  xpos1: wp.vec3,
  xpos2: wp.vec3,
  xmat1: wp.mat33,
  xmat2: wp.mat33,
) -> bool:
  """_obb_filter's face-axis tests in box 1's frame: R = R1'R2, t = R1'(c2 - c1)."""
  margin = margin1 + margin2
  r1t = wp.transpose(xmat1)
  rel = r1t @ xmat2
  t = r1t @ (xmat2 @ center2 + xpos2 - xmat1 @ center1 - xpos1)
  s1 = wp.vec3(wp.abs(size1[0]), wp.abs(size1[1]), wp.abs(size1[2]))
  s2 = wp.vec3(wp.abs(size2[0]), wp.abs(size2[1]), wp.abs(size2[2]))
  for k in range(3):
    r2 = wp.abs(rel[k, 0]) * s2[0] + wp.abs(rel[k, 1]) * s2[1] + wp.abs(rel[k, 2]) * s2[2]
    if s1[k] + r2 + margin < wp.abs(t[k]):
      return False
  for k in range(3):
    r1 = wp.abs(rel[0, k]) * s1[0] + wp.abs(rel[1, k]) * s1[1] + wp.abs(rel[2, k]) * s1[2]
    if r1 + s2[k] + margin < wp.abs(rel[0, k] * t[0] + rel[1, k] * t[1] + rel[2, k] * t[2]):
      return False
  return True


_BP_SHGEOM = __import__("os").environ.get("MJW_BP_SHGEOM", "1") == "1"  # experiment: see _nxn_broadphase_world
_BP_LD2 = __import__("os").environ.get("MJW_BP_LD2", "1") == "1"  # experiment: the pair tables by 8-byte loads
_BP_SHP = __import__("os").environ.get("MJW_BP_SHP", "0") == "1"  # experiment: see _nxn_broadphase_world
_BP_XR = __import__("os").environ.get("MJW_BP_XR", "1") == "1"  # experiment: position + radius in one shared entry


@wp.func_native("const int2 v = reinterpret_cast<const int2*>(a.data)[i]; return wp::vec2i(v.x, v.y);")
def _ld2(a: wp.array[wp.vec2i], i: int) -> wp.vec2i: ...  # (one 8-byte load: Warp loads a vec2i's components one by one)


# experiment: the OBB filter in box 1's frame (MJW_OBB_REL=0: per-axis dot products)
_OBB_REL = __import__("os").environ.get("MJW_OBB_REL", "1") == "1"


@wp.func
def _obb_filter(
  # In:
  center1: wp.vec3,
  center2: wp.vec3,
  size1: wp.vec3,
  size2: wp.vec3,
  margin1: float,
  margin2: float,
  xpos1: wp.vec3,
  xpos2: wp.vec3,
  xmat1: wp.mat33,
  xmat2: wp.mat33,
) -> bool:
  """Oriented bounding boxes collision (see Gottschalk et al.), see mj_collideOBB."""
  margin = margin1 + margin2

  xcenter = mat23()
  normal = mat63()
  proj = wp.vec2()
  radius = wp.vec2()

  # compute centers in local coordinates
  xcenter[0] = xmat1 @ center1 + xpos1
  xcenter[1] = xmat2 @ center2 + xpos2

  # compute normals in global coordinates
  normal[0] = wp.vec3(xmat1[0, 0], xmat1[1, 0], xmat1[2, 0])
  normal[1] = wp.vec3(xmat1[0, 1], xmat1[1, 1], xmat1[2, 1])
  normal[2] = wp.vec3(xmat1[0, 2], xmat1[1, 2], xmat1[2, 2])
  normal[3] = wp.vec3(xmat2[0, 0], xmat2[1, 0], xmat2[2, 0])
  normal[4] = wp.vec3(xmat2[0, 1], xmat2[1, 1], xmat2[2, 1])
  normal[5] = wp.vec3(xmat2[0, 2], xmat2[1, 2], xmat2[2, 2])

  # check intersections
  for j in range(2):
    for k in range(3):
      for i in range(2):
        proj[i] = wp.dot(xcenter[i], normal[3 * j + k])
        if i == 0:
          size = size1
        else:
          size = size2

        # fmt: off
        radius[i] = (
            wp.abs(size[0] * wp.dot(normal[3 * i + 0], normal[3 * j + k]))
          + wp.abs(size[1] * wp.dot(normal[3 * i + 1], normal[3 * j + k]))
          + wp.abs(size[2] * wp.dot(normal[3 * i + 2], normal[3 * j + k]))
        )
        # fmt: on
      if radius[0] + radius[1] + margin < wp.abs(proj[1] - proj[0]):
        return False

  return True


def _broadphase_filter(
  opt_broadphase_filter: int,
  ngeom_aabb: int,
  ngeom_rbound: int,
  ngeom_margin: int,
  ngeom_gap: int,
  npair_margin: int,
  npair_gap: int,
  enable_speculative: bool = False,
):
  @wp.func
  def func(
    # Model:
    geom_aabb: wp.array3d[wp.vec3],
    geom_rbound: wp.array2d[float],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    # In:
    geom_dx_in: wp.array2d[wp.vec3],
    geom_sweep_in: wp.array2d[float],
    geom1: int,
    geom2: int,
    type1: int,
    type2: int,
    pairid: int,
    worldid: int,
  ) -> bool:
    # 1: plane
    # 2: sphere
    # 4: aabb
    # 8: obb

    rbound_id = worldid % ngeom_rbound if wp.static(ngeom_rbound > 1) else 0
    rbound1, rbound2 = geom_rbound[rbound_id, geom1], geom_rbound[rbound_id, geom2]  # kernel_analyzer: ignore
    effective_margin1 = float(0.0)
    effective_margin2 = float(0.0)
    if pairid >= 0:
      # explicit contact pairs use the pair margin and gap (the filters use the sum of the margins)
      pair_margin_id = worldid % npair_margin if wp.static(npair_margin > 1) else 0
      pair_gap_id = worldid % npair_gap if wp.static(npair_gap > 1) else 0
      effective_margin1 = pair_margin[pair_margin_id, pairid] + pair_gap[pair_gap_id, pairid]  # kernel_analyzer: ignore
    else:
      margin_id = worldid % ngeom_margin if wp.static(ngeom_margin > 1) else 0
      margin1, margin2 = geom_margin[margin_id, geom1], geom_margin[margin_id, geom2]  # kernel_analyzer: ignore
      gap_id = worldid % ngeom_gap if wp.static(ngeom_gap > 1) else 0
      gap1, gap2 = geom_gap[gap_id, geom1], geom_gap[gap_id, geom2]  # kernel_analyzer: ignore
      effective_margin1 = margin1 + gap1
      effective_margin2 = margin2 + gap2
    xpos1, xpos2 = geom_xpos_in[worldid, geom1], geom_xpos_in[worldid, geom2]

    if wp.static(enable_speculative):
      is_fast = False
      aabb_loaded = False
      fast1 = False
      fast2 = False
      dx1 = wp.vec3(0.0)
      dx2 = wp.vec3(0.0)
      size1 = wp.vec3(0.0)
      size2 = wp.vec3(0.0)
      s1_raw = geom_sweep_in[worldid, geom1]
      s2_raw = geom_sweep_in[worldid, geom2]
      if s1_raw > 0.0 or s2_raw > 0.0:
        aabb_id_s = worldid % ngeom_aabb if wp.static(ngeom_aabb > 1) else 0
        size1 = geom_aabb[aabb_id_s, geom1, 1]  # kernel_analyzer: ignore
        size2 = geom_aabb[aabb_id_s, geom2, 1]  # kernel_analyzer: ignore
        aabb_loaded = True
        min_size = pair_min_size(type1, type2, size1, size2)
        if s1_raw > 0.0 and s1_raw >= min_size:
          fast1 = True
          dx1 = geom_dx_in[worldid, geom1]
        if s2_raw > 0.0 and s2_raw >= min_size:
          fast2 = True
          dx2 = geom_dx_in[worldid, geom2]
        is_fast = fast1 or fast2

    # orientations and AABBs are loaded and expanded only where a filter needs them
    if rbound1 == 0.0:
      # geom1 is a plane
      if wp.static(opt_broadphase_filter & BroadphaseFilter.PLANE):
        xmat1 = quat_to_mat(geom_xquat_in[worldid, geom1])
        if wp.static(enable_speculative):
          return _plane_filter(rbound2, effective_margin1, effective_margin2, xpos1, xpos2, xmat1, dx2, fast2)
        return _plane_filter(rbound2, effective_margin1, effective_margin2, xpos1, xpos2, xmat1, wp.vec3(0.0), False)
    elif rbound2 == 0.0:
      # geom2 is a plane
      if wp.static(opt_broadphase_filter & BroadphaseFilter.PLANE):
        xmat2 = quat_to_mat(geom_xquat_in[worldid, geom2])
        if wp.static(enable_speculative):
          return _plane_filter(rbound1, effective_margin1, effective_margin2, xpos2, xpos1, xmat2, dx1, fast1)
        return _plane_filter(rbound1, effective_margin1, effective_margin2, xpos2, xpos1, xmat2, wp.vec3(0.0), False)
    else:
      if wp.static(enable_speculative):
        if is_fast:
          if wp.static(opt_broadphase_filter & BroadphaseFilter.SPHERE):
            return _sphere_filter(rbound1, rbound2, effective_margin1, effective_margin2, xpos1, xpos2, dx1, dx2, True)
          return True
      if wp.static(opt_broadphase_filter & BroadphaseFilter.SPHERE):
        if not _sphere_filter(
          rbound1, rbound2, effective_margin1, effective_margin2, xpos1, xpos2, wp.vec3(0.0), wp.vec3(0.0), False
        ):
          return False
      if wp.static(opt_broadphase_filter & (BroadphaseFilter.AABB | BroadphaseFilter.OBB)):
        aabb_id = worldid % ngeom_aabb if wp.static(ngeom_aabb > 1) else 0
        center1, center2 = geom_aabb[aabb_id, geom1, 0], geom_aabb[aabb_id, geom2, 0]  # kernel_analyzer: ignore
        if wp.static(enable_speculative):
          if not aabb_loaded:
            size1 = geom_aabb[aabb_id, geom1, 1]  # kernel_analyzer: ignore
            size2 = geom_aabb[aabb_id, geom2, 1]  # kernel_analyzer: ignore
        else:
          size1, size2 = geom_aabb[aabb_id, geom1, 1], geom_aabb[aabb_id, geom2, 1]  # kernel_analyzer: ignore
        xmat1, xmat2 = quat_to_mat(geom_xquat_in[worldid, geom1]), quat_to_mat(geom_xquat_in[worldid, geom2])
        if wp.static(opt_broadphase_filter & BroadphaseFilter.AABB):
          if not _aabb_filter(center1, center2, size1, size2, effective_margin1, effective_margin2, xpos1, xpos2, xmat1, xmat2):
            return False
        if wp.static(opt_broadphase_filter & BroadphaseFilter.OBB):
          if wp.static(_OBB_REL):
            if not _obb_filter_rel(
              center1, center2, size1, size2, effective_margin1, effective_margin2, xpos1, xpos2, xmat1, xmat2
            ):
              return False
          elif not _obb_filter(
            center1, center2, size1, size2, effective_margin1, effective_margin2, xpos1, xpos2, xmat1, xmat2
          ):
            return False

    return True

  return func


@wp.func
def _mesh_missing(
  # Model:
  geom_dataid: wp.array2d[int],
  # In:
  geom: int,
  geomtype: int,
  dataid_id: int,
) -> bool:
  # with per-world meshes (batched geom_dataid), a mesh geom with dataid -1 is absent from a world
  return (geomtype == GeomType.MESH) and (geom_dataid[dataid_id, geom] < 0)  # kernel_analyzer: ignore


# experiment (MJW_BP_AGG=1): one atomic per warp for the broadphase's pair list
_BP_AGG = __import__("os").environ.get("MJW_BP_AGG") == "1"


@wp.func_native(
  """
unsigned mask = __activemask();
int lane = threadIdx.x & 31, leader = __ffs(mask) - 1;
int base = 0;
if (lane == leader) base = atomicAdd((int*)a.data, __popc(mask));
return __shfl_sync(mask, base, leader) + __popc(mask & ((1u << lane) - 1u));
"""
)
def _atomic_inc_warp(a: wp.array[int]) -> int: ...


@wp.func
def _add_geom_pair(
  # Data in:
  naconmax_in: int,
  # In:
  geom1: int,
  geom2: int,
  type1: int,
  type2: int,
  worldid: int,
  pairid: wp.vec2i,
  # Data out:
  ncollision_out: wp.array[int],
  # Out:
  collision_pair_out: wp.array[wp.vec2i],
  collision_pairid_out: wp.array[wp.vec2i],
  collision_worldid_out: wp.array[int],
):
  if wp.static(_BP_AGG):
    cid = _atomic_inc_warp(ncollision_out)
  else:
    cid = wp.atomic_add(ncollision_out, 0, 1)  # kernel_analyzer: ignore[atomic]

  if cid >= naconmax_in:
    return

  if type1 > type2:
    pair = wp.vec2i(geom2, geom1)
  else:
    pair = wp.vec2i(geom1, geom2)

  collision_pair_out[cid] = pair
  collision_pairid_out[cid] = pairid
  collision_worldid_out[cid] = worldid


@wp.func
def _geom_surface_velocity(
  # In:
  geom_xpos_val: wp.vec3,
  geom_xmat_val: wp.mat33,
  surfacevel_val: vec6,
  point_val: wp.vec3,
) -> tuple[wp.vec3, wp.vec3]:
  lin_local = wp.vec3(surfacevel_val[0], surfacevel_val[1], surfacevel_val[2])
  ang_local = wp.vec3(surfacevel_val[3], surfacevel_val[4], surfacevel_val[5])

  linear = geom_xmat_val * lin_local
  angular = geom_xmat_val * ang_local

  arm = point_val - geom_xpos_val
  linear = linear + wp.cross(angular, arm)

  return linear, angular


@cache_kernel
def _sap_pair_margin(npair_margin: int, npair_gap: int):
  @wp.kernel(module="unique", enable_backward=False, grid_stride=False)
  def sap_pair_margin(
    # Model:
    pair_geom1: wp.array[int],
    pair_geom2: wp.array[int],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    # Out:
    geom_pair_margin_out: wp.array2d[float],
  ):
    batchid, pairid = wp.tid()
    pair_margin_id = batchid % npair_margin if wp.static(npair_margin > 1) else 0
    pair_gap_id = batchid % npair_gap if wp.static(npair_gap > 1) else 0
    margin = pair_margin[pair_margin_id, pairid] + pair_gap[pair_gap_id, pairid]  # kernel_analyzer: ignore
    wp.atomic_max(geom_pair_margin_out, batchid, pair_geom1[pairid], margin)  # kernel_analyzer: ignore[atomic]
    wp.atomic_max(geom_pair_margin_out, batchid, pair_geom2[pairid], margin)  # kernel_analyzer: ignore[atomic]

  return sap_pair_margin


@cache_kernel
def _sap_project(
  opt_broadphase: int,
  ngeom_dataid: int,
  ngeom_pair_margin: int,
  check_woke: bool = False,
  enable_speculative: bool = False,
):
  @wp.kernel(module="unique", enable_backward=False, grid_stride=False)
  def sap_project(
    # Model:
    ngeom: int,
    geom_type: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_rbound: wp.array2d[float],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    nworld_in: int,
    # In:
    direction_in: wp.vec3,
    geom_pair_margin_in: wp.array2d[float],
    woke_in: wp.array[int],
    geom_dx_in: wp.array2d[wp.vec3],
    geom_sweep_in: wp.array2d[float],
    # Out:
    projection_lower_out: wp.array2d[float],
    projection_upper_out: wp.array2d[float],
    sort_index_out: wp.array2d[int],
    segmented_index_out: wp.array[int],
  ):
    worldid, geomid = wp.tid()

    sort_index_out[worldid, geomid] = geomid
    if wp.static(opt_broadphase == BroadphaseType.SAP_SEGMENTED):
      if geomid == 0:
        segmented_index_out[worldid] = worldid * ngeom
        if worldid == nworld_in - 1:
          segmented_index_out[nworld_in] = nworld_in * ngeom

    if wp.static(check_woke):
      if woke_in[0] == 0:
        projection_lower_out[worldid, geomid] = MJ_MAXVAL
        projection_upper_out[worldid, geomid] = -MJ_MAXVAL
        return

    if wp.static(ngeom_dataid > 1):
      # an inverted interval at the end of the axis: no bounded geom sweeps over a missing mesh
      if _mesh_missing(geom_dataid, geomid, geom_type[geomid], worldid % ngeom_dataid):
        projection_lower_out[worldid, geomid] = MJ_MAXVAL
        projection_upper_out[worldid, geomid] = -MJ_MAXVAL
        return

    xpos = geom_xpos_in[worldid, geomid]
    rbound = geom_rbound[worldid % geom_rbound.shape[0], geomid]

    is_plane = rbound == 0.0
    if is_plane:
      # geom is a plane
      rbound = MJ_MAXVAL

    margin = geom_margin[worldid % geom_margin.shape[0], geomid] + geom_gap[worldid % geom_gap.shape[0], geomid]
    # explicit contact pairs use the pair margin and gap, which can exceed the geom margins
    pair_margin_id = worldid % ngeom_pair_margin if wp.static(ngeom_pair_margin > 1) else 0
    radius = rbound + wp.max(margin, geom_pair_margin_in[pair_margin_id, geomid])
    center = wp.dot(direction_in, xpos)

    if not wp.isnan(center):
      lower = center - radius
      upper = center + radius
      if wp.static(enable_speculative):
        if not is_plane and geom_sweep_in[worldid, geomid] > 0.0:
          dproj = wp.dot(direction_in, geom_dx_in[worldid, geomid])
          lower += wp.min(0.0, dproj)
          upper += wp.max(0.0, dproj)
      projection_lower_out[worldid, geomid] = lower
      projection_upper_out[worldid, geomid] = upper
    else:
      projection_lower_out[worldid, geomid] = MJ_MAXVAL
      projection_upper_out[worldid, geomid] = MJ_MAXVAL

  return sap_project


def _skip_sleep_pair_body(incremental: bool):
  @wp.func
  def func(
    # Data in:
    body_awake_in: wp.array2d[int],
    # In:
    body_awake_prev_in: wp.array2d[int],
    worldid: int,
    b1: int,
    b2: int,
  ) -> bool:
    s1 = body_awake_in[worldid, b1]
    s2 = body_awake_in[worldid, b2]
    if s1 != SleepState.AWAKE and s2 != SleepState.AWAKE:
      return True
    if wp.static(incremental):
      # Only re-emit pairs that pass 1 skipped (both bodies non-awake in pass 1).
      p1 = body_awake_prev_in[worldid, b1]
      p2 = body_awake_prev_in[worldid, b2]
      if p1 == SleepState.AWAKE or p2 == SleepState.AWAKE:
        return True
    return False

  return func


def _skip_sleep_pair(incremental: bool):
  @wp.func
  def func(
    # Model:
    geom_bodyid: wp.array[int],
    # Data in:
    body_awake_in: wp.array2d[int],
    # In:
    body_awake_prev_in: wp.array2d[int],
    worldid: int,
    geom1: int,
    geom2: int,
  ) -> bool:
    return wp.static(_skip_sleep_pair_body(incremental))(
      body_awake_in, body_awake_prev_in, worldid, geom_bodyid[geom1], geom_bodyid[geom2]
    )

  return func


@cache_kernel
def _sap_broadphase(
  opt_broadphase_filter: int,
  ngeom_aabb: int,
  ngeom_rbound: int,
  ngeom_margin: int,
  ngeom_gap: int,
  npair_margin: int,
  npair_gap: int,
  ngeom_dataid: int,
  enable_sleep: bool = False,
  incremental: bool = False,
  check_woke: bool = False,
  enable_speculative: bool = False,
  check_sensor_collision: bool = False,
):
  @wp.kernel(module="unique", enable_backward=False, grid_stride=False)
  def kernel(
    # Model:
    ngeom: int,
    geom_type: wp.array[int],
    geom_bodyid: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_aabb: wp.array3d[wp.vec3],
    geom_rbound: wp.array2d[float],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    nxn_pairid: wp.array[wp.vec2i],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    body_awake_in: wp.array2d[int],
    nworld_in: int,
    naconmax_in: int,
    # In:
    sort_index_in: wp.array2d[int],
    cumulative_sum_in: wp.array[int],
    nsweep_in: int,
    body_awake_prev_in: wp.array2d[int],
    woke_in: wp.array[int],
    geom_dx_in: wp.array2d[wp.vec3],
    geom_sweep_in: wp.array2d[float],
    sensor_collision_due_in: wp.array[bool],
    # Data out:
    ncollision_out: wp.array[int],
    # Out:
    collision_pair_out: wp.array[wp.vec2i],
    collision_pairid_out: wp.array[wp.vec2i],
    collision_worldid_out: wp.array[int],
  ):
    worldgeomid = wp.tid()
    if wp.static(check_woke):
      if woke_in[0] == 0:
        return

    nworldgeom = nworld_in * ngeom
    nworkpackages = cumulative_sum_in[nworldgeom - 1]

    while worldgeomid < nworkpackages:
      # binary search to find current and next geom pair indices
      i = sap_binary_search(cumulative_sum_in, worldgeomid, 0, nworldgeom)
      j = i + worldgeomid + 1

      if i > 0:
        j -= cumulative_sum_in[i - 1]

      worldid = i // ngeom
      i = i % ngeom
      j = j % ngeom

      # get geom indices and swap if necessary
      geom1 = sort_index_in[worldid, i]
      geom2 = sort_index_in[worldid, j]

      worldgeomid += nsweep_in
      if wp.static(enable_sleep and incremental):
        if wp.static(_skip_sleep_pair(incremental))(
          geom_bodyid,
          body_awake_in,
          body_awake_prev_in,
          worldid,
          geom1,
          geom2,
        ):
          continue

      # Find the contact and sensor pair indices only for bodies eligible to collide.
      if geom2 < geom1:
        idx = upper_tri_index(ngeom, geom2, geom1)
      else:
        idx = upper_tri_index(ngeom, geom1, geom2)
      pairid = nxn_pairid[idx]
      if wp.static(check_sensor_collision):
        if pairid[1] >= 0 and not sensor_collision_due_in[worldid]:
          pairid = wp.vec2i(pairid[0], -1)
      if pairid[0] < -1 and pairid[1] < 0:
        continue

      type1 = geom_type[geom1]
      type2 = geom_type[geom2]

      if wp.static(ngeom_dataid > 1):
        dataid_id = worldid % ngeom_dataid
        if _mesh_missing(geom_dataid, geom1, type1, dataid_id) or _mesh_missing(geom_dataid, geom2, type2, dataid_id):
          continue

      if wp.static(enable_sleep and not incremental):
        if wp.static(_skip_sleep_pair(incremental))(
          geom_bodyid,
          body_awake_in,
          body_awake_prev_in,
          worldid,
          geom1,
          geom2,
        ):
          continue

      if (
        wp.static(
          _broadphase_filter(
            opt_broadphase_filter,
            ngeom_aabb,
            ngeom_rbound,
            ngeom_margin,
            ngeom_gap,
            npair_margin,
            npair_gap,
            enable_speculative,
          )
        )(
          geom_aabb,
          geom_rbound,
          geom_margin,
          geom_gap,
          pair_margin,
          pair_gap,
          geom_xpos_in,
          geom_xquat_in,
          geom_dx_in,
          geom_sweep_in,
          geom1,
          geom2,
          type1,
          type2,
          pairid[0],
          worldid,
        )
        or pairid[1] >= 0
      ):
        _add_geom_pair(
          naconmax_in,
          geom1,
          geom2,
          type1,
          type2,
          worldid,
          pairid,
          ncollision_out,
          collision_pair_out,
          collision_pairid_out,
          collision_worldid_out,
        )

  return kernel


@cache_kernel
def _segmented_sort(tile_size: int):
  @wp.kernel(module="unique", grid_stride=False)
  def segmented_sort(
    # In:
    projection_lower_in: wp.array2d[float],
    sort_index_in: wp.array2d[int],
    # Out:
    projection_lower_out: wp.array2d[float],
    sort_index_out: wp.array2d[int],
  ):
    worldid = wp.tid()

    # Load input into shared memory
    keys = wp.tile_load(projection_lower_in[worldid], shape=tile_size, storage="shared")
    values = wp.tile_load(sort_index_in[worldid], shape=tile_size, storage="shared")

    # Perform in-place sorting
    wp.tile_sort(keys, values)

    # Store sorted shared memory into output arrays
    wp.tile_store(projection_lower_out[worldid], keys)
    wp.tile_store(sort_index_out[worldid], values)

  return segmented_sort


def _ensure_speculative_motion(m: Model, d: Data, ctx: CollisionContext, incremental: bool) -> tuple[bool, wp.array, wp.array]:
  """Ensure speculative context and step motion exist, returning (enabled, geom_dx, geom_sweep)."""
  if not speculative_enabled(m):
    return False, d.geom_xpos, m.geom_rbound
  initialized = ctx.geom_dx is None
  if initialized:
    prepare_speculative_context(m, d, ctx)
  if not incremental or initialized:
    geom_step_motion(m, d, ctx)
  return True, ctx.geom_dx, ctx.geom_sweep


@event_scope
def sap_broadphase(
  m: Model,
  d: Data,
  ctx: CollisionContext,
  awake_prev: Optional[wp.array] = None,
  woke: Optional[wp.array] = None,
  sap_reuse: bool = False,
):
  """Runs broadphase collision detection using a sweep-and-prune (SAP) algorithm.

  This method is more efficient than the N-squared approach for large numbers of
  objects. It works by projecting the bounding spheres of all geoms onto a
  single axis and sorting them. It then sweeps along the axis, only checking
  for overlaps between geoms whose projections are close to each other.

  For each potentially colliding pair identified by the sweep, a more precise
  bounding sphere check is performed. If this check passes, the pair is added
  to the collision arrays in `d` for the narrowphase stage.

  Two sorting strategies are supported, controlled by `m.opt.broadphase`

  - `SAP_TILE`: Uses a tile-based sort.
  - `SAP_SEGMENTED`: Uses a segmented sort.

  Set `sap_reuse=True` only when projection inputs remain unchanged between the full and
  incremental passes. A full pass without reuse clears any saved sweep.
  """
  nworldgeom = d.nworld * m.ngeom
  incremental = awake_prev is not None
  awake_prev_in = awake_prev if awake_prev is not None else d.body_awake
  enable_sleep = bool(m.opt.enableflags & EnableBit.SLEEP)
  check_woke = incremental and (woke is not None)
  woke_in = woke if woke is not None else d.nacon
  enable_speculative, geom_dx_in, geom_sweep_in = _ensure_speculative_motion(m, d, ctx, incremental)

  if incremental and sap_reuse and ctx.sap_sort_index is not None:
    sort_index_2d = ctx.sap_sort_index
    cumulative_sum_1d = ctx.sap_cumulative_sum
  else:
    # Random fixed direction.
    direction = wp.normalize(wp.vec3(0.5935, 0.7790, 0.1235))

    nrows = 2 * d.nworld if m.opt.broadphase == BroadphaseType.SAP_SEGMENTED else d.nworld
    projection_lower = wp.empty((nrows, m.ngeom), dtype=float)
    projection_upper = wp.empty((d.nworld, m.ngeom), dtype=float)
    sort_index_2d = wp.empty((nrows, m.ngeom), dtype=int)
    range_ = wp.empty((d.nworld, m.ngeom), dtype=int)
    cumulative_sum = wp.empty((d.nworld, m.ngeom), dtype=int)
    segmented_index = wp.empty(d.nworld + 1 if m.opt.broadphase == BroadphaseType.SAP_SEGMENTED else 0, dtype=int)

    # Largest margin + gap of explicit pairs containing each geom.
    npair_margin, npair_gap = m.pair_margin.shape[0], m.pair_gap.shape[0]
    ngeom_pair_margin = d.nworld if max(npair_margin, npair_gap) > 1 else 1
    geom_pair_margin = wp.zeros((ngeom_pair_margin, m.ngeom), dtype=float)
    wp.launch(
      _sap_pair_margin(npair_margin, npair_gap),
      dim=(ngeom_pair_margin, m.npair),
      inputs=[m.pair_geom1, m.pair_geom2, m.pair_margin, m.pair_gap],
      outputs=[geom_pair_margin],
    )

    wp.launch(
      kernel=_sap_project(m.opt.broadphase, m.geom_dataid.shape[0], ngeom_pair_margin, check_woke, enable_speculative),
      dim=(d.nworld, m.ngeom),
      inputs=[
        m.ngeom,
        m.geom_type,
        m.geom_dataid,
        m.geom_rbound,
        m.geom_margin,
        m.geom_gap,
        d.geom_xpos,
        d.nworld,
        direction,
        geom_pair_margin,
        woke_in,
        geom_dx_in,
        geom_sweep_in,
      ],
      outputs=[
        projection_lower,
        projection_upper,
        sort_index_2d,
        segmented_index,
      ],
    )

    if m.opt.broadphase == BroadphaseType.SAP_TILE:
      wp.launch_tiled(
        kernel=_segmented_sort(m.ngeom),
        dim=d.nworld,
        inputs=[projection_lower, sort_index_2d],
        outputs=[projection_lower, sort_index_2d],
        block_dim=m.block_dim.segmented_sort,
      )
    else:
      wp.utils.segmented_sort_pairs(projection_lower, sort_index_2d, nworldgeom, segmented_index)

    wp.launch(
      kernel=sap_range,
      dim=(d.nworld, m.ngeom),
      inputs=[m.ngeom, projection_lower, projection_upper, sort_index_2d],
      outputs=[range_],
    )

    # Scan is used for load balancing among the threads.
    wp.utils.array_scan(range_.reshape(-1), cumulative_sum.reshape(-1), True)
    cumulative_sum_1d = cumulative_sum.reshape(-1)
    if not incremental:
      ctx.sap_sort_index = sort_index_2d if sap_reuse else None
      ctx.sap_cumulative_sum = cumulative_sum_1d if sap_reuse else None

  # estimate number of overlap checks
  # assumes each geom has 5 other geoms (batched over all worlds)
  nsweep = 5 * nworldgeom
  wp.launch(
    kernel=_sap_broadphase(
      m.opt.broadphase_filter,
      m.geom_aabb.shape[0],
      m.geom_rbound.shape[0],
      m.geom_margin.shape[0],
      m.geom_gap.shape[0],
      m.pair_margin.shape[0],
      m.pair_gap.shape[0],
      m.geom_dataid.shape[0],
      enable_sleep,
      incremental,
      check_woke,
      enable_speculative,
      ctx.sensor_collision_due.size > 0,
    ),
    dim=nsweep,
    inputs=[
      m.ngeom,
      m.geom_type,
      m.geom_bodyid,
      m.geom_dataid,
      m.geom_aabb,
      m.geom_rbound,
      m.geom_margin,
      m.geom_gap,
      m.pair_margin,
      m.pair_gap,
      m.nxn_pairid,
      d.geom_xpos,
      d.geom_xquat,
      d.body_awake,
      d.nworld,
      d.naconmax,
      sort_index_2d,
      cumulative_sum_1d,
      nsweep,
      awake_prev_in,
      woke_in,
      geom_dx_in,
      geom_sweep_in,
      ctx.sensor_collision_due,
    ],
    outputs=[
      d.ncollision,
      ctx.collision_pair,
      ctx.collision_pairid,
      ctx.collision_worldid,
    ],
  )


@cache_kernel
def _nxn_broadphase(
  opt_broadphase_filter: int,
  ngeom_aabb: int,
  ngeom_rbound: int,
  ngeom_margin: int,
  ngeom_gap: int,
  npair_margin: int,
  npair_gap: int,
  ngeom_dataid: int,
  enable_sleep: bool = False,
  incremental: bool = False,
  check_woke: bool = False,
  enable_speculative: bool = False,
  check_sensor_collision: bool = False,
):
  @wp.kernel(module="unique", enable_backward=False, grid_stride=True)
  def kernel(
    # Model:
    geom_type: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_aabb: wp.array3d[wp.vec3],
    geom_rbound: wp.array2d[float],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    nxn_geom_pair: wp.array[wp.vec2i],
    nxn_pairid: wp.array[wp.vec2i],
    nxn_geom_pair_body: wp.array[wp.vec2i],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    body_awake_in: wp.array2d[int],
    naconmax_in: int,
    # In:
    body_awake_prev_in: wp.array2d[int],
    woke_in: wp.array[int],
    geom_dx_in: wp.array2d[wp.vec3],
    geom_sweep_in: wp.array2d[float],
    sensor_collision_due_in: wp.array[bool],
    # Data out:
    ncollision_out: wp.array[int],
    # Out:
    collision_pair_out: wp.array[wp.vec2i],
    collision_pairid_out: wp.array[wp.vec2i],
    collision_worldid_out: wp.array[int],
  ):
    worldid, elementid = wp.tid()
    if wp.static(check_woke):
      if woke_in[0] == 0:
        return

    if wp.static(enable_sleep):
      bodies = nxn_geom_pair_body[elementid]
      if wp.static(_skip_sleep_pair_body(incremental))(
        body_awake_in,
        body_awake_prev_in,
        worldid,
        bodies[0],
        bodies[1],
      ):
        return

    pairid = nxn_pairid[elementid]
    if wp.static(check_sensor_collision):
      if pairid[1] >= 0 and not sensor_collision_due_in[worldid]:
        if pairid[0] < -1:
          return
        pairid = wp.vec2i(pairid[0], -1)

    geom = nxn_geom_pair[elementid]
    geom1 = geom[0]
    geom2 = geom[1]

    type1 = geom_type[geom1]
    type2 = geom_type[geom2]

    if wp.static(ngeom_dataid > 1):
      dataid_id = worldid % ngeom_dataid
      if _mesh_missing(geom_dataid, geom1, type1, dataid_id) or _mesh_missing(geom_dataid, geom2, type2, dataid_id):
        return
    if (
      wp.static(
        _broadphase_filter(
          opt_broadphase_filter,
          ngeom_aabb,
          ngeom_rbound,
          ngeom_margin,
          ngeom_gap,
          npair_margin,
          npair_gap,
          enable_speculative,
        )
      )(
        geom_aabb,
        geom_rbound,
        geom_margin,
        geom_gap,
        pair_margin,
        pair_gap,
        geom_xpos_in,
        geom_xquat_in,
        geom_dx_in,
        geom_sweep_in,
        geom1,
        geom2,
        type1,
        type2,
        pairid[0],
        worldid,
      )
      or pairid[1] >= 0
    ):
      _add_geom_pair(
        naconmax_in,
        geom1,
        geom2,
        type1,
        type2,
        worldid,
        pairid,
        ncollision_out,
        collision_pair_out,
        collision_pairid_out,
        collision_worldid_out,
      )

  return kernel


@cache_kernel
def _nxn_broadphase_awake(
  opt_broadphase_filter: int,
  ngeom_aabb: int,
  ngeom_rbound: int,
  ngeom_margin: int,
  ngeom_gap: int,
  npair_margin: int,
  npair_gap: int,
  ngeom_dataid: int,
  enable_speculative: bool = False,
  check_sensor_collision: bool = False,
):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    geom_type: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_aabb: wp.array3d[wp.vec3],
    geom_rbound: wp.array2d[float],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    nxn_geom_pair: wp.array[wp.vec2i],
    nxn_pairid: wp.array[wp.vec2i],
    nxn_treepair_adr: wp.array[int],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    nxn_awake_tp_count_in: wp.array[int],
    nxn_awake_tp_id_in: wp.array2d[int],
    nxn_awake_tp_prefix_in: wp.array2d[int],
    naconmax_in: int,
    # In:
    geom_dx_in: wp.array2d[wp.vec3],
    geom_sweep_in: wp.array2d[float],
    nchunk_in: int,
    sensor_collision_due_in: wp.array[bool],
    # Data out:
    ncollision_out: wp.array[int],
    # Out:
    collision_pair_out: wp.array[wp.vec2i],
    collision_pairid_out: wp.array[wp.vec2i],
    collision_worldid_out: wp.array[int],
  ):
    worldid, chunkid, lane = wp.tid()
    n_tp = nxn_awake_tp_count_in[worldid]
    if n_tp <= 0:
      return
    total = nxn_awake_tp_prefix_in[worldid, n_tp]
    stride = nchunk_in * wp.block_dim()
    offset = chunkid * wp.block_dim() + lane
    for idx in range(offset, total, stride):
      # Binary search per-world awake tree-pair prefix sums to map flat idx -> elementid.
      lo = int(0)
      hi = n_tp - 1
      while lo < hi:
        mid = (lo + hi + 1) >> 1
        if nxn_awake_tp_prefix_in[worldid, mid] <= idx:
          lo = mid
        else:
          hi = mid - 1
      tp = nxn_awake_tp_id_in[worldid, lo]
      elementid = nxn_treepair_adr[tp] + (idx - nxn_awake_tp_prefix_in[worldid, lo])
      pairid = nxn_pairid[elementid]
      if wp.static(check_sensor_collision):
        if pairid[1] >= 0 and not sensor_collision_due_in[worldid]:
          if pairid[0] < -1:
            continue
          pairid = wp.vec2i(pairid[0], -1)
      geom = nxn_geom_pair[elementid]
      geom1 = geom[0]
      geom2 = geom[1]
      type1 = geom_type[geom1]
      type2 = geom_type[geom2]

      if wp.static(ngeom_dataid > 1):
        dataid_id = worldid % ngeom_dataid
        if _mesh_missing(geom_dataid, geom1, type1, dataid_id) or _mesh_missing(geom_dataid, geom2, type2, dataid_id):
          continue
      if (
        wp.static(
          _broadphase_filter(
            opt_broadphase_filter,
            ngeom_aabb,
            ngeom_rbound,
            ngeom_margin,
            ngeom_gap,
            npair_margin,
            npair_gap,
            enable_speculative,
          )
        )(
          geom_aabb,
          geom_rbound,
          geom_margin,
          geom_gap,
          pair_margin,
          pair_gap,
          geom_xpos_in,
          geom_xquat_in,
          geom_dx_in,
          geom_sweep_in,
          geom1,
          geom2,
          type1,
          type2,
          pairid[0],
          worldid,
        )
        or pairid[1] >= 0
      ):
        _add_geom_pair(
          naconmax_in,
          geom1,
          geom2,
          type1,
          type2,
          worldid,
          pairid,
          ncollision_out,
          collision_pair_out,
          collision_pairid_out,
          collision_worldid_out,
        )

  return kernel


# experiment: per-world nxn broadphase (MJW_BP_WORLD=0: one thread per (world, pair))
_BP_WORLD = __import__("os").environ.get("MJW_BP_WORLD", "1") == "1"
_BP_WORLD_TPB = int(__import__("os").environ.get("MJW_BP_TPB", "128"))  # threads (one block) per world
_BP_WORLD_MAXGEOM = 256
# (more pairs: the per-(world, pair) kernel; aloha_pot's 9154 pairs 689 vs 776 us on L40S, three_humanoids' 1566 143 vs 71)
_BP_WORLD_MAXPAIR = int(__import__("os").environ.get("MJW_BP_MAXPAIR", "2047"))
# (fewer pairs: main's kernel; the block-per-world setup costs more than a few pairs: myoarm's 62 pairs 26 vs 61 us,
# franka_emika_panda's 3 5 vs 63 us)
_BP_WORLD_MINPAIR = int(__import__("os").environ.get("MJW_BP_MINPAIR", "128"))


@wp.func_native("return __ballot_sync(0xffffffffu, p);")
def _bp_ballot(p: int) -> wp.uint32: ...


@wp.func_native("return __popc(x & ((1u << lane) - 1u));")
def _bp_rank_below(x: wp.uint32, lane: int) -> int: ...


@wp.func_native("return __popc(x);")
def _bp_popc(x: wp.uint32) -> int: ...


@wp.func_native("__syncwarp();")
def _bp_syncwarp(): ...


@wp.func_native("return __shfl_sync(0xffffffffu, x, 0);")
def _bp_shfl0(x: int) -> int: ...


@wp.func_native("__syncthreads();")
def _bp_syncthreads(): ...


@wp.func_native("__shared__ int cnt; if (op == 0) cnt = v; else if (op == 1) return atomicAdd(&cnt, v); return cnt;")
def _bp_count(op: int, v: int) -> int: ...


_BP_FUSED = __import__("os").environ.get("MJW_BP_FUSED", "0") == "1"  # experiment (neutral: 1 warp of 4 per world collides)


def fused_narrowphase(m: Model, d: Data):
  """((types, funcs), lean) of the primitive collisions for the per-world broadphase to run, or None.

  Only when every geom pair type the model can produce is a primitive collision (no convex / sdf narrowphase).
  """
  from mujoco_warp._src import collision_primitive  # noqa: PLC0415
  from mujoco_warp._src import contact_cn  # noqa: PLC0415

  if not _BP_FUSED or m.has_sdf_geom or m.callback.contactfilter or (m.opt.deterministic & DeterminismType.CONTACTS):
    return None
  table = MJ_COLLISION_TABLE
  if m.opt.disableflags & DisableBit.NATIVECCD:
    return None
  counts = m.geom_pair_type_count
  types, funcs = [], []
  for t1 in GeomType:
    for t2 in GeomType:
      if t2.value < t1.value:
        continue
      idx = upper_trid_index(len(GeomType), t1.value, t2.value)
      if max(t1.value, t2.value) >= len(GeomType) or idx >= len(counts) or not counts[idx]:
        continue
      if table.get((t1, t2)) != CollisionType.PRIMITIVE or (t1, t2) not in collision_primitive._PRIMITIVE_COLLISIONS:
        return None
      types.append((t1, t2))
      funcs.append(collision_primitive._PRIMITIVE_COLLISIONS[(t1, t2)])
  return (types, funcs), contact_cn.np_lean(m, d)


def nxn_broadphase_world_supported(m: Model, d: Data, enable_sleep: bool) -> bool:
  return (
    _BP_WORLD
    and not speculative_enabled(m)
    and d.geom_xpos.device.is_cuda
    and d.nworld >= d.geom_xpos.device.sm_count  # (one warp per world: fewer worlds leave SMs idle)
    and not enable_sleep
    and m.ngeom <= _BP_WORLD_MAXGEOM
    and _BP_WORLD_MINPAIR <= m.nxn_geom_pair_filtered.shape[0] <= _BP_WORLD_MAXPAIR
  )


@cache_kernel
def _nxn_broadphase_world(
  opt_broadphase_filter: int,
  ngeom_aabb: int,
  ngeom_rbound: int,
  ngeom_margin: int,
  ngeom_gap: int,
  npair_margin: int,
  npair_gap: int,
  ngeom_dataid: int,
  ngeom: int,
  npair: int,
  fused_types: tuple = (),
  fused_funcs: tuple = (),
  lean: bool = False,
  npair_explicit: int = 0,
):
  """One warp per world: the sphere test (as _broadphase_filter's) from shared memory, then the full filter.

  fused_types / fused_funcs (MJW_BP_FUSED): the kept pairs go straight to these primitive collisions (every pair type of
  the model is one of them), no collision pair list and no narrowphase launch.

  Every pair gets the sphere test with the geom positions in shared memory; the survivors are compacted and
  get the full filter one per lane.
  """
  TPB = _BP_WORLD_TPB
  # (outside the kernel: wp.static(...)(...) in a dynamic loop fails to parse in Warp 1.18)
  bp_filter = _broadphase_filter(
    opt_broadphase_filter, ngeom_aabb, ngeom_rbound, ngeom_margin, ngeom_gap, npair_margin, npair_gap
  )
  SPHERE = bool(opt_broadphase_filter & BroadphaseFilter.SPHERE)
  # the per-geom filter data in shared memory only while the block's static shared memory stays under 48 KB
  SHG = _BP_SHGEOM and 4 * (20 * ngeom + npair) + 1024 <= 48 * 1024
  # (MJW_BP_SHP: the explicit pairs' margin + gap staged by coalesced loads, not loaded per candidate pair)
  SHP = _BP_SHP and 0 < npair_explicit and 4 * (20 * ngeom + npair + npair_explicit) + 1024 <= 48 * 1024

  @wp.func_native(
    f"__shared__ float buf[{3 * ngeom}]; int o = 3 * i; if (op == 1) {{ buf[o] = v[0]; buf[o + 1] = v[1]; "
    "buf[o + 2] = v[2]; } return wp::vec3(buf[o], buf[o + 1], buf[o + 2]);"
  )
  def shx(op: int, i: int, v: wp.vec3) -> wp.vec3: ...

  @wp.func_native(f"__shared__ float buf[{ngeom}]; if (op == 1) buf[i] = v; return buf[i];")
  def shr(op: int, i: int, v: float) -> float: ...

  @wp.func_native(f"__shared__ float buf[{max(npair_explicit, 1)}]; if (op == 1) buf[i] = v; return buf[i];")
  def shp(op: int, i: int, v: float) -> float: ...

  # (MJW_BP_XR: position and bounding radius as one 16-byte shared entry, one load per geom)
  @wp.func_native(
    f"__shared__ float4 buf[{ngeom}]; if (op == 1) buf[i] = make_float4(v[0], v[1], v[2], r); "
    "const float4 q = buf[i]; return wp::vec4(q.x, q.y, q.z, q.w);"
  )
  def shxr(op: int, i: int, v: wp.vec3, r: float) -> wp.vec4: ...

  @wp.func_native(f"__shared__ int buf[{npair}]; if (op == 1) buf[i] = v; return buf[i];")
  def shc(op: int, i: int, v: int) -> int: ...

  # per geom in shared memory for the full filter (MJW_BP_SHGEOM): rotation, aabb center / size, margin + gap
  @wp.func_native(
    f"__shared__ float buf[{9 * ngeom}]; float* b = buf + 9 * i; if (op == 1) for (int k = 0; k < 9; k++) "
    "b[k] = (&m.data[0][0])[k]; wp::mat33 r; for (int k = 0; k < 9; k++) (&r.data[0][0])[k] = b[k]; return r;"
  )
  def shm(op: int, i: int, m: wp.mat33) -> wp.mat33: ...

  @wp.func_native(
    f"__shared__ float buf[{6 * ngeom}]; int o = 6 * i + 3 * j; if (op == 1) {{ buf[o] = v[0]; buf[o + 1] = v[1]; "
    "buf[o + 2] = v[2]; } return wp::vec3(buf[o], buf[o + 1], buf[o + 2]);"
  )
  def sha(op: int, i: int, j: int, v: wp.vec3) -> wp.vec3: ...

  @wp.func_native(f"__shared__ float buf[{ngeom}]; if (op == 1) buf[i] = v; return buf[i];")
  def she(op: int, i: int, v: float) -> float: ...

  @wp.func
  def filter_sh(
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    geom1: int,
    geom2: int,
    pairid: int,
    worldid: int,
  ) -> bool:
    # _broadphase_filter with the per-geom quantities from shared memory
    center1, center2 = sha(0, geom1, 0, wp.vec3(0.0)), sha(0, geom2, 0, wp.vec3(0.0))
    size1, size2 = sha(0, geom1, 1, wp.vec3(0.0)), sha(0, geom2, 1, wp.vec3(0.0))
    xr1 = wp.vec4()
    xr2 = wp.vec4()
    rbound1 = float(0.0)
    rbound2 = float(0.0)
    if wp.static(_BP_XR):
      xr1 = shxr(0, geom1, wp.vec3(0.0), 0.0)
      xr2 = shxr(0, geom2, wp.vec3(0.0), 0.0)
      rbound1 = xr1[3]
      rbound2 = xr2[3]
    else:
      rbound1, rbound2 = shr(0, geom1, 0.0), shr(0, geom2, 0.0)
    effective_margin1 = float(0.0)
    effective_margin2 = float(0.0)
    if pairid >= 0:
      if wp.static(SHP):
        effective_margin1 = shp(0, pairid, 0.0)
      else:
        pair_margin_id = worldid % npair_margin if wp.static(npair_margin > 1) else 0
        pair_gap_id = worldid % npair_gap if wp.static(npair_gap > 1) else 0
        effective_margin1 = pair_margin[pair_margin_id, pairid] + pair_gap[pair_gap_id, pairid]
    else:
      effective_margin1 = she(0, geom1, 0.0)
      effective_margin2 = she(0, geom2, 0.0)
    xpos1 = wp.vec3()
    xpos2 = wp.vec3()
    if wp.static(_BP_XR):
      xpos1 = wp.vec3(xr1[0], xr1[1], xr1[2])
      xpos2 = wp.vec3(xr2[0], xr2[1], xr2[2])
    else:
      xpos1, xpos2 = shx(0, geom1, wp.vec3(0.0)), shx(0, geom2, wp.vec3(0.0))
    xmat1, xmat2 = shm(0, geom1, wp.mat33(0.0)), shm(0, geom2, wp.mat33(0.0))
    if rbound1 == 0.0:  # (geom1 is a plane)
      if wp.static(opt_broadphase_filter & BroadphaseFilter.PLANE):
        return _plane_filter(rbound2, effective_margin1, effective_margin2, xpos1, xpos2, xmat1, wp.vec3(0.0), False)
    elif rbound2 == 0.0:  # (geom2 is a plane)
      if wp.static(opt_broadphase_filter & BroadphaseFilter.PLANE):
        return _plane_filter(rbound1, effective_margin1, effective_margin2, xpos2, xpos1, xmat2, wp.vec3(0.0), False)
    else:
      if wp.static(opt_broadphase_filter & BroadphaseFilter.SPHERE):
        if not _sphere_filter(
          rbound1, rbound2, effective_margin1, effective_margin2, xpos1, xpos2, wp.vec3(0.0), wp.vec3(0.0), False
        ):
          return False
      if wp.static(opt_broadphase_filter & BroadphaseFilter.AABB):
        if not _aabb_filter(center1, center2, size1, size2, effective_margin1, effective_margin2, xpos1, xpos2, xmat1, xmat2):
          return False
      if wp.static(opt_broadphase_filter & BroadphaseFilter.OBB):
        if wp.static(_OBB_REL):
          if not _obb_filter_rel(
            center1, center2, size1, size2, effective_margin1, effective_margin2, xpos1, xpos2, xmat1, xmat2
          ):
            return False
        elif not _obb_filter(center1, center2, size1, size2, effective_margin1, effective_margin2, xpos1, xpos2, xmat1, xmat2):
          return False
    return True

  @wp.func
  def pretest(
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    worldid: int,
    pid: wp.vec2i,
    geom: wp.vec2i,
    valid: bool,
  ) -> int:
    if not valid:
      return 0
    if wp.static(not SPHERE):
      return 1
    xa = wp.vec4()
    xb = wp.vec4()
    r1 = float(0.0)
    r2 = float(0.0)
    if wp.static(_BP_XR):
      xa = shxr(0, geom[0], wp.vec3(0.0), 0.0)
      xb = shxr(0, geom[1], wp.vec3(0.0), 0.0)
      r1 = xa[3]
      r2 = xb[3]
    else:
      r1 = shr(0, geom[0], 0.0)
      r2 = shr(0, geom[1], 0.0)
    if pid[1] >= 0 or r1 == 0.0 or r2 == 0.0:
      return 1
    em1 = float(0.0)
    em2 = float(0.0)
    if pid[0] >= 0:
      if wp.static(SHP):
        em1 = shp(0, pid[0], 0.0)
      else:
        pair_margin_id = worldid % npair_margin if wp.static(npair_margin > 1) else 0
        pair_gap_id = worldid % npair_gap if wp.static(npair_gap > 1) else 0
        em1 = pair_margin[pair_margin_id, pid[0]] + pair_gap[pair_gap_id, pid[0]]
    else:
      margin_id = worldid % ngeom_margin if wp.static(ngeom_margin > 1) else 0
      gap_id = worldid % ngeom_gap if wp.static(ngeom_gap > 1) else 0
      em1 = geom_margin[margin_id, geom[0]] + geom_gap[gap_id, geom[0]]
      em2 = geom_margin[margin_id, geom[1]] + geom_gap[gap_id, geom[1]]
    pa = wp.vec3()
    pb = wp.vec3()
    if wp.static(_BP_XR):
      pa = wp.vec3(xa[0], xa[1], xa[2])
      pb = wp.vec3(xb[0], xb[1], xb[2])
    else:
      pa = shx(0, geom[0], wp.vec3(0.0))
      pb = shx(0, geom[1], wp.vec3(0.0))
    if _sphere_filter(r1, r2, em1, em2, pa, pb, wp.vec3(0.0), wp.vec3(0.0), False):
      return 1
    return 0

  FUSED = len(fused_funcs) > 0
  # (static values inside a wp.func do not reach the module hash: the fused collisions as one kernel-level static,
  # else a cached module of other pair types would be loaded)
  import zlib  # noqa: PLC0415

  FUSED_SIG = zlib.crc32(repr(([(int(a), int(b)) for a, b in fused_types], [f.key for f in fused_funcs], lean)).encode())

  @wp.func
  def narrow(
    geom_type: wp.array[int],
    geom_condim: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_priority: wp.array[int],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    geom_size: wp.array2d[wp.vec3],
    geom_friction: wp.array2d[wp.vec3],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    geom_adhesion: wp.array2d[float],
    mesh_vertadr: wp.array[int],
    mesh_vertnum: wp.array[int],
    mesh_graphadr: wp.array[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
    mesh_polynum: wp.array[int],
    mesh_polyadr: wp.array[int],
    mesh_polynormal: wp.array[wp.vec3],
    mesh_polyvertadr: wp.array[int],
    mesh_polyvertnum: wp.array[int],
    mesh_polyvert: wp.array[int],
    mesh_polymapadr: wp.array[int],
    mesh_polymapnum: wp.array[int],
    mesh_polymap: wp.array[int],
    pair_dim: wp.array[int],
    pair_solref: wp.array2d[wp.vec2],
    pair_solreffriction: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[vec5],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    pair_adhesion: wp.array2d[float],
    pair_friction: wp.array2d[vec5],
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    naconmax_in: int,
    geoms: wp.vec2i,
    pairid: wp.vec2i,
    worldid: int,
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
  ):
    # (collision_primitive._primitive_narrowphase for one pair)
    margin, gap = contact_margin_gap(geom_margin, geom_gap, pair_margin, pair_gap, geoms, pairid[0], worldid)
    condim, friction, solref, solreffriction, solimp, adhesion = contact_material_params(
      geom_condim,
      geom_priority,
      geom_solref,
      geom_solimp,
      geom_friction,
      geom_adhesion,
      pair_dim,
      pair_solref,
      pair_solreffriction,
      pair_solimp,
      pair_adhesion,
      pair_friction,
      geoms,
      pairid[0],
      worldid,
    )
    geom1, geom2 = geom_collision_pair(
      geom_type,
      geom_dataid,
      geom_size,
      mesh_vertadr,
      mesh_vertnum,
      mesh_graphadr,
      mesh_vert,
      mesh_graph,
      mesh_polynum,
      mesh_polyadr,
      mesh_polynormal,
      mesh_polyvertadr,
      mesh_polyvertnum,
      mesh_polyvert,
      mesh_polymapadr,
      mesh_polymapnum,
      mesh_polymap,
      geom_xpos_in,
      geom_xquat_in,
      geoms,
      worldid,
    )
    if wp.static(lean):  # (contact_cn.np_lean)
      friction = vec5(0.0)
      solref = wp.vec2(0.0)
      solreffriction = wp.vec2(0.0)
      solimp = vec5(0.0)
      adhesion = float(0.0)
    type1 = geom_type[geoms[0]]
    type2 = geom_type[geoms[1]]
    for i in range(wp.static(len(fused_funcs))):
      if wp.static(fused_types[i][0]) == type1 and wp.static(fused_types[i][1]) == type2:
        wp.static(fused_funcs[i])(
          naconmax_in,
          geom1,
          geom2,
          worldid,
          margin,
          gap,
          condim,
          friction,
          solref,
          solreffriction,
          solimp,
          adhesion,
          geoms,
          pairid,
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

  @wp.kernel(module="unique", enable_backward=False, grid_stride=_NOGS_COL)
  def kernel(
    # Model:
    geom_type: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_aabb: wp.array3d[wp.vec3],
    geom_rbound: wp.array2d[float],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    nxn_geom_pair: wp.array[wp.vec2i],
    nxn_pairid: wp.array[wp.vec2i],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    naconmax_in: int,
    # Data out:
    ncollision_out: wp.array[int],
    # Out:
    collision_pair_out: wp.array[wp.vec2i],
    collision_pairid_out: wp.array[wp.vec2i],
    collision_worldid_out: wp.array[int],
    ne_out: wp.array[int],
    nf_out: wp.array[int],
    nl_out: wp.array[int],
    nefc_out: wp.array[int],
    efc_jtdaj_nblock_out: wp.array[int],
    efc_nnz_out: wp.array[int],
    hcount_out: wp.array[int],
    # Fused narrowphase:
    geom_condim: wp.array[int],
    geom_priority: wp.array[int],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    geom_size: wp.array2d[wp.vec3],
    geom_friction: wp.array2d[wp.vec3],
    geom_adhesion: wp.array2d[float],
    mesh_vertadr: wp.array[int],
    mesh_vertnum: wp.array[int],
    mesh_graphadr: wp.array[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
    mesh_polynum: wp.array[int],
    mesh_polyadr: wp.array[int],
    mesh_polynormal: wp.array[wp.vec3],
    mesh_polyvertadr: wp.array[int],
    mesh_polyvertnum: wp.array[int],
    mesh_polyvert: wp.array[int],
    mesh_polymapadr: wp.array[int],
    mesh_polymapnum: wp.array[int],
    mesh_polymap: wp.array[int],
    pair_dim: wp.array[int],
    pair_solref: wp.array2d[wp.vec2],
    pair_solreffriction: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[vec5],
    pair_adhesion: wp.array2d[float],
    pair_friction: wp.array2d[vec5],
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
  ):
    t = wp.tid()
    if wp.static(FUSED_SIG) == -1:  # (never: the fused collisions in the module hash)
      return
    worldid = t // wp.static(TPB)
    tl = t - wp.static(TPB) * worldid
    if tl == 0 and ne_out:  # (constraint._zero_constraint_counts of this step's make_constraint)
      ne_out[worldid] = 0
      nf_out[worldid] = 0
      nl_out[worldid] = 0
      nefc_out[worldid] = 0
      efc_jtdaj_nblock_out[worldid] = 0
      efc_nnz_out[worldid] = 0
      if hcount_out:
        hcount_out[worldid] = 0
    lane = tl & 31
    rbound_id = worldid % ngeom_rbound if wp.static(ngeom_rbound > 1) else 0
    for g in range(tl, wp.static(ngeom), wp.static(TPB)):
      if wp.static(_BP_XR):
        shxr(1, g, geom_xpos_in[worldid, g], geom_rbound[rbound_id, g])
      else:
        shx(1, g, geom_xpos_in[worldid, g])
        shr(1, g, geom_rbound[rbound_id, g])
      if wp.static(SHG):
        aabb_id = worldid % ngeom_aabb if wp.static(ngeom_aabb > 1) else 0
        sha(1, g, 0, geom_aabb[aabb_id, g, 0])
        sha(1, g, 1, geom_aabb[aabb_id, g, 1])
        shm(1, g, quat_to_mat(geom_xquat_in[worldid, g]))
        margin_id = worldid % ngeom_margin if wp.static(ngeom_margin > 1) else 0
        gap_id = worldid % ngeom_gap if wp.static(ngeom_gap > 1) else 0
        she(1, g, geom_margin[margin_id, g] + geom_gap[gap_id, g])
    if wp.static(SHP):
      pm_id = worldid % npair_margin if wp.static(npair_margin > 1) else 0
      pg_id = worldid % npair_gap if wp.static(npair_gap > 1) else 0
      for i in range(tl, wp.static(max(npair_explicit, 1)), wp.static(TPB)):
        shp(1, i, pair_margin[pm_id, i] + pair_gap[pg_id, i])
    if tl == 0:
      _bp_count(0, 0)
    _bp_syncthreads()

    npair_dyn = nxn_geom_pair.shape[0]  # (a runtime bound: no unrolling)
    # two pairs per iteration: their load chains overlap
    for k in range(0, npair_dyn, wp.static(2 * TPB)):
      e0 = k + tl
      e1 = e0 + wp.static(TPB)
      i0 = wp.min(e0, npair_dyn - 1)
      i1 = wp.min(e1, npair_dyn - 1)
      if wp.static(_BP_LD2):
        pid0 = _ld2(nxn_pairid, i0)
        pid1 = _ld2(nxn_pairid, i1)
        geom0 = _ld2(nxn_geom_pair, i0)
        geom1_ = _ld2(nxn_geom_pair, i1)
      else:
        pid0 = nxn_pairid[i0]
        pid1 = nxn_pairid[i1]
        geom0 = nxn_geom_pair[i0]
        geom1_ = nxn_geom_pair[i1]
      keep0 = pretest(geom_margin, geom_gap, pair_margin, pair_gap, worldid, pid0, geom0, e0 < npair_dyn)
      keep1 = pretest(geom_margin, geom_gap, pair_margin, pair_gap, worldid, pid1, geom1_, e1 < npair_dyn)
      bal0 = _bp_ballot(keep0)
      bal1 = _bp_ballot(keep1)
      base = int(0)
      if lane == 0 and (bal0 | bal1) != wp.uint32(0):
        base = _bp_count(1, _bp_popc(bal0) + _bp_popc(bal1))
      base = _bp_shfl0(base)
      if keep0 != 0:
        shc(1, base + _bp_rank_below(bal0, lane), e0)
      if keep1 != 0:
        shc(1, base + _bp_popc(bal0) + _bp_rank_below(bal1, lane), e1)
    _bp_syncthreads()

    ncand = _bp_count(2, 0)
    for c in range(tl, ncand, wp.static(TPB)):
      elementid = shc(0, c, 0)
      geom = wp.vec2i()
      pairid = wp.vec2i()
      if wp.static(_BP_LD2):
        geom = _ld2(nxn_geom_pair, elementid)
        pairid = _ld2(nxn_pairid, elementid)
      else:
        geom = nxn_geom_pair[elementid]
        pairid = nxn_pairid[elementid]
      geom1 = geom[0]
      geom2 = geom[1]
      type1 = geom_type[geom1]
      type2 = geom_type[geom2]

      if wp.static(ngeom_dataid > 1):
        dataid_id = worldid % ngeom_dataid
        if _mesh_missing(geom_dataid, geom1, type1, dataid_id) or _mesh_missing(geom_dataid, geom2, type2, dataid_id):
          continue

      keep = False
      if wp.static(SHG):
        keep = filter_sh(pair_margin, pair_gap, geom1, geom2, pairid[0], worldid)
      else:
        keep = bp_filter(
          geom_aabb,
          geom_rbound,
          geom_margin,
          geom_gap,
          pair_margin,
          pair_gap,
          geom_xpos_in,
          geom_xquat_in,
          geom_xpos_in,
          geom_rbound,
          geom1,
          geom2,
          type1,
          type2,
          pairid[0],
          worldid,
        )
      if keep or pairid[1] >= 0:
        if wp.static(FUSED):
          wp.atomic_add(ncollision_out, 0, 1)  # kernel_analyzer: ignore[atomic]  (the broadphase overflow test)
          gp = wp.vec2i(geom1, geom2)
          if type1 > type2:
            gp = wp.vec2i(geom2, geom1)
          narrow(
            geom_type,
            geom_condim,
            geom_dataid,
            geom_priority,
            geom_solref,
            geom_solimp,
            geom_size,
            geom_friction,
            geom_margin,
            geom_gap,
            geom_adhesion,
            mesh_vertadr,
            mesh_vertnum,
            mesh_graphadr,
            mesh_vert,
            mesh_graph,
            mesh_polynum,
            mesh_polyadr,
            mesh_polynormal,
            mesh_polyvertadr,
            mesh_polyvertnum,
            mesh_polyvert,
            mesh_polymapadr,
            mesh_polymapnum,
            mesh_polymap,
            pair_dim,
            pair_solref,
            pair_solreffriction,
            pair_solimp,
            pair_margin,
            pair_gap,
            pair_adhesion,
            pair_friction,
            geom_xpos_in,
            geom_xquat_in,
            naconmax_in,
            gp,
            pairid,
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
        else:
          _add_geom_pair(
            naconmax_in,
            geom1,
            geom2,
            type1,
            type2,
            worldid,
            pairid,
            ncollision_out,
            collision_pair_out,
            collision_pairid_out,
            collision_worldid_out,
          )

  return kernel


@wp.kernel
def _contact_surfacevel(
  # Model:
  geom_surfacevel: wp.array2d[vec6],
  # Data in:
  geom_xpos_in: wp.array2d[wp.vec3],
  geom_xquat_in: wp.array2d[wp.quat],
  contact_pos_in: wp.array[wp.vec3],
  contact_frame_in: wp.array[wp.mat33],
  contact_geom_in: wp.array[wp.vec2i],
  contact_worldid_in: wp.array[int],
  naconmax_in: int,
  nacon_in: wp.array[int],
  # Data out:
  contact_surfacevel_out: wp.array[wp.vec3],
):
  conid = wp.tid()
  if conid >= wp.min(nacon_in[0], naconmax_in):
    return

  geom = contact_geom_in[conid]
  g0 = geom[0]
  g1 = geom[1]
  if g0 < 0 and g1 < 0:
    contact_surfacevel_out[conid] = wp.vec3(0.0)
    return

  worldid = contact_worldid_in[conid]
  sv_id = worldid % geom_surfacevel.shape[0]
  sv0 = geom_surfacevel[sv_id, g0] if g0 >= 0 else vec6(0.0)
  sv1 = geom_surfacevel[sv_id, g1] if g1 >= 0 else vec6(0.0)

  has_sv0 = sv0[0] != 0.0 or sv0[1] != 0.0 or sv0[2] != 0.0 or sv0[3] != 0.0 or sv0[4] != 0.0 or sv0[5] != 0.0
  has_sv1 = sv1[0] != 0.0 or sv1[1] != 0.0 or sv1[2] != 0.0 or sv1[3] != 0.0 or sv1[4] != 0.0 or sv1[5] != 0.0

  if not (has_sv0 or has_sv1):
    contact_surfacevel_out[conid] = wp.vec3(0.0)
    return

  pos = contact_pos_in[conid]
  svel = wp.vec3(0.0)
  sang = wp.vec3(0.0)

  if has_sv0:
    vw0, ww0 = _geom_surface_velocity(
      geom_xpos_in[worldid, g0],
      quat_to_mat(geom_xquat_in[worldid, g0]),
      sv0,
      pos,
    )
    svel -= vw0
    sang -= ww0

  if has_sv1:
    vw1, ww1 = _geom_surface_velocity(
      geom_xpos_in[worldid, g1],
      quat_to_mat(geom_xquat_in[worldid, g1]),
      sv1,
      pos,
    )
    svel += vw1
    sang += ww1

  frame = contact_frame_in[conid]
  contact_surfacevel_out[conid] = wp.vec3(
    wp.dot(frame[1], svel),
    wp.dot(frame[2], svel),
    wp.dot(frame[0], sang),
  )


# per-world broadphase for many geom pairs (MJW_BP_SAPW): one block per world computes each geom's frame and world box
# once in shared memory, tests every listed pair against the filter's necessary conditions there (bounding spheres,
# the world boxes of the oriented boxes, planes) and keeps the survivors as per-world candidates, which then get
# main's filter and pair output: most pairs are rejected without loading or rotating anything per pair
_BP_SAPW = os.environ.get("MJW_BP_SAPW", "1") == "1"
# (above the per-world kernel's range: sharpa_wave's 2528 pairs 155 vs 204 us, three_humanoids' 1566 131 vs 103)
_BP_SAPW_MINPAIR = int(os.environ.get("MJW_BP_SAPW_MINPAIR", "2048"))
_BP_SAPW_TPB = 256
_BP_SAPW_SLEEP = os.environ.get("MJW_BP_SAPW_SLEEP", "1") == "1"
_BP_AWAKE_MAIN = os.environ.get("MJW_BP_AWAKE_MAIN", "1") == "1"  # (sleep: main's awake tree-pair broadphase)
_BP_SAPW_UNR = int(os.environ.get("MJW_BP_SAPW_UNR", "8"))
_BP_SAPW_WPB = int(os.environ.get("MJW_BP_SAPW_WPB", "1"))  # (worlds per block: 4 measured slower on aloha_pot)

_SAPW_SRC = r"""
#define A1(T, a, i) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0]))
#define A2(T, a, i, j) (*(T*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1]))
#define A3f(a, i, j, k) (*(float*)((char*)(a).data + (size_t)(i) * (a).strides[0] + (size_t)(j) * (a).strides[1] + (size_t)(k) * (a).strides[2]))
// WPB worlds per block (the pair list read once for them); per world and geom, as 16-byte entries (one shared load
// each): origin and bounding radius + margin + gap (sP; planes: -1 - margin - gap), the world box of its oriented box
// with the margin + gap and a rounding slack (center sB0, half extents sB1; planes: sB0 its normal)
__shared__ float4 sP[WPB * NG], sB0[WPB * NG];
#if BOX
__shared__ float4 sB1[WPB * NG];
#endif
__shared__ int sCnt[WPB];
#if SLEEP
// (whether the geom's body is awake: the filter skips the pairs of two bodies that are not)
__shared__ unsigned char sA[WPB * NG];
#endif
const int tid = threadIdx.x;
const int nw = geom_xpos.shape[0];
if (tid < WPB) sCnt[tid] = 0;
for (int t = tid; t < WPB * NG; t += NT) {
  const int k = t / NG, g = t - k * NG, w = wid * WPB + k;
  if (w >= nw) continue;
#if SLEEP
  sA[t] = A2(int, body_awake, w, A1(int, geom_bodyid, g)) == AWAKE;
#endif
  const int rid = w % geom_rbound.shape[0], mid = w % geom_margin.shape[0], gid = w % geom_gap.shape[0];
  const int aid = w % geom_aabb.shape[0];
  const float* p = &A2(float, geom_xpos, w, g);
  const float* q = &A2(float, geom_xquat, w, g);  // (w, x, y, z)
  const float qw = q[0], qx = q[1], qy = q[2], qz = q[3];
  const float R[9] = {1.f - 2.f * (qy * qy + qz * qz), 2.f * (qx * qy - qw * qz), 2.f * (qx * qz + qw * qy),
                      2.f * (qx * qy + qw * qz), 1.f - 2.f * (qx * qx + qz * qz), 2.f * (qy * qz - qw * qx),
                      2.f * (qx * qz - qw * qy), 2.f * (qy * qz + qw * qx), 1.f - 2.f * (qx * qx + qy * qy)};
  const float r = A2(float, geom_rbound, rid, g);
  const float marg = A2(float, geom_margin, mid, g) + A2(float, geom_gap, gid, g);
  sP[t] = make_float4(p[0], p[1], p[2], r == 0.f ? -1.f - marg : (r + marg) * (1.f + 1e-4f) + 1e-6f);
  if (r == 0.f) { sB0[t] = make_float4(R[2], R[5], R[8], 0.f); continue; }
#if BOX
  const float* ac = &A3f(geom_aabb, aid, g, 0);
  const float* as = &A3f(geom_aabb, aid, g, 1);
  float c[3], h[3];
  for (int k2 = 0; k2 < 3; k2++) {
    c[k2] = p[k2] + R[3 * k2] * ac[0] + R[3 * k2 + 1] * ac[1] + R[3 * k2 + 2] * ac[2];
    h[k2] = fabsf(R[3 * k2]) * as[0] + fabsf(R[3 * k2 + 1]) * as[1] + fabsf(R[3 * k2 + 2]) * as[2] + marg;
    h[k2] += 1e-4f * (fabsf(c[k2]) + h[k2]) + 1e-6f;
  }
  sB0[t] = make_float4(c[0], c[1], c[2], 0.f);
  sB1[t] = make_float4(h[0], h[1], h[2], 0.f);
#endif
}
__syncthreads();
const int cap = cand_out.shape[1];
#if TCULL  // (pairs of two trees after the always-tested ones, by tree pair: tested if the trees' boxes overlap)
const int np = A1(int, tcull, 0), nseg = A1(int, tcull, 1);
__shared__ float sTb[NTR * 6];
for (int t = tid; t < NTR; t += NT) {  // (a tree's box: its geoms' bounding spheres; a plane: everything)
  const int ga = A1(int, tcull, 2 + 4 * nseg + 2 * t), gb = A1(int, tcull, 3 + 4 * nseg + 2 * t);
  float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
  for (int g = ga; g < gb; g++) {
    const float4 a = sP[g];
    if (a.w < 0.f) { lo[0] = lo[1] = lo[2] = -1e30f; hi[0] = hi[1] = hi[2] = 1e30f; break; }
    lo[0] = fminf(lo[0], a.x - a.w); lo[1] = fminf(lo[1], a.y - a.w); lo[2] = fminf(lo[2], a.z - a.w);
    hi[0] = fmaxf(hi[0], a.x + a.w); hi[1] = fmaxf(hi[1], a.y + a.w); hi[2] = fmaxf(hi[2], a.z + a.w);
  }
  for (int k2 = 0; k2 < 3; k2++) { sTb[6 * t + k2] = lo[k2]; sTb[6 * t + 3 + k2] = hi[k2]; }
}
__syncthreads();
#else
const int np = packed.shape[0];
#endif
auto pairtest = [&](const int e, const int pk) {
  const int g0 = pk & 2047, h0 = (pk >> 11) & 2047;
  for (int k = 0; k < WPB; k++) {
    const int w = wid * WPB + k;
    if (w >= nw) break;
    const int g = k * NG + g0, h = k * NG + h0;
#if SLEEP
    if (!sA[g] && !sA[h]) continue;
#endif
    if (!(pk >> 22)) {  // (explicit and sensor pairs: always to the filter)
      const float4 a = sP[g], b = sP[h];
      const float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
      if (a.w < 0.f || b.w < 0.f) {
        if (PLANE && !(a.w < 0.f && b.w < 0.f)) {  // (_plane_filter: distance along the plane's normal)
          const float4 n = sB0[a.w < 0.f ? g : h];
          const float sgn = a.w < 0.f ? -1.f : 1.f;  // (other minus plane)
          const float d = sgn * (dx * n.x + dy * n.y + dz * n.z);
          const float bound = a.w < 0.f ? b.w + (-1.f - a.w) : a.w + (-1.f - b.w);
          if (d > bound * (1.f + 1e-4f) + 1e-4f * fabsf(d) + 1e-6f) continue;
        }
      } else {
        if (SPH) {
          const float bd = a.w + b.w + 1e-4f * (fabsf(dx) + fabsf(dy) + fabsf(dz));
          if (dx * dx + dy * dy + dz * dz > bd * bd) continue;
        }
#if BOX
        const float4 c1 = sB0[g], c2 = sB0[h], h1 = sB1[g], h2 = sB1[h];
        if (fabsf(c1.x - c2.x) > h1.x + h2.x || fabsf(c1.y - c2.y) > h1.y + h2.y || fabsf(c1.z - c2.z) > h1.z + h2.z) continue;
#endif
      }
    }
    const int slot = atomicAdd(&sCnt[k], 1);
    if (slot < cap) A2(int, cand_out, w, slot) = e;
  }
};
// (UNR pairs per thread and pass, their loads issued together: the list misses L1)
for (int e0 = tid; e0 < np; e0 += UNR * NT) {
 int pks[UNR];
#pragma unroll
 for (int u = 0; u < UNR; u++) pks[u] = e0 + u * NT < np ? A1(int, packed, e0 + u * NT) : 0;
#pragma unroll
 for (int u = 0; u < UNR; u++) {
  const int e = e0 + u * NT;
  if (e >= np) break;
  pairtest(e, pks[u]);  // (geom1 | geom2 << 11 | explicit or sensor pair << 22)
 }
}
#if TCULL
{  // (WPB 1: the block's world) the tree pairs whose boxes overlap, a thread each, then their pairs
  __shared__ int sOv[NSEG], sNov;
  if (tid == 0) sNov = 0;
  __syncthreads();
  for (int sg = tid; sg < nseg; sg += NT) {
    const int t1 = A1(int, tcull, 2 + 4 * sg), t2 = A1(int, tcull, 3 + 4 * sg);
    bool ov = true;
    for (int k2 = 0; k2 < 3; k2++)
      ov = ov && sTb[6 * t1 + k2] <= sTb[6 * t2 + 3 + k2] && sTb[6 * t2 + k2] <= sTb[6 * t1 + 3 + k2];
    if (ov) sOv[atomicAdd(&sNov, 1)] = sg;
  }
  __syncthreads();
  const int nov = sNov;
  for (int i = 0; i < nov; i++) {
    const int sg = sOv[i];
    const int ea = A1(int, tcull, 4 + 4 * sg), eb = A1(int, tcull, 5 + 4 * sg);
    for (int e = ea + tid; e < eb; e += NT) pairtest(e, A1(int, packed, e));
  }
}
#endif
__syncthreads();
if (tid < WPB && wid * WPB + tid < nw) A1(int, count_out, wid * WPB + tid) = sCnt[tid] <= cap ? sCnt[tid] : -1;
"""


def _sapw_wpb(ngeom: int) -> int:
  """Worlds per block (MJW_BP_SAPW_WPB), as many as fit 40 KB of shared memory."""
  return max(1, min(_BP_SAPW_WPB, 40 * 1024 // (48 * ngeom)))


@cache_kernel
def _sapw_candidates(ngeom: int, bp_filter: int, sleep: bool = False, ntr: int = 0, nseg: int = 0):
  box = bool(bp_filter & (BroadphaseFilter.AABB | BroadphaseFilter.OBB))
  src = (
    f"#define TCULL {int(ntr > 0)}\n#define NTR {max(ntr, 1)}\n#define NSEG {max(nseg, 1)}\n#define SLEEP {int(sleep)}\n#define AWAKE {int(SleepState.AWAKE)}\n#define UNR {_BP_SAPW_UNR}\n"
    f"#define NG {ngeom}\n#define NT {_BP_SAPW_TPB}\n#define WPB {_sapw_wpb(ngeom)}\n#define SPH {int(bool(bp_filter & BroadphaseFilter.SPHERE))}\n"
    f"#define PLANE {int(bool(bp_filter & BroadphaseFilter.PLANE))}\n#define BOX {int(box)}\n"
  ) + _SAPW_SRC

  @wp.func_native(src)
  def scan(
    wid: int,
    packed: wp.array[int],
    geom_aabb: wp.array3d[wp.vec3],
    geom_rbound: wp.array2d[float],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    geom_xpos: wp.array2d[wp.vec3],
    geom_xquat: wp.array2d[wp.quat],
    geom_bodyid: wp.array[int],
    body_awake: wp.array2d[int],
    tcull: wp.array[int],
    cand_out: wp.array2d[int],
    count_out: wp.array[int],
  ): ...

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    packed: wp.array[int],
    geom_aabb: wp.array3d[wp.vec3],
    geom_rbound: wp.array2d[float],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    geom_xpos: wp.array2d[wp.vec3],
    geom_xquat: wp.array2d[wp.quat],
    geom_bodyid: wp.array[int],
    body_awake: wp.array2d[int],
    tcull: wp.array[int],
    cand_out: wp.array2d[int],
    count_out: wp.array[int],
  ):
    wid, lane = wp.tid()
    scan(
      wid,
      packed,
      geom_aabb,
      geom_rbound,
      geom_margin,
      geom_gap,
      geom_xpos,
      geom_xquat,
      geom_bodyid,
      body_awake,
      tcull,
      cand_out,
      count_out,
    )

  return kernel


@cache_kernel
def _sapw_filter(
  opt_broadphase_filter: int,
  ngeom_aabb: int,
  ngeom_rbound: int,
  ngeom_margin: int,
  ngeom_gap: int,
  npair_margin: int,
  npair_gap: int,
  enable_sleep: bool,
  incremental: bool,
  check_woke: bool,
):
  """_nxn_broadphase's filter and output on each world's candidates (all its listed pairs if it had too many)."""

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    geom_type: wp.array[int],
    geom_bodyid: wp.array[int],
    geom_aabb: wp.array3d[wp.vec3],
    geom_rbound: wp.array2d[float],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    nxn_geom_pair: wp.array[wp.vec2i],
    nxn_pairid: wp.array[wp.vec2i],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    body_awake_in: wp.array2d[int],
    naconmax_in: int,
    # In:
    cand_in: wp.array2d[int],
    count_in: wp.array[int],
    body_awake_prev_in: wp.array2d[int],
    woke_in: wp.array[int],
    # Data out:
    ncollision_out: wp.array[int],
    # Out:
    collision_pair_out: wp.array[wp.vec2i],
    collision_pairid_out: wp.array[wp.vec2i],
    collision_worldid_out: wp.array[int],
  ):
    worldid, slot = wp.tid()
    if wp.static(check_woke):
      if woke_in[0] == 0:
        return
    n = count_in[worldid]
    cap = cand_in.shape[1]
    nlist = nxn_geom_pair.shape[0]
    e = slot
    while e < wp.where(n < 0, nlist, n):
      elementid = wp.where(n < 0, e, cand_in[worldid, wp.min(e, cap - 1)])
      e += wp.where(n < 0, cap, nlist + cap)
      geom = nxn_geom_pair[elementid]
      geom1 = geom[0]
      geom2 = geom[1]
      if wp.static(enable_sleep):
        if wp.static(_skip_sleep_pair(incremental))(geom_bodyid, body_awake_in, body_awake_prev_in, worldid, geom1, geom2):
          continue
      pairid = nxn_pairid[elementid]
      if (
        wp.static(
          _broadphase_filter(opt_broadphase_filter, ngeom_aabb, ngeom_rbound, ngeom_margin, ngeom_gap, npair_margin, npair_gap)
        )(
          geom_aabb,
          geom_rbound,
          geom_margin,
          geom_gap,
          pair_margin,
          pair_gap,
          geom_xpos_in,
          geom_xquat_in,
          geom_xpos_in,
          geom_rbound,
          geom1,
          geom2,
          geom_type[geom1],
          geom_type[geom2],
          pairid[0],
          worldid,
        )
        or pairid[1] >= 0
      ):
        _add_geom_pair(
          naconmax_in,
          geom1,
          geom2,
          geom_type[geom1],
          geom_type[geom2],
          worldid,
          pairid,
          ncollision_out,
          collision_pair_out,
          collision_pairid_out,
          collision_worldid_out,
        )

  return kernel


_SAPW_BUF = {}
_SAPW_PACK = {}


@wp.kernel
def _sapw_pack(pairs: wp.array[wp.vec2i], pairids: wp.array[wp.vec2i], packed: wp.array[int]):
  e = wp.tid()
  pid = pairids[e]
  packed[e] = pairs[e][0] | (pairs[e][1] << 11) | (wp.where(pid[0] >= 0 or pid[1] >= 0, 1, 0) << 22)


_BP_TCULL = os.environ.get("MJW_BP_TCULL", "1") == "1"
_BP_TCULL_MINSEG = int(os.environ.get("MJW_BP_TCULL_MINSEG", "256"))  # (pairs per pair of trees, mean)
_SAPW_TC = {}  # id(m.nxn_pairid_filtered) -> (key, pairs, pairids, packed, table, ntree)


def _sapw_tree_cull(m: Model):
  """The pair list with tree culling (sap world): the pairs always tested (one tree, the world, explicit), then
  per pair of trees its pairs; the table: [always, segments, per segment (t1, t2, start, end), per tree geoms
  (start, end)]. None where geoms are not contiguous per tree, or with fewer than two trees."""
  key = id(m.nxn_pairid_filtered)
  e = _SAPW_TC.get(key)
  if e is not None and e[0] is m.nxn_pairid_filtered:
    return e[1:]
  out = None
  if _BP_TCULL and _BP_SAPW_WPB == 1 and m.ntree >= 2:
    pairs = m.nxn_geom_pair_filtered.numpy()
    pid = m.nxn_pairid_filtered.numpy()
    gt = m.body_treeid.numpy()[m.geom_bodyid.numpy()]
    ranges = []
    ok = True
    for t in range(m.ntree):
      idx = np.nonzero(gt == t)[0]
      if idx.size and idx[-1] - idx[0] + 1 != idx.size:
        ok = False
        break
      ranges.append((int(idx[0]), int(idx[-1]) + 1) if idx.size else (0, 0))
    if ok and len(pairs):
      t1, t2 = gt[pairs[:, 0]], gt[pairs[:, 1]]
      always = (t1 < 0) | (t2 < 0) | (t1 == t2) | (pid[:, 0] >= 0) | (pid[:, 1] >= 0)
      a, b = np.minimum(t1, t2), np.maximum(t1, t2)
      seg_key = np.where(always, -1, a * m.ntree + b)
      order = np.argsort(seg_key, kind="stable")
      na = int(always.sum())
      segs = []
      ks = seg_key[order]
      i = na
      while i < len(order):
        j = i
        while j < len(order) and ks[j] == ks[i]:
          j += 1
        segs.append((int(ks[i] // m.ntree), int(ks[i] % m.ntree), i, j))
        i = j
      # (pays only with large groups mostly apart: h16 -1..-2%; many small groups, aloha_clutter, s1: +3-4%)
      if (
        segs
        and len(segs) <= 4096
        and (len(order) - na) >= 0.8 * len(order)
        and (len(order) - na) >= _BP_TCULL_MINSEG * len(segs)
      ):
        tab = [na, len(segs)] + [v for sg in segs for v in sg] + [v for r in ranges for v in r]
        dev = m.nxn_pairid_filtered.device
        pr = wp.array(pairs[order], dtype=wp.vec2i, device=dev)
        pi = wp.array(pid[order], dtype=wp.vec2i, device=dev)
        packed = wp.empty(len(order), dtype=int, device=dev)
        wp.launch(_sapw_pack, dim=len(order), inputs=[pr, pi], outputs=[packed])
        out = (pr, pi, packed, wp.array(np.asarray(tab, dtype=np.int32), dtype=int, device=dev), m.ntree)
  _SAPW_TC[key] = (m.nxn_pairid_filtered, out)
  return (out,)


def _sapw_cap(m: Model) -> int:
  return min(m.nxn_geom_pair_filtered.shape[0], max(4 * m.ngeom, 256))


def sap_world_supported(m: Model, d: Data) -> bool:
  return (
    _BP_SAPW
    and not speculative_enabled(m)
    and d.geom_xpos.device.is_cuda
    and m.nxn_geom_pair_filtered.shape[0] >= _BP_SAPW_MINPAIR
    and m.ngeom <= 2048
    and m.geom_dataid.shape[0] <= 1
  )


def _launch_sap_world(m: Model, d: Data, ctx, enable_sleep: bool, incremental: bool, awake_prev_in, woke):
  cap = _sapw_cap(m)
  key = id(d.geom_xpos)
  if key not in _SAPW_BUF or _SAPW_BUF[key][0] is not d.geom_xpos or _SAPW_BUF[key][1].shape[1] != cap:
    dev = d.geom_xpos.device
    _SAPW_BUF[key] = (d.geom_xpos, wp.empty((d.nworld, cap), dtype=int, device=dev), wp.empty(d.nworld, dtype=int, device=dev))
  cand, count = _SAPW_BUF[key][1:]
  pkey = id(m.nxn_pairid_filtered)
  if pkey not in _SAPW_PACK or _SAPW_PACK[pkey][0] is not m.nxn_pairid_filtered:
    dev = d.geom_xpos.device
    packed = wp.empty(m.nxn_geom_pair_filtered.shape[0], dtype=int, device=dev)
    wp.launch(_sapw_pack, dim=packed.shape[0], inputs=[m.nxn_geom_pair_filtered, m.nxn_pairid_filtered], outputs=[packed])
    _SAPW_PACK[pkey] = (m.nxn_pairid_filtered, packed)
  packed = _SAPW_PACK[pkey][1]
  pairs, pairids, tcull, ntr = m.nxn_geom_pair_filtered, m.nxn_pairid_filtered, None, 0
  tc = _sapw_tree_cull(m)[0] if m.ntree <= 256 else None
  nseg = 0
  if tc is not None:  # (tree culling: the pairs in the culled order, for both kernels)
    pairs, pairids, packed, tcull, ntr = tc
    nseg = int(tcull.shape[0] - 2 - 2 * ntr) // 4
  wp.launch_tiled(
    _sapw_candidates(m.ngeom, int(m.opt.broadphase_filter), bool(enable_sleep and _BP_SAPW_SLEEP), ntr, nseg),
    dim=(d.nworld + _sapw_wpb(m.ngeom) - 1) // _sapw_wpb(m.ngeom),
    inputs=[
      packed,
      m.geom_aabb,
      m.geom_rbound,
      m.geom_margin,
      m.geom_gap,
      d.geom_xpos,
      d.geom_xquat,
      m.geom_bodyid,
      d.body_awake,
      tcull,
    ],
    outputs=[cand, count],
    block_dim=_BP_SAPW_TPB,
  )
  check_woke = incremental and (woke is not None)
  woke_in = woke if woke is not None else d.nacon
  kernel = _sapw_filter(
    m.opt.broadphase_filter,
    m.geom_aabb.shape[0],
    m.geom_rbound.shape[0],
    m.geom_margin.shape[0],
    m.geom_gap.shape[0],
    m.pair_margin.shape[0],
    m.pair_gap.shape[0],
    enable_sleep,
    incremental,
    check_woke,
  )
  wp.launch(
    kernel,
    dim=(d.nworld, cap),
    inputs=[
      m.geom_type,
      m.geom_bodyid,
      m.geom_aabb,
      m.geom_rbound,
      m.geom_margin,
      m.geom_gap,
      m.pair_margin,
      m.pair_gap,
      pairs,
      pairids,
      d.geom_xpos,
      d.geom_xquat,
      d.body_awake,
      d.naconmax,
      cand,
      count,
      awake_prev_in,
      woke_in,
    ],
    outputs=[d.ncollision, ctx.collision_pair, ctx.collision_pairid, ctx.collision_worldid],
  )


@event_scope
def nxn_broadphase(
  m: Model,
  d: Data,
  ctx: CollisionContext,
  awake_prev: Optional[wp.array] = None,
  woke: Optional[wp.array] = None,
  update_awake_treepairs: bool = True,
):
  """Runs broadphase collision detection using a brute-force N-squared approach.

  This function iterates through a pre-filtered list of all possible geometry pairs and
  performs a quick bounding sphere check to identify potential collisions.

  For each pair that passes the sphere check, it populates the collision arrays in `d`
  (`d.collision_pair`, `d.collision_pairid`, etc.), which are then consumed by the
  narrowphase.

  The initial list of pairs is filtered at model creation time to exclude pairs based on
  `contype`/`conaffinity`, parent-child relationships, and explicit `<exclude>` tags.

  Passing ``awake_prev`` runs the incremental sleeping pass: only pairs involving a newly-awakened
  body are emitted.
  """
  enable_sleep = bool(m.opt.enableflags & EnableBit.SLEEP)
  incremental = awake_prev is not None
  awake_prev_in = awake_prev if awake_prev is not None else d.body_awake
  zero = getattr(d, "_bp_zero", None)

  def _launch_world():
    fused = fused_narrowphase(m, d) if not incremental else None  # ((types, funcs), lean) or None
    d._bp_fused = fused is not None
    ft, ff, lean = ((), (), False) if fused is None else (tuple(fused[0][0]), tuple(fused[0][1]), fused[1])
    if fused is not None:
      d._np_lean = lean
    fused_np = [
      m.geom_condim,
      m.geom_priority,
      m.geom_solref,
      m.geom_solimp,
      m.geom_size,
      m.geom_friction,
      m.geom_adhesion,
      m.mesh_vertadr,
      m.mesh_vertnum,
      m.mesh_graphadr,
      m.mesh_vert,
      m.mesh_graph,
      m.mesh_polynum,
      m.mesh_polyadr,
      m.mesh_polynormal,
      m.mesh_polyvertadr,
      m.mesh_polyvertnum,
      m.mesh_polyvert,
      m.mesh_polymapadr,
      m.mesh_polymapnum,
      m.mesh_polymap,
      m.pair_dim,
      m.pair_solref,
      m.pair_solreffriction,
      m.pair_solimp,
      m.pair_adhesion,
      m.pair_friction,
      d.contact.dist,
      d.contact.pos,
      d.contact.frame,
      d.contact.includemargin,
      None if lean else d.contact.friction,
      None if lean else d.contact.solref,
      None if lean else d.contact.solreffriction,
      None if lean else d.contact.solimp,
      d.contact.dim,
      d.contact.geom,
      None if lean else d.contact.efc_address,
      d.contact.worldid,
      d.contact.type,
      None if lean else d.contact.geomcollisionid,
      None if lean else d.contact.adhesion,
      d.nacon,
    ]
    wp.launch(
      _nxn_broadphase_world(
        m.opt.broadphase_filter,
        m.geom_aabb.shape[0],
        m.geom_rbound.shape[0],
        m.geom_margin.shape[0],
        m.geom_gap.shape[0],
        m.pair_margin.shape[0],
        m.pair_gap.shape[0],
        m.geom_dataid.shape[0],
        m.ngeom,
        m.nxn_geom_pair_filtered.shape[0],
        ft,
        ff,
        lean,
        m.npair,
      ),
      dim=_BP_WORLD_TPB * d.nworld,
      block_dim=_BP_WORLD_TPB,
      inputs=[
        m.geom_type,
        m.geom_dataid,
        m.geom_aabb,
        m.geom_rbound,
        m.geom_margin,
        m.geom_gap,
        m.pair_margin,
        m.pair_gap,
        m.nxn_geom_pair_filtered,
        m.nxn_pairid_filtered,
        d.geom_xpos,
        d.geom_xquat,
        d.naconmax,
      ],
      outputs=[
        d.ncollision,
        ctx.collision_pair,
        ctx.collision_pairid,
        ctx.collision_worldid,
      ]
      + list(zero or (None,) * 7)
      + (fused_np if fused is not None else [None] * len(fused_np)),
    )
    d._counts_zeroed = zero is not None

  ntreepair = m.nxn_treepair_body.shape[0]
  npair = m.nxn_geom_pair_filtered.shape[0]
  # (sleep: main's awake tree-pair broadphase, which also keeps the awake tree pairs)
  awake_tp = enable_sleep and not incremental and 0 < ntreepair <= d.nxn_awake_tp_id.shape[1] and npair > 0
  if nxn_broadphase_world_supported(m, d, enable_sleep):
    _launch_world()
    return
  if sap_world_supported(m, d) and not (awake_tp and _BP_AWAKE_MAIN):
    _launch_sap_world(m, d, ctx, enable_sleep, incremental, awake_prev_in, woke)
    return

  check_woke = incremental and (woke is not None)
  woke_in = woke if woke is not None else d.nacon
  enable_speculative, geom_dx_in, geom_sweep_in = _ensure_speculative_motion(m, d, ctx, incremental)

  ntreepair = m.nxn_treepair_body.shape[0]
  npair = m.nxn_geom_pair_filtered.shape[0]
  if enable_sleep and not incremental and ntreepair > 0 and ntreepair <= d.nxn_awake_tp_id.shape[1] and npair > 0:
    sleep.update_awake_treepairs(m, d, if_uninitialized=not update_awake_treepairs)
    nchunk = max(1, min(-(-1024 // d.nworld), -(-npair // m.block_dim.nxn_broadphase)))
    wp.launch_tiled(
      _nxn_broadphase_awake(
        m.opt.broadphase_filter,
        m.geom_aabb.shape[0],
        m.geom_rbound.shape[0],
        m.geom_margin.shape[0],
        m.geom_gap.shape[0],
        m.pair_margin.shape[0],
        m.pair_gap.shape[0],
        m.geom_dataid.shape[0],
        enable_speculative,
        ctx.sensor_collision_due.size > 0,
      ),
      dim=(d.nworld, nchunk),
      block_dim=m.block_dim.nxn_broadphase,
      inputs=[
        m.geom_type,
        m.geom_dataid,
        m.geom_aabb,
        m.geom_rbound,
        m.geom_margin,
        m.geom_gap,
        m.pair_margin,
        m.pair_gap,
        m.nxn_geom_pair_filtered,
        m.nxn_pairid_filtered,
        m.nxn_treepair_adr,
        d.geom_xpos,
        d.geom_xquat,
        d.nxn_awake_tp_count,
        d.nxn_awake_tp_id,
        d.nxn_awake_tp_prefix,
        d.naconmax,
        geom_dx_in,
        geom_sweep_in,
        nchunk,
        ctx.sensor_collision_due,
      ],
      outputs=[
        d.ncollision,
        ctx.collision_pair,
        ctx.collision_pairid,
        ctx.collision_worldid,
      ],
    )
    return

  kernel = _nxn_broadphase(
    m.opt.broadphase_filter,
    m.geom_aabb.shape[0],
    m.geom_rbound.shape[0],
    m.geom_margin.shape[0],
    m.geom_gap.shape[0],
    m.pair_margin.shape[0],
    m.pair_gap.shape[0],
    m.geom_dataid.shape[0],
    enable_sleep,
    incremental,
    check_woke,
    enable_speculative,
    ctx.sensor_collision_due.size > 0,
  )
  block_size, min_grid_size = wp.get_suggested_block_size(kernel, d.geom_xpos.device)
  wp.launch(
    kernel,
    dim=(d.nworld, m.nxn_geom_pair_filtered.shape[0]),
    block_dim=m.block_dim.nxn_broadphase,
    max_blocks=8 * block_size * min_grid_size // m.block_dim.nxn_broadphase,
    inputs=[
      m.geom_type,
      m.geom_dataid,
      m.geom_aabb,
      m.geom_rbound,
      m.geom_margin,
      m.geom_gap,
      m.pair_margin,
      m.pair_gap,
      m.nxn_geom_pair_filtered,
      m.nxn_pairid_filtered,
      m.nxn_geom_pair_body,
      d.geom_xpos,
      d.geom_xquat,
      d.body_awake,
      d.naconmax,
      awake_prev_in,
      woke_in,
      geom_dx_in,
      geom_sweep_in,
      ctx.sensor_collision_due,
    ],
    outputs=[
      d.ncollision,
      ctx.collision_pair,
      ctx.collision_pairid,
      ctx.collision_worldid,
    ],
  )


def _collision_table_pairs(m: Model) -> tuple[list[tuple[GeomType, GeomType]], list[tuple[GeomType, GeomType]]]:
  collision_table = MJ_COLLISION_TABLE
  if m.opt.disableflags & DisableBit.NATIVECCD:
    collision_table = collision_table.copy()
    collision_table[(GeomType.BOX, GeomType.BOX)] = CollisionType.PRIMITIVE

  convex_pairs = [key for key, value in collision_table.items() if value == CollisionType.CONVEX]
  primitive_pairs = [key for key, value in collision_table.items() if value == CollisionType.PRIMITIVE]
  return convex_pairs, primitive_pairs


@wp.kernel
def _copy_body_awake_if_woke(
  # Data in:
  body_awake_in: wp.array2d[int],
  # In:
  woke_in: wp.array[int],
  # Out:
  awake_prev_out: wp.array2d[int],
):
  worldid, bodyid = wp.tid()
  if woke_in[0] == 0:
    return
  awake_prev_out[worldid, bodyid] = body_awake_in[worldid, bodyid]


def copy_body_awake_if_woke(m: Model, d: Data, woke: wp.array, awake_prev: wp.array):
  """Snapshots d.body_awake into awake_prev when woke[0] != 0."""
  wp.launch(
    _copy_body_awake_if_woke,
    dim=(d.nworld, m.nbody),
    inputs=[d.body_awake, woke],
    outputs=[awake_prev],
  )


@wp.kernel
def _accum_ncollision(
  # In:
  ncollision_inc_in: wp.array[int],
  # Data out:
  ncollision_out: wp.array[int],
):
  ncollision_out[0] += ncollision_inc_in[0]


@wp.kernel
def _collision_sensor_due_kernel(
  # Model:
  sensor_type: wp.array[int],
  sensor_history: wp.array2d[wp.vec2i],
  sensor_historyadr: wp.array2d[int],
  sensor_interval: wp.array2d[wp.vec2],
  # Data in:
  time_in: wp.array[float],
  history_in: wp.array2d[float],
  # Out:
  sensor_collision_due_out: wp.array[bool],
):
  """Mark worlds where any collision sensor is due at the current time."""
  worldid, sid = wp.tid()
  st = sensor_type[sid]
  if st != SensorType.GEOMDIST and st != SensorType.GEOMNORMAL and st != SensorType.GEOMFROMTO:
    return
  nsample = sensor_history[worldid % sensor_history.shape[0], sid][0]
  if nsample <= 0:
    sensor_collision_due_out[worldid] = True
    return
  period = sensor_interval[worldid % sensor_interval.shape[0], sid][0]
  if period <= 0.0:
    sensor_collision_due_out[worldid] = True
    return
  buf_offset = sensor_historyadr[worldid % sensor_historyadr.shape[0], sid]
  if history.interval_due(history_in[worldid, buf_offset], period, time_in[worldid]):
    sensor_collision_due_out[worldid] = True


def prepare_collision_context(m: Model, d: Data) -> CollisionContext:
  """Creates a CollisionContext with broadphase and narrowphase scratch buffers pre-allocated."""
  ctx = create_collision_context(d.naconmax)
  if m.opt.enableflags & EnableBit.SLEEP:
    ctx.woke = wp.empty(1, dtype=int)
    ctx.awake_prev = wp.empty_like(d.body_awake)
    ctx.ncollision_inc = wp.empty(1, dtype=int)  # (only the incremental pass: no allocation node per step otherwise)
  if m.nsensorcollision > 0 and m.has_sensor_collision_interval:
    ctx.sensor_collision_due = wp.empty(d.nworld, dtype=bool)
  if d.naconmax > 0 and not (m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.CONTACT)):
    convex_pairs, _ = _collision_table_pairs(m)
    if speculative_enabled(m):
      prepare_speculative_context(m, d, ctx, convex_pairs)
    prepare_convex_context(m, d, ctx, convex_pairs)
    if m.has_sdf_geom:
      prepare_sdf_context(d, ctx)
  return ctx


def _narrowphase(m: Model, d: Data, ctx: CollisionContext, incremental: bool = False):
  convex_pairs, primitive_pairs = _collision_table_pairs(m)
  use_speculative = speculative_enabled(m)

  if use_speculative and incremental:
    speculative_begin_pass(d, ctx)

  # TODO(team): we should reject far-away contacts in the narrowphase instead of constraint
  #             partitioning because we can move some pressure of the atomics
  if getattr(d, "_bp_fused", False):  # (the per-world broadphase ran the primitive collisions: fused_narrowphase)
    d._bp_fused = False
  else:
    convex_narrowphase(m, d, ctx, convex_pairs)
    primitive_narrowphase(m, d, ctx, primitive_pairs)

  if m.has_sdf_geom:
    sdf_narrowphase(m, d, ctx)

  if use_speculative:
    speculative_narrowphase(m, d, ctx, incremental=incremental)


@event_scope
def collision(
  m: Model,
  d: Data,
  ctx: Optional[CollisionContext] = None,
  awake_prev: Optional[wp.array] = None,
  woke: Optional[wp.array] = None,
  sort_contacts: bool = True,
  update_awake_treepairs: bool = True,
  sap_reuse: bool = False,
):
  """Runs the full collision detection pipeline.

  This function orchestrates the broadphase and narrowphase collision detection stages. It
  first identifies potential collision pairs using a broadphase algorithm (either N-squared
  or Sweep-and-Prune, based on `m.opt.broadphase`). Then, for each potential pair, it
  performs narrowphase collision detection to compute detailed contact information like
  distance, position, and frame.

  The results are used to populate the `d.contact` array, and the total number of contacts
  is stored in `d.nacon`.  If `d.nacon` is larger than `d.naconmax` then an overflow has
  occurred and the remaining contacts will be skipped.  If this happens, raise the `nconmax`
  parameter in `io.make_data` or `io.put_data`.

  This function will do nothing except zero out arrays if collision detection is disabled
  via `m.opt.disableflags` or if `d.nacon` is 0.

  Passing `awake_prev` (the awake state snapshotted before the post-collision wake) runs the
  incremental sleeping pass: contacts are appended to the existing buffer and only pairs
  involving a newly-awakened body are emitted.

  Set `sort_contacts=False` to defer deterministic contact sorting to the caller, e.g. to sort
  once after both sleeping passes, outside the graph conditional body where the sorting
  workspace cannot be allocated.

  Set `sap_reuse=True` only when SAP projection inputs remain unchanged between the full and
  incremental passes; otherwise the incremental pass must reproject.
  """
  if ctx is not None and awake_prev is None:
    ctx.sap_sort_index = None
    ctx.sap_cumulative_sum = None

  if d.naconmax == 0 or m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.CONTACT):
    d.nacon.zero_()
    return

  ctx_created = ctx is None
  if ctx_created:
    ctx = prepare_collision_context(m, d)

  incremental = awake_prev is not None

  zeroed = getattr(d, "_col_zeroed", False) and not incremental  # (the kinematics kernel: smooth._col_counters)
  d._col_zeroed = False
  if incremental:
    # Append newly-awakened contacts to d.contact while counting incremental broadphase pairs
    # separately so pass-1 broadphase overflow is preserved.
    if ctx.ncollision_inc is None:
      ctx.ncollision_inc = wp.empty(1, dtype=int)
    ctx.ncollision_inc.zero_()
    d_col = dataclasses.replace(d, ncollision=ctx.ncollision_inc)
  else:
    if not zeroed:
      d.ncollision.zero_()
      d.nacon.zero_()
    d_col = d
    if m.nflex > 0:
      d.contact.flex.fill_(wp.vec2i(-1, -1))
      d.contact.elem.fill_(wp.vec2i(-1, -1))
      d.contact.vert.fill_(wp.vec2i(-1, -1))

  if ctx.sensor_collision_due.size > 0 and (not incremental or ctx_created):
    ctx.sensor_collision_due.zero_()
    wp.launch(
      _collision_sensor_due_kernel,
      dim=(d.nworld, m.nsensor),
      inputs=[m.sensor_type, m.sensor_history, m.sensor_historyadr, m.sensor_interval, d.time, d.history],
      outputs=[ctx.sensor_collision_due],
    )

  if m.opt.broadphase == BroadphaseType.NXN:
    nxn_broadphase(m, d_col, ctx, awake_prev, woke=woke, update_awake_treepairs=update_awake_treepairs)
  else:
    sap_broadphase(m, d_col, ctx, awake_prev, woke=woke, sap_reuse=sap_reuse)

  _narrowphase(m, d_col, ctx, incremental=incremental)

  if incremental:
    wp.launch(_accum_ncollision, dim=1, inputs=[ctx.ncollision_inc], outputs=[d.ncollision])

  # Flex collision is not sleeping-aware: pass 1 emits every flex contact regardless of awake state,
  # so the incremental pass has nothing to add (and re-running it would duplicate those contacts).
  # It therefore only runs on the full pass.
  if m.nflex > 0 and not incremental:
    flex_collision(m, d, ctx)

  if m.flg_surfacevel:
    wp.launch(
      _contact_surfacevel,
      dim=d.naconmax,
      inputs=[
        m.geom_surfacevel,
        d.geom_xpos,
        d.geom_xquat,
        d.contact.pos,
        d.contact.frame,
        d.contact.geom,
        d.contact.worldid,
        d.naconmax,
        d.nacon,
      ],
      outputs=[d.contact.surfacevel],
    )

  if m.callback.contactfilter:
    m.callback.contactfilter(m, d)

  if sort_contacts and (m.opt.deterministic & DeterminismType.CONTACTS):
    sort.contacts(d)
