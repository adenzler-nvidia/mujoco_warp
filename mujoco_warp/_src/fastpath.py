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

"""Features the fused paths leave to the generic pipeline."""

from mujoco_warp._src import types


def generic_only(m: types.Model) -> bool:
  """Whether the model uses a feature the fused forward paths don't implement."""
  cb = m.callback
  return bool(
    m.nv == 0  # (no dofs: the native kernels' arrays would be empty)
    or m.opt.disableactuator
    or m.nhistory > 0
    or cb.control
    or cb.act_dyn
    or cb.act_gain
    or cb.act_bias
    or cb.passive
    or (m.opt.enableflags & (types.EnableBit.IPC | types.EnableBit.PRIMALNOSLIP))
    or (m.opt.integrator == types.IntegratorType.DISCRETE and m.nflex)
  )


def default_mixing(m: types.Model) -> bool:
  """The native contact kernels may rebuild the contacts' parameters from their geoms.

  They mix them by the default rules, and the contacts must be this step's own (Newton writes its own).
  """
  return m.opt.run_collision_detection and m.opt.fricmix == types.FricMix.MAX and m.opt.solmix == types.SolMix.AVERAGE
