#!/usr/bin/env python

# Copyright 2025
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
from dataclasses import dataclass

from lerobot.common.policies.act.configuration_act import ACTConfig
from lerobot.configs.policies import PreTrainedConfig


@PreTrainedConfig.register_subclass("act_flowmatching")
@dataclass
class ACTFlowConfig(ACTConfig):
  """Configuration for Flow Matching variant of ACT.

  Extends ACTConfig but disables VAE and adds flow-matching specific fields.
  """

  # Disable VAE by default for flow matching
  use_vae: bool = False

  # Number of integration steps for ODE solver during inference.
  flow_num_integration_steps: int = 20

  # Small epsilon to avoid t exactly at 0 or 1 during training.
  flow_time_epsilon: float = 1e-3

  # Standard deviation of Gaussian prior used as start point x1 at t=1.
  flow_prior_std: float = 1.0

  # Weight for additional L1 reconstruction loss to stabilize training.
  recon_weight: float = 0.5

  # Learning preset (reuse ACT defaults)
  # optimizer fields inherited from ACTConfig

  def __post_init__(self):
    super().__post_init__()
    if self.use_vae:
      raise ValueError("ACTFlowConfig must not enable VAE; set use_vae=False.")
    if self.n_action_steps > self.chunk_size:
      raise ValueError(
        f"n_action_steps ({self.n_action_steps}) must be <= chunk_size ({self.chunk_size})"
      )


