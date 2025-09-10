#!/usr/bin/env python

import math
from typing import Callable

import einops
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lerobot.common.policies.act_flowmatching.configuration_actflow import ACTFlowConfig
from lerobot.common.policies.normalize import Normalize, Unnormalize
from lerobot.common.policies.pretrained import PreTrainedPolicy
from lerobot.common.policies.act.modeling_act import (
  ACTEncoder,
  ACTDecoder,
  ACTSinusoidalPositionEmbedding2d,
  create_sinusoidal_pos_embedding,
  get_activation_fn,
)
import torchvision
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.ops.misc import FrozenBatchNorm2d


class ACTFlowPolicy(PreTrainedPolicy):
  config_class = ACTFlowConfig
  name = "act_flowmatching"

  def __init__(self, config: ACTFlowConfig, dataset_stats: dict[str, dict[str, Tensor]] | None = None):
    super().__init__(config)
    config.validate_features()
    self.config = config

    self.normalize_inputs = Normalize(config.input_features, config.normalization_mapping, dataset_stats)
    self.normalize_targets = Normalize(config.output_features, config.normalization_mapping, dataset_stats)
    self.unnormalize_outputs = Unnormalize(config.output_features, config.normalization_mapping, dataset_stats)

    self.model = ACTFlow(config)

  def get_optim_params(self) -> dict:
    return self.parameters()

  def reset(self):
    pass

  def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
    batch = self.normalize_inputs(batch)
    if self.config.image_features:
      batch = dict(batch)
      batch["observation.images"] = [batch[key] for key in self.config.image_features]

    batch = self.normalize_targets(batch)
    loss, loss_dict = self.model.compute_flow_matching_loss(batch)
    return loss, loss_dict

  @torch.no_grad
  def select_action(self, batch: dict[str, Tensor]) -> Tensor:
    self.eval()
    batch = self.normalize_inputs(batch)
    if self.config.image_features:
      batch = dict(batch)
      batch["observation.images"] = [batch[key] for key in self.config.image_features]
    actions = self.model.generate_actions(batch)
    actions = self.unnormalize_outputs({"action": actions})["action"]
    return actions[:, 0]


class ACTFlow(nn.Module):
  """ACT backbone with Flow Matching instead of VAE.

  Flow matching trains a time-conditioned vector field v_theta(x_t, cond, t)
  to match the probability flow from a simple prior to the data distribution.
  We adopt linear interpolation x_t = (1 - t) * x_0 + t * x_1 where x_1 ~ N(0, I).
  The target velocity is v*(x_t) = x_1 - x_0 for conditional flow matching.
  We parameterize v_theta with the ACT encoder/decoder conditioned on t.
  """

  def __init__(self, config: ACTFlowConfig):
    super().__init__()
    self.config = config

    # Image backbone (same as ACT)
    if self.config.image_features:
      backbone_model = getattr(torchvision.models, config.vision_backbone)(
        replace_stride_with_dilation=[False, False, config.replace_final_stride_with_dilation],
        weights=config.pretrained_backbone_weights,
        norm_layer=FrozenBatchNorm2d,
      )
      self.backbone = IntermediateLayerGetter(backbone_model, return_layers={"layer4": "feature_map"})

    # Transformer encoder/decoder (reuse ACT blocks)
    self.encoder = ACTEncoder(config)
    self.decoder = ACTDecoder(config)

    # Tokens: [time_latent, (robot_state), (env_state), (image_pixels)]
    self.encoder_time_proj = nn.Linear(1, config.dim_model)
    if self.config.robot_state_feature:
      self.encoder_robot_state_input_proj = nn.Linear(self.config.robot_state_feature.shape[0], config.dim_model)
    if self.config.env_state_feature:
      self.encoder_env_state_input_proj = nn.Linear(self.config.env_state_feature.shape[0], config.dim_model)
    if self.config.image_features:
      self.encoder_img_feat_input_proj = nn.Conv2d(backbone_model.fc.in_features, config.dim_model, kernel_size=1)

    # Positional embeddings for encoder tokens
    n_1d_tokens = 1
    if self.config.robot_state_feature:
      n_1d_tokens += 1
    if self.config.env_state_feature:
      n_1d_tokens += 1
    self.encoder_1d_feature_pos_embed = nn.Embedding(n_1d_tokens, config.dim_model)
    if self.config.image_features:
      self.encoder_cam_feat_pos_embed = ACTSinusoidalPositionEmbedding2d(config.dim_model // 2)

    # Decoder positional embedding and output heads
    self.decoder_pos_embed = nn.Embedding(config.chunk_size, config.dim_model)
    # Vector field head (predict v_theta for each step)
    self.velocity_head = nn.Linear(config.dim_model, self.config.action_feature.shape[0])
    # Optional direct action head for reconstruction
    self.action_head = nn.Linear(config.dim_model, self.config.action_feature.shape[0])
    self.decoder_action_input_proj = nn.Linear(self.config.action_feature.shape[0], config.dim_model)

  def _encode_condition(self, batch: dict[str, Tensor], t_scalar: Tensor) -> tuple[Tensor, Tensor, int]:
    if "observation.images" in batch:
      batch_size = batch["observation.images"][0].shape[0]
    else:
      batch_size = batch["observation.environment_state"].shape[0]

    # Time token (B, D)
    t = t_scalar.view(-1, 1)
    time_token = self.encoder_time_proj(t)

    encoder_in_tokens = [time_token]
    encoder_in_pos_embed = list(self.encoder_1d_feature_pos_embed.weight.unsqueeze(1))

    if self.config.robot_state_feature:
      encoder_in_tokens.append(self.encoder_robot_state_input_proj(batch["observation.state"]))
    if self.config.env_state_feature:
      encoder_in_tokens.append(self.encoder_env_state_input_proj(batch["observation.environment_state"]))

    if self.config.image_features:
      all_cam_features = []
      all_cam_pos_embeds = []
      for img in batch["observation.images"]:
        cam_features = self.backbone(img)["feature_map"]
        cam_pos_embed = self.encoder_cam_feat_pos_embed(cam_features).to(dtype=cam_features.dtype)
        cam_features = self.encoder_img_feat_input_proj(cam_features)
        cam_features = einops.rearrange(cam_features, "b c h w -> (h w) b c")
        cam_pos_embed = einops.rearrange(cam_pos_embed, "b c h w -> (h w) b c")
        all_cam_features.append(cam_features)
        all_cam_pos_embeds.append(cam_pos_embed)
      encoder_in_tokens.extend(torch.cat(all_cam_features, axis=0))
      encoder_in_pos_embed.extend(torch.cat(all_cam_pos_embeds, axis=0))

    encoder_in_tokens = torch.stack(encoder_in_tokens, axis=0)
    encoder_in_pos_embed = torch.stack(encoder_in_pos_embed, axis=0)
    return encoder_in_tokens, encoder_in_pos_embed, batch_size

  def _decode_velocity(self, encoder_out: Tensor, encoder_pos_embed: Tensor | None, action_tokens: Tensor) -> Tensor:
    # action_tokens: (B, S, A) where S=chunk_size
    decoder_in = self.decoder_action_input_proj(action_tokens)        # (B, S, D)
    decoder_in = decoder_in.transpose(0, 1).contiguous()              # (S, B, D)

    decoder_out = self.decoder(
      decoder_in,
      encoder_out,
      encoder_pos_embed=encoder_pos_embed,
      decoder_pos_embed=self.decoder_pos_embed.weight.unsqueeze(1),
    )
    decoder_out = decoder_out.transpose(0, 1)                         # (B, S, D)
    velocity = self.velocity_head(decoder_out)                        # (B, S, A)
    actions_hat = self.action_head(decoder_out)                       # (B, S, A)
    return velocity, actions_hat

  def compute_flow_matching_loss(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
    """Conditional flow matching loss.

    - Sample t ~ Uniform(eps, 1 - eps)
    - Sample prior x1 ~ N(0, I)
    - Construct x_t = (1 - t) * x0 + t * x1
    - Target velocity: v* = x1 - x0 (constant in linear interpolation)
    - Predict v_theta(x_t, cond, t) with transformer and regress L2
    """
    x0 = batch["action"]  # (B, S, A)
    B, S, A = x0.shape
    device = x0.device

    eps = self.config.flow_time_epsilon
    t = torch.rand(B, device=device) * (1 - 2 * eps) + eps
    x1 = torch.randn_like(x0) * self.config.flow_prior_std

    # Broadcast t to (B, S, 1) for interpolation per batch
    t_b = t.view(B, 1, 1)
    x_t = (1 - t_b) * x0 + t_b * x1
    target_v = x1 - x0

    # Replace ground truth action with x_t as input to decoder conditioning
    # We feed condition through encoder (time, obs) and decode to per-step velocity
    encoder_in_tokens, encoder_in_pos_embed, batch_size = self._encode_condition(batch, t)
    encoder_out = self.encoder(encoder_in_tokens, pos_embed=encoder_in_pos_embed)
    v_theta, actions_hat = self._decode_velocity(encoder_out, encoder_in_pos_embed, x_t)

    # L2 loss with padding mask
    loss = F.mse_loss(v_theta, target_v, reduction="none")
    if "action_is_pad" in batch:
      loss = loss * (~batch["action_is_pad"].unsqueeze(-1))
    flow_loss = loss.mean()

    # L1 reconstruction on actions (x0) using actions_hat
    l1 = F.l1_loss(actions_hat, x0, reduction="none")
    if "action_is_pad" in batch:
      l1 = l1 * (~batch["action_is_pad"].unsqueeze(-1))
    l1_loss = l1.mean()

    loss = (1.0 -self.config.recon_weight) * flow_loss + self.config.recon_weight * l1_loss

    loss_dict = {
      "flow_loss": float(flow_loss.item()),
      "l1_loss": float(l1_loss.item()),
      "total_loss": float(loss.item()),
    }
    return loss, loss_dict

  @torch.no_grad
  def generate_actions(self, batch: dict[str, Tensor]) -> Tensor:
    """Integrate the learned velocity field with simple fixed-step Euler.

    Start from x1 ~ N(0, I) and integrate backward from t=1->0.
    """
    if "observation.images" in batch:
      B = batch["observation.images"][0].shape[0]
    else:
      B = batch["observation.environment_state"].shape[0]
    S = self.config.chunk_size
    A = self.config.action_feature.shape[0]
    device = self.encoder_1d_feature_pos_embed.weight.device

    x = torch.randn(B, S, A, device=device) * self.config.flow_prior_std
    T = self.config.flow_num_integration_steps
    for step in range(T, 0, -1):
      t = torch.full((B,), step / T, device=device)
      encoder_in_tokens, encoder_in_pos_embed, batch_size = self._encode_condition(batch, t)
      encoder_out = self.encoder(encoder_in_tokens, pos_embed=encoder_in_pos_embed)
      v, _ = self._decode_velocity(encoder_out, encoder_in_pos_embed, x)
      dt = -1.0 / T
      x = x + dt * v
    return x


