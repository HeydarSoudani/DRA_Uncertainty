# The loss function below is adapted from veRL (verl/trainer/ppo/core_algos.py,
# Copyright 2024 Bytedance Ltd. and/or its affiliates), as vendored by Agent-BRACE
# (meow_tea_train/verl), licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0).
"""The PPO policy loss per token: veRL's ``vanilla`` dual-clip policy loss
(as Agent-BRACE's BeliefStateLMTrainer takes it).  The ratio is clipped to
``[1 - clip_ratio_low, 1 + clip_ratio_high]`` (veRL's ``cliprange_low`` /
``cliprange_high``; DAPO's clip-higher when high > low).  How the token
losses are summed and divided is each trainer's (the belief model's: by the
mini-batch's chains; the agent's: by the mini-batch's tokens)."""

from typing import Tuple

import torch


def policy_token_losses(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantage: float,
    clip_ratio_low: float,
    clip_ratio_high: float,
    clip_ratio_c: float = 3.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dual-clip PPO policy loss of one reply (1-D token tensors, one
    advantage); returns ``(token_losses, clipped, approx_kl)``: the per-token
    loss, whether each token's ratio was clipped, and each token's
    ``log pi_old - log pi``."""
    if clip_ratio_c <= 1.0:
        raise ValueError(f"clip_ratio_c must be > 1.0, got {clip_ratio_c}")
    negative_approx_kl = torch.clamp(log_prob - old_log_prob, min=-20.0, max=20.0)
    ratio = torch.exp(negative_approx_kl)
    pg_losses1 = -advantage * ratio
    pg_losses2 = -advantage * torch.clamp(ratio, 1 - clip_ratio_low, 1 + clip_ratio_high)
    clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)
    clipped = torch.gt(pg_losses2, pg_losses1)
    if advantage < 0:
        losses = torch.minimum(torch.full_like(clip_pg_losses1, -advantage * clip_ratio_c), clip_pg_losses1)
    else:
        losses = clip_pg_losses1
    return losses, clipped, -negative_approx_kl

