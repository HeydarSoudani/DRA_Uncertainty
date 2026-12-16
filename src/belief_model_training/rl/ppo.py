# The loss functions below are adapted from veRL (verl/trainer/ppo/core_algos.py,
# Copyright 2024 Bytedance Ltd. and/or its affiliates), as vendored by Agent-BRACE
# (meow_tea_train/verl), licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0).
"""PPO losses of the belief model update: the ``vanilla`` dual-clip
policy loss and the KL penalty that Agent-BRACE's BeliefStateLMTrainer
takes from veRL, per token: the trainer weighs each sample's token losses
so a mini-batch's loss is ``rl.loss_agg_mode`` over the reply tokens of the
mini-batch on every GPU (``trainer.sample_weight``).  The ratio is clipped
to ``[1 - clip_ratio_low, 1 + clip_ratio_high]`` (veRL's ``cliprange_low``
/ ``cliprange_high``; DAPO's clip-higher when high > low)."""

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


def kl_penalty(log_prob: torch.Tensor, ref_log_prob: torch.Tensor, kind: str) -> torch.Tensor:
    """Per-token KL estimate to the reference policy (http://joschu.net/blog/kl-approx.html)."""
    if kind in ("kl", "k1"):
        return log_prob - ref_log_prob
    if kind == "abs":
        return (log_prob - ref_log_prob).abs()
    if kind in ("mse", "k2"):
        return 0.5 * (log_prob - ref_log_prob).square()
    if kind in ("low_var_kl", "k3"):
        kl = torch.clamp(ref_log_prob - log_prob, min=-20, max=20)
        return torch.clamp(torch.exp(kl) - kl - 1, min=-10, max=10)
    raise ValueError(f"unknown kl penalty {kind!r}")
