"""The policy update of stage rl: a LoRA on the start model, PPO-clipped.

A sample is one turn of a rollout (its prompt tokens, the sampled tokens,
their log-probs at sampling time) with its trajectory's advantage.  The loss
is veRL's dual-clip policy loss per token (``training_component.common.ppo``), the
mean over the tokens of a mini-batch (veRL's ``token-mean``); the log-probs
are those of the logits divided by the rollout temperature, as the engine
sampled them.  A mini-batch holds the turns of ``rl.ppo_mini_batch_trajectories``
trajectories and is one optimizer step; its forward passes are padded
micro-batches of at most ``rl.max_tokens_per_micro_batch`` tokens, the LM
head on the sampled tokens only.

``rl.turns_per_trajectory`` trains on a random pick of each trajectory's
turns (a turn's prompt holds the whole conversation before it, so the tokens
of a trajectory grow with the square of its turns); null: every turn.
"""

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import torch

from training_component.common import batching
from training_component.common.ppo import policy_token_losses
from training_component.common.student import (
    load_adapter, load_student, merged_weights, save_adapter, set_gradient_checkpointing, text_tokenizer,
)

from ..shared.config import TrainingConfig

@dataclass
class Sample:
    """One turn to train on."""
    prompt_ids: List[int]
    response_ids: List[int]
    old_log_probs: List[float]
    advantage: float
    trajectory: int   # the index of its trajectory in the iteration

    def __len__(self) -> int:
        return len(self.prompt_ids) + len(self.response_ids)


class DRAPPOTrainer:
    def __init__(self, model_path: str, cfg: TrainingConfig, device: torch.device, processor, seed: int = 0) -> None:
        from peft import LoraConfig, TaskType, get_peft_model

        rc = cfg.rl
        self.rc = rc
        self.device = device
        self.budget = rc.max_tokens_per_micro_batch or cfg.shared.max_seq_len
        torch.manual_seed(seed)
        model = load_student(model_path)
        set_gradient_checkpointing(model, rc.gradient_checkpointing)
        model.config.use_cache = False
        self.model = get_peft_model(model, LoraConfig(
            r=rc.lora_r, lora_alpha=rc.lora_alpha, lora_dropout=0.0, bias="none", task_type=TaskType.CAUSAL_LM,
            target_modules=list(cfg.sft.lora_target_modules)))
        self.model.to(device)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.params, lr=rc.learning_rate, weight_decay=0.0,
                                           fused=device.type == "cuda")
        self._rng = random.Random(seed)
        tok = text_tokenizer(processor)
        self._pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # -- weights --

    def save(self, path) -> None:
        save_adapter(self.model, path)

    def load(self, path) -> None:
        load_adapter(self.model, path)

    def merged_weights(self):
        """``(metadata, iterator)`` of the merged weights vLLM loads."""
        return merged_weights(self.model)

    def merge_and_save(self, adapter_dir, target, processor) -> None:
        """The adapter of *adapter_dir* merged into the start weights, saved to
        *target* (the served model); the trainer is unusable afterwards."""
        from training_component.common.checkpoint import save_merged
        self.load(adapter_dir)
        save_merged(self.model.merge_and_unload(), processor, target)

    def state_dict(self) -> Dict[str, Any]:
        return {"optimizer": self.optimizer.state_dict(), "rng": self._rng.getstate()}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self._rng.setstate(state["rng"])

    # -- log-probs --

    def _log_probs(self, samples: Sequence[Sample]) -> List[torch.Tensor]:
        """Per sample the log-probs of its sampled tokens under the current
        policy at the rollout temperature (with gradients)."""
        rows = [{"input_ids": s.prompt_ids + s.response_ids,
                 "labels": [batching.IGNORE] * len(s.prompt_ids) + s.response_ids} for s in samples]
        batch = batching.to_device(batching.collate(rows, False, self._pad_id), self.device)
        base = self.model.get_base_model()
        targets = batch["labels"][:, 1:]
        keep = targets.ne(batching.IGNORE)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            hidden = base.model(input_ids=batch["input_ids"], use_cache=False).last_hidden_state[:, :-1]
            lps = batching.token_log_probs(base.lm_head, hidden[keep], targets[keep], self.rc.temperature)
        return list(lps.split(keep.sum(1).tolist()))

    # -- update --

    def pick_turns(self, turns: int) -> List[int]:
        """The turns of a trajectory of *turns* turns to train on (``rl.turns_per_trajectory``)."""
        k = self.rc.turns_per_trajectory
        if k is None or turns <= k:
            return list(range(turns))
        return sorted(self._rng.sample(range(turns), k))

    def update(self, samples: List[Sample]) -> Dict[str, float]:
        """``rl.ppo_epochs`` passes over *samples*; the update's metrics."""
        rc = self.rc
        self.model.train()
        trajectories = sorted({s.trajectory for s in samples})
        stats = {"loss": 0.0, "tokens": 0, "clipped": 0, "kl": 0.0, "steps": 0, "grad_norm": 0.0, "logprob_gap": 0.0}
        for _ in range(rc.ppo_epochs):
            order = list(trajectories)
            self._rng.shuffle(order)
            for start in range(0, len(order), rc.ppo_mini_batch_trajectories):
                chosen = set(order[start:start + rc.ppo_mini_batch_trajectories])
                batch = [i for i, s in enumerate(samples) if s.trajectory in chosen]
                n_tokens = sum(len(samples[i].response_ids) for i in batch)
                if not n_tokens:
                    continue
                self.optimizer.zero_grad(set_to_none=True)
                for group in batching.micro_batches([len(s) for s in samples], batch, self.budget, packing=False):
                    lps = self._log_probs([samples[i] for i in group])
                    loss = torch.zeros((), device=self.device)
                    for lp, i in zip(lps, group):
                        s = samples[i]
                        old = torch.tensor(s.old_log_probs, dtype=lp.dtype, device=self.device)
                        losses, clipped, kl = policy_token_losses(old, lp, s.advantage, rc.clip_ratio_low,
                                                                  rc.clip_ratio_high, rc.clip_ratio_c)
                        loss = loss + losses.sum()
                        stats["clipped"] += int(clipped.sum())
                        stats["kl"] += float(kl.sum())
                        stats["logprob_gap"] += float((lp.detach() - old).abs().sum())
                    (loss / n_tokens).backward()
                    stats["loss"] += float(loss)
                stats["grad_norm"] += float(torch.nn.utils.clip_grad_norm_(self.params, rc.grad_clip))
                self.optimizer.step()
                stats["tokens"] += n_tokens
                stats["steps"] += 1
        self.optimizer.zero_grad(set_to_none=True)
        n, steps = max(1, stats["tokens"]), max(1, stats["steps"])
        return {"policy_loss": stats["loss"] / n, "clip_fraction": stats["clipped"] / n, "approx_kl": stats["kl"] / n,
                "logprob_gap": stats["logprob_gap"] / n, "grad_norm": stats["grad_norm"] / steps,
                "optimizer_steps": stats["steps"], "trained_tokens": stats["tokens"]}
