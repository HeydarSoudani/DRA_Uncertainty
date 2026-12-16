"""PPO update of the student belief model: a LoRA on the start model, one
replica per GPU (the PPO update of Agent-BRACE's BeliefStateLMTrainer: no
value function, no KL to a reference by default; the advantages are
computed by the caller, ``rl.loop``).

- A fresh LoRA (``rl.lora_r`` / ``rl.lora_alpha`` on
  ``sft.lora_target_modules``, no dropout) on the start model in bf16; the
  LoRA weights and AdamW in fp32, bf16 autocast (as stage sft).  A
  vision-language student (Qwen3.5) keeps its vision encoder frozen and unused.
- Forward passes take several samples at once: right-padded rows of
  similar length, at most ``rl.max_tokens_per_micro_batch`` tokens (rows x
  the longest), the LM head on the reply tokens only (``sft.batching``).
- ``log pi_old``: recomputed before the first optimizer step (veRL), so the
  first ratio is 1, or vLLM's (``rl.use_rollout_log_probs``); the gap
  between the two is reported (``rollout_logprob_gap``).  Log-probs are
  those of the logits divided by the sampling temperature.
- ``ppo_epochs`` passes over the batch in mini-batches of about
  ``ppo_mini_batch_chains`` chains over every GPU (all the calls of a chain
  in one mini-batch): every rank takes the same number of optimizer steps,
  each the gradient of the whole mini-batch (each rank's loss is scaled by
  the mini-batch's global token / sample count, then the LoRA gradients are
  summed over the ranks), clipped to ``grad_clip``.  The replicas stay identical.
- The KL penalty (``use_kl_loss``) is to the start model: the LoRA switched off.
- ``merged_weights`` gives vLLM the start weights plus the LoRA's (W + BA)
  in bf16, by checkpoint name; the vision encoder is not sent.
"""

import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch

from ..sft import batching
from ..shared.config import TrainingConfig
from ..shared.student import load_adapter, load_student, save_adapter, text_tokenizer
from .dist import Ranks, all_reduce_grads, gather, sum_floats
from .ppo import kl_penalty, policy_token_losses

#: Reply tokens per chunk of the LM head (log-probs and entropy), in fp32.
LOGIT_CHUNK = 1024
#: The LoRA adapter's name in PEFT.
ADAPTER = "default"
#: Parameters vLLM does not load (language_model_only) or does not have (no draft model).
NOT_SENT = ("model.visual.", "mtp.")


@dataclass
class Sample:
    """One trained call: its tokens, vLLM's log-probs and its advantage."""
    prompt_ids: List[int]
    response_ids: List[int]
    rollout_log_probs: List[float]
    advantage: float

    def __len__(self) -> int:
        return len(self.prompt_ids) + len(self.response_ids)


def sample_weight(mode: str, n_tokens: int, total_tokens: float, total_samples: float) -> float:
    """Scale of one sample's summed token loss such that the mini-batch's
    loss aggregates its samples' token losses with *mode* (veRL's
    ``loss_agg_mode``); the totals are over every rank."""
    if mode == "token-mean":
        return 1.0 / total_tokens
    if mode == "seq-mean-token-mean":
        return 1.0 / (total_samples * n_tokens)
    if mode == "seq-mean-token-sum":
        return 1.0 / total_samples
    raise ValueError(f"invalid loss_agg_mode: {mode}")


def mini_batches(units: List[List[int]], count: int, rng: random.Random) -> List[List[int]]:
    """*units* (the samples of each chain) shuffled and dealt into *count*
    mini-batches (some may be empty), flattened."""
    order = list(units)
    rng.shuffle(order)
    out: List[List[int]] = [[] for _ in range(count)]
    for k, unit in enumerate(order):
        out[k % count].extend(unit)
    return out


def _chunked_log_probs(logits_fn: Callable[[torch.Tensor], torch.Tensor], hidden: torch.Tensor,
                       labels: torch.Tensor, temperature: float, entropy: bool):
    """Log-probs of *labels* (and the entropies) from the hidden states of
    their positions, the LM head run on ``LOGIT_CHUNK`` positions at a time."""
    lps, ents = [], []
    for h, y in zip(hidden.split(LOGIT_CHUNK), labels.split(LOGIT_CHUNK)):
        z = logits_fn(h).float() / temperature
        lse = torch.logsumexp(z, dim=-1)
        lps.append(z.gather(-1, y.unsqueeze(-1)).squeeze(-1) - lse)
        if entropy:
            ents.append(lse - (torch.softmax(z, dim=-1) * z).sum(-1))
    return torch.cat(lps), (torch.cat(ents) if entropy else None)


class BeliefPPOTrainer:
    def __init__(self, model_path: str, cfg: TrainingConfig, ranks: Ranks, device: torch.device, seed: int = 0) -> None:
        from peft import LoraConfig, TaskType, get_peft_model

        rc = cfg.rl
        self.rc = rc
        self.ranks = ranks
        self.device = device
        self.budget = rc.max_tokens_per_micro_batch or cfg.shared.max_seq_len
        torch.manual_seed(seed)  # the LoRA init: the same on every rank
        model = load_student(model_path)
        if rc.gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        model.config.use_cache = False
        self.model = get_peft_model(model, LoraConfig(
            r=rc.lora_r, lora_alpha=rc.lora_alpha, lora_dropout=0.0, bias="none", task_type=TaskType.CAUSAL_LM,
            target_modules=list(cfg.sft.lora_target_modules)))
        self.model.to(device)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.params, lr=rc.learning_rate, weight_decay=0.0,
                                           fused=device.type == "cuda")
        self._rng = random.Random(seed)
        self._pad_id: Optional[int] = None

    def set_pad_id(self, processor) -> None:
        tok = text_tokenizer(processor)
        self._pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # -- weights --

    def save(self, path) -> None:
        save_adapter(self.model, path)

    def load(self, path) -> None:
        load_adapter(self.model, path)

    def merged_weights(self) -> Tuple[Callable[[], List[Tuple[str, Tuple[int, ...], torch.dtype]]],
                                      Callable[[], Iterator[Tuple[str, torch.Tensor]]]]:
        """``(metadata, iterator)`` of the merged weights vLLM loads (see the
        module docstring): the checkpoint name, shape and bf16 dtype of each,
        and a fresh pass over ``(name, tensor)``, one merged tensor at a time."""
        base = self.model.get_base_model()
        entries = []
        for name, param in base.named_parameters():
            if ".lora_" in name:
                continue
            clean = name.replace(".base_layer.", ".")
            if clean.startswith(NOT_SENT):
                continue
            lora = None
            if ".base_layer." in name and name.endswith(".weight"):
                lora = base.get_submodule(name[:-len(".base_layer.weight")])
            entries.append((clean, param, lora))

        def metadata():
            return [(clean, tuple(p.shape), torch.bfloat16) for clean, p, _ in entries]

        @torch.no_grad()
        def tensors():
            for clean, p, lora in entries:
                if lora is None or ADAPTER not in getattr(lora, "lora_A", {}):
                    yield clean, p.detach().to(torch.bfloat16)
                else:
                    yield clean, (p.float() + lora.get_delta_weight(ADAPTER).float()).to(torch.bfloat16)

        return metadata, tensors

    def merge_and_save(self, adapter_dir, target, processor) -> None:
        """The adapter of *adapter_dir* merged into the start weights, saved
        to *target* (the served model); the trainer is unusable afterwards."""
        self.load(adapter_dir)
        merged = self.model.merge_and_unload()
        merged.save_pretrained(str(target))
        processor.save_pretrained(str(target))

    # -- log-probs --

    def _forward(self, samples: Sequence[Sample], grad: bool, entropy: bool = False, adapter: bool = True):
        """Per sample: the log-probs of its reply tokens (and their entropies)."""
        rows = [{"input_ids": s.prompt_ids + s.response_ids,
                 "labels": [batching.IGNORE] * len(s.prompt_ids) + s.response_ids} for s in samples]
        batch = batching.to_device(batching.collate(rows, False, self._pad_id), self.device)
        base = self.model.get_base_model()
        targets = batch["labels"][:, 1:]
        keep = targets.ne(batching.IGNORE)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx, torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            if adapter:
                hidden = base.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                    use_cache=False).last_hidden_state[:, :-1]
            else:
                with self.model.disable_adapter():
                    hidden = base.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                        use_cache=False).last_hidden_state[:, :-1]
            lps, ents = _chunked_log_probs(base.lm_head, hidden[keep], targets[keep], self.rc.temperature, entropy)
        counts = keep.sum(1).tolist()
        return list(lps.split(counts)), (list(ents.split(counts)) if entropy else None)

    def _groups(self, samples: Sequence[Sample], indices: Sequence[int]) -> List[List[int]]:
        return batching.micro_batches([len(s) for s in samples], indices, self.budget, packing=False)

    @torch.no_grad()
    def _no_grad_log_probs(self, samples: List[Sample], batch: List[int], adapter: bool, entropy: bool):
        out: Dict[int, torch.Tensor] = {}
        ent_sum, ent_n = 0.0, 0
        self.model.eval()
        for group in self._groups(samples, batch):
            lps, ents = self._forward([samples[i] for i in group], grad=False, entropy=entropy, adapter=adapter)
            for k, i in enumerate(group):
                out[i] = lps[k].detach()
                if entropy:
                    ent_sum += float(ents[k].sum())
                    ent_n += ents[k].numel()
        return out, (ent_sum / ent_n if ent_n else None)

    # -- update --

    def update(self, samples: List[Sample], units: List[List[int]], iteration: int) -> Dict[str, float]:
        """One PPO update on this rank's *samples* (*units*: the samples of
        each chain); collective: every rank calls it, with or without
        samples.  Samples without a reply or with a zero advantage carry no
        gradient and are skipped."""
        rc, ranks = self.rc, self.ranks
        trained = {i for i, s in enumerate(samples) if s.response_ids and s.advantage != 0.0}
        units = [u for u in ([i for i in u if i in trained] for u in units) if u]
        batch = [i for u in units for i in u]
        total_chains = int(sum_floats(ranks, [len(units)], self.device)[0])
        if total_chains == 0:
            return {"n_samples": 0}
        n_mini = math.ceil(total_chains / rc.ppo_mini_batch_chains)

        rollout = {i: torch.tensor(samples[i].rollout_log_probs, device=self.device) for i in batch}
        if rc.use_rollout_log_probs:
            old_lps, entropy = rollout, None
        else:
            old_lps, entropy = self._no_grad_log_probs(samples, batch, adapter=True, entropy=True)
        gap = [float((rollout[i] - old_lps[i]).abs().sum()) for i in batch] if not rc.use_rollout_log_probs else []
        ref_lps = self._no_grad_log_probs(samples, batch, adapter=False, entropy=False)[0] if rc.use_kl_loss else {}

        self.model.train()
        sums = {"pg_loss": 0.0, "pg_clipfrac": 0.0, "ppo_kl": 0.0, "kl_loss": 0.0, "tokens": 0.0}
        grad_norms: List[float] = []
        rng = random.Random(self._rng.random() + iteration + 1000 * ranks.rank)
        for _ in range(rc.ppo_epochs):
            for mb in mini_batches(units, n_mini, rng):
                tokens = sum(len(samples[i].response_ids) for i in mb)
                total_tokens, total_samples = sum_floats(ranks, [tokens, len(mb)], self.device)
                if total_samples == 0:
                    continue  # empty on every rank: no step (AdamW would still move the weights)
                self.optimizer.zero_grad(set_to_none=True)
                for group in self._groups(samples, mb):
                    new_lps, _ = self._forward([samples[i] for i in group], grad=True)
                    loss = torch.zeros((), device=self.device)
                    for k, i in enumerate(group):
                        s, new = samples[i], new_lps[k]
                        w = sample_weight(rc.loss_agg_mode, len(s.response_ids), total_tokens, total_samples)
                        losses, clipped, approx_kl = policy_token_losses(
                            old_lps[i], new, s.advantage, rc.clip_ratio_low, rc.clip_ratio_high, rc.clip_ratio_c)
                        loss = loss + w * losses.sum()
                        if rc.use_kl_loss:
                            kl = kl_penalty(new, ref_lps[i], rc.kl_loss_type)
                            loss = loss + w * rc.kl_loss_coef * kl.sum()
                            sums["kl_loss"] += float(kl.sum())
                        sums["pg_loss"] += float(losses.sum())
                        sums["pg_clipfrac"] += float(clipped.float().sum())
                        sums["ppo_kl"] += float(approx_kl.sum())
                        sums["tokens"] += len(s.response_ids)
                    loss.backward()
                all_reduce_grads(ranks, self.params)
                if all(p.grad is None for p in self.params):
                    continue  # one rank, nothing in this mini-batch
                norm = float(torch.nn.utils.clip_grad_norm_(self.params, rc.grad_clip))
                if not math.isfinite(norm):
                    raise RuntimeError(f"non-finite gradient norm at iteration {iteration}")
                grad_norms.append(norm)
                self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

        # Token means over every rank.
        keys = ["pg_loss", "pg_clipfrac", "ppo_kl", "kl_loss", "tokens"]
        gap_sum, gap_n = sum(gap), sum(len(rollout[i]) for i in batch) if gap else 0
        totals = dict(zip(keys + ["gap", "gap_n", "n"], sum_floats(
            ranks, [sums[k] for k in keys] + [gap_sum, gap_n, len(batch)], self.device)))
        out = {k: totals[k] / max(totals["tokens"], 1.0) for k in keys if k != "tokens"}
        if not rc.use_kl_loss:
            out.pop("kl_loss")
        out.update(n_samples=int(totals["n"]), mini_batches=n_mini, grad_norm=sum(grad_norms) / max(len(grad_norms), 1))
        if totals["gap_n"]:
            out["rollout_logprob_gap"] = totals["gap"] / totals["gap_n"]
        ents = [e for e in gather(ranks, entropy) if e is not None]
        if ents:
            out["entropy"] = sum(ents) / len(ents)
        return out

    def state_dict(self) -> Dict[str, object]:
        return {"optimizer": self.optimizer.state_dict(), "rng": self._rng.getstate()}

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self._rng.setstate(state["rng"])
