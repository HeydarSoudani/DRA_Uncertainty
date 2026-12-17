"""Update of the student belief model: a LoRA on the start model, one
replica per GPU.  Two losses in one optimizer step, both the gradient of
the chains' mean expected reward (``shared.reward``):

- **Policy gradient** on the sampled text (the init and update calls and
  the final-score reply up to its word; ``rl.train_belief_text``): the PPO
  clipped objective of Agent-BRACE's BeliefStateLMTrainer (no value
  function, no KL to a reference) with the advantages of the
  caller (``rl.loop``: a chain's reward minus its group's mean, not divided
  by the group's standard deviation), summed over a call's tokens (no
  length normalization, as Dr. GRPO, arXiv 2503.20783).
- **Label loss** on the final score's word: the expected Brier score
  sum_k q_k (p_k - y)^2 of the distribution q over the words of the scale
  (``shared.labels``; ConfTuner's tokenized Brier score, arXiv 2508.18847),
  exact, no word sampled.  q is the softmax over the words' rows, which
  may fall in several forward passes: the loss's derivative by each row's
  log-probability is taken first, without gradient, then each row is
  backpropagated with it.

Both are divided by the mini-batch's chains over every GPU; the label
loss's gradient is weighed by ``rl.label_loss_coef``.  The two gradients'
norms are reported apart (``pg_grad_norm``, ``label_grad_norm``, before the
weight and the clip): the policy gradient sums over every sampled token of
a chain, the label loss is one term per chain.

- A fresh LoRA (``rl.lora_r`` / ``rl.lora_alpha`` on
  ``sft.lora_target_modules``, no dropout) on the start model in bf16; the
  LoRA weights and AdamW in fp32, bf16 autocast (as stage sft).  A
  vision-language student (Qwen3.5) keeps its vision encoder frozen and unused.
- Forward passes take several samples at once: right-padded rows of
  similar length (no attention mask), at most ``rl.max_tokens_per_micro_batch`` tokens (rows x
  the longest), the LM head on the reply tokens only (``sft.batching``).
- ``log pi_old``: recomputed before the first optimizer step (veRL), so the
  first ratio is 1, or vLLM's (``rl.use_rollout_log_probs``: one forward
  pass less; the engine returns the sampling distribution's log-probs,
  ``rl.rollout``); the gap between the two is reported
  (``rollout_logprob_gap``).  The sampled
  text's log-probs are those of the logits divided by the sampling
  temperature; the words' are the model's own (temperature 1).
- ``ppo_epochs`` passes over the batch in mini-batches of about
  ``ppo_mini_batch_chains`` chains over every GPU (all the calls of a chain
  in one mini-batch): every rank takes the same number of optimizer steps,
  each the gradient of the whole mini-batch (the LoRA gradients are summed
  over the ranks), clipped to ``grad_clip``.  The replicas stay identical.
- ``merged_weights`` gives vLLM the start weights plus the LoRA's (W + BA)
  in bf16, by checkpoint name; the vision encoder is not sent.
"""

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch

from ..sft import batching
from ..shared.config import TrainingConfig
from ..shared.reward import label_scale
from ..shared.student import load_adapter, load_student, save_adapter, set_gradient_checkpointing, text_tokenizer
from .dist import Ranks, all_reduce_grads, sum_floats
from ..shared.labels import LabelRows
from .ppo import policy_token_losses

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


@dataclass
class Unit:
    """One chain: the indices of its trained calls and its final score's rows."""
    samples: List[int] = field(default_factory=list)
    label: Optional[LabelRows] = None


def mini_batches(units: List[Unit], count: int, rng: random.Random) -> List[List[Unit]]:
    """*units* (the chains) shuffled and dealt into *count* mini-batches (some may be empty)."""
    order = list(units)
    rng.shuffle(order)
    out: List[List[Unit]] = [[] for _ in range(count)]
    for k, unit in enumerate(order):
        out[k % count].append(unit)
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
        self._pad_id: Optional[int] = None
        self.tokenizer = None
        self._label_p = torch.tensor(label_scale()[1], dtype=torch.float32, device=device)

    def set_tokenizer(self, processor) -> None:
        """The student's text tokenizer (``shared.labels.label_rows``) and its padding token."""
        tok = text_tokenizer(processor)
        self.tokenizer = tok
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

    def _forward(self, samples: Sequence[Sample], grad: bool, entropy: bool = False,
                 temperature: Optional[float] = None):
        """Per sample: the log-probs of its reply tokens (and their entropies), of the logits
        divided by *temperature* (None: the sampling temperature)."""
        rows = [{"input_ids": s.prompt_ids + s.response_ids,
                 "labels": [batching.IGNORE] * len(s.prompt_ids) + s.response_ids} for s in samples]
        batch = batching.to_device(batching.collate(rows, False, self._pad_id), self.device)
        base = self.model.get_base_model()
        targets = batch["labels"][:, 1:]
        keep = targets.ne(batching.IGNORE)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx, torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            hidden = base.model(input_ids=batch["input_ids"], use_cache=False).last_hidden_state[:, :-1]
            lps, ents = _chunked_log_probs(base.lm_head, hidden[keep], targets[keep],
                                           self.rc.temperature if temperature is None else temperature, entropy)
        counts = keep.sum(1).tolist()
        return list(lps.split(counts)), (list(ents.split(counts)) if entropy else None)

    def _groups(self, samples: Sequence[Sample], indices: Sequence[int]) -> List[List[int]]:
        return batching.micro_batches([len(s) for s in samples], indices, self.budget, packing=False)

    @torch.no_grad()
    def _no_grad_log_probs(self, samples: List[Sample], batch: List[int], entropy: bool = False):
        """Per sample of *batch* its reply tokens' log-probs; the sum of their entropies and their number."""
        out: Dict[int, torch.Tensor] = {}
        ent_sum, ent_n = 0.0, 0
        self.model.eval()
        for group in self._groups(samples, batch):
            lps, ents = self._forward([samples[i] for i in group], grad=False, entropy=entropy)
            for k, i in enumerate(group):
                out[i] = lps[k].detach()
                if entropy:
                    ent_sum += float(ents[k].sum())
                    ent_n += ents[k].numel()
        return out, (ent_sum, ent_n)

    def _take_grads(self) -> Tuple[List[Optional[torch.Tensor]], float]:
        """The LoRA gradients accumulated since the last call, summed over the
        ranks, and their norm; the parameters are left without gradient."""
        all_reduce_grads(self.ranks, self.params)
        grads = [p.grad for p in self.params]
        for p in self.params:
            p.grad = None
        return grads, math.sqrt(sum(float(g.float().square().sum()) for g in grads if g is not None))

    # -- the final score's word --

    def _label_passes(self, labels: Sequence[LabelRows]) -> Tuple[List[Sample], List[List[int]]]:
        """The rows of *labels* (per label, one per word, in order) and their forward passes."""
        rows = [Sample(lab.prompt_ids, ending, [], 0.0) for lab in labels for ending in lab.endings]
        return rows, self._groups(rows, range(len(rows)))

    @torch.no_grad()
    def _label_log_probs(self, labels: Sequence[LabelRows]) -> torch.Tensor:
        """Per label, the log-probability of each word's ending (labels x words), without gradient."""
        rows, passes = self._label_passes(labels)
        out = torch.zeros(len(rows), device=self.device)
        for group in passes:
            lps, _ = self._forward([rows[i] for i in group], grad=False, temperature=1.0)
            for k, i in enumerate(group):
                out[i] = lps[k].sum()
        return out.view(len(labels), -1)

    def label_distributions(self, labels: Sequence[LabelRows]) -> List[Tuple[List[float], float]]:
        """Per label: the student's distribution over the words (``reward.label_scale``'s order)
        and the probability it gives the words together (the rest: any other continuation)."""
        if not labels:
            return []
        self.model.eval()
        log_probs = self._label_log_probs(labels)
        q = torch.softmax(log_probs, dim=-1)
        mass = torch.exp(torch.logsumexp(log_probs, dim=-1))
        return [(q[k].tolist(), float(mass[k])) for k in range(len(labels))]

    def _label_backward(self, labels: Sequence[LabelRows], scale: float) -> float:
        """Backpropagates *scale* x the sum of the labels' expected Brier scores
        (see the module docstring); returns that sum."""
        if not labels:
            return 0.0
        log_probs = self._label_log_probs(labels)
        q = torch.softmax(log_probs, dim=-1)
        y = torch.tensor([lab.y for lab in labels], device=self.device).unsqueeze(1)
        cost = (self._label_p.unsqueeze(0) - y).square()
        loss = (q * cost).sum(-1, keepdim=True)
        coef = (q * (cost - loss)).flatten()  # d loss / d log-prob of each row
        rows, passes = self._label_passes(labels)
        for group in passes:
            lps, _ = self._forward([rows[i] for i in group], grad=True, temperature=1.0)
            surrogate = torch.zeros((), device=self.device)
            for k, i in enumerate(group):
                surrogate = surrogate + coef[i] * lps[k].sum()
            (scale * surrogate).backward()
        return float(loss.sum())

    # -- update --

    def update(self, samples: List[Sample], units: List[Unit], iteration: int) -> Dict[str, float]:
        """One update on this rank's chains (*units*: each chain's trained
        calls in *samples* and its final score's rows); collective: every
        rank calls it, with or without chains.  Samples without a reply or
        with a zero advantage carry no gradient and are skipped."""
        rc, ranks = self.rc, self.ranks
        trained = {i for i, s in enumerate(samples) if s.response_ids and s.advantage != 0.0}
        units = [Unit([i for i in u.samples if i in trained], u.label) for u in units]
        units = [u for u in units if u.samples or u.label is not None]
        batch = [i for u in units for i in u.samples]
        total_chains = int(sum_floats(ranks, [len(units)], self.device)[0])
        if total_chains == 0:
            return {"n_samples": 0, "optimizer_steps": 0}
        n_mini = math.ceil(total_chains / rc.ppo_mini_batch_chains)

        rollout = {i: torch.tensor(samples[i].rollout_log_probs, device=self.device) for i in batch}
        if rc.use_rollout_log_probs:
            old_lps, (ent_sum, ent_n) = rollout, (0.0, 0)
        else:
            old_lps, (ent_sum, ent_n) = self._no_grad_log_probs(samples, batch, entropy=True)
        gap = [float((rollout[i] - old_lps[i]).abs().sum()) for i in batch] if not rc.use_rollout_log_probs else []

        self.model.train()
        sums = {"pg_loss": 0.0, "pg_clipfrac": 0.0, "ppo_kl": 0.0, "tokens": 0.0, "label_loss": 0.0, "labels": 0.0}
        grad_norms: List[float] = []
        pg_norms: List[float] = []
        label_norms: List[float] = []
        rng = random.Random(self._rng.random() + iteration + 1000 * ranks.rank)
        for _ in range(rc.ppo_epochs):
            for mb in mini_batches(units, n_mini, rng):
                chains = sum_floats(ranks, [len(mb)], self.device)[0]
                if chains == 0:
                    continue  # empty on every rank: no step (AdamW would still move the weights)
                self.optimizer.zero_grad(set_to_none=True)
                for group in self._groups(samples, [i for u in mb for i in u.samples]):
                    new_lps, _ = self._forward([samples[i] for i in group], grad=True)
                    loss = torch.zeros((), device=self.device)
                    for k, i in enumerate(group):
                        s, new = samples[i], new_lps[k]
                        losses, clipped, approx_kl = policy_token_losses(
                            old_lps[i], new, s.advantage, rc.clip_ratio_low, rc.clip_ratio_high, rc.clip_ratio_c)
                        loss = loss + losses.sum() / chains
                        sums["pg_loss"] += float(losses.sum())
                        sums["pg_clipfrac"] += float(clipped.float().sum())
                        sums["ppo_kl"] += float(approx_kl.sum())
                        sums["tokens"] += len(s.response_ids)
                    loss.backward()
                pg_grads, pg_norm = self._take_grads()
                labels = [u.label for u in mb if u.label is not None]
                sums["label_loss"] += self._label_backward(labels, 1.0 / chains)
                sums["labels"] += len(labels)
                label_grads, label_norm = self._take_grads()
                for p, g, h in zip(self.params, pg_grads, label_grads):
                    if h is not None:
                        h = rc.label_loss_coef * h
                    p.grad = h if g is None else g if h is None else g + h
                if all(p.grad is None for p in self.params):
                    continue  # one rank, nothing in this mini-batch
                norm = float(torch.nn.utils.clip_grad_norm_(self.params, rc.grad_clip))
                if not math.isfinite(norm):
                    raise RuntimeError(f"non-finite gradient norm at iteration {iteration}")
                grad_norms.append(norm)
                pg_norms.append(pg_norm)
                label_norms.append(label_norm)
                self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

        # Means over every rank: per token (the policy loss), per final score (the label loss).
        keys = ["pg_loss", "pg_clipfrac", "ppo_kl"]
        gap_sum, gap_n = sum(gap), sum(len(rollout[i]) for i in batch) if gap else 0
        names = keys + ["tokens", "label_loss", "labels", "gap", "gap_n", "n", "ent", "ent_n"]
        totals = dict(zip(names, sum_floats(
            ranks, [sums[k] for k in names[:-5]] + [gap_sum, gap_n, len(batch), ent_sum, ent_n], self.device)))
        out = {k: totals[k] / max(totals["tokens"], 1.0) for k in keys}
        steps = max(len(grad_norms), 1)
        out.update(n_samples=int(totals["n"]), n_labels=int(totals["labels"] / rc.ppo_epochs), mini_batches=n_mini,
                   optimizer_steps=len(grad_norms), grad_norm=sum(grad_norms) / steps,
                   pg_grad_norm=sum(pg_norms) / steps, label_grad_norm=sum(label_norms) / steps)
        if totals["labels"]:
            out["label_loss"] = totals["label_loss"] / totals["labels"]
        if totals["gap_n"]:
            out["rollout_logprob_gap"] = totals["gap"] / totals["gap_n"]
        if totals["ent_n"]:
            out["entropy"] = totals["ent"] / totals["ent_n"]
        return out

    def state_dict(self) -> Dict[str, object]:
        return {"optimizer": self.optimizer.state_dict(), "rng": self._rng.getstate()}

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self._rng.setstate(state["rng"])
