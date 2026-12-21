"""The batches of stage sft: optimizer steps, forward passes and the loss.

An optimizer step takes ``sft.global_batch_size`` samples (the order is
the run's seed and the epoch's).  Its samples are split into micro-batches,
one forward and backward pass each, of at most
``sft.max_tokens_per_micro_batch`` tokens: longest first, each added to the
current micro-batch while it fits (a sample longer than the budget goes
alone).  The loss of a step is the cross entropy summed over the reply
tokens of all its samples, divided by their number (token mean): the same
gradient whatever the micro-batches.

Two ways of putting a micro-batch through the model, with the same loss
(padded is the default: the faster on Qwen3.5 here, see the YAML):

* packed (``sft.packing``): the samples are flattened into one row; the
  position ids restart at every sample, so the full-attention layers attend
  within a sample only (transformers builds the block mask from the
  position ids), and the sequence boundaries (``cu_seq_lens_q``) stop the
  Gated DeltaNet state at every sample's end (FLA's kernel).  The short
  causal convolution before it gets no boundaries from transformers (the
  ``causal_conv1d`` kernel and the torch fallback alike), so
  :func:`enable_packing` runs it once per sample;
* padded: one row per sample, right-padded, without an attention mask: a
  causal model's padding comes after every real token, so no real token
  sees it (the attention, the convolution and the DeltaNet state run
  forward only) and the loss is the same as with the mask; without one the
  full-attention layers take sdpa's causal flash kernel (a padding mask
  rules it out).

:func:`check_packing` compares the two on a few samples at the start of a
run and stops on a difference beyond bf16 noise.
"""

import random
import sys
from typing import Dict, List, Sequence

import torch

#: Ignored label (the prompt and the padding).
IGNORE = -100
#: The largest difference of a sample's mean loss (nats) between the packed and padded ways
#: that is bf16 noise; a leak between packed samples changes it by far more.
PACKING_TOLERANCE = 0.02
#: Positions the LM head runs on at a time (:func:`token_log_probs`; vocabulary ~250k).
LOGIT_CHUNK = 2048


def step_batches(n: int, batch_size: int, seed: int, epoch: int) -> List[List[int]]:
    """The sample indices of each optimizer step of *epoch*: 0..n-1 shuffled
    with (*seed*, *epoch*), cut into steps of *batch_size* (the last one may be smaller)."""
    order = list(range(n))
    random.Random(seed * 1_000_003 + epoch).shuffle(order)
    return [order[i:i + batch_size] for i in range(0, n, batch_size)]


def micro_batches(lengths: Sequence[int], indices: Sequence[int], budget: int, packing: bool) -> List[List[int]]:
    """*indices* (of samples with *lengths*) split into micro-batches of at
    most *budget* tokens: packed, the sum of the lengths; padded, the rows
    times the longest.  Longest first, so a padded micro-batch holds samples
    of similar length."""
    groups: List[List[int]] = []
    current: List[int] = []
    for i in sorted(indices, key=lambda i: -lengths[i]):
        if current:
            size = (sum(lengths[j] for j in current) + lengths[i]) if packing \
                else (len(current) + 1) * lengths[current[0]]
            if size > budget:
                groups.append(current)
                current = []
        current.append(i)
    if current:
        groups.append(current)
    return groups


def collate(samples: Sequence[Dict[str, List[int]]], packing: bool, pad_id: int) -> Dict[str, torch.Tensor]:
    """The model inputs of one micro-batch (see the module docstring)."""
    if packing:
        ids = [t for s in samples for t in s["input_ids"]]
        labels = [t for s in samples for t in s["labels"]]
        positions = [p for s in samples for p in range(len(s["input_ids"]))]
        bounds = [0]
        for s in samples:
            bounds.append(bounds[-1] + len(s["input_ids"]))
        longest = max(len(s["input_ids"]) for s in samples)
        return {
            "input_ids": torch.tensor([ids]),
            "labels": torch.tensor([labels]),
            "position_ids": torch.tensor([positions]),
            "cu_seq_lens_q": torch.tensor(bounds, dtype=torch.long),
            "cu_seq_lens_k": torch.tensor(bounds, dtype=torch.long),
            "max_length_q": longest,
            "max_length_k": longest,
        }
    n = max(len(s["input_ids"]) for s in samples)
    ids = torch.full((len(samples), n), pad_id, dtype=torch.long)
    labels = torch.full((len(samples), n), IGNORE, dtype=torch.long)
    for i, s in enumerate(samples):
        L = len(s["input_ids"])
        ids[i, :L] = torch.tensor(s["input_ids"])
        labels[i, :L] = torch.tensor(s["labels"])
    return {"input_ids": ids, "labels": labels}


def to_device(batch: Dict[str, object], device: torch.device) -> Dict[str, object]:
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def token_log_probs(lm_head, hidden: torch.Tensor, targets: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """The log-prob of each target token (1-D *targets*) from its hidden
    state (*hidden*: one row per target) under ``lm_head(hidden) /
    temperature``.  The LM head runs on :data:`LOGIT_CHUNK` positions at a
    time and, with gradients, each chunk is recomputed in the backward pass
    (activation checkpointing), so the fp32 logits of one chunk are held at
    a time instead of those of every reply token (thousands of tokens of a
    long conversation x a ~250k vocabulary: gigabytes)."""
    from torch.utils.checkpoint import checkpoint

    def piece(h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        z = lm_head(h).float()
        if temperature != 1.0:
            z = z / temperature
        return z.gather(-1, y.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(z, dim=-1)

    out = []
    for h, y in zip(hidden.split(LOGIT_CHUNK), targets.split(LOGIT_CHUNK)):
        grads = torch.is_grad_enabled() and (h.requires_grad or any(p.requires_grad for p in lm_head.parameters()))
        out.append(checkpoint(piece, h, y, use_reentrant=False) if grads else piece(h, y))
    return torch.cat(out) if out else hidden.new_zeros(0, dtype=torch.float)


def _reply_token_losses(model, batch: Dict[str, object]):
    """The cross entropy of every reply token of *batch*, with its row and
    position: the LM head runs on the last hidden state at the reply
    positions of each row only (position t predicts token t + 1), so a
    micro-batch of many short rows does not compute every row's logits at
    every row's reply positions, and in chunks (:func:`token_log_probs`)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    targets = batch["labels"][:, 1:]
    keep = targets.ne(IGNORE)
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    hidden = base.model(**inputs, use_cache=False).last_hidden_state[:, :-1]
    loss = -token_log_probs(base.lm_head, hidden[keep], targets[keep])
    rows, positions = keep.nonzero(as_tuple=True)
    return loss, rows, positions


def loss_sums(model, batch: Dict[str, object]) -> torch.Tensor:
    """The cross entropy summed over the reply tokens of each row of *batch* (one value per row)."""
    loss, rows, _ = _reply_token_losses(model, batch)
    return torch.zeros(batch["input_ids"].shape[0], device=loss.device).index_add_(0, rows, loss)


def sample_loss_sums(model, batch: Dict[str, object], packing: bool) -> torch.Tensor:
    """The reply loss summed per sample of a micro-batch from :func:`collate`, in its order."""
    return packed_sample_losses(model, batch) if packing else loss_sums(model, batch)


def reply_tokens(sample: Dict[str, List[int]]) -> int:
    return sum(t != IGNORE for t in sample["labels"])


def enable_packing(model) -> List[str]:
    """Runs the short causal convolution of every Gated DeltaNet layer of
    *model* once per packed sample (transformers' torch fallback ignores
    the boundaries); the modules patched are returned."""
    patched = []
    for module in model.modules():
        mod = sys.modules.get(type(module).__module__)
        fn = getattr(mod, "causal_conv1d_fn", None)
        if fn is None or getattr(fn, "_per_sample", False):
            continue

        def per_sample(hidden_states, weight, bias=None, activation=None, _inner=fn, **kwargs):
            bounds = kwargs.get("cu_seq_lens_q")
            if bounds is None or hidden_states.shape[0] != 1:
                return _inner(hidden_states, weight, bias, activation, **kwargs)
            b = bounds.tolist()
            return torch.cat([_inner(hidden_states[:, :, s:e], weight, bias, activation)
                              for s, e in zip(b[:-1], b[1:])], dim=-1)

        per_sample._per_sample = True
        mod.causal_conv1d_fn = per_sample
        patched.append(mod.__name__)
    return patched


def packed_sample_losses(model, batch: Dict[str, object]) -> torch.Tensor:
    """The reply loss summed per sample of one packed row (*batch* from
    :func:`collate` with packing): token t + 1 belongs to the sample whose
    bounds hold it."""
    loss, _, positions = _reply_token_losses(model, batch)
    bounds = batch["cu_seq_lens_q"]
    owner = torch.bucketize(positions + 1, bounds[1:], right=True)
    return torch.zeros(len(bounds) - 1, device=loss.device).index_add_(0, owner, loss)


@torch.no_grad()
def check_packing(model, samples: Sequence[Dict[str, List[int]]], pad_id: int, budget: int) -> float:
    """The largest difference of a sample's mean reply loss between the
    packed way and one row per sample, on the shortest *samples* packed into
    one micro-batch of at most *budget* tokens (0.0: fewer than two fit)."""
    chosen, total = [], 0
    for s in sorted(samples, key=lambda s: len(s["input_ids"])):
        if chosen and total + len(s["input_ids"]) > budget:
            break
        chosen.append(s)
        total += len(s["input_ids"])
    if len(chosen) < 2:
        return 0.0
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            packed = packed_sample_losses(model, to_device(collate(chosen, True, pad_id), device))
            single = torch.cat([loss_sums(model, to_device(collate([s], False, pad_id), device)) for s in chosen])
    finally:
        model.train(was_training)
    counts = torch.tensor([reply_tokens(s) for s in chosen], device=device, dtype=torch.float)
    return float(((packed - single) / counts).abs().max())
