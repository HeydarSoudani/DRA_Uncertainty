"""Stage sft's calibration check on the val score samples: before training
and after every epoch, the student's distribution q over the words of the
scale where the teacher's final-score reply writes its word, read as stage
rl reads it (``shared.labels``: the prompt and the reply's tokens before
the word, then each word's tokens; their softmax).  It is logged, not used
to pick the best epoch (that is the validation loss).

Per sample (``train_log/val_scores.jsonl``, ``score_rows``): epoch,
dataset, qid, agent, y, q, the probability of the words together
(``mass``), the mean probability ``p`` = sum_k q_k p_k, the expected Brier
score sum_k q_k (p_k - y)^2 (stage rl's label loss), the most probable word
and the teacher's word.  Per epoch (``score_metrics``): ``p`` against y
(``calibration_metrics``: Brier, AUROC per dataset, their mean, pooled),
the mean expected Brier score, and how often the most probable word is the
teacher's.
"""

from typing import Any, Dict, List, Tuple

import torch

from utils.progress import StepBar

from ..shared.calibration import calibration_metrics
from ..shared.chain import SCORE, CallRecord
from ..shared.labels import LabelRows, label_rows
from ..shared.reward import label_scale, mean
from training_component.common import batching

#: Digits of the logged probabilities.
DIGITS = 5
#: A progress line each time this share of the forward passes is done (off a terminal).
REPORT_EVERY = 0.25


def score_labels(tokenizer, samples: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], LabelRows]]:
    """The val score samples (tokenized with their ``completion`` and ``y``)
    whose teacher reply writes a word, each with its rows (``label_rows``)."""
    out = []
    for s in samples:
        n_prompt = len(s["input_ids"]) - batching.reply_tokens(s)
        # The reply's tokens without the end of turn (the sampled reply's, as stage rl sees it).
        call = CallRecord(SCORE, None, 1, [], s["completion"], prompt_ids=list(s["input_ids"][:n_prompt]),
                          response_ids=list(s["input_ids"][n_prompt:-1]))
        rows = label_rows(tokenizer, call, bool(s["y"]))
        if rows is not None:
            out.append((s, rows))
    return out


@torch.no_grad()
def word_distributions(model, labels: List[LabelRows], budget: int, pad_id: int,
                       desc: str = "[sft] score check") -> List[Tuple[List[float], float]]:
    """Per label: q over the words (``label_scale``'s order) and the
    probability of the words together, the rows in padded micro-batches of
    at most *budget* tokens."""
    if not labels:
        return []
    rows = [{"input_ids": lab.prompt_ids + ending, "labels": [batching.IGNORE] * len(lab.prompt_ids) + ending}
            for lab in labels for ending in lab.endings]
    groups = batching.micro_batches([len(r["input_ids"]) for r in rows], range(len(rows)), budget, packing=False)
    device = next(model.parameters()).device
    log_probs = torch.zeros(len(rows))
    model.eval()
    try:
        with StepBar(len(groups), desc, unit="batch", report_every=REPORT_EVERY) as bar:
            for group in groups:
                batch = batching.to_device(batching.collate([rows[i] for i in group], False, pad_id), device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    sums = batching.loss_sums(model, batch)
                log_probs[group] = -sums.float().cpu()
                bar.update()
    finally:
        model.train()
    log_probs = log_probs.view(len(labels), -1)
    q = torch.softmax(log_probs, dim=-1)
    mass = torch.exp(torch.logsumexp(log_probs, dim=-1))
    return [(q[k].tolist(), float(mass[k])) for k in range(len(labels))]


def score_rows(epoch: int, pairs: List[Tuple[Dict[str, Any], LabelRows]],
               distributions: List[Tuple[List[float], float]]) -> List[Dict[str, Any]]:
    """The rows of ``val_scores.jsonl`` of *epoch* (0: before training)."""
    words, probabilities = label_scale()
    rows = []
    for (s, lab), (q, mass) in zip(pairs, distributions):
        rows.append({
            "epoch": epoch, "dataset": s["dataset"], "qid": s["qid"], "agent_model": s.get("agent_model"),
            "y": float(lab.y), "q": [round(x, DIGITS) for x in q], "mass": round(mass, DIGITS),
            "p": round(sum(qk * p for qk, p in zip(q, probabilities)), DIGITS),
            "expected_brier": round(sum(qk * (p - lab.y) ** 2 for qk, p in zip(q, probabilities)), DIGITS),
            "top_word": words[max(range(len(q)), key=q.__getitem__)], "teacher_word": s.get("wep"),
        })
    return rows


def score_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """An epoch's summary of its rows (see the module docstring)."""
    out = {"n": len(rows), **calibration_metrics(rows, "p"),
           "expected_brier": mean(r["expected_brier"] for r in rows),
           "teacher_word_agreement": mean(float(r["top_word"] == r["teacher_word"]) for r in rows
                                          if r["teacher_word"] is not None)}
    out.pop("n_scored", None)
    return out


def check(model, pairs: List[Tuple[Dict[str, Any], LabelRows]], epoch: int, budget: int, pad_id: int,
          desc: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """The rows and summary of one check (*epoch* 0: before training)."""
    rows = score_rows(epoch, pairs, word_distributions(model, [lab for _, lab in pairs], budget, pad_id, desc))
    return rows, score_metrics(rows)
