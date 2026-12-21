"""The SFT samples of a run: the prepared conversations as the student's tokens.

One sample is one conversation (``shared.prompt.tokenize_chat``: the labels
on the agent's turns).  A conversation longer than ``shared.max_seq_len``
tokens is left out (the length cap of trajectory SFT, in the student's
tokens, so here and not in stage samples_prepare).  ``sft.query_fraction``
keeps that share of each dataset's queries, train and val alike: the queries
of a smaller share are among those of a larger one and do not depend on the
learning rate (picked by a hash of the seed and the query id).
"""

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List

from training_component.common import batching

from ..samples_prepare.run import read_jsonl
from ..shared.config import TRAIN, VAL, RunPaths
from ..shared.prompt import tokenize_chat


@dataclass
class SampleSet:
    """The tokenized samples of one split and what was left out."""
    samples: List[Dict[str, Any]] = field(default_factory=list)
    prepared: int = 0
    too_long: int = 0
    by_dataset: Dict[str, int] = field(default_factory=dict)

    def counts(self) -> Dict[str, Any]:
        lengths = sorted(len(s["input_ids"]) for s in self.samples)
        replies = [batching.reply_tokens(s) for s in self.samples]
        return {
            "prepared": self.prepared, "too_long": self.too_long, "samples": len(self.samples),
            "by_dataset": dict(self.by_dataset),
            "tokens_mean": round(sum(lengths) / len(lengths)) if lengths else None,
            "tokens_p90": lengths[int(0.9 * (len(lengths) - 1))] if lengths else None,
            "tokens_max": lengths[-1] if lengths else None,
            "label_tokens_mean": round(sum(replies) / len(replies)) if replies else None,
        }


def pick_queries(rows: List[Dict[str, Any]], fraction: float, seed: int) -> List[Dict[str, Any]]:
    """*fraction* of the rows of each dataset (at least one), by a hash of (*seed*, qid)."""
    if fraction >= 1:
        return rows
    by_dataset: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        by_dataset.setdefault(row["dataset"], []).append(row)
    kept = set()
    for dataset, group in by_dataset.items():
        ordered = sorted(group, key=lambda r: hashlib.sha256(f"{seed}:{dataset}:{r['qid']}".encode()).hexdigest())
        kept |= {(dataset, r["qid"]) for r in ordered[:max(1, math.ceil(fraction * len(ordered)))]}
    return [r for r in rows if (r["dataset"], r["qid"]) in kept]


def load_split(processor, paths: RunPaths, split: str, max_length: int, fraction: float, seed: int) -> SampleSet:
    rows = pick_queries(read_jsonl(paths.sft_samples(split)), fraction, seed)
    out = SampleSet(prepared=len(rows))
    for row in rows:
        sample = tokenize_chat(processor, row["messages"])
        if len(sample["input_ids"]) > max_length:
            out.too_long += 1
            continue
        sample.update(dataset=row["dataset"], qid=row["qid"])
        out.samples.append(sample)
        out.by_dataset[row["dataset"]] = out.by_dataset.get(row["dataset"], 0) + 1
    return out


def load_sample_sets(processor, paths: RunPaths, max_length: int, fraction: float, seed: int) -> Dict[str, SampleSet]:
    return {split: load_split(processor, paths, split, max_length, fraction, seed) for split in (TRAIN, VAL)}
