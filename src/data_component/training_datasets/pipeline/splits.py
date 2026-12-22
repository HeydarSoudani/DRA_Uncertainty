"""The split of a training dataset: the ``split`` field of each row of the
dataset's queries file (``data_component/annotation/rows.py``).  Every query of every
dataset is split into ``train`` and ``val`` with the shares of the
``split`` config section.

    train   what a training pipeline trains on, in every phase (belief
            model training: its SFT samples and its RL episodes are both
            drawn from it)
    val     the hold-out of every training pipeline (validation of SFT and
            RL), never trained on

The split is made here, in the data creation, so every training pipeline
holds out the same queries.  A query keeps the split it has in the queries
file, so a build after the dataset has grown (``--limit``) moves no query.
The new queries are taken in the order of a hash of their id (not the
source order) and each goes to the split furthest below its share, so the
shares hold at every dataset size (95 / 5, 40 queries: 38 train, 2 val).  The
splits are views of the one queries file: ``dataset_loaders`` reads split
``train`` of a dataset as the rows with that ``split`` (and their qrels),
so dra_inference runs ``--subset train`` as on any dataset.

The shares and the per-split counts are recorded in the ``split`` section of
``stats.json``; a split with other shares than the recorded ones is refused,
unless they are asked for (``--val-percent``, *resplit*): then only the
queries one split has too many of move to the other (``rebalance``), so a
smaller ``val`` is part of the old one and holds no query trained on before.
The generated runs of the moved queries stay in the run folders of their old
split until ``scripts/move_resplit_runs.py`` moves them.  To split every
query again, remove the ``split`` section: the next build ignores the splits
in the queries file.
"""

import hashlib
from collections import Counter
from typing import Dict, List, Optional

from data_component.layout import TRAINING_SPLITS
from utils.io import iter_jsonl

from ..config import DatasetPaths, SplitConfig
from .stats import read_stats, write_stats


def _hash(qid: str) -> str:
    return hashlib.sha256(qid.encode("utf-8")).hexdigest()


def assign_splits(qids: List[str], shares: Dict[str, float], counts: Counter) -> Dict[str, str]:
    """The splits of the new queries *qids*, in the order of the hash of
    their id: each to the split furthest below its share (``shares`` times
    the queries so far, *counts* holding those already split;
    a tie goes to the first in ``TRAINING_SPLITS``).  Updates *counts*."""
    out = {}
    for qid in sorted(qids, key=_hash):
        n = sum(counts[name] for name in TRAINING_SPLITS) + 1
        name = max(TRAINING_SPLITS, key=lambda s: shares[s] * n - counts[s])
        counts[name] += 1
        out[qid] = name
    return out


def rebalance(split_of: Dict[str, str], shares: Dict[str, float]) -> List[str]:
    """Move queries of *split_of* (``{qid: split}``, changed in place) so
    ``val`` holds its share of them, rounded: the queries over it, the last
    in the order of the hash of their id, go to ``train`` (a larger ``val``
    takes the first of ``train``).  No other query moves.  Returns the
    queries moved."""
    target = int(shares["val"] * len(split_of) + 0.5)
    val, train = (sorted((q for q, s in split_of.items() if s == name), key=_hash) for name in ("val", "train"))
    moved = val[target:] if len(val) > target else train[:target - len(val)]
    for qid in moved:
        split_of[qid] = "train" if split_of[qid] == "val" else "val"
    return moved


def check_shares(paths: DatasetPaths, cfg: SplitConfig) -> None:
    """Refuse *cfg*'s shares when ``stats.json`` records other ones: other
    shares would mix two splits in one dataset.  Not called for a re-split
    (``split_rows`` moves the queries to the new shares)."""
    recorded = read_stats(paths.stats).get("split", {}).get("shares")
    if recorded is not None and recorded != cfg.shares():
        raise SystemExit(f"{paths.dataset} was split with the shares {recorded}, the config has {cfg.shares()}. "
                         f"Restore the shares, or give --val-percent to move queries between the splits "
                         f"(--val-percent {100 * cfg.val:g} for the config's shares, "
                         f"{100 * recorded['val']:g} to keep the recorded ones)")


def _previous(paths: DatasetPaths) -> Dict[str, Optional[str]]:
    """The split of each query in the dataset's queries file, when the
    ``split`` section of ``stats.json`` records the split (else none: a
    re-split)."""
    if "split" not in read_stats(paths.stats) or not paths.queries.exists():
        return {}
    return {str(row["id"]): row.get("split") for row in iter_jsonl(paths.queries)}


def split_rows(paths: DatasetPaths, cfg: SplitConfig, rows: List[dict], resplit: bool = False) -> List[dict]:
    """*rows* (every query of the dataset) with their ``split`` set, recorded
    in the ``split`` section of ``stats.json`` (the shares checked first,
    ``check_shares`` in ``relevance.build_relevance``).  *resplit*: when the
    recorded shares are other ones, the queries already split are moved to
    *cfg*'s first (``rebalance``)."""
    shares = cfg.shares()
    recorded = read_stats(paths.stats).get("split", {}).get("shares")
    previous = _previous(paths)
    split_of: Dict[str, str] = {}
    new: List[str] = []
    for row in rows:
        qid = str(row["id"])
        if previous.get(qid) in TRAINING_SPLITS:
            split_of[qid] = previous[qid]
        else:
            new.append(qid)
    if resplit and recorded is not None and recorded != shares:
        moved = Counter(split_of[qid] for qid in rebalance(split_of, shares))
        print(f"[split] re-split from the shares {recorded}: "
              + (", ".join(f"{n} queries moved to {name}" for name, n in moved.items()) or "no query moved"))
        if moved:
            print("[split]   their generated runs are still in the folders of the old split: move them with "
                  f"scripts/move_resplit_runs.py --dataset {paths.dataset}")
        if moved["val"]:
            print("[split]   WARNING val now holds queries that were in train: a model trained before this "
                  "re-split may have been trained on them")
    counts = Counter(split_of.values())
    split_of.update(assign_splits(new, shares, counts))
    rows = [{**row, "split": split_of[str(row["id"])]} for row in rows]

    by_source = {name: dict(sorted(Counter(r["source"] for r in rows if r["split"] == name).items()))
                 for name in TRAINING_SPLITS}
    write_stats(paths.stats, "split", {"shares": shares, "queries": {name: counts[name] for name in TRAINING_SPLITS},
                                       "by_source": by_source})
    print(f"[split] {len(rows)} queries split with the shares {shares} ({len(new)} new)")
    for name in TRAINING_SPLITS:
        detail = ", ".join(f"{s} {n}" for s, n in by_source[name].items())
        print(f"[split]   {name}: {counts[name]} queries ({counts[name] / max(1, len(rows)):.1%})"
              f"{f' ({detail})' if detail else ''}")
    return rows
