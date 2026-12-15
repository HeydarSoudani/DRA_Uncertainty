"""The gold entities of a multi-member dataset (TRQA): per query, each
member's gold documents, read from the dataset's fact annotations
(``layout.annotations_path``: one fact per member, its ``entity`` and
``doc_ids``).  A member's documents are chunks of its page that state its
value; seeing any one of them finds the member (``Entity Recall@N``, and
the belief score's golds, ``uq/belief_model/score_gold.py``).
"""

import json
from pathlib import Path
from typing import Dict, Iterable, Optional, Set, Union

from indexing_corpus_dataset.shared.layout import DATASET_SPECS, annotations_path

#: ``{query_id: {entity: {doc_id}}}``.
Entities = Dict[str, Dict[str, Set[str]]]


def load_entities(dataset: str, data_path: Optional[Union[str, Path]], split: Optional[str]) -> Optional[Entities]:
    """The gold entities of *dataset* (*data_path* and *split* as the run's);
    None for a dataset whose queries are not multi-member, or without an
    annotations file (e.g. trqa_test's ecommerce)."""
    if DATASET_SPECS[dataset].query_shape != "multi_member":
        return None
    try:
        path = annotations_path(dataset, data_path, split=split)
    except ValueError:
        return None
    if not path.is_file():
        print(f"No annotations at {path}: Entity Recall@N is not scored")
        return None
    out: Entities = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            groups: Dict[str, Set[str]] = {}
            for fact in row.get("facts") or []:
                if fact.get("entity") and fact.get("doc_ids"):
                    groups.setdefault(fact["entity"], set()).update(fact["doc_ids"])
            if groups:
                out[row["id"]] = groups
    return out


def group_recall(found: Iterable[str], relevant: Set[str],
                 groups: Optional[Dict[str, Set[str]]] = None) -> Optional[float]:
    """The share of the gold groups with a document in *found*: a group is
    an entity of *groups* (its documents within *relevant*; an entity
    without one is left out), or, without *groups*, each document of
    *relevant* alone (the doc-level recall).  None without a gold group."""
    if groups is None:
        gold = [{d} for d in relevant]
    else:
        gold = [docs & relevant for docs in groups.values()]
        gold = [docs for docs in gold if docs]
    if not gold:
        return None
    found = set(found)
    return sum(1 for docs in gold if docs & found) / len(gold)
