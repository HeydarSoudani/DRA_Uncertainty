"""The gold of a query: its relevant documents (:func:`relevant_docs`) and,
on a multi-member dataset (TRQA), its gold entities: per query, each
member's gold documents, read from the dataset's fact annotations
(``layout.annotations_path``: one fact per member, its ``entity`` and
``doc_ids``).  A member's documents are chunks of its page that state its
value; seeing any one of them finds the member (``Entity Recall@N``, the
belief score's golds, ``uq/belief_model/score.py``); the belief init's
entity precision and recall compare their names (``uq/belief_model/init.py``),
each with its aliases (:func:`load_entity_aliases`: Wikipedia redirects and
Wikidata names, ``layout.entity_aliases_path``).
"""

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Union

from indexing_corpus_dataset.shared.layout import (
    DATASET_SPECS, ENTITY_ALIAS_SPLITS, annotations_path, entity_aliases_path,
)

#: ``{query_id: {entity: {doc_id}}}``.
Entities = Dict[str, Dict[str, Set[str]]]
#: ``{entity: [alias, ...]}``.
EntityAliases = Dict[str, List[str]]


def relevant_docs(qrels: Dict[str, Dict[str, Any]], query_id: str) -> Set[str]:
    """The relevant documents of *query_id* in *qrels* (``{query_id:
    {doc_id: grade}}``, already at the run's ``min_relevance_score``): a
    grade above 0."""
    return {d for d, grade in (qrels.get(query_id) or {}).items() if float(grade) > 0}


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


def load_entity_aliases(dataset: str, data_path: Optional[Union[str, Path]],
                        split: Optional[str]) -> Optional[EntityAliases]:
    """The aliases of the gold entities of *dataset* (*data_path* and
    *split* as the run's): the file of TRQA's Wikipedia subsets
    (``layout.entity_aliases_path``, ``trqa_test/build_entity_aliases.py``);
    None for another dataset or split (not ``layout.ENTITY_ALIAS_SPLITS``:
    e.g. the synthetic ecommerce ones), or before it is built."""
    if dataset not in ENTITY_ALIAS_SPLITS:
        return None
    splits = ENTITY_ALIAS_SPLITS[dataset]
    if splits is not None and split not in splits:
        return None
    path = entity_aliases_path(dataset, data_path)
    if not path.is_file():
        print(f"No entity aliases at {path}: entities match by name only "
              "(src/indexing_corpus_dataset/trqa_test/build_entity_aliases.py)")
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return {entity: list(v.get("aliases") or []) for entity, v in data.items()}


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
