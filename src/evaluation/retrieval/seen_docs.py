"""Retrieval quality of the documents the agent *saw*.

Per query with a relevant document: the distinct documents shown to the
agent over the run (``utils.run_files.retrieval``, seen level; the surfaced
and cited levels are saved only), N of them, against the relevant
documents of the qrels (at the run's ``min_relevance_score``).

Rows (``retrieval`` group), means over those queries:
    Recall@N        relevant seen / relevant
    Precision@N     relevant seen / N (0 when nothing was seen)
    N (docs seen)   N
    Entity Recall@N multi-member datasets (TRQA) only: gold entities with
                    any of their relevant documents seen / gold entities
                    (``entities.load_entities``; a member's documents are
                    chunks of its page, one of them is enough), over the
                    queries with gold entities

Per query: ``n_seen``, ``recall_at_n``, ``precision_at_n`` and, on a
multi-member dataset, ``entity_recall_at_n``.  No LLM call.
"""

from typing import Any, Dict, Optional

from utils.run_files.retrieval import doc_ids, seen_iterations

from ..shared.context import GENERATION, EvalContext, EvalSetup
from ..shared.measures import mean
from ..shared.result import GroupResult
from .entities import Entities, group_recall, relevant_docs
from .metrics import ENTITY_RECALL, GROUP, N_SEEN, PRECISION, RECALL


def seen_doc_scores(results: Dict[str, Dict[str, Any]], qrels: Dict[str, Dict[str, Any]],
                    entities: Optional[Entities] = None) -> GroupResult:
    """The rows and per-query values of the module docstring (the entity
    row with *entities* only), over the queries with a relevant document
    (every query of most datasets; ``DatasetSpec.qrels_required``); empty
    when none has one (bamboogle: no qrels)."""
    out: Dict[str, Dict[str, Any]] = {}
    for qid, result in results.items():
        relevant = relevant_docs(qrels, qid)
        if not relevant:
            continue
        seen = set(doc_ids(seen_iterations(result)))
        hits = len(seen & relevant)
        out[qid] = {
            "n_seen": len(seen),
            "recall_at_n": hits / len(relevant),
            "precision_at_n": hits / len(seen) if seen else 0.0,
        }
        if entities is not None and qid in entities:
            value = group_recall(seen, relevant, entities[qid])
            if value is not None:
                out[qid]["entity_recall_at_n"] = value
    if not out:
        return GroupResult()
    res = GroupResult(per_query=out)
    for metric, key in ((RECALL, "recall_at_n"), (PRECISION, "precision_at_n"), (N_SEEN, "n_seen")):
        res.add(GROUP, metric, mean([r[key] for r in out.values()]), n=len(out))
    entity_values = [r["entity_recall_at_n"] for r in out.values() if "entity_recall_at_n" in r]
    if entity_values:
        res.add(GROUP, ENTITY_RECALL, mean(entity_values), n=len(entity_values))
    return res


class SeenDocEvaluator:
    """:func:`seen_doc_scores` of a run; every dataset (the entity row with
    the setup's ``entities``)."""

    name = "retrieval"
    scope = GENERATION
    provides = None

    def __init__(self, entities: Optional[Entities] = None) -> None:
        self.entities = entities

    @classmethod
    def from_setup(cls, setup: EvalSetup) -> Optional["SeenDocEvaluator"]:
        return cls(setup.entities)

    def evaluate(self, ctx: EvalContext) -> GroupResult:
        return seen_doc_scores(ctx.results, ctx.qrels, self.entities)
