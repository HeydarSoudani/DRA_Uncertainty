"""The belief score alone: does a belief model's score (the rule-based score
and s_T) rank the queries the way a graded gold built from the answer's
correctness and the gold documents does?

Reads one belief model's detail files (``uq/belief_model/{model}_{source}/``:
the step records and the final record's ``references``), the run's qrels and
the answer verdicts.  QA datasets only, as for the evidence uptake: the
qrels of a report dataset are pooled.

Definitions (per query; gold documents = the query's qrels at the run's
``min_relevance_score``):
    trajectory recall   the gold documents shown to the belief model over the
                        trajectory (the step records' ``docs``) / all gold
                        documents; the same documents the agent saw, so it
                        equals the query's Recall@N and does not depend on
                        the belief model
    last belief recall  the gold documents the belief model attached to a
                        belief (any document in the final record's
                        ``references``, the belief trace, which only grows:
                        any belief, any candidate, against or not, a
                        candidate removed later included; the agent-turn
                        references left out) / all gold documents; it
                        depends on this belief model
    g_traj              correct x trajectory recall
    g_last              correct x last belief recall
On a multi-member dataset (TRQA: ``EvalSetup.entities``) both recalls count
gold entities instead of documents: an entity is found when any of its
gold documents is (``retrieval.entities.group_recall``; a member's
documents are chunks of its page, one is enough), so the trajectory recall
equals the query's Entity Recall@N.
A wrong answer has g = 0, a correct one the share of the gold documents
(entities) found, so g is graded in [0, 1] as the score's WEP scale is.  Queries
measured: judged (no judge error), with gold documents and a final record,
and with the method's headline score; each score on those of them where it
has a value (its own n; a score's ``missing`` value is not filled in).

Rows (``belief`` group), per score and gold: ``{score} PRR@0.5 (g_last)`` and
``{score} PRR@0.5 (g_traj)``, the prediction rejection ratio (PRR@0.5) with g as the
answer's quality (``shared.measures.prr``: 1 for the ranking by g itself, 0
for a random one), with a bootstrap CI over queries.  With g = correct it
is the uncertainty group's PRR@0.5 on the same queries, so the two read side by
side.  No per-query
column, no LLM call.
"""

from typing import Any, Dict, List, Optional, Set

import numpy as np

from ...retrieval.entities import Entities, group_recall
from ...shared.context import UQ_RUN, EvalContext, EvalSetup
from ...shared.measures import bootstrap_ci, prr
from ...shared.result import GroupResult
from ..scores import score_value
from .metrics import GROUP, SCORE_GOLD_PRR

#: The two golds, in row order (the key of the query record and the row name).
GOLDS = ("g_last", "g_traj")


def _recall(found: Set[str], relevant: Set[str], groups: Optional[Dict[str, Set[str]]]) -> float:
    """:func:`group_recall` over the entities of *groups*, over the documents
    without them or when none of their documents is in *relevant*
    (*relevant* is never empty here)."""
    value = group_recall(found, relevant, groups) if groups else None
    return value if value is not None else group_recall(found, relevant)


def trajectory_recall(steps: List[Dict[str, Any]], relevant: Set[str],
                      groups: Optional[Dict[str, Set[str]]] = None) -> float:
    """The share of *relevant* (of the entities of *groups*) shown to the
    belief model in *steps*."""
    seen = {d["doc_id"] for s in steps for d in s.get("docs") or [] if d.get("doc_id")}
    return _recall(seen, relevant, groups)


def last_belief_recall(detail: Dict[str, Any], relevant: Set[str],
                       groups: Optional[Dict[str, Set[str]]] = None) -> Optional[float]:
    """The share of *relevant* (of the entities of *groups*) attached to a
    belief (the final record's ``references``, the belief trace; an
    agent-turn reference has no ``doc_id``); None when the final record has
    none."""
    refs = detail.get("references")
    if refs is None:
        return None
    cited = {r["doc_id"] for b in refs for r in b.get("references") or [] if r.get("doc_id")}
    return _recall(cited, relevant, groups)


def _prr(records: List[Dict[str, Any]], column: str, gold: str) -> float:
    """PRR@0.5 of the score *column* with *gold* as the quality."""
    return prr(np.array([r[gold] for r in records], dtype=float),
               np.array([r[column] for r in records], dtype=float))


def score_gold(finals: Dict[str, Optional[Dict[str, Any]]], details: Dict[str, Dict[str, Any]],
               steps_of: Dict[str, List[Dict[str, Any]]], qrels: Dict[str, Dict[str, Any]],
               accuracy_per_query: List[Dict[str, Any]], scores, headline,
               entities: Optional[Entities] = None) -> GroupResult:
    """The graded PRR@0.5 rows of a belief model run: *finals* (the summary
    final lines), *details* (the final records' detail fields) and
    *steps_of* by query id, *qrels* (``{query_id: {doc_id: grade}}``,
    already thresholded), the accuracy records (``correct``,
    ``judge_error``) and the method's *scores* and *headline*; empty when
    no query is measured."""
    records: List[Dict[str, Any]] = []
    for rec in accuracy_per_query:
        qid = rec["query_id"]
        final = finals.get(qid)
        relevant = {d for d, grade in (qrels.get(qid) or {}).items() if float(grade) > 0}
        if rec.get("judge_error") or not final or not relevant:
            continue
        if score_value(final, headline) is None:
            continue
        groups = (entities or {}).get(qid)
        last = last_belief_recall(details.get(qid) or {}, relevant, groups)
        if last is None:
            continue
        correct = int(bool(rec.get("correct")))
        row = {"g_last": correct * last, "g_traj": correct * trajectory_recall(steps_of.get(qid) or [], relevant, groups)}
        row.update({s.column: score_value(final, s) for s in scores})
        records.append(row)
    res = GroupResult()
    for s in scores:
        scored = [r for r in records if r[s.column] is not None]
        for gold in GOLDS:
            value = _prr(scored, s.column, gold)
            if np.isnan(value):
                continue
            low, high = bootstrap_ci(scored, lambda rs: _prr(rs, s.column, gold))
            res.add(GROUP, SCORE_GOLD_PRR.format(score=s.label, gold=gold), value, low, high, len(scored))
    return res


class ScoreGoldEvaluator:
    """:func:`score_gold` of each belief model run; QA datasets whose answers are scored."""

    name = "belief score vs gold"
    scope = UQ_RUN
    methods = ("belief_model",)
    provides = None

    def __init__(self, entities: Optional[Entities] = None) -> None:
        self.entities = entities

    @classmethod
    def from_setup(cls, setup: EvalSetup) -> Optional["ScoreGoldEvaluator"]:
        return cls(setup.entities) if setup.task == "qa" and setup.has_accuracy else None

    def evaluate(self, ctx: EvalContext) -> GroupResult:
        if not ctx.qrels or not ctx.accuracy or ctx.method is None or not ctx.method.scores:
            return GroupResult()
        return score_gold(ctx.finals, ctx.uq_final_details(), ctx.uq_steps(), ctx.qrels,
                          ctx.accuracy["per_query"], ctx.method.scores, ctx.method.headline(),
                          self.entities)
