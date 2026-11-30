"""A uq run's confidence against the correctness of the agent's answer: does
it rank correct answers above wrong ones, and is it calibrated?

QA datasets, once per uq run.  Per query: y is the correctness of the final
answer (the accuracy verdicts, ``eval/generation/accuracy.jsonl``; a judge
error leaves the query out); the scores are those the run's method declares
(``UQMethod.scores``), read from each query's final line:

    belief_model   belief rule-based (the fixed function of the final
                   beliefs' statuses, ``certainty_formula``) and the belief
                   LLM score (the final scorer's s_T, ``certainty``, only
                   when the scorer ran), the headline
    verbal         the agent's stated confidence (``confidence``); a query
                   without one is scored 0.5 (``Score.missing``) and counted

Every score is measured on the judged queries with the headline score (a
score with ``missing`` has one for every query); a score without
``missing`` on those of them where it has a value, with its own n.  The
queries left out are logged.

Rows (``uncertainty`` group), per score: ``{label}: missing (scored m)``
(a score with ``missing``), ``{label} AUROC`` (bootstrap CI over queries)
and ``{label} Brier``.  Per query: each score's column (the raw value,
blank when missing) and its ``_label`` column when it has one.  No LLM call.
"""

import logging
import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..shared.context import UQ_RUN, EvalContext, EvalSetup
from ..shared.measures import auroc, bootstrap_ci, brier
from ..shared.result import GroupResult
from . import metrics as m

logger = logging.getLogger(__name__)


def _value(final: Dict[str, Any], score) -> Optional[float]:
    """The raw value of *score* in a *final* line: None without it, or when
    its ``requires`` field is not set."""
    if score.requires is not None and final.get(score.requires) is None:
        return None
    return final.get(score.field)


def uq_scores(finals: Dict[str, Optional[Dict[str, Any]]], accuracy_per_query: List[Dict[str, Any]],
              scores: Sequence[Any], headline: Any) -> GroupResult:
    """The rows and per-query values of *scores* (``UQMethod.scores``) from
    the accuracy records (``correct``, ``judge_error``) and each query's
    final line (*finals*, by query id); empty when no query has the
    *headline* score."""
    per_query: Dict[str, Dict[str, Any]] = {}
    effective: Dict[str, Dict[str, Optional[float]]] = {}
    for rec in accuracy_per_query:
        qid = rec["query_id"]
        final = finals.get(qid) or {}
        row: Dict[str, Any] = {}
        eff: Dict[str, Optional[float]] = {}
        for s in scores:
            raw = _value(final, s)
            row[s.column] = raw
            if s.label_field:
                row[f"{s.column}_label"] = final.get(s.label_field)
            eff[s.column] = raw if raw is not None else (s.missing if qid in finals else None)
        per_query[qid] = row
        effective[qid] = {"y": None if rec.get("judge_error") else int(bool(rec.get("correct"))), **eff}
    if not any(r[headline.column] is not None for r in per_query.values()):
        return GroupResult()

    judged = [r for r in effective.values() if r["y"] is not None]
    common = [r for r in judged if r[headline.column] is not None]
    left_out = {"judge error": len(effective) - len(judged), "no headline score": len(judged) - len(common)}
    if any(left_out.values()):
        logger.info("uncertainty evaluation (%s): queries left out %s", headline.label, left_out)

    def stat(fn, column):
        return lambda rs: fn(np.array([r["y"] for r in rs], dtype=float),
                             np.array([r[column] for r in rs], dtype=float)) if rs else math.nan

    res = GroupResult(per_query=per_query)
    for s in scores:
        scored = [r for r in common if r[s.column] is not None]
        if s.missing is not None:
            missing = sum(1 for qid, r in effective.items() if r["y"] is not None and r[headline.column] is not None
                          and per_query[qid][s.column] is None)
            res.add(m.GROUP, m.missing_row(s.label, s.missing), missing, n=len(scored))
        res.add(m.GROUP, m.auroc_row(s.label), stat(auroc, s.column)(scored),
                *bootstrap_ci(scored, stat(auroc, s.column)), len(scored))
        res.add(m.GROUP, m.brier_row(s.label), stat(brier, s.column)(scored), n=len(scored))
    return res


class UncertaintyEvaluator:
    """:func:`uq_scores` of each uq run; QA datasets whose answers are scored."""

    name = "uncertainty"
    scope = UQ_RUN
    methods = None
    provides = None

    @classmethod
    def from_setup(cls, setup: EvalSetup) -> Optional["UncertaintyEvaluator"]:
        return cls() if setup.task == "qa" and setup.has_accuracy else None

    def evaluate(self, ctx: EvalContext) -> GroupResult:
        if not ctx.accuracy or ctx.method is None or not ctx.method.scores:
            return GroupResult()
        return uq_scores(ctx.finals, ctx.accuracy["per_query"], ctx.method.scores, ctx.method.headline())
