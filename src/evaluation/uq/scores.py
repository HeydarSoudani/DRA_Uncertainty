"""A uq run's confidence against the correctness of the agent's answer: does
it rank correct answers above wrong ones (AUROC), does rejecting the least
confident answers raise the accuracy of the rest (PRR), and is it calibrated
(Brier, ECE)?

QA datasets, once per uq run, every method.  Per query: y is the correctness
of the final answer (the accuracy verdicts, ``eval/generation/accuracy.jsonl``;
a judge error leaves the query out).  The scores are those the run's method
declares (``UQMethod.scores``, :class:`uncertainty_quantification.Score`),
each read from the field it names in the query's final record
(``utils.run_files.uq``), in [0, 1] (a score with ``probability`` False:
any scale, higher = more likely correct; AUROC and PRR only):

* ``headline``: the method's main score; the queries measured are the judged
  ones with it;
* ``requires``: a final-line field that must be set for the score to count
  (e.g. the belief model's LLM score needs its final scorer to have run);
* ``missing``: the value of a query whose final line lacks the score (e.g.
  0.5 for an answer stating no verbalized confidence), counted in its own
  row; without it such a query is left out of that score;
* ``label_field``: a final-line field copied next to the score's column;
* ``tie_break``: a final-line field that orders the queries sharing one
  value of the score (weight TIE_BREAK_WEIGHT).

The scores a method's evaluator fits per run (``UQMethod.calibrated_scores``,
``uq/<method>/``) are measured here too, on the finals that evaluator builds.

Every score is measured on the judged queries with the headline score (a
score with ``missing`` has one for every query with a final line); a score
without ``missing`` on those of them where it has a value, with its own n.

Rows (``uncertainty`` group), per score: ``{label}: missing (scored m)`` (a
score with ``missing``: the queries scored m), ``{label}: left out`` (the
judged queries the score is not measured on: no final line, no value, or
no headline score; only when there is one, so a parse failure of the
method shows), ``{label} AUROC`` and ``{label} PRR`` (prediction rejection
ratio over the full rejection curve, ``shared.measures.prr``; each with a
bootstrap CI over queries), ``{label}
Brier`` and ``{label} ECE`` (10 equal-width bins; bootstrap CI over
queries; not for a score with ``probability`` False).  Per query: each score's column (the raw value, blank when
missing) and its ``_label`` column when it has one.  No LLM call.
"""

import logging
import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from uncertainty_quantification import TIE_BREAK_WEIGHT

from ..shared.context import UQ_RUN, EvalContext, EvalSetup
from ..shared.measures import auroc, bootstrap_ci, brier, ece, prr
from ..shared.result import GroupResult
from . import metrics as m

logger = logging.getLogger(__name__)


def _value(final: Dict[str, Any], score) -> Optional[float]:
    """The raw value of *score* in a *final* line: None without it, or when
    its ``requires`` field is not set; with a ``tie_break`` field set, the
    value moved by TIE_BREAK_WEIGHT toward it (``Score.tie_break``)."""
    if score.requires is not None and final.get(score.requires) is None:
        return None
    value = final.get(score.field)
    tie = final.get(score.tie_break) if score.tie_break else None
    if value is None or tie is None:
        return value
    return round((1 - TIE_BREAK_WEIGHT) * value + TIE_BREAK_WEIGHT * tie, 6)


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
            eff[s.column] = raw if raw is not None else (s.missing if finals.get(qid) is not None else None)
        per_query[qid] = row
        effective[qid] = {"y": None if rec.get("judge_error") else int(bool(rec.get("correct"))), **eff}
    if not any(r[headline.column] is not None for r in per_query.values()):
        return GroupResult()

    judged = [r for r in effective.values() if r["y"] is not None]
    common = [r for r in judged if r[headline.column] is not None]
    dropped = {"judge error": len(effective) - len(judged), "no headline score": len(judged) - len(common)}
    if any(dropped.values()):
        logger.info("uncertainty evaluation (%s): queries left out %s", headline.label, dropped)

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
        if len(judged) > len(scored):
            res.add(m.GROUP, m.left_out_row(s.label), len(judged) - len(scored), n=len(judged))
        res.add(m.GROUP, m.auroc_row(s.label), stat(auroc, s.column)(scored),
                *bootstrap_ci(scored, stat(auroc, s.column)), len(scored))
        res.add(m.GROUP, m.prr_row(s.label), stat(prr, s.column)(scored),
                *bootstrap_ci(scored, stat(prr, s.column)), len(scored))
        if not s.probability:       # a confidence on another scale: a ranking only
            continue
        res.add(m.GROUP, m.brier_row(s.label), stat(brier, s.column)(scored), n=len(scored))
        res.add(m.GROUP, m.ece_row(s.label), stat(ece, s.column)(scored),
                *bootstrap_ci(scored, stat(ece, s.column)), len(scored))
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
