"""TRACER's tuned score: DoG's text-only TRACER grid (App. K.4) chosen by
Brier on correctness labels, out of fold, per uq run (``uq/tracer_text/``;
QA; the original TRACER, ``uq/tracer/``, is scored at its default
configuration only, as the paper).

DoG tunes TRACER's α, β, top-k percentile, ensemble weight w and a polarity
bit (``c = 1 - clip(score)`` or ``c = clip(score)``) over 63,778
configurations (``uncertainty_quantification.methods.tracer.grid``) by the
lowest Brier score on the dataset it then reports (in sample).  Here the
configuration is chosen on the training part of each fold only and applied
to the held-out queries: 2 repeats of stratified 10-fold cross-validation
(shuffled, seeded by the repeat; ``uq/cv.py``, the protocol of the DoG and
Sufficient Context evaluations), a query's score the mean of its two
held-out confidences.  Ties go to the first configuration in the grid's
order.

Memory: the (configurations × queries) confidences are the one full-size
array.  The squared errors are computed once per block of
:data:`_BLOCK` configurations, and every fold's training Brier of the block
from them, so no fold copies the full array.

Rows: the queries with signals and an answer verdict (a judge error leaves
the query out), in the accuracy records' order; fewer than
``cv.MIN_PER_CLASS`` correct or wrong: no score (logged).

Rows (``uncertainty`` group, ``uq_scores``), for the score of
``TracerTextUQ.calibrated_scores`` (``TRACER text-only (tuned, CV)``):
``{label} AUROC``, ``{label} Brier``, ``{label} ECE`` and ``{label}: left
out``; per query its column (``tracer_text_cv``).  No LLM call.
"""

from typing import Any, Dict, List, Optional, Sequence

from ...shared.context import UQ_RUN, EvalContext, EvalSetup
from ...shared.result import GroupResult
from ..cv import REPEATS, calibrated_result, enough_per_class, outer_folds, paired_rows

#: Configurations whose squared errors are held at once.
_BLOCK = 4096


def chosen_configs(confidences: Any, y: Sequence[int], train_parts: Sequence[Any]) -> List[int]:
    """For each training part (row indices), the configuration (row of
    *confidences*, configurations × queries) with the lowest Brier on it;
    the first one on a tie."""
    import numpy as np

    ya = np.asarray(y, dtype=float)
    best = [(np.inf, 0)] * len(train_parts)
    for start in range(0, confidences.shape[0], _BLOCK):
        sq = (confidences[start:start + _BLOCK] - ya) ** 2           # once per block
        for f, train in enumerate(train_parts):
            brier = sq[:, train].mean(axis=1)
            j = int(np.argmin(brier))
            if brier[j] < best[f][0]:
                best[f] = (float(brier[j]), start + j)
    return [j for _, j in best]


def tuned_scores(queries: List[Dict[str, List[Optional[float]]]], y: List[int]) -> List[float]:
    """Each query's out-of-fold confidence (module docstring)."""
    import numpy as np
    from uncertainty_quantification.methods.tracer import grid_confidences

    confidences = grid_confidences(queries)          # (configs, queries)
    parts = list(outer_folds(y))
    picks = chosen_configs(confidences, y, [train for _, train, _ in parts])
    total = np.zeros(len(y))
    for (_, _, test), j in zip(parts, picks):
        total[test] += confidences[j, test]
    return list(total / REPEATS)


def tracer_scores(finals: Dict[str, Optional[Dict[str, Any]]], accuracy_per_query: List[Dict[str, Any]],
                  scores: Sequence[Any]) -> GroupResult:
    """The tuned rows of a tracer_text run for *scores*
    (``TracerTextUQ.calibrated_scores``); empty when no query has signals or a
    class has too few rows."""
    pairs = paired_rows(finals, accuracy_per_query, lambda final: final.get("da") is not None)
    if not pairs or not scores:
        return GroupResult()
    y = [label for _, _, label in pairs]
    if not enough_per_class(y, scores[0].label):
        return GroupResult()
    queries = [{"da": final["da"], "do_agent": final.get("do_agent") or [None] * len(final["da"])}
               for _, final, _ in pairs]
    values = {qid: {s.field: v for s in scores} for (qid, _, _), v in zip(pairs, tuned_scores(queries, y))}
    return calibrated_result(values, accuracy_per_query, scores)


class TracerEvaluator:
    """:func:`tracer_scores` of each tracer_text run; QA datasets whose answers are scored."""

    name = "tracer"
    scope = UQ_RUN
    methods = ("tracer_text",)
    provides = None

    @classmethod
    def from_setup(cls, setup: EvalSetup) -> Optional["TracerEvaluator"]:
        return cls() if setup.task == "qa" and setup.has_accuracy else None

    def evaluate(self, ctx: EvalContext) -> GroupResult:
        scores = getattr(ctx.method, "calibrated_scores", ())
        if not ctx.accuracy or not scores:
            return GroupResult()
        return tracer_scores(ctx.finals, ctx.accuracy["per_query"], scores)
