"""TRACER's tuned scores, out of fold, per uq run (QA): DoG's text-only
grid for ``tracer_text`` (``uq/tracer_text/``) and TRACER's own search for
the original ``tracer`` (``uq/tracer/``).

``tracer_text``.  DoG tunes TRACER's α, β, top-k percentile, ensemble
weight w and a polarity bit (``c = 1 - clip(score)`` or ``c =
clip(score)``) over 63,778 configurations
(``uncertainty_quantification.methods.tracer.grid``) by the lowest Brier
score on the dataset it then reports (in sample).  Ties go to the first
configuration in the grid's order.

``tracer``.  TRACER tunes θ = (α, β, γ, k, w) on labelled trajectories
(paper App. A-G: "a discrete coarse-to-fine grid search over (α, β, γ, k)
followed by calibration of w"; its loss is a pairwise logistic loss with a
temperature τ it does not give).  Its released code
(``optimize_tracer_parameters.py``, ported as
``uncertainty_quantification.methods.tracer.tune_tracer``) runs that
search by AUROC, the quantity the pairwise loss stands in for: a coarse
grid, a fine search over α and k, then w; followed here.  U_i is in every
step's risk; γ is left out (no user steps).  The confidence is ``-score``
(a risk with no upper bound): AUROC and PRR@0.5 only (``Score.probability`` False).

Both: the configuration is chosen on the training part of each fold only
and applied to the held-out queries: 2 repeats of stratified 10-fold
cross-validation (shuffled, seeded by the repeat; ``uq/cv.py``, the
protocol of the DoG and Sufficient Context evaluations), a query's score
the mean of its two held-out confidences.  ``tracer`` only: each fold's
configuration differs and so does its score's scale (a risk with no upper
bound), so a held-out confidence is first mapped to its percentile among
the same configuration's confidences on the fold's training part
(``cv.train_percentiles``, an empirical CDF in [0, 1]); the pooled scores
then share one scale for the pooled AUROC.  A percentile is a rank, not a
probability: the score stays AUROC and PRR@0.5 only.  ``tracer_text`` needs no mapping:
every configuration's confidence is already a probability in [0, 1], and
its Brier and ECE read it as one.

Memory (``tracer_text``): the (configurations × queries) confidences are
the one full-size array.  The squared errors are computed once per block of
:data:`_BLOCK` configurations, and every fold's training Brier of the block
from them, so no fold copies the full array.

Rows: the queries with signals (and U_i, ``tracer``) and an answer verdict
(a judge error leaves the query out), in the accuracy records' order; fewer
than ``cv.MIN_PER_CLASS`` correct or wrong: no score (logged).

Rows (``uncertainty`` group, ``uq_scores``), for the score of the method's
``calibrated_scores`` (``TRACER text-only (tuned, CV)``, ``TRACER (tuned,
CV)``): ``{label} AUROC``, ``{label} PRR@0.5`` (and ``{label} Brier``, ``{label} ECE`` for
``tracer_text``) and ``{label}: left out``; per query its column
(``tracer_text_cv``, ``tracer_cv``).  No LLM call.
"""

from typing import Any, Dict, List, Optional, Sequence

from ...shared.context import UQ_RUN, EvalContext, EvalSetup
from ...shared.result import GroupResult
from ..cv import REPEATS, calibrated_result, enough_per_class, outer_folds, paired_rows, train_percentiles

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


def tracer_scores(signals: Dict[str, Optional[Dict[str, Any]]], accuracy_per_query: List[Dict[str, Any]],
                  scores: Sequence[Any]) -> GroupResult:
    """The tuned rows of a tracer_text run for *scores*
    (``TracerTextUQ.calibrated_scores``) from each query's *signals* (its
    step score columns, None without a score); empty when no query has
    signals or a class has too few rows."""
    pairs = paired_rows(signals, accuracy_per_query, lambda final: final.get("da") is not None)
    if not pairs or not scores:
        return GroupResult()
    y = [label for _, _, label in pairs]
    if not enough_per_class(y, scores[0].label):
        return GroupResult()
    queries = [{"da": final["da"], "do_agent": final.get("do_agent") or [None] * len(final["da"])}
               for _, final, _ in pairs]
    values = {qid: {s.field: v for s in scores} for (qid, _, _), v in zip(pairs, tuned_scores(queries, y))}
    return calibrated_result(values, accuracy_per_query, scores)


def tuned_risk_confidences(queries: List[Dict[str, List[Optional[float]]]], y: List[int]) -> List[float]:
    """``tracer``: each query's out-of-fold confidence, ``-score`` under
    TRACER's search on the fold's training part, as its percentile among
    the fold's training confidences (module docstring)."""
    import numpy as np
    from uncertainty_quantification.methods.tracer import tracer_scores_of, tune_tracer

    total = np.zeros(len(y))
    for _, train, test in outer_folds(y):
        train_queries = [queries[i] for i in train]
        config = tune_tracer(train_queries, [1 - y[i] for i in train])
        total[test] += train_percentiles(-tracer_scores_of(train_queries, [config])[0],
                                         -tracer_scores_of([queries[i] for i in test], [config])[0])
    return list(total / REPEATS)


def tracer_u_scores(signals: Dict[str, Optional[Dict[str, Any]]], accuracy_per_query: List[Dict[str, Any]],
                    scores: Sequence[Any]) -> GroupResult:
    """The tuned rows of a tracer run for *scores*
    (``TracerUQ.calibrated_scores``) from each query's *signals* (as in
    :func:`tracer_scores`); empty when no query has U_i and signals or a
    class has too few rows."""
    pairs = paired_rows(signals, accuracy_per_query,
                        lambda final: final.get("u") is not None and final.get("da") is not None)
    if not pairs or not scores:
        return GroupResult()
    y = [label for _, _, label in pairs]
    if not enough_per_class(y, scores[0].label):
        return GroupResult()
    queries = [{"u": final["u"], "da": final["da"], "do_agent": final.get("do_agent") or [None] * len(final["da"])}
               for _, final, _ in pairs]
    values = {qid: {s.field: v for s in scores} for (qid, _, _), v in zip(pairs, tuned_risk_confidences(queries, y))}
    return calibrated_result(values, accuracy_per_query, scores)


class TracerEvaluator:
    """The tuned rows of each tracer_text run (:func:`tracer_scores`) and
    tracer run (:func:`tracer_u_scores`); QA datasets whose answers are scored."""

    name = "tracer"
    scope = UQ_RUN
    methods = ("tracer_text", "tracer")
    provides = None

    @classmethod
    def from_setup(cls, setup: EvalSetup) -> Optional["TracerEvaluator"]:
        return cls() if setup.task == "qa" and setup.has_accuracy else None

    def evaluate(self, ctx: EvalContext) -> GroupResult:
        scores = getattr(ctx.method, "calibrated_scores", ())
        if not ctx.accuracy or not scores:
            return GroupResult()
        score = tracer_u_scores if ctx.method.name == "tracer" else tracer_scores
        # Each scored query's step score columns (``u``, ``da``, ``do_agent``).
        signals = {q: f.step_scores if (f.final or {}).get("tracer_score") is not None else None
                   for q, f in ctx.uq_files.items()}
        return score(signals, ctx.accuracy["per_query"], scores)
