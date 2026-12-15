"""RUPA's tuned score: its random configuration search (``N_RANDOM``
configurations drawn with its seed, ranked by AUROC of the confidence
against correctness, ties broken by AUPRC, the first best kept;
``uncertainty_quantification.methods.rupa.tuning``), out of fold, per uq
run (``uq/rupa/...``; QA).

Each query's confidence under every configuration is saved by the uq stage
(the final line's ``search_confidences``, in draw order), so this picks
only.  RUPA searches on the runs it reports; here the configuration is
chosen on the training part of each fold only and applied to the held-out
queries: 2 repeats of stratified 10-fold cross-validation (shuffled,
seeded by the repeat; ``uq/cv.py``, the protocol of the TRACER, DoG and
Sufficient Context evaluations), a query's score the mean of its two
held-out confidences.  Each fold's configuration differs and so does its
score's scale, so a held-out confidence is first mapped to its percentile
among the same configuration's confidences on the fold's training part
(``cv.train_percentiles``, an empirical CDF in [0, 1]); the
pooled scores then share one scale for the pooled AUROC.  A percentile is a
rank, not a probability: the score is AUROC only (``Score.probability``
False).

Rows: the queries with a default score (complete U), all search
confidences and an answer verdict (a judge error leaves the query out), in
the accuracy records' order; fewer than ``cv.MIN_PER_CLASS`` correct or
wrong: no score (logged).

Rows (``uncertainty`` group, ``uq_scores``), for the score of
``RupaUQ.calibrated_scores`` (``RUPA (tuned, CV)``): ``{label} AUROC``, ``{label} PRR@0.5``
and ``{label}: left out``; per query its
column (``rupa_cv``).  No LLM call.
"""

from typing import Any, Dict, List, Optional, Sequence

from ...shared.context import UQ_RUN, EvalContext, EvalSetup
from ...shared.result import GroupResult
from ..cv import REPEATS, calibrated_result, enough_per_class, outer_folds, paired_rows
from ..cv import train_percentiles


def chosen_config(confidences: Any, y: Sequence[int], train: Any) -> int:
    """The configuration (row of *confidences*, configurations × queries)
    ranked first on the queries *train* (AUROC, then AUPRC; the first on a tie)."""
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score
    from uncertainty_quantification.methods.rupa import rank_key

    ya = np.asarray(y, dtype=int)[train]
    best, best_key = 0, None
    for j in range(confidences.shape[0]):
        scores = confidences[j, train]
        key = rank_key(float(roc_auc_score(ya, scores)), float(average_precision_score(ya, scores)))
        if best_key is None or key > best_key:
            best, best_key = j, key
    return best


def tuned_scores(search: List[List[float]], y: List[int]) -> List[float]:
    """Each query's out-of-fold confidence, as its percentile among the
    fold's training confidences (module docstring); *search* holds each
    query's search confidences."""
    import numpy as np

    confidences = np.asarray(search, dtype=float).T          # (configs, queries)
    total = np.zeros(len(y))
    for _, train, test in outer_folds(y):
        j = chosen_config(confidences, y, train)
        total[test] += train_percentiles(confidences[j, train], confidences[j, test])
    return list(total / REPEATS)


def _usable(final: Dict[str, Any]) -> bool:
    """A default score and every search confidence (the search's size)."""
    from uncertainty_quantification.methods.rupa import N_RANDOM
    search = final.get("search_confidences") or []
    return final.get("confidence") is not None and len(search) == N_RANDOM and all(v is not None for v in search)


def rupa_scores(finals: Dict[str, Optional[Dict[str, Any]]], accuracy_per_query: List[Dict[str, Any]],
                scores: Sequence[Any]) -> GroupResult:
    """The tuned rows of a rupa run for *scores* (``RupaUQ.calibrated_scores``);
    empty when no query has its search confidences or a class has too few rows."""
    pairs = paired_rows(finals, accuracy_per_query, _usable)
    if not pairs or not scores:
        return GroupResult()
    y = [label for _, _, label in pairs]
    if not enough_per_class(y, scores[0].label):
        return GroupResult()
    tuned = tuned_scores([final["search_confidences"] for _, final, _ in pairs], y)
    values = {qid: {s.field: v for s in scores} for (qid, _, _), v in zip(pairs, tuned)}
    return calibrated_result(values, accuracy_per_query, scores)


class RupaEvaluator:
    """:func:`rupa_scores` of each rupa run; QA datasets whose answers are scored."""

    name = "rupa"
    scope = UQ_RUN
    methods = ("rupa",)
    provides = None

    @classmethod
    def from_setup(cls, setup: EvalSetup) -> Optional["RupaEvaluator"]:
        return cls() if setup.task == "qa" and setup.has_accuracy else None

    def evaluate(self, ctx: EvalContext) -> GroupResult:
        scores = getattr(ctx.method, "calibrated_scores", ())
        if not ctx.accuracy or not scores:
            return GroupResult()
        return rupa_scores(ctx.finals, ctx.accuracy["per_query"], scores)
