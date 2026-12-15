"""Sufficient Context's selective-generation score: a logistic regression on
the autorater's label and the agent's self-rated confidence, fitted per uq
run (``uq/sufficient_context/{model}/``; QA datasets).

Joren et al. (ICLR 2025, §5.1) combine "the binary sufficient context label
with the self-rated answer probability ... in a simple logistic regression
model to predict hallucinations with 100 iterations of random hyperparameter
search", rank answers by its score, and compare it with the self-rated
confidence alone.  The paper states no split, search space or protocol;
ours:

* rows: the queries with a label and an answer verdict (a judge error leaves
  the query out), in the accuracy records' order; features ``[label,
  confidence]``, the confidence the agent's verbalized one, read from the
  generation at evaluation time
  (``uncertainty_quantification.methods.verbalized_confidence``; a query
  without one gets ``VerbalizedConfidenceUQ``'s ``Score.missing``, 0.5);
* target: the answer is **correct**.  The paper predicts hallucination
  (a wrong answer, an abstention being neither); the two agree only when
  the agent never abstains;
* each query's score is out of fold: 2 repeats of stratified 10-fold
  cross-validation (shuffled, seeded by the repeat), the mean of its two
  predictions (``uq/cv.py``: the protocol of the DoG evaluation, so both
  are comparable);
* inside each outer training part: ``LogisticRegression`` (L2) with C drawn
  log-uniformly from [1e-3, 1e3], 100 draws (``RandomizedSearchCV``,
  seeded), chosen by log loss in stratified 5-fold cross-validation;
* the matched baseline: the same protocol on the feature ``[confidence]``
  alone;
* fewer than ``cv.MIN_PER_CLASS`` correct or wrong rows: no score (logged).

Rows (``uncertainty`` group, ``uq_scores``), for the score of
``SufficientContextUQ.calibrated_scores`` (``SC + confidence (CV)``, the
headline) and the baseline ``Confidence alone (CV)`` (``metrics.py``):
``{label} AUROC``, ``{label} PRR@0.5``, ``{label} Brier``, ``{label} ECE`` and ``{label}: left out``.  Per query:
their columns (``sc_cv``, ``confidence_alone_cv``).  No LLM call.
"""

from typing import Any, Dict, List, Optional, Sequence

from uncertainty_quantification import Score
from uncertainty_quantification.methods.verbalized_confidence import verbalized_confidence
from uncertainty_quantification.methods.verbalized_confidence.method import VerbalizedConfidenceUQ
from utils.run_files.generation import read_generation

from ...shared.context import UQ_RUN, EvalContext, EvalSetup
from ...shared.result import GroupResult
from ..cv import REPEATS, calibrated_result, enough_per_class, outer_folds, paired_rows
from . import metrics as m

#: A query whose answer states no confidence (the verbalized confidence score's ``Score.missing``).
MISSING_CONFIDENCE = VerbalizedConfidenceUQ.headline().missing
INNER_FOLDS, SEARCH_ITERATIONS = 5, 100
C_RANGE = (1e-3, 1e3)
#: The final-line field of the baseline in the finals built here.
_ALONE_FIELD = "confidence_alone"
CONFIDENCE_ALONE = Score(m.CONFIDENCE_ALONE, m.CONFIDENCE_ALONE_COLUMN, _ALONE_FIELD)


def cross_validated_scores(X: List[List[float]], y: List[int]) -> List[float]:
    """Each row's out-of-fold P(correct) (module docstring)."""
    import numpy as np
    from scipy.stats import loguniform
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

    Xa, ya = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
    total = np.zeros(len(ya))
    for rep, train, test in outer_folds(y):
        search = RandomizedSearchCV(
            LogisticRegression(max_iter=1000), {"C": loguniform(*C_RANGE)}, n_iter=SEARCH_ITERATIONS,
            scoring="neg_log_loss", cv=StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=rep),
            random_state=rep, refit=True, n_jobs=None)
        search.fit(Xa[train], ya[train])
        total[test] += search.predict_proba(Xa[test])[:, 1]
    return list(total / REPEATS)


def sufficient_context_scores(finals: Dict[str, Optional[Dict[str, Any]]], accuracy_per_query: List[Dict[str, Any]],
                              confidences: Dict[str, Optional[float]], scores: Sequence[Any]) -> GroupResult:
    """The cross-validated rows of a sufficient_context run: *scores*
    (``SufficientContextUQ.calibrated_scores``, from the label and the
    confidence) and :data:`CONFIDENCE_ALONE`; *confidences* is each query's
    verbalized confidence (None: stated none).  Empty when no query has a
    label or a class has too few rows."""
    pairs = paired_rows(finals, accuracy_per_query, lambda final: final.get("label") is not None)
    if not pairs or not scores:
        return GroupResult()
    qids = [qid for qid, _, _ in pairs]
    y = [label for _, _, label in pairs]
    if not enough_per_class(y, scores[0].label):
        return GroupResult()
    conf = [MISSING_CONFIDENCE if confidences.get(q) is None else float(confidences[q]) for q in qids]
    combined = cross_validated_scores([[float(final["label"]), c] for (_, final, _), c in zip(pairs, conf)], y)
    alone = cross_validated_scores([[c] for c in conf], y)
    values = {q: {**{s.field: v for s in scores}, _ALONE_FIELD: a} for q, v, a in zip(qids, combined, alone)}
    return calibrated_result(values, accuracy_per_query, (*scores, CONFIDENCE_ALONE))


class SufficientContextEvaluator:
    """:func:`sufficient_context_scores` of each sufficient_context run; QA
    datasets whose answers are scored."""

    name = "sufficient_context"
    scope = UQ_RUN
    methods = ("sufficient_context",)
    provides = None

    @classmethod
    def from_setup(cls, setup: EvalSetup) -> Optional["SufficientContextEvaluator"]:
        return cls() if setup.task == "qa" and setup.has_accuracy else None

    def evaluate(self, ctx: EvalContext) -> GroupResult:
        scores = getattr(ctx.method, "calibrated_scores", ())
        if not ctx.accuracy or not scores:
            return GroupResult()
        return sufficient_context_scores(ctx.finals, ctx.accuracy["per_query"], _confidences(ctx), scores)


def _confidences(ctx: EvalContext) -> Dict[str, Optional[float]]:
    """The agent's verbalized confidence of each query with a final line,
    from its generation (``ctx.results``, else the run's saved file)."""
    out: Dict[str, Optional[float]] = {}
    for qid, final in ctx.finals.items():
        if not final:
            continue
        result = ctx.results.get(qid) or {}
        generation = result.get("generation")
        if generation is None and ctx.run_dir is not None:
            generation = read_generation(ctx.run_dir, qid)
        out[qid] = verbalized_confidence(generation or "")
    return out
