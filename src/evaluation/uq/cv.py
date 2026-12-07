"""What the calibrated scores of a uq run share (``UQMethod.calibrated_scores``,
made by the method's evaluator in ``uq/<method>/``): each is fitted per run
on the saved final lines and the answers' correctness, out of fold.

    REPEATS, OUTER_FOLDS, MIN_PER_CLASS   DoG's protocol (``uncertainty_quantification.
                          methods.dog.calibrator``): 2 repeats of 10 outer
                          folds, at least 10 correct and 10 wrong rows
    paired_rows           the queries with a usable final line, paired with
                          their correctness label, in the accuracy records' order
    enough_per_class      the class check, logged when it fails
    outer_folds           the stratified outer folds of the scikit-learn ports
                          (Sufficient Context, TRACER): shuffled, seeded by the repeat
    calibrated_result     the ``uncertainty`` rows of the scores, as every
                          method's (``scores.uq_scores``)

No LLM call.
"""

import logging
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from uncertainty_quantification.methods.dog.calibrator import MIN_PER_CLASS, OUTER_FOLDS, REPEATS

from ..shared.result import GroupResult
from .scores import uq_scores

logger = logging.getLogger(__name__)

__all__ = ["MIN_PER_CLASS", "OUTER_FOLDS", "REPEATS", "calibrated_result", "enough_per_class", "outer_folds",
           "paired_rows", "train_percentiles"]

#: One row: the query id, its final line and its label (1 correct, 0 wrong,
#: None when the judge failed).
Pair = Tuple[str, Dict[str, Any], Optional[int]]


def paired_rows(finals: Dict[str, Optional[Dict[str, Any]]], accuracy_per_query: List[Dict[str, Any]],
                usable: Callable[[Dict[str, Any]], bool], keep_unjudged: bool = False) -> List[Pair]:
    """The queries whose final line is *usable*, in the accuracy records'
    order, with their label.  A judge error gives the label None; such a
    query is left out unless *keep_unjudged* (DoG scores it as an
    unlabelled row)."""
    rows: List[Pair] = []
    for rec in accuracy_per_query:
        final = finals.get(rec["query_id"]) or {}
        if not final or not usable(final):
            continue
        label = None if rec.get("judge_error") else int(bool(rec.get("correct")))
        if label is None and not keep_unjudged:
            continue
        rows.append((rec["query_id"], final, label))
    return rows


def enough_per_class(y: Sequence[int], what: str) -> bool:
    """At least :data:`MIN_PER_CLASS` correct and wrong labels in *y*;
    logged (with *what*, the score) when not."""
    pos = sum(y)
    if min(pos, len(y) - pos) >= MIN_PER_CLASS:
        return True
    logger.info("%s: not fitted (%d correct, %d wrong; fewer than %d of a class)",
                what, pos, len(y) - pos, MIN_PER_CLASS)
    return False


def outer_folds(y: Sequence[int]) -> Iterator[Tuple[int, Any, Any]]:
    """``(repeat, train, test)``, the index arrays of :data:`REPEATS` repeats of stratified
    :data:`OUTER_FOLDS`-fold cross-validation (scikit-learn, shuffled,
    seeded by the repeat)."""
    import numpy as np
    from sklearn.model_selection import StratifiedKFold

    ya = np.asarray(y, dtype=int)
    for rep in range(REPEATS):
        for train, test in StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=rep).split(ya, ya):
            yield rep, train, test


def train_percentiles(train: Any, held_out: Any) -> Any:
    """Each value of *held_out* as its percentile among *train* (the
    empirical CDF of the training scores, ties counted half: the mean of
    the shares below and at most), in [0, 1]; order-preserving, so a fold's
    ranking is kept and every fold's scores share one scale."""
    import numpy as np

    ordered = np.sort(np.asarray(train, dtype=float))
    held = np.asarray(held_out, dtype=float)
    below = np.searchsorted(ordered, held, side="left")
    at_most = np.searchsorted(ordered, held, side="right")
    return (below + at_most) / (2.0 * len(ordered))


def calibrated_result(values: Dict[str, Dict[str, Any]], accuracy_per_query: List[Dict[str, Any]],
                      scores: Sequence[Any]) -> GroupResult:
    """The rows of *scores* from *values*, the finals the evaluator built
    (by query id, each score's ``field``); the headline is the score with
    ``headline``, else the first."""
    return uq_scores(values, accuracy_per_query, scores, next((s for s in scores if s.headline), scores[0]))
