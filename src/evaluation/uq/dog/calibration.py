"""DoG's supervised score: its per-cell calibration on a uq run's saved
features (``uq/dog/{model}/``: the method ``dog`` only; QA datasets).

DoG's reference code (the bundle's ``_p``,
``uncertainty_quantification.methods.dog.calibrate_cell``) scores every
task of a cell from the tasks' 8 DAG features and correctness labels:
with at least 10 correct and 10 wrong labelled tasks, each labelled one
gets its nested cross-validated confidence (2 × 10 folds, C chosen by
5-fold log loss inside), each unlabelled one the prediction of one fit on
them all; with fewer, every task gets the bundled prior's.  Here a cell is
one uq run: one dataset, one agent (DoG: dataset × model × tool regime);
the rows are the queries with a DAG, in the accuracy records' order (DoG:
by task id); a query's label is its answer's correctness, none when its
judge failed.  The uq stage saved each query's features and the prior's
confidence (the method's own score rows).

When the cell falls back to the prior (fewer than 10 correct or 10 wrong
labelled queries), no row is added (logged): the prior's numbers are the
method's own score already, never shown under the nested-CV label.

Rows (``uncertainty`` group, as every score, ``uq_scores``), for the score of
``DogUQ.calibrated_scores`` (``DoG (nested CV)``): ``{label} AUROC``,
``{label} PRR@0.5``, ``{label} Brier``, ``{label} ECE`` and ``{label}: left out``.  Per query: its column (the
confidence, ``dog_cv``) and ``{column}_label`` (how it was made: nested-oof
or full-fit).  No LLM call.
"""

import logging
from typing import Any, Dict, List, Optional, Sequence

from uncertainty_quantification.methods.dog import FEATURES, calibrate_cell

from ...shared.context import UQ_RUN, EvalContext, EvalSetup
from ...shared.result import GroupResult
from ..cv import MIN_PER_CLASS, calibrated_result, paired_rows

logger = logging.getLogger(__name__)


def dog_calibration(finals: Dict[str, Optional[Dict[str, Any]]], accuracy_per_query: List[Dict[str, Any]],
                    scores: Sequence[Any]) -> GroupResult:
    """The nested-CV rows of a dog run from its *finals* (by query id) and
    the accuracy records, for *scores* (``DogUQ.calibrated_scores``: the
    confidence in each one's ``field``, the mode in its ``label_field``);
    empty when no query has features or the cell falls back to the prior."""
    pairs = paired_rows(finals, accuracy_per_query, lambda final: bool(final.get("features")), keep_unjudged=True)
    if not pairs or not scores:
        return GroupResult()
    cell = calibrate_cell([(qid, [final["features"][name] for name in FEATURES],
                            None if label is None else bool(label)) for qid, final, label in pairs])
    if cell.source == "prior":
        logger.info("DoG calibration: not fitted (%d labelled, %d correct; fewer than %d of a class): "
                    "no nested-CV row", cell.n_labelled, cell.n_correct, MIN_PER_CLASS)
        return GroupResult()
    logger.info("DoG calibration: fitted (%d labelled, %d correct)", cell.n_labelled, cell.n_correct)
    values: Dict[str, Dict[str, Any]] = {qid: {} for qid in cell.confidence}
    for s in scores:
        for qid, value in values.items():
            value[s.field] = cell.confidence[qid]
            if s.label_field:
                value[s.label_field] = cell.mode[qid]
    return calibrated_result(values, accuracy_per_query, scores)


class DogCalibrationEvaluator:
    """:func:`dog_calibration` of each dog run; QA datasets whose answers are scored."""

    name = "dog_calibration"
    scope = UQ_RUN
    methods = ("dog",)
    provides = None

    @classmethod
    def from_setup(cls, setup: EvalSetup) -> Optional["DogCalibrationEvaluator"]:
        return cls() if setup.task == "qa" and setup.has_accuracy else None

    def evaluate(self, ctx: EvalContext) -> GroupResult:
        scores = getattr(ctx.method, "calibrated_scores", ())
        if not ctx.accuracy or not scores:
            return GroupResult()
        return dog_calibration(ctx.finals, ctx.accuracy["per_query"], scores)
