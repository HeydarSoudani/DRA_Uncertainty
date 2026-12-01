"""Sufficient Context's evaluation, once per sufficient_context run
(``uq/sufficient_context/{model}/``; group ``uncertainty``).

    selective.py   SufficientContextEvaluator: the per-run cross-validated
                   logistic regression on the autorater's label and the
                   agent's verbalized confidence, and the same regression
                   on the confidence alone; QA datasets
    metrics.py     the baseline's label and column

The headline row is named by ``SufficientContextUQ.calibrated_scores``.
"""

from .selective import SufficientContextEvaluator, sufficient_context_scores

__all__ = ["SufficientContextEvaluator", "sufficient_context_scores"]
