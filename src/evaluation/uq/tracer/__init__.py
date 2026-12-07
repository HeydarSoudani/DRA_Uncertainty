"""TRACER's evaluation, once per tracer_text run (``uq/tracer_text/``; group ``uncertainty``).

    tuned.py   TracerEvaluator: DoG's TRACER grid chosen by Brier on each
               fold's training part, applied out of fold; QA datasets

Its rows are named by ``TracerTextUQ.calibrated_scores`` (``uq/metrics.py``).
"""

from .tuned import TracerEvaluator, tracer_scores

__all__ = ["TracerEvaluator", "tracer_scores"]
