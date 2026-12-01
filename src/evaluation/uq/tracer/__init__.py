"""TRACER's evaluation, once per tracer run (``uq/tracer/``; group ``uncertainty``).

    tuned.py   TracerEvaluator: DoG's TRACER grid chosen by Brier on each
               fold's training part, applied out of fold; QA datasets

Its rows are named by ``TracerUQ.calibrated_scores`` (``uq/metrics.py``).
"""

from .tuned import TracerEvaluator, tracer_scores

__all__ = ["TracerEvaluator", "tracer_scores"]
