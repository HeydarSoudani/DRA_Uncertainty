"""TRACER's evaluation, once per tracer_text and tracer run (``uq/tracer_text/``,
``uq/tracer/``; group ``uncertainty``).

    tuned.py   TracerEvaluator: on each fold's training part, DoG's TRACER
               grid chosen by Brier (tracer_text) or TRACER's own search by
               AUROC (tracer), applied out of fold; QA datasets

Its rows are named by the method's ``calibrated_scores`` (``uq/metrics.py``).
"""

from .tuned import TracerEvaluator, tracer_scores, tracer_u_scores

__all__ = ["TracerEvaluator", "tracer_scores", "tracer_u_scores"]
