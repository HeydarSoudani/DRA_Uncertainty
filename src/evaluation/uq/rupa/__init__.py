"""RUPA's evaluation, once per rupa run (``uq/rupa/...``; group ``uncertainty``).

    tuned.py   RupaEvaluator: the configuration of RUPA's search (each
               query's confidences saved by the uq stage) chosen by AUROC
               (then AUPRC) on each fold's training part, applied out of
               fold; QA datasets

Its rows are named by ``RupaUQ.calibrated_scores`` (``uq/metrics.py``).
"""

from .tuned import RupaEvaluator, rupa_scores

__all__ = ["RupaEvaluator", "rupa_scores"]
