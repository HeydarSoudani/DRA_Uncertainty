"""Uncertainty evaluation: the ``uncertainty`` group of ``metrics.md``, once
per uq run (``uq/{run}/``).

    qa.py        UncertaintyEvaluator: the run's scores (its method's
                 ``UQMethod.scores``: e.g. the verbal confidence, the belief
                 rule-based score and LLM score) vs correctness (AUROC,
                 Brier); QA
    report.py    ReportUncertaintyEvaluator: a report's score (the method's
                 ``report_field``, the belief model's s_T) vs its nugget
                 coverage (Kendall's tau-b, Brier); reports
    metrics.py   metric names and the log line

Every score here is read against the generation group's output (the answer
verdicts or the Auto-ARGUE records), never judged again.
"""

from .qa import UncertaintyEvaluator, uq_scores
from .report import ReportUncertaintyEvaluator, report_scores

__all__ = ["ReportUncertaintyEvaluator", "UncertaintyEvaluator", "report_scores", "uq_scores"]
