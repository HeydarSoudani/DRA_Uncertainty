"""Evaluation of the uq runs (``uq/{run}/``), once per run: scope ``UQ_RUN``.

Mirrors ``uncertainty_quantification``: what every method is scored on is
here, a method's own diagnostics in its directory.

    scores.py      UncertaintyEvaluator: the run's scores (its method's
                   ``UQMethod.scores``) vs answer correctness (AUROC, Brier);
                   QA, every method                          group ``uncertainty``
    report.py      ReportUncertaintyEvaluator: the method's ``report_field``
                   vs a report's nugget coverage (Kendall's tau-b, Brier);
                   reports, methods scoring reports          group ``uncertainty``
    cost.py        CostEvaluator: tokens and LLM calls per query; every
                   method recording them                     group ``cost``
    metrics.py     the names and log lines of ``uncertainty`` and ``cost``
    belief_model/  the belief model's diagnostics: evidence uptake, update
                   issues                                    group ``belief``

Every score here is read against the generation group's output (the answer
verdicts or the Auto-ARGUE records), never judged again; no LLM call.
"""

from .belief_model import EvidenceUptakeEvaluator, IssueEvaluator, evidence_uptake, issue_summary
from .cost import CostEvaluator, uq_cost
from .report import ReportUncertaintyEvaluator, report_scores
from .scores import UncertaintyEvaluator, uq_scores

__all__ = ["CostEvaluator", "EvidenceUptakeEvaluator", "IssueEvaluator", "ReportUncertaintyEvaluator",
           "UncertaintyEvaluator", "evidence_uptake", "issue_summary", "report_scores", "uq_cost", "uq_scores"]
