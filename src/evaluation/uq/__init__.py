"""Evaluation of the uq runs (``uq/{run}/``), once per run: scope ``UQ_RUN``.

Mirrors ``uncertainty_quantification``: what every method is scored on is
here, a method's own diagnostics in its directory.

    scores.py      UncertaintyEvaluator: the run's scores (its method's
                   ``UQMethod.scores``) vs answer correctness (AUROC, PRR@0.5, Brier, ECE);
                   QA, every method                          group ``uncertainty``
    report.py      ReportUncertaintyEvaluator: the method's ``report_field``
                   vs a report's nugget coverage (Kendall's tau-b, Brier);
                   reports, methods scoring reports          group ``uncertainty``
    cost.py        CostEvaluator: tokens and LLM calls per query; every
                   method recording them                     group ``cost``
    cv.py          what the calibrated scores share (``UQMethod.calibrated_scores``):
                   DoG's repeats, folds and class minimum, the rows paired
                   with their labels, the outer folds
    metrics.py     the names of ``uncertainty`` and ``cost``, the log line
                   of ``uncertainty``
    belief_model/  the belief model's diagnostics, one module per component:
                   init entity precision / recall / F1, evidence uptake and
                   update issues, the belief score vs gold   groups ``belief init``,
                                                             ``belief update``, ``belief score``
    dog/           DogCalibrationEvaluator: DoG's per-run nested-CV
                   calibration of its saved features; QA     group ``uncertainty``
    sufficient_context/  SufficientContextEvaluator: the per-run logistic
                   regression on the sufficiency label and the agent's
                   verbalized confidence, and on the confidence alone;
                   QA                                        group ``uncertainty``
    tracer/        TracerEvaluator: DoG's text-only TRACER grid chosen by
                   Brier (tracer_text), TRACER's own search by AUROC
                   (tracer), out of fold; QA                 group ``uncertainty``
    rupa/          RupaEvaluator: the configuration of RUPA's search chosen
                   by AUROC (then AUPRC) out of fold; QA     group ``uncertainty``

Every score here is read against the generation group's output (the answer
verdicts or the Auto-ARGUE records), never judged again; no LLM call.
"""

from .belief_model import (EvidenceUptakeEvaluator, InitEntityEvaluator, IssueEvaluator, ScoreGoldEvaluator,
                           evidence_uptake, init_entities, issue_summary, score_gold)
from .cost import CostEvaluator, uq_cost
from .dog import DogCalibrationEvaluator, dog_calibration
from .report import ReportUncertaintyEvaluator, report_scores
from .rupa import RupaEvaluator, rupa_scores
from .scores import UncertaintyEvaluator, uq_scores
from .sufficient_context import SufficientContextEvaluator, sufficient_context_scores
from .tracer import TracerEvaluator, tracer_scores, tracer_u_scores

__all__ = ["CostEvaluator", "DogCalibrationEvaluator", "EvidenceUptakeEvaluator", "InitEntityEvaluator", "IssueEvaluator",
           "ReportUncertaintyEvaluator", "RupaEvaluator", "ScoreGoldEvaluator", "SufficientContextEvaluator", "TracerEvaluator", "UncertaintyEvaluator",
           "dog_calibration", "evidence_uptake", "init_entities", "issue_summary", "report_scores", "rupa_scores", "score_gold",
           "sufficient_context_scores",
           "tracer_scores", "tracer_u_scores", "uq_cost", "uq_scores"]
