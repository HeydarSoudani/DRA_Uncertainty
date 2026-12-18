"""Belief evaluation, once per belief model run (``uq/belief_model/{model}_{backend}_{source}/``:
the method ``belief_model`` only): one module per component of the belief
model, one group each, in the belief model table of ``metrics.md``
(``shared.files.BELIEF_TABLE``).

    init.py           InitEntityEvaluator: the silver init's member
                      entities vs the gold entities and their aliases
                      (precision, recall, F1); datasets with gold
                      entities (TRQA)                       group ``belief init``
    update.py         EvidenceUptakeEvaluator: does s_t rise on gold documents
                      (evidence uptake) and on non-gold ones (false uptake);
                      QA datasets                           group ``belief update``;
                      step_labels: the label of each step (also the update
                      rule of belief model training's stage samples_prepare)
    update_issues.py  IssueEvaluator: update calls, the share failing the
                      format gate, and the issue table      group ``belief update``
    score.py          ScoreGoldEvaluator: each belief score's PRR@0.5 with a
                      graded quality, g_last / g_traj (correctness x last
                      belief / trajectory recall of the gold documents); QA
                      datasets                              group ``belief score``
    metrics.py        group and metric names, the issue table's title

The belief files are written by ``uncertainty_quantification.methods.belief_model``
and read by ``utils.run_files.uq``.
"""

from .init import InitEntityEvaluator, init_entities
from .score import ScoreGoldEvaluator, score_gold
from .update import EvidenceUptakeEvaluator, StepLabel, evidence_uptake, step_labels
from .update_issues import IssueEvaluator, issue_summary

__all__ = ["EvidenceUptakeEvaluator", "InitEntityEvaluator", "IssueEvaluator", "ScoreGoldEvaluator",
           "StepLabel", "evidence_uptake", "init_entities", "issue_summary", "score_gold", "step_labels"]
