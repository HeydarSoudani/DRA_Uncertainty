"""Belief evaluation: the ``belief`` group of ``metrics.md``, once per belief
model run (``uq/belief_model/{model}_{source}/``: the method ``belief_model`` only).

    uptake.py    EvidenceUptakeEvaluator: does s_t rise on gold documents
                 (evidence uptake) and on non-gold ones (false uptake); QA datasets
    issues.py    IssueEvaluator: update calls, the share failing the format
                 gate, and the issue table
    score_gold.py  ScoreGoldEvaluator: each belief score's PRR@0.5 with a graded
                 quality, g_last / g_traj (correctness x last belief /
                 trajectory recall of the gold documents); QA datasets
    metrics.py   metric names and the issue table's title

The belief files are written by ``uncertainty_quantification.methods.belief_model``
and read by ``utils.run_files.uq``.
"""

from .issues import IssueEvaluator, issue_summary
from .score_gold import ScoreGoldEvaluator, score_gold
from .uptake import EvidenceUptakeEvaluator, evidence_uptake

__all__ = ["EvidenceUptakeEvaluator", "IssueEvaluator", "ScoreGoldEvaluator", "evidence_uptake", "issue_summary",
           "score_gold"]
