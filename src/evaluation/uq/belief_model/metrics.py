"""The belief model's groups, one per component (``belief init``,
``belief update``, ``belief score``: the belief model table of
``metrics.md``), their metric names and the issue table title (per
belief_model run)."""

from ...shared.files import BELIEF_GROUPS

INIT_GROUP, UPDATE_GROUP, SCORE_GROUP = BELIEF_GROUPS

# init.py: the silver init's member entities vs the gold entities.
ENTITY_PRECISION = "entity precision"
ENTITY_RECALL = "entity recall"
ENTITY_F1 = "entity F1"
NO_MEMBER = "no member belief"
INIT_FAILED = "init failed"
#: The rows of one kind of TRQA set (wiki1), e.g. ``entity F1 (two-hop)``.
HOP_METRIC = "{metric} ({hops})"
ONE_HOP, TWO_HOP = "one-hop", "two-hop"

# update.py and update_issues.py.
EVIDENCE_UPTAKE = "evidence uptake"
FALSE_UPTAKE = "false uptake"
UPDATE_CALLS = "update calls"
GATE_FAILED = "update calls: format gate failed"
#: Title of the issue table (one per belief model run, suffixed `` ({run})``).
ISSUES_SECTION = "Belief update issues (every call)"

# score.py: the graded PRR@0.5 of a belief score against a gold, e.g.
# ``Belief rule-based PRR@0.5 (g_last)``.
SCORE_GOLD_PRR = "{score} PRR@0.5 ({gold})"
