"""The ``belief`` group: its metric names and issue table title (per belief_model run)."""

GROUP = "belief"

EVIDENCE_UPTAKE = "evidence uptake"
FALSE_UPTAKE = "false uptake"
UPDATE_CALLS = "update calls"
GATE_FAILED = "update calls: format gate failed"
#: Title of the issue table (one per belief model run, suffixed `` ({run})``).
ISSUES_SECTION = "Belief update issues (every call)"
#: The graded PRR@0.5 of a belief score against a gold (``score_gold.py``), e.g.
#: ``Belief rule-based PRR@0.5 (g_last)``.
SCORE_GOLD_PRR = "{score} PRR@0.5 ({gold})"
