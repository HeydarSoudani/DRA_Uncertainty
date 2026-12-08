"""The ``uncertainty`` group: its metric names and its log lines."""

from typing import List, Optional

from ..shared.log import ci, get, n, val
from ..shared.result import Row

GROUP = "uncertainty"
COST_GROUP = "cost"

# The ``cost`` rows: means per query of what the method recorded.
TOKENS = "tokens"
CALLS = "calls"

# A score's rows are named by its label (``UQMethod.scores`` and
# ``UQMethod.calibrated_scores``, e.g. "Verbalized confidence", "Belief LLM score",
# "DoG (nested CV)"): see the functions below.

# Report targets s_T is compared with (``report.py``).
QUERIES_SCORED = "queries scored"
COVERAGE = "nugget coverage"
COVERAGE_WEIGHTED = "nugget coverage (weighted)"


def missing_row(score: str, value: float) -> str:
    """``"{score}: missing (scored {value})"``: the judged queries without the score."""
    return f"{score}: missing (scored {value:g})"


def left_out_row(score: str) -> str:
    """``"{score}: left out"``: the judged queries the score is not measured
    on (no final line, no value, or no headline score)."""
    return f"{score}: left out"


def auroc_row(score: str) -> str:
    """``"{score} AUROC"``."""
    return f"{score} AUROC"


def prr_row(score: str) -> str:
    """``"{score} PRR"``."""
    return f"{score} PRR"


def brier_row(score: str) -> str:
    """``"{score} Brier"``."""
    return f"{score} Brier"


def ece_row(score: str) -> str:
    """``"{score} ECE"``."""
    return f"{score} ECE"


def tau_vs(target: str) -> str:
    """``"s_T tau-b vs {target}"``."""
    return f"s_T tau-b vs {target}"


def brier_vs(target: str) -> str:
    """``"s_T Brier vs {target}"``."""
    return f"s_T Brier vs {target}"


def _scores(rows: List[Row]) -> List[str]:
    """The labels of the scores with an AUROC row, in row order."""
    suffix = auroc_row("")
    return [r.metric[:-len(suffix)] for r in rows if r.group == GROUP and r.metric.endswith(suffix)]


def run_log_line(rows: List[Row]) -> Optional[str]:
    """A uq run's line: each score's AUROC, PRR, Brier and ECE (Brier and ECE when
    it has them; QA; with its missing
    and left-out counts when it has them), or s_T against nugget coverage
    (reports); None without either."""
    labels = _scores(rows)
    if labels:
        parts = []
        for label in labels:
            missing = next((r for r in rows if r.group == GROUP and r.metric.startswith(f"{label}: missing")), None)
            left_out = get(rows, GROUP, left_out_row(label))
            # A ranking-only score (``Score.probability`` False) has no Brier/ECE row.
            calibration = (f" Brier {val(rows, GROUP, brier_row(label))} ECE {ci(rows, GROUP, ece_row(label))}"
                           if get(rows, GROUP, brier_row(label)) else "")
            parts.append(f"{label} AUROC {ci(rows, GROUP, auroc_row(label))}"
                         f" PRR {ci(rows, GROUP, prr_row(label))}{calibration}"
                         f" (n {n(rows, GROUP, auroc_row(label))}"
                         + (f", missing {val(rows, GROUP, missing.metric)}" if missing else "")
                         + (f", left out {val(rows, GROUP, left_out_row(label))}" if left_out else "") + ")")
        return "uncertainty  " + " | ".join(parts)
    if get(rows, GROUP, tau_vs(COVERAGE)):
        return (f"uncertainty  s_T tau-b vs coverage {ci(rows, GROUP, tau_vs(COVERAGE))}"
                f" Brier {val(rows, GROUP, brier_vs(COVERAGE))}"
                f" (n {val(rows, GROUP, QUERIES_SCORED)})")
    return None


def cost_log_line(rows: List[Row]) -> Optional[str]:
    """``cost         tokens 23102 | calls 26.4 (n 188)``; None without a cost row."""
    if not get(rows, COST_GROUP, TOKENS):
        return None
    return (f"cost         tokens {val(rows, COST_GROUP, TOKENS, 0)}"
            f" | calls {val(rows, COST_GROUP, CALLS, 1)}"
            f" (n {n(rows, COST_GROUP, TOKENS)})")
