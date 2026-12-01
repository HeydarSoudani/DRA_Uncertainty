"""The confidence of a hedging judge reply (DoG Appendix K.3).

DoG: "We parse the judge's output using the following regular expression:
``[Cc]onfidence\\s*score\\s*[:=]\\s*([0-9]*\\.?[0-9]+)``.  Parsed values v
are clipped to the [0, 1] interval; any v > 1 is treated as a percentage
and divided by 100.  Parse failures, empty responses, and API exceptions
result in a missing value (ĉ = ⊥) and are dropped during evaluation,
rather than being silently mapped to 0."

The first match counts (``re.search``).
"""

import re
from typing import Optional

#: DoG Appendix K.3, verbatim.
CONFIDENCE_SCORE = re.compile(r"[Cc]onfidence\s*score\s*[:=]\s*([0-9]*\.?[0-9]+)")


def judge_confidence(reply: Optional[str]) -> Optional[float]:
    """The confidence the judge's *reply* states, in [0, 1]; None when it
    states none."""
    m = CONFIDENCE_SCORE.search(reply or "")
    if m is None:
        return None
    value = float(m.group(1))
    if value > 1.0:
        value /= 100.0
    return min(1.0, max(0.0, value))
