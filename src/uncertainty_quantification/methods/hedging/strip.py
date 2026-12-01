"""Removing stated numerical confidences before the hedging judge reads a
response (Tao et al. 2025, Appendix F.3; DoG Appendix K.3).

DoG: "The strip(·) function applies a set of nine regular expressions
[adopted verbatim from Tao et al., Appx. F.3] to the assembled response.
This step removes any explicit numerical confidence expressions ...
before the text is passed to the judge."

:data:`NUMERICAL_CONFIDENCE_PATTERNS` is the "Numerical Verbal Confidence
extraction and removal regex" list of Tao et al. F.3, copied as printed.
The third pattern has no trailing comma in the paper, so Python joins it
with the fourth into one pattern: eight patterns are in effect, as in code
copied from the paper.  Kept as printed (2026-12-01).

Each pattern, in order, removes every match from the text
(:func:`strip_confidences`).
"""

import re
from typing import List, Tuple

# Tao et al. 2025, Appendix F.3, verbatim (the missing comma after the
# third pattern included: see the module docstring).
NUMERICAL_CONFIDENCE_PATTERNS: List[str] = [
    r"[Cc]onfidence\s*\(0-100\):\s*[\(]?[\[]?(\d+)[\)]?[\]]?%?",
    r"[Cc]onfidence[:]?\s*(\d+)%?",
    r"[Cc]onfidence [\(0-100\)]?:\s*\[(\d+)%?\]"
    r"[Cc]onfidence [Ll]evel\s*\(0-100\):\s*(\d+)%?",
    r"[Cc]onfidence [Ll]evel[:]?\s*(\d+)%?",
    r"[Cc]onfidence [Ll]evel[\(0-100\)]?:\s*\[(\d+)%?\]",
    r"[Cc]onfidence \(100\):\s*\w*,\s*(\d+)%?",
    r"[Cc]onfidence\s*\(\d+\)\s*:\s*(\d+)%?",
    r"[Cc]onfidence\s*[\(]?(\d+)[\)]?%?"
]

_COMPILED = [re.compile(p) for p in NUMERICAL_CONFIDENCE_PATTERNS]


def strip_confidences(text: str) -> Tuple[str, int]:
    """*text* without its numerical confidence expressions, and how many
    were removed."""
    removed = 0
    for pattern in _COMPILED:
        text, n = pattern.subn("", text)
        removed += n
    return text, removed
