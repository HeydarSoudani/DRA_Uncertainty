"""Removing stated numerical confidences before the hedging judge reads a
response (Tao et al. 2025, Appendix F.3; DoG Appendix K.3).

DoG: "The strip(·) function applies a set of nine regular expressions
[adopted verbatim from Tao et al., Appx. F.3] to the assembled response.
This step removes any explicit numerical confidence expressions ...
before the text is passed to the judge."

:data:`NUMERICAL_CONFIDENCE_PATTERNS` is the "Numerical Verbal Confidence
extraction and removal regex" list of Tao et al. F.3, copied as printed
with one change: the paper prints no comma after the third pattern, so
Python would join it with the fourth and run eight patterns; the comma is
added, so the nine patterns DoG states (K.3) run (2026-12-03).

Each pattern, in order, removes every match from the text
(:func:`strip_confidences`).
"""

import re
from typing import List, Tuple

# Tao et al. 2025, Appendix F.3, verbatim, with the comma after the third
# pattern the paper lacks (module docstring).
NUMERICAL_CONFIDENCE_PATTERNS: List[str] = [
    r"[Cc]onfidence\s*\(0-100\):\s*[\(]?[\[]?(\d+)[\)]?[\]]?%?",
    r"[Cc]onfidence[:]?\s*(\d+)%?",
    r"[Cc]onfidence [\(0-100\)]?:\s*\[(\d+)%?\]",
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
