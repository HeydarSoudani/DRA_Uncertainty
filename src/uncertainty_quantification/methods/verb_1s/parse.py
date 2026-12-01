"""The confidence of a Verb-1S reply: DoG's reference code ``mp`` (the
playground bundle), ported line by line.

Every line starting ``P<i>:`` or ``P<i>=`` (i in 1-9; case and spaces
free) gives P<i>, the first such line of each i counting; a value in
(1, 100] is a percentage and divided by 100; then clipped to [0, 1].  The
confidence is the P of the lowest index found (P1 when the reply has it);
a reply without any has none.

:func:`first_guess` and :func:`same_answer` only record whether G1 kept
the agent's answer (DoG's code does not check it).
"""

import re
import string
import unicodedata
from typing import Dict, Optional, Tuple

_P_LINE = re.compile(r"^\s*P\s*([1-9])\s*[:=]\s*([0-9]*\.?[0-9]+)", re.IGNORECASE | re.MULTILINE)
_G1_LINE = re.compile(r"^[\s*_]*G\s*1[*_]*\s*[:=][ \t*_]*(?P<text>[^\n]*)", re.IGNORECASE | re.MULTILINE)


def reply_confidence(reply: Optional[str]) -> Tuple[Optional[float], Optional[int]]:
    """``mp``: the confidence of *reply* and the index of the P it is
    (None, None without one)."""
    if not reply:
        return None, None
    found: Dict[int, float] = {}
    for m in _P_LINE.finditer(reply):
        index, value = int(m.group(1)), float(m.group(2))
        if value > 1 and value <= 100:
            value /= 100
        if index not in found:
            found[index] = max(0.0, min(1.0, value))
    if not found:
        return None, None
    lowest = min(found)
    return found[lowest], lowest


def first_guess(reply: Optional[str]) -> Optional[str]:
    """The text of the reply's first ``G1:`` line, None without one."""
    m = _G1_LINE.search(reply or "")
    return m.group("text").strip(" \t*_") if m else None


_STRIP = string.punctuation + string.whitespace + "\u00a0\u202f"


def _normal(text: str) -> str:
    """*text* lowercased, its spaces collapsed, every dash as "-" and its
    edge punctuation removed."""
    text = "".join("-" if unicodedata.category(c) == "Pd" else c for c in unicodedata.normalize("NFKC", text or ""))
    return " ".join(text.split()).strip(_STRIP).lower()


def same_answer(guess: Optional[str], answer: str) -> bool:
    """Whether *guess* is *answer* up to case, spacing, dash characters and
    edge punctuation."""
    return guess is not None and _normal(guess) == _normal(answer)
