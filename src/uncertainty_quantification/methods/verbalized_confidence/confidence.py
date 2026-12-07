"""The agent's own (verbalized) confidence in its final answer.

The agents whose answer format asks for it (``OSS_FORMAT``: glm, oss) end
their answer with ``Confidence: <0-100>%``.  It is read from the saved
generation by a regex, never by the judge (``method.VerbalizedConfidenceUQ``; the
evaluation scores a missing one as ``VerbalizedConfidenceUQ.scores``' ``missing``).

Rules:
* the last confidence outside the References block counts; markdown
  emphasis and an approximation sign ("~85 %") are accepted;
* a value with "%" (or "/100") is a confidence wherever it stands: after
  "Confidence:" on the same line or the next one, on the line after a
  "Confidence" heading without a colon, or on the same line after an
  emphasized label without a colon ("**Confidence** 65 %",
  "__Confidence__ 65 %"), whatever text follows it ("Confidence: 0% - not
  found", "Confidence: 60%</think>"); a plain label followed by spaces is
  prose, not a confidence ("Confidence (95% CI) unclear", "Confidence 65 %");
* the value may stand in brackets or parentheses ("[90 %]", "(0.8)");
* a value without "%" counts only after "Confidence:" on the same line and
  must end the value ("Confidence: 3 sources agree" is none); a value of
  at most 1 ("0.85", "1") is a fraction, any other value a percent;
* a generation without a confidence has none (None).
"""

import re
from typing import Optional

from utils.citations import strip_references

# The label with its emphasis, then a colon (the value on the same line or
# the next), a line break (a heading without a colon: the value on the next
# line) or spaces (an emphasized label without a colon: the value on the same
# line; checked below), then the value, maybe in brackets; the rest of the
# line is looked at, not consumed, so the check below can read it.
_CONFIDENCE = re.compile(
    r"(?<!\w)(?P<lead>[*_]*)Confidence(?P<trail>[*_]*)"
    r"(?P<sep>[^\S\n]*:[^\S\n]*[*_]*[^\S\n]*\n?|[^\S\n]*\n|[^\S\n]+)"
    r"[^\S\n]*[*_]*[^\S\n]*[\[(]?[^\S\n]*"
    r"(?:~|≈|about|approximately|approx\.?)?[^\S\n]*"
    r"(?P<value>\d+(?:\.\d+)?)[^\S\n]*(?P<percent>%|/[^\S\n]*100)?"
    r"(?=(?P<rest>[^\n]*))",
    re.IGNORECASE)

# What may follow a value without "%": a closing bracket, emphasis, then the
# end of the line or a punctuation mark.
_PLAIN_VALUE_END = re.compile(r"[^\S\n]*[\])]?[*_]*[^\S\n]*(?:[.;,(]|$)")


def _accepted(m: "re.Match") -> bool:
    """Whether the match *m* is a confidence (module docstring)."""
    sep = m.group("sep")
    if ":" not in sep and "\n" not in sep and not (m.group("lead") and m.group("trail")):
        # Spaces only after a plain label: prose ("Confidence (95% CI) ...").
        return False
    if m.group("percent"):
        return True
    return ":" in sep and "\n" not in sep and bool(_PLAIN_VALUE_END.match(m.group("rest")))


def verbalized_confidence(generation: str) -> Optional[float]:
    """The confidence the generation states, in [0, 1], or None."""
    found = [m for m in _CONFIDENCE.finditer(strip_references(generation or "")) if _accepted(m)]
    if not found:
        return None
    value, percent = found[-1].group("value"), found[-1].group("percent")
    if not percent and float(value) <= 1.0:
        return float(value)
    return max(0.0, min(100.0, float(value))) / 100.0
