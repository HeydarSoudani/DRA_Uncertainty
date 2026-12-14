"""The confidence the agent states in its final answer: read
(:func:`verbalized_confidence`) and removed (:func:`strip_stated_confidence`)
by one grammar, so what the verbalized_confidence method scores is what the
other methods are not shown.

The agents whose answer format asks for it (``OSS_FORMAT``: glm, oss) end
their answer with ``Confidence: <0-100>%``.  It is read from the saved
generation by a regex, never by the judge (``methods.verbalized_confidence``; the
evaluation scores a missing one as ``VerbalizedConfidenceUQ.scores``' ``missing``).

Reading rules:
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

Removal (a method that reads the agent's response, the confidence it
states left out: decision 2026-12-11; a confidence the agent drafts in its
reasoning is part of the reasoning and stays):
* every confidence the reading rules accept, not only the last: when its
  label starts a line (after spaces, emphasis, a heading or quote mark or a
  list dash), the lines from the label's to the value's, the rest of the
  value's line with them ("Confidence: 0% - not found"); inside a line
  ("Exact Answer: 1 Confidence: 100%"), the label and the value only, with
  the brackets around both ("Roshan. (Confidence: 65%)");
* a line starting with a ``Confidence:`` label whose value is no number
  ("Confidence: high"), the line;
* a line that is a ``Confidence`` label only (a heading), with the first
  non-empty line after it when that line is a short value (a digit, "%"
  or a level word: "**Confidence**", blank line, "95 %"; "*Low (30 %)*"),
  both lines; these the reader does not read (removal is the wider of the
  two: a stated confidence it misses is still not shown).
"""

import re
from typing import List, Optional, Tuple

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


# What may stand before a label that starts its line.
_LINE_LEAD = re.compile(r"[\s>#*_-]*")
# A closing bracket and emphasis after a value inside a line.
_VALUE_TAIL = re.compile(r"[^\S\n]*[\])]?[*_]*")
# An opening bracket right before a label inside a line.
_OPEN_BEFORE = re.compile(r"[^\S\n]*[(\[][^\S\n]*$")
# A line starting with a ``Confidence:`` label, whatever its value.
_LABEL_LINE = re.compile(r"^[ \t>*#_-]*confidence[*_ \t]*:.*(?:\n|$)", re.IGNORECASE | re.MULTILINE)
# A line that is a ``Confidence`` label only, then the first non-empty line.
_HEADING = re.compile(r"^[ \t>#*_-]*confidence[*_ \t]*:?[*_ \t]*\n(?:[ \t]*\n)*(?P<value>[^\n]*)(?:\n|$)",
                      re.IGNORECASE | re.MULTILINE)
# A short value line after a heading: a digit, "%" or a level word.
_LEVEL = re.compile(r"\d|%|\b(?:low|medium|moderate|high|very|certain|uncertain|unknown|none)\b", re.IGNORECASE)
_MAX_VALUE_WORDS = 8


def _span(text: str, m: "re.Match") -> Tuple[int, int]:
    """The span of *text* that the accepted match *m* removes (module docstring)."""
    line_start = text.rfind("\n", 0, m.start()) + 1
    if _LINE_LEAD.fullmatch(text, line_start, m.start()):
        line_end = text.find("\n", m.end())
        return line_start, len(text) if line_end < 0 else line_end + 1
    start, end = m.start(), _VALUE_TAIL.match(text, m.end()).end()
    if re.search(r"[\])]", text[m.end():end]):
        opening = _OPEN_BEFORE.search(text, line_start, start)
        if opening:
            start = opening.start()
    return start, end


def _heading(m: "re.Match") -> str:
    """The text left of a ``Confidence`` heading match *m*: nothing when
    its next non-empty line is a short value, else that line."""
    value = m.group("value")
    if value.strip() and len(value.split()) <= _MAX_VALUE_WORDS and _LEVEL.search(value):
        return ""
    return m.group(0)[m.start("value") - m.start():]


def strip_stated_confidence(generation: str) -> Tuple[str, int]:
    """*generation* without the confidence it states (module docstring), and
    how many confidences were removed."""
    text = generation or ""
    spans: List[Tuple[int, int]] = []
    for m in _CONFIDENCE.finditer(text):
        if _accepted(m):
            start, end = _span(text, m)
            if spans and start < spans[-1][1]:
                spans[-1] = (spans[-1][0], max(end, spans[-1][1]))
            else:
                spans.append((start, end))
    for start, end in reversed(spans):
        text = text[:start] + text[end:]
    text, n_headings = _HEADING.subn(_heading, text)
    text, n_lines = _LABEL_LINE.subn("", text)
    removed = len(spans) + n_headings + n_lines
    if removed:
        text = re.sub(r"\n{3,}", "\n\n", text).rstrip()
    return text, removed
