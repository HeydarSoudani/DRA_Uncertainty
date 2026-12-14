"""The answer the agent committed to, as the post-hoc baselines read it.

DoG (Appendix K) gives its baselines the agent's committed answer a_i (the
argument of its ``final_answer`` tool).  Our agents end with a generation
in the BrowseComp format (``Explanation: ...``, ``Exact Answer: ...``,
``Confidence: X%``); the committed answer is its ``Exact Answer`` value
(or a bare ``Answer`` heading's, the variant some answers use; an
``Exact Answer:`` inside a line when the generation is one line).  A
generation without such a label (a refusal, a tool call or narration as the
final text) is its own answer, without the References section the pipeline
appends.  The answer never carries the confidence the agent states
(``stated_confidence.strip_stated_confidence``: "Roshan. (Confidence: 65%)",
or a generation without labels that ends with its confidence).

DoG's P(True) shows "up to five unique final_answer candidates" of τ as
brainstormed ideas.  An agent of ours commits to one answer per
trajectory, so its candidates are that one answer
(:func:`answer_candidates`).
"""

import re
from typing import List, Optional

from utils.citations import strip_references

from .saved_query import SavedQuery
from .stated_confidence import strip_stated_confidence

#: Candidates shown at most (DoG Appendix K.1).
MAX_CANDIDATES = 5

# An answer label line: "Exact Answer" (or a bare "Answer"), with markdown
# emphasis or a heading mark, then a colon and the value on the line, or
# nothing (the value on the next non-empty line).
_LABEL = re.compile(r"^[\s*_#>-]*(?P<exact>exact\s+)?answer[*_\s]*(?::(?P<value>.*))?$", re.IGNORECASE)
# An "Exact Answer:" inside a line, its value up to a "Confidence:" label
# on the same line or the line's end.
_INLINE_EXACT = re.compile(
    r"exact\s+answer[*_]*[^\S\n]*:[^\S\n]*(?P<value>[^\n]*?)(?=[^\S\n]*[*_]*confidence[*_]*[^\S\n]*:|[^\S\n]*$)",
    re.IGNORECASE | re.MULTILINE)
# Markdown emphasis and spaces around a value.
_EMPHASIS = " \t*_\u202f\u00a0"


def _labelled_values(text: str, exact: bool) -> List[str]:
    """The non-empty values of the answer labels of *text* (``Exact Answer``
    ones when *exact*, bare ``Answer`` ones otherwise), in order."""
    lines = text.split("\n")
    values = []
    for i, line in enumerate(lines):
        m = _LABEL.match(line)
        if not m or bool(m.group("exact")) != exact:
            continue
        value = (m.group("value") or "").strip(_EMPHASIS)
        if not value:
            value = next((ln.strip(_EMPHASIS) for ln in lines[i + 1:] if ln.strip(_EMPHASIS)), "")
        if value:
            values.append(value)
    return values


def _inline_exact_values(text: str) -> List[str]:
    """The non-empty values of the ``Exact Answer:`` labels of *text* that
    stand inside a line (a generation written on one line), each up to a
    following ``Confidence:`` label or the line's end, in order."""
    return [v for v in (m.group("value").strip(_EMPHASIS) for m in _INLINE_EXACT.finditer(text)) if v]


def committed_answer(generation: Optional[str]) -> str:
    """The answer of *generation*: the value of its last ``Exact Answer``
    label starting a line, on the label's line or the next; else of its
    last ``Exact Answer:`` inside a line; else of its last bare ``Answer``
    label starting a line; else the generation without References (""
    when empty); the confidence it states left out."""
    text = strip_references(generation or "")
    values = (_labelled_values(text, exact=True) or _inline_exact_values(text)
              or _labelled_values(text, exact=False))
    answer, removed = strip_stated_confidence(values[-1] if values else text)
    return answer.strip(_EMPHASIS) if removed else answer


def answer_candidates(saved: SavedQuery) -> List[str]:
    """The unique committed answers of the trajectory, at most
    :data:`MAX_CANDIDATES` (one: the agent commits once)."""
    answer = committed_answer(saved.answer)
    return [answer][:MAX_CANDIDATES] if answer else []
