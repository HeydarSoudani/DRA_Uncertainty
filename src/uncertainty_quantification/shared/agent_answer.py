"""The answer the agent committed to, as the post-hoc baselines read it.

DoG (Appendix K) gives its baselines the agent's committed answer a_i (the
argument of its ``final_answer`` tool).  Our agents end with a generation
in the BrowseComp format (``Explanation: ...``, ``Exact Answer: ...``,
``Confidence: X%``); the committed answer is its ``Exact Answer`` value
(or a bare ``Answer`` heading's, the variant some answers use).  A
generation without such a label (a refusal, a tool call or narration as the
final text) is its own answer, without the References section the pipeline
appends.

DoG's P(True) shows "up to five unique final_answer candidates" of τ as
brainstormed ideas.  An agent of ours commits to one answer per
trajectory, so its candidates are that one answer
(:func:`answer_candidates`).
"""

import re
from typing import List, Optional

from utils.citations import strip_references

from .saved_query import SavedQuery

#: Candidates shown at most (DoG Appendix K.1).
MAX_CANDIDATES = 5

# An answer label line: "Exact Answer" (or a bare "Answer"), with markdown
# emphasis or a heading mark, then a colon and the value on the line, or
# nothing (the value on the next non-empty line).
_LABEL = re.compile(r"^[\s*_#>-]*(?P<exact>exact\s+)?answer[*_\s]*(?::(?P<value>.*))?$", re.IGNORECASE)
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


def committed_answer(generation: Optional[str]) -> str:
    """The answer of *generation*: the value of its last ``Exact Answer``
    label (else of its last bare ``Answer`` label), on the label's line or
    the next; else the generation without References ("" when empty)."""
    text = strip_references(generation or "")
    values = _labelled_values(text, exact=True) or _labelled_values(text, exact=False)
    return values[-1] if values else text


def answer_candidates(saved: SavedQuery) -> List[str]:
    """The unique committed answers of the trajectory, at most
    :data:`MAX_CANDIDATES` (one: the agent commits once)."""
    answer = committed_answer(saved.answer)
    return [answer][:MAX_CANDIDATES] if answer else []
