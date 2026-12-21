"""The rules of an SFT sample: which of the teacher's conversations the
student imitates.

A conversation is a sample when every rule holds (the first that fails is
its reason in ``stats.json``), in this order:

    no_chat          the run saved its conversation (``chat/{qid}.json``)
    forced           the teacher ended by its own answer (not the turn cap,
                     not a full context)
    not_judged       its answer was judged
    wrong            its answer was judged correct
    invalid_turn     every turn wrote one action (no turn was sent back as
                     having no action)
    no_search        it searched at least once
    repeated_search  no search query was asked twice (case and spaces ignored)
    too_many_searches  at most ``samples_prepare.max_searches`` searches (null: no cap)

The rules follow the search agent literature's filters for trajectory SFT
(format-valid, judged correct, no repeated action, a length cap); the token
length cap is stage sft's (``shared.max_seq_len``, in the student's tokens).
"""

import re
from typing import Any, Dict, List, Optional

from deep_research_agents.agents.belief_dra import parse_action
from deep_research_agents.prompts.belief_dra import INVALID_ACTION

from ..shared.runs import TeacherQuery

REASONS = ("no_chat", "forced", "not_judged", "wrong", "invalid_turn", "no_search", "repeated_search",
           "too_many_searches")

_SPACES = re.compile(r"\s+")


def search_queries(messages: List[Dict[str, Any]]) -> List[str]:
    """The search queries of the conversation's turns, in order."""
    out = []
    for m in messages:
        if m["role"] == "assistant":
            kind, value, _ = parse_action(m.get("content") or "")
            if kind == "search":
                out.append(value)
    return out


def _normal(query: str) -> str:
    return _SPACES.sub(" ", query).strip().lower()


def reject_reason(query: TeacherQuery, max_searches: Optional[int]) -> Optional[str]:
    """The first rule *query* fails (None: it is a sample)."""
    if not query.messages:
        return "no_chat"
    if query.ended != "answer":
        return "forced"
    if query.y is None:
        return "not_judged"
    if not query.y:
        return "wrong"
    if any(m["role"] == "user" and INVALID_ACTION in (m.get("content") or "") for m in query.messages):
        return "invalid_turn"
    searches = [_normal(q) for q in search_queries(query.messages)]
    if not searches:
        return "no_search"
    if len(set(searches)) < len(searches):
        return "repeated_search"
    if max_searches is not None and len(searches) > max_searches:
        return "too_many_searches"
    return None
