"""The agent steps of a saved query: the unit the step uncertainty U_i is
given for (``shared.step_u``), RUPA's agent nodes (``methods.rupa.nodes``)
and SAUP's steps (``methods.saup``).

One step per search iteration, all its search calls in it (as RUPA's GAIA
runs record an agent turn: one step with every tool call of the turn and
their results as one observation), then the answer turn.  An iteration
without a call has no step (as TRACER's ``agent_messages``; the saved runs
have none).  The answer turn is a step when the query has a generation or
answer-turn reasoning (as TRACER's last message).
"""

from dataclasses import dataclass
from typing import List, Optional

from .saved_query import SavedQuery

#: The kinds of a step.
SEARCH = "search"
ANSWER = "answer"


@dataclass(frozen=True)
class AgentStep:
    """One agent step.

    Attributes:
        step:       Its number, from 1.
        kind:       :data:`SEARCH` or :data:`ANSWER`.
        iteration:  Its search iteration (index into ``SavedQuery.iterations``),
                    None for the answer turn.
        first_call: Its first search call's index among all of the query's
                    calls in order (the ``tool_steps`` step of that call is
                    ``first_call + 1``); for the answer turn, the number of calls.
        searches:   Its search calls (0 for the answer turn).
    """
    step: int
    kind: str
    iteration: Optional[int]
    first_call: int
    searches: int


def answer_turn_text(saved: SavedQuery) -> str:
    """The answer turn's text: its whole reasoning and the generation, joined
    by a blank line ("" when neither; TRACER's last message)."""
    return "\n\n".join(p.strip() for p in (saved.full_answer_reasoning, saved.answer or "") if p and p.strip())


def agent_steps(saved: SavedQuery) -> List[AgentStep]:
    """The agent steps of *saved*, in order (module docstring)."""
    steps: List[AgentStep] = []
    calls = 0
    for index, iteration in enumerate(saved.iterations):
        if not iteration.calls:
            continue
        steps.append(AgentStep(step=len(steps) + 1, kind=SEARCH, iteration=index, first_call=calls,
                               searches=len(iteration.calls)))
        calls += len(iteration.calls)
    if answer_turn_text(saved):
        steps.append(AgentStep(step=len(steps) + 1, kind=ANSWER, iteration=None, first_call=calls, searches=0))
    return steps
