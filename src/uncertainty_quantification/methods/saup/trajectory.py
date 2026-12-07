"""The texts of SAUP's distances, per agent step (``shared.agent_steps``).

SAUP's agent is ReAct: step n is a thought T_n, an action A_n and its
observation O_n; Z_n holds the steps up to n.  Its distances (Algorithm 1)
are D_a = Dis(Z_n, Q), the question against the trajectory up to and
including step n, and D_o = Dis(A_n, O_n), the action against its
observation (``distance``: A, Q the question, Z_n, O_n the context).

Ours, per agent step:

* a search step: its turn's whole reasoning as the thought, then per search
  call its action (``search[<query>]``) and its observation (the call's
  documents as the agent read them, ``format_as_json`` with the run's
  passage cut, as RUPA's nodes);
* the answer step: the answer turn (its reasoning and the generation) as
  the thought, no action, no observation.

:func:`step_calls` is a step's ``(query, observation)`` per search call
(``shared.tool_steps.call_observation``), built once per step;
:func:`step_text` the step's ReAct text from them (Z_n joins the texts of
steps 1..n by a blank line); :func:`step_actions` the pairs of the calls
with a document (nothing was observed by the others).
"""

from typing import List, Optional, Sequence, Tuple

from ...base import DocsOf
from ...shared.agent_steps import SEARCH, AgentStep, answer_turn_text
from ...shared.saved_query import SavedQuery
from ...shared.tool_steps import call_observation


def step_calls(saved: SavedQuery, step: AgentStep, docs_of: DocsOf,
               max_passage_tokens: Optional[int]) -> List[Tuple[str, str]]:
    """``(query, observation)`` of each search call of *step*, in order
    (the observation "" when the call returned no document; none for the
    answer step)."""
    if step.kind != SEARCH:
        return []
    return [(call.query, call_observation(call, docs_of, max_passage_tokens))
            for call in saved.iterations[step.iteration].calls]


def step_actions(calls: Sequence[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """The pairs of :func:`step_calls` whose call returned a document."""
    return [(q, o) for q, o in calls if o]


def step_text(saved: SavedQuery, step: AgentStep, calls: Sequence[Tuple[str, str]]) -> str:
    """The ReAct text of *step* (module docstring); *calls* its
    :func:`step_calls`."""
    if step.kind != SEARCH:
        return f"Thought: {answer_turn_text(saved)}"
    reasoning = saved.iterations[step.iteration].reasoning.strip()
    lines = [f"Thought: {reasoning}"] if reasoning else []
    for query, observation in calls:
        lines.append(f"Action: search[{query}]")
        lines.append(f"Observation: {observation}")
    return "\n".join(lines)
