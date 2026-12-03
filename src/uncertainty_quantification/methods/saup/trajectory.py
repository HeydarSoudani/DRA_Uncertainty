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

:func:`step_text` is a step's ReAct text (Z_n joins the texts of steps 1..n
by a blank line); :func:`step_actions` its (query, observation) pairs, the
calls without a document left out (nothing was observed).
"""

from typing import List, Optional, Tuple

from ...base import DocsOf
from ...shared.agent_steps import SEARCH, AgentStep, answer_turn_text
from ...shared.saved_query import SavedQuery, SearchCall


def call_observation(call: SearchCall, docs_of: DocsOf, max_passage_tokens: Optional[int]) -> str:
    """The documents of *call* as the agent read them ("" when none)."""
    from deep_research_agents.shared.formatting import format_as_json

    docs = docs_of(call.doc_ids) if call.doc_ids else []
    return format_as_json(docs, top_k=len(docs), max_tokens=max_passage_tokens) if docs else ""


def step_actions(saved: SavedQuery, step: AgentStep, docs_of: DocsOf,
                 max_passage_tokens: Optional[int]) -> List[Tuple[str, str]]:
    """``(query, observation)`` of each search call of *step* that returned a
    document, in order (none for the answer step)."""
    if step.kind != SEARCH:
        return []
    pairs = [(call.query, call_observation(call, docs_of, max_passage_tokens))
             for call in saved.iterations[step.iteration].calls]
    return [(q, o) for q, o in pairs if o]


def step_text(saved: SavedQuery, step: AgentStep, docs_of: DocsOf, max_passage_tokens: Optional[int]) -> str:
    """The ReAct text of *step* (module docstring)."""
    if step.kind != SEARCH:
        return f"Thought: {answer_turn_text(saved)}"
    iteration = saved.iterations[step.iteration]
    lines = [f"Thought: {iteration.reasoning.strip()}"] if iteration.reasoning.strip() else []
    for call in iteration.calls:
        lines.append(f"Action: search[{call.query}]")
        lines.append(f"Observation: {call_observation(call, docs_of, max_passage_tokens)}")
    return "\n".join(lines)
