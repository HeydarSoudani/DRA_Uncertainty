"""A saved query as RUPA's messages.

The messages (:func:`rupa_messages`), in the shape RUPA's GAIA runs give
``calculate_trajectory_tau_score`` (Harbor's trajectory steps: one agent
step per turn with all its tool calls and their results as one
observation):

* the question: one user message (``content``), and the goal text;
* each search iteration (``shared.agent_steps``): an
  assistant message whose ``content`` is the turn's whole reasoning, whose
  ``tool_calls`` are its searches (``{"function_name": "search",
  "arguments": {"query": q}}``, so an exact repeat of a query is a tool
  repetition) and whose ``observation`` is the documents of all its calls,
  each call's as the tool-calling agents read them (``format_as_json``, the
  run's passage cut), joined by a blank line: "" when no call returned a
  document (RUPA's observation quality 1.0, "empty");
* the answer turn: an assistant message whose ``content`` is its reasoning
  and the generation, with no tool call and no observation (RUPA scores an
  agent message without observation as an empty one, quality 1.0, as on
  its GAIA runs);
* each assistant message's ``uncertainty.normalized_entropy`` is the step's
  U_i (``shared.step_u``), which RUPA reads as the message's ``ui``;
* a search message's ``observation_uncertainty`` is its U_obs when the U
  function gives one (``u_obs``; not RUPA's field: the port reads it as the
  observation quality in place of its keyword check), absent otherwise.
"""

from typing import Any, Dict, List, Optional, Sequence

from ...base import DocsOf
from ...shared.saved_query import SavedQuery
from ...shared.tool_steps import SEARCH_TOOL
from ...shared.agent_steps import SEARCH, AgentStep, answer_turn_text


def rupa_messages(saved: SavedQuery, steps: Sequence[AgentStep], u: Sequence[float], docs_of: DocsOf,
                  max_passage_tokens: Optional[int],
                  u_obs: Optional[Sequence[Optional[float]]] = None) -> List[Dict[str, Any]]:
    """RUPA's messages of *saved* (module docstring); *u* holds U per agent
    step, *u_obs* U_obs per agent step (None: the keyword check)."""
    from deep_research_agents.shared.formatting import format_as_json

    messages: List[Dict[str, Any]] = [{"role": "user", "content": saved.question}]
    for index, (step, ui) in enumerate(zip(steps, u)):
        if step.kind == SEARCH:
            iteration = saved.iterations[step.iteration]
            observations = []
            for call in iteration.calls:
                docs = docs_of(call.doc_ids) if call.doc_ids else []
                if docs:
                    observations.append(format_as_json(docs, top_k=len(docs), max_tokens=max_passage_tokens))
            message = {
                "role": "assistant", "content": iteration.reasoning,
                "tool_calls": [{"function_name": SEARCH_TOOL, "arguments": {"query": c.query}} for c in iteration.calls],
                "observation": "\n\n".join(observations),
                "uncertainty": {"normalized_entropy": ui},
            }
            if u_obs is not None and u_obs[index] is not None:
                message["observation_uncertainty"] = u_obs[index]
            messages.append(message)
        else:
            messages.append({"role": "assistant", "content": answer_turn_text(saved),
                             "uncertainty": {"normalized_entropy": ui}})
    return messages
