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
  document; its ``observation_quality`` is set from that outcome, 1.0
  ("empty", as RUPA's) without a document, else 0.0 (a clean tool output),
  not from RUPA's keyword check (``ERROR_HINTS``: "error", "exception",
  "failed", ...), which documents hold as content: on 3 browsecomp_plus
  queries it marked 3 to 6 of 22 to 50 document observations a tool
  failure (2026-12-07);
* the answer turn: an assistant message whose ``content`` is its reasoning
  and the generation, with no tool call and no observation (RUPA scores an
  agent message without observation as an empty one, quality 1.0, as on
  its GAIA runs);
* each assistant message's ``uncertainty.normalized_entropy`` is the step's
  U_i (the mean -logprob of its tokens, ``methods.rupa.method``), which
  RUPA reads as the message's ``ui``.
"""

from typing import Any, Dict, List, Optional, Sequence

from ...base import DocsOf
from ...shared.saved_query import SavedQuery
from ...shared.tool_steps import SEARCH_TOOL, call_observation
from ...shared.agent_steps import SEARCH, AgentStep, answer_turn_text


def rupa_messages(saved: SavedQuery, steps: Sequence[AgentStep], u: Sequence[float], docs_of: DocsOf,
                  max_passage_tokens: Optional[int]) -> List[Dict[str, Any]]:
    """RUPA's messages of *saved* (module docstring); *u* holds U per agent
    step."""
    messages: List[Dict[str, Any]] = [{"role": "user", "content": saved.question}]
    for step, ui in zip(steps, u):
        if step.kind == SEARCH:
            iteration = saved.iterations[step.iteration]
            observations = [o for o in (call_observation(call, docs_of, max_passage_tokens)
                                        for call in iteration.calls) if o]
            message = {
                "role": "assistant", "content": iteration.reasoning,
                "tool_calls": [{"function_name": SEARCH_TOOL, "arguments": {"query": c.query}} for c in iteration.calls],
                "observation": "\n\n".join(observations),
                "observation_quality": 0.0 if observations else 1.0,
                "uncertainty": {"normalized_entropy": ui},
            }
            messages.append(message)
        else:
            messages.append({"role": "assistant", "content": answer_turn_text(saved),
                             "uncertainty": {"normalized_entropy": ui}})
    return messages
