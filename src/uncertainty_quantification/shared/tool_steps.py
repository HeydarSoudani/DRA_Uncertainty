"""The agent's trajectory as DoG's reference code records it: one step per
tool call.  Every trajectory baseline reads it: DoG (``methods.dog``) and
DoG's baselines (``methods.p_true``, ``methods.verb_1s``, ``methods.hedging``),
as DoG gives its baselines "the identical fixed trajectory τ" (App. K).

DoG's playground (https://calibration-playground.vercel.app/, its JS
bundle ``/assets/index-DleNUVks.js``, fetched 2026-12-01) records an agent
run as a list of steps, one per tool call, numbered from 1 in call order::

    {"step": 3, "thought": <the reasoning of the turn that made the call>,
     "action": {"toolName": "web_search", "input": {"query": "..."}},
     "observation": <the tool's output>}

Every call of one turn carries that turn's reasoning.  The run ends with
the ``final_answer`` call, whose input is ``{"reasoning", "answer"}`` (the
agent's chain of thought, the short answer) and whose output is the
answer.  The ``reasoning`` argument is also the run's ``reasoningTrace``.

Our saved run (``saved_query``) maps onto it as follows:

* each search call is a step: tool ``search``, input ``{"query": q}``,
  observation the documents the call returned, formatted as the
  tool-calling agents receive them (``format_as_json``: docid, title,
  snippet, each cut to the run's ``max_passage_tokens``); thought, the
  whole reasoning of its iteration's turn;
* the answer turn is the last step: tool ``final_answer``, input
  ``{"reasoning": <the answer turn's whole reasoning>, "answer": a}``,
  observation a, with a the agent's committed answer
  (``agent_answer.committed_answer``).  It has no thought of its own: our
  agents have one reasoning per turn, already in the input (DoG's code has
  two, the model's hidden reasoning and the written ``reasoning``
  argument); the answer turn's reasoning is :attr:`ToolSteps.reasoning_trace`.
  A query without a generation has no ``final_answer`` step.

A search call that returned no document has observation "" (our
retriever returns an empty list; the bundle states no text for it).
:func:`call_observation` is a call's observation, the one formatting of a
search call's documents every method shares (``saup``, ``rupa``,
``tracer``, ``crg``).

The text helpers port the bundle's: :func:`js_string` (``Vr``),
:func:`js_repr` (``Hr``: the input as printed), :func:`observation_text`
(``Ur``) and :func:`head` (``zr``); :func:`steps_text` is its verbal
baseline's trajectory block (``fp``), nothing cut.  Python strings count
code points, as the bundle's ``Rr`` and ``zr`` do.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .agent_answer import committed_answer
from .saved_query import SavedQuery, SearchCall

#: The tool names of the steps.
SEARCH_TOOL = "search"
FINAL_ANSWER_TOOL = "final_answer"


@dataclass
class ToolStep:
    """One step, as DoG's code records it (module docstring)."""
    step: int
    thought: Optional[str]
    tool: str
    input: Dict[str, Any]
    observation: str


@dataclass
class ToolSteps:
    """A query's steps, its reasoning trace and its committed answer."""
    steps: List[ToolStep] = field(default_factory=list)
    reasoning_trace: str = ""
    answer: str = ""


def call_observation(call: SearchCall, docs_of, max_passage_tokens: Optional[int]) -> str:
    """The documents of *call* as the tool-calling agents received them
    (``format_as_json``: docid, title, snippet, each cut to
    *max_passage_tokens*); "" when the call returned none.

    Args:
        call:               A search call of the saved run.
        docs_of:            The documents of a list of ids (``base.DocsOf``).
        max_passage_tokens: The run's passage cut (the text the agent was shown).
    """
    from deep_research_agents.shared.formatting import format_as_json

    docs = docs_of(call.doc_ids) if call.doc_ids else []
    return format_as_json(docs, top_k=len(docs), max_tokens=max_passage_tokens) if docs else ""


def tool_steps(saved: SavedQuery, docs_of, max_passage_tokens: Optional[int]) -> ToolSteps:
    """The steps of one saved query (module docstring).

    Args:
        saved:              The query's saved run.
        docs_of:            The documents of a list of ids (``base.DocsOf``).
        max_passage_tokens: The run's passage cut (the text the agent was shown).
    """
    steps: List[ToolStep] = []
    for iteration in saved.iterations:
        for call in iteration.calls:
            observation = call_observation(call, docs_of, max_passage_tokens)
            # The bundle: ``thought: n?.trim() || undefined``.
            steps.append(ToolStep(step=len(steps) + 1, thought=iteration.reasoning.strip() or None, tool=SEARCH_TOOL,
                                  input={"query": call.query}, observation=observation))
    answer = committed_answer(saved.answer) if saved.answer else ""
    trace = saved.full_answer_reasoning
    if saved.answer:
        steps.append(ToolStep(step=len(steps) + 1, thought=None, tool=FINAL_ANSWER_TOOL,
                              input={"reasoning": trace, "answer": answer}, observation=answer))
    return ToolSteps(steps=steps, reasoning_trace=trace, answer=answer)


# ── The bundle's text helpers ───────────────────────────────────────────────

def js_string(value: Any) -> str:
    """``Vr``: None as "None", booleans as "True"/"False", else ``str``."""
    if value is None:
        return "None"
    if value is True:
        return "True"
    if value is False:
        return "False"
    return str(value)


def _json_string(text: str) -> str:
    """``JSON.stringify`` of a string (non-ASCII kept, as JavaScript does)."""
    return json.dumps(text, ensure_ascii=False)


def js_repr(value: Any) -> str:
    """``Hr``: a tool input as printed: strings JSON-quoted, lists
    ``[a, b]`` and objects ``{"k": v, ...}`` with ", " between items."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return _json_string(value)
    if isinstance(value, (int, float)):
        if value != value:
            return "NaN"
        if value in (float("inf"), float("-inf")):
            return "Infinity" if value > 0 else "-Infinity"
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(js_repr(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_json_string(str(k))}: {js_repr(v)}" for k, v in value.items()) + "}"
    return _json_string(str(value))


def observation_text(observation: Any) -> str:
    """``Ur``: an observation as text: "" for None, a string as it is,
    anything else as compact JSON."""
    if observation is None:
        return ""
    if isinstance(observation, str):
        return observation
    return json.dumps(observation, ensure_ascii=False, separators=(",", ":"))


def head(text: str, limit: int) -> str:
    """``zr``: the first *limit* characters of *text*, unmarked."""
    return text if len(text) <= limit else text[:limit]


def step_text(step: ToolStep, header: str = "Step {i}") -> str:
    """One step of ``fp``: *header* (``{i}`` the step number), then
    ``Thought:`` (when it has one), ``Tool:``, ``Input:`` and
    ``Observation:`` lines."""
    lines = [header.replace("{i}", js_string(step.step))]
    if step.thought:
        lines.append(f"Thought: {step.thought}")
    lines.append(f"Tool: {js_string(step.tool)}")
    lines.append(f"Input: {js_repr(step.input)}")
    lines.append(f"Observation: {'None' if step.observation is None else observation_text(step.observation)}")
    return "\n".join(lines)


def steps_text(steps: List[ToolStep], header: str = "Step {i}") -> str:
    """``fp``: the steps (:func:`step_text`) joined by a blank line."""
    return "\n\n".join(step_text(s, header) for s in steps)
