"""The agent's trajectory as CRG renders it: ``render_trajectory`` and
``condense_uncited_action_steps`` of megagonlabs/crg_ce
``utils/openhands_trajectory.py``, with ``summarize_action`` /
``summarize_observation`` of ``graph/graph_generators/gsn/event_summarizers.py``
(see ``NOTICE.md``), ported for our saved runs.

CRG reads OpenHands conversations: each tool call is an action step,
numbered from 1; the calls of one model response share one message, whose
visible text is its content; each call has an observation.  Rendered::

    <action step=3>                      (one call)
    <content>
    {the message's text, or <empty>}
    </content>
    <tool_calls>
    search({"query": "..."}) [id=tool_call_0003]
    </tool_calls>
    </action>

    <action steps=4,5>                   (two calls of one response)
    <content>...</content>
    <tool_calls>
    <tool_call step=4>
    search({...}) [id=tool_call_0004]
    </tool_call>
    ...
    </tool_calls>
    </action>

    <observation step=3 tool_call_id=tool_call_0003>
    <content>
    {the tool's output}
    </content>
    </observation>

messages joined by a blank line, each content or call cut to 50,000
characters ("[Output truncated for length.]").  The system and user
messages are left out (the task is given apart, ``<users_task>``).

Our saved run maps onto it: one response per search iteration, one call
``search({"query": q})`` per search, its observation the documents it
returned as the tool-calling agents read them (``format_as_json``); the
answer turn last, a ``finish({"message": <the agent's generation>})`` call
(OpenHands agents end with ``finish``) whose observation is the message,
the confidence the generation states left out (:func:`finish_message`;
one drafted in the turn's reasoning stays, as all reasoning does).
A response's content is the turn's whole reasoning: our agents' reasoning
is their only narration (OpenHands shows a response's visible text, not its
hidden reasoning; decision 2026-12-01).

Condensed (the leaf confidence prompts): the actions and observations of
uncited steps become::

    <summarized_action step=N>
    Tool: search
    Arguments: {"query": "..."}
    </summarized_action>

    <summarized_observation step=N>
    Tool: search
    Result: {the output's first 300 characters}...
    </summarized_observation>

A response keeps its content only when its first call is cited (OpenHands
holds a response's text on its first action).  The kept calls' ids are
numbered again in call order (``remap_tool_call_ids`` runs on the condensed
messages: ``tool_call_0001`` is the first cited call), while the step tags
keep the steps' numbers; in the full render the two agree.
"""

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from ...shared.saved_query import SavedQuery
from ...shared.stated_confidence import strip_stated_confidence
from ...shared.tool_steps import SEARCH_TOOL, call_observation

MAX_RENDERED_EVENT_CONTENT_CHARS = 50_000
TRUNCATED_CONTENT_NOTE = "\n\n[Output truncated for length.]"
GENERIC_SUMMARY_CHARS = 300

FINISH_TOOL = "finish"


@dataclass
class Call:
    """One action step: its number, tool, raw JSON arguments and output."""
    step: int
    name: str
    arguments: str
    observation: str


@dataclass
class Response:
    """One model response: its visible text and its calls."""
    content: str
    calls: List[Call] = field(default_factory=list)


def finish_message(saved: SavedQuery) -> Tuple[str, int]:
    """The ``finish`` call's message: the agent's generation without the
    confidence it states (``shared.stated_confidence``), and how many
    confidences were removed."""
    return strip_stated_confidence(saved.answer or "")


def responses(saved: SavedQuery, docs_of, max_passage_tokens: Optional[int]) -> List[Response]:
    """The responses of one saved query (module docstring)."""
    out: List[Response] = []
    step = 0
    for iteration in saved.iterations:
        r = Response(content=iteration.reasoning)
        for call in iteration.calls:
            step += 1
            r.calls.append(Call(step=step, name=SEARCH_TOOL,
                                arguments=json.dumps({"query": call.query}, ensure_ascii=False),
                                observation=call_observation(call, docs_of, max_passage_tokens)))
        if r.calls:
            out.append(r)
    if saved.answer:
        step += 1
        message, _ = finish_message(saved)
        out.append(Response(content=saved.full_answer_reasoning,
                            calls=[Call(step=step, name=FINISH_TOOL,
                                        arguments=json.dumps({"message": message}, ensure_ascii=False),
                                        observation=message)]))
    return out


def _truncate(content: str) -> str:
    """``_truncate_rendered_event_content``."""
    if len(content) <= MAX_RENDERED_EVENT_CONTENT_CHARS:
        return content
    return content[:MAX_RENDERED_EVENT_CONTENT_CHARS - len(TRUNCATED_CONTENT_NOTE)].rstrip() + TRUNCATED_CONTENT_NOTE


def _call_ids(calls: List[Call]) -> Dict[int, str]:
    """``remap_tool_call_ids``: short ids of the rendered calls, in call
    order (by step)."""
    return {c.step: f"tool_call_{i:04d}" for i, c in enumerate(calls, 1)}


def _render_call(call: Call, ids: Dict[int, str]) -> str:
    """``_render_tool_call``."""
    return f"{call.name}({_truncate(call.arguments)}) [id={ids[call.step]}]"


def _action(content: str, calls: List[Call], ids: Dict[int, str]) -> str:
    text = _truncate(content.strip() or "<empty>")
    if len(calls) == 1:
        head, rendered = f"<action step={calls[0].step}>", _render_call(calls[0], ids)
    else:
        head = f"<action steps={','.join(str(c.step) for c in calls)}>"
        rendered = "\n".join(f"<tool_call step={c.step}>\n{_render_call(c, ids)}\n</tool_call>" for c in calls)
    return f"{head}\n<content>\n{text}\n</content>\n<tool_calls>\n{rendered}\n</tool_calls>\n</action>"


def _observation(call: Call, ids: Dict[int, str]) -> str:
    text = _truncate(call.observation.strip() or "<empty>")
    return (f"<observation step={call.step} tool_call_id={ids[call.step]}>\n"
            f"<content>\n{text}\n</content>\n</observation>")


def _summarized_action(call: Call) -> str:
    """``summarize_action`` (no tool of ours has its own summarizer)."""
    return f"<summarized_action step={call.step}>\nTool: {call.name}\nArguments: {call.arguments}\n</summarized_action>"


def _summarized_observation(call: Call) -> str:
    """``summarize_observation``: the generic fallback."""
    text = call.observation.strip()
    result = text if len(text) <= GENERIC_SUMMARY_CHARS else f"{text[:GENERIC_SUMMARY_CHARS].rstrip()}..."
    return f"<summarized_observation step={call.step}>\nTool: {call.name}\nResult: {result}\n</summarized_observation>"


def render(rs: List[Response], cited: Optional[Set[int]] = None) -> str:
    """``render_trajectory``; with *cited*, the steps outside it condensed
    (``condense_uncited_action_steps``)."""
    parts: List[str] = []
    ids = _call_ids([c for r in rs for c in r.calls if cited is None or c.step in cited])
    for r in rs:
        if cited is None:
            parts.append(_action(r.content, r.calls, ids))
            parts.extend(_observation(c, ids) for c in r.calls)
            continue
        # The response's actions in order: a run of kept calls is one action
        # message (its text only when it starts the response), an uncited
        # call a summary.
        run: List[Call] = []
        run_has_text = False
        for i, c in enumerate(r.calls):
            if c.step in cited:
                if not run:
                    run_has_text = i == 0
                run.append(c)
            else:
                if run:
                    parts.append(_action(r.content if run_has_text else "", run, ids))
                    run = []
                parts.append(_summarized_action(c))
        if run:
            parts.append(_action(r.content if run_has_text else "", run, ids))
        for c in r.calls:
            parts.append(_observation(c, ids) if c.step in cited else _summarized_observation(c))
    return "\n\n".join(parts)


def step_count(rs: List[Response]) -> int:
    return sum(len(r.calls) for r in rs)

