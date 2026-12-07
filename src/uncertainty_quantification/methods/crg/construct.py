"""CRG's graph construction: ``AgenticGSNGraphGenerator.generate_graph`` of
megagonlabs/crg_ce ``graph/graph_generators/gsn/agentic_gsn_graph_generator.py``
(see ``NOTICE.md``), ported from its OpenHands conversation to a tool loop
on our client (``complete_tool_turn``), with OpenHands' handling of a
response (SDK 1.31.0: ``agent/agent.py``, ``agent/response_dispatch.py``).

Phase 1, the claim tree: the system prompt and the decomposition
instruction, the tools ``divide_and_conquer``, ``particularize`` (CRG's),
``finish`` and ``think`` (OpenHands' defaults); at most :data:`MAX_STEPS`
model responses (CRG: ``max_iteration_per_run = max_steps``), ended early
by a ``finish`` call, a text reply or OpenHands' stuck detection (below).
A tree of the root alone fails ("no strategy-developed goals").

Phase 2, the evidence: the evidence instruction (rendered with the tree's
leaf goals) as a new user message, the evidence tool added; one response
per attempt (``max_iteration_per_run = 1``), at most
:data:`EVIDENCE_ATTEMPTS` attempts, until a response makes a valid evidence
call (an action event: even when applying it fails, or when it comes after
``finish`` and is discarded, as in CRG, whose check is on the events); else
it fails.  A response that ends the conversation without one (a text
reply, or a ``finish`` call run) fails at the next attempt, as does a stuck
conversation: OpenHands' ``run()`` on a finished or stuck conversation
returns with no new event, and CRG raises "Evidence gathering cannot
resume after the agent finishes without a tool call".

Stuck detection (``conversation/stuck_detector.py``, on by default and
left on by CRG): before each response, the events since the last user
message (within the conversation's last 20) are checked, with the default
thresholds, for 4 identical action/observation pairs, 3 identical actions
each answered by an error, 3 agent messages in a row, or 6 actions and
observations alternating between two pairs; a stuck conversation stops
(phase 1 ends, phase 2 fails).  The events are kept as OpenHands emits
them (:class:`_Events`): per call, its action event (the response's text as
the first call's thought, the action, or none for a call that fails its
checks, then that call's error; a call discarded after ``finish`` keeps
its action event), then the results of the calls run (an observation, or
an error for "Error executing tool").

A response, as OpenHands handles it:

* with tool calls: each call is checked in order (arguments parsed, name
  looked up, malformed arguments fixed, ``security_risk`` and ``summary``
  popped, the action validated); a call that fails is answered with
  OpenHands' error ("Tool '{name}' not found. Available: [...]" or "Error
  validating tool '{name}': {e}. Parameters provided: [...]"), its
  unparseable arguments replaced in the history.  The valid calls up to the
  first ``finish`` run in order (later ones are discarded and left out of
  the history); a strategy that does not apply is answered "Error executing
  tool '{name}': {e}", the graph unchanged.  A ``finish`` call ends the
  phase.  The error replies come before the results (OpenHands emits them
  while it checks the calls, the results after running them).
* with text only: a message to the user, which ends the phase.
* with neither: OpenHands' nudge "Your last response did not include a
  function call or a message. Please use a tool to proceed with the task."
  as a user message, and the phase goes on (within its step cap).

The conversation is held by the caller's :class:`Construction`: on any
error (an API error, a prompt past the context window) the turns run so
far are there.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import ValidationError

from . import tools as t
from .graph import Graph, apply_evidence_action, apply_goal_action, render_claims_compact

#: ``max_steps`` of CRG's headline run (also the depth limit its prompt states).
MAX_STEPS = 5
#: ``AGENTIC_EVIDENCE_GATHERING_ATTEMPTS`` (``..._MAX_ITERATIONS`` is 1).
EVIDENCE_ATTEMPTS = 3
EVIDENCE_MAX_ITERATIONS = 1

#: OpenHands' ``_send_corrective_nudge``, verbatim.
NO_CONTENT_NUDGE = ("Your last response did not include a function call or a message. Please use a tool to proceed "
                    "with the task.")

#: Characters of a tool result kept in the saved transcript.
_SAVED_RESULT_CHARS = 2000

#: ``StuckDetectionThresholds`` defaults and the scan window
#: (``MAX_EVENTS_TO_SCAN_FOR_STUCK_DETECTION``).
STUCK_ACTION_OBSERVATION, STUCK_ACTION_ERROR, STUCK_MONOLOGUE, STUCK_ALTERNATING = 4, 3, 3, 6
STUCK_SCAN_EVENTS = 20

#: CRG's error when phase 2 resumes a finished (or stuck) conversation.
CANNOT_RESUME = "Evidence gathering cannot resume after the agent finishes without a tool call"


class ConstructionError(Exception):
    """The model's replies gave no usable graph (CRG raises ValueError)."""


#: An event as the stuck detector compares it: its kind first ("action",
#: "observation", "error", "agent_message", "user_message"), then the
#: fields ``_event_eq`` compares (ids left out).
Event = Tuple[Any, ...]


class _Events:
    """The conversation's events and OpenHands' ``StuckDetector.is_stuck``
    on them (module docstring)."""

    def __init__(self) -> None:
        self.events: List[Event] = []

    def add(self, *event: Any) -> None:
        self.events.append(tuple(event))

    def is_stuck(self) -> bool:
        events = self.events[-STUCK_SCAN_EVENTS:]
        users = [i for i, e in enumerate(events) if e[0] == "user_message"]
        if users:
            events = events[users[-1] + 1:]
        if len(events) < min(STUCK_ACTION_OBSERVATION, STUCK_ACTION_ERROR, STUCK_MONOLOGUE):
            return False
        needed = max(STUCK_ACTION_OBSERVATION, STUCK_ACTION_ERROR)
        actions: List[Event] = []
        observations: List[Event] = []
        for e in reversed(events):
            if e[0] == "action" and len(actions) < needed:
                actions.append(e)
            elif e[0] in ("observation", "error") and len(observations) < needed:
                observations.append(e)
            if len(actions) >= needed and len(observations) >= needed:
                break
        n = STUCK_ACTION_OBSERVATION
        if (len(actions) >= n and len(observations) >= n and all(a == actions[0] for a in actions[:n])
                and all(o == observations[0] for o in observations[:n])):
            return True
        n = STUCK_ACTION_ERROR
        if (len(actions) >= n and len(observations) >= n and all(a == actions[0] for a in actions[:n])
                and all(o[0] == "error" for o in observations[:n])):
            return True
        messages = 0
        for e in reversed(events):
            if e[0] != "agent_message":
                break
            messages += 1
        if messages >= STUCK_MONOLOGUE:
            return True
        if len(events) >= STUCK_ALTERNATING:
            n = STUCK_ALTERNATING
            actions, observations = [], []
            for e in reversed(events):
                if e[0] == "action" and len(actions) < n:
                    actions.append(e)
                elif e[0] in ("observation", "error") and len(observations) < n:
                    observations.append(e)
                if len(actions) == n and len(observations) == n:
                    break
            if (len(actions) == n and len(observations) == n
                    and all(actions[i] == actions[i + 2] for i in range(n - 2))
                    and all(observations[i] == observations[i + 2] for i in range(n - 2))):
                return True
        return False


@dataclass
class Construction:
    """The graph built and the transcript of the conversation (the caller
    holds it: what was built survives any error)."""
    graph: Graph
    turns: List[Dict[str, Any]] = field(default_factory=list)
    construction_responses: int = 0
    evidence_attempts: int = 0
    #: The phase stuck detection stopped ("construction" / "evidence"), if any.
    stuck: Optional[str] = None


@dataclass
class _Checked:
    """One call after ``Agent._get_action_event``: its action, or the error
    it is answered with, and its name and arguments as the history shows
    them (the normalized call when valid, the call as written otherwise)."""
    call: Dict[str, Any]
    name: str
    history_arguments: str
    action: Any = None
    error: Optional[str] = None


def _check_call(call: Dict[str, Any], offered) -> _Checked:
    """Parse and validate one call as OpenHands does (module docstring)."""
    requested = call["name"]
    arguments: Optional[Dict[str, Any]] = None
    try:
        arguments = t.parse_tool_call_arguments(call["arguments"] or "")
        name = t.normalize_tool_name(requested, offered)
        if name not in offered:
            # The call as the model wrote it (``_emit_tool_error``).
            return _Checked(call, requested, call["arguments"],
                            error=f"Tool '{name}' not found. Available: {list(offered)}")
        action_type = t.TOOLS[name][1]
        arguments = t.fix_malformed_tool_arguments(arguments, action_type)
        history_arguments = json.dumps(arguments)
        arguments.pop("security_risk", None)
        arguments.pop("summary", None)
        return _Checked(call, name, history_arguments, action=action_type.model_validate(arguments))
    except (ValueError, json.JSONDecodeError, ValidationError) as exc:
        params = (f"Parameters provided: {list(arguments.keys())}" if isinstance(arguments, dict)
                  else "Arguments: unparseable JSON")
        error = f"Error validating tool '{requested}': {exc}. {params}"
        history_arguments = call["arguments"]
        try:
            json.loads(history_arguments)
        except json.JSONDecodeError:
            history_arguments = json.dumps({"_openhands_malformed_tool_call": True, "error": error})
        return _Checked(call, requested, history_arguments, error=error)


def _execute(graph: Graph, checked: _Checked) -> Tuple[Graph, str, bool]:
    """Run one valid action: the graph after it, its observation, and
    whether that is an error (an ``AgentErrorEvent``)."""
    action = checked.action
    if isinstance(action, t.FinishAction):
        return graph, action.message, False
    if isinstance(action, t.ThinkAction):
        return graph, t.THINK_OBSERVATION, False
    try:
        if isinstance(action, t.GatherEvidenceAction):
            graph = apply_evidence_action(graph, action)
        else:
            graph = apply_goal_action(graph, action)
        return graph, render_claims_compact(graph), False
    except ValueError as exc:
        return graph, f"Error executing tool '{checked.name}': {exc}", True


def _action_key(action: Any) -> Any:
    """An action as ``_event_eq`` compares it (pydantic equality)."""
    return None if action is None else (type(action).__name__, json.dumps(action.model_dump(), sort_keys=True))


def _respond(llm, messages: List[Dict[str, Any]], specs, offered, out: Construction, events: _Events, phase: str,
             call_kwargs: Dict[str, Any]) -> Tuple[bool, bool]:
    """One model response handled (module docstring), the graph and the
    transcript updated in *out*: whether it ends the phase (a ``finish``
    call run, or text only) and whether it made a valid evidence call."""
    turn = llm.complete_tool_turn(messages, specs, **call_kwargs)
    content = turn["content"] or ""
    calls = turn["tool_calls"]
    record: Dict[str, Any] = {"phase": phase, "content": turn["content"], "calls": []}
    out.turns.append(record)
    if not calls:
        messages.append({"role": "assistant", "content": content})
        events.add("agent_message", content)
        if content.strip():
            record["response"] = "message"
            return True, False
        record["response"] = "empty"
        messages.append({"role": "user", "content": NO_CONTENT_NUDGE})
        events.add("user_message", NO_CONTENT_NUDGE)
        return False, False
    record["response"] = "tool_calls"
    checked = [_check_call(c, offered) for c in calls]
    evidence = any(isinstance(c.action, t.GatherEvidenceAction) for c in checked)
    valid = [c for c in checked if c.error is None]
    finish_at = next((i for i, c in enumerate(valid) if c.name == t.FINISH), None)
    run = valid if finish_at is None else valid[: finish_at + 1]
    discarded = {id(c) for c in valid[len(run):]}
    kept = [c for c in checked if id(c) not in discarded]
    messages.append({"role": "assistant", "content": content,
                     "tool_calls": [{"id": c.call["id"], "type": "function",
                                     "function": {"name": c.name, "arguments": c.history_arguments}} for c in kept]})
    for i, c in enumerate(checked):  # discarded calls too: their action events are emitted
        events.add("action", content if i == 0 else "", _action_key(c.action), c.name)
        if c.error is not None:
            events.add("error", c.error)
    results: Dict[int, str] = {}
    for c in checked:
        if c.error is not None:
            messages.append({"role": "tool", "tool_call_id": c.call["id"], "name": c.name, "content": c.error})
            results[id(c)] = c.error
    for c in run:
        out.graph, result, failed = _execute(out.graph, c)
        messages.append({"role": "tool", "tool_call_id": c.call["id"], "name": c.name, "content": result})
        results[id(c)] = result
        events.add(*(("error", result) if failed else ("observation", c.name, result)))
    for c in checked:
        result = results.get(id(c))
        record["calls"].append({"name": c.call["name"], "arguments": c.call["arguments"],
                                "result": None if result is None else result[:_SAVED_RESULT_CHARS],
                                **({"discarded": True} if id(c) in discarded else {})})
    return finish_at is not None, evidence


def construct(llm, out: Construction, system_prompt: str, goal_instruction: str,
              evidence_instruction: Callable[[Graph], str], call_kwargs: Dict[str, Any]) -> None:
    """Phases 1 and 2 (module docstring) on *out*, which starts with the
    root alone; ConstructionError when the model's replies give no claim
    tree or no evidence call.  *evidence_instruction* renders the phase 2
    message from the tree built."""
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt},
                                      {"role": "user", "content": goal_instruction}]
    events = _Events()
    events.add("user_message", goal_instruction)
    for _ in range(MAX_STEPS):
        if events.is_stuck():
            out.stuck = "construction"
            break
        out.construction_responses += 1
        finished, _ = _respond(llm, messages, t.CONSTRUCTION_SPECS, t.CONSTRUCTION_TOOLS, out, events,
                               "construction", call_kwargs)
        if finished:
            break
    if len(out.graph.nodes) == 1:
        raise ConstructionError("Agentic graph contains no strategy-developed goals")
    instruction = evidence_instruction(out.graph)
    messages.append({"role": "user", "content": instruction})
    events.add("user_message", instruction)
    finished = False
    for _ in range(EVIDENCE_ATTEMPTS):
        if not finished and events.is_stuck():
            out.stuck = "evidence"
        if finished or out.stuck == "evidence":
            raise ConstructionError(CANNOT_RESUME)
        out.evidence_attempts += 1
        finished, evidence = _respond(llm, messages, t.EVIDENCE_SPECS, t.EVIDENCE_TOOLS, out, events, "evidence",
                                      call_kwargs)
        if evidence:
            return
    raise ConstructionError(f"Missing {t.GATHER_EVIDENCE} tool call after {EVIDENCE_ATTEMPTS} attempts")
