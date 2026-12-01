"""CRG's graph construction: ``AgenticGSNGraphGenerator.generate_graph`` of
megagonlabs/crg_ce ``graph/graph_generators/gsn/agentic_gsn_graph_generator.py``
(see ``NOTICE.md``), ported from its OpenHands conversation to a tool loop
on our client (``complete_tool_turn``), with OpenHands' handling of a
response (SDK 1.31.0: ``agent/agent.py``, ``agent/response_dispatch.py``).

Phase 1, the claim tree: the system prompt and the decomposition
instruction, the tools ``divide_and_conquer``, ``particularize`` (CRG's),
``finish`` and ``think`` (OpenHands' defaults); at most :data:`MAX_STEPS`
model responses (CRG: ``max_iteration_per_run = max_steps``).  A tree of
the root alone fails ("no strategy-developed goals").

Phase 2, the evidence: the evidence instruction (rendered with the tree's
leaf goals) as a new user message, the evidence tool added; one response
per attempt (``max_iteration_per_run = 1``), at most
:data:`EVIDENCE_ATTEMPTS` attempts, until a response makes a valid evidence
call (an action event: even when applying it fails, or when it comes after
``finish`` and is discarded, as in CRG, whose check is on the events); else
it fails.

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


class ConstructionError(Exception):
    """The model's replies gave no usable graph (CRG raises ValueError)."""


@dataclass
class Construction:
    """The graph built and the transcript of the conversation (the caller
    holds it: what was built survives any error)."""
    graph: Graph
    turns: List[Dict[str, Any]] = field(default_factory=list)
    construction_responses: int = 0
    evidence_attempts: int = 0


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


def _execute(graph: Graph, checked: _Checked) -> Tuple[Graph, str]:
    """Run one valid action: the graph after it and its observation."""
    action = checked.action
    if isinstance(action, t.FinishAction):
        return graph, action.message
    if isinstance(action, t.ThinkAction):
        return graph, t.THINK_OBSERVATION
    try:
        if isinstance(action, t.GatherEvidenceAction):
            graph = apply_evidence_action(graph, action)
        else:
            graph = apply_goal_action(graph, action)
        return graph, render_claims_compact(graph)
    except ValueError as exc:
        return graph, f"Error executing tool '{checked.name}': {exc}"


def _respond(llm, messages: List[Dict[str, Any]], specs, offered, out: Construction, phase: str,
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
        if content.strip():
            record["response"] = "message"
            return True, False
        record["response"] = "empty"
        messages.append({"role": "user", "content": NO_CONTENT_NUDGE})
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
    results: Dict[int, str] = {}
    for c in checked:
        if c.error is not None:
            messages.append({"role": "tool", "tool_call_id": c.call["id"], "name": c.name, "content": c.error})
            results[id(c)] = c.error
    for c in run:
        out.graph, result = _execute(out.graph, c)
        messages.append({"role": "tool", "tool_call_id": c.call["id"], "name": c.name, "content": result})
        results[id(c)] = result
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
    for _ in range(MAX_STEPS):
        out.construction_responses += 1
        finished, _ = _respond(llm, messages, t.CONSTRUCTION_SPECS, t.CONSTRUCTION_TOOLS, out, "construction",
                               call_kwargs)
        if finished:
            break
    if len(out.graph.nodes) == 1:
        raise ConstructionError("Agentic graph contains no strategy-developed goals")
    messages.append({"role": "user", "content": evidence_instruction(out.graph)})
    for _ in range(EVIDENCE_ATTEMPTS):
        out.evidence_attempts += 1
        _, evidence = _respond(llm, messages, t.EVIDENCE_SPECS, t.EVIDENCE_TOOLS, out, "evidence", call_kwargs)
        if evidence:
            return
    raise ConstructionError(f"Missing {t.GATHER_EVIDENCE} tool call after {EVIDENCE_ATTEMPTS} attempts")
