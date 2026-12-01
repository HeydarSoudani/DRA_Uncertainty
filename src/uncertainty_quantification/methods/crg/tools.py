"""CRG's graph-construction tools as the model is offered them, and the
argument handling of a call, as CRG's OpenHands agent does both.

Sources (see ``NOTICE.md``):

* The action models of megagonlabs/crg_ce
  ``estimators/openhands/tools/gsn/agentic_graph_tools.py``: their names,
  descriptions and field descriptions verbatim.  The evidence tool's action
  is CRG's ``configured_gather_evidence_action_type`` for the run's labels
  (a ``create_model`` class: no docstring, so no description in its schema).
* OpenHands SDK 1.31.0 (the version CRG pins), ``tool/builtins/finish.py``
  and ``tool/builtins/think.py``: the default ``finish`` and ``think`` tools
  every OpenHands ``Agent`` adds (``include_default_tools``), their
  descriptions and models verbatim.
* OpenHands' tool schemas: ``ToolDefinition.to_openai_tool`` with
  ``add_security_risk_prediction=True`` (``make_llm_completion`` always
  passes it): a tool not annotated read-only gets the optional
  ``security_risk`` field (CRG's three tools have no annotations; ``finish``
  and ``think`` are read-only), every tool the optional ``summary`` field
  (``_create_action_type_with_summary``), both moved to the front of the
  properties; the JSON schema simplified by ``Schema.to_mcp_schema`` /
  ``_process_schema_node`` (``$ref`` resolved, only ``type``,
  ``description``, ``properties``, ``required``, ``items``, ``enum`` kept,
  ``anyOf`` reduced to its first non-null member).  Built once, at import.
* OpenHands' argument handling (``agent/utils.py``):
  ``parse_tool_call_arguments`` (control characters escaped on a second
  try, a non-object read as ``{}``, null values dropped, ``security_risk``
  typos fixed), the malformed-name recovery of ``normalize_tool_call``
  (``_extract_tool_name_base``) and ``fix_malformed_tool_arguments``;
  ``security_risk`` and ``summary`` are popped before the action is
  validated (``_extract_security_risk``, ``_extract_summary``).

Left out: OpenHands' tool-name aliases and terminal fallback of
``normalize_tool_call`` (they map to ``terminal`` / ``file_editor``, tools
this agent does not have), the ``security_risk`` check (it applies only with
a security analyzer, which CRG does not set) and the ``kind`` discriminator
(a computed field, never in an action's input schema).
"""

import contextlib
import json
import re
import types
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple, Union, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: The evidence labels of CRG's headline run (``evidence_edge_labels``).
EVIDENCE_EDGE_LABELS: Tuple[str, ...] = ("supports", "undermines", "unverified")

DIVIDE_AND_CONQUER = "divide_and_conquer"
PARTICULARIZE = "particularize"
GATHER_EVIDENCE = "gather_evidence_for_agentic_graph_v1"
FINISH = "finish"
THINK = "think"


# ── OpenHands' action base and security risk ───────────────────────────────

class Action(BaseModel):
    """Base schema for input action."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class SecurityRisk(str, Enum):
    """Security risk levels for actions.

    Based on OpenHands security risk levels but adapted for agent-sdk.
    Integer values allow for easy comparison and ordering.
    """

    UNKNOWN = "UNKNOWN"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


# ── CRG's actions ───────────────────────────────────────────────────────────

class AgenticGoalSpec(BaseModel):
    goal_identifier: str = Field(description="unique, short identifying key or name for this goal")
    auditable_claim: str = Field(description="positive, falsifiable success-condition claim")
    reasoning: str = Field(description="why this goal belongs in the argument")

    model_config = ConfigDict(extra="forbid")


class DivideAndConquerAction(Action):
    target_goal_identifier: str = Field(description="identifier or name of the existing goal to decompose")
    target_auditable_claim: str = Field(description="claim of the existing goal to decompose")
    sub_goals: List[AgenticGoalSpec] = Field(
        min_length=2,
        description="two or more individually necessary and collectively sufficient conjuncts of the target claim")


class ParticularizeAction(Action):
    target_goal_identifier: str = Field(description="identifier of the existing abstract goal to particularize")
    target_auditable_claim: str = Field(description="claim of the existing abstract goal to particularize")
    particularized_goal: AgenticGoalSpec = Field(
        description=("a restatement of the abstract target claim into an equivalent claim more closely related to the "
                     "specific task context"))


# ``GatheredEvidenceCatalogItemAgenticV1`` (its docstring is part of its
# schema, as in CRG).
class GatheredEvidenceCatalogItem(BaseModel):
    """Agentic-tool counterpart to the LiteLLM V3 evidence catalog item."""
    evidence_key: str = Field(description="unique key for this reusable evidence item within this response")
    evidence: str = Field(description="brief summary of this reusable piece of evidence")
    step_numbers: List[int] = Field(description="the step numbers which make up this piece of evidence")
    auditable_claim: str = Field(description="a restatement of this evidence as a falsifiable claim")
    contribution: str = Field(description="reasoning describing how this evidence contributes to the confidence graph")

    model_config = ConfigDict(extra="ignore")


# ``GatheredEvidenceEdgeAgenticV1``, its label restricted to
# EVIDENCE_EDGE_LABELS: CRG's configured edge (a ``create_model`` class: no
# docstring, so none in its schema).
class GatheredEvidenceEdge(BaseModel):
    evidence_key: str = Field(description="key of the reusable evidence item from evidence_catalog")
    target_goal_identifier: str = Field(description="exact identifier of the leaf sub-goal this evidence contributes to")
    relationship_type: Literal[EVIDENCE_EDGE_LABELS] = Field(  # type: ignore[valid-type]
        description="configured relationship between this evidence and the target goal's auditable claim")

    model_config = ConfigDict(extra="ignore")


# ``GatherEvidenceForAgenticGraphActionV1`` with its validators, its edges
# the configured ones (CRG's configured action, made by ``create_model``: no
# docstring).
class GatherEvidenceAction(Action):
    evidence_catalog: List[GatheredEvidenceCatalogItem] = Field(
        description="reusable evidence items gathered from the trajectory")
    evidence_edges: List[GatheredEvidenceEdge] = Field(
        description="evidence relationships using only the configured relationship labels")

    @model_validator(mode="after")
    def validate_response_references(self) -> "GatherEvidenceAction":
        keys = [i.evidence_key for i in self.evidence_catalog]
        duplicates = sorted({k for k in keys if keys.count(k) > 1})
        if duplicates:
            raise ValueError(f"Duplicate evidence keys: {duplicates}")
        unknown = sorted({e.evidence_key for e in self.evidence_edges} - set(keys))
        if unknown:
            raise ValueError(f"Unknown evidence keys: {unknown}")
        edge_keys = [(e.evidence_key, e.target_goal_identifier, e.relationship_type) for e in self.evidence_edges]
        duplicate_edges = sorted({k for k in edge_keys if edge_keys.count(k) > 1})
        if duplicate_edges:
            raise ValueError(f"Duplicate evidence edges: {duplicate_edges}")
        return self

    model_config = ConfigDict(extra="ignore")


# ── OpenHands' default tools (verbatim) ────────────────────────────────────

class FinishAction(Action):
    message: str = Field(description="Final message to send to the user.")


class ThinkAction(Action):
    """Action for logging a thought without making any changes."""

    thought: str = Field(description="The thought to log.")


FINISH_DESCRIPTION = """Signals the completion of the current task or conversation.

Use this tool when:
- You have successfully completed the user's requested task
- You cannot proceed further due to technical limitations or missing information

The message should include:
- A clear summary of actions taken and their results
- Any next steps for the user
- Explanation if you're unable to complete the task
- Any follow-up questions if more information is needed
"""

THINK_DESCRIPTION = """Use the tool to think about something. It will not obtain new information or make any changes to the repository, but just log the thought. Use it when complex reasoning or brainstorming is needed.

Common use cases:
1. When exploring a repository and discovering the source of a bug, call this tool to brainstorm several unique ways of fixing the bug, and assess which change(s) are likely to be simplest and most effective.
2. After receiving test results, use this tool to brainstorm ways to fix failing tests.
3. When planning a complex refactoring, use this tool to outline different approaches and their tradeoffs.
4. When designing a new feature, use this tool to think through architecture decisions and implementation details.
5. When debugging a complex issue, use this tool to organize your thoughts and hypotheses.

The tool simply logs your thought process for better transparency and does not execute any code or make changes."""  # noqa: E501

#: The observation of a ``think`` call (``ThinkExecutor``).
THINK_OBSERVATION = "Your thought has been logged."


# ── The tools ───────────────────────────────────────────────────────────────

#: name -> (description, action model, read-only).  The first three
#: descriptions are CRG's, the last two OpenHands', verbatim.
TOOLS: Dict[str, Tuple[str, type, bool]] = {
    DIVIDE_AND_CONQUER: ("Decompose one existing claim into necessary-and-jointly-sufficient subclaims at approximately "
                         "the same abstraction level.", DivideAndConquerAction, False),
    PARTICULARIZE: ("Restate one abstract, task-agnostic claim as an equivalent concrete, task-aware claim without "
                    "changing its truth condition.", ParticularizeAction, False),
    GATHER_EVIDENCE: ("Strategy: gather reusable evidence from the completed trajectory and connect it to all "
                      "target sub-goals with typed evidence edges", GatherEvidenceAction, False),
    FINISH: (FINISH_DESCRIPTION, FinishAction, True),
    THINK: (THINK_DESCRIPTION, ThinkAction, True),
}

#: The tools of each phase, in OpenHands' order (the agent's tools, the
#: ``gsn_agentic_graph_construction`` preset, then its default tools; the
#: evidence tool added at phase 2 by ``add_runtime_tools``).
CONSTRUCTION_TOOLS = (DIVIDE_AND_CONQUER, PARTICULARIZE, FINISH, THINK)
EVIDENCE_TOOLS = CONSTRUCTION_TOOLS + (GATHER_EVIDENCE,)


def _process_schema_node(node: Dict[str, Any], defs: Dict[str, Any],
                         visiting: frozenset = frozenset()) -> Dict[str, Any]:
    """OpenHands' ``_process_schema_node`` (``tool/schema.py``)."""
    if "$ref" in node:
        ref_path = node["$ref"]
        if ref_path.startswith("#/$defs/"):
            ref_name = ref_path.split("/")[-1]
            if ref_name in defs:
                if ref_name in visiting:  # ``_shallow_expand_circular_ref``
                    out: Dict[str, Any] = {"type": "object"}
                    if "description" in defs[ref_name]:
                        out["description"] = defs[ref_name]["description"]
                    return out
                return _process_schema_node(defs[ref_name], defs, visiting | {ref_name})
    result: Dict[str, Any] = {}
    if "type" in node:
        result["type"] = node["type"]
    if "anyOf" in node:
        non_null = [t for t in node["anyOf"] if t.get("type") != "null"]
        if non_null:
            result.update(_process_schema_node(non_null[0], defs, visiting))
    if "description" in node:
        result["description"] = node["description"]
    if node.get("type") == "object" and "properties" in node:
        result["type"] = "object"
        result["properties"] = {name: _process_schema_node(prop, defs, visiting)
                                for name, prop in node["properties"].items()}
        if "required" in node:
            result["required"] = node["required"]
    if node.get("type") == "array" and "items" in node:
        result["type"] = "array"
        result["items"] = _process_schema_node(node["items"], defs, visiting)
    if "enum" in node:
        result["enum"] = node["enum"]
    return result


def _with_field(action_type: type, suffix: str, name: str, annotation: Any, field: Any) -> type:
    """``create_action_type_with_risk`` / ``_create_action_type_with_summary``:
    a subclass with one more field (made by ``type``: no docstring)."""
    return type(f"{action_type.__name__}{suffix}", (action_type,),
                {name: field, "__annotations__": {name: annotation}})


def _tool_schema(action_type: type, read_only: bool) -> Dict[str, Any]:
    """``ToolDefinition._get_tool_schema(add_security_risk_prediction=True)``."""
    if not read_only:
        action_type = _with_field(action_type, "WithRisk", "security_risk", SecurityRisk, Field(
            default=SecurityRisk.UNKNOWN, description="The LLM's assessment of the safety risk of this action."))
    action_type = _with_field(action_type, "WithSummary", "summary", Optional[str], Field(
        default=None,
        description=("A concise summary (approximately 10 words) describing what this specific action does. Focus on "
                     "the key operation and target. Example: 'List all Python files in current directory'")))
    full = action_type.model_json_schema()
    schema = _process_schema_node(full, full.get("$defs", {}))
    if "properties" in schema:  # ``_prioritize_schema_fields``
        props = schema["properties"]
        priority = ("security_risk", "summary")
        schema["properties"] = {**{k: props[k] for k in priority if k in props},
                                **{k: v for k, v in props.items() if k not in priority}}
    return schema


def _openai_tool(name: str) -> Dict[str, Any]:
    """``ToolDefinition.to_openai_tool``."""
    description, action_type, read_only = TOOLS[name]
    return {"type": "function",
            "function": {"name": name, "description": description,
                         "parameters": _tool_schema(action_type, read_only)}}


#: The tool specs of each phase, built once.
CONSTRUCTION_SPECS: List[Dict[str, Any]] = [_openai_tool(n) for n in CONSTRUCTION_TOOLS]
EVIDENCE_SPECS: List[Dict[str, Any]] = [_openai_tool(n) for n in EVIDENCE_TOOLS]


# ── A call's arguments (OpenHands ``agent/utils.py``) ───────────────────────

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f]")
_CTRL_ESCAPE_TABLE = {0x08: "\\b", 0x09: "\\t", 0x0A: "\\n", 0x0C: "\\f", 0x0D: "\\r"}
_SECURITY_RISK_TYPOS = ("security_rort", "securtiy_risk", "security_riks")
_MALFORMED_TOOL_NAME_RE = re.compile(r"^([a-zA-Z_][a-zA-Z0-9_]*)")


def _sanitize_json_control_chars(raw: str) -> str:
    """``sanitize_json_control_chars``."""
    return _CONTROL_CHAR_RE.sub(lambda m: _CTRL_ESCAPE_TABLE.get(ord(m.group(0)), f"\\u{ord(m.group(0)):04x}"), raw)


def parse_tool_call_arguments(raw: str) -> Dict[str, Any]:
    """``parse_tool_call_arguments`` (with ``_normalize_arguments``);
    json.JSONDecodeError when the text is not JSON."""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = json.loads(_sanitize_json_control_chars(raw))
    out = dict(parsed) if isinstance(parsed, dict) else {}
    for typo in _SECURITY_RISK_TYPOS:
        if typo in out:
            out["security_risk"] = out.pop(typo)
            break
    return {k: v for k, v in out.items() if v is not None}


def normalize_tool_name(name: str, available) -> str:
    """``normalize_tool_call``'s recovery of a malformed name (e.g.
    ``"finish</function>"``): its leading identifier, when that is a tool."""
    if name in available:
        return name
    match = _MALFORMED_TOOL_NAME_RE.match(name)
    base = match.group(1) if match else name
    return base if base != name and base in available else name


def _is_chunked_str_field(value: Any, expected: List[Any]) -> bool:
    """``_is_chunked_str_field``."""
    return (isinstance(value, list) and str in expected and not any(e in (list, dict) for e in expected)
            and all(isinstance(part, str) for part in value))


def fix_malformed_tool_arguments(arguments: Dict[str, Any], action_type: type) -> Dict[str, Any]:
    """``fix_malformed_tool_arguments``: list/object fields given as JSON
    strings are decoded (trailing garbage after the last ``}``/``]`` cut),
    string fields given as a list of string chunks are joined."""
    fixed = dict(arguments)
    for field_name, info in action_type.model_fields.items():
        key = info.alias or field_name
        if key not in fixed:
            continue
        value = fixed[key]
        expected_type = info.annotation
        origin = get_origin(expected_type)
        if origin is Union or origin is types.UnionType:
            expected = [get_origin(a) or a for a in get_args(expected_type)]
        else:
            expected = [origin or expected_type]
        if _is_chunked_str_field(value, expected):
            fixed[key] = "".join(value)
            continue
        if not isinstance(value, str) or not any(e in (list, dict) for e in expected):
            continue
        try:
            parsed = json.loads(value, strict=False)
            if isinstance(parsed, (list, dict)):
                fixed[key] = parsed
        except (json.JSONDecodeError, ValueError):
            for end_char in ("}", "]"):
                idx = value.rfind(end_char)
                if idx == -1:
                    continue
                with contextlib.suppress(json.JSONDecodeError, ValueError):
                    parsed = json.loads(value[: idx + 1], strict=False)
                    if isinstance(parsed, (list, dict)):
                        fixed[key] = parsed
                        break
    return fixed
