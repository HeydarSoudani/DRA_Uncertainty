"""Prompts of the belief model.

One folder per belief model call (stage), each laid out the same way:

    <stage>/system.txt    the core system prompt, shared by every query shape
    <stage>/user.txt      the user template
    <stage>/<shape>.txt   the parts of one query shape, as ``---name---``
                          sections: rules, example (belief_init also
                          their variants with facts, ``<name>_with_facts``)

The stages are ``belief_init`` (the beliefs of a query), ``belief_update``
(the new belief state after a turn) and ``belief_score`` (the WEP that
the final answer is correct; short-answer shapes only, so a shape without a
file there has no scorer).  ``shared/wep_definitions.txt`` holds the words
of estimative probability of each belief type, used by the update and the
scorer.

A section ``name`` fills the placeholder ``{shape_<name>}`` of the core
(``{example}`` for the example) and ``{wep_definitions}`` takes the WEP
definitions of the shape's belief types (``SHAPE_WEP_TYPES``).  Shape
rules are written as ``- `` lines, numbered after the core's last rule
when the core numbers its rules, else kept as bullets.
A placeholder alone on its line whose text is empty is removed with its
line.

The gold belief writer (``init.fact_gold``, ``init.trqa_gold``: the gold
beliefs of the training datasets and of trqa_test) uses the init prompt
with facts, the initializer's prompt with variable sections, all in the
shape's file (``FACTS_PLACEHOLDERS``): ``---rules_with_facts---`` and
``---example_with_facts---`` take the place of the shape's rules and
example, ``---input_with_facts---`` fills ``{facts_input}`` of
``belief_init/system.txt`` (empty, so removed, for the initializer) and
``---user_with_facts---`` is the facts block of its user message
(``{facts}`` of ``belief_init/user.txt``).  A shape with a prompt with
facts has all of ``REQUIRED_WITH_FACTS``.  A multi-member query's facts
are its given member beliefs (``---rules_with_facts---``): the writer
copies them, adds the query's qualifiers to the property and adds the
aggregate.  Every prompt is built at import, which fails on a section the
core has no placeholder for, an unknown section or an unknown
placeholder.
"""

import re
from pathlib import Path
from typing import List, Optional

from ..core.types import MULTI_ASPECT, MULTI_CLUE, MULTI_HOP, MULTI_MEMBER, QUERY_SHAPES

_PROMPTS_DIR = Path(__file__).resolve().parent

# The placeholder of the core that each section of a shape file fills.
SHAPE_PLACEHOLDERS = {"rules": "shape_rules", "example": "example"}
# The same in the init prompt with facts (in place of the shape's own).
FACTS_PLACEHOLDERS = {"rules_with_facts": "shape_rules", "example_with_facts": "example",
                      "input_with_facts": "facts_input"}
# The facts block of the user message of the prompt with facts.
FACTS_USER = "user_with_facts"
# The sections every shape with a prompt with facts has.
REQUIRED_WITH_FACTS = ("example_with_facts", "input_with_facts", FACTS_USER)
# Where each section may be: a section with facts (the user's block among
# them) only in a core with ``{facts_input}``.
_FACTS_SECTIONS = set(FACTS_PLACEHOLDERS) | {FACTS_USER}
_PLACES = {**SHAPE_PLACEHOLDERS, **FACTS_PLACEHOLDERS, FACTS_USER: "facts_input"}

_SECTION_RE = re.compile(r"^---(\w+)---$", re.MULTILINE)
_PLACEHOLDER_RE = re.compile(r"\{(shape_\w+|facts_\w+|wep_definitions|example)\}")
_KNOWN_PLACEHOLDERS = {"wep_definitions"} | set(_PLACES.values())
_RULE_NUMBER_RE = re.compile(r"^(\d+)\. ", re.MULTILINE)


def _read(name: str) -> str:
    return (_PROMPTS_DIR / name).read_text(encoding="utf-8").strip()


def _sections(name: str) -> dict:
    """The ``---name---`` sections of the file *name*; text before the
    first one is an error."""
    parts = _SECTION_RE.split(_read(name))
    if parts[0].strip():
        raise ValueError(f"{name}: text before the first ---section---")
    # Blank lines only: a field list keeps its indentation.
    return {k: body.strip("\n").rstrip() for k, body in zip(parts[1::2], parts[2::2])}


# The words of estimative probability of each belief type, meaning only,
# and the belief types of each query shape: "one answer" for the
# short-answer shapes, "aspect" for a report.
WEP_DEFINITIONS = _sections("shared/wep_definitions.txt")
SHAPE_WEP_TYPES = {
    MULTI_CLUE: ("one_answer",),
    MULTI_HOP: ("one_answer",),
    MULTI_MEMBER: ("one_answer",),
    MULTI_ASPECT: ("aspect",),
}
_missing = {t for types in SHAPE_WEP_TYPES.values() for t in types} - set(WEP_DEFINITIONS)
if _missing:
    raise ValueError(f"shared/wep_definitions.txt: no section for {sorted(_missing)}")


def _number_rules(core: str, rules: str) -> str:
    """The shape's ``- `` rules numbered after the last rule number of
    *core* before ``{shape_rules}``; kept as ``- `` bullets when the core's
    rules there are bullets (no numbered rule before it)."""
    numbers = _RULE_NUMBER_RE.findall(core[:core.index("{shape_rules}")])
    if not numbers:
        return rules
    first = int(numbers[-1]) + 1
    lines = rules.split("\n")
    n = first
    for i, line in enumerate(lines):
        if line.startswith("- "):
            lines[i] = f"{n}. {line[2:]}"
            n += 1
    return "\n".join(lines)


def _compose(stage: str, shape: str, with_facts: bool = False) -> str:
    """The system prompt of *stage* for a *shape* query; *with_facts*: the
    init prompt with facts (``belief_init`` only)."""
    core = _read(f"{stage}/system.txt")
    used = set(_PLACEHOLDER_RE.findall(core))
    unknown = used - _KNOWN_PLACEHOLDERS
    if unknown:
        raise ValueError(f"{stage}/system.txt: unknown placeholders {sorted(unknown)}")
    fills = {"wep_definitions": "\n\n".join(WEP_DEFINITIONS[t] for t in SHAPE_WEP_TYPES[shape])}
    sections = _sections(f"{stage}/{shape}.txt")
    for name in sections:
        needs = {_PLACES.get(name)} | ({"facts_input"} if name in _FACTS_SECTIONS else set())
        if not needs <= used:
            raise ValueError(f"{stage}/{shape}.txt: section ---{name}--- has no place in {stage}/system.txt")
    chosen = dict(SHAPE_PLACEHOLDERS)
    if with_facts:
        missing = [name for name in REQUIRED_WITH_FACTS if name not in sections]
        if missing:
            raise ValueError(f"{stage}/{shape}.txt: no section " + ", ".join(f"---{m}---" for m in missing))
        chosen.update(FACTS_PLACEHOLDERS)
    for name, placeholder in chosen.items():
        if name in sections:
            body = sections[name]
            fills[placeholder] = _number_rules(core, body) if placeholder == "shape_rules" else body
    for key in used:
        body = fills.get(key, "")
        if not body:
            core = core.replace("{" + key + "}\n", "")
        core = core.replace("{" + key + "}", body)
    left = _PLACEHOLDER_RE.findall(core)
    if left:
        raise ValueError(f"{stage} prompt of {shape}: unfilled {left}")
    return core


def _systems(stage: str) -> dict:
    """The system prompt of *stage* for every shape with a file there."""
    return {shape: _compose(stage, shape) for shape in QUERY_SHAPES
            if (_PROMPTS_DIR / stage / f"{shape}.txt").exists()}


BELIEF_INIT_SYSTEMS = _systems("belief_init")
# The init prompt with facts (the gold belief writer's), for every shape
# with an example with facts.
BELIEF_INIT_WITH_FACTS_SYSTEMS = {shape: _compose("belief_init", shape, with_facts=True) for shape in QUERY_SHAPES
                                  if "example_with_facts" in _sections(f"belief_init/{shape}.txt")}
# The facts block of the user message with facts of each of those shapes.
_BELIEF_INIT_FACTS_USER = {shape: _sections(f"belief_init/{shape}.txt")[FACTS_USER]
                           for shape in BELIEF_INIT_WITH_FACTS_SYSTEMS}
BELIEF_UPDATE_SYSTEMS = _systems("belief_update")
BELIEF_SCORE_SYSTEMS = _systems("belief_score")
for _stage, _systems_of in (("belief_init", BELIEF_INIT_SYSTEMS), ("belief_update", BELIEF_UPDATE_SYSTEMS)):
    if set(_systems_of) != set(QUERY_SHAPES):
        raise ValueError(f"{_stage}: no prompt for {sorted(set(QUERY_SHAPES) - set(_systems_of))}")


# The user templates.  The update reads the query, the previous belief
# state (``views.belief_text.format_belief``), the agent's turns since the
# last update, each "[t<step>]" on its own line before its text, and the
# passages its last search returned, each "[d<n>]" before its text (whose
# first line is the title); no turn or no passage reads ``NO_TEXT``.  The
# scorer reads the query, the final belief b_T (``format_belief``) and the
# agent's final answer only (``update.final_score.clean_response``).
BELIEF_INIT_USER = _read("belief_init/user.txt")
# The gold belief writer's retry after a rejected list (``init.fact_gold``):
# the problems the checks found, one "- <problem>" line each.
BELIEF_INIT_RETRY_USER = _read("belief_init/retry.txt")
BELIEF_UPDATE_USER = _read("belief_update/user.txt")
BELIEF_SCORE_USER = _read("belief_score/user.txt")

NO_TEXT = "(none)"
# One turn and one passage of the update's user message.
TURN_TEMPLATE = "[{label}]\n{text}"
PASSAGE_TEMPLATE = "[{label}] {text}"

# The cap on the number of beliefs in the initializer's closing line
# ("List the beliefs of this query{cap}."): a run setting (None: uncapped,
# as for gold beliefs, layout.DatasetSpec.max_beliefs None), stated to a
# multi-hop query only (a chain keeps the hops closest to the answer); a
# multi-clue, multi-member or report query lists every clue, member or
# requirement the query states (code still keeps a multi-member list
# within the cap, ``init.parsing.member_layout``).
_BELIEF_INIT_CAP = ", at most {max_beliefs}"


def belief_init_user(shape: str, query: str, max_beliefs: Optional[int]) -> str:
    """The initializer's user message for a *shape* query, within
    *max_beliefs* (None: uncapped; stated to a multi-hop query only)."""
    cap = "" if max_beliefs is None or shape != MULTI_HOP else _BELIEF_INIT_CAP.format(max_beliefs=max_beliefs)
    return BELIEF_INIT_USER.format(query=query, cap=cap, facts="")


def belief_init_retry_user(problems: List[str]) -> str:
    """The gold belief writer's retry message: the checks its last list
    failed (*problems*)."""
    return BELIEF_INIT_RETRY_USER.format(problems="\n".join(f"- {p}" for p in problems))


def belief_init_with_facts_user(shape: str, query: str, facts: str) -> str:
    """The initializer's user message with facts (the gold belief writer's)
    for a *shape* query: uncapped, with the query's *facts*
    (``init.fact_gold.GoldFromFacts.writer_input``) in the shape's
    ``---user_with_facts---`` block."""
    return BELIEF_INIT_USER.format(query=query, cap="", facts="\n" + _BELIEF_INIT_FACTS_USER[shape].format(facts=facts))

