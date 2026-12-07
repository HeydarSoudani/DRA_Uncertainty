"""openresearcher's fact writer (``gold_passages/facts.py``): the facts the
question and the answer state, written by an LLM (``prompts/facts_*.txt``)
from the question, the answer and the gold pages' titles, one LLM call per
question, each fact with the gold pages likely to state it.

The release's gold pages are search hits and the pages its agent read, not
one page per fact (frames), and it has no formalization to write facts from
in code (webshaper): the LLM writes the facts and maps them in one call.

    entity     as the question or the answer names it, or described with
               the question's words when neither names it
    property   the property, with the question's qualifier
    value      copied from the question or the answer (the judge checks
               it); a value they do not state is dropped (unknown: the
               judge extracts it, ``facts.stated_value``)
    pages      the gold pages the LLM maps the fact to; none is allowed
               (the fact is then judged on every page, ``spread``)

The question's clues and every claim of the answer make facts (a long
answer makes several).  A repeated fact (same entity, property and value,
case and spaces aside) is dropped, its pages added to the first one (no
pages, every page, when either has none).  A page number outside the list
is dropped from its fact; a fact with only such numbers is skipped, the
rest of the reply kept (any other malformed fact makes the reply invalid,
asked again with the problems named)."""

from pathlib import Path
from typing import Any, Dict, List, Tuple

from ...gold_passages.facts import FactSpec, fact, property_statement, read_prompts, stated_value
from ...pipeline.checks import norm_spaces


def _text(item: dict, key: str) -> str:
    value = item.get(key)
    return " ".join(value.split()) if isinstance(value, str) else ""


def parse(record: dict, pages: List[dict], data: Dict[str, Any]) -> Tuple[List[dict], List[str]]:
    """The facts of a reply with their pages, or the problems."""
    problems = []
    found = []
    for item in data.get("facts") or []:
        if not isinstance(item, dict):
            problems.append(f"a fact that is not an object: {item}")
            continue
        entity, prop = _text(item, "entity"), _text(item, "property")
        if not entity or not prop:
            problems.append(f"a fact without an entity or a property: {item}")
            continue
        try:
            got = [int(p) for p in item.get("pages") or []]
        except (TypeError, ValueError):
            problems.append(f"a fact whose pages are not page numbers: {item}")
            continue
        valid = [p for p in got if 1 <= p <= len(pages)]
        if got and not valid:
            # Only page numbers outside the list: the fact is skipped (not
            # spread to every page), the rest of the reply kept.
            continue
        found.append((entity, prop, stated_value(item.get("value"), record), list(dict.fromkeys(valid))))
    if problems:
        return [], problems
    facts: Dict[tuple, dict] = {}
    for entity, prop, value, got in found:
        keys = [pages[p - 1]["key"] for p in got]
        key = (norm_spaces(entity), norm_spaces(prop), norm_spaces(value) if value is not None else None)
        if key in facts:
            # No pages (every page) in either copy: every page.
            old = facts[key]["pages"]
            facts[key]["pages"] = list(dict.fromkeys(old + keys)) if old and keys else []
            continue
        facts[key] = fact(len(facts) + 1, entity, prop, value, property_statement(entity, prop, value), keys, [])
    return list(facts.values()), []


SPEC = FactSpec("openresearcher", *read_prompts(Path(__file__).resolve().parent / "prompts"), parse=parse)
