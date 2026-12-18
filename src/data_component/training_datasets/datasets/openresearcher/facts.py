"""openresearcher's fact writer (``gold_passages/facts.py``): the facts the
question and the answer state, written by an LLM (``prompts/facts_*.txt``)
from the question, the answer and the gold pages' titles, one LLM call per
question, each fact with the gold pages likely to state it.

The release's gold pages are search hits and the pages its agent read, not
one page per fact (frames), and it has no formalization to write facts from
in code (webshaper): the LLM writes the facts and maps them in one call.

    entity     the answer's name when the answer names it (a clue
               describes the answer's entity, passages name it), else as
               the question names it, else described with its words
    property   a Wikipedia or Wikidata field when one fits, else a short
               relation in the question's or the answer's words (a clue
               has no field), with the question's qualifier
    value      what a passage would give as the property's value, copied
               from the question or the answer (the judge checks it); a
               value they do not state is dropped (unknown: the judge
               extracts it, ``facts.stated_value``); a claim that something
               is so takes its object as the value, never a word that only
               confirms the property
    answer     true when the fact names the answer (its entity or value is
               the answer or part of it) or states a claim of the answer
               (``select.answer_check``: a kept question has one with a
               judged relevant passage); at least one fact is an answer
               fact
    pages      the gold pages the LLM maps the fact to; none is allowed
               (the fact is then not judged, no ``spread``)

The question's clues and every claim of the answer make facts (a long
answer makes several), except a claim that something was not found or does
not exist (no passage states it).  The LLM uses only the question's and the
answer's words.  A repeated fact (same entity, property and value, case and
spaces aside) is dropped, its pages added to the first one (no pages when
either has none) and an answer fact when either is.  A page number
outside the list is dropped from its fact; a fact with only such numbers
is skipped, the rest of the reply kept (any other malformed fact, or no answer fact, makes
the reply invalid, asked again with the problems named)."""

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
        answer = item.get("answer")
        if not isinstance(answer, bool):
            problems.append(f"a fact whose \"answer\" is not true or false: {item}")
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
        found.append((entity, prop, stated_value(item.get("value"), record), list(dict.fromkeys(valid)), answer))
    if not problems and found and not any(answer for *_, answer in found):
        problems.append("no fact is an answer fact (\"answer\": true)")
    if problems:
        return [], problems
    facts: Dict[tuple, dict] = {}
    for entity, prop, value, got, answer in found:
        keys = [pages[p - 1]["key"] for p in got]
        key = (norm_spaces(entity), norm_spaces(prop), norm_spaces(value) if value is not None else None)
        if key in facts:
            # No pages in either copy: none (the fact is judged on no page
            # of its own).
            old = facts[key]["pages"]
            facts[key]["pages"] = list(dict.fromkeys(old + keys)) if old and keys else []
            facts[key]["answer"] = facts[key]["answer"] or answer
            continue
        facts[key] = {**fact(len(facts) + 1, entity, prop, value, property_statement(entity, prop, value), keys, []),
                      "answer": answer}
    return list(facts.values()), []


SPEC = FactSpec("openresearcher", *read_prompts(Path(__file__).resolve().parent / "prompts"), parse=parse)
