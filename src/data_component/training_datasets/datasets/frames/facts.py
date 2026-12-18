"""frames' fact writer (``gold_passages/facts.py``): the facts each gold
page gives, written by an LLM (``prompts/facts_*.txt``) from the question,
the answer and the page titles; one or more per page.  The entity is the
page title, the LLM writes the property the question needs from the page
and, when the question or the answer states its value, that value copied
exactly (the judge checks it); else the value is unknown (FRAMES does not
say which page states which value, its answer is often computed from
them: the judge extracts it).  A value that is not in the question or the
answer is dropped (the fact keeps an unknown value); a repeated fact is
dropped."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ...gold_passages.facts import FactSpec, fact, property_statement, read_prompts, stated_value


def parse(record: dict, pages: List[dict], data: Dict[str, Any]) -> Tuple[List[dict], List[str]]:
    """The facts of a reply (one or more per page), or the problems."""
    problems = []
    found: List[Tuple[int, str, Optional[str]]] = []
    for item in data.get("facts") or []:
        if not isinstance(item, dict):
            problems.append(f"a fact that is not an object: {item}")
            continue
        try:
            k = int(item.get("page"))
        except (TypeError, ValueError):
            problems.append(f"a fact without a page number: {item}")
            continue
        if not 1 <= k <= len(pages):
            problems.append(f"page {k} is not a page number of the list")
            continue
        prop = str(item.get("property") or "").strip()
        if not prop:
            problems.append(f"a fact of page {k} has no property")
            continue
        found.append((k, prop, stated_value(item.get("value"), record)))
    missing = [k for k in range(1, len(pages) + 1) if k not in {f[0] for f in found}]
    if missing:
        problems.append(f"no fact for page(s) {missing}")
    if problems:
        return [], problems
    facts = []
    for k, prop, value in sorted(dict.fromkeys(found), key=lambda f: f[0]):
        page = pages[k - 1]
        facts.append(fact(len(facts) + 1, page["title"], prop, value, property_statement(page["title"], prop, value),
                          [page["key"]], []))
    return facts, []


SPEC = FactSpec("frames", *read_prompts(Path(__file__).resolve().parent / "prompts"), parse=parse)
