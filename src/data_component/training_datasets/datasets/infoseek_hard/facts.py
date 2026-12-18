"""infoseek_hard's facts (``gold_passages/facts.py``), no LLM: one per claim
of the research tree, the claim with its node ids written as the
entities; the entity is the claim's own node (its page, where InfoSeek
wrote the claim from), the value the target node's entity, in brackets in
the statement ("Groningen is home to [University of Groningen]", the
judge's value); an attribute claim ("A has won seven Goya Awards": its
target is no entity) has no brackets, it states the whole fact, its value
is the claim, as is that of a claim that does not write its target (by
node id or by name).  The pages of a claim: its own node's page and, when
its target is a leaf (an entity node with a page and no claims of its
own, whose page no claim is written from), the leaf's page, so every gold
page is judged."""

import re
from typing import List

from ...gold_passages.facts import fact
from .tree import claim_text, is_entity, tree_nodes


def _name(node: dict) -> str:
    return str(node["entity"]).strip()


def _bracket_name(text: str, name: str) -> str:
    """*text* with the first whole-word occurrence of *name* in brackets,
    when the claim writes its target by name instead of by node id (as
    is, when it is bracketed already or not in the text)."""
    if f"[{name}]" in text:
        return text
    m = re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text)
    return text if m is None else f"{text[:m.start()]}[{m.group(0)}]{text[m.end():]}"


def claim_facts(record: dict, page_key) -> List[dict]:
    """One fact per claim of the record's research tree
    (``record["meta"]["root"]``) on a node with a page (``href``,
    *page_key* maps it to the gold page key)."""
    nodes = {n["id"]: n for n in tree_nodes(record["meta"]["root"])}
    # Every entity node of the tree is written by name (a claim may name a
    # node other than its two ends: "A is the fifth studio album by B").
    named = [i for i, node in nodes.items() if is_entity(node)]
    facts = []
    for n in nodes.values():
        if not n.get("href") or not is_entity(n):
            continue
        for claim in n.get("claims") or []:
            target = nodes.get(claim.get("target_id"))
            ends = [i for i in dict.fromkeys((n["id"], claim.get("target_id"))) if i in nodes]
            ends = [i for i in ends if is_entity(nodes[i])]
            # The value: the target entity, in brackets in the statement;
            # an attribute claim has none (the whole claim is the value).
            target_id = claim.get("target_id") if target is not None and is_entity(target) else None
            if target_id == n["id"]:
                target_id = None
            text = claim_text(claim["claim"], named,
                              lambda i: (f"[{_name(nodes[i])}]" if i == target_id else _name(nodes[i])))
            if target_id is not None:
                text = _bracket_name(text, _name(target))
            if target_id is not None and f"[{_name(target)}]" in text:
                value = _name(target)
            else:
                # No brackets: the judge reads the whole claim as the value.
                text = value = text.replace("[", "(").replace("]", ")")
            pages = [page_key(n["href"])]
            if target_id is not None and target.get("href") and not target.get("claims"):
                pages = list(dict.fromkeys(pages + [page_key(target["href"])]))
            facts.append(fact(len(facts) + 1, str(n["entity"]).strip(), None, value, text, pages, ends))
    return facts
