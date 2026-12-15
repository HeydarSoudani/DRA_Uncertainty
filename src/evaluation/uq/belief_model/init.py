"""The belief init: does a silver init name the members a multi-member
query (TRQA) asks about?

A gold init is given its members, so only a silver one is scored: a belief
model run whose belief source is silver (its ``run_config.json`` section's
``belief_source_effective``), on a dataset with gold entities
(``EvalSetup.entities``: the TRQA fact annotations); of its queries, those
whose ``belief_info.belief_source`` is silver.  A gold run is not scored,
even on a query that fell back to a silver init (its gold was rejected).
Reads the belief list of the run's summary lines (``meta.beliefs``).  An
init that wrote no belief at all failed (e.g. its reply was truncated
twice): it is left out of the scores and counted in ``init failed``.

Definitions (per query), as for list answers (QAMPARI: precision, recall
and F1 per question, a gold answer matched by its name or an alias):
    predicted entities  the members the init's beliefs are about: each
                        member belief "<member>: <property>"
                        (``member_subject``: a closed belief of a list with
                        a computed aggregate), the aggregate left out;
                        each name once after :func:`normalize_entity`
    gold entities       the annotation's entities (``retrieval.entities``),
                        as the dataset gives them: on a query that filters
                        its set, only the members that pass the filter
    names of a gold     its name and its aliases (``EvalSetup.entity_aliases``:
                        Wikipedia redirects, Wikidata label and aliases;
                        ``trqa_test/build_entity_aliases.py``), each after
                        :func:`normalize_entity` (casefold, accents dropped,
                        punctuation as spaces), and each also without its
                        parenthetical disambiguator ("Mike Dunleavy
                        (politician)": "Mike Dunleavy"); a name two gold
                        entities of the query share is left out but for
                        their own full names ("Scream (1996 film)" and
                        "Scream (2022 film)" stay two golds, "Scream"
                        names neither).  Some redirects are not names of
                        the entity (a related event, a subtopic); an init
                        rarely writes one as a member
    matched             a maximum one-to-one matching of predicted to gold
                        entities, a pair when the predicted name, or the
                        name without its parenthetical, is one of the
                        gold's names: a gold entity is matched once, so two
                        spellings of one member ("Pilsen Region", "Plzeň
                        Region") are one hit and one false positive
    entity precision    matched / predicted entities; 0 when the init wrote
                        no member belief
    entity recall       matched / gold entities
    entity F1           2PR / (P + R); 0 when P + R = 0
    two-hop             a wiki1 query whose set is reached through another
                        set (query id ``{n}_{class}-{property}-{type}_...``,
                        e.g. ``5_Q35657-P6-Q5_P735``: the heads of
                        government of the U.S. states); its gold entities
                        are the second set (the governors), while an init
                        often lists the first (the states), which the gold
                        cannot match

Rows (``belief init`` group), each over every query scored (n):
    entity precision    mean, bootstrap CI over queries
    entity recall       mean, CI
    entity F1           mean, CI
    no member belief    the share of the queries whose init wrote no member
                        belief (their precision, recall and F1 are 0)
    init failed         the share of the silver queries with gold entities
                        whose init wrote no belief (not scored); its n
                        counts them all
and, when a run has two-hop queries, the four rows above each again over
the one-hop and the two-hop queries alone (``entity F1 (two-hop)``).

Per query: ``init_entity_precision``, ``init_entity_recall``,
``init_entity_f1``.  No LLM call.
"""

import re
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional, Set

from indexing_corpus_dataset.shared.layout import SILVER_BELIEFS
from uncertainty_quantification.methods.belief_model import Belief, member_subject
from utils.run_files.run_config import uq_config_of

from ...retrieval.entities import Entities, EntityAliases
from ...shared.context import UQ_RUN, EvalContext, EvalSetup
from ...shared.measures import bootstrap_ci, mean
from ...shared.result import GroupResult
from .metrics import (ENTITY_F1, ENTITY_PRECISION, ENTITY_RECALL, HOP_METRIC, INIT_FAILED, INIT_GROUP, NO_MEMBER,
                      ONE_HOP, TWO_HOP)

_PARENTHETICAL_RE = re.compile(r"\s*\([^)]*\)")
_NON_WORD_RE = re.compile(r"[\W_]+")
#: A two-hop TRQA query id: its set is "{class}-{property}-{type}".
_TWO_HOP_RE = re.compile(r"Q\d+-P\d+-Q\d+_P")


def normalize_entity(name: str, drop_parenthetical: bool = False) -> str:
    """*name* for matching: accents dropped ("Plzeň": "Plzen"), casefolded,
    every run of punctuation and spaces one space; with
    *drop_parenthetical*, its parentheticals dropped first ("Mike Dunleavy
    (politician)": "Mike Dunleavy")."""
    if drop_parenthetical:
        name = _PARENTHETICAL_RE.sub("", name)
    name = unicodedata.normalize("NFKD", name)
    name = "".join(ch for ch in name if not unicodedata.combining(ch)).casefold()
    return _NON_WORD_RE.sub(" ", name).strip()


def _forms(name: str) -> Set[str]:
    """The normalized forms of *name*: with and without its parenthetical."""
    return {n for n in (normalize_entity(name), normalize_entity(name, True)) if n}


def is_two_hop(query_id: str) -> bool:
    """*query_id* is a two-hop TRQA query (module docstring)."""
    return bool(_TWO_HOP_RE.search(query_id))


def predicted_entities(beliefs: List[Dict[str, Any]]) -> Dict[str, Set[str]]:
    """``{normalized member: its forms}`` of the belief list *beliefs*
    (``meta.beliefs``: ``id``, ``text``, ``kind``): each member of the list
    once, with the forms it matches by (:func:`_forms`)."""
    parsed = [Belief(b.get("id", ""), b.get("text") or "", b.get("kind") or "closed") for b in beliefs]
    out: Dict[str, Set[str]] = {}
    for k in range(len(parsed)):
        name = member_subject(parsed, k)
        key = normalize_entity(name) if name else ""
        if key:
            out.setdefault(key, _forms(name))
    return out


def gold_names(entities: Set[str], aliases: Optional[EntityAliases] = None) -> Dict[str, Set[str]]:
    """``{gold entity: the normalized names that match it}`` of a query's
    gold *entities*: the forms (:func:`_forms`) of its own name and of its
    *aliases*, but those another gold entity of the query has too (its own
    full name is always kept)."""
    names: Dict[str, Set[str]] = {}
    own: Dict[str, str] = {}
    for entity in entities:
        full = normalize_entity(entity)
        if not full:
            continue
        own[entity] = full
        names[entity] = _forms(entity).union(*(_forms(a) for a in (aliases or {}).get(entity) or []))
    shared = Counter(n for ns in names.values() for n in ns)
    owns = set(own.values())
    return {e: {n for n in ns if n == own[e] or (shared[n] == 1 and n not in owns)} for e, ns in names.items()}


def match_count(predicted: Dict[str, Set[str]], golds: Dict[str, Set[str]]) -> int:
    """The size of a maximum one-to-one matching of the *predicted* members
    (``predicted_entities``) to the gold entities of *golds*
    (``gold_names``): a pair when a form of the member is one of the gold's
    names (augmenting paths; a query has at most some tens of members)."""
    edges = {p: [g for g in sorted(golds) if forms & golds[g]] for p, forms in sorted(predicted.items())}
    owner: Dict[str, str] = {}   # gold -> the predicted member matched to it

    def augment(p: str, seen: Set[str]) -> bool:
        for g in edges[p]:
            if g in seen:
                continue
            seen.add(g)
            if g not in owner or augment(owner[g], seen):
                owner[g] = p
                return True
        return False

    return sum(augment(p, set()) for p in edges if edges[p])


def _add_rows(res: GroupResult, per_query: Dict[str, Dict[str, Any]], hops: Optional[str] = None) -> None:
    """The precision, recall, F1 and no-member rows over *per_query*,
    named for *hops* (``HOP_METRIC``) when given."""
    def name(metric: str) -> str:
        return HOP_METRIC.format(metric=metric, hops=hops) if hops else metric

    for metric, key in ((ENTITY_PRECISION, "init_entity_precision"), (ENTITY_RECALL, "init_entity_recall"),
                        (ENTITY_F1, "init_entity_f1")):
        values = [r[key] for r in per_query.values()]
        res.add(INIT_GROUP, name(metric), mean(values), *bootstrap_ci(values, mean), len(values))
    res.add(INIT_GROUP, name(NO_MEMBER), mean([float(r["_no_member"]) for r in per_query.values()]),
            n=len(per_query))


def init_entities(metas: Dict[str, Dict[str, Any]], entities: Entities,
                  aliases: Optional[EntityAliases] = None) -> GroupResult:
    """The init rows of the summary metas *metas* (``{query_id: meta}``)
    against the gold *entities* and their *aliases*; empty when no silver
    query has gold entities."""
    per_query: Dict[str, Dict[str, Any]] = {}
    failed = 0
    for qid, meta in metas.items():
        if (meta.get("belief_info") or {}).get("belief_source") != SILVER_BELIEFS:
            continue
        golds = gold_names(set(entities.get(qid) or {}), aliases)
        if not golds:
            continue
        if not meta.get("beliefs"):
            failed += 1
            continue
        predicted = predicted_entities(meta["beliefs"])
        hits = match_count(predicted, golds)
        precision = hits / len(predicted) if predicted else 0.0
        recall = hits / len(golds)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_query[qid] = {"init_entity_precision": precision, "init_entity_recall": recall,
                          "init_entity_f1": f1, "_no_member": not predicted}
    if not per_query and not failed:
        return GroupResult()
    res = GroupResult()
    if per_query:
        _add_rows(res, per_query)
    res.add(INIT_GROUP, INIT_FAILED, failed / (failed + len(per_query)), n=failed + len(per_query))
    two_hop = {q for q in per_query if is_two_hop(q)}
    if two_hop:
        _add_rows(res, {q: r for q, r in per_query.items() if q not in two_hop}, ONE_HOP)
        _add_rows(res, {q: r for q, r in per_query.items() if q in two_hop}, TWO_HOP)
    res.per_query = {q: {k: v for k, v in r.items() if not k.startswith("_")} for q, r in per_query.items()}
    return res


class InitEntityEvaluator:
    """:func:`init_entities` of each silver belief model run; datasets with
    gold entities (TRQA)."""

    name = "belief init"
    scope = UQ_RUN
    methods = ("belief_model",)
    provides = None

    def __init__(self, entities: Entities, aliases: Optional[EntityAliases] = None) -> None:
        self.entities = entities
        self.aliases = aliases

    @classmethod
    def from_setup(cls, setup: EvalSetup) -> Optional["InitEntityEvaluator"]:
        return cls(setup.entities, setup.entity_aliases) if setup.entities else None

    def evaluate(self, ctx: EvalContext) -> GroupResult:
        if (uq_config_of(ctx.run_config, ctx.run) or {}).get("belief_source_effective") != SILVER_BELIEFS:
            return GroupResult()
        return init_entities({q: f.meta for q, f in ctx.uq_files.items()}, self.entities, self.aliases)
