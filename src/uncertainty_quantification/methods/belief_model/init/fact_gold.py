"""The gold beliefs of a query written from its facts, made when the
belief model first needs them and banked (the producer of a
``BankedBeliefSource`` over the gold bank,
``layout.belief_bank_path(..., "gold")``):

    GoldFromFacts     the beliefs written from facts, whatever the facts
                      come from
    FactGoldBeliefs   a query of a dataset with annotated facts (the
                      training datasets infoseek_hard, frames: multi-hop,
                      webshaper: multi-clue; musique: multi-hop, one
                      fact per hop)

and, in ``trqa_gold.py``, the multi-member queries whose facts are their
members (trqa_test and the TRQA training datasets).

The belief model (the run's ``belief_model``, native reasoning off) gets the
belief init prompt of the query's shape with what it reads besides the
query (``writer_input``; ``prompts.BELIEF_INIT_WITH_FACTS_SYSTEMS``, the
shape's ``---*_with_facts---`` sections of ``belief_init/<shape>.txt``)
and replies as the initializer does, in the query's words.  A multi-hop or
multi-clue query's belief model reads its facts (statement and value each,
``facts_block``; the gold passages only decide which facts are kept,
``useful_facts``): they only show which entities the query needs and in
which order.

A multi-member query's belief model reads its given member beliefs in place of
facts: code writes one "<member>: <property>" per member
(``given_beliefs``: in the facts' order, under its name, with the
dataset's property label), the belief model copies them, adds the query's
qualifiers (a year, a unit) to the property and adds the aggregate
(``member_beliefs``).  The members are never the belief model's choice: code
keeps the members' names and order, takes the belief model's property when it
is one for every member and contains the dataset's label, else keeps the
given beliefs (a warning), and takes the belief model's last belief as the
aggregate.

The list is kept when it states neither the answer nor any fact value
(each item of a list value), bracketed fact subject or other entity name
of the row (``entity_names``) that the query does not name (a member a
multi-member belief names is never hidden, ``hidden_names``), has
the shape's layout (multi-clue: the target "meets B1 to B<k>";
multi-member: an aggregate after the member beliefs, ``member_beliefs``)
and refers only to earlier beliefs.  A rejected list (or a reply that is
not JSON) is asked again in the same conversation, the rejected reply
followed by what the checks found (the belief model runs at temperature
0: the same prompt would give the same list), up to ``MAX_ATTEMPTS``
calls; rejected every time, it fails for good: banked as final
(``FINAL``) with its number of calls (``attempts``; a final failure
banked with fewer calls than ``MAX_ATTEMPTS`` is asked again,
``BankedBeliefSource``), and the query gets silver beliefs
(``FallbackBeliefSource``).

The bank key holds the belief model, the prompt hash, the version of the checks
(``GOLD_CHECK_VERSION``) and, per query, a hash of what the belief model reads
and the checks use (``query_bank_fields``), so changed facts or checks ask
again.  The queries and annotations files are read at the first query that
needs them (a producer built only to read the bank reads neither); a
missing file stops at construction.

Results:

- beliefs written: the beliefs (id, text, kind), the ``warnings`` of a
  multi-member list (``member_beliefs``), the calls made (``attempts``)
  and, in the bank only (``BANK_ONLY``), the row with its facts and the
  rejected replies before (``rejected``: each reply and its problems);
- rejected at every call: no beliefs, banked as final with the same;
- no facts, no row or another query text: no beliefs, not banked;
- the belief model's call failed (the API): no beliefs, not banked (asked again
  next run).
"""

import hashlib
import json
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from data_component.layout import (
    ALL_SPLIT, BUILT_DATASETS, DATASET_SPECS, GOLD_BELIEFS, annotations_path, dataset_root, queries_base,
)
from data_component.annotation.facts import read as read_facts
from data_component.annotation.names import entity_names, mentions, normalize
from data_component.annotation.rows import value_texts
from data_component.llm import JsonWriter
from utils.io import iter_jsonl
from utils.json_parse import parse_json_object

from ..core.types import MULTI_CLUE, MULTI_HOP, MULTI_MEMBER, Belief
from ..prompts import BELIEF_INIT_WITH_FACTS_SYSTEMS, belief_init_retry_user, belief_init_with_facts_user
from .parsing import belief_kinds, clue_layout, forward_refs
from .sources import BANK_ONLY, FINAL, BeliefSource

#: The shapes whose gold beliefs can be written from facts.
FACT_SHAPES = (MULTI_HOP, MULTI_CLUE, MULTI_MEMBER)
# The subject of a fact written "the [property] of [entity] is [___]"
# (frames, webshaper): an entity name, not a nested description.
_SUBJECT_RE = re.compile(r"\bof \[([^\[\]]+)\] is \[___\]")
#: The version of the checks of a reply and of what the belief model reads
#: (``check_reply``, ``hidden_names``, ``leaked_names``, ``member_beliefs``,
#: ``facts_block``, ``writer_input``, ``given_beliefs``), in the bank key:
#: bump it whenever one of them changes so that a list kept before would now
#: be rejected (every query is asked again).  A check that only accepts more
#: needs no bump: a final failure's last reply is checked again when read
#: (``GoldFromFacts.recheck``).
GOLD_CHECK_VERSION = "4"
# Max tokens of the belief model's reply.
WRITER_MAX_TOKENS = 4096
#: Calls per query (``GoldFromFacts.max_attempts``): the first and up to 5 retries, each told what the
#: checks found in the list before (``prompts.belief_init_retry_user``,
#: not in the bank key: it changes only rejected lists).
MAX_ATTEMPTS = 6


_missing = set(FACT_SHAPES) - set(BELIEF_INIT_WITH_FACTS_SYSTEMS)
if _missing:
    raise ValueError(f"prompts/belief_init: no ---example_with_facts--- for {sorted(_missing)}")
#: The hash of the prompts of each shape, in the key of the gold bank.
PROMPT_HASHES = {shape: hashlib.sha1("\n".join((BELIEF_INIT_WITH_FACTS_SYSTEMS[shape], belief_init_with_facts_user(shape, "", ""))).encode("utf-8")).hexdigest()[:12]
                 for shape in FACT_SHAPES}


def _value_items(value: Any) -> List[str]:
    """The texts of a fact value, one per item of a list value: each as
    given and as an answer text (``rows.value_texts``: a whole float
    without its ".0")."""
    items = value if isinstance(value, list) else [value]
    return [t for t in dict.fromkeys(
        text.strip() for v in items if v is not None for text in [str(v)] + value_texts(v)) if t]


def _value_text(value: Any) -> str:
    """A fact value as the belief model reads it: a list value's items joined
    by ", " ("" for none)."""
    return ", ".join(t.strip() for t in value_texts(value) if t.strip())


def hidden_names(query: str, answers: List[str], facts: List[dict], allowed: Tuple[str, ...] = (),
                 entities: Tuple[str, ...] = ()) -> Tuple[List[str], List[str]]:
    """``(hidden, names)``: what no belief may state, the *answers*, every
    value (each item of a list value on its own), every bracketed fact
    subject (``_SUBJECT_RE``: a hop a fact without a value names) and every
    other entity name of the row (*entities*) that the query does not
    name, never an *allowed* name (a multi-member query's members, by any
    of their names); *names* all of them and the allowed names, so that a
    name inside a longer one does not count (``mentions``)."""
    names = [n for n in dict.fromkeys(
        [a.strip() for a in answers] + [t for f in facts for t in _value_items(f["value"])]
        + [m.strip() for f in facts for m in _SUBJECT_RE.findall(f["statement"])]
        + [e.strip() for e in entities]) if n]
    allowed_names = [n for a in allowed for n in entity_names(a)]
    free = {normalize(n) for n in allowed_names}
    others = names + [n for n in allowed_names if n not in names]
    return [n for n in names if normalize(n) not in free and not mentions(query, n, others)], others


def facts_block(facts: List[dict]) -> str:
    """The facts as the belief model reads them: ``F<k>: <statement> (value: ...)``."""
    return "\n".join(f"F{k}: {f['statement']} (value: {_value_text(f['value']) or 'not given'})"
                     for k, f in enumerate(facts, 1))


def _member_index(members: List[str]):
    """``split(text)``: ``(member, property)`` of a "<member>: <property>"
    belief *text* among *members*, else None.  A belief's member is the
    longest text before one of its colons that is a name of a member
    ("Paris, Texas: area" with a colon in the property too): the member's
    full name, else a shorter one (``entity_names``: "Drishyam" is the
    member "Drishyam", not "Drishyam (2015 film)"); a name of several
    members names none."""
    full: Dict[str, List[str]] = {}
    short: Dict[str, List[str]] = {}
    for m in members:
        full.setdefault(normalize(m), []).append(m)
        for n in dict.fromkeys(normalize(n) for n in entity_names(m)):
            short.setdefault(n, []).append(m)

    def split(text: str) -> Optional[Tuple[str, str]]:
        for cut in sorted((i for i, ch in enumerate(text) if ch == ":"), reverse=True):
            found = full.get(normalize(text[:cut])) or short.get(normalize(text[:cut]))
            if found:
                return (found[0], text[cut + 1:].strip()) if len(found) == 1 else None
        return None

    return split


def _writer_property(texts: List[str], given: List[str], members: List[str], split) -> Tuple[Optional[str], str]:
    """``(property, "")``: the property of the belief model's member beliefs
    *texts* (``member_beliefs``), one per given belief in the order of
    *members*, the same for every member and containing the dataset's
    label (the property of the *given* beliefs); ``(None, why)`` else."""
    if len(texts) < len(given):
        return None, f"{len(texts)} member beliefs for {len(given)} members"
    props = []
    for k, (text, member, own) in enumerate(zip(texts, members, given), 1):
        got, label = split(text), split(own)
        if got is None or got[0] != member:
            return None, f'B{k} does not name the member "{member}"'
        if label is None or f" {normalize(label[1])} " not in f" {normalize(got[1])} ":
            return None, f"B{k}'s property does not contain the given one"
        props.append(got[1])
    if len({normalize(p) for p in props}) > 1:
        return None, "the members' properties differ"
    return props[0], ""


def member_beliefs(texts: List[str], given: List[str], members: List[str]
                   ) -> Tuple[Optional[List[str]], List[str], List[str]]:
    """``(beliefs, [], warnings)``: a multi-member query's beliefs from the
    belief model's belief *texts* ("" for an item without a text): one
    "<member>: <property>" per member of *members* (in order, under its
    name), the belief model's property with the query's qualifiers when every
    member has it (``_writer_property``), else the *given* member beliefs
    (``GoldFromFacts.given_beliefs``, a warning), then the belief model's last
    belief, the aggregate; the belief model's beliefs between the members and
    the aggregate are left out (a warning).  ``(None, problems, [])``
    when there are no given beliefs or the last belief has no text or is
    a member's."""
    if not given:
        return None, ["no given member beliefs"], []
    aggregate = texts[-1]
    if not aggregate:
        return None, ["the last belief has no text"], []
    split = _member_index(members)
    if normalize(aggregate) in {normalize(g) for g in given} or split(aggregate) is not None:
        return None, ["the last belief is a member, not the aggregate"], []
    written, warnings = texts[:-1], []
    if len(written) > len(given):
        warnings.append(f"left out beliefs before the aggregate: {written[len(given):]}")
    prop, why = _writer_property(written, given, members, split)
    if prop is None:
        warnings.append(f"member beliefs: kept the given ones ({why})")
        return list(given) + [aggregate], [], warnings
    return [f"{m}: {prop}" for m in members] + [aggregate], [], warnings


def _outside_names(text: str, names: List[str]) -> List[str]:
    """The parts of *text* (normalized, ``names.normalize``) between its
    occurrences of *names*, the longest name first."""
    padded = f" {normalize(text)} "
    for n in sorted({normalize(x) for x in names} - {""}, key=len, reverse=True):
        while f" {n} " in padded:
            padded = padded.replace(f" {n} ", " \n ")
    return padded.split("\n")


def leaked_names(texts: List[str], hidden: List[str], others: List[str],
                 members: Tuple[str, ...] = ()) -> List[str]:
    """The *hidden* names (``hidden_names``) that *texts* state, looked
    for outside the names of the *members* (a multi-member query's) they
    state: "Kawabata award" is not stated by "Yasunari Kawabata: award
    received"."""
    allowed = [n for m in members for n in entity_names(m)]
    parts = [part for t in texts for part in _outside_names(t, allowed)]
    return [n for n in hidden if any(mentions(part, n, others) for part in parts)]


def check_reply(data: Dict[str, Any], shape: str, hidden: List[str], others: List[str],
                members: Tuple[str, ...] = (), given: Tuple[str, ...] = ()
                ) -> Tuple[Optional[List[str]], List[str], List[str]]:
    """``(texts, [], warnings)``: the belief texts of the reply of the
    belief model of a *shape* query (``FACT_SHAPES``; a multi-member query's:
    one per member of *members*, then the belief model's aggregate,
    ``member_beliefs`` with its *given* member beliefs, the warnings its
    own), or ``(None, problems, [])``.  A belief without a text fails
    the reply, except a multi-member query's member belief (code writes
    those)."""
    raw = data.get("beliefs")
    if not isinstance(raw, list) or not raw:
        return None, ["no belief list"], []
    texts = []
    for item in raw:
        text = str(item.get("text") or "").strip() if isinstance(item, dict) else ""
        if not text and shape != MULTI_MEMBER:
            return None, ["a belief without a text"], []
        texts.append(text)
    warnings: List[str] = []
    if shape == MULTI_MEMBER:
        texts, problems, warnings = member_beliefs(texts, list(given), list(members))
        if texts is None:
            return None, problems, []
    problems = []
    if len(set(texts)) < len(texts):
        problems.append("two beliefs with the same text")
    leaked = leaked_names(texts, hidden, others, members)
    if leaked:
        problems.append("the beliefs state hidden names " + ", ".join(f'"{n}"' for n in leaked))
    if shape == MULTI_CLUE:
        problems += clue_layout(texts)
    problems += forward_refs(texts)
    return (None, problems, []) if problems else (texts, [], warnings)


class GoldFromFacts(BeliefSource):
    """The gold beliefs of a *shape* query from its facts
    (``query_facts``, by the subclass), with the texts of belief model
    *model* (the run's ``belief_model``; its bank id,
    ``init.factory.bank_model_id``, in the bank key and the info as
    ``model``).  *llm_client*: a client of *model*; None: the bank is only
    read (a query not banked cannot be written)."""

    #: Where the rows and facts come from, in the bank key.
    SOURCE = ""
    #: The calls of a query before its failure is final (``BankedBeliefSource``).
    max_attempts = MAX_ATTEMPTS

    def __init__(self, shape: str, model: str, llm_client: Any = None) -> None:
        if shape not in FACT_SHAPES:
            raise ValueError(f"gold beliefs from facts need a shape of {FACT_SHAPES}, not {shape}")
        self.shape = shape
        self.model = model
        self._llm_client = llm_client
        self._writer: Optional[JsonWriter] = None
        self._writer_lock = threading.Lock()
        # ``_inputs`` per query, from the bank key (``query_bank_fields``)
        # until ``get`` takes it.
        self._inputs_cache: Dict[Tuple[str, str], Tuple[Optional[dict], Any, Tuple[str, ...], List[str],
                                                        List[str]]] = {}

    @property
    def bank_fields(self) -> Dict[str, Any]:
        return {"model": self.model, "source": self.SOURCE, "query_shape": self.shape,
                "prompt": PROMPT_HASHES[self.shape], "checks": GOLD_CHECK_VERSION}

    def query_bank_fields(self, query_id: Optional[str], query: str) -> Dict[str, Any]:
        """The hash of what the belief model reads and the checks use for the
        query (its facts block or given beliefs, hidden names and members);
        None without facts (nothing is banked)."""
        inputs = self._inputs(str(query_id), query)
        if inputs[0] is None:
            return {"facts": None}
        row, facts, members, hidden, _ = inputs
        text = json.dumps([self.writer_input(facts, self.given_beliefs(row)), hidden, list(members)],
                          ensure_ascii=False)
        return {"facts": hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]}

    def _writer_client(self) -> JsonWriter:
        with self._writer_lock:
            if self._writer is None:
                if self._llm_client is None:
                    raise RuntimeError(f"gold beliefs of {self.model}: no LLM client, the bank is read only "
                                       "(build the source with build_belief_source to write missing ones)")
                self._writer = JsonWriter(self.model, WRITER_MAX_TOKENS, self._llm_client)
            return self._writer

    def query_facts(self, query_id: str, query: str) -> Tuple[Optional[dict], List[dict], Optional[str]]:
        """``(row, facts, None)``: the query's row and the facts that give
        the belief model something (a value or a gold passage); ``(None, [],
        why)`` when it has none."""
        raise NotImplementedError

    def answers(self, row: dict) -> List[str]:
        """The query's answer texts (hidden from the beliefs): its answer
        and the other accepted ones (``answer_aliases``, MuSiQue)."""
        texts = [str(a).strip() for a in [row.get("answer"), *(row.get("answer_aliases") or [])]]
        return list(dict.fromkeys(t for t in texts if t))

    def members(self, row: dict) -> Tuple[str, ...]:
        """A multi-member query's members (named by its beliefs)."""
        return ()

    def given_beliefs(self, row: dict) -> Tuple[str, ...]:
        """The beliefs the belief model is given (a multi-member query's member
        beliefs); none by default."""
        return ()

    @staticmethod
    def writer_input(facts: List[dict], given: Tuple[str, ...]) -> str:
        """What the belief model reads besides the query: the *given* beliefs,
        "B<k>: <text>" each, else the facts (``facts_block``)."""
        if given:
            return "\n".join(f"B{k}: {text}" for k, text in enumerate(given, 1))
        return facts_block(facts)

    def entities(self, row: dict) -> Tuple[str, ...]:
        """The row's entity names (``rows.py`` ``entity_names``: InfoSeek's
        tree, the answer's forms among them), hidden unless the query names
        them."""
        return tuple(row.get("entity_names") or ())

    def _inputs(self, query_id: str, query: str, take: bool = False,
                ) -> Tuple[Optional[dict], Any, Tuple[str, ...], List[str], List[str]]:
        """``(row, facts, members, hidden, others)`` of the query
        (``hidden_names``); ``(None, why, (), [], [])`` without facts.
        Computed once per query: kept until *take* (``get``) removes it."""
        key = (query_id, query)
        cached = self._inputs_cache.pop(key, None) if take else self._inputs_cache.get(key)
        if cached is not None:
            return cached
        inputs = self._compute_inputs(query_id, query)
        if not take:
            self._inputs_cache[key] = inputs
        return inputs

    def _compute_inputs(self, query_id: str, query: str,
                        ) -> Tuple[Optional[dict], Any, Tuple[str, ...], List[str], List[str]]:
        row, facts, why = self.query_facts(query_id, query)
        if row is None:
            return None, why, (), [], []
        members = self.members(row)
        hidden, others = hidden_names(query, self.answers(row), facts, members, self.entities(row))
        return row, facts, members, hidden, others

    def get(self, query_id: Optional[str], query: str) -> Tuple[List[Belief], Dict[str, Any]]:
        base: Dict[str, Any] = {"model": self.model, "query_shape": self.shape, "belief_source": GOLD_BELIEFS}
        row, facts, members, hidden, others = self._inputs(str(query_id), query, take=True)
        if row is None:
            return [], {**base, "errors": [f"gold beliefs: {facts}"]}
        if self._llm_client is None:
            # A read-only source (no LLM client): not a call failure
            # (``sources.INIT_CALL_ERRORS``), not banked.
            return [], {**base, "errors": [f"gold beliefs: not banked, no LLM client of {self.model} to "
                                           "write them"]}
        given = self.given_beliefs(row)
        messages = [{"role": "system", "content": BELIEF_INIT_WITH_FACTS_SYSTEMS[self.shape]},
                    {"role": "user", "content": belief_init_with_facts_user(
                        self.shape, query, self.writer_input(facts, given))}]
        rejected: List[Dict[str, Any]] = []
        for attempt in range(1, self.max_attempts + 1):
            try:
                data, raw = self._writer_client().chat(messages)
            except Exception as e:  # noqa: BLE001 - not banked; asked again next run
                return [], {**base, "errors": [f"gold beliefs: writer: {e}"]}   # sources.INIT_CALL_ERRORS
            if data is None:
                texts, problems, warnings = None, ["the reply is not a JSON object"], []
            else:
                texts, problems, warnings = check_reply(data, self.shape, hidden, others, members, given)
            if texts is not None:
                break
            rejected.append({"reply": raw, "problems": problems})
            if attempt < self.max_attempts:
                messages += [{"role": "assistant", "content": raw},
                             {"role": "user", "content": belief_init_retry_user(problems)}]
        bank_only = {"row": {**row, "facts": facts}, **({"rejected": rejected} if rejected else {})}
        if texts is None:
            return [], {**base, "errors": [f"gold beliefs: rejected: {'; '.join(problems)}"], FINAL: True,
                        "attempts": attempt, BANK_ONLY: bank_only}
        return self._accepted(texts, warnings, {**base, "errors": [], "attempts": attempt, BANK_ONLY: bank_only})

    def _accepted(self, texts: List[str], warnings: List[str], info: Dict[str, Any]
                  ) -> Tuple[List[Belief], Dict[str, Any]]:
        beliefs = [Belief(id=f"B{k}", text=text, kind=kind)
                   for k, (text, kind) in enumerate(zip(texts, belief_kinds(self.shape, texts)), 1)]
        return beliefs, ({**info, "warnings": warnings} if warnings else info)

    def recheck(self, query_id: Optional[str], query: str, rec: Dict[str, Any]
                ) -> Optional[Tuple[List[Belief], Dict[str, Any]]]:
        """The beliefs of the banked final failure *rec* when one of its
        rejected replies (the latest first) passes the checks now (a check
        that accepts more, e.g. a one-clue target "meets B1"); None
        otherwise (also for a failure banked before the replies were
        kept).  No LLM call."""
        rejected = (rec.get(BANK_ONLY) or {}).get("rejected") or []
        if not rejected:
            return None
        row, _, members, hidden, others = self._compute_inputs(str(query_id), query)   # not kept: no get follows
        if row is None:
            return None
        given = self.given_beliefs(row)
        for item in reversed(rejected):
            data = parse_json_object(item.get("reply") or "")
            if not isinstance(data, dict):
                continue
            texts, _, warnings = check_reply(data, self.shape, hidden, others, members, given)
            if texts is None:
                continue
            base = {"model": self.model, "query_shape": self.shape, "belief_source": GOLD_BELIEFS}
            return self._accepted(texts, warnings, {**base, "errors": [], "rechecked": True,
                                                    "attempts": rec["info"].get("attempts") or 1,
                                                    BANK_ONLY: rec[BANK_ONLY]})
        return None


def useful_facts(facts: List[dict]) -> List[dict]:
    """The *facts* that give the belief model something: a value or a gold passage."""
    return [f for f in facts if _value_text(f.get("value")) or f.get("doc_ids")]


def gold_inputs(dataset: str, split: Optional[str] = None,
                data_root: Optional[Path | str] = None) -> Tuple[Path, Path]:
    """``(queries, annotations)``: the files the gold beliefs of *dataset*
    are made from, under *data_root* (the run's ``--data-path``; None:
    ``layout.dataset_root``): a training dataset's one queries file of
    every split, trqa_test's and musique's of subset *split*."""
    root = Path(data_root) if data_root is not None else dataset_root(dataset)
    queries = queries_base(root, ALL_SPLIT if dataset in BUILT_DATASETS else split, dataset).with_suffix(".jsonl")
    return queries, annotations_path(dataset, root, split=split)


def require_inputs(*paths: Path) -> None:
    """Stop when a file the gold beliefs are made from is not on disk (no
    query would get any, each with its own "no facts")."""
    for path in paths:
        if not Path(path).exists():
            raise FileNotFoundError(f"gold beliefs: {path} not found (the gold beliefs are made from it)")


class FactGoldBeliefs(GoldFromFacts):
    """The gold beliefs of a query of *dataset* (a training dataset, or
    musique: its *split*) from its row (the queries file) and its facts
    (the annotations file; ``gold_inputs`` under *data_root*), read at the
    first query."""

    # A bank field: kept as named when only the training datasets had facts (also musique's).
    SOURCE = "training_dataset_facts"

    def __init__(self, dataset: str, model: str, llm_client: Any = None,
                 data_root: Optional[Path | str] = None, split: Optional[str] = None) -> None:
        super().__init__(DATASET_SPECS[dataset].query_shape, model, llm_client)
        self.path, self.annotations = gold_inputs(dataset, split, data_root)
        require_inputs(self.path, self.annotations)
        self._loaded: Optional[Tuple[Dict[str, dict], Dict[str, dict]]] = None
        self._load_lock = threading.Lock()

    def _data(self) -> Tuple[Dict[str, dict], Dict[str, dict]]:
        """The rows and the annotation lines, by query id (read once)."""
        with self._load_lock:
            if self._loaded is None:
                self._loaded = ({str(r["id"]): r for r in iter_jsonl(self.path)}, read_facts(self.annotations))
            return self._loaded

    def query_facts(self, query_id: str, query: str) -> Tuple[Optional[dict], List[dict], Optional[str]]:
        rows, lines = self._data()
        row = rows.get(query_id)
        if row is None:
            return None, [], f"no row for query {query_id} in {self.path}"
        if row["text"] != query:
            return None, [], f"the query of {query_id} in {self.path} differs"
        facts = useful_facts((lines.get(query_id) or {}).get("facts") or [])
        if not facts:
            return None, [], "no facts"
        return row, facts, None
