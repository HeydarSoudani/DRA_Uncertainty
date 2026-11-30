"""The gold beliefs of a query written from its facts, made when the
belief model first needs them and banked (the producer of a
``BankedBeliefSource`` over the gold bank,
``layout.belief_bank_path(..., "gold")``):

    GoldFromFacts     the writer, whatever the facts come from
    FactGoldBeliefs   a query of a training dataset with annotated facts
                      (infoseek_hard, frames: multi-hop; webshaper:
                      multi-clue)

and, in ``trqa_gold.py``, the multi-member queries whose facts are their
members (trqa_test and the TRQA training datasets).

A writer LLM (the run's ``belief_model``, native reasoning off) gets the
belief init prompt of the query's shape with the query's facts (statement,
value, gold passages; ``prompts.BELIEF_INIT_WITH_FACTS_SYSTEMS``,
``belief_init/with_facts.txt`` and the shape's example with facts) and
replies as the initializer does: the facts only show which entities the
query needs and in which order, the beliefs are in the query's words.

The list is kept when it states neither the answer nor any fact value
(each item of a list value), bracketed fact subject or other entity name
of the row (``entity_names``) that the query does not name (a member a
multi-member belief names is never hidden, ``hidden_names``), has
the shape's layout (multi-clue: the target "meets B1 to B<k>"; multi-member:
one belief per member of the facts, then the aggregate,
``member_problems``) and refers only to earlier beliefs; else it fails for
good (the writer runs at temperature 0, so asking again gives the same
list): banked as final (``FINAL``), the query gets silver beliefs
(``FallbackBeliefSource``).  A reply that is not JSON fails for good too.

The bank key holds the writer, the prompt hash, the version of the checks
(``GOLD_CHECK_VERSION``) and, per query, a hash of what the writer reads
and the checks use (``query_bank_fields``), so changed facts or checks ask
again.  The queries and annotations files are read at the first query that
needs them (a producer built only to read the bank reads neither); a
missing file stops at construction.

Results:

- beliefs written: the beliefs (id, text, kind) and, in the bank only
  (``BANK_ONLY``), the row with its facts;
- rejected (a check failed, or the reply is not JSON): no beliefs, banked
  as final with the row;
- no facts, no row or another query text: no beliefs, not banked;
- the writer call failed (the API): no beliefs, not banked (asked again
  next run).
"""

import hashlib
import json
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from indexing_corpus_dataset.shared.layout import (
    ALL_SPLIT, BUILT_DATASETS, DATASET_SPECS, GOLD_BELIEFS, annotations_path, dataset_root, queries_base,
)
from indexing_corpus_dataset.training_datasets.annotation.facts import read as read_facts
from indexing_corpus_dataset.training_datasets.annotation.names import entity_names, mentions, normalize
from indexing_corpus_dataset.training_datasets.annotation.rows import value_texts
from indexing_corpus_dataset.training_datasets.llm import JsonWriter, ReplyError
from utils.io import iter_jsonl

from ..core.types import MULTI_CLUE, MULTI_HOP, MULTI_MEMBER, Belief
from ..prompts import BELIEF_INIT_WITH_FACTS_SYSTEMS, belief_init_with_facts_user
from .parsing import belief_kinds, clue_layout, forward_refs
from .sources import BANK_ONLY, FINAL, GOLD_BELIEF_MODEL, BeliefSource

#: The shapes whose gold beliefs can be written from facts.
FACT_SHAPES = (MULTI_HOP, MULTI_CLUE, MULTI_MEMBER)
# The subject of a fact written "the [property] of [entity] is [___]"
# (frames, webshaper): an entity name, not a nested description.
_SUBJECT_RE = re.compile(r"\bof \[([^\[\]]+)\] is \[___\]")
#: The version of the checks of a reply and of what the writer reads
#: (``check_reply``, ``hidden_names``, ``member_problems``,
#: ``facts_block``), in the bank key: bump it whenever one of them changes.
GOLD_CHECK_VERSION = "2"
# Max tokens of the writer's reply.
WRITER_MAX_TOKENS = 4096


_missing = set(FACT_SHAPES) - set(BELIEF_INIT_WITH_FACTS_SYSTEMS)
if _missing:
    raise ValueError(f"prompts/belief_init: no ---example_with_facts--- for {sorted(_missing)}")
#: The hash of the prompts of each shape, in the key of the gold bank.
PROMPT_HASHES = {shape: hashlib.sha1("\n".join((BELIEF_INIT_WITH_FACTS_SYSTEMS[shape], belief_init_with_facts_user("", ""))).encode("utf-8")).hexdigest()[:12]
                 for shape in FACT_SHAPES}


def _value_items(value: Any) -> List[str]:
    """The texts of a fact value, one per item of a list value: each as
    given and as an answer text (``rows.value_texts``: a whole float
    without its ".0")."""
    items = value if isinstance(value, list) else [value]
    return [t for t in dict.fromkeys(
        text.strip() for v in items if v is not None for text in [str(v)] + value_texts(v)) if t]


def _value_text(value: Any) -> str:
    """A fact value as the writer reads it: a list value's items joined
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
    """The facts as the writer reads them: ``F<k>: <statement> (value: ...)``."""
    return "\n".join(f"F{k}: {f['statement']} (value: {_value_text(f['value']) or 'not given'})"
                     for k, f in enumerate(facts, 1))


def member_problems(texts: List[str], members: List[str]) -> List[str]:
    """What the multi-member belief *texts* get wrong against the layout:
    one "<member>: <property>" per member of *members* (by any of its
    names, ``entity_names``; in any order), then the aggregate; [] when
    none.  A belief's member is the longest text before one of its colons
    that is a name of a member ("Paris, Texas: area" with a colon in the
    property too): the member's full name, else a shorter one
    (``entity_names``: "Drishyam" is the member "Drishyam", not
    "Drishyam (2015 film)"); a name of several members names none."""
    full: Dict[str, List[str]] = {}
    short: Dict[str, List[str]] = {}
    for m in members:
        full.setdefault(normalize(m), []).append(m)
        for n in dict.fromkeys(normalize(n) for n in entity_names(m)):
            short.setdefault(n, []).append(m)

    def member_of(text: str) -> Optional[str]:
        for cut in sorted((i for i, ch in enumerate(text) if ch == ":"), reverse=True):
            name = normalize(text[:cut])
            found = full.get(name) or short.get(name)
            if found:
                return found[0] if len(found) == 1 else None
        return None

    if len(texts) < 2:
        return ["no member and aggregate beliefs"]
    out = []
    if member_of(texts[-1]) is not None:
        out.append("the last belief is a member, not the aggregate")
    got = [member_of(t) for t in texts[:-1]]
    unknown = [t for t, m in zip(texts[:-1], got) if m is None]
    if unknown:
        out.append("beliefs that are no member of the facts: " + ", ".join(f'"{t}"' for t in unknown))
    missing = [m for m in members if m not in got]
    if missing:
        out.append("members without a belief: " + ", ".join(f'"{m}"' for m in missing))
    twice = [m for m in dict.fromkeys(got) if m is not None and got.count(m) > 1]
    if twice:
        out.append("members with two beliefs: " + ", ".join(f'"{m}"' for m in twice))
    return out


def _outside_names(text: str, names: List[str]) -> List[str]:
    """The parts of *text* (normalized, ``names.normalize``) between its
    occurrences of *names*, the longest name first."""
    padded = f" {normalize(text)} "
    for n in sorted({normalize(x) for x in names} - {""}, key=len, reverse=True):
        while f" {n} " in padded:
            padded = padded.replace(f" {n} ", " \n ")
    return padded.split("\n")


def check_reply(data: Dict[str, Any], shape: str, hidden: List[str], others: List[str],
                members: Tuple[str, ...] = ()) -> Tuple[Optional[List[str]], List[str]]:
    """``(texts, [])``: the reply's belief texts, or ``(None, problems)``;
    *members*: a multi-member query's members.  A hidden name is looked
    for outside the members' names a belief states ("Kawabata award" is
    not stated by "Yasunari Kawabata: award received")."""
    raw = data.get("beliefs")
    if not isinstance(raw, list) or not raw:
        return None, ["no belief list"]
    texts = []
    for item in raw:
        if not isinstance(item, dict) or not str(item.get("text") or "").strip():
            return None, ["a belief without a text"]
        texts.append(str(item["text"]).strip())
    problems = []
    if len(set(texts)) < len(texts):
        problems.append("two beliefs with the same text")
    allowed = [n for m in members for n in entity_names(m)]
    parts = [part for t in texts for part in _outside_names(t, allowed)]
    leaked = [n for n in hidden if any(mentions(part, n, others) for part in parts)]
    if leaked:
        problems.append("the beliefs state hidden names " + ", ".join(f'"{n}"' for n in leaked))
    if shape == MULTI_CLUE:
        problems += clue_layout(texts)
    if shape == MULTI_MEMBER:
        problems += member_problems(texts, list(members))
    problems += forward_refs(texts)
    return (None, problems) if problems else (texts, [])


class GoldFromFacts(BeliefSource):
    """The gold beliefs of a *shape* query from its facts
    (``query_facts``, by the subclass), with the texts of *writer* (an LLM
    name, the run's ``belief_model``; in the bank key:
    ``init.factory.bank_model_id``).  *llm_client*: a client of *writer*;
    None: an API client is created at the first call."""

    #: Where the rows and facts come from, in the bank key.
    SOURCE = ""

    def __init__(self, shape: str, writer: str, llm_client: Any = None) -> None:
        if shape not in FACT_SHAPES:
            raise ValueError(f"gold beliefs from facts need a shape of {FACT_SHAPES}, not {shape}")
        self.shape = shape
        self.writer_model = writer
        self._llm_client = llm_client
        self._writer: Optional[JsonWriter] = None
        self._writer_lock = threading.Lock()

    @property
    def bank_fields(self) -> Dict[str, Any]:
        return {"model": GOLD_BELIEF_MODEL, "source": self.SOURCE, "writer": self.writer_model,
                "query_shape": self.shape, "prompt": PROMPT_HASHES[self.shape], "checks": GOLD_CHECK_VERSION}

    def query_bank_fields(self, query_id: Optional[str], query: str) -> Dict[str, Any]:
        """The hash of what the writer reads and the checks use for the
        query (its facts block, hidden names and members); None without
        facts (nothing is banked)."""
        inputs = self._inputs(str(query_id), query)
        if inputs[0] is None:
            return {"facts": None}
        _, facts, members, hidden, _ = inputs
        text = json.dumps([facts_block(facts), hidden, list(members)], ensure_ascii=False)
        return {"facts": hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]}

    def _writer_client(self) -> JsonWriter:
        with self._writer_lock:
            if self._writer is None:
                self._writer = JsonWriter(self.writer_model, WRITER_MAX_TOKENS, self._llm_client)
            return self._writer

    def query_facts(self, query_id: str, query: str) -> Tuple[Optional[dict], List[dict], Optional[str]]:
        """``(row, facts, None)``: the query's row and the facts that give
        the writer something (a value or a gold passage); ``(None, [],
        why)`` when it has none."""
        raise NotImplementedError

    def answers(self, row: dict) -> List[str]:
        """The query's answer texts (hidden from the beliefs)."""
        answer = str(row.get("answer") or "").strip()
        return [answer] if answer else []

    def members(self, row: dict) -> Tuple[str, ...]:
        """A multi-member query's members (named by its beliefs)."""
        return ()

    def entities(self, row: dict) -> Tuple[str, ...]:
        """The row's entity names (``rows.py`` ``entity_names``: InfoSeek's
        tree, the answer's forms among them), hidden unless the query names
        them."""
        return tuple(row.get("entity_names") or ())

    def _inputs(self, query_id: str, query: str) -> Tuple[Optional[dict], Any, Tuple[str, ...], List[str], List[str]]:
        """``(row, facts, members, hidden, others)`` of the query
        (``hidden_names``); ``(None, why, (), [], [])`` without facts."""
        row, facts, why = self.query_facts(query_id, query)
        if row is None:
            return None, why, (), [], []
        members = self.members(row)
        hidden, others = hidden_names(query, self.answers(row), facts, members, self.entities(row))
        return row, facts, members, hidden, others

    def get(self, query_id: Optional[str], query: str) -> Tuple[List[Belief], Dict[str, Any]]:
        base: Dict[str, Any] = {"model": GOLD_BELIEF_MODEL, "query_shape": self.shape, "belief_source": GOLD_BELIEFS,
                                "writer": self.writer_model}
        row, facts, members, hidden, others = self._inputs(str(query_id), query)
        if row is None:
            return [], {**base, "errors": [f"gold beliefs: {facts}"]}
        bank_only = {"row": {**row, "facts": facts}}
        try:
            data = self._writer_client().ask(BELIEF_INIT_WITH_FACTS_SYSTEMS[self.shape],
                                             belief_init_with_facts_user(query, facts_block(facts)))
        except ReplyError:
            # The model's reply, not the API: at temperature 0 asking again
            # gives the same.
            return [], {**base, "errors": ["gold beliefs: rejected: reply is not JSON"], FINAL: True,
                        BANK_ONLY: bank_only}
        except Exception as e:  # noqa: BLE001 - not banked; asked again next run
            return [], {**base, "errors": [f"gold beliefs: writer: {e}"]}   # sources.INIT_CALL_ERRORS
        texts, problems = check_reply(data, self.shape, hidden, others, members)
        if texts is None:
            return [], {**base, "errors": [f"gold beliefs: rejected: {'; '.join(problems)}"], FINAL: True,
                        BANK_ONLY: bank_only}
        beliefs = [Belief(id=f"B{k}", text=text, kind=kind)
                   for k, (text, kind) in enumerate(zip(texts, belief_kinds(self.shape, texts)), 1)]
        return beliefs, {**base, "errors": [], BANK_ONLY: bank_only}


def useful_facts(facts: List[dict]) -> List[dict]:
    """The *facts* that give the writer something: a value or a gold passage."""
    return [f for f in facts if _value_text(f.get("value")) or f.get("doc_ids")]


def gold_inputs(dataset: str, split: Optional[str] = None,
                data_root: Optional[Path | str] = None) -> Tuple[Path, Path]:
    """``(queries, annotations)``: the files the gold beliefs of *dataset*
    are made from, under *data_root* (the run's ``--data-path``; None:
    ``layout.dataset_root``): a training dataset's one queries file of
    every split, trqa_test's of subset *split*."""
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
    """The gold beliefs of a query of training dataset *dataset* from its
    row (the queries file) and its facts (the annotations file;
    ``gold_inputs`` under *data_root*), read at the first query."""

    SOURCE = "training_dataset_facts"

    def __init__(self, dataset: str, writer: str, llm_client: Any = None,
                 data_root: Optional[Path | str] = None) -> None:
        super().__init__(DATASET_SPECS[dataset].query_shape, writer, llm_client)
        self.path, self.annotations = gold_inputs(dataset, data_root=data_root)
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
