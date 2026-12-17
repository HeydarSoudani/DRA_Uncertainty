"""The gold beliefs of a multi-member query, written from its members
(``fact_gold.GoldFromFacts``) when the belief model first needs them, and
banked (the producer of a ``BankedBeliefSource`` over the gold bank,
``layout.belief_bank_path(..., "gold")``):

    MemberGoldBeliefs   a query of trqa_test (wiki1, wiki2, ecommerce) or
                        of a TRQA training dataset (trqa_wiki12_val,
                        trqa_ecommerce_val): its row of the queries file
                        (trqa_test: ``queries_{subset}.jsonl``; a training
                        dataset: ``layout.gold_beliefs_path``) with its
                        members, property and aggregation from its
                        annotation line (``layout.annotations_path``,
                        ``training_datasets/annotation/facts.member_rows``)

The annotation lines of trqa_test and of the training datasets are made
the same way from TRQA's intermediate info
(``training_datasets/trqa_val/files.annotation_line``): one fact per
member, named by the page title of its first document.  Each member is
one fact, "the <property> of <member> is [___]" with its value, a list
value with its items (``member_facts``; the annotation line keeps no
statement of its own); the belief model never reads these facts, they give the
values hidden from the beliefs (``fact_gold.hidden_names``) and the row
banked with them.  What the query computes is no fact, the query states
it.  The belief model reads the given member beliefs (``given_beliefs``): one
"<member>: <property>" per member, in the facts' order, under its page
title, with TRQA's property label; it gets the multi-member init prompt
with facts (its ``---*_with_facts---`` sections), copies them, adds the
query's qualifiers to the property and adds the aggregate.  Code keeps
the members' names and order (``fact_gold.member_beliefs``), so the
members are the annotation's, never the belief model's choice.  The members are
never hidden from the beliefs, by any of their names
(``fact_gold.hidden_names``; the row's ``entity_names`` are the members'
names, TRQA's labels among them).
"""

import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from indexing_corpus_dataset.training_datasets.annotation.facts import read_member_rows
from indexing_corpus_dataset.training_datasets.annotation.rows import value_texts

from ..core.types import MULTI_MEMBER
from .fact_gold import GoldFromFacts, gold_inputs, require_inputs


def _number(text: str) -> Any:
    """*text* as a number when it is one (TRQA's answer "26832.0" as
    26832.0), else *text*."""
    try:
        return float(text)
    except (TypeError, ValueError):
        return text


def member_facts(row: dict) -> List[dict]:
    """The facts of a multi-member *row*: one per member, "the <property>
    of <member> is [___]" with its value as TRQA gives it (a list value
    keeps its items: each is hidden on its own, ``fact_gold.hidden_names``)
    and documents."""
    prop = row.get("property") or "value"
    return [{"statement": f"the {prop} of {m['entity']} is [___]", "value": m["value"],
             "doc_ids": list(m["doc_ids"])}
            for m in row["members"]]


class MemberGoldBeliefs(GoldFromFacts):
    """The gold beliefs of a query of *dataset* whose gold beliefs are its
    members: its row of the dataset's queries file with its members,
    property and aggregation from its annotation line (``gold_inputs``
    under *data_root*, the run's ``--data-path``; None:
    ``layout.dataset_root``), read at the first query (*split*:
    trqa_test's subset; a training dataset has one file of every split).
    A query without members or with another query text has none.  A
    rejected list is asked again as the fact producer's (``max_attempts``
    calls, then silver beliefs)."""

    SOURCE = "dataset_annotations"

    def __init__(self, dataset: str, model: str, llm_client: Any = None, split: Optional[str] = None,
                 data_root: Optional[Path | str] = None) -> None:
        super().__init__(MULTI_MEMBER, model, llm_client)
        self.path, self.annotations = gold_inputs(dataset, split, data_root)
        require_inputs(self.path, self.annotations)
        self._rows: Optional[Dict[str, dict]] = None
        self._load_lock = threading.Lock()

    def _member_rows(self) -> Dict[str, dict]:
        """The member rows by query id (read once)."""
        with self._load_lock:
            if self._rows is None:
                self._rows = read_member_rows(self.path, self.annotations)
            return self._rows

    def row(self, query_id: str, query: str) -> Tuple[Optional[dict], Optional[str]]:
        row = self._member_rows().get(query_id)
        if row is None:
            return None, f"no row for query {query_id} in {self.path}"
        if not row["members"]:
            return None, "no members (the source states no set)"
        if row["text"] != query:
            return None, f"the query of {query_id} in {self.path} differs"
        return row, None

    def query_facts(self, query_id: str, query: str) -> Tuple[Optional[dict], List[dict], Optional[str]]:
        row, why = self.row(query_id, query)
        if row is None:
            return None, [], why
        # Every member is a fact, with or without a value: the belief model lists
        # every member of the set.
        return row, member_facts(row), None

    def answers(self, row: dict) -> List[str]:
        """The answer as the query file states it and as a number's text
        (TRQA's "26832.0" also as "26832")."""
        answer = str(row.get("answer") or "").strip()
        return list(dict.fromkeys(([answer] if answer else []) + value_texts(_number(answer))))

    def members(self, row: dict) -> Tuple[str, ...]:
        return tuple(m["entity"] for m in row["members"])

    def given_beliefs(self, row: dict) -> Tuple[str, ...]:
        """One "<member>: <property>" per member, with TRQA's property
        label ("value" without one)."""
        prop = row.get("property") or "value"
        return tuple(f"{m}: {prop}" for m in self.members(row))

    def entities(self, row: dict) -> Tuple[str, ...]:
        """None: the row's entity names are the members' (allowed)."""
        return ()
