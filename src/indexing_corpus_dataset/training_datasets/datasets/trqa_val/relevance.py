"""trqa_val, stage data_relevance: the gold annotation of the prepared TRQA
wiki1 + wiki2 validation questions (stage data_prepare: ``prepare.py``;
each record holds TRQA's intermediate info and qrels rows, ``meta``), in
the folder of the training datasets:

    queries/trqa_val.jsonl     one row per question (``annotation/rows.py``:
                               id, text, answer, source ``trqa_wiki1`` /
                               ``trqa_wiki2``, split, gold passages)
    qrels/trqa_val.txt         TRQA's qrels rows, unchanged (the query ids
                               of the two collections do not collide)
    annotations/trqa_val.jsonl one line per question (``annotation/facts.py``,
                               ``member_line``): one fact per member of the
                               intermediate info (its entity, statement
                               ``the [p] of [e] is [___]``, documents and
                               value), the property label and the
                               aggregation

The rows and lines (``rows.member_row``) come from the intermediate info:
the set with the members and their values and each member's documents
(``entity_values[].passage_ids``), each member named by the page title (the
first line) of its first document in ``wiki_partial``
(``trqa.member_titles``, read by id with ``CorpusLookup``).  No judge: the
qrels are TRQA's.  No corpus and no index: the dataset searches TRQA's
``wiki_partial`` (``layout._SHARED_CORPUS``).  No LLM call: the gold belief texts are made
by the belief model when it first needs them (stage teacher,
``belief_model_component/init/trqa_gold.py``, as TRQA's at inference).
The split: ``pipeline/relevance.finish``.
"""

from typing import List

from indexing_corpus_dataset.shared.layout import default_corpus_path

from ....shared.doc_lookup import CorpusLookup
from ...annotation import facts as annotation_facts
from ...annotation import rows as annotation_rows
from ...config import BuildConfig, DatasetPaths
from ...gold_passages.facts import property_statement
from ...pipeline.relevance import Built
from .trqa import docs_of, member_titles

FACTS = None
JUDGE = False
CHUNK_WINDOW = None
WINDOW_QUANTILE = None


def annotation_line(row: dict) -> dict:
    """The annotation line of a multi-member row (``rows.member_row``): one
    fact per member, ``the [p] of [member] is [___]`` (the member itself
    without a property label)."""
    prop = row["property"]
    facts = [{"entity": m["entity"],
              "statement": property_statement(m["entity"], prop, None) if prop else f"[{m['entity']}]",
              "doc_ids": m["doc_ids"], "value": m["value"]} for m in row["members"]]
    return annotation_facts.member_line(row["id"], facts, prop, row["aggregation"])


def build(cfg: BuildConfig, paths: DatasetPaths, processed: List[dict]) -> Built:
    titles = member_titles(CorpusLookup(default_corpus_path("trqa_val")), [r["meta"]["info"] for r in processed])
    member_rows = [annotation_rows.member_row(r["id"], r["source"], r["question"], r["answer"], r["meta"]["info"],
                                              docs_of(r["meta"]["qrels"]).get(r["id"], []), titles)
                   for r in processed]
    return Built(rows=[annotation_rows.query_row(r) for r in member_rows],
                 qrels={r["id"]: list(r["meta"]["qrels"]) for r in processed},
                 annotations={r["id"]: annotation_line(r) for r in member_rows}, kept=processed)
