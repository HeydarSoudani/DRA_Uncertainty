"""A TRQA training dataset, stage data_relevance: the gold annotation of
its prepared validation questions (stage data_prepare: ``prepare.py``;
each record holds TRQA's intermediate info and qrels rows, ``meta``), in
the folder of the training datasets:

    queries/{dataset}.jsonl     one row per question (``data_component/annotation/rows.py``:
                                id, text, answer, source ``trqa_wiki1`` /
                                ``trqa_wiki2`` / ``trqa_ecommerce``, split,
                                gold passages)
    qrels/{dataset}.txt         TRQA's qrels rows, unchanged (the query ids
                                of the collections do not collide)
    annotations/{dataset}.jsonl one line per question (``data_component/annotation/facts.py``,
                                ``member_line``; ``annotation/trqa_files.annotation_line``):
                                one fact per member of the intermediate
                                info (its entity, documents and value), the property label and the
                                aggregation

The rows and lines (``rows.member_row``) come from the intermediate info:
the set with the members and their values and each member's documents
(``entity_values[].passage_ids``), each member named by the page title (the
first line) of its first document in trqa_test's corpus
(``annotation/trqa_files.member_titles``, read by id with ``CorpusLookup``).  No judge: the
qrels are TRQA's.  No corpus and no index of its own: the dataset searches
trqa_test's (``layout._CORPUS_OF``).  No LLM call: the gold belief texts are made
by the belief model when it first needs them (stage teacher,
``uncertainty_quantification/methods/belief_model/init/trqa_gold.py``, as trqa_test's at inference).
The split: ``pipeline/relevance.finish``.
"""

from typing import List

from ....doc_lookup import CorpusLookup
from ....annotation import rows as annotation_rows
from ...config import BuildConfig, DatasetPaths
from ...pipeline.relevance import Built
from ....annotation.trqa_files import annotation_line, docs_of, member_titles, require_corpus

FACTS = None
JUDGE = False
CHUNK_WINDOW = None
WINDOW_QUANTILE = None


def build(cfg: BuildConfig, paths: DatasetPaths, processed: List[dict]) -> Built:
    corpus = require_corpus(paths.corpus, f"{paths.dataset} data_relevance")
    titles = member_titles(CorpusLookup(corpus), [r["meta"]["info"] for r in processed])
    member_rows = [annotation_rows.member_row(r["id"], r["source"], r["question"], r["answer"], r["meta"]["info"],
                                              docs_of(r["meta"]["qrels"]).get(r["id"], []), titles)
                   for r in processed]
    return Built(rows=[annotation_rows.query_row(r) for r in member_rows],
                 qrels={r["id"]: list(r["meta"]["qrels"]) for r in processed},
                 annotations={r["id"]: annotation_line(r) for r in member_rows}, kept=processed)
