"""A TRQA training dataset: the checks of stage data_prepare, in order.

    ambiguous_id   an id that names two different questions in one TRQA
                   split (their qrels and intermediate info cannot be told
                   apart): both dropped (``ambiguous_id``)
    test_overlap   a question that is also a trqa_test question
                   (``test_overlap``)
    duplicate      a repeated question (its first row kept)
    answer         empty (``answer_invalid``)
    no_gold        no qrels (``no_gold``)
    pages          a qrels document not in the corpus (trqa_test's), or
                   without text (``page_not_in_corpus``, ``page_empty``)
"""

from collections import Counter
from typing import List, Optional

from indexing_corpus_dataset.shared.layout import (
    TRQA_SUBSETS, TRQA_TEST, dataset_root, queries_base,
)
from utils.io import iter_jsonl

from ....shared.doc_lookup import CorpusLookup
from ...pipeline.checks import answer_check, duplicate_check, no_gold_check, question_key
from ...pipeline.funnel import Funnel
from .trqa import require_corpus


def _test_texts() -> set:
    """The questions of trqa_test (every subset; built first,
    ``trqa_test/build_trqa_test.py``)."""
    texts = set()
    for subset in TRQA_SUBSETS:
        path = queries_base(dataset_root(TRQA_TEST), subset).with_suffix(".jsonl")
        if not path.exists():
            raise SystemExit(f"the test overlap check needs {path}: build trqa_test first "
                             "(src/indexing_corpus_dataset/trqa_test/build_trqa_test.py)")
        texts.update(question_key(row["text"]) for row in iter_jsonl(path))
    return texts


def run(cfg, paths, funnel: Funnel) -> dict:
    counts = Counter((r["source"], r["id"]) for r in funnel.kept)
    if len({r["id"] for r in funnel.kept}) != len({(r["source"], r["id"]) for r in funnel.kept}):
        raise SystemExit("query ids collide between the TRQA validation splits")
    funnel.apply("ambiguous_id", lambda r: [{"status": "ambiguous_id"}] if counts[(r["source"], r["id"])] > 1 else None)
    test = _test_texts()
    funnel.apply("test_overlap", lambda r: [{"status": "test_overlap"}] if question_key(r["question"]) in test else None)
    funnel.apply("duplicate", duplicate_check())
    funnel.apply("answer", answer_check)
    funnel.apply("no_gold", no_gold_check)

    corpus = require_corpus(paths.corpus, f"{paths.dataset} data_prepare")
    texts = CorpusLookup(corpus).get({g["id"] for r in funnel.kept for g in r["gold"]})

    def pages(record: dict) -> Optional[List[dict]]:
        reasons = []
        for g in record["gold"]:
            if g["id"] not in texts:
                reasons.append({"status": "page_not_in_corpus", "doc": g["id"]})
            elif not texts[g["id"]]["text"].strip():
                reasons.append({"status": "page_empty", "doc": g["id"]})
        return reasons or None

    funnel.apply("pages", pages)
    for record in funnel.kept:
        record["features"] = {}
    return {"corpus": str(corpus)}
