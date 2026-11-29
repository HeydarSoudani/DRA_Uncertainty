"""frames, stage data_relevance: the facts, gold passages and binary qrels
of the prepared FRAMES questions (stage data_prepare: ``prepare.py``; each
record holds the chunk ids of its gold pages in corpus_wiki,
``features.page_chunks``).

    facts      one or more facts per gold page, written by an LLM from the
               question, the answer and the page titles (``facts.py``):
               the properties the question needs from the page, each with
               its value when the question or the answer states it, else
               unknown
    gold       each fact judged on the first chunks of its page, as many
               as the p95 page length of the gold pages
               (``WINDOW_QUANTILE``, ``select.chunk_window``), one call per
               (fact, chunk) pair (``gold_passages/select.facts_and_gold``),
               the judge checking a known value and extracting an unknown
               one; a chunk is relevant when the judge finds the value in
               it (the same one, for a known value); a page without a
               judged relevant chunk gets its first chunk (a Wikipedia
               page's lead)
    pages      a question is dropped when no gold page has a judged
               relevant chunk (``no_judged_page``) or fewer than half of
               them have a verified one, judged or the chunk of a
               one-chunk page (``few_verified_pages``,
               ``MIN_VERIFIED_SHARE``, ``select.pages_check``); FRAMES'
               pages are those the question needs
    rows       binary qrels (the relevant chunks); the row holds the
               question, the answer and the same chunks (split like every
               dataset, ``pipeline/splits.py``)

A question whose facts or judgments failed (a call error) stays
unprocessed and is taken first by the next run.
"""

from typing import List

from ...annotation import rows as annotation_rows
from ...config import BuildConfig, DatasetPaths
from ...gold_passages.select import annotations_of, chunk_window, facts_and_gold, gold_docs, qrels_of
from ...pipeline.relevance import Built
from .facts import SPEC

FACTS = SPEC
JUDGE = True
# The passages of a page each fact is judged on: its first ones, as many
# as the p95 page length of the dataset's gold pages (``chunk_window``;
# a longer page is a book or a report).
CHUNK_WINDOW = None
WINDOW_QUANTILE = 0.95
# The pages rule (``select.pages_check``): a question is dropped when no
# gold page has a judged relevant passage, or fewer than this share of its
# gold pages have a verified one (judged, or a one-passage Wikipedia page).
MIN_VERIFIED_SHARE = 0.5


def build(cfg: BuildConfig, paths: DatasetPaths, processed: List[dict]) -> Built:
    found = [(record, [dict(g) for g in record["gold"]]) for record in processed]
    window = chunk_window(paths, CHUNK_WINDOW, WINDOW_QUANTILE)
    kept, dropped, pending, section = facts_and_gold(cfg, paths, SPEC, found, window,
                                                      min_verified=MIN_VERIFIED_SHARE)
    return Built(rows=[annotation_rows.row(item["record"], gold_docs(item)) for item in kept],
                 qrels=qrels_of(kept), annotations=annotations_of(kept),
                 kept=[item["record"] for item in kept], dropped=dropped, pending=pending,
                 pending_reason="with a failed call (facts or judge)", sections={"gold_passages": section})
