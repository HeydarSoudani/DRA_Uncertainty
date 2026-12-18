"""openresearcher, stage data_relevance: the facts, gold passages and binary
qrels of the prepared OpenResearcher questions (stage data_prepare:
``prepare.py``; each record holds its gold pages found in the corpus,
``features.pages``, and their chunk ids in corpus_wiki or corpus_web,
``features.page_chunks``).

    facts      one LLM call per question (``facts.py``) writes the facts
               the question and the answer state (TRQA's ``the [p] of [e]
               is [v]``, a value only when the question or the answer
               states it) and maps each to the gold pages likely to state
               it, from the pages' titles (a web page by the title the
               release gives it, else by its address, ``url_words``), and
               marks the answer facts (``answer``: the fact names the
               answer or states a claim of the answer)
    gold       each fact judged on the first passages of its pages, as
               many as the p90 page length of the gold pages
               (``WINDOW_QUANTILE``, ``select.chunk_window``), one call per
               (fact, passage) pair (``gold_passages/select.facts_and_gold``):
               a known value checked, an unknown one extracted; a fact
               without a page is not judged, nor a page no fact maps to
               (no ``spread``: the LLM saw each page's title or address,
               and a page it maps no fact to is a search hit about none;
               spreading cost most of the judge calls for few relevant
               passages); a passage is relevant when the judge finds
               the fact in it; a page no fact maps to gets no passage
               (``not_routed``); a mapped page without a judged relevant
               passage: a Wikipedia page gets its first passage, a web page
               none (``not_found``); a question left with no relevant passage is
               dropped (``no_gold_passage``)
    pages      a question is dropped when no gold page has a judged
               relevant passage (``no_judged_page``) or fewer than 30% of
               its gold pages some fact is judged on have a judged one
               (``few_verified_pages``, ``MIN_VERIFIED_SHARE``,
               ``select.pages_check``): as webshaper, the pages are search
               hits and the pages the release's agent read, not only those
               the question needs
    answer     a question is dropped when none of its answer facts has a
               judged relevant passage (``answer_not_verified``,
               ``select.answer_check``): its passages must support the
               answer, not only the question's clues; the LLM marks the
               answer facts, so a long answer (several claims) is checked
               as a short one
    rows       binary qrels (the relevant passages); the row holds the
               question, the answer and the same passages; the annotation
               line adds the answer's word count (``answer_words``,
               ``features.answer_words`` of data_prepare), so a later split
               can keep the short answers

The window is the p90 page length, not the p95 of frames and webshaper:
openresearcher's pages include long PDFs and books (p95 is 142 passages,
p90 39, about the p95 of the others).  The pages come with their text from
the release (no fetch), so no page is ``empty_web``.

A question whose facts or judgments are not final stays unprocessed and is
taken first by the next run.
"""

from typing import List

from ....annotation import rows as annotation_rows
from ...config import BuildConfig, DatasetPaths
from ...corpus.web import web_fetches, web_titles
from ...gold_passages.select import chunk_window, facts_and_gold, gold_docs, qrels_of
from ...pipeline.relevance import Built
from .facts import SPEC

FACTS = SPEC
JUDGE = True
# The passages of a page each fact is judged on: its first ones, as many
# as the p90 page length of the dataset's gold pages (``chunk_window``).
CHUNK_WINDOW = None
WINDOW_QUANTILE = 0.9
# The pages rule (``select.pages_check``): a question is dropped when no
# gold page has a judged relevant passage, or fewer than this share of its
# gold pages some fact is judged on have a judged one (a one-passage page
# is judged too).
MIN_VERIFIED_SHARE = 0.3
# The answer rule (``select.answer_check``).
REQUIRE_ANSWER = True


def build(cfg: BuildConfig, paths: DatasetPaths, processed: List[dict]) -> Built:
    titles = web_titles(web_fetches(paths))
    found = [(record, [{**p, "title": titles.get(p["url"])} if p["kind"] == "web" else p
                       for p in record["features"]["pages"]]) for record in processed]
    window = chunk_window(paths, CHUNK_WINDOW, WINDOW_QUANTILE)
    kept, dropped, pending, section = facts_and_gold(cfg, paths, SPEC, found, window,
                                                      min_verified=MIN_VERIFIED_SHARE,
                                                      require_answer=REQUIRE_ANSWER)
    section["web_pages_without_title"] = len({p["url"] for item in kept for p in item["record"]["features"]["pages"]
                                              if p["kind"] == "web" and not titles.get(p["url"])})
    annotations = {item["record"]["id"]: {**item["annotation"],
                                          "answer_words": item["record"]["features"]["answer_words"]}
                   for item in kept}
    rows = [annotation_rows.row(item["record"], gold_docs(item)) for item in kept]
    return Built(rows=rows, qrels=qrels_of(kept), annotations=annotations,
                 kept=[item["record"] for item in kept], dropped=dropped,
                 pending=pending, pending_reason="with facts or judgments not final",
                 sections={"gold_passages": section})
