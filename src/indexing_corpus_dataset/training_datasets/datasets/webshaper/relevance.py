"""webshaper, stage data_relevance: the facts, gold passages and binary
qrels of the prepared WebShaper questions (stage data_prepare:
``prepare.py``; each record holds its gold pages found in the corpus,
``features.pages``, and their chunk ids in corpus_wiki or corpus_web,
``features.page_chunks``).

    facts      one fact per triple of the formalization, written by code
               (``facts.py``: TRQA's ``the [p] of [e] is [v]``, no name or
               value the dataset does not state; no identity, type or
               malformed triple);
               a question without any fact is dropped (``no_facts``, no
               call);
               one LLM call per question maps each fact to the gold pages
               likely to state it, from the pages' titles (a web page by
               its fetched title)
    gold       each fact judged on the first passages of its pages, as
               many as the p95 page length of the gold pages
               (``WINDOW_QUANTILE``, ``select.chunk_window``), one call per
               (fact, passage) pair (``gold_passages/select.facts_and_gold``):
               a known value checked, an unknown one extracted; a fact
               without a page is judged on every page, a page no fact maps
               to on every fact; a passage is relevant when the judge finds
               the fact in it; a page without a judged relevant passage: a
               Wikipedia page gets its first passage, a web page none
               (``empty_web`` when its fetch landed on a site's home page,
               ``corpus/web.redirected_home``, else ``not_found``); a
               question left with no relevant passage is dropped
               (``no_gold_passage``)
    pages      a question is dropped when no gold page has a judged
               relevant passage (``no_judged_page``) or fewer than 30% of
               its gold pages in the corpus (``empty_web`` ones not
               counted) have a verified one, judged or the passage of a
               one-passage Wikipedia page (``few_verified_pages``,
               ``MIN_VERIFIED_SHARE``, ``select.pages_check``).  Lower than
               frames: WebShaper's pages are those its question builder
               visited, not only those the question needs
    rows       binary qrels (the relevant passages); the row holds the
               question, the answer and the same passages

A question whose facts or judgments are not final stays unprocessed and is
taken first by the next run.
"""

from collections import Counter
from typing import Dict, List, Set

from utils.io import iter_jsonl

from ...annotation import rows as annotation_rows
from ...config import BuildConfig, DatasetPaths
from ...corpus.web import redirected_home
from ...gold_passages.select import WEB_KEY_PREFIX, annotations_of, chunk_window, facts_and_gold, gold_docs, qrels_of
from ...pipeline.relevance import Built
from .facts import SPEC, TRIPLE_COUNTS, build_facts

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
# WebShaper's pages are those its question builder visited on the way, so
# many are not needed: a lower share than frames.
MIN_VERIFIED_SHARE = 0.3
# Why a question is dropped when none of its triples makes a fact.
NO_FACTS = "no_facts"


def _web_fetches(paths: DatasetPaths) -> Dict[str, dict]:
    """The fetch row of each web page by URL (the latest row wins)."""
    if not paths.web_pages.exists():
        return {}
    return {r["url"]: r for r in iter_jsonl(paths.web_pages)}


def _empty_pages(records: List[dict], fetches: Dict[str, dict]) -> Set[str]:
    """The keys of the web gold pages whose fetch landed on a site's home
    page (``corpus/web.redirected_home``): their text is not the page's."""
    return {p["key"] for r in records for p in r["features"]["pages"]
            if p["kind"] == "web" and p["key"].startswith(WEB_KEY_PREFIX)
            and redirected_home(p["url"], (fetches.get(p["url"]) or {}).get("final_url"))}


def build(cfg: BuildConfig, paths: DatasetPaths, processed: List[dict]) -> Built:
    fetches = _web_fetches(paths)
    titles = {url: str(r["title"]).strip() for url, r in fetches.items() if r.get("title")}
    built = {record["id"]: build_facts(record) for record in processed}
    no_facts = [{"id": r["id"], "source": r["source"], "reasons": [{"status": NO_FACTS}]}
                for r in processed if not built[r["id"]][0]]
    found = [(record, [{**p, "title": titles.get(p["url"])} if p["kind"] == "web" else p
                       for p in record["features"]["pages"]]) for record in processed if built[record["id"]][0]]
    window = chunk_window(paths, CHUNK_WINDOW, WINDOW_QUANTILE)
    kept, dropped, pending, section = facts_and_gold(cfg, paths, SPEC, found, window, spread=True,
                                                      empty=_empty_pages(processed, fetches),
                                                      min_verified=MIN_VERIFIED_SHARE)
    triples = Counter()
    for item in kept:
        triples.update(built[item["record"]["id"]][1])
    section["triples"] = {k: triples[k] for k in TRIPLE_COUNTS}
    section["web_pages_without_title"] = len({p["url"] for item in kept for p in item["record"]["features"]["pages"]
                                              if p["kind"] == "web" and not titles.get(p["url"])})
    rows = [annotation_rows.row(item["record"], gold_docs(item)) for item in kept]
    return Built(rows=rows, qrels=qrels_of(kept), annotations=annotations_of(kept),
                 kept=[item["record"] for item in kept], dropped=no_facts + dropped,
                 pending=pending, pending_reason="with facts or judgments not final",
                 sections={"gold_passages": section})
