"""openresearcher: the checks of stage data_prepare, in order.

    duplicate     a repeated question (its first row kept)
    answer        empty, or stated by the question (``answer_invalid``)
    eval_overlap  a question (``question_key``) of an evaluation dataset
                  (BrowseComp-Plus, trqa_test) or of another training
                  dataset's source (``eval_overlap``)
    no_gold       no gold link (``no_gold``)
    pages         no gold page in the corpus (``page_not_in_corpus``)

The English Wikipedia gold pages are found in corpus_wiki by title.  The
other gold pages (web pages, other-language Wikipedia pages) take the text
the release holds (``meta.texts``: the scraped or Serper text) when it has
at least ``web.min_words`` words, into the dataset's page store and from
there into corpus_web (``corpus/web.py``).  The others are not fetched:
they are mostly pages the release's own scraper could not read either
(Facebook, Quizlet, YouTube, ...), so a fetch mostly fails and waits on the
Wayback Machine.  As in webshaper, a question keeps the gold pages found
and is dropped when none is found.

``features.answer_seen`` records how the answer is found in the gold pages
found (their corpus passages joined: every chunk of a Wikipedia page, the
corpus_web passages of a web page): ``whole`` (as whole words,
``has_phrase``, in one page), ``items`` (for an answer of several items,
split at ",", ";" and "and", every item in some page) or None.  It drops no
question: many answers are long or derived from the pages ("explicitly or
implicitly", the release's definition of its gold pages), so no page
states them word for word; stage data_relevance judges the passages.

``features.answer_words`` is the answer's word count (split at
whitespace): many answers are a sentence or more, and a later split may
keep the short ones only.

The prepared records leave out ``meta.texts``: the texts are in the page
store and corpus_web.
"""

import re
from typing import Dict, List, Optional
from urllib.parse import quote

from indexing_corpus_dataset.shared.layout import (
    BUILT_DATASETS, TRQA_SUBSETS, TRQA_TEST, dataset_root, queries_base,
)
from utils.io import iter_jsonl

from ...config import BuildConfig, DatasetPaths
from ...corpus.texts import passage_texts
from ...corpus.web import PageStore, web_corpus_path, write_web_corpus
from ...corpus.wiki import corpus_stats
from ...corpus.wiki_pages import WikiPages
from ...pipeline.checks import answer_check, duplicate_check, has_phrase, match_text, no_gold_check, question_key
from ...pipeline.funnel import Funnel
from ...pipeline.stats import write_stats

WIKI_LANG = "en"
# The evaluation datasets whose questions a training question must not be.
EVAL_DATASETS = ("browsecomp_plus",)
# The page store row of a release text (``meta.texts``).
RELEASE = "release"
_ITEM_SPLIT = re.compile(r"\s*(?:[,;]|\band\b)\s*", re.IGNORECASE)


def _wiki_pages(record: dict) -> List[dict]:
    return [g for g in record["gold"] if g["kind"] == "wiki" and g["lang"] == WIKI_LANG]


def pages(record: dict) -> List[dict]:
    """The gold pages of a question: an English Wikipedia page by its
    title, any other page by its URL (in corpus_web)."""
    out = []
    for g in record["gold"]:
        if g["kind"] == "wiki" and g["lang"] == WIKI_LANG:
            out.append({"key": g["key"], "kind": "wiki", "title": g["title"]})
        elif g["kind"] == "wiki":
            url = f"https://{g['lang']}.wikipedia.org/wiki/{quote(g['title'].replace(' ', '_'))}"
            out.append({"key": g["key"], "kind": "web", "url": url})
        else:
            out.append({"key": g["key"], "kind": "web", "url": g["url"]})
    return out


def _overlap_keys(own: str) -> Dict[str, str]:
    """``question_key`` -> the dataset it is a question of: the evaluation
    datasets (``EVAL_DATASETS``, trqa_test) and the sources of the other
    training datasets (their raw questions)."""
    keys: Dict[str, str] = {}
    files = [(d, queries_base(dataset_root(d), "test", d).with_suffix(".jsonl"), "text") for d in EVAL_DATASETS]
    files += [(TRQA_TEST, queries_base(dataset_root(TRQA_TEST), s).with_suffix(".jsonl"), "text") for s in TRQA_SUBSETS]
    files += [(d, DatasetPaths(d).raw_questions, "question") for d in sorted(BUILT_DATASETS - {own})]
    for dataset, path, field in files:
        if not path.exists():
            raise SystemExit(f"the eval_overlap check needs {path}: build or download {dataset} first")
        for row in iter_jsonl(path):
            keys.setdefault(question_key(row[field]), dataset)
    return keys


def _add_release_texts(store: PageStore, records: List[dict], min_words: int) -> Dict[str, int]:
    """Put the release text of each web gold page into *store*, unless the
    store has the page already or the text is shorter than *min_words*
    (the page is then left out, as a fetched page that short)."""
    counts = {"added": 0, "too_short": 0, "in_store": 0}
    for record in records:
        texts = record["meta"]["texts"]
        for p in pages(record):
            page = texts.get(p["key"])
            if p["kind"] != "web" or page is None:
                continue
            row = store.rows.get(p["url"])
            if row is not None and row["status"] == "ok":
                counts["in_store"] += 1
                continue
            words = len(page["text"].split())
            if words < min_words:
                counts["too_short"] += 1
                continue
            store.add({"url": p["url"], "status": "ok", "title": page.get("title"), "words": words,
                       "fetched_via": RELEASE, "release_from": page["from"]}, page["text"])
            counts["added"] += 1
    return counts


def answer_seen(answer: str, page_texts: List[str]) -> Optional[str]:
    """How the answer is found in the pages (``match_text`` results):
    ``whole`` (in one page), ``items`` (each of its items in some page) or
    None."""
    if any(has_phrase(t, answer) for t in page_texts):
        return "whole"
    items = [i for i in _ITEM_SPLIT.split(answer) if match_text(i)]
    if len(items) > 1 and all(any(has_phrase(t, i) for t in page_texts) for i in items):
        return "items"
    return None


def run(cfg: BuildConfig, paths, funnel: Funnel) -> dict:
    funnel.apply("duplicate", duplicate_check())
    funnel.apply("answer", answer_check)
    overlap = _overlap_keys(paths.dataset)
    funnel.apply("eval_overlap", lambda r: ([{"status": "eval_overlap", "dataset": overlap[question_key(r["question"])]}]
                                            if question_key(r["question"]) in overlap else None))
    funnel.apply("no_gold", no_gold_check)

    store = PageStore(paths)
    release = _add_release_texts(store, funnel.kept, cfg.web.min_words)
    urls = list(dict.fromkeys(p["url"] for r in funnel.kept for p in pages(r) if p["kind"] == "web"))
    web = write_web_corpus(cfg.web, urls)   # the texts of the web gold pages too (answer_seen)
    web_chunks = web.chunks

    wiki = WikiPages(paths, funnel.kept, _wiki_pages)
    wiki_ok = wiki.check(_wiki_pages)

    def found(record: dict) -> Dict[str, List[str]]:
        """Page key -> chunk ids of the question's pages in the corpus."""
        bad = {r["title"] for r in wiki_ok(record) or []}
        out = {}
        for p in pages(record):
            chunks = (wiki.chunks.get(p["key"], []) if p["kind"] == "wiki" and p["title"] not in bad
                      else web_chunks.get(p["url"], []) if p["kind"] == "web" else [])
            if chunks:
                out[p["key"]] = chunks
        return out

    found_of = {r["id"]: found(r) for r in funnel.kept}

    def pages_check(record: dict) -> Optional[List[dict]]:
        if found_of[record["id"]]:
            return None
        return [{"status": "page_not_in_corpus", "page": p.get("title") or p.get("url")} for p in pages(record)]

    funnel.apply("pages", pages_check)

    # The text of every gold page found, as the corpus holds it.
    found_pages = {p["key"]: p for r in funnel.kept for p in pages(r) if p["key"] in found_of[r["id"]]}
    wiki_ids = {d for r in funnel.kept for key, ids in found_of[r["id"]].items()
                if found_pages[key]["kind"] == "wiki" for d in ids}
    print(f"[prepare] reading {len(wiki_ids)} chunks of the Wikipedia gold pages (answer_seen)")
    wiki_texts = passage_texts(wiki_ids)
    web_texts = web.texts

    def page_text(key: str, ids: List[str]) -> str:
        page = found_pages[key]
        if page["kind"] == "web":
            return web_texts.get(page["url"], "")
        return "\n".join(f"{(wiki_texts.get(d) or {}).get('title', '')}\n{(wiki_texts.get(d) or {}).get('text', '')}"
                         for d in ids)

    page_cache: Dict[str, str] = {}
    seen_of: Dict[str, Optional[str]] = {}
    for record in funnel.kept:
        texts = []
        for key, ids in found_of[record["id"]].items():
            if key not in page_cache:
                page_cache[key] = match_text(page_text(key, ids))
            texts.append(page_cache[key])
        seen_of[record["id"]] = answer_seen(record["answer"], texts)

    for record in funnel.kept:
        chunks = found_of[record["id"]]
        record["features"] = {"pages": [p for p in pages(record) if p["key"] in chunks], "page_chunks": chunks,
                              "answer_seen": seen_of[record["id"]], "answer_words": len(record["answer"].split())}
        # The release texts are in the page store and corpus_web now.
        del record["meta"]["texts"]

    write_stats(paths.stats, "corpus", corpus_stats(paths, wiki.looked_up, wiki.titles))
    status: Dict[str, int] = {}
    for u in urls:
        row = store.rows.get(u)
        s = row["status"] if row else "no_release_text"
        status[s] = status.get(s, 0) + 1
    write_stats(paths.stats, "web", {"path": str(web_corpus_path()), "pages": len(urls),
                                     "status": dict(sorted(status.items())),
                                     "release_texts": release,
                                     "passages": sum(len(web_chunks.get(u, [])) for u in urls)})
    answer_counts: Dict[str, int] = {}
    for record in funnel.kept:
        seen = record["features"]["answer_seen"] or "unseen"
        answer_counts[seen] = answer_counts.get(seen, 0) + 1
    return {"answer_seen": answer_counts}
