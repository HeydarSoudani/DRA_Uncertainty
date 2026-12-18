"""The relevant passages of a training dataset's questions from their facts
(``facts.py``) and the judge (``judge.py``): one code path for
infoseek_hard, frames and webshaper.  The gold pages are given by the
dataset; the facts only help locate the relevant passages in them.  A
Wikipedia gold page without a judged relevant passage gets its first one
(its lead); a web page gets none.

    facts     frames, webshaper: the dataset's LLM call
              (``facts.fill_facts``, ``facts_and_gold``); a question whose
              call failed for good is dropped (``facts_failed``), one whose
              call failed is left for the next run.  infoseek_hard: the
              claims of its tree, written by code (``gold_and_report``)
    routes    the pages each fact is judged on: its pages (infoseek_hard:
              its claim's page and the page of a leaf node it targets;
              frames: its own; webshaper, openresearcher: those the LLM
              maps it to).  With ``spread`` (webshaper), a fact without a
              page is judged on every page, and a page no fact is judged on
              gets every fact (``routes``); without it (openresearcher), a
              fact without a page is not judged and a page no fact maps to
              is not judged
    window    the passages judged on a page: its first *window* passages
              (``chunk_window``: the dataset's ``CHUNK_WINDOW``,
              infoseek_hard 2, as InfoSeek writes its claims from the first
              1024 tokens of a page; else its ``WINDOW_QUANTILE`` of the
              passages per gold page over every prepared question, frames
              and webshaper p95, openresearcher p90); a one-passage page is judged too
              (``window_docs``)
    judge     one call per (fact, passage in the window of its routed
              pages) (``judge.judge_pairs``); a passage is relevant when the
              judge finds the fact in it (YES-SAME, or a value filled in:
              VALUE, ``judge.relevant``); a pair without a label leaves the
              question unfinished (next run)
    pages     the relevant passages of a gold page (``SOURCES``): its
              judged relevant passages (``judged``); else a page no fact
              is judged on (openresearcher): none (``not_routed``); else, a Wikipedia
              page: its passage (one passage, ``one_chunk``) or its first
              passage (``chunk_1``), both unverified; else, a web page (``web:`` key): none,
              ``empty_web`` when its fetch shows no page text (*empty*:
              ``corpus/web.redirected_home``), else ``not_found``; a
              question left with no relevant passage is dropped
              (``no_gold_passage``)
    pages rule frames, webshaper, openresearcher (the dataset's ``MIN_VERIFIED_SHARE``):
              a question is dropped when no gold page has a judged
              relevant passage (``no_judged_page``), or when fewer than
              that share of its judged-on gold pages (those some fact is
              routed to) have a judged one (``few_verified_pages``); an
              ``empty_web`` page is no gold page there (a failed fetch, as
              a page lost at data_prepare)
    answer    openresearcher (``require_answer``): a question is dropped
              when none of its answer facts (the fact LLM's ``answer``
              flag: the fact names the answer or states its claim) has a
              judged relevant passage (``answer_not_verified``): its
              passages must support the answer, not only its clues
    qrels     binary: every relevant passage (relevance 1); the row's
              ``doc_ids`` are the same passages in page order
    facts     the query's line of the annotations file
              (``data_component/annotation/facts.py``, ``annotation_line``): each fact
              with its statement (value blanked), its passages
              (``fact_docs``: its judged relevant ones and the passage given
              to each of its pages without one, ``one_chunk`` or
              ``chunk_1``), so that the facts' passages are the qrels; and
              its value (``fact_value``)

Report: ``gold_passages_report.jsonl`` (``DatasetPaths.gold_report``),
rewritten each run, one row per kept question: each fact with its routed
pages, the number of passages judged (0: no routed page in the corpus,
``facts_not_judged`` in the stats), its relevant passages (label,
extracted value) and, for a known value, the passages that state another
value (YES-DIFFERENT); the
``gold_passages`` section of ``stats.json`` counts them (``extracted``:
the distinct values extracted per fact with an unknown value;
``variables``, webshaper: the distinct values found per variable).
"""

import json
import re
from collections import defaultdict
from typing import AbstractSet, Dict, Iterable, List, Optional, Set, Tuple

from utils.io import atomic_write_text, iter_jsonl

from ...annotation import facts as annotation_facts
from ..config import BuildConfig, DatasetPaths, GoldPassagesConfig
from .facts import FactSpec, fact_llm_stats, fill_facts
from .judge import DIFFERENT, fact_key, judge_pairs, label_counts, relevant

# Why a question is dropped: its facts failed for good; it has no relevant
# passage (no gold page with one); the pages rule (``pages_check``): no
# gold page with a judged relevant passage, too few with a verified one; no
# answer fact with a judged relevant passage (``require_answer``).
FACTS_FAILED = "facts_failed"
NO_GOLD_PASSAGE = "no_gold_passage"
NO_JUDGED_PAGE = "no_judged_page"
FEW_VERIFIED_PAGES = "few_verified_pages"
ANSWER_NOT_VERIFIED = "answer_not_verified"
# Where the relevant passages of a gold page come from: the judge; else,
# a Wikipedia page, its one passage or its first passage; else, a web
# page, none (a fetch without the page's text, or no judged passage).
JUDGED, ONE_CHUNK, FIRST, EMPTY_WEB, NOT_FOUND, NOT_ROUTED = (
    "judged", "one_chunk", "chunk_1", "empty_web", "not_found", "not_routed")
SOURCES = (JUDGED, ONE_CHUNK, FIRST, EMPTY_WEB, NOT_FOUND, NOT_ROUTED)
# The sources whose page gives its first passage to the facts judged on it.
GIVEN = (ONE_CHUNK, FIRST)
# The page keys of web pages (``corpus/pages.py``).
WEB_KEY_PREFIX = "web:"


def routes(facts: List[dict], chunks: Dict[str, List[str]], spread: bool = False
           ) -> Tuple[Dict[str, List[str]], int, int, int]:
    """The gold pages each fact is judged on (*chunks*: page key -> passage
    ids, in page order): its own pages; with *spread*, every page for a
    fact without one, and a page no fact is judged on is added to every
    fact.  Returns the routes by fact id, the facts sent to every page, the
    pages added to every fact and the pages no fact is judged on."""
    pages = [key for key, ids in chunks.items() if ids]
    out: Dict[str, List[str]] = {}
    to_all = 0
    for f in facts:
        own = [key for key in dict.fromkeys(f["pages"]) if key in chunks and chunks[key]]
        if not own and spread:
            own = list(pages)
            to_all += 1
        out[f["id"]] = own
    covered = {key for keys in out.values() for key in keys}
    orphans = [key for key in pages if key not in covered]
    if not spread or not facts:
        return out, to_all, 0, len(orphans)
    if orphans:
        out = {fid: keys + orphans for fid, keys in out.items()}
    return out, to_all, len(orphans), 0


def chunk_window(paths: DatasetPaths, fixed: Optional[int], quantile: Optional[float]) -> int:
    """The passages judged per page: *fixed*, else the *quantile* of the
    passages per gold page over every prepared question of the dataset
    (``features.page_chunks``; fixed while the prepared file is)."""
    if fixed is not None:
        return fixed
    if quantile is None:
        raise ValueError("a judged dataset needs CHUNK_WINDOW or WINDOW_QUANTILE")
    lengths = sorted(len(ids) for r in iter_jsonl(paths.prepared)
                     for ids in (r["features"].get("page_chunks") or {}).values() if ids)
    if not lengths:
        raise SystemExit(f"{paths.prepared}: no gold page passages to set the window from")
    return max(1, lengths[min(len(lengths) - 1, int(quantile * len(lengths)))])


def window_docs(keys: List[str], chunks: Dict[str, List[str]], window: int) -> List[Tuple[str, str]]:
    """``(page key, passage id)`` of the passages judged on the pages
    *keys*, in page order: the first *window* of each (a one-passage page
    included: only the judge verifies a passage)."""
    out = []
    for key in keys:
        out += [(key, d) for d in chunks.get(key, [])[:window]]
    return list(dict.fromkeys(out))


def page_sources(chunks: Dict[str, List[str]], docs: Set[str], routed: AbstractSet[str],
                 empty: AbstractSet[str] = frozenset()) -> Dict[str, str]:
    """The source of the relevant passages of each gold page (``SOURCES``)
    with *docs* the judged relevant passages, *routed* the pages some fact
    is judged on and *empty* the keys of the web pages whose fetch holds no
    page text; *docs* gets the first passage of each routed Wikipedia page
    without a judged relevant one.  A page no fact is judged on
    (openresearcher, no ``spread``) gets none (``not_routed``): no fact
    explains its passage, and its title matched no fact."""
    sources = {}
    for key, ids in chunks.items():
        if not ids:
            continue
        if any(d in docs for d in ids):
            sources[key] = JUDGED
        elif key not in routed:
            sources[key] = NOT_ROUTED
        elif not key.startswith(WEB_KEY_PREFIX):
            sources[key] = ONE_CHUNK if len(ids) == 1 else FIRST
            docs.add(ids[0])
        else:
            sources[key] = EMPTY_WEB if key in empty else NOT_FOUND
    return sources


def pages_check(sources: Dict[str, str], routed: AbstractSet[str], min_verified: Optional[float]
                ) -> Optional[dict]:
    """The pages rule on the gold pages of a question (*sources*: page key
    -> ``SOURCES``, the pages found in the corpus; *routed*: the pages some
    fact is judged on): the drop reason when no page is ``judged``
    (``no_judged_page``) or fewer than *min_verified* of the routed pages
    are ``judged`` (``few_verified_pages``; a page no fact is judged on
    cannot be verified, and a search hit unrelated to every fact does not
    count); an ``empty_web`` page is not counted (its fetch failed).  None
    when it passes or without a rule (*min_verified* None)."""
    if min_verified is None:
        return None
    counts = {"pages": sum(s != EMPTY_WEB for key, s in sources.items() if key in routed),
              "judged": sum(s == JUDGED for s in sources.values())}
    if not counts["judged"]:
        return {"status": NO_JUDGED_PAGE, **counts}
    if counts["judged"] < min_verified * counts["pages"]:
        return {"status": FEW_VERIFIED_PAGES, **counts, "min_share": min_verified}
    return None


def answer_check(facts: List[dict], judged: Dict[str, List[str]]) -> Optional[dict]:
    """The answer rule: the drop reason (``answer_not_verified``) when no
    answer fact (``answer`` true) of a question has a judged relevant
    passage (*judged*: fact id -> its judged relevant passages), else
    None."""
    answer = [f["id"] for f in facts if f.get("answer")]
    if any(judged.get(fid) for fid in answer):
        return None
    return {"status": ANSWER_NOT_VERIFIED, "answer_facts": len(answer)}


def fact_docs(item: dict) -> Tuple[Dict[str, List[str]], Dict[str, int]]:
    """The passages of each fact of a finished item (``judged``,
    ``sources``, ``routes``), by fact id, in page order: its judged
    relevant passages and the first passage of each of its routed pages
    that gives one (``GIVEN``: ``one_chunk``, ``chunk_1``).  Returns them
    and the count of the passages given per source."""
    chunks, sources, routes = item["chunks"], item["sources"], item["routes"]
    order = {d: i for i, d in enumerate(d for ids in chunks.values() for d in ids)}
    docs = {f["id"]: set(item["judged"][f["id"]]) for f in item["facts"]}
    counts = {source: 0 for source in GIVEN}
    for f in item["facts"]:
        for key in routes[f["id"]]:
            if sources.get(key) in GIVEN:
                docs[f["id"]].add(chunks[key][0])
                counts[sources[key]] += 1
    return {fid: sorted(ids, key=lambda d: order.get(d, len(order))) for fid, ids in docs.items()}, counts


def fact_value(fact: dict, report: dict) -> Optional[str]:
    """The value of a fact in its annotation line: the dataset's (None for a
    claim that is its own value, an InfoSeek attribute claim); else the
    value the judge extracted from its relevant passages (*report*: the
    fact's report row) when every extraction agrees; else None."""
    if fact["value"] is not None:
        return None if fact["value"] == fact["statement"] else fact["value"]
    extracted = [r["value"] for r in report["relevant"] if r.get("value")]
    return extracted[0] if len({normalize_value(v) for v in extracted}) == 1 else None


def annotation_line(item: dict, docs: Dict[str, List[str]]) -> dict:
    """The annotation line of a finished item (``data_component/annotation/facts.line``)
    with *docs* the passages of each fact (``fact_docs``)."""
    return annotation_facts.line(item["record"]["id"], [
        {"statement": annotation_facts.blank_statement(f["statement"], f["value"]), "doc_ids": docs[f["id"]],
         "value": fact_value(f, row)}
        for f, row in zip(item["facts"], item["report"])])


def normalize_value(value: str) -> str:
    """A value for counting distinct ones: lower case, single spaces, no
    surrounding punctuation."""
    return re.sub(r"\s+", " ", value.lower()).strip(" .,;:\"'")


def _distinct_counts(groups: Iterable[Set[str]]) -> Dict[str, int]:
    out = {"0": 0, "1": 0, "2+": 0}
    for values in groups:
        out["0" if not values else "1" if len(values) == 1 else "2+"] += 1
    return out


def judge_questions(gc: GoldPassagesConfig, paths: DatasetPaths, items: List[dict], window: int,
                    spread: bool = False, empty: AbstractSet[str] = frozenset(),
                    min_verified: Optional[float] = None, require_answer: bool = False
                    ) -> Tuple[List[dict], List[dict], List[str], dict]:
    """*items*: one per question, ``{"record", "chunks": {page key: passage
    ids}, "facts": [...]}``; *empty*: the web pages whose fetch holds no
    page text (``page_sources``); *min_verified*: the
    pages rule (``pages_check``, None: no rule); *require_answer*: the
    answer rule (``answer_check``).  Returns the finished items (each with
    ``docs``: its relevant passages, the passages given to the pages
    without a judged one included (``page_sources``), ``judged``: fact id -> its judged
    relevant passages, ``sources``: page key -> ``SOURCES``, ``routes``:
    fact id -> its pages, ``report``: the facts as in the report,
    ``annotation``: its line of the annotations file), the
    dropped questions (``no_gold_passage``, the pages and answer rules), the ids of the unfinished ones
    and the stats of the judgments."""
    for item in items:
        item["routes"], item["to_every_page"], item["added_pages"], item["unjudged_pages"] = routes(
            item["facts"], item["chunks"], spread)
    pairs = [(f, d) for item in items for f in item["facts"]
             for _, d in window_docs(item["routes"][f["id"]], item["chunks"], window)]
    values: Dict[Tuple[str, str], str] = {}
    labels = judge_pairs(gc, paths, pairs, values=values) if pairs else {}
    kept, dropped, pending = [], [], []
    # The relevant passages of each judged fact; the facts with no pair (no
    # routed page in the corpus).
    per_fact: List[int] = []
    not_judged = 0
    # The passages given to facts besides their judged ones, per page source
    # (``fact_docs``).
    fact_docs_added: Dict[str, int] = defaultdict(int)
    for item in items:
        record, chunks = item["record"], item["chunks"]
        judged: Dict[str, List[str]] = {}
        report = []
        unfinished = False
        for f in item["facts"]:
            key = fact_key(f)
            got = [(page, d, labels.get((key, d)))
                   for page, d in window_docs(item["routes"][f["id"]], chunks, window)]
            if any(label is None for _, _, label in got):
                unfinished = True
                break
            judged[f["id"]] = [d for _, d, label in got if relevant(label)]
            report.append({"id": f["id"], "statement": f["statement"], "value": f["value"],
                           "value_of": f.get("value_of"), **({"answer": f["answer"]} if "answer" in f else {}),
                           "pages": f["pages"], "routed": item["routes"][f["id"]],
                           "judged": len(got),
                           "relevant": [{"doc_id": d, "label": label,
                                         **({"value": values[(key, d)]} if (key, d) in values else {})}
                                        for _, d, label in got if relevant(label)],
                           "different": [d for _, d, label in got if label == DIFFERENT]})
        if unfinished:
            pending.append(record["id"])
            continue
        docs = {d for ids in judged.values() for d in ids}
        routed = {key for keys in item["routes"].values() for key in keys}
        sources = page_sources(chunks, docs, routed, empty)
        if not docs:
            dropped.append({"id": record["id"], "source": record["source"],
                            "reasons": [{"status": NO_GOLD_PASSAGE, "pages": len(sources)}]})
            continue
        failed = pages_check(sources, routed, min_verified) or (answer_check(item["facts"], judged)
                                                                if require_answer else None)
        if failed:
            dropped.append({"id": record["id"], "source": record["source"], "reasons": [failed]})
            continue
        for f, row in zip(item["facts"], report):
            if row["judged"]:
                per_fact.append(len(judged[f["id"]]))
            else:
                not_judged += 1
        done = {**item, "docs": docs, "judged": judged, "sources": sources, "report": report}
        per_fact_docs, added = fact_docs(done)
        for k, v in added.items():
            fact_docs_added[k] += v
        kept.append({**done, "annotation": annotation_line(done, per_fact_docs)})
    unique = {(fact_key(f), d) for f, d in pairs}
    facts = [f for i in kept for f in i["facts"]]
    reported = [f for i in kept for f in i["report"]]
    unknown = [f for f in reported if f["value"] is None]
    variables: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    for i in kept:
        for f in i["report"]:
            if f["value_of"]:
                variables[(i["record"]["id"], f["value_of"])] |= {normalize_value(r["value"])
                                                                  for r in f["relevant"] if "value" in r}
    stats = {"window": window, "min_verified_share": min_verified, "pairs": len(unique), "labels": label_counts(labels.get(k) for k in unique),
             "facts": len(facts),
             "facts_known_value": sum(f["value"] is not None for f in facts),
             "facts_unknown_value": sum(f["value"] is None for f in facts),
             "facts_to_every_page": sum(i["to_every_page"] for i in kept),
             "pages_added_to_every_fact": sum(i["added_pages"] for i in kept),
             "pages_not_judged": sum(i["unjudged_pages"] for i in kept),
             "facts_not_judged": not_judged,
             "facts_with_relevant": sum(n > 0 for n in per_fact),
             "relevant_per_fact": _mean(per_fact),
             "facts_with_different_value": sum(bool(f["different"]) for f in reported if f["value"] is not None),
             "extracted": _distinct_counts({normalize_value(r["value"]) for r in f["relevant"] if "value" in r}
                                           for f in unknown),
             "pages": {s: sum(src == s for i in kept for src in i["sources"].values()) for s in SOURCES},
             "questions_without_judged": sum(not any(src == JUDGED for src in i["sources"].values())
                                             for i in kept),
             "unfinished_questions": len(pending),
             "fact_docs_added": {k: fact_docs_added[k] for k in GIVEN}}
    if variables:
        stats["variables"] = _distinct_counts(variables.values())
    if require_answer:
        answer = [f for i in kept for f in i["facts"] if f.get("answer")]
        stats["answer_facts"] = len(answer)
        stats["answer_facts_with_relevant"] = sum(bool(i["judged"][f["id"]]) for i in kept
                                                  for f in i["facts"] if f.get("answer"))
    return kept, dropped, pending, stats


def _mean(values: List[int]) -> Optional[float]:
    return round(sum(values) / len(values), 2) if values else None


def gold_docs(item: dict) -> List[str]:
    """The relevant passages of a finished item, in page order."""
    return [d for ids in item["chunks"].values() for d in ids if d in item["docs"]]


def qrels_of(kept: List[dict]) -> Dict[str, List[str]]:
    """The binary qrels lines of each finished item, by question id."""
    return {item["record"]["id"]: [f"{item['record']['id']} 0 {d} 1\n" for d in gold_docs(item)] for item in kept}


def annotations_of(kept: List[dict]) -> Dict[str, dict]:
    """The annotation line of each finished item, by question id."""
    return {item["record"]["id"]: item["annotation"] for item in kept}


def write_report(paths: DatasetPaths, kept: List[dict]) -> None:
    """``gold_passages_report.jsonl``: one row per kept question, its facts
    and the source of each gold page's relevant passages."""
    atomic_write_text(paths.gold_report, "".join(
        json.dumps({"id": item["record"]["id"], "facts": item["report"], "pages": item["sources"],
                    "qrels": gold_docs(item)}, ensure_ascii=False) + "\n" for item in kept))


def gold_and_report(cfg: BuildConfig, paths: DatasetPaths, items: List[dict], window: int,
                    spread: bool = False, empty: AbstractSet[str] = frozenset(),
                    min_verified: Optional[float] = None, require_answer: bool = False
                    ) -> Tuple[List[dict], List[dict], List[str], dict]:
    """``judge_questions`` on *items*, then the report.  Returns the kept
    items, the dropped questions, the ids of the unfinished ones and the
    ``gold_passages`` section of ``stats.json``."""
    kept, dropped, pending, judge_stats = judge_questions(cfg.gold_passages, paths, items, window, spread, empty,
                                                       min_verified, require_answer)
    write_report(paths, kept)
    section = {"judge": {"model": cfg.gold_passages.model}, **judge_stats,
               "qrels": sum(len(item["docs"]) for item in kept)}
    return kept, dropped, pending, section


def facts_and_gold(cfg: BuildConfig, paths: DatasetPaths, spec: FactSpec, found: List[Tuple[dict, List[dict]]],
                   window: int, spread: bool = False, empty: AbstractSet[str] = frozenset(),
                   min_verified: Optional[float] = None, require_answer: bool = False
                   ) -> Tuple[List[dict], List[dict], List[str], dict]:
    """The facts (the dataset's LLM) and gold passages of the questions of
    *found* (record, its gold pages as the fact LLM sees them; each record
    holds the passage ids of its pages, ``features.page_chunks``).  Returns as ``gold_and_report``, with
    the fact LLM in the section."""
    facts = fill_facts(cfg.facts, paths, spec, found)
    items, pending, dropped = [], [], []
    for record, _ in found:
        got = facts.get(record["id"])
        if got is None:
            pending.append(record["id"])
        elif not got["ok"]:
            dropped.append({"id": record["id"], "source": record["source"],
                            "reasons": [{"status": FACTS_FAILED, "errors": got["errors"]}]})
        else:
            items.append({"record": record, "chunks": record["features"]["page_chunks"], "facts": got["facts"]})
    kept, no_gold, unjudged, section = gold_and_report(cfg, paths, items, window, spread, empty,
                                                          min_verified, require_answer)
    section = {"judge": section.pop("judge"), "fact_llm": fact_llm_stats(cfg.facts, paths), **section}
    return kept, dropped + no_gold, pending + unjudged, section
