"""Build the aliases of the gold entities of TRQA's Wikipedia subsets
(wiki1, wiki2), test and validation, from TRQA's release as downloaded
(``trqa_raw``), into one file shared by trqa_test and trqa_wiki12_val
(``layout.ENTITY_ALIAS_SPLITS``)::

    {out_dir}/annotations/entity_aliases.json     (``layout.entity_aliases_path``)

One JSON object, entity -> ``{"wikidata": QID or null, "aliases": [...]}``.
An entity is a member of a query's intermediate info, named as the
annotations name it (``training_datasets/trqa_val/files.member_titles``):
the Wikipedia title of the page of its first passage, here read from the
release's ``qrels/page_titles.json`` (page id -> title, HTML entities
unescaped; the same titles as the corpus, so the same names as the
annotations of trqa_test and trqa_wiki12_val).  Its aliases, so the
evaluation can match another name for it (``evaluation.uq.belief_model.init``):

    the Wikipedia title the entity resolves to (when it is itself a redirect)
    the titles of the article's redirects (main namespace), e.g. "Pilsen
        Region" for "Plzeň Region"
    the English label and aliases of its Wikidata item, e.g. "Mike Dunleavy"
        for "Mike Dunleavy (politician)"

Read from the Wikipedia and Wikidata APIs (English Wikipedia), 50 titles per
request.  Needs no build of trqa_test or trqa_wiki12_val.  Incremental: an
entity already in the file is kept (``--refresh`` asks again), and the file
is written every ``SAVE_EVERY`` entities, so a build stopped by the APIs
goes on where it stopped when run again; an entity with no Wikipedia page
is written with no QID and no alias, so it is not asked again.  No LLM call.
"""

import argparse
import html
import json
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List

import requests

# Running this file by path: src/ on sys.path so `import indexing_corpus_dataset` resolves.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from indexing_corpus_dataset.shared.layout import (  # noqa: E402
    TRQA_RAW_FOLDER, TRQA_RAW_SPLITS, TRQA_TEST, TRQA_WIKI_SUBSETS, entity_aliases_path, trqa_page_titles_path,
    trqa_raw_files,
)
from utils.io import iter_jsonl  # noqa: E402
from utils.paths import DATA_ROOT  # noqa: E402

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
#: A generic client name (the APIs ask automated clients for one).
USER_AGENT = "dra-entity-alias-builder/1.0 (research evaluation script)"
#: Titles (ids) per request: the APIs' limit for a client without bot rights.
BATCH = 50
#: Seconds between requests; retries of a failed request, waiting
#: 2, 4, 8, ... seconds (at most :data:`MAX_WAIT`, or the reply's Retry-After).
PAUSE, RETRIES, MAX_WAIT = 0.2, 8, 120
#: Entities looked up between two writes of the file (a failed build keeps
#: what it found).
SAVE_EVERY = 500


def _get(session: requests.Session, url: str, params: dict) -> dict:
    """The JSON reply of a GET to *url*, retried with a growing wait (rate
    limit, server lag, network error)."""
    params = {**params, "format": "json", "formatversion": 2, "maxlag": 5}
    last = ""
    for attempt in range(RETRIES):
        wait = min(2 ** (attempt + 1), MAX_WAIT)
        try:
            reply = session.get(url, params=params, timeout=60)
            if reply.status_code == 200:
                data = reply.json()
                code = (data.get("error") or {}).get("code")
                if code is None:
                    time.sleep(PAUSE)
                    return data
                if code != "maxlag":
                    raise RuntimeError(f"{url}: {data['error']}")
                last = "maxlag"
            else:
                last = f"HTTP {reply.status_code}"
                retry_after = reply.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    wait = min(int(retry_after), MAX_WAIT)
        except (requests.RequestException, ValueError) as e:
            last = repr(e)
        time.sleep(wait)
    raise RuntimeError(f"{url}: no reply after {RETRIES} attempts, last {last} "
                       f"({params.get('titles') or params.get('ids')})")


def wikipedia_pages(session: requests.Session, titles: List[str]) -> Dict[str, dict]:
    """``{title: {"title", "qid", "redirects"}}`` of the *titles* (at most
    :data:`BATCH`) with a Wikipedia article: the article's title (redirects
    followed), its Wikidata item and the titles of its redirects."""
    params = {"action": "query", "titles": "|".join(titles), "redirects": 1, "prop": "pageprops|redirects",
              "ppprop": "wikibase_item", "rdlimit": "max", "rdnamespace": 0}
    pages: Dict[str, dict] = {}
    source: Dict[str, str] = {t: t for t in titles}   # input title -> the title it resolved to
    cont: dict = {}
    while True:
        data = _get(session, WIKIPEDIA_API, {**params, **cont})
        query = data.get("query") or {}
        for step in ("normalized", "redirects"):
            for m in query.get(step) or []:
                for t, now in source.items():
                    if now == m["from"]:
                        source[t] = m["to"]
        for p in query.get("pages") or []:
            if p.get("missing") or p.get("invalid"):
                continue
            page = pages.setdefault(p["title"], {"title": p["title"], "qid": None, "redirects": []})
            page["qid"] = page["qid"] or (p.get("pageprops") or {}).get("wikibase_item")
            page["redirects"] += [r["title"] for r in p.get("redirects") or []]
        if "continue" not in data:
            break
        cont = data["continue"]
    return {t: pages[now] for t, now in source.items() if now in pages}


def wikidata_names(session: requests.Session, qids: List[str]) -> Dict[str, List[str]]:
    """``{qid: [English label, English aliases...]}`` of the *qids* (at most
    :data:`BATCH`)."""
    data = _get(session, WIKIDATA_API, {"action": "wbgetentities", "ids": "|".join(qids),
                                        "props": "labels|aliases", "languages": "en"})
    out: Dict[str, List[str]] = {}
    for qid, item in (data.get("entities") or {}).items():
        label = ((item.get("labels") or {}).get("en") or {}).get("value")
        aliases = [a["value"] for a in (item.get("aliases") or {}).get("en") or []]
        out[qid] = [n for n in [label, *aliases] if n]
    return out


def raw_entities(raw_dir: Path) -> List[str]:
    """The members of every query of TRQA's Wikipedia subsets, test and
    validation (the intermediate info's ``entity_values``), each named by
    the title of the page of its first passage, in order, once each."""
    titles = json.loads(trqa_page_titles_path(raw_dir).read_text(encoding="utf-8"))
    names: List[str] = []
    missing = 0
    for subset in TRQA_WIKI_SUBSETS:
        for split in TRQA_RAW_SPLITS:
            path = trqa_raw_files(subset, split, raw_dir)["info"]
            if not path.exists():
                raise SystemExit(f"{path} not found (the intermediate info of {subset}/{split})")
            for row in iter_jsonl(path):
                for v in row.get("entity_values") or []:
                    page = (v.get("passage_ids") or [""])[0].split("-")[0]
                    title = html.unescape(titles.get(page) or "").strip()
                    if title:
                        names.append(title)
                    else:
                        missing += 1
    if missing:
        print(f"{missing} member(s) without a page title in {trqa_page_titles_path(raw_dir)}: no aliases")
    return list(dict.fromkeys(names))


def fetch_aliases(entities: Iterable[str]) -> Dict[str, dict]:
    """``{entity: {"wikidata", "aliases"}}`` of *entities* (Wikipedia titles)."""
    entities = list(entities)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    pages: Dict[str, dict] = {}
    for i in range(0, len(entities), BATCH):
        pages.update(wikipedia_pages(session, entities[i:i + BATCH]))
        print(f"  wikipedia: {min(i + BATCH, len(entities))}/{len(entities)} titles", end="\r", flush=True)
    print()
    qids = sorted({p["qid"] for p in pages.values() if p["qid"]})
    names: Dict[str, List[str]] = {}
    for i in range(0, len(qids), BATCH):
        names.update(wikidata_names(session, qids[i:i + BATCH]))
        print(f"  wikidata: {min(i + BATCH, len(qids))}/{len(qids)} items", end="\r", flush=True)
    print()
    out: Dict[str, dict] = {}
    for e in entities:
        page = pages.get(e)
        if page is None:
            out[e] = {"wikidata": None, "aliases": []}
            continue
        found = [page["title"], *page["redirects"], *names.get(page["qid"] or "", [])]
        out[e] = {"wikidata": page["qid"], "aliases": list(dict.fromkeys(a for a in found if a != e))}
    return out


def build(raw_dir: Path, out_dir: Path, refresh: bool) -> None:
    out_path = entity_aliases_path(TRQA_TEST, out_dir)
    saved: Dict[str, dict] = {}
    if out_path.is_file() and not refresh:
        saved = json.loads(out_path.read_text(encoding="utf-8"))
    entities = raw_entities(raw_dir)
    wanted = set(entities)
    todo = [e for e in entities if e not in saved]
    print(f"{len(entities)} entities, {len(entities) - len(todo)} already in {out_path}, {len(todo)} to look up")

    def write() -> Dict[str, dict]:
        kept = {e: v for e, v in saved.items() if e in wanted}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(kept, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                            encoding="utf-8")
        return kept

    for i in range(0, len(todo), SAVE_EVERY):
        saved.update(fetch_aliases(todo[i:i + SAVE_EVERY]))
        write()
        print(f"{min(i + SAVE_EVERY, len(todo))}/{len(todo)} looked up, saved")
    kept = write()
    no_page = sum(1 for v in kept.values() if v["wikidata"] is None and not v["aliases"])
    n_aliases = sum(len(v["aliases"]) for v in kept.values())
    print(f"{len(kept)} entities -> {out_path} ({n_aliases} aliases; no Wikipedia page: {no_page})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the aliases of the gold entities of TRQA's Wikipedia "
                                                 "subsets (Wikipedia redirects, Wikidata label and aliases).")
    parser.add_argument("--raw-dir", type=Path, default=DATA_ROOT / TRQA_RAW_FOLDER,
                        help=f"TRQA's release as downloaded (default: {DATA_ROOT / TRQA_RAW_FOLDER}).")
    parser.add_argument("--out-dir", type=Path, default=DATA_ROOT / TRQA_TEST,
                        help=f"trqa_test's folder (default: {DATA_ROOT / TRQA_TEST}).")
    parser.add_argument("--refresh", action="store_true", help="Look up every entity again.")
    args = parser.parse_args()
    build(args.raw_dir, args.out_dir, args.refresh)


if __name__ == "__main__":
    main()


# Example usage:
# python src/indexing_corpus_dataset/trqa_test/build_entity_aliases.py
# python src/indexing_corpus_dataset/trqa_test/build_entity_aliases.py --raw-dir data_raw/trqa_raw --out-dir data/trqa_test
