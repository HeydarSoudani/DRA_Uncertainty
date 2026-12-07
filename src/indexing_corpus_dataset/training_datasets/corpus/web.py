"""corpus_web: the web gold pages of the web datasets (``WEB_DATASETS``),
fetched (or taken from the source, openresearcher) and cut like corpus_wiki
(``wiki.py``), a build file of webshaper (``web_pages/corpus_web.jsonl`` of
its raw folder, ``web_corpus_path``), the source of the web rows of
corpus_wiki_web, after its wiki rows (``corpus_file.py``).

Each web dataset keeps its pages in ``web_pages/`` of its own raw folder
(``PageStore``).  Fetch: each web gold page (a URL that is not an English
Wikipedia page; other-language Wikipedia pages are fetched as web pages) live, else
its Wayback Machine snapshot closest to ``web.wayback_timestamp``
(``fetch/web_pages.py``).  One row per fetch in ``web_pages/index.jsonl``
(status, title, words; a transient failure counts its fetches in
``attempts``) and the extracted text of a fetched page in
``web_pages/text.jsonl``; the latest row of a URL wins.  A page whose fetch
failed transiently (transport error, HTTP 429 / 5xx, the archive not
reachable) is fetched again by the next builds, ``MAX_ATTEMPTS`` fetches in
all; then its failure is final.  ``web.refetch_failed`` fetches every failed
page once more (e.g. after a block was lifted); its new row wins.  A fetch
that landed on a site's home page instead of the page (``redirected_home``:
a removed article, a consent or regional page) holds none of the page's
text.

corpus_web: every fetched page of every web dataset (a URL in two stores:
the first dataset's page, in ``WEB_DATASETS`` order) cut into passages of at most
``MAX_PASSAGE_TOKENS`` tokens (``utils.documents.PASSAGE_TOKENIZER``),
whole sentences where a sentence fits, the page title on the first line of
each passage as in corpus_wiki; a passage id is ``web_<url hash>_<k>``.
Written again (atomically) from the fetched pages when they or the cut
changed since it was written (``web_pages/corpus_web.json`` next to it
records what it was written from), so its ids are stable.  It holds the web
gold pages of the web datasets only: a web passage a retriever returns is
always some question's gold page.

corpus_wiki_web is not rewritten by default: every change of its rows means
building its whole index again.  A corpus whose web rows are not corpus_web's
(by its sidecar, ``corpus_file.web_status``) is reported with a warning;
``web.write_corpus`` of the build config writes it again
(``corpus_file.write_corpus``) for one data_prepare run.
"""

import hashlib
import json
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Optional
from urllib.parse import urlsplit

from tqdm import tqdm

from utils.io import atomic_open, atomic_write_text, drop_partial_line, iter_jsonl
from utils.documents import MAX_PASSAGE_TOKENS, PASSAGE_TOKENIZER, token_ends

from ..config import DatasetPaths, WebConfig
from .corpus_file import WEB_ID_PREFIX, corpus_file, web_status, write_corpus
from .fetch.http_client import HttpClient, error_text

log = logging.getLogger(__name__)


# A page that failed transiently is fetched this many times in all; then
# its failure is final.
MAX_ATTEMPTS = 3
# Sentence ends inside a paragraph.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'“(\[A-Z0-9])")


# A Wayback Machine address around an archived URL.
_WAYBACK_PREFIX = re.compile(r"^https?://web\.archive\.org/web/\d+[a-z_]*/", re.IGNORECASE)


def _address(url: str):
    """``(path segments, query)`` of *url*, its Wayback Machine wrapping
    removed."""
    url = _WAYBACK_PREFIX.sub("", url.strip())
    parts = urlsplit(url if "://" in url else "https://" + url)
    return [s for s in parts.path.split("/") if s], parts.query


def _is_home(segments: List[str], query: str) -> bool:
    """A site's home page: no path (or only a language code, "/nl") and no
    query."""
    return not query and (not segments or (len(segments) == 1 and len(segments[0]) <= 3))


def redirected_home(url: str, final_url: Optional[str]) -> bool:
    """The fetch of *url*, a page below a site's home page, ended on a
    site's home page (*final_url*, the fetch's last address): the page is
    gone or hidden (a removed article, a consent or regional page)."""
    if not final_url:
        return False
    return not _is_home(*_address(url)) and _is_home(*_address(final_url))


# The datasets with web gold pages, each with its page store; corpus_web
# is written from all of them, in this order.
WEB_DATASETS = ("webshaper", "openresearcher")


def web_corpus_path() -> Path:
    """corpus_web: ``web_pages/corpus_web.jsonl`` of webshaper's raw folder."""
    return DatasetPaths("webshaper").web_corpus


def _web_corpus_record() -> Path:
    """What corpus_web was last written from, next to it."""
    return DatasetPaths("webshaper").web_corpus_record


def failed_transiently(row: dict) -> bool:
    """A failure a retry may fix: transport errors, HTTP 429 / 5xx, or a
    Wayback fallback that could not query the archive."""
    status = row["status"]
    return (status in ("error", "http_429") or status.startswith("http_5")
            or row.get("wayback_status") == "wayback_error")


def web_fetches(paths: DatasetPaths) -> Dict[str, dict]:
    """The fetch row of each web page of a dataset's page store by URL
    (``web_pages/index.jsonl``; the latest row of a URL wins)."""
    if not paths.web_pages.exists():
        return {}
    return {r["url"]: r for r in iter_jsonl(paths.web_pages)}


def web_titles(fetches: Dict[str, dict]) -> Dict[str, str]:
    """The title of each web page of *fetches* (``web_fetches``) that has
    one, spaces stripped (a blank title is none)."""
    return {url: str(r["title"]).strip() for url, r in fetches.items() if r.get("title") and str(r["title"]).strip()}


def is_final(row: Optional[dict]) -> bool:
    """A page with a final outcome: fetched, failed for good, or failed
    transiently ``MAX_ATTEMPTS`` times."""
    return row is not None and (not failed_transiently(row) or row.get("attempts", 1) >= MAX_ATTEMPTS)


class PageStore:
    """``web_pages/index.jsonl`` and ``web_pages/text.jsonl`` (append, the
    latest row of a URL wins)."""

    def __init__(self, paths: DatasetPaths):
        self.paths = paths
        self.rows: Dict[str, dict] = {}
        paths.web_pages.parent.mkdir(parents=True, exist_ok=True)
        for path in (paths.web_pages, paths.web_text):
            drop_partial_line(path)
        if paths.web_pages.exists():
            self.rows = {r["url"]: r for r in iter_jsonl(paths.web_pages)}
        self._lock = threading.Lock()

    def add(self, row: dict, text: Optional[str]) -> None:
        """The text first: a crash in between leaves an unused text row,
        never a fetched row without its text."""
        with self._lock:
            if failed_transiently(row):
                prev = self.rows.get(row["url"])
                row["attempts"] = (prev.get("attempts", 1) if prev and failed_transiently(prev) else 0) + 1
            if text is not None:
                with open(self.paths.web_text, "a", encoding="utf-8", errors="replace") as fh:
                    fh.write(json.dumps({"url": row["url"], "text": text}, ensure_ascii=False) + "\n")
            with open(self.paths.web_pages, "a", encoding="utf-8", errors="replace") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.rows[row["url"]] = row

    def texts(self) -> Dict[str, str]:
        """The text of every fetched page (the latest row of a URL)."""
        if not self.paths.web_text.exists():
            return {}
        return {r["url"]: r["text"] for r in iter_jsonl(self.paths.web_text)}


def to_fetch(cfg: WebConfig, store: PageStore, urls: List[str]) -> List[str]:
    """The pages of *urls* to fetch: those without a final row and, with
    ``cfg.refetch_failed``, every one whose last fetch failed."""
    def due(url: str) -> bool:
        row = store.rows.get(url)
        return not is_final(row) or (cfg.refetch_failed and row["status"] != "ok")

    return [u for u in dict.fromkeys(urls) if due(u)]


def fetch_pages(cfg: WebConfig, store: PageStore, urls: List[str]) -> None:
    """Fetch the pages of *urls* that are due (``to_fetch``) into *store*."""
    todo = to_fetch(cfg, store, urls)
    print(f"[web] {len(set(urls))} web gold pages: {len(set(urls)) - len(todo)} with a final outcome, "
          f"{len(todo)} to fetch" + (" (refetch_failed: the failed ones again)" if cfg.refetch_failed else ""))
    if not todo:
        return
    # Trafilatura and pypdf only when pages are fetched.
    from .fetch.web_pages import WebFetcher
    http = HttpClient(cfg.contact, cfg.timeout, cfg.max_retries)
    wayback = HttpClient(cfg.contact, cfg.timeout, cfg.max_retries, cfg.wayback_rate_per_min) if cfg.wayback else None
    fetcher = WebFetcher(http, wayback, cfg.min_words, cfg.wayback_timestamp)
    # Per-page extraction warnings are noise: the outcome is the page status.
    for name, level in (("trafilatura", logging.CRITICAL), ("pypdf", logging.CRITICAL), ("urllib3", logging.ERROR)):
        logging.getLogger(name).setLevel(level)

    def one(url: str) -> None:
        try:
            result = fetcher.fetch(url)
        except Exception as exc:  # noqa: BLE001 - recorded, retried next run
            result = {"status": "error", "error": error_text(exc)}
        text = result.pop("text", None) if result.get("status") == "ok" else None
        result.pop("text", None)
        store.add({"url": url, **result}, text)

    with ThreadPoolExecutor(max_workers=max(1, cfg.workers)) as pool:
        futures = [pool.submit(one, u) for u in todo]
        for future in tqdm(as_completed(futures), total=len(futures), desc="[web]", dynamic_ncols=True, mininterval=10):
            future.result()
    statuses: Dict[str, int] = {}
    for u in todo:
        statuses[store.rows[u]["status"]] = statuses.get(store.rows[u]["status"], 0) + 1
    print(f"[web] fetched: {dict(sorted(statuses.items()))}")


# ── corpus_web ───────────────────────────────────────────────────────────────

def _pieces(unit: str, max_tokens: int) -> List[str]:
    """*unit* cut into pieces of at most *max_tokens* tokens."""
    ends = token_ends(unit)
    if len(ends) <= max_tokens:
        return [unit]
    out, start = [], 0
    for i in range(max_tokens - 1, len(ends), max_tokens):
        out.append(unit[start:ends[i]].strip())
        start = ends[i]
    if start < len(unit):
        out.append(unit[start:].strip())
    return [p for p in out if p]


def chunk_text(text: str, max_tokens: int = MAX_PASSAGE_TOKENS) -> List[str]:
    """*text* as passages of at most *max_tokens* tokens: its sentences in
    order, as many per passage as fit (a longer sentence cut by tokens)."""
    units = [p for line in text.splitlines() for s in _SENTENCE_END.split(line.strip()) if s.strip()
             for p in _pieces(s.strip(), max_tokens)]
    chunks: List[str] = []
    current: List[str] = []
    size = 0
    for unit in units:
        n = len(token_ends(unit))
        # A joining space is about one token.
        if current and size + 1 + n > max_tokens:
            chunks.append(" ".join(current))
            current, size = [], 0
        size += n + (1 if current else 0)
        current.append(unit)
    if current:
        chunks.append(" ".join(current))
    return chunks


def passage_id(url: str, k: int) -> str:
    return f"{WEB_ID_PREFIX}{hashlib.sha1(url.encode('utf-8')).hexdigest()[:12]}_{k}"


def _signature(stores: List[PageStore]) -> dict:
    """What corpus_web is written from: the pages of every web dataset (the
    sizes of the append-only page files) and the cut (this module, the
    token limit and the tokenizer)."""
    def size(path: Path) -> int:
        return path.stat().st_size if path.exists() else 0
    return {"pages": {s.paths.dataset: {"index_bytes": size(s.paths.web_pages), "text_bytes": size(s.paths.web_text)}
                      for s in stores},
            "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
            "max_tokens": MAX_PASSAGE_TOKENS, "tokenizer": PASSAGE_TOKENIZER}


class WebCorpus(NamedTuple):
    """corpus_web as ``write_web_corpus`` returns it: the passage ids of each
    page (URL -> ids, in page order) and the text of the pages asked for
    (URL -> the ``contents`` of its passages, title line then chunk, joined
    by newlines)."""
    chunks: Dict[str, List[str]]
    texts: Dict[str, str]


def _add_passage(corpus: WebCorpus, wanted: set, url: str, pid: str, contents: str) -> None:
    corpus.chunks.setdefault(url, []).append(pid)
    if url in wanted:
        corpus.texts[url] = corpus.texts[url] + "\n" + contents if url in corpus.texts else contents


def write_web_corpus(cfg: WebConfig, text_urls: Iterable[str] = ()) -> WebCorpus:
    """corpus_web from every fetched page of the web datasets' stores
    (``WEB_DATASETS``), replaced atomically (kept when it was written from
    the same pages and cut), then compared with the web rows of
    corpus_wiki_web (``check_corpus``); returns the passage ids of each
    page and the text of the pages of *text_urls* it has (``WebCorpus``)."""
    path = web_corpus_path()
    record = _web_corpus_record()
    stores = [PageStore(DatasetPaths(d)) for d in WEB_DATASETS]
    signature = _signature(stores)
    wanted = set(text_urls)
    out = WebCorpus({}, {})
    if path.exists() and record.exists():
        written = json.loads(record.read_text(encoding="utf-8"))
        if written.get("signature") == signature and written.get("corpus_bytes") == path.stat().st_size:
            for row in iter_jsonl(path):
                _add_passage(out, wanted, row["url"], row["id"], row["contents"])
            print(f"[web] corpus_web unchanged: {sum(map(len, out.chunks.values()))} passages of "
                  f"{len(out.chunks)} pages ({path})")
            check_corpus(cfg, path)
            return out
    rows: Dict[str, dict] = {}
    texts: Dict[str, str] = {}
    for store in stores:
        own = store.texts()
        for url, row in store.rows.items():
            if url not in rows and row["status"] == "ok" and url in own:
                rows[url], texts[url] = row, own[url]
    with atomic_open(path, errors="replace") as fh:
        for url in sorted(rows):
            title = rows[url].get("title") or url
            for k, chunk in enumerate(chunk_text(texts[url]), 1):
                pid, contents = passage_id(url, k), f"{title}\n{chunk}"
                fh.write(json.dumps({"id": pid, "contents": contents, "url": url}, ensure_ascii=False) + "\n")
                _add_passage(out, wanted, url, pid, contents)
    atomic_write_text(record, json.dumps({"signature": signature, "corpus_bytes": path.stat().st_size}, indent=2) + "\n")
    print(f"[web] corpus_web: {sum(map(len, out.chunks.values()))} passages of {len(out.chunks)} pages -> {path}")
    check_corpus(cfg, path)
    return out


def check_corpus(cfg: WebConfig, path: Path) -> None:
    """Compare corpus_web *path* with the web rows of corpus_wiki_web (when
    that is there: ``wiki.ensure_corpus`` adds corpus_web when it makes it).
    ``cfg.write_corpus``: write corpus_wiki_web again when they differ
    (``corpus_file.write_corpus``); else warn and go on."""
    if not corpus_file().exists():
        return
    if cfg.write_corpus:
        write_corpus(corpus_file(), path)
        return
    behind = web_status(path)
    if behind is not None:
        print(f"[web] WARNING: corpus_wiki_web is behind corpus_web ({behind}; {corpus_file()}, {path}); "
              "rerun with web.write_corpus: true, then rebuild the index "
              "(indexing/index_builder.py --dataset infoseek_hard)")
