"""corpus_wiki_web: the one corpus file of infoseek_hard, frames and
webshaper (``layout.WIKI_WEB_DATASETS``), with its index under
``DATA_ROOT/wiki_web``, like the corpus of an inference dataset.

Its rows: the chunks of InfoSeek's wiki-25-512 (``wiki.py``, downloaded),
then the passages of WebShaper's web gold pages (``web.py``, ids
``web_...``), always last.  Every row is ``{"id", "contents"}`` with a
string id, one schema for every reader of the file: the release's numeric
ids are written as strings and corpus_web's ``url`` field is left out
(kept in corpus_web itself).

``write_corpus`` writes the file from the wiki rows (of the release, or
of the corpus itself) and corpus_web, replacing it atomically, and records
the web rows it wrote in the sidecar ``corpus_wiki_web.web.json`` next to
it (``web_status``): the sha256 and the count of the web rows as written,
the count of the wiki rows, and the corpus file's size and mtime (which
corpus the record belongs to).  The index rows are the corpus rows and the
index builder has no incremental mode, so a rewritten corpus needs its
whole index built again (the dense retriever stops on a row count
mismatch): the corpus is written only when the corpus is made
(``wiki.ensure_corpus``) or when asked (``web.write_corpus`` of the build
config); otherwise a corpus behind corpus_web is reported, not rewritten.
"""

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Optional

from indexing_corpus_dataset.shared.doc_lookup import CorpusLookup
from indexing_corpus_dataset.shared.layout import default_corpus_path
from utils.io import atomic_write_text

# The ids of corpus_web's passages.
WEB_ID_PREFIX = "web_"

# A numeric id at the start of a line of the release, rewritten as a string.
_NUMERIC_ID = re.compile(rb'^\{\s*"id"\s*:\s*(-?\d+)\s*,')
_WEB_LINE = re.compile(rb'^\{\s*"id"\s*:\s*"' + WEB_ID_PREFIX.encode())

# The block size of the backward scan for the web rows (``_tail_rows``).
_TAIL_BLOCK = 1 << 20


def corpus_file() -> Path:
    """``DATA_ROOT/wiki_web/corpus/corpus_wiki_web.jsonl``."""
    return default_corpus_path("infoseek_hard")


def sidecar_file() -> Path:
    """The record of the web rows of corpus_wiki_web,
    ``corpus_wiki_web.web.json`` next to it."""
    path = corpus_file()
    return path.with_name(path.stem + ".web.json")


def is_web_line(line: bytes) -> bool:
    """Whether a corpus line is a passage of corpus_web."""
    return _WEB_LINE.match(line) is not None


def web_rows(web: Path) -> bytes:
    """The rows of corpus_web as the corpus holds them: ``{"id",
    "contents"}`` per line."""
    out = []
    with open(web, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                out.append(json.dumps({"id": str(row["id"]), "contents": row["contents"]}, ensure_ascii=False))
    return ("\n".join(out) + "\n").encode("utf-8") if out else b""


def _digest(tail: bytes) -> str:
    return hashlib.sha256(tail).hexdigest()


def _corpus_version(path: Path) -> dict:
    stat = path.stat()
    return {"corpus_bytes": stat.st_size, "corpus_mtime_ns": stat.st_mtime_ns}


def _write_sidecar(tail: bytes, wiki_rows: int) -> dict:
    record = {"web_sha256": _digest(tail), "web_rows": tail.count(b"\n"), "wiki_rows": wiki_rows,
              **_corpus_version(corpus_file())}
    atomic_write_text(sidecar_file(), json.dumps(record, indent=2) + "\n")
    return record


def _tail_rows(path: Path) -> tuple:
    """``(web rows, offset)`` of corpus *path*: the bytes of its last lines
    that are web lines (``is_web_line``), read backwards from the end of
    the file, and the byte offset where they start."""
    size = path.stat().st_size
    with open(path, "rb") as fh:
        start, buf = size, b""
        while True:
            # The complete lines of buf: those after its first newline (or
            # all of buf at the start of the file).
            first = buf.find(b"\n") if start > 0 else -1
            lines = [] if start > 0 and first < 0 else buf[first + 1:].splitlines(keepends=True)
            web_bytes = 0
            for line in reversed(lines):
                if line.strip() and not is_web_line(line):
                    return buf[len(buf) - web_bytes:], size - web_bytes
                web_bytes += len(line)
            if start == 0:
                return buf, 0
            step = min(_TAIL_BLOCK, start)
            start -= step
            fh.seek(start)
            buf = fh.read(step) + buf


def read_sidecar() -> Optional[dict]:
    """The sidecar record of the corpus as it is now, or None (no corpus,
    no sidecar, or a sidecar of another version of the corpus file)."""
    path, side = corpus_file(), sidecar_file()
    if not path.exists() or not side.exists():
        return None
    try:
        record = json.loads(side.read_text(encoding="utf-8"))
    except ValueError:
        return None
    return record if all(record.get(k) == v for k, v in _corpus_version(path).items()) else None


def adopt_corpus() -> Optional[dict]:
    """The sidecar record of the corpus, written from the corpus itself
    when there is none for it (a corpus written before the sidecar, or
    replaced by hand): its web rows read backwards from its end, its wiki
    rows counted with the offset index of ``CorpusLookup`` (built by one
    pass when missing); the corpus is never rewritten.  None: no corpus."""
    record = read_sidecar()
    if record is not None or not corpus_file().exists():
        return record
    path = corpus_file()
    tail, offset = _tail_rows(path)
    lookup = CorpusLookup(path)
    wiki_rows = int((lookup.row_offsets() < offset).sum())
    record = _write_sidecar(tail, wiki_rows)
    print(f"[corpus] {sidecar_file()}: recorded from the corpus ({wiki_rows:,} wiki rows, "
          f"{record['web_rows']:,} web rows)")
    return record


def web_status(web: Optional[Path]) -> Optional[str]:
    """None when corpus_wiki_web holds the rows of corpus_web *web* (None or
    missing: no web rows) as its web rows (by the sidecar,
    ``adopt_corpus``), else what differs.  No corpus: None (nothing to
    compare; ``wiki.ensure_corpus`` writes it with corpus_web)."""
    record = adopt_corpus()
    if record is None:
        return None
    tail = web_rows(web) if web is not None and web.exists() else b""
    if record["web_sha256"] == _digest(tail):
        return None
    rows = tail.count(b"\n")
    return f"its {record['web_rows']:,} web rows, corpus_web {rows:,} rows, other content"


def write_corpus(wiki_source: Path, web: Optional[Path]) -> bool:
    """Write corpus_wiki_web from the wiki rows of *wiki_source* (the
    release, or the corpus itself: its web rows are left out) and the rows
    of *web* (corpus_web; None: no web rows yet), then its sidecar; returns
    whether the file was written (False: *wiki_source* is the corpus itself
    and its sidecar records these web rows)."""
    out = corpus_file()
    tail = web_rows(web) if web is not None and web.exists() else b""
    if out.exists() and wiki_source.resolve() == out.resolve():
        record = adopt_corpus()
        if record is not None and record["web_sha256"] == _digest(tail):
            return False
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    rows = 0
    try:
        with open(wiki_source, "rb") as src, open(tmp, "wb") as dst:
            for line in src:
                if not line.strip():
                    continue
                if is_web_line(line):
                    break  # the web rows are last
                dst.write(_NUMERIC_ID.sub(rb'{"id": "\1",', line, count=1))
                rows += 1
            dst.write(tail)
        # No sidecar while the corpus is replaced: a crash in between leaves
        # none, and the next run records the corpus as it is (adopt_corpus).
        sidecar_file().unlink(missing_ok=True)
        os.replace(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _write_sidecar(tail, rows)
    print(f"[corpus] {out}: {rows:,} wiki rows" + (f" + corpus_web ({web})" if tail else " (no corpus_web yet)"))
    print("[corpus] the corpus changed: build its index again (indexing/index_builder.py --dataset infoseek_hard)")
    return True
