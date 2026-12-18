"""Look up corpus documents by id or by row without loading the corpus.

A corpus JSONL (``{"id", "contents"}`` per line) can be tens of GB, so
:class:`CorpusLookup` keeps a byte-offset index next to it,
``{corpus}.offsets.npz``: the 64-bit hash of every doc id, sorted, with the
byte offset of its line.  The index is built by one pass over the corpus the
first time it is needed (minutes for the largest corpus) and loaded
afterwards, so fetching a few hundred documents is a few hundred seeks.  The
index stores the corpus file's (size, mtime_ns) it was built from and is
rebuilt when they differ, also while a lookup is open (a corpus replaced
under it, ``os.replace``, is seen by a later fetch).  An open lookup checks
the corpus file at most once per ``CHECK_INTERVAL`` seconds: a ``stat`` on
GPFS is a metadata server round trip, and a search fetches on every call.

The rows of the corpus are its non-blank lines in file order, as the index
builder encodes them (index row i is corpus row i): the byte offsets of
the index sorted are the offsets of the rows (``row_offsets``), so a dense
retriever fetches its hits by row (``rows``) from the same file.
"""

import hashlib
import json
import os
import re
import threading
import time
from array import array
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from tqdm import tqdm

# The read buffer of a fetch (a seek, then one line).  Python's default is
# the file system block size, 16 MiB on GPFS: every fetched row of ~2 KB
# would read 16 MiB.
_FETCH_BUFFER = 1 << 16

#: Seconds between two checks of an open lookup's corpus file for a change.
CHECK_INTERVAL = 30.0

# The string id at the start of a corpus line, read without parsing the line.
_ID_RE = re.compile(rb'^\{\s*"id"\s*:\s*"((?:[^"\\]|\\.)*)"')


def _id_hash(doc_id: str) -> int:
    return int.from_bytes(hashlib.blake2b(doc_id.encode("utf-8"), digest_size=8).digest(), "little")


def _line_id(line: bytes) -> str:
    m = _ID_RE.match(line)
    if m:
        return json.loads(b'"' + m.group(1) + b'"')
    return str(json.loads(line)["id"])


def split_contents(contents: str) -> Tuple[str, str]:
    """``(title, text)`` of a corpus ``contents`` field: the first line is
    the title when the field has more than one line."""
    first, sep, rest = contents.strip().partition("\n")
    return (first.strip(), rest.strip()) if sep else ("", first.strip())


class CorpusLookup:
    """Fetch documents of one corpus JSONL by id.

    Args:
        corpus_path: The corpus JSONL file.
    """

    def __init__(self, corpus_path: Path | str) -> None:
        self.corpus_path = Path(corpus_path)
        self.index_path = self.corpus_path.with_name(self.corpus_path.name + ".offsets.npz")
        self._hashes: np.ndarray | None = None
        self._offsets: np.ndarray | None = None
        # (offsets, offsets sorted): the row offsets of the loaded index.
        self._rows: Tuple[np.ndarray, np.ndarray] | None = None
        # The corpus file's (size, mtime_ns) of the loaded index, and when
        # (time.monotonic) the corpus file was last checked against it.
        self._version: Tuple[int, int] | None = None
        self._checked_at = 0.0
        # Guards the loaded arrays: the generate stage's threads share a lookup.
        self._lock = threading.Lock()

    def _build_index(self, version: Tuple[int, int]) -> None:
        """Write the offset index of the corpus, stamped with *version*, the
        corpus file's (size, mtime_ns) read before the pass: a corpus changed
        during the pass then no longer matches it."""
        # Typed arrays: tens of millions of Python ints would take gigabytes.
        hashes, offsets = array("Q"), array("Q")
        size = version[0]
        with open(self.corpus_path, "rb") as f, tqdm(total=size, unit="B", unit_scale=True,
                                                     desc=f"Indexing {self.corpus_path.name}") as bar:
            offset = 0
            for line in f:
                if line.strip():
                    hashes.append(_id_hash(_line_id(line)))
                    offsets.append(offset)
                offset += len(line)
                bar.update(len(line))
        hashes_arr = np.frombuffer(hashes, dtype=np.uint64)
        order = np.argsort(hashes_arr, kind="stable")
        # Per process: workers that build the index at once do not share a temp file.
        tmp = self.index_path.with_name(f"{self.index_path.name}.{os.getpid()}.tmp.npz")
        np.savez(tmp, hashes=hashes_arr[order], offsets=np.frombuffer(offsets, dtype=np.uint64)[order],
                 corpus_version=np.array(version, dtype=np.int64))
        os.replace(tmp, self.index_path)

    def _corpus_version(self) -> Tuple[int, int]:
        stat = self.corpus_path.stat()
        return stat.st_size, stat.st_mtime_ns

    def _read_index(self, version: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray] | None:
        """``(hashes, offsets)`` of the index file when it was built from
        the corpus *version*, else None (missing, or of another version)."""
        try:
            index = np.load(self.index_path)
        except FileNotFoundError:
            return None
        with index:
            if "corpus_version" not in index.files or tuple(index["corpus_version"].tolist()) != version:
                return None
            return index["hashes"], index["offsets"]

    def _load_index(self) -> Tuple[np.ndarray, np.ndarray]:
        """The loaded ``(hashes, offsets)``, loaded (or built) first when
        not loaded yet or when the corpus file changed since."""
        with self._lock:
            now = time.monotonic()
            if self._hashes is not None and now - self._checked_at < CHECK_INTERVAL:
                return self._hashes, self._offsets
            version = self._corpus_version()
            self._checked_at = now
            if self._hashes is not None and version == self._version:
                return self._hashes, self._offsets
            # Not loaded, or the corpus changed since (replaced under this lookup).
            self._hashes = self._offsets = self._rows = None
            loaded = self._read_index(version)
            if loaded is None:
                self._build_index(version)
                loaded = self._read_index(version)
                if loaded is None:
                    raise RuntimeError(f"{self.corpus_path} changed while its offset index was built")
            self._hashes, self._offsets = loaded
            self._version = version
            return loaded

    def ensure_index(self) -> None:
        """Build the offset index now when it is missing or of another
        corpus version (e.g. once, before several workers would each build it)."""
        self._load_index()

    def contents(self, doc_ids: Iterable[str]) -> Dict[str, str]:
        """``{doc_id: contents}`` for the ids found in the corpus; ``contents``
        is the corpus field as stored (what the retrievers return)."""
        wanted = sorted(set(doc_ids))
        if not wanted:
            return {}
        hashes, offsets = self._load_index()
        found: Dict[str, str] = {}
        with open(self.corpus_path, "rb", buffering=_FETCH_BUFFER) as f:
            for doc_id in wanted:
                h = np.uint64(_id_hash(doc_id))
                i = int(np.searchsorted(hashes, h))
                # Equal hashes sit side by side; the line's own id settles a collision.
                while i < len(hashes) and hashes[i] == h:
                    f.seek(int(offsets[i]))
                    record = json.loads(f.readline())
                    if str(record.get("id")) == doc_id:
                        found[doc_id] = record.get("contents", "")
                        break
                    i += 1
        return found

    def row_offsets(self) -> np.ndarray:
        """The byte offset of every corpus row, in row order (its length is
        the corpus's row count)."""
        _, offsets = self._load_index()
        with self._lock:
            # Kept with the offsets they were sorted from (an index reloaded
            # meanwhile has other offsets).
            if self._rows is None or self._rows[0] is not offsets:
                self._rows = (offsets, np.sort(offsets))
            return self._rows[1]

    def rows(self, row_idxs: Iterable[int]) -> List[dict]:
        """The records (the parsed lines) of the corpus rows *row_idxs*, in
        their order; a row out of range raises IndexError."""
        offsets = self.row_offsets()
        out = []
        with open(self.corpus_path, "rb", buffering=_FETCH_BUFFER) as f:
            for i in row_idxs:
                i = int(i)
                if not 0 <= i < len(offsets):
                    raise IndexError(f"row {i} of {self.corpus_path} ({len(offsets):,} rows)")
                f.seek(int(offsets[i]))
                out.append(json.loads(f.readline()))
        return out

    def get(self, doc_ids: Iterable[str]) -> Dict[str, Dict[str, str]]:
        """``{doc_id: {"title", "text"}}`` for the ids found in the corpus."""
        found: Dict[str, Dict[str, str]] = {}
        for doc_id, contents in self.contents(doc_ids).items():
            title, text = split_contents(contents)
            found[doc_id] = {"title": title, "text": text}
        return found
