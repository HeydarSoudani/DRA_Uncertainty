"""Merge FAISS Flat indexes into one by streaming their bytes.

corpus_wiki_web (``training_datasets/corpus/corpus_file.py``) is the wiki
rows, then the web rows (corpus_web), always last; its index row ``i`` is
corpus row ``i``.  When corpus_web changes, only corpus_web is encoded
(``index_builder.py`` with ``--corpus_path`` on corpus_web) and this tool
puts its vectors after the wiki rows of the existing index, without
loading the index: ``faiss.add`` on a 115 GB index needs it in memory and
can reallocate it at twice its size.

A part is ``PATH`` (all its rows) or ``PATH:ROWS`` (its first ROWS rows):
the wiki rows are taken from the merged index itself
(``corpus_wiki_web_qwen3_emb_4b_Flat.index:11215099``).

A Flat index file (``faiss.write_index`` of an ``IndexFlatIP``/``IndexFlatL2``)
is a 45-byte header and the raw float32 vectors::

    0   fourcc       b"IxFI" (inner product) or b"IxF2" (L2)
    4   d            int32
    8   ntotal       int64
    16  two int64 fields faiss writes fixed (1 << 20)
    32  is_trained   1 byte
    33  metric_type  int32
    37  n_floats     uint64, ntotal * d
    45  vectors      ntotal * d float32

The merged file is the first part's header with ``ntotal`` and ``n_floats``
patched, then the parts' vectors in order.  Every run first checks this
layout against faiss's own merge (the bytes must be equal, ``self_test``).

Two modes:

- copy (``--out`` a new file): written through a temporary file in the
  folder of ``--out``, renamed at the end; needs the space of the whole
  merged index.
- in place (the first part is ``--out:ROWS``): the file keeps its first ROWS
  rows and gets the other parts appended; needs only the space of the
  appended rows.  The rows it drops are first written to ``--backup`` (a
  Flat index of its own, which must not exist yet), so the old index can be
  restored: ``--out OLD --index OLD:ROWS --index BACKUP --backup OTHER`` in
  place again (the merged rows, dropped then, go to OTHER).
  Order: backup, header set to ROWS rows, file cut after them, parts
  appended, header set to the final count.  The kept rows are never
  written.  An interrupted run leaves a file whose header counts the kept
  rows (or the old rows) with a partial tail after them; running the same
  command again finishes it (the backup, already written, is reused when
  it holds the dropped rows).

A process reading the index (``faiss.IO_FLAG_MMAP`` in the retriever)
while it is merged in place reads changing bytes: no search job may run
on it meanwhile.
"""

import argparse
import os
import shutil
import struct
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

HEADER_SIZE = 45
FLAT_FOURCCS = (b"IxFI", b"IxF2")
_COPY_BUFFER = 64 << 20


def read_header(path: str, trailing_ok: bool = False) -> dict:
    """The header fields of a Flat index file, checked against its size
    (*trailing_ok*: bytes after the rows the header counts are allowed, the
    partial tail of an interrupted in-place merge)."""
    with open(path, "rb") as f:
        head = f.read(HEADER_SIZE)
    if len(head) < HEADER_SIZE or head[:4] not in FLAT_FOURCCS:
        raise SystemExit(f"{path}: not a FAISS Flat index (fourcc {head[:4]!r})")
    d, ntotal = struct.unpack_from("<iq", head, 4)
    metric = struct.unpack_from("<i", head, 33)[0]
    n_floats = struct.unpack_from("<Q", head, 37)[0]
    size, want = os.path.getsize(path), HEADER_SIZE + 4 * n_floats
    if n_floats != ntotal * d or size < want or (size > want and not trailing_ok):
        raise SystemExit(f"{path}: header (d={d}, ntotal={ntotal:,}, n_floats={n_floats:,}) "
                         f"does not match the file size {size:,}")
    return {"head": head, "fourcc": head[:4], "d": d, "ntotal": ntotal, "metric": metric}


def parse_part(spec: str) -> Tuple[str, Optional[int]]:
    """``PATH`` or ``PATH:ROWS`` (a trailing ``:<digits>``)."""
    path, sep, rows = spec.rpartition(":")
    if sep and rows.isdigit() and path:
        return path, int(rows)
    return spec, None


def _same_file(a: str, b: str) -> bool:
    """Whether *a* and *b* name one file (a symbolic or hard link counts);
    by their resolved paths when one does not exist yet."""
    if os.path.exists(a) and os.path.exists(b):
        return os.path.samefile(a, b)
    return os.path.realpath(a) == os.path.realpath(b)


def _header(first: dict, ntotal: int) -> bytes:
    head = bytearray(first["head"])
    struct.pack_into("<q", head, 8, ntotal)
    struct.pack_into("<Q", head, 37, ntotal * first["d"])
    return bytes(head)


def _copy_rows(src_path: str, dst, start: int, rows: int, d: int) -> None:
    """Copy rows ``[start, start + rows)`` of Flat index *src_path* to *dst*."""
    left = 4 * d * rows
    with open(src_path, "rb") as src:
        src.seek(HEADER_SIZE + 4 * d * start)
        while left:
            buf = src.read(min(_COPY_BUFFER, left))
            if not buf:
                raise SystemExit(f"{src_path}: ended {left:,} bytes early")
            dst.write(buf)
            left -= len(buf)


def _resolve(parts: List[Tuple[str, Optional[int]]], trailing_ok_first: bool = False) -> Tuple[dict, List[int]]:
    """The first part's header and the rows taken of every part, checked:
    same fourcc, d and metric, ROWS at most the part's row count."""
    headers = [read_header(p, trailing_ok=trailing_ok_first and i == 0) for i, (p, _) in enumerate(parts)]
    first = headers[0]
    rows = []
    for (path, want), h in zip(parts, headers):
        if (h["fourcc"], h["d"], h["metric"]) != (first["fourcc"], first["d"], first["metric"]):
            raise SystemExit(f"{path}: fourcc/d/metric differ from {parts[0][0]}")
        if want is not None and want > h["ntotal"]:
            raise SystemExit(f"{path}: {want:,} rows asked, it has {h['ntotal']:,}")
        rows.append(h["ntotal"] if want is None else want)
    return first, rows


def _fsync(fh) -> None:
    fh.flush()
    os.fsync(fh.fileno())


def merge(parts: List[Tuple[str, Optional[int]]], out: str) -> int:
    """Copy mode: write the merge of *parts* to the new file *out* (through
    a temporary file in its folder, renamed at the end); return its ntotal."""
    first, rows = _resolve(parts)
    ntotal = sum(rows)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(out)), suffix=".tmp")
    try:
        # mkstemp creates the file 0600: give it the first part's mode.
        os.chmod(tmp, os.stat(parts[0][0]).st_mode & 0o777)
        with os.fdopen(fd, "wb") as dst:
            dst.write(_header(first, ntotal))
            for (path, _), n in zip(parts, rows):
                _copy_rows(path, dst, 0, n, first["d"])
            _fsync(dst)
        if os.path.getsize(tmp) != HEADER_SIZE + 4 * ntotal * first["d"]:
            raise SystemExit(f"{tmp}: wrong size after the copy")
        os.replace(tmp, out)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return ntotal


def _write_backup(index: str, first: dict, keep: int, old_rows: int, backup: str) -> None:
    """Rows ``[keep, old_rows)`` of *index* as a Flat index *backup*
    (through a temporary file next to it)."""
    n = old_rows - keep
    tmp = backup + ".tmp"
    try:
        with open(tmp, "wb") as dst:
            dst.write(_header(first, n))
            _copy_rows(index, dst, keep, n, first["d"])
            _fsync(dst)
        os.replace(tmp, backup)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    read_header(backup)


#: Rows compared by ``_backup_matches``: the first, the last and this many
#: more, evenly spaced.
_BACKUP_SAMPLE_ROWS = 8


def _backup_matches(index: str, first: dict, keep: int, old_rows: int, backup: str) -> bool:
    """Whether *backup* holds rows ``[keep, old_rows)`` of *index* (its
    size, its first and last rows and a few rows evenly spaced between)."""
    h = read_header(backup)
    n, row = old_rows - keep, 4 * first["d"]
    if h["d"] != first["d"] or h["ntotal"] != n:
        return False
    if n == 0:
        return True
    with open(index, "rb") as a, open(backup, "rb") as b:
        sample = {0, n - 1} | {(n - 1) * k // (_BACKUP_SAMPLE_ROWS + 1)
                               for k in range(1, _BACKUP_SAMPLE_ROWS + 1)}
        for i in sorted(sample):
            a.seek(HEADER_SIZE + row * (keep + i))
            b.seek(HEADER_SIZE + row * i)
            if a.read(row) != b.read(row):
                return False
    return True


def merge_in_place(index: str, keep: int, parts: List[Tuple[str, Optional[int]]],
                   backup: Optional[str]) -> int:
    """In-place mode: *index* keeps its first *keep* rows and gets *parts*
    appended (the dropped rows first written to *backup*); return its new
    ntotal.  See the module docstring for the order and for a rerun."""
    first, rows = _resolve([(index, keep)] + list(parts), trailing_ok_first=True)
    d, row = first["d"], 4 * first["d"]
    old_rows = first["ntotal"]
    ntotal = keep + sum(rows[1:])
    if old_rows > keep:
        if not backup:
            raise SystemExit(f"{index}: {old_rows - keep:,} rows after row {keep:,} would be dropped; "
                             "give --backup for them")
        if os.path.exists(backup):
            if not _backup_matches(index, first, keep, old_rows, backup):
                raise SystemExit(f"{backup} exists and does not hold rows {keep:,}..{old_rows:,} of {index}; "
                                 "move it away first")
            print(f"[merge] {backup}: already holds the {old_rows - keep:,} dropped rows, reused")
        else:
            print(f"[merge] backup of rows {keep:,}..{old_rows:,} -> {backup}")
            _write_backup(index, first, keep, old_rows, backup)
    with open(index, "r+b") as fh:
        # The header first: from here on the file counts only the kept rows,
        # whatever follows them.
        fh.seek(0)
        fh.write(_header(first, keep))
        _fsync(fh)
        fh.truncate(HEADER_SIZE + row * keep)
        _fsync(fh)
        fh.seek(0, os.SEEK_END)
        for (path, _), n in zip(parts, rows[1:]):
            _copy_rows(path, fh, 0, n, d)
        _fsync(fh)
        fh.seek(0)
        fh.write(_header(first, ntotal))
        _fsync(fh)
    read_header(index)
    return ntotal


def self_test() -> None:
    """Both modes equal faiss's own index of the same rows, byte for byte;
    the in-place backup equals faiss's index of the dropped rows, and an
    interrupted in-place run finishes when run again."""
    import faiss
    import numpy as np
    rng = np.random.default_rng(0)

    def write(cls, d, x, path):
        ix = cls(d)
        ix.add(x)
        faiss.write_index(ix, path)
        return path

    def check(a, b, what):
        if Path(a).read_bytes() != Path(b).read_bytes():
            raise SystemExit(f"self-test failed: {what}")

    with tempfile.TemporaryDirectory() as tmp:
        for d, cls in ((4, faiss.IndexFlatIP), (8, faiss.IndexFlatL2)):
            a, b, c = (rng.random((n, d), dtype=np.float32) for n in (5, 3, 7))
            old = write(cls, d, np.vstack([a, b]), f"{tmp}/old.index")
            new = write(cls, d, c, f"{tmp}/new.index")
            want = write(cls, d, np.vstack([a, c]), f"{tmp}/want.index")
            want_b = write(cls, d, b, f"{tmp}/want_b.index")
            # Copy mode, with a PATH:ROWS part.
            merge([(old, 5), (new, None)], f"{tmp}/copy.index")
            check(f"{tmp}/copy.index", want, f"copy mode, {cls.__name__}")
            if os.stat(f"{tmp}/copy.index").st_mode & 0o777 != os.stat(old).st_mode & 0o777:
                raise SystemExit(f"self-test failed: copy mode file mode, {cls.__name__}")
            # In-place mode and its backup.
            work = shutil.copy(old, f"{tmp}/work.index")
            merge_in_place(work, 5, [(new, None)], f"{tmp}/backup.index")
            check(work, want, f"in-place mode, {cls.__name__}")
            check(f"{tmp}/backup.index", want_b, f"in-place backup, {cls.__name__}")
            # A backup differing in a middle row only is not taken as the dropped rows.
            big = write(cls, d, rng.random((20, d), dtype=np.float32), f"{tmp}/big.index")
            first_big = read_header(big)
            _write_backup(big, first_big, 2, 20, f"{tmp}/big_backup.index")
            if not _backup_matches(big, first_big, 2, 20, f"{tmp}/big_backup.index"):
                raise SystemExit(f"self-test failed: backup match, {cls.__name__}")
            with open(f"{tmp}/big_backup.index", "r+b") as fh:
                fh.seek(HEADER_SIZE + 4 * d * 9)
                fh.write(np.full(d, -1, dtype=np.float32).tobytes())
            if _backup_matches(big, first_big, 2, 20, f"{tmp}/big_backup.index"):
                raise SystemExit(f"self-test failed: backup with a changed middle row matched, {cls.__name__}")
            # Restore from the backup.
            merge_in_place(work, 5, [(f"{tmp}/backup.index", None)], f"{tmp}/backup_new.index")
            check(f"{tmp}/backup_new.index", new, f"restore backup, {cls.__name__}")
            Path(f"{tmp}/backup_new.index").unlink()
            check(work, old, f"restore from the backup, {cls.__name__}")
            # An interrupted run (header at the kept rows, a partial tail),
            # then the same command again with its backup in place.
            with open(work, "r+b") as fh:
                first = read_header(old)
                fh.write(_header(first, 5))
                fh.truncate(HEADER_SIZE + 4 * d * 5)
                fh.seek(0, os.SEEK_END)
                fh.write(c[:2].tobytes())
            merge_in_place(work, 5, [(new, None)], f"{tmp}/backup.index")
            check(work, want, f"rerun after an interrupted in-place merge, {cls.__name__}")
            for p in Path(tmp).glob("*.index"):
                p.unlink()
    print(f"[merge] self-test passed (faiss {faiss.__version__})")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="in place: --out INDEX --index INDEX:ROWS --index NEW --backup OLD_TAIL")
    parser.add_argument("--index", action="append", default=[],
                        help="a part, PATH or PATH:ROWS (its first ROWS rows), in row order (repeat)")
    parser.add_argument("--out", help="the merged index: a new file, or the first part's PATH (in place)")
    parser.add_argument("--backup", help="in place: a new Flat index file for the rows the merge drops")
    parser.add_argument("--self-test", action="store_true", help="only check both modes against faiss")
    args = parser.parse_args()
    self_test()
    if args.self_test:
        return
    if len(args.index) < 2 or not args.out:
        parser.error("give --out and two or more --index")
    parts = [parse_part(s) for s in args.index]
    for path, _ in parts:
        if not os.path.exists(path):
            raise SystemExit(f"missing: {path}")
    in_place = _same_file(parts[0][0], args.out)
    if any(_same_file(p, args.out) for p, _ in parts[1:]):
        raise SystemExit(f"{args.out} may only be the first part")
    if in_place:
        if parts[0][1] is None:
            raise SystemExit(f"in place: give the rows to keep, --index {args.out}:ROWS")
        if args.backup and (_same_file(args.backup, args.out) or any(_same_file(args.backup, p) for p, _ in parts)):
            raise SystemExit("--backup must be a file of its own")
        print(f"[merge] in place: {args.out} keeps {parts[0][1]:,} rows, + {' + '.join(p for p, _ in parts[1:])}")
        ntotal = merge_in_place(args.out, parts[0][1], parts[1:], args.backup)
    else:
        if args.backup:
            parser.error("--backup is for an in-place merge only")
        if os.path.exists(args.out):
            raise SystemExit(f"{args.out} exists; remove it first, or merge in place (--index {args.out}:ROWS first)")
        print(f"[merge] {' + '.join(args.index)} -> {args.out}")
        ntotal = merge(parts, args.out)
    print(f"[merge] {args.out}: {ntotal:,} rows ({os.path.getsize(args.out):,} bytes)")


if __name__ == "__main__":
    main()
