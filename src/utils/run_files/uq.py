"""Files of the uq stage: ``uq/{run}/queries.jsonl``, or one file per query.

One folder per uncertainty quantification run of the generation (a *run*:
``{method}/{model}`` for a method that calls an LLM, e.g.
``belief_model/qwen3.5_9b_vllm``, or ``{method}`` for one that calls none, e.g.
``verbalized_confidence``; ``uncertainty_quantification.UQMethod.run_name``).
A method's output per query is three kinds of record, so one reader serves
every method:

    meta    {"record": "meta", "schema_version": <the method's>, "query_id": "q1",
             "question": "...", ...the method's meta,
             "tokens": {"input_tokens": .., "output_tokens": .., "total_tokens": .., "num_calls": ..}}
                                                            (a method calling an LLM)
    step    {"record": "step", "query_id": "q1", ...}       zero or more, the method's steps
    final   {"record": "final", "query_id": "q1", ...}      the method's final scores

They are saved in one of two layouts (``UQMethod.per_query_files``):

* one file for the run, ``uq/{run}/queries.jsonl`` (:data:`QUERIES_FILE`;
  every method but the belief model): one line per query,
  ``{"query_id", "schema_version", "question", "meta": {...}, "steps": [...],
  "final": {...}}`` (``meta``, ``steps`` and ``final`` without the
  ``record`` and ``query_id`` keys above).  Lines are appended as queries
  end (:func:`append_uq_query`, under a lock); the last line of a query
  counts, and an unfinished last line left by a killed job is skipped
  (:func:`compact_uq_queries` rewrites the file without both).
* one file per query, ``uq/{run}/{query_id}.jsonl`` (the belief model: large
  step records, a readable view ``uq/{run}/{query_id}.md``, read per query
  by the belief training): the meta line, the step lines, the final line
  (:func:`save_uq_file`, written last and atomically).

The fields of each method's records are described with the method
(``uncertainty_quantification/methods/<method>/method.py``); the scores the
evaluation reads from the final record are the method's ``scores``.  A
query is done when its output is saved with the method's current schema; one
of another schema is stale and run again.  The readers below take either
layout: ``queries.jsonl`` when the folder has one.  The run's settings are in
``run_config.json`` (``uq_methods``), the correctness labels in the
evaluation's files (``eval/generation/``).
"""

import json
import logging
import math
import os
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from utils.io import atomic_open, drop_partial_line, file_lock, read_jsonl

logger = logging.getLogger(__name__)

#: The root of the uq stage's folders: ``{run_dir}/uq/{run}/`` (:func:`uq_dir`).
UQ_DIR = "uq"
#: The one file of a run saved in one file (``uq/{run}/queries.jsonl``).
QUERIES_FILE = "queries.jsonl"


def uq_dir(run_dir: Union[str, Path], run: str) -> Path:
    """``{run_dir}/uq/{run}/``: the files of the uq run *run*
    (``{method}/{model}`` or ``{method}``)."""
    return Path(run_dir) / UQ_DIR / run


def uq_queries_file(run_dir: Union[str, Path], run: str) -> Path:
    """``{run_dir}/uq/{run}/queries.jsonl``: the file of a run saved in one file."""
    return uq_dir(run_dir, run) / QUERIES_FILE


def uq_runs(run_dir: Union[str, Path]) -> List[str]:
    """The uq runs with a folder in the run directory, sorted: a method
    folder holding ``queries.jsonl`` or query files is a run (``{method}``),
    else each of its sub-folders is one (``{method}/{model}``)."""
    root = Path(run_dir) / UQ_DIR
    if not root.is_dir():
        return []
    runs = []
    for method in sorted(p for p in root.iterdir() if p.is_dir()):
        if any(method.glob("*.jsonl")):
            runs.append(method.name)
        runs += [f"{method.name}/{p.name}" for p in sorted(method.iterdir()) if p.is_dir()]
    return runs


#: Decimals of a saved float, and of a :class:`Precise` one.
DECIMALS = 4
PRECISE_DECIMALS = 6


class Precise(float):
    """A float saved to :data:`PRECISE_DECIMALS` decimals, not :data:`DECIMALS`
    (:func:`clean_record`): a value ranked against other queries' values,
    where 4 decimals make ties (e.g. RUPA's search confidences)."""


def clean_record(obj: Any) -> Any:
    """JSON-safe copy: numpy scalars to Python, non-finite floats to None,
    floats rounded to :data:`DECIMALS` decimals (a :class:`Precise` one to
    :data:`PRECISE_DECIMALS`), tuples and sets to lists."""
    if isinstance(obj, Precise):
        value = float(obj)
        return round(value, PRECISE_DECIMALS) if math.isfinite(value) else None
    if isinstance(obj, dict):
        return {str(k): clean_record(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [clean_record(v) for v in obj]
    if isinstance(obj, (bool, int, float, str)) or obj is None:
        if isinstance(obj, float):  # np.float64 too (a float subclass)
            value = float(obj)
            return round(value, DECIMALS) if math.isfinite(value) else None
        return obj
    # numpy values (imported only when one is met: this package stays light).
    import numpy as np
    if isinstance(obj, np.ndarray):
        return clean_record(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return clean_record(float(obj))
    return obj


def _dump(obj: Dict[str, Any]) -> str:
    return json.dumps(clean_record(obj), separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def save_uq_file(run_dir: Union[str, Path], run: str, query_id: str, question: str, schema_version: int,
                 meta: Dict[str, Any], steps: List[Dict[str, Any]], final: Optional[Dict[str, Any]]) -> None:
    """Write ``{run_dir}/uq/{run}/{query_id}.jsonl`` (a run saved per query):
    the *meta* line (with *schema_version*), one line per step record and
    the *final* record (none when None).  Writes to a temporary file first,
    so an interrupted write never leaves a truncated file."""
    out_dir = uq_dir(run_dir, run)
    out_dir.mkdir(parents=True, exist_ok=True)
    header = {"record": "meta", "schema_version": schema_version, "query_id": query_id, "question": question, **meta}
    with atomic_open(out_dir / f"{query_id}.jsonl") as f:
        f.write(_dump(header) + "\n")
        for step in steps:
            f.write(_dump({"record": "step", "query_id": query_id, **step}) + "\n")
        if final is not None:
            f.write(_dump({"record": "final", "query_id": query_id, **final}) + "\n")


#: One lock per process for the appends to the runs' ``queries.jsonl``
#: (the uq stage's worker threads); the file lock keeps other jobs out.
_APPEND_LOCK = threading.Lock()


def append_uq_query(run_dir: Union[str, Path], run: str, query_id: str, question: str, schema_version: int,
                    meta: Dict[str, Any], steps: List[Dict[str, Any]], final: Optional[Dict[str, Any]]) -> None:
    """Append *query_id*'s line to ``{run_dir}/uq/{run}/queries.jsonl`` (a
    run saved in one file; the records as :func:`save_uq_file` takes them),
    flushed to disk before it returns: the query is done once it returns.
    Under a lock of the process and of the file; an unfinished last line
    left by a killed job is cut first, so the line starts on its own."""
    path = uq_queries_file(run_dir, run)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = _dump({"query_id": query_id, "schema_version": schema_version, "question": question,
                  "meta": meta, "steps": steps, "final": final}) + "\n"
    with _APPEND_LOCK, file_lock(path):
        drop_partial_line(path)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())


def _query_lines(path: Path, raw: bool = False) -> Tuple[Dict[str, Any], int, int]:
    """``({qid: its last line}, lines skipped, non-blank lines)`` of a
    ``queries.jsonl``, each line parsed (*raw*: its text, newline-ended): a
    line that does not parse (an unfinished last line) or names no query is
    skipped; a query's later line replaces its earlier one."""
    lines: Dict[str, Any] = {}
    skipped = total = 0
    if not path.exists():
        return lines, skipped, total
    with open(path, encoding="utf-8") as f:
        for text in f:
            if not text.strip():
                continue
            total += 1
            try:
                obj = json.loads(text)
                qid = obj.get("query_id")
            except (ValueError, AttributeError):
                qid = None
            if not isinstance(qid, str):
                skipped += 1
                continue
            lines.pop(qid, None)   # keeps the order of the last lines
            lines[qid] = (text if text.endswith("\n") else text + "\n") if raw else obj
    return lines, skipped, total


def compact_uq_queries(run_dir: Union[str, Path], run: str) -> None:
    """Rewrite ``{run_dir}/uq/{run}/queries.jsonl`` with one line per query
    (its last) and without lines that do not parse; nothing when it has
    neither.  Atomic, under the file's lock."""
    path = uq_queries_file(run_dir, run)
    if not path.exists():
        return
    with _APPEND_LOCK, file_lock(path):
        lines, skipped, total = _query_lines(path, raw=True)
        if total == len(lines):
            return
        with atomic_open(path) as f:
            f.writelines(lines.values())
    logger.info("%s: %s rewritten, %d line(s) dropped (%d unreadable)", run, QUERIES_FILE,
                total - len(lines), skipped)


#: Text fields no evaluation reads (dropped by ``load_uq_files``, which
#: keeps every query of a run in memory).
_TEXT_KEYS = ("agent_turn", "reply", "references", "trajectory", "perturbation")

UQFile = Tuple[Optional[Dict], List[Dict], Optional[Dict]]


def _light(record: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in record.items() if k not in _TEXT_KEYS}


def read_uq_file(path: Union[str, Path], light: bool = False) -> UQFile:
    """``(meta, steps, final)`` of a query's own uq file (``(None, [],
    None)`` when missing); *light* drops the text fields no evaluation
    reads."""
    path = Path(path)
    lines = read_jsonl(path) if path.exists() else []
    if light:
        lines = [_light(r) for r in lines]
    meta = next((r for r in lines if r.get("record") == "meta"), None)
    final = next((r for r in lines if r.get("record") == "final"), None)
    return meta, [r for r in lines if r.get("record") == "step"], final


def _query_records(line: Dict[str, Any], light: bool = False) -> UQFile:
    """``(meta, steps, final)`` of a ``queries.jsonl`` line, shaped as a
    query's own file gives them (:func:`read_uq_file`)."""
    qid = line.get("query_id")
    meta = {"record": "meta", "schema_version": line.get("schema_version"), "query_id": qid,
            "question": line.get("question"), **(line.get("meta") or {})}
    steps = [{"record": "step", "query_id": qid, **s} for s in line.get("steps") or []]
    final = line.get("final")
    final = None if final is None else {"record": "final", "query_id": qid, **final}
    if light:
        meta, steps, final = _light(meta), [_light(s) for s in steps], (None if final is None else _light(final))
    return meta, steps, final


def _read_run(run_dir: Union[str, Path], run: str, query_ids: Optional[Iterable[str]] = None,
              light: bool = False) -> Dict[str, UQFile]:
    """``{qid: (meta, steps, final)}`` of the run *run*, either layout: the
    queries of *query_ids* (None: every query saved)."""
    path = uq_queries_file(run_dir, run)
    wanted = None if query_ids is None else set(query_ids)
    out: Dict[str, UQFile] = {}
    if path.exists():
        lines, skipped, _ = _query_lines(path)
        if skipped:
            logger.warning("%s: %d unreadable line(s) of %s skipped (the uq stage runs them again)",
                           run, skipped, path)
        for qid, line in lines.items():
            if wanted is None or qid in wanted:
                out[qid] = _query_records(line, light)
        return out
    folder = uq_dir(run_dir, run)
    if not folder.is_dir():
        return out
    qids = sorted(p.stem for p in folder.glob("*.jsonl")) if wanted is None else sorted(wanted)
    for qid in qids:
        meta, steps, final = read_uq_file(folder / f"{qid}.jsonl", light=light)
        if meta is not None:
            out[qid] = (meta, steps, final)
    return out


def _schemas(run_dir: Union[str, Path], run: str) -> Dict[str, Any]:
    """``{qid: schema_version}`` of the run *run*'s saved queries, either
    layout (only the meta records are read; None: a file without one)."""
    path = uq_queries_file(run_dir, run)
    if path.exists():
        return {qid: line.get("schema_version") for qid, line in _query_lines(path)[0].items()}
    folder = uq_dir(run_dir, run)
    out: Dict[str, Any] = {}
    for path in sorted(folder.glob("*.jsonl")) if folder.is_dir() else []:
        try:
            with open(path) as f:
                out[path.stem] = json.loads(f.readline() or "{}").get("schema_version")
        except (OSError, ValueError, AttributeError):
            out[path.stem] = None
    return out


def load_uq_files(run_dir: Union[str, Path], run: str, query_ids: Iterable[str], schema_version: int,
                  min_schema: int) -> Dict[str, UQFile]:
    """``{qid: (meta, steps, final)}`` of the uq run *run* (light, see
    :func:`read_uq_file`; either layout), read once for every evaluation; a
    query without an output is left out.  An output of an older schema from
    *min_schema* on (the oldest whose fields the evaluation reads under
    their current names) is kept and counted in an info line; an older one
    (or one with no schema) is left out, with a warning."""
    out: Dict[str, UQFile] = {}
    old: Counter = Counter()
    too_old: Counter = Counter()
    for qid, (meta, steps, final) in _read_run(run_dir, run, query_ids, light=True).items():
        schema = meta.get("schema_version")
        if not isinstance(schema, int) or schema < min_schema:
            too_old[schema] += 1
            continue
        if schema != schema_version:
            old[schema] += 1
        out[qid] = (meta, steps, final)
    if too_old:
        logger.warning("%s: %d query output(s) older than schema %d (%s) left out of the evaluation;"
                       " run the uq stage again", run, sum(too_old.values()), min_schema, dict(too_old))
    if old:
        logger.info("%s: %d query output(s) of an older schema (%s), not %d: evaluated as they are",
                    run, sum(old.values()), dict(old), schema_version)
    return out


def uq_schemas(run_dir: Union[str, Path], run: str) -> Dict[Any, int]:
    """``{schema_version: queries}`` of the uq run *run*'s saved queries."""
    return dict(Counter(_schemas(run_dir, run).values()))


def uq_done_queries(run_dir: Union[str, Path], run: str, schema_version: int) -> Tuple[set, set]:
    """``(done, stale)`` query ids of the uq run *run*: done when saved
    with *schema_version*, stale when with another schema (the uq stage runs
    the query again; the evaluation scores it as it is until then)."""
    done, stale = set(), set()
    for qid, schema in _schemas(run_dir, run).items():
        (done if schema == schema_version else stale).add(qid)
    return done, stale

