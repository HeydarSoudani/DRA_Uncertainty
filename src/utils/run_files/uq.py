"""Files of the uq stage: ``uq/{run}/queries.jsonl``, and per query the
detail of a method that has one (``uq/{run}/queries/{qid}.jsonl``).

One folder per uncertainty quantification run of the generation (a *run*:
``{method}/{model}`` for a method that calls an LLM, e.g.
``p_true/qwen3.5_9b_vllm`` (the belief model adds its belief source,
``belief_model/qwen3.5_9b_vllm_gold``), or ``{method}`` for one that calls none, e.g.
``verbalized_confidence``; ``uncertainty_quantification.UQMethod.run_name``).
A method returns per query a ``meta`` record, zero or more ``step`` records
and a ``final`` record (``UQOutput``); :func:`save_uq_query` saves them in
two places:

* the summary, ``uq/{run}/queries.jsonl`` (:data:`QUERIES_FILE`, every
  method): one line per query, the index the uq stage resumes from and the
  evaluation reads::

      {"query_id": "q1", "meta": {...}, "step_scores": {"step": [1, 2], "u": [0.4, 0.2]},
       "final": {...}}

  ``meta`` is left out when empty; ``step_scores`` holds the method's step
  scores as columns (``UQMethod.step_scores``, keyed by its ``step_key``),
  only for a method with step scores; ``final`` is the final record
  without its detail fields (``UQMethod.detail_fields``), and without
  ``reply`` once the reply was parsed (``parsed`` true).  Lines are appended
  as queries end (under a lock); the last line of a query counts, and an
  unfinished last line left by a killed job is skipped
  (:func:`compact_uq_queries` rewrites the file without both).  A query is
  done once its line is saved.
* the detail, ``uq/{run}/queries/{qid}.jsonl`` (:data:`DETAIL_DIR`; only
  when the query has steps or detail fields): its step records (without the
  step scores the summary holds) as ``{"record": "step", ...}`` lines, then
  ``{"record": "final", ...}`` with the final's detail fields; and the
  readable view ``{qid}.md`` of a method that writes one (the belief model).
  Written before the summary line, atomically.

No line carries the question or the schema: the method's
``schema_version`` is one of its settings in ``run_config.json``
(``uq_methods``), and a run of another schema is run again from scratch.
:func:`read_uq_query` joins both places back into ``(meta, steps, final)``.
The fields of each method's records are described with the method
(``uncertainty_quantification/methods/<method>/method.py``); the scores the
evaluation reads from the final record are the method's ``scores``.
"""

import json
import logging
import math
import os
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple, Union

from utils.io import atomic_open, atomic_write_text, drop_partial_line, file_lock, read_jsonl

logger = logging.getLogger(__name__)

#: The root of the uq stage's folders: ``{run_dir}/uq/{run}/`` (:func:`uq_dir`).
UQ_DIR = "uq"
#: The summary of a run (``uq/{run}/queries.jsonl``).
QUERIES_FILE = "queries.jsonl"
#: The folder of the per-query detail files (``uq/{run}/queries/``).
DETAIL_DIR = "queries"


def uq_dir(run_dir: Union[str, Path], run: str) -> Path:
    """``{run_dir}/uq/{run}/``: the files of the uq run *run*
    (``{method}/{model}`` or ``{method}``)."""
    return Path(run_dir) / UQ_DIR / run


def uq_queries_file(run_dir: Union[str, Path], run: str) -> Path:
    """``{run_dir}/uq/{run}/queries.jsonl``: the run's summary."""
    return uq_dir(run_dir, run) / QUERIES_FILE


def uq_detail_file(run_dir: Union[str, Path], run: str, query_id: str, suffix: str = ".jsonl") -> Path:
    """``{run_dir}/uq/{run}/queries/{query_id}{suffix}``: a query's detail
    (``.jsonl``) or readable view (``.md``)."""
    return uq_dir(run_dir, run) / DETAIL_DIR / f"{query_id}{suffix}"


def uq_runs(run_dir: Union[str, Path]) -> List[str]:
    """The uq runs with a summary in the run directory, sorted: a method
    folder holding ``queries.jsonl`` is a run (``{method}``), else each of
    its sub-folders holding one is (``{method}/{model}``)."""
    root = Path(run_dir) / UQ_DIR
    if not root.is_dir():
        return []
    runs = []
    for method in sorted(p for p in root.iterdir() if p.is_dir()):
        if (method / QUERIES_FILE).exists():
            runs.append(method.name)
            continue
        runs += [f"{method.name}/{p.name}" for p in sorted(method.iterdir())
                 if p.is_dir() and (p / QUERIES_FILE).exists()]
    return runs


#: Decimals of a saved float, and of a :class:`Precise` one of magnitude at
#: least 1; significant digits of a smaller :class:`Precise` one.
DECIMALS = 4
PRECISE_DECIMALS = 6
PRECISE_DIGITS = 7


class Precise(float):
    """A float saved with more precision than :data:`DECIMALS` decimals
    (:func:`clean_record`): a value ranked against other queries' values,
    where 4 decimals make ties (e.g. RUPA's search confidences).  Saved to
    :data:`PRECISE_DECIMALS` decimals, or, below 1 in magnitude, to
    :data:`PRECISE_DIGITS` significant digits, so a small value keeps its
    order (SAUP-D's confidences are ~1e-6: 6 decimals tied 49 of 169
    queries at 0 and 1e-6, 2026-12-09)."""


def _precise(value: float) -> float:
    """*value* rounded as a :class:`Precise` one is saved."""
    if abs(value) < 1:
        return float(f"{value:.{PRECISE_DIGITS - 1}e}")
    return round(value, PRECISE_DECIMALS)


def clean_record(obj: Any) -> Any:
    """JSON-safe copy: numpy scalars to Python, non-finite floats to None,
    floats rounded to :data:`DECIMALS` decimals (a :class:`Precise` one as
    :func:`_precise`), tuples and sets to lists."""
    if isinstance(obj, Precise):
        value = float(obj)
        return _precise(value) if math.isfinite(value) else None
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


def step_score_columns(steps: Sequence[Dict[str, Any]], step_key: str,
                       fields: Sequence[str]) -> Tuple[Optional[Dict[str, List[Any]]], List[Dict[str, Any]]]:
    """``(columns, steps)``: the step scores *fields* of *steps* as columns
    (``{step_key: [...], field: [...]}``, a field only when a step has it;
    None when no step has any) and the steps without them (none when they
    hold nothing else than *step_key*: the columns are the whole steps)."""
    present = [f for f in fields if any(f in s for s in steps)]
    if not steps or not present:
        return None, list(steps)
    columns = {step_key: [s.get(step_key) for s in steps], **{f: [s.get(f) for s in steps] for f in present}}
    rest = [{k: v for k, v in s.items() if k not in present} for s in steps]
    return columns, [] if all(set(s) <= {step_key} for s in rest) else rest


#: One lock per process for the appends to the runs' ``queries.jsonl``
#: (the uq stage's worker threads); the file lock keeps other jobs out.
_APPEND_LOCK = threading.Lock()


def save_uq_query(run_dir: Union[str, Path], run: str, query_id: str, *, meta: Dict[str, Any],
                  steps: List[Dict[str, Any]], final: Optional[Dict[str, Any]], step_key: str = "step",
                  step_fields: Sequence[str] = (), detail_fields: Sequence[str] = (),
                  md: Optional[str] = None) -> None:
    """Save one query's output (module docstring): its detail file and
    readable view when it has steps, detail fields or *md*, then its
    summary line, flushed to disk before it returns (the query is done
    once it returns).  *step_key*, *step_fields* and *detail_fields*: the
    method's ``step_key``, ``step_scores`` and ``detail_fields``."""
    columns, steps = step_score_columns(steps, step_key, step_fields)
    summary = dict(final) if final is not None else None
    detail: Dict[str, Any] = {}
    if summary is not None:
        detail = {k: summary.pop(k) for k in detail_fields if k in summary}
        if summary.get("parsed") is True:
            summary.pop("reply", None)
    if md is not None:
        atomic_write_text(uq_detail_file(run_dir, run, query_id, ".md"), md)
    if steps or detail:
        with atomic_open(uq_detail_file(run_dir, run, query_id)) as f:
            for step in steps:
                f.write(_dump({"record": "step", **step}) + "\n")
            if detail:
                f.write(_dump({"record": "final", **detail}) + "\n")
    line: Dict[str, Any] = {"query_id": query_id}
    if meta:
        line["meta"] = meta
    if columns:
        line["step_scores"] = columns
    line["final"] = summary
    path = uq_queries_file(run_dir, run)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = _dump(line) + "\n"
    with _APPEND_LOCK, file_lock(path):
        drop_partial_line(path)
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)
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


class UQQuery(NamedTuple):
    """A query's summary line: ``meta`` (``{}`` when none), ``step_scores``
    (None when none) and ``final`` (None when none)."""
    meta: Dict[str, Any]
    step_scores: Optional[Dict[str, List[Any]]]
    final: Optional[Dict[str, Any]]


def load_uq_queries(run_dir: Union[str, Path], run: str,
                    query_ids: Optional[Iterable[str]] = None) -> Dict[str, UQQuery]:
    """``{qid: UQQuery}`` of the run *run*'s summary: the queries of
    *query_ids* (None: every query saved); a query without a line is left
    out."""
    wanted = None if query_ids is None else set(query_ids)
    path = uq_queries_file(run_dir, run)
    lines, skipped, _ = _query_lines(path)
    if skipped:
        logger.warning("%s: %d unreadable line(s) of %s skipped (the uq stage runs them again)",
                       run, skipped, path)
    return {qid: UQQuery(line.get("meta") or {}, line.get("step_scores"), line.get("final"))
            for qid, line in lines.items() if wanted is None or qid in wanted}


def drop_uq_queries(run_dir: Union[str, Path], run: str, query_ids: Iterable[str]) -> int:
    """Remove the queries *query_ids* from the run *run* (their summary
    lines and detail files), so the uq stage runs them again.  Atomic,
    under the summary's lock.  Returns the queries removed."""
    drop = set(query_ids)
    path = uq_queries_file(run_dir, run)
    if not drop or not path.exists():
        return 0
    with _APPEND_LOCK, file_lock(path):
        lines, _, _ = _query_lines(path, raw=True)
        gone = drop & set(lines)
        with atomic_open(path) as f:
            f.writelines(text for qid, text in lines.items() if qid not in drop)
    for qid in drop:
        for suffix in (".jsonl", ".md"):
            uq_detail_file(run_dir, run, qid, suffix).unlink(missing_ok=True)
    return len(gone)


def uq_done_queries(run_dir: Union[str, Path], run: str) -> set:
    """The query ids saved in the run *run*'s summary."""
    return set(_query_lines(uq_queries_file(run_dir, run))[0])


def read_uq_detail(run_dir: Union[str, Path], run: str, query_id: str,
                   step_scores: Optional[Dict[str, List[Any]]] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """``(steps, detail)`` of a query's detail file (``([], {})`` when it
    has none): its step records, each with its scores of *step_scores* (the
    query's summary columns) put back, and the final's detail fields."""
    path = uq_detail_file(run_dir, run, query_id)
    records = read_jsonl(path) if path.exists() else []
    steps = [{k: v for k, v in r.items() if k != "record"} for r in records if r.get("record") == "step"]
    detail = next(({k: v for k, v in r.items() if k != "record"} for r in records if r.get("record") == "final"), {})
    if step_scores:
        n = len(next(iter(step_scores.values())))
        if not steps:
            steps = [{} for _ in range(n)]
        if len(steps) != n:
            raise ValueError(f"{path}: {len(steps)} step records, {n} step scores in {QUERIES_FILE}")
        steps = [{**s, **{k: col[i] for k, col in step_scores.items()}} for i, s in enumerate(steps)]
    return steps, detail


def load_uq_details(run_dir: Union[str, Path], run: str,
                    queries: Dict[str, UQQuery]) -> Dict[str, Tuple[List[Dict[str, Any]], Dict[str, Any]]]:
    """``{qid: (steps, detail)}`` of *queries* (:func:`load_uq_queries`),
    read from their detail files: the steps with their step scores and the
    final's detail fields (:func:`read_uq_detail`)."""
    return {qid: read_uq_detail(run_dir, run, qid, q.step_scores) for qid, q in queries.items()}


def read_uq_query(run_dir: Union[str, Path], run: str, query_id: str,
                  query: UQQuery) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """``(meta, steps, final)`` of one query, both places joined: *query*
    (its summary line, :func:`load_uq_queries`), its steps with their
    scores and its final with its detail fields."""
    steps, detail = read_uq_detail(run_dir, run, query_id, query.step_scores)
    final = None if query.final is None else {**query.final, **detail}
    return query.meta, steps, final
