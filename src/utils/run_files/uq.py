"""Per-query files of the uq stage: ``uq/{run}/{query_id}.jsonl``.

One folder per uncertainty quantification run of the generation (a *run*:
``{method}/{model}`` for a method that calls an LLM, e.g.
``belief_model/qwen3.5_9b``, or ``{method}`` for one that calls none, e.g.
``verbalized_confidence``; ``uncertainty_quantification.UQMethod.run_name``).  Every
method writes the same three kinds of line, so one reader serves them all:

    line 1  {"record": "meta", "schema_version": <the method's>, "query_id": "q1",
             "question": "...", ...the method's meta,
             "tokens": {"input_tokens": .., "output_tokens": .., "total_tokens": .., "num_calls": ..}}
                                                            (a method calling an LLM)
    ...     {"record": "step", "query_id": "q1", ...}       zero or more, the method's steps
    last    {"record": "final", "query_id": "q1", ...}      the method's final scores

The fields of each method's lines are described with the method
(``uncertainty_quantification/methods/<method>/method.py``); the scores the
evaluation reads from the final line are the method's ``scores``.  A query
whose ``.jsonl`` exists with the method's current schema is done (the file
is written last and atomically, :func:`save_uq_file`); a file of another
schema is stale and run again.  A method may also write a readable view,
``uq/{run}/{query_id}.md``.  The run's settings are in ``run_config.json``
(``uq_methods``), the correctness labels in the evaluation's files
(``eval/generation/``).
"""

import json
import logging
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from utils.io import atomic_open, read_jsonl

logger = logging.getLogger(__name__)

#: The root of the uq stage's folders: ``{run_dir}/uq/{run}/`` (:func:`uq_dir`).
UQ_DIR = "uq"


def uq_dir(run_dir: Union[str, Path], run: str) -> Path:
    """``{run_dir}/uq/{run}/``: the files of the uq run *run*
    (``{method}/{model}`` or ``{method}``)."""
    return Path(run_dir) / UQ_DIR / run


def uq_runs(run_dir: Union[str, Path]) -> List[str]:
    """The uq runs with a folder in the run directory, sorted: a method
    folder holding query files is a run (``{method}``), else each of its
    sub-folders is one (``{method}/{model}``)."""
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
    """Write ``{run_dir}/uq/{run}/{query_id}.jsonl``: the *meta* line (with
    *schema_version*), one line per step record and the *final* record (none
    when None).  Writes to a temporary file first, so an interrupted write
    never leaves a truncated file."""
    out_dir = uq_dir(run_dir, run)
    out_dir.mkdir(parents=True, exist_ok=True)
    header = {"record": "meta", "schema_version": schema_version, "query_id": query_id, "question": question, **meta}
    with atomic_open(out_dir / f"{query_id}.jsonl") as f:
        f.write(_dump(header) + "\n")
        for step in steps:
            f.write(_dump({"record": "step", "query_id": query_id, **step}) + "\n")
        if final is not None:
            f.write(_dump({"record": "final", "query_id": query_id, **final}) + "\n")


#: Text fields no evaluation reads (dropped by ``load_uq_files``, which
#: keeps every query of a run in memory).
_TEXT_KEYS = ("agent_turn", "reply", "references", "trajectory", "perturbation")

UQFile = Tuple[Optional[Dict], List[Dict], Optional[Dict]]


def read_uq_file(path: Union[str, Path], light: bool = False) -> UQFile:
    """``(meta, steps, final)`` of a uq file (``(None, [], None)`` when
    missing); *light* drops the text fields no evaluation reads."""
    path = Path(path)
    lines = read_jsonl(path) if path.exists() else []
    if light:
        lines = [{k: v for k, v in r.items() if k not in _TEXT_KEYS} for r in lines]
    meta = next((r for r in lines if r.get("record") == "meta"), None)
    final = next((r for r in lines if r.get("record") == "final"), None)
    return meta, [r for r in lines if r.get("record") == "step"], final


def load_uq_files(run_dir: Union[str, Path], run: str, query_ids: Iterable[str], schema_version: int,
                  min_schema: int) -> Dict[str, UQFile]:
    """``{qid: (meta, steps, final)}`` of the uq run *run*'s files (light,
    see :func:`read_uq_file`), read once for every evaluation; a query
    without one is left out.  A file of an older schema from *min_schema*
    on (the oldest whose fields the evaluation reads under their current
    names) is kept and counted in an info line; an older one (or one with
    no schema) is left out, with a warning."""
    out: Dict[str, UQFile] = {}
    old: Counter = Counter()
    too_old: Counter = Counter()
    folder = uq_dir(run_dir, run)
    for qid in query_ids:
        meta, steps, final = read_uq_file(folder / f"{qid}.jsonl", light=True)
        if meta is None:
            continue
        schema = meta.get("schema_version")
        if not isinstance(schema, int) or schema < min_schema:
            too_old[schema] += 1
            continue
        if schema != schema_version:
            old[schema] += 1
        out[qid] = (meta, steps, final)
    if too_old:
        logger.warning("%s: %d file(s) older than schema %d (%s) left out of the evaluation;"
                       " run the uq stage again", run, sum(too_old.values()), min_schema, dict(too_old))
    if old:
        logger.info("%s: %d file(s) of an older schema (%s), not %d: evaluated as they are",
                    run, sum(old.values()), dict(old), schema_version)
    return out


def uq_schemas(run_dir: Union[str, Path], run: str) -> Dict[Any, int]:
    """``{schema_version: files}`` of the uq run *run*'s files (their meta lines)."""
    counts: Counter = Counter()
    folder = uq_dir(run_dir, run)
    for path in sorted(folder.glob("*.jsonl")) if folder.is_dir() else []:
        try:
            with open(path) as f:
                counts[json.loads(f.readline()).get("schema_version")] += 1
        except (OSError, ValueError, AttributeError):
            counts[None] += 1
    return dict(counts)


def uq_done_queries(run_dir: Union[str, Path], run: str, schema_version: int) -> Tuple[set, set]:
    """``(done, stale)`` query ids of the uq run *run*: done when its file
    has a meta line of *schema_version*, stale when of another schema (the
    uq stage runs the query again; the evaluation scores it as it is until
    then)."""
    folder = uq_dir(run_dir, run)
    if not folder.is_dir():
        return set(), set()
    done, stale = set(), set()
    for path in folder.glob("*.jsonl"):
        try:
            with open(path) as f:
                meta = json.loads(f.readline() or "{}")
        except (OSError, ValueError):
            meta = {}
        (done if meta.get("schema_version") == schema_version else stale).add(path.stem)
    return done, stale
