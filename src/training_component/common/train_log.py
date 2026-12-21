"""The jsonl logs of a training run, in its ``train_log/`` folder, for plots
and analysis after the run (the run's summary files stay at its top).

Every row carries its step, epoch or iteration: a resumed run drops the rows
after its checkpoint (:func:`drop_rows_after`) and writes them again.  The
files of each training are named by its own package
(``training_component.belief_model.shared.train_log``, ``training_component.dra_model.shared.train_log``).
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable

TRAIN_LOG = "train_log"


def log_path(run_dir: Path, name: str) -> Path:
    return run_dir / TRAIN_LOG / name


def append_rows(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    """Appends *rows* to the jsonl *path* (its folder made)."""
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def drop_rows_after(path: Path, key: str, last: float) -> None:
    """Keeps the rows of the jsonl *path* whose *key* is at most *last* (a resumed run)."""
    if not path.exists():
        return
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept = [line for line in lines if json.loads(line)[key] <= last]
    if len(kept) != len(lines):
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
        os.replace(tmp, path)
