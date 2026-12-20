"""The per-item logs of a training run, in its ``train_log/`` folder, for
plots and analysis after the run (the run's summary files stay at its top).

* stage sft (``{student}/sft/runs/{name}/train_log/``): ``steps.jsonl``,
  one row per logged optimizer step; ``val_scores.jsonl``, one row per val
  score sample and epoch (the student's distribution over the words of the
  scale where the teacher's reply writes its word; ``sft.score_check``);
  ``val_chains.jsonl``, one row per validation chain and epoch, and
  ``val_chain_samples.jsonl``, the replies of a few fixed validation chains
  at every epoch (``shared.validation``);
* stage rl (the RL run's folder, ``train_log/``): ``chains.jsonl``, one row
  per training chain; ``validation_rows.jsonl``, one row per val chain and
  validation; ``validation_samples.jsonl``, the replies of a few fixed val
  chains at every validation (``rl.chain_log``; the validation's rows:
  ``shared.validation``, as stage sft's).

Every row carries its step, epoch or iteration: a resumed run drops the
rows after its checkpoint (``drop_rows_after``) and writes them again.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable

TRAIN_LOG = "train_log"
SFT_STEPS, SFT_VAL_SCORES = "steps.jsonl", "val_scores.jsonl"
SFT_VAL_CHAINS, SFT_VAL_CHAIN_SAMPLES = "val_chains.jsonl", "val_chain_samples.jsonl"
#: The files of stage sft cut by epoch when a run resumes.
SFT_EPOCH_FILES = (SFT_VAL_SCORES, SFT_VAL_CHAINS, SFT_VAL_CHAIN_SAMPLES)
RL_CHAINS, RL_VAL_ROWS, RL_VAL_SAMPLES = "chains.jsonl", "validation_rows.jsonl", "validation_samples.jsonl"
#: The files of stage rl (a resumed run cuts them all by iteration).
RL_FILES = (RL_CHAINS, RL_VAL_ROWS, RL_VAL_SAMPLES)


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
