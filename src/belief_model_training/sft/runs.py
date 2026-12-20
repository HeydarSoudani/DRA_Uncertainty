"""The SFT runs: the one of a call, its lock and the runs' summary.

A run is one (learning rate, seed, epochs) of ``sft.learning_rate``,
``sft.seed`` and ``sft.num_epochs`` (the flags --lr, --seed, --epochs),
named ``lr{lr}_s{seed}_ep{epochs}`` (``lr0.0001_s0_ep5``), in
``{student}/sft/runs/{name}/``.  A run on a share of the queries
(``sft.query_fraction`` below 1, the flag --fraction) is another run, named
with the share in percent (``lr0.0001_s0_ep2_q25``); its queries are those
of ``select_queries``.  A run with early stopping (``sft.early_stopping_patience``,
the flag --patience) is another run too, named with the patience
(``lr0.0001_s0_ep5_p1``): a done run keeps no checkpoint to go on from.  Its ``config.json`` holds the settings
that make its model (the fingerprint: the student, the teacher's prepared
samples, the hyperparameters, how the epoch merged is chosen; not how the
samples share a forward pass, which changes no loss, nor the GPU share of
the validation engine); a run made with another fingerprint is not
resumed or reused: the stage stops and names the folder to remove.

A run is claimed with an exclusive lock file (``.lock``: the SLURM job, the
host and the process), so two jobs never train the same run; a lock whose
job is no longer in the queue, or whose process is gone (same host), is
stale and taken over.  A run is done when its ``metrics.json`` says so (its
``final/`` and ``adapter/``, the best epoch, and its ``last/``, the last epoch, written).  A run that fails is marked ``failed``
with its error; the next call with the same settings trains it again (from
its last epoch).
"""

import hashlib
import json
import os
import shutil
import socket
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from data_component.layout import TRAINING_SPLITS
from utils.io import read_jsonl
from utils.models import TRAINED_FINAL_DIR, sft_last_served_name

from ..shared.config import RunPaths, TrainingConfig

LOCK_FILE, METRICS_FILE, RUN_CONFIG_FILE = ".lock", "metrics.json", "config.json"
RUNS_FILE, SAMPLES_FILE = "runs.json", "samples.json"
#: A run's folders: the latest epoch's checkpoint, the best epoch's adapter, the merged model's adapter
#: (the merged model: ``RunPaths.sft_run_final``).
CHECKPOINTS, BEST_ADAPTER, ADAPTER = "checkpoints", "best_adapter", "adapter"
DONE, RUNNING, FAILED = "done", "running", "failed"
#: The sft settings that do not change the model (how samples share a forward pass, the logs).
_NOT_IN_FINGERPRINT = {"packing", "max_tokens_per_micro_batch", "gradient_checkpointing", "logging_steps",
                       "val_vllm_gpu_memory_utilization"}
#: A lock file younger than this with no owner written yet is being written (not stale).
_FRESH_LOCK_S = 60


@dataclass(frozen=True)
class RunSpec:
    learning_rate: float
    seed: int
    num_epochs: int
    query_fraction: float = 1.0
    patience: Optional[int] = None

    @property
    def name(self) -> str:
        share = f"_q{100 * self.query_fraction:g}" if self.query_fraction < 1 else ""
        patience = f"_p{self.patience}" if self.patience is not None else ""
        return f"lr{self.learning_rate:g}_s{self.seed}_ep{self.num_epochs}{share}{patience}"


def run_spec(cfg: TrainingConfig) -> RunSpec:
    """The run of this call (``sft.learning_rate``, ``sft.seed``, ``sft.num_epochs``, ``sft.query_fraction``,
    ``sft.early_stopping_patience``)."""
    sc = cfg.sft
    return RunSpec(sc.learning_rate, sc.seed, sc.num_epochs, sc.query_fraction, sc.early_stopping_patience)


def select_queries(rows: List[Dict[str, Any]], fraction: float, seed: int) -> Dict[str, List[str]]:
    """The queries of sample *rows* a run on share *fraction* uses, per dataset.

    A query is a (dataset, qid): all its samples (every task, step and
    agent) are used or none.  Each dataset keeps the same share of its
    queries (rounded, at least one), the first ones in a fixed order (a hash
    of *seed*, ``shared.seed``, the dataset and the qid): the queries of a smaller share
    are among those of a larger one, and they do not depend on the run's
    learning rate or seed."""
    qids: Dict[str, set] = {}
    for row in rows:
        qids.setdefault(row["dataset"], set()).add(row["qid"])
    picked = {}
    for dataset, ids in sorted(qids.items()):
        ranked = sorted(ids, key=lambda q: (hashlib.sha256(f"{seed}:{dataset}:{q}".encode()).hexdigest(), q))
        picked[dataset] = ranked if fraction >= 1 else ranked[:max(1, int(fraction * len(ranked) + 0.5))]
    return picked


def _file_digest(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def data_digests(paths: RunPaths) -> Dict[str, Optional[str]]:
    """The sha256 of the prepared SFT sample files (train, val), read once per stage."""
    return {split: _file_digest(paths.sft_samples(split)) for split in TRAINING_SPLITS}


def queries_digest(paths: RunPaths, fraction: float, seed: int) -> Dict[str, Optional[str]]:
    """The sha256 of the queries a run on share *fraction* uses (``select_queries``), per sample file."""
    digests = {}
    for split in TRAINING_SPLITS:
        path = paths.sft_samples(split)
        picked = select_queries(read_jsonl(path), fraction, seed) if path.exists() else None
        digests[split] = picked and hashlib.sha256(json.dumps(picked, sort_keys=True).encode()).hexdigest()
    return digests


def fingerprint(cfg: TrainingConfig, paths: RunPaths, digests: Dict[str, Optional[str]]) -> Dict[str, Any]:
    """What makes the run's model (see the module docstring).  ``sft.query_fraction``
    and the queries it picks (``queries_sha256``: they also depend on ``shared.seed``) only below 1,
    ``sft.early_stopping_patience`` only when set (a run without them keeps the fingerprint it had
    before the settings).  With validation chains (``sft.val_max_episodes`` not 0) also their
    episodes (``val_episodes_sha256``) and reply cap (``rl.max_reply_tokens``)."""
    sft = {k: v for k, v in cfg.to_dict()["sft"].items() if k not in _NOT_IN_FINGERPRINT}
    fp = {
        "student": cfg.shared.belief_student,
        "teacher": cfg.teacher,
        "max_seq_len": cfg.shared.max_seq_len,
        "samples_sha256": digests,
        "sft": sft,
    }
    if sft.get("early_stopping_patience") is None:
        sft.pop("early_stopping_patience", None)
    if sft["query_fraction"] >= 1:
        del sft["query_fraction"]
    else:
        fp["queries_sha256"] = queries_digest(paths, sft["query_fraction"], cfg.shared.seed)
    if sft["val_max_episodes"] != 0:
        fp["val_episodes_sha256"] = _file_digest(paths.rl_episodes(TRAINING_SPLITS[1]))
        fp["val_max_reply_tokens"] = cfg.rl.max_reply_tokens
    return fp


def read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def write_json(path: Path, data: Any) -> None:
    """*data* to *path* atomically (a reader never sees half a file)."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def run_status(run_dir: Path) -> Optional[str]:
    metrics = read_json(run_dir / METRICS_FILE)
    return metrics.get("status") if metrics else None


def check_fingerprint(run_dir: Path, expected: Dict[str, Any]) -> None:
    """Stops when *run_dir* holds a run made with other settings or data."""
    saved = read_json(run_dir / RUN_CONFIG_FILE)
    if saved is None or saved.get("fingerprint") == expected:
        return
    old = saved.get("fingerprint") or {}
    changed = sorted(k for k in set(old) | set(expected) if old.get(k) != expected.get(k))
    if "sft" in changed:
        o, n = old.get("sft") or {}, expected["sft"]
        changed = [c for c in changed if c != "sft"] + sorted(f"sft.{k}" for k in set(o) | set(n) if o.get(k) != n.get(k))
    raise SystemExit(f"[stage sft] {run_dir} was trained with other settings or samples ({', '.join(changed)}): "
                     "remove that folder to train it again")


# ── Locks ───────────────────────────────────────────────────────────────────

def _owner() -> Dict[str, Any]:
    return {"job": os.environ.get("SLURM_JOB_ID"), "host": socket.gethostname(), "pid": os.getpid(),
            "since": datetime.now().isoformat(timespec="seconds")}


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _job_in_queue(job: str) -> Optional[bool]:
    """Whether SLURM job *job* is pending or running (None: squeue not available)."""
    try:
        out = subprocess.run(["squeue", "-h", "-j", job, "-o", "%T"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return False  # an unknown (finished) job id
    return bool(out.stdout.strip())


def _stale(lock: Path) -> bool:
    owner = read_json(lock)
    if not owner:
        try:
            return time.time() - lock.stat().st_mtime > _FRESH_LOCK_S
        except FileNotFoundError:
            return True
    # The job first: on a node a later job reuses, the old process id may be another process's.
    if owner.get("job") and _job_in_queue(str(owner["job"])) is False:
        return True
    if owner.get("host") == socket.gethostname():
        return not _pid_alive(int(owner["pid"]))
    return False


def claim(run_dir: Path) -> bool:
    """Takes *run_dir* for this process (False: another live job or process has it)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = run_dir / LOCK_FILE
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            if not _stale(lock):
                return False
            print(f"[stage sft] {run_dir.name}: stale lock {read_json(lock)} taken over", flush=True)
            lock.unlink(missing_ok=True)
            continue
        with os.fdopen(fd, "w") as f:
            json.dump(_owner(), f)
        return True
    return False


def release(run_dir: Path) -> None:
    lock = run_dir / LOCK_FILE
    owner = read_json(lock)
    if owner and owner.get("pid") == os.getpid() and owner.get("host") == socket.gethostname():
        lock.unlink(missing_ok=True)


def mark_failed(run_dir: Path, error: str) -> None:
    """Marks the run in *run_dir* failed (its metrics kept)."""
    metrics = read_json(run_dir / METRICS_FILE) or {}
    metrics.update({"status": FAILED, "error": error,
                    "failed_at": datetime.now().isoformat(timespec="seconds")})
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / METRICS_FILE, metrics)


def remove_leftovers(run_dir: Path) -> None:
    """The checkpoints and best adapter of a done run (a job may stop between
    marking it done and removing them)."""
    for name in (CHECKPOINTS, BEST_ADAPTER):
        shutil.rmtree(run_dir / name, ignore_errors=True)


# ── Summary ────────────────────────────────────────────────────────────────

def run_rows(paths: RunPaths) -> List[Dict[str, Any]]:
    """One row per run folder of the student: its settings, status, best and last validation."""
    rows = []
    runs = paths.sft_runs_dir
    for run_dir in sorted(p for p in runs.glob("*") if p.is_dir()) if runs.exists() else []:
        m = read_json(run_dir / METRICS_FILE) or {}
        best = next((e for e in m.get("epochs", []) if e["epoch"] == m.get("best_epoch")), {})
        last = m.get("epochs", [])[-1] if m.get("epochs") else {}
        lock = read_json(run_dir / LOCK_FILE) if (run_dir / LOCK_FILE).exists() else None
        rows.append({
            "run": run_dir.name, "learning_rate": m.get("learning_rate"), "seed": m.get("seed"),
            "num_epochs": m.get("num_epochs"), "patience": m.get("early_stopping_patience"),
            "stopped_early_after_epoch": m.get("stopped_early_after_epoch"),
            "status": m.get("status") or ("claimed" if lock else "not started"),
            "epochs_done": len(m.get("epochs", [])), "best_epoch": m.get("best_epoch"),
            # Runs before the validation chains were chosen by val_mean_loss.
            "select_metric": m.get("select_metric", "val_mean_loss"),
            "best_select_value": _selection(best, m.get("select_metric", "val_mean_loss")),
            "last_select_value": _selection(last, m.get("select_metric", "val_mean_loss")),
            "best_val_auroc": (best.get("rollout") or {}).get("auroc"),
            "best_val_mean_loss": best.get("val_mean_loss"), "val_loss": best.get("val_loss"),
            "last_val_mean_loss": last.get("val_mean_loss"), "last_val_loss": last.get("val_loss"),
            "wall_time_s": m.get("wall_time_s"), "served_as": None, "last_served_as": None, "error": m.get("error"),
            "worker": lock and {k: lock.get(k) for k in ("job", "host")},
        })
    return rows


def _selection(entry: Dict[str, Any], metric: str) -> Optional[float]:
    if metric == "val_mean_loss":
        return entry.get("val_mean_loss")
    return (entry.get("rollout") or {}).get(metric)


def format_rows(rows: List[Dict[str, Any]]) -> str:
    def num(x):
        return f"{x:.4f}" if x is not None else "-"

    lines = [f"  {'run':<24} {'status':<12} {'epochs':>6} {'best':>4} {'selected by':<14} {'best':>7} "
             f"{'last':>7} {'val mean loss':>13}  hours"]
    for r in rows:
        hours = f"{r['wall_time_s'] / 3600:.2f}" if r["wall_time_s"] else "-"
        lines.append(f"  {r['run']:<24} {r['status']:<12} {r['epochs_done']:>6} {r['best_epoch'] or '-':>4} "
                     f"{r['select_metric']:<14} {num(r['best_select_value']):>7} {num(r['last_select_value']):>7} "
                     f"{num(r['best_val_mean_loss']):>13}  {hours}")
    return "\n".join(lines)


def write_summary(cfg: TrainingConfig, paths: RunPaths) -> List[Dict[str, Any]]:
    """``{student}/sft/runs.json``: every run of the student."""
    rows = run_rows(paths)
    student = cfg.shared.belief_student
    for r in rows:
        if r["status"] == DONE:
            r["served_as"] = f"{student}_sft_{r['run']}"
            if (paths.sft_run_last(r["run"]) / TRAINED_FINAL_DIR / "config.json").exists():  # runs before it was kept: none
                r["last_served_as"] = sft_last_served_name(student, r["run"])
    paths.sft_dir.mkdir(parents=True, exist_ok=True)
    write_json(paths.sft_dir / RUNS_FILE, {"student": student, "teacher": cfg.teacher, "runs": rows})
    return rows
