"""The files of one training run that do not depend on what is trained: its
lock (one job per run folder), its status and the names of its folders.

A run folder holds ``config.json`` (its settings and fingerprint),
``metrics.json`` (its status and per-epoch or per-iteration metrics),
``checkpoints/`` (the latest state, to resume), ``best_adapter/`` (the LoRA
of the best epoch), ``adapter/`` and ``final/`` (the merged model's LoRA and
the merged model: what dra_inference serves).
"""

import json
import os
import socket
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

LOCK_FILE, METRICS_FILE, RUN_CONFIG_FILE = ".lock", "metrics.json", "config.json"
#: A run's folders: the latest epoch's checkpoint, the best epoch's adapter, the merged model's adapter.
CHECKPOINTS, BEST_ADAPTER, ADAPTER = "checkpoints", "best_adapter", "adapter"
DONE, RUNNING, FAILED = "done", "running", "failed"
#: A lock file younger than this with no owner written yet is being written (not stale).
_FRESH_LOCK_S = 60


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
