"""The SFT sweep: its runs, who trains which, and the selected one.

A run is one (learning rate, seed) of ``sft.learning_rates`` x
``sft.seeds``, named ``lr{lr}_s{seed}`` (``lr2e-05_s0``, ``lr0.0001_s1``), in
``{student}/sft/runs/{name}/``.  Its ``config.json`` holds the settings
that make its model (the fingerprint: the student, the teacher's filter
files, the hyperparameters; not how the samples share a forward pass,
which changes no loss); a run made with another fingerprint is not
resumed or reused: the stage stops and names the folder to remove.

Workers (one per GPU, from one job or several) take the runs in grid
order: a run is claimed with an exclusive lock file (``.lock``: the SLURM
job, the host and the process); a lock whose job is no longer in the queue,
or whose process is gone (same host), is stale and taken over.  A run is
done when its ``metrics.json`` says so (its ``final/`` and ``adapter/``
written).  A run that fails is marked ``failed`` with its error: the
workers of the same stage attempt (the SLURM job, or the process without
one) skip it, a later attempt trains it again (from its last epoch).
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

from ..shared.config import RunPaths, TrainingConfig

LOCK_FILE, METRICS_FILE, RUN_CONFIG_FILE = ".lock", "metrics.json", "config.json"
#: A running run's latest state (phase, step, smoothed loss, ETA), rewritten at every logged step: the sweep table.
PROGRESS_FILE = "progress.json"
SWEEP_FILE, SAMPLES_FILE = "sweep.json", "samples.json"
#: A run's folders: the latest epoch's checkpoint, the best epoch's adapter, the merged model's adapter
#: (the merged model: ``RunPaths.sft_run_final``).
CHECKPOINTS, BEST_ADAPTER, ADAPTER = "checkpoints", "best_adapter", "adapter"
DONE, RUNNING, FAILED = "done", "running", "failed"
#: The sft settings that do not change the model (how samples share a forward pass, the logs, the grid itself).
_NOT_IN_FINGERPRINT = {"learning_rates", "seeds", "packing", "max_tokens_per_micro_batch",
                       "gradient_checkpointing", "logging_steps"}
#: A lock file younger than this with no owner written yet is being written (not stale).
_FRESH_LOCK_S = 60


@dataclass(frozen=True)
class RunSpec:
    learning_rate: float
    seed: int

    @property
    def name(self) -> str:
        return f"lr{self.learning_rate:g}_s{self.seed}"


def sweep_grid(cfg: TrainingConfig) -> List[RunSpec]:
    """The runs of the sweep, learning rate first."""
    return [RunSpec(lr, seed) for lr in cfg.sft.learning_rates for seed in cfg.sft.seeds]


def _file_digest(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def data_digests(paths: RunPaths) -> Dict[str, Optional[str]]:
    """The sha256 of the filter's SFT sample files (sft, val), read once per stage."""
    return {split: _file_digest(paths.sft_samples(split)) for split in ("sft", "val")}


def fingerprint(cfg: TrainingConfig, spec: RunSpec, digests: Dict[str, Optional[str]]) -> Dict[str, Any]:
    """What makes *spec*'s model (see the module docstring)."""
    sft = {k: v for k, v in cfg.to_dict()["sft"].items() if k not in _NOT_IN_FINGERPRINT}
    return {
        "student": cfg.shared.belief_student,
        "teacher": cfg.teacher,
        "max_seq_len": cfg.shared.max_seq_len,
        "samples_sha256": digests,
        "sft": {**sft, "learning_rate": spec.learning_rate, "seed": spec.seed},
    }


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
    """Takes *run_dir* for this process (False: another live worker has it)."""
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


def stage_attempt() -> str:
    """This stage attempt: the SLURM job, or the host and process without one
    (the workers inherit it from the stage's process)."""
    job = os.environ.get("SLURM_JOB_ID")
    return f"job {job}" if job else f"{socket.gethostname()} pid {os.getpid()}"


def _skipped(run_dir: Path, attempt: str) -> bool:
    """Done, or failed in this stage attempt."""
    metrics = read_json(run_dir / METRICS_FILE) or {}
    return metrics.get("status") == DONE or (metrics.get("status") == FAILED and metrics.get("attempt") == attempt)


def next_run(paths: RunPaths, specs: List[RunSpec], attempt: str) -> Optional[RunSpec]:
    """The first run of *specs* not done, not failed in *attempt* and not held by a live worker, claimed."""
    for spec in specs:
        run_dir = paths.sft_run_dir(spec.name)
        if _skipped(run_dir, attempt):
            continue
        if claim(run_dir):
            if _skipped(run_dir, attempt):  # finished (or failed) between the check and the claim
                release(run_dir)
                continue
            return spec
    return None


def mark_failed(run_dir: Path, attempt: str, error: str) -> None:
    """Marks the run in *run_dir* failed in *attempt* (its metrics kept)."""
    metrics = read_json(run_dir / METRICS_FILE) or {}
    metrics.update({"status": FAILED, "attempt": attempt, "error": error,
                    "failed_at": datetime.now().isoformat(timespec="seconds")})
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / METRICS_FILE, metrics)


def remove_leftovers(run_dir: Path) -> None:
    """The checkpoints and best adapter of a done run (a job may stop between
    marking it done and removing them)."""
    for name in (CHECKPOINTS, BEST_ADAPTER):
        shutil.rmtree(run_dir / name, ignore_errors=True)


# ── Summary and selection ──────────────────────────────────────────────────

def sweep_rows(paths: RunPaths, specs: List[RunSpec]) -> List[Dict[str, Any]]:
    """One row per run: its settings, status and best validation."""
    rows = []
    for spec in specs:
        run_dir = paths.sft_run_dir(spec.name)
        m = read_json(run_dir / METRICS_FILE) or {}
        best = next((e for e in m.get("epochs", []) if e["epoch"] == m.get("best_epoch")), {})
        lock = read_json(run_dir / LOCK_FILE) if (run_dir / LOCK_FILE).exists() else None
        rows.append({
            "run": spec.name, "learning_rate": spec.learning_rate, "seed": spec.seed,
            "status": m.get("status") or ("claimed" if lock else "not started"),
            "epochs_done": len(m.get("epochs", [])), "best_epoch": m.get("best_epoch"),
            "best_val_mean_loss": best.get("val_mean_loss"), "val_loss": best.get("val_loss"),
            "wall_time_s": m.get("wall_time_s"), "served_as": None, "error": m.get("error"),
            "worker": lock and {k: lock.get(k) for k in ("job", "host")},
        })
    return rows


def format_rows(rows: List[Dict[str, Any]]) -> str:
    lines = [f"  {'run':<14} {'status':<12} {'epochs':>6} {'best':>4} {'val mean loss':>13}  hours"]
    for r in rows:
        loss = f"{r['best_val_mean_loss']:.4f}" if r["best_val_mean_loss"] is not None else "-"
        hours = f"{r['wall_time_s'] / 3600:.2f}" if r["wall_time_s"] else "-"
        lines.append(f"  {r['run']:<14} {r['status']:<12} {r['epochs_done']:>6} {r['best_epoch'] or '-':>4} "
                     f"{loss:>13}  {hours}")
    return "\n".join(lines)


def progress_table(paths: RunPaths, specs: List[RunSpec]) -> str:
    """The sweep's progress, one line per run: its status (a running run: its
    phase; ``stopped``: running with no worker), where it runs, epoch, step and
    share, smoothed train loss, best validation, this job's elapsed time and
    ETA, and how long ago its ``progress.json`` was written."""
    from tqdm import tqdm

    now = time.time()
    lines = [f"  {'run':<14} {'status':<11} {'gpu':<10} {'epoch':>5} {'step':>14} {'loss ema':>8} "
             f"{'best val (ep)':>14}  {'elapsed<eta':<19} updated"]
    for spec in specs:
        run_dir = paths.sft_run_dir(spec.name)
        m = read_json(run_dir / METRICS_FILE) or {}
        p = read_json(run_dir / PROGRESS_FILE) or {}
        held = (run_dir / LOCK_FILE).exists()
        status = m.get("status") or ("claimed" if held else "not started")
        if status == RUNNING:
            status = (p.get("phase") or RUNNING) if held else "stopped"
        epochs = m.get("epochs", [])
        best = next((e for e in epochs if e["epoch"] == m.get("best_epoch")), {})
        total = p.get("total_steps") or m.get("total_steps")
        step = p.get("step") if p else (len(epochs) * m["steps_per_epoch"] if m.get("steps_per_epoch") else None)
        step_text = f"{step}/{total} {100 * step / total:.0f}%" if step is not None and total else "-"
        epoch_text = f"{p.get('epoch') or len(epochs)}/{p['num_epochs']}" if p.get("num_epochs") else "-"
        loss = f"{p['loss_ema']:.4f}" if p.get("loss_ema") is not None else "-"
        best_val = best.get("val_mean_loss")
        best_text = f"{best_val:.4f} ({m['best_epoch']})" if best_val is not None else "-"
        timing = "-"
        if p.get("elapsed_s") is not None and status not in (DONE, FAILED, "stopped"):
            eta = p.get("eta_s")
            timing = f"{tqdm.format_interval(p['elapsed_s'])}<{'?' if eta is None else tqdm.format_interval(eta)}"
        updated = f"{tqdm.format_interval(now - p['updated_at'])} ago" if p.get("updated_at") else "-"
        gpu = f"{p.get('host', '')[:6]}:{p.get('gpu')}" if held and p.get("gpu") is not None else "-"
        lines.append(f"  {spec.name:<14} {status:<11} {gpu:<10} {epoch_text:>5} {step_text:>14} {loss:>8} "
                     f"{best_text:>14}  {timing:<19} {updated}")
    return "\n".join(lines)


def write_summary(cfg: TrainingConfig, paths: RunPaths, specs: List[RunSpec]) -> List[Dict[str, Any]]:
    """``{student}/sft/sweep.json``: the sweep's rows and the selected run."""
    rows = sweep_rows(paths, specs)
    student = cfg.shared.belief_student
    for r in rows:
        if r["status"] == DONE:
            r["served_as"] = f"{student}_sft_{r['run']}"
    selected = read_json(paths.sft_selected)
    paths.sft_dir.mkdir(parents=True, exist_ok=True)
    write_json(paths.sft_dir / SWEEP_FILE, {"student": student, "teacher": cfg.teacher,
                                            "selected": selected and selected.get("run"), "runs": rows})
    return rows


def select_run(cfg: TrainingConfig, paths: RunPaths, name: str) -> None:
    """Makes the finished run *name* the RL start (``{student}/sft/selected.json``)."""
    run_dir = paths.sft_run_dir(name)
    if run_status(run_dir) != DONE:
        done = sorted(p.name for p in run_dir.parent.glob("*") if run_status(p) == DONE)
        raise SystemExit(f"[stage sft] --select {name}: no finished run at {run_dir} (finished: {done or 'none'})")
    metrics = read_json(run_dir / METRICS_FILE)
    write_json(paths.sft_selected, {
        "run": name, "learning_rate": metrics.get("learning_rate"), "seed": metrics.get("seed"),
        "best_epoch": metrics.get("best_epoch"), "selected_at": datetime.now().isoformat(timespec="seconds"),
    })
    print(f"[stage sft] selected {name}: stage rl starts from {paths.sft_run_final(name)} "
          f"(evaluated as {cfg.shared.belief_student}_sft_{name})")
