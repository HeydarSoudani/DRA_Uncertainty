"""Stage sft: a sweep of SFT runs of the student on the teacher's good calls
(Agent-BRACE's belief SFT: completion-only loss, LoRA, merged into full
weights), then the choice of one.

The samples are stage filter's (``filter/{teacher}/sft_samples/sft.jsonl``,
the train set, and ``sft_samples/val.jsonl``, the val set; its stats in
``filter/{teacher}/stats.json``).  The input is the chat-template prompt the
inference belief model sends, then the reply and the end-of-turn token; the
loss is on the reply and end-of-turn token only.  One student for the three
tasks (init, update, score: each has its own prompt); ``sft.task_repeat``
weighs them.

The sweep is ``sft.learning_rates`` x ``sft.seeds`` (``sweep``), one run
per GPU: the job starts one worker per GPU it has (as many as there are
runs to train), each takes the next run no worker holds, until none is
left.  Several jobs, of any number of GPUs, share the sweep: a run is
trained once, a finished one skipped, a stopped one resumed from its last
epoch, a failed one left to the next job (``sweep``).  A run's model does
not depend on the GPUs of the job (one GPU, the same steps).  With one
worker the logs go to the job's log; with several, each run's to its
``train.log``, and the job's log gets the sweep's progress table (each
run's status, GPU, epoch, step, smoothed loss, best validation, ETA) every
``PROGRESS_EVERY_S`` seconds.

Each finished run is served as ``{student}_sft_{run}``: compare the runs
with stage evaluate on the val split, then ``--select {run}`` (no
training) makes one the start of stage rl.

Outputs (``{student}/sft/``): ``runs/{run}/`` (``trainer``), ``samples.json``
(the samples, dropped samples and reply tokens per set and task, written
before the first run trains: what ``sft.task_repeat`` is set from),
``sweep.json`` (one row per run), ``selected.json``.
"""

import gc
import multiprocessing
import os
import threading
import traceback
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

from utils.models import student_weights

from ..filtering.run import read_filter_stats
from ..shared.config import RunPaths, TrainingConfig
from .sweep import (
    DONE, FAILED, SAMPLES_FILE, RunSpec, check_fingerprint, data_digests, fingerprint, format_rows, mark_failed,
    next_run, progress_table, release, remove_leftovers, run_status, select_run, stage_attempt, sweep_grid,
    write_json, write_summary,
)

TAG = "[stage sft]"
RUN_LOG = "train.log"
#: With several workers (their lines in the runs' logs), the seconds between two sweep tables in the job's log.
PROGRESS_EVERY_S = 300


def visible_gpus() -> List[str]:
    """The GPUs of the job (``CUDA_VISIBLE_DEVICES``, else every one torch sees)."""
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        return [g.strip() for g in env.split(",") if g.strip() and g.strip() != "-1"]
    import torch
    return [str(i) for i in range(torch.cuda.device_count())]


@contextmanager
def _run_log(path: Optional[os.PathLike]):
    """stdout and stderr (the process's, libraries' included) appended to *path* (None: unchanged)."""
    if path is None:
        yield
        return
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.dup2(fd, 1)
        os.dup2(fd, 2)
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for f in (fd, *saved):
            os.close(f)


@contextmanager
def _sweep_table(paths: RunPaths, specs: List[RunSpec], every: float):
    """Prints the sweep's progress table every *every* seconds while the body runs."""
    stop = threading.Event()

    def report() -> None:
        while not stop.wait(every):
            try:
                print(f"{TAG} sweep progress (each run's log: {paths.sft_dir / 'runs'}/{{run}}/{RUN_LOG}):\n"
                      f"{progress_table(paths, specs)}", flush=True)
            except Exception as exc:  # noqa: BLE001 (a report, never a reason to stop)
                print(f"{TAG} sweep progress unavailable ({type(exc).__name__}: {exc})", flush=True)

    thread = threading.Thread(target=report, name="sft-sweep-table", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def _free_gpu_memory() -> None:
    """The memory of the last run back to the GPU (its model, optimizer and merged weights)."""
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _worker(cfg: TrainingConfig, specs: List[RunSpec], digests: Dict[str, Any], filter_stats: Dict[str, Any],
            gpu: Optional[str], own_logs: bool, attempt: str) -> None:
    """Trains the runs of *specs* no other worker holds, one after the other,
    on this process's GPU; a failed run is marked failed (in *attempt*) and stops the worker."""
    from ..shared.student import load_processor, quiet_libraries
    from .trainer import describe_counts, load_sample_sets, train_run

    quiet_libraries()
    paths = RunPaths(cfg.shared.belief_student, cfg.teacher)
    where = f"GPU {gpu}" if gpu is not None else "this GPU"
    processor = sets = None
    while (spec := next_run(paths, specs, attempt)) is not None:
        run_dir = paths.sft_run_dir(spec.name)
        log = run_dir / RUN_LOG if own_logs else None
        print(f"{TAG} {where}: run {spec.name}" + (f" (log {log})" if log else ""), flush=True)
        try:
            with _run_log(log):
                try:
                    if processor is None:
                        processor = load_processor(student_weights(cfg.shared.belief_student))
                        sets = load_sample_sets(processor, paths, cfg.shared.max_seq_len)
                        # Before any training: the counts sft.task_repeat is set from.
                        write_json(paths.sft_dir / SAMPLES_FILE, {"max_seq_len": cfg.shared.max_seq_len,
                                                                  "samples_sha256": digests, **sets.counts()})
                        print(describe_counts(sets, paths.sft_dir / SAMPLES_FILE), flush=True)
                    train_run(cfg, spec, paths, processor, sets, fingerprint(cfg, spec, digests), filter_stats)
                except BaseException as exc:
                    traceback.print_exc()
                    mark_failed(run_dir, attempt, f"{type(exc).__name__}: {exc}")
                    raise
        finally:
            release(run_dir)
            _free_gpu_memory()
        print(f"{TAG} {where}: run {spec.name} done", flush=True)


def _spawn_worker(cfg, specs, digests, filter_stats, gpu, attempt) -> None:
    """A worker process's body: exit code 1 on a failure (its traceback is in the run's log)."""
    try:
        _worker(cfg, specs, digests, filter_stats, gpu, own_logs=True, attempt=attempt)
    except SystemExit as exc:
        if exc.code not in (None, 0):
            print(f"{TAG} GPU {gpu}: {exc.code}", flush=True)
            raise SystemExit(1)
    except BaseException as exc:  # noqa: BLE001 (reported, the other workers go on)
        print(f"{TAG} GPU {gpu}: failed ({type(exc).__name__}: {exc}); see the run's {RUN_LOG}", flush=True)
        raise SystemExit(1)


def run_sft(cfg: TrainingConfig, select: Optional[str] = None) -> None:
    paths = RunPaths(cfg.shared.belief_student, cfg.teacher)
    specs = sweep_grid(cfg)
    if select is not None:
        select_run(cfg, paths, select)
        write_summary(cfg, paths, specs)
        return

    filter_stats = read_filter_stats(cfg, paths, TAG, ("sft",))
    train_file = paths.sft_samples("sft")
    if not train_file.exists() or train_file.stat().st_size == 0:
        raise SystemExit(f"{TAG} no train sample in {train_file}: run the stages generate and teacher on the "
                         "sft and val splits, then filter")
    digests = data_digests(paths)
    for spec in specs:  # a run of other settings or samples stops the stage before any training
        check_fingerprint(paths.sft_run_dir(spec.name), fingerprint(cfg, spec, digests))
    status = {s.name: run_status(paths.sft_run_dir(s.name)) for s in specs}
    pending = [s for s in specs if status[s.name] != DONE]
    for spec in specs:
        if status[spec.name] == DONE:
            remove_leftovers(paths.sft_run_dir(spec.name))
    retried = [s.name for s in pending if status[s.name] == FAILED]
    gpus = visible_gpus()
    attempt = stage_attempt()
    print(f"{TAG} sweep of {len(specs)} runs (learning rates {cfg.sft.learning_rates}, seeds {cfg.sft.seeds}): "
          f"{len(specs) - len(pending)} done, {len(pending)} to train"
          + (f" ({', '.join(retried)} failed before: trained again)" if retried else "")
          + f"; {len(gpus)} GPU(s) {','.join(gpus)}", flush=True)
    if pending and not gpus:
        raise SystemExit(f"{TAG} no GPU: stage sft trains on GPUs")

    workers = min(len(gpus), len(pending))
    failed = []
    if workers == 1:
        _worker(cfg, specs, digests, filter_stats, None, own_logs=False, attempt=attempt)
    elif workers > 1:
        ctx = multiprocessing.get_context("spawn")
        procs = []
        saved = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            for gpu in gpus[:workers]:
                os.environ["CUDA_VISIBLE_DEVICES"] = gpu  # a spawned process starts with the parent's environment
                proc = ctx.Process(target=_spawn_worker, args=(cfg, specs, digests, filter_stats, gpu, attempt),
                                   name=f"sft-gpu{gpu}")
                proc.start()
                procs.append((gpu, proc))
        finally:
            if saved is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = saved
        with _sweep_table(paths, specs, PROGRESS_EVERY_S):
            for gpu, proc in procs:
                proc.join()
                if proc.exitcode != 0:
                    failed.append(gpu)

    rows = write_summary(cfg, paths, specs)
    print(f"{TAG} sweep ({paths.sft_dir / 'sweep.json'}):\n{format_rows(rows)}", flush=True)
    if failed:
        raise SystemExit(f"{TAG} the worker(s) on GPU {', '.join(failed)} failed: see the runs' {RUN_LOG}")
    failed_runs = [r["run"] for r in rows if r["status"] == FAILED]
    if failed_runs:
        raise SystemExit(f"{TAG} failed runs: {', '.join(failed_runs)} (their error in sweep.json, the traceback "
                         f"in the log); the next --stage sft trains them again")
    done = [r["run"] for r in rows if r["status"] == DONE]
    if len(done) == len(rows):
        print(f"{TAG} every run is done: compare them with --stage evaluate --belief-model "
              f"{cfg.shared.belief_student}_sft_{{run}} on the val split, then --stage sft --select {{run}} "
              "(the rl start)")
