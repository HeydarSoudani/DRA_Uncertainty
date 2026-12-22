"""Move the generated runs of the queries a re-split moved between train and val.

``create_training_data.py --stage data_relevance --val-percent P`` changes
the split of some queries in ``queries/{dataset}.jsonl``; their generated
files stay in the run folder of the old split.  This script moves them, for
every retriever and agent with runs of both splits:

* the files named by the query (``{qid}.*``: trajectory, generation,
  logprobs, retrieval, uq detail);
* its lines of the summary files (``eval/generation/accuracy.jsonl``, every
  ``uq/{run}/queries.jsonl``).

Nothing is removed from the old folder before its copy in the new one is
checked, and an interrupted move is finished by running the script again.  It
stops when a job of the dataset is running or waiting (its evaluation would
rewrite the summary files without the moved queries), when a run was written
in the last minutes, or when the two runs have different settings.

Without ``--apply`` it lists what it would move.  Afterwards run
``dra_inference --stage eval`` on both splits: ``eval/metrics.md`` and
``eval/per_query.csv`` are still those of the old split.

    source scripts/_activate.sh
    python scripts/move_resplit_runs.py --dataset frames
    python scripts/move_resplit_runs.py --dataset frames --backup-dir {folder} --apply
"""

import argparse
import getpass
import hashlib
import json
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set

from data_component.layout import DATASET_SPECS, TRAINING_SPLITS, build_dataset_dir_name
from data_component.training_datasets import DatasetPaths
from data_component.training_runs.config import DEFAULT_CONFIG, load_config
from data_component.training_runs.runs import ACCURACY_FILE
from utils.io import atomic_open, atomic_write_text, file_lock, iter_jsonl
from utils.run_files import scan_queries
from utils.run_files.run_config import UQ_CONFIG_SECTION, read_run_config
from utils.run_files.uq import uq_queries_file, uq_runs

#: A run with a file written in the last IDLE_MINUTES is taken as in use.
IDLE_MINUTES = 5


def check_no_job(dataset: str) -> None:
    """Stop when a job named after *dataset* is running or waiting."""
    out = subprocess.run(["squeue", "-h", "-u", getpass.getuser(), "-o", "%i %T %j"], capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"squeue failed ({out.stderr.strip()}): cannot tell whether a job uses {dataset}")
    jobs = [line for line in out.stdout.splitlines() if dataset in line]
    if jobs:
        raise SystemExit(f"jobs of {dataset}: {jobs}; run this after they end")


def query_files(run_dir: Path, qids: Set[str]) -> Dict[str, List[Path]]:
    """``{qid: its files}`` (relative to *run_dir*), the trajectory's jsonl last:
    it marks the query as finished."""
    out: Dict[str, List[Path]] = {}
    for path in run_dir.rglob("*"):
        if path.stem in qids and path.is_file():
            out.setdefault(path.stem, []).append(path.relative_to(run_dir))
    for files in out.values():
        files.sort(key=lambda p: (p.parts[0] == "trajectory" and p.suffix == ".jsonl", str(p)))
    return out


def summary_files(run_dir: Path) -> List[Path]:
    """The files with one line per query, relative to *run_dir*."""
    files = [uq_queries_file(run_dir, run) for run in uq_runs(run_dir)]
    files.append(run_dir / ACCURACY_FILE)
    return [f.relative_to(run_dir) for f in files if f.exists()]


def read_lines(path: Path) -> Dict[str, str]:
    """``{qid: its last line}`` of a summary file."""
    lines: Dict[str, str] = {}
    if path.exists():
        for text in path.read_text(encoding="utf-8").splitlines():
            if text.strip():
                lines[str(json.loads(text)["query_id"])] = text + "\n"
    return lines


def check_same_settings(src: Path, dst: Path) -> None:
    """Stop unless the runs differ in their split and sessions only, and
    every uq run of *src* was made in *dst* with the same settings."""
    def settings(run_dir: Path):
        config = dict(read_run_config(run_dir))
        config["dataset"] = {k: v for k, v in config.get("dataset", {}).items() if k != "split"}
        config.pop("generate_sessions", None)
        return config, config.pop(UQ_CONFIG_SECTION, None) or {}

    (a, uq_a), (b, uq_b) = settings(src), settings(dst)
    diff = [k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    diff += [f"{UQ_CONFIG_SECTION}.{run}" for run in uq_a if uq_a[run] != uq_b.get(run)]
    if diff:
        raise SystemExit(f"{src} and {dst} have different settings ({', '.join(diff)}): not moved")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def move(src: Path, dst: Path, qids: Set[str], backup: Path, apply: bool) -> None:
    """Move the queries *qids* from the run *src* to the run *dst*."""
    files = query_files(src, qids)
    summaries = {f: {q: line for q, line in read_lines(src / f).items() if q in qids} for f in summary_files(src)}
    held = set(files).union(*summaries.values())
    if not held:
        print(f"[move] {src}: nothing to move")
        return
    print(f"[move] {src}\n    -> {dst}: {len(held)} queries, "
          f"{sum(map(len, files.values()))} files ({len(held & scan_queries(src)[0])} finished trajectories); "
          f"files per query: {dict(Counter(map(len, files.values())))}")
    for f, lines in summaries.items():
        print(f"         {f}: {len(lines)} lines")
    if not (dst / "run_config.json").exists():
        raise SystemExit(f"{dst}: no run to move into")
    check_same_settings(src, dst)
    newest = max(p.stat().st_mtime for r in (src, dst) for p in r.rglob("*") if p.is_file())
    if time.time() - newest < 60 * IDLE_MINUTES:
        raise SystemExit(f"{src} or {dst} was written in the last {IDLE_MINUTES} minutes: a job may be using it")
    # Refuse a query the target already holds with other content (before any write).
    clash = [str(f) for fs in files.values() for f in fs if (dst / f).exists() and digest(dst / f) != digest(src / f)]
    clash += [f"{f}:{q}" for f, lines in summaries.items() for q, old in read_lines(dst / f).items()
              if q in lines and old != lines[q]]
    if clash:
        raise SystemExit(f"{dst} already holds other content for {len(clash)} files or lines (e.g. {clash[:3]})")
    if not apply:
        return

    # Backup: the whole source run, the summary files of the target.
    for run_dir, names in ((src, None), (dst, [*summary_files(dst), Path("run_config.json")])):
        target = backup / run_dir.parent.name / run_dir.name
        if target.exists():
            print(f"[move] backup kept as it is: {target}")
        elif names is None:
            # Under a temporary name until whole, so a cut copy is never taken for the backup.
            part = target.with_name(target.name + ".part")
            if part.exists():
                shutil.rmtree(part)
            shutil.copytree(run_dir, part)
            part.rename(target)
        else:
            for name in names:
                (target / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(run_dir / name, target / name)

    # Copy, the finished marker of each query last.
    for f, lines in summaries.items():
        if lines:
            (dst / f).parent.mkdir(parents=True, exist_ok=True)
            with file_lock(dst / f):
                atomic_write_text(dst / f, "".join({**read_lines(dst / f), **lines}.values()))
    for fs in files.values():
        for f in fs:
            (dst / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / f, dst / f)

    # Check every copy, then remove the originals.
    bad = [str(f) for fs in files.values() for f in fs if digest(src / f) != digest(dst / f)]
    for f, lines in summaries.items():
        copied = read_lines(dst / f)
        bad += [f"{f}:{q}" for q, line in lines.items() if copied.get(q) != line]
    if bad:
        raise SystemExit(f"{len(bad)} copies differ from their original (e.g. {bad[:3]}); nothing removed from {src}")
    for f, lines in summaries.items():
        if lines:
            with file_lock(src / f):
                kept = [line for q, line in read_lines(src / f).items() if q not in lines]
                with atomic_open(src / f) as out:
                    out.writelines(kept)
    for fs in files.values():
        for f in reversed(fs):
            (src / f).unlink()
    print("[move] done; run dra_inference --stage eval on both splits")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="The re-split training dataset.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Training data YAML (its runs section names the output folder).")
    parser.add_argument("--backup-dir", type=Path, default=None, help="Where the runs are copied before the move (needed with --apply).")
    parser.add_argument("--apply", action="store_true", help="Move (default: list what would move).")
    args = parser.parse_args()
    if args.apply and args.backup_dir is None:
        raise SystemExit("--apply needs --backup-dir")
    check_no_job(args.dataset)

    runs = load_config(args.config, {}).runs
    split_of = {str(r["id"]): r["split"] for r in iter_jsonl(DatasetPaths(args.dataset).queries)}
    query_key = DATASET_SPECS[args.dataset].query_key
    # The run folders of every retriever: the part of the folder name after the split.
    marks = {s: build_dataset_dir_name(args.dataset, s, query_key, "\0").split("\0")[0] for s in TRAINING_SPLITS}
    for old, new in ((a, b) for a in TRAINING_SPLITS for b in TRAINING_SPLITS if a != b):
        qids = {q for q, s in split_of.items() if s == new}
        for folder in sorted(runs.inference_output.glob(f"{marks[old]}*")):
            for src in sorted(p for p in folder.iterdir() if (p / "run_config.json").exists()):
                dst = runs.inference_output / (marks[new] + folder.name[len(marks[old]):]) / src.name
                move(src, dst, qids, args.backup_dir, args.apply)


if __name__ == "__main__":
    main()
