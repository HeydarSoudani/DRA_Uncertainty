"""Stage samples_prepare: what the training stages train on (CPU).

From the teacher's runs (``shared.runs``) on --dataset (a comma list,
pooled; default ``runs.training_datasets``) and --subset (train | val;
default both), per split one file each, under
``{DRA_TRAINING_ROOT}/samples/{retriever}/{teacher}/`` (*teacher*: the
teacher, its backend and the belief model, ``TrainingConfig.teacher``):

    sft_samples/{split}.jsonl   the teacher's conversations that pass the
                                rules (``rules``), one per line:
                                ``{dataset, split, qid, num_searches, messages}``
    rl_questions/{split}.jsonl  every query of the split with a gold answer,
                                one per line: ``{dataset, split, qid,
                                question, answer, aliases}`` (stage rl runs
                                the student on them live, so they need no
                                teacher run)
    stats.json                  per split and dataset: the finished teacher
                                queries, the samples kept, the rejected ones
                                by reason, the teacher's accuracy and the
                                searches of the kept samples

A split's files are rewritten whole (the other split's kept).  A dataset
not built yet, or without a teacher run on a split, is skipped with a
warning (its RL questions are still written).
"""

import json
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional

from data_component.training_runs.runs import dataset_built, not_built_message
from training_component.common.run_files import read_json, write_json
from utils.io import atomic_open

from ..shared.config import TRAIN, VAL, RunPaths, TrainingConfig
from ..shared.runs import load_questions, load_teacher_queries
from .rules import REASONS, reject_reason, search_queries

TAG = "[stage samples_prepare]"


def _write_jsonl(path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_open(path) as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _mean(values: List[float]) -> Optional[float]:
    return round(sum(values) / len(values), 3) if values else None


def prepare_split(cfg: TrainingConfig, datasets: List[str], split: str) -> Dict[str, Any]:
    """Writes the SFT samples and RL questions of *split*; returns its stats."""
    paths = RunPaths.of(cfg)
    samples: List[Dict[str, Any]] = []
    questions: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {}
    for dataset in datasets:
        if not dataset_built(dataset):
            print(f"{TAG} WARNING {not_built_message(dataset)}")
            continue
        rl = load_questions(dataset, split)
        questions += rl
        entry: Dict[str, Any] = {"rl_questions": len(rl)}
        teacher = load_teacher_queries(cfg, dataset, split)
        if teacher is None:
            print(f"{TAG} WARNING {dataset}/{split}: no teacher run ({cfg.teacher}); run --stage teacher first")
            stats[dataset] = {**entry, "teacher_queries": 0, "sft_samples": 0}
            continue
        rejected: Counter = Counter()
        kept_searches: List[float] = []
        for query in teacher:
            reason = reject_reason(query, cfg.samples_prepare.max_searches)
            if reason is not None:
                rejected[reason] += 1
                continue
            n = len(search_queries(query.messages))
            kept_searches.append(n)
            samples.append({"dataset": dataset, "split": split, "qid": query.qid, "num_searches": n,
                            "messages": query.messages})
        judged = [q.y for q in teacher if q.y is not None]
        entry.update({
            "teacher_queries": len(teacher), "sft_samples": len(kept_searches),
            "rejected": {r: rejected[r] for r in REASONS if rejected[r]},
            "teacher_accuracy": _mean([float(y) for y in judged]), "teacher_judged": len(judged),
            "searches_mean": _mean(kept_searches), "searches_max": int(max(kept_searches)) if kept_searches else None,
        })
        stats[dataset] = entry
        print(f"{TAG} {dataset}/{split}: {entry['sft_samples']} SFT samples of {len(teacher)} teacher queries "
              f"(accuracy {entry['teacher_accuracy']}; rejected {entry['rejected'] or 'none'}), "
              f"{len(rl)} RL questions", flush=True)
    _write_jsonl(paths.sft_samples(split), samples)
    _write_jsonl(paths.rl_questions(split), questions)
    stats["total"] = {"sft_samples": len(samples), "rl_questions": len(questions)}
    return stats


def run_samples_prepare(cfg: TrainingConfig, datasets: Optional[List[str]], splits: Optional[List[str]]) -> None:
    from data_component.layout import BUILT_DATASETS

    datasets = datasets or list(cfg.runs.training_datasets)
    unknown = [d for d in datasets if d not in BUILT_DATASETS]
    if unknown:
        raise SystemExit(f"--dataset {unknown}: not training datasets ({sorted(BUILT_DATASETS)})")
    splits = splits or [TRAIN, VAL]
    for split in splits:
        if split not in (TRAIN, VAL):
            raise SystemExit(f"--subset {split}: samples_prepare prepares {[TRAIN, VAL]} only")
    paths = RunPaths.of(cfg)
    stats = read_json(paths.samples_stats) or {}
    stats.update({"teacher": cfg.teacher, "dra_teacher": cfg.shared.dra_teacher,
                  "belief_model": cfg.belief_model_id, "rules": {"max_searches": cfg.samples_prepare.max_searches},
                  "written_at": datetime.now().isoformat(timespec="seconds")})
    for split in splits:
        stats.setdefault("splits", {})[split] = {"datasets": datasets, **prepare_split(cfg, datasets, split)}
    paths.samples_dir.mkdir(parents=True, exist_ok=True)
    write_json(paths.samples_stats, stats)
    print(f"{TAG} samples in {paths.samples_dir} (stats.json: the counts and the rejected conversations by reason)",
          flush=True)
