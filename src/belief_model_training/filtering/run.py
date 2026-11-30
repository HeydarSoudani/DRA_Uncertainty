"""Stage filter: what the training stages train on (CPU only).

Writes under ``{BELIEF_TRAINING_ROOT}/filter/{teacher}/``, for every student:

* ``sft_samples.jsonl``: the SFT samples of the train (sft) and val sets,
  from the teacher's replies (``filtering.samples``, the teacher
  ``shared.belief_teacher`` or --belief-teacher; its stage teacher must have run);
* ``rl_episodes.jsonl``: the RL episodes of the train (rl) and val sets,
  one row per episode ``{set, dataset, split, policy_model, qid, y}``;
* ``stats.json``: the teacher, the pool (training datasets, agents,
  retriever), the training datasets not built yet (``not_built``: skipped,
  with a warning in ``sft.warnings`` and ``rl.warnings``), the ``filter``
  settings, the counts of each set (kept, left out by reason), the SFT
  train set's grid per dataset (per band and y side: available, wanted,
  taken) and the warnings of each part.

The rules are ``filtering.rules`` (its docstring states them all).  Each
split's episodes are loaded once for both files.  Stage sft reads the
samples, stage rl the episodes (``load_selected_episodes``), both from the
folder of their teacher; both stop when the pool of ``stats.json`` is not
the config's, or a dataset not built then is built now
(``read_filter_stats``), and record the stats in their run.  Each call
rewrites the three files.
"""

import json
from collections import Counter
from typing import Any, Dict, List

from utils.io import read_jsonl, write_jsonl

from ..shared.config import RunPaths, TrainingConfig
from ..shared.runs import Episode, built_datasets, dataset_built, load_episodes
from .rules import balance_y, episode_drop_reason
from .samples import SETS, build_samples

#: The split of each RL episode set.
RL_SETS = {"train": "rl", "val": "val"}


def _pool(cfg: TrainingConfig) -> Dict[str, Any]:
    """The episode pool of *cfg*: what the filtered files were drawn from."""
    sh = cfg.shared
    return {"training_datasets": list(sh.training_datasets), "policy_models": list(sh.policy_models),
            "retriever": sh.retriever}


def select_rl_episodes(cfg: TrainingConfig, paths: RunPaths, episodes: Dict[str, List[Episode]],
                       warnings: List[str]) -> Dict[str, Any]:
    """``filter/{teacher}/rl_episodes.jsonl``: the RL episodes of the train
    and val sets from *episodes* (by split); on the train set the length
    rule, then the y balance per dataset (``filtering.rules``); returns the
    counts of each set and the warnings (*warnings*, the ones already
    found, then this stage's)."""
    rows: List[Dict[str, Any]] = []
    all_counts: Dict[str, Any] = {}
    warnings = list(warnings)
    for set_name, split in RL_SETS.items():
        counts: Counter = Counter()
        kept = episodes[split]
        if set_name == "train":
            short = []
            for ep in kept:
                reason = episode_drop_reason(ep, cfg.filter.rl_max_chain_steps)
                if reason is None:
                    short.append(ep)
                else:
                    counts[reason] += 1
            kept = []
            for dataset in sorted({ep.dataset for ep in short}):
                of_dataset = [ep for ep in short if ep.dataset == dataset]
                balanced = balance_y(of_dataset, lambda ep: ep.y, seed=f"{cfg.shared.seed}/{dataset}")
                counts["y_balanced_out"] += len(of_dataset) - len(balanced)
                if not balanced:
                    side = "correct" if of_dataset[0].y else "wrong"
                    warning = (f"{dataset}: left out, all {len(of_dataset)} episodes {side} "
                               "(the y balance needs both sides)")
                    print(f"[stage filter] WARNING rl train: {warning}")
                    warnings.append(warning)
                    counts[f"dataset_left_out_{dataset}"] = len(of_dataset)
                kept += balanced
            kept.sort(key=lambda ep: ep.key)
        for ep in kept:
            counts["episodes"] += 1
            counts["episodes_y1" if ep.y else "episodes_y0"] += 1
            rows.append({"set": set_name, "dataset": ep.dataset, "split": ep.split,
                         "policy_model": ep.policy_model, "qid": ep.qid, "y": ep.y})
        all_counts[set_name] = dict(sorted(counts.items()))
        print(f"[stage filter] rl {set_name} ({split}): {all_counts[set_name]}")
    all_counts["warnings"] = warnings
    paths.filter_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(paths.rl_episodes, rows)
    print(f"[stage filter] wrote {len(rows)} RL episodes to {paths.rl_episodes}")
    return all_counts


def run_filter(cfg: TrainingConfig) -> None:
    sh = cfg.shared
    paths = RunPaths(teacher=sh.belief_teacher)
    settings = cfg.to_dict()["filter"]
    print(f"[stage filter] teacher {sh.belief_teacher}; settings {json.dumps(settings)}; output {paths.filter_dir}")
    not_built: List[str] = []
    datasets = built_datasets(sh.training_datasets, "[stage filter]", not_built)
    splits = sorted(set(SETS.values()) | set(RL_SETS.values()))
    episodes = {split: load_episodes(cfg.inference_output, datasets, split, sh.policy_models,
                                     sh.retriever, sh.belief_teacher, tag="[stage filter]")
                for split in splits}
    sft_counts = build_samples(cfg, paths, episodes, datasets, not_built)
    rl_counts = select_rl_episodes(cfg, paths, episodes, not_built)
    stats = {"belief_teacher": sh.belief_teacher, **_pool(cfg),
             "not_built": [d for d in sh.training_datasets if d not in datasets],
             "filter": settings, "sft": sft_counts, "rl": rl_counts}
    paths.filter_stats.write_text(json.dumps(stats, indent=2) + "\n")
    print(f"[stage filter] counts in {paths.filter_stats}")


def read_filter_stats(cfg: TrainingConfig, paths: RunPaths, tag: str) -> Dict[str, Any]:
    """``filter/{teacher}/stats.json``; stops when stage filter has not
    run, or ran on another pool than *cfg*'s (training datasets, agents,
    retriever) or with another teacher, or skipped a dataset that is built
    now.  The datasets it skipped are printed as warnings."""
    if not paths.filter_stats.exists():
        raise SystemExit(f"{tag} {paths.filter_stats} not found: run --stage filter first")
    stats = json.loads(paths.filter_stats.read_text())
    pool = {**_pool(cfg), "belief_teacher": cfg.shared.belief_teacher}
    changed = {k: (stats.get(k), v) for k, v in pool.items() if stats.get(k) != v}
    if changed:
        details = "; ".join(f"{k}: filter {old}, config {new}" for k, (old, new) in changed.items())
        raise SystemExit(f"{tag} the filtered files are of another pool ({details}): run --stage filter again")
    built_now = [d for d in stats.get("not_built", []) if dataset_built(d)]
    if built_now:
        raise SystemExit(f"{tag} {built_now} were not built when stage filter ran and are now: "
                         "run --stage filter again")
    for dataset in stats.get("not_built", []):
        print(f"{tag} WARNING {dataset}: not built yet, not in the filtered files")
    return stats


def load_selected_episodes(cfg: TrainingConfig, paths: RunPaths, set_name: str, tag: str) -> List[Episode]:
    """The RL episodes of *set_name* (train or val) that stage filter kept;
    the ones whose run no longer has them, or whose answer was judged again
    since (another y), are reported and left out."""
    rows = [r for r in read_jsonl(paths.rl_episodes) if r["set"] == set_name]
    wanted = {f"{r['dataset']}/{r['split']}/{r['policy_model']}/{r['qid']}": r["y"] for r in rows}
    sh = cfg.shared
    datasets = [d for d in sh.training_datasets if any(r["dataset"] == d for r in rows)]
    loaded = load_episodes(cfg.inference_output, datasets, RL_SETS[set_name], sh.policy_models, sh.retriever,
                           sh.belief_teacher, tag=tag, wanted=set(wanted))
    episodes = [ep for ep in loaded if ep.y == wanted[ep.key]]
    missing, rejudged = len(wanted) - len(loaded), len(loaded) - len(episodes)
    if missing or rejudged:
        print(f"{tag} left out {missing} filtered episodes no longer in their runs and {rejudged} judged again "
              "since; run --stage filter again")
    return episodes
