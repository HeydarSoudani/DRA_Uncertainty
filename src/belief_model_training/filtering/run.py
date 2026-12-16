"""Stage filter: what the training stages train on (CPU; a vLLM teacher's
server on the job's GPUs only while it makes beliefs not banked yet).

Input: the training datasets (``--dataset``, a comma list; default
``shared.training_datasets``, a dataset not built skipped with a warning;
a listed one not built stops the stage), the splits (``--subset``: sft,
rl, val, a comma list; default all three) and the agents (``--agent-model``,
a comma list; default oss_20b; one without a run on a split of a dataset
stops the stage).  The datasets and agents of one call are pooled: every
balance is over all of them, so pass together the datasets and agents
trained on together.  The agents filtered are the ones stages sft and rl
train on (``shared.agent_models`` is only what an empty --agent-model
means).

Each split's episodes are read once, without beliefs (finished, judged,
answered).  The RL train set is selected first (the length rule, then
the y balance), as it needs no beliefs.  Then the stage makes the
teacher's gold beliefs no uq run made (``runs.bank_teacher_beliefs``, the
LLM calls of the teacher; banked ones are read, so a rerun makes only
the missing ones) for the RL train episodes kept and the val episodes.
The gold beliefs are also the targets of the init samples.  Every episode
then takes its gold beliefs from the bank (``runs.attach_gold_beliefs``);
one without them is left out (``episodes_no_gold_beliefs`` in the
counts; the RL train set is balanced by y again, not refilled).

Writes under ``{BELIEF_TRAINING_ROOT}/filter/{teacher}/``, for every
student, one file per split, so a call on some splits keeps the others:

* ``sft_samples/{sft,val}.jsonl``: the SFT samples of the train (sft) and
  val sets: the teacher's good update and score calls
  (``filtering.samples``, the teacher ``shared.belief_teacher`` or
  --belief-teacher; its stage teacher must have run) and one init sample
  per query (its gold beliefs);
* ``rl_episodes/{rl,val}.jsonl``: the RL episodes of the train (rl) and
  val sets, one row per episode ``{set, dataset, split, agent_model, qid,
  y, teacher, ...}``: ``teacher`` is the replay's outcome (``ok``, or why
  there is no teacher label, e.g. ``no_teacher_run``), then the teacher's
  labels (``samples.Replayed.labels``; null without them);
* ``stats.json``: the teacher, the runs read (retriever, agent backend)
  and per split (``splits``) its datasets and agents (``agent_models``),
  the datasets not built (skipped), the ``filter`` settings, the counts (kept, left out by
  reason; in total and per dataset) and the warnings.  A call on another
  pool or teacher's folder starts it over (the files of the other splits
  removed).  The splits trained together (sft with val, rl with val)
  must be filtered on the same datasets and agents (``read_filter_stats``).

The rules are ``filtering.rules`` (its docstring states them all).  Stage
sft reads the samples, stage rl the episodes (``load_selected_episodes``),
both from the folder of their teacher; both stop when the runs read
(``stats.json``: retriever, agent backend) are not the config's, their
split was not filtered, its val split was filtered on other datasets or
agents, or a dataset not
built then is built now (``read_filter_stats``), and record the stats in
their run.
"""

import contextlib
import json
import logging
import shutil
from collections import Counter
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from indexing_corpus_dataset.shared.layout import BUILT_DATASETS, GOLD_BELIEFS
from utils.io import read_jsonl, write_jsonl

from ..shared.config import RunPaths, TrainingConfig
from ..shared.runs import (
    DocumentStore, Episode, attach_gold_beliefs, bank_teacher_beliefs, built_datasets, dataset_built, find_run,
    gold_annotated, load_episodes, not_built_message, read_gold_rows, teacher_bank,
)
from .rules import balance_y, episode_drop_reason
from .samples import SETS, Replayed, build_set, replay_all

#: The split of each RL episode set.
RL_SETS = {"train": "rl", "val": "val"}
#: The splits stage filter takes (--subset), in the order it runs them.
SPLITS = ("sft", "rl", "val")
#: The teacher's labels of an RL row without a usable replay.
_NO_LABELS = {"teacher_wep": None, "teacher_band": None, "supported": None, "teacher_score_good": None,
              "behavior_cut_at": None, "update_good": None, "update_drops": None}


def _pool(cfg: TrainingConfig) -> Dict[str, Any]:
    """The runs of *cfg* the filtered files were drawn from (the datasets
    and agents are per split, in ``splits``)."""
    sh = cfg.shared
    return {"retriever": sh.retriever, "agent_backend": sh.agent_backend}


def _set_of(split: str, sets: Dict[str, str]) -> str:
    return next(k for k, v in sets.items() if v == split)


def select_rl_train(cfg: TrainingConfig, episodes: List[Episode], warnings: List[str]) -> Tuple[List[Episode], Counter]:
    """The RL train set (the rl split) from *episodes*, loaded without
    beliefs: the length rule, then the y balance pooled over every
    dataset (``filtering.rules``), so stage filter makes gold beliefs only
    for the episodes kept.  Returns them and the counts; a y side left
    empty is added to *warnings*."""
    counts: Counter = Counter()
    short = []
    for ep in episodes:
        reason = episode_drop_reason(ep, cfg.filter.rl_max_chain_steps)
        if reason is None:
            short.append(ep)
        else:
            counts[reason] += 1
    kept = balance_y(short, lambda ep: ep.y, seed=f"{cfg.shared.seed}/rl")
    counts["y_balanced_out"] += len(short) - len(kept)
    if short and not kept:
        side = "correct" if short[0].y else "wrong"
        warning = f"no episode: all {len(short)} episodes {side} (the y balance needs both sides)"
        print(f"[stage filter] WARNING rl train: {warning}")
        warnings.append(warning)
    kept.sort(key=lambda ep: ep.key)
    return kept, counts


def rl_rows(set_name: str, replayed: List[Replayed], counts: Counter) -> List[Dict[str, Any]]:
    """The rows of the RL episodes of *set_name*, one per replayed episode
    with the teacher's labels; *counts* gets the episodes, by y and by
    teacher outcome."""
    rows = []
    for item in replayed:
        ep = item.episode
        counts["episodes"] += 1
        counts["episodes_y1" if ep.y else "episodes_y0"] += 1
        counts[f"teacher_{item.outcome}"] += 1
        labels = item.labels or _NO_LABELS
        if labels["teacher_score_good"] is not None:
            counts[f"teacher_score_good_{labels['teacher_score_good']}"] += 1
        rows.append({"set": set_name, "dataset": ep.dataset, "split": ep.split, "agent_model": ep.agent_model,
                     "qid": ep.qid, "y": ep.y, "teacher": item.outcome, **labels})
    rows.sort(key=lambda r: (r["dataset"], r["agent_model"], r["qid"]))
    return rows


def _filter_files(paths: RunPaths) -> List[Any]:
    """The files of a filter folder."""
    d = paths.filter_dir
    return [d / "sft_samples", d / "rl_episodes", paths.filter_stats]


def _start_stats(cfg: TrainingConfig, paths: RunPaths) -> Dict[str, Any]:
    """The stats of the folder to update: the saved ones when they are of
    this pool and teacher; else a new start, the files of the folder
    removed (another pool or teacher)."""
    head = {"belief_teacher": cfg.teacher, **_pool(cfg)}
    if paths.filter_stats.exists():
        stats = json.loads(paths.filter_stats.read_text())
        if all(stats.get(k) == v for k, v in head.items()):
            return stats
    removed = [p for p in _filter_files(paths) if p.exists()]
    for p in removed:
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    if removed:
        print(f"[stage filter] {paths.filter_dir}: another pool or teacher; removed "
              f"{', '.join(p.name for p in removed)}")
    return {**head, "splits": {}}


def bank_episode_beliefs(cfg: TrainingConfig, kind: str, episodes: List[Episode],
                         server: "LazyTeacherServer") -> None:
    """The teacher's beliefs of *kind* of the queries of *episodes* not
    banked yet (``runs.bank_teacher_beliefs``: made and banked), on the
    teacher's backend (*server*: the teacher's vLLM server is started only
    when a belief is missing, once for the stage)."""
    missing: Dict[str, Dict[str, str]] = {}
    for dataset in sorted({ep.dataset for ep in episodes}):
        rows = read_gold_rows(dataset, None)   # every row, no beliefs read
        queries = {ep.qid: rows[ep.qid]["text"] for ep in episodes if ep.dataset == dataset}
        if kind == GOLD_BELIEFS:   # gold beliefs are made for the annotated queries only
            annotated = gold_annotated(dataset)
            queries = {qid: q for qid, q in queries.items() if qid in annotated}
        bank = teacher_bank(dataset, cfg.teacher, kind)
        # None: never made (a failed one is banked as [] and left out, not asked again).
        queries = {qid: q for qid, q in queries.items() if bank.lookup(qid, q) is None}
        if queries:
            missing[dataset] = queries
    if not missing:
        return
    server.ensure()
    for dataset, queries in missing.items():
        bank_teacher_beliefs(dataset, cfg.teacher, kind, queries, cfg.filter.workers, tag="[stage filter]")


class LazyTeacherServer:
    """The teacher's server (:func:`teacher_server`), started at the first
    :meth:`ensure` inside the ``with`` block and stopped at its end."""

    def __init__(self, cfg: TrainingConfig) -> None:
        self.cfg = cfg
        self._stack = contextlib.ExitStack()
        self._started = False

    def ensure(self) -> None:
        if not self._started:
            self._stack.enter_context(teacher_server(self.cfg))
            self._started = True

    def __enter__(self) -> "LazyTeacherServer":
        return self

    def __exit__(self, *exc: Any) -> Any:
        return self._stack.__exit__(*exc)


@contextlib.contextmanager
def teacher_server(cfg: TrainingConfig) -> Iterator[None]:
    """The teacher's vLLM server on the job's GPUs for the block
    (``shared.teacher_backend`` vllm, ``pipeline.resources.uq_model_server``);
    nothing for an OpenRouter teacher or one at ``$UQ_VLLM_API_BASE``."""
    from pipeline.resources import uq_model_server
    from utils.models import resolve_uq_model

    model = resolve_uq_model(cfg.shared.belief_teacher, cfg.shared.teacher_backend)
    print(f"[stage filter] the teacher {cfg.teacher}'s beliefs missing")
    with uq_model_server(model, f"[stage filter] the teacher {cfg.teacher}:"):
        yield


def _datasets(cfg: TrainingConfig, datasets: Optional[Sequence[str]], not_built: List[str]) -> List[str]:
    """The datasets of the call: *datasets* (each built, else the stage
    stops), or ``shared.training_datasets`` (one not built skipped, its
    warning added to *not_built*)."""
    if datasets is None:
        return built_datasets(cfg.shared.training_datasets, "[stage filter]", not_built)
    unknown = sorted(set(datasets) - BUILT_DATASETS)
    if unknown:
        raise SystemExit(f"[stage filter] --dataset {unknown}: not training datasets ({sorted(BUILT_DATASETS)})")
    missing = [d for d in datasets if not dataset_built(d)]
    if missing:
        raise SystemExit(f"[stage filter] {'; '.join(not_built_message(d) for d in missing)}: "
                         "run its data stages first, or leave it out of --dataset")
    return list(datasets)


def _check_runs(cfg: TrainingConfig, datasets: Sequence[str], splits: Sequence[str],
                agent_models: Sequence[str]) -> None:
    """Stops when an agent of *agent_models* has no run on a split of a
    dataset (stage generate not run): the pool would miss it silently."""
    sh = cfg.shared
    missing = [f"{d}/{s}/{a}" for s in splits for d in datasets for a in agent_models
               if find_run(cfg.inference_output, d, s, sh.retriever, a, sh.agent_backend) is None]
    if missing:
        raise SystemExit(f"[stage filter] no run (retriever {sh.retriever}, agent backend {sh.agent_backend}) "
                         f"for {', '.join(missing)}: run --stage generate and teacher on them, or leave the "
                         "agent out of --agent-model")


def run_filter(cfg: TrainingConfig, datasets: Optional[Sequence[str]] = None,
               splits: Optional[Sequence[str]] = None, agent_models: Sequence[str] = ("oss_20b",)) -> None:
    """Stage filter on *datasets* (None: ``shared.training_datasets``),
    *splits* (None: all of ``SPLITS``) and *agent_models* (pooled; the
    agents stages sft and rl train on)."""
    sh = cfg.shared
    unknown = sorted(set(splits or []) - set(SPLITS))
    if unknown:
        raise SystemExit(f"[stage filter] --subset {unknown}: not filter splits ({list(SPLITS)})")
    splits = [s for s in SPLITS if s in (splits or SPLITS)]
    paths = RunPaths(teacher=cfg.teacher)
    settings = cfg.to_dict()["filter"]
    not_built: List[str] = []
    asked = datasets
    datasets = _datasets(cfg, datasets, not_built)
    # The datasets of shared.training_datasets skipped (not built); none for a --dataset list.
    skipped = [] if asked is not None else [d for d in sh.training_datasets if d not in datasets]
    agent_models = list(agent_models)
    if not agent_models:
        raise SystemExit("[stage filter] no agent: pass --agent-model")
    print(f"[stage filter] teacher {cfg.teacher}; datasets {datasets}; splits {splits}; agents {agent_models}; "
          f"settings {json.dumps(settings)}; output {paths.filter_dir}")
    _check_runs(cfg, datasets, splits, agent_models)
    stats = _start_stats(cfg, paths)

    # Each split's episodes, read once, without beliefs.
    loaded = {split: load_episodes(cfg.inference_output, datasets, split, agent_models,
                                   sh.retriever, None, sh.agent_backend, tag="[stage filter]")
              for split in splits}
    warnings: Dict[str, List[str]] = {split: list(not_built) for split in splits}
    rl_counts: Dict[str, Counter] = {split: Counter() for split in splits}
    if "rl" in splits:
        loaded["rl"], rl_counts["rl"] = select_rl_train(cfg, loaded["rl"], warnings["rl"])

    # The teacher's server, started only if a gold belief is missing.
    episodes: Dict[str, List[Episode]] = {}
    no_gold: Dict[str, Counter] = {}
    with LazyTeacherServer(cfg) as server:
        # The gold beliefs no teacher run made: the rl train episodes kept and
        # the val ones (the teacher may have run on part of them, --limit).
        bank_episode_beliefs(cfg, GOLD_BELIEFS, [ep for split in ("rl", "val") if split in splits
                                                 for ep in loaded[split]], server)
        for split in splits:
            episodes[split], no_gold[split] = attach_gold_beliefs(loaded[split], cfg.teacher,
                                                                  tag=f"[stage filter] {split}:")
    if "rl" in splits and no_gold["rl"]:
        # The episodes without gold beliefs unbalance the RL train set: balance it again.
        rebalanced = balance_y(episodes["rl"], lambda ep: ep.y, seed=f"{sh.seed}/rl/gold")
        rl_counts["rl"]["y_balanced_out"] += len(episodes["rl"]) - len(rebalanced)
        episodes["rl"] = sorted(rebalanced, key=lambda ep: ep.key)

    # The belief model logs each replayed episode's beliefs at INFO, one line per episode over the bar.
    logging.getLogger("uncertainty_quantification.methods.belief_model").setLevel(logging.WARNING)
    store = DocumentStore()
    for split in splits:
        replayed = replay_all(cfg, episodes[split], store, desc=f"[stage filter] replay {split}")
        entry: Dict[str, Any] = {"datasets": datasets, "agent_models": agent_models, "not_built": skipped,
                                 "filter": settings}
        n_no_gold = sum(no_gold[split].values())
        if split in SETS.values():
            set_name = _set_of(split, SETS)
            rows, counts = build_set(cfg, set_name, episodes[split], replayed)
            counts["total"]["episodes_no_gold_beliefs"] = n_no_gold
            for dataset, n in no_gold[split].items():
                counts["by_dataset"].setdefault(dataset, {})["episodes_no_gold_beliefs"] = n
            counts["warnings"] = warnings[split] + counts["warnings"]
            path = paths.sft_samples(split)
            path.parent.mkdir(parents=True, exist_ok=True)
            write_jsonl(path, rows)
            print(f"[stage filter] wrote {len(rows)} SFT samples to {path}")
            entry["sft"] = counts
        if split in RL_SETS.values():
            set_name = _set_of(split, RL_SETS)
            c = rl_counts[split]
            c["episodes_no_gold_beliefs"] += n_no_gold
            rows = rl_rows(set_name, replayed, c)
            path = paths.rl_episodes(split)
            path.parent.mkdir(parents=True, exist_ok=True)
            write_jsonl(path, rows)
            entry["rl"] = {**dict(sorted(c.items())), "warnings": warnings[split]}
            print(f"[stage filter] rl {set_name} ({split}): {entry['rl']}")
            print(f"[stage filter] wrote {len(rows)} RL episodes to {path}")
        stats["splits"][split] = entry
    paths.filter_stats.write_text(json.dumps(stats, indent=2) + "\n")
    print(f"[stage filter] counts in {paths.filter_stats}")


def read_filter_stats(cfg: TrainingConfig, paths: RunPaths, tag: str, splits: Sequence[str]) -> Dict[str, Any]:
    """``filter/{teacher}/stats.json``; stops when stage filter has not
    run on *splits* (the ones the stage needs), or read other runs than
    *cfg*'s (retriever, agent backend) or ran with another teacher, or
    skipped a dataset that is built now, or when the val split was
    filtered on other datasets or agents than *splits* (its samples or
    episodes would validate another mix).  The datasets and agents of
    each split are printed (the agents are the ones trained on), and the
    datasets skipped as warnings."""
    if not paths.filter_stats.exists():
        raise SystemExit(f"{tag} {paths.filter_stats} not found: run --stage filter first")
    stats = json.loads(paths.filter_stats.read_text())
    pool = {**_pool(cfg), "belief_teacher": cfg.teacher}
    changed = {k: (stats.get(k), v) for k, v in pool.items() if stats.get(k) != v}
    if changed:
        details = "; ".join(f"{k}: filter {old}, config {new}" for k, (old, new) in changed.items())
        raise SystemExit(f"{tag} the filtered files are of other runs ({details}): run --stage filter again")
    missing = [s for s in splits if s not in stats["splits"]]
    if missing:
        raise SystemExit(f"{tag} stage filter has not run on {missing}: run --stage filter --subset "
                         f"{','.join(missing)}")
    no_agents = [s for s, e in stats["splits"].items() if s in splits or s == "val" if "agent_models" not in e]
    if no_agents:
        raise SystemExit(f"{tag} {no_agents} filtered before the agents were recorded: run --stage filter "
                         f"--subset {','.join(no_agents)} again")
    val = stats["splits"].get("val")
    for split in splits:
        entry = stats["splits"][split]
        if split == "val" or val is None:
            continue
        for key, flag in (("datasets", "--dataset"), ("agent_models", "--agent-model")):
            if sorted(entry[key]) != sorted(val[key]):
                raise SystemExit(f"{tag} {split} was filtered on {key} {entry[key]}, val on {val[key]}: "
                                 f"run --stage filter --subset {split},val on the same {flag}")
    for split, entry in stats["splits"].items():
        built_now = [d for d in entry.get("not_built", []) if dataset_built(d)]
        if split in splits and built_now:
            raise SystemExit(f"{tag} {split}: {built_now} were not built when stage filter ran and are now: "
                             "run --stage filter again")
        print(f"{tag} filtered {split}: datasets {entry.get('datasets')}; agents {entry.get('agent_models')}")
        for dataset in entry.get("not_built", []):
            print(f"{tag} WARNING {split}: {dataset} not built yet, not in the filtered files")
    return stats


def load_selected_episodes(cfg: TrainingConfig, paths: RunPaths, set_name: str, tag: str) -> List[Episode]:
    """The RL episodes of *set_name* (train or val) that stage filter kept
    (none when the split was not filtered); the ones whose run no longer
    has them, or whose answer was judged again since (another y), are
    reported and left out."""
    path = paths.rl_episodes(RL_SETS[set_name])
    if not path.exists():
        print(f"{tag} no {path}: no episode")
        return []
    rows = read_jsonl(path)
    wanted = {f"{r['dataset']}/{r['split']}/{r['agent_model']}/{r['qid']}": r["y"] for r in rows}
    sh = cfg.shared
    datasets = sorted({r["dataset"] for r in rows})
    agent_models = sorted({r["agent_model"] for r in rows})   # the agents stage filter took
    loaded = load_episodes(cfg.inference_output, datasets, RL_SETS[set_name], agent_models, sh.retriever,
                           cfg.teacher, sh.agent_backend, tag=tag, wanted=set(wanted))
    episodes = [ep for ep in loaded if ep.y == wanted[ep.key]]
    missing, rejudged = len(wanted) - len(loaded), len(loaded) - len(episodes)
    if missing or rejudged:
        print(f"{tag} left out {missing} filtered episodes no longer in their runs and {rejudged} judged again "
              "since; run --stage filter again")
    return episodes
