"""Stage samples_prepare: what the training stages train on (CPU; a vLLM
teacher's server on the job's GPUs only while it makes beliefs not banked
yet).

Input: the training datasets (``--dataset``, a comma list; default
``runs.training_datasets``, a dataset not built skipped with a warning;
a listed one not built stops the stage), the splits (``--subset``: train,
val, a comma list; default both) and the agents (``--agent-model``, a
comma list; default oss_20b; one without a run on a split of a dataset
stops the stage).  The datasets and agents of one call are pooled: every
balance is over all of them, so pass together the datasets and agents
trained on together.  The agents prepared are the ones stages sft and rl
train on (``runs.agent_models`` is only what an empty --agent-model
means).

A split's episodes (``data_component.training_runs.runs``: finished, judged, answered) are
read once, without beliefs, and serve both phases of training, whose
inputs differ:

* **SFT samples**: from the episodes the teacher ran on (stage teacher;
  the others give none: ``episodes_no_teacher_run``,
  ``episodes_no_teacher_belief``), the teacher's good update and score
  calls and one init sample per query (``samples``);
* **RL episodes**: every episode of the split, whether the teacher ran on
  it or not.  The train set is selected first (the length rule, then the
  y balance), as it needs no beliefs; the val set is kept whole.

Then the stage makes the teacher's gold beliefs no uq run made
(``runs.bank_teacher_beliefs``, the LLM calls of the teacher; banked ones
are read, so a rerun makes only the missing ones) for the RL episodes
kept.  The gold beliefs are also the targets of the init samples.  Every
episode then takes its gold beliefs from the bank
(``runs.attach_gold_beliefs``); one without them is left out
(``episodes_no_gold_beliefs`` in the counts; the RL train set is balanced
by y again, not refilled).

Writes under ``{BELIEF_TRAINING_ROOT}/samples/{teacher}/``, for every
student, one file per split, so a call on one split keeps the other:

* ``sft_samples/{train,val}.jsonl`` (and their system prompts,
  ``{train,val}_system_prompts.json``; the format of
  ``samples_prepare.sample_files``): the SFT samples of the split: the
  teacher's good update and score calls (``samples_prepare.samples``, the
  teacher ``shared.belief_teacher`` or --belief-teacher) and one init
  sample per query (its gold beliefs);
* ``rl_episodes/{train,val}.jsonl``: the RL episodes of the split, one row
  per episode ``{dataset, agent_model, qid, y}`` (the split is the
  file's); they are not replayed (no teacher run needed on them);
* ``stats.json``: the teacher, the runs read (retriever, agent backend)
  and per split (``splits``) its datasets and agents (``agent_models``),
  the datasets not built (skipped), the ``samples_prepare`` settings, the
  counts (``sft``, ``rl``: kept, left out by reason; in total and per
  dataset) and the warnings.  A call on another pool or teacher's folder
  starts it over (the files of the other split removed).  The two splits
  must be prepared on the same datasets and agents (``read_samples_stats``).

The rules are ``samples_prepare.rules`` (its docstring states them all).
Stage sft reads the samples, stage rl the episodes
(``load_selected_episodes``), both from the folder of their teacher; both
stop when the runs read (``stats.json``: retriever, agent backend) are not
the config's, the train split was not prepared, the val split was
prepared on other datasets or agents, or a dataset not built then is built
now (``read_samples_stats``), and record the stats in their run.
"""

import contextlib
import json
import logging
import shutil
from collections import Counter
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from data_component.layout import BUILT_DATASETS, TRAINING_SPLITS
from data_component.training_runs.runs import DocumentStore, Episode, built_datasets, dataset_built, find_run, not_built_message
from utils.io import read_jsonl, write_jsonl

from ..shared.config import TRAIN, VAL, RunPaths, TrainingConfig
from ..shared.runs import (
    attach_gold_beliefs, bank_teacher_beliefs, gold_annotated, load_episodes, read_gold_rows, teacher_bank,
)
from .rules import balance_y, episode_drop_reason
from .sample_files import write_sft_samples
from .samples import build_set, replay_all, teacher_ran

TAG = "[stage samples_prepare]"
#: The splits the stage takes (--subset), in the order it runs them.
SPLITS = TRAINING_SPLITS


def _pool(cfg: TrainingConfig) -> Dict[str, Any]:
    """The runs of *cfg* the prepared files were drawn from (the datasets
    and agents are per split, in ``splits``)."""
    return {"retriever": cfg.runs.retriever, "agent_backend": cfg.runs.agent_backend}


def select_rl_train(cfg: TrainingConfig, episodes: List[Episode], warnings: List[str]) -> Tuple[List[Episode], Counter]:
    """The RL train set from the *episodes* of the train split, loaded
    without beliefs: the length rule, then the y balance pooled over every
    dataset (``samples_prepare.rules``), so the stage makes gold beliefs
    only for the episodes kept.  Returns them and the counts; a y side
    left empty is added to *warnings*."""
    counts: Counter = Counter()
    short = []
    for ep in episodes:
        reason = episode_drop_reason(ep, cfg.samples_prepare.rl_max_chain_steps)
        if reason is None:
            short.append(ep)
        else:
            counts[reason] += 1
    kept = balance_y(short, lambda ep: ep.y, seed=f"{cfg.shared.seed}/rl")
    counts["y_balanced_out"] += len(short) - len(kept)
    if short and not kept:
        side = "correct" if short[0].y else "wrong"
        warning = f"no episode: all {len(short)} episodes {side} (the y balance needs both sides)"
        print(f"{TAG} WARNING rl train: {warning}")
        warnings.append(warning)
    kept.sort(key=lambda ep: ep.key)
    return kept, counts


def rl_rows(episodes: List[Episode], counts: Counter) -> List[Dict[str, Any]]:
    """The rows of the RL *episodes* of one split, one per episode;
    *counts* gets the episodes, by y."""
    rows = []
    for ep in episodes:
        counts["episodes"] += 1
        counts["episodes_y1" if ep.y else "episodes_y0"] += 1
        rows.append({"dataset": ep.dataset, "agent_model": ep.agent_model, "qid": ep.qid, "y": ep.y})
    rows.sort(key=lambda r: (r["dataset"], r["agent_model"], r["qid"]))
    return rows


def _output_files(paths: RunPaths) -> List[Any]:
    """The files of a prepared samples folder."""
    d = paths.samples_dir
    return [d / "sft_samples", d / "rl_episodes", paths.samples_stats]


def _start_stats(cfg: TrainingConfig, paths: RunPaths) -> Dict[str, Any]:
    """The stats of the folder to update: the saved ones when they are of
    this pool and teacher; else a new start, the files of the folder
    removed (another pool or teacher)."""
    head = {"belief_teacher": cfg.teacher, **_pool(cfg)}
    if paths.samples_stats.exists():
        stats = json.loads(paths.samples_stats.read_text())
        if all(stats.get(k) == v for k, v in head.items()):
            return stats
    removed = [p for p in _output_files(paths) if p.exists()]
    for p in removed:
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    if removed:
        print(f"{TAG} {paths.samples_dir}: another pool or teacher; removed "
              f"{', '.join(p.name for p in removed)}")
    return {**head, "splits": {}}


def bank_episode_beliefs(cfg: TrainingConfig, episodes: List[Episode], server: "LazyTeacherServer") -> None:
    """The teacher's gold beliefs of the queries of *episodes* not
    banked yet (``runs.bank_teacher_beliefs``: made and banked), on the
    teacher's backend (*server*: the teacher's vLLM server is started only
    when a belief is missing, once for the stage)."""
    missing: Dict[str, Dict[str, str]] = {}
    for dataset in sorted({ep.dataset for ep in episodes}):
        rows = read_gold_rows(dataset, None)   # every row, no beliefs read
        annotated = gold_annotated(dataset)   # gold beliefs are made for the annotated queries only
        queries = {ep.qid: rows[ep.qid]["text"] for ep in episodes if ep.dataset == dataset and ep.qid in annotated}
        bank = teacher_bank(dataset, cfg.teacher)
        # None: never made, or a final failure made with fewer calls than the writer now makes
        # (asked again); a final failure is banked as [] and left out.
        queries = {qid: q for qid, q in queries.items() if bank.lookup(qid, q) is None}
        if queries:
            missing[dataset] = queries
    if not missing:
        return
    server.ensure()
    for dataset, queries in missing.items():
        bank_teacher_beliefs(dataset, cfg.teacher, queries, cfg.samples_prepare.workers, tag=TAG)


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
    print(f"{TAG} the teacher {cfg.teacher}'s beliefs missing")
    with uq_model_server(model, f"{TAG} the teacher {cfg.teacher}:"):
        yield


def _datasets(cfg: TrainingConfig, datasets: Optional[Sequence[str]], not_built: List[str]) -> List[str]:
    """The datasets of the call: *datasets* (each built, else the stage
    stops), or ``runs.training_datasets`` (one not built skipped, its
    warning added to *not_built*)."""
    if datasets is None:
        return built_datasets(cfg.runs.training_datasets, TAG, not_built)
    unknown = sorted(set(datasets) - BUILT_DATASETS)
    if unknown:
        raise SystemExit(f"{TAG} --dataset {unknown}: not training datasets ({sorted(BUILT_DATASETS)})")
    missing = [d for d in datasets if not dataset_built(d)]
    if missing:
        raise SystemExit(f"{TAG} {'; '.join(not_built_message(d) for d in missing)}: "
                         "run its data stages first, or leave it out of --dataset")
    return list(datasets)


def _check_runs(cfg: TrainingConfig, datasets: Sequence[str], splits: Sequence[str],
                agent_models: Sequence[str]) -> None:
    """Stops when an agent of *agent_models* has no run on a split of a
    dataset (stage generate not run): the pool would miss it silently."""
    runs = cfg.runs
    missing = [f"{d}/{s}/{a}" for s in splits for d in datasets for a in agent_models
               if find_run(cfg.inference_output, d, s, runs.retriever, a, runs.agent_backend) is None]
    if missing:
        raise SystemExit(f"{TAG} no run (retriever {runs.retriever}, agent backend {runs.agent_backend}) "
                         f"for {', '.join(missing)}: run create_training_data.py --stage generate (and --stage "
                         "teacher) on them, or leave the agent out of --agent-model")


def run_samples_prepare(cfg: TrainingConfig, datasets: Optional[Sequence[str]] = None,
                        splits: Optional[Sequence[str]] = None, agent_models: Sequence[str] = ("oss_20b",)) -> None:
    """Stage samples_prepare on *datasets* (None: ``runs.training_datasets``),
    *splits* (None: all of ``SPLITS``) and *agent_models* (pooled; the
    agents stages sft and rl train on)."""
    runs = cfg.runs
    unknown = sorted(set(splits or []) - set(SPLITS))
    if unknown:
        raise SystemExit(f"{TAG} --subset {unknown}: not training splits ({list(SPLITS)})")
    splits = [s for s in SPLITS if s in (splits or SPLITS)]
    paths = RunPaths(teacher=cfg.teacher)
    settings = cfg.to_dict()["samples_prepare"]
    not_built: List[str] = []
    asked = datasets
    datasets = _datasets(cfg, datasets, not_built)
    # The datasets of runs.training_datasets skipped (not built); none for a --dataset list.
    skipped = [] if asked is not None else [d for d in runs.training_datasets if d not in datasets]
    agent_models = list(agent_models)
    if not agent_models:
        raise SystemExit(f"{TAG} no agent: pass --agent-model")
    print(f"{TAG} teacher {cfg.teacher}; datasets {datasets}; splits {splits}; agents {agent_models}; "
          f"settings {json.dumps(settings)}; output {paths.samples_dir}")
    _check_runs(cfg, datasets, splits, agent_models)
    stats = _start_stats(cfg, paths)

    # Each split's episodes, read once, without beliefs.
    loaded = {split: load_episodes(cfg.inference_output, datasets, split, agent_models,
                                   runs.retriever, None, runs.agent_backend, tag=TAG)
              for split in splits}
    rl_warnings: Dict[str, List[str]] = {split: list(not_built) for split in splits}
    rl_counts: Dict[str, Counter] = {split: Counter() for split in splits}
    # The RL episodes: the train set selected (no belief needed), the val set whole.
    rl_selected = dict(loaded)
    if TRAIN in splits:
        rl_selected[TRAIN], rl_counts[TRAIN] = select_rl_train(cfg, loaded[TRAIN], rl_warnings[TRAIN])
    # The SFT episodes: the ones the teacher ran on.
    taught: Dict[str, List[Episode]] = {}
    untaught: Dict[str, Dict[str, Counter]] = {}
    for split in splits:
        taught[split], untaught[split] = teacher_ran(loaded[split], cfg.teacher)

    # The teacher's server, started only if a gold belief is missing.
    sft_episodes: Dict[str, List[Episode]] = {}
    rl_episodes: Dict[str, List[Episode]] = {}
    sft_no_gold: Dict[str, Counter] = {}
    rl_no_gold: Dict[str, Counter] = {}
    with LazyTeacherServer(cfg) as server:
        # The gold beliefs no teacher run made: those of the RL episodes kept
        # (the teacher may have run on part of a split, --limit).
        bank_episode_beliefs(cfg, [ep for split in splits for ep in rl_selected[split]], server)
        for split in splits:
            sft_episodes[split], sft_no_gold[split] = attach_gold_beliefs(taught[split], cfg.teacher,
                                                                          tag=f"{TAG} {split} sft:")
            rl_episodes[split], rl_no_gold[split] = attach_gold_beliefs(rl_selected[split], cfg.teacher,
                                                                        tag=f"{TAG} {split} rl:")
    if TRAIN in splits and rl_no_gold[TRAIN]:
        # The episodes without gold beliefs unbalance the RL train set: balance it again.
        rebalanced = balance_y(rl_episodes[TRAIN], lambda ep: ep.y, seed=f"{cfg.shared.seed}/rl/gold")
        rl_counts[TRAIN]["y_balanced_out"] += len(rl_episodes[TRAIN]) - len(rebalanced)
        rl_episodes[TRAIN] = sorted(rebalanced, key=lambda ep: ep.key)

    # The belief model logs each replayed episode's beliefs at INFO, one line per episode over the bar.
    logging.getLogger("uncertainty_quantification.methods.belief_model").setLevel(logging.WARNING)
    store = DocumentStore()
    for split in splits:
        entry: Dict[str, Any] = {"datasets": datasets, "agent_models": agent_models, "not_built": skipped,
                                 "samples_prepare": settings}
        # The SFT samples.
        replayed = replay_all(cfg, sft_episodes[split], store, desc=f"{TAG} replay {split}")
        samples, counts = build_set(cfg, split, sft_episodes[split], replayed)
        for dataset in sorted(set(untaught[split]) | set(sft_no_gold[split])):
            left_out = dict(untaught[split].get(dataset, {}))
            if sft_no_gold[split][dataset]:
                left_out["no_gold_beliefs"] = sft_no_gold[split][dataset]
            for reason, n in left_out.items():
                key = f"episodes_{reason}"
                counts["by_dataset"].setdefault(dataset, {})[key] = n
                counts["total"][key] = counts["total"].get(key, 0) + n
        counts["total"] = dict(sorted(counts["total"].items()))
        counts["warnings"] = list(not_built) + counts["warnings"]
        path = paths.sft_samples(split)
        write_sft_samples(path, samples)
        print(f"{TAG} wrote {len(samples)} SFT samples to {path}")
        entry["sft"] = counts
        # The RL episodes.
        c = rl_counts[split]
        c["episodes_no_gold_beliefs"] += sum(rl_no_gold[split].values())
        rows = rl_rows(rl_episodes[split], c)
        path = paths.rl_episodes(split)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(path, rows)
        entry["rl"] = {**dict(sorted(c.items())), "warnings": rl_warnings[split]}
        print(f"{TAG} rl {split}: {entry['rl']}")
        print(f"{TAG} wrote {len(rows)} RL episodes to {path}")
        stats["splits"][split] = entry
    paths.samples_stats.write_text(json.dumps(stats, indent=2) + "\n")
    print(f"{TAG} counts in {paths.samples_stats}")


def read_samples_stats(cfg: TrainingConfig, paths: RunPaths, tag: str) -> Dict[str, Any]:
    """``samples/{teacher}/stats.json``; stops when stage samples_prepare
    has not run on the train split, or read other runs than *cfg*'s
    (retriever, agent backend) or ran with another teacher, or skipped a
    dataset that is built now, or when the val split was prepared on other
    datasets or agents than the train split (its samples or episodes would
    validate another mix).  The datasets and agents of each split are
    printed (the agents are the ones trained on), and the datasets skipped
    as warnings."""
    if not paths.samples_stats.exists():
        raise SystemExit(f"{tag} {paths.samples_stats} not found: run --stage samples_prepare first")
    stats = json.loads(paths.samples_stats.read_text())
    pool = {**_pool(cfg), "belief_teacher": cfg.teacher}
    changed = {k: (stats.get(k), v) for k, v in pool.items() if stats.get(k) != v}
    if changed:
        details = "; ".join(f"{k}: prepared {old}, config {new}" for k, (old, new) in changed.items())
        raise SystemExit(f"{tag} the prepared samples are of other runs ({details}): run --stage samples_prepare again")
    if TRAIN not in stats["splits"]:
        raise SystemExit(f"{tag} stage samples_prepare has not run on the {TRAIN} split: run --stage "
                         f"samples_prepare --subset {TRAIN}")
    train, val = stats["splits"][TRAIN], stats["splits"].get(VAL)
    for key, flag in (("datasets", "--dataset"), ("agent_models", "--agent-model")):
        if val is not None and sorted(train[key]) != sorted(val[key]):
            raise SystemExit(f"{tag} {TRAIN} was prepared on {key} {train[key]}, {VAL} on {val[key]}: "
                             f"run --stage samples_prepare on the same {flag}")
    for split, entry in stats["splits"].items():
        built_now = [d for d in entry.get("not_built", []) if dataset_built(d)]
        if built_now:
            raise SystemExit(f"{tag} {split}: {built_now} were not built when stage samples_prepare ran and are "
                             "now: run --stage samples_prepare again")
        print(f"{tag} prepared {split}: datasets {entry.get('datasets')}; agents {entry.get('agent_models')}")
        for dataset in entry.get("not_built", []):
            print(f"{tag} WARNING {split}: {dataset} not built yet, not in the prepared samples")
    return stats


def load_selected_episodes(cfg: TrainingConfig, paths: RunPaths, split: str, tag: str) -> List[Episode]:
    """The RL episodes of *split* (train or val) that stage samples_prepare
    kept (none when the split was not prepared); the ones whose run no
    longer has them, or whose answer was judged again since (another y),
    are reported and left out."""
    path = paths.rl_episodes(split)
    if not path.exists():
        print(f"{tag} no {path}: no episode")
        return []
    rows = read_jsonl(path)
    wanted = {f"{r['dataset']}/{split}/{r['agent_model']}/{r['qid']}": r["y"] for r in rows}
    datasets = sorted({r["dataset"] for r in rows})
    agent_models = sorted({r["agent_model"] for r in rows})   # the agents stage samples_prepare took
    loaded = load_episodes(cfg.inference_output, datasets, split, agent_models, cfg.runs.retriever,
                           cfg.teacher, cfg.runs.agent_backend, tag=tag, wanted=set(wanted))
    episodes = [ep for ep in loaded if ep.y == wanted[ep.key]]
    missing, rejudged = len(wanted) - len(loaded), len(loaded) - len(episodes)
    if missing or rejudged:
        print(f"{tag} left out {missing} prepared episodes no longer in their runs and {rejudged} judged again "
              "since; run --stage samples_prepare again")
    return episodes
