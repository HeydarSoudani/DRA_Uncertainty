"""Stage filter: what the training stages train on (CPU; a vLLM teacher's
server on the job's GPUs only while it makes beliefs not banked yet).

Each split's episodes are read once, without beliefs (finished, judged,
answered).  The RL train set is selected first (the length rule, then
the y balance), as it needs no beliefs.  Then the stage makes the
teacher's beliefs no uq run made (``runs.bank_teacher_beliefs``, the
LLM calls of the teacher; banked ones are read, so a rerun makes only
the missing ones):

* the gold beliefs of the RL train episodes kept and of the val
  episodes: the rl split has no teacher run, and the val one may have
  run on part of its queries (``--limit``);
* the teacher's silver init beliefs (from the question alone) of the
  queries of the sft and val episodes of ``filter.sft_init_datasets``,
  the targets of the init samples.

Every episode then takes its gold beliefs from the bank
(``runs.attach_gold_beliefs``); one without them is left out
(``no_gold_beliefs`` in the counts; the RL train set is not refilled).

Writes under ``{BELIEF_TRAINING_ROOT}/filter/{teacher}/``, for every student:

* ``sft_samples.jsonl``: the SFT samples of the train (sft) and val sets,
  from the teacher's replies (``filtering.samples``, the teacher
  ``shared.belief_teacher`` or --belief-teacher; its stage teacher must have run);
* ``rl_episodes.jsonl``: the RL episodes of the train (rl) and val sets,
  one row per episode ``{set, dataset, split, agent_model, qid, y}``;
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

import contextlib
import json
from collections import Counter
from typing import Any, Dict, Iterator, List, Tuple

from utils.io import read_jsonl, write_jsonl

from ..shared.config import RunPaths, TrainingConfig
from ..shared.runs import (
    Episode, attach_gold_beliefs, bank_teacher_beliefs, built_datasets, dataset_built, gold_annotated, load_episodes,
    read_gold_rows, teacher_bank,
)
from .rules import balance_y, episode_drop_reason
from .samples import SETS, build_samples

#: The split of each RL episode set.
RL_SETS = {"train": "rl", "val": "val"}


def _pool(cfg: TrainingConfig) -> Dict[str, Any]:
    """The episode pool of *cfg*: what the filtered files were drawn from."""
    sh = cfg.shared
    return {"training_datasets": list(sh.training_datasets), "agent_models": list(sh.agent_models),
            "retriever": sh.retriever, "agent_backend": sh.agent_backend}


#: A pool key missing from the stats of an older stage filter: its value then
#: (every trajectory before 2026-12-04 ran on the API).
_POOL_DEFAULTS = {"agent_backend": "api"}


def select_rl_train(cfg: TrainingConfig, episodes: List[Episode], warnings: List[str]) -> Tuple[List[Episode], Counter]:
    """The RL train set (the rl split) from *episodes*, loaded without
    beliefs: the length rule, then the y balance per dataset
    (``filtering.rules``), so stage filter makes gold beliefs only for the
    episodes kept.  Returns them and the counts; a dataset left out is
    added to *warnings*."""
    counts: Counter = Counter()
    short = []
    for ep in episodes:
        reason = episode_drop_reason(ep, cfg.filter.rl_max_chain_steps)
        if reason is None:
            short.append(ep)
        else:
            counts[reason] += 1
    kept: List[Episode] = []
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
    return kept, counts


def write_rl_episodes(paths: RunPaths, sets: Dict[str, List[Episode]], counts: Dict[str, Counter],
                      warnings: List[str]) -> Dict[str, Any]:
    """``filter/{teacher}/rl_episodes.jsonl``: the RL episodes of each set
    of *sets* (``RL_SETS``, selected and with gold beliefs); *counts*: the
    ones left out per set so far.  Returns the counts of each set and
    *warnings*."""
    rows: List[Dict[str, Any]] = []
    all_counts: Dict[str, Any] = {}
    for set_name, split in RL_SETS.items():
        set_counts = Counter(counts.get(set_name, {}))
        for ep in sets[set_name]:
            set_counts["episodes"] += 1
            set_counts["episodes_y1" if ep.y else "episodes_y0"] += 1
            rows.append({"set": set_name, "dataset": ep.dataset, "split": ep.split,
                         "agent_model": ep.agent_model, "qid": ep.qid, "y": ep.y})
        all_counts[set_name] = dict(sorted(set_counts.items()))
        print(f"[stage filter] rl {set_name} ({split}): {all_counts[set_name]}")
    all_counts["warnings"] = list(warnings)
    paths.filter_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(paths.rl_episodes, rows)
    print(f"[stage filter] wrote {len(rows)} RL episodes to {paths.rl_episodes}")
    return all_counts


def bank_episode_beliefs(cfg: TrainingConfig, kind: str, episodes: List[Episode],
                         server: "LazyTeacherServer") -> None:
    """The teacher's beliefs of *kind* of the queries of *episodes* not
    banked yet (``runs.bank_teacher_beliefs``: made and banked), on the
    teacher's backend (*server*: the teacher's vLLM server is started only
    when a belief is missing, once for the stage)."""
    from indexing_corpus_dataset.shared.layout import GOLD_BELIEFS

    missing: Dict[str, Dict[str, str]] = {}
    for dataset in sorted({ep.dataset for ep in episodes}):
        rows = read_gold_rows(dataset, None)   # every row, no beliefs read
        queries = {ep.qid: rows[ep.qid]["text"] for ep in episodes if ep.dataset == dataset}
        if kind == GOLD_BELIEFS:   # gold beliefs are made for the annotated queries only
            annotated = gold_annotated(dataset)
            queries = {qid: q for qid, q in queries.items() if qid in annotated}
        bank = teacher_bank(dataset, cfg.teacher, kind)
        queries = {qid: q for qid, q in queries.items() if not bank.lookup(qid, q)}
        if queries:
            missing[dataset] = queries
    if not missing:
        return
    server.ensure()
    for dataset, queries in missing.items():
        bank_teacher_beliefs(dataset, cfg.teacher, kind, queries, cfg.filter.workers, tag="[stage filter]")


class LazyTeacherServer:
    """The teacher's server (:func:`teacher_server`), started at the first
    :meth:`ensure` inside the ``with`` block and stopped at its end, so the
    gold and the silver beliefs share one server."""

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
    (``shared.teacher_backend`` vllm: ``pipeline.resources.serve_uq_model``);
    nothing for an OpenRouter teacher or one at ``$UQ_VLLM_API_BASE``."""
    from uncertainty_quantification.shared.uq_llm import UQ_API_BASE_ENV, external_server, local_api_base
    from utils.models import resolve_uq_model

    model = resolve_uq_model(cfg.shared.belief_teacher, cfg.shared.teacher_backend)
    if not model.startswith("vllm/"):
        yield
        return
    if external_server():
        print(f"[stage filter] the teacher {cfg.teacher} at ${UQ_API_BASE_ENV} ({local_api_base(model)}): "
              "no server started")
        yield
        return
    from pipeline.resources import serve_uq_model
    print(f"[stage filter] the teacher {cfg.teacher}'s beliefs missing: starting its vLLM server")
    with serve_uq_model(model):
        yield


def run_filter(cfg: TrainingConfig) -> None:
    from indexing_corpus_dataset.shared.layout import GOLD_BELIEFS, SILVER_BELIEFS

    sh = cfg.shared
    paths = RunPaths(teacher=cfg.teacher)
    settings = cfg.to_dict()["filter"]
    print(f"[stage filter] teacher {cfg.teacher}; settings {json.dumps(settings)}; output {paths.filter_dir}")
    not_built: List[str] = []
    datasets = built_datasets(sh.training_datasets, "[stage filter]", not_built)
    # Each split's episodes, read once, without beliefs.
    splits = sorted(set(SETS.values()) | set(RL_SETS.values()))
    loaded = {split: load_episodes(cfg.inference_output, datasets, split, sh.agent_models,
                                   sh.retriever, None, cfg.shared.agent_backend, tag="[stage filter]")
              for split in splits}
    rl_warnings = list(not_built)
    rl_train, rl_train_counts = select_rl_train(cfg, loaded[RL_SETS["train"]], rl_warnings)
    rl_loaded = {"train": rl_train, "val": loaded[RL_SETS["val"]]}

    # One teacher server (if any belief is missing) for the gold and the
    # silver beliefs.
    with LazyTeacherServer(cfg) as server:
        # The gold beliefs no teacher run made: the rl train episodes kept and
        # the val ones (the teacher may have run on part of them, --limit).
        bank_episode_beliefs(cfg, GOLD_BELIEFS, [ep for split in ("train", "val") for ep in rl_loaded[split]],
                             server)
        no_gold: Dict[str, Counter] = {}
        episodes: Dict[str, List[Episode]] = {}
        for split in sorted(set(SETS.values())):
            episodes[split], no_gold[split] = attach_gold_beliefs(loaded[split], cfg.teacher,
                                                                  tag=f"[stage filter] {split}:")
        rl_sets: Dict[str, List[Episode]] = {}
        rl_counts: Dict[str, Counter] = {"train": rl_train_counts}
        for set_name, split in RL_SETS.items():
            if split in episodes:
                rl_sets[set_name] = episodes[split]
                rl_counts.setdefault(set_name, Counter())["no_gold_beliefs"] += sum(no_gold[split].values())
            else:
                rl_sets[set_name], dropped = attach_gold_beliefs(rl_loaded[set_name], cfg.teacher,
                                                                 tag=f"[stage filter] {split}:")
                rl_counts.setdefault(set_name, Counter())["no_gold_beliefs"] += sum(dropped.values())

        # The teacher's silver init beliefs (the targets of the init samples)
        # of the queries of the SFT sets' episodes.
        init_datasets = set(cfg.filter.sft_init_datasets)
        bank_episode_beliefs(cfg, SILVER_BELIEFS, [ep for split in SETS.values() for ep in episodes[split]
                                                   if ep.dataset in init_datasets], server)

    sft_counts = build_samples(cfg, paths, episodes, datasets, not_built)
    for set_name, split in SETS.items():
        sft_counts[set_name] = dict(sorted({**sft_counts[set_name],
                                            "episodes_no_gold_beliefs": sum(no_gold[split].values())}.items()))
    rl_out = write_rl_episodes(paths, rl_sets, rl_counts, rl_warnings)
    stats = {"belief_teacher": cfg.teacher, **_pool(cfg),
             "not_built": [d for d in sh.training_datasets if d not in datasets],
             "filter": settings, "sft": sft_counts, "rl": rl_out}
    paths.filter_stats.write_text(json.dumps(stats, indent=2) + "\n")
    print(f"[stage filter] counts in {paths.filter_stats}")


def read_filter_stats(cfg: TrainingConfig, paths: RunPaths, tag: str) -> Dict[str, Any]:
    """``filter/{teacher}/stats.json``; stops when stage filter has not
    run, or ran on another pool than *cfg*'s (training datasets, agents,
    retriever, agent backend) or with another teacher, or skipped a dataset that is built
    now.  The datasets it skipped are printed as warnings."""
    if not paths.filter_stats.exists():
        raise SystemExit(f"{tag} {paths.filter_stats} not found: run --stage filter first")
    stats = json.loads(paths.filter_stats.read_text())
    pool = {**_pool(cfg), "belief_teacher": cfg.teacher}
    changed = {k: (stats.get(k, _POOL_DEFAULTS.get(k)), v) for k, v in pool.items()
               if stats.get(k, _POOL_DEFAULTS.get(k)) != v}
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
    wanted = {f"{r['dataset']}/{r['split']}/{r['agent_model']}/{r['qid']}": r["y"] for r in rows}
    sh = cfg.shared
    datasets = [d for d in sh.training_datasets if any(r["dataset"] == d for r in rows)]
    loaded = load_episodes(cfg.inference_output, datasets, RL_SETS[set_name], sh.agent_models, sh.retriever,
                           cfg.teacher, cfg.shared.agent_backend, tag=tag, wanted=set(wanted))
    episodes = [ep for ep in loaded if ep.y == wanted[ep.key]]
    missing, rejudged = len(wanted) - len(loaded), len(loaded) - len(episodes)
    if missing or rejudged:
        print(f"{tag} left out {missing} filtered episodes no longer in their runs and {rejudged} judged again "
              "since; run --stage filter again")
    return episodes
