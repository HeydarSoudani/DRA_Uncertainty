"""The SFT samples (stage filter): the teacher's calls on the sft (train) and
val (validation) splits, as (messages, reply) pairs.

**Update and final score.**  The teacher's beliefs of an episode (its
line of ``uq/belief_model/{teacher}_gold/queries.jsonl`` of the generated run and
its detail file ``queries/{qid}.jsonl``, joined by
``utils.run_files.read_uq_query``; written by stage teacher: dra_inference's
uq stage, ``--uq-method belief_model``) are
replayed through
the belief model (``chain.run_chain`` with a ``ReplayClient``): each call
gets the teacher's saved reply, so the prompts are the belief model's own,
byte for byte.  The replay is checked against the saved file (the same
calls, the same belief after every step, the same s_T); an episode whose
replay differs gives no sample (``replay_mismatch``).  The saved file
keeps a call's last reply only: a call whose reply came from a parse
retry (a ``parse (attempt k)`` error in its record) was answered to the
retry prompt, not to the first one, so it gives no sample (``retried``).
The rules of ``filtering.rules`` then apply: a call is a sample when it
is clean (rule 1), and on the train set the episodes are balanced per
dataset by y and the band of the teacher's final WEP (rules 2 and 3).
The train set's grid is built from the teacher's final WEP as its file
records it, before any replay; then only the episodes picked are
replayed, and one whose replay differs is replaced by the next one of
its cell.

**Init.**  On the datasets of ``filter.sft_init_datasets``, one sample per query
of the split, outside the grid: the init prompt of the dataset (its shape
and cap) and the teacher's silver init beliefs (from the question alone,
banked by stage filter for the queries of the sft and val episodes,
``runs.read_gold_rows`` with kind silver) as the
reply, in the prompt example's layout.  The gold beliefs are made from
the facts, which the init call never sees, so they are no init targets.
A query with more beliefs than the prompt's cap gives none.

Each sample: ``{set, task, dataset, split, agent_model, qid, step,
messages, completion, y}`` (``set``: train or val; ``task``: init, update
or score).
"""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from utils.io import write_jsonl

from ..shared.chain import INIT, SCORE, UPDATE, ReplayClient, init_source, run_chain
from ..shared.config import RunPaths, TrainingConfig
from indexing_corpus_dataset.shared.layout import GOLD_BELIEFS

from ..shared.inference import belief_schema_version, belief_uq_run
from ..shared.reward import score_probability, step_passes
from ..shared.runs import DocumentStore, Episode, read_gold_rows
from .rules import band_of, calibrated_grid, grid_warnings, unclean_issues

#: The split of each sample set.
SETS = {"train": "sft", "val": "val"}


def _same(a: Any, b: Any) -> bool:
    from utils.run_files.uq import clean_record

    return json.dumps(clean_record(a), sort_keys=True) == json.dumps(clean_record(b), sort_keys=True)


class Replayed(NamedTuple):
    """A replayed episode."""
    episode: Episode
    samples: List[Dict[str, Any]]
    outcome: str            # ``ok`` or why it gave no sample
    wep: Optional[str]      # the teacher's final WEP (None: its score failed)


@lru_cache(maxsize=None)
def _teacher_run(run_dir: Path, teacher: str, dataset: str) -> Optional[Dict[str, Any]]:
    """``{qid: UQQuery}`` of the teacher's belief run in *run_dir* (its
    summary lines, read once); None when it was saved with another schema
    (``run_config.json``)."""
    from utils.run_files import load_uq_queries
    from utils.run_files.run_config import read_run_config, uq_config_of

    run = belief_uq_run(teacher, dataset, GOLD_BELIEFS)
    if (uq_config_of(read_run_config(run_dir), run) or {}).get("schema_version") != belief_schema_version():
        return None
    return load_uq_queries(run_dir, run)


def _read_teacher(episode: Episode, teacher: str):
    """``(outcome, steps, final)`` of the teacher's belief records of
    *episode* (outcome ``ok``, else why they are not usable)."""
    from utils.run_files import read_uq_query

    queries = _teacher_run(Path(episode.run_dir), teacher, episode.dataset)
    if queries is None:
        return "teacher_belief_old_schema", [], None
    query = queries.get(episode.qid)
    if query is None:
        return "no_teacher_belief", [], None
    _, steps, final = read_uq_query(episode.run_dir, belief_uq_run(teacher, episode.dataset, GOLD_BELIEFS), episode.qid, query)
    return "ok", steps, final


def _final_wep(final: Optional[Dict[str, Any]]) -> Optional[str]:
    return ((final or {}).get("final_score") or {}).get("status")


def teacher_wep(episode: Episode, teacher: str) -> Tuple[str, Optional[str]]:
    """``(outcome, wep)``: the teacher's final WEP of *episode* as its
    belief file records it (None: its score failed), without a replay."""
    outcome, _, final = _read_teacher(episode, teacher)
    return outcome, _final_wep(final) if outcome == "ok" else None


def _retried(record: Optional[Dict[str, Any]]) -> bool:
    """The saved reply of a call came from a parse retry (``repair.complete_with_repair``)."""
    return any(str(e).startswith("parse") for e in (record or {}).get("errors") or [])


def replay_teacher(episode: Episode, store: DocumentStore, teacher: str) -> Replayed:
    """The samples of one episode (rule 1: a call that is no sample is
    marked ``drop`` with the reason), its outcome and the teacher's final WEP."""
    outcome, steps, final = _read_teacher(episode, teacher)
    if outcome != "ok":
        return Replayed(episode, [], outcome, None)
    replies = {(UPDATE, s["iteration"]): s["reply"] for s in steps if s.get("called") and s.get("reply") is not None}
    if final is not None and final.get("reply") is not None:
        replies[(SCORE, final["iteration"])] = final["reply"]
    client = ReplayClient(replies)
    result = run_chain(episode, client, store)
    if result.error is not None or client.unexpected or len(result.steps) != len(steps):
        return Replayed(episode, [], "replay_mismatch", None)
    for got, saved in zip(result.steps, steps):
        if got["called"] != saved.get("called") or not _same(got["beliefs"], saved.get("beliefs")):
            return Replayed(episode, [], "replay_mismatch", None)
    if (final or {}).get("certainty") != (result.final or {}).get("certainty"):
        return Replayed(episode, [], "replay_mismatch", None)

    base = {"dataset": episode.dataset, "split": episode.split, "agent_model": episode.agent_model,
            "qid": episode.qid, "y": episode.y}
    samples = []
    for call in client.calls:
        if call.attempt != 1:
            continue
        drop: Dict[str, Any] = {}
        if call.kind == UPDATE:
            record = result.steps[call.step - 1]
            unclean = unclean_issues(record)
            if not step_passes(record):
                drop = {"drop": "gate_failed"}
            elif _retried(steps[call.step - 1]):
                drop = {"drop": "retried"}
            elif unclean:
                drop = {"drop": "unclean", "codes": unclean}
        elif call.kind == SCORE:
            if score_probability(call.reply) is None:
                drop = {"drop": "gate_failed"}
            elif _retried(final):
                drop = {"drop": "retried"}
        else:
            continue
        if drop:
            samples.append({"task": call.kind, **drop})
        else:
            samples.append({**base, "task": call.kind, "step": call.step, "messages": call.messages,
                            "completion": call.reply})
    return Replayed(episode, samples, "ok", _final_wep(final))


def init_completion(beliefs: List[Dict[str, Any]]) -> str:
    """The beliefs as the init reply, in the layout of the init
    prompt's example (one belief per line)."""
    items = ",\n".join("    " + json.dumps({"id": c["id"], "text": c["text"]}, ensure_ascii=False) for c in beliefs)
    return "{\n  \"beliefs\": [\n" + items + "\n  ]\n}"


def init_samples(dataset: str, split: str, teacher: str, counts: Counter) -> List[Dict[str, Any]]:
    """The init samples of *dataset*'s *split*: the teacher's silver init
    beliefs of each query as the reply of the init prompt."""
    from indexing_corpus_dataset.shared.layout import DATASET_SPECS, SILVER_BELIEFS

    cap = DATASET_SPECS[dataset].max_beliefs
    source = init_source(dataset, None)
    out = []
    for qid, row in read_gold_rows(dataset, teacher, SILVER_BELIEFS).items():
        if row.get("split") != split:
            continue
        if cap is not None and len(row["beliefs"]) > cap:
            counts["init_over_cap"] += 1
            continue
        out.append({"dataset": dataset, "split": split, "agent_model": None, "qid": qid, "y": None,
                    "task": INIT, "step": None, "messages": source.messages(row["text"]),
                    "completion": init_completion(row["beliefs"])})
    return out


def select_train_episodes(cfg: TrainingConfig, episodes: List[Episode], store: DocumentStore,
                          pool: ThreadPoolExecutor, counts: Counter) -> Tuple[List[Replayed], Dict[str, Any]]:
    """Rules 2 and 3 on the train set: per dataset, the calibrated grid
    (``filter.band_cap`` of the dataset, ``shared.seed``) from the
    teacher's final WEP in its files, then the replay of the episodes
    picked, each one that gives no sample replaced by the next one of its
    cell; returns the episodes taken (replayed) and the grid of each dataset."""
    teacher = cfg.teacher
    by_dataset: Dict[str, Dict[Tuple[str, bool], List[Episode]]] = {}
    for ep, (outcome, wep) in zip(episodes, pool.map(lambda ep: teacher_wep(ep, teacher), episodes)):
        if outcome != "ok":
            counts[f"episodes_{outcome}"] += 1
            continue
        band = band_of(wep)
        if band is None:
            counts["episodes_no_teacher_score"] += 1
            continue
        by_dataset.setdefault(ep.dataset, {}).setdefault((band, ep.y), []).append(ep)

    replayed_count = [0]

    def take(items: List[Episode], n: int) -> List[Replayed]:
        got: List[Replayed] = []
        k = 0
        while len(got) < n and k < len(items):
            batch = items[k:k + n - len(got)]
            k += len(batch)
            replayed_count[0] += len(batch)
            for item in pool.map(lambda ep: replay_teacher(ep, store, teacher), batch):
                counts[f"episodes_{item.outcome}"] += 1
                if item.outcome == "ok":
                    got.append(item)
        return got

    taken: List[Replayed] = []
    grids: Dict[str, Any] = {}
    for dataset, cells in sorted(by_dataset.items()):
        cap = cfg.filter.band_cap.get(dataset)
        replayed_count[0] = 0
        got, grid = calibrated_grid(cells, cap, seed=f"{cfg.shared.seed}/{dataset}", take=take)
        grids[dataset] = {"band_cap": cap, **grid}
        counts["episodes_balanced_out"] += sum(len(v) for v in cells.values()) - replayed_count[0]
        taken += got
    taken.sort(key=lambda item: item.episode.key)
    counts["episodes_taken"] = len(taken)
    return taken, grids


def build_samples(cfg: TrainingConfig, paths: RunPaths, episodes: Dict[str, List[Episode]],
                  datasets: List[str], warnings: List[str]) -> Dict[str, Any]:
    """``filter/{teacher}/sft_samples.jsonl``: the samples of the train and
    val sets from *episodes* (by split; the teacher ``shared.belief_teacher``,
    replayed on ``filter.workers`` threads); *datasets*: the built training
    datasets (the init samples' ones among them), *warnings*: the ones
    already found (the datasets not built).  Returns the counts of each
    set, the train set's grid and the warnings."""
    teacher = cfg.teacher
    store = DocumentStore()
    rows: List[Dict[str, Any]] = []
    out: Dict[str, Any] = {}
    for set_name, split in SETS.items():
        counts: Counter = Counter()
        with ThreadPoolExecutor(max_workers=cfg.filter.workers) as pool:
            if set_name == "train":
                ok, out["train_grid"] = select_train_episodes(cfg, episodes[split], store, pool, counts)
            else:
                ok = []
                for item in pool.map(lambda ep: replay_teacher(ep, store, teacher), episodes[split]):
                    counts[f"episodes_{item.outcome}"] += 1
                    if item.outcome == "ok":
                        ok.append(item)
        for item in ok:
            for s in item.samples:
                reason = s.pop("drop", None)
                if reason is None:
                    counts[f"{s['task']}_samples"] += 1
                    rows.append({"set": set_name, **s})
                    continue
                counts[f"{s['task']}_{reason}"] += 1
                for code in s.get("codes", []):
                    counts[f"unclean_{code}"] += 1
        for dataset in [d for d in cfg.filter.sft_init_datasets if d in datasets]:
            for s in init_samples(dataset, split, teacher, counts):
                counts["init_samples"] += 1
                rows.append({"set": set_name, **s})
        y_counts = Counter(s["y"] for s in rows if s["set"] == set_name and s["task"] == SCORE)
        counts["score_samples_y1"] = y_counts.get(True, 0)
        counts["score_samples_y0"] = y_counts.get(False, 0)
        out[set_name] = dict(sorted(counts.items()))
        print(f"[stage filter] sft {set_name} ({split}): {out[set_name]}")
    for dataset, grid in out.get("train_grid", {}).items():
        print(f"[stage filter] sft train grid {dataset}: {json.dumps(grid)}")
    grid_found = [w for dataset, grid in out.get("train_grid", {}).items() for w in grid_warnings(dataset, grid)]
    for w in grid_found:
        print(f"[stage filter] WARNING sft train grid: {w}")
    out["warnings"] = list(warnings) + grid_found
    paths.filter_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(paths.sft_samples, rows)
    print(f"[stage filter] wrote {len(rows)} SFT samples to {paths.sft_samples}")
    return out
