"""The SFT samples (stage filter): the teacher's good calls on the sft (train)
and val (validation) splits, as (messages, reply) pairs, for one student
trained on the three calls of the belief model (init, update, score).

**Update and final score.**  The teacher's beliefs of an episode (its
line of ``uq/belief_model/{teacher}_gold/queries.jsonl`` of the generated run and
its detail file ``queries/{qid}.jsonl``, joined by
``utils.run_files.read_uq_query``; written by stage teacher: dra_inference's
uq stage, ``--uq-method belief_model``, from the gold beliefs) are
replayed through the belief model (``chain.run_chain`` with a
``ReplayClient``): each call gets the teacher's saved reply, so the
prompts are the belief model's own, byte for byte.  The replay is checked
against the saved file (the same calls, the same belief after every step,
the same s_T); an episode whose replay differs gives no sample
(``replay_mismatch``).  The saved file keeps a call's last reply only: a
call whose reply came from a parse retry (a ``parse (attempt k)`` error in
its record) was answered to the retry prompt, not to the first one, so it
gives no sample (``retried``).  The replayed steps are labelled against
the gold documents of the dataset's qrels at the run's
``min_relevance_score`` (``evaluation.uq.belief_model.step_labels``, the
labels of the evidence uptake), then the rules of ``filtering.rules``
keep the good calls: clean, good updates up to the first bad one, a score
whose band agrees with y on a chain without a cut, and on the train set
the score samples balanced by y per dataset.

**Init.**  One sample per query of the split's episodes (each query once,
whatever its agents): the init prompt of the dataset (its shape and cap;
the question only, as at inference) and the query's gold beliefs (made
from the facts with the init prompt, in the query's wording, the beliefs
every chain starts from) as the reply, in the prompt example's layout.  A
query with more gold beliefs than the prompt's cap gives none
(``init_over_cap``).

Each sample: ``{set, task, dataset, split, agent_model, qid, step,
messages, completion, y}`` (``set``: train or val; ``task``: init, update
or score; a score sample also has ``wep``).
"""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

from utils.io import write_jsonl

from ..shared.chain import INIT, SCORE, UPDATE, ReplayClient, init_source, run_chain
from ..shared.config import RunPaths, TrainingConfig
from indexing_corpus_dataset.shared.layout import GOLD_BELIEFS

from ..shared.inference import belief_schema_version, belief_uq_run
from ..shared.reward import score_probability, step_passes
from ..shared.runs import DocumentStore, Episode
from .rules import balance_y, score_drop_reason, unclean_issues, update_drop_reason

#: The split of each sample set.
SETS = {"train": "sft", "val": "val"}
#: The call kinds, in the order of the stats.
TASKS = (INIT, UPDATE, SCORE)


def _same(a: Any, b: Any) -> bool:
    from utils.run_files.uq import clean_record

    return json.dumps(clean_record(a), sort_keys=True) == json.dumps(clean_record(b), sort_keys=True)


class Replayed(NamedTuple):
    """A replayed episode."""
    episode: Episode
    samples: List[Dict[str, Any]]
    outcome: str            # ``ok`` or why it gave no sample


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


@lru_cache(maxsize=None)
def _qrels(dataset: str, min_relevance_score: Optional[int]) -> Dict[str, Dict[str, int]]:
    """The qrels of *dataset* (every split) at *min_relevance_score*, as
    the evaluation reads a run's."""
    from indexing_corpus_dataset.shared.dataset_loaders import load_qrels
    from indexing_corpus_dataset.shared.layout import ALL_SPLIT, dataset_root

    return load_qrels(dataset_root(dataset), ALL_SPLIT, min_relevance_score, dataset=dataset)


@lru_cache(maxsize=None)
def _min_relevance_score(run_dir: Path) -> Optional[int]:
    from utils.run_files.run_config import read_run_config

    return (read_run_config(run_dir).get("dataset") or {}).get("min_relevance_score")


def relevant_of(episode: Episode) -> Set[str]:
    """The gold documents of *episode* (the qrels at its run's ``min_relevance_score``)."""
    from evaluation.retrieval.entities import relevant_docs

    qrels = _qrels(episode.dataset, _min_relevance_score(Path(episode.run_dir)))
    return relevant_docs(qrels, episode.qid)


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


def _retried(record: Optional[Dict[str, Any]]) -> bool:
    """The saved reply of a call came from a parse retry (``repair.complete_with_repair``)."""
    return any(str(e).startswith("parse") for e in (record or {}).get("errors") or [])


def _update_drop(record: Dict[str, Any], saved: Dict[str, Any], label: Any) -> Tuple[Optional[Dict[str, Any]], bool]:
    """``(drop, cut)`` of one update call (rules 1 to 3): the drop record
    (None: a sample) and whether the chain is cut at it."""
    if not step_passes(record):
        return {"drop": "gate_failed"}, True
    unclean = unclean_issues(record)
    if unclean:
        return {"drop": "unclean", "codes": unclean}, True
    reason = update_drop_reason(label)
    if reason is not None:
        return {"drop": reason}, True
    if _retried(saved):
        return {"drop": "retried"}, False
    return None, False


def replay_teacher(episode: Episode, store: DocumentStore, teacher: str) -> Replayed:
    """The calls of one episode as samples (a call that is no sample is
    marked ``drop`` with the reason, rules 1 to 4) and its outcome."""
    from evaluation.uq.belief_model import step_labels

    outcome, steps, final = _read_teacher(episode, teacher)
    if outcome != "ok":
        return Replayed(episode, [], outcome)
    replies = {(UPDATE, s["iteration"]): s["reply"] for s in steps if s.get("called") and s.get("reply") is not None}
    if final is not None and final.get("reply") is not None:
        replies[(SCORE, final["iteration"])] = final["reply"]
    client = ReplayClient(replies)
    result = run_chain(episode, client, store)
    if result.error is not None or client.unexpected or len(result.steps) != len(steps):
        return Replayed(episode, [], "replay_mismatch")
    for got, saved in zip(result.steps, steps):
        if got["called"] != saved.get("called") or not _same(got["beliefs"], saved.get("beliefs")):
            return Replayed(episode, [], "replay_mismatch")
    if (final or {}).get("certainty") != (result.final or {}).get("certainty"):
        return Replayed(episode, [], "replay_mismatch")

    labels = step_labels(result.steps, relevant_of(episode))
    wep = _final_wep(final)
    base = {"dataset": episode.dataset, "split": episode.split, "agent_model": episode.agent_model,
            "qid": episode.qid, "y": episode.y}
    samples = []
    cut = False
    for call in client.calls:
        if call.attempt != 1 or call.kind not in (UPDATE, SCORE):
            continue
        drop: Optional[Dict[str, Any]] = None
        if call.kind == UPDATE:
            k = call.step - 1
            own, own_cut = _update_drop(result.steps[k], steps[k], labels[k])
            if cut:
                # Counted apart: the calls the cut leaves out that rules 1 and 2 alone would keep.
                drop = {"drop": "after_cut", "would_pass": own is None}
            else:
                drop, cut = own, own_cut
        elif score_probability(call.reply) is None:
            drop = {"drop": "gate_failed"}
        elif _retried(final):
            drop = {"drop": "retried"}
        else:
            reason = score_drop_reason(wep, episode.y)
            if cut:
                drop = {"drop": "chain_cut", "would_pass": reason is None}
            else:
                drop = {"drop": reason} if reason else None
        if drop:
            samples.append({"task": call.kind, "dataset": episode.dataset, **drop})
        else:
            samples.append({**base, "task": call.kind, "step": call.step, "messages": call.messages,
                            "completion": call.reply, **({"wep": wep} if call.kind == SCORE else {})})
    return Replayed(episode, samples, "ok")


def init_completion(beliefs: List[Dict[str, Any]]) -> str:
    """The beliefs as the init reply, in the layout of the init
    prompt's example (one belief per line)."""
    items = ",\n".join("    " + json.dumps({"id": c["id"], "text": c["text"]}, ensure_ascii=False) for c in beliefs)
    return "{\n  \"beliefs\": [\n" + items + "\n  ]\n}"


def init_samples(episodes: List[Episode], counts: Dict[str, Counter]) -> List[Dict[str, Any]]:
    """The init samples of *episodes* (one split): per query, the init
    prompt on its question and its gold beliefs as the reply; *counts*
    (per dataset) gets the queries over the prompt's cap."""
    from indexing_corpus_dataset.shared.layout import DATASET_SPECS

    out = []
    done: Set[Tuple[str, str]] = set()
    for ep in episodes:
        if (ep.dataset, ep.qid) in done:
            continue
        done.add((ep.dataset, ep.qid))
        cap = DATASET_SPECS[ep.dataset].max_beliefs
        if cap is not None and len(ep.gold_beliefs) > cap:
            counts[ep.dataset]["init_over_cap"] += 1
            continue
        source = init_source(ep.dataset, None)
        out.append({"dataset": ep.dataset, "split": ep.split, "agent_model": None, "qid": ep.qid, "y": None,
                    "task": INIT, "step": None, "messages": source.messages(ep.question),
                    "completion": init_completion(ep.gold_beliefs)})
    return out


def balance_score_samples(cfg: TrainingConfig, samples: List[Dict[str, Any]], counts: Dict[str, Counter],
                          warnings: List[str]) -> List[Dict[str, Any]]:
    """Rule 5 on the train set's *samples*: per dataset, the score samples
    balanced by y (``rules.balance_y``, seed ``shared.seed``); the other
    samples kept as they are.  *counts* (per dataset) gets the score
    samples cut, *warnings* each dataset with one y side empty."""
    scores: Dict[str, List[Dict[str, Any]]] = {}
    out = []
    for s in samples:
        if s["task"] == SCORE:
            scores.setdefault(s["dataset"], []).append(s)
        else:
            out.append(s)
    for dataset, items in sorted(scores.items()):
        kept = balance_y(items, lambda s: s["y"], seed=f"{cfg.shared.seed}/{dataset}/score")
        counts[dataset]["score_balanced_out"] += len(items) - len(kept)
        if not kept:
            side = "correct" if items[0]["y"] else "wrong"
            warning = (f"{dataset}: no score sample, all {len(items)} good ones {side} "
                       "(the y balance needs both sides)")
            print(f"[stage filter] WARNING sft train: {warning}")
            warnings.append(warning)
        out += kept
    return out


def _total(per_dataset: Dict[str, Counter]) -> Counter:
    total: Counter = Counter()
    for c in per_dataset.values():
        total.update(c)
    return total


def build_samples(cfg: TrainingConfig, paths: RunPaths, episodes: Dict[str, List[Episode]],
                  warnings: List[str]) -> Dict[str, Any]:
    """``filter/{teacher}/sft_samples.jsonl``: the samples of the train and
    val sets from *episodes* (by split, with their gold beliefs; the
    teacher ``shared.belief_teacher``, replayed on ``filter.workers``
    threads); *warnings*: the ones already found (the datasets not built).
    Returns per set the counts (kept and left out by reason, in total and
    per dataset) and the warnings."""
    teacher = cfg.teacher
    store = DocumentStore()
    rows: List[Dict[str, Any]] = []
    out: Dict[str, Any] = {}
    found: List[str] = []
    for set_name, split in SETS.items():
        counts: Dict[str, Counter] = {}
        for ep in episodes[split]:
            counts.setdefault(ep.dataset, Counter())
        with ThreadPoolExecutor(max_workers=cfg.filter.workers) as pool:
            replayed = list(pool.map(lambda ep: replay_teacher(ep, store, teacher), episodes[split]))
        kept: List[Dict[str, Any]] = []
        for item in replayed:
            c = counts[item.episode.dataset]
            c[f"episodes_{item.outcome}"] += 1
            for s in item.samples:
                reason = s.pop("drop", None)
                if reason is None:
                    kept.append(s)
                    continue
                c[f"{s['task']}_{reason}"] += 1
                if s.get("would_pass"):
                    c[f"{s['task']}_{reason}_would_pass"] += 1
                for code in s.get("codes", []):
                    c[f"unclean_{code}"] += 1
        if set_name == "train":
            kept = balance_score_samples(cfg, kept, counts, found)
        kept += init_samples(episodes[split], counts)
        kept.sort(key=lambda s: (s["dataset"], s["qid"], TASKS.index(s["task"]), s["agent_model"] or "",
                                 s["step"] or 0))
        for s in kept:
            c = counts[s["dataset"]]
            c[f"{s['task']}_samples"] += 1
            if s["task"] == SCORE:
                c["score_samples_y1" if s["y"] else "score_samples_y0"] += 1
            rows.append({"set": set_name, **s})
        out[set_name] = {"total": dict(sorted(_total(counts).items())),
                         "by_dataset": {d: dict(sorted(c.items())) for d, c in sorted(counts.items())}}
        print(f"[stage filter] sft {set_name} ({split}): {out[set_name]['total']}")
        for dataset, c in out[set_name]["by_dataset"].items():
            print(f"[stage filter]   {dataset}: {c}")
    out["warnings"] = list(warnings) + found
    paths.filter_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(paths.sft_samples, rows)
    print(f"[stage filter] wrote {len(rows)} SFT samples to {paths.sft_samples}")
    return out
