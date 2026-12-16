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
keep the good calls, each with its bucket, and balance the set (pooled
over every dataset): the score samples by y, the neutral update samples
50/50 with the other update samples.

The same replay gives each episode's teacher labels (``Replayed.labels``),
kept on its RL row (``filtering.run``).

**Init.**  One sample per query of the split's episodes (each query once,
whatever its agents): the init prompt of the dataset (its shape and cap;
the question only, as at inference) and the query's gold beliefs (made
from the facts with the init prompt, in the query's wording, the beliefs
every chain starts from) as the reply, in the prompt example's layout.  A
query with more gold beliefs than the prompt's cap gives none
(``init_over_cap``).

Each sample: ``{set, task, bucket, dataset, split, agent_model, qid, step,
messages, completion, y}`` (``set``: train or val; ``task``: init, update
or score; ``bucket``: ``filtering.rules``; a score sample also has
``wep``, ``band`` and ``supported``).
"""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

from ..shared.chain import INIT, SCORE, UPDATE, ReplayClient, init_source, run_chain
from ..shared.config import TrainingConfig
from indexing_corpus_dataset.shared.layout import GOLD_BELIEFS

from ..shared.inference import belief_schema_version, belief_uq_run
from ..shared.reward import score_probability, step_passes
from ..shared.runs import DocumentStore, Episode
from .rules import (
    INIT_BUCKET, balance_y, band_of, cap_neutral, score_bucket, score_drop_reason, unclean_issues,
    update_bucket, update_drop_reason,
)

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
    outcome: str                        # ``ok`` or why it gave no sample
    labels: Optional[Dict[str, Any]]    # the teacher's labels of the episode (``ok`` only)


@lru_cache(maxsize=None)
def _teacher_run(run_dir: Path, teacher: str, dataset: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    """``(outcome, {qid: UQQuery})`` of the teacher's belief run in
    *run_dir* (its summary lines, read once); outcome ``ok``, else
    ``no_teacher_run`` (stage teacher not run on it) or
    ``teacher_belief_old_schema`` (saved with another schema,
    ``run_config.json``)."""
    from utils.run_files import load_uq_queries
    from utils.run_files.run_config import read_run_config, uq_config_of

    run = belief_uq_run(teacher, dataset, GOLD_BELIEFS)
    config = uq_config_of(read_run_config(run_dir), run)
    if config is None:
        return "no_teacher_run", None
    if config.get("schema_version") != belief_schema_version():
        return "teacher_belief_old_schema", None
    return "ok", load_uq_queries(run_dir, run)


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

    outcome, queries = _teacher_run(Path(episode.run_dir), teacher, episode.dataset)
    if queries is None:
        return outcome, [], None
    query = queries.get(episode.qid)
    if query is None:
        return "no_teacher_belief", [], None
    _, steps, final = read_uq_query(episode.run_dir, belief_uq_run(teacher, episode.dataset, GOLD_BELIEFS), episode.qid, query)
    return "ok", steps, final


def _final_wep(final: Optional[Dict[str, Any]]) -> Optional[str]:
    return ((final or {}).get("final_score") or {}).get("status")


def _supported(final: Optional[Dict[str, Any]], relevant: Set[str]) -> Optional[bool]:
    """The final belief cites a gold document (last belief recall > 0);
    None when the final record has no references."""
    from evaluation.uq.belief_model.score import last_belief_recall

    if not relevant:
        return False
    recall = last_belief_recall(final or {}, relevant)
    return None if recall is None else recall > 0


def _retried(record: Optional[Dict[str, Any]]) -> bool:
    """The saved reply of a call came from a parse retry (``repair.complete_with_repair``:
    a ``parse (attempt k)`` error, saved after its component's prefix, e.g.
    ``belief_update: parse (attempt 1): ...``)."""
    return any("parse (attempt" in str(e) for e in (record or {}).get("errors") or [])


def _update_drop(record: Dict[str, Any], saved: Dict[str, Any], label: Any) -> Tuple[Optional[Dict[str, Any]], bool]:
    """``(drop, cut)`` of one update call (rules 1 to 3): the drop record
    (None: a sample) and whether the chain is cut at it (a failed format
    gate or a behavior failure; an unclean or retried reply is no sample
    and no cut)."""
    if not step_passes(record):
        return {"drop": "gate_failed"}, True
    reason = update_drop_reason(label)
    if reason is not None:
        return {"drop": reason}, True
    unclean = unclean_issues(record)
    if unclean:
        return {"drop": "unclean", "codes": unclean}, False
    if _retried(saved):
        return {"drop": "retried"}, False
    return None, False


def replay_teacher(episode: Episode, store: DocumentStore, teacher: str) -> Replayed:
    """The calls of one episode as samples (a call that is no sample is
    marked ``drop`` with the reason, rules 1 to 4), its outcome and its
    teacher labels."""
    from evaluation.uq.belief_model import step_labels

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

    relevant = relevant_of(episode)
    labels = step_labels(result.steps, relevant)
    wep = _final_wep(final)
    supported = _supported(final, relevant)
    base = {"dataset": episode.dataset, "split": episode.split, "agent_model": episode.agent_model,
            "qid": episode.qid, "y": episode.y}
    samples = []
    good_buckets: Counter = Counter()     # each update call by its own rules (the cut aside)
    update_drops: Counter = Counter()
    cut_at: Optional[int] = None
    score_good: Optional[bool] = None
    for call in client.calls:
        if call.attempt != 1 or call.kind not in (UPDATE, SCORE):
            continue
        drop: Optional[Dict[str, Any]] = None
        bucket: Optional[str] = None
        if call.kind == UPDATE:
            k = call.step - 1
            own, own_cut = _update_drop(result.steps[k], steps[k], labels[k])
            if own is None:
                bucket = update_bucket(labels[k])
                good_buckets[bucket] += 1
            else:
                update_drops[own["drop"]] += 1
            if cut_at is not None:
                # Counted apart: the calls the cut leaves out that rules 1 and 2 alone would keep.
                drop = {"drop": "after_cut", "would_pass": own is None}
            else:
                drop = own
                if own_cut:
                    cut_at = call.step
        elif score_probability(call.reply) is None:
            drop = {"drop": "gate_failed"}
        elif _retried(final):
            drop = {"drop": "retried"}
        else:
            # Rule 4 alone: the score call is judged on its own b_T, cut or not.
            reason = score_drop_reason(wep, episode.y, supported)
            score_good = reason is None
            bucket = score_bucket(wep, episode.y)
            drop = {"drop": reason} if reason else None
        if drop:
            samples.append({"task": call.kind, "dataset": episode.dataset, **drop})
        else:
            samples.append({**base, "task": call.kind, "bucket": bucket, "step": call.step,
                            "messages": call.messages, "completion": call.reply,
                            **({"wep": wep, "band": band_of(wep), "supported": supported}
                               if call.kind == SCORE else {})})
    episode_labels = {"teacher_wep": wep, "teacher_band": band_of(wep), "supported": supported,
                      "teacher_score_good": score_good, "behavior_cut_at": cut_at,
                      "update_good": dict(sorted(good_buckets.items())),
                      "update_drops": dict(sorted(update_drops.items()))}
    return Replayed(episode, samples, "ok", episode_labels)


def replay_all(cfg: TrainingConfig, episodes: List[Episode], store: DocumentStore,
               desc: str = "[stage filter] replay") -> List[Replayed]:
    """:func:`replay_teacher` of each of *episodes* (returned in their
    order), on ``filter.workers`` threads, under a progress bar *desc*
    (off a terminal a line every 10%)."""
    from utils.progress import StepBar

    out: List[Optional[Replayed]] = [None] * len(episodes)
    with ThreadPoolExecutor(max_workers=cfg.filter.workers) as pool, \
            StepBar(len(episodes), desc, unit="ep", report_every=0.1) as bar:
        futures = {pool.submit(replay_teacher, ep, store, cfg.teacher): i for i, ep in enumerate(episodes)}
        for future in as_completed(futures):
            out[futures[future]] = future.result()
            bar.update()
    return out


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
                    "task": INIT, "bucket": INIT_BUCKET, "step": None, "messages": source.messages(ep.question),
                    "completion": init_completion(ep.gold_beliefs)})
    return out


def balance_set(cfg: TrainingConfig, set_name: str, samples: List[Dict[str, Any]], counts: Dict[str, Counter],
                warnings: List[str]) -> List[Dict[str, Any]]:
    """Rules 5 and 6 on the update and score *samples* of one set, pooled
    over every dataset: the score samples balanced by y
    (``rules.balance_y``), the neutral update samples cut 50/50
    (``rules.cap_neutral``); seeds ``shared.seed``.  *counts* (per
    dataset) gets the samples cut, *warnings* a y side left empty."""
    seed = f"{cfg.shared.seed}/{set_name}"
    scores = [s for s in samples if s["task"] == SCORE]
    rest = [s for s in samples if s["task"] != SCORE]
    kept_scores = balance_y(scores, lambda s: s["y"], seed=f"{seed}/score")
    if scores and not kept_scores:
        side = "correct" if scores[0]["y"] else "wrong"
        warning = f"no score sample: all {len(scores)} good ones {side} (the y balance needs both sides)"
        print(f"[stage filter] WARNING sft {set_name}: {warning}")
        warnings.append(warning)
    kept = cap_neutral(rest, seed=f"{seed}/neutral") + kept_scores
    ids = {id(s) for s in kept}
    for s in samples:
        if id(s) not in ids:
            counts[s["dataset"]][f"{s['bucket']}_balanced_out"] += 1
    return kept


def _total(per_dataset: Dict[str, Counter]) -> Counter:
    total: Counter = Counter()
    for c in per_dataset.values():
        total.update(c)
    return total


def build_set(cfg: TrainingConfig, set_name: str, episodes: List[Episode],
              replayed: List[Replayed]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """The SFT samples of one set (train: the sft split, val: the val one)
    from its *episodes* (with their gold beliefs) and their teacher
    replays *replayed*.  Returns the rows (``set`` first) and the counts
    (kept and left out by reason, in total and per dataset) with the
    warnings."""
    counts: Dict[str, Counter] = {}
    for ep in episodes:
        counts.setdefault(ep.dataset, Counter())
    warnings: List[str] = []
    kept: List[Dict[str, Any]] = []
    for item in replayed:
        c = counts[item.episode.dataset]
        c[f"episodes_{item.outcome}"] += 1
        for s in item.samples:
            reason = s.pop("drop", None)
            if reason is None:
                kept.append(s)
                c[f"{s['bucket']}_good"] += 1
                continue
            c[f"{s['task']}_{reason}"] += 1
            if s.get("would_pass"):
                c[f"{s['task']}_{reason}_would_pass"] += 1
            for code in s.get("codes", []):
                c[f"unclean_{code}"] += 1
    kept = balance_set(cfg, set_name, kept, counts, warnings)
    kept += init_samples(episodes, counts)
    kept.sort(key=lambda s: (s["dataset"], s["qid"], TASKS.index(s["task"]), s["agent_model"] or "",
                             s["step"] or 0))
    rows = []
    for s in kept:
        c = counts[s["dataset"]]
        c[f"{s['task']}_samples"] += 1
        if s["bucket"] != s["task"]:
            c[f"{s['bucket']}_samples"] += 1
        rows.append({"set": set_name, **s})
    out = {"total": dict(sorted(_total(counts).items())),
           "by_dataset": {d: dict(sorted(c.items())) for d, c in sorted(counts.items())},
           "warnings": warnings}
    print(f"[stage filter] sft {set_name} ({SETS[set_name]}): {len(rows)} samples")
    for key in sorted(k for k in out["total"] if k.endswith("_samples")):
        print(f"[stage filter]   {key}: {out['total'][key]}")
    return rows, out
