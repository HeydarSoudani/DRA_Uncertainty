"""The SFT samples (stage samples_prepare): the teacher's good calls on the
train and val splits, as (messages, reply) pairs, for one student trained
on the three calls of the belief model (init, update, score).  A split's
samples come from the episodes the teacher ran on (``teacher_ran``).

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
(``replay_mismatch``); one whose teacher run was saved on silver beliefs
(its gold beliefs were rejected then and made since) gives none either
(``teacher_on_silver``, with a warning: stage teacher makes it again).  The saved file keeps a call's last reply only: a
call whose reply came from a parse retry (a ``parse (attempt k)`` error in
its record) was answered to the retry prompt, not to the first one, so it
gives no sample (``retried``).  The replayed steps are labelled against
the gold documents of the dataset's qrels at the run's
``min_relevance_score`` (``evaluation.uq.belief_model.step_labels``, the
labels of the evidence uptake), then the rules of ``samples_prepare.rules``
keep the good calls, each with its bucket, and balance the set (pooled
over every dataset): the score samples by y, the neutral update samples
50/50 with the other update samples.

**Init.**  One sample per query of the split's episodes the teacher ran on (each query once,
whatever its agents): the init prompt of the dataset (its shape and cap;
the question only, as at inference) and the query's gold beliefs (made
from the facts with the init prompt, in the query's wording, the beliefs
every chain starts from) as the reply, in the prompt example's layout.  A
query with more gold beliefs than the prompt's cap gives none
(``init_over_cap``).

Each sample: ``{task, bucket, dataset, qid, agent_model, step, y,
messages, completion}`` (``task``: init, update or score; ``bucket``:
``samples_prepare.rules``; ``agent_model``, ``step`` and ``y`` None on an init
sample; a score sample also has ``wep`` and ``supported``), written in the
format of ``samples_prepare.sample_files``.
"""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

from indexing_corpus_dataset.shared.layout import GOLD_BELIEFS
from training_data.runs import DocumentStore, Episode

from ..shared.chain import INIT, SCORE, UPDATE, ReplayClient, init_source, run_chain
from ..shared.config import TrainingConfig
from ..shared.inference import belief_schema_version, belief_uq_run
from ..shared.reward import score_probability, step_passes
from .rules import (
    INIT_BUCKET, balance_y, cap_neutral, score_bucket, score_drop_reason, unclean_issues,
    update_bucket, update_drop_reason,
)

TAG = "[stage samples_prepare]"
#: The call kinds, in the order of the stats.
TASKS = (INIT, UPDATE, SCORE)
#: Outcomes of an episode the teacher did not run on (stage teacher not run
#: on its run, or not on its query): it is no episode of the SFT samples.
NO_TEACHER = ("no_teacher_run", "no_teacher_belief")
#: Outcome of an episode whose teacher run was saved on silver beliefs
#: while the query has gold beliefs now (made since): stage teacher runs
#: it again on them (``teacher.run.redo_silver_fallbacks``).
TEACHER_ON_SILVER = "teacher_on_silver"


def _same(a: Any, b: Any) -> bool:
    from utils.run_files.uq import clean_record

    return json.dumps(clean_record(a), sort_keys=True) == json.dumps(clean_record(b), sort_keys=True)


class Replayed(NamedTuple):
    """A replayed episode."""
    episode: Episode
    samples: List[Dict[str, Any]]
    outcome: str                        # ``ok`` or why it gave no sample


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


def teacher_ran(episodes: List[Episode], teacher: str) -> Tuple[List[Episode], Dict[str, Counter]]:
    """The *episodes* the *teacher* ran on (its uq run has their query),
    the ones the SFT samples of a split are made from, and the others per
    dataset and reason (``{dataset: {reason: n}}``, ``NO_TEACHER``)."""
    kept: List[Episode] = []
    left_out: Dict[str, Counter] = {}
    for ep in episodes:
        outcome, queries = _teacher_run(Path(ep.run_dir), teacher, ep.dataset)
        if queries is not None and ep.qid not in queries:
            outcome = "no_teacher_belief"
        if outcome in NO_TEACHER:
            left_out.setdefault(ep.dataset, Counter())[outcome] += 1
        else:
            kept.append(ep)
    for dataset, reasons in sorted(left_out.items()):
        print(f"{TAG} {dataset}: {sum(reasons.values())} episodes the teacher did not run on "
              f"({dict(reasons)}); no SFT sample from them")
    return kept, left_out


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
    *episode*, one the teacher ran on (``teacher_ran``); outcome ``ok``,
    else why they are not usable."""
    from utils.run_files import read_uq_query

    outcome, queries = _teacher_run(Path(episode.run_dir), teacher, episode.dataset)
    if queries is None:
        return outcome, [], None
    query = queries[episode.qid]   # the teacher ran on it (``teacher_ran``)
    if (query.meta.get("belief_info") or {}).get("gold_missing"):
        # Saved on silver beliefs (its gold ones were rejected then): no replay from the gold ones.
        return TEACHER_ON_SILVER, [], None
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


def _update_drop(record: Dict[str, Any], saved: Dict[str, Any], label: Any) -> Optional[Dict[str, Any]]:
    """The drop record of one update call (rules 1 to 3; None: a sample),
    judged on its own: a failure drops this call only."""
    if not step_passes(record):
        return {"drop": "gate_failed"}
    reason = update_drop_reason(label)
    if reason is not None:
        return {"drop": reason}
    unclean = unclean_issues(record)
    if unclean:
        return {"drop": "unclean", "codes": unclean}
    if _retried(saved):
        return {"drop": "retried"}
    return None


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

    relevant = relevant_of(episode)
    labels = step_labels(result.steps, relevant)
    wep = _final_wep(final)
    supported = _supported(final, relevant)
    base = {"dataset": episode.dataset, "qid": episode.qid, "agent_model": episode.agent_model, "y": episode.y}
    samples = []
    for call in client.calls:
        if call.attempt != 1 or call.kind not in (UPDATE, SCORE):
            continue
        drop: Optional[Dict[str, Any]] = None
        bucket: Optional[str] = None
        if call.kind == UPDATE:
            k = call.step - 1
            drop = _update_drop(result.steps[k], steps[k], labels[k])
            if drop is None:
                bucket = update_bucket(labels[k])
        elif score_probability(call.reply) is None:
            drop = {"drop": "gate_failed"}
        elif _retried(final):
            drop = {"drop": "retried"}
        else:
            # Rule 4: the score call is judged on its own b_T.
            reason = score_drop_reason(wep, episode.y, supported)
            bucket = score_bucket(wep, episode.y)
            drop = {"drop": reason} if reason else None
        if drop:
            samples.append({"task": call.kind, "dataset": episode.dataset, **drop})
        else:
            samples.append({**base, "task": call.kind, "bucket": bucket, "step": call.step,
                            "messages": call.messages, "completion": call.reply,
                            **({"wep": wep, "supported": supported} if call.kind == SCORE else {})})
    return Replayed(episode, samples, "ok")


def replay_all(cfg: TrainingConfig, episodes: List[Episode], store: DocumentStore,
               desc: str = f"{TAG} replay") -> List[Replayed]:
    """:func:`replay_teacher` of each of *episodes* (returned in their
    order), on ``samples_prepare.workers`` threads, under a progress bar *desc*
    (off a terminal a line every 10%)."""
    from utils.progress import StepBar

    out: List[Optional[Replayed]] = [None] * len(episodes)
    with ThreadPoolExecutor(max_workers=cfg.samples_prepare.workers) as pool, \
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
        out.append({"dataset": ep.dataset, "qid": ep.qid, "agent_model": None, "y": None,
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
        print(f"{TAG} WARNING sft {set_name}: {warning}")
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
    """The SFT samples of one set (the train or the val split) from its
    *episodes* (the ones the teacher ran on, with their gold beliefs) and
    their teacher replays *replayed*.  Returns the samples and the counts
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
            for code in s.get("codes", []):
                c[f"unclean_{code}"] += 1
    kept = balance_set(cfg, set_name, kept, counts, warnings)
    kept += init_samples(episodes, counts)
    kept.sort(key=lambda s: (s["dataset"], s["qid"], TASKS.index(s["task"]), s["agent_model"] or "",
                             s["step"] or 0))
    for s in kept:
        c = counts[s["dataset"]]
        c[f"{s['task']}_samples"] += 1
        if s["bucket"] != s["task"]:
            c[f"{s['bucket']}_samples"] += 1
    out = {"total": dict(sorted(_total(counts).items())),
           "by_dataset": {d: dict(sorted(c.items())) for d, c in sorted(counts.items())},
           "warnings": warnings}
    on_silver = out["total"].get(f"episodes_{TEACHER_ON_SILVER}", 0)
    if on_silver:
        warning = (f"{on_silver} episodes without update and score samples: their teacher run was saved on silver "
                   f"beliefs and they have gold beliefs now; run --stage teacher --subset {set_name} again, "
                   "then samples_prepare")
        print(f"{TAG} WARNING sft {set_name}: {warning}")
        warnings.append(warning)
    print(f"{TAG} sft {set_name}: {len(kept)} samples")
    for key in sorted(k for k in out["total"] if k.endswith("_samples")):
        print(f"{TAG}   {key}: {out['total'][key]}")
    return kept, out
