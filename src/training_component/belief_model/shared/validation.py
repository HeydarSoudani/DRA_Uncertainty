"""Validation by belief chains: the student runs as at inference on the val
RL episodes (the frozen agent's val trajectories) and its scores are
measured against the agent's correctness y (stage sft, after every epoch;
stage rl, every ``rl.val_every`` iterations): the same episodes
(``pick_episodes``), chains, rows, metrics and selection rule for both.

A validation chain (``validate_chains``): the student's own init call
(whatever beliefs the run trains from), its update on every search step,
the final update and the final score, greedy (temperature 0), every call
as at inference (parse retries asked; a reply cut at
``rl.max_reply_tokens``), on a running vLLM engine that holds the weights
to validate: stage rl's own engines (one per rank, each its share of the
episodes), or for stage sft (``run_validation``) one started for the
validation with the model's merged weights
(``training_component.common.student.merged_weights`` through CUDA IPC) and shut down after
it, so the trainer keeps the GPU between validations.

Per chain (``chain_row``): its episode (dataset, qid, agent, y), the final
score s_T and its word, the reward of that word (stage rl's, 0 at a failed
gate), the rule-based score (the mean status probability
of the final beliefs), the gate, the error, the evidence and false uptake
of its updates and the golds g_last / g_traj (below), and its text
(``chain_view.chain_text``).  A chain without s_T (no parsed final score,
or stopped by an error) is scored MISSING_SCORE, so a broken chain counts
against the model (the rule-based score too).

Per validation (``validation_metrics``), the measures of the evaluation
(``evaluation.shared.measures``), for s_T (no prefix) and the rule-based
score (``rule_``):

    auroc           the mean of the per-dataset AUROCs (the datasets with
                    both outcomes; the datasets' base rates differ)
    auroc_pooled    over every chain (also pays for telling the datasets
                    apart), with a bootstrap CI over chains
    brier, ece      calibration of the score as a probability of y
    prr             PRR@0.5 with y as the quality
    tau_b           Kendall's tau-b of the score and y
    prr_g_last      PRR@0.5 with g_last = y x the share of the gold
                    documents attached to a belief (the final record's
                    references; 0 for a chain with no final record)
    prr_g_traj      PRR@0.5 with g_traj = y x the share of the gold
                    documents shown over the trajectory (the evaluation's
                    belief score group, ``evaluation.uq.belief_model.score``;
                    a multi-member dataset counts gold entities)

and of the belief updates (``evaluation.uq.belief_model.update``):
``evidence_uptake`` and ``false_uptake``, per query the share of its
evidence (no-evidence) steps where s_t rises, the mean over the queries
with one.  Also the counts (chains, with s_T, errors), the gate rate, the
mean reward, the mean scores per outcome and the reply tokens.  The golds and the uptakes
need the query's gold documents (its qrels at its run's
``min_relevance_score``): a query without one has none.

``SELECT_METRICS`` (``shared.config``) names the metrics that may pick
an epoch (``sft.select_metric``) or an iteration (``rl.select_metric``);
``improved`` compares two validations on one (``better``: on a tie the
lower Brier score of s_T wins, a tie there too keeps the earlier one).
"""

import math
import random
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional, Set

import numpy as np

from data_component.training_runs.runs import DocumentStore, Episode
from utils.progress import StepBar

from .calibration import calibration_metrics
from .chain_view import chain_sample, chain_text, episode_fields, first_score_call
from .config import OWN_INIT, SELECT_METRICS
from .reward import chain_gate, mean, score_reward, score_word

#: The score of a chain without one (s_T or rule-based): a broken chain counts against the model.
MISSING_SCORE = 0.5
#: The two scores measured: their row key and the prefix of their metrics.
SCORES = (("s_T", ""), ("s_rule", "rule_"))
#: The validation chains whose replies are kept in full at every validation (the first of the seeded order).
SAMPLE_EPISODES = 8
#: The bar over a validation's chains: off a terminal, a line each time this share is done.
REPORT_EVERY = 0.25
#: Digits of the logged scores.
DIGITS = 5


def _round(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(float(x), DIGITS)


def _finite(x: Optional[float]) -> Optional[float]:
    """*x* as a float, None for None or NaN (JSON has no NaN)."""
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


# ── Episodes ────────────────────────────────────────────────────────────────

def pick_episodes(episodes: List[Episode], seed: int, max_episodes: Optional[int],
                  queries: Optional[Dict[str, List[str]]] = None) -> List[Episode]:
    """The validation episodes: those of *queries* (``{dataset: [qid]}``,
    None = all), in a seeded order (the same at every validation and job),
    the first *max_episodes* of it (None = all)."""
    if queries is not None:
        keep = {(d, q) for d, ids in queries.items() for q in ids}
        episodes = [ep for ep in episodes if (ep.dataset, ep.qid) in keep]
    out = sorted(episodes, key=lambda ep: ep.key)
    random.Random(seed).shuffle(out)
    return out if max_episodes is None else out[:max_episodes]


# ── Gold documents ──────────────────────────────────────────────────────────

@lru_cache(maxsize=None)
def _entities(dataset: str, split: str):
    """The gold entities of a multi-member dataset (None for another)."""
    from evaluation.retrieval.entities import load_entities

    return load_entities(dataset, None, split)


def gold_of(episode: Episode):
    """``(relevant, groups)``: the gold documents of *episode* and, on a
    multi-member dataset, its gold entities (``{entity: {doc_id}}``, else None)."""
    from ..samples_prepare.samples import relevant_of

    return relevant_of(episode), (_entities(episode.dataset, episode.split) or {}).get(episode.qid)


# ── Chains ──────────────────────────────────────────────────────────────────

def uptake(steps: List[Dict[str, Any]], relevant: Set[str]):
    """``(evidence_uptake, false_uptake)`` of a chain's step records: per
    kind of step, the share of its scored steps where s_t rose (None
    without one; ``evaluation.uq.belief_model.update``)."""
    from evaluation.uq.belief_model.update import EVIDENCE, ROSE, step_labels

    evidence: List[bool] = []
    no_evidence: List[bool] = []
    for label in step_labels(steps, relevant):
        if label.scored:
            (evidence if label.kind == EVIDENCE else no_evidence).append(label.change == ROSE)
    return mean(evidence), mean(no_evidence)


def golds(chain, relevant: Set[str], groups) -> Dict[str, Optional[float]]:
    """g_last and g_traj of a chain (see the module docstring); None without gold documents."""
    from evaluation.uq.belief_model.score import last_belief_recall, trajectory_recall

    if not relevant:
        return {"g_last": None, "g_traj": None}
    y = float(chain.episode.y)
    last = last_belief_recall(chain.final or {}, relevant, groups) if chain.final else None
    return {"g_last": _round(y * (last or 0.0)), "g_traj": _round(y * trajectory_recall(chain.steps, relevant, groups))}


def chain_row(chain) -> Dict[str, Any]:
    """The row of a validation chain (its epoch or iteration set by the caller)."""
    ep = chain.episode
    relevant, groups = gold_of(ep)
    call = first_score_call(chain)
    gate = bool(chain_gate(chain))
    s_rule = (chain.final or {}).get("certainty_formula")
    evidence, false = uptake(chain.steps, relevant)
    return {
        **episode_fields(chain),
        "s_T": _round(chain.s_T if chain.s_T is not None else MISSING_SCORE), "s_T_missing": chain.s_T is None,
        "word": score_word(call.reply, call.finish_reason) if call is not None else None,
        "reward": _round(float(gate) * score_reward(call.reply, ep.y, call.finish_reason)) if call is not None else 0.0,
        "s_rule": _round(s_rule if s_rule is not None else MISSING_SCORE), "s_rule_missing": s_rule is None,
        "gate": gate, "error": chain.error, "steps": len(chain.steps),
        "gold_docs": len(relevant), "evidence_uptake": _round(evidence), "false_uptake": _round(false),
        **golds(chain, relevant, groups), **chain_text(chain),
    }


def validate_chains(episodes: List[Episode], engine, store: DocumentStore, cfg,
                    desc: Optional[str] = None, sample_keys: Optional[Set[str]] = None) -> List[Dict[str, Any]]:
    """One validation chain per episode of *episodes* (see the module
    docstring) on the running *engine*, which holds the weights to
    validate; the rows of the chains (``chain_row``), those of the episodes
    in *sample_keys* with the chain in full (``sample``,
    ``chain_view.chain_sample``); *desc*: a bar over the chains."""
    from ..rl.rollout import run_chains

    if not episodes:
        return []
    bar = StepBar(len(episodes), desc, unit="chain", report_every=REPORT_EVERY) if desc else None
    try:
        chains = run_chains([(ep, OWN_INIT) for ep in episodes], engine, store, 0.0,
                            on_done=bar.update if bar else None, max_reply_tokens=cfg.rl.max_reply_tokens,
                            stop_failed=False)
    finally:
        if bar:
            bar.close()
    rows = []
    for ch in chains:
        row = chain_row(ch)
        if sample_keys and ch.episode.key in sample_keys:
            row["sample"] = chain_sample(ch)
        rows.append(row)
    return rows


def run_validation(model, episodes: List[Episode], store: DocumentStore, cfg, engine_factory: Callable[[], Any],
                   desc: Optional[str] = None, sample_keys: Optional[Set[str]] = None) -> List[Dict[str, Any]]:
    """``validate_chains`` of the PEFT *model* on an engine of its own
    (stage sft): *engine_factory* starts it, the model's merged weights
    are sent to it, and it is shut down at the end."""
    import torch

    from training_component.common.student import merged_weights

    if not episodes:
        return []
    if torch.cuda.is_available():
        torch.cuda.empty_cache()  # the trainer's cached blocks, for the engine's share
    engine = engine_factory()
    try:
        engine.update_weights(merged_weights(model))
        return validate_chains(episodes, engine, store, cfg, desc, sample_keys)
    finally:
        engine.shutdown()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ── Metrics ─────────────────────────────────────────────────────────────────

def _score_metrics(rows: List[Dict[str, Any]], key: str, prefix: str) -> Dict[str, Any]:
    """The metrics of score *key* against y (see the module docstring), named with *prefix*."""
    from evaluation.shared.measures import bootstrap_ci, auroc, ece, prr, tau_b

    cal = calibration_metrics(rows, key)
    y = np.array([r["y"] for r in rows], dtype=float)
    s = np.array([r[key] for r in rows], dtype=float)

    def pooled_auroc(part):
        return auroc(np.array([r["y"] for r in part], dtype=float), np.array([r[key] for r in part], dtype=float))

    low, high = bootstrap_ci(rows, pooled_auroc)
    out: Dict[str, Any] = {
        "auroc": cal.get("auroc"), "auroc_pooled": cal.get("auroc_pooled"),
        "auroc_pooled_ci": [_finite(low), _finite(high)], "auroc_by_dataset": cal.get("auroc_by_dataset"),
        "brier": cal.get("brier"), "brier_by_dataset": cal.get("brier_by_dataset"), "ece": ece(y, s),
        "prr": prr(y, s), "tau_b": tau_b(s, y),
        "mean_s": cal.get("mean"), "mean_s_y1": cal.get("mean_y1"), "mean_s_y0": cal.get("mean_y0"),
    }
    for gold in ("g_last", "g_traj"):
        part = [r for r in rows if r[gold] is not None]
        out[f"prr_{gold}"] = prr(np.array([r[gold] for r in part], dtype=float),
                                 np.array([r[key] for r in part], dtype=float)) if part else None
    return {f"{prefix}{k}": (_finite(v) if not isinstance(v, (dict, list)) else v) for k, v in out.items()}


def validation_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The metrics of a validation's chain rows (see the module docstring); only the counts without a row."""
    out: Dict[str, Any] = {
        "n": len(rows), "n_y1": int(sum(r["y"] for r in rows)),
        "with_s_T": sum(not r["s_T_missing"] for r in rows), "chain_errors": sum(r["error"] is not None for r in rows),
        "gate_rate": mean(float(r["gate"]) for r in rows), "reward": mean(r["reward"] for r in rows),
        "steps_per_chain": mean(r["steps"] for r in rows),
        "with_gold_docs": sum(r["gold_docs"] > 0 for r in rows),
    }
    if not rows:
        return out
    for key, prefix in SCORES:
        out.update(_score_metrics(rows, key, prefix))
    for name in ("evidence_uptake", "false_uptake"):
        values = [r[name] for r in rows if r[name] is not None]
        out[name], out[f"{name}_n"] = mean(values), len(values)
    tokens: Dict[str, int] = {}
    for r in rows:
        for kind, n in r["reply_tokens"].items():
            tokens[kind] = tokens.get(kind, 0) + n
    out["reply_tokens"] = tokens
    return out


def better(value: Optional[float], best: Optional[float], metric: str,
           brier: Optional[float] = None, best_brier: Optional[float] = None) -> bool:
    """*value* of *metric* beats *best* (None: none yet); a value of None
    never does.  On a tie the lower Brier score of s_T wins (*brier*
    against *best_brier*); a tie there too (or no Brier score) is no gain,
    so the earlier validation is kept."""
    if value is None:
        return False
    if best is None:
        return True
    if value == best:
        return brier is not None and best_brier is not None and brier < best_brier
    return value > best if SELECT_METRICS[metric] else value < best


def improved(v: Optional[Dict[str, Any]], best: Optional[Dict[str, Any]], metric: str) -> bool:
    """The validation metrics *v* beat those of the best validation so far
    (*best*, None: none yet) on *metric* (``better``, the Brier score of
    s_T on a tie); without the metric, *v* is the best only while no
    validation has it."""
    v, best = v or {}, best or {}
    value, old = v.get(metric), best.get(metric)
    return better(value, old, metric, v.get("brier"), best.get("brier")) or (value is None and old is None)


def _num(value: Any, fmt: str = ".3f") -> str:
    return "-" if value is None else format(value, fmt)


def metrics_text(m: Dict[str, Any], short: bool = False) -> str:
    """A validation's metrics in one line (*short*: the AUROC and Brier score of s_T only)."""
    if not m.get("n"):
        return "no chain"
    if short:
        return f"s_T AUROC {_num(m.get('auroc'))}, Brier {_num(m.get('brier'), '.4f')}"
    by_dataset = ", ".join(f"{d} {_num(a)}" for d, a in (m.get("auroc_by_dataset") or {}).items())
    ci = m.get("auroc_pooled_ci") or [None, None]
    return (f"s_T AUROC {_num(m.get('auroc'))} ({by_dataset or '-'}; pooled {_num(m.get('auroc_pooled'))} "
            f"[{_num(ci[0])}, {_num(ci[1])}]), Brier {_num(m.get('brier'), '.4f')}, ECE {_num(m.get('ece'))}, "
            f"PRR {_num(m.get('prr'))}, tau_b {_num(m.get('tau_b'))}, PRR g_last {_num(m.get('prr_g_last'))}, "
            f"g_traj {_num(m.get('prr_g_traj'))} | rule-based AUROC {_num(m.get('rule_auroc'))}, "
            f"Brier {_num(m.get('rule_brier'), '.4f')} | uptake evidence {_num(m.get('evidence_uptake'))}, "
            f"false {_num(m.get('false_uptake'))} | reward {_num(m.get('reward'), '.4f')}, gate "
            f"{_num(m.get('gate_rate'))}, s_T {m.get('with_s_T')}/{m['n']}, errors {m.get('chain_errors')}")
