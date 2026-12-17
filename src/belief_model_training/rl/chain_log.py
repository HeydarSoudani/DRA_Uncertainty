"""The per-chain logs of stage rl (``shared.train_log``) and the iteration
statistics made from them.

``chains.jsonl``: one row per training chain (``chain_rows``): its episode
(dataset, qid, agent, y), rank and group, reward and advantage (R - the
group's mean, before ``rl.text_calls_per_chain``'s scaling), gate, error,
the distribution q over the words of the scale and its mean probability
``p``, the word the reply wrote, s_T, and its text (``chain_text``: calls,
reply and prompt tokens per call kind, truncated calls, beliefs, the status
of each final belief, the issues of its update calls by code).

``validation_rows.jsonl``: one row per val chain (``val_row``, written with
the validation's iteration); ``validation_samples.jsonl``: the replies of
the chains of the first ``VAL_SAMPLE_EPISODES`` val episodes (the seeded
val order, so the same episodes at every validation; ``val_sample``).

``chain_stats``: the fields of ``metrics.jsonl`` made from the chain rows
of an iteration (all ranks): the reward's spread, the reward and p per
outcome and the reward per dataset, the text per call kind, beliefs and
their statuses, issues.
"""

from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np

from ..shared.chain import INIT, SCORE, UPDATE, ChainResult
from ..shared.reward import TRUNCATED, label_scale, mean, score_word

CALL_KINDS = (INIT, UPDATE, SCORE)
#: The val episodes whose chains' replies are kept at every validation.
VAL_SAMPLE_EPISODES = 8
#: Digits of the logged probabilities and rewards.
DIGITS = 5


def _round(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(float(x), DIGITS)


def first_score_call(chain: ChainResult):
    """The first attempt of the chain's final-score call (the one its reward reads), None without one."""
    return next((c for c in chain.calls if c.kind == SCORE and c.attempt == 1), None)


def final_beliefs(chain: ChainResult) -> List[Dict[str, Any]]:
    """The chain's last belief lists (``{id, status, ...}``): the final record's, else its last step's."""
    if chain.final and chain.final.get("beliefs") is not None:
        return chain.final["beliefs"]
    for record in reversed(chain.steps):
        if record.get("beliefs") is not None:
            return record["beliefs"]
    return []


def chain_text(chain: ChainResult) -> Dict[str, Any]:
    """The text side of a chain: per call kind its calls and reply tokens,
    the prompt tokens, the replies cut at their budget, the beliefs, the
    status counts of the final beliefs and the issues of its steps by code."""
    calls = {k: 0 for k in CALL_KINDS}
    reply_tokens = {k: 0 for k in CALL_KINDS}
    for c in chain.calls:
        calls[c.kind] = calls.get(c.kind, 0) + 1
        reply_tokens[c.kind] = reply_tokens.get(c.kind, 0) + len(c.response_ids)
    issues = Counter(str(i.get("code")) for r in chain.steps for i in r.get("issues") or [])
    return {
        "calls": calls, "reply_tokens": reply_tokens, "prompt_tokens": sum(len(c.prompt_ids) for c in chain.calls),
        "truncated": sum(c.finish_reason == TRUNCATED for c in chain.calls),
        "beliefs": len(chain.beliefs),
        "statuses": dict(Counter(str(b.get("status")) for b in final_beliefs(chain))),
        "issues": dict(issues),
    }


def _episode(chain: ChainResult) -> Dict[str, Any]:
    ep = chain.episode
    return {"dataset": ep.dataset, "qid": ep.qid, "agent_model": ep.agent_model, "y": float(ep.y)}


def chain_rows(groups: List[Any], iteration: int, rank: int) -> List[Dict[str, Any]]:
    """The rows of one rank's scored groups (``loop.Group``) of *iteration*."""
    words, probabilities = label_scale()
    rows = []
    for gi, g in enumerate(groups):
        R = np.array(g.rewards, dtype=float)
        advantages = R - R.mean()
        for k, (ch, call) in enumerate(zip(g.chains, g.score_calls)):
            q = g.q[k]
            rows.append({
                "iteration": iteration, **_episode(ch), "rank": rank, "group": gi, "chain": k,
                "reward": _round(g.rewards[k]), "advantage": _round(advantages[k]), "gate": bool(g.gates[k]),
                "error": ch.error, "q": [_round(x) for x in q] if q is not None else None,
                "mass": _round(g.mass[k]),
                "p": _round(sum(qk * p for qk, p in zip(q, probabilities))) if q is not None else None,
                "top_word": words[max(range(len(q)), key=q.__getitem__)] if q is not None else None,
                "word": score_word(call.reply, call.finish_reason) if call is not None else None,
                "s_T": _round(ch.s_T), **chain_text(ch),
            })
    return rows


def val_row(chain: ChainResult, gate: bool, reward: float) -> Dict[str, Any]:
    """The row of a val chain (its iteration set by the caller)."""
    call = first_score_call(chain)
    return {**_episode(chain), "s_T": chain.s_T, "reward": float(gate) * reward, "gate": float(gate),
            "word": score_word(call.reply, call.finish_reason) if call is not None else None,
            "error": chain.error, **chain_text(chain)}


def val_sample(chain: ChainResult) -> Dict[str, Any]:
    """A val chain in full: the question, the starting beliefs, every
    reply in order, the final beliefs (status and most probable candidate)
    and s_T (its iteration set by the caller)."""
    return {
        **_episode(chain), "question": chain.episode.question, "s_T": chain.s_T, "error": chain.error,
        "beliefs": [{k: b.get(k) for k in ("id", "kind", "text")} for b in chain.beliefs],
        "calls": [{"kind": c.kind, "step": c.step, "attempt": c.attempt, "finish_reason": c.finish_reason,
                   "reply_tokens": len(c.response_ids), "reply": c.reply} for c in chain.calls],
        "final_beliefs": [{k: b.get(k) for k in ("id", "status", "most_probable")} for b in final_beliefs(chain)],
    }


def _sum_maps(maps: List[Dict[str, int]]) -> Dict[str, int]:
    total: Counter = Counter()
    for m in maps:
        total.update(m)
    return dict(sorted(total.items()))


def chain_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The fields of an iteration's ``metrics.jsonl`` row made from its chain rows (every rank's)."""
    if not rows:
        return {}
    rewards = np.array([r["reward"] for r in rows], dtype=float)
    calls = _sum_maps([r["calls"] for r in rows])
    tokens = _sum_maps([r["reply_tokens"] for r in rows])
    statuses = _sum_maps([r["statuses"] for r in rows])
    n_statuses = max(sum(statuses.values()), 1)
    out: Dict[str, Any] = {
        "reward_std": float(rewards.std()), "reward_min": float(rewards.min()), "reward_max": float(rewards.max()),
        "advantage_abs_mean": mean(abs(r["advantage"]) for r in rows),
    }
    for y in (1, 0):
        part = [r for r in rows if r["y"] == y]
        out[f"reward_y{y}"] = mean(r["reward"] for r in part)
        out[f"label_mean_p_y{y}"] = mean(r["p"] for r in part if r["p"] is not None)
    out["reward_by_dataset"] = {d: mean(r["reward"] for r in rows if r["dataset"] == d)
                                for d in sorted({r["dataset"] for r in rows})}
    out.update(
        calls_per_chain_by_kind={k: n / len(rows) for k, n in calls.items()},
        reply_tokens_by_kind={k: tokens.get(k, 0) / n for k, n in calls.items() if n},
        beliefs_per_chain=mean(r["beliefs"] for r in rows),
        belief_status_share={s: n / n_statuses for s, n in statuses.items()},
        issue_counts=_sum_maps([r["issues"] for r in rows]),
    )
    return out
