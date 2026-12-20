"""The per-chain logs of stage rl (``shared.train_log``) and the iteration
statistics made from them.

``chains.jsonl``: one row per training chain (``chain_rows``): its episode
(dataset, qid, agent, y), rank and group, reward and advantage (R - the
group's mean, before ``rl.text_calls_per_chain``'s scaling), gate, error,
the distribution q over the words of the scale and its mean probability
``p``, the word the reply wrote, s_T, and its text
(``shared.chain_view.chain_text``: calls, reply and prompt tokens per call
kind, truncated calls, beliefs, the status of each final belief, the issues
of its update calls by code).

The rows of the validation chains (``validation_rows.jsonl``,
``validation_samples.jsonl``) are ``shared.validation``'s, the same as stage
sft's.

``chain_stats``: the fields of ``metrics.jsonl`` made from the chain rows
of an iteration (all ranks): the reward's spread, the reward and p per
outcome and the reward per dataset, the text per call kind, beliefs and
their statuses, issues.
"""

from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np

from ..shared.chain_view import chain_text, episode_fields
from ..shared.reward import label_scale, mean, score_word

#: Digits of the logged probabilities and rewards.
DIGITS = 5


def _round(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(float(x), DIGITS)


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
                "iteration": iteration, **episode_fields(ch), "rank": rank, "group": gi, "chain": k,
                "reward": _round(g.rewards[k]), "advantage": _round(advantages[k]), "gate": bool(g.gates[k]),
                "error": ch.error, "q": [_round(x) for x in q] if q is not None else None,
                "mass": _round(g.mass[k]),
                "p": _round(sum(qk * p for qk, p in zip(q, probabilities))) if q is not None else None,
                "top_word": words[max(range(len(q)), key=q.__getitem__)] if q is not None else None,
                "word": score_word(call.reply, call.finish_reason) if call is not None else None,
                "s_T": _round(ch.s_T), **chain_text(ch),
            })
    return rows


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
