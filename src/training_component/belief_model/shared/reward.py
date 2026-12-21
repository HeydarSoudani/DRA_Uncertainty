"""The reward of RL: the Brier score of the final score, behind a format gate.

There is no reward on the belief transitions.  With p_k the probability of
the k-th word of the WEP scale (``label_scale``) and y the correctness of
the agent's final answer, a word scores

    1 - (p_k - y)^2

The final-score reply of a chain writes its reason, then its word.  The
word is not sampled for the reward: with q the student's distribution over
the words after the reply's own text up to the word (``shared.labels``,
``rl.trainer``), the chain's reward is the expectation

    R = gate_chain * sum_k q_k (1 - (p_k - y)^2)        (``expected_reward``)

and 0 when the reply does not parse or was cut off (``score_probability``).
1 - R is the tokenized Brier score of ConfTuner (arXiv 2508.18847), a
proper scoring rule over the words, which stage rl also minimizes directly
at the word's position.

gate_chain is Agent-BRACE's format gate over the chain's belief calls: 1
when every call parsed at its first attempt, was not cut off and has no
issue of ``GATE_ISSUES`` (the init call, with own beliefs: a belief list).

``score_reward`` is the reward of the word a reply wrote (validation: the
greedy reply's).
"""

from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

from .chain import SCORE, ChainResult

#: A reply cut at its token budget (vLLM's finish reason).
TRUNCATED = "length"


def brier_reward(p: float, y: bool) -> float:
    return 1.0 - (p - float(y)) ** 2


def label_scale() -> Tuple[Tuple[str, ...], Tuple[float, ...]]:
    """The words of the WEP scale and their probabilities, lowest first."""
    from uncertainty_quantification.methods.belief_model import STATUS_PROBABILITY

    words = tuple(sorted(STATUS_PROBABILITY, key=STATUS_PROBABILITY.get))
    return words, tuple(STATUS_PROBABILITY[w] for w in words)


def expected_reward(q: Sequence[float], y: bool) -> float:
    """sum_k q_k (1 - (p_k - y)^2) for a distribution *q* over ``label_scale``'s words."""
    _, probabilities = label_scale()
    return sum(qk * brier_reward(p, y) for qk, p in zip(q, probabilities))


def score_word(reply: str, finish_reason: Optional[str] = None) -> Optional[str]:
    """The word a final-score reply wrote, None when it fails the gate."""
    from uncertainty_quantification.methods.belief_model import parse_final_score

    if finish_reason == TRUNCATED:
        return None
    score = parse_final_score(reply or "")
    return score.status if score is not None else None


def score_probability(reply: str, finish_reason: Optional[str] = None) -> Optional[float]:
    """The probability of a final-score reply, None when it fails the gate."""
    from uncertainty_quantification.methods.belief_model import status_probability

    word = score_word(reply, finish_reason)
    return status_probability(word) if word is not None else None


def score_reward(reply: str, y: bool, finish_reason: Optional[str] = None) -> float:
    """The reward of the word a final-score reply wrote (0 when it fails the gate)."""
    p = score_probability(reply, finish_reason)
    return 0.0 if p is None else brier_reward(p, y)


def step_passes(record: Dict[str, Any]) -> bool:
    """A step record's update call (if any) passed the gate."""
    from uncertainty_quantification.methods.belief_model import GATE_ISSUES

    if not record.get("called"):
        return True
    if any(str(e).startswith(("parse", "belief_update")) for e in record.get("errors") or []):
        return False
    return not any(i.get("code") in GATE_ISSUES for i in record.get("issues") or [])


def chain_gate(result: ChainResult) -> bool:
    """gate_chain of the module docstring."""
    if result.error is not None or not result.beliefs:
        return False
    if any(c.finish_reason == TRUNCATED for c in result.calls if c.kind != SCORE):
        return False
    return all(step_passes(r) for r in result.steps)


def mean(values: Iterable[float]) -> Optional[float]:
    values = list(values)
    return sum(values) / len(values) if values else None
