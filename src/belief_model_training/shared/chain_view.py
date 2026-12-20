"""The views of a belief chain the training logs share (stage rl's chain
rows, the validation chains of the stages sft and rl): the first
final-score call, the last beliefs, the text side of a chain
(``chain_text``) and a chain in full (``chain_sample``)."""

from collections import Counter
from typing import Any, Dict, List

from .chain import INIT, SCORE, UPDATE, ChainResult
from .reward import TRUNCATED

CALL_KINDS = (INIT, UPDATE, SCORE)


def episode_fields(chain: ChainResult) -> Dict[str, Any]:
    ep = chain.episode
    return {"dataset": ep.dataset, "qid": ep.qid, "agent_model": ep.agent_model, "y": float(ep.y)}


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


def chain_sample(chain: ChainResult) -> Dict[str, Any]:
    """A validation chain in full: the question, the starting beliefs, every
    reply in order, the final beliefs (status and most probable candidate)
    and s_T (its epoch or iteration set by the caller)."""
    return {
        **episode_fields(chain), "question": chain.episode.question, "s_T": chain.s_T, "error": chain.error,
        "beliefs": [{k: b.get(k) for k in ("id", "kind", "text")} for b in chain.beliefs],
        "calls": [{"kind": c.kind, "step": c.step, "attempt": c.attempt, "finish_reason": c.finish_reason,
                   "reply_tokens": len(c.response_ids), "reply": c.reply} for c in chain.calls],
        "final_beliefs": [{k: b.get(k) for k in ("id", "status", "most_probable")} for b in final_beliefs(chain)],
    }
