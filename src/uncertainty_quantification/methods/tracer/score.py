"""TRACER's steps and its aggregate: the step loop of sinatayebati/agent-tracer
``src/tau2/orchestrator/orchestrator.py`` (``_calculate_and_attach_metrics``,
the tool step of ``step``, ``_format_message_for_history``) and
``calculate_tracer_score`` of ``src/tau2/metrics/uncertainty.py``
(commit dba3de2), ported for our saved runs; and the vectorized grid of
DoG's text-only TRACER (App. K.4) the evaluation tunes.

Steps: one per agent message.  A message's text is
``" | ".join([content] + ["Tool: {name}({arguments})" ...])`` (the
arguments a dict, printed as Python does); a tool message's is
``"Observation: {content}"`` ("Observation: [empty]" when empty).  Ours:
one agent message per search iteration, content the turn's whole reasoning,
one ``search({'query': q})`` call per search, each observation the
documents it returned as the tool-calling agents read them
(``format_as_json``); then the answer turn, a message without tool calls
whose content is its reasoning and the agent's generation.  There is no
user simulator: no user steps (γ = 0).

The step mapping: TRACER scores one step per agent message (a turn with
all its tool calls); we keep that unit, one step per search iteration (its
calls' observations joined), and the answer turn as a last step with Da
only (no tool call, so no Do_agent).  DoG App. K.4 runs TRACER on its
trajectories but does not state how a step is cut, and no DoG TRACER code
is public, so the exact DoG mapping is unknown.  DoG's own trajectory records one step per tool call
(``shared.tool_steps``): a turn with several searches is one step here and
several there.

Per agent message, in order:
* Da = max(hybrid text repetition against the earlier agent texts, tool
  repetition against the earlier tool turns), the histories growing as in
  the original (a text only when not empty, a tool turn only when it has
  calls);
* Do_agent (tool-calling messages only) = the semantic distance between the
  message's text and its observations joined by " | ".
U_i: the agent's token uncertainty of the step (``tracer``, TRACER's Eq. 7,
``shared.token_measures.tracer_u``), or 0 (``tracer_text``, DoG App. K.4:
no log-probabilities).

Aggregate (``calculate_tracer_score``, MAX variant):
``risk_i = max(U_i, α·Da_i, β·Do_agent_i, γ·Do_user_i)``;
``score = (1-w)·mean(top k% of risks) + w·max(risks)``, top k% the
``max(1, int(p·N))`` largest (all when p ≥ 1).  A trajectory without
steps (no search call and no answer turn) scores 0 risk, confidence 1.0,
as ``calculate_tracer_score`` returns ``tracer_score`` 0.0 for no steps.  The
default configuration is ``TRACERConfig()``'s; the confidence is
``1 - clip(score, 0, 1)`` (DoG's canonical mapping).
"""

from dataclasses import dataclass
from itertools import product
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ...shared.saved_query import SavedQuery
from ...shared.tool_steps import SEARCH_TOOL
from .signals import Embed, hybrid_repetition, semantic_distance, tool_repetition


@dataclass
class TracerConfig:
    """``TRACERConfig``, its defaults verbatim."""
    alpha: float = 1.0
    beta: float = 1.0
    gamma: float = 1.0
    top_k_percentile: float = 0.1
    ensemble_weight_max: float = 0.1


@dataclass
class AgentMessage:
    content: str
    calls: List[Dict[str, Any]]
    observations: List[str]

    def text(self) -> str:
        """``_format_message_for_history`` of the message."""
        parts = [self.content] if self.content else []
        parts += [f"Tool: {c['name']}({c['arguments']})" for c in self.calls]
        return " | ".join(parts) if parts else ""

    def observation_text(self) -> str:
        """Its observations, each ``_format_message_for_history``-ed, joined."""
        return " | ".join(f"Observation: {o}" if o else "Observation: [empty]" for o in self.observations)


def agent_messages(saved: SavedQuery, docs_of, max_passage_tokens: Optional[int]) -> List[AgentMessage]:
    """The agent messages of one saved query (module docstring)."""
    from deep_research_agents.shared.formatting import format_as_json

    out: List[AgentMessage] = []
    for iteration in saved.iterations:
        calls, observations = [], []
        for call in iteration.calls:
            docs = docs_of(call.doc_ids) if call.doc_ids else []
            calls.append({"name": SEARCH_TOOL, "arguments": {"query": call.query}})
            observations.append(format_as_json(docs, top_k=len(docs), max_tokens=max_passage_tokens) if docs else "")
        if calls:
            out.append(AgentMessage(content=iteration.reasoning, calls=calls, observations=observations))
    final = "\n\n".join(p.strip() for p in (saved.full_answer_reasoning, saved.answer or "") if p and p.strip())
    if final:
        out.append(AgentMessage(content=final, calls=[], observations=[]))
    return out


def step_signals(messages: List[AgentMessage], embed: Embed) -> List[Dict[str, Any]]:
    """Da and Do_agent of each agent message (module docstring)."""
    text_history: List[str] = []
    tool_history: List[List[Dict[str, Any]]] = []
    steps = []
    for m in messages:
        text = m.text()
        text_rep = 0.0
        if text:
            text_rep = hybrid_repetition(text, text_history, embed)
            text_history.append(text)
        tool_rep = 0.0
        if m.calls:
            tool_rep = tool_repetition(m.calls, tool_history)
            tool_history.append(m.calls)
        do_agent = None
        if m.calls and text:
            observation = m.observation_text()
            do_agent = semantic_distance(text, observation, embed) if observation else None
        steps.append({"text_repetition": text_rep, "tool_repetition": tool_rep, "da": max(text_rep, tool_rep),
                      "do_agent": do_agent, "calls": len(m.calls)})
    return steps


def tracer_score(da: Sequence[Optional[float]], do_agent: Sequence[Optional[float]], config: TracerConfig,
                 u: Optional[Sequence[float]] = None) -> float:
    """``calculate_tracer_score`` with no user steps; *u*: U_i per step
    (None: U_i = 0, the text-only variant)."""
    if not da:
        return 0.0
    us = u if u is not None else [0.0] * len(da)
    risks = [max(ui, config.alpha * (a or 0.0), config.beta * (d or 0.0), config.gamma * 0.0)
             for ui, a, d in zip(us, da, do_agent)]
    if config.top_k_percentile >= 1.0:
        top = risks
    else:
        top = sorted(risks, reverse=True)[:max(1, int(config.top_k_percentile * len(risks)))]
    mean_top = float(np.mean(top))
    if config.ensemble_weight_max > 0.0:
        return (1 - config.ensemble_weight_max) * mean_top + config.ensemble_weight_max * float(np.max(risks))
    return mean_top


def canonical_confidence(score: float) -> float:
    """DoG's canonical mapping, ``1 - clip(score, 0, 1)``."""
    return 1.0 - min(1.0, max(0.0, score))


# ── DoG App. K.4 grid (the evaluation's tuning) ─────────────────────────────

ALPHAS = (0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0)
BETAS = (0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0)
TOP_KS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
WEIGHTS = (0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0)
#: ``c = 1 - clip(score)`` (canonical) or ``c = clip(score)`` (reversed).
POLARITIES = ("canonical", "reversed")


def grid() -> List[Dict[str, Any]]:
    """Every configuration of the grid, (α, β) = (0, 0) left out, in a fixed
    order (polarity, α, β, top-k, w): 63,778."""
    return [{"polarity": pol, "alpha": a, "beta": b, "top_k": k, "w": w}
            for pol, a, b, k, w in product(POLARITIES, ALPHAS, BETAS, TOP_KS, WEIGHTS) if (a, b) != (0, 0)]


def grid_confidences(queries: List[Dict[str, List[Optional[float]]]]) -> np.ndarray:
    """The confidence of every query under every configuration of
    :func:`grid`, as :func:`tracer_score` computes it.

    Args:
        queries: One dict per query: ``da`` and ``do_agent``, one value per
                 step (None counts as 0), as the final line saves them.

    Returns:
        A float64 array of shape ``(len(grid()), len(queries))``: row j is
        configuration ``grid()[j]``; its first half the canonical
        configurations (``1 - clip(score, 0, 1)``), its second half the
        reversed ones in the same (α, β, top-k, w) order (``clip(score, 0,
        1)``).  Rows are written in place (no per-configuration copy is
        kept), so the peak memory is about the returned array.
    """
    n_q = len(queries)
    n = np.array([len(q["da"]) for q in queries], dtype=int)
    width = max(1, int(n.max()) if n_q else 1)
    da = np.zeros((n_q, width))
    do = np.zeros((n_q, width))
    valid = np.zeros((n_q, width), dtype=bool)
    for i, q in enumerate(queries):
        da[i, :n[i]] = [v or 0.0 for v in q["da"]]
        do[i, :n[i]] = [v or 0.0 for v in q["do_agent"]]
        valid[i, :n[i]] = True
    # top-k counts per query: max(1, int(p * N)), all when p >= 1
    counts = {k: np.array([len_ if k >= 1.0 else max(1, int(k * len_)) for len_ in n], dtype=int) for k in TOP_KS}
    half = (len(ALPHAS) * len(BETAS) - 1) * len(TOP_KS) * len(WEIGHTS)
    out = np.empty((2 * half, n_q))
    rows = np.arange(n_q)
    j = 0
    for a, b in product(ALPHAS, BETAS):
        if (a, b) == (0, 0):
            continue
        risk = np.maximum(0.0, np.maximum(a * da, b * do))
        risk = np.where(valid, risk, -np.inf)
        ordered = -np.sort(-risk, axis=1)
        finite = np.where(np.isfinite(ordered), ordered, 0.0)
        csum = np.cumsum(finite, axis=1)
        top_max = np.where(n > 0, finite[:, 0], 0.0)
        for k in TOP_KS:
            c = np.maximum(counts[k], 1)
            mean_top = np.where(n > 0, csum[rows, c - 1] / c, 0.0)
            for w in WEIGHTS:
                s = np.clip((1 - w) * mean_top + w * top_max if w > 0 else mean_top, 0.0, 1.0)
                out[j] = 1.0 - s
                out[half + j] = s
                j += 1
    return out
