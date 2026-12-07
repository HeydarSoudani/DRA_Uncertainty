"""The token-level uncertainty measures of one agent step
(``shared.agent_logprobs.StepTokens``): the white-box baselines
(``methods.white_box``) and the step uncertainty U_i of the propagation
methods (``rupa``, ``saup``, ``tracer``).

White-box baselines, as Vazhentsev et al., "Bayesian Evidence Fusion for
Uncertainty Quantification of AI Agents" (arXiv 2611.35777, App. B.1)
define them per step t over its n_t generated tokens (p_tj the chosen
token's probability; higher = more uncertain):

    SP    u = -sum_j log p_tj
    PPL   u = exp(-(1/n_t) sum_j log p_tj)
    MTE   u = (1/n_t) sum_j H(p_tj), each distribution its top-k tokens
          (k = 20) renormalized to sum to one (the paper's text; its
          formula sums over the whole vocabulary V, which is not saved)
    SC    u = -(1/n_t) sum_j KL(U || p_tj), KL(U || p) approximated with the
          raw (not renormalized) top-k log-probabilities:
          -(1/k) sum_{v in top-k} log p(v) - log k

MTE and SC read only the alternatives vLLM did not report masked (``-inf``,
``utils.run_files.logprobs.unmask``: a few tokens of each tool call, under
the tool grammar): k is their number per token.

The step uncertainty of the propagation methods:

    mean_nll  (1/n_t) sum_j -log p_tj: SAUP's Eq. 3 (the length-normalized
              log-likelihood of the step's thought and action tokens, its
              sign flipped so higher = more uncertain) and RUPA's
              ``normalized_entropy`` (agent-tracer ``get_uncertainty_stats``:
              the mean of -logprob over every token of the message)
    tracer_u  TRACER's Eq. 7 (agent-tracer ``calculate_normalized_entropy``,
              verbatim): the mean -log p over the content tokens, those with
              p <= exp(-0.05) (the code's pi_0) that are not a stop word,
              punctuation or a number; 1e-4 when none is left
"""

import math
from typing import Callable, Optional

import numpy as np

from .agent_logprobs import StepTokens

#: TRACER's content filter (sinatayebati/agent-tracer
#: ``src/tau2/metrics/uncertainty.py``, ``STOP_WORDS``), verbatim.
TRACER_STOP_WORDS = {
    # Common stop words
    "the", "is", "are", "was", "were", "be", "been", "being",
    "a", "an", "to", "of", "in", "on", "at", "for", "with",
    "from", "by", "as", "or", "and", "but", "if", "then",
    "this", "that", "these", "those", "it", "its", "i", "you",
    "he", "she", "we", "they", "my", "your", "his", "her",
    "am", "can", "will", "would", "could", "should", "may",
    "have", "has", "had", "do", "does", "did",
    # Filler phrases (split into tokens)
    "please", "sorry", "wait", "help", "need", "want",
    # Structural/formatting tokens
    "[tool_call]", "\\n", "\n", " ", "", ".", ",", "!", "?",
    ":", ";", "-", "(", ")", "[", "]", "{", "}", "'", '"',
}
#: TRACER's high-probability cut: a token with logprob above it is skipped.
TRACER_LOGPROB_CUT = -0.05
#: TRACER's value when no content token is left.
TRACER_EMPTY = 1e-4


def _finite_rows(top: np.ndarray):
    """Each row's finite top-k log-probabilities (a mask and the values, -inf
    replaced by 0)."""
    mask = np.isfinite(top)
    return mask, np.where(mask, top, 0.0)


def sequence_nll(step: StepTokens) -> Optional[float]:
    """SP: -sum log p (None without tokens)."""
    return float(-step.logprobs.sum()) if len(step) else None


def perplexity(step: StepTokens) -> Optional[float]:
    """PPL: exp(-mean log p) (None without tokens)."""
    return float(math.exp(-step.logprobs.mean())) if len(step) else None


def mean_nll(step: StepTokens) -> Optional[float]:
    """The mean -log p of the step's tokens (None without tokens)."""
    return float(-step.logprobs.mean()) if len(step) else None


def mean_token_entropy(step: StepTokens) -> Optional[float]:
    """MTE: the mean entropy of the renormalized top-k distributions (None
    without tokens)."""
    if not len(step):
        return None
    mask, lp = _finite_rows(step.top_logprobs)
    shifted = np.where(mask, lp - np.max(np.where(mask, lp, -np.inf), axis=1, keepdims=True), 0.0)
    norm = np.log(np.where(mask, np.exp(shifted), 0.0).sum(axis=1, keepdims=True))
    logp = shifted - norm                       # the renormalized log-probabilities
    p = np.where(mask, np.exp(logp), 0.0)
    return float(np.mean(-(p * np.where(mask, logp, 0.0)).sum(axis=1)))


def self_certainty(step: StepTokens) -> Optional[float]:
    """Self-certainty: the mean KL(U || p) of the raw top-k
    log-probabilities, -(1/k) sum log p - log k per token (higher = more
    confident; None without tokens)."""
    if not len(step):
        return None
    mask, lp = _finite_rows(step.top_logprobs)
    k = mask.sum(axis=1)
    kl = -lp.sum(axis=1) / np.maximum(k, 1) - np.log(np.maximum(k, 1))
    return float(np.mean(kl))


def tracer_u(step: StepTokens, token_text: Callable[[int], str]) -> float:
    """TRACER's U_i (``calculate_normalized_entropy``; module docstring);
    *token_text*: a token id's text."""
    total, count = 0.0, 0
    for tid, logprob in zip(step.token_ids, step.logprobs):
        if logprob > TRACER_LOGPROB_CUT:
            continue
        cleaned = token_text(int(tid)).strip().lower().strip('.,!?;:()[]{}"\'-')
        if not cleaned or cleaned in TRACER_STOP_WORDS:
            continue
        if cleaned.replace('.', '').replace('-', '').isdigit():
            continue
        total += -float(logprob)
        count += 1
    return total / count if count else TRACER_EMPTY
