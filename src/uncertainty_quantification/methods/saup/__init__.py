"""SAUP, Situation Awareness Uncertainty Propagation (``method.SaupUQ``,
registered as ``saup``): its training-free variants SAUP-P and SAUP-D and
the uniform RMS, from the paper's text (``NOTICE.md``; no code released).
Its propagation and weights (``aggregate``), its distance (``distance``:
RoBERTa SQuAD v2) and the texts it reads (``trajectory``).  Its agent steps
and step uncertainty U_i (Eq. 3: the agent's mean -logprob per step) are
RUPA's (``shared.agent_steps``, ``shared.agent_logprobs``,
``shared.token_measures``)."""

from .aggregate import position_weights, weighted_rms

__all__ = ["position_weights", "weighted_rms"]
