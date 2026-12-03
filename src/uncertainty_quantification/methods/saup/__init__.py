"""SAUP, Situation Awareness Uncertainty Propagation (``method.SaupUQ``,
registered as ``saup``): its training-free variants SAUP-P and SAUP-D and
the uniform RMS, from the paper's text (``NOTICE.md``; no code released).
Its propagation and weights (``aggregate``), its distance (``distance``:
RoBERTa SQuAD v2) and the texts it reads (``trajectory``).  Its agent steps
and step uncertainty U_i are RUPA's (``shared.agent_steps``,
``shared.step_u``), read from RUPA's files when saved."""

from .aggregate import position_weights, weighted_rms

__all__ = ["position_weights", "weighted_rms"]
