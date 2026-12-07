"""RUPA, Relational Uncertainty Propagation for Agents (``method.RupaUQ``,
registered as ``rupa``): ported from icip-cas/RUPA (``NOTICE.md``).  Its
scoring (``trajectory_tau``), the trajectory as its messages (``nodes``)
and its configuration search (``tuning``; the uq
stage scores every configuration, the evaluation picks one out of fold).
Its agent steps and step uncertainty U_i (the agent's mean -logprob per
step) are shared with SAUP: ``shared.agent_steps``, ``shared.agent_logprobs``
and ``shared.token_measures``."""

from .trajectory_tau import TrajectoryTAUConfig, build_states, score_states
from .tuning import N_RANDOM, rank_key, search_configs

__all__ = ["N_RANDOM", "TrajectoryTAUConfig", "build_states", "rank_key", "score_states", "search_configs"]
