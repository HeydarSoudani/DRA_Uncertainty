# NOTICE

This package ports parts of **RUPA** (Relational Uncertainty Propagation for Agents):

- Repository: https://github.com/icip-cas/RUPA (commit `3665f198d361a9331a57cbbe86d69bcd9e37c85a`, 2026-09-29)
- Paper: "From Sequence to Structure: Relational Uncertainty Propagation for LLM Agents",
  arXiv 2608.16002.

Ported to Python from it: the scoring, `agent-tracer/src/tau2/metrics/trajectory_tau.py`
(`trajectory_tau.py`; verbatim but for one split of its entry point into building the states
and scoring them, stated in its docstring), and the configuration search's sampling and ranking,
`scripts/evaluation/optimize_trajectory_tau_parameters.py` (`tuning.py`).

The repository states no license at its root. `trajectory_tau.py` sits in its `agent-tracer/`
folder, a fork of Sierra Research's tau2-bench under the MIT License (Copyright (c) 2025 Sierra
Research; `agent-tracer/LICENSE`).

Not from RUPA: `nodes.py` (our trajectories as its messages) and `method.py`; nor the agent steps
and the agent's token logprobs per step it reads (`shared/agent_steps.py`, `shared/agent_logprobs.py`);
its U_i, the mean -logprob of a step's tokens (`shared/token_measures.py`), is the formula of
`get_uncertainty_stats` in `agent-tracer/src/tau2/metrics/uncertainty.py`.
