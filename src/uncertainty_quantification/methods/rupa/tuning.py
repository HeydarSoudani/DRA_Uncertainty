"""RUPA's configuration search, ported from icip-cas/RUPA (commit 3665f19,
``scripts/evaluation/optimize_trajectory_tau_parameters.py``; ``NOTICE.md``):
:data:`N_RANDOM` configurations drawn by :func:`sample_config` from
``random.Random(SEED)``, ranked by AUROC of ``tau_confidence`` against task
success, ties broken by AUPRC (:func:`rank_key`); the first best is kept.

RUPA searches and reports on the same runs; the evaluation searches on each
fold's training part only (``evaluation.uq.rupa``).
"""

import random
from typing import List, Tuple

from .trajectory_tau import TrajectoryTAUConfig

#: Configurations drawn (the script's ``--n-random`` default).
N_RANDOM = 200
#: The draw's seed (the script's ``--seed`` default).
SEED = 42


def sample_config(rng: random.Random) -> TrajectoryTAUConfig:
    """One configuration, drawn as the original draws it."""
    alpha = rng.uniform(0.2, 2.5)
    beta = rng.uniform(0.2, 2.5)

    raw_weights = [
        rng.uniform(0.05, 1.0),
        rng.uniform(0.05, 1.0),
        rng.uniform(0.05, 1.0),
        rng.uniform(0.05, 1.0),
    ]
    weight_sum = sum(raw_weights)
    momentum_weight, repetition_weight, observation_weight, stagnation_weight = [
        value / weight_sum for value in raw_weights
    ]

    interaction_goal_weight = rng.uniform(0.2, 0.9)
    interaction_user_weight = 1.0 - interaction_goal_weight

    history_decay = rng.uniform(0.55, 0.98)
    uncertainty_decay = rng.uniform(0.55, 0.98)
    recent_window = rng.randint(3, 8)
    novelty_window = rng.randint(2, 6)
    graph_weight = rng.uniform(0.05, 0.60)
    graph_uncertainty_weight = rng.uniform(0.10, 0.70)
    graph_edge_decay = rng.uniform(0.60, 0.98)
    graph_max_neighbors = rng.randint(4, 12)

    return TrajectoryTAUConfig(
        alpha=alpha,
        beta=beta,
        momentum_weight=momentum_weight,
        repetition_weight=repetition_weight,
        observation_weight=observation_weight,
        stagnation_weight=stagnation_weight,
        interaction_goal_weight=interaction_goal_weight,
        interaction_user_weight=interaction_user_weight,
        history_decay=history_decay,
        uncertainty_decay=uncertainty_decay,
        recent_window=recent_window,
        novelty_window=novelty_window,
        graph_weight=graph_weight,
        graph_uncertainty_weight=graph_uncertainty_weight,
        graph_edge_decay=graph_edge_decay,
        graph_max_neighbors=graph_max_neighbors,
    )


def search_configs() -> List[TrajectoryTAUConfig]:
    """The :data:`N_RANDOM` configurations of the search, in draw order."""
    rng = random.Random(SEED)
    return [sample_config(rng) for _ in range(N_RANDOM)]


def rank_key(auroc: float, auprc: float) -> Tuple[float, float]:
    """The search's ranking: AUROC, then AUPRC (higher is better)."""
    return (auroc, auprc)
