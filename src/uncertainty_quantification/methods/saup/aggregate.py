"""SAUP's propagation: the weighted root mean square of the step
uncertainties (Eq. 1), and the training-free situational weights.

    U_agent = sqrt( (1/N) * sum_i (W_i * U_i)^2 )

over the N agent steps.  The paper adds "an extra logical term for
numerical stability" but never defines it: none here.

Weights (one per step, i from 1):

* position (SAUP-P, "greater weight to steps closer to the final answer";
  the paper gives no formula): W_i = i / N, 1 at the answer step;
* distance (SAUP-D, Algorithm 1's plain distance): W_i = D_a,i + D_o,i;
* uniform (the paper's RMS row of its simple propagation, Table 3): W_i = 1.

Confidence, in (0, 1], higher = more likely correct: 1 / (1 + U_agent)
for every weighting (U_i, the mean -logprob of a step's tokens, has no
upper bound; a distance is in [1, inf); RUPA's map of its τ).  Decreasing
in U_agent: the ranking (AUROC) is U_agent's.
"""

import math
from typing import List, Sequence


def weighted_rms(u: Sequence[float], w: Sequence[float]) -> float:
    """U_agent of Eq. 1 (*u* and *w* of the same length, at least one)."""
    return math.sqrt(sum((wi * ui) ** 2 for ui, wi in zip(u, w)) / len(u))


def position_weights(n: int) -> List[float]:
    """W_i = i / n, i = 1..n."""
    return [i / n for i in range(1, n + 1)]


def confidence(u_agent: float) -> float:
    """1 / (1 + U_agent), for U_agent in [0, inf)."""
    return 1.0 / (1.0 + u_agent)
