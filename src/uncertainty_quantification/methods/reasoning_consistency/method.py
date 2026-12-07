"""Reasoning consistency: N new runs from a random search step of the trajectory (``--uq-method reasoning_consistency``).

Paper:        R2C, Soudani et al., "Uncertainty Quantification for
              Retrieval-Augmented Reasoning", SIGIR 2026 (arXiv 2510.11483):
              its baseline that regenerates from a middle step.
Code:         https://github.com/HeydarSoudani/R2C, commit f8bca17,
              ``run_uncertainty_estimation/consistency_methods/reasoning_consistency.py``
              (``ReasoningConsistency``), scored by ``ue_methods/majority_voting.py``.

What it does.  Each new run keeps the trajectory's first k search
iterations and the agent goes on from there (k drawn at random among the
search iterations), with its own model, settings and search tool; the
confidence is the share of the N answers equivalent to the agent's answer.

As R2C's code: N draws of k with replacement over the search steps
(``random.choice``), grouped by k in the order first drawn (``Counter``);
the run keeps ``trace[:k]`` and regenerates step k onward
(``partial_inference_middle_step``).  A trajectory without a search
iteration falls back to self-consistency (``fallback``).
Where it departs (``shared.resampling``): a step is one agent iteration;
N = 5 (R2C 10).  The new runs decode with the agent's own sampling
(temperature 1.0, as R2C's ``consistency_temperature``).

Files: ``shared.resampling`` (``cut`` = k).
"""

from collections import Counter
from typing import List, Optional, Tuple

from ...base import Score
from ...shared.resampling import N_SAMPLES, ResamplingMethod, SampleInput, SamplePlan, self_consistency_plans


class ReasoningConsistencyUQ(ResamplingMethod):
    """Agreement of N new runs from random search steps with the agent's answer."""

    name = "reasoning_consistency"
    description = (f"share of {N_SAMPLES} new runs of the agent, each from a random search iteration of its trajectory, "
                   "whose answer is equivalent to its answer (R2C's reasoning consistency)")
    scores = (Score("Reasoning consistency", "reasoning_consistency", "confidence", headline=True),)

    def plan_samples(self, given: SampleInput) -> Tuple[List[SamplePlan], Optional[str]]:
        if not given.turns:
            return self_consistency_plans(self.n_samples), "self_consistency"
        points = [given.rng.choice(range(len(given.turns))) for _ in range(self.n_samples)]
        plans = []
        for k, repeat in Counter(points).items():
            plans += [SamplePlan(prefix=given.turns[:k], cut=k) for _ in range(repeat)]
        return plans, None
