"""Self-consistency: N new runs of the agent from the question (``--uq-method self_consistency``).

Paper:        Wang et al., "Self-Consistency Improves Chain of Thought
              Reasoning in Language Models", ICLR 2023 (arXiv 2203.11171);
              as run on retrieval-augmented reasoning in R2C, Soudani et al.,
              "Uncertainty Quantification for Retrieval-Augmented Reasoning",
              SIGIR 2026 (arXiv 2510.11483).
Code:         https://github.com/HeydarSoudani/R2C, commit f8bca17,
              ``run_uncertainty_estimation/consistency_methods/self_consistency.py``
              (``SelfConsistency``), scored by ``ue_methods/majority_voting.py``.

What it does.  The agent runs again N times from the question, with its own
model, settings and search tool; the confidence is the share of the N
answers equivalent to the agent's answer (``shared.answer_equivalence``).

As R2C's code: each new run is a full ``inference`` from the question.
Where it departs (``shared.resampling``): N = 5 (R2C 10).  The new runs
decode with the agent's own sampling (``utils.models.AGENT_SAMPLING``:
temperature 1.0, as R2C's ``consistency_temperature``).

Files: ``shared.resampling`` (one step line per new run; ``cut`` 0).
"""

from typing import List, Optional, Tuple

from ...base import Score
from ...shared.resampling import N_SAMPLES, ResamplingMethod, SampleInput, SamplePlan, self_consistency_plans


class SelfConsistencyUQ(ResamplingMethod):
    """Agreement of N new runs from the question with the agent's answer."""

    name = "self_consistency"
    description = (f"share of {N_SAMPLES} new runs of the agent from the question whose answer is equivalent to its "
                   "answer (self-consistency, as in R2C's code)")
    scores = (Score("Self-consistency", "self_consistency", "confidence", headline=True),)

    def plan_samples(self, given: SampleInput) -> Tuple[List[SamplePlan], Optional[str]]:
        return self_consistency_plans(self.n_samples), None
