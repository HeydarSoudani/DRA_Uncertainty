"""RRR consistency (retrieval-retained reasoning): N new answer turns after the whole trajectory (``--uq-method rrr_consistency``).

Paper:        R2C, Soudani et al., "Uncertainty Quantification for
              Retrieval-Augmented Reasoning", SIGIR 2026 (arXiv 2510.11483):
              its baseline that regenerates the last step only.
Code:         https://github.com/HeydarSoudani/R2C, commit f8bca17,
              ``run_uncertainty_estimation/consistency_methods/rrr_consistency.py``
              (``RRRConsistency``), scored by ``ue_methods/majority_voting.py``.

What it does.  Every search iteration of the trajectory is kept as it was
(its retrieval retained) and the agent writes its answer turn again, N
times, without tools; the confidence is the share of the N answers
equivalent to the agent's answer.

As R2C's code: the trace up to the last step is kept and the last step is
generated again (``partial_inference_last_step``), no new retrieval.
Where it departs, and why (``shared.resampling`` for the rest):
* R2C starts each new last step from a prefix of the old one (its first
  10% to 40% of words, spread over the N runs) and lets the model finish
  it.  The agents' reasoning cannot be prefilled through the API (OpenAI
  Responses, OpenRouter), so the whole answer turn is generated again
  (user decision 2026-12-01): the diversity comes from the agent's own
  sampling.
* The answer turn has no tool (``run_from_prefix(answer_only=True)``), so
  the retrieval stays the trajectory's; a tool call the model makes anyway
  ends the run with the agent's forced final answer.
* N = 5 (R2C 10).

Files: ``shared.resampling`` (``cut`` = the iterations, ``answer_only`` true).
"""

from typing import List, Optional, Tuple

from ...base import Score
from ...shared.resampling import N_SAMPLES, ResamplingMethod, SampleInput, SamplePlan, last_step_plans


class RrrConsistencyUQ(ResamplingMethod):
    """Agreement of N new answer turns after the whole trajectory with the agent's answer."""

    name = "rrr_consistency"
    description = (f"share of {N_SAMPLES} new answer turns of the agent after its whole trajectory (no new search) "
                   "whose answer is equivalent to its answer (R2C's retrieval-retained reasoning consistency)")
    scores = (Score("RRR consistency", "rrr_consistency", "confidence", headline=True),)

    def plan_samples(self, given: SampleInput) -> Tuple[List[SamplePlan], Optional[str]]:
        return last_step_plans(given.turns, self.n_samples), None
