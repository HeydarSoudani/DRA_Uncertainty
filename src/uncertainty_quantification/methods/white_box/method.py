"""The white-box baselines on the agent's token logprobs: SP, perplexity,
mean token entropy and self-certainty (``--uq-method sp | perplexity | mte |
self_certainty``).

Paper:  Vazhentsev et al., "Bayesian Evidence Fusion for Uncertainty
        Quantification of AI Agents", arXiv 2611.35777 (2026), Sec. 4,
        App. B.1 (the formulas, the three aggregations), Sec. 5.3 (the
        aggregation that works best per task);
        self-certainty from Kang, Zhao and Song, "Scalable Best-of-N
        Selection for Large Language Models via Self-Certainty", arXiv
        2502.18581 (Eq. 9).
Code:   none released (the paper's code is "supplementary material", not
        public, 2026-12-07); the formulas are the paper's
        (``shared.token_measures``), the estimators as LM-Polygraph's
        (``MaximumSequenceProbability``, ``Perplexity``, ``MeanTokenEntropy``).

What it does (no LLM call, no GPU).  Each agent step (``shared.agent_steps``:
one per search iteration, then the answer turn) gets the method's
uncertainty u_t over the tokens the agent generated at that step
(``shared.agent_logprobs``: its reasoning and its tool call or answer, the
chat template's markup dropped).  The paper aggregates them three ways, the
value at the last step, the mean and the maximum over the trajectory
(App. B.1), and reports all three; the last step works best on its
retrieval and interactive tasks (Sec. 5.3), the headline here, the others
saved and scored beside it.  The last step is the answer turn (its calls,
or the forced answer).

The confidence each score is evaluated on is -u (higher = more likely
correct), by AUROC only (``Score.probability`` False): none of the four is
a probability of a correct answer.  The paper ranks by u with PRR@0.5
(App. B.2); AUROC here, the uq evaluation's ranking metric for every
method.

Where it departs from the paper, and why:
* The tokens of a step: the paper does not say whether n_t counts the
  thinking and tool-call tokens; here every generated token of the step's
  calls, markup dropped (our agents' reasoning is their only text).
* Self-certainty's k: not stated; the saved alternatives
  (``AGENT_TOP_LOGPROBS``, 20; MTE's k), less those vLLM reports masked
  (``-inf``: a few tokens of each tool call, under the tool grammar;
  ``utils.run_files.logprobs``).  Those tokens (3 per call on gpt-oss:
  ``{"``, ``query``, ``":"``) read about twice as certain as other
  near-certain tokens (mean KL ~20 against ~10, 2026-12-07), a small pull
  towards confidence on a short search step; kept, as every method counts
  the same tokens.
* Self-certainty's sign: the paper "reverses" the KL to an uncertainty;
  u = -KL here.

Records of a query (its line of ``uq/{method}/queries.jsonl``, read back by ``utils.run_files.uq``), schema_version 1::

    line 1  {"record": "meta", "schema_version": 1, "query_id": "q1", "question": "...",
             "agent_steps": 7, "searches": 12, "tokens_scored": 5210, "markup_tokens": 160,
             "dropped_calls": 0}
    steps   {"record": "step", "query_id": "q1", "step": 1, "kind": "search", "searches": 2,
             "calls": 1, "tokens": 512, "u": 0.41}
    last    {"record": "final", "query_id": "q1", "confidence_last": .., "confidence_mean": ..,
             "confidence_max": .., "u_last": .., "u_mean": .., "u_max": .., "u": [0.41, ...],
             "error": null}

``u`` holds one value per agent step, None for a step without tokens.  A
query without its logprobs file, without agent steps, or with a step without
tokens has ``error`` and no score, as every method on the agent's tokens
(``shared.agent_logprobs.step_uncertainties``).
"""

from typing import Any, Callable, ClassVar, Dict, Optional

from utils.models import AGENT_TOP_LOGPROBS
from utils.run_files.uq import Precise

from ...base import DocsOf, Score, UQMethod, UQOutput, UQScorer
from ...shared.agent_logprobs import AgentTokenizer, StepTokens, agent_tokenizer, step_uncertainties
from ...shared.saved_query import SavedQuery
from ...shared.token_measures import mean_token_entropy, perplexity, self_certainty, sequence_nll

#: The paper.
PAPER = "arXiv 2611.35777 (App. B.1, Sec. 5.3); no code released"
#: The trajectory-level aggregates (App. B.1), the headline first.
AGGREGATES = ("last", "mean", "max")


class WhiteBoxUQ(UQMethod):
    """A white-box baseline: its step uncertainty (:meth:`step_u`), the three
    aggregates and their confidences, -u (module docstring)."""

    name: ClassVar[str] = ""
    #: The score's name in ``metrics.md``.
    label: ClassVar[str] = ""
    tasks = ("qa",)
    uses_llm = False
    needs_logprobs = True
    schema_version = 1
    eval_min_schema = 1
    #: Its formula, recorded in the settings.
    formula: ClassVar[str] = ""

    @classmethod
    def make_scores(cls) -> tuple:
        return tuple(Score(f"{cls.label} ({agg})", f"{cls.name}_{agg}", f"confidence_{agg}",
                           headline=agg == AGGREGATES[0], probability=False) for agg in AGGREGATES)

    @staticmethod
    def step_u(step: StepTokens) -> Optional[float]:
        """The step's uncertainty (None without tokens)."""
        raise NotImplementedError

    def settings(self) -> Dict[str, Any]:
        return {**super().settings(), "paper": PAPER, "formula": self.formula, "top_k": AGENT_TOP_LOGPROBS,
                "aggregates": list(AGGREGATES), "confidence": "-u",
                "tokens": "every generated token of the step, markup dropped"}

    def new_scorer(self) -> "WhiteBoxScorer":
        return WhiteBoxScorer(self.ctx.run_dir, self.step_u, agent_tokenizer(self.ctx.run_config))


class WhiteBoxScorer(UQScorer):
    """One query at a time: u per step, its aggregates and confidences."""

    def __init__(self, run_dir, step_u: Callable[[StepTokens], Optional[float]], tokenizer: AgentTokenizer) -> None:
        self.run_dir = run_dir
        self.step_u = step_u
        self.tokenizer = tokenizer

    def score(self, saved: SavedQuery, docs_of: Optional[DocsOf],
              progress: Callable[[str], None]) -> UQOutput:
        us = step_uncertainties(self.run_dir, saved, self.tokenizer, self.step_u)
        final: Dict[str, Any] = {**{f"confidence_{a}": None for a in AGGREGATES},
                                 **{f"u_{a}": None for a in AGGREGATES},
                                 "u": [line["u"] for line in us.lines] or None, "error": us.error}
        if us.error:
            return UQOutput(meta=us.meta, steps=us.lines, final=final)
        u = us.u
        for agg, value in {"last": u[-1], "mean": sum(u) / len(u), "max": max(u)}.items():
            final[f"u_{agg}"] = Precise(value)
            final[f"confidence_{agg}"] = Precise(-value)
        return UQOutput(meta=us.meta, steps=us.lines, final=final)


class SequenceProbabilityUQ(WhiteBoxUQ):
    name = "sp"
    label = "SP"
    description = "Sequence probability: -sum of the token log-probabilities per step; last/mean/max over steps"
    formula = "u = -sum_j log p_j"

    @staticmethod
    def step_u(step):
        return sequence_nll(step)


class PerplexityUQ(WhiteBoxUQ):
    name = "perplexity"
    label = "Perplexity"
    description = "Perplexity: exp of the mean token negative log-probability per step; last/mean/max over steps"
    formula = "u = exp(-(1/n) sum_j log p_j)"

    @staticmethod
    def step_u(step):
        return perplexity(step)


class MeanTokenEntropyUQ(WhiteBoxUQ):
    name = "mte"
    label = "MTE"
    description = (f"Mean token entropy over the top-{AGENT_TOP_LOGPROBS} renormalized distributions per step; "
                   "last/mean/max over steps")
    formula = f"u = (1/n) sum_j H(top-{AGENT_TOP_LOGPROBS} renormalized)"

    @staticmethod
    def step_u(step):
        return mean_token_entropy(step)


class SelfCertaintyUQ(WhiteBoxUQ):
    name = "self_certainty"
    label = "Self-certainty"
    description = (f"Self-certainty (Kang et al. 2025): mean KL(U || p) of the raw top-{AGENT_TOP_LOGPROBS} "
                   "log-probabilities per step, reversed; last/mean/max over steps")
    formula = "u = -(1/n) sum_j [-(1/k) sum_top-k log p - log k], k the unmasked alternatives"

    @staticmethod
    def step_u(step):
        value = self_certainty(step)
        return None if value is None else -value


for _cls in (SequenceProbabilityUQ, PerplexityUQ, MeanTokenEntropyUQ, SelfCertaintyUQ):
    _cls.scores = _cls.make_scores()
