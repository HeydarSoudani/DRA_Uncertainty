"""SAUP on the agent's trajectory, its training-free variants SAUP-P and
SAUP-D (``--uq-method saup``; its U_i the agent's own token uncertainty).

Paper:  "SAUP: Situation Awareness Uncertainty Propagation on LLM Agent"
        (Zhao et al., ACL 2025), arXiv 2412.01033.
Code:   none released by its authors (``NOTICE.md``); this follows the
        paper's text (arXiv v1 source: Eq. 1, Eq. 3, Algorithm 1, Sec. 3.3).
        Another group's version, agent-tracer's ``calculate_saup_score``
        (in the TRACER and RUPA repositories), weighs U_i by
        1 + alpha*Da + beta*Do_agent + gamma*Do_user from embedding
        distances; RUPA's GAIA evaluation has no Da/Do and so scores the
        uniform RMS, our "RMS (uniform)".  Not run here.

What it does (no LLM call; the distance model on a GPU of the job, ``needs_gpu``).  Each agent step
(``shared.agent_steps``: one per search iteration, all its searches in it,
then the answer turn) has its step uncertainty U_i and a situational weight
W_i; the agent's uncertainty is their weighted root mean square, U_agent =
sqrt((1/N) sum (W_i U_i)^2) (``aggregate``).  Three weightings, three
scores:

* "SAUP-P": position weights, W_i = i / N;
* "SAUP-D": distance weights, W_i = D_a,i + D_o,i, with D_a,i =
  Dis(question, Z_i) (the question against the trajectory up to and
  including step i) and D_o,i = Dis(A_i, O_i) (a search query against its
  documents; the mean over the step's searches that returned documents, 0
  when none did and at the answer step, which observes nothing); Dis is the
  inverse of a RoBERTa SQuAD v2 score (``distance``, texts in
  ``trajectory``).  A search query is no question, so D_o is heavy-tailed
  (trqa_test wiki1: median ~470, up to ~1e8; D_a median ~3) and U_agent
  of SAUP-D reaches ~1e7: the paper's distance, kept;
* "RMS (uniform)": W_i = 1, the paper's unweighted propagation (its
  Table 3).

Each confidence is 1 / (1 + U_agent) (``aggregate.confidence``; U_i has no
upper bound), a ranking only: scored by AUROC, not Brier or ECE
(``Score.probability``).

U_i, the paper's Eq. 3: the length-normalized log-likelihood of the step's
thought and action tokens, its sign flipped (higher = more uncertain): the
mean -logprob of the tokens the agent generated at the step
(``shared.agent_logprobs``: its reasoning and its tool call or answer, the
chat template's markup dropped; ``shared.token_measures.mean_nll``), from
the run's saved logprobs (an agent on vLLM).  RUPA's U_i is the same.

A query with a step without tokens (an answer step whose forced answer
failed), or without agent steps, is saved with ``error`` and no score.

Where it departs from the paper, and why:
* Steps: one per search iteration (the paper's ReAct step has one action);
  D_o is the mean over its searches.
* What the paper leaves out, chosen here: SAUP-P's W_i = i / N (it says
  only "greater weight to steps closer to the final answer"); no "extra
  logical term" (named, never defined); Dis's checkpoint and score
  (``distance``); the question as the question and Z_i as the context in
  D_a (the paper writes Dis(Z_n, Q)); the confidence map (none given).
* Not run: SAUP-PD (its balance factor is not given) and SAUP-HMMD (an HMM
  trained on hand-labelled trajectory states).
* Another reproduction, not followed: Vazhentsev et al., "Bayesian Evidence
  Fusion for Uncertainty Quantification of AI Agents" (arXiv 2611.35777,
  App. B.1) run SAUP with MTE as U_t, embedding distances and weights from
  a Gaussian HMM fitted without labels.  Here U_i is the paper's Eq. 3 and
  the weights its training-free surrogates (Algorithm 1); their positional
  weights t/N are SAUP-P's.

Run: ``uq/saup/``.  The distance model is recorded in the run's settings:
another one runs every query again.

Its line of ``uq/saup/queries.jsonl`` (``utils.run_files.uq``), schema_version 4::

    {"query_id": "q1",
     "meta": {"agent_steps": 7, "searches": 12, "tokens_scored": 5210, "markup_tokens": 160,
              "dropped_calls": 0, "distance_windows": 85},
     "step_scores": {"step": [1, 2, ...], "u": [0.31, ...]},
     "final": {"confidence_p": 0.71, "confidence_d": 0.45, "confidence_rms": 0.66, "u_agent_p": 0.29,
               "u_agent_d": 1.22, "u_agent_rms": 0.34, "error": null}}

and its detail file ``uq/saup/queries/{qid}.jsonl``, one line per step::

    {"record": "step", "step": 1, "kind": "search", "searches": 2, "calls": 1, "tokens": 512,
     "w_position": 0.14, "d_a": 3.2, "d_o": 1.4, "observed_searches": 2, "w_distance": 4.6}

``u`` has one value per agent step, None where a step has none.  A query
without a score has step lines with the U fields only and no weights.

Schema 2 (2026-12-07): U_i from the agent's token logprobs (Eq. 3), every
confidence 1 / (1 + U_agent), no LLM; schema 1's U was a judge LLM's
(``--step-u``, removed).
Schema 3 (2026-12-08): the summary line and detail file of
``utils.run_files.uq``; ``u`` in ``step_scores``, the weights only in the
steps.
Schema 4 (2026-12-09): confidences and U below 1 saved to 7 significant
digits (``utils.run_files.uq.Precise``): SAUP-D's, ~1e-6, tied at 6
decimals.
"""

from typing import Any, Callable, Dict, List, Optional

from utils.run_files.uq import Precise

from ...base import DocsOf, Score, UQMethod, UQOutput, UQScorer
from ...shared.agent_logprobs import AgentTokenizer, agent_tokenizer, step_uncertainties
from ...shared.saved_query import SavedQuery
from ...shared.token_measures import mean_nll
from . import distance
from .aggregate import confidence, position_weights, weighted_rms
from .distance import QueryDistances, SquadModel
from .trajectory import step_actions, step_calls, step_text

#: The paper.
PAPER = "arXiv 2412.01033 (ACL 2025); no code released"


class SaupUQ(UQMethod):
    """U_i per step, three weightings, the weighted RMS (module docstring)."""

    name = "saup"
    description = ("SAUP-P and SAUP-D: weighted RMS of the agent's step token uncertainty (mean -logprob, Eq. 3) "
                   "with position or question/observation distance weights (RoBERTa SQuAD v2, on a GPU), and "
                   "the uniform RMS")
    tasks = ("qa",)
    uses_llm = False
    reads_documents = True
    needs_logprobs = True
    #: Its distance model: on the CPU no query of a 64-query run finished
    #: in 10 minutes (94 cores, 2026-12-07).
    needs_gpu = True
    schema_version = 4
    step_scores = ("u",)
    scores = (Score("SAUP-P", "saup_p", "confidence_p", probability=False),
              Score("SAUP-D", "saup_d", "confidence_d", headline=True, probability=False),
              Score("RMS (uniform)", "saup_rms", "confidence_rms", probability=False))

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.model: Optional[SquadModel] = None

    def settings(self) -> Dict[str, Any]:
        """The paper, U, the weights and confidences, and the distance model
        (another distance model: run again)."""
        return {**super().settings(), "paper": PAPER, "max_passage_tokens": self.max_passage_tokens(),
                "u": "mean -logprob of the step's generated tokens, markup dropped (Eq. 3)",
                "weights": {"position": "i / N", "distance": "D_a + D_o (D_o: mean over searches with documents; "
                                                             "0 when none, answer step 0)", "uniform": 1},
                "confidence": "1 / (1 + U_agent)", "distance": distance.settings()}

    def serve(self):
        import contextlib

        @contextlib.contextmanager
        def loaded():
            self.model = SquadModel().load(self.ctx.gpu_ids[0] if self.ctx.gpu_ids else None)
            try:
                yield
            finally:
                self.model.unload()
                self.model = None
        return loaded()

    def new_scorer(self) -> "SaupScorer":
        if self.model is None:
            raise RuntimeError("saup: enter serve() first (it loads the distance model)")
        return SaupScorer(self.ctx.run_dir, agent_tokenizer(self.ctx.run_config), self.model,
                          self.max_passage_tokens())


class SaupScorer(UQScorer):
    """One query at a time: its U per step from the agent's tokens, then the
    distances and the three weightings."""

    def __init__(self, run_dir, tokenizer: AgentTokenizer, model: SquadModel,
                 max_passage_tokens: Optional[int]) -> None:
        self.run_dir = run_dir
        self.agent_tokenizer = tokenizer
        self.model = model
        self.tokenizer = model.new_tokenizer()
        self.max_passage_tokens = max_passage_tokens

    def score(self, saved: SavedQuery, docs_of: Optional[DocsOf],
              progress: Callable[[str], None]) -> UQOutput:
        us = step_uncertainties(self.run_dir, saved, self.agent_tokenizer, mean_nll)
        steps, u, lines, meta = us.steps, us.u, us.lines, us.meta
        final: Dict[str, Any] = {"confidence_p": None, "confidence_d": None, "confidence_rms": None,
                                 "u_agent_p": None, "u_agent_d": None, "u_agent_rms": None, "error": us.error}
        if us.error:
            return UQOutput(meta=meta, steps=lines, final=final)

        progress(f"SAUP distances ({len(steps)} steps)")
        dist = QueryDistances(self.model, self.tokenizer)
        calls = [step_calls(saved, s, docs_of, self.max_passage_tokens) for s in steps]
        texts = [step_text(saved, s, c) for s, c in zip(steps, calls)]
        d_a = dist.distances([(saved.question, "\n\n".join(texts[:i + 1])) for i in range(len(steps))])
        actions = [step_actions(c) for c in calls]
        d_o_all = dist.distances([pair for pairs in actions for pair in pairs])
        d_o: List[float] = []
        at = 0
        for pairs in actions:
            values = d_o_all[at:at + len(pairs)]
            at += len(pairs)
            d_o.append(sum(values) / len(values) if values else 0.0)
        meta["distance_windows"] = dist.windows_scored

        w_p = position_weights(len(steps))
        w_d = [a + o for a, o in zip(d_a, d_o)]
        for line, wp, a, o, pairs, wd in zip(lines, w_p, d_a, d_o, actions, w_d):
            line.update(w_position=wp, d_a=a, d_o=o, observed_searches=len(pairs), w_distance=wd)
        u_p, u_d, u_rms = weighted_rms(u, w_p), weighted_rms(u, w_d), weighted_rms(u, [1.0] * len(u))
        final.update(confidence_p=Precise(confidence(u_p)), confidence_d=Precise(confidence(u_d)),
                     confidence_rms=Precise(confidence(u_rms)), u_agent_p=Precise(u_p), u_agent_d=Precise(u_d),
                     u_agent_rms=Precise(u_rms))
        return UQOutput(meta=meta, steps=lines, final=final)
