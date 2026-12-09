"""RUPA on the agent's trajectory (``--uq-method rupa``; its U_i the agent's
own token uncertainty).

Paper:        "From Sequence to Structure: Relational Uncertainty Propagation
              for LLM Agents" (RUPA), arXiv 2608.16002.
Code:         https://github.com/icip-cas/RUPA (commit 3665f19;
              ``agent-tracer/src/tau2/metrics/trajectory_tau.py``, the scoring;
              ``agent-tracer/src/tau2/metrics/uncertainty.py``
              ``get_uncertainty_stats``, U_i;
              ``scripts/evaluation/optimize_trajectory_tau_parameters.py``,
              the configuration search), ported here (``NOTICE.md``).

What it does (no LLM call).  The trajectory is a sequence of nodes: the
question (a user node), then per agent step (one per search iteration, all
its searches in it; then the answer turn; ``shared.agent_steps``) an agent
node, its documents as the node's observation (``nodes``).  Each agent node
gets a risk from its step uncertainty U_i, raised by what propagates into
it: momentum of past U, repeated searches, empty or error observations, no
new tokens, typed dependency edges from up to 8 recent nodes (sequential,
latest user, repetition, feedback, progression, parallel, token overlap),
and the share of the question its text does not cover (``trajectory_tau``).
The trajectory's τ is the mean risk; the confidence ``1 / (1 + τ)``, a
ranking only (U_i, a mean -logprob, has no upper bound): scored by AUROC,
not Brier or ECE (``Score.probability``), the default and the tuned score.

This stage saves every step's risk and its parts, the score of RUPA's
default configuration (``TrajectoryTAUConfig()``; "RUPA (default)",
label-free) and the query's confidence under each configuration of RUPA's
random search (``tuning.search_configs``: 200 drawn with its seed;
``search_confidences``, in draw order; a query's confidence under a
configuration needs no label).  The tuned score picks one of them by AUROC
then AUPRC on correctness labels: the evaluation does it out of fold
(``evaluation.uq.rupa``).

U_i, as RUPA's code: a message's ``uncertainty.normalized_entropy``, the
mean of -logprob over every token of the agent's reply
(``get_uncertainty_stats``; the paper: "local uncertainty is computed from
predictive entropy").  Here the tokens the agent generated at the step
(``shared.agent_logprobs``: its reasoning and its tool call or answer, the
chat template's markup dropped; ``shared.token_measures.mean_nll``), from
the run's saved logprobs (an agent on vLLM).  The observation quality is
set from the search outcome (``nodes``: 1.0 without a document, else 0.0).

Where it departs from RUPA's code, and why:
* Steps: one agent node per search iteration (its searches as tool calls,
  their documents joined as its observation), as RUPA's GAIA runs record a
  turn; the question is the one user node and the goal text; no system
  node.
* A step without tokens gives the query no score (RUPA's
  ``_extract_uncertainty`` reads a missing value as 0); it happens only to
  an answer step whose forced answer failed
  (``shared.agent_logprobs.step_uncertainties``).
* The tuned score is chosen on each fold's training part (RUPA searches on
  the runs it reports).
* The formula is the code's (U multiplies the propagation terms); the
  paper writes the risk as a weighted sum of U and the propagated term.
  The code also matches steps by token overlap, the paper's fallback to
  its bge-m3 embeddings, and weighs each edge type by a fixed strength (the
  paper's Table of edge strengths), not by the reliability rho_tau the
  paper learns from unlabeled trajectories (its appendix); its defaults
  are the paper's hyperparameter table.
* The observation quality: RUPA's keyword check (``ERROR_HINTS``:
  "error", "exception", "failed", ...) reads a tool failure in a terminal
  or API output; our observations are retrieved documents, which hold
  those words as content (3 to 6 of 22 to 50 document observations of 3
  browsecomp_plus queries, 2026-12-07).  The quality is the search outcome
  instead (``nodes``; ``trajectory_tau._given_quality``).

The search scores every configuration on the same states, built once
(``memo.memoized``: the overlaps and lower-cased texts every configuration
recomputes are kept per query; the values are the port's, checked equal).

Run: ``uq/rupa/``.

Its line of ``uq/rupa/queries.jsonl`` (``utils.run_files.uq``), schema_version 5::

    {"query_id": "q1",
     "meta": {"agent_steps": 7, "searches": 12, "tokens_scored": 5210, "markup_tokens": 160, "dropped_calls": 0},
     "step_scores": {"step": [1, 2, ...], "u": [0.31, ...]},
     "final": {"confidence": 0.62, "tau_score": 0.61, "max_risk": .., "mean_propagation": ..,
               "mean_graph_uncertainty": .., "mean_interaction_gap": .., "search_confidences": [0.58, ...],
               "error": null}}

and its detail file ``uq/rupa/queries/{qid}.jsonl``, one line per step::

    {"record": "step", "step": 1, "kind": "search", "searches": 2, "calls": 1, "tokens": 512,
     "effective_ui": .., "risk": .., "propagation": .., "combined_propagation": ..,
     "graph_uncertainty": .., "graph_edge_count": .., "graph_total_weight": ..,
     "graph_max_edge_weight": .., "interaction_gap": .., "momentum": .., "repetition": ..,
     "observation": .., "stagnation": ..}

``u`` has one value per agent step, None where a step has none (RUPA's
``ui`` of a step is its ``u``; its ``mean_risk``, the ``tau_score``, is not
saved twice); ``search_confidences`` one per configuration of the search.  A query without a score has ``error``
and step lines with the U fields only.

Every value is saved to 4 decimals (``utils.run_files.uq.clean_record``),
but U and the confidences, more precisely (``Precise``: 6 decimals, 7
significant digits below 1; RUPA ranks them unrounded, and 4 decimals tie
queries).

Schema 3 (2026-12-07): U_i from the agent's token logprobs, RUPA's own
keyword check for the observation, no LLM; schema 2's U was a judge LLM's
(``--step-u``, removed).
Schema 4 (2026-12-07): the observation quality from the search outcome,
not RUPA's keyword check.
Schema 5 (2026-12-08): the summary line and detail file of
``utils.run_files.uq``; ``u`` in ``step_scores``, not the final.
"""

from typing import Any, Callable, Dict, Optional

from utils.run_files.uq import Precise

from ...base import DocsOf, Score, UQMethod, UQOutput, UQScorer
from ...shared.agent_logprobs import AgentTokenizer, agent_tokenizer, step_uncertainties
from ...shared.saved_query import SavedQuery
from ...shared.token_measures import mean_nll
from .memo import memoized
from .nodes import rupa_messages
from .trajectory_tau import TrajectoryTAUConfig, build_states, score_states
from .tuning import N_RANDOM, SEED, search_configs

#: The code ported.
CODE = "icip-cas/RUPA@3665f19"

#: The final-line fields copied from ``score_states`` (its ``mean_risk`` is
#: its ``tau_score``).
_SUMMARY = ("tau_score", "max_risk", "mean_propagation", "mean_combined_propagation",
            "mean_graph_uncertainty", "mean_effective_ui", "mean_interaction_gap")
#: The step fields of ``score_states`` not saved: its edges, and ``ui`` (the
#: step's ``u``).
_NOT_SAVED = ("graph_edges", "ui")


class RupaUQ(UQMethod):
    """U_i per step, RUPA's risk per step, its default score and its search's
    confidences (module docstring)."""

    name = "rupa"
    description = ("RUPA: relational uncertainty propagation over the trajectory (typed dependency edges, "
                   "momentum, repetition, observation and goal-coverage terms) of the agent's step token "
                   "uncertainty (mean -logprob); tuned out of fold in the evaluation")
    tasks = ("qa",)
    uses_llm = False
    reads_documents = True
    needs_logprobs = True
    schema_version = 5
    step_scores = ("u",)
    scores = (Score("RUPA (default)", "rupa_default", "confidence", headline=True, probability=False),)
    calibrated_scores = (Score("RUPA (tuned, CV)", "rupa_cv", "confidence", headline=True, probability=False),)

    def settings(self) -> Dict[str, Any]:
        """Its code and default configuration, the search's, and U's."""
        return {**super().settings(), "code": CODE, "default_config": vars(TrajectoryTAUConfig()),
                "search": {"n_random": N_RANDOM, "seed": SEED, "rank": "auroc, then auprc"},
                "max_passage_tokens": self.max_passage_tokens(),
                "u": "mean -logprob of the step's generated tokens, markup dropped (get_uncertainty_stats)"}

    def new_scorer(self) -> "RupaScorer":
        return RupaScorer(self.ctx.run_dir, agent_tokenizer(self.ctx.run_config), self.max_passage_tokens())


class RupaScorer(UQScorer):
    """One query at a time: its U per step from the agent's tokens, then
    RUPA's scoring."""

    def __init__(self, run_dir, tokenizer: AgentTokenizer, max_passage_tokens: Optional[int]) -> None:
        self.run_dir = run_dir
        self.tokenizer = tokenizer
        self.max_passage_tokens = max_passage_tokens
        self.configs = search_configs()

    def score(self, saved: SavedQuery, docs_of: Optional[DocsOf],
              progress: Callable[[str], None]) -> UQOutput:
        us = step_uncertainties(self.run_dir, saved, self.tokenizer, mean_nll)
        steps, u, u_lines = us.steps, us.u, us.lines
        final: Dict[str, Any] = {"confidence": None, **{k: None for k in _SUMMARY}, "search_confidences": None,
                                 "error": us.error}
        if us.error:
            return UQOutput(meta=us.meta, steps=u_lines, final=final)

        messages = rupa_messages(saved, steps, u, docs_of, self.max_passage_tokens)
        progress(f"RUPA ({len(steps)} steps)")
        states = memoized(build_states(messages))
        result = score_states(states, saved.question, TrajectoryTAUConfig())
        lines = [{**line, **{k: v for k, v in parts.items() if k not in _NOT_SAVED}}
                 for line, parts in zip(u_lines, result["per_step"])]
        progress(f"RUPA search ({len(self.configs)} configurations)")
        search = [score_states(states, saved.question, c).get("tau_confidence") for c in self.configs]
        conf = result.get("tau_confidence")
        final.update(confidence=None if conf is None else Precise(conf),
                     search_confidences=[None if v is None else Precise(v) for v in search],
                     **{k: result.get(k) for k in _SUMMARY})
        return UQOutput(meta=us.meta, steps=lines, final=final)
