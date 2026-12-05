"""RUPA on the agent's trajectory (``--uq-method rupa``; its U_i from
``--step-u``, default ``p_true_local``).

Paper:        "From Sequence to Structure: Relational Uncertainty Propagation
              for LLM Agents" (RUPA), arXiv 2608.16002.
Code:         https://github.com/icip-cas/RUPA (commit 3665f19;
              ``agent-tracer/src/tau2/metrics/trajectory_tau.py``, the scoring;
              ``scripts/evaluation/optimize_trajectory_tau_parameters.py``,
              the configuration search), ported here (``NOTICE.md``).

What it does.  The trajectory is a sequence of nodes: the question (a user
node), then per agent step (one per search iteration, all its searches in
it; then the answer turn; ``shared.agent_steps``) an agent node, its documents as
the node's observation (``nodes``).  Each agent node gets a risk from its
step uncertainty U_i, raised by what propagates into it: momentum of past
U, repeated searches, empty or error observations, no new tokens, typed
dependency edges from up to 8 recent nodes (sequential, latest user,
repetition, feedback, progression, parallel, token overlap), and the share
of the question its text does not cover (``trajectory_tau``).  The
trajectory's τ is the mean risk; the confidence ``1 / (1 + τ)``.

This stage saves every step's risk and its parts, the score of RUPA's
default configuration (``TrajectoryTAUConfig()``; "RUPA (default)",
label-free) and the query's confidence under each configuration of RUPA's
random search (``tuning.search_configs``: 200 drawn with its seed;
``search_confidences``, in draw order; a query's confidence under a
configuration needs no label).  The tuned score picks one of them by AUROC
then AUPRC on correctness labels: the evaluation does it out of fold
(``evaluation.uq.rupa``).

U_i is computed here, per agent step in order, by the U function
``--step-u`` (``shared.step_u``; one call per step: for ``p_true_local``
and ``verbal_local`` a judge reads the step before with its documents and
the step, for the ablation ``p_true_prefix`` the final answer given τ up to
the step, its answer step's call taken from the run's ``p_true`` run when
it has it: run first when both are asked, ``reuses``).

Observation uncertainty.  The step-local functions' call at a step also
judges the step before's documents (U_obs, ``shared.step_u.local``): a
search step's U_obs is its observation quality (``nodes``:
``observation_uncertainty``), in place of RUPA's keyword check.  A step
whose searches returned no document keeps RUPA's value for an empty
observation (1.0, not asked), as does the answer turn (no observation).  A
search step with documents but no U_obs (its judge reply not read, or no
later step: a query without an answer turn) gives the query no score, as a
missing U does.  With ``p_true_prefix`` (no U_obs) the keyword check
stays.  A step whose
call fails (an API error, a reply without logprobs) leaves the query
unsaved, and the next uq stage runs it again; a step whose prompt does not
fit the model ends the query's U (every later prompt is longer), saved with
``error`` and no score; a step without a value (a reply without a
True/False token) gives the query no score.

Where it departs from RUPA's code, and why:
* U_i is the U function's value (``p_true``: 1 - P(True) of the answer
  given τ up to the step), not the turn's token NLL: the agents' token
  logprobs are not saved.
* Steps: one agent node per search iteration (its searches as tool calls,
  their documents joined as its observation), as RUPA's GAIA runs record a
  turn; the question is the one user node and the goal text; no system
  node.
* A missing U gives the query no score (RUPA's ``_extract_uncertainty``
  reads a missing value as 0).
* The tuned score is chosen on each fold's training part (RUPA searches on
  the runs it reports).
* The formula is the code's (U multiplies the propagation terms); the
  paper writes the risk as a weighted sum of U and the propagated term.
* An observation's quality is the judged U_obs (above), not RUPA's keyword
  check (``_observation_quality``: any of ``ERROR_HINTS``, e.g. "error",
  "failed", "exception", as a substring of the text marks it as bad as an
  empty one).  Our observations are passages, so the check reads their
  wording: on 30 BrowseComp-Plus queries (oss_20b, 944 search steps, none
  empty) it marked 192 steps (20%), none of them a failed search.  The
  paper estimates an environment node's uncertainty "from observable
  interaction signals, including execution failures, empty tool responses,
  and conflicting environment feedback"; the judge reads the same signals
  from the passages.  It stays with ``p_true_prefix``.

The search scores every configuration on the same states, built once
(``memo.memoized``: the overlaps and lower-cased texts every configuration
recomputes are kept per query; the values are the port's, checked equal).

Run: ``uq/rupa/{model}/`` (``{model}`` the short ``--uq-model`` name, the
U function's LLM).  The U function is recorded in the run's settings:
another ``--step-u`` runs every query again.

Per-query file ``uq/rupa/{model}/{query_id}.jsonl``, schema_version 2::

    line 1  {"record": "meta", "schema_version": 2, "query_id": "q1", "question": "...",
             "u_function": "p_true_local", "agent_steps": 7, "searches": 12,
             "tokens": {"input_tokens": .., "output_tokens": .., "total_tokens": .., "num_calls": 7}}
    steps   {"record": "step", "query_id": "q1", "step": 1, "kind": "search", "searches": 2,
             "u": 0.31, "u_obs": 0.2, ...the U function's fields (p_true_local: p_step, p_documents,
             asked_documents, prompt_chars, reply, ..),
             "effective_ui": .., "risk": .., "propagation": .., "combined_propagation": ..,
             "graph_uncertainty": .., "graph_edge_count": .., "graph_total_weight": ..,
             "graph_max_edge_weight": .., "interaction_gap": .., "momentum": .., "repetition": ..,
             "observation": .., "stagnation": ..}
    last    {"record": "final", "query_id": "q1", "confidence": 0.62, "tau_score": 0.61,
             "max_risk": .., "mean_propagation": .., "mean_graph_uncertainty": ..,
             "mean_interaction_gap": .., "search_confidences": [0.58, ...], "u": [0.31, ...],
             "u_obs": [0.2, ...], "error": null}

``u`` and ``u_obs`` of the final line have one value per agent step, None
where a step has none (``u_obs`` null for a U function without it; RUPA's
``ui`` of a step is its ``u``; its ``mean_risk``, the
``tau_score``, is not saved twice).  A query without a score has step lines
with the U fields only (up to the step that ended it).

Every value is saved to 4 decimals (``utils.run_files.uq.clean_record``),
but the search's confidences, to 6 (``Precise``: RUPA ranks them
unrounded, and 4 decimals tie queries).

Schema 2 (2026-12-03): the step-local U functions and the judged
observation uncertainty (``u_obs``); schema 1's U was ``p_true``'s, now
``p_true_prefix``.
"""

from typing import Any, Callable, Dict, Optional

from utils.run_files.uq import Precise

from ...base import DocsOf, Score, UQMethod, UQOutput, UQScorer
from ...shared.saved_query import SavedQuery
from ...shared.agent_steps import SEARCH, agent_steps
from ...shared.step_u import (STEP_U_FUNCTIONS, StepScorer, StepUncertainty, step_u_class, step_u_function,
                              step_uncertainties)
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
                   "momentum, repetition, observation and goal-coverage terms) of the step uncertainty "
                   "--step-u (" + ", ".join(STEP_U_FUNCTIONS) + "); tuned out of fold in the evaluation")
    tasks = ("qa",)
    uses_llm = True
    reads_documents = True
    schema_version = 2
    eval_min_schema = 2
    scores = (Score("RUPA (default)", "rupa_default", "confidence", headline=True),)
    calibrated_scores = (Score("RUPA (tuned, CV)", "rupa_cv", "confidence", headline=True),)
    reuses = ("p_true",)      # p_true_prefix's answer-step call (shared.step_u.p_true_prefix)

    @classmethod
    def check_inputs(cls, dataset: str, split: str, data_path: Optional[str], uq_model: Optional[str],
                     options: Dict[str, Any]) -> None:
        try:
            function = step_u_class(step_u_function(options))
        except KeyError as exc:
            raise SystemExit(str(exc)) from None
        function.check_inputs(uq_model)

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.function: StepUncertainty = step_u_class(step_u_function(ctx.options))(
            ctx.uq_model, ctx.uq_model_name, self.max_passage_tokens(), ctx.run_dir)

    def settings(self) -> Dict[str, Any]:
        """Its code and default configuration, the search's, and the U
        function's settings (another U function or call: run again)."""
        return {**super().settings(), "code": CODE, "default_config": vars(TrajectoryTAUConfig()),
                "search": {"n_random": N_RANDOM, "seed": SEED, "rank": "auroc, then auprc"},
                "max_passage_tokens": self.max_passage_tokens(), "step_u": self.function.settings()}

    def prepare(self) -> None:
        self.function.prepare()
        note = self.function.note()
        if note:
            print(f"[UQ] rupa: {note}")

    def new_scorer(self) -> "RupaScorer":
        return RupaScorer(self.function.name, self.function.new_scorer(), self.max_passage_tokens())


class RupaScorer(UQScorer):
    """One query at a time: its U per step on one U function scorer, then
    RUPA's scoring."""

    def __init__(self, function: str, step_scorer: StepScorer, max_passage_tokens: Optional[int]) -> None:
        self.function = function
        self.step_scorer = step_scorer
        self.max_passage_tokens = max_passage_tokens
        self.configs = search_configs()

    def score(self, saved: SavedQuery, docs_of: Optional[DocsOf],
              progress: Callable[[str], None]) -> UQOutput:
        steps = agent_steps(saved)
        us = step_uncertainties(self.step_scorer, self.function, saved, steps, docs_of, progress)
        if us.failed:
            return UQOutput(failed=us.failed)
        u, u_lines = us.u, us.lines

        meta: Dict[str, Any] = {"u_function": self.function, "agent_steps": len(steps),
                                "searches": sum(s.searches for s in steps)}
        if us.tokens is not None:
            meta["tokens"] = us.tokens
        final: Dict[str, Any] = {"confidence": None, **{k: None for k in _SUMMARY}, "search_confidences": None,
                                 "u": u, "u_obs": us.u_obs, "error": us.error}
        if final["error"]:
            return UQOutput(meta=meta, steps=u_lines, final=final)

        messages = rupa_messages(saved, steps, u, docs_of, self.max_passage_tokens, us.u_obs)
        if us.u_obs is not None:
            missing = [s.step for s, m, v in zip(steps, messages[1:], us.u_obs)
                       if s.kind == SEARCH and m.get("observation") and v is None]
            if missing:
                final["error"] = f"no observation U at steps {missing}"
                return UQOutput(meta=meta, steps=u_lines, final=final)

        progress(f"RUPA ({len(steps)} steps)")
        states = memoized(build_states(messages))
        result = score_states(states, saved.question, TrajectoryTAUConfig())
        lines = [{**line, **{k: v for k, v in parts.items() if k not in _NOT_SAVED}}
                 for line, parts in zip(u_lines, result["per_step"])]
        progress(f"RUPA search ({len(self.configs)} configurations)")
        search = [score_states(states, saved.question, c).get("tau_confidence") for c in self.configs]
        final.update(confidence=result.get("tau_confidence"),
                     search_confidences=[None if v is None else Precise(v) for v in search],
                     **{k: result.get(k) for k in _SUMMARY})
        return UQOutput(meta=meta, steps=lines, final=final)
