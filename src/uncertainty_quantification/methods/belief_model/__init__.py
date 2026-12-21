"""Belief model: a prompted belief state over each query's beliefs, plus
per-step signals, for deep research agents.  One uncertainty quantification
method (``method.BeliefModelUQ``, registered as ``belief_model``).

Run over saved agent trajectories by the uq stage of
``experiments/inference/dra_inference.py`` (``--stage uq --uq-method
belief_model``, ``pipeline.uq_stage``); it never changes what the agent
does.  The design is described in ``README.md``.

Layout:
    belief_model    BeliefModel, the per-sample entry point
    core/           types, issues, state (BeliefState), certainty
    update/         updater, signal (BeliefUpdateSignal), final_score, repair
    init/           sources, parsing, factory (the beliefs of a query)
    text/           matching, passages (the agent's side as the belief model reads
                    it; the saved trajectory and the agent's turns are
                    ``uncertainty_quantification.shared``)
    views/          belief_text (the belief as prompt text, and as an agent's block), log_view
    eval_signals/   retrieval_gain (evaluation only)
    prompts/        system prompts and user templates
    method.py       BeliefModelUQ: the method of the uq stage (its files, its view)
    live.py         LiveBelief: the belief model in an agent's loop (its belief block)

Code outside the package imports from here, never from a module path.
"""

from .core.issues import GATE_ISSUES, ISSUES, UNCLEAN_REPLY, issue_effect
from .core.types import STATUS_PROBABILITY, UNKNOWN, Belief, member_subject, status_probability
from .init.factory import (
    bank_beliefs,
    bank_model_id,
    belief_llm,
    build_belief_source,
    check_belief_inputs,
    dataset_gold_beliefs,
    gold_producer,
)
from .init.parsing import belief_kinds
from .init.sources import BankedBeliefSource, BeliefSource, LLMBeliefSource, beliefs_call_failed
from .update.final_score import parse_final_score
from .views.log_view import belief_md, init_md, verbose_print_belief, verbose_print_init
from .belief_model import build_belief_model, call_failed
from .live import BeliefFailed, LiveBelief, save_live_belief

# The names code outside the package uses (and ``method.py``, through
# ``from . import``).
__all__ = [
    # core
    "STATUS_PROBABILITY", "UNKNOWN", "Belief", "member_subject", "status_probability",
    "GATE_ISSUES", "ISSUES", "UNCLEAN_REPLY", "issue_effect",
    # beliefs
    "beliefs_call_failed", "BeliefSource", "LLMBeliefSource", "BankedBeliefSource", "belief_kinds",
    "bank_beliefs", "bank_model_id", "belief_llm", "build_belief_source", "check_belief_inputs",
    "dataset_gold_beliefs", "gold_producer",
    # update
    "parse_final_score",
    # views
    "belief_md", "init_md", "verbose_print_belief", "verbose_print_init",
    # entry point
    "build_belief_model", "call_failed",
    # live: the belief model in an agent's loop
    "BeliefFailed", "LiveBelief", "save_live_belief",
]
