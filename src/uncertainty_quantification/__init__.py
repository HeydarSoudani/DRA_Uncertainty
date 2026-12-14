"""Uncertainty quantification of a deep research agent's answer.

One generation of a run (``--stage generate``), then any number of
uncertainty quantification methods over its saved trajectories
(``--stage uq --uq-method m1,m2``, ``pipeline.uq_stage``), each with its own
files under ``uq/{run}/`` and its own rows in the evaluation.

Layout:
    base.py       UQMethod, UQScorer, UQContext, UQOutput, Score: the contract
    shared/       what every method reads: a query's saved run, the agent's turns,
                  and what the trajectory baselines share (``shared.baseline``:
                  their base class, input and LLM client; ``shared.tool_steps``:
                  the trajectory as DoG's code records it; ``shared.resampling``:
                  the sampling methods' new runs of the agent and their agreement;
                  ``shared.agent_steps``, ``shared.agent_logprobs`` and
                  ``shared.token_measures``: the agent steps, the agent's token
                  logprobs per step and the measures on them, of the white-box
                  and propagation methods)
    methods/      one package per method:
        belief_model/   the belief model (a belief state over the query's
                        beliefs, updated per search iteration, and a final score)
        verbalized_confidence/         the agent's own verbalized confidence (no LLM call)
        p_true/         P(True) of the answer given the trajectory (Kadavath
                        et al. 2022 as adapted in DoG App. K.1; token logprobs)
        verb_1s/        P1 of a Verb-1S top-4 reply anchored on the answer
                        (Tian et al. 2023 as in DoG's reference code)
        hedging/        an LLM judge's confidence from the hedging language of
                        the trajectory and answer (Tao et al. 2025 as adapted
                        in DoG App. K.3)
        dog/            DoG: a DAG of grounds built from the trajectory, its 8
                        features and DoG's calibrator (ported from DoG's
                        playground code; per-run nested CV in the evaluation)
        crg/            CRG: a success-claim tree built with tools over the
                        trajectory, leaf confidences multiplied to the root
                        (ported from megagonlabs/crg_ce)
        sufficient_context/  an autorater's label of whether the retrieved
                        documents suffice (Joren et al. 2025); combined with
                        the agent's confidence in the evaluation
        tracer/         TRACER: embedding-based repetition and coherence per
                        step, top-k + max risk (ported from
                        sinatayebati/agent-tracer), as ``tracer`` (the
                        original, with the agent's token uncertainty U_i of
                        Eq. 7) and ``tracer_text`` (text-only, U = 0, tuned
                        out of fold in the evaluation, as DoG App. K.4)
        rupa/           RUPA: relational uncertainty propagation of the step
                        uncertainty U_i over the trajectory (ported from
                        icip-cas/RUPA; U_i the mean -logprob of the agent's
                        step tokens; tuned out of fold in the evaluation)
        saup/           SAUP-P and SAUP-D: weighted RMS of the same U_i (its
                        Eq. 3) with position or RoBERTa SQuAD v2 distance
                        weights, and the uniform RMS (from the paper's text)
        white_box/      SP, perplexity, mean token entropy and self-certainty
                        of the agent's tokens per step, last/mean/max over the
                        trajectory (arXiv 2611.35777 App. B.1; ``sp``,
                        ``perplexity``, ``mte``, ``self_certainty``)
        self_consistency/     the sampling-based methods (ported from R2C's
        reasoning_consistency/  code, HeydarSoudani/R2C): N new runs of the
        rrr_consistency/      run's agent from the question, from a random
        r2c/                  search iteration, after the whole trajectory
                        (answer turn only), or after one of R2C's actions on
                        a random search iteration; the share of answers
                        equivalent to the agent's (``shared.resampling``)

Adding a method: a package under ``methods/`` with a ``UQMethod`` subclass
(``method.py``), listed in :data:`UQ_METHODS`.  This module and the method
classes import nothing heavy: a method imports its models when it runs.
"""

from typing import Dict, List, Type

from .base import TIE_BREAK_WEIGHT, DocsOf, Score, UQContext, UQMethod, UQOutput, UQScorer
from .methods.belief_model.method import BeliefModelUQ
from .methods.crg.method import CrgUQ
from .methods.dog.method import DogUQ
from .methods.hedging.method import HedgingUQ
from .methods.p_true.method import PTrueUQ
from .methods.r2c.method import R2CUQ
from .methods.reasoning_consistency.method import ReasoningConsistencyUQ
from .methods.rupa.method import RupaUQ
from .methods.saup.method import SaupUQ
from .methods.rrr_consistency.method import RrrConsistencyUQ
from .methods.self_consistency.method import SelfConsistencyUQ
from .methods.sufficient_context.method import SufficientContextUQ
from .methods.tracer.method import TracerTextUQ, TracerUQ
from .methods.verb_1s.method import Verb1SUQ
from .methods.verbalized_confidence.method import VerbalizedConfidenceUQ
from .methods.white_box.method import (MeanTokenEntropyUQ, PerplexityUQ, SelfCertaintyUQ,
                                      SequenceProbabilityUQ)

#: Every method, by its ``--uq-method`` name.
UQ_METHODS: Dict[str, Type[UQMethod]] = {cls.name: cls for cls in (BeliefModelUQ, VerbalizedConfidenceUQ, PTrueUQ, Verb1SUQ, HedgingUQ,
                                                                   SequenceProbabilityUQ, PerplexityUQ,
                                                                   MeanTokenEntropyUQ, SelfCertaintyUQ,
                                                                   DogUQ, CrgUQ, SufficientContextUQ, TracerUQ,
                                                                   TracerTextUQ, RupaUQ, SaupUQ,
                                                                   SelfConsistencyUQ, ReasoningConsistencyUQ,
                                                                   RrrConsistencyUQ, R2CUQ)}


def method_class(name: str) -> Type[UQMethod]:
    """The method registered as *name* (KeyError naming the methods otherwise)."""
    try:
        return UQ_METHODS[name]
    except KeyError:
        raise KeyError(f"Unknown uncertainty method {name!r}; one of: {', '.join(UQ_METHODS)}") from None


def method_of_run(run: str) -> Type[UQMethod]:
    """The method of the uq run *run* (``{method}/{model}`` or ``{method}``)."""
    return method_class(run.split("/", 1)[0])


def parse_methods(value: str) -> List[str]:
    """The method names of a ``--uq-method`` value (comma-separated, in
    order, without repeats); ValueError on an unknown one."""
    names = list(dict.fromkeys(n.strip() for n in value.split(",") if n.strip()))
    unknown = [n for n in names if n not in UQ_METHODS]
    if unknown or not names:
        raise ValueError(f"--uq-method {value!r}: unknown {', '.join(unknown) or 'empty'}; "
                         f"choose from {', '.join(UQ_METHODS)} (comma-separated)")
    return names


__all__ = ["DocsOf", "Score", "TIE_BREAK_WEIGHT", "UQContext", "UQMethod", "UQOutput", "UQScorer",
           "UQ_METHODS", "method_class", "method_of_run", "parse_methods"]
