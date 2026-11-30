"""Uncertainty quantification of a deep research agent's answer.

One generation of a run (``--stage generate``), then any number of
uncertainty quantification methods over its saved trajectories
(``--stage uq --uq-method m1,m2``, ``pipeline.uq_stage``), each with its own
files under ``uq/{run}/`` and its own rows in the evaluation.

Layout:
    base.py       UQMethod, UQScorer, UQContext, UQOutput, Score: the contract
    shared/       what every method reads: a query's saved run, the agent's turns
    methods/      one package per method:
        belief_model/   the belief model (a belief state over the query's
                        beliefs, updated per search iteration, and a final score)
        verbal/         the agent's own verbal confidence (no LLM call)

Adding a method: a package under ``methods/`` with a ``UQMethod`` subclass
(``method.py``), listed in :data:`UQ_METHODS`.  This module and the method
classes import nothing heavy: a method imports its models when it runs.
"""

from typing import Dict, List, Type

from .base import DocsOf, Score, UQContext, UQMethod, UQOutput, UQScorer
from .methods.belief_model.method import BeliefModelUQ
from .methods.verbal.method import VerbalUQ

#: Every method, by its ``--uq-method`` name.
UQ_METHODS: Dict[str, Type[UQMethod]] = {cls.name: cls for cls in (BeliefModelUQ, VerbalUQ)}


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


__all__ = ["DocsOf", "Score", "UQContext", "UQMethod", "UQOutput", "UQScorer",
           "UQ_METHODS", "method_class", "method_of_run", "parse_methods"]
