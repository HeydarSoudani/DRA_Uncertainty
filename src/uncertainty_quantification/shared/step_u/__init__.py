"""The step uncertainty of the propagation methods (``rupa``, ``saup``):
U_i, the agent's uncertainty at each of its steps
(``shared.agent_steps``), from the U function ``--step-u``; one folder
per function.

    base.py         StepUncertainty, StepScorer, StepValue: the contract of
                    a U function; step_uncertainties: U at every step of a
                    query
    local/          what the step-local functions share: one judge call per
                    step on a fixed window (the step before with its
                    documents, step i without), claims Documents and Step
    p_true_local/   1 - P(True) of the step's claim (the default)
    verbal_local/   1 - the stated probability of the step's claim
    p_true_prefix/  ablation: 1 - P(True) of the final answer given τ up to
                    the step (prompt grows with the step)

The step-local functions follow the papers' U_i: the uncertainty of the
step itself, from what the agent had when it took it, the history's
effect left to the propagation; their call also gives the step before's
observation uncertainty (U_obs), which RUPA reads.

Adding a U function: a folder with a :class:`StepUncertainty` subclass,
listed in :data:`STEP_U_FUNCTIONS`.
"""

from typing import Any, Dict, Optional, Type

from .base import StepScorer, StepUncertainty, step_uncertainties
from .p_true_local import PTrueLocalStep
from .p_true_prefix import PTruePrefixStep
from .verbal_local import VerbalLocalStep

#: Every U function, by its ``--step-u`` name.
STEP_U_FUNCTIONS: Dict[str, Type[StepUncertainty]] = {
    cls.name: cls for cls in (PTrueLocalStep, VerbalLocalStep, PTruePrefixStep)}

#: The U function when ``--step-u`` is not given.
DEFAULT_STEP_U = PTrueLocalStep.name


def step_u_class(name: str) -> Type[StepUncertainty]:
    """The U function registered as *name* (KeyError naming them otherwise)."""
    try:
        return STEP_U_FUNCTIONS[name]
    except KeyError:
        raise KeyError(f"Unknown step uncertainty {name!r}; one of: {', '.join(STEP_U_FUNCTIONS)}") from None


def step_u_function(options: Optional[Dict[str, Any]]) -> str:
    """The U function of the uq *options* (``--step-u``; the default when not
    given)."""
    return (options or {}).get("step_u") or DEFAULT_STEP_U


__all__ = ["DEFAULT_STEP_U", "STEP_U_FUNCTIONS", "StepScorer", "StepUncertainty", "step_u_class",
           "step_u_function", "step_uncertainties"]
