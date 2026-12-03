"""The step uncertainty of the propagation methods (``rupa``, ``saup``):
U_i, the agent's uncertainty at each of its steps
(``shared.agent_steps``), from the U function ``--step-u``; one folder
per function.

    base.py   StepUncertainty, StepScorer, StepValue: the contract of a U
              function; step_uncertainties: U at every step of a query
    p_true/   1 - P(True) of the answer given τ up to the step

Adding a U function: a folder with a :class:`StepUncertainty` subclass,
listed in :data:`STEP_U_FUNCTIONS`.
"""

from typing import Any, Dict, Optional, Type

from .base import StepScorer, StepUncertainty, step_uncertainties
from .p_true import PTrueStep

#: Every U function, by its ``--step-u`` name.
STEP_U_FUNCTIONS: Dict[str, Type[StepUncertainty]] = {cls.name: cls for cls in (PTrueStep,)}

#: The U function when ``--step-u`` is not given.
DEFAULT_STEP_U = PTrueStep.name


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
