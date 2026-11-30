"""The belief model's tokens, once per belief model run (``uq/belief_model/{model}/``).

Per query: ``belief_tokens``, the model's total tokens (the meta line of
``uq/belief_model/{model}/{qid}.jsonl``).  Row (``trajectory`` group, the model's
``uq_method`` cell): ``belief tokens``, their mean over the queries that
record them.  No LLM call.
"""

from typing import Any, Dict, Optional

from ..shared.context import UQ_RUN, EvalContext, EvalSetup
from ..shared.measures import mean
from ..shared.result import GroupResult
from .metrics import BELIEF_TOKENS, GROUP


def belief_tokens(files: Dict[str, Any]) -> GroupResult:
    """The row and per-query values of the belief *files* (``utils.run_files.load_uq_files``)."""
    tokens = {q: (f[0].get("tokens") or {}).get("total_tokens") for q, f in files.items()}
    defined = [v for v in tokens.values() if v is not None]
    res = GroupResult(per_query={q: {"belief_tokens": v} for q, v in tokens.items()})
    if defined:
        res.add(GROUP, BELIEF_TOKENS, mean(defined), n=len(defined))
    return res


class BeliefTokenEvaluator:
    """:func:`belief_tokens` of each belief model run; every dataset."""

    name = "belief tokens"
    scope = UQ_RUN
    methods = ("belief_model",)
    provides = None

    @classmethod
    def from_setup(cls, setup: EvalSetup) -> Optional["BeliefTokenEvaluator"]:
        return cls()

    def evaluate(self, ctx: EvalContext) -> GroupResult:
        return belief_tokens(ctx.uq_files)
