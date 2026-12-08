"""The cost of a uq run: the tokens and LLM calls its method spent per query.

Every uq run of a method calling an LLM.  Per query: ``tokens`` (the total
tokens) and ``calls`` (the LLM calls) its method recorded in the meta
record of the query (``utils.run_files.uq``; ``tokens``: ``total_tokens``, ``num_calls``; the
convention of ``uncertainty_quantification.UQOutput``).  A run whose files
record no tokens (a method calling none, e.g. ``verbalized_confidence``) adds nothing.

Rows (``cost`` group, the run's ``uq_method`` cell): ``tokens`` and
``calls``, their means over the queries that record them.  No LLM call.
"""

from typing import Any, Dict, Optional

from ..shared.context import UQ_RUN, EvalContext, EvalSetup
from ..shared.measures import mean
from ..shared.result import GroupResult
from . import metrics as m


def uq_cost(files: Dict[str, Any]) -> GroupResult:
    """The rows and per-query values of a uq run's *files*
    (``utils.run_files.load_uq_queries``); empty when none records tokens."""
    usage = {q: f.meta.get("tokens") or {} for q, f in files.items()}
    if not any(u.get("total_tokens") is not None for u in usage.values()):
        return GroupResult()
    res = GroupResult(per_query={q: {"tokens": u.get("total_tokens"), "calls": u.get("num_calls")}
                                 for q, u in usage.items()})
    for metric, key in ((m.TOKENS, "total_tokens"), (m.CALLS, "num_calls")):
        defined = [u[key] for u in usage.values() if u.get(key) is not None]
        if defined:
            res.add(m.COST_GROUP, metric, mean(defined), n=len(defined))
    return res


class CostEvaluator:
    """:func:`uq_cost` of each uq run; every dataset."""

    name = "cost"
    scope = UQ_RUN
    methods = None
    provides = None

    @classmethod
    def from_setup(cls, setup: EvalSetup) -> Optional["CostEvaluator"]:
        return cls()

    def evaluate(self, ctx: EvalContext) -> GroupResult:
        return uq_cost(ctx.uq_files)
