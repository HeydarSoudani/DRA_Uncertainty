"""CRG's confidences: ``LiteGSNGraphPopulator.populate_graph_confidences``
of megagonlabs/crg_ce ``graph/graph_generators/gsn/litellm_gsn_graph_populator.py``
in its headline mode ``goal_leaves_product`` (see ``NOTICE.md``), ported.

Each leaf goal gets one structured-output call: the estimation system prompt
and ``assign_confidence_to_goal`` with the goal, the related claims (the
edges into it: its evidence items, with their label, steps and
contribution; no confidence), the task and the trajectory condensed to the
steps its evidence cites (``condense.mode = summarize_uncited``, citations
inherited from every node reaching the goal).  The reply is read by
``parse.parse_estimate``; a reply that does not parse, or a confidence out
of range or not a whole number, is asked again, :data:`LEAF_ATTEMPTS`
attempts in all, then the query fails.  The leaf calls run on a pool of
:data:`LEAF_WORKERS` threads (CRG's sync ``populate_batch``: every call
runs, the first failure in leaf order is raised once all are done; its
headline run is async, every leaf at once through a limiter of 8
concurrent LLM calls: the order of the calls only, not their results);
only when
all succeed are the confidences, rescaled to [0, 1], set and every goal
with goal children given the product of theirs, up to the root
(``aggregate_goal_confidences``, ``log_space_product``).
"""

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Set

from ...shared.baseline import last_finish_reason
from .graph import Graph, GoalNode, aggregate_goal_confidences, bfs_predecessors, goal_leaves, predecessor_contexts
from .parse import ConfidenceEstimateLiteLLM, parse_estimate, rescale

#: ``stop_after_attempt(3)``.
LEAF_ATTEMPTS = 3
#: ``ThreadPoolExecutor(max_workers=4)`` of the sync ``populate_batch`` (the
#: headline run's async path allows 8 concurrent calls; speed only, and 4
#: is lighter on the shared server).
LEAF_WORKERS = 4


class PopulationError(Exception):
    """A leaf got no valid confidence (CRG raises ValueError)."""


def cited_steps(graph: Graph, goal: GoalNode) -> Set[int]:
    """``cited_step_numbers`` of a goal: the steps every node reaching it cites."""
    return {s for node in bfs_predecessors(graph, goal) for s in getattr(node, "step_numbers", [])}


def populate(llm, graph: Graph, system_prompt: str,
             leaf_prompt: Callable[[GoalNode, Set[int], List[Dict[str, Any]]], str],
             call_kwargs: Dict[str, Any], pool: ThreadPoolExecutor, records: List[Dict[str, Any]]) -> None:
    """Set every leaf goal's confidence and aggregate them (in place),
    appending one record per leaf call to the caller's *records*, in leaf
    order (also when a leaf fails: the leaves scored are kept), each with
    the ``finish_reason`` of its last attempt.
    PopulationError when a leaf gets no valid confidence; an API error of a
    leaf call (e.g. a prompt past the context window) is raised as it is."""
    goals = [g for g in goal_leaves(graph) if g.confidence < 0]
    prompts = [leaf_prompt(g, cited_steps(graph, g), predecessor_contexts(graph, g)) for g in goals]

    def one(goal: GoalNode, prompt: str):
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
        errors: List[str] = []
        record: Dict[str, Any] = {"goal": goal.goal_name, "confidence": None, "rationale": None,
                                  "attempts": 0, "prompt_chars": len(prompt), "errors": errors,
                                  "finish_reason": None}
        for _ in range(LEAF_ATTEMPTS):
            record["attempts"] += 1
            reply = llm.complete(messages, response_format=ConfidenceEstimateLiteLLM, **call_kwargs)
            # The generator keeps one ``last_finish_reason`` for all threads:
            # read at once, before another leaf's call is likely to end.
            record["finish_reason"] = last_finish_reason(llm)
            try:
                estimate = parse_estimate(reply)
            except ValueError as exc:
                errors.append(f"{type(exc).__name__}: {str(exc)[:300]}")
                continue
            record.update(confidence=rescale(estimate.confidence), rationale=estimate.rationale)
            return record
        record["failed"] = (f"Missing valid confidence estimate for goal {goal.goal_name!r} after "
                            f"{LEAF_ATTEMPTS} attempts: {errors[-1]}")
        return record

    futures = [pool.submit(one, g, p) for g, p in zip(goals, prompts)]
    outcomes: List[Any] = []
    for future in futures:  # every call finishes before anything is raised
        try:
            outcomes.append(future.result())
        except Exception as exc:  # noqa: BLE001 - raised below, in leaf order
            outcomes.append(exc)
    records.extend(o for o in outcomes if isinstance(o, dict))
    for o in outcomes:
        if isinstance(o, BaseException):
            raise o
        if "failed" in o:
            raise PopulationError(o["failed"])
    for goal, record in zip(goals, outcomes):
        goal.confidence = record["confidence"]
        goal.confidence_rationale = record["rationale"]
    aggregate_goal_confidences(graph)
    unresolved = [n.goal_name for n in graph.nodes if isinstance(n, GoalNode) and n.confidence < 0]
    if unresolved:
        raise PopulationError(f"Could not resolve confidence dependencies for goal nodes: {unresolved}")
