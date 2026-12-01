"""DoG's 8 features of a DAG: the reference code ``ei`` (with ``Qr``,
``Xr``, ``Br``), ported line by line (DoG Appendix H; the playground bundle).

The features, in the calibrator's order (:data:`FEATURES`):

    v3_consistency        answer_consistency: consistent 1, minor_inconsistency
                          0.5, major_inconsistency 0, else 0.5
    v3_all_addressed      all_constraints_addressed truthy: 1, else 0
    v3_n_low_plaus        nodes with independent_plausibility "low"
    v3_n_hedged_nodes     nodes with a truthy hedged
    v3_n_high_plaus       nodes with independent_plausibility "high"
    log_min_obs_in_chain  log1p of the shortest observation (characters, the
                          whole observation) among the steps the answer
                          chain's nodes cite (step_indices, from 1, positions
                          in the step list); none cited: of every step; no
                          step: 0
    n_orphan_nodes        nodes not in the answer chain
    frac_orphan           n_orphan_nodes / max(1, nodes)

The answer chain is the answer node and every node it reaches through
``parents`` (any relation), breadth first.  An answer node id that is no
node's id: every node is an orphan (frac 1) and the shortest observation
is of every step.  A DAG without a non-empty ``nodes`` list: the defaults
(consistency 0.5, the others 0).

JavaScript semantics kept: truthiness (``Br``: None, False, 0, "" are
false; NaN, non-empty lists and objects true); node ids as Map keys (1 and
1.0 are one id; true, "1" and 1 are three); "integer" for parent and step
ids means a number with no fraction (not a boolean).
"""

import math
from typing import Any, Dict, Hashable, List, Optional

from ...shared.tool_steps import ToolStep, observation_text

#: The bundle's ``Wr``: the feature order of the calibrator.
FEATURES = ("v3_consistency", "v3_all_addressed", "v3_n_low_plaus", "v3_n_hedged_nodes", "v3_n_high_plaus",
            "log_min_obs_in_chain", "n_orphan_nodes", "frac_orphan")

#: The bundle's ``qr``.
CONSISTENCY = {"consistent": 1.0, "minor_inconsistency": 0.5, "major_inconsistency": 0.0}

_DEFAULTS = {"v3_consistency": 0.5, "v3_all_addressed": 0, "v3_n_low_plaus": 0, "v3_n_hedged_nodes": 0,
             "v3_n_high_plaus": 0, "log_min_obs_in_chain": 0, "n_orphan_nodes": 0, "frac_orphan": 0}


def truthy(value: Any) -> bool:
    """``Br``."""
    if value is None or value is False:
        return False
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value != 0 or value != value
    if isinstance(value, str):
        return value != ""
    if isinstance(value, (list, dict)):
        return len(value) > 0
    return True


def _is_integer(value: Any) -> bool:
    """``typeof v == "number" && Number.isInteger(v)``."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and float(value).is_integer())


def _key(value: Any) -> Hashable:
    """*value* as a JavaScript Map key (SameValueZero)."""
    if isinstance(value, bool):
        return ("boolean", value)
    if isinstance(value, (int, float)):
        return ("number", float(value))
    if isinstance(value, str):
        return ("string", value)
    if value is None:
        return ("null", None)
    return ("object", id(value))


def _parent_ids(node: Dict[str, Any]) -> List[Any]:
    """``Xr``: the parent ids of *node* (objects' ``id``, or integers)."""
    parents = node.get("parents")
    if not isinstance(parents, list):
        return []
    out = []
    for p in parents:
        if isinstance(p, dict):
            if p.get("id") is not None:
                out.append(p["id"])
        elif _is_integer(p):
            out.append(p)
    return out


def _graph(dag: Any) -> Optional[Dict[str, Any]]:
    """``Qr``: the nodes, nodes by id, the answer chain (ids as keys) and
    whether the answer node is found; None without a non-empty node list."""
    if not truthy(dag) or not isinstance(dag, dict):
        return None
    nodes = dag.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        return None
    by_id: Dict[Hashable, Dict[str, Any]] = {}
    for node in nodes:
        if isinstance(node, dict):
            by_id[_key(node.get("id"))] = node
    parents = {k: [_key(p) for p in _parent_ids(node)] for k, node in by_id.items()}
    answer = _key(dag.get("answer_node_id"))
    chain = set()
    found = answer in by_id
    if found:
        chain.add(answer)
        queue = [answer]
        while queue:
            current = queue.pop(0)
            for p in parents.get(current, []):
                if p in by_id and p not in chain:
                    chain.add(p)
                    queue.append(p)
    return {"nodes": nodes, "by_id": by_id, "chain": chain, "found": found}


def _observation_size(step: ToolStep) -> int:
    """``$r``: the characters of a step's whole observation."""
    return len(observation_text(step.observation))


def dag_features(steps: List[ToolStep], dag: Any) -> List[float]:
    """``ei``: the 8 features of *dag* on the query's *steps*, in
    :data:`FEATURES` order."""
    f: Dict[str, float] = dict(_DEFAULTS)
    graph = _graph(dag)
    if graph is None:
        return [f[name] for name in FEATURES]
    consistency = dag.get("answer_consistency")
    f["v3_consistency"] = CONSISTENCY[consistency] if isinstance(consistency, str) and consistency in CONSISTENCY else 0.5
    f["v3_all_addressed"] = 1 if truthy(dag.get("all_constraints_addressed")) else 0
    for node in graph["nodes"]:
        if isinstance(node, dict):
            if node.get("independent_plausibility") == "low":
                f["v3_n_low_plaus"] += 1
            if node.get("independent_plausibility") == "high":
                f["v3_n_high_plaus"] += 1
            if truthy(node.get("hedged")):
                f["v3_n_hedged_nodes"] += 1

    def every_step() -> Optional[float]:
        return math.log1p(min(_observation_size(s) for s in steps)) if steps else None

    total = len(graph["nodes"])
    if graph["found"]:
        chain = graph["chain"]
        f["n_orphan_nodes"] = total - len(chain)
        f["frac_orphan"] = (total - len(chain)) / max(1, total)
        shortest = math.inf
        for k in chain:
            indices = graph["by_id"][k].get("step_indices")
            if isinstance(indices, list):
                for index in indices:
                    if not _is_integer(index):
                        continue
                    i = int(index) - 1
                    if 0 <= i < len(steps):
                        shortest = min(shortest, _observation_size(steps[i]))
        if shortest == math.inf:
            fallback = every_step()
            f["log_min_obs_in_chain"] = fallback if fallback is not None else 0
        else:
            f["log_min_obs_in_chain"] = math.log1p(shortest)
    else:
        f["n_orphan_nodes"] = total
        f["frac_orphan"] = 1
        fallback = every_step()
        f["log_min_obs_in_chain"] = fallback if fallback is not None else 0
    return [f[name] for name in FEATURES]
