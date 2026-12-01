"""A confidence reasoning graph: CRG's graph types and operations, ported
from megagonlabs/crg_ce (see ``NOTICE.md``): ``graph/edges.py``,
``graph/data_types.py``, ``graph/nodes``, ``graph/utils.py`` (leaves,
breadth-first predecessors, product aggregation), ``utils/graphs.py``
(``render_graph_claims_compact``) and the actions of
``estimators/openhands/tools/gsn/agentic_graph_tools.py``.

Goal nodes hold a claim; an edge goes from a child (source) to its parent
(target): goal → goal ("decomposes_from", "particularizes") and evidence →
goal (an evidence label).  The root is the goal-zero node.  Node ids are
``g0, g1, ...`` and ``e1, e2, ...`` (CRG: random UUIDs; the model sees an
evidence node's id only in a tool result, never in a confidence prompt).
"""

import math
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Union

from .tools import DivideAndConquerAction, GatherEvidenceAction, ParticularizeAction

#: ``_EVIDENCE_EDGE_LABEL_DESCRIPTIONS``, verbatim.
EVIDENCE_EDGE_LABEL_DESCRIPTIONS = {
    "proves": "establishes the target claim as true beyond reasonable doubt",
    "supports": "increases confidence in the target claim",
    "refutes": "establishes the target claim as false beyond reasonable doubt",
    "undermines": "decreases confidence in the target claim",
    "unverified": "identifies missing verification or evidence, without indicating falsehood",
}
#: ``GOAL_EDGE_LABEL_DESCRIPTIONS``, verbatim.
GOAL_EDGE_LABEL_DESCRIPTIONS = {
    "decomposes_from": "is a conjunct in a decomposition of the target goal",
    "particularizes": "restates the target goal concretely for the specific task context",
}


@dataclass
class GoalNode:
    """``GSNGoalNode`` (confidence -1 until set)."""
    id: str
    goal_name: str
    auditable_claim: str
    reasoning: str
    confidence: float = -1
    confidence_rationale: Optional[str] = None
    kind: str = "goal"


@dataclass
class EvidenceNode:
    """``EvidenceNodeV2``."""
    id: str
    evidence: str
    step_numbers: List[int]
    auditable_claim: str
    contribution: str
    confidence: float = -1
    confidence_rationale: Optional[str] = None
    kind: str = "evidence"


Node = Union[GoalNode, EvidenceNode]


@dataclass
class Edge:
    """``ConfidenceEdge``: *source* bears on *target*."""
    source: str
    target: str
    relationship_type: str


@dataclass
class Graph:
    """``ConfidenceGraph``."""
    nodes: List[Node]
    edges: List[Edge] = field(default_factory=list)
    goal_zero_node_id: str = "g0"

    def by_id(self) -> Dict[str, Node]:
        return {n.id: n for n in self.nodes}

    def root(self) -> GoalNode:
        root = self.by_id()[self.goal_zero_node_id]
        assert isinstance(root, GoalNode)
        return root

    def to_json(self) -> Dict[str, object]:
        return {"nodes": [asdict(n) for n in self.nodes], "edges": [asdict(e) for e in self.edges],
                "goal_zero_node_id": self.goal_zero_node_id}

    def _next_id(self, prefix: str) -> str:
        return f"{prefix}{sum(1 for n in self.nodes if n.id.startswith(prefix))}"


def new_graph(goal_name: str, auditable_claim: str, reasoning: str = "") -> Graph:
    """A graph of the goal-zero node only (``get_goal_zero_node``)."""
    return Graph(nodes=[GoalNode(id="g0", goal_name=goal_name, auditable_claim=auditable_claim, reasoning=reasoning)])


# ── Structure ───────────────────────────────────────────────────────────────

def leaves(graph: Graph) -> List[Node]:
    """``get_leaves``: the nodes no edge points to."""
    targets = {e.target for e in graph.edges}
    return [n for n in graph.nodes if n.id not in targets]


def goal_leaves(graph: Graph) -> List[GoalNode]:
    """``get_goal_leaves``: the goals no goal points to."""
    nodes = graph.by_id()
    goal_parents = {e.target for e in graph.edges if isinstance(nodes[e.source], GoalNode)}
    return [n for n in graph.nodes if isinstance(n, GoalNode) and n.id not in goal_parents]


def bfs_predecessor_levels(graph: Graph, target: Node) -> Iterator[List[Node]]:
    """``bfs_predecessor_levels``: the nodes reaching *target*, level by level
    from it."""
    sources: Dict[str, List[str]] = defaultdict(list)
    nodes = graph.by_id()
    for e in graph.edges:
        sources[e.target].append(e.source)
    if target.id not in nodes:
        raise ValueError(f"target_node.id={target.id} not in graph")
    queue = deque([[target.id]])
    visited = set()
    while queue:
        ids = queue.popleft()
        level, next_ids = [], []
        for node_id in ids:
            if node_id in visited:
                continue
            visited.add(node_id)
            level.append(nodes[node_id])
            next_ids.extend(sources[node_id])
        if level:
            yield level
        if next_ids:
            queue.append(next_ids)


def bfs_predecessors(graph: Graph, target: Node) -> Iterator[Node]:
    """``bfs_predecessors``."""
    for level in bfs_predecessor_levels(graph, target):
        yield from level


def predecessor_contexts(graph: Graph, target: Node) -> List[Dict[str, object]]:
    """``get_predecessor_contexts``: each edge into *target*, with its source."""
    nodes = graph.by_id()
    return [{"node": nodes[e.source], "relationship_type": e.relationship_type}
            for e in graph.edges if e.target == target.id]


def render_claims_compact(graph: Graph) -> str:
    """``render_graph_claims_compact``: every node breadth first from the
    root, with its claim and parents (the tool result the model reads)."""
    root = graph.root()
    ordered = [n for level in bfs_predecessor_levels(graph, root) for n in level]
    if len(ordered) != len(graph.nodes):
        raise ValueError(f"Graph has {len(graph.nodes) - len(ordered)} nodes unreachable from goal_zero_node_id")
    name = {n.id: (n.goal_name if isinstance(n, GoalNode) else n.id) for n in ordered}
    parents: Dict[str, List[str]] = defaultdict(list)
    for e in graph.edges:
        parents[e.source].append(e.target)
    out = []
    for n in ordered:
        ps = [name[p] for p in parents[n.id]]
        out.append(f"Node: {name[n.id]}\nClaim: {n.auditable_claim}\nParents: {', '.join(ps) if ps else 'None'}")
    return "\n\n".join(out)


# ── Tool actions (``apply_agentic_graph_action``, ``apply_agentic_evidence_action``) ──

def apply_goal_action(graph: Graph, action: Union[DivideAndConquerAction, ParticularizeAction]) -> Graph:
    """Develop one goal by a strategy; ValueError, the graph unchanged, when
    the action does not apply."""
    targets = [n for n in graph.nodes if isinstance(n, GoalNode) and n.goal_name == action.target_goal_identifier]
    if len(targets) != 1:
        raise ValueError(f"Expected exactly one target goal named {action.target_goal_identifier!r}, "
                         f"found {len(targets)}")
    target = targets[0]
    nodes = graph.by_id()
    if any(e.target == target.id and isinstance(nodes[e.source], GoalNode) for e in graph.edges):
        raise ValueError(f"Goal {action.target_goal_identifier!r} has more than one strategy")
    if isinstance(action, DivideAndConquerAction):
        specs, relationship = action.sub_goals, "decomposes_from"
    else:
        specs, relationship = [action.particularized_goal], "particularizes"
    existing = {n.goal_name for n in graph.nodes if isinstance(n, GoalNode)}
    names = [s.goal_identifier for s in specs]
    duplicates = sorted({x for x in names if names.count(x) > 1})
    if duplicates:
        raise ValueError(f"Duplicate child goal names: {duplicates}")
    reused = sorted(existing.intersection(names))
    if reused:
        raise ValueError(f"Duplicate goal names: {reused}")
    out = Graph(nodes=list(graph.nodes), edges=list(graph.edges), goal_zero_node_id=graph.goal_zero_node_id)
    for s in specs:
        child = GoalNode(id=out._next_id("g"), goal_name=s.goal_identifier, auditable_claim=s.auditable_claim,
                         reasoning=s.reasoning)
        out.nodes.append(child)
        out.edges.append(Edge(source=child.id, target=target.id, relationship_type=relationship))
    return out


def apply_evidence_action(graph: Graph, action: GatherEvidenceAction) -> Graph:
    """Attach the evidence catalog to the current leaf goals; ValueError,
    the graph unchanged, when the action does not apply."""
    leaf_goals = [n for n in leaves(graph) if isinstance(n, GoalNode)]
    by_name = {g.goal_name: g for g in leaf_goals}
    if len(by_name) != len(leaf_goals):
        raise ValueError("Duplicate leaf goal identifiers")
    unknown = sorted({e.target_goal_identifier for e in action.evidence_edges} - set(by_name))
    if unknown:
        raise ValueError(f"Unknown target goal identifiers: {unknown}")
    used = {e.evidence_key for e in action.evidence_edges}
    out = Graph(nodes=list(graph.nodes), edges=list(graph.edges), goal_zero_node_id=graph.goal_zero_node_id)
    by_key: Dict[str, EvidenceNode] = {}
    # Numbered after the graph's evidence nodes (a second call in one
    # response adds to them; CRG's ids are fresh UUIDs).
    first = sum(1 for n in graph.nodes if isinstance(n, EvidenceNode)) + 1
    for item in action.evidence_catalog:
        if item.evidence_key in used:
            node = EvidenceNode(id=f"e{first + len(by_key)}", evidence=item.evidence,
                                step_numbers=list(item.step_numbers), auditable_claim=item.auditable_claim,
                                contribution=item.contribution)
            by_key[item.evidence_key] = node
    out.nodes.extend(by_key.values())
    out.edges.extend(Edge(source=by_key[e.evidence_key].id, target=by_name[e.target_goal_identifier].id,
                          relationship_type=e.relationship_type) for e in action.evidence_edges)
    return out


# ── Aggregation ─────────────────────────────────────────────────────────────

def log_space_product(values: List[float]) -> float:
    """``log_space_product``: the product, zero absorbing."""
    if any(v == 0 for v in values):
        return 0.0
    return math.exp(math.fsum(math.log(v) for v in values))


def aggregate_goal_confidences(graph: Graph, aggregate: Callable[[List[float]], float] = log_space_product) -> None:
    """``aggregate_goal_confidences`` (in place): each goal with goal
    children gets the aggregate of its children's confidences, bottom up."""
    nodes = graph.by_id()
    children: Dict[str, List[str]] = defaultdict(list)
    for e in graph.edges:
        if isinstance(nodes[e.source], GoalNode) and isinstance(nodes[e.target], GoalNode):
            children[e.target].append(e.source)
    goals = {n.id: n for n in graph.nodes if isinstance(n, GoalNode)}
    resolved = set(goals) - set(children)
    unresolved = set(children)
    while unresolved:
        done = set()
        for gid in unresolved:
            kids = children[gid]
            if not all(k in resolved for k in kids):
                continue
            values = [goals[k].confidence for k in kids]
            if any(v < 0 for v in values):
                continue
            goals[gid].confidence = aggregate(values)
            goals[gid].confidence_rationale = f"[product of child goals] {goals[gid].confidence_rationale or ''}".strip()
            done.add(gid)
        if not done:
            break
        resolved |= done
        unresolved -= done


def depth(graph: Graph) -> int:
    """Strategy edges on the longest root-to-leaf goal path."""
    nodes = graph.by_id()
    children: Dict[str, List[str]] = defaultdict(list)
    for e in graph.edges:
        if isinstance(nodes[e.source], GoalNode):
            children[e.target].append(e.source)

    def walk(gid: str) -> int:
        return 1 + max(walk(c) for c in children[gid]) if children[gid] else 0

    return walk(graph.goal_zero_node_id)
