"""CRG, Confidence Reasoning Graphs, on the agent's trajectory (``--uq-method crg``).

Paper:  King, Fatahi Bayat, Bussotti, Pezeshkpour and Hruschka, "Confidence
        Reasoning Graphs: Structured Confidence Estimation for LLM Agents",
        arXiv 2610.07948 (v1, 2026-10-06; submitted to ICLR 2027).
Code:   https://github.com/megagonlabs/crg_ce (commit 7523d2b, 2026-10-13;
        BSD 3-Clause with attribution, see ``NOTICE.md``); its headline run
        ``runs/dev_set/ours/qwen38_27b_agentic_fp8_max_depth_5.yaml``,
        ported here, with the OpenHands SDK it runs on (1.31.0).

What it does (training-free; one query at a time):
1. Construction (``construct``): a tool-calling conversation decomposes the
   root claim "The agent's final delivered result satisfies the substantive
   success criteria of the user's task" into a tree of success conditions
   (``divide_and_conquer``: necessary and jointly sufficient children;
   ``particularize``: the same claim made concrete for the task), at most 5
   responses, then attaches evidence from cited trajectory steps to the leaf
   goals (supports / undermines / unverified).  It reads CRG's system prompt
   with the domain's success criteria, the full trajectory and the task.
2. Population (``populate``): one call per leaf goal gives its confidence
   (0-100 %), from its evidence and the trajectory condensed to the steps
   the evidence cites; 4 calls at a time (CRG's headline run is async,
   at most 8 at a time: speed only).
3. The root's confidence is the product of the leaf goals' (through the
   tree): the score.  CRG's main method has no calibration step.

Prompts: CRG's, verbatim (``prompts/``, read as UTF-8, Jinja with strict
undefined, each rendered and stripped, as CRG does); the domain success
criteria are ours, in their format (``prompts/domains/deep_research_qa.txt``:
CRG wrote none for QA).  The tools are offered as OpenHands offers them
(``tools``: CRG's three, OpenHands' ``finish`` and ``think``, OpenHands'
schemas).  The trajectory is rendered as CRG renders an OpenHands
conversation (``trajectory``).

Where it departs from CRG's code, and why:
* The model is one backbone for every baseline (``--uq-model`` on
  its backend, ``shared.uq_llm.method_route``: the stage's local vLLM server,
  CRG making several calls per query, or OpenRouter with its provider pin): every method is
  compared on the same model (CRG: Qwen3.8-27B-FP8, separate from the agent, as here).
* Reasoning off and temperature 0, as for every baseline call.  CRG's
  construction conversation runs with reasoning "medium", top_p 0.95 and
  its ``completion_kwargs`` (temperature 1.0, top_k 20, presence_penalty 0,
  min_p 0, repetition_penalty 1); its leaf calls pass top_p 0.95 and
  reasoning "medium" only (the provider's default temperature).
* The tool conversation is our loop, not OpenHands' (``construct``): the
  same tools, schemas, limits, checks, error texts and nudges.
* Each response's content is the turn's reasoning (OpenHands shows a
  response's visible text only; our agents have no other narration), and
  the answer is a final ``finish`` call (``trajectory``).
* A query the model gives no usable graph or leaf confidence for, or whose
  prompt does not fit the context window, has no score, its reason saved
  with the turns and leaf calls run so far (CRG: the query fails and is run
  again; with temperature 0 a rerun repeats it; CRG left out trajectories
  past 262k tokens).  Any other API error is not saved and the next uq
  stage runs the query again, as for every method.
* Output cap 16,000 tokens per call (CRG sets none).

Records of a query (its line of ``uq/crg/{model}/queries.jsonl``, read back by ``utils.run_files.uq``), schema_version 4::

    line 1  {"record": "meta", "schema_version": 4, "query_id": "q1", "question": "...",
             "responses": 12, "action_steps": 13, "trajectory_chars": 98234,
             "tokens": {"input_tokens": 612034, "output_tokens": 9310, "total_tokens": 621344, "num_calls": 14}}
    steps   {"record": "step", "query_id": "q1", "phase": "construction" | "evidence" | "leaf", ...}
    last    {"record": "final", "query_id": "q1", "confidence": 0.42, "parsed": true, "answer": "...",
             "reply": null, "finish_reason": "stop", "error": null,
             "leaf_goals": 6, "depth": 3, "construction_responses": 4, "evidence_attempts": 1, "stuck": null,
             "graph": {"nodes": [...], "edges": [...], "goal_zero_node_id": "g0"}}

``answer`` is the agent's committed answer, ``reply`` null (the score comes
from many replies, saved in the steps), ``finish_reason`` that of the last
leaf in leaf order (its last attempt; each leaf step keeps its own); ``stuck`` the phase OpenHands' stuck detection stopped
("construction" or "evidence"; ``construct``), or null.  ``confidence`` is null with ``parsed`` false and ``error`` set
when the query has no score; the evaluation leaves it out.

Schema history: 2 (2026-12-01) added ``answer``, ``reply`` and
``finish_reason`` to the final line (the baselines' common fields).
3 (2026-12-07, re-check against crg_ce 7523d2b and the OpenHands SDK
1.31.0 wheel: the error texts match): phase 2 fails at the next attempt
once a response ends the conversation without an evidence call (CRG
cannot resume it; it was asked again); OpenHands' stuck detection
(``stuck``); in the leaf prompts the cited calls' ids are numbered again in
call order (``remap_tool_call_ids``); the leaf JSON schema under CRG's
name and description (``ConfidenceEstimateLiteLLM``).
4 (2026-12-07): the committed answer also reads an ``Exact Answer:``
inside a line (``agent_answer``); each leaf step keeps its
``finish_reason``, the final line's is the last leaf's.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

from ...base import DocsOf, Score, UQOutput, UQScorer
from ...shared.agent_answer import committed_answer
from ...shared.baseline import TrajectoryBaseline, baseline_llm, context_window_error, final_fields, usage_since
from ...shared.prompts import read_prompt
from ...shared.saved_query import SavedQuery
from ...shared.uq_llm import request_timeout
from . import tools as t
from .construct import EVIDENCE_ATTEMPTS, EVIDENCE_MAX_ITERATIONS, MAX_STEPS, Construction, ConstructionError, construct
from .graph import (EVIDENCE_EDGE_LABEL_DESCRIPTIONS, GOAL_EDGE_LABEL_DESCRIPTIONS, Graph, GoalNode, depth,
                    goal_leaves, leaves, new_graph)
from .parse import SCALE_MAX, SCALE_MIN, SCALE_SUFFIX
from .populate import LEAF_ATTEMPTS, LEAF_WORKERS, PopulationError, populate
from .trajectory import render, responses, step_count

_PROMPTS = Path(__file__).parent / "prompts"
#: The domain success criteria file (ours, in CRG's format).
DOMAIN_CRITERIA = "domains/deep_research_qa.txt"

#: The root goal of CRG's headline run (``goal_zero_*``).
GOAL_ZERO_NAME = "Successful Final Outcome"
GOAL_ZERO_CLAIM = "The agent's final delivered result satisfies the substantive success criteria of the user's task"
GOAL_ZERO_REASONING = ""

#: Output tokens per call (module docstring).
MAX_TOKENS = 16000
#: Seconds per API call: prompts of 100k+ tokens and tool replies of thousands
#: (the local server: ``uq_llm.request_timeout``).
REQUEST_TIMEOUT = 600.0


def _template(name: str):
    """A CRG template (``resolve_template``: Jinja, strict undefined)."""
    from jinja2 import StrictUndefined, Template
    return Template(read_prompt(_PROMPTS / name), undefined=StrictUndefined)


class CrgUQ(TrajectoryBaseline):
    """The root confidence of a confidence reasoning graph (module docstring)."""

    name = "crg"
    description = ("the product of leaf-goal confidences of a success-claim tree an LLM builds with tools over the "
                   "trajectory and grounds in cited steps (Confidence Reasoning Graphs, King et al. 2026, ported "
                   "from its code)")
    #: A tool conversation of several calls per query: the stage's server.
    uq_backend = "vllm"
    #: Schema 4 (2026-12-07): module docstring, schema history.
    schema_version = 4
    eval_min_schema = 4
    scores = (Score("CRG", "crg", "confidence", headline=True),)
    prompt_dir = _PROMPTS

    def openrouter_provider(self) -> Optional[Dict[str, Any]]:
        """The precision pin, with OpenRouter's ``require_parameters``: only
        a host that takes every parameter of the request (the tools of the
        construction, the JSON schema of the leaf estimates) serves it, so
        the replies are constrained as on the local server (vLLM's tool
        parser and guided decoding).  None on the local server."""
        from ...shared.uq_llm import precision_pin
        pin = precision_pin(self.call_llm())
        return {**pin, "require_parameters": True} if pin else None

    def settings(self) -> Dict[str, Any]:
        return {**super().settings(), "max_tokens": MAX_TOKENS, "max_steps": MAX_STEPS,
                "evidence_attempts": EVIDENCE_ATTEMPTS, "leaf_attempts": LEAF_ATTEMPTS, "leaf_workers": LEAF_WORKERS,
                "evidence_edge_labels": list(t.EVIDENCE_EDGE_LABELS), "confidence_population_mode": "goal_leaves_product",
                "condense": "summarize_uncited", "scale": [SCALE_MIN, SCALE_MAX, SCALE_SUFFIX],
                "domain_success_criteria": DOMAIN_CRITERIA, "code": "megagonlabs/crg_ce@7523d2b"}

    def new_scorer(self) -> "CrgScorer":
        llm = baseline_llm(self.call_llm(), self.openrouter_provider())
        return CrgScorer(llm, self.max_passage_tokens())


class CrgScorer(UQScorer):
    """One graph per query on its own generator (its own token count) and
    its own pool of leaf-call threads (kept across its queries: the client
    keeps one event loop per thread)."""

    def __init__(self, llm, max_passage_tokens: Optional[int]) -> None:
        self.llm = llm
        self.max_passage_tokens = max_passage_tokens
        self.pool = ThreadPoolExecutor(max_workers=LEAF_WORKERS, thread_name_prefix="crg-leaf")
        self.system = _template("system_prompt.j2")
        self.decompose = _template("goal_decomposition.j2")
        self.evidence = _template("evidence_gathering.j2")
        self.estimation_system = _template("estimation/system_prompt.j2").render().strip()
        self.leaf = _template("estimation/assign_confidence_to_goal.j2")
        self.criteria = _template(DOMAIN_CRITERIA).render().strip()

    def _prompts(self, question: str, trajectory: str, graph: Graph) -> Dict[str, str]:
        root = graph.root()
        edge_types = {**{k: EVIDENCE_EDGE_LABEL_DESCRIPTIONS[k] for k in t.EVIDENCE_EDGE_LABELS},
                      **GOAL_EDGE_LABEL_DESCRIPTIONS}
        system = self.system.render(overall_goal=root.goal_name, overall_goal_auditable_claim=root.auditable_claim,
                                    edge_relationship_types=edge_types,
                                    domain_success_criteria=self.criteria).strip()
        goal = self.decompose.render(overall_goal=root.goal_name, overall_goal_auditable_claim=root.auditable_claim,
                                     target_goal=root.goal_name, target_goal_auditable_claim=root.auditable_claim,
                                     divide_and_conquer_function_name=t.DIVIDE_AND_CONQUER,
                                     particularize_function_name=t.PARTICULARIZE, finish_function_name=t.FINISH,
                                     max_goal_decomposition_depth=MAX_STEPS, trajectory=trajectory,
                                     problem_statement=question).strip()
        return {"system": system, "goal": goal}

    def _evidence_instruction(self, graph: Graph) -> str:
        """The phase 2 message, with the tree's leaf goals (``generate_graph``)."""
        sub_goals = [n for n in leaves(graph) if isinstance(n, GoalNode)]
        return self.evidence.render(sub_goals=sub_goals, gather_evidence_function_name=t.GATHER_EVIDENCE,
                                    evidence_gathering_max_iterations=EVIDENCE_MAX_ITERATIONS).strip()

    def score(self, saved: SavedQuery, docs_of: Optional[DocsOf],
              progress: Callable[[str], None]) -> UQOutput:
        rs = responses(saved, docs_of, self.max_passage_tokens)
        trajectory = render(rs)
        question = saved.question
        answer = committed_answer(saved.answer) if saved.answer else ""
        built = Construction(graph=new_graph(GOAL_ZERO_NAME, GOAL_ZERO_CLAIM, GOAL_ZERO_REASONING))
        prompts = self._prompts(question, trajectory, built.graph)
        call_kwargs = {"max_tokens": MAX_TOKENS, "request_timeout": request_timeout(self.llm, REQUEST_TIMEOUT)}
        meta: Dict[str, Any] = {"responses": len(rs), "action_steps": step_count(rs), "trajectory_chars": len(trajectory)}
        final = final_fields(answer, leaf_goals=None, depth=None, construction_responses=None, evidence_attempts=None,
                             stuck=None, graph=None)
        leaf_records: List[Dict[str, Any]] = []
        before = self.llm.token_meter.snapshot()

        def leaf_prompt(goal: GoalNode, cited: Set[int], contexts: List[Dict[str, Any]]) -> str:
            return self.leaf.render(goal=goal, problem_statement=question, predecessor_contexts=contexts,
                                    scale_min=SCALE_MIN, scale_max=SCALE_MAX, scale_suffix=SCALE_SUFFIX,
                                    overall_goal=GOAL_ZERO_NAME, overall_goal_auditable_claim=GOAL_ZERO_CLAIM,
                                    trajectory=render(rs, cited)).strip()

        try:
            progress("CRG construction")
            construct(self.llm, built, prompts["system"], prompts["goal"], self._evidence_instruction, call_kwargs)
            progress(f"CRG leaf confidences ({len(goal_leaves(built.graph))})")
            populate(self.llm, built.graph, self.estimation_system, leaf_prompt, call_kwargs, self.pool, leaf_records)
            final.update(confidence=built.graph.root().confidence, parsed=True)
        except (ConstructionError, PopulationError) as exc:
            final["error"] = f"{type(exc).__name__}: {exc}"
        except Exception as exc:  # noqa: BLE001
            error = context_window_error(exc)
            if error is None:  # not saved: the next uq stage runs it again
                return UQOutput(failed=f"CRG call: {type(exc).__name__}: {exc}")
            final["error"] = error
        graph = built.graph
        final.update(finish_reason=leaf_records[-1].get("finish_reason") if leaf_records else None,
                     construction_responses=built.construction_responses, evidence_attempts=built.evidence_attempts,
                     stuck=built.stuck,
                     leaf_goals=len(goal_leaves(graph)) if len(graph.nodes) > 1 else 0, depth=depth(graph),
                     graph=graph.to_json())
        meta["tokens"] = usage_since(self.llm, before)
        steps = built.turns + [{"phase": "leaf", **r} for r in leaf_records]
        return UQOutput(meta=meta, steps=steps, final=final)
