"""What the sampling-based methods share (self-consistency, reasoning
consistency, RRR consistency, R2C): new runs of the run's own agent, each
starting from a prefix of the saved trajectory (or a perturbed one), and the
share of their answers equivalent to the agent's answer as the confidence.

Source: HeydarSoudani/R2C (SIGIR 2026), commit f8bca17,
``run_uncertainty_estimation/consistency_methods`` (one class per method,
``get_masked_traces``: the N new traces and their answers) and
``run_uncertainty_estimation/ue_methods/majority_voting.py`` (the
confidence: the share of the N answers equivalent to the prediction,
``shared.answer_equivalence``).

The saved run is the reference: the generate stage is not run again and
its answer is the one scored.  Each method plans N samples per query
(:meth:`ResamplingMethod.plan_samples`): a prefix of turns
(``deep_research_agents.shared.prefix.PrefixTurn``: the saved iterations
kept, then any made-up turn) and whether the agent may still search; the
agent then runs from the prefix (``BasicAgent.run_from_prefix``), with its
own model and settings (those of ``run_config.json``'s agent section) and
the run's search tool (rebuilt from its searcher section: same retriever,
index, rerankers, ``top_k`` and ``seen_top_k``).

* Unit of a step: one agent iteration (its search calls together); an
  iteration of the saved run is :func:`saved_turns`, its documents read
  from the corpus by id and shown as in the run.
* Decoding of the new runs: the agent's own (our agents send no
  temperature: the provider's default sampling, as in the saved run);
  R2C samples at its ``consistency_temperature`` 1.0.
* N = :data:`N_SAMPLES` (R2C's ``n_generations`` default is 10); the
  random draws come from a generator seeded per query (:data:`SEED`, R2C's
  ``--seed`` default, and the query id), so a rerun draws the same.
* The samples of a query run in parallel (one agent each); the queries in
  ``--workers`` threads, as every uq method's.
* The agent's runs, the R2C helper calls and the equivalence judge all
  count in ``meta["tokens"]`` (the cost group), with the agent's and the
  uq model's apart (``agent_tokens``, ``uq_tokens``).

Agents: the tool-calling agents that continue from a prefix (``oss``,
``glm``: ``SUPPORTS_PREFIX``), on the run's backend: OpenRouter for an
``api`` run; for a ``vllm`` run the method starts the agent's vLLM server
for its queries (a GPU job; the prompt date of the run), laid out as the
generate stage lays it out (``pipeline.resources.plan_gpus``: the retriever
beside the agent, the dense index on a GPU when it fits, else FAISS on the
CPU), and stops it after.

Per-query file ``uq/{method}/{model}/{query_id}.jsonl``::

    line 1  {"record": "meta", "schema_version": 1, ..., "iterations": 23,
             "tokens": {...}, "agent_tokens": {...}, "uq_tokens": {...}}
    steps   {"record": "step", "sample": 0, "cut": 7, "action": "qp", "answer_only": false,
             "prefix_iterations": 8, "perturbation": {...}, "generation": "...",
             "answer": "1987", "equivalent": true, "verdict_by": "judge", "verdict_reply": "Yes",
             "num_iterations": 19, "searches": 11, "trajectory": [...], "tokens": {...}}
    last    {"record": "final", "confidence": 0.6, "answer": "1987", "n_samples": 5,
             "n_equivalent": 3, "fallback": null, "error": null}

``cut`` is the number of saved iterations the sample keeps unchanged;
``trajectory`` the sample's own steps (``iteration``, ``action_type``,
``think``, ``search_query``, ``doc_ids``; the answer turn's ``generation``),
the prefix's left out (the made-up turns are in ``perturbation``).
``fallback`` names the method whose samples were drawn when the method
itself has no step to work on (R2C's fallbacks: a run without a search
iteration).

Failures.  A sampled run without an answer (every agent call failed: the
agents answer in a forced call otherwise) or a judge reply that is neither
"yes" nor "no" is not counted as a disagreement: the query is not saved
(``UQOutput.failed``) and the next uq stage runs it again.  A helper prompt
past the uq model's window (R2C's ``av`` summarizes every document of the
trajectory) is saved with ``error`` and no confidence, as the baselines
save theirs.  Before anything is saved, the method stops when the run's
agent cannot be run again here: not one of :data:`AGENTS`; an ``api`` run
resolved now to another model than the run's (the OpenRouter registry) or
without ``OPENROUTER_API_KEY``; a ``vllm`` run without the agent's server
spec or without a GPU.
"""

import contextlib
import itertools
import os
import random
import threading
from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from deep_research_agents.shared.prefix import PrefixCall, PrefixTurn

from ..base import DocsOf, UQOutput, UQScorer
from .agent_answer import committed_answer
from .answer_equivalence import PROMPT_DIR as EQUIVALENCE_PROMPT_DIR
from .answer_equivalence import is_missing, judge_equivalence
from .baseline import TrajectoryBaseline, baseline_llm, context_window_error, usage_since
from .prompts import prompt_hash
from .saved_query import SavedQuery

#: New runs per query (R2C ``n_generations``; ours: user decision 2026-12-01).
N_SAMPLES = 5
#: The seed of every query's draws (R2C ``--seed`` default), with its id.
SEED = 10
#: The agents that continue from a prefix (internal names).
AGENTS = ("oss", "glm")

_TOKEN_KEYS = ("input_tokens", "output_tokens", "total_tokens", "num_calls")


@dataclass
class SamplePlan:
    """One new run: the turns it starts after and whether it may search.

    Attributes:
        prefix:       The turns taken as the agent's own (no call, no search).
        answer_only:  The run has no tool: it answers from the prefix.
        cut:          The saved iterations kept unchanged (its record).
        action:       The perturbation applied (R2C's ``qp``, ``ct``, ``av``).
        perturbation: What the perturbation made (its record).
    """
    prefix: List[PrefixTurn]
    answer_only: bool = False
    cut: Optional[int] = None
    action: Optional[str] = None
    perturbation: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SampleInput:
    """What a method plans one query's samples from.

    Attributes:
        saved:  The query's saved run.
        turns:  Its search iterations as prefix turns (:func:`saved_turns`).
        answer: The agent's committed answer ("" when it gave none).
        rng:    The query's random generator (:data:`SEED` and its id).
        llm:    The uq model's client (R2C's helper calls).
        search: The run's search tool: ``search(query, reasoning)``, the
                documents the agent would be shown.
    """
    saved: SavedQuery
    turns: List[PrefixTurn]
    answer: str
    rng: random.Random
    llm: Any
    search: Callable[[str, Optional[str]], List[Dict[str, Any]]]


def saved_turns(saved: SavedQuery, docs_of: DocsOf) -> List[PrefixTurn]:
    """The search iterations of *saved* as prefix turns: each its whole
    reasoning, its calls with a query (their documents read by id, in the
    order shown), its agent iteration and output tokens."""
    turns = []
    for it in saved.iterations:
        calls = [PrefixCall(c.query, docs_of(c.doc_ids) if c.doc_ids else []) for c in it.calls if c.query]
        if calls:
            turns.append(PrefixTurn(reasoning=it.reasoning, calls=calls, iteration=it.agent_iteration,
                                    output_tokens=it.output_tokens))
    return turns


def self_consistency_plans(n: int) -> List[SamplePlan]:
    """*n* runs from the question (R2C ``SelfConsistency``)."""
    return [SamplePlan(prefix=[], cut=0) for _ in range(n)]


def last_step_plans(turns: List[PrefixTurn], n: int) -> List[SamplePlan]:
    """*n* answer turns after every saved iteration, without tools (R2C
    ``RRRConsistency``, its partial-reasoning prefix left out)."""
    return [SamplePlan(prefix=list(turns), answer_only=True, cut=len(turns)) for _ in range(n)]


def _add_usage(total: Dict[str, int], usage: Optional[Dict[str, int]]) -> None:
    for key in _TOKEN_KEYS:
        total[key] = total.get(key, 0) + int((usage or {}).get(key) or 0)


def _sample_steps(trajectory: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The sample's own steps of a run's trajectory (module docstring)."""
    out = []
    for step in trajectory:
        if step.get("replayed"):
            continue
        row = {"iteration": step.get("iteration"), "action_type": step.get("action_type"),
               "think": step.get("think") or ""}
        if step.get("search_query"):
            row["search_query"] = step["search_query"]
            row["doc_ids"] = list(step.get("component_doc_ids") or [])
        if step.get("generation"):
            row["generation"] = step["generation"]
        out.append(row)
    return out


class ResamplingMethod(TrajectoryBaseline):
    """A sampling-based method (module docstring); a subclass plans the
    samples (:meth:`plan_samples`)."""

    tasks = ("qa",)
    reads_documents = True
    # The run's retriever on a GPU of the job, and on a vllm run its agent's server.
    local_gpu = True
    runs_agent = True
    n_samples: int = N_SAMPLES

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        #: The run's search tool while ``serve`` runs.
        self.search_tool = None
        #: The copies of the agent's data-parallel vLLM server ``serve``
        #: started (0: none, an API run); the agents are spread over them.
        self.agent_copies = 0
        self._agent_count = itertools.count()
        self._agent_count_lock = threading.Lock()
        # Before the uq stage saves the method's settings or removes its files.
        self._check_agent()
        if not self.ctx.index_dir:
            raise SystemExit(f"{self.name} searches again: the run's index directory is not known (--index-dir)")

    # ── The run's agent and searcher ──────────────────────────────────────

    def _agent_section(self) -> Dict[str, Any]:
        return self.ctx.run_config.get("agent") or {}

    def _searcher_section(self) -> Dict[str, Any]:
        return self.ctx.run_config.get("searcher") or {}

    def _internal_agent(self) -> str:
        from utils.models import AGENT_MODEL_ALIAS
        cli = self._agent_section().get("model", "")
        return AGENT_MODEL_ALIAS.get(cli, cli)

    def _check_agent(self) -> None:
        """Stop when the run's agent cannot continue from a prefix here."""
        agent = self._agent_section()
        if self._internal_agent() not in AGENTS:
            raise SystemExit(f"{self.name} runs the run's agent again: {agent.get('model')!r} does not "
                             f"continue from a prefix (one of {', '.join(AGENTS)})")
        backend = agent.get("backend")
        if backend == "vllm":
            # The agent's server, started by ``serve`` on this job's GPUs.
            from pipeline.resources import count_gpus
            from reasoner_component.vllm_server.registry import server_spec
            if server_spec(self._server_model()) is None:
                raise SystemExit(f"{self.name} runs the run's agent again on vLLM: {self._server_model()!r} "
                                 "has no server spec (reasoner_component/vllm_server/registry.py)")
            if count_gpus() == 0:
                raise SystemExit(f"{self.name} runs the run's agent again on its vLLM server: no GPU is visible "
                                 "(run the uq stage of a vllm run in a GPU job: scripts/run_dra_inference.sh)")
            then, now = self.ctx.run_config.get("environment") or {}, self._environment_now()
            changed = sorted(k for k in ("packages", "agent_server", "weights_revision")
                             if then.get(k) != now.get(k))
            if changed:
                print(f"[{self.name}] WARNING: the agent's vLLM environment differs from the generation's "
                      f"({', '.join(changed)}): the samples are drawn in this call's")
            return
        if backend != "api":
            raise SystemExit(f"{self.name} runs the run's agent again: its backend {backend!r} is not vllm or api")
        # ``build_agent`` resolves the backend again (the registry): it must
        # give the run's model, and the API needs its key here.
        from utils.models import resolve_agent_backend
        now = resolve_agent_backend(agent.get("model", ""), "api")
        if now != ("api", agent.get("openrouter_slug")):
            raise SystemExit(f"{self.name} runs the run's agent again: it ran on OpenRouter as "
                             f"{agent.get('openrouter_slug')!r}, the OpenRouter registry now gives {now}")
        if not os.getenv("OPENROUTER_API_KEY"):
            raise SystemExit(f"{self.name} runs the run's agent again on OpenRouter: OPENROUTER_API_KEY is not set")

    def _server_model(self) -> str:
        """The model id of the agent's vLLM server (the oss agent serves
        ``openai/<llm_model>``: ``reasoner_component.run_servers``)."""
        llm_model = self._agent_section().get("llm_model", "")
        return f"openai/{llm_model}" if self._internal_agent() == "oss" else llm_model

    def next_rank(self) -> Optional[int]:
        """The copy of the agent's data-parallel vLLM server for the next
        scorer (round robin; None: one copy or the API)."""
        if self.agent_copies <= 1:
            return None
        with self._agent_count_lock:
            return next(self._agent_count) % self.agent_copies

    def build_agent(self, dp_rank: Optional[int] = None):
        """A new instance of the run's agent with the run's search tool,
        its requests sent to the copy *dp_rank* of a data-parallel vLLM
        server (None: the server picks)."""
        from pipeline.factories import build_agent
        agent, searcher = self._agent_section(), self._searcher_section()
        return build_agent(
            agent_model=self._internal_agent(), llm_model=agent["llm_model"],
            agent_model_cli=agent["model"], agent_backend=agent["backend"], dataset=self.ctx.dataset,
            max_iteration=agent["max_iteration"], seen_top_k=searcher["seen_top_k"], verbose=False,
            search_tool=self.search_tool, use_plan=agent.get("use_plan", False),
            max_output_tokens_total=agent["max_output_tokens_total"], temperature=agent["temperature"],
            max_extend_steps=agent.get("max_extend_steps", 5), max_retries=agent.get("max_retries", 3),
            hard_mode=agent.get("hard_mode", True), max_passage_tokens=agent["max_passage_tokens"],
            dp_rank=dp_rank,
        )

    def search(self, query: str, question: str, reasoning: Optional[str]) -> List[Dict[str, Any]]:
        """The documents the agent is shown for *query*: the run's search
        tool called as the agents call it, its first ``seen_top_k``."""
        docs = self.search_tool.execute(query, original_query=question, reasoning=reasoning or None)
        return list(docs[: self._searcher_section()["seen_top_k"]])

    @contextlib.contextmanager
    def serve(self) -> Iterator[None]:
        """The run's search tool (its retriever loaded once, shared by every
        thread) and, for a ``vllm`` run, the agent's server: the GPUs laid
        out as in the generate stage (``pipeline.resources.plan_gpus``) on
        those the uq model's server left (``UQContext.gpu_ids``), released
        at the end."""
        from pipeline.factories import build_rerankers, build_search_tool, setup_retriever_from_args
        from pipeline.resources import offload_retriever, plan_gpus, release_gpus
        from pipeline.run_plan import check_search_inputs
        from reasoner_component.vllm_server import VLLMServerManager

        agent, searcher = self._agent_section(), self._searcher_section()
        retriever_name = searcher["retriever_name"]
        check_search_inputs(self.ctx.dataset, self.ctx.split, self.ctx.corpus_path, self.ctx.index_dir, retriever_name)
        # The GPUs the stage's uq model server left (None: every visible one).
        args = SimpleNamespace(
            gpu_ids=self.ctx.gpu_ids, agent_model=self._internal_agent(), agent_model_cli=agent["model"],
            agent_backend=agent["backend"], llm_model=agent["llm_model"], agent_tp=None, agent_dp=None,
            retriever=retriever_name, index_dir=self.ctx.index_dir, corpus_path=self.ctx.corpus_path,
            top_k=searcher["top_k"], dataset=self.ctx.dataset, faiss_device="auto",
            post_retrieval_reranker=searcher["post_retrieval_reranker_name"],
            post_fusion_reranker=searcher["post_fusion_reranker_name"])
        manager = VLLMServerManager()
        # The gpt-oss prompt states the run's date on vLLM (run_config's agent section).
        gpus = plan_gpus(args, manager, agent.get("prompt_date"))
        self.agent_copies = gpus.agent_copies
        retriever = tool = None
        try:
            retriever = setup_retriever_from_args(args)
            post_retrieval, post_fusion = build_rerankers(searcher["post_retrieval_reranker_name"],
                                                          searcher["post_fusion_reranker_name"],
                                                          searcher["rerank_top_k"])
            tool = build_search_tool(retriever, post_retrieval_reranker=post_retrieval,
                                     post_fusion_reranker=post_fusion, rerank_top_k=searcher["rerank_top_k"],
                                     retrieval_input=searcher["retrieval_input"],
                                     post_fusion_reranker_input=searcher["post_fusion_reranker_input"])
            # Shared by every agent thread as in the generate stage: the
            # retriever is thread-safe (a dense one locks its encoder and
            # searches its index in batches; the others search one at a time).
            self.search_tool = tool
            yield
        finally:
            self.search_tool = None
            offload_retriever(retriever)
            del tool, retriever
            release_gpus(manager, gpus.gpu_ids, gpus.visible_before)
            manager.shutdown()
            self.agent_copies = 0

    def settings(self) -> Dict[str, Any]:
        """The baseline settings, N, the seed, the equivalence prompt's
        hash, and the run's agent and searcher the samples are drawn with
        (with the index searched, by its file name: its folder may move)."""
        from indexing_corpus_dataset.shared.layout import index_path
        agent, searcher = self._agent_section(), self._searcher_section()
        keys = ("model", "backend", "openrouter_slug", "llm_model", "temperature", "max_iteration",
                "max_passage_tokens", "max_output_tokens_total")
        return {**super().settings(), "n_samples": self.n_samples, "seed": SEED,
                "equivalence_prompt_hash": prompt_hash(EQUIVALENCE_PROMPT_DIR),
                "agent": {k: agent.get(k) for k in keys}, "searcher": dict(searcher),
                "index": index_path(searcher["retriever_name"], self.ctx.index_dir, self.ctx.corpus_path).name,
                "agent_openrouter_provider": self.ctx.run_config.get("openrouter_provider"),
                # A vllm run's samples come from this call's server: its
                # software and settings (a change runs the method again).
                "agent_environment": self._environment_now()}

    def _environment_now(self) -> Optional[Dict[str, Any]]:
        """The environment the samples of a ``vllm`` run are drawn in
        (``pipeline.run_config.run_environment``); None for an API run."""
        agent = self._agent_section()
        if agent.get("backend") != "vllm":
            return None
        from pipeline.run_config import run_environment
        return run_environment(agent["model"], agent["llm_model"], "vllm")

    @abstractmethod
    def plan_samples(self, given: SampleInput) -> Tuple[List[SamplePlan], Optional[str]]:
        """The query's samples and the fallback used (None: the method's own)."""

    def new_scorer(self) -> "ResamplingScorer":
        return ResamplingScorer(self)


class ResamplingScorer(UQScorer):
    """One query at a time: its samples planned, run in parallel (one agent
    each), then judged one by one against the agent's answer."""

    def __init__(self, method: ResamplingMethod) -> None:
        self.method = method
        self.llm = baseline_llm(method.call_llm())
        # Every sample of a query on one copy of a data-parallel server: they
        # start from the same saved turns, so they share its prefix cache.
        rank = method.next_rank()
        self.agents = [method.build_agent(rank) for _ in range(method.n_samples)]

    def score(self, saved: SavedQuery, docs_of: Optional[DocsOf],
              progress: Callable[[str], None]) -> UQOutput:
        method = self.method
        answer = committed_answer(saved.answer) if saved.answer else ""
        turns = saved_turns(saved, docs_of)
        given = SampleInput(saved=saved, turns=turns, answer=answer, rng=random.Random(f"{SEED}:{saved.qid}"),
                            llm=self.llm,
                            search=lambda q, reasoning: method.search(q, saved.question, reasoning))
        before = self.llm.token_meter.snapshot()
        progress("planning samples")
        final: Dict[str, Any] = {"confidence": None, "answer": answer, "n_samples": 0, "n_equivalent": 0,
                                 "fallback": None, "error": None}
        try:
            plans, fallback = method.plan_samples(given)
        except Exception as exc:
            # A helper prompt past the uq model's window (R2C's ``av`` reads
            # every document of the trajectory) is saved with its error.
            error = context_window_error(exc)
            if error is None:
                raise
            final["error"] = error
            return UQOutput(meta={"iterations": len(turns), "tokens": usage_since(self.llm, before)}, final=final)
        plans = plans[: len(self.agents)]
        final.update(n_samples=len(plans), fallback=fallback)
        if not plans:
            final["error"] = "no sample planned"
            return UQOutput(meta={"iterations": len(turns), "tokens": usage_since(self.llm, before)}, final=final)

        progress(f"{len(plans)} runs")
        with ThreadPoolExecutor(max_workers=len(plans)) as pool:
            runs = list(pool.map(lambda pair: self.agents[pair[0]].run_from_prefix(
                saved.question, pair[1].prefix, pair[1].answer_only), enumerate(plans)))

        # A run that ended without an answer had every agent call fail (the
        # agents answer in a forced call otherwise): not a disagreement, the
        # query is run again.
        failed = [f"sample {i}: no answer ({(run['token_usage'] or {}).get('num_calls', 0)} agent calls)"
                  for i, run in enumerate(runs) if is_missing(run["generation"])]
        if failed:
            return UQOutput(failed="; ".join(failed))

        steps: List[Dict[str, Any]] = []
        agent_tokens: Dict[str, int] = {}
        for i, (plan, run) in enumerate(zip(plans, runs)):
            progress(f"judging sample {i + 1}/{len(plans)}")
            sampled = committed_answer(run["generation"])
            verdict = judge_equivalence(self.llm, saved.question, answer, sampled)
            if verdict.equivalent is None:
                return UQOutput(failed=f"sample {i}: equivalence reply not read ({verdict.reply!r})")
            own = _sample_steps(run["trajectory"])
            _add_usage(agent_tokens, run["token_usage"])
            steps.append({
                "sample": i, "cut": plan.cut, "action": plan.action, "answer_only": plan.answer_only,
                "prefix_iterations": len(plan.prefix), "perturbation": plan.perturbation,
                "generation": run["generation"], "answer": sampled, "equivalent": verdict.equivalent,
                "verdict_by": verdict.by, "verdict_reply": verdict.reply, "num_iterations": run["num_iterations"],
                "searches": sum(1 for s in own if s.get("search_query")), "trajectory": own,
                "tokens": run["token_usage"],
            })
        n_equivalent = sum(1 for s in steps if s["equivalent"])
        final.update(confidence=n_equivalent / len(steps), n_equivalent=n_equivalent)
        uq_tokens = usage_since(self.llm, before)
        tokens: Dict[str, int] = {}
        _add_usage(tokens, uq_tokens)
        _add_usage(tokens, agent_tokens)
        meta = {"iterations": len(turns), "tokens": tokens, "agent_tokens": agent_tokens, "uq_tokens": uq_tokens}
        return UQOutput(meta=meta, steps=steps, final=final)
