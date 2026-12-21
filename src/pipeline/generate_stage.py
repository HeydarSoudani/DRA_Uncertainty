"""The generate stage: the agent on the plan's queries, each query's files
saved under the run directory, then every GPU of the run released.

The queries run in ``workers`` threads of this process (:func:`_run_threads`),
each taking the next query from one queue when it is free, so a slow query
holds up only its own thread.  Each thread has its own agent and LLM client;
all share the one search tool, its retriever loaded once on the stage's
retriever GPU (``pipeline.resources.plan_generate``) and thread-safe (the
dense index searched in batches: ``searcher_component.shared.batched_search``).
The threads mostly wait for the agent's LLM (a vLLM server or an API), which
serves their requests at once.  One worker runs the queries one after the
other (:func:`_run_sequential`); verbose, it prints the agent's trace.

Ctrl-C or SIGTERM stops the stage: no new query starts, the queries in
flight end, then the stage stops.  After Ctrl-C they are saved; a second
Ctrl-C stops the stage at once.  A query that ends once the run's vLLM
servers are stopping (SIGTERM stops them first: ``reasoner_component.
vllm_server``), or after the stage stopped waiting, is not saved: it may
have failed by the stop (the agents answer even when their LLM fails); it
runs again on resume.
"""

import contextlib
import io
import queue
from typing import Dict, List, Tuple

from utils.progress import WorkerBars
from utils.run_files import QUERY_OUTPUT_DIRS, setup_output_dirs

from .factories import build_agent, build_search_tool
from .resources import offload_reranker, offload_retriever, release_gpus
from .run_plan import RunPlan
from .workers import StopFlags, run_query, run_query_threads

#: Off a terminal, a line per busy thread when no query finished for this
#: long (``utils.progress.WorkerBars``).
QUIET_REPORT_SECONDS = 600


def run_generate_stage(plan: RunPlan, agent_model: str, llm_model: str, verbose: bool, workers: int,
                       kwargs: dict) -> None:
    """Run the agent on ``plan.queries`` in *workers* threads and save each
    query's files under ``plan.run_dir``, then release every GPU the run held.

    ``kwargs["generate_models"]`` holds the retriever and
    the rerankers (``retriever``, ``post_retrieval_reranker``,
    ``post_fusion_reranker``); the stage empties it when it frees them, so
    no caller keeps them alive (``--stage all``: the uq stage loads its own).
    *workers*: at most the queries (``pipeline.resources.plan_generate``)."""
    run_dir = plan.run_dir
    models = kwargs.get("generate_models") or {}

    # ==================== Build search tool ====================
    retriever = models.get("retriever")
    post_retrieval, post_fusion = models.get("post_retrieval_reranker"), models.get("post_fusion_reranker")
    search_tool = build_search_tool(
        retriever,
        post_retrieval_reranker=post_retrieval,
        post_fusion_reranker=post_fusion,
        rerank_top_k=kwargs["rerank_top_k"],
        retrieval_input=kwargs["retrieval_input"],
        post_fusion_reranker_input=kwargs["post_fusion_reranker_input"],
    )

    # ==================== Instantiate the agents ====================
    # One per thread: an agent keeps its query's state.  Built before the
    # threads start, so a setup error stops the stage at once.
    # A data-parallel agent server this run started: thread i's requests go
    # to its copy i mod copies, so a query's turns reuse that copy's prefix
    # cache (vLLM's own balancer sends each request to the least busy copy).
    copies = kwargs.get("agent_copies") or 0
    # The uncertainty-aware agent: one live belief model per agent, on one
    # shared belief source (None each: no belief block).
    beliefs = live_beliefs(plan, kwargs, workers)

    def new_agent(i: int):
        return build_agent(
            agent_model=agent_model,
            agent_model_cli=kwargs["agent_model_cli"],
            agent_backend=kwargs["agent_backend"],
            dataset=plan.dataset,
            llm_model=llm_model,
            retriever=retriever,
            max_iteration=kwargs["max_iteration"],
            seen_top_k=kwargs["seen_top_k"],
            verbose=verbose,
            search_tool=search_tool,
            use_plan=kwargs["use_plan"],
            max_output_tokens_total=kwargs["max_output_tokens_total"],
            max_extend_steps=kwargs["max_extend_steps"],
            hard_mode=kwargs["hard_mode"],
            max_passage_tokens=kwargs["max_passage_tokens"],
            dp_rank=i % copies if copies > 1 else None,
            request_timeout=kwargs["request_timeout"],
            belief=beliefs[i],
        )

    agents = [new_agent(0)]
    # The other agents' setup prints repeat the first's.
    with contextlib.redirect_stdout(io.StringIO()):
        agents += [new_agent(i) for i in range(1, workers)]

    setup_output_dirs(run_dir, QUERY_OUTPUT_DIRS)
    print(f"\nProcessing {len(plan.queries)} queries in {workers} thread(s), saving results to {run_dir}/...")

    # ==================== Loop: run + save per query ====================
    # Only the number of finished queries is kept: the evaluation reads the
    # results back from their files.
    query_items = list(plan.queries.items())
    try:
        if workers > 1:
            n_done = _run_threads(agents, query_items, plan, agent_model, llm_model, verbose, kwargs)
        else:
            n_done = _run_sequential(agents[0], query_items, plan, agent_model, llm_model, verbose, kwargs)
    finally:
        for agent in agents:
            agent.cleanup()
    print(f"\nCompleted {n_done}/{len(query_items)} queries")

    # ==================== Release the GPUs ====================
    # Break every reference chain to GPU-resident objects so gc can
    # collect them before the GPUs are reclaimed.  Reference chains that
    # keep the encoder and reranker models alive:
    #   1. agent.search_tool → retriever, rerankers
    #   2. agent.retriever → retriever.encoder
    #   3. kwargs["generate_models"] (shared with the caller) → retriever, rerankers
    # 1) Move the models off the GPU *before* dropping references.
    offload_retriever(retriever)
    offload_reranker(post_retrieval)
    offload_reranker(post_fusion)
    # 2) Drop all local references and empty the shared holder.
    del agents, search_tool, retriever, post_retrieval, post_fusion
    models.clear()
    # 3) Collect, return GPU memory to CUDA, stop the vLLM servers.
    release_gpus(kwargs.get("vllm_manager"), kwargs["stage_gpus"], kwargs.get("cuda_visible_devices_before"))
    # The belief model's server of the uncertainty-aware agent, started
    # beside the agent's (experiments/inference/dra_inference.py): stopped
    # here, so the uq stage of --stage all finds its GPUs and port free.
    if kwargs.get("belief_server") is not None:
        kwargs["belief_server"].close()


def live_beliefs(plan: RunPlan, kwargs: dict, n: int) -> list:
    """*n* live belief models of the uncertainty-aware agent
    (``uncertainty_quantification.methods.belief_model.LiveBelief``), one
    per agent thread (its own client and token meter), on one belief source
    (the beliefs each made from the question by the belief model and banked:
    ``pipeline.run_config.AGENT_BELIEF_SOURCE``); ``[None] * n`` without
    ``kwargs["agent_belief"]`` (another agent, or its run without the
    block)."""
    belief = kwargs.get("agent_belief")
    if not belief:
        return [None] * n
    from data_component.layout import DATASET_SPECS
    from uncertainty_quantification.methods.belief_model import (
        LiveBelief, belief_llm, build_belief_model, build_belief_source,
    )

    from .run_config import AGENT_BELIEF_SOURCE
    source = build_belief_source(plan.dataset, plan.split, belief_model=belief["model"],
                                 max_beliefs=kwargs["max_beliefs"], belief_source=AGENT_BELIEF_SOURCE,
                                 data_root=kwargs.get("data_path"))
    source.prepare()
    print(f"Belief model of the agent: {belief['model']} ({belief['backend']}), beliefs made from the question")

    def one() -> "LiveBelief":
        llm = belief_llm(belief["model"])
        return LiveBelief(build_belief_model(
            source, update_llm=llm, score_llm=llm, model=belief["model"],
            query_shape=DATASET_SPECS[plan.dataset].query_shape,
            max_passage_tokens=kwargs["max_passage_tokens"], qrels=plan.qrels,
            token_meter=getattr(llm, "token_meter", None),
        ))

    return [one() for _ in range(n)]


def _run_sequential(agent, query_items: List[Tuple[str, str]], plan: RunPlan, agent_model: str, llm_model: str,
                    verbose: bool, kwargs: dict) -> int:
    """The queries in this process, one after the other; returns the number
    finished.  Not verbose: the same bar as one parallel worker.  Verbose:
    the agent's trace, each query under a header line."""
    run_dir, answers = plan.run_dir, plan.answers
    max_iteration = kwargs["max_iteration"]
    n_done = 0
    # A query ending once the servers are stopping (SIGTERM) is not saved:
    # it may have failed by the stop (as in _run_threads).
    manager = kwargs.get("vllm_manager")
    keep = StopFlags(manager.stopping if manager is not None else None, kwargs.get("belief_stopping")).keep
    bars = None if verbose else WorkerBars(len(query_items), "Worker")
    for idx, (query_id, query_text) in enumerate(query_items, 1):
        status_cb = None
        if bars is None:
            answer_line = f"\n  Answer: {answers[query_id]}" if answers.get(query_id) else ""
            print(f"\n[{idx}/{len(query_items)}] Processing query: {query_id}\n  Query text: {query_text}{answer_line}")
        else:
            bars.status(0, f"{query_id}, starting")

            def status_cb(stage: str, iteration: int, _qid=query_id):
                bars.status(0, f"{_qid}, turn {iteration}/{max_iteration}, {stage}")
        result = run_query(
            agent, run_dir, query_id, query_text,
            agent_model=agent_model, llm_model=llm_model,
            answer=answers.get(query_id), temperature=kwargs["temperature"],
            status_callback=status_cb, keep=keep,
        )
        if result is None:
            if bars is None:
                print(f"  ✗ Skipping {query_id} (error during processing)")
            else:
                bars.done(0, query_id, "skipped (error during processing)", ok=False)
            continue
        n_done += 1
        if bars is None:
            print(f"  ✓ Saved: {query_id}")
        else:
            bars.done(0, query_id, f"turns {result.get('num_iterations', '?')}/{max_iteration}")
    if bars is not None:
        bars.close()
    return n_done


def _run_threads(agents: list, query_items: List[Tuple[str, str]], plan: RunPlan, agent_model: str,
                 llm_model: str, verbose: bool, kwargs: dict) -> int:
    """The queries in one thread per agent of *agents*, each taking the next
    query from one queue; returns the number finished.  One cumulative bar
    over all threads (verbose: one line per finished query, the agents'
    traces interleaved)."""
    run_dir, answers = plan.run_dir, plan.answers
    max_iteration = kwargs["max_iteration"]
    todo: "queue.SimpleQueue[Tuple[str, str]]" = queue.SimpleQueue()
    for item in query_items:
        todo.put(item)
    bars = WorkerBars(len(query_items), "Worker", len(agents), live=False if verbose else None,
                      quiet_report=QUIET_REPORT_SECONDS)
    finished: Dict[str, bool] = {}
    # A query ending after an interrupt's second one, or once the servers
    # are stopping, is not saved (it may have failed by the stop).
    manager = kwargs.get("vllm_manager")
    flags = StopFlags(manager.stopping if manager is not None else None, kwargs.get("belief_stopping"))

    def run_worker(worker: int) -> None:
        agent = agents[worker]
        while not flags.stop.is_set():
            try:
                query_id, query_text = todo.get_nowait()
            except queue.Empty:
                return
            bars.status(worker, f"{query_id}, starting")

            def status_cb(stage: str, iteration: int, _qid=query_id):
                bars.status(worker, f"{_qid}, turn {iteration}/{max_iteration}, {stage}")

            # run_query logs and swallows a query's error: None.
            result = run_query(
                agent, run_dir, query_id, query_text,
                agent_model=agent_model, llm_model=llm_model,
                answer=answers.get(query_id), temperature=kwargs["temperature"],
                status_callback=status_cb, keep=flags.keep,
            )
            finished[query_id] = result is not None
            bars.done(worker, query_id,
                      f"turns {result.get('num_iterations', '?')}/{max_iteration}" if result is not None
                      else "skipped (error during processing)", ok=result is not None)

    try:
        run_query_threads(len(agents), run_worker, todo, flags, name="generate")
    finally:
        bars.close()
    return sum(finished.values())

