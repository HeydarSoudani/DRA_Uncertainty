"""Factories of the pipeline's components: retriever, rerankers, search tool,
agent (an uncertainty method builds its own models,
``uncertainty_quantification``).

Shared by the generate stage (its threads share one retriever and search
tool, each has its own agent) and the uq stage's sampling methods, so each
component is built in one place.
"""

import os
from typing import Optional, Tuple

from data_component.layout import DATASET_SPECS, query_max_length
from utils.models import (OPENROUTER_BASE_URL, agent_request_timeout, agent_sampling, agent_server_model,
                          agent_thinking, agent_tokens_per_call, effective_max_output_tokens, resolve_agent_backend)
from searcher_component.shared.config import RetrieverConfig, get_reranker_configs
from utils.documents import MAX_PASSAGE_TOKENS


# ===========================================================================
# Searcher: retriever, rerankers, search tool
# ===========================================================================

def setup_retriever_from_args(args):
    """Instantiate the local retriever from parsed CLI args."""
    from searcher_component.retriever import (
        BM25Retriever, RerankRetriever, DenseRetriever, SPLADERetriever,
    )

    config = RetrieverConfig(
        retriever_name=args.retriever,
        index_dir=args.index_dir,
        corpus_path=args.corpus_path,
        topk=args.top_k,
    )
    config.retrieval_query_max_length = query_max_length(args.dataset, args.retriever)
    # The dense index's vectors on the retriever's GPU (pipeline.resources.plan_generate).
    config.faiss_gpu = getattr(args, "faiss_gpu", False)
    # FAISS's CPU threads (pipeline.resources.faiss_threads; None: every core).
    config.faiss_threads = getattr(args, "faiss_threads", None)
    if args.retriever == "bm25":
        return BM25Retriever(config)
    elif args.retriever in ("spladepp", "spladev3"):
        return SPLADERetriever(config)
    elif args.retriever in ["rerank_l6", "rerank_l12"]:
        return RerankRetriever(config)
    else:
        return DenseRetriever(config)


def build_rerankers(post_retrieval_reranker: str, post_fusion_reranker: str, rerank_top_k: int) -> Tuple:
    """The post-retrieval and post-fusion rerankers of their CLI names
    (``"null"``: none, None)."""
    from searcher_component.rerankers import build_reranker_from_config

    configs = get_reranker_configs(rerank_top_k)
    post_retrieval = (build_reranker_from_config(post_retrieval_reranker, configs)
                      if post_retrieval_reranker != "null" else None)
    post_fusion = (build_reranker_from_config(post_fusion_reranker, configs)
                   if post_fusion_reranker != "null" else None)
    return post_retrieval, post_fusion


def build_search_tool(retriever, *, post_retrieval_reranker=None, post_fusion_reranker=None,
                      rerank_top_k: int, retrieval_input: str, post_fusion_reranker_input: str):
    """The agents' search tool over *retriever* (None without a retriever)."""
    if retriever is None:
        return None
    from searcher_component import RetrievalSearchTool

    return RetrievalSearchTool(
        retriever=retriever,
        post_retrieval_reranker=post_retrieval_reranker,
        post_fusion_reranker=post_fusion_reranker,
        rerank_top_k=rerank_top_k,
        retrieval_input=retrieval_input,
        post_fusion_reranker_input=post_fusion_reranker_input,
    )


# ===========================================================================
# Agent
# ===========================================================================

def agent_endpoint(cli_name: str, agent_backend: str, llm_model: str, *, request_timeout: float,
                   max_output_tokens: int, logprobs: bool = True):
    """The :class:`~deep_research_agents.shared.endpoint.AgentEndpoint` of
    an agent: OpenRouter with its host pin (``--agent-backend api``; needs
    ``OPENROUTER_API_KEY``), else the local vLLM server
    (``$<AGENT>_API_BASE``, e.g. ``$OSS_API_BASE``, or the registry's agent
    port) with the token logprobs (*logprobs* False: none asked for).
    Both get the context window of the agent's vLLM server spec (the same
    as its OpenRouter hosts') and the seconds per request of
    ``utils.models.agent_request_timeout`` (*request_timeout*, longer for
    an agent whose calls write many tokens; *max_output_tokens*: its output
    budget).
    Resolved on the user-facing CLI name: the registry distinguishes
    oss_20b / oss_120b, which both collapse to the internal agent name
    "oss"."""
    from deep_research_agents.shared.endpoint import AgentEndpoint
    from reasoner_component.vllm_server.registry import AGENT_API_BASE, server_spec
    from utils.models import AGENT_OPENROUTER_PROVIDER, AGENT_TOP_LOGPROBS, AGENT_MODEL_ALIAS

    agent = AGENT_MODEL_ALIAS.get(cli_name, cli_name)
    backend, slug = resolve_agent_backend(cli_name, agent_backend)
    model = agent_server_model(agent, llm_model)
    spec = server_spec(model)
    shared = {"timeout": agent_request_timeout(agent, request_timeout, max_output_tokens),
              "max_model_len": spec.max_model_len if spec is not None else None}
    if backend == "api":
        key = os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise SystemExit(f"Agent {cli_name!r} runs on OpenRouter ({slug}): OPENROUTER_API_KEY is not set")
        return AgentEndpoint(backend="api", base_url=OPENROUTER_BASE_URL, model=slug, api_key=key,
                             provider=AGENT_OPENROUTER_PROVIDER.get(agent), **shared)
    base_url = os.getenv(f"{agent.upper()}_API_BASE", AGENT_API_BASE)
    return AgentEndpoint(backend="vllm", base_url=base_url, model=model,
                         top_logprobs=AGENT_TOP_LOGPROBS if logprobs else 0, **shared)


def build_agent(
    agent_model: str,
    llm_model: str,
    retriever=None,
    *,
    agent_backend: str,
    agent_model_cli: Optional[str] = None,
    dataset: Optional[str] = None,
    max_iteration: int = 100,
    seen_top_k: int = 5,
    verbose: bool = False,
    search_tool=None,
    use_plan: bool = False,
    max_output_tokens_total: int,
    max_extend_steps: int = 5,
    hard_mode: bool = True,
    max_passage_tokens: int = MAX_PASSAGE_TOKENS,
    dp_rank: Optional[int] = None,
    request_timeout: float = 300,
    logprobs: bool = True,
    belief=None,
):
    """Instantiate an agent and attach its search tool.

    Shared by the generate stage's threads and the uq stage's sampling
    methods (``uncertainty_quantification.shared.resampling``) so the
    per-agent construction logic lives in one place.  *agent_backend* is the
    run's ``--agent-backend`` (``utils.models.resolve_agent_backend``).
    Every agent runs on its endpoint (:func:`agent_endpoint`): a
    ``ChatToolAgent`` (oss, glm) gets it as its ``endpoint``, any other one
    an ``EndpointGenerator`` on it as its ``llm_client`` (its calls without a
    ``max_tokens``: ``utils.models.agent_tokens_per_call``).  *dp_rank*: the copy of the
    agent's data-parallel vLLM server that serves every request of this
    agent (vLLM; None: the server picks).  *request_timeout*: seconds per
    request on its endpoint (the run's ``request_timeout``, default as in
    ``pipeline.cli``; longer for an agent with long calls).  *logprobs*: its vLLM requests ask for the token
    logprobs, saved per query (False: none asked for, no
    ``logprobs/{qid}.npz``).  *belief*: the live belief model of the
    uncertainty-aware agent (``belief_dra``:
    ``uncertainty_quantification.methods.belief_model.LiveBelief``, one per
    agent; None: its run without the belief block).

    The agent-specific keyword arguments are assembled into ``agent_kwargs``
    based on ``agent_model`` and forwarded to the agent constructor.
    """
    from deep_research_agents.agents import AGENT_MAP
    from deep_research_agents.agents import ChatToolAgent

    model_class = AGENT_MAP[agent_model]
    cli_name = agent_model_cli or agent_model
    # The capped value (utils.models.OUTPUT_TOKEN_CAPS); run_config.json records the same.
    max_output_tokens = effective_max_output_tokens(agent_model, max_output_tokens_total)
    agent_kwargs: dict = {}
    llm_client = None
    if use_plan and agent_model == "react":
        agent_kwargs["use_plan"] = True
    # The same requests on vLLM and OpenRouter, only the endpoint differs.
    endpoint = agent_endpoint(cli_name, agent_backend, llm_model, request_timeout=request_timeout,
                              max_output_tokens=max_output_tokens, logprobs=logprobs)
    endpoint = endpoint.with_rank(dp_rank) if endpoint.backend == "vllm" else endpoint
    if issubclass(model_class, ChatToolAgent):
        agent_kwargs["endpoint"] = endpoint
    else:
        from deep_research_agents.shared.endpoint import AgentLLM
        from deep_research_agents.shared.endpoint_generator import EndpointGenerator
        llm = AgentLLM(endpoint, agent_sampling(agent_model), thinking=agent_thinking(agent_model))
        llm_client = EndpointGenerator(llm, max_tokens=agent_tokens_per_call(agent_model, max_output_tokens))
    if agent_model in ("oss", "glm"):
        # The output tokens capped so the prompt and history fit the
        # 131072-token context (deep_research_agents.agents.base.chat_tool).
        agent_kwargs["max_output_tokens"] = max_output_tokens
    elif agent_model == "cpm_report":
        agent_kwargs["max_extend_steps"] = max_extend_steps
        agent_kwargs["hard_mode"] = hard_mode
    elif agent_model == "belief_dra":
        agent_kwargs["belief"] = belief
    # Report datasets get the report prompts (task from the dataset); a
    # report has no length limit.
    if agent_model in ("oss", "glm") and dataset is not None:
        agent_kwargs["task"] = DATASET_SPECS[dataset].task

    agent = model_class(
        llm_client=llm_client,
        retriever=retriever,
        max_iteration=max_iteration,
        seen_top_k=seen_top_k,
        verbose=verbose,
        **agent_kwargs,
    )
    # One document length for every agent (and the belief model):
    # ``max_passage_tokens``, the run's shared setting.
    agent.max_passage_tokens = max_passage_tokens

    # Inject search tool into agents that inherit from BasicAgent
    # (avoids modifying every subclass constructor).
    if search_tool is not None and hasattr(agent, "search_tool"):
        agent.search_tool = search_tool

    return agent
