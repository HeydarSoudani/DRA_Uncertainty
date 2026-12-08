"""Picking and building a generator.

``create_generator``         a model name → the right ``BaseGenerator``
``disable_native_thinking``  switch a generator's own reasoning off
``run_servers``              the vLLM servers a pipeline run needs

Two backends, each behind ``BaseGenerator``:
  * ``api``   → ``APIGenerator``   hosted: Claude / OpenAI / OpenRouter  (providers/api.py)
  * ``vllm``  → ``VLLMGenerator``  a self-hosted vLLM server             (providers/vllm.py)

``$<AGENT>_API_BASE`` (``OSS_API_BASE``, ``GLM_API_BASE``, ...:
:func:`agent_api_base_env`) points an agent at a server of your own (another
port or node) instead of its registered one; no server is then started for
it.
"""

import os
from typing import List, Optional

from utils.models import agent_server_model, resolve_agent_backend

from .base import BaseGenerator
from .vllm_server.registry import ServerSpec, server_spec

# CLI reranker name → the name (model, or LoRA alias) of the vLLM server it
# calls (searcher_component.shared.config); a server is started for each.
# The other rerankers run in this process (rankllama, monot5) or on an API
# (batched_reranker).
RERANKER_SERVER_MODELS = {
    "rank1": "jhu-clsp/rank1-7b",
    "qwen3_reranker": "Qwen/Qwen3-Reranker-4B",
    "listwise": "castorini/rank_zephyr_7b_v1_full",
    "rank_r1": "rank-r1",
}


# ── Building a generator ────────────────────────────────────────────────────

def create_generator(model_name: str, backend: Optional[str] = None, **kwargs) -> BaseGenerator:
    """The generator for *model_name*.

    Args:
        model_name: ``vllm/<model>`` → vllm; anything else (``openrouter/...``,
            a known API slug) → api.
        backend: ``"api"`` / ``"vllm"``, overriding the inference.
        **kwargs: Passed to the generator's constructor.
    """
    backend = (backend or ("vllm" if model_name.startswith("vllm/") else "api")).lower()

    if backend == "api":
        from .providers.api import APIGenerator

        return APIGenerator(model_name, **kwargs)

    if backend == "vllm":
        from .providers.vllm import VLLMGenerator

        return VLLMGenerator(model_name, **kwargs)

    raise ValueError(f"Unknown backend '{backend}' for model '{model_name}'.")


def disable_native_thinking(generator):
    """Switch *generator*'s own reasoning off for every call; returns it.

    For models that must answer in plain text within a token budget (belief
    extraction, belief updater, the agent, the judge): with
    reasoning on, a thinking model can spend the whole budget before writing
    the answer.  Takes any generator or a ``LiteLLMClient``.
    """
    return generator.disable_thinking()


# ── Agent servers (CLI args) ─────────────────────────────────────────────────

def agent_api_base_env(agent_model: str) -> str:
    """The variable that points the agent *agent_model* (internal name) at a
    server of your own: ``<AGENT>_API_BASE`` (read by
    ``pipeline.factories.agent_endpoint``)."""
    return f"{agent_model.upper()}_API_BASE"


def agent_server_spec(args) -> Optional[ServerSpec]:
    """The registry spec of the agent's vLLM server; None when the agent
    runs on OpenRouter (``--agent-backend api``) or no local server serves
    its LLM."""
    if resolve_agent_backend(getattr(args, "agent_model_cli", args.agent_model), args.agent_backend)[0] == "api":
        return None
    return server_spec(agent_server_model(args.agent_model, args.llm_model))


def external_agent_api_base(args) -> Optional[str]:
    """The agent's server of your own (:func:`agent_api_base_env`) when its
    LLM has a vLLM server (:func:`agent_server_spec`); None: unset, or no
    such server."""
    if agent_server_spec(args) is None:
        return None
    return os.getenv(agent_api_base_env(args.agent_model)) or None


def run_servers(args) -> List[ServerSpec]:
    """The vLLM servers the run of *args* needs: its agent's (unless the agent
    runs on OpenRouter, ``--agent-backend``, or ``$<AGENT>_API_BASE``
    points it at a server of your own) and its vLLM
    rerankers'."""
    specs: List[ServerSpec] = []
    cli_name = getattr(args, "agent_model_cli", args.agent_model)
    agent_spec = agent_server_spec(args)
    external = external_agent_api_base(args)
    if resolve_agent_backend(cli_name, args.agent_backend)[0] == "api":
        print(f"[vLLM] '{cli_name}' routed to OpenRouter: no vLLM server needed.")
    elif external:
        print(f"[vLLM] {agent_api_base_env(args.agent_model)} is set: the agent uses the server at {external}, "
              f"none is started for it.")
    elif agent_spec is not None:
        specs.append(agent_spec)

    # Each reranker server has a port of its own (registry): two rerankers run together.
    for flag in ("post_retrieval_reranker", "post_fusion_reranker"):
        model = RERANKER_SERVER_MODELS.get(getattr(args, flag, "null"))
        spec = server_spec(model) if model else None
        if spec is not None and spec not in specs:
            specs.append(spec)
    return specs
