"""The uq model's clients: one request, two backends (``--uq-backend``).

The uq model (``--uq-model``, ``utils.models.resolve_uq_model``) is either
``vllm/<weights>``, served on the job's GPUs by the uq stage
(``pipeline.uq_stage``: one server for every method of the stage, at
``$UQ_VLLM_API_BASE`` or its registered port), or ``openrouter/<slug>``,
pinned to hosts of the same precision.  Every method builds its client
here, so a request differs between the backends only in where it goes:

    vllm   the local server; reasoning off in the chat template
           (``enable_thinking`` false); the server adds no sampling default
           of its own (``--generation-config vllm``, the spec's)
    api    OpenRouter, the host pin (``provider``); reasoning off in
           OpenRouter's field (``reasoning.enabled`` false)

The prompt, temperature and ``max_tokens`` are the caller's, the same on
both.  Token logprobs (P(True)): the local server returns them for every
token; on OpenRouter only the logprob host pinned
(``utils.models.LOGPROB_OPENROUTER_PROVIDER``) does.
"""

import os
from typing import Any, Dict, Optional, Tuple

#: Overrides the uq model's local server (another port or node).
UQ_API_BASE_ENV = "UQ_VLLM_API_BASE"


def is_local(model: str) -> bool:
    """Whether *model* (a full uq model id) runs on the local vLLM server."""
    return str(model).startswith("vllm/")


def backend_of(model: str) -> str:
    """``vllm`` or ``api``: the backend of the full uq model id *model*."""
    return "vllm" if is_local(model) else "api"


def local_api_base(model: str) -> str:
    """The local server of the ``vllm/`` uq model *model*:
    ``$UQ_VLLM_API_BASE``, else its registered port
    (``reasoner_component.vllm_server.SERVERS``)."""
    from reasoner_component.vllm_server import require_spec
    return (os.getenv(UQ_API_BASE_ENV) or require_spec(model).api_base).rstrip("/")


def server_record(model: str) -> Optional[Dict[str, Any]]:
    """What a ``vllm/`` uq model's answers depend on beyond the request: the
    vLLM version and its server's settings (a method's settings record it:
    another server runs the method again); None for an OpenRouter model."""
    if not is_local(model):
        return None
    from reasoner_component.vllm_server import require_spec
    from reasoner_component.vllm_server.process import vllm_version
    spec = require_spec(model)
    return {"vllm": vllm_version(), "max_model_len": spec.max_model_len, "dtype": spec.dtype,
            "args": list(spec.extra_args)}


def uq_generator(model: str, *, provider: Optional[Dict[str, Any]] = None, **params: Any):
    """The generator of a uq method's calls on *model* (a full id), its
    reasoning off; *provider*: the OpenRouter host pin (ignored on the local
    server); *params*: the request defaults (e.g. ``temperature``), the same
    on both backends."""
    from reasoner_component import create_generator

    if is_local(model):
        generator = create_generator(model, backend="vllm", api_base=local_api_base(model), **params)
    else:
        generator = create_generator(model, backend="api", **params)
        if provider:
            generator.set_extra_body(provider=provider)
    return generator.disable_thinking()


def openai_route(model: str, provider: Optional[Dict[str, Any]], timeout: float) -> Tuple[Any, str, Dict[str, Any]]:
    """``(client, model name, extra_body)`` of a raw chat completions call on
    *model* (P(True), which reads the reply's logprobs): an OpenAI client of
    the local server or of OpenRouter (*provider*: its host pin), the model
    as that host names it, and the ``extra_body`` that switches reasoning off
    there."""
    from reasoner_component.providers.routing import get_openai_client

    if is_local(model):
        client = get_openai_client(local_api_base(model), "EMPTY", timeout=timeout)
        return client, model.removeprefix("vllm/"), {"chat_template_kwargs": {"enable_thinking": False}}
    from utils.models import OPENROUTER_BASE_URL
    client = get_openai_client(OPENROUTER_BASE_URL, os.environ["OPENROUTER_API_KEY"], timeout=timeout)
    # Reasoning off both ways: OpenRouter's switch and the chat template's.
    body: Dict[str, Any] = {"reasoning": {"enabled": False}, "chat_template_kwargs": {"enable_thinking": False}}
    if provider:
        body["provider"] = provider
    return client, model.removeprefix("openrouter/"), body


def check_api_key(model: str, method: str) -> None:
    """Stop when *method* calls OpenRouter (*model* not local) without
    ``OPENROUTER_API_KEY``."""
    if not is_local(model) and not os.getenv("OPENROUTER_API_KEY"):
        raise SystemExit(f"{method} calls OpenRouter ({model}): OPENROUTER_API_KEY is not set "
                         "(or run the uq model on the job's GPUs: --uq-backend vllm)")
