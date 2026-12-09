"""The uq model's clients: one request, two backends.

Each method's backend (:func:`method_route`): its own
(``UQMethod.uq_backend``: ``api`` for a few calls per query, ``vllm`` for
many), the other one when the model has no such route (or, for a method
reading token logprobs, no OpenRouter host returning them), or every
method's with the inference config's hidden ``uq_backend`` override.

The uq model (``--uq-model``, ``utils.models.resolve_uq_model``) is either
``vllm/<weights>``, served on the job's GPUs by the uq stage
(``pipeline.uq_stage``: one server for every method of the stage, at
``$UQ_VLLM_API_BASE`` or its registered port), or ``openrouter/<slug>``,
pinned to hosts of the same precision.  Every method builds its client
here, so a request differs between the backends only in where it goes:

    vllm   the local server; the server adds no sampling default of its
           own (``--generation-config vllm``, the spec's)
    api    OpenRouter, the host pin (``provider``), and the local server's
           context window (:class:`ContextLimit`: a prompt past it fails as
           on vLLM, the output cap is lowered to what is left)

On both: the prompt, temperature and ``max_tokens`` are the caller's;
reasoning off in the chat template (``enable_thinking`` false; on
OpenRouter also its own ``reasoning.enabled`` false); no nucleus or top-k
filtering (:data:`SAMPLING`, sent explicitly, so a host's defaults from the
model's generation_config.json never apply).  The OpenRouter host pins: :func:`precision_pin` (the hosts of the
model's own precision, every method's calls) and :func:`logprob_pin` (the
host that returns token logprobs, P(True)'s calls); the local server
returns logprobs for every token.
"""

import json
import logging
import os
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

#: The sampling filters of every uq call on both backends: none (top_p 1,
#: top_k 0 = off on vLLM and OpenRouter), as the local server applies with
#: ``--generation-config vllm``.  Sent explicitly: an OpenRouter host may
#: otherwise apply the model's generation_config.json (Qwen3.6 and Qwen3.8:
#: top_p 0.95, top_k 20) to a call with a temperature above 0.
SAMPLING: Dict[str, Any] = {"top_p": 1.0, "top_k": 0}
#: The chat template switch of every uq call: the model's reasoning off.
CHAT_TEMPLATE_KWARGS: Dict[str, Any] = {"enable_thinking": False}

#: Seconds per request on the local server, for every uq call there (a
#: method's per-call API timeout does not apply: :func:`request_timeout`): a
#: 27B-FP8 server on one H100 with 64 requests at once decodes ~9 tokens/s
#: per request (measured 2026-12-07), so a reply at the belief update's
#: 12288-token cap takes ~22 min.  A timed-out request is not retried and
#: fails its query (the server would generate the same reply again).
LOCAL_REQUEST_TIMEOUT = 1800.0

#: Overrides the uq model's local server (another port or node): the uq
#: stage then starts none (``pipeline.uq_stage``).
UQ_API_BASE_ENV = "UQ_VLLM_API_BASE"

#: The ``vllm/`` uq models whose server on the registered port this process
#: found running and used (:func:`note_reused_server`).
_REUSED_SERVERS: Set[str] = set()


@dataclass(frozen=True)
class UQRoute:
    """Where a method's uq model runs (:func:`method_route`).

    Attributes:
        model:   Its full id (``vllm/...`` or ``openrouter/...``).
        label:   Its name in the run, ``{--uq-model}_{backend}``
                 (``utils.models.uq_model_label``: the run's folder).
        backend: ``vllm`` or ``api``.
        why:     Why not the method's own backend (None: it is, or the
                 override chose it).
    """
    model: str
    label: str
    backend: str
    why: Optional[str] = None


def method_route(cls, uq_model: Optional[str], override: str = "auto") -> Optional[UQRoute]:
    """The route of the method class *cls*'s LLM: the uq model *uq_model*
    (a ``--uq-model`` name) on *override* (``vllm`` or ``api``: every
    method's), or with ``auto`` on the method's own backend
    (``utils.models.choose_uq_backend``).  None for a method calling no
    LLM.  Stops (SystemExit) when the model has no such route."""
    from utils.models import choose_uq_backend, resolve_uq_model, uq_model_label

    if not cls.uses_llm:
        return None
    if not uq_model:
        raise SystemExit(f"{cls.name} needs an LLM: pass --uq-model")
    try:
        if override == "auto":
            backend, why = choose_uq_backend(uq_model, cls.uq_backend, logprobs=cls.reads_uq_logprobs)
        else:
            backend, why = override, None
        model = resolve_uq_model(uq_model, backend)
    except ValueError as exc:
        raise SystemExit(f"{cls.name} on --uq-model {uq_model}: {exc}")
    return UQRoute(model=model, label=uq_model_label(uq_model, backend), backend=backend, why=why)


def is_local(model: str) -> bool:
    """Whether *model* (a full uq model id) runs on the local vLLM server."""
    return str(model).startswith("vllm/")


def backend_of(model: str) -> str:
    """``vllm`` or ``api``: the backend of the full uq model id *model*."""
    return "vllm" if is_local(model) else "api"


def external_server() -> bool:
    """Whether the uq model's local server is ``$UQ_VLLM_API_BASE`` (one
    this process does not start)."""
    return bool(os.getenv(UQ_API_BASE_ENV))


def note_reused_server(model: str) -> None:
    """Record that the ``vllm/`` uq model *model*'s server was already
    running on its port (its settings are not the registry's for sure)."""
    _REUSED_SERVERS.add(model)


def local_api_base(model: str) -> str:
    """The local server of the ``vllm/`` uq model *model*:
    ``$UQ_VLLM_API_BASE``, else its registered port
    (``reasoner_component.vllm_server.SERVERS``)."""
    from reasoner_component.vllm_server import require_spec
    return (os.getenv(UQ_API_BASE_ENV) or require_spec(model).api_base).rstrip("/")


def server_record(model: str) -> Optional[Dict[str, Any]]:
    """What a ``vllm/`` uq model's answers depend on beyond the request: the
    vLLM version and its server's settings (a method's settings record it:
    another server runs the method again); for a server this process did
    not start, only that (``external``: ``$UQ_VLLM_API_BASE``; ``reused``:
    one already on the port), its settings unknown; None for an OpenRouter
    model."""
    if not is_local(model):
        return None
    if external_server():
        return {"external": True}
    if model in _REUSED_SERVERS:
        return {"reused": True}
    from reasoner_component.vllm_server import require_spec
    from reasoner_component.vllm_server.process import vllm_version
    spec = require_spec(model)
    return {"vllm": vllm_version(), "max_model_len": spec.max_model_len, "dtype": spec.dtype,
            "args": list(spec.extra_args)}


def precision_pin(model: str) -> Optional[Dict[str, Any]]:
    """The OpenRouter ``provider`` routing of *model* to hosts of its
    precision (``utils.models.BELIEF_OPENROUTER_PROVIDER``: every method's
    calls), None when it has none (a local model)."""
    from utils.models import BELIEF_OPENROUTER_PROVIDER
    pin = BELIEF_OPENROUTER_PROVIDER.get(model)
    return dict(pin) if pin else None


def logprob_pin(model: str) -> Optional[Dict[str, Any]]:
    """The OpenRouter ``provider`` routing of *model* to the host that
    returns token logprobs (``utils.models.LOGPROB_OPENROUTER_PROVIDER``:
    P(True)'s calls), None when it has none (a local model)."""
    from utils.models import LOGPROB_OPENROUTER_PROVIDER
    pin = LOGPROB_OPENROUTER_PROVIDER.get(model)
    return dict(pin) if pin else None


class ContextWindowExceeded(ValueError):
    """A prompt past the local server's context window, refused before an
    OpenRouter request (:class:`ContextLimit`); its message is vLLM's, so
    the callers handle it as the local server's error
    (``litellm_client.is_context_window_error``)."""


_TOKENIZER_LOAD = threading.Lock()


def _tokenizer(weights: str):
    """The tokenizer (with its chat template) of the local weights
    *weights*, as the uq model's vLLM server loads them: loaded once, by
    the first of the worker threads that asks for it (the others wait)."""
    with _TOKENIZER_LOAD:
        return _load_tokenizer(weights)


@lru_cache(maxsize=None)
def _load_tokenizer(weights: str):
    from transformers import AutoTokenizer

    from reasoner_component.vllm_server.process import served_weights
    from reasoner_component.vllm_server.registry import DOWNLOAD_DIR
    return AutoTokenizer.from_pretrained(served_weights(weights), cache_dir=DOWNLOAD_DIR)


class ContextLimit:
    """The local server's context window on the OpenRouter route of a uq
    model (:func:`context_limit`), applied as vLLM 0.34 applies it to a chat
    request: a prompt (the chat template's tokens, reasoning off, with the
    tools) longer than ``max_model_len`` fails; otherwise the output cap is
    at most what is left (``max_model_len`` - prompt).  So a query is scored
    or refused, and given the same output room, on both backends."""

    def __init__(self, local_model: str, max_model_len: int) -> None:
        self.weights = local_model.removeprefix("vllm/")
        self.max_model_len = max_model_len
        self._lock = threading.Lock()

    def prompt_tokens(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> int:
        """The prompt's tokens on the local server: the chat template with
        reasoning off and the generation prompt, tool call arguments parsed
        to dicts first (as vLLM does)."""
        tokenizer = _tokenizer(self.weights)
        with self._lock:  # one fast tokenizer shared by the worker threads
            ids = tokenizer.apply_chat_template(_template_messages(messages), tools=tools or None,
                                                add_generation_prompt=True, tokenize=True,
                                                **CHAT_TEMPLATE_KWARGS)
        if isinstance(ids, dict) or hasattr(ids, "keys"):
            ids = ids["input_ids"]
        return len(ids)

    def fit(self, messages: List[Dict[str, Any]], max_tokens: Optional[int],
            tools: Optional[List[Dict[str, Any]]] = None) -> int:
        """The output cap of a request of *messages* with *max_tokens*
        (None: all that is left); raises :class:`ContextWindowExceeded`
        when the prompt alone is past the window."""
        n = self.prompt_tokens(messages, tools)
        if n > self.max_model_len:
            raise ContextWindowExceeded(
                f"This model's maximum context length is {self.max_model_len} tokens. However, your prompt "
                f"contains {n} input tokens, which exceeds this limit even without any output tokens "
                f"(the local server's window, applied to the OpenRouter route)")
        left = self.max_model_len - n
        return left if max_tokens is None else min(max_tokens, left)


def _template_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """*messages* as vLLM gives them to the chat template: an assistant
    message's tool call arguments (a JSON string) parsed to a dict, an empty
    tool call list dropped."""
    out = []
    for message in messages:
        calls = message.get("tool_calls") if message.get("role") == "assistant" else None
        if calls is None:
            out.append(message)
            continue
        message = dict(message)
        if not calls:
            message.pop("tool_calls")
        else:
            parsed = []
            for call in calls:
                function = dict(call.get("function") or {})
                if isinstance(function.get("arguments"), str):
                    try:
                        function["arguments"] = json.loads(function["arguments"] or "{}")
                    except json.JSONDecodeError:
                        pass
                parsed.append({**call, "function": function})
            message["tool_calls"] = parsed
        out.append(message)
    return out


def context_limit(model: str) -> Optional[ContextLimit]:
    """The local server's context window for the OpenRouter uq model *model*
    (its ``vllm/`` route's ``max_model_len``, ``reasoner_component.
    vllm_server.registry``); None for a local model or one without a local
    route."""
    if is_local(model):
        return None
    from utils.models import uq_local_route
    local = uq_local_route(model)
    if local is None:
        return None
    from reasoner_component.vllm_server import require_spec
    return ContextLimit(local, require_spec(local).max_model_len)


def request_record(model: str) -> Dict[str, Any]:
    """What every uq call on *model* (a full id) sends besides the method's
    own parameters, for a method's settings: the sampling filters, the chat
    template switch and the context window (the local server's on both)."""
    limit = context_limit(model)
    if limit is None and is_local(model):
        from reasoner_component.vllm_server import require_spec
        window = require_spec(model).max_model_len
    else:
        window = limit.max_model_len if limit is not None else None
    return {**SAMPLING, "chat_template_kwargs": dict(CHAT_TEMPLATE_KWARGS), "context_window": window}


def uq_generator(model: str, *, provider: Optional[Dict[str, Any]] = None, **params: Any):
    """The generator of a uq method's calls on *model* (a full id), its
    reasoning off; *provider*: the OpenRouter host pin (ignored on the local
    server); *params*: the request defaults (e.g. ``temperature``), the same
    on both backends, with :data:`SAMPLING`.  On OpenRouter the local
    server's context window applies too (:func:`context_limit`).  On the
    local server a request that timed out is not asked again (only a
    dropped connection or a 5xx reply: ``VLLMGenerator(retry_timeouts=
    False)``): the server generates the same reply again at temperature 0,
    and the query fails without one either way.  Its timeout is
    :data:`LOCAL_REQUEST_TIMEOUT` there; a caller passes its per-call
    timeout through :func:`request_timeout`, which keeps it."""
    from reasoner_component import create_generator

    if is_local(model):
        generator = create_generator(model, backend="vllm", api_base=local_api_base(model), retry_timeouts=False,
                                     timeout=LOCAL_REQUEST_TIMEOUT, **SAMPLING, **params)
        return generator.disable_thinking()
    # top_k in the body: LiteLLM drops a parameter it does not map for a provider.
    generator = create_generator(model, backend="api", top_p=SAMPLING["top_p"], **params)
    generator.set_extra_body(top_k=SAMPLING["top_k"], chat_template_kwargs=dict(CHAT_TEMPLATE_KWARGS))
    if provider:
        generator.set_extra_body(provider=provider)
    limit = context_limit(model)
    if limit is not None:
        generator.set_context_limit(limit)
    return generator.disable_thinking()


def request_timeout(llm: Any, api_timeout: float) -> float:
    """The per-call ``request_timeout`` of a call on *llm* (a
    :func:`uq_generator`): *api_timeout* on OpenRouter, where a stalled host
    times out and is asked again; :data:`LOCAL_REQUEST_TIMEOUT` on the local
    server, where a timed-out request is not asked again (so a long reply
    there would fail on every rerun under the shorter API timeout)."""
    from reasoner_component.providers.vllm import VLLMGenerator
    return LOCAL_REQUEST_TIMEOUT if isinstance(llm, VLLMGenerator) else api_timeout


def model_request_timeout(model: str, api_timeout: float) -> float:
    """:func:`request_timeout` by the uq model's full id (a raw client)."""
    return LOCAL_REQUEST_TIMEOUT if is_local(model) else api_timeout


def openai_route(model: str, provider: Optional[Dict[str, Any]], timeout: float) -> Tuple[Any, str, Dict[str, Any]]:
    """``(client, model name, extra_body)`` of a raw chat completions call on
    *model* (P(True), which reads the reply's logprobs): an OpenAI client of
    the local server or of OpenRouter (*provider*: its host pin), the model
    as that host names it, and the ``extra_body`` that switches reasoning off
    there, with :data:`SAMPLING` (the caller applies :func:`context_limit`)."""
    from reasoner_component.providers.routing import get_openai_client

    if is_local(model):
        client = get_openai_client(local_api_base(model), "EMPTY", timeout=timeout)
        return client, model.removeprefix("vllm/"), {"chat_template_kwargs": dict(CHAT_TEMPLATE_KWARGS), **SAMPLING}
    from utils.models import OPENROUTER_BASE_URL
    client = get_openai_client(OPENROUTER_BASE_URL, os.environ["OPENROUTER_API_KEY"], timeout=timeout)
    # Reasoning off both ways: OpenRouter's switch and the chat template's.
    body: Dict[str, Any] = {"reasoning": {"enabled": False}, "chat_template_kwargs": dict(CHAT_TEMPLATE_KWARGS),
                            **SAMPLING}
    if provider:
        body["provider"] = provider
    return client, model.removeprefix("openrouter/"), body


def check_api_key(model: str, method: str) -> None:
    """Stop when *method* calls OpenRouter (*model* not local) without
    ``OPENROUTER_API_KEY``."""
    if not is_local(model) and not os.getenv("OPENROUTER_API_KEY"):
        raise SystemExit(f"{method} calls OpenRouter ({model}): OPENROUTER_API_KEY is not set "
                         "(or run the uq model on the job's GPUs: uq_backend: vllm in the inference config)")
