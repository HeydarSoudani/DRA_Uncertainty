"""Where an agent's chat requests go: the one place its two backends differ.

Every agent (``utils.models.AGENT_SAMPLING``) builds one
request (prompt, tools, every sampling setting, ``max_tokens``) and sends it
through its :class:`AgentEndpoint`, which adds only what the host needs:

    vllm   the local server (``reasoner_component.vllm_server``): the token
           logprobs (``logprobs``, ``top_logprobs``, the tokens as ids), the
           copy of a data-parallel server (header ``X-data-parallel-rank``,
           so a query's turns reuse that copy's prefix cache), the reasoning
           effort as vLLM reads it (``reasoning_effort``), else the agent's
           thinking switch in the chat template (``enable_thinking``)
    api    OpenRouter: the host pin (``provider``) and the reasoning request
           in OpenRouter's field (``reasoning``; without it OpenRouter returns
           no reasoning text)

A sampling setting the OpenAI API does not name (``top_k``,
``repetition_penalty``, ``min_p``, ...) goes in the request body
(``extra_body``) on both hosts; OpenRouter takes them there too.  vLLM's own
request fields (:data:`VLLM_ONLY_FIELDS`, a reply continuing the last
message in place) are refused on OpenRouter, never dropped silently.

:class:`AgentLLM` sends one agent's requests and keeps what each call
returned besides its reply: the token usage, the logprobs (vLLM) and the
OpenRouter host.  The agents on the chat completions loop
(``ChatToolAgent``: oss, glm) call it directly; every other agent reaches
it through ``deep_research_agents.shared.endpoint_generator.
EndpointGenerator``, the ``complete()`` interface it was written against.

Responses are read back the same way on both (:func:`read_reasoning`): the
reasoning is ``reasoning`` on both (vLLM also names it ``reasoning_content``).
"""

import math
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional

import numpy as np
import openai

from reasoner_component.providers.vllm import OPENAI_CHAT_PARAMS
from utils.run_files.logprobs import MASKED_LOGPROB
from utils.token_meter import TokenMeter

BACKENDS = ("vllm", "api")

#: The header that sends a request to one copy of a data-parallel vLLM server.
DP_RANK_HEADER = "X-data-parallel-rank"

#: The request fields of the OpenAI completions API; any other setting of
#: a text completion goes in the request body (vLLM's ``top_k``, ...).
OPENAI_COMPLETION_PARAMS = frozenset({
    "temperature", "top_p", "max_tokens", "stop", "seed", "n", "presence_penalty", "frequency_penalty",
    "logit_bias", "logprobs", "echo", "best_of", "suffix", "user", "stream", "timeout",
})

#: Server-side failures (5xx, timeout, lost connection, rate limit): the
#: agents' callers send the same request again this many times (a new
#: sample), with a growing wait, then the error propagates.  The OpenAI
#: client does not retry (``AgentEndpoint.client``), so this is the only
#: retry layer.  The vLLM server
#: returned HTTP 500 for ~3% of gpt-oss turns, when the model wrote the tool
#: recipient twice and the Harmony parser rejected it (2026-12-05).
MAX_TRANSIENT_API_RETRIES = 3
TRANSIENT_API_ERRORS = (openai.InternalServerError, openai.APIConnectionError, openai.RateLimitError)

_CONTEXT_FULL_MARKERS = ("context length", "maximum model length", "context_length_exceeded", "context window")


def is_context_length_error(error: BaseException) -> bool:
    """True when *error* is a host's refusal of a request past the model's
    context window (HTTP 400 or 413 saying so; vLLM refuses only a prompt
    longer than the window, it shortens ``max_tokens`` to the room left)."""
    if not isinstance(error, openai.APIStatusError) or error.status_code not in (400, 413):
        return False
    text = str(error).lower()
    return any(marker in text for marker in _CONTEXT_FULL_MARKERS)


#: Sampling settings only vLLM takes: an agent that sends one runs on vLLM
#: only (OpenRouter would drop it, e.g. a stop string kept in the reply).
VLLM_ONLY_FIELDS = frozenset({"include_stop_str_in_output"})

#: Call kinds whose logprobs are kept (``AgentLLM.chat``): ``turn``, an
#: iteration of the agent's loop, and ``force``, a forced final answer.  An
#: ``aux`` call (a summary, a plan, a document digest) is not an agent step:
#: its usage is counted, its logprobs are not kept.
CALL_KINDS = ("turn", "force", "aux")


@dataclass(frozen=True)
class AgentEndpoint:
    """One agent's LLM host.

    Args:
        backend: ``vllm`` or ``api`` (``--agent-backend``).
        base_url: The OpenAI-compatible API.
        model: The model id the host serves.
        timeout: Seconds per request (``pipeline.factories.agent_endpoint``:
            the run's ``request_timeout``, longer for an agent whose calls
            write many tokens).
        api_key: The key (``EMPTY`` for a local server).
        provider: OpenRouter's host pin (``api`` only).
        top_logprobs: Logprobs of this many most likely tokens per generated
            token (``vllm`` only; 0: none).
        dp_rank: The copy of a data-parallel vLLM server that serves every
            request of this endpoint (None: the server picks).
        max_model_len: The model's context window (prompt and output
            tokens), the agent server's ``max_model_len`` in the registry,
            the same on both backends; None: not known (no cap per call).
    """
    backend: str
    base_url: str
    model: str
    timeout: float
    api_key: str = "EMPTY"
    provider: Optional[Dict[str, Any]] = None
    top_logprobs: int = 0
    dp_rank: Optional[int] = None
    max_model_len: Optional[int] = None

    def __post_init__(self) -> None:
        if self.backend not in BACKENDS:
            raise ValueError(f"backend {self.backend!r}: one of {', '.join(BACKENDS)}")
        if self.backend == "api" and (self.top_logprobs or self.dp_rank is not None):
            raise ValueError("logprobs and a data-parallel rank are for the vllm backend")

    def with_rank(self, dp_rank: Optional[int]) -> "AgentEndpoint":
        """This endpoint pinned to the server copy *dp_rank*."""
        return replace(self, dp_rank=dp_rank)

    def request_kwargs(self, reasoning_effort: Optional[str], thinking: Optional[bool] = None) -> Dict[str, Any]:
        """The ``chat.completions.create`` arguments of this host, on top of
        the agent's request.  *reasoning_effort*: the agent's (None: none);
        *thinking*: the agent's thinking switch when it has no effort
        (``utils.models.AGENT_THINKING``; None: nothing sent, the chat
        template's and the host's defaults)."""
        kwargs: Dict[str, Any] = {}
        body: Dict[str, Any] = {}
        if self.backend == "api":
            if reasoning_effort:
                body["reasoning"] = {"effort": reasoning_effort}
            elif thinking is not None:
                body["reasoning"] = {"enabled": thinking}
            if self.provider:
                body["provider"] = dict(self.provider)
        else:
            # Reasoning asked for as on OpenRouter: the effort when the agent
            # has one (gpt-oss), else the thinking switch of the chat template
            # (GLM: on, its default too, sent so a template change cannot turn
            # it off).
            if reasoning_effort:
                kwargs["reasoning_effort"] = reasoning_effort
            elif thinking is not None:
                body["chat_template_kwargs"] = {"enable_thinking": thinking}
            if self.top_logprobs:
                kwargs["logprobs"] = True
                kwargs["top_logprobs"] = self.top_logprobs
                body["return_tokens_as_token_ids"] = True
            if self.dp_rank is not None:
                kwargs["extra_headers"] = {DP_RANK_HEADER: str(self.dp_rank)}
        if body:
            kwargs["extra_body"] = body
        return kwargs

    def _split(self, request: Dict[str, Any], sampling: Dict[str, Any], named: frozenset,
               max_tokens: Optional[int]) -> Dict[str, Any]:
        """Add *max_tokens* (None: not sent) and every setting of *sampling*
        (None values left out) to *request*: the ones in *named* as request
        fields, the rest returned (the request body).  A vLLM-only setting
        on OpenRouter raises ValueError."""
        if max_tokens is not None:
            request["max_tokens"] = max_tokens
        body: Dict[str, Any] = {}
        for key, value in sampling.items():
            if value is None:
                continue
            if self.backend == "api" and key in VLLM_ONLY_FIELDS:
                raise ValueError(f"{key} is a vLLM setting: this agent runs on --agent-backend vllm only")
            (request if key in named else body)[key] = value
        return body

    def chat_request(self, messages: List[Any], *, max_tokens: Optional[int], sampling: Dict[str, Any],
                     reasoning_effort: Optional[str] = None, thinking: Optional[bool] = None,
                     tools: Optional[List[Dict[str, Any]]] = None,
                     continue_final: bool = False) -> Dict[str, Any]:
        """The ``chat.completions.create`` arguments of one request: the
        model, *messages*, *max_tokens* and *sampling* (:meth:`_split`),
        *tools* when given, and this host's fields (:meth:`request_kwargs`).
        *continue_final*: the reply continues the last message of
        *messages*, an assistant message, in place (vLLM's
        ``continue_final_message``; refused on OpenRouter, whose hosts
        differ in how they read a last assistant message)."""
        if continue_final and self.backend == "api":
            raise ValueError("a reply continuing the last message runs on --agent-backend vllm only")
        request: Dict[str, Any] = {"model": self.model, "messages": messages}
        body = self._split(request, sampling, OPENAI_CHAT_PARAMS, max_tokens)
        host = self.request_kwargs(reasoning_effort, thinking)
        body.update(host.pop("extra_body", {}))
        request.update(host)
        if continue_final:
            body["continue_final_message"] = True
            body["add_generation_prompt"] = False
        if body:
            request["extra_body"] = body
        if tools:
            request["tools"] = tools
        return request

    def text_request(self, prompt: str, *, max_tokens: Optional[int], sampling: Dict[str, Any]) -> Dict[str, Any]:
        """The ``completions.create`` arguments of one text completion: the
        model, *prompt* (a chat template already applied, for an agent that
        writes one text as its original does), *max_tokens* (None: not
        sent), every setting of *sampling* as :meth:`chat_request` sends
        them, and this host's fields: vLLM: the logprobs of the
        ``top_logprobs`` most likely tokens, as ids, and the data-parallel
        rank; OpenRouter: the host pin."""
        request: Dict[str, Any] = {"model": self.model, "prompt": prompt}
        body = self._split(request, sampling, OPENAI_COMPLETION_PARAMS, max_tokens)
        if self.backend == "api":
            if self.provider:
                body["provider"] = dict(self.provider)
        else:
            if self.top_logprobs:
                request["logprobs"] = self.top_logprobs
                body["return_tokens_as_token_ids"] = True
            if self.dp_rank is not None:
                request["extra_headers"] = {DP_RANK_HEADER: str(self.dp_rank)}
        if body:
            request["extra_body"] = body
        return request

    def client(self) -> openai.OpenAI:
        """A new OpenAI client of this host (its timeout; no retries of its
        own: :data:`MAX_TRANSIENT_API_RETRIES`)."""
        return openai.OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout,
                             max_retries=0)


class AgentLLM:
    """One agent's requests on its :class:`AgentEndpoint`, and what each
    call returned besides its reply.

    Args:
        endpoint: The host of every request.
        sampling: Every sampling setting of a request
            (``utils.models.AGENT_SAMPLING``); its ``reasoning_effort`` goes
            in the host's field.
        thinking: The thinking switch sent when there is no reasoning
            effort (``utils.models.AGENT_THINKING``; None: nothing sent).

    Kept per query (:meth:`reset` at its start): ``logprob_calls`` (one
    :class:`CallLogprobs` per call, vLLM), ``hosts`` (calls per OpenRouter
    host); ``iteration`` is the agent's current loop iteration (set by the
    agent's progress calls), the iteration of a call that names none.
    ``token_meter`` counts every call's usage.  One agent per thread: not
    shared between threads.
    """

    def __init__(self, endpoint: AgentEndpoint, sampling: Dict[str, Any], *, thinking: Optional[bool] = None):
        settings = dict(sampling)
        self.endpoint = endpoint
        self.reasoning_effort: Optional[str] = settings.pop("reasoning_effort", None)
        self.sampling = settings
        self.thinking = thinking
        self.token_meter = TokenMeter()
        self.logprob_calls: List[CallLogprobs] = []
        self.hosts: Counter = Counter()
        self.iteration: Optional[int] = None
        self._client: Optional[openai.OpenAI] = None

    def client(self) -> openai.OpenAI:
        """The OpenAI client of the endpoint, made on first use."""
        if self._client is None:
            self._client = self.endpoint.client()
        return self._client

    def reset(self) -> None:
        """Start a query: no logprobs, no hosts, no iteration."""
        self.logprob_calls = []
        self.hosts = Counter()
        self.iteration = None

    def _sampling(self, overrides: Dict[str, Any]) -> Dict[str, Any]:
        """The agent's sampling settings, *overrides* (a call's own, e.g.
        its temperature; None values ignored) on top."""
        return {**self.sampling, **{k: v for k, v in overrides.items() if v is not None}}

    def request(self, messages: List[Any], *, max_tokens: Optional[int],
                tools: Optional[List[Dict[str, Any]]] = None, continue_final: bool = False,
                **overrides: Any) -> Dict[str, Any]:
        """The arguments of one request (:meth:`AgentEndpoint.chat_request`):
        the sampling settings of :meth:`_sampling`."""
        return self.endpoint.chat_request(messages, max_tokens=max_tokens, sampling=self._sampling(overrides),
                                          reasoning_effort=self.reasoning_effort, thinking=self.thinking,
                                          tools=tools, continue_final=continue_final)

    def chat(self, messages: List[Any], *, max_tokens: Optional[int], tools: Optional[List[Dict[str, Any]]] = None,
             kind: str = "turn", iteration: Optional[int] = None, **overrides: Any) -> Any:
        """One chat completions request (:meth:`request`); the response.
        Its usage is counted, its logprobs (vLLM; *kind*: :data:`CALL_KINDS`,
        none kept for ``aux``; the iteration of a turn: *iteration*, else
        the current one; a forced answer has none) and its OpenRouter host
        kept.  Errors propagate."""
        response = self.client().chat.completions.create(
            **self.request(messages, max_tokens=max_tokens, tools=tools, **overrides))
        self._record(response, kind, iteration, call_logprobs)
        return response

    def complete_text(self, prompt: str, *, max_tokens: Optional[int], kind: str = "turn",
                      iteration: Optional[int] = None, **overrides: Any) -> Any:
        """One text completion of *prompt* (:meth:`AgentEndpoint.text_request`,
        the agent's sampling settings with *overrides* on top, as
        :meth:`request`); the response, kept as :meth:`chat` keeps one."""
        response = self.client().completions.create(
            **self.endpoint.text_request(prompt, max_tokens=max_tokens, sampling=self._sampling(overrides)))
        self._record(response, kind, iteration, text_call_logprobs)
        return response

    def _record(self, response: Any, kind: str, iteration: Optional[int], parse: Any) -> None:
        """Count *response*'s usage, keep its logprobs (read by *parse*) and
        its OpenRouter host."""
        if kind not in CALL_KINDS:
            raise ValueError(f"call kind {kind!r}: one of {', '.join(CALL_KINDS)}")
        self.token_meter.record_usage(getattr(response, "usage", None))
        if self.endpoint.top_logprobs and response.choices and kind != "aux":
            if kind != "turn":
                iteration = None
            elif iteration is None:
                iteration = self.iteration
            record = parse(response.choices[0], self.endpoint.top_logprobs, kind, iteration)
            if record is not None:
                self.logprob_calls.append(record)
        host = response_host(response)
        if host:
            self.hosts[host] += 1

    def extras(self) -> Dict[str, Any]:
        """The query's result keys: ``served_by`` (calls per OpenRouter
        host) and ``logprobs`` (vLLM), each when it has any."""
        extras: Dict[str, Any] = {}
        if self.hosts:
            extras["served_by"] = dict(self.hosts)
        if self.logprob_calls:
            extras["logprobs"] = list(self.logprob_calls)
        return extras

    def close(self) -> None:
        """Close the client's connection pool."""
        if self._client is not None:
            self._client.close()
            self._client = None


def read_reasoning(message: Any) -> Optional[str]:
    """The reasoning text of an assistant *message*: ``reasoning`` (vLLM,
    OpenRouter) or ``reasoning_content`` (older vLLM), else the text of
    OpenRouter's ``reasoning_details`` blocks; None without reasoning."""
    reasoning = getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None)
    if not reasoning:
        extra = getattr(message, "model_extra", None) or {}
        reasoning = extra.get("reasoning") or extra.get("reasoning_content")
    if reasoning:
        return reasoning
    details = reasoning_details(message)
    parts = [d.get("text") or d.get("summary") for d in details or []]
    parts = [p for p in parts if isinstance(p, str) and p]
    return "\n".join(parts) if parts else None


def reasoning_details(message: Any) -> Optional[List[Dict[str, Any]]]:
    """OpenRouter's ``reasoning_details`` blocks of *message* as dicts (sent
    back with the message, as OpenRouter asks); None without them."""
    details = getattr(message, "reasoning_details", None)
    if details is None:
        details = (getattr(message, "model_extra", None) or {}).get("reasoning_details")
    if not details:
        return None
    return [d if isinstance(d, dict) else d.model_dump() if hasattr(d, "model_dump") else dict(d) for d in details]


def response_host(response: Any) -> Optional[str]:
    """The OpenRouter host that served *response* (its ``provider`` field);
    None when the response has none (a vLLM server)."""
    host = getattr(response, "provider", None)
    if host is None:
        host = (getattr(response, "model_extra", None) or {}).get("provider")
    return str(host) if host else None


@dataclass
class CallLogprobs:
    """The logprobs of one call's generated tokens (reasoning, text and tool
    calls, in the order generated).

    ``token_ids``: (n,) int32; ``logprobs``: (n,) float32, of the generated
    token; ``top_logprobs``: (n, k) float16, the k most likely tokens'
    (padded with -inf); ``kind``: ``turn`` (an iteration of the loop) or
    ``force`` (a forced final answer); ``iteration``: the loop iteration of
    a turn (None for every forced answer)."""
    token_ids: np.ndarray
    logprobs: np.ndarray
    top_logprobs: np.ndarray
    kind: str
    iteration: Optional[int]


def call_logprobs(choice: Any, top_k: int, kind: str, iteration: Optional[int]) -> Optional[CallLogprobs]:
    """The logprobs of *choice* (a chat completion choice of a request with
    ``logprobs``, tokens as ids); None when it carries none."""
    content = getattr(getattr(choice, "logprobs", None), "content", None)
    if not content:
        return None
    n = len(content)
    ids = np.empty(n, dtype=np.int32)
    chosen = np.empty(n, dtype=np.float32)
    top = np.full((n, top_k), -np.inf, dtype=np.float16)
    for i, item in enumerate(content):
        ids[i] = _token_id(item.token)
        chosen[i] = _finite(item.logprob)
        for j, alt in enumerate((item.top_logprobs or [])[:top_k]):
            top[i, j] = _finite(alt.logprob)
    return CallLogprobs(token_ids=ids, logprobs=chosen, top_logprobs=top, kind=kind, iteration=iteration)


def text_call_logprobs(choice: Any, top_k: int, kind: str, iteration: Optional[int]) -> Optional[CallLogprobs]:
    """The logprobs of *choice* (a text completion choice of a request with
    ``logprobs``, tokens as ids), as :func:`call_logprobs`; None when it
    carries none."""
    logprobs = getattr(choice, "logprobs", None)
    tokens = getattr(logprobs, "tokens", None)
    if not tokens:
        return None
    chosen_logprobs = getattr(logprobs, "token_logprobs", None) or []
    alternatives = getattr(logprobs, "top_logprobs", None) or []
    n = len(tokens)
    ids = np.empty(n, dtype=np.int32)
    chosen = np.empty(n, dtype=np.float32)
    top = np.full((n, top_k), -np.inf, dtype=np.float16)
    for i, token in enumerate(tokens):
        ids[i] = _token_id(token)
        chosen[i] = _finite(chosen_logprobs[i] if i < len(chosen_logprobs) else None)
        alts = alternatives[i] if i < len(alternatives) else None
        for j, value in enumerate(sorted((_finite(v) for v in (alts or {}).values()), reverse=True)[:top_k]):
            top[i, j] = value
    return CallLogprobs(token_ids=ids, logprobs=chosen, top_logprobs=top, kind=kind, iteration=iteration)


def _token_id(token: str) -> int:
    """The id of a vLLM token written as ``token_id:<id>``
    (``return_tokens_as_token_ids``); -1 when it is not."""
    if isinstance(token, str) and token.startswith("token_id:"):
        try:
            return int(token[len("token_id:"):])
        except ValueError:
            return -1
    return -1


def _finite(value: Optional[float]) -> float:
    """*value*, -inf for a missing or NaN one and for vLLM's stand-in of a
    masked token (``utils.run_files.logprobs.MASKED_LOGPROB``)."""
    if value is None or (isinstance(value, float) and math.isnan(value)) or value <= MASKED_LOGPROB:
        return -math.inf
    return float(value)
