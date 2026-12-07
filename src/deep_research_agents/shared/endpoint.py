"""Where an agent's chat requests go: the one place its two backends differ.

An agent with both backends (``utils.models.AGENT_SAMPLING``: oss, glm)
builds one request (prompt, tools, every sampling setting, ``max_tokens``)
and sends it through its :class:`AgentEndpoint`, which adds only what the
host needs:

    vllm   the local server (``reasoner_component.vllm_server``): the token
           logprobs (``logprobs``, ``top_logprobs``, the tokens as ids), the
           copy of a data-parallel server (header ``X-data-parallel-rank``,
           so a query's turns reuse that copy's prefix cache), the reasoning
           effort as vLLM reads it (``reasoning_effort``; without one,
           thinking on in the chat template)
    api    OpenRouter: the host pin (``provider``) and the reasoning request
           in OpenRouter's field (``reasoning``; without it OpenRouter returns
           no reasoning text)

Responses are read back the same way on both (:func:`read_reasoning`): the
reasoning is ``reasoning`` on both (vLLM also names it ``reasoning_content``).
"""

import math
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional

import numpy as np

BACKENDS = ("vllm", "api")

#: The header that sends a request to one copy of a data-parallel vLLM server.
DP_RANK_HEADER = "X-data-parallel-rank"


@dataclass(frozen=True)
class AgentEndpoint:
    """One agent's LLM host.

    Args:
        backend: ``vllm`` or ``api`` (``--agent-backend``).
        base_url: The OpenAI-compatible API.
        model: The model id the host serves.
        timeout: Seconds per request (the run's ``request_timeout``).
        api_key: The key (``EMPTY`` for a local server).
        provider: OpenRouter's host pin (``api`` only).
        top_logprobs: Logprobs of this many most likely tokens per generated
            token (``vllm`` only; 0: none).
        dp_rank: The copy of a data-parallel vLLM server that serves every
            request of this endpoint (None: the server picks).
        max_model_len: The model's context window (prompt and output
            tokens), the agent server's ``max_model_len`` in the registry,
            the same on both backends; None: not known (no cap per call).
        max_retries: Retries of the OpenAI client on a timeout, a lost
            connection, a rate limit or a server error, before the error
            reaches the agent.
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
    max_retries: int = 2

    def __post_init__(self) -> None:
        if self.backend not in BACKENDS:
            raise ValueError(f"backend {self.backend!r}: one of {', '.join(BACKENDS)}")
        if self.backend == "api" and (self.top_logprobs or self.dp_rank is not None):
            raise ValueError("logprobs and a data-parallel rank are for the vllm backend")

    def with_rank(self, dp_rank: Optional[int]) -> "AgentEndpoint":
        """This endpoint pinned to the server copy *dp_rank*."""
        return replace(self, dp_rank=dp_rank)

    def request_kwargs(self, reasoning_effort: Optional[str]) -> Dict[str, Any]:
        """The ``chat.completions.create`` arguments of this host, on top of
        the agent's request (*reasoning_effort*: the agent's, None: none)."""
        kwargs: Dict[str, Any] = {}
        body: Dict[str, Any] = {}
        if self.backend == "api":
            body["reasoning"] = {"effort": reasoning_effort} if reasoning_effort else {"enabled": True}
            if self.provider:
                body["provider"] = dict(self.provider)
        else:
            # Reasoning asked for as on OpenRouter: the effort when the agent
            # has one (gpt-oss), else thinking switched on in the chat template
            # (GLM's default too, sent so a template change cannot turn it off).
            if reasoning_effort:
                kwargs["reasoning_effort"] = reasoning_effort
            else:
                body["chat_template_kwargs"] = {"enable_thinking": True}
            if self.top_logprobs:
                kwargs["logprobs"] = True
                kwargs["top_logprobs"] = self.top_logprobs
                body["return_tokens_as_token_ids"] = True
            if self.dp_rank is not None:
                kwargs["extra_headers"] = {DP_RANK_HEADER: str(self.dp_rank)}
        if body:
            kwargs["extra_body"] = body
        return kwargs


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
    from utils.run_files.logprobs import MASKED_LOGPROB

    if value is None or (isinstance(value, float) and math.isnan(value)) or value <= MASKED_LOGPROB:
        return -math.inf
    return float(value)
