"""The LLM calls of the training dataset build and of the gold beliefs:
a client that answers with a JSON object (``JsonWriter``: the fact LLM,
``training_datasets/gold_passages/facts.py``; the gold belief writer,
``uncertainty_quantification/methods/belief_model/init/fact_gold.py``), the cap on replies
without a usable answer, the request timeout, the API key check and the
local vLLM server of a ``vllm/`` fact LLM (``local_server``).

The judge of the gold passages (``training_datasets/gold_passages/judge.py``) answers with a
label, not a JSON object; it shares ``MAX_REPLY_FAILURES``,
``REQUEST_TIMEOUT`` and ``require_api_key``.
"""

import os
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Tuple

from utils.json_parse import parse_json_object

# Replies without a usable answer (not a JSON object, no label; one per run)
# after which a call's failure is final: the writers and the judge answer at
# temperature 0, the next run would get the same.
MAX_REPLY_FAILURES = 2
# Seconds a call may take before it fails (an API error: retried by the
# client, else asked again next run); the API default (100 minutes) lets one
# stalled call hold a whole stage.  On OpenRouter only: a call on the local
# vLLM server has the uq calls' timeout (``uq_llm.request_timeout``).
REQUEST_TIMEOUT = 60.0


class ReplyError(ValueError):
    """A reply that is not a JSON object: counted against
    ``MAX_REPLY_FAILURES``, unlike an API error."""


class JsonWriter:
    """An LLM whose reply is a JSON object (native reasoning off)."""

    def __init__(self, model: str, max_tokens: int, llm: Any = None) -> None:
        """*model*: a full uq model id (``vllm/...`` on the local server,
        ``openrouter/...``).  *llm*: a client with ``complete(messages,
        **kwargs) -> str`` for *model* (None: the uq backbone's client of
        *model*, ``uncertainty_quantification.shared.uq_llm.uq_generator``:
        reasoning off, its sampling filters, on OpenRouter the hosts of its
        precision pin ``utils.models.BELIEF_OPENROUTER_PROVIDER``, e.g. fp8
        for qwen3.8-27b; the fact LLM thus runs as the uq methods' calls).
        The timeout of a call: :data:`REQUEST_TIMEOUT` on OpenRouter, the uq
        calls' on the local server (``uq_llm.request_timeout``)."""
        from uncertainty_quantification.shared.uq_llm import precision_pin, request_timeout, uq_generator

        self.model = model
        if llm is None:
            llm = uq_generator(model, provider=precision_pin(model))
        self._llm = llm
        self._max_tokens = max_tokens
        self._timeout = request_timeout(llm, REQUEST_TIMEOUT)

    @property
    def token_meter(self):
        """The client's token usage (None when it keeps none)."""
        return getattr(self._llm, "token_meter", None)

    def chat(self, messages: List[Dict[str, str]]) -> Tuple[Optional[Dict[str, Any]], str]:
        """``(object, raw)`` of the reply to the chat *messages* (a
        conversation: a retry carries the earlier replies); object None
        when the reply is no JSON object.  An API error raises."""
        raw = self._llm.complete(messages, max_tokens=self._max_tokens, temperature=0.0, timeout=self._timeout) or ""
        data = parse_json_object(raw)
        return (data if isinstance(data, dict) else None), raw

    def ask(self, system: str, user: str) -> Dict[str, Any]:
        """The reply as a JSON object; a reply that is none raises
        ``ReplyError``."""
        data, raw = self.chat([{"role": "system", "content": system}, {"role": "user", "content": user}])
        if data is None:
            raise ReplyError(f"reply is not a JSON object: {raw[:200]!r}")
        return data


def require_api_key(model: str, what: str, flag: str) -> None:
    """Refuse to go on without the API key of *model* (an OpenRouter
    model) when *what* needs its calls; *flag* names the setting that
    chooses another model."""
    if model.startswith("openrouter/") and not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit(f"{what} need {model}: set OPENROUTER_API_KEY (.env) or pass another {flag}")


@contextmanager
def local_server(model: str, what: str, flag: str) -> Iterator[int]:
    """The local vLLM server of the uq model *model* (a full id) for the
    ``with`` block when it is a ``vllm/`` model, on every GPU of the job
    (``pipeline.resources.uq_model_server``, stopped at the end), yielding
    its copies; none for an OpenRouter model (yields 0) or a server at
    ``$UQ_VLLM_API_BASE`` (yields 1, none started).  *what* needs its calls;
    *flag* chooses the API instead (the stop message of a job without a
    GPU)."""
    from pipeline.resources import uq_model_server
    from reasoner_component.vllm_server.process import visible_gpus
    from uncertainty_quantification.shared.uq_llm import external_server, is_local

    if is_local(model) and not external_server() and not visible_gpus():
        raise SystemExit(f"{what} need {model} on the job's GPUs: none is visible (run in a GPU job, "
                         f"or pass {flag} api)")
    with uq_model_server(model, "[facts]") as plan:
        yield plan.dp if plan is not None else 0
