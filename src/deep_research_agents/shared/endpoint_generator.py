"""``EndpointGenerator``: the ``complete()`` interface on an agent's endpoint.

Every agent written against a generator (``self.generator.complete(...)``:
the tag agents, DR-Tulu, ReAct, Self-Ask, Search-o1, WebWeaver, Tongyi,
AgentCPM-Explore, AgentCPM-Report) gets one of these
(``pipeline.factories.build_agent``): its calls stay as they are, and each
goes out as the chat-loop agents send theirs
(:class:`~deep_research_agents.shared.endpoint.AgentLLM`: every sampling
setting, the host's fields, the logprobs on vLLM, the host pin on
OpenRouter).  The reply's text is read as ``VLLMGenerator`` reads it
(``reasoner_component.base.reply_text``).  ``complete_prompt``: a text
completion of a prompt the agent built itself (DR-Tulu: its original's
chat template applied once, the text continued in place).
"""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional

from reasoner_component.base import BaseGenerator, reply_text

from .endpoint import MAX_TRANSIENT_API_RETRIES, TRANSIENT_API_ERRORS, AgentLLM

logger = logging.getLogger(__name__)


class NoChoices(RuntimeError):
    """A response without a choice (an OpenRouter error body): sent again
    as a server-side failure."""


class EndpointGenerator(BaseGenerator):
    """One agent's ``complete()`` calls on its endpoint.

    Args:
        llm: The agent's calls (``self.llm`` of the agent, which reads their
            logprobs and hosts).
        max_tokens: ``max_tokens`` of a call that passes none
            (``utils.models.agent_tokens_per_call``).

    A call's own parameters (its ``temperature``, ``max_tokens``, ``stop``,
    ...) go on top of the agent's sampling settings.  ``call_kind``:
    ``turn`` (default), ``force`` (a forced final answer) or ``aux`` (a
    helper call, its logprobs not kept: ``endpoint.CALL_KINDS``).  ``continue_final``: the reply continues the last
    message, an assistant message, in place (``AgentEndpoint.chat_request``).
    Server-side failures (and a response without a choice) are sent again
    (``MAX_TRANSIENT_API_RETRIES``, a growing wait), then raise; any other
    error raises at once.  One agent per generator: not shared between
    threads.
    """

    def __init__(self, llm: AgentLLM, *, max_tokens: Optional[int]):
        self.llm = llm
        self.max_tokens = max_tokens

    @property
    def token_meter(self):
        """Cumulative token usage of every call."""
        return self.llm.token_meter

    def complete(self, messages: List[Dict[str, Any]], *, strip_think: bool = True,
                 return_reasoning_fallback: bool = False, call_kind: str = "turn",
                 continue_final: bool = False, **params: Any) -> str:
        cap = self._cap(params)
        if continue_final:
            params["continue_final"] = True
        choice = self._retry(lambda: self.llm.chat(messages, max_tokens=cap, kind=call_kind, **params))
        return reply_text(choice.message, strip_think=strip_think, return_reasoning_fallback=return_reasoning_fallback,
                          finish_reason=choice.finish_reason, model=self.llm.endpoint.model)

    def complete_prompt(self, prompt: str, *, call_kind: str = "turn", **params: Any) -> str:
        """The text that follows *prompt* (a text completion,
        ``AgentLLM.complete_text``): raw, as generated.  Parameters as
        :meth:`complete`'s."""
        cap = self._cap(params)
        choice = self._retry(lambda: self.llm.complete_text(prompt, max_tokens=cap, kind=call_kind, **params))
        if choice.finish_reason == "length":
            logger.warning("Completion hit the output-token limit (model=%s)", self.llm.endpoint.model)
        return choice.text or ""

    async def acomplete(self, messages: List[Dict[str, Any]], **kwargs: Any) -> str:
        """:meth:`complete` off the event loop (``BaseGenerator``'s
        interface; one call at a time per generator)."""
        return await asyncio.to_thread(self.complete, messages, **kwargs)

    def _cap(self, params: Dict[str, Any]) -> Optional[int]:
        """The call's ``max_tokens`` (or ``max_completion_tokens``), taken
        out of *params*; :attr:`max_tokens` when it passes none."""
        max_tokens = params.pop("max_tokens", None)
        max_completion_tokens = params.pop("max_completion_tokens", None)
        return next((v for v in (max_tokens, max_completion_tokens) if v is not None), self.max_tokens)

    @staticmethod
    def _retry(call: Any) -> Any:
        """The first choice of *call*'s response; a server-side failure or a
        response without a choice is sent again."""
        for retry in range(MAX_TRANSIENT_API_RETRIES + 1):
            try:
                response = call()
                if not response.choices:
                    raise NoChoices("response without a choice")
                return response.choices[0]
            except (*TRANSIENT_API_ERRORS, NoChoices) as e:
                if retry == MAX_TRANSIENT_API_RETRIES:
                    raise
                logger.warning("Server error, retry %d/%d: %s", retry + 1, MAX_TRANSIENT_API_RETRIES, e)
                time.sleep(2 ** (retry + 1))

    def cleanup(self) -> None:
        self.llm.close()
