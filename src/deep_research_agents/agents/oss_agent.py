"""GPT-OSS agent: port of the AgentIR OSS client
(AgentIR/evaluation/search_agent/oss_client.py, run_conversation_with_tools).

LLM calls  : chat completions with tool calls (``ChatToolAgent``), on the
             local vLLM server or OpenRouter (the same request on both; the
             Responses API, used before 2026-12-05, returns no logprobs on vLLM)
Retrieval  : the run's shared search tool
"""

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .chat_tool_agent import ChatToolAgent
from deep_research_agents.prompts.oss.user import QUERY_TEMPLATE, REPORT_QUERY_TEMPLATE
from deep_research_agents.shared.endpoint import AgentEndpoint
from utils.models import AGENT_SAMPLING

logger = logging.getLogger(__name__)

_PROMPT_DIR = Path(__file__).parent.parent / "prompts" / "oss"
OSS_SYSTEM_PROMPT = (_PROMPT_DIR / "system.txt").read_text()

# Harmony format text that leaks into a tool call's name or arguments: the
# vLLM server parsed gpt-oss's call header wrongly when the model wrote the
# recipient twice, giving names like "search<|channel|>commentary",
# "searchcommentary" or "functions.search json" and arguments like
# 'json<|message|>{"query": ...}<|call|>' (2026-12-05: 5 calls in 2 queries;
# the "Tool ... not found" reply then sent the model writing Harmony tokens in
# its reasoning until the loop stopped without an answer, 3 of 64 queries).
_HARMONY_CHANNELS = ("commentary", "analysis", "final")


def clean_tool_name(name: str, known: Sequence[str]) -> str:
    """*name* with leaked Harmony text removed: a tool of *known* when that
    gives one, else the name before the first Harmony token (the model then
    gets the usual "Tool ... not found" reply, without the tokens)."""
    if name in known:
        return name
    cleaned = name.split("<|")[0].strip()
    cleaned = cleaned.split()[0] if cleaned.split() else ""
    cleaned = cleaned.removeprefix("functions.")
    for channel in _HARMONY_CHANNELS:
        if cleaned.endswith(channel) and cleaned[: -len(channel)] in known:
            cleaned = cleaned[: -len(channel)]
    return cleaned if cleaned in known else (name.split("<|")[0].strip() or name)


def clean_tool_arguments(arguments: str) -> str:
    """*arguments* as the JSON object they hold, leaked Harmony text before
    or after it removed; *arguments* as they are when they already parse or
    no JSON object is found."""
    try:
        json.loads(arguments)
        return arguments
    except (TypeError, ValueError):
        pass
    text = (arguments or "").rsplit("<|message|>", 1)[-1].split("<|")[0]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return arguments
    try:
        json.loads(text[start:end + 1])
    except ValueError:
        return arguments
    return text[start:end + 1]


#: A Harmony special token (``<|start|>``, ``<|channel|>``, ``<|call|>``,
#: ``<|reserved_200590|>``, ...).  vLLM 0.34 returns a reply it cannot parse
#: (a call header without ``<|message|>``, a call to the trained browser tool
#: "open" in the analysis channel) as its raw text, with these tokens; the
#: agent took it as the answer (8 of 14 browsecomp_plus queries, 2026-12-07).
#: The server constrains calls since (``--tool-strict-level``, see
#: ``reasoner_component.vllm_server.registry``); this catches what is left.
_HARMONY_TOKEN = re.compile(r"<\|[a-z0-9_]+\|>")


#: The reply to a tool call the server did not pass on, as the Tongyi agent
#: words it.
INVALID_TOOL_CALL_MESSAGE = ("Error: Tool call not valid. The only available tool is search, with one argument "
                             "query. Please use the search tool instead.")


class OSS_Agent(ChatToolAgent):
    """GPT-OSS deep research agent: :class:`ChatToolAgent` with the OSS
    prompts, reasoning effort high, one call up to the whole output-token
    setting (no budget per query), leaked Harmony text cleaned from tool
    calls, replies of raw Harmony text sampled again, and the model told
    when it called a tool that is not there."""

    AGENT_NAME = "OSS"
    REASONING_ONLY_ENDS_ANSWER_ONLY = True

    def __init__(self, llm_client=None, retriever=None, max_iteration: int = 100, seen_top_k: int = 5, *,
                 endpoint: AgentEndpoint, max_output_tokens: int = 20000, verbose: bool = True,
                 task: str = "qa") -> None:
        super().__init__(
            llm_client, retriever, max_iteration, seen_top_k,
            endpoint=endpoint, system_prompt=OSS_SYSTEM_PROMPT,
            query_template=QUERY_TEMPLATE, report_template=REPORT_QUERY_TEMPLATE,
            max_tokens_per_call=max_output_tokens, output_budget=None,
            sampling=AGENT_SAMPLING["oss"], verbose=verbose, task=task,
        )

    def _turn_calls(self, reasoning: Optional[str], calls: List[Dict[str, Any]],
                    tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """The calls with leaked Harmony text removed from their names and
        arguments (the history keeps the cleaned calls)."""
        known = [t["function"]["name"] for t in tools]
        cleaned = []
        for call in calls:
            name, arguments = clean_tool_name(call["name"], known), clean_tool_arguments(call["arguments"])
            if (name, arguments) != (call["name"], call["arguments"]):
                logger.warning("Cleaned tool call %r %r -> %r %r", call["name"], call["arguments"], name, arguments)
            cleaned.append({**call, "name": name, "arguments": arguments})
        return cleaned

    def _on_reasoning_only(self, messages: List[Any], assistant: Dict[str, Any],
                           finish_reason: Optional[str]) -> None:
        """A reply with reasoning only: the model called a tool the server
        did not pass on (e.g. gpt-oss's trained browser tool).  As the Tongyi
        agent does, it is told the tool is not available and goes on.  A
        reply cut at ``max_tokens`` (*finish_reason* ``length``) called no
        tool: nothing is kept and the model writes again."""
        if finish_reason == "length":
            return
        messages.append(assistant)
        messages.append({"role": "user", "content": INVALID_TOOL_CALL_MESSAGE})

    def _malformed_text(self, text: str) -> bool:
        """True when *text* holds a Harmony special token: a call the server
        could not parse, returned as text."""
        return bool(_HARMONY_TOKEN.search(text))

    def _unknown_tool_reply(self, name: str) -> str:
        return (f"Error: Tool {name} not found. "
                "The only available tool is search. Please use the search tool instead.")
