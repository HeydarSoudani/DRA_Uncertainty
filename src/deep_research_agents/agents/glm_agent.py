"""GLM agent: port of the AgentIR GLM client
(AgentIR/evaluation/search_agent/glm_client.py, run_conversation_with_tools).

LLM calls  : chat completions with tool calls (``ChatToolAgent``), on the
             local vLLM server (--tool-call-parser glm47) or OpenRouter
Retrieval  : the run's shared search tool
"""

import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .chat_tool_agent import ChatToolAgent
from deep_research_agents.prompts.glm.user import QUERY_TEMPLATE, REPORT_QUERY_TEMPLATE
from deep_research_agents.shared.endpoint import AgentEndpoint
from reasoner_component.vllm_server.registry import AGENT_API_BASE
from utils.models import AGENT_MAX_TOKENS_PER_CALL, AGENT_SAMPLING

_PROMPT_DIR = Path(__file__).parent.parent / "prompts" / "glm"
GLM_SYSTEM_PROMPT = (_PROMPT_DIR / "system.txt").read_text()


def _parse_tool_calls_from_text(text: str, defined_tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Parse <tool_call> XML tags from reasoning content (GLM-specific quirk).

    GLM sometimes emits tool calls inside reasoning content rather than in the
    standard tool_calls field. This function extracts them.

    Returns tool calls in Chat Completions format (for use in assistant message).
    """

    def _get_argument_type(func_name: str, arg_key: str) -> str:
        for t in defined_tools:
            func = t.get("function", {})
            if func.get("name") == func_name:
                props = func.get("parameters", {}).get("properties", {})
                if arg_key in props:
                    return props[arg_key].get("type", "string")
        return "string"

    tool_calls = []
    tool_call_strs = re.findall(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL)
    for call in tool_call_strs:
        func_name_match = re.match(r"([^\n<]+)", call.strip())
        func_name = func_name_match.group(1).strip() if func_name_match else None
        if func_name:
            pairs = re.findall(
                r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>",
                call,
                re.DOTALL,
            )
            arguments = {}
            for arg_key, arg_value in pairs:
                arg_key = arg_key.strip()
                arg_value = arg_value.strip()
                arg_type = _get_argument_type(func_name, arg_key)
                if arg_type != "string":
                    try:
                        arg_value = json.loads(arg_value)
                    except Exception:
                        pass
                arguments[arg_key] = arg_value

            call_id = "tool-call-" + str(uuid.uuid4())
            tool_calls.append({
                "id": call_id,
                "type": "function",
                "function": {
                    "name": func_name,
                    "arguments": json.dumps(arguments),
                },
            })
    return tool_calls


class GLM_Agent(ChatToolAgent):
    """GLM deep research agent: :class:`ChatToolAgent` with GLM's prompts, a
    budget of output tokens per query (4096 per call) and its tool calls
    written in the reasoning read too."""

    AGENT_NAME = "GLM"

    def __init__(self, llm_client=None, retriever=None, max_iteration: int = 100, seen_top_k: int = 5,
                 endpoint: Optional[AgentEndpoint] = None, max_output_tokens: int = 20000, verbose: bool = True,
                 task: str = "qa") -> None:
        endpoint = endpoint or AgentEndpoint(
            backend="vllm", base_url=os.getenv("GLM_API_BASE", AGENT_API_BASE), model="zai-org/GLM-4.7-Flash")
        super().__init__(
            llm_client, retriever, max_iteration, seen_top_k,
            endpoint=endpoint, system_prompt=GLM_SYSTEM_PROMPT,
            query_template=QUERY_TEMPLATE, report_template=REPORT_QUERY_TEMPLATE,
            max_output_tokens=max_output_tokens, max_tokens_per_call=AGENT_MAX_TOKENS_PER_CALL["glm"],
            output_budget=max_output_tokens, sampling=AGENT_SAMPLING["glm"], verbose=verbose, task=task,
        )

    def _turn_calls(self, message: Any, reasoning: Optional[str], text: Optional[str],
                    calls: List[Dict[str, Any]], tools: List[Dict[str, Any]]
                    ) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """GLM quirk: a reply without tool calls may write them in its
        reasoning (``<tool_call>`` tags); they are run, and the history keeps
        an assistant message with those calls (and the reply's text)."""
        if calls or not reasoning:
            return calls, None
        parsed = _parse_tool_calls_from_text(reasoning, tools)
        if not parsed:
            return calls, None
        calls = [{"id": p["id"], "name": p["function"]["name"], "arguments": p["function"]["arguments"]}
                 for p in parsed]
        return calls, {"role": "assistant", "content": text or "", "tool_calls": parsed}
