"""GPT-OSS agent: faithful port of the AgentIR OSS client.

Adapted from AgentIR/evaluation/search_agent/oss_client.py
(run_conversation_with_tools) to the pipeline's BasicAgent interface.

LLM calls  : OpenAI Responses API → vLLM server
Retrieval  : pipeline local retriever (self.retrieve_documents)
"""

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import openai

from pathlib import Path

from .base_agent import BasicAgent
from deep_research_agents.prompts.oss.user import QUERY_TEMPLATE, REPORT_QUERY_TEMPLATE
from deep_research_agents.prompts.answer_prompts import OSS_FORMAT, OSS_REPORT_FORMAT
from deep_research_agents.shared.config import InferenceConfig
from deep_research_agents.shared.formatting import number_docid_citations
from reasoner_component.vllm_server.registry import AGENT_API_BASE

logger = logging.getLogger(__name__)

_PROMPT_DIR = Path(__file__).parent.parent / "prompts" / "oss"
OSS_SYSTEM_PROMPT = (_PROMPT_DIR / "system.txt").read_text()

# Reasoning-only responses in a row before the loop ends.
MAX_INVALID_TOOL_CALLS = 5

# OpenRouter hosts for gpt-oss-20b/120b.  Some hosts (DeepInfra, DekaLLM,
# Darkbloom, BaseTen, Groq on 120b) often return the search call as JSON at
# the end of the reasoning text instead of a function_call, which the loop sees
# as a reasoning-only response; these three parsed every call (2026-11-10
# replay, 15 calls per host and model).  No fallbacks: a run never moves to an
# unchecked host.
OPENROUTER_PROVIDER_PIN = {"order": ["Parasail", "AkashML", "PrimeIntellect"], "allow_fallbacks": False}

# The tool a server's validation error names, e.g. Groq's "attempted to call
# tool 'open_file' which was not in request.tools".
_UNKNOWN_TOOL_RE = re.compile(r"attempted to call tool '([^']+)'")


def invalid_tool_call_message(error: Optional[str]) -> str:
    """The fixed reply to a tool call the server did not pass on, as the
    Tongyi agent words it: the tool's name when the server's error gives it."""
    m = _UNKNOWN_TOOL_RE.search(error or "")
    if m:
        return (f"Error: Tool {m.group(1)} not found. "
                "The only available tool is search. Please use the search tool instead.")
    return ("Error: Tool call not valid. The only available tool is search, with one argument query. "
            "Please use the search tool instead.")


class OSS_Agent(BasicAgent):
    """GPT-OSS deep research agent using the OpenAI Responses API."""

    AGENT_NAME = "OSS"
    SUPPORTS_PREFIX = True

    def __init__(self, llm_client=None, retriever=None, max_iteration: int = 100, seen_top_k: int = 5, model_url: Optional[str] = None, model_name: str = "openai/gpt-oss-20b", max_output_tokens: int = 20000, reasoning_effort: str = "high", verbose: bool = True, api_key: Optional[str] = None, task: str = "qa") -> None:
        super().__init__(llm_client, retriever, max_iteration, seen_top_k)
        # "report": the response is a report (REPORT_QUERY_TEMPLATE), its
        # docid citations numbered at the end (``_number_citations``).
        self.task = task
        self._extras: Dict[str, Any] = {}

        self.model_url = model_url or os.getenv(
            "OSS_API_BASE", AGENT_API_BASE
        )
        self.model_name = model_name
        self.max_output_tokens = max_output_tokens
        self.reasoning_effort = reasoning_effort
        self.verbose = verbose
        # Explicit api_key (e.g. OpenRouter) wins; otherwise fall back to the
        # OSS_API_KEY env (local vLLM uses the placeholder "EMPTY").
        self._api_key = api_key or os.getenv("OSS_API_KEY", "EMPTY")

        from utils.token_meter import TokenMeter
        self.token_meter = TokenMeter()

        self.inference_config = InferenceConfig(
            api_type="responses_api",
            model_name=model_name,
            api_base=self.model_url,
            api_key=self._api_key,
            max_output_tokens=max_output_tokens,
            reasoning_effort=reasoning_effort,
            extra_body=({"provider": OPENROUTER_PROVIDER_PIN}
                        if "openrouter.ai" in self.model_url else None),
            system_prompt=OSS_SYSTEM_PROMPT,
            format_instructions=OSS_REPORT_FORMAT if task == "report" else OSS_FORMAT,
        )

    # _print(), _notify_progress(), _get_tool_definitions(), and
    # _format_search_results() inherited from BasicAgent

    # run_single() inherited from BasicAgent (handles 3-value inference return)

    # ── Main inference loop ───────────────────────────────────────────────────

    def inference( self, query: str, generation_temp: float = 0.7, prefix: Optional[List[Any]] = None,
                   answer_only: bool = False ) -> Tuple[List[Dict[str, Any]], str, int]:
        """OSS Responses API inference loop.

        Faithful port of run_conversation_with_tools() from oss_client.py.

        *prefix* and *answer_only* are for ``run_from_prefix`` only (the uq
        stage's sampling methods; the generate stage passes neither, and
        then nothing below differs): the run starts after the prefix's turns
        (``_replay_prefix``), and with *answer_only* the requests carry no
        tool, a tool call the model makes anyway ending the loop.

        Returns:
            reasoning_path  : list of per-step dicts (pipeline-compatible)
            prediction      : extracted answer string
            num_iterations  : number of LLM iterations used
        """
        cfg = self.inference_config
        client = openai.OpenAI(
            base_url=cfg.api_base,
            api_key=cfg.api_key,
        )

        self._extras = {}
        template = REPORT_QUERY_TEMPLATE if self.task == "report" else QUERY_TEMPLATE
        formatted_query = template.format(Question=query)
        messages: List[Any] = [
            {"role": "system", "content": cfg.system_prompt},
            {"role": "user", "content": formatted_query},
        ]

        initial_request = {
            "model": cfg.model_name,
            "max_output_tokens": cfg.max_output_tokens,
            "input": messages,
            "tools": self._get_tool_definitions(),
            "truncation": "auto",
            "reasoning": {
                "effort": cfg.reasoning_effort,
                "summary": "detailed",
            },
        }
        if cfg.extra_body:
            initial_request["extra_body"] = cfg.extra_body
        if answer_only:
            del initial_request["tools"]

        reasoning_path: List[Dict[str, Any]] = []
        prediction = ""

        self._print(f"Query: {query}")

        self._reasoning_only_retries = 0
        iteration = 1
        _last_completed_iter = 0
        if prefix:
            _last_completed_iter = self._replay_prefix(messages, prefix, reasoning_path)
            iteration = _last_completed_iter + 1
        while iteration <= self.max_iteration:
            try:
                request = initial_request.copy()
                request["input"] = messages
                response = client.responses.create(**request)
                self.token_meter.record_usage(getattr(response, "usage", None))
            except Exception as e:
                logger.warning(f"Iteration {iteration} API error: {e}")
                self._print("Context limit hit, forcing final answer in conversation")
                forced_text = self._force_answer_responses_api_in_conversation(messages)
                if not forced_text:
                    self._print("Retrying with compressed evidence fallback")
                    forced_text = self._force_answer_responses_api_compressed(
                        query, reasoning_path,
                    )
                if forced_text:
                    prediction = forced_text
                    self._record_step(reasoning_path, {
                        "action_type": "context_limit",
                        "think": self.force_instruction,
                        "generation": forced_text,
                        "docs": [],
                        "component_doc_ids": [],
                    })
                _last_completed_iter = iteration
                break

            response_dict = response.model_dump(mode="python")

            # Reasoning-only response: the model called a tool the server does
            # not pass on (one not in request.tools, e.g. gpt-oss's trained
            # browser "open_file", or search with other arguments).  The server
            # rejects it (status "failed", e.g. Groq on OpenRouter) or drops it.
            # As the Tongyi agent does, the model is told the tool is not
            # available and goes on; without a call_id the error is a user
            # message (status "failed" for a reason other than a tool:
            # sent again as it is).  Not counted as an iteration, so the displayed counter
            # stays sequential; more than MAX_INVALID_TOOL_CALLS in a row ends
            # the loop.
            if (
                len(response_dict["output"]) >= 1
                and response_dict["output"][-1]["type"] == "reasoning"
                and not any(
                    item["type"] in ("message", "function_call", "mcp_call")
                    for item in response_dict["output"]
                )
            ):
                # Without tools (answer_only) the model has no tool to be
                # pointed to: the forced final answer below instead.
                if answer_only:
                    _last_completed_iter = iteration
                    break
                self._reasoning_only_retries += 1
                error = response_dict.get("error") or {}
                last_reasoning = " ".join(
                    c.get("text") or "" for c in response_dict["output"][-1].get("content") or []
                )
                logger.warning(
                    "Iteration %d: reasoning-only response (%d in a row), status=%s, error=%s, "
                    "output_tokens=%s, reasoning tail: %r",
                    iteration, self._reasoning_only_retries, response_dict.get("status"), error.get("message"),
                    (response_dict.get("usage") or {}).get("output_tokens"), last_reasoning[-300:],
                )
                if self._reasoning_only_retries > MAX_INVALID_TOOL_CALLS:
                    logger.warning("Too many reasoning-only responses, breaking loop")
                    _last_completed_iter = iteration
                    break
                # A failed response for another reason (the server's generation
                # crashed) is only sent again: the model made no tool call.
                if response_dict.get("status") != "failed" or "tool" in (error.get("message") or "").lower():
                    messages = [*messages, *response_dict["output"],
                                {"role": "user", "content": invalid_tool_call_message(error.get("message"))}]
                continue
            self._reasoning_only_retries = 0

            # vLLM bug: convert mcp_call to function_call format
            for i in range(len(response_dict["output"])):
                if response_dict["output"][i]["type"] == "mcp_call":
                    response_dict["output"][i] = {
                        "id": response_dict["output"][i]["id"],
                        "call_id": response_dict["output"][i]["id"],
                        "arguments": response_dict["output"][i]["arguments"],
                        "name": response_dict["output"][i]["name"],
                        "type": "function_call",
                        "status": None,
                    }
                messages.append(response_dict["output"][i])

            # Extract reasoning and text from output items
            cur_reasonings = [
                item
                for item in response_dict["output"]
                if item["type"] == "reasoning"
            ]
            cur_texts = [
                item
                for item in response_dict["output"]
                if item["type"] == "message"
            ]

            cur_reasoning = None
            if cur_reasonings:
                turn_reasonings = [
                    " ".join([c["text"] for c in item["content"]])
                    for item in cur_reasonings
                ]
                cur_reasoning = "\n".join(turn_reasonings)

            cur_text = None
            if cur_texts:
                parts = cur_texts[0]["content"]
                cur_text = "\n".join([part["text"] for part in parts])

            function_calls = [
                item
                for item in response_dict["output"]
                if item["type"] in ("function_call", "mcp_call", "custom_tool_call")
            ]

            # Record answer turn if text is present
            if cur_text:
                if not function_calls:
                    self._notify_progress("answer", iteration)
                self._vprint(iteration, "think", (cur_reasoning or "(no reasoning)")[:100])
                self._vprint(iteration, "answer", cur_text[:100])
                self._record_step(reasoning_path, {
                    "iteration": iteration,
                    "action_type": "answer",
                    "think": cur_reasoning if not function_calls else "",
                    "generation": cur_text,
                    "docs": [],
                    "component_doc_ids": [],
                })
                prediction = cur_text

            # Without tools (answer_only) the run never searches: a call the
            # model makes anyway is dropped with its response and the loop
            # ends (the forced final answer below when no text came).
            if answer_only and function_calls:
                del messages[len(messages) - len(response_dict["output"]):]
                _last_completed_iter = iteration
                break

            # Terminate if no function calls and last output is a message
            if not function_calls:
                if messages and messages[-1].get("type") == "message":
                    _last_completed_iter = iteration
                    break
                continue

            # Process function calls; the iteration's searches are observed together
            new_messages = messages.copy()
            n_searches = sum(1 for fc in function_calls if fc["name"] == "search")
            _iter_subqueries: List[str] = []
            _iter_seen_docs: List[Dict[str, Any]] = []
            _iter_steps: List[Dict[str, Any]] = []

            for idx, tool_call in enumerate(function_calls):
                sub_iter = idx if n_searches > 1 else None
                try:
                    arguments = json.loads(tool_call["arguments"])
                    search_query = arguments.get("query", "").strip()

                    if tool_call["name"] == "search":
                        if cur_reasoning and idx == 0:
                            self._notify_progress("think", iteration)
                            self._vprint(iteration, "think", cur_reasoning[:100])

                        if not search_query:
                            logger.warning(
                                f"Iteration {iteration}: empty search query, returning error to model. "
                                f"Raw arguments: {tool_call['arguments']!r}"
                            )
                            self._vprint(iteration, "search", "(empty query – asking model to retry)", sub_iter=sub_iter)
                            new_messages.append(self._build_tool_response_message(
                                tool_call["call_id"],
                                "Error: search query is empty. Please provide a non-empty, specific search query.",
                            ))
                            continue

                        self._notify_progress("search", iteration)
                        self._vprint(iteration, "search", search_query, sub_iter=sub_iter)
                        if self.search_tool is not None:
                            docs = self.search_tool.execute(
                                search_query,
                                original_query=query,
                                reasoning=cur_reasoning if cur_reasoning else None,
                            )
                        else:
                            docs = self.retrieve_documents(search_query, original_query=query)
                        result_text = self._format_search_results(docs)
                        self._vprint_docs(iteration, docs[:self.seen_top_k], sub_iter=sub_iter)

                        _iter_steps.append({
                            "action_type": "search",
                            "think": cur_reasoning if idx == 0 else "",
                            "search_query": search_query,
                            "docs": docs,
                            "all_docs": docs,
                            "component_doc_ids": [
                                d.get("doc_id", "")
                                for d in docs[: self.seen_top_k]
                            ],
                            "iteration": iteration,
                            "sub_iter": sub_iter,
                            "tokens": self._step_tokens() if idx == 0 else None,
                        })
                    else:
                        result_text = (f"Error: Tool {tool_call['name']} not found. "
                                       "The only available tool is search. Please use the search tool instead.")

                    new_messages.append(self._build_tool_response_message(
                        tool_call["call_id"], result_text,
                    ))
                    if tool_call["name"] == "search" and search_query:
                        _iter_subqueries.append(search_query)
                        _iter_seen_docs.extend(docs[:self.seen_top_k])

                except Exception as e:
                    error_msg = f"Error executing {tool_call.get('name', 'unknown')}: {e}"
                    logger.warning(error_msg)
                    new_messages.append(self._build_tool_response_message(
                        tool_call.get("call_id", ""), error_msg,
                    ))

            self._record_iteration(reasoning_path, _iter_steps, _iter_subqueries, _iter_seen_docs, iteration)

            messages = new_messages
            _last_completed_iter = iteration
            iteration += 1

        if not prediction:
            self._print("Max iterations reached without answer, forcing final answer in conversation")
            forced_text = self._force_answer_responses_api_in_conversation(messages)
            if not forced_text:
                self._print("Retrying with compressed evidence fallback")
                forced_text = self._force_answer_responses_api_compressed(
                    query, reasoning_path,
                )
            if forced_text:
                prediction = forced_text
                self._record_step(reasoning_path, {
                    "action_type": "max_iter_force",
                    "think": self.force_instruction,
                    "generation": forced_text,
                    "docs": [],
                    "component_doc_ids": [],
                })
            if not prediction:
                prediction = "No answer found."

        num_iterations = _last_completed_iter
        num_searches = sum(
            1 for s in reasoning_path if s.get("action_type") == "search"
        )
        self._print(
            f"Done: {num_iterations} iters, {len(reasoning_path)} steps, "
            f"{num_searches} searches, answer {len(prediction)} chars"
        )

        if self.task == "report":
            prediction = self._number_citations(prediction, reasoning_path)
        return reasoning_path, prediction, num_iterations

    def _number_citations(self, report: str, reasoning_path: List[Dict[str, Any]]) -> str:
        """The report with its docid citations as ``[N]`` markers, resolved
        against the documents the agent was shown; the mapping goes to the
        result as ``citation_to_doc_id`` (``with_references_section``)."""
        shown = [d for step in reasoning_path for d in step.get("component_doc_ids") or []]
        numbered, citation_to_doc_id = number_docid_citations(report, shown)
        self._extras = {"citation_to_doc_id": citation_to_doc_id}
        return numbered

    def _result_extras(self) -> Dict[str, Any]:
        return self._extras
