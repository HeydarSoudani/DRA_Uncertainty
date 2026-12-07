"""The tool-calling chat loop of the agents with both backends (GLM, OSS).

One loop for both agents and both backends: each turn sends the same chat
completions request (the agent's prompt, its search tool, every sampling
setting of ``utils.models.AGENT_SAMPLING``, ``max_tokens``) through the
agent's :class:`~deep_research_agents.shared.endpoint.AgentEndpoint`, the
local vLLM server or OpenRouter, which adds only what its host needs (on
vLLM: the token logprobs, saved per query; on OpenRouter: the host pin).
The history the model reads back is built here from each reply (its text,
reasoning and tool calls), the same on both backends.

What the two agents set (their subclasses): the prompts, the output tokens of
one call and of the whole query, how a turn's tool calls are read (GLM:
calls written in its reasoning; OSS: Harmony text leaked into a call), what
follows a reply with reasoning only, and the reply to an unknown tool.

Malformed replies: text the agent marks as a broken tool call
(``_malformed_text``; gpt-oss: Harmony tokens, which vLLM 0.34 returns as
the reply's text when it cannot parse a call) is never an answer: the turn
is sampled again, and a forced answer with it counts as failed.

Errors: a full context (the request's prompt and ``max_tokens`` past the
model's window, or too little room left for a call) ends the loop in the
forced final answer.  Any other error, a server error whose retries are used
up included, propagates: the query is not saved and is run again on resume.

Retrieval: the run's shared search tool (``self.search_tool``).
"""

import json
import logging
import os
import time
import uuid
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import openai

from .base_agent import BasicAgent, RetrievalFailed
from deep_research_agents.prompts.answer_prompts import OSS_FORMAT, OSS_REPORT_FORMAT
from deep_research_agents.shared.config import InferenceConfig
from deep_research_agents.shared.endpoint import (
    AgentEndpoint, CallLogprobs, call_logprobs, read_reasoning, reasoning_details, response_host,
)
from deep_research_agents.shared.formatting import number_docid_citations

logger = logging.getLogger(__name__)

#: Replies with reasoning only (no text, no tool call) in a row before the
#: loop ends.
MAX_REASONING_ONLY = 5

#: Replies with no reasoning, no text and no tool call (some OpenRouter
#: hosts return them) in a row: the same iteration is sent again this many
#: times, with a growing wait, then the query fails (not saved).
MAX_EMPTY_REPLIES = 3

#: Replies whose text is a broken tool call (``_malformed_text``) in a row:
#: the same iteration is sent again this many times (a new sample, nothing
#: kept), then the reply counts as one with reasoning only.
MAX_MALFORMED_RESAMPLES = 3

#: Server-side failures (5xx, timeout, lost connection, rate limit) that
#: survive the OpenAI client's own retries: the same iteration is sent again
#: this many times (a new sample), with a growing wait, then the error
#: propagates (the query is not saved).  The vLLM server returned HTTP 500
#: for ~3% of gpt-oss turns, when the model wrote the tool recipient twice and
#: the Harmony parser rejected it (2026-12-05).
MAX_TRANSIENT_API_RETRIES = 3
TRANSIENT_API_ERRORS = (openai.InternalServerError, openai.APIConnectionError, openai.RateLimitError)

#: The fewest output tokens a call is sent with: when the context window
#: (``AgentEndpoint.max_model_len``) leaves less, the context is full.
MIN_CALL_TOKENS = 1024

#: Tokens kept free in the window beside the prompt estimate (chat template,
#: tool definitions), and the characters per token of the messages no reply
#: has measured yet (few: an estimate above the true count).
CONTEXT_MARGIN_TOKENS = 512
CHARS_PER_TOKEN = 3

#: What a host's 400 reply says when the prompt and ``max_tokens`` do not fit
#: the model's context window (vLLM, OpenRouter, OpenAI).
_CONTEXT_FULL_MARKERS = ("context length", "maximum model length", "context_length_exceeded", "context window")


def is_context_length_error(error: BaseException) -> bool:
    """True when *error* is a host's refusal of a request past the model's
    context window (HTTP 400 or 413 saying so)."""
    if not isinstance(error, openai.APIStatusError) or error.status_code not in (400, 413):
        return False
    text = str(error).lower()
    return any(marker in text for marker in _CONTEXT_FULL_MARKERS)


class ChatToolAgent(BasicAgent):
    """A search agent on the chat completions API with tool calls, on the
    local vLLM server or OpenRouter (:class:`AgentEndpoint`).

    Args:
        endpoint: The host of every request.
        system_prompt: The system message.
        query_template, report_template: The user message of a question
            and of a report request (``{Question}``).
        max_tokens_per_call: ``max_tokens`` of one call (forced answers too),
            lowered when the context window leaves less.
        output_budget: The output tokens of the whole query, after which the
            answer is forced; None: no budget.
        sampling: The sampling settings of every request
            (``utils.models.AGENT_SAMPLING``; ``reasoning_effort`` goes in
            the backend's field).
        task: ``qa`` or ``report``.
    """

    SUPPORTS_PREFIX = True

    def __init__(self, llm_client=None, retriever=None, max_iteration: int = 100, seen_top_k: int = 5, *,
                 endpoint: AgentEndpoint, system_prompt: str, query_template: str, report_template: str,
                 max_tokens_per_call: int, output_budget: Optional[int], sampling: Dict[str, Any],
                 verbose: bool = True, task: str = "qa") -> None:
        super().__init__(llm_client, retriever, max_iteration, seen_top_k)
        # "report": the response is a report (report_template), its docid
        # citations numbered at the end (``_number_citations``).
        self.task = task
        self.verbose = verbose
        self.endpoint = endpoint
        self._query_template = query_template
        self._report_template = report_template
        self._max_tokens_per_call = max_tokens_per_call
        self._output_budget = output_budget
        settings = dict(sampling)
        self._reasoning_effort: Optional[str] = settings.pop("reasoning_effort", None)
        # temperature, top_p: in every request (BasicAgent._chat_sampling_kwargs).
        self._sampling = settings

        from utils.token_meter import TokenMeter
        self.token_meter = TokenMeter()

        self.inference_config = InferenceConfig(
            api_type="chat_completion",
            model_name=endpoint.model,
            api_base=endpoint.base_url,
            api_key=endpoint.api_key,
            request_timeout=endpoint.timeout,
            max_retries=endpoint.max_retries,
            system_prompt=system_prompt,
            format_instructions=OSS_REPORT_FORMAT if task == "report" else OSS_FORMAT,
        )
        self._extras: Dict[str, Any] = {}
        self._logprob_calls: List[CallLogprobs] = []
        self._hosts: Counter = Counter()
        # The query's replies whose text was a broken tool call (turns and
        # forced answers; ``_malformed_text``).
        self._malformed_replies = 0
        self._cumulative_output_tokens = 0
        # The prompt tokens of the query's last turn and the message it
        # ended with (``_context_room``); None before the first turn.
        self._measured: Optional[Tuple[int, Any]] = None

    # ── Requests ──────────────────────────────────────────────────────────────

    def _chat(self, messages: List[Any], *, max_tokens: int, tools: Optional[List[Dict[str, Any]]] = None,
              kind: str, iteration: Optional[int] = None):
        """One chat completions request: the agent's settings and the
        endpoint's.  The reply's usage is counted (token meter, the query's
        output tokens), its logprobs (vLLM) and host (OpenRouter) kept for the
        query, and a turn's prompt tokens kept for ``_context_room``.
        *kind*: ``turn`` or ``force``."""
        request: Dict[str, Any] = {
            "model": self.endpoint.model,
            "messages": messages,
            "max_tokens": max_tokens,
            **self._chat_sampling_kwargs(),
            **self.endpoint.request_kwargs(self._reasoning_effort),
        }
        if tools:
            request["tools"] = tools
        response = self._openai_client().chat.completions.create(**request)
        usage = getattr(response, "usage", None)
        self.token_meter.record_usage(usage)
        if usage:
            self._cumulative_output_tokens += usage.completion_tokens or 0
            if kind == "turn" and usage.prompt_tokens and messages:
                self._measured = (usage.prompt_tokens, messages[-1])
        if self.endpoint.top_logprobs and response.choices:
            record = call_logprobs(response.choices[0], self.endpoint.top_logprobs, kind, iteration)
            if record is not None:
                self._logprob_calls.append(record)
        host = response_host(response)
        if host:
            self._hosts[host] += 1
        return response

    def _context_room(self, messages: List[Any]) -> Optional[int]:
        """The output tokens the context window leaves a call on *messages*
        (None: the window is not known).  The prompt is estimated from the
        last turn's measured prompt tokens, when *messages* holds the message
        that prompt ended with (a forced answer's trimmed history too: an
        estimate above its size), plus the messages after it at
        :data:`CHARS_PER_TOKEN`, plus :data:`CONTEXT_MARGIN_TOKENS`."""
        window = self.endpoint.max_model_len
        if window is None:
            return None
        known, start = 0, 0
        if self._measured is not None:
            tokens, last = self._measured
            for i in range(len(messages) - 1, -1, -1):
                if messages[i] is last:
                    known, start = tokens, i + 1
                    break
        chars = sum(len(json.dumps(m, ensure_ascii=False, default=str)) for m in messages[start:])
        return window - (known + chars // CHARS_PER_TOKEN + CONTEXT_MARGIN_TOKENS)

    def _force_chat(self, messages: List[Any]) -> Optional[str]:
        """One forced answer call (``max_tokens_per_call``, lowered to the
        room the context window leaves, at least :data:`MIN_CALL_TOKENS`: the
        estimate is above a trimmed history's size, so the call is sent even
        when it says the context is full); the reply's text, None when the
        host says the context is full.  Any other error propagates.  A reply
        without text, or a broken tool call, keeps no logprobs (the fallback
        call that follows has its own)."""
        max_tokens = self._max_tokens_per_call
        room = self._context_room(messages)
        if room is not None:
            max_tokens = min(max_tokens, max(room, MIN_CALL_TOKENS))
        kept_logprobs = len(self._logprob_calls)
        try:
            text = self._chat(messages, max_tokens=max_tokens, kind="force").choices[0].message.content
        except openai.APIStatusError as e:
            if not is_context_length_error(e):
                raise
            logger.warning("Force answer failed, the context is full: %s", e)
            return None
        if text and self._malformed_text(text):
            self._malformed_replies += 1
            logger.warning("Force answer failed, the reply is a broken tool call: %r", text[:200])
            del self._logprob_calls[kept_logprobs:]
            return None
        if not text:
            del self._logprob_calls[kept_logprobs:]
        return text

    def _forced_answer(self, messages: List[Any], query: str, reasoning_path: List[Dict[str, Any]],
                       action_type: str) -> str:
        """The forced final answer (in the conversation, else from the
        compressed evidence), recorded as an *action_type* step; "" when
        both fail."""
        forced_text = self._force_answer_chat_in_conversation(messages)
        if not forced_text:
            self._print("Retrying with compressed evidence fallback")
            forced_text = self._force_answer_chat_compressed(query, reasoning_path)
        if not forced_text:
            return ""
        self._record_step(reasoning_path, {
            "action_type": action_type,
            "think": self.force_instruction,
            "generation": forced_text,
            "docs": [],
            "component_doc_ids": [],
        })
        return forced_text

    # ── What the agents set ───────────────────────────────────────────────────

    def _turn_calls(self, reasoning: Optional[str], calls: List[Dict[str, Any]],
                    tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """The tool calls of a reply (each ``{"id", "name", "arguments"}``),
        which the history keeps (:meth:`_assistant_message`)."""
        return calls

    def _on_reasoning_only(self, messages: List[Any], assistant: Dict[str, Any],
                           finish_reason: Optional[str]) -> None:
        """Go on after a reply with reasoning only (*finish_reason*: the
        reply's): it is kept and the model writes again."""
        messages.append(assistant)

    #: A reply with reasoning only ends a run without tools (``answer_only``):
    #: the forced final answer follows.
    REASONING_ONLY_ENDS_ANSWER_ONLY = False

    def _unknown_tool_reply(self, name: str) -> str:
        """The tool output of a call to a tool other than search."""
        return f"Error: Tool {name} not found"

    def _malformed_text(self, text: str) -> bool:
        """True when a reply's *text* is a tool call the server did not
        parse, not an answer (none by default)."""
        return False

    # ── Main loop ─────────────────────────────────────────────────────────────

    def _assistant_message(self, message: Any, reasoning: Optional[str], text: Optional[str],
                           calls: List[Dict[str, Any]]) -> Dict[str, Any]:
        """The reply as the history keeps it: its text, its reasoning (both
        backends read ``reasoning`` back; OpenRouter also its
        ``reasoning_details``) and its tool calls."""
        kept: Dict[str, Any] = {"role": "assistant", "content": text or ""}
        if reasoning:
            kept["reasoning"] = reasoning
        if self.endpoint.backend == "api":
            details = reasoning_details(message)
            if details:
                kept["reasoning_details"] = details
        if calls:
            kept["tool_calls"] = [{"id": c["id"], "type": "function",
                                   "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]
        return kept

    def inference(self, query: str, generation_temp: float = 0.7, prefix: Optional[List[Any]] = None,
                  answer_only: bool = False) -> Tuple[List[Dict[str, Any]], str, int]:
        """The agent's loop on *query*.

        *generation_temp* is not used: every request sends the agent's own
        sampling settings (``utils.models.AGENT_SAMPLING``), on both backends.

        *prefix* and *answer_only* are for ``run_from_prefix`` only (the uq
        stage's sampling methods; the generate stage passes neither, and
        then nothing below differs): the run starts after the prefix's turns
        (``_replay_prefix``; their output tokens count in the query's output
        budget), and with *answer_only* the requests carry no tool, a tool
        call the model makes anyway ending the loop.

        Returns:
            reasoning_path  : list of per-step dicts (pipeline-compatible)
            prediction      : extracted answer string
            num_iterations  : the iterations completed (an iteration whose
                              request failed counts)
        """
        cfg = self.inference_config
        self._extras = {}
        self._logprob_calls = []
        self._hosts = Counter()
        self._malformed_replies = 0
        self._measured = None

        template = self._report_template if self.task == "report" else self._query_template
        messages: List[Any] = [
            {"role": "system", "content": cfg.system_prompt},
            {"role": "user", "content": template.format(Question=query)},
        ]
        tools = [] if answer_only else self._get_tool_definitions()

        reasoning_path: List[Dict[str, Any]] = []
        prediction = ""
        self._cumulative_output_tokens = 0
        self._print(f"Query: {query}")

        reasoning_only = 0
        empty_replies = 0
        malformed = 0
        transient_retries = 0
        iteration = 1
        last_completed = 0
        if prefix:
            last_completed = self._replay_prefix(messages, prefix, reasoning_path)
            iteration = last_completed + 1
            self._cumulative_output_tokens = sum(turn.output_tokens for turn in prefix)

        while iteration <= self.max_iteration:
            max_tokens = self._max_tokens_per_call
            if self._output_budget is not None:
                remaining = self._output_budget - self._cumulative_output_tokens
                if remaining <= 0:
                    logger.info("Global output token budget exhausted, forcing final answer")
                    self._print("Token budget exhausted, forcing final answer in conversation")
                    prediction = self._forced_answer(messages, query, reasoning_path, "context_limit")
                    break
                max_tokens = min(max_tokens, remaining)
            room = self._context_room(messages)
            if room is not None:
                if room < MIN_CALL_TOKENS:
                    logger.info("Context full (%d tokens left), forcing final answer", room)
                    self._print("Context full, forcing final answer in conversation")
                    prediction = self._forced_answer(messages, query, reasoning_path, "context_limit")
                    break
                max_tokens = min(max_tokens, room)
            kept_logprobs = len(self._logprob_calls)
            try:
                response = self._chat(messages, max_tokens=max_tokens, tools=tools, kind="turn", iteration=iteration)
            except TRANSIENT_API_ERRORS as e:
                if transient_retries < MAX_TRANSIENT_API_RETRIES:
                    transient_retries += 1
                    logger.warning(f"Iteration {iteration} server error, retry {transient_retries}/"
                                   f"{MAX_TRANSIENT_API_RETRIES}: {e}")
                    time.sleep(2 ** transient_retries)
                    continue
                logger.warning(f"Iteration {iteration} server error, retries used up: {e}")
                raise
            except openai.APIStatusError as e:
                if not is_context_length_error(e):
                    raise
                logger.warning(f"Iteration {iteration}: the context is full: {e}")
                self._print("Context limit hit, forcing final answer in conversation")
                prediction = self._forced_answer(messages, query, reasoning_path, "context_limit")
                last_completed = iteration
                break
            transient_retries = 0

            message = response.choices[0].message
            reasoning = read_reasoning(message)
            text = message.content
            calls = [{"id": tc.id or f"call_{uuid.uuid4().hex[:12]}", "name": tc.function.name or "",
                      "arguments": tc.function.arguments or ""} for tc in message.tool_calls or []]

            # Set DRA_DEBUG_RAW=1 to print each raw reply.
            if os.getenv("DRA_DEBUG_RAW"):
                print(f"[RAW iter {iteration}] finish={response.choices[0].finish_reason} "
                      f"| reasoning(len={len(reasoning or '')})={(reasoning or '')[:160]!r} "
                      f"| content(len={len(text or '')})={(text or '')[:160]!r} "
                      f"| tool_calls={[(c['name'], c['arguments'][:80]) for c in calls]}", flush=True)

            calls = self._turn_calls(reasoning, calls, tools)

            # Text that is a broken tool call is not an answer: the same
            # iteration is sent again, nothing kept (its logprobs neither);
            # when they go on, the reply counts as reasoning only.
            if text and not calls and self._malformed_text(text):
                self._malformed_replies += 1
                if malformed < MAX_MALFORMED_RESAMPLES:
                    malformed += 1
                    logger.warning("Iteration %d: the reply's text is a broken tool call (finish=%s), "
                                   "resample %d/%d: %r", iteration, response.choices[0].finish_reason,
                                   malformed, MAX_MALFORMED_RESAMPLES, text[:200])
                    del self._logprob_calls[kept_logprobs:]
                    continue
                logger.warning("Iteration %d: %d broken tool calls in a row, the reply counts as reasoning only",
                               iteration, malformed + 1)
                text = None
            malformed = 0

            # An empty reply (no reasoning, no text, no tool call): the same
            # iteration is sent again, nothing kept; the query fails when
            # they go on.
            if not reasoning and not text and not calls:
                finish = response.choices[0].finish_reason
                if empty_replies >= MAX_EMPTY_REPLIES:
                    raise RuntimeError(f"Iteration {iteration}: {empty_replies + 1} empty replies in a row "
                                       f"(finish={finish})")
                empty_replies += 1
                logger.warning("Iteration %d: empty reply (finish=%s), retry %d/%d",
                               iteration, finish, empty_replies, MAX_EMPTY_REPLIES)
                del self._logprob_calls[kept_logprobs:]
                time.sleep(2 ** empty_replies)
                continue
            empty_replies = 0
            assistant = self._assistant_message(message, reasoning, text, calls)

            # A reply with reasoning only (no text, no tool call): the model
            # is asked again (not counted as an iteration).
            if reasoning and not text and not calls:
                if answer_only and self.REASONING_ONLY_ENDS_ANSWER_ONLY:
                    last_completed = iteration
                    break
                reasoning_only += 1
                logger.warning("Iteration %d: reply with reasoning only (%d in a row), finish=%s, tail: %r",
                               iteration, reasoning_only, response.choices[0].finish_reason, reasoning[-300:])
                if reasoning_only > MAX_REASONING_ONLY:
                    logger.warning("Too many reasoning-only responses, breaking loop")
                    last_completed = iteration
                    break
                self._on_reasoning_only(messages, assistant, response.choices[0].finish_reason)
                continue
            reasoning_only = 0
            messages.append(assistant)

            # Only a turn without a tool call is an answer: the text beside a
            # tool call is narration ("Let me search ..."), and taking it as
            # the prediction would skip the forced final answer when the loop
            # ends without one.
            if text and not calls:
                self._notify_progress("answer", iteration)
                self._vprint(iteration, "think", (reasoning or "(no reasoning)")[:100])
                self._vprint(iteration, "answer", text[:100])
                self._record_step(reasoning_path, {
                    "iteration": iteration,
                    "action_type": "answer",
                    "think": reasoning or "",
                    "generation": text,
                    "docs": [],
                    "component_doc_ids": [],
                })
                prediction = text

            # Without tools (answer_only) the run never searches: a call the
            # model makes anyway is dropped with its message and the loop
            # ends (the forced final answer below).
            if answer_only and calls:
                messages.pop()
                last_completed = iteration
                break
            if not calls:
                last_completed = iteration
                break

            self._run_calls(messages, calls, query, reasoning, text, iteration, reasoning_path)
            last_completed = iteration
            iteration += 1

        if not prediction:
            self._print("Max iterations reached without answer, forcing final answer in conversation")
            prediction = self._forced_answer(messages, query, reasoning_path, "max_iter_force") or "No answer found."

        num_searches = sum(1 for s in reasoning_path if s.get("action_type") == "search")
        self._print(f"Done: {last_completed} iters, {len(reasoning_path)} steps, "
                    f"{num_searches} searches, answer {len(prediction)} chars")

        if self.task == "report":
            prediction = self._number_citations(prediction, reasoning_path)
        return reasoning_path, prediction, last_completed

    def _replay_prefix(self, messages: List[Any], prefix: List[Any], reasoning_path: List[Dict[str, Any]]) -> int:
        """Append the turns of *prefix* to *messages* as the agent's own
        (the assistant message of its reasoning and search calls, built as a
        live turn's, :meth:`_assistant_message`, then each call's output
        formatted by ``_format_search_results``) and record their steps in
        *reasoning_path* (``_record_iteration``, ``"replayed": True``);
        returns the iteration number of the last turn (0 for an empty
        prefix).  A turn's number is its ``iteration``, or the one after the
        previous turn."""
        iteration = 0
        for turn in prefix:
            iteration = turn.iteration if turn.iteration is not None and turn.iteration > iteration else iteration + 1
            calls = [{"id": f"call_replay_{iteration}_{j}", "name": "search",
                      "arguments": json.dumps({"query": c.query})} for j, c in enumerate(turn.calls)]
            # No reply object: no OpenRouter reasoning_details (a saved turn
            # keeps its reasoning text only).
            messages.append(self._assistant_message(None, turn.reasoning or None, "", calls))
            for call, prefix_call in zip(calls, turn.calls):
                messages.append(self._build_tool_response_message(
                    call["id"], self._format_search_results(prefix_call.docs)))
            sub = len(turn.calls) > 1
            steps = [{
                "action_type": "search",
                "think": turn.reasoning if j == 0 else "",
                "search_query": call.query,
                "docs": call.docs,
                "all_docs": call.docs,
                "component_doc_ids": [d.get("doc_id", "") for d in call.docs[: self.seen_top_k]],
                "iteration": iteration,
                "sub_iter": j if sub else None,
                "tokens": None,
                "replayed": True,
            } for j, call in enumerate(turn.calls)]
            self._record_iteration(reasoning_path, steps, [c.query for c in turn.calls],
                                   [d for c in turn.calls for d in c.docs[: self.seen_top_k]], iteration)
        return iteration

    def _run_calls(self, messages: List[Any], calls: List[Dict[str, Any]], query: str, reasoning: Optional[str],
                   text: Optional[str], iteration: int, reasoning_path: List[Dict[str, Any]]) -> None:
        """Run the tool calls of one turn, append their outputs to *messages*
        and record the turn's searches (observed together, one iteration)."""
        n_searches = sum(1 for c in calls if c["name"] == "search")
        subqueries: List[str] = []
        seen_docs: List[Dict[str, Any]] = []
        steps: List[Dict[str, Any]] = []

        for idx, call in enumerate(calls):
            sub_iter = idx if n_searches > 1 else None
            try:
                if call["name"] != "search":
                    messages.append(self._build_tool_response_message(call["id"], self._unknown_tool_reply(call["name"])))
                    continue
                search_query = (json.loads(call["arguments"]).get("query") or "").strip()
                if idx == 0 and (reasoning or text):
                    self._notify_progress("think", iteration)
                    self._vprint(iteration, "think", " | ".join(p for p in (reasoning, text) if p)[:100])
                if not search_query:
                    logger.warning(f"Iteration {iteration}: empty search query, returning error to model. "
                                   f"Raw arguments: {call['arguments']!r}")
                    self._vprint(iteration, "search", "(empty query – asking model to retry)", sub_iter=sub_iter)
                    messages.append(self._build_tool_response_message(
                        call["id"], "Error: search query is empty. Please provide a non-empty, specific search query."))
                    continue

                self._notify_progress("search", iteration)
                self._vprint(iteration, "search", search_query, sub_iter=sub_iter)
                try:
                    if self.search_tool is not None:
                        docs = self.search_tool.execute(search_query, original_query=query, reasoning=reasoning or None)
                    else:
                        docs = self.retrieve_documents(search_query, original_query=query)
                except Exception as e:  # noqa: BLE001 - the query fails, below
                    raise RetrievalFailed(f"search {search_query!r} failed: {e}") from e
                self._vprint_docs(iteration, docs[:self.seen_top_k], sub_iter=sub_iter)
                # The turn's think and tokens go to its first search step,
                # whatever calls (not searches, empty queries) came before it.
                first_step = not steps
                steps.append({
                    "action_type": "search",
                    "think": reasoning if first_step else "",
                    "search_query": search_query,
                    "docs": docs,
                    "all_docs": docs,
                    "component_doc_ids": [d.get("doc_id", "") for d in docs[: self.seen_top_k]],
                    "iteration": iteration,
                    "sub_iter": sub_iter,
                    "tokens": self._step_tokens() if first_step else None,
                })
                messages.append(self._build_tool_response_message(call["id"], self._format_search_results(docs)))
                subqueries.append(search_query)
                seen_docs.extend(docs[:self.seen_top_k])
            except RetrievalFailed:
                raise
            except Exception as e:  # noqa: BLE001 - the model gets the error as the call's output
                error_msg = f"Error executing {call.get('name', 'unknown')}: {e}"
                logger.warning(error_msg)
                messages.append(self._build_tool_response_message(call.get("id", ""), error_msg))

        self._record_iteration(reasoning_path, steps, subqueries, seen_docs, iteration)

    # ── Result ────────────────────────────────────────────────────────────────

    def _number_citations(self, report: str, reasoning_path: List[Dict[str, Any]]) -> str:
        """The report with its docid citations as ``[N]`` markers, resolved
        against the documents the agent was shown; the mapping goes to the
        result as ``citation_to_doc_id`` (``with_references_section``)."""
        shown = [d for step in reasoning_path for d in step.get("component_doc_ids") or []]
        numbered, citation_to_doc_id = number_docid_citations(report, shown)
        self._extras = {"citation_to_doc_id": citation_to_doc_id}
        return numbered

    def _result_extras(self) -> Dict[str, Any]:
        """The query's citations (reports), its OpenRouter hosts
        (``served_by``: calls per host), its replies that were broken tool
        calls (``malformed_replies``, when any) and, on vLLM, its token logprobs
        (``logprobs``: one :class:`CallLogprobs` per call, saved by
        ``utils.run_files.save_query_outputs``)."""
        extras = dict(self._extras)
        if self._hosts:
            extras["served_by"] = dict(self._hosts)
        if self._malformed_replies:
            extras["malformed_replies"] = self._malformed_replies
        if self._logprob_calls:
            extras["logprobs"] = list(self._logprob_calls)
        return extras
