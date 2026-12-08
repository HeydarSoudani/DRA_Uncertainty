"""Base class for retrieval agents."""

import logging
import traceback
from typing import Callable, Dict, Iterable, List, Any, Optional, Union

from reasoner_component import BaseGenerator
from searcher_component import normalize_retrieval_response
from deep_research_agents.prompts.answer_prompts import (
    FINAL_ANSWER_INSTRUCTION,
    REPORT_FINAL_INSTRUCTION,
    force_answer_prompt,
)
from utils.documents import MAX_PASSAGE_TOKENS
from deep_research_agents.shared.formatting import (build_evidence_summary, format_as_json, reduce_reasoning_path,
                                                    verbose_print, verbose_print_search_results)
from deep_research_agents.shared.config import InferenceConfig
from deep_research_agents.shared.endpoint import is_context_length_error
from deep_research_agents.shared.endpoint_generator import EndpointGenerator
from deep_research_agents.shared.parsing import get_think as _get_think, get_query as _get_query, get_answer as _get_answer

logger = logging.getLogger(__name__)


class RetrievalFailed(RuntimeError):
    """A search of the agent's retriever failed: the query fails (not saved,
    run again on resume), never shown to the model as a tool result."""


class AgentVerboseMixin:
    """Mixin providing verbose logging and trajectory recording helpers."""

    @property
    def _display_name(self) -> str:
        return getattr(self, "name", None) or getattr(self, "AGENT_NAME", "Agent")

    @property
    def _is_verbose(self) -> bool:
        return getattr(self, "verbose", True)

    def _print(self, message: str) -> None:
        if self._is_verbose:
            print(f"[{self._display_name}] {message}")

    def _vprint(self, iter_num: int, component: str, message: str, *, sub_iter: int = None) -> None:
        if self._is_verbose:
            verbose_print(iter_num, component, message, agent_name=self._display_name, sub_iter=sub_iter)

    def _vprint_docs(self, iter_num: int, docs: list, *, sub_iter: int = None) -> None:
        if self._is_verbose:
            verbose_print_search_results(iter_num, docs, agent_name=self._display_name, sub_iter=sub_iter)

    # -- Online trajectory logging --

    def _record_step(self, reasoning_path: list, step: dict) -> dict:
        """Append *step* to *reasoning_path* and stream it to the trajectory log.

        Every ``reasoning_path.append(...)`` goes through here, so a step
        reaches disk the moment it is complete rather than when the query
        finishes.  An interrupted run then still leaves everything that ran
        before the interruption in ``trajectory/{qid}.jsonl`` and
        ``trajectory/{qid}.md``.

        Callers that mutate a step after appending it must log it *after* the
        mutation instead, or the logged copy will be missing those fields.
        """
        reasoning_path.append(step)
        logger_ = getattr(self, "_traj_logger", None)
        if logger_ is not None:
            logger_.log_step(step)
        return step

    def _begin_trajectory_log(self, trajectory_logger) -> None:
        """Attach and open the per-query trajectory log (no-op when absent)."""
        self._traj_logger = trajectory_logger
        if trajectory_logger is not None:
            trajectory_logger.start()

    def _end_trajectory_log(self, result: dict = None, error: BaseException = None) -> None:
        """Write the trajectory log's footer and close it.

        Called from ``run_single``'s ``finally`` so an exception or a kill still
        leaves a closed, flushed file marked as incomplete.
        """
        logger_ = getattr(self, "_traj_logger", None)
        if logger_ is None:
            return
        try:
            if result is not None:
                logger_.finalize(result)
        finally:
            logger_.close(error=error)
            self._traj_logger = None

    def _record_iteration(
        self,
        reasoning_path: list,
        steps: Union[Dict[str, Any], List[Dict[str, Any]]],
        subqueries: Union[str, List[str]],
        docs: List[Dict[str, Any]],
        iter_num: int,
        *,
        seen_docs: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Close one search iteration: stamp and record its steps.

        1. prints *seen_docs* (verbose mode);
        2. sets ``iteration`` to *iter_num* on each of *steps* (the
           iteration's search steps, not yet in *reasoning_path*; their
           ``sub_iter`` is kept);
        3. when the iteration searched (*subqueries*, or *docs*: the
           documents it was shown), numbers it: ``search_step`` (from 1,
           per query) on each of its steps, which the uq stage groups
           the iteration's trajectory lines by (``uncertainty_quantification.shared.read_saved_query``);
        4. appends the steps to *reasoning_path* through ``_record_step``.
        """
        if seen_docs is not None:
            self._vprint_docs(iter_num, seen_docs)
        steps = [steps] if isinstance(steps, dict) else list(steps)
        search_step = self._next_search_step() if (subqueries or docs) else None
        for step in steps:
            step["iteration"] = iter_num
            if search_step is not None:
                step["search_step"] = search_step
        for step in steps:
            self._record_step(reasoning_path, step)

    def _next_search_step(self) -> int:
        """The number of the query's next search iteration (``search_step``);
        ``run_single`` resets the count."""
        self._search_steps = getattr(self, "_search_steps", 0) + 1
        return self._search_steps

class BasicAgent(AgentVerboseMixin):
    """Base class for retrieval agents."""

    # "qa" or "report" (layout.DATASET_SPECS task); an agent that writes
    # reports sets it from its constructor.
    task: str = "qa"

    @property
    def force_instruction(self) -> str:
        """The instruction of a forced final turn: the report on a report
        task, else the most likely answer."""
        return REPORT_FINAL_INSTRUCTION if self.task == "report" else FINAL_ANSWER_INSTRUCTION

    def __init__(self, llm_client: BaseGenerator, retriever: Optional[Any] = None, max_iteration: int = 100, seen_top_k: int = 5, search_tool=None):
        """Initialize BasicAgent.

        Args:
            llm_client: The generator of the agent's LLM calls, an
                ``EndpointGenerator`` (``pipeline.factories.build_agent``)
                whose ``AgentLLM`` becomes ``self.llm``; None for a
                ``ChatToolAgent``, which sets its own ``self.llm``
            retriever: Retriever endpoint client (optional for no-retrieval models)
            max_iteration: Maximum iterations for multi-step methods
            seen_top_k: Number of top docs passed to the next component (visible
                to the model). These docs are also considered as cited docs.
                Doc IDs for these are recorded in the trajectory.
            search_tool: Optional RetrievalSearchTool instance. When provided,
                retrieve_documents() delegates to it (supporting fusion and
                reranking). Falls back to raw retriever if not set.
        """
        self.generator = llm_client
        # The agent's calls on its endpoint (deep_research_agents.shared.
        # endpoint.AgentLLM): their logprobs and OpenRouter hosts go to the
        # query's result (_result_extras).  ChatToolAgent sets its own.
        self.llm = getattr(llm_client, "llm", None)
        self.retriever = retriever
        self.search_tool = search_tool
        self.max_iteration = max_iteration
        self.seen_top_k = seen_top_k
        # Tokens of one document the agent reads (the run's shared
        # ``max_passage_tokens``, set by ``build_agent``; the uq stage
        # reads the same text).
        self.max_passage_tokens = MAX_PASSAGE_TOKENS
        # Set per query by run_single(); see _record_step().
        self._traj_logger = None

        self.inference_config: InferenceConfig = InferenceConfig()

    # Agent display name used by _display_name property; subclasses can override.
    AGENT_NAME: str = "Agent"

    def _token_meter(self):
        """The :class:`TokenMeter` of the agent's calls (``self.llm``'s)."""
        return self.llm.token_meter

    def _step_tokens(self):
        """Tokens consumed since the previous trajectory step."""
        return self._token_meter().since_last_step()

    # ------------------------------------------------------------------
    # Default document formatting and tool definitions
    # ------------------------------------------------------------------

    def _format_search_results(self, docs: List[Dict[str, Any]]) -> str:
        """Format retrieved documents as JSON for tool response messages."""
        return format_as_json(docs, self.seen_top_k, self.max_passage_tokens)

    def _get_tool_definitions(self) -> List[Dict[str, Any]]:
        """The search tool's definition (chat completions format).
        Subclasses with additional tools override this method."""
        desc = (
            "Search for information using the search engine. "
            f"Returns top {self.seen_top_k} results."
        )
        return [{
            "type": "function",
            "function": {
                "name": "search",
                "description": desc,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query string",
                        }
                    },
                    "required": ["query"],
                },
            },
        }]

    # ------------------------------------------------------------------
    # Trim first iteration helper
    # ------------------------------------------------------------------

    @staticmethod
    def _msg_attr(msg: Any, key: str, default: Any = None) -> Any:
        """Get an attribute from a message, whether it's a dict or pydantic object."""
        if isinstance(msg, dict):
            return msg.get(key, default)
        return getattr(msg, key, default)

    @classmethod
    def _trim_first_iteration(cls, messages: List[Any]) -> List[Any]:
        """Remove the first search iteration from the message history.

        Returns a new list: ``[prefix] + [iter_2 … iter_L]`` (chat
        completions messages).  If fewer than 2 iterations exist, returns a
        copy of *messages* unchanged.
        """
        prefix_end = 0
        for i, msg in enumerate(messages):
            if cls._msg_attr(msg, "role") in ("system", "user"):
                prefix_end = i + 1
            else:
                break

        assistant_count = 0
        for i in range(prefix_end, len(messages)):
            if cls._msg_attr(messages[i], "role") == "assistant":
                assistant_count += 1
                if assistant_count == 2:
                    return messages[:prefix_end] + messages[i:]

        return list(messages)

    # ------------------------------------------------------------------
    # Shared force-answer (Chat Completions agents)
    # ------------------------------------------------------------------

    def _force_answer_chat_in_conversation(self, messages: List[Any]) -> Optional[str]:
        """The conversation (its first iteration dropped, to free context)
        with the forced answer instruction; the reply's text
        (:meth:`_force_chat`, None when the call fails)."""
        cfg = self.inference_config
        trimmed = self._trim_first_iteration(messages)
        trimmed.append({
            "role": "user",
            "content": force_answer_prompt(cfg.format_instructions, self.force_instruction),
        })
        return self._force_chat(trimmed)

    def _force_answer_chat_compressed(self, query: str, reasoning_path: List[Dict[str, Any]]) -> Optional[str]:
        """A new conversation with the evidence of *reasoning_path* (the last
        resort); the reply's text (:meth:`_force_chat`, None when the call
        fails)."""
        cfg = self.inference_config
        prompt = self._build_force_answer_prompt(query, reasoning_path, cfg.format_instructions)
        messages: List[Dict[str, str]] = []
        if cfg.system_prompt:
            messages.append({"role": "system", "content": cfg.system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self._force_chat(messages)

    def _force_chat(self, messages: List[Any]) -> Optional[str]:
        """One forced answer call on *messages* (the agent's endpoint and
        sampling settings, server errors sent again as every call's), up to
        4096 output tokens; the reply's text, None
        when *messages* do not fit the context.  Any other error
        propagates."""
        max_tokens = min(self.inference_config.max_output_tokens, 4096)
        try:
            choice = EndpointGenerator._retry(lambda: self.llm.chat(messages, max_tokens=max_tokens, kind="force"))
        except Exception as e:
            if not is_context_length_error(e):
                raise
            logger.warning("Force answer call: the context is full: %s", e)
            return None
        return choice.message.content

    def _notify_progress(self, stage: str, iteration: int) -> None:
        """Report current iteration and stage to the progress bar callback;
        the iteration is also that of the agent's next LLM calls
        (``AgentLLM.iteration``: their logprobs)."""
        self.llm.iteration = iteration
        cb = getattr(self, "_status_callback", None)
        if cb is not None:
            cb(stage, iteration)

    # ------------------------------------------------------------------
    # run_single building blocks (shared by the base loop and overrides)
    # ------------------------------------------------------------------

    def _result_extras(self) -> Dict[str, Any]:
        """Agent-specific keys added to the result of the last ``inference``:
        for an agent on its endpoint, its OpenRouter hosts (``served_by``)
        and, on vLLM, its token logprobs (``logprobs``, saved by
        ``utils.run_files.save_query_outputs``).

        Added before the trajectory log is finalised, so keys listed in
        ``utils.run_files.AGENT_META_KEYS`` reach the trajectory meta line.
        """
        return self.llm.extras()

    @staticmethod
    def _count_searches(reasoning_path: List[Dict[str, Any]]) -> int:
        """Number of trajectory steps that actually retrieved documents."""
        return sum(
            1 for step in reasoning_path
            if step.get("docs") or step.get("all_docs")
        )

    def _token_usage_delta(self, start: Dict[str, int]) -> Dict[str, int]:
        """Token usage accrued since *start* (from :meth:`_token_meter().snapshot`)."""
        end = self._token_meter().snapshot()
        return {k: end[k] - start[k] for k in
                ("input_tokens", "output_tokens", "total_tokens", "num_calls")}

    # ------------------------------------------------------------------
    # Common run interface (shared by all reasoning agents)
    # ------------------------------------------------------------------

    def run_single(self, query_id: str, query_text: str, temperature: float = 0.7, status_callback=None, trajectory_logger=None) -> Optional[Dict[str, Any]]:
        """Process a single query and return its normalised result dict.

        Args:
            query_id:   Identifier for the query.
            query_text: The query string.
            temperature: Sampling temperature passed to inference().
            status_callback: Optional callable(stage: str, iteration: int) invoked at
                             each retrieval step.  Used to stream live progress to the
                             parent process's tqdm bars in multi-GPU runs.
            trajectory_logger: Optional :class:`utils.run_files.trajectory_logger.TrajectoryLogger`
                             that streams each step to disk as it happens, so an
                             interrupted run still leaves a readable trajectory.

        Returns:
            result_dict with keys: query, generation, num_steps, num_searches, trajectory.
            Returns None on error.

        Note:
            Supports inference() returning either 2 values (reasoning_path, prediction)
            or 3 values (reasoning_path, prediction, num_iterations).
        """
        self._status_callback = status_callback
        self._begin_trajectory_log(trajectory_logger)
        _error: Optional[BaseException] = None
        _result: Optional[Dict[str, Any]] = None
        self._search_steps = 0
        self.llm.reset()
        # Snapshot token usage so we can report per-query totals.
        _meter = self._token_meter()
        _tok_start = _meter.snapshot()
        _meter.since_last_step()  # clear per-step cursor for this query
        try:
            inference_result = self.inference(query_text, generation_temp=temperature)

            # Support both 2-value and 3-value returns from inference()
            if len(inference_result) == 3:
                reasoning_path, prediction, num_iterations = inference_result
            else:
                reasoning_path, prediction = inference_result
                num_iterations = None

            num_searches = self._count_searches(reasoning_path)

            result = {
                "query": query_text,
                "generation": str(prediction) if prediction else "",
                "num_steps": len(reasoning_path),
                "num_searches": num_searches,
                "trajectory": reasoning_path,
            }
            if num_iterations is not None:
                result["num_iterations"] = num_iterations

            result.update(self._result_extras())

            result["token_usage"] = self._token_usage_delta(_tok_start)

            if num_iterations is not None:
                logger.info(
                    f"  ✓ {num_iterations} iters, {num_searches} searches, "
                    f"{len(reasoning_path)} steps"
                )
            else:
                logger.info(f"  ✓ {num_searches} searches, {len(reasoning_path)} steps")
            _result = result
            return result

        except Exception as e:
            _error = e
            logger.error(f"  ✗ Error processing {query_id}: {e}")
            traceback.print_exc()
            return None
        finally:
            self._end_trajectory_log(result=_result, error=_error)
            self._status_callback = None

    def cleanup(self):
        """Release any resources held by the agent: its endpoint client."""
        self.llm.close()

    # ------------------------------------------------------------------
    # Continuing from a prefix (the uq stage's sampling methods only)
    # ------------------------------------------------------------------

    #: ``inference`` takes ``prefix`` and ``answer_only`` (the tool-calling
    #: agents, ``ChatToolAgent._replay_prefix``: GLM, OSS).
    SUPPORTS_PREFIX: bool = False

    def run_from_prefix(self, query_text: str, prefix: Iterable[Any] = (), answer_only: bool = False) -> Dict[str, Any]:
        """One run of the agent on *query_text* that starts after *prefix*
        (``deep_research_agents.shared.prefix.PrefixTurn``: search iterations
        taken as the agent's own, with no LLM call and no search) and goes on
        as a live run does.  *answer_only*: the agent's next turns have no
        tool, so it answers from what the prefix showed.

        Only the uncertainty methods that sample new runs call it (the
        generate stage calls ``run_single``, whose path this never touches).
        Nothing is logged to disk.  A full context ends the loop in the
        agent's forced final answer, as in a live run ("" or "No answer
        found." when that fails too); any other error propagates.

        Returns ``{"generation", "trajectory", "num_iterations",
        "token_usage"}``; the replayed steps are in the trajectory, marked
        ``"replayed": True``.
        """
        if not self.SUPPORTS_PREFIX:
            raise NotImplementedError(f"{type(self).__name__} does not continue from a prefix")
        self._status_callback = None
        self._traj_logger = None
        self._search_steps = 0
        self.llm.reset()
        meter = self._token_meter()
        start = meter.snapshot()
        meter.since_last_step()
        reasoning_path, prediction, num_iterations = self.inference(
            query_text, prefix=list(prefix), answer_only=answer_only)
        return {
            "generation": str(prediction) if prediction else "",
            "trajectory": reasoning_path,
            "num_iterations": num_iterations,
            "token_usage": self._token_usage_delta(start),
        }

    # ------------------------------------------------------------------
    # Helpers used by subclasses
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Shared tool-call loop helpers (GLM, OSS)
    # ------------------------------------------------------------------

    def _build_tool_response_message(
        self,
        call_id: str,
        content: str,
    ) -> Dict[str, Any]:
        """The output of the tool call *call_id* (chat completions)."""
        return {"role": "tool", "tool_call_id": call_id, "content": content}

    # ------------------------------------------------------------------
    # Other helpers
    # ------------------------------------------------------------------

    def get_think(self, text: str) -> Optional[str]:
        """Extract thinking process from <think> tags."""
        return _get_think(text)

    def get_query(self, text: str) -> Optional[str]:
        """Extract search query from <search> tags."""
        return _get_query(text)

    def get_answer(self, text: str) -> Optional[str]:
        """Extract answer from <answer> tags."""
        return _get_answer(text)

    def _rebuild_step_text(self, step: Dict[str, Any]) -> str:
        """The prompt text of one search step of the trajectory, in the
        agent's own format (``_docs_stripped``: its documents left out), for
        :meth:`_rebuild_windowed_prompt`; each agent that uses it has its
        own."""
        raise NotImplementedError(f"{type(self).__name__} rebuilds no windowed prompt")

    def _rebuild_windowed_prompt(
        self,
        initial_prompt: str,
        reasoning_path: List[Dict[str, Any]],
        answer_nudge: str,
        keep_last: int = 3,
    ) -> str:
        """Rebuild a windowed conversation prompt from reasoning_path.

        Reconstructs the agent's conversation with full document context for
        recent search turns and stripped context for older turns, then appends
        the answer nudge.  Same pattern as early stopping (real conversation
        + nudge) but with reduced context to fit within the limit.
        """
        pruned = reduce_reasoning_path(reasoning_path, keep_last=keep_last)

        prompt = initial_prompt
        for step in pruned:
            if step.get("search_query") or step.get("query"):
                prompt += self._rebuild_step_text(step)

        prompt += answer_nudge
        return prompt

    def _build_force_answer_prompt(
        self,
        query: str,
        reasoning_path: List[Dict[str, Any]],
        format_instructions: str,
    ) -> str:
        """Build a compact prompt for forcing a final answer.

        Reusable across agents that handle their own LLM calls (e.g. GLM,
        OSS).  Agents using ``self.generator`` should prefer
        ``_force_answer_on_context_limit`` which wraps this.
        """
        evidence = build_evidence_summary(reasoning_path, seen_top_k=self.seen_top_k,
                                          max_tokens=self.max_passage_tokens)
        return (
            f"{self.force_instruction}\n\n"
            f"Question: {query}\n\n"
            f"Evidence collected:\n{evidence}\n\n"
            f"{format_instructions}"
        )

    def _force_answer_on_context_limit(
        self,
        query: str,
        reasoning_path: List[Dict[str, Any]],
        format_instructions: str,
        extract_fn: Callable[[Optional[str]], Optional[str]],
        *,
        generation_temp: float = 0.7,
        max_tokens: Optional[int] = 500,
        system_prompt: Optional[str] = None,
        generator_kwargs: Optional[Dict[str, Any]] = None,
        initial_prompt: Optional[str] = None,
        answer_nudge: Optional[str] = None,
        continue_reply: bool = False,
    ) -> Optional[str]:
        """Force a final answer when context limit is reached.

        Two modes depending on whether ``initial_prompt`` is provided:

        **Windowed mode** (``initial_prompt`` set): Rebuilds the conversation
        from ``initial_prompt`` + pruned ``reasoning_path`` using
        ``_rebuild_windowed_prompt``, then appends the answer nudge.

        **Summary mode** (``initial_prompt`` is ``None``): Falls back to
        ``_build_force_answer_prompt`` which builds a standalone prompt with
        a windowed evidence summary.

        ``continue_reply`` (windowed mode): the rebuilt text after
        ``initial_prompt`` is the assistant's reply so far, which the call
        continues in place (``_continue_kwargs``), as the tag agents' turns.

        Returns the extracted answer string, or ``None`` when even the
        windowed prompt does not fit the context; any other error
        propagates.
        """
        self._print("Context limit hit, forcing final answer from collected evidence")

        if initial_prompt is not None:
            nudge = answer_nudge if answer_nudge is not None else f"\n{format_instructions}"
            prompt = self._rebuild_windowed_prompt(
                initial_prompt, reasoning_path, answer_nudge=nudge,
            )
        else:
            prompt = self._build_force_answer_prompt(query, reasoning_path, format_instructions)

        reply = None
        if continue_reply and initial_prompt is not None:
            prompt, reply = initial_prompt, prompt[len(initial_prompt):]
        messages: List[Dict[str, str]] = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        if reply is not None:
            messages.append({"role": "assistant", "content": reply})

        kwargs: Dict[str, Any] = {"temperature": generation_temp, "max_tokens": max_tokens,
                                  **self._force_call_kwargs()}
        if reply is not None:
            kwargs.update(self._continue_kwargs())
        if generator_kwargs:
            kwargs.update(generator_kwargs)
        try:
            forced_output = self.generator.complete(messages, **kwargs)
        except Exception as e:
            if not is_context_length_error(e):
                raise
            logger.warning(f"Forced final answer: the context is still full: {e}")
            return None
        answer = extract_fn(forced_output)
        self._vprint(-1, "forced_answer", (answer or "(no answer)")[:300])
        self._record_step(reasoning_path, {
            'action_type': 'context_limit',
            'think': FINAL_ANSWER_INSTRUCTION,
            'prediction': answer,
            'tokens': self._step_tokens(),
        })
        return answer

    @staticmethod
    def _force_call_kwargs() -> Dict[str, Any]:
        """The ``generator.complete`` arguments that mark a forced final
        answer (its logprobs' kind, ``EndpointGenerator``)."""
        return {"call_kind": "force"}

    @staticmethod
    def _continue_kwargs() -> Dict[str, Any]:
        """The ``generator.complete`` arguments of a call that continues its
        last message, the assistant's, in place."""
        return {"continue_final": True}

    def retrieve_documents(self, query: str, *, original_query: Optional[str] = None, reasoning: Optional[str] = None) -> List[Dict[str, Any]]:
        """Retrieve documents for a query.

        Delegates to ``self.search_tool`` when available (supports fusion
        and reranking).  Falls back to the raw retriever otherwise.

        Args:
            query: The search query string.
            original_query: The original user query, forwarded to the search
                tool so that ``retrieval_input`` / ``post_fusion_reranker_input``
                composition modes can combine it with sub-queries.
            reasoning: Optional trajectory context forwarded to the search
                tool for use with ``retrieval_input`` / ``post_fusion_reranker_input``
                composition modes.
        """
        if self.search_tool is not None:
            return self.search_tool.execute(query, original_query=original_query, reasoning=reasoning)

        if not self.retriever:
            return []

        results = self.retriever.retrieve(query)
        return normalize_retrieval_response(results)
