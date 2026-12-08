"""Tongyi-DeepResearch agent: a port of the original's ReAct loop
(Alibaba-NLP/DeepResearch, ``inference/react_agent.py``,
``MultiTurnReactAgent._run``).

LLM calls : the agent's endpoint (``EndpointGenerator``: vLLM or the API),
            the sampling settings of ``utils.models.AGENT_SAMPLING``
Retrieval : the run's search tool (``self.retrieve_documents``)

The loop as the original's: the system prompt (``prompts/tongyi/system.txt``,
its tool list cut to ``search``, the one tool the corpus serves) with the
date, the question as the user message; each turn's text (its thinking
inline) goes back as an assistant message, its first ``<tool_call>`` is run
and answered in a user message ``<tool_response>\\n...\\n</tool_response>``;
the run ends at a turn with ``<answer>...</answer>``.  Past
:data:`MAX_CONTEXT_TOKENS` (the history through the model's chat template)
the last message is replaced by the original's request for an answer.

Ours, not the original's: the turn cap is the run's ``max_iteration``, after
which the shared forced final answer follows (the original returns no
answer); a search shows ``seen_top_k`` documents of the corpus (the original:
Google's top 10).
"""

import datetime
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import json5

from .base import BasicAgent, RetrievalFailed
from deep_research_agents.prompts.answer_prompts import FINAL_ANSWER_INSTRUCTION, TAG_FORMAT
from deep_research_agents.shared.config import InferenceConfig
from deep_research_agents.shared.tokenizers import PrefixTokenCounter, chat_tokenizer
from reasoner_component.base import BaseGenerator
from utils.documents import doc_text, doc_title

logger = logging.getLogger(__name__)

_PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts" / "tongyi"
SYSTEM_PROMPT = (_PROMPT_DIR / "system.txt").read_text()

#: The tokenizer whose chat template counts the history (the original's
#: ``count_tokens``: the model's own).
TOKENIZER = "Alibaba-NLP/Tongyi-DeepResearch-30B-A3B"

#: The history's tokens past which the answer is asked for (the original's
#: ``max_tokens = 110 * 1024``).
MAX_CONTEXT_TOKENS = 110 * 1024

#: The original's request for an answer when the context is full.
CONTEXT_LIMIT_MESSAGE = (
    "You have now reached the maximum context length you can handle. You should stop making tool calls and, "
    "based on all the information above, think again and provide what you consider the most likely answer in "
    "the following format:<think>your final thinking</think>\n<answer>your answer</answer>"
)

#: The original's wall-clock limit of one question, and its prediction then.
TIME_LIMIT_SECONDS = 150 * 60
TIME_LIMIT_PREDICTION = "No answer found after 2h30mins"

#: Attempts of a call whose reply is empty (the original's ``call_server``:
#: ``max_tries=10``); then the query fails (not saved, run again on resume).
MAX_EMPTY_REPLIES = 10

#: The original's tool replies.
INVALID_CALL_REPLY = 'Error: Tool call is not a valid JSON. Tool call must contain a valid "name" and "arguments" field.'
INVALID_SEARCH_REPLY = "[Search] Invalid request format: Input must be a JSON object containing 'query' field"
SEARCH_SEPARATOR = "\n=======\n"


def today_date() -> str:
    return datetime.date.today().strftime("%Y-%m-%d")


def count_tokens(messages: List[Dict[str, str]], counter: PrefixTokenCounter) -> int:
    """The tokens of *messages* through the chat template (the original's
    ``count_tokens``), counted by *counter*: the rendered history grows at
    its end, so only its new part is tokenized."""
    return counter.count(chat_tokenizer(TOKENIZER).apply_chat_template(messages, tokenize=False))


def answer_text(content: str) -> Optional[str]:
    """The text of the first ``<answer>...</answer>`` (the original's split);
    None when *content* has no closed answer."""
    if "<answer>" in content and "</answer>" in content:
        return content.split("<answer>")[1].split("</answer>")[0]
    return None


def last_think(content: str) -> str:
    """The text of the last ``<think>...</think>`` of *content*, "" when none."""
    if "</think>" not in content:
        return ""
    return content.split("</think>")[-2].split("<think>")[-1].strip()


class TongyiDR_Agent(BasicAgent):
    """Tongyi-DeepResearch ReAct agent."""

    AGENT_NAME = "TongyiDR"

    def __init__(self, llm_client: BaseGenerator, retriever=None, max_iteration: int = 100, seen_top_k: int = 5,
                 verbose: bool = True) -> None:
        super().__init__(llm_client, retriever, max_iteration, seen_top_k)
        self.verbose = verbose
        # The shared forced final answer (BasicAgent: in the conversation,
        # else from the compressed evidence).
        self.inference_config = InferenceConfig(system_prompt=SYSTEM_PROMPT, format_instructions=TAG_FORMAT)

    # ── Calls ─────────────────────────────────────────────────────────────────

    def _call_server(self, messages: List[Dict[str, str]], call_kind: str = "turn") -> str:
        """One reply's text, its thinking inline (stripped, as the original's
        ``call_server``); an empty reply is sampled again, up to
        :data:`MAX_EMPTY_REPLIES` times, its logprobs not kept."""
        for attempt in range(MAX_EMPTY_REPLIES):
            kept = len(self.llm.logprob_calls)
            content = self.generator.complete(messages, strip_think=False, call_kind=call_kind).strip()
            if content:
                return content
            del self.llm.logprob_calls[kept:]
            logger.warning("Empty reply, attempt %d/%d", attempt + 1, MAX_EMPTY_REPLIES)
        raise RuntimeError(f"{MAX_EMPTY_REPLIES} empty replies in a row")

    # ── Tools ─────────────────────────────────────────────────────────────────

    def _search_text(self, query: str, docs: List[Dict[str, Any]]) -> str:
        """One search's result as the original's ``google_search_with_serp``
        writes it (title, URL when the document has one, text)."""
        if not docs:
            return f"No results found for '{query}'. Try with a more general query."
        entries = []
        for idx, doc in enumerate(docs, 1):
            link = f"({doc['url']})" if doc.get("url") else ""
            entries.append(f"{idx}. [{doc_title(doc)}]{link}\n\n{doc_text(doc, self.max_passage_tokens)}")
        return f"A Google search for '{query}' found {len(entries)} results:\n\n## Web Results\n" + "\n\n".join(entries)

    def _search(self, args: Any, question: str, think: str, iteration: int,
                reasoning_path: List[Dict[str, Any]]) -> str:
        """The search tool (the original's ``Search.call``): one query or a
        list, each searched, their results joined; the turn's searches are
        recorded as one iteration."""
        try:
            query = args["query"]
        except (KeyError, TypeError, IndexError):
            return INVALID_SEARCH_REPLY
        queries = [query] if isinstance(query, str) else query
        if not isinstance(queries, list):
            return INVALID_SEARCH_REPLY
        queries = [str(q) for q in queries]
        n_searches = len(queries)
        texts: List[str] = []
        steps: List[Dict[str, Any]] = []
        subqueries: List[str] = []
        seen_docs: List[Dict[str, Any]] = []
        for idx, q in enumerate(queries):
            sub_iter = idx if n_searches > 1 else None
            if not q.strip():
                texts.append(self._search_text(q, []))
                continue
            self._notify_progress("search", iteration)
            self._vprint(iteration, "search", q, sub_iter=sub_iter)
            try:
                docs = self.retrieve_documents(q, original_query=question, reasoning=think or None)
            except Exception as e:  # noqa: BLE001 - the query fails
                raise RetrievalFailed(f"search {q!r} failed: {e}") from e
            shown = docs[:self.seen_top_k]
            self._vprint_docs(iteration, shown, sub_iter=sub_iter)
            texts.append(self._search_text(q, shown))
            first_step = not steps
            steps.append({
                "action_type": "search",
                "think": think if first_step else "",
                "search_query": q,
                "docs": docs,
                "all_docs": docs,
                "component_doc_ids": [d.get("doc_id", "") for d in shown],
                "iteration": iteration,
                "sub_iter": sub_iter,
                "tokens": self._step_tokens() if first_step else None,
            })
            subqueries.append(q)
            seen_docs.extend(shown)
        self._record_iteration(reasoning_path, steps, subqueries, seen_docs, iteration)
        return texts[0] if isinstance(query, str) else SEARCH_SEPARATOR.join(texts)

    def _tool_reply(self, content: str, question: str, think: str, iteration: int,
                    reasoning_path: List[Dict[str, Any]]) -> str:
        """The reply to the turn's first tool call (the original's tool
        dispatch, ``custom_call_tool``)."""
        tool_call = content.split("<tool_call>")[1].split("</tool_call>")[0]
        try:
            call = json5.loads(tool_call)
            name = call.get("name", "")
            args = call.get("arguments", {})
        except Exception:  # noqa: BLE001 - the original's reply to any malformed call
            return INVALID_CALL_REPLY
        if name != "search":
            return f"Error: Tool {name} not found"
        return self._search(args, question, think, iteration, reasoning_path)

    # ── Main loop ─────────────────────────────────────────────────────────────

    def inference(self, query: str, generation_temp: float = 0.85) -> Tuple[List[Dict[str, Any]], str, int]:
        """The original's ``_run`` on *query*; *generation_temp* is not used
        (the agent's sampling settings, ``utils.models.AGENT_SAMPLING``)."""
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT + today_date()},
            {"role": "user", "content": query},
        ]
        reasoning_path: List[Dict[str, Any]] = []
        prediction = ""
        answered = False
        history_tokens = PrefixTokenCounter(TOKENIZER)
        start_time = time.time()
        self._print(f"Query: {query}")

        iteration = 0
        while iteration < self.max_iteration:
            if time.time() - start_time > TIME_LIMIT_SECONDS:
                self._print("Time limit reached (150 min)")
                self._record_step(reasoning_path, {
                    "action_type": "answer",
                    "think": "",
                    "generation": TIME_LIMIT_PREDICTION,
                    "docs": [],
                    "component_doc_ids": [],
                })
                return reasoning_path, TIME_LIMIT_PREDICTION, iteration
            iteration += 1
            self._notify_progress("think", iteration)
            content = self._call_server(messages)
            if "<tool_response>" in content:
                content = content[:content.find("<tool_response>")]
            messages.append({"role": "assistant", "content": content.strip()})
            think = last_think(content)
            self._vprint(iteration, "think", (think[:200] or "(no think)").replace("\n", "\\n"))

            if "<tool_call>" in content and "</tool_call>" in content:
                result = self._tool_reply(content, query, think, iteration, reasoning_path)
                messages.append({"role": "user", "content": "<tool_response>\n" + result + "\n</tool_response>"})

            answer = answer_text(content)
            if answer is not None:
                self._notify_progress("answer", iteration)
                self._vprint(iteration, "answer", answer[:200].replace("\n", "\\n"))
                self._record_step(reasoning_path, {
                    "iteration": iteration,
                    "action_type": "answer",
                    "think": think,
                    "generation": content,
                    "docs": [],
                    "component_doc_ids": [],
                    "tokens": self._step_tokens(),
                })
                prediction = answer
                answered = True
                break

            if count_tokens(messages, history_tokens) > MAX_CONTEXT_TOKENS:
                self._print("Context token limit reached, asking for the answer")
                messages[-1]["content"] = CONTEXT_LIMIT_MESSAGE
                forced = self._call_server(messages, call_kind="force")
                messages.append({"role": "assistant", "content": forced})
                self._record_step(reasoning_path, {
                    "iteration": iteration,
                    "action_type": "context_limit",
                    "think": CONTEXT_LIMIT_MESSAGE,
                    "generation": forced,
                    "docs": [],
                    "component_doc_ids": [],
                    "tokens": self._step_tokens(),
                })
                answer = answer_text(forced)
                return reasoning_path, answer if answer is not None else forced, iteration

        if not answered:
            self._print("Max iterations reached without answer, forcing final answer")
            forced = self._force_answer_chat_in_conversation(messages)
            if not forced:
                self._print("Retrying with compressed evidence fallback")
                forced = self._force_answer_chat_compressed(query, reasoning_path)
            if forced:
                self._record_step(reasoning_path, {
                    "action_type": "max_iter_force",
                    "think": FINAL_ANSWER_INSTRUCTION,
                    "generation": forced,
                    "docs": [],
                    "component_doc_ids": [],
                    "tokens": self._step_tokens(),
                })
            prediction = (answer_text(forced) if forced else None) or forced or "No answer found."

        num_searches = sum(1 for s in reasoning_path if s.get("action_type") == "search")
        self._print(f"Done: {iteration} iters, {len(reasoning_path)} steps, "
                    f"{num_searches} searches, answer {len(prediction)} chars")
        return reasoning_path, prediction, iteration
