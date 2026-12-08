"""AgentCPM-Explore agent: a port of the original's evaluation loop
(OpenBMB/AgentCPM, ``AgentCPM-Explore/AgentToLeaP/data_test_copy.py``,
``GaiaApiTest.run_test_conversation``, run as its benchmark scripts run it:
the thought returned to the model, no context manager).

LLM calls : the agent's endpoint (``EndpointGenerator``: vLLM or the API),
            the sampling settings of ``utils.models.AGENT_SAMPLING``
Retrieval : the run's search tool (``self.retrieve_documents``)

The loop as the original's: the system prompt (``prompts/cpm_explore/
system.txt``) with the tool list and the date, the question in the user
message ``Your task is to answer the user's question: ...``.  Each reply is
split into its thought (``<think>...</think>``) and its text; the history
sends an assistant turn back as ``<think>thought</think>\\n`` + text.  The
first ``<tool_call>`` of a reply is run (the original's client) and answered
in a user message ``<tool_response>\\n...\\n</tool_response>``; a reply with no
tool call ends the run when it holds an ``<answer>``, else it counts as a
no-op (at the 20th in a row, a system message asks for the answer).  The
same reply four times in a row, or a prompt past :data:`PROMPT_BUDGET`
tokens, replaces the history after the question by a summary of the
assistant turns (Discard & Summarize).  After the last turn without an
answer, a system message asks for it.  The prediction: the last
``<answer>`` of the last assistant turn (the original's scorer).

Ours, not the original's: the tool list holds ``search`` only, the one tool
the corpus serves (the original also lists ``fetch_url`` and
``PythonInterpreter``); a search shows ``seen_top_k`` documents of the
corpus (the original: Google's top 10); the summary is written by the agent's
own model (the original: a separate processor model); the turn cap is the
run's ``max_iteration`` (the original's benchmarks: 200).
"""

import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import json5

from .base import BasicAgent, RetrievalFailed
from deep_research_agents.shared.tokenizers import chat_tokenizer
from reasoner_component.base import BaseGenerator
from utils.documents import doc_text, doc_title

logger = logging.getLogger(__name__)

_PROMPT_DIR = Path(__file__).parent.parent / "prompts" / "cpm_explore"
SYSTEM_PROMPT = (_PROMPT_DIR / "system.txt").read_text(encoding="utf-8")
QUERY_TEMPLATE = "Your task is to answer the user's question: {query}"

#: The original's search tool as its tool server (FastMCP, Python 3.12)
#: describes it: the raw docstring and the argument model's schema.
SEARCH_TOOL = {"type": "function", "function": {
    "name": "search",
    "description": "\n    Google search supports parallel processing of multiple (at most 3) queries. \n"
                   "    The tool retrieves the top 10 results for each query in parallel.\n    ",
    "parameters": {"properties": {"query": {
        "description": "Array of query strings. Include multiple complementary search queries in a single call.",
        "items": {"type": "string"}, "title": "Query", "type": "array"}},
        "required": ["query"], "title": "searchArguments", "type": "object"}}}

#: The tokenizer that counts the prompt (the original's default
#: ``hf_tokenizer_path``; its benchmark scripts leave the path empty).
TOKENIZER = "Qwen/Qwen3-4B-Thinking-2507"

#: The prompt's tokens past which the history is summarized: the model's
#: context (128000) less one call's output (16384) and a margin (1024).
PROMPT_BUDGET = 128000 - 16384 - 1024

#: Assistant turns given to the summary, in tokens (``TOKEN_SOFT_LIMIT``).
SUMMARY_MATERIAL_TOKENS = 58000

MAX_CONSECUTIVE_NO_OP = 20
REPETITION_THRESHOLD = 4

NO_OP_FORCE_SYSTEM_PROMPT = (
    "You have repeatedly failed to produce a tool call or a final answer. "
    "Do NOT make any tool calls. "
    "Provide your best-guess final answer NOW, strictly wrapped in <answer></answer> tags."
)
MAX_INTERACTIONS_PROMPT = (
    "You have now reached the maximum interaction limit. "
    "You MUST stop making tool calls. "
    "Based on all the information you have gathered so far, "
    "you must synthesize and provide what you consider the most likely answer "
    "in the required format: <answer>your answer</answer>"
)
SUMMARY_SYSTEM_PROMPT = """You are an intelligent summarization assistant. Your task is to summarize all the findings and actions from the conversation history.

    Please provide a concise summary in Markdown format that includes:
    1. **Actions**: Actions taken by the agent
    2. **Results**: Results of the actions
    3. **Current Status**: What has been accomplished and what remains

    Format your response as clean Markdown without code blocks."""
SUMMARY_FAILED = "Context cleared due to token limit. Summary failed to generate properly."

_RELAXED_ANSWER = re.compile(r"(?is)(?:<answer>|<answer|answer>)(.*?)(?:</answer>|</answer|/answer>)")
_TOOL_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_THINK = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def _tokenizer() -> Any:
    """This thread's tokenizer of :data:`TOKENIZER`."""
    return chat_tokenizer(TOKENIZER, trust_remote_code=True, use_fast=True)


def count_text_tokens(text: str) -> int:
    return len(_tokenizer().encode(text, add_special_tokens=False)) if text else 0


def count_prompt_tokens(messages: List[Dict[str, Any]]) -> int:
    """The prompt of *messages* through the chat template, the generation
    prompt added (the original's ``_count_prompt_tokens``)."""
    tokenizer = _tokenizer()
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return len(tokenizer.encode(prompt, add_special_tokens=False))


def truncate_tokens(text: str, keep: int) -> str:
    """*text* cut to *keep* tokens, marked when cut (the original's
    ``truncate_text_by_tokens``)."""
    if not text or keep <= 0:
        return ""
    tokenizer = _tokenizer()
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= keep:
        return text
    return tokenizer.decode(ids[:keep], skip_special_tokens=True) + "\n...(truncated by system due to context limit)..."


# ── Replies (the original's client, ``extended_openai_client``) ─────────────

def parse_arguments(arguments: Any) -> Any:
    """A tool call's arguments (the original's ``_try_parse_tool_call_arguments``)."""
    if isinstance(arguments, dict):
        return arguments
    if not isinstance(arguments, str):
        return {}
    text = arguments.strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        if text.startswith("{") and not text.endswith("}"):
            try:
                return json.loads(text + "}")
            except json.JSONDecodeError:
                pass
        try:
            return json5.loads(text)
        except Exception:  # noqa: BLE001 - the original's last resort
            return {"query": text}


def tag_tool_call(text: str) -> Optional[Dict[str, Any]]:
    """The first ``<tool_call>{...}</tool_call>`` of *text* as a call (name,
    arguments), None when there is none or it does not parse (the original's
    ``_parse_tool_calls_from_text``; its text is kept as it is)."""
    match = _TOOL_CALL.search(text or "")
    if not match:
        return None
    block = match.group(1).strip()
    json_part = block.split("<code>", 1)[0].strip() if "<code>" in block else block
    if json_part.startswith("{") and not json_part.endswith("}"):
        json_part += "}"
    try:
        parsed = json.loads(json_part)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict) or "name" not in parsed:
        return None
    args = parsed.get("arguments", {})
    return {"name": parsed["name"], "arguments": json.dumps({} if args is None else args, ensure_ascii=False)}


def split_reply(content: str) -> Tuple[str, str, List[Dict[str, Any]]]:
    """A reply's thought, text and tool calls, as the original's client reads
    them: the first ``<think>`` block is the thought, the rest the text; the
    tool call is looked for in the text, then in the thought."""
    thought, text = "", content
    match = _THINK.search(content)
    if match:
        thought = match.group(1).strip()
        text = content.replace(match.group(0), "").strip()
    call = tag_tool_call(text) or tag_tool_call(thought)
    return thought, text, [call] if call else []


def fallback_tool_calls(text: str) -> Tuple[List[Dict[str, Any]], str]:
    """The tool call of a reply the client found none in, and its text (the
    original's three fallback strategies: a markdown code block, a
    ``<tool_call>`` block, a raw JSON object or list)."""
    json_text = ""
    stripped = text.strip()
    match = re.search(r"```(?:\w+)?\s*\n(.*?)\n\s*```", text, re.DOTALL)
    if match:
        json_text, text = match.group(1).strip(), text[:match.start()].strip()
    elif "<tool_call>" in text:
        start, end = text.find("<tool_call>"), text.rfind("</tool_call>")
        if end > start:
            json_text, text = text[start + len("<tool_call>"):end].strip(), text[:start].strip()
    elif (stripped.startswith("{") and stripped.endswith("}")) or (stripped.startswith("[") and stripped.endswith("]")):
        json_text, text = stripped, ""
    if not json_text:
        return [], text
    parsed = parse_arguments(json_text)
    if isinstance(parsed, dict) and parsed.get("name"):
        return [{"name": parsed["name"], "arguments": json.dumps(parsed.get("arguments", {}), ensure_ascii=False)}], text
    if isinstance(parsed, list):
        calls = [{"name": c.get("name", ""), "arguments": json.dumps(c.get("arguments", {}), ensure_ascii=False)}
                 for c in parsed if isinstance(c, dict)]
        return calls, text
    return [], text


def extract_last_answer(content: str) -> str:
    """The last complete answer block of *content*, its tags possibly
    malformed (the original's ``extract_last_answer``)."""
    if not content:
        return ""
    patterns = [("<answer>", "</answer>"), ("<answer>", "</answer"), ("<answer>", "/answer>"),
                ("<answer", "</answer>"), ("<answer", "</answer"), ("answer>", "</answer>"),
                ("answer>", "</answer"), ("answer>", "/answer>"), ("answer>", "answer>")]
    for start_tag, end_tag in patterns:
        search_pos = len(content)
        while search_pos > 0:
            start = content.rfind(start_tag, 0, search_pos)
            if start == -1:
                break
            inside_end = False
            for end_like in ("</answer>", "</answer", "/answer>"):
                at = content.rfind(end_like, 0, start + len(start_tag))
                if at != -1 and at <= start < at + len(end_like):
                    inside_end = True
                    break
            if inside_end:
                search_pos = start
                continue
            rest = content[start + len(start_tag):]
            end = rest.find(end_tag)
            if end != -1:
                return rest[:end].strip()
            search_pos = start
    return ""


def final_answer(text: str) -> str:
    """The scored answer of the last assistant turn: its last ``<answer>``,
    else the whole text (the original's ``extract_final_answer_advanced``)."""
    if not text or not isinstance(text, str):
        return ""
    for pattern in (r"(?is)<\s*answer\s*>(.*?)<\s*/\s*answer\s*>", r"(?is)<?\s*answer\s*>(.*?)<?\s*/?\s*answer\s*>"):
        matches = re.findall(pattern, text)
        if matches:
            return matches[-1].strip()
    return text.strip()


def signature(thought: str, text: str, calls: List[Dict[str, Any]]) -> str:
    """A reply's fingerprint (the original's ``_get_response_signature``)."""
    tc = json.dumps(sorted(({"name": c.get("name"), "arguments": c.get("arguments")} for c in calls),
                           key=lambda c: c.get("name") or ""), sort_keys=True) if calls else ""
    return f"THOUGHT:{thought or ''}|CONTENT:{text or ''}|TOOLS:{tc}"


# ═════════════════════════════════════════════════════════════════════════════

class CPMExplore(BasicAgent):
    """AgentCPM-Explore: the original's tool-calling loop."""

    AGENT_NAME = "CPM-Explore"

    def __init__(self, llm_client: BaseGenerator, retriever=None, max_iteration: int = 100, seen_top_k: int = 5,
                 verbose: bool = True) -> None:
        super().__init__(llm_client, retriever, max_iteration, seen_top_k)
        self.verbose = verbose

    # ── History ───────────────────────────────────────────────────────────────

    @staticmethod
    def _sent(history: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        """The history as it is sent: an assistant turn's thought put back
        as ``<think>...</think>`` before its text."""
        sent = []
        for msg in history:
            if msg["role"] == "assistant":
                parts = [f"<think>{msg['thought']}</think>"] if msg.get("thought") else []
                if msg.get("content"):
                    parts.append(msg["content"])
                content = "\n".join(parts) if parts else msg.get("content", "")
                sent.append({"role": "assistant", "content": content})
            else:
                sent.append({"role": msg["role"], "content": msg["content"]})
        return sent

    def _call(self, history: List[Dict[str, Any]], call_kind: str = "turn") -> Tuple[str, str, List[Dict[str, Any]]]:
        """One reply on *history*: its thought, text and tool calls."""
        content = self.generator.complete(self._sent(history), strip_think=False, call_kind=call_kind)
        return split_reply(content or "")

    def _summarize(self, history: List[Dict[str, Any]]) -> bool:
        """Replace everything after the question by a summary of the
        assistant turns (the original's ``_discard_and_summarize_history``);
        False when there is nothing to replace."""
        if len(history) <= 2:
            return False
        nodes = [{"thought": m.get("thought", "") or "", "content": m.get("content", "") or ""}
                 for m in history[2:] if m["role"] == "assistant"]

        def material(ns: List[Dict[str, str]]) -> str:
            return "\n".join(f"[Assistant Thought]: {n['thought']}\n[Assistant Content]: {n['content']}\n" for n in ns)

        def tokens(ns: List[Dict[str, str]]) -> int:
            return count_text_tokens(material(ns))

        for _ in range(20):
            if not nodes or tokens(nodes) <= SUMMARY_MATERIAL_TOKENS:
                break
            lens = [count_text_tokens(n["thought"]) for n in nodes]
            longest = max(range(len(lens)), key=lambda i: lens[i])
            if lens[longest] <= 0:
                break
            keep = max(256, lens[longest] - (tokens(nodes) - SUMMARY_MATERIAL_TOKENS + 256))
            if keep >= lens[longest]:
                break
            nodes[longest]["thought"] = truncate_tokens(nodes[longest]["thought"], keep)
        if tokens(nodes) > SUMMARY_MATERIAL_TOKENS and len(nodes) > 1:
            for i in range(1, len(nodes)):
                if tokens(nodes) <= SUMMARY_MATERIAL_TOKENS:
                    break
                nodes[i]["thought"] = "(Thought removed to save context tokens)"
        while tokens(nodes) > SUMMARY_MATERIAL_TOKENS and len(nodes) > 2:
            nodes.pop(1)

        material_text = material(nodes) if nodes else \
            "(No assistant thought/content available; context was reset due to token limit.)"
        user = (f"Please summarize the following conversation history for the task: '{history[1]['content']}'\n\n"
                f"## History (Assistant thought+content only; tools removed)\n"
                f"{material_text}\n\n"
                "Please provide a concise summary in Markdown format covering all key findings, actions, and results.")
        try:
            # The original's processor call: temperature 0, the text only;
            # not an agent step, so its logprobs are not kept.
            summary = self.generator.complete(
                [{"role": "system", "content": SUMMARY_SYSTEM_PROMPT}, {"role": "user", "content": user}],
                temperature=0.0, call_kind="aux") or "Failed to generate summary."
        except Exception as e:  # noqa: BLE001 - the original's fallback text
            logger.error("Summary generation failed: %s", e)
            summary = SUMMARY_FAILED
        del history[2:]
        history.append({"role": "assistant", "content": (
            "## Execution Summary (Context Reset)\n\n"
            f"{summary}\n\n"
            "I will now continue the task based on this summary.")})
        self._print("History replaced by its summary")
        return True

    # ── Tools ─────────────────────────────────────────────────────────────────

    def _search_text(self, query: str, docs: List[Dict[str, Any]], total: int) -> str:
        """One search's result as the original's search server writes it
        (title, URL when the document has one, text)."""
        if not docs:
            return f"No results found for '{query}'. Try with a more general query."
        entries = []
        for idx, doc in enumerate(docs, 1):
            link = f"({doc['url']})" if doc.get("url") else ""
            entry = f"{idx}. [{doc_title(doc)}]{link}"
            text = doc_text(doc, self.max_passage_tokens)
            entries.append(entry + (f"\n{text}" if text else ""))
        return (f"A Google search for '{query}' found {total:,} total results (showing top {len(entries)}):"
                f"\n\n## Web Results\n" + "\n\n".join(entries))

    def _run_tool(self, call: Dict[str, Any], question: str, thought: str, iteration: int,
                  steps: List[Dict[str, Any]], subqueries: List[str], seen_docs: List[Dict[str, Any]]) -> str:
        """The text of one tool call's ``<tool_response>``: the search's
        results (each query's, joined as the original's server joins them),
        else the error the original's tool manager returns."""
        name = call.get("name", "")
        args = parse_arguments(call.get("arguments", "{}"))
        if name != "search":
            return json.dumps({"error": f"Tool '{name}' not found", "server_id": "default"})
        query = args.get("query") if isinstance(args, dict) else None
        if isinstance(query, str):
            query = [query]
        if not isinstance(query, list) or not query:
            return json.dumps({"error": "Invalid arguments: 'query' must be a list of strings"})
        texts = []
        n_searches = len(query)
        for idx, q in enumerate(str(q) for q in query):
            sub_iter = idx if n_searches > 1 else None
            if not q.strip():
                texts.append(self._search_text(q, [], 0))
                continue
            self._notify_progress("search", iteration)
            self._vprint(iteration, "search", q, sub_iter=sub_iter)
            try:
                docs = self.retrieve_documents(q, original_query=question, reasoning=thought or None)
            except Exception as e:  # noqa: BLE001 - the query fails
                raise RetrievalFailed(f"search {q!r} failed: {e}") from e
            shown = docs[:self.seen_top_k]
            self._vprint_docs(iteration, shown, sub_iter=sub_iter)
            texts.append(self._search_text(q, shown, len(docs)))
            first_step = not steps
            steps.append({
                "action_type": "search",
                "think": thought if first_step else "",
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
        return "\n=======\n".join(texts)

    # ── Main loop ─────────────────────────────────────────────────────────────

    def inference(self, query: str, generation_temp: float = 1.0) -> Tuple[List[Dict[str, Any]], str, int]:
        """The original's ``run_test_conversation`` on *query*;
        *generation_temp* is not used (``utils.models.AGENT_SAMPLING``)."""
        tools = "<tools>\n" + json.dumps(SEARCH_TOOL, ensure_ascii=False) + "\n</tools>"
        history: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT.format(
                tools_description=tools, current_date=datetime.now().strftime("%Y-%m-%d"))},
            {"role": "user", "content": QUERY_TEMPLATE.format(query=query)},
        ]
        reasoning_path: List[Dict[str, Any]] = []
        self._print(f"Query: {query}")

        no_ops = 0
        repetitions = 0
        last_signature: Optional[str] = None
        answered = False
        iteration = 0
        while iteration < self.max_iteration:
            iteration += 1
            self._notify_progress("think", iteration)
            if count_prompt_tokens(self._sent(history)) > PROMPT_BUDGET:
                self._print("Prompt past its token budget: Discard & Summarize")
                self._summarize(history)

            thought, text, calls = self._call(history)

            current = signature(thought, text, calls)
            if current == last_signature:
                repetitions += 1
            else:
                repetitions, last_signature = 1, current
            if repetitions >= REPETITION_THRESHOLD:
                self._print(f"The same reply {repetitions} times: Discard & Summarize")
                if self._summarize(history):
                    repetitions, last_signature = 0, None
                    continue

            if not calls and text:
                calls, text = fallback_tool_calls(text)

            if not calls:
                has_answer = bool(extract_last_answer(text))
                if not has_answer and thought:
                    match = _RELAXED_ANSWER.search(thought.strip())
                    if match:
                        text = match.group(0)
                        thought = thought.replace(text, "").strip()
                history.append({"role": "assistant", "content": text, "thought": thought})
                if has_answer or extract_last_answer(text):
                    self._notify_progress("answer", iteration)
                    self._vprint(iteration, "answer", final_answer(text)[:300])
                    self._record_step(reasoning_path, {
                        "iteration": iteration,
                        "action_type": "answer",
                        "think": thought,
                        "generation": text,
                        "docs": [],
                        "component_doc_ids": [],
                    })
                    answered = True
                    break
                no_ops += 1
                self._vprint(iteration, "no-op", f"count={no_ops}")
                if no_ops >= MAX_CONSECUTIVE_NO_OP:
                    history.append({"role": "system", "content": NO_OP_FORCE_SYSTEM_PROMPT})
                    no_ops = 0
                continue

            no_ops = 0
            history.append({"role": "assistant", "content": text, "thought": thought})
            if thought:
                self._vprint(iteration, "think", thought[:300])
            steps: List[Dict[str, Any]] = []
            subqueries: List[str] = []
            seen_docs: List[Dict[str, Any]] = []
            for call in calls:
                result = self._run_tool(call, query, thought, iteration, steps, subqueries, seen_docs)
                history.append({"role": "user", "content": f"<tool_response>\n{result}\n</tool_response>"})
            self._record_iteration(reasoning_path, steps, subqueries, seen_docs, iteration)

        if not answered and not _RELAXED_ANSWER.search(history[-1].get("content") or ""):
            self._print("Turn cap reached without an answer: asking for it")
            history.append({"role": "system", "content": MAX_INTERACTIONS_PROMPT})
            thought, text, _ = self._call(history, call_kind="force")
            history.append({"role": "assistant", "content": text, "thought": thought})
            self._record_step(reasoning_path, {
                "action_type": "max_iter_force",
                "think": MAX_INTERACTIONS_PROMPT,
                "generation": text,
                "docs": [],
                "component_doc_ids": [],
            })

        last = next((m.get("content") or "" for m in reversed(history) if m["role"] == "assistant"), "")
        prediction = final_answer(last) or "No answer found."
        num_searches = sum(1 for s in reasoning_path if s.get("action_type") == "search")
        self._print(f"Done: {iteration} iters, {len(reasoning_path)} steps, "
                    f"{num_searches} searches, answer {len(prediction)} chars")
        return reasoning_path, prediction, iteration
