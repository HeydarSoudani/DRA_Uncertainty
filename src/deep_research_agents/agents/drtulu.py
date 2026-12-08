"""DR-Tulu agent: the DR-Tulu deep research algorithm on the pipeline's
endpoint and retriever.

As the original's evaluation (rl-research/dr-tulu ``agent/``:
``workflows/auto_search_sft.py`` with ``auto_search_sft.yaml``, the search
loop ``LLMToolClient._generate_with_tools_vllm`` in ``dr_agent/client.py``):

  prompt  = chat template of Qwen/Qwen3-8B (the original's tokenizer) on the
            system prompt (v20250907) and the question with its instruction,
            the generation prompt added
  WHILE no stop:
    1. the model continues the text (a text completion, each call capped at
       what is left of the 32000-token budget, at least 100), cut after its
       first tool call (</call_tool> or </call>, kept)
    2. the text is over budget, or the output has no tool call -> stop
    3. run the tool, append <tool_output><snippet id=..>..</snippet></tool_output>
  No <answer> in the text: the answer call, the same loop on the system
  prompt, the question, the text as the assistant's turn and "Now please
  generate an answer based on the search results by far.", the reply
  started with <answer>.
  Prediction: the original's ``SearchAgent.postprocess_output``.

Our changes: the loop also stops at the run's ``max_iteration`` (no
tool-call cap of 10, the shared turn cap instead); ``google_search`` runs the
pipeline's retriever (``seen_top_k`` documents, each cut to the run's
``max_passage_tokens``); snippet ids are ``<8 hex>-<index>`` as the
original's, the 8 hex characters derived from the question and the call
number instead of a random uuid; ``browse_webpage`` (a live web fetch) gets
the original's output for a tool that finds nothing.
"""

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from pydantic import BaseModel

from reasoner_component import BaseGenerator
from deep_research_agents.shared.tokenizers import PrefixTokenCounter, chat_tokenizer
from utils.documents import doc_text, doc_title

from .base import BasicAgent


# ── Local DR-Tulu artefacts ───────────────────────────────────────────────────
_PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts" / "drtulu"
#: The original's prompts, the version of its evaluation (``prompt_version``
#: v20250907), copied unchanged.
PROMPTS = yaml.safe_load((_PROMPT_DIR / "unified_tool_calling_v20250907.yaml").read_text())
SYSTEM_PROMPT = PROMPTS["system_prompt"]
#: The instruction after the question: the original's for its short-answer
#: datasets (browsecomp, simpleqa, 2wiki, ...).
QA_INSTRUCTION = PROMPTS["additional_instructions"]["exact_answer"]
#: The user turn of the original's answer call (``AnswerAgent.prompt``).
ANSWER_CALL_REQUEST = "Now please generate an answer based on the search results by far."
#: The tokenizer whose chat template builds the prompt and counts its tokens
#: (``search_agent_tokenizer_name``).
TOKENIZER = "Qwen/Qwen3-8B"
#: The tokens of the whole text (``search_agent_max_tokens``); a call gets
#: what is left, at least ``MIN_CALL_TOKENS``.
TOKEN_BUDGET = 32000
MIN_CALL_TOKENS = 100
#: The original's tool output when a tool finds nothing.
NO_RESULTS_OUTPUT = "<tool_output>No results found for the query.</tool_output>"


# ── DR-Tulu action parser (from dr-tulu/agent/dr_agent/tool_interface/tool_parsers.py) ──

class ToolCallInfo(BaseModel):
    """Metadata about a single parsed tool call."""
    content: str


class UnifiedToolCallParserV20250824:
    """Parser for <call_tool name="...">...</call_tool> and </call> closing variant."""

    def parse_call(self, text: str, tool_name: str) -> Optional[ToolCallInfo]:
        for pattern in [
            r"<call_tool\s+([^>]*?)>(.*?)</call_tool>",
            r"<call_tool\s+([^>]*?)>(.*?)</call>",
        ]:
            for match in re.finditer(pattern, text, re.DOTALL):
                attrs: Dict[str, str] = dict(re.findall(r'(\w+)="([^"]*)"', match.group(1)))
                if attrs.get("name") == tool_name:
                    return ToolCallInfo(content=match.group(2).strip())
        return None


# The original's tools, in its order (the first whose call is found runs).
# In its evaluation (``search_tool_name: serper``) snippet_search and
# google_search are the same web search: here both run the pipeline's
# retriever; browse_webpage finds nothing (``NO_RESULTS_OUTPUT``).
_SEARCH_TOOLS: Tuple[str, ...] = ("snippet_search", "google_search", "browse_webpage")


def postprocess_output(text: str) -> str:
    """The prediction in a generated text, as the original's
    ``SearchAgent.postprocess_output``: after the first ``</think>``, inside
    the first ``<answer>``, inside the first ``\\boxed{`` (to its first
    ``}``)."""
    if "</think>" in text:
        text = "".join(text.split("</think>")[1:]).strip()
    if "<answer>" in text:
        text = text.split("<answer>")[1].split("</answer>")[0].strip()
    text = text.replace("\boxed{", "\\boxed{")
    if "\\boxed{" in text:
        text = text.split("\\boxed{")[1].split("}")[0].strip()
    return text


class DrTulu_Agent(BasicAgent):
    """DR-Tulu deep research inference agent (module docstring: the loop of
    the original's evaluation)."""

    AGENT_NAME = "DrTulu"

    def __init__(self, llm_client: BaseGenerator, retriever: Optional[Any] = None, max_iteration: int = 100, seen_top_k: int = 5, verbose: bool = True) -> None:
        super().__init__(llm_client, retriever, max_iteration, seen_top_k)
        self.system_prompt: str = SYSTEM_PROMPT
        self.parser: UnifiedToolCallParserV20250824 = UnifiedToolCallParserV20250824()
        self.verbose: bool = verbose

    # ── Text ──────────────────────────────────────────────────────────────────

    def _render(self, messages: List[Dict[str, str]]) -> str:
        """*messages* through the chat template, the generation prompt added
        (the original's ``_messages_to_prompt``)."""
        return chat_tokenizer(TOKENIZER).apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # ── Tools ─────────────────────────────────────────────────────────────────

    def _execute_tool(self, tool_name: str, query: str, call_number: int,
                      reasoning: Optional[str] = None) -> Tuple[str, List[Dict[str, Any]]]:
        """Run one tool call; its ``<tool_output>`` text (the original's
        ``format_result``) and its documents."""
        if tool_name == "browse_webpage":
            return NO_RESULTS_OUTPUT, []
        docs = self.retrieve_documents(query, original_query=self._original_query, reasoning=reasoning)
        docs = docs[:self.seen_top_k]
        if not docs:
            return NO_RESULTS_OUTPUT, []
        call_id = hashlib.sha1(f"{self._original_query}\0{call_number}".encode()).hexdigest()[:8]
        parts = [f"<snippet id={call_id}-{i}>\n{self._stringify(doc)}\n</snippet>" for i, doc in enumerate(docs)]
        return f"<tool_output>{chr(10).join(parts)}</tool_output>", docs

    def _stringify(self, doc: Dict[str, Any]) -> str:
        """One document as the original's ``Document.stringify``: title, URL
        (when it has one), snippet."""
        lines = [f"Title: {doc_title(doc, default='') or 'No title available'}"]
        if doc.get("url"):
            lines.append(f"URL: {doc['url']}")
        lines.append(f"Snippet: {doc_text(doc, self.max_passage_tokens) or 'No content available'}")
        return "\n".join(lines)

    def _find_first_tool_call(self, text: str) -> Tuple[Optional[ToolCallInfo], Optional[str]]:
        """The first tool (in ``_SEARCH_TOOLS`` order) called in *text* and
        its call; (None, None) when there is none."""
        for tool_name in _SEARCH_TOOLS:
            info = self.parser.parse_call(text, tool_name)
            if info is not None:
                return info, tool_name
        return None, None

    # ── The loop ──────────────────────────────────────────────────────────────

    def _generate_with_tools(self, prompt: str, reasoning_path: List[Dict[str, Any]], generation_temp: float,
                             *, generation_prefix: str = "", forced: bool = False) -> str:
        """The original's ``_generate_with_tools_vllm`` from *prompt*: the
        generated text (after *prompt*)."""
        context = prompt
        tokens = PrefixTokenCounter(TOKENIZER)
        kind = {"call_kind": "force"} if forced else {}
        for step in range(self.max_iteration):
            self._iteration += 1
            iter_num = self._iteration
            self._notify_progress("think", iter_num)
            max_tokens = max(MIN_CALL_TOKENS, TOKEN_BUDGET - tokens.count(context))
            prefix = generation_prefix if step == 0 else ""
            context += prefix
            response = self.generator.complete_prompt(context, temperature=generation_temp,
                                                      max_tokens=max_tokens, **kind)
            context += response
            output = prefix + response
            think_match = re.search(r"<think>(.*?)</think>", output, re.DOTALL)
            think_text = think_match.group(1).strip() if think_match else ""

            over_budget = tokens.count(context) >= TOKEN_BUDGET
            tool_info, tool_name = (None, None) if over_budget else self._find_first_tool_call(output)
            if tool_info is None:
                self._notify_progress("answer", iter_num)
                self._vprint(iter_num, "think", think_text or "(no think)")
                self._vprint(iter_num, "answer" if "<answer>" in output else "stop",
                             postprocess_output(output) or "(no answer)")
                self._record_step(reasoning_path, {
                    "iteration": iter_num, "action_type": "answer", "think": think_text,
                    "generation": output, "docs": [], "component_doc_ids": [],
                    "tokens": self._step_tokens(),
                    **({"forced": True} if forced else {}),
                })
                break

            tool_query = tool_info.content
            self._notify_progress("search", iter_num)
            self._vprint(iter_num, "think", think_text or "(no think)")
            self._vprint(iter_num, f"search ({tool_name})", tool_query or "(empty)")
            self._tool_calls += 1
            tool_output, docs = self._execute_tool(tool_name, tool_query, self._tool_calls,
                                                   reasoning=think_text or None)
            context += tool_output
            step_record = {
                "action_type": "search", "think": think_text, "tool_name": tool_name,
                "search_query": tool_query, "docs": docs,
                "component_doc_ids": [d.get("doc_id", "") for d in docs],
                "tokens": self._step_tokens(),
                **({"forced": True} if forced else {}),
            }
            self._record_iteration(reasoning_path, step_record, tool_query or "", docs, iter_num, seen_docs=docs)
            if tokens.count(context) >= TOKEN_BUDGET:
                break
        return context[len(prompt):]

    def inference(self, query: str, generation_temp: float = 1.0) -> Tuple[List[Dict[str, Any]], str, int]:
        """The original's ``AutoReasonSearchWorkflow.__call__`` on *query*:
        the search loop, then the answer call when the text has no
        ``<answer>``.  Returns the trajectory, the prediction and the number
        of iterations."""
        self._original_query = query
        self._iteration = 0
        self._tool_calls = 0
        question = query + "\n\n" + QA_INSTRUCTION
        reasoning_path: List[Dict[str, Any]] = []
        self._print(f"Query: {query}")

        prompt = self._render([{"role": "system", "content": self.system_prompt},
                               {"role": "user", "content": question}])
        text = self._generate_with_tools(prompt, reasoning_path, generation_temp)

        if "<answer>" not in text:
            self._vprint(self._iteration + 1, "force-answer", "No <answer> in the text, answer call")
            answer_prompt = self._render([
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": question},
                {"role": "assistant", "content": text},
                {"role": "user", "content": ANSWER_CALL_REQUEST},
            ])
            text = self._generate_with_tools(answer_prompt, reasoning_path, generation_temp,
                                             generation_prefix="<answer>", forced=True)

        prediction = postprocess_output(text)
        num_searches = sum(1 for s in reasoning_path if s.get("action_type") == "search")
        self._print(f"Done: {len(reasoning_path)} steps, {num_searches} searches, answer {len(prediction)} chars")
        return reasoning_path, prediction, self._iteration
