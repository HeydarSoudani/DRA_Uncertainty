"""SearchO1 model with web search integration.

LLM calls: the agent's endpoint (``self.generator``, an ``EndpointGenerator``:
vLLM or the API, sampling from ``utils.models.AGENT_SAMPLING``).  As the
original (RUC-NLPIR/Search-o1, ``scripts/run_search_o1.py``), each turn is
stopped at ``<|end_search_query|>`` (the tag not returned: the query runs to
the reply's end), and Reason-in-Documents sends its own fixed sampling.
"""

import logging
import re
from typing import Any, Dict, List, Optional


from reasoner_component import BaseGenerator
from deep_research_agents.prompts.searcho1.prompts import (
    get_multiqa_search_o1_instruction,
    get_task_instruction_openqa,
    get_webpage_to_reasonchain_instruction,
)

from deep_research_agents.shared.endpoint import is_context_length_error
from deep_research_agents.shared.formatting import passages2string

from .base import BasicAgent
from .research import last_boxed
from deep_research_agents.prompts.answer_prompts import FINAL_ANSWER_INSTRUCTION, BOXED_FORMAT

logger = logging.getLogger(__name__)

#: Reason-in-Documents' sampling, fixed in the original
#: (``generate_webpage_to_reasonchain_batch``), no stop (an empty list: the
#: turn's stop replaced).
REASON_IN_DOCS_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.05,
                           "stop": []}


class SearchO1_Agent(BasicAgent):
    """SearchO1 model with web search integration."""

    AGENT_NAME = "SearchO1"

    def __init__(self, llm_client: BaseGenerator, retriever: Any, max_iteration: int = 100, seen_top_k: int = 5, verbose: bool = True):
        super().__init__(llm_client, retriever, max_iteration, seen_top_k)
        self.verbose = verbose
        self.BEGIN_SEARCH_QUERY = "<|begin_search_query|>"
        self.END_SEARCH_QUERY = "<|end_search_query|>"
        self.MAX_SEARCH_LIMIT = max_iteration
        self.with_reason_in_documents = True
        self.instruction = get_multiqa_search_o1_instruction()
        self.current_step_template = '\n{think}\n<|begin_search_query|>{search_query}<|end_search_query|>\n<|begin_search_result|>{search_result}<|end_search_result|>\n'

    def _rebuild_step_text(self, step):
        think = step.get("think", "")
        sq = step.get("search_query", "")
        docs = step.get("docs", [])
        is_stripped = step.get("_docs_stripped", False)

        if is_stripped:
            search_result = "(earlier search results omitted for brevity)"
        else:
            search_result = step.get("reason_in_docs") or passages2string(docs[:self.seen_top_k], self.max_passage_tokens)

        return (
            f"\n{think}\n"
            f"<|begin_search_query|>{sq}<|end_search_query|>\n"
            f"<|begin_search_result|>{search_result}<|end_search_result|>\n"
        )

    def get_reasoning_think(self, text: str) -> Optional[str]:
        """Extract reasoning before search query."""
        pattern = re.compile(rf"(.*?){re.escape(self.BEGIN_SEARCH_QUERY)}", re.DOTALL)
        matches = pattern.findall(text)
        return matches[0].strip() if matches else None

    def get_search_query(self, text: str) -> Optional[str]:
        """Extract search query: after the first begin tag, up to its end tag
        or (a turn stopped at the end tag) the reply's end."""
        pattern = re.compile(rf"{re.escape(self.BEGIN_SEARCH_QUERY)}(.*?)(?:{re.escape(self.END_SEARCH_QUERY)}|$)",
                             re.DOTALL)
        matches = pattern.findall(text)
        return matches[0].strip() if matches else None

    def get_search_results(self, text: str) -> Optional[str]:
        """Extract search results from reason-in-docs output."""
        match = re.search(r"\*\*Final Information\*\*\s*(.*)", text, re.DOTALL)
        return match.group(1).replace("\n", " ").strip() if match else None

    def get_last_think(self, text: str) -> Optional[str]:
        """Extract last thinking before boxed answer."""
        match = re.search(r"^(.*?)\\boxed\{.*?\}", text, re.DOTALL)
        return match.group(1).strip() if match else None

    def get_boxed_answer(self, text: str) -> Optional[str]:
        """Extract answer from ``\\boxed{}`` format: the last one, nested
        braces kept, else the first closed one."""
        boxed = last_boxed(text)
        if boxed is not None:
            return boxed.strip()
        match = re.search(r"\\boxed\{(.*?)\}", text)
        return match.group(1).strip() if match else None

    @staticmethod
    def forced_answer(output: Optional[str]) -> str:
        """The answer of a forced reply to a prompt that ends in
        ``\\boxed{``: a fresh reply's own last ``\\boxed{...}``, else the
        reply up to its first ``}`` (the prompt's box closed)."""
        output = output or ""
        boxed = last_boxed(output)
        return (boxed if boxed is not None else output.split("}")[0]).strip()

    def reason_in_documents(self, path: List[Dict], search_query: str, docs_text: str) -> str:
        """Extract relevant information from documents."""
        prev_reasoning = ' '.join([step.get('think', '') for step in path if 'think' in step])
        rid_input_prompt = get_webpage_to_reasonchain_instruction(prev_reasoning, search_query, docs_text)
        rid_messages = [{"role": "user", "content": rid_input_prompt}]
        # Not an agent step: its logprobs are not kept.
        rid_output_text = self.generator.complete(rid_messages, call_kind="aux", **REASON_IN_DOCS_SAMPLING)
        return self.get_search_results(rid_output_text) or docs_text

    def inference(self, question: str, generation_temp: float = 0.7) -> tuple:
        """Generate answer with SearchO1 approach.

        Returns:
            (reasoning_path, prediction): List of reasoning steps and final prediction
        """
        input_prompt = self.instruction + get_task_instruction_openqa(question)
        messages = [{"role": "user", "content": input_prompt}]

        reasoning_path = []
        context_limited = False
        for iter_idx in range(1, self.MAX_SEARCH_LIMIT + 1):
            iter_num = iter_idx
            self._notify_progress("think", iter_num)
            try:
                output_text = self.generator.complete(messages)
            except Exception as e:
                if not is_context_length_error(e):
                    raise
                logger.warning(f"Iteration {iter_num} context limit: {e}")
                context_limited = True
                self._force_answer_on_context_limit(
                    question, reasoning_path,
                    f"{BOXED_FORMAT}\n\\boxed{{",
                    self.forced_answer,
                    generation_temp=generation_temp,
                    initial_prompt=self.instruction + get_task_instruction_openqa(question),
                    answer_nudge=f"\n{FINAL_ANSWER_INSTRUCTION}\n\\boxed{{",
                )
                break

            # Check if answer is provided (contains \boxed{})
            if '\\boxed{' in output_text:
                last_think = self.get_last_think(output_text) or output_text
                pred_answer = self.get_boxed_answer(output_text)
                self._vprint(iter_num, "think", last_think or "(no think)")
                self._notify_progress("answer", iter_num)
                self._vprint(iter_num, "answer", pred_answer or "(no answer)")
                self._record_step(reasoning_path, {'iteration': iter_num, 'think': last_think, 'prediction': pred_answer})
                break

            # Extract search query
            tmp_think = self.get_reasoning_think(output_text) or ''
            tmp_think = tmp_think.replace("\n", ' ').replace("\n\n", ' ')
            tmp_query = self.get_search_query(output_text)
            if not tmp_query:
                # Neither a query nor an answer: the reply is the final
                # reasoning, kept in the prompt of the forced answer.
                final_think = output_text.strip()
                self._vprint(iter_num, "think", final_think or "(no think)")
                input_prompt += f"\n{final_think}\n"
                self._record_step(reasoning_path, {'iteration': iter_num, 'think': final_think,
                                                   'tokens': self._step_tokens()})
                break
            self._vprint(iter_num, "think", tmp_think or "(no think)")

            self._notify_progress("search", iter_num)
            self._vprint(iter_num, "search", tmp_query)
            if self.search_tool is not None:
                search_docs = self.search_tool.execute(
                    tmp_query,
                    original_query=question,
                    reasoning=tmp_think if tmp_think else None,
                )
            else:
                search_docs = self.retrieve_documents(tmp_query, original_query=question)
            # seen_top_k docs are passed to the LLM; all retrieved docs go to TREC
            docs_text = passages2string(search_docs[:self.seen_top_k], self.max_passage_tokens)

            seen_docs = search_docs[:self.seen_top_k]
            if seen_docs:
                self._vprint_docs(iter_num, seen_docs)

            step = {
                'think': tmp_think,
                'search_query': tmp_query,
                'docs': search_docs,  # all top_k docs — used for TREC file
                'component_doc_ids': [d.get('doc_id', '') for d in search_docs[:self.seen_top_k]],
                'tokens': self._step_tokens(),
            }

            # Reason in documents
            if self.with_reason_in_documents:
                rid_output_text = self.reason_in_documents(reasoning_path + [step], tmp_query, docs_text)
                step['reason_in_docs'] = rid_output_text
                self._vprint(iter_num, "reason-in-docs", rid_output_text or "(empty)")
                search_result_txt = rid_output_text
            else:
                search_result_txt = docs_text

            # Update prompt
            current_step_text = self.current_step_template.format(
                think=tmp_think,
                search_query=tmp_query,
                search_result=search_result_txt
            )
            input_prompt += current_step_text

            messages = [{"role": "user", "content": input_prompt}]
            self._record_iteration(reasoning_path, step, tmp_query, seen_docs, iter_num)

        pred_answer = reasoning_path[-1].get('prediction') if reasoning_path else None

        if not pred_answer and not context_limited:
            action_type = 'max_iter_force'
            force_input = input_prompt + f"\n{FINAL_ANSWER_INSTRUCTION}\n\\boxed{{"
            force_messages = [{"role": "user", "content": force_input}]
            force_output = self.generator.complete(force_messages, **self._force_call_kwargs())
            pred_answer = self.forced_answer(force_output)
            self._vprint(iter_num, "think", FINAL_ANSWER_INSTRUCTION)
            self._vprint(iter_num, "finish", pred_answer or "(no answer)")
            self._record_step(reasoning_path, {
                'action_type': action_type,
                'think': FINAL_ANSWER_INSTRUCTION,
                'prediction': pred_answer,
            })

        return reasoning_path, pred_answer, iter_num
