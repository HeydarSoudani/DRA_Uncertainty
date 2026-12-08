"""Self-Ask model with follow-up questions.

LLM calls: the agent's endpoint (``self.generator``, an ``EndpointGenerator``:
vLLM or the API, sampling from ``utils.models.AGENT_SAMPLING``).  As the
original (ofirpress/self-ask), each step is stopped before the
``Intermediate answer:`` the model would write itself, and the final answer
after its line.
"""

import logging
import re
from pathlib import Path
from typing import Dict, List, Any, Optional


from reasoner_component import BaseGenerator

_PROMPT_DIR = Path(__file__).parent.parent / "prompts" / "selfask"
SELF_ASK_PROMPT_MULTI_HOP = (_PROMPT_DIR / "system.txt").read_text()

from deep_research_agents.prompts.selfask.user_prompt import USER_PROMPT as _SELFASK_USER_PROMPT

from .base import BasicAgent
from deep_research_agents.prompts.answer_prompts import SELFASK_FORMAT
from deep_research_agents.shared.endpoint import is_context_length_error
from utils.documents import doc_text, unique_docs

logger = logging.getLogger(__name__)


class SelfAsk_Agent(BasicAgent):
    """Self-Ask model with follow-up questions."""

    AGENT_NAME = "SelfAsk"

    def __init__(self, llm_client: BaseGenerator, retriever: Any, max_iteration: int = 100, seen_top_k: int = 5, verbose: bool = True):
        super().__init__(llm_client, retriever, max_iteration, seen_top_k)
        self.verbose = verbose
        self.system_prompt = SELF_ASK_PROMPT_MULTI_HOP
        self.user_prompt = _SELFASK_USER_PROMPT

    def documents2string(self, retrieval_result: List[Dict[str, Any]]) -> str:
        """Convert retrieval results to context string."""
        format_reference = ""
        for idx, doc_item in enumerate(retrieval_result):
            text = doc_text(doc_item, self.max_passage_tokens)
            format_reference += f"Context{idx+1}: {text}\n"
        return format_reference

    def extract_follow_up(self, text: str) -> str:
        """Extract follow-up question: the text after the first ``Follow up:``,
        up to an ``Intermediate answer:`` (the step's stop) or the end."""
        match = re.search(r'Follow up:\s*(.*?)\s*(?:\nIntermediate answer:|$)', text, re.DOTALL)
        return match.group(1).strip() if match else ""

    def extract_intermediate(self, text: str) -> str:
        """Extract intermediate answer."""
        match = re.search(r'(.*?)(?:Follow up:|So the final answer is:)', text, re.DOTALL)
        return match.group(1).strip() if match else ""

    def extract_final_answer(self, text: str) -> Optional[str]:
        """Extract final answer: the rest of the ``So the final answer is:``
        line (the forced answer's stop, ``\\n``)."""
        parts = text.split("So the final answer is: ", 1)
        if len(parts) <= 1:
            return None
        pred = parts[1].strip().split("\n", 1)[0].strip()
        pred = re.sub(r"\.?</s>", "", pred)
        pred = pred.rstrip(".?!")
        return pred

    def inference(self, question: str, generation_temp: float = 0.7) -> tuple:
        """Generate answer with Self-Ask approach.

        Returns:
            (reasoning_path, prediction): List of reasoning steps and final prediction
        """
        reasoning_path, text = [], ""

        # Initial retrieval (Iter 0: retrieval only, no think)
        search_query = question
        self._notify_progress("search", 0)
        self._vprint(0, "search", search_query)
        if self.search_tool is not None:
            cur_search_docs = self.search_tool.execute(
                search_query,
                original_query=question,
            )
        else:
            cur_search_docs = self.retrieve_documents(search_query, original_query=question)
        seen_docs_init = cur_search_docs[:self.seen_top_k]

        # seen_top_k docs are passed to the LLM; all retrieved docs go to TREC
        docs_text = self.documents2string(seen_docs_init)
        user_input_prompt = self.user_prompt.format(
            documents=docs_text,
            question=question
        )
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_input_prompt}
        ]
        step = {
            'think': '',
            'search_query': search_query,
            'docs': cur_search_docs,  # all top_k docs — used for TREC file
            'component_doc_ids': [d.get('doc_id', '') for d in cur_search_docs[:self.seen_top_k]],
            'tokens': self._step_tokens(),
        }
        self._record_iteration(reasoning_path, step, search_query, seen_docs_init, 0, seen_docs=seen_docs_init)

        output_text = ""
        for idx in range(self.max_iteration):
            iter_num = idx + 1  # +1 because initial retrieval is iter 0
            self._notify_progress("think", iter_num)
            try:
                output_text = self.generator.complete(messages)
            except Exception as e:
                if not is_context_length_error(e):
                    raise
                logger.warning(f"Iteration {iter_num} context limit: {e}")
                answer = self._force_answer_on_context_limit(
                    question, reasoning_path,
                    SELFASK_FORMAT,
                    lambda out: self.extract_final_answer(out) or (out or "").strip(),
                    generation_temp=generation_temp,
                    max_tokens=None,
                    system_prompt=self.system_prompt,
                    generator_kwargs={"stop": ["\n"]},
                )
                return reasoning_path, answer, iter_num

            if "So the final answer is:" in output_text:
                self._notify_progress("answer", iter_num)
                pred = self.extract_final_answer(output_text)
                self._vprint(iter_num, "answer", pred or output_text[:200])
                text += output_text
                break

            intermediate_ans = self.extract_intermediate(output_text)
            search_query = self.extract_follow_up(output_text)
            self._vprint(iter_num, "think", intermediate_ans or "(no intermediate)")
            if search_query:
                self._notify_progress("search", iter_num)
                self._vprint(iter_num, "follow-up", search_query)
            if search_query:
                if self.search_tool is not None:
                    cur_search_docs = self.search_tool.execute(
                        search_query,
                        original_query=question,
                        reasoning=intermediate_ans if intermediate_ans else None,
                    )
                else:
                    cur_search_docs = self.retrieve_documents(search_query, original_query=question)
            else:
                cur_search_docs = []
            seen_docs = cur_search_docs[:self.seen_top_k]
            if seen_docs:
                self._vprint_docs(iter_num, seen_docs)

            # Aggregate component-visible docs from all steps (seen_top_k per step)
            tmp_docs = [
                doc for step in reasoning_path
                for doc in step['docs'][:self.seen_top_k]
            ] + cur_search_docs[:self.seen_top_k]
            unq_tmp_doc = unique_docs(tmp_docs)

            step = {
                'think': intermediate_ans,
                'search_query': search_query,
                'docs': cur_search_docs,  # all top_k docs — used for TREC file
                'component_doc_ids': [d.get('doc_id', '') for d in cur_search_docs[:self.seen_top_k]],
                'tokens': self._step_tokens(),
            }

            if idx == 0:
                step_text = f"Follow up: {search_query}\n"
            else:
                step_text = f"{intermediate_ans}\nFollow up: {search_query}\n"
            prefill = "Intermediate answer: "

            docs_str = self.documents2string(unq_tmp_doc)
            prompt_head = self.user_prompt.format(
                documents=docs_str,
                question=question
            )
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt_head + text + step_text + prefill}
            ]
            self._record_iteration(reasoning_path, step, search_query, seen_docs, iter_num)
            text += step_text + prefill
            messages[-1]['content'] = prompt_head + text

        # If no final answer yet, generate one
        if "So the final answer is:" not in output_text:
            text += f"{output_text}.\nSo the final answer is: "

            tmp_docs = [doc for step in reasoning_path for doc in step['docs'][:self.seen_top_k]]
            unq_tmp_doc = unique_docs(tmp_docs)
            user_input_prompt = self.user_prompt.format(
                documents=self.documents2string(unq_tmp_doc),
                question=question
            ) + text
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_input_prompt}
            ]
            # The original's last call: stopped at the end of the answer line.
            output_text = self.generator.complete(messages, stop=["\n"], **self._force_call_kwargs())
            pred_answer = self.extract_final_answer(output_text) or output_text
            self._vprint(iter_num, "think", output_text or "(no thought)")
            self._vprint(iter_num, "finish", pred_answer or "(no answer)")
            self._record_step(reasoning_path, {'think': output_text, 'prediction': pred_answer})
        else:
            intermediate_ans = self.extract_intermediate(output_text)
            pred_answer = self.extract_final_answer(output_text)
            self._record_step(reasoning_path, {'iteration': iter_num, 'think': intermediate_ans, 'prediction': pred_answer})

        num_iterations = iter_num + 1 if reasoning_path else 0
        return reasoning_path, pred_answer, num_iterations
