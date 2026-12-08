"""Base class of the tag-loop agents (Search-R1, ReSearch, StepSearch)."""

import logging
from typing import Any, Dict, List, Optional

from reasoner_component import BaseGenerator
from deep_research_agents.prompts.answer_prompts import FINAL_ANSWER_INSTRUCTION, TAG_FORMAT
from deep_research_agents.shared.endpoint import is_context_length_error
from utils.documents import doc_text, doc_title
from .basic import BasicAgent

logger = logging.getLogger(__name__)


def question_with_mark(question: str) -> str:
    """*question* stripped, with "?" added when it does not end in one, as
    Search-R1 and StepSearch prepare their questions."""
    question = question.strip()
    if question and question[-1] != '?':
        question += '?'
    return question


class TagReasoningAgent(BasicAgent):
    """Base for reasoning agents using a think/search/answer tag loop.

    Covers the shared inference pattern used by SearchR1, StepSearch, and
    ReSearch.  As in their originals, the chat template is applied once and
    the model then writes one assistant reply: each turn continues it in
    place (``_continue_kwargs``), and each output is followed in it by its
    observation.  Subclasses configure prompt formatting, observations and
    answer detection via optional method overrides.

    Configuration points:
        _format_initial_prompt(question) — build the initial user prompt.
        _build_messages(input_prompt)    — wrap prompt into message list.
        _has_answer(output_text)         — detect whether output contains a final answer.
        _extract_prediction(output_text) — pull the prediction from the answer output.
        _extract_forced(output_text)     — pull the prediction from a forced answer.
        _format_docs(docs)               — the search results of an observation.
        _observation(query, results)     — the text after an output (None: the run stops).
        _system_prompt                   — optional system message (None = omit).
    """

    AGENT_NAME = "TagReasoning"

    def __init__(self, llm_client: BaseGenerator, retriever: Optional[Any] = None, max_iteration: int = 100, seen_top_k: int = 5, verbose: bool = True):
        super().__init__(llm_client, retriever, max_iteration, seen_top_k)
        self.verbose = verbose
        self._system_prompt: Optional[str] = None

    # -- Configuration points (override in subclasses) --

    def _format_initial_prompt(self, question: str) -> str:
        raise NotImplementedError

    def _build_messages(self, input_prompt: str) -> List[Dict[str, str]]:
        if self._system_prompt:
            return [
                {'role': 'system', 'content': self._system_prompt},
                {'role': 'user', 'content': input_prompt},
            ]
        return [{'role': 'user', 'content': input_prompt}]

    def _has_answer(self, output_text: str) -> bool:
        return '</answer>' in output_text

    def _extract_prediction(self, output_text: str) -> Optional[str]:
        return self.get_answer(output_text)

    def _extract_forced(self, output_text: Optional[str]) -> Optional[str]:
        """The prediction of a forced answer, written after ``<answer>``."""
        return (output_text or "").split("</answer>")[0].strip()

    def _format_docs(self, docs: List[Dict[str, Any]]) -> str:
        """Search-R1's documents: ``Doc i(Title: t) text`` lines."""
        return "".join(f"Doc {i}(Title: {doc_title(d)}) {doc_text(d, self.max_passage_tokens)}\n"
                       for i, d in enumerate(docs, start=1))

    def _observation(self, query: Optional[str], results: str) -> Optional[str]:
        """Search-R1's text after an output: the search results, or (no
        search query) the invalid-action message."""
        if query is None:
            return ("\nMy previous action is invalid. "
                    "If I want to search, I should put the query between <search> and </search>. "
                    "If I want to give the final answer, I should put the answer between <answer> and </answer>. "
                    "Let me try again.\n")
        return f"\n\n<information>{results.strip()}</information>\n\n"

    # -- Shared inference loop --

    def _generate(self, input_prompt: str, reply: str, **params: Any) -> str:
        """The model's next output after *reply*, its text so far ("": the
        reply's start), raw: thinking kept."""
        messages = self._build_messages(input_prompt)
        if reply:
            messages.append({'role': 'assistant', 'content': reply})
            params.update(self._continue_kwargs())
        return self.generator.complete(messages, strip_think=False, **params)

    def _rebuild_step_text(self, step: Dict[str, Any]) -> str:
        think = step.get("think", "")
        sq = step.get("search_query") or None
        output_text = ""
        if think:
            output_text += f"<think>{think}</think>\n"
        if sq:
            output_text += f"<search>{sq}</search>"
        if step.get("_docs_stripped", False):
            results = "(earlier search results omitted for brevity)"
        else:
            results = self._format_docs(step.get("docs", [])[:self.seen_top_k])
        return output_text + (self._observation(sq, results) or "")

    def inference(self, question: str, generation_temp: float = 0.7) -> tuple:
        input_prompt = self._format_initial_prompt(question)
        # The assistant's reply so far: every output and its observation.
        reply = ""
        force_nudge = f"\n{FINAL_ANSWER_INSTRUCTION} {TAG_FORMAT}\n<answer>"

        reasoning_path: List[Dict[str, Any]] = []
        for iter_idx in range(self.max_iteration):
            iter_num = iter_idx
            self._notify_progress("think", iter_num)
            try:
                output_text = self._generate(input_prompt, reply, temperature=generation_temp)
            except Exception as e:
                if not is_context_length_error(e):
                    raise
                logger.warning(f"Iteration {iter_num}: the context is full: {e}")
                # The reply cut to its last searches; the query's answer is
                # this call's, even when empty (the full reply no longer fits).
                prediction = self._force_answer_on_context_limit(
                    question, reasoning_path, TAG_FORMAT, self._extract_forced,
                    generation_temp=generation_temp,
                    max_tokens=self.generator.max_tokens,
                    system_prompt=self._system_prompt,
                    initial_prompt=input_prompt,
                    answer_nudge=force_nudge,
                    continue_reply=True,
                )
                return reasoning_path, prediction, iter_idx + 1

            if self._has_answer(output_text):
                one_step_think = self.get_think(output_text)
                prediction = self._extract_prediction(output_text)
                self._vprint(iter_num, "think", one_step_think or "(no think)")
                self._notify_progress("answer", iter_num)
                self._vprint(iter_num, "answer", prediction or "(no answer)")
                self._record_step(reasoning_path, {
                    'iteration': iter_num, 'think': one_step_think, 'prediction': prediction,
                    'tokens': self._step_tokens(),
                })
                break

            tmp_query = self.get_query(output_text)
            think_text = self.get_think(output_text)
            self._vprint(iter_num, "think", think_text or "(no think)")

            if tmp_query:
                self._notify_progress("search", iter_num)
                self._vprint(iter_num, "search", tmp_query)
                search_docs = self.retrieve_documents(
                    tmp_query,
                    original_query=question,
                    reasoning=think_text if think_text else None,
                )
            else:
                search_docs = []
            seen_docs = search_docs[:self.seen_top_k]
            observation = self._observation(tmp_query, self._format_docs(seen_docs))

            step = {
                'iteration': iter_num,
                'think': think_text,
                'search_query': tmp_query,
                'docs': search_docs,
                'component_doc_ids': [d.get('doc_id', '') for d in seen_docs],
                'tokens': self._step_tokens(),
            }
            self._record_iteration(reasoning_path, step, tmp_query, seen_docs, iter_num, seen_docs=seen_docs)
            if observation is None:
                reply += output_text
                break
            reply += output_text + observation

        prediction = reasoning_path[-1].get('prediction') if reasoning_path else None

        if not prediction:
            action_type = 'max_iter_force'
            force_reply = reply + force_nudge
            force_output = self._generate(input_prompt, force_reply, temperature=generation_temp,
                                          **self._force_call_kwargs())
            prediction = self._extract_forced(force_output)
            self._vprint(iter_num, "think", FINAL_ANSWER_INSTRUCTION)
            self._vprint(iter_num, "finish", prediction or "(no answer)")
            self._record_step(reasoning_path, {
                'action_type': action_type,
                'think': FINAL_ANSWER_INSTRUCTION,
                'prediction': prediction,
                'tokens': self._step_tokens(),
            })

        num_iterations = iter_idx + 1 if reasoning_path else 0
        return reasoning_path, prediction, num_iterations
