"""The uncertainty-aware deep research agent: a search loop whose every turn
ends with the belief a frozen belief model holds.

One turn of the agent is its reasoning, then one action::

    <think> ... </think>            the model's own reasoning (native thinking)
    <search>query</search>          or  <answer>answer</answer>

and after a search the environment's reply, one message::

    <tool_response>
    <observation>
    [1] title (when the document has one)
    passage text
    ...
    </observation>
    <belief_state>
    B1: It is probable that Osby addresses the town where ...
    B2: It is unknown which candidate addresses ...
    </belief_state>
    </tool_response>

The belief block is written by the belief model (*belief*:
``uncertainty_quantification.methods.belief_model.LiveBelief``, built by the
pipeline; this module imports nothing of it), which is never trained here:
only the agent's own text (reasoning and action) is the agent's.  The block
b_0 (every belief unknown) follows the question; b_t follows the observation
of search t.  Without a belief model (*belief* None) the agent is the same
loop without the block and without its section of the system prompt: the
control of the uncertainty-aware agent.

Messages.  The history is a chat: system, the question, then per turn an
assistant message (its action as ``content``, its reasoning as
``reasoning``, which both backends read back) and the environment's reply
as a user message wrapped in ``<tool_response>``.  Qwen's chat templates
take such a user message for a tool result, not for a new query, so the
reasoning of every earlier turn stays in the prompt (a plain user message
would drop it, Qwen3.5; an inline ``<think>`` in ``content`` is not read
back, Qwen3.8).

The belief model reads what the uq stage would read from the saved
trajectory (the turn's reasoning, its documents; at the end the answer
turn's reasoning and the answer), so its records (``result["belief"]``) are
those of the uq method ``belief_model`` on this trajectory.  A failed
belief call fails the query (not saved, run again on resume).

Each search step of the trajectory keeps the block it showed
(``belief_state``): the agent's training reads the turns back from the
trajectory, and a belief made again would not be the one the agent saw.
"""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from deep_research_agents.prompts.belief_dra import ANSWER_FORMAT, INVALID_ACTION, system_prompt
from deep_research_agents.shared.config import InferenceConfig
from deep_research_agents.shared.endpoint import is_context_length_error
from reasoner_component import BaseGenerator
from utils.documents import doc_text, doc_title

from .base import BasicAgent

logger = logging.getLogger(__name__)

_THINK_END = "</think>"
_ACTION = re.compile(r"<(search|answer)>(.*?)</\1>", re.DOTALL)
#: An answer cut off before its closing tag (a forced answer, an output limit).
_OPEN_ANSWER = re.compile(r"<answer>(.*)\Z", re.DOTALL)


def split_reply(text: str) -> Tuple[str, str]:
    """``(reasoning, content)`` of a reply as the generator returns it:
    the reasoning up to ``</think>``, then the content.  The agent's prompt
    opens the thinking itself (the chat template's generation prompt ends
    with ``<think>``, native reasoning on), so a reply starts inside it,
    with or without a ``<think>`` of its own (an OpenRouter reply has its
    reasoning put back inline).  A reply without ``</think>`` was cut off
    while thinking (the output limit, a stop string): all reasoning, no
    content, so no action is read out of a draft in the thinking."""
    if _THINK_END not in text:
        return text.replace("<think>", "", 1).strip(), ""
    reasoning, content = text.split(_THINK_END, 1)
    return reasoning.replace("<think>", "", 1).strip(), content.strip()


def parse_action(content: str) -> Tuple[Optional[str], str, str]:
    """``(kind, value, kept)`` of a turn's *content*: its first action
    (``search`` or ``answer``; None: none, or an empty one), the action's
    text, and the content up to the end of that action (what the history
    keeps: one action per turn)."""
    match = _ACTION.search(content)
    if match is None or not match.group(2).strip():
        return None, "", content
    return match.group(1), match.group(2).strip(), content[:match.end()]


def tool_response(text: str) -> Dict[str, str]:
    """The environment's reply to a turn: a user message wrapped in
    ``<tool_response>`` (see the module docstring)."""
    return {"role": "user", "content": f"<tool_response>\n{text}\n</tool_response>"}


def belief_block(statements: str) -> str:
    return f"<belief_state>\n{statements}\n</belief_state>"


class BeliefDRA_Agent(BasicAgent):
    """The uncertainty-aware agent (see the module docstring).

    Args:
        belief: The agent's live belief model (``start``, ``after_search``,
            ``finish``, ``records``, ``scale``); None: no belief block.
    """

    AGENT_NAME = "BeliefDRA"

    def __init__(self, llm_client: BaseGenerator, retriever: Optional[Any] = None, max_iteration: int = 100,
                 seen_top_k: int = 5, verbose: bool = True, belief: Optional[Any] = None):
        super().__init__(llm_client, retriever, max_iteration, seen_top_k)
        self.verbose = verbose
        self.belief = belief
        self.inference_config = InferenceConfig(
            system_prompt=system_prompt(belief.scale if belief is not None else None),
            format_instructions=ANSWER_FORMAT,
        )
        self._query_id: Optional[str] = None
        #: The conversation of the current query as the model was sent it,
        #: and how it ended (``answer``, or the forced answer's reason).
        self._chat: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    # The run of one query
    # ------------------------------------------------------------------

    def run_single(self, query_id: str, query_text: str, **kwargs: Any) -> Optional[Dict[str, Any]]:
        """``BasicAgent.run_single``; the query's id goes to the belief
        model (its beliefs are banked by id)."""
        self._query_id = query_id
        self._chat = None
        try:
            return super().run_single(query_id, query_text, **kwargs)
        finally:
            self._query_id = None

    def _result_extras(self) -> Dict[str, Any]:
        """The endpoint's extras, and the query's belief records."""
        extras = super()._result_extras()
        if self.belief is not None:
            extras["belief"] = self.belief.records()
        if self._chat is not None:
            # The messages as sent (system, question, then the turns: an
            # assistant message with its ``reasoning`` and one action, the
            # environment's reply), saved as ``chat/{qid}.json``: the
            # training sample of the agent's SFT.
            extras["chat"] = self._chat
        return extras

    def _question_message(self, question: str) -> Dict[str, str]:
        """The question, then the block b_0."""
        content = f"Question: {question.strip()}"
        if self.belief is not None:
            content += "\n\n" + belief_block(self.belief.start(self._query_id, question))
        return {"role": "user", "content": content}

    def _format_docs(self, docs: List[Dict[str, Any]]) -> str:
        """The passages of a search, numbered: ``[i] title`` (when the
        document has one), then its text."""
        if not docs:
            return "No documents retrieved."
        parts = []
        for i, d in enumerate(docs, start=1):
            title = doc_title(d, default="")
            parts.append(f"[{i}] {title}\n{doc_text(d, self.max_passage_tokens)}" if title
                         else f"[{i}] {doc_text(d, self.max_passage_tokens)}")
        return "\n\n".join(parts)

    def _observation(self, docs: List[Dict[str, Any]], block: Optional[str]) -> str:
        """The text after a search: the passages shown, then the belief block."""
        text = f"<observation>\n{self._format_docs(docs)}\n</observation>"
        return text if block is None else f"{text}\n{belief_block(block)}"

    def inference(self, question: str, generation_temp: float = 0.7) -> tuple:
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.inference_config.system_prompt},
            self._question_message(question),
        ]
        reasoning_path: List[Dict[str, Any]] = []
        prediction: Optional[str] = None
        forced: Optional[str] = "max_iter_force"
        iter_num = 0
        for iter_num in range(self.max_iteration):
            self._notify_progress("think", iter_num)
            try:
                output = self.generator.complete(messages, strip_think=False, temperature=generation_temp)
            except Exception as e:
                if not is_context_length_error(e):
                    raise
                logger.warning("Iteration %d: the context is full: %s", iter_num, e)
                forced = "context_limit"
                break
            think, content = split_reply(output)
            kind, value, kept = parse_action(content)
            self._vprint(iter_num, "think", think or "(no think)")
            assistant: Dict[str, Any] = {"role": "assistant", "content": kept}
            if think:
                assistant["reasoning"] = think

            if kind == "answer":
                prediction, forced = value, None
                messages.append(assistant)
                self._notify_progress("answer", iter_num)
                self._vprint(iter_num, "answer", prediction)
                self._record_step(reasoning_path, {
                    "iteration": iter_num, "think": think, "prediction": prediction, "tokens": self._step_tokens(),
                })
                break

            step: Dict[str, Any] = {"iteration": iter_num, "think": think, "search_query": value or None,
                                    "docs": [], "component_doc_ids": []}
            if kind is None:
                # No action: the turn is kept and the model writes again.
                step["tokens"] = self._step_tokens()
                self._record_iteration(reasoning_path, step, None, [], iter_num)
                messages += [assistant, tool_response(INVALID_ACTION)]
                continue

            self._notify_progress("search", iter_num)
            self._vprint(iter_num, "search", value)
            docs = self.retrieve_documents(value, original_query=question, reasoning=think or None)
            seen = docs[:self.seen_top_k]
            block = None
            if self.belief is not None:
                self._notify_progress("belief", iter_num)
                block = self.belief.after_search([value], seen, iter_num, think)
                self._vprint(iter_num, "belief", "\n" + block)
                step["belief_state"] = block
            step.update(docs=docs, component_doc_ids=[d.get("doc_id", "") for d in seen],
                        tokens=self._step_tokens())
            self._record_iteration(reasoning_path, step, value, seen, iter_num, seen_docs=seen)
            messages += [assistant, tool_response(self._observation(seen, block))]

        self._chat = {"messages": messages, "ended": forced or "answer"}
        if forced is not None:
            prediction = self._forced_answer(messages, question, reasoning_path, forced)
        if self.belief is not None:
            self._notify_progress("belief", iter_num)
            self._belief_finish(reasoning_path, prediction)
        return reasoning_path, prediction, (iter_num + 1 if reasoning_path else 0)

    def _belief_finish(self, reasoning_path: List[Dict[str, Any]], prediction: Optional[str]) -> None:
        """The belief model reads the answer turn (its final update and the
        final score of the answer: the records of the uq method).  The agent
        never reads them: a run that needs no records (a rollout of the
        agent's RL) skips the two calls."""
        self.belief.finish(reasoning_path, prediction)

    def _forced_answer(self, messages: List[Dict[str, Any]], question: str, reasoning_path: List[Dict[str, Any]],
                       action_type: str) -> str:
        """The forced final answer (the turn cap or a full context): asked
        in the conversation, else from the compressed evidence; recorded as
        an *action_type* step.  "" when both fail."""
        self._print(f"Forcing the final answer ({action_type})")
        text = self._force_answer_chat_in_conversation(list(messages))
        if not text:
            text = self._force_answer_chat_compressed(question, reasoning_path)
        answer = self._extract_forced(text)
        self._vprint(-1, "forced_answer", (answer or "(no answer)")[:300])
        self._record_step(reasoning_path, {
            "action_type": action_type, "think": self.force_instruction, "prediction": answer,
            "tokens": self._step_tokens(),
        })
        return answer

    @staticmethod
    def _extract_forced(text: Optional[str]) -> str:
        """The answer of a forced reply: its ``<answer>`` (closed or cut
        off), else its whole text without the reasoning."""
        content = split_reply(text or "")[1]
        kind, value, _ = parse_action(content)
        if kind == "answer":
            return value
        match = _OPEN_ANSWER.search(content)
        return (match.group(1) if match else content).strip()
