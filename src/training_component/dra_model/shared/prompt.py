"""The student's prompt and tokens of the agent's conversation.

The conversation is the one the inference agent sends
(``deep_research_agents.agents.belief_dra``): system, question, then per
turn an assistant message (its ``reasoning`` and one action) and the
environment's reply (a user message wrapped in ``<tool_response>``).  The
prompt of a turn is the model's chat template over the messages before it
with ``add_generation_prompt`` and native reasoning on, the assistant
messages' reasoning passed as ``reasoning_content`` (as vLLM passes the
``reasoning`` of a request's messages): what the inference server builds.

:func:`tokenize_chat` gives one training sequence per conversation: the whole
conversation rendered once, the labels on the agent's turns only (the text
after each turn's generation prompt up to and with its end-of-turn token);
the system prompt, the question, the passages and the belief blocks are
context, never labels.  It relies on the template rendering a conversation's
start the same whatever follows (the prompt of turn k is the start of the
whole text) and stops when the template does not (:class:`TemplateError`),
e.g. one that drops the reasoning of earlier turns.
"""

from typing import Any, Dict, List, Sequence, Tuple

from training_component.common.batching import IGNORE
from training_component.common.student import text_tokenizer

Messages = List[Dict[str, Any]]


class TemplateError(ValueError):
    """The chat template does not render the conversation as the training needs."""


def template_messages(messages: Sequence[Dict[str, Any]]) -> Messages:
    """*messages* as the chat template reads them: an assistant message's
    ``reasoning`` as ``reasoning_content``."""
    out = []
    for m in messages:
        row = {"role": m["role"], "content": m.get("content") or ""}
        reasoning = m.get("reasoning") or m.get("reasoning_content")
        if m["role"] == "assistant" and reasoning:
            row["reasoning_content"] = reasoning
        out.append(row)
    return out


def render(tokenizer, messages: Sequence[Dict[str, Any]], add_generation_prompt: bool) -> str:
    """The text of *messages* (native reasoning on)."""
    return tokenizer.apply_chat_template(template_messages(messages), tokenize=False,
                                         add_generation_prompt=add_generation_prompt, enable_thinking=True)


def chat_prompt(tokenizer, messages: Sequence[Dict[str, Any]]) -> str:
    """The prompt of the agent's next turn after *messages* (the engine's
    ``chat_prompt_fn`` of stage rl)."""
    return render(tokenizer, messages, add_generation_prompt=True)


def turn_spans(tokenizer, messages: Sequence[Dict[str, Any]]) -> Tuple[str, List[Tuple[int, int]]]:
    """The whole text of *messages* and the character span of each
    assistant turn in it: from the end of the turn's generation prompt to
    the end of its end-of-turn token."""
    whole = render(tokenizer, messages, add_generation_prompt=False)
    spans = []
    for k, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prompt = render(tokenizer, messages[:k], add_generation_prompt=True)
        upto = render(tokenizer, messages[:k + 1], add_generation_prompt=False).rstrip()
        if not (upto.startswith(prompt) and whole.startswith(upto)):
            raise TemplateError(f"the chat template renders turn {k} differently once later turns follow "
                                "(it rewrites earlier turns): the conversation cannot be one training sequence")
        if len(upto) <= len(prompt):
            raise TemplateError(f"turn {k} is empty in the rendered conversation")
        spans.append((len(prompt), len(upto)))
    return whole, spans


def tokenize_chat(tokenizer, messages: Sequence[Dict[str, Any]]) -> Dict[str, List[int]]:
    """``input_ids`` of the whole conversation and ``labels`` on the agent's
    turns (module docstring)."""
    tok = text_tokenizer(tokenizer)
    whole, spans = turn_spans(tokenizer, messages)
    enc = tok(whole, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    labels = [IGNORE] * len(ids)
    s = 0
    for i, (start, _end) in enumerate(offsets):
        while s < len(spans) and start >= spans[s][1]:
            s += 1
        if s < len(spans) and spans[s][0] <= start < spans[s][1]:
            labels[i] = ids[i]
    return {"input_ids": ids, "labels": labels}
