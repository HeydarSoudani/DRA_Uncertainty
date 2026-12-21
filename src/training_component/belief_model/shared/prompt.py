"""The belief model student's prompt and tokens of one call.

The prompt of a call is the model's chat template over the belief model's
messages with ``add_generation_prompt`` and native reasoning off, as the
inference server builds it (``reasoner_component.disable_native_thinking``:
``chat_template_kwargs.enable_thinking`` false).  A reply is followed by the
end-of-turn token: the sequence the model generates at inference.  The
rollout engine of stages sft and rl builds its prompts with
:func:`chat_prompt` (``training_component.common.engine.AsyncRolloutEngine``'s
``chat_prompt_fn``).
"""

from typing import Dict, List

from training_component.common.student import text_tokenizer


def chat_prompt(tokenizer, messages: List[Dict[str, str]]) -> str:
    """The prompt text of *messages* as the inference server builds it."""
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


_REPLY_MARK = "REPLY_MARK_7f3a"


def end_of_turn_id(tokenizer) -> int:
    """The token that closes an assistant turn in the chat template (Qwen:
    ``<|im_end|>``), the one the model ends a reply with at inference; a
    tokenizer's ``eos_token`` may be another (``<|endoftext|>``)."""
    tok = text_tokenizer(tokenizer)
    cached = getattr(tok, "_belief_end_of_turn_id", None)
    if cached is not None:
        return cached
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": "question"}, {"role": "assistant", "content": _REPLY_MARK}],
        tokenize=False, enable_thinking=False)
    if _REPLY_MARK not in text:
        raise ValueError("the chat template drops the assistant reply: no end-of-turn token found")
    ids = tok(text.split(_REPLY_MARK, 1)[1], add_special_tokens=False)["input_ids"]
    if not ids or ids[0] not in set(tok.all_special_ids):
        raise ValueError(f"the chat template closes a reply with {text.split(_REPLY_MARK, 1)[1][:20]!r}, "
                         "not a special token")
    tok._belief_end_of_turn_id = ids[0]
    return ids[0]


def tokenize_sample(tokenizer, messages: List[Dict[str, str]], completion: str) -> Dict[str, List[int]]:
    """Input ids of prompt + reply + end of turn (:func:`end_of_turn_id`),
    labels on the reply and end of turn only."""
    tok = text_tokenizer(tokenizer)
    prompt_ids = tok(chat_prompt(tokenizer, messages), add_special_tokens=False)["input_ids"]
    completion_ids = tok(completion, add_special_tokens=False)["input_ids"] + [end_of_turn_id(tokenizer)]
    return {"input_ids": prompt_ids + completion_ids, "labels": [-100] * len(prompt_ids) + completion_ids}
