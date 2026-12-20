"""The student model: its chat prompt, weights and tokenization.

The prompt of a call is the model's chat template over the belief model's
messages with ``add_generation_prompt`` and native reasoning off, as the
inference server builds it (``reasoner_component.disable_native_thinking``:
``chat_template_kwargs.enable_thinking`` false).  A reply is followed by the
end-of-turn token: the sequence the model generates at inference.

A vision-language checkpoint (Qwen3.5) is loaded in its own class with its
vision encoder frozen and unused, so the saved weights keep the layout vLLM
loads (``--language-model-only``)."""

import contextlib
import io
import logging
import os
import shutil
from pathlib import Path
from typing import Dict, List

import torch


def visible_gpus() -> List[str]:
    """The GPUs of the job (``CUDA_VISIBLE_DEVICES``, else every one torch
    sees): stage sft trains on the first, stage rl runs one rank on each."""
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        return [g.strip() for g in env.split(",") if g.strip() and g.strip() != "-1"]
    return [str(i) for i in range(torch.cuda.device_count())]


def chat_prompt(tokenizer, messages: List[Dict[str, str]]) -> str:
    """The prompt text of *messages* as the inference server builds it."""
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def text_tokenizer(tokenizer):
    """The text tokenizer of a processor (a vision-language checkpoint's)."""
    return getattr(tokenizer, "tokenizer", tokenizer)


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


def attention_implementation() -> str:
    """``flash_attention_2`` on a GPU when the ``flash_attn`` package is
    installed (padding skipped; packed samples kept apart by their position
    ids), else ``sdpa``."""
    import importlib.util

    return "flash_attention_2" if torch.cuda.is_available() and importlib.util.find_spec("flash_attn") else "sdpa"


def load_student(path: str):
    """The student at *path* in bf16 (see the module docstring), with
    :func:`attention_implementation`."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    attn = attention_implementation()
    # Importing the model's module prints transformers' own docstring checks.
    with contextlib.redirect_stdout(io.StringIO()):
        if getattr(AutoConfig.from_pretrained(path), "vision_config", None) is None:
            return AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation=attn)
        model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, attn_implementation=attn)
    model.model.visual.requires_grad_(False)
    return model


def set_gradient_checkpointing(model, share: float) -> int:
    """Recomputes the activations of *share* of the decoder layers of *model*
    in the backward pass (0: none, 1: every one; the checkpointed ones
    evenly spread): less memory for about a third more compute per
    checkpointed layer.  Call it before the LoRA is added.  The number of
    checkpointed layers is returned."""
    model.gradient_checkpointing_disable()
    layers = list(model.get_decoder().layers)
    n = round(share * len(layers))
    if n == 0:
        return 0
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    chosen = {i * len(layers) // n for i in range(n)}
    for i, layer in enumerate(layers):
        layer.gradient_checkpointing = i in chosen
    return n


def save_adapter(model, target: Path) -> None:
    """The LoRA weights of the PEFT *model* to *target* (replaced whole, never half written)."""
    target = Path(target)
    tmp = target.with_name(target.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(str(tmp))
    shutil.rmtree(target, ignore_errors=True)
    tmp.rename(target)


def load_adapter(model, source: Path) -> None:
    """The LoRA weights saved in *source* (``save_adapter``) into the PEFT *model*."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    set_peft_model_state_dict(model, load_file(str(Path(source) / "adapter_model.safetensors")))


#: The LoRA adapter's name in PEFT.
ADAPTER_NAME = "default"
#: Parameters vLLM does not load (language_model_only) or does not have (no draft model).
NOT_SENT = ("model.visual.", "mtp.")


def merged_weights(model):
    """``(metadata, iterator)`` of the weights vLLM loads from the PEFT
    *model* (stage rl's trainer, stage sft's validation): the start weights
    plus the LoRA's (W + BA) in bf16, by checkpoint name; the vision encoder
    is not sent.  ``metadata()``: the name, shape and dtype of each;
    ``iterator()``: a fresh pass over ``(name, tensor)``, one merged tensor
    at a time."""
    base = model.get_base_model()
    entries = []
    for name, param in base.named_parameters():
        if ".lora_" in name:
            continue
        clean = name.replace(".base_layer.", ".")
        if clean.startswith(NOT_SENT):
            continue
        lora = None
        if ".base_layer." in name and name.endswith(".weight"):
            lora = base.get_submodule(name[:-len(".base_layer.weight")])
        entries.append((clean, param, lora))

    def metadata():
        return [(clean, tuple(p.shape), torch.bfloat16) for clean, p, _ in entries]

    @torch.no_grad()
    def tensors():
        for clean, p, lora in entries:
            if lora is None or ADAPTER_NAME not in getattr(lora, "lora_A", {}):
                yield clean, p.detach().to(torch.bfloat16)
            else:
                yield clean, (p.float() + lora.get_delta_weight(ADAPTER_NAME).float()).to(torch.bfloat16)

    return metadata, tensors


def load_processor(path: str):
    """The tokenizer, or the processor of a vision-language checkpoint,
    saved next to the weights (``vllm serve`` needs its files)."""
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(path)


def quiet_libraries() -> None:
    """No weight-loading bars, transformers notices or kernel messages."""
    import transformers

    transformers.utils.logging.set_verbosity_error()
    transformers.utils.logging.disable_progress_bar()
    with contextlib.suppress(ImportError):
        import tilelang  # noqa: F401  (sets its own logger to INFO on import)
    for name in ("tilelang", "fla"):
        logging.getLogger(name).setLevel(logging.WARNING)
