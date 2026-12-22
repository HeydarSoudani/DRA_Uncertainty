"""The student model: its weights, LoRA files and tokenizer, for any
training (the prompt of a call is the training's own:
``training_component.belief_model.shared.prompt``, ``training_component.dra_model.shared.prompt``).

A vision-language checkpoint (Qwen3.5) is loaded in its own class with its
vision encoder frozen and unused, so the saved weights keep the layout vLLM
loads (``--language-model-only``)."""

import contextlib
import io
import logging
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import torch


def visible_gpus() -> List[str]:
    """The GPUs of the job (``CUDA_VISIBLE_DEVICES``, else every one torch
    sees): stage sft trains on the first, stage rl runs one rank on each."""
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        return [g.strip() for g in env.split(",") if g.strip() and g.strip() != "-1"]
    return [str(i) for i in range(torch.cuda.device_count())]


def text_tokenizer(tokenizer):
    """The text tokenizer of a processor (a vision-language checkpoint's)."""
    return getattr(tokenizer, "tokenizer", tokenizer)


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


#: The GPU memory (GB) from which half of the layers may keep their
#: activations: measured 76 GB (Qwen3.5-4B, 16384 tokens per pass, H100),
#: 32 GB with every layer checkpointed (32768 tokens per pass).
HALF_CHECKPOINTED_GPU_GB = 80.0


def gpu_total_gb() -> Optional[float]:
    """The memory (GB) of this process's current GPU; None without one."""
    return torch.cuda.mem_get_info()[1] / 1e9 if torch.cuda.is_available() else None


def checkpointing_share(share: Optional[float], gpu_gb: Optional[float]) -> float:
    """The share of the decoder layers to checkpoint: *share* when set, else
    by the GPU's memory *gpu_gb*: half on one of
    :data:`HALF_CHECKPOINTED_GPU_GB` or more (an H100), every layer on a
    smaller or unknown one (a 40 GB A100).  The gradients are the same."""
    if share is not None:
        return share
    return 0.5 if gpu_gb is not None and gpu_gb >= HALF_CHECKPOINTED_GPU_GB else 1.0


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
