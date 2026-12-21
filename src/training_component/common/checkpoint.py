"""The checkpoints of an SFT run and the passes of one optimizer step, for any
student: the LoRA and the trainer's state per epoch (a stopped run resumes
from the latest), the best epoch's adapter, the merged model.
"""

import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from . import batching
from .run_files import CHECKPOINTS
from .student import load_adapter, save_adapter

STATE_FILE = "trainer_state.pt"


def copy_adapter(source: Path, target: Path) -> None:
    """The adapter files of checkpoint *source* to *target* (replaced whole)."""
    tmp = target.with_name(target.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(source, tmp, ignore=shutil.ignore_patterns(STATE_FILE, f".{STATE_FILE}.tmp"))
    shutil.rmtree(target, ignore_errors=True)
    tmp.rename(target)


def save_merged(merged, processor, final: Path) -> None:
    """The merged model and its processor to *final* (replaced whole, never half written)."""
    tmp = final.with_name(final.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    final.parent.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(tmp))
    processor.save_pretrained(str(tmp))
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)


def latest_checkpoint(run_dir: Path) -> Optional[Path]:
    done = [p for p in (run_dir / CHECKPOINTS).glob("epoch_*") if (p / STATE_FILE).exists()]
    return max(done, key=lambda p: int(p.name.split("_")[1])) if done else None


def save_checkpoint(run_dir: Path, epoch: int, model, optimizer, scheduler, metrics: Dict[str, Any]) -> None:
    root = run_dir / CHECKPOINTS
    target = root / f"epoch_{epoch}"
    save_adapter(model, target)
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "python_rng": random.getstate(), "metrics": metrics}, target / f".{STATE_FILE}.tmp")
    (target / f".{STATE_FILE}.tmp").rename(target / STATE_FILE)
    for old in root.glob("epoch_*"):
        if old != target:
            shutil.rmtree(old, ignore_errors=True)


def resume(checkpoint: Path, model, optimizer, scheduler) -> Dict[str, Any]:
    load_adapter(model, checkpoint)
    state = torch.load(checkpoint / STATE_FILE, weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    random.setstate(state["python_rng"])
    return state["metrics"]


def device() -> torch.device:
    """The run's GPU (the CPU only in tests)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(device: torch.device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def accumulate_gradients(model, samples: List[Dict[str, Any]], lengths: List[int], step: List[int],
                         n_reply: int, budget: int, packing: bool, pad_id: int,
                         device: torch.device) -> Tuple[float, int, Dict[int, float]]:
    """The forward and backward passes of one optimizer step (the samples *step* of *samples*, in
    micro-batches of *budget* tokens), each micro-batch's reply loss divided by *n_reply*; its
    summed reply loss, its tokens and each sample's summed reply loss are returned."""
    step_loss, tokens, per_sample = 0.0, 0, {}
    for group in batching.micro_batches(lengths, step, budget, packing):
        batch = batching.to_device(batching.collate([samples[j] for j in group], packing, pad_id), device)
        with autocast(device):
            losses = batching.sample_loss_sums(model, batch, packing)
        loss = losses.sum()
        (loss / n_reply).backward()
        per_sample.update(zip(group, losses.detach().tolist()))
        step_loss += loss.item()
        tokens += sum(lengths[j] for j in group)
    return step_loss, tokens, per_sample
