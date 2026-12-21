"""Stage sft: one LoRA SFT run of the student on the prepared samples.

The student (``shared.dra_student``) imitates the teacher's conversations
that passed stage samples_prepare's rules: one sequence per conversation,
the cross entropy on the agent's turns only (its reasoning and its action,
``shared.prompt``), token mean per optimizer step.  The belief blocks and
the passages are context: the student learns to act on a belief it is
shown, never to write one.

A run is named by what changes its model: the belief model its samples were
made with, then ``lr{lr}_s{seed}_ep{epochs}`` (``_q{percent}`` on a share of
the queries, ``_p{N}`` with early stopping), e.g.
``qwen3.8_27b_vllm_lr0.0001_s0_ep3`` or ``nobelief_lr0.0001_s0_ep3``, in
``{DRA_TRAINING_ROOT}/{student}/sft/runs/{run}/``:

    config.json     the run's settings and fingerprint (another one stops the stage)
    metrics.json    status, per epoch the train and validation loss, the best epoch
    train_log/steps.jsonl
    checkpoints/    the latest epoch (a stopped run resumes from it)
    final/          the merged model of the epoch with the lowest validation
                    loss (the last epoch without val samples), served by
                    dra_inference as ``{student}_sft_{run}``
    last/final/     the merged model of the last epoch, ``{student}_sft_{run}_last``

The validation loss picks the epoch; the agent's accuracy is measured after
the run, by dra_inference with the served model beside the run's belief
model.  One GPU; another learning rate or seed is another call.
"""

import math
import random
import shutil
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from training_component.common.run_files import (
    ADAPTER, BEST_ADAPTER, CHECKPOINTS, DONE, METRICS_FILE, RUN_CONFIG_FILE, RUNNING, claim, mark_failed, read_json,
    release, run_status, write_json,
)
from training_component.common.train_log import TRAIN_LOG, append_rows, drop_rows_after, log_path
from utils.models import AGENT_MODEL_TO_LLM, TRAINED_FINAL_DIR

from ..shared.config import TRAIN, VAL, RunPaths, TrainingConfig
from ..shared.train_log import SFT_STEPS
from .samples import SampleSet, load_sample_sets

TAG = "[stage sft]"
MAX_GRAD_NORM, WEIGHT_DECAY = 1.0, 0.0
#: The sft settings that do not change the model.
_NOT_IN_FINGERPRINT = {"max_tokens_per_micro_batch", "gradient_checkpointing", "logging_steps"}


@dataclass(frozen=True)
class RunSpec:
    belief: str
    learning_rate: float
    seed: int
    num_epochs: int
    query_fraction: float
    patience: Optional[int]

    @property
    def name(self) -> str:
        name = f"{self.belief}_lr{self.learning_rate:g}_s{self.seed}_ep{self.num_epochs}"
        if self.query_fraction < 1:
            name += f"_q{100 * self.query_fraction:g}"
        if self.patience is not None:
            name += f"_p{self.patience}"
        return name


def run_spec(cfg: TrainingConfig) -> RunSpec:
    sc = cfg.sft
    return RunSpec(cfg.belief_label, sc.learning_rate, sc.seed, sc.num_epochs, sc.query_fraction,
                   sc.early_stopping_patience)


def fingerprint(cfg: TrainingConfig, paths: RunPaths) -> Dict[str, Any]:
    """What the run's model depends on: the student, the teacher's samples
    (their retriever and write time), the length cap, the seed of the query
    pick (``shared.seed``, with ``sft.query_fraction`` < 1) and the sft settings."""
    stats = read_json(paths.samples_stats) or {}
    return {
        "student": cfg.shared.dra_student, "teacher": cfg.teacher, "retriever": cfg.runs.retriever,
        "max_seq_len": cfg.shared.max_seq_len, "seed": cfg.shared.seed,
        "samples_written_at": stats.get("written_at"),
        "sft": {k: v for k, v in cfg.to_dict()["sft"].items() if k not in _NOT_IN_FINGERPRINT},
    }


def check_fingerprint(run_dir, expected: Dict[str, Any]) -> None:
    saved = read_json(run_dir / RUN_CONFIG_FILE)
    if saved is None or saved.get("fingerprint") == expected:
        return
    old = saved.get("fingerprint") or {}
    changed = sorted(k for k in set(old) | set(expected) if old.get(k) != expected.get(k))
    raise SystemExit(f"{TAG} {run_dir} was trained with other settings or samples ({', '.join(changed)}): "
                     "remove that folder to train it again")


def run_sft(cfg: TrainingConfig) -> None:
    from training_component.common.student import load_processor, quiet_libraries, visible_gpus

    spec = run_spec(cfg)
    paths = RunPaths.of(cfg, cfg.shared.dra_student)
    run_dir = paths.sft_run_dir(spec.name)
    if not paths.sft_samples(TRAIN).exists():
        raise SystemExit(f"{TAG} no SFT samples in {paths.sft_samples(TRAIN)}: run the stages teacher and "
                         "samples_prepare first")
    fp = fingerprint(cfg, paths)
    check_fingerprint(run_dir, fp)
    if run_status(run_dir) == DONE and paths.sft_run_final(spec.name).exists():
        print(f"{TAG} {spec.name}: already trained ({paths.sft_run_final(spec.name)}), served as "
              f"{cfg.shared.dra_student}_sft_{spec.name}")
        return
    if not visible_gpus():
        raise SystemExit(f"{TAG} no GPU is visible: stage sft trains on one GPU")
    if not claim(run_dir):
        raise SystemExit(f"{TAG} {spec.name}: another job is training this run ({run_dir})")
    quiet_libraries()
    try:
        processor = load_processor(AGENT_MODEL_TO_LLM[cfg.shared.dra_student])
        sets = load_sample_sets(processor, paths, cfg.shared.max_seq_len, spec.query_fraction, cfg.shared.seed)
        train_run(cfg, spec, paths, processor, sets, fp)
    except BaseException as exc:
        mark_failed(run_dir, f"{type(exc).__name__}: {exc}")
        raise
    finally:
        release(run_dir)
    student = cfg.shared.dra_student
    print(f"{TAG} evaluate with dra_inference --agent-model {student}_sft_{spec.name} "
          + (f"--belief-model {cfg.shared.belief_model}" if cfg.with_belief else "(no --belief-model)")
          + f" on the val split, then --stage rl --init-model {spec.name}", flush=True)


def _epochs_without_gain(epochs: List[Dict[str, Any]]) -> int:
    losses = [e["val_loss"] for e in epochs]
    best = min(range(len(losses)), key=lambda i: (losses[i], i))
    return len(losses) - 1 - best


def train_run(cfg: TrainingConfig, spec: RunSpec, paths: RunPaths, processor, sets: Dict[str, SampleSet],
              fp: Dict[str, Any]) -> None:
    """Trains run *spec* to its ``final/`` (resumed from its latest checkpoint when there is one)."""
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import get_linear_schedule_with_warmup

    from training_component.common import batching
    from training_component.common.checkpoint import (
        accumulate_gradients, autocast, copy_adapter, device as run_device, latest_checkpoint, resume,
        save_checkpoint, save_merged,
    )
    from training_component.common.student import load_adapter, load_student, set_gradient_checkpointing, text_tokenizer

    sc, sh = cfg.sft, cfg.shared
    tag = f"[sft {spec.name}]"
    run_dir = paths.sft_run_dir(spec.name)
    train, val = sets[TRAIN].samples, sets[VAL].samples
    if not train:
        raise SystemExit(f"{tag} no train sample within shared.max_seq_len {sh.max_seq_len} tokens "
                         f"({sets[TRAIN].counts()}): raise it, or prepare more samples")
    tokenizer = text_tokenizer(processor)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    budget = sc.max_tokens_per_micro_batch or sh.max_seq_len
    lengths = [len(s["input_ids"]) for s in train]
    replies = [batching.reply_tokens(s) for s in train]
    steps_per_epoch = math.ceil(len(train) / sc.global_batch_size)
    total_steps = steps_per_epoch * sc.num_epochs
    warmup_steps = math.ceil(total_steps * sc.warmup_ratio)
    counts = {split: s.counts() for split, s in sets.items()}
    write_json(run_dir / RUN_CONFIG_FILE, {"run": spec.name, "fingerprint": fp, "config": cfg.to_dict(),
                                           "samples": counts})

    torch.manual_seed(spec.seed)
    random.seed(spec.seed)
    weights = AGENT_MODEL_TO_LLM[sh.dra_student]
    model = load_student(weights)
    checkpointed = set_gradient_checkpointing(model, sc.gradient_checkpointing)
    model = get_peft_model(model, LoraConfig(
        r=sc.lora_r, lora_alpha=sc.lora_alpha, lora_dropout=sc.lora_dropout, bias="none",
        task_type=TaskType.CAUSAL_LM, target_modules=list(sc.lora_target_modules),
    ))
    device = run_device()
    model.to(device)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=spec.learning_rate, weight_decay=WEIGHT_DECAY,
                                  fused=device.type == "cuda")
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    checkpoint = latest_checkpoint(run_dir)
    if checkpoint is not None:
        metrics = resume(checkpoint, model, optimizer, scheduler)
        done = len(metrics["epochs"])
        drop_rows_after(log_path(run_dir, SFT_STEPS), "step", done * steps_per_epoch)
        print(f"{tag} resumed after epoch {done} ({checkpoint})", flush=True)
    else:
        shutil.rmtree(run_dir / BEST_ADAPTER, ignore_errors=True)
        shutil.rmtree(run_dir / TRAIN_LOG, ignore_errors=True)
        metrics = {"run": spec.name, "learning_rate": spec.learning_rate, "seed": spec.seed,
                   "num_epochs": spec.num_epochs, "query_fraction": spec.query_fraction,
                   "early_stopping_patience": spec.patience, "status": RUNNING, "samples": counts,
                   "steps_per_epoch": steps_per_epoch, "total_steps": total_steps, "warmup_steps": warmup_steps,
                   "epochs": [], "best_epoch": None, "wall_time_s": 0.0}
    metrics["status"] = RUNNING
    write_json(run_dir / METRICS_FILE, metrics)

    trainable, total = model.get_nb_trainable_parameters()
    print("\n".join([
        f"{tag} SFT of {sh.dra_student} ({weights}) on the samples of {paths.samples_dir}",
        f"  LoRA        r {sc.lora_r}, alpha {sc.lora_alpha}, dropout {sc.lora_dropout}; "
        f"trainable {trainable / 1e6:.1f}M of {total / 1e9:.2f}B parameters",
        *(f"  {split:<11} {c['samples']} conversations ({c['too_long']} of {c['prepared']} over "
          f"{sh.max_seq_len} tokens left out); tokens mean {c['tokens_mean']}, p90 {c['tokens_p90']}, "
          f"max {c['tokens_max']}; label tokens mean {c['label_tokens_mean']}" for split, c in counts.items()),
        f"  step        {sc.global_batch_size} conversations, micro-batches of at most {budget} tokens (padded), "
        f"gradient checkpointing on {checkpointed} layers",
        f"  steps       {total_steps} ({steps_per_epoch} per epoch, {sc.num_epochs} epochs), warmup {warmup_steps}",
        f"  optimizer   AdamW lr {spec.learning_rate:g}, linear decay, seed {spec.seed}",
        "  checkpoint  the lowest validation loss" if val else "  checkpoint  the last epoch (no val sample)",
    ]), flush=True)

    @torch.no_grad()
    def val_loss() -> Optional[float]:
        if not val:
            return None
        model.eval()
        total_loss, total_tokens = 0.0, 0
        val_lengths = [len(s["input_ids"]) for s in val]
        for group in batching.micro_batches(val_lengths, range(len(val)), budget, packing=False):
            batch = batching.to_device(batching.collate([val[j] for j in group], False, pad_id), device)
            with autocast(device):
                total_loss += float(batching.loss_sums(model, batch).sum())
            total_tokens += sum(batching.reply_tokens(val[j]) for j in group)
        model.train()
        return total_loss / max(1, total_tokens)

    started = time.time()
    base_wall = metrics["wall_time_s"]
    for epoch in range(len(metrics["epochs"]), sc.num_epochs):
        epoch_loss, epoch_tokens = 0.0, 0
        steps = batching.step_batches(len(train), sc.global_batch_size, spec.seed, epoch)
        for i, step in enumerate(steps):
            n_reply = max(1, sum(replies[j] for j in step))
            optimizer.zero_grad(set_to_none=True)
            step_loss, _tokens, _per_sample = accumulate_gradients(model, train, lengths, step, n_reply, budget,
                                                                   False, pad_id, device)
            torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM)
            optimizer.step()
            scheduler.step()
            epoch_loss += step_loss
            epoch_tokens += n_reply
            global_step = epoch * steps_per_epoch + i + 1
            if global_step % sc.logging_steps == 0 or i + 1 == len(steps):
                row = {"step": global_step, "epoch": epoch + 1, "loss": step_loss / n_reply,
                       "lr": scheduler.get_last_lr()[0], "elapsed_s": round(base_wall + time.time() - started, 1)}
                append_rows(log_path(run_dir, SFT_STEPS), [row])
                print(f"{tag} step {global_step}/{total_steps} loss {row['loss']:.4f} lr {row['lr']:.2e}", flush=True)
        entry = {"epoch": epoch + 1, "train_loss": epoch_loss / max(1, epoch_tokens), "val_loss": val_loss()}
        metrics["epochs"].append(entry)
        scored = [e for e in metrics["epochs"] if e["val_loss"] is not None]
        best = min(scored, key=lambda e: (e["val_loss"], e["epoch"]))["epoch"] if scored else epoch + 1
        metrics["best_epoch"] = best
        metrics["wall_time_s"] = round(base_wall + time.time() - started, 1)
        save_checkpoint(run_dir, epoch + 1, model, optimizer, scheduler, metrics)
        if best == epoch + 1:
            copy_adapter(run_dir / CHECKPOINTS / f"epoch_{epoch + 1}", run_dir / BEST_ADAPTER)
        write_json(run_dir / METRICS_FILE, metrics)
        print(f"{tag} epoch {epoch + 1}: train loss {entry['train_loss']:.4f}, val loss "
              + (f"{entry['val_loss']:.4f}" if entry["val_loss"] is not None else "none")
              + f" (best epoch {best})", flush=True)
        if spec.patience is not None and scored and _epochs_without_gain(scored) >= spec.patience:
            print(f"{tag} early stop: {spec.patience} epoch(s) without a lower validation loss", flush=True)
            metrics["stopped_early"] = True
            break

    # The last epoch's model, then the best epoch's (both merged into the start weights).
    last_epoch = len(metrics["epochs"])
    last_adapter = run_dir / CHECKPOINTS / f"epoch_{last_epoch}"
    copy_adapter(last_adapter, paths.sft_run_last(spec.name) / ADAPTER)
    del optimizer, scheduler
    last_final, best_final = paths.sft_run_last(spec.name) / TRAINED_FINAL_DIR, paths.sft_run_final(spec.name)
    merges = [(paths.sft_run_last(spec.name) / ADAPTER, last_final)]
    if metrics["best_epoch"] != last_epoch:
        merges.append((run_dir / BEST_ADAPTER, best_final))
    for adapter, final in merges:
        fresh = get_peft_model(load_student(weights), LoraConfig(
            r=sc.lora_r, lora_alpha=sc.lora_alpha, lora_dropout=0.0, bias="none",
            task_type=TaskType.CAUSAL_LM, target_modules=list(sc.lora_target_modules)))
        load_adapter(fresh, adapter)
        save_merged(fresh.merge_and_unload(), processor, final)
        del fresh
    if metrics["best_epoch"] == last_epoch:
        # The best epoch is the last: its merged model copied, not merged again.
        tmp = best_final.with_name(best_final.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(last_final, tmp)
        shutil.rmtree(best_final, ignore_errors=True)
        tmp.rename(best_final)
    copy_adapter(run_dir / BEST_ADAPTER, run_dir / ADAPTER)
    metrics["status"] = DONE
    write_json(run_dir / METRICS_FILE, metrics)
    shutil.rmtree(run_dir / CHECKPOINTS, ignore_errors=True)
    shutil.rmtree(run_dir / BEST_ADAPTER, ignore_errors=True)
    print(f"{tag} done: best epoch {metrics['best_epoch']} merged into {paths.sft_run_final(spec.name)}, "
          f"the last epoch into {paths.sft_run_last(spec.name) / 'final'}", flush=True)
