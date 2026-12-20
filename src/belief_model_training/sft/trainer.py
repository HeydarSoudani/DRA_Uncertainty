"""One SFT run: LoRA on one GPU, then merged.

The loop is plain PyTorch with the settings of HF Trainer's defaults
(AdamW, betas 0.9 / 0.999, no weight decay, linear decay after a linear
warmup, gradient norm clipped at 1.0, bf16 autocast): an optimizer step is
``sft.global_batch_size`` samples split into token-budget micro-batches
(``batching``), the loss the token mean over the step's reply tokens.

After every epoch: the validation loss per task (token mean over the task's
val samples; their mean ``val_mean_loss``, each task weighing the same) and
per dataset and task, the score check on the val score samples
(``score_check``: the student's words against y; also before training,
epoch 0; logged only), the validation chains (``shared.validation``: the
student's own chains on the val RL episodes, at most
``sft.val_max_episodes``, their scores against y, the uptake of their
updates; also before training, epoch 0, the base student's), the adapter
of the best epoch so far (``best_adapter/``), and a checkpoint (adapter,
optimizer, scheduler, random states; only the latest kept) that a later
job resumes from.  The best epoch is the best on ``sft.select_metric``
(``shared.config.SELECT_METRICS``: a metric of the validation chains, by
default ``auroc``, the mean per-dataset AUROC of s_T; or
``val_mean_loss``); on a tie the epoch with the lower Brier score of s_T
wins (a tie there too keeps the earlier epoch), and an epoch without
the metric is the best only while no epoch has it.  Without
``sft.early_stopping_patience`` (null) every one of ``sft.num_epochs``
epochs trains; with it set, the run stops after that many epochs in a row
without a better ``sft.select_metric`` (the learning-rate schedule still
spans ``sft.num_epochs``; without the metric it never stops early).  At
the end two models are kept: the best epoch's adapter (without the
metric: the last epoch's) is merged
into ``final/`` and kept as ``adapter/``, and the adapter of the last epoch
trained is merged into ``last/final/`` and kept as ``last/adapter/`` (when
the last epoch is the best one, ``last/`` holds links to the best epoch's
folders, not a second copy); the run is then done, and its checkpoints
removed.  A loss that is not finite stops the run (marked failed).

Files of a run (``{student}/sft/runs/{name}/``): ``config.json`` (the
fingerprint, the settings, the stats of stage samples_prepare), ``metrics.json`` (status,
per epoch the train loss (and per task), the validation loss per task and
per dataset, the score check, the validation chains' metrics
(``rollout``) and their seconds; the score check and the chains' metrics
before training (``score_check_start``, ``rollout_start``), the selection
metric, best and last epoch, sample and reply-token counts per task, tokens per
second, peak memory, wall time), ``train_log/`` (``steps.jsonl``: one row
per logged step, written as it trains; ``val_scores.jsonl``: one row per
val score sample and check; ``val_chains.jsonl``: one row per validation
chain and epoch; ``val_chain_samples.jsonl``: a few fixed chains in full
per epoch; ``shared.train_log``), ``adapter/``,
``final/``, ``last/``.  A resumed run drops the rows of ``train_log/`` after its
checkpoint.

Its lines: one every ``sft.logging_steps`` steps (epoch, step and share of
the run, elapsed time and ETA of this job, the step's loss and its moving
average, learning rate, gradient norm, tokens per second, peak memory), a
progress line per quarter of each validation and of each validation's
chains, one per validation's metrics, one per epoch, checkpoint and merge,
each with its time.
"""

import copy
import math
import random
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from tqdm import tqdm

from data_component.training_runs.runs import DocumentStore, Episode
from utils.models import TRAINED_FINAL_DIR, sft_last_served_name, student_weights
from utils.progress import StepBar, elapsed_eta

from ..samples_prepare.run import load_selected_episodes
from ..samples_prepare.sample_files import read_sft_samples
from ..shared import validation
from ..shared.chain import SCORE
from ..shared.config import SELECT_METRICS, SFT_TASKS, TRAIN, VAL, RunPaths, TrainingConfig
from ..shared.student import (
    load_adapter, load_student, save_adapter, set_gradient_checkpointing, text_tokenizer, tokenize_sample,
)
from ..shared.train_log import (
    SFT_EPOCH_FILES, SFT_STEPS, SFT_VAL_CHAIN_SAMPLES, SFT_VAL_CHAINS, SFT_VAL_SCORES, TRAIN_LOG, append_rows,
    drop_rows_after, log_path,
)
from . import batching, score_check
from .runs import (
    ADAPTER, BEST_ADAPTER, CHECKPOINTS, DONE, METRICS_FILE, RUN_CONFIG_FILE, RUNNING, RunSpec, remove_leftovers,
    select_queries, write_json,
)

_STATE_FILE = "trainer_state.pt"
#: HF Trainer's defaults.
MAX_GRAD_NORM, WEIGHT_DECAY = 1.0, 0.0
#: Smoothing of the logged train loss (exponential moving average over the steps; the weight of the newest).
LOSS_EMA = 0.1
#: Validation: a line each time this share of its micro-batches is done (off a terminal).
VAL_REPORT_EVERY = 0.25


# ── Samples ─────────────────────────────────────────────────────────────────

@dataclass
class SampleSets:
    """The tokenized samples of the stage: per task, the train and val ones
    and the number dropped as longer than ``shared.max_seq_len``; ``queries``:
    per set and dataset, the queries used and those of the prepared file
    (fewer used with ``sft.query_fraction`` below 1)."""
    train: Dict[str, List[Dict[str, List[int]]]] = field(default_factory=dict)
    val: Dict[str, List[Dict[str, List[int]]]] = field(default_factory=dict)
    dropped: Dict[str, Dict[str, int]] = field(default_factory=dict)
    queries: Dict[str, Dict[str, Dict[str, int]]] = field(default_factory=dict)

    def train_list(self, task_repeat: Dict[str, int]) -> List[Dict[str, List[int]]]:
        return [s for task in SFT_TASKS for s in self.train.get(task, []) * task_repeat.get(task, 1)]

    def counts(self) -> Dict[str, Any]:
        """Samples, dropped samples and reply tokens per set and task."""
        return {name: {task: {"samples": len(samples.get(task, [])), "dropped": self.dropped[name].get(task, 0),
                              "reply_tokens": sum(batching.reply_tokens(s) for s in samples.get(task, [])),
                              "tokens": sum(len(s["input_ids"]) for s in samples.get(task, []))}
                       for task in SFT_TASKS}
                for name, samples in (("train", self.train), ("val", self.val))}


def load_sample_sets(processor, paths: RunPaths, max_length: int, query_fraction: float = 1.0,
                     seed: int = 0) -> SampleSets:
    """The prepared samples (``sft_samples/{train,val}.jsonl``), tokenized as the inference server prompts;
    with *query_fraction* below 1 those of that share of each set's queries (``select_queries``, *seed*).
    A sample keeps its task, dataset, qid, agent and y (the logs per task and dataset); a val score
    sample also its reply and the teacher's word (``score_check``)."""
    rows = []
    sets = SampleSets(dropped={"train": {}, "val": {}})
    for name in (TRAIN, VAL):   # the splits are the sets
        if not paths.sft_samples(name).exists():
            continue
        of_set = read_sft_samples(paths.sft_samples(name))
        used = select_queries(of_set, query_fraction, seed)
        total = select_queries(of_set, 1.0, seed)
        sets.queries[name] = {d: {"used": len(used[d]), "of": len(total[d])} for d in total}
        keep = {(d, q) for d, ids in used.items() for q in ids}
        rows += [(name, r) for r in of_set if (r["dataset"], r["qid"]) in keep]
    for name, row in rows:
        sample = tokenize_sample(processor, row["messages"], row["completion"])
        if len(sample["input_ids"]) > max_length:
            sets.dropped[name][row["task"]] = sets.dropped[name].get(row["task"], 0) + 1
            continue
        sample.update({k: row.get(k) for k in ("task", "dataset", "qid", "agent_model", "y")})
        if name == "val" and row["task"] == SCORE:
            sample.update(completion=row["completion"], wep=row.get("wep"))
        getattr(sets, name).setdefault(row["task"], []).append(sample)
    return sets


def describe_counts(sets: SampleSets, path: Path) -> str:
    """The train reply tokens per task and their share of the loss (``sft.task_repeat`` 1), written to *path*."""
    counts = sets.counts()["train"]
    total = sum(c["reply_tokens"] for c in counts.values()) or 1
    return "[stage sft] train samples (" + str(path) + "): " + "; ".join(
        f"{task} {c['samples']} samples, {c['reply_tokens']} reply tokens ({100 * c['reply_tokens'] / total:.0f}% "
        f"of the loss at repeat 1)" for task, c in counts.items())


def describe(sets: SampleSets, max_length: int, task_repeat: Dict[str, int]) -> List[str]:
    lines = []
    for name, samples in (("train", sets.train), ("val", sets.val)):
        per_dataset = sets.queries.get(name, {})
        if per_dataset:
            used, of = (sum(c[k] for c in per_dataset.values()) for k in ("used", "of"))
            lines.append(f"  {name} queries {used} of {of} (" + ", ".join(
                f"{d} {c['used']}" + (f" of {c['of']}" if c["used"] < c["of"] else "")
                for d, c in per_dataset.items()) + ")")
        for task in SFT_TASKS:
            group = samples.get(task, [])
            dropped = sets.dropped[name].get(task, 0)
            if not group:
                lines.append(f"  {name} {task:<7} 0 ({dropped} longer than {max_length} tokens dropped)")
                continue
            lengths = [len(s["input_ids"]) for s in group]
            replies = [batching.reply_tokens(s) for s in group]
            repeat = task_repeat.get(task, 1) if name == "train" else 1
            lines.append(f"  {name} {task:<7} {len(group)} ({dropped} dropped); tokens mean "
                         f"{sum(lengths) / len(group):.0f}, max {max(lengths)}; reply tokens mean "
                         f"{sum(replies) / len(group):.0f}, total {sum(replies)}"
                         + (f"; used {repeat}x per epoch" if repeat > 1 else ""))
    return lines


# ── Checkpoints ─────────────────────────────────────────────────────────────

def _copy_adapter(source: Path, target: Path) -> None:
    """The adapter files of checkpoint *source* to *target* (replaced whole)."""
    tmp = target.with_name(target.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(source, tmp, ignore=shutil.ignore_patterns(_STATE_FILE, f".{_STATE_FILE}.tmp"))
    shutil.rmtree(target, ignore_errors=True)
    tmp.rename(target)


def _save_merged(merged, processor, final: Path) -> None:
    """The merged model and its processor to *final* (replaced whole, never half written)."""
    tmp = final.with_name(final.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    final.parent.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(tmp))
    processor.save_pretrained(str(tmp))
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)


def _latest_checkpoint(run_dir: Path) -> Optional[Path]:
    done = [p for p in (run_dir / CHECKPOINTS).glob("epoch_*") if (p / _STATE_FILE).exists()]
    return max(done, key=lambda p: int(p.name.split("_")[1])) if done else None


def _save_checkpoint(run_dir: Path, epoch: int, model, optimizer, scheduler, metrics: Dict[str, Any]) -> None:
    root = run_dir / CHECKPOINTS
    target = root / f"epoch_{epoch}"
    save_adapter(model, target)
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "python_rng": random.getstate(), "metrics": metrics}, target / f".{_STATE_FILE}.tmp")
    (target / f".{_STATE_FILE}.tmp").rename(target / _STATE_FILE)
    for old in root.glob("epoch_*"):
        if old != target:
            shutil.rmtree(old, ignore_errors=True)


def _resume(checkpoint: Path, model, optimizer, scheduler) -> Dict[str, Any]:
    load_adapter(model, checkpoint)
    state = torch.load(checkpoint / _STATE_FILE, weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    random.setstate(state["python_rng"])
    return state["metrics"]


# ── Loop ────────────────────────────────────────────────────────────────────

def _device() -> torch.device:
    """The run's GPU (the CPU only in tests)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _autocast(device: torch.device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def _token_means(losses: Dict[Any, float], tokens: Dict[Any, int]) -> Dict[Any, float]:
    return {k: losses[k] / max(1, tokens[k]) for k in losses}


def _num(value: Optional[float], fmt: str = ".3f") -> str:
    return "-" if value is None else format(value, fmt)


@torch.no_grad()
def evaluate(model, val: Dict[str, List[Dict[str, Any]]], budget: int, packing: bool,
             pad_id: int, desc: str = "[sft] validation") -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    """The token-mean reply loss of each task's val samples, and of each
    dataset's per task, under a progress bar *desc*."""
    device = next(model.parameters()).device
    groups = {task: list(batching.micro_batches([len(s["input_ids"]) for s in samples], range(len(samples)),
                                                budget, packing))
              for task, samples in val.items()}
    model.eval()
    losses: Dict[str, float] = {}
    by_dataset: Dict[str, Dict[str, float]] = {}
    try:
        with StepBar(sum(len(g) for g in groups.values()), desc, unit="batch",
                     report_every=VAL_REPORT_EVERY) as bar:
            for task, samples in val.items():
                sums: Dict[str, float] = {}
                for group in groups[task]:
                    batch = batching.to_device(batching.collate([samples[i] for i in group], packing, pad_id),
                                               device)
                    with _autocast(device):
                        per_sample = batching.sample_loss_sums(model, batch, packing).tolist()
                    for i, loss in zip(group, per_sample):
                        d = samples[i].get("dataset")
                        sums[d] = sums.get(d, 0.0) + loss
                    bar.update()
                tokens: Dict[str, int] = {}
                for s in samples:
                    tokens[s.get("dataset")] = tokens.get(s.get("dataset"), 0) + batching.reply_tokens(s)
                losses[task] = sum(sums.values()) / max(1, sum(tokens.values()))
                for d, loss in _token_means(sums, tokens).items():
                    by_dataset.setdefault(d, {})[task] = loss
    finally:
        model.train()
    return losses, dict(sorted(by_dataset.items()))


class _Progress:
    """The run's progress in its lines: the smoothed train loss, the elapsed
    time and ETA (at this job's rate: the steps it trained, its validations
    and checkpoints included)."""

    def __init__(self, total_steps: int, start_step: int) -> None:
        self.total_steps = total_steps
        self.start_step = self.step = start_step
        self.loss_ema: Optional[float] = None
        self.start = time.time()

    def elapsed(self) -> float:
        return time.time() - self.start

    def timing(self) -> str:
        """``elapsed<ETA`` of this job's part of the run."""
        return elapsed_eta(self.elapsed(), self.step - self.start_step, self.total_steps - self.start_step)

    def train_step(self, step: int, loss: float) -> None:
        self.step = step
        self.loss_ema = loss if self.loss_ema is None else (1 - LOSS_EMA) * self.loss_ema + LOSS_EMA * loss


def accumulate_gradients(model, samples: List[Dict[str, Any]], lengths: List[int], step: List[int],
                         n_reply: int, budget: int, packing: bool, pad_id: int,
                         device: torch.device) -> Tuple[float, int, Dict[int, float]]:
    """The forward and backward passes of one optimizer step (the samples *step* of *samples*, in
    micro-batches of *budget* tokens), each micro-batch's reply loss divided by *n_reply*; its
    summed reply loss, its tokens and each sample's summed reply loss are returned."""
    step_loss, tokens, per_sample = 0.0, 0, {}
    for group in batching.micro_batches(lengths, step, budget, packing):
        batch = batching.to_device(batching.collate([samples[j] for j in group], packing, pad_id), device)
        with _autocast(device):
            losses = batching.sample_loss_sums(model, batch, packing)
        loss = losses.sum()
        (loss / n_reply).backward()
        per_sample.update(zip(group, losses.detach().tolist()))
        step_loss += loss.item()
        tokens += sum(lengths[j] for j in group)
    return step_loss, tokens, per_sample


def _default_engine(weights: str, cfg: TrainingConfig):
    """The vLLM engine of a validation's chains: the start weights (the trained ones are sent after it
    starts), ``sft.val_vllm_gpu_memory_utilization`` of the GPU, stage rl's engine settings."""
    from ..rl.rollout import AsyncRolloutEngine

    return AsyncRolloutEngine(weights, gpu_memory_utilization=cfg.sft.val_vllm_gpu_memory_utilization,
                              max_model_len=cfg.shared.max_seq_len, max_num_seqs=cfg.rl.vllm_max_num_seqs,
                              enable_prefix_caching=cfg.rl.vllm_enable_prefix_caching, seed=cfg.shared.seed)


def _count_by_dataset(episodes: List[Episode]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for ep in episodes:
        out[ep.dataset] = out.get(ep.dataset, 0) + 1
    return dict(sorted(out.items()))


def selection_metrics(entry: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """What an epoch's *entry* is selected on (``sft.select_metric``, ``validation.improved``): the
    metrics of its validation chains (``rollout``) and its ``val_mean_loss``; None without an entry."""
    if entry is None:
        return None
    return {**(entry.get("rollout") or {}), "val_mean_loss": entry.get("val_mean_loss")}


def best_entry(metrics: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The entry of the run's best epoch so far (None: no epoch yet)."""
    return next((e for e in metrics["epochs"] if e["epoch"] == metrics["best_epoch"]), None)


def val_episodes(cfg: TrainingConfig, paths: RunPaths, spec: RunSpec, tag: str) -> List[Episode]:
    """The episodes of the validation chains (``sft.val_max_episodes``; none at 0): the val RL episodes
    of stage samples_prepare, with ``sft.query_fraction`` below 1 the same share of each dataset's
    queries (``select_queries``), in a seeded order, the first ``sft.val_max_episodes`` (null = all)."""
    sc, sh = cfg.sft, cfg.shared
    if sc.val_max_episodes == 0:
        return []
    episodes = load_selected_episodes(cfg, paths, VAL, tag=f"{tag} validation chains")
    queries = None
    if spec.query_fraction < 1:
        queries = select_queries([{"dataset": ep.dataset, "qid": ep.qid} for ep in episodes],
                                 spec.query_fraction, sh.seed)
    return validation.pick_episodes(episodes, sh.seed, sc.val_max_episodes, queries)


def _epochs_without_gain(metrics: Dict[str, Any]) -> int:
    """Epochs trained since the best one (0 without validation: every epoch counts as the best)."""
    if not metrics["epochs"] or metrics["best_epoch"] is None:
        return 0
    return len(metrics["epochs"]) - metrics["best_epoch"]


def _peak_memory_gb(device: torch.device) -> Optional[float]:
    return torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None


def train_run(cfg: TrainingConfig, spec: RunSpec, paths: RunPaths, processor, sets: SampleSets,
              fp: Dict[str, Any], samples_stats: Dict[str, Any],
              engine_factory: Optional[Callable[[str, TrainingConfig], Any]] = None) -> None:
    """Trains run *spec* to its ``final/`` (resumed from its latest checkpoint when there is one);
    *engine_factory* (the start weights, the config): the engine of the validation chains (None:
    vLLM's, ``_default_engine``)."""
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import get_linear_schedule_with_warmup

    sc, sh = cfg.sft, cfg.shared
    tag = f"[sft {spec.name}]"
    run_dir = paths.sft_run_dir(spec.name)
    tokenizer = text_tokenizer(processor)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    budget = sc.max_tokens_per_micro_batch or sh.max_seq_len
    train = sets.train_list(sc.task_repeat)
    if not train:
        raise SystemExit(f"{tag} no train sample in {paths.sft_samples(TRAIN)}: run the stages generate "
                         "(create_training_data.py) and teacher on the train and val splits, then samples_prepare")
    val = {task: samples for task, samples in sets.val.items() if samples}
    metric = sc.select_metric
    chain_episodes = val_episodes(cfg, paths, spec, tag)
    if metric != "val_mean_loss" and not chain_episodes:
        raise SystemExit(f"{tag} sft.select_metric {metric} is a metric of the validation chains, but there is no "
                         f"val RL episode ({paths.rl_episodes(VAL)}): run samples_prepare on the val split, or set "
                         "sft.select_metric val_mean_loss")
    sample_keys = {ep.key for ep in chain_episodes[:validation.SAMPLE_EPISODES]}
    lengths = [len(s["input_ids"]) for s in train]
    replies = [batching.reply_tokens(s) for s in train]
    steps_per_epoch = math.ceil(len(train) / sc.global_batch_size)
    total_steps = steps_per_epoch * sc.num_epochs
    warmup_steps = math.ceil(total_steps * sc.warmup_ratio)

    write_json(run_dir / RUN_CONFIG_FILE, {"run": spec.name, "fingerprint": fp, "config": cfg.to_dict(),
                                           "queries": sets.queries, "samples_prepare": samples_stats})
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)
    weights = student_weights(sh.belief_student)
    store = DocumentStore()
    model = load_student(weights)
    checkpointed = set_gradient_checkpointing(model, sc.gradient_checkpointing)
    model = get_peft_model(model, LoraConfig(
        r=sc.lora_r, lora_alpha=sc.lora_alpha, lora_dropout=sc.lora_dropout, bias="none",
        task_type=TaskType.CAUSAL_LM, target_modules=list(sc.lora_target_modules),
    ))
    device = _device()
    model.to(device)
    model.train()
    if sc.packing:
        patched = batching.enable_packing(model)
        if not patched and any("GatedDeltaNet" in type(m).__name__ for m in model.modules()):
            raise SystemExit(f"{tag} packing: no causal_conv1d_fn found to run per sample in the Gated DeltaNet "
                             "layers (another transformers version?), so packed samples would see each other: "
                             "set sft.packing false")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=spec.learning_rate, weight_decay=WEIGHT_DECAY,
                                  fused=device.type == "cuda")
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    checkpoint = _latest_checkpoint(run_dir)
    if checkpoint is not None:
        metrics = _resume(checkpoint, model, optimizer, scheduler)
        if metrics["best_epoch"] == len(metrics["epochs"]):
            # The job may have stopped between the checkpoint and the copy of its adapter.
            _copy_adapter(checkpoint, run_dir / BEST_ADAPTER)
        # The rows after the checkpoint are written again; a checkpoint of a run that kept its steps in
        # metrics.json (``log``) hands them to steps.jsonl.
        done = len(metrics["epochs"])
        old_log = metrics.pop("log", None)
        if old_log and not log_path(run_dir, SFT_STEPS).exists():
            append_rows(log_path(run_dir, SFT_STEPS), old_log)
        drop_rows_after(log_path(run_dir, SFT_STEPS), "step", done * steps_per_epoch)
        for name in SFT_EPOCH_FILES:
            drop_rows_after(log_path(run_dir, name), "epoch", done)
        print(f"{tag} resumed after epoch {done} ({checkpoint})", flush=True)
    else:
        shutil.rmtree(run_dir / BEST_ADAPTER, ignore_errors=True)
        shutil.rmtree(run_dir / TRAIN_LOG, ignore_errors=True)
        metrics = {"run": spec.name, "learning_rate": spec.learning_rate, "seed": spec.seed,
                   "num_epochs": spec.num_epochs, "query_fraction": spec.query_fraction,
                   "early_stopping_patience": spec.patience, "select_metric": metric, "status": RUNNING,
                   "samples": sets.counts(), "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
                   "warmup_steps": warmup_steps, "epochs": [], "best_epoch": None,
                   "wall_time_s": 0.0}
    metrics["packing"] = sc.packing
    write_json(run_dir / METRICS_FILE, metrics)  # running (a failed status of an earlier job replaced)

    trainable, total = model.get_nb_trainable_parameters()
    print("\n".join([
        f"{tag} SFT of {sh.belief_student} ({weights}) on the samples of {paths.sft_samples(TRAIN).parent}",
        f"  LoRA           r {sc.lora_r}, alpha {sc.lora_alpha}, dropout {sc.lora_dropout}; "
        f"trainable {trainable / 1e6:.1f}M of {total / 1e9:.2f}B parameters",
        *describe(sets, sh.max_seq_len, sc.task_repeat),
        f"  step           {sc.global_batch_size} samples, micro-batches of at most {budget} tokens "
        f"({'packed' if sc.packing else 'padded'}), gradient checkpointing on {checkpointed} of "
        f"{len(model.get_base_model().get_decoder().layers)} layers",
        f"  steps          {total_steps} ({steps_per_epoch} per epoch, {sc.num_epochs} epochs), warmup {warmup_steps}",
        f"  optimizer      AdamW lr {spec.learning_rate:g}, linear decay, seed {spec.seed}",
        f"  validation     {len(chain_episodes)} chains (the student's own, greedy) on the val RL episodes "
        f"({', '.join(f'{d} {n}' for d, n in _count_by_dataset(chain_episodes).items()) or 'none'}), "
        f"vLLM share {sc.val_vllm_gpu_memory_utilization:g} of the GPU",
        f"  checkpoint     the {'lowest' if not SELECT_METRICS[metric] else 'highest'} {metric} "
        + ("(the mean of the tasks' validation losses)" if metric == "val_mean_loss" else "of the validation chains")
        if (val if metric == "val_mean_loss" else chain_episodes)
        else "  checkpoint     the last epoch (no validation sample)",
        "  early stop     off" if spec.patience is None
        else f"  early stop     after {spec.patience} epoch(s) without a better {metric}"
        if (val if metric == "val_mean_loss" else chain_episodes)
        else f"  early stop     off (patience {spec.patience}, but no validation sample)",
    ]), flush=True)

    if sc.packing:
        probe = [s for group in val.values() for s in group][:64] or train[:64]
        try:
            diff = batching.check_packing(model, probe, pad_id, budget)
        except Exception as exc:  # noqa: BLE001 (a kernel without packed sequences)
            raise SystemExit(f"{tag} packed samples fail on this model ({type(exc).__name__}: {exc}): "
                             "set sft.packing false") from exc
        metrics["packing_check_max_diff"] = diff
        print(f"{tag} packing check: largest per-sample loss difference {diff:.5f} nats "
              f"(tolerance {batching.PACKING_TOLERANCE})", flush=True)
        if diff > batching.PACKING_TOLERANCE:
            raise SystemExit(f"{tag} packed samples see each other (loss difference {diff:.4f} > "
                             f"{batching.PACKING_TOLERANCE}): set sft.packing false")

    # The score check: the val score samples whose teacher reply writes a word; before training once.
    score_pairs = score_check.score_labels(tokenizer, sets.val.get(SCORE, []))

    def run_score_check(epoch: int) -> Optional[Dict[str, Any]]:
        if not score_pairs:
            return None
        t0 = time.time()
        rows, summary = score_check.check(model, score_pairs, epoch, sh.max_seq_len, pad_id,
                                          desc=f"{tag} score check epoch {epoch}")
        append_rows(log_path(run_dir, SFT_VAL_SCORES), rows)
        summary["seconds"] = round(time.time() - t0, 1)
        print(f"{tag} score check epoch {epoch} ({summary['n']} val score samples): AUROC "
              f"{_num(summary.get('auroc'))}, Brier {_num(summary.get('brier'))}, mean p {_num(summary.get('mean'))} "
              f"(y=1 {_num(summary.get('mean_y1'))}, y=0 {_num(summary.get('mean_y0'))}), teacher's word "
              f"{_num(summary.get('teacher_word_agreement'))} in {tqdm.format_interval(summary['seconds'])}", flush=True)
        return summary

    if not metrics["epochs"] and "score_check_start" not in metrics:
        metrics["score_check_start"] = run_score_check(0)
        write_json(run_dir / METRICS_FILE, metrics)

    def start_engine():
        return (engine_factory or _default_engine)(weights, cfg)

    def run_chains_check(epoch: int) -> Optional[Dict[str, Any]]:
        """The validation chains of *epoch* (0: before training): their rows logged, their metrics returned."""
        if not chain_episodes:
            return None
        t0 = time.time()
        rows = validation.run_validation(model, chain_episodes, store, cfg, start_engine,
                                         desc=f"{tag} validation chains epoch {epoch}", sample_keys=sample_keys)
        samples = [{"epoch": epoch, **r.pop("sample")} for r in rows if "sample" in r]
        append_rows(log_path(run_dir, SFT_VAL_CHAINS), [{"epoch": epoch, **r} for r in rows])
        append_rows(log_path(run_dir, SFT_VAL_CHAIN_SAMPLES), samples)
        summary = {**validation.validation_metrics(rows), "seconds": round(time.time() - t0, 1)}
        print(f"{tag} validation chains epoch {epoch}: {validation.metrics_text(summary)} in "
              f"{tqdm.format_interval(summary['seconds'])}", flush=True)
        return summary

    if not metrics["epochs"] and "rollout_start" not in metrics:
        metrics["rollout_start"] = run_chains_check(0)
        write_json(run_dir / METRICS_FILE, metrics)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    progress = _Progress(total_steps, len(metrics["epochs"]) * steps_per_epoch)
    for epoch in range(len(metrics["epochs"]), sc.num_epochs):
        # Checked before each epoch, so a job that stops after the deciding checkpoint stops here too.
        stale = _epochs_without_gain(metrics)
        if spec.patience is not None and stale >= spec.patience:
            metrics["stopped_early_after_epoch"] = epoch
            print(f"{tag} early stop after epoch {epoch}: {stale} epoch(s) without a better {metric} "
                  f"(patience {spec.patience}); best epoch {metrics['best_epoch']}", flush=True)
            break
        start, tokens, epoch_loss, epoch_replies = time.time(), 0, 0.0, 0
        task_loss: Dict[str, float] = {}
        task_replies: Dict[str, int] = {}
        for i, step in enumerate(batching.step_batches(len(train), sc.global_batch_size, spec.seed, epoch)):
            n_reply = sum(replies[j] for j in step)
            step_loss, step_tokens, per_sample = accumulate_gradients(model, train, lengths, step, n_reply, budget,
                                                                      sc.packing, pad_id, device)
            for j, loss in per_sample.items():
                task = train[j]["task"]
                task_loss[task] = task_loss.get(task, 0.0) + loss
                task_replies[task] = task_replies.get(task, 0) + replies[j]
            tokens += step_tokens
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM))
            if not (math.isfinite(step_loss) and math.isfinite(grad_norm)):
                raise RuntimeError(f"non-finite loss {step_loss / n_reply} or gradient norm {grad_norm} at step "
                                   f"{epoch * steps_per_epoch + i + 1} (lr {scheduler.get_last_lr()[0]:.2e}; a learning rate too "
                                   "high is the usual cause)")
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            epoch_loss += step_loss
            epoch_replies += n_reply
            global_step = epoch * steps_per_epoch + i + 1
            progress.train_step(global_step, step_loss / n_reply)
            if global_step % sc.logging_steps == 0 or i == steps_per_epoch - 1:
                entry = {"step": global_step, "epoch": epoch + 1, "loss": step_loss / n_reply,
                         "loss_ema": progress.loss_ema, "lr": scheduler.get_last_lr()[0], "grad_norm": grad_norm,
                         "tokens_per_s": tokens / (time.time() - start),
                         "elapsed_seconds": round(metrics["wall_time_s"] + time.time() - start, 1)}
                append_rows(log_path(run_dir, SFT_STEPS), [entry])
                mem = _peak_memory_gb(device)
                print(f"{tag} epoch {epoch + 1}/{sc.num_epochs} step {global_step}/{total_steps} "
                      f"({100 * global_step / total_steps:.0f}%) [{progress.timing()}] "
                      f"loss {entry['loss']:.4f} (ema {progress.loss_ema:.4f}) lr {entry['lr']:.2e} "
                      f"grad {grad_norm:.3f} tok/s {entry['tokens_per_s']:.0f}"
                      + (f" mem {mem:.1f}GB" if mem is not None else ""), flush=True)
        train_time = time.time() - start
        # No gradient: memory is not the limit, so passes of shared.max_seq_len tokens (the fastest).
        val_loss, val_by_dataset = evaluate(model, val, sh.max_seq_len, sc.packing, pad_id,
                                            desc=f"{tag} validation epoch {epoch + 1}") if val else ({}, {})
        val_mean = sum(val_loss.values()) / len(val_loss) if val_loss else None
        if val_mean is not None and not math.isfinite(val_mean):
            raise RuntimeError(f"non-finite validation loss {val_loss} after epoch {epoch + 1}")
        score = run_score_check(epoch + 1)
        rollout = run_chains_check(epoch + 1)
        metrics["epochs"].append({
            "epoch": epoch + 1, "train_loss": epoch_loss / max(1, epoch_replies),
            "train_loss_by_task": _token_means(task_loss, task_replies), "val_loss": val_loss,
            "val_mean_loss": val_mean, "val_loss_by_dataset": val_by_dataset, "score_check": score,
            "rollout": rollout,
            "train_time_s": train_time, "tokens_per_s": tokens / train_time,
            "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None,
        })
        metrics["wall_time_s"] += time.time() - start
        # The best epoch: the better value of the metric (the lower Brier score of s_T on a tie); without
        # it, the latest while no epoch has one.
        now = selection_metrics(metrics["epochs"][-1])
        value = now.get(metric)
        improved = validation.improved(now, selection_metrics(best_entry(metrics)), metric)
        if improved:
            metrics["best_epoch"] = epoch + 1
        print(f"{tag} epoch {epoch + 1}/{sc.num_epochs} done in {tqdm.format_interval(time.time() - start)} "
              f"[{progress.timing()}]: train loss {metrics['epochs'][-1]['train_loss']:.4f}"
              + (f", val {', '.join(f'{t} {v:.4f}' for t, v in val_loss.items())}, mean {val_mean:.4f}"
                 if val_loss else "") + f"; {metric} {_num(value, '.4f')}, best epoch {metrics['best_epoch']}"
              + (" (new best)" if improved and value is not None else ""), flush=True)
        # The checkpoint first: a job stopped before the copy of the best adapter resumes from it.
        t0 = time.time()
        _save_checkpoint(run_dir, epoch + 1, model, optimizer, scheduler, metrics)
        if improved:
            _copy_adapter(run_dir / CHECKPOINTS / f"epoch_{epoch + 1}", run_dir / BEST_ADAPTER)
        write_json(run_dir / METRICS_FILE, metrics)
        print(f"{tag} checkpoint of epoch {epoch + 1} saved ({run_dir / CHECKPOINTS})"
              + (", best adapter updated" if improved else "") + f" in {tqdm.format_interval(time.time() - t0)}", flush=True)

    # The two models kept, each adapter merged into the student's weights: the last epoch trained
    # (``last/``) and the best one (``final/``, ``adapter/``).  Each step can be redone: a job stopped
    # before the run is marked done resumes from the last checkpoint (every epoch done, or stopped
    # early) and merges again.
    best_adapter = run_dir / BEST_ADAPTER
    if not (best_adapter / "adapter_model.safetensors").exists():
        raise RuntimeError(f"no best adapter at {best_adapter} (best epoch {metrics['best_epoch']}): remove "
                           f"{run_dir} to train the run again")
    last_checkpoint, last_epoch = _latest_checkpoint(run_dir), len(metrics["epochs"])
    if last_checkpoint is None or last_checkpoint.name != f"epoch_{last_epoch}":
        raise RuntimeError(f"no checkpoint of the last epoch ({last_epoch}) in {run_dir / CHECKPOINTS}: remove "
                           f"{run_dir} to train the run again")
    t0 = time.time()
    final, last = paths.sft_run_final(spec.name), paths.sft_run_last(spec.name)
    same = metrics["best_epoch"] == last_epoch
    shutil.rmtree(last, ignore_errors=True)
    if not same:
        # On a copy: the model keeps its LoRA layers for the best epoch's merge.
        print(f"{tag} merging the adapter of the last epoch ({last_epoch}) into the full weights", flush=True)
        load_adapter(model, last_checkpoint)
        _save_merged(copy.deepcopy(model).merge_and_unload(), processor, last / TRAINED_FINAL_DIR)
        _copy_adapter(last_checkpoint, last / ADAPTER)
    print(f"{tag} merging the adapter of the best epoch ({metrics['best_epoch']}) into the full weights", flush=True)
    load_adapter(model, best_adapter)
    _save_merged(model.merge_and_unload(), processor, final)
    _copy_adapter(best_adapter, run_dir / ADAPTER)
    if same:
        # One model: ``last/`` links to it (no second copy of the weights).
        last.mkdir(parents=True)
        for name in (TRAINED_FINAL_DIR, ADAPTER):
            (last / name).symlink_to(Path("..") / name, target_is_directory=True)
    metrics["last_epoch"] = last_epoch
    metrics["status"] = DONE
    write_json(run_dir / METRICS_FILE, metrics)
    remove_leftovers(run_dir)
    print(f"{tag} done in {tqdm.format_interval(time.time() - t0)}: the best epoch ({metrics['best_epoch']}) merged into "
          f"{final} (served as {sh.belief_student}_sft_{spec.name}), the last epoch ({last_epoch}) "
          + (f"merged into {last / TRAINED_FINAL_DIR}" if not same else f"is the best one ({last} links to it)")
          + f" (served as {sft_last_served_name(sh.belief_student, spec.name)}); "
          f"this job {tqdm.format_interval(progress.elapsed())}", flush=True)
