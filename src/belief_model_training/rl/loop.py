"""Stage rl: outcome training of the student belief model on belief chains
(the agent is frozen), on every GPU of the job: a supervised Brier loss on
the final score's word and a group policy gradient (GRPO without the
standard-deviation normalization) on the text sampled before it.

The episodes are stage samples_prepare's (``samples/{teacher}/rl_episodes/{train,val}.jsonl``): the train
set from the ``train`` split, the validation set from the ``val`` split
(every training dataset and agent).  One process (rank) per GPU, each with
its own vLLM engine and trainer replica on that GPU (``rl.dist``,
``rl.rollout``, ``rl.trainer``); one rank runs in this process.  Each
iteration, synchronous and on-policy:

    sample   episodes_per_batch episodes (the same draw on every rank; each
             epoch a new shuffled order), dealt to the ranks by their
             search steps (``dist.balance``: the ranks finish together)
    rollout  on each rank, group_size chains per episode, all on the same
             fixed trajectory (``rollout.run_chains``, temperature
             ``rl.temperature``): the inference belief model with the
             student's replies, from the gold beliefs (``rl.beliefs``
             gold) or from its own init call (own); a reply has at most
             ``rl.max_reply_tokens`` tokens, and with
             ``rl.stop_failed_chains`` a chain stops at its first failed
             gate and asks no parse retry
    reward   per chain, the trainer's distribution q over the words of the
             scale after the final-score reply's own reason
             (``shared.labels.label_rows``, ``trainer.label_distributions``);
             R = gate_chain * sum_k q_k (1 - (p_k - y)^2), 0 when that
             reply does not parse (``reward``)
    update   one optimizer step per mini-batch of chains, over every rank
             (``trainer``): the expected Brier score of q at the word's
             position (every chain with a parsed final score) and, with
             ``rl.train_belief_text``, the PPO-clipped policy gradient on
             the chain's init and update calls (first attempts; all, or a
             random ``rl.text_calls_per_chain`` of them) and on its
             final-score reply up to the word, all with the advantage R_c - mean R
             over the group's chains (a group stays on one rank; no
             division by the group's standard deviation, which biases a
             scoring-rule reward on a binary outcome toward overconfidence:
             arXiv 2508.11800, as RLCR and Turtel et al. train) -> the
             merged weights into each rank's engine (CUDA IPC)

Validation, before training and every ``val_every`` iterations: one greedy
chain per val episode (at most ``val_max_episodes``, dealt to the ranks);
s_T against y (AUROC per dataset and their mean, the pooled AUROC, Brier)
and the mean reward of the written word.  Each validation keeps its LoRA
(``adapters/step_{n}/``); the one with the best mean per-dataset AUROC (the
datasets' base rates differ, so the pooled AUROC also pays for telling the
datasets apart; Brier on a tie; the start model's, a zero LoRA at step 0,
when none beats it) is merged into ``final/`` at the end,
the served ``{student}_rl`` / ``{student}_rl_own_init`` (from an SFT run:
``{student}_sft_{name}_rl`` / ``..._rl_own_init``).  With no val
episodes (or ``val_max_episodes`` 0) the last iteration's LoRA is merged.

A run resumes: every ``save_every`` iterations ``checkpoint/`` holds the
LoRA, the optimizer, the episode sampler and the best validation, and the
next job (any number of GPUs) goes on from there (the rows of
``metrics.jsonl``, ``validation.jsonl`` and ``train_log/`` after the
checkpoint are dropped).  A run of other settings or episodes stops the stage (remove its
folder).

Progress (rank 0 in the job's log, every other rank in its own log): a
bar over the rank's chains of each rollout and validation (off a
terminal a line per quarter); per iteration one line (iteration and share,
this job's elapsed time and ETA, reward, gate, parsed final scores, groups
with spread, the words' distribution (its mean probability against the
share of correct answers, its entropy, its share on the two end words, the
probability left outside the scale), the label loss, samples, PPO KL, clip
fraction, entropy, the gradient's norm and those of its policy and label
parts, reply tokens, truncated share, stopped chains, chain errors, seconds
per phase); per validation
AUROC and Brier against the best so far; per checkpoint its time.

Outputs (``{student}/rl/`` or ``{student}/rl_own_init/`` from the base
student; ``{student}/sft/runs/{name}/rl/`` or ``.../rl_own_init/`` from SFT
run *name*): ``config.json``
(the fingerprint, the settings, the stats of stage samples_prepare), ``metrics.jsonl`` (one
line per iteration, with the totals so far: chains, generated tokens, the
seconds of every job's iterations, validations and checkpoints),
``validation.jsonl`` (one line per validation), ``train_log/`` (per chain:
``chains.jsonl``, ``validation_rows.jsonl``, ``validation_samples.jsonl``;
``rl.chain_log``), ``adapters/step_{n}/`` (at every validation),
``checkpoint/``, ``status.json``, ``final/``; ``logs/rank{r}.log`` of the
ranks after the first.
"""

import contextlib
import hashlib
import json
import math
import multiprocessing
import os
import random
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from data_component.training_runs.runs import DocumentStore, Episode
from utils.models import SFT_DIR, student_weights
from utils.progress import StepBar, elapsed_eta

from ..samples_prepare.run import load_selected_episodes, read_samples_stats
from ..shared.calibration import calibration_metrics
from ..shared.chain import SCORE, ChainResult
from ..shared.config import TRAIN, VAL, RunPaths, TrainingConfig
from ..shared.labels import label_rows
from ..shared.reward import TRUNCATED, chain_gate, expected_reward, label_scale, mean, score_reward
from ..shared.train_log import (
    RL_CHAINS, RL_FILES, RL_VAL_ROWS, RL_VAL_SAMPLES, TRAIN_LOG, append_rows, drop_rows_after, log_path,
)
from . import dist
from .chain_log import VAL_SAMPLE_EPISODES, chain_rows, chain_stats, first_score_call, val_row, val_sample
from .rollout import PROMPT_TOO_LONG, run_chains
from .trainer import Sample, Unit

TAG = "[stage rl]"
CONFIG_FILE, METRICS_FILE, VAL_FILE, STATUS_FILE = "config.json", "metrics.jsonl", "validation.jsonl", "status.json"
CHECKPOINT, ADAPTERS, LOGS = "checkpoint", "adapters", "logs"
_STATE_FILE = "state.json"
_OPTIMIZER_FILE = "optimizer.pt"
#: Rollout and validation bars: off a terminal, a line each time this share of the chains is done.
CHAIN_REPORT_EVERY = 0.25
#: The rl settings that change no model (how it runs on the GPUs).
_NOT_IN_FINGERPRINT = {"init_model", "num_iterations", "max_tokens_per_micro_batch", "gradient_checkpointing",
                       "vllm_gpu_memory_utilization", "vllm_max_num_seqs", "vllm_enable_prefix_caching",
                       "save_every"}


# ── Groups and rewards ──────────────────────────────────────────────────────

class Group:
    """The chains of one episode, their final scores' rows and, once scored
    (``score_groups``), their rewards."""

    def __init__(self, episode: Episode, chains: List[ChainResult], tokenizer) -> None:
        self.episode = episode
        self.chains = chains
        # Per chain: the first attempt of its final-score call (a parse retry's prompt is not the call's).
        self.score_calls = [first_score_call(ch) for ch in chains]
        self.labels = [label_rows(tokenizer, c, episode.y) if c is not None else None for c in self.score_calls]
        self.gates = [chain_gate(ch) for ch in chains]
        # Per chain: the distribution over the words and the probability of the words together.
        self.q: List[Optional[List[float]]] = [None] * len(chains)
        self.mass: List[Optional[float]] = [None] * len(chains)
        self.rewards = [0.0] * len(chains)

    def score(self, distributions: List[Tuple[List[float], float]]) -> None:
        """Sets the rewards from the *distributions* of the chains with rows, in order."""
        it = iter(distributions)
        for k, label in enumerate(self.labels):
            if label is not None:
                self.q[k], self.mass[k] = next(it)
                self.rewards[k] = float(self.gates[k]) * expected_reward(self.q[k], self.episode.y)

    @property
    def has_spread(self) -> bool:
        return bool(np.std(self.rewards) > 1e-8)

    def samples(self, train_text: bool, calls_per_chain: Optional[int] = None,
                rng: Optional[random.Random] = None) -> Tuple[List[Sample], List[Unit]]:
        """The trained calls of the group and, per chain, their indices and
        the final score's rows; *train_text*: the sampled text is trained
        (else the word only: no call).  The init and update calls are the
        first attempts (a parse retry answers another prompt); with
        *calls_per_chain*, a pick of that many per chain by *rng*, their
        advantage scaled by calls / picked."""
        R = np.array(self.rewards)
        advantages = R - R.mean()
        samples: List[Sample] = []
        units: List[Unit] = []
        for ch, adv, score, label in zip(self.chains, advantages, self.score_calls, self.labels):
            unit = Unit(label=label)
            if train_text:
                text = [c for c in ch.calls if c.kind != SCORE and c.attempt == 1 and c.response_ids]
                scale = 1.0
                if calls_per_chain is not None and len(text) > calls_per_chain:
                    scale = len(text) / calls_per_chain
                    text = (rng or random).sample(text, calls_per_chain)
                calls = [(c, len(c.response_ids), float(adv) * scale) for c in text]
                if score is not None:  # the reply up to its word; all of a reply without one
                    calls.append((score, label.reply_tokens if label is not None else len(score.response_ids),
                                  float(adv)))
                for c, n, a in calls:
                    if n:
                        unit.samples.append(len(samples))
                        samples.append(Sample(c.prompt_ids, c.response_ids[:n], c.logprobs[:n], a))
            units.append(unit)
        return samples, units


def score_groups(groups: List[Group], trainer) -> None:
    """The rewards of *groups*: the trainer's distribution over the words for every chain with rows."""
    distributions = iter(trainer.label_distributions([lab for g in groups for lab in g.labels if lab is not None]))
    for g in groups:
        g.score([next(distributions) for lab in g.labels if lab is not None])


def _chain_bar(total: int, desc: Optional[str]) -> Optional[StepBar]:
    """A bar over *total* chains (None: no *desc*, or no chain)."""
    return StepBar(total, desc, unit="chain", report_every=CHAIN_REPORT_EVERY) if desc and total else None


def _chains(jobs: List[Tuple[Episode, str]], engine, store: DocumentStore, temperature: float,
            desc: Optional[str], cfg: TrainingConfig, training: bool) -> List[ChainResult]:
    """``run_chains`` under a bar *desc* (None: no bar); *training*: the
    chains of a rollout (``rl.stop_failed_chains``), else of a validation."""
    bar = _chain_bar(len(jobs), desc)
    try:
        return run_chains(jobs, engine, store, temperature, on_done=bar.update if bar else None,
                          max_reply_tokens=cfg.rl.max_reply_tokens,
                          stop_failed=training and cfg.rl.stop_failed_chains)
    finally:
        if bar:
            bar.close()


def rollout_groups(episodes: List[Episode], engine, store: DocumentStore, cfg: TrainingConfig, tokenizer,
                   desc: Optional[str] = None) -> List[Group]:
    """The groups of *episodes*, not yet scored (``score_groups``);
    *tokenizer*: the student's text tokenizer; *desc*: a progress bar over
    their chains."""
    rc = cfg.rl
    jobs = [(ep, rc.beliefs) for ep in episodes for _ in range(rc.group_size)]
    chains = _chains(jobs, engine, store, rc.temperature, desc, cfg, training=True)
    G = rc.group_size
    return [Group(ep, chains[k * G:(k + 1) * G], tokenizer) for k, ep in enumerate(episodes)]


def _stopped(chain: ChainResult) -> bool:
    """The chain was stopped at its first failed gate (``rl.stop_failed_chains``)."""
    return bool(chain.error) and chain.error.startswith("stopped")


def rollout_sums(groups: List[Group]) -> Dict[str, float]:
    """The counts and sums of one rank's scored rollouts (``rollout_stats`` combines the ranks')."""
    _, probabilities = label_scale()
    chains = [ch for g in groups for ch in g.chains]
    calls = [c for ch in chains for c in ch.calls]
    scored = [(q, m) for g in groups for q, m in zip(g.q, g.mass) if q is not None]
    return {
        "groups": len(groups), "groups_with_spread": sum(g.has_spread for g in groups), "chains": len(chains),
        "chains_stopped": sum(_stopped(ch) for ch in chains),
        "chain_errors": sum(ch.error is not None and not _stopped(ch) for ch in chains), "calls": len(calls),
        "truncated": sum(c.finish_reason == TRUNCATED for c in calls),
        "prompt_too_long": sum(c.finish_reason == PROMPT_TOO_LONG for c in calls),
        "prompt_tokens": sum(len(c.prompt_ids) for c in calls),
        "response_tokens": sum(len(c.response_ids) for c in calls),
        "gates": sum(float(x) for g in groups for x in g.gates),
        "score_calls": sum(c is not None for g in groups for c in g.score_calls), "score_parsed": len(scored),
        "label_p": sum(sum(qk * p for qk, p in zip(q, probabilities)) for q, _ in scored),
        "label_entropy": sum(-sum(qk * math.log(qk) for qk in q if qk > 0) for q, _ in scored),
        "label_ends": sum(q[0] + q[-1] for q, _ in scored), "label_mass": sum(m for _, m in scored),
        **{f"label_top_{k}": sum(max(range(len(q)), key=q.__getitem__) == k for q, _ in scored)
           for k in range(len(probabilities))},
        "reward": sum(r for g in groups for r in g.rewards), "y": sum(float(g.episode.y) for g in groups),
    }


def rollout_stats(parts: List[Dict[str, float]]) -> Dict[str, Any]:
    words, _ = label_scale()
    s = {k: sum(p[k] for p in parts) for k in parts[0]}
    n_calls, n_chains, n_groups = max(s["calls"], 1), max(s["chains"], 1), max(s["groups"], 1)
    n_scored = max(s["score_parsed"], 1)
    return {
        "groups": int(s["groups"]), "groups_with_spread": int(s["groups_with_spread"]), "chains": int(s["chains"]),
        "chains_stopped": int(s["chains_stopped"]), "chain_errors": int(s["chain_errors"]),
        "calls_per_chain": s["calls"] / n_chains,
        "truncated_rate": s["truncated"] / n_calls, "prompt_too_long": int(s["prompt_too_long"]),
        "mean_prompt_tokens": s["prompt_tokens"] / n_calls, "mean_response_tokens": s["response_tokens"] / n_calls,
        "gate_rate": s["gates"] / n_chains,
        "score_parse_rate": s["score_parsed"] / max(s["score_calls"], 1),
        # The words' distributions, over the chains with a parsed final score: the mean probability,
        # the mean entropy (nats), the mean share on the two end words, the mean probability of the
        # words together, and how many distributions have each word as their most probable.
        "label_mean_p": s["label_p"] / n_scored, "label_entropy": s["label_entropy"] / n_scored,
        "label_ends": s["label_ends"] / n_scored, "label_mass": s["label_mass"] / n_scored,
        "label_top": {w: int(s[f"label_top_{k}"]) for k, w in enumerate(words)},
        "reward": s["reward"] / n_chains, "y_rate": s["y"] / n_groups,
        "generated_tokens": int(s["response_tokens"]),
    }


# ── Validation ──────────────────────────────────────────────────────────────

def validate_rows(val: List[Episode], engine, store: DocumentStore, cfg: TrainingConfig,
                  desc: Optional[str] = None, samples: Optional[set] = None) -> List[Dict[str, Any]]:
    """One greedy chain per episode of *val*: its row (``chain_log.val_row``:
    dataset, y, s_T, the reward of the word it wrote, its gate, its text);
    the chains of the episodes whose key is in *samples* also in full
    (``sample``, ``chain_log.val_sample``); *desc*: a progress bar over the chains."""
    rows = []
    for ch in _chains([(ep, cfg.rl.beliefs) for ep in val], engine, store, 0.0, desc, cfg, training=False):
        gate = chain_gate(ch)
        first = first_score_call(ch)
        r = score_reward(first.reply, ch.episode.y, first.finish_reason) if first else 0.0
        row = val_row(ch, gate, r)
        if samples and ch.episode.key in samples:
            row["sample"] = val_sample(ch)
        rows.append(row)
    return rows


def validation_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """s_T against y (``calibration_metrics``): ``auroc``, the mean of the
    per-dataset AUROCs (the datasets with both outcomes;
    ``auroc_by_dataset``), ``auroc_pooled`` over every row, ``brier`` and
    ``brier_by_dataset``, ``mean_s_T`` (and per outcome); the reward of the
    written words and the gate rate."""
    out: Dict[str, Any] = {"n": len(rows), "with_s_T": sum(r["s_T"] is not None for r in rows),
                           "reward": mean(r["reward"] for r in rows), "gate_rate": mean(r["gate"] for r in rows)}
    cal = calibration_metrics(rows, "s_T")
    cal.pop("n_scored")
    for name in ("mean", "mean_y1", "mean_y0"):
        if name in cal:
            cal[name.replace("mean", "mean_s_T", 1)] = cal.pop(name)
    out.update(cal)
    return out


def _num(value: Any, fmt: str) -> str:
    return "-" if value is None else format(value, fmt)


def _validation_text(v: Dict[str, Any], short: bool = False) -> str:
    """A validation row in a few words (the mean per-dataset AUROC and the
    Brier of s_T against y; with not *short* also each dataset's and the
    pooled AUROC, the reward, gate and counts)."""
    text = f"AUROC {_num(v.get('auroc'), '.3f')}, Brier {_num(v.get('brier'), '.4f')}"
    if short:
        return text
    by_dataset = ", ".join(f"{d} {_num(a, '.3f')}" for d, a in (v.get("auroc_by_dataset") or {}).items())
    return (f"{text} (AUROC per dataset: {by_dataset or '-'}; pooled {_num(v.get('auroc_pooled'), '.3f')}), reward {_num(v.get('reward'), '.4f')}, gate {_num(v.get('gate_rate'), '.3f')}, "
            f"mean s_T {_num(v.get('mean_s_T'), '.3f')} (n {v.get('n')}, with s_T {v.get('with_s_T')})")


def _iteration_text(row: Dict[str, Any]) -> str:
    """An iteration's row of ``metrics.jsonl`` in one line: the rollout
    (reward, gate, parsed final scores, groups with reward spread), the
    words' distribution (mean probability against the share of correct
    answers, entropy, share on the two end words, probability of the words
    together), the update (label loss, trained calls, KL to the rollout
    policy, clip fraction, entropy, the gradient's norm and those of its
    policy and label parts), the replies (mean tokens, truncated share,
    chains stopped at a failed gate, chain errors) and the seconds of each phase."""
    update = [f"label loss {_num(row.get('label_loss'), '.4f')}", f"samples {row.get('n_samples', 0)}",
              f"kl {_num(row.get('ppo_kl'), '.4f')}", f"clip {_num(row.get('pg_clipfrac'), '.3f')}"]
    if row.get("entropy") is not None:
        update.append(f"ent {row['entropy']:.3f}")
    update.append(f"grad {_num(row.get('grad_norm'), '.3f')} (pg {_num(row.get('pg_grad_norm'), '.3f')}, "
                  f"label {_num(row.get('label_grad_norm'), '.3f')})")
    return (f"reward {row['reward']:.4f} gate {row['gate_rate']:.3f} parse {row['score_parse_rate']:.2f} "
            f"spread {row['groups_with_spread']}/{row['groups']} | words p {row['label_mean_p']:.3f} "
            f"(y {row['y_rate']:.2f}) ent {row['label_entropy']:.2f} ends {row['label_ends']:.2f} "
            f"mass {row['label_mass']:.3f} | {' '.join(update)} | reply {row['mean_response_tokens']:.0f} tok, trunc "
            f"{100 * row['truncated_rate']:.1f}%, stopped {row['chains_stopped']}/{row['chains']}, "
            f"errors {row['chain_errors']} | rollout {row['rollout_seconds']}s "
            f"score {row['score_seconds']}s update {row['update_seconds']}s sync {row['sync_seconds']}s")


def _better(v: Dict[str, Any], best: Optional[Dict[str, Any]]) -> bool:
    def key(m):
        a = m.get("auroc")
        b = m.get("brier")
        return (a if a is not None else -1.0, -(b if b is not None else 1.0))
    return best is None or key(v) > key(best)


# ── Episodes ────────────────────────────────────────────────────────────────

class EpisodeSampler:
    """Draws the episodes of a batch without replacement within an epoch
    (a new shuffled order each epoch); the same draws on every rank."""

    def __init__(self, episodes: List[Episode], seed: int) -> None:
        self.episodes = episodes
        self.rng = random.Random(seed)
        self.order: List[int] = []

    def next(self, n: int) -> List[Episode]:
        out = []
        while len(out) < n:
            if not self.order:
                self.order = list(range(len(self.episodes)))
                self.rng.shuffle(self.order)
            out.append(self.episodes[self.order.pop()])
        return out

    def state(self) -> Dict[str, Any]:
        version, internal, gauss = self.rng.getstate()
        return {"order": list(self.order), "rng": [version, list(internal), gauss]}

    def load(self, state: Dict[str, Any]) -> None:
        self.order = list(state["order"])
        version, internal, gauss = state["rng"]
        self.rng.setstate((version, tuple(internal), gauss))


def episode_cost(ep: Episode) -> float:
    """A chain's length in calls (its search steps, the init and the final calls)."""
    return float(max(ep.doc_steps, 1) + 2)


def my_share(episodes: List[Episode], ranks: dist.Ranks) -> List[Episode]:
    return [episodes[i] for i in dist.balance([episode_cost(e) for e in episodes], ranks.world)[ranks.rank]]


# ── Run files ───────────────────────────────────────────────────────────────

def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _log(path: Path, row: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _digest(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(cfg: TrainingConfig, paths: RunPaths, init: str) -> Dict[str, Any]:
    """What makes the run's model: a run made with another one is not resumed."""
    rl = {k: v for k, v in cfg.to_dict()["rl"].items() if k not in _NOT_IN_FINGERPRINT}
    return {"student": cfg.shared.belief_student, "teacher": cfg.teacher, "init_model": init,
            "max_seq_len": cfg.shared.max_seq_len, "seed": cfg.shared.seed,
            "lora_target_modules": list(cfg.sft.lora_target_modules), "rl": rl,
            "episodes_sha256": {s: _digest(paths.rl_episodes(s)) for s in (TRAIN, VAL)}}


def check_fingerprint(run_dir: Path, expected: Dict[str, Any]) -> None:
    saved = _read_json(run_dir / CONFIG_FILE)
    old = (saved or {}).get("fingerprint")
    if old is None or old == expected:
        return
    changed = sorted(k for k in set(old) | set(expected) if old.get(k) != expected.get(k))
    if "rl" in changed:
        o, n = old.get("rl") or {}, expected["rl"]
        changed = [c for c in changed if c != "rl"] + sorted(f"rl.{k}" for k in set(o) | set(n) if o.get(k) != n.get(k))
    raise SystemExit(f"{TAG} {run_dir} was trained with other settings or episodes ({', '.join(changed)}): "
                     "remove that folder to train it again")


def _start_model(cfg: TrainingConfig, paths: RunPaths) -> Tuple[str, Optional[str]]:
    """The model RL starts from and the SFT run it is (None: the base student), from ``rl.init_model``
    (--init-model): unset or the student's name = the base student (its Hugging Face weights); or a
    finished SFT run of the student (its ``final/``), by its run name (``lr0.0001_s0_ep5``) or its served
    name (``{student}_sft_{run}``).  The SFT run names the RL run (``RunPaths.rl_dir``)."""
    name, student = cfg.rl.init_model, cfg.shared.belief_student
    if not name or name == student:
        return student_weights(student), None
    served = f"{student}_{SFT_DIR}_"
    run = name[len(served):] if name.startswith(served) else name
    final = paths.sft_run_final(run)
    if (final / "config.json").exists():
        return str(final), run
    finished = sorted(p.name for p in paths.sft_runs_dir.glob("*") if (paths.sft_run_final(p.name) / "config.json").exists()) \
        if paths.sft_runs_dir.exists() else []
    raise SystemExit(f"{TAG} --init-model {name}: neither the base student ({student}, or no --init-model) nor "
                     f"a finished SFT run of it (finished: {', '.join(finished) or 'none'})")


# ── One rank ────────────────────────────────────────────────────────────────

def _default_engine(init: str, cfg: TrainingConfig):
    from .rollout import AsyncRolloutEngine

    rc = cfg.rl
    return AsyncRolloutEngine(init, gpu_memory_utilization=rc.vllm_gpu_memory_utilization,
                              max_model_len=cfg.shared.max_seq_len, max_num_seqs=rc.vllm_max_num_seqs,
                              enable_prefix_caching=rc.vllm_enable_prefix_caching, seed=cfg.shared.seed)


def rank_main(rank: int, world: int, port: int, cfg: TrainingConfig,
              engine_factory: Optional[Callable[[str, TrainingConfig], Any]] = None) -> None:
    """The body of one rank (every rank runs the same iterations; rank 0 writes the run's files)."""
    import torch

    from ..shared.student import load_processor, quiet_libraries
    from .trainer import BeliefPPOTrainer

    quiet_libraries()
    rc, sh = cfg.rl, cfg.shared
    ranks = dist.init(rank, world, port)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = RunPaths(sh.belief_student, cfg.teacher)
    init, sft_run = _start_model(cfg, paths)
    run_dir = paths.rl_dir(rc.beliefs, sft_run)
    say = (lambda msg: print(msg, flush=True)) if ranks.main else (lambda msg: None)
    if ranks.main:
        run_dir.mkdir(parents=True, exist_ok=True)

    episodes = load_selected_episodes(cfg, paths, TRAIN, tag=f"{TAG} rl")
    val = load_selected_episodes(cfg, paths, VAL, tag=f"{TAG} val")
    if not episodes:
        raise SystemExit(f"{TAG} no rl episode: run create_training_data.py --stage generate on the train split, "
                         "then --stage samples_prepare")
    random.Random(sh.seed).shuffle(val)
    if rc.val_max_episodes is not None:
        val = val[:rc.val_max_episodes]
    my_val = my_share(val, ranks)
    val_samples = {ep.key for ep in val[:VAL_SAMPLE_EPISODES]}  # the same episodes at every validation

    store = DocumentStore()
    processor = load_processor(init)
    # The engine first: vLLM takes its share of the GPU before the trainer loads.
    t0 = time.time()
    engine = (engine_factory or _default_engine)(init, cfg)
    say(f"{TAG} vLLM engine ready in {tqdm.format_interval(time.time() - t0)}")
    t0 = time.time()
    trainer = BeliefPPOTrainer(init, cfg, ranks, device, seed=sh.seed)
    trainer.set_tokenizer(processor)
    say(f"{TAG} trainer ready in {tqdm.format_interval(time.time() - t0)}")
    sampler = EpisodeSampler(episodes, sh.seed)

    state = _read_json(run_dir / CHECKPOINT / _STATE_FILE)
    start, best = 1, None
    # Over the run's jobs: the training chains, their generated tokens, and the seconds of the
    # iterations, validations and checkpoints (a job's start-up left out).
    totals = {"chains": 0, "generated_tokens": 0, "seconds": 0.0}
    if state is not None:
        trainer.load(run_dir / CHECKPOINT)
        trainer.load_state_dict(torch.load(run_dir / CHECKPOINT / _OPTIMIZER_FILE, map_location=device,
                                           weights_only=False))
        sampler.load(state["sampler"])
        start, best = state["iteration"] + 1, state["best"]
        totals.update(state.get("totals") or {})
        engine.update_weights(trainer.merged_weights())
        say(f"{TAG} resumed after iteration {state['iteration']} ({run_dir / CHECKPOINT}); best validation {best}")

    say(f"{TAG} {len(episodes)} rl episodes, {len(val)} val episodes; {ranks.world} GPU(s); per iteration "
        f"{rc.episodes_per_batch} episodes x {rc.group_size} chains; trained: the final score's word"
        f"{' and the sampled text' if rc.train_belief_text else ' only'}; LoRA r {rc.lora_r}, lr {rc.learning_rate:g}")

    def run_validation(iteration: int, best: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not val:
            return best
        t0 = time.time()
        desc = f"{TAG} validation {iteration} (rank {ranks.rank}: {len(my_val)} of {len(val)} episodes)"
        rows = [r for part in dist.gather(ranks, validate_rows(my_val, engine, store, cfg, desc, val_samples))
                for r in part]
        improved = False
        if ranks.main:
            samples = [{"iteration": iteration, **r.pop("sample")} for r in rows if "sample" in r]
            append_rows(log_path(run_dir, RL_VAL_ROWS), [{"iteration": iteration, **r} for r in rows])
            append_rows(log_path(run_dir, RL_VAL_SAMPLES), samples)
            v = {"iteration": iteration, **validation_metrics(rows), "seconds": round(time.time() - t0, 1),
                 "chains_total": totals["chains"], "elapsed_seconds": round(totals["seconds"] + time.time() - t0, 1)}
            _log(run_dir / VAL_FILE, v)
            trainer.save(_adapter_dir(run_dir, iteration))  # the replicas are identical
            improved = _better(v, best)
            say(f"{TAG} validation {iteration}: {_validation_text(v)} in {tqdm.format_interval(v['seconds'])}; "
                + ("new best" if improved else f"best still iteration {best['iteration']} "
                   f"({_validation_text(best, short=True)})") + f"; adapter {_adapter_dir(run_dir, iteration)}")
            if improved:
                best = v
        return dist.broadcast(ranks, best)

    if start == 1:
        t0 = time.time()
        best = run_validation(0, None)
        totals["seconds"] += time.time() - t0

    job_start = time.time()
    for iteration in range(start, rc.num_iterations + 1):
        t0 = time.time()
        where = f"{TAG} iteration {iteration}/{rc.num_iterations}"
        mine = my_share(sampler.next(rc.episodes_per_batch), ranks)
        groups = rollout_groups(mine, engine, store, cfg, trainer.tokenizer,
                                desc=f"{where} rollout (rank {ranks.rank}: {len(mine)} episodes)")
        t_rollout = time.time() - t0
        t1 = time.time()
        score_groups(groups, trainer)
        t_score = time.time() - t1

        samples: List[Sample] = []
        units: List[Unit] = []
        pick = random.Random(f"{sh.seed}:{iteration}:{ranks.rank}")  # rl.text_calls_per_chain
        for g in groups:
            s, u = g.samples(rc.train_belief_text, rc.text_calls_per_chain, pick)
            units += [Unit([i + len(samples) for i in unit.samples], unit.label) for unit in u]
            samples += s
        t1 = time.time()
        stats = trainer.update(samples, units, iteration)
        t_update = time.time() - t1
        t2 = time.time()
        if stats.get("optimizer_steps"):
            engine.update_weights(trainer.merged_weights())
        t_sync = time.time() - t2

        parts = dist.gather(ranks, {**rollout_sums(groups), "rollout_seconds": t_rollout,
                                    "chain_rows": chain_rows(groups, iteration, ranks.rank)})
        chains = [r for p in parts for r in p.pop("chain_rows")]
        totals["chains"] += len(chains)
        totals["generated_tokens"] += sum(sum(r["reply_tokens"].values()) for r in chains)
        if ranks.main:
            append_rows(log_path(run_dir, RL_CHAINS), chains)
            row = {"iteration": iteration,
                   **rollout_stats([{k: v for k, v in p.items() if k != "rollout_seconds"} for p in parts]), **stats,
                   **chain_stats(chains),
                   "rollout_seconds": round(max(p["rollout_seconds"] for p in parts), 1),
                   "rollout_seconds_min_rank": round(min(p["rollout_seconds"] for p in parts), 1),
                   "score_seconds": round(t_score, 1), "update_seconds": round(t_update, 1),
                   "sync_seconds": round(t_sync, 1), "seconds": round(time.time() - t0, 1), "gpus": ranks.world,
                   "chains_total": totals["chains"], "generated_tokens_total": totals["generated_tokens"],
                   "elapsed_seconds": round(totals["seconds"] + time.time() - t0, 1)}
            row["generated_tokens_per_s"] = round(row["generated_tokens"] / max(row["rollout_seconds"], 1e-6))
            _log(run_dir / METRICS_FILE, row)
            timing = elapsed_eta(time.time() - job_start, iteration - start + 1, rc.num_iterations - start + 1)
            say(f"{where} ({100 * iteration / rc.num_iterations:.0f}%) [{timing}] {_iteration_text(row)}")

        validated = iteration % rc.val_every == 0 or iteration == rc.num_iterations
        if validated:
            best = run_validation(iteration, best)
        totals["seconds"] += time.time() - t0  # the checkpoint's own seconds are not in it
        if ranks.main and (validated or iteration % rc.save_every == 0):
            t2 = time.time()
            _save_checkpoint(run_dir, iteration, trainer, sampler, best, totals)  # the replicas are identical
            say(f"{TAG} checkpoint of iteration {iteration} saved ({run_dir / CHECKPOINT}) "
                f"in {tqdm.format_interval(time.time() - t2)}")

    if ranks.main:
        _finish(run_dir, trainer, processor, paths, cfg, best, sft_run)
    dist.barrier(ranks)
    engine.shutdown()
    dist.close(ranks)


def _adapter_dir(run_dir: Path, iteration: int) -> Path:
    """The LoRA kept at the validation of *iteration*."""
    return run_dir / ADAPTERS / f"step_{iteration}"


def _save_checkpoint(run_dir: Path, iteration: int, trainer, sampler: EpisodeSampler,
                     best: Optional[Dict[str, Any]], totals: Dict[str, Any]) -> None:
    import torch

    tmp = run_dir / f"{CHECKPOINT}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    trainer.save(tmp)
    torch.save(trainer.state_dict(), tmp / _OPTIMIZER_FILE)
    _write_json(tmp / _STATE_FILE, {"iteration": iteration, "sampler": sampler.state(), "best": best,
                                    "totals": totals})
    shutil.rmtree(run_dir / CHECKPOINT, ignore_errors=True)
    tmp.rename(run_dir / CHECKPOINT)


def _finish(run_dir: Path, trainer, processor, paths: RunPaths, cfg: TrainingConfig,
            best: Optional[Dict[str, Any]], sft_run: Optional[str]) -> None:
    """The LoRA of the best validation (without validation, the last) merged into ``final/``."""
    rc = cfg.rl
    final = paths.rl_final(rc.beliefs, sft_run)
    source = _adapter_dir(run_dir, best["iteration"]) if best is not None else run_dir / CHECKPOINT
    tmp = final.with_name(final.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    trainer.merge_and_save(source, tmp, processor)
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    _write_json(run_dir / STATUS_FILE, {"status": "done", "merged": str(source), "best_validation": best})
    run_name = paths.rl_name(rc.beliefs, sft_run)
    print(f"{TAG} done; best validation {json.dumps(best)}; {source} merged into {final}, served as {run_name}",
          flush=True)


# ── The stage ───────────────────────────────────────────────────────────────

@contextlib.contextmanager
def _run_log(path):
    """stdout and stderr (the process's, libraries' included) appended to *path*."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.dup2(fd, 1)
        os.dup2(fd, 2)
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for f in (fd, *saved):
            os.close(f)


def _spawned_rank(rank: int, world: int, port: int, cfg: TrainingConfig, log: str) -> None:
    try:
        with _run_log(log):
            try:
                rank_main(rank, world, port, cfg)
            except BaseException:
                traceback.print_exc()
                raise
    except SystemExit as exc:
        if exc.code not in (None, 0):
            print(f"{TAG} rank {rank}: {exc.code}", flush=True)
            raise SystemExit(1)
    except BaseException as exc:  # noqa: BLE001 (reported; the parent stops the other ranks)
        print(f"{TAG} rank {rank} failed ({type(exc).__name__}: {exc}); see {log}", flush=True)
        raise SystemExit(1)


def _rank0_entry(world: int, port: int, cfg: TrainingConfig) -> None:
    try:
        rank_main(0, world, port, cfg)
    except SystemExit as exc:
        if exc.code not in (None, 0):
            print(exc.code, flush=True)
            raise SystemExit(1)
    except BaseException:  # noqa: BLE001 (its traceback is the job's output)
        traceback.print_exc()
        raise SystemExit(1)


def run_rl(cfg: TrainingConfig) -> None:
    from ..shared.student import visible_gpus

    rc, sh = cfg.rl, cfg.shared
    paths = RunPaths(sh.belief_student, cfg.teacher)
    init, sft_run = _start_model(cfg, paths)
    run_dir = paths.rl_dir(rc.beliefs, sft_run)
    status = _read_json(run_dir / STATUS_FILE)
    if status and status.get("status") == "done":
        print(f"{TAG} {run_dir} is done ({paths.rl_final(rc.beliefs, sft_run)}, served as {paths.rl_name(rc.beliefs, sft_run)}): remove that folder to train it again")
        return
    samples_stats = read_samples_stats(cfg, paths, TAG)
    train_file = paths.rl_episodes(TRAIN)
    if not train_file.exists() or train_file.stat().st_size == 0:
        # Before the run's folder is made: nothing to train on.
        raise SystemExit(f"{TAG} no rl episode in {train_file}: run create_training_data.py --stage generate on the "
                         f"{TRAIN} split, then --stage samples_prepare --subset {TRAIN}")
    fp = fingerprint(cfg, paths, init)
    check_fingerprint(run_dir, fp)
    run_dir.mkdir(parents=True, exist_ok=True)
    state = _read_json(run_dir / CHECKPOINT / _STATE_FILE)
    if state is None:
        # A fresh run: the files of an earlier attempt that left no checkpoint are removed.
        for name in (METRICS_FILE, VAL_FILE):
            (run_dir / name).unlink(missing_ok=True)
        for name in (ADAPTERS, LOGS, CHECKPOINT, TRAIN_LOG):
            shutil.rmtree(run_dir / name, ignore_errors=True)
    else:
        # A resumed run: the iterations after the checkpoint are run again.
        for path in [run_dir / METRICS_FILE, run_dir / VAL_FILE] + [log_path(run_dir, n) for n in RL_FILES]:
            drop_rows_after(path, "iteration", state["iteration"])
    _write_json(run_dir / CONFIG_FILE, {"fingerprint": fp, "config": cfg.to_dict(), "init_model": init,
                                        "samples_prepare": samples_stats})

    gpus = visible_gpus()
    if not gpus:
        raise SystemExit(f"{TAG} no GPU: stage rl trains on GPUs")
    world, port = len(gpus), dist.free_port()
    print(f"{TAG} run {run_dir} from {init}: {world} GPU(s) {','.join(gpus)}, one rank each", flush=True)
    if world == 1:
        _rank0_entry(1, port, cfg)
        return

    (run_dir / LOGS).mkdir(exist_ok=True)
    ctx = multiprocessing.get_context("spawn")
    procs = []
    saved = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        for rank, gpu in enumerate(gpus):
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu  # a spawned process starts with the parent's environment
            if rank == 0:
                proc = ctx.Process(target=_rank0_entry, args=(world, port, cfg), name="rl-rank0")
            else:
                log = str(run_dir / LOGS / f"rank{rank}.log")
                proc = ctx.Process(target=_spawned_rank, args=(rank, world, port, cfg, log), name=f"rl-rank{rank}")
            proc.start()
            procs.append(proc)
    finally:
        if saved is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = saved
    failed = _wait(procs)
    if failed:
        raise SystemExit(f"{TAG} rank(s) {', '.join(map(str, failed))} failed (rank 0: the output above; others: "
                         f"{run_dir / LOGS}); the next --stage rl resumes from {run_dir / CHECKPOINT}")


def _wait(procs: List[multiprocessing.Process]) -> List[int]:
    """Waits for the ranks; when one fails, the others are stopped (they would wait for it)."""
    while True:
        codes = [p.exitcode for p in procs]
        failed = [r for r, c in enumerate(codes) if c not in (None, 0)]
        if failed:
            time.sleep(5)  # let the failing rank's message reach the log
            for p in procs:
                if p.exitcode is None:
                    p.terminate()
            for p in procs:
                p.join()
            return failed
        if all(c == 0 for c in codes):
            return []
        time.sleep(2)
