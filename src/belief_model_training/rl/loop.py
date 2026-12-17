"""Stage rl: RL of the student belief model (GRPO-style over belief chains,
the PPO update of Agent-BRACE's BeliefStateLMTrainer; the agent is frozen),
on every GPU of the job.

The episodes are stage filter's (``filter/{teacher}/rl_episodes/{rl,val}.jsonl``): the train
set from the ``rl`` split, the validation set from the ``val`` split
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
             gold) or from its own init call (own); then scorer_samples - 1
             more replies to each chain's final-score call
    reward   per final-score reply r_j = gate_j (1 - (p_j - y)^2); per
             chain R = gate_chain * mean_j r_j (``reward``)
    groups   a group (the chains of one episode) whose R and r_j are all
             equal gives no gradient and is replaced by a new episode, up
             to ``refill_rounds`` more rollouts (dynamic sampling; the
             number replaced is summed over the ranks, the new episodes
             dealt again)
    update   advantages normalized within the group (a group stays on one
             rank): every init and update call of chain c gets
             (R_c - mean R) / std R over the group's chains; every
             final-score reply gets (r_j - mean r) / std r over the group's
             replies -> PPO on the LoRA over every rank -> the merged
             weights into each rank's engine (CUDA IPC)

Validation, before training and every ``val_every`` iterations: one greedy
chain per val episode (at most ``val_max_episodes``, dealt to the ranks);
s_T against y (AUROC, Brier) and the mean reward.  ``best_adapter/`` holds
the LoRA with the best validation AUROC (Brier on a tie; the start model's,
a zero LoRA, when none beats it); at the end it is merged into ``final/``,
the served ``{student}_rl`` / ``{student}_rl_own_init`` (from an SFT run:
``{student}_sft_{name}_rl`` / ``..._rl_own_init``).  With no val
episodes (or ``val_max_episodes`` 0) the last iteration's LoRA is merged.

A run resumes: every ``save_every`` iterations ``checkpoint/`` holds the
LoRA, the optimizer, the episode sampler and the best validation, and the
next job (any number of GPUs) goes on from there.  A run of other settings
or episodes stops the stage (remove its folder).

Progress (rank 0 in the job's log, every other rank in its own log): a
bar over the rank's chains of each rollout, refill and validation (off a
terminal a line per quarter); per iteration one line (iteration and share,
this job's elapsed time and ETA, reward, gate, parsed final scores, groups
with spread, samples, PPO KL, clip fraction, entropy, gradient norm, reply
tokens, truncated share, chain errors, seconds per phase); per validation
AUROC and Brier against the best so far; per checkpoint its time.

Outputs (``{student}/rl/`` or ``{student}/rl_own_init/`` from the base
student; ``{student}/sft/runs/{name}/rl/`` or ``.../rl_own_init/`` from SFT
run *name*): ``config.json``
(the fingerprint, the settings, the filter's stats), ``metrics.jsonl`` (one
line per iteration), ``validation.jsonl``, ``adapters/step_{n}/`` (every
``save_every`` iterations), ``best_adapter/``, ``checkpoint/``,
``status.json``, ``final/``; ``logs/rank{r}.log`` of the ranks after the
first.
"""

import hashlib
import json
import multiprocessing
import os
import random
import shutil
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from utils.models import SFT_DIR, student_weights
from utils.progress import StepBar, elapsed_eta

from ..filtering.run import load_selected_episodes, read_filter_stats
from ..shared.chain import SCORE, CallRecord, ChainResult
from ..shared.config import RunPaths, TrainingConfig
from ..shared.reward import chain_gate, mean, score_probability, score_reward
from ..shared.runs import DocumentStore, Episode
from . import dist
from .rollout import extra_score_replies, run_chains
from .trainer import Sample

TAG = "[stage rl]"
EPS = 1e-6
CONFIG_FILE, METRICS_FILE, VAL_FILE, STATUS_FILE = "config.json", "metrics.jsonl", "validation.jsonl", "status.json"
CHECKPOINT, BEST_ADAPTER, ADAPTERS, LOGS = "checkpoint", "best_adapter", "adapters", "logs"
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
    """The chains of one episode and their rewards."""

    def __init__(self, episode: Episode, chains: List[ChainResult], extras: List[List[CallRecord]]) -> None:
        self.episode = episode
        self.chains = chains
        # Per chain: its K final-score replies, the first attempt of its own
        # call (a parse retry's prompt is not the call's) and the extras on
        # the same prompt; the ones the reward R is the mean over.
        self.score_replies = [[c for c in ch.calls if c.kind == SCORE and c.attempt == 1][:1] + ex
                              for ch, ex in zip(chains, extras)]
        self.score_rewards = [[score_reward(c.reply, episode.y, c.finish_reason) for c in replies]
                              for replies in self.score_replies]
        self.gates = [chain_gate(ch) for ch in chains]
        self.rewards = [float(gate) * (mean(rs) or 0.0) for gate, rs in zip(self.gates, self.score_rewards)]

    @property
    def has_spread(self) -> bool:
        flat = [r for rs in self.score_rewards for r in rs]
        return bool(np.std(self.rewards) > 1e-8 or (len(flat) > 1 and np.std(flat) > 1e-8))

    def samples(self) -> Tuple[List[Sample], List[List[int]]]:
        """The trained calls of the group and the sample indices of each chain."""
        R = np.array(self.rewards)
        chain_adv = (R - R.mean()) / (R.std() + EPS) if R.std() > 1e-8 else np.zeros_like(R)
        flat = np.array([r for rs in self.score_rewards for r in rs])
        score_mean, score_std = (flat.mean(), flat.std()) if len(flat) else (0.0, 0.0)
        samples: List[Sample] = []
        units: List[List[int]] = []
        for ch, adv, replies, rs in zip(self.chains, chain_adv, self.score_replies, self.score_rewards):
            unit = []
            for c in ch.calls:
                if c.kind != SCORE and c.response_ids:
                    unit.append(len(samples))
                    samples.append(Sample(c.prompt_ids, c.response_ids, c.logprobs, float(adv)))
            for c, r in zip(replies, rs):
                if c.response_ids and score_std > 1e-8:
                    unit.append(len(samples))
                    samples.append(Sample(c.prompt_ids, c.response_ids, c.logprobs,
                                          float((r - score_mean) / (score_std + EPS))))
            units.append(unit)
        return samples, units


def _chain_bar(total: int, desc: Optional[str]) -> Optional[StepBar]:
    """A bar over *total* chains (None: no *desc*, or no chain)."""
    return StepBar(total, desc, unit="chain", report_every=CHAIN_REPORT_EVERY) if desc and total else None


def _chains(jobs: List[Tuple[Episode, str]], engine, store: DocumentStore, temperature: float,
            desc: Optional[str]) -> List[ChainResult]:
    """``run_chains`` under a bar *desc* (None: no bar)."""
    bar = _chain_bar(len(jobs), desc)
    try:
        return run_chains(jobs, engine, store, temperature, on_done=bar.update if bar else None)
    finally:
        if bar:
            bar.close()


def rollout_groups(episodes: List[Episode], engine, store: DocumentStore, cfg: TrainingConfig,
                   desc: Optional[str] = None) -> List[Group]:
    """The groups of *episodes*; *desc*: a progress bar over their chains."""
    rc = cfg.rl
    jobs = [(ep, rc.beliefs) for ep in episodes for _ in range(rc.group_size)]
    chains = _chains(jobs, engine, store, rc.temperature, desc)
    extras = extra_score_replies(chains, engine, rc.scorer_samples - 1, rc.temperature)
    G = rc.group_size
    return [Group(ep, chains[k * G:(k + 1) * G], extras[k * G:(k + 1) * G]) for k, ep in enumerate(episodes)]


def rollout_sums(groups: List[Group]) -> Dict[str, float]:
    """The counts and sums of one rank's rollouts (``rollout_stats`` combines the ranks')."""
    chains = [ch for g in groups for ch in g.chains]
    calls = [c for ch in chains for c in ch.calls]
    replies = [c for g in groups for rs in g.score_replies for c in rs]
    return {
        "groups": len(groups), "groups_with_spread": sum(g.has_spread for g in groups), "chains": len(chains),
        "chain_errors": sum(ch.error is not None for ch in chains), "calls": len(calls),
        "truncated": sum(c.finish_reason == "length" for c in calls),
        "prompt_too_long": sum(c.finish_reason == "prompt_too_long" for c in calls),
        "prompt_tokens": sum(len(c.prompt_ids) for c in calls),
        "response_tokens": sum(len(c.response_ids) for c in calls),
        "gates": sum(float(x) for g in groups for x in g.gates),
        "score_replies": len(replies),
        "score_parsed": sum(score_probability(c.reply, c.finish_reason) is not None for c in replies),
        "reward": sum(r for g in groups for r in g.rewards), "y": sum(float(g.episode.y) for g in groups),
    }


def rollout_stats(parts: List[Dict[str, float]]) -> Dict[str, Any]:
    s = {k: sum(p[k] for p in parts) for k in parts[0]}
    n_calls, n_chains, n_groups = max(s["calls"], 1), max(s["chains"], 1), max(s["groups"], 1)
    return {
        "groups": int(s["groups"]), "groups_with_spread": int(s["groups_with_spread"]), "chains": int(s["chains"]),
        "chain_errors": int(s["chain_errors"]), "calls_per_chain": s["calls"] / n_chains,
        "truncated_rate": s["truncated"] / n_calls, "prompt_too_long": int(s["prompt_too_long"]),
        "mean_prompt_tokens": s["prompt_tokens"] / n_calls, "mean_response_tokens": s["response_tokens"] / n_calls,
        "gate_rate": s["gates"] / n_chains,
        "score_parse_rate": s["score_parsed"] / max(s["score_replies"], 1),
        "reward": s["reward"] / n_chains, "y_rate": s["y"] / n_groups,
        "generated_tokens": int(s["response_tokens"]),
    }


# ── Validation ──────────────────────────────────────────────────────────────

def validate_rows(val: List[Episode], engine, store: DocumentStore, cfg: TrainingConfig,
                  desc: Optional[str] = None) -> List[Dict[str, Any]]:
    """One greedy chain per episode of *val*: its y, s_T, reward and gate
    (*desc*: a progress bar over the chains)."""
    rows = []
    for ch in _chains([(ep, cfg.rl.beliefs) for ep in val], engine, store, 0.0, desc):
        gate = chain_gate(ch)
        first = next((c for c in ch.calls if c.kind == SCORE and c.attempt == 1), None)
        r = score_reward(first.reply, ch.episode.y, first.finish_reason) if first else 0.0
        rows.append({"y": float(ch.episode.y), "s_T": ch.s_T, "reward": float(gate) * r, "gate": float(gate)})
    return rows


def validation_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    from evaluation.shared.measures import auroc, brier

    out: Dict[str, Any] = {"n": len(rows), "with_s_T": sum(r["s_T"] is not None for r in rows),
                           "reward": mean(r["reward"] for r in rows), "gate_rate": mean(r["gate"] for r in rows)}
    scored = [r for r in rows if r["s_T"] is not None]
    if scored:
        y, s = np.array([r["y"] for r in scored]), np.array([float(r["s_T"]) for r in scored])
        out.update(brier=float(brier(y, s)), mean_s_T=float(s.mean()),
                   auroc=float(auroc(y, s)) if len(set(y.tolist())) == 2 else None)
    return out


def _num(value: Any, fmt: str) -> str:
    return "-" if value is None else format(value, fmt)


def _validation_text(v: Dict[str, Any], short: bool = False) -> str:
    """A validation row in a few words (AUROC and Brier of s_T against y; with
    not *short* also the reward, gate and counts)."""
    text = f"AUROC {_num(v.get('auroc'), '.3f')}, Brier {_num(v.get('brier'), '.4f')}"
    if short:
        return text
    return (f"{text}, reward {_num(v.get('reward'), '.4f')}, gate {_num(v.get('gate_rate'), '.3f')}, "
            f"mean s_T {_num(v.get('mean_s_T'), '.3f')} (n {v.get('n')}, with s_T {v.get('with_s_T')})")


def _iteration_text(row: Dict[str, Any]) -> str:
    """An iteration's row of ``metrics.jsonl`` in one line: the rollout
    (reward, gate, parsed final scores, groups with reward spread, trained
    samples), the update (KL to the rollout policy, clip fraction, entropy,
    KL loss, gradient norm), the replies (mean tokens, truncated share, chain
    errors) and the seconds of each phase."""
    update = [f"kl {_num(row.get('ppo_kl'), '.4f')}", f"clip {_num(row.get('pg_clipfrac'), '.3f')}"]
    if row.get("entropy") is not None:
        update.append(f"ent {row['entropy']:.3f}")
    if row.get("kl_loss") is not None:
        update.append(f"kl_ref {row['kl_loss']:.4f}")
    update.append(f"grad {_num(row.get('grad_norm'), '.3f')}")
    return (f"reward {row['reward']:.4f} gate {row['gate_rate']:.3f} parse {row['score_parse_rate']:.2f} "
            f"spread {row['groups_with_spread']}/{row['groups']} samples {row.get('n_samples', 0)} | "
            f"{' '.join(update)} | reply {row['mean_response_tokens']:.0f} tok, trunc "
            f"{100 * row['truncated_rate']:.1f}%, errors {row['chain_errors']} | rollout {row['rollout_seconds']}s "
            f"update {row['update_seconds']}s sync {row['sync_seconds']}s")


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
    from ..filtering.run import RL_SETS

    rl = {k: v for k, v in cfg.to_dict()["rl"].items() if k not in _NOT_IN_FINGERPRINT}
    return {"student": cfg.shared.belief_student, "teacher": cfg.teacher, "init_model": init,
            "max_seq_len": cfg.shared.max_seq_len, "seed": cfg.shared.seed,
            "lora_target_modules": list(cfg.sft.lora_target_modules), "rl": rl,
            "episodes_sha256": {s: _digest(paths.rl_episodes(RL_SETS[s])) for s in ("train", "val")}}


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

    episodes = load_selected_episodes(cfg, paths, "train", tag=f"{TAG} rl")
    val = load_selected_episodes(cfg, paths, "val", tag=f"{TAG} val")
    if not episodes:
        raise SystemExit(f"{TAG} no rl episode: run --stage generate on the rl split, then --stage filter")
    random.Random(sh.seed).shuffle(val)
    if rc.val_max_episodes is not None:
        val = val[:rc.val_max_episodes]
    my_val = my_share(val, ranks)

    store = DocumentStore()
    processor = load_processor(init)
    # The engine first: vLLM takes its share of the GPU before the trainer loads.
    t0 = time.time()
    engine = (engine_factory or _default_engine)(init, cfg)
    say(f"{TAG} vLLM engine ready in {tqdm.format_interval(time.time() - t0)}")
    t0 = time.time()
    trainer = BeliefPPOTrainer(init, cfg, ranks, device, seed=sh.seed)
    trainer.set_pad_id(processor)
    say(f"{TAG} trainer ready in {tqdm.format_interval(time.time() - t0)}")
    sampler = EpisodeSampler(episodes, sh.seed)

    state = _read_json(run_dir / CHECKPOINT / _STATE_FILE)
    start, best = 1, None
    if state is not None:
        trainer.load(run_dir / CHECKPOINT)
        trainer.load_state_dict(torch.load(run_dir / CHECKPOINT / _OPTIMIZER_FILE, map_location=device,
                                           weights_only=False))
        sampler.load(state["sampler"])
        start, best = state["iteration"] + 1, state["best"]
        engine.update_weights(trainer.merged_weights())
        say(f"{TAG} resumed after iteration {state['iteration']} ({run_dir / CHECKPOINT}); best validation {best}")

    say(f"{TAG} {len(episodes)} rl episodes, {len(val)} val episodes; {ranks.world} GPU(s); per iteration "
        f"{rc.episodes_per_batch} episodes x {rc.group_size} chains x {rc.scorer_samples} final scores; LoRA r "
        f"{rc.lora_r}, lr {rc.learning_rate:g}")

    def run_validation(iteration: int, best: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not val:
            return best
        t0 = time.time()
        desc = f"{TAG} validation {iteration} (rank {ranks.rank}: {len(my_val)} of {len(val)} episodes)"
        rows = [r for part in dist.gather(ranks, validate_rows(my_val, engine, store, cfg, desc)) for r in part]
        improved = False
        if ranks.main:
            v = {"iteration": iteration, **validation_metrics(rows), "seconds": round(time.time() - t0, 1)}
            _log(run_dir / VAL_FILE, v)
            improved = _better(v, best)
            say(f"{TAG} validation {iteration}: {_validation_text(v)} in {tqdm.format_interval(v['seconds'])}; "
                + ("new best" if improved else f"best still iteration {best['iteration']} "
                   f"({_validation_text(best, short=True)})"))
            if improved:
                best = v
                trainer.save(run_dir / BEST_ADAPTER)
                say(f"{TAG} best adapter saved: {run_dir / BEST_ADAPTER}")
        return dist.broadcast(ranks, best)

    if start == 1:
        best = run_validation(0, None)

    job_start = time.time()
    for iteration in range(start, rc.num_iterations + 1):
        t0 = time.time()
        where = f"{TAG} iteration {iteration}/{rc.num_iterations}"
        mine = my_share(sampler.next(rc.episodes_per_batch), ranks)
        groups = rollout_groups(mine, engine, store, cfg,
                                desc=f"{where} rollout (rank {ranks.rank}: {len(mine)} episodes)")
        all_groups = list(groups)
        for refill in range(1, rc.refill_rounds + 1):
            missing = sum(dist.gather(ranks, sum(not g.has_spread for g in groups)))
            if not missing:
                break
            say(f"{where}: {missing} group(s) without reward spread, replaced (refill {refill}/{rc.refill_rounds})")
            groups = [g for g in groups if g.has_spread]
            mine = my_share(sampler.next(missing), ranks)
            new = rollout_groups(mine, engine, store, cfg,
                                 desc=f"{where} refill {refill} (rank {ranks.rank}: {len(mine)} episodes)")
            all_groups += new
            groups += new
        groups = [g for g in groups if g.has_spread]
        t_rollout = time.time() - t0

        samples: List[Sample] = []
        units: List[List[int]] = []
        for g in groups:
            s, u = g.samples()
            units += [[i + len(samples) for i in unit] for unit in u]
            samples += s
        t1 = time.time()
        stats = trainer.update(samples, units, iteration)
        t_update = time.time() - t1
        t2 = time.time()
        if stats.get("n_samples"):
            engine.update_weights(trainer.merged_weights())
        t_sync = time.time() - t2

        parts = dist.gather(ranks, {**rollout_sums(all_groups), "trained_groups": len(groups),
                                    "rollout_seconds": t_rollout})
        if ranks.main:
            row = {"iteration": iteration, **rollout_stats([{k: v for k, v in p.items()
                                                             if k not in ("trained_groups", "rollout_seconds")}
                                                            for p in parts]),
                   "trained_groups": sum(p["trained_groups"] for p in parts), **stats,
                   "rollout_seconds": round(max(p["rollout_seconds"] for p in parts), 1),
                   "rollout_seconds_min_rank": round(min(p["rollout_seconds"] for p in parts), 1),
                   "update_seconds": round(t_update, 1), "sync_seconds": round(t_sync, 1),
                   "seconds": round(time.time() - t0, 1), "gpus": ranks.world}
            row["generated_tokens_per_s"] = round(row["generated_tokens"] / max(t_rollout, 1e-6))
            _log(run_dir / METRICS_FILE, row)
            timing = elapsed_eta(time.time() - job_start, iteration - start + 1, rc.num_iterations - start + 1)
            say(f"{where} ({100 * iteration / rc.num_iterations:.0f}%) [{timing}] {_iteration_text(row)}")

        if iteration % rc.val_every == 0 or iteration == rc.num_iterations:
            best = run_validation(iteration, best)
        if ranks.main and (iteration % rc.save_every == 0 or iteration == rc.num_iterations):
            t2 = time.time()
            _save_checkpoint(run_dir, iteration, trainer, sampler, best)  # the replicas are identical
            say(f"{TAG} checkpoint of iteration {iteration} saved ({run_dir / CHECKPOINT}, "
                f"{run_dir / ADAPTERS / f'step_{iteration}'}) in {tqdm.format_interval(time.time() - t2)}")

    if ranks.main:
        _finish(run_dir, trainer, processor, paths, cfg, best, sft_run)
    dist.barrier(ranks)
    engine.shutdown()
    dist.close(ranks)


def _save_checkpoint(run_dir: Path, iteration: int, trainer, sampler: EpisodeSampler,
                     best: Optional[Dict[str, Any]]) -> None:
    import torch

    trainer.save(run_dir / ADAPTERS / f"step_{iteration}")
    tmp = run_dir / f"{CHECKPOINT}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    trainer.save(tmp)
    torch.save(trainer.state_dict(), tmp / _OPTIMIZER_FILE)
    _write_json(tmp / _STATE_FILE, {"iteration": iteration, "sampler": sampler.state(), "best": best})
    shutil.rmtree(run_dir / CHECKPOINT, ignore_errors=True)
    tmp.rename(run_dir / CHECKPOINT)


def _finish(run_dir: Path, trainer, processor, paths: RunPaths, cfg: TrainingConfig,
            best: Optional[Dict[str, Any]], sft_run: Optional[str]) -> None:
    """The best (or, without validation, the last) LoRA merged into ``final/``."""
    rc = cfg.rl
    final = paths.rl_final(rc.beliefs, sft_run)
    source = run_dir / BEST_ADAPTER if best is not None else run_dir / CHECKPOINT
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

def _spawned_rank(rank: int, world: int, port: int, cfg: TrainingConfig, log: str) -> None:
    from ..sft.train import _run_log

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
    filter_stats = read_filter_stats(cfg, paths, TAG, ("rl",))
    fp = fingerprint(cfg, paths, init)
    check_fingerprint(run_dir, fp)
    run_dir.mkdir(parents=True, exist_ok=True)
    if not (run_dir / CHECKPOINT / _STATE_FILE).exists():
        # A fresh run: the files of an earlier attempt that left no checkpoint are removed.
        for name in (METRICS_FILE, VAL_FILE):
            (run_dir / name).unlink(missing_ok=True)
        for name in (BEST_ADAPTER, ADAPTERS, LOGS, CHECKPOINT):
            shutil.rmtree(run_dir / name, ignore_errors=True)
        for old in run_dir.glob("step_*"):  # the full checkpoints of the earlier full-parameter trainer
            shutil.rmtree(old, ignore_errors=True)
    _write_json(run_dir / CONFIG_FILE, {"fingerprint": fp, "config": cfg.to_dict(), "init_model": init,
                                        "filter": filter_stats})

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
