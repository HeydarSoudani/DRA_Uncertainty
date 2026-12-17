#!/usr/bin/env python3
"""GPU check of stage rl (temporary; remove once stage rl has run on real data).

Uses real episodes (the val split of --dataset with the teacher's gold
beliefs, no filter files needed) and writes only under --out.

  --check engine   one GPU: the async vLLM engine (rollout throughput at
                   the chain counts of --episodes), the trainer (a PPO update
                   on the last rollouts at each --budgets token budget, then
                   one with vLLM's log-probs: tokens/s, peak memory), the IPC
                   weight sync (time, and that vLLM serves the LoRA's weights
                   afterwards), the kernels in use; asserts: a reply ends with
                   the end-of-turn token, the first PPO ratio is 1, the
                   vLLM / trainer log-prob gap, the sync
  --check loop     every GPU of the job: stage rl's rank_main for --iterations
                   iterations (then once more to test the resume), on those
                   episodes, with the YAML's rl settings scaled down; then the
                   seconds per phase and the log-prob gap of each iteration

Both log the GPUs' utilisation and memory once a second (nvidia-smi;
{engine,loop}_gpu.csv, per phase in the engine check).  --set rl.key=value
changes a setting of the YAML for the run (a sweep: one call per value), e.g.
--set rl.vllm_gpu_memory_utilization=0.3 --set rl.gradient_checkpointing=0.5.

Run inside a GPU job from the repo root, e.g.
  source scripts/_activate.sh
  python experiments/training/rl_gpu_check.py --check engine --out /scratch-shared/$USER/rl_check
  python experiments/training/rl_gpu_check.py --check engine --out /scratch-shared/$USER/rl_check_b \
      --episodes 8 16 32 --budgets 16384 32768 --set rl.vllm_gpu_memory_utilization=0.3
  python experiments/training/rl_gpu_check.py --check loop --out /scratch-shared/$USER/rl_check
"""

import argparse
import contextlib
import json
import random
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

TEACHER = "qwen3.8_27b_vllm"


def episodes(cfg, dataset: str, n: int):
    from belief_model_training.shared.runs import load_episodes

    eps = load_episodes(cfg.inference_output, [dataset], "val", ["oss_20b"], cfg.shared.retriever, TEACHER,
                        cfg.shared.agent_backend, tag="[check]")
    eps = [e for e in eps if e.gold_beliefs]
    random.Random(0).shuffle(eps)
    return eps[:n]


def kernels() -> dict:
    import importlib.util

    from belief_model_training.shared.student import attention_implementation

    out = {m: importlib.util.find_spec(m) is not None for m in ("causal_conv1d", "flash_attn", "fla")}
    out["trainer_attention"] = attention_implementation()
    try:
        import transformers.models.qwen3_5.modeling_qwen3_5 as q
        out["transformers_conv1d"] = getattr(q.causal_conv1d_fn, "__module__", "?")
    except Exception as e:  # noqa: BLE001
        out["transformers_conv1d"] = f"error {e}"
    return out


class GpuMonitor:
    """nvidia-smi once a second on the job's GPUs: per phase (``phase``) the
    seconds, the mean and peak utilisation and the peak memory (every process
    on the GPU, so vLLM's share too); every sample in *csv*."""

    def __init__(self, csv: Path) -> None:
        self.csv = csv
        self.rows = []  # (time, phase, gpu, utilisation %, memory MiB)
        self._phase = "idle"
        self._proc = None
        try:
            self._proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits",
                 "-lms", "1000"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError as e:
            print(f"[check] no nvidia-smi ({e}): no utilisation log", flush=True)
            return
        threading.Thread(target=self._read, name="gpu-monitor", daemon=True).start()

    def _read(self) -> None:
        for line in self._proc.stdout:
            try:
                gpu, util, mem = (int(x) for x in line.split(","))
            except ValueError:
                continue
            self.rows.append((time.time(), self._phase, gpu, util, mem))

    @contextlib.contextmanager
    def phase(self, name: str):
        old, self._phase = self._phase, name
        try:
            yield
        finally:
            self._phase = old

    def summary(self) -> dict:
        out = {}
        for name in dict.fromkeys(r[1] for r in self.rows):
            rows = [r for r in self.rows if r[1] == name]
            gpus = len({r[2] for r in rows})
            out[name] = {"seconds": round(len(rows) / gpus), "mean_util": round(sum(r[3] for r in rows) / len(rows)),
                         "max_util": max(r[3] for r in rows), "peak_memory_gb": round(max(r[4] for r in rows) / 1024, 1)}
        return out

    def close(self) -> dict:
        if self._proc is not None:
            self._proc.terminate()
        self.csv.parent.mkdir(parents=True, exist_ok=True)
        self.csv.write_text("time,phase,gpu,utilization,memory_mib\n"
                            + "".join(f"{t:.1f},{ph},{g},{u},{m}\n" for t, ph, g, u, m in self.rows))
        summary = self.summary()
        print("[check] GPU by phase (seconds, mean / peak utilisation %, peak memory GB of every process):", flush=True)
        for name, v in summary.items():
            print(f"[check]   {name:<28} {v['seconds']:>5}s  util {v['mean_util']:>3} / {v['max_util']:>3}  "
                  f"mem {v['peak_memory_gb']}", flush=True)
        print(f"[check] GPU samples: {self.csv}", flush=True)
        return summary


def _all_samples(groups, fallback_rng):
    """The trained samples of *groups* and each chain's sample indices; without
    reward spread every call gets a random advantage, to time the update anyway."""
    from belief_model_training.rl.trainer import Sample

    samples, units = [], []
    for g in groups:
        s, u = g.samples()
        units += [[i + len(samples) for i in unit] for unit in u]
        samples += s
    if samples:
        return samples, units, True
    for g in groups:
        for ch in g.chains:
            unit = []
            for c in ch.calls:
                if c.response_ids:
                    unit.append(len(samples))
                    samples.append(Sample(c.prompt_ids, c.response_ids, c.logprobs, fallback_rng.choice([-1.0, 1.0])))
            units.append(unit)
    return samples, units, False


def check_engine(args, cfg) -> None:
    import torch

    from belief_model_training.rl import dist
    from belief_model_training.rl.loop import rollout_groups
    from belief_model_training.rl.rollout import AsyncRolloutEngine
    from belief_model_training.rl.trainer import BeliefPPOTrainer, Sample
    from belief_model_training.shared.runs import DocumentStore
    from belief_model_training.shared.student import end_of_turn_id, load_processor

    out_dir = Path(args.out)
    rc = cfg.rl
    report = {"kernels": kernels(), "model": args.model, "settings": {
        "vllm_gpu_memory_utilization": rc.vllm_gpu_memory_utilization, "vllm_max_num_seqs": rc.vllm_max_num_seqs,
        "group_size": rc.group_size, "scorer_samples": rc.scorer_samples, "temperature": rc.temperature,
        "gradient_checkpointing": rc.gradient_checkpointing, "lora_r": rc.lora_r,
        "ppo_mini_batch_chains": rc.ppo_mini_batch_chains, "max_seq_len": cfg.shared.max_seq_len}}
    print(json.dumps(report["kernels"]), flush=True)
    print(f"[check] settings: {json.dumps(report['settings'])}", flush=True)
    monitor = GpuMonitor(out_dir / "engine_gpu.csv")
    asserts = {}

    def used_gb() -> float:
        free, total = torch.cuda.mem_get_info()
        return round((total - free) / 1e9, 1)

    with monitor.phase("engine_start"):
        t = time.time()
        engine = AsyncRolloutEngine(args.model, gpu_memory_utilization=rc.vllm_gpu_memory_utilization,
                                    max_model_len=cfg.shared.max_seq_len, max_num_seqs=rc.vllm_max_num_seqs,
                                    enable_prefix_caching=rc.vllm_enable_prefix_caching)
        report["engine_start_s"] = round(time.time() - t, 1)
    report["memory_after_engine_gb"] = used_gb()
    store = DocumentStore()
    eps = episodes(cfg, args.dataset, max(args.episodes))
    print(f"[check] engine ready in {report['engine_start_s']}s, {report['memory_after_engine_gb']} GB used; "
          f"{len(eps)} episodes", flush=True)

    # T1: rollout throughput (group_size chains per episode; the prefix cache emptied before each,
    # as after a weight sync, so a rollout does not reuse the prompts of the one before).
    rollouts = {}
    groups = None
    for n_ep in args.episodes:
        batch = eps[:n_ep]
        n_chains = len(batch) * rc.group_size
        engine._run(engine.llm.reset_prefix_cache())
        with monitor.phase(f"rollout_{n_chains}_chains"):
            t = time.time()
            groups = rollout_groups(batch, engine, store, cfg)
            dt = time.time() - t
        calls = [c for g in groups for ch in g.chains for c in ch.calls]
        calls += [c for g in groups for rs in g.score_replies for c in rs[1:]]  # the extra final scores
        gen = sum(len(c.response_ids) for c in calls)
        prompt = sum(len(c.prompt_ids) for c in calls)
        chains = [ch for g in groups for ch in g.chains]
        rollouts[n_chains] = {
            "seconds": round(dt, 1), "calls": len(calls), "generated_tokens_per_s": round(gen / dt),
            "prompt_tokens_per_s": round(prompt / dt), "mean_prompt": round(prompt / max(len(calls), 1)),
            "mean_reply": round(gen / max(len(calls), 1)),
            "truncated": sum(c.finish_reason == "length" for c in calls),
            "chain_errors": sum(ch.error is not None for ch in chains),
            "gate_rate": round(sum(float(x) for g in groups for x in g.gates) / max(len(chains), 1), 3),
            "mean_reward": round(sum(r for g in groups for r in g.rewards) / max(len(chains), 1), 4),
            "groups_with_spread": f"{sum(g.has_spread for g in groups)}/{len(groups)}"}
        print(f"[check] rollout {n_chains} chains: {json.dumps(rollouts[n_chains])}", flush=True)
    report["rollout"] = rollouts
    report["memory_after_rollouts_gb"] = used_gb()

    # A1: a reply that ended by itself ends with the end-of-turn token (the stop decision is trained, as in SFT).
    processor = load_processor(args.model)
    eot = end_of_turn_id(processor)
    stopped = [c for g in groups for ch in g.chains for c in ch.calls if c.finish_reason == "stop" and c.response_ids]
    with_eot = sum(c.response_ids[-1] == eot for c in stopped)
    asserts["end_of_turn_in_reply"] = {"ok": bool(stopped) and with_eot == len(stopped), "replies": len(stopped),
                                       "ending_with_end_of_turn": with_eot, "end_of_turn_id": eot}
    print(f"[check] A1 end of turn: {json.dumps(asserts['end_of_turn_in_reply'])}", flush=True)

    # T3: the trainer next to the engine; PPO updates on the last rollouts.
    with monitor.phase("trainer_load"):
        trainer = BeliefPPOTrainer(args.model, cfg, dist.Ranks(), torch.device("cuda"), seed=0)
        trainer.set_pad_id(processor)
    report["memory_after_trainer_gb"] = used_gb()
    samples, units, real = _all_samples(groups, random.Random(0))
    tokens = sum(len(s) for s in samples)
    report["update_samples"] = {"samples": len(samples), "chains": len(units), "tokens": tokens,
                                "real_advantages": real}
    print(f"[check] update samples: {json.dumps(report['update_samples'])}", flush=True)

    # A2: before any step, the training forward gives the old log-probs (the first PPO ratio is 1).
    probe = trainer._groups(samples, list(range(len(samples))))[-1][:4]  # the shortest rows
    old, _ = trainer._no_grad_log_probs(samples, probe, adapter=True, entropy=False)
    trainer.model.train()
    new, _ = trainer._forward([samples[i] for i in probe], grad=True)
    diff = max(float((new[k].detach() - old[i]).abs().max()) for k, i in enumerate(probe))
    del new
    asserts["first_ratio_is_one"] = {"ok": diff < 1e-2, "max_abs_logprob_difference": diff, "samples": len(probe)}
    print(f"[check] A2 first ratio: {json.dumps(asserts['first_ratio_is_one'])}", flush=True)

    updates = []
    runs = [(b, False) for b in args.budgets] + [(args.budgets[0], True)]
    for budget, rollout_lps in runs:
        name = f"update_{budget}_tokens" + ("_rollout_logprobs" if rollout_lps else "")
        trainer.budget, rc.use_rollout_log_probs = budget, rollout_lps
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        row = {"max_tokens_per_micro_batch": budget, "use_rollout_log_probs": rollout_lps}
        try:
            with monitor.phase(name):
                t = time.time()
                stats = trainer.update(samples, units, iteration=len(updates) + 1)
                dt = time.time() - t
            passes = 1 if rollout_lps else 2  # the old log-probs' pass and the training pass
            row.update(seconds=round(dt, 1), tokens_per_s=round(tokens * passes / dt),
                       peak_trainer_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu_used_gb=used_gb(), **stats)
        except torch.OutOfMemoryError:
            trainer.optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            row["out_of_memory"] = True
        updates.append(row)
        print(f"[check] {name}: {json.dumps(row)}", flush=True)
    rc.use_rollout_log_probs = False
    report["updates"] = updates
    first = next((u for u in updates if "rollout_logprob_gap" in u), None)
    if first:  # the first update's old log-probs are the start model's: vLLM against the trainer, same weights
        asserts["vllm_trainer_logprob_gap"] = {"ok": first["rollout_logprob_gap"] < 0.05,
                                               "mean_abs_gap_per_token": first["rollout_logprob_gap"]}
        print(f"[check] A3 vLLM / trainer log-prob gap: {json.dumps(asserts['vllm_trainer_logprob_gap'])}", flush=True)

    # T2: IPC weight sync; afterwards vLLM must score its own replies as the trainer does.
    with monitor.phase("sync"):
        t = time.time()
        engine.update_weights(trainer.merged_weights())
        report["sync_seconds"] = round(time.time() - t, 1)
    probe = [c for g in groups for ch in g.chains for c in ch.calls if c.response_ids][:8]
    gens = engine.generate_many([(c.messages, 256) for c in probe], temperature=1.0)
    fresh = [Sample(g[0].prompt_ids, g[0].response_ids, g[0].logprobs, 0.0) for g in gens if g[0].response_ids]
    # vLLM sampled at temperature 1: the trainer's log-probs at 1 too.
    temperature, rc.temperature = rc.temperature, 1.0
    lps, _ = trainer._no_grad_log_probs(fresh, list(range(len(fresh))), adapter=True, entropy=False)
    gap_lora = sum(float((torch.tensor(s.rollout_log_probs, device="cuda") - lps[i]).abs().mean())
                   for i, s in enumerate(fresh)) / max(len(fresh), 1)
    lps0, _ = trainer._no_grad_log_probs(fresh, list(range(len(fresh))), adapter=False, entropy=False)
    gap_base = sum(float((torch.tensor(s.rollout_log_probs, device="cuda") - lps0[i]).abs().mean())
                   for i, s in enumerate(fresh)) / max(len(fresh), 1)
    rc.temperature = temperature
    asserts["sync"] = {"gap_to_trained": gap_lora, "gap_to_start_model": gap_base,
                       "ok": gap_lora < gap_base or gap_base < 1e-3}
    print(f"[check] sync: {report['sync_seconds']}s; {json.dumps(asserts['sync'])} (the gap to the trained "
          "weights should be the smaller one)", flush=True)
    report["peak_gpu_gb_total"] = used_gb()
    report["asserts"] = asserts
    report["gpu_by_phase"] = monitor.close()
    out = out_dir / "engine_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"[check] asserts: " + ", ".join(f"{k} {'ok' if v['ok'] else 'FAILED'}" for k, v in asserts.items()), flush=True)
    print(f"[check] report: {out}", flush=True)
    engine.shutdown()


def _patch(cfg, args, out: Path):
    from belief_model_training.rl import loop
    from belief_model_training.shared.config import RunPaths

    eps = episodes(cfg, args.dataset, 2 * cfg.rl.episodes_per_batch + 8)
    train, val = eps[:-8], eps[-8:]
    RunPaths.rl_dir = lambda self, beliefs, sft_run=None: out / "run"
    RunPaths.rl_final = lambda self, beliefs, sft_run=None: out / "final"
    loop._start_model = lambda cfg, paths: (str(args.model), None)
    loop.load_selected_episodes = lambda cfg, paths, set_name, tag: list(train if set_name == "train" else val)


def _rank(rank, world, port, args):
    cfg = _config(args)
    _patch(cfg, args, Path(args.out) / "loop")
    from belief_model_training.rl import loop
    loop.rank_main(rank, world, port, cfg)


def _config(args, iterations=None):
    from belief_model_training.shared.config import load_config

    return load_config(str(REPO / "experiments/configs/belief_training.yaml"), {
        "rl.num_iterations": iterations or args.iterations, "rl.val_every": 1, "rl.save_every": 1,
        "rl.val_max_episodes": 8, "rl.episodes_per_batch": args.loop_episodes, **_overrides(args)})


def _overrides(args) -> dict:
    """--set key=value as config overrides (the value read as YAML)."""
    import yaml

    out = {}
    for item in args.set:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set {item}: key=value")
        out[key] = yaml.safe_load(value)
    return out


def _loop_summary(out: Path) -> None:
    """The run's iterations (seconds per phase, the rollout's and the update's
    numbers) and the log-prob gap over them (the sampler must follow the trainer)."""
    path = out / "run" / "metrics.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    keys = ("iteration", "chains", "generated_tokens_per_s", "rollout_seconds", "update_seconds", "sync_seconds",
            "seconds", "gate_rate", "score_parse_rate", "groups_with_spread", "groups", "n_samples", "ppo_kl",
            "pg_clipfrac", "grad_norm", "rollout_logprob_gap")
    for r in rows:
        print(f"[check] {json.dumps({k: r.get(k) for k in keys})}", flush=True)
    gaps = [r["rollout_logprob_gap"] for r in rows if r.get("rollout_logprob_gap") is not None]
    if gaps:
        ok = max(gaps) <= 2 * gaps[0] + 0.01
        print(f"[check] log-prob gap per iteration {[round(g, 4) for g in gaps]}: "
              f"{'flat' if ok else 'GROWING (the engine does not follow the trainer)'}", flush=True)


def check_loop(args) -> None:
    from belief_model_training.shared.student import visible_gpus

    out = Path(args.out) / "loop"
    shutil.rmtree(out, ignore_errors=True)
    gpus = visible_gpus()
    monitor = GpuMonitor(Path(args.out) / "loop_gpu.csv")
    try:
        _loop_rounds(args, out, gpus, monitor)
    finally:
        monitor.close()
    _loop_summary(out)


def _loop_rounds(args, out: Path, gpus, monitor: "GpuMonitor") -> None:
    import multiprocessing as mp
    import os

    from belief_model_training.rl import dist

    for rounds, iterations in (("first", args.iterations), ("resume", args.iterations + 1)):
        args_round = argparse.Namespace(**{**vars(args), "iterations": iterations})
        if rounds == "resume":
            shutil.rmtree(out / "final", ignore_errors=True)
            (out / "run" / "status.json").unlink(missing_ok=True)
        port = dist.free_port()
        ctx = mp.get_context("spawn")
        procs = []
        saved = os.environ.get("CUDA_VISIBLE_DEVICES")
        for rank, gpu in enumerate(gpus):
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu
            p = ctx.Process(target=_rank, args=(rank, len(gpus), port, args_round))
            p.start()
            procs.append(p)
        if saved is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = saved
        with monitor.phase(f"loop_{rounds}"):
            for p in procs:
                p.join()
        print(f"[check] loop ({rounds}, {len(gpus)} GPUs): exit codes {[p.exitcode for p in procs]}", flush=True)
        if any(p.exitcode for p in procs):
            return
    print(f"[check] metrics: {out / 'run' / 'metrics.jsonl'}; validation: {out / 'run' / 'validation.jsonl'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", choices=["engine", "loop"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B", help="the start model (default: the base student)")
    ap.add_argument("--dataset", default="infoseek_hard")
    ap.add_argument("--episodes", type=int, nargs="+", default=[2, 8, 16],
                    help="engine: episodes per rollout (x rl.group_size chains)")
    ap.add_argument("--iterations", type=int, default=2, help="loop: iterations (then one more, resumed)")
    ap.add_argument("--loop-episodes", type=int, default=4, help="loop: episodes per iteration")
    ap.add_argument("--budgets", type=int, nargs="+", default=None,
                    help="engine: tokens per forward pass of each timed update (default: rl.max_tokens_per_micro_batch)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="a setting of the YAML for this run, e.g. rl.vllm_gpu_memory_utilization=0.3 (repeatable)")
    args = ap.parse_args()
    from belief_model_training.shared.student import quiet_libraries
    quiet_libraries()
    if args.check == "engine":
        cfg = _config(args)
        args.budgets = args.budgets or [cfg.rl.max_tokens_per_micro_batch or cfg.shared.max_seq_len]
        check_engine(args, cfg)
    else:
        check_loop(args)


if __name__ == "__main__":
    main()
