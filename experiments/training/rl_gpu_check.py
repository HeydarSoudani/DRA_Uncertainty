#!/usr/bin/env python3
"""GPU check of stage rl (temporary; remove once stage rl has run on real data).

Uses real episodes (the val split of --dataset with the teacher's gold
beliefs, no filter files needed) and writes only under --out.

  --check engine   one GPU: the async vLLM engine (rollout throughput at
                   several chain counts), the trainer (a PPO update on those
                   rollouts: tokens/s, peak memory, the vLLM/trainer log-prob
                   gap), the IPC weight sync (time, and that vLLM serves the
                   LoRA's weights afterwards), the kernels in use
  --check loop     every GPU of the job: stage rl's rank_main for --iterations
                   iterations (then once more to test the resume), on those
                   episodes, with the YAML's rl settings scaled down

Run inside a GPU job from the repo root, e.g.
  source scripts/_activate.sh
  python experiments/training/rl_gpu_check.py --check engine --out /scratch-shared/$USER/rl_check
  python experiments/training/rl_gpu_check.py --check loop --out /scratch-shared/$USER/rl_check
"""

import argparse
import json
import random
import shutil
import sys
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


def check_engine(args, cfg) -> None:
    import torch

    from belief_model_training.rl import dist
    from belief_model_training.rl.loop import rollout_groups
    from belief_model_training.rl.rollout import AsyncRolloutEngine
    from belief_model_training.rl.trainer import BeliefPPOTrainer, Sample
    from belief_model_training.shared.runs import DocumentStore
    from belief_model_training.shared.student import load_processor

    report = {"kernels": kernels(), "model": args.model}
    print(json.dumps(report["kernels"]), flush=True)
    rc = cfg.rl
    t = time.time()
    engine = AsyncRolloutEngine(args.model, gpu_memory_utilization=rc.vllm_gpu_memory_utilization,
                                max_model_len=cfg.shared.max_seq_len, max_num_seqs=rc.vllm_max_num_seqs,
                                enable_prefix_caching=rc.vllm_enable_prefix_caching)
    report["engine_start_s"] = round(time.time() - t, 1)
    report["memory_after_engine_gb"] = round(torch.cuda.mem_get_info()[1] / 1e9 - torch.cuda.mem_get_info()[0] / 1e9, 1)
    store = DocumentStore()
    eps = episodes(cfg, args.dataset, max(args.episodes))

    # T1: rollout throughput (group_size chains per episode).
    rollouts = {}
    groups = None
    for n_ep in args.episodes:
        t = time.time()
        groups = rollout_groups(eps[:n_ep], engine, store, cfg)
        dt = time.time() - t
        calls = [c for g in groups for ch in g.chains for c in ch.calls]
        gen = sum(len(c.response_ids) for c in calls)
        prompt = sum(len(c.prompt_ids) for c in calls)
        rollouts[n_ep * rc.group_size] = {
            "seconds": round(dt, 1), "calls": len(calls), "generated_tokens_per_s": round(gen / dt),
            "prompt_tokens_per_s": round(prompt / dt), "mean_prompt": round(prompt / max(len(calls), 1)),
            "mean_reply": round(gen / max(len(calls), 1)),
            "chain_errors": sum(ch.error is not None for g in groups for ch in g.chains),
            "groups_with_spread": sum(g.has_spread for g in groups)}
        print(f"[check] rollout {n_ep * rc.group_size} chains: {json.dumps(rollouts[n_ep * rc.group_size])}", flush=True)
    report["rollout"] = rollouts

    # T3: the trainer next to the engine; a PPO update on the last rollouts.
    processor = load_processor(args.model)
    torch.cuda.reset_peak_memory_stats()
    trainer = BeliefPPOTrainer(args.model, cfg, dist.Ranks(), torch.device("cuda"), seed=0)
    trainer.set_pad_id(processor)
    samples, units = [], []
    for g in groups:
        s, u = g.samples()
        units += [[i + len(samples) for i in unit] for unit in u]
        samples += s
    if not samples:  # no spread: give every call an advantage to time the update anyway
        for g in groups:
            for ch in g.chains:
                unit = []
                for c in ch.calls:
                    if c.response_ids:
                        unit.append(len(samples))
                        samples.append(Sample(c.prompt_ids, c.response_ids, c.logprobs, random.choice([-1.0, 1.0])))
                units.append(unit)
    tokens = sum(len(s) for s in samples)
    t = time.time()
    stats = trainer.update(samples, units, iteration=1)
    dt = time.time() - t
    report["update"] = {"seconds": round(dt, 1), "samples": len(samples), "tokens": tokens,
                        "tokens_per_s": round(tokens * (1 if rc.use_rollout_log_probs else 2) / dt),
                        "peak_trainer_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1), **stats}
    print(f"[check] update: {json.dumps(report['update'])}", flush=True)

    # T2: IPC weight sync; afterwards vLLM must score its own replies as the trainer does.
    t = time.time()
    engine.update_weights(trainer.merged_weights())
    report["sync_seconds"] = round(time.time() - t, 1)
    probe = [c for g in groups for ch in g.chains for c in ch.calls if c.response_ids][:8]
    gens = engine.generate_many([(c.messages, 256) for c in probe], temperature=1.0)
    fresh = [Sample(g[0].prompt_ids, g[0].response_ids, g[0].logprobs, 0.0) for g in gens if g[0].response_ids]
    lps, _ = trainer._no_grad_log_probs(fresh, list(range(len(fresh))), adapter=True, entropy=False)
    gap_lora = sum(float((torch.tensor(s.rollout_log_probs, device="cuda") - lps[i]).abs().mean())
                   for i, s in enumerate(fresh)) / max(len(fresh), 1)
    lps0, _ = trainer._no_grad_log_probs(fresh, list(range(len(fresh))), adapter=False, entropy=False)
    gap_base = sum(float((torch.tensor(s.rollout_log_probs, device="cuda") - lps0[i]).abs().mean())
                   for i, s in enumerate(fresh)) / max(len(fresh), 1)
    report["sync_check"] = {"gap_to_trained": gap_lora, "gap_to_start_model": gap_base,
                            "ok": gap_lora < gap_base or gap_base < 1e-3}
    print(f"[check] sync: {report['sync_seconds']}s; {json.dumps(report['sync_check'])} (the gap to the trained "
          "weights should be the smaller one)", flush=True)
    report["peak_gpu_gb_total"] = round((torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 1e9, 1)
    out = Path(args.out) / "engine_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"[check] report: {out}", flush=True)
    engine.shutdown()


def _patch(cfg, args, out: Path):
    from belief_model_training.rl import loop
    from belief_model_training.shared.config import RunPaths

    eps = episodes(cfg, args.dataset, 2 * cfg.rl.episodes_per_batch + 8)
    train, val = eps[:-8], eps[-8:]
    RunPaths.rl_dir = lambda self, beliefs: out / "run"
    RunPaths.rl_final = lambda self, beliefs: out / "final"
    loop._start_model = lambda cfg, paths: Path(args.model)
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
        "rl.val_max_episodes": 8, "rl.episodes_per_batch": args.loop_episodes})


def check_loop(args) -> None:
    import multiprocessing as mp
    import os

    from belief_model_training.rl import dist
    from belief_model_training.shared.student import visible_gpus

    out = Path(args.out) / "loop"
    shutil.rmtree(out, ignore_errors=True)
    gpus = visible_gpus()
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
    args = ap.parse_args()
    from belief_model_training.shared.student import quiet_libraries
    quiet_libraries()
    if args.check == "engine":
        check_engine(args, _config(args))
    else:
        check_loop(args)


if __name__ == "__main__":
    main()
