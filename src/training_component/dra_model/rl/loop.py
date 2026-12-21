"""Stage rl: outcome training of the agent on live rollouts.

The start model is a finished SFT run of the student (``rl.init_model``,
required: outcome RL from the base model is the weak recipe of the
literature).  Every iteration:

1. ``rl.questions_per_batch`` train questions (a seeded order over the RL
   questions, each once per pass), ``rl.group_size`` rollouts of each
   (``rl.rollout``: the inference agent on the student's vLLM engine in this
   process, the run's retriever, the frozen belief model's block);
2. the answered trajectories are judged, the reward and the advantage set
   (``rl.reward``);
3. the policy update on the turns (``rl.trainer``), then the new weights go
   into the engine (CUDA IPC, no disk).

Every ``rl.val_every`` iterations (and before training) the agent runs on a
seeded pick of the val questions (``rl.val_max_questions``) with its
inference sampling, seeded per question (``rollout.validation_sampling``):
its accuracy picks the iteration merged (a trajectory without an answer of
its own, or failed outside the policy, counts as wrong; ties: fewer
searches, then the earlier one; step 0, the start model, when none beats it).

A rollout's caps are dra_inference's: ``rl.max_turns`` null is the
inference config's ``max_iteration``, ``rl.max_turn_tokens`` the agent's
tokens per call (8192); the context is ``shared.max_seq_len``.

GPUs: the student's engine and trainer share the first GPU left to this
process, with the retriever's encoder (the dense index is searched on the
CPU).  A local belief model (``shared.belief_backend: vllm``) gets a server
of its own on the other GPUs first (``pipeline.resources.uq_model_server``),
so the job needs two GPUs or more; with ``api`` or without a belief model,
one.  One process, one trainer: the multi-GPU ranks of the belief model's RL
(``training_component.common.dist``) are not used here.

The run (``{student}/sft/runs/{sft run}/rl/``, resumed from its
``checkpoint/``): ``config.json``, ``metrics.jsonl`` (one row per iteration),
``validation.jsonl``, ``train_log/`` (``shared.train_log``),
``adapters/step_{n}/`` (the LoRA at every validation), ``final/`` (the
merged model, served as ``{student}_sft_{sft run}_rl``).
"""

import contextlib
import hashlib
import os
import queue
import random
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

from training_component.common.run_files import DONE, FAILED, RUN_CONFIG_FILE, RUNNING, claim, read_json, release, write_json
from training_component.common.train_log import TRAIN_LOG, append_rows, drop_rows_after, log_path
from utils.models import AGENT_MODEL_TO_LLM, SFT_DIR

from ..samples_prepare.run import read_jsonl
from ..shared.config import TRAIN, VAL, RunPaths, TrainingConfig
from ..shared.prompt import chat_prompt
from ..shared.train_log import RL_FILES, RL_TRAJECTORIES, RL_VAL_ROWS
from .reward import AnswerJudge, advantages, score
from .rollout import (
    ANSWER, Trajectory, run_trajectories, run_trajectory, training_sampling, validation_sampling,
)

TAG = "[stage rl]"
METRICS_FILE, VAL_FILE, STATUS_FILE = "metrics.jsonl", "validation.jsonl", "status.json"
CHECKPOINT, ADAPTERS = "checkpoint", "adapters"
_STATE_FILE, _OPTIMIZER_FILE = "state.json", "optimizer.pt"


# ── The start model ─────────────────────────────────────────────────────────

def start_model(cfg: TrainingConfig, paths: RunPaths) -> Tuple[str, str]:
    """``(weights, sft run)`` of ``rl.init_model``: a finished SFT run of the
    student, by its run name or its served name ``{student}_sft_{run}``."""
    init, student = cfg.rl.init_model, cfg.shared.dra_student
    if not init or init == student:
        raise SystemExit(f"{TAG} --init-model: stage rl starts from a finished sft run of {student} "
                         f"(its run name, e.g. {cfg.belief_label}_lr0.0001_s0_ep3)")
    run = init.removeprefix(f"{student}_{SFT_DIR}_")
    final = paths.sft_run_final(run)
    if not (final / "config.json").exists():
        raise SystemExit(f"{TAG} --init-model {init}: no finished sft run {run} of {student} ({final})")
    if not run.startswith(cfg.belief_label):
        print(f"{TAG} WARNING the sft run {run} was not trained with this call's belief model "
              f"({cfg.belief_label}): the agent now reads another belief", flush=True)
    return str(final), run


# ── The environment of a rollout ────────────────────────────────────────────

class Environment:
    """What a rollout needs beside the student: the search tool of its
    question's dataset and its live belief model, each made once per dataset
    (the retriever's encoder is loaded per corpus).  The belief model's
    clients are kept in a pool, one per rollout running at a time, and
    reused by the next rollouts (as dra_inference keeps one per thread)."""

    def __init__(self, cfg: TrainingConfig) -> None:
        import yaml
        self.cfg = cfg
        self.inference = yaml.safe_load(cfg.runs.inference_config_path.read_text()) or {}
        self._tools: Dict[Tuple[str, str], Any] = {}
        self._sources: Dict[Tuple[str, str], Any] = {}
        self._llms: "queue.SimpleQueue[Any]" = queue.SimpleQueue()

    def _setting(self, key: str) -> Any:
        from pipeline.cli import FILE_BACKED_DEFAULTS
        value = self.inference.get(key)
        return FILE_BACKED_DEFAULTS[key] if value is None else value

    @property
    def seen_top_k(self) -> int:
        return int(self._setting("seen_top_k"))

    @property
    def max_passage_tokens(self) -> int:
        return int(self._setting("max_passage_tokens"))

    @property
    def max_turns(self) -> int:
        """``rl.max_turns``, or dra_inference's ``max_iteration`` when null."""
        return self.cfg.rl.max_turns or int(self._setting("max_iteration"))

    def search_tool(self, dataset: str, split: str):
        from data_component.layout import default_corpus_path, default_index_dir
        from pipeline.factories import build_rerankers, build_search_tool, setup_retriever_from_args

        index_dir, corpus = str(default_index_dir(dataset)), str(default_corpus_path(dataset, split))
        key = (index_dir, corpus)
        if key not in self._tools:
            post_retrieval, post_fusion = self._setting("post_retrieval_reranker"), self._setting("post_fusion_reranker")
            args = SimpleNamespace(retriever=self.cfg.runs.retriever, index_dir=index_dir, corpus_path=corpus,
                                   top_k=self._setting("top_k"), dataset=dataset, faiss_gpu=False, faiss_threads=None)
            rerankers = build_rerankers(post_retrieval, post_fusion, self._setting("rerank_top_k"))
            self._tools[key] = build_search_tool(
                setup_retriever_from_args(args), post_retrieval_reranker=rerankers[0], post_fusion_reranker=rerankers[1],
                rerank_top_k=self._setting("rerank_top_k"), retrieval_input=self._setting("retrieval_input"),
                post_fusion_reranker_input=self._setting("post_fusion_reranker_input"))
            print(f"{TAG} retriever {self.cfg.runs.retriever} on {corpus}", flush=True)
        return self._tools[key]

    def _source(self, dataset: str, split: str):
        from data_component.layout import DATASET_SPECS
        from pipeline.run_config import AGENT_BELIEF_SOURCE
        from uncertainty_quantification.methods.belief_model import build_belief_source

        key = (dataset, split)
        if key not in self._sources:
            source = build_belief_source(dataset, split, belief_model=self.cfg.belief_model_id,
                                         max_beliefs=DATASET_SPECS[dataset].max_beliefs,
                                         belief_source=AGENT_BELIEF_SOURCE)
            source.prepare()
            self._sources[key] = source
        return self._sources[key]

    @contextlib.contextmanager
    def belief(self, dataset: str, split: str):
        """A live belief model for one rollout (None: no belief block), on a
        client of the pool, given back when the rollout ends."""
        if not self.cfg.with_belief:
            yield None
            return
        from data_component.layout import DATASET_SPECS
        from uncertainty_quantification.methods.belief_model import LiveBelief, belief_llm, build_belief_model

        model = self.cfg.belief_model_id
        source = self._source(dataset, split)
        try:
            llm = self._llms.get_nowait()
        except queue.Empty:
            llm = belief_llm(model)
        try:
            yield LiveBelief(build_belief_model(source, update_llm=llm, score_llm=llm, model=model,
                                                query_shape=DATASET_SPECS[dataset].query_shape,
                                                max_passage_tokens=self.max_passage_tokens,
                                                token_meter=getattr(llm, "token_meter", None)))
        finally:
            self._llms.put(llm)

    def prepare(self, questions: List[Dict[str, Any]]) -> None:
        """The search tools and belief sources of *questions*' datasets, and
        each question's beliefs banked once (so the rollouts of a group read
        them instead of each making them)."""
        from concurrent.futures import ThreadPoolExecutor
        for dataset, split in sorted({(q["dataset"], q["split"]) for q in questions}):
            self.search_tool(dataset, split)
        if not self.cfg.with_belief or not questions:
            return

        def init(question: Dict[str, Any]) -> None:
            try:
                with self.belief(question["dataset"], question["split"]) as belief:
                    belief.start(question["qid"], question["question"])
            except Exception:  # noqa: BLE001 (the rollout meets the same failure and is left out)
                pass

        with ThreadPoolExecutor(max_workers=min(32, len(questions)), thread_name_prefix="belief-init") as pool:
            list(pool.map(init, questions))

    def rollout(self, engine, sampling: Dict[str, Any],
                seed: Optional[int] = None) -> Callable[[Dict[str, Any]], Trajectory]:
        """``run_one(question)``: one rollout with *sampling*; with *seed*,
        seeded per question (validation: the same draws at every validation)."""
        rc = self.cfg.rl

        def run_one(question: Dict[str, Any]) -> Trajectory:
            with self.belief(question["dataset"], question["split"]) as belief:
                return run_trajectory(
                    question, engine, search_tool=self.search_tool(question["dataset"], question["split"]),
                    belief=belief, sampling=sampling, max_turns=self.max_turns, max_turn_tokens=rc.max_turn_tokens,
                    seen_top_k=self.seen_top_k, max_passage_tokens=self.max_passage_tokens,
                    seed=None if seed is None else question_seed(seed, question))

        return run_one


# ── Questions ───────────────────────────────────────────────────────────────

class QuestionSampler:
    """The train questions in a seeded order, each once per pass."""

    def __init__(self, n: int, seed: int) -> None:
        self.n, self.seed, self.epoch, self.pos = n, seed, 0, 0
        self._order = self._shuffled()

    def _shuffled(self) -> List[int]:
        order = list(range(self.n))
        random.Random(self.seed * 1_000_003 + self.epoch).shuffle(order)
        return order

    def take(self, k: int) -> List[int]:
        out = []
        while len(out) < k:
            if self.pos >= self.n:
                self.epoch, self.pos = self.epoch + 1, 0
                self._order = self._shuffled()
            out.append(self._order[self.pos])
            self.pos += 1
        return out

    def state(self) -> Dict[str, int]:
        return {"epoch": self.epoch, "pos": self.pos}

    def load(self, state: Dict[str, int]) -> None:
        self.epoch, self.pos = state["epoch"], state["pos"]
        self._order = self._shuffled()


def question_seed(seed: int, question: Dict[str, Any]) -> int:
    """A seed of *question* (its dataset and id) under the run's *seed*, in vLLM's range."""
    digest = hashlib.sha256(f"{seed}:{_key(question)}".encode()).hexdigest()
    return int(digest[:8], 16)


def questions_digest(questions: List[Dict[str, Any]]) -> str:
    """What identifies a list of RL questions (their datasets and ids, in order)."""
    return hashlib.sha256("\n".join(_key(q) for q in questions).encode()).hexdigest()[:16]


def pick_val(questions: List[Dict[str, Any]], seed: int, cap: Optional[int]) -> List[Dict[str, Any]]:
    if cap is None or cap >= len(questions):
        return questions
    return sorted(random.Random(seed).sample(questions, cap), key=lambda q: (q["dataset"], q["qid"]))


# ── Rows and metrics ────────────────────────────────────────────────────────

def _key(question: Dict[str, Any]) -> str:
    return f"{question['dataset']}/{question['qid']}"


def trajectory_row(iteration: int, traj: Trajectory, advantage: Optional[float] = None) -> Dict[str, Any]:
    return {"iteration": iteration, "dataset": traj.dataset, "qid": traj.qid, "turns": len(traj.turns),
            "cut_turns": traj.cut_turns, "searches": traj.num_searches, "ended": traj.ended, "error": traj.error, "answer": traj.answer[:500],
            "correct": traj.correct, "reward": traj.reward, "advantage": advantage,
            "sampled_tokens": sum(len(t.response_ids) for t in traj.turns)}


def _mean(values: List[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def rollout_stats(trajectories: List[Trajectory]) -> Dict[str, Any]:
    ok = [t for t in trajectories if t.error is None]
    rewarded = [t for t in ok if t.reward is not None]
    return {
        "trajectories": len(trajectories), "errors": len(trajectories) - len(ok),
        "answered": _mean([float(t.ended == ANSWER) for t in ok]),
        "reward": _mean([t.reward for t in rewarded]),
        "searches": _mean([float(t.num_searches) for t in ok]),
        "turns": _mean([float(len(t.turns)) for t in ok]),
        "cut_turns": sum(t.cut_turns for t in ok),
    }


def validate(engine, env: Environment, questions: List[Dict[str, Any]], judge: AnswerJudge,
             iteration: int, run_dir: Path, seed: int) -> Dict[str, Any]:
    """The agent with its inference sampling on the val *questions*, seeded
    per question: accuracy (a trajectory without an own answer, or failed
    outside the policy, counts as wrong; one whose judge call failed is left
    out) and searches."""
    if not questions:
        return {"iteration": iteration, "questions": 0, "accuracy": None, "searches": None}
    env.prepare(questions)
    trajectories = run_trajectories(questions, env.rollout(engine, validation_sampling(), seed=seed))
    score(trajectories, {_key(q): q for q in questions}, judge)
    append_rows(log_path(run_dir, RL_VAL_ROWS), [trajectory_row(iteration, t) for t in trajectories])
    scored = [t for t in trajectories if t.error is not None or t.reward is not None]
    stats = rollout_stats(trajectories)
    return {"iteration": iteration, "questions": len(questions), "scored": len(scored),
            "accuracy": _mean([t.reward or 0.0 for t in scored]), "answered": stats["answered"],
            "searches": stats["searches"], "errors": stats["errors"], "cut_turns": stats["cut_turns"]}


def better(new: Dict[str, Any], best: Optional[Dict[str, Any]]) -> bool:
    """Whether validation *new* beats *best*: higher accuracy, then fewer searches."""
    if new.get("accuracy") is None:
        return False
    if best is None or best.get("accuracy") is None:
        return True
    return (new["accuracy"], -(new["searches"] or 0.0)) > (best["accuracy"], -(best["searches"] or 0.0))


# ── The run ─────────────────────────────────────────────────────────────────

def fingerprint(cfg: TrainingConfig, init: str, train: List[Dict[str, Any]], max_turns: int) -> Dict[str, Any]:
    """What the run depends on: the start model, the belief model, the
    retriever, the seed (question order, validation pick and draws), the
    train questions (a resumed run's sampler indexes them) and the rl
    settings (``max_turns`` as in effect)."""
    rl = {k: v for k, v in cfg.to_dict()["rl"].items()
          if k not in {"num_iterations", "vllm_gpu_memory_utilization", "vllm_max_num_seqs", "save_every",
                       "max_tokens_per_micro_batch", "gradient_checkpointing"}}
    rl["max_turns"] = max_turns
    return {"student": cfg.shared.dra_student, "init_model": init, "teacher": cfg.teacher,
            "belief_model": cfg.belief_model_id, "max_seq_len": cfg.shared.max_seq_len,
            "retriever": cfg.runs.retriever, "seed": cfg.shared.seed, "train_questions": questions_digest(train),
            "rl": rl}


def run_rl(cfg: TrainingConfig) -> None:
    from training_component.common.student import visible_gpus

    paths = RunPaths.of(cfg, cfg.shared.dra_student)
    init, sft_run = start_model(cfg, paths)
    run_dir = paths.rl_dir(sft_run)
    if (read_json(run_dir / STATUS_FILE) or {}).get("status") == DONE:
        print(f"{TAG} {run_dir} is done ({paths.rl_final(sft_run)}, served as {paths.rl_name(sft_run)}): "
              "remove that folder to train it again")
        return
    train = read_jsonl(paths.rl_questions(TRAIN))
    if not train:
        raise SystemExit(f"{TAG} no RL question in {paths.rl_questions(TRAIN)}: run --stage samples_prepare first")
    fp = fingerprint(cfg, init, train, Environment(cfg).max_turns)
    saved = read_json(run_dir / RUN_CONFIG_FILE)
    if saved is not None and saved.get("fingerprint") != fp:
        old = saved.get("fingerprint") or {}
        changed = sorted(k for k in set(old) | set(fp) if old.get(k) != fp.get(k))
        raise SystemExit(f"{TAG} {run_dir} was trained with other settings ({', '.join(changed)}): "
                         "remove that folder to train it again")
    gpus = visible_gpus()
    local_belief = cfg.with_belief and cfg.shared.belief_backend == "vllm"
    if not gpus:
        raise SystemExit(f"{TAG} no GPU: stage rl trains on a GPU")
    if not claim(run_dir):
        raise SystemExit(f"{TAG} another job is training this run ({run_dir})")
    try:
        state = read_json(run_dir / CHECKPOINT / _STATE_FILE)
        if state is None:
            for name in (METRICS_FILE, VAL_FILE):
                (run_dir / name).unlink(missing_ok=True)
            for name in (ADAPTERS, CHECKPOINT, TRAIN_LOG):
                shutil.rmtree(run_dir / name, ignore_errors=True)
        else:
            for path in [run_dir / METRICS_FILE, run_dir / VAL_FILE] + [log_path(run_dir, n) for n in RL_FILES]:
                drop_rows_after(path, "iteration", state["iteration"])
        write_json(run_dir / RUN_CONFIG_FILE, {"fingerprint": fp, "config": cfg.to_dict(), "init_model": init})
        write_json(run_dir / STATUS_FILE, {"status": RUNNING})
        with _belief_server(cfg, local_belief):
            _train(cfg, paths, run_dir, init, sft_run, train, state)
    except BaseException as exc:
        write_json(run_dir / STATUS_FILE, {"status": FAILED, "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        release(run_dir)


@contextlib.contextmanager
def _belief_server(cfg: TrainingConfig, local: bool):
    """The belief model's vLLM server for the run (none for an OpenRouter
    one or without a belief model); this process is then restricted to the
    first GPU the server left."""
    if not local:
        yield
        return
    from pipeline.resources import uq_model_server
    before = os.environ.get("CUDA_VISIBLE_DEVICES")
    with uq_model_server(cfg.belief_model_id, TAG, agent_server=True) as gpus:
        if gpus is not None and gpus.method_gpus:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpus.method_gpus[0]
        try:
            yield
        finally:
            if before is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = before


def _train(cfg: TrainingConfig, paths: RunPaths, run_dir: Path, init: str, sft_run: str,
           train: List[Dict[str, Any]], state: Optional[Dict[str, Any]]) -> None:
    import torch

    from training_component.common.engine import AsyncRolloutEngine
    from training_component.common.student import load_processor, quiet_libraries

    from .trainer import DRAPPOTrainer, Sample

    quiet_libraries()
    rc, sh = cfg.rl, cfg.shared
    say = lambda msg: print(msg, flush=True)  # noqa: E731
    val = pick_val(read_jsonl(paths.rl_questions(VAL)), sh.seed, rc.val_max_questions)
    processor = load_processor(init)
    # The engine first: vLLM takes its share of the GPU before the trainer loads.
    engine = AsyncRolloutEngine(init, gpu_memory_utilization=rc.vllm_gpu_memory_utilization,
                                max_model_len=sh.max_seq_len, max_num_seqs=rc.vllm_max_num_seqs,
                                seed=sh.seed, chat_prompt_fn=chat_prompt)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = DRAPPOTrainer(init, cfg, device, processor, seed=sh.seed)
    env = Environment(cfg)
    judge = AnswerJudge(rc.judge_model)
    sampler = QuestionSampler(len(train), sh.seed)
    best: Optional[Dict[str, Any]] = None
    first = 1
    if state is not None:
        trainer.load(run_dir / CHECKPOINT)
        trainer.load_state_dict(torch.load(run_dir / CHECKPOINT / _OPTIMIZER_FILE, weights_only=False))
        sampler.load(state["sampler"])
        best, first = state["best"], state["iteration"] + 1
        engine.update_weights(trainer.merged_weights())
        say(f"{TAG} resumed after iteration {state['iteration']}")
    say(f"{TAG} run {run_dir} from {init}: {len(train)} train questions, {len(val)} val questions, "
        f"{rc.questions_per_batch} x {rc.group_size} rollouts per iteration, belief model {cfg.belief_label}, "
        f"at most {env.max_turns} turns of {rc.max_turn_tokens} tokens")

    def run_validation(iteration: int) -> None:
        nonlocal best
        row = validate(engine, env, val, judge, iteration, run_dir, sh.seed)
        append_rows(run_dir / VAL_FILE, [row])
        say(f"{TAG} validation at {iteration}: accuracy {row['accuracy']}, searches {row['searches']}, "
            f"answered {row.get('answered')}")
        trainer.save(run_dir / ADAPTERS / f"step_{iteration}")
        if better(row, best):
            best = row

    try:
        if state is None and val:
            run_validation(0)
        for iteration in range(first, rc.num_iterations + 1):
            t0 = time.time()
            questions = [train[i] for i in sampler.take(rc.questions_per_batch)]
            env.prepare(questions)
            jobs = [q for q in questions for _ in range(rc.group_size)]
            trajectories = run_trajectories(jobs, env.rollout(engine, training_sampling(rc.temperature)))
            t_rollout = time.time() - t0
            score(trajectories, {_key(q): q for q in questions}, judge)
            groups = [trajectories[i:i + rc.group_size] for i in range(0, len(trajectories), rc.group_size)]
            adv = advantages(groups)
            samples: List[Any] = []
            dropped = 0
            for index, traj in enumerate(trajectories):
                a = adv.get(id(traj))
                if not a:
                    continue  # no baseline, or the whole group got the same reward
                for k in trainer.pick_turns(len(traj.turns)):
                    turn = traj.turns[k]
                    if not turn.response_ids or len(turn.prompt_ids) + len(turn.response_ids) > sh.max_seq_len:
                        dropped += 1
                        continue
                    samples.append(Sample(turn.prompt_ids, turn.response_ids, turn.logprobs, a, index))
            t1 = time.time()
            update = trainer.update(samples) if samples else {"optimizer_steps": 0, "trained_tokens": 0}
            if update["optimizer_steps"]:
                engine.update_weights(trainer.merged_weights())
            append_rows(log_path(run_dir, RL_TRAJECTORIES),
                        [trajectory_row(iteration, t, adv.get(id(t))) for t in trajectories])
            row = {"iteration": iteration, **rollout_stats(trajectories),
                   "groups_with_signal": sum(any(adv.get(id(t)) for t in g) for g in groups),
                   "trained_turns": len(samples), "dropped_turns": dropped, **update,
                   "rollout_s": round(t_rollout, 1), "update_s": round(time.time() - t1, 1)}
            append_rows(run_dir / METRICS_FILE, [row])
            say(f"{TAG} iteration {iteration}/{rc.num_iterations}: reward {row['reward']}, searches {row['searches']}, "
                f"answered {row['answered']}, cut turns {row['cut_turns']}, "
                f"groups with signal {row['groups_with_signal']}/{len(groups)}, "
                f"turns trained {len(samples)}, rollout {row['rollout_s']}s, update {row['update_s']}s")
            if val and (iteration % rc.val_every == 0 or iteration == rc.num_iterations):
                run_validation(iteration)
            if iteration % rc.save_every == 0 or iteration == rc.num_iterations:
                _save_checkpoint(run_dir, iteration, trainer, sampler, best)
    finally:
        engine.shutdown()

    # The LoRA of the best validation (without validation: the last iteration) merged into final/.
    source = run_dir / ADAPTERS / f"step_{best['iteration']}" if best is not None else run_dir / CHECKPOINT
    trainer.merge_and_save(source, paths.rl_final(sft_run), processor)
    write_json(run_dir / STATUS_FILE, {"status": DONE, "best": best})
    say(f"{TAG} done: " + (f"the validation at {best['iteration']} (accuracy {best['accuracy']})" if best is not None
                           else "the last iteration")
        + f" merged into {paths.rl_final(sft_run)}, served as {paths.rl_name(sft_run)}")


def _save_checkpoint(run_dir: Path, iteration: int, trainer, sampler: QuestionSampler,
                     best: Optional[Dict[str, Any]]) -> None:
    import torch

    tmp = run_dir / f"{CHECKPOINT}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    trainer.save(tmp)
    torch.save(trainer.state_dict(), tmp / _OPTIMIZER_FILE)
    write_json(tmp / _STATE_FILE, {"iteration": iteration, "sampler": sampler.state(), "best": best})
    shutil.rmtree(run_dir / CHECKPOINT, ignore_errors=True)
    tmp.rename(run_dir / CHECKPOINT)
