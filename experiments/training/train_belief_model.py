"""Belief model training, one stage per call (``src/belief_model_training``).

    data_prepare    the questions of a training dataset worth its gold
              passages, no LLM call: --dataset (infoseek_hard | frames |
              webshaper | openresearcher | trqa_wiki12_val |
              trqa_ecommerce_val); source as loaded in
              data_raw/training_datasets_raw/{dataset}, the questions that pass
              the checks in its prepared.jsonl
    data_relevance  the gold passages (qrels), rows and sft / rl / val split
              of the prepared questions (LLM calls: the fact LLM
              --fact-model on --fact-backend (vllm: a server on the job's
              GPUs, started for the facts to write), frames, webshaper and
              openresearcher; the judge
              of the gold passages --judge-model, every dataset but the TRQA
              ones; none for the TRQA datasets): --dataset,
              --limit (the next N prepared questions; 0 = rewrite the
              files only)
    generate  dra_inference --stage generate on --dataset / --subset (sft | rl |
              val) for each agent (--agent-model, default every agent of
              shared.agent_models);
              then the statistics
    teacher   dra_inference --stage uq --uq-method belief_model,verbalized_confidence
              --uq-model {--belief-teacher, default shared.belief_teacher} on the
              backend shared.teacher_backend of the YAML --belief-source
              gold on --dataset / --subset (sft | val) for each agent, over the
              generated trajectories (uq/belief_model/{teacher}/ of each run,
              teacher = {model}_{backend}, e.g. qwen3.8_27b_vllm);
              each query's belief init right before its updates (banked)
    filter    what is trained on (CPU): first the teacher's beliefs no uq run
              made (gold of the rl / val episodes, silver init of the sft / val
              episodes' queries; banked ones read), then the SFT samples from the
              teacher's replies (--belief-teacher) and the RL episodes, under
              {BELIEF_TRAINING_ROOT}/filter/{teacher} (rules: the filter section)
    sft       LoRA SFT of --belief-student (default shared.belief_student) on the filtered
              samples, merged into {BELIEF_TRAINING_ROOT}/{student}/sft/final
              (torchrun for several GPUs)
    rl        GRPO over belief chains of the filtered episodes, from
              --init-model (default the student's sft/final); --beliefs gold
              (run rl) or own (run rl_own_init)
    evaluate  dra_inference --stage uq --uq-method belief_model,verbalized_confidence
              --uq-model {--belief-model} on the backend uq_stage.eval_backend
              of the YAML on --dataset / --subset
              (a training dataset: default val) for each agent (a trained model, vllm
              only, or a baseline)

Training trains one uncertainty method, the belief model: the stages
teacher and evaluate run dra_inference's uq stage with --uq-method
belief_model (belief_model_training.shared.inference.UQ_METHOD) and the
agent's verbalized confidence as a baseline (BASELINE_UQ_METHODS, no LLM
call), both scored in the run's eval/metrics.md; training reads the belief
model's files only.

A training dataset not built yet (no queries file, e.g. trqa_ecommerce_val
until its corpus is added) is skipped by the stages generate to evaluate,
with a warning.

Settings: --config (YAML; sections shared, data (stages data_prepare and
data_relevance), generate, uq_stage,
filter, sft, rl); to change one, edit the YAML or pass another file.  The
flags --belief-teacher, --belief-student, --init-model and --beliefs overwrite their YAML
keys; --retriever overwrites shared.retriever and --agent-backend overwrites shared.agent_backend
(stages generate, teacher, filter, rl, evaluate: they name the runs these stages read).
The belief model's backends are YAML keys only (dra_inference's hidden uq_backend):
shared.teacher_backend (stages teacher, filter, sft, rl: the teacher's backend labels its runs
and filter files) and uq_stage.eval_backend (stage evaluate: the evaluated model's backend);
--quiet overwrites generate.quiet and uq_stage.quiet.  The queries dra_inference runs at once
are its auto value (by backend and GPUs); generate.workers and uq_stage.workers of the YAML
override it (null = auto).  The trained models are served by dra_inference as {student}_sft,
{student}_rl, {student}_rl_own_init (e.g. qwen3.5_4b_rl).
"""

import argparse
import logging
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from belief_model_training.shared.config import RL_BELIEFS, load_config
from utils.models import AGENT_BACKENDS, TRAINED_BELIEF_RUNS, UQ_BACKENDS, UQ_MODEL_ROUTES
from indexing_corpus_dataset.training_datasets.config import (
    DEFAULT_FACT_BACKEND, DEFAULT_FACT_MODEL, DEFAULT_JUDGE_MODEL,
)

_CONFIG_DEFAULT = str(Path(__file__).resolve().parents[1] / "configs" / "belief_training.yaml")

STAGES = ("data_prepare", "data_relevance", "generate", "teacher", "filter", "sft", "rl", "evaluate")

#: The flags each stage takes (besides --stage, --config).
STAGE_FLAGS = {
    "data_prepare":   {"dataset"},
    "data_relevance": {"dataset", "limit", "judge_model", "fact_model", "fact_backend"},
    "generate": {"dataset", "subset", "retriever", "agent_model", "agent_backend", "limit", "quiet"},
    "teacher":  {"dataset", "subset", "retriever", "agent_model", "agent_backend", "belief_teacher",
                 "limit", "quiet"},
    "filter":   {"retriever", "agent_backend", "belief_teacher"},
    "sft":      {"belief_student"},
    "rl":       {"retriever", "agent_backend", "belief_student", "init_model", "beliefs"},
    "evaluate": {"dataset", "subset", "retriever", "agent_model", "agent_backend", "belief_model",
                 "limit", "quiet"},
}
REQUIRED = {
    "data_prepare":   {"dataset"},
    "data_relevance": {"dataset"},
    "generate": {"dataset", "subset"},
    "teacher":  {"dataset", "subset"},
    "evaluate": {"dataset", "belief_model"},
}
#: The flags that overwrite a key of the YAML.
CONFIG_KEYS = {
    "retriever": "shared.retriever",
    "agent_backend": "shared.agent_backend",
    "belief_teacher": "shared.belief_teacher",
    "belief_student": "shared.belief_student",
    "init_model": "rl.init_model",
    "beliefs":    "rl.beliefs",
    "quiet":      ("generate.quiet", "uq_stage.quiet"),
}


def _non_negative_int(value: str) -> int:
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {n}")
    return n


def _flag(name: str) -> str:
    return "--" + name.replace("_", "-")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args, parser = _parse_args()
    stage = args.stage
    # A flag with a default counts as given when set to another value.
    given = {k for k in set().union(*STAGE_FLAGS.values())
             if getattr(args, k) is not None and getattr(args, k) != parser.get_default(k)}
    extra = given - STAGE_FLAGS[stage]
    if extra:
        raise SystemExit(f"--stage {stage} takes no {', '.join(_flag(k) for k in sorted(extra))}")
    missing = REQUIRED.get(stage, set()) - given
    if missing:
        raise SystemExit(f"--stage {stage} needs {', '.join(_flag(k) for k in sorted(missing))}")

    overrides = {}
    for k in given & set(CONFIG_KEYS):
        keys = CONFIG_KEYS[k] if isinstance(CONFIG_KEYS[k], tuple) else (CONFIG_KEYS[k],)
        overrides.update({key: getattr(args, k) for key in keys})
    try:
        cfg = load_config(args.config, overrides)
    except ValueError as e:
        raise SystemExit(f"--stage {stage}: {e}")
    agents = [args.agent_model] if args.agent_model else list(cfg.shared.agent_models)

    if stage == "data_prepare":
        from belief_model_training.data.build import prepare_dataset
        prepare_dataset(cfg, args.dataset)
    elif stage == "data_relevance":
        from belief_model_training.data.build import relevance_dataset
        relevance_dataset(cfg, args.dataset, args.limit, args.judge_model, args.fact_model, args.fact_backend)
    elif stage == "generate":
        from belief_model_training.trajectories.run import run_trajectories
        run_trajectories(cfg, args.dataset, args.subset, agents, args.limit)
    elif stage == "teacher":
        from belief_model_training.teacher.run import run_teacher
        run_teacher(cfg, args.dataset, args.subset, agents, args.limit)
    elif stage == "filter":
        from belief_model_training.filtering.run import run_filter
        run_filter(cfg)
    elif stage == "sft":
        from belief_model_training.sft.train import run_sft
        run_sft(cfg)
    elif stage == "rl":
        from belief_model_training.rl.loop import run_rl
        run_rl(cfg)
    else:
        from belief_model_training.evaluate.run import run_evaluation
        run_evaluation(cfg, args.belief_model, args.dataset, args.subset, agents, args.limit)


def _parse_args() -> tuple[argparse.Namespace, argparse.ArgumentParser]:
    parser = argparse.ArgumentParser(description="Belief model training, one stage per call.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__,
                                     allow_abbrev=False)
    # ── Stage ───────────────────────────────────────────────────────────────
    parser.add_argument("--stage", type=str, required=True, choices=STAGES, help="Stage to run (see the stages below).")
    parser.add_argument("--config", type=str, default=_CONFIG_DEFAULT, help="YAML settings (default: experiments/configs/belief_training.yaml).")
    # ── Data ────────────────────────────────────────────────────────────────
    parser.add_argument("--dataset", type=str, default=None, help="data_prepare, data_relevance, generate, teacher (required): infoseek_hard | frames | webshaper | openresearcher | trqa_wiki12_val | trqa_ecommerce_val; evaluate (required): also any dra_inference --dataset.")
    parser.add_argument("--subset", type=str, default=None, help="generate (required): sft | rl | val; teacher (required): sft | val; evaluate: any dra_inference --subset (a training dataset: default val).")
    parser.add_argument("--retriever", type=str, default=None, help="generate, teacher, filter, rl, evaluate: the retriever, as dra_inference --retriever (its index must be built for --dataset); the stages after generate read the runs of this retriever (default: shared.retriever of the YAML).")
    # ── Data relevance (stage data_relevance) ───────────────────────────────
    parser.add_argument("--judge-model", type=str, default=DEFAULT_JUDGE_MODEL, help=f"data_relevance: the judge of the gold passages, one call per (fact, passage) pair (default: {DEFAULT_JUDGE_MODEL}, TRQA's judge).")
    parser.add_argument("--fact-model", type=str, default=DEFAULT_FACT_MODEL, choices=[m for m in UQ_MODEL_ROUTES if m not in TRAINED_BELIEF_RUNS], help=f"data_relevance: the fact LLM of frames (the property of each gold page), webshaper (the gold pages of each fact) and openresearcher (the facts of the question and the answer, with their gold pages), one call per question: a base --uq-model of dra_inference (not a trained belief model), called as the uq methods call it (reasoning off, the same sampling; on api its precision pin) (default: {DEFAULT_FACT_MODEL}).")
    parser.add_argument("--fact-backend", type=str, default=DEFAULT_FACT_BACKEND, choices=list(UQ_BACKENDS), help=f"data_relevance: where the fact LLM runs: vllm (a server on the job's GPUs, started only when there are facts to write and stopped before the judge; ask for a GPU) or api (OpenRouter, OPENROUTER_API_KEY) (default: {DEFAULT_FACT_BACKEND}). The fact memory keeps one model; its rows may come from either backend.")
    # ── Generation (stages generate, teacher, filter, rl, evaluate) ─────────
    parser.add_argument("--agent-model", type=str, default=None, help="generate, teacher, evaluate: one agent (default: every agent of shared.agent_models of the YAML).")
    parser.add_argument("--agent-backend", type=str, default=None, choices=list(AGENT_BACKENDS), help="generate, teacher, filter, rl, evaluate: where the agents run, as dra_inference --agent-backend: vllm (local vLLM server on the job's GPUs, token logprobs saved) or api (OpenRouter, the same requests, one GPU for the retriever); the stages after generate read the runs of this backend (default: shared.agent_backend of the YAML).")
    # ── Teacher (stages teacher, filter, sft, rl) ───────────────────────────
    parser.add_argument("--belief-teacher", type=str, default=None, help="teacher, filter: the teacher belief model, a --uq-model of dra_inference (default: shared.belief_teacher).")
    # ── Training (stages sft, rl) ───────────────────────────────────────────
    parser.add_argument("--belief-student", type=str, default=None, help="sft, rl: the student belief model, a local base --uq-model of dra_inference (default: shared.belief_student); its trained models are served as {student}_sft, {student}_rl, {student}_rl_own_init.")
    parser.add_argument("--init-model", type=str, default=None, help="rl: the checkpoint RL starts from (default: the student's sft/final).")
    parser.add_argument("--beliefs", type=str, default=None, choices=RL_BELIEFS, help="rl: starting beliefs, gold (run rl) or own, the student's init call (run rl_own_init) (default: rl.beliefs).")
    # ── Evaluation (stage evaluate) ─────────────────────────────────────────
    parser.add_argument("--belief-model", type=str, default=None, help="evaluate (required): a trained or baseline belief model, a --uq-model of dra_inference (run as --uq-method belief_model).")
    # ── Shared ──────────────────────────────────────────────────────────────
    parser.add_argument("--limit", type=_non_negative_int, default=None, help="data_relevance: process the next N prepared questions (0 = rewrite the files only); generate, teacher, evaluate: run N queries.")
    parser.add_argument("--quiet", action="store_true", help="generate, teacher, evaluate: dra_inference --quiet, minimal logs (default: full logs, generate.quiet / uq_stage.quiet of the YAML).")
    return parser.parse_args(), parser


if __name__ == "__main__":
    main()

# python experiments/training/train_belief_model.py --stage data_prepare --dataset infoseek_hard
# python experiments/training/train_belief_model.py --stage data_prepare --dataset trqa_wiki12_val
# python experiments/training/train_belief_model.py --stage data_prepare --dataset trqa_ecommerce_val
# python experiments/training/train_belief_model.py --stage data_prepare --dataset frames
# python experiments/training/train_belief_model.py --stage data_prepare --dataset webshaper
# python experiments/training/train_belief_model.py --stage data_prepare --dataset openresearcher

# python experiments/training/train_belief_model.py --stage data_relevance --dataset infoseek_hard --limit 100
# python experiments/training/train_belief_model.py --stage data_relevance --dataset webshaper --limit 100
# python experiments/training/train_belief_model.py --stage data_relevance --dataset frames --limit 100
# python experiments/training/train_belief_model.py --stage data_relevance --dataset openresearcher --limit 100
# python experiments/training/train_belief_model.py --stage data_relevance --dataset frames --fact-backend api
# python experiments/training/train_belief_model.py --stage data_relevance --dataset trqa_ecommerce_val
# python experiments/training/train_belief_model.py --stage data_relevance --dataset trqa_wiki12_val

# python experiments/training/train_belief_model.py --stage generate --dataset infoseek_hard --subset sft --limit 5 --quiet
# python experiments/training/train_belief_model.py --stage generate --dataset webshaper --subset sft --limit 30 --quiet
# python experiments/training/train_belief_model.py --stage generate --dataset frames --subset sft --limit 30 --quiet
# python experiments/training/train_belief_model.py --stage generate --dataset trqa_wiki12_val --subset sft --limit 10 --quiet
# python experiments/training/train_belief_model.py --stage generate --dataset infoseek_hard --subset rl

# python experiments/training/train_belief_model.py --stage teacher --dataset infoseek_hard --subset sft --limit 15 --quiet
# python experiments/training/train_belief_model.py --stage teacher --dataset webshaper --subset sft --limit 16 --quiet
# python experiments/training/train_belief_model.py --stage teacher --dataset frames --subset sft --limit 16 --quiet

# python experiments/training/train_belief_model.py --stage filter

# python experiments/training/train_belief_model.py --stage rl
# python experiments/training/train_belief_model.py --stage rl --beliefs own

# python experiments/training/train_belief_model.py --stage evaluate --belief-model qwen3.5_4b_rl --dataset infoseek_hard --subset val
# python experiments/training/train_belief_model.py --stage evaluate --belief-model qwen3.5_4b_rl --dataset browsecomp_plus
