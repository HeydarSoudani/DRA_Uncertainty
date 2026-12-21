"""Belief model training, one stage per call (``src/training_component/belief_model``),
on the training data of create_training_data.py (the training datasets with
their train / val split and the frozen agents' generated runs on them).

    teacher   dra_inference --stage uq --uq-method belief_model,verbalized_confidence
              --uq-model {--belief-teacher, default shared.belief_teacher} on the
              backend --teacher-backend (default shared.teacher_backend) --belief-source
              gold on --dataset / --subset (train | val, or a comma list) for each agent, over the
              generated trajectories (uq/belief_model/{teacher}/ of each run,
              teacher = {model}_{backend}, e.g. qwen3.8_27b_vllm);
              each query's belief init right before its updates (banked).  The train
              queries it ran on are the ones with SFT samples (--limit: the next N)
    samples_prepare  what is trained on (CPU), on --dataset (a comma list, pooled; default
              runs.training_datasets) / --subset (train | val, a comma list;
              default both) / --agent-model (a comma list, pooled; default oss_20b;
              the agents sft and rl train on): per split the SFT samples (from the
              episodes the teacher ran on: its good calls, --belief-teacher, each
              with its bucket, the neutral update samples 50/50 and the scores
              y-balanced over all datasets, and the gold init of each query) and the
              RL episodes (every generated episode: the train set cut by length and
              y-balanced, the val set whole; first the teacher's gold beliefs no uq
              run made for them, banked ones read), one file per split under
              {BELIEF_TRAINING_ROOT}/samples/{teacher} (rules: the samples_prepare section)
    sft       one LoRA SFT run of --belief-student (default shared.belief_student) on the
              prepared samples, on one GPU: --lr, --seed, --epochs (default sft.learning_rate,
              sft.seed, sft.num_epochs), named lr{lr}_s{seed}_ep{epochs} (a stopped run
              resumes, a finished one is not trained again); --fraction (default
              sft.query_fraction, 1): a shorter run on that share of the queries of each
              dataset, train and val alike, named ..._q{percent}; --patience N
              (default sft.early_stopping_patience, null = off): early stopping after N
              epochs without a better sft.select_metric, named ..._p{N}; the epoch
              best on sft.select_metric (default auroc of the validation
              chains) merged into
              {BELIEF_TRAINING_ROOT}/{student}/sft/runs/{run}/final and served as
              {student}_sft_{run}
    rl        outcome training on belief chains of the prepared episodes: a Brier loss on
              the final score's word and a group policy gradient on the sampled text (a LoRA on
              --init-model: the base --belief-student (the default) or a finished sft run of
              it; one rank per GPU of the job, each its own vLLM engine; resumes from its
              checkpoint); --beliefs gold (run rl) or own (run rl_own_init); the run is
              named by its start: {student}/rl from the base student, served as {student}_rl;
              {student}/sft/runs/{run}/rl from an sft run, served as {student}_sft_{run}_rl

Evaluation is no stage: run dra_inference --stage uq --uq-method
belief_model,verbalized_confidence --uq-model {trained model} on a generated
run (the training README, "Evaluating a trained model").

Training trains one uncertainty method, the belief model: stage
teacher runs dra_inference's uq stage with --uq-method
belief_model (training_component.belief_model.shared.inference.UQ_METHOD) and the
agent's verbalized confidence as a baseline (BASELINE_UQ_METHODS, no LLM
call), both scored in the run's eval/metrics.md; training reads the belief
model's files only.

The train split feeds both phases (SFT: the queries the teacher ran on;
RL: every generated query), the val split validates both and is trained on
by neither.  A training dataset not built yet (no queries file) is skipped by the stages
teacher and samples_prepare, with a warning.

Settings: --config (YAML; sections shared, uq_stage, samples_prepare, sft,
rl); to change one, edit the YAML or pass another file.  The generated runs
(datasets, agents, retriever, agent backend, inference config) are the runs
section of the training data config (shared.training_data_config:
experiments/configs/training_data.yaml), the one create_training_data.py
generates with.  The
flags --belief-teacher, --belief-student, --init-model and --beliefs overwrite their YAML
keys, --lr, --seed, --epochs, --fraction and --patience overwrite sft.learning_rate, sft.seed, sft.num_epochs, sft.query_fraction and sft.early_stopping_patience; --retriever overwrites runs.retriever and --agent-backend overwrites runs.agent_backend
(stages teacher, samples_prepare, rl: they name the runs these stages read).
The teacher's backend (dra_inference's hidden uq_backend): --teacher-backend overwrites
shared.teacher_backend (stages teacher, samples_prepare, sft, rl: it labels the teacher's runs
and prepared samples); a flag left out keeps the YAML value.
--quiet overwrites uq_stage.quiet.  The queries dra_inference runs at once
are its auto value (by backend and GPUs); uq_stage.workers of the YAML
overrides it (null = auto).  The trained models are served by dra_inference as {student}_sft_{run}
(each finished sft run), {student}_rl, {student}_rl_own_init (RL from the base student, e.g.
qwen3.5_4b_rl), {student}_sft_{run}_rl, {student}_sft_{run}_rl_own_init (RL from an sft run), with
the beliefs they were trained from as their default --belief-source (silver for rl_own_init,
gold for the others).
"""

import argparse
import logging
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from training_component.belief_model.shared.config import RL_BELIEFS, load_config
from data_component.training_runs.cli import agents_arg, config_overrides, given_flags, splits_arg
from utils.models import AGENT_BACKENDS, UQ_BACKENDS

_CONFIG_DEFAULT = str(Path(__file__).resolve().parents[1] / "configs" / "belief_training.yaml")

STAGES = ("teacher", "samples_prepare", "sft", "rl")

#: The flags each stage takes (besides --stage, --config).
STAGE_FLAGS = {
    "teacher":  {"dataset", "subset", "retriever", "agent_model", "agent_backend", "belief_teacher",
                 "teacher_backend", "limit", "quiet"},
    "samples_prepare": {"dataset", "subset", "retriever", "agent_model", "agent_backend", "belief_teacher",
                        "teacher_backend"},
    "sft":      {"belief_teacher", "teacher_backend", "belief_student", "lr", "seed", "epochs", "fraction", "patience"},
    "rl":       {"retriever", "agent_backend", "belief_teacher", "teacher_backend", "belief_student",
                 "init_model", "beliefs"},
}
REQUIRED = {
    "teacher":  {"dataset", "subset"},
}
#: The flags that overwrite a key of the YAML (runs.*: of the training data config).
CONFIG_KEYS = {
    "retriever": "runs.retriever",
    "agent_backend": "runs.agent_backend",
    "belief_teacher": "shared.belief_teacher",
    "teacher_backend": "shared.teacher_backend",
    "belief_student": "shared.belief_student",
    "init_model": "rl.init_model",
    "beliefs":    "rl.beliefs",
    "lr":         "sft.learning_rate",
    "seed":       "sft.seed",
    "epochs":     "sft.num_epochs",
    "fraction":   "sft.query_fraction",
    "patience":   "sft.early_stopping_patience",
    "quiet":      "uq_stage.quiet",
}


def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {n}")
    return n


def _positive_float(value: str) -> float:
    x = float(value)
    if not x > 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {x}")
    return x


def _fraction(value: str) -> float:
    x = float(value)
    if not 0 < x <= 1:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {x}")
    return x


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args, parser = _parse_args()
    stage = args.stage
    given = given_flags(args, parser, stage, STAGE_FLAGS, REQUIRED)
    try:
        cfg = load_config(args.config, config_overrides(args, given, CONFIG_KEYS))
    except ValueError as e:
        raise SystemExit(f"--stage {stage}: {e}")
    agents = args.agent_model or list(cfg.runs.agent_models)

    if stage == "teacher":
        from training_component.belief_model.teacher.run import run_teacher
        run_teacher(cfg, args.dataset, args.subset, agents, args.limit)
    elif stage == "samples_prepare":
        from training_component.belief_model.samples_prepare.run import run_samples_prepare
        # A comma list: spaces stripped, each dataset once (in order).
        datasets = list(dict.fromkeys(d.strip() for d in args.dataset.split(",") if d.strip())) \
            if args.dataset else None
        run_samples_prepare(cfg, datasets or None, args.subset, agents)
    elif stage == "sft":
        from training_component.belief_model.sft.train import run_sft
        run_sft(cfg)
    else:
        from training_component.belief_model.rl.loop import run_rl
        run_rl(cfg)


def _parse_args() -> tuple[argparse.Namespace, argparse.ArgumentParser]:
    parser = argparse.ArgumentParser(description="Belief model training, one stage per call.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__,
                                     allow_abbrev=False)
    # ── Stage ───────────────────────────────────────────────────────────────
    parser.add_argument("--stage", type=str, required=True, choices=STAGES, help="Stage to run (see the stages below).")
    parser.add_argument("--config", type=str, default=_CONFIG_DEFAULT, help="YAML settings (default: experiments/configs/belief_training.yaml).")
    # ── Generated runs (create_training_data.py --stage generate) ───────────
    parser.add_argument("--dataset", type=str, default=None, help="teacher (required): infoseek_hard | frames | webshaper | openresearcher | trqa_wiki12_val | trqa_ecommerce_val; samples_prepare: a comma list of them, pooled (default: runs.training_datasets, a dataset not built skipped).")
    parser.add_argument("--subset", type=splits_arg, default=None, help="Comma-separated splits, run one after the other in the given order in the same job, each with the output of its own call (e.g. train,val). teacher (required): train | val; samples_prepare: train | val (default: both, one output file per split, the other kept). Every split is checked before any runs.")
    parser.add_argument("--retriever", type=str, default=None, help="teacher, samples_prepare, rl: the retriever of the generated runs these stages read, as dra_inference --retriever (default: runs.retriever of the training data config).")
    # The default is a list, so argparse does not run agents_arg on it (a given value equal to it is not "given").
    parser.add_argument("--agent-model", type=agents_arg, default=["oss_20b"], help="teacher, samples_prepare: comma-separated agents (e.g. oss_20b,glm); teacher runs each in turn, samples_prepare pools their episodes (its agents are the pool of stages sft and rl); empty: every agent of runs.agent_models (default: oss_20b).")
    parser.add_argument("--agent-backend", type=str, default=None, choices=list(AGENT_BACKENDS), help="teacher, samples_prepare, rl: where the agents of the generated runs ran, as dra_inference --agent-backend (vllm | api): these stages read the runs of this backend (default: runs.agent_backend of the training data config).")
    # ── Teacher ─────────────────────────────────────────────────────────────
    parser.add_argument("--belief-teacher", type=str, default=None, help="teacher, samples_prepare, sft, rl: the teacher belief model, a --uq-model of dra_inference; sft and rl read its prepared samples (default: shared.belief_teacher).")
    parser.add_argument("--teacher-backend", type=str, default=None, choices=list(UQ_BACKENDS), help="teacher, samples_prepare, sft, rl: where the teacher runs, dra_inference's hidden uq_backend: vllm (a server on the job's GPUs) or api (OpenRouter); its runs and prepared samples are labelled {teacher}_{backend} (default: shared.teacher_backend).")
    # ── SFT Training ───────────────────────────────────────────-------------
    parser.add_argument("--belief-student", type=str, default=None, help="sft, rl: the student belief model, a local base --uq-model of dra_inference (default: shared.belief_student); its trained models are served as {student}_sft_{run} (each finished sft run), {student}_rl, {student}_rl_own_init (rl from the base student), {student}_sft_{run}_rl, {student}_sft_{run}_rl_own_init (rl from an sft run).")
    parser.add_argument("--lr", type=_positive_float, default=None, help="sft: the learning rate of the run (default: sft.learning_rate of the YAML, 1e-4, the usual LoRA rate; Agent-BRACE, full fine-tune: 2e-5).")
    parser.add_argument("--seed", type=int, default=None, help="sft: the seed of the run: LoRA init, dropout, sample order (default: sft.seed of the YAML).")
    parser.add_argument("--epochs", type=_positive_int, default=None, help="sft: the epochs of the run (fewer with --patience): the epoch best on sft.select_metric is merged; it sets the learning-rate schedule, so it is part of the run's name (default: sft.num_epochs of the YAML).")
    parser.add_argument("--fraction", type=_fraction, default=None, help="sft: the share of the queries the run uses, in (0, 1]: the same share of each dataset's queries, in the train and the val set alike, a query with all its samples; a shorter run to try settings, named with the share in percent (lr0.0001_s0_ep2_q25); the queries of a smaller share are among those of a larger one and do not depend on --lr or --seed (default: sft.query_fraction of the YAML, 1 = every query).")
    parser.add_argument("--patience", type=_positive_int, default=None, help="sft: early stopping: stop after N epochs in a row without a better sft.select_metric (the learning-rate schedule still spans --epochs; the best epoch is merged either way); part of the run's name (lr0.0001_s0_ep5_p1) (default: sft.early_stopping_patience of the YAML, null = off, every epoch trains).")
    # ── RL Training ───────────────────────────────────────────--------------
    parser.add_argument("--init-model", type=str, default=None, help="rl: the model RL starts from: the base --belief-student (the default, or its name, e.g. qwen3.5_4b) or a finished sft run of it (e.g. lr0.0001_s0_ep5, or its served name qwen3.5_4b_sft_lr0.0001_s0_ep5); it names the run (default: rl.init_model).")
    parser.add_argument("--beliefs", type=str, default=None, choices=RL_BELIEFS, help="rl: starting beliefs, gold (run rl) or own, the student's init call (run rl_own_init) (default: rl.beliefs).")
    # ── Shared ──────────────────────────────────────────────────────────────
    parser.add_argument("--limit", type=_positive_int, default=None, help="teacher: run the next N queries not done yet, N >= 1 (on the train split: how many more train queries get SFT samples).")
    parser.add_argument("--quiet", action="store_true", help="teacher: dra_inference --quiet, minimal logs (default: full logs, uq_stage.quiet of the YAML).")
    return parser.parse_args(), parser


if __name__ == "__main__":
    main()

# Training data (the datasets, their train / val split, the generated runs): experiments/training/create_training_data.py

# python experiments/training/train_belief_model.py --stage teacher --dataset infoseek_hard --subset train,val --quiet --limit 70
# python experiments/training/train_belief_model.py --stage teacher --dataset webshaper --subset val --quiet --limit 50
# python experiments/training/train_belief_model.py --stage teacher --dataset frames --subset train,val --quiet --limit 50
# python experiments/training/train_belief_model.py --stage teacher --dataset openresearcher --subset train,val --quiet --limit 50
# python experiments/training/train_belief_model.py --stage teacher --dataset trqa_wiki12_val --subset train,val --quiet --limit 50

# python experiments/training/train_belief_model.py --stage samples_prepare --dataset infoseek_hard,frames,webshaper,openresearcher --agent-model oss_20b

# python experiments/training/train_belief_model.py --stage sft --lr 1e-4 --seed 0 --epochs 1
# python experiments/training/train_belief_model.py --stage sft --lr 1e-4 --seed 0 --epochs 2 --fraction 0.2
# python experiments/training/train_belief_model.py --stage sft --lr 1e-4 --seed 0 --epochs 5 --patience 1

# python experiments/training/train_belief_model.py --stage rl
# python experiments/training/train_belief_model.py --stage rl --init-model lr0.0001_s0_ep5
# python experiments/training/train_belief_model.py --stage rl --init-model lr0.0001_s0_ep5 --beliefs own

# Evaluation: dra_inference's uq stage on a generated run, e.g.
# python experiments/inference/dra_inference.py --stage uq --uq-method belief_model,verbalized_confidence --uq-model qwen3.5_4b_rl --dataset infoseek_hard --subset val --agent-model oss_20b
