"""Training of the uncertainty-aware deep research agent, one stage per call
(``src/training_component/dra_model``), on the training datasets of
create_training_data.py (their train / val split).

The agent (--agent-model belief_dra_* of dra_inference) thinks, searches and,
after every search, reads the belief a frozen belief model holds, in a
<belief_state> block.  Only the agent is trained; the belief model
(--belief-model, a --uq-model of dra_inference, base or trained) is never
updated.  --belief-model none trains the same agent without the block: the
control of the same budget.

    teacher   dra_inference --stage generate --agent-model {--dra-teacher, default
              shared.dra_teacher} --agent-backend {--teacher-backend} --belief-model
              {--belief-model} on --dataset / --subset (train | val, or a comma list):
              the teacher's trajectories, each query's conversation as sent
              (chat/{qid}.json), its belief records (belief_live/) and the
              correctness y of its answer (--limit: the next N queries)
    samples_prepare  what is trained on (CPU), on --dataset (a comma list, pooled; default
              runs.training_datasets) / --subset (train | val, a comma list; default
              both): the SFT samples (the teacher's conversations that ended by its
              own answer, judged correct, every turn one action, no search asked twice,
              within samples_prepare.max_searches) and the RL questions (every query with
              a gold answer), one file per split under
              {DRA_TRAINING_ROOT}/samples/{retriever}/{teacher}_{backend}_{belief model}
    sft       one LoRA SFT run of --dra-student (default shared.dra_student) on the
              prepared samples, on one GPU: the loss on the agent's turns only (its
              reasoning and its action); --lr, --seed, --epochs, --fraction, --patience
              as in belief model training; named {belief model}_lr{lr}_s{seed}_ep{epochs};
              the epoch with the lowest validation loss merged into
              {DRA_TRAINING_ROOT}/{student}/sft/runs/{run}/final and served as
              {student}_sft_{run}
    rl        outcome training on live rollouts from --init-model (a finished sft run):
              the student runs the inference agent on a vLLM engine in this process, with
              the retriever and the belief model, with dra_inference's caps and stop strings;
              reward = ended by its own answer and judged correct; group policy gradient
              (PPO clip) on its turns; the validation (the inference sampling, seeded) with
              the best accuracy merged into .../sft/runs/{run}/rl/final, served as
              {student}_sft_{run}_rl

Evaluation is no stage: dra_inference --agent-model {student}_sft_{run} (or
..._rl) --belief-model {the run's belief model} on a split; the same without
--belief-model for a run trained without the block.

Settings: --config (YAML; sections shared, generate_stage, samples_prepare,
sft, rl).  The datasets, the retriever and the inference config are the runs
section of the training data config (shared.training_data_config), the one
create_training_data.py uses.  The flags --dra-teacher, --teacher-backend,
--dra-student, --belief-model and --init-model overwrite their YAML keys;
--lr, --seed, --epochs, --fraction and --patience overwrite sft.learning_rate,
sft.seed, sft.num_epochs, sft.query_fraction and sft.early_stopping_patience;
--retriever overwrites runs.retriever; --quiet overwrites generate_stage.quiet.
The belief model's backend is shared.belief_backend of the YAML.
"""

import argparse
import logging
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from data_component.training_runs.cli import config_overrides, given_flags, splits_arg
from training_component.dra_model.shared.config import NO_BELIEF, load_config
from utils.models import AGENT_BACKENDS, STUDENT_DRA_MODELS, TEACHER_DRA_MODELS, UQ_MODEL_ROUTES

_CONFIG_DEFAULT = str(Path(__file__).resolve().parents[1] / "configs" / "dra_training.yaml")

STAGES = ("teacher", "samples_prepare", "sft", "rl")

#: The flags each stage takes (besides --stage, --config).
STAGE_FLAGS = {
    "teacher":  {"dataset", "subset", "retriever", "dra_teacher", "teacher_backend", "belief_model", "limit",
                 "quiet"},
    "samples_prepare": {"dataset", "subset", "retriever", "dra_teacher", "teacher_backend", "belief_model"},
    "sft":      {"retriever", "dra_teacher", "teacher_backend", "belief_model", "dra_student", "lr", "seed",
                 "epochs", "fraction", "patience"},
    "rl":       {"retriever", "dra_teacher", "teacher_backend", "belief_model", "dra_student", "init_model"},
}
REQUIRED = {
    "teacher":  {"dataset", "subset"},
    "rl":       {"init_model"},
}
#: The flags that overwrite a key of the YAML (runs.*: of the training data config).
CONFIG_KEYS = {
    "retriever": "runs.retriever",
    "dra_teacher": "shared.dra_teacher",
    "teacher_backend": "shared.teacher_backend",
    "dra_student": "shared.dra_student",
    "belief_model": "shared.belief_model",
    "init_model": "rl.init_model",
    "lr":         "sft.learning_rate",
    "seed":       "sft.seed",
    "epochs":     "sft.num_epochs",
    "fraction":   "sft.query_fraction",
    "patience":   "sft.early_stopping_patience",
    "quiet":      "generate_stage.quiet",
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

    if stage == "teacher":
        from training_component.dra_model.teacher.run import run_teacher
        run_teacher(cfg, args.dataset, args.subset, args.limit)
    elif stage == "samples_prepare":
        from training_component.dra_model.samples_prepare.run import run_samples_prepare
        # A comma list: spaces stripped, each dataset once (in order).
        datasets = list(dict.fromkeys(d.strip() for d in args.dataset.split(",") if d.strip())) \
            if args.dataset else None
        run_samples_prepare(cfg, datasets or None, args.subset)
    elif stage == "sft":
        from training_component.dra_model.sft.train import run_sft
        run_sft(cfg)
    else:
        from training_component.dra_model.rl.loop import run_rl
        run_rl(cfg)


def _parse_args() -> tuple[argparse.Namespace, argparse.ArgumentParser]:
    parser = argparse.ArgumentParser(description="Training of the uncertainty-aware agent, one stage per call.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__,
                                     allow_abbrev=False)
    # ── Stage ───────────────────────────────────────────────────────────────
    parser.add_argument("--stage", type=str, required=True, choices=STAGES, help="Stage to run (see the stages below).")
    parser.add_argument("--config", type=str, default=_CONFIG_DEFAULT, help="YAML settings (default: experiments/configs/dra_training.yaml).")
    # ── Datasets ────────────────────────────────────────────────────────────
    parser.add_argument("--dataset", type=str, default=None, help="teacher (required): infoseek_hard | frames | webshaper | openresearcher | trqa_wiki12_val | trqa_ecommerce_val; samples_prepare: a comma list of them, pooled (default: runs.training_datasets, a dataset not built or without a teacher run skipped).")
    parser.add_argument("--subset", type=splits_arg, default=None, help="Comma-separated splits, run one after the other in the given order (e.g. train,val). teacher (required): train | val; samples_prepare: train | val (default: both, one output file per split, the other kept).")
    parser.add_argument("--retriever", type=str, default=None, help="teacher, samples_prepare, sft, rl: the retriever the agent searches with, as dra_inference --retriever; it names the teacher's runs and the folder of the prepared samples (default: runs.retriever of the training data config).")
    # ── Teacher and belief model ────────────────────────────────────────────
    parser.add_argument("--dra-teacher", type=str, default=None, choices=list(TEACHER_DRA_MODELS), help="teacher, samples_prepare, sft, rl: the teacher agent, an --agent-model of dra_inference; sft and rl read its prepared samples (default: shared.dra_teacher).")
    parser.add_argument("--teacher-backend", type=str, default=None, choices=list(AGENT_BACKENDS), help="teacher, samples_prepare, sft, rl: where the teacher agent runs, dra_inference's --agent-backend; its runs and prepared samples are labelled {teacher}_{backend}_{belief model} (default: shared.teacher_backend).")
    parser.add_argument("--belief-model", type=str, default=None, choices=[NO_BELIEF, *UQ_MODEL_ROUTES], help="teacher, samples_prepare, sft, rl: the frozen belief model whose belief the agent reads after every search, a --uq-model of dra_inference (base or trained), on shared.belief_backend; none: the agent without the belief block (the control). It names the teacher's runs, the prepared samples and the sft run (default: shared.belief_model).")
    # ── SFT Training ────────────────────────────────────────────────────────
    parser.add_argument("--dra-student", type=str, default=None, choices=list(STUDENT_DRA_MODELS), help="sft, rl: the student agent, a base --agent-model of dra_inference (default: shared.dra_student); its trained models are served as {student}_sft_{run}, {student}_sft_{run}_last and {student}_sft_{run}_rl.")
    parser.add_argument("--lr", type=_positive_float, default=None, help="sft: the learning rate of the run (default: sft.learning_rate of the YAML, 1e-4).")
    parser.add_argument("--seed", type=int, default=None, help="sft: the seed of the run: LoRA init, dropout, sample order (default: sft.seed of the YAML).")
    parser.add_argument("--epochs", type=_positive_int, default=None, help="sft: the epochs of the run (fewer with --patience); the epoch with the lowest validation loss is merged; part of the run's name (default: sft.num_epochs of the YAML).")
    parser.add_argument("--fraction", type=_fraction, default=None, help="sft: the share of the queries the run uses, in (0, 1]: the same share of each dataset's queries, train and val alike; a shorter run to try settings, named with the share in percent (..._q25) (default: sft.query_fraction of the YAML, 1 = every query).")
    parser.add_argument("--patience", type=_positive_int, default=None, help="sft: early stopping after N epochs in a row without a lower validation loss; part of the run's name (..._p1) (default: sft.early_stopping_patience of the YAML, null = off).")
    # ── RL Training ─────────────────────────────────────────────────────────
    parser.add_argument("--init-model", type=str, default=None, help="rl (required): the finished sft run of the student RL starts from, by its run name (e.g. qwen3.8_27b_vllm_lr0.0001_s0_ep3) or its served name ({student}_sft_{run}); it names the run.")
    # ── Shared ──────────────────────────────────────────────────────────────
    parser.add_argument("--limit", type=_positive_int, default=None, help="teacher: run the next N queries not done yet, N >= 1.")
    parser.add_argument("--quiet", action="store_true", help="teacher: dra_inference --quiet, minimal logs (default: full logs, generate_stage.quiet of the YAML).")
    return parser.parse_args(), parser


if __name__ == "__main__":
    main()

# Training data (the datasets and their train / val split): experiments/training/create_training_data.py

# python experiments/training/train_dra_model.py --stage teacher --dataset infoseek_hard --subset train,val --quiet --limit 50
# python experiments/training/train_dra_model.py --stage teacher --dataset infoseek_hard --subset val --quiet --limit 50 --belief-model none

# python experiments/training/train_dra_model.py --stage samples_prepare --dataset infoseek_hard,frames,webshaper,openresearcher

# python experiments/training/train_dra_model.py --stage sft --lr 1e-4 --seed 0 --epochs 3
# python experiments/training/train_dra_model.py --stage sft --lr 1e-4 --seed 0 --epochs 2 --fraction 0.2

# python experiments/training/train_dra_model.py --stage rl --init-model qwen3.8_27b_vllm_lr0.0001_s0_ep3

# Evaluation: dra_inference with the served model beside the run's belief model, e.g.
# python experiments/inference/dra_inference.py --stage generate --agent-model belief_dra_9b_sft_qwen3.8_27b_vllm_lr0.0001_s0_ep3 --belief-model qwen3.8_27b --dataset infoseek_hard --subset val
