"""Belief model training, one stage per call (``src/belief_model_training``).

    data_prepare    the questions of a training dataset worth its gold
              passages, no LLM call: --dataset (infoseek_hard | frames |
              webshaper | openresearcher | trqa_wiki12_val |
              trqa_ecommerce_val); source as loaded in
              data_raw/training_datasets_raw/{dataset}, the questions that pass
              the checks in its prepared.jsonl
    data_relevance  the gold passages (qrels), rows and sft / rl / val split
              of the prepared questions (LLM calls: the fact LLM
              --fact-model on --fact-backend (api: OpenRouter; vllm: a
              server on the job's GPUs, started for the facts to write), frames, webshaper and
              openresearcher; the judge
              of the gold passages --judge-model, every dataset but the TRQA
              ones; none for the TRQA datasets): --dataset,
              --limit (the next N prepared questions; 0 = rewrite the
              files only)
    generate  dra_inference --stage generate on --dataset / --subset (sft | rl |
              val, or a comma list run in order) for each agent of --agent-model (a comma list; default oss_20b);
              then the statistics
    teacher   dra_inference --stage uq --uq-method belief_model,verbalized_confidence
              --uq-model {--belief-teacher, default shared.belief_teacher} on the
              backend --teacher-backend (default shared.teacher_backend) --belief-source
              gold on --dataset / --subset (sft | rl | val, or a comma list) for each agent, over the
              generated trajectories (uq/belief_model/{teacher}/ of each run,
              teacher = {model}_{backend}, e.g. qwen3.8_27b_vllm);
              each query's belief init right before its updates (banked)
    filter    what is trained on (CPU), on --dataset (a comma list, pooled; default
              shared.training_datasets) / --subset (sft | rl | val, a comma list;
              default all) / --agent-model (a comma list, pooled; default oss_20b;
              the agents sft and rl train on): first the teacher's gold beliefs no uq run made (of the
              rl / val episodes; banked ones read), then the SFT samples (the
              teacher's good calls, --belief-teacher, each with its bucket, the
              neutral update samples 50/50 and the scores y-balanced over all
              datasets, and the gold init of each query) and the RL episodes, one
              file per split under
              {BELIEF_TRAINING_ROOT}/filter/{teacher} (rules: the filter section)
    sft       one LoRA SFT run of --belief-student (default shared.belief_student) on the
              filtered samples, on one GPU: --lr, --seed, --epochs (default sft.learning_rate,
              sft.seed, sft.num_epochs), named lr{lr}_s{seed}_ep{epochs} (a stopped run
              resumes, a finished one is not trained again); --fraction (default
              sft.query_fraction, 1): a shorter run on that share of the queries of each
              dataset, train and val alike, named ..._q{percent}; --patience N
              (default sft.early_stopping_patience, null = off): early stopping after N
              epochs without a lower validation loss, named ..._p{N}; merged into
              {BELIEF_TRAINING_ROOT}/{student}/sft/runs/{run}/final and served as
              {student}_sft_{run}
    rl        outcome training on belief chains of the filtered episodes: a Brier loss on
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
belief_model (belief_model_training.shared.inference.UQ_METHOD) and the
agent's verbalized confidence as a baseline (BASELINE_UQ_METHODS, no LLM
call), both scored in the run's eval/metrics.md; training reads the belief
model's files only.

A training dataset not built yet (no queries file, e.g. trqa_ecommerce_val
until its corpus is added) is skipped by the stages generate to filter,
with a warning.

Settings: --config (YAML; sections shared, data (stages data_prepare and
data_relevance), generate, uq_stage,
filter, sft, rl); to change one, edit the YAML or pass another file.  The
flags --belief-teacher, --belief-student, --init-model and --beliefs overwrite their YAML
keys, --lr, --seed, --epochs, --fraction and --patience overwrite sft.learning_rate, sft.seed, sft.num_epochs, sft.query_fraction and sft.early_stopping_patience; --retriever overwrites shared.retriever and --agent-backend overwrites shared.agent_backend
(stages generate, teacher, filter, rl: they name the runs these stages read).
The teacher's backend (dra_inference's hidden uq_backend): --teacher-backend overwrites
shared.teacher_backend (stages teacher, filter, sft, rl: it labels the teacher's runs
and filter files); a flag left out keeps the YAML value.
--quiet overwrites generate.quiet and uq_stage.quiet.  The queries dra_inference runs at once
are its auto value (by backend and GPUs); generate.workers and uq_stage.workers of the YAML
override it (null = auto).  The trained models are served by dra_inference as {student}_sft_{run}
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

from belief_model_training.shared.config import RL_BELIEFS, load_config
from utils.models import AGENT_BACKENDS, AGENT_MODEL_TO_LLM, TRAINED_BELIEF_RUNS, UQ_BACKENDS, UQ_MODEL_ROUTES
from indexing_corpus_dataset.training_datasets.config import (
    DEFAULT_FACT_BACKEND, DEFAULT_FACT_MODEL, DEFAULT_JUDGE_MODEL,
)

_CONFIG_DEFAULT = str(Path(__file__).resolve().parents[1] / "configs" / "belief_training.yaml")

STAGES = ("data_prepare", "data_relevance", "generate", "teacher", "filter", "sft", "rl")

#: The flags each stage takes (besides --stage, --config).
STAGE_FLAGS = {
    "data_prepare":   {"dataset"},
    "data_relevance": {"dataset", "limit", "judge_model", "fact_model", "fact_backend"},
    "generate": {"dataset", "subset", "retriever", "agent_model", "agent_backend", "limit", "quiet"},
    "teacher":  {"dataset", "subset", "retriever", "agent_model", "agent_backend", "belief_teacher",
                 "teacher_backend", "limit", "quiet"},
    "filter":   {"dataset", "subset", "retriever", "agent_model", "agent_backend", "belief_teacher",
                 "teacher_backend"},
    "sft":      {"belief_teacher", "teacher_backend", "belief_student", "lr", "seed", "epochs", "fraction", "patience"},
    "rl":       {"retriever", "agent_backend", "belief_teacher", "teacher_backend", "belief_student",
                 "init_model", "beliefs"},
}
REQUIRED = {
    "data_prepare":   {"dataset"},
    "data_relevance": {"dataset"},
    "generate": {"dataset", "subset"},
    "teacher":  {"dataset", "subset"},
}
#: The flags that overwrite a key of the YAML.
CONFIG_KEYS = {
    "retriever": "shared.retriever",
    "agent_backend": "shared.agent_backend",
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
    "quiet":      ("generate.quiet", "uq_stage.quiet"),
}


def _non_negative_int(value: str) -> int:
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {n}")
    return n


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


def _splits(value: str) -> list[str]:
    """The splits of a ``--subset`` value (comma-separated, in order,
    without repeats), as dra_inference reads ``--uq-method``."""
    splits = list(dict.fromkeys(s.strip() for s in value.split(",") if s.strip()))
    if not splits:
        raise argparse.ArgumentTypeError(f"no split in {value!r}")
    return splits


def _agents(value: str) -> list[str]:
    """The agents of an ``--agent-model`` value (comma-separated, in
    order, without repeats); empty: every agent of shared.agent_models."""
    agents = list(dict.fromkeys(a.strip() for a in value.split(",") if a.strip()))
    unknown = [a for a in agents if a not in AGENT_MODEL_TO_LLM]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown agents {unknown} (known: {sorted(AGENT_MODEL_TO_LLM)})")
    return agents


def _flag(name: str) -> str:
    return "--" + name.replace("_", "-")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args, parser = _parse_args()
    stage = args.stage
    # A flag that overwrites a YAML key defaults to None (the YAML's value); a flag with a
    # default of its own counts as given when set to another value.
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
    agents = args.agent_model or list(cfg.shared.agent_models)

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
        # A comma list: spaces stripped, each dataset once (in order).
        datasets = list(dict.fromkeys(d.strip() for d in args.dataset.split(",") if d.strip())) \
            if args.dataset else None
        run_filter(cfg, datasets or None, args.subset, agents)
    elif stage == "sft":
        from belief_model_training.sft.train import run_sft
        run_sft(cfg)
    else:
        from belief_model_training.rl.loop import run_rl
        run_rl(cfg)


def _parse_args() -> tuple[argparse.Namespace, argparse.ArgumentParser]:
    parser = argparse.ArgumentParser(description="Belief model training, one stage per call.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__,
                                     allow_abbrev=False)
    # ── Stage ───────────────────────────────────────────────────────────────
    parser.add_argument("--stage", type=str, required=True, choices=STAGES, help="Stage to run (see the stages below).")
    parser.add_argument("--config", type=str, default=_CONFIG_DEFAULT, help="YAML settings (default: experiments/configs/belief_training.yaml).")
    # ── Data ────────────────────────────────────────────────────────────────
    parser.add_argument("--dataset", type=str, default=None, help="data_prepare, data_relevance, generate, teacher (required): infoseek_hard | frames | webshaper | openresearcher | trqa_wiki12_val | trqa_ecommerce_val; filter: a comma list of them, pooled (default: shared.training_datasets, a dataset not built skipped).")
    parser.add_argument("--subset", type=_splits, default=None, help="Comma-separated splits, run one after the other in the given order in the same job, each with the output of its own call (e.g. sft,rl,val). generate, teacher (required): sft | rl | val; filter: sft | rl | val (default: all, one output file per split, the others kept). Every split is checked before any runs.")
    parser.add_argument("--retriever", type=str, default=None, help="generate, teacher, filter, rl: the retriever, as dra_inference --retriever (its index must be built for --dataset); the stages after generate read the runs of this retriever (default: shared.retriever of the YAML).")
    # ── Data relevance ───────────────────────────────-----------------------
    parser.add_argument("--judge-model", type=str, default=DEFAULT_JUDGE_MODEL, help=f"data_relevance: the judge of the gold passages, one call per (fact, passage) pair (default: {DEFAULT_JUDGE_MODEL}, TRQA's judge).")
    parser.add_argument("--fact-model", type=str, default=DEFAULT_FACT_MODEL, choices=[m for m in UQ_MODEL_ROUTES if m not in TRAINED_BELIEF_RUNS], help=f"data_relevance: the fact LLM of frames (the property of each gold page), webshaper (the gold pages of each fact) and openresearcher (the facts of the question and the answer, with their gold pages), one call per question: a base --uq-model of dra_inference (not a trained belief model), called as the uq methods call it (reasoning off, the same sampling; on api its precision pin) (default: {DEFAULT_FACT_MODEL}).")
    parser.add_argument("--fact-backend", type=str, default=DEFAULT_FACT_BACKEND, choices=list(UQ_BACKENDS), help=f"data_relevance: where the fact LLM runs: api (OpenRouter, OPENROUTER_API_KEY) or vllm (a server on the job's GPUs, started only when there are facts to write and stopped before the judge; ask for a GPU) (default: {DEFAULT_FACT_BACKEND}). The fact memory keeps one model; its rows may come from either backend.")
    # ── Generation -----─────────--------------------------------------------
    # The default is a list, so argparse does not run _agents on it (a given value equal to it is not "given").
    parser.add_argument("--agent-model", type=_agents, default=["oss_20b"], help="generate, teacher, filter: comma-separated agents (e.g. oss_20b,glm); generate and teacher run each in turn, filter pools their episodes (its agents are the pool of stages sft and rl); empty: every agent of shared.agent_models (default: oss_20b).")
    parser.add_argument("--agent-backend", type=str, default=None, choices=list(AGENT_BACKENDS), help="generate, teacher, filter, rl: where the agents run, as dra_inference --agent-backend: vllm (local vLLM server on the job's GPUs, token logprobs saved) or api (OpenRouter, the same requests, one GPU for the retriever); the stages after generate read the runs of this backend (default: shared.agent_backend of the YAML).")
    # ── Teacher ───────────────────────────----------------------------------
    parser.add_argument("--belief-teacher", type=str, default=None, help="teacher, filter, sft, rl: the teacher belief model, a --uq-model of dra_inference; sft and rl read its filter files (default: shared.belief_teacher).")
    parser.add_argument("--teacher-backend", type=str, default=None, choices=list(UQ_BACKENDS), help="teacher, filter, sft, rl: where the teacher runs, dra_inference's hidden uq_backend: vllm (a server on the job's GPUs) or api (OpenRouter); its runs and filter files are labelled {teacher}_{backend} (default: shared.teacher_backend).")
    # ── SFT Training ───────────────────────────────────────────-------------
    parser.add_argument("--belief-student", type=str, default=None, help="sft, rl: the student belief model, a local base --uq-model of dra_inference (default: shared.belief_student); its trained models are served as {student}_sft_{run} (each finished sft run), {student}_rl, {student}_rl_own_init (rl from the base student), {student}_sft_{run}_rl, {student}_sft_{run}_rl_own_init (rl from an sft run).")
    parser.add_argument("--lr", type=_positive_float, default=None, help="sft: the learning rate of the run (default: sft.learning_rate of the YAML, 1e-4, the usual LoRA rate; Agent-BRACE, full fine-tune: 2e-5).")
    parser.add_argument("--seed", type=int, default=None, help="sft: the seed of the run: LoRA init, dropout, sample order (default: sft.seed of the YAML).")
    parser.add_argument("--epochs", type=_positive_int, default=None, help="sft: the epochs of the run (fewer with --patience): the epoch with the lowest validation loss is merged; it sets the learning-rate schedule, so it is part of the run's name (default: sft.num_epochs of the YAML).")
    parser.add_argument("--fraction", type=_fraction, default=None, help="sft: the share of the queries the run uses, in (0, 1]: the same share of each dataset's queries, in the train and the val set alike, a query with all its samples; a shorter run to try settings, named with the share in percent (lr0.0001_s0_ep2_q25); the queries of a smaller share are among those of a larger one and do not depend on --lr or --seed (default: sft.query_fraction of the YAML, 1 = every query).")
    parser.add_argument("--patience", type=_positive_int, default=None, help="sft: early stopping: stop after N epochs in a row without a lower mean validation loss (the learning-rate schedule still spans --epochs; the best epoch is merged either way); part of the run's name (lr0.0001_s0_ep5_p1) (default: sft.early_stopping_patience of the YAML, null = off, every epoch trains).")
    # ── RL Training ───────────────────────────────────────────--------------
    parser.add_argument("--init-model", type=str, default=None, help="rl: the model RL starts from: the base --belief-student (the default, or its name, e.g. qwen3.5_4b) or a finished sft run of it (e.g. lr0.0001_s0_ep5, or its served name qwen3.5_4b_sft_lr0.0001_s0_ep5); it names the run (default: rl.init_model).")
    parser.add_argument("--beliefs", type=str, default=None, choices=RL_BELIEFS, help="rl: starting beliefs, gold (run rl) or own, the student's init call (run rl_own_init) (default: rl.beliefs).")
    # ── Shared ──────────────────────────────────────────────────────────────
    parser.add_argument("--limit", type=_non_negative_int, default=None, help="data_relevance: process the next N prepared questions (0 = rewrite the files only); generate, teacher: run N queries.")
    parser.add_argument("--quiet", action="store_true", help="generate, teacher: dra_inference --quiet, minimal logs (default: full logs, generate.quiet / uq_stage.quiet of the YAML).")
    return parser.parse_args(), parser


if __name__ == "__main__":
    main()

# python experiments/training/train_belief_model.py --stage data_prepare --dataset infoseek_hard
# python experiments/training/train_belief_model.py --stage data_prepare --dataset trqa_wiki12_val
# python experiments/training/train_belief_model.py --stage data_prepare --dataset trqa_ecommerce_val
# python experiments/training/train_belief_model.py --stage data_prepare --dataset frames
# python experiments/training/train_belief_model.py --stage data_prepare --dataset webshaper
# python experiments/training/train_belief_model.py --stage data_prepare --dataset openresearcher

# python experiments/training/train_belief_model.py --stage data_relevance --dataset infoseek_hard --limit 500
# python experiments/training/train_belief_model.py --stage data_relevance --dataset webshaper --limit 50
# python experiments/training/train_belief_model.py --stage data_relevance --dataset frames --limit 100
# python experiments/training/train_belief_model.py --stage data_relevance --dataset openresearcher --limit 500
# python experiments/training/train_belief_model.py --stage data_relevance --dataset trqa_wiki12_val
# python experiments/training/train_belief_model.py --stage data_relevance --dataset trqa_ecommerce_val

# python experiments/training/train_belief_model.py --stage generate --dataset infoseek_hard --subset sft,val --quiet --limit 10
# python experiments/training/train_belief_model.py --stage generate --dataset webshaper --subset sft,val --quiet --limit 50
# python experiments/training/train_belief_model.py --stage generate --dataset frames --subset sft,val --quiet --limit 50
# python experiments/training/train_belief_model.py --stage generate --dataset openresearcher --subset sft,val --quiet --limit 50 
# python experiments/training/train_belief_model.py --stage generate --dataset trqa_wiki12_val --subset sft,val --quiet --limit 50

# python experiments/training/train_belief_model.py --stage teacher --dataset infoseek_hard --subset sft,val --quiet --limit 70
# python experiments/training/train_belief_model.py --stage teacher --dataset webshaper --subset val --quiet --limit 50
# python experiments/training/train_belief_model.py --stage teacher --dataset frames --subset sft,val --quiet --limit 50
# python experiments/training/train_belief_model.py --stage teacher --dataset openresearcher --subset sft,val --quiet --limit 50 
# python experiments/training/train_belief_model.py --stage teacher --dataset trqa_wiki12_val --subset sft,val --quiet --limit 50

# python experiments/training/train_belief_model.py --stage filter --dataset infoseek_hard,frames,webshaper,openresearcher --subset sft,val --agent-model oss_20b

# python experiments/training/train_belief_model.py --stage sft --lr 1e-4 --seed 0 --epochs 1
# python experiments/training/train_belief_model.py --stage sft --lr 1e-4 --seed 0 --epochs 2 --fraction 0.2
# python experiments/training/train_belief_model.py --stage sft --lr 1e-4 --seed 0 --epochs 5 --patience 1

# python experiments/training/train_belief_model.py --stage rl
# python experiments/training/train_belief_model.py --stage rl --init-model lr0.0001_s0_ep5
# python experiments/training/train_belief_model.py --stage rl --init-model lr0.0001_s0_ep5 --beliefs own

# Evaluation: dra_inference's uq stage on a generated run, e.g.
# python experiments/inference/dra_inference.py --stage uq --uq-method belief_model,verbalized_confidence --uq-model qwen3.5_4b_rl --dataset infoseek_hard --subset val --agent-model oss_20b
