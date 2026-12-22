"""Training data creation, one stage per call (``src/data_component``): what
every training pipeline starts from (the belief model's,
train_belief_model.py; the deep research agent's, train_dra_model.py).

    data_prepare    the questions of a training dataset worth its gold
              passages, no LLM call: --dataset (infoseek_hard | frames |
              webshaper | openresearcher | trqa_wiki12_val |
              trqa_ecommerce_val); source as loaded in
              data_raw/training_datasets_raw/{dataset}, the questions that pass
              the checks in its prepared.jsonl
    data_relevance  the gold passages (qrels), rows and train / val split
              of the prepared questions (LLM calls: the fact LLM
              --fact-model on --fact-backend (api: OpenRouter; vllm: a
              server on the job's GPUs, started for the facts to write), frames, webshaper and
              openresearcher; the judge
              of the gold passages --judge-model, every dataset but the TRQA
              ones; none for the TRQA datasets): --dataset,
              --limit (the next N prepared questions; 0 = rewrite the
              files only), --val-percent (the share of val; other shares than
              a dataset was split with move queries between its splits)
    generate  dra_inference --stage generate on --dataset / --subset (train |
              val, or a comma list run in order) for each agent of --agent-model (a comma list; default oss_20b):
              the frozen agents' trajectories and the judged correctness of their answers;
              then the statistics

The train / val split is made by data_relevance, so every training
pipeline holds out the same queries: a pipeline trains on train in each of
its phases (belief model training: SFT and RL both) and validates on val.

A training dataset not built yet (no queries file) is skipped by stage
generate, with a warning.

Settings: --config (YAML; sections runs, data (stages data_prepare and
data_relevance), generate); to change one, edit the YAML or pass another
file.  --retriever overwrites runs.retriever and --agent-backend
overwrites runs.agent_backend (stage generate: they name its runs),
--quiet overwrites generate.quiet.  The queries dra_inference runs at once
are its auto value (by backend and GPUs); generate.workers of the YAML
overrides it (null = auto).  The training pipelines read the runs section
of the same file to find the generated runs.
"""

import argparse
import logging

from dotenv import load_dotenv

load_dotenv()

from data_component.training_datasets.config import (
    DEFAULT_FACT_BACKEND, DEFAULT_FACT_MODEL, DEFAULT_JUDGE_MODEL,
)
from data_component.training_runs.cli import agents_arg, config_overrides, given_flags, non_negative_int, percent_arg, splits_arg
from data_component.training_runs.config import DEFAULT_CONFIG, load_config
from utils.models import AGENT_BACKENDS, TRAINED_BELIEF_RUNS, UQ_BACKENDS, UQ_MODEL_ROUTES

STAGES = ("data_prepare", "data_relevance", "generate")

#: The flags each stage takes (besides --stage, --config).
STAGE_FLAGS = {
    "data_prepare":   {"dataset"},
    "data_relevance": {"dataset", "limit", "judge_model", "fact_model", "fact_backend", "val_percent"},
    "generate": {"dataset", "subset", "retriever", "agent_model", "agent_backend", "limit", "quiet"},
}
REQUIRED = {
    "data_prepare":   {"dataset"},
    "data_relevance": {"dataset"},
    "generate": {"dataset", "subset"},
}
#: The flags that overwrite a key of the YAML.
CONFIG_KEYS = {
    "retriever": "runs.retriever",
    "agent_backend": "runs.agent_backend",
    "quiet": "generate.quiet",
}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args, parser = _parse_args()
    stage = args.stage
    given = given_flags(args, parser, stage, STAGE_FLAGS, REQUIRED)
    try:
        cfg = load_config(args.config, config_overrides(args, given, CONFIG_KEYS))
    except ValueError as e:
        raise SystemExit(f"--stage {stage}: {e}")

    if stage == "data_prepare":
        from data_component.training_datasets import prepare
        prepare(_build_config(cfg), _dataset_paths(args.dataset))
    elif stage == "data_relevance":
        from data_component.training_datasets import build_relevance
        from data_component.training_datasets.config import SplitConfig
        build = _build_config(cfg)
        build.gold_passages.model = args.judge_model
        build.facts.model = args.fact_model
        build.facts.backend = args.fact_backend
        if args.val_percent is not None:
            build.split = SplitConfig.of_val_percent(args.val_percent)
        build_relevance(build, _dataset_paths(args.dataset), args.limit, resplit=args.val_percent is not None)
    else:
        if args.limit == 0:
            raise SystemExit("--stage generate: --limit must be >= 1 (leave it out to run every query)")
        from data_component.training_runs.generate import run_generate
        run_generate(cfg, args.dataset, args.subset, args.agent_model or list(cfg.runs.agent_models), args.limit)


def _build_config(cfg):
    """The dataset build settings: the ``data`` section of the YAML."""
    from data_component.training_datasets import load_config as load_build_config

    try:
        return load_build_config(cfg.data)
    except ValueError as e:
        raise SystemExit(f"--config, section data: {e}")


def _dataset_paths(dataset: str):
    from data_component.training_datasets import DatasetPaths

    try:
        return DatasetPaths(dataset)
    except ValueError as e:
        raise SystemExit(f"--dataset {dataset}: {e}")


def _parse_args() -> tuple[argparse.Namespace, argparse.ArgumentParser]:
    parser = argparse.ArgumentParser(description="Training data creation, one stage per call.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__,
                                     allow_abbrev=False)
    # ── Stage ───────────────────────────────────────────────────────────────
    parser.add_argument("--stage", type=str, required=True, choices=STAGES, help="Stage to run (see the stages below).")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="YAML settings (default: experiments/configs/training_data.yaml).")
    # ── Data ────────────────────────────────────────────────────────────────
    parser.add_argument("--dataset", type=str, default=None, help="Every stage (required): infoseek_hard | frames | webshaper | openresearcher | trqa_wiki12_val | trqa_ecommerce_val.")
    parser.add_argument("--subset", type=splits_arg, default=None, help="generate (required): train | val, or a comma list (e.g. train,val) run one after the other in the given order in the same job, each with the output of its own call. Every split is checked before any runs.")
    parser.add_argument("--retriever", type=str, default=None, help="generate: the retriever, as dra_inference --retriever (its index must be built for --dataset); it names the runs, which the training pipelines read (default: runs.retriever of the YAML).")
    # ── Data relevance ──────────────────────────────────────────────────────
    parser.add_argument("--judge-model", type=str, default=DEFAULT_JUDGE_MODEL, help=f"data_relevance: the judge of the gold passages, one call per (fact, passage) pair (default: {DEFAULT_JUDGE_MODEL}, TRQA's judge).")
    parser.add_argument("--fact-model", type=str, default=DEFAULT_FACT_MODEL, choices=[m for m in UQ_MODEL_ROUTES if m not in TRAINED_BELIEF_RUNS], help=f"data_relevance: the fact LLM of frames (the property of each gold page), webshaper (the gold pages of each fact) and openresearcher (the facts of the question and the answer, with their gold pages), one call per question: a base --uq-model of dra_inference (not a trained belief model), called as the uq methods call it (reasoning off, the same sampling; on api its precision pin) (default: {DEFAULT_FACT_MODEL}).")
    parser.add_argument("--fact-backend", type=str, default=DEFAULT_FACT_BACKEND, choices=list(UQ_BACKENDS), help=f"data_relevance: where the fact LLM runs: api (OpenRouter, OPENROUTER_API_KEY) or vllm (a server on the job's GPUs, started only when there are facts to write and stopped before the judge; ask for a GPU) (default: {DEFAULT_FACT_BACKEND}). The fact memory keeps one model; its rows may come from either backend.")
    parser.add_argument("--val-percent", type=percent_arg, default=5, help="data_relevance: the percent of a dataset's queries in val (0 < P < 100), the others in train. On a dataset split with other shares, only the queries one split has too many of move to the other (with --limit 0 nothing else changes); then move their generated runs with scripts/move_resplit_runs.py. Left out: the shares of data.split of the YAML (95 / 5), refused on a dataset split with other ones.")
    # ── Generation ──────────────────────────────────────────────────────────
    # The default is a list, so argparse does not run agents_arg on it (a given value equal to it is not "given").
    parser.add_argument("--agent-model", type=agents_arg, default=["oss_20b"], help="generate: comma-separated agents (e.g. oss_20b,glm), each run in turn; empty: every agent of runs.agent_models (default: oss_20b).")
    parser.add_argument("--agent-backend", type=str, default=None, choices=list(AGENT_BACKENDS), help="generate: where the agents run, as dra_inference --agent-backend: vllm (local vLLM server on the job's GPUs, token logprobs saved) or api (OpenRouter, the same requests, one GPU for the retriever); it names the runs (default: runs.agent_backend of the YAML).")
    # ── Shared ──────────────────────────────────────────────────────────────
    parser.add_argument("--limit", type=non_negative_int, default=None, help="data_relevance: process the next N prepared questions (0 = rewrite the files only); generate: run the next N queries not generated yet (N >= 1).")
    parser.add_argument("--quiet", action="store_true", help="generate: dra_inference --quiet, minimal logs (default: full logs, generate.quiet of the YAML).")
    return parser.parse_args(), parser


if __name__ == "__main__":
    main()

# python experiments/training/create_training_data.py --stage data_prepare --dataset infoseek_hard
# python experiments/training/create_training_data.py --stage data_prepare --dataset trqa_wiki12_val
# python experiments/training/create_training_data.py --stage data_prepare --dataset trqa_ecommerce_val
# python experiments/training/create_training_data.py --stage data_prepare --dataset frames
# python experiments/training/create_training_data.py --stage data_prepare --dataset webshaper
# python experiments/training/create_training_data.py --stage data_prepare --dataset openresearcher

# python experiments/training/create_training_data.py --stage data_relevance --dataset infoseek_hard --limit 500
# python experiments/training/create_training_data.py --stage data_relevance --dataset webshaper --limit 50
# python experiments/training/create_training_data.py --stage data_relevance --dataset frames --limit 100
# python experiments/training/create_training_data.py --stage data_relevance --dataset openresearcher --limit 500
# python experiments/training/create_training_data.py --stage data_relevance --dataset trqa_wiki12_val
# python experiments/training/create_training_data.py --stage data_relevance --dataset trqa_ecommerce_val

# python experiments/training/create_training_data.py --stage data_relevance --dataset frames --val-percent 5 --limit 0

# python experiments/training/create_training_data.py --stage generate --dataset infoseek_hard --subset train --quiet --limit 10
# python experiments/training/create_training_data.py --stage generate --dataset webshaper --subset train --quiet --limit 50
# python experiments/training/create_training_data.py --stage generate --dataset frames --subset train --quiet --limit 50
# python experiments/training/create_training_data.py --stage generate --dataset openresearcher --subset train --quiet --limit 50
# python experiments/training/create_training_data.py --stage generate --dataset trqa_wiki12_val --subset val --quiet --limit 50
