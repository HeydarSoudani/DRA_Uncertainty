#!/bin/bash
#SBATCH --job-name=train_dra_model
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=32
#SBATCH --partition=gpu_h100
#SBATCH --time=8:00:00
#SBATCH --mem=320GB
#SBATCH --output=script_logging/%x_%j.out

# Training of the uncertainty-aware agent (experiments/training/train_dra_model.py), one stage per run, on the
# training datasets of run_create_training_data_gpu.sh (their train / val split). Run it directly (not through
# sbatch), from any folder: it submits itself with the #SBATCH lines above (job name, time, GPUs, CPUs,
# memory, partition: set them there, nothing below changes them) and runs in that job, from the repo root.
# GPUs (scale CPUs and memory with them): teacher and rl with a local belief model (shared.belief_backend vllm) need 2
# or more (the belief model's server on its own GPU, the agent / the student's engine and trainer on another);
# BELIEF_MODEL=none (the control) needs one; sft: one GPU, one run per job; samples_prepare: CPU work, no GPU used.
# Inside a job (interactive node) it runs in place. Each stage gets only the settings it takes (STAGE_FLAGS of
# train_dra_model.py); the rest is experiments/configs/dra_training.yaml.

SCRIPT=$(realpath "$0")
[[ -f scripts/_activate.sh ]] || cd "$(dirname "$SCRIPT")/../.." || exit 1

DATASET=infoseek_hard             # teacher: infoseek_hard | frames | webshaper | openresearcher | trqa_wiki12_val | trqa_ecommerce_val; samples_prepare: a comma list (pooled), empty = runs.training_datasets
SUBSET=train,val                  # teacher: train | val, or a comma list run in order; samples_prepare: empty = both
STAGE=teacher                     # teacher | samples_prepare | sft | rl
LIMIT=                            # teacher: empty = all; the next N queries not done yet
BELIEF_MODEL=qwen3.8_27b          # teacher, samples_prepare, sft, rl: the frozen belief model (a --uq-model name), or none (the control without the block)
LR=1e-4                           # sft: learning rate of the run
SEED=0                            # sft: seed of the run
EPOCHS=3                          # sft: epochs of the run (fewer with PATIENCE; the epoch with the lowest validation loss is merged)
FRACTION=1.0                      # sft: share of the queries the run uses, in (0, 1]; below 1: a shorter run, named ..._q{percent}
PATIENCE=                         # sft: empty = no early stopping; N = stop after N epochs without a lower validation loss, named ..._p{N}
INIT_MODEL=                       # rl (required): a finished sft run of the student (run or served name, e.g. qwen3.8_27b_vllm_lr0.0001_s0_ep3)

case "$STAGE" in                  # flags per stage (STAGE_FLAGS of train_dra_model.py)
    teacher)  FLAGS="dataset subset belief_model limit quiet" ;;
    samples_prepare) FLAGS="dataset subset belief_model" ;;
    sft)      FLAGS="belief_model lr seed epochs fraction patience" ;;
    rl)       FLAGS="belief_model init_model" ;;
    *) echo "STAGE=$STAGE: teacher, samples_prepare, sft or rl (the training data: run_create_training_data_gpu.sh)" >&2; exit 1 ;;
esac
if [[ $STAGE == rl && -z "$INIT_MODEL" ]]; then
    echo "STAGE=rl needs INIT_MODEL: a finished sft run" >&2; exit 1
fi

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    # checks only: the #SBATCH --gpus line must fit the run
    GPUS=$(sed -n 's/^#SBATCH --gpus=\([0-9][0-9]*\).*/\1/p' "$SCRIPT"); GPUS=${GPUS:-0}
    case "$STAGE" in
        samples_prepare) MIN=0 ;;
        sft)             MIN=1 ;;
        *)               if [[ $BELIEF_MODEL == none ]]; then MIN=1; else MIN=2; fi ;;    # teacher, rl
    esac
    if (( GPUS < MIN )); then
        echo "#SBATCH --gpus=$GPUS: STAGE=$STAGE BELIEF_MODEL=$BELIEF_MODEL needs --gpus >= $MIN" >&2; exit 1
    fi
    mkdir -p script_logging
    exec sbatch "$SCRIPT" "$@"
fi

source scripts/_activate.sh
mkdir -p script_logging

QUIET=1
ARGS=(--stage "$STAGE")
for f in $FLAGS; do
    v=${f^^}
    [[ -n "${!v}" ]] || continue
    if [[ $f == quiet ]]; then ARGS+=(--quiet); else ARGS+=("--${f//_/-}" "${!v}"); fi
done

python experiments/training/train_dra_model.py "${ARGS[@]}"
