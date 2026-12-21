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
# sbatch), from any folder: it asks SLURM for what the stage needs and runs in that job, named after the run, from the
# repo root. GPUs: teacher and rl with a local belief model (shared.belief_backend vllm) need 2 or more (the belief
# model's server on its own GPU, the agent / the student's engine and trainer on another); BELIEF_MODEL=none (the
# control) needs one; sft: always one GPU, one run per job; samples_prepare: CPU work, one GPU asked for.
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
GPUS=2                            # H100s of teacher and rl (sft and samples_prepare: 1)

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
    [[ "$GPUS" =~ ^[1-9][0-9]*$ ]] || { echo "GPUS=$GPUS: a positive number" >&2; exit 1; }
    case "$STAGE" in
        sft|samples_prepare) N=1 ;;
        *)                   N=$GPUS ;;    # teacher, rl
    esac
    if [[ $STAGE == teacher || $STAGE == rl ]] && [[ $BELIEF_MODEL != none && $N -lt 2 ]]; then
        echo "STAGE=$STAGE with a local belief model needs GPUS >= 2 (BELIEF_MODEL=none: 1)" >&2; exit 1
    fi
    case "$STAGE" in sft) TIME=12:00:00 ;; rl) TIME=48:00:00 ;; samples_prepare) TIME=01:00:00 ;; *) TIME=12:00:00 ;; esac
    case "$STAGE" in sft)            JOB="train_dra_sft_${BELIEF_MODEL}_$(printf 'lr%g_s%s_ep%s' "$LR" "$SEED" "$EPOCHS")$(awk -v f="$FRACTION" 'BEGIN { if (f < 1) printf "_q%g", 100 * f }')${PATIENCE:+_p${PATIENCE}}" ;;
                     rl)             JOB="train_dra_rl_${INIT_MODEL}" ;;
                     samples_prepare) JOB="train_dra_samples_prepare_${BELIEF_MODEL}${SUBSET:+_${SUBSET//,/-}}" ;;
                     *)              JOB="train_dra_teacher_${DATASET}_${BELIEF_MODEL}${SUBSET:+_${SUBSET//,/-}}" ;;
    esac
    mkdir -p script_logging
    exec sbatch --gpus="$N" --cpus-per-task=$(( 16 * N )) --mem="$(( 160 * N ))GB" --time="$TIME" --job-name="$JOB" "$SCRIPT" "$@"
fi
if [[ "${SLURM_JOB_NAME:-}" == train_dra_model ]]; then
    echo "run it directly (bash $0), not through sbatch: it asks SLURM for the GPUs of the stage" >&2; exit 1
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
