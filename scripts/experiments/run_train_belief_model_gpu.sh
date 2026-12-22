#!/bin/bash
#SBATCH --job-name=train_belief_model
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=16
#SBATCH --partition=gpu_a100
#SBATCH --time=7:00:00
#SBATCH --mem=240GB
#SBATCH --output=script_logging/%x_%j.out


SCRIPT=$(realpath "$0")
[[ -f scripts/_activate.sh ]] || cd "$(dirname "$SCRIPT")/../.." || exit 1

DATASET=openresearcher            # infoseek_hard | frames | webshaper | openresearcher | trqa_wiki12_val | trqa_ecommerce_val; samples_prepare: a comma list (pooled), empty = runs.training_datasets
SUBSET=train                      # train | val, or a comma list run in order; samples_prepare: empty = both
AGENT_MODEL=oss_20b               # oss_20b | glm | oss_120b, or a comma list (samples_prepare: pooled); empty = every agent of the YAML
STAGE=teacher                     # teacher | samples_prepare | sft | rl
LIMIT=                            # empty = all; teacher: the next N queries not done yet (train: how many more queries get SFT samples)
BELIEF_TEACHER=qwen3.8_27b        # teacher, samples_prepare, sft, rl
BELIEF_STUDENT=qwen3.5_4b         # sft, rl
LR=1e-4                           # sft: learning rate of the run
SEED=0                            # sft: seed of the run
EPOCHS=5                          # sft: epochs of the run (fewer with PATIENCE; the best validation epoch is merged); q5/q20 tests (2026-12-17): best epoch 1, epoch 2 overfits
FRACTION=1.0                      # sft: share of the queries the run uses, in (0, 1]; below 1: a shorter run to try settings, named ..._q{percent}
PATIENCE=                         # sft: empty = no early stopping (every epoch trains); N = stop after N epochs without a better sft.select_metric, named ..._p{N}
INIT_MODEL=                       # rl: empty = the base BELIEF_STUDENT; or a finished sft run of it (run or served name, e.g. lr0.0001_s0_ep5; lr0.0001_s0_ep5_p1: early stopping with patience 1, best epoch 1)

case "$STAGE" in                  # flags per stage (STAGE_FLAGS of train_belief_model.py)
    teacher)  FLAGS="dataset subset agent_model belief_teacher limit quiet" ;;
    samples_prepare) FLAGS="dataset subset agent_model belief_teacher" ;;
    sft)      FLAGS="belief_teacher belief_student lr seed epochs fraction patience" ;;
    rl)       FLAGS="belief_teacher belief_student init_model" ;;
    *) echo "STAGE=$STAGE: teacher, samples_prepare, sft or rl (the training data: run_create_training_data_gpu.sh)" >&2; exit 1 ;;
esac

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    # checks only: the #SBATCH --gpus line must fit the run
    GPUS=$(sed -n 's/^#SBATCH --gpus=\([0-9][0-9]*\).*/\1/p' "$SCRIPT"); GPUS=${GPUS:-0}
    PARTITION=$(sed -n 's/^#SBATCH --partition=\([a-z0-9_,]*\).*/\1/p' "$SCRIPT")
    MIN=1
    # the 27B teacher's context does not fit one 40 GB A100
    [[ "$PARTITION" == *a100* && "$STAGE" == teacher && "$BELIEF_TEACHER" == *27b ]] && MIN=2
    if (( GPUS < MIN )); then
        echo "#SBATCH --gpus=$GPUS --partition=$PARTITION: STAGE=$STAGE BELIEF_TEACHER=$BELIEF_TEACHER needs --gpus >= $MIN" >&2; exit 1
    fi
    mkdir -p script_logging
    exec sbatch "$SCRIPT" "$@"
fi

source scripts/_activate.sh
mkdir -p script_logging
if [[ -z "${SLURM_GPUS_ON_NODE:-}" || "${SLURM_GPUS_ON_NODE}" == 0 ]]; then
    export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}    # no GPU (rome): the job's CPUs; GPU jobs: vLLM sets its own
fi

QUIET=1
ARGS=(--stage "$STAGE")
for f in $FLAGS; do
    v=${f^^}
    [[ -n "${!v}" || $f == agent_model ]] || continue    # an empty AGENT_MODEL is passed: every agent of the YAML
    if [[ $f == quiet ]]; then ARGS+=(--quiet); else ARGS+=("--${f//_/-}" "${!v}"); fi
done

python experiments/training/train_belief_model.py "${ARGS[@]}"    # sft: one run on one GPU; rl: one rank per GPU
