#!/bin/bash
#SBATCH --job-name=train_belief_model_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=staging
#SBATCH --time=12:00:00
#SBATCH --mem=32GB
#SBATCH --output=script_logging/%x_%j.out

SCRIPT=$(realpath "$0")
[[ -f scripts/_activate.sh ]] || cd "$(dirname "$SCRIPT")/../.." || exit 1

DATASET=infoseek_hard             # infoseek_hard | frames | webshaper | openresearcher | trqa_wiki12_val | trqa_ecommerce_val; samples_prepare: a comma list (pooled), empty = runs.training_datasets
SUBSET=train,val                  # train | val, or a comma list run in order; samples_prepare: empty = both
RETRIEVER=qwen3_emb_4b
AGENT_MODEL=oss_20b               # oss_20b | glm | oss_120b, or a comma list (samples_prepare: pooled); empty = every agent of the YAML
AGENT_BACKEND=vllm                # vllm | api: where the agents ran (names the runs read)
STAGE=samples_prepare             # teacher | samples_prepare
LIMIT=                            # empty = all; teacher: the next N queries not done yet
BELIEF_TEACHER=qwen3.8_27b        # teacher, samples_prepare
TEACHER_BACKEND=vllm              # whose teacher runs: samples_prepare reads the runs of this backend (vllm: the GPU teacher's, every belief banked); teacher on CPU: api

case "$STAGE" in                  # flags per stage (STAGE_FLAGS of train_belief_model.py)
    teacher)  FLAGS="dataset subset retriever agent_model agent_backend belief_teacher teacher_backend limit quiet" ;;
    samples_prepare) FLAGS="dataset subset retriever agent_model agent_backend belief_teacher teacher_backend" ;;
    *) echo "STAGE=$STAGE: teacher or samples_prepare (sft, rl: _gpu.sh; the training data: run_create_training_data_*.sh)" >&2; exit 1 ;;
esac

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    case "$STAGE" in
        teacher)  [[ "$TEACHER_BACKEND" == api ]] || { echo "TEACHER_BACKEND=$TEACHER_BACKEND: api on CPU (vllm: _gpu.sh)" >&2; exit 1; } ;;
    esac
    mkdir -p script_logging
    exec sbatch "$SCRIPT" "$@"
fi

source scripts/_activate.sh
mkdir -p script_logging
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}

QUIET=1
ARGS=(--stage "$STAGE")
for f in $FLAGS; do
    v=${f^^}
    [[ -n "${!v}" || $f == agent_model ]] || continue    # an empty AGENT_MODEL is passed: every agent of the YAML
    if [[ $f == quiet ]]; then ARGS+=(--quiet); else ARGS+=("--${f//_/-}" "${!v}"); fi
done

python experiments/training/train_belief_model.py "${ARGS[@]}"
