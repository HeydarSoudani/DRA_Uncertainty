#!/bin/bash
#SBATCH --job-name=train_belief_model_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=rome
#SBATCH --time=12:00:00
#SBATCH --mem=32GB
#SBATCH --output=script_logging/%x_%j.out

# Belief model training on CPU: teacher on OpenRouter (TEACHER_BACKEND=api), samples_prepare (no LLM once every belief is banked).
# sft, rl and the vllm runs: run_train_belief_model_gpu.sh; the training data: run_create_training_data_*.sh. Run it directly
# (not through sbatch), from any folder: it submits itself with CPUS CPUs (2 GB each, rome), job named after the run,
# and runs from the repo root. Settings match the run. samples_prepare only when every belief is banked or the teacher's
# backend is api. Each stage gets only the settings it takes (STAGE_FLAGS of train_belief_model.py). The OpenRouter
# workers (samples_prepare.workers, uq_stage.workers of the YAML) wait on the network: no link to CPUS.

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
CPUS=16                           # CPUs of the job (memory: 2 GB per CPU)

case "$STAGE" in                  # flags per stage (STAGE_FLAGS of train_belief_model.py)
    teacher)  FLAGS="dataset subset retriever agent_model agent_backend belief_teacher teacher_backend limit quiet" ;;
    samples_prepare) FLAGS="dataset subset retriever agent_model agent_backend belief_teacher teacher_backend" ;;
    *) echo "STAGE=$STAGE: teacher or samples_prepare (sft, rl: _gpu.sh; the training data: run_create_training_data_*.sh)" >&2; exit 1 ;;
esac

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    [[ "$CPUS" =~ ^[1-9][0-9]*$ ]] || { echo "CPUS=$CPUS: a positive number" >&2; exit 1; }
    case "$STAGE" in
        teacher)  [[ "$TEACHER_BACKEND" == api ]] || { echo "TEACHER_BACKEND=$TEACHER_BACKEND: api on CPU (vllm: _gpu.sh)" >&2; exit 1; } ;;
    esac
    case "$STAGE" in samples_prepare) JOB="train_cpu_samples_prepare_${BELIEF_TEACHER}_${TEACHER_BACKEND}${SUBSET:+_${SUBSET//,/-}}${AGENT_MODEL:+_${AGENT_MODEL//,/-}}" ;;
                     *)      JOB="train_cpu_${STAGE}_${DATASET}${SUBSET:+_${SUBSET//,/-}}${AGENT_MODEL:+_${AGENT_MODEL//,/-}}" ;;
    esac
    mkdir -p script_logging
    exec sbatch --cpus-per-task="$CPUS" --mem="$(( 2 * CPUS ))GB" --job-name="$JOB" "$SCRIPT" "$@"
fi
if [[ "${SLURM_JOB_NAME:-}" == train_belief_model_cpu ]]; then
    echo "run it directly (bash $0), not through sbatch: it asks SLURM for CPUS CPUs" >&2; exit 1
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
