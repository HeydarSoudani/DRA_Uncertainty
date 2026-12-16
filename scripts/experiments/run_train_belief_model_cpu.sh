#!/bin/bash
#SBATCH --job-name=train_belief_model_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=rome
#SBATCH --time=12:00:00
#SBATCH --mem=32GB
#SBATCH --output=script_logging/%x_%j.out

# Belief model training on CPU: data_prepare, and the stages whose LLM runs on OpenRouter (data_relevance, teacher,
# filter, evaluate: backends api). generate, sft, rl and the vllm runs: run_train_belief_model_gpu.sh. Run it directly
# (not through sbatch), from any folder: it submits itself with CPUS CPUs (2 GB each, rome), job named after the run,
# and runs from the repo root. Settings match the run. filter only when every belief is banked or the teacher's
# backend is api. Each stage gets only the settings it takes (STAGE_FLAGS of train_belief_model.py). The OpenRouter
# workers (filter.workers, uq_stage.workers of the YAML, the judge's) wait on the network: no link to CPUS.

SCRIPT=$(realpath "$0")
[[ -f scripts/_activate.sh ]] || cd "$(dirname "$SCRIPT")/../.." || exit 1

DATASET=infoseek_hard             # infoseek_hard | frames | webshaper | openresearcher | trqa_wiki12_val | trqa_ecommerce_val; filter: a comma list (pooled), empty = shared.training_datasets; evaluate: any dra_inference dataset
SUBSET=sft                        # sft | val, or a comma list run in order; filter: sft | rl | val, a comma list, empty = all; evaluate on a training dataset: empty = val
RETRIEVER=qwen3_emb_4b
AGENT_MODEL=oss_20b               # oss_20b | glm | oss_120b, or a comma list (filter: pooled); empty = every agent of the YAML
AGENT_BACKEND=vllm                # vllm | api: where the agents ran (names the runs read)
STAGE=data_prepare                # data_prepare | data_relevance | teacher | filter | evaluate
LIMIT=                            # empty = all; data_relevance: next N prepared questions; teacher, evaluate: N queries
BELIEF_TEACHER=qwen3.8_27b        # teacher, filter
TEACHER_BACKEND=api               # teacher, filter: api (filter on vllm reads the runs of a vllm teacher)
BELIEF_MODEL=qwen3.8_27b          # evaluate: a model with an api route
EVAL_BACKEND=api                  # evaluate
JUDGE_MODEL=openrouter/openai/gpt-4o-mini  # data_relevance
FACT_MODEL=qwen3.8_27b            # data_relevance
FACT_BACKEND=api                  # data_relevance
CPUS=16                           # CPUs of the job (memory: 2 GB per CPU)

case "$STAGE" in                  # flags per stage (STAGE_FLAGS of train_belief_model.py)
    data_prepare)   FLAGS="dataset" ;;
    data_relevance) FLAGS="dataset limit judge_model fact_model fact_backend" ;;
    teacher)  FLAGS="dataset subset retriever agent_model agent_backend belief_teacher teacher_backend limit quiet" ;;
    filter)   FLAGS="dataset subset retriever agent_model agent_backend belief_teacher teacher_backend" ;;
    evaluate) FLAGS="dataset subset retriever agent_model agent_backend belief_model eval_backend limit quiet" ;;
    *) echo "STAGE=$STAGE: data_prepare, data_relevance, teacher, filter or evaluate (generate, sft, rl: _gpu.sh)" >&2; exit 1 ;;
esac

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    [[ "$CPUS" =~ ^[1-9][0-9]*$ ]] || { echo "CPUS=$CPUS: a positive number" >&2; exit 1; }
    case "$STAGE" in
        data_relevance) [[ "$FACT_BACKEND" == api ]] || { echo "FACT_BACKEND=$FACT_BACKEND: api on CPU (vllm: _gpu.sh)" >&2; exit 1; } ;;
        teacher)  [[ "$TEACHER_BACKEND" == api ]] || { echo "TEACHER_BACKEND=$TEACHER_BACKEND: api on CPU (vllm: _gpu.sh)" >&2; exit 1; } ;;
        evaluate) [[ "$EVAL_BACKEND" == api ]] || { echo "EVAL_BACKEND=$EVAL_BACKEND: api on CPU (vllm: _gpu.sh)" >&2; exit 1; } ;;
    esac
    case "$STAGE" in data_prepare|data_relevance) JOB="train_cpu_${STAGE}_${DATASET}" ;;
                     filter) JOB="train_cpu_filter_${BELIEF_TEACHER}_${TEACHER_BACKEND}${SUBSET:+_${SUBSET//,/-}}${AGENT_MODEL:+_${AGENT_MODEL//,/-}}" ;;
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
