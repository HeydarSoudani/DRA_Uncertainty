#!/bin/bash
#SBATCH --job-name=create_training_data_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=rome
#SBATCH --time=12:00:00
#SBATCH --mem=32GB
#SBATCH --output=script_logging/%x_%j.out

# Training data creation on CPU: data_prepare, and data_relevance with its fact LLM on OpenRouter (backend api).
# generate and the vllm runs: run_create_training_data_gpu.sh. Run it directly (not through sbatch), from any
# folder: it submits itself with CPUS CPUs (2 GB each, rome), job named after the run, and runs from the repo root.
# Each stage gets only the settings it takes (STAGE_FLAGS of create_training_data.py). The OpenRouter workers
# (the fact LLM's and the judge's, the data section of the YAML) wait on the network: no link to CPUS.

SCRIPT=$(realpath "$0")
[[ -f scripts/_activate.sh ]] || cd "$(dirname "$SCRIPT")/../.." || exit 1

DATASET=infoseek_hard             # infoseek_hard | frames | webshaper | openresearcher | trqa_wiki12_val | trqa_ecommerce_val
STAGE=data_prepare                # data_prepare | data_relevance
LIMIT=                            # empty = all; data_relevance: next N prepared questions
JUDGE_MODEL=openrouter/openai/gpt-4o-mini  # data_relevance
FACT_MODEL=qwen3.8_27b            # data_relevance
FACT_BACKEND=api                  # data_relevance
CPUS=16                           # CPUs of the job (memory: 2 GB per CPU)

case "$STAGE" in                  # flags per stage (STAGE_FLAGS of create_training_data.py)
    data_prepare)   FLAGS="dataset" ;;
    data_relevance) FLAGS="dataset limit judge_model fact_model fact_backend" ;;
    *) echo "STAGE=$STAGE: data_prepare or data_relevance (generate: _gpu.sh)" >&2; exit 1 ;;
esac

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    [[ "$CPUS" =~ ^[1-9][0-9]*$ ]] || { echo "CPUS=$CPUS: a positive number" >&2; exit 1; }
    case "$STAGE" in
        data_relevance) [[ "$FACT_BACKEND" == api ]] || { echo "FACT_BACKEND=$FACT_BACKEND: api on CPU (vllm: _gpu.sh)" >&2; exit 1; } ;;
    esac
    JOB="data_cpu_${STAGE}_${DATASET}"
    mkdir -p script_logging
    exec sbatch --cpus-per-task="$CPUS" --mem="$(( 2 * CPUS ))GB" --job-name="$JOB" "$SCRIPT" "$@"
fi
if [[ "${SLURM_JOB_NAME:-}" == create_training_data_cpu ]]; then
    echo "run it directly (bash $0), not through sbatch: it asks SLURM for CPUS CPUs" >&2; exit 1
fi

source scripts/_activate.sh
mkdir -p script_logging
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}

ARGS=(--stage "$STAGE")
for f in $FLAGS; do
    v=${f^^}
    [[ -n "${!v}" ]] || continue
    ARGS+=("--${f//_/-}" "${!v}")
done

python experiments/training/create_training_data.py "${ARGS[@]}"
