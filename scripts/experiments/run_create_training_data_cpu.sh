#!/bin/bash
#SBATCH --job-name=create_training_data_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=staging
#SBATCH --time=12:00:00
#SBATCH --mem=32GB
#SBATCH --output=script_logging/%x_%j.out


SCRIPT=$(realpath "$0")
[[ -f scripts/_activate.sh ]] || cd "$(dirname "$SCRIPT")/../.." || exit 1

DATASET=infoseek_hard             # infoseek_hard | frames | webshaper | openresearcher | trqa_wiki12_val | trqa_ecommerce_val
STAGE=data_prepare                # data_prepare | data_relevance
LIMIT=                            # empty = all; data_relevance: next N prepared questions
VAL_PERCENT=                      # data_relevance: percent of the queries in val; empty = the YAML (other shares than the dataset was split with: set it, moves queries)
JUDGE_MODEL=openrouter/openai/gpt-4o-mini  # data_relevance
FACT_MODEL=qwen3.8_27b            # data_relevance
FACT_BACKEND=api                  # data_relevance

case "$STAGE" in                  # flags per stage (STAGE_FLAGS of create_training_data.py)
    data_prepare)   FLAGS="dataset" ;;
    data_relevance) FLAGS="dataset limit val_percent judge_model fact_model fact_backend" ;;
    *) echo "STAGE=$STAGE: data_prepare or data_relevance (generate: _gpu.sh)" >&2; exit 1 ;;
esac

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    case "$STAGE" in
        data_relevance) [[ "$FACT_BACKEND" == api ]] || { echo "FACT_BACKEND=$FACT_BACKEND: api on CPU (vllm: _gpu.sh)" >&2; exit 1; } ;;
    esac
    mkdir -p script_logging
    exec sbatch "$SCRIPT" "$@"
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
