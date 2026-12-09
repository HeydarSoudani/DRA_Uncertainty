#!/bin/bash
#SBATCH --job-name=run_dra_inference_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=staging
#SBATCH --time=08:00:00
#SBATCH --mem=28GB
#SBATCH --output=script_logging/%x_%j.out
# dra_inference on CPU: uq (every LLM on OpenRouter) and eval; generate and the GPU methods (tracer, saup, sampling):
# run_dra_inference_gpu.sh. Run it directly (it submits itself, job named after the run). Settings match the run.

DATASET=trqa_test                 # trqa_test | browsecomp_plus | neuclir | ragtime | infoseek_hard | frames | ...
SUBSET=wiki2                      # trqa_test: wiki1 | wiki2 | ecommerce; training: sft | rl | val; empty = default
RETRIEVER=qwen3_emb_4b
AGENT_MODEL=oss_20b               # oss_20b | oss_120b | glm | ...
AGENT_BACKEND=${AGENT_BACKEND:-vllm}  # vllm | api
STAGE=${STAGE:-uq}                # uq | eval
UQ_METHOD=${UQ_METHOD:-verbalized_confidence,belief_model}
UQ_MODEL=${UQ_MODEL:-qwen3.8_27b} # qwen3.8_27b | qwen3.6_27b | qwen3.5_9b
LIMIT=${LIMIT:-}                  # trajectories per method; empty = all
WORKERS_FLAG=(${WORKERS:+--workers "$WORKERS"})  # empty = auto

case "$STAGE" in
    uq|eval) ;;
    *) echo "STAGE=$STAGE: uq or eval (generate: _gpu.sh)" >&2; exit 1 ;;
esac

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    mkdir -p script_logging
    exec sbatch --job-name="dra_cpu_${STAGE}_${DATASET}${SUBSET:+_$SUBSET}_${AGENT_MODEL}" \
        --export="ALL,AGENT_BACKEND=$AGENT_BACKEND,STAGE=$STAGE" "$0" "$@"
fi

source scripts/_activate.sh
mkdir -p script_logging
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

COMMON=(--dataset "$DATASET" ${SUBSET:+--subset "$SUBSET"} --retriever "$RETRIEVER"
        --agent-model "$AGENT_MODEL" --agent-backend "$AGENT_BACKEND" --quiet)

if [[ "$STAGE" == uq ]]; then
    python experiments/inference/dra_inference.py "${COMMON[@]}" \
        --stage uq --uq-method "$UQ_METHOD" --uq-model "$UQ_MODEL" --uq-backend api "${WORKERS_FLAG[@]}" ${LIMIT:+--limit "$LIMIT"}
else
    python experiments/inference/dra_inference.py "${COMMON[@]}" --stage eval
fi
