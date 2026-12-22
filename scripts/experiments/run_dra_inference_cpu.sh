#!/bin/bash
#SBATCH --job-name=run_dra_inference_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=staging
#SBATCH --time=08:00:00
#SBATCH --mem=28GB
#SBATCH --output=script_logging/%x_%j.out

SCRIPT=$(realpath "$0")
[[ -f scripts/_activate.sh ]] || cd "$(dirname "$SCRIPT")/../.." || exit 1

DATASET=trqa_test                 # trqa_test | browsecomp_plus | neuclir | ragtime | infoseek_hard | frames | ...
SUBSET=wiki2                      # trqa_test: wiki1 | wiki2 | ecommerce; training: train | val; empty = default
RETRIEVER=qwen3_emb_4b
AGENT_MODEL=oss_20b               # oss_20b | oss_120b | glm | ...
AGENT_BACKEND=vllm                # vllm | api
STAGE=uq                          # uq | eval
UQ_METHOD=verbalized_confidence,belief_model
UQ_MODEL=qwen3.8_27b              # qwen3.8_27b | qwen3.6_27b | qwen3.5_9b
LIMIT=                            # trajectories per method; empty = all
BELIEF_SOURCE=silver              # gold | silver (belief_model on trqa_test and the training datasets)
WORKERS_FLAG=(${WORKERS:+--workers "$WORKERS"})  # empty = auto

case "$STAGE" in
    uq|eval) ;;
    *) echo "STAGE=$STAGE: uq or eval (generate: _gpu.sh)" >&2; exit 1 ;;
esac

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    mkdir -p script_logging
    exec sbatch "$SCRIPT" "$@"
fi

source scripts/_activate.sh
mkdir -p script_logging
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

COMMON=(--dataset "$DATASET" ${SUBSET:+--subset "$SUBSET"} --retriever "$RETRIEVER"
        --agent-model "$AGENT_MODEL" --agent-backend "$AGENT_BACKEND" --quiet)

if [[ "$STAGE" == uq ]]; then
    python experiments/inference/dra_inference.py "${COMMON[@]}" \
        --stage uq --uq-method "$UQ_METHOD" --uq-model "$UQ_MODEL" --uq-backend api --belief-source "$BELIEF_SOURCE" "${WORKERS_FLAG[@]}" ${LIMIT:+--limit "$LIMIT"}
else
    python experiments/inference/dra_inference.py "${COMMON[@]}" --stage eval
fi
