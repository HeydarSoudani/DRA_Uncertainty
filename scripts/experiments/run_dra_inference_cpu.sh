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
# run_dra_inference_gpu.sh. Run it directly (not through sbatch), from any folder: it submits itself with CPUS CPUs
# (7 GB each, staging), job named after the run, and runs from the repo root. Settings match the run. The OpenRouter
# workers (WORKERS, auto 16) wait on the network: no link to CPUS.

SCRIPT=$(realpath "$0")
[[ -f scripts/_activate.sh ]] || cd "$(dirname "$SCRIPT")/../.." || exit 1

DATASET=trqa_test                 # trqa_test | browsecomp_plus | neuclir | ragtime | infoseek_hard | frames | ...
SUBSET=wiki2                      # trqa_test: wiki1 | wiki2 | ecommerce; training: sft | rl | val; empty = default
RETRIEVER=qwen3_emb_4b
AGENT_MODEL=oss_20b               # oss_20b | oss_120b | glm | ...
AGENT_BACKEND=vllm                # vllm | api
STAGE=uq                          # uq | eval
UQ_METHOD=verbalized_confidence,belief_model
UQ_MODEL=qwen3.8_27b              # qwen3.8_27b | qwen3.6_27b | qwen3.5_9b
LIMIT=                            # trajectories per method; empty = all
BELIEF_SOURCE=silver              # gold | silver (belief_model on trqa_test and the training datasets)
CPUS=4                            # CPUs of the job (memory: 7 GB per CPU)
WORKERS_FLAG=(${WORKERS:+--workers "$WORKERS"})  # empty = auto

case "$STAGE" in
    uq|eval) ;;
    *) echo "STAGE=$STAGE: uq or eval (generate: _gpu.sh)" >&2; exit 1 ;;
esac

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    [[ "$CPUS" =~ ^[1-9][0-9]*$ ]] || { echo "CPUS=$CPUS: a positive number" >&2; exit 1; }
    mkdir -p script_logging
    exec sbatch --cpus-per-task="$CPUS" --mem="$(( 7 * CPUS ))GB" \
        --job-name="dra_cpu_${STAGE}_${DATASET}${SUBSET:+_$SUBSET}_${AGENT_MODEL}" "$SCRIPT" "$@"
fi
if [[ "${SLURM_JOB_NAME:-}" == run_dra_inference_cpu ]]; then
    echo "run it directly (bash $0), not through sbatch: it asks SLURM for CPUS CPUs" >&2; exit 1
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
