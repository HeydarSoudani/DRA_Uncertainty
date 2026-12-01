#!/bin/bash
#SBATCH --job-name=run_dra_inference_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=staging
#SBATCH --time=04:00:00
#SBATCH --mem=28GB
#SBATCH --output=script_logging/%x_%j.out

# CPU-only stages of dra_inference: uq (the uncertainty methods over the saved
# trajectories, API calls only) and eval. The generate stage needs GPUs: use scripts/run_dra_inference.sh for it.
# Memory = CPUS x 7 GB (Snellius bills more memory as extra CPUs).

# Loads modules, venv and project env vars; run from the repo root (paths are relative).
source scripts/_activate.sh
mkdir -p script_logging

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

# Must match the generate run whose trajectories are replayed.
DATASET=trqa_test                # trqa_test | neuclir | browsecomp_plus | ragtime | infoseek_hard | frames | webshaper | trqa_wiki12_val | trqa_ecommerce_val
SUBSET=wiki2                       # empty = the dataset's default (layout.DATASET_SPECS); trqa_test: wiki1|wiki2|ecommerce; training datasets: sft|rl|val|all; neuclir: news|technical; browsecomp_plus: test
RETRIEVER=qwen3_emb_4b
POLICY_MODEL=oss_20b               # glm | oss_20b | oss_120b | tongyi | react | cpm_report | ...
STAGE=${STAGE:-uq}                 # uq | eval
UQ_METHOD=${UQ_METHOD:-verbalized_confidence,belief_model}  # uq stage: methods, comma-separated (src/uncertainty_quantification UQ_METHODS)
UQ_WORKERS=${UQ_WORKERS:-4}        # uq stage: queries at once per method (threads, API calls only)
UQ_MODEL=${UQ_MODEL:-qwen3.6_27b}  # uq stage: qwen3.6_27b | qwen3.5_9b (OpenRouter); qwen3.5_4b runs on local vLLM: scripts/run_dra_inference.sh. Each run has its own folder uq/{method}/{model}/, the others are kept
LIMIT=${LIMIT:-100}                # uq stage only: trajectories left without a file per method; empty = all

COMMON=(--dataset "$DATASET" ${SUBSET:+--subset "$SUBSET"} --retriever "$RETRIEVER"
        --policy-model "$POLICY_MODEL" --quiet)

if [[ "$STAGE" == "uq" && "$UQ_MODEL" == "qwen3.5_4b" ]]; then
    echo "[run_dra_inference_cpu] uq model qwen3.5_4b is served by vLLM and needs a GPU: use scripts/run_dra_inference.sh" >&2
    exit 1
fi

case "$STAGE" in
    uq)
        python experiments/inference/dra_inference.py "${COMMON[@]}" \
            --stage uq --uq-method "$UQ_METHOD" --uq-model "$UQ_MODEL" --uq-workers "$UQ_WORKERS" ${LIMIT:+--limit "$LIMIT"} ;;
    eval)
        python experiments/inference/dra_inference.py "${COMMON[@]}" --stage eval ;;
    *)
        echo "[run_dra_inference_cpu] STAGE must be uq or eval (got '$STAGE'); generate needs GPUs" >&2
        exit 1 ;;
esac
