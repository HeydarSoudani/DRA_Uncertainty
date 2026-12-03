#!/bin/bash
#SBATCH --job-name=run_dra_inference_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=staging
#SBATCH --time=08:00:00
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
WORKERS=${WORKERS:-4}              # uq stage: queries at once per method (dra_inference --workers; threads, API calls only)
UQ_MODEL=${UQ_MODEL:-qwen3.6_27b}  # uq stage: qwen3.6_27b | qwen3.5_9b (OpenRouter); qwen3.5_4b and the trained belief models run on local vLLM: scripts/run_dra_inference.sh. Each run has its own folder uq/{method}/{model}/, the others are kept
LIMIT=${LIMIT:-199}                # uq stage only: trajectories left without a file per method (not a total); empty = all

COMMON=(--dataset "$DATASET" ${SUBSET:+--subset "$SUBSET"} --retriever "$RETRIEVER"
        --policy-model "$POLICY_MODEL" --quiet)

# A uq model served on local vLLM (qwen3.5_4b, the trained belief models
# {student}_sft / _rl / _rl_own_init: a vllm/ id in utils.models.BELIEF_MODEL_TO_LLM)
# needs a GPU; so does tracer (its embedder), which stops on a CPU node in its
# own check.  The other baselines run on OpenRouter only, p_true included.
if [[ "$STAGE" == "uq" ]]; then
    UQ_LLM=$(python -c "from utils.models import BELIEF_MODEL_TO_LLM as m; print(m.get('$UQ_MODEL', ''))")
    if [[ "$UQ_LLM" == vllm/* ]]; then
        echo "[run_dra_inference_cpu] uq model $UQ_MODEL ($UQ_LLM) is served by local vLLM and needs a GPU: use scripts/run_dra_inference.sh" >&2
        exit 1
    fi
fi

case "$STAGE" in
    uq)
        python experiments/inference/dra_inference.py "${COMMON[@]}" \
            --stage uq --uq-method "$UQ_METHOD" --uq-model "$UQ_MODEL" --workers "$WORKERS" ${LIMIT:+--limit "$LIMIT"} ;;
    eval)
        python experiments/inference/dra_inference.py "${COMMON[@]}" --stage eval ;;
    *)
        echo "[run_dra_inference_cpu] STAGE must be uq or eval (got '$STAGE'); generate needs GPUs" >&2
        exit 1 ;;
esac
