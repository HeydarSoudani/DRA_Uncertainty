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
AGENT_MODEL=oss_20b               # glm | oss_20b | oss_120b | tongyi | react | cpm_report | ...
AGENT_BACKEND=${AGENT_BACKEND:-vllm}  # vllm | api: the backend the generate run used (its folder {agent}_{backend}_{model}); the runs before 2026-12-04 are api
STAGE=${STAGE:-uq}                 # uq | eval
UQ_METHOD=${UQ_METHOD:-verbalized_confidence,belief_model}  # uq stage: methods, comma-separated (src/uncertainty_quantification UQ_METHODS)
WORKERS_FLAG=(${WORKERS:+--workers "$WORKERS"})  # uq stage: queries at once per method are automatic (16 on OpenRouter); WORKERS=N overrides
UQ_MODEL=${UQ_MODEL:-qwen3.8_27b}  # uq stage: qwen3.8_27b | qwen3.6_27b | qwen3.5_9b on OpenRouter (uq_backend api); methods on local vLLM (belief_model, crg; qwen3.5_4b and the trained belief models): scripts/run_dra_inference.sh. Each run has its own folder uq/{method}/{model}_api/, the others are kept
LIMIT=${LIMIT:-199}                # uq stage only: trajectories left without a file per method (not a total); empty = all

COMMON=(--dataset "$DATASET" ${SUBSET:+--subset "$SUBSET"} --retriever "$RETRIEVER"
        --agent-model "$AGENT_MODEL" --agent-backend "$AGENT_BACKEND" --quiet)

# Every method's uq model runs on OpenRouter here (the uq_backend override api: belief_model and crg too,
# for short runs); a model without an OpenRouter route (qwen3.5_4b, the trained belief models) stops in
# dra_inference.  saup runs its distance model on the CPU.  tracer and tracer_text (their embedder) and the
# sampling methods (the run's retriever) need a GPU and stop on a CPU node: scripts/run_dra_inference.sh.

case "$STAGE" in
    uq)
        python experiments/inference/dra_inference.py "${COMMON[@]}" \
            --stage uq --uq-method "$UQ_METHOD" --uq-model "$UQ_MODEL" --uq-backend api "${WORKERS_FLAG[@]}" ${LIMIT:+--limit "$LIMIT"} ;;
    eval)
        python experiments/inference/dra_inference.py "${COMMON[@]}" --stage eval ;;
    *)
        echo "[run_dra_inference_cpu] STAGE must be uq or eval (got '$STAGE'); generate needs GPUs" >&2
        exit 1 ;;
esac
