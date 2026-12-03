#!/bin/bash
#SBATCH --job-name=run_dra_inference
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=64
#SBATCH --partition=gpu_h100
#SBATCH --time=04:00:00
#SBATCH --mem=640GB
#SBATCH --output=script_logging/%x_%j.out

# Generate-stage time (N = queries, 3 workers, A100; per-query rates scaled 4/3 from 4-worker runs;
# with WORKERS=4 multiply the per-query rate by 3/4):
#   | agent   | dataset         | total time        | measured on (4 workers) |
#   |---------|-----------------|-------------------|-------------------------|
#   | oss_20b | browsecomp_plus | N x 1.4 + 3 min   | 50 queries, 71 min (3w) |
#   | glm     | browsecomp_plus | N x 3.2 + 3 min   | 29 queries, 95 min (3w) |
#   | oss_20b | trqa_test wiki2 | N x 1.0 + 3 min   | 50 queries, 51 min (3w) |
#   | glm     | trqa_test wiki2 | N x 0.2 + 3 min   | 1 query, 1.1 min        |
#   | glm     | trqa_test wiki1 | N x 3.3 + 3 min   | 27 queries, 90 min (3w) |
#   | oss_20b | trqa_test wiki1 | N x 1.0 + 3 min   | 50 queries, 52 min (3w) |

# Loads modules, venv and project env vars; run from the repo root (paths are relative).
source scripts/_activate.sh
mkdir -p script_logging

# 4 worker processes share the job's 64 cores (H100 node: 16 cores per GPU).  Without this each process lets
# FAISS/OpenMP spawn one thread per core, so the flat-index scans oversubscribe the job 4x.
export OMP_NUM_THREADS=16

# DATASET + RETRIEVER must match the built index (see scripts/run_index_builder.sh).
DATASET=trqa_test                  # trqa_test | neuclir | browsecomp_plus | ragtime | infoseek_hard | frames | webshaper | trqa_wiki12_val | trqa_ecommerce_val
SUBSET=wiki2                       # empty = the dataset's default (layout.DATASET_SPECS); trqa_test: wiki1|wiki2|ecommerce; training datasets: sft|rl|val|all; neuclir: news|technical; browsecomp_plus: test
RETRIEVER=qwen3_emb_4b
POLICY_MODEL=oss_20b               # glm | oss_20b | oss_120b | tongyi | react | cpm_report | ...
STAGE=${STAGE:-all}                # generate | uq | eval | all (= generate, then uq)
LIMIT=${LIMIT:-200}                 # generate stage only: new queries to generate (200 of 1258 done -> 400)
WORKERS=${WORKERS:-4}              # generate stage: one query-level worker per GPU
# Uncertainty methods of the uq stage (comma-separated; each run has its own folder uq/{method}[/{model}]/,
# the others are kept) and the LLM of those that call one:
#   qwen3.5_4b   Qwen/Qwen3.5-4B, local vLLM: the method starts its server on GPU 0 (port 7010)
#                and stops it after; a uq-only job needs 1 GPU
#   qwen3.5_9b   OpenRouter (or scripts/run_dra_inference_cpu.sh)
#   qwen3.6_27b  OpenRouter (or scripts/run_dra_inference_cpu.sh)
UQ_METHOD=${UQ_METHOD:-verbalized_confidence}
UQ_MODEL=${UQ_MODEL:-qwen3.6_27b}
if [[ "$UQ_MODEL" == "qwen3.5_4b" ]]; then
    UQ_WORKERS=${UQ_WORKERS:-64}  # uq stage: queries at once (its --workers); the local server batches them
else
    UQ_WORKERS=${UQ_WORKERS:-16}  # uq stage: queries at once (its --workers; threads, API calls)
fi

COMMON=(--dataset "$DATASET" ${SUBSET:+--subset "$SUBSET"} --retriever "$RETRIEVER"
        --policy-model "$POLICY_MODEL" --quiet)

if [[ "$STAGE" == "generate" || "$STAGE" == "all" ]]; then
    python experiments/inference/dra_inference.py "${COMMON[@]}" \
        --stage generate --limit "$LIMIT" --workers "$WORKERS"
fi
if [[ "$STAGE" == "uq" || "$STAGE" == "all" ]]; then
    python experiments/inference/dra_inference.py "${COMMON[@]}" \
        --stage uq --uq-method "$UQ_METHOD" --uq-model "$UQ_MODEL" --workers "$UQ_WORKERS"
fi
if [[ "$STAGE" == "eval" ]]; then
    python experiments/inference/dra_inference.py "${COMMON[@]}" --stage eval
fi

