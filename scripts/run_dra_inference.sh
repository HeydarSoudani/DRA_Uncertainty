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

# Generate-stage time, measured before 2026-12-04 with 3 worker processes (one per GPU) on OpenRouter
# (N = queries, A100); the generate stage now runs many threads (auto), so these are upper bounds:
#   | agent   | dataset         | total time        | measured on (4 workers) |
#   |---------|-----------------|-------------------|-------------------------|
#   | oss_20b | browsecomp_plus | N x 1.4 + 3 min   | 50 queries, 71 min (3w) |
#   | glm     | browsecomp_plus | N x 3.2 + 3 min   | 29 queries, 95 min (3w) |
#   | oss_20b | trqa_test wiki2 | N x 1.0 + 3 min   | 50 queries, 51 min (3w) |
#   | glm     | trqa_test wiki2 | N x 0.2 + 3 min   | 1 query, 1.1 min        |
#   | glm     | trqa_test wiki1 | N x 3.3 + 3 min   | 27 queries, 90 min (3w) |
#   | oss_20b | trqa_test wiki1 | N x 1.0 + 3 min   | 50 queries, 52 min (3w) |

# Submit by running the script (not through sbatch): it asks SLURM for the resources of AGENT_BACKEND (generate),
# UQ_BACKEND and UQ_METHOD (uq), then runs itself in the job.  Inside a job (sbatch, or an interactive node) it runs
# in place on that job's resources.
#   AGENT_BACKEND=vllm scripts/run_dra_inference.sh          # GPUS (default 4) H100s: agent server + retriever
#   AGENT_BACKEND=vllm GPUS=1 scripts/run_dra_inference.sh   # oss_20b fits one; glm / oss_120b want 2 or more
#   AGENT_BACKEND=api scripts/run_dra_inference.sh           # 1 GPU (the retriever's), its 16 CPUs: the agent on OpenRouter
#   STAGE=uq UQ_BACKEND=vllm ... scripts/run_dra_inference.sh  # GPUS (default 4): the uq model's server, a copy per
#                                                           # GPU (+ for the sampling methods of a vllm run: the
#                                                           # agent's server and retriever on GPUs of their own: 2+)
#   STAGE=uq UQ_BACKEND=api ... scripts/run_dra_inference.sh   # no GPU (rome), or 1 GPU when UQ_METHOD has a
#                                                           # sampling method (retriever, a vllm run's agent),
#                                                           # tracer, tracer_text or saup (their own models)
#   STAGE=uq UQ_BACKEND=vllm UQ_VLLM_API_BASE=http://... ...  # the uq model on a server of your own: as UQ_BACKEND=api
#   STAGE=eval ... scripts/run_dra_inference.sh              # no GPU (rome partition)
#   STAGE=all: the larger of the generate and uq requests.
# The run decides the rest from the job it gets (pipeline.resources.plan_generate, plan_uq_gpus): the servers'
# copies, the retriever's GPU, the dense index on a GPU when it fits (else FAISS on the CPU: every CPU but 2 on an
# API job, half of them beside a vLLM server), the query threads.  oss_20b on TRQA / ragtime with 2+ GPUs: one GPU
# for the retriever and its index, the agent's copies on the others (FAISS on the CPU caps the searches).
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    BACKEND=${AGENT_BACKEND:-vllm}
    UQ_BE=${UQ_BACKEND:-api}
    for value in "$BACKEND" "$UQ_BE"; do
        case "$value" in api|vllm) ;; *) echo "AGENT_BACKEND / UQ_BACKEND=$value: vllm or api" >&2; exit 1 ;; esac
    done
    if [[ "$BACKEND" == api ]]; then GEN_N=1; else GEN_N=${GPUS:-4}; fi
    # The uq stage: its uq model's server (vllm, unless at $UQ_VLLM_API_BASE), else a GPU only for what a
    # method loads itself.
    if [[ "$UQ_BE" == vllm && -z "${UQ_VLLM_API_BASE:-}" ]]; then
        UQ_N=${GPUS:-4}
    elif [[ ",${UQ_METHOD:-verbalized_confidence}," =~ ,(self_consistency|reasoning_consistency|rrr_consistency|r2c|tracer|tracer_text|saup), ]]; then
        UQ_N=1
    else
        UQ_N=0
    fi
    case "${STAGE:-all}" in
        generate) N=$GEN_N ;;
        uq)       N=$UQ_N ;;
        all)      N=$(( GEN_N > UQ_N ? GEN_N : UQ_N )) ;;
        eval)     N=0 ;;
        *)        echo "STAGE=$STAGE: generate, uq, eval or all" >&2; exit 1 ;;
    esac
    EXPORT="ALL,AGENT_BACKEND=$BACKEND,UQ_BACKEND=$UQ_BE"
    if (( N == 0 )); then
        exec sbatch --partition=rome --gpus=0 --cpus-per-task=16 --mem=32GB --export="$EXPORT" "$0" "$@"
    fi
    # Per GPU of a gpu_h100 node: 16 CPUs, 180 GB (scripts/run_interactive_node.sh).
    exec sbatch --gpus="$N" --cpus-per-task=$(( 16 * N )) --mem="$(( 180 * N ))GB" --export="$EXPORT" "$0" "$@"
fi

# Loads modules, venv and project env vars; run from the repo root (paths are relative).
source scripts/_activate.sh
mkdir -p script_logging

# DATASET + RETRIEVER must match the built index (see scripts/run_index_builder.sh).
DATASET=trqa_test                  # trqa_test | neuclir | browsecomp_plus | ragtime | infoseek_hard | frames | webshaper | trqa_wiki12_val | trqa_ecommerce_val
SUBSET=wiki2                       # empty = the dataset's default (layout.DATASET_SPECS); trqa_test: wiki1|wiki2|ecommerce; training datasets: sft|rl|val|all; neuclir: news|technical; browsecomp_plus: test
RETRIEVER=qwen3_emb_4b
AGENT_MODEL=oss_20b               # glm | oss_20b | oss_120b | tongyi | react | cpm_report | ...
AGENT_BACKEND=${AGENT_BACKEND:-vllm}  # vllm | api: oss_20b / oss_120b / glm on the local vLLM server or OpenRouter (names the run folder: {agent}_{backend}_{model}; the runs before 2026-12-04 are api)
STAGE=${STAGE:-all}                # generate | uq | eval | all (= generate, then uq)
LIMIT=${LIMIT:-200}                 # generate stage only: new queries to generate (200 of 1258 done -> 400)
# Uncertainty methods of the uq stage (comma-separated; each run has its own folder uq/{method}[/{model}]/,
# the others are kept) and the LLM of those that call one:
#   qwen3.6_27b  vllm: Qwen/Qwen3.6-27B-FP8; api: OpenRouter (fp8 hosts)
#   qwen3.5_9b   vllm: Qwen/Qwen3.5-9B; api: OpenRouter (bf16 hosts)
#   qwen3.5_4b   vllm only (and the trained belief models qwen3.5_4b_sft / _rl / _rl_own_init)
# on UQ_BACKEND: api (OpenRouter, the default; or scripts/run_dra_inference_cpu.sh) or vllm (one server for the
# stage on the job's GPUs, on the job's uq port: `python -m reasoner_component.vllm_server list`, a copy per GPU);
# the same requests on both, runs uq/{method}/{model}_{backend}/.
UQ_METHOD=${UQ_METHOD:-verbalized_confidence}
UQ_MODEL=${UQ_MODEL:-qwen3.6_27b}
UQ_BACKEND=${UQ_BACKEND:-api}
# Queries at once are automatic (generate: up to 32 per agent server copy, fewer with a small KV cache (glm: 16
# per copy at TP 2), 16 on the API; uq: 64 per copy of the uq model's server, 16 on OpenRouter; a sampling method: the generate stage's
# divided by its samples per query); WORKERS=N overrides both stages (sweeps, debugging).
WORKERS_FLAG=(${WORKERS:+--workers "$WORKERS"})

COMMON=(--dataset "$DATASET" ${SUBSET:+--subset "$SUBSET"} --retriever "$RETRIEVER"
        --agent-model "$AGENT_MODEL" --agent-backend "$AGENT_BACKEND" --quiet)

if [[ "$STAGE" == "generate" || "$STAGE" == "all" ]]; then
    python experiments/inference/dra_inference.py "${COMMON[@]}" \
        --stage generate --limit "$LIMIT" "${WORKERS_FLAG[@]}"
fi
if [[ "$STAGE" == "uq" || "$STAGE" == "all" ]]; then
    python experiments/inference/dra_inference.py "${COMMON[@]}" \
        --stage uq --uq-method "$UQ_METHOD" --uq-model "$UQ_MODEL" --uq-backend "$UQ_BACKEND" "${WORKERS_FLAG[@]}"
fi
if [[ "$STAGE" == "eval" ]]; then
    python experiments/inference/dra_inference.py "${COMMON[@]}" --stage eval
fi

