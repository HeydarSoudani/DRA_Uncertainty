#!/bin/bash
#SBATCH --job-name=run_dra_inference
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=32
#SBATCH --partition=gpu_h100
#SBATCH --time=04:30:00
#SBATCH --mem=320GB
#SBATCH --output=script_logging/%x_%j.out


SCRIPT=$(realpath "$0")
[[ -f scripts/_activate.sh ]] || cd "$(dirname "$SCRIPT")/../.." || exit 1

DATASET=trqa_test                 # trqa_test | browsecomp_plus | neuclir | ragtime | infoseek_hard | frames | ...
SUBSET=wiki2                      # trqa_test: wiki1 | wiki2 | ecommerce; training: train | val; empty = default
RETRIEVER=qwen3_emb_4b
AGENT_MODEL=oss_20b               # oss_20b | oss_120b | glm | ...
AGENT_BACKEND=vllm                # vllm | api
STAGE=uq                          # generate | uq | eval | all
LIMIT=                            # empty = all queries; else cap per stage (generate: new queries, uq: per method)
UQ_METHOD=belief_model
UQ_MODEL=qwen3.8_27b              # qwen3.8_27b | qwen3.6_27b | qwen3.5_9b | qwen3.5_4b | trained models
UQ_BACKEND=auto                   # auto | api | vllm
BELIEF_SOURCE=                    # gold | silver (belief_model on trqa_test and the training datasets); empty = belief_source of the YAML (silver), a trained model: the beliefs it was trained from
WORKERS_FLAG=(${WORKERS:+--workers "$WORKERS"})  # empty = auto

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    case "$AGENT_BACKEND" in api|vllm) ;; *) echo "AGENT_BACKEND=$AGENT_BACKEND: vllm or api" >&2; exit 1 ;; esac
    case "$UQ_BACKEND" in auto|api|vllm) ;; *) echo "UQ_BACKEND=$UQ_BACKEND: auto, vllm or api" >&2; exit 1 ;; esac
    # checks only: the #SBATCH --gpus line must fit the run
    GPUS=$(sed -n 's/^#SBATCH --gpus=\([0-9][0-9]*\).*/\1/p' "$SCRIPT"); GPUS=${GPUS:-0}
    METHODS=",${UQ_METHOD},"
    VLLM_METHODS='belief_model|crg|p_true|verb_1s|hedging|dog|sufficient_context'
    SAMPLING_METHODS='self_consistency|reasoning_consistency|rrr_consistency|r2c'
    ON_VLLM=0
    if [[ "$METHODS" =~ ,($VLLM_METHODS), ]]; then
        [[ "$UQ_BACKEND" != api ]] && ON_VLLM=1
    elif [[ "$METHODS" =~ ,($SAMPLING_METHODS), ]]; then
        [[ "$UQ_BACKEND" == vllm || ( "$UQ_BACKEND" == auto && "$UQ_MODEL" == qwen3.5_4b* ) ]] && ON_VLLM=1
    fi
    UQ_N=0
    PARTITION=$(sed -n 's/^#SBATCH --partition=\([a-z0-9_,]*\).*/\1/p' "$SCRIPT")
    if (( ON_VLLM )) && [[ -z "${UQ_VLLM_API_BASE:-}" ]]; then
        UQ_N=1
        [[ "$PARTITION" == *a100* && "$UQ_MODEL" == *27b ]] && UQ_N=2    # its context does not fit one 40 GB A100
    fi
    if [[ "$METHODS" =~ ,($SAMPLING_METHODS), ]]; then
        NEED=1
        [[ "$AGENT_BACKEND" == vllm && ( "$AGENT_MODEL" == glm || "$AGENT_MODEL" == oss_120b ) ]] && NEED=2
        (( UQ_N < NEED )) && UQ_N=$NEED
    fi
    if [[ "$METHODS" =~ ,(tracer|tracer_text|saup), ]] && (( UQ_N < 1 )); then UQ_N=1; fi
    case "$STAGE" in
        generate) MIN=1 ;;
        uq)       MIN=$UQ_N ;;
        all)      MIN=$(( UQ_N > 1 ? UQ_N : 1 )) ;;
        eval)     MIN=0 ;;
        *)        echo "STAGE=$STAGE: generate, uq, eval or all" >&2; exit 1 ;;
    esac
    if (( GPUS < MIN )); then
        echo "#SBATCH --gpus=$GPUS --partition=$PARTITION: STAGE=$STAGE UQ_METHOD=$UQ_METHOD AGENT_MODEL=$AGENT_MODEL needs --gpus >= $MIN" >&2; exit 1
    fi
    mkdir -p script_logging
    exec sbatch "$SCRIPT" "$@"
fi

source scripts/_activate.sh
mkdir -p script_logging
if [[ -z "${SLURM_GPUS_ON_NODE:-}" || "${SLURM_GPUS_ON_NODE}" == 0 ]]; then
    export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}    # no GPU (rome): the job's CPUs; GPU jobs: vLLM sets its own
fi

COMMON=(--dataset "$DATASET" ${SUBSET:+--subset "$SUBSET"} --retriever "$RETRIEVER"
        --agent-model "$AGENT_MODEL" --agent-backend "$AGENT_BACKEND" --quiet)

if [[ "$STAGE" == "generate" || "$STAGE" == "all" ]]; then
    python experiments/inference/dra_inference.py "${COMMON[@]}" \
        --stage generate ${LIMIT:+--limit "$LIMIT"} "${WORKERS_FLAG[@]}"
fi
if [[ "$STAGE" == "uq" || "$STAGE" == "all" ]]; then
    python experiments/inference/dra_inference.py "${COMMON[@]}" \
        --stage uq --uq-method "$UQ_METHOD" --uq-model "$UQ_MODEL" --uq-backend "$UQ_BACKEND" ${BELIEF_SOURCE:+--belief-source "$BELIEF_SOURCE"} ${LIMIT:+--limit "$LIMIT"} "${WORKERS_FLAG[@]}"
fi
if [[ "$STAGE" == "eval" ]]; then
    python experiments/inference/dra_inference.py "${COMMON[@]}" --stage eval
fi
