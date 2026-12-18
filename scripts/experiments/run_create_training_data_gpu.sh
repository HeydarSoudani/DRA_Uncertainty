#!/bin/bash
#SBATCH --job-name=create_training_data
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=gpu_h100
#SBATCH --time=7:00:00
#SBATCH --mem=160GB
#SBATCH --output=script_logging/%x_%j.out

# Training data creation (experiments/training/create_training_data.py), one stage per run: what every training
# pipeline starts from (belief model training: run_train_belief_model_gpu.sh). Run it directly (not through
# sbatch), from any folder: it asks SLURM for what the stage needs and runs in that job, named after the run, from the
# repo root. GPUs: GPUS H100s for generate (the agents on vllm; glm, oss_120b or every agent: GPUS >= 2);
# data_relevance: only frames, webshaper, openresearcher call the fact LLM (the others: no GPU, rome).
# Inside a job (interactive node) it runs in place. Fixed here: every model on vllm (agents, fact LLM), the
# retriever, the fact LLM (qwen3.8_27b) and the judge (the defaults of create_training_data.py and its YAML).
# data_prepare and the api runs: run_create_training_data_cpu.sh. Each stage gets only the settings it takes
# (STAGE_FLAGS of create_training_data.py).

SCRIPT=$(realpath "$0")
[[ -f scripts/_activate.sh ]] || cd "$(dirname "$SCRIPT")/../.." || exit 1

DATASET=infoseek_hard             # infoseek_hard | frames | webshaper | openresearcher | trqa_wiki12_val | trqa_ecommerce_val
SUBSET=train,val                  # generate: train | val, or a comma list run in order
AGENT_MODEL=oss_20b               # generate: oss_20b | glm | oss_120b, or a comma list; empty = every agent of the YAML
STAGE=generate                    # data_relevance | generate
LIMIT=                            # empty = all; data_relevance: next N prepared questions; generate: next N queries not generated yet
GPUS=1                            # H100s for the stages that use GPUs; glm, oss_120b, all agents on vllm: 2 or more

case "$STAGE" in                  # flags per stage (STAGE_FLAGS of create_training_data.py)
    data_relevance) FLAGS="dataset limit" ;;
    generate) FLAGS="dataset subset agent_model limit quiet" ;;
    *) echo "STAGE=$STAGE: data_relevance or generate (data_prepare: _cpu.sh)" >&2; exit 1 ;;
esac

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    [[ "$GPUS" =~ ^[1-9][0-9]*$ ]] || { echo "GPUS=$GPUS: a positive number" >&2; exit 1; }
    case "$STAGE" in
        data_relevance)
            case "$DATASET" in frames|webshaper|openresearcher) N=$GPUS ;; *) N=0 ;; esac ;;
        generate)
            N=$GPUS
            if [[ -z "$AGENT_MODEL" || "$AGENT_MODEL" == glm || "$AGENT_MODEL" == oss_120b ]] && (( GPUS < 2 )); then
                echo "GPUS=$GPUS: ${AGENT_MODEL:-every agent (glm)} on vllm needs GPUS >= 2" >&2; exit 1
            fi ;;
    esac
    TIME=08:00:00
    case "$STAGE" in data_relevance) JOB="data_relevance_${DATASET}" ;;
                     *)              JOB="data_${STAGE}_${DATASET}${SUBSET:+_${SUBSET//,/-}}${AGENT_MODEL:+_${AGENT_MODEL//,/-}}" ;;
    esac
    mkdir -p script_logging
    if (( N == 0 )); then
        exec sbatch --partition=rome --gpus=0 --cpus-per-task=16 --mem=32GB --time="$TIME" --job-name="$JOB" "$SCRIPT" "$@"
    fi
    exec sbatch --gpus="$N" --cpus-per-task=$(( 16 * N )) --mem="$(( 160 * N ))GB" --time="$TIME" --job-name="$JOB" "$SCRIPT" "$@"
fi
if [[ "${SLURM_JOB_NAME:-}" == create_training_data ]]; then
    echo "run it directly (bash $0), not through sbatch: it asks SLURM for the GPUs of the stage" >&2; exit 1
fi

source scripts/_activate.sh
mkdir -p script_logging
if [[ -z "${SLURM_GPUS_ON_NODE:-}" || "${SLURM_GPUS_ON_NODE}" == 0 ]]; then
    export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}    # no GPU (rome): the job's CPUs; GPU jobs: vLLM sets its own
fi

QUIET=1
ARGS=(--stage "$STAGE")
[[ "$STAGE" == data_relevance ]] && ARGS+=(--fact-backend vllm)    # its default is api
for f in $FLAGS; do
    v=${f^^}
    [[ -n "${!v}" || $f == agent_model ]] || continue    # an empty AGENT_MODEL is passed: every agent of the YAML
    if [[ $f == quiet ]]; then ARGS+=(--quiet); else ARGS+=("--${f//_/-}" "${!v}"); fi
done

python experiments/training/create_training_data.py "${ARGS[@]}"
