#!/bin/bash
#SBATCH --job-name=create_training_data
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=gpu_a100
#SBATCH --time=2:00:00
#SBATCH --mem=120GB
#SBATCH --output=script_logging/%x_%j.out


SCRIPT=$(realpath "$0")
[[ -f scripts/_activate.sh ]] || cd "$(dirname "$SCRIPT")/../.." || exit 1

DATASET=frames                    # infoseek_hard | frames | webshaper | openresearcher | trqa_wiki12_val | trqa_ecommerce_val
SUBSET=train                      # generate: train | val, or a comma list run in order
AGENT_MODEL=oss_20b               # generate: oss_20b | glm | oss_120b, or a comma list; empty = every agent of the YAML
STAGE=generate                    # data_relevance | generate
LIMIT=                            # empty = all; data_relevance: next N prepared questions; generate: next N queries not generated yet
VAL_PERCENT=                      # data_relevance: percent of the queries in val; empty = the YAML (other shares than the dataset was split with: set it, moves queries)

case "$STAGE" in                  # flags per stage (STAGE_FLAGS of create_training_data.py)
    data_relevance) FLAGS="dataset limit val_percent" ;;
    generate) FLAGS="dataset subset agent_model limit quiet" ;;
    *) echo "STAGE=$STAGE: data_relevance or generate (data_prepare: _cpu.sh)" >&2; exit 1 ;;
esac

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    # checks only: the #SBATCH --gpus line must fit the stage
    GPUS=$(sed -n 's/^#SBATCH --gpus=\([0-9][0-9]*\).*/\1/p' "$SCRIPT"); GPUS=${GPUS:-0}
    case "$STAGE:$DATASET" in generate:*|*:frames|*:webshaper|*:openresearcher) MIN=1 ;; *) MIN=0 ;; esac
    if [[ "$STAGE" == generate ]]; then
        case "$AGENT_MODEL" in ""|glm|oss_120b) MIN=2 ;; esac
    fi
    PARTITION=$(sed -n 's/^#SBATCH --partition=\([a-z0-9_,]*\).*/\1/p' "$SCRIPT")
    # the 27B fact model's context does not fit one 40 GB A100
    [[ "$PARTITION" == *a100* && "$STAGE" == data_relevance && $MIN == 1 ]] && MIN=2
    if (( GPUS < MIN )); then
        echo "#SBATCH --gpus=$GPUS --partition=$PARTITION: STAGE=$STAGE DATASET=$DATASET AGENT_MODEL=${AGENT_MODEL:-all} needs --gpus >= $MIN" >&2; exit 1
    fi
    mkdir -p script_logging
    exec sbatch "$SCRIPT" "$@"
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
