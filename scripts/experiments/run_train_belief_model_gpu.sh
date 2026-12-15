#!/bin/bash
#SBATCH --job-name=train_belief_model
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=gpu_h100
#SBATCH --time=08:00:00
#SBATCH --mem=160GB
#SBATCH --output=script_logging/%x_%j.out

# Belief model training (experiments/training/train_belief_model.py), one stage per run. Run it directly (not through
# sbatch), from any folder: it asks SLURM for what the stage needs and runs in that job, named after the run, from the
# repo root. GPUs: GPUS H100s for a stage whose model runs on vllm (sft: one torchrun process per GPU); rl: always 1
# (rollout engine and trainer share one GPU); data_relevance: only frames, webshaper, openresearcher call the fact LLM;
# no GPU (rome) when the stage's model is on api. Inside a job (interactive node) it runs in place. data_prepare and
# the all-api runs: run_train_belief_model_cpu.sh. Each stage gets only the settings it takes (STAGE_FLAGS of
# train_belief_model.py).

SCRIPT=$(realpath "$0")
[[ -f scripts/_activate.sh ]] || cd "$(dirname "$SCRIPT")/../.." || exit 1

DATASET=infoseek_hard             # infoseek_hard | frames | webshaper | openresearcher | trqa_wiki12_val | trqa_ecommerce_val; evaluate: any dra_inference dataset
SUBSET=sft                        # sft | rl | val, or a comma list run in order (teacher: sft | val); evaluate on a training dataset: empty = val
RETRIEVER=qwen3_emb_4b
AGENT_MODEL=oss_20b               # oss_20b | glm | oss_120b; empty = every agent of the YAML
AGENT_BACKEND=vllm                # vllm | api
STAGE=generate                    # data_relevance | generate | teacher | filter | sft | rl | evaluate
LIMIT=                            # empty = all; data_relevance: next N prepared questions; generate, teacher, evaluate: N queries
BELIEF_TEACHER=qwen3.8_27b        # teacher, filter, sft, rl
TEACHER_BACKEND=vllm              # teacher, filter, sft, rl: vllm | api
BELIEF_STUDENT=qwen3.5_4b         # sft, rl
INIT_MODEL=                       # rl: empty = the student's sft/final
BELIEFS=gold                      # rl: gold | own
BELIEF_MODEL=qwen3.5_4b_sft       # evaluate: qwen3.5_4b_sft | qwen3.5_4b_rl | qwen3.5_4b_rl_own_init | qwen3.8_27b | ...
EVAL_BACKEND=vllm                 # evaluate: vllm | api (a trained model: vllm only)
JUDGE_MODEL=openrouter/openai/gpt-4o-mini  # data_relevance
FACT_MODEL=qwen3.8_27b            # data_relevance
FACT_BACKEND=vllm                 # data_relevance: vllm | api
GPUS=2                            # H100s for the stages that use GPUs (not rl: 1); glm, oss_120b, all agents on vllm: 2 or more

case "$STAGE" in                  # flags per stage (STAGE_FLAGS of train_belief_model.py)
    data_relevance) FLAGS="dataset limit judge_model fact_model fact_backend" ;;
    generate) FLAGS="dataset subset retriever agent_model agent_backend limit quiet" ;;
    teacher)  FLAGS="dataset subset retriever agent_model agent_backend belief_teacher teacher_backend limit quiet" ;;
    filter)   FLAGS="retriever agent_backend belief_teacher teacher_backend" ;;
    sft)      FLAGS="belief_teacher teacher_backend belief_student" ;;
    rl)       FLAGS="retriever agent_backend belief_teacher teacher_backend belief_student init_model beliefs" ;;
    evaluate) FLAGS="dataset subset retriever agent_model agent_backend belief_model eval_backend limit quiet" ;;
    *) echo "STAGE=$STAGE: data_relevance, generate, teacher, filter, sft, rl or evaluate (data_prepare: _cpu.sh)" >&2; exit 1 ;;
esac

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    for v in AGENT_BACKEND TEACHER_BACKEND EVAL_BACKEND FACT_BACKEND; do
        case "${!v}" in vllm|api) ;; *) echo "$v=${!v}: vllm or api" >&2; exit 1 ;; esac
    done
    [[ "$GPUS" =~ ^[1-9][0-9]*$ ]] || { echo "GPUS=$GPUS: a positive number" >&2; exit 1; }
    on_gpus() { if [[ "$1" == vllm ]]; then echo "$GPUS"; else echo 0; fi; }
    case "$STAGE" in
        data_relevance)
            case "$DATASET" in frames|webshaper|openresearcher) N=$(on_gpus "$FACT_BACKEND") ;; *) N=0 ;; esac ;;
        generate)
            if [[ "$AGENT_BACKEND" == api ]]; then N=1; else N=$GPUS; fi    # api: one GPU for the retriever
            if [[ "$AGENT_BACKEND" == vllm && ( -z "$AGENT_MODEL" || "$AGENT_MODEL" == glm || "$AGENT_MODEL" == oss_120b ) ]] \
                && (( GPUS < 2 )); then
                echo "GPUS=$GPUS: ${AGENT_MODEL:-every agent (glm)} on vllm needs GPUS >= 2" >&2; exit 1
            fi ;;
        teacher|filter) N=$(on_gpus "$TEACHER_BACKEND") ;;
        sft)      N=$GPUS ;;
        rl)       N=1 ;;
        evaluate) N=$(on_gpus "$EVAL_BACKEND") ;;
    esac
    case "$STAGE" in sft|rl) TIME=24:00:00 ;; *) TIME=08:00:00 ;; esac
    case "$STAGE" in sft|rl)         JOB="train_${STAGE}_${BELIEF_STUDENT}" ;;
                     filter)         JOB="train_filter_${BELIEF_TEACHER}_${TEACHER_BACKEND}" ;;
                     data_relevance) JOB="train_data_relevance_${DATASET}" ;;
                     *)              JOB="train_${STAGE}_${DATASET}${SUBSET:+_${SUBSET//,/-}}${AGENT_MODEL:+_$AGENT_MODEL}" ;;
    esac
    mkdir -p script_logging
    if (( N == 0 )); then
        exec sbatch --partition=rome --gpus=0 --cpus-per-task=16 --mem=32GB --time="$TIME" --job-name="$JOB" "$SCRIPT" "$@"
    fi
    exec sbatch --gpus="$N" --cpus-per-task=$(( 16 * N )) --mem="$(( 160 * N ))GB" --time="$TIME" --job-name="$JOB" "$SCRIPT" "$@"
fi
if [[ "${SLURM_JOB_NAME:-}" == train_belief_model ]]; then
    echo "run it directly (bash $0), not through sbatch: it asks SLURM for the GPUs of the stage" >&2; exit 1
fi

source scripts/_activate.sh
mkdir -p script_logging
if [[ -z "${SLURM_GPUS_ON_NODE:-}" || "${SLURM_GPUS_ON_NODE}" == 0 ]]; then
    export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}    # no GPU (rome): the job's CPUs; GPU jobs: vLLM / torchrun set their own
fi

QUIET=1
ARGS=(--stage "$STAGE")
for f in $FLAGS; do
    v=${f^^}
    [[ -n "${!v}" ]] || continue
    if [[ $f == quiet ]]; then ARGS+=(--quiet); else ARGS+=("--${f//_/-}" "${!v}"); fi
done

if [[ "$STAGE" == sft ]]; then
    NGPU=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L 2>/dev/null | wc -l)}
    [[ "${NGPU:-0}" -ge 1 ]] 2>/dev/null || NGPU=1
    torchrun --standalone --nproc_per_node "$NGPU" experiments/training/train_belief_model.py "${ARGS[@]}"
else
    python experiments/training/train_belief_model.py "${ARGS[@]}"
fi
