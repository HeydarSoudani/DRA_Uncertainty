#!/bin/bash
#SBATCH --job-name=train_belief_model
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=gpu_h100
#SBATCH --time=03:30:00
#SBATCH --mem=160GB
#SBATCH --output=script_logging/%x_%j.out

# Belief model training (experiments/training/train_belief_model.py), one stage per run. Run it directly (not through
# sbatch), from any folder: it asks SLURM for what the stage needs and runs in that job, named after the run, from the
# repo root. GPUs: GPUS H100s for a stage whose model runs on vllm (sft: one sweep run per GPU, any of 1-4; SELECT set:
# no GPU, rome); rl: one rank per GPU, any of 1-4 (each GPU its own rollout engine and LoRA copy; a run resumes with any
# number); data_relevance: only frames, webshaper, openresearcher call the fact LLM
# (the others: no GPU, rome).
# Inside a job (interactive node) it runs in place. Fixed here: every model on vllm (agents, teacher, evaluated
# model, fact LLM), the retriever, the fact LLM (qwen3.8_27b) and the judge, rl from gold beliefs (the defaults of
# train_belief_model.py and its YAML). data_prepare and the api runs: run_train_belief_model_cpu.sh. Each stage gets
# only the settings it takes (STAGE_FLAGS of train_belief_model.py).

SCRIPT=$(realpath "$0")
[[ -f scripts/_activate.sh ]] || cd "$(dirname "$SCRIPT")/../.." || exit 1

DATASET=infoseek_hard             # infoseek_hard | frames | webshaper | openresearcher | trqa_wiki12_val | trqa_ecommerce_val; filter: a comma list (pooled), empty = shared.training_datasets; evaluate: any dra_inference dataset
SUBSET=sft,val                    # sft | rl | val, or a comma list run in order (teacher: sft | val); filter: empty = all; evaluate on a training dataset: empty = val
AGENT_MODEL=oss_20b               # oss_20b | glm | oss_120b, or a comma list (filter: pooled); empty = every agent of the YAML
STAGE=teacher                     # data_relevance | generate | teacher | filter | sft | rl | evaluate
LIMIT=                            # empty = all; data_relevance: next N prepared questions; generate, teacher, evaluate: N queries
BELIEF_TEACHER=qwen3.8_27b        # teacher, filter, sft, rl
BELIEF_STUDENT=qwen3.5_4b         # sft, rl
SELECT=                           # sft: empty = train the sweep; a finished run (e.g. lr0.0001_s0) = make it the rl start (no training)
INIT_MODEL=                       # rl: empty = the selected sft run (STAGE=sft SELECT=...)
BELIEF_MODEL=qwen3.5_4b_sft_lr0.0001_s0   # evaluate: qwen3.5_4b_sft_{run} | qwen3.5_4b_rl | qwen3.5_4b_rl_own_init | qwen3.8_27b | ...
GPUS=1                            # H100s for the stages that use GPUs; glm, oss_120b, all agents on vllm: 2 or more

case "$STAGE" in                  # flags per stage (STAGE_FLAGS of train_belief_model.py)
    data_relevance) FLAGS="dataset limit" ;;
    generate) FLAGS="dataset subset agent_model limit quiet" ;;
    teacher)  FLAGS="dataset subset agent_model belief_teacher limit quiet" ;;
    filter)   FLAGS="dataset subset agent_model belief_teacher" ;;
    sft)      FLAGS="belief_teacher belief_student select" ;;
    rl)       FLAGS="belief_teacher belief_student init_model" ;;
    evaluate) FLAGS="dataset subset agent_model belief_model limit quiet" ;;
    *) echo "STAGE=$STAGE: data_relevance, generate, teacher, filter, sft, rl or evaluate (data_prepare: _cpu.sh)" >&2; exit 1 ;;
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
        sft)      if [[ -n "$SELECT" ]]; then N=0; else N=$GPUS; fi ;;
        *)        N=$GPUS ;;    # teacher, filter, rl, evaluate
    esac
    case "$STAGE" in sft|rl) TIME=24:00:00 ;; *) TIME=08:00:00 ;; esac
    case "$STAGE" in sft|rl)         JOB="train_${STAGE}_${BELIEF_STUDENT}${SELECT:+_select}" ;;
                     filter)         JOB="train_filter_${BELIEF_TEACHER}${SUBSET:+_${SUBSET//,/-}}${AGENT_MODEL:+_${AGENT_MODEL//,/-}}" ;;
                     data_relevance) JOB="train_data_relevance_${DATASET}" ;;
                     *)              JOB="train_${STAGE}_${DATASET}${SUBSET:+_${SUBSET//,/-}}${AGENT_MODEL:+_${AGENT_MODEL//,/-}}" ;;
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

python experiments/training/train_belief_model.py "${ARGS[@]}"    # sft: one worker per GPU of the job; rl: one rank per GPU
