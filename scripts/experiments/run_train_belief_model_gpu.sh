#!/bin/bash
#SBATCH --job-name=train_belief_model
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=gpu_h100
#SBATCH --time=7:00:00
#SBATCH --mem=160GB
#SBATCH --output=script_logging/%x_%j.out

# Belief model training (experiments/training/train_belief_model.py), one stage per run. Run it directly (not through
# sbatch), from any folder: it asks SLURM for what the stage needs and runs in that job, named after the run, from the
# repo root. GPUs: GPUS H100s for a stage whose model runs on vllm (sft: always one GPU, one run per job); rl: one rank per GPU, any of 1-4 (each GPU its own rollout engine and LoRA copy; a run resumes with any
# number); data_relevance: only frames, webshaper, openresearcher call the fact LLM
# (the others: no GPU, rome).
# Inside a job (interactive node) it runs in place. Fixed here: every model on vllm (agents, teacher,
# fact LLM), the retriever, the fact LLM (qwen3.8_27b) and the judge, rl from gold beliefs (the defaults of
# train_belief_model.py and its YAML). data_prepare and the api runs: run_train_belief_model_cpu.sh. Each stage gets
# only the settings it takes (STAGE_FLAGS of train_belief_model.py).

SCRIPT=$(realpath "$0")
[[ -f scripts/_activate.sh ]] || cd "$(dirname "$SCRIPT")/../.." || exit 1

DATASET=infoseek_hard             # infoseek_hard | frames | webshaper | openresearcher | trqa_wiki12_val | trqa_ecommerce_val; filter: a comma list (pooled), empty = shared.training_datasets
SUBSET=sft,val                    # sft | rl | val, or a comma list run in order (teacher: sft | val); filter: empty = all
AGENT_MODEL=oss_20b               # oss_20b | glm | oss_120b, or a comma list (filter: pooled); empty = every agent of the YAML
STAGE=sft                         # data_relevance | generate | teacher | filter | sft | rl
LIMIT=                            # empty = all; data_relevance: next N prepared questions; generate, teacher: N queries
BELIEF_TEACHER=qwen3.8_27b        # teacher, filter, sft, rl
BELIEF_STUDENT=qwen3.5_4b         # sft, rl
LR=1e-4                           # sft: learning rate of the run
SEED=0                            # sft: seed of the run
EPOCHS=5                          # sft: epochs of the run (fewer with PATIENCE; the best validation epoch is merged); q5/q20 tests (2026-12-17): best epoch 1, epoch 2 overfits
FRACTION=1.0                      # sft: share of the queries the run uses, in (0, 1]; below 1: a shorter run to try settings, named ..._q{percent}
PATIENCE=                         # sft: empty = no early stopping (every epoch trains); N = stop after N epochs without a lower validation loss, named ..._p{N}
INIT_MODEL=                       # rl: empty = the base BELIEF_STUDENT; or a finished sft run of it (run or served name, e.g. lr0.0001_s0_ep5; lr0.0001_s0_ep5_p1: early stopping with patience 1, best epoch 1)
GPUS=1                            # H100s for the stages that use GPUs (sft: always 1); glm, oss_120b, all agents on vllm: 2 or more

case "$STAGE" in                  # flags per stage (STAGE_FLAGS of train_belief_model.py)
    data_relevance) FLAGS="dataset limit" ;;
    generate) FLAGS="dataset subset agent_model limit quiet" ;;
    teacher)  FLAGS="dataset subset agent_model belief_teacher limit quiet" ;;
    filter)   FLAGS="dataset subset agent_model belief_teacher" ;;
    sft)      FLAGS="belief_teacher belief_student lr seed epochs fraction patience" ;;
    rl)       FLAGS="belief_teacher belief_student init_model" ;;
    *) echo "STAGE=$STAGE: data_relevance, generate, teacher, filter, sft or rl (data_prepare: _cpu.sh)" >&2; exit 1 ;;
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
        sft)      N=1 ;;
        *)        N=$GPUS ;;    # teacher, filter, rl
    esac
    case "$STAGE" in sft) TIME=12:00:00 ;; rl) TIME=24:00:00 ;; *) TIME=08:00:00 ;; esac  # sft, all queries: ~2 h per epoch (49M tokens at 7.7k tok/s + validation); a stopped run resumes from its last epoch
    case "$STAGE" in sft)            JOB="train_sft_${BELIEF_STUDENT}_$(printf 'lr%g_s%s_ep%s' "$LR" "$SEED" "$EPOCHS")$(awk -v f="$FRACTION" 'BEGIN { if (f < 1) printf "_q%g", 100 * f }')${PATIENCE:+_p${PATIENCE}}" ;;  # the run's name (Python's :g)
                     rl)             JOB="train_rl_${BELIEF_STUDENT}${INIT_MODEL:+_${INIT_MODEL}}" ;;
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

python experiments/training/train_belief_model.py "${ARGS[@]}"    # sft: one run on one GPU; rl: one rank per GPU
