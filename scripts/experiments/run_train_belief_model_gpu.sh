#!/bin/bash
#SBATCH --job-name=train_belief_model
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=gpu_h100
#SBATCH --time=24:00:00
#SBATCH --mem=160GB
#SBATCH --output=script_logging/%x_%j.out
# Belief model training, GPU stages (CPU stages: run_train_belief_model_cpu.sh). Edit below or pass
# --export=ALL,KEY=value. Other flags (RETRIEVER, AGENT_BACKEND, BELIEF_TEACHER, BELIEF_STUDENT, INIT_MODEL,
# JUDGE_MODEL, FACT_MODEL, FACT_BACKEND) come from the YAML unless exported.
#   generate glm/oss_120b: --gpus=2 --cpus-per-task=32 --mem=320GB    sft: --gpus=4 --cpus-per-task=64 --mem=640GB

STAGE=${STAGE:-generate}            # generate | teacher | filter | sft | rl | evaluate | data_relevance (fact LLM on vllm)
DATASET=${DATASET:-infoseek_hard}   # infoseek_hard | frames | webshaper | openresearcher | trqa_wiki12_val
SUBSET=${SUBSET:-sft}               # sft | rl | val
AGENT_MODEL=${AGENT_MODEL:-}        # oss_20b | glm | oss_120b; empty = all agents
LIMIT=${LIMIT:-}                    # empty = all
BELIEFS=${BELIEFS:-}                # rl: gold | own
BELIEF_MODEL=${BELIEF_MODEL:-}      # evaluate: qwen3.5_4b_sft | qwen3.5_4b_rl | ...

case "$STAGE" in                    # flags per stage (STAGE_FLAGS of train_belief_model.py)
    data_relevance) FLAGS="dataset limit judge_model fact_model fact_backend"; FACT_BACKEND=${FACT_BACKEND:-vllm} ;;
    generate) FLAGS="dataset subset retriever agent_model agent_backend limit quiet" ;;
    teacher)  FLAGS="dataset subset retriever agent_model agent_backend belief_teacher limit quiet" ;;
    filter)   FLAGS="retriever agent_backend belief_teacher" ;;
    sft)      FLAGS="belief_student" ;;
    rl)       FLAGS="retriever agent_backend belief_student init_model beliefs" ;;
    evaluate) FLAGS="dataset subset retriever agent_model agent_backend belief_model limit quiet" ;;
    *) echo "STAGE=$STAGE: generate, teacher, filter, sft, rl, evaluate or data_relevance (data_prepare: _cpu.sh)" >&2; exit 1 ;;
esac

source scripts/_activate.sh
mkdir -p script_logging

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
