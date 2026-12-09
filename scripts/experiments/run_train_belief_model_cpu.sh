#!/bin/bash
#SBATCH --job-name=train_belief_model_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=rome
#SBATCH --time=12:00:00
#SBATCH --mem=32GB
#SBATCH --output=script_logging/%x_%j.out
# Belief model training, CPU stages (GPU stages: run_train_belief_model_gpu.sh). Edit below or pass
# --export=ALL,KEY=value. Other flags (RETRIEVER, AGENT_BACKEND, BELIEF_TEACHER, JUDGE_MODEL, FACT_MODEL) come from
# the YAML unless exported. teacher / evaluate only with their YAML backend on api; filter only when every belief
# is banked.

STAGE=${STAGE:-data_prepare}        # data_prepare | data_relevance | filter | teacher | evaluate
DATASET=${DATASET:-infoseek_hard}   # infoseek_hard | frames | webshaper | openresearcher | trqa_wiki12_val
SUBSET=${SUBSET:-sft}               # sft | rl | val
AGENT_MODEL=${AGENT_MODEL:-}        # oss_20b | glm | oss_120b; empty = all agents
LIMIT=${LIMIT:-}                    # empty = all
BELIEF_MODEL=${BELIEF_MODEL:-}      # evaluate: a model with an api route, e.g. qwen3.8_27b
FACT_BACKEND=api                    # data_relevance: fact LLM on OpenRouter

case "$STAGE" in                    # flags per stage (STAGE_FLAGS of train_belief_model.py)
    data_prepare)   FLAGS="dataset" ;;
    data_relevance) FLAGS="dataset limit judge_model fact_model fact_backend" ;;
    teacher)  FLAGS="dataset subset retriever agent_model agent_backend belief_teacher limit quiet" ;;
    filter)   FLAGS="retriever agent_backend belief_teacher" ;;
    evaluate) FLAGS="dataset subset retriever agent_model agent_backend belief_model limit quiet" ;;
    *) echo "STAGE=$STAGE: data_prepare, data_relevance, filter, teacher or evaluate (generate, sft, rl: _gpu.sh)" >&2; exit 1 ;;
esac

source scripts/_activate.sh
mkdir -p script_logging

ARGS=(--stage "$STAGE")
for f in $FLAGS; do
    v=${f^^}
    [[ -n "${!v}" ]] || continue
    if [[ $f == quiet ]]; then ARGS+=(--quiet); else ARGS+=("--${f//_/-}" "${!v}"); fi
done

python experiments/training/train_belief_model.py "${ARGS[@]}"
