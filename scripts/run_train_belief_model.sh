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
# Belief model training, one stage per job (experiments/training/train_belief_model.py).
# The resources above suit stage rl (one GPU shared by vLLM and the trainer).
# Env vars map to the flags (DATASET, SUBSET, RETRIEVER, AGENT_MODEL, AGENT_BACKEND, LIMIT, JUDGE_MODEL, FACT_MODEL, FACT_BACKEND,
# BELIEF_TEACHER, BELIEF_STUDENT, INIT_MODEL, BELIEFS, BELIEF_MODEL, QUIET=1 for --quiet); one the stage does not
# take is left out.
# Override the resources per stage on the sbatch line:
#   data_prepare (CPU, no LLM; infoseek_hard and frames read their 18.5 GB corpus once for new titles):
#     sbatch --partition=rome --gpus=0 --time=04:00:00 --mem=32GB \
#       --export=ALL,STAGE=data_prepare,DATASET=infoseek_hard scripts/run_train_belief_model.sh
#     (trqa_wiki12_val and frames the same; webshaper also fetches its web gold pages: DRA_CONTACT in .env,
#      and a rerun fetches the pages still pending; trqa_ecommerce_val needs the ecommerce corpus, added later:
#      until it is built the other stages skip it with a warning)
#   data_relevance (the judge on OpenRouter; the fact writer of frames, webshaper and openresearcher on
#   FACT_BACKEND, api (OpenRouter) by default: CPU; FACT_BACKEND=vllm: its server on the job's GPU while the
#   facts are written, so one H100):
#     sbatch --partition=rome --gpus=0 --time=12:00:00 --mem=32GB \
#       --export=ALL,STAGE=data_relevance,DATASET=frames scripts/run_train_belief_model.sh
#     sbatch --time=12:00:00 --export=ALL,STAGE=data_relevance,DATASET=frames,FACT_BACKEND=vllm scripts/run_train_belief_model.sh
#     sbatch --partition=rome --gpus=0 --time=12:00:00 --mem=32GB \
#       --export=ALL,STAGE=data_relevance,DATASET=infoseek_hard,LIMIT=500 scripts/run_train_belief_model.sh
#   generate (AGENT_BACKEND=vllm, the YAML's default: the agent's vLLM server and the retriever share the job's
#   GPUs; oss_20b fits one H100, glm and oss_120b want 2 (on one GPU their KV cache is ~15 GB);
#   AGENT_BACKEND=api: the agent on OpenRouter, one GPU for the retriever):
#     sbatch --export=ALL,STAGE=generate,DATASET=infoseek_hard,SUBSET=sft,LIMIT=50 scripts/run_train_belief_model.sh
#     sbatch --gpus=2 --cpus-per-task=32 --mem=320GB --export=ALL,STAGE=generate,DATASET=infoseek_hard,SUBSET=rl,AGENT_MODEL=glm scripts/run_train_belief_model.sh
#     sbatch --export=ALL,STAGE=generate,AGENT_BACKEND=api,DATASET=infoseek_hard,SUBSET=sft scripts/run_train_belief_model.sh
#   AGENT_BACKEND also picks the runs the stages teacher, filter, rl and evaluate read (default: shared.agent_backend).
#   teacher (dra_inference --stage uq --uq-method belief_model,verbalized_confidence; documents read from the corpus by id;
#   shared.teacher_backend of the YAML: vllm, the default: its server on the job's GPUs, a copy per GPU (as the
#   student's at stage evaluate); api: teacher on OpenRouter, CPU; the teacher's runs and filter files are labelled
#   {teacher}_{backend}, and the stages filter, sft and rl read the files of that teacher):
#     sbatch --gpus=2 --cpus-per-task=32 --mem=320GB --export=ALL,STAGE=teacher,DATASET=infoseek_hard,SUBSET=sft scripts/run_train_belief_model.sh
#     (teacher_backend: api) sbatch --partition=rome --gpus=0 --export=ALL,STAGE=teacher,DATASET=infoseek_hard,SUBSET=sft scripts/run_train_belief_model.sh
#   filter (CPU when every belief it needs is banked; else the teacher makes the missing ones: with teacher_backend
#   vllm the stage starts its server on the job's GPUs, so ask for one; api: OpenRouter, CPU):
#     sbatch --time=02:00:00 --export=ALL,STAGE=filter scripts/run_train_belief_model.sh
#     (every belief banked, or teacher_backend: api) sbatch --partition=rome --gpus=0 --time=02:00:00 --mem=32GB --export=ALL,STAGE=filter scripts/run_train_belief_model.sh
#   sft (data parallel over the job's GPUs):
#     sbatch --gpus=4 --export=ALL,STAGE=sft scripts/run_train_belief_model.sh
#   rl:
#     sbatch --export=ALL,STAGE=rl scripts/run_train_belief_model.sh
#     sbatch --export=ALL,STAGE=rl,BELIEFS=own scripts/run_train_belief_model.sh
#   evaluate (dra_inference --stage uq --uq-method belief_model,verbalized_confidence; the evaluated model's backend:
#   uq_stage.eval_backend of the YAML, vllm (a trained model: vllm only), 1 GPU or more, a copy per GPU):
#     sbatch --time=04:00:00 --export=ALL,STAGE=evaluate,BELIEF_MODEL=qwen3.5_4b_rl,DATASET=infoseek_hard,SUBSET=val scripts/run_train_belief_model.sh

source scripts/_activate.sh
mkdir -p script_logging

ARGS=(--stage "${STAGE:?set STAGE=data_prepare|data_relevance|generate|teacher|filter|sft|rl|evaluate}")
# The flags each stage takes (STAGE_FLAGS of experiments/training/train_belief_model.py, which rejects any other):
# an env var set for another stage is left out.
case "$STAGE" in
    data_prepare)   ALLOWED="dataset" ;;
    data_relevance) ALLOWED="dataset limit judge_model fact_model fact_backend" ;;
    generate)       ALLOWED="dataset subset retriever agent_model agent_backend limit quiet" ;;
    teacher)        ALLOWED="dataset subset retriever agent_model agent_backend belief_teacher limit quiet" ;;
    filter)         ALLOWED="retriever agent_backend belief_teacher" ;;
    sft)            ALLOWED="belief_student" ;;
    rl)             ALLOWED="retriever agent_backend belief_student init_model beliefs" ;;
    evaluate)       ALLOWED="dataset subset retriever agent_model agent_backend belief_model limit quiet" ;;
    *) echo "STAGE=$STAGE: data_prepare, data_relevance, generate, teacher, filter, sft, rl or evaluate" >&2; exit 1 ;;
esac
# add_flag KEY VALUE: --KEY VALUE when VALUE is set and the stage takes KEY.
add_flag() {
    [[ -n "$2" && " $ALLOWED " == *" $1 "* ]] && ARGS+=("--${1//_/-}" "$2")
    return 0
}
add_flag dataset "$DATASET"
add_flag subset "$SUBSET"
add_flag retriever "$RETRIEVER"
add_flag agent_model "$AGENT_MODEL"
add_flag agent_backend "$AGENT_BACKEND"
add_flag limit "$LIMIT"
add_flag judge_model "$JUDGE_MODEL"
add_flag fact_model "$FACT_MODEL"
add_flag fact_backend "$FACT_BACKEND"
add_flag belief_teacher "$BELIEF_TEACHER"
add_flag belief_student "$BELIEF_STUDENT"
add_flag init_model "$INIT_MODEL"
add_flag beliefs "$BELIEFS"
add_flag belief_model "$BELIEF_MODEL"
# QUIET=1: --quiet (a switch).
[[ -n "$QUIET" && " $ALLOWED " == *" quiet "* ]] && ARGS+=(--quiet)

if [ "$STAGE" = "sft" ]; then
    NGPU=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L 2>/dev/null | wc -l)}
    [ "${NGPU:-0}" -ge 1 ] 2>/dev/null || NGPU=1
    torchrun --standalone --nproc_per_node "$NGPU" experiments/training/train_belief_model.py "${ARGS[@]}"
else
    python experiments/training/train_belief_model.py "${ARGS[@]}"
fi
