#!/bin/bash
#SBATCH --job-name=train_belief_model
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=gpu_h100
#SBATCH --time=24:00:00
#SBATCH --mem=180GB
#SBATCH --output=script_logging/%x_%j.out
# Belief model training, one stage per job (experiments/training/train_belief_model.py).
# The resources above suit stage rl (one GPU shared by vLLM and the trainer).
# Override them per stage on the sbatch line:
#   data_prepare (CPU, no LLM; infoseek_hard and frames read their 18.5 GB corpus once for new titles):
#     sbatch --partition=rome --gpus=0 --time=04:00:00 --mem=32GB \
#       --export=ALL,STAGE=data_prepare,DATASET=infoseek_hard scripts/run_train_belief_model.sh
#     (trqa_wiki12_val and frames the same; webshaper also fetches its web gold pages: DRA_CONTACT in .env,
#      and a rerun fetches the pages still pending; trqa_ecommerce_val needs the ecommerce corpus, added later:
#      until it is built the other stages skip it with a warning)
#   data_relevance (CPU; the judge and the writers on OpenRouter):
#     sbatch --partition=rome --gpus=0 --time=12:00:00 --mem=32GB \
#       --export=ALL,STAGE=data_relevance,DATASET=infoseek_hard,LIMIT=500 scripts/run_train_belief_model.sh
#   generate (AGENT_BACKEND=vllm, the YAML's default: the agent's vLLM server and the retriever share the job's
#   GPUs; oss_20b fits one H100, glm and oss_120b want 2 (on one GPU their KV cache is ~15 GB);
#   AGENT_BACKEND=api: the agent on OpenRouter, one GPU for the retriever):
#     sbatch --export=ALL,STAGE=generate,DATASET=infoseek_hard,SUBSET=sft,LIMIT=50 scripts/run_train_belief_model.sh
#     sbatch --gpus=2 --cpus-per-task=32 --mem=360GB --export=ALL,STAGE=generate,DATASET=infoseek_hard,SUBSET=rl,AGENT_MODEL=glm scripts/run_train_belief_model.sh
#     sbatch --export=ALL,STAGE=generate,AGENT_BACKEND=api,DATASET=infoseek_hard,SUBSET=sft scripts/run_train_belief_model.sh
#   AGENT_BACKEND also picks the runs the stages teacher, filter, rl and evaluate read (default: shared.agent_backend).
#   teacher (dra_inference --stage uq --uq-method belief_model,verbalized_confidence; documents read from the corpus by id;
#   TEACHER_BACKEND=api, the YAML's default: teacher on OpenRouter, CPU; TEACHER_BACKEND=vllm: its server on the job's
#   GPUs, a copy per GPU; the teacher's runs and filter files are labelled {teacher}_{backend}):
#     sbatch --partition=rome --gpus=0 --export=ALL,STAGE=teacher,DATASET=infoseek_hard,SUBSET=sft scripts/run_train_belief_model.sh
#     sbatch --gpus=2 --cpus-per-task=32 --mem=360GB --export=ALL,STAGE=teacher,TEACHER_BACKEND=vllm,DATASET=infoseek_hard,SUBSET=sft scripts/run_train_belief_model.sh
#   TEACHER_BACKEND also picks the teacher whose files the stages filter, sft and rl read (default: shared.teacher_backend).
#   filter (CPU; the teacher on OpenRouter for the beliefs no uq run made; with TEACHER_BACKEND=vllm the teacher's
#   server must run: ask for a GPU and start it, or bank those beliefs with stage teacher first):
#     sbatch --partition=rome --gpus=0 --time=02:00:00 --mem=32GB --export=ALL,STAGE=filter scripts/run_train_belief_model.sh
#   sft (data parallel over the job's GPUs):
#     sbatch --gpus=4 --export=ALL,STAGE=sft scripts/run_train_belief_model.sh
#   rl:
#     sbatch --export=ALL,STAGE=rl scripts/run_train_belief_model.sh
#     sbatch --export=ALL,STAGE=rl,BELIEFS=own scripts/run_train_belief_model.sh
#   evaluate (dra_inference --stage uq --uq-method belief_model,verbalized_confidence; UQ_BACKEND: the evaluated model's
#   backend, default uq_stage.eval_backend = vllm (a trained model: vllm only), 1 GPU or more, a copy per GPU):
#     sbatch --time=04:00:00 --export=ALL,STAGE=evaluate,UQ_BACKEND=vllm,BELIEF_MODEL=qwen3.5_4b_rl,DATASET=infoseek_hard,SUBSET=val scripts/run_train_belief_model.sh

source scripts/_activate.sh
mkdir -p script_logging

ARGS=(--stage "${STAGE:?set STAGE=data_prepare|data_relevance|generate|teacher|filter|sft|rl|evaluate}")
[ -n "$DATASET" ] && ARGS+=(--dataset "$DATASET")
[ -n "$SUBSET" ] && ARGS+=(--subset "$SUBSET")
[ -n "$AGENT_MODEL" ] && ARGS+=(--agent-model "$AGENT_MODEL")
case "$STAGE" in generate|teacher|filter|rl|evaluate)
    [ -n "$AGENT_BACKEND" ] && ARGS+=(--agent-backend "$AGENT_BACKEND") ;;
esac
case "$STAGE" in
    teacher|filter|sft|rl) [ -n "$TEACHER_BACKEND" ] && ARGS+=(--teacher-backend "$TEACHER_BACKEND") ;;
    evaluate)              [ -n "$UQ_BACKEND" ] && ARGS+=(--uq-backend "$UQ_BACKEND") ;;
esac
[ -n "$LIMIT" ] && ARGS+=(--limit "$LIMIT")
[ -n "$BELIEF_TEACHER" ] && ARGS+=(--belief-teacher "$BELIEF_TEACHER")
[ -n "$BELIEF_STUDENT" ] && ARGS+=(--belief-student "$BELIEF_STUDENT")
[ -n "$INIT_MODEL" ] && ARGS+=(--init-model "$INIT_MODEL")
[ -n "$BELIEFS" ] && ARGS+=(--beliefs "$BELIEFS")
[ -n "$BELIEF_MODEL" ] && ARGS+=(--belief-model "$BELIEF_MODEL")

if [ "$STAGE" = "sft" ]; then
    NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
    torchrun --standalone --nproc_per_node "${NGPU:-1}" experiments/training/train_belief_model.py "${ARGS[@]}"
else
    python experiments/training/train_belief_model.py "${ARGS[@]}"
fi
