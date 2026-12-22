#!/bin/bash
# GPU checks of the A100 settings, on an interactive node (from the repo root):
#   bash scripts/check_a100.sh threads       1 A100: auto threads (6 expected) vs 9, the same queries
#   bash scripts/check_a100.sh prompt_step   1 A100: vLLM prompt steps of 2048 (its A100 default), 4096, 8192 tokens
#   bash scripts/check_a100.sh uq            2 A100: Qwen3.8-27B at TP 2 on trajectories of `threads` (run that first)
#   bash scripts/check_a100.sh sft           1 A100: SFT with every layer checkpointed, memory and speed
# QUERIES=N sets the queries per run (default 12). Everything is written under $OUT (default: scratch), never
# to run_outputs or belief_training. A finished run is not repeated: another OUT starts afresh.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
CHECK=${1:?threads, prompt_step, uq or sft}
QUERIES=${QUERIES:-12}
OUT=${OUT:-/scratch-shared/$USER/check_a100}
command -v nvidia-smi >/dev/null && nvidia-smi -L || { echo "needs a GPU node" >&2; exit 1; }
REAL_TRAINING=${DRA_TRAINING_OUTPUT_ROOT:-/projects/0/prjs0834/heydars/DRA_training/belief_training}
export DRA_OUTPUT_ROOT=$OUT DRA_TRAINING_OUTPUT_ROOT=$OUT/belief_training
source scripts/_activate.sh
mkdir -p "$OUT"

generate() {    # name, threads (0 = auto)
    DRA_OUTPUT_ROOT=$OUT/$1 DRA_VLLM_LOG_DIR=${LOGS:-$OUT/$1/vllm} python experiments/inference/dra_inference.py \
        --stage generate --dataset frames --subset train --agent-model oss_20b --agent-backend vllm \
        --retriever qwen3_emb_4b --limit "$QUERIES" --workers "$2" --quiet 2>&1 | tee "$OUT/$1.log"
}

report() {      # name, vLLM log: the server's means over its busy 10 s windows
    python - "$1" "$2" <<'PY'
import re, sys
name, path = sys.argv[1:]
text = open(path, errors="replace").read()
rows = [tuple(map(float, m)) for m in re.findall(
    r"prompt throughput: ([\d.]+).*?generation throughput: ([\d.]+).*?Running: (\d+).*?usage: ([\d.]+)%.*?hit rate: ([\d.]+)", text)]
busy = [r for r in rows if r[2] > 0]
size = re.search(r"KV cache size: ([\d,]+)", text)
if not busy:
    sys.exit(f"[check] {name}: no busy window in {path}")
mean = lambda i: sum(r[i] for r in busy) / len(busy)
print(f"[check] {name}: {len(busy) / 6:.1f} busy min, {mean(1):.0f} generated tok/s, {mean(0):.0f} prompt tok/s, "
      f"KV {size.group(1) if size else '?'} tokens (mean {mean(3):.0f}%, max {max(r[3] for r in busy):.0f}%), "
      f"prefix hits {busy[-1][4]:.0f}%")
PY
}

case "$CHECK" in
    threads)
        for run in auto:0 nine:9; do
            generate "threads_${run%:*}" "${run#*:}"
            report "threads_${run%:*}" "$(ls -t "$OUT/threads_${run%:*}"/vllm/*.log | head -1)"
        done
        grep -h "Auto-selected .* generate threads" "$OUT/threads_auto.log" ;;
    prompt_step)
        export DRA_REUSE_VLLM=1
        for step in 2048 4096 8192; do
            name=step_$step; mkdir -p "$OUT/$name"; log=$OUT/$name/server.log
            # the memory share the plan gives oss_20b beside the encoder on 40 GB
            setsid python -m reasoner_component.vllm_server serve openai/gpt-oss-20b \
                --gpu-memory-utilization 0.65 --max-num-batched-tokens "$step" > "$log" 2>&1 &
            server=$!
            trap 'kill -TERM -- -$server 2>/dev/null || true' EXIT
            until grep -q "Application startup complete" "$log"; do
                kill -0 $server || { tail -40 "$log"; exit 1; }
                sleep 5
            done
            LOGS=$OUT/$name/client generate "$name" 6
            report "$name" "$log"
            kill -TERM -- -$server; wait $server || true
            until [[ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) -lt 1000 ]]; do sleep 3; done
            trap - EXIT
        done ;;
    uq)
        DRA_OUTPUT_ROOT=$OUT/threads_auto DRA_VLLM_LOG_DIR=$OUT/uq_vllm python experiments/inference/dra_inference.py \
            --stage uq --dataset frames --subset train --agent-model oss_20b --agent-backend vllm \
            --retriever qwen3_emb_4b --uq-method belief_model --uq-model qwen3.8_27b --limit "$QUERIES" --quiet 2>&1 | tee "$OUT/uq.log"
        report uq "$(ls -t "$OUT"/uq_vllm/*.log | head -1)"
        grep -hE "uq model   :|query threads" "$OUT/uq.log" ;;
    sft)
        mkdir -p "$DRA_TRAINING_OUTPUT_ROOT"
        ln -sfn "$REAL_TRAINING/samples" "$DRA_TRAINING_OUTPUT_ROOT/samples"    # read only
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 2 > "$OUT/sft_memory.txt" & poll=$!
        trap 'kill $poll 2>/dev/null || true' EXIT
        python experiments/training/train_belief_model.py --stage sft --belief-teacher qwen3.8_27b \
            --belief-student qwen3.5_4b --epochs 1 --fraction "${FRACTION:-0.02}" 2>&1 | tee "$OUT/sft.log"
        echo "[check] sft: at most $(sort -n "$OUT/sft_memory.txt" | tail -1) MiB used on the GPU"
        grep -h "gradient checkpointing on" "$OUT/sft.log" ;;
    *) echo "$CHECK: threads, prompt_step, uq or sft" >&2; exit 1 ;;
esac
