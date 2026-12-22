#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --partition=gpu_a100
#SBATCH --time=3-00:00:00
#SBATCH --mem=120GB
#SBATCH --output=script_logging/slurm_%A.out
# The header is set for musique (wiki18_100w, 21.0M docs of ~150 tokens) with qwen3_emb_4b on 1 A100, built in
# parts (PART_ROWS below).  ~91 docs/s at batch 16 (512-doc check, 2026-12-22), ~65 h.  A job that stops early
# loses only its current part: submit it again and it goes on.  Disk: index ~200 GiB, ~15 GiB more while building.
#
# Sizing of the one-pass builds (PART_ROWS empty; H100, qwen3_emb_4b, 4 GPUs; --time is ~1.5x wall):
#   dataset          docs   max_length  batch  docs/s/GPU  wall    --time    peak RAM
#   browsecomp_plus  100K   4096        16     ~5.6        ~1.3 h  02:00:00
#   trqa_test        5.9M   512         32     ~131        ~3.3 h  05:00:00  ~120GB
#   ragtime          4.0M   1024        32     ~55         ~6 h    10:00:00  ~85GB
#   neuclir          10.0M  1024        32     ~55-61      ~14 h   24:00:00  ~206GB
#   infoseek_hard    11.2M  512         32     ~105        ~8.4 h  13:00:00  ~315GB
#   infoseek_hard disk: memmap and index ~115GB each.
# Other retrievers on trqa_test (5.9M docs, 4 GPUs; docs/s/GPU estimated from a 20K-doc
# H100 benchmark, scaled by the qwen3 benchmark-to-run ratio):
#   retriever        max_length  batch  docs/s/GPU  wall      --time
#   bge              512         512    ~1050       ~0.7 h    01:30:00
#   contriever       512         512    ~1700       ~0.5 h    01:00:00
#   spladepp         256         512    ~1300 (*)   ~3.5 h    06:00:00
#   (*) spladepp encodes in one process (DataParallel) and serialises each doc's
#   vector on CPU, so encoding is CPU-bound (~1 h). The Lucene impact index then
#   takes ~2.5 h (~650 docs/s): weights are quantized x100, each term is indexed
#   as many times as its weight, and more input files or threads do not help.

# torch / faiss / vllm live in the project venv on the Python/3.13.5 module
# stack. scripts/_activate.sh loads the modules, activates the venv, and exports the
# project env vars (PYTHONUNBUFFERED, HF_HOME, HF_DATASETS_CACHE, DRA_DATA_ROOT,
# ...) — same env as interactive runs. Sourced CWD-relative: sbatch preserves
# the submission dir (the repo root), which is why the paths below are relative.
source scripts/_activate.sh
mkdir -p script_logging

RETRIEVER=qwen3_emb_4b        # bm25 | spladepp | bge | qwen3_emb_4b
DATASET=musique               # trqa_test | neuclir | browsecomp_plus | ragtime | infoseek_hard | musique (wiki18_100w, also bamboogle's)
PART_ROWS=1500000             # dense retrievers: docs encoded per part, each appended to the index; empty = one pass
                              # (one pass keeps every embedding in RAM on 1 GPU: twice the index size)

case "$RETRIEVER" in
    bm25)              ARGS=() ;;
    spladepp|spladev3) ARGS=(--use_fp16 --max_length 256 --batch_size 512 --save_embedding) ;;
    # qwen3 embedding models (4B): max_length is auto-selected per dataset
    # (layout.DATASET_SPECS: browsecomp_plus 4096, neuclir/ragtime
    # 1024, trqa_test/infoseek_hard 512). batch_size is corpus-dependent (measured on H100, see
    # sizing notes above): long-doc corpora want a small batch (compute-bound);
    # short-doc corpora too (padding-bound, smaller batch = less wasted compute).
    qwen3_emb_*)
        case "$DATASET" in
            browsecomp_plus) ARGS=(--use_fp16 --batch_size 16 --faiss_type Flat --save_embedding) ;;
            *)               ARGS=(--use_fp16 --batch_size 32 --faiss_type Flat --save_embedding) ;;
        esac
        ;;
    *)                 ARGS=(--use_fp16 --max_length 512 --batch_size 512 --faiss_type Flat --save_embedding) ;;
esac

if [[ -z "$PART_ROWS" ]]; then
    python -m data_component.indexing.index_builder \
        --retriever "$RETRIEVER" \
        --dataset "$DATASET" \
        "${ARGS[@]}"
    exit
fi

# ── Build in parts ───────────────────────────────────────────────────────────
# Corpus rows are encoded PART_ROWS at a time and appended to INDEX.building, renamed to INDEX when it has every
# row.  Its own row count says where to go on, so do not change the retriever settings between two submissions.
set -euo pipefail
case "$RETRIEVER" in bm25|splade*) echo "PART_ROWS is for dense retrievers; empty it for $RETRIEVER" >&2; exit 1 ;; esac

{ read -r CORPUS; read -r INDEX_DIR; } < <(python - "$DATASET" <<'PY'
import sys
from data_component.layout import DATASET_SPECS, default_corpus_path, default_index_dir
dataset = sys.argv[1]
print(default_corpus_path(dataset, DATASET_SPECS[dataset].subset))
print(default_index_dir(dataset))
PY
)
STEM=$(basename "$CORPUS" .jsonl)
INDEX="$INDEX_DIR/${STEM}_${RETRIEVER}_Flat.index"
BUILDING="$INDEX.building"
WORK="$INDEX_DIR/_parts_${STEM}_${RETRIEVER}"
PART="$WORK/part.jsonl"
PART_INDEX="$WORK/part.index"

index_rows() {  # the rows of a Flat index (0 without a file)
    [[ -f "$1" ]] || { echo 0; return; }
    python -c 'import sys; from data_component.indexing.merge_flat_index import read_header
print(read_header(sys.argv[1], trailing_ok=True)["ntotal"])' "$1"
}

[[ ! -e "$INDEX" ]] || { echo "$INDEX exists; move it away to build it again" >&2; exit 1; }
mkdir -p "$WORK"
TOTAL=$(wc -l < "$CORPUS")
DONE=$(index_rows "$BUILDING")
echo "Corpus $CORPUS: $TOTAL docs, $DONE already in $BUILDING"

# Stop now rather than hours later when the project space cannot hold the rest (qwen3_emb_4b: 10240 bytes per doc).
if [[ "$RETRIEVER" == qwen3_emb_4b && "$INDEX_DIR" == /projects/0/* ]] && command -v prjspc-quota >/dev/null; then
    FREE=$(prjspc-quota "$(cut -d/ -f4 <<< "$INDEX_DIR")" \
        | sed -n 's/.*|TiB:quota=\([0-9.]*\),.*usage=\([0-9.]*\)%|.*/\1 \2/p' | awk '{printf "%d", $1 * 1024 * (1 - $2 / 100)}')
    NEED=$(( ((TOTAL - DONE + PART_ROWS) * 10240 >> 30) + 3 ))
    echo "Project space: ${FREE:-unknown} GiB free, $NEED GiB needed"
    [[ -z "$FREE" ]] || (( FREE >= NEED )) || { echo "Not enough project space; free $((NEED - FREE)) GiB first" >&2; exit 1; }
fi

while (( DONE < TOTAL )); do
    LAST=$(( DONE + PART_ROWS < TOTAL ? DONE + PART_ROWS : TOTAL ))
    echo "=== $(date '+%F %T')  docs $((DONE + 1)) to $LAST of $TOTAL ==="
    sed -n "$((DONE + 1)),${LAST}p;${LAST}q" "$CORPUS" > "$PART"
    # The last flags win: no copy of the embeddings, the index has them.
    python -m data_component.indexing.index_builder \
        --retriever "$RETRIEVER" \
        --dataset "$DATASET" \
        "${ARGS[@]}" \
        --corpus_path "$PART" --save_dir "$WORK" --index_path "$PART_INDEX" --save_embedding false
    ROWS=$(index_rows "$PART_INDEX")
    (( ROWS == LAST - DONE )) || { echo "part index has $ROWS rows, expected $((LAST - DONE))" >&2; exit 1; }
    if (( DONE == 0 )); then
        mv "$PART_INDEX" "$BUILDING"
    else
        python src/data_component/indexing/merge_flat_index.py \
            --out "$BUILDING" --index "$BUILDING:$DONE" --index "$PART_INDEX"
    fi
    DONE=$(index_rows "$BUILDING")
    (( DONE == LAST )) || { echo "$BUILDING has $DONE rows, expected $LAST" >&2; exit 1; }
    rm -f "$PART" "$PART_INDEX"
done

mv "$BUILDING" "$INDEX"
rmdir "$WORK"
echo "Finished: $INDEX ($DONE rows)"
