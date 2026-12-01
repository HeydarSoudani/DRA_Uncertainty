# DRA Uncertainty

Uncertainty quantification for **Deep Research Agents (DRA)**: agentic retrieval-augmented models that iterate
*think → search → observe → answer/report* over a document index.

## Task

A deep research agent answers a request by searching many times before it writes its answer or report. It gives no
sign of how far its search has come or how much its final answer can be trusted. The goal of this project is an
uncertainty score for the agent, both during its search and for its final answer.

The project has two parts:

| Part | What it does | README |
|---|---|---|
| Inference | runs an agent on a dataset and saves its trajectories (`--stage generate`), runs uncertainty quantification methods over them (`--stage uq`: the belief model, the verbal confidence, ...), and evaluates retrieval, answers or reports, each method's uncertainty, the belief and the trajectory | [experiments/inference/README.md](experiments/inference/README.md) |
| Training | trains the belief model with the agent frozen: training datasets, teacher runs, SFT, then RL | [experiments/training/README.md](experiments/training/README.md) |

## Supported agents, datasets and retrievers

**Agents** (the LLM is picked automatically per agent, `src/utils/models.py`):

| Family | Agents |
|---|---|
| Instruction-tuned (API) | `react`, `selfask`, `searcho1` (claude-sonnet-4-6); `webweaver` (qwen3.6-35b-a3b) |
| RL-trained (vLLM) | `searchr1`, `research`, `stepsearch`, `drtulu`, `glm`, `oss_20b`, `oss_120b`, `tongyi`, `cpm_explore` |
| Report (vLLM) | `cpm_report` |

**Datasets:** `trqa_test` (TRQA test: Wikipedia / e-commerce), `neuclir` (news + technical, 2022–2024), `browsecomp_plus`,
`ragtime` (multilingual news, 2025).

**Retrievers:** `bm25`, `spladepp`, `spladev3` (sparse); `bge`, `e5`, `dpr`, `contriever`,
`qwen3_emb_{0.6b,4b,8b}`, `agentir_4b` (dense); `rerank_l6`, `rerank_l12` (rerankers).

## Repository layout

```
src/
├── deep_research_agents/     agents and their prompts
├── searcher_component/       retrievers, rerankers, fusion
├── reasoner_component/       LLM generators (API, vLLM) + vLLM servers
├── pipeline/                 wiring of agent, searcher and the uq methods; multi-GPU workers
├── uncertainty_quantification/  uncertainty methods (registry UQ_METHODS): methods/belief_model/ (beliefs,
│                             belief state, signals, judges), methods/verbal/; shared/ (the saved run)
├── belief_model_training/    teacher runs, filtering, SFT and RL of the belief model (not yet adapted to the uq stage)
├── evaluation/               scoring of a run, one package per metrics.md group
├── indexing_corpus_dataset/  dataset download and index building
└── utils/                    shared leaf helpers (imports no other package): paths, models, documents,
                              citations, JSON/JSONL I/O, YAML configs, progress bars, run_files/ (the run directory)
experiments/
├── inference/                dra_inference.py
├── training/                 train_belief_model.py (the eight training stages)
└── configs/                  YAML defaults of every script
scripts/                      Slurm wrappers (run_*.sh)
data/                         belief banks ({dataset}/belief_bank, training_datasets/belief_bank), the training
                              datasets (training_datasets/), and a copy of trqa_test without its corpus and
                              indices (trqa_test/)
data_raw/                     build files of the training datasets (training_datasets_raw/) and a copy of TRQA's
                              release (trqa_raw/)
```

## Installation

```bash
pip install -e .
```

This registers all packages so imports resolve from any working directory. Set `DRA_DATA_ROOT` (corpus + indices),
`DRA_OUTPUT_ROOT` (run outputs) and `DRA_BELIEF_ROOT` (belief banks, default the repo's `data/`) to control
where data is read and written (`src/utils/paths.py`; they can also be set in the project-root `.env`). On Slurm, `scripts/_activate.sh` loads the modules, activates the venv and exports
these variables.

## Data and indices

Inference and training both read the datasets and indices built here.

### Download datasets

```bash
# trqa  (subset: wiki1 | wiki2 | ecommerce): the release into DATA_ROOT/trqa_raw, the corpus into
# DATA_ROOT/trqa_test/corpus; then build trqa_test (queries, qrels, annotations per subset) from trqa_raw.
# The intermediate info files (queries_{subset}_{split}_intermediate_info.jsonl) are not part of the download:
# copy them into trqa_raw/queries by hand (the downloader names each missing one; copies are in the repo's
# data_raw/trqa_raw/queries). --out-dir / --corpus-dir move the release and the corpus. A subset whose corpus is not
# on disk gets queries and qrels only (no annotations; the ecommerce corpus is not available yet).
python src/indexing_corpus_dataset/download/download_datasets.py trqa --subset wiki1
python src/indexing_corpus_dataset/trqa_test/build_trqa_test.py

# neuclir  (subset: news | technical; 2024 news also writes report nuggets)
python src/indexing_corpus_dataset/download/download_datasets.py neuclir --year 2024 --subset news

# ragtime  (2025; queries, qrels, nuggets, English corpus)
python src/indexing_corpus_dataset/download/download_datasets.py ragtime

# browsecomp_plus  (corpus only)
python src/indexing_corpus_dataset/download/download_datasets.py browsecomp_plus --skip-queries-qrels
```

Canonical layout written under `$DRA_DATA_ROOT/<dataset>/` (`src/indexing_corpus_dataset/shared/layout.py`):

```
queries/queries_{split}.jsonl     {"id","text","answer"?}
qrels/qrels_{split}.txt           TREC: qid 0 docid rel
nuggets/nuggets_{split}.jsonl     {"id","nuggets":[{"id","question","answers","importance","support_docs"}]}
corpus/{name}.jsonl               {"id","contents"}
indices/                          the indices built from the corpus
```

Exceptions: `trqa_raw/` holds TRQA's release as downloaded (`queries_{subset}_{test|validation}.jsonl`, their
`_intermediate_info.jsonl`, `qrels_{subset}_{test|validation}.txt`), the input of the TRQA builds only;
`trqa_test/` uses the subset as the split and adds `annotations/annotations_{subset}.jsonl`; `wiki_web/` holds
`corpus/corpus_wiki_web.jsonl` (InfoSeek's wiki-25-512, then WebShaper's web gold pages) and its indices, the
corpus of infoseek_hard, frames and webshaper, whose queries and qrels are in the repo's
`data/training_datasets/` (see [training](experiments/training/README.md)); trqa_wiki12_val and
trqa_ecommerce_val search trqa_test's corpus.

### Build an index

```bash
python -m indexing_corpus_dataset.indexing.index_builder \
    --retriever qwen3_emb_4b --dataset browsecomp_plus \
    --use_fp16 --max_length 4096 --batch_size 16 --faiss_type Flat --save_embedding
```

On Slurm: `sbatch scripts/run_index_builder.sh` (sets per-retriever arguments automatically). Build defaults live in
`experiments/configs/index_build.yaml`. `--dataset infoseek_hard` (or frames, webshaper) builds the index of
corpus_wiki_web in `DATA_ROOT/wiki_web/indices` (about 115 GB for qwen3_emb_4b Flat). The index builder has no
incremental mode: any change of the corpus rows means encoding every row again, and the dense retriever stops when
the index rows and the corpus rows differ. corpus_wiki_web is therefore not rewritten by default when WebShaper's
web pages change: webshaper's data_prepare warns that it is behind corpus_web, and `web.write_corpus: true` in the
data section of the training config rewrites it.

To test a build, a small smoke index over gold and distractor passages checks entity recall:

```bash
python src/indexing_corpus_dataset/indexing/index_builder_test.py \
    --retriever bge --dataset neuclir --query-limit 20
```

## Next steps

- Run an agent with and without the belief model in inference time: [Link](experiments/inference/README.md)
- Train the belief model: [Link](experiments/training/README.md)
