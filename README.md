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
| Instruction-tuned (Qwen3.6-35B-A3B, vLLM or API) | `react`, `selfask`, `searcho1`, `webweaver` |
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
├── uncertainty_quantification/  uncertainty methods (registry UQ_METHODS: 20 methods in 16 folders of methods/,
│                             e.g. methods/belief_model/ (beliefs, belief state, signals, judges),
│                             methods/verbalized_confidence/, methods/white_box/ (4 methods)); shared/ (the saved run)
├── training_component/       training of the students: common/ (student, batching, PPO, multi-GPU ranks, rollout
│                             engine, checkpoints, run files), belief_model/ (teacher runs, sample preparation, SFT and
│                             RL of the belief model; teacher and evaluation run dra_inference --stage uq), dra_model/
│                             (the same stages for the uncertainty-aware agent)
├── evaluation/               scoring of a run, one package per metrics.md group
├── data_component/           datasets on disk: layout, loaders, doc lookup, annotation rows; one folder per job:
│                             download/, trqa_test/, indexing/, training_datasets/ (dataset build stages),
│                             training_runs/ (generated runs, dra_inference --stage generate, their episodes)
└── utils/                    shared leaf helpers (imports no other package): paths, models, documents,
                              citations, JSON/JSONL I/O, YAML configs, progress bars, run_files/ (the run directory)
experiments/
├── inference/                dra_inference.py
├── training/                 create_training_data.py (the training data), train_belief_model.py (the belief model),
│                             train_dra_model.py (the uncertainty-aware agent)
└── configs/                  YAML defaults of every script
scripts/                      Slurm wrappers (run_*.sh)
data/                         belief banks ({dataset}/belief_bank/{kind}/{model}, training_datasets/belief_bank), the training
                              datasets (training_datasets/), and a copy of trqa_test without its corpus and
                              indices (trqa_test/)
data_raw/                     build files of the training datasets (training_datasets_raw/) and a copy of TRQA's
                              release (trqa_raw/)
```

## Installation

```bash
source scripts/_activate.sh
```

`scripts/_activate.sh` (sourced by every Slurm script) loads the modules, activates the venv
(`scripts/build_venv.sh`, `requirements.txt`) and puts `src/` on `PYTHONPATH`: the project is not pip-installed
(`pip install -e .` works too, through `pyproject.toml`, but is not needed). Three variables move where data is
read and written (`src/utils/paths.py`): `DRA_DATA_ROOT` (corpus + indices), `DRA_OUTPUT_ROOT` (run outputs,
default `run_outputs/` of the checkout) and `DRA_BELIEF_ROOT` (belief banks, default the repo's `data/`).
Precedence: a value in the environment (shell, sbatch `--export`) wins; else `scripts/_activate.sh` exports the
defaults of `DRA_DATA_ROOT` and `DRA_OUTPUT_ROOT`, so after sourcing it a `.env` value of those two is not read;
a `DRA_*` value in the project-root `.env` applies only to a variable still unset (`DRA_BELIEF_ROOT`, or any of
them when `_activate.sh` is not sourced); else the code default.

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
python src/data_component/download/download_datasets.py trqa --subset wiki1
python src/data_component/trqa_test/build_trqa_test.py
# The aliases of the gold entities of TRQA's wiki1 and wiki2 (test and validation, from trqa_raw: trqa_test and
# trqa_wiki12_val), for the belief init's entity precision / recall: Wikipedia redirects and Wikidata names, read
# from their APIs once (incremental) into trqa_test/annotations/entity_aliases.json.
python src/data_component/trqa_test/build_entity_aliases.py

# neuclir  (subset: news | technical; 2024 news also writes report nuggets)
python src/data_component/download/download_datasets.py neuclir --year 2024 --subset news

# ragtime  (2025; queries, qrels, nuggets, English corpus)
python src/data_component/download/download_datasets.py ragtime

# browsecomp_plus  (corpus only)
python src/data_component/download/download_datasets.py browsecomp_plus --skip-queries-qrels

# musique, bamboogle  (FlashRAG's release: MuSiQue's dev set and Bamboogle's test set, both as split test; the
# release files as downloaded into DATA_ROOT/flashrag_raw). Their shared corpus, FlashRAG's wiki18_100w (Wikipedia of
# December 2018 in passages of 100 words, about 21M), is written once into DATA_ROOT/wiki18/corpus. Then build
# musique's queries, qrels and annotations (one fact per hop of its question decomposition) in one run: each hop's
# supporting paragraph is mapped by rule onto the corpus passages of its page, a hop the rule leaves without a gold
# passage is read by an LLM judge (its labels are kept in src/data_component/flashrag/judge_labels.jsonl: with them
# the run makes no call and needs no API key), and a query is kept when at most one of its hops has no gold passage
# (2277 of 2417). The run's report (build_stats.json in DATA_ROOT/flashrag_raw/musique) has the mapping's quality.
# bamboogle has no qrels (its retrieval is not scored; every query is run) and no annotations (silver beliefs only).
python src/data_component/download/download_datasets.py musique
python src/data_component/download/download_datasets.py bamboogle --skip-corpus
python src/data_component/flashrag/build_musique.py
```

Canonical layout written under `$DRA_DATA_ROOT/<dataset>/` (`src/data_component/layout.py`):

```
queries/queries_{split}.jsonl     {"id","text","answer"?,"answer_aliases"?}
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
trqa_ecommerce_val search trqa_test's corpus; `wiki18/` holds `corpus/wiki18_100w.jsonl` and its indices, the corpus of
musique and bamboogle (`--dataset musique` builds its index); `musique/` adds `annotations/annotations_test.jsonl`.

### Build an index

```bash
python -m data_component.indexing.index_builder \
    --retriever qwen3_emb_4b --dataset browsecomp_plus \
    --use_fp16 --max_length 4096 --batch_size 16 --faiss_type Flat --save_embedding
```

On Slurm: `sbatch scripts/run_index_builder.sh` (sets per-retriever arguments automatically). Build defaults live in
`experiments/configs/index_build.yaml`. `--dataset infoseek_hard` (or frames, webshaper) builds the index of
corpus_wiki_web in `DATA_ROOT/wiki_web/indices` (about 115 GB for qwen3_emb_4b Flat). The index builder itself has
no incremental mode, and the dense retriever stops when the index rows and the corpus rows differ. corpus_wiki_web
is therefore not rewritten by default when WebShaper's web pages change: webshaper's data_prepare warns that it is
behind corpus_web, and `web.write_corpus: true` in the data section of the training config rewrites it.

After such a rewrite only the web rows (corpus_web, always last in corpus_wiki_web) need encoding:
`index_builder` with `--corpus_path` on corpus_web, then `src/data_component/indexing/merge_flat_index.py`
puts those vectors after the wiki rows of the existing Flat index by streaming bytes (the 115 GB index is never
loaded). Each part is `--index PATH` (all its rows) or `--index PATH:ROWS` (its first ROWS rows), in row order. Two
modes: copy (`--out` a new file, written through a temporary file; needs the space of the whole merged index) and
in place (`--out` the first part's PATH, given as `PATH:ROWS`; needs only the appended rows' space). In place, the
rows it drops are first written to `--backup` (a new Flat file), from which the old index can be restored by the
same command in reverse; a rerun of an interrupted merge finishes it. No search job may read the index while it is
merged in place. `--self-test` only checks both modes against faiss (every run does so first).

```bash
python src/data_component/indexing/merge_flat_index.py \
    --out corpus_wiki_web_qwen3_emb_4b_Flat.index --index corpus_wiki_web_qwen3_emb_4b_Flat.index:11215099 \
    --index NEW_WEB_ROWS.index --backup OLD_WEB_ROWS.index   # NEW_WEB_ROWS: the index built on corpus_web
```

To test a build, a small smoke index over gold and distractor passages checks entity recall:

```bash
python src/data_component/indexing/index_builder_test.py \
    --retriever bge --dataset neuclir --query-limit 20
```

## Next steps

- Run an agent with and without the belief model in inference time: [Link](experiments/inference/README.md)
- Train the belief model: [Link](experiments/training/README.md)
