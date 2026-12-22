# Training

This file describes how the training data is made and how the belief model and the agent are trained on it. Three scripts in
`experiments/training/`, one stage per call each:

| Script | Stages | Settings | Code |
|---|---|---|---|
| `create_training_data.py` | `data_prepare`, `data_relevance`, `generate` | `experiments/configs/training_data.yaml` | `src/data_component/training_runs`, `src/data_component/training_datasets` |
| `train_belief_model.py` | `teacher`, `samples_prepare`, `sft`, `rl` | `experiments/configs/belief_training.yaml` | `src/training_component/belief_model` |
| `train_dra_model.py` | `teacher`, `samples_prepare`, `sft`, `rl` | `experiments/configs/dra_training.yaml` | `src/training_component/dra_model` |

The training data is common to every training pipeline: the training datasets with their train / val split, and the
frozen agents' generated runs on them. Belief model training reads it and adds what only it needs (the teacher's
beliefs, the samples). The sections below: the setup, the stages with their commands, then each stage in turn
(training datasets, trajectories, teacher beliefs, samples, SFT, RL), then how a trained model is evaluated (with
dra_inference, no stage). The belief model itself (its calls, prompts and
belief state) is described in `src/uncertainty_quantification/methods/belief_model/README.md`: the belief model is one
uncertainty quantification method (`--uq-method belief_model` of dra_inference), and the only one training trains.

**Train and val.** Every query of a training dataset is `train` (95%) or `val` (5%), set by `data_relevance`, so every
pipeline holds out the same queries. A pipeline trains on `train` in each of its phases: belief model training draws
both its SFT samples and its RL episodes from it (SFT: the queries the teacher ran on, imitating the teacher's
transitions; RL: every generated query, fitting the final score to the outcome; the inputs and targets differ, so a
query may serve both). `val` validates SFT and RL and is trained on by neither.

## Setup

The deep research agent is frozen; only the belief model is trained: SFT on a teacher's transitions, as Agent-BRACE
(arXiv 2605.11436), then outcome training (stage rl) with a Brier loss on the final score's word and a group policy
gradient on the sampled text. Agent-BRACE trains the belief module of an acting agent with per-step judge rewards, not
a predictor of the answer's correctness, so stage rl's reward, advantage and label loss are ours; its PPO clip is
Agent-BRACE's.

| | |
|---|---|
| Student | `qwen3.5_4b`, Qwen3.5-4B (`shared.belief_student` or `--belief-student`, a local base `--uq-model` of dra_inference), one model for every call |
| Teacher | `qwen3.8_27b` (`shared.belief_teacher` or `--belief-teacher`, a `--uq-model` of dra_inference) on `shared.teacher_backend` or `--teacher-backend` (`vllm`, the default, FP8 weights on the job's GPUs as the student's, or `api`, OpenRouter); its runs and prepared samples are labelled `{teacher}_{backend}`, e.g. `qwen3.8_27b_vllm` |
| Calls trained | belief init, update and final score, one model (SFT: the teacher's good update and score calls, the gold beliefs as init targets); belief init in the own-init RL run |
| Prompts | the inference prompts, built by the inference belief model itself |
| Training data | the train split of `infoseek_hard` and `frames` (multi_hop), `webshaper` and `openresearcher` (multi_clue), `trqa_wiki12_val` and `trqa_ecommerce_val` (multi_member), pooled; `trqa_ecommerce_val` needs the ecommerce corpus, added later, and is skipped (with a warning) until it is built |
| Agents | `--agent-model` (a comma list; default `oss_20b`; empty: `runs.agent_models` of the training data config, `oss_20b` and `glm`); sft and rl train on the agents stage samples_prepare took |
| RL reward | gate x Brier of the final score against the correctness of the agent's answer; no reward on belief transitions |

Every training call runs the inference `BeliefModel` (`uncertainty_quantification.methods.belief_model`, built by its
`build_belief_model`, as the uq method builds it) over a saved trajectory
(`src/training_component/belief_model/shared/chain.py`), driven as the uq stage drives it (reset, one `observe` per search
iteration, `finish_answer` on the saved reasoning and answer); only its LLM client is swapped. A replay client returns
the teacher's saved replies (SFT), a sampling client the student's replies (RL). The init source, the updater and the
final scorer each get their own view of that client, so every call is recorded with the kind of the component that
made it (the final update is an update call of step N + 1, the final score a score call of the same step). So the
prompts of training are the prompts of inference, and neither the belief model, the agents nor dra_inference has
training code.

## Stages

### Training data creation

`experiments/training/create_training_data.py --stage NAME`, one stage per call; settings in
`experiments/configs/training_data.yaml` (sections `runs`, `data`, `generate`); to change a setting, edit the YAML or
pass another file with `--config`. `--retriever` and `--agent-backend` overwrite `runs.retriever` and
`runs.agent_backend` (they name the runs stage generate makes), `--quiet` overwrites `generate.quiet`. Launchers:
`scripts/experiments/run_create_training_data_gpu.sh` (data_relevance, generate) and
`scripts/experiments/run_create_training_data_cpu.sh` (data_prepare, and data_relevance on api), as the dra_inference
ones: settings at the top (plain values, every flag), run directly from any folder (not through sbatch); the
script submits itself and runs from the repo root. GPU script: job name, time, GPUs, CPUs, memory and partition are its
`#SBATCH` lines, nothing in the script changes them; it stops when `--gpus` is too low: generate 1 (glm, oss_120b or
every agent: 2), data_relevance 1 for the fact LLM (frames, webshaper, openresearcher), else 0. CPU script: its
`#SBATCH` lines too, on staging.

| Stage | Does | Flags | Output |
|---|---|---|---|
| `data_prepare` | the questions of a training dataset worth its gold annotation: the source as loaded, then the checks (no LLM) | `--dataset` (required) | `data_raw/training_datasets_raw/{dataset}/` |
| `data_relevance` | the qrels, gold annotation and train / val split of the prepared questions (LLM calls: the fact LLM and the judge of the gold passages; none for the TRQA datasets) | `--dataset` (required), `--limit`, `--judge-model`, `--fact-model`, `--fact-backend` | `data/training_datasets/` (`queries/{dataset}.jsonl`, `qrels/{dataset}.txt`), build files in `data_raw/training_datasets_raw/{dataset}/` |
| `generate` | dra_inference `--stage generate` on a split for each agent (the frozen agents' trajectories and the judged correctness of their answers); then the run statistics | `--dataset`, `--subset` (required; train, val, or a comma list), `--agent-model`, `--limit`, `--retriever`, `--agent-backend`, `--quiet` | the runs (dra_inference layout, `run_outputs/{dataset}_{split}_{retriever}/`), `stats/` |

### Belief model training

`experiments/training/train_belief_model.py --stage NAME`, one stage per call; settings in
`experiments/configs/belief_training.yaml` (sections `shared`, `uq_stage`, `samples_prepare`, `sft`, `rl`). The
generated runs it reads (datasets, agents, retriever, agent backend, inference config) are not settings of that file:
they are the `runs` section of the training data config (`shared.training_data_config`), so stage generate and
training cannot disagree on them; `--retriever` and `--agent-backend` overwrite its keys. The flags `--belief-teacher`
(`shared.belief_teacher`), `--belief-student` (`shared.belief_student`), `--init-model` (`rl.init_model`) and `--beliefs` (`rl.beliefs`)
overwrite their YAML keys. The teacher's backend, passed to dra_inference as its hidden `uq_backend`:
`--teacher-backend` (`shared.teacher_backend`; stages teacher, samples_prepare, sft, rl: it labels the teacher's runs and prepared samples);
a flag left out keeps the YAML value.
Launchers: `scripts/experiments/run_train_belief_model_gpu.sh` (teacher, samples_prepare, sft, rl)
and `scripts/experiments/run_train_belief_model_cpu.sh` (teacher on api; samples_prepare, which reads the runs of `TEACHER_BACKEND`, default vllm, and calls no LLM once every gold belief is banked), as the data creation ones.
GPU script: resources from its `#SBATCH` lines, 1 GPU or more (sft: one GPU, one run per job, `LR`, `SEED`, `EPOCHS`;
rl: one rank per GPU, any of 1-4); sft takes ~2 h per epoch on all queries. CPU script: its `#SBATCH` lines too, on staging. Each stage gets only the flags it takes (the scripts' FLAGS
lists mirror STAGE_FLAGS of the Python script: keep them in step); the stages with `--quiet` always get it.

| Stage | Does | Flags | Output |
|---|---|---|---|
| `teacher` | dra_inference `--stage uq --uq-method belief_model,verbalized_confidence --uq-model {teacher}` on the train or val split for each agent: the val split in full, and the train queries that get SFT samples (`--limit`) | `--dataset`, `--subset` (required; train, val, or a comma list), `--agent-model`, `--limit`, `--belief-teacher`, `--teacher-backend` | the runs' `uq/belief_model/{teacher}_{backend}/`, `eval/metrics.md` |
| `samples_prepare` | what is trained on, per split: SFT samples (from the episodes the teacher ran on: its good calls with their buckets, balanced over the pooled datasets; the gold init) and RL episodes (every generated episode; the train set cut by length and y-balanced) (CPU; the teacher's LLM calls for the gold beliefs no uq run made: on `vllm` its server on the job's GPUs, started only when a belief never made is missing; one that failed for good is left out) | `--dataset` (comma list, pooled; default `runs.training_datasets`), `--subset` (train, val; default both), `--agent-model` (comma list, pooled; default `oss_20b`), `--belief-teacher`, `--teacher-backend` | `samples/{teacher}_{backend}/` |
| `sft` | one LoRA SFT run of the student on the prepared samples (one GPU), merged | `--lr`, `--seed`, `--epochs` (the run), `--fraction` (a shorter run on a share of the queries), `--patience` (early stopping), `--belief-student`, `--belief-teacher`, `--teacher-backend` (the prepared samples read) | `{student}/sft/runs/{run}/final`, `runs.json` |
| `rl` | Outcome training on belief chains of the prepared episodes (Brier loss on the final score's word, group policy gradient on the sampled text), a LoRA on `--init-model` (the base student, the default, or a finished SFT run of it), one rank per GPU (resumes) | `--belief-student`, `--init-model`, `--beliefs`, `--belief-teacher`, `--teacher-backend` (the prepared samples read) | from the base student `{student}/rl/final` or `{student}/rl_own_init/final`; from an SFT run `{student}/sft/runs/{run}/rl/final` or `.../rl_own_init/final` |

A stage refuses the flags it does not take. `--limit` means the next N prepared questions in `data_relevance` and the next N queries not done yet that the
dra_inference stage runs in `generate` and `teacher`. The queries dra_inference runs at once are its auto value (by backend and GPUs; see the inference README); the YAML keys `generate.workers` (training data config) and `uq_stage.workers` override it (`null` = auto), with no flag. `sft` and `rl` take no dataset or agent flag: they train on
the datasets and agents stage samples_prepare pooled, on the train split (val validates), from the prepared samples of the teacher `shared.belief_teacher`. `--subset` takes several splits, comma-separated like dra_inference's `--uq-method` (`--subset train,val`): the stage runs them in one job, one after the other in the given order, each with the same output as its own call; every split is checked before any runs. `--agent-model` takes several agents the same way (`--agent-model oss_20b,glm`; default `oss_20b`, empty: every agent of `runs.agent_models`): generate and teacher run each in turn, samples_prepare pools them.

A training dataset of `runs.training_datasets` that is not built yet (no `queries/{dataset}.jsonl`) does not stop a stage: generate and teacher skip it with a
warning, samples_prepare without `--dataset` leaves it out and records it (`not_built` and a warning per split of
`stats.json`), and sft and rl print the warning (and stop when it has been built since stage samples_prepare ran: run samples_prepare
again). data_prepare and data_relevance on it fail as long as its source or corpus is missing.

The stages samples_prepare, sft and rl write under `BELIEF_TRAINING_ROOT` (stage generate: its statistics, `stats/`) (`src/utils/models.py`:
`utils.paths.TRAINING_OUTPUT_ROOT`, in the project space as the trained models are large:
`/projects/0/prjs0834/heydars/DRA_training/belief_training`, moved with `DRA_TRAINING_OUTPUT_ROOT`;
`run_outputs/belief_training` links to it). The inference runs the stages generate and teacher make stay in
`run_outputs/`. The library caches (Hugging Face, vLLM, Triton) are in the project space too (`utils.paths`,
`scripts/_activate.sh`). The `final/` of each training run is served by dra_inference on local vLLM as a
`--uq-model` (`--uq-method belief_model`): `qwen3.5_4b_sft_{run}` (each finished SFT run, e.g.
`qwen3.5_4b_sft_lr0.0001_s0_ep5`; its last epoch: `qwen3.5_4b_sft_{run}_last`), `qwen3.5_4b_rl`, `qwen3.5_4b_rl_own_init` (RL from the base student), `qwen3.5_4b_sft_{run}_rl`, `qwen3.5_4b_sft_{run}_rl_own_init` (RL from an SFT run) (`utils.models.TRAINED_BELIEF_RUNS`, the
students in `STUDENT_BELIEF_MODELS`).

```bash
D=experiments/training/create_training_data.py
python $D --stage data_prepare --dataset infoseek_hard
python $D --stage data_relevance --dataset infoseek_hard --limit 500
python $D --stage data_prepare --dataset trqa_wiki12_val
python $D --stage data_relevance --dataset trqa_wiki12_val
python $D --stage data_prepare --dataset trqa_ecommerce_val     # once the ecommerce corpus is on disk
python $D --stage data_relevance --dataset trqa_ecommerce_val
python $D --stage generate --dataset infoseek_hard --subset train,val    # each split, each agent
python $D --stage generate --dataset infoseek_hard --subset train --limit 500   # the next 500 train queries

T=experiments/training/train_belief_model.py
python $T --stage teacher --dataset infoseek_hard --subset val            # the whole val split, each agent
python $T --stage teacher --dataset infoseek_hard --subset train --limit 500   # the next 500 train queries: they get SFT samples
python $T --stage samples_prepare --agent-model oss_20b,glm  # every built training dataset, both splits, both agents, pooled
python $T --stage sft --lr 1e-4 --seed 0 --epochs 5          # one run, one GPU (another run: other flags)
python $T --stage sft --lr 1e-4 --seed 0 --epochs 2 --fraction 0.25   # a shorter run on 25% of the queries: lr0.0001_s0_ep2_q25
python $T --stage sft --lr 1e-4 --seed 0 --epochs 5 --patience 1      # early stopping after 1 epoch without a gain: lr0.0001_s0_ep5_p1
python $T --stage rl                                          # from the base student, rl.beliefs gold: run rl, served as qwen3.5_4b_rl
python $T --stage rl --beliefs own                            # run rl_own_init
python $T --stage rl --init-model lr0.0001_s0_ep5             # from that SFT run: served as qwen3.5_4b_sft_lr0.0001_s0_ep5_rl
python $T --stage rl --init-model lr0.0001_s0_ep5 --beliefs own   # served as qwen3.5_4b_sft_lr0.0001_s0_ep5_rl_own_init
```

Evaluation runs dra_inference directly (see [Evaluating a trained model](#evaluating-a-trained-model)).

## Stages data_prepare and data_relevance: Training datasets

A training dataset is built in two stages, so the LLM calls are spent only on questions worth them.
`data_prepare` makes no LLM call: it writes the source as loaded to `data_raw/training_datasets_raw/{dataset}` (again only when the code that makes the
records changes: its hash is in `source.json`), then
runs the dataset's checks and writes the questions that pass to `data_raw/training_datasets_raw/{dataset}/prepared.jsonl`.
`data_relevance` finds the gold passages (qrels), writes the rows and splits the prepared questions, with the LLM calls that locate
the gold passages: the fact LLM (frames: the property of each gold page; webshaper: the gold pages of each fact;
openresearcher: the facts of the question and the answer with their gold pages;
`--fact-model`, a `--uq-model` of dra_inference, default `qwen3.8_27b`, on `--fact-backend`: `api` (default; OpenRouter,
its fp8 hosts) or `vllm` (its server on the job's GPUs, started only when there are facts to write and stopped
before the judge, so the job needs one H100 or two A100s); called as the uq backbone: reasoning off, the same
sampling, the uq calls' timeout on vLLM; each saved fact row records its route, and a rerun may switch the
backend but not the model) and the
judge of the gold passages (infoseek_hard, frames, webshaper, openresearcher; `--judge-model`, default `openrouter/openai/gpt-4o-mini`).
The TRQA datasets make no call (TRQA's qrels). The stage has no beliefs: the belief model makes its gold beliefs when it
first needs them, as at inference (see [Stage teacher](#stage-teacher-teacher-beliefs)). A rerun of `data_prepare`
costs nothing but the corpus reads. Each LLM phase shows a progress bar (on a terminal; off one, a line every 30 s)
with its outcomes and tokens, and the run ends with a summary: kept, dropped by reason, pending, the qrels count,
where the relevant passages of the gold pages come from (judged or chunk 1).

| Folder | File | Contents |
|---|---|---|
| `data_raw/training_datasets_raw/{dataset}` (build folder, one per dataset) | `questions.jsonl`, `source.json` | every question of the source in one record format (`training_datasets/pipeline/source.py`, loaded by `datasets/{dataset}/source.py`), nothing removed; where it comes from and the hash of the code that made the records (a change rebuilds them) |
| | `corpus_titles.jsonl`, `web_pages/` | caches: the chunk ids of each gold page title looked up in corpus_wiki; the web pages of webshaper (fetched) and openresearcher (the release's texts), and, in webshaper's folder, corpus_web, written from both (`web_pages/corpus_web.jsonl`), and `web_pages/corpus_web.json` (what corpus_web was last written from, so an unchanged build keeps it) |
| | `prepared.jsonl` | data_prepare: the questions that pass the checks, each record with its `features` (the chunk ids of its gold pages; infoseek_hard: depth, branching, nodes) |
| | `facts.jsonl`, `gold_passages.jsonl` | data_relevance memories: the fact LLM's saved facts (frames, webshaper, openresearcher: per question its facts with their pages), the judge's saved labels (and extracted values); a reply that cannot be read (not JSON, no label) is saved too and is final the second time (the LLMs answer at temperature 0): failed facts, judge label `NO-LABEL` (not relevant); an API error is not saved |
| | `gold_passages_report.jsonl` | data_relevance (the judged datasets: infoseek_hard, frames, webshaper, openresearcher), rewritten each run: per kept question its facts, their routed pages, relevant passages (label, extracted value) and YES-DIFFERENT passages, and the source of each gold page's relevant passages |
| | `stats.json`, `dropped.jsonl` | one section per stage (`prepare`: the funnel of the checks, `corpus`, `web`; `relevance`, `gold_passages`, `split`); the dropped questions with their stage, filter and reasons |
| `data/training_datasets` (shared by every training dataset, laid out like an inference dataset) | `queries/{dataset}.jsonl` | data_relevance: one row per query: the question and answer, its source, its split, its gold passages (see [Rows](#rows)) |
| | `qrels/{dataset}.txt` | data_relevance: the gold documents of each query (TREC qrels, binary for every dataset) |
| | `belief_bank/gold/{model}/{dataset}.jsonl` | the gold beliefs made from the annotation with the teacher's texts (stage teacher's uq runs, per query; stage samples_prepare for the RL episodes no teacher run reached) |
| | `belief_bank/silver/{model}/{dataset}.jsonl` | the extractor's silver beliefs (dra_inference with `--belief-source silver`, the default of `{student}_rl_own_init`) |

| Dataset | Questions | Corpus | Splits |
|---|---|---|---|
| `infoseek_hard` | InfoSeek-Hard | corpus_wiki_web (below) | train / val |
| `frames` | FRAMES (no tabular or post-processing questions) | corpus_wiki_web | train / val |
| `webshaper` | WebShaper | corpus_wiki_web | train / val |
| `openresearcher` | OpenResearcher Gold-Doc (MiroVerse Voyager1.0 + WebDancer) | corpus_wiki_web | train / val |
| `trqa_wiki12_val` | TRQA wiki1 + wiki2 validation | trqa_test's `wiki_partial` | train / val |
| `trqa_ecommerce_val` | TRQA ecommerce validation | trqa_test's `ecommerce` | train / val |

corpus_wiki_web is one corpus file, `DATA_ROOT/wiki_web/corpus/corpus_wiki_web.jsonl`, with its index in
`DATA_ROOT/wiki_web/indices/` (`corpus_wiki_web_qwen3_emb_4b_Flat.index`), like an inference dataset's
(`src/data_component/training_datasets/corpus/corpus_file.py`). Its rows: the original release's
`wiki-25-512.jsonl` (Wikipedia 2025 in chunks of 512 tokens), then corpus_web, WebShaper's web gold pages (a build
file of webshaper, `web_pages/corpus_web.jsonl` of its raw folder). Every id is a string. When corpus_web changes,
webshaper's data_prepare writes the corpus again and its index must be built again
(`index_builder.py --dataset infoseek_hard`); the dense retriever stops when the index and corpus row counts differ.

`data_relevance` is incremental, like dra_inference: `--limit N` processes the next N prepared questions not processed
yet, `--limit 0` processes none and rewrites the dataset files, no `--limit` processes all. It refuses a dataset whose
queries file holds a question the prepared file no longer has (data_prepare rerun with other checks): remove
`queries/{dataset}.jsonl`, `qrels/{dataset}.txt` and the `relevance` and `split` sections of `stats.json` first (the
LLM memories are reused).

```bash
python experiments/training/create_training_data.py --stage data_prepare --dataset infoseek_hard
python experiments/training/create_training_data.py --stage data_relevance --dataset infoseek_hard --limit 500
python experiments/training/create_training_data.py --stage data_prepare --dataset frames
python experiments/training/create_training_data.py --stage data_relevance --dataset frames --limit 30
python experiments/training/create_training_data.py --stage data_prepare --dataset webshaper
python experiments/training/create_training_data.py --stage data_relevance --dataset webshaper --limit 30
python experiments/training/create_training_data.py --stage data_prepare --dataset trqa_wiki12_val
python experiments/training/create_training_data.py --stage data_relevance --dataset trqa_wiki12_val
```

Checks of `data_prepare`, in order; a question is dropped at its first failed check (`dropped.jsonl`, stage
`prepare`, with the filter and the reasons):

| Dataset | Checks |
|---|---|
| every one | `duplicate` (a repeated question, its first row kept), `answer` (empty, or stated by the question as whole words; answers shorter than 4 characters or numeric are not looked for) |
| `infoseek_hard` | `hardness` (the tree's (depth, max branching) not in the hardness cells), `tree` (a node without an href, a repeated node id that cannot be resolved, a claim target not in the tree; an attribute node that reuses an entity node's id gets its own id, `{id}#{k}`, when each claim names one child with that id), `hop_named` (the question names an entity node with children), `pages` (a gold page not in corpus_wiki, or whose first chunk has no text), `claim_target` (see below) |
| `frames` | `reasoning_type` (tabular, post processing), `no_gold`, `links` (a link that is not a URL or not an English Wikipedia page), `pages` |
| `webshaper` | `no_gold`, `fetch` (a web gold page whose fetch may still succeed: pending, the next run fetches it again), `pages` (no gold page in the corpus; a page not found is left out, as WebShaper's links often no longer serve their page) |
| `openresearcher` | `eval_overlap` (a question of BrowseComp-Plus, trqa_test or another training dataset's source), `no_gold`, `pages` (no gold page in the corpus; a page not found is left out); the answer seen in its pages is a feature, not a check |
| `trqa_wiki12_val`, `trqa_ecommerce_val` | `ambiguous_id` (an id naming two questions in one TRQA split: both dropped), `test_overlap` (also a trqa_test question), `no_gold` (no relevant qrels), `pages` (a qrels document not in trqa_test's corpus, or without text) |

The splits `train` and `val` are views of split `all`: the queries loader reads `--subset train` as the rows with
`split` `train` and their qrels (`layout.is_split_view`), so dra_inference runs a split as on any dataset and its run
folders are named by the split. Every data_relevance run sets each row's `split`: every query of every dataset is
split with the shares of the `data.split` section of `experiments/configs/training_data.yaml`. The split is made
here, in the data creation, so every training pipeline holds out the same queries:

| Split | Queries | Used by (belief model training) |
|---|---|---|
| `train` | 95% | SFT samples (the queries stage teacher ran on) and RL episodes (every generated query) |
| `val` | 5% | sft: validation chains (the epoch merged) and loss; rl: validation; evaluation of the trained models; trained on by neither |

A query keeps the split it has in the queries file, so no query moves
when the dataset grows, and `--limit` on one split never reaches the queries of another. The new queries of a
run are taken in the order of a hash of their id (not the source order), and each goes to the split furthest below
its share, so the shares hold at every dataset size (40 queries: 38 train, 2 val). The
shares and per-split counts are recorded in the `split` section of `stats.json`; other shares are refused.

`--val-percent P` sets the shares (P% in `val`, the others in `train`; it overwrites `data.split`). On a dataset split
with other shares, only the queries one split has too many of move to the other, picked by the hash of their id, so a
smaller `val` is part of the old one. To re-split a dataset already built and move its generated runs along (no job of
the dataset running or waiting; the second command without `--apply` only lists what it would move):

```bash
python experiments/training/create_training_data.py --stage data_relevance --dataset frames --val-percent 5 --limit 0
python scripts/move_resplit_runs.py --dataset frames --backup-dir {folder} --apply
```

`move_resplit_runs.py` moves the files and summary lines of each moved query (trajectory, verdict, uq outputs) to the
run folder of its new split; then run `dra_inference --stage eval` on both splits (the saved verdicts are reused) and
stage samples_prepare again. Until then the training stages leave the moved queries out (`split_changed`).

One stage of a dataset runs at a time (`.build.lock` in its folder).
The datasets built before 2026-12-18 were split train / val (30 / 60 / 10): their sft and rl queries are now
train, their val queries stayed val (the files as they were: `data_raw/training_datasets_raw/_backup_sft_rl_val_split/`).

Classic QA sets (NQ, HotpotQA, 2WikiMultiHopQA, MuSiQue, TriviaQA) are not used for training: they need too little search (MuSiQue and Bamboogle are inference datasets only).

| Source | Questions | Gold pages / question | Gold pages: wiki / web | Question words | Answer words |
|---|---|---|---|---|---|
| InfoSeek-Hard | 18,110 | 3.9 | all wiki | 42 | 2.9 |

### infoseek_hard

The InfoSeek-Hard questions (`Lk123/InfoSeek`, `data/InfoSeek-Hard-18K.jsonl`, pinned), run over the corpus their
authors search (VectorSpaceLab/InfoSeek, `research/InfoSeek/rl/InfoSeek/Retrieve`): `wiki-25-512.jsonl` of
`Lk123/wiki-25-512` (pinned), Wikipedia 2025 split into chunks of 512 tokens, each chunk with its page title on the
first line. The first data_prepare downloads it (18.5 GB) and writes it into corpus_wiki_web, the download then
removed; a doc id is the chunk's `id` (its line, the row of the released index) as a string.

Hardness: of the 18,110 distinct questions, data_prepare keeps those whose research tree has a (depth, max branching)
cell of `datasets/infoseek_hard/prepare.py` `HARD_CELLS`: (6, 1) 304, (5, 1) 921, (5, 2) 675, (5, 3) 6, (4, 3) 1,106, (4, 4) 6,
(4, 5) 1, (3, 6) 2, (2, 6) 1, 3,022 in all. Depth counts the nodes of the longest root-to-leaf path, root included; branching is the most
children of one node. Both count every child: an entity clue (a node with its own page) or an attribute clue (entity
`None`, an exact fact of its parent). The trees have 4 to 6 nodes (48 have 7 or 8), so deep trees are chains and
wide trees are shallow; the cells are all the deep chains and every tree both deep and wide (depth 4 from branching 3). Every question of the
cells that passes the other checks is kept. The `prepare` section of `stats.json` counts each cell in the source,
once repeated questions are removed, and kept.

Claim targets: InfoSeek writes the claims of a node from the first 1024 tokens of its page, so each claim must be
found in the first two chunks of that page in corpus_wiki. An entity target is looked for by its names (the entity, the
title of its page, each without its disambiguation), an attribute target by every number of the claim (thousands
separators removed); a claim on an attribute without a number is not checked. Case, accents and punctuation are
ignored. A question with a claim not found is dropped (`claim_unreachable`, with the claim, the page and the names or
numbers tried); the `claims` counts of the `prepare` section give the claims checked per kind and the ones missed.

InfoSeek records each hop's gold page as a Wikipedia title (`href` of a research tree node), with no corpus id and no
position in the page. data_prepare matches each title exactly against the first line of every chunk (HTML entities
decoded, Unicode NFC, underscores as spaces, first letter upper case on both sides). InfoSeek's construction code
(`ConstructTreeData.py`) writes every claim from the first 1024 tokens of the page of the node it expands, so a claim
sits in chunk 1 or chunk 2 of that page, with no rule for which. One fact per claim (the claim with its node ids
written as entities, its value the target entity) is judged on chunks 1 and 2 of its page (`CHUNK_WINDOW` 2; see
[Gold passages](#gold-passages)): every chunk that states the claim (YES-SAME) is gold, and a page without one (a
page without claims too) gets chunk 1. A claim is judged only on its own page. The query's qrels (binary) are the
gold chunks of every gold page, so every gold page has at least one. A question with a gold page that is not in the corpus (renamed, redirected or missing in the 2025 dump) is
dropped by data_prepare (`page_not_in_corpus`). The titles looked up are kept in the raw folder's
`corpus_titles.jsonl`, so data_prepare reads the corpus once, and only when it has new titles. The `corpus` section of `stats.json` records the
corpus revision (another revision is refused) and the titles found; the `gold_passages` section the judge's
counts, as for frames and webshaper (see [Gold passages](#gold-passages)).

### frames

The FRAMES questions (`google/frames-benchmark`, `test.tsv`, pinned) without the tabular and post-processing ones
(tables are stripped from corpus_wiki; post-processing failures are not research failures), over corpus_wiki. A
question is kept when every gold page is an English Wikipedia page found in the corpus by its title, as in
infoseek_hard. An LLM (`--fact-model`) writes one or more facts per gold page from the question, the answer and
the page titles: the entity is the page title, the property is what the question needs from the page. When the
question or the answer states the value, the LLM copies it (kept only when found there, else dropped) and the judge
checks it; otherwise the value is unknown (FRAMES does not say which page states which value, its answers are often
computed) and the judge extracts it.
Each fact is judged on the first chunks of its page, as many as the p95 page length of the gold pages (`WINDOW_QUANTILE`
0.95; 30 chunks on the current prepared file); see
[Gold passages](#gold-passages) for the relevant passages and the chunk-1 fallback. The queries are split like every dataset's;
frames is multi-hop; its gold beliefs are written from its facts (see [Rows](#rows)).

### webshaper

The WebShaper questions (`Alibaba-NLP/WebShaper`, pinned). Its English Wikipedia gold pages are found in corpus_wiki
by title; its other gold pages (web pages, other-language Wikipedia pages) are fetched, live or else from the
Wayback Machine snapshot closest to 2025-06-01 (`data.web`; the User-Agent needs a contact, `DRA_CONTACT` in `.env`),
and cut like corpus_wiki into corpus_web (passages of at most 512 tokens of the
Qwen3.5-4B tokenizer, whole sentences, the page title on the first line, ids `web_<url hash>_<k>`). corpus_web holds
only WebShaper's gold pages (no web filler, no hard negatives): a web passage is always some question's gold page.
corpus_web is written into corpus_wiki_web after the wiki rows only when `data.web.write_corpus: true` (see above); otherwise data_prepare warns when corpus_wiki_web's web rows (recorded in the sidecar `corpus_wiki_web.web.json`) are not corpus_web's. A rewrite means rebuilding the whole index (no incremental mode), so finish the fetches first, run one data_prepare with `write_corpus: true`, then set it back to false. The fetches are data_prepare's (kept in the raw folder's
`web_pages/`). A page not found or not fetched has no passages; a question without any page in the corpus is dropped
(`page_not_in_corpus`); a page whose fetch failed transiently is fetched again by the next data_prepare runs (3
fetches in all), its question pending until then. `data.web.refetch_failed: true` fetches every failed page once
more in the next data_prepare run (then set it back to false); a page fetched since keeps its passages. Each triple
of the formalization is one fact, written by code in TRQA's form `the [p] of [e] is [v]` with nothing the dataset
does not state: a constant or the answer is written out (a known value, checked by the judge); a variable object is an
unknown value (extracted by the judge), and so is a constant holding a variable, its known part written out and the
variable a blank (`[German school and ___]`, `partial_value`; a plain blank when the known part has no content word);
a variable subject is described by its one most specific other triple whose
other term is known ("the entity whose [took place on] is [16 August 1986]", "the entity that is the [written by] of
[Carolina Sonnet]"; its type in place of "entity" when a type triple gives one: "the book whose ..."), else "an
entity". An identity triple (a variable, a copula such as "has name" or "is", the answer) makes the variable the answer
everywhere and is no fact; a type triple ("is a book") is no fact either, only a part of descriptions; a repeated
triple counts once; a triple that is not three terms is skipped, and so is one with a variable or a constant inside its
predicate (`term_in_predicate`) and one with no known term (an unnamed subject and an unknown value, which any passage
on the property would fit). A question left without any fact is dropped (`no_facts`, no LLM call). One LLM call per question
only maps each fact to the gold pages likely to state it, from the pages' titles (a web page by its fetched title);
this routing never names an entity or a value. See [Gold passages](#gold-passages) for the routing safeguards, the
relevant passages and the chunk-1 fallback.

### openresearcher

The MiroVerse Voyager1.0 and WebDancer questions of OpenResearcher's Gold-Doc release, with the pages their MiroVerse
trajectory scraped (`datasets/openresearcher/source.py`). Its gold pages are search hits for the question with its
answer and the pages the release's agent read: English Wikipedia pages by title in corpus_wiki, the others from the
text the release holds (no fetch) in corpus_web. An answer that is a whole `\boxed{...}` loses the wrapper. data_prepare
drops a question without any gold page in the corpus; whether the answer is in its pages is a feature only
(`answer_seen`), since many answers are a sentence or more or derived from the pages, and `answer_words` (the
answer's word count) goes into its annotation line, so a later split can keep the short answers. One LLM call per
question (`datasets/openresearcher/prompts/facts_*.txt`) writes the facts the question and the answer state, a value
only as the question or the answer states it (else extracted by the judge), and maps each to the gold pages likely to
state it, from their titles (an untitled web page by its address). Its facts are judged on the first 39 passages of
their pages (the p90 page length, `WINDOW_QUANTILE` 0.9: its pages include long PDFs and books), a fact without a page
on every page and a page without a fact on every fact, and `MIN_VERIFIED_SHARE` is 0.3, as for webshaper.

### Gold passages

The gold passages of infoseek_hard, frames, webshaper and openresearcher come from an LLM judge (`--judge-model`, default
gpt-4o-mini at temperature 0, as TRQA): one call per (fact, passage) pair, the fact as an entity (a name, or a
description), optionally a property, and a statement whose last bracketed part is the value (no brackets: the whole
statement is the value). A fact holds only what the dataset states. A fact with a known value
gets TRQA's property check (mahta-r/total-recall-qa): YES-SAME (the passage states the fact's value for the entity),
YES-DIFFERENT (another value), NO-RELATED (no value, on the fact's topic) or NO-UNRELATED. A fact with an unknown value
(its statement has a blank) gets the fill variant of the same prompt: the judge writes the value the passage states,
`YES-[value]` (label `VALUE`, the value saved), else NO-RELATED or NO-UNRELATED. A passage is relevant for YES-SAME or VALUE;
every other label is not. The qrels are binary for every dataset. The gold pages are given by the dataset; the facts
only help locate their relevant passages, and every gold page ends with at least one relevant passage. A fact is
judged on the first passages of its pages: infoseek_hard its first 2 (`CHUNK_WINDOW`), frames and webshaper as many as
the p95 page length of their gold pages and openresearcher the p90 (`WINDOW_QUANTILE`; the long web pages are books or
reports); a one-passage page is judged too (`facts_not_judged` counts the facts left without a judged pair: no routed
page in the corpus). On webshaper and openresearcher a fact without a page is
judged on every page, and a page no fact maps to is judged on every fact. A Wikipedia gold page without a judged
relevant passage gets its first passage (`chunk_1`, or `one_chunk` for a one-passage page); a web page gets none
(`empty_web` when its fetch landed on a site's home page, else `not_found`). A question left with no relevant passage
is dropped (`no_gold_passage`). On frames, webshaper and openresearcher a question is also dropped when none of its gold pages has a
judged relevant passage (`no_judged_page`), or when too few of its gold pages in the corpus have a verified one,
judged or the passage of a one-passage Wikipedia page (`few_verified_pages`, `MIN_VERIFIED_SHARE`: frames 0.5,
webshaper 0.3, as WebShaper's pages are those its question builder visited, not only those the question needs,
openresearcher 0.3); an
`empty_web` page is not counted (a failed fetch, as a page lost at data_prepare) and a `chunk_1` lead is a qrel but
not verified. The `gold_passages` section of `stats.json` counts the pages per
source (`pages`: `judged`, `one_chunk`, `chunk_1`, `empty_web`, `not_found`) and the questions without a judged page
(`questions_without_judged`), the facts with a known or unknown value, the routing safeguards used,
the distinct values extracted per fact (`extracted`) and per webshaper variable (`variables`), and the facts with a
YES-DIFFERENT passage; `gold_passages_report.jsonl` holds the details per question. The judged pairs are kept in `gold_passages.jsonl` (another judge or prompts are
refused); a pair without a label is judged again by the next data_relevance run, its question left unprocessed until then;
a pair whose passage is not in the corpus gets `MISSING` (not relevant, not saved). The
prompts are `training_datasets/gold_passages/prompts/judge_fact_passage_*.txt` (one system template, its check and
fill variants, the user prompt); the facts' prompts `datasets/{frames,webshaper}/prompts/facts_*.txt`
(the retry note `RETRY_NOTE` in `gold_passages/facts.py`).

### trqa_wiki12_val, trqa_ecommerce_val

The TRQA datasets are built from the validation files of TRQA's release as downloaded (`DATA_ROOT/trqa_raw`:
queries, intermediate info, qrels): trqa_wiki12_val merges wiki1 and wiki2, trqa_ecommerce_val takes ecommerce. A
query becomes one row of `queries/{dataset}.jsonl` and its members (values and documents), `property` (the label) and
`aggregation` one line of `annotations/{dataset}.jsonl`; the qrels are TRQA's. Both search trqa_test's corpus
(`wiki_partial`, `ecommerce`). The shared code is `training_datasets/datasets/trqa_val/`; `annotation/trqa_files.annotation_line`
also writes trqa_test's annotations (`src/data_component/trqa_test/build_trqa_test.py`), so the gold beliefs
of training and inference are made from the same lines (`trqa_gold.MemberGoldBeliefs`; the member beliefs are
given, the belief model adds the query's qualifiers to the property and the aggregate, `fact_gold.member_beliefs`). The members are named by
the page titles of their documents (HTML entities unescaped), so trqa_ecommerce_val needs the ecommerce corpus on disk.
The aliases of trqa_wiki12_val's members (Wikipedia redirects, Wikidata names), read by the belief init's entity
precision / recall (`evaluation/uq/belief_model/init.py`), are in trqa_test's `annotations/entity_aliases.json`,
built from `trqa_raw` (test and validation) by `src/data_component/trqa_test/build_entity_aliases.py`, so
they need no build of the dataset; trqa_ecommerce_val is synthetic and has none.

Left out of trqa_wiki12_val by data_prepare: the one query whose text is also a TRQA test query, and the 14 wiki2 ids that each name two
different questions (28 queries). 1,145 queries remain (91 wiki1, 1,054 wiki2), all with qrels: 343 sft, 687 rl
and 115 val. `--limit N` adds the next N prepared queries not yet in the dataset
(file order, wiki1 then wiki2). The `relevance` section of `stats.json` records the queries processed and remaining.
Its rows have the keys of the other training datasets' (source `trqa_wiki1` / `trqa_wiki2`; trqa_ecommerce_val:
`trqa_ecommerce`).

### Rows

Each training dataset has one row per query (`data_component/annotation/rows.py`): the question, its answer, its
split and its gold passages. The rows hold no beliefs: the belief model's gold beliefs are made by stage teacher, as
trqa_test's at inference (`gold_beliefs: annotation`, `belief_choice: true`; silver beliefs are the init on the question
alone). On infoseek_hard and frames (multi-hop) and webshaper (multi-clue) the teacher writes them from the query's
facts (`uncertainty_quantification/methods/belief_model/init/fact_gold.py`) with the belief init prompt of the shape: the query and its facts
in (the shape's `---*_with_facts---` sections of `prompts/belief_init/<shape>.txt`), the beliefs as the init writes them,
in the query's words, out.
The answer, every fact value and every bracketed fact subject the query does not name are hidden: a belief refers to
the belief that finds one by its id ("the person who became the chairman of B3 in 1949"); a list that states one, or
breaks the layout or the order (or a reply that is not JSON), is asked again in the same conversation with what the
checks found (`prompts/belief_init/retry.txt`), up to 5 retries; rejected every time, it fails for good (banked as final
with its rejected replies) and the query gets silver beliefs. A final failure banked with fewer calls is asked again,
and stage teacher runs again the queries it saved on silver beliefs whose gold beliefs can now be had. On the TRQA datasets one belief
per member of the annotation line, then the aggregate, with the teacher's texts
(`uncertainty_quantification/methods/belief_model/init/trqa_gold.py`, as trqa_test's). Every row has the same keys whatever the
source; what the source does not state is an empty value (`[]` or `null`), never a missing key.

Query row: `id`, `source`, `split`, `text` (the question), `answer`, `doc_ids` (the qrels, binary), `members`
(multi-member queries: `entity`, `value`, `doc_ids`; a member named by the Wikipedia title of its first document,
"San Fernando, La Union", not TRQA's label "San Fernando"), `entity_names` (InfoSeek: every entity of the tree;
TRQA: the members and their labels), `property` and `aggregation` (multi-member queries). The query shape is the
dataset's (`layout.DATASET_SPECS`), not the row's. The prepared records keep their source structure (InfoSeek's
tree, WebShaper's formalization, data_prepare's `annotation`); data_relevance uses it only to find the facts.

The `split` section of `stats.json` counts the queries per split and source.


## Stage generate: Trajectories

Stage generate (`create_training_data.py`) runs dra_inference `--stage generate` on each split of a training dataset given (`--subset train | val`, or a comma list, in order) for
each agent of `--agent-model` (a comma list; empty: `runs.agent_models`), as a child process with the inference config
(`runs.inference_config`): the agent's trajectories, and the evaluation of its answers
(`eval/generation/accuracy.jsonl`, the correctness y of training). Settings: `generate.workers` (`null` = auto), `quiet`.

The stage resumes, and `--limit N` caps the queries it runs (the next N not generated yet, so the train split is
generated in steps). The runs are dra_inference's
(`{output}/{dataset}_{split}_{retriever}/{agent}_{backend}_{model}/`). The belief does not change what the agent does,
so the documents and agent turns of every step are fixed, and the student's chains are run over the saved
trajectories in belief model training. The runs are common to every training pipeline: nothing in them is the belief model's.

**Episodes** (`src/data_component/training_runs/runs.py`; with their gold beliefs: `src/training_component/belief_model/shared/runs.py`). An episode is a finished query of a run with a judged answer (a query whose judge failed is
left out) and a final answer; belief model training adds its gold beliefs (`runs.read_gold_rows`: the teacher's banked ones, see stages teacher and samples_prepare): its search
iterations and the
answer turn's reasoning and answer as the uq stage reads them (`uncertainty_quantification.shared.read_saved_query`), y, its gold beliefs, and the run's corpus,
retriever and passage cut. Documents are read from the corpus by id, as in the uq stage.

**Statistics** (`src/data_component/training_runs/stats.py`), printed and written to `stats/{dataset}_{split}_{retriever}_{agent}_{backend}.json`: episodes
and the queries left out (gold beliefs not counted: they are banked by belief model training's stages teacher and samples_prepare), the agent's accuracy, the search iterations with a document per episode (mean, median,
90th percentile, max; they set `samples_prepare.rl_max_chain_steps`).

## Stage teacher: Teacher beliefs

Stage teacher runs dra_inference `--stage uq --uq-method belief_model,verbalized_confidence --uq-model {teacher}` (`shared.belief_teacher` or `--belief-teacher`) on the
`train` or `val` split (`--subset`, or a comma list) for each agent, over the generated trajectories: the
teacher's beliefs in the run's `uq/belief_model/{teacher}_{backend}/` (the SFT samples of stage samples_prepare), then their evaluation in the run's `eval/metrics.md`
(`uq_method` `belief_model/{teacher}_{backend}`: the teacher's s_T against y, the baseline of the trained model), next to the agent's
verbalized confidence (`uq_method` `verbalized_confidence`, no LLM call; `shared/inference.py` `BASELINE_UQ_METHODS`). Training
trains the belief model (`UQ_METHOD`) and reads its files only. The uq stage gets `--belief-source gold`: the teacher starts
from the gold beliefs, as every training chain does. It runs only on the queries whose annotation has facts (`runs.gold_annotated`,
passed as `--query-ids-file`): a query without them would run on silver beliefs, which no training stage uses; the stage prints
how many it leaves out. Only finished trajectories get beliefs; the stage prints how many
queries have none yet. The stage resumes (a query saved on silver beliefs whose gold beliefs can now be had is run
again), and `--limit N` caps the queries it runs (the next N not done yet). The train queries the teacher ran on are
the ones with SFT samples, so `--limit` on the train split sets how many (the RL episodes need no teacher run, only
its gold beliefs); run it on the whole val split. Settings:
`uq_stage.workers` (`null` = auto), `quiet`. On `vllm` (the default) the teacher's server takes
the job's GPUs, except with `$UQ_VLLM_API_BASE` set: the teacher is the server there and none is started (stage samples_prepare too);
on `api` the stage needs no GPU (the documents are read from the corpus by id).

Each query's gold beliefs are made inside the uq stage, right before its updates, and banked in
`data/training_datasets/belief_bank/gold/{model}/{dataset}.jsonl` ({model}: the teacher's bank id; read from there by the next run): on infoseek_hard, frames, webshaper and openresearcher written from their facts (see [Rows](#rows)); on the TRQA datasets written from each query's members as
facts (`uncertainty_quantification/methods/belief_model/init/trqa_gold.py` `MemberGoldBeliefs`, as trqa_test's gold beliefs at inference). They are the gold beliefs of
training (SFT replay, the init samples' targets, RL from gold beliefs). `--limit N` makes at most N belief lists. The
gold beliefs of the episodes no teacher run reached are made by stage samples_prepare, for the RL episodes it keeps.
A query whose beliefs failed (a belief model call error) is asked again by the next run and left out of training until then; texts
that failed for good (a hidden name stated or a broken layout) are banked as failed: the query is left out of training.

## Stage samples_prepare: What is trained on

Stage samples_prepare decides what the training stages train on, on CPU, and writes it under `samples/{teacher}_{backend}/` (one folder
per teacher and backend) for every student. Input: `--dataset` (a comma list; default `runs.training_datasets`, a
dataset not built skipped with a warning; a listed one not built stops the stage), `--subset` (`train`, `val`,
a comma list; default both) and `--agent-model` (a comma list; default `oss_20b`; an agent without a run on a
split of a dataset stops the stage). **The datasets and agents of one call are pooled**: every balance runs over all of
them, so pass together the datasets and agents trained on together. The agents prepared are the ones stages sft and rl
train on. A split's episodes serve both phases: the SFT samples come from the episodes the teacher ran on (the others
are counted, `episodes_no_teacher_run`, `episodes_no_teacher_belief`), the RL episodes from every generated episode.
A progress bar counts the episodes replayed per split (off a terminal, a line every 10%). One file per split, so a call on one split keeps the other:

| File | Content |
|---|---|
| `sft_samples/train.jsonl`, `sft_samples/val.jsonl` | the SFT samples of the train and val splits (the split is the file's), one per line: `{task, bucket, dataset, qid, agent_model, step, y, system, user, completion}` (an init sample has no `agent_model`, `step`, `y`; a score sample also `wep`, `supported`); `system` is the id of its system prompt (`samples_prepare/sample_files.py`) |
| `sft_samples/train_system_prompts.json`, `sft_samples/val_system_prompts.json` | the system prompts of a split's samples, each once (one per call and shape): `{id: {task, datasets, text}}`, the id the first 16 hex characters of the text's sha256 |
| `rl_episodes/train.jsonl`, `rl_episodes/val.jsonl` | the RL episodes of the train and val splits (the split is the file's), one per line: `{dataset, agent_model, qid, y}`; they are not replayed (no teacher run needed on them) |
| `stats.json` | the teacher, the runs read (`retriever`, `agent_backend`) and per split (`splits.{split}`) its `datasets` and `agent_models`, the datasets skipped (`not_built`), the `samples_prepare` settings, the counts (`sft`, `rl`) and the warnings |

A call on other runs (retriever, agent backend) or another teacher starts the folder over. Each split's episodes are
read once, without beliefs. The RL train set is selected first (it needs no beliefs) and the episodes the teacher
ran on are picked for the SFT samples; then the stage makes, on
`samples_prepare.workers` threads, the teacher's beliefs no uq run made (`runs.bank_teacher_beliefs`; banked ones are read, so a
rerun makes only the missing ones; a query banked as failed is not asked again): the gold beliefs of the RL episodes kept (the train ones selected, every val one). Every
episode then takes its gold beliefs from the bank; one without them is left out (`episodes_no_gold_beliefs` in the
counts; the RL train set is balanced by y again, not refilled). Stage sft and stage rl read the files of
their teacher's folder, stop when the runs read or the teacher of `stats.json` are not the config's or the train split
was not prepared or was prepared on other datasets or agents than the val split, and record `stats.json` in their run's `config.json`; stage rl loads only the
trajectories of the episodes in `rl_episodes/`, and leaves out (and reports) an episode no longer in its run or judged
again since (another y). Run it again after more trajectories or teacher beliefs.

**SFT samples** (`samples_prepare/samples.py`): the teacher's good calls only, so the student learns the teacher's good
behavior and not its mistakes (some baselines beat the teacher). The teacher (`shared.belief_teacher` or
`--belief-teacher`; its stage teacher must have run) beliefs of each train and val episode it ran on are
replayed through the belief model on `samples_prepare.workers` threads: every call gets the teacher's saved reply, so its
prompt is rebuilt by the belief model itself. The replay is checked against the saved file (the same calls, the same belief after every step, the
same s_T); an episode that differs gives no sample. The replayed steps are labelled with the evidence uptake's labels
(`evaluation.uq.belief_model.step_labels`, the metric of the `belief update` group) against the dataset's qrels at the
run's `min_relevance_score`; the rules below keep the good calls, each with its `bucket` (the situation it shows).

| Task | Sample |
|---|---|
| update | each good update call (the final update too), judged on its own, and the teacher's reply |
| score | the final score call when its WEP fits y and the support of the final belief, and the teacher's reply |
| init | each query of the split's episodes (once, whatever its agents): the init prompt on the question (as at inference) and the query's gold beliefs (the beliefs every chain starts from), in the layout of the prompt's example; at most the prompt's cap of beliefs (`init_over_cap`) |

**Rules** (`samples_prepare/rules.py`), the same on the train and val sets, balance included (so the validation loss measures
the mix trained on):

1. **Clean call.** A call is a sample when its reply passed the format gate (update: parsed, no issue of
   `GATE_ISSUES`; score: parsed) and an update reply has no issue of `UNCLEAN_REPLY` (`core/issues.py`: an issue code
   corrected, or a flaw a training sample should not contain). An unclean reply is no sample (the belief carried on is
   the one the code fixed). The saved file keeps only a call's last reply, so a call whose reply came from
   a parse retry (answered to the retry prompt) gives no sample (`retried`).
2. **Good update.** A search iteration's update call is good when:

   | Step | Good when (bucket) | Drop reason |
   |---|---|---|
   | evidence (a new gold document) | s_t rises (`evidence_rise`), or s_{t-1} is already the top and s_t stays there (`evidence_at_top`) | `evidence_no_rise` |
   | no-evidence (new documents, none gold) | s_t does not rise (`noevidence_flat`, `noevidence_fall`) | `false_uptake` |
   | no new document | s_t stays as it was (`nonewdoc_flat`) | `no_new_doc_change` |

   The final update (on the answer turn's reasoning, no document) has rule 1 only (`final_update`).
3. **Each call on its own.** An update call whose reply failed the format gate (the belief missed that step) or
   rule 2 is no sample; the update calls after it are judged by their own rules, so the student learns the behavior
   (e.g. raise the status on a gold document) even from an input belief an earlier update got wrong.
4. **Good score.** `supported`: the final belief cites a gold document (last belief recall > 0, the `g_last` of the
   belief score evaluation). The band of the teacher's final WEP must fit; the score call is judged by this rule
   alone, whatever the update calls before it (it reads b_T and the answer, and the student meets imperfect beliefs
   at inference too):

   | Band | WEPs | Case | Drop reason |
   |---|---|---|---|
   | low | almost no chance, unknown, unlikely | not with a correct, supported answer (S1) | `low_correct` |
   | mid | possible | fits every case | |
   | high | probable, almost certain, certain | not with a wrong answer (S2), nor a correct one the belief does not support (S3) | `high_wrong`, `high_unsupported` |

   Bucket `score_{correct|wrong}_{high|mid|low}`.
5. **Neutral 50/50.** The neutral update samples (`noevidence_flat`, `nonewdoc_flat`) are cut at random to the number
   of the other update samples (`final_update`, one per episode, kept whole and out of the count), half from each
   neutral bucket (one short of its half: the other fills the rest), drawn one query at a time so no long trajectory
   fills a bucket. No threshold: the size follows from the data.
6. **Balance.** The larger y side of the score samples is cut at random to the size of the smaller one (one side
   empty: no score sample, a warning). Rules 5 and 6 are pooled over every dataset of the call (`shared.seed`).

`stats.json` counts every rule per split, in total and per dataset (`splits.{train,val}.sft.total`, `.by_dataset`): episodes by
outcome, `{bucket}_good` (before the balance), `{bucket}_balanced_out`, `{task}_samples` and
`{bucket}_samples` (kept), `{task}_{drop reason}` and `unclean_{code}`; set `sft.task_repeat` from them.

**RL episodes** (`samples_prepare/run.py`): every episode of the `train` split (train set) and of the `val` split (validation set),
whether the teacher ran on it or not (`splits.{train,val}.rl` of `stats.json`).
On the train set an episode with more search iterations with a document than `samples_prepare.rl_max_chain_steps` is left out
(not cut: the final score always reads a complete belief), then the larger y side, pooled over every dataset, is cut at
random to the size of the smaller one (one side empty: no episode, a warning). This selection runs before the gold
beliefs are made, so only the episodes kept get them; one whose gold beliefs fail is left out afterwards and not
replaced. The val set is not balanced. No teacher rule selects an episode (an RL episode needs no teacher run, only its gold beliefs).

## Stage sft: SFT

**Runs** (`sft/runs.py`, `sft/train.py`): one run per call, on one GPU (the first of the job), set by `--lr`, `--seed`
and `--epochs` (`sft.learning_rate` 1e-4, the usual LoRA rate, Agent-BRACE's full fine-tune: 2e-5; `sft.seed` 0;
`sft.num_epochs` 5), named `lr{lr}_s{seed}_ep{epochs}` (`lr0.0001_s0_ep5`; the epochs set the learning-rate schedule,
so they name the run), in `{student}/sft/runs/{run}/`. Another learning rate or seed is another call (another job).
`--fraction` (`sft.query_fraction`, 1 by default) makes a shorter run to try settings: it uses that share of the
queries of each dataset (rounded, at least one), in the train and the val set alike, a query with all its samples
(every task, step and agent), and its name ends with the share in percent (`lr0.0001_s0_ep2_q25`). The queries are
the first ones in a fixed order (a hash of `shared.seed`, the dataset and the query id), so those of a smaller share
are among those of a larger one and they do not depend on the learning rate or the seed; the prepared balances
(neutral updates, scores by y) then hold only roughly, and the validation losses compare between runs of the same
share only (the uq stage on the val split compares any runs). The time is about linear in the share.
`--patience N` (`sft.early_stopping_patience`, null by default: off) stops the run after N epochs in a row without a
better `sft.select_metric` (the learning-rate schedule still spans `--epochs`; the best epoch is merged either way;
without the metric it never stops early); its name ends with the patience (`lr0.0001_s0_ep5_p1`), so it is
another run than the one without early stopping (a done run keeps no checkpoint to go on from).
A finished run is not trained again; a stopped one (time limit) or a failed one (an error, a loss that is not finite:
marked `failed` with its error) resumes from its last finished epoch on the next call with the same flags. A run held
by another live job (a lock file in the run folder: the SLURM job, host and process; a lock whose process or job is
gone is taken over) stops the call. A run made with other settings or other prepared samples (its `config.json`
fingerprint: the student, the teacher, the sha256 of the sample files, the hyperparameters (the patience only when set; the selection metric and `val_max_episodes`, not the validation engine's GPU share), for a run on a share of the queries the sha256 of the queries picked, and with validation chains the sha256 of the val RL episodes and `rl.max_reply_tokens`) stops the stage before any training: remove its folder to train it again. Runs made before the validation chains (selected by the loss) therefore stop a call with the new defaults. `runs.json` lists every run of the student (settings, status, best
epoch, the selection metric and its value at the best and last epoch, the val AUROC and loss, hours, error).

**Progress lines** of a run: every `sft.logging_steps` steps the epoch, step and share of the run, this job's elapsed
time and ETA, the step's loss and its moving average, learning rate, gradient norm, tokens per second and peak memory;
a line per quarter of each validation and of each validation's chains; per validation the chains' metrics; per epoch
the losses and the selection metric (and whether it is the new best), then the checkpoint and, at the end, the merge,
each with its time.

**Training** (`sft/trainer.py`, `training_component/common/batching.py`): LoRA (r 64, alpha 128, dropout 0.05; attention, Gated DeltaNet and
MLP projections), `--epochs` epochs (5 by default; all trained, or fewer with `--patience`; the epoch best on
`sft.select_metric` is merged), 32 samples per optimizer step (`sft.global_batch_size`, as Agent-BRACE),
AdamW without weight decay, linear decay after a 3% warmup, gradient norm clipped at 1.0, bf16 (HF Trainer's defaults,
in a plain PyTorch loop). The loss is the cross entropy on the reply and the end-of-turn token (the token that closes
an assistant turn in the chat template, `<|im_end|>`), summed over the step's samples and divided by their reply
tokens (token mean); the prompt is the chat template the inference server builds (native reasoning off). Samples
longer than `shared.max_seq_len` are dropped (in the student's tokens, so here and not in stage samples_prepare). One model
learns the three tasks (each call has its own prompt, so no task tag): `sft.task_repeat` (`{task: n}`, default 1)
uses each train sample of a task n times per epoch; since the loss is a token mean, set it from the reply tokens per
task, not the sample counts: `{student}/sft/samples.json` (and the log) has them, written before the first run on every query trains
(changing `task_repeat` later changes the runs' fingerprint). The YAML sets `{init: 2, score: 4}`: at repeat 1
the replies of the qwen3.8_27b_vllm samples weigh update 93%, init 5%, score 2% of the loss; with it about 84%, 9%, 7%.

**GPU use.** A step's samples are split into micro-batches of at most `sft.max_tokens_per_micro_batch` tokens
(16384; null = `shared.max_seq_len`), longest first, one forward and backward pass each; the loss is the same however
they are split. By default (`sft.packing: false`) a micro-batch is padded rows of samples of similar length, without an
attention mask: the padding comes after every real token of a causal model, so the loss is that of the masked rows,
and the full-attention layers take sdpa's causal flash kernel. The LM head runs only at each row's reply tokens (the
vocabulary is ~250k). With `sft.packing: true` a micro-batch is one row of flattened samples: the position ids restart
at every sample, so attention stays within a sample, and the sequence bounds stop the Gated DeltaNet state at its end
(FLA's kernel); the short convolution before it is run once per sample (`batching.enable_packing`: transformers gives
the convolution no bounds, with the `causal_conv1d` kernel as with its torch fallback). A packed run first compares
the packed loss with one row per sample on a few samples and stops beyond 0.02 nats (and when no convolution could be
patched). `sft.gradient_checkpointing` is the share of the decoder layers whose activations are recomputed in the
backward pass (0-1, evenly spread; true = 1). Validation (no gradient) runs passes of `shared.max_seq_len` tokens.
Measured on one H100 (Qwen3.5-4B, LoRA r 64, 16-sample steps, 2026-12-17): every layer checkpointed at 32768
tokens 6.2k tokens/s, 32 GB (5.5k with the padding mask); half at 16384 7.1k tokens/s, 76 GB (the YAML's `null` picks
half on a GPU of 80 GB or more, every layer on a smaller one such as a 40 GB A100, not measured there); fewer
checkpointed layers or more tokens per pass run out of memory; packed ~2.1k tokens/s; validation ~20k tokens/s.

**Validation and outputs.** After every epoch the validation loss per task (token mean over its val samples) and
their mean (`val_mean_loss`, each task weighing the same), and the validation chains (below). The epoch best on
`sft.select_metric` (default `auroc`: the mean per-dataset AUROC of s_T of the validation chains; `val_mean_loss`: the
lowest loss; on a tie the lower Brier score of s_T wins, then the earlier epoch; without the metric: the last) is merged into `runs/{run}/final/`, its LoRA kept as `adapter/`. The last epoch trained is kept too: merged into
`runs/{run}/last/final/`, its LoRA as `last/adapter/` (when the last epoch is the best one, `last/` holds links to
`final/` and `adapter/`, not a second copy). Then the run is marked done. During the run
`checkpoints/` holds the latest epoch (adapter, optimizer, scheduler, random states) to resume from; it is removed once
the run is done (a job stopped before that merges again from it).

**Validation chains** (`shared/validation.py`), before training (epoch 0, the base student) and after every epoch:
on each val RL episode (the frozen agent's val trajectories; at most `sft.val_max_episodes`, a seeded pick, null = all,
0 = none; with `--fraction` the same share of each dataset's val queries) the student runs its own chain as at
inference: its init call, an update per search step, the final update and the final score, greedy, replies cut at
`rl.max_reply_tokens`. The chains run on a vLLM engine started for each validation with
`sft.val_vllm_gpu_memory_utilization` of the GPU (stage rl's engine settings), loaded with the epoch's merged weights
through CUDA IPC and shut down after it, so training keeps the whole GPU. A chain without s_T (no parsed final score,
an error) scores 0.5, the rule-based score too, so a broken chain counts against the epoch. Per validation, for s_T
and the rule-based score (`rule_`): AUROC (mean per dataset, per dataset, pooled with a bootstrap CI), Brier, ECE,
PRR@0.5, Kendall tau-b, PRR@0.5 with g_last and g_traj as the quality (the evaluation's belief score golds; 0 attached
gold documents for a chain with no final record); the evidence and false uptake of the updates (mean over queries);
the gate rate, the mean reward of the written word (stage rl's), chains with s_T, errors, mean steps, reply tokens
per call kind. `sft.select_metric` may name any of them (`shared/config.py` `SELECT_METRICS`). Stage rl validates with
the same module (the same episodes at the same cap, chains, rows, metrics and selection rule).

**Score check** (`sft/score_check.py`), before training (epoch 0) and after every epoch: on each val score sample whose
teacher reply writes a word, the student's distribution q over the 7 words where that reply writes it, read as stage
rl reads it (`shared/labels.py`), and its mean probability p = sum_k q_k p_k. Logged only: p against y (Brier, AUROC per dataset and their mean, pooled; mean p per outcome), the
expected Brier score (stage rl's label loss) and how often the most probable word is the teacher's.

Files: `metrics.json`: status, per epoch the train loss (and per task, `train_loss_by_task`), the validation loss per
task and per dataset and task (`val_loss_by_dataset`), the score check (`score_check`, with its seconds), tokens per
second and peak memory, the validation chains' metrics (`rollout`, with its seconds); the score check and the chains'
metrics before training (`score_check_start`, `rollout_start`), the selection metric, the best epoch, the samples, dropped
samples and reply tokens per task, the packing check, the wall time. `config.json`: the fingerprint, the settings, the
`stats.json` of stage samples_prepare. `train_log/steps.jsonl`: one row per logged step (step, epoch, loss and its moving average,
lr, gradient norm, tokens per second, the run's seconds so far), written as it trains. `train_log/val_scores.jsonl`:
one row per val score sample and check (epoch, dataset, qid, agent, y, q, the words' probability together, p, the
expected Brier score, the most probable and the teacher's word). `train_log/val_chains.jsonl`: one row per validation
chain and epoch (dataset, qid, agent, y, s_T and its word, the rule-based score, whether each was missing, gate,
error, steps, gold documents, evidence and false uptake, g_last, g_traj, calls and reply tokens per kind, beliefs,
final statuses, issues). `train_log/val_chain_samples.jsonl`: the first 8 chains of the seeded order in full at every
epoch. A resumed run drops the rows of `train_log/` after its checkpoint.

**Choosing a run.** Each finished run is served as `{student}_sft_{run}` (its best epoch) and `{student}_sft_{run}_last`
(its last epoch): compare the runs with dra_inference's uq stage on the
val split ([Evaluating a trained model](#evaluating-a-trained-model)) (s_T AUROC, the format failures, the component metrics), then start stage rl from one with
`--init-model {run}`. Without `--init-model` (or with the student's name) stage rl starts from the base student, so RL
alone and SFT then RL can be compared. The start names the RL run: `{student}/rl` (served as `{student}_rl`) from the
base student, `{student}/sft/runs/{run}/rl` (served as `{student}_sft_{run}_rl`) from an SFT run, and the same with
`rl_own_init`. Stage rl records its start model in its `config.json`.

## Stage rl: outcome training

Stage rl trains the student on the outcome y (the agent's answer is correct or not) with two losses in one update: a
supervised Brier loss on the final score's word, and a policy gradient on the text the student samples before it. This
section gives the chains, the word's distribution, the reward, the two losses, the GPU layout and the validation.

**Chains.** A chain is the inference belief model over one prepared RL episode with the student's sampled replies
(`rl/rollout.py`): from the gold beliefs (`rl.beliefs: gold`, run `rl`) or from the student's own init call
(`rl.beliefs: own`, run `rl_own_init`), one update call per search iteration with a passage, then the final score.
Each iteration draws `episodes_per_batch` episodes (16; a new shuffled order every epoch) and runs `group_size` chains
per episode (4, the group), all on the same fixed trajectory, at temperature 0.7. The chains of a group share one y, so
more episodes, not more chains, average the outcome noise out. All chains run at once, each in its own thread, on
vLLM's async engine: a chain's next call goes out as soon as its last reply is back (continuous batching, no waiting
for the other chains), and the call of the chain with the most search steps left goes first (vLLM priority
scheduling), so the longest chains, which bound the rollout's time, never queue behind short ones. Only a call's
final output is asked for (no output per token), with the log-probs of the sampling distribution (vLLM's
`processed_logprobs`: after the temperature, as the trainer computes them). The episodes are
stage samples_prepare's (`samples/{teacher}_{backend}/rl_episodes/{train,val}.jsonl`).

A rollout lasts as long as its longest chain, so three settings bound a chain. `samples_prepare.rl_max_chain_steps` (50) leaves
the longest episodes out of the train set. `rl.max_reply_tokens` (4096) cuts a sampled reply, in rollouts and in
validation: it is above every clean reply of the teacher (update: mean 434, p99 1474, max 3046 tokens), so it cuts
runaway replies only (the update call's own budget is 12288 tokens). With `rl.stop_failed_chains` (on) a training
chain stops at its first failed gate (a reply that does not parse, is cut off or has a gate issue): its reward is 0
already, so the calls after it would only cost time. Such a chain asks no parse retry, its calls up to the failed one
are trained by the policy gradient, and it has no final score (no label loss). Validation chains always run as at
inference (retries, every call).

**The word's distribution** (`shared/labels.py`). A final-score reply writes its reason, then its word:
`{"reason": "...", "wep": "<word>"}`. The word is not sampled for training. After the reply's own tokens up to the
word, the trainer scores the 7 words of the scale (one row per word; a word's log-probability is the sum over its
tokens, at temperature 1) and takes their softmax $q$. No word of the scale starts another, so the rows are disjoint
events. A reply that does not parse or was cut off has no distribution.

**Reward** (`shared/reward.py`). With $p_k$ the probability of word $k$ and $y$ the correctness of the agent's answer:

$$
R = g_{\mathrm{chain}} \sum_{k=1}^{7} q_k \left(1 - (p_k - y)^2\right)
$$

and $R = 0$ without a distribution. $g_{\mathrm{chain}}$ is Agent-BRACE's format gate over the chain's belief calls: 1
when every call parsed at its first attempt, was not cut off and has no issue of `GATE_ISSUES`, and the chain has
beliefs. $1 - \sum_k q_k (1 - (p_k - y)^2)$ is ConfTuner's tokenized Brier score (arXiv 2508.18847), a proper scoring
rule over the words.

**Label loss.** Every chain with a distribution minimizes $\sum_k q_k (p_k - y)^2$ at the word's position, by
backpropagation through the 7 rows. It is exact: every word gets a gradient on every chain, whichever word the reply
wrote, and no word has to be sampled to learn. The estimators outside the answering model in the literature are
trained this way (ConfTuner, Generalized Correctness Models); a policy gradient on a sampled word only moves the words
the student already samples (arXiv 2609.32470).

**Policy gradient** (`rl.train_belief_text`, on by default). The sampled text has no label, so it is trained by the
reward: every init and update call of chain $c$ (its first attempts: a parse retry answers another prompt) and its
final-score reply up to the word get the advantage $R_c - \mathrm{mean}\,R$ over the group's chains. With
`rl.text_calls_per_chain` only a random pick of that many init and update calls per chain is trained each iteration,
their advantage scaled by calls / picked: the same expected gradient for less compute (null: every call). Since the trajectory is the same for the whole group, differences in
reward come from the belief model only. The advantage is not divided by the group's standard deviation (standard GRPO
does): with a scoring-rule reward on a binary outcome that division weighs the correct and the wrong case by different,
policy-dependent factors and pushes toward overconfidence (arXiv 2508.11800); RLCR (arXiv 2507.16806) and Turtel et al.
(arXiv 2505.17989) train without it (Dr. GRPO, arXiv 2503.20783). A group whose rewards are all equal gives no policy
gradient; its label losses stay. With `train_belief_text: false` only the label loss is trained, on the chains the
student samples: the comparison that shows what the outcome adds to the belief text, and the run to start with (its
update costs about a tenth of the compute: the final-score calls only).

**GPUs** (`rl/loop.py`, `training_component/common/dist.py`). One process (rank) per GPU of the job (1 to 4), each with its own vLLM engine
(`vllm_gpu_memory_utilization` of the GPU, no sleep) and its own copy of the trainer; the standard colocated layout
(veRL's hybrid engine), synchronous and on-policy. Every rank draws the same episodes; they are dealt to the ranks by
their search steps so the ranks finish together, and a group stays on one rank (its advantages need no exchange). The
per-iteration batch is set over all GPUs, so the settings mean the same whatever the GPU count.

**Update** (`rl/trainer.py`): a fresh LoRA (`lora_r` 64, `lora_alpha` 128 on `sft.lora_target_modules`, no dropout) on
the start model, AdamW lr 1e-5 (LoRA RL and label-token tuning in the literature: 1e-6 to 3e-5), one epoch over the
batch in mini-batches of about `ppo_mini_batch_chains` chains over all GPUs (all the calls of a chain together). The
policy loss is the PPO clipped objective of Agent-BRACE's BeliefStateLMTrainer (clip 0.2, dual-clip 3.0, no critic, no
KL), summed over a call's tokens. The policy loss and the
label loss are both divided by the mini-batch's chains, so their sum is the gradient of the chains' mean expected
reward. The policy gradient sums over every sampled token of a chain and the label loss is one term per chain, so the
norms of the two gradients are logged apart (`pg_grad_norm`, `label_grad_norm`, before the clip);
`rl.label_loss_coef` (1.0) weighs the label loss's gradient. Forward passes take several calls at once (padded rows of similar length, `max_tokens_per_micro_batch` tokens,
the LM head on the reply tokens only, as stage sft); `log pi_old` is recomputed before the update (or vLLM's,
`use_rollout_log_probs`: one forward pass less, to set once `rollout_logprob_gap` is small on a GPU). The 7 rows of a word may fall in several forward passes: the loss's derivative by each row's
log-probability is taken first, without gradient, then each row is backpropagated with it. The LoRA gradients are
summed over the ranks, so the replicas take identical steps. After the update each rank writes the merged weights
(start + LoRA, bf16) into its own engine through vLLM's CUDA IPC weight transfer (same GPU, no disk).

**Validation**, before training and every `val_every` iterations: stage sft's validation chains
(`shared/validation.py`, the section above) on each rank's own engine: one greedy chain per val episode from the
student's own init call, as at inference (whatever `rl.beliefs`: a gold run is validated from its own beliefs too), on
at most `val_max_episodes` (120; the seeded pick of stage sft, so the same episodes at the same cap), dealt to the
ranks; the same rows (`train_log/validation_rows.jsonl`) and metrics (`validation.jsonl`), a chain without s_T scored
0.5. Each validation keeps its LoRA (`adapters/step_{n}/`); the one best on `rl.select_metric` (default `auroc`, the
mean per-dataset AUROC of s_T; any chain metric of `SELECT_METRICS`; on a tie the lower Brier score of s_T wins, then
the earlier one; the start model's, a zero LoRA at step 0, when none beats it) is merged into
`final/` at the end: the datasets' shares of correct answers differ, so the
pooled AUROC also pays for telling the datasets apart. With no val episodes (or
`val_max_episodes` 0), the last iteration's LoRA is merged.

**Resume.** Every `save_every` iterations (1: an iteration takes many minutes) `checkpoint/` holds the LoRA, the
optimizer, the episode sampler and the best validation; the next `--stage rl` (any GPU count) goes on from it, so a
run may span several 24 h jobs (the rows of `metrics.jsonl`, `validation.jsonl` and `train_log/` after the checkpoint are dropped). A run made with
other settings or episodes (`config.json`'s fingerprint) stops the stage: remove its folder. A finished run
(`status.json`) is not trained again.

Outputs: `metrics.jsonl` (one line per iteration: reward, gate rate, groups with spread, the words' distributions
(`label_mean_p` against `y_rate`, `label_entropy`, `label_ends`: the share on the two end words, `label_mass`: the
probability the student gives the 7 words together, `label_top`: how many distributions have each word on top), the
label loss, PPO statistics, the gradient's norm and those of its policy and label parts, the log-prob gap to vLLM,
entropy, the chains stopped at a failed gate, rollout / score / update / sync seconds, generated
tokens per second; from the chain rows: the reward's std, min and max, the mean absolute advantage, the reward and
`label_mean_p` per outcome (`_y1`, `_y0`), the reward per dataset, calls and reply tokens per call kind, beliefs per
chain, the share of each final belief status, the update calls' issues by code; the run's totals so far:
`chains_total`, `generated_tokens_total`, `elapsed_seconds` (every job's iterations, validations and checkpoints)),
`validation.jsonl` (one line per validation, also the Brier per dataset, mean s_T per outcome, `chains_total` and
`elapsed_seconds`), `train_log/` (`rl/chain_log.py`): `chains.jsonl` (one row per training chain: episode, rank and
group, reward, advantage, gate, error, q, p, the written word, s_T, calls and reply tokens per kind, prompt tokens,
truncated calls, beliefs, final statuses, issues), `validation_rows.jsonl` (one row per val chain and validation, the
same text fields), `validation_samples.jsonl` (the replies of the first 8 val episodes' chains at every validation),
`adapters/step_{n}/` (one per validation), `checkpoint/`, `status.json`, `final/`, `config.json`; `logs/rank{r}.log` of the
ranks after the first.

**Progress lines** (rank 0 in the job's log, the other ranks in theirs): a bar over the rank's chains of each rollout
and validation (off a terminal a line per quarter); per iteration one line: iteration and share, this job's
elapsed time and ETA, reward, gate rate, parsed final scores, groups with spread, the words' distribution (mean
probability against the share of correct answers, entropy, share on the two end words, probability of the 7 words
together), the label loss, trained calls, PPO KL, clip fraction, entropy, gradient norm (and those of its policy and
label parts), mean reply tokens, truncated share, chains stopped at a failed gate, chain errors, seconds of rollout / score / update / sync; per validation the mean per-dataset AUROC, each
dataset's and the pooled AUROC, Brier, reward and gate against the best so far; per checkpoint its time.

## Evaluating a trained model

Evaluation is no training stage: dra_inference's uq stage runs the belief model `M` over the saved trajectories of a
generated run (`uq/belief_model/{M}_{backend}_{source}/`), then adds its evaluation to the run's `eval/metrics.md` next to
the other uq runs (`uq_method` `belief_model/{M}_{backend}_{source}`). Add `verbalized_confidence` to `--uq-method` for the
agent's verbalized confidence as the baseline (no LLM call, skipped once done).

```bash
I=experiments/inference/dra_inference.py
python $I --stage uq --uq-method belief_model,verbalized_confidence --uq-model qwen3.5_4b_sft_lr0.0001_s0_ep5 \
    --dataset infoseek_hard --subset val --agent-model oss_20b          # each SFT run, on the val split
python $I --stage uq --uq-method belief_model,verbalized_confidence --uq-model qwen3.5_4b_rl --dataset browsecomp_plus
python $I --stage uq --uq-method belief_model,verbalized_confidence --uq-model qwen3.5_4b_rl_own_init --dataset trqa_test --subset wiki1
```

Or `scripts/experiments/run_dra_inference_gpu.sh` with `STAGE=uq`, `UQ_MODEL=M` and `BELIEF_SOURCE` empty. One dataset,
split and agent per call; the run must be generated (stage generate for the training datasets' splits, dra_inference
`--stage generate` for the test sets).

`M` is a trained model (`{student}_sft_{run}`, `{student}_rl`, `{student}_rl_own_init`, `{student}_sft_{run}_rl`,
`{student}_sft_{run}_rl_own_init`, `utils.models.TRAINED_BELIEF_RUNS`,
served from its checkpoint on local vLLM only) or a prompted baseline (`qwen3.5_4b` on vLLM only, `qwen3.5_9b`,
`qwen3.6_27b` and `qwen3.8_27b` on either backend). A trained model's default `--belief-source` is the beliefs it was
trained from (`utils.models.trained_belief_source`): gold for the SFT runs and the RL runs `rl`, silver for
the RL runs `rl_own_init`, whose own init call on the question is the silver extraction at inference. A given
`--belief-source` wins; the YAML's `belief_source` does not. The choice matters on trqa_test and the training datasets
only. The two sources are two uq runs side by side (the source ends the run's name), so one never replaces the other.
The datasets: the val splits and the test sets (BrowseComp-Plus, trqa_test, the report sets; multi_aspect queries are
not in the training data, multi_clue ones come from webshaper). Headline: s_T AUROC and Brier against y.

Not coded yet: the check that the final score uses the belief (s_T with and without the belief).

## Agent training

This section describes the training of the uncertainty-aware agent (`train_dra_model.py`): the agent, the stages, the
output, and what is checked. The belief model is frozen here and only the agent is trained. The code is
`src/training_component/dra_model`; what it shares with belief model training (student loading, batching, PPO, the rollout
engine, checkpoints, run files) is `src/training_component/common`.

### The agent

`belief_dra` (`src/deep_research_agents/agents/belief_dra.py`) thinks in the model's native reasoning, then writes one
`<search>` or `<answer>`. After every search it reads a `<tool_response>` user message with the passages
(`<observation>`) and the belief the frozen belief model holds at that step (`<belief_state>`: one statement per
belief, no number, no passage list). The first block follows the question. Without a belief model the same loop runs
with no block (the control).

| Name | Model | Role |
|---|---|---|
| `belief_dra_27b` | Qwen3.8-27B-FP8 | teacher (`shared.dra_teacher`, `--dra-teacher`) |
| `belief_dra_9b` | Qwen3.5-9B | student (`shared.dra_student`, `--dra-student`) |
| `belief_dra_9b_sft_{run}`, `..._last`, `..._rl` | a trained student | served from its `final/` |

In dra_inference: `--agent-model belief_dra_27b --belief-model qwen3.8_27b` (any `--uq-model` name, or `none`). The
belief model runs on `--uq-backend`; on vllm it is a server of its own beside the agent's, so the job needs two GPUs
or more. The run folder ends in `_belief-{model}_{backend}` or `_nobelief`. Beside the usual run files a run holds
`belief_live/{qid}.jsonl|md` (the belief records of the query) and `chat/{qid}.json` (the conversation as the model
read it, the SFT sample's source). The agent's beliefs are always made from the question (silver), never from gold
annotations.

### Stages

| Stage | What it does | Flags | Output |
|---|---|---|---|
| `teacher` | dra_inference `--stage generate` with the teacher agent and the belief model on each split | `--dataset`, `--subset` (required), `--limit`, `--retriever`, `--dra-teacher`, `--teacher-backend`, `--belief-model`, `--quiet` | the teacher's runs (dra_inference layout) |
| `samples_prepare` | keeps the teacher's conversations that pass the rules below, lists the RL questions | `--dataset` | `samples/{retriever}/{teacher}/sft_samples/{split}.jsonl`, `rl_questions/{split}.jsonl`, `stats.json` |
| `sft` | LoRA on the kept conversations, loss on the agent's turns only (reasoning and action); the epoch with the lowest validation loss is merged | `--lr`, `--seed`, `--epochs`, `--fraction`, `--patience` | `{student}/sft/runs/{run}/final/`, `last/final/` |
| `rl` | live rollouts of the student with the belief model, reward = judged correctness of the answer, advantage = reward minus the question's group mean, clipped PPO on a pick of each trajectory's turns; the validation with the best accuracy is merged | `--init-model` (required) | `{student}/sft/runs/{run}/rl/final/` |

A teacher conversation is dropped for the first reason that holds: `no_chat`, `forced` (ended by the turn cap or a
full context), `not_judged`, `wrong`, `invalid_turn`, `no_search`, `repeated_search`, `too_many_searches`
(`samples_prepare.max_searches`). `stats.json` counts each. A conversation longer than `shared.max_seq_len` tokens is
left out by stage sft, which prints the count.

`{teacher}` is `{dra_teacher}_{teacher_backend}_{belief label}`, e.g. `belief_dra_27b_vllm_qwen3.8_27b_vllm` or
`belief_dra_27b_vllm_nobelief`. The output root is `/projects/0/prjs0834/heydars/DRA_training/dra_training`, moved
with `DRA_AGENT_TRAINING_OUTPUT_ROOT`. The control is the same four stages with `--belief-model none`.

In RL a rollout that ends without an answer of its own (the turn cap, a full context) has reward 0. A turn without an
action (none written, or the turn cut off while thinking) is shown the invalid-action message and the rollout goes
on. A rollout that failed outside the policy (a belief call, the retriever) is left out of the update; in validation
it counts as wrong. The reward is the outcome alone for now; search-count and uncertainty terms are not written.

A rollout runs with dra_inference's caps: `rl.max_turns` null is the inference config's `max_iteration`,
`rl.max_turn_tokens` is 8192 (the agent's tokens per call), each turn stops at the agent's stop strings. The context
is `shared.max_seq_len` (32768), shorter than the inference server's 131072. Training rollouts sample at
`rl.temperature` with no top-p or top-k cut (the sampled log-probs are the policy's); validation samples as
dra_inference does (temperature 0.6, top-p 0.95, top-k 20), seeded per question, so the same draws repeat at every
validation. The belief model does not make its final update and final score in a rollout (no record is read).

```bash
python experiments/training/train_dra_model.py --stage teacher --dataset infoseek_hard --subset train,val --quiet
python experiments/training/train_dra_model.py --stage samples_prepare --dataset infoseek_hard
python experiments/training/train_dra_model.py --stage sft --lr 1e-4 --seed 0 --epochs 3
python experiments/training/train_dra_model.py --stage rl --init-model qwen3.8_27b_vllm_lr0.0001_s0_ep3
python experiments/inference/dra_inference.py --stage generate --agent-model belief_dra_9b_sft_qwen3.8_27b_vllm_lr0.0001_s0_ep3 --belief-model qwen3.8_27b --dataset infoseek_hard --subset val
```

### Status

Nothing of the agent's training has run on a GPU or against a real model. The values marked `(GPU: not checked)` in
the config are first choices.
