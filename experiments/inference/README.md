# Inference

`dra_inference.py` runs one deep research agent over one dataset split and saves every step (the generate stage),
runs uncertainty quantification methods over the saved trajectories (the uq stage) and evaluates the run. This README
covers how to run it, the uncertainty methods (the belief model in detail), how runs are evaluated, and the output files. Datasets and indices must be built first
(see the [root README](../../README.md#data-and-indices)).

## Contents

- [Running](#running)
- [Uncertainty quantification methods](#uncertainty-quantification-methods)
- [Belief model](#belief-model)
  - [Beliefs](#beliefs)
  - [Belief update](#belief-update)
- [Evaluation](#evaluation)
  - [Report evaluation (Auto-ARGUE)](#report-evaluation-auto-argue)
- [Output format](#output-format)

## Running

On Slurm, edit the settings at the top of the wrapper (`DATASET` / `SUBSET` / `RETRIEVER` / `AGENT_MODEL` / `STAGE` /
`UQ_METHOD` ...; plain values, the environment does not override them) and run it directly, from any folder
(not through `sbatch`): outside a job it submits itself. The job name, time, GPUs, CPUs, memory and
partition are the wrapper's `#SBATCH` lines, which nothing in the script changes; it only stops when `--gpus` is too low for the
settings (each method's backend: [uq model backends](#uq-model-backends-vllm-and-api)). It runs from the repo root
(inside a job, e.g. an interactive node, it runs in place on that job's resources):

```bash
bash scripts/experiments/run_dra_inference_gpu.sh   # the GPUs to set in #SBATCH --gpus, by the settings:
#   STAGE=generate AGENT_BACKEND=vllm         1+ H100s: agent server + retriever (oss_20b fits one; glm, oss_120b want 2+)
#   STAGE=generate AGENT_BACKEND=api          1 H100 (the retriever's)
#   STAGE=uq UQ_METHOD=verbalized_confidence  no GPU; also rupa, p_true, dog on api: CPU and OpenRouter methods
#   STAGE=uq UQ_METHOD=tracer                 1 H100: tracer, tracer_text, saup or a sampling method
#   STAGE=uq UQ_METHOD=belief_model,crg       1+ H100s: the uq model's vLLM server
#   STAGE=eval                                no GPU (run_dra_inference_cpu.sh)
bash scripts/experiments/run_dra_inference_cpu.sh   # uq (every LLM on OpenRouter) and eval, on staging: ~7 GB per CPU
```

Underlying command:

```bash
python experiments/inference/dra_inference.py \
    --dataset browsecomp_plus \
    --retriever qwen3_emb_4b \
    --agent-model glm \
    --agent-backend vllm \
    --stage all
```

| Flag | Values |
|---|---|
| `--dataset`, `--subset` | `trqa_test` (`wiki1` / `wiki2` / `ecommerce`), `neuclir` (`news` / `technical`), `browsecomp_plus`, `ragtime`, the training datasets `infoseek_hard`, `frames`, `webshaper`, `trqa_wiki12_val`, `trqa_ecommerce_val` (the split: `train` / `val` / `all`); unset subset = the dataset's default; another subset of trqa_test or a training dataset stops the run, as does a missing queries file, or (stage generate) a missing corpus or index |
| `--retriever` | must have an index built for the dataset |
| `--agent-model` | the agent; its LLM is picked automatically (`src/utils/models.py`) |
| `--stage` | `generate`, `uq`, `eval`, `all` (default); see below |
| `--uq-method` | the uncertainty methods of the uq stage, comma-separated, run in order (default `belief_model`); see [Uncertainty quantification methods](#uncertainty-quantification-methods) |
| `--uq-model` | the LLM of the methods that call one, one of `UQ_MODEL_ROUTES` (`src/utils/models.py`): `qwen3.5_4b`, `qwen3.5_9b`, `qwen3.6_27b`, `qwen3.8_27b` (default), the trained belief models; see [uq model backends](#uq-model-backends-vllm-and-api) |
| `--belief-source` | `gold` or `silver` beliefs of the belief model (trqa_test and the training datasets) |
| `--agent-backend` | `vllm` (default) or `api`: where `oss_20b`, `oss_120b` and `glm` run, the local vLLM server or OpenRouter (`OPENROUTER_API_KEY`); see [Agent backends](#agent-backends-vllm-and-api). Part of the run folder's name (`{agent}_{backend}_{model}`): the uq and eval stages of an API run need `--agent-backend api` too. `api` on an agent without an OpenRouter route stops; other agents run where they run |
| `--limit N` | each stage runs at most N queries |
| `--quiet` | minimal logs |

The resources are set from the job, not from flags: the job's GPUs decide the agent server's layout and the
retriever's place, and the threads are automatic. Queries at once (threads taking them from one queue):
generate 32 per copy of the local agent server at 48 GB or more of planned KV cache per copy, fewer in proportion
below (at least 8; `oss_20b` and `glm`: by the KV cache tokens the server reports), 16 for an API agent or an agent server this run did not start (one agent per thread, all sharing
one retriever, see [Generate stage: threads and GPUs](#generate-stage-threads-and-gpus)); uq, per method, 64 per copy
of the uq model's vLLM server (fewer when its KV cache is under 640k tokens: one per 10k, at least 8) and 16 with an OpenRouter one (`resolve_uq_workers`, `src/pipeline/uq_stage.py`); a
sampling method runs the generate stage's auto threads of its own layout (scaled by KV cache per agent copy it
started, 16 for an API agent or a reused server) divided by its 5 samples per query, at least 1.

Every other setting (top_k, rerankers, judges, eval k-values, ...) is in
`experiments/configs/dra_inference.yaml` and can be overridden with the matching `--flag`. Overrides kept for
experiments and debugging, not needed in normal runs: `--workers N` (queries at once, both stages; `0` = auto),
`--gpu-ids` (the generate stage's GPUs; default every visible one; an id not among the visible GPUs stops the run), `--agent-tp`, `--agent-dp` (the agent server's
GPUs per copy and copies), `--faiss-device cpu` (the dense index off the GPU). `agent_backend` in the YAML stops the
run: it is the `--agent-backend` flag.

### Agent backends: vLLM and API

Every agent sends the same requests on both backends (`--agent-backend`); only the endpoint differs
(`src/deep_research_agents/shared/endpoint.py`). An agent without an OpenRouter slug
(`experiments/configs/openrouter_registry.yaml`) runs on `vllm` only, and so does one whose requests use a vLLM-only
field (a stop string kept in the reply, a reply continued in place: the tag agents, DR-Tulu). `oss_20b`, `oss_120b` and
`glm` (`src/deep_research_agents/agents/base/chat_tool.py`):

- Both send one chat-completions request per turn: the same prompt, tools, history (the reasoning sent back as
  `reasoning`) and sampling (`AGENT_SAMPLING` in `src/utils/models.py`, the model cards' values, sent explicitly):
  gpt-oss temperature 1.0, top_p 1.0, reasoning effort high; GLM-4.7-Flash temperature 1.0, top_p 0.95, 4096 tokens
  per call, thinking on (`reasoning.enabled` on OpenRouter, `chat_template_kwargs.enable_thinking` on vLLM).
  `--llm-temperature` applies to no agent: each sends its own sampling settings.
- Checked 2026-12-05: the same history (a tool-call turn with its reasoning) gives the same prompt length on both
  backends (gpt-oss 188 / 499 tokens without / with the reasoning, GLM 209 / 522), so the reasoning of earlier turns
  reaches the model on both. The GLM server needs `--reasoning-parser glm47` (registry `reasoning_parser`): without
  it vLLM returns the thinking inside the text, where OpenRouter returns it apart.
- `api` (OpenRouter) is pinned to hosts serving the same weights (`AGENT_OPENROUTER_PROVIDER`, no fallback): gpt-oss
  on Parasail, AkashML, PrimeIntellect (fp4, as vLLM); GLM on Cloudflare (its only host). With `require_parameters`
  a host that would drop a parameter of the request (top_p, the reasoning effort, tools) is refused. The trajectory's
  meta line counts the calls per host of the query (`served_by`: `{host: count}`). The GLM vLLM server has the same
  131072-token context as that host.
- Each call's `max_tokens` is capped to what the context window leaves (the agent server's `max_model_len` in the
  registry, 131072, on both backends; the prompt estimated as the last reply's `prompt_tokens`, plus the messages
  after it at 3 characters per token, plus 512 tokens of margin). With less than 1024 tokens left, or a host's
  context-length error, the agent gives its forced answer. Only a full context forces the answer: any other API
  error (a server error after 3 retries of the same turn), 4 empty replies in a row (no reasoning, text or tool call)
  or a failed retrieval fails the query, which is not saved and runs again on resume. `cpm_explore` follows its
  original instead: a prompt past 110592 tokens has its history replaced by a summary, and any API error leaves the
  query unfinished.
- The run's `request_timeout` (default 300 s) is each agent request's timeout, longer for an agent whose calls write
  many tokens (the call's `max_tokens` at 25 tokens/s: `utils.models.agent_request_timeout`). A timeout, a lost
  connection, a rate limit or a server error is sent again 3 times, with a growing wait, before the query fails. The
  sampling uq methods' agents use the default 300 s (`run_config.json` does not record the setting).
- `vllm` also returns the logprobs of every generated token, reasoning included, with the 20 most likely tokens'
  (`AGENT_TOP_LOGPROBS`), saved per query in `logprobs/{qid}.npz` (`src/utils/run_files/logprobs.py`;
  vLLM's -9999 for a masked token, e.g. under the tool grammar, is saved and read as -inf);
  `build_agent(logprobs=False)` asks for none and writes no file (the sampling uq methods). The gpt-oss
  prompt states a date (`VLLM_SYSTEM_START_DATE`): the run's first day, kept on resume (`agent.prompt_date`).
- An agent without an OpenRouter route stops with `--agent-backend api` (no silent switch to vLLM).
- Every agent listed in `AGENT_SAMPLING` runs on its endpoint this way (`build_agent`, `src/pipeline/factories.py`):
  oss and glm through `ChatToolAgent`, any other agent through an `EndpointGenerator`
  (`src/deep_research_agents/shared/endpoint_generator.py`), the `complete()` interface it was written against, so
  its own loop is unchanged. Per agent in `src/utils/models.py`: `AGENT_SAMPLING` (every setting sent: temperature,
  top_p, stop, top_k, ...), `AGENT_MAX_TOKENS_PER_CALL` (a call that passes none), `AGENT_THINKING` (the thinking
  switch, else nothing sent), `AGENT_OPENROUTER_PROVIDER`, and its slug in `experiments/configs/openrouter_registry.yaml`.
  Every agent is listed.
- What the code cannot make equal, so compare backends knowing it: the API host's chat template, tool-call parser and
  weights (gpt-oss: the same fp4 weights; GLM on Cloudflare: precision not stated, bf16 on vLLM), and the date in the
  gpt-oss prompt (the run's first day on vLLM, the host's own date on the API).

`run_config.json` records what can change a result: the `environment` section (versions of vllm, oss-harmony (the Harmony parser),
torch, transformers, openai, faiss; the agent server's registry settings; the weights' revision) is checked on
resume like the agent section, and `generate_sessions` lists each session's GPUs (`gpu_ids`), server layout
(`agent_server`, `reranker_servers`, `agent_api_base` for a server of yours), retriever and its GPU
(`retriever_gpu`), the `faiss_device` asked for and where FAISS ran (`faiss`), and threads (`workers_requested` and
the threads run).

### Generate stage: threads and GPUs

The generate stage runs its queries in threads of one process (auto, or the `--workers` override). Each thread has its own agent (and LLM
client) and takes the next query when it is free; all threads share one search tool, its retriever loaded once. The
threads mostly wait for the agent's LLM, which serves their requests at once: a vLLM server batches them, the API
takes them in parallel. More threads than the server can hold in its KV cache only queue there.

GPUs (`src/pipeline/resources.py`, `plan_layout` in `src/reasoner_component/vllm_server/process.py`):

- A local agent's vLLM server (`--agent-backend vllm`) takes every GPU of the stage: copies of `--agent-tp` GPUs each
  (default: the smallest TP that holds the weights), as many as fit (`--agent-dp`, default), all behind one port (vLLM
  data parallel). Each copy accepts up to 64 sequences and caches prefixes (each step extends the previous context).
- The retriever's encoder and the rerankers that run in this process go on one GPU, with the GPU memory kept for
  them: per encoder `ENCODER_GPU_GB` (qwen3_emb_4b 12 GB, about 10 GB measured; qwen3_emb_8b 20; BERT-size encoders
  2 to 4; bm25 none) plus `RERANKER_GPU_GB` per in-process reranker (rankllama 16, monot5 2). In this order of
  preference:
  1. on the agent's last GPU, shared, when the weights still fit with their usual headroom (1.2x the weights, for
     an agent at least 24 GB of KV cache): every copy then runs with `gpu_memory_utilization` 0.95 minus that
     memory of the GPU (qwen3_emb_4b alone: 0.82 on a 94 GB H100, 0.65 on a 40 GB A100);
  2. on a GPU of its own with the flat dense index when the index does not fit beside the agent in 1 but fits that
     GPU, the agent is small (weights at most 20 GB, `RETRIEVER_GPU_AGENT_MAX_GB`: `oss_20b`, the 7-8B agents),
     there are several GPUs and `agent_dp` is not set: the agent's copies on the other GPUs (e.g. `oss_20b` on the
     61 GB TRQA wiki or 42 GB ragtime index with 2+ H100s). Measured 2026-12-06 (2 H100, vLLM 0.34, TRQA wiki2): a
     fully loaded `oss_20b` copy sends about 3.5 searches/s; FAISS on 16 CPU threads serves 8.6/s whatever the
     load, the index on a GPU 100-150/s; 128 queries took 11.1 min with 2 copies and FAISS on the CPU, 9.6 min with
     1 copy and the retriever's GPU. A large agent (`glm`, `oss_120b`, Tongyi) keeps its GPUs: it is held back by
     its KV cache and searches less (`glm` about 0.9/s);
  3. as 1 without the index (FAISS on the CPU);
  4. on a GPU of its own when there are several and the weights fit on the others (also when the GPU size is
     unknown);
  5. on the agent's last GPU, shared, with at least 8 GB of KV cache per copy (e.g. a 60 GB model on one H100);
  6. on the CPU otherwise (slow for a dense encoder).

  A model that does not fit the GPUs even with 8 GB of KV cache stops the run before its server starts (e.g.
  `oss_120b` or `glm` on one or two 40 GB A100s). Step 5 prints a warning: its small KV cache may preempt the
  threads' requests, more GPUs avoid it for an agent with a TP above 1 (`oss_20b` has none: only a larger GPU does).
  `qwen3.8_27b` and `qwen3.6_27b` as the uq model need one H100 or two A100s (TP 2): vLLM stops when its cache cannot
  hold one request of the 262144-token context (16 GB); the plan stops first, with the GPUs it needs. `bm25` needs no GPU. An API agent needs one GPU, the retriever's
  (`#SBATCH --gpus=1` in `scripts/experiments/run_dra_inference_gpu.sh`). A GPU that no server or retriever of the run uses
  gets a warning (it stays idle).
- The retriever and rerankers load while the vLLM servers start, unless they share a GPU with a starting server
  (then once it runs). `OSS_API_BASE` / `GLM_API_BASE` (`<AGENT>_API_BASE`) point the agent at a server of yours
  and start no agent server (every agent has its own variable). The agent servers run with
  `--generation-config vllm` (none of the model's own sampling defaults added, as on OpenRouter).
- Thread i sends every request to copy i mod copies of a data-parallel agent server this run started (header
  `X-data-parallel-rank`), so a query's turns reuse that copy's prefix cache.
- A flat dense index goes on the retriever's GPU when its vectors fit (`faiss_device: auto`; `cpu` keeps it off;
  `src/searcher_component/shared/gpu_flat_index.py`): next to the encoder in the free memory of a GPU no agent
  server uses (an API run, or a retriever GPU of its own), or on the GPU shared with the agent when the plan can keep
  room for them beside the agent's usual KV cache and the same agent copies (TP x DP) as without them (layout
  step 1: e.g. the 1 GB BrowseComp-Plus index beside `oss_20b`; not the 41 to 115 GB indexes of ragtime, TRQA and
  the training datasets, which get a GPU of their own with a small agent: layout step 2); both checked against the
  GPU's free memory once the servers run. Searched exactly in fp32. The 103 GB NeuCLIR news and 116 GB wiki_web
  (training datasets) indexes fit no 94 GB GPU in fp32: FAISS on the CPU, which caps the searches of every layout.
  Otherwise it stays on the CPU (memory-mapped), searched with every CPU of the job but
  2 in an API run (every CPU on a job of 8 or fewer) and half of them beside a vLLM server (`faiss_threads`,
  `src/pipeline/resources.py`; recorded in the session's `faiss_threads`), set once on the one thread that runs
  every FAISS call. The process's BLAS and torch CPU threads are capped at the same number.
- Queries of different threads are searched together (`src/searcher_component/shared/batched_search.py`): the
  encoder encodes the queries waiting together in one batch, then one search call takes them, at most 8 per FAISS
  call on the CPU (a flat index is scanned whole per call, and 8 queries cost about one: measured on the
  BrowseComp-Plus and the 60 GB TRQA wiki index; 16 per call is several times slower) and 64 on the GPU index. A
  query's scores in a batch can differ from its scores alone in the last float bits, so documents with almost equal
  scores can swap ranks (top 5 never changed: 256 BrowseComp-Plus queries, 32 TRQA queries). Equal scores are
  ordered by document id on both paths (k + 16 rows searched, then cut to k); k is capped at the index size. The
  rerankers run one query at a time. A retrieval error fails the query (not saved, run again on resume) instead of
  returning no documents.
- At the end of the stage the GPUs are released: the retriever's encoder, the in-process rerankers and the GPU index
  are dropped, and the servers this run started are stopped, with what is left of their process groups (only
  those); a server it reused, or one of yours, keeps running.
- Stopping: Ctrl-C starts no new query, lets the queries in flight end and saves them; a second Ctrl-C stops at
  once and saves none of them. SIGTERM (a job's end) stops the run's vLLM servers at once: the queries in flight are
  not saved. Unsaved queries run again on resume.
- `--stage all` stops at the uq stage when torch already runs in the process on a GPU other than the one the uq
  stage's plan gives the retriever (torch cannot leave it): run `--stage generate`, then `--stage uq`.

The layouts on Snellius (`plan_layout`, retriever `qwen3_emb_4b`):

| GPUs | `oss_20b`, TRQA / ragtime | `oss_20b`, BrowseComp-Plus | `oss_20b`, NeuCLIR / wiki_web | `oss_120b` | `glm` |
|---|---|---|---|---|---|
| 1 H100 (94 GB) | 1 copy, shared | 1 copy, shared, index on GPU | 1 copy, shared | 1 copy, shared (~14 GB KV) | 1 copy, shared (~17 GB KV) |
| 2 H100 | 1 copy + retriever GPU (index on it) | 2 copies, shared, index on GPU | 2 copies, shared | 1 copy (TP 2), shared | 1 copy (TP 2), shared |
| 3 H100 | 2 copies + retriever GPU | 3 copies, shared, index on GPU | 3 copies, shared | 1 copy (TP 2) + retriever GPU | 1 copy (TP 2) + retriever GPU |
| 4 H100 | 3 copies + retriever GPU | 4 copies, shared, index on GPU | 4 copies, shared | 2 copies (TP 2), shared | 2 copies (TP 2), shared |
| 1 A100 (40 GB) | 1 copy, shared (~13 GB KV planned, 10 GB real) | 1 copy, shared | 1 copy, shared | does not fit | does not fit |
| 4 A100 | 4 copies (TP 1), shared (~13 GB KV) | 4 copies, shared | 4 copies, shared | 1 copy (TP 4), shared | 1 copy (TP 4), shared |

"shared": the retriever on the agent's last GPU, FAISS on the CPU unless noted. `glm` on 2 H100 (TP 2, 0.82): 47 GB
of KV cache per GPU (906k tokens, 2026-12-06); at `agent_tp: 1` one GPU per copy holds only 25 GB (0.9), and the
copy is KV-bound (cache full, about 230 generated tok/s). Each H100 setup measured or derived from these runs:
`oss_20b` 1 GPU shared (measured), 2 GPUs 1 copy + retriever GPU (measured), 3 and 4 GPUs 2 and 3 copies + retriever
GPU (estimated); `glm` 2 GPUs TP 2 with 16 threads (measured), 4 GPUs 2 copies of TP 2 with 16 each (estimated).

Auto threads: 32 per copy at 48 GB or more of KV cache per copy as planned, scaled down below it (at least 8; e.g.
`oss_120b` on one H100 at about 14 GB), 16 for an API agent (not measured yet) or an agent server this run did not
start. An agent whose long contexts fill the cache sooner has `kv_tokens_per_thread` in its server spec
(`src/reasoner_component/vllm_server/registry.py`): its threads per copy are the KV cache in tokens, read from the
server's log (`GPU KV cache size: ... tokens`), over that, between 2 and 32. `glm` has it (55k): 16 per copy at
TP 2 (906k tokens), 9 at TP 1; `oss_20b` too (65k): 32 on an H100, 6 on a 40 GB A100 (421k tokens). Measured
2026-12-22 (1 A100, frames train): 9 threads filled the cache, prefix hits fell from 0.89 to 0.53 and generation from
~200 to ~20 tok/s, with 0 preemptions and the GPU at 100%. Measured 2026-12-06 (2 H100, TP 2, 64 queries): 32 threads filled the cache (requests
~47k tokens each, prefix hits 0.94 to 0.53, generation ~700 to ~130 tok/s), 16 threads took 22 min at ~450 tok/s
with the cache under 78%. `oss_20b` on TRQA wiki2, vLLM 0.34, active time (2026-12-06): 1 H100, 32 threads, 64 queries
7.4 min (812 tok/s); 2 H100, 1 copy + retriever GPU, 32 threads, 64 queries 4.8 min, 64 threads, 128 queries 9.6 min
(~1200 tok/s: one copy saturates its GPU; 32 or 64 threads give the same time per query). The last third of a
run has fewer than 8 queries left (the long ones set the end): more queries per run use the GPUs better.

The stages:

| `--stage` | Runs |
|---|---|
| `generate` | the agent on the queries without a finished trajectory, then the evaluation of the generation |
| `uq` | each method of `--uq-method` over the finished trajectories without a file of its own, then the evaluation of those runs |
| `eval` | the evaluation of everything, from the saved files |
| `all` | `generate`, then `uq`, then the evaluation of everything |

The agent runs once; any number of uncertainty methods (and LLMs of a method) can then run over the same
trajectories. The uq stage needs no agent, retriever or GPU (except the sampling methods below, and a `vllm/` uq model): it reads each search iteration's queries, the ids of the
documents the agent was shown and the agent's turn from `trajectory/{qid}.jsonl`, reads the documents' text from the
corpus by id for a method that reads them (this call's corpus of the run's dataset and split; `CorpusLookup`, shaped
as the run's retriever returns a document), and the answer as the agent returned it (`agent_generation` in the
trajectory's meta line; read by `src/uncertainty_quantification/shared/saved_query.py`, run by
`src/pipeline/uq_stage.py`). A method therefore reads what the agent read inside its loop.

The sampling methods (`self_consistency`, `reasoning_consistency`, `rrr_consistency`, `r2c`; ported from R2C's
code, `src/uncertainty_quantification/shared/resampling.py`) run the run's agent again, 5 times per query: from the
question, from a random search iteration of the saved trajectory, after the whole trajectory without tools (answer
turn only), or after one of R2C's actions on a random search iteration. The generation is not touched: its answer is
the one scored, by the share of the 5 new answers an LLM judge (`--uq-model`) finds equivalent to it. These methods
need what the generate stage needs for its agent and searcher: an agent that continues from a prefix (`oss_20b`,
`oss_120b`, `glm`) on the run's backend, the run's retriever and index (the same `--retriever`, `--dataset` and
`--index-dir`), laid out as in the generate stage (`plan_gpus`, `src/pipeline/resources.py`). An `api` run calls
OpenRouter (the API key; a GPU, when visible, serves the retriever); a `vllm` run needs a GPU job: the method starts
the agent's vLLM server (the run's prompt date) beside the retriever and stops it when it ends. The 5 samples of a
query go to one copy of a data-parallel server (they share the saved turns, so its prefix cache). The agent asks for
no logprobs. The flat index stays on the CPU when every generate session asked `faiss_device: cpu` (a session of an older run:
when FAISS ran on the CPU), else `auto`. For a `vllm` run the method's settings record this call's vLLM environment (versions, server
settings; the weights' revision is not compared), so a change runs it again; one that differs from the generation's
is printed. For an `api` run they record the agent's OpenRouter host pin as it is sent now.

```bash
python experiments/inference/dra_inference.py --dataset trqa_test --subset wiki2 --stage generate --limit 3
python experiments/inference/dra_inference.py --dataset trqa_test --subset wiki2 --stage uq --uq-method verbalized_confidence,belief_model
python experiments/inference/dra_inference.py --dataset trqa_test --subset wiki2 --stage eval
```

Every stage resumes: the generate stage skips the queries with a finished trajectory, the uq stage, per method,
those with a file of the method's current schema (an older one is made again). A query whose method failed for a
reason other than its own reply (an API or server error before any reply, an exception; not a reply that did not
parse) is not saved, so the next uq stage runs it again; the stage lists these queries at its end. Ctrl-C and
SIGTERM stop a uq method as they stop the generate stage (no new query; the queries in flight saved after one Ctrl-C,
none after a second one or SIGTERM). With
`--stage all --limit N`, each method takes the queries this call generated first. A generate stage whose `dataset`,
`agent` or `searcher` settings differ from the run's `run_config.json` is refused, so every trajectory of a directory
ran with the same settings; the uq and eval stages are refused when the `dataset` settings (split, query key,
relevance threshold) differ. The corpus path is recorded but not compared (a data root may move); a change is printed.

One generation, many uq runs: a run is one method, with its LLM on its backend for a method calling one
(`{method}/{model}_{backend}`, e.g. `belief_model/qwen3.8_27b_api`; `{method}` otherwise, e.g. `verbalized_confidence`;
the runs made before 2026-12-05 as `{method}/{model}`, all on the API, were renamed `{method}/{model}_api`). Each run has its own folder
`uq/{run}/` and its own entry in the `uq_methods` section of `run_config.json`, so running the uq stage with another
method, `--uq-model` or backend adds that run and keeps the others. A uq stage whose settings for a run (e.g. the belief source and cap)
differ from that run's saved entry removes that run's files only (`uq/{run}/`), then saves the new settings, and runs
every query again; copy them first to keep them. The evaluation reports every uq run of the run directory (see
Evaluation). Every method calling the LLM runs on its own backend (see [uq model backends](#uq-model-backends-vllm-and-api)).

### vLLM server ports

Each server has its own port (`src/reasoner_component/vllm_server/registry.py`, `job_port`): in a SLURM job a block of
16 ports of the job's own, 20000 + (`SLURM_JOB_ID` mod 798) x 16 + the server's offset (agent 0, judge 1, uq 2, the
reranker servers 3 and up), the same in every process of the job; without SLURM the fixed ports (agent 6008, judge
6009, uq 7010, rerankers 8000 and up). So two jobs on one node never share a server or its log
(`vllm_{port}_job{id}.log`). A taken port stops the run, unless `DRA_REUSE_VLLM=1` and the server there serves the
model: it is then used as it is and left running. `python -m reasoner_component.vllm_server list` shows the
registered servers with this job's ports. The vLLM rerankers (`rank1`, `qwen3_reranker`, `listwise`, `rank_r1`)
reach their server at its registry port; no reranker port is set anywhere else, so a reranker served by hand on
another port is not reachable.

## uq model backends (vllm and api)

`--uq-model` names only the model; each method picks its backend (`method_route` in
`src/uncertainty_quantification/shared/uq_llm.py`, `UQMethod.uq_backend`), by its load:

| methods | backend | resources |
|---|---|---|
| `verbalized_confidence`, `sp`, `perplexity`, `mte`, `self_certainty`, `rupa` | none (no LLM) | CPU |
| `tracer`, `tracer_text`, `saup` | none (no LLM) | 1 GPU (the embedder; `saup`'s distance model) |
| `belief_model` (calls per search iteration), `crg` (a tool conversation), `p_true`, `verb_1s`, `hedging`, `dog`, `sufficient_context` (one call per query) | `vllm` | one server for the stage, a copy per GPU |
| `self_consistency`, `reasoning_consistency`, `rrr_consistency`, `r2c` (their judge calls) | `api` | the run's retriever, and a `vllm` run's agent server |

A method takes the other backend when the model has no such route (`qwen3.5_4b` and the trained models: `vllm`
only); `p_true` on `api` needs an OpenRouter host returning token logprobs (`LOGPROB_OPENROUTER_PROVIDER`: none for
`qwen3.5_9b`, so it stays on `vllm`); the stage prints each method's route and why. The inference config's hidden `uq_backend` (`auto`, the default; `vllm` or
`api`, also as `--uq-backend X`) puts every method on one backend, e.g. a short debug run of `belief_model` on `api`
(`scripts/experiments/run_dra_inference_cpu.sh` does so); a model without that route stops. The routes are in
`UQ_MODEL_ROUTES` and `resolve_uq_model` (`src/utils/models.py`):

| `--uq-model` | `vllm` (local) | `api` (OpenRouter) | precision |
|---|---|---|---|
| `qwen3.8_27b` (default) | `Qwen/Qwen3.8-27B-FP8` | `qwen/qwen3.8-27b`, fp8 hosts only | fp8 |
| `qwen3.6_27b` | `Qwen/Qwen3.6-27B-FP8` | `qwen/qwen3.6-27b`, fp8 hosts only | fp8 |
| `qwen3.5_9b` | `Qwen/Qwen3.5-9B` | `qwen/qwen3.5-9b`, bf16 hosts only | bf16 |
| `qwen3.5_4b`, `qwen3.5_4b_sft_{run}`, `qwen3.5_4b_rl`, `qwen3.5_4b_rl_own_init` | yes | none | bf16 |

The same requests on both (`src/uncertainty_quantification/shared/uq_llm.py`, the one place every method builds its
client): the prompt, temperature and `max_tokens` are the method's; reasoning is off (on vLLM through the chat
template's `enable_thinking`, on OpenRouter through `reasoning.enabled`); the vLLM server adds none of the model's
own sampling defaults (`--generation-config vllm`), as OpenRouter adds none. What differs: on vLLM every call can read
token logprobs (`p_true` and its step-U variants read them there); on OpenRouter only the host pinned in
`LOGPROB_OPENROUTER_PROVIDER` returns them (Reka for both 27B models: fp8 for qwen3.8-27b, unstated for qwen3.6-27b; `p_true` is pinned to
it, every other call to the precision pin `BELIEF_OPENROUTER_PROVIDER`). A method's settings record the backend
(`uq_backend`) and, on vLLM, the server (`uq_server`: vLLM version, context length, server arguments); another server
runs the method again; a server this run did not start is recorded as `{"reused": true}` (one already on the port,
`DRA_REUSE_VLLM=1`) or `{"external": true}` (`$UQ_VLLM_API_BASE`), its settings unknown. The context window on vLLM is the server's `max_model_len` (registry): 262144 tokens for Qwen3.8-27B and Qwen3.6-27B, 131072 for Qwen3.5-9B, 65536 for the 4B models; a longer prompt is saved
with a context-window error and no score, as on OpenRouter.

Order and GPUs (`run_uq` in `src/pipeline/uq_stage.py`, `plan_uq_gpus` in `src/pipeline/resources.py`). The stage
runs its methods in phases, whatever the `--uq-method` order: the methods needing no GPU (no LLM, or the LLM on
`api`), then `tracer`, `tracer_text` and `saup` (their embedder or distance model on a GPU, nothing else on it), then the methods on `vllm` under
one server (the uq port, see [Ports](#vllm-server-ports)) on every GPU, one copy per GPU (TP group), then the sampling
methods. A phase's server is started only for its methods with queries to run and stopped after the last of them, so
`--stage all` starts it once the generate stage released its GPUs. A method needing a GPU (`tracer`, `tracer_text`,
`saup`, a method on `vllm`) in a job without one stops the stage before any query runs. The sampling methods' LLM is on `api`;
on a model with `vllm` only they run under a server of their own:

| sampling methods | layout |
|---|---|
| on an `api` run | the uq model on every GPU, each copy keeping free the retriever's encoder and in-process rerankers (e.g. 20 GB for qwen3_emb_8b), those on the last GPU |
| on a `vllm` run | the uq model on the fewest GPUs that hold it (one copy), the run's agent server and retriever on the others (2 GPUs or more; 1 stops) |

`scripts/experiments/run_dra_inference_gpu.sh` takes its GPUs from its `#SBATCH --gpus` line and stops when they are too few. Weights
come from `$DRA_MODELS_DIR/<org>--<model>/` when pre-staged there, else from the Hugging Face cache.
`$UQ_VLLM_API_BASE` points the clients at a server of your own: the stage starts no server and needs
no GPU for it. A base uq model's belief bank key is its `--uq-model` name (e.g. `qwen3.8_27b`), the same on `vllm`
and `api`, so both backends read the same beliefs; a trained belief model's names the checkpoint its server loads
(`{model}@{path}`), so a bank is read without the server.

## Uncertainty quantification methods

The methods are in `src/uncertainty_quantification/` (`UQ_METHODS`), one package each under `methods/`. A method is a
`UQMethod` subclass (`base.py`): it declares whether it calls an LLM and reads the documents, the tasks it applies to,
the schema of its files and the scores of its final line; per query its scorer returns a confidence that the agent's
answer is correct. Adding a method is a new package with its `method.py`, listed in `UQ_METHODS`.

| `--uq-method` | Confidence | Calls | Tasks | Files |
|---|---|---|---|---|
| `verbalized_confidence` | the confidence the agent states in its answer (`Confidence: X%`; glm and oss); none stated: scored 0.5 | none | QA | `uq/verbalized_confidence/queries.jsonl` |
| `belief_model` | the belief model's final score s_T, and its rule-based score (see [Belief model](#belief-model)) | `--uq-model` | QA, reports | `uq/belief_model/{model}_{backend}/queries.jsonl`, `queries/{qid}.jsonl`, `.md` |
| `rupa` | RUPA (ported from icip-cas/RUPA): U_i per agent step (one per search iteration, then the answer turn) = the mean -logprob of the agent's tokens at the step (as RUPA's code), propagated over the trajectory; default configuration, and the confidence under each of RUPA's 200 search configurations, picked out of fold in the evaluation (AUROC and PRR@0.5 only: the confidence 1/(1+τ) is a ranking); needs the agent's logprobs (a `vllm` agent run) | none | QA | `uq/rupa/queries.jsonl` |
| `saup` | SAUP's training-free variants (arXiv 2412.01033; no code released): the weighted RMS of the same U_i (its Eq. 3) with position weights i/N (SAUP-P) or distance weights D_a + D_o from RoBERTa SQuAD v2 (SAUP-D; on a GPU of the job, the stage stops without one), and the uniform RMS; confidence 1/(1+U_agent), AUROC and PRR@0.5 only; needs the agent's logprobs | none | QA | `uq/saup/queries.jsonl` |
| `tracer` | TRACER (ported from sinatayebati/agent-tracer): per step max(U_i, Da, Do_agent), U_i TRACER's Eq. 7 (the mean -logprob of the step's content tokens), Da/Do from Qwen3-Embedding-4B (needs a GPU); default configuration, confidence = -risk (AUROC and PRR@0.5 only); needs the agent's logprobs | none | QA | `uq/tracer/queries.jsonl` |
| `tracer_text` | TRACER text-only as DoG App. K.4 (U = 0): default configuration, and DoG's grid picked by Brier out of fold in the evaluation (needs a GPU) | none | QA | `uq/tracer_text/queries.jsonl` |
| `sp`, `perplexity`, `mte`, `self_certainty` | white-box baselines (arXiv 2611.35777 App. B.1) on the agent's tokens per step: sequence probability, perplexity, mean token entropy (top-20 renormalized), self-certainty (raw top-20); the last step (headline), mean and max over the trajectory; confidence -u, AUROC and PRR@0.5 only; need the agent's logprobs | none | QA | `uq/{method}/queries.jsonl` |

A method not for the dataset's task (`verbalized_confidence` on a report dataset) is skipped by the uq stage.

## Belief model

The belief model (`src/uncertainty_quantification/methods/belief_model/`, the method `belief_model`) runs in the uq stage, over the saved trajectories of any agent;
it never changes what the agent does. It follows Agent-BRACE (Singh et al., 2026, arXiv:2605.11436), adapted to search: the environment is the retriever,
the observation of a search iteration is its documents and the agent's turn, and the belief state gives each
belief of the query its candidates (possible answers), each with a status of Agent-BRACE's verbal belief scale, for
how likely it is an answer, and its support (the passage observations on it), and the names the agent proposed that no
passage supports yet. All beliefs and belief
calls are LLM calls on one backbone, the LLM of `--uq-model` (`uq_methods["belief_model/{model}_{backend}"].uq_model` in `run_config.json`, the full id): the belief init, the belief update
(`src/uncertainty_quantification/methods/belief_model/update/updater.py`) and the final score.

The backbone is chosen by `--uq-model`, on `vllm` (see [uq model backends](#uq-model-backends-vllm-and-api));
the models differ in size only (same prompts, temperature, token caps, passage cut, reasoning off), for the model size
study. The OpenRouter models are pinned to the hosts of one precision (`BELIEF_OPENROUTER_PROVIDER` in
`src/utils/models.py`, OpenRouter's `provider.quantizations`), so every call of a model runs the same weights;
qwen3.6-27b has no bf16 host, so its local weights are FP8 too; qwen3.8-27b is pinned to its fp8 hosts, as its local FP8 weights. The pin is recorded in the run's `uq_methods` entry
(`openrouter_provider`); a changed pin makes that run's beliefs again. The uq stage sends 64 queries at once per copy of
the local server (16 on OpenRouter; each query's calls run one after another), and belief init runs as many queries
at once. Each model and backend writes its own `uq/belief_model/{model}_{backend}/` folder.

### Beliefs

At the start of each sample, the belief model derives a fixed list of beliefs from the query: the pieces of
information a complete response must establish. The dataset's `query_shape` (`layout.DATASET_SPECS`) picks the
prompt, a shared core plus one block per shape:

| Shape | Datasets | Beliefs |
|---|---|---|
| multi-clue | BrowseComp-Plus, webshaper | every clue of the target (the one entity the clues describe), copied verbatim, then the target ("the institution that meets B1 to B5"), then the asked answer when it is not the target ("the birth year of the wife of c4"; no cap) |
| multi-hop | infoseek_hard, frames | one belief per entity on the chain, the answer last, each naming only its own hop and referring only to hops before it by their ids ("the engineer who was born in B1"; an extraction with a forward reference is asked once more; at most 8) |
| multi-member | trqa_test, trqa_wiki12_val, trqa_ecommerce_val | one "member: property" per known member, then the aggregate: how the answer follows from the members' values (the layout of the gold beliefs; at most 52: 51 members and the aggregate) |
| multi-aspect | NeuCLIR, RAGTIME | every requirement the long request (background and problem statement) states, as one plain list (no cap, nothing added) |

`max_beliefs` (null = the dataset's default in `layout.DATASET_SPECS`) caps silver beliefs only: trqa_test and
the TRQA training datasets (52), infoseek_hard and frames (8); webshaper's silver beliefs are uncapped. Gold beliefs
are never capped: on BrowseComp-Plus, NeuCLIR and RAGTIME, whose beliefs are all gold (no silver), a `max_beliefs`
stops the run (`init.factory.check_max_beliefs`).

Rules for report beliefs:

- A belief keeps the request's own limits in its wording. What the request leaves out is written into the
  belief it narrows ("..., not ..."); an exception ("unless ...") is its own belief.
- Background on the asker is kept only when it limits what information applies (country, location, situation).
- Every belief reads on its own, naming its subject instead of pointing back ("it", "these").
- Beliefs are distinct: none asks for what another one asks for.

Each belief has a `kind`, set by code from the shape and the texts (`init.parsing.belief_kinds`, also
applied to the training datasets' gold rows): `closed` (one fact with one answer), `aggregate` (it combines the beliefs
before it) or `aspect` (one aspect of a report topic). A multi-clue query's clues and asked answer are closed, its
"meets B1 to B<k>" belief an aggregate, the target (`init.parsing.target_index`); every hop of a multi-hop query
is closed; a multi-member query's members are closed and its last belief an aggregate, the computation (added by
code when the model leaves it out; an "any other member" item is dropped); all report beliefs are aspects. A closed
belief has one answer, so its candidates are alternatives. An aggregate's statuses are code's: a target's
candidate is the name that is the most probable candidate of every clue, at the lowest of their WEPs; a computation
takes no observation and has no candidates ("unknown").

**Gold and silver beliefs.** Beliefs are gold when they come from the question or from the dataset's annotation,
silver when an LLM extracts structure the question does not state (`DatasetSpec.gold_beliefs`, `belief_choice`):

| Dataset | Gold | Silver |
|---|---|---|
| BrowseComp-Plus, NeuCLIR, RAGTIME | the extractor's beliefs (the question's own clues and requirements) | none |
| infoseek_hard, frames, webshaper | made from the facts of the dataset's annotations (`data/training_datasets/annotations/{dataset}.jsonl`, `uncertainty_quantification/methods/belief_model/init/fact_gold.py`) | the extractor's beliefs from the question |
| trqa_test | made on demand from the members of its annotations (`DATA_ROOT/trqa_test/annotations/annotations_{subset}.jsonl`, `uncertainty_quantification/methods/belief_model/init/trqa_gold.py`, written as from facts, `fact_gold.GoldFromFacts`; the member beliefs given, the belief model adds the query's qualifiers and the aggregate) | the extractor's set beliefs |
| trqa_wiki12_val, trqa_ecommerce_val | made from the members of the dataset's annotations (`data/training_datasets/annotations/{dataset}.jsonl`), as trqa_test's | the extractor's set beliefs |

**Belief source** (`belief_source`: `gold`, the default, or `silver`). A choice on trqa_test and the training
datasets only, whose queries have both. Elsewhere it has no effect (an info line says so). Either way the beliefs
go to the run's folder `uq/belief_model/{model}_{backend}/`; another source than the run's saved one replaces that run's beliefs.
The belief model always runs: a query without gold beliefs (no annotation line or facts, failed texts) gets silver
ones (`gold_missing` in its `belief_info`). Each query's
`belief_info` records `belief_source` (`gold` or `silver`). `run_config.json`
records `belief_source` and the source used, `belief_source_effective`.

**Belief init** (`uncertainty_quantification/methods/belief_model/init/factory.py`). The beliefs are part of the belief model: it makes
each query's list once, at the start of the query (`BeliefModel.reset`). The run only passes the dataset,
`belief_source` and `belief_model`:

1. The kind: the requested `belief_source` on trqa_test and the training datasets, gold elsewhere; a query without gold
   beliefs gets silver ones.
2. The beliefs of that kind: read from the bank when there, else made, added to the bank and used. Every kind is
   made the first time a query needs it, in the uq stage; no build step.

No belief is made before the workers start: the workers share one belief source, and each query's beliefs are
made in its own turn, right before its updates (read from the bank, or made and added to it, so the next run reads
them). `--limit N` makes at most N belief lists. The settings are checked before any model is loaded
(`check_belief_inputs`: e.g. a missing gold file, trqa_test's annotations or a training dataset's rows, stops the run).

The banks:

One bank per kind and belief model (`layout.belief_bank_path`): a folder per `belief_model`, named by its bank id
(`init.factory.bank_model_id`, e.g. `qwen3.8_27b`); every line names it as `model`.

- The extractor's beliefs (`belief_model`): `BELIEF_ROOT/{dataset}/belief_bank/{gold|silver}/{model}/beliefs_{split}.jsonl`
  (gold for BrowseComp-Plus, NeuCLIR, RAGTIME; silver for trqa_test; a training dataset has one bank for all its splits,
  `BELIEF_ROOT/training_datasets/belief_bank/silver/{model}/{dataset}.jsonl`), `BankedBeliefSource`.
- trqa_test's gold beliefs, in `belief_bank/gold/{model}/` next to its silver ones (key: the belief model, the query
  shape, the hash of its prompt, the checks' version and a hash of the query's facts). Code gives the member beliefs, one "<member>: <property>" per member of the query's annotation
  line with TRQA's property label (`annotations/annotations_{subset}.jsonl`, written by
  `src/data_component/trqa_test/build_trqa_test.py` from TRQA's intermediate info in `trqa_raw`, the
  members named by the page title of their first document in the subset's corpus, HTML entities unescaped);
  `belief_model` reads them with the multi-member init prompt with facts (the `---*_with_facts---` sections of
  `prompts/belief_init/multi_member.txt`), copies them, adds the query's qualifiers (a year, a unit) to the property
  and adds the aggregate (`uncertainty_quantification/methods/belief_model/init/trqa_gold.py`,
  `fact_gold.member_beliefs`). Code keeps the members' names and order; it takes the belief model's property when it is
  the same for every member and contains TRQA's label, else it keeps the given beliefs (a warning). The aggregate
  must not be a member nor state a value or the answer. The bank line keeps the row and its facts under `bank_only`, never written to a run's files. A rejected list
  is banked as final with no beliefs, and the query gets silver ones; a failed belief model call is not banked and is asked
  again next run.
- A training dataset's gold beliefs made from its annotation lines (the TRQA datasets: members; the others: facts): as
  trqa_test's, from the row of its queries file and its annotation line (`data_relevance` writes them, no texts), with
  the texts by `belief_model`, in `BELIEF_ROOT/training_datasets/belief_bank/gold/{model}/{dataset}.jsonl`
  (`trqa_gold.MemberGoldBeliefs`, `fact_gold.FactGoldBeliefs`). Stage teacher
  banks them for every query, so training reads the teacher's texts. A query without them gets silver ones.

Rules of a bank line:

- It is used only when the query id and text, `belief_model`, the query shape, `max_beliefs` and a hash of the
  init prompt all match, so a changed prompt or cap extracts again. A base uq model is keyed by its `--uq-model`
  name (`qwen3.8_27b`), one key for its `vllm` and `api` routes; a trained belief model with the checkpoint its
  server loaded (`{model}@{path}`), so two checkpoints served under one name do not share beliefs.
- A truncated reply is asked once more and fails when truncated again. A failed extraction is never added, so every
  belief list a run uses is banked.
- A query extracted by two processes at once keeps the line banked first. Each process reads only the lines added
  since its last read.
- The beliefs are never scored against gold during a run.

### Belief update

The belief update implements Agent-BRACE's b_t = f(query, b_{t-1}, o_t). In b_0 no belief has a candidate. A call
(`system.txt` in `src/uncertainty_quantification/methods/belief_model/prompts/belief_update/`, the WEP definitions of the shape's belief
types in `prompts/shared/wep_definitions.txt`, its user template in `user.txt`, and the shape's own `<shape>.txt`: its rules and its example) is the same prompt for the prompted teacher and a trained student, so one training sample is one call.

**When a call is made** (`BeliefUpdateSignal.plan`). A search iteration makes a call when its search returned a
document with text; the call shows every document of the iteration, also one shown before (labelled `d<n>` when first
shown, the same label after; a passage shown again on the same candidate and stance counts once). Otherwise no call
is made (`called: false`): the belief is carried forward and the turn waits; the next call reads every turn since the
last call (the last 6), each labelled `t<iteration>`. After the last iteration, the answer turn (its reasoning and
final answer) makes the final calls on a short-answer dataset (the final update and the final scorer, below); a report
makes none (the turns still waiting are not read).

**Passage length.** The agent and the belief update read the same text of each document: its first
`max_passage_tokens` tokens (one shared setting, default 512 as in BrowseComp-Plus, counted with the `Qwen/Qwen3.5-4B`
tokenizer whatever the agent's model, no marker at the cut; `utils.documents.cut_passage`), report documents
included. A passage's title is its metadata title, else its front matter's (`title:`), else its first line.

The call reads every belief (id `B<k>`) with its statement, its passages and its
proposals, the turns and the passages (prompt in `prompts/belief_update/`). The reply has three lists:

1. **Reasoning observations** (claims): per candidate the reasoning gives as an answer or drops, `{id, candidate,
   span, agent_claim}`: the claim is "keep" (the answer or a possible answer) or "drop" (it fails a part); a name the
   agent only plans to check is no claim. The span must occur in a turn.
2. **Passage observations**: per passage, belief and candidate, `{id, passage, candidate, stance, spans}`: `+` when the
   spans say the candidate meets a part of the belief, `-` when they say it fails one. Each span is checked on its own
   (a span joined with "..." is split first); an observation without a verified span is dropped.
3. **Beliefs**: per belief with a new passage observation, `{id, reason, most_probable, wep}`: the model chooses the
   most probable candidate and its WEP from all the belief's passages, previous and new (more passages, more parts
   and more direct spans raise the word; a `-` passage, a hedged span or another supported candidate lowers it).

The words, lowest first, with their ranges (`prompts/shared/wep_definitions.txt`, `core.types.STATUS_PROBABILITY`
the midpoints): almost no chance (below 20%, 0.10), unknown (no passage supports a candidate, 0.25), unlikely
(20-40%, 0.30), possible (40-60%, 0.50), probable (60-80%, 0.70), almost certain (80-95%, 0.875), certain (95% or
more, 0.97). The labels are Agent-BRACE's (Kent's words of estimative probability). On a report's aspect each
candidate is one fact; it has no most probable candidate (null), the WEP rates how well the kept facts cover the
aspect, and a `-` removes a fact.

The belief is kept at two levels. **Shown** to the next update (`views.belief_text.format_belief`): per belief its
statement, built by code (`belief_statement`: "It is <wep> that <most probable candidate> addresses <belief>.", "It is
unknown which candidate addresses <belief>.", on an aspect "the kept facts address"), one line per passage on a
candidate (the stance, the candidate, the spans and the passage's title in brackets; per candidate and stance the
latest 5, the earlier ones counted as `+ <candidate>: (N more passages)`), then `proposed:` and the names the agent
proposed that no passage supports yet:

```
B1: It is possible that Osby addresses the town where the Varn Folk Museum was founded.
  + Osby: "the folk museum of the Varn valley opened in Osby in 1921" [Osby]
  + Tirsa: "a crafts museum with objects from the Varn valley opened in Tirsa in 1925" [Tirsa]
B2: It is unknown which candidate addresses the engineer who was born in B1.
  proposed: Nils Berg
```

**Saved**: every observation that entered (verified spans), per belief every source ever observed on it (the
`references` of the `final` line), the agent's latest claim on each candidate, and the belief items as written and as
kept, with their reasons (`updates`); the claims are never shown.

Code applies the reply (`BeliefState.apply`), in order: observations, claims, passage observations, belief items,
aggregates.

- **Reasoning only proposes.** A claim sets the agent's claim on a listed candidate, or adds a proposal (never
  selected; at most 8 per belief), updates it, or takes it off the proposals when the claim is "drop". A
  drop never removes a candidate: it is saved as the candidate's claim. A proposal
  becomes a candidate when a passage observation names it.
- **Passage observations.** The passage must be one of the call (`unknown_passage`), the stance `+` or `-`
  (`stance_invalid`), the candidate given (`candidate_missing`). The observation joins its candidate's support (the
  same passage and stance on a candidate counts once). A new name becomes a candidate (a `-` alone too); on an aspect
  a new fact whose words contain a listed one, or the reverse, joins it with a `+` (`fact_merged`), and a `-` removes
  the fact or proposal it names (never a near one). A one-answer candidate is never removed by a passage. A new
  candidate with a `+` in none of its belief's passage spans and titles is flagged (`candidate_not_in_passages`; a
  figure such as "120 m" is found by its numbers), one whose name contains a listed one, or the reverse
  (`candidate_near_duplicate`).
- **Most probable and WEP.** The most probable candidate written is kept when it is listed with a `+` passage, else
  code takes the first added of those with the most `+` passages (`most_probable_wrong`). The WEP is taken as written;
  one that is no word of the scale keeps the previous WEP (`wep_invalid`); a word above "unknown" with no supported
  candidate is set to "unknown" (`wep_without_support`); "unknown" written with a supported candidate is kept and
  flagged (`unknown_with_support`). A belief has one WEP: the most probable candidate carries it (an aspect: every
  kept fact), any other candidate has no status. A belief with a new passage observation and no item keeps its WEP
  (`belief_missing`).
- **Aggregates.** A belief computed from others (a multi-clue target, a multi-member computed answer) takes no
  observation (`observation_on_aggregate`) and no belief item (`update_on_aggregate`). After each call code derives a
  target's candidate: the name that is the most probable candidate of every clue, at the lowest of their WEPs; none
  when a clue is "unknown" or names another. A computed answer has no candidates and stays "unknown". The member a
  member belief is about is never its candidate (`subject_candidate`).
- **Not taken**: an item of an unknown belief, a second item of one belief (`belief_repeated`), an item of a belief
  without a passage observation in the call (`update_without_observation`); a claim without a candidate or a valid
  claim, "keep" or "drop" (`claim_incomplete`). A - passage on a one-answer candidate whose spans share no content word with the belief is
  flagged (`span_off_belief`). Removed facts and dropped proposals (dropped by a claim, or past the cap) are saved in the final
  line's `references[].removed`; a name added again gets a note (`candidate_readded`).
- **Issue codes.** Every code is in one table (`uncertainty_quantification/methods/belief_model/core/issues.py`, `ISSUES`) with its effect
  (dropped, corrected, flagged or note) and its training role (format gate, unclean). The step record's `issues` holds
  the errors, its `notes` what is no error. The trajectory md shows them one line per effect, and `metrics.md` gives
  the share of update calls with each effect, failing the format gate or unclean, and every code that occurs
  (`evaluation/uq/belief_model/update_issues.py`).

Derived per belief: its status (its WEP; an aggregate's the highest of its candidates), and its selected
candidate(s): for a one-answer belief its most probable candidate at "possible" or above, for an aspect every fact; a
proposal is never selected. When the call fails the belief stays as it was and its turns' claims are lost.

The certainty score s_t (`uncertainty_quantification/methods/belief_model/core/certainty.py`) is a fixed function of the statuses:

1. Each belief's status (its WEP) becomes a probability, `core.types.STATUS_PROBABILITY` (the midpoint of each
   word's range, unknown 0.25): q_k. The same table turns every status into a number, the final scorer's included.
   The update judges a one-answer WEP from all the belief's passages, rivals included, so the candidates share
   nothing.
2. s_t is the mean q_k over the beliefs the updater judges, on every query shape: the expected share of beliefs
   that hold, so a change on any belief moves it. An aggregate is left out: its status is derived from its inputs
   (the lowest of them), so it would count its weakest input twice. How much each belief counts for the final
   answer is the final scorer's to judge (s_T below), not the formula's.

s_T is compared with the correctness of the agent's final answer. On a short-answer dataset it is the final
scorer's (`uncertainty_quantification/methods/belief_model/update/final_score.py`, prompt in `prompts/belief_score/`). The answer turn is read
in two calls. First the final belief update reads its reasoning, the final answer left out, and gives b_T (saved as
one more step line, `final_update` true). Then the scorer reads the query, b_T (statements, passages and proposals, as
the update reads it) and the final answer only (no reasoning, no citations, no confidence line), and writes a reason
and the WEP that the final answer is correct, read as a probability by `STATUS_PROBABILITY`. It weighs each belief by how much the answer's correctness depends on it; it is
not told which candidate the answer is. The fixed function of the final statuses is kept next to it as a baseline
(`certainty_formula`). A report has no final update and no scorer: s_T is the fixed function of the belief after
the last search step (with no passage the final update could only change proposals, never s_T).

Saved in `uq/belief_model/{model}_{backend}/` (schema in `src/uncertainty_quantification/methods/belief_model/method.py`):
per query one line of `queries.jsonl` (the meta, each step's `certainty` as `step_scores`, the final scores) and a
detail file `queries/{qid}.jsonl`: one line per iteration, the final update's line (short-answer queries) and one
`final` line with the large final fields. A step line has the retrieval measures, `certainty`, `called`, the documents
(`{doc_id, new, label}`), every belief's state after the step (`beliefs`: `{id, status, most_probable, selected,
candidates, proposals}`, each candidate with its `support` and the agent's `claim`), the belief `updates` of the
reply (with their reasons and passage observations), the beliefs it `changed`, the `observations` that entered (claims and
passage observations, with their verified spans), the reply's `issues`, the agent turn and the raw reply. The `final` line has `beliefs` (b_T) and `references` (per
belief every source assigned to it over the sample, and the candidates and proposals dropped from it); its `certainty` is s_T,
with `certainty_label`, `certainty_formula` and `final_score` (status, reason). The same belief is readable in
`uq/belief_model/{model}_{backend}/queries/{qid}.md`: the beliefs, a belief table after each iteration (with the labels of its documents) and the
final belief. For evaluation only: `new_item_precision` and `recall_so_far`, against the qrels at the dataset's
`min_relevance_score` (NeuCLIR and RAGTIME: grade 3, the very valuable docs), the same relevant docs as the
end-of-run Recall@N.

## Evaluation

A run is evaluated from its saved files at the end of every stage. Each stage scores its own scope and keeps the
rest of `eval/metrics.md` and `eval/per_query.csv`: `generate` the generation, `uq` the runs of its methods, `eval`
and `all` everything. The uq stage scores the generation too when the saved generation rows cannot be kept (no
`metrics.md`, no generation row in it, another number of queries than the run's, e.g. after an interrupted
generate stage, a query of the run missing from `per_query.csv`, or the layout before the uq stage), and when a
judge verdict of the generation is missing (a judge failure, judged again then), so the uq rows always use the
verdicts of the generation rows. A uq run with no file to read keeps its saved rows. Judge verdicts are reused for
queries whose input is unchanged, so `--stage eval` on an unchanged run makes no LLM call and needs no GPU; the uq
evaluation makes no LLM call of its own. A uq run's rows score the queries with a line of it. A uq run saved with
another schema than its method's (`schema_version` in its `run_config.json` entry) is not scored: its saved rows are
kept, the `metrics.md` header gives its schema, and the next uq stage runs it again from scratch.

The measures, by group, in the order of the files and the log. The generation's measures (retrieval, generation,
the agent's trajectory) have one row; the uq measures (each method's scores and cost; the belief model's belief
groups) have one row per uq run of the run directory (`uq/{run}/`), tagged in the `uq_method` column of
`metrics.md` (e.g. `verbalized_confidence`, `belief_model/qwen3.8_27b_api`; "-" on the generation's rows), with their per-query
columns of `per_query.csv` prefixed `{run}/` and their sections (update issues) titled `({run})`. `metrics.md` has two
tables: the main one (retrieval to cost) and, under `## Belief model`, the belief model's rows, one group per
component (`belief init`, `belief update`, `belief score`; the table's `component` column: init, update, score).

| Group | Measures | Datasets |
|---|---|---|
| retrieval | Recall@N, Precision@N of the seen docs (N = the distinct docs shown to the agent), N | all |
| generation | accuracy (LLM judge, `--judge-model`; TRQA: numeric exact match), correct, evaluated, judge errors | QA |
| | Auto-ARGUE nugget coverage and F1 (NeuCLIR: also the weighted ones), reports evaluated, without nuggets, empty, without citations, with unmapped citations, judge failures | reports |
| trajectory | searches, agent tokens (per query, means), forced answers, max iterations reached | all |
| uncertainty | per uq run, its method's scores (`UQMethod.scores`): AUROC [CI], PRR@0.5 [CI] (prediction rejection ratio over rejection up to half the queries, as LM-Polygraph: 1 oracle, 0 random), Brier and ECE (not for a ranking-only score: `tracer`, `rupa`, `saup` and the white-box methods), `{score}: left out` (judged queries without the score, when any) and `{score}: missing (scored m)` for a score with a missing value; `verbalized_confidence`: Verbalized confidence; `belief_model`: Belief rule-based, Belief LLM score; `p_true`: P(True); `verb_1s`: Verb-1S; `hedging`: Hedging; `crg`: CRG; `dog`: DoG (prior); `sufficient_context`: SC label; `tracer`: TRACER (default); `tracer_text`: TRACER text-only (default); `rupa`: RUPA (default); `saup`: SAUP-P, SAUP-D, RMS (uniform); `sp`, `perplexity`, `mte`, `self_certainty`: SP, Perplexity, MTE, Self-certainty, each (last), (mean), (max); `self_consistency`: Self-consistency; `reasoning_consistency`: Reasoning consistency; `rrr_consistency`: RRR consistency; `r2c`: R2C. Then the scores the evaluation fits per run, out of fold (`UQMethod.calibrated_scores`, `uq/<method>/`): DoG (nested CV); SC + confidence (CV) and Confidence alone (CV); TRACER text-only (tuned, CV); RUPA (tuned, CV) | QA |
| | queries scored; s_T Kendall tau-b [CI] and Brier vs nugget coverage (and weighted), per uq run of a method scoring reports (`belief_model`) | reports |
| cost | tokens, calls (LLM calls): means per query, per uq run of a method calling an LLM | all |
| belief init | entity precision [CI], entity recall [CI], entity F1 [CI], no member belief, init failed; the first four again for one-hop and two-hop queries (wiki1); silver `belief_model` runs | TRQA (gold entities, with aliases) |
| belief update | evidence uptake [CI], false uptake [CI]; update calls, format gate failed; update issue table (below); `belief_model` runs | QA datasets (qrels; calls and issues: all) |
| belief score | each belief score's PRR@0.5 (g_last) [CI] and PRR@0.5 (g_traj) [CI]; `belief_model` runs | QA datasets (qrels) |

CIs are 95% percentile bootstrap intervals over queries (1000 resamples, `evaluation.shared.measures`). Nothing else is
computed: no @k tables, NDCG, MAP, GradedRecall, cited-doc or fusion metrics, soft match or length statistics (the
raw outputs stay in the run).

**Uncertainty** (`src/evaluation/uq/`). y is the correctness of the final answer (a judge error leaves the
query out). Per uq run (`uq/scores.py`) the scores its method declares (`UQMethod.scores`), read from each
query's final line, on the queries with y and the method's headline score. `verbalized_confidence` (the method `verbalized_confidence`): the
agent's own `Confidence: X%` (glm and oss; read from `generation/{qid}.md` by a regex,
`src/uncertainty_quantification/shared/stated_confidence.py`: "~85 %", a value of at most 1 without "%" such as "0.85" or "1" read as a fraction, the value on the line after the label and
text after a "%" value accepted), on every judged query; a query without a stated confidence (no confidence line, a
tool call or narration as the final text) is scored 0.5 (unknown) and counted in the `missing` row, its
per_query.csv cell left blank. `Belief rule-based` (the fixed function of the final statuses,
`certainty_formula`: the mean of the status probabilities of the beliefs the updater judges, aggregates left out) and
`Belief LLM score` (s_T, the final scorer's WEP on b_T and the answer, the headline) of a `belief_model` run, on the
queries with y and the LLM score. The verbalized confidence and belief rows can therefore have different n (verbalized confidence covers every
judged query of the run). Rows: AUROC [CI], PRR@0.5 [CI], Brier and ECE [CI] for every score (Brier and ECE not for a ranking-only score). On a report dataset (`uq/report.py`)
s_T is the certainty of the final belief (the mean of the aspects' status probabilities; a report has no
final scorer) and y the report's Auto-ARGUE nugget coverage: Kendall's tau-b [CI] (the ranking) and Brier (s_T as the
expected coverage); an empty report is left out. Left-out queries are logged.

**Cost** (`src/evaluation/uq/cost.py`). Per uq run of a method calling an LLM: the tokens and LLM calls it spent per
query (the `tokens` of its meta line: `total_tokens`, `num_calls`; the belief model counts its belief init, every
update and the final score), means over the queries. Per query: `tokens`, `calls`.

**Belief** (`src/evaluation/uq/belief_model/`), one module per component of the belief model; no LLM call. Uptake and
the score run on QA datasets only: the qrels of a report dataset are pooled, so an unjudged relevant document would
count as a no-evidence document.

- `init.py` (`belief init`): does a silver init name the members of a multi-member query? Only a run whose belief
  source is silver (`belief_source_effective`; a gold init is given its members, so a gold run is not scored even on
  a query that fell back to silver), on a dataset with gold entities (TRQA: the fact annotations'
  `entity`, `retrieval/entities.py`). An init that wrote no belief failed (e.g. a reply truncated twice): it is
  not scored, and `init failed` = its share of the silver queries with gold entities. **Predicted entities** = the member of each member belief "<member>:
  <property>" of the init's list (`member_subject`), the aggregate left out; **gold entities** = the annotation's,
  as the dataset gives them (on a query that filters its set, only the members that pass the filter, so a complete
  member list loses precision). Per query, as for list answers (QAMPARI): a gold entity's **names** are its name and
  its aliases (Wikipedia redirects, Wikidata English label and aliases; one file for trqa_test and trqa_wiki12_val,
  trqa_test's `annotations/entity_aliases.json`, built from `trqa_raw` by
  `src/data_component/trqa_test/build_entity_aliases.py`; matched by name only without the file), all normalized (accents dropped, casefolded, punctuation as spaces), each also without its parenthetical
  ("Mike Dunleavy (politician)": "Mike Dunleavy"); a name two gold entities of the query share is left out but
  for their own full names ("Scream (1996 film)" and "Scream (2022 film)" stay two golds, "Scream" names
  neither). A predicted member matches by its name or its name without the parenthetical. Some redirects are not names of the entity (a related
  event, a subtopic); an init rarely writes one as a member. **Matched** = a maximum one-to-one matching of the
  predicted names to the gold entities (a gold entity is matched once: two spellings of one member are one hit and
  one false positive). `entity precision` = matched / predicted (0 with no member belief), `entity recall` =
  matched / gold, `entity F1` = their harmonic mean (0 when both are 0), each the mean over every query scored (CI,
  n); `no member belief` = the share of the queries scored whose init wrote none (on TRQA wiki2 the silver init
  mostly writes one statement, since the question does not name the members). When a run has **two-hop** queries
  (wiki1 ids `{n}_{class}-{property}-{type}_...`, e.g. the heads of government of the U.S. states), the four rows
  are repeated over the one-hop and the two-hop queries alone (`entity F1 (two-hop)`): the gold entities of a
  two-hop query are the second set (the governors), while an init often lists the first (the states). Per query: `init_entity_precision`,
  `init_entity_recall`, `init_entity_f1`.
- `update.py` (`belief update`). A **step** t is one intermediate step (an agent turn and its belief update; the final update on the
  answer turn is left out); s_t is its `certainty` (the mean status probability of the beliefs), s_0 = 0.25 (every
  belief "unknown"). A document is **new** at the first step that shows it, and **gold** when it is in the query's
  qrels (at the run's relevance threshold). An **evidence step** is a step with at least one new gold document
  (every such step); a **no-evidence step** is a step with new documents, none gold. A step with no new document
  is neither; a step where s_{t-1} is already the top (0.97, every belief "certain") or whose update call failed is
  not scored (its documents still count as seen).
- `evidence uptake`: per query, the share of its evidence steps where s_t rises, then the mean over the queries
  with one (CI over queries, n = those queries). `false uptake`: the same over the no-evidence steps. A good belief
  model has a high evidence uptake and a low false uptake. Per query: `evidence_uptake`, `false_uptake`.
- `update_issues.py` (`belief update`): `update calls` (every call, the final update's included) and `update calls: format gate failed`
  (the share whose reply did not parse or has a `gate` code); below the table, every issue code that occurs, with
  its effect, training role, count and the share of calls it occurs in.
- `score.py` (`belief score`): the belief score against a graded gold (no per-query column). Per query, with the gold
  documents = the query's qrels: **trajectory recall** = the gold documents shown to the belief model over the
  trajectory / all gold documents (the documents the agent saw, so it equals the query's Recall@N and is the same
  for every belief model); **last belief recall** = the gold documents the belief model attached to a belief (any
  document in the final record's `references`, the belief trace: any belief, any candidate, against or not, a
  candidate removed later included; agent-turn references left out) / all gold documents (it depends on this
  belief model). **g_traj** = correct x trajectory recall,
  **g_last** = correct x last belief recall: a wrong answer has g = 0, a correct one the share of the gold documents
  found. Rows, for each belief score (rule-based, LLM score): `{score} PRR@0.5 (g_last)` and `{score} PRR@0.5 (g_traj)` [CI],
  the PRR@0.5 with g as the answer's quality (1 for the ranking by g itself, 0 for a random one; with g = correct it is
  the uncertainty group's PRR@0.5 on the same queries), on the judged queries with gold documents and the LLM score (n per score).

The terminal log prints one block: one line per group of the generation, then per uq run its uncertainty line
(cost and belief are in `metrics.md` only):

```
EVALUATION  trqa_test / wiki2 / oss_20b / uq runs: belief_model/qwen3.8_27b_api, verbalized_confidence  (n=200; scored now: generation, belief_model/qwen3.8_27b_api, verbalized_confidence)
retrieval    Recall@N 0.232 | Precision@N 0.063 (N 60.9)
generation   accuracy 0.185 (37/200)
trajectory   searches 26.6 | agent tok 551912 | forced 0
[belief_model/qwen3.8_27b_api]
uncertainty  Belief rule-based AUROC 0.790 [0.70,0.86] Brier 0.397 (n 100) | Belief LLM score AUROC 0.792 [0.69,0.87] Brier 0.233 (n 100)
[verbalized_confidence]
uncertainty  Verbalized confidence AUROC 0.798 [0.71,0.87] Brier 0.636 (n 200, missing 0)
```

`src/utils/run_files/` writes and reads every per-query file of the run directory and reads `run_config.json`
(`src/pipeline/run_config.py` builds, checks and updates it); `src/evaluation/` only scores, one directory
per group of `metrics.md` (details and how to add an evaluator: `src/evaluation/README.md`):

```
src/utils/run_files/
├── __init__.py      QUERY_OUTPUT_DIRS, setup_output_dirs, save_query_outputs, load_result_from_saved_files
├── retrieval.py     surfaced / seen / cited doc levels and their TREC files
├── generation.py    generation/{qid}.md
├── trajectory.py    trajectory/{qid}.jsonl, scan_queries (finished queries)
├── trajectory_logger.py  streamed trajectory lines, AGENT_META_KEYS and the step shaping both writers share
├── uq.py            uq/{run}/queries.jsonl + queries/{qid}.jsonl: save, load, read detail, uq_runs, uq_done_queries
└── run_config.py    run_config.json as the stages read it

src/evaluation/
├── runner.py        EVALUATORS (the registry), build_evaluators, load_run_results, evaluate_and_save
├── shared/          GroupResult, EvalSetup/EvalContext, eval/ files, log block, measures, LLM judge
├── retrieval/       SeenDocEvaluator: seen-doc Recall@N, Precision@N
├── generation/      AccuracyEvaluator (LLM judge), NumericMatchEvaluator (TRQA), ArgueReportEvaluator (reports)
├── trajectory/      TrajectoryEvaluator (agent.py)
└── uq/              every uq run: UncertaintyEvaluator (scores.py), ReportUncertaintyEvaluator (report.py),
                     CostEvaluator (cost.py); belief_model/, belief_model runs only: InitEntityEvaluator
                     (init.py), EvidenceUptakeEvaluator (update.py), IssueEvaluator (update_issues.py),
                     ScoreGoldEvaluator (score.py)
```

### Report evaluation (Auto-ARGUE)

On the report datasets (`report_eval: "argue"` in `layout.DATASET_SPECS`: NeuCLIR, RAGTIME), every evaluation
scores the reports against the nuggets with the official
[Auto-ARGUE](https://github.com/hltcoe/auto-argue) package (`src/evaluation/generation/argue.py`). There is no flag. The
package runs unmodified with our judge (`judge_model`, Qwen3-32B, temperature 0, reasoning off) instead of its
Llama-3.3-70B.

- Input: `generation/{qid}.md` split into sentences, each with the documents its `[N]` markers cite (resolved through
  the References block), read whole: a report has no length limit (the tracks' 2000-character cut is not applied, so
  scores are comparable across our runs, not to the official track numbers). Agents that cite by docid (oss, glm on a
  report task) have their `[docid]` / `[[docid]]` citations, unique id prefixes included, numbered `[N]` when the run
  ends (`deep_research_agents.shared.formatting.number_docid_citations`). `metrics.md` counts the reports without any parsed citation and
  those with markers that map to no reference: their citation and nugget scores are not meaningful.
- Nuggets: the dataset's nuggets as v3 banks. NeuCLIR uses the NIST QC'd bank with importance (vital counts 2, okay 1),
  the AND/OR aggregation and each answer's supporting documents; only its 22 requests with supporting documents can be
  scored. RAGTIME has no importance labels, so the weighted scores equal the plain ones.
- Scores (mean over requests, an empty report scores 0): `nugget_coverage` (`_weighted`), `sentence_support`,
  `citation_support`, `citation_relevance`, `f1` (`_weighted`). A nugget only counts when its sentence cites one of
  its supporting documents.
- Cache: `eval/generation/` keeps the nugget banks, the cited documents and each report's judgments keyed by a hash of
  what was judged; an unchanged run is rescored without LLM calls. Cited document texts come from the corpus through a
  byte-offset index built once next to it (`{corpus}.jsonl.offsets.npz`).

Install (pinned; the provider integrations are not needed):

```bash
pip install "langchain<1.0" langchain-core langsmith \
    "rag_run_validator @ git+https://github.com/hltcoe/rag-run-validator.git@v0.1"
pip install --no-deps "auto-argue @ git+https://github.com/hltcoe/auto-argue.git@81dda60"
```

## Output format

```
$DRA_OUTPUT_ROOT/{dataset}_{split}[_{query_key}]_{retriever}/{agent}_{backend}_{model}/
├── run_config.json                 every resolved setting: dataset, agent (sampling included), environment
│                                   (package versions, server, weights), searcher (generate stage),
│                                   generate_sessions, uq_methods ({run: settings}, uq stage), evaluation
├── logprobs/{qid}.npz              vLLM agent only: token ids, logprobs and top-20 logprobs of every call
├── retrieval/
│   ├── surfaced/{qid}.trec         raw retriever output (all iterations, col 6 = iter_N)
│   ├── seen/{qid}.trec             docs shown to the LLM
│   └── cited/{qid}.trec            docs cited by the LLM
├── generation/{qid}.md             the final generation (with its References section)
├── trajectory/{qid}.jsonl          one line per step (queries, seen doc ids, the search_step of a search
│   │                               iteration), then the meta line (counts, agent data, agent_generation)
│   └── {qid}.md                    the same trajectory, human-readable, written live
├── uq/                             uq stage, one folder per uq run
│   ├── verbalized_confidence/queries.jsonl        one line per query: query_id, meta, final (the stated confidence)
│   ├── p_true/{model}_{backend}/queries.jsonl     one folder per --uq-model and backend, one line per query
│   ├── rupa/queries.jsonl, queries/{qid}.jsonl    a method with steps: step scores in the line, step records per query
│   └── belief_model/{model}_{backend}/
│       ├── queries.jsonl           one line per query: meta, step_scores (each step's certainty), final scores
│       └── queries/
│           ├── {qid}.jsonl         one line per search iteration + the final's beliefs, references, reply
│           └── {qid}.md            the same belief, human-readable
└── eval/                           the evaluation, written by every stage
    ├── metrics.md                  every measure: group | uq_method | metric | value | ci_low | ci_high | n
    ├── per_query.csv               every per-query value of every group (uq run columns: {run}/...)
    └── generation/                 accuracy.jsonl: per-query verdicts (datasets with answers); or Auto-ARGUE
                                    inputs (nuggets/, cited docs), cached judgments/, per-query scores.tsv (reports)
```

`{agent}` is the `--agent-model` name (`oss_20b`, not the internal agent `oss`), as is `agent.model` in
`run_config.json`. `_{query_key}` is in the name only when it is not the dataset's default. Each fact has one file: the run settings are
in `run_config.json` only, the final generation in `generation/{qid}.md` only, the aggregates in `eval/metrics.md` only.
`eval/per_query.csv` repeats per-query values of the other files (correctness, s_T, verbalized confidence, tokens): it is
evaluation output, rebuilt by every evaluation and never read by inference or training. An evaluation removes the
`summary.json` of earlier code.

A query is generated when its `trajectory/{qid}.jsonl` ends with the meta line, which is written after every other
file of the query; a uq run of it is done when its line of `uq/{run}/queries.jsonl` is saved (appended as the query
ends, after its detail file `uq/{run}/queries/{qid}.jsonl` when it has steps or large final fields; the last line of a
query counts, an unfinished last line left by a killed job is skipped, and the stage rewrites the file with one line per
query before and after a method runs). No line carries the question or the schema: the method's `schema_version` is one
of its settings in `run_config.json`, so a run of another schema is removed and run again. Runs of the older layouts
are not read: remove their `uq/` folders and run the uq stage again. The meta line's `agent_generation` is the generation as the agent returned it, the answer the uq stage reads; `generation/{qid}.md`
has the References section the pipeline appends, with docid citations renumbered `[N]`.
