"""Run deep research agents pipeline.

Supported agents via --agent-model (the LLM is selected automatically per agent):
    cpm_report      Writing-as-Reasoning agent (CPMReport)         → openbmb/AgentCPM-Report (vLLM)
    searchr1        SearchR1 reasoning agent                       → PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.3 (vLLM)
    research        ReSearch reasoning agent                       → agentrl/ReSearch-Qwen-7B-Instruct (vLLM)
    stepsearch      StepSearch reasoning agent                     → Zill1/StepSearch-7B-Instruct (vLLM)
    react           ReAct reasoning agent (--use-plan optional)    → Qwen/Qwen3.6-35B-A3B-FP8 (vLLM or API)
    selfask         SelfAsk reasoning agent                        → Qwen/Qwen3.6-35B-A3B-FP8 (vLLM or API)
    searcho1        SearchO1 reasoning agent                       → Qwen/Qwen3.6-35B-A3B-FP8 (vLLM or API)
    webweaver       WebWeaver outline agent                        → Qwen/Qwen3.6-35B-A3B-FP8 (vLLM or API)
    drtulu          DR-Tulu reasoning agent                        → rl-research/DR-Tulu-8B (vLLM)
    glm             GLM reasoning agent                            → zai-org/GLM-4.7-Flash (vLLM)
    oss_20b         GPT-OSS-20B reasoning agent                    → gpt-oss-20b (vLLM)
    oss_120b        GPT-OSS-120B reasoning agent                   → gpt-oss-120b (vLLM)
    tongyi          Tongyi-DeepResearch ReAct agent                → Alibaba-NLP/Tongyi-DeepResearch-30B-A3B (vLLM)
    cpm_explore     AgentCPM-Explore deep search agent             → openbmb/AgentCPM-Explore (vLLM)

Agentic workflows:
    ReAct-style (react, selfask, searcho1, research, searchr1, stepsearch, drtulu, glm, oss_20b, oss_120b, tongyi, cpm_explore):
        Query → [Think → Search → Observe]* → Report → Evaluate
        Instruction-tuned : react, selfask, searcho1
        RL-trained        : research, searchr1, stepsearch, drtulu, tongyi, cpm_explore, glm, oss_20b, oss_120b

    Outline-style (webweaver):
        Query → [Think → Search → Write_outline]* → Outline → [Think → Retrieve → Write_section]* → Report → Evaluate

    Report-style (cpm_report):
        Query → Search → Init Plan → [Search → Write]* → [Extend Plan → [Search → Write]*]* → Report → Evaluate


Stages (--stage):
    generate   Run the agent on the queries without a finished trajectory, save
               its files, then evaluate the generation (retrieval, generation,
               trajectory).
    uq         Run the uncertainty quantification methods of --uq-method
               (comma-separated, in order; src/uncertainty_quantification,
               UQ_METHODS) over the finished trajectories without a file of
               their own, each in its folder uq/{run}/ (run: {method}/{model}_{backend}
               for a method calling the LLM --uq-model, {method} for one
               calling none; the backend is the method's: api for a few calls
               per query, vllm, one server for the stage, for many;
               pipeline.uq_stage: document text from the
               corpus by id; no agent and no retrieval, except the sampling
               methods self_consistency, reasoning_consistency,
               rrr_consistency and r2c, which run the run's agent again
               from saved prefixes with the run's retriever), then evaluate those runs
               and add them to the run's evaluation files.  One generation,
               many uq runs: each has its own folder and its own rows; other
               settings of a run replace that run's files only.
    eval       Evaluate the run from its saved files (judge verdicts reused),
               every uq run of the run directory.
    all        generate, then uq, then evaluate everything.

This file is the CLI: the settings (YAML config + flags) and the setup of
the run.  The stages themselves are the ``pipeline`` package (src/pipeline/:
cli, run_config, run_plan, runner, generate_stage, uq_stage, workers,
factories, resources).

Output structure: see OUTPUT STRUCTURE at the end of this file.
"""

import argparse
import contextlib
import time
import warnings
import logging
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

# Suppress async cleanup noise
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*coroutine.*was never awaited.*")
warnings.filterwarnings("ignore", category=ResourceWarning, message=".*unclosed.*")
logging.getLogger("asyncio").setLevel(logging.CRITICAL)
logging.getLogger("asyncio.sslproto").setLevel(logging.CRITICAL)

from data_component.layout import BELIEF_SOURCES, DATASETS
from uncertainty_quantification import UQ_METHODS, parse_methods
from utils.paths import OUTPUT_ROOT

from utils.models import (
    AGENT_BACKENDS, DEFAULT_BELIEF_MODEL, AGENT_MODEL_TO_LLM, AGENT_MODEL_ALIAS, UQ_MODEL_ROUTES, resolve_temperature,
    trained_belief_source,
)
from pipeline import (
    STAGES,
    add_generate_session,
    apply_run_config,
    assemble_pipeline_kwargs,
    build_rerankers,
    cleanup_event_loop,
    load_run_config,
    plan_generate,
    prepare_run,
    quiet_logging,
    resolve_dataset_defaults,
    run_pipeline,
    setup_retriever_from_args,
)
from utils.yaml_config import parse_bool, parse_cli_overrides

_OUTPUT_PREFIX = str(OUTPUT_ROOT)
_CONFIG_DEFAULT = str(Path(__file__).resolve().parents[1] / "configs" / "dra_inference.yaml")


# ============================================================================
# Run settings
# ============================================================================
def _resolve_args(args, extras):
    """Merge the YAML config and CLI overrides onto ``args`` and derive the agent settings."""

    # ── Merge file-backed config (+ any CLI overrides) onto args ────────────
    cli_subset = args.subset
    cli_belief_source = args.belief_source
    config = load_run_config(args.config)
    overrides = parse_cli_overrides(extras)
    apply_run_config(args, config, overrides)
    if cli_subset is not None:
        args.subset = cli_subset
    if cli_belief_source is not None:
        args.belief_source = cli_belief_source
    elif trained_belief_source(args.uq_model) is not None:
        # A trained belief model runs on the beliefs it was trained from
        # unless --belief-source says otherwise (the YAML's value does not).
        args.belief_source = trained_belief_source(args.uq_model)

    # ── The uq methods (--uq-method, comma-separated) and their LLM: --uq-model
    # on each method's backend (uq_llm.method_route; the uq stage resolves it
    # per method: its full id, and its label naming the run's folder
    # uq/{method}/{model}_{backend}/ and run_config entry) ──
    if args.workers < 0:
        raise SystemExit(f"workers {args.workers}: must be 0 (auto) or more")
    try:
        args.uq_methods = parse_methods(args.uq_method)
    except ValueError as exc:
        raise SystemExit(str(exc))

    # ── Derive --llm-model from --agent-model ────────────────────────────-
    args.llm_model = AGENT_MODEL_TO_LLM[args.agent_model]
    args.agent_model_cli = args.agent_model
    args.agent_model = AGENT_MODEL_ALIAS.get(args.agent_model, args.agent_model)

    # ── The uncertainty-aware agent's frozen belief model (--belief-model) ──
    # On the belief model method's backend (vllm; the hidden uq_backend
    # override moves it); unset or none: the agent's run without the block.
    args.agent_belief = None
    if args.belief_model not in (None, "none"):
        if args.agent_model != "belief_dra":
            raise SystemExit(f"--belief-model is the belief model of the uncertainty-aware agents "
                             f"(--agent-model belief_dra_*), not of {args.agent_model_cli}; "
                             "the uq stage's belief model is --uq-model")
        from uncertainty_quantification import method_class
        from uncertainty_quantification.shared.uq_llm import method_route
        route = method_route(method_class("belief_model"), args.belief_model, args.uq_backend)
        args.agent_belief = {"name": args.belief_model, "model": route.model, "label": route.label,
                             "backend": route.backend}

    # ── Resolve the sampling temperature from the agent ────────────────────-
    # Left on auto (null in the YAML), each agent gets the value it was tuned
    # at; an explicit --llm-temperature / YAML value wins for every agent.
    # Resolved here, before assemble_pipeline_kwargs, so the generators and
    # the recorded run_config see the one number.
    _explicit_temp = args.llm_temperature
    args.llm_temperature = resolve_temperature(args.agent_model, _explicit_temp)
    if _explicit_temp is None:
        print(f"Auto-selected temperature: {args.llm_temperature} (from --agent-model {args.agent_model_cli})")

    if args.output is None:
        args.output = _OUTPUT_PREFIX

    return args


def main():
    """Main entry point: resolve the settings, plan the run, set up the
    generate stage's GPUs and components when there are queries to
    generate, then run the stages (``pipeline.run_pipeline``)."""
    args    = _resolve_args(*parse_args())

    verbose = args.verbose and not args.quiet

    if args.quiet:
        # No HF/datasets tqdm bars (loading the retriever), no INFO logs.
        quiet_logging()

    resolve_dataset_defaults(args)

    from reasoner_component.vllm_server import VLLMServerManager
    vllm_manager = VLLMServerManager()

    # Threads and GPUs of the generate stage, set below when there are
    # queries to generate; nothing here touches torch or CUDA for the uq and
    # eval stages (the uq stage plans its own GPUs: the uq model's server
    # for the methods on vllm, the sampling methods' retriever and agent
    # server, pipeline.resources).
    workers = 1
    stage_gpus = []
    visible_before = None
    # The belief model's server of an uncertainty-aware agent (vllm), beside
    # the agent's for the generate stage; closed by the stage's end.
    belief_server = contextlib.ExitStack()
    belief_stopping = None

    def _pipeline_kwargs() -> dict:
        kwargs = assemble_pipeline_kwargs(args, workers, verbose)
        # ── Deep-research-pipeline-specific kwargs ────────────────────────
        kwargs.update({
            "stage": args.stage,
            "vllm_manager": vllm_manager,
            "stage_gpus": stage_gpus,
            "cuda_visible_devices_before": visible_before,
            "belief_server": belief_server,
            "belief_stopping": belief_stopping,
            "judge_model": args.judge_model,
            "query_ids_file": args.query_ids_file,
            "rerank_top_k": args.rerank_top_k,
            "retrieval_input": args.retrieval_input,
            "post_fusion_reranker_input": args.post_fusion_reranker_input,
            "post_retrieval_reranker_name": args.post_retrieval_reranker,
            "post_fusion_reranker_name": args.post_fusion_reranker,
        })
        return kwargs

    try:
        # ── Queries left to run, before any model is set up ──────────────
        pipeline_kwargs = _pipeline_kwargs()
        plan = prepare_run(
            data_path=args.data_path,
            output_path=args.output,
            agent_model=args.agent_model,
            subset=args.subset,
            dataset_year=args.dataset_year,
            query_key=args.query_key,
            limit=args.limit,
            **pipeline_kwargs,
        )

        # With nothing to generate (the uq or eval stage, or every query
        # generated) no vLLM server, LLM client, retriever or reranker is set
        # up.  The uq stage reads the documents from the corpus and its
        # methods call their own model (--workers threads); the LLM-as-judge
        # evaluators use the OpenRouter-hosted judge, so no GPU is needed for them.
        if not plan.queries and args.gpu_ids is not None:
            print("[Workers] Nothing to generate: --gpu-ids is ignored")
        if plan.queries:
            # The retriever and the optional post-retrieval and post-fusion
            # rerankers, loaded once on the retriever's GPU (or the CPU) while
            # the vLLM servers start, shared by the query threads.  Held only
            # by the generate stage's holder, which it empties when it frees
            # them (no reference here keeps them through --stage all).
            belief_stopping = _serve_agent_belief(args, belief_server)
            gen_plan = plan_generate(args, vllm_manager, len(plan.queries), plan.prompt_date,
                                     load_models=lambda: _load_search_models(args))
            workers, stage_gpus, visible_before = gen_plan.workers, gen_plan.gpu_ids, gen_plan.visible_before
            # The GPUs, the agent server and the threads of this session, in run_config.json.
            add_generate_session(plan.run_dir, gen_plan.session)
            pipeline_kwargs = _pipeline_kwargs()
            pipeline_kwargs["generate_models"] = gen_plan.models
            gen_plan.models = None
            # Each query thread pinned to one copy of a data-parallel agent server.
            pipeline_kwargs["agent_copies"] = gen_plan.agent_copies

        run_pipeline(
            plan,
            data_path=args.data_path,
            agent_model=args.agent_model,
            verbose=verbose,
            **pipeline_kwargs,
        )
        print("Pipeline execution completed successfully")
    except Exception as e:
        print(f"Error running pipeline: {e}")
        raise
    finally:
        time.sleep(0.5)
        cleanup_event_loop()
        vllm_manager.shutdown()
        belief_server.close()


def _serve_agent_belief(args, stack):
    """Start the server of the uncertainty-aware agent's belief model
    (``args.agent_belief``) for the generate stage, inside *stack*; returns
    its ``stopping`` event (None: no server started here: no belief model,
    one on OpenRouter, or yours at ``$UQ_VLLM_API_BASE``).

    Beside a local agent server the belief model takes the fewest GPUs that
    hold it and the agent's server and the retriever the others
    (``args.gpu_ids`` is set to them); beside an API agent it takes every
    GPU, the retriever sharing the last."""
    belief = args.agent_belief
    if not belief or belief["backend"] != "vllm":
        return None
    from pipeline.resources import in_process_models, uq_model_server
    from utils.models import resolve_agent_backend
    if args.gpu_ids is not None:
        raise SystemExit("--gpu-ids with a local belief model (--belief-model on vllm): the GPUs are planned "
                         "for both servers; leave gpu_ids unset")
    agent_vllm = resolve_agent_backend(args.agent_model_cli, args.agent_backend)[0] == "vllm"
    local_gb = 0.0 if agent_vllm else float(sum(gb for _name, gb in in_process_models(args)))
    gpus = stack.enter_context(uq_model_server(belief["model"], "[Belief]", local_gpu_gb=local_gb,
                                               agent_server=agent_vllm))
    if gpus is None:
        return None
    if gpus.method_gpus is not None:
        args.gpu_ids = ",".join(gpus.method_gpus)
    return gpus.stopping


def _load_search_models(args) -> dict:
    """The generate stage's retriever and rerankers (``generate_models``:
    ``pipeline.generate_stage.run_generate_stage``)."""
    retriever = setup_retriever_from_args(args)
    post_retrieval, post_fusion = build_rerankers(args.post_retrieval_reranker, args.post_fusion_reranker,
                                                  args.rerank_top_k)
    return {"retriever": retriever, "post_retrieval_reranker": post_retrieval, "post_fusion_reranker": post_fusion}


# ============================================================================
# CLI arguments
# ============================================================================
def _none_if_null(value: str) -> Optional[str]:
    """Read the literal ``null`` on the CLI as None (auto-select), like the YAML."""
    return None if value == "null" else value


def parse_args():
    """Build the CLI argument parser and parse the command line.

    Only the frequently-varied knobs are declared as CLI arguments.  The
    mostly-fixed variables live in a YAML config file (``--config``, default
    experiments/configs/dra_inference.yaml) and are merged onto ``args`` in
    ``_resolve_args``; any of them can still be overridden by passing the
    matching ``--flag`` on the command line (returned in ``extras``).
    """
    parser = argparse.ArgumentParser(
        description="Run deep research agents pipeline (unified)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,  # only full flag names, e.g. --belief-source
    )

    # ── Stage ───────────────────────────────────────────────────────────────
    parser.add_argument("--stage", type=str, default="all", choices=list(STAGES), help="What to run. 'generate': the agent on the queries without a finished trajectory (trajectory/, retrieval/, generation/), then the evaluation of the generation (retrieval, generation, trajectory). 'uq': the uncertainty methods of --uq-method over the finished trajectories not saved by them yet (one folder per run, {method}/{model} or {method}: uq/{run}/queries.jsonl, one line per query appended as it ends; a method with per-query detail, as the belief model: uq/{run}/queries/{qid}.jsonl (and the belief model's {qid}.md); the documents' text is read from the corpus by id; no agent and no retrieval, except the sampling methods self_consistency, reasoning_consistency, rrr_consistency and r2c, which run the run's agent again from saved prefixes with the run's retriever, loaded on a GPU when one is visible), then the evaluation of those runs, added to the run's evaluation files (the generation's rows and other runs' rows kept); other settings of a run than its saved ones replace that run's files only. 'eval': the evaluation only, from the saved files (every evaluator of the dataset, every uq run of the run directory; judge verdicts reused from eval/generation/, so an unchanged run makes no LLM call; the uq evaluation makes none). 'all': generate, then uq, then the evaluation of everything. Every stage writes eval/metrics.md and eval/per_query.csv, keeping the rows it does not score.")
    parser.add_argument("--config", type=str, default=_CONFIG_DEFAULT, help="Path to the YAML file holding the mostly-fixed pipeline variables. Any value in it can be overridden by passing the matching --flag on the CLI.")
    # ── Generation (the uq and eval stages need the same values to find the run directory) ──
    parser.add_argument("--dataset", type=str, default="browsecomp_plus", choices=list(DATASETS), help="Dataset; all use local indices.")
    parser.add_argument("--subset", type=_none_if_null, default=None, help="Dataset subset/collection (unset or null = the dataset's default in layout.DATASET_SPECS). trqa_test: wiki1|wiki2|ecommerce; the training datasets (infoseek_hard, frames, webshaper, trqa_wiki12_val, trqa_ecommerce_val): the split train|val|all; neuclir: news|technical; browsecomp_plus, musique, bamboogle: test; ragtime: unused. Another subset of trqa_test, musique, bamboogle or a training dataset stops the run.")
    parser.add_argument("--retriever", type=str, default="qwen3_emb_4b", choices=["bm25", "spladepp", "spladev3", "rerank_l6", "rerank_l12", "contriever", "dpr", "e5", "bge", "qwen3_emb_0.6b", "qwen3_emb_4b", "qwen3_emb_8b", "agentir_4b"], help="Retriever; its index must be built for --dataset.")
    parser.add_argument("--agent-model", type=str, default="oss_20b", choices=list(AGENT_MODEL_TO_LLM), help="Agent to run; the LLM is selected automatically from the agent. cpm_report = Writing-as-Reasoning (report generation); searchr1/research/stepsearch/react/selfask/searcho1 = Reasoning-augmented retrieval; glm/oss_20b/oss_120b/tongyi = vendor-specific ReAct agents.")
    parser.add_argument("--agent-backend", type=str, default="vllm", choices=list(AGENT_BACKENDS), help="Where the agent runs: vllm (a local vLLM server on the job's GPUs, shared with the retriever; the token logprobs of every call saved in logprobs/) or api (OpenRouter, the same requests and sampling, hosts pinned; the job's GPU serves the retriever only: ask for one). Both for oss_20b, oss_120b and glm; api on an agent without an OpenRouter route stops (other agents run where they run). Part of the run folder's name ({agent}_{backend}_{model}): the uq and eval stages of a run need its value.")
    # ── Uncertainty quantification ─────────────────────────────────────────
    parser.add_argument("--belief-model", type=str, default=None, choices=["none", *UQ_MODEL_ROUTES], help="The frozen belief model of an uncertainty-aware agent (--agent-model belief_dra_27b, belief_dra_9b or a trained one, {student}_sft_{run}[_rl]): after every search the agent is shown the belief this model holds, in a <belief_state> block. One of the --uq-model names, on the belief model method's backend (vllm: a server of its own beside the agent's, so a job with a local agent needs 2 GPUs or more; the hidden uq_backend override api puts it on OpenRouter). Its beliefs are made from the question (silver), never from the dataset's annotations. Unset or none: the agent runs without the block (the control). Part of the run folder's name ({agent}_{backend}_{model}_belief-{belief model} or ..._nobelief); the records are saved per query in belief_live/. Not the uq stage's belief model (--uq-model).")
    parser.add_argument("--uq-method", type=str, default="belief_model", help="Uncertainty quantification methods of the uq stage, comma-separated, run in order (src/uncertainty_quantification UQ_METHODS): " + "; ".join(f"{name}: {cls.description}" for name, cls in UQ_METHODS.items()).replace("%", "%%") + ". A method not for the dataset's task (verbalized_confidence on a report dataset) is skipped.")
    parser.add_argument("--uq-model", type=str, default=DEFAULT_BELIEF_MODEL, choices=list(UQ_MODEL_ROUTES), help="The LLM of the uq methods that call one (their runs uq/{method}/{model}_{backend}/, one per model and backend; src/utils/models.py UQ_MODEL_ROUTES): qwen3.8_27b (the default; vllm: Qwen/Qwen3.8-27B-FP8; api: openrouter/qwen/qwen3.8-27b, fp8 hosts), qwen3.6_27b (vllm: Qwen/Qwen3.6-27B-FP8; api: openrouter/qwen/qwen3.6-27b, fp8 hosts), qwen3.5_9b (vllm: Qwen/Qwen3.5-9B; api: openrouter/qwen/qwen3.5-9b, bf16 hosts), qwen3.5_4b and the trained belief models (vllm only). The backend is the method's: vllm (one server for the stage on the job's GPUs, a copy per GPU) for every method that calls it (belief_model, crg, p_true, verb_1s, hedging, dog, sufficient_context); api (OpenRouter, hosts pinned, no GPU) only for the sampling methods' judge calls, or when the model has no vllm route. p_true on api needs an OpenRouter host returning token logprobs (src/utils/models.py LOGPROB_OPENROUTER_PROVIDER: qwen3.8_27b and qwen3.6_27b -> Reka; qwen3.5_9b has none). The inference config's hidden uq_backend (auto | vllm | api) puts every method on one backend, e.g. a short debug run of belief_model on api. The belief model uses the LLM for its three calls: belief init (banked under the LLM id), belief update and final score; every baseline uses it too.")
    parser.add_argument("--belief-source", type=str, default=None, choices=list(BELIEF_SOURCES), help="belief_model method: its beliefs, gold (made from the dataset's annotations: trqa_test's members, the training datasets' rows) or silver (extracted by --uq-model). A choice only on trqa_test, musique (gold: its hops) and the training datasets; elsewhere the dataset's own source is used (bamboogle: silver, it has no gold). Default: belief_source of the YAML (gold when unset); a trained belief model (--uq-model {student}_sft_{run}, {student}_rl, {student}_rl_own_init): the beliefs it was trained from (silver for rl_own_init, gold for the others).")
    # ── Shared ──────────────────────────────────────────────────────────────
    parser.add_argument("--limit", type=int, default=None, help="Cap the queries each stage runs (for quick tests): the generate stage's queries left to generate, each uq method's trajectories left without a file of its own. The evaluation still scores every finished query of the run (as with --query-ids-file).")
    parser.add_argument("--quiet", type=parse_bool, nargs="?", const=True, default=False, help="Print minimal logs (overrides verbose)")

    args, extras = parser.parse_known_args()
    return args, extras


if __name__ == "__main__":
    main()


# ============================================================================
# OUTPUT STRUCTURE
# ============================================================================
#   {output}/{dataset}_{split}[_{query_key}]_{retriever}/{agent}_{backend}_{model}/
#   ({output} = DRA_OUTPUT_ROOT; _{query_key} only when not the dataset's default)
#   e.g. run_outputs/neuclir_2024_news_qwen3_emb_4b/oss_20b_vllm_gpt-oss-20b/
#   ({agent} = the --agent-model name)
#
#   One home per fact: each file below holds its facts only.
#     ├── run_config.json       every resolved setting: dataset, agent, searcher (generate
#     │                         stage; a resume with other settings is refused), uq_methods
#     │                         ({run: settings}, uq stage; other settings of a run replace
#     │                         that run's files), evaluation
#     ├── .run_config.json.lock the lock of run_config.json's updates (utils.io.file_lock)
#     ├── retrieval/
#     │   ├── surfaced/{qid}.trec   surfaced-doc TREC (raw retriever output, col 6 = iter_N)
#     │   ├── seen/{qid}.trec       seen-doc TREC (docs shown to the LLM)
#     │   └── cited/{qid}.trec      cited-doc TREC (docs cited by the LLM)
#     ├── generation/{qid}.md   the final generation (with its References section)
#     ├── trajectory/
#     │   ├── {qid}.jsonl       one line per step (queries, seen doc ids, search_step of a
#     │   │                     search iteration), then the meta line (counts, agent data,
#     │   │                     agent_generation); written last: the meta line marks the
#     │   │                     query as generated
#     │   └── {qid}.md          the same trajectory, human-readable, written live
#     ├── uq/                   uq stage (pipeline.uq_stage), one folder per uq run
#     │   ├── verbalized_confidence/           a method calling no LLM: uq/{method}/
#     │   │   └── queries.jsonl one line per query: meta, steps, final (the stated
#     │   │                     confidence); appended as each query ends, compacted to
#     │   │                     one line per query at the end (utils.run_files.uq)
#     │   ├── p_true/{model}_{backend}/        a method calling --uq-model on its backend:
#     │   │   │                 uq/{method}/{model}_{backend}/ (e.g. qwen3.8_27b_api)
#     │   │   └── queries.jsonl the same, one line per query
#     │   └── belief_model/{model}_{backend}_{source}/   the belief model (source: gold | silver,
#     │       │                 the effective --belief-source)
#     │       ├── queries.jsonl the summary, one line per query (meta, step scores, final);
#     │       │                 written last: marks the query as done
#     │       └── queries/      per query the detail (utils.run_files.uq):
#     │           ├── {qid}.jsonl  one line per step record, then the final record's detail
#     │           └── {qid}.md     the same belief, human-readable
#     └── eval/                 the evaluation (evaluation.runner): generate scores the
#         │                     generation's rows, uq its runs' rows, eval and all every row
#         ├── metrics.md        the main table: group | uq_method | metric | value | ci_low |
#         │                     ci_high | n (retrieval, generation, trajectory, uncertainty,
#         │                     cost); then "## Belief model", the same table with component
#         │                     (init, update, score) for group; uq_method "-" on the rows of
#         │                     the generation, the uq run (e.g. belief_model/qwen3.5_9b_api_gold,
#         │                     verbalized_confidence) on a uq run's rows; then the extra sections
#         ├── per_query.csv     every per-query value of every group (a uq run's
#         │                     columns prefixed "{run}/")
#         └── generation/       accuracy.jsonl: per-query answer correctness (datasets with
#                               answers); or Auto-ARGUE inputs, cached judgments and
#                               per-query scores.tsv (report datasets)
#
# ============================================================================
# EXAMPLE USAGE
# ============================================================================
#   python experiments/inference/dra_inference.py --stage generate --dataset browsecomp_plus --quiet --limit 196 
#   python experiments/inference/dra_inference.py --stage generate --dataset trqa_test --subset wiki2 --quiet --limit 64

#   The stage runs its methods in this order, whatever the --uq-method order (pipeline.uq_stage):
#   CPU:        verbalized_confidence, sp, perplexity, mte, self_certainty, rupa
#   GPU-1:      tracer, tracer_text (embedder), saup (RoBERTa SQuAD v2 distance model) -> 1 GPU, more GPUs do not help
#   GPU-2:      belief_model, p_true, verb_1s, hedging, dog, sufficient_context, crg   -> vLLM server, one copy per GPU: faster with more GPUs
#   Sampling:   self_consistency, reasoning_consistency, rrr_consistency, r2c          -> rerun the agent: always a GPU for the retriever, + the agent's server on a vllm run; their judge calls on OpenRouter)
#   python experiments/inference/dra_inference.py --stage uq --uq-method belief_model --dataset browsecomp_plus --quiet --limit 200 
#   python experiments/inference/dra_inference.py --stage uq --uq-method belief_model --dataset trqa_test --subset wiki1 --quiet --limit 70

#   python experiments/inference/dra_inference.py --stage uq --uq-method belief_model --uq-model qwen3.5_4b_sft_lr0.0001_s0_ep5 --dataset browsecomp_plus --quiet --limit 200   # an SFT-trained belief model: --uq-model qwen3.5_4b_sft_{run} (local vLLM, needs a GPU)

#   python experiments/inference/dra_inference.py --stage eval --dataset browsecomp_plus --quiet
