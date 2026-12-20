"""The stages of a run and its plan: what a run works on, settled before
any model is loaded."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from data_component.dataset_loaders import load_qrels, load_split, queries_file
from data_component.layout import DATASET_SPECS, build_dataset_dir_name, index_path, resolve_split_id
from utils.run_files import scan_queries

from .run_config import (
    build_run_config,
    prompt_date,
    build_run_name_for_pipeline,
    check_run_config,
    check_run_dataset,
    update_run_config_evaluation,
)

#: The stages of a run (``--stage``; see ``experiments/inference/dra_inference.py``).
STAGES = ("generate", "uq", "eval", "all")
GENERATES = ("generate", "all")
QUANTIFIES = ("uq", "all")

#: The method-specific CLI settings given to the uq methods
#: (``UQContext.options``, ``UQMethod.check_inputs``).
UQ_OPTION_KEYS = ("belief_source", "max_beliefs")


def uq_options(kwargs: dict) -> dict:
    """The method-specific settings of the pipeline *kwargs*."""
    return {k: kwargs.get(k) for k in UQ_OPTION_KEYS}


def _check_uq_gpus(classes, routes) -> None:
    """Stop before any query runs when a uq method needs a GPU of the job
    and none is visible: one loading a model of its own
    (``UQMethod.needs_gpu``) or calling its LLM on the stage's vLLM server
    (*routes*: ``uq_llm.method_route`` by method; none at
    ``$UQ_VLLM_API_BASE``).  The sampling methods check theirs in their
    ``serve``."""
    from uncertainty_quantification.shared.uq_llm import external_server

    from .resources import count_gpus

    need = [cls.name for cls in classes if cls.needs_gpu]
    need += [cls.name for cls in classes if routes[cls.name] is not None and routes[cls.name].backend == "vllm"
             and not cls.runs_agent and not external_server()]
    # Not torch's view: CUDA started now would keep every GPU before the
    # stage's plan restricts them.
    if need and not count_gpus():
        raise SystemExit(f"{', '.join(need)}: a GPU of the job is needed (an embedder, or the uq model's vLLM server), "
                         "none is visible (run the uq stage in a GPU job: scripts/experiments/run_dra_inference_gpu.sh)")


def _check_logprobs(run_dir: str, run_config: dict, methods, task: str) -> None:
    """Stop when a method reading the agent's token logprobs
    (``UQMethod.needs_logprobs``) is asked of a run whose agent saved none
    (an API agent): the saved ``run_config.json``'s agent section, else this
    call's (a run generated in this call)."""
    from uncertainty_quantification import method_class
    from uncertainty_quantification.shared.agent_logprobs import run_has_logprobs
    from utils.run_files.run_config import read_run_config

    needing = [n for n in methods if method_class(n).needs_logprobs and task in method_class(n).tasks]
    if not needing:
        return
    saved = read_run_config(run_dir)
    if not run_has_logprobs(saved if saved.get("agent") else run_config):
        raise SystemExit(f"{', '.join(needing)} read the agent's token logprobs (logprobs/{{qid}}.npz): "
                         f"{run_dir} has none (an agent on --agent-backend api; generate on vllm)")


# Retrievers whose hits are read from the corpus file by row (DenseRetriever).
_SPARSE_RETRIEVERS = ("bm25", "rerank_l6", "rerank_l12", "spladepp", "spladev3")


def check_search_inputs(dataset: str, split: str, corpus_path: str, index_dir: Optional[str] = None,
                        retriever: Optional[str] = None) -> None:
    """Stop when the corpus of the run (and, given *index_dir* and
    *retriever*, the retriever's index over it: the generate stage) is not
    on disk, naming each missing file.  The uq stage reads documents from
    the corpus by id and needs no index."""
    missing = [("corpus", Path(corpus_path))]
    if index_dir is not None and retriever is not None:
        missing.append((f"{retriever} index", index_path(retriever, index_dir, corpus_path)))
    missing = [(what, path) for what, path in missing if not path.exists()]
    if missing:
        raise SystemExit(f"{dataset} {split}: " + "; ".join(f"the {what} {path} is not on disk" for what, path in missing)
                         + " (download the corpus and build its index first: README.md, Data and indices)")


@dataclass
class RunPlan:
    """What a run works on, settled before any model is loaded (see
    :func:`prepare_run`)."""
    dataset: str
    split: str                      # file-level split id, e.g. "wiki2"
    queries: Dict[str, str]         # the queries still to generate (resume and --limit applied)
    all_questions: Dict[str, str]   # every query of the split, for accuracy evaluation
    qrels: Dict[str, Dict[str, int]]         # at min_relevance_score
    answers: Dict[str, str]
    run_dir: str
    limit: Optional[int]            # --limit: the cap of each stage's queries
    # The date gpt-oss's prompt states on the run's vLLM server (the saved
    # run's on a resume); None for other runs (run_config.prompt_date).
    prompt_date: Optional[str] = None


def prepare_run(data_path: str, output_path: str, agent_model: str, subset: Optional[str] = None,
                dataset_year: Optional[str] = None, query_key: Optional[str] = None,
                limit: Optional[int] = None, **kwargs) -> RunPlan:
    """Load the split, name the run directory and find the queries left to
    generate (the generate stage).

    Done before any model, retriever or vLLM server is set up, so a run with
    nothing left to generate sets up none.

    Args:
        data_path:     Path to dataset directory.
        output_path:   Root path for saving results.
        agent_model:  Agent to use (internal name); one of ALL_AGENTS.
        subset:        Dataset subset identifier, e.g. "news" or "technical"
                       for neuclir, "wiki2" for trqa_test.
        dataset_year:  Dataset year (neuclir "2024", ragtime "2025").
        query_key:     Key in each JSONL query record to use as the query text.
                       None = the dataset's default (layout.DATASET_SPECS),
                       e.g. "request" for neuclir.  Records without the key
                       are not run.
        limit:         Cap the number of queries (for quick tests), applied
                       to the queries left to generate.
        **kwargs:      The pipeline kwargs (``assemble_pipeline_kwargs``).

    ``limit`` and ``query_ids_file`` choose which queries the generate and
    uq stages run; the evaluation always scores every finished query of
    the run directory (``pipeline.runner.run_pipeline``).
    """
    from deep_research_agents.agents import ALL_AGENTS

    if agent_model not in ALL_AGENTS:
        raise ValueError(
            f"Unknown agent_model '{agent_model}'. Choose from: {', '.join(ALL_AGENTS)}"
        )
    kwargs = dict(kwargs)

    # ==================== Resolve file-level dataset identifier ====================
    # Build the split string used to locate queries/qrels files on disk
    # (e.g. "2024_news", "2025", "wiki2"); see resolve_split_id.
    dataset = kwargs.pop("dataset")
    qrels_data_path = kwargs.pop("qrels_data_path", None) or data_path
    try:
        file_data_set = resolve_split_id(dataset, dataset_year, subset)
    except ValueError as exc:
        raise SystemExit(str(exc))

    if query_key is None:
        query_key = DATASET_SPECS[dataset].query_key

    # A missing queries file stops the run (instead of an empty split).
    if queries_file(data_path, file_data_set, dataset) is None:
        raise SystemExit(f"{dataset} {file_data_set}: no queries file under {Path(data_path) / 'queries'} "
                         "(download or build the dataset first: README.md, Data and indices)")

    # ==================== Load Dataset ====================
    # The qrels are read once; the evaluation and the uq methods use the
    # grades at min_relevance_score.  Only queries with a relevant doc are
    # run, but on a dataset that runs every query (DatasetSpec.qrels_required
    # False: bamboogle, which has no qrels).
    queries, all_qrels, answers = load_split(data_path, file_data_set, query_key=query_key, dataset=dataset)
    if qrels_data_path != data_path:
        all_qrels = load_qrels(qrels_data_path, file_data_set, dataset=dataset)
    min_rel_score = kwargs.get("min_relevance_score")
    qrels = {}
    for qid, docs in all_qrels.items():
        kept = {did: rel for did, rel in docs.items() if min_rel_score is None or rel >= min_rel_score}
        if kept:
            qrels[qid] = kept
    if DATASET_SPECS[dataset].qrels_required:
        queries = {qid: q for qid, q in queries.items() if qid in qrels}
        if not queries:
            raise SystemExit(f"{dataset} {file_data_set}: no query with a relevant document "
                             f"(qrels at min_relevance_score {min_rel_score}) in {data_path}")
    else:
        if not queries:
            raise SystemExit(f"{dataset} {file_data_set}: no query in {data_path}")
        qrels = {qid: docs for qid, docs in qrels.items() if qid in queries}
        print(f"{dataset}: every query is run; {len(qrels)} of {len(queries)} have a relevant document "
              "(what is scored against the qrels covers those)")
    if answers:
        print(f"Loaded {len(answers)} ground-truth answers (accuracy evaluation available)")

    # Only the queries listed in the file (one id per line).
    query_ids_file = kwargs.pop("query_ids_file", None)
    if query_ids_file:
        wanted = {line.strip() for line in Path(query_ids_file).read_text().splitlines() if line.strip()}
        queries = {qid: q for qid, q in queries.items() if qid in wanted}
        print(f"Kept {len(queries)} queries listed in {query_ids_file} ({len(wanted)} ids)")

    # Keep the full set of questions for accuracy evaluation (before resume filtering)
    all_questions = dict(queries)

    stage = kwargs["stage"]
    if stage in QUANTIFIES:
        # Each method's inputs, before any query runs: the corpus for a
        # method that reads the documents, its LLM's route, the method's own
        # checks, then the GPUs the methods need.
        from uncertainty_quantification import method_class
        from uncertainty_quantification.shared.uq_llm import method_route
        task = DATASET_SPECS[dataset].task
        classes = [cls for cls in (method_class(name) for name in kwargs["uq_methods"]) if task in cls.tasks]
        if any(cls.reads_documents for cls in classes):
            check_search_inputs(dataset, file_data_set, kwargs["corpus_path"])
        routes = {cls.name: method_route(cls, kwargs["uq_model"], kwargs["uq_backend"]) for cls in classes}
        for cls in classes:
            route = routes[cls.name]
            cls.check_inputs(dataset, file_data_set, data_path, route.model if route else None, uq_options(kwargs))
        _check_uq_gpus(classes, routes)

    # ==================== Resume: skip already-generated queries ====================
    # Named and recorded by the CLI --agent-model name (oss_20b, not oss).
    llm_model = kwargs.pop("llm_model")
    agent_model_cli = kwargs.pop("agent_model_cli")
    run_name = build_run_name_for_pipeline(agent_model=agent_model_cli, llm_model=llm_model, **kwargs)
    dataset_dir = build_dataset_dir_name(dataset, file_data_set, query_key, kwargs["retriever_name"])
    run_dir = str(Path(output_path) / dataset_dir / run_name)

    print(f"\n{'=' * 80}")
    print(f"[OUTPUT] Loading/saving results from: {run_dir}")
    print(f"{'=' * 80}")

    date = prompt_date(run_dir, agent_model_cli, kwargs["agent_backend"])
    run_config = build_run_config(
        agent_model_cli, llm_model, dataset=dataset, split=file_data_set, query_key=query_key,
        prompt_date=date, **kwargs,
    )
    if stage in GENERATES:
        # Every trajectory of the run directory is generated with the same
        # settings: a resume with other ones stops here, before any query runs.
        check_run_config(run_dir, run_config)
    else:
        # The uq and eval stages read the saved run with this call's
        # qrels and corpus (the dataset section, which must be the run's);
        # only the evaluation settings (e.g. the judge) may change.
        check_run_dataset(run_dir, run_config)
        update_run_config_evaluation(run_dir, run_config)
    if stage in QUANTIFIES:
        _check_logprobs(run_dir, run_config, kwargs["uq_methods"], DATASET_SPECS[dataset].task)

    if stage not in GENERATES:
        queries = {}
    else:
        generated = scan_queries(run_dir)[0]
        if generated:
            print(f"Found {len(generated)} already generated queries — skipping them")
            original_count = len(queries)
            queries = {qid: q for qid, q in queries.items() if qid not in generated}
            print(f"Remaining: {len(queries)} queries (skipped {original_count - len(queries)})")
        if limit is not None and limit > 0:
            queries = dict(list(queries.items())[:limit])
            print(f"Limited to {len(queries)} queries for testing")
        if not queries:
            print("All queries already generated")
        else:
            retriever = kwargs["retriever_name"]
            check_search_inputs(dataset, file_data_set, kwargs["corpus_path"],
                                kwargs["index_dir"], retriever)
            if retriever not in _SPARSE_RETRIEVERS:
                # The row offsets of the corpus, built once here (minutes for
                # the largest corpus) rather than by every generate worker.
                from data_component.doc_lookup import CorpusLookup
                CorpusLookup(kwargs["corpus_path"]).ensure_index()

    return RunPlan(
        dataset=dataset, split=file_data_set, queries=queries,
        all_questions=all_questions, qrels=qrels, answers=answers,
        run_dir=run_dir, limit=limit, prompt_date=date,
    )
