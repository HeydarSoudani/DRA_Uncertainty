"""The uq stage: uncertainty quantification methods over the saved trajectories of a run.

The generate stage runs the agent and saves each query's trajectory
(``trajectory/{qid}.jsonl``) and generation (``generation/{qid}.md``); no
uncertainty method is part of that run, and none changes what the agent
does.  This stage runs each method of ``--uq-method`` (in order, a method
after the ones whose files it reuses: ``method_order``) over the
finished queries: it reads each query's saved run back
(``uncertainty_quantification.shared.read_saved_query``: per search
iteration its queries, the documents it showed and the agent's turn, then
the answer turn) and gives it to the method's scorer, with the documents'
text read from the corpus by id (``CorpusLookup``, shaped as the run's
retriever returns a document, ``shared.corpus_doc``) for a method that
reads them.  Nothing is retrieved again and no agent runs, except in the
sampling methods (``uncertainty_quantification.shared.resampling``), which
rebuild the run's agent and search tool and run the agent again from
saved prefixes; the generation itself is never changed.

:func:`run_uq` is the stage: per method its run (``UQMethod.run_name``:
``{method}/{model}`` or ``{method}``), its settings in ``run_config.json``
(``uq_methods``; other saved settings remove the run's files and run every
query again), the queries left, then :func:`run_uq_method`.

Each query's output goes to ``uq/{run}/{qid}.jsonl``
(``utils.run_files.save_uq_file``), its readable view, when the method
writes one, to ``uq/{run}/{qid}.md``.  A query whose file exists with the
method's schema is done: the stage resumes.  A query whose output failed for
a reason other than the method's own reply (an API error, an exception) is
not saved, so the next call runs it again; the stage lists these queries at
its end.  Parallel threads take the queries from one queue, each thread
with its own scorer (its own client and token meter, so each query's tokens
are its own) and its own progress bar (``utils.progress.WorkerBars``).

The uq model (``--uq-model`` on ``--uq-backend``): on ``vllm`` one server
for the whole stage, started before the first method and stopped after the
last (:func:`uq_server`; its GPUs: ``pipeline.resources.plan_uq_gpus``),
so every method calls the same server; on ``api``, OpenRouter (no GPU).
"""

import contextlib
import io
import logging
import queue
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

from indexing_corpus_dataset.shared.layout import DATASET_SPECS
from utils.io import atomic_write_text
from utils.progress import WorkerBars
from utils.run_files import save_uq_file, scan_queries, uq_dir, uq_done_queries
from utils.run_files.run_config import read_run_config

from .run_config import set_uq_config, uq_config_diffs
from .run_plan import RunPlan, uq_options

logger = logging.getLogger(__name__)

# Off a terminal, the seconds without a finished query after which each
# busy worker's query and step are printed (utils.progress.WorkerBars).
QUIET_REPORT_SECONDS = 900.0

#: The uq stage's query threads with workers 0 (auto): per copy of the uq
#: model's local server (it batches its requests), or for an OpenRouter one
#: (it takes them in parallel, within the providers' rate limits).
UQ_AUTO_WORKERS_LOCAL = 64
UQ_AUTO_WORKERS_API = 16


def run_uq(plan: RunPlan, verbose: bool, kwargs: dict) -> None:
    """Run every method of ``kwargs["uq_methods"]`` (``method_order``) over the
    run's finished trajectories without a file of their own; the other uq
    runs of the run directory are left as they are.  A method that does not
    apply to the dataset's task is skipped."""
    from uncertainty_quantification import UQContext, method_class

    run_dir = Path(plan.run_dir)
    saved = read_run_config(run_dir)
    task = DATASET_SPECS[plan.dataset].task
    methods = []
    for name in method_order(kwargs["uq_methods"]):
        cls = method_class(name)
        if task not in cls.tasks:
            print(f"\n[UQ] {name}: not for {task} datasets ({plan.dataset}); skipped")
            continue
        methods.append(cls(UQContext(
            dataset=plan.dataset, split=plan.split, run_dir=run_dir, run_config=saved, qrels=plan.qrels,
            corpus_path=kwargs["corpus_path"], data_path=kwargs.get("data_path"),
            uq_model=kwargs["uq_model"] if cls.uses_llm else None,
            uq_model_name=kwargs["uq_model_name"] if cls.uses_llm else None,
            verbose=verbose, options=uq_options(kwargs), index_dir=kwargs.get("index_dir"),
        )))
    with uq_server(kwargs["uq_model"], methods, saved, plan) as gpus:
        workers = resolve_uq_workers(kwargs["uq_workers"], gpus.dp if gpus is not None else 0)
        for method in methods:
            method.ctx.workers = workers
            method.ctx.gpu_ids = gpus.method_gpus if gpus is not None else None
            _run_method(plan, method, saved)


def resolve_uq_workers(requested: int, copies: int) -> int:
    """The uq stage's query threads from ``--workers`` (0 = auto:
    :data:`UQ_AUTO_WORKERS_LOCAL` per copy of the uq model's local server,
    *copies*; :data:`UQ_AUTO_WORKERS_API` without one)."""
    if requested:
        return requested
    workers = UQ_AUTO_WORKERS_LOCAL * copies if copies else UQ_AUTO_WORKERS_API
    print(f"[UQ] Auto-selected {workers} query threads"
          + (f" ({UQ_AUTO_WORKERS_LOCAL} per copy of the uq model's server x {copies})" if copies else ""))
    return workers


@contextlib.contextmanager
def uq_server(uq_model: Optional[str], methods: List[Any], saved: Dict[str, Any],
              plan: RunPlan) -> Iterator[Optional[Any]]:
    """The uq model's local server for the stage (a ``vllm/`` *uq_model*)
    when a method of *methods* calls it and has queries to run
    (:func:`_has_work`), laid out on the job's GPUs
    (``pipeline.resources.plan_uq_gpus``: room, or GPUs of their own, for
    what the methods load themselves); yields that plan, None without a
    server (an API uq model, or nothing to run).  Stopped at the end, its
    GPUs checked free."""
    from uncertainty_quantification.shared.uq_llm import is_local

    calling = [m for m in methods if m.uses_llm]
    if not (uq_model and is_local(uq_model) and any(_has_work(m, plan) for m in calling)):
        yield None
        return
    from .resources import serve_uq_model

    agent_backend = (saved.get("agent") or {}).get("backend")
    with serve_uq_model(uq_model, local_gpu=any(m.local_gpu for m in methods),
                        agent_server=any(m.runs_agent for m in methods) and agent_backend == "vllm") as gpus:
        yield gpus


def _has_work(method, plan: RunPlan) -> bool:
    """Whether *method* has queries to run (:func:`_run_method`'s): other
    saved settings (every finished query again), or a finished query of the
    run without a file of its schema."""
    run_dir = Path(plan.run_dir)
    finished = scan_queries(run_dir)[0] & set(plan.all_questions)
    if not finished:
        return False
    run = method.run_name(method.ctx.uq_model_name)
    if uq_config_diffs(run_dir, run, method.settings()):
        return True
    done, _stale = uq_done_queries(run_dir, run, method.schema_version)
    return bool(finished - done)


def method_order(names: List[str]) -> List[str]:
    """*names* in the order they run: as given, but a method after the ones
    of *names* it reuses (``UQMethod.reuses``), said when that moves one."""
    from uncertainty_quantification import method_class

    order: List[str] = []

    def place(name: str) -> None:
        if name in order:
            return
        for first in method_class(name).reuses:
            if first in names:
                place(first)
        order.append(name)

    for name in names:
        place(name)
    if order != list(names):
        print(f"[UQ] Methods run as {', '.join(order)}: a method after the ones whose files it reuses")
    return order


def uq_run_names(kwargs: dict) -> List[str]:
    """The uq runs of ``kwargs["uq_methods"]`` (``UQMethod.run_name``)."""
    from uncertainty_quantification import method_class
    return [method_class(n).run_name(kwargs["uq_model_name"]) for n in kwargs["uq_methods"]]


def _run_method(plan: RunPlan, method, saved: Dict[str, Any]) -> None:
    """One method: its settings (other saved ones remove its files first),
    the finished queries without a file of its schema (``--limit``: the
    queries this call generated first), then its batch step and the
    queries, inside the method's server context."""
    run_dir = Path(plan.run_dir)
    run = method.run_name(method.ctx.uq_model_name)
    section = method.settings()
    diffs = uq_config_diffs(run_dir, run, section)
    if diffs:
        print(f"\n[UQ] Other {run} settings than the run's ({'; '.join(diffs)}): removing its files "
              f"({uq_dir(run_dir, run).relative_to(run_dir)}/) and running every query again")
        # Removed before the new settings are saved: an interrupted call
        # never leaves old files under the new settings.
        shutil.rmtree(uq_dir(run_dir, run), ignore_errors=True)
    set_uq_config(run_dir, run, section)

    finished = scan_queries(run_dir)[0]
    done, stale = uq_done_queries(run_dir, run, method.schema_version)
    todo = [qid for qid in plan.all_questions if qid in finished and qid not in done]
    todo.sort(key=lambda qid: qid not in plan.queries)   # this call's generated queries first
    if done:
        print(f"[UQ] {run}: found {len(done & finished)} queries with a file — skipping them")
    if stale & finished:
        print(f"[UQ] {run}: {len(stale & finished)} files of an older schema: running those queries again")
    if plan.limit is not None and plan.limit > 0:
        todo = todo[:plan.limit]
    if not todo:
        print(f"[UQ] {run}: no finished trajectory without a file")
        return

    with method.serve():
        method.prepare()
        print(f"\n[UQ] Running {run} on {len(todo)} queries, saving to {uq_dir(run_dir, run)}/...")
        n_done = run_uq_method(
            run_dir, run, method, todo,
            retriever_name=saved["searcher"]["retriever_name"], agent_model=saved["agent"]["model"],
        )
    print(f"[UQ] {run}: completed {n_done}/{len(todo)} queries")


def run_uq_method(run_dir: Path, run: str, method, qids: List[str], *, retriever_name: str,
                  agent_model: str) -> int:
    """Run *method* over the saved runs of *qids* and save each query's
    files; returns the number of queries saved.

    Args:
        run_dir: The run directory (its ``trajectory/`` and ``generation/``).
        run: The uq run's name (its folder ``uq/{run}/``).
        method: The ``UQMethod`` (prepared); one scorer per worker thread,
            built here before the threads start (only the first prints its
            settings).
        qids: The finished queries without a file.
        retriever_name: The run's retriever (``corpus_doc``).
        agent_model: The run's agent (``shared.NO_TURN_AGENTS``).
    """
    from uncertainty_quantification.shared import corpus_doc, read_saved_query

    run_dir = Path(run_dir)
    out_dir = uq_dir(run_dir, run)
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_of: Optional[Callable[[List[str]], List[Dict[str, Any]]]] = None
    if method.reads_documents:
        from indexing_corpus_dataset.shared.doc_lookup import CorpusLookup
        lookup = CorpusLookup(method.ctx.corpus_path)
        lookup.ensure_index()

        def docs_of(doc_ids: List[str]) -> List[Dict[str, Any]]:
            contents = lookup.contents(doc_ids)
            return [corpus_doc(i, contents.get(i, ""), retriever_name) for i in doc_ids]

    workers = max(1, min(method.ctx.workers, len(qids)))
    # One queue: a worker takes the next query when it is free, so a slow
    # query holds up only its own worker.
    todo: "queue.SimpleQueue[str]" = queue.SimpleQueue()
    for qid in qids:
        todo.put(qid)
    scorers = [method.new_scorer()]
    with contextlib.redirect_stdout(io.StringIO()):
        scorers += [method.new_scorer() for _ in range(workers - 1)]

    def run_one(scorer, qid: str, progress: Callable[[str], None]) -> Optional[str]:
        """None when the query's files are saved, else what failed."""
        saved = read_saved_query(run_dir, qid, agent_model)
        if saved is None:
            return "no finished trajectory"
        out = scorer.score(saved, docs_of, progress)
        if out.failed:
            logger.warning("%s of %s not saved (%s failed); the next uq stage runs it again", run, qid, out.failed)
            return out.failed
        # The .jsonl last: it marks the query as done.
        if out.md is not None:
            atomic_write_text(out_dir / f"{qid}.md", out.md)
        save_uq_file(run_dir, run, qid, saved.question, method.schema_version, out.meta, out.steps, out.final)
        return None

    # Verbose prints each query's output, which live bars would scramble:
    # one line per finished query instead.
    bars = WorkerBars([len(qids)], run, live=False if method.ctx.verbose else None,
                      queue_workers=workers, quiet_report=QUIET_REPORT_SECONDS)
    not_saved: Dict[str, str] = {}

    def run_worker(worker: int) -> None:
        while True:
            try:
                qid = todo.get_nowait()
            except queue.Empty:
                return
            bars.status(worker, f"{qid}, starting")
            try:
                failed = run_one(scorers[worker], qid, lambda text, q=qid: bars.status(worker, f"{q}, {text}"))
            except Exception as exc:
                logger.error("%s failed for %s: %s", run, qid, exc, exc_info=True)
                failed = f"{type(exc).__name__}: {exc}"
            if failed:
                not_saved[qid] = failed
            bars.done(worker, qid, f"not saved: {failed}" if failed else "saved")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in [pool.submit(run_worker, i) for i in range(workers)]:
            future.result()
    bars.close()
    if not_saved:
        shown = sorted(not_saved)[:20]
        print(f"[UQ] {run}: {len(not_saved)} queries not saved (run again by the next uq stage): "
              + "; ".join(f"{q} ({not_saved[q]})" for q in shown) + (" ..." if len(not_saved) > 20 else ""))
    return len(qids) - len(not_saved)
