"""The uq stage: uncertainty quantification methods over the saved trajectories of a run.

The generate stage runs the agent and saves each query's trajectory
(``trajectory/{qid}.jsonl``) and generation (``generation/{qid}.md``); no
uncertainty method is part of that run, and none changes what the agent
does.  This stage runs each method of ``--uq-method`` (in order) over the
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

Each query's output is appended as one line to ``uq/{run}/queries.jsonl``
(``utils.run_files.append_uq_query``) as soon as the query ends; a method
saving per query (``UQMethod.per_query_files``: the belief model) writes
``uq/{run}/{qid}.jsonl`` (``utils.run_files.save_uq_file``) and its readable
view ``uq/{run}/{qid}.md``.  ``queries.jsonl`` is rewritten with one line
per query before and after a method runs (``compact_uq_queries``).  A query
saved with the method's schema is done: the stage resumes.  A query whose output failed for
a reason other than the method's own reply (an API error, an exception) is
not saved, so the next call runs it again; the stage lists these queries at
its end.  Parallel threads take the queries from one queue, each thread
with its own scorer (its own client and token meter, so each query's tokens
are its own) and its own progress bar (``utils.progress.WorkerBars``).
Ctrl-C or SIGTERM stops the method as the generate stage stops
(``pipeline.workers.run_query_threads``): no new query starts, the queries
in flight end; one ending once a vLLM server of the stage is being stopped
(SIGTERM stops them first), or after a second interrupt, is not saved.

The uq model (``--uq-model``) runs on each method's backend
(``uncertainty_quantification.shared.uq_llm.method_route``: ``api`` for a
few calls per query, ``vllm`` for many).  The methods run in phases
(:func:`method_phase`), whatever the ``--uq-method`` order: those needing no
GPU (no LLM, or the LLM on OpenRouter), then those loading a model of their
own on a GPU (TRACER's embedder; nothing else on the GPUs), then those on
the ``vllm`` uq model, under one server on every GPU (:func:`uq_server`;
its GPUs: ``pipeline.resources.plan_uq_gpus``), then the sampling methods
(the run's agent again; a server of one copy beside the run's agent server
when their LLM is on ``vllm``).  No server at ``$UQ_VLLM_API_BASE`` (a
server of your own).
"""

import contextlib
import io
import logging
import queue
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple

from indexing_corpus_dataset.shared.layout import DATASET_SPECS
from utils.io import atomic_write_text
from utils.progress import WorkerBars
from utils.run_files import append_uq_query, compact_uq_queries, save_uq_file, scan_queries, uq_dir, uq_done_queries
from utils.run_files.run_config import read_run_config

from .run_config import set_uq_config, uq_config_diffs
from .run_plan import RunPlan, uq_options
from .workers import StopFlags, run_query_threads

logger = logging.getLogger(__name__)

# Off a terminal, the seconds without a finished query after which each
# busy worker's query and step are printed (utils.progress.WorkerBars).
QUIET_REPORT_SECONDS = 900.0

#: The uq stage's query threads with workers 0 (auto): per copy of the uq
#: model's local server (it batches its requests), or for an OpenRouter one
#: (it takes them in parallel, within the providers' rate limits).
UQ_AUTO_WORKERS_LOCAL = 64
UQ_AUTO_WORKERS_API = 16


@dataclass
class MethodWork:
    """What one method of the stage has to do (:func:`method_work`), settled
    before any server starts.

    Attributes:
        method:  The ``UQMethod``.
        run:     Its uq run (``UQMethod.run_name``).
        section: Its settings (``UQMethod.settings``), saved as the run's.
        diffs:   How the saved settings differ (non-empty: its files are
                 removed and every finished query runs again).
        todo:    The finished queries without a file of its schema, this
                 call's generated ones first, ``--limit`` applied.
        done:    The finished queries with one (none after other settings).
        stale:   The files of an older schema.
    """
    method: Any
    run: str
    section: Dict[str, Any]
    diffs: List[str]
    todo: List[str]
    done: Set[str]
    stale: Set[str]


#: The phases of the stage (:func:`method_phase`), run in this order.
PHASES = ("no GPU", "own GPU model", "vllm uq model", "sampling")


def method_phase(cls, route) -> int:
    """The phase of the method class *cls* with its LLM's *route*
    (``uq_llm.method_route``): 0 needs no GPU (no LLM, or the LLM on
    OpenRouter), 1 loads a model of its own on a GPU (``needs_gpu``), 2 calls
    the uq model on the stage's vLLM server, 3 runs the run's agent again
    (``runs_agent``)."""
    if cls.runs_agent:
        return 3
    if route is not None and route.backend == "vllm":
        return 2
    return 1 if cls.needs_gpu else 0


def run_uq(plan: RunPlan, verbose: bool, kwargs: dict) -> None:
    """Run every method of ``kwargs["uq_methods"]`` over the run's finished
    trajectories without a file of their own, phase by phase
    (:func:`method_phase`; the ``--uq-method`` order within a phase); the
    other uq runs of the run directory are left as they are.  A method that
    does not apply to the dataset's task is skipped.

    Each method's work (:func:`method_work`) is settled first; the uq
    model's server is started for the methods on ``vllm`` with queries to
    run only.  The sampling methods run last, under a server of their own
    when their LLM is on ``vllm`` (one copy beside a ``vllm`` run's agent
    server); no method reuses a sampling method's files."""
    from uncertainty_quantification import UQContext, method_class
    from uncertainty_quantification.shared.uq_llm import method_route

    run_dir = Path(plan.run_dir)
    saved = read_run_config(run_dir)
    task = DATASET_SPECS[plan.dataset].task
    finished = scan_queries(run_dir)[0]
    works, noted = [], set()
    for name in kwargs["uq_methods"]:
        cls = method_class(name)
        if task not in cls.tasks:
            print(f"\n[UQ] {name}: not for {task} datasets ({plan.dataset}); skipped")
            continue
        route = method_route(cls, kwargs["uq_model"], kwargs["uq_backend"])
        if route is not None:
            print(f"[UQ] {name}: {route.model} ({route.backend}"
                  + (f", not {cls.uq_backend}: {route.why}" if route.why else "") + ")")
            if route.backend == "vllm" and route.model not in noted:
                # Before any settings are read: they record a server not started here.
                _note_running_server(route.model)
                noted.add(route.model)
        method = cls(UQContext(
            dataset=plan.dataset, split=plan.split, run_dir=run_dir, run_config=saved, qrels=plan.qrels,
            corpus_path=kwargs["corpus_path"], data_path=kwargs.get("data_path"),
            uq_model=route.model if route else None, uq_model_name=route.label if route else None,
            verbose=verbose, options=uq_options(kwargs), index_dir=kwargs.get("index_dir"),
        ))
        works.append((method_phase(cls, route), method_work(plan, method, finished)))
    for _phase, work in works:
        if not work.todo:
            _record_settings(run_dir, work)
            print(f"[UQ] {work.run}: no finished trajectory without a file")
    agent_vllm = (saved.get("agent") or {}).get("backend") == "vllm"
    for phase in range(len(PHASES)):
        group = [w for p, w in works if p == phase and w.todo]
        if not group:
            continue
        with uq_server([w.method for w in group], agent_server=phase == 3 and agent_vllm) as gpus:
            for work in group:
                work.method.ctx.gpu_ids = gpus.method_gpus if gpus is not None else None
                _run_method(plan, work, saved, kwargs["uq_workers"], gpus.dp if gpus is not None else 0,
                            gpus.stopping if gpus is not None else None)


def resolve_uq_workers(requested: int, copies: int, method) -> int:
    """*method*'s query threads from ``--workers`` (0 = auto: a method
    running the run's agent sizes them from the agent side inside its
    ``serve``, ``ResamplingMethod.auto_workers``: the generate stage's auto
    threads of its layout divided by its samples per query; any other
    :data:`UQ_AUTO_WORKERS_LOCAL` per copy of the uq model's local server,
    *copies*, :data:`UQ_AUTO_WORKERS_API` without one)."""
    if requested:
        return requested
    if method.runs_agent:
        workers, note = method.auto_workers()
        print(f"[UQ] Auto-selected {workers} query threads ({note})")
        return workers
    workers = UQ_AUTO_WORKERS_LOCAL * copies if copies else UQ_AUTO_WORKERS_API
    print(f"[UQ] Auto-selected {workers} query threads"
          + (f" ({UQ_AUTO_WORKERS_LOCAL} per copy of the uq model's server x {copies})" if copies else ""))
    return workers


def _note_running_server(uq_model: str) -> None:
    """Record (``uq_llm.note_reused_server``) that the ``vllm/`` uq model's
    server is already on its registered port and may be used
    (``$DRA_REUSE_VLLM``): the stage uses it as it is (``VLLMServer.start``),
    its settings unknown.  Nothing for a server at ``$UQ_VLLM_API_BASE``,
    which is never started here."""
    from reasoner_component.vllm_server import require_spec
    from reasoner_component.vllm_server.process import port_in_use, reuse_allowed, served_models
    from uncertainty_quantification.shared.uq_llm import external_server, note_reused_server

    if external_server() or not reuse_allowed():
        return
    spec = require_spec(uq_model)
    if port_in_use(spec.port) and spec.name in [m.get("id") for m in served_models(spec.api_base)]:
        note_reused_server(uq_model)


@contextlib.contextmanager
def uq_server(methods: List[Any], agent_server: bool) -> Iterator[Optional[Any]]:
    """The uq model's local server for *methods* (one phase's, with queries
    to run) when one of them calls it on ``vllm`` (every method has the same
    ``--uq-model``), laid out on the job's GPUs
    (``pipeline.resources.plan_uq_gpus``: room, or GPUs of their own, for
    what the methods load themselves; *agent_server*: the run's agent server
    beside it); yields that plan, None without a server (no method calling
    the ``vllm`` uq model).  Stopped at the end, its GPUs checked free.  At
    ``$UQ_VLLM_API_BASE`` no server is started: yields a plan of one copy on
    no GPU of the job."""
    from uncertainty_quantification.shared.uq_llm import UQ_API_BASE_ENV, external_server, is_local, local_api_base

    local = {m.ctx.uq_model for m in methods if m.ctx.uq_model and is_local(m.ctx.uq_model)}
    if not local:
        yield None
        return
    if len(local) > 1:
        raise ValueError(f"one uq model per stage, got {sorted(local)}")
    uq_model = local.pop()
    from .resources import UQGpuPlan, serve_uq_model

    if external_server():
        print(f"[UQ] uq model {uq_model} at ${UQ_API_BASE_ENV} ({local_api_base(uq_model)}): no server started")
        yield UQGpuPlan(spec=None, server_gpus=[], tp=0, dp=1, method_gpus=None)
        return
    # The methods of a group run one after the other: room for the largest.
    local_gpu_gb = max((m.local_gpu_gb() for m in methods), default=0.0)
    with serve_uq_model(uq_model, local_gpu_gb=local_gpu_gb, agent_server=agent_server) as gpus:
        yield gpus


def method_work(plan: RunPlan, method, finished: Set[str]) -> MethodWork:
    """*method*'s work in the run (:class:`MethodWork`): its settings against
    the saved ones, and the queries of the run (*finished*: those with a
    finished trajectory) not saved with its schema."""
    run_dir = Path(plan.run_dir)
    run = method.run_name(method.ctx.uq_model_name)
    section = method.settings()
    diffs = uq_config_diffs(run_dir, run, section)
    done, stale = (set(), set()) if diffs else uq_done_queries(run_dir, run, method.schema_version)
    todo = [qid for qid in plan.all_questions if qid in finished and qid not in done]
    todo.sort(key=lambda qid: qid not in plan.queries)   # this call's generated queries first
    if plan.limit is not None and plan.limit > 0:
        todo = todo[:plan.limit]
    return MethodWork(method=method, run=run, section=section, diffs=diffs, todo=todo, done=done & finished,
                      stale=stale & finished)


def _record_settings(run_dir: Path, work: MethodWork) -> None:
    """Save *work*'s settings as its run's; other saved ones remove its files
    first."""
    if work.diffs:
        print(f"\n[UQ] Other {work.run} settings than the run's ({'; '.join(work.diffs)}): removing its files "
              f"({uq_dir(run_dir, work.run).relative_to(run_dir)}/) and running every query again")
        # Removed before the new settings are saved: an interrupted call
        # never leaves old files under the new settings.
        shutil.rmtree(uq_dir(run_dir, work.run), ignore_errors=True)
    set_uq_config(run_dir, work.run, work.section)


def uq_run_names(kwargs: dict) -> List[str]:
    """The uq runs of ``kwargs["uq_methods"]`` (``UQMethod.run_name``, the
    label of each method's route, ``uq_llm.method_route``)."""
    from uncertainty_quantification import method_class
    from uncertainty_quantification.shared.uq_llm import method_route

    names = []
    for name in kwargs["uq_methods"]:
        cls = method_class(name)
        route = method_route(cls, kwargs["uq_model"], kwargs["uq_backend"])
        names.append(cls.run_name(route.label if route else None))
    return names


def _run_method(plan: RunPlan, work: MethodWork, saved: Dict[str, Any], workers: int, copies: int,
                stopping: Optional[threading.Event]) -> None:
    """One method with queries to run (*work*), inside its server context
    (where a sampling method checks that the run's agent can run here,
    before its settings are saved or its files removed): its settings, its
    query threads (:func:`resolve_uq_workers`; *copies*: of the uq model's
    local server, *stopping*: its manager's ``stopping``), its batch step,
    then the queries."""
    run_dir = Path(plan.run_dir)
    method, run = work.method, work.run
    with method.serve():
        _record_settings(run_dir, work)
        if work.done:
            print(f"[UQ] {run}: found {len(work.done)} queries saved: skipping them")
        if work.stale:
            print(f"[UQ] {run}: {len(work.stale)} queries saved with an older schema: running them again")
        method.ctx.workers = resolve_uq_workers(workers, copies, method)
        method.prepare()
        print(f"\n[UQ] Running {run} on {len(work.todo)} queries, saving to {uq_dir(run_dir, run)}/...")
        n_done = run_uq_method(
            run_dir, run, method, work.todo,
            retriever_name=saved["searcher"]["retriever_name"], agent_model=saved["agent"]["model"],
            stopping=(stopping, getattr(method, "servers_stopping", None)),
        )
    print(f"[UQ] {run}: completed {n_done}/{len(work.todo)} queries")


def run_uq_method(run_dir: Path, run: str, method, qids: List[str], *, retriever_name: str,
                  agent_model: str, stopping: Tuple[Optional[threading.Event], ...] = ()) -> int:
    """Run *method* over the saved runs of *qids* and save each query's
    output as it ends (``append_uq_query``, or ``save_uq_file`` for a method
    with ``per_query_files``); returns the number of queries saved.

    Args:
        run_dir: The run directory (its ``trajectory/`` and ``generation/``).
        run: The uq run's name (its folder ``uq/{run}/``).
        method: The ``UQMethod`` (prepared); one scorer per worker thread,
            built here before the threads start (only the first prints its
            settings).
        qids: The finished queries not saved with the method's schema.
        retriever_name: The run's retriever (``corpus_doc``).
        agent_model: The run's agent (``shared.NO_TURN_AGENTS``).
        stopping: The ``stopping`` events of the vLLM servers the method
            calls (the uq model's, a sampling method's agent server): a
            query ending once one is set is not saved
            (``pipeline.workers.StopFlags``).
    """
    from uncertainty_quantification.shared import corpus_doc, read_saved_query

    run_dir = Path(run_dir)
    out_dir = uq_dir(run_dir, run)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_query = method.per_query_files
    if not per_query:
        # One line per query before appending (a stale query's line is
        # replaced by its new one at the end).
        compact_uq_queries(run_dir, run)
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

    flags = StopFlags(*stopping)

    def run_one(scorer, qid: str, progress: Callable[[str], None]) -> Optional[str]:
        """None when the query's files are saved, else what failed."""
        saved = read_saved_query(run_dir, qid, agent_model)
        if saved is None:
            return "no finished trajectory"
        out = scorer.score(saved, docs_of, progress)
        if not flags.keep():
            # It may have failed by the stop: run again by the next uq stage.
            return "the stage stopped meanwhile"
        if out.failed:
            logger.warning("%s of %s not saved (%s failed); the next uq stage runs it again", run, qid, out.failed)
            return out.failed
        if not per_query:
            if out.md is not None:
                raise ValueError(f"{method.name} returned a readable view: only a method with per_query_files writes one")
            append_uq_query(run_dir, run, qid, saved.question, method.schema_version, out.meta, out.steps, out.final)
            return None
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
        while not flags.stop.is_set():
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

    try:
        run_query_threads(workers, run_worker, todo, flags, name="uq")
    finally:
        bars.close()
        if not per_query:
            compact_uq_queries(run_dir, run)
    if not_saved:
        shown = sorted(not_saved)[:20]
        print(f"[UQ] {run}: {len(not_saved)} queries not saved (run again by the next uq stage): "
              + "; ".join(f"{q} ({not_saved[q]})" for q in shown) + (" ..." if len(not_saved) > 20 else ""))
    return len(qids) - len(not_saved)
