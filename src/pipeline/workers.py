"""The stages' query threads and the generate stage's per-query run.

:func:`run_query_threads` runs a stage's worker threads over one queue of
queries, stopped by Ctrl-C or SIGTERM (:class:`StopFlags`): the generate
stage's (``pipeline.generate_stage``) and the uq stage's
(``pipeline.uq_stage``).  :func:`run_query` is the one path of every query
of the generate stage, whichever thread runs it.
"""

import json
import logging
import queue
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Callable, Optional

from utils.run_files.trajectory_logger import TrajectoryLogger
from utils.citations import ranked_cited_docs, with_references_section


logger = logging.getLogger(__name__)


class StopFlags:
    """How a stage's query threads stop (:func:`run_query_threads`).

    ``stop``: set on an interrupt (Ctrl-C, SIGTERM, a worker's error): no
    new query starts.  ``abandoned``: set on a second one: the stage no
    longer waits.  :meth:`keep` says whether a query that ends now is saved:
    not after ``abandoned``, nor once one of the vLLM servers it may have
    called is being stopped (*stopping*: ``VLLMServerManager.stopping``;
    SIGTERM stops them first), since it may have failed by the stop.
    """

    def __init__(self, *stopping: Optional[threading.Event]) -> None:
        self.stop = threading.Event()
        self.abandoned = threading.Event()
        self._stopping = [event for event in stopping if event is not None]

    def keep(self) -> bool:
        return not self.abandoned.is_set() and not any(event.is_set() for event in self._stopping)


def run_query_threads(workers: int, run_worker: Callable[[int], None], todo: "queue.SimpleQueue",
                      flags: StopFlags, *, name: str) -> None:
    """Run ``run_worker(i)`` for i < *workers* in threads, each taking the
    next query from *todo* until it is empty or ``flags.stop`` is set.

    On Ctrl-C, SIGTERM (raised here: ``reasoner_component.vllm_server``) or
    a worker's error: no new query starts (``flags.stop``, *todo* emptied:
    its queries stay unfinished, run again on resume), the queries in flight
    end, then the exception is raised again; a second interrupt stops
    waiting at once (``flags.abandoned``)."""
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=name)
    futures = [pool.submit(run_worker, i) for i in range(workers)]
    try:
        for future in futures:
            future.result()
    except BaseException:
        flags.stop.set()
        _drain(todo)
        print("\n[Stop] No new query starts; waiting for the queries in flight to end (saved unless the vLLM "
              "servers are stopping; interrupt again to stop now, without saving them)", flush=True)
        try:
            wait(futures)
        except BaseException:
            flags.abandoned.set()
            raise
        raise
    finally:
        pool.shutdown(wait=False)


def _drain(todo: "queue.SimpleQueue") -> None:
    """Empty *todo*: its queries are left unfinished (run again on resume)."""
    while True:
        try:
            todo.get_nowait()
        except queue.Empty:
            return


def run_query(agent, run_dir, query_id: str, query_text: str, *, agent_model: str, llm_model: str,
              temperature: float, answer: Optional[str] = None, status_callback=None,
              keep: Optional[Callable[[], bool]] = None) -> Optional[dict]:
    """Run one query and save its files under *run_dir*; the one per-query
    path of the generate stage's threads.  Returns the result,
    or None when the query failed: the error is logged and the caller goes
    on with its next query.  *keep* false when the query ends: not saved
    either (the stage stopped meanwhile: the agent may have met its servers
    stopping), None returned.

    The trajectory is streamed to ``trajectory/{qid}.jsonl`` and ``.md`` as
    it happens, so an interrupted query still leaves its work on disk; the
    result gets its cited-doc list and a References section, then
    ``utils.run_files.save_query_outputs`` writes every file.  A query
    that fails before the trajectory meta line is written stays unfinished
    and is run again on resume.
    """
    from utils.run_files import save_query_outputs

    try:
        traj_logger = TrajectoryLogger(
            Path(run_dir) / "trajectory", query_id, query_text,
            agent_name=agent_model, model=llm_model, answer=answer,
        )
        result = agent.run_single(
            query_id=query_id,
            query_text=query_text,
            temperature=temperature,
            status_callback=status_callback,
            trajectory_logger=traj_logger,
        )
        if result is None:
            return None
        if keep is not None and not keep():
            logger.warning("Query %s ended after the stage stopped: not saved (run again on resume)", query_id)
            return None
        # The uncertainty-aware agent's belief records, saved before the
        # query's files (a query with a finished trajectory has them).
        belief = result.pop("belief", None)
        if belief is not None:
            from uncertainty_quantification.methods.belief_model import save_live_belief
            save_live_belief(run_dir, query_id, query_text, belief)
        # Its conversation as sent (``chat/{qid}.json``): the sample of its training.
        chat = result.pop("chat", None)
        if chat is not None:
            from utils.io import atomic_write_text
            path = Path(run_dir) / "chat" / f"{query_id}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(path, json.dumps(chat, ensure_ascii=False))
        result["cited_docs_ranked_list"] = ranked_cited_docs(result)
        # The generation as the agent returned it, before the References
        # section (which also renumbers docid citations): the answer the
        # uq stage reads (trajectory meta line).
        result["agent_generation"] = result["generation"]
        # Append a References section to the generation (CPMReport already has one)
        result["generation"] = with_references_section(result)
        save_query_outputs(run_dir, query_id, query_text, result)
        return result
    except Exception as exc:
        logger.error("Query %s failed: %s", query_id, exc)
        traceback.print_exc()
        return None
