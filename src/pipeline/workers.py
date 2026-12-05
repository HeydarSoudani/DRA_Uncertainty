"""The generate stage's per-query run: :func:`run_query`, the one path of
every query, whichever thread of ``pipeline.generate_stage`` runs it."""

import logging
import traceback
from pathlib import Path
from typing import Optional

from utils.run_files.trajectory_logger import TrajectoryLogger
from utils.citations import ranked_cited_docs, with_references_section


logger = logging.getLogger(__name__)


def run_query(agent, run_dir, query_id: str, query_text: str, *, agent_model: str, llm_model: str,
              temperature: float, answer: Optional[str] = None, status_callback=None) -> Optional[dict]:
    """Run one query and save its files under *run_dir*; the one per-query
    path of the generate stage's threads.  Returns the result,
    or None when the query failed: the error is logged and the caller goes
    on with its next query.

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
