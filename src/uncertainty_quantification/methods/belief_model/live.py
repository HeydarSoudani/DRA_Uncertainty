"""The belief model run live in an agent's loop: :class:`LiveBelief`.

The uq stage runs the belief model over a saved trajectory and never changes
what the agent does (``method.BeliefScorer``).  An uncertainty-aware agent
(``deep_research_agents.agents.belief_dra``) reads the belief instead: after
each search it is shown the belief the frozen belief model holds, in a block
of its own.  ``LiveBelief`` is that belief model of one agent, called with
what the uq stage would read from the saved trajectory, in the same order:

    start          the query's beliefs (``BeliefModel.reset``); the block b_0
    after_search   one update on the search iteration's turn and documents
                   (``BeliefModel.observe``); the block b_t
    finish         the final update on the answer turn's reasoning and the
                   final score of the answer (``BeliefModel.finish_answer``)

so the records it keeps (:meth:`records`: ``meta``, ``steps``, ``final``)
are those of the uq method ``belief_model`` on the same trajectory (the
agent's RL skips ``finish``: its reward reads no record).

The block is the belief as text (``views.belief_text.format_statements``):
each belief's id and statement, one line each, descriptive only.  The agent
never sees the passages assigned to a candidate, the proposals, s_t or any
gold signal.

A call that failed for the API or the server (not for the model's reply:
``call_failed``, ``beliefs_call_failed``), or a query without beliefs,
raises :class:`BeliefFailed`: the agent's query fails, is not saved and runs
again on resume, as the uq stage leaves such a query unsaved.  A reply that
did not parse is the model's: the belief stays as it was and the block shows
it.

The generate stage saves a query's records (:func:`save_live_belief`) as
``{run_dir}/belief_live/{query_id}.jsonl``: one ``meta`` line, one ``step``
line per record of ``steps`` (the search iterations, then the final update),
then the ``final`` line (s_T: its ``certainty``), each with its ``record``
key, and the readable belief ``{query_id}.md``.  They are not a uq run of the run directory (``uq/``): the
uq stage and the evaluation leave them as they are.
"""

import json
from pathlib import Path

from typing import Any, Dict, List, Optional, Tuple

from ...shared.agent_turn import agent_turn_text, answer_reasoning
from .belief_model import BeliefModel, call_failed
from .core.types import STATUS_PROBABILITY
from .init.sources import beliefs_call_failed


class BeliefFailed(RuntimeError):
    """The belief model of an agent's query failed for a reason other than
    its reply (the beliefs, a call that raised before any reply)."""


def status_scale() -> Tuple[str, ...]:
    """The words of the WEP scale a statement is written with, least
    certain first (``STATUS_PROBABILITY``)."""
    return tuple(sorted(STATUS_PROBABILITY, key=STATUS_PROBABILITY.get))


class LiveBelief:
    """One agent's belief model (see the module docstring).  Not shared
    between threads: it holds the belief of the agent's current query."""

    def __init__(self, model: BeliefModel) -> None:
        self.model = model

    @property
    def scale(self) -> Tuple[str, ...]:
        return status_scale()

    def start(self, query_id: Optional[str], question: str) -> str:
        """Make the query's beliefs; the block b_0 (every belief unknown)."""
        self.model.reset(query_id=query_id, query=question)
        info = self.model.init_summary().get("belief_info") or {}
        if beliefs_call_failed(info):
            raise BeliefFailed(f"belief init call failed: {info.get('errors')}")
        return self._block("no beliefs")

    def after_search(self, subqueries: List[str], docs: List[Dict[str, Any]], iter_num: int,
                     think: Optional[str]) -> str:
        """Update the belief on one search iteration (its queries, the
        documents the agent was shown, its reasoning *think*); the block b_t."""
        record = self.model.observe(subqueries=subqueries, docs=docs, iter_num=iter_num,
                                    agent_turn=agent_turn_text([think]))
        if call_failed(record):
            raise BeliefFailed(f"belief update call failed at iteration {iter_num}: {record.get('errors')}")
        return self._block(f"no belief after iteration {iter_num}")

    def finish(self, steps: List[Dict[str, Any]], answer: Optional[str]) -> None:
        """Read the answer turn: the final update on the reasoning of the
        trajectory *steps* after the last search (``answer_reasoning``, as
        the uq stage reads it from the saved trajectory), then the final
        score of *answer*.  Nothing without an answer."""
        n_before = len(self.model.steps)
        self.model.finish_answer(answer_reasoning(steps), answer)
        if len(self.model.steps) > n_before and call_failed(self.model.steps[n_before]):
            raise BeliefFailed("final belief update call failed")
        if call_failed(self.model.final):
            raise BeliefFailed("final score call failed")

    def records(self) -> Dict[str, Any]:
        """The query's belief records, as the uq method saves them
        (``utils.run_files.save_uq_query``: meta, steps, final)."""
        return {"meta": self.model.meta(), "steps": list(self.model.steps), "final": self.model.final}

    def _block(self, missing: str) -> str:
        text = self.model.statements()
        if not text:
            raise BeliefFailed(missing)
        return text


#: The folder of the live belief records in a run directory.
LIVE_BELIEF_DIR = "belief_live"


def live_belief_file(run_dir, query_id: str, suffix: str = ".jsonl") -> Path:
    """``{run_dir}/belief_live/{query_id}{suffix}``."""
    return Path(run_dir) / LIVE_BELIEF_DIR / f"{query_id}{suffix}"


def save_live_belief(run_dir, query_id: str, question: str, records: Dict[str, Any]) -> None:
    """Save the records of one query of an uncertainty-aware agent
    (:meth:`LiveBelief.records`) and their readable view (module docstring)."""
    from utils.io import atomic_open, atomic_write_text

    from .method import _belief_md
    meta, steps, final = records.get("meta") or {}, records.get("steps") or [], records.get("final")
    path = live_belief_file(run_dir, query_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_open(path) as f:
        f.write(json.dumps({"record": "meta", "query_id": query_id, **meta}, ensure_ascii=False) + "\n")
        for step in steps:
            f.write(json.dumps({"record": "step", **step}, ensure_ascii=False) + "\n")
        if final is not None:
            f.write(json.dumps({"record": "final", **final}, ensure_ascii=False) + "\n")
    atomic_write_text(live_belief_file(run_dir, query_id, ".md"),
                      _belief_md({"beliefs": meta.get("beliefs") or [], **meta}, steps, final, query_id, question))

