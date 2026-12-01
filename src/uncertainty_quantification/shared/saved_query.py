"""A query's saved run as the uncertainty quantification methods read it.

The generate stage saves each query's trajectory (``trajectory/{qid}.jsonl``)
and generation (``generation/{qid}.md``).  The uq stage
(``pipeline.uq_stage``) reads them back with :func:`read_saved_query`, which
gives, per query, what the agent's turns showed:

* per search iteration (the trajectory lines that share a ``search_step``,
  ``BasicAgent._record_iteration``): its queries, the documents it showed
  (the lines' ``seen_docs``, in order; their text is read from the corpus by
  id, ``CorpusLookup``, and shaped as the run's retriever returns a
  document, :func:`corpus_doc`; nothing is retrieved again), each search
  call apart (one line each: its query and documents) and the agent's turn
  (``agent_turn_text`` of the lines' reasoning, and its whole reasoning;
  ``cpm_report`` reads none, :data:`NO_TURN_AGENTS`);
* the answer turn (``answer_turn``): the reasoning after the last search and
  (also whole, ``full_answer_reasoning``) and the generation as the agent returned it (the meta line's
  ``agent_generation``; ``generation/{qid}.md`` has the References section
  the pipeline appends, and its docid citations renumbered).  The belief
  model's final update reads the reasoning (``answer_reasoning``; none for
  :data:`NO_TURN_AGENTS`) and its final scorer the generation, passed apart
  (``BeliefModel.finish_answer``).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from utils.run_files.trajectory import read_trajectory

from .agent_turn import agent_turn_text, answer_reasoning, answer_turn, full_answer_reasoning, full_reasoning

#: Agents whose turns are not read (their reasoning is a plan or a section,
#: not a turn on the search results).
NO_TURN_AGENTS = ("cpm_report",)

#: Retrievers that return a stored document with its first line as the
#: ``title`` and the rest as ``text`` (``searcher_component.retriever``:
#: BM25 on an index with stored documents); the others return the corpus
#: row (``id``, ``contents``).
TITLED_RETRIEVERS = ("bm25",)


@dataclass
class SearchCall:
    """One search call of an iteration (one trajectory line): its query
    ("" when the line has none) and the documents it returned, in order."""
    query: str
    doc_ids: List[str]


@dataclass
class SearchIteration:
    """One search iteration of a saved trajectory: its queries, documents
    and turn (``agent_turn_text``), its calls one by one, the turn's whole
    reasoning (``full_reasoning``; "" for ``NO_TURN_AGENTS``) and the output
    tokens its lines record (``tokens``; 0 when none)."""
    agent_iteration: int
    subqueries: List[str]
    doc_ids: List[str]
    agent_turn: Optional[str]
    calls: List[SearchCall] = field(default_factory=list)
    reasoning: str = ""
    output_tokens: int = 0


@dataclass
class SavedQuery:
    """What an uncertainty method reads of one query's saved run."""
    qid: str
    question: str
    iterations: List[SearchIteration]
    answer_turn: Optional[str]
    # The answer turn apart: the reasoning after the last search ("" for
    # ``NO_TURN_AGENTS``) and the agent's generation.
    answer_reasoning: str = ""
    answer: Optional[str] = None
    # The answer turn's whole reasoning (``answer_reasoning`` keeps its end).
    full_answer_reasoning: str = ""


def corpus_doc(doc_id: str, contents: str, retriever_name: str) -> Dict[str, Any]:
    """The document *doc_id* as the run's retriever returned it
    (``searcher_component.retriever``), normalized as the agents read it
    (``normalize_retrieval_response``): the corpus ``contents``, and for a
    titled retriever (``TITLED_RETRIEVERS``) its first line as ``title``."""
    from searcher_component import normalize_retrieval_response
    doc: Dict[str, Any] = {"id": doc_id, "contents": contents}
    if retriever_name in TITLED_RETRIEVERS:
        lines = contents.split("\n") if contents else []
        doc = {
            "id": doc_id,
            "title": lines[0].strip("\"") if lines else "",
            "text": "\n".join(lines[1:]),
            "contents": contents,
        }
    return normalize_retrieval_response([doc])[0]


def read_saved_query(run_dir: Path, qid: str, policy_model: str) -> Optional[SavedQuery]:
    """The saved run of one query (see the module docstring), or
    None when its trajectory is not finished (no meta line).  A trajectory
    written before the stages (no ``agent_generation`` in its meta line)
    raises ValueError: its search iterations are not marked."""
    meta, steps = read_trajectory(run_dir, qid)
    if not meta:
        return None
    if "agent_generation" not in meta:
        raise ValueError(f"trajectory/{qid}.jsonl was written before the generate stage "
                         "(no agent_generation in its meta line); generate it again")
    groups: Dict[int, List[Dict[str, Any]]] = {}
    for line in steps:
        if line.get("search_step") is not None:
            groups.setdefault(int(line["search_step"]), []).append(line)
    reads_turn = policy_model not in NO_TURN_AGENTS
    iterations = []
    for _, group in sorted(groups.items()):
        iterations.append(SearchIteration(
            agent_iteration=int(str(group[0]["iter"]).split(".", 1)[0]),
            subqueries=[q for q in (line.get("search_query") or line.get("query") for line in group) if q],
            doc_ids=[d for line in group for d in line.get("seen_docs") or []],
            agent_turn=agent_turn_text([line.get("think") for line in group]) if reads_turn else None,
            calls=[SearchCall(query=line.get("search_query") or line.get("query") or "",
                              doc_ids=list(line.get("seen_docs") or [])) for line in group],
            reasoning=full_reasoning([line.get("think") for line in group]) if reads_turn else "",
            output_tokens=sum(int((line.get("tokens") or {}).get("output_tokens") or 0) for line in group),
        ))
    return SavedQuery(
        qid=qid, question=meta["question"], iterations=iterations,
        answer_turn=answer_turn(steps, meta["agent_generation"] or ""),
        answer_reasoning=answer_reasoning(steps) if reads_turn else "",
        answer=meta["agent_generation"] or None,
        full_answer_reasoning=full_answer_reasoning(steps) if reads_turn else "",
    )
