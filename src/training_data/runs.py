"""The generated runs (stage generate) and their episodes.

A run is dra_inference's run directory of one training dataset split and
one agent (``{output}/{dataset}_{split}_{retriever}/{agent}_{backend}_{model}/``,
found by the ``agent.model`` of its ``run_config.json``).  An episode is
one finished query of a run with a judged answer:

* the saved trajectory, as dra_inference's uq stage reads it
  (``uncertainty_quantification.shared.read_saved_query``): the search iterations
  (queries, documents, agent turn) and the answer turn's reasoning and
  final answer (a query without a final answer is not an episode);
* the correctness y of the agent's final answer
  (``eval/generation/accuracy.jsonl``; a query without a verdict, or whose
  judge failed, is not an episode);
* the run's settings a reader needs: corpus, retriever (the document
  shape), the passage cut.

The documents' text is read from the run's corpus by id (``DocumentStore``),
as the uq stage reads it.

A training dataset not built yet (no queries file, e.g. trqa_ecommerce_val
before its corpus is added) is skipped by every stage with a warning
(``built_datasets``).
"""

import functools
import json
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from indexing_corpus_dataset.shared.layout import DATASET_SPECS, build_dataset_dir_name, gold_beliefs_path
from utils.io import iter_jsonl
from utils.run_files import scan_queries
from utils.run_files.run_config import read_run_config

ACCURACY_FILE = Path("eval") / "generation" / "accuracy.jsonl"


@dataclass
class Episode:
    dataset: str
    split: str
    agent_model: str
    run_dir: Path
    qid: str
    question: str
    query_shape: str
    # uncertainty_quantification.shared.SavedQuery: iterations, answer reasoning and answer.
    saved: Any
    # Correctness of the agent's final answer.
    y: bool
    # Gold beliefs: [{id, text, kind, ...}]; empty as read here.  Belief model training attaches its
    # teacher's banked ones, made from the dataset's annotation (belief_model_training.shared.runs).
    gold_beliefs: List[Dict[str, Any]]
    corpus_path: str
    retriever_name: str
    max_passage_tokens: int
    # The search iterations that showed a document (an upper bound on the update calls).
    doc_steps: int = 0

    @property
    def key(self) -> str:
        return f"{self.dataset}/{self.split}/{self.agent_model}/{self.qid}"


def dataset_built(dataset: str) -> bool:
    """*dataset* has its queries file (stage data_relevance wrote it)."""
    return gold_beliefs_path(dataset).exists()


def not_built_message(dataset: str) -> str:
    return f"{dataset}: not built yet (no {gold_beliefs_path(dataset)}); skipped"


def built_datasets(datasets: List[str], tag: str, warnings: Optional[List[str]] = None) -> List[str]:
    """The datasets of *datasets* that are built; each other one is
    printed as a warning (and added to *warnings*)."""
    out = []
    for dataset in datasets:
        if dataset_built(dataset):
            out.append(dataset)
            continue
        message = not_built_message(dataset)
        print(f"{tag} WARNING {message}")
        if warnings is not None:
            warnings.append(message)
    return out


def find_run(output_root: Path, dataset: str, split: str, retriever: str, agent_model: str,
             backend: str) -> Optional[Path]:
    """The run directory of *agent_model* on *split* of *dataset* whose
    agent ran on *backend* (``vllm`` or ``api``: ``--agent-backend``), None
    when there is none; stops when several runs of the agent are there."""
    spec = DATASET_SPECS[dataset]
    dataset_dir = output_root / build_dataset_dir_name(dataset, split, spec.query_key, retriever)
    if not dataset_dir.is_dir():
        return None
    found = []
    for run_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        if not (run_dir / "run_config.json").exists():
            continue
        agent = read_run_config(run_dir).get("agent", {})
        if agent.get("model") == agent_model and agent.get("backend") == backend:
            found.append(run_dir)
    if len(found) > 1:
        raise SystemExit(f"{dataset_dir}: several runs of {agent_model} ({[p.name for p in found]}); keep one")
    return found[0] if found else None


def read_accuracy(run_dir: Path) -> Dict[str, Optional[bool]]:
    """``{qid: correct}`` of the run's judged answers (None: the judge failed)."""
    path = run_dir / ACCURACY_FILE
    out: Dict[str, Optional[bool]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[str(row["query_id"])] = None if row.get("judge_error") else row.get("correct")
    return out


@functools.lru_cache(maxsize=None)
def query_rows(dataset: str) -> Dict[str, Dict[str, Any]]:
    """``{qid: row}`` of every row of the dataset's queries file (both
    splits), each with empty ``beliefs``.  Read once per process (cached):
    the callers do not change the rows."""
    return {str(row["id"]): {**row, "beliefs": []} for row in iter_jsonl(gold_beliefs_path(dataset))}


def load_run_episodes(run_dir: Path, dataset: str, split: str, agent_model: str,
                      rows: Dict[str, Dict[str, Any]], counts: Optional[Dict[str, int]] = None,
                      qids: Optional[Set[str]] = None) -> List[Episode]:
    """The episodes of one run (see the module docstring).  *rows*: the
    rows of the dataset's queries the episodes may be of, each with its
    ``beliefs`` (``query_rows``: every query, no beliefs; belief model
    training: the queries with banked gold beliefs); a query not among
    them is left out (``no_gold_beliefs``).  *counts* gets the queries left
    out, by reason; *qids*: only these queries (None: all).  A query whose
    ``split`` in the dataset's queries file is no longer *split* (a
    re-split after the run) is left out (``split_changed``)."""
    from uncertainty_quantification.shared import read_saved_query

    counts = counts if counts is not None else {}

    def drop(reason: str) -> None:
        counts[reason] = counts.get(reason, 0) + 1

    config = read_run_config(run_dir)
    corpus_path = config["dataset"]["corpus_path"]
    retriever = config["searcher"]["retriever_name"]
    passage_tokens = config["agent"].get("max_passage_tokens")
    if passage_tokens is None:
        raise SystemExit(f"{run_dir}: no max_passage_tokens in run_config.json (a run before the token cut); "
                         "generate it again")
    accuracy = read_accuracy(run_dir)
    finished = scan_queries(run_dir)[0]
    episodes = []
    for qid in sorted(finished):
        if qids is not None and qid not in qids:
            continue
        y = accuracy.get(qid)
        if y is None:
            drop("no_verdict")
            continue
        row = rows.get(qid)
        if row is None:
            drop("no_gold_beliefs")
            continue
        if row.get("split") != split:
            # Re-split since the run was generated: the query now belongs to another split.
            drop("split_changed")
            continue
        saved = read_saved_query(run_dir, qid, config["agent"]["model"])
        if saved is None:
            drop("unfinished")
            continue
        if not (saved.answer or "").strip():
            drop("no_answer")
            continue
        episodes.append(Episode(
            dataset=dataset, split=split, agent_model=agent_model, run_dir=run_dir, qid=qid,
            question=saved.question, query_shape=DATASET_SPECS[dataset].query_shape, saved=saved, y=bool(y),
            gold_beliefs=row["beliefs"], corpus_path=corpus_path, retriever_name=retriever,
            max_passage_tokens=int(passage_tokens),
            doc_steps=sum(1 for it in saved.iterations if it.doc_ids),
        ))
    return episodes


class DocumentStore:
    """The documents of the episodes, read from each run's corpus by id and
    shaped as the run's retriever returns them
    (``uncertainty_quantification.shared.corpus_doc``); one corpus index per
    corpus file, shared by threads.  The texts read last are kept in a
    bounded LRU cache keyed by (corpus, doc id) (a chain's documents are
    read again at every rollout of its group)."""

    CACHE_SIZE = 50_000

    def __init__(self, cache_size: int = CACHE_SIZE) -> None:
        self._lookups: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self._cache: "OrderedDict[Tuple[str, str], str]" = OrderedDict()
        self._cache_size = cache_size
        self._cache_lock = threading.Lock()

    def _lookup(self, corpus_path: str):
        from indexing_corpus_dataset.shared.doc_lookup import CorpusLookup

        with self._lock:
            lookup = self._lookups.get(corpus_path)
            if lookup is None:
                lookup = CorpusLookup(corpus_path)
                lookup.ensure_index()
                self._lookups[corpus_path] = lookup
            return lookup

    def docs(self, episode: Episode, doc_ids: List[str]) -> List[Dict[str, Any]]:
        from uncertainty_quantification.shared import corpus_doc

        corpus = episode.corpus_path
        contents: Dict[str, str] = {}
        with self._cache_lock:
            for i in doc_ids:
                text = self._cache.get((corpus, i))
                if text is not None:
                    self._cache.move_to_end((corpus, i))
                    contents[i] = text
        todo = list(dict.fromkeys(i for i in doc_ids if i not in contents))
        if todo:
            read = self._lookup(corpus).contents(todo)
            with self._cache_lock:
                for i in todo:
                    contents[i] = read.get(i, "")
                    self._cache[(corpus, i)] = contents[i]
                    self._cache.move_to_end((corpus, i))
                while len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
        return [corpus_doc(i, contents[i], episode.retriever_name) for i in doc_ids]
