"""The episodes of training: the finished queries of the generated runs (stage generate).

A run is dra_inference's run directory of one training dataset split and
one agent (``{output}/{dataset}_{split}_{retriever}/{agent}_{backend}_{model}/``,
found by the ``agent.model`` of its ``run_config.json``).  An episode is
one finished query of a run with a judged answer and gold beliefs:

* what the belief model reads of it, as the uq stage reads it
  (``uncertainty_quantification.shared.read_saved_query``): the search iterations
  (queries, documents, agent turn) and the answer turn's reasoning and
  final answer (a query without a final answer is not an episode);
* the correctness y of the agent's final answer
  (``eval/generation/accuracy.jsonl``; a query without a verdict, or whose
  judge failed, is not an episode);
* its gold beliefs (``read_gold_rows``), banked per query by stage
  teacher's uq run (sft, val) or by stage filter (``bank_teacher_beliefs``:
  the rl episodes it selects, val): made from the dataset's annotation with the teacher's texts (``init.fact_gold``, ``init.trqa_gold``),
  as trqa_test's at inference (the TRQA datasets: their members;
  infoseek_hard, frames, webshaper, openresearcher: their facts); no training dataset has
  gold beliefs from the question;
* the run's settings the belief model needs: corpus, retriever (the
  document shape), the passage cut.

The documents' text is read from the run's corpus by id (``DocumentStore``),
as the uq stage reads it.

A training dataset not built yet (no queries file, e.g. trqa_ecommerce_val
before its corpus is added) is skipped by every stage with a warning
(``built_datasets``).
"""

import dataclasses
import functools
import json
import logging
import threading
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from indexing_corpus_dataset.shared.layout import (
    ALL_SPLIT, DATASET_SPECS, GOLD_BELIEFS, SILVER_BELIEFS, belief_bank_path, build_dataset_dir_name,
    gold_beliefs_path,
)
from utils.io import iter_jsonl
from utils.run_files import scan_queries
from utils.run_files.run_config import read_run_config

logger = logging.getLogger(__name__)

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
    # Gold beliefs: [{id, text, kind, ...}] (the teacher's banked ones, made from the dataset's annotation).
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


def teacher_bank(dataset: str, teacher: str, kind: str = GOLD_BELIEFS):
    """The bank of *dataset*'s beliefs of *kind* as the uq stage's belief
    model on the teacher label *teacher* (``TrainingConfig.teacher``) banks them (``build_belief_source``), read
    only: the teacher's own bank (``layout.belief_bank_path``).  Silver:
    the extractor's (the teacher's init on the question; model, shape, cap
    and prompt in the key).  Gold: those made from the dataset's
    annotation with the teacher's texts
    (``init.factory.dataset_gold_beliefs``: its producer sets the key)."""
    from uncertainty_quantification.methods.belief_model import BankedBeliefSource, LLMBeliefSource, bank_model_id, dataset_gold_beliefs
    from utils.models import resolve_uq_model, split_uq_model_label

    spec = DATASET_SPECS[dataset]
    model_id = bank_model_id(resolve_uq_model(*split_uq_model_label(teacher)))
    if kind == SILVER_BELIEFS:
        extractor = LLMBeliefSource(llm_client=None, max_beliefs=spec.max_beliefs, model_name=model_id,
                                    query_shape=spec.query_shape, kind=kind)
        return BankedBeliefSource(extractor, belief_bank_path(dataset, ALL_SPLIT, model_id, kind))
    if kind != GOLD_BELIEFS:
        raise ValueError(f"{dataset} has no {kind} beliefs")
    return BankedBeliefSource(dataset_gold_beliefs(dataset, model=model_id),
                              belief_bank_path(dataset, ALL_SPLIT, model_id, GOLD_BELIEFS))


def gold_annotated(dataset: str) -> Set[str]:
    """The queries of *dataset* whose annotation line has facts (the TRQA
    datasets: their members), the only ones gold beliefs can be made
    for; a query without them gets silver ones in a uq run."""
    from indexing_corpus_dataset.shared.layout import annotations_path
    from indexing_corpus_dataset.training_datasets.annotation.facts import read

    return {qid for qid, item in read(annotations_path(dataset)).items() if item.get("facts")}


def bank_teacher_beliefs(dataset: str, teacher: str, kind: str, queries: Dict[str, str], workers: int,
                         tag: str = "") -> List[str]:
    """Make the missing beliefs of *kind* of *queries* (``{qid: text}``) as
    the uq stage's belief model on ``--uq-model {teacher}`` makes them
    (``build_belief_source``, the same bank and keys as ``teacher_bank``):
    a query banked already is read, one missing is made and added.  Gold:
    only the queries of ``gold_annotated`` (the others have none to write
    from).  Returns the queries left without beliefs (asked again by the
    next call).  Clears the cache of ``read_gold_rows``, so a later read
    sees the beliefs added here."""
    from uncertainty_quantification.methods.belief_model import bank_beliefs, build_belief_source
    from utils.models import resolve_uq_model, split_uq_model_label

    if kind not in (GOLD_BELIEFS, SILVER_BELIEFS):
        raise ValueError(f"unknown belief kind {kind!r}")
    if kind == GOLD_BELIEFS:
        annotated = gold_annotated(dataset)
        queries = {qid: q for qid, q in queries.items() if qid in annotated}
    if not queries:
        return []
    spec = DATASET_SPECS[dataset]
    model = resolve_uq_model(*split_uq_model_label(teacher))
    if kind == GOLD_BELIEFS:
        source = build_belief_source(dataset, ALL_SPLIT, belief_model=model, max_beliefs=spec.max_beliefs,
                                     fallback=False)
    else:
        source = build_belief_source(dataset, ALL_SPLIT, belief_model=model, max_beliefs=spec.max_beliefs,
                                     belief_source=SILVER_BELIEFS)
    print(f"{tag} {dataset}: the teacher's {kind} beliefs of {len(queries)} queries (banked ones read)")
    failed = bank_beliefs(source, queries, workers)["failed"]
    read_gold_rows.cache_clear()
    if failed:
        print(f"{tag} {dataset}: {len(failed)} queries without {kind} beliefs (asked again by the next run); "
              "left out")
    return failed


def attach_gold_beliefs(episodes: List[Episode], teacher: str, tag: str = "") -> Tuple[List[Episode], Counter]:
    """*episodes* (loaded without beliefs: ``load_episodes`` with teacher
    None) with their gold beliefs, the *teacher*'s banked ones
    (``read_gold_rows``); an episode without them is left out.  Returns
    the episodes kept and the ones left out per dataset
    (``{dataset: n}``)."""
    kept: List[Episode] = []
    dropped: Counter = Counter()
    for ep in episodes:
        row = read_gold_rows(ep.dataset, teacher).get(ep.qid)
        if row is None:
            dropped[ep.dataset] += 1
            continue
        kept.append(dataclasses.replace(ep, gold_beliefs=row["beliefs"]))
    for dataset, n in sorted(dropped.items()):
        print(f"{tag} {dataset}: {n} episodes without the teacher's gold beliefs; left out")
    return kept, dropped


@functools.lru_cache(maxsize=None)
def read_gold_rows(dataset: str, teacher: Optional[str], kind: str = GOLD_BELIEFS) -> Dict[str, Dict[str, Any]]:
    """``{qid: row}`` of the dataset's rows (the queries file) with usable
    beliefs of *kind* in ``beliefs`` (id, text, kind): the *teacher*'s
    banked ones (``teacher_bank``); a query not banked yet, or without
    them, is left out.  *teacher* None (stage generate's statistics,
    before stage teacher): every row, its ``beliefs`` empty.  Read once
    per process (cached; ``bank_teacher_beliefs`` clears the cache): the
    callers do not change the rows."""
    bank = teacher_bank(dataset, teacher, kind) if teacher is not None else None
    rows = {}
    for row in iter_jsonl(gold_beliefs_path(dataset)):
        qid = str(row["id"])
        if bank is None:
            rows[qid] = {**row, "beliefs": []}
        else:
            beliefs = bank.lookup(qid, row["text"])
            if beliefs:
                rows[qid] = {**row, "beliefs": [b.to_dict() for b in beliefs]}
    return rows


def load_run_episodes(run_dir: Path, dataset: str, split: str, agent_model: str,
                      gold_rows: Dict[str, Dict[str, Any]], counts: Optional[Dict[str, int]] = None,
                      qids: Optional[Set[str]] = None) -> List[Episode]:
    """The episodes of one run (see the module docstring); *counts* gets
    the queries left out, by reason; *qids*: only these queries (None: all).
    A query whose ``split`` in the dataset's queries file is no longer
    *split* (a re-split after the run) is left out (``split_changed``)."""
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
        row = gold_rows.get(qid)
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


def load_episodes(output_root: Path, datasets: List[str], split: str, agent_models: List[str], retriever: str,
                  teacher: Optional[str], backend: str, tag: str = "",
                  wanted: Optional[Set[str]] = None) -> List[Episode]:
    """The episodes of *split* over every dataset and agent (datasets not
    built and missing runs are reported and skipped); *teacher*: whose
    banked gold beliefs they take (``read_gold_rows``; None: no beliefs,
    every query of the dataset kept, ``attach_gold_beliefs`` adds them);
    *wanted*: only the episodes of these keys (``Episode.key``; None: all);
    *backend*: the agents' (``find_run``)."""
    out: List[Episode] = []
    for dataset in datasets:
        if not dataset_built(dataset):
            print(f"{tag} WARNING {not_built_message(dataset)}")
            continue
        gold_rows = read_gold_rows(dataset, teacher)
        for agent_model in agent_models:
            prefix = f"{dataset}/{split}/{agent_model}/"
            qids = None if wanted is None else {k[len(prefix):] for k in wanted if k.startswith(prefix)}
            if qids is not None and not qids:
                continue
            run_dir = find_run(output_root, dataset, split, retriever, agent_model, backend)
            if run_dir is None:
                print(f"{tag} {dataset}/{split}/{agent_model}: no run (stage generate not run)")
                continue
            counts: Dict[str, int] = {}
            episodes = load_run_episodes(run_dir, dataset, split, agent_model, gold_rows, counts, qids)
            print(f"{tag} {dataset}/{split}/{agent_model}: {len(episodes)} episodes"
                  + (f" (left out: {counts})" if counts else ""))
            out.extend(episodes)
    return out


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
