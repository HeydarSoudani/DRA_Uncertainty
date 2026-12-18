"""The episodes of belief model training: those of the generated runs
(``training_data.runs``: one finished, judged query of a run) with their
gold beliefs.

The gold beliefs of a query are the teacher's banked ones (``read_gold_rows``),
banked per query by stage teacher's uq run or by stage samples_prepare
(``bank_teacher_beliefs``: the episodes it selects no teacher run reached):
made from the dataset's annotation with the teacher's texts
(``init.fact_gold``, ``init.trqa_gold``), as trqa_test's at inference (the
TRQA datasets: their members; infoseek_hard, frames, webshaper,
openresearcher: their facts); no training dataset has gold beliefs from
the question.
"""

import dataclasses
import functools
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from indexing_corpus_dataset.shared.layout import (
    ALL_SPLIT, DATASET_SPECS, GOLD_BELIEFS, belief_bank_path, gold_beliefs_path,
)
from training_data.runs import Episode, dataset_built, find_run, load_run_episodes, not_built_message, query_rows
from utils.io import iter_jsonl


def teacher_bank(dataset: str, teacher: str):
    """The bank of *dataset*'s gold beliefs as the uq stage's belief model
    on the teacher label *teacher* (``TrainingConfig.teacher``) banks them
    (``build_belief_source``), read only: the teacher's own bank
    (``layout.belief_bank_path``), the beliefs made from the dataset's
    annotation with the teacher's texts
    (``init.factory.dataset_gold_beliefs``: its producer sets the key)."""
    from uncertainty_quantification.methods.belief_model import BankedBeliefSource, bank_model_id, dataset_gold_beliefs
    from utils.models import resolve_uq_model, split_uq_model_label

    model_id = bank_model_id(resolve_uq_model(*split_uq_model_label(teacher)))
    return BankedBeliefSource(dataset_gold_beliefs(dataset, model=model_id),
                              belief_bank_path(dataset, ALL_SPLIT, model_id, GOLD_BELIEFS))


def gold_annotated(dataset: str) -> Set[str]:
    """The queries of *dataset* whose annotation line has facts (the TRQA
    datasets: their members), the only ones gold beliefs can be made
    for; a query without them gets silver ones in a uq run."""
    from indexing_corpus_dataset.shared.layout import annotations_path
    from indexing_corpus_dataset.training_datasets.annotation.facts import read

    return {qid for qid, item in read(annotations_path(dataset)).items() if item.get("facts")}


def bank_teacher_beliefs(dataset: str, teacher: str, queries: Dict[str, str], workers: int,
                         tag: str = "") -> List[str]:
    """Make the missing gold beliefs of *queries* (``{qid: text}``) as
    the uq stage's belief model on ``--uq-model {teacher}`` makes them
    (``build_belief_source``, the same bank and keys as ``teacher_bank``):
    a query banked already is read, one missing is made and added.  Only
    the queries of ``gold_annotated`` (the others have none to write
    from).  Returns the queries left without beliefs (asked again by the
    next call).  Clears the cache of ``read_gold_rows``, so a later read
    sees the beliefs added here."""
    from uncertainty_quantification.methods.belief_model import bank_beliefs, build_belief_source
    from utils.models import resolve_uq_model, split_uq_model_label

    annotated = gold_annotated(dataset)
    queries = {qid: q for qid, q in queries.items() if qid in annotated}
    if not queries:
        return []
    spec = DATASET_SPECS[dataset]
    model = resolve_uq_model(*split_uq_model_label(teacher))
    source = build_belief_source(dataset, ALL_SPLIT, belief_model=model, max_beliefs=spec.max_beliefs,
                                 fallback=False)
    print(f"{tag} {dataset}: the teacher's gold beliefs of {len(queries)} queries (banked ones read)")
    failed = bank_beliefs(source, queries, workers)["failed"]
    read_gold_rows.cache_clear()
    if failed:
        print(f"{tag} {dataset}: {len(failed)} queries without gold beliefs (asked again by the next run); "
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
def read_gold_rows(dataset: str, teacher: Optional[str]) -> Dict[str, Dict[str, Any]]:
    """``{qid: row}`` of the dataset's rows (the queries file) with usable
    gold beliefs in ``beliefs`` (id, text, kind): the *teacher*'s
    banked ones (``teacher_bank``); a query not banked yet, or without
    them, is left out.  *teacher* None: every row, its ``beliefs`` empty
    (``training_data.runs.query_rows``).  Read once per process (cached;
    ``bank_teacher_beliefs`` clears the cache): the callers do not change
    the rows."""
    if teacher is None:
        return query_rows(dataset)
    bank = teacher_bank(dataset, teacher)
    rows = {}
    for row in iter_jsonl(gold_beliefs_path(dataset)):
        qid = str(row["id"])
        beliefs = bank.lookup(qid, row["text"])
        if beliefs:
            rows[qid] = {**row, "beliefs": [b.to_dict() for b in beliefs]}
    return rows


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
                print(f"{tag} {dataset}/{split}/{agent_model}: no run (stage generate of create_training_data not run)")
                continue
            counts: Dict[str, int] = {}
            episodes = load_run_episodes(run_dir, dataset, split, agent_model, gold_rows, counts, qids)
            print(f"{tag} {dataset}/{split}/{agent_model}: {len(episodes)} episodes"
                  + (f" (left out: {counts})" if counts else ""))
            out.extend(episodes)
    return out
