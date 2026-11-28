"""Read dataset queries, qrels, answers, and nuggets from the canonical layout.

The on-disk layout, path builders, split-id rule, and record schemas live in
:mod:`indexing_corpus_dataset.shared.layout` (the single source of truth, shared with
``download_datasets.py``).  This module is the *reader* half: given a
``data_path`` and a split, it parses queries / qrels / answers.

All functions take an explicit ``data_path`` so they work regardless of the
current working directory.  A training dataset (``layout.BUILT_DATASETS``)
is found by its name (the ``dataset`` argument): every split is in one
file, ``queries/{dataset}.jsonl``; split ``sft``, ``rl`` or ``val`` is a
view of it (``layout.is_split_view``): the rows with that ``split`` and
their qrels.
"""

from pathlib import Path
import csv
import json

# Layout vocabulary (single source of truth).  ``resolve_split_id`` is
# re-exported for the ``from ...dataset_loaders import resolve_split_id``
# call sites.
from .layout import (  # noqa: F401
    ALL_SPLIT,
    BUILT_DATASETS,
    annotations_path,
    is_split_view,
    queries_base,
    qrels_base,
    nuggets_base,
    resolve_split_id,
    _resolve_split_file,
)


# ===========================================================================
# Training dataset views
# ===========================================================================

# Training dataset queries file -> ((mtime_ns, size), {split: ids}): the queries, qrels
# and intermediate info of a view read the file once.
_VIEW_IDS: dict[Path, tuple[tuple[int, int], dict[str, set[str]]]] = {}


def _split_view_ids(data_path: Path | str, split: str, dataset: str | None) -> set[str] | None:
    """The ids of the queries of split view *split* (``layout.is_split_view``),
    or None when *split* is no view."""
    if not is_split_view(dataset, split):
        return None
    file_path = queries_base(data_path, ALL_SPLIT, dataset).with_suffix(".jsonl")
    if not file_path.exists():
        return set()
    stat = file_path.stat()
    version = (stat.st_mtime_ns, stat.st_size)
    cached = _VIEW_IDS.get(file_path)
    if cached is None or cached[0] != version:
        by_split: dict[str, set[str]] = {}
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    by_split.setdefault(row.get("split"), set()).add(str(row["id"]))
        cached = _VIEW_IDS[file_path] = (version, by_split)
    return cached[1].get(split, set())


def _file_split(split: str, dataset: str | None) -> str:
    """The split whose files hold *split*: ``all`` for a split view."""
    return ALL_SPLIT if is_split_view(dataset, split) else split


# ===========================================================================
# Queries + answers (single-pass)
# ===========================================================================

def _load_queries_and_answers(
    data_path: Path | str, split: str, query_key: str = "text", dataset: str | None = None
) -> tuple[dict[str, str], dict[str, str]]:
    """Parse the queries file once, returning (queries, answers).

    ``answers`` is populated only from JSONL records that carry an ``"answer"``
    field (e.g. BrowseComp-Plus); it is empty for TSV files or datasets without
    answers.
    """
    view = _split_view_ids(data_path, split, dataset)
    base = queries_base(data_path, _file_split(split, dataset), dataset)
    file_path = _resolve_split_file(base, (".tsv", ".jsonl"))
    if file_path is None:
        print(f"Error reading queries file: No valid file found for {base}")
        return {}, {}

    queries: dict[str, str] = {}
    answers: dict[str, str] = {}
    n_records = 0
    try:
        if file_path.suffix == ".jsonl":
            # Supports standard {"id","text"} and NeuCLIR {"topic_id","topic_title",...}.
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    qid = obj.get("id") or obj.get("topic_id")
                    if not qid or (view is not None and str(qid) not in view):
                        continue
                    n_records += 1
                    text = obj.get(query_key)
                    if text:
                        queries[qid] = text
                    answer = obj.get("answer")
                    if answer:
                        answers[qid] = answer
            if len(queries) < n_records:
                # e.g. NeuCLIR: only the report-generation topics carry "request".
                print(f"{len(queries)} of {n_records} queries have '{query_key}'; "
                      f"the rest are skipped")
        else:  # .tsv
            with open(file_path, "r", encoding="utf-8") as f:
                reader = csv.reader(f, delimiter="\t")
                for rows in reader:
                    if len(rows) >= 2:
                        queries[rows[0]] = rows[1]
    except Exception as e:
        print(f"Error reading queries file {file_path}: {e}")

    return queries, answers


def load_queries(
    data_path: Path | str, data_set: str = "set1", query_key: str = "text", dataset: str | None = None
) -> dict[str, str]:
    """Load queries from a dataset directory.

    Args:
        data_path:  Path to dataset directory.
        data_set:   Split identifier (e.g. "test", "2024_news").
        query_key:  Key in each JSONL record to use as the query text.
                    The per-dataset default is in layout.DATASET_SPECS
                    ("request" for neuclir, "text" for the others).
        dataset:    The dataset's name; needed for a training dataset
                    (its file is named after it).
    """
    return _load_queries_and_answers(data_path, data_set, query_key, dataset)[0]


# ===========================================================================
# Qrels
# ===========================================================================

def load_qrels(
    data_path: Path | str, data_set: str = "set1", min_relevance_score: int | None = None,
    dataset: str | None = None,
) -> dict[str, dict[str, int]]:
    """Load qrels from a dataset directory.

    Args:
        data_path: Path to dataset directory.
        data_set: Split identifier (default: "set1").
        min_relevance_score: If set, only passages with relevance
            >= min_relevance_score are kept.
        dataset: The dataset's name; needed for a training dataset.

    Returns:
        ``{query_id: {doc_id: relevance_score}}``
    """
    view = _split_view_ids(data_path, data_set, dataset)
    base = qrels_base(data_path, _file_split(data_set, dataset), dataset)
    file_path = _resolve_split_file(base, (".tsv", ".txt"))
    if file_path is None:
        print(f"Error reading qrels file: No valid file found for {base}")
        return {}

    qrels: dict[str, dict[str, int]] = {}
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            if file_path.suffix == ".txt":
                # TREC qrels: "query_id 0 doc_id relevance" (space-separated)
                rows = (line.split() for line in f)
                parsed = ((r[0], r[2], int(r[3])) for r in rows if len(r) >= 4)
            else:  # .tsv: "query_id \t doc_id \t relevance"
                reader = csv.reader(f, delimiter="\t")
                parsed = ((r[0], r[1], int(r[2])) for r in reader if len(r) >= 3)

            for qid, docid, rel in parsed:
                if min_relevance_score is not None and rel < min_relevance_score:
                    continue
                if view is not None and qid not in view:
                    continue
                qrels.setdefault(qid, {})[docid] = rel
    except Exception as e:
        print(f"Error reading qrels file {file_path}: {e}")
        return {}

    return qrels


# ===========================================================================
# Nuggets
# ===========================================================================

def load_nuggets(data_path: Path | str, data_set: str) -> dict[str, list[dict]]:
    """Load report-generation nuggets from a dataset directory.

    Returns ``{query_id: [nugget, ...]}`` where each nugget is
    ``{"id", "question", "answers", "importance", "support_docs"}``; empty for
    datasets without a nuggets file.
    """
    file_path = nuggets_base(data_path, data_set).with_suffix(".jsonl")
    if not file_path.exists():
        return {}
    nuggets: dict[str, list[dict]] = {}
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                nuggets[rec["id"]] = rec["nuggets"]
    return nuggets


def load_query_intermediate_info(data_path: Path | str, data_set: str,
                                 dataset: str | None = None) -> dict[str, dict]:
    """Load the per-query intermediate information (TRQA).

    Reads ``queries/queries_{split}_intermediate_info.jsonl`` and returns
    ``{query_id: record}``, where a record is ``{"qid", "entity_values":
    [{"entity", "value", "passage_ids"}], "property": {"label", ...}, "aggregation",
    "answer"}``.  A training *dataset* has no such file: its annotations file
    holds the information (the facts of a multi-member query with their
    ``entity``, its ``property`` and ``aggregation``;
    ``training_datasets/annotation/facts.py``), returned in the same record
    format for the queries with members.  Empty for datasets without either.
    """
    if dataset in BUILT_DATASETS:
        return _dataset_intermediate_info(data_path, data_set, dataset)
    base = queries_base(data_path, data_set)
    file_path = base.with_name(f"{base.name}_intermediate_info.jsonl")
    if not file_path.exists():
        return {}
    info: dict[str, dict] = {}
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                info[str(rec["qid"])] = rec
    return info


def _dataset_intermediate_info(data_path: Path | str, data_set: str, dataset: str) -> dict[str, dict]:
    """The intermediate information of the multi-member queries of a
    training dataset (``load_query_intermediate_info``), from its
    annotations file: a line with members (trqa_val, its facts with their
    ``entity``; ``training_datasets/annotation/facts.py``)."""
    view = _split_view_ids(data_path, data_set, dataset)
    file_path = annotations_path(dataset, data_path)
    if not file_path.exists():
        return {}
    answers = {}
    queries = queries_base(data_path, ALL_SPLIT, dataset).with_suffix(".jsonl")
    if queries.exists():
        with open(queries, "r", encoding="utf-8") as f:
            answers = {str(r["id"]): r.get("answer") for r in map(json.loads, filter(str.strip, f))}
    info: dict[str, dict] = {}
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            facts = item.get("facts") or []
            if not facts or "entity" not in facts[0]:
                continue
            qid = str(item["id"])
            if view is not None and qid not in view:
                continue
            info[qid] = {
                "qid": qid,
                "entity_values": [{"entity": m["entity"], "value": m["value"], "passage_ids": m["doc_ids"]}
                                  for m in facts],
                "property": {"label": item.get("property")},
                "aggregation": item.get("aggregation"),
                "answer": answers.get(qid),
            }
    return info


# ===========================================================================
# One-pass convenience loader
# ===========================================================================

def load_split(
    data_path: Path | str,
    data_set: str = "set1",
    *,
    query_key: str = "text",
    min_relevance_score: int | None = None,
    only_with_qrels: bool = False,
    dataset: str | None = None,
) -> tuple[dict[str, str], dict[str, dict[str, int]], dict[str, str]]:
    """Load queries, qrels, and answers for a split in a single call.

    The queries file is read only once (answers come from the same records).

    Args:
        data_path:           Path to dataset directory.
        data_set:            Split identifier (e.g. "test", "2024_news").
        query_key:           Key in each JSONL record to use as the query text.
        min_relevance_score: Minimum qrel score to keep (None = keep all).
        only_with_qrels:     If True, drop queries that have no qrels entry.
        dataset:             The dataset's name; needed for a training dataset.

    Returns:
        ``(queries, qrels, answers)``.
    """
    queries, answers = _load_queries_and_answers(data_path, data_set, query_key, dataset)
    qrels = load_qrels(data_path, data_set, min_relevance_score, dataset)

    if only_with_qrels:
        queries = {qid: q for qid, q in queries.items() if qid in qrels}

    return queries, qrels, answers
