"""Read dataset queries, qrels, answers, and nuggets from the canonical layout.

The on-disk layout, path builders, split-id rule, and record schemas live in
:mod:`data_component.layout` (the single source of truth, shared with
``download_datasets.py``).  This module is the *reader* half: given a
``data_path`` and a split, it parses queries / qrels / answers.

All functions take an explicit ``data_path`` so they work regardless of the
current working directory.  A training dataset (``layout.BUILT_DATASETS``)
is found by its name (the ``dataset`` argument): every split is in one
file, ``queries/{dataset}.jsonl``; split ``train`` or ``val`` is a
view of it (``layout.is_split_view``): the rows with that ``split`` and
their qrels.
"""

from pathlib import Path
import csv
import json

# Layout vocabulary (single source of truth).
from .layout import (
    ALL_SPLIT,
    check_subset,
    is_split_view,
    queries_base,
    qrels_base,
    nuggets_base,
    _resolve_split_file,
)


# ===========================================================================
# Training dataset views
# ===========================================================================

# Training dataset queries file -> ((mtime_ns, size), {split: ids}): the queries and
# qrels of a view read the file once.
_VIEW_IDS: dict[Path, tuple[tuple[int, int], dict[str, set[str]]]] = {}


def _split_view_ids(data_path: Path | str, split: str, dataset: str | None) -> set[str] | None:
    """The ids of the queries of split view *split* (``layout.is_split_view``),
    or None when *split* is no view.  A split that is no subset of a
    training dataset raises ValueError (``layout.check_subset``)."""
    check_subset(dataset, split)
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

def queries_file(data_path: Path | str, split: str, dataset: str | None = None) -> Path | None:
    """The queries file of *split* (``.tsv`` or ``.jsonl``; a split view's:
    its dataset's file), or None when it is not on disk."""
    return _resolve_split_file(queries_base(data_path, _file_split(split, dataset), dataset), (".tsv", ".jsonl"))


def _load_queries_and_answers(
    data_path: Path | str, split: str, query_key: str = "text", dataset: str | None = None
) -> tuple[dict[str, str], dict[str, str]]:
    """Parse the queries file once, returning (queries, answers).

    ``answers`` is populated only from JSONL records that carry an ``"answer"``
    field (e.g. BrowseComp-Plus); it is empty for TSV files or datasets without
    answers.
    """
    view = _split_view_ids(data_path, split, dataset)
    file_path = queries_file(data_path, split, dataset)
    if file_path is None:
        base = queries_base(data_path, _file_split(split, dataset), dataset)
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


def load_answer_aliases(
    data_path: Path | str, data_set: str, dataset: str | None = None
) -> dict[str, list[str]]:
    """The other accepted answers of the queries of a split, ``{query_id:
    [alias, ...]}``: the ``answer_aliases`` of its JSONL records (MuSiQue:
    a query with several golden answers; ``answer`` is the first).  Empty
    for a split without them."""
    file_path = queries_file(data_path, data_set, dataset)
    if file_path is None or file_path.suffix != ".jsonl":
        return {}
    view = _split_view_ids(data_path, data_set, dataset)
    aliases: dict[str, list[str]] = {}
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if '"answer_aliases"' not in line:
                continue
            obj = json.loads(line)
            qid = obj.get("id")
            if qid and obj.get("answer_aliases") and (view is None or str(qid) in view):
                aliases[qid] = [str(a) for a in obj["answer_aliases"]]
    return aliases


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
        print(f"No qrels file found for {base}")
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
