"""The rows of a training dataset: one per query, in its queries file
(``queries/{dataset}.jsonl`` of ``TRAINING_DATASETS_ROOT``), with the query,
its answer, its split and its gold passages (stage data_relevance).  The
facts of each query (their statements, passages and values; TRQA's
members, property and aggregation) are in its line of the annotations file
(``facts.py``).  The rows hold no beliefs: the belief model makes its gold
beliefs when it first needs them, as at inference
(``uncertainty_quantification/methods/belief_model/init``), as the dataset's ``gold_beliefs``
(``layout.DATASET_SPECS``) says: from its facts (infoseek_hard, frames:
multi-hop; webshaper: multi-clue; ``init/fact_gold.py``), or, for a
multi-member query (the TRQA datasets), from its members (``init/trqa_gold.py``,
the row with its annotation line, ``facts.member_rows``).

Every row has the same keys, whatever the source; what the source does not
state is an empty value (``[]``), never a missing key.

Query row::

    {"id", "source",
     "split": "sft" | "rl" | "val" | None,       (``pipeline/splits.py``)
     "text", "answer",          the question and its final answer
     "doc_ids": [...],          the query's gold passages (its qrels,
                                binary)
     "entity_names": [...]}     every entity name of the source structure
                                (InfoSeek's tree, TRQA's members;
                                ``names.mentions`` skips an answer inside a
                                longer one); else [].  The gold belief
                                writer hides those the query does not name
                                (``init/fact_gold.hidden_names``; TRQA's
                                are its members' names, never hidden)

A multi-member query (TRQA, ``member_row``) is read as its row with
``members`` (TRQA's ``entity_values``, each with its value and documents,
``passage_ids``, named by the Wikipedia title of its first document: "San
Fernando, La Union", not TRQA's label "San Fernando"; the label stays among
``entity_names``), ``property`` (the label) and ``aggregation``; the
TRQA builds write the row without them (``query_row``) and them as the
query's annotation line (``facts.member_line``).  The split sets ``split``
(``pipeline/relevance.finish``).

The prepared records keep the source's entity names
(``annotation.entity_names``, data_prepare) for the row's ``entity_names``.
"""

from pathlib import Path
from typing import Any, Dict, List

from utils.io import write_jsonl

from .names import entity_names

# The keys of a query row, in their order, and those a multi-member row
# adds (``member_row``).
QUERY_KEYS = ("id", "source", "split", "text", "answer", "doc_ids", "entity_names")
MEMBER_ROW_KEYS = ("members", "property", "aggregation")


def problems(row: dict) -> List[str]:
    """What breaks the row format in *row* (``[]``: none)."""
    return [] if tuple(row) == QUERY_KEYS else [f"query keys {sorted(row)}"]


def check(rows: List[dict]) -> None:
    """Refuse a row that breaks the row format (``problems``)."""
    for r in rows:
        bad = problems(r)
        if bad:
            raise SystemExit(f"gold annotation of {r['id']}: {'; '.join(bad)}")


def write(path: Path, rows: List[dict]) -> None:
    """Write the rows of the dataset (``check``ed by the caller before the
    split, ``pipeline/relevance.finish``)."""
    write_jsonl(path, rows)


def _dedup(items) -> list:
    return list(dict.fromkeys(items))


def _row(qid: str, source: str, text: str, answer: str, doc_ids: List[str], names: List[str]) -> dict:
    return {"id": qid, "source": source, "split": None, "text": text, "answer": answer, "doc_ids": doc_ids,
            "entity_names": names}


# ── Rows ─────────────────────────────────────────────────────────────────────

def row(record: dict, doc_ids: List[str]) -> dict:
    """The row of a kept question with its gold passages *doc_ids*."""
    names = (record.get("annotation") or {}).get("entity_names") or []
    return _row(record["id"], record["source"], record["question"], record["answer"], _dedup(doc_ids),
                list(names))


def value_texts(value: Any) -> List[str]:
    """A gold value as answer texts: one per item of a list, a whole float
    without its ".0"."""
    values = value if isinstance(value, list) else [value]
    out = []
    for v in values:
        if v is None or str(v).strip() == "":
            continue
        out.append(str(int(v)) if isinstance(v, float) and v.is_integer() else str(v))
    return out


def member_row(qid: str, source: str, query: str, answer: str, info: dict, qrels: List[str],
               titles: Dict[str, str]) -> dict:
    """The multi-member row of a TRQA query from its intermediate info
    (``entity_values``, ``property``, ``aggregation``): its row with its
    members (their values and documents, ``passage_ids``), property label
    and aggregation (``MEMBER_ROW_KEYS``).  A member is named by the title
    of its first document (*titles*: doc id -> page title), or by TRQA's
    label when it has none."""
    labels, members = [], []
    for v in info.get("entity_values") or []:
        doc_ids = _dedup(v.get("passage_ids") or [])
        label = str(v["entity"])
        labels.append(label)
        members.append({"entity": titles.get(doc_ids[0], label) if doc_ids else label, "value": v.get("value"),
                        "doc_ids": doc_ids})
    prop = (info.get("property") or {}).get("label") or None
    names = _dedup(n for m, label in zip(members, labels) for name in (m["entity"], label)
                   for n in entity_names(name))
    return {**_row(qid, source, query, answer, qrels, names), "members": members, "property": prop,
            "aggregation": info.get("aggregation")}


def query_row(row: dict) -> dict:
    """The query row of a multi-member row (``member_row``): without its
    members, property and aggregation (the annotation line's)."""
    return {k: row[k] for k in QUERY_KEYS}
