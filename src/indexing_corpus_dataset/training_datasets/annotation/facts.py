"""The fact annotations of a training dataset: one line per query of its
queries file (``annotations/{dataset}.jsonl`` of ``TRAINING_DATASETS_ROOT``,
``layout.annotations_path``), in the same order, written by stage
data_relevance next to the queries and qrels.  The query's text, answer,
split and gold passages stay in its row (``rows.py``); a line holds only
the facts.

Line (infoseek_hard, frames, webshaper, openresearcher)::

    {"id",
     "facts": [{"statement",    the fact, its value blanked (``[___]``)
                "doc_ids",      the fact's gold passages, in page order
                "value"}],      the value; None: not known
     "answer_words"}            openresearcher only: the answer's word count
                                (``features.answer_words``; many of its
                                answers are a sentence or more, a later
                                split may keep the short ones)

Line (the TRQA datasets and trqa_test: a multi-member query)::

    {"id",
     "facts": [{"entity",       the member (the page title of its first
                                document, as in ``rows.member_row``)
                "doc_ids", "value"}],   one per member; no statement (the
                                gold belief writer states each member's
                                fact, ``init/trqa_gold.member_facts``)
     "property",                the property label of the members' values
     "aggregation"}             how the answer follows from them (TRQA, e.g.
                                ``AVG_TOP_K``)

The facts are the dataset's (``gold_passages/facts.py``): InfoSeek's
claims, the facts of FRAMES' and WebShaper's LLM, TRQA's members.

- statement (not of a member): its value slot is blanked (``blank_statement``),
  so the slot does not state its answer; the values of other facts of
  the question stay as names (a later hop names an earlier hop's answer).
  An InfoSeek attribute claim ("A was created in 1965 ...") has no value
  apart from the claim: its statement is the claim, its value None.
- value: the dataset's value; else (judged datasets) the value the judge
  extracted from the fact's passages when every extraction agrees; else
  None.  TRQA's value as TRQA gives it (a number, a text or a list).
- doc_ids: the union over a line's facts is the query's qrels
  (``check_against_qrels``).  A fact gets its judged relevant passages and
  the passage given to each of its Wikipedia pages without one (the
  page's first passage, its only one on a one-passage page;
  ``gold_passages/select.fact_docs``); TRQA: the member's documents.
"""

from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from utils.io import iter_jsonl, write_jsonl

# The blank of a statement's value (``gold_passages/facts.BLANK`` in brackets).
BLANK_TERM = "[___]"

# The keys of a line and of a fact, in their order.
LINE_KEYS = ("id", "facts")
ANSWER_WORDS_LINE_KEYS = ("id", "facts", "answer_words")
FACT_KEYS = ("statement", "doc_ids", "value")
MEMBER_LINE_KEYS = ("id", "facts", "property", "aggregation")
MEMBER_FACT_KEYS = ("entity", "doc_ids", "value")


def blank_statement(statement: str, value: Any) -> str:
    """*statement* with its value slot blanked: the last bracketed *value*
    (``[v]``) as ``[___]``.  Other mentions of the value stay (an entity
    named like its value, an InfoSeek claim that names its target before
    the bracket): the gold belief writer reads the value next to the
    statement and checks its beliefs for it (``fact_gold``).  As is for a
    value None (the statement has its blank) or a value equal to the whole
    statement (an InfoSeek attribute claim)."""
    if value is None:
        return statement
    text = str(value).strip()
    if not text or text == statement.strip():
        return statement
    head, slot, tail = statement.rpartition(f"[{text}]")
    return f"{head}{BLANK_TERM}{tail}" if slot else statement


def line(qid: str, facts: List[dict]) -> dict:
    """The line of a query of infoseek_hard, frames, webshaper or
    openresearcher (without its ``answer_words``); *facts*:
    ``{"statement", "doc_ids", "value"}`` each."""
    return {"id": qid, "facts": [{k: f[k] for k in FACT_KEYS} for f in facts]}


def member_line(qid: str, facts: List[dict], prop: Optional[str], aggregation: Optional[str]) -> dict:
    """The line of a multi-member query (the TRQA datasets, trqa_test); *facts*: ``{"entity",
    "doc_ids", "value"}`` each (other keys are dropped)."""
    return {"id": qid, "facts": [{k: f[k] for k in MEMBER_FACT_KEYS} for f in facts], "property": prop,
            "aggregation": aggregation}


def problems(item: dict) -> List[str]:
    """What breaks the line format in *item* (``[]``: none)."""
    keys = tuple(item)
    if keys not in (LINE_KEYS, ANSWER_WORDS_LINE_KEYS, MEMBER_LINE_KEYS):
        return [f"line keys {sorted(item)}"]
    want = MEMBER_FACT_KEYS if keys == MEMBER_LINE_KEYS else FACT_KEYS
    return [f"fact keys {sorted(f)}" for f in item["facts"] if tuple(f) != want]


def check(lines: List[dict], rows: List[dict]) -> None:
    """Refuse a line that breaks the format, or lines that are not one per
    row of *rows* in their order."""
    if [str(x["id"]) for x in lines] != [str(r["id"]) for r in rows]:
        raise SystemExit("fact annotations: the lines are not one per query row, in the rows' order")
    for x in lines:
        bad = problems(x)
        if bad:
            raise SystemExit(f"fact annotations of {x['id']}: {'; '.join(bad)}")


def check_against_qrels(lines: List[dict], qrels: Dict[str, List[str]]) -> List[str]:
    """The ids of the lines whose facts' passages are not the query's
    qrels (*qrels*: the qrels lines of each query)."""
    out = []
    for x in lines:
        gold = {ln.split()[2] for ln in qrels.get(x["id"], [])}
        if {d for f in x["facts"] for d in f["doc_ids"]} != gold:
            out.append(x["id"])
    return out


def stats(lines: List[dict], mismatched: List[str]) -> dict:
    """The ``annotations`` section of ``stats.json``."""
    facts = [f for x in lines for f in x["facts"]]
    per_query = Counter(len(x["facts"]) for x in lines)
    n = len(facts)
    return {"queries": len(lines), "facts": n,
            "facts_per_query": round(n / len(lines), 2) if lines else None,
            "queries_without_facts": per_query.get(0, 0),
            "facts_with_value": sum(f["value"] is not None for f in facts),
            "facts_without_value": sum(f["value"] is None for f in facts),
            "facts_without_docs": sum(not f["doc_ids"] for f in facts),
            "facts_without_blank": sum(BLANK_TERM not in f["statement"] for f in facts if "statement" in f),
            "facts_with_extra_blank": sum(f["statement"].count(BLANK_TERM) > 1 for f in facts if "statement" in f),
            "docs_per_fact": round(sum(len(f["doc_ids"]) for f in facts) / n, 2) if n else None,
            "queries_docs_not_qrels": len(mismatched)}


def write(path: Path, lines: List[dict], rows: List[dict]) -> None:
    """Write the lines of the dataset (``check``ed against its *rows*)."""
    check(lines, rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(path, lines)


def read(path: Path | str) -> Dict[str, dict]:
    """The lines of an annotations file by query id ({} without the file)."""
    path = Path(path)
    return {str(x["id"]): x for x in iter_jsonl(path)} if path.exists() else {}


def members_of(item: Optional[dict]) -> List[dict]:
    """The members of a multi-member line (``{"entity", "value",
    "doc_ids"}`` each, the facts in their order); [] for another line or
    None."""
    if not item or "entity" not in (item["facts"][0] if item["facts"] else {}):
        return []
    return [{"entity": f["entity"], "value": f["value"], "doc_ids": list(f["doc_ids"])} for f in item["facts"]]


def member_rows(rows: Iterable[dict], lines: Dict[str, dict]) -> Dict[str, dict]:
    """The query rows of a dataset, each with its ``members``, ``property``
    and ``aggregation`` from its line of *lines* (``read``; [] and None for a
    query without members), by id: the multi-member row the gold beliefs of
    TRQA are made from (``uncertainty_quantification/methods/belief_model/init/trqa_gold.py``)."""
    out = {}
    for r in rows:
        item = lines.get(str(r["id"]))
        out[str(r["id"])] = {**r, "members": members_of(item), "property": (item or {}).get("property"),
                             "aggregation": (item or {}).get("aggregation")}
    return out


def read_member_rows(queries: Path | str, annotations: Path | str) -> Dict[str, dict]:
    """``member_rows`` of the queries file *queries* with the annotations
    file *annotations*; FileNotFoundError when either is missing (every
    query would read as one without members)."""
    for path in (Path(queries), Path(annotations)):
        if not path.exists():
            raise FileNotFoundError(f"multi-member rows: {path} not found")
    return member_rows(iter_jsonl(queries), read(annotations))
