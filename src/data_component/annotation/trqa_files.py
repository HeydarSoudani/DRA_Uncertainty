"""TRQA's files as the gold annotation reads them: the relevant documents
of the qrels, the page title of each member's first document, and the
annotation line of a query.  Shared by the TRQA training datasets
(``training_datasets/datasets/trqa_val/``), the trqa_test build (``trqa_test/build_trqa_test.py``)
and the TRQA gold beliefs of the belief model
(``uncertainty_quantification/methods/belief_model/init/trqa_gold.py``), so trqa_test's annotations
and the training datasets' are made the same way."""

import html
from pathlib import Path
from typing import Dict, Iterable, List

from ..doc_lookup import CorpusLookup
from . import facts as annotation_facts


def qrels_lines(path: Path) -> Dict[str, List[str]]:
    """The qrels lines of each query of the TREC qrels file *path* (its
    non-blank lines, each ending with a newline, in file order)."""
    out: Dict[str, List[str]] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.setdefault(line.split()[0], []).append(line if line.endswith("\n") else line + "\n")
    return out


def docs_of(lines: Iterable[str]) -> Dict[str, List[str]]:
    """The relevant documents of each query in the qrels *lines*."""
    docs: Dict[str, List[str]] = {}
    for line in lines:
        parts = line.split()
        if len(parts) == 4 and float(parts[3]) > 0:
            docs.setdefault(parts[0], []).append(parts[2])
    return docs


def member_titles(lookup: CorpusLookup, infos: Iterable[dict]) -> Dict[str, str]:
    """The page title of each member's first document in the intermediate
    *infos* (doc id -> title), read from the corpus of *lookup*, its HTML
    entities unescaped (the corpus keeps "Angels &amp; Demons (film)", the
    Wikipedia title is "Angels & Demons (film)")."""
    firsts = list(dict.fromkeys(v["passage_ids"][0] for info in infos
                                for v in info.get("entity_values") or [] if v.get("passage_ids")))
    titles = {doc_id: html.unescape(doc["title"]).strip() for doc_id, doc in lookup.get(firsts).items()}
    return {doc_id: title for doc_id, title in titles.items() if title}


def require_corpus(path: Path, what: str) -> Path:
    """*path*, the corpus the members are named from; stop when it is not
    on disk (*what*: the build that needs it)."""
    if not Path(path).exists():
        raise SystemExit(f"{what}: the corpus {path} is not on disk (the members are named by the page "
                         "titles of their documents)")
    return Path(path)


def annotation_line(row: dict) -> dict:
    """The annotation line of a multi-member row (``rows.member_row``): one
    fact per member (entity, documents, value)."""
    facts = [{"entity": m["entity"], "doc_ids": m["doc_ids"], "value": m["value"]} for m in row["members"]]
    return annotation_facts.member_line(row["id"], facts, row["property"], row["aggregation"])
