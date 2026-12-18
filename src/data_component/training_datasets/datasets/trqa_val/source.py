"""The source of a TRQA training dataset: the validation queries of its
subsets (``VAL_SUBSETS``; local files under ``DATA_ROOT/trqa_raw``,
``layout.trqa_raw_files``), each with its intermediate info and its qrels
rows (``meta``, copied unchanged); the gold pages are the relevant qrels
documents (grade above 0).  The id is TRQA's (the collections' ids do not
collide; ``prepare.py`` checks it)."""

from typing import Iterator

from data_component.layout import trqa_raw_files
from utils.io import iter_jsonl

from . import VAL_SUBSETS
from ....annotation.trqa_files import docs_of, qrels_lines

SPLIT = "validation"


def info(dataset: str) -> dict:
    return {"files": [str(trqa_raw_files(s, SPLIT)["queries"]) for s in VAL_SUBSETS[dataset]]}


def load(dataset: str) -> Iterator[dict]:
    for subset in VAL_SUBSETS[dataset]:
        files = trqa_raw_files(subset, SPLIT)
        info = {str(r["qid"]): r for r in iter_jsonl(files["info"])}
        qrels = qrels_lines(files["qrels"])
        for row in iter_jsonl(files["queries"]):
            qid = str(row["id"])
            docs = list(dict.fromkeys(docs_of(qrels.get(qid, [])).get(qid, [])))
            yield {
                "id": qid, "source": f"trqa_{subset}",
                "question": str(row["text"]).strip(), "answer": str(row["answer"]).strip(),
                "gold": [{"key": f"doc:{d}", "kind": "doc", "id": d} for d in docs],
                "annotation": None,
                "meta": {"info": info.get(qid, {}), "qrels": qrels.get(qid, [])},
            }
