"""Build musique's queries, qrels and annotations from FlashRAG's release
as downloaded (``layout.flashrag_raw_file``: MuSiQue's dev set with its
question decomposition) and the corpus, wiki18_100w, in one run::

    {out_dir}/queries/queries_test.jsonl           the release's queries that are kept
    {out_dir}/qrels/qrels_test.txt                 binary, the gold passages of a query's hops
    {out_dir}/annotations/annotations_test.jsonl   one line per query, in the queries' order

A hop of the decomposition is a sub-question, its answer and a supporting
paragraph (a Wikipedia title and text).  Its gold passages:

1. by rule (``mapping.py``, no LLM): the corpus passages of the
   paragraph's page that hold the hop's answer with the paragraph's text
   around it;
2. else by the fact-passage judge (``training_datasets/gold_passages/
   judge.py``, the check variant: the hop's answer is known): the judge
   reads at most ``RECOVER_CAP`` passages of the page
   (``recover_candidates``: those that hold the paragraph's text without
   the answer word for word, then those that hold the answer, the closest
   to the paragraph first) and the passages it calls relevant are the
   hop's gold passages;
3. a hop whose page is not in the corpus under the paragraph's title (a
   page renamed since 2018) is judged the same way on the passages of any
   page that hold the answer with its context (``mapping.find_by_text``).

A hop without such a passage has none.  A query's qrels are the gold
passages of its hops.  A query is kept when at most
``MAX_HOPS_WITHOUT_GOLD`` of its hops have no gold passage and one has
(its retrieval is scored against the others); the queries left out and,
for a kept query, the number of its hops without a gold passage are in
``build_stats.json``.

The queries are the release's (``release.query_record``), in its order.
An annotation line is the fact line of the training datasets
(``annotation/facts.py``), one fact per hop in the decomposition's order::

    {"id", "facts": [{"statement", "doc_ids", "value"}]}

- statement: the hop's sub-question with ``[___]`` for its value.  A
  relation hop (``subject >> relation``) as "the [relation] of [subject]
  is [___]", any other as the sub-question followed by the blank.  A
  reference to an earlier hop (``#1``) is replaced by that hop's answer.
- value: the hop's answer.
- doc_ids: the hop's gold passages ([] for a hop without one).

The run, in order:

1. the passages of the hops' pages, one corpus scan
   (``mapping.find_candidates``), kept in
   ``DATA_ROOT/flashrag_raw/musique/candidates.jsonl``;
2. the rule's gold passages of every hop;
3. the passages of other pages for the hops whose page is not in the
   corpus, one more corpus scan, kept in ``other_pages.jsonl``;
4. the judge, on the pairs without a kept label of (a) the hops the rule
   leaves without a gold passage and (b) the mapping test: ``TEST_PAIRS``
   (hop, passage) pairs sampled evenly over the kinds of the rule's
   candidates (holds the answer or not, how much of the answer's context).
   The test's labels only feed the report;
5. the three files;
6. the report, printed and saved as ``build_stats.json``: the hops and
   queries with a gold passage, why the other hops have none, and the
   share of the test sample the judge calls relevant, per kind.

The judge's labels are kept next to this file (``LABELS_PATH``, one row
per (hop statement with its answer, passage) pair: ``{"statement",
"doc_id", "label", "model", "prompt"}``, appended as the judge answers),
so a run with every label kept makes no call, needs no API key and
writes the same files on any machine.  A failed call is not kept (asked
again by the next run); a reply without a label is kept with ``label``
null and asked again, final (``NO-LABEL``, not relevant) after
``MAX_REPLY_FAILURES`` of them.  The files are not written while a pair
of (a) has no label: run again.  Labels of another judge or of other
judge prompts are refused.
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

# Running this file by path: src/ on sys.path so `import data_component` resolves.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data_component.annotation import facts as annotation_facts  # noqa: E402
from data_component.flashrag.mapping import (  # noqa: E402
    CONTEXT_MIN, CONTEXT_WORDS, contains_answer, find_by_text, find_candidates, gold_passages, is_gold,
    normalize_title, paragraph_key, scored_passages,
)
from data_component.flashrag.release import query_record  # noqa: E402
from data_component.layout import (  # noqa: E402
    WIKI18_SPLIT, annotations_path, dataset_root, default_corpus_path, flashrag_raw_file, qrels_base, queries_base,
)
from data_component.llm import MAX_REPLY_FAILURES, require_api_key  # noqa: E402
from utils.io import atomic_write_text, drop_partial_line, iter_jsonl, read_jsonl, write_jsonl  # noqa: E402

DATASET = "musique"
BLANK = annotation_facts.BLANK_TERM
_REF_RE = re.compile(r"#(\d+)")
# A kept query has at most this many hops without a gold passage.
MAX_HOPS_WITHOUT_GOLD = 1
# The passages of a hop the judge reads, and how many of them may hold the
# paragraph's text without the answer word for word.
RECOVER_CAP = 5
RECOVER_TEXT = 2
# A passage without the answer holds the paragraph's text from this overlap.
NO_ANSWER_OVERLAP = 0.5
# The mapping test: its (hop, passage) pairs, the seed of the sample and
# the bins of the answer's context (lower bounds).
TEST_PAIRS = 300
TEST_SEED = 0
BINS = (0.0, 0.3, 0.5, 0.8)
# The judge's kept labels (module docstring).
LABELS_PATH = Path(__file__).resolve().parent / "judge_labels.jsonl"
JUDGE_THREADS = 16

# A judged pair: (hop statement with its answer, passage id).
Pair = Tuple[str, str]


# ===========================================================================
# Hops
# ===========================================================================

def hops_of(row: dict) -> List[dict]:
    """The hops of a release row, in the decomposition's order:
    ``{"question", "answer", "title", "paragraph", "subject", "relation"}``,
    the sub-question with its references to earlier hops (``#k``) replaced
    by their answers; ``subject`` and ``relation`` of a relation hop
    (``subject >> relation``), else None."""
    steps = row["metadata"]["question_decomposition"]
    answers = [str(s["answer"]).strip() for s in steps]

    def resolved(text: str) -> str:
        return _REF_RE.sub(lambda m: answers[int(m.group(1)) - 1] if 0 < int(m.group(1)) <= len(answers)
                           else m.group(0), text).strip()

    out = []
    for step, answer in zip(steps, answers):
        raw = str(step["question"])
        subject = relation = None
        if raw.count(">>") == 1:
            subject, relation = (resolved(part) for part in raw.split(">>"))
        support = step["support_paragraph"]
        out.append({"question": resolved(raw), "answer": answer, "title": support["title"],
                    "paragraph": support["paragraph_text"], "subject": subject, "relation": relation})
    return out


def statement(hop: dict, value: Optional[str] = None) -> str:
    """The hop as a fact statement, its value slot *value* in brackets
    (None: the blank)."""
    slot = f"[{value}]" if value is not None else BLANK
    if hop["subject"] and hop["relation"]:
        return f"the [{hop['relation']}] of [{hop['subject']}] is {slot}"
    return f"{hop['question']} {slot}"


# ===========================================================================
# Corpus scans, kept
# ===========================================================================

def raw_dir(root: Optional[Path]) -> Path:
    return flashrag_raw_file(DATASET, root).parent


def _kept_scan(path: Path, version: dict, rescan: bool) -> Optional[Iterator[dict]]:
    """The lines of the kept scan *path* after its header when it was made
    as *version* says (the corpus file by its path and size), else None."""
    if not path.exists() or rescan:
        return None
    lines = iter_jsonl(path)
    if next(lines, None) == {"version": version}:
        return lines
    print(f"{path} was made from another corpus file or by another rule: scanning again")
    return None


def load_candidates(rows: List[dict], corpus: Path, root: Optional[Path], rescan: bool = False,
                    workers: Optional[int] = None) -> Dict[str, List[dict]]:
    """``{normalized title: passages}`` of the pages of the supporting
    paragraphs of every hop of *rows* (``mapping.find_candidates``), read
    from the kept file when it was made from the corpus file, else
    scanned and kept."""
    path = raw_dir(root) / "candidates.jsonl"
    version = {"corpus": str(corpus), "size": corpus.stat().st_size, "by": "title"}
    lines = _kept_scan(path, version, rescan)
    if lines is not None:
        return {line["title"]: line["passages"] for line in lines}
    titles = {hop["title"] for row in rows for hop in hops_of(row)}
    print(f"Scanning {corpus} for the passages of {len(titles)} pages ...")
    found = find_candidates(corpus, titles, workers)
    write_jsonl(path, [{"version": version}] + [{"title": t, "passages": p} for t, p in found.items()])
    print(f"  Wrote {path} ({len(found)} pages, {sum(len(p) for p in found.values())} passages)")
    return found


# ===========================================================================
# The mapping of every hop
# ===========================================================================

def map_hops(rows: List[dict], candidates: Dict[str, List[dict]]) -> List[dict]:
    """One record per hop of *rows*: ``{"qid", "hop", "n_hops", ...the
    hop, "page": its page is in the corpus, "scored": the page's passages
    (``mapping.scored_passages``), "texts": ``{id: passage}`` of them,
    "gold": its gold passages, "gold_by": "rule" or None}``.  Hops with
    the same paragraph and answer are scored once."""
    out = []
    memo: Dict[tuple, List[dict]] = {}
    for row in rows:
        hops = hops_of(row)
        for k, hop in enumerate(hops, 1):
            passages = candidates.get(normalize_title(hop["title"]))
            key = (hop["title"], hop["paragraph"], hop["answer"])
            if key not in memo:
                memo[key] = scored_passages(hop["paragraph"], hop["answer"], passages or [])
            gold = gold_passages(memo[key])
            out.append({"qid": str(row["id"]), "hop": k, "n_hops": len(hops), **hop, "page": passages is not None,
                        "scored": memo[key], "texts": {p["id"]: p for p in passages or []}, "gold": gold,
                        "gold_by": "rule" if gold else None})
    return out


def _text_key(r: dict) -> str:
    return paragraph_key(r["title"], r["paragraph"]) + ":" + r["answer"]


def add_other_pages(records: List[dict], corpus: Path, root: Optional[Path], rescan: bool = False,
                    workers: Optional[int] = None) -> None:
    """Give every hop of *records* whose page is not in the corpus the
    passages of other pages that hold its answer with its context
    (``mapping.find_by_text``), as ``r["scored"]`` (``scored_passages``;
    only those that would be gold by the rule) and ``r["texts"]``.  Read
    from the kept file when it was made from the corpus file by the rule
    as it is, else scanned and kept."""
    lost = [r for r in records if not r["page"]]
    path = raw_dir(root) / "other_pages.jsonl"
    version = {"corpus": str(corpus), "size": corpus.stat().st_size, "by": "text",
               "context_min": CONTEXT_MIN, "context_words": CONTEXT_WORDS}
    lines = _kept_scan(path, version, rescan)
    if lines is not None:
        found = {line["key"]: line["passages"] for line in lines}
    else:
        targets = {_text_key(r): (r["paragraph"], r["answer"]) for r in lost}
        print(f"Scanning {corpus} for the text of {len(targets)} hops whose page is not in the corpus ...")
        found = find_by_text(corpus, targets, workers)
        write_jsonl(path, [{"version": version}] + [{"key": k, "passages": p} for k, p in found.items()])
        print(f"  Wrote {path} ({len(found)} hops, {sum(len(p) for p in found.values())} passages)")
    for r in lost:
        passages = found.get(_text_key(r)) or []
        scored = scored_passages(r["paragraph"], r["answer"], passages)
        r["scored"] = [c for c in scored if is_gold(c["context"], c["holds_answer"])]
        r["texts"] = {p["id"]: p for p in passages}


# ===========================================================================
# The judge and its kept labels
# ===========================================================================

class Labels:
    """The judge's kept labels of *path* (module docstring), all by
    *model* with the judge prompts as they are (else SystemExit)."""

    def __init__(self, path: Path, model: str) -> None:
        from data_component.training_datasets.gold_passages.judge import judge_prompt_hash

        self.path, self.model, self.prompt = path, model, judge_prompt_hash()
        self._labels: Dict[Pair, str] = {}
        self._failures: Counter = Counter()
        drop_partial_line(path)  # of a killed run
        for row in (iter_jsonl(path) if path.exists() else ()):
            if (row["model"], row["prompt"]) != (model, self.prompt):
                raise SystemExit(f"musique: {path} holds labels of judge {row['model']} with prompts {row['prompt']}, "
                                 f"not {model} with prompts {self.prompt}: judge with that model, or move the file "
                                 f"away to judge every pair again")
            self._take(row)

    def __len__(self) -> int:
        return len(self._labels)

    def _take(self, row: dict) -> None:
        from data_component.training_datasets.gold_passages.judge import NO_LABEL

        key = (row["statement"], row["doc_id"])
        if row["label"] is not None:
            self._labels[key] = row["label"]
            return
        self._failures[key] += 1
        if self._failures[key] >= MAX_REPLY_FAILURES:
            self._labels.setdefault(key, NO_LABEL)

    def label(self, key: Pair) -> Optional[str]:
        """The label of a pair; None: not judged (or to ask again)."""
        return self._labels.get(key)

    def relevant(self, key: Pair) -> bool:
        from data_component.training_datasets.gold_passages.judge import relevant

        return relevant(self._labels.get(key))

    def judge(self, pairs: Dict[Pair, Tuple[dict, dict]]) -> int:
        """Judge the *pairs* (``{key: (hop record, passage)}``) without a
        label, each row appended as its call answers; the calls that
        failed."""
        from data_component.training_datasets.gold_passages.judge import Judge

        todo = {key: pair for key, pair in pairs.items() if self.label(key) is None}
        print(f"Judge: {len(pairs) - len(todo)} of {len(pairs)} pairs have a kept label, {len(todo)} to judge "
              f"({self.model})")
        if not todo:
            return 0
        require_api_key(self.model, f"musique: the {len(todo)} (hop, passage) pairs to judge", "--judge-model")
        judge = Judge(self.model, max_tokens=128)

        def one(key: Pair) -> Tuple[Optional[str], str]:
            r, passage = todo[key]
            fact = {"entity": r["subject"] or r["title"], "property": r["relation"], "value": r["answer"],
                    "statement": key[0]}
            label, _, reply = judge.label(fact, {"title": passage["title"], "text": passage["text"]})
            return label, reply

        failed = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=JUDGE_THREADS) as pool, open(self.path, "a", encoding="utf-8") as f:
            futures = {pool.submit(one, key): key for key in todo}
            for future in as_completed(futures):
                key = futures[future]
                try:
                    label, reply = future.result()
                except Exception as exc:  # an API error: the pair is asked again by the next run
                    failed += 1
                    print(f"  call failed ({type(exc).__name__}): {key[0][:60]} / {key[1]}")
                    continue
                row = {"statement": key[0], "doc_id": key[1], "label": label, "model": self.model,
                       "prompt": self.prompt}
                if label is None:
                    row["reply"] = reply
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                self._take(row)
        print(f"  Wrote {self.path} (+{len(todo) - failed} pairs; {failed} calls failed)")
        return failed


def recover_candidates(r: dict) -> List[dict]:
    """The passages of a hop's page the judge reads (of ``r["scored"]``,
    at most ``RECOVER_CAP``): the ``RECOVER_TEXT`` that hold most of the
    paragraph without the answer word for word (the answer may be written
    another way), then those that hold the answer, the closest to the
    paragraph first.  None for a page with neither.  A hop whose page is
    not in the corpus: the passages of other pages that hold its answer
    with its context (``add_other_pages``), the closest first."""
    if not r["page"]:
        return r["scored"][:RECOVER_CAP]
    text = sorted((c for c in r["scored"] if not c["holds_answer"] and c["overlap"] >= NO_ANSWER_OVERLAP),
                  key=lambda c: -c["overlap"])[:RECOVER_TEXT]
    return text + [c for c in r["scored"] if c["holds_answer"]][:RECOVER_CAP - len(text)]


def recover_pairs(records: List[dict]) -> Dict[Pair, Tuple[dict, dict]]:
    """The pairs the judge reads for the hops without a gold passage:
    ``{key: (hop record, passage)}``."""
    return {(statement(r, r["answer"]), c["id"]): (r, r["texts"][c["id"]])
            for r in records if not r["gold"] for c in recover_candidates(r)}


def apply_recovered(records: List[dict], labels: Labels) -> int:
    """Give every hop of *records* without a gold passage the passages the
    judge called relevant (``gold_by`` "judge", "judge_other_page" for a
    hop whose page is not in the corpus); the hops recovered."""
    n = 0
    for r in records:
        if r["gold"]:
            continue
        text = statement(r, r["answer"])
        gold = [c["id"] for c in recover_candidates(r) if labels.relevant((text, c["id"]))]
        if gold:
            r["gold"], r["gold_by"] = gold, "judge" if r["page"] else "judge_other_page"
            n += 1
    return n


# ===========================================================================
# The mapping test: a judged sample of the rule's candidates
# ===========================================================================

def _kind(c: dict) -> Optional[tuple]:
    """The test cell of a scored candidate: ``("answer", context bin)``,
    ``("no answer, paragraph text", 0.0)`` or None (the rest of the page)."""
    if c["holds_answer"]:
        return "answer", max(b for b in BINS if b <= c["context"] + 1e-9)
    return ("no answer, paragraph text", 0.0) if c["overlap"] >= NO_ANSWER_OVERLAP else None


def test_sample(records: List[dict]) -> Tuple[Dict[tuple, int], Dict[Pair, Tuple[dict, dict, dict]]]:
    """``(the candidates of each cell, the sample)``: ``TEST_PAIRS``
    (hop, candidate) pairs of the hops whose page is in the corpus,
    sampled evenly over the candidates' cells (``_kind``) with
    ``TEST_SEED``, as ``{key: (hop record, candidate, passage)}``."""
    cells: Dict[tuple, Dict[Pair, tuple]] = {}
    for r in records:
        if not r["page"]:
            continue
        for c in r["scored"]:
            cell = _kind(c)
            if cell is not None:
                cells.setdefault(cell, {})[(statement(r, r["answer"]), c["id"])] = (r, c, r["texts"][c["id"]])
    rng = random.Random(TEST_SEED)
    per_cell = max(1, TEST_PAIRS // max(1, len(cells)))
    sample: Dict[Pair, tuple] = {}
    for cell in sorted(cells):
        keys = list(cells[cell])
        for key in rng.sample(keys, min(per_cell, len(keys))):
            sample[key] = cells[cell][key]
    return {cell: len(pairs) for cell, pairs in cells.items()}, sample


def test_report(cells: Dict[tuple, int], sample: Dict[Pair, Tuple[dict, dict, dict]], labels: Labels) -> dict:
    """The share of the sample's judged pairs the judge calls relevant,
    per cell and for the candidates the rule takes as gold or not."""
    judged = [(_kind(c), is_gold(c["context"], c["holds_answer"]), labels.relevant(key))
              for key, (_, c, _) in sample.items() if labels.label(key) is not None]

    def share(rows: List[tuple]) -> dict:
        return {"pairs": len(rows), "relevant": round(sum(row[2] for row in rows) / len(rows), 3) if rows else None}

    return {"model": labels.model, "sampled": len(sample), "pairs": len(judged),
            "cells": [{"kind": cell[0], "context": cell[1], "candidates": cells[cell],
                       **share([row for row in judged if row[0] == cell])} for cell in sorted(cells)],
            "by_rule": {name: share([row for row in judged if row[1] == gold])
                        for gold, name in ((True, "gold by the rule"), (False, "not gold by the rule"))}}


# ===========================================================================
# The report
# ===========================================================================

def _outcome(r: dict) -> str:
    if r["gold"]:
        return "gold passage"
    if not r["page"]:
        return "no gold: the page is not in the corpus"
    if not contains_answer(r["paragraph"], r["answer"]):
        return "no gold: the paragraph does not hold the answer word for word"
    if any(c["overlap"] >= NO_ANSWER_OVERLAP for c in r["scored"]):
        return "no gold: the paragraph is in the corpus without the answer"
    if any(c["holds_answer"] for c in r["scored"]):
        return "no gold: the page names the answer in another text"
    return "no gold: the page has neither the paragraph nor the answer"


def _by_query(records: List[dict]) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = {}
    for r in records:
        out.setdefault(r["qid"], []).append(r)
    return out


def mapping_report(records: List[dict]) -> dict:
    """The mapping numbers of the report, over every hop and query of the
    release."""
    n = len(records)
    by_query = _by_query(records)
    mapped = [r for r in records if r["gold"]]
    missing = Counter(sum(not r["gold"] for r in hops) for hops in by_query.values() if any(r["gold"] for r in hops))
    return {
        "context_min": CONTEXT_MIN, "context_words": CONTEXT_WORDS,
        "hops": n, "queries": len(by_query),
        "hops_with_page": sum(r["page"] for r in records),
        "hops_with_gold": len(mapped), "hops_with_gold_share": round(len(mapped) / n, 4),
        "hops_with_gold_by": dict(Counter(r["gold_by"] for r in mapped)),
        "gold_passages_per_mapped_hop": round(sum(len(r["gold"]) for r in mapped) / len(mapped), 2) if mapped else None,
        "hops_by_outcome": dict(Counter(_outcome(r) for r in records).most_common()),
        "hops_with_gold_by_hop_count": {
            str(k): round(sum(bool(r["gold"]) for r in records if r["n_hops"] == k)
                          / sum(r["n_hops"] == k for r in records), 4) for k in sorted({r["n_hops"] for r in records})},
        "queries_no_hop": sum(not any(r["gold"] for r in hops) for hops in by_query.values()),
        "queries_by_hops_without_gold": {str(k): missing[k] for k in sorted(missing)},
    }


def print_report(stats: dict) -> None:
    q = stats["queries"]
    print(f"\nGold by the rule: a passage of the paragraph's page that holds the hop's answer and at least "
          f"{stats['context_min']} of its context (the answer and {stats['context_words']} words on each side)")
    print(f"Hops: {stats['hops']} of {q} queries; page in the corpus: {stats['hops_with_page']} "
          f"({stats['hops_with_page'] / stats['hops']:.1%})")
    print(f"Hops with a gold passage: {stats['hops_with_gold']} ({stats['hops_with_gold_share']:.1%}; "
          f"{stats['hops_with_gold_by']}), {stats['gold_passages_per_mapped_hop']} passages each; by hops of the "
          f"question: {stats['hops_with_gold_by_hop_count']}")
    for reason, count in stats["hops_by_outcome"].items():
        print(f"  {count:>5}  {reason}")
    print(f"Queries by hops without a gold passage: {stats['queries_by_hops_without_gold']}; no hop with one: "
          f"{stats['queries_no_hop']}")
    print(f"Queries kept (at most {MAX_HOPS_WITHOUT_GOLD} hop without a gold passage): {stats['queries_kept']} of {q}")
    test = stats["judged_sample"]
    print(f"\nMapping test ({test['pairs']} of {test['sampled']} sampled pairs judged, {test['model']}):\n"
          f"  candidate                   context   candidates   judged   relevant")
    for cell in test["cells"]:
        share = f"{cell['relevant']:>8.1%}" if cell["relevant"] is not None else f"{'-':>8}"
        print(f"  {cell['kind']:<27} {cell['context']:>5.1f}+   {cell['candidates']:>10}   {cell['pairs']:>6}   "
              f"{share}")
    for name, entry in test["by_rule"].items():
        if entry["pairs"]:
            print(f"  {name:<27}                        {entry['pairs']:>6}   {entry['relevant']:>8.1%}")


# ===========================================================================
# The files
# ===========================================================================

def build(rows: List[dict], records: List[dict], out_dir: Path) -> dict:
    """Write the queries, the qrels and the annotations of the kept
    queries (module docstring); the build's numbers."""
    by_query = _by_query(records)
    lines, qrels_lines, kept, hops_without_gold = [], [], [], {}
    removed: Dict[str, List[str]] = {"no_hop_with_gold": [], "hops_without_gold": []}
    for query in (query_record(row) for row in rows):
        qid = query["id"]
        facts = [{"statement": statement(r), "doc_ids": r["gold"], "value": r["answer"]} for r in by_query[qid]]
        missing = sum(not f["doc_ids"] for f in facts)
        if missing == len(facts):
            removed["no_hop_with_gold"].append(qid)
            continue
        if missing > MAX_HOPS_WITHOUT_GOLD:
            removed["hops_without_gold"].append(qid)
            continue
        kept.append(query)
        if missing:
            hops_without_gold[qid] = missing
        lines.append(annotation_facts.line(qid, facts))
        qrels_lines += [f"{qid} 0 {doc_id} 1" for doc_id in dict.fromkeys(d for f in facts for d in f["doc_ids"])]

    annotation_facts.check(lines, kept)
    per_query: Dict[str, List[str]] = {}
    for line in qrels_lines:
        per_query.setdefault(line.split()[0], []).append(line)
    mismatched = annotation_facts.check_against_qrels(lines, per_query)
    if mismatched:
        raise SystemExit(f"musique: the facts' passages are not the qrels of {len(mismatched)} queries: "
                         f"{mismatched[:5]}")

    queries_path = queries_base(out_dir, WIKI18_SPLIT).with_suffix(".jsonl")
    write_jsonl(queries_path, kept)
    print(f"  Wrote {queries_path} ({len(kept)} queries; of the release's {len(rows)}, "
          f"{len(removed['no_hop_with_gold'])} without a gold passage and {len(removed['hops_without_gold'])} with "
          f"more than {MAX_HOPS_WITHOUT_GOLD} hop without one left out)")
    qrels_path = qrels_base(out_dir, WIKI18_SPLIT).with_suffix(".txt")
    qrels_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(qrels_path, "".join(line + "\n" for line in qrels_lines))
    print(f"  Wrote {qrels_path} ({len(qrels_lines)} judgments, {len(per_query)} queries)")
    out = annotations_path(DATASET, out_dir, split=WIKI18_SPLIT)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out, lines)
    annotations = annotation_facts.stats(lines, mismatched)
    print(f"  Wrote {out} ({len(lines)} lines, {annotations['facts']} facts)")

    by_source: Counter = Counter()
    for query in kept:
        seen: Dict[str, str] = {}
        for r in by_query[query["id"]]:
            for doc_id in r["gold"]:
                seen.setdefault(doc_id, r["gold_by"])
        by_source.update(seen.values())
    return {"max_hops_without_gold": MAX_HOPS_WITHOUT_GOLD, "queries_kept": len(kept),
            "gold_passages": len(qrels_lines), "gold_passages_by": dict(by_source), "annotations": annotations,
            "queries_removed": removed, "kept_queries_hops_without_gold": hops_without_gold}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build musique's queries, qrels and annotations (module docstring).")
    parser.add_argument("--out-dir", type=Path, default=dataset_root(DATASET),
                        help=f"musique's folder (default: {dataset_root(DATASET)}).")
    parser.add_argument("--raw-dir", type=Path, default=None,
                        help="Folder of FlashRAG's release as downloaded (default: DATA_ROOT/flashrag_raw).")
    parser.add_argument("--corpus-path", type=Path, default=default_corpus_path(DATASET),
                        help="The corpus file (default: wiki18_100w).")
    parser.add_argument("--rescan", action="store_true", help="Scan the corpus again (both kept scans).")
    parser.add_argument("--workers", type=int, default=None,
                        help="Processes of a corpus scan (default: the job's CPUs, at most 32).")
    parser.add_argument("--judge-model", default="openrouter/openai/gpt-4o-mini",
                        help="The fact-passage judge (the model of the kept labels).")
    args = parser.parse_args()

    raw = flashrag_raw_file(DATASET, args.raw_dir)
    if not raw.exists():
        raise SystemExit(f"musique: {raw} not found (download it first: download_datasets.py musique)")
    if not args.corpus_path.exists():
        raise SystemExit(f"musique: the corpus {args.corpus_path} not found (download_datasets.py musique)")
    labels = Labels(LABELS_PATH, args.judge_model)
    if not len(labels):
        # No kept label: the judge is called for sure, so ask for its key before the corpus scans.
        require_api_key(args.judge_model, "musique: the (hop, passage) pairs to judge", "--judge-model")

    rows = read_jsonl(raw)
    candidates = load_candidates(rows, args.corpus_path, args.raw_dir, args.rescan, args.workers)
    records = map_hops(rows, candidates)
    add_other_pages(records, args.corpus_path, args.raw_dir, args.rescan, args.workers)

    to_recover = recover_pairs(records)
    cells, sample = test_sample(records)
    labels.judge({**{key: (r, passage) for key, (r, _, passage) in sample.items()}, **to_recover})
    undecided = sum(labels.label(key) is None for key in to_recover)
    if undecided:
        raise SystemExit(f"musique: {undecided} pairs of the hops without a gold passage have no label (a failed "
                         f"call, or a reply without a label): nothing written, run again")
    print(f"  Hops with a gold passage by the judge: {apply_recovered(records, labels)}")

    stats = {**mapping_report(records), **build(rows, records, args.out_dir),
             "judged_sample": test_report(cells, sample, labels)}
    stats_path = raw_dir(args.raw_dir) / "build_stats.json"
    atomic_write_text(stats_path, json.dumps(stats, indent=2) + "\n")
    print_report(stats)
    print(f"\nSaved {stats_path}")


if __name__ == "__main__":
    main()


# Example usage:
# python src/data_component/flashrag/build_musique.py
