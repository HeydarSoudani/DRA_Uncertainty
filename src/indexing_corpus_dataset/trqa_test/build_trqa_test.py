"""Build trqa_test from TRQA's release as downloaded (``trqa_raw``,
``layout.trqa_raw_files``): per subset (wiki1, wiki2, ecommerce), the test
files in the canonical layout, the subset as the split::

    {out_dir}/queries/queries_{subset}.jsonl          the raw test queries, verbatim
    {out_dir}/qrels/qrels_{subset}.txt                the raw test qrels, verbatim
    {out_dir}/annotations/annotations_{subset}.jsonl  one line per query, in the
                                                      queries' order

An annotation line is the one the TRQA training datasets write
(``training_datasets/datasets/trqa/trqa.annotation_line``): one fact per
member of the query's intermediate info (entity, documents, value), the property label and
the aggregation; a member is named by the page title of its first document
in ``{out_dir}/corpus`` (``member_titles``).  A subset whose corpus is not
on disk gets its queries and qrels only (an annotations file of an earlier
build is removed: it may not match them); build it again once the corpus
is there.  The corpus and indices are not written here (``download/``,
``indexing/``).  No LLM call.
"""

import argparse
import shutil
import sys
from pathlib import Path

# Running this file by path: src/ on sys.path so `import indexing_corpus_dataset` resolves.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from indexing_corpus_dataset.shared.doc_lookup import CorpusLookup  # noqa: E402
from indexing_corpus_dataset.shared.layout import (  # noqa: E402
    TRQA_RAW_FOLDER, TRQA_SUBSETS, TRQA_TEST, annotations_path, corpus_path, qrels_base, queries_base,
    trqa_corpus_name, trqa_raw_files,
)
from indexing_corpus_dataset.training_datasets.annotation import facts as annotation_facts  # noqa: E402
from indexing_corpus_dataset.training_datasets.annotation.rows import member_row  # noqa: E402
from indexing_corpus_dataset.training_datasets.datasets.trqa.trqa import (  # noqa: E402
    annotation_line, docs_of, member_titles, qrels_lines,
)
from utils.io import read_jsonl, write_jsonl  # noqa: E402
from utils.paths import DATA_ROOT  # noqa: E402

SPLIT = "test"


def build_subset(subset: str, raw_dir: Path, out_dir: Path) -> None:
    files = trqa_raw_files(subset, SPLIT, raw_dir)
    for path in files.values():
        if not path.exists():
            raise SystemExit(f"trqa_test {subset}: {path} not found")
    queries = read_jsonl(files["queries"])
    ids = [str(r["id"]) for r in queries]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"trqa_test {subset}: repeated query ids in {files['queries']}")

    queries_out = queries_base(out_dir, subset).with_suffix(".jsonl")
    qrels_out = qrels_base(out_dir, subset).with_suffix(".txt")
    queries_out.parent.mkdir(parents=True, exist_ok=True)
    qrels_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(files["queries"], queries_out)
    shutil.copyfile(files["qrels"], qrels_out)
    print(f"[{subset}] {len(queries)} queries -> {queries_out}; qrels -> {qrels_out}")

    corpus = corpus_path(out_dir, trqa_corpus_name(subset))
    if not corpus.exists():
        # Annotations of an earlier build would no longer match the queries
        # and qrels just copied.
        stale = annotations_path(TRQA_TEST, out_dir, subset)
        if stale.exists():
            stale.unlink()
            print(f"[{subset}] removed {stale}: an earlier build's annotations, which may not match the "
                  "queries and qrels just copied")
        print(f"[{subset}] no annotations: the corpus {corpus} is not on disk (members are named by the page "
              "titles of their documents); build again once it is there")
        return
    infos = {str(r["qid"]): r for r in read_jsonl(files["info"])}
    qrels = qrels_lines(files["qrels"])
    titles = member_titles(CorpusLookup(corpus), list(infos.values()))
    lines = []
    for r in queries:
        qid = str(r["id"])
        row = member_row(qid, f"trqa_{subset}", str(r["text"]), str(r["answer"]), infos.get(qid, {}),
                         docs_of(qrels.get(qid, [])).get(qid, []), titles)
        lines.append(annotation_line(row))
    annotation_facts.check(lines, queries)
    out = annotations_path(TRQA_TEST, out_dir, subset)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out, lines)
    no_info = sum(1 for q in ids if q not in infos)
    no_facts = sum(1 for x in lines if not x["facts"])
    mismatched = annotation_facts.check_against_qrels(lines, qrels)
    print(f"[{subset}] {len(lines)} annotation lines -> {out} ({sum(len(x['facts']) for x in lines)} facts; "
          f"no intermediate info: {no_info}, no facts: {no_facts}, members' documents differ from the qrels: "
          f"{len(mismatched)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build trqa_test from TRQA's release as downloaded (trqa_raw).")
    parser.add_argument("--subset", choices=TRQA_SUBSETS, action="append", default=None,
                        help="Subset to build (repeatable; default: every subset).")
    parser.add_argument("--raw-dir", type=Path, default=DATA_ROOT / TRQA_RAW_FOLDER,
                        help=f"The release as downloaded (default: {DATA_ROOT / TRQA_RAW_FOLDER}).")
    parser.add_argument("--out-dir", type=Path, default=DATA_ROOT / TRQA_TEST,
                        help=f"trqa_test's folder, with its corpus (default: {DATA_ROOT / TRQA_TEST}).")
    args = parser.parse_args()
    for subset in args.subset or TRQA_SUBSETS:
        build_subset(subset, args.raw_dir, args.out_dir)


if __name__ == "__main__":
    main()


# Example usage:
# python src/indexing_corpus_dataset/trqa_test/build_trqa_test.py
# python src/indexing_corpus_dataset/trqa_test/build_trqa_test.py --raw-dir data_raw/trqa_raw --out-dir data/trqa_test
