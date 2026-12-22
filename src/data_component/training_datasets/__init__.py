"""Training datasets (infoseek_hard, frames, webshaper, openresearcher,
trqa_wiki12_val, trqa_ecommerce_val), each a
dataset of dra_inference, built in two stages
(``experiments/training/create_training_data.py``):

    --stage data_prepare --dataset D     (``prepare``, no LLM call)
        the source's questions as loaded, nothing removed, written to
        data_raw/training_datasets_raw/D (``DatasetPaths.raw_questions``, with
        the caches of the titles looked up and the web pages fetched);
        the questions that pass the dataset's checks (repeated question,
        answer, gold links and pages in the corpus; infoseek_hard: also
        the hardness cells, the tree, a named hop, the claim targets) to
        data_raw/training_datasets_raw/D/prepared.jsonl, each with its
        features; the dropped ones with their filter and reasons to
        data_raw/training_datasets_raw/D/dropped.jsonl
    --stage data_relevance --dataset D --limit N   (``build_relevance``, LLM calls)
        the gold passages (qrels), rows and split of the prepared questions,
        incremental: the next N not processed yet; the fact LLM
        (``--fact-model``) and the judge (``--judge-model``)

The training datasets share one folder, data/training_datasets, laid out
like an inference dataset: every training dataset has one row per query in
queries/D.jsonl (the question, answer, source, split and gold passages,
``data_component/annotation/rows.py``; no beliefs), its qrels in qrels/D.txt, the facts of each
query in annotations/D.jsonl (statement with its value blanked, passages and
value; TRQA: one per member, with the property and aggregation;
``data_component/annotation/facts.py``) and its silver beliefs in belief_bank/silver/{model}/D.jsonl.  The splits ``train`` and ``val``
(``pipeline/splits.py``) are views of those files, read by
``dataset_loaders``.  Every build file (the LLM memories, the dropped
questions, stats.json) stays in data_raw/training_datasets_raw/D.

Corpus (``corpus/``): corpus_wiki_web, the one corpus file of
infoseek_hard, frames, webshaper and openresearcher (DATA_ROOT/wiki_web/corpus, its index
in DATA_ROOT/wiki_web/indices; ``corpus/corpus_file.py``): corpus_wiki,
InfoSeek's wiki-25-512 (Wikipedia 2025 in chunks of 512 tokens,
downloaded once), then corpus_web, the web gold pages of webshaper and
openresearcher cut the same way (a build file of webshaper).  The TRQA datasets search
trqa_test's corpus.

Gold passages (``gold_passages/``): a gold page is found by its title;
the gold passages (chunks) of a page are found by an LLM judge, one call
per (fact, passage) pair, TRQA's property check, on the first passages
of the page (``select.chunk_window``: infoseek_hard 2, frames and
webshaper the p95 passages per gold page, openresearcher the p90).  The gold pages are given; the
facts only help locate their gold passages: a passage is gold when the
judge finds a fact in it.  A Wikipedia page where the judge finds none
gets its first passage (its lead); a web page gets none (``not_found``, or
``empty_web`` when its fetch landed on a site's home page); a question
without any gold passage is dropped.  Beliefs are not part of the build:
the belief model makes its gold beliefs when it first needs them (stage
teacher;
``uncertainty_quantification/methods/belief_model/init``).

infoseek_hard: InfoSeek-Hard questions of the hardness cells; the facts are
the claims of the research tree, each judged on chunks 1 and 2 of its page
and of the leaf page it targets (InfoSeek writes claims from the first 1024
tokens); binary qrels.

frames: FRAMES questions; one or more facts per gold page written by an
LLM (the properties the question needs; a value only as the question or
the answer states it, checked by the judge, else extracted by the judge),
judged on the first chunks of the page, as many as the p95 length of its
gold pages; binary qrels.

webshaper: WebShaper questions; one fact per triple of its formalization,
written by code, judged on the first passages (the p95 page length) of the pages an LLM maps
it to (by title; a fact without a page on every page, a page without a
fact on every fact); binary qrels.

openresearcher: OpenResearcher's Voyager1.0 and WebDancer questions; facts
of the question and the answer written by an LLM that maps each to the
gold pages likely to state it, judged on the first passages (the p90 page
length) of those pages (as webshaper: a fact without a page on every page,
a page without a fact on every fact); binary qrels.

trqa_wiki12_val, trqa_ecommerce_val: the TRQA wiki1 + wiki2 (ecommerce)
validation questions of DATA_ROOT/trqa_raw with their members from the
intermediate info (as facts in the annotations file), TRQA's qrels and the
split train / val (no LLM call; the shared code in ``datasets/trqa_val/``);
they search trqa_test's corpus.

``stats.json`` holds one section per stage (``prepare`` with the funnel of
the checks, ``corpus``, ``web``; ``relevance``, ``gold_passages``,
``annotations``, ``split``).

Layout (each layer imports only the ones above it; nothing imports
``datasets/`` but ``registry``):

    config          settings (web, split, facts, gold_passages) and
                    the paths of a dataset (raw folder, dataset files)
    registry        the datasets and their stage modules
    pipeline/       the shared steps: the source record format and
                    Hugging Face files (source), the funnel and the shared
                    checks (funnel, checks), the split (splits), stats.json
                    (stats); the stage drivers (prepare, relevance)
    corpus/         corpus_wiki (wiki, wiki_pages), corpus_web (web, the
                    fetchers in fetch/), passage texts (texts), gold page
                    entries (pages)
    gold_passages/  the fact LLM (facts), the judge (judge), the gold
                    passages of every judged dataset (select); prompts/
    datasets/       one package per registered dataset: source, prepare,
                    relevance (+ its facts, tree or formalization, fact
                    prompts); datasets/trqa_val: the shared code of the
                    TRQA datasets (their source, prepare and relevance)

The LLM client of the fact writer and the judge's shared limits are in
``data_component/llm.py``, TRQA's file readers in
``data_component/annotation/trqa_files.py`` (both read outside this package).

The TRQA gold beliefs of the belief model (made from the members of the
annotation lines: trqa_test's at inference, the TRQA datasets' in
training) are in ``uncertainty_quantification/methods/belief_model/init/trqa_gold.py``.
"""

import fcntl
import logging
from pathlib import Path
from typing import Optional

from .config import BuildConfig, DatasetPaths, load_config

__all__ = ["BuildConfig", "DatasetPaths", "build_relevance", "load_config", "prepare"]


def _lock(root: Path):
    """An exclusive lock on ``{root}/.build.lock`` (the dataset's build
    folder), held until the process exits: one stage of a dataset runs at a
    time.  Exits when another stage of the dataset holds it."""
    root.mkdir(parents=True, exist_ok=True)
    fh = open(root / ".build.lock", "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another stage of {root} is running (lock {root / '.build.lock'}); wait for it to finish")
    return fh


def prepare(cfg: BuildConfig, paths: DatasetPaths) -> None:
    """Stage data_prepare of the dataset of *paths* (``pipeline/prepare.py``)."""
    from .pipeline.prepare import prepare as run

    lock = _lock(paths.raw)  # noqa: F841 - held until exit
    print(f"[stage data_prepare] {paths.dataset}: build folder {paths.raw}")
    run(cfg, paths)


def build_relevance(cfg: BuildConfig, paths: DatasetPaths, limit: Optional[int] = None,
                    resplit: bool = False) -> None:
    """Stage data_relevance of the dataset of *paths*
    (``pipeline/relevance.py``); incremental: *limit* processes the next N
    prepared questions not processed yet (0: none, the dataset files are
    rewritten; None: all of them).  *resplit* (``--val-percent``): move
    queries between the splits when *cfg*'s shares are not the recorded
    ones (``pipeline/splits.py``); else other shares are refused."""
    from .pipeline.relevance import build_relevance as run

    # LiteLLM and its HTTP client log every call of the writer and the judge at INFO.
    for name in ("LiteLLM", "httpx"):
        logging.getLogger(name).setLevel(logging.WARNING)
    lock = _lock(paths.raw)  # noqa: F841 - held until exit
    print(f"[stage data_relevance] {paths.dataset}: build folder {paths.raw}, dataset {paths.queries}, {paths.qrels}")
    run(cfg, paths, limit, resplit)
