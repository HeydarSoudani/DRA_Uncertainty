"""Canonical on-disk dataset layout — the single source of truth for where
dataset files live and how their paths, split ids, and corpus names are built.

Both the readers (``dataset_loaders.py``) and the writers/downloaders
(``download_datasets.py``) import this module, as do external consumers (the
inference CLI, the index builder, and its test).  Centralising the layout here
means the split-id rule and the corpus-naming rule each have exactly one
definition (the data root has its own, in ``utils.paths``).

Canonical layout::

    {data_path}/queries/queries_{split}.jsonl   (or .tsv)
    {data_path}/qrels/qrels_{split}.txt         (or .tsv)
    {data_path}/nuggets/nuggets_{split}.jsonl   (report-generation datasets only)
    {data_path}/corpus/{name}.jsonl

The training datasets (``BUILT_DATASETS``) share one ``data_path``,
``TRAINING_DATASETS_ROOT``, with one file per dataset holding every split
(``queries/{dataset}.jsonl``, ``qrels/{dataset}.txt``; the loaders take
the dataset name).  infoseek_hard, frames and webshaper search one corpus,
``DATA_ROOT/wiki_web/corpus/corpus_wiki_web.jsonl`` (``WIKI_WEB_DATASETS``).

TRQA: ``DATA_ROOT/trqa_raw`` holds the release as downloaded (test and
validation files, ``queries_{subset}_{test|validation}.jsonl`` with their
``_intermediate_info.jsonl``; ``trqa_raw_files``), the input of the TRQA
builds only.  ``trqa_test`` (built by ``trqa_test/build_trqa_test.py``) is the
test set, laid out as above with the subset as the split, plus
``annotations/annotations_{subset}.jsonl`` (``annotations_path``) and the
corpus and indices; ``trqa_wiki12_val`` and ``trqa_ecommerce_val`` are
training datasets built from the validation files, searching
``trqa_test``'s corpus.  The gold entities of the Wikipedia-based ones
(``ENTITY_ALIAS_SPLITS``) have aliases, in one file of trqa_test's
(``entity_aliases_path``, built from ``trqa_raw`` by
``trqa_test/build_entity_aliases.py``).

musique and bamboogle (FlashRAG's release, ``WIKI18_DATASETS``): MuSiQue's
dev set and Bamboogle's test set, both as split ``test``, laid out as
above; they search one corpus, FlashRAG's wiki18_100w (Wikipedia of
December 2018 in passages of 100 words),
``DATA_ROOT/wiki18/corpus/wiki18_100w.jsonl``.  musique has qrels (the
supporting paragraphs of its hops mapped onto the corpus,
``flashrag/build_musique.py``, which writes its queries file: the
release's queries with at most one hop without a gold passage) and
``annotations/annotations_test.jsonl`` (one fact per hop); bamboogle has
neither (every query of it is run, ``DatasetSpec.qrels_required``).
``DATA_ROOT/flashrag_raw`` holds the release's query files as downloaded
(``flashrag_raw_file``).

Record schemas:
    queries : {"id": str, "text": str, "answer"?: str, "answer_aliases"?: [str]}
              (NeuCLIR/RAGTIME add topic fields, e.g. "request", "title",
              "limit"; ``answer_aliases``: the other accepted answers of a
              query with several, MuSiQue)
    qrels   : TREC -> "qid 0 docid rel"
    nuggets : {"id": str, "nuggets": [{"id", "question", "answers": [str],
                                       "importance": str | None, "support_docs": [str],
                                       "aggregator"?: "AND" | "OR",
                                       "answer_docs"?: {answer: [str]}}]}
              (``aggregator`` and ``answer_docs``, the supporting documents of
              each answer, where the source gives them: NeuCLIR)
    corpus  : {"id": str, "contents": str}   (the title, if any, is the first
              line of ``contents``; every id a string, also the chunk
              numbers of InfoSeek's wiki-25-512 in corpus_wiki_web)

Per-dataset defaults (split, query key, relevance threshold, task type, encoder
lengths) live in :data:`DATASET_SPECS`, read by the inference CLI, the index
builder and its test.

Deliberately import-light (the standard library and ``utils.paths``, which
holds the data and output roots) so any module can import it without pulling
heavy dependencies.
"""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from utils.paths import BELIEF_ROOT, DATA_ROOT, TRAINING_DATASETS_ROOT

# ===========================================================================
# Per-dataset defaults
# ===========================================================================

@dataclass(frozen=True)
class DatasetSpec:
    """Defaults for one dataset, applied wherever the run leaves a value null.

    Attributes:
        dataset_year:        Year of the release (NeuCLIR, RAGTIME).  None =
                             not used.
        subset:              Subset / collection.  None = not used.
        query_key:           Queries-file field used as the query text.
        min_relevance_score: Lowest qrel grade counted as relevant by the
                             binary metrics (Recall@N, new_item_precision,
                             recall_so_far), the gold of the trajectory.
                             Queries with no qrel at this grade are not run.
        task:                ``"qa"`` (short answer) or ``"report"`` (a report
                             request).  Report tasks get report prompts and no
                             intermediate answers.
        query_shape:         Shape of the dataset's queries, for the belief
                             extraction: ``"multi_clue"`` (a list of clues
                             on one entity, the target: one belief per
                             clue, then the target, then the asked answer
                             when it is not the target), ``"multi_hop"`` (one entity
                             reached through a chain of other entities: one
                             belief per hop), ``"multi_member"`` (a value over every
                             member of a set) or ``"multi_aspect"`` (a report
                             on several aspects of a topic).
        max_beliefs:         Cap on the number of beliefs the belief
                             extractor lists per query, or None (uncapped).
                             Gold beliefs are never capped: a dataset
                             whose extracted beliefs are its gold
                             (``gold_beliefs == "question"``) has None; for
                             the others it caps the silver extraction (the
                             members of a TRQA set, the hops of a
                             multi-hop question).
        gold_beliefs:        Where the dataset's gold beliefs come from:
                             ``"question"`` (the beliefs the extractor
                             takes from the question are the gold: every
                             clue of a BrowseComp-Plus question, every
                             requirement of a report request; they are
                             banked as gold) or ``"annotation"`` (from the
                             dataset's annotation, made on demand into its
                             gold bank: the members of the annotation lines
                             of trqa_test and the TRQA training datasets,
                             ``uncertainty_quantification/methods/belief_model/init/trqa_gold.py``;
                             the facts of infoseek_hard, frames,
                             webshaper and musique, ``init/fact_gold.py``)
                             or None (no gold beliefs: every query gets
                             silver ones; bamboogle).  A query of
                             an annotation dataset without gold beliefs
                             gets silver ones, extracted
                             from the question by an LLM.
        belief_choice:       ``belief_source`` picks between the gold and
                             the silver beliefs of every query (TRQA and
                             the training datasets);
                             else it has no effect: the dataset's
                             queries use their gold, a query without it
                             silver.
        answer_eval:         Answer-correctness evaluator: ``"numeric_match"``,
                             ``"llm_judge"``, or None (retrieval-only evaluation).
        doc_max_length:      Max tokens per passage at index build, for
                             long-context encoders.
        query_max_length:    Max tokens per query at retrieval, for long-context
                             encoders.
        report_eval:         Report evaluator: ``"argue"`` (Auto-ARGUE against
                             the dataset's nuggets, ``evaluation.generation.argue``)
                             or None (reports are not graded).
        qrels_required:      Only the queries with a relevant document are
                             run (the default).  False: every query is run
                             (bamboogle: no qrels at all); what is scored
                             against the qrels has no rows.
    """
    dataset_year: str | None
    subset: str | None
    query_key: str
    min_relevance_score: int
    task: str
    query_shape: str
    max_beliefs: int | None
    gold_beliefs: str | None
    belief_choice: bool
    answer_eval: str | None
    doc_max_length: int
    query_max_length: int
    report_eval: str | None = None
    qrels_required: bool = True


DATASET_SPECS = {
    # TRQA's test set; the subset (wiki1|wiki2|ecommerce) is the split.
    # TRQA passages are short; answers are numeric.  Up to 52 silver
    # beliefs: one per member and the aggregate, as the gold
    # (data_component/annotation/rows.py).
    "trqa_test": DatasetSpec(
        dataset_year=None, subset="wiki2", query_key="text", min_relevance_score=1,
        task="qa", query_shape="multi_member", max_beliefs=52, gold_beliefs="annotation", belief_choice=True, answer_eval="numeric_match", doc_max_length=512, query_max_length=512,
    ),
    # Long web pages and long multi-clue questions; grades: gold=2, evidence=1.
    # Both are evidence (the owners' qrel_evidence) for the binary metrics.
    "browsecomp_plus": DatasetSpec(
        dataset_year=None, subset="test", query_key="text", min_relevance_score=1,
        task="qa", query_shape="multi_clue", max_beliefs=None, gold_beliefs="question", belief_choice=False, answer_eval="llm_judge", doc_max_length=4096, query_max_length=8196,
    ),
    # Grades 0/1/3 (very valuable 3, somewhat valuable 1).  The trajectory
    # gold and the end-of-run Recall@N are >=3 (the belief state tracks the
    # very valuable docs).
    # Only the 59 report-generation topics carry ``request``; 49 have a
    # grade-3 doc.
    # News docs: median ~350-420 tokens, 1024 covers ~90% whole.
    "neuclir": DatasetSpec(
        dataset_year="2024", subset="news", query_key="request", min_relevance_score=3,
        task="report", query_shape="multi_aspect", max_beliefs=None, gold_beliefs="question", belief_choice=False, answer_eval=None, doc_max_length=1024, query_max_length=512,
        report_eval="argue",
    ),
    # The NIST qrels keep the raw grades: 3 very valuable, 2 valuable, 1 topical,
    # 0 irrelevant.  The trajectory gold and the
    # end-of-run Recall@N are >=3, as for NeuCLIR (24 of the 30 judged
    # requests have a grade-3 doc).  ``text`` is
    # the report request (background + problem statement).
    "ragtime": DatasetSpec(
        dataset_year="2025", subset=None, query_key="text", min_relevance_score=3,
        task="report", query_shape="multi_aspect", max_beliefs=None, gold_beliefs="question", belief_choice=False, answer_eval=None, doc_max_length=1024, query_max_length=512,
        report_eval="argue",
    ),
    # Training datasets built by this project (experiments/training/create_training_data.py
    # --stage data_prepare, then data_relevance), under TRAINING_DATASETS_ROOT; ``subset`` is the
    # split (TRAINING_SPLITS).
    # infoseek_hard: InfoSeek-Hard questions over corpus_wiki_web
    # (``WIKI_WEB_DATASETS``: the original release's wiki-25-512, Wikipedia
    # 2025 in chunks of 512 tokens, plus WebShaper's web gold pages); binary
    # qrels: per gold page the chunks its claims are stated in (InfoSeek
    # writes them from the first 1024 tokens of a page: an LLM judges each
    # claim on chunks 1 and 2; chunk 1 for a page without a judged one).
    # Multi-hop (a chain of entities); gold beliefs from its facts, silver
    # from the question (``belief_choice``).
    "infoseek_hard": DatasetSpec(
        dataset_year=None, subset="train", query_key="text", min_relevance_score=1,
        task="qa", query_shape="multi_hop", max_beliefs=8, gold_beliefs="annotation", belief_choice=True, answer_eval="llm_judge", doc_max_length=512, query_max_length=8192,
    ),
    # trqa_wiki12_val: the TRQA wiki1 + wiki2 validation queries, qrels and
    # intermediate info merged; trqa_ecommerce_val: the ecommerce ones.
    # trqa_test's settings, corpus and indices (``_CORPUS_OF``).
    "trqa_wiki12_val": DatasetSpec(
        dataset_year=None, subset="train", query_key="text", min_relevance_score=1,
        task="qa", query_shape="multi_member", max_beliefs=52, gold_beliefs="annotation", belief_choice=True, answer_eval="numeric_match", doc_max_length=512, query_max_length=512,
    ),
    "trqa_ecommerce_val": DatasetSpec(
        dataset_year=None, subset="train", query_key="text", min_relevance_score=1,
        task="qa", query_shape="multi_member", max_beliefs=52, gold_beliefs="annotation", belief_choice=True, answer_eval="numeric_match", doc_max_length=512, query_max_length=512,
    ),
    # frames and webshaper: FRAMES and WebShaper questions over
    # corpus_wiki_web, as infoseek_hard.  Binary
    # qrels from an LLM judge of each (fact, passage) pair on a page's first
    # passages (window: p95 of passages per gold page, WINDOW_QUANTILE): a passage is relevant when it states a fact of
    # the question; a gold page without a judged relevant passage gets its
    # first passage, except a web page whose every pair is unrelated
    # (``empty_web``, no gold passage).
    # frames is multi-hop, webshaper multi-clue; both, as infoseek_hard,
    # take gold beliefs from their facts and silver from the question.
    "frames": DatasetSpec(
        dataset_year=None, subset="train", query_key="text", min_relevance_score=1,
        task="qa", query_shape="multi_hop", max_beliefs=8, gold_beliefs="annotation", belief_choice=True, answer_eval="llm_judge", doc_max_length=512, query_max_length=8192,
    ),
    "webshaper": DatasetSpec(
        dataset_year=None, subset="train", query_key="text", min_relevance_score=1,
        task="qa", query_shape="multi_clue", max_beliefs=None, gold_beliefs="annotation", belief_choice=True, answer_eval="llm_judge", doc_max_length=512, query_max_length=8192,
    ),    # openresearcher: OpenResearcher's Voyager1.0 and WebDancer questions
    # over corpus_wiki_web, as webshaper; gold pages the Serper and scraped
    # pages of the release.
    "openresearcher": DatasetSpec(
        dataset_year=None, subset="train", query_key="text", min_relevance_score=1,
        task="qa", query_shape="multi_clue", max_beliefs=None, gold_beliefs="annotation", belief_choice=True, answer_eval="llm_judge", doc_max_length=512, query_max_length=8192,
    ),
    # musique and bamboogle: FlashRAG's MuSiQue dev set (2 to 4 hops) and
    # Bamboogle test set (2 hops), both split ``test``, over FlashRAG's
    # wiki18_100w (``WIKI18_DATASETS``; passages of 100 words).
    # musique: binary qrels, the supporting paragraph of each hop mapped
    # onto the corpus (``flashrag/build_musique.py``; a query with more
    # than one hop without a gold passage is left out); gold beliefs from
    # its facts (one per hop, the release's question decomposition), silver
    # from the question, as frames.
    "musique": DatasetSpec(
        dataset_year=None, subset="test", query_key="text", min_relevance_score=1,
        task="qa", query_shape="multi_hop", max_beliefs=8, gold_beliefs="annotation", belief_choice=True, answer_eval="llm_judge", doc_max_length=512, query_max_length=512,
    ),
    # bamboogle: questions and answers only: no qrels (the retrieval is
    # not scored; every query is run, ``qrels_required`` False) and no
    # annotation (silver beliefs only).
    "bamboogle": DatasetSpec(
        dataset_year=None, subset="test", query_key="text", min_relevance_score=1,
        task="qa", query_shape="multi_hop", max_beliefs=8, gold_beliefs=None, belief_choice=False, answer_eval="llm_judge", doc_max_length=512, query_max_length=512,
        qrels_required=False,
    ),
}

# The training datasets, built by this project and kept under
# ``TRAINING_DATASETS_ROOT``.  The others live under ``DATA_ROOT``: the
# downloaded ones, and trqa_test (built from the download, ``trqa_raw``)
# with corpus_wiki_web (``DATA_ROOT/wiki_web``, the corpus of the training
# datasets but the TRQA ones).
BUILT_DATASETS = frozenset({"infoseek_hard", "trqa_wiki12_val", "trqa_ecommerce_val", "frames", "webshaper",
                            "openresearcher"})

# Splits of a training dataset: ``all`` holds every query of the dataset as
# built, one row per query with its ``split`` (data_component/annotation/rows.py);
# ``train`` and ``val`` are views of it, the rows with that split and their
# qrels (``is_split_view``; training_datasets/pipeline/splits.py): ``train``
# is what every training pipeline trains on, ``val`` their shared hold-out.
ALL_SPLIT = "all"
TRAINING_SPLITS = ("train", "val")

# Built datasets that search another dataset's corpus and indices:
# (that dataset, the subset naming its corpus file).
_CORPUS_OF = {"trqa_wiki12_val": ("trqa_test", "wiki2"), "trqa_ecommerce_val": ("trqa_test", "ecommerce")}

# TRQA: the test set (``trqa_test``), its subsets, and the folder of the
# release as downloaded (``trqa_raw_files``).
TRQA_TEST = "trqa_test"
TRQA_SUBSETS = ("wiki1", "wiki2", "ecommerce")
#: TRQA's Wikipedia subsets (their members are Wikipedia pages).
TRQA_WIKI_SUBSETS = ("wiki1", "wiki2")
TRQA_RAW_FOLDER = "trqa_raw"

# The datasets searching corpus_wiki_web, kept with its indices under
# ``DATA_ROOT/{WIKI_WEB_FOLDER}``: InfoSeek's wiki-25-512 (downloaded) then
# WebShaper's web gold pages (built by webshaper's data_prepare), every id
# a string (``training_datasets/corpus/corpus_file.py``).
WIKI_WEB_DATASETS = frozenset({"infoseek_hard", "frames", "webshaper", "openresearcher"})
WIKI_WEB_FOLDER, WIKI_WEB_CORPUS = "wiki_web", "corpus_wiki_web"

# The datasets searching FlashRAG's wiki18_100w, kept with its indices
# under ``DATA_ROOT/{WIKI18_FOLDER}``; their one split, and the folder of
# the release's query files as downloaded (``flashrag_raw_file``).
# ``FLASHRAG_FILES``: the release's file of each dataset, the split used as
# ``test`` (its path in FlashRAG's repository and under the raw folder).
FLASHRAG_FILES = {"musique": "musique/dev.jsonl", "bamboogle": "bamboogle/test.jsonl"}
WIKI18_DATASETS = frozenset(FLASHRAG_FILES)
WIKI18_FOLDER, WIKI18_CORPUS = "wiki18", "wiki18_100w"
WIKI18_SPLIT = "test"
FLASHRAG_RAW_FOLDER = "flashrag_raw"

# Every dataset of the inference CLI and the index builder; its corpus and
# indices are under ``corpus_root``.
DATASETS = tuple(DATASET_SPECS)


def build_dataset_dir_name(dataset: str, split: str, query_key: str, retriever: str) -> str:
    """Name of the per-dataset output directory: ``{dataset}_{split}[_{query_key}]_{retriever}``.

    The query key is part of the name only when it is not the dataset's
    default (layout.DATASET_SPECS), e.g. ``neuclir_2024_news_qwen3_emb_4b`` for
    the default ``request`` and ``neuclir_2024_news_topic_title_qwen3_emb_4b``.
    """
    qk_part = f"_{query_key}" if query_key != DATASET_SPECS[dataset].query_key else ""
    return f"{dataset}_{split}{qk_part}_{retriever}"


# BERT-style and SPLADE encoders are capped at 512 positions; the long-context
# encoders (Qwen3-Embedding, AgentIR) take the per-dataset lengths above.
SHORT_ENCODER_MAX_LENGTH = 512


def _long_context_encoder(retriever: str) -> bool:
    return retriever.startswith("qwen3_emb") or retriever == "agentir_4b"


def apply_dataset_defaults(args, fields: tuple[str, ...]) -> None:
    """Fill each of ``fields`` left None on ``args`` from ``args.dataset``'s spec."""
    spec = DATASET_SPECS[args.dataset]
    for field in fields:
        if getattr(args, field, None) is None:
            value = getattr(spec, field)
            setattr(args, field, value)
            if value is not None:
                print(f"Auto-selected {field}: {value}")


def doc_max_length(dataset: str, retriever: str) -> int:
    """Max tokens per passage at index build for this dataset + retriever."""
    if _long_context_encoder(retriever):
        return DATASET_SPECS[dataset].doc_max_length
    return SHORT_ENCODER_MAX_LENGTH


def query_max_length(dataset: str, retriever: str) -> int:
    """Max tokens per query at retrieval for this dataset + retriever."""
    if _long_context_encoder(retriever):
        return DATASET_SPECS[dataset].query_max_length
    return SHORT_ENCODER_MAX_LENGTH

# Per-subset NeuCLIR English-MT corpus file stems (no ``.jsonl`` suffix).
_NEUCLIR_CORPUS_NAMES = {
    "news":      "corpus_en_news",
    "technical": "corpus_en_technical",
}

# RAGTIME1 English corpus file stem: native English docs + Arabic/Russian/
# Chinese docs machine-translated to English.
RAGTIME_CORPUS_NAME = "corpus_en"

# Per-subset TRQA corpus file stems (no ``.jsonl`` suffix).  wiki1 and wiki2
# share the single Wikipedia corpus; ecommerce has its own.  The partial
# Wikipedia corpus is selected via the ``partial`` flag of ``trqa_corpus_name``.
_TRQA_CORPUS_NAMES = {
    "wiki1":     "wiki",
    "wiki2":     "wiki",
    "ecommerce": "ecommerce",
}


# ===========================================================================
# Path builders (suffix-less bases + concrete corpus path)
# ===========================================================================

def dataset_root(dataset: str) -> Path:
    """Root folder of a dataset: ``TRAINING_DATASETS_ROOT`` (shared) for
    the built datasets, ``DATA_ROOT/{dataset}`` for the downloaded ones."""
    return TRAINING_DATASETS_ROOT if dataset in BUILT_DATASETS else DATA_ROOT / dataset


def corpus_root(dataset: str) -> Path:
    """Folder of a dataset's corpus and indices: ``DATA_ROOT/wiki_web``
    for the datasets of corpus_wiki_web (``WIKI_WEB_DATASETS``),
    ``DATA_ROOT/wiki18`` for those of wiki18_100w (``WIKI18_DATASETS``), else its
    ``dataset_root`` (a dataset searching another's corpus: that one's)."""
    dataset = _CORPUS_OF.get(dataset, (dataset, None))[0]
    if dataset in WIKI_WEB_DATASETS:
        return DATA_ROOT / WIKI_WEB_FOLDER
    if dataset in WIKI18_DATASETS:
        return DATA_ROOT / WIKI18_FOLDER
    return dataset_root(dataset)


def valid_subsets(dataset: str | None) -> tuple[str, ...] | None:
    """The subsets (splits) of *dataset* where they are fixed: a training
    dataset's ``TRAINING_SPLITS`` and ``ALL_SPLIT``, trqa_test's
    ``TRQA_SUBSETS``, musique's and bamboogle's ``test``; None for the
    others."""
    if dataset in BUILT_DATASETS:
        return TRAINING_SPLITS + (ALL_SPLIT,)
    if dataset == TRQA_TEST:
        return TRQA_SUBSETS
    if dataset in WIKI18_DATASETS:
        return (WIKI18_SPLIT,)
    return None


def check_subset(dataset: str | None, subset: str | None) -> None:
    """Raise ValueError when *subset* is not a subset of *dataset*
    (``valid_subsets``)."""
    valid = valid_subsets(dataset)
    if valid is not None and subset not in valid:
        raise ValueError(f"{dataset} has no subset {subset!r}; valid subsets: {', '.join(valid)}")


def queries_base(data_path: Path | str, split: str, dataset: str | None = None) -> Path:
    """Return the suffix-less queries path, e.g. ``.../queries/queries_test``;
    for a training *dataset* (``BUILT_DATASETS``) its one file of every
    split, ``.../queries/{dataset}``.  A *split* that is no subset of
    *dataset* raises ValueError (``check_subset``)."""
    check_subset(dataset, split)
    return Path(data_path) / "queries" / (dataset if dataset in BUILT_DATASETS else f"queries_{split}")


def qrels_base(data_path: Path | str, split: str, dataset: str | None = None) -> Path:
    """Return the suffix-less qrels path, e.g. ``.../qrels/qrels_test``;
    for a training *dataset* ``.../qrels/{dataset}`` (``queries_base``)."""
    check_subset(dataset, split)
    return Path(data_path) / "qrels" / (dataset if dataset in BUILT_DATASETS else f"qrels_{split}")


def annotations_path(dataset: str, data_path: Path | str | None = None, split: str | None = None) -> Path:
    """The fact annotations of *dataset*, one line per query of its queries
    file (``data_component/annotation/facts.py``; *data_path* None:
    ``dataset_root``): a training dataset's
    ``{data_path}/annotations/{dataset}.jsonl``, trqa_test's and musique's
    ``{data_path}/annotations/annotations_{split}.jsonl``."""
    root = Path(data_path if data_path is not None else dataset_root(dataset)) / "annotations"
    if dataset in BUILT_DATASETS:
        return root / f"{dataset}.jsonl"
    if dataset in DATASET_SPECS and DATASET_SPECS[dataset].gold_beliefs == ANNOTATION_GOLD:
        if not split:
            raise ValueError(f"the annotations of {dataset} are per split (subset)")
        return root / f"annotations_{split}.jsonl"
    raise ValueError(f"fact annotations exist for the datasets with annotated gold beliefs only, not {dataset!r}")


#: The multi-member datasets whose gold entities are Wikipedia pages, with
#: their splits of TRQA's wiki subsets (None: every split): their entities
#: have aliases, in one file shared by both (``entity_aliases_path``).  The
#: ecommerce ones are synthetic, with no aliases.
ENTITY_ALIAS_SPLITS = {"trqa_test": TRQA_WIKI_SUBSETS, "trqa_wiki12_val": None}
#: The release splits whose members the alias file covers
#: (``trqa_test/build_entity_aliases.py``).
TRQA_RAW_SPLITS = ("test", "validation")
ENTITY_ALIASES_FILE = "entity_aliases.json"


def entity_aliases_path(dataset: str, data_path: Path | str | None = None) -> Path:
    """The aliases of the gold entities of the TRQA Wikipedia datasets
    (``ENTITY_ALIAS_SPLITS``), one file for all: trqa_test's
    ``annotations/entity_aliases.json`` (*data_path*: trqa_test's folder,
    None: its ``dataset_root``; trqa_wiki12_val, which searches trqa_test's
    corpus, reads trqa_test's file whatever its own *data_path*).  One
    object, Wikipedia page title -> ``{"wikidata", "aliases"}``
    (``trqa_test/build_entity_aliases.py``)."""
    if dataset not in ENTITY_ALIAS_SPLITS:
        raise ValueError(f"entity aliases exist for {sorted(ENTITY_ALIAS_SPLITS)} only, not {dataset!r}")
    root = data_path if dataset == TRQA_TEST and data_path is not None else dataset_root(TRQA_TEST)
    return Path(root) / "annotations" / ENTITY_ALIASES_FILE


def trqa_page_titles_path(root: Path | str | None = None) -> Path:
    """TRQA's page titles (page id -> Wikipedia title, HTML-escaped), under
    ``DATA_ROOT/trqa_raw`` (*root* None): ``qrels/page_titles.json``; a
    passage id is ``{page id}-{chunk}``."""
    root = Path(root) if root is not None else DATA_ROOT / TRQA_RAW_FOLDER
    return root / "qrels" / "page_titles.json"


def trqa_raw_files(subset: str, split: str, root: Path | str | None = None) -> dict[str, Path]:
    """The files of TRQA *subset* (wiki1|wiki2|ecommerce), *split*
    (test|validation) as downloaded, under ``DATA_ROOT/trqa_raw`` (*root*
    None): ``queries`` (``{"id", "text", "answer"}``), ``info`` (the
    intermediate info, ``{"qid", "entity_values", "property",
    "aggregation", "answer"}``) and ``qrels``."""
    root = Path(root) if root is not None else DATA_ROOT / TRQA_RAW_FOLDER
    name = f"{subset}_{split}"
    return {"queries": root / "queries" / f"queries_{name}.jsonl",
            "info": root / "queries" / f"queries_{name}_intermediate_info.jsonl",
            "qrels": root / "qrels" / f"qrels_{name}.txt"}


def flashrag_raw_file(dataset: str, root: Path | str | None = None) -> Path:
    """The query file of *dataset* (``WIKI18_DATASETS``) as FlashRAG
    releases it (``{"id", "question", "golden_answers", "metadata"?}``;
    musique's metadata holds its question decomposition), under
    ``DATA_ROOT/flashrag_raw`` (*root* None): its ``FLASHRAG_FILES`` path."""
    if dataset not in WIKI18_DATASETS:
        raise ValueError(f"FlashRAG's release is kept for {sorted(WIKI18_DATASETS)} only, not {dataset!r}")
    root = Path(root) if root is not None else DATA_ROOT / FLASHRAG_RAW_FOLDER
    return root / FLASHRAG_FILES[dataset]


def nuggets_base(data_path: Path | str, split: str) -> Path:
    """Return the suffix-less nuggets path, e.g. ``.../nuggets/nuggets_2025``."""
    return Path(data_path) / "nuggets" / f"nuggets_{split}"


# The two kinds of beliefs (``belief_source`` of dra_inference and of
# belief model training): gold (from the question or the dataset's
# annotation, ``DatasetSpec.gold_beliefs``) and silver (extracted from
# the question by an LLM where the question does not state its structure:
# the members of a TRQA set).
GOLD_BELIEFS, SILVER_BELIEFS = "gold", "silver"
BELIEF_SOURCES = (GOLD_BELIEFS, SILVER_BELIEFS)
# Where the gold beliefs come from (``DatasetSpec.gold_beliefs``).
QUESTION_GOLD, ANNOTATION_GOLD = "question", "annotation"


def extraction_kind(dataset: str) -> str:
    """The kind of the beliefs the extractor (the run's ``belief_model``) lists for
    *dataset*: gold where the gold beliefs are the question's own
    (``QUESTION_GOLD``), else silver (also a dataset without gold beliefs)."""
    return GOLD_BELIEFS if DATASET_SPECS[dataset].gold_beliefs == QUESTION_GOLD else SILVER_BELIEFS


def belief_bank_model_dir(model: str) -> str:
    """The folder of the belief model *model* (its bank id,
    ``init.factory.bank_model_id``, e.g. ``qwen3.8_27b``) in a belief
    bank: the id itself when it is a plain name, else the id with every
    character other than a letter, digit, ``.``, ``_``, ``-``, ``+`` or
    ``@`` replaced by ``_`` (at most 100 of them) and a hash of the whole
    id, so two ids never share a folder (a trained model's
    ``{model}@{checkpoint path}``)."""
    if not model:
        raise ValueError("a belief bank needs the belief model's id")
    name = re.sub(r"[^A-Za-z0-9._+@-]+", "_", model).strip("_.")
    if name == model:
        return name
    return f"{name[:100]}_{hashlib.sha1(model.encode('utf-8')).hexdigest()[:10]}"


def belief_bank_path(dataset: str, split: str, model: str, kind: str | None = None) -> Path:
    """Return the bank of the beliefs belief model *model* (its bank id,
    ``init.factory.bank_model_id``) makes for a split, of *kind*
    (``extraction_kind`` by default): one folder per kind and belief model
    (``belief_bank_model_dir``), e.g.
    ``BELIEF_ROOT/ragtime/belief_bank/gold/qwen3.8_27b/beliefs_2025.jsonl`` or
    ``BELIEF_ROOT/trqa_test/belief_bank/silver/qwen3.5_4b/beliefs_wiki2.jsonl``.
    A training dataset has one bank per belief model for all its splits,
    in the folder of the training datasets, e.g.
    ``BELIEF_ROOT/training_datasets/belief_bank/gold/qwen3.8_27b/infoseek_hard.jsonl``.
    The belief model reads and adds to them (``uncertainty_quantification.methods.belief_model.init.factory``)."""
    kind = kind or extraction_kind(dataset)
    if kind not in BELIEF_SOURCES:
        raise ValueError(f"unknown belief kind {kind!r}; expected one of {BELIEF_SOURCES}")
    folder = belief_bank_model_dir(model)
    if dataset in BUILT_DATASETS:
        return BELIEF_ROOT / TRAINING_DATASETS_ROOT.name / "belief_bank" / kind / folder / f"{dataset}.jsonl"
    return BELIEF_ROOT / dataset / "belief_bank" / kind / folder / f"beliefs_{split}.jsonl"


def is_split_view(dataset: str | None, split: str) -> bool:
    """Whether *split* of *dataset* is a view of a training dataset's
    split ``all`` (``train`` or ``val`` of a dataset of
    ``BUILT_DATASETS``): its queries are the rows of the dataset's
    queries file with that ``split``, its qrels theirs."""
    return split in TRAINING_SPLITS and dataset in BUILT_DATASETS


def gold_beliefs_path(dataset: str) -> Path:
    """Return the rows of a training dataset: its queries file, one row
    per query (every split), e.g.
    ``TRAINING_DATASETS_ROOT/queries/trqa_wiki12_val.jsonl``
    (``data_component/annotation/rows.py``); the gold beliefs of a
    dataset with ``gold_beliefs == "annotation"`` are made from the rows
    with their facts (``annotations_path``; those of a
    ``"question"`` one are the extractor's, ``belief_bank_path``).  trqa_test's
    gold beliefs are made the same way from its queries and annotations files
    (``uncertainty_quantification/methods/belief_model/init/trqa_gold.py``)."""
    if dataset not in BUILT_DATASETS:
        raise ValueError(f"gold belief files exist for the training datasets only ({sorted(BUILT_DATASETS)}), "
                         f"not {dataset!r}")
    return queries_base(dataset_root(dataset), ALL_SPLIT, dataset).with_suffix(".jsonl")


def effective_belief_source(requested: str, dataset: str) -> str:
    """The belief source a run of *dataset* uses: the *requested* one on
    a dataset with a choice (``DatasetSpec.belief_choice``), else
    gold (each query's gold beliefs, silver for a query without them);
    silver on a dataset without gold beliefs (``gold_beliefs`` None)."""
    if requested not in BELIEF_SOURCES:
        raise ValueError(f"unknown belief source {requested!r}; expected one of {BELIEF_SOURCES}")
    spec = DATASET_SPECS[dataset]
    if spec.gold_beliefs is None:
        return SILVER_BELIEFS
    return requested if spec.belief_choice else GOLD_BELIEFS


def corpus_path(data_path: Path | str, name: str = "corpus") -> Path:
    """Return the corpus file path, e.g. ``.../corpus/corpus.jsonl``."""
    return Path(data_path) / "corpus" / f"{name}.jsonl"


def _resolve_split_file(base: Path, suffixes: tuple[str, ...]) -> Path | None:
    """Return the first existing ``base + suffix`` file, or None."""
    for suffix in suffixes:
        candidate = base.with_suffix(suffix)
        if candidate.exists():
            return candidate
    return None


# ===========================================================================
# Naming conventions: corpus file stem, split id, data-path resolution
# ===========================================================================

def corpus_name(subset: str) -> str:
    """NeuCLIR corpus file stem for a subset, e.g. ``news`` -> ``corpus_en_news``.

    Falls back to ``corpus_en_{subset}`` for subsets not in the explicit map.
    """
    return _NEUCLIR_CORPUS_NAMES.get(subset, f"corpus_en_{subset}")


def trqa_corpus_name(subset: str, partial: bool = True) -> str:
    """TRQA corpus file stem for a subset (no ``.jsonl`` suffix).

    ``wiki1``/``wiki2`` -> ``wiki_partial`` (the canonical default; ``wiki``
    only when ``partial=False``), ``ecommerce`` -> ``ecommerce``.  Unknown
    subsets fall back to themselves.
    """
    name = _TRQA_CORPUS_NAMES.get(subset, subset)
    if partial and name == "wiki":
        return "wiki_partial"
    return name


def resolve_split_id(
    dataset: str,
    dataset_year: str | None = None,
    subset: str | None = None,
) -> str:
    """Build the on-disk split identifier from (dataset, year, subset).

    Mirrors the conventions used across the pipeline:
      neuclir         -> "{year}_{subset}"  (falls back to subset/year)
      trqa_test       -> subset or "wiki2"
      ragtime         -> "{year}"           (single task; subset unused)
      browsecomp_plus -> subset or "test"
      musique, bamboogle -> "test"
      training datasets -> subset or the dataset's default split (TRAINING_SPLITS, ALL_SPLIT)
      other           -> subset or "set1"

    A trqa_test, musique, bamboogle or training dataset subset outside
    ``valid_subsets`` raises ValueError.
    """
    if dataset == "neuclir":
        if dataset_year and subset:
            return f"{dataset_year}_{subset}"
        return subset or dataset_year or "2024_news"
    if dataset == TRQA_TEST or dataset in BUILT_DATASETS or dataset in WIKI18_DATASETS:
        split = subset or DATASET_SPECS[dataset].subset
        check_subset(dataset, split)
        return split
    if dataset == "ragtime":
        return dataset_year or "2025"
    if dataset == "browsecomp_plus":
        return subset or "test"
    return subset or "set1"


# ===========================================================================
# Index-build path derivation (corpus + index dir from dataset/subset)
# ===========================================================================

def default_corpus_path(
    dataset: str, subset: str | None = None, *, partial: bool = True
) -> Path:
    """Canonical full-corpus JSONL path for a dataset/subset (:func:`dataset_root`).

    The corpus file stem encodes the subset (NeuCLIR ``corpus_en_news``, TRQA
    ``wiki_partial``/``ecommerce``), so an index built from this path is already
    named per dataset/subset by ``Index_Builder``.  Used by both the production
    index builder and its test to avoid passing ``--corpus-path`` by hand.
    """
    if dataset == "neuclir":
        return DATA_ROOT / "neuclir" / "corpus" / f"{corpus_name(subset)}.jsonl"
    if dataset in _CORPUS_OF:
        return default_corpus_path(*_CORPUS_OF[dataset], partial=partial)
    if dataset in WIKI_WEB_DATASETS:
        return corpus_path(corpus_root(dataset), WIKI_WEB_CORPUS)
    if dataset in WIKI18_DATASETS:
        return corpus_path(corpus_root(dataset), WIKI18_CORPUS)
    if dataset == TRQA_TEST:
        return DATA_ROOT / TRQA_TEST / "corpus" / f"{trqa_corpus_name(subset or DATASET_SPECS[TRQA_TEST].subset, partial)}.jsonl"
    if dataset == "ragtime":
        return DATA_ROOT / "ragtime" / "corpus" / f"{RAGTIME_CORPUS_NAME}.jsonl"
    if dataset == "browsecomp_plus":
        return DATA_ROOT / "browsecomp_plus" / "corpus" / "corpus.jsonl"
    # An unknown dataset (best-effort canonical location).
    return corpus_path(dataset_root(dataset))


def index_path(retriever: str, index_dir: Path | str, corpus_path: Path | str) -> Path:
    """The index of *retriever* over the corpus file *corpus_path* in
    *index_dir*, named after the corpus file's stem as the index builder
    names it: ``{stem}_bm25_index`` (bm25 and the rerankers on it),
    ``{stem}_{retriever}_index`` (SPLADE), else
    ``{stem}_{retriever}_Flat.index`` (dense, Flat)."""
    stem = Path(corpus_path).stem
    if retriever in ("bm25", "rerank_l6", "rerank_l12"):
        name = f"{stem}_bm25_index"
    elif retriever in ("spladepp", "spladev3"):
        name = f"{stem}_{retriever}_index"
    else:
        name = f"{stem}_{retriever}_Flat.index"
    return Path(index_dir) / name


def default_index_dir(dataset: str) -> Path:
    """Canonical index output directory for a dataset, ``{dataset_root}/indices``.

    Sibling of the ``corpus/`` directory, matching the production layout
    (``corpus_root``): a dataset that searches another dataset's corpus uses
    that dataset's indices; corpus_wiki_web's under ``DATA_ROOT/wiki_web``,
    wiki18_100w's under ``DATA_ROOT/wiki18``.
    """
    return corpus_root(dataset) / "indices"
