"""The gold passages of a MuSiQue hop in wiki18_100w.

A hop of MuSiQue's question decomposition has an answer and a supporting
paragraph (a Wikipedia page title and a paragraph of the page) from
MuSiQue's own Wikipedia snapshot; the corpus is another snapshot (December
2018) cut in passages of 100 words: a paragraph is in one passage, spread
over two, or rewritten since.  A hop's gold passages are found by rule,
no LLM:

1. candidates (``find_candidates``, one scan of the corpus): the passages
   of the page with the paragraph's title (``normalize_title``: compared
   without case, underscores and HTML escapes);
2. gold (``is_gold``): a candidate that holds the hop's answer
   (``contains_answer``: its words in a row) with the paragraph's text
   around it (``answer_context``: at least ``CONTEXT_MIN`` of the word
   3-grams of the answer and the ``CONTEXT_WORDS`` words on each side of
   it in the paragraph).

So a gold passage is the part of the paragraph that states the hop.  Not
gold: the other part of a paragraph spread over two passages, another
passage of the page that names the answer, and a passage that holds the
paragraph with another value (the two snapshots differ).

Set from the mapping test (``build_musique.py``, the judged sample of its
report ``build_stats.json`` in ``DATA_ROOT/flashrag_raw/musique``): of the candidates that
hold the answer, the fact-passage judge calls relevant those with the
answer's context about as often as those that hold the whole paragraph
(MuSiQue's own paragraphs do not always state the hop), those without it
rarely; a passage of another page with the paragraph's text is almost
never relevant (pages of one template, as the villages of a county), so
the other pages of a hop whose page is in the corpus are not searched.

A hop whose page is not in the corpus under the paragraph's title (the
page had another title in 2018) is searched in the whole corpus
(``find_by_text``, one scan): the passages of any page that hold the
answer's context as a gold passage does.  They are not gold by rule (a
page of the same template states the same text of another entity): the
fact-passage judge reads them (``build_musique.py``).
"""

import hashlib
import html
import json
import multiprocessing
import os
import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Set, Tuple

# A gold passage holds this share of the shingles of the answer's context.
CONTEXT_MIN = 0.5
# Words of the paragraph on each side of the answer in its context.
CONTEXT_WORDS = 8
# Words per shingle.
SHINGLE = 3

_WORD_RE = re.compile(r"\w+")
_SPACE_RE = re.compile(r"\s+")

Shingles = Set[Tuple[str, ...]]


def normalize_title(title: str) -> str:
    """*title* as titles are compared: HTML escapes resolved, underscores
    as spaces, one form per character (NFKC), no case, single spaces."""
    text = html.unescape(title or "")
    if not text.isascii():
        text = unicodedata.normalize("NFKC", text)
    return _SPACE_RE.sub(" ", text.replace("_", " ")).strip().casefold()


def words(text: str) -> List[str]:
    """The words of *text*, lower case (letters and digits; no punctuation)."""
    text = text or ""
    if not text.isascii():
        text = unicodedata.normalize("NFKC", text)
    return _WORD_RE.findall(text.casefold())


def _shingles(tokens: List[str], n: int = SHINGLE) -> Shingles:
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return set(zip(*(tokens[i:] for i in range(n))))


def shingles(text: str) -> Shingles:
    """The word 3-grams of *text* (its words alone when it has fewer than three)."""
    return _shingles(words(text))


def overlap(paragraph: Shingles, passage: Shingles) -> float:
    """The share of the smaller shingle set that is in the other (0.0 for
    an empty one): how much of a paragraph and a passage is the same text
    (not part of the gold rule: it orders the passages of equal context
    and picks those the judge reads, ``build_musique.recover_candidates``)."""
    if not paragraph or not passage:
        return 0.0
    return len(paragraph & passage) / min(len(paragraph), len(passage))


def _positions(tokens: List[str], needle: List[str]) -> List[int]:
    n = len(needle)
    return [i for i in range(len(tokens) - n + 1) if tokens[i:i + n] == needle] if n else []


def contains_answer(text: str, answer: str) -> bool:
    """Whether *text* holds the words of *answer* in a row."""
    return bool(_positions(words(text), words(answer)))


def answer_contexts(paragraph: str, answer: str) -> List[Shingles]:
    """The answer's context at each of its places in *paragraph*: the
    shingles of *answer* with the ``CONTEXT_WORDS`` words on each side of
    it ([] when the paragraph does not hold the answer)."""
    tokens, needle = words(paragraph), words(answer)
    return [_shingles(tokens[max(0, i - CONTEXT_WORDS):i + len(needle) + CONTEXT_WORDS])
            for i in _positions(tokens, needle)]


def answer_context(paragraph: str, answer: str, passage: Shingles) -> float:
    """The share of the answer's context in *paragraph*
    (``answer_contexts``) that *passage* (its shingles) holds: the best of
    its places in the paragraph, 0.0 when the paragraph does not hold the
    answer."""
    return max((len(context & passage) / len(context) for context in answer_contexts(paragraph, answer)),
               default=0.0)


def paragraph_key(title: str, paragraph: str) -> str:
    """The key of a supporting paragraph (hops of several questions share one)."""
    return hashlib.sha1(json.dumps([title, paragraph], ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def is_gold(context: float, holds_answer: bool) -> bool:
    """Whether a candidate is a gold passage of its hop (module docstring)."""
    return holds_answer and context >= CONTEXT_MIN


def scored_passages(paragraph: str, answer: str, candidates: List[dict]) -> List[dict]:
    """*candidates* (``{"id", "title", "text"}``, the passages of the
    paragraph's page) as ``{"id", "holds_answer", "context"
    (``answer_context``), "overlap" (``overlap`` with the whole
    paragraph)}``, best context first (ties: best overlap, then page
    order)."""
    target = shingles(paragraph)
    scored = []
    for c in candidates:
        own = shingles(c["text"])
        scored.append({"id": c["id"], "holds_answer": contains_answer(c["text"], answer),
                       "context": answer_context(paragraph, answer, own), "overlap": overlap(target, own)})
    return sorted(scored, key=lambda c: (-c["context"], -c["overlap"]))


def gold_passages(scored: List[dict]) -> List[str]:
    """The ids of the gold passages among *scored* (``scored_passages``), best first."""
    return [c["id"] for c in scored if is_gold(c["context"], c["holds_answer"])]


# ===========================================================================
# Corpus scans, in parallel over the byte ranges of the file
# ===========================================================================

Span = Tuple[str, int, int]


def _passages(span: Span) -> Iterator[dict]:
    """The passages (``{"id", "title", "text"}``) of the corpus lines that
    start in the byte range *span* (``(path, start, end)``)."""
    path, start, end = span
    with open(path, "rb") as f:
        if start:
            f.seek(start - 1)
            if f.read(1) != b"\n":
                f.readline()
        while f.tell() < end:
            line = f.readline()
            if not line:
                break
            row = json.loads(line)
            title, _, text = row["contents"].partition("\n")
            yield {"id": str(row["id"]), "title": title, "text": text}


def _scan(corpus: Path, worker: Callable[[Span], list], workers: Optional[int]) -> Iterator[list]:
    """What *worker* returns for each byte range of the corpus file
    *corpus*, in file order, over *workers* forked processes (None: the
    CPUs of the job, at most 32): the workers read the module state set
    before the call."""
    workers = workers or min(32, len(os.sched_getaffinity(0)))
    size = os.path.getsize(corpus)
    step = max(1, size // (workers * 8))
    spans = [(str(corpus), start, min(start + step, size)) for start in range(0, size, step)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        yield from pool.map(worker, spans)


# ===========================================================================
# Candidates: one scan of the corpus for the pages of the hops
# ===========================================================================

# The normalized titles a scan worker looks for, set before the workers are forked.
_WANTED: Set[str] = set()


def _scan_range(span: Span) -> List[Tuple[str, dict]]:
    """The passages of the wanted pages in the byte range *span*:
    ``(normalized title, passage)`` pairs."""
    out: List[Tuple[str, dict]] = []
    for passage in _passages(span):
        key = normalize_title(passage["title"])
        if key in _WANTED:
            out.append((key, passage))
    return out


def find_candidates(corpus: Path, titles: Set[str], workers: Optional[int] = None) -> Dict[str, List[dict]]:
    """The passages of the pages named by *titles* in the corpus file
    *corpus*: ``{normalized title: [{"id", "title", "text"}]}`` in corpus
    order; a page that is not in the corpus has no entry.  Two pages whose
    titles differ only by case share an entry.  *workers*: processes
    (None: the CPUs of the job, at most 32)."""
    _WANTED.clear()
    _WANTED.update(normalize_title(t) for t in titles)
    found: Dict[str, List[dict]] = {}
    try:
        for pairs in _scan(corpus, _scan_range, workers):
            for key, passage in pairs:
                found.setdefault(key, []).append(passage)
    finally:
        _WANTED.clear()
    return found


# ===========================================================================
# Passages by text: one scan of the corpus for the answer contexts of hops
# ===========================================================================

# shingle -> the contexts that hold it, and the contexts' sizes, set
# before the workers are forked.
_CONTEXT_INDEX: Dict[Tuple[str, ...], List[int]] = {}
_CONTEXT_SIZES: List[int] = []


def _scan_text_range(span: Span) -> List[Tuple[int, dict]]:
    """``(context number, passage)`` for the passages in the byte range
    *span* that hold at least ``CONTEXT_MIN`` of a context."""
    out: List[Tuple[int, dict]] = []
    index, sizes = _CONTEXT_INDEX, _CONTEXT_SIZES
    for passage in _passages(span):
        counts: Dict[int, int] = {}
        for shingle in shingles(passage["text"]):
            for k in index.get(shingle, ()):
                counts[k] = counts.get(k, 0) + 1
        for k, count in counts.items():
            if count >= CONTEXT_MIN * sizes[k]:
                out.append((k, passage))
    return out


def find_by_text(corpus: Path, targets: Dict[str, Tuple[str, str]],
                 workers: Optional[int] = None) -> Dict[str, List[dict]]:
    """The passages of the corpus file *corpus*, of any page, that hold at
    least ``CONTEXT_MIN`` of the answer's context of a target (*targets*:
    ``{key: (paragraph, answer)}``): ``{key: [{"id", "title", "text"}]}``
    in corpus order, a target without one has no entry (also one whose
    paragraph does not hold its answer).  *workers* as ``find_candidates``."""
    _CONTEXT_INDEX.clear()
    _CONTEXT_SIZES.clear()
    owners: List[str] = []
    for key, (paragraph, answer) in targets.items():
        for context in answer_contexts(paragraph, answer):
            for shingle in context:
                _CONTEXT_INDEX.setdefault(shingle, []).append(len(owners))
            _CONTEXT_SIZES.append(len(context))
            owners.append(key)
    found: Dict[str, Dict[str, dict]] = {}
    try:
        for pairs in _scan(corpus, _scan_text_range, workers):
            for k, passage in pairs:
                found.setdefault(owners[k], {}).setdefault(passage["id"], passage)
    finally:
        _CONTEXT_INDEX.clear()
        _CONTEXT_SIZES.clear()
    return {key: list(passages.values()) for key, passages in found.items()}
