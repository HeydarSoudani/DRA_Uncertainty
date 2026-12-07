"""Sufficient Context: is the context the agent retrieved enough to answer
the question? (``--uq-method sufficient_context``).

Paper:  Joren, Zhang, Ferng, Juan, Taly and Rashtchian, "Sufficient Context:
        A New Lens on Retrieval Augmented Generation Systems", ICLR 2025,
        arXiv 2411.06037 (autorater: §3.2 and App. C.1; selective
        generation: §5.1).
Code:   https://github.com/hljoren/sufficientcontext (commit 801b465): a
        README with the prompts, no code; its autorater prompt is App. C.1's
        (checked word for word against the paper, 2026-12-01).
        ``prompts/user.txt`` is the README's prompt byte for byte
        (re-checked 2026-12-07, 801b465 still HEAD); the paper's LaTeX
        source has the same words, with line breaks only at sentence ends
        and curly apostrophes.

What it does.  An autorater reads a question and its retrieved references
and labels whether "the CONTEXT is sufficient to infer the answer to the
question" (1) or not (0), after step-by-step questions and an explanation;
it sees no answer and no ground truth.  The paper's abstention score is a
logistic regression on that label and the answering model's self-rated
confidence (§5.1), fitted on correctness labels: the evaluation runs it
(``evaluation.uq.sufficient_context``; its score is this class's
``calibrated_scores``) and reads the agent's stated confidence itself.

This stage:
* the prompt: App. C.1 verbatim (``prompts/user.txt``), one user message;
  ``<question>`` the question, ``<context>`` every unique document the
  agent was shown, in the order it first saw them, each as
  ``{title}\\n{text}`` (its text alone when the document has no title:
  a dense retriever's documents carry none, their text starts with it) cut
  as the agent read it (the run's
  ``max_passage_tokens``), separated by a blank line; both ``<TIMESTAMP>``
  and ``TIMESTAMP`` the date of the agent's run (below).  The template
  keeps the paper's placeholders (not ``{name}`` ones: its JSON example has
  braces), filled in one pass by :func:`build_prompt`;
* one call on the whole context (``label_mode`` "full");
* when that prompt does not fit the model, the paper's chunked rule (§3.2
  and §5.1: "We divide the retrievals into chunks of 1600 tokens to fit in
  the context window ... label the context as sufficient if any of these
  chunks are sufficient"): the documents are packed in order into chunks of
  at most :data:`CHUNK_TOKENS` tokens (a document longer than a chunk is
  split at token boundaries), one call per chunk with the same prompt, and
  the label is 1 as soon as a chunk is labeled 1 (the remaining chunks are
  not called: the label is the same), 0 when every chunk is labeled 0, null
  when no chunk is labeled 1 and a reply states no label (``label_mode``
  "chunks");
* the label (``parse``), saved as ``label`` (the "SC label" score: 1 or 0).

The date.  The prompt's timestamp is the agent run's date, read from
``run_config.json``: the date gpt-oss's prompt stated (``agent.prompt_date``,
gpt-oss on vLLM), else the day the run's first generate session started
(``generate_sessions``); one date for every query of the run, kept when the
run is copied.  It is saved as ``timestamp`` (with ``timestamp_source``).

Where it departs from the paper, and why:
* The autorater is one backbone for every baseline (``--uq-model`` on
  its backend, ``shared.uq_llm.method_route``: OpenRouter with its provider pin, or local vLLM), reasoning off,
  temperature 0 (paper: Gemini 1.5 Pro 1-shot for its analysis, FLAMe on
  1,600-token chunks for selective generation).
* The context is every document the agent saw, in one call when it fits
  (paper: the retrieved snippets cut at 6,000 tokens; our agents search
  many times, a median ~60 documents, ~30k tokens, a maximum ~165k).
* Chunks are :data:`CHUNK_TOKENS` = 32,000 tokens, not 1,600: the paper's
  size is set by FLAMe's small (2,048-token) window, "to fit in the context
  window".  32,000 tokens (counted with the passage tokenizer,
  ``utils.documents.PASSAGE_TOKENIZER``, Qwen3.5-4B, the family of every
  ``--uq-model``) plus the template (~700 tokens) and the reply cap
  (:data:`MAX_TOKENS`) fit the smallest backbone's window (qwen3.5_4b on
  local vLLM, ``max_model_len`` 65,536) with margin, keep a multi-document
  chain of evidence in one chunk where possible, and take ~6 calls for the
  longest context instead of ~100.  A chunk is still a part of the context:
  the chunked label can miss evidence spread over two chunks, so
  ``label_mode`` is saved for the evaluation to report.
* The self-rated confidence is the agent's stated one, read by the
  evaluation (paper: P(True), 20 sampled answers judged 5 times, or
  P(Correct)): the answering model's own, at no cost.
* A chunk prompt past the context window (not expected at this size) gives
  no label, its reason saved in ``error``; any other API error is not saved
  and the next uq stage runs the query again.

Records of a query (its line of ``uq/sufficient_context/{model}/queries.jsonl``, read back by ``utils.run_files.uq``), schema 3::

    line 1  {"record": "meta", "schema_version": 4, "query_id": "q1", "question": "...",
             "documents": 63, "context_chars": 121034,
             "tokens": {"input_tokens": 31034, "output_tokens": 640, "total_tokens": 31674, "num_calls": 1}}
    last    {"record": "final", "query_id": "q1", "confidence": 1.0, "parsed": true, "answer": "Paris",
             "reply": "### EXPLANATION ...", "finish_reason": "stop", "error": null,
             "label": 1, "label_mode": "full", "chunks": null, "calls": 1, "chunk_labels": null,
             "full_error": null, "timestamp": "2026-11-18", "timestamp_source": "run_config"}

The common fields (``shared.baseline.final_fields``): ``confidence`` is
``float(label)`` (null without a label), ``parsed`` the label was read,
``answer`` the agent's committed answer (recorded, not shown to the
autorater), ``reply`` and ``finish_reason`` of the call that decided the
label (the full call; in chunk mode the first chunk labeled 1, else the
last chunk called; ``finish_reason`` "length" is a reply cut at
:data:`MAX_TOKENS`, not a refusal), ``error`` why no label could be made
(a chunk past the context window).  SC's own: ``label`` (1, 0 or null; the
"SC label" score), ``label_mode`` ("full" or "chunks"), ``chunks`` (the
number of chunks, null in full mode), ``calls`` (autorater calls made, the
failed full call included), ``chunk_labels`` (each called chunk's label, in
order; null in full mode), ``full_error`` (the context-window error of the
full call that sent the query to chunks; null in full mode), ``timestamp``
and ``timestamp_source``.  ``label`` is null when the deciding reply(s)
state none (``parsed`` false) or ``error`` is set; the evaluation leaves
such a query out.

Schema 3 (2026-12-07): no "Untitled Document" line before an untitled
document's text.
"""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ...base import DocsOf, Score, UQOutput, UQScorer
from ...shared.agent_answer import committed_answer
from ...shared.baseline import (TrajectoryBaseline, baseline_llm, context_window_error, final_fields,
                                last_finish_reason, usage_since)
from ...shared.prompts import read_prompt
from ...shared.saved_query import SavedQuery
from ...shared.uq_llm import request_timeout
from .parse import sufficiency_label

PROMPT_DIR = Path(__file__).parent / "prompts"
#: App. C.1, verbatim.
AUTORATER_TEMPLATE = read_prompt(PROMPT_DIR / "user.txt")

#: Output tokens of the reply (its questions, answers and explanation; BCP
#: replies on ~70 documents ran past 4,000 tokens before their label).
MAX_TOKENS = 16_000
#: Seconds per API call (prompts up to ~165k tokens; the local server:
#: ``uq_llm.request_timeout``).
REQUEST_TIMEOUT = 600.0
#: Tokens of the context per chunk when the whole context does not fit
#: (module docstring; paper: 1,600 for FLAMe).
CHUNK_TOKENS = 32_000
#: Where the prompt's date comes from (module docstring).
TIMESTAMP_SOURCE = "run_config"

# The template's placeholders, filled in one pass (the paper's own; the
# template is not a ``shared.prompts.fill`` one: its JSON example has braces).
_PLACEHOLDERS = ("<TIMESTAMP>", "timestamp TIMESTAMP.", "<question>", "<context>")


def references(docs: List[Dict[str, Any]], max_passage_tokens: Optional[int]) -> List[str]:
    """The documents' blocks of the ``### REFERENCES`` section: each
    ``{title}\\n{text}`` (the text cut as the agent read it), or the text
    alone when the document has no title (no placeholder title)."""
    from utils.documents import doc_text, doc_title
    return [f"{doc_title(d, default='')}\n{doc_text(d, max_passage_tokens)}".strip() for d in docs]


def build_prompt(question: str, context: str, timestamp: str) -> str:
    """App. C.1 with its placeholders filled, in one pass."""
    import re
    values = {"<TIMESTAMP>": timestamp, "timestamp TIMESTAMP.": f"timestamp {timestamp}.",
              "<question>": question, "<context>": context}
    pattern = re.compile("|".join(re.escape(p) for p in _PLACEHOLDERS))
    return pattern.sub(lambda m: values[m.group(0)], AUTORATER_TEMPLATE)


def token_ends(text: str) -> List[int]:
    """The character offset where each token of *text* ends (the passage
    tokenizer, ``utils.documents.token_ends``)."""
    from utils.documents import token_ends as ends
    return ends(text)


def chunk_context(blocks: List[str], chunk_tokens: Optional[int] = None) -> List[str]:
    """The document *blocks* packed in order into chunks of at most
    *chunk_tokens* tokens (None: :data:`CHUNK_TOKENS`), blocks joined by a
    blank line (the separator not counted); a block longer than a chunk is
    split at token boundaries into chunks of its own."""
    chunk_tokens = chunk_tokens or CHUNK_TOKENS
    chunks: List[str] = []
    current: List[str] = []
    used = 0

    def flush() -> None:
        nonlocal current, used
        if current:
            chunks.append("\n\n".join(current))
        current, used = [], 0

    for block in blocks:
        ends = token_ends(block)
        n = len(ends)
        if n > chunk_tokens:
            flush()
            start = 0
            for i in range(chunk_tokens, n + chunk_tokens, chunk_tokens):
                stop = ends[min(i, n) - 1]
                piece = block[start:stop] if i < n else block[start:]
                if piece.strip():
                    chunks.append(piece.strip())
                start = stop
            continue
        if used + n > chunk_tokens:
            flush()
        current.append(block)
        used += n
    flush()
    return chunks


def unique_doc_ids(saved: SavedQuery) -> List[str]:
    """Every document the agent was shown, once, in the order first seen."""
    return list(dict.fromkeys(d for it in saved.iterations for d in it.doc_ids))


class SufficientContextUQ(TrajectoryBaseline):
    """The sufficient-context label of the agent's retrieved documents (module docstring)."""

    name = "sufficient_context"
    description = ("an autorater's label of whether the documents the agent retrieved suffice to answer the "
                   "question (chunked when they do not fit); combined with the agent's confidence by a per-run "
                   "logistic regression in the evaluation (Joren et al., ICLR 2025)")
    #: Schema 4 (2026-12-07): the committed answer also reads an ``Exact
    #: Answer:`` inside a line (``agent_answer``).  Schema 5 (2026-12-07):
    #: the prompt's date is the run's (``run_config.json``), not the
    #: trajectory file's modification day.
    schema_version = 5
    eval_min_schema = 5
    scores = (Score("SC label", "sc_label", "label", headline=True),)
    calibrated_scores = (Score("SC + confidence (CV)", "sc_cv", "confidence", headline=True),)
    prompt_dir = PROMPT_DIR

    def settings(self) -> Dict[str, Any]:
        return {**super().settings(), "max_tokens": MAX_TOKENS, "prompt": "appendix_c1",
                "context": "all unique documents seen, first-seen order",
                "fallback": {"rule": "chunks, sufficient if any chunk is", "chunk_tokens": CHUNK_TOKENS},
                "timestamp": TIMESTAMP_SOURCE}

    def new_scorer(self) -> "SufficientContextScorer":
        return SufficientContextScorer(baseline_llm(self.call_llm()), self.max_passage_tokens(),
                                       self.ctx.run_dir)


def run_date(run_dir: Path) -> str:
    """The agent run's date (module docstring): ``agent.prompt_date``, else
    the day of the first generate session in ``run_config.json``."""
    from pipeline.run_config import GENERATE_SESSIONS_KEY
    from utils.run_files.run_config import read_run_config
    config = read_run_config(run_dir)
    saved = (config.get("agent") or {}).get("prompt_date")
    if saved:
        return saved
    sessions = config.get(GENERATE_SESSIONS_KEY) or []
    if sessions and sessions[0].get("started"):
        return sessions[0]["started"][:10]
    raise RuntimeError(f"sufficient_context: {run_dir}/run_config.json has no agent.prompt_date and no "
                       f"{GENERATE_SESSIONS_KEY}: no date for the prompt")


class SufficientContextScorer(UQScorer):
    """The autorater calls of one query at a time on its own generator (its own token count)."""

    def __init__(self, llm, max_passage_tokens: Optional[int], run_dir: Path) -> None:
        self.llm = llm
        self.max_passage_tokens = max_passage_tokens
        self.timestamp = run_date(Path(run_dir))

    def _call(self, question: str, context: str, timestamp: str) -> Tuple[str, Optional[str]]:
        """One autorater call: its reply and finish reason (raises on an API error)."""
        messages = [{"role": "user", "content": build_prompt(question, context, timestamp)}]
        reply = self.llm.complete(messages, max_tokens=MAX_TOKENS,
                                  request_timeout=request_timeout(self.llm, REQUEST_TIMEOUT))
        return reply, last_finish_reason(self.llm)

    def score(self, saved: SavedQuery, docs_of: Optional[DocsOf],
              progress: Callable[[str], None]) -> UQOutput:
        ids = unique_doc_ids(saved)
        docs = docs_of(ids) if ids else []
        blocks = references(docs, self.max_passage_tokens)
        context = "\n\n".join(blocks)
        timestamp = self.timestamp
        meta: Dict[str, Any] = {"documents": len(docs), "context_chars": len(context)}
        final = final_fields(committed_answer(saved.answer) if saved.answer else "",
                             label=None, label_mode="full", chunks=None, calls=0, chunk_labels=None,
                             full_error=None, timestamp=timestamp, timestamp_source=TIMESTAMP_SOURCE)
        before = self.llm.token_meter.snapshot()

        progress("sufficient context autorater call")
        final["calls"] = 1
        try:
            reply, finish = self._call(saved.question, context, timestamp)
        except Exception as exc:  # noqa: BLE001
            full_error = context_window_error(exc)
            if full_error is None:  # not saved: the next uq stage runs it again
                return UQOutput(failed=f"sufficient context call: {type(exc).__name__}: {exc}")
            failed = self._chunks(saved.question, blocks, timestamp, final, progress)
            if failed:
                return UQOutput(failed=failed)
            final["full_error"] = full_error
        else:
            label = sufficiency_label(reply)
            final.update(label=label, reply=reply, finish_reason=finish)
        final["parsed"] = final["label"] is not None
        final["confidence"] = None if final["label"] is None else float(final["label"])
        meta["tokens"] = usage_since(self.llm, before)
        return UQOutput(meta=meta, final=final)

    def _chunks(self, question: str, blocks: List[str], timestamp: str, final: Dict[str, Any],
                progress: Callable[[str], None]) -> Optional[str]:
        """The chunked label (module docstring) into *final*; the ``failed``
        reason of an API error other than the context window, else None."""
        chunks = chunk_context(blocks)
        labels: List[Optional[int]] = []
        final.update(label_mode="chunks", chunks=len(chunks), chunk_labels=labels)
        for i, chunk in enumerate(chunks, 1):
            progress(f"sufficient context autorater call, chunk {i}/{len(chunks)}")
            final["calls"] += 1
            try:
                reply, finish = self._call(question, chunk, timestamp)
            except Exception as exc:  # noqa: BLE001
                error = context_window_error(exc)
                if error is None:
                    return f"sufficient context call (chunk {i}): {type(exc).__name__}: {exc}"
                labels.append(None)
                final.update(label=None, reply=None, finish_reason=None, error=f"chunk {i}: {error}")
                return None
            label = sufficiency_label(reply)
            labels.append(label)
            final.update(reply=reply, finish_reason=finish)
            if label == 1:
                final["label"] = 1
                return None
        final["label"] = 0 if labels and all(v == 0 for v in labels) else None
        return None
