"""R2C's three actions on a reasoning step: their LLM calls and parsers.

Ported from HeydarSoudani/R2C, commit f8bca17,
``run_uncertainty_estimation/consistency_methods/models/trace_augmentor.py``:

* query paraphrasing (``qp``, ``SearchQueryParaphraser``): N paraphrases of
  a step's search query (``paraphrase_queries``);
* critical rethinking (``ct``, ``CriticalThinkGenerator``): N pairs of a
  reasoning step that rejects what the query retrieved and a new query
  (``critical_rethinking``);
* answer validation (``av``, ``AnswerValidator``): N summaries of every
  document the trajectory showed (``summarize_documents``), then per
  summary a reasoning step that checks the agent's answer against it and a
  new query (``validate_answer``).

The prompts are R2C's, verbatim (``prompts/``: the instruction text of
each ``get_instruction``, the few-shot examples of each class in a JSON
file, extracted from the source), assembled as its code assembles them;
the parsers are its regular expressions; the decoding is its own
(temperature 0.7 for the first paraphrase call, 1.0 for every other,
1024 new tokens, ``--retry`` 3 retries of a paraphrase call that gave
none, up to 10 top-up calls, padding as R2C pads).  R2C's batched
generation of several outputs from one prompt (``num_return_sequences``)
is one call per output here.  The calls go to the uq model
(``--uq-model``, reasoning off), as every helper of the uq methods, for
R2C's secondary model (Qwen2.5-7B-Instruct).
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from utils.documents import doc_id, doc_text

from ...shared.baseline import API_REQUEST_TIMEOUT
from ...shared.prompts import fill, read_prompt
from ...shared.uq_llm import request_timeout

PROMPT_DIR = Path(__file__).parent / "prompts"
_PARAPHRASE = read_prompt(PROMPT_DIR / "query_paraphrase.txt")
_PARAPHRASE_EXAMPLES = json.loads(read_prompt(PROMPT_DIR / "query_paraphrase_examples.json"))
_CRITICAL = read_prompt(PROMPT_DIR / "critical_rethinking.txt")
_CRITICAL_EXAMPLES = json.loads(read_prompt(PROMPT_DIR / "critical_rethinking_examples.json"))
_SUMMARIZATION = read_prompt(PROMPT_DIR / "summarization.txt")
_VALIDATION = read_prompt(PROMPT_DIR / "validation.txt")

#: New tokens of every helper call (R2C ``max_new_tokens``).
MAX_TOKENS = 1024
#: Retries of a paraphrase call without a paraphrase (R2C ``--retry``).
RETRY = 3
#: Top-up calls for missing paraphrases (R2C ``max_iterations``).
MAX_TOP_UPS = 10
#: Decoding of the first paraphrase call, and of every other helper call
#: (R2C: 0.7; ``--consistency_temperature`` 1.0 and the generators' 1.0).
FIRST_PARAPHRASE_TEMPERATURE = 0.7
TEMPERATURE = 1.0


def _generate(llm, prompt: str, temperature: float) -> str:
    """One helper reply (one user message, as R2C's chat template)."""
    return llm.complete([{"role": "user", "content": prompt}], max_tokens=MAX_TOKENS, temperature=temperature,
                        request_timeout=request_timeout(llm, API_REQUEST_TIMEOUT)) or ""


# ── Query paraphrasing (qp) ────────────────────────────────────────────────

def paraphrase_prompt(original_query: str, n: int) -> str:
    """``SearchQueryParaphraser.get_instruction``."""
    text = fill(_PARAPHRASE, {"n": str(n)})
    for example in _PARAPHRASE_EXAMPLES:
        text += f"<original_query> {example['original']} </original_query>\n"
        for query in example["paraphrased"][:n]:
            text += f"<paraphrased_query> {query} </paraphrased_query>\n"
        text += "\n"
    return text + f"<original_query> {original_query.strip()} </original_query>\n"


def _paraphrases(text: str) -> Optional[List[str]]:
    """``get_paraphrased_query``: every tagged paraphrase, None when none."""
    matches = re.findall(r"<paraphrased_query>(.*?)</paraphrased_query>", text, re.DOTALL)
    return matches or None


def paraphrase_queries(llm, original_query: str, repeat: int) -> List[str]:
    """``SearchQueryParaphraser.inference``: *repeat* paraphrases of
    *original_query* (unstripped; the original query pads a shortfall)."""
    prompt = paraphrase_prompt(original_query, repeat)
    queries = _paraphrases(_generate(llm, prompt, FIRST_PARAPHRASE_TEMPERATURE))
    if queries is None:
        for _ in range(RETRY):
            queries = _paraphrases(_generate(llm, prompt, TEMPERATURE))
            if queries is not None:
                break
        else:
            queries = []
    top_ups = 0
    while len(queries) != repeat and top_ups < MAX_TOP_UPS:
        extra = _paraphrases(_generate(llm, paraphrase_prompt(original_query, repeat - len(queries)), TEMPERATURE))
        if extra:
            queries = (queries + extra)[:repeat]
        top_ups += 1
    return queries + [original_query] * (repeat - len(queries))


# ── Critical rethinking (ct) ───────────────────────────────────────────────

def critical_prompt(original_query: str) -> str:
    """``CriticalThinkGenerator.get_instruction``."""
    text = _CRITICAL
    for example in _CRITICAL_EXAMPLES:
        text += f"<original_query> {example['original']} </original_query>\n"
        text += f"<critical_rethinking> {example['critical_rethinking']} </critical_rethinking>\n"
        text += f"<search> {example['query']} </search>\n\n"
    return text + f"<original_query> {original_query.strip()} </original_query>\n"


def _first_tag(text: str, tag: str) -> Optional[str]:
    """``CriticalThinkGenerator.extract_tag_content``: the first match."""
    matches = re.findall(fr"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
    return matches[0] if matches else None


def critical_rethinking(llm, original_query: str, repeat: int) -> Tuple[List[str], List[str]]:
    """``CriticalThinkGenerator.inference``: *repeat* (thought, query)
    pairs; replies missing either tag are dropped and the lists padded with
    "" (unstripped)."""
    prompt = critical_prompt(original_query)
    thinks, queries = [], []
    for _ in range(repeat):
        reply = _generate(llm, prompt, TEMPERATURE)
        think, query = _first_tag(reply, "critical_rethinking"), _first_tag(reply, "search")
        if think and query:
            thinks.append(think)
            queries.append(query)
    missing = repeat - len(thinks)
    return thinks + [""] * missing, queries + [""] * missing


# ── Answer validation (av) ─────────────────────────────────────────────────

def passages_text(docs: List[Dict[str, Any]], max_passage_tokens: Optional[int]) -> str:
    """R2C ``passages2string`` over the text the agent was shown: per
    document ``Doc i (Title: <first line>) <rest>``."""
    out = ""
    for i, doc in enumerate(docs):
        lines = doc_text(doc, max_passage_tokens).split("\n")
        out += f"Doc {i + 1} (Title: {lines[0]}) {chr(10).join(lines[1:])}\n"
    return out


def unique_documents(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``AnswerValidator.get_unique_docs``: by id, the last occurrence's
    document at the first occurrence's place (a dict keyed by id)."""
    return list({doc_id(d): d for d in docs}.values())


def _last_tag(text: str, tag: str) -> str:
    """``AnswerValidator.get_think`` / ``get_query``: the last match, else ""."""
    matches = re.findall(fr"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
    return matches[-1] if matches else ""


def summarize_documents(llm, question: str, docs: List[Dict[str, Any]], repeat: int,
                        max_passage_tokens: Optional[int]) -> List[str]:
    """``AnswerValidator.summarization_inference``: *repeat* summaries of
    *docs* (every document the trajectory showed, unique) for *question*."""
    prompt = fill(_SUMMARIZATION, {"docs_text": passages_text(unique_documents(docs), max_passage_tokens),
                                   "question": question.strip()})
    summaries = []
    for _ in range(repeat):
        matches = re.findall(r"<summary>(.*?)</summary>", _generate(llm, prompt, TEMPERATURE), re.DOTALL)
        summaries.append(matches[0] if matches else "")
    return summaries


def validate_answer(llm, question: str, prediction: str, summary: str) -> Tuple[str, str]:
    """One ``AnswerValidator.validation_inference`` call: (thought, query)."""
    prompt = fill(_VALIDATION, {"question": question, "info_summary": summary, "prediction": prediction})
    reply = _generate(llm, prompt, TEMPERATURE)
    return _last_tag(reply, "think"), _last_tag(reply, "search")
