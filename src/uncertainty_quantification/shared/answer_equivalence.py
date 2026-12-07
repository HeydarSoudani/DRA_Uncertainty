"""Whether a sampled answer is the agent's answer: R2C's semantic equivalence
check, as the sampling-based methods count agreement
(``shared.resampling``).

Source: HeydarSoudani/R2C (SIGIR 2026), commit f8bca17,
``run_rag_methods/src/semantic_equivalence.py``
(``SemanticEquivalenceGenerator.check_answers_equiv``) with its few-shot
prompt ``run_rag_methods/prompts/semantic_equivalence_prompt_template.txt``
(``resampling_prompts/semantic_equivalence.txt``, byte for byte).  R2C's
``MajorityVoting`` calls it with the agent's answer as Possible Answer 1 and
each sampled answer as Possible Answer 2; a missing answer (None) is never
equivalent.

As R2C's check: one user message, the template then the pair (the
template's blank lines as R2C's code adds them).  Where it departs, and why:

* A newline ends each "Possible Answer" line.  R2C's code appends the two
  answers with none (``f'Possible Answer 1: {answer_a}'``), so they run
  into the next line; its own few-shot examples, which the pair follows,
  have one.
* An empty answer is missing (our agents return "" or "No answer found."
  rather than None): never equivalent, no call.
* Two answers equal up to case, spacing and edge punctuation are equivalent
  without a call (the judge's verdict on an identical pair is not in
  doubt); every other pair is judged.
* The judge is the uq backbone (``--uq-model``, reasoning off, temperature
  0, as every baseline call) rather than R2C's secondary model
  (Qwen2.5-7B-Instruct, one new token sampled at temperature 0.7: its
  ``generate``'s defaults); its reply is capped at :data:`MAX_TOKENS`.
* The reply is read by its first word, "yes" or "no" in any case (R2C:
  "Yes" anywhere in its one token).  A reply that is neither (empty: a
  host that spent the cap thinking) is not read: ``equivalent`` None; the
  method asks again, then runs the query again rather than count it as
  "No" (``shared.resampling``).
"""

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .prompts import read_prompt

#: The folder of the sampling methods' shared prompt (hashed into their settings).
PROMPT_DIR = Path(__file__).parent / "resampling_prompts"
#: R2C's few-shot template, verbatim.
TEMPLATE = read_prompt(PROMPT_DIR / "semantic_equivalence.txt")
#: Output tokens of a verdict (R2C reads one new token; P(True) caps its
#: one-word reply at the same 16).
MAX_TOKENS = 16
#: Answers that are no answer (``BasicAgent`` agents' fallback text).
NO_ANSWER = ("", "no answer found.")


def equivalence_prompt(question: str, answer_a: str, answer_b: str) -> str:
    """R2C's prompt for one pair (module docstring: the newlines)."""
    return (TEMPLATE
            + f"\n\nWe are evaluating answers to the question: {question}\n"
            + "Here are two possible answers:\n"
            + f"Possible Answer 1: {answer_a}\n"
            + f"Possible Answer 2: {answer_b}\n"
            + "For this question, is Possible Answer 1 semantically equivalent to Possible Answer 2? "
              "Respond with Yes or No.\n"
            + "Response: ")


def _normal(text: str) -> str:
    """*text* casefolded, NFKC, spaces collapsed, edge punctuation removed."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"\s+", " ", text).strip()
    return text.strip(" .,;:!?\"'`*_()[]")


def is_missing(answer: Optional[str]) -> bool:
    """Whether *answer* is no answer."""
    return answer is None or answer.strip().casefold() in NO_ANSWER


_YES_NO = re.compile(r"^\W*(yes|no)\b", re.IGNORECASE)


def read_verdict(reply: Optional[str]) -> Optional[bool]:
    """The judge's *reply* by its first word: True for "yes", False for
    "no", None when it is neither."""
    match = _YES_NO.match(reply or "")
    return None if match is None else match.group(1).lower() == "yes"


@dataclass
class Verdict:
    """One pair's verdict: ``equivalent`` (None: the judge's reply not
    read), how it was decided (``by``: ``"missing"``, ``"same"`` or
    ``"judge"``) and the judge's reply."""
    equivalent: Optional[bool]
    by: str
    reply: Optional[str] = None


def judge_equivalence(llm, question: str, answer: Optional[str], sampled: Optional[str]) -> Verdict:
    """The verdict on *sampled* against the agent's *answer* (*llm*: the
    judge, ``shared.baseline.baseline_llm``; an API error propagates)."""
    if is_missing(answer) or is_missing(sampled):
        return Verdict(False, "missing")
    if _normal(answer) == _normal(sampled):
        return Verdict(True, "same")
    from .baseline import API_REQUEST_TIMEOUT
    from .uq_llm import request_timeout
    reply = llm.complete([{"role": "user", "content": equivalence_prompt(question, answer, sampled)}],
                         max_tokens=MAX_TOKENS, request_timeout=request_timeout(llm, API_REQUEST_TIMEOUT))
    return Verdict(read_verdict(reply), "judge", reply)
