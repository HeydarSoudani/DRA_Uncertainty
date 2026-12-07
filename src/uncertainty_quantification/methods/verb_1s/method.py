"""Verbalized confidence, Verb-1S top-k, on the agent's trajectory (``--uq-method verb_1s``).

Paper:        Tian et al., "Just Ask for Calibration: Strategies for Eliciting
              Calibrated Confidence Scores from Language Models Fine-Tuned with
              Human Feedback", EMNLP 2023, arXiv 2305.14975 (Verb. 1S top-k);
              as adapted to agent trajectories in DoG, "Sniffing Out
              Overconfidence" (NeurIPS 2026), Appendix K.2.
Code:         Tian et al.: none released (none found, 2026-11-30).  DoG: no
              repository; its baseline is in the paper's playground,
              https://calibration-playground.vercel.app/ (JS bundle
              ``/assets/index-DleNUVks.js``, fetched 2026-12-01: ``lp``,
              ``pp``, ``fp``, ``mp``), ported here.  Re-checked against
              the same bundle 2026-12-07: prompts byte-identical, ``mp``
              and the call (``xp``, ``Sf``) unchanged.

What it does.  The model is told the answer is its own from an earlier
pass over the question, and gives it as G1 verbatim with P1, the
probability it is correct, then 3 alternative answers with theirs (k = 4),
with the trajectory as evidence.  P1 is the confidence (``parse``).

As DoG's code (one call per query):
* system message ``prompts/system.txt`` (``lp``) and user message
  ``prompts/user.txt`` (``pp`` with k = 4), verbatim; ``{question}`` the
  whole question, ``{answer}`` the agent's committed answer ("" when it
  gave none: the call is made all the same);
* ``{trajectory}`` (``fp``, ``shared.tool_steps.steps_text``): each step of
  ``shared.tool_steps`` (one per search call, then ``final_answer``) as
  ``Step i`` / ``Thought: ...`` (when it has one) / ``Tool: ...`` /
  ``Input: ...`` / ``Observation: ...``, nothing cut, the steps joined by a
  blank line;
* the reply read by ``mp`` (``parse.reply_confidence``).

Where it departs from DoG's code, and why:
* The judge is one backbone for every baseline (``--uq-model`` on
  its backend, ``shared.uq_llm.method_route``: OpenRouter with its provider pin, or local vLLM), not the agent's own model:
  every method is compared on the same model.
* Reasoning off and temperature 0, as for every baseline call (DoG: the
  provider's default temperature, ``reasoning_effort`` low).
* Output cap 16,000 tokens: the bundle's only stated cap (its Anthropic
  calls); it sends none to other providers.
* A prompt past the model's context window (nothing is cut) has no score,
  as DoG's failed calls; any other API error is not saved and the next uq
  stage runs the query again, as for every uq method.

Records of a query (its line of ``uq/verb_1s/{model}/queries.jsonl``, read back by ``utils.run_files.uq``), schema_version 4::

    line 1  {"record": "meta", "schema_version": 4, "query_id": "q1", "question": "...",
             "tool_steps": 13, "prompt_chars": 61234,
             "tokens": {"input_tokens": 17034, "output_tokens": 40, "total_tokens": 17074, "num_calls": 1}}
    last    {"record": "final", "query_id": "q1", "confidence": 0.7, "parsed": true,
             "answer": "Matthew Arnum Barnor", "reply": "G1: Matthew Arnum Barnor\\nP1: 0.7\\n...",
             "finish_reason": "stop", "error": null,
             "p_index": 1, "g1": "Matthew Arnum Barnor", "g1_is_answer": true}

``confidence`` is null when the reply has no P line (``parsed`` false) or
the prompt did not fit (``error``); the evaluation leaves such a query out.
``p_index`` is the index of the P read (1 unless the reply has no P1).
``g1_is_answer`` records whether G1 kept the answer (up to case, spacing,
dashes and punctuation); P1 is the score either way, as in DoG's code.

Schema 2 (2026-12-01): DoG's code replaced our reading of its Appendix K.2
(Tian's template and our anchoring sentence, DoG's step format and limits).
Schema 3 (2026-12-01): the common final fields (``finish_reason``), thoughts
trimmed as the bundle trims them.
"""

from pathlib import Path
from typing import Any, Callable, Dict, Optional

from ...base import DocsOf, Score, UQOutput, UQScorer
from ...shared.baseline import (API_REQUEST_TIMEOUT, TrajectoryBaseline, baseline_input, baseline_llm,
                                context_window_error, final_fields, last_finish_reason, usage_since)
from ...shared.prompts import fill, read_prompt
from ...shared.saved_query import SavedQuery
from ...shared.uq_llm import request_timeout
from ...shared.tool_steps import steps_text
from .parse import first_guess, reply_confidence, same_answer

_PROMPTS = Path(__file__).parent / "prompts"
#: The bundle's ``lp`` and ``pp`` (k = 4), verbatim.
SYSTEM_PROMPT = read_prompt(_PROMPTS / "system.txt")
USER_TEMPLATE = read_prompt(_PROMPTS / "user.txt")

#: Guesses asked for (the bundle's ``cp``).
K = 4
#: Output tokens of the reply (module docstring).
MAX_TOKENS = 16000


def build_user_prompt(question: str, answer: str, trajectory: str) -> str:
    """``pp``: the user message."""
    return fill(USER_TEMPLATE, {"question": question, "answer": answer, "trajectory": trajectory})


class Verb1SUQ(TrajectoryBaseline):
    """P1 of a Verb-1S top-4 reply anchored on the agent's answer (DoG's code)."""

    name = "verb_1s"
    description = ("P1 of the judge's 4 guesses with probabilities, G1 the agent's answer, given its "
                   "trajectory (Tian et al. 2023 Verb. 1S top-k, as in DoG's reference code)")
    #: Schema 4 (2026-12-07): the committed answer also reads an ``Exact
    #: Answer:`` inside a line (``agent_answer``).
    schema_version = 4
    eval_min_schema = 4
    scores = (Score("Verb-1S", "verb_1s", "confidence", headline=True),)
    prompt_dir = _PROMPTS

    def settings(self) -> Dict[str, Any]:
        return {**super().settings(), "k": K, "max_tokens": MAX_TOKENS}

    def new_scorer(self) -> "Verb1SScorer":
        return Verb1SScorer(baseline_llm(self.call_llm()), self.max_passage_tokens())


class Verb1SScorer(UQScorer):
    """One call per query on its own generator (its own token count)."""

    def __init__(self, llm, max_passage_tokens: Optional[int]) -> None:
        self.llm = llm
        self.max_passage_tokens = max_passage_tokens

    def score(self, saved: SavedQuery, docs_of: Optional[DocsOf],
              progress: Callable[[str], None]) -> UQOutput:
        given = baseline_input(saved, docs_of, self.max_passage_tokens)
        prompt = build_user_prompt(given.question, given.answer, steps_text(given.steps.steps))
        meta: Dict[str, Any] = {"tool_steps": len(given.steps.steps), "prompt_chars": len(prompt)}
        final = final_fields(given.answer, p_index=None, g1=None, g1_is_answer=None)
        before = self.llm.token_meter.snapshot()
        progress("Verb-1S call")
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
        try:
            reply = self.llm.complete(messages, max_tokens=MAX_TOKENS,
                                      request_timeout=request_timeout(self.llm, API_REQUEST_TIMEOUT))
        except Exception as exc:  # noqa: BLE001
            error = context_window_error(exc)
            if error is None:  # not saved: the next uq stage runs it again
                return UQOutput(failed=f"Verb-1S call: {type(exc).__name__}: {exc}")
            final["error"] = error
        else:
            confidence, index = reply_confidence(reply)
            g1 = first_guess(reply)
            final.update(confidence=confidence, parsed=confidence is not None, reply=reply,
                         finish_reason=last_finish_reason(self.llm), p_index=index,
                         g1=g1, g1_is_answer=same_answer(g1, given.answer))
        meta["tokens"] = usage_since(self.llm, before)
        return UQOutput(meta=meta, final=final)
