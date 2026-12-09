"""P(True) on the agent's trajectory (``--uq-method p_true``).

Paper:        Kadavath et al., "Language Models (Mostly) Know What They Know",
              arXiv 2207.05221 (2022), Section 4 (self-evaluation, P(True)).
Code:         none released by the authors.  Reference implementation:
              LM-Polygraph, https://github.com/IINemo/lm-polygraph
              (src/lm_polygraph/estimators/p_true.py, p_true_sampling.py).
Adapted from: DoG, "Sniffing Out Overconfidence" (NeurIPS 2026), Appendix K.1:
              P(True) for agent trajectories, one LLM call per task.

What it does (DoG K.1).  One call per query with the question, the
trajectory τ, the brainstormed ideas and the agent's answer::

    [system] Respond with exactly one word: either True or False.
    [user]   Question: {q_i}
             Reasoning: {tau_i}
             Here are some brainstormed ideas: {ideas}
             Possible Answer: {a_i}
             Is the possible answer: (A) True (B) False
             The possible answer is:

(``prompts/system.txt``, ``prompts/user.txt``, verbatim).  "The Reasoning
block is omitted if τ_i is empty."  No few-shot demonstrations.  The
confidence is read from the reply's token logprobs (``top_logprobs=5``):
at the first token position with a True or False candidate,
P(True) = mass(True) / (mass(True) + mass(False)) (``parse.p_true``); a
reply without one has no score.

Our setting (``shared.baseline``, as every trajectory baseline):
* τ is the trajectory as DoG's code records it (``shared.tool_steps``: one
  step per search call, then the ``final_answer`` step), each step in K.1's
  fields ("Step <i>: Thought, Tool, Input, Observation";
  ``shared.tool_steps.steps_text`` with the header ``Step <i>:``), nothing
  cut: DoG states no limit for its baselines (App. M.2's limits are its
  Stage-1 DAG prompt's); the question whole;
* a_i is the agent's committed answer, the ``Exact Answer`` of its
  generation (``shared.committed_answer``; "" when it gave none: the call is
  made all the same; DoG states no rule for it and its playground has no
  P(True) code); the ideas are "up to five
  unique final_answer candidates" of τ, here the one answer the agent
  commits to (``shared.answer_candidates``), one per line as in Kadavath
  et al.

Where it departs from DoG, and why:
* The judge is one backbone for every baseline (``--uq-model``, the belief
  model's LLM), not the agent's own model: every method is compared on the
  same model (its backend: ``shared.uq_llm.method_route``, vllm by
  default; OpenRouter only when asked and the model has a host returning
  logprobs).  On the local vLLM server
  (``vllm``) the logprobs come from the same server as every other call.
  On OpenRouter (``api``) its hosts differ from the others': the fp8 hosts
  the belief model and the other baselines are pinned to return no
  logprobs, so P(True) is pinned to the host that returns the model's raw
  distribution (``utils.models.LOGPROB_OPENROUTER_PROVIDER``: qwen3.8-27b
  -> Reka, fp8, no fallback; qwen3.6-27b -> Reka, which does not state its
  precision there).  An OpenRouter
  LLM without such a pin cannot run the method.
* The model's own reasoning is off (``enable_thinking`` false) and decoding
  greedy (temperature 0), as for every belief model call
  (``shared.baseline``): the first content token is the verdict.  The
  logprobs do not depend on the temperature on a host that returns the
  model's raw logprobs (vLLM's default); Reka does not state which it
  returns.  The temperature only picks the reply's tokens, which matters
  when the first position has no True or False candidate.
* A prompt past the host's context window is saved with ``error`` and no
  score; a reply without logprobs (a host fault) and any other error are
  not saved, and the next uq stage runs the query again.

Its line of ``uq/p_true/{model}/queries.jsonl`` (``utils.run_files.uq``), schema_version 4::

    {"query_id": "q1",
     "meta": {"tool_steps": 13, "prompt_chars": 61234,
              "tokens": {"input_tokens": 11034, "output_tokens": 2, "total_tokens": 11036, "num_calls": 1}},
     "final": {"confidence": 0.83, "parsed": true, "finish_reason": "stop", "error": null,
               "token_position": 0, "true_mass": 0.71, "false_mass": 0.146}}

``reply`` is saved only when it was not parsed.

``confidence`` is null when the reply has no True/False token (``parsed``
false; DoG: "marked as missing") or the prompt did not fit (``error``); the
evaluation leaves such a query out and counts it.

Schema 2 (2026-12-01): τ from ``shared.tool_steps`` in K.1's fields,
nothing cut; a query without an answer is called; common final fields.
The hosts (2026-12-03: OpenRouter's Reka, before local vLLM FP8) are a
setting (``openrouter_provider``): files of other hosts are made again.
Schema 4 (2026-12-08): the summary line of ``utils.run_files.uq``; no
``answer`` or ``ideas`` (read from the trajectory).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ...base import DocsOf, Score, UQOutput, UQScorer
from ...shared.baseline import (API_REQUEST_TIMEOUT, TEMPERATURE, TrajectoryBaseline, baseline_input,
                                context_window_error, final_fields)
from ...shared.prompts import fill, read_prompt
from ...shared.saved_query import SavedQuery
from ...shared.tool_steps import steps_text
from .parse import TOP_LOGPROBS, PTrue, p_true

_PROMPTS = Path(__file__).parent / "prompts"
SYSTEM_PROMPT = read_prompt(_PROMPTS / "system.txt")
USER_TEMPLATE = read_prompt(_PROMPTS / "user.txt")

#: The template line left out when τ is empty (DoG K.1).
_REASONING_LINE = "Reasoning: {reasoning}"
#: The header of a step of τ (DoG K.1: "Step <i>:").
STEP_HEADER = "Step {i}:"

#: Output tokens of the verdict (one word is asked for).
MAX_TOKENS = 16


def build_user_prompt(question: str, reasoning: str, ideas: List[str], answer: str) -> str:
    """The user message (``prompts/user.txt``); the Reasoning line left out
    when *reasoning* is empty."""
    template = USER_TEMPLATE
    if not reasoning.strip():
        template = "\n".join(line for line in template.split("\n") if line != _REASONING_LINE)
    return fill(template, {"question": question, "reasoning": reasoning, "ideas": "\n".join(ideas),
                           "answer": answer})


class PTrueUQ(TrajectoryBaseline):
    """P(True) of the agent's answer given its trajectory (DoG K.1)."""

    name = "p_true"
    description = ("P(True) of the agent's answer given its trajectory, from the True/False token "
                   "logprobs (Kadavath et al. 2022, as adapted in DoG App. K.1); the local vLLM server, or "
                   "OpenRouter pinned to a host that returns logprobs")
    reads_uq_logprobs = True
    #: Schema 3 (2026-12-07): the committed answer also reads an ``Exact
    #: Answer:`` inside a line (``agent_answer``).
    schema_version = 4
    scores = (Score("P(True)", "p_true", "confidence", headline=True),)
    prompt_dir = _PROMPTS
    #: Its LLM on the stage's vLLM server (the GPU phase), not OpenRouter.
    uq_backend = "vllm"

    @classmethod
    def check_inputs(cls, dataset: str, split: str, data_path: Optional[str], uq_model: Optional[str],
                     options: Dict[str, Any]) -> None:
        from utils.models import LOGPROB_OPENROUTER_PROVIDER

        from ...shared.uq_llm import is_local
        super().check_inputs(dataset, split, data_path, uq_model, options)
        if not is_local(uq_model) and uq_model not in LOGPROB_OPENROUTER_PROVIDER:
            raise SystemExit(f"p_true reads token logprobs, which {uq_model} has no OpenRouter host pinned for "
                             f"(utils.models.LOGPROB_OPENROUTER_PROVIDER: {', '.join(LOGPROB_OPENROUTER_PROVIDER)}); "
                             f"the local server returns them (uq_backend: vllm in the inference config)")

    def openrouter_provider(self) -> Optional[Dict[str, Any]]:
        """The OpenRouter host that returns logprobs
        (``uq_llm.logprob_pin``); None on the local server."""
        from ...shared.uq_llm import logprob_pin
        return logprob_pin(self.call_llm())

    def settings(self) -> Dict[str, Any]:
        return {**super().settings(), "top_logprobs": TOP_LOGPROBS, "max_tokens": MAX_TOKENS}

    def new_scorer(self) -> "PTrueScorer":
        return PTrueScorer(self.call_llm(), self.openrouter_provider(), self.max_passage_tokens())


@dataclass
class PTrueCall:
    """One P(True) call (:meth:`PTrueScorer.call`).

    Attributes:
        result:        P(True) of the reply, None when it has no True/False token.
        reply:         The reply's text.
        finish_reason: The reply's finish reason.
        error:         Why there is no reply, saved (the prompt does not fit
                       the model: ``context_window_error``).
        failed:        What failed otherwise (an API error, a reply without
                       logprobs: a host fault): not saved, the next uq stage
                       runs the query again.
    """
    result: Optional[PTrue] = None
    reply: Optional[str] = None
    finish_reason: Optional[str] = None
    error: Optional[str] = None
    failed: Optional[str] = None


class PTrueScorer(UQScorer):
    """One call per query on its own client (its own token count)."""

    def __init__(self, model: str, provider: Optional[Dict[str, Any]], max_passage_tokens: Optional[int]) -> None:
        from ...shared.uq_llm import context_limit, model_request_timeout, openai_route
        # The local server or OpenRouter (pinned to *provider*), reasoning off (shared.uq_llm).
        self.client, self.model, self.extra_body = openai_route(model, provider,
                                                                    model_request_timeout(model, API_REQUEST_TIMEOUT))
        # On OpenRouter, the local server's context window (None: local).
        self.context_limit = context_limit(model)
        self.max_passage_tokens = max_passage_tokens

    def score(self, saved: SavedQuery, docs_of: Optional[DocsOf],
              progress: Callable[[str], None]) -> UQOutput:
        from utils.token_meter import TokenMeter

        meter = TokenMeter()
        given = baseline_input(saved, docs_of, self.max_passage_tokens)
        prompt = build_user_prompt(given.question, steps_text(given.steps.steps, STEP_HEADER), given.ideas,
                                   given.answer)
        meta: Dict[str, Any] = {"tool_steps": len(given.steps.steps), "prompt_chars": len(prompt)}
        final = final_fields(token_position=None, true_mass=None, false_mass=None)
        progress("P(True) call")
        call = self.call(prompt, meter)
        if call.failed:  # not saved: the next uq stage runs it again
            return UQOutput(failed=f"P(True) call: {call.failed}")
        meta["tokens"] = meter.snapshot()
        if call.error:
            final["error"] = call.error
            return UQOutput(meta=meta, final=final)
        final.update(reply=call.reply, finish_reason=call.finish_reason)
        if call.result is not None:
            final.update(confidence=call.result.confidence, parsed=True, token_position=call.result.position,
                         true_mass=call.result.true_mass, false_mass=call.result.false_mass)
        return UQOutput(meta=meta, final=final)

    def call(self, prompt: str, meter) -> PTrueCall:
        """One call with the user message *prompt* (the system prompt before
        it), its tokens recorded in *meter* (``utils.token_meter.TokenMeter``)."""
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
        try:
            max_tokens = MAX_TOKENS if self.context_limit is None else self.context_limit.fit(messages, MAX_TOKENS)
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, temperature=TEMPERATURE, max_tokens=max_tokens,
                logprobs=True, top_logprobs=TOP_LOGPROBS, extra_body=self.extra_body,
            )
        except Exception as exc:  # noqa: BLE001
            error = context_window_error(exc)
            if error is None:
                return PTrueCall(failed=f"{type(exc).__name__}: {exc}")
            return PTrueCall(error=error)
        if response.usage is not None:
            meter.record_usage(response.usage)
        else:  # a reply without usage still counts as a call
            meter.record()
        choice = response.choices[0]
        content = choice.logprobs.content if choice.logprobs is not None else None
        if not content:  # a host fault, not the model's reply: run again
            return PTrueCall(failed="the reply has no token logprobs")
        return PTrueCall(result=p_true(content), reply=choice.message.content, finish_reason=choice.finish_reason)
