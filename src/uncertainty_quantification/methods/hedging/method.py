"""Linguistic Hedging on the agent's trajectory (``--uq-method hedging``).

Paper:        Tao et al., "Revisiting Uncertainty Estimation and Calibration of
              Large Language Models", NeurIPS 2025, arXiv 2505.23854
              (judge prompt: Appendix F.2; stripping regexes: Appendix F.3).
              The judge follows Yona et al., "Can Large Language Models
              Faithfully Express Their Intrinsic Uncertainty in Words?",
              arXiv 2405.16908.
Code:         https://anonymous.4open.science/r/LLM-Calibration-Study-203D/
              (given in the paper, Appendix C; not reachable, 2026-11-30).
Adapted from: DoG, "Sniffing Out Overconfidence" (NeurIPS 2026), Appendix K.3:
              Linguistic Hedging on agent trajectories, one judge call per task.

What it does (DoG K.3).  An LLM judge reads the agent's response, detects
hedging language ("probably", "might be", ...) and gives a confidence in
[0, 1]; no logits, no training.  The response is the recorded trajectory
and the final answer:

    R(τ, a) = strip(ϕ(s_1) ... ϕ(s_T) ∥ "Final answer: " a)

with τ as DoG's code records it (``shared.tool_steps``: one step per search
call, then the ``final_answer`` step), ϕ(s_t) K.3's step format
(:func:`step_text`)::

    Step t --- Thought: <thought>
      Tool: <toolName>(<input>)
      Observation: <observation>

(K.3's verbatim block, the two-space indent included; "The Tool and
Observation fields are omitted if they are empty"; the
input printed as DoG's code prints it, ``js_repr``), and a the agent's
committed answer (``shared.committed_answer``; "" when it gave none: the
judge is called all the same, as DoG's code calls its baselines).  K.3
excludes the written reasoning trace (``reasoningTrace``, the ``final_answer``
call's ``reasoning`` argument), so that step's input is the answer only.
Its Thought is the answer turn's reasoning: DoG's code records the
``final_answer`` step with the model's reasoning before the call as its
thought, apart from the written argument; our agents have one reasoning per
turn, which ``tool_steps`` puts in the argument (``ToolSteps.reasoning_trace``).
It is where the agent commits to its answer and hedges most.  ``strip`` removes
the stated numerical confidences with Tao et al.'s F.3 regexes, as printed
(``strip``; its patterns read digits only, so "Confidence: 0.85" leaves ".85", as in
the paper; nine patterns, as DoG states).  The judge gets the question and R in Tao et al.'s F.2 prompt,
verbatim, with its four few-shot examples (``prompts/user.txt``, as the
paper's LaTeX source writes it: straight apostrophes, a blank line after
each paragraph and example;
``{Question}``, ``{Response}``), as one user message, and ends with
"Confidence score: p"; p is read with DoG's regex (``parse``).  A reply
without it has no score.

Nothing is cut: DoG states no limit for its baselines (App. M.2's limits
are its Stage-1 DAG prompt's); a prompt past the model's context window is
saved with ``error`` and no score.

Where it departs from Tao et al. and DoG, and why:
* The judge is one backbone for every baseline (``--uq-model``, the belief
  model's LLM, on local vLLM or OpenRouter with its provider pin): every
  method is compared on the same model (Tao et al.: LLaMA-4-Maverick; DoG:
  the agent's own model).
* Reasoning off and greedy decoding (temperature 0), as for every belief
  model call; neither paper states its decoding.
* An API error other than the context window is not a missing score: the
  query is not saved and the next uq stage runs it again (DoG: missing), as
  for every uq method.

Its line of ``uq/hedging/{model}/queries.jsonl`` (``utils.run_files.uq``), schema_version 6::

    {"query_id": "q1",
     "meta": {"tool_steps": 13, "prompt_chars": 61234,
              "tokens": {"input_tokens": 11034, "output_tokens": 8, "total_tokens": 11042, "num_calls": 1}},
     "final": {"confidence": 0.8, "parsed": true, "finish_reason": "stop", "error": null,
               "confidences_stripped": 1, "leaked_confidence": false}}

``reply`` is saved only when it was not parsed.

``confidence`` is null when the reply states none (``parsed`` false) or the
prompt did not fit (``error``); the evaluation leaves such a query out and
counts it (DoG: "dropped during evaluation").
``confidences_stripped`` counts the expressions the regexes removed;
``leaked_confidence`` is true when a stated confidence is still in R after
them (read by the verbalized_confidence method's reader, ``verbalized_confidence.verbalized_confidence``).

Schema 2 (2026-12-01): τ from ``shared.tool_steps`` in K.3's ϕ, nothing
cut; a query without an answer is judged; common final fields.
Schema 3 (2026-12-03): the answer turn's reasoning is the ``final_answer``
step's Thought (it was left out); the ninth stripping regex (``strip``).
Schema 4 (2026-12-07): ϕ's Tool and Observation lines indented two spaces
(K.3's verbatim block); the F.2 prompt as its LaTeX source (straight
apostrophes, blank lines).
Schema 6 (2026-12-08): the summary line of ``utils.run_files.uq``, no
``answer``.
"""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ...base import DocsOf, Score, UQOutput, UQScorer
from ...shared.baseline import (API_REQUEST_TIMEOUT, TrajectoryBaseline, baseline_input, baseline_llm,
                                context_window_error, final_fields, last_finish_reason, usage_since)
from ...shared.prompts import fill, read_prompt
from ...shared.saved_query import SavedQuery
from ...shared.uq_llm import request_timeout
from ...shared.tool_steps import FINAL_ANSWER_TOOL, ToolStep, js_repr, js_string, observation_text
from ..verbalized_confidence.confidence import verbalized_confidence
from .parse import judge_confidence
from .strip import strip_confidences

_PROMPTS = Path(__file__).parent / "prompts"
#: Tao et al. F.2, verbatim.
JUDGE_TEMPLATE = read_prompt(_PROMPTS / "user.txt")

#: Output tokens of the judge's reply: one line is asked for, but the judge
#: writes an explanation first (150-170 tokens on qwen3.6-27b, 2026-12-01;
#: the cap leaves room for a longer one on another backbone, e.g.
#: qwen3.8-27b); a cut reply would lose its score line.
MAX_TOKENS = 1024

#: What precedes the answer in R (DoG K.3: "Final answer: " a).
FINAL_ANSWER_PREFIX = "Final answer: "


def step_text(step: ToolStep) -> str:
    """ϕ(s_t) (DoG K.3).  The ``final_answer`` step: its input without the
    ``reasoning`` argument (K.3 excludes the reasoning trace), that
    reasoning as its Thought (DoG's code records the answer turn's
    reasoning as the step's thought; module docstring)."""
    tool_input, thought = step.input, step.thought
    if step.tool == FINAL_ANSWER_TOOL:
        tool_input = {k: v for k, v in step.input.items() if k != "reasoning"}
        thought = (step.input.get("reasoning") or "").strip() or None
    lines = [f"Step {js_string(step.step)} --- Thought: {thought or ''}"]
    if step.tool:
        lines.append(f"  Tool: {step.tool}({js_repr(tool_input)})")
    observation = observation_text(step.observation)
    if observation:
        lines.append(f"  Observation: {observation}")
    return "\n".join(lines)


def build_response(steps: List[ToolStep], answer: str) -> str:
    """R(τ, a) before stripping: the steps, then the final answer."""
    return "\n\n".join([step_text(s) for s in steps] + [FINAL_ANSWER_PREFIX + answer])


def build_judge_prompt(question: str, response: str) -> str:
    """The judge's user message (``prompts/user.txt``)."""
    return fill(JUDGE_TEMPLATE, {"Question": question, "Response": response})


class HedgingUQ(TrajectoryBaseline):
    """The hedging judge's confidence in the agent's response (DoG K.3)."""

    name = "hedging"
    description = ("an LLM judge's confidence from the hedging language of the agent's trajectory and answer, "
                   "stated confidences removed (Tao et al. 2025 linguistic hedging, as adapted in DoG App. K.3)")
    #: Schema 5 (2026-12-07): the committed answer also reads an ``Exact
    #: Answer:`` inside a line (``agent_answer``).
    schema_version = 6
    scores = (Score("Hedging", "hedging", "confidence", headline=True),)
    prompt_dir = _PROMPTS
    #: Its LLM on the stage's vLLM server (the GPU phase), not OpenRouter.
    uq_backend = "vllm"

    def settings(self) -> Dict[str, Any]:
        return {**super().settings(), "max_tokens": MAX_TOKENS}

    def new_scorer(self) -> "HedgingScorer":
        return HedgingScorer(baseline_llm(self.call_llm()), self.max_passage_tokens())


class HedgingScorer(UQScorer):
    """One judge call per query on its own generator (its own token count)."""

    def __init__(self, llm, max_passage_tokens: Optional[int]) -> None:
        self.llm = llm
        self.max_passage_tokens = max_passage_tokens

    def score(self, saved: SavedQuery, docs_of: Optional[DocsOf],
              progress: Callable[[str], None]) -> UQOutput:
        given = baseline_input(saved, docs_of, self.max_passage_tokens)
        response, stripped = strip_confidences(build_response(given.steps.steps, given.answer))
        prompt = build_judge_prompt(given.question, response)
        meta: Dict[str, Any] = {"tool_steps": len(given.steps.steps), "prompt_chars": len(prompt)}
        final = final_fields(confidences_stripped=stripped,
                             leaked_confidence=verbalized_confidence(response) is not None)
        before = self.llm.token_meter.snapshot()
        progress("hedging judge call")
        try:
            reply = self.llm.complete([{"role": "user", "content": prompt}], max_tokens=MAX_TOKENS,
                                      request_timeout=request_timeout(self.llm, API_REQUEST_TIMEOUT))
        except Exception as exc:  # noqa: BLE001
            error = context_window_error(exc)
            if error is None:  # not saved: the next uq stage runs it again
                return UQOutput(failed=f"hedging judge call: {type(exc).__name__}: {exc}")
            final["error"] = error
        else:
            confidence = judge_confidence(reply)
            final.update(confidence=confidence, parsed=confidence is not None, reply=reply,
                         finish_reason=last_finish_reason(self.llm))
        meta["tokens"] = usage_since(self.llm, before)
        return UQOutput(meta=meta, final=final)
