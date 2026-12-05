"""U_i = 1 - P(True) of the agent's answer given the trajectory up to step i
(``--step-u p_true_prefix``; the ablation of the step-local functions,
``p_true_local`` and ``verbal_local``).

Not the papers' U_i: SAUP's and RUPA's is the uncertainty of the step's own
output (its token entropy), with the history left to the propagation; this
one judges the final answer, so it is not causal, holds the history itself
and its prompt grows with every step (one call per step, prompts up to the
whole τ).

P(True) is the ``p_true`` baseline (Kadavath et al. 2022 as adapted in DoG
App. K.1): its prompt files, its answer and ideas, its call (local vLLM, or
OpenRouter pinned to the host that returns logprobs; reasoning off, greedy) and its
parse of the True/False token logprobs, unchanged.  Only τ is cut: at agent
step i (``shared.agent_steps``) the Reasoning block holds

* every step before i in full (K.1's fields, ``tool_steps``: one block per
  search call with its Thought, Tool, Input and Observation), then
* step i's search calls without their Observation line: the turn as the
  agent wrote it, before its documents came back (RUPA's U_i is the token
  NLL of the turn, which the agent wrote given what came before it; the
  documents feed the next step);

at the answer step it holds the whole trajectory, so that step's prompt is
the ``p_true`` method's prompt for the query and its value 1 - that score.
That call is not made again when the run has it: a ``p_true`` run of the
same uq model whose saved settings are this function's (LLM, hosts,
decoding, prompt files, passage cut; read by ``prepare``, after the
stage's earlier methods ran) and whose
file for the query has a confidence, for the same answer and a prompt of
the same size, gives the answer step its value (``from_p_true_run`` true;
the confidence as that file holds it, to 4 decimals) and its tokens (the
query's cost is the function's either way).
The answer judged is always the agent's committed answer (the one the
uncertainty is about); "" when it gave none, the call made all the same, as
``p_true`` makes it.

Per step: ``u`` = 1 - P(True), None when the reply has no True/False token
(``parsed`` false); ``p_true``, ``parsed``, ``token_position``,
``true_mass``, ``false_mass``, ``finish_reason``, ``reply``; the prompt's
size (``prompt_chars``) and the ``tool_steps`` blocks it shows
(``shown_tool_steps``, of them ``observed_tool_steps`` with their
documents); ``from_p_true_run``.  A prompt past the model's context window
ends the query's scoring (``StepValue.error``); every later prompt is
longer.
"""

import json
from pathlib import Path

from typing import Any, Dict, List, Optional, Tuple

from uncertainty_quantification.base import DocsOf
from uncertainty_quantification.shared.baseline import TEMPERATURE, BaselineInput, baseline_input
from uncertainty_quantification.shared.prompts import prompt_hash
from uncertainty_quantification.shared.saved_query import SavedQuery
from uncertainty_quantification.shared.tool_steps import ToolStep, js_repr, js_string, steps_text

from ...agent_steps import ANSWER, AgentStep
from ..base import StepScorer, StepUncertainty, StepValue

#: The settings a ``p_true`` run must share with this function for its
#: answer-step call to be reused (both record them).
_SAME_SETTINGS = ("call_llm", "openrouter_provider", "temperature", "thinking", "top_logprobs", "max_tokens",
                  "prompt_hash", "max_passage_tokens")


def _plain(value: Any) -> Any:
    """*value* as ``run_config.json`` holds it (tuples as lists)."""
    return json.loads(json.dumps(value))


def unobserved_step_text(step: ToolStep, header: str) -> str:
    """``tool_steps.step_text`` of *step* without its Observation line."""
    lines = [header.replace("{i}", js_string(step.step))]
    if step.thought:
        lines.append(f"Thought: {step.thought}")
    lines.append(f"Tool: {js_string(step.tool)}")
    lines.append(f"Input: {js_repr(step.input)}")
    return "\n".join(lines)


def prefix_text(given: BaselineInput, step: AgentStep, header: str) -> str:
    """τ up to agent step *step* (module docstring), in K.1's fields."""
    blocks = given.steps.steps
    if step.kind == ANSWER:
        return steps_text(blocks, header)
    before = steps_text(blocks[:step.first_call], header)
    own = "\n\n".join(unobserved_step_text(s, header) for s in blocks[step.first_call:step.first_call + step.searches])
    return "\n\n".join(t for t in (before, own) if t)


class PTruePrefixStep(StepUncertainty):
    """1 - P(True) of the answer given τ up to the step (module docstring)."""

    name = "p_true_prefix"
    description = ("ablation: 1 - P(True) of the agent's final answer given the trajectory up to step i (the "
                   "p_true baseline's prompt and call, τ cut before step i's documents; the prompt grows "
                   "with every step)")
    reads_documents = True

    @classmethod
    def check_inputs(cls, uq_model: Optional[str]) -> None:
        from uncertainty_quantification.methods.p_true.method import PTrueUQ
        PTrueUQ.check_inputs("", "", None, uq_model, {})

    def settings(self) -> Dict[str, Any]:
        from uncertainty_quantification.methods.p_true.method import _PROMPTS, MAX_TOKENS
        from uncertainty_quantification.methods.p_true.parse import TOP_LOGPROBS
        from uncertainty_quantification.shared.uq_llm import logprob_pin
        return {**super().settings(), "call_llm": self.uq_model,
                "openrouter_provider": logprob_pin(self.uq_model or ""), "temperature": TEMPERATURE,
                "thinking": False, "top_logprobs": TOP_LOGPROBS, "max_tokens": MAX_TOKENS, "prompt_hash": prompt_hash(_PROMPTS),
                "prefix": "earlier steps whole, step i's calls without their documents; answer step: whole τ"}

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Found by prepare: a p_true run earlier in the stage has saved its entry then.
        self.p_true_dir: Optional[Path] = None
        self.p_true_note: Optional[str] = None

    def prepare(self) -> None:
        self.p_true_dir, self.p_true_note = self._p_true_run()

    def _p_true_run(self) -> Tuple[Optional[Path], str]:
        """The folder of the ``p_true`` run whose answer-step calls are reused
        (None when the run has none with this function's settings), and a
        line saying which."""
        from uncertainty_quantification.methods.p_true.method import PTrueUQ
        from utils.run_files import uq_dir
        from utils.run_files.run_config import read_run_config, uq_config_of

        run = PTrueUQ.run_name(self.uq_model_name)
        entry = uq_config_of(read_run_config(self.run_dir), run)
        mine = _plain(self.settings())
        if entry and all(_plain(entry.get(k)) == mine.get(k) for k in _SAME_SETTINGS):
            return uq_dir(self.run_dir, run), f"answer-step U from {run} where a query has a confidence"
        return None, f"no {run} run with the same settings: every step's U called"

    def note(self) -> Optional[str]:
        return self.p_true_note

    def new_scorer(self) -> "PTruePrefixStepScorer":
        from uncertainty_quantification.methods.p_true.method import PTrueScorer
        from uncertainty_quantification.shared.uq_llm import logprob_pin
        return PTruePrefixStepScorer(PTrueScorer(self.uq_model or "", logprob_pin(self.uq_model or ""),
                                                 self.max_passage_tokens),
                                     self.max_passage_tokens, self.p_true_dir)


class PTruePrefixStepScorer(StepScorer):
    """One P(True) call per step on the ``p_true`` scorer's client."""

    def __init__(self, client, max_passage_tokens: Optional[int], p_true_dir: Optional[Path]) -> None:
        self.client = client
        self.max_passage_tokens = max_passage_tokens
        self.p_true_dir = p_true_dir
        self.given: Optional[BaselineInput] = None
        self.qid: Optional[str] = None
        self.meter = None

    def start(self, saved: SavedQuery, steps: List[AgentStep], docs_of: Optional[DocsOf]) -> None:
        from utils.token_meter import TokenMeter
        self.given = baseline_input(saved, docs_of, self.max_passage_tokens)
        self.qid = saved.qid
        self.meter = TokenMeter()

    def saved_answer_step(self, prompt: str) -> Optional[Dict[str, Any]]:
        """The final line of the ``p_true`` run's file for the query when it
        holds this answer step's value (module docstring), its tokens added
        to the query's; None otherwise."""
        from uncertainty_quantification.methods.p_true.method import PTrueUQ
        from utils.run_files import read_uq_file

        if self.p_true_dir is None:
            return None
        meta, _, final = read_uq_file(self.p_true_dir / f"{self.qid}.jsonl")
        if (meta is None or final is None or meta.get("schema_version") != PTrueUQ.schema_version
                or final.get("error") or final.get("confidence") is None
                or final.get("answer") != self.given.answer or meta.get("prompt_chars") != len(prompt)):
            return None
        tokens = meta.get("tokens") or {}
        self.meter.record(tokens.get("input_tokens"), tokens.get("output_tokens"))    # its one call
        return final

    def value(self, step: AgentStep) -> StepValue:
        from uncertainty_quantification.methods.p_true.method import STEP_HEADER, build_user_prompt

        given = self.given
        reasoning = prefix_text(given, step, STEP_HEADER)
        prompt = build_user_prompt(given.question, reasoning, given.ideas, given.answer)
        shown = len(given.steps.steps) if step.kind == ANSWER else step.first_call + step.searches
        fields: Dict[str, Any] = {"prompt_chars": len(prompt), "shown_tool_steps": shown,
                                  "observed_tool_steps": shown if step.kind == ANSWER else step.first_call,
                                  "p_true": None, "parsed": False, "token_position": None, "true_mass": None,
                                  "false_mass": None, "finish_reason": None, "reply": None,
                                  "from_p_true_run": False}
        saved = self.saved_answer_step(prompt) if step.kind == ANSWER else None
        if saved is not None:
            fields.update({k: saved.get(k) for k in ("token_position", "true_mass", "false_mass",
                                                     "finish_reason", "reply")},
                          p_true=saved["confidence"], parsed=True, from_p_true_run=True)
            return StepValue(u=1.0 - saved["confidence"], fields=fields)
        call = self.client.call(prompt, self.meter)
        if call.failed:
            return StepValue(failed=f"P(True) call at step {step.step}: {call.failed}")
        if call.error:
            return StepValue(fields=fields, error=call.error)
        fields.update(finish_reason=call.finish_reason, reply=call.reply)
        if call.result is None:
            return StepValue(fields=fields)
        fields.update(p_true=call.result.confidence, parsed=True, token_position=call.result.position,
                      true_mass=call.result.true_mass, false_mass=call.result.false_mass)
        return StepValue(u=1.0 - call.result.confidence, fields=fields)

    def tokens(self) -> Optional[Dict[str, int]]:
        return self.meter.snapshot() if self.meter is not None else None
