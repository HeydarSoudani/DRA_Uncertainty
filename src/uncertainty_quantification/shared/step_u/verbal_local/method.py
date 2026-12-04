"""U_i = 1 - the probability the judge states that step i is sound, on a
window of fixed size (``--step-u verbal_local``).

Verbalized confidence (Tian et al. 2023, "Just Ask for Calibration"): the
judge writes the probability that each claim is true.  The shared
step-local prompt and window (``step_u.local``) with this function's
instruction and reply lines (``prompts/``), on the client every
trajectory baseline calls (``shared.baseline.baseline_llm``: the belief
model's OpenRouter hosts, reasoning off, greedy); no logprobs needed.  U_obs
of the step before = 1 - its ``Documents`` probability.

Per step, besides the shared fields (``step_u.local.base``): ``reply`` and
``finish_reason``.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from ..local import Asked, LocalPrompts, LocalStep, LocalStepScorer
from .parse import labelled_probabilities

_PROMPTS = Path(__file__).parent / "prompts"


class VerbalLocalStep(LocalStep):
    """1 - the stated probability of the step's claim (module docstring)."""

    name = "verbal_local"
    description = ("1 - the probability the judge states that step i is a correct and useful step, on the same "
                   "window and claims as p_true_local (no logprobs)")
    own_prompts = _PROMPTS

    @classmethod
    def check_inputs(cls, uq_model: Optional[str]) -> None:
        import os
        if not uq_model:
            raise SystemExit(f"--step-u {cls.name} needs an LLM: pass --uq-model")
        if uq_model.startswith("vllm/"):
            raise SystemExit(f"--step-u {cls.name} runs on OpenRouter, as every baseline: {uq_model} is a local "
                             f"vLLM model")
        if not os.getenv("OPENROUTER_API_KEY"):
            raise SystemExit(f"--step-u {cls.name} calls OpenRouter: OPENROUTER_API_KEY is not set")

    def settings(self) -> Dict[str, Any]:
        from uncertainty_quantification.shared.baseline import TEMPERATURE, provider_pin
        return {**super().settings(), "call_llm": self.uq_model,
                "openrouter_provider": provider_pin(self.uq_model or ""), "temperature": TEMPERATURE,
                "thinking": False}

    def new_scorer(self) -> "VerbalLocalScorer":
        from uncertainty_quantification.shared.baseline import baseline_llm
        return VerbalLocalScorer(baseline_llm(self.uq_model or ""), self.prompts(), self.max_passage_tokens,
                                 self.max_tokens)


class VerbalLocalScorer(LocalStepScorer):
    """One call per step on its own generator (its own token count)."""

    def __init__(self, llm, prompts: LocalPrompts, max_passage_tokens: Optional[int], max_tokens: int) -> None:
        super().__init__(prompts, max_passage_tokens)
        self.llm = llm
        self.max_tokens = max_tokens
        self.before: Dict[str, int] = {}

    def begin(self) -> None:
        self.before = self.llm.token_meter.snapshot()

    def ask(self, prompt: str, labels: List[str]) -> Asked:
        from uncertainty_quantification.shared.baseline import (API_REQUEST_TIMEOUT, context_window_error,
                                                                last_finish_reason)
        messages = [{"role": "system", "content": self.prompts.system}, {"role": "user", "content": prompt}]
        try:
            reply = self.llm.complete(messages, max_tokens=self.max_tokens, request_timeout=API_REQUEST_TIMEOUT)
        except Exception as exc:  # noqa: BLE001
            error = context_window_error(exc)
            if error is None:
                return Asked(failed=f"verbal call: {type(exc).__name__}: {exc}")
            return Asked(error=error)
        return Asked(values=labelled_probabilities(reply, labels),
                     fields={"reply": reply, "finish_reason": last_finish_reason(self.llm)})

    def tokens(self) -> Optional[Dict[str, int]]:
        from uncertainty_quantification.shared.baseline import usage_since
        return usage_since(self.llm, self.before)
