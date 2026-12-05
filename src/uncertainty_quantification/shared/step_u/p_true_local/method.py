"""U_i = 1 - P(True) of the claim that step i is sound, judged on a window of
fixed size (``--step-u p_true_local``, the default).

P(True) as Kadavath et al. 2022 and DoG App. K.1 read it (the True/False
token logprobs), asked of a step instead of the final answer: the shared
step-local prompt and window (``step_u.local``), the ``p_true`` method's
call (local vLLM, or OpenRouter pinned to the host that returns logprobs;
reasoning off, greedy; ``methods.p_true.PTrueScorer``) with this function's system prompt
(``prompts/``), and each claim's P(True) read on its reply line
(``parse``).  U_obs of the step before = 1 - P(True) of its ``Documents``
claim.

Per step, besides the shared fields (``step_u.local.base``): ``reply``,
``finish_reason``, and per claim its ``token_position``, ``true_mass`` and
``false_mass`` (``step_*`` and ``documents_*``).
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from ..local import DOCUMENTS, STEP, Asked, LocalPrompts, LocalStep, LocalStepScorer
from .parse import labelled_p_true

_PROMPTS = Path(__file__).parent / "prompts"


class PTrueLocalStep(LocalStep):
    """1 - P(True) of the step's claim on a fixed window (module docstring)."""

    name = "p_true_local"
    description = ("1 - P(True) that step i is a correct and useful step, the judge reading the question, the "
                   "step before with its documents and step i (no final answer; fixed-size prompt); the same "
                   "call gives the step before's observation uncertainty (RUPA)")
    own_prompts = _PROMPTS

    @classmethod
    def check_inputs(cls, uq_model: Optional[str]) -> None:
        from uncertainty_quantification.methods.p_true.method import PTrueUQ
        PTrueUQ.check_inputs("", "", None, uq_model, {})

    def provider(self) -> Optional[Dict[str, Any]]:
        """The host that returns logprobs (``p_true``'s)."""
        from utils.models import LOGPROB_OPENROUTER_PROVIDER
        pin = LOGPROB_OPENROUTER_PROVIDER.get(self.uq_model or "")
        return dict(pin) if pin else None

    def settings(self) -> Dict[str, Any]:
        from uncertainty_quantification.methods.p_true.parse import TOP_LOGPROBS
        from uncertainty_quantification.shared.baseline import TEMPERATURE
        return {**super().settings(), "call_llm": self.uq_model, "openrouter_provider": self.provider(),
                "temperature": TEMPERATURE, "thinking": False, "top_logprobs": TOP_LOGPROBS}

    def new_scorer(self) -> "PTrueLocalScorer":
        from uncertainty_quantification.methods.p_true.method import PTrueScorer
        client = PTrueScorer(self.uq_model or "", self.provider(), self.max_passage_tokens)
        return PTrueLocalScorer(client, self.prompts(), self.max_passage_tokens, self.max_tokens)


class PTrueLocalScorer(LocalStepScorer):
    """One P(True) call per step on the ``p_true`` scorer's client."""

    def __init__(self, client, prompts: LocalPrompts, max_passage_tokens: Optional[int], max_tokens: int) -> None:
        super().__init__(prompts, max_passage_tokens)
        self.client = client
        self.max_tokens = max_tokens
        self.meter = None

    def begin(self) -> None:
        from utils.token_meter import TokenMeter
        self.meter = TokenMeter()

    def ask(self, prompt: str, labels: List[str]) -> Asked:
        call = self.client.call(prompt, self.meter, system=self.prompts.system, max_tokens=self.max_tokens)
        if call.failed:
            return Asked(failed=f"P(True) call: {call.failed}")
        if call.error:
            return Asked(error=call.error)
        read = labelled_p_true(call.logprobs, labels)
        fields: Dict[str, Any] = {"reply": call.reply, "finish_reason": call.finish_reason}
        for label, key in ((STEP, "step"), (DOCUMENTS, "documents")):
            result = read.get(label)
            fields.update({f"{key}_token_position": result.position if result else None,
                           f"{key}_true_mass": result.true_mass if result else None,
                           f"{key}_false_mass": result.false_mass if result else None})
        return Asked(values={label: (r.confidence if r else None) for label, r in read.items()}, fields=fields)

    def tokens(self) -> Optional[Dict[str, int]]:
        return self.meter.snapshot() if self.meter is not None else None
