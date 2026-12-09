"""What the post-hoc trajectory baselines share (P(True), Verb-1S, Linguistic
Hedging, DoG, CRG, Sufficient Context): one query's input, the LLM client
of their calls, their final-line fields and their method class, as DoG
(Appendix K) runs its baselines on "the identical fixed trajectory τ".

* :class:`TrajectoryBaseline`: the method class they derive from: QA
  datasets, the documents' text read (the observations of τ), the LLM of
  the calls (``call_llm``: ``--uq-model`` on the method's backend, ``uq_llm.method_route``) and the
  settings every baseline records (its prompts' hash among them).
* :class:`BaselineInput`: one query's input, built the same way for every
  baseline (:func:`baseline_input`): the whole question, τ as DoG's code
  records it (``tool_steps``: one step per tool call, nothing cut) and the
  agent's committed answer ("" when it gave none: the call is made all the
  same, as DoG's code makes it).
* :func:`baseline_llm`: the client of a baseline's calls, set as the belief
  model's calls are (``shared.uq_llm``: the uq stage's local vLLM server,
  or OpenRouter routed to its provider pin; reasoning off), so every method
  runs the same backbone on the same hosts.  P(True) is the one exception
  to the pin on OpenRouter: it reads token logprobs, which the pinned hosts
  do not return (``methods.p_true``); the local server returns them.
* :func:`final_fields` and :func:`context_window_error`: the fields every
  baseline's final line has, and the one way a prompt that does not fit
  the model is recorded (saved with ``error``, no score; any other API
  error is not saved and the next uq stage runs the query again).

Every baseline runs with the model's reasoning off (``enable_thinking``
false) and greedy decoding (temperature 0), as the belief model does.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional

from ..base import DocsOf, UQMethod
from .agent_answer import answer_candidates
from .prompts import prompt_hash
from .saved_query import SavedQuery
from .tool_steps import ToolSteps, tool_steps

#: Decoding of every baseline call.
TEMPERATURE = 0.0
#: Seconds per API call (a reply takes about 10 s): a stalled host times
#: out and the client retries it, instead of waiting LiteLLM's default 600 s.
#: Calls on the local server wait ``uq_llm.LOCAL_REQUEST_TIMEOUT``
#: (``uq_llm.request_timeout``).
API_REQUEST_TIMEOUT = 180.0


@dataclass
class BaselineInput:
    """One query as a baseline reads it.

    Attributes:
        question: The whole question.
        steps:    τ as DoG's code records it (``tool_steps``).
        answer:   The agent's committed answer ("" when it gave none).
        ideas:    The unique committed answers of τ (``answer_candidates``).
    """
    question: str
    steps: ToolSteps
    answer: str
    ideas: List[str]


def baseline_input(saved: SavedQuery, docs_of: Optional[DocsOf], max_passage_tokens: Optional[int]) -> BaselineInput:
    """The input of one saved query."""
    steps = tool_steps(saved, docs_of, max_passage_tokens)
    return BaselineInput(question=saved.question, steps=steps, answer=steps.answer, ideas=answer_candidates(saved))


def final_fields(**extra: Any) -> Dict[str, Any]:
    """The final line of a baseline before its call: ``confidence`` (the
    score, null without one), ``parsed`` (the reply gave a score),
    ``reply`` (saved only when not parsed, ``utils.run_files.uq``),
    ``finish_reason`` (of the last call) and ``error`` (why no reply was
    read, e.g. a prompt past the context window), then the method's *extra*
    fields."""
    return {"confidence": None, "parsed": False, "reply": None, "finish_reason": None, "error": None, **extra}


def context_window_error(exc: BaseException) -> Optional[str]:
    """The ``error`` of a call that raised *exc* because its prompt does not
    fit the model (saved, no score); None for any other error (not saved:
    the next uq stage runs the query again)."""
    from reasoner_component.providers.litellm_client import is_context_window_error
    if is_context_window_error(exc):
        return f"context window: {type(exc).__name__}: {str(exc)[:300]}"
    return None


_PRECISION_PIN = object()


def baseline_llm(model: str, provider: Any = _PRECISION_PIN):
    """The generator of a baseline's calls on the uq model *model* (its full
    id: the local server or OpenRouter, routed to *provider*, by default its
    precision pin; ``shared.uq_llm``); greedy, reasoning off."""
    from .uq_llm import precision_pin, uq_generator
    if provider is _PRECISION_PIN:
        provider = precision_pin(model)
    return uq_generator(model, provider=provider, temperature=TEMPERATURE)


def last_finish_reason(llm) -> Optional[str]:
    """The finish reason of *llm*'s last reply (None when its backend does
    not record one)."""
    return getattr(llm, "last_finish_reason", None)


def usage_since(llm, before: Dict[str, int]) -> Dict[str, int]:
    """The tokens *llm* used since the snapshot *before* (``meta["tokens"]``)."""
    after = llm.token_meter.snapshot()
    return {key: after[key] - before.get(key, 0) for key in after}


class TrajectoryBaseline(UQMethod):
    """A post-hoc baseline on the trajectory (module docstring)."""

    tasks = ("qa",)
    reads_documents = True
    #: Its LLM on the stage's vLLM server (the GPU phase), not OpenRouter.
    uq_backend = "vllm"
    #: The folder of its prompt files (their hash is a setting); None: none.
    prompt_dir: ClassVar[Optional[Path]] = None

    @classmethod
    def check_inputs(cls, dataset: str, split: str, data_path: Optional[str], uq_model: Optional[str],
                     options: Dict[str, Any]) -> None:
        if not cls.uses_llm:
            return
        if not uq_model:
            raise SystemExit(f"{cls.name} needs an LLM: pass --uq-model")
        from .uq_llm import check_api_key
        check_api_key(uq_model, cls.name)

    def call_llm(self) -> str:
        """The LLM of the method's calls: ``--uq-model``."""
        return self.ctx.uq_model or ""

    def openrouter_provider(self) -> Optional[Dict[str, Any]]:
        """The OpenRouter hosts of the method's calls: the belief model's
        pin (``uq_llm.precision_pin``); a method may route elsewhere.  None
        on the local server."""
        from .uq_llm import precision_pin
        return precision_pin(self.call_llm())

    def settings(self) -> Dict[str, Any]:
        """The method and its LLM (``uq_model``, and ``call_llm`` with its
        OpenRouter hosts), the decoding, the passage cut and the hash of its
        prompt files."""
        llm = self.call_llm()
        out = {**super().settings(), "max_passage_tokens": self.max_passage_tokens()}
        if self.uses_llm:
            out.update(call_llm=llm, openrouter_provider=self.openrouter_provider(), temperature=TEMPERATURE,
                       thinking=False)
        if self.prompt_dir is not None:
            out["prompt_hash"] = prompt_hash(self.prompt_dir)
        return out
