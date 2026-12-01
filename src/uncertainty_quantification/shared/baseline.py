"""What the post-hoc trajectory baselines share (P(True), Verb-1S, Linguistic
Hedging, DoG, CRG, Sufficient Context): one query's input, the LLM client
of their calls, their final-line fields and their method class, as DoG
(Appendix K) runs its baselines on "the identical fixed trajectory τ".

* :class:`TrajectoryBaseline`: the method class they derive from: QA
  datasets, the documents' text read (the observations of τ), the LLM of
  the calls (``call_llm``: ``--uq-model``, or a route of it) with its local
  server when it is a ``vllm/`` one, and the settings every baseline
  records (its prompts' hash among them).
* :class:`BaselineInput`: one query's input, built the same way for every
  baseline (:func:`baseline_input`): the whole question, τ as DoG's code
  records it (``tool_steps``: one step per tool call, nothing cut) and the
  agent's committed answer ("" when it gave none: the call is made all the
  same, as DoG's code makes it).
* :func:`baseline_llm`: the client of a baseline's calls, set as the belief
  model's are (an API model routed to its OpenRouter provider pin, a
  ``vllm/`` one at its local server; reasoning off), so every method runs
  the same backbone.
* :func:`final_fields` and :func:`context_window_error`: the fields every
  baseline's final line has, and the one way a prompt that does not fit
  the model is recorded (saved with ``error``, no score; any other API
  error is not saved and the next uq stage runs the query again).

Every baseline runs with the model's reasoning off (``enable_thinking``
false) and greedy decoding (temperature 0), as the belief model does.
"""

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Dict, Iterator, List, Optional

from ..base import DocsOf, UQMethod
from .agent_answer import answer_candidates
from .prompts import prompt_hash
from .saved_query import SavedQuery
from .tool_steps import ToolSteps, tool_steps

#: Decoding of every baseline call.
TEMPERATURE = 0.0
#: Seconds per API call (a reply takes about 10 s): a stalled host times
#: out and the client retries it, instead of waiting LiteLLM's default 600 s.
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


def final_fields(answer: str, **extra: Any) -> Dict[str, Any]:
    """The final line of a baseline before its call: ``confidence`` (the
    score, null without one), ``parsed`` (the reply gave a score),
    ``answer`` (the committed answer judged), ``reply``, ``finish_reason``
    (of the last call) and ``error`` (why no reply was read, e.g. a prompt
    past the context window), then the method's *extra* fields."""
    return {"confidence": None, "parsed": False, "answer": answer, "reply": None, "finish_reason": None,
            "error": None, **extra}


def context_window_error(exc: BaseException) -> Optional[str]:
    """The ``error`` of a call that raised *exc* because its prompt does not
    fit the model (saved, no score); None for any other error (not saved:
    the next uq stage runs the query again)."""
    from reasoner_component.providers.litellm_client import is_context_window_error
    if is_context_window_error(exc):
        return f"context window: {type(exc).__name__}: {str(exc)[:300]}"
    return None


def provider_pin(model: str) -> Optional[Dict[str, Any]]:
    """The OpenRouter ``provider`` routing of *model*
    (``utils.models.BELIEF_OPENROUTER_PROVIDER``: the hosts the belief
    model's calls use), None when it has none."""
    from utils.models import BELIEF_OPENROUTER_PROVIDER
    pin = BELIEF_OPENROUTER_PROVIDER.get(model)
    return dict(pin) if pin else None


def baseline_llm(model: str, api_base: Optional[str] = None):
    """The generator of a baseline's calls on *model*: a ``vllm/`` model at
    its local server *api_base*, any other through the API routed to its
    provider pin; greedy, reasoning off."""
    from reasoner_component import create_generator, disable_native_thinking

    if model.startswith("vllm/"):
        if api_base is None:
            raise RuntimeError(f"{model} is served locally: enter the method's serve() first")
        return disable_native_thinking(create_generator(model, api_base=api_base, temperature=TEMPERATURE))
    generator = create_generator(model, backend="api", temperature=TEMPERATURE)
    if pin := provider_pin(model):
        generator.set_extra_body(provider=pin)
    return disable_native_thinking(generator)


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
    #: The folder of its prompt files (their hash is a setting); None: none.
    prompt_dir: ClassVar[Optional[Path]] = None

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        #: The local server of ``call_llm`` while ``serve`` runs (``vllm/``).
        self.api_base: Optional[str] = None

    @classmethod
    def check_inputs(cls, dataset: str, split: str, data_path: Optional[str], uq_model: Optional[str],
                     options: Dict[str, Any]) -> None:
        if cls.uses_llm and not uq_model:
            raise SystemExit(f"{cls.name} needs an LLM: pass --uq-model")

    def call_llm(self) -> str:
        """The LLM of the method's calls: ``--uq-model``."""
        return self.ctx.uq_model or ""

    def serve(self):
        return self._serve()

    @contextlib.contextmanager
    def _serve(self) -> Iterator[None]:
        """A ``vllm/`` call LLM's local server, for the method's queries only
        (started after the generate stage released its GPUs); nothing for an
        API one."""
        llm = self.call_llm()
        if not llm.startswith("vllm/"):
            yield
            return
        from reasoner_component.vllm_server import require_spec, serve
        with serve(require_spec(llm)) as api_base:
            self.api_base = api_base
            try:
                yield
            finally:
                self.api_base = None

    def settings(self) -> Dict[str, Any]:
        """The method and its LLM (``uq_model``, and ``call_llm`` with its
        OpenRouter hosts), the decoding, the passage cut and the hash of its
        prompt files."""
        llm = self.call_llm()
        out = {**super().settings(), "max_passage_tokens": self.max_passage_tokens()}
        if self.uses_llm:
            out.update(call_llm=llm, openrouter_provider=provider_pin(llm), temperature=TEMPERATURE, thinking=False)
        if self.prompt_dir is not None:
            out["prompt_hash"] = prompt_hash(self.prompt_dir)
        return out
