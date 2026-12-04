"""What the step-local U functions share (``p_true_local``,
``verbal_local``): one judge call per agent step on a fixed-size window,
two claims in it, and their values as U_i and U_obs.

SAUP's and RUPA's U_i is the uncertainty of the step's own output (the
agent's token entropy of its thought and action, given the history); the
history's effect is the propagation's (RUPA's H_t, SAUP's weights).  The
agents here are behind APIs, without token logprobs, so a judge LLM
(``--uq-model``) reads the step instead, on a window of fixed size
(``window``: the question, the step before with its documents, step t
without its documents) and nothing from after step t.  The call asks for
two claims (``prompts/``):

* ``Documents`` (when the step before returned a document): its documents
  hold what its searches asked for; U_obs of the step before =
  1 - its value (RUPA's observation uncertainty, ``methods.rupa``);
* ``Step``: step t is a correct and useful step toward answering the
  question (at the answer turn: its answer is correct); U_i = 1 - its
  value.

``Documents`` comes first, in time order.  So every step has one call,
every step's documents are judged by the next step's call (the last
search step's by the answer turn's), and a prompt never grows with t.

A function gives the value of a claim (:meth:`LocalStepScorer.ask`): the
P(True) of its True/False answer token (``p_true_local``) or the
probability its reply states (``verbal_local``).  Its prompts are the
shared ones (``prompts/``: the user template, the step blocks, the claims)
and its own (``system.txt``, ``instruction.txt``: how to answer,
``reply_line.txt``: one reply line per claim).

Per step line: ``u``, ``u_obs`` (``step_u.base``), ``p_step``,
``p_documents`` (the claims' values; None when not asked or not read),
``asked_documents``, ``shown_documents``, ``prompt_chars`` and the
function's fields (its reply among them).  A step whose ``Step`` value is
not read has no U (the query is then not scored, as for ``p_true``); a
prompt past the model's window ends the query's U (``StepValue.error``).
"""

from abc import abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, Tuple

from ....base import DocsOf
from ...agent_steps import AgentStep
from ...prompts import fill, prompt_hash, read_prompt
from ...saved_query import SavedQuery
from ..base import StepScorer, StepUncertainty, StepValue
from .window import WINDOW, StepWindow, step_window

#: The shared prompt files.
SHARED_PROMPTS = Path(__file__).parent / "prompts"
#: The claims' labels (the reply's line keys).
DOCUMENTS = "Documents"
STEP = "Step"


@dataclass(frozen=True)
class LocalPrompts:
    """The prompt files of one function: the shared ones and its own."""
    user: str
    previous_step: str
    current_step: str
    claim_documents: str
    claim_step: str
    claim_answer: str
    system: str
    instruction: str
    reply_line: str

    @classmethod
    def read(cls, own: Path) -> "LocalPrompts":
        shared = {name: read_prompt(SHARED_PROMPTS / f"{name}.txt")
                  for name in ("user", "previous_step", "current_step", "claim_documents", "claim_step",
                               "claim_answer")}
        mine = {name: read_prompt(own / f"{name}.txt") for name in ("system", "instruction", "reply_line")}
        return cls(**shared, **mine)


def build_prompt(prompts: LocalPrompts, question: str, window: StepWindow) -> Tuple[str, List[str]]:
    """The user message at one step and the labels of its claims, in order."""
    blocks = []
    if window.previous is not None:
        blocks.append(fill(prompts.previous_step, {"text": window.previous}))
    blocks.append(fill(prompts.current_step, {"text": window.current}))
    claims, labels = [], []
    if window.previous_has_documents:
        claims.append(prompts.claim_documents)
        labels.append(DOCUMENTS)
    claims.append(prompts.claim_answer if window.is_answer else prompts.claim_step)
    labels.append(STEP)
    reply_lines = [fill(prompts.reply_line, {"label": label}) for label in labels]
    prompt = fill(prompts.user, {"question": question, "steps": "\n\n".join(blocks),
                                 "instruction": prompts.instruction, "claims": "\n".join(claims),
                                 "reply_lines": "\n".join(reply_lines)})
    return prompt, labels


@dataclass
class Asked:
    """One judge call's reading (:meth:`LocalStepScorer.ask`).

    Attributes:
        values: Per label asked, the value of its claim in [0, 1] (the
                probability it is true), None when not read.
        fields: The function's own step fields (its reply among them).
        error:  Why there is no reply, saved (the prompt does not fit the
                model): ends the query's U.
        failed: What failed otherwise (an API error): the query is not
                saved, the next uq stage runs it again.
    """
    values: Dict[str, Optional[float]] = field(default_factory=dict)
    fields: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    failed: Optional[str] = None


class LocalStep(StepUncertainty):
    """A step-local U function (module docstring)."""

    reads_documents = True
    observes_documents = True
    #: The folder of its own prompt files.
    own_prompts: ClassVar[Path]
    #: Output tokens of a reply (two short lines are asked for).
    max_tokens: ClassVar[int] = 32

    def prompts(self) -> LocalPrompts:
        return LocalPrompts.read(self.own_prompts)

    def settings(self) -> Dict[str, Any]:
        """Its window, reply length and prompts (both folders' hash)."""
        return {**super().settings(), "window": f"k={WINDOW}: the step before with its documents, step i without "
                                                "its documents; claims Documents (the step before) and Step",
                "max_tokens": self.max_tokens,
                "prompt_hash": f"{prompt_hash(SHARED_PROMPTS)}+{prompt_hash(self.own_prompts)}"}


class LocalStepScorer(StepScorer):
    """One judge call per step of one query at a time (module docstring)."""

    observes_documents = True

    def __init__(self, prompts: LocalPrompts, max_passage_tokens: Optional[int]) -> None:
        self.prompts = prompts
        self.max_passage_tokens = max_passage_tokens
        self.saved: Optional[SavedQuery] = None
        self.steps: List[AgentStep] = []
        self.docs_of: Optional[DocsOf] = None

    def start(self, saved: SavedQuery, steps: List[AgentStep], docs_of: Optional[DocsOf]) -> None:
        self.saved, self.steps, self.docs_of = saved, steps, docs_of
        self.begin()

    @abstractmethod
    def begin(self) -> None:
        """Start counting the query's LLM usage."""

    @abstractmethod
    def ask(self, prompt: str, labels: List[str]) -> Asked:
        """One call with the user message *prompt*, its claims *labels*."""

    def value(self, step: AgentStep) -> StepValue:
        window = step_window(self.saved, self.steps, step, self.docs_of, self.max_passage_tokens)
        prompt, labels = build_prompt(self.prompts, self.saved.question, window)
        fields: Dict[str, Any] = {"p_step": None, "p_documents": None,
                                  "asked_documents": DOCUMENTS in labels,
                                  "shown_documents": window.shown_documents, "prompt_chars": len(prompt)}
        asked = self.ask(prompt, labels)
        if asked.failed:
            return StepValue(failed=f"judge call at step {step.step}: {asked.failed}")
        fields.update(asked.fields)
        if asked.error:
            return StepValue(fields=fields, error=asked.error)
        p_step, p_documents = asked.values.get(STEP), asked.values.get(DOCUMENTS)
        fields.update(p_step=p_step, p_documents=p_documents)
        return StepValue(u=None if p_step is None else 1.0 - p_step,
                         u_obs=None if p_documents is None else 1.0 - p_documents, fields=fields)
