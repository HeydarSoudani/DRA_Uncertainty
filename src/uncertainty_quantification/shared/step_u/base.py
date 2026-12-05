"""The contract of a step uncertainty function: U_i, the uncertainty of the
agent at its step i (``shared.agent_steps``), in [0, 1], higher = more
uncertain.

A function is a :class:`StepUncertainty` subclass, registered by its
``name`` in ``step_u.STEP_U_FUNCTIONS``.  A propagation method (``rupa``,
``saup``) builds the one of ``--step-u`` per stage from the uq model, the
run's passage cut and the run directory (a function may read another uq
run's files there); it gives the settings recorded in
``run_config.json`` (in the method's) and a
:class:`StepScorer` per worker thread, which scores one query's steps in
order: :meth:`StepScorer.start` once per query, then
:meth:`StepScorer.value` per step (:func:`step_uncertainties` runs that
loop for a method).

A function may also judge the documents an agent step returned
(``observes_documents``): its call at step i then gives U_obs of step
i - 1, the uncertainty that step i - 1's documents hold what its searches
asked for (``StepValue.u_obs``), which RUPA reads as the step's
observation uncertainty (``methods.rupa``); SAUP does not read it.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, List, Optional

from ...base import DocsOf
from ..agent_steps import AgentStep
from ..saved_query import SavedQuery


@dataclass
class StepValue:
    """U at one step.

    Attributes:
        u:      U_i in [0, 1], None when the step has no value (e.g. a reply
                without a True/False token).
        u_obs:  U_obs of the step before (module docstring), in [0, 1];
                None when not asked or not read.
        fields: What the step line records besides ``u`` (the function's
                own fields).
        error:  Why the step has no value and no later step can have one,
                saved (e.g. its prompt does not fit the model): the query's
                later steps are not scored.
        failed: What failed otherwise (an API error): the query is not
                saved, and the next uq stage runs it again.
    """
    u: Optional[float] = None
    u_obs: Optional[float] = None
    fields: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    failed: Optional[str] = None


class StepScorer(ABC):
    """Scores the steps of one query at a time (one per worker thread)."""

    #: Its values give U_obs of the step before (module docstring).
    observes_documents: ClassVar[bool] = False

    @abstractmethod
    def start(self, saved: SavedQuery, steps: List[AgentStep], docs_of: Optional[DocsOf]) -> None:
        """Begin a query: its saved run, its agent steps and the documents'
        text (None unless the function reads documents)."""

    @abstractmethod
    def value(self, step: AgentStep) -> StepValue:
        """U at *step* of the query begun with :meth:`start`."""

    def tokens(self) -> Optional[Dict[str, int]]:
        """The LLM usage since :meth:`start` (``UQOutput.meta["tokens"]``),
        None for a function calling no LLM."""
        return None


class StepUncertainty(ABC):
    """A step uncertainty function (module docstring)."""

    #: Its registry name (``--step-u``).
    name: ClassVar[str]
    #: One line for the CLI help.
    description: ClassVar[str] = ""
    #: It reads the text of the documents the agent was shown.
    reads_documents: ClassVar[bool] = True
    #: It gives U_obs of each step's documents (module docstring).
    observes_documents: ClassVar[bool] = False

    def __init__(self, uq_model: Optional[str], uq_model_name: Optional[str], max_passage_tokens: Optional[int],
                 run_dir: Path) -> None:
        self.uq_model = uq_model
        self.uq_model_name = uq_model_name
        self.max_passage_tokens = max_passage_tokens
        self.run_dir = run_dir

    def prepare(self) -> None:
        """A setup step before the queries, after the stage's earlier methods
        ran (e.g. find another uq run's files it reuses); none by default."""

    def note(self) -> Optional[str]:
        """A line for the stage's log once before the queries, after
        :meth:`prepare` (e.g. what it reuses); None by default."""
        return None

    @classmethod
    def check_inputs(cls, uq_model: Optional[str]) -> None:
        """Stop (SystemExit) before anything runs when it cannot run with
        *uq_model*; nothing by default."""

    def settings(self) -> Dict[str, Any]:
        """Every setting that changes its values (``run_config.json``)."""
        return {"u_function": self.name, "max_passage_tokens": self.max_passage_tokens}

    @abstractmethod
    def new_scorer(self) -> StepScorer:
        """A scorer for one worker thread."""


@dataclass
class StepUs:
    """U at every step of one query (:func:`step_uncertainties`).

    Attributes:
        lines:  One step line per step scored, in order: ``step``, ``kind``,
                ``searches``, ``u`` (and ``u_obs`` for a function that
                observes documents) and the function's own fields.
        u:      U per agent step, None where a step has none.
        u_obs:  U_obs per agent step (None where a step has none: its
                documents empty, its value unread, or no later call), for
                a function that observes documents; None otherwise.
        error:  Why the query has no U at some step, saved (``step k: ...``
                for a step that ended the query's U, ``no U at steps [..]``
                for steps without a value); None when every step has one.
        failed: What failed otherwise (an API error): the query is not
                saved; nothing else is set.
        tokens: The function's LLM usage for the query (None: no LLM).
    """
    lines: List[Dict[str, Any]] = field(default_factory=list)
    u: List[Optional[float]] = field(default_factory=list)
    u_obs: Optional[List[Optional[float]]] = None
    error: Optional[str] = None
    failed: Optional[str] = None
    tokens: Optional[Dict[str, int]] = None


def step_uncertainties(scorer: StepScorer, function: str, saved: SavedQuery, steps: List[AgentStep],
                       docs_of: Optional[DocsOf], progress: Callable[[str], None]) -> StepUs:
    """U of every agent step of *saved* in order, on *scorer* (of the U
    function named *function*): a step whose value ends the query's U
    (``StepValue.error``) stops the loop; a failed call returns at once.
    A value's U_obs goes to the step before (its line's ``u_obs``)."""
    scorer.start(saved, steps, docs_of)
    observes = scorer.observes_documents
    out = StepUs(u=[None] * len(steps), u_obs=[None] * len(steps) if observes else None)
    for step in steps:
        progress(f"U ({function}) step {step.step}/{len(steps)}")
        value = scorer.value(step)
        if value.failed:
            return StepUs(failed=value.failed)
        line = {"step": step.step, "kind": step.kind, "searches": step.searches, "u": value.u}
        if observes:
            line["u_obs"] = None
            if value.u_obs is not None and step.step > 1:
                out.u_obs[step.step - 2] = value.u_obs
                out.lines[step.step - 2]["u_obs"] = value.u_obs
        out.lines.append({**line, **value.fields})
        if value.error:
            out.error = f"step {step.step}: {value.error}"
            break
        out.u[step.step - 1] = value.u
    if out.error is None and any(v is None for v in out.u):
        out.error = f"no U at steps {[i + 1 for i, v in enumerate(out.u) if v is None]}"
    out.tokens = scorer.tokens()
    return out
