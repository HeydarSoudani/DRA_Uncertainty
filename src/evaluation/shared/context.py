"""What the evaluators are built from (:class:`EvalSetup`) and what they read
when they run (:class:`EvalContext`).

Every evaluator class has the same shape (``evaluation/README.md``)::

    class XEvaluator:
        name = "..."              # its label in the timing line
        scope = GENERATION        # or UQ_RUN: once per uq run
        methods = None            # UQ_RUN: the uq methods it scores (None: every one)
        provides = None           # or the EvalContext field its raw output fills

        @classmethod
        def from_setup(cls, setup: EvalSetup) -> Optional["XEvaluator"]: ...
        def evaluate(self, ctx: EvalContext) -> GroupResult: ...
        def pending(self, ctx: EvalContext) -> int: ...   # with ``provides`` only

``from_setup`` returns None when the evaluator does not apply to the
dataset; ``evaluate`` returns an empty ``GroupResult`` when its inputs are
missing (no uq file, no answer verdicts).  An evaluator with
``provides`` also has ``pending``: how many of its verdicts are not saved
and would be judged now (no LLM call).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

#: Scopes: scored once per run (the generation), or once per uq run
#: (``uq/{run}/``: one method, and its LLM for a method calling one).
GENERATION = "generation"
UQ_RUN = "uq_run"


@dataclass
class EvalSetup:
    """The dataset side of a run, fixed before any query is scored.

    Attributes:
        spec:        The dataset's ``layout.DATASET_SPECS`` entry.
        qrels:       ``{query_id: {doc_id: grade}}`` at the run's ``min_relevance_score``.
        answers:     ``query_id -> ground-truth answer`` (QA datasets).
        answer_aliases: ``query_id -> [other accepted answer]``, of the
                     queries with several (``dataset_loaders.load_answer_aliases``).
        questions:   ``query_id -> question / request text``.
        judge_model: The LLM judge; None: ``shared.judge.DEFAULT_JUDGE_MODEL``.
        corpus_path: The corpus JSONL (the cited documents of a report).
        data_path:   The dataset directory (the nuggets of a report dataset).
        split:       The split's name in *data_path* (the nuggets file).
        entities:    ``{query_id: {entity: {doc_id}}}``, the gold entities of
                     a multi-member dataset (``retrieval.entities``); None
                     on any other dataset.
        entity_aliases: ``{entity: [alias]}``, the aliases of *entities*
                     (``retrieval.entities.load_entity_aliases``); None
                     without them (match by name only).
    """
    spec: Any
    qrels: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    answers: Optional[Dict[str, str]] = None
    answer_aliases: Optional[Dict[str, List[str]]] = None
    questions: Optional[Dict[str, str]] = None
    judge_model: Optional[str] = None
    corpus_path: Optional[Path] = None
    data_path: Optional[Path] = None
    split: Optional[str] = None
    entities: Optional[Dict[str, Dict[str, Any]]] = None
    entity_aliases: Optional[Dict[str, List[str]]] = None

    @property
    def task(self) -> str:
        """``"qa"`` or ``"report"``."""
        return self.spec.task

    @property
    def answer_eval(self) -> Optional[str]:
        """How answers are scored: ``"llm_judge"``, ``"numeric_match"`` or None."""
        return self.spec.answer_eval

    @property
    def has_accuracy(self) -> bool:
        """Answers are scored (ground-truth answers and an ``answer_eval``)."""
        return bool(self.answers) and self.answer_eval in ("llm_judge", "numeric_match")

    @property
    def has_report_eval(self) -> bool:
        """Reports are scored against nuggets (``report_eval == "argue"``)."""
        return self.spec.report_eval == "argue"

    @property
    def judge_kwargs(self) -> Dict[str, str]:
        """``{"judge_model": ...}`` when one is set, for the judged evaluators."""
        return {"judge_model": self.judge_model} if self.judge_model else {}


@dataclass
class EvalContext:
    """What an evaluator reads.

    Attributes:
        results:      ``{query_id: result}`` read back from the run's files
                      (``runner.load_run_results``).
        run_dir:      The run directory; None: no file is read or written.
        run_config:   The run's ``run_config.json`` (``{}`` without a run
                      directory); a uq run's settings: ``uq_config_of``.
        qrels:        As in :class:`EvalSetup`.
        run:          The uq run being scored (scope ``UQ_RUN``), else None.
        method:       Its method (``uncertainty_quantification.UQMethod``
                      class: its ``scores``, ``calibrated_scores``,
                      ``report_field``), else None.
        uq_files:     ``{query_id: UQQuery}`` of *run*: its summary lines
                      (meta, step scores, final; ``utils.run_files.load_uq_queries``).
        accuracy:     The raw output of the accuracy evaluator
                      (``generation/accuracy.py``): ``per_query`` records
                      with ``query_id`` and ``correct``, plus ``judge_error``,
                      ``extracted_final_answer`` and ``reasoning`` (LLM
                      judge) or ``prediction``, ``gold`` and ``exact_match``
                      (numeric match, no judge error); ``{}`` when answers
                      are not scored.  The agent's verbalized confidence is
                      not in them: it is a uq method's score, read from the
                      generation.
        report:       The raw output of the report evaluator (Auto-ARGUE
                      ``per_query`` records); ``{}`` when reports are not scored.
    """
    results: Dict[str, Dict[str, Any]]
    run_dir: Optional[Path] = None
    run_config: Dict[str, Any] = field(default_factory=dict)
    qrels: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    run: Optional[str] = None
    method: Any = None
    uq_files: Dict[str, Any] = field(default_factory=dict)
    accuracy: Dict[str, Any] = field(default_factory=dict)
    report: Dict[str, Any] = field(default_factory=dict)
    #: The step records and final details read by :meth:`uq_steps` and
    #: :meth:`uq_final_details` (per run: not copied by ``replace``).
    _uq_steps: Optional[Dict[str, List[Dict[str, Any]]]] = field(default=None, init=False, repr=False)
    _uq_final_details: Optional[Dict[str, Dict[str, Any]]] = field(default=None, init=False, repr=False)

    @property
    def finals(self) -> Dict[str, Optional[Dict[str, Any]]]:
        """``{query_id: final record}`` of *uq_files*."""
        return {q: f.final for q, f in self.uq_files.items()}

    @property
    def step_scores(self) -> Dict[str, Optional[Dict[str, List[Any]]]]:
        """``{query_id: step score columns}`` of *uq_files* (None: none)."""
        return {q: f.step_scores for q, f in self.uq_files.items()}

    def _read_details(self) -> None:
        """Read the run's detail files once (``utils.run_files.load_uq_details``)."""
        if self._uq_steps is None:
            from utils.run_files import load_uq_details
            loaded = load_uq_details(self.run_dir, self.run, self.uq_files)
            self._uq_steps = {q: steps for q, (steps, _) in loaded.items()}
            self._uq_final_details = {q: detail for q, (_, detail) in loaded.items()}

    def uq_steps(self) -> Dict[str, List[Dict[str, Any]]]:
        """``{query_id: step records}`` of *uq_files*, read from the run's
        detail files with their step scores."""
        self._read_details()
        return self._uq_steps

    def uq_final_details(self) -> Dict[str, Dict[str, Any]]:
        """``{query_id: the final's detail fields}`` of *uq_files* (``{}``
        when the detail file has no final record), read from the run's
        detail files; for the belief model, b_T's ``beliefs`` and
        ``references``."""
        self._read_details()
        return self._uq_final_details
