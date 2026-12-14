"""The contract every uncertainty quantification method meets.

A method scores one finished generation of a run: it reads each query's
saved run (``shared.read_saved_query``; no agent, no retrieval) and returns
a confidence that the agent's answer is correct, with whatever records it
keeps.  The uq stage (``pipeline.uq_stage``) runs it and saves its files;
the evaluation scores them.  A method is:

* a :class:`UQMethod` subclass, registered by its ``name`` in
  ``uncertainty_quantification.UQ_METHODS``: its class attributes say what
  it needs (an LLM and the backend it runs on, the documents' text, the agent's token logprobs, a GPU
  of the job for a model of its own, the tasks it applies to), the
  schema of its files and which fields of its final line are scores
  (:class:`Score`); an instance is built per stage from a
  :class:`UQContext` and gives the settings recorded in ``run_config.json``,
  an optional batch step before the queries (``prepare``) and an optional
  server (``serve``);
* a :class:`UQScorer` per worker thread (``new_scorer``), whose ``score``
  turns one saved query into a :class:`UQOutput`.

The files (``utils.run_files.uq``): ``uq/{run}/queries.jsonl``, one line
per query (its meta, step scores and final scores), and for a query with
steps or detail fields ``uq/{run}/queries/{qid}.jsonl`` (and ``{qid}.md``,
a readable view); *run* being ``{method}/{model}`` for a method calling an
LLM and ``{method}`` for one calling none (:meth:`UQMethod.run_name`).
"""

import contextlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, ClassVar, ContextManager, Dict, List, Optional, Tuple

from .shared.saved_query import SavedQuery

#: The documents of a search iteration by id, shaped as the run's retriever
#: returns them (``shared.corpus_doc``); given to a method that reads them.
DocsOf = Callable[[List[str]], List[Dict[str, Any]]]


@dataclass(frozen=True)
class Score:
    """One score a method's final line carries, as the evaluation reads it.

    Attributes:
        label:       Its name in ``metrics.md`` (``{label} AUROC``, ``{label} PRR``, ``{label} Brier``, ``{label} ECE``).
        column:      Its per-query column (``per_query.csv``, prefixed with the run).
        field:       The final line's field holding it, in [0, 1] (see
                     ``probability``).
        headline:    The method's main score: the queries scored are those
                     with it (one per method).
        requires:    A final-line field that must be set for the score to
                     count (e.g. the belief model's ``final_score``: the
                     scorer ran); None: none.
        missing:     The value of a query without the score (counted in a
                     ``{label}: missing`` row); None: such a query is left out.
        label_field: A final-line field copied to the per-query column
                     ``{column}_label`` (e.g. the WEP of the score); None: none.
        probability: The value is a probability of a correct answer, in
                     [0, 1]: scored by AUROC, PRR, Brier and ECE; False: a
                     confidence on another scale (higher = more likely
                     correct, e.g. a log-probability), scored by AUROC and PRR
                     only (both read the ranking alone).
        tie_break:   A final-line field in [0, 1] that orders the queries
                     sharing one value of ``field`` (e.g. the belief model's
                     rule-based score under its 7-word LLM score): the score
                     is (1 - TIE_BREAK_WEIGHT) * value + TIE_BREAK_WEIGHT *
                     tie_break, the value alone when the field is not set;
                     None: no tie break.
    """
    label: str
    column: str
    field: str
    headline: bool = False
    requires: Optional[str] = None
    missing: Optional[float] = None
    label_field: Optional[str] = None
    probability: bool = True
    tie_break: Optional[str] = None


#: The weight of a score's ``tie_break`` field: small enough that it never
#: reorders two values of the score further apart than it (the closest WEP
#: probabilities differ by 0.05), so it only orders ties.
TIE_BREAK_WEIGHT = 0.01


@dataclass
class UQContext:
    """What a method of one uq stage is built from.

    Attributes:
        dataset, split: The run's dataset and file-level split.
        run_dir:        The generation's run directory.
        run_config:     Its saved ``run_config.json`` (the agent, searcher
                        and dataset sections of the generate stage).
        qrels:          Thresholded relevance judgements of the split.
        corpus_path:    The run's corpus (the documents' text by id).
        data_path:      The dataset directory.
        uq_model:       The LLM of the method's calls (its full id:
                        ``vllm/...`` on the stage's local server or
                        ``openrouter/...``), None for a method calling none.
        uq_model_name:  Its label in the run, ``{--uq-model}_{backend}``
                        (``utils.models.uq_model_label``; the run's folder;
                        the backend: ``shared.uq_llm.method_route``).
        workers:        Queries run at once (``--workers``).
        verbose:        Print each query's output.
        options:        The method-specific CLI settings (e.g. the belief
                        model's ``belief_source`` and ``max_beliefs``).
        index_dir:      The run's index directory (``--index-dir``, resolved
                        from the dataset): a method that searches again
                        rebuilds the run's retriever over it.
        gpu_ids:        The GPUs (real ids) a method may load its own models
                        on (``local_gpu_gb``): those the stage's uq model server
                        left (``pipeline.resources.plan_uq_gpus``); None: every
                        visible GPU.
    """
    dataset: str
    split: str
    run_dir: Path
    run_config: Dict[str, Any]
    qrels: Dict[str, Dict[str, int]]
    corpus_path: str
    data_path: Optional[str]
    uq_model: Optional[str]
    uq_model_name: Optional[str]
    workers: int = 1
    verbose: bool = False
    options: Dict[str, Any] = field(default_factory=dict)
    index_dir: Optional[str] = None
    gpu_ids: Optional[List[str]] = None


@dataclass
class UQOutput:
    """One query's output: its records (``utils.run_files.uq``), its
    readable view (None: none) and ``failed``: what failed for a reason
    other than the method's own reply (an API error, an exception); the
    query is then not saved and the next uq stage runs it again.

    A method calling an LLM records its usage for the query in
    ``meta["tokens"]``: ``{"input_tokens", "output_tokens", "total_tokens",
    "num_calls"}`` (the evaluation's ``cost`` group reads it for every
    method).  The final's ``reply`` is saved only when it was not parsed
    (``parsed`` false)."""
    meta: Dict[str, Any] = field(default_factory=dict)
    steps: List[Dict[str, Any]] = field(default_factory=list)
    final: Optional[Dict[str, Any]] = None
    md: Optional[str] = None
    failed: Optional[str] = None


class UQScorer(ABC):
    """Scores queries one at a time; one per worker thread (its own client)."""

    @abstractmethod
    def score(self, saved: SavedQuery, docs_of: Optional[DocsOf],
              progress: Callable[[str], None]) -> UQOutput:
        """The output of one saved query.  *docs_of* is None unless the
        method reads documents; *progress* takes a short status (the step
        being run)."""


class UQMethod(ABC):
    """An uncertainty quantification method (see the module docstring)."""

    #: Its registry name (``--uq-method``), the first part of its run name.
    name: ClassVar[str]
    #: One line for the CLI help.
    description: ClassVar[str] = ""
    #: The tasks of the datasets it applies to (``layout.DATASET_SPECS[...].task``).
    tasks: ClassVar[Tuple[str, ...]] = ("qa", "report")
    #: It calls an LLM (``--uq-model``): its runs are ``{method}/{model}``.
    uses_llm: ClassVar[bool] = True
    #: Where that LLM runs (``shared.uq_llm.method_route``): ``api``
    #: (OpenRouter, no GPU) for a few calls per query, ``vllm`` (the stage's
    #: server on the job's GPUs) for many; the other one when the model has
    #: no such route.
    uq_backend: ClassVar[str] = "api"
    #: It reads the uq model's token logprobs (an OpenRouter route needs a
    #: host returning them, ``utils.models.LOGPROB_OPENROUTER_PROVIDER``).
    reads_uq_logprobs: ClassVar[bool] = False
    #: It loads a model of its own that needs a GPU of the job (an embedder):
    #: the stage stops before any query runs when none is visible.
    needs_gpu: ClassVar[bool] = False
    #: It reads the text of the documents the agent was shown (the corpus).
    reads_documents: ClassVar[bool] = False
    #: It runs the run's agent again: on a ``vllm`` run, the agent's server
    #: gets GPUs of its own, apart from the uq model's.
    runs_agent: ClassVar[bool] = False
    #: It reads the agent's token logprobs (``logprobs/{qid}.npz``, an agent
    #: on vLLM; ``shared.agent_logprobs``): a run without them stops the
    #: stage before any query runs (``pipeline.run_plan``).
    needs_logprobs: ClassVar[bool] = False
    #: The field of a step record that numbers it (the first column of the
    #: summary's ``step_scores``).
    step_key: ClassVar[str] = "step"
    #: The step records' scores, saved as columns in the summary line
    #: (``step_scores``) and not again in the detail file.
    step_scores: ClassVar[Tuple[str, ...]] = ()
    #: The final record's large fields, saved in the query's detail file
    #: (``uq/{run}/queries/{qid}.jsonl``), not in the summary line.
    detail_fields: ClassVar[Tuple[str, ...]] = ()
    #: The schema of its output, one of its settings: a run saved with
    #: another one is run again from scratch.
    schema_version: ClassVar[int] = 1
    #: The scores of its final line (QA datasets).
    scores: ClassVar[Tuple[Score, ...]] = ()
    #: The scores the evaluation fits per run from the saved final lines and
    #: the correctness labels, out of fold (e.g. DoG's nested-CV calibrator):
    #: the method's evaluator in ``evaluation/uq/<method>/`` makes them;
    #: their ``field`` names the confidence of the finals it builds.
    calibrated_scores: ClassVar[Tuple[Score, ...]] = ()
    #: The final-line field compared with a report's nugget coverage (report
    #: datasets); None: not scored on reports.
    report_field: ClassVar[Optional[str]] = None

    def __init__(self, ctx: UQContext) -> None:
        self.ctx = ctx

    @classmethod
    def run_name(cls, uq_model_name: Optional[str]) -> str:
        """The run's name, its folder under ``uq/`` and its key in
        ``run_config.json``: ``{method}/{model}`` (*uq_model_name*: the
        model's label, ``qwen3.8_27b_api``) or ``{method}``."""
        return f"{cls.name}/{uq_model_name}" if cls.uses_llm else cls.name

    @classmethod
    def check_inputs(cls, dataset: str, split: str, data_path: Optional[str], uq_model: Optional[str],
                     options: Dict[str, Any]) -> None:
        """Stop (SystemExit) before anything runs when the method cannot run
        on the dataset with these settings; nothing by default."""

    def settings(self) -> Dict[str, Any]:
        """Its entry in ``run_config.json``'s ``uq_methods``: every setting
        that changes its output (other saved settings remove the run's files
        and run every query again).  Subclasses extend it."""
        if not self.uses_llm:
            return {"method": self.name, "schema_version": self.schema_version, "uq_model": None}
        from .shared.uq_llm import backend_of, request_record, server_record
        llm = self.ctx.uq_model or ""
        return {"method": self.name, "schema_version": self.schema_version, "uq_model": llm,
                "uq_backend": backend_of(llm), "uq_server": server_record(llm),
                "uq_request": request_record(llm)}

    def max_passage_tokens(self) -> Optional[int]:
        """The run's passage cut (its agent section): a method reading the
        documents reads the text the agent was shown."""
        return (self.ctx.run_config.get("agent") or {}).get("max_passage_tokens")

    def local_gpu_gb(self) -> float:
        """The GPU memory (GB) of the models it loads itself on a GPU of the
        job while the uq model's server runs (a sampling method's retriever):
        the server keeps that much room for them
        (``pipeline.resources.plan_uq_gpus``); 0: none (the default; a method
        with a model of its own and no LLM runs before the server starts)."""
        return 0.0

    def serve(self) -> ContextManager:
        """A context the queries run in (e.g. the run's retriever and agent
        server of a sampling method); none by default.  The uq model's
        local server is the stage's (``pipeline.uq_stage``), not a method's."""
        return contextlib.nullcontext()

    def prepare(self) -> None:
        """A setup step before any query is scored (inside ``serve``, shared
        by every worker); none by default."""

    @abstractmethod
    def new_scorer(self) -> UQScorer:
        """A scorer for one worker thread."""

    @classmethod
    def headline(cls) -> Optional[Score]:
        """Its headline score (the one with ``headline``, else the first)."""
        return next((s for s in cls.scores if s.headline), cls.scores[0] if cls.scores else None)
