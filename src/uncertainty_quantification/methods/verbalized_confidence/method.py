"""The agent's own verbalized confidence as an uncertainty quantification method
(``--uq-method verbalized_confidence``): no LLM call.

Format: BrowseComp (Wei et al., arXiv 2504.12516) and BrowseComp-Plus
        (Chen et al., arXiv 2508.06600): the answer ends with
        "Explanation / Exact Answer / Confidence: {0% to 100%}"
        (``deep_research_agents.prompts.answer_prompts.OSS_FORMAT``); their
        grader LLM extracts the confidence, here a regex.
Method: verbalized confidence (Tian et al., EMNLP 2023), as the baseline
        "Verb." of Vazhentsev et al., "Bayesian Evidence Fusion for
        Uncertainty Quantification of AI Agents" (arXiv 2611.35777, App.
        B.1, B.4).

The agents whose answer format asks for it (glm, oss) end their answer with
``Confidence: <0-100>%``; :func:`confidence.verbalized_confidence` reads it from
the saved generation (``generation/{qid}.md``).  QA datasets only (a report
states none).

Where it departs from its sources, and why:
* One confidence per query, the one the answer states, stated after the
  agent's reasoning.  Vazhentsev et al. ask the agent at every step, with
  thinking disabled for reasoning models, and aggregate over the steps (the
  last step on retrieval tasks); that needs another prompt in the
  generation.  The value here is their last step's, with reasoning on.
* A missing confidence scores 0.5 (below).  BrowseComp's grader is told to
  put 100; DoG (arXiv 2612.03206, App. K.2), whose verbalized baseline is a
  separate call (``verb_1s``), excludes the query.

Records of a query (its line of ``uq/verbalized_confidence/queries.jsonl``, read back by ``utils.run_files.uq``), schema_version 2::

    line 1  {"record": "meta", "schema_version": 2, "query_id": "q1", "question": "..."}
    last    {"record": "final", "query_id": "q1", "confidence": 0.85, "stated": true}

``confidence`` is in [0, 1], null when the answer states none (no confidence
line, a tool call or narration as the final text; ``stated`` false).  The
evaluation scores such a query 0.5 (unknown, neither confident nor
unconfident), so every judged query counts, and reports how many there are.
"""

from typing import Callable, Optional

from utils.run_files.generation import read_generation

from ...base import DocsOf, Score, UQMethod, UQOutput, UQScorer
from ...shared.saved_query import SavedQuery
from .confidence import verbalized_confidence


class VerbalizedConfidenceUQ(UQMethod):
    """The confidence the agent states in its answer."""

    name = "verbalized_confidence"
    description = "the confidence the agent states in its answer (Confidence: X%); no LLM call"
    tasks = ("qa",)
    uses_llm = False
    #: Schema 2 (2026-12-07): the confidence also reads a value in
    #: brackets and after an emphasized label without a colon
    #: (``confidence``).
    schema_version = 2
    eval_min_schema = 2
    scores = (Score("Verbalized confidence", "verbalized_confidence", "confidence", headline=True, missing=0.5),)

    def new_scorer(self) -> "VerbalizedConfidenceScorer":
        return VerbalizedConfidenceScorer(self.ctx.run_dir)


class VerbalizedConfidenceScorer(UQScorer):
    """Reads each query's stated confidence from its saved generation."""

    def __init__(self, run_dir) -> None:
        self.run_dir = run_dir

    def score(self, saved: SavedQuery, docs_of: Optional[DocsOf],
              progress: Callable[[str], None]) -> UQOutput:
        confidence = verbalized_confidence(read_generation(self.run_dir, saved.qid))
        return UQOutput(final={"confidence": confidence, "stated": confidence is not None})
