"""The agent's own verbal confidence as an uncertainty quantification method
(``--uq-method verbal``): no LLM call.

The agents whose answer format asks for it (glm, oss) end their answer with
``Confidence: <0-100>%``; :func:`confidence.verbal_confidence` reads it from
the saved generation (``generation/{qid}.md``).  QA datasets only (a report
states none).

Per-query file ``uq/verbal/{query_id}.jsonl``, schema_version 1::

    line 1  {"record": "meta", "schema_version": 1, "query_id": "q1", "question": "..."}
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
from .confidence import verbal_confidence


class VerbalUQ(UQMethod):
    """The confidence the agent states in its answer."""

    name = "verbal"
    description = "the confidence the agent states in its answer (Confidence: X%); no LLM call"
    tasks = ("qa",)
    uses_llm = False
    schema_version = 1
    eval_min_schema = 1
    scores = (Score("verbal", "verbal_confidence", "confidence", headline=True, missing=0.5),)

    def new_scorer(self) -> "VerbalScorer":
        return VerbalScorer(self.ctx.run_dir)


class VerbalScorer(UQScorer):
    """Reads each query's stated confidence from its saved generation."""

    def __init__(self, run_dir) -> None:
        self.run_dir = run_dir

    def score(self, saved: SavedQuery, docs_of: Optional[DocsOf],
              progress: Callable[[str], None]) -> UQOutput:
        confidence = verbal_confidence(read_generation(self.run_dir, saved.qid))
        return UQOutput(final={"confidence": confidence, "stated": confidence is not None})
