"""What a step-local U function shows its judge at agent step t
(``shared.agent_steps``): the question, the step before (k = 1) with its
documents, and step t without its own documents.

* The step before (none at step 1): its thought (the turn's whole
  reasoning), then per search call its ``Tool``, ``Input`` and
  ``Observation`` lines, the documents as the tool-calling agents read them
  (``format_as_json``, the run's passage cut) and :data:`NO_DOCUMENTS` for
  a call that returned none.  The fields are those of DoG K.1
  (``shared.tool_steps.step_text``), with the thought written once per step
  instead of once per call.
* Step t, a search step: the same without the ``Observation`` lines (the
  step as the agent wrote it; its documents feed step t + 1, whose call
  judges them).
* Step t, the answer turn: its whole reasoning and the agent's committed
  answer (``agent_answer.committed_answer``; "" when it gave none).

Nothing comes from after step t: no final answer at a search step.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

from ....base import DocsOf
from ...agent_steps import ANSWER, AgentStep
from ...agent_answer import committed_answer
from ...saved_query import SavedQuery
from ...tool_steps import SEARCH_TOOL, js_repr

#: Steps before step t shown to the judge.
WINDOW = 1
#: The observation of a search call that returned no document.
NO_DOCUMENTS = "(no documents)"


@dataclass
class StepWindow:
    """What the judge reads at one step (module docstring).

    Attributes:
        previous:        The step before, with its documents; None at step 1.
        current:         Step t, without its documents.
        previous_has_documents: Some search of the step before returned a
                         document (its documents are judged).
        is_answer:       Step t is the answer turn.
        shown_documents: Documents shown (the step before's).
    """
    previous: Optional[str]
    current: str
    previous_has_documents: bool
    is_answer: bool
    shown_documents: int


def _search_step(saved: SavedQuery, step: AgentStep, docs_of: Optional[DocsOf], max_passage_tokens: Optional[int],
                 observed: bool) -> Tuple[str, int]:
    """A search step's text and the documents it shows (its Observation
    lines only when *observed*)."""
    from deep_research_agents.shared.formatting import format_as_json

    iteration = saved.iterations[step.iteration]
    lines: List[str] = []
    if iteration.reasoning.strip():
        lines.append(f"Thought: {iteration.reasoning.strip()}")
    shown = 0
    for call in iteration.calls:
        lines.append(f"Tool: {SEARCH_TOOL}")
        lines.append(f"Input: {js_repr({'query': call.query})}")
        if observed:
            docs = docs_of(call.doc_ids) if call.doc_ids and docs_of is not None else []
            shown += len(docs)
            text = format_as_json(docs, top_k=len(docs), max_tokens=max_passage_tokens) if docs else NO_DOCUMENTS
            lines.append(f"Observation: {text}")
    return "\n".join(lines), shown


def _answer_step(saved: SavedQuery) -> str:
    """The answer turn's text: its whole reasoning and the committed answer."""
    lines: List[str] = []
    if saved.full_answer_reasoning.strip():
        lines.append(f"Thought: {saved.full_answer_reasoning.strip()}")
    lines.append(f"Answer: {committed_answer(saved.answer) if saved.answer else ''}")
    return "\n".join(lines)


def step_window(saved: SavedQuery, steps: List[AgentStep], step: AgentStep, docs_of: Optional[DocsOf],
                max_passage_tokens: Optional[int]) -> StepWindow:
    """The judge's input at *step* of *steps* (module docstring)."""
    previous, shown = None, 0
    if step.step > 1:
        previous, shown = _search_step(saved, steps[step.step - 2], docs_of, max_passage_tokens, observed=True)
    if step.kind == ANSWER:
        current = _answer_step(saved)
    else:
        current, _ = _search_step(saved, step, docs_of, max_passage_tokens, observed=False)
    return StepWindow(previous=previous, current=current, previous_has_documents=shown > 0,
                      is_answer=step.kind == ANSWER, shown_documents=shown)
