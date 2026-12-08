"""StepSearch model with planned searching."""

from typing import Any, Dict, List, Optional

from deep_research_agents.prompts.stepsearch.user_prompt import PROMPT_STEPSEARCH
from utils.documents import doc_text, doc_title

from .base import TagReasoningAgent, question_with_mark


class StepSearch_Agent(TagReasoningAgent):
    """StepSearch model with planned searching."""

    AGENT_NAME = "StepSearch"

    def _format_initial_prompt(self, question: str) -> str:
        return PROMPT_STEPSEARCH.format(question=question_with_mark(question))

    def _format_docs(self, docs: List[Dict[str, Any]]) -> str:
        """The original's documents: ``Doc i<## Title: t ##> text`` lines."""
        return "".join(f"Doc {i}<## Title: {doc_title(d)} ##> {doc_text(d, self.max_passage_tokens)}\n"
                       for i, d in enumerate(docs, start=1))

    def _observation(self, query: Optional[str], results: str) -> Optional[str]:
        """The original's text after an output: the search results, or (no
        search query) the invalid-action warning."""
        if query is None:
            return ("\n<warning> My previous action is invalid. "
                    "If I want to search, I should put the query between <search> and </search>. "
                    "If I want to give the final answer, I should put the answer between <answer> and </answer>. "
                    "Let me try again. </warning>\n")
        return f"\n\n<information> {results.strip()} </information>\n\n"
