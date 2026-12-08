"""SearchR1 model with thinking and searching."""

from deep_research_agents.prompts.searchr1.user_prompt import PROMPT_SEARCHR1

from .base import TagReasoningAgent, question_with_mark


class SearchR1_Agent(TagReasoningAgent):
    """SearchR1 model with thinking and searching.

    The original's documents and observations are the defaults of
    ``TagReasoningAgent``.
    """

    AGENT_NAME = "SearchR1"

    def _format_initial_prompt(self, question: str) -> str:
        return PROMPT_SEARCHR1.format(question=question_with_mark(question))
