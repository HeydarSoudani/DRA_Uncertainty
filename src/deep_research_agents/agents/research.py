"""ReSearch model with iterative search and reasoning."""

from pathlib import Path
from typing import Any, Dict, List, Optional

from reasoner_component import BaseGenerator
from utils.documents import doc_text, doc_title

from .base import TagReasoningAgent

_PROMPT_DIR = Path(__file__).parent.parent / "prompts" / "research"
SYSTEM_PROMPT_RESEARCH_INST = (_PROMPT_DIR / "system.txt").read_text()


def last_boxed(text: str) -> Optional[str]:
    """The content of the last ``\\boxed{...}`` of *text*, nested braces
    kept (the original's ``remove_boxed(last_boxed_only_string(...))``);
    None when there is none or it is not closed."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth = 0
    for i in range(start + len("\\boxed"), len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + len("\\boxed{"):i]
    return None


class ReSearch_Agent(TagReasoningAgent):
    """ReSearch model with iterative search and reasoning.

    As the original (FlashRAG ``ReSearchPipeline``, chat template on): an
    output that ends in no search ends the run.
    """

    AGENT_NAME = "ReSearch"

    def __init__(self, llm_client: BaseGenerator, retriever: Any, max_iteration: int = 100, seen_top_k: int = 5, verbose: bool = True):
        super().__init__(llm_client, retriever, max_iteration, seen_top_k, verbose)
        self._system_prompt = SYSTEM_PROMPT_RESEARCH_INST

    def _format_initial_prompt(self, question: str) -> str:
        return question

    def get_query(self, text: str) -> Optional[str]:
        """The content of the last ``<search>...</search>`` of an output that
        ends in one ("" when empty); None otherwise."""
        if not text.strip().endswith("</search>"):
            return None
        end = text.rindex("</search>")
        start = text.rfind("<search>", 0, end)
        if start < 0:
            return ""
        return text[start + len("<search>"):end].strip()

    def _has_answer(self, output_text: str) -> bool:
        """An output that ends in no search and has ``</answer>`` or
        ``\\boxed{`` (an output with a search searches, as the original's,
        whose generation stops only at ``</search>``)."""
        if self.get_query(output_text) is not None:
            return False
        return '</answer>' in output_text or '\\boxed{' in output_text

    def _extract_prediction(self, output_text: str) -> Optional[str]:
        boxed = last_boxed(output_text)
        if boxed is not None:
            return boxed.strip()
        return self.get_answer(output_text)

    def _extract_forced(self, output_text: Optional[str]) -> Optional[str]:
        answer = super()._extract_forced(output_text)
        boxed = last_boxed(answer)
        return boxed.strip() if boxed is not None else answer

    def _format_docs(self, docs: List[Dict[str, Any]]) -> str:
        """The original's results: each document's contents (title line,
        then text), a blank line between two."""
        return "\n\n".join(f"{doc_title(d)}\n{doc_text(d, self.max_passage_tokens)}" for d in docs)

    def _observation(self, query: Optional[str], results: str) -> Optional[str]:
        """The original's text after a search: `` <result>`` and the results
        ("nothing to search" for an empty query); None (the run ends) after
        an output with no search."""
        if query is None:
            return None
        return f" <result>\n{results.strip() if query else 'nothing to search'}\n</result>"
