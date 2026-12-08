"""The inference configuration an agent passes to its LLM calls."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class InferenceConfig:
    """Parameters shared by an agent's main loop and its forced final
    answer (``BasicAgent._force_chat`` and the context-limit paths)."""

    # Output tokens of the agent's turns (a forced answer: at most 4096).
    max_output_tokens: int = 20000

    # Prompt scaffolding
    system_prompt: Optional[str] = None
    format_instructions: str = ""
