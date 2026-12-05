"""The inference configuration an agent passes to its LLM calls."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class InferenceConfig:
    """Immutable bundle of parameters shared by the main loop, force answer,
    and intermediate answer components of an agent."""

    # API dispatch
    api_type: str = "chat_completion"  # every agent uses chat completions

    # Model identity
    model_name: str = ""
    api_base: Optional[str] = None
    api_key: str = "EMPTY"

    # Generation limits
    max_output_tokens: int = 20000

    # The reasoning effort the agent asks for (ChatToolAgent: sent through
    # its endpoint; None: none)
    reasoning_effort: Optional[str] = None

    # Prompt scaffolding
    system_prompt: Optional[str] = None
    format_instructions: str = ""
