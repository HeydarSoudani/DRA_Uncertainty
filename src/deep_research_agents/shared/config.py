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

    # The OpenAI client's seconds per request and retries (None: the SDK's
    # defaults; ChatToolAgent: its endpoint's)
    request_timeout: Optional[float] = None
    max_retries: Optional[int] = None

    # Prompt scaffolding
    system_prompt: Optional[str] = None
    format_instructions: str = ""
