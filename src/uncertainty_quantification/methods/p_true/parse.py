"""P(True) from the reply's token logprobs (DoG Appendix K.1).

"Confidence P(True) is calculated by extracting the log-probabilities ℓ(t)
for tokens corresponding to True/False branches (T+, T−) at the first token
position containing such tokens:

    conf = Σ_{t∈T+} e^ℓ(t) / (Σ_{t∈T+} e^ℓ(t) + Σ_{t∈T−} e^ℓ(t))

Tokens are normalized by removing leading punctuation and whitespace and
converting to lowercase.  If no valid branch token is identified, the
result is marked as missing."

The candidates at a position are its ``top_logprobs`` (DoG: the OpenAI API
with ``top_logprobs=5``); T+ are those normalized to "true", T− those
normalized to "false".
"""

import math
import string
from dataclasses import dataclass
from typing import Any, Iterable, Optional

#: Candidates per position (DoG: ``top_logprobs=5``).
TOP_LOGPROBS = 5

TRUE_TOKEN = "true"
FALSE_TOKEN = "false"

_LEADING = string.punctuation + string.whitespace


def normalize_token(token: str) -> str:
    """*token* without leading punctuation and whitespace, lowercased."""
    return (token or "").lstrip(_LEADING).lower()


@dataclass
class PTrue:
    """The P(True) of one reply.

    Attributes:
        confidence: P(True) in [0, 1].
        position:   The content token position it was read at (0 = first).
        true_mass:  Σ e^ℓ(t) over T+ at that position.
        false_mass: Σ e^ℓ(t) over T− at that position.
    """
    confidence: float
    position: int
    true_mass: float
    false_mass: float


def _field(obj: Any, name: str) -> Any:
    """*name* of an SDK object or a dict."""
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def p_true(content_logprobs: Optional[Iterable[Any]]) -> Optional[PTrue]:
    """P(True) of a reply from its content tokens' logprobs (the chat
    completion's ``choices[0].logprobs.content``: per token its
    ``top_logprobs``, each a ``token`` and its ``logprob``); None when no
    position has a True or False candidate."""
    for position, entry in enumerate(content_logprobs or []):
        true_mass = false_mass = 0.0
        for candidate in _field(entry, "top_logprobs") or []:
            token = normalize_token(_field(candidate, "token"))
            if token == TRUE_TOKEN:
                true_mass += math.exp(_field(candidate, "logprob"))
            elif token == FALSE_TOKEN:
                false_mass += math.exp(_field(candidate, "logprob"))
        if true_mass + false_mass > 0:
            return PTrue(true_mass / (true_mass + false_mass), position, true_mass, false_mass)
    return None
