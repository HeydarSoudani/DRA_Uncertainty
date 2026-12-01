"""A run prefix an agent continues from (``BasicAgent.run_from_prefix``).

The generate stage never builds one: an agent run there starts from the
question alone.  The sampling-based uncertainty methods
(``uncertainty_quantification.shared.resampling``) build a prefix from a
saved trajectory (its first search iterations) or make turns up (R2C's
actions), and let the agent go on from there with its own model and search
tool.

A turn is one search iteration as the agent made it: the reasoning of the
assistant turn, then its search calls, each with the documents it returned
(shaped as the search tool returns them; the agent shows the first
``seen_top_k``, formatted as in a live run).
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class PrefixCall:
    """One search call of a turn: its query and the documents it returned."""
    query: str
    docs: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class PrefixTurn:
    """One search iteration of a prefix.

    Attributes:
        reasoning:     The turn's reasoning ("" when it has none).
        calls:         Its search calls (at least one).
        iteration:     Its agent iteration number (None: the one after the
                       previous turn); the run goes on from the last one.
        output_tokens: Output tokens the turn spent (counted in an agent's
                       budget over the run, GLM's; 0 for a made-up turn).
    """
    reasoning: str
    calls: List[PrefixCall]
    iteration: Optional[int] = None
    output_tokens: int = 0
