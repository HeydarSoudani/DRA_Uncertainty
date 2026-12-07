"""Fusion of the ranked lists of several queries into one list.

The search tool fuses by round-robin interleaving, one document per list per
round (``fuse_results``); ``InterleavingFusion`` is also used directly by the
agents that fuse their own per-keyword results.
"""

from typing import Any, Dict, List

from .base import BaseFusion
from .interleaving import InterleavingFusion


def fuse_results(ranked_lists: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Fuse multiple ranked lists by interleaving with window 1 (one list:
    returned as is)."""
    if not ranked_lists:
        return []
    if len(ranked_lists) == 1:
        return ranked_lists[0]
    return InterleavingFusion(window=1).fuse(ranked_lists)


__all__ = [
    "fuse_results",
    "BaseFusion",
    "InterleavingFusion",
]
