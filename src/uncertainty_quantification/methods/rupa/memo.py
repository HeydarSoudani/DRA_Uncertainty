"""One query's RUPA states, kept for scoring them under many configurations
(``method``: the default and the 200 of the search) without recomputing
what does not depend on the configuration.

``trajectory_tau.score_states`` recomputes per configuration, per step and
per neighbour the token overlaps of two states (``_jaccard_similarity``:
``a & b`` and ``a | b`` of their ``action_tokens``) and lower-cases their
texts (``_classify_logical_relation``, ``_contains_hint``); a state's
tokens and text are the same under every configuration.  :func:`memoized`
gives copies of the states whose ``action_tokens`` keep the intersection
and union with another state's (:class:`_Tokens`) and whose ``text`` keeps
its lower-cased form (:class:`_Text`).  The scoring code is untouched and
its values are the same (checked equal on saved queries for every
configuration); only repeated work is skipped.

Valid while no state's tokens change, as in ``score_states``: a cached set
is shared by every caller asking for it, and is never changed there (its
callers take ``len`` of it).
"""

from dataclasses import replace
from typing import Dict, List

from .trajectory_tau import TrajectoryStepState


class _Text(str):
    """A text whose ``lower()`` is computed once (and is itself a
    :class:`_Text`, so lower-casing it again is free)."""

    def lower(self) -> "_Text":
        cached = self.__dict__.get("_lower")
        if cached is None:
            cached = self.__dict__["_lower"] = _Text(str.lower(self))
            cached.__dict__["_lower"] = cached
        return cached


class _Tokens(set):
    """A state's tokens whose ``&`` and ``|`` with another state's tokens
    are computed once (by the other set's identity: both live as long as
    the query's states); with any other set, as a set."""

    def __init__(self, tokens=()) -> None:
        super().__init__(tokens)
        self._and: Dict[int, set] = {}
        self._or: Dict[int, set] = {}

    def __and__(self, other):
        if type(other) is not _Tokens:
            return set.__and__(self, other)
        out = self._and.get(id(other))
        if out is None:
            out = self._and[id(other)] = other._and[id(self)] = set.__and__(self, other)
        return out

    def __or__(self, other):
        if type(other) is not _Tokens:
            return set.__or__(self, other)
        out = self._or.get(id(other))
        if out is None:
            out = self._or[id(other)] = other._or[id(self)] = set.__or__(self, other)
        return out


def memoized(states: List[TrajectoryStepState]) -> List[TrajectoryStepState]:
    """Copies of *states* that keep their configuration-free values (module
    docstring)."""
    return [replace(s, text=_Text(s.text), action_tokens=_Tokens(s.action_tokens)) for s in states]
