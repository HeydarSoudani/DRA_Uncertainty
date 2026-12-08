"""The agent's token logprobs per agent step, as the white-box methods read
them (``methods.white_box``, ``rupa``, ``saup``, ``tracer``).

The generate stage saves every call's generated tokens of an agent on vLLM
(``utils.run_files.logprobs``: ``logprobs/{qid}.npz``, the chosen token's
logprob and the top :data:`~utils.models.AGENT_TOP_LOGPROBS` alternatives'
per token, reasoning included, in call order, each call with its kind and
loop iteration).  Here they are cut per agent step (``shared.agent_steps``):

* a search step: every ``turn`` call of its loop iteration (one, or more
  when a reply with reasoning only was sent again);
* the answer step: the ``turn`` calls of the last iteration, when it comes
  after the last search step's iteration (the answer turn), and the forced
  answers (``force``, after the context or the output budget filled up;
  the trajectory's ``context_limit`` line);
* dropped (counted, ``dropped_calls``): a ``turn`` call of any other
  iteration without a search step (its calls were empty queries, other
  tools or failed: no trajectory line holds its text), and every call of a
  query without an answer step.

:func:`step_uncertainties` gives the step lines and U per step of every
method on these tokens.

The tokens of a step are those the agent generated: its reasoning, its tool
call or its answer, without the chat template's markup (the format tokens,
predicted with probability ~1, would pull every mean towards certainty):

* every token the tokenizer adds to its vocabulary (``added_tokens_decoder``:
  gpt-oss's ``<|channel|>``, ``<|message|>``, ``<|end|>``, ``<|call|>`` ...;
  GLM's ``<think>``, ``</think>``, ``<tool_call>``, ``<arg_key>`` ...);
* gpt-oss (harmony): the header of each message, from ``<|start|>`` or
  ``<|channel|>`` to ``<|message|>`` (the role, the channel name, the
  recipient ``to=functions.search`` and ``<|constrain|>json``).

The tokenizer is the agent's (its server's weights,
``utils.models.agent_server_model``), loaded once per process.  A query's
calls, read and markup-masked, are cached per process (:func:`_masked_calls`,
keyed by the file's path, mtime and size), so the white-box methods of one
stage share them while the query is recent; the cached arrays are read-only.
"""

import functools
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .agent_steps import ANSWER, SEARCH, AgentStep, agent_steps
from .saved_query import SavedQuery

#: gpt-oss (harmony): the tokens that open a message header, and the one
#: that closes it.
HEADER_OPEN = ("<|start|>", "<|channel|>")
HEADER_CLOSE = "<|message|>"


@dataclass(frozen=True)
class StepTokens:
    """The generated tokens of one agent step, markup dropped.

    Attributes:
        token_ids:    (n,) the tokens' ids.
        logprobs:     (n,) float64, the chosen token's logprob.
        top_logprobs: (n, K) float64, the K most likely tokens' logprobs
                      (-inf where fewer were given).
        calls:        The calls of the step.
        markup:       The tokens dropped as markup.
    """
    token_ids: np.ndarray
    logprobs: np.ndarray
    top_logprobs: np.ndarray
    calls: int
    markup: int

    def __len__(self) -> int:
        return int(self.logprobs.shape[0])


def agent_weights(run_config: Dict[str, Any]) -> str:
    """The weights of the run's agent (its vLLM server's model)."""
    from utils.models import agent_server_model
    agent = run_config.get("agent") or {}
    return agent_server_model(agent["model"], agent["llm_model"])


def run_has_logprobs(run_config: Dict[str, Any]) -> bool:
    """Whether the run's agent saved its token logprobs (``top_logprobs``
    of its ``agent`` section: an agent on vLLM)."""
    return bool((run_config.get("agent") or {}).get("top_logprobs"))


class AgentTokenizer:
    """The agent's tokenizer: which generated tokens are markup, and each
    token's text (decoded alone, as an API returns a token)."""

    def __init__(self, weights: str) -> None:
        from transformers import AutoTokenizer

        self.weights = weights
        self.tokenizer = AutoTokenizer.from_pretrained(weights)
        added = {i: t.content for i, t in self.tokenizer.added_tokens_decoder.items()}
        self.markup_ids = frozenset(added)
        by_text = {text: i for i, text in added.items()}
        self.header_open = frozenset(by_text[t] for t in HEADER_OPEN if t in by_text)
        self.header_close = by_text.get(HEADER_CLOSE)
        self._markup_array = np.fromiter(self.markup_ids, dtype=np.int64)
        self._open_array = np.fromiter(self.header_open, dtype=np.int64)
        self._texts: Dict[int, str] = {}

    def content_mask(self, token_ids: Sequence[int]) -> np.ndarray:
        """True for each token that is not markup (module docstring): not an
        added token, not a header opener, and not inside a header (after an
        opener, up to and including the next closer)."""
        ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        n = ids.shape[0]
        if not n:
            return np.zeros(0, dtype=bool)
        is_open = np.isin(ids, self._open_array)
        is_close = ~is_open & (ids == (-2 if self.header_close is None else self.header_close))
        index = np.arange(n)
        last_open = np.maximum.accumulate(np.where(is_open, index, -1))
        last_close = np.maximum.accumulate(np.where(is_close, index, -1))
        # In a header after token i: an opener with no closer after it.
        in_after = last_open > last_close
        in_before = np.concatenate(([False], in_after[:-1]))
        return ~is_open & ~in_before & ~np.isin(ids, self._markup_array)

    def token_text(self, token_id: int) -> str:
        """The text of one token, decoded alone (cached)."""
        text = self._texts.get(token_id)
        if text is None:
            text = self.tokenizer.decode([token_id])
            self._texts[token_id] = text
        return text


_TOKENIZERS: Dict[str, AgentTokenizer] = {}
_LOCK = threading.Lock()


def agent_tokenizer(run_config: Dict[str, Any]) -> AgentTokenizer:
    """The run's agent tokenizer, loaded once per process."""
    weights = agent_weights(run_config)
    with _LOCK:
        if weights not in _TOKENIZERS:
            _TOKENIZERS[weights] = AgentTokenizer(weights)
        return _TOKENIZERS[weights]


#: Queries whose masked calls a process keeps (:func:`_masked_calls`).
CACHE_QUERIES = 64


@dataclass(frozen=True)
class _MaskedCall:
    """One call's generated tokens, markup dropped (read-only arrays)."""
    kind: str
    iteration: int
    token_ids: np.ndarray
    logprobs: np.ndarray
    top_logprobs: np.ndarray
    markup: int


def _read_only(values: np.ndarray) -> np.ndarray:
    values.flags.writeable = False
    return values


@functools.lru_cache(maxsize=CACHE_QUERIES)
def _masked_calls(run_dir: str, qid: str, mtime_ns: int, size: int,
                  tokenizer: AgentTokenizer) -> Tuple[_MaskedCall, ...]:
    """The calls of the query's logprobs file (``split_calls``), markup
    dropped; *mtime_ns* and *size* key the cache to the file's version."""
    from utils.run_files.logprobs import read_logprobs, split_calls

    arrays = read_logprobs(run_dir, qid)
    if not arrays:          # removed since its stat
        return ()
    out = []
    for call in split_calls(arrays):
        keep = tokenizer.content_mask(call["token_ids"])
        out.append(_MaskedCall(
            kind=call["kind"], iteration=call["iteration"],
            token_ids=_read_only(np.asarray(call["token_ids"])[keep]),
            logprobs=_read_only(np.asarray(call["logprobs"], dtype=np.float64)[keep]),
            top_logprobs=_read_only(np.asarray(call["top_logprobs"], dtype=np.float64)[keep]),
            markup=int((~keep).sum())))
    return tuple(out)


def _concat(calls: List[_MaskedCall]) -> StepTokens:
    ids, lps, tops, markup = [], [], [], 0
    for call in calls:
        markup += call.markup
        ids.append(call.token_ids)
        lps.append(call.logprobs)
        tops.append(call.top_logprobs)
    width = max((t.shape[1] for t in tops), default=0)
    return StepTokens(token_ids=np.concatenate(ids) if ids else np.zeros(0, dtype=np.int32),
                      logprobs=np.concatenate(lps) if lps else np.zeros(0),
                      top_logprobs=np.concatenate(tops) if tops else np.zeros((0, width)),
                      calls=len(calls), markup=markup)


@dataclass
class QueryTokens:
    """The tokens of a query's agent steps (:func:`step_tokens`).

    Attributes:
        steps:   One per agent step, in order (None: a step without a call).
        dropped: The calls of no step (module docstring).
    """
    steps: List[Optional[StepTokens]]
    dropped: int


def step_tokens(run_dir: Path, saved: SavedQuery, steps: Sequence[AgentStep],
                tokenizer: AgentTokenizer) -> Optional[QueryTokens]:
    """The tokens of each agent step of *saved* (in *steps*' order), or None
    when the query has no logprobs file."""
    from utils.run_files.logprobs import logprobs_path

    path = logprobs_path(run_dir, saved.qid)
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    calls = _masked_calls(str(run_dir), saved.qid, stat.st_mtime_ns, stat.st_size, tokenizer)
    if not calls:
        return None
    by_iteration = {saved.iterations[s.iteration].agent_iteration: i for i, s in enumerate(steps)
                    if s.kind == SEARCH}
    last_search = max(by_iteration, default=None)
    answer = next((i for i, s in enumerate(steps) if s.kind == ANSWER), None)
    # The answer turn: the last iteration, when no search step holds it (the
    # agents count their iterations from 0 or 1: a first-turn answer counts).
    answer_turn = max((c.iteration for c in calls if c.kind == "turn"), default=None)
    if answer_turn is not None and last_search is not None and answer_turn <= last_search:
        answer_turn = None
    groups: Dict[int, List[_MaskedCall]] = {}
    dropped = 0
    for call in calls:
        if call.kind == "turn" and call.iteration in by_iteration:
            index = by_iteration[call.iteration]
        elif call.kind != "turn" or call.iteration == answer_turn:
            index = answer
        else:
            index = None
        if index is None:
            dropped += 1
        else:
            groups.setdefault(index, []).append(call)
    return QueryTokens([_concat(groups[i]) if i in groups else None for i in range(len(steps))],
                       dropped)


@dataclass
class StepUncertainties:
    """A token measure per agent step of one query (:func:`step_uncertainties`).

    Attributes:
        steps:  The agent steps.
        tokens: Their tokens (None: no logprobs file).
        u:      The measure per step (None where a step has no token).
        meta:   The meta line's fields: ``agent_steps``, ``searches``, and with
                tokens ``tokens_scored``, ``markup_tokens``, ``dropped_calls``.
        lines:  One step line per step: ``step``, ``kind``, ``searches``,
                ``calls``, ``tokens``, ``u``.
        error:  Why the query has no score: no logprobs file, no agent step,
                a step without tokens; None otherwise (every ``u`` set).
    """
    steps: List[AgentStep]
    tokens: Optional[List[Optional[StepTokens]]]
    u: List[Optional[float]]
    meta: Dict[str, Any]
    lines: List[Dict[str, Any]]
    error: Optional[str]


def step_uncertainties(run_dir: Path, saved: SavedQuery, tokenizer: AgentTokenizer,
                       measure: Callable[[StepTokens], Optional[float]]) -> StepUncertainties:
    """*measure* on the tokens of each agent step of *saved*
    (``shared.token_measures``); a step without tokens has none, and the
    query then has ``error`` (every method on the agent's tokens: a score
    needs every step's value)."""
    from utils.run_files.uq import Precise

    steps = agent_steps(saved)
    meta: Dict[str, Any] = {"agent_steps": len(steps), "searches": sum(s.searches for s in steps)}
    query = step_tokens(run_dir, saved, steps, tokenizer)
    if query is None:
        return StepUncertainties(steps, None, [None] * len(steps), meta, [], "no logprobs file")
    tokens = query.steps
    u = [measure(t) if t is not None and len(t) else None for t in tokens]
    meta.update(tokens_scored=sum(len(t) for t in tokens if t is not None),
                markup_tokens=sum(t.markup for t in tokens if t is not None), dropped_calls=query.dropped)
    lines = [{"step": s.step, "kind": s.kind, "searches": s.searches, "calls": t.calls if t else 0,
              "tokens": len(t) if t else 0, "u": None if v is None else Precise(v)}
             for s, t, v in zip(steps, tokens, u)]
    missing = [s.step for s, v in zip(steps, u) if v is None]
    error = "no agent steps" if not steps else f"no tokens at steps {missing}" if missing else None
    return StepUncertainties(steps, tokens, u, meta, lines, error)
