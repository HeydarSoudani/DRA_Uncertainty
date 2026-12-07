"""Per-query token logprobs ``logprobs/{query_id}.npz`` (an agent on vLLM).

An agent with both backends (``deep_research_agents.agents.chat_tool_agent``)
asks its vLLM server for the logprobs of every generated token, reasoning
included, with the :data:`~utils.models.AGENT_TOP_LOGPROBS` most likely
tokens' (``deep_research_agents.shared.endpoint.CallLogprobs``, one per
call).  The arrays of a query's calls are saved together, in call order:

    token_ids      (N,)   int32    the generated tokens (-1: unknown id)
    logprobs       (N,)   float32  their logprobs
    top_logprobs   (N, K) float16  the K most likely tokens' (-inf: fewer given)
    call_offsets   (C+1,) int64    call c's tokens are [offsets[c], offsets[c+1])
    call_kind      (C,)   str      "turn" (an iteration) or "force" (a forced answer)
    call_iteration (C,)   int32    the iteration of the call (-1: none)

An API run (or one with logprobs off) has no such file.  Written before the
trajectory's meta line (``utils.run_files.save_query_outputs``), so a
finished query has its file.

vLLM writes a masked token's logprob (``-inf``: a token the tool grammar or
the chat format rules out) as :data:`MASKED_LOGPROB`, JSON having no
``-inf``; it is saved and read back as ``-inf`` (:func:`unmask`; files saved
before hold it as -10000 in float16, read back as ``-inf`` too).
"""

import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Sequence, Union

import numpy as np

LOGPROBS_DIR = "logprobs"
#: vLLM's stand-in for a ``-inf`` logprob; this value or below is masked.
MASKED_LOGPROB = -9999.0


def unmask(values: np.ndarray) -> np.ndarray:
    """*values* as float64, every :data:`MASKED_LOGPROB` (or below) as ``-inf``."""
    values = np.asarray(values, dtype=np.float64)
    return np.where(values <= MASKED_LOGPROB, -np.inf, values)


def logprobs_path(run_dir: Union[str, Path], query_id: str) -> Path:
    return Path(run_dir) / LOGPROBS_DIR / f"{query_id}.npz"


def save_logprobs(run_dir: Union[str, Path], query_id: str, calls: Sequence[Any]) -> None:
    """Write *calls* (``CallLogprobs``, in call order) to
    ``logprobs/{query_id}.npz``, atomically (a temp file moved onto it).
    Without calls the query has no file: one an earlier attempt left is
    deleted."""
    if not calls:
        logprobs_path(run_dir, query_id).unlink(missing_ok=True)
        return
    k = max(c.top_logprobs.shape[1] for c in calls)
    top = [np.pad(c.top_logprobs, ((0, 0), (0, k - c.top_logprobs.shape[1])), constant_values=-np.inf)
           for c in calls]
    offsets = np.zeros(len(calls) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(c.token_ids) for c in calls])
    path = logprobs_path(run_dir, query_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.npz")
    try:
        np.savez_compressed(
            tmp,
            token_ids=np.concatenate([c.token_ids for c in calls]).astype(np.int32),
            logprobs=np.concatenate([c.logprobs for c in calls]).astype(np.float32),
            top_logprobs=np.concatenate(top).astype(np.float16),
            call_offsets=offsets,
            call_kind=np.array([c.kind for c in calls]),
            call_iteration=np.array([-1 if c.iteration is None else c.iteration for c in calls], dtype=np.int32),
        )
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_logprobs(run_dir: Union[str, Path], query_id: str) -> Dict[str, np.ndarray]:
    """The arrays of ``logprobs/{query_id}.npz`` (module docstring); ``{}``
    when the query has none (an API run)."""
    path = logprobs_path(run_dir, query_id)
    if not path.exists():
        return {}
    with np.load(path) as data:
        return {name: data[name] for name in data.files}


def split_calls(arrays: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    """The arrays of :func:`read_logprobs` cut per call: one dict per call
    with its ``kind``, ``iteration`` and its rows of the token arrays (the
    logprobs as float64, masked ones ``-inf``: :func:`unmask`)."""
    offsets = arrays["call_offsets"]
    logprobs, top = unmask(arrays["logprobs"]), unmask(arrays["top_logprobs"])
    return [{
        "kind": str(arrays["call_kind"][c]),
        "iteration": int(arrays["call_iteration"][c]),
        "token_ids": arrays["token_ids"][offsets[c]:offsets[c + 1]],
        "logprobs": logprobs[offsets[c]:offsets[c + 1]],
        "top_logprobs": top[offsets[c]:offsets[c + 1]],
    } for c in range(len(offsets) - 1)]
