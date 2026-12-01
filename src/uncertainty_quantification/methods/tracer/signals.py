"""TRACER's step signals: ``calculate_jaccard_similarity``,
``calculate_hybrid_repetition_score``, ``calculate_tool_repetition`` and
``calculate_semantic_distance`` / ``calculate_inference_gap`` of
sinatayebati/agent-tracer ``src/tau2/metrics/uncertainty.py`` (commit
dba3de2), ported line by line; the embedding call is given (``embed``:
text -> unit vector or None, ``embedder.Embedder``).
"""

import json
from typing import Any, Callable, Dict, List, Optional

import numpy as np

Embed = Callable[[str], Optional[np.ndarray]]

#: ``STOP_WORDS``, verbatim.
STOP_WORDS = {
    # Common stop words
    "the", "is", "are", "was", "were", "be", "been", "being",
    "a", "an", "to", "of", "in", "on", "at", "for", "with",
    "from", "by", "as", "or", "and", "but", "if", "then",
    "this", "that", "these", "those", "it", "its", "i", "you",
    "he", "she", "we", "they", "my", "your", "his", "her",
    "am", "can", "will", "would", "could", "should", "may",
    "have", "has", "had", "do", "does", "did",
    # Filler phrases (split into tokens)
    "please", "sorry", "wait", "help", "need", "want",
    # Structural/formatting tokens
    "[tool_call]", "\\n", "\n", " ", "", ".", ",", "!", "?",
    ":", ";", "-", "(", ")", "[", "]", "{", "}", "'", '"',
}

#: Turns of history each check looks back over.
TEXT_HISTORY = 3
TOOL_HISTORY = 5


def _content_tokens(text: str) -> set:
    out = set()
    for token in text.lower().split():
        cleaned = token.strip('.,!?;:()[]{}"\'-')
        if not cleaned or cleaned in STOP_WORDS:
            continue
        if cleaned.replace('.', '').replace('-', '').isdigit():
            continue
        out.add(cleaned)
    return out


def jaccard_similarity(text_a: str, text_b: str) -> float:
    """``calculate_jaccard_similarity``: overlap of content tokens."""
    if not text_a or not text_b or not text_a.strip() or not text_b.strip():
        return 0.0
    a, b = _content_tokens(text_a), _content_tokens(text_b)
    if not a or not b:
        return 0.0
    union = len(a | b)
    return float(len(a & b)) / float(union) if union else 0.0


def _cosine(u: np.ndarray, v: np.ndarray) -> Optional[float]:
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0 or nv == 0:
        return None
    return float(np.dot(u, v) / (nu * nv))


def hybrid_repetition(current: str, history: List[str], embed: Embed) -> float:
    """``calculate_hybrid_repetition_score``: the largest clip(cosine, 0, 1)
    × Jaccard of *current* against the last :data:`TEXT_HISTORY` texts."""
    if not current or not current.strip() or not history:
        return 0.0
    current_embedding = embed(current)
    if current_embedding is None:
        return 0.0
    best = 0.0
    for past in history[-TEXT_HISTORY:]:
        if not past or not past.strip():
            continue
        past_embedding = embed(past)
        if past_embedding is None:
            continue
        cosine = _cosine(current_embedding, past_embedding)
        if cosine is None:
            continue
        cosine = max(0.0, min(1.0, cosine))
        best = max(best, cosine * jaccard_similarity(current, past))
    return best


def _tool_signature(call: Dict[str, Any]) -> str:
    """``create_tool_signature``: name and sorted arguments."""
    name, arguments = call.get("name", ""), call.get("arguments", {})
    if isinstance(arguments, dict):
        sorted_args = sorted(arguments.items())
    elif isinstance(arguments, str):
        try:
            sorted_args = sorted(json.loads(arguments).items())
        except Exception:  # noqa: BLE001 - as in the original
            sorted_args = [(arguments,)]
    else:
        sorted_args = [(str(arguments),)]
    return f"{name}:{sorted_args}"


def tool_repetition(current: List[Dict[str, Any]], history: List[List[Dict[str, Any]]]) -> float:
    """``calculate_tool_repetition``: 1 when a call of *current* repeats one
    of the last :data:`TOOL_HISTORY` tool turns exactly, else 0."""
    if not current or not history:
        return 0.0
    signatures = {s for s in (_tool_signature(c) for c in current) if s}
    if not signatures:
        return 0.0
    for past_calls in history[-TOOL_HISTORY:]:
        for past in past_calls or []:
            if _tool_signature(past) in signatures:
                return 1.0
    return 0.0


def semantic_distance(text_a: str, text_b: str, embed: Embed) -> float:
    """``calculate_semantic_distance`` (= ``calculate_inference_gap``):
    1 - cosine, clamped to [0, 2]; 0 when either text or embedding is missing."""
    if not text_a or not text_b or not text_a.strip() or not text_b.strip():
        return 0.0
    a, b = embed(text_a), embed(text_b)
    if a is None or b is None:
        return 0.0
    cosine = _cosine(a, b)
    if cosine is None:
        return 0.0
    return max(0.0, min(2.0, 1.0 - cosine))
