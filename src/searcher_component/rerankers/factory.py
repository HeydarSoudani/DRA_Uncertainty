"""Config-driven reranker factory.

Maps a pipeline reranker *name* (e.g. ``"rankllama"``, ``"qwen3_reranker"``) plus a
config ``kwargs`` dict to a constructed reranker, dispatching to the matching
``setup_*`` helper in this package.  Kept here, next to the rerankers it builds,
so callers only depend on :mod:`searcher_component.rerankers`.  Each reranker
module is imported only when its reranker is built.
"""

from typing import Any, Dict, Optional

#: The names that mean "no reranker" (the CLI's ``null``, YAML's null).
NO_RERANKER = (None, "null", "none")

#: Reranker name -> (its config key in ``get_reranker_configs``, whether it
#: takes a ``device``).
_RERANKERS = {
    "batched_reranker": ("batched_reranker_config", False),
    "listwise": ("listwise_reranker_config", False),
    "rankllama": ("rankllama_reranker_config", True),
    "rank1": ("rank1_reranker_config", True),
    "rank_r1": ("rank_r1_reranker_config", False),
    "qwen3_reranker": ("qwen3_reranker_config", False),
    "monot5": ("monot5_reranker_config", True),
}


def build_reranker_from_config(
    name: Optional[str],
    kwargs: Dict[str, Any],
    device: Optional[str] = None,
):
    """Instantiate and return the reranker *name*, or None for "no reranker"
    (``NO_RERANKER``).  An unknown name or a missing config raises ValueError."""
    if name in NO_RERANKER:
        return None
    if name not in _RERANKERS:
        raise ValueError(f"Unknown reranker {name!r}; choose one of "
                         f"{sorted(_RERANKERS)} or 'null'")
    config_key, takes_device = _RERANKERS[name]
    cfg = kwargs.get(config_key)
    if cfg is None:
        raise ValueError(f"Reranker {name!r} has no config {config_key!r}")
    if takes_device and device:
        cfg = dict(cfg)
        cfg["device"] = device

    if name == "batched_reranker":
        from .batched_reranker import setup_batched_reranker
        # The score-threshold selector is an optional component of the batched
        # reranker (enabled via cfg["enable_selector"]), not a separate reranker.
        return setup_batched_reranker(
            reranker_model=cfg["reranker_model"],
            max_chars_per_document=cfg["max_chars_per_document"],
            enable_selector=cfg.get("enable_selector", False),
            selector_score_threshold=cfg.get("selector_score_threshold", 3.0),
            selector_min_keep=cfg.get("selector_min_keep", 0),
        )
    if name == "listwise":
        from .listwise_vllm_reranker import setup_listwise_vllm_reranker
        return setup_listwise_vllm_reranker(**cfg)
    if name == "rankllama":
        from .rankllama_reranker import setup_rankllama_reranker
        return setup_rankllama_reranker(**cfg)
    if name == "rank1":
        from .rank1_reranker import setup_rank1_reranker
        return setup_rank1_reranker(**cfg)
    if name == "rank_r1":
        from .rank_r1_reranker import setup_rank_r1_reranker
        return setup_rank_r1_reranker(**cfg)
    if name == "qwen3_reranker":
        from .qwen3_reranker import setup_qwen3_reranker
        return setup_qwen3_reranker(**cfg)
    from .monot5_reranker import setup_monot5_reranker
    return setup_monot5_reranker(**cfg)
