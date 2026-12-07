"""Rerankers of retrieval results.

Only the factory is imported here: each reranker module (torch, vLLM clients,
transformers) is imported by ``build_reranker_from_config`` when its reranker
is built.
"""

from .factory import build_reranker_from_config

__all__ = ["build_reranker_from_config"]
