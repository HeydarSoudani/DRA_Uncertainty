"""Retrieval evaluation: the ``retrieval`` group of ``metrics.md``.

    seen_docs.py   SeenDocEvaluator: Recall@N, Precision@N of the seen documents
                   (+ Entity Recall@N on a multi-member dataset)
    entities.py    the gold entities of a multi-member dataset (TRQA annotations)
    metrics.py     metric names and the log line
"""

from .entities import group_recall, load_entities
from .seen_docs import SeenDocEvaluator, seen_doc_scores

__all__ = ["SeenDocEvaluator", "group_recall", "load_entities", "seen_doc_scores"]
