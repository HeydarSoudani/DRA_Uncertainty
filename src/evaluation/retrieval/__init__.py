"""Retrieval evaluation: the ``retrieval`` group of ``metrics.md``.

    seen_docs.py   SeenDocEvaluator: Recall@N, Precision@N of the seen documents
                   (+ Entity Recall@N on a multi-member dataset)
    entities.py    a query's relevant documents, and the gold entities of a
                   multi-member dataset (TRQA annotations) with their aliases
    metrics.py     metric names and the log line
"""

from .entities import group_recall, load_entities, load_entity_aliases, relevant_docs
from .seen_docs import SeenDocEvaluator, seen_doc_scores

__all__ = ["SeenDocEvaluator", "group_recall", "load_entities", "load_entity_aliases", "relevant_docs", "seen_doc_scores"]
