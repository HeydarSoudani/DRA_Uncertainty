"""``--step-u p_true_local``: 1 - P(True) that the step is sound, on a
fixed-size window (``method``)."""

from .method import PTrueLocalStep

__all__ = ["PTrueLocalStep"]
