"""U_i = 1 - P(True) of the agent's answer given the trajectory up to step i
(``method.PTrueStep``, ``--step-u p_true``)."""

from .method import PTrueStep

__all__ = ["PTrueStep"]
