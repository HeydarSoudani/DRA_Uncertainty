"""DoG, a DAG of grounds from the agent's trajectory (``method.DogUQ``,
registered as ``dog``): DoG (NeurIPS 2026), ported from the reference code
of its playground.  The builder's prompt (``serialize``) and reply
(``parse``), the 8 features (``features``) and the calibrator with its
bundled prior (``calibrator``; the evaluation's per-run nested CV uses it)."""

from .calibrator import calibrate_cell
from .features import FEATURES

__all__ = ["FEATURES", "calibrate_cell"]
