"""TRACER, text-only (``method.TracerUQ``, registered as ``tracer``): ported
from sinatayebati/agent-tracer as DoG App. K.4 runs it.  The step signals
(``signals``), the embedder (``embedder``), the steps, aggregate and the
DoG grid (``score``; the evaluation tunes it out of fold with
:func:`grid_confidences`)."""

from .score import grid_confidences

__all__ = ["grid_confidences"]
