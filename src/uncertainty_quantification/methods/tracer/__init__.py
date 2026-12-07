"""TRACER (``method.TracerUQ``, registered as ``tracer``: the original, with
the agent's token uncertainty U_i) and DoG's text-only TRACER
(``method.TracerTextUQ``, ``tracer_text``): ported from
sinatayebati/agent-tracer.  The step signals (``signals``), the embedder
(``embedder``), the steps, aggregate and the DoG grid (``score``; the
evaluation tunes ``tracer_text`` out of fold with :func:`grid_confidences`)."""

from .score import grid_confidences

__all__ = ["grid_confidences"]
