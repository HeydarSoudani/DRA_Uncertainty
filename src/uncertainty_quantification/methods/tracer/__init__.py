"""TRACER (``method.TracerUQ``, registered as ``tracer``: the original, with
the agent's token uncertainty U_i) and DoG's text-only TRACER
(``method.TracerTextUQ``, ``tracer_text``): ported from
sinatayebati/agent-tracer.  The step signals (``signals``), the embedder
(``embedder``), the steps, aggregate and the DoG grid (``score``; the
evaluation tunes ``tracer_text`` out of fold with :func:`grid_confidences`, DoG's
grid, and ``tracer`` with :func:`tune_tracer`, TRACER's own search)."""

from .score import TracerConfig, grid_confidences, tracer_scores_of, tune_tracer

__all__ = ["TracerConfig", "grid_confidences", "tracer_scores_of", "tune_tracer"]
