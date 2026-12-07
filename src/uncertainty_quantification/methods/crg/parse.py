"""A leaf confidence reply as CRG reads it: ``ConfidenceEstimateLiteLLM``
and ``_validate_raw_confidence`` of megagonlabs/crg_ce
``graph/graph_generators/gsn/litellm_gsn_graph_populator.py`` (see
``NOTICE.md``), ported.

The reply is the structured output ``{"confidence", "rationale"}``; the
confidence must lie on the scale and be a whole number.  Any failure is a
ValueError, which CRG asks again for (``populate``).
"""

from typing import Optional

from pydantic import BaseModel, Field

#: The scale of CRG's headline run (``verbalization``).
SCALE_MIN, SCALE_MAX, SCALE_SUFFIX = 0, 100, "%"


class ConfidenceEstimateLiteLLM(BaseModel):
    """Structured confidence response used by the LiteLLM graph populator."""
    # CRG's class (``litellm_models.py``), name and docstring verbatim: they
    # are sent as the JSON schema's name and description.
    confidence: float = Field(description="calibrated confidence on the scale specified in the prompt")
    rationale: str = Field(description="brief justification for the confidence estimate")


def parse_estimate(reply: Optional[str]) -> ConfidenceEstimateLiteLLM:
    """The reply as a :class:`ConfidenceEstimateLiteLLM` on the scale, whole number
    (``_validate_raw_confidence``); ValueError otherwise."""
    if not isinstance(reply, str) or not reply:
        raise ValueError("response is missing structured output content")
    estimate = ConfidenceEstimateLiteLLM.model_validate_json(reply)
    if not SCALE_MIN <= estimate.confidence <= SCALE_MAX:
        raise ValueError(f"Confidence must be between {SCALE_MIN} and {SCALE_MAX}: {estimate.confidence}")
    if not float(estimate.confidence).is_integer():
        raise ValueError(f"Confidence must be a whole number: {estimate.confidence}")
    return estimate


def rescale(confidence: float) -> float:
    """``rescale_confidence``: the scale onto [0, 1]."""
    return (confidence - SCALE_MIN) / (SCALE_MAX - SCALE_MIN)
