"""The label of a sufficient-context autorater reply.

The prompt (App. C.1) asks for ``### EXPLANATION`` then a JSON evaluation,
as its example ends: ``{"Sufficient Context": 1}``.  The paper does not say
how the label is read; here it is the last JSON object of the reply with a
``"Sufficient Context"`` key whose value is 0 or 1 (an integer, or the
string "0" / "1"); a reply without one has no label.
"""

import json
import re
from typing import Optional

_OBJECT = re.compile(r"\{[^{}]*\}")
KEY = "Sufficient Context"


def sufficiency_label(reply: Optional[str]) -> Optional[int]:
    """1 (sufficient), 0 (insufficient), or None when the reply states neither."""
    label = None
    for m in _OBJECT.finditer(reply or ""):
        try:
            value = json.loads(m.group(0))
        except ValueError:
            continue
        if not isinstance(value, dict) or KEY not in value:
            continue
        v = value[KEY]
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)) and v in (0, 1):
            label = int(v)
        elif isinstance(v, str) and v.strip() in ("0", "1"):
            label = int(v.strip())
    return label
