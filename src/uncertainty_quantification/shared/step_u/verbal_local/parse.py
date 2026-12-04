"""The probability of each labelled reply line (``Documents: 0.8``,
``Step: 0.35``).

On a line starting with a claim's label (markdown and numbering ignored)
then ``:`` or ``=``, the first number; a number above 1 and at most 100 is
read as a percentage, as ``verb_1s`` reads its P lines
(``methods.verb_1s.parse``); the value is clipped to [0, 1].  The first
such line of a label counts.  A reply with one claim and no labelled line
is read from a line holding only a number.
"""

import re
from typing import Dict, List, Optional

_NUMBER = r"([0-9]*\.?[0-9]+)"
_BARE = re.compile(r"^[\s*_]*" + _NUMBER + r"\s*%?[\s*_]*$", re.MULTILINE)


def _value(text: str) -> float:
    value = float(text)
    if 1 < value <= 100:
        value /= 100
    return max(0.0, min(1.0, value))


def labelled_probabilities(reply: Optional[str], labels: List[str]) -> Dict[str, Optional[float]]:
    """The probability per label of *labels* (module docstring); None where
    not read."""
    out: Dict[str, Optional[float]] = {label: None for label in labels}
    for label in labels:
        line = re.compile(r"^[\s*_#>\-\d.()]*" + re.escape(label) + r"[\s*_]*[:=][\s*_]*" + _NUMBER,
                          re.IGNORECASE | re.MULTILINE)
        m = line.search(reply or "")
        if m:
            out[label] = _value(m.group(1))
    if len(labels) == 1 and out[labels[0]] is None:
        m = _BARE.search(reply or "")
        if m:
            out[labels[0]] = _value(m.group(1))
    return out
