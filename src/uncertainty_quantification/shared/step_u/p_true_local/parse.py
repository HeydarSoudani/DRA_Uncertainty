"""P(True) of each labelled reply line (``Documents: True``, ``Step: False``)
from the reply's token logprobs.

The ``p_true`` rule (DoG K.1, ``methods.p_true.parse``), read per line: on
a line whose label (the text before its first ``:``) is a claim's label, at
the first token position after the colon with a True or False candidate,
P(True) = mass(True) / (mass(True) + mass(False)).  A token belongs to the
line it starts on; a token that holds the colon and the verdict (": True")
counts as after the colon.  Labels are matched by their last word,
lowercased, markdown and numbering ignored ("**Documents**", "1. Step").

A reply with one claim and no labelled line falls back to the ``p_true``
rule over the whole reply (its first True/False position).
"""

import re
from typing import Any, Dict, Iterable, List, Optional

from uncertainty_quantification.methods.p_true.parse import FALSE_TOKEN, TRUE_TOKEN, PTrue, normalize_token, p_true


def _field(obj: Any, name: str) -> Any:
    """*name* of an SDK object or a dict."""
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _label(text: str) -> str:
    """The last word of *text*, lowercased ("" when none)."""
    words = re.sub(r"[^a-z]+", " ", text.lower()).split()
    return words[-1] if words else ""


def _at(entry: Any, position: int) -> Optional[PTrue]:
    """P(True) at one position, None without a True or False candidate."""
    import math

    true_mass = false_mass = 0.0
    for candidate in _field(entry, "top_logprobs") or []:
        token = normalize_token(_field(candidate, "token"))
        if token == TRUE_TOKEN:
            true_mass += math.exp(_field(candidate, "logprob"))
        elif token == FALSE_TOKEN:
            false_mass += math.exp(_field(candidate, "logprob"))
    if true_mass + false_mass > 0:
        return PTrue(true_mass / (true_mass + false_mass), position, true_mass, false_mass)
    return None


def labelled_p_true(content_logprobs: Optional[Iterable[Any]], labels: List[str]) -> Dict[str, Optional[PTrue]]:
    """P(True) per label of *labels* (module docstring); None where not read."""
    entries = list(content_logprobs or [])
    wanted = {label.lower(): label for label in labels}
    out: Dict[str, Optional[PTrue]] = {label: None for label in labels}
    line = ""      # the current line's text before the token
    for position, entry in enumerate(entries):
        token = _field(entry, "token") or ""
        head = None
        if ":" in line:
            head = line.split(":", 1)[0]
        elif ":" in token and token.split(":", 1)[1].strip():
            head = (line + token).split(":", 1)[0]
        if head is not None:
            label = wanted.get(_label(head))
            if label is not None and out[label] is None:
                out[label] = _at(entry, position)
        line = (line + token).rsplit("\n", 1)[-1] if "\n" in token else line + token
    if len(labels) == 1 and out[labels[0]] is None:
        out[labels[0]] = p_true(entries)
    return out
