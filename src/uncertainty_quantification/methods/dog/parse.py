"""The DAG of the builder's reply: DoG's reference code ``op`` and ``sp``
(the playground bundle), ported line by line.

``op`` (:func:`reply_object`): the reply stripped; inside its first
```` ``` ```` (or ```` ```json ````) fence when it has one; from its first
"{" to its last "}", parsed as JSON; an object, else nothing.
``sp`` (:func:`parse_dag`): that object when it has the keys ``nodes`` and
``answer_node_id`` (any value), else no DAG: the query has no DoG score.
"""

import json
import re
from typing import Any, Dict, Optional

_FENCE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def _no_constant(name: str) -> Any:
    """JSON.parse knows no NaN or Infinity."""
    raise ValueError(f"not JSON: {name}")


def reply_object(reply: Optional[str]) -> Optional[Dict[str, Any]]:
    """``op``: the JSON object of *reply*, None without one."""
    if not reply:
        return None
    text = reply.strip()
    fence = _FENCE.search(text)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start:end + 1], parse_constant=_no_constant)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def parse_dag(reply: Optional[str]) -> Optional[Dict[str, Any]]:
    """``sp``: the DAG of *reply*, None when it has none."""
    dag = reply_object(reply)
    if dag is None or "nodes" not in dag or "answer_node_id" not in dag:
        return None
    return dag
