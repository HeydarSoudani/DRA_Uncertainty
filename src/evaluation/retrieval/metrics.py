"""The ``retrieval`` group: its metric names and its log line."""

from typing import List, Optional

from ..shared.log import get, val
from ..shared.result import Row

GROUP = "retrieval"

RECALL = "Recall@N"
PRECISION = "Precision@N"
N_SEEN = "N (docs seen)"
ENTITY_RECALL = "Entity Recall@N"


def log_line(rows: List[Row]) -> Optional[str]:
    """``retrieval    Recall@N 0.412 | Precision@N 0.081 (N 38.5)``, always
    shown; ``| Entity Recall@N 0.583`` after Recall@N when that row exists."""
    entity = (f" | Entity Recall@N {val(rows, GROUP, ENTITY_RECALL)}"
              if get(rows, GROUP, ENTITY_RECALL) is not None else "")
    return (f"retrieval    Recall@N {val(rows, GROUP, RECALL)}{entity}"
            f" | Precision@N {val(rows, GROUP, PRECISION)}"
            f" (N {val(rows, GROUP, N_SEEN, 1)})")
