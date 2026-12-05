"""One FAISS index searched by several threads, their queries in batches.

The generate stage runs its queries in threads that share one retriever
(``pipeline.generate_stage``).  A flat index is scanned whole for every
search, so searches one by one would queue behind each other; one FAISS call
for the queries waiting together costs about one search.  The first waiting
thread runs the batch (at most :data:`MAX_BATCH` queries) while the others
wait; the queries that arrive meanwhile make the next batch.  One thread
alone searches one query at a time, as without this class.

The scores of a query in a batch can differ from its scores alone in the
last float bits (FAISS's kernels for one and for several queries), so two
documents with almost equal scores can swap ranks.  Measured 2026-12-04 on the
BrowseComp-Plus flat index (faiss 1.14, 256 queries): the top 5 never changed;
the top 100 of 1 to 2 queries in 256 did.  On the 60 GB TRQA wiki index (32
queries, batches of 8): the top 5 never changed, the top 100 of 3 did.
"""

import threading
from typing import List, Optional, Tuple

import numpy as np

#: The most queries of one FAISS call.  Measured 2026-12-04 (faiss 1.14, flat
#: index, 16 OpenMP threads): 8 queries cost about one search (BrowseComp-Plus
#: 90 ms vs 77 ms; the 60 GB TRQA wiki index 757 ms vs 743 ms); 16 were slower
#: per batch than 8 (TRQA: 4.9 s, more per query than 8).
MAX_BATCH = 8


class _Request:
    """One query's search: its embedding, its k, then its result or error."""

    __slots__ = ("emb", "k", "scores", "ids", "error", "done")

    def __init__(self, emb: np.ndarray, k: int) -> None:
        self.emb = emb
        self.k = k
        self.scores: Optional[np.ndarray] = None
        self.ids: Optional[np.ndarray] = None
        self.error: Optional[BaseException] = None
        self.done = False

    def result(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.error is not None:
            raise self.error
        return self.scores, self.ids


class BatchedIndexSearch:
    """``index.search`` for one query at a time, safe in several threads;
    the queries waiting together are searched in one call (module docstring).

    Args:
        index: The FAISS index, or a ``GpuFlatIndex`` (``search(queries, k)``;
            read only while searched).
        max_batch: The most queries of one call; 1 searches one at a time.
        threads: FAISS's OpenMP threads for a CPU index (None: OpenMP's
            default).  Set in the thread that runs each call: OpenMP keeps
            the setting per thread, and the calls run in the query threads.
    """

    def __init__(self, index, max_batch: int = MAX_BATCH, threads: Optional[int] = None) -> None:
        if max_batch < 1:
            raise ValueError(f"max_batch {max_batch}: must be 1 or more")
        self.index = index
        self.max_batch = max_batch
        self.threads = threads
        self._cond = threading.Condition()
        self._pending: List[_Request] = []
        self._busy = False

    def search(self, emb: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """The scores and ids of one query, as ``index.search(emb, k)``:
        *emb* of shape (1, d), both results of shape (1, k)."""
        request = _Request(np.ascontiguousarray(emb, dtype=np.float32).reshape(1, -1), int(k))
        with self._cond:
            self._pending.append(request)
        # Queries are searched in arrival order: a thread whose query is not
        # in the batch it runs runs the next one, until its own is done.
        while True:
            with self._cond:
                while not request.done and self._busy:
                    self._cond.wait()
                if request.done:
                    return request.result()
                self._busy = True
                batch = self._pending[: self.max_batch]
                del self._pending[: self.max_batch]
            try:
                self._run(batch)
            finally:
                with self._cond:
                    self._busy = False
                    self._cond.notify_all()

    def _run(self, batch: List[_Request]) -> None:
        """Search *batch* in one call and give each request its rows."""
        try:
            if self.threads:
                import faiss
                faiss.omp_set_num_threads(self.threads)
            k = max(r.k for r in batch)
            scores, ids = self.index.search(np.vstack([r.emb for r in batch]), k)
            for i, r in enumerate(batch):
                r.scores, r.ids = scores[i : i + 1, : r.k], ids[i : i + 1, : r.k]
        except BaseException as exc:  # noqa: BLE001 - every waiting query gets the error
            for r in batch:
                r.error = exc
        finally:
            for r in batch:
                r.done = True
