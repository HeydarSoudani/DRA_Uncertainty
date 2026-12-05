"""Work of several threads done in batches on one thread: index searches.

The generate stage runs its queries in threads that share one retriever
(``pipeline.generate_stage``).  A flat index is scanned whole for every
search, so searches one by one would queue behind each other; one call for
the queries waiting together costs about one search.  :class:`BatchThread`
runs such calls on one thread of its own: a query thread submits its query
and waits for the result, and the queries that arrive during a call make the
next one (at most ``max_batch``).  One query thread alone searches one query
at a time, as without batching.

FAISS's OpenMP threads are set once, on that thread: libgomp keeps a pool of
threads per calling thread, so calls from every query thread would start a
pool each (about 200 more OS threads with 32 query threads, measured).

Each query's rows are ordered by score, then by document id: FAISS and
``GpuFlatIndex`` order exact ties differently, so this one order makes their
results the same.  The index is searched for :data:`TIE_MARGIN` more rows
than asked, so the rows tied at the k-th score are chosen by id as well;
with more than ``TIE_MARGIN + 1`` rows tied there, which of them FAISS
returned is its choice.  k is at most the index's size.

The scores of a query in a batch can differ from its scores alone in the
last float bits (FAISS's kernels for one and for several queries), so two
documents with almost equal scores can swap ranks.  Measured 2026-12-04 on the
BrowseComp-Plus flat index (256 queries): the top 5 never changed; the top 100
of 1 to 2 queries in 256 did.  On the 60 GB TRQA wiki index (32 queries,
batches of 8): the top 5 never changed, the top 100 of 3 did.
"""

import queue
import threading
import weakref
from concurrent.futures import Future
from typing import Any, List, Optional, Tuple

import faiss
import numpy as np

#: The most queries of one FAISS call on the CPU.  Measured 2026-12-04 (flat
#: index, 16 OpenMP threads): 8 queries cost about one search (BrowseComp-Plus
#: 90 ms vs 77 ms; the 60 GB TRQA wiki index 757 ms vs 743 ms); 16 were slower
#: per batch than 8 (TRQA: 4.9 s, more per query than 8).
MAX_BATCH = 8

#: Rows searched beyond a batch's largest k, so ties at the k-th score are
#: cut by id (module docstring).
TIE_MARGIN = 16

_STOP = object()


class BatchThread:
    """``submit(item)`` from several threads; the items are handled in
    batches by :meth:`_run` on one thread of this object's own.

    The thread starts at the first item and stops at :meth:`close` or when
    the object is dropped; it is a daemon, so it never keeps the process
    alive.  An error of a batch reaches every caller of that batch, each as a
    ``RuntimeError`` of its own raised from it.

    Args:
        name: The thread's name (also in the errors).
        max_batch: The most items of one batch; 1 handles one at a time.
    """

    def __init__(self, name: str, max_batch: int) -> None:
        if max_batch < 1:
            raise ValueError(f"max_batch {max_batch}: must be 1 or more")
        self.name = name
        self.max_batch = max_batch
        self._queue: "queue.SimpleQueue" = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._closed = False
        # The thread holds no reference to this object while it waits, so
        # dropping the object stops it.
        self._stop = weakref.finalize(self, self._queue.put, _STOP)

    def _start(self) -> None:
        """Run once on the thread before its first batch."""

    def _run(self, items: List[Any]) -> List[Any]:
        """The results of *items*, in their order."""
        raise NotImplementedError

    def submit(self, item: Any) -> Any:
        """The result of *item*, once its batch is done."""
        future: Future = Future()
        with self._lock:
            if self._closed:
                raise RuntimeError(f"{self.name}: closed")
            if self._thread is None:
                self._thread = threading.Thread(
                    target=_serve, args=(weakref.ref(self), self._queue, self.max_batch),
                    name=self.name, daemon=True)
                self._thread.start()
            self._queue.put((item, future))
        error = future.exception()
        if error is not None:
            raise RuntimeError(f"{self.name} failed: {error!r}") from error
        return future.result()

    def close(self) -> None:
        """Stop the thread once the items already submitted are done."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            thread = self._thread
        self._stop()
        if thread is not None and thread is not threading.current_thread():
            thread.join()


def _serve(owner_ref, requests: "queue.SimpleQueue", max_batch: int) -> None:
    """The thread of a :class:`BatchThread`: its batches until stopped."""
    start_error: Optional[BaseException] = None
    owner = owner_ref()
    if owner is not None:
        try:
            owner._start()
        except BaseException as exc:  # noqa: BLE001 - every batch gets the error
            start_error = exc
    del owner
    while True:
        batch, stop = [], False
        request = requests.get()
        while True:
            if request is _STOP:
                stop = True
                break
            batch.append(request)
            if len(batch) >= max_batch:
                break
            try:
                request = requests.get_nowait()
            except queue.Empty:
                break
        if batch:
            _run_batch(owner_ref, batch, start_error)
        if stop:
            return


def _run_batch(owner_ref, batch: List[Tuple[Any, Future]], start_error: Optional[BaseException]) -> None:
    """Run one batch and give each caller its result or the batch's error."""
    owner = owner_ref()
    try:
        if start_error is not None:
            raise RuntimeError("the thread's start failed") from start_error
        if owner is None:
            raise RuntimeError("dropped while searching")
        results = owner._run([item for item, _ in batch])
        if len(results) != len(batch):
            raise RuntimeError(f"{len(results)} results for {len(batch)} items")
    except BaseException as exc:  # noqa: BLE001 - every waiting caller gets the error
        for _, future in batch:
            future.set_exception(exc)
    else:
        for (_, future), result in zip(batch, results):
            future.set_result(result)
    finally:
        del owner


class BatchedIndexSearch(BatchThread):
    """``index.search`` for one query at a time, safe in several threads;
    the queries waiting together are searched in one call (module docstring).

    Args:
        index: The FAISS index, or a ``GpuFlatIndex`` (``search(queries, k)``,
            ``ntotal``, ``metric_type``; read only while searched).
        max_batch: The most queries of one call; 1 searches one at a time.
        threads: FAISS's OpenMP threads for a CPU index (None: OpenMP's
            default), set on the searching thread.
    """

    def __init__(self, index, max_batch: int = MAX_BATCH, threads: Optional[int] = None) -> None:
        super().__init__("index-search", max_batch)
        self.index = index
        self.threads = threads
        self.ntotal = int(index.ntotal)
        self.higher_first = index.metric_type == faiss.METRIC_INNER_PRODUCT

    def search(self, emb: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """The scores and ids of one query, as ``index.search(emb, k)``:
        *emb* of shape (1, d), both results of shape (1, min(k, ntotal)),
        ordered by score, then by id."""
        return self.submit((np.ascontiguousarray(emb, dtype=np.float32).reshape(1, -1), int(k)))

    def _start(self) -> None:
        if self.threads:
            faiss.omp_set_num_threads(self.threads)

    def _run(self, items: List[Tuple[np.ndarray, int]]) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Search *items* in one call and give each its rows."""
        k = min(max(want for _, want in items) + TIE_MARGIN, self.ntotal)
        if k < 1:
            empty = (np.empty((1, 0), dtype=np.float32), np.empty((1, 0), dtype=np.int64))
            return [empty] * len(items)
        scores, ids = self.index.search(np.vstack([emb for emb, _ in items]), k)
        results = []
        for row, (_, want) in enumerate(items):
            found = ids[row] >= 0  # FAISS pads a row it cannot fill with -1
            row_scores, row_ids = scores[row][found], ids[row][found]
            order = np.lexsort((row_ids, -row_scores if self.higher_first else row_scores))[:max(want, 0)]
            results.append((row_scores[order][None], row_ids[order][None]))
        return results
