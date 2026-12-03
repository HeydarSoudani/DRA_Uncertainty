"""Progress bars of the run stages (generate, belief, eval).

On a terminal the bars redraw in place.  Off a terminal (an sbatch ``.out``
file) every redraw would be appended verbatim, so the bars are off there and
each finished item prints one line instead:

* :class:`WorkerBars`: one bar per worker (generate: per GPU worker or the
  one sequential worker; belief: per belief thread), the postfix naming the
  worker's current query and step; off a terminal one line per finished
  query, and a line per busy worker when no query finished for a while.
* :class:`StepBar` / :func:`step_iter`: one bar per eval step (loading the
  results, the judge calls); off a terminal one line when the step ends.
"""

import sys
import threading
import time
from typing import Iterable, Iterator, List, Optional, Tuple, TypeVar

from tqdm import tqdm

T = TypeVar("T")

_WORKER_FORMAT = "{desc} {percentage:3.0f}%|{bar}| {n}/{total} [{elapsed}<{remaining}{postfix}]"
_QUEUE_WORKER_FORMAT = "{desc} {n} done [{elapsed}{postfix}]"
_STEP_FORMAT ="{desc} {percentage:3.0f}%|{bar}| {n}/{total} [{elapsed}<{remaining}]"


def live_bars() -> bool:
    """Whether bars redraw in place: stdout is a terminal."""
    return sys.stdout.isatty()


def _elapsed(start: float) -> str:
    return tqdm.format_interval(time.time() - start)


def _since(seconds: float) -> str:
    return tqdm.format_interval(seconds)


class WorkerBars:
    """One bar per worker, ``[{label} i]``, with the worker's current query
    and step as its postfix.  Thread-safe.

    Args:
        totals: The number of queries of each worker.
        label: The bar name ("Worker", "Belief").
        live: Redraw in place; None: :func:`live_bars`.  Off, each finished
            query prints one line.
        queue_workers: The workers (this many) take their queries from one
            queue; *totals* is then one number, the queries of all of them.
            Each bar counts its worker's finished queries without a total;
            each finished line counts against the queries of all workers.
        quiet_report: Off a terminal, every this many seconds without a
            finished query, one line per busy worker: its query, step and
            how long it has been on that step.  None: no such lines.
    """

    def __init__(self, totals: List[int], label: str, live: Optional[bool] = None, *,
                 queue_workers: Optional[int] = None, quiet_report: Optional[float] = None):
        self.label = label
        self.live = live_bars() if live is None else live
        self.queue_total: Optional[int] = None
        if queue_workers is not None:
            self.queue_total = sum(totals)
            totals = [None] * queue_workers
        self.totals = list(totals)
        self.done_counts = [0] * len(totals)
        self._lock = threading.Lock()
        fmt = _WORKER_FORMAT if self.queue_total is None else _QUEUE_WORKER_FORMAT
        self.bars = [
            tqdm(total=t, position=i, leave=True, desc=f"[{label} {i}]", bar_format=fmt,
                 dynamic_ncols=True, disable=not self.live)
            for i, t in enumerate(self.totals)
        ]
        if self.live:
            for bar in self.bars:
                bar.set_postfix_str("init", refresh=True)
        # Off a terminal: each worker's status and since when (None: idle),
        # for the quiet report.
        self._status: List[Optional[Tuple[str, float]]] = [None] * len(self.totals)
        self._last_done = time.time()
        self._stop = threading.Event()
        self._reporter: Optional[threading.Thread] = None
        if quiet_report and not self.live:
            self._reporter = threading.Thread(target=self._report_quiet, args=(quiet_report,),
                                              name="worker-bars-quiet-report", daemon=True)
            self._reporter.start()

    def status(self, worker: int, text: str) -> None:
        """The worker's current query and step, e.g. ``q12, turn 3/20, search``."""
        with self._lock:
            if self.live:
                self.bars[worker].set_postfix_str(text, refresh=True)
            else:
                self._status[worker] = (text, time.time())

    def done(self, worker: int, qid: str, text: str) -> None:
        """The worker finished query *qid* (saved or not, *text* says)."""
        with self._lock:
            self.done_counts[worker] += 1
            if self.live:
                bar = self.bars[worker]
                bar.update(1)
                bar.set_postfix_str(f"{qid}, {text}", refresh=True)
                return
            self._status[worker] = None
            self._last_done = time.time()
            if self.queue_total is None:
                count = f"{self.done_counts[worker]}/{self.totals[worker]}"
            else:
                count = f"{sum(self.done_counts)}/{self.queue_total}"
            print(f"[{self.label} {worker}] {count} done ({qid}, {text})", flush=True)

    def _report_quiet(self, interval: float) -> None:
        """The quiet report thread (see *quiet_report*)."""
        while not self._stop.wait(interval):
            with self._lock:
                now = time.time()
                if now - self._last_done < interval:
                    continue
                busy = [(i, s) for i, s in enumerate(self._status) if s is not None]
                lines = [f"[{self.label} {i}] still on {text} ({_since(now - since)})" for i, (text, since) in busy]
                print(f"[{self.label}] no query finished for {_since(now - self._last_done)}"
                      + "".join(f"\n  {line}" for line in lines), flush=True)

    def write(self, message: str) -> None:
        """A line above the bars (without scrambling them)."""
        with self._lock:
            if self.live:
                tqdm.write(message)
            else:
                print(message, flush=True)

    def close(self) -> None:
        self._stop.set()
        for bar in self.bars:
            bar.close()


class StepBar:
    """One bar for one eval step; off a terminal one line when it closes."""

    def __init__(self, total: int, desc: str, unit: str = "it"):
        self.desc, self.total, self.n = desc, total, 0
        self.live = live_bars()
        self.start = time.time()
        self.bar = tqdm(total=total, desc=desc, unit=unit, bar_format=_STEP_FORMAT,
                        dynamic_ncols=True, disable=not self.live)

    def update(self, n: int = 1) -> None:
        self.n += n
        self.bar.update(n)

    def close(self) -> None:
        self.bar.close()
        if not self.live:
            print(f"{self.desc} {self.n}/{self.total} done [{_elapsed(self.start)}]", flush=True)

    def __enter__(self) -> "StepBar":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def step_iter(iterable: Iterable[T], total: int, desc: str, unit: str = "it") -> Iterator[T]:
    """*iterable* under a :class:`StepBar`."""
    with StepBar(total, desc, unit) as bar:
        for item in iterable:
            yield item
            bar.update()
