"""Progress bars of the run stages (generate, belief, eval; belief training).

On a terminal the bars redraw in place.  Off a terminal (an sbatch ``.out``
file) every redraw would be appended verbatim, so the bars are off there and
each finished item prints one line instead:

* :class:`WorkerBars`: one cumulative bar over the queries of all workers
  (generate: the GPU or API agent threads, or the one sequential worker;
  uq: the scoring threads), its postfix the busy workers and the saved and
  failed counts, with a few lines under it naming the workers longest on
  their current step; failed queries print above the bar.  Off a terminal
  one line per finished query, and a line per busy worker when no query
  finished for a while.
* :class:`StepBar` / :func:`step_iter`: one bar per eval step (loading the
  results, the judge calls); off a terminal one line when the step ends
  (and, with *report_every*, one line each time that share of it is done).
* :func:`elapsed_eta`: the elapsed and remaining time of a loop that prints
  its own lines (belief training's SFT steps and RL iterations).
"""

import sys
import threading
import time
from typing import Iterable, Iterator, List, Optional, Tuple, TypeVar

from tqdm import tqdm

T = TypeVar("T")

_MAIN_FORMAT = "{desc} {percentage:3.0f}%|{bar}| {n}/{total} [{elapsed}<{remaining}, {rate_fmt}{postfix}]"
_LINE_FORMAT = "{desc}"
_STEP_FORMAT = "{desc} {percentage:3.0f}%|{bar}| {n}/{total} [{elapsed}<{remaining}]"

#: Lines under the cumulative bar: the workers longest on their current step.
SLOWEST_SHOWN = 4
#: Seconds between redraws of the bar and the worker lines (elapsed times).
_REFRESH_SECONDS = 1.0


def live_bars() -> bool:
    """Whether bars redraw in place: stdout is a terminal."""
    return sys.stdout.isatty()


def _elapsed(start: float) -> str:
    return tqdm.format_interval(time.time() - start)


def _since(seconds: float) -> str:
    return tqdm.format_interval(seconds)


def elapsed_eta(elapsed: float, done: float, total: float) -> str:
    """``elapsed<remaining`` as tqdm writes it (``1:02:00<2:30:00``), the
    remaining time at the rate so far (``?`` before any progress)."""
    left = "?" if done <= 0 else _since(elapsed / done * max(total - done, 0))
    return f"{_since(elapsed)}<{left}"


class WorkerBars:
    """One cumulative bar over the queries of all workers, ``[{label}]``.
    Thread-safe.

    On a terminal, the bar counts the finished queries of all workers (with
    ETA and rate); its postfix gives the busy workers and the saved and
    failed counts.  Under it, up to :data:`SLOWEST_SHOWN` lines name the busy
    workers longest on their current step (query, step, time on it).  A
    failed query prints one line above the bar.

    Off a terminal, each finished query prints one line with the count over
    all workers; every *quiet_report* seconds without a finished query, one
    line per busy worker.

    Args:
        total: The number of queries of all workers.
        label: The bar name ("Worker", the uq method).
        workers: The number of workers.
        live: Redraw in place; None: :func:`live_bars`.
        quiet_report: Off a terminal, the seconds without a finished query
            before the busy workers are printed.  None: no such lines.
    """

    def __init__(self, total: int, label: str, workers: int = 1, live: Optional[bool] = None, *,
                 quiet_report: Optional[float] = None):
        self.label = label
        self.live = live_bars() if live is None else live
        self.total = total
        self.n_done = 0
        self.n_failed = 0
        self._lock = threading.Lock()
        # Each worker's status and since when (None: idle).
        self._status: List[Optional[Tuple[str, float]]] = [None] * workers
        self._last_done = time.time()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.bar = tqdm(total=total, position=0, leave=True, desc=f"[{label}]", unit="q", bar_format=_MAIN_FORMAT,
                        dynamic_ncols=True, disable=not self.live)
        self.lines = [
            tqdm(total=0, position=i + 1, leave=False, bar_format=_LINE_FORMAT, desc="",
                 dynamic_ncols=True, disable=not self.live)
            for i in range(min(SLOWEST_SHOWN, workers))
        ]
        if self.live:
            self._redraw()
            self._thread = threading.Thread(target=self._refresh, name="worker-bars-refresh", daemon=True)
        elif quiet_report:
            self._thread = threading.Thread(target=self._report_quiet, args=(quiet_report,),
                                            name="worker-bars-quiet-report", daemon=True)
        if self._thread is not None:
            self._thread.start()

    def status(self, worker: int, text: str) -> None:
        """The worker's current query and step, e.g. ``q12, turn 3/20, search``."""
        with self._lock:
            self._status[worker] = (text, time.time())
            if self.live:
                self._redraw()

    def done(self, worker: int, qid: str, text: str, ok: bool = True) -> None:
        """The worker finished query *qid*: saved (*ok*) or failed, *text* says
        how."""
        with self._lock:
            self.n_done += 1
            self.n_failed += not ok
            self._status[worker] = None
            self._last_done = time.time()
            if self.live:
                if not ok:
                    tqdm.write(f"[{self.label} {worker}] {qid}: {text}")
                self.bar.update(1)
                self._redraw()
                return
            print(f"[{self.label} {worker}] {self.n_done}/{self.total} done ({qid}, {text})", flush=True)

    def _redraw(self) -> None:
        """The bar's postfix and the worker lines (under the lock)."""
        now = time.time()
        # Longest on its current step first.
        busy = sorted((s[1], i, s[0]) for i, s in enumerate(self._status) if s is not None)
        self.bar.set_postfix_str(f"busy {len(busy)}/{len(self._status)} | saved {self.n_done - self.n_failed}, "
                                 f"failed {self.n_failed}", refresh=True)
        for k, line in enumerate(self.lines):
            if k < len(busy):
                since, i, text = busy[k]
                line.set_description_str(f"  [{self.label} {i}] {text} ({_since(now - since)})", refresh=True)
            else:
                line.set_description_str("", refresh=True)

    def _refresh(self) -> None:
        """The redraw thread on a terminal: elapsed times keep moving."""
        while not self._stop.wait(_REFRESH_SECONDS):
            with self._lock:
                self._redraw()

    def _report_quiet(self, interval: float) -> None:
        """The quiet report thread off a terminal (see *quiet_report*)."""
        while not self._stop.wait(interval):
            with self._lock:
                now = time.time()
                if now - self._last_done < interval:
                    continue
                busy = [(i, s) for i, s in enumerate(self._status) if s is not None]
                lines = [f"[{self.label} {i}] still on {text} ({_since(now - since)})" for i, (text, since) in busy]
                print(f"[{self.label}] {self.n_done}/{self.total} done, no query finished for "
                      f"{_since(now - self._last_done)}" + "".join(f"\n  {line}" for line in lines), flush=True)

    def write(self, message: str) -> None:
        """A line above the bars (without scrambling them)."""
        with self._lock:
            if self.live:
                tqdm.write(message)
            else:
                print(message, flush=True)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        with self._lock:
            for line in self.lines:
                line.close()
            self.bar.close()


class StepBar:
    """One bar for one eval step; off a terminal one line when it closes,
    and with *report_every* (a share of *total*, e.g. 0.1) one line each
    time that share more is done."""

    def __init__(self, total: int, desc: str, unit: str = "it", report_every: Optional[float] = None):
        self.desc, self.total, self.n = desc, total, 0
        self.live = live_bars()
        self.start = time.time()
        self._lock = threading.Lock()
        self._step = max(1, round(total * report_every)) if report_every and total else None
        self._next = self._step
        self.bar = tqdm(total=total, desc=desc, unit=unit, bar_format=_STEP_FORMAT,
                        dynamic_ncols=True, disable=not self.live)

    def update(self, n: int = 1) -> None:
        """Thread-safe."""
        with self._lock:
            self.n += n
            self.bar.update(n)
            if self.live or self._step is None or self.n >= self.total or self.n < self._next:
                return
            while self._next <= self.n:
                self._next += self._step
            print(f"{self.desc} {self.n}/{self.total} [{_elapsed(self.start)}]", flush=True)

    def close(self) -> None:
        self.bar.close()
        if not self.live:
            print(f"{self.desc} {self.n}/{self.total} done [{_elapsed(self.start)}]", flush=True)

    def __enter__(self) -> "StepBar":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def step_iter(iterable: Iterable[T], total: int, desc: str, unit: str = "it",
              report_every: Optional[float] = None) -> Iterator[T]:
    """*iterable* under a :class:`StepBar` (*report_every*: see there)."""
    with StepBar(total, desc, unit, report_every=report_every) as bar:
        for item in iterable:
            yield item
            bar.update()
