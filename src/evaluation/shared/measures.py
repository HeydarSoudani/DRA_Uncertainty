"""The measures of the evaluation, one copy each (``auroc`` and ``brier``
also used by ``training_component.belief_model.rl``).

    auroc         AUROC of a score for a binary label (Mann-Whitney U, ties
                  as halves); NaN when one class is missing
    brier         mean squared error of a probability against the label
    ece           expected calibration error of a probability against the
                  label (ECE_BINS equal-width bins)
    prr           prediction rejection ratio of a score for a quality in
                  [0, 1]: a binary label or a graded one, over rejection
                  up to PRR_MAX_REJECTION (PRR@0.5; ties by expectation);
                  NaN when the quality is constant
    tau_b         Kendall's tau-b; NaN with fewer than two items or one class
    mean          the mean, NaN when empty
    mean_or_none  the mean of the defined values (None and NaN left out),
                  None when there is none
    bootstrap_ci  percentile CI of a statistic over resampled queries

The CIs resample queries (the unit that is independent), never the items
within a query: the caller passes one group of items per query.
"""

import math
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import kendalltau, rankdata

#: Equal-width bins of :func:`ece` over [0, 1] (Guo et al. 2017).
ECE_BINS = 10

#: Largest share of the queries :func:`prr` rejects (PRR@0.5: Vashurin et al.
#: 2025; LM-Polygraph's ``PredictionRejectionArea(max_rejection=0.5)``).
PRR_MAX_REJECTION = 0.5

#: Resamples of the bootstrap and its seed (fixed, so a rerun gives the same CI).
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 0


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    """AUROC of score *s* for the binary label *y* (Mann-Whitney U, ties as
    halves); NaN when one class is missing."""
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    if pos == 0 or neg == 0:
        return math.nan
    ranks = rankdata(s)
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def brier(y: np.ndarray, s: np.ndarray) -> float:
    """Mean of (s - y)^2; NaN when empty."""
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    return float(((s - y) ** 2).mean()) if len(y) else math.nan


def ece(y: np.ndarray, s: np.ndarray, bins: int = ECE_BINS) -> float:
    """Expected calibration error of the probability *s* (that the label is
    1) against the binary label *y*: the queries fall in *bins* equal-width
    bins of [0, 1] (the last one closed, so 1.0 is in it), and ECE is the
    mean over bins, weighted by their size, of |accuracy - mean s|; empty
    bins add nothing.  NaN when empty."""
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    if not len(y):
        return math.nan
    idx = np.clip(np.floor(np.round(s * bins, 9)).astype(int), 0, bins - 1)  # round: 0.3 * 10 is bin 3
    total = 0.0
    for b in np.unique(idx):
        in_bin = idx == b
        total += in_bin.sum() * abs(y[in_bin].mean() - s[in_bin].mean())
    return float(total / len(y))


def prr(y: np.ndarray, s: np.ndarray, max_rejection: float = PRR_MAX_REJECTION) -> float:
    """Prediction rejection ratio of score *s* (higher = more likely
    correct) for the quality *y* in [0, 1] of each answer: a binary label
    (correct or not) or a graded one (Malinin et al. 2017; LM-Polygraph,
    Fadeeva et al. 2023, which uses it with graded qualities such as ROUGE),
    over rejection up to *max_rejection* of the queries (PRR@0.5 by default,
    as Vashurin et al. 2025 and LM-Polygraph's
    ``PredictionRejectionArea(max_rejection=0.5)``).

    The queries are rejected least confident first; q(k) is the mean quality
    of the k kept.  With r = floor(max_rejection * n) points, k runs over
    n .. n - r + 1 (0 to r - 1 rejected, as LM-Polygraph), and AUC is the
    mean of q(k) over them.  Random rejection keeps the mean quality p at
    every k; the oracle rejects the lowest quality first (for a binary label,
    the wrong answers: q(k) = min(1, n p / k)), its AUC taken over the same
    k.  PRR = (AUC - p) / (AUC_oracle - p): 1 for the oracle ranking, 0 for
    a random one, below 0 for a worse one.  Tied scores count by expectation
    over their orders (within a block of equal scores, the quality kept
    grows linearly), as :func:`auroc` counts ties as halves, so the result
    does not depend on the input order (LM-Polygraph breaks ties by input
    order).  p is the exact random baseline (LM-Polygraph averages random
    shuffles), and *y* is not rescaled (the ratio does not change under an
    affine rescaling of the quality, LM-Polygraph's min-max one included).
    NaN when the quality is constant (the oracle is then random), when r < 2
    (one point, where every ranking keeps p) or when empty."""
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    n = len(y)
    r = int(max_rejection * n)
    if n == 0 or r < 2 or np.all(y == y[0]):
        return math.nan
    # Tie blocks in descending score order: their sizes and quality sums.
    _, block, size = np.unique(-s, return_inverse=True, return_counts=True)
    block = block.ravel()
    quality = np.bincount(block, weights=y, minlength=len(size))
    end = np.cumsum(size)                       # kept count at the end of each block
    quality_before = np.cumsum(quality) - quality
    k = np.arange(n - r + 1, n + 1)             # the kept counts on the curve
    b = np.searchsorted(end, k, side="left")    # the block the k-th kept query falls in
    kept_quality = quality_before[b] + (k - (end[b] - size[b])) * quality[b] / size[b]
    p = float(y.mean())
    auc = float(np.mean(kept_quality / k))
    auc_oracle = float(np.mean(np.cumsum(np.sort(y)[::-1])[k - 1] / k))
    return (auc - p) / (auc_oracle - p)


def tau_b(s: np.ndarray, y: np.ndarray) -> float:
    """Kendall's tau-b of *s* and *y*; NaN with fewer than two items or a
    constant *y*."""
    y = np.asarray(y, dtype=float)
    if len(y) < 2 or len(set(y.tolist())) < 2:
        return math.nan
    return float(kendalltau(s, y)[0])


def mean(values: Sequence[float]) -> float:
    """The mean of *values*, NaN when empty."""
    return float(np.mean(values)) if len(values) else math.nan


def mean_or_none(values: Iterable[Optional[float]], digits: Optional[int] = None) -> Optional[float]:
    """The mean of the defined *values* (None and NaN left out), rounded to
    *digits* when given; None when there is none."""
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return None
    m = sum(vals) / len(vals)
    return round(m, digits) if digits is not None else m


def _resamples(n: int, resamples: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(resamples, n))


def bootstrap_ci(groups: List, stat: Callable[[List], float], level: float = 0.95,
                 resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED) -> Tuple[float, float]:
    """Percentile CI of ``stat(groups)`` over *resamples* resamples of
    *groups* (one group per query, drawn with replacement); resamples where
    the statistic is NaN are left out.  ``(nan, nan)`` with fewer than two
    groups or no defined resample."""
    if len(groups) < 2:
        return math.nan, math.nan
    values = [stat([groups[i] for i in idx]) for idx in _resamples(len(groups), resamples, seed)]
    values = np.array([v for v in values if not math.isnan(v)])
    if not len(values):
        return math.nan, math.nan
    alpha = (1 - level) / 2
    return float(np.quantile(values, alpha)), float(np.quantile(values, 1 - alpha))
