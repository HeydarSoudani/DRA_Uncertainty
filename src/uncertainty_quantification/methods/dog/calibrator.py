"""DoG's calibrator: the reference code's logistic regression, folds, nested
cross-validation and bundled prior (the playground bundle: ``pi``, ``mi``,
``hi``, ``gi``, ``_i``, ``vi``, ``si``, ``bi``, ``xi``, ``Ci``, ``wi``,
``Ti``, ``Ei``, ``_p`` and ``li``), ported from the bundle (DoG Section 3,
Appendix I).

* Model (``_i``): the features standardized on the training rows
  (population standard deviation; a column with no spread keeps scale 1),
  then an L2 logistic regression, C · Σ log loss + ½‖w‖², the intercept
  unpenalized, fitted by Newton's method with a backtracking line search
  (at most 100 steps; warm start from the given weights; a ridge of 1e-12
  on the intercept's Hessian diagonal).  The bundle's loops over rows are
  matrix products here (numpy).
* Choosing C (``Ci``): the grid :data:`C_GRID`, by the log loss of 5-fold
  out-of-fold predictions; the first best C wins.
* Folds (``bi``): stratified, as many of each class per fold as dealing the
  sorted labels round-robin gives, the fold labels of each class shuffled by
  an MT19937 generator seeded with the repeat number (``si``).
* Nested cross-validation (``wi``): 2 repeats of 10 folds; C chosen inside
  each outer training part (5 folds, the repeat's seed); a query's
  confidence is the mean of its 2 out-of-fold predictions.
* One cell (``_p``, :func:`calibrate_cell`): the rows of one cell in order;
  if the labelled ones have at least 10 of each class (``Ei``), each
  labelled row gets its nested out-of-fold confidence ("nested-oof") and
  each unlabelled one the prediction of one fit on every labelled row with
  C chosen on seed 0 (``Ti``, "full-fit"); otherwise every row gets the
  bundled prior's prediction ("prior").
* The bundled prior (``li``, :data:`PRIOR`): "iter52 canonical calibrator,
  gpt-5.4-nano GAIA+GPQA pool (n=365, C=0.5)".

The fit sums in numpy's order, not the bundle's, so its numbers match the
bundle's up to rounding (about 1e-9 on the predictions; the chosen C and
the folds are the same).

Where this port follows the reference code rather than the paper:

* Protocol.  The paper (App. I) fits with L-BFGS (at most 2000 iterations),
  and its main tables use its Protocol 1; this port follows the JS bundle
  (``_p``): Newton's method as above, Protocol 2, nested cross-validation.
* Features (``features.py``).  The paper counts plausibility over the
  inference nodes only; the JS bundle, taken as the ground truth here,
  counts it over every node with an ``independent_plausibility``.
"""

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

#: The bundle's ``ci``.
C_GRID = (0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0)
#: ``Ei``: the fewest rows of each class a fit needs.
MIN_PER_CLASS = 10
#: ``wi``: repeats and outer folds; ``Ci``: inner folds.
REPEATS = 2
OUTER_FOLDS = 10
INNER_FOLDS = 5
#: ``ui``: the machine epsilon of the standardizer's no-spread test.
_EPS = 2.220446049250313e-16


@dataclass
class Model:
    """A fitted calibrator: standardizer and logistic weights."""
    mean: List[float]
    scale: List[float]
    weights: List[float]
    intercept: float


#: The bundle's ``li``, verbatim.
PRIOR = Model(
    mean=[.7712328767123288, .7863013698630137, .2821917808219178, .3835616438356164, 1.2986301369863014,
          2.422620502118736, 1.2876712328767124, .18195918997288874],
    scale=[.3058692764263631, .40991648614633847, .5779847999502608, .7908749617380401, 1.2413529021132177,
           1.245694782607417, 1.6207511539009005, .20835628865279726],
    weights=[.21237076530961765, .3778226539252223, -.5316472538971898, -.1320181888308049, -.0788564111567682,
             -.6395307970441892, -.19659437836898488, .4441666169148978],
    intercept=-.1164051499023825,
)
PRIOR_NOTE = "iter52 canonical calibrator, gpt-5.4-nano GAIA+GPQA pool (n=365, C=0.5)"


# ── Logistic regression ─────────────────────────────────────────────────────

def _sigmoid(z: float) -> float:
    """``di``."""
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    t = math.exp(z)
    return t / (1 + t)


def _sigmoid_array(z: np.ndarray) -> np.ndarray:
    """``di`` on every entry of *z*."""
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1 / (1 + np.exp(-z[pos]))
    t = np.exp(z[~pos])
    out[~pos] = t / (1 + t)
    return out


def _softplus_array(z: np.ndarray) -> np.ndarray:
    """``fi`` on every entry of *z*: log(1 + e^z)."""
    return np.logaddexp(0.0, z)


def _standardizer(X: List[List[float]]):
    """``pi``: each column's mean and population standard deviation (1
    when the column has no spread)."""
    n, p = len(X), len(X[0])
    mean, scale = [0.0] * p, [1.0] * p
    for a in range(p):
        total = 0.0
        for r in range(n):
            total += X[r][a]
        o = total / n
        s = c = 0.0
        for r in range(n):
            d = X[r][a] - o
            s += d
            c += d * d
        var = max(0.0, (c - s * s / n) / n)
        mean[a] = o
        scale[a] = 1.0 if var <= n * _EPS * var + (n * o * _EPS) ** 2 else math.sqrt(var)
    return mean, scale


def _standardize(mean: Sequence[float], scale: Sequence[float], x: Sequence[float]) -> List[float]:
    """``mi``."""
    return [(v - mean[i]) / scale[i] for i, v in enumerate(x)]


def _cholesky_solve(A: np.ndarray, b: np.ndarray) -> Optional[np.ndarray]:
    """``hi``: A⁻¹ b by Cholesky; None when A is not positive definite."""
    try:
        L = np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        return None
    return np.linalg.solve(L.T, np.linalg.solve(L, b))


def _newton(X: np.ndarray, y: np.ndarray, C: float, init: Optional[Sequence[float]]) -> np.ndarray:
    """``gi``: [intercept, *weights] of the L2 logistic regression on the
    standardized *X* (n × p), *y* in {0, 1}.  The bundle's loops as matrix
    products: the objective C · Σ (softplus(z) - y z) + ½‖w‖² (intercept
    unpenalized), its gradient and Hessian (+1e-12 on the intercept's
    diagonal), the Cholesky step (the gradient when the Hessian is not
    positive definite) and the Armijo backtracking (factor 1e-4, halving
    down to 1e-12), at most 100 steps."""
    n = X.shape[0]
    A = np.hstack([np.ones((n, 1)), X])           # column 0: the intercept
    o = A.shape[1]
    w = np.array(init, dtype=float) if init is not None else np.zeros(o)
    ridge = np.eye(o)
    ridge[0, 0] = 1e-12

    def objective(v: np.ndarray) -> float:
        z = A @ v
        return float(C * np.sum(_softplus_array(z) - y * z) + 0.5 * (v[1:] @ v[1:]))

    loss = objective(w)
    for _ in range(100):
        q = _sigmoid_array(A @ w)
        g = A.T @ (C * (q - y))
        g[1:] += w[1:]
        H = (A * (C * q * (1 - q))[:, None]).T @ A + ridge
        if np.max(np.abs(g)) < 1e-10:
            break
        step_dir = _cholesky_solve(H, g)
        if step_dir is None:
            step_dir = g
        decrement = float(step_dir @ g)
        if decrement / 2 < 1e-18:
            break
        size = 1.0
        trial = w - size * step_dir
        trial_loss = objective(trial)
        while trial_loss > loss - 1e-4 * size * decrement and size > 1e-12:
            size /= 2
            trial = w - size * step_dir
            trial_loss = objective(trial)
        if size <= 1e-12:
            break
        w, loss = trial, trial_loss
    return w


def fit(X: List[List[float]], y: List[int], C: float, init: Optional[List[float]] = None) -> Model:
    """``_i``: the calibrator fitted on *X*, *y* with *C*."""
    mean, scale = _standardizer(X)
    Z = (np.asarray(X, dtype=float) - np.asarray(mean)) / np.asarray(scale)
    w = _newton(Z, np.asarray(y, dtype=float), C, init)
    return Model(mean=mean, scale=scale, weights=w[1:].tolist(), intercept=float(w[0]))


def predict(model: Model, x: Sequence[float]) -> float:
    """``vi``: P(correct) of the features *x*."""
    z = _standardize(model.mean, model.scale, x)
    logit = model.intercept
    for i in range(len(z)):
        logit += model.weights[i] * z[i]
    return _sigmoid(logit)


# ── Folds ───────────────────────────────────────────────────────────────────

class _MT19937:
    """``si``: MT19937 seeded by ``init_genrand``; ``random_interval`` draws
    in [0, m] by masked rejection, ``shuffle`` is Fisher-Yates from the end."""

    def __init__(self, seed: int) -> None:
        state = [0] * 624
        x = seed & 0xFFFFFFFF
        for i in range(624):
            state[i] = x
            x = (1812433253 * (x ^ (x >> 30)) + i + 1) & 0xFFFFFFFF
        self._rng = random.Random()
        self._rng.setstate((3, tuple(state + [624]), None))

    def next_uint32(self) -> int:
        return self._rng.getrandbits(32)

    def random_interval(self, m: int) -> int:
        if m == 0:
            return 0
        mask = m
        for shift in (1, 2, 4, 8, 16):
            mask |= mask >> shift
        while True:
            v = self.next_uint32() & mask
            if v <= m:
                return v

    def shuffle(self, items: List[Any]) -> None:
        for t in range(len(items) - 1, 0, -1):
            j = self.random_interval(t)
            items[j], items[t] = items[t], items[j]


def folds(y: Sequence[int], k: int, seed: int) -> List[Dict[str, List[int]]]:
    """``bi``: *k* stratified folds of the rows of *y* (``train`` and
    ``test`` row indices, in row order)."""
    n = len(y)
    classes: List[int] = []
    cls = []
    for v in y:
        if v not in classes:
            classes.append(v)
        cls.append(classes.index(v))
    ordered = sorted(cls)
    counts = []
    for f in range(k):
        c = [0] * len(classes)
        for e in range(f, n, k):
            c[ordered[e]] += 1
        counts.append(c)
    rng = _MT19937(seed)
    fold_of = [0] * n
    for c in range(len(classes)):
        labels = [f for f in range(k) for _ in range(counts[f][c])]
        rng.shuffle(labels)
        i = 0
        for r in range(n):
            if cls[r] == c:
                fold_of[r] = labels[i]
                i += 1
    return [{"train": [r for r in range(n) if fold_of[r] != f], "test": [r for r in range(n) if fold_of[r] == f]}
            for f in range(k)]


def log_loss(y: Sequence[int], p: Sequence[float]) -> float:
    """``xi``: mean log loss, p clipped to [1e-12, 0.999999999999]."""
    total = 0.0
    for r in range(len(y)):
        q = min(0.999999999999, max(1e-12, p[r]))
        total -= y[r] * math.log(q) + (1 - y[r]) * math.log(1 - q)
    return total / len(y)


def _rows(values: Sequence[Any], index: Sequence[int]) -> List[Any]:
    """``Si``."""
    return [values[i] for i in index]


def choose_c(X: List[List[float]], y: List[int], seed: int) -> float:
    """``Ci``: the C of :data:`C_GRID` with the lowest 5-fold out-of-fold
    log loss (each fold's fit warm-started from the previous C's)."""
    split = folds(y, INNER_FOLDS, seed)
    best, best_loss = C_GRID[0], math.inf
    warm: List[Optional[List[float]]] = [None] * len(split)
    for C in C_GRID:
        out: List[float] = [0.0] * len(y)
        for f, part in enumerate(split):
            model = fit(_rows(X, part["train"]), _rows(y, part["train"]), C, warm[f])
            warm[f] = [model.intercept, *model.weights]
            for r in part["test"]:
                out[r] = predict(model, X[r])
        loss = log_loss(y, out)
        if loss < best_loss:
            best, best_loss = C, loss
    return best


def nested_cv(X: List[List[float]], y: List[int]) -> List[float]:
    """``wi``: each row's nested out-of-fold confidence."""
    probs = [0.0] * len(y)
    for rep in range(REPEATS):
        for part in folds(y, OUTER_FOLDS, rep):
            Xtr, ytr = _rows(X, part["train"]), _rows(y, part["train"])
            model = fit(Xtr, ytr, choose_c(Xtr, ytr, rep))
            for r in part["test"]:
                probs[r] += predict(model, X[r])
    return [min(1.0, max(0.0, p / REPEATS)) for p in probs]


def full_fit(X: List[List[float]], y: List[int]) -> Model:
    """``Ti``: one fit on every row, C chosen on seed 0."""
    return fit(X, y, choose_c(X, y, 0))


def can_fit(y: Sequence[int]) -> bool:
    """``Ei``: at least :data:`MIN_PER_CLASS` rows of each class."""
    pos = sum(y)
    return min(pos, len(y) - pos) >= MIN_PER_CLASS


# ── One cell ────────────────────────────────────────────────────────────────

@dataclass
class CellResult:
    """The calibration of one cell.

    Attributes:
        confidence: Per row id: its confidence.
        mode:       Per row id: "nested-oof", "full-fit" or "prior".
        source:     "fit" or "prior".
        n_labelled, n_correct: The cell's labelled rows, and the correct ones.
    """
    confidence: Dict[str, float] = field(default_factory=dict)
    mode: Dict[str, str] = field(default_factory=dict)
    source: str = "prior"
    n_labelled: int = 0
    n_correct: int = 0


def calibrate_cell(rows: Sequence[Any]) -> CellResult:
    """``_p`` on one cell: *rows* are ``(row_id, features, label)`` in the
    cell's order, *label* True / False, or None when unlabelled."""
    labelled = [i for i, r in enumerate(rows) if r[2] is not None]
    unlabelled = [i for i, r in enumerate(rows) if r[2] is None]
    y = [1 if rows[i][2] else 0 for i in labelled]
    out = CellResult(n_labelled=len(labelled), n_correct=sum(y))
    if can_fit(y):
        X = [list(rows[i][1]) for i in labelled]
        for i, p in zip(labelled, nested_cv(X, y)):
            out.confidence[rows[i][0]], out.mode[rows[i][0]] = p, "nested-oof"
        if unlabelled:      # the full fit only predicts the unlabelled rows
            model = full_fit(X, y)
            for i in unlabelled:
                out.confidence[rows[i][0]], out.mode[rows[i][0]] = predict(model, rows[i][1]), "full-fit"
        out.source = "fit"
    else:
        for row_id, features, _ in rows:
            out.confidence[row_id], out.mode[row_id] = predict(PRIOR, features), "prior"
    return out
