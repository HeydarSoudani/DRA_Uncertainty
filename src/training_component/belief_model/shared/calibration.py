"""The calibration of a probability against the agent's correctness y, per
dataset and pooled: RL validation (s_T of the greedy chains) and the SFT
score check (the mean probability of the words, ``sft.score_check``).

The datasets' base rates differ, so the mean of the per-dataset AUROCs is
the headline; the pooled AUROC also pays for telling the datasets apart.
"""

from typing import Any, Dict, List, Optional

import numpy as np

from .reward import mean


def calibration_metrics(rows: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    """Over the *rows* (``dataset``, ``y`` and the probability *key*) whose
    *key* is set: ``brier`` and ``brier_by_dataset``, ``auroc`` (the mean
    of the per-dataset AUROCs, the datasets with both outcomes),
    ``auroc_by_dataset``, ``auroc_pooled``, ``mean`` and its mean per
    outcome (``mean_y1``, ``mean_y0``); only ``n_scored`` without one."""
    from evaluation.shared.measures import auroc, brier

    scored = [r for r in rows if r.get(key) is not None]
    out: Dict[str, Any] = {"n_scored": len(scored)}
    if not scored:
        return out

    def arrays(part):
        return np.array([float(r["y"]) for r in part]), np.array([float(r[key]) for r in part])

    def _auroc(part) -> Optional[float]:
        y, s = arrays(part)
        return float(auroc(y, s)) if len(set(y.tolist())) == 2 else None

    datasets = sorted({r["dataset"] for r in scored})
    parts = {d: [r for r in scored if r["dataset"] == d] for d in datasets}
    by_dataset = {d: _auroc(part) for d, part in parts.items()}
    y, s = arrays(scored)
    out.update(brier=float(brier(y, s)), brier_by_dataset={d: float(brier(*arrays(p))) for d, p in parts.items()},
               auroc=mean(a for a in by_dataset.values() if a is not None), auroc_by_dataset=by_dataset,
               auroc_pooled=_auroc(scored), mean=float(s.mean()),
               mean_y1=mean(float(r[key]) for r in scored if r["y"]),
               mean_y0=mean(float(r[key]) for r in scored if not r["y"]))
    return out
