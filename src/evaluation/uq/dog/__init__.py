"""DoG's evaluation, once per dog run (``uq/dog/{model}/``; group ``uncertainty``).

    calibration.py   DogCalibrationEvaluator: the per-run nested-CV
                     calibration of the saved DAG features (DoG's ``_p``);
                     QA datasets

Its rows are named by ``DogUQ.calibrated_scores`` (``uq/metrics.py``).
"""

from .calibration import DogCalibrationEvaluator, dog_calibration

__all__ = ["DogCalibrationEvaluator", "dog_calibration"]
