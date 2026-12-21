"""Fit each model's per-track unit conversion only on reserved rows of each fold."""
from __future__ import annotations

import numpy as np


def split_fold(windows: np.ndarray, reserved: set[int]) -> tuple[np.ndarray, np.ndarray]:
    fit = np.isin(windows, list(reserved))
    if not fit.any() or fit.all():
        raise ValueError("each fold needs both calibration and evaluation windows")
    return fit, ~fit


def calibrate(pred: np.ndarray, target: np.ndarray, fit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return held-out predictions and the fitted factors. Disallow incomparable cell masks."""
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError("prediction and target must share [windows, cells, tracks]")
    if fit.dtype != bool or fit.shape != (len(pred),) or not fit.any() or fit.all():
        raise ValueError("invalid calibration mask")
    for x in (pred, target):
        if not np.isfinite(x).all() or (x < 0).any():
            raise ValueError("calibrated comparison needs complete, nonnegative signal")
    num = target[fit].sum((0, 1), dtype=np.float64)
    den = pred[fit].sum((0, 1), dtype=np.float64)
    if (num <= 0).any() or (den <= 0).any():
        raise ValueError("zero calibration total on a selected track")
    factors = num / den
    return pred[~fit] * factors, factors
