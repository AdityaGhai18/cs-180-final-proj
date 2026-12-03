"""Calibrate a fast depth model to the reference depth on frame zero."""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)

# With the predictor scaled to unit peak magnitude, a large condition number
# means that its column and the constant column are nearly indistinguishable.
_MAX_AFFINE_CONDITION = 1_000.0


def _masked_pairs(
    fast: np.ndarray, ref: np.ndarray, mask: np.ndarray, *, metric: bool
) -> tuple[np.ndarray, np.ndarray]:
    fast = np.asarray(fast, dtype=float)
    ref = np.asarray(ref, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if fast.shape != ref.shape or fast.shape != mask.shape:
        raise ValueError("fast depth, reference depth, and mask must have matching shapes")

    valid = mask & np.isfinite(fast) & np.isfinite(ref) & (ref > 0)
    if metric:
        valid &= fast > 0
    return fast[valid], ref[valid]


def _fit_huber(
    design: np.ndarray, target: np.ndarray, coefficients: np.ndarray, iters: int, huber: float
) -> np.ndarray:
    precision = np.finfo(float)
    min_sigma = max(precision.eps * np.max(np.abs(target)), precision.tiny)
    for _ in range(iters):
        residual = target - design @ coefficients
        sigma = 1.4826 * np.median(np.abs(residual - np.median(residual)))
        cutoff = huber * max(sigma, min_sigma)
        sqrt_weight = np.sqrt(cutoff / np.maximum(np.abs(residual), cutoff))
        coefficients = np.linalg.lstsq(design * sqrt_weight[:, None], target * sqrt_weight, rcond=None)[0]
    return coefficients


def fit_inverse_affine(
    d_fast: np.ndarray, Z_ref: np.ndarray, mask: np.ndarray, iters: int = 5, huber: float = 1.345
) -> tuple[float, float]:
    """Fit ``1/Z_ref = a*d_fast + b`` by Huber IRLS on valid masked pairs.

    If the predictor and constant are poorly separable, log a scale-only
    fallback and fit with ``b=0``. Raise if no scale can be determined.
    """
    if iters < 1 or not np.isfinite(huber) or huber <= 0:
        raise ValueError("IRLS requires at least one iteration and a positive finite Huber cutoff")
    predictor, ref = _masked_pairs(d_fast, Z_ref, mask, metric=False)
    with np.errstate(over="ignore"):
        target = 1.0 / ref
    finite = np.isfinite(target)
    predictor, target = predictor[finite], target[finite]
    if not len(predictor):
        raise ValueError("inverse-depth calibration requires valid masked pairs")

    magnitude = float(np.max(np.abs(predictor)))
    normalized = predictor / (magnitude or 1.0)
    design = np.column_stack((normalized, np.ones_like(normalized)))
    condition = float(np.linalg.cond(design)) if len(predictor) > 1 else float("inf")
    log.info("Inverse affine calibration: condition=%.3g, samples=%d", condition, len(predictor))
    if magnitude == 0:
        raise ValueError("inverse-depth scale is undefined for an all-zero predictor")
    scale_only = condition >= _MAX_AFFINE_CONDITION
    if scale_only:
        log.warning("Inverse affine calibration falling back to scale-only: condition=%.3g", condition)
        design = design[:, :1]

    initial = np.linalg.lstsq(design, target, rcond=None)[0]
    coefficients = _fit_huber(design, target, initial, iters, huber)

    a = float(coefficients[0]) / magnitude
    b = 0.0 if scale_only else float(coefficients[1])
    return a, b


def apply_inverse_affine(d: np.ndarray, a: float, b: float, x: float = 0.0) -> np.ndarray:
    """Convert relative depth to positive finite depth, with invalid pixels as NaN."""
    d = np.asarray(d, dtype=float)
    depth = np.full(d.shape, np.nan)
    with np.errstate(over="ignore", invalid="ignore"):
        denominator = a * d + b
        valid = np.isfinite(d) & np.isfinite(denominator) & (denominator > 0)
        np.divide(np.exp(x), denominator, out=depth, where=valid)
    return np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)


def fit_scale(Z_fast: np.ndarray, Z_ref: np.ndarray, mask: np.ndarray) -> float:
    """Fit ``Z_ref = a*Z_fast`` by Huber IRLS on valid masked depth pairs."""
    fast, ref = _masked_pairs(Z_fast, Z_ref, mask, metric=True)
    if not len(fast):
        raise ValueError("metric depth calibration requires valid masked pairs")

    magnitude = float(np.max(fast))
    normalized = fast / magnitude
    # A mismatched depth pair can dominate the initial least-squares slope.
    initial = np.array([np.median(ref / normalized)])
    coefficients = _fit_huber(normalized[:, None], ref, initial, iters=5, huber=1.345)
    return float(coefficients[0]) / magnitude
