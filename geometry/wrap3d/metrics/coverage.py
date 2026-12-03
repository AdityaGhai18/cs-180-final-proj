"""Valid-coverage metrics (plan, Metric definitions)."""
from __future__ import annotations

import numpy as np


def coverage_frame(valid: np.ndarray, mask: np.ndarray,
                   gt_defined: np.ndarray | None = None) -> tuple[float, float | None]:
    """Return (|valid & mask| / |mask|, coverage_gt).

    coverage_gt = |valid & mask & gt_defined| / |mask & gt_defined|, or None when
    ``gt_defined`` is None or the restricted mask is empty. An empty mask gives (0.0, None).
    A lost frame is scored by the runner passing an all-false ``valid``.
    """
    valid = np.asarray(valid, bool)
    mask = np.asarray(mask, bool)
    n_mask = int(mask.sum())
    if n_mask == 0:
        return 0.0, None
    cov = float((valid & mask).sum()) / n_mask
    if gt_defined is None:
        return cov, None
    region = mask & np.asarray(gt_defined, bool)
    n_region = int(region.sum())
    if n_region == 0:
        return cov, None
    return cov, float((valid & region).sum()) / n_region


def coverage_summary(values: list[float]) -> dict:
    """Mean coverage and the fraction of frames below 0.5 (NaN/NaN when empty)."""
    if len(values) == 0:
        return {"mean": float("nan"), "frac_below_0_5": float("nan")}
    v = np.asarray(values, float)
    return {"mean": float(v.mean()), "frac_below_0_5": float((v < 0.5).mean())}
