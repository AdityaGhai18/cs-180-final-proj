"""Coordinate jitter (plan, Metric definitions, "Further metrics"; Experiment 7, DensePose)."""
from __future__ import annotations

import numpy as np


def coordinate_jitter(samples: dict[int, np.ndarray], visible: dict[int, np.ndarray]) -> dict:
    """Median over landmarks of the frame-to-frame change in coordinate.

    ``samples[t]`` is (N, k) coordinates read at the landmarks' true positions (NaN
    where not sampled); ``visible[t]`` is (N,) bool. A change counts for landmark i
    between consecutive frames t-1 and t when it is visible in both with finite
    samples. Each landmark's jitter is the median norm of its changes; the result is
    the median over landmarks that have at least one change (``None`` if none).
    """
    changes: dict[int, list[float]] = {}
    for t in sorted(samples):
        prev = t - 1
        if prev not in samples:
            continue
        a, b = np.asarray(samples[prev], float), np.asarray(samples[t], float)
        both = (np.asarray(visible[prev], bool) & np.asarray(visible[t], bool)
                & np.isfinite(a).all(-1) & np.isfinite(b).all(-1))
        step = np.linalg.norm(b - a, axis=-1)
        for i in np.flatnonzero(both):
            changes.setdefault(int(i), []).append(float(step[i]))
    per_landmark = [float(np.median(v)) for v in changes.values()]
    return {"median": float(np.median(per_landmark)) if per_landmark else None,
            "n_landmarks": len(per_landmark)}
