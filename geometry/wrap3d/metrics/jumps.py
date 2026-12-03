"""Texture-jump counting on a per-frame error series (units: tiles)."""
from __future__ import annotations

import numpy as np


def jump_count(series: np.ndarray, threshold: float = 0.05) -> dict:
    """Count frames where the error rises by more than ``threshold`` tiles.

    Increments are taken between consecutive *finite* entries (NaNs skipped, so
    a rise across a lost gap counts). ``per_100_frames = count / len(series) * 100``
    where len counts ALL frames including NaN ones, so lost frames dilute the rate.
    """
    s = np.asarray(series, float)
    f = s[np.isfinite(s)]
    count = int((np.diff(f) > threshold).sum()) if f.size > 1 else 0
    per = count / len(s) * 100 if len(s) else float("nan")
    return {"count": count, "per_100_frames": float(per)}
