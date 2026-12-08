"""Rising reprojection error: the trigger rule shared by Experiments 5 and 8.

Experiment 5's ``triggered`` schedule (and Experiment 8's segmentation trigger) fire
when the reprojection error rises by ``rise`` (+50%) over its ``window``-frame
(10-frame) median. ``methods/schedules.py`` re-exports it (ruling Q4).
"""
from __future__ import annotations

import numpy as np


def reproj_rising(history, window: int = 10, rise: float = 0.5) -> bool:
    """True when the last entry exceeds (1 + rise) x the median of the ``window``
    finite entries before it.

    Non-finite entries (lost frames) are skipped. False with fewer than ``window``
    finite earlier entries, or when the current entry is not finite.
    """
    h = np.asarray(history, float).reshape(-1)
    if h.size == 0 or not np.isfinite(h[-1]):
        return False
    prev = h[:-1][np.isfinite(h[:-1])]
    if prev.size < window:
        return False
    return bool(h[-1] > (1.0 + rise) * float(np.median(prev[-window:])))
