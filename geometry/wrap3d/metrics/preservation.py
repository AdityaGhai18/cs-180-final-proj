"""Out-of-mask preservation metric."""
from __future__ import annotations

import numpy as np


def changed_outside(frame: np.ndarray, out: np.ndarray, mask: np.ndarray) -> int:
    """Count pixels outside ``mask`` where any channel differs between frame and out."""
    diff = np.asarray(frame) != np.asarray(out)
    if diff.ndim == 3:
        diff = diff.any(axis=-1)
    return int((diff & ~np.asarray(mask, bool)).sum())
