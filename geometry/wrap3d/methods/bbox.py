"""``bbox``: the naive baseline (spec 8.1). The current mask's bbox spans a fixed number of tiles."""
from __future__ import annotations

import time

import numpy as np

from .base import InitData, WrapOutput


class BBoxMethod:
    """uv_t(p) = (p - c_t) / (diag(bbox_t) / repeats), recomputed from each frame's mask.

    ``c_t`` is the centroid of the current mask and ``diag`` the diagonal of its pixel bbox,
    so the texture is re-fitted every frame and slides over the object when the mask changes.
    Deliberately ignores ``init.placement`` (frame-0 placement coincides with this formula).
    """

    name = "bbox"
    needs_K = False

    def __init__(self, repeats: int = 4):
        self.repeats = repeats

    def initialize(self, init: InitData) -> None:
        pass

    def update(self, frame: np.ndarray, mask: np.ndarray, timestamp: float) -> WrapOutput:
        t0 = time.perf_counter()
        mask = np.asarray(mask, bool)
        h, w = mask.shape
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            return WrapOutput.invalid(h, w, {"timings_ms": {"update": 0.0}}, lost=True)
        diag = float(np.hypot(xs.max() - xs.min(), ys.max() - ys.min()))
        tile = max(diag, 1.0) / self.repeats
        uv = np.full((h, w, 2), np.nan, np.float32)
        uv[ys, xs, 0] = (xs - xs.mean()) / tile
        uv[ys, xs, 1] = (ys - ys.mean()) / tile
        return WrapOutput(uv=uv, valid=mask.copy(),
                          diagnostics={"timings_ms": {"update": (time.perf_counter() - t0) * 1e3}})
