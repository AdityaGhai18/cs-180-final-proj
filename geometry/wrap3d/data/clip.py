"""The Clip container every dataset loader produces."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ..camera import Intrinsics
from ..groundtruth.schema import DenseGT, LandmarkSet

SCORING_ONLY_MASKS = frozenset({"silhouette_gt", "occluder_gt"})


def frames_sha256(frames: Sequence[np.ndarray]) -> str:
    """sha256 over each frame's shape, dtype and bytes, in order."""
    h = hashlib.sha256()
    for f in frames:
        f = np.ascontiguousarray(f)
        h.update(repr((f.shape, str(f.dtype))).encode())
        h.update(f.tobytes())
    return h.hexdigest()


@dataclass
class Clip:
    id: str
    frames: Sequence[np.ndarray]              # lazy, original RGB
    timestamps: np.ndarray
    K: Intrinsics | None
    masks: dict[str, Sequence[np.ndarray | None]] = field(default_factory=dict)
    landmarks: dict[str, LandmarkSet] = field(default_factory=dict)
    dense_gt: DenseGT | None = None
    meta: dict = field(default_factory=dict)  # must include scene_type: "indoor" | "outdoor"

    @property
    def n_frames(self) -> int:
        return len(self.frames)

    def frame(self, t: int) -> np.ndarray:
        return self.frames[t]

    def input_masks(self, source: str) -> Sequence[np.ndarray | None]:
        """Return a run's masks, excluding ground truth reserved for scoring."""
        if source in SCORING_ONLY_MASKS:
            raise ValueError(f"{self.id}: mask source {source!r} is reserved for scoring")
        if source not in self.masks:
            raise ValueError(f"{self.id}: no mask source {source!r}; have {sorted(self.masks)}")
        return self.masks[source]

    def validate(self) -> None:
        """Raise ValueError on inconsistent sizes or missing scene_type."""
        n = self.n_frames
        if len(self.timestamps) != n:
            raise ValueError(f"{self.id}: {len(self.timestamps)} timestamps for {n} frames")
        if self.meta.get("scene_type") not in ("indoor", "outdoor"):
            raise ValueError(f"{self.id}: meta['scene_type'] must be 'indoor' or 'outdoor', "
                             f"got {self.meta.get('scene_type')!r}")
        ref = (self.K.height, self.K.width) if self.K is not None else None
        for t in range(n):
            h, w = self.frames[t].shape[:2]
            if ref is None:
                ref = (h, w)
            elif (h, w) != ref:
                what = "K" if self.K is not None else "frame 0"
                raise ValueError(f"{self.id}: frame {t} is {w}x{h} (WxH) but {what} is {ref[1]}x{ref[0]}")
        for name, ms in self.masks.items():
            if len(ms) != n:
                raise ValueError(f"{self.id}: mask '{name}' has {len(ms)} entries for {n} frames")
            for t in range(n):
                mask = ms[t]
                if mask is None:
                    continue
                mh, mw = np.shape(mask)[:2]
                if (mh, mw) != ref:
                    raise ValueError(f"{self.id}: mask '{name}' frame {t} is {mw}x{mh} (WxH) "
                                     f"but frames are {ref[1]}x{ref[0]}")
