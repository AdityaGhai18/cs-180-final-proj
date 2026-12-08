"""Cached and live segmentation sources for masks used by wrapping methods."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from .data.masks import MASK_CACHE, layer1_models, load_masks


GARMENT_PROMPTS = {
    # DAVIS target id 3 is the confirmed rightmost lab-coat person. The cache caller
    # uses its GT mask only as the SAM 3 instance-selection reference.
    "davis/lab-coat": "a person in a lab coat",
}


class SegmentationSource(Protocol):
    """A source that returns a binary mask and its per-call wall time in milliseconds."""

    timing_label: str

    def segment(self, frame_idx: int, frame: np.ndarray,
                prompt_mask: np.ndarray | None = None) -> tuple[np.ndarray, float]: ...


class CachedMasks:
    """Read precomputed masks and optional per-frame timing from the mask cache."""

    def __init__(self, clip_id: str, source: str, root: Path = MASK_CACHE):
        self.clip_id = str(clip_id)
        self.source = str(source)
        path = Path(root) / self.clip_id.replace("/", "__") / f"{self.source}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"no cached '{self.source}' masks for {self.clip_id} at {path}")
        self.masks = load_masks(self.clip_id, self.source, root=root)
        with np.load(path) as data:
            self._ms = np.asarray(data["ms"], np.float64).copy() if "ms" in data else None
        if self._ms is not None:
            if self._ms.shape != (len(self.masks),):
                raise ValueError(f"{path}: expected one timing value per mask")
            if not np.isfinite(self._ms).all() or (self._ms < 0).any():
                raise ValueError(f"{path}: mask timings must be finite and non-negative")
        self.timing_label = "cached" if self._ms is not None else "untimed"

    def segment(self, frame_idx: int, frame: np.ndarray,
                prompt_mask: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        del frame, prompt_mask
        index = int(frame_idx)
        if index < 0 or index >= len(self.masks):
            raise IndexError(f"{self.clip_id}: frame index {index} outside cached mask range")
        return self.masks[index], 0.0 if self._ms is None else float(self._ms[index])


class LiveEdgeTam:
    """Layer-1 EdgeTAM with streaming ``start``/``step`` and one-frame restarts."""

    timing_label = "live"

    def __init__(self, device=None, *, tracker=None):
        if tracker is None:
            _, tracker, self.device = layer1_models(device, load="edgetam")
        else:
            self.device = str(device if device is not None else getattr(tracker, "device", "unreported"))
        self.tracker = tracker
        self._started = False

    @staticmethod
    def _prompt(prompt_mask: np.ndarray | None) -> np.ndarray:
        if prompt_mask is None:
            raise ValueError("LiveEdgeTam requires a prompt_mask for start/segment")
        mask = np.asarray(prompt_mask, bool)
        if mask.ndim != 2:
            raise ValueError(f"prompt_mask must be a 2D array, got shape {mask.shape}")
        return mask

    def start(self, frame_idx: int, frame: np.ndarray,
              prompt_mask: np.ndarray) -> tuple[np.ndarray, float]:
        mask = self._prompt(prompt_mask)
        result, seconds = self.tracker.start(int(frame_idx), frame, mask)
        self._started = True
        return np.asarray(result, bool), 1000.0 * float(seconds)

    def step(self, frame_idx: int, frame: np.ndarray) -> tuple[np.ndarray, float]:
        if not self._started:
            raise RuntimeError("LiveEdgeTam.step requires start() first")
        result, seconds = self.tracker.step(int(frame_idx), frame)
        return np.asarray(result, bool), 1000.0 * float(seconds)

    def segment(self, frame_idx: int, frame: np.ndarray,
                prompt_mask: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        """Run a fresh prompted one-frame session for this call (spec §8.8)."""
        return self.start(frame_idx, frame, prompt_mask)


class LiveSam3:
    """Layer-1 SAM 3 text segmentation, optionally selecting by prompt-mask overlap."""

    timing_label = "live"

    def __init__(self, device=None, prompt: str = "a person", *, detector=None):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty text description")
        self.prompt = prompt
        if detector is None:
            detector, _, self.device = layer1_models(device, load="sam3")
        else:
            self.device = str(device if device is not None else getattr(detector, "device", "unreported"))
        self.detector = detector

    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """All SAM 3 instances for the prompt: ``(masks (N,H,W) bool, scores (N,), ms)``."""
        instances, scores, seconds = self.detector.detect(frame, self.prompt)
        instances = np.asarray(instances, bool)
        scores = np.asarray(scores, np.float64).reshape(-1)
        if instances.ndim != 3 or len(instances) != len(scores):
            raise ValueError("SAM 3 must return aligned (N,H,W) masks and N scores")
        if instances.shape[1:] != frame.shape[:2]:
            raise ValueError(f"SAM 3 masks are {instances.shape[1:]}, frame is {frame.shape[:2]}")
        if len(instances) == 0:
            raise RuntimeError(f"SAM 3 found no instance for prompt {self.prompt!r}")
        return instances, scores, 1000.0 * float(seconds)

    def segment(self, frame_idx: int, frame: np.ndarray,
                prompt_mask: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        del frame_idx
        instances, scores, ms = self.detect(frame)
        reference = None if prompt_mask is None else np.asarray(prompt_mask, bool)
        if reference is not None and reference.shape != frame.shape[:2]:
            raise ValueError("prompt_mask and frame must have the same height and width")
        selected, _ = self.detector.pick(instances, scores, reference=reference)
        if selected is None:
            raise RuntimeError(f"SAM 3 selected no instance for prompt {self.prompt!r}")
        return np.asarray(selected, bool), ms
