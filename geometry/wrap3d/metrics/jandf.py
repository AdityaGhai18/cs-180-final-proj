"""Mask J&F (plan, Metric definitions, "Further metrics"; Experiment 8).

A thin wrapper over layer 1's ``iou`` and ``boundary_f`` (read-only). Layer 1's
``evaluate.py`` imports torch and matplotlib, so the import happens inside the call.
"""
from __future__ import annotations

import sys
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np

LAYER1_DIR = Path(__file__).resolve().parents[3] / "realtime_tracking"


def _layer1():
    """Layer 1's ``(iou, boundary_f)``; imported on first use, never written to."""
    if str(LAYER1_DIR) not in sys.path:
        sys.path.append(str(LAYER1_DIR))  # appended: never shadows our own packages
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # third-party import-time deprecation noise
        from tracking.evaluate import boundary_f
        from tracking.methods import iou
    return iou, boundary_f


def jandf(pred: Sequence[np.ndarray], gt: Sequence[np.ndarray]) -> dict:
    """Mean region IoU ``J`` and boundary F ``F`` over the frames, and ``JF = (J + F) / 2``."""
    if len(pred) != len(gt):
        raise ValueError(f"jandf: {len(pred)} predicted masks for {len(gt)} ground-truth masks")
    if len(pred) == 0:
        return {"J": None, "F": None, "JF": None, "n_frames": 0}
    iou, boundary_f = _layer1()
    j = float(np.mean([iou(np.asarray(p, bool), np.asarray(g, bool)) for p, g in zip(pred, gt)]))
    f = float(np.mean([boundary_f(np.asarray(p, bool), np.asarray(g, bool))
                       for p, g in zip(pred, gt)]))
    return {"J": j, "F": f, "JF": (j + f) / 2, "n_frames": len(pred)}
