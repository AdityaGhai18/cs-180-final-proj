"""Occlusion error duration (plan, Metric definitions, "Further metrics"; Experiment 8).

The occluded part of the object is its silhouette without the card covers
(``silhouette_gt & occluder_gt``). Both masks are scoring-only (Q7).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def occlusion_frame(valid: np.ndarray, occluder: np.ndarray, silhouette: np.ndarray,
                    frac: float = 0.05) -> tuple[bool, bool]:
    """``(has_occluded_part, in_error)``: error means more than ``frac`` of the
    occluded part is still marked valid."""
    occluded = np.asarray(silhouette, bool) & np.asarray(occluder, bool)
    n = int(occluded.sum())
    if n == 0:
        return False, False
    return True, bool((np.asarray(valid, bool) & occluded).sum() > frac * n)


def occlusion_summary(has_occluded: Sequence[bool], in_error: Sequence[bool]) -> dict:
    """Longest run of consecutive error frames, and the total number of error frames."""
    run = best = 0
    for e in in_error:
        run = run + 1 if e else 0
        best = max(best, run)
    return {"max_run": best, "total_frames": int(sum(bool(e) for e in in_error)),
            "n_occluded_frames": int(sum(bool(h) for h in has_occluded))}


def occlusion_error_duration(valid_by_frame, occluder_by_frame, silhouette_by_frame,
                             frac: float = 0.05) -> dict:
    """Consecutive frames in which more than ``frac`` of the occluded part is still valid."""
    flags = [occlusion_frame(v, o, s, frac)
             for v, o, s in zip(valid_by_frame, occluder_by_frame, silhouette_by_frame)]
    return occlusion_summary([h for h, _ in flags], [e for _, e in flags])
