"""Compute budget (plan, Metric definitions, "Further metrics")."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _total(values) -> float:
    if isinstance(values, Sequence) or isinstance(values, np.ndarray):
        return float(sum(v for v in values if v is not None and np.isfinite(v)))
    return float(values)


def compute_budget(per_frame_update_ms, job_ms, n_frames: int) -> dict:
    """All of a method's work, foreground and background, in ms per 100 frames.

    ``per_frame_update_ms`` is each frame's foreground update time, excluding job time
    (the runners' ``foreground_ms``); ``job_ms`` is the background job time, per frame
    or as a total. None/NaN samples are skipped. Initialization's own foreground time is
    not included, matching ``run_realtime``'s ``budget_ms_per_100``.
    """
    fg, job = _total(per_frame_update_ms), _total(job_ms)
    per_100 = (fg + job) * 100 / n_frames if n_frames > 0 else float("nan")
    return {"ms_per_100_frames": per_100, "foreground_ms_total": fg, "job_ms_total": job}
