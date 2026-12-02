"""Reappearance and recovery (plan, Metric definitions, "Further metrics"; Experiment 5)."""
from __future__ import annotations

import numpy as np

from ..groundtruth.schema import LandmarkSet


def _return_frames(track: dict, gap: int) -> list[int]:
    """Frames where a landmark is visible again after >= ``gap`` hidden frames.

    The hidden stretch runs from the previous visible annotation to the return. It
    counts only if at least one annotation inside it says the landmark was hidden
    (occluded or out of frame); a stretch with no annotations at all is a gap in the
    annotation, not evidence of hiding.
    """
    returns = []
    last_visible = None
    hidden_seen = False
    for t in sorted(track):
        if track[t][2] != "visible":
            hidden_seen = True
            continue
        if last_visible is not None and hidden_seen and t - last_visible - 1 >= gap:
            returns.append(t)
        last_visible, hidden_seen = t, False
    return returns


def reappearance(landmarks: LandmarkSet, slip_by_obs: dict, gap: int = 10, first_k: int = 5,
                 recover_thresh: float = 0.1, horizon: int = 30) -> dict:
    """Error and recovery time of landmarks that return after being hidden.

    ``slip_by_obs[(landmark_id, t)]`` is the landmark's slip in tiles at frame t, or
    None when its coordinate was missing (``SlipResult.per_obs``). For each return at
    frame r (``_return_frames``):

    - reappearance error: mean finite slip over the first ``first_k`` visible frames
      from r on (NaN if all are missing);
    - recovery: the first visible frame t >= r with slip < ``recover_thresh``; the event
      recovers if t - r <= ``horizon``, and t - r is its recovery time. A missing slip
      never counts as recovered, and a clip that ends first leaves the event unrecovered.

    Returns the median reappearance error over events with one, the median recovery time
    over recovered events, the fraction of events not recovered, and the event count
    (NaN statistics when there is nothing to summarize).
    """
    errs, rec_frames, n_events, n_not = [], [], 0, 0
    for lm in landmarks.landmarks:
        visible = [t for t in sorted(lm.track) if lm.track[t][2] == "visible"]
        for r in _return_frames(lm.track, gap):
            n_events += 1
            after = [t for t in visible if t >= r]
            window = [slip_by_obs.get((lm.id, t)) for t in after[:first_k]]
            window = [e for e in window if e is not None and np.isfinite(e)]
            if window:
                errs.append(float(np.mean(window)))
            rec = next((t - r for t in after if t - r <= horizon
                        and (e := slip_by_obs.get((lm.id, t))) is not None
                        and np.isfinite(e) and e < recover_thresh), None)
            if rec is None:
                n_not += 1
            else:
                rec_frames.append(rec)
    nan = float("nan")
    return {"reappear_err_median": float(np.median(errs)) if errs else nan,
            "recovery_frames_median": float(np.median(rec_frames)) if rec_frames else nan,
            "frac_not_recovered": n_not / n_events if n_events else nan,
            "n_events": n_events}
