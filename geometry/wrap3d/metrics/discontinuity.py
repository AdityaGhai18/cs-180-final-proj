"""Update discontinuity (plan, Metric definitions, "Further metrics"; Experiments 5, 6)."""
from __future__ import annotations

import numpy as np

# Methods report an integrated background update or optimization result as
# "async_integrated:<job>@<src_frame>" (spec 6.8, WrapOutput.events).
UPDATE_EVENT_PREFIX = "async_integrated"


def update_discontinuity(per_frame_err, events_by_frame: dict, threshold: float = 0.05) -> dict:
    """Texture jumps split into frames where an update was integrated and all others.

    ``per_frame_err`` is the runner's jump series (tiles, NaN where unscored, index =
    frame). A jump is attributed to the later frame of a rise > ``threshold`` between
    consecutive finite entries, as in ``jump_count``, so the two counts sum to its count.
    ``events_by_frame`` maps frame -> event strings; an update frame has an event
    starting with ``UPDATE_EVENT_PREFIX``. ``n_update_frames`` counts all such frames.
    """
    update_frames = {int(t) for t, events in events_by_frame.items()
                     if any(str(e).startswith(UPDATE_EVENT_PREFIX) for e in events)}
    s = np.asarray(per_frame_err, float)
    idx = np.flatnonzero(np.isfinite(s))
    jumps = idx[1:][np.diff(s[idx]) > threshold] if idx.size > 1 else np.array([], int)
    on = sum(int(t) in update_frames for t in jumps)
    return {"jumps_on_update_frames": on, "jumps_other_frames": int(len(jumps)) - on,
            "n_update_frames": len(update_frames)}
