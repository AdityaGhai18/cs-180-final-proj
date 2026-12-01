"""Surface-marker slip and image-space slip (plan, Metric definitions; spec 6.6)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..groundtruth.schema import LandmarkSet


def sample_uv(uv: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinearly sample an (H,W,k) coordinate map at ``pts`` (N,2) given as (x, y).

    Integers are pixel centres. Returns (N,k), with NaN samples for coordinates
    outside the frame or with any of the four neighbours NaN.
    """
    uv = np.asarray(uv, np.float64)
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    H, W = uv.shape[:2]
    x, y = pts[:, 0], pts[:, 1]
    inside = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)
    xs = np.where(inside, x, 0.0)
    ys = np.where(inside, y, 0.0)
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    fx = (xs - x0)[:, None]
    fy = (ys - y0)[:, None]
    out = ((1 - fx) * (1 - fy) * uv[y0, x0] + fx * (1 - fy) * uv[y0, x1]
           + (1 - fx) * fy * uv[y1, x0] + fx * fy * uv[y1, x1])
    # Zero-weight neighbours still count: NaN propagates through 0 * NaN as required.
    out[~inside] = np.nan
    return out


@dataclass
class SlipResult:
    median: float
    p95: float
    missing_frac: float
    n_obs: int
    per_obs: list[dict]


def slip_from_samples(samples: dict[int, np.ndarray], landmarks: LandmarkSet) -> SlipResult:
    """Surface-marker slip in texture-tile units.

    ``samples[t]`` is (N,k): row i is the method's texture coordinate at landmark
    ``landmarks.landmarks[i]``'s annotated position in frame t (NaN where not sampled).
    c_j is the sample at the landmark's first_frame. Only ``visible`` observations at
    frames > first_frame are scored; occluded / out_of_frame ones are skipped. A visible
    observation with a NaN sample, or with NaN c_j, counts as missing. median / p95 use the
    non-missing errors (NaN if none). ``n_obs`` counts scored observations, missing included.
    """
    errs: list[float] = []
    per_obs: list[dict] = []
    n_missing = 0
    for i, lm in enumerate(landmarks.landmarks):
        first = samples.get(lm.first_frame)
        c = np.asarray(first[i], float) if first is not None else None
        for t in sorted(lm.track):
            if t <= lm.first_frame or lm.track[t][2] != "visible":
                continue
            current = samples.get(t)
            s = np.asarray(current[i], float) if current is not None else None
            if c is None or s is None or np.isnan(c).any() or np.isnan(s).any():
                n_missing += 1
                per_obs.append({"landmark_id": lm.id, "t": t, "err": None, "missing": True})
            else:
                e = float(np.linalg.norm(s - c))
                errs.append(e)
                per_obs.append({"landmark_id": lm.id, "t": t, "err": e, "missing": False})
    n_obs = len(per_obs)
    if errs:
        median = float(np.median(errs))
        p95 = float(np.percentile(errs, 95))
    else:
        median = p95 = float("nan")
    return SlipResult(median, p95, n_missing / n_obs if n_obs else 0.0, n_obs, per_obs)


def image_slip_frame(uv: np.ndarray, c: np.ndarray, true_pts: np.ndarray, window: int = 40) -> np.ndarray:
    """Image-space slip in px for one frame.

    For each landmark, find the pixel with finite uv within +-``window`` px of the rounded
    true position (clipped to the frame) whose uv is nearest to c_j, and return its pixel
    distance to ``true_pts[j]``. NaN if c_j is NaN or no finite uv lies in the window.
    """
    uv = np.asarray(uv, np.float64)
    c = np.asarray(c, np.float64).reshape(-1, 2)
    true_pts = np.asarray(true_pts, np.float64).reshape(-1, 2)
    H, W = uv.shape[:2]
    out = np.full(len(c), np.nan)
    for j in range(len(c)):
        if not np.isfinite(c[j]).all() or not np.isfinite(true_pts[j]).all():
            continue
        cx = int(np.rint(true_pts[j, 0]))
        cy = int(np.rint(true_pts[j, 1]))
        x0, x1 = max(cx - window, 0), min(cx + window, W - 1)
        y0, y1 = max(cy - window, 0), min(cy + window, H - 1)
        if x0 > x1 or y0 > y1:
            continue
        patch = uv[y0:y1 + 1, x0:x1 + 1]
        finite = np.isfinite(patch).all(axis=-1)
        if not finite.any():
            continue
        d = np.where(finite, np.hypot(patch[..., 0] - c[j, 0], patch[..., 1] - c[j, 1]), np.inf)
        iy, ix = np.unravel_index(np.argmin(d), d.shape)
        out[j] = np.hypot(x0 + ix - true_pts[j, 0], y0 + iy - true_pts[j, 1])
    return out
