"""Geometry stability (plan, Metric definitions, "Further metrics"; Experiment 4).

For a method that uses fresh depth, each frame's depth and pose imply an object-frame
3D position for every landmark with valid depth. A rigid, well-estimated object keeps
those positions fixed; their spread over time measures how much the per-frame geometry
moves. Methods hand the runner that frame's depth as ``WrapOutput.aux[AUX_DEPTH]``
(H x W, the method's own units, consistent with its pose; never logged).
"""
from __future__ import annotations

import numpy as np

from ..camera import Intrinsics, invert_pose, transform, unproject

AUX_DEPTH = "depth"


def landmark_3d_positions(depth: np.ndarray, pose: np.ndarray | None, K: Intrinsics,
                          landmark_pts: np.ndarray) -> np.ndarray:
    """(N,3) object-frame points implied by ``depth`` and ``pose`` (T_cam_obj) at landmarks.

    ``landmark_pts`` is (N,2) as (x, y); integers are pixel centres. Each landmark reads
    the depth of its nearest pixel and is unprojected at that pixel's centre, so the point
    lies on the measured surface. A row is NaN when its point is NaN, lies outside the
    frame, has non-finite or non-positive depth, or when ``pose`` is None.
    """
    depth = np.asarray(depth, float)
    pts = np.asarray(landmark_pts, float).reshape(-1, 2)
    out = np.full((len(pts), 3), np.nan)
    if pose is None or len(pts) == 0:
        return out
    H, W = depth.shape
    finite = np.isfinite(pts).all(axis=1)
    px = np.rint(np.where(finite[:, None], pts, -1.0)).astype(int)
    inside = finite & (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
    Z = np.full(len(pts), np.nan)
    Z[inside] = depth[px[inside, 1], px[inside, 0]]
    ok = inside & np.isfinite(Z) & (Z > 0)
    if ok.any():
        cam = unproject(K, px[ok].astype(float), Z[ok])
        out[ok] = transform(invert_pose(np.asarray(pose, float)), cam)
    return out


def geometry_stability(positions_by_frame: dict[int, np.ndarray], diameter: float) -> dict:
    """Median over landmarks of the std of their object-frame positions, / ``diameter``.

    A landmark's std is the RMS distance of its finite positions from their mean
    (sqrt of the covariance trace, population form). Landmarks with fewer than two
    finite positions are excluded. ``n_landmarks`` counts those scored; with none,
    ``median_std_frac`` is NaN.
    """
    if not positions_by_frame:
        return {"median_std_frac": float("nan"), "n_landmarks": 0}
    P = np.stack([np.asarray(positions_by_frame[t], float).reshape(-1, 3)
                  for t in sorted(positions_by_frame)])          # (T, N, 3)
    stds = []
    for j in range(P.shape[1]):
        p = P[:, j]
        p = p[np.isfinite(p).all(axis=1)]
        if len(p) >= 2:
            stds.append(float(np.sqrt(((p - p.mean(axis=0)) ** 2).sum(axis=1).mean())))
    if not stds:
        return {"median_std_frac": float("nan"), "n_landmarks": 0}
    return {"median_std_frac": float(np.median(stds)) / float(diameter), "n_landmarks": len(stds)}
