"""Corner ground truth (TMT, POT-280): parsing, corner landmarks and quad masks.

All corner arrays are ``(T, 4, 2)`` float64 pixel coordinates in the order
UL, UR, LR, LL (clockwise from top-left), with integer coordinates at pixel
centres as elsewhere in this package. Frame ``t`` is 0-based.

**TMT** (``dl_tdata/<clip>.txt``): a header ``frame ulx uly urx ury lrx lry llx lly``,
then one row per frame: ``frameNNNNN.jpg`` followed by 8 floats. The delimiter is a tab in
some files and a space in others, so rows are split on any whitespace. Names are 1-indexed
(``frame00001.jpg`` is row 0, t=0). Row 0 is the manual initialisation; later rows are
tracker output, not human labels.

**POT-280** (``annotation/V06_k_gt_points.txt`` and ``V06_k_flag.txt``): one row per video
frame (row t is frame t, 0-based), 8 floats ``x1 y1 x2 y2 x3 y3 x4 y4`` = TL, TR, BR, BL,
space separated, CRLF line endings. An all-zero row is an unannotated frame (about half the
rows) and is returned as NaN. The flag file has one integer per row. The release publishes
no legend; the values seen in V06 (0, 1 in V06_5, 2 in V06_6 and V06_4) are read as
0 = visible, 1 = occluded, 2 = out of view. That reading is an inference from the paper's
challenge list and the flag pattern, not documented. Any non-zero flag marks the frame
``occluded`` in the landmarks.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .schema import Landmark, LandmarkSet

TMT_HEADER = ["frame", "ulx", "uly", "urx", "ury", "lrx", "lry", "llx", "lly"]
UNIT_SQUARE = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float64)   # UL, UR, LR, LL
ANNOTATOR = "dataset corner annotation"


def parse_tmt_corners(path) -> np.ndarray:
    """(T,4,2) corners from a TMT ground-truth file; frames must be frame00001.jpg... in order."""
    lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip()]
    if not lines or lines[0].split() != TMT_HEADER:
        raise ValueError(f"{path}: expected header {' '.join(TMT_HEADER)!r}, got "
                         f"{lines[0] if lines else 'an empty file'!r}")
    rows = []
    for i, ln in enumerate(lines[1:]):
        parts = ln.split()
        if len(parts) != 9:
            raise ValueError(f"{path}: row {i} has {len(parts)} fields, expected 9")
        if parts[0] != f"frame{i + 1:05d}.jpg":
            raise ValueError(f"{path}: row {i} is {parts[0]!r}, expected frame{i + 1:05d}.jpg")
        rows.append([float(v) for v in parts[1:]])
    return np.asarray(rows, np.float64).reshape(-1, 4, 2)


def parse_pot_corners(points_path, flag_path) -> tuple[np.ndarray, np.ndarray]:
    """(corners (T,4,2) with NaN on unannotated rows, flags (T,) int)."""
    pts = [ln.split() for ln in Path(points_path).read_text().splitlines() if ln.strip()]
    flags = [ln.strip() for ln in Path(flag_path).read_text().splitlines() if ln.strip()]
    if len(pts) != len(flags):
        raise ValueError(f"{points_path}: {len(pts)} rows but {flag_path} has {len(flags)} rows")
    if any(len(r) != 8 for r in pts):
        raise ValueError(f"{points_path}: every row must have 8 values")
    corners = np.asarray(pts, np.float64).reshape(-1, 4, 2)
    corners[~corners.any(axis=(1, 2))] = np.nan
    return corners, np.asarray([int(f) for f in flags], np.int64)


def homography_from_unit_square(quad: np.ndarray) -> np.ndarray:
    """3x3 H (float64) mapping the unit square (UL, UR, LR, LL) onto ``quad`` (4,2).

    Solved as an exact 8x8 linear system, which is what ``cv2.getPerspectiveTransform``
    computes but in float64 (OpenCV's float32 inputs lose ~1e-4 px at these magnitudes).
    """
    a, b = [], []
    for (u, v), (x, y) in zip(UNIT_SQUARE, quad):
        a.append([u, v, 1, 0, 0, 0, -u * x, -v * x]); b.append(x)
        a.append([0, 0, 0, u, v, 1, -u * y, -v * y]); b.append(y)
    h = np.linalg.solve(np.asarray(a), np.asarray(b))
    return np.append(h, 1.0).reshape(3, 3)


def _project(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.c_[pts, np.ones(len(pts))] @ h.T
    return p[:, :2] / p[:, 2:3]


def corners_to_landmarks(clip_id: str, corners: np.ndarray, planar: bool,
                         flags: np.ndarray | None = None, grid: int = 4,
                         source: str = "tmt_corners", clip_identity: dict | None = None,
                         notes: str = "") -> LandmarkSet:
    """Exact landmarks from per-frame corners.

    Landmarks 0..3 are the corners (UL, UR, LR, LL). If ``planar``, ``grid`` x ``grid`` interior
    points at ``(i + 1) / (grid + 1)`` of the unit square follow (ids 4.., row-major), mapped
    through each frame's corner homography. Frames with NaN corners (unannotated) get no entry.
    A non-zero ``flags[t]`` marks that frame ``occluded``; the position is still reported.
    """
    corners = np.asarray(corners, np.float64)
    n = len(corners)
    if flags is not None and len(flags) != n:
        raise ValueError(f"{clip_id}: {len(flags)} flags for {n} corner rows")
    unit = UNIT_SQUARE
    if planar:
        ticks = np.arange(1, grid + 1) / (grid + 1)
        inner = np.array([[u, v] for v in ticks for u in ticks])
        unit = np.vstack([UNIT_SQUARE, inner])
    tracks: list[dict] = [{} for _ in range(len(unit))]
    for t in range(n):
        if not np.isfinite(corners[t]).all():
            continue
        state = "occluded" if flags is not None and flags[t] != 0 else "visible"
        pts = _project(homography_from_unit_square(corners[t]), unit) if planar else corners[t]
        for k, (x, y) in enumerate(pts):
            tracks[k][t] = (float(x), float(y), state)
    n_unann = int((~np.isfinite(corners).all(axis=(1, 2))).sum())
    text = (f"corners are UL, UR, LR, LL"
            f"{f'; interior {grid}x{grid} grid through the per-frame corner homography' if planar else '; planar=False, corners only'}"
            f"; {n_unann} unannotated frame(s) have no entry")
    if flags is not None:
        text += (f"; flag != 0 on {int((np.asarray(flags) != 0).sum())} frame(s) is marked occluded "
                 f"(flag legend inferred, see wrap3d.groundtruth.corners)")
    return LandmarkSet(
        clip_id=clip_id, clip_identity=clip_identity or {}, source=source, strength="exact",
        annotator=ANNOTATOR, target={"mask_source": "quad_from_corners", "planar": bool(planar)},
        frames=list(range(n)),
        landmarks=[Landmark(k, min(tr) if tr else 0, tr) for k, tr in enumerate(tracks)],
        notes=(notes + "; " if notes else "") + text,
    )


def quad_mask(corners_t: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Filled convex corner quadrilateral (pixel centres inside or on it) as an (H,W) bool, ``size`` = (H, W); empty if corners are NaN.

    A labelled control, not a visible-surface mask: it covers whatever occludes the target.
    """
    h, w = size
    q = np.asarray(corners_t, np.float64)
    out = np.zeros((h, w), bool)
    if not np.isfinite(q).all():
        return out
    x0, y0 = max(int(np.floor(q[:, 0].min())), 0), max(int(np.floor(q[:, 1].min())), 0)
    x1, y1 = min(int(np.ceil(q[:, 0].max())) + 1, w), min(int(np.ceil(q[:, 1].max())) + 1, h)
    if x0 >= x1 or y0 >= y1:
        return out
    yy, xx = np.mgrid[y0:y1, x0:x1]
    cross = []
    for a, b in zip(q, np.roll(q, -1, axis=0)):    # pixel centres on the inner side of every edge
        cross.append((b[0] - a[0]) * (yy - a[1]) - (b[1] - a[1]) * (xx - a[0]))
    cross = np.stack(cross)
    out[y0:y1, x0:x1] = (cross >= 0).all(axis=0) | (cross <= 0).all(axis=0)
    return out


class QuadMaskSequence:
    """Lazy per-frame ``quad_mask`` over a (T,4,2) corner array."""

    def __init__(self, corners: np.ndarray, size: tuple[int, int]):
        self.corners = corners
        self.size = size

    def __len__(self) -> int:
        return len(self.corners)

    def __getitem__(self, t):
        if isinstance(t, slice):
            return [self[i] for i in range(*t.indices(len(self)))]
        return quad_mask(self.corners[t], self.size)
