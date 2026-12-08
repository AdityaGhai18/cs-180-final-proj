"""Camera intrinsics sources (spec §6.1, plan §Camera intrinsics).

``Intrinsics.source`` is one of:

- ``calibrated:<camera>``: ``calibrate_checkerboard`` (``scripts/calibrate.py``),
  stored as JSON at ``data/calib/<camera>.json``; a loader for our own recordings
  puts it in ``clip.K``, so it is used through ``mode="dataset"``.
- ``dataset``: the clip's own ``K`` (synthetic, YCB-V, Kubric).
- ``estimated:depthpro@frame0``: Depth Pro's focal on frame 0, one estimate per
  clip, cached at ``data/cache/intrinsics/<clip>.json``.
- ``guess:hfov60``: a 60° horizontal field of view.

``cx, cy`` are the image center (pixel-center convention) unless calibrated.
``perturb`` scales the focal lengths afterwards and is appended to the source.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Literal, Sequence

import cv2
import numpy as np

from .camera import Intrinsics

log = logging.getLogger("wrap3d.intrinsics")

GEOMETRY_ROOT = Path(__file__).parents[1]
INTRINSICS_CACHE = GEOMETRY_ROOT / "data" / "cache" / "intrinsics"
CALIB_DIR = GEOMETRY_ROOT / "data" / "calib"
MODES = ("dataset", "estimated", "guess")
MIN_CALIB_VIEWS = 3


def _frame_size(clip) -> tuple[int, int]:
    h, w = np.shape(clip.frame(0))[:2]
    return int(w), int(h)


def estimate_from_first_frame(clip, cache_dir: Path | None = None, model=None,
                              depth_cache_root: Path | None = None) -> Intrinsics:
    """K from Depth Pro's predicted focal length on frame 0 (cached per clip).

    ``fx = fy = focal_px``, principal point at the image center. Frame 0's depth
    goes through ``cached_depth``, so the same Depth Pro run fills the depth cache.
    """
    from .depth import cached_depth

    cache_dir = Path(cache_dir) if cache_dir is not None else INTRINSICS_CACHE
    path = cache_dir / f"{clip.id.replace('/', '__')}.json"
    w, h = _frame_size(clip)
    if path.exists():
        K = Intrinsics.from_json(path)
        if (K.width, K.height) != (w, h):
            raise ValueError(f"{clip.id}: cached intrinsics {path} are {K.width}x{K.height} "
                             f"but frames are {w}x{h}; delete the cache entry")
        log.info("%s: K from cache %s (fx=%.1f, %s)", clip.id, path, K.fx, K.source)
        return K
    r = cached_depth(clip, "depthpro", t=0, cache_root=depth_cache_root, model=model)
    f = r.focal_px
    if f is None or not math.isfinite(f) or f <= 0:
        raise ValueError(f"{clip.id}: Depth Pro returned no usable focal length ({f!r})")
    fov = f"{r.fov_deg:.2f}°" if r.fov_deg is not None else "n/a"
    K = Intrinsics(f, f, (w - 1) / 2, (h - 1) / 2, w, h, source="estimated:depthpro@frame0",
                   note=f"{r.model_id} fov={fov} device={r.device} dtype={r.dtype}")
    path.parent.mkdir(parents=True, exist_ok=True)
    K.to_json(path)
    log.info("%s: estimated K fx=%.1f (fov %s) -> %s", clip.id, f, fov, path)
    return K


def resolve_intrinsics(clip, mode: Literal["dataset", "estimated", "guess"],
                       perturb: float | None = None) -> Intrinsics:
    """The run's ``K`` for ``clip`` from ``mode``, optionally focal-perturbed. Logged."""
    if mode not in MODES:
        raise ValueError(f"intrinsics mode {mode!r} not in {MODES}")
    if mode == "dataset":
        if clip.K is None:
            raise ValueError(f"{clip.id}: intrinsics mode 'dataset' but the clip has no "
                             "dataset K; use 'estimated' or 'guess'")
        K = clip.K
    elif mode == "estimated":
        K = estimate_from_first_frame(clip)
    else:
        w, h = _frame_size(clip)
        K = Intrinsics.guess_hfov60(w, h)
    if perturb is not None:
        if not (math.isfinite(perturb) and perturb > 0):
            raise ValueError(f"focal perturb must be finite and > 0, got {perturb!r}")
        K = K.perturb(perturb)
    level = logging.WARNING if K.source.startswith("guess") else logging.INFO
    log.log(level, "%s: K source=%s fx=%.1f fy=%.1f cx=%.1f cy=%.1f (%dx%d)", clip.id, K.source,
            K.fx, K.fy, K.cx, K.cy, K.width, K.height)
    return K


def calibrate_checkerboard(images: Sequence[np.ndarray], pattern: tuple[int, int] = (9, 6),
                           square: float = 0.025, camera: str = "camera") -> Intrinsics:
    """OpenCV ``calibrateCamera`` from checkerboard views.

    ``pattern`` is the number of *inner* corners (columns, rows); ``square`` is the
    square side in metres. Views where the board is not found are skipped (logged);
    fewer than 3 usable views raises. ``note`` records the RMS reprojection error.
    """
    if not images:
        raise ValueError("calibrate_checkerboard: no images")
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    obj_pts, img_pts, size = [], [], None
    for i, img in enumerate(images):
        img = np.asarray(img)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
        if size is None:
            size = gray.shape[::-1]
        elif gray.shape[::-1] != size:
            raise ValueError(f"image {i} is {gray.shape[::-1]} but image 0 is {size} (W, H)")
        found, corners = cv2.findChessboardCorners(gray, pattern, flags=flags)
        if not found:
            log.info("calibrate %s: board not found in image %d", camera, i)
            continue
        corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
        obj_pts.append(objp)
        img_pts.append(corners)
    n = len(obj_pts)
    if n < MIN_CALIB_VIEWS:
        raise ValueError(f"calibrate {camera}: board {pattern} found in {n}/{len(images)} views; "
                         f"need at least {MIN_CALIB_VIEWS}")
    rms, M, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    w, h = size
    K = Intrinsics(float(M[0, 0]), float(M[1, 1]), float(M[0, 2]), float(M[1, 2]), w, h,
                   dist=tuple(float(x) for x in np.ravel(dist)), source=f"calibrated:{camera}",
                   note=f"rms={rms:.3f}px views={n}/{len(images)} "
                        f"pattern={pattern[0]}x{pattern[1]} square={square:g}m")
    log.info("calibrated %s: fx=%.1f fy=%.1f cx=%.1f cy=%.1f rms=%.3f px from %d views",
             camera, K.fx, K.fy, K.cx, K.cy, rms, n)
    return K
