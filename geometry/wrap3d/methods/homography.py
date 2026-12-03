"""``homography``: frame-to-frame RANSAC homographies composed into H_{0->t} (spec 8.1)."""
from __future__ import annotations

import time

import cv2
import numpy as np

from ..features import LKTracker
from .base import InitData, WrapOutput


def _apply(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.concatenate([pts, np.ones((len(pts), 1))], axis=1) @ H.T
    return p[:, :2] / p[:, 2:3]


class HomographyMethod:
    """uv_t(p) = placement.uv_of_pixels(H_{0->t}^-1 p).

    Each frame, live LK tracks (with their frame-0 positions) give a RANSAC
    H_{t-1->t}, composed into H_{0->t}. Tracks that fail the LK check, leave the
    current mask or are RANSAC outliers are dropped. When live tracks fall below
    ``redetect_frac`` of the initial count, new features are detected in the mask
    and given frame-0 positions through H_{0->t}^-1.

    Valid where the mapped point lies in the frame-0 mask (nearest pixel) and the
    pixel is in the current mask.

    Lost handling (a lost frame is never terminal):
    - RANSAC returns None or H is degenerate: that frame is lost (invalid output); the
      surviving tracks are kept at their new positions and H_{0->t} is left unchanged.
    - Fewer than 4 tracks, or an empty mask: that frame is lost and the tracks are
      cleared. On the next frame with a non-empty mask, features are re-detected in
      the current mask and given frame-0 positions through the last good H^-1, and
      tracking resumes (that frame is output with the last good H). If re-detection
      leaves fewer than 4 tracks, the frame is lost too and re-detection is retried on
      the next frame (the stale H is never output as valid). Caveat: this
      assumes the object has not moved much since the last good frame; otherwise the
      re-anchored features, and so the uv, carry that unmodelled motion as drift.

    Diagnostics: ``n_tracks`` is the number of LK tracks that survived the check (or the
    count in use on frame 0 / re-detection); ``n_inliers`` those kept by RANSAC.
    """

    name = "homography"
    needs_K = False

    def __init__(self, tracker: LKTracker | None = None, ransac_px: float = 3.0,
                 redetect_frac: float = 0.5):
        self.tracker = tracker or LKTracker()
        self.ransac_px = ransac_px
        self.redetect_frac = redetect_frac

    def initialize(self, init: InitData) -> None:
        self._placement = init.placement
        self._mask0 = np.asarray(init.mask, bool)
        self._prev_gray = cv2.cvtColor(init.frame, cv2.COLOR_RGB2GRAY)
        self._H = np.eye(3)                       # H_{0->t}
        self._pts = self.tracker.detect(self._prev_gray, self._mask0)   # current positions
        self._pts0 = self._pts.copy()                                   # frame-0 positions
        self._n_init = max(len(self._pts), 1)
        self._first = True

    def _lost(self, h, w, n_tracks, n_inliers, t0) -> WrapOutput:
        return WrapOutput.invalid(h, w, {
            "n_tracks": int(n_tracks), "n_inliers": int(n_inliers),
            "timings_ms": {"update": (time.perf_counter() - t0) * 1e3}}, lost=True)

    def _drop_tracks(self) -> None:
        self._pts = np.zeros((0, 2), np.float32)
        self._pts0 = np.zeros((0, 2), np.float32)

    def update(self, frame: np.ndarray, mask: np.ndarray, timestamp: float) -> WrapOutput:
        t0 = time.perf_counter()
        mask = np.asarray(mask, bool)
        h, w = mask.shape
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        prev_gray, self._prev_gray = self._prev_gray, gray
        first = self._first
        if first:
            # Frame 0 repeats the initialization frame: H_{0->0} = I.
            self._first = False
            n_tracks = n_in = len(self._pts)
        elif not mask.any():
            self._drop_tracks()
            return self._lost(h, w, 0, 0, t0)
        elif len(self._pts) == 0:
            # Recovering after a lost frame: re-detect below, no tracking this frame.
            n_tracks = n_in = 0
        else:
            new, ok = self.tracker.track(prev_gray, gray, self._pts, mask)
            pts_prev, pts_new, pts0 = self._pts[ok], new[ok], self._pts0[ok]
            n_tracks = len(pts_new)
            if n_tracks < 4:
                self._drop_tracks()
                return self._lost(h, w, n_tracks, 0, t0)
            Hstep, inl = cv2.findHomography(pts_prev, pts_new, cv2.RANSAC, self.ransac_px)
            H = None if Hstep is None or inl is None else Hstep @ self._H
            n_in = 0 if inl is None else int(inl.sum())
            if (H is None or n_in < 4 or not np.isfinite(H).all() or abs(H[2, 2]) < 1e-12
                    or abs(np.linalg.det(H)) < 1e-12):
                self._pts, self._pts0 = pts_new, pts0     # keep tracks, H unchanged
                return self._lost(h, w, n_tracks, n_in, t0)
            inl = inl.ravel().astype(bool)
            self._H = H / H[2, 2]
            self._pts, self._pts0 = pts_new[inl], pts0[inl]

        if len(self._pts) < self.redetect_frac * self._n_init:
            fresh = self.tracker.detect(gray, mask, existing=self._pts)
            if len(fresh):
                Hinv = np.linalg.inv(self._H)
                self._pts = np.concatenate([self._pts, fresh]).astype(np.float32)
                self._pts0 = np.concatenate([self._pts0, _apply(Hinv, fresh)]).astype(np.float32)
        if not first and len(self._pts) < 4:
            # Recovery frame whose re-detection found too few features: H_{0->t} is stale,
            # so this frame is lost (not the last good H reported as valid).
            n_left = len(self._pts)
            self._drop_tracks()
            return self._lost(h, w, n_left, 0, t0)

        Hinv = np.linalg.inv(self._H)
        ys, xs = np.nonzero(mask)
        uv = np.full((h, w, 2), np.nan, np.float32)
        valid = np.zeros((h, w), bool)
        if xs.size:
            src = _apply(Hinv, np.stack([xs, ys], 1).astype(np.float64))
            sx, sy = np.round(src[:, 0]), np.round(src[:, 1])
            fin = np.isfinite(sx) & np.isfinite(sy)
            sxi = np.where(fin, sx, -1).astype(np.int64)
            syi = np.where(fin, sy, -1).astype(np.int64)
            inb = fin & (sxi >= 0) & (sxi < w) & (syi >= 0) & (syi < h)
            ok0 = np.zeros(xs.size, bool)
            ok0[inb] = self._mask0[syi[inb], sxi[inb]]
            valid[ys[ok0], xs[ok0]] = True
            uv[ys[ok0], xs[ok0]] = self._placement.uv_of_pixels(src[ok0]).astype(np.float32)
        return WrapOutput(uv=uv, valid=valid, diagnostics={
            "n_tracks": int(n_tracks), "n_inliers": int(n_in),
            "timings_ms": {"update": (time.perf_counter() - t0) * 1e3}})
