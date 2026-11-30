"""Shared Lucas-Kanade feature tracker (homography, mesh2d and PnP methods)."""
from __future__ import annotations

import cv2
import numpy as np


class LKTracker:
    """Shi-Tomasi detection plus pyramidal LK tracking with a forward-backward check.

    All inputs are grayscale uint8 frames and (H, W) masks of the original frames.
    """

    def __init__(self, max_corners: int = 300, quality: float = 0.01, min_distance: int = 8,
                 erode_px: int = 5, fb_thresh: float = 1.0, win: int = 21, levels: int = 3):
        self.max_corners = max_corners
        self.quality = quality
        self.min_distance = min_distance
        self.erode_px = erode_px
        self.fb_thresh = fb_thresh
        self.win = win
        self.levels = levels

    def detect(self, gray: np.ndarray, mask: np.ndarray, existing: np.ndarray | None = None
               ) -> np.ndarray:
        """New corners inside the eroded mask, >= min_distance from ``existing``. (N,2) x,y."""
        m = (np.asarray(mask) > 0).astype(np.uint8)
        if self.erode_px > 0:
            m = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=self.erode_px)
        if not m.any():
            return np.zeros((0, 2), np.float32)
        c = cv2.goodFeaturesToTrack(gray, self.max_corners, self.quality, self.min_distance,
                                    mask=m * 255)
        if c is None:
            return np.zeros((0, 2), np.float32)
        pts = c.reshape(-1, 2).astype(np.float32)
        if existing is not None and len(existing):
            ex = np.asarray(existing, np.float32).reshape(-1, 2)
            d = np.linalg.norm(pts[:, None] - ex[None], axis=2).min(axis=1)
            pts = pts[d >= self.min_distance]
        return pts

    def track(self, prev_gray: np.ndarray, gray: np.ndarray, pts: np.ndarray, mask: np.ndarray
              ) -> tuple[np.ndarray, np.ndarray]:
        """Track ``pts`` to ``gray``. Returns (new_pts (N,2) float32, ok (N,) bool)."""
        pts = np.asarray(pts, np.float32).reshape(-1, 2)
        if len(pts) == 0:
            return np.zeros((0, 2), np.float32), np.zeros(0, bool)
        kw = dict(winSize=(self.win, self.win), maxLevel=self.levels)
        p0 = pts.reshape(-1, 1, 2)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, **kw)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None, **kw)
        new = p1.reshape(-1, 2).astype(np.float32)
        fb = np.linalg.norm(back.reshape(-1, 2) - pts, axis=1)
        ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < self.fb_thresh)
        ok &= np.isfinite(new).all(axis=1)
        h, w = gray.shape[:2]
        xi = np.round(new[:, 0]).astype(int)
        yi = np.round(new[:, 1]).astype(int)
        inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        ok &= inside
        idx = np.flatnonzero(ok)
        ok[idx] = np.asarray(mask)[yi[idx], xi[idx]] > 0
        return new, ok
