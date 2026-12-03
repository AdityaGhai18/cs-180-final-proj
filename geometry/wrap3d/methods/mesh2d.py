"""``mesh2d``: Delaunay mesh over frame-0 LK features, fixed topology (spec 8.1).

Vertices follow LK tracks; a lost track stays lost (no re-detection, so coverage
loss is measured rather than hidden). A face is invalid when any of its vertices
is lost or its signed area flips sign relative to frame 0 (foldover).
"""
from __future__ import annotations

import time

import cv2
import numpy as np
from scipy.spatial import Delaunay

from ..features import LKTracker
from .base import InitData, WrapOutput
from .raster2d import rasterize_2d, signed_areas


def face_validity(verts0: np.ndarray, verts: np.ndarray, faces: np.ndarray,
                  alive: np.ndarray) -> tuple[np.ndarray, int]:
    """(face_ok (F,), n_foldovers). Foldovers are counted among faces with live vertices."""
    alive = np.asarray(alive, bool)
    faces = np.asarray(faces, int)
    all_alive = alive[faces].all(axis=1)
    with np.errstate(invalid="ignore"):
        flipped = np.sign(signed_areas(verts, faces)) != np.sign(signed_areas(verts0, faces))
    flipped &= all_alive
    return all_alive & ~flipped, int(flipped.sum())


class Mesh2DMethod:
    name = "mesh2d"
    needs_K = False

    def __init__(self, tracker: LKTracker | None = None) -> None:
        self.tracker = tracker or LKTracker()

    def initialize(self, init: InitData) -> None:
        self._placement = init.placement
        self._prev_gray = None
        self._faces = np.zeros((0, 3), int)
        self._pts0 = np.zeros((0, 2), np.float32)
        self._pts = self._pts0
        self._alive = np.zeros(0, bool)
        gray = cv2.cvtColor(np.asarray(init.frame), cv2.COLOR_RGB2GRAY)
        pts = self.tracker.detect(gray, np.asarray(init.mask, bool))
        if len(pts) >= 3:
            try:
                self._faces = Delaunay(pts.astype(np.float64)).simplices.astype(int)
            except Exception:  # degenerate geometry (e.g. collinear points)
                self._faces = np.zeros((0, 3), int)
        if len(self._faces):
            self._pts0 = pts
            self._pts = pts.copy()
            self._alive = np.ones(len(pts), bool)
            self._uv = self._placement.uv_of_pixels(pts).astype(np.float64)

    def update(self, frame: np.ndarray, mask: np.ndarray, timestamp: float) -> WrapOutput:
        t_start = time.perf_counter()
        mask = np.asarray(mask, bool)
        h, w = mask.shape
        gray = cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2GRAY)
        if len(self._faces) == 0:
            return WrapOutput.invalid(h, w, {"n_faces_valid": 0, "n_foldovers": 0,
                                             "n_tracks_alive": 0}, lost=True)
        if self._prev_gray is not None and self._alive.any():
            idx = np.flatnonzero(self._alive)
            new, ok = self.tracker.track(self._prev_gray, gray, self._pts[idx], mask)
            self._pts[idx[ok]] = new[ok]
            self._alive[idx[~ok]] = False
        self._prev_gray = gray
        face_ok, n_fold = face_validity(self._pts0, self._pts, self._faces, self._alive)
        n_valid = int(face_ok.sum())
        diag = {"n_faces_valid": n_valid, "n_foldovers": n_fold,
                "n_tracks_alive": int(self._alive.sum()), "n_faces": len(self._faces)}
        if n_valid == 0:
            diag["timings_ms"] = (time.perf_counter() - t_start) * 1e3
            return WrapOutput.invalid(h, w, diag, lost=True)
        uv_map, tri = rasterize_2d(self._pts.astype(np.float64), self._faces, self._uv,
                                   h, w, face_ok=face_ok)
        valid = (tri >= 0) & mask
        uv = np.where(valid[..., None], uv_map, np.float32(np.nan)).astype(np.float32)
        diag["timings_ms"] = (time.perf_counter() - t_start) * 1e3
        return WrapOutput(uv=uv, valid=valid, lost=False, diagnostics=diag)
