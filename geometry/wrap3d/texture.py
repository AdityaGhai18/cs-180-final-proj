"""Shared texture stage: placement, lookup, shading and compositing.

Every method's output goes through this module so methods cannot differ in
placement, sampling or shading. Coordinates are (u, v) = (x, y) = (column, row);
integer pixel coordinates are pixel centers. uv coordinates are unwrapped;
wrap-around happens only inside ``lookup``.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .camera import Intrinsics, project

_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


@dataclass(frozen=True)
class Placement:
    anchor: tuple[float, float]
    tile_px: float
    repeats: int = 4

    @classmethod
    def from_mask(cls, mask: np.ndarray, repeats: int = 4) -> "Placement":
        ys, xs = np.nonzero(np.asarray(mask, bool))
        if xs.size == 0:
            raise ValueError("Placement.from_mask: mask is empty, cannot place texture")
        diag = float(np.hypot(xs.max() - xs.min(), ys.max() - ys.min()))
        if diag == 0:
            raise ValueError("Placement.from_mask: mask is a single pixel, so tile_px would be 0; "
                             "cannot place texture")
        return cls(anchor=(float(xs.mean()), float(ys.mean())),
                   tile_px=diag / repeats, repeats=repeats)

    def uv_of_pixels(self, pts: np.ndarray) -> np.ndarray:
        return (np.asarray(pts, float) - np.asarray(self.anchor)) / self.tile_px

    def uv_from_points(self, K: Intrinsics, P_O: np.ndarray) -> np.ndarray:
        """uv of 3D points in the initialization camera frame (projected through K)."""
        P = np.asarray(P_O, float)
        return self.uv_of_pixels(project(K, P.reshape(-1, 3)).reshape(P.shape[:-1] + (2,)))


def lookup(texture: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Sample the source texture at unwrapped uv; one tile is the whole image.

    Returns float32 (H, W, 3) in [0, 1]; non-finite uv gives 0.
    """
    h, w = texture.shape[:2]
    uv = np.asarray(uv, np.float64)
    finite = np.isfinite(uv).all(axis=-1)
    frac = np.mod(np.where(finite[..., None], uv, 0.0), 1.0)
    map_x = (frac[..., 0] * w - 0.5).astype(np.float32)
    map_y = (frac[..., 1] * h - 0.5).astype(np.float32)
    tex = np.ascontiguousarray(texture, dtype=np.float32) / 255.0
    out = cv2.remap(tex, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    out = np.clip(out, 0.0, 1.0).astype(np.float32)
    out[~finite] = 0.0
    return out


def triplanar_placement(points: np.ndarray, repeats: int = 4) -> tuple[np.ndarray, float]:
    """Return the point centroid and the bounding-box diagonal divided by repeats."""
    points = np.asarray(points, float).reshape(-1, 3)
    if len(points) == 0:
        return np.full(3, np.nan), float("nan")
    return points.mean(axis=0), float(np.linalg.norm(np.ptp(points, axis=0))) / repeats


def triplanar(texture: np.ndarray, q: np.ndarray, normals: np.ndarray, k: int = 4) -> np.ndarray:
    """Blend three planar projections with weights proportional to |n|^k."""
    q = np.asarray(q, np.float64)
    w = np.abs(np.asarray(normals, np.float64)) ** k
    w = w / np.maximum(w.sum(axis=-1, keepdims=True), 1e-12)
    planes = (q[..., [1, 2]], q[..., [0, 2]], q[..., [0, 1]])  # x-, y-, z-facing
    out = np.zeros(q.shape[:-1] + (3,), np.float32)
    for i, uv in enumerate(planes):
        out += w[..., i:i + 1].astype(np.float32) * lookup(texture, uv)
    return out


def shade(layer: np.ndarray, frame: np.ndarray, mask: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """layer * (Y / mean_mask(Y))^gamma clipped to [0, 1]; same Y as image_pipeline."""
    rgb = np.asarray(frame)
    rgb = rgb.astype(np.float32) / 255.0 if rgb.dtype == np.uint8 else rgb.astype(np.float32)
    y = rgb @ _LUMA
    shading = y / max(float(y[mask].mean()), 1e-6)
    return np.clip(layer * (shading ** gamma)[..., None], 0.0, 1.0).astype(np.float32)


def composite(frame: np.ndarray, shaded: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Replace valid pixels only; every other pixel must stay byte-identical."""
    out = frame.copy()
    out[valid] = (np.clip(shaded[valid], 0.0, 1.0) * 255).astype(np.uint8)
    assert np.array_equal(out[~valid], frame[~valid]), "composite changed pixels outside valid"
    return out


def numbered_grid(size: int = 512, cells: int = 4) -> np.ndarray:
    """Test texture: visible cell borders and a number in each cell."""
    img = np.full((size, size, 3), 235, np.uint8)
    step = size // cells
    for i in range(cells):
        for j in range(cells):
            x0, y0 = j * step, i * step
            shade_v = 255 if (i + j) % 2 == 0 else 215
            img[y0:y0 + step, x0:x0 + step] = shade_v
            cv2.rectangle(img, (x0, y0), (x0 + step - 1, y0 + step - 1), (0, 0, 0), 3)
            cv2.putText(img, str(i * cells + j + 1), (x0 + step // 4, y0 + step * 5 // 8),
                        cv2.FONT_HERSHEY_SIMPLEX, step / 64, (200, 30, 30), max(2, step // 40),
                        cv2.LINE_AA)
    return img


def checkerboard(size: int = 512, n: int = 8) -> np.ndarray:
    """Test texture: n x n black/white squares."""
    idx = (np.arange(size) * n // size)
    board = ((idx[:, None] + idx[None, :]) % 2 == 0).astype(np.uint8) * 255
    return np.repeat(board[..., None], 3, axis=2)
