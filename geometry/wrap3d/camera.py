"""Pinhole camera intrinsics and rigid-pose utilities.

Camera axes are OpenCV (x right, y down, z forward). Integer pixel coordinates
are pixel centers. ``T_cam_obj`` maps object-frame points into the camera frame.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    dist: tuple[float, ...] = ()
    source: str = "unknown"
    note: str = ""

    def matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def scale_to(self, width: int, height: int) -> "Intrinsics":
        """Rescale to a new resolution using the pixel-center convention."""
        sx, sy = width / self.width, height / self.height
        return replace(
            self,
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=(self.cx + 0.5) * sx - 0.5,
            cy=(self.cy + 0.5) * sy - 0.5,
            width=width,
            height=height,
            note=(self.note + "; " if self.note else "")
            + f"rescaled from {self.width}x{self.height}",
        )

    def perturb(self, scale: float) -> "Intrinsics":
        """Scale the focal lengths (principal point unchanged)."""
        return replace(
            self,
            fx=self.fx * scale,
            fy=self.fy * scale,
            source=f"{self.source}+perturb×{scale:g}",
        )

    def to_json(self, path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path) -> "Intrinsics":
        d = json.loads(Path(path).read_text())
        d["dist"] = tuple(d.get("dist", ()))
        return cls(**d)

    @classmethod
    def guess_hfov60(cls, width: int, height: int) -> "Intrinsics":
        f = (width / 2) / math.tan(math.radians(30))
        return cls(f, f, (width - 1) / 2, (height - 1) / 2, width, height, source="guess:hfov60")


def project(K: Intrinsics, pts_cam: np.ndarray) -> np.ndarray:
    """(N,3) camera-frame points -> (N,2) pixel coordinates (u, v)."""
    p = np.asarray(pts_cam, dtype=float)
    z = p[:, 2]
    return np.stack([K.fx * p[:, 0] / z + K.cx, K.fy * p[:, 1] / z + K.cy], axis=1)


def unproject(K: Intrinsics, uv: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """(N,2) pixels and (N,) depths along the optical axis -> (N,3) camera points."""
    uv = np.asarray(uv, dtype=float)
    Z = np.asarray(Z, dtype=float)
    return np.stack([(uv[:, 0] - K.cx) / K.fx * Z, (uv[:, 1] - K.cy) / K.fy * Z, Z], axis=1)


def pixel_grid(height: int, width: int) -> np.ndarray:
    """(H, W, 2) grid of pixel-center coordinates in (u, v) order."""
    u, v = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    return np.stack([u, v], axis=-1)


def make_pose(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, dtype=float)
    T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return T


def invert_pose(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make_pose(R.T, -R.T @ t)


def transform(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=float)
    return pts @ T[:3, :3].T + T[:3, 3]


def rotation_angle_deg(R: np.ndarray) -> float:
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))
