"""Synthetic scene configuration."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..camera import Intrinsics

Shape = Literal["plane", "cylinder", "asymmetric", "sheet"]
Trajectory = Literal["translate", "turntable", "turn_return", "tilt", "cam_rot_center", "lighting",
                     "turn_away_return", "occlude_return", "bend", "fold"]
Material = Literal["textured", "lowtexture", "checkerboard"]


@dataclass
class SceneConfig:
    name: str
    shape: Shape
    trajectory: Trajectory
    material: Material
    replacement: str = "orange_peel"
    seed: int = 0
    n_frames: int = 90
    fps: float = 30.0
    size: tuple[int, int] = (640, 480)  # (width, height)
    f: float = 600.0
    noise_sigma: float = 2 / 255
    supersample: int = 2


def intrinsics(cfg: SceneConfig) -> Intrinsics:
    """fx = fy = f, principal point at the image centre (pixel-centre convention)."""
    w, h = cfg.size
    return Intrinsics(cfg.f, cfg.f, (w - 1) / 2, (h - 1) / 2, w, h, source="dataset",
                      note="synthetic scene")


def tiny_config(shape: Shape, trajectory: Trajectory, material: Material = "textured",
                seed: int = 0) -> SceneConfig:
    """Test-sized scene: 160x120, f = 150, 12 frames."""
    tag = {"lowtexture": "_lowtex", "checkerboard": "_checkerboard"}.get(material, "")
    return SceneConfig(name=f"tiny_{shape}_{trajectory}{tag}_seed{seed}", shape=shape,
                       trajectory=trajectory, material=material, seed=seed, n_frames=12,
                       size=(160, 120), f=150.0)
