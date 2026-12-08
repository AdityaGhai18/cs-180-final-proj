"""Object, camera and light trajectories for synthetic scenes.

World frame = the frame-0 camera frame (OpenCV axes: x right, y down, z
forward). Each frame has an object-in-world pose ``T_world_obj`` and a
camera-in-world pose ``T_world_cam``; ``T_cam_obj = inv(T_world_cam) @
T_world_obj``. The background plane is fixed in the world at z = 1.2 m.

With s = t / (n_frames - 1) in [0, 1]:

- ``translate``: x = 0.08 sin(2 pi s) m, z = 0.6 + 0.1 sin(pi s) m.
- ``turntable``: rotation about the object's y axis, 60 deg * s.
- ``turn_return``: rotation about the object's y axis, 60 deg * (1 - cos 2 pi s) / 2.
- ``turn_away_return``: the same turn and return with a 150 deg peak, which
  exposes the asymmetric object's flattened side and texture seam.
- ``tilt`` (plane only): rotation about the object's x axis, 40 deg * sin(2 pi s).
- ``cam_rot_center``: the camera yaws 10 deg * sin(2 pi s) about its own centre.
- ``lighting``: static object and camera; the light sweeps (``light_dirs``).
- ``occlude_return``: static object and camera; the card sweeps across the object.
- ``bend`` and ``fold``: static sheet pose; its object-frame vertices move.

Lighting: ``light_dirs`` returns unit vectors toward the light in the world
frame. Azimuth a is measured about the world vertical axis from the direction
toward the camera (-z), positive to the right (+x); elevation is 30 deg above
the horizon: l = (sin a cos e, -sin e, -cos a cos e). The fixed light is at
a = -30 deg (upper left, in front). ``lighting`` sweeps the azimuth through
120 deg, from -60 deg (left) through frontal to +60 deg (right); relative to
its start the azimuth goes 0 -> 120 deg.
"""
from __future__ import annotations

import numpy as np

from ..camera import invert_pose, make_pose
from .config import SceneConfig

OBJECT_DISTANCE = 0.6
BACKGROUND_DISTANCE = 1.2
OCCLUDED_OBJECT_DISTANCE = 0.66
OCCLUDER_DISTANCE = 0.4
OCCLUDER_SIZE = (0.15, 0.25)
OCCLUDER_HULL_CLEARANCE = 0.05
DEFORMING_TRAJECTORIES = ("bend", "fold")
LIGHT_ELEVATION_DEG = 30.0
FIXED_LIGHT_AZIMUTH_DEG = -30.0
LIGHT_SWEEP_START_DEG = -60.0
LIGHT_SWEEP_DEG = 120.0


def rot_x(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


# Base orientation of each primitive in the world. The cylinder's uv seam
# (object +x) and the asymmetric shape's phi seam and flattened side (object -x)
# face away from the camera, and stay hidden through a 60 deg turn. Both
# shapes' uv poles lie on the object y axis (top and bottom), the turntable axis.
BASE_ROTATION = {"plane": np.eye(3), "sheet": np.eye(3), "cylinder": rot_y(-90.0),
                 "asymmetric": rot_y(90.0)}


def _phase(cfg: SceneConfig) -> np.ndarray:
    return np.linspace(0.0, 1.0, cfg.n_frames) if cfg.n_frames > 1 else np.zeros(1)


def deform_vertices(cfg: SceneConfig, rest_vertices: np.ndarray, t: int) -> np.ndarray:
    """Map rest vertices to frame t, keeping the sheet's vertex order and lengths."""
    s = t / max(cfg.n_frames - 1, 1)
    if cfg.trajectory == "bend":
        kappa = np.sin(np.pi * s) ** 2 / 0.15
        x = rest_vertices[:, 0]
        a = kappa * x
        vertices = rest_vertices.copy()
        vertices[:, 0] = x * np.sinc(a / np.pi)   # sin(kappa*x) / kappa
        vertices[:, 2] += x * np.sin(a / 2) * np.sinc(a / (2 * np.pi))
        return vertices
    if cfg.trajectory == "fold":
        vertices = rest_vertices.copy()
        right = rest_vertices[:, 0] > 0
        vertices[right] = rest_vertices[right] @ rot_y(160.0 * s).T
        return vertices
    return rest_vertices


def occluder_pose(cfg: SceneConfig, t: int) -> np.ndarray:
    """Camera-frame pose of the card, sweeping left to right in phase time."""
    s = t / max(cfg.n_frames - 1, 1)
    # The centre barely moves over the full-cover interval (0.4 to 0.6).
    x = np.interp(s, [0, 0.2, 0.4, 0.6, 0.667, 1], [-0.22, -0.136, 0.003, 0.013, 0.155, 0.3])
    return make_pose(np.eye(3), [x, 0.0, OCCLUDER_DISTANCE])


def world_poses(cfg: SceneConfig) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per-frame (T_world_obj, T_world_cam)."""
    if cfg.trajectory == "tilt" and cfg.shape != "plane":
        raise ValueError(f"trajectory 'tilt' is plane-only, got shape {cfg.shape!r}")
    if cfg.trajectory in DEFORMING_TRAJECTORIES and cfg.shape != "sheet":
        raise ValueError(f"trajectory {cfg.trajectory!r} requires a sheet, got {cfg.shape!r}")
    R0 = BASE_ROTATION[cfg.shape]
    T_obj, T_cam = [], []
    for s in _phase(cfg):
        t = np.array([0.0, 0.0, OBJECT_DISTANCE])
        R = R0
        R_cam = np.eye(3)
        if cfg.trajectory == "translate":
            t = t + [0.08 * np.sin(2 * np.pi * s), 0.0, 0.1 * np.sin(np.pi * s)]
        elif cfg.trajectory == "turntable":
            R = R0 @ rot_y(60.0 * s)
        elif cfg.trajectory == "turn_return":
            R = R0 @ rot_y(60.0 * (1 - np.cos(2 * np.pi * s)) / 2)
        elif cfg.trajectory == "turn_away_return":
            R = R0 @ rot_y(150.0 * np.sin(np.pi * s) ** 2)
        elif cfg.trajectory == "tilt":
            R = R0 @ rot_x(40.0 * np.sin(2 * np.pi * s))
        elif cfg.trajectory == "cam_rot_center":
            R_cam = rot_y(10.0 * np.sin(2 * np.pi * s))
        elif cfg.trajectory == "occlude_return":
            t[2] = OCCLUDED_OBJECT_DISTANCE
        elif cfg.trajectory not in ("lighting", *DEFORMING_TRAJECTORIES):
            raise ValueError(f"unknown trajectory {cfg.trajectory!r}")
        T_obj.append(make_pose(R, t))
        T_cam.append(make_pose(R_cam, np.zeros(3)))
    return T_obj, T_cam


def background_world_pose() -> np.ndarray:
    """T_world_bg: background plane (normal +z) centred on the optical axis at z = 1.2 m."""
    return make_pose(np.eye(3), [0.0, 0.0, BACKGROUND_DISTANCE])


def trajectory_poses(cfg: SceneConfig) -> list[np.ndarray]:
    """Per-frame T_cam_obj."""
    T_obj, T_cam = world_poses(cfg)
    return [invert_pose(c) @ o for o, c in zip(T_obj, T_cam)]


def background_poses(cfg: SceneConfig) -> list[np.ndarray]:
    """Per-frame T_cam_bg."""
    _, T_cam = world_poses(cfg)
    T_bg = background_world_pose()
    return [invert_pose(c) @ T_bg for c in T_cam]


def light_direction(azimuth_deg: float, elevation_deg: float = LIGHT_ELEVATION_DEG) -> np.ndarray:
    a, e = np.radians(azimuth_deg), np.radians(elevation_deg)
    return np.array([np.sin(a) * np.cos(e), -np.sin(e), -np.cos(a) * np.cos(e)])


def light_dirs(cfg: SceneConfig) -> list[np.ndarray]:
    """Per-frame unit vector toward the light, in the world frame."""
    if cfg.trajectory == "lighting":
        return [light_direction(LIGHT_SWEEP_START_DEG + LIGHT_SWEEP_DEG * s) for s in _phase(cfg)]
    return [light_direction(FIXED_LIGHT_AZIMUTH_DEG) for _ in range(cfg.n_frames)]
