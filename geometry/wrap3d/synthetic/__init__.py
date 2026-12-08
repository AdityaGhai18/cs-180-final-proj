"""Synthetic scenes: the source of dense ground truth for uv and pose (spec 6.4)."""
from .catalog import CATALOG
from .config import SceneConfig, intrinsics, tiny_config
from .generate import generate_scene, object_mesh
from .materials import make_material
from .trajectories import light_dirs, trajectory_poses

__all__ = [
    "CATALOG", "SceneConfig", "generate_scene", "intrinsics", "light_dirs", "make_material",
    "object_mesh", "tiny_config", "trajectory_poses",
]
