"""The catalog of synthetic scenes (spec 6.4, clips First evaluation batch).

Seed 0 scenes are development scenes; seed 1 scenes are evaluation scenes. The
seed also seeds the object and background materials and the noise, so
evaluation scenes use different materials from development scenes.
"""
from __future__ import annotations

from .config import SceneConfig

_TEXTURED = (
    [(s, t) for s in ("plane", "cylinder", "asymmetric")
     for t in ("translate", "turntable", "turn_return")]
    + [("plane", "tilt"), ("cylinder", "lighting"), ("asymmetric", "lighting"),
       ("asymmetric", "cam_rot_center")]
)
_LOWTEX = [("cylinder", "turntable"), ("plane", "translate")]
_LONG = [("asymmetric", "turn_away_return"), ("asymmetric", "occlude_return"),
         ("cylinder", "turntable")]


def _build() -> dict[str, SceneConfig]:
    out: dict[str, SceneConfig] = {}
    for seed in (0, 1):
        entries = [(s, t, "textured") for s, t in _TEXTURED] + [(s, t, "lowtexture") for s, t in _LOWTEX]
        for shape, traj, material in entries:
            tag = "_lowtex" if material == "lowtexture" else ""
            name = f"{shape}_{traj}{tag}_seed{seed}"
            out[name] = SceneConfig(name=name, shape=shape, trajectory=traj, material=material,
                                    seed=seed)
        for shape, traj in _LONG:
            name = f"{shape}_{traj}_long_seed{seed}"
            out[name] = SceneConfig(name, shape, traj, "textured", seed=seed, n_frames=300)
        for traj in ("bend", "fold"):
            name = f"sheet_{traj}_seed{seed}"
            out[name] = SceneConfig(name, "sheet", traj, "textured", seed=seed)
    return out


CATALOG: dict[str, SceneConfig] = _build()
