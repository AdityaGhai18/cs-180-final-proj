"""Loader for generated synthetic scenes (``wrap3d.synthetic.generate``).

Frames and masks load lazily from PNG. Ground truth (dense maps, poses,
landmarks) is reachable through ``dense_gt`` and ``landmarks``. For card scenes,
``masks["gt"]`` is the visible object, ``masks["silhouette_gt"]`` the object
without the card, and ``masks["occluder_gt"]`` the card. The last two are
scoring-only. ``frames`` holds RGB only and ``meta`` carries no poses or paths.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from ..camera import Intrinsics
from ..groundtruth.schema import DenseGT, load_landmarks
from ..texture import Placement
from .clip import Clip


class PngSequence(Sequence):
    """Lazy sequence of PNG images: RGB uint8 (H,W,3), or bool masks (H,W)."""

    def __init__(self, paths: list[Path], kind: str = "rgb"):
        if kind not in ("rgb", "mask"):
            raise ValueError(f"PngSequence kind must be 'rgb' or 'mask', got {kind!r}")
        self.paths = [Path(p) for p in paths]
        self.kind = kind

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, t):
        if isinstance(t, slice):
            return [self[i] for i in range(*t.indices(len(self)))]
        path = self.paths[t]
        flag = cv2.IMREAD_COLOR if self.kind == "rgb" else cv2.IMREAD_GRAYSCALE
        img = cv2.imread(str(path), flag)
        if img is None:
            raise FileNotFoundError(f"cannot read {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if self.kind == "rgb" else img > 127


def load_synthetic(path) -> Clip:
    root = Path(path)
    scene = json.loads((root / "scene.json").read_text())
    cfg = scene["config"]
    n = cfg["n_frames"]
    names = [f"{t:06d}.png" for t in range(n)]
    masks = {"gt": PngSequence([root / "mask" / nm for nm in names], "mask")}
    if cfg["trajectory"] == "occlude_return":
        masks["silhouette_gt"] = PngSequence([root / "silhouette" / nm for nm in names], "mask")
        masks["occluder_gt"] = PngSequence([root / "occluder_mask" / nm for nm in names], "mask")
    meta = {"scene_type": "indoor", "dataset": "synthetic", "config": cfg,
            "mask_source": "gt", "landmark_source": "synthetic"}
    if cfg["shape"] == "cylinder":
        meta["symmetry_axis_obj"] = [0.0, 1.0, 0.0]
    p = scene["placement"]
    placement = Placement(tuple(p["anchor"]), p["tile_px"], p["repeats"])
    return Clip(
        id=scene["id"],
        frames=PngSequence([root / "rgb" / nm for nm in names], "rgb"),
        timestamps=np.arange(n) / cfg["fps"],
        K=Intrinsics.from_json(root / "K.json"),
        masks=masks,
        landmarks={"synthetic": load_landmarks(root / "landmarks.json")},
        dense_gt=DenseGT(root, placement, scene["diameter"], n_frames=n),
        meta=meta,
    )
