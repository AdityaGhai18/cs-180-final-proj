"""TMT (Tracking Manipulation Tasks) reader: raw image sequences plus corner ground truth.

Layout (written by ``scripts/download_tmt_pot.py``)::

    <root>/<name>/<name>/frame00001.jpg ...     the zip's own top-level folder is <name>
    <root>/gt/<name>.txt                         corner file, see wrap3d.groundtruth.corners

Clip id ``tmt/<name>``. Frame index t is 0-based: ``frame00001.jpg`` is t=0, so
``frame{t+1:05d}.jpg``; corner row t belongs to the same frame. No intrinsics (``K=None``).
Timestamps assume 30 fps replay, a replay assumption and not a verified capture rate.
``masks["quad_from_corners"]`` is the filled corner quad, a labelled control and not a
visible-surface mask. ``meta["corners"]`` is (T,4,2). Corner landmarks are attached from
``<annotations>/<clip id>/tmt_corners.json`` when it exists. Row 0 is a manual
initialisation and later rows are tracker output, so "exact" means exact for the dataset's labels.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

from ..groundtruth.corners import QuadMaskSequence, parse_tmt_corners
from ..groundtruth.schema import ANNOTATIONS_DIR, load_landmarks
from .clip import Clip
from .synthetic import PngSequence

DATA = Path(__file__).resolve().parents[2] / "data"
REPLAY_FPS = 30.0
TMT_CLIPS = {                     # name -> (planar, SAM 3 prompt)
    "dl_bookI_s1": (True, "a book"),
    "dl_mugIII_s1": (False, "a mug"),
    "dl_bookIII_s1": (True, "a book"),
}


def load_tmt(name: Literal["dl_bookI_s1", "dl_mugIII_s1", "dl_bookIII_s1"], root: Path = DATA / "tmt",
             annotations: Path = ANNOTATIONS_DIR) -> Clip:
    if name not in TMT_CLIPS:
        raise ValueError(f"unknown TMT clip {name!r}; expected one of {sorted(TMT_CLIPS)}")
    root = Path(root)
    img_dir = root / name / name
    if not img_dir.is_dir():
        raise FileNotFoundError(f"missing {img_dir}; run: python scripts/download_tmt_pot.py")
    paths = sorted(img_dir.glob("frame*.jpg"))
    corners = parse_tmt_corners(root / "gt" / f"{name}.txt")
    if len(corners) != len(paths):
        raise ValueError(f"tmt/{name}: {len(corners)} corner rows but {len(paths)} frames")
    if [p.name for p in paths] != [f"frame{i + 1:05d}.jpg" for i in range(len(paths))]:
        raise ValueError(f"tmt/{name}: frame names are not frame00001.jpg.. consecutive")
    frames = PngSequence(paths, "rgb")      # decodes any image format via cv2.imread
    h, w = frames[0].shape[:2]
    n = len(paths)
    clip = Clip(
        id=f"tmt/{name}", frames=frames, timestamps=np.arange(n) / REPLAY_FPS, K=None,
        masks={"quad_from_corners": QuadMaskSequence(corners, (h, w))},
        meta={"scene_type": "indoor", "dataset": "tmt", "sequence": name,
              "planar": TMT_CLIPS[name][0], "prompt": TMT_CLIPS[name][1],
              "resolution": [w, h], "replay_fps": REPLAY_FPS,
              "replay_fps_note": "assumed 30 fps replay, not a verified capture rate",
              "corners": corners, "corner_order": "UL, UR, LR, LL",
              "frame_index": "t=0 is frame00001.jpg",
              "mask_source": "quad_from_corners"},
    )
    lm_path = Path(annotations) / clip.id.replace("/", "__") / "tmt_corners.json"
    if lm_path.exists():
        ls = load_landmarks(lm_path)
        ident = ls.clip_identity
        if ident.get("frame_count") != n or list(ident.get("resolution", [])) != [w, h]:
            raise ValueError(f"{lm_path}: landmarks are for {ident.get('frame_count')} frames at "
                             f"{ident.get('resolution')}, but {clip.id} has {n} at {[w, h]}")
        clip.landmarks["tmt_corners"] = ls
        clip.meta["landmark_source"] = "tmt_corners"
    return clip
