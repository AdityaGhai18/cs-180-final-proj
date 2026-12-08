"""DAVIS 2017 480p reader, reading layer 1's download directory in place.

Layout (written by ``realtime_tracking/download_ref_davis.py``)::

    <root>/JPEGImages/480p/<name>/00000.jpg ...
    <root>/Annotations/480p/<name>/00000.png ...   palette index = instance id

The clip id is ``davis/<name>`` when ``instance_id`` is the clip's only target in
``DAVIS_TARGETS``, and ``davis/<name>#<instance_id>`` otherwise, so every
(clip, instance) pair has a distinct id. Timestamps assume 30 fps replay; that is
a replay assumption, not the capture rate. DAVIS ships no intrinsics (``K=None``).
TAP-Vid landmarks are attached when ``<annotations>/<clip id>/tapvid.json`` exists.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from ..groundtruth.schema import ANNOTATIONS_DIR, load_landmarks
from .clip import Clip
from .davis_targets import DAVIS_TARGETS
from .synthetic import PngSequence

REPO = Path(__file__).resolve().parents[3]
DAVIS_ROOT = REPO / "realtime_tracking/data/ref_davis17"
REPLAY_FPS = 30.0


def read_palette(path: Path) -> np.ndarray:
    """Palette-index label image (H,W) uint8; index 0 is background."""
    img = Image.open(path)
    if img.mode != "P":
        raise ValueError(f"{path}: expected a palette PNG, got mode {img.mode!r}")
    return np.asarray(img)


class InstanceMaskSequence(Sequence):
    """Lazy bool masks ``label == instance_id`` from palette PNGs."""

    def __init__(self, paths: list[Path], instance_id: int):
        self.paths = [Path(p) for p in paths]
        self.instance_id = instance_id

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, t):
        if isinstance(t, slice):
            return [self[i] for i in range(*t.indices(len(self)))]
        return read_palette(self.paths[t]) == self.instance_id


def davis_clip_id(name: str, instance_id: int) -> str:
    targets = DAVIS_TARGETS.get(name, [])
    if len(targets) == 1 and targets[0][0] == instance_id:
        return f"davis/{name}"
    return f"davis/{name}#{instance_id}"


def load_davis(name: str, instance_id: int, root: Path = DAVIS_ROOT,
               annotations: Path = ANNOTATIONS_DIR) -> Clip:
    root = Path(root)
    img_dir = root / "JPEGImages/480p" / name
    ann_dir = root / "Annotations/480p" / name
    if not img_dir.is_dir():
        raise FileNotFoundError(
            f"missing {img_dir}; run: python realtime_tracking/download_ref_davis.py {name}")
    frame_paths = sorted(img_dir.glob("*.jpg"))
    ann_paths = sorted(ann_dir.glob("*.png"))
    if [p.stem for p in frame_paths] != [p.stem for p in ann_paths]:
        raise ValueError(f"davis/{name}: {len(frame_paths)} frames but {len(ann_paths)} "
                         f"annotations, or their names differ")
    present = sorted({int(i) for p in ann_paths for i in np.unique(read_palette(p))} - {0})
    if instance_id not in present:
        raise ValueError(f"davis/{name}: instance {instance_id} is not in the annotations; "
                         f"present ids are {present}")

    n = len(frame_paths)
    frames = PngSequence(frame_paths, "rgb")
    clip_id = davis_clip_id(name, instance_id)
    h, w = frames[0].shape[:2]
    clip = Clip(
        id=clip_id,
        frames=frames,
        timestamps=np.arange(n) / REPLAY_FPS,
        K=None,
        masks={"gt": InstanceMaskSequence(ann_paths, instance_id)},
        meta={"scene_type": "outdoor", "dataset": "davis2017", "split": "val",
              "sequence": name, "target_instance": instance_id, "instance_ids": present,
              "resolution": [w, h], "replay_fps": REPLAY_FPS,
              "replay_fps_note": "assumed 30 fps replay, not a verified capture rate",
              "mask_source": "gt"},
    )
    lm_path = Path(annotations) / clip_id.replace("/", "__") / "tapvid.json"
    if lm_path.exists():
        ls = load_landmarks(lm_path)
        ident = ls.clip_identity
        if ident.get("frame_count") != n or list(ident.get("resolution", [])) != [w, h]:
            raise ValueError(f"{lm_path}: landmarks are for {ident.get('frame_count')} frames at "
                             f"{ident.get('resolution')}, but {clip_id} has {n} at {[w, h]}")
        clip.landmarks["tapvid"] = ls
        clip.meta["landmark_source"] = "tapvid"
    return clip
