"""Generic reader for a video file or a folder of images (future recordings, TMT previews).

A folder loads lazily (images sorted by name). A file is decoded into memory.
``fps``: a file's container rate when not given; a folder defaults to 30 fps
replay, recorded in ``meta["fps_source"]``. ``K`` is ``None``: intrinsics come
from calibration or estimation, never from here. ``scene_type`` must be given
for ``Clip.validate()`` to pass.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .clip import Clip
from .synthetic import PngSequence

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
DEFAULT_FPS = 30.0


def _read_video(path: Path) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    rate = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"{path}: no frames decoded")
    return frames, rate


def load_video(path_or_dir, fps: float | None = None, scene_type: str | None = None,
               clip_id: str | None = None) -> Clip:
    path = Path(path_or_dir)
    if path.is_dir():
        paths = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if not paths:
            raise FileNotFoundError(f"no images in {path}")
        frames = PngSequence(paths, "rgb")
        rate, fps_source = (fps, "given") if fps is not None else (DEFAULT_FPS, "assumed 30 fps replay")
    else:
        frames, container = _read_video(path)
        if fps is not None:
            rate, fps_source = fps, "given"
        elif container > 0:
            rate, fps_source = container, "container"
        else:
            rate, fps_source = DEFAULT_FPS, "assumed 30 fps replay (container has none)"
    meta = {"dataset": "video", "source_path": str(path), "fps": rate, "fps_source": fps_source}
    if scene_type is not None:
        meta["scene_type"] = scene_type
    return Clip(id=clip_id or f"video/{path.stem}", frames=frames,
                timestamps=np.arange(len(frames)) / rate, K=None, meta=meta)
