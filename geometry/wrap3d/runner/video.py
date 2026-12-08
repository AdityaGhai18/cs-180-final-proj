"""MP4 writing and diagnostic overlays for runner videos."""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

CODECS = ("avc1", "mp4v")
HATCH_RGB = (255, 0, 255)


class VideoWriter:
    """Streaming RGB uint8 -> MP4 writer; opens on the first frame.

    Tries the ``avc1`` (H.264) codec, then ``mp4v``; raises if neither opens.
    ``codec`` holds the one used.
    """

    def __init__(self, path: Path, fps: float = 30.0):
        self.path = Path(path)
        self.fps = fps
        self.codec: str | None = None
        self.n_frames = 0
        self._writer = None
        self._size = None

    def _open(self, width: int, height: int) -> None:
        for codec in CODECS:
            w = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*codec), self.fps,
                                (width, height))
            if w.isOpened():
                self._writer, self.codec, self._size = w, codec, (width, height)
                return
            w.release()
        raise RuntimeError(f"cannot open a video writer for {self.path} with codecs {CODECS}")

    def write(self, frame: np.ndarray) -> None:
        frame = np.asarray(frame)
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"video frames must be HxWx3 uint8, got {frame.shape} {frame.dtype}")
        h, w = frame.shape[:2]
        if self._writer is None:
            self._open(w, h)
        elif (w, h) != self._size:
            raise ValueError(f"frame size {(w, h)} differs from the video's {self._size}")
        self._writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        self.n_frames += 1

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def write_video(path: Path, frames: Iterable[np.ndarray], fps: float = 30.0) -> str:
    """Write RGB uint8 frames to ``path``; returns the codec used."""
    with VideoWriter(path, fps) as vw:
        for f in frames:
            vw.write(f)
    if vw.codec is None:
        raise ValueError(f"write_video({path}): no frames")
    return vw.codec


def hatch(image: np.ndarray, region: np.ndarray, period: int = 6) -> np.ndarray:
    """Paint diagonal stripes over ``region`` (a copy; pixels outside ``region`` untouched)."""
    out = np.array(image, copy=True)
    h, w = region.shape
    yy, xx = np.mgrid[0:h, 0:w]
    stripes = ((xx + yy) % period) < period // 2
    out[np.asarray(region, bool) & stripes] = HATCH_RGB
    return out


def save_png(path: Path, rgb: np.ndarray) -> None:
    if not cv2.imwrite(str(path), cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)):
        raise OSError(f"cannot write {path}")
