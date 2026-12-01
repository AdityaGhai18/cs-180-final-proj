"""Contact sheets for reviewing landmark tracks by eye.

One row per landmark, one column per sampled frame: a ``crop`` x ``crop`` patch centred on
the landmark (zero-padded at the image border) with a cross whose colour gives the state:
green visible, yellow occluded, red out of frame; a grey patch means no entry. A header
row gives frame numbers and a left column the landmark ids. Review flags go in the
landmark set's ``notes``; the sheet never changes a track.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from ..data.clip import Clip
from .schema import LandmarkSet

STATE_RGB = {"visible": (0, 220, 0), "occluded": (255, 220, 0), "out_of_frame": (255, 0, 0)}
LABEL_W = 40
HEADER_H = 14
JPEG_QUALITY = 85   # for a .jpg/.jpeg ``out_png``


def _crop(img: np.ndarray, x: float, y: float, crop: int) -> np.ndarray:
    half = crop // 2
    pad = np.pad(img, ((crop, crop), (crop, crop), (0, 0)))
    cx = int(np.clip(round(x), -crop + half, img.shape[1] + crop - half - 1)) + crop
    cy = int(np.clip(round(y), -crop + half, img.shape[0] + crop - half - 1)) + crop
    return pad[cy - half:cy - half + crop, cx - half:cx - half + crop].copy()


def _text(img: np.ndarray, s: str, org: tuple[int, int]) -> None:
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA)


def contact_sheet(clip: Clip, landmarks: LandmarkSet, out_png, crop: int = 48, every: int = 5,
                  frames: Sequence[int] | None = None) -> Path:
    """Write the sheet for frames ``0, every, 2*every, ...`` (or the given ``frames``).

    The format follows the suffix: ``.jpg`` is written at quality ``JPEG_QUALITY``.
    """
    ts = list(frames) if frames is not None else list(range(0, clip.n_frames, every))
    lms = landmarks.landmarks
    sheet = np.zeros((HEADER_H + crop * len(lms), LABEL_W + crop * len(ts), 3), np.uint8)
    for j, t in enumerate(ts):
        _text(sheet, str(t), (LABEL_W + j * crop + 2, HEADER_H - 3))
    for i, lm in enumerate(lms):
        _text(sheet, f"#{lm.id}", (2, HEADER_H + i * crop + crop // 2 + 4))
    for j, t in enumerate(ts):
        img = np.asarray(clip.frame(t))
        x0 = LABEL_W + j * crop
        for i, lm in enumerate(lms):
            y0 = HEADER_H + i * crop
            entry = lm.track.get(t)
            if entry is None or not np.isfinite(entry[:2]).all():
                sheet[y0:y0 + crop, x0:x0 + crop] = 64
                continue
            x, y, state = entry
            patch = _crop(img, x, y, crop)
            c, r = crop // 2, max(2, crop // 8)
            col = STATE_RGB[state]
            cv2.line(patch, (c - r, c), (c + r, c), col, 1)
            cv2.line(patch, (c, c - r), (c, c + r), col, 1)
            cv2.rectangle(patch, (0, 0), (crop - 1, crop - 1), col if state != "visible" else (40, 40, 40), 1)
            sheet[y0:y0 + crop, x0:x0 + crop] = patch
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    params = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY] if out_png.suffix.lower() in (".jpg", ".jpeg") else []
    cv2.imwrite(str(out_png), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), params)
    return out_png
