"""POT-280 reader (V06, Poster-1): AVI frames plus the official corner annotation.

Layout::

    <root>/V06/V06_<k>.avi                       501 frames, 1280x720, 30 fps
    <root>/annotation/V06_<k>_{gt_points,flag}.txt

Clip id ``pot/V06_<k>``. Row t of the annotation is video frame t (0-based); the row count
must equal the AVI's frame count. Frames are decoded lazily from the AVI (see ``AviFrames``: frame 0 and
the last 8 frames are cached; other backward access rewinds to 0 because seeking is
inexact in these MPEG-1 files).
Only every second frame is annotated: the other corner rows are NaN, and their
``quad_from_corners`` mask is empty. ``meta["corners"]`` is (T,4,2) in TL, TR, BR, BL order,
``meta["flags"]`` is (T,) from the flag file (0 clean; 1 and 2 read as occluded and
out of view, an inference documented in wrap3d.groundtruth.corners). The filled quad is a
labelled control mask, not a visible-surface mask. The suffix-to-condition mapping
(``_1`` scale, ``_2`` rotation, ``_3`` perspective, ``_4`` motion blur, ``_5`` occlusion,
``_6`` out of view, ``_7`` unconstrained) is inferred from the paper's challenge order.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from ..groundtruth.corners import QuadMaskSequence, parse_pot_corners
from ..groundtruth.schema import ANNOTATIONS_DIR, load_landmarks
from .clip import Clip

DATA = Path(__file__).resolve().parents[2] / "data"
POT_PROMPT = "a poster"
# The two V06 variants used in experiments (README "POT-280 variants"): rotation and occlusion.
POT_VARIANTS = ("V06_2", "V06_5")


class AviFrames(Sequence):
    """Lazy RGB frames from a video file.

    Frame 0 is cached permanently and the last ``cache_size`` decoded frames are kept (LRU),
    so reading t then t-1, or frame 0 on every step, does not re-decode. A miss behind the
    decoder position rewinds to 0 and decodes forward, because CAP_PROP_POS_FRAMES seeking is
    inexact in these MPEG-1 files. After a failed read the position is unknown (``_next`` is
    None) and the next miss rewinds cleanly.
    """

    def __init__(self, path: Path, cache_size: int = 8):
        self.path = Path(path)
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video {self.path}")
        self._n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = float(cap.get(cv2.CAP_PROP_FPS))
        self._cap = cap
        self._next: int | None = 0          # index the next read() returns; None = unknown
        self._cache_size = cache_size
        self._lru: OrderedDict[int, np.ndarray] = OrderedDict()
        self._frame0: np.ndarray | None = None

    def __len__(self) -> int:
        return self._n

    def _remember(self, t: int, rgb: np.ndarray) -> None:
        if t == 0:
            self._frame0 = rgb
            return
        self._lru[t] = rgb
        self._lru.move_to_end(t)
        while len(self._lru) > self._cache_size:
            self._lru.popitem(last=False)

    def __getitem__(self, t):
        if isinstance(t, slice):
            return [self[i] for i in range(*t.indices(self._n))]
        t = range(self._n)[t]
        if t == 0 and self._frame0 is not None:
            return self._frame0.copy()
        if t in self._lru:
            self._lru.move_to_end(t)
            return self._lru[t].copy()
        try:
            if self._next is None or t < self._next:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._next = 0
            while self._next < t:
                if not self._cap.grab():
                    raise ValueError(f"{self.path}: cannot decode frame {self._next}")
                self._next += 1
            ok, bgr = self._cap.read()
            if not ok:
                raise ValueError(f"{self.path}: cannot decode frame {t}")
        except BaseException:
            self._next = None
            raise
        self._next = t + 1
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self._remember(t, rgb)
        return rgb.copy()


def load_pot(seq: str, root: Path = DATA / "pot280", annotations: Path = ANNOTATIONS_DIR) -> Clip:
    root = Path(root)
    video = root / seq.split("_")[0] / f"{seq}.avi"
    if not video.exists():
        raise FileNotFoundError(f"missing {video}; run: python scripts/download_tmt_pot.py")
    frames = AviFrames(video)
    corners, flags = parse_pot_corners(root / "annotation" / f"{seq}_gt_points.txt",
                                       root / "annotation" / f"{seq}_flag.txt")
    n = len(frames)
    if len(corners) != n:
        raise ValueError(f"pot/{seq}: {len(corners)} annotation rows but {n} video frames")
    h, w = frames[0].shape[:2]
    clip = Clip(
        id=f"pot/{seq}", frames=frames, timestamps=np.arange(n) / frames.fps, K=None,
        masks={"quad_from_corners": QuadMaskSequence(corners, (h, w))},
        meta={"scene_type": "indoor", "dataset": "pot280", "sequence": seq, "planar": True,
              "prompt": POT_PROMPT, "resolution": [w, h], "fps": frames.fps,
              "corners": corners, "flags": flags, "corner_order": "TL, TR, BR, BL",
              "annotated_frames": int(np.isfinite(corners).all(axis=(1, 2)).sum()),
              "frame_index": "row t is video frame t (0-based)",
              "mask_source": "quad_from_corners"},
    )
    lm_path = Path(annotations) / clip.id.replace("/", "__") / "pot_corners.json"
    if lm_path.exists():
        ls = load_landmarks(lm_path)
        ident = ls.clip_identity
        if ident.get("frame_count") != n or list(ident.get("resolution", [])) != [w, h]:
            raise ValueError(f"{lm_path}: landmarks are for {ident.get('frame_count')} frames at "
                             f"{ident.get('resolution')}, but {clip.id} has {n} at {[w, h]}")
        clip.landmarks["pot_corners"] = ls
        clip.meta["landmark_source"] = "pot_corners"
    return clip
