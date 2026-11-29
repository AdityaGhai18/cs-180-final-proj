"""TAP-Vid-DAVIS point tracks as landmarks on our DAVIS clips (spec §6.5 "tapvid").

The pickle maps video name -> {"video": (T,h,w,3) uint8, "points": (N,T,2) float32
x/y, "occluded": (N,T) bool}; for DAVIS the videos are the 854x480 originals.
Points are normalized to [0, 1]; how they map to our pixel-centre coordinates
is the ``scale_mode``:

- ``"norm_x_size"``: ``x_px = x * W`` (normalized 0 is the centre of pixel 0)
- ``"norm_x_size_minus_half"``: ``x_px = x * W - 0.5`` (normalized 0 and 1 are the image's outer edges)

The adapter never guesses the mode: the caller passes the one confirmed by
``tapvid_overlay`` (see ``scripts/build_landmarks.py``'s ``TAPVID_SCALE_MODE``).
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from ..data.clip import Clip, frames_sha256
from .schema import Landmark, LandmarkSet

ScaleMode = Literal["norm_x_size", "norm_x_size_minus_half"]
SCALE_MODES = ("norm_x_size", "norm_x_size_minus_half")
WEAK_TRACKS = 5
EVAL_SIZE = 256   # TAP-Vid evaluates at 256x256
ANNOTATOR = "TAP-Vid-DAVIS human annotators (Doersch et al. 2022), flow-assisted"


class _NumpyOnlyUnpickler(pickle.Unpickler):
    """Unpickle only plain containers and numpy arrays; anything else is refused."""

    ALLOWED = {
        ("numpy", "ndarray"), ("numpy", "dtype"),
        ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
        ("numpy._core.numeric", "_frombuffer"),
        ("collections", "OrderedDict"), ("builtins", "slice"),
    }

    def find_class(self, module, name):
        if module.startswith("numpy.core"):   # pickles written by numpy 1.x
            module = "numpy._core" + module[len("numpy.core"):]
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"refusing to unpickle {module}.{name}")
        return super().find_class(module, name)


def load_tapvid(path) -> dict[str, dict]:
    """name -> {"points": (N,T,2), "occluded": (N,T), "video_shape": (T,h,w,3), "video": frames}."""
    with open(path, "rb") as f:
        raw = _NumpyOnlyUnpickler(f).load()
    out = {}
    for name, v in raw.items():
        points = np.asarray(v["points"], np.float32)
        occluded = np.asarray(v["occluded"], bool)
        if points.ndim != 3 or points.shape[2] != 2 or occluded.shape != points.shape[:2]:
            raise ValueError(f"{name}: points {points.shape} / occluded {occluded.shape} "
                             f"are not (N,T,2) / (N,T)")
        out[name] = {"points": points, "occluded": occluded,
                     "video_shape": tuple(np.shape(v["video"])), "video": v["video"]}
    return out


def to_pixels(points: np.ndarray, width: int, height: int, scale_mode: ScaleMode) -> np.ndarray:
    if scale_mode not in SCALE_MODES:
        raise ValueError(f"scale_mode must be one of {SCALE_MODES}, got {scale_mode!r}")
    px = np.asarray(points, np.float64) * np.array([width, height], np.float64)
    return px - 0.5 if scale_mode == "norm_x_size_minus_half" else px


def _checked(name: str, tapvid: dict, clip: Clip, scale_mode) -> tuple[dict, int, int]:
    if scale_mode not in SCALE_MODES:
        raise ValueError(f"scale_mode must be one of {SCALE_MODES}, got {scale_mode!r}")
    entry = tapvid[name]
    n_t = entry["points"].shape[1]
    if n_t != clip.n_frames:
        raise ValueError(f"{name}: TAP-Vid has {n_t} frames but {clip.id} has {clip.n_frames} frames")
    finite = entry["points"][np.isfinite(entry["points"])]
    if finite.size and (finite.min() < -0.5 or finite.max() > 1.5):
        raise ValueError(f"{name}: TAP-Vid points span [{finite.min():.3g}, {finite.max():.3g}]; "
                         f"expected normalized coordinates in [0, 1]")
    h, w = clip.frame(0).shape[:2]
    return entry, w, h


def _in_frame(x: float, y: float, w: int, h: int) -> bool:
    return -0.5 <= x < w - 0.5 and -0.5 <= y < h - 0.5


def tapvid_to_landmarks(name: str, tapvid: dict, clip: Clip, scale_mode: ScaleMode,
                        erode_px: int = 3) -> LandmarkSet:
    """Tracks whose first visible point lies in ``masks["gt"]`` eroded by ``erode_px``.

    Each kept track starts at that first visible frame. A frame's state is
    ``out_of_frame`` when the point lies outside the image, else ``occluded``
    when TAP-Vid flags it, else ``visible``. Landmark ids are TAP-Vid track indices.
    """
    entry, w, h = _checked(name, tapvid, clip, scale_mode)
    px = to_pixels(entry["points"], w, h, scale_mode)
    occ = entry["occluded"]
    n_tracks, n_t = occ.shape
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
    eroded: dict[int, np.ndarray] = {}

    landmarks = []
    for i in range(n_tracks):
        vis = np.flatnonzero(~occ[i] & np.isfinite(px[i]).all(axis=1))
        if vis.size == 0:
            continue
        f = int(vis[0])
        x, y = px[i, f]
        if not _in_frame(x, y, w, h):
            continue
        if f not in eroded:
            m = np.asarray(clip.masks["gt"][f], np.uint8)
            eroded[f] = cv2.erode(m, kernel, borderValue=0).astype(bool)
        if not eroded[f][int(round(y)), int(round(x))]:
            continue
        track = {}
        for t in range(f, n_t):
            xt, yt = (float(v) for v in px[i, t])
            if not (np.isfinite(xt) and np.isfinite(yt)):
                continue
            state = ("out_of_frame" if not _in_frame(xt, yt, w, h)
                     else "occluded" if occ[i, t] else "visible")
            track[t] = (xt, yt, state)
        landmarks.append(Landmark(id=i, first_frame=f, track=track))

    k = len(landmarks)
    notes = (f"{k} of {n_tracks} TAP-Vid tracks start (first visible point) inside the gt mask "
             f"eroded by {erode_px} px; scale_mode={scale_mode}")
    if k < WEAK_TRACKS:
        notes += f"; weak: fewer than {WEAK_TRACKS} on-target tracks"
    return LandmarkSet(
        clip_id=clip.id,
        clip_identity={"frames_sha256": frames_sha256(clip.frames), "frame_count": clip.n_frames,
                       "resolution": [w, h]},
        source="tapvid",
        strength="human_flow_assisted",
        annotator=ANNOTATOR,
        target={"instance_id": clip.meta.get("target_instance"), "mask_source": "gt",
                "erode_px": erode_px, "scale_mode": scale_mode, "tapvid_video": name},
        frames=list(range(n_t)),
        landmarks=landmarks,
        notes=notes,
    )


def _draw_points(img: np.ndarray, px: np.ndarray, occ: np.ndarray, radius: int) -> np.ndarray:
    out = np.ascontiguousarray(img).copy()
    for i, ((x, y), o) in enumerate(zip(px, occ)):
        if o or not np.isfinite([x, y]).all():
            continue
        hue = int(180 * i / max(len(px), 1))
        bgr = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2RGB)[0, 0].tolist()
        # cv2 draws at integer coords; shift=4 gives 1/16 px precision.
        c = (int(round(x * 16)), int(round(y * 16)))
        cv2.circle(out, c, radius * 16, bgr, 1, cv2.LINE_AA, shift=4)
        cv2.circle(out, c, 16, bgr, -1, cv2.LINE_AA, shift=4)
    return out


def _zoom_crop(img: np.ndarray, x: float, y: float, half: int, zoom: int) -> np.ndarray:
    """``zoom``-x nearest-neighbour crop centred on the pixel nearest (x, y), point marked."""
    cx, cy = int(round(x)), int(round(y))
    pad = np.pad(img, ((half, half + 1), (half, half + 1), (0, 0)))
    big = cv2.resize(pad[cy:cy + 2 * half + 1, cx:cx + 2 * half + 1], None, fx=zoom, fy=zoom,
                     interpolation=cv2.INTER_NEAREST)
    # Pixel centre k of the crop sits at (k + 0.5) * zoom in the enlarged crop.
    bx, by = (x - (cx - half) + 0.5) * zoom, (y - (cy - half) + 0.5) * zoom
    c = (int(round(bx * 16)), int(round(by * 16)))
    cv2.circle(big, c, 2 * 16, (255, 0, 255), -1, cv2.LINE_AA, shift=4)
    cv2.circle(big, c, zoom * 16, (255, 0, 255), 1, cv2.LINE_AA, shift=4)
    return big


def tapvid_overlay(name: str, tapvid: dict, clip: Clip, scale_mode: ScaleMode, out_png,
                   frames=(0, 20), panel_scale: float = 0.5, zoom_half: int = 7,
                   zoom: int = 8) -> Path:
    """Evidence image for the scale convention.

    One row per frame: TAP-Vid's frame resized to 256x256 (its evaluation
    resolution) with the points scaled to 256 by ``scale_mode``; our frame with
    the points scaled to our resolution by the same mode; and a 2x2 grid of
    ``zoom``-x crops of our full-resolution frame around the first four visible
    points. Panels are shown at ``panel_scale`` to keep the PNG small. Points
    occluded at that frame are not drawn.
    """
    entry, w, h = _checked(name, tapvid, clip, scale_mode)
    video = entry["video"]
    s = EVAL_SIZE
    ph = int(round(h * panel_scale))
    pw = int(round(w * panel_scale))
    rows = []
    for t in frames:
        occ = entry["occluded"][:, t]
        small = cv2.resize(np.asarray(video[t]), (s, s), interpolation=cv2.INTER_AREA)
        p_small = to_pixels(entry["points"][:, t], s, s, scale_mode)
        own = _draw_points(cv2.resize(small, (ph, ph), interpolation=cv2.INTER_NEAREST),
                           (p_small + 0.5) * (ph / s) - 0.5, occ, 4)
        px = to_pixels(entry["points"][:, t], w, h, scale_mode)
        ours = clip.frame(t)
        drawn = _draw_points(cv2.resize(ours, (pw, ph), interpolation=cv2.INTER_AREA),
                             (px + 0.5) * np.array([pw / w, ph / h]) - 0.5, occ, 4)
        visible = [i for i in range(len(px)) if not occ[i] and _in_frame(*px[i], w, h)][:4]
        cs = (2 * zoom_half + 1) * zoom
        tiles = [_zoom_crop(ours, *px[i], zoom_half, zoom) for i in visible]
        tiles += [np.zeros((cs, cs, 3), np.uint8)] * (4 - len(tiles))
        grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        grid = cv2.resize(grid, (ph, ph), interpolation=cv2.INTER_NEAREST)
        sep = np.full((ph, 4, 3), 255, np.uint8)
        row = np.hstack([own, sep, drawn, sep, grid])
        cv2.putText(row, f"{name} t={t} {scale_mode}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(row)
    img = np.vstack(rows)
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return out_png
