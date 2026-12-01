"""Landmark schema (spec 6.5) and dense ground-truth storage.

JSON serialization: each landmark's ``track`` is a list aligned to the top-level
``frames`` list; entries are ``[x, y, state]`` or ``null`` where the landmark has
no entry for that frame. In memory, ``Landmark.track`` is keyed by frame index.

Dense GT on disk (written by the synthetic generator): ``<root>/gt/{t:06d}.npz``
with keys ``uv_ref`` (H,W,2), ``obj_xyz`` (H,W,3), ``depth`` (H,W),
``T_cam_obj`` (4,4), ``visible`` (H,W) bool.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..texture import Placement

ANNOTATIONS_DIR = Path(__file__).parents[2] / "annotations"

STATES = ("visible", "occluded", "out_of_frame")
SOURCES = (
    "tapvid", "tmt_corners", "pot_corners", "synthetic", "ycbv_render",
    "kubric", "cotracker3_pseudo", "human",
)
STRENGTHS = ("exact", "human", "human_flow_assisted", "pseudo")


@dataclass
class Landmark:
    id: int
    first_frame: int
    track: dict[int, tuple[float, float, str]]

    def __post_init__(self):
        for t, (_, _, state) in self.track.items():
            if state not in STATES:
                raise ValueError(f"invalid landmark state {state!r} at frame {t}; expected one of {STATES}")


@dataclass
class LandmarkSet:
    clip_id: str
    clip_identity: dict
    source: str
    strength: str
    annotator: str
    target: dict
    frames: list[int]
    landmarks: list[Landmark]
    notes: str = ""
    pseudo_label_error_px: dict | None = None
    # Spans removed from the tracks after review (``cotracker.exclude_spans``), or None.
    exclusions: dict | None = None

    def __post_init__(self):
        if self.source not in SOURCES:
            raise ValueError(f"invalid source {self.source!r}; expected one of {SOURCES}")
        if self.strength not in STRENGTHS:
            raise ValueError(f"invalid strength {self.strength!r}; expected one of {STRENGTHS}")


def save_landmarks(ls: LandmarkSet, root: Path = ANNOTATIONS_DIR) -> Path:
    path = Path(root) / ls.clip_id.replace("/", "__") / f"{ls.source}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "clip_id": ls.clip_id,
        "clip_identity": ls.clip_identity,
        "source": ls.source,
        "strength": ls.strength,
        "annotator": ls.annotator,
        "target": ls.target,
        "frames": list(ls.frames),
        "landmarks": [
            {
                "id": lm.id,
                "first_frame": lm.first_frame,
                "track": [
                    None if t not in lm.track
                    else [lm.track[t][0], lm.track[t][1], lm.track[t][2]]
                    for t in ls.frames
                ],
            }
            for lm in ls.landmarks
        ],
        "notes": ls.notes,
        "pseudo_label_error_px": ls.pseudo_label_error_px,
    }
    if ls.exclusions is not None:
        doc["exclusions"] = ls.exclusions
    path.write_text(json.dumps(doc, indent=2))
    return path


def load_landmarks(path: Path) -> LandmarkSet:
    doc = json.loads(Path(path).read_text())
    frames = list(doc["frames"])
    landmarks = []
    for lm in doc["landmarks"]:
        track = {
            t: (e[0], e[1], e[2]) for t, e in zip(frames, lm["track"]) if e is not None
        }
        landmarks.append(Landmark(lm["id"], lm["first_frame"], track))
    return LandmarkSet(
        clip_id=doc["clip_id"],
        clip_identity=doc["clip_identity"],
        source=doc["source"],
        strength=doc["strength"],
        annotator=doc["annotator"],
        target=doc["target"],
        frames=frames,
        landmarks=landmarks,
        notes=doc.get("notes", ""),
        pseudo_label_error_px=doc.get("pseudo_label_error_px"),
        exclusions=doc.get("exclusions"),
    )


@dataclass
class DenseGTFrame:
    uv_ref: np.ndarray      # (H, W, 2)
    obj_xyz: np.ndarray     # (H, W, 3)
    depth: np.ndarray       # (H, W)
    T_cam_obj: np.ndarray   # (4, 4)
    visible: np.ndarray     # (H, W) bool


class DenseGT:
    """Lazy per-frame dense ground truth stored as ``root/gt/{t:06d}.npz``.

    ``n_frames`` defaults to the number of ``gt/*.npz`` files under ``root``.
    """

    def __init__(self, root: Path, placement: Placement, diameter: float,
                 n_frames: int | None = None):
        self.root = Path(root)
        self.placement = placement
        self.diameter = diameter
        self.n_frames = (
            n_frames if n_frames is not None else len(list((self.root / "gt").glob("*.npz")))
        )

    def frame(self, t: int) -> DenseGTFrame:
        with np.load(self.root / "gt" / f"{t:06d}.npz") as z:
            return DenseGTFrame(
                uv_ref=z["uv_ref"], obj_xyz=z["obj_xyz"], depth=z["depth"],
                T_cam_obj=z["T_cam_obj"], visible=z["visible"].astype(bool),
            )
