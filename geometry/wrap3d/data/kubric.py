"""Loader for Kubric MOVi-E scenes converted by ``scripts/convert_kubric.py``.

Reads ``<scene_dir>/{rgb/*.png, mask.npz, depth.npz, K.json, poses.json, scene.json}`` and never
imports tensorflow (the converter runs in a separate throwaway environment).

Clip id ``kubric/<scene_id>``; ``masks["gt"]`` is the chosen instance's segmentation; ``K`` comes
from Kubric's camera metadata (``source="dataset"``). Kubric ships no mesh, so dense ground truth
is built from depth and the known poses, with the same rule as ``dense_gt_frame``:

* a pixel is ``visible`` at frame t where the instance mask is set and depth is finite;
* its camera-frame point ``P_t`` (from depth) goes to the object frame, ``obj_xyz = T_t^-1 P_t``,
  and to the frame-0 camera, ``P_0 = T_0 obj_xyz``;
* ``uv_ref = placement.uv_from_points(K, P_0)`` only if ``P_0`` passes the 1% depth test against
  the frame-0 depth restricted to the frame-0 mask (so points that were hidden or outside the
  frame in frame 0 get NaN), NaN elsewhere. ``Placement`` is ``Placement.from_mask`` of frame 0.

``obj_xyz`` is in Kubric's object frame (the instance's world pose), metres. ``diameter`` is the
diagonal of the instance's 3D bounding box. Landmarks (``landmarks["kubric"]``, strength
``exact``) are 30 surface points taken from the frame-0 depth by farthest-point sampling in the
object frame, at least 3 px inside the frame-0 mask; each frame's entry is the projection at
the true pose, ``visible`` if it passes the 1% depth test against the whole scene's depth there
(an occluder or the object's own far side fails it), ``out_of_frame`` if it leaves the image.
Accuracy is bounded by Kubric's 16-bit depth quantization (well under 1 mm at these ranges).
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from ..camera import Intrinsics, invert_pose, transform, unproject
from ..groundtruth.mesh_projection import EDGE_MARGIN_PX, _farthest_points, depth_test
from ..groundtruth.schema import DenseGT, DenseGTFrame, Landmark, LandmarkSet
from ..texture import Placement
from .clip import Clip
from .synthetic import PngSequence

DATA = Path(__file__).resolve().parents[2] / "data"
KUBRIC_ROOT = DATA / "kubric"
N_LANDMARKS = 30

# Chosen by `python scripts/convert_kubric.py --n 10` (validation split, first scenes that qualify).
KUBRIC_SCENES: list[str] = [
    "movi_e_2343",
    "movi_e_2786",
    "movi_e_2840",
    "movi_e_4778",
    "movi_e_4970",
    "movi_e_5397",
    "movi_e_5980",
    "movi_e_7097",
    "movi_e_7550",
    "movi_e_9862",
]


class _Stack(Sequence):
    """Per-frame views of a (T, H, W) array held in memory."""

    def __init__(self, arr: np.ndarray):
        self.arr = arr

    def __len__(self) -> int:
        return len(self.arr)

    def __getitem__(self, t):
        return self.arr[t]


class KubricDenseGT(DenseGT):
    """Dense ground truth from depth and the true poses (see the module docstring)."""

    def __init__(self, root: Path, placement: Placement, diameter: float, K: Intrinsics,
                 depth: np.ndarray, masks: np.ndarray, poses: np.ndarray):
        super().__init__(root, placement, diameter, n_frames=len(poses))
        self.K, self.depth, self.masks, self.poses = K, depth, masks, poses
        self._depth0 = np.where(masks[0] & np.isfinite(depth[0]), depth[0], np.nan)

    def frame(self, t: int) -> DenseGTFrame:
        T_t, T_0 = self.poses[t], self.poses[0]
        vis = self.masks[t] & np.isfinite(self.depth[t]) & (self.depth[t] > 0)
        v, u = np.nonzero(vis)
        P_t = unproject(self.K, np.stack([u, v], axis=1), self.depth[t][vis])
        X = transform(invert_pose(T_t), P_t)
        P0 = transform(T_0, X)
        _, _, ok = depth_test(self.K, P0, self._depth0)
        uv = np.full((len(P0), 2), np.nan)
        uv[ok] = self.placement.uv_from_points(self.K, P0[ok])

        shape = vis.shape
        uv_ref = np.full(shape + (2,), np.nan, np.float32)
        obj_xyz = np.full(shape + (3,), np.nan, np.float32)
        depth = np.full(shape, np.nan, np.float32)
        uv_ref[vis], obj_xyz[vis], depth[vis] = uv, X, self.depth[t][vis]
        return DenseGTFrame(uv_ref=uv_ref, obj_xyz=obj_xyz, depth=depth,
                            T_cam_obj=np.asarray(T_t, float), visible=vis)


def _landmarks(clip_id: str, identity: dict, dense: KubricDenseGT, n: int = N_LANDMARKS,
               seed: int = 0) -> LandmarkSet:
    g0 = dense.frame(0)
    k = 2 * EDGE_MARGIN_PX + 1
    inner = cv2.erode(g0.visible.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    cand = inner & np.isfinite(g0.uv_ref).all(axis=-1)
    if not cand.any():
        raise ValueError(f"{clip_id}: no object pixel is well inside the frame-0 mask")
    X = g0.obj_xyz[cand].astype(float)
    pick = X[_farthest_points(X, n, np.random.default_rng(seed))]

    tracks: list[dict[int, tuple[float, float, str]]] = [{} for _ in pick]
    for t in range(dense.n_frames):
        P = transform(dense.poses[t], pick)
        uv, in_frame, vis = depth_test(dense.K, P, dense.depth[t])
        for i in range(len(pick)):
            state = "visible" if vis[i] else ("occluded" if in_frame[i] else "out_of_frame")
            tracks[i][t] = (float(uv[i, 0]), float(uv[i, 1]), state)
    return LandmarkSet(
        clip_id=clip_id, clip_identity=identity, source="kubric", strength="exact",
        annotator="wrap3d.data.kubric",
        target={"object": f"kubric instance {identity.get('instance')}", "mask_source": "gt"},
        frames=list(range(dense.n_frames)),
        landmarks=[Landmark(i, 0, tr) for i, tr in enumerate(tracks)],
        notes=(f"{len(pick)} frame-0 surface points (farthest-point sampling in the object frame, "
               f">= {EDGE_MARGIN_PX} px inside the mask), carried by the true object pose; visible "
               "= 1% depth test against the scene depth"),
    )


def load_kubric(scene_dir) -> Clip:
    root = Path(scene_dir)
    if not (root / "scene.json").exists():
        raise FileNotFoundError(f"missing {root / 'scene.json'}; convert the scene first with "
                                f"geometry/data/.kubric_env/bin/python scripts/convert_kubric.py")
    scene = json.loads((root / "scene.json").read_text())
    n = scene["n_frames"]
    K = Intrinsics.from_json(root / "K.json")
    poses = np.asarray(json.loads((root / "poses.json").read_text())["T_cam_obj"], float)
    with np.load(root / "mask.npz") as z:
        masks = z["mask"].astype(bool)
    with np.load(root / "depth.npz") as z:
        depth = z["depth"].astype(np.float32)
    if not (len(poses) == len(masks) == len(depth) == n):
        raise ValueError(f"{root}: scene.json has {n} frames but poses/mask/depth have "
                         f"{len(poses)}/{len(masks)}/{len(depth)}")
    depth = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)

    clip_id = f"kubric/{scene['id']}"
    frames = PngSequence([root / "rgb" / f"{t:06d}.png" for t in range(n)], "rgb")
    dense = KubricDenseGT(root, Placement.from_mask(masks[0]), scene["diameter"], K, depth,
                          masks, poses)
    h, w = depth.shape[1:]
    identity = {"frame_count": n, "resolution": [w, h], "source_frames": scene.get("source", ""),
                "instance": scene.get("instance")}
    return Clip(
        id=clip_id, frames=frames, timestamps=np.arange(n) / scene["fps"], K=K,
        masks={"gt": _Stack(masks)},
        landmarks={"kubric": _landmarks(clip_id, identity, dense)},
        dense_gt=dense,
        meta={"scene_type": "indoor", "dataset": "kubric", "scene": scene["id"],
              "video_name": scene.get("video_name"), "fps": scene["fps"],
              "resolution": [w, h], "mask_source": "gt", "landmark_source": "kubric"},
    )
