"""YCB-Video reader (BOP format): real RGB-D footage with true pose and mesh ground truth.

Layout (written by ``scripts/download_ycbv.py``)::

    <root>/models/obj_{obj:06d}.ply, models_info.json        millimetres
    <root>/test/{scene:06d}/scene_camera.json                cam_K, depth_scale per image
    <root>/test/{scene:06d}/scene_gt.json                    cam_R_m2c, cam_t_m2c (mm), obj_id
    <root>/test/{scene:06d}/rgb/{im:06d}.png, depth/{im:06d}.png
    <root>/test/{scene:06d}/mask_visib/{im:06d}_{k:06d}.png  k = index into scene_gt[im]

Clip id ``ycbv/{scene:06d}_{obj:06d}``, with ``@{a}-{b}`` appended when ``frame_range=(a, b)``
selects clip frames a..b-1 (0-based positions in the scene's sorted image ids). Everything is
converted to metres. ``K`` is the scene's ``cam_K`` (``source="dataset"``); a scene whose
``cam_K`` changes between images is refused. ``masks["gt"]`` is the object's ``mask_visib``.
``meta["sensor_depth"]`` lazily reads the Kinect depth in metres (raw * depth_scale / 1000,
0 = no reading -> NaN); it is a control, not a method input. Timestamps assume 30 fps replay.

Ground truth comes from rendering ``models/obj_{obj:06d}.ply`` at the annotated pose
(``T_cam_obj`` = [cam_R_m2c | cam_t_m2c / 1000]). A pixel is ``visible`` in the dense ground
truth where the render hits the object and ``mask_visib`` is set, so pixels covered by other
objects are excluded. ``Placement`` comes from the frame-0 ``mask_visib``, the mask a method
receives. Dense frames are rendered on demand, or read from
``<cache_root>/<scene>_<obj>[@a-b]/gt/{t:06d}.npz`` once ``ycbv_dense_gt_cache`` has written
them. Landmarks (``landmarks["ycbv_render"]``, strength ``exact``) are 30 mesh vertices
projected at the true pose; they are read from that cache when present and otherwise
computed at load, which renders every frame.
"""
from __future__ import annotations

import functools
import json
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from ..camera import Intrinsics, make_pose, rotation_angle_deg
from ..groundtruth.mesh_projection import dense_gt_frame, landmarks_from_mesh
from ..groundtruth.schema import DenseGT, DenseGTFrame, load_landmarks, save_landmarks
from ..mesh import Mesh
from ..render import Open3DRaycastRenderer, RenderOutput
from ..texture import Placement
from .clip import Clip
from .synthetic import PngSequence

DATA = Path(__file__).resolve().parents[2] / "data"
YCBV_ROOT = DATA / "ycbv"
YCBV_CACHE = DATA / "cache" / "ycbv"
REPLAY_FPS = 30.0
N_LANDMARKS = 30
LANDMARK_FILE = "ycbv_render.json"

# Chosen with rotation_table() over the 12 test scenes (python scripts/download_ycbv.py --meta),
# then windowed with best_window(): each clip is a window [a, b) of about 300 frames in which
# the object rotates at least 30 deg relative to the camera, measured from the window's first
# frame (max angle of R_t R_a^T), preferring the highest minimum visib_fract. The objects are
# static and the camera moves, so objects in one scene share their rotation.
YCBV_SELECTION: list[dict] = [
    {"scene": 49, "obj": 3, "name": "004_sugar_box", "role": "textured",
     "frame_range": (159, 559), "max_rot_deg": 30.7, "min_visib_fract": 1.00,
     "reason": "printed box with distinct faces, fully visible throughout. Scene 49's camera "
               "moves slowly: no 300-frame window reaches 30 deg (best 27.3), so this window "
               "is 400 frames, the shortest that does"},
    {"scene": 53, "obj": 13, "name": "024_bowl", "role": "symmetric, low texture",
     "frame_range": (128, 428), "max_rot_deg": 34.1, "min_visib_fract": 0.99,
     "reason": "plain red bowl with a continuous rotational symmetry (models_info); the "
               "contrast case for feature tracking and pose. The window avoids the frames "
               "where it is partly hidden (scene minimum visib_fract 0.61)"},
    {"scene": 53, "obj": 4, "name": "005_tomato_soup_can", "role": "textured, symmetric shape",
     "frame_range": (128, 428), "max_rot_deg": 34.1, "min_visib_fract": 0.99,
     "reason": "optional third pair at no extra download (same scene and window as the bowl): "
               "a rotationally symmetric shape carrying an asymmetric printed label"},
]


def ycbv_mesh(root: Path, obj_id: int) -> Mesh:
    """``models/obj_{obj_id:06d}.ply`` in metres (same Mesh object on repeat calls)."""
    return _read_mesh(str(Path(root) / "models" / f"obj_{obj_id:06d}.ply"))


@functools.lru_cache(maxsize=8)
def _read_mesh(path: str) -> Mesh:
    if not Path(path).exists():
        raise FileNotFoundError(f"missing {path}; run: python scripts/download_ycbv.py --base")
    m = o3d.io.read_triangle_mesh(path)
    if len(m.triangles) == 0:
        raise ValueError(f"{path}: no triangles")
    return Mesh(np.asarray(m.vertices) / 1000.0, np.asarray(m.triangles))


def _model_info(root: Path, obj_id: int) -> dict:
    info_path = Path(root) / "models" / "models_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    return info.get(str(obj_id), {})


def model_diameter_m(root: Path, obj_id: int, mesh: Mesh) -> float:
    """``models_info.json`` diameter in metres; the vertex-set diameter if it is not listed."""
    diameter = _model_info(root, obj_id).get("diameter")
    if diameter is not None:
        return float(diameter) / 1000.0
    V = mesh.vertices
    return float(max(np.linalg.norm(V - v, axis=1).max() for v in V))


class BopDepthSequence(Sequence):
    """Lazy BOP depth PNGs (uint16) in metres: raw * depth_scale / 1000; 0 -> NaN."""

    def __init__(self, paths: list[Path], depth_scales: list[float]):
        self.paths, self.depth_scales = [Path(p) for p in paths], list(depth_scales)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, t):
        if isinstance(t, slice):
            return [self[i] for i in range(*t.indices(len(self)))]
        raw = cv2.imread(str(self.paths[t]), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(f"cannot read {self.paths[t]}")
        d = raw.astype(np.float32) * np.float32(self.depth_scales[t] / 1000.0)
        d[raw == 0] = np.nan
        return d


class YcbvDenseGT(DenseGT):
    """Dense ground truth rendered from the mesh at the annotated poses, cached as npz.

    ``frame(t)`` reads ``root/gt/{t:06d}.npz`` when the cache is complete (``root/cache.json``
    exists) and renders the frame otherwise.
    """

    def __init__(self, root: Path, placement: Placement, diameter: float, mesh: Mesh,
                 poses: list[np.ndarray], K: Intrinsics, masks: Sequence):
        super().__init__(root, placement, diameter, n_frames=len(poses))
        self.mesh, self.poses, self.K, self.masks = mesh, poses, K, masks
        self._renderer = Open3DRaycastRenderer()
        self._frame0: tuple[RenderOutput, np.ndarray] | None = None

    @property
    def cached(self) -> bool:
        return (self.root / "cache.json").exists()

    def frame(self, t: int) -> DenseGTFrame:
        if self.cached:
            return super().frame(t)
        return self.render(t)

    def render(self, t: int) -> DenseGTFrame:
        if self._frame0 is None:
            r0 = self._renderer.render(self.mesh, self.poses[0], self.K)
            self._frame0 = (r0, r0.hit & np.asarray(self.masks[0], bool))
        r0, m0 = self._frame0
        rt = r0 if t == 0 else self._renderer.render(self.mesh, self.poses[t], self.K)
        mask_t = rt.hit & np.asarray(self.masks[t], bool)
        return dense_gt_frame(self.mesh, self.poses[t], self.poses[0], self.K, self.placement, r0,
                              render_t=rt, mask_t=mask_t, frame0_mask=m0)


class _GTDepth(Sequence):
    """Dense ground-truth depth per frame (NaN where the object is not visible)."""

    def __init__(self, dense: YcbvDenseGT):
        self.dense = dense

    def __len__(self) -> int:
        return self.dense.n_frames

    def __getitem__(self, t):
        return self.dense.frame(t).depth


def _scene_json(sdir: Path, name: str) -> dict:
    path = sdir / name
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run: python scripts/download_ycbv.py --meta")
    return json.loads(path.read_text())


def load_ycbv_scene(root, scene_id: int, obj_id: int, frame_range: tuple[int, int] | None = None,
                    cache_root: Path = YCBV_CACHE) -> Clip:
    root = Path(root)
    sdir = root / "test" / f"{scene_id:06d}"
    cams = _scene_json(sdir, "scene_camera.json")
    gts = _scene_json(sdir, "scene_gt.json")
    im_ids = sorted(int(k) for k in gts)
    if frame_range is not None:
        a, b = frame_range
        if not 0 <= a < b <= len(im_ids):
            raise ValueError(f"frame_range {frame_range} outside scene {scene_id}'s "
                             f"{len(im_ids)} frames")
        im_ids = im_ids[a:b]

    Ks = {tuple(cams[str(im)]["cam_K"]) for im in im_ids}
    if len(Ks) != 1:
        raise ValueError(f"ycbv scene {scene_id}: cam_K varies within the clip ({len(Ks)} "
                         f"distinct values); per-frame intrinsics are not supported")

    poses, mask_paths = [], []
    for im in im_ids:
        ks = [k for k, a in enumerate(gts[str(im)]) if a["obj_id"] == obj_id]
        if len(ks) != 1:
            raise ValueError(f"ycbv scene {scene_id} image {im}: object {obj_id} annotated "
                             f"{len(ks)} times; expected exactly once")
        ann = gts[str(im)][ks[0]]
        poses.append(make_pose(np.reshape(ann["cam_R_m2c"], (3, 3)),
                               np.asarray(ann["cam_t_m2c"], float) / 1000.0))
        mask_paths.append(sdir / "mask_visib" / f"{im:06d}_{ks[0]:06d}.png")

    rgb_paths = [sdir / "rgb" / f"{im:06d}.png" for im in im_ids]
    if not rgb_paths[0].exists():
        raise FileNotFoundError(f"missing {rgb_paths[0]}; run: "
                                f"python scripts/download_ycbv.py --scenes {scene_id}:{obj_id}")
    frames = PngSequence(rgb_paths, "rgb")
    masks = PngSequence(mask_paths, "mask")
    h, w = frames[0].shape[:2]
    fx, _, cx, _, fy, cy, _, _, _ = next(iter(Ks))
    K = Intrinsics(fx, fy, cx, cy, w, h, source="dataset",
                   note=f"ycbv scene {scene_id} scene_camera.json cam_K")

    name = f"{scene_id:06d}_{obj_id:06d}" + (f"@{frame_range[0]}-{frame_range[1]}"
                                             if frame_range is not None else "")
    clip_id = f"ycbv/{name}"
    mesh = ycbv_mesh(root, obj_id)
    dense = YcbvDenseGT(Path(cache_root) / name, Placement.from_mask(masks[0]),
                        model_diameter_m(root, obj_id, mesh), mesh, poses, K, masks)
    n = len(im_ids)
    identity = {"frame_count": n, "resolution": [w, h],
                "source_frames": f"ycbv test/{scene_id:06d} images {im_ids[0]}..{im_ids[-1]}"}
    clip = Clip(
        id=clip_id, frames=frames, timestamps=np.arange(n) / REPLAY_FPS, K=K,
        masks={"gt": masks}, dense_gt=dense,
        meta={"scene_type": "indoor", "dataset": "ycbv", "scene": scene_id, "obj": obj_id,
              "image_ids": im_ids, "frame_range": frame_range, "resolution": [w, h],
              "replay_fps": REPLAY_FPS,
              "replay_fps_note": "assumed 30 fps replay, not a verified capture rate",
              "sensor_depth": BopDepthSequence(
                  [sdir / "depth" / f"{im:06d}.png" for im in im_ids],
                  [cams[str(im)]["depth_scale"] for im in im_ids]),
              "sensor_depth_units": "m", "mask_source": "gt", "landmark_source": "ycbv_render"},
    )
    symmetries = _model_info(root, obj_id).get("symmetries_continuous", [])
    if symmetries:
        clip.meta["symmetry_axis_obj"] = list(symmetries[0]["axis"])
    clip.landmarks["ycbv_render"] = _landmarks(clip, identity)
    return clip


def _landmarks(clip: Clip, identity: dict):
    dense: YcbvDenseGT = clip.dense_gt
    path = dense.root / LANDMARK_FILE
    if dense.cached and path.exists():
        ls = load_landmarks(path)
        if ls.clip_identity != identity:
            raise ValueError(f"{path}: cached for {ls.clip_identity}, but {clip.id} is {identity}")
        return ls
    ls = landmarks_from_mesh(dense.mesh, dense.poses, dense.K, _GTDepth(dense), n=N_LANDMARKS,
                             seed=0, source="ycbv_render", strength="exact",
                             clip_id=clip.id, clip_identity=identity)
    ls.annotator = "wrap3d.data.ycbv (mesh_projection.landmarks_from_mesh)"
    ls.target = {"object": f"ycbv obj_{clip.meta['obj']:06d}", "mask_source": "gt"}
    return ls


def ycbv_dense_gt_cache(clip: Clip) -> Path:
    """Write every dense frame and the landmarks under ``clip.dense_gt.root``; return it.

    ``gt/{t:06d}.npz`` uses the ``DenseGT`` layout (float32 maps); ``cache.json`` is written
    last and marks the cache complete.
    """
    dense: YcbvDenseGT = clip.dense_gt
    out = dense.root
    (out / "gt").mkdir(parents=True, exist_ok=True)
    (out / "cache.json").unlink(missing_ok=True)
    for t in range(dense.n_frames):
        g = dense.render(t)
        np.savez_compressed(out / "gt" / f"{t:06d}.npz", uv_ref=g.uv_ref.astype(np.float32),
                            obj_xyz=g.obj_xyz.astype(np.float32),
                            depth=g.depth.astype(np.float32), T_cam_obj=g.T_cam_obj,
                            visible=g.visible)
    ls = clip.landmarks["ycbv_render"]
    saved = save_landmarks(ls, root=out)
    saved.replace(out / LANDMARK_FILE)
    saved.parent.rmdir()
    p = dense.placement
    (out / "cache.json").write_text(json.dumps({
        "clip_id": clip.id, "n_frames": dense.n_frames, "image_ids": clip.meta["image_ids"],
        "placement": {"anchor": list(p.anchor), "tile_px": p.tile_px, "repeats": p.repeats},
        "diameter_m": dense.diameter, "landmarks": LANDMARK_FILE}, indent=1))
    return out


def rotation_table(root, scenes: list[int]) -> list[dict]:
    """Per (scene, obj): frame count, mean visible fraction and rotation relative to the camera.

    ``max_rot_deg`` is the largest angle of ``R_t R_0^T`` over the scene (rotation away from
    the first frame); ``path_deg`` sums the frame-to-frame angles.
    """
    rows = []
    for s in scenes:
        sdir = Path(root) / "test" / f"{s:06d}"
        gts = _scene_json(sdir, "scene_gt.json")
        info_path = sdir / "scene_gt_info.json"
        info = json.loads(info_path.read_text()) if info_path.exists() else {}
        per_obj: dict[int, list] = {}
        for im in sorted(gts, key=int):
            for k, a in enumerate(gts[im]):
                vf = info.get(im, [{}] * (k + 1))[k].get("visib_fract")
                per_obj.setdefault(a["obj_id"], []).append((np.reshape(a["cam_R_m2c"], (3, 3)), vf))
        for obj, entries in sorted(per_obj.items()):
            Rs = [R for R, _ in entries]
            vis = [v for _, v in entries if v is not None]
            rows.append({
                "scene": s, "obj": obj, "n_frames": len(Rs),
                "mean_visib_fract": float(np.mean(vis)) if vis else float("nan"),
                "max_rot_deg": max(rotation_angle_deg(R @ Rs[0].T) for R in Rs),
                "path_deg": sum(rotation_angle_deg(b @ a.T) for a, b in zip(Rs, Rs[1:])),
            })
    return rows


def _object_track(root, scene: int, obj: int) -> tuple[np.ndarray, np.ndarray]:
    """``(R (N,3,3), visib_fract (N,))`` of ``obj`` over the scene's images in order.

    visib_fract is NaN where ``scene_gt_info.json`` is missing.
    """
    sdir = Path(root) / "test" / f"{scene:06d}"
    gts = _scene_json(sdir, "scene_gt.json")
    info_path = sdir / "scene_gt_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    Rs, vis = [], []
    for im in sorted(gts, key=int):
        ks = [k for k, a in enumerate(gts[im]) if a["obj_id"] == obj]
        if len(ks) != 1:
            raise ValueError(f"ycbv scene {scene} image {im}: object {obj} annotated {len(ks)} times")
        Rs.append(np.reshape(gts[im][ks[0]]["cam_R_m2c"], (3, 3)))
        vis.append(info.get(im, [{}] * (ks[0] + 1))[ks[0]].get("visib_fract", np.nan))
    return np.asarray(Rs, float), np.asarray(vis, float)


def best_window(root, scene: int, obj: int, length: int = 300,
                min_rot_deg: float = 30.0) -> dict:
    """The ``length``-frame window [a, a + length) to use as a clip.

    A window qualifies if the object rotates at least ``min_rot_deg`` relative to the camera
    within it, measured from its first frame: max over t of the angle of ``R_t R_a^T``. Among
    qualifying windows the one with the highest minimum visib_fract wins (compared to 0.01),
    then the one with the most rotation, then the earliest. Raises ``ValueError`` if none
    qualifies.
    """
    Rs, vis = _object_track(root, scene, obj)
    n = len(Rs)
    if n < length:
        raise ValueError(f"ycbv scene {scene} has {n} frames, fewer than {length}")
    best, best_key, best_rot = None, None, 0.0
    for a in range(n - length + 1):
        tr = np.einsum("tij,ij->t", Rs[a:a + length], Rs[a])     # trace(R_t R_a^T)
        rot = float(np.degrees(np.arccos(np.clip((tr.min() - 1) / 2, -1.0, 1.0))))  # largest angle
        best_rot = max(best_rot, rot)
        if rot < min_rot_deg:
            continue
        v = float(np.nanmin(vis[a:a + length])) if np.isfinite(vis[a:a + length]).any() else 0.0
        key = (round(v, 2), rot, -a)
        if best_key is None or key > best_key:
            best_key, best = key, {"frame_range": (a, a + length), "max_rot_deg": rot,
                                   "min_visib_fract": v}
    if best is None:
        raise ValueError(f"ycbv scene {scene} obj {obj}: no {length}-frame window rotates "
                         f"{min_rot_deg:g} deg (best {best_rot:.1f})")
    return best
