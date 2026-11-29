"""Render a synthetic scene to disk (spec 6.4).

Layout of ``<out_dir>/<cfg.name>/``:

- ``rgb/{t:06d}.png``: original material, Lambert + ambient shading
  ``albedo * (0.3 + 0.7 max(0, n.l))`` with smooth (interpolated vertex)
  normals and the light direction both in the camera frame (the light is fixed
  in the world, see ``trajectories``). No shadows. Rendered at
  ``supersample``x, downsampled with INTER_AREA, plus seeded Gaussian noise.
- ``replacement/{t:06d}.png``: the same render with the replacement texture on
  the object through ``uv_mesh`` (one tile = object diameter / 4), no noise.
  Visual reference only.
- ``mask/{t:06d}.png``: object-visible pixels (255), at 1x.
- ``gt/{t:06d}.npz``: ``uv_ref, obj_xyz, depth, T_cam_obj, visible`` (see
  ``DenseGT``); maps rendered at 1x; float32 (pose float64). ``uv_mesh`` (spec
  6.4) is not stored: render ``object_mesh(shape)`` at ``T_cam_obj`` to get it.
- ``landmarks.json``: synthetic landmarks (schema JSON).
- ``K.json``, ``scene.json`` (config, placement, diameter, world poses, lights).

The object and the background plane (fixed in the world at z = 1.2 m) are
rendered separately and z-composited.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from ..data.clip import frames_sha256
from ..groundtruth.mesh_projection import dense_gt_frame, landmarks_from_mesh
from ..groundtruth.schema import save_landmarks
from ..mesh import Mesh, make_asymmetric, make_cylinder, make_plane
from ..render import Open3DRaycastRenderer, RenderOutput
from ..texture import Placement, lookup
from .config import SceneConfig, intrinsics
from .materials import load_replacement, make_background_material, make_material
from .trajectories import BACKGROUND_DISTANCE, background_poses, light_dirs, trajectory_poses, world_poses

ASYMMETRIC_SCALE = 1.4  # the native asymmetric shape covers only ~6% of the frame at 0.6 m
# metres of surface per unit of each primitive's uv_mesh
MESH_TILE_M = {"plane": 0.3, "cylinder": 0.25, "asymmetric": 0.1 * ASYMMETRIC_SCALE}
MATERIAL_TILE_M = 0.15
BACKGROUND_SIZE_M = 3.0
BACKGROUND_TILE_M = 0.5
AMBIENT, DIFFUSE = 0.3, 0.7


def object_mesh(shape: str) -> Mesh:
    """The object mesh of a synthetic scene, in its own object frame."""
    if shape == "plane":
        return make_plane(0.3, 0.3, 64)
    if shape == "cylinder":
        return make_cylinder(0.07, 0.25, 128, 32)
    if shape == "asymmetric":
        m = make_asymmetric(96)
        return Mesh(m.vertices * ASYMMETRIC_SCALE, m.faces, m.attributes)
    raise ValueError(f"unknown shape {shape!r}")


def background_mesh() -> Mesh:
    return make_plane(BACKGROUND_SIZE_M, BACKGROUND_SIZE_M, 4)


def object_diameter(mesh: Mesh) -> float:
    """Bounding-box diagonal in metres."""
    return float(np.linalg.norm(np.ptp(mesh.vertices, axis=0)))


def _with_vertex_normals(mesh: Mesh) -> Mesh:
    tri = mesh.vertices[mesh.faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])  # area-weighted
    vn = np.zeros_like(mesh.vertices)
    for k in range(3):
        np.add.at(vn, mesh.faces[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    return Mesh(mesh.vertices, mesh.faces, {**mesh.attributes, "vnormal": vn})


def _composite_mask(ro: RenderOutput, rb: RenderOutput) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return ro.hit & (~rb.hit | (ro.depth < rb.depth))


def _shade(albedo: np.ndarray, r: RenderOutput, T_cam_obj: np.ndarray, light_cam: np.ndarray,
           smooth: bool) -> np.ndarray:
    n = r.normal_cam
    if smooth:
        ns = r.attrs["vnormal"] @ T_cam_obj[:3, :3].T
        ns /= np.maximum(np.linalg.norm(ns, axis=-1, keepdims=True), 1e-12)
        ns *= np.sign(np.sum(ns * n, axis=-1, keepdims=True))  # face the camera
        n = ns
    lam = np.maximum(0.0, np.nan_to_num(n @ light_cam))
    return albedo * (AMBIENT + DIFFUSE * lam)[..., None]


def _write_png(path: Path, rgb: np.ndarray) -> None:
    img = rgb if rgb.ndim == 2 else cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), img):
        raise OSError(f"failed to write {path}")


def generate_scene(cfg: SceneConfig, out_dir) -> Path:
    """Render ``cfg`` into ``out_dir/cfg.name`` and return that folder."""
    root = Path(out_dir) / cfg.name
    for sub in ("rgb", "replacement", "mask", "gt"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    K = intrinsics(cfg)
    W, H = cfg.size
    K_ss = K.scale_to(W * cfg.supersample, H * cfg.supersample)
    mesh = _with_vertex_normals(object_mesh(cfg.shape))
    bg = background_mesh()
    diameter = object_diameter(mesh)

    poses = trajectory_poses(cfg)
    bg_poses = background_poses(cfg)
    T_world_obj, T_world_cam = world_poses(cfg)
    lights = light_dirs(cfg)

    obj_tex = make_material(cfg.material, cfg.seed)
    bg_tex = make_background_material(cfg.seed)
    rep_tex = load_replacement(cfg.replacement)
    s_obj = MESH_TILE_M[cfg.shape] / MATERIAL_TILE_M
    s_rep = MESH_TILE_M[cfg.shape] / (diameter / 4)
    s_bg = BACKGROUND_SIZE_M / BACKGROUND_TILE_M

    renderer = Open3DRaycastRenderer()
    frame0 = mask0 = placement = None
    depth_frames, frames = [], []
    for t in range(cfg.n_frames):
        T, Tb = poses[t], bg_poses[t]
        # ground truth at 1x
        ro = renderer.render(mesh, T, K)
        rb = renderer.render(bg, Tb, K)
        mask = _composite_mask(ro, rb)
        if t == 0:
            frame0, mask0 = ro, mask
            placement = Placement.from_mask(mask)
        gt = dense_gt_frame(mesh, T, poses[0], K, placement, frame0,
                            render_t=ro, mask_t=mask, frame0_mask=mask0)
        np.savez_compressed(root / "gt" / f"{t:06d}.npz", uv_ref=gt.uv_ref, obj_xyz=gt.obj_xyz,
                            depth=gt.depth, T_cam_obj=gt.T_cam_obj, visible=gt.visible)
        depth_frames.append(gt.depth)
        _write_png(root / "mask" / f"{t:06d}.png", mask.astype(np.uint8) * 255)

        # supersampled RGB
        ro2 = renderer.render(mesh, T, K_ss, attributes=["uv_mesh", "vnormal"])
        rb2 = renderer.render(bg, Tb, K_ss, attributes=["uv_mesh"])
        m2 = _composite_mask(ro2, rb2)
        light_cam = T_world_cam[t][:3, :3].T @ lights[t]
        bg_rgb = _shade(lookup(bg_tex, rb2.attrs["uv_mesh"] * s_bg), rb2, Tb, light_cam, False)
        bg_rgb[~rb2.hit] = 0.0
        uvm = ro2.attrs["uv_mesh"]
        for kind, tex, s in (("rgb", obj_tex, s_obj), ("replacement", rep_tex, s_rep)):
            obj_rgb = _shade(lookup(tex, uvm * s), ro2, T, light_cam, True)
            img = np.where(m2[..., None], obj_rgb, bg_rgb)
            img = cv2.resize(np.nan_to_num(img).astype(np.float32), (W, H),
                             interpolation=cv2.INTER_AREA)
            if kind == "rgb" and cfg.noise_sigma > 0:
                rng = np.random.default_rng([cfg.seed, 202, t])
                img = img + rng.normal(0.0, cfg.noise_sigma, img.shape).astype(np.float32)
            img8 = np.clip(np.rint(img * 255), 0, 255).astype(np.uint8)
            _write_png(root / kind / f"{t:06d}.png", img8)
            if kind == "rgb":
                frames.append(img8)

    clip_id = f"synthetic/{cfg.name}"
    identity = {"frames_sha256": frames_sha256(frames), "frame_count": cfg.n_frames,
                "resolution": [W, H]}
    ls = landmarks_from_mesh(mesh, poses, K, depth_frames, n=30, seed=cfg.seed,
                             clip_id=clip_id, clip_identity=identity)
    saved = save_landmarks(ls, root=root)
    saved.replace(root / "landmarks.json")
    saved.parent.rmdir()

    K.to_json(root / "K.json")
    scene = {
        "id": clip_id,
        "config": asdict(cfg),
        "placement": {"anchor": list(placement.anchor), "tile_px": placement.tile_px,
                      "repeats": placement.repeats},
        "diameter": diameter,
        "clip_identity": identity,
        "object": {"shape": cfg.shape, "asymmetric_scale": ASYMMETRIC_SCALE,
                   "material_tile_m": MATERIAL_TILE_M, "replacement_tile_m": diameter / 4},
        "background": {"size_m": BACKGROUND_SIZE_M, "z_world_m": BACKGROUND_DISTANCE,
                       "tile_m": BACKGROUND_TILE_M},
        "shading": {"model": "albedo * (0.3 + 0.7 max(0, n.l))", "light_frame": "world",
                    "normals": "smooth vertex normals"},
        "light_dirs_world": [l.tolist() for l in lights],
        "T_world_obj": [T.tolist() for T in T_world_obj],
        "T_world_cam": [T.tolist() for T in T_world_cam],
    }
    (root / "scene.json").write_text(json.dumps(scene, indent=1))
    return root
