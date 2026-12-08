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
- ``silhouette/{t:06d}.png`` and ``occluder_mask/{t:06d}.png`` in card scenes:
  the object without the card, and the card, respectively, at 1x.
- ``gt/{t:06d}.npz``: ``uv_ref, obj_xyz, depth, T_cam_obj, visible`` (see
  ``DenseGT``); maps rendered at 1x; float32 (pose float64). ``uv_mesh`` (spec
  6.4) is not stored: render ``object_mesh(shape)`` at ``T_cam_obj`` to get it.
  For deforming scenes, each NPZ also stores the current object-frame
  ``vertices`` in the vertex order of ``object_mesh(shape)``.
- ``landmarks.json``: synthetic landmarks (schema JSON).
- ``K.json``, ``scene.json`` (config, placement, diameter, world poses, lights).

The object, background plane (fixed in the world at z = 1.2 m) and optional
foreground card are rendered separately and depth-composited.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from ..camera import transform
from ..data.clip import frames_sha256
from ..data.synthetic import PngSequence
from ..groundtruth.mesh_projection import dense_gt_frame, landmarks_from_mesh, vertex_normals
from ..groundtruth.schema import save_landmarks
from ..mesh import Mesh, make_asymmetric, make_cylinder, make_plane, make_sheet
from ..render import Open3DRaycastRenderer, RenderOutput
from ..texture import Placement, lookup
from .config import SceneConfig, intrinsics
from .materials import load_replacement, make_background_material, make_material
from .trajectories import (BACKGROUND_DISTANCE, DEFORMING_TRAJECTORIES, OCCLUDER_HULL_CLEARANCE,
                           OCCLUDER_SIZE, background_poses, deform_vertices, light_dirs,
                           occluder_pose, trajectory_poses, world_poses)

ASYMMETRIC_SCALE = 1.4  # the native asymmetric shape covers only ~6% of the frame at 0.6 m
# metres of surface per unit of each primitive's uv_mesh
MESH_TILE_M = {"plane": 0.3, "sheet": 0.3, "cylinder": 0.25,
               "asymmetric": 0.1 * ASYMMETRIC_SCALE}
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
    if shape == "sheet":
        return make_sheet()
    raise ValueError(f"unknown shape {shape!r}")


def background_mesh() -> Mesh:
    return make_plane(BACKGROUND_SIZE_M, BACKGROUND_SIZE_M, 4)


def object_diameter(mesh: Mesh) -> float:
    """Bounding-box diagonal in metres."""
    return float(np.linalg.norm(np.ptp(mesh.vertices, axis=0)))


def _with_vertex_normals(mesh: Mesh) -> Mesh:
    return Mesh(mesh.vertices, mesh.faces, {**mesh.attributes, "vnormal": vertex_normals(mesh)})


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
    with_occluder = cfg.trajectory == "occlude_return"
    deforming = cfg.trajectory in DEFORMING_TRAJECTORIES
    folders = ("rgb", "replacement", "mask", "gt")
    if with_occluder:
        folders += ("silhouette", "occluder_mask")
    for sub in folders:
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
    frame_vertices = ([deform_vertices(cfg, mesh.vertices, t) for t in range(cfg.n_frames)]
                      if deforming else None)

    obj_tex = make_material(cfg.material, cfg.seed)
    bg_tex = make_background_material(cfg.seed)
    rep_tex = load_replacement(cfg.replacement)
    s_obj = MESH_TILE_M[cfg.shape] / MATERIAL_TILE_M
    s_rep = MESH_TILE_M[cfg.shape] / (diameter / 4)
    s_bg = BACKGROUND_SIZE_M / BACKGROUND_TILE_M
    if with_occluder:
        card = make_plane(*OCCLUDER_SIZE, n=1)
        card_tex = make_material("textured", cfg.seed + 2000)
        card_poses = [occluder_pose(cfg, t) for t in range(cfg.n_frames)]
        clearance = min(transform(T, mesh.vertices)[:, 2].min()
                        - transform(Tc, card.vertices)[:, 2].max()
                        for T, Tc in zip(poses, card_poses))
        assert clearance >= OCCLUDER_HULL_CLEARANCE, f"card to object hull clearance is {clearance:g} m"

    renderer = Open3DRaycastRenderer()
    masks, rgb_paths = [], []
    attrs = ["uv_mesh", "vnormal"]
    materials = (("rgb", obj_tex, s_obj), ("replacement", rep_tex, s_rep))
    moving_background = cfg.trajectory == "cam_rot_center"
    for t in range(cfg.n_frames):
        T, Tb = poses[t], bg_poses[t]
        light_cam = T_world_cam[t][:3, :3].T @ lights[t]
        current = mesh if not deforming else _with_vertex_normals(mesh.with_vertices(frame_vertices[t]))
        # ground truth at 1x
        if t == 0 or moving_background:
            rb = renderer.render(bg, Tb, K)
        if t == 0 or not with_occluder:
            gt_attrs = ["uv_ref"] if deforming and t > 0 else None
            ro = renderer.render(current, T, K, attributes=gt_attrs)
            silhouette = _composite_mask(ro, rb)
        if with_occluder:
            Tc = card_poses[t]
            card_mask = renderer.render(card, Tc, K).hit
            mask = silhouette & ~card_mask
            _write_png(root / "silhouette" / f"{t:06d}.png", silhouette.astype(np.uint8) * 255)
            _write_png(root / "occluder_mask" / f"{t:06d}.png", card_mask.astype(np.uint8) * 255)
        else:
            mask = silhouette
        if t == 0:
            frame0, mask0 = ro, mask
            placement = Placement.from_mask(mask)
            if deforming:
                uv_ref = placement.uv_from_points(K, transform(T, current.vertices))
                mesh = Mesh(mesh.vertices, mesh.faces, {**mesh.attributes, "uv_ref": uv_ref})
                current = mesh
                ro = renderer.render(current, T, K, attributes=["uv_ref"])
        gt = dense_gt_frame(current, T, poses[0], K, placement, frame0,
                            render_t=ro, mask_t=mask, frame0_mask=mask0)
        geometry = {"vertices": current.vertices} if deforming else {}
        np.savez_compressed(root / "gt" / f"{t:06d}.npz", uv_ref=gt.uv_ref, obj_xyz=gt.obj_xyz,
                            depth=gt.depth, T_cam_obj=gt.T_cam_obj, visible=gt.visible, **geometry)
        masks.append(mask)
        _write_png(root / "mask" / f"{t:06d}.png", mask.astype(np.uint8) * 255)

        # supersampled RGB
        if t == 0 or moving_background:
            rb2 = renderer.render(bg, Tb, K_ss, attributes=["uv_mesh"])
            bg_albedo = lookup(bg_tex, rb2.attrs["uv_mesh"] * s_bg)
        if t == 0 or moving_background or cfg.trajectory == "lighting":
            bg_rgb = _shade(bg_albedo, rb2, Tb, light_cam, False)
            bg_rgb[~rb2.hit] = 0.0
        if t == 0 or not with_occluder:
            ro2 = renderer.render(current, T, K_ss, attributes=attrs)
            m2 = _composite_mask(ro2, rb2)
            images = {kind: np.where(m2[..., None], _shade(
                lookup(tex, ro2.attrs["uv_mesh"] * s), ro2, T, light_cam, True), bg_rgb)
                for kind, tex, s in materials}
        if with_occluder:
            rc = renderer.render(card, Tc, K_ss, attributes=["uv_mesh"])
            card_rgb = _shade(lookup(card_tex, rc.attrs["uv_mesh"]), rc, Tc, light_cam, False)
        for kind, img in images.items():
            if with_occluder:
                img = np.where(rc.hit[..., None], card_rgb, img)
            img = cv2.resize(np.nan_to_num(img).astype(np.float32), (W, H),
                             interpolation=cv2.INTER_AREA)
            if kind == "rgb" and cfg.noise_sigma > 0:
                rng = np.random.default_rng([cfg.seed, 202, t])
                img = img + rng.normal(0.0, cfg.noise_sigma, img.shape).astype(np.float32)
            img8 = np.clip(np.rint(img * 255), 0, 255).astype(np.uint8)
            png = root / kind / f"{t:06d}.png"
            _write_png(png, img8)
            if kind == "rgb":
                rgb_paths.append(png)

    clip_id = f"synthetic/{cfg.name}"
    identity = {"frames_sha256": frames_sha256(PngSequence(rgb_paths)), "frame_count": cfg.n_frames,
                "resolution": [W, H]}
    ls = landmarks_from_mesh(mesh, poses, K, masks, n=30, seed=cfg.seed,
                             clip_id=clip_id, clip_identity=identity, frame_vertices=frame_vertices,
                             occluder=(card, card_poses) if with_occluder else None)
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
    if with_occluder:
        scene["occluder"] = {"size_m": list(OCCLUDER_SIZE), "object_motion": "static",
                             "min_hull_clearance_m": float(clearance),
                             "T_cam_card": [T.tolist() for T in card_poses]}
    (root / "scene.json").write_text(json.dumps(scene, indent=1))
    return root
