from dataclasses import replace

import cv2
import numpy as np
import pytest

from wrap3d.camera import invert_pose, project, transform
from wrap3d.data.synthetic import load_synthetic
from wrap3d.synthetic.catalog import CATALOG
from wrap3d.synthetic.config import tiny_config
from wrap3d.synthetic.generate import generate_scene, object_mesh


def _cylinder_facing(mesh, T):
    """Cosine between each vertex's outward normal and its direction to the camera."""
    n_obj = mesh.vertices * np.array([1.0, 0.0, 1.0])
    n_obj /= np.linalg.norm(n_obj, axis=1, keepdims=True)
    n_cam = n_obj @ T[:3, :3].T
    P = transform(T, mesh.vertices)
    return np.sum(n_cam * -P, axis=1) / np.linalg.norm(P, axis=1)


def _ray_cylinder(K, T_cam_obj, px, radius):
    """Object-frame hit of the rays through pixel centres ``px`` with the analytic
    cylinder x^2 + z^2 = r^2 (first hit; the tessellated mesh is within 2e-5 m)."""
    T_obj_cam = invert_pose(T_cam_obj)
    d = np.stack([(px[:, 0] - K.cx) / K.fx, (px[:, 1] - K.cy) / K.fy, np.ones(len(px))], 1)
    d = d @ T_obj_cam[:3, :3].T
    o = T_obj_cam[:3, 3]
    a = d[:, 0] ** 2 + d[:, 2] ** 2
    b = 2 * (o[0] * d[:, 0] + o[2] * d[:, 2])
    c = o[0] ** 2 + o[2] ** 2 - radius**2
    s = (-b - np.sqrt(b**2 - 4 * a * c)) / (2 * a)
    return o + s[:, None] * d


def test_uv_ref_constant_for_surface_point(tiny_scene):
    """Project frame-0-visible vertices into each frame; at the pixel they land on,
    uv_ref equals the frame-0 uv of the surface point seen there. The surface
    point comes from the analytic cylinder, independently of the renderer
    (bilinear sampling of uv_ref is only ~0.05 px accurate at 160x120)."""
    clip = tiny_scene("cylinder", "turntable")
    gt, K, placement = clip.dense_gt, clip.K, clip.dense_gt.placement
    mesh = object_mesh("cylinder")
    radius = float(np.hypot(mesh.vertices[0, 0], mesh.vertices[0, 2]))
    T0 = gt.frame(0).T_cam_obj
    inner = np.abs(mesh.vertices[:, 1]) < 0.45 * np.ptp(mesh.vertices[:, 1])  # not on the rims
    cand = np.nonzero(inner & (_cylinder_facing(mesh, T0) > 0.5))[0]
    idx = np.random.default_rng(0).choice(cand, 20, replace=False)
    V = mesh.vertices[idx]
    n_checked = []
    for t in range(gt.n_frames):
        f = gt.frame(t)
        seen = _cylinder_facing(mesh, f.T_cam_obj)[idx] > 0.5
        px = np.rint(project(K, transform(f.T_cam_obj, V[seen]))).astype(int)
        X = _ray_cylinder(K, f.T_cam_obj, px.astype(float), radius)
        expected = placement.uv_from_points(K, transform(T0, X))
        sampled = f.uv_ref[px[:, 1], px[:, 0]]
        assert np.isfinite(sampled).all(), f"frame {t}: uv_ref missing on a visible vertex"
        assert np.max(np.abs(sampled - expected), initial=0.0) < 1e-3, f"frame {t}"
        n_checked.append(len(px))
    assert n_checked[0] == 20 and min(n_checked) >= 3, n_checked


def test_uv_ref_nan_on_newly_revealed_surface(tiny_scene):
    """Frame-0 rule: at the last turntable frame, visible surface that faced away
    from the frame-0 camera has no reference coordinate."""
    clip = tiny_scene("cylinder", "turntable")
    gt = clip.dense_gt
    mesh = object_mesh("cylinder")
    radius = float(np.hypot(mesh.vertices[0, 0], mesh.vertices[0, 2]))
    T0 = gt.frame(0).T_cam_obj
    f = gt.frame(gt.n_frames - 1)
    ys, xs = np.nonzero(f.visible)
    X = _ray_cylinder(clip.K, f.T_cam_obj, np.stack([xs, ys], 1).astype(float), radius)
    n = X * np.array([1.0, 0.0, 1.0]) / radius
    to_cam0 = invert_pose(T0)[:3, 3] - X
    facing0 = np.sum(n * to_cam0, axis=1) / np.linalg.norm(to_cam0, axis=1)
    hidden0 = facing0 < -0.05
    seen0 = facing0 > 0.1
    assert hidden0.sum() > 50
    assert np.isnan(f.uv_ref[ys[hidden0], xs[hidden0]]).all()
    assert np.isfinite(f.uv_ref[ys[seen0], xs[seen0]]).all(axis=1).mean() > 0.99


@pytest.mark.parametrize("shape,trajectory", [("plane", "translate"), ("asymmetric", "cam_rot_center")])
def test_landmarks_visible_without_occlusion(tiny_scene, shape, trajectory):
    ls = tiny_scene(shape, trajectory).landmarks["synthetic"]
    assert len(ls.landmarks) == 30
    states = [s for lm in ls.landmarks for (_, _, s) in lm.track.values()]
    assert len(states) == 30 * len(ls.frames) and set(states) == {"visible"}


def test_pose_reprojects_onto_mask(tiny_scene):
    clip = tiny_scene("cylinder", "turntable")
    mesh = object_mesh("cylinder")
    h = np.ptp(mesh.vertices[:, 1])
    inner = np.abs(mesh.vertices[:, 1]) < 0.45 * h  # rim vertices sit on the silhouette
    hits = total = 0
    for t in range(clip.n_frames):
        T = clip.dense_gt.frame(t).T_cam_obj
        sel = inner & (_cylinder_facing(mesh, T) > 0.1)
        px = np.rint(project(clip.K, transform(T, mesh.vertices[sel]))).astype(int)
        mask = np.asarray(clip.masks["gt"][t], bool)
        inb = (px[:, 0] >= 0) & (px[:, 0] < mask.shape[1]) & (px[:, 1] >= 0) & (px[:, 1] < mask.shape[0])
        hits += int(mask[px[inb, 1], px[inb, 0]].sum())
        total += len(px)
    assert total > 0 and hits / total >= 0.99


def test_lighting_scene_static_geometry(tiny_scene):
    clip = tiny_scene("cylinder", "lighting")
    d0 = clip.dense_gt.frame(0).depth
    for t in range(1, clip.n_frames):
        assert np.array_equal(clip.dense_gt.frame(t).depth, d0, equal_nan=True)
    a = clip.frames[0].astype(float)
    b = clip.frames[clip.n_frames - 1].astype(float)
    assert np.abs(a - b).mean() > 5.0


def test_deterministic_seed(tmp_path):
    cfg = replace(tiny_config("plane", "translate"), n_frames=2)
    a = generate_scene(cfg, tmp_path / "a")
    b = generate_scene(cfg, tmp_path / "b")
    png_a = (a / "rgb" / "000000.png").read_bytes()
    assert png_a == (b / "rgb" / "000000.png").read_bytes()


def test_methods_never_see_gt_paths(tiny_scene):
    clip = tiny_scene("plane", "translate")
    clip.validate()
    assert clip.K.source == "dataset" and clip.meta["scene_type"] == "indoor"
    assert set(clip.masks) == {"gt"} and set(clip.landmarks) == {"synthetic"}
    assert all(p.parent.name == "rgb" for p in clip.frames.paths)
    assert len(clip.frames) == 12
    for t in range(len(clip.frames)):
        f = clip.frames[t]
        assert isinstance(f, np.ndarray) and f.dtype == np.uint8 and f.shape == (120, 160, 3)
    png = cv2.imread(str(clip.frames.paths[0]), cv2.IMREAD_COLOR)
    assert np.array_equal(clip.frames[0], cv2.cvtColor(png, cv2.COLOR_BGR2RGB))


def test_catalog_names_unique_and_dev_eval_split():
    names = list(CATALOG)
    assert len(names) == len(set(names)) == 40
    for name, cfg in CATALOG.items():
        assert cfg.name == name
        assert name.endswith("_seed0") or name.endswith("_seed1")
        assert name.endswith(f"_seed{cfg.seed}")
        assert ("_lowtex_" in name) == (cfg.material == "lowtexture")
    dev = {n[: -len("_seed0")] for n in names if n.endswith("_seed0")}
    ev = {n[: -len("_seed1")] for n in names if n.endswith("_seed1")}
    assert dev == ev and len(dev) == 20
    assert "plane_tilt" in dev and "asymmetric_cam_rot_center" in dev
    assert {"cylinder_turntable_lowtex", "plane_translate_lowtex"} <= dev
