from dataclasses import replace
import json

import numpy as np
import pytest

from wrap3d.camera import project, transform
from wrap3d.data.synthetic import load_synthetic
from wrap3d.render import Open3DRaycastRenderer
from wrap3d.synthetic.catalog import CATALOG
from wrap3d.synthetic.config import tiny_config
from wrap3d.synthetic.generate import generate_scene, object_mesh
from wrap3d.synthetic.materials import make_material


def _small_config(shape, trajectory, n_frames=21):
    return replace(tiny_config(shape, trajectory), n_frames=n_frames, supersample=1)


def test_bend_preserves_edge_lengths():
    from wrap3d.mesh import make_sheet
    from wrap3d.synthetic.trajectories import deform_vertices

    cfg = _small_config("sheet", "bend")
    mesh = make_sheet()
    edges = np.concatenate([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]])
    a, b = edges.T
    lengths = np.linalg.norm(mesh.vertices[a] - mesh.vertices[b], axis=1)
    final = cfg.n_frames - 1
    for t in range(cfg.n_frames):
        curved = deform_vertices(cfg, mesh.vertices, t)
        np.testing.assert_allclose(np.linalg.norm(curved[a] - curved[b], axis=1), lengths, rtol=0.01)
        np.testing.assert_array_equal(curved[:, 1], mesh.vertices[:, 1])
    peak = deform_vertices(cfg, mesh.vertices, final // 2)
    assert peak[:, 2].max() == pytest.approx(0.15 * (1 - np.cos(1)))
    np.testing.assert_allclose(deform_vertices(cfg, mesh.vertices, final), mesh.vertices, atol=1e-12)


@pytest.mark.parametrize("trajectory", ["bend", "fold"])
def test_deforming_uv_ref_constant_per_vertex(tmp_path, trajectory):
    cfg = _small_config("sheet", trajectory)
    root = generate_scene(cfg, tmp_path)
    clip = load_synthetic(root)
    K, gt = clip.K, clip.dense_gt
    mesh = object_mesh("sheet")
    uv0 = gt.placement.uv_from_points(K, transform(gt.frame(0).T_cam_obj, mesh.vertices))
    renderer = Open3DRaycastRenderer()
    t = cfg.n_frames // 2 if trajectory == "bend" else cfg.n_frames - 1
    frame = gt.frame(t)
    with np.load(root / "gt" / f"{t:06d}.npz") as data:
        current = data["vertices"]
    assert not np.allclose(current, mesh.vertices)
    rendered = renderer.render(mesh.with_vertices(current), frame.T_cam_obj, K)
    np.testing.assert_array_equal(frame.visible, rendered.hit)
    np.testing.assert_allclose(frame.obj_xyz[frame.visible], rendered.obj_xyz[frame.visible], atol=1e-7)
    triangles = mesh.faces[rendered.tri_id[frame.visible]]
    u, v = rendered.bary[frame.visible].T
    weights = np.stack([1 - u - v, u, v], axis=1)
    expected = np.einsum("ij,ijk->ik", weights, uv0[triangles])
    np.testing.assert_allclose(frame.uv_ref[frame.visible], expected, atol=5e-7)
    assert np.isnan(frame.uv_ref[~frame.visible]).all()
    tracks = clip.landmarks["synthetic"].landmarks
    pixel0 = np.array([lm.track[0][:2] for lm in tracks])
    vertex0 = project(K, transform(gt.frame(0).T_cam_obj, mesh.vertices))
    vertex_ids = np.linalg.norm(pixel0[:, None] - vertex0, axis=-1).argmin(axis=1)
    pixels_t = project(K, transform(frame.T_cam_obj, current[vertex_ids]))
    np.testing.assert_allclose([lm.track[t][:2] for lm in tracks], pixels_t, atol=1e-5)
    if trajectory == "fold":
        assert any(lm.track[t][2] == "occluded" for lm in tracks)


def test_occluder_masks(tmp_path):
    from wrap3d.synthetic.trajectories import OCCLUDER_SIZE, occluder_pose, trajectory_poses

    cfg = _small_config("asymmetric", "occlude_return", n_frames=31)
    root = generate_scene(cfg, tmp_path)
    clip = load_synthetic(root)
    silhouettes = clip.masks["silhouette_gt"]
    occluders = clip.masks["occluder_gt"]
    poses = trajectory_poses(cfg)
    mesh = object_mesh(cfg.shape)
    landmarks = clip.landmarks["synthetic"].landmarks
    counts = []
    for t, pose in enumerate(poses):
        np.testing.assert_array_equal(pose, poses[0])
        object_near = transform(pose, mesh.vertices)[:, 2].min()
        card_center = occluder_pose(cfg, t)[:3, 3]
        assert object_near - card_center[2] >= 0.05
        visible = clip.masks["gt"][t]
        silhouette, card = silhouettes[t], occluders[t]
        np.testing.assert_array_equal(silhouette, silhouettes[0])
        np.testing.assert_array_equal(visible, silhouette & ~card)
        np.testing.assert_array_equal(clip.dense_gt.frame(t).visible, visible)
        counts.append(visible.sum() / silhouette.sum())
        for lm in landmarks:
            u, v, state = lm.track[t]
            ray_xy = (np.array([u, v]) - [clip.K.cx, clip.K.cy]) / [clip.K.fx, clip.K.fy]
            hit_xy = card_center[2] * ray_xy - card_center[:2]
            if np.all(np.abs(hit_xy) < np.array(OCCLUDER_SIZE) / 2):
                assert state == "occluded", f"card covers landmark {lm.id} in frame {t}"
    assert counts[0] == counts[-1] == 1
    assert 0.01 < counts[9] < 0.99
    assert max(counts[12:19]) < 0.01
    assert all(count == 1 for count in counts[21:])
    assert all(lm.track[15][2] == "occluded" for lm in landmarks)

    from wrap3d.exp2.harness import build_geometry
    from wrap3d.runner.offline import RunConfig, build_init, run_offline
    from wrap3d.runner.replay import run_replay

    for source in ("silhouette_gt", "occluder_gt"):
        cfg = RunConfig("A3", source, None)
        for runner in (build_init, run_offline, run_replay):
            with pytest.raises(ValueError, match="scoring"):
                runner(clip, None, cfg)
        with pytest.raises(ValueError, match="scoring"):
            build_geometry("gt_mesh", clip, clip.K, mask_source=source)


def test_full_resolution_occluder_phase_edges():
    from wrap3d.mesh import make_plane
    from wrap3d.synthetic.config import intrinsics
    from wrap3d.synthetic.trajectories import OCCLUDER_SIZE, occluder_pose, trajectory_poses

    cfg = CATALOG["asymmetric_occlude_return_long_seed0"]
    K = intrinsics(cfg)
    renderer = Open3DRaycastRenderer()
    card = make_plane(*OCCLUDER_SIZE, n=1)
    silhouette = renderer.render(object_mesh(cfg.shape), trajectory_poses(cfg)[0], K).hit

    def visible_fraction(t):
        card_mask = renderer.render(card, occluder_pose(cfg, t), K).hit
        return (silhouette & ~card_mask).sum() / silhouette.sum()

    assert visible_fraction(59) == 1
    assert 0 < visible_fraction(60) < 1
    assert max(visible_fraction(t) for t in (120, 150, 179, 180)) < 0.01
    assert visible_fraction(200) == 1


def test_turn_away_surfaces_leave_and_return(tmp_path):
    cfg = _small_config("asymmetric", "turn_away_return", n_frames=31)
    clip = load_synthetic(generate_scene(cfg, tmp_path))
    assert any(
        lm.track[0][2] == lm.track[30][2] == "visible"
        and any(all(lm.track[t][2] == "occluded" for t in range(start, start + 10))
                for start in range(1, 21))
        for lm in clip.landmarks["synthetic"].landmarks
    )


def test_symmetry_axis_meta(tmp_path, tiny_scene):
    from test_ycbv import _make_bop
    from wrap3d.data.ycbv import load_ycbv_scene

    cylinder = tiny_scene("cylinder", "turntable")
    np.testing.assert_array_equal(cylinder.meta.get("symmetry_axis_obj"), [0, 1, 0])
    assert "symmetry_axis_obj" not in tiny_scene("asymmetric", "turntable").meta

    root = tmp_path / "ycbv"
    _make_bop(root)
    clip = load_ycbv_scene(root, 1, 7, cache_root=tmp_path / "cache")
    assert "symmetry_axis_obj" not in clip.meta
    info = root / "models" / "models_info.json"
    info.write_text(json.dumps({"7": {"diameter": 141.42, "symmetries_continuous": [
        {"axis": [0.6, 0, 0.8], "offset": [3, 4, 5]},
    ]}}))
    clip = load_ycbv_scene(root, 1, 7, cache_root=tmp_path / "cache")
    np.testing.assert_allclose(clip.meta.get("symmetry_axis_obj"), [0.6, 0, 0.8])


def test_a3_catalog_full_resolution():
    for scene in ("asymmetric_turn_away_return_long", "asymmetric_occlude_return_long",
                  "cylinder_turntable_long", "sheet_bend", "sheet_fold"):
        for seed in (0, 1):
            cfg = CATALOG[f"{scene}_seed{seed}"]
            assert cfg.size == (640, 480) and cfg.f == 600
            assert cfg.n_frames == (300 if scene.endswith("_long") else 90)


def test_checkerboard_material():
    tex0 = make_material("checkerboard", seed=0, size=128)
    tex1 = make_material("checkerboard", seed=1, size=128)
    assert tex0.shape == (128, 128, 3) and tex0.dtype == np.uint8
    np.testing.assert_array_equal(tex0, tex1)
    assert len(np.unique(tex0)) == 2
    np.testing.assert_array_equal(np.roll(tex0, 32, axis=0), tex0)
    np.testing.assert_array_equal(np.roll(tex0, 32, axis=1), tex0)
