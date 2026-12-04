"""Exp 10 Task X4: hidden-side placement, shape error and mesh stretch metrics."""
import json

import numpy as np
import open3d as o3d
import pytest

from wrap3d.camera import Intrinsics, transform
from wrap3d.groundtruth.mesh_projection import depth_test
from wrap3d.mesh import Mesh, make_plane
from wrap3d.methods.base import WrapOutput
from wrap3d.metrics.hidden_side import (HIDDEN_GRID_STRIDE, HiddenSideScorer,
                                        common_pixel_summary)
from wrap3d.metrics.shape import mesh_stretch, shape_error
from wrap3d.render import Open3DRaycastRenderer
from wrap3d.runner import RunConfig, run_offline

SCALE = 0.8  # a Depth Pro scale error: method units = 0.8 * true units


# --- helpers ---------------------------------------------------------------------

def _true_c0(dense, t):
    gt = dense.frame(t)
    T0 = dense.frame(0).T_cam_obj
    return gt, transform(T0, gt.obj_xyz.reshape(-1, 3)).reshape(gt.obj_xyz.shape)


def _hidden0(clip, t):
    """Per-pixel True where the frame-t true point was hidden at frame 0 (test-side GT)."""
    dense = clip.dense_gt
    gt, p = _true_c0(dense, t)
    gt0 = dense.frame(0)
    d0 = np.where(gt0.visible, gt0.depth, np.nan)
    region = gt.visible & np.isfinite(p).all(-1)
    _, _, vis = depth_test(clip.K, p[region], d0)
    hid = np.zeros(region.shape, bool)
    hid[region] = ~vis
    return hid, region


def _obj_out(obj, valid, lost=False):
    H, W = valid.shape
    obj = np.where(valid[..., None], obj, np.nan)
    return WrapOutput(uv=np.full((H, W, 2), np.nan, np.float32), valid=valid, obj_xyz=obj,
                      normals_obj=np.where(valid[..., None], [0.0, 0.0, -1.0], np.nan),
                      lost=lost, coord_kind="obj", tile_world=0.05,
                      tile_origin=np.zeros(3))


def _scaled_oracle_out(clip, t, offset_hidden_tiles=0.0):
    dense = clip.dense_gt
    gt, p = _true_c0(dense, t)
    valid = gt.visible & np.isfinite(p).all(-1)
    obj = SCALE * np.where(valid[..., None], p, 0.0)
    if offset_hidden_tiles:
        hid, _ = _hidden0(clip, t)
        tile_true = dense.diameter / 4
        obj[hid] += SCALE * offset_hidden_tiles * tile_true * np.array([1.0, 0.0, 0.0])
    return _obj_out(obj, valid), np.asarray(gt.visible, bool)


def _run_scorer(clip, **kw):
    sc = HiddenSideScorer(clip.K, clip.dense_gt)
    for t in range(clip.n_frames):
        out, mask = _scaled_oracle_out(clip, t, **kw)
        sc.add_frame(t, out, mask)
    return sc


# --- hidden-side placement --------------------------------------------------------

def test_hidden_side_zero_for_oracle(tiny_scene):
    clip = tiny_scene("cylinder", "turntable")
    s = _run_scorer(clip).summary()
    assert s["similarity"] is not None
    assert s["similarity"]["s"] == pytest.approx(1 / SCALE, rel=1e-6)
    assert s["n_fit_px"] >= 30
    assert s["tile_true"] == pytest.approx(clip.dense_gt.diameter / 4)
    for c in ("visible0", "hidden0"):
        assert s[c]["err_median"] < 1e-6 and s[c]["err_p95"] < 1e-6, c
        assert s[c]["coverage"] > 0.99, c
    assert s["hidden0"]["n_px"] > 100  # the turntable turns hidden surface into view


def test_hidden_side_offset(tiny_scene):
    clip = tiny_scene("cylinder", "turntable")
    s = _run_scorer(clip, offset_hidden_tiles=0.5).summary()
    assert s["hidden0"]["err_median"] == pytest.approx(0.5, abs=1e-6)
    assert s["visible0"]["err_median"] < 1e-6


def test_hidden_side_lost_frames_cover_zero_and_nan(tiny_scene):
    clip = tiny_scene("cylinder", "turntable")
    sc = HiddenSideScorer(clip.K, clip.dense_gt)
    for t in range(clip.n_frames):
        out, mask = _scaled_oracle_out(clip, t)
        out.lost = True  # a failed method: every frame lost, coordinates still returned
        sc.add_frame(t, out, mask)
    s = sc.summary()
    assert s["similarity"] is None
    for c in ("visible0", "hidden0"):
        assert s[c]["coverage"] == 0.0
        assert np.isnan(s[c]["err_median"]) and np.isnan(s[c]["err_p95"])
    err, cls = sc.grids()
    assert np.isnan(err).all() and (cls > 0).any()


def test_hidden_side_too_few_fit_pixels_gives_nan(tiny_scene):
    clip = tiny_scene("cylinder", "turntable")
    sc = HiddenSideScorer(clip.K, clip.dense_gt)
    for t in range(clip.n_frames):
        out, mask = _scaled_oracle_out(clip, t)
        if t == 0:
            keep = np.zeros_like(out.valid)
            ys, xs = np.nonzero(out.valid)
            keep[ys[:29], xs[:29]] = True
            out = _obj_out(np.nan_to_num(out.obj_xyz), keep)
        sc.add_frame(t, out, mask)
    s = sc.summary()
    assert s["similarity"] is None and s["n_fit_px"] == 29
    assert np.isnan(s["visible0"]["err_median"])
    assert s["visible0"]["coverage"] > 0.5  # coverage does not need the similarity


def test_hidden_side_npz_grid(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    sc = _run_scorer(clip, offset_hidden_tiles=0.5)
    sc.save(tmp_path / "hidden_side.npz")
    z = np.load(tmp_path / "hidden_side.npz")
    H, W = clip.dense_gt.frame(0).visible.shape
    shape = (clip.n_frames, -(-H // HIDDEN_GRID_STRIDE), -(-W // HIDDEN_GRID_STRIDE))
    assert z["err"].shape == shape and z["err"].dtype == np.float16
    assert z["cls"].shape == shape and z["cls"].dtype == np.uint8
    assert int(z["stride"]) == 4 and float(z["tile_true"]) == pytest.approx(clip.dense_gt.diameter / 4)
    assert set(np.unique(z["cls"])) <= {0, 1, 2}
    assert np.isnan(z["err"][z["cls"] == 0]).all()
    hid = z["err"][z["cls"] == 2].astype(float)
    assert np.nanmedian(hid) == pytest.approx(0.5, abs=1e-3)


def _write_npz(run_dir, err, cls):
    run_dir.mkdir(parents=True)
    np.savez_compressed(run_dir / "hidden_side.npz", err=err.astype(np.float16), cls=cls,
                        stride=4, tile_true=0.1)
    return run_dir


def test_common_pixel_set_excludes_failed_runs(tmp_path):
    rng = np.random.default_rng(0)
    cls = rng.integers(0, 3, size=(3, 5, 6)).astype(np.uint8)
    scored = cls > 0
    a = np.where(scored, 0.1, np.nan)
    b = np.where(scored, 0.3, np.nan)
    b[0] = np.nan  # run b misses frame 0
    failed = np.full(cls.shape, np.nan)
    ra = _write_npz(tmp_path / "a", a, cls)
    rb = _write_npz(tmp_path / "b", b, cls)
    rf = _write_npz(tmp_path / "f", failed, cls)

    out = common_pixel_summary([ra, rb, rf])
    for r in (ra, rb, rf):
        for c in ("visible0", "hidden0"):
            assert out[str(r)][c]["n_px"] == 0
            assert np.isnan(out[str(r)][c]["err_median"]) and np.isnan(out[str(r)][c]["err_p95"])

    out = common_pixel_summary([ra, rb])
    for c, k in (("visible0", 1), ("hidden0", 2)):
        n = int(((cls == k) & scored)[1:].sum())
        assert out[str(ra)][c]["n_px"] == n == out[str(rb)][c]["n_px"]
        assert out[str(ra)][c]["err_median"] == pytest.approx(0.1, abs=1e-3)
        assert out[str(rb)][c]["err_median"] == pytest.approx(0.3, abs=1e-3)


def test_common_pixel_summary_rejects_mismatched_runs(tmp_path):
    cls = np.ones((2, 3, 3), np.uint8)
    ra = _write_npz(tmp_path / "a", np.zeros(cls.shape), cls)
    cls2 = cls.copy()
    cls2[0, 0, 0] = 2
    rb = _write_npz(tmp_path / "b", np.zeros(cls.shape), cls2)
    rc = _write_npz(tmp_path / "c", np.zeros((2, 3, 4)), np.ones((2, 3, 4), np.uint8))
    with pytest.raises(ValueError):
        common_pixel_summary([ra, rb])
    with pytest.raises(ValueError):
        common_pixel_summary([ra, rc])


# --- shape error ------------------------------------------------------------------

K_SMALL = Intrinsics(fx=120.0, fy=120.0, cx=39.5, cy=29.5, width=80, height=60)


def _sphere(center=(0.0, 0.0, 1.0), radius=0.2):
    m = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=24)
    return Mesh(np.asarray(m.vertices) + np.asarray(center), np.asarray(m.triangles))


def _depth0(mesh):
    return Open3DRaycastRenderer().render(mesh, np.eye(4), K_SMALL).depth


def test_shape_error_identical_zero():
    true = _sphere()
    pred = Mesh(true.vertices * 0.5, true.faces)  # method units: half size
    S = np.diag([2.0, 2.0, 2.0, 1.0])
    e = shape_error(pred, true, S, K_SMALL, _depth0(true), n_samples=4000)
    assert e["visible0"]["median"] < 1e-6 and e["hidden0"]["median"] < 1e-6
    assert e["visible0"]["p95"] < 1e-6 and e["hidden0"]["p95"] < 1e-6
    assert e["pred_to_true_median"] < 1e-6
    assert e["diagonal"] == pytest.approx(np.linalg.norm(np.ptp(true.vertices, axis=0)))
    assert e["n_samples"] == 4000
    with pytest.raises(ValueError):
        shape_error(pred, true, None, K_SMALL, _depth0(true), n_samples=100)


def test_shape_error_hidden_bulge():
    true = _sphere()
    c = np.array([0.0, 0.0, 1.0])
    v = true.vertices.copy()
    back = v[:, 2] > 1.05  # far side of the sphere from the camera
    v[back] += 0.05 * (v[back] - c) / np.linalg.norm(v[back] - c, axis=1, keepdims=True)
    pred = Mesh(v, true.faces)
    e = shape_error(pred, true, np.eye(4), K_SMALL, _depth0(true), n_samples=4000)
    assert e["visible0"]["median"] < 1e-6
    assert e["hidden0"]["median"] > 0.02
    assert e["hidden0"]["p95"] > e["hidden0"]["median"]


# --- mesh stretch -----------------------------------------------------------------

def _plane():
    return make_plane(1.0, 1.0, n=6)


def test_stretch_identity_zero():
    m = _plane()
    s = mesh_stretch(m.vertices, m.vertices, m.faces)
    assert s["logarea_abs_median"] == pytest.approx(0, abs=1e-12)
    assert s["logarea_abs_p95"] == pytest.approx(0, abs=1e-12)
    assert s["aniso_median"] == pytest.approx(1) and s["aniso_p95"] == pytest.approx(1)
    assert s["n_flipped"] == 0 and s["n_degenerate"] == 0


def test_stretch_uniform_scale():
    m = _plane()
    R = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    R *= np.sign(np.linalg.det(R))
    cur = 2.0 * m.vertices @ R.T + np.array([0.3, -1.0, 2.0])  # rigid motion + x2
    s = mesh_stretch(m.vertices, cur, m.faces)
    assert s["logarea_abs_median"] == pytest.approx(np.log(4))
    assert s["logarea_abs_p95"] == pytest.approx(np.log(4))
    assert s["aniso_median"] == pytest.approx(1)
    assert s["n_flipped"] == 0


def test_stretch_flip_counted():
    m = _plane()
    cur = m.vertices * np.array([-1.0, 1.0, 1.0])  # mirror: every normal reverses
    s = mesh_stretch(m.vertices, cur, m.faces)
    assert s["n_flipped"] == len(m.faces)
    assert s["logarea_abs_median"] == pytest.approx(0, abs=1e-12)


def test_stretch_anisotropic_and_degenerate():
    m = _plane()
    ref = m.vertices.copy()
    faces = np.vstack([m.faces, [[0, 0, 1]]])  # a degenerate reference triangle
    cur = ref * np.array([2.0, 1.0, 1.0])
    s = mesh_stretch(ref, cur, faces)
    assert s["n_degenerate"] == 1
    assert s["logarea_abs_median"] == pytest.approx(np.log(2))
    assert s["aniso_median"] == pytest.approx(2)


# --- runner integration ------------------------------------------------------------

class ObjOracle:
    """GT object points in C0 scaled by 0.8 (method units), obj mode. Scoring test only."""

    name = "obj_oracle"
    needs_K = False

    def initialize(self, init):
        self._dense = init.controls["dense"]
        self._t = 0

    def update(self, frame, mask, timestamp):
        gt = self._dense.frame(self._t)
        p = transform(self._dense.frame(0).T_cam_obj, gt.obj_xyz.reshape(-1, 3)).reshape(gt.obj_xyz.shape)
        self._t += 1
        valid = np.asarray(mask, bool) & gt.visible & np.isfinite(p).all(-1)
        return _obj_out(SCALE * np.nan_to_num(p), valid)


def _cfg(**kw):
    return RunConfig(experiment="test", mask_source="gt", landmark_source=None,
                     write_videos=False, **kw)


def test_runner_hidden_side_writes_metrics_and_npz(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    run_dir = run_offline(clip, ObjOracle(), _cfg(controls={"dense": clip.dense_gt},
                                                   hidden_side=True), out_root=tmp_path)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    run = json.loads((run_dir / "run.json").read_text())
    assert run["config"]["hidden_side"] is True
    hs = metrics["hidden_side"]
    assert hs["similarity"]["s"] == pytest.approx(1 / SCALE, rel=1e-6)
    assert np.asarray(hs["similarity"]["matrix"]).shape == (4, 4)
    assert np.asarray(hs["similarity"]["R"]).shape == (3, 3) and len(hs["similarity"]["t"]) == 3
    assert hs["hidden0"]["err_median"] < 1e-5 and hs["hidden0"]["coverage"] > 0.99
    z = np.load(run_dir / "hidden_side.npz")
    assert z["err"].shape[0] == clip.n_frames
    out = common_pixel_summary([run_dir, run_dir])
    assert out[str(run_dir)]["hidden0"]["n_px"] > 0


def test_runner_hidden_side_default_off(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    run_dir = run_offline(clip, ObjOracle(), _cfg(controls={"dense": clip.dense_gt}),
                          out_root=tmp_path)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    run = json.loads((run_dir / "run.json").read_text())
    assert run["config"]["hidden_side"] is False
    assert "hidden_side" not in metrics
    assert not (run_dir / "hidden_side.npz").exists()


def test_runner_hidden_side_null_for_uv_methods(tiny_scene, tmp_path):
    from wrap3d.methods.base import OracleMethod

    clip = tiny_scene("cylinder", "turntable")
    controls = {"gt_uv_frames": lambda t: clip.dense_gt.frame(t).uv_ref}
    run_dir = run_offline(clip, OracleMethod(), _cfg(controls=controls, hidden_side=True),
                          out_root=tmp_path)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["hidden_side"] is None
    assert not (run_dir / "hidden_side.npz").exists()
