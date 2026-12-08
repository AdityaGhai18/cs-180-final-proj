import dataclasses
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from wrap3d.camera import invert_pose, rotation_angle_deg, transform
from wrap3d.data.synthetic import PngSequence, load_synthetic
from wrap3d.depth import MODEL_IDS, DepthResult
from wrap3d.mesh import Mesh
from wrap3d.render import Open3DRaycastRenderer
from wrap3d.methods.base import validate_output
from wrap3d.methods.pnp import PnPMethod
from wrap3d.runner import RunConfig, run_offline
from wrap3d.runner.offline import build_init
from wrap3d.synthetic.generate import object_mesh

CATALOG = Path(__file__).parents[1] / "data" / "synthetic"
DEPTHPRO_ID = MODEL_IDS["depthpro"]
DAV2_ID = MODEL_IDS["dav2_metric_indoor_small"]


def _cfg(controls=None):
    return RunConfig(experiment="test", mask_source="gt", landmark_source="synthetic",
                     write_videos=False, controls=controls or {})


def _masks(clip):
    return [np.asarray(m, bool) for m in clip.masks["gt"]]


def _gt_depth(clip):
    return {"gt_depth": clip.dense_gt.frame(0).depth}


def _gt_mesh_C0(clip, shape):
    """The synthetic object mesh expressed in the frame-0 camera frame."""
    m = object_mesh(shape)
    T0 = clip.dense_gt.frame(0).T_cam_obj
    return {"gt_mesh": Mesh(transform(T0, m.vertices), m.faces)}


def _rot_err(clip, t, pose):
    """Rotation error (deg) of pose = T_{C_t <- C_0} against the true relative motion."""
    T0, Tt = clip.dense_gt.frame(0).T_cam_obj, clip.dense_gt.frame(t).T_cam_obj
    dR_gt = (Tt @ invert_pose(T0))[:3, :3]
    return rotation_angle_deg(np.asarray(pose)[:3, :3].T @ dR_gt)


def _forbid_opencv_pnp(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("OpenCV PnP called with fewer than 4 points")
    monkeypatch.setattr(cv2, "solvePnPRansac", boom)
    monkeypatch.setattr(cv2, "solvePnPRefineLM", boom)


def _run(clip, method, controls, tmp_path):
    run_dir = run_offline(clip, method, _cfg(controls), out_root=tmp_path)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    rows = [json.loads(line) for line in (run_dir / "per_frame.jsonl").read_text().splitlines()]
    return metrics, rows


def _check_diagnostics(rows):
    init = rows[0]["diagnostics"]["init"]
    assert init["n_features"] > 0 and init["spacing_used"] >= 2
    for r in rows:
        d = r["diagnostics"]
        assert d["n_inliers"] >= 15 and d["inlier_ratio"] >= 0.3
        assert d["reproj_median_px"] <= 4.0
        assert d["heldout_reproj_median_px"] is not None
        assert set(d["timings_ms"]) == {"track", "pnp", "refine", "render"}


def test_pnp_gt_depth_turntable_gate(tmp_path):
    """Plan gate (ruling R20) on the 640x480, f = 600 catalog clip, first 30 frames."""
    if not (CATALOG / "cylinder_turntable_seed0" / "scene.json").exists():
        pytest.skip("catalog clip data/synthetic/cylinder_turntable_seed0 not generated")
    clip = load_synthetic(CATALOG / "cylinder_turntable_seed0")
    n = 30
    clip = dataclasses.replace(
        clip, frames=PngSequence(clip.frames.paths[:n]), timestamps=clip.timestamps[:n],
        masks={k: PngSequence(v.paths[:n], "mask") for k, v in clip.masks.items()})
    metrics, rows = _run(clip, PnPMethod(depth_source="gt_depth"), _gt_depth(clip), tmp_path)
    assert len(rows) == n
    assert metrics["lost_frac"] == 0.0
    assert metrics["pose"]["rot_deg_p95"] < 1.0
    assert metrics["slip"]["median"] < 0.02
    _check_diagnostics(rows)


def test_pnp_tiny_turntable_smoke(tiny_scene, tmp_path):
    """Fast smoke run on the 160x120 tiny cylinder with deliberately loose bounds.

    The tiny scene cannot resolve rotation (ruling R20): the cylinder is ~35 px wide,
    so a turn about its axis differs from a sideways translation by only ~0.17 px
    per degree, below LK's 0.1-0.2 px per-frame track error. PnP fits the tracks
    (inlier error < 0.3 px) but trades rotation for translation; measured slip
    0.042 tiles, rot p95 25 deg. The bounds only catch gross breakage.
    """
    clip = tiny_scene("cylinder", "turntable")
    metrics, rows = _run(clip, PnPMethod(depth_source="gt_depth"), _gt_depth(clip), tmp_path)
    assert metrics["lost_frac"] == 0.0
    assert metrics["slip"]["median"] < 0.1
    assert metrics["pose"]["rot_deg_p95"] < 40.0
    _check_diagnostics(rows)


def _lowtex_run(clip):
    method = PnPMethod(depth_source="gt_depth")
    init = build_init(clip, method, _cfg(_gt_depth(clip)))
    method.initialize(init)
    for t, mask in enumerate(_masks(clip)):
        out = method.update(clip.frame(t), mask, float(t))
        validate_output(out, mask)
        yield t, out


def test_pnp_lowtexture_declares_lost(tiny_scene):
    """Every frame with inliers < 15 is lost, with all-invalid output (ruling R21)."""
    for shape, traj in (("cylinder", "turntable"), ("plane", "tilt")):
        clip = tiny_scene(shape, traj, "lowtexture")
        n_lost = 0
        for _, out in _lowtex_run(clip):
            if out.diagnostics["n_inliers"] < 15:
                assert out.lost
            if out.lost:
                n_lost += 1
                assert not out.valid.any()
                assert np.isnan(out.uv).all()
        if traj == "tilt":
            assert n_lost > 0   # the plane loses its tracks and is declared lost


@pytest.mark.xfail(strict=True, reason=(
    "Experiment 3 finding (ruling R21): a low-texture cylinder turning about its axis "
    "renders an almost static image (shading follows the fixed normals), so the tracks "
    "stay put and PnP returns a confident near-identity pose (74 inliers, ratio 1.0, "
    "0.05 px) while the true rotation reaches 60 deg; the lost criteria cannot see it."))
def test_pnp_lowtexture_never_confidently_wrong(tiny_scene):
    """Desired behaviour: no frame is valid while the rotation error exceeds 10 deg."""
    clip = tiny_scene("cylinder", "turntable", "lowtexture")
    for t, out in _lowtex_run(clip):
        if out.valid.any():
            assert _rot_err(clip, t, out.pose) <= 10.0


def test_pnp_fewer_than_4_points_no_exception(tiny_scene, monkeypatch):
    clip = tiny_scene("cylinder", "turntable")
    masks = _masks(clip)
    method = PnPMethod(depth_source="gt_depth")
    init = build_init(clip, method, _cfg(_gt_depth(clip)))
    method.initialize(init)
    out = method.update(clip.frame(0), masks[0], 0.0)
    assert not out.lost and out.valid.any()

    # A mask covering only 3 tracked features: at most 3 tracks survive.
    h, w = masks[0].shape
    tiny = np.zeros((h, w), bool)
    for x, y in np.rint(method.pts[:3]).astype(int):
        tiny[y, x] = True
    _forbid_opencv_pnp(monkeypatch)
    out = method.update(clip.frame(0), tiny, 1.0)
    validate_output(out, tiny)
    assert out.lost and not out.valid.any() and np.isnan(out.uv).all()
    assert 0 < out.diagnostics["n_tracks"] < 4

    # An empty mask, then the normal mask again: no tracks left, still no exception.
    empty = np.zeros((h, w), bool)
    for t, m in ((2, empty), (3, masks[3])):
        out = method.update(clip.frame(t), m, float(t))
        validate_output(out, m)
        assert out.lost and not out.valid.any()
        assert out.diagnostics["n_tracks"] < 4


def test_pnp_nonfinite_depth_features_skipped(tiny_scene):
    clip = tiny_scene("cylinder", "turntable")
    method = PnPMethod(depth_source="depthpro")
    init = build_init(clip, method, _cfg())
    true_Z = clip.dense_gt.frame(0).depth.astype(np.float64)

    # A model depth map at twice the run's focal (so 2x the depth), with sky-like
    # holes: NaN, +inf, zero and negative bands across the object.
    ys, xs = np.nonzero(init.mask)
    y0, y1 = ys.min(), ys.max()
    band = (y1 - y0) // 8
    bad = np.zeros_like(init.mask)
    raw = 2.0 * true_Z
    for k, value in enumerate((np.nan, np.inf, 0.0, -1.0)):
        rows = slice(y0 + (2 * k + 1) * band, y0 + (2 * k + 2) * band)
        raw[rows] = value
        bad[rows] = True
    init.depth = DepthResult(depth=raw.astype(np.float32), kind="metric_Z", model_id=DEPTHPRO_ID,
                             focal_px=2.0 * init.K.fx, device="cpu", ms=0.0)
    method.initialize(init)

    assert len(method.ids) >= 15
    assert method.init_info["n_features_no_depth"] > 0
    P = method.points3d
    assert np.isfinite(P).all() and (P[:, 2] > 0).all()
    # No feature sits on (or bilinearly touches) a poisoned pixel.
    px = method.pts
    for dx in (0, 1):
        for dy in (0, 1):
            xi = np.clip(np.floor(px[:, 0]).astype(int) + dx, 0, raw.shape[1] - 1)
            yi = np.clip(np.floor(px[:, 1]).astype(int) + dy, 0, raw.shape[0] - 1)
            assert not bad[yi, xi].any()
    # Depth was rescaled to the run's K (ruling R13): Z matches the true depth.
    Zt = true_Z[np.rint(px[:, 1]).astype(int), np.rint(px[:, 0]).astype(int)]
    assert np.median(np.abs(P[:, 2] - Zt) / Zt) < 0.01
    assert "rescaled" in method.init_info["depth_note"]

    masks = _masks(clip)
    for t in range(3):
        out = method.update(clip.frame(t), masks[t], float(t))
        validate_output(out, masks[t])

    # DA-V2 metric gives no focal: depth is used as is, and the note says so.
    m2 = PnPMethod(depth_source="dav2_metric")
    init.depth = DepthResult(depth=true_Z.astype(np.float32), kind="metric_Z", model_id=DAV2_ID,
                             focal_px=None, device="cpu", ms=0.0)
    m2.initialize(init)
    assert "not rescaled" in m2.init_info["depth_note"]
    Z2 = true_Z[np.rint(m2.pts[:, 1]).astype(int), np.rint(m2.pts[:, 0]).astype(int)]
    assert np.median(np.abs(m2.points3d[:, 2] - Z2) / Z2) < 0.01


def test_heldout_not_used_in_pnp(tiny_scene, monkeypatch):
    clip = tiny_scene("cylinder", "turntable")
    method = PnPMethod(depth_source="gt_mesh", seed=3)
    init = build_init(clip, method, _cfg(_gt_mesh_C0(clip, "cylinder")))
    method.initialize(init)
    held = set(method.ids[method.heldout].tolist())
    n = len(method.ids)
    assert len(held) == round(0.2 * n) and len(held) > 0
    held_P = method.points3d[method.heldout].copy()

    seen = []
    real = cv2.solvePnPRansac

    def spy(obj, img, *a, **k):
        seen.append(np.asarray(obj, float).reshape(-1, 3).copy())
        return real(obj, img, *a, **k)
    monkeypatch.setattr(cv2, "solvePnPRansac", spy)

    masks = _masks(clip)
    n_good = 0
    for t in range(clip.n_frames):
        out = method.update(clip.frame(t), masks[t], float(t))
        held |= set(method.ids[method.heldout].tolist())   # re-detections hold out too
        assert not held & set(method.inlier_ids.tolist())
        if not out.lost:
            n_good += 1
            assert np.isfinite(out.diagnostics["heldout_reproj_median_px"])
    assert n_good == clip.n_frames
    assert seen
    for obj in seen:
        d = np.abs(obj[:, None, :] - held_P[None]).max(axis=2)
        assert (d > 0).all()


def test_pnp_depth_source_must_match_depth_model(tiny_scene):
    clip = tiny_scene("cylinder", "turntable")
    Z = clip.dense_gt.frame(0).depth
    for source, model_id in (("depthpro", DAV2_ID), ("dav2_metric", DEPTHPRO_ID)):
        method = PnPMethod(depth_source=source)
        init = build_init(clip, method, _cfg())
        init.depth = DepthResult(depth=Z, kind="metric_Z", model_id=model_id,
                                 focal_px=init.K.fx, device="cpu", ms=0.0)
        with pytest.raises(ValueError, match="expects init.depth"):
            method.initialize(init)
    method = PnPMethod(depth_source="dav2_metric")
    init.depth = DepthResult(depth=Z, kind="metric_Z", model_id=MODEL_IDS["dav2_metric_outdoor_small"],
                             focal_px=None, device="cpu", ms=0.0)
    method.initialize(init)
    assert method.init_info["depth_model_id"] == MODEL_IDS["dav2_metric_outdoor_small"]


class _NaNNormalRenderer(Open3DRaycastRenderer):
    """Renders normally, then gives a block of hit pixels NaN normals (degenerate faces)."""

    def __init__(self, block):
        super().__init__()
        self.block = block

    def render(self, mesh, T_cam_obj, K, attributes=None):
        r = super().render(mesh, T_cam_obj, K, attributes)
        r.normal_obj[self.block] = np.nan
        return r


def test_pnp_nan_normals_not_valid(tiny_scene):
    clip = tiny_scene("cylinder", "turntable")
    mask0 = _masks(clip)[0]
    ys, xs = np.nonzero(mask0)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    block = np.zeros_like(mask0)
    block[cy - 3:cy + 3, cx - 3:cx + 3] = True
    method = PnPMethod(depth_source="gt_depth", renderer=_NaNNormalRenderer(block))
    init = build_init(clip, method, _cfg(_gt_depth(clip)))
    method.initialize(init)
    out = method.update(clip.frame(0), mask0, 0.0)
    validate_output(out, mask0)
    assert not out.lost and out.valid.any()
    assert out.diagnostics["n_nan_normals"] == int(block.sum())
    assert not (out.valid & block).any()
    assert np.isfinite(out.normals_obj[out.valid]).all()


def test_pnp_gt_depth_note_says_sensor(tiny_scene):
    # Final review item 8: YCB-V's gt_depth control is Kinect sensor depth.
    clip = tiny_scene("cylinder", "turntable")
    method = PnPMethod(depth_source="gt_depth")
    method.initialize(build_init(clip, method, _cfg({**_gt_depth(clip), "gt_depth_kind": "sensor"})))
    assert "sensor" in method.init_info["depth_note"]
    method = PnPMethod(depth_source="gt_depth")
    method.initialize(build_init(clip, method, _cfg({**_gt_depth(clip), "gt_depth_kind": "rendered"})))
    assert "rendered" in method.init_info["depth_note"]
