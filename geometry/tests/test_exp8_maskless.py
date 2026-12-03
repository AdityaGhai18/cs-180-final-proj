"""Experiment 8: ``pnp_maskless`` (spec 8.8, task F1)."""
import dataclasses
import json
import math

import numpy as np
import pytest

from wrap3d.data.synthetic import load_synthetic
from wrap3d.methods import maskless
from wrap3d.methods.base import validate_output
from wrap3d.methods.maskless import PnPMasklessMethod, tune_thresholds
from wrap3d.metrics import occlusion_summary
from wrap3d.metrics.occlusion import occlusion_frame
from wrap3d.runner import RunConfig, run_offline
from wrap3d.runner.offline import build_init
from wrap3d.synthetic.config import tiny_config
from wrap3d.synthetic.generate import generate_scene

TAU_OCC = 100.0    # the frozen tau_occ (rulings Q31/Q33/Q35), passed explicitly: the frozen JSON
                   # lives in data/, which is not committed
TAU_OCC_CARD = 4.0  # a threshold that catches the card but fails Q33's moving-clip constraint
TAU_EDGE = 5.0


def _cfg(controls=None, mask_source="gt"):
    return RunConfig(experiment="test", mask_source=mask_source, landmark_source=None,
                     write_videos=False, controls=controls or {})


def _gt_depth(clip):
    return {"gt_depth": clip.dense_gt.frame(0).depth}


def _gt(clip, t):
    return np.asarray(clip.masks["gt"][t], bool)


def _method(**kw):
    return PnPMasklessMethod(depth_source="gt_depth", tau_occ=kw.pop("tau_occ", TAU_OCC),
                             tau_edge=TAU_EDGE, **kw)


def _start(clip, method):
    method.initialize(build_init(clip, method, _cfg(_gt_depth(clip))))
    return method


def _step(clip, method, t, mask=None):
    frame = clip.frame(t)
    out = method.update(frame, mask, float(clip.timestamps[t]))
    validate_output(out, mask, frame_shape=frame.shape[:2])
    return out


def _iou(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else float("nan")


@pytest.fixture(scope="module")
def occlude_clip(tmp_path_factory):
    """160x120 asymmetric object; the card covers it partly at 8-15 and 24-25, fully at 16-23."""
    cfg = dataclasses.replace(tiny_config("asymmetric", "occlude_return"), n_frames=40,
                              supersample=1)
    return load_synthetic(generate_scene(cfg, tmp_path_factory.mktemp("exp8_occlude")))


@pytest.fixture(scope="module")
def occlude_clip_320(tmp_path_factory):
    """320x240, 100 frames: the card covers part of the object from frame 21 on. At 160x120
    the tracks die after 3 partly covered frames, so the gate could not tell the check on
    from off; here tracking holds until frame ~35 (about 60% covered)."""
    cfg = dataclasses.replace(tiny_config("asymmetric", "occlude_return"), n_frames=100,
                              supersample=1, size=(320, 240), f=300.0,
                              name="small_asymmetric_occlude_return_seed0")
    return load_synthetic(generate_scene(cfg, tmp_path_factory.mktemp("exp8_occlude_320")))


# --- brief tests ----------------------------------------------------------------------

def _turntable_coverage(clip, tau_occ=TAU_OCC):
    """Per frame (silhouette coverage, valid coverage, false-occluded fraction) of the true
    mask, mask=None after frame 0; false = occluded & GT mask over silhouette & GT mask."""
    method = _start(clip, _method(tau_occ=tau_occ))
    sil_cov, valid_cov, false = [], [], []
    for t in range(clip.n_frames):
        out = _step(clip, method, t, _gt(clip, 0) if t == 0 else None)
        assert not out.lost
        gt = _gt(clip, t)
        sil_cov.append((out.silhouette & gt).sum() / gt.sum())
        valid_cov.append((out.valid & gt).sum() / gt.sum())
        false.append((out.aux["occluded"] & gt).sum() / (out.silhouette & gt).sum())
    return sil_cov, valid_cov, false


def test_silhouette_tracks_without_mask(tiny_scene):
    """With mask=None after frame 0, the rendered silhouette covers > 90% of the true mask
    on every frame. A plane: its frame-0 surface is all of it, so a turn reveals nothing
    the model lacks (a curved object's newly visible side is outside the frame-0 mesh)."""
    sil_cov, _, _ = _turntable_coverage(tiny_scene("plane", "turntable"))
    assert min(sil_cov) > 0.9, sil_cov


@pytest.fixture(scope="module")
def plane_turntable_320(tmp_path_factory):
    """320x240 plane turning 60 deg over 12 frames (160x120 is too coarse, concern 5)."""
    cfg = dataclasses.replace(tiny_config("plane", "turntable"), size=(320, 240), f=300.0,
                              name="small_plane_turntable_seed0")
    return load_synthetic(generate_scene(cfg, tmp_path_factory.mktemp("exp8_turn_320")))


def test_shown_region_covers_turning_object(plane_turntable_320):
    """At the frozen tau_occ the check (Q33 tolerance, Q35 gain field) leaves a turning
    textured plane shown: measured min valid coverage 0.931 (the silhouette's is 0.934)
    and no false occlusion. Before Q33 (plain difference, tau_occ = 6) it fell to 0.02."""
    _, valid_cov, false = _turntable_coverage(plane_turntable_320)
    assert min(valid_cov) > 0.9, valid_cov
    assert max(false) <= 0.01, false


def _input_masks_clip(clip, given):
    """``clip`` with an ``input`` mask source: the GT mask on frames in ``given``, else None."""
    masks = dict(clip.masks)
    masks["input"] = [np.asarray(m, bool) if t in given else None
                      for t, m in enumerate(clip.masks["gt"])]
    return dataclasses.replace(clip, masks=masks)


def _occlusion_error(clip, method, tmp_path):
    run_dir = run_offline(_input_masks_clip(clip, {0}), method,
                          _cfg(_gt_depth(clip), mask_source="input"), out_root=tmp_path)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    rows = [json.loads(line) for line in (run_dir / "per_frame.jsonl").read_text().splitlines()]
    return metrics["occlusion_error"], rows


def test_occlusion_check_marks_card(occlude_clip_320, tmp_path):
    """The check can catch the card: at TAU_OCC_CARD the occlusion error lasts < 10 frames
    (measured 8); with the check off the card stays shown for 41."""
    clip = occlude_clip_320
    occ, rows = _occlusion_error(clip, _method(tau_occ=TAU_OCC_CARD), tmp_path / "check")
    assert occ["n_occluded_frames"] > 30
    assert occ["max_run"] < 10, occ
    # The check really runs: partly covered frames are tracked and mark occluded pixels.
    for t in range(24, 31):
        assert not rows[t]["lost"], t
        assert rows[t]["diagnostics"]["occluded_frac"] > 0.05, t
    off, _ = _occlusion_error(clip, _method(tau_occ=math.inf), tmp_path / "off")
    assert off["max_run"] >= 10, off


@pytest.mark.xfail(strict=True, reason=(
    "Exp 8 finding (Q33/Q35 stopping rule): with the per-point gain field, tau_occ >= 40 "
    "meets the moving-clip constraint (asymmetric_turntable false-occluded 0.029 at 40, 0 "
    "at 100), but no feasible tau_occ separates the card from the texture on the dev clip "
    "(card shown 119-127 frames vs 124 with the check off); the frozen 100 gives max_run 41 "
    "here, as with the check off. Catching the card needs tau_occ <= ~4 (max_run 8)."))
def test_occlusion_check_marks_card_at_frozen_tau(occlude_clip_320, tmp_path):
    occ, _ = _occlusion_error(occlude_clip_320, _method(), tmp_path / "frozen")
    assert occ["max_run"] < 10, occ


def _late_run(clip, frac, n=6, k=3):
    """Run maskless to frame n-1; a late mask for frame k: the GT mask left of ``frac`` of
    the object's width. Returns (method, outputs, late mask, cut column)."""
    method = _start(clip, _method())
    outs = [_step(clip, method, t, _gt(clip, 0) if t == 0 else None) for t in range(n)]
    gt_k = _gt(clip, k)
    xs = np.nonzero(gt_k)[1]
    cut = xs.min() + int((xs.max() - xs.min()) * frac)
    late = gt_k.copy()
    late[:, cut:] = False
    return method, outs, late, cut


def test_late_mask_drops_tracks_and_sets_reinit(occlude_clip):
    clip, k = occlude_clip, 3
    method, outs, late, _ = _late_run(clip, 1 / 3)     # covers only the left third
    snapshot = [(o.valid.copy(), o.uv.copy(), o.silhouette.copy()) for o in outs]
    sil_k = outs[k].silhouette
    hist_ids, hist_pts = method._track_history[k]
    xi, yi = np.rint(hist_pts).astype(int).T
    outside_ids = set(hist_ids[~late[yi, xi]].tolist())
    assert outside_ids

    summary = method.integrate_late_mask(k, late)
    assert summary["iou"] == pytest.approx(_iou(sil_k, late))
    assert summary["iou"] < 0.5 and summary["needs_reinit"] and method.needs_reinit
    assert summary["n_tracks_dropped"] == len(outside_ids)
    assert not outside_ids & set(method.ids.tolist())
    assert summary["n_occluded_points"] == int((sil_k & ~late).sum())
    # Outputs already returned are untouched.
    for o, (v, uv, sil) in zip(outs, snapshot):
        np.testing.assert_array_equal(o.valid, v)
        np.testing.assert_array_equal(o.uv, uv)
        np.testing.assert_array_equal(o.silhouette, sil)
    out = _step(clip, method, 6)
    assert f"late_mask:{k}" in out.events
    assert out.diagnostics["silhouette_iou_last"] == pytest.approx(summary["iou"])
    assert out.diagnostics["needs_reinit"] is True

    # A mask agreeing with the silhouette: no reinit request.
    method2, _, _, _ = _late_run(clip, 1.0)
    s2 = method2.integrate_late_mask(k, _gt(clip, k))
    assert s2["iou"] > 0.8 and not s2["needs_reinit"] and not method2.needs_reinit


def test_late_mask_occluded_points_persist_until_next_mask(occlude_clip_320):
    # 320x240: a pixel spans ~2 mm on the object, under the 1% voxel (~3 mm); at 160x120 it
    # spans ~4.4 mm, so a frame's pixel points can miss the stored points by more than a voxel.
    clip, k = occlude_clip_320, 3
    method, _, late, cut = _late_run(clip, 3 / 4)     # the right quarter is "occluded"
    summary = method.integrate_late_mask(k, late)
    assert summary["iou"] > 0.5 and not summary["needs_reinit"]
    assert summary["n_occluded_points"] > 0
    right = np.zeros_like(late)
    right[:, cut + 2:] = True
    # The object is static, so its right quarter stays invalid on the next frames ...
    for t in (6, 7):
        out = _step(clip, method, t)
        assert not out.lost
        assert out.diagnostics["persisted_occluded_px"] > 0
        assert not (out.valid & right).any()
        assert (out.valid & ~right).sum() > 0.5 * (out.silhouette & ~right).sum()
    # ... until the next mask arrives.
    out = _step(clip, method, 8, _gt(clip, 8))
    assert (out.valid & right).any() and out.diagnostics["persisted_occluded_px"] == 0
    out = _step(clip, method, 9)
    assert (out.valid & right).any()


def test_late_mask_older_than_history_is_logged(occlude_clip):
    clip = occlude_clip
    method = _start(clip, _method(history=3))
    for t in range(6):
        _step(clip, method, t, _gt(clip, 0) if t == 0 else None)
    n = len(method.ids)
    summary = method.integrate_late_mask(1, np.zeros_like(_gt(clip, 1)))
    assert summary["skipped"] and math.isnan(summary["iou"])
    assert summary["n_tracks_dropped"] == 0 and len(method.ids) == n
    assert not method.needs_reinit
    out = _step(clip, method, 6)
    assert any(e.startswith("late_mask_too_old") for e in out.events)


# --- interface ------------------------------------------------------------------------

def test_name_and_mapping():
    m = _method()
    assert m.name == "pnp_maskless" and m.supports_maskless and m.mapping == "projection"
    tri = _method(mapping="triplanar")
    assert tri.name == "pnp_maskless_tri" and tri.mapping == "triplanar"
    assert m.tau_occ == TAU_OCC and m.tau_edge == TAU_EDGE


def test_thresholds_load_frozen_json_or_raise(tmp_path, monkeypatch):
    path = tmp_path / "exp8_thresholds.json"
    monkeypatch.setattr(maskless, "THRESHOLDS_PATH", path)
    with pytest.raises(FileNotFoundError, match="exp8_thresholds"):
        PnPMasklessMethod()
    path.write_text(json.dumps({"tau_occ": 17.0, "tau_edge": 3.5}))
    m = PnPMasklessMethod()
    assert (m.tau_occ, m.tau_edge) == (17.0, 3.5)
    m = PnPMasklessMethod(tau_occ=9.0)
    assert (m.tau_occ, m.tau_edge) == (9.0, 3.5)


def test_shown_mask_and_diagnostics(occlude_clip):
    clip = occlude_clip
    method = _start(clip, _method())
    out = _step(clip, method, 0, _gt(clip, 0))
    assert "shown_mask" not in out.aux
    d = out.diagnostics
    assert d["silhouette_iou_last"] == pytest.approx(_iou(_gt(clip, 0), out.silhouette))
    assert d["generation"] == 0 and d["maskless"] is False
    for key in ("edge_chamfer_px", "occluded_frac", "n_inliers", "reproj_median_px"):
        assert key in d
    for t in (1, 2):
        out = _step(clip, method, t)
        assert out.aux["shown_mask"] is out.valid
        assert out.silhouette is not None and out.diagnostics["maskless"] is True
        assert np.isfinite(out.diagnostics["edge_chamfer_px"])
        assert 0 <= out.diagnostics["occluded_frac"] <= 1
        assert out.diagnostics["silhouette_iou_last"] == pytest.approx(d["silhouette_iou_last"])
    out = _step(clip, method, 3, _gt(clip, 3))
    assert "shown_mask" not in out.aux
    assert out.diagnostics["silhouette_iou_last"] == pytest.approx(_iou(_gt(clip, 3), out.silhouette))
    assert out.diagnostics["silhouette_iou_last"] > 0.8   # gt-depth mesh vs mask at 160x120


def test_with_mask_matches_pnp(occlude_clip):
    from wrap3d.methods.pnp import PnPMethod
    clip = occlude_clip
    a = _start(clip, _method())
    b = PnPMethod(depth_source="gt_depth")
    b.initialize(build_init(clip, b, _cfg(_gt_depth(clip))))
    for t in range(5):
        oa = _step(clip, a, t, _gt(clip, t))
        ob = b.update(clip.frame(t), _gt(clip, t), float(clip.timestamps[t]))
        np.testing.assert_array_equal(oa.valid, ob.valid)
        np.testing.assert_array_equal(oa.uv, ob.uv)
        np.testing.assert_array_equal(oa.pose, ob.pose)


def test_on_lost_maskless(occlude_clip):
    clip = occlude_clip
    method = _start(clip, _method())
    _step(clip, method, 0, _gt(clip, 0))
    _step(clip, method, 1)
    blank = np.zeros_like(clip.frame(2))
    out = method.update(blank, None, float(clip.timestamps[2]))
    validate_output(out, None, frame_shape=blank.shape[:2])
    assert out.lost and not out.valid.any() and out.silhouette is None
    assert out.aux["shown_mask"] is out.valid
    assert math.isnan(out.diagnostics["edge_chamfer_px"])
    tri = _start(clip, _method(mapping="triplanar"))
    _step(clip, tri, 0, _gt(clip, 0))
    out = tri.update(blank, None, float(clip.timestamps[1]))
    validate_output(out, None, frame_shape=blank.shape[:2])
    assert out.lost and out.coord_kind == "obj"


def test_reinitialize(occlude_clip):
    clip = occlude_clip
    method = _start(clip, _method())
    for t in range(4):
        _step(clip, method, t, _gt(clip, 0) if t == 0 else None)
    method.integrate_late_mask(2, np.zeros_like(_gt(clip, 2)))
    assert method.needs_reinit and len(method._occluded_points) > 0
    mesh, uv_ref = method._mesh, method._mesh.attributes["uv_ref"].copy()
    pose = method.pose.copy()
    mask = _gt(clip, 4)
    method.reinitialize(clip.frame(4), mask, float(clip.timestamps[4]))
    assert method.generation == 1 and not method.needs_reinit
    assert method._mesh is mesh
    np.testing.assert_array_equal(method._mesh.attributes["uv_ref"], uv_ref)
    np.testing.assert_array_equal(method.pose, pose)
    assert len(method._occluded_points) == 0 and len(method._pose_hist) == 0
    assert len(method.ids) >= 15
    xi, yi = np.rint(method.pts).astype(int).T
    assert mask[yi, xi].all()
    out = _step(clip, method, 5)
    assert "reinit" in out.events
    assert out.diagnostics["generation"] == 1 and not out.lost
    assert out.valid.any()
    out = _step(clip, method, 6)
    assert "reinit" not in out.events


def test_stored_frames_are_bounded(occlude_clip):
    clip = occlude_clip
    method = _start(clip, _method(history=5))
    for t in range(12):
        _step(clip, method, t, _gt(clip, 0) if t == 0 else None)
    assert sorted(method._stored) == list(range(7, 12))
    assert sorted(method._track_history) == list(range(7, 12))
    for sil, xyz in method._stored.values():
        assert sil.dtype == bool and xyz.dtype == np.float32 and xyz.shape == (int(sil.sum()), 3)


def test_tune_thresholds_small(occlude_clip, tiny_scene):
    moving = tiny_scene("asymmetric", "turntable")
    rec = tune_thresholds(occlude_clip, moving, grid=(4.0, 20.0, math.inf),
                          depth_source="gt_depth", controls=_gt_depth)
    assert rec["clips"] == {"occlude": occlude_clip.id, "moving": moving.id}
    assert len(rec["candidates"]) == 3
    for c in rec["candidates"]:
        assert {"tau_occ", "max_run", "occlude_false_frac_free", "moving_false_frac",
                "feasible"} <= set(c)
        assert c["feasible"] == (c["moving_false_frac"] <= 0.05
                                 and c["occlude_false_frac_free"] <= 0.01)
    by_tau = {c["tau_occ"]: c for c in rec["candidates"]}
    # The check off marks nothing; a sub-noise threshold marks much of the turning object.
    assert by_tau[math.inf]["moving_false_frac"] == 0.0 and by_tau[math.inf]["feasible"]
    assert by_tau[4.0]["moving_false_frac"] > 0.05 and not by_tau[4.0]["feasible"]
    feasible = [c for c in rec["candidates"] if c["feasible"]]
    best = min(feasible, key=lambda c: (c["max_run"], c["moving_false_frac"], c["tau_occ"]))
    assert rec["tau_occ"] == best["tau_occ"] and rec["constraint_unmet"] is False
    assert np.isfinite(rec["tau_edge"]) and rec["tau_edge"] > 0
    assert rec["tau_edge_n_frames"]["occlude"] > 0 and rec["tau_edge_n_frames"]["moving"] > 0
    assert "git_commit" in rec and "date" in rec


def test_tune_thresholds_records_unmet_constraint(occlude_clip, tiny_scene):
    moving = tiny_scene("asymmetric", "turntable")
    rec = tune_thresholds(occlude_clip, moving, grid=(3.0, 4.0), depth_source="gt_depth",
                          controls=_gt_depth)
    assert not any(c["feasible"] for c in rec["candidates"])
    assert rec["constraint_unmet"] is True
    assert rec["tau_occ"] == min(rec["candidates"], key=lambda c: c["moving_false_frac"])["tau_occ"]


def test_gain_field_update_rule(occlude_clip):
    """Q35: observed cells take the normalised-convolution smoothed ratio (a constant ratio
    stays constant), unobserved cells keep their value, and the field is clipped."""
    method = _start(occlude_clip, _method())
    field = method._gain_field
    assert field.shape == _gt(occlude_clip, 0).shape and (field == 1).all()
    ys, xs = np.mgrid[40:50, 60:70]
    uv0 = np.stack([xs.ravel(), ys.ravel()], 1).astype(float)
    method._update_gain_field(uv0, np.full(len(uv0), 2.0))
    np.testing.assert_allclose(field[40:50, 60:70], 2.0, rtol=1e-5)
    assert (field[:40] == 1).all() and (field[:, :60] == 1).all()
    # Several samples in one cell are averaged; out-of-range ratios are clipped.
    method._update_gain_field(np.array([[10.2, 10.0], [9.8, 10.1]]), np.array([1.5, 2.5]))
    assert field[10, 10] == pytest.approx(2.0)
    method._update_gain_field(np.array([[100.0, 100.0]]), np.array([50.0]))
    method._update_gain_field(np.array([[110.0, 100.0]]), np.array([0.01]))
    assert field[100, 100] == pytest.approx(5.0) and field[100, 110] == pytest.approx(0.2)


def test_gain_field_kept_on_lost_and_reinit(occlude_clip):
    clip = occlude_clip
    method = _start(clip, _method())
    for t in range(4):
        out = _step(clip, method, t, _gt(clip, 0) if t == 0 else None)
    d = out.diagnostics
    assert "gain" not in d
    assert d["gain_field_p5"] <= d["gain_field_median"] <= d["gain_field_p95"]
    assert 0.2 <= d["gain_field_p5"] and d["gain_field_p95"] <= 5.0
    before = method._gain_field.copy()
    assert not np.array_equal(before, np.ones_like(before))     # frames 1-3 wrote ratios
    blank = np.zeros_like(clip.frame(4))
    out = method.update(blank, None, float(clip.timestamps[4]))
    assert out.lost and math.isnan(out.diagnostics["gain_field_median"])
    np.testing.assert_array_equal(method._gain_field, before)
    method.reinitialize(clip.frame(5), _gt(clip, 5), float(clip.timestamps[5]))
    np.testing.assert_array_equal(method._gain_field, before)
