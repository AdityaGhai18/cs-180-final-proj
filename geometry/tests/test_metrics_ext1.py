"""Plan 2 Task A9: geometry stability, symmetry-axis twist/swing, reappearance,
update discontinuity, compute budget, the shared ``reproj_rising`` rule, and the
offline runner's conditional use of each."""
import dataclasses
import json

import numpy as np
import pytest

from wrap3d.camera import Intrinsics, invert_pose, make_pose, transform, unproject
from wrap3d.data.clip import Clip
from wrap3d.groundtruth.schema import Landmark, LandmarkSet
from wrap3d.methods.base import WrapOutput
from wrap3d.metrics import jump_count
from wrap3d.runner import RunConfig, run_offline


def _rot(axis, deg):
    from scipy.spatial.transform import Rotation

    a = np.asarray(axis, float)
    return Rotation.from_rotvec(np.radians(deg) * a / np.linalg.norm(a)).as_matrix()


K = Intrinsics(fx=100.0, fy=100.0, cx=10.0, cy=8.0, width=20, height=16)


# --- geometry stability -----------------------------------------------------------------

def test_landmark_3d_positions_unprojects_into_the_object_frame():
    from wrap3d.metrics.stability import landmark_3d_positions

    pose = make_pose(_rot([0, 1, 0], 30), [0.1, -0.2, 0.5])
    depth = np.full((16, 20), 2.0)
    depth[3, 4] = np.nan     # invalid depth at landmark 1's pixel
    depth[5, 6] = 0.0        # non-positive depth at landmark 2's pixel
    pts = np.array([[12.0, 9.0], [4.2, 2.8], [6.0, 5.0], [25.0, 3.0], [np.nan, np.nan],
                    [12.4, 8.6]])
    got = landmark_3d_positions(depth, pose, K, pts)
    assert got.shape == (6, 3)
    expected = transform(invert_pose(pose), unproject(K, np.array([[12.0, 9.0]]), np.array([2.0])))
    np.testing.assert_allclose(got[0], expected[0])
    # Integer pixel coordinates are pixel centres: 12.4, 8.6 reads pixel (12, 9).
    np.testing.assert_allclose(got[5], expected[0])
    assert np.isnan(got[1:5]).all()   # invalid depth, zero depth, out of frame, unannotated


def test_landmark_3d_positions_without_pose_is_missing():
    from wrap3d.metrics.stability import landmark_3d_positions

    got = landmark_3d_positions(np.ones((16, 20)), None, K, np.array([[1.0, 1.0]]))
    assert got.shape == (1, 3) and np.isnan(got).all()


def test_stability_rigid_zero():
    from wrap3d.metrics.stability import geometry_stability

    p = np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.0, 0.2, 1.1]])
    r = geometry_stability({t: p.copy() for t in range(5)}, diameter=0.2)
    assert r["median_std_frac"] == 0.0
    assert r["n_landmarks"] == 3


def test_stability_std_fraction_and_missing_observations():
    from wrap3d.metrics.stability import geometry_stability

    base = np.zeros((3, 3))
    frames = {}
    for t in range(4):
        p = base.copy()
        p[0, 0] = 0.01 * (-1) ** t        # landmark 0 jitters +-0.01 along x: std 0.01
        p[1, 2] = 0.03 * (-1) ** t        # landmark 1 jitters +-0.03 along z: std 0.03
        p[2] = np.nan if t else 0.0       # landmark 2 seen once: excluded, never NaN-poisons
        frames[t] = p
    frames[4] = np.full((3, 3), np.nan)   # a frame with no valid depth at any landmark
    r = geometry_stability(frames, diameter=0.5)
    assert r["median_std_frac"] == pytest.approx(np.median([0.01, 0.03]) / 0.5)
    assert r["n_landmarks"] == 2


def test_stability_without_repeated_observations_is_nan():
    from wrap3d.metrics.stability import geometry_stability

    r = geometry_stability({0: np.zeros((2, 3))}, diameter=1.0)
    assert np.isnan(r["median_std_frac"]) and r["n_landmarks"] == 0
    assert np.isnan(geometry_stability({}, diameter=1.0)["median_std_frac"])


# --- symmetry axis ----------------------------------------------------------------------

def test_swing_twist_pure_twist():
    from wrap3d.metrics.symmetry import swing_twist

    twist, swing = swing_twist(_rot([0, 1, 0], 10), [0, 1, 0])
    assert twist == pytest.approx(10.0, abs=1e-9) and swing == pytest.approx(0.0, abs=1e-6)
    # The axis need not be unit length; twist is a magnitude.
    twist, swing = swing_twist(_rot([0, 1, 0], -10), [0, 3, 0])
    assert twist == pytest.approx(10.0, abs=1e-9) and swing == pytest.approx(0.0, abs=1e-6)


def test_swing_twist_pure_swing_and_composition():
    from wrap3d.metrics.symmetry import swing_twist

    twist, swing = swing_twist(_rot([1, 0, 0], 25), [0, 1, 0])
    assert twist == pytest.approx(0.0, abs=1e-6) and swing == pytest.approx(25.0)
    R = _rot([0, 0, 1], 20) @ _rot([0, 1, 0], 35)   # swing after twist
    twist, swing = swing_twist(R, [0, 1, 0])
    assert twist == pytest.approx(35.0) and swing == pytest.approx(20.0)
    twist, swing = swing_twist(_rot([0, 1, 0], 170), [0, 1, 0])
    assert twist == pytest.approx(170.0) and swing == pytest.approx(0.0, abs=1e-6)


def test_pose_errors_axis_maps_axis_through_first_gt_pose():
    """A method that misses rotation about the object's symmetry axis shows pure twist.

    The object axis is y in the GT object frame, but the first GT pose tilts it in the
    camera, so scoring with the unmapped axis would report the error as swing.
    """
    from wrap3d.metrics.symmetry import pose_errors_axis

    R0 = _rot([1, 0, 0], 70) @ _rot([0, 0, 1], 40)
    T_gt = [make_pose(R0 @ _rot([0, 1, 0], 8.0 * t), [0.0, 0.0, 1.0]) for t in range(5)]
    T_est = [make_pose(np.eye(3), [0.0, 0.0, 0.7])] * 4 + [None]
    e = pose_errors_axis(T_est, T_gt, [0, 2, 0])
    np.testing.assert_allclose(e["twist_deg"][:4], [0.0, 8.0, 16.0, 24.0], atol=1e-6)
    np.testing.assert_allclose(e["swing_deg"][:4], 0.0, atol=1e-6)
    assert np.isnan(e["twist_deg"][4]) and np.isnan(e["swing_deg"][4])


def test_pose_errors_axis_uninitialized_is_nan():
    from wrap3d.metrics.symmetry import pose_errors_axis

    e = pose_errors_axis([None, np.eye(4)], [np.eye(4), np.eye(4)], [0, 1, 0])
    assert np.isnan(e["twist_deg"]).all() and np.isnan(e["swing_deg"]).all()


# --- reappearance -----------------------------------------------------------------------

def _landmarks(tracks, n_frames):
    lms = [Landmark(i, min(t for t, e in tr.items() if e[2] == "visible"), tr)
           for i, tr in enumerate(tracks)]
    return LandmarkSet(clip_id="synthetic/reappear", clip_identity={}, source="synthetic",
                       strength="exact", annotator="test", target={},
                       frames=list(range(n_frames)), landmarks=lms)


def _track(n, hidden, state="occluded"):
    return {t: (5.0, 5.0, state if t in hidden else "visible") for t in range(n)}


def test_reappearance_events():
    from wrap3d.metrics.reappearance import reappearance

    n = 40
    # Landmark 0: hidden 2..13 (12 frames), returns at 14 with slip 0.4, 0.3, 0.2, 0.05...
    # Landmark 1: hidden 2..10 (9 frames): too short to count.
    lms = _landmarks([_track(n, set(range(2, 14))),
                      _track(n, set(range(2, 11)), "out_of_frame")], n)
    slip = {(0, t): 0.0 for t in range(1, n)}
    slip.update({(0, 14): 0.4, (0, 15): 0.3, (0, 16): 0.2, (0, 17): 0.05, (0, 18): 0.05})
    slip.update({(1, t): 0.5 for t in range(1, n)})
    r = reappearance(lms, slip)
    assert r["n_events"] == 1
    assert r["recovery_frames_median"] == 3                      # 17 - 14
    assert r["reappear_err_median"] == pytest.approx(np.mean([0.4, 0.3, 0.2, 0.05, 0.05]))
    assert r["frac_not_recovered"] == 0.0


def test_reappearance_not_recovered_and_missing_samples():
    from wrap3d.metrics.reappearance import reappearance

    n = 60
    lms = _landmarks([_track(n, set(range(1, 12))), _track(n, set(range(3, 20)))], n)
    slip = {(0, t): 0.3 for t in range(1, n)}          # never below 0.1: not recovered
    slip.update({(1, t): 0.0 for t in range(1, n)})
    slip.update({(1, 20): None, (1, 21): None})        # missing samples after return
    slip.update({(1, 22): 0.02})
    r = reappearance(lms, slip)
    assert r["n_events"] == 2
    assert r["frac_not_recovered"] == 0.5
    assert r["recovery_frames_median"] == 2             # landmark 1 recovers at 22 - 20
    # Landmark 1's window (20..24) has three finite slips: 0.02, 0.0, 0.0.
    assert r["reappear_err_median"] == pytest.approx(np.median([0.3, 0.02 / 3]))


def test_reappearance_recovery_beyond_horizon_and_unannotated_gaps():
    from wrap3d.metrics.reappearance import reappearance

    n = 60
    # Landmark 0 recovers 31 frames after return (beyond the 30-frame horizon).
    # Landmark 1 has a 15-frame stretch with no annotations at all: not a hidden stretch.
    tr1 = {t: (5.0, 5.0, "visible") for t in range(n) if not 5 <= t < 20}
    lms = _landmarks([_track(n, set(range(1, 12))), tr1], n)
    slip = {(0, t): 0.3 for t in range(1, n)}
    slip[(0, 12 + 31)] = 0.0
    slip.update({(1, t): 0.0 for t in tr1 if t})
    r = reappearance(lms, slip)
    assert r["n_events"] == 1 and r["frac_not_recovered"] == 1.0
    assert np.isnan(r["recovery_frames_median"])


def test_reappearance_without_events():
    from wrap3d.metrics.reappearance import reappearance

    r = reappearance(_landmarks([_track(20, set())], 20), {})
    assert r["n_events"] == 0
    assert np.isnan(r["reappear_err_median"]) and np.isnan(r["frac_not_recovered"])


# --- update discontinuity ---------------------------------------------------------------

def test_discontinuity_splits_frames():
    from wrap3d.metrics.discontinuity import update_discontinuity

    err = np.array([0.0, 0.1, 0.1, 0.3, 0.3, np.nan, 0.5, 0.5, 0.52])
    events = {3: ["async_integrated:depth_keyframe@0"], 4: ["keyframe_added"],
              7: ["async_discarded:lost", "async_integrated:bundle@2"], 8: []}
    r = update_discontinuity(err, events)
    # Rises > 0.05 at t = 1, 3 and 6 (across the NaN, as jump_count does).
    assert r == {"jumps_on_update_frames": 1, "jumps_other_frames": 2, "n_update_frames": 2}
    assert r["jumps_on_update_frames"] + r["jumps_other_frames"] == jump_count(err)["count"]
    assert update_discontinuity(err, events, threshold=0.15)["jumps_other_frames"] == 1


def test_discontinuity_counts_update_frames_outside_scored_series():
    from wrap3d.metrics.discontinuity import update_discontinuity

    r = update_discontinuity(np.full(4, np.nan), {2: ["async_integrated:bundle@0"]})
    assert r == {"jumps_on_update_frames": 0, "jumps_other_frames": 0, "n_update_frames": 1}


# --- budget -----------------------------------------------------------------------------

def test_budget():
    from wrap3d.metrics.budget import compute_budget

    r = compute_budget([1.0, 2.0, 3.0, 4.0], [10.0, 0.0, 0.0, 5.0], 4)
    assert r["ms_per_100_frames"] == pytest.approx((10 + 15) * 100 / 4)
    assert r["foreground_ms_total"] == pytest.approx(10.0)
    assert r["job_ms_total"] == pytest.approx(15.0)
    # Job time may be given as a total; missing foreground samples are skipped.
    r = compute_budget([1.0, None, 3.0], 6.0, 5)
    assert r["ms_per_100_frames"] == pytest.approx(10 * 100 / 5)
    assert np.isnan(compute_budget([], 0.0, 0)["ms_per_100_frames"])


# --- shared trigger rule ----------------------------------------------------------------

def test_reproj_rising():
    from wrap3d.metrics.reprojection import reproj_rising

    flat = [1.0] * 10
    assert reproj_rising(flat + [1.6], window=10, rise=0.5)
    assert not reproj_rising(flat + [1.5], window=10, rise=0.5)   # needs strictly above +50%
    assert not reproj_rising(flat[:9] + [1.6], window=10, rise=0.5)   # too little history
    # Only the last `window` finite values before the current one form the baseline.
    assert reproj_rising([9.0] * 5 + [1.0, np.nan] * 10 + [1.6], window=10, rise=0.5)
    assert not reproj_rising(flat + [np.nan], window=10, rise=0.5)
    assert not reproj_rising([], window=10, rise=0.5)


# --- runner integration (K35) -----------------------------------------------------------

def _cfg(**kw):
    base = dict(experiment="a9", mask_source="gt", landmark_source="synthetic",
                write_videos=False)
    base.update(kw)
    return RunConfig(**base)


def _load(run_dir):
    metrics = json.loads((run_dir / "metrics.json").read_text())
    lines = (run_dir / "per_frame.jsonl").read_text().splitlines()
    return metrics, [json.loads(line) for line in lines], lines


class _GTPose:
    """Ground-truth uv and pose; optionally the GT depth as fresh per-frame depth (aux),
    scaled by 1 +- ``depth_jitter`` on alternate frames."""

    name = "gt_pose"
    needs_K = True

    def __init__(self, with_depth=True, freeze_pose=False, events=None, depth_jitter=0.0):
        self.with_depth = with_depth
        self.depth_jitter = depth_jitter
        self.freeze_pose = freeze_pose
        self.events = events or {}

    def initialize(self, init):
        self.init = init
        self.gt = init.controls["gt_frame"]

    def update(self, frame, mask, timestamp):
        t = self.init.frame_index(timestamp)
        f = self.gt(t)
        valid = np.asarray(mask, bool) & f.visible & np.isfinite(f.uv_ref).all(-1)
        uv = np.where(valid[..., None], f.uv_ref, np.float32(np.nan)).astype(np.float32)
        pose = self.gt(0).T_cam_obj if self.freeze_pose else f.T_cam_obj
        out = WrapOutput(uv=uv, valid=valid, obj_xyz=f.obj_xyz, pose=pose)
        if self.with_depth:
            out.aux["depth"] = np.asarray(f.depth, float) * (1 + self.depth_jitter * (-1) ** t)
        out.events = list(self.events.get(t, []))
        return out


def test_runner_stability_symmetry_budget_with_inputs(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    events = {4: ["async_integrated:depth_keyframe@0"], 7: ["async_integrated:bundle@3"]}
    run_dir = run_offline(clip, _GTPose(events=events),
                          _cfg(controls={"gt_frame": clip.dense_gt.frame}), out_root=tmp_path)
    metrics, rows, lines = _load(run_dir)

    stab = metrics["geometry_stability"]
    assert stab["n_landmarks"] > 0
    assert stab["median_std_frac"] < 0.01        # GT depth and pose: a rigid landmark cloud
    assert stab["diameter_source"].startswith("dense_gt")

    sym = metrics["symmetry_axis"]
    assert sym["twist_deg_median"] < 1e-6 and sym["swing_deg_median"] < 1e-6
    np.testing.assert_allclose(sym["axis_obj"], [0, 1, 0])

    disc = metrics["update_discontinuity"]
    assert disc["n_update_frames"] == 2
    assert disc["jumps_on_update_frames"] + disc["jumps_other_frames"] == metrics["jumps"]["count"]

    budget = metrics["budget"]
    fg = sum(r["foreground_ms"] for r in rows)
    job = sum(r["job_ms"] for r in rows)
    assert budget["ms_per_100_frames"] == pytest.approx((fg + job) * 100 / clip.n_frames)

    # Plan 1 keys are untouched; per-frame rows stay small and never carry aux depth.
    for key in ("slip", "coverage", "jumps", "pose", "timing_ms", "startup_ms"):
        assert key in metrics
    assert [r["events"] for r in rows if r["events"]] == list(events.values())
    assert all("aux" not in r and "depth" not in r for r in rows)
    assert max(len(line) for line in lines) < 2000


def test_runner_stability_grows_with_depth_jitter(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    run_dir = run_offline(clip, _GTPose(depth_jitter=0.05),
                          _cfg(controls={"gt_frame": clip.dense_gt.frame}), out_root=tmp_path)
    metrics, _, _ = _load(run_dir)
    stab = metrics["geometry_stability"]
    # +-5% depth moves each landmark ~5% of its camera distance along the ray.
    assert stab["median_std_frac"] > 0.05
    assert stab["n_frames"] == clip.n_frames


def test_runner_stability_without_dense_gt_uses_frame0_extent(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    gt_frame = clip.dense_gt.frame
    run_dir = run_offline(dataclasses.replace(clip, dense_gt=None), _GTPose(),
                          _cfg(controls={"gt_frame": gt_frame}), out_root=tmp_path)
    metrics, _, _ = _load(run_dir)
    stab = metrics["geometry_stability"]
    assert stab["diameter_source"].startswith("frame-0 valid obj_xyz")
    # The visible half of the cylinder at frame 0 spans less than its full diameter.
    assert 0 < stab["diameter"] <= clip.dense_gt.diameter
    assert stab["median_std_frac"] < 0.02
    assert metrics["symmetry_axis"] is None           # no GT poses to compare against


def test_runner_symmetry_reports_missed_twist(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    run_dir = run_offline(clip, _GTPose(with_depth=False, freeze_pose=True),
                          _cfg(controls={"gt_frame": clip.dense_gt.frame}), out_root=tmp_path)
    metrics, _, _ = _load(run_dir)
    sym = metrics["symmetry_axis"]
    # The turntable spins 60 deg about the cylinder's axis; a frozen pose misses all of it.
    assert sym["twist_deg_median"] == pytest.approx(metrics["pose"]["rot_deg_median"], abs=1e-6)
    assert sym["twist_deg_p95"] > 45.0
    assert sym["swing_deg_median"] < 1e-6
    assert metrics["geometry_stability"] is None      # no fresh depth was supplied


def test_runner_skips_metrics_without_inputs(tiny_scene, tmp_path):
    clip = tiny_scene("asymmetric", "turntable")      # no symmetry axis in clip.meta
    run_dir = run_offline(clip, _GTPose(with_depth=False),
                          _cfg(controls={"gt_frame": clip.dense_gt.frame}), out_root=tmp_path)
    metrics, _, _ = _load(run_dir)
    assert metrics["symmetry_axis"] is None and metrics["geometry_stability"] is None
    assert metrics["update_discontinuity"]["n_update_frames"] == 0
    assert metrics["budget"]["ms_per_100_frames"] > 0

    # No landmarks and no dense GT: nothing to score jumps or reappearance against.
    bare = dataclasses.replace(clip, dense_gt=None, landmarks={})
    run_dir = run_offline(bare, _UvOnly(), _cfg(landmark_source=None), out_root=tmp_path)
    metrics, _, _ = _load(run_dir)
    for key in ("geometry_stability", "symmetry_axis", "reappearance", "update_discontinuity"):
        assert metrics[key] is None
    assert metrics["budget"] is not None


class _UvOnly:
    """Constant uv inside the mask, shifted by ``shift`` tiles on chosen frames."""

    name = "uv_only"
    needs_K = False

    def __init__(self, shift=None):
        self.shift = shift or {}

    def initialize(self, init):
        self.init = init

    def update(self, frame, mask, timestamp):
        t = self.init.frame_index(timestamp)
        valid = np.asarray(mask, bool)
        uv = np.full(valid.shape + (2,), self.shift.get(t, 0.0), np.float32)
        return WrapOutput(uv=np.where(valid[..., None], uv, np.float32(np.nan)), valid=valid)


def test_runner_reappearance_from_landmark_slip(tmp_path):
    n = 30
    hidden = set(range(2, 14))
    track = {t: (4.0, 4.0, "occluded" if t in hidden else "visible") for t in range(n)}
    clip = Clip(id="synthetic/a9_reappear", frames=[np.full((8, 8, 3), 90, np.uint8)] * n,
                timestamps=np.arange(n) / 30.0, K=None, masks={"gt": [np.ones((8, 8), bool)] * n},
                meta={"scene_type": "indoor"})
    clip.landmarks["synthetic"] = LandmarkSet(
        clip_id=clip.id, clip_identity={}, source="synthetic", strength="exact",
        annotator="test", target={}, frames=list(range(n)), landmarks=[Landmark(0, 0, track)])
    method = _UvOnly(shift={14: 0.5, 15: 0.3, 16: 0.05})
    run_dir = run_offline(clip, method, _cfg(), out_root=tmp_path)
    metrics, _, _ = _load(run_dir)
    rep = metrics["reappearance"]
    assert rep["n_events"] == 1
    assert rep["recovery_frames_median"] == 2
    # Slip is |(s, s)| = s * sqrt(2) on the shifted frames, 0 after.
    assert rep["reappear_err_median"] == pytest.approx(np.sqrt(2) * (0.5 + 0.3 + 0.05) / 5)
    assert rep["frac_not_recovered"] == 0.0
    assert metrics["geometry_stability"] is None and metrics["symmetry_axis"] is None
