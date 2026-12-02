from __future__ import annotations

import json

import numpy as np
from scipy.spatial.transform import Rotation

from wrap3d.async_worker import Job, JobResult
from wrap3d.camera import Intrinsics, invert_pose, make_pose, project, transform
from wrap3d.keyframes import Keyframe, KeyframeStore
from wrap3d.mesh import Mesh
from wrap3d.methods.ba_tracker import (BATracker, BundleUpdate, _FrameTracks,
                                       offline_full_ba)
from wrap3d.methods.base import WrapOutput
from wrap3d.bundle import BAResult


def _window_tracker(condition="joint", *, time_cap_ms=5000.0):
    tracker = BATracker(condition=condition, W=5, every=1, time_cap_ms=time_cap_ms,
                        depth_source="gt_mesh")
    K = Intrinsics(720, 715, 319.5, 239.5, 640, 480)
    tracker._K = K
    tracker._Kmat = K.matrix()
    tracker._pose_history = {}
    tracker._frame_tracks = {}
    tracker._point_registry = {}
    tracker._bundle_landmarks = 0
    tracker._bundle_submitted = 0
    tracker._mesh = Mesh(
        np.asarray([[-0.5, -0.4, 2.0], [0.5, -0.4, 2.0], [0.0, 0.5, 2.1]]),
        np.asarray([[0, 1, 2]]),
        {"uv_ref": np.asarray([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]])},
    )
    tracker.worker = type("Worker", (), {"generation": 0, "lost_since": None})()
    tracker.keyframes = KeyframeStore()
    tracker.keyframes.add(Keyframe(0, np.eye(4), np.zeros((0, 2)), np.zeros((0, 128)),
                                   np.zeros(0, int), np.zeros((0, 3)),
                                   np.zeros((1, 1), bool)))
    return tracker


def _seed_long_turntable_window(tracker):
    rng = np.random.default_rng(71)
    points = {
        i: np.asarray([rng.uniform(-0.42, 0.42), rng.uniform(-0.3, 0.3),
                       rng.uniform(1.65, 2.35)])
        for i in range(100)
    }
    true_poses, estimated_poses = {}, {}
    for frame in range(10):
        true = make_pose(Rotation.from_euler("y", frame * 2.2, degrees=True).as_matrix(),
                         [0.012 * frame, 0.001 * frame, 0.002 * frame])
        true_poses[frame] = true
        bias = Rotation.from_euler("xyz", [0.08 * frame, -0.18 * frame, 0.12 * frame],
                                   degrees=True).as_matrix()
        estimated_poses[frame] = make_pose(bias @ true[:3, :3],
                                           true[:3, 3] + [0.001 * frame, -0.0015 * frame,
                                                          0.0007 * frame])
        camera_points = transform(true, np.stack(list(points.values())))
        pixels = project(tracker._K, camera_points)
        ids = np.asarray(list(points), dtype=np.int64)
        heldout = ids % 5 == 1
        tracker._frame_tracks[frame] = _FrameTracks(ids, pixels.astype(float), heldout)
        tracker.keyframes.add(Keyframe(frame, estimated_poses[frame], np.zeros((0, 2)),
                                       np.zeros((0, 128)), np.zeros(0, int),
                                       np.zeros((0, 3)), np.zeros((1, 1), bool)))
    tracker._pose_history = estimated_poses
    tracker._point_registry = {key: value.copy() for key, value in points.items()}
    tracker._bundle_landmarks = len(points)
    return true_poses, points


def _job_result(tracker, update, *, source_frame=1):
    old_pose = np.eye(4)
    job = Job("bundle", source_frame, 0.0, old_pose, 0, lambda: update)
    return JobResult(job, update, 1.0, 2)


def test_joint_reduces_drift_long_turntable():
    tracker = _window_tracker("joint")
    truth, _ = _seed_long_turntable_window(tracker)

    payload = tracker._build_problem(source_frame=8, current_frame=9)
    assert payload is not None
    update = tracker._solve_payload(payload)

    before = Rotation.from_matrix(
        tracker._pose_history[9][:3, :3] @ truth[9][:3, :3].T).magnitude()
    after = Rotation.from_matrix(
        update.result.poses[9][:3, :3] @ truth[9][:3, :3].T).magnitude()
    assert after < before


def test_bundle_gauge_uses_landmark_nearest_median_frame0_depth():
    tracker = _window_tracker("joint")
    _seed_long_turntable_window(tracker)
    tracker._point_registry[0][2] = 5.0  # valid, but an atypical depth outlier

    payload = tracker._build_problem(source_frame=8, current_frame=9)

    candidates = [i for i in tracker._point_registry if i % 5 != 1]
    depths = {i: float(tracker._point_registry[i][2]) for i in candidates}
    median = float(np.median(list(depths.values())))
    expected = min(candidates, key=lambda i: (abs(depths[i] - median), i))
    assert payload is not None
    assert payload.problem.gauge_landmark == expected


def test_pose_window_changes_display_pose():
    tracker = _window_tracker("pose_window")
    old = make_pose(np.eye(3), [0.1, 0.0, 0.0])
    new = make_pose(Rotation.from_euler("z", 2, degrees=True).as_matrix(),
                    [0.12, 0.01, 0.0])
    now = make_pose(Rotation.from_euler("y", 8, degrees=True).as_matrix(),
                    [0.2, 0.0, 0.1])
    tracker.pose = now.copy()
    tracker._pose_history[1] = old.copy()
    ba = BAResult({1: new}, {}, 2.0, 0.5, 12, 10.0, "converged", tracker._K)
    update = BundleUpdate(1, old, ba, {}, 1.0, 1.0)
    out = WrapOutput(np.zeros((1, 1, 2), np.float32), np.ones((1, 1), bool), pose=now.copy())

    changed = tracker._integrate_bundle(_job_result(tracker, update), out)

    expected = now @ invert_pose(old) @ new
    assert changed
    np.testing.assert_allclose(out.pose, expected, atol=1e-10)
    assert "async_integrated:bundle@1" in out.events


def test_uv_ref_preserved_after_vertex_update():
    tracker = _window_tracker("joint")
    old_point = np.asarray([0.0, 0.0, 2.0])
    new_point = np.asarray([0.015, -0.004, 2.01])
    tracker._point_registry = {7: old_point.copy()}
    ba = BAResult({1: np.eye(4)}, {7: new_point}, 2.0, 0.5, 12, 10.0,
                  "converged", tracker._K)
    update = BundleUpdate(1, np.eye(4), ba, {7: old_point.copy()}, 1.0, 1.0)
    out = WrapOutput(np.zeros((1, 1, 2), np.float32), np.ones((1, 1), bool), pose=np.eye(4))
    uv_ref = tracker._mesh.attributes["uv_ref"].copy()
    old_vertices = tracker._mesh.vertices.copy()

    tracker._integrate_bundle(_job_result(tracker, update), out)

    np.testing.assert_array_equal(tracker._mesh.attributes["uv_ref"], uv_ref)
    assert not np.array_equal(tracker._mesh.vertices, old_vertices)


def test_ba_rejected_on_heldout_increase():
    tracker = _window_tracker("pose_window")
    old = np.eye(4)
    new = make_pose(Rotation.from_euler("x", 5, degrees=True).as_matrix(), [0.2, 0, 0])
    ba = BAResult({1: new}, {}, 2.0, 0.5, 12, 10.0, "converged", tracker._K)
    update = BundleUpdate(1, old, ba, {}, 1.0, 2.01)
    out = WrapOutput(np.zeros((1, 1, 2), np.float32), np.ones((1, 1), bool), pose=np.eye(4))

    changed = tracker._integrate_bundle(_job_result(tracker, update), out)

    assert not changed
    assert "ba_rejected" in out.events
    np.testing.assert_array_equal(out.pose, np.eye(4))


def test_ba_rejected_when_heldout_point_goes_behind_camera():
    tracker = _window_tracker("pose_window")
    ba = BAResult({1: np.eye(4)}, {}, 2.0, 0.5, 12, 10.0,
                  "converged", tracker._K)
    update = BundleUpdate(1, np.eye(4), ba, {}, 0.2, float("inf"))
    out = WrapOutput(np.zeros((1, 1, 2), np.float32), np.ones((1, 1), bool), pose=np.eye(4))

    changed = tracker._integrate_bundle(_job_result(tracker, update), out)

    assert not changed
    assert "ba_rejected" in out.events


def test_offline_full_ba_writes_separate_reference_run(tmp_path):
    tracker = _window_tracker("none")
    _seed_long_turntable_window(tracker)
    source = tmp_path / "exp6" / "synthetic__tiny" / tracker.name / "run-source"
    source.mkdir(parents=True)
    (source / "run.json").write_text(json.dumps({
        "status": "complete", "run_id": "run-source", "clip_id": "synthetic/tiny",
        "method": tracker.name, "config": {"experiment": "exp6"},
    }))
    tracker.export_run_artifacts(source)

    reference = offline_full_ba(source)

    assert reference != source
    assert (reference / "offline_ba.npz").is_file()
    metadata = json.loads((reference / "run.json").read_text())
    assert metadata["label"] == "offline reference, not live"
    assert metadata["source_run_id"] == "run-source"
    assert metadata["run_id"] == reference.name
