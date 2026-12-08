from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from wrap3d.async_worker import DeferredWorker, Job, JobResult, WorkerAdapter
from wrap3d.camera import (Intrinsics, invert_pose, make_pose, project, rotation_angle_deg,
                           transform)
from wrap3d.data.synthetic import load_synthetic
from wrap3d.keyframes import Keyframe, KeyframeStore
from wrap3d.mesh import Mesh, attach_obj_ref, make_plane
from wrap3d.methods import memory as memory_mod
from wrap3d.methods.ba_tracker import (BATracker, BundleUpdate, _BundleCall, _BundlePayload,
                                       _FrameTracks, offline_full_ba)
from wrap3d.methods.base import WrapOutput
from wrap3d.methods.memory import MemoryMethod, _new_surface_mesh
from wrap3d.bundle import BAResult
from wrap3d.registration import RegResult
from wrap3d.runner.offline import RunConfig, build_init, run_offline
from wrap3d.synthetic.config import tiny_config
from wrap3d.synthetic.generate import generate_scene

CATALOG = Path(__file__).parents[1] / "data" / "synthetic"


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
    tracker._mesh = attach_obj_ref(Mesh(
        np.asarray([[-0.5, -0.4, 2.0], [0.5, -0.4, 2.0], [0.0, 0.5, 2.1]]),
        np.asarray([[0, 1, 2]]),
        {"uv_ref": np.asarray([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]])},
    ))
    tracker._set_reference_geometry()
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


def _job_result(tracker, update, *, launch_frame=2, payload_source=None, generation=0):
    """A finished bundle job launched at ``launch_frame`` that solved ``payload_source``."""
    del tracker
    source = update.source_frame if payload_source is None else payload_source
    payload = _BundlePayload(source, update.source_pose, None, {}, [])
    job = Job("bundle", launch_frame, launch_frame / 30, np.eye(4), generation,
              _BundleCall(payload, lambda _payload: update))
    return JobResult(job, update, 1.0, launch_frame + 5)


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
        "K": {"fx": 720, "fy": 715, "cx": 319.5, "cy": 239.5, "width": 640, "height": 480,
              "source": "dataset", "note": "synthetic scene"},
        "K_source": "dataset", "seed": 3, "mask_source": "gt", "landmark_source": "synthetic",
        "landmark_strength": "exact", "device": "mps", "git_commit": "source-sha",
        "git_dirty": False, "versions": {"numpy": "x"},
    }))
    tracker.export_run_artifacts(source)

    reference = offline_full_ba(source)

    assert reference != source
    assert (reference / "offline_ba.npz").is_file()
    metadata = json.loads((reference / "run.json").read_text())
    assert metadata["label"] == "offline reference, not live"
    assert metadata["source_run_id"] == "run-source"
    assert metadata["run_id"] == reference.name
    # Plan 1 provenance: inputs from the source run, plus the solve's own commit/device.
    assert metadata["K_source"] == metadata["K"]["source"] == "dataset"
    assert (metadata["seed"], metadata["mask_source"], metadata["landmark_source"],
            metadata["landmark_strength"]) == (3, "gt", "synthetic", "exact")
    assert metadata["device"] == "cpu" and metadata["source_device"] == "mps"
    assert metadata["source_git_commit"] == "source-sha"
    assert metadata["git_commit"] != "source-sha" and "git_dirty" in metadata
    assert metadata["versions"]["numpy"] == np.__version__


# --- construction (I4, method name format) ------------------------------------------

def test_method_name_format():
    assert BATracker("none").name == "ba_none_W5_e1_c50_wd0.0"
    assert (BATracker("joint", W=3, every=2, time_cap_ms=20, w_d=0.1).name
            == "ba_joint_W3_e2_c20_wd0.1")
    assert BATracker("pose_window", W=3, time_cap_ms=200).name == "ba_pose_window_W3_e1_c200_wd0.0"
    assert BATracker("joint", time_cap_ms=12.5, w_d=1).name == "ba_joint_W5_e1_c12.5_wd1.0"
    sweep = [BATracker(c, W=W, every=e, time_cap_ms=cap, w_d=wd).name
             for c, wds in (("pose_window", (0.0,)), ("joint", (0.0, 0.1, 1.0)))
             for W in (3, 5) for e in (1, 2) for cap in (20, 50, 200) for wd in wds]
    assert len(set(sweep)) == len(sweep) == 48


@pytest.mark.parametrize("condition", ["none", "pose_window"])
def test_depth_prior_only_for_joint(condition):
    with pytest.raises(ValueError, match="w_d"):
        BATracker(condition, w_d=0.1)
    BATracker(condition, w_d=0.0)
    BATracker("joint", w_d=0.1)


# --- problem assembly ---------------------------------------------------------------

def test_heldout_landmarks_absent_from_problem_observations():
    tracker = _window_tracker("joint")
    _seed_long_turntable_window(tracker)

    payload = tracker._build_problem(source_frame=8, current_frame=9)

    assert payload is not None
    heldout_ids = {i for i in tracker._point_registry if i % 5 == 1}
    observed = {row[1] for row in payload.problem.observations}
    assert observed and not observed & heldout_ids
    assert payload.heldout_observations
    assert {row[1] for row in payload.heldout_observations} <= heldout_ids


# --- integration: rejection reasons, stale results, clamp, diagonal -------------------

def _bundle(tracker, *, source=1, poses=None, points=None, initial=None,
            before=1.0, after=1.0):
    poses = {source: np.eye(4)} if poses is None else poses
    ba = BAResult(poses, points or {}, 2.0, 0.5, 12, 10.0, "converged", tracker._K)
    return BundleUpdate(source, np.eye(4), ba, initial or {}, before, after)


def _out(pose=np.eye(4)):
    return WrapOutput(np.zeros((1, 1, 2), np.float32), np.ones((1, 1), bool),
                      pose=None if pose is None else pose.copy())


@pytest.mark.parametrize(("case", "reason"), [
    ("source_mismatch", "source_frame_mismatch"),
    ("no_pose", "no_display_pose"),
    ("heldout", "heldout_reprojection_grew_over_2x"),
    ("heldout_behind", "heldout_reprojection_grew_over_2x"),
    ("source_unsolved", "source_pose_not_solved"),
])
def test_every_ba_rejection_records_reason(case, reason):
    tracker = _window_tracker("pose_window")
    update = _bundle(tracker, poses={3: np.eye(4)} if case == "source_unsolved" else None,
                     after={"heldout": 2.01, "heldout_behind": float("inf")}.get(case, 1.0))
    out = _out(None if case == "no_pose" else np.eye(4))
    result = _job_result(tracker, update,
                         payload_source=4 if case == "source_mismatch" else None)

    changed = tracker._integrate_bundle(result, out)

    assert not changed
    assert out.events == ["ba_rejected"]
    assert out.diagnostics["ba"]["reason"] == reason
    assert out.diagnostics["ba"]["source_frame"] == 1


@pytest.mark.parametrize(("before", "after"), [(float("nan"), 1.0), (1.0, float("nan")),
                                               (float("inf"), 3.0)])
def test_unavailable_heldout_is_logged_and_solve_accepted(before, after):
    tracker = _window_tracker("pose_window")
    new = make_pose(Rotation.from_euler("z", 1, degrees=True).as_matrix(), [0.01, 0, 0])
    update = _bundle(tracker, poses={1: new}, before=before, after=after)
    out = _out()

    assert tracker._integrate_bundle(_job_result(tracker, update), out)

    assert "async_integrated:bundle@1" in out.events
    assert out.diagnostics["ba"]["heldout_check"] == "heldout_unavailable"
    np.testing.assert_allclose(out.pose, new, atol=1e-12)


@pytest.mark.parametrize(("generation", "lost_since", "reason"), [(1, None, "generation"),
                                                                  (0, 3, "lost")])
def test_stale_bundle_result_discarded(generation, lost_since, reason):
    tracker = _window_tracker("joint")
    tracker.worker.generation = generation
    tracker.worker.lost_since = lost_since
    new = make_pose(np.eye(3), [0.05, 0, 0])
    update = _bundle(tracker, poses={1: new},
                     points={7: np.asarray([0.01, 0.0, 2.0])},
                     initial={7: np.asarray([0.0, 0.0, 2.0])})
    vertices = tracker._mesh.vertices.copy()
    out = _out()

    changed = tracker._integrate_bundle(_job_result(tracker, update, launch_frame=2), out)

    assert not changed
    assert out.events == [f"async_discarded:{reason}"]
    np.testing.assert_array_equal(out.pose, np.eye(4))
    np.testing.assert_array_equal(tracker._mesh.vertices, vertices)
    assert not tracker._geometry_moved


def test_bundle_launched_after_loss_integrates_despite_older_keyframe():
    """``stale`` compares the launch frame: launched after the loss, a solve of a
    keyframe from before the loss is current and integrates."""
    tracker = _window_tracker("pose_window")
    tracker.worker.lost_since = 5
    update = _bundle(tracker, source=1)   # keyframe 1 is before the loss
    out = _out()

    assert tracker._integrate_bundle(_job_result(tracker, update, launch_frame=6), out)
    assert "async_integrated:bundle@1" in out.events


def test_ba_clamped_at_five_percent_of_frame0_diagonal():
    tracker = _window_tracker("joint")
    diagonal0 = tracker._reference_diagonal
    # A surface extension grows the mesh; σ and the clamp keep the frame-0 diagonal.
    far = Mesh(np.asarray([[3.0, 3.0, 4.0], [4.0, 3.0, 4.0], [3.0, 4.0, 4.0]]),
               np.asarray([[0, 1, 2]]))
    tracker._mesh = Mesh.merged([tracker._mesh, attach_obj_ref(far)])
    assert np.linalg.norm(np.ptp(tracker._mesh.vertices, axis=0)) > 3 * diagonal0
    old = tracker._mesh.vertices.copy()
    initial = {7: np.asarray([0.0, 0.0, 2.0]), 8: np.asarray([3.5, 3.5, 4.0])}
    moved = {7: np.asarray([0.3, 0.0, 2.0]), 8: np.asarray([3.8, 3.5, 4.0])}
    update = _bundle(tracker, points=moved, initial=initial)
    out = _out()

    assert tracker._integrate_bundle(_job_result(tracker, update), out)

    assert "ba_clamped" in out.events
    assert out.diagnostics["ba"]["mesh_clamped"] is True
    shift = np.linalg.norm(tracker._mesh.vertices - old, axis=1)
    np.testing.assert_allclose(shift, 0.05 * diagonal0, rtol=1e-9)
    np.testing.assert_array_equal(tracker._mesh.attributes["obj_ref"], old)


# --- C1: displayed coordinates follow creation-time obj_ref ---------------------------

def _render_tracker():
    tracker = BATracker("joint", W=5, every=1, time_cap_ms=5000.0, depth_source="gt_mesh")
    K = Intrinsics(100, 100, 32, 24, 64, 48)
    tracker._K, tracker._Kmat = K, K.matrix()
    plane = make_plane(0.8, 0.6, n=8)
    plane = Mesh(plane.vertices + [0.0, 0.0, 2.0], plane.faces)
    tracker._mesh = attach_obj_ref(plane)
    tracker._set_reference_geometry()
    tracker._placement, tracker._depth0 = None, None
    tracker._tile_origin, tracker._tile_world = np.zeros(3), 0.25
    tracker._pose_history, tracker._point_registry = {}, {}
    tracker.worker = type("Worker", (), {"generation": 0, "lost_since": None})()
    return tracker


def test_display_obj_xyz_keeps_creation_coordinate_after_vertex_move():
    tracker = _render_tracker()
    mask = np.ones((48, 64), bool)
    pose = np.eye(4)
    before = tracker._render_output(tracker.renderer.render(tracker._mesh, pose, tracker._K),
                                    mask, pose, {})
    np.testing.assert_allclose(before.obj_xyz[24, 32], [0.0, 0.0, 2.0], atol=1e-12)
    # On an unmoved mesh the obj_ref path reproduces the ray-hit output bit for bit.
    reference = dataclasses.replace(before, obj_xyz=before.obj_xyz.copy(),
                                    normals_obj=before.normals_obj.copy())
    tracker._display_reference_coordinates(
        tracker.renderer.render(tracker._mesh, pose, tracker._K), reference, {})
    assert reference.obj_xyz.tobytes() == before.obj_xyz.tobytes()
    assert reference.normals_obj.tobytes() == before.normals_obj.tobytes()

    delta = np.asarray([0.0, 0.0, 0.02])   # under the 5% clamp of the 1.0 m diagonal
    initial = {i: np.asarray(p, float) for i, p in
               enumerate([[-0.2, -0.1, 2.0], [0.2, -0.1, 2.0], [0.0, 0.2, 2.0], [0.1, 0.1, 2.0]])}
    update = _bundle(tracker, points={i: p + delta for i, p in initial.items()},
                     initial=initial)
    out = _out()
    assert tracker._integrate_bundle(_job_result(tracker, update), out)
    np.testing.assert_allclose(tracker._mesh.vertices - tracker._mesh.attributes["obj_ref"],
                               np.broadcast_to(delta, tracker._mesh.vertices.shape), atol=1e-12)

    rendered = tracker.renderer.render(tracker._mesh, pose, tracker._K)
    diag = {}
    after = tracker._render_output(rendered, mask, pose, diag)

    # The ray-hit path moved with the surface; the displayed coordinate did not.
    np.testing.assert_allclose(rendered.obj_xyz[24, 32], [0.0, 0.0, 2.02], atol=1e-12)
    np.testing.assert_allclose(after.obj_xyz[24, 32], before.obj_xyz[24, 32], atol=1e-9)
    valid = after.valid
    assert valid.sum() > 100 and diag["obj_ref_fallback_px"] == 0
    # Every displayed point is its own surface point's creation-time coordinate.
    np.testing.assert_allclose(after.obj_xyz[valid], rendered.obj_xyz[valid] - delta, atol=1e-9)
    np.testing.assert_allclose(np.abs(after.normals_obj[valid]),
                               np.broadcast_to([0.0, 0.0, 1.0], (valid.sum(), 3)), atol=1e-12)


def test_surface_extension_vertices_get_obj_ref():
    K = Intrinsics(100, 100, 15.5, 11.5, 32, 24)
    depth = np.full((24, 32), 2.0)
    uncovered = np.zeros((24, 32), bool)
    uncovered[4:20, 16:30] = True
    pose = make_pose(Rotation.from_euler("y", 10, degrees=True).as_matrix(), [0.05, 0, 0])

    extension, capped = _new_surface_mesh(depth, uncovered, K, pose, np.eye(4), 0)

    assert extension is not None and not capped
    np.testing.assert_array_equal(extension.attributes["obj_ref"], extension.vertices)
    base = attach_obj_ref(make_plane(0.2, 0.2, n=2))
    merged = Mesh.merged([base, extension])
    np.testing.assert_array_equal(merged.attributes["obj_ref"], merged.vertices)


# --- live runs on a tiny synthetic clip (GT depth as the control depth input) ---------

TINY_NOMINAL = {"depth_keyframe": 0.0, "bundle": 34.0}   # bundle released 2 frames after launch


@pytest.fixture(scope="module")
def tiny_long_cylinder(tmp_path_factory):
    config = dataclasses.replace(tiny_config("cylinder", "turntable"), n_frames=24,
                                 name="tiny_cylinder_turntable_24_seed0")
    return load_synthetic(generate_scene(config, tmp_path_factory.mktemp("tiny_ba")))


def _gt_depth_tracker(cls, clip):
    """``cls`` whose update-job depth is the clip's GT depth (a test control)."""
    class GTDepth(cls):
        def initialize(self, init):
            def frame_depth(source, t):
                del source
                return SimpleNamespace(depth=np.asarray(clip.dense_gt.frame(t).depth, float))
            super().initialize(dataclasses.replace(init, frame_depth=frame_depth))
    return GTDepth


def _cfg(clip, nominal):
    return RunConfig(experiment="test", mask_source="gt", landmark_source="synthetic",
                     write_videos=False, nominal_ms=dict(nominal),
                     controls={"gt_depth": clip.dense_gt.frame(0).depth,
                               "gt_depth_kind": "rendered"})


def _drive(clip, method, nominal=TINY_NOMINAL, cfg=None):
    """The offline runner's worker protocol, returning every frame's ``WrapOutput``."""
    init = build_init(clip, method, cfg or _cfg(clip, nominal))
    worker = WorkerAdapter(DeferredWorker(nominal))
    method.worker = worker
    method.initialize(init)
    outs = []
    for t, mask in enumerate(clip.input_masks("gt")):
        worker.prefetch(t, frame_waiting=True)
        out = method.update(clip.frame(t), np.asarray(mask, bool), float(clip.timestamps[t]))
        worker.prefetch(t, frame_waiting=True)
        out.events.extend(worker.drain_events())
        outs.append(out)
    return outs


def _frames_with(outs, prefix):
    return [t for t, out in enumerate(outs) if any(e.startswith(prefix) for e in out.events)]


def test_run_offline_smoke_integrates_bundle_at_launch_plus_delay(tiny_long_cylinder, tmp_path):
    clip = tiny_long_cylinder
    method = _gt_depth_tracker(BATracker, clip)("joint", W=3, every=1, time_cap_ms=200,
                                                 depth_source="gt_depth")
    run_dir = run_offline(clip, method, _cfg(clip, TINY_NOMINAL), out_root=tmp_path)

    run = json.loads((run_dir / "run.json").read_text())
    assert run["status"] == "complete"
    assert run["method_params"]["budget"] == "wall_clock"
    assert run["method_params"]["time_cap_ms"] == 200 and run["method_params"]["nfev_budget"] is None
    rows = [json.loads(line) for line in (run_dir / "per_frame.jsonl").read_text().splitlines()]
    events = [event for row in rows for event in row["events"]]
    assert not [e for e in events if e.startswith("async_error")]
    launches = {row["diagnostics"]["ba_submitted"]["source_frame"]: row["t"]
                for row in rows if "ba_submitted" in row["diagnostics"]}
    integrated = [(row["t"], int(event.split("@")[1])) for row in rows
                  for event in row["events"] if event.startswith("async_integrated:bundle@")]
    assert integrated, events
    delay = math.ceil(TINY_NOMINAL["bundle"] * 30 / 1000)
    for frame, source in integrated:
        assert source in launches and launches[source] > source
        assert frame == launches[source] + delay


@pytest.mark.parametrize(("nominal_ms", "fps"), [(100.0, 30.0), (100.0, 15.0), (34.0, 30.0)])
def test_deferred_bundle_released_from_launch_frame(nominal_ms, fps):
    tracker = _window_tracker("pose_window")
    _seed_long_turntable_window(tracker)
    tracker._init = SimpleNamespace(frame_index=lambda timestamp: int(round(timestamp * fps)))
    tracker.worker = WorkerAdapter(DeferredWorker({"bundle": nominal_ms}, fps=fps))
    keyframe, launch = tracker.keyframes.all()[-2], 9
    assert keyframe.frame == 8
    out = _out()

    tracker._on_keyframe_added(keyframe, None, launch / fps, out)

    assert "bundle_update_started" in out.events
    delay = math.ceil(nominal_ms * fps / 1000)
    assert tracker.worker.poll(launch + delay - 1) == []
    (result,) = tracker.worker.poll(launch + delay)
    assert result.job.src_frame == launch
    integrated = _out(tracker._pose_history[launch])
    assert tracker._integrate_bundle(result, integrated)
    assert "async_integrated:bundle@8" in integrated.events


def _deterministic_registration(monkeypatch):
    """Pin the update job's Open3D ICP, whose parallel reductions vary in the last bits.

    Without this, two runs of the *same* code differ by ~1e-15 at the first surface
    extension, so byte-identity would be untestable. The stub accepts the overlap at
    the identity (fitness 1.0), so extensions still merge into the model.
    """
    def register(src, dst, method, init, max_dist, iters=30):
        del src, dst, method, init, max_dist, iters
        return RegResult(np.eye(4), 1.0, 1.0, 0.0, 1.0, np.empty((0, 2), np.intp), 0.0)
    monkeypatch.setattr(memory_mod, "register", register)
    monkeypatch.setattr(memory_mod, "estimate_normals", lambda cloud, radius: cloud)


def test_none_output_identical_without_obj_ref_path(tiny_long_cylinder, monkeypatch):
    """Q26: the C1 code (obj_ref attributes and display path) leaves ``none`` byte-identical."""
    clip = tiny_long_cylinder
    cls = _gt_depth_tracker(BATracker, clip)
    _deterministic_registration(monkeypatch)
    with_c1 = _drive(clip, cls("none", depth_source="gt_depth"))
    monkeypatch.setattr(memory_mod, "attach_obj_ref", lambda mesh: mesh)
    monkeypatch.setattr(BATracker, "_render_output", MemoryMethod._render_output)
    without_c1 = _drive(clip, cls("none", depth_source="gt_depth"))

    assert _frames_with(with_c1, "surface_extended:")   # the mesh did grow
    assert len(with_c1) == len(without_c1) == clip.n_frames
    for a, b in zip(with_c1, without_c1):
        assert a.events == b.events and a.lost == b.lost
        for name in ("uv", "valid", "obj_xyz", "normals_obj", "pose", "silhouette"):
            x, y = getattr(a, name), getattr(b, name)
            assert (x is None) == (y is None)
            if x is not None:
                assert x.dtype == y.dtype and x.tobytes() == y.tobytes(), name
        assert a.aux.keys() == b.aux.keys()
        for key in a.aux:
            assert a.aux[key].tobytes() == b.aux[key].tobytes(), key


def test_pose_window_correction_lasts_one_frame(tiny_long_cylinder):
    """Q24: the integration frame shows T_now · T_k,old⁻¹ · T_k,new; later frames are PnP."""
    clip = tiny_long_cylinder
    nudge = make_pose(Rotation.from_euler("y", 1.0, degrees=True).as_matrix(), [0.002, 0, 0])

    class Spy(_gt_depth_tracker(BATracker, clip)):
        def update(self, frame, mask, timestamp):
            self.frame_now = self._init.frame_index(timestamp)
            return super().update(frame, mask, timestamp)

        def _refine(self, T, gray, diag):
            self.pnp[self.frame_now] = T.copy()
            return T

        def _solve_payload(self, payload):
            update = super()._solve_payload(payload)
            # A visible correction, so carrying it forward would show.
            update.result.poses[update.source_frame] = (
                update.result.poses[update.source_frame] @ nudge)
            return update

        def _integrate_bundle(self, result, out):
            self.updates[self.frame_now] = result.value
            return super()._integrate_bundle(result, out)

    method = Spy("pose_window", W=3, every=1, time_cap_ms=200, depth_source="gt_depth")
    method.pnp, method.updates = {}, {}
    outs = _drive(clip, method)

    integrated = _frames_with(outs, "async_integrated:bundle@")
    assert integrated
    frame = integrated[0]
    assert frame + 2 < len(outs)
    update = method.updates[frame]
    correction = invert_pose(update.source_pose) @ update.result.poses[update.source_frame]
    np.testing.assert_allclose(outs[frame].pose, method.pnp[frame] @ correction, atol=1e-12)
    assert rotation_angle_deg(outs[frame].pose[:3, :3].T @ method.pnp[frame][:3, :3]) > 0.5
    for later in (frame + 1, frame + 2):
        assert not _frames_with([outs[later]], "async_integrated:bundle@")
        np.testing.assert_array_equal(outs[later].pose, method.pnp[later])


# --- 640x480 catalog gate (Q3 / R20) --------------------------------------------------

def _catalog_clip(name):
    if not (CATALOG / name / "scene.json").is_file():
        pytest.skip(f"catalog clip data/synthetic/{name} not generated")
    return load_synthetic(CATALOG / name)


def _last_frame_rotation_error(clip, outs):
    t = max(i for i, out in enumerate(outs) if not out.lost and out.pose is not None)
    T0, Tt = clip.dense_gt.frame(0).T_cam_obj, clip.dense_gt.frame(t).T_cam_obj
    truth = (Tt @ invert_pose(T0))[:3, :3]
    return t, rotation_angle_deg(outs[t].pose[:3, :3].T @ truth)


@pytest.mark.slow
def test_joint_reduces_last_frame_drift_long_turntable_catalog():
    """Brief gate on the 300-frame 640x480 turntable with Experiment 6's real inputs.

    Depth Pro frame-0 shape and DA-V2 update depth, as ``run_exp6`` uses (local
    checkpoints; per-frame depth is cached under ``data/cache``). The time cap is
    lifted so ``max_nfev`` binds: the swept 20-200 ms caps stop the solver on wall
    time, which makes the joint result depend on host load. With ground-truth depth
    as the shape the comparison is not meaningful: the model is already exact, so
    joint updates can only move it away from the truth.
    """
    clip = _catalog_clip("cylinder_turntable_long_seed0")
    assert clip.frame(0).shape[:2] == (480, 640) and clip.n_frames == 300
    cfg = RunConfig(experiment="test", mask_source="gt", landmark_source="synthetic",
                    write_videos=False, depth_source="depthpro")
    nominal = {}   # the 5-frame default release delay
    none = _drive(clip, BATracker("none", W=5, every=1, depth_source="depthpro"), nominal, cfg)
    joint = _drive(clip, BATracker("joint", W=5, every=1, time_cap_ms=1e5,
                                   depth_source="depthpro"), nominal, cfg)

    assert _frames_with(joint, "async_integrated:bundle@")
    t_none, err_none = _last_frame_rotation_error(clip, none)
    t_joint, err_joint = _last_frame_rotation_error(clip, joint)
    assert t_none == t_joint == clip.n_frames - 1
    assert err_joint < err_none, (err_joint, err_none)


# --- deterministic deferred budget (ruling Q27) ----------------------------------------

@pytest.mark.parametrize("bad", [0, 2.5, True, "fast", -3])
def test_nfev_budget_validation(bad):
    with pytest.raises(ValueError, match="nfev_budget"):
        BATracker("joint", nfev_budget=bad)


def test_nfev_budget_keeps_name_and_is_logged():
    tracker = BATracker("joint", W=3, time_cap_ms=20, nfev_budget=37,
                        budget_provenance={"nfev_source_run_id": "rt-1", "nfev_kind": "derived"})
    assert tracker.name == BATracker("joint", W=3, time_cap_ms=20).name
    assert tracker.run_params == {
        "condition": "joint", "W": 3, "every": 1, "time_cap_ms": 20.0, "w_d": 0.0,
        "max_nfev": 50, "budget": "nfev", "nfev_budget": 37,
        "nfev_source_run_id": "rt-1", "nfev_kind": "derived"}
    assert BATracker("joint", nfev_budget="spec_default").run_params["nfev_budget"] == "spec_default"


def _ba_rows(outs):
    return [(t, out.diagnostics["ba"]) for t, out in enumerate(outs) if "ba" in out.diagnostics]


@pytest.mark.parametrize("budget", [12, "spec_default"])
def test_nfev_budget_deferred_runs_repeat(tiny_long_cylinder, budget):
    """With a budget, a 1 us wall-clock cap is ignored and two runs agree."""
    clip = tiny_long_cylinder
    cls = _gt_depth_tracker(BATracker, clip)
    runs = [_drive(clip, cls("joint", W=3, time_cap_ms=0.001, nfev_budget=budget,
                             depth_source="gt_depth")) for _ in range(2)]

    first, second = (_ba_rows(outs) for outs in runs)
    solved = [diag for _, diag in first]
    assert solved, first
    assert all(diag["stopped_by"] != "time_cap" for _, diag in first + second)
    if budget == 12:
        assert all(diag["nfev"] <= 12 for diag in solved)
        assert any(diag["stopped_by"] == "nfev_budget" for diag in solved)
    assert [t for t, _ in first] == [t for t, _ in second]
    for (_, a), (_, b) in zip(first, second):
        assert a.keys() == b.keys()
        assert (a.get("nfev"), a.get("stopped_by"), a.get("reason")) == \
            (b.get("nfev"), b.get("stopped_by"), b.get("reason"))
        for key in ("cost_before", "cost_after", "heldout_before_px", "heldout_after_px"):
            if key in a:
                np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-9)
    for a, b in zip(*runs):
        assert a.events == b.events
        np.testing.assert_allclose(a.pose, b.pose, rtol=0, atol=1e-12)


def test_realtime_job_rows_carry_bundle_nfev():
    from wrap3d.runner.realtime import _result_row

    tracker = _window_tracker("joint")
    ba = BAResult({1: np.eye(4)}, {}, 2.0, 0.5, 23, 51.0, "time_cap", tracker._K)
    row = _result_row(_job_result(tracker, BundleUpdate(1, np.eye(4), ba, {}, 1.0, 1.0)))

    assert row["result"] == {"source_frame": 1, "nfev": 23, "stopped_by": "time_cap",
                             "solver_ms": 51.0}
    plain = _result_row(JobResult(Job("depth_keyframe", 3, 0.1, None, 0, lambda: 1), 1, 2.0, 4))
    assert "result" not in plain
