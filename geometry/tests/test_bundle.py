import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

import wrap3d.bundle as bundle_mod

from wrap3d.bundle import BAProblem, heldout_reproj, prune, solve
from wrap3d.camera import Intrinsics, make_pose, project, transform


def _problem(n_points=200, *, perturb=True, rng_seed=31):
    rng = np.random.default_rng(rng_seed)
    K = Intrinsics(760.0, 755.0, 319.5, 239.5, 640, 480)
    true_poses = {0: np.eye(4)}
    for frame in range(1, 5):
        R = Rotation.from_euler("xyz", [1.2 * frame, -1.8 * frame, 3.0 * frame],
                                degrees=True).as_matrix()
        true_poses[frame] = make_pose(R, [0.018 * frame, -0.006 * frame, 0.003 * frame])
    true_points = {
        i: np.array([rng.uniform(-0.48, 0.48), rng.uniform(-0.34, 0.34),
                     rng.uniform(1.45, 2.35)])
        for i in range(n_points)
    }
    heldout_ids = {i for i in true_points if i != 0 and i % 5 == 1}
    observations = []
    for frame, pose in true_poses.items():
        camera_points = np.stack([transform(pose, p[None])[0] for p in true_points.values()])
        pixels = project(K, camera_points)
        observations.extend((frame, i, float(uv[0]), float(uv[1]))
                            for i, uv in zip(true_points, pixels))

    initial_poses = {frame: pose.copy() for frame, pose in true_poses.items()}
    initial_points = {i: point.copy() for i, point in true_points.items()}
    if perturb:
        for frame in range(1, 5):
            delta = Rotation.from_rotvec(np.deg2rad(2.0) * np.array([0.2, -0.7, 0.5])
                                         / np.linalg.norm([0.2, -0.7, 0.5])).as_matrix()
            initial_poses[frame][:3, :3] = delta @ initial_poses[frame][:3, :3]
            initial_poses[frame][:3, 3] += [0.01, -0.006, 0.008]
        for i in range(1, n_points):
            if i not in heldout_ids:
                initial_points[i] += rng.normal(0.0, 0.01, 3)

    # Hold out whole landmarks (rather than a random observation per point),
    # while retaining enough independent landmarks to constrain every pose.
    train, heldout = [], []
    for row in observations:
        (heldout if row[1] in heldout_ids else train).append(row)
    problem = BAProblem(
        K=K, poses=initial_poses, fixed_poses={0}, points=initial_points,
        observations=train, gauge_landmark=0, gauge_frame=0,
    )
    return problem, heldout, true_poses, true_points


def test_joint_recovers_perturbed_poses_and_heldout_tracks():
    problem, heldout, true_poses, _ = _problem()
    # The exact, noise-free bundle needs more iterations than the live 20–200 ms
    # caps used in D2; this checks the converged solver result rather than a cap.
    result = solve(problem, mode="joint", max_nfev=300)

    heldout_ids = {row[1] for row in heldout}
    assert heldout_ids.isdisjoint({row[1] for row in problem.observations})
    assert heldout_ids.issubset(result.points)

    rotation_errors = [
        Rotation.from_matrix(result.poses[i][:3, :3] @ true_poses[i][:3, :3].T)
        .magnitude() * 180 / np.pi
        for i in range(1, 5)
    ]
    assert max(rotation_errors) < 0.1
    assert heldout_reproj(result, heldout) < 0.5
    assert result.cost_after < result.cost_before


def test_pose_only_keeps_all_landmarks_fixed():
    problem, _, _, _ = _problem(n_points=40)
    initial_points = {key: value.copy() for key, value in problem.points.items()}

    result = solve(problem, mode="pose_only", max_nfev=40)

    assert set(result.points) == set(initial_points)
    for key, point in initial_points.items():
        np.testing.assert_array_equal(result.points[key], point)


def test_fixed_pose_and_gauge_landmark_depth_do_not_move():
    problem, _, _, _ = _problem(n_points=40)
    gauge_observation = next(row for row in problem.observations
                             if row[0] == problem.gauge_frame
                             and row[1] == problem.gauge_landmark)
    # The initial 3D estimate can be slightly off the measured pixel ray. The
    # gauge must use that frame's observation and hold only its inverse depth.
    problem.points[problem.gauge_landmark][0] += 0.02
    pose0 = problem.poses[0].copy()
    gauge_depth = transform(problem.poses[problem.gauge_frame],
                            problem.points[problem.gauge_landmark][None])[0, 2]

    result = solve(problem, mode="joint", max_nfev=40)

    np.testing.assert_array_equal(result.poses[0], pose0)
    solved_depth = transform(result.poses[problem.gauge_frame],
                             result.points[problem.gauge_landmark][None])[0, 2]
    assert np.isclose(solved_depth, gauge_depth, rtol=0, atol=1e-12)
    solved_pixel = project(
        result.K,
        transform(result.poses[problem.gauge_frame],
                  result.points[problem.gauge_landmark][None]))[0]
    np.testing.assert_allclose(solved_pixel, gauge_observation[2:], atol=1e-10)


def test_prune_removes_weak_and_behind_landmarks():
    K = Intrinsics(500, 500, 319.5, 239.5, 640, 480)
    poses = {0: np.eye(4), 1: make_pose(np.eye(3), [0.1, 0, 0])}
    points = {
        0: np.array([0.0, 0.0, 2.0]),
        1: np.array([0.1, 0.0, 2.0]),  # one observation only
        2: np.array([0.0, 0.1, -1.0]),  # behind both cameras
    }
    observations = [(0, 0, 319.5, 239.5), (1, 0, 294.5, 239.5),
                    (0, 1, 344.5, 239.5), (0, 2, 319.5, 189.5),
                    (1, 2, 269.5, 189.5)]
    problem = BAProblem(K, poses, {0}, points, observations, 0, 0)

    pruned, removed = prune(problem)

    assert set(pruned.points) == {0}
    assert {row[1] for row in pruned.observations} == {0}
    assert removed == {"removed_few_obs": 1, "removed_behind": 1}


def test_time_cap_returns_best_iterate_within_budget_tolerance():
    problem, _, _, _ = _problem(n_points=300)

    result = solve(problem, mode="joint", max_nfev=200, time_cap_ms=20)

    assert result.stopped_by == "time_cap"
    assert result.ms <= 30
    assert result.cost_after <= result.cost_before


def test_nfev_cap_stops_deterministically_in_the_reported_unit():
    problem, _, _, _ = _problem(n_points=300)
    full = solve(problem, mode="joint", max_nfev=200)
    assert full.nfev > 40

    runs = [solve(problem, mode="joint", max_nfev=200, nfev_cap=40) for _ in range(2)]

    for result in runs:
        assert result.stopped_by == "nfev_budget"
        assert result.nfev == 40
        assert result.cost_after <= result.cost_before
    for frame in runs[0].poses:
        np.testing.assert_array_equal(runs[0].poses[frame], runs[1].poses[frame])
    assert runs[0].cost_after == runs[1].cost_after


def test_nfev_cap_above_need_does_not_bind():
    problem, _, _, _ = _problem(n_points=60)
    free = solve(problem, mode="pose_only", max_nfev=40)

    capped = solve(problem, mode="pose_only", max_nfev=40, nfev_cap=free.nfev + 1)

    assert capped.stopped_by == free.stopped_by != "nfev_budget"
    assert capped.nfev == free.nfev



class _TickClock:
    """``perf_counter`` stand-in: one second per call; records each caller's name."""

    def __init__(self):
        self.now, self.callers = 0.0, []

    def perf_counter(self):
        self.now += 1.0
        self.callers.append(sys._getframe(1).f_code.co_name)
        return self.now


def _tick_solve(monkeypatch, problem, **kwargs):
    clock = _TickClock()
    monkeypatch.setattr(bundle_mod, "time", SimpleNamespace(perf_counter=clock.perf_counter))
    try:
        return solve(problem, mode="joint", max_nfev=20, **kwargs), clock.callers
    finally:
        monkeypatch.undo()


def test_time_capped_solve_replays_with_nfev_cap_equal_to_its_nfev(monkeypatch):
    """Q27 calibration unit: ``nfev_cap = result.nfev`` reproduces a time-capped iterate.

    A fake clock makes the deadline fall on a chosen ``perf_counter`` call, so the sweep
    covers all three stop sites: before an evaluation (``residual``), after an accepted
    step (``callback``) and after SciPy returns (``solve``).
    """
    problem, _, _, _ = _problem(n_points=60)
    _, callers = _tick_solve(monkeypatch, problem, time_cap_ms=1e12)
    # A cap of c seconds makes call c (0 = the start) the first at the deadline.
    caps = [c for c in range(1, len(callers) - 1)
            if callers[c] != "residual" or c % 10 == 0]

    sites = set()
    for cap in caps:
        capped, run_callers = _tick_solve(monkeypatch, problem, time_cap_ms=cap * 1000.0)
        assert capped.stopped_by == "time_cap", cap
        sites.add(run_callers[cap])
        replay = solve(problem, mode="joint", max_nfev=20, nfev_cap=capped.nfev)
        assert replay.nfev == capped.nfev, cap
        assert replay.cost_after == capped.cost_after, cap
        for frame in capped.poses:
            np.testing.assert_array_equal(replay.poses[frame], capped.poses[frame])
    assert sites == {"residual", "callback", "solve"}
