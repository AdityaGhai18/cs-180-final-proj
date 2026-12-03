"""Sparse robust bundle adjustment for Experiment 6.

Poses map object-frame points into each camera frame. The pose of the gauge
frame is fixed, and one landmark's inverse depth along that frame's ray is
held fixed to remove the monocular scale ambiguity.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Literal

import numpy as np
from scipy.optimize import OptimizeResult, least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from .camera import Intrinsics, invert_pose, project, transform


Observation = tuple[int, int, float, float]


@dataclass
class BAProblem:
    """A set of camera poses, object landmarks, and 2D observations."""

    K: Intrinsics
    poses: dict[int, np.ndarray]
    fixed_poses: set[int]
    points: dict[int, np.ndarray]
    observations: list[Observation]
    gauge_landmark: int
    gauge_frame: int
    depth_prior: dict[int, float] | None = None
    w_d: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.K, Intrinsics):
            raise TypeError("K must be an Intrinsics instance")
        self.poses = {self._id(k, "pose frame"): self._pose(v, k)
                      for k, v in self.poses.items()}
        self.points = {self._id(k, "landmark id"): self._point(v, k)
                       for k, v in self.points.items()}
        self.fixed_poses = {self._id(k, "fixed pose frame") for k in self.fixed_poses}
        if not self.poses:
            raise ValueError("BAProblem needs at least one pose")
        if not self.fixed_poses or not self.fixed_poses.issubset(self.poses):
            raise ValueError("fixed_poses must contain a frame from poses")
        self.gauge_landmark = self._id(self.gauge_landmark, "gauge landmark")
        self.gauge_frame = self._id(self.gauge_frame, "gauge frame")
        if self.gauge_frame not in self.fixed_poses:
            raise ValueError("gauge_frame must be a fixed pose")
        if self.gauge_landmark not in self.points:
            raise ValueError("gauge_landmark must exist in points")

        normalized: list[Observation] = []
        for raw in self.observations:
            if len(raw) != 4:
                raise ValueError("each observation must be (frame, landmark_id, u, v)")
            frame = self._id(raw[0], "observation frame")
            landmark = self._id(raw[1], "observation landmark")
            u, v = float(raw[2]), float(raw[3])
            if frame not in self.poses:
                raise ValueError(f"observation refers to unknown pose frame {frame}")
            if landmark not in self.points:
                raise ValueError(f"observation refers to unknown landmark {landmark}")
            if not np.isfinite([u, v]).all():
                raise ValueError("observation pixels must be finite")
            normalized.append((frame, landmark, u, v))
        self.observations = normalized

        if self.depth_prior is not None:
            normalized_prior = {}
            for key, value in self.depth_prior.items():
                landmark = self._id(key, "depth-prior landmark")
                depth = float(value)
                if not np.isfinite(depth) or depth <= 0:
                    raise ValueError("depth priors must be finite positive Z values")
                normalized_prior[landmark] = depth
            self.depth_prior = normalized_prior
        self.w_d = float(self.w_d)
        if not np.isfinite(self.w_d) or self.w_d < 0:
            raise ValueError("w_d must be finite and non-negative")

    @staticmethod
    def _id(value, label: str) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{label} must be an integer")
        return int(value)

    @staticmethod
    def _pose(value, label) -> np.ndarray:
        pose = np.asarray(value, dtype=float)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError(f"pose {label} must be a finite 4x4 transform")
        if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-8):
            raise ValueError(f"pose {label} must have homogeneous bottom row [0, 0, 0, 1]")
        R = pose[:3, :3]
        if (not np.allclose(R.T @ R, np.eye(3), atol=1e-4)
                or not np.isclose(np.linalg.det(R), 1.0, atol=1e-4)):
            raise ValueError(f"pose {label} rotation must be in SO(3)")
        return pose.copy()

    @staticmethod
    def _point(value, label) -> np.ndarray:
        point = np.asarray(value, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError(f"point {label} must be a finite 3-vector")
        return point.copy()


@dataclass
class BAResult:
    """Optimized bundle and solver accounting."""

    poses: dict[int, np.ndarray]
    points: dict[int, np.ndarray]
    cost_before: float
    cost_after: float
    nfev: int
    ms: float
    stopped_by: str
    K: Intrinsics


class _TimeCapReached(Exception):
    """Private control flow for returning the latest accepted iterate."""


class _NfevBudgetReached(Exception):
    """Private control flow: the deterministic evaluation budget is spent."""


def _camera_point(pose: np.ndarray, point: np.ndarray) -> np.ndarray:
    return pose[:3, :3] @ point + pose[:3, 3]


def prune(problem: BAProblem) -> tuple[BAProblem, dict[str, int]]:
    """Drop landmarks with fewer than two observations or any behind-camera view.

    A point is classified as weak first, so the two returned removal counts do
    not overlap. The gauge landmark must survive pruning because its fixed depth
    anchors the entire bundle's scale.
    """
    counts: dict[int, int] = {}
    behind: set[int] = set()
    for frame, landmark, _, _ in problem.observations:
        counts[landmark] = counts.get(landmark, 0) + 1
        if _camera_point(problem.poses[frame], problem.points[landmark])[2] <= 1e-8:
            behind.add(landmark)
    few = {landmark for landmark in problem.points if counts.get(landmark, 0) < 2}
    removed_behind = behind - few
    removed = few | behind
    kept_points = {key: value.copy() for key, value in problem.points.items()
                   if key not in removed}
    if problem.gauge_landmark not in kept_points:
        raise ValueError("gauge landmark was removed by prune; it needs two front-facing observations")
    kept_observations = [row for row in problem.observations if row[1] not in removed]
    kept_prior = ({key: value for key, value in problem.depth_prior.items()
                   if key in kept_points}
                  if problem.depth_prior is not None else None)
    result = BAProblem(
        K=problem.K,
        poses={key: value.copy() for key, value in problem.poses.items()},
        fixed_poses=set(problem.fixed_poses), points=kept_points,
        observations=kept_observations, gauge_landmark=problem.gauge_landmark,
        gauge_frame=problem.gauge_frame, depth_prior=kept_prior, w_d=problem.w_d,
    )
    return result, {"removed_few_obs": len(few), "removed_behind": len(removed_behind)}


def _huber_cost(residual: np.ndarray, f_scale: float) -> float:
    scaled_sq = (np.asarray(residual, float) / f_scale) ** 2
    rho = np.where(scaled_sq <= 1.0, scaled_sq, 2.0 * np.sqrt(scaled_sq) - 1.0)
    return float(0.5 * f_scale**2 * np.sum(rho))


def solve(problem: BAProblem, mode: Literal["pose_only", "joint"], max_nfev: int = 50,
          time_cap_ms: float | None = None, f_scale: float = 2.0,
          nfev_cap: int | None = None) -> BAResult:
    """Solve a sparse robust reprojection bundle.

    Pose variables use axis-angle plus translation. ``pose_only`` leaves every
    object point fixed; ``joint`` optimizes all points except the fixed inverse-
    depth gauge landmark. Depth priors are residuals on the first observed Z.

    ``max_nfev`` is SciPy's own budget. ``BAResult.nfev`` counts *completed* residual
    evaluations, including the baseline and finite-difference Jacobian evaluations.
    ``time_cap_ms`` (wall clock) stops at the first deadline check that has passed: before
    an evaluation, after an accepted step (SciPy has already evaluated the Jacobian
    there), or once SciPy returns. ``nfev_cap`` refuses the evaluation after
    ``nfev_cap`` completed ones. Both return the last accepted iterate, with ``stopped_by``
    ``"time_cap"`` or ``"nfev_budget"``, so replaying a time-capped solve with
    ``nfev_cap = result.nfev`` reproduces its iterate. (A time cap that fires only after
    SciPy returns is replayed by a normal return at the same iterate.)
    """
    if mode not in {"pose_only", "joint"}:
        raise ValueError("mode must be 'pose_only' or 'joint'")
    if isinstance(max_nfev, bool) or int(max_nfev) != max_nfev or max_nfev < 1:
        raise ValueError("max_nfev must be a positive integer")
    if not np.isfinite(f_scale) or f_scale <= 0:
        raise ValueError("f_scale must be finite and positive")
    if time_cap_ms is not None and (not np.isfinite(time_cap_ms) or time_cap_ms <= 0):
        raise ValueError("time_cap_ms must be finite and positive")
    if nfev_cap is not None and (isinstance(nfev_cap, bool) or int(nfev_cap) != nfev_cap
                                 or nfev_cap < 1):
        raise ValueError("nfev_cap must be an integer >= 1 (the baseline evaluation counts)")

    # Keep the original point table for held-out scoring. ``prune`` returns the
    # subset that may influence optimization; omitted points remain unchanged in
    # BAResult and are never used as residuals or variables.
    original_points = {key: point.copy() for key, point in problem.points.items()}
    problem, removed = prune(problem)
    if not problem.observations:
        raise ValueError("bundle has no usable observations after pruning")
    del removed

    pose_frames = sorted(problem.poses)
    point_ids = sorted(problem.points)
    pose_slot = {frame: i for i, frame in enumerate(pose_frames)}
    point_slot = {landmark: i for i, landmark in enumerate(point_ids)}
    observations = problem.observations
    obs_frames = np.asarray([pose_slot[row[0]] for row in observations], dtype=np.intp)
    obs_points = np.asarray([point_slot[row[1]] for row in observations], dtype=np.intp)
    pixels = np.asarray([[row[2], row[3]] for row in observations], dtype=float)

    variable_pose_frames = [frame for frame in pose_frames if frame not in problem.fixed_poses]
    pose_offsets = {frame: 6 * i for i, frame in enumerate(variable_pose_frames)}
    point_variable_ids = ([landmark for landmark in point_ids
                           if landmark != problem.gauge_landmark]
                          if mode == "joint" else [])
    point_start = 6 * len(variable_pose_frames)
    point_offsets = {landmark: point_start + 3 * i
                     for i, landmark in enumerate(point_variable_ids)}

    x_parts = []
    for frame in variable_pose_frames:
        T = problem.poses[frame]
        x_parts.append(np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]])
    for landmark in point_variable_ids:
        x_parts.append(problem.points[landmark].copy())
    x0 = np.concatenate(x_parts) if x_parts else np.empty(0, dtype=float)

    base_poses = {frame: T.copy() for frame, T in problem.poses.items()}
    base_points = {landmark: point.copy() for landmark, point in original_points.items()}
    gauge_pose = base_poses[problem.gauge_frame]
    gauge_cam = _camera_point(gauge_pose, base_points[problem.gauge_landmark])
    if gauge_cam[2] <= 1e-8:
        raise ValueError("gauge landmark must be in front of the gauge camera")
    gauge_observations = [row for row in observations
                          if row[0] == problem.gauge_frame
                          and row[1] == problem.gauge_landmark]
    if not gauge_observations:
        raise ValueError("gauge landmark needs an observation in gauge_frame")
    fixed_inverse_depth = 1.0 / float(gauge_cam[2])
    _, _, gauge_u, gauge_v = gauge_observations[0]
    fixed_ray = np.array([(gauge_u - problem.K.cx) / problem.K.fx,
                          (gauge_v - problem.K.cy) / problem.K.fy, 1.0])

    prior_rows = []
    if problem.w_d > 0 and problem.depth_prior:
        first_obs: dict[int, tuple[int, int]] = {}
        for row_index, (frame, landmark, _, _) in enumerate(observations):
            if landmark in problem.depth_prior:
                prior = first_obs.get(landmark)
                if prior is None or frame < prior[0]:
                    first_obs[landmark] = (frame, row_index)
        for landmark, (frame, _) in sorted(first_obs.items()):
            initial_z = _camera_point(problem.poses[frame], problem.points[landmark])[2]
            if initial_z > 1e-8:
                prior_rows.append((frame, landmark, float(problem.depth_prior[landmark]),
                                   float(initial_z)))

    n_residuals = 2 * len(observations) + len(prior_rows)
    jac_sparsity = lil_matrix((n_residuals, len(x0)), dtype=np.int8)
    for obs_i, (frame, landmark, _, _) in enumerate(observations):
        row0 = 2 * obs_i
        pose_offset = pose_offsets.get(frame)
        if pose_offset is not None:
            jac_sparsity[row0:row0 + 2, pose_offset:pose_offset + 6] = 1
        point_offset = point_offsets.get(landmark)
        if point_offset is not None:
            jac_sparsity[row0:row0 + 2, point_offset:point_offset + 3] = 1
    for prior_i, (frame, landmark, _, _) in enumerate(prior_rows):
        row = 2 * len(observations) + prior_i
        pose_offset = pose_offsets.get(frame)
        if pose_offset is not None:
            jac_sparsity[row, pose_offset:pose_offset + 6] = 1
        point_offset = point_offsets.get(landmark)
        if point_offset is not None:
            jac_sparsity[row, point_offset:point_offset + 3] = 1
    jac_sparsity = jac_sparsity.tocsr()

    def decode(x: np.ndarray) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
        poses = {frame: T.copy() for frame, T in base_poses.items()}
        points = {landmark: value.copy() for landmark, value in base_points.items()}
        for frame, offset in pose_offsets.items():
            poses[frame][:3, :3] = Rotation.from_rotvec(x[offset:offset + 3]).as_matrix()
            poses[frame][:3, 3] = x[offset + 3:offset + 6]
        for landmark, offset in point_offsets.items():
            points[landmark] = x[offset:offset + 3].copy()
        if mode == "joint":
            # The fixed inverse depth and observed ray reconstruct the gauge
            # point in the fixed gauge camera. Pose-only bundles leave every
            # point bit-for-bit unchanged.
            gauge_camera_point = fixed_ray / fixed_inverse_depth
            points[problem.gauge_landmark] = transform(
                invert_pose(poses[problem.gauge_frame]), gauge_camera_point[None])[0]
        return poses, points

    started: float | None = None
    deadline: float | None = None
    best_x = x0.copy()
    best_cost = float("nan")
    nfev = 0

    def residual(x: np.ndarray, *, enforce_deadline: bool = True) -> np.ndarray:
        # ``nfev`` counts completed evaluations; both stops refuse the next one.
        nonlocal nfev
        if enforce_deadline and nfev_cap is not None and nfev >= nfev_cap:
            raise _NfevBudgetReached
        if enforce_deadline and deadline is not None and time.perf_counter() >= deadline:
            raise _TimeCapReached
        poses, points = decode(x)
        R_by_frame = np.stack([poses[frame][:3, :3] for frame in pose_frames])
        t_by_frame = np.stack([poses[frame][:3, 3] for frame in pose_frames])
        point_array = np.stack([points[landmark] for landmark in point_ids])
        cam = np.einsum("nij,nj->ni", R_by_frame[obs_frames], point_array[obs_points])
        cam += t_by_frame[obs_frames]
        z = cam[:, 2]
        safe_z = np.maximum(z, 1e-6)
        projected = np.column_stack((problem.K.fx * cam[:, 0] / safe_z + problem.K.cx,
                                     problem.K.fy * cam[:, 1] / safe_z + problem.K.cy))
        reproj = projected - pixels
        behind = z <= 1e-6
        if behind.any():
            penalty = 1000.0 + (1e-6 - z[behind]) * 1000.0
            reproj[behind] = penalty[:, None]
        out = reproj.reshape(-1)
        if prior_rows:
            prior_residuals = []
            for frame, landmark, observed_z, initial_z in prior_rows:
                predicted_z = _camera_point(poses[frame], points[landmark])[2]
                prior_residuals.append(problem.w_d * (predicted_z - observed_z) / initial_z)
            out = np.r_[out, prior_residuals]
        nfev += 1
        return out

    def callback(intermediate_result: OptimizeResult) -> None:
        nonlocal best_x, best_cost
        best_x = np.asarray(intermediate_result.x, float).copy()
        best_cost = float(intermediate_result.cost)
        if deadline is not None and time.perf_counter() >= deadline:
            raise _TimeCapReached

    # Compute the baseline before starting the optimization timer. The cap is
    # specifically for the solver work, not this one-time diagnostic cost.
    initial_residual = residual(x0, enforce_deadline=False)
    cost_before = _huber_cost(initial_residual, float(f_scale))
    best_cost = cost_before
    stopped_by = "no_variables"
    x_final = x0.copy()
    elapsed_ms = 0.0
    if x0.size:
        started = time.perf_counter()
        deadline = (started + float(time_cap_ms) / 1000.0
                    if time_cap_ms is not None else None)
        try:
            optimized = least_squares(
                residual, x0, method="trf", loss="huber", f_scale=float(f_scale),
                jac_sparsity=jac_sparsity, max_nfev=int(max_nfev), callback=callback,
            )
            if deadline is not None and time.perf_counter() >= deadline:
                # Keep the latest iterate reported by SciPy's accepted-step
                # callback. The returned result may have crossed the deadline
                # while finishing its current iteration.
                x_final = best_x.copy()
                stopped_by = "time_cap"
            else:
                x_final = np.asarray(optimized.x, float)
                best_x = x_final.copy()
                best_cost = float(optimized.cost)
                stopped_by = "converged" if optimized.status > 0 else "max_nfev"
        except _TimeCapReached:
            x_final = best_x.copy()
            stopped_by = "time_cap"
        except _NfevBudgetReached:
            x_final = best_x.copy()
            stopped_by = "nfev_budget"
        elapsed_ms = (time.perf_counter() - started) * 1000.0

    poses_out, points_out = decode(x_final)
    cost_after = best_cost
    return BAResult(poses=poses_out, points=points_out, cost_before=cost_before,
                    cost_after=cost_after, nfev=nfev, ms=float(elapsed_ms),
                    stopped_by=stopped_by, K=problem.K)


def heldout_reproj(result: BAResult, heldout_obs: list[Observation]) -> float:
    """Return median Euclidean held-out reprojection error in pixels.

    Any held-out point behind its result camera makes the score infinite; an
    empty held-out set yields NaN so the caller can report it as unavailable.
    """
    if not heldout_obs:
        return float("nan")
    errors = []
    for frame, landmark, u, v in heldout_obs:
        if not np.isfinite([u, v]).all():
            raise ValueError("held-out observation pixels must be finite")
        if frame not in result.poses:
            raise ValueError(f"held-out observation refers to unknown frame {frame}")
        if landmark not in result.points:
            raise ValueError(f"held-out observation refers to unknown landmark {landmark}")
        camera_point = _camera_point(result.poses[frame], result.points[landmark])
        if camera_point[2] <= 1e-8:
            return float("inf")
        predicted = project(result.K, camera_point[None])[0]
        errors.append(float(np.linalg.norm(predicted - [u, v])))
    return float(np.median(errors))
