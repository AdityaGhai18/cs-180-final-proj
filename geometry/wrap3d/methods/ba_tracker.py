"""Live bundle-adjustment conditions and an offline full-bundle reference."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable, Literal

import numpy as np
from scipy.spatial import cKDTree

from ..async_worker import Job, JobResult, stale
from ..bundle import BAProblem, BAResult, heldout_reproj, solve
from ..camera import Intrinsics, invert_pose
from ..keyframes import Keyframe
from ..mesh import reference_diagonal
from ..render import RenderOutput
from .base import WrapOutput
from .memory import MemoryMethod


@dataclass
class _FrameTracks:
    ids: np.ndarray
    pixels: np.ndarray
    heldout: np.ndarray


@dataclass
class _BundlePayload:
    source_frame: int
    source_pose: np.ndarray
    problem: BAProblem
    initial_points: dict[int, np.ndarray]
    heldout_observations: list[tuple[int, int, float, float]]


@dataclass
class BundleUpdate:
    source_frame: int
    source_pose: np.ndarray
    result: BAResult
    initial_points: dict[int, np.ndarray]
    heldout_before: float
    heldout_after: float

    def log_summary(self) -> dict:
        """Per-job fields the realtime runner logs (budget calibration reads them)."""
        return {"source_frame": self.source_frame, "nfev": int(self.result.nfev),
                "stopped_by": self.result.stopped_by, "solver_ms": float(self.result.ms)}


SPEC_DEFAULT_NFEV = "spec_default"
SPEC_MAX_NFEV = 50


@dataclass
class _BundleCall:
    """A bundle job's callable; it carries the payload so integration can check it."""
    payload: _BundlePayload
    solve: Callable[[_BundlePayload], "BundleUpdate"]

    def __call__(self) -> "BundleUpdate":
        return self.solve(self.payload)


def _pose_dict(poses: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    return {int(frame): np.asarray(pose, float).copy() for frame, pose in poses.items()}


def _heldout_check(before: float, after: float) -> str:
    """``"passed"``, ``"grew_over_2x"`` or ``"heldout_unavailable"`` (no usable baseline)."""
    if np.isnan(before) or np.isnan(after) or np.isinf(before):
        return "heldout_unavailable"
    if np.isinf(after) or after > 2.0 * before + 1e-12:
        return "grew_over_2x"
    return "passed"


def _assemble_problem(K: Intrinsics, poses: dict[int, np.ndarray],
                      points: dict[int, np.ndarray], tracks: dict[int, _FrameTracks],
                      frame_ids: list[int], *, w_d: float = 0.0
                      ) -> tuple[BAProblem, list[tuple[int, int, float, float]]]:
    selected_poses = {frame: poses[frame].copy() for frame in frame_ids if frame in poses}
    if 0 not in selected_poses:
        raise ValueError("bundle window must include frame 0")
    observations: list[tuple[int, int, float, float]] = []
    heldout: list[tuple[int, int, float, float]] = []
    selected_ids: set[int] = set()
    train_count: dict[int, int] = {}
    train_views: dict[int, list[int]] = {}
    for frame in frame_ids:
        if frame not in tracks or frame not in selected_poses:
            continue
        data = tracks[frame]
        for landmark, pixel, is_heldout in zip(data.ids, data.pixels, data.heldout):
            landmark = int(landmark)
            if landmark not in points or not np.isfinite(pixel).all():
                continue
            row = (frame, landmark, float(pixel[0]), float(pixel[1]))
            selected_ids.add(landmark)
            if bool(is_heldout):
                heldout.append(row)
            else:
                observations.append(row)
                train_count[landmark] = train_count.get(landmark, 0) + 1
                train_views.setdefault(landmark, []).append(frame)

    # Keep landmarks seen in training rows, including weak tracks that D1 will
    # prune. Their initial coordinates remain available for held-out scoring.
    point_table = {landmark: points[landmark].copy() for landmark in selected_ids}
    frame0_landmarks = {row[1] for row in observations if row[0] == 0}
    gauge_candidates = sorted(landmark for landmark, count in train_count.items()
                              if count >= 2 and landmark in frame0_landmarks)
    gauge_candidates = [landmark for landmark in gauge_candidates
                        if all((selected_poses[frame][:3, :3] @ point_table[landmark]
                                + selected_poses[frame][:3, 3])[2] > 1e-8
                               for frame in train_views[landmark])]
    if not gauge_candidates:
        raise ValueError("bundle window has no non-heldout frame-0 gauge landmark")
    gauge_depths = {
        landmark: float((selected_poses[0][:3, :3] @ point_table[landmark]
                         + selected_poses[0][:3, 3])[2])
        for landmark in gauge_candidates
    }
    median_gauge_depth = float(np.median(list(gauge_depths.values())))
    gauge_landmark = min(gauge_candidates,
                         key=lambda landmark: (abs(gauge_depths[landmark] - median_gauge_depth),
                                               landmark))
    depth_prior: dict[int, float] | None = None
    if w_d > 0:
        first_by_landmark: dict[int, tuple[int, np.ndarray]] = {}
        for frame, landmark, _, _ in observations:
            if landmark not in first_by_landmark or frame < first_by_landmark[landmark][0]:
                first_by_landmark[landmark] = (frame, selected_poses[frame])
        depth_prior = {}
        for landmark, (frame, pose) in first_by_landmark.items():
            del frame
            z = (pose[:3, :3] @ point_table[landmark] + pose[:3, 3])[2]
            if np.isfinite(z) and z > 1e-8:
                depth_prior[landmark] = float(z)

    problem = BAProblem(
        K=K, poses=selected_poses, fixed_poses={0}, points=point_table,
        observations=observations, gauge_landmark=gauge_landmark, gauge_frame=0,
        depth_prior=depth_prior, w_d=w_d,
    )
    return problem, heldout


class BATracker(MemoryMethod):
    """Memory keyframes with no BA, pose-window BA, or joint pose/shape BA (spec §8.6).

    Every ``every``-th keyframe added launches a ``"bundle"`` job over keyframe 0
    (fixed), the last ``W`` keyframes and the launch frame. The job's ``src_frame`` is
    the launch frame, so ``DeferredWorker`` releases it ``ceil(nominal_ms · fps / 1000)``
    frames after launch; the correction and the ``async_integrated:bundle@k`` event use
    the solved keyframe ``k``.

    On integration the displayed pose becomes ``T_now · T_k,old⁻¹ · T_k,new``.

    - ``pose_window`` (ruling Q24): landmarks stay fixed and PnP is absolute per frame,
      so the correction applies only on the frame where the result is integrated. The
      next PnP solve replaces it, so later frames show the plain PnP pose. These rows
      therefore measure a one-frame discontinuity, not drift reduction; carrying the
      offset forward would bias an absolute estimate with an old delta.
    - ``joint``: updated landmark points also feed later PnP solves, and mesh vertices
      move by interpolated landmark displacements (σ and the 5% clamp use the frame-0
      reference diagonal). Once any vertex has moved, displayed ``obj_xyz`` and
      ``normals_obj`` come from each vertex's creation-time ``obj_ref`` (spec §6.8), so
      the texture stays on its surface point. Until a vertex moves, output takes the
      plain ray-hit path that ``none`` uses (on an unmoved mesh the two paths agree
      bit for bit).

    ``time_cap_ms`` caps only the ``least_squares`` call; the whole job's ms (problem
    scoring and held-out checks included) is the worker's measured job time.

    Budget (ruling Q27). By default each solve stops at ``time_cap_ms`` of wall clock
    (realtime runs). With ``nfev_budget`` set there is no wall-clock cap, so deferred
    quality runs repeat: an integer stops each solve after that many completed residual
    evaluations (the unit of ``BAResult.nfev``, calibrated from the timing run's
    time-capped solves), and ``"spec_default"`` leaves only SciPy's ``max_nfev = 50``
    (the cap never bound in timing). The name is unchanged: the cap is the condition
    and the budget is how a deferred run carries it out. ``budget_provenance`` (e.g.
    the source run id and kind) is copied into ``run_params`` for ``run.json``.
    """

    def __init__(self, condition: Literal["none", "pose_window", "joint"], W: int = 5,
                 every: int = 1, time_cap_ms: float = 50, w_d: float = 0.0,
                 nfev_budget: int | str | None = None,
                 budget_provenance: dict | None = None, **memory_kwargs):
        if condition not in ("none", "pose_window", "joint"):
            raise ValueError("condition must be 'none', 'pose_window', or 'joint'")
        if isinstance(W, bool) or int(W) != W or W < 1:
            raise ValueError("W must be a positive integer")
        if isinstance(every, bool) or int(every) != every or every < 1:
            raise ValueError("every must be a positive integer")
        if not np.isfinite(time_cap_ms) or time_cap_ms <= 0:
            raise ValueError("time_cap_ms must be finite and positive")
        if not np.isfinite(w_d) or w_d < 0:
            raise ValueError("w_d must be finite and non-negative")
        if w_d > 0 and condition != "joint":
            raise ValueError("the depth prior w_d > 0 only applies to condition='joint'")
        if not (nfev_budget is None or nfev_budget == SPEC_DEFAULT_NFEV
                or (not isinstance(nfev_budget, (bool, str)) and int(nfev_budget) == nfev_budget
                    and nfev_budget >= 1)):
            raise ValueError("nfev_budget must be None, 'spec_default' or an integer >= 1")
        self.nfev_budget = (nfev_budget if nfev_budget is None or isinstance(nfev_budget, str)
                            else int(nfev_budget))
        self.budget_provenance = dict(budget_provenance or {})
        self.condition = condition
        self.W, self.every = int(W), int(every)
        self.time_cap_ms, self.w_d = float(time_cap_ms), float(w_d)
        super().__init__(variant="keyframes", schedule="triggered", **memory_kwargs)
        cap_tag = (str(int(self.time_cap_ms)) if self.time_cap_ms.is_integer()
                   else str(self.time_cap_ms))
        self.name = f"ba_{condition}_W{self.W}_e{self.every}_c{cap_tag}_wd{self.w_d}"
        self._pose_history: dict[int, np.ndarray] = {}
        self._frame_tracks: dict[int, _FrameTracks] = {}
        self._point_registry: dict[int, np.ndarray] = {}
        self._bundle_landmarks = 0
        self._bundle_submitted = 0
        self._last_timestamp: float | None = None
        self._reference_diagonal = float("nan")
        self._geometry_moved = False

    @property
    def run_params(self) -> dict:
        """Condition and solver budget, logged in ``run.json`` as ``method_params``."""
        return {
            "condition": self.condition, "W": self.W, "every": self.every,
            "time_cap_ms": self.time_cap_ms, "w_d": self.w_d, "max_nfev": SPEC_MAX_NFEV,
            "budget": "wall_clock" if self.nfev_budget is None else "nfev",
            "nfev_budget": self.nfev_budget, **self.budget_provenance,
        }

    def initialize(self, init) -> None:
        super().initialize(init)
        self._pose_history = {}
        self._frame_tracks = {}
        self._point_registry = {}
        self._bundle_landmarks = 0
        self._bundle_submitted = 0
        self._last_timestamp = None
        self._set_reference_geometry()

    def _set_reference_geometry(self) -> None:
        """Fix the frame-0 reference diagonal; no vertex has moved yet."""
        self._reference_diagonal = float(reference_diagonal(self._mesh))
        self._geometry_moved = False

    def _render_output(self, r: RenderOutput, mask: np.ndarray, T: np.ndarray,
                       diag: dict) -> WrapOutput:
        out = super()._render_output(r, mask, T, diag)
        if self._geometry_moved:
            self._display_reference_coordinates(r, out, diag)
        return out

    def _display_reference_coordinates(self, r: RenderOutput, out: WrapOutput,
                                       diag: dict) -> None:
        """Replace ray-hit object points and normals with ``obj_ref`` interpolation.

        The hit face and barycentric weights come from the moved mesh; the coordinates
        come from the vertices' creation-time positions. Pixels whose face has no
        finite reference keep the ray-hit values and are counted.
        """
        obj_ref = self._mesh.attributes.get("obj_ref")
        valid = np.asarray(out.valid, bool)
        if out.obj_xyz is None or not valid.any():
            return
        if obj_ref is None:
            diag["obj_ref_fallback_px"] = int(valid.sum())
            return
        pixels = np.flatnonzero(valid.reshape(-1))
        tri = np.asarray(r.tri_id, int).reshape(-1)[pixels]
        corners = np.asarray(obj_ref, float)[self._mesh.faces[tri]]          # (n, 3, 3)
        bary = np.asarray(r.bary, float).reshape(-1, 2)[pixels]
        weights = np.column_stack((1.0 - bary[:, 0] - bary[:, 1], bary))
        points = np.einsum("nk,nkc->nc", weights, corners)
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        with np.errstate(invalid="ignore", divide="ignore"):
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        rendered_normals = np.asarray(out.normals_obj, float).reshape(-1, 3)[pixels]
        normals[np.sum(normals * rendered_normals, axis=1) < 0] *= -1   # face the ray
        ok = np.isfinite(points).all(axis=1) & np.isfinite(normals).all(axis=1)
        obj_xyz = np.array(out.obj_xyz, float, copy=True)
        normals_obj = np.array(out.normals_obj, float, copy=True)
        obj_xyz.reshape(-1, 3)[pixels[ok]] = points[ok]
        normals_obj.reshape(-1, 3)[pixels[ok]] = normals[ok]
        out.obj_xyz, out.normals_obj = obj_xyz, normals_obj
        diag["obj_ref_fallback_px"] = int((~ok).sum())

    def _record_frame(self, frame: int, out: WrapOutput) -> None:
        n = min(len(self.ids), len(self.points3d), len(self.heldout), len(self.pts))
        ids = np.asarray(self.ids[:n], np.int64).copy()
        pixels = np.asarray(self.pts[:n], float).copy()
        points = np.asarray(self.points3d[:n], float).copy()
        heldout = np.asarray(self.heldout[:n], bool).copy()
        self._frame_tracks[int(frame)] = _FrameTracks(ids, pixels, heldout)
        for landmark, point in zip(ids, points):
            if np.isfinite(point).all():
                self._point_registry[int(landmark)] = point.copy()
        pose = out.pose if out.pose is not None else self.pose
        if pose is not None and np.isfinite(pose).all():
            self._pose_history[int(frame)] = np.asarray(pose, float).copy()

    def update(self, frame, mask, timestamp: float) -> WrapOutput:
        out = super().update(frame, mask, timestamp)
        if out.lost:
            self._record_frame(self._init.frame_index(timestamp), out)
        return out

    def _build_problem(self, *, source_frame: int, current_frame: int
                       ) -> _BundlePayload | None:
        if source_frame not in self._pose_history or current_frame not in self._pose_history:
            return None
        keyframe_ids = [kf.frame for kf in self.keyframes.all() if kf.frame > 0]
        frame_ids = sorted({0, *keyframe_ids[-self.W:], int(current_frame)})
        try:
            problem, heldout = _assemble_problem(
                self._K, self._pose_history, self._point_registry, self._frame_tracks,
                frame_ids, w_d=self.w_d if self.condition == "joint" else 0.0)
        except ValueError:
            return None
        # A source pose that is not constrained by the selected observations
        # cannot provide the drift correction used during integration.
        if source_frame not in problem.poses or not any(row[0] == source_frame
                                                        for row in problem.observations):
            return None
        return _BundlePayload(
            source_frame=int(source_frame),
            source_pose=self._pose_history[source_frame].copy(),
            problem=problem,
            initial_points={key: value.copy() for key, value in problem.points.items()},
            heldout_observations=heldout,
        )

    def _solve_payload(self, payload: _BundlePayload) -> BundleUpdate:
        """Solve one window and score held-out landmarks before and after.

        ``time_cap_ms`` (or, when set, ``nfev_budget``) bounds only the
        ``least_squares`` call (``result.ms``); the whole job, including held-out
        scoring, is timed by the worker as job ms.
        """
        mode = "pose_only" if self.condition == "pose_window" else "joint"
        before = BAResult(
            poses=_pose_dict(payload.problem.poses),
            points={key: value.copy() for key, value in payload.problem.points.items()},
            cost_before=0.0, cost_after=0.0, nfev=0, ms=0.0,
            stopped_by="baseline", K=payload.problem.K,
        )
        heldout_before = heldout_reproj(before, payload.heldout_observations)
        if self.nfev_budget is None:
            budget = {"time_cap_ms": self.time_cap_ms}
        else:   # deterministic: no wall clock
            budget = {"nfev_cap": (None if self.nfev_budget == SPEC_DEFAULT_NFEV
                                   else self.nfev_budget)}
        result = solve(payload.problem, mode=mode, max_nfev=SPEC_MAX_NFEV, f_scale=2.0,
                       **budget)
        heldout_after = heldout_reproj(result, payload.heldout_observations)
        return BundleUpdate(payload.source_frame, payload.source_pose.copy(), result,
                            {key: value.copy() for key, value in payload.initial_points.items()},
                            heldout_before, heldout_after)

    def _on_keyframe_added(self, keyframe: Keyframe, job_result: JobResult,
                           timestamp: float, out: WrapOutput) -> None:
        self._bundle_landmarks += 1
        if (self.condition == "none" or self._bundle_landmarks % self.every != 0
                or self.worker is None):
            return
        current_frame = self._init.frame_index(timestamp)
        payload = self._build_problem(source_frame=keyframe.frame,
                                      current_frame=current_frame)
        if payload is None:
            out.diagnostics["ba_skip"] = "insufficient_window_tracks"
            return
        generation = int(getattr(self.worker, "generation", self._generation))
        # src_frame is the launch frame: the deferred release delay counts from launch,
        # and a job launched before a loss is stale. The correction still uses frame k.
        bundle_job = Job(
            kind="bundle", src_frame=int(current_frame), src_timestamp=float(timestamp),
            src_pose=self._pose_history[current_frame].copy(), generation=generation,
            fn=_BundleCall(payload, self._solve_payload),
        )
        if self.worker.submit(bundle_job):
            self._bundle_submitted += 1
            out.events.append("bundle_update_started")
            out.diagnostics["ba_submitted"] = {
                "source_frame": keyframe.frame, "launch_frame": int(current_frame),
                "window": list(payload.problem.poses),
                "condition": self.condition, "count": self._bundle_submitted,
            }
        else:
            out.diagnostics["ba_skip"] = "worker_busy"

    def _integrate_other_job(self, result: JobResult, timestamp: float,
                             out: WrapOutput) -> bool:
        del timestamp
        if result.job.kind != "bundle":
            return False
        return self._integrate_bundle(result, out)

    def _integrate_bundle(self, result: JobResult, out: WrapOutput) -> bool:
        if result.error or not isinstance(result.value, BundleUpdate):
            return False
        current_generation = int(getattr(self.worker, "generation", self._generation))
        reason = stale(result, current_generation, getattr(self.worker, "lost_since", None))
        if reason is not None:
            out.events.append(f"async_discarded:{reason}")
            return False
        update: BundleUpdate = result.value
        call = result.job.fn
        expected_source = (call.payload.source_frame if isinstance(call, _BundleCall)
                           else None)
        if expected_source is None or update.source_frame != expected_source:
            return self._reject(out, update, "source_frame_mismatch",
                                expected_source_frame=expected_source)
        if out.pose is None:
            return self._reject(out, update, "no_display_pose")
        heldout_check = _heldout_check(update.heldout_before, update.heldout_after)
        if heldout_check == "grew_over_2x":
            return self._reject(out, update, "heldout_reprojection_grew_over_2x")
        optimized_source = update.result.poses.get(update.source_frame)
        if optimized_source is None:
            return self._reject(out, update, "source_pose_not_solved")
        correction = invert_pose(update.source_pose) @ optimized_source
        now = np.asarray(out.pose, float) @ correction
        self.pose = now.copy()
        out.pose = now.copy()
        self._pose_history.update(_pose_dict(update.result.poses))
        current_frame = (int(self._init.frame_index(self._last_timestamp))
                         if self._last_timestamp is not None else None)
        if current_frame is not None:
            self._pose_history[current_frame] = now.copy()

        clamped = False
        if self.condition == "joint":
            self._apply_point_updates(update)
            clamped = self._apply_mesh_displacements(update)
            if clamped:
                out.events.append("ba_clamped")
        out.events.append(f"async_integrated:bundle@{update.source_frame}")
        out.diagnostics["ba"] = {
            "condition": self.condition, "source_frame": update.source_frame,
            "cost_before": update.result.cost_before, "cost_after": update.result.cost_after,
            "heldout_before_px": update.heldout_before,
            "heldout_after_px": update.heldout_after,
            "solver_ms": update.result.ms, "nfev": update.result.nfev,
            "stopped_by": update.result.stopped_by, "mesh_clamped": clamped,
            "heldout_check": heldout_check,
        }
        return True

    @staticmethod
    def _reject(out: WrapOutput, update: BundleUpdate, reason: str, **extra) -> bool:
        out.events.append("ba_rejected")
        out.diagnostics["ba"] = {
            "source_frame": update.source_frame,
            "heldout_before_px": update.heldout_before,
            "heldout_after_px": update.heldout_after,
            "nfev": update.result.nfev, "stopped_by": update.result.stopped_by,
            "reason": reason, **extra,
        }
        return False

    def _apply_point_updates(self, update: BundleUpdate) -> None:
        for landmark, point in update.result.points.items():
            point = np.asarray(point, float).copy()
            old = update.initial_points.get(landmark)
            if old is None or not np.isfinite(point).all():
                continue
            self._point_registry[landmark] = point
            if hasattr(self, "ids") and hasattr(self, "points3d"):
                self.points3d[self.ids == landmark] = point

    def _apply_mesh_displacements(self, update: BundleUpdate) -> bool:
        if not len(self._mesh.vertices):
            return False
        ids, deltas = [], []
        for landmark, optimized in update.result.points.items():
            initial = update.initial_points.get(landmark)
            if initial is None:
                continue
            delta = np.asarray(optimized, float) - np.asarray(initial, float)
            if np.isfinite(delta).all() and np.linalg.norm(delta) > 0:
                ids.append(landmark)
                deltas.append(delta)
        if not deltas:
            return False
        reference = np.asarray(self._mesh.vertices, float)
        diagonal = self._reference_diagonal
        if not np.isfinite(diagonal) or diagonal <= 1e-9:
            return False
        tree = cKDTree(np.stack([update.initial_points[i] for i in ids]))
        k = min(16, len(ids))
        distances, indices = tree.query(reference, k=k)
        distances, indices = np.asarray(distances), np.asarray(indices)
        if k == 1:
            distances, indices = distances[:, None], indices[:, None]
        sigma = max(0.1 * diagonal, 1e-9)
        weights = np.exp(-0.5 * (distances / sigma) ** 2)
        sums = weights.sum(axis=1)
        empty = sums <= np.finfo(float).tiny
        if empty.any():
            weights[empty] = 0.0
            weights[empty, 0] = 1.0
            sums[empty] = 1.0
        weights /= sums[:, None]
        delta_array = np.asarray(deltas, float)
        interpolated = np.einsum("nk,nkj->nj", weights, delta_array[indices])
        norms = np.linalg.norm(interpolated, axis=1)
        limit = 0.05 * diagonal
        clamped = bool(np.any(norms > limit))
        if clamped:
            scale = np.minimum(1.0, limit / np.maximum(norms, 1e-12))
            interpolated *= scale[:, None]
        self._mesh = self._mesh.with_vertices(reference + interpolated)
        self._geometry_moved = True
        return clamped

    def _integrate_ready(self, timestamp: float, out: WrapOutput) -> bool:
        frame = self._init.frame_index(timestamp)
        self._last_timestamp = float(timestamp)
        self._record_frame(frame, out)
        return super()._integrate_ready(timestamp, out)

    def export_run_artifacts(self, run_dir: str | Path) -> dict[str, str]:
        """Persist compact tracks for an explicitly post-hoc full-bundle solve."""
        run_dir = Path(run_dir)
        frame_ids = np.asarray(sorted(self._frame_tracks), dtype=np.int32)
        frames, landmarks, pixels, heldout = [], [], [], []
        for frame in frame_ids.tolist():
            data = self._frame_tracks[frame]
            for landmark, pixel, is_heldout in zip(data.ids, data.pixels, data.heldout):
                if not np.isfinite(pixel).all():
                    continue
                frames.append(frame)
                landmarks.append(int(landmark))
                pixels.append(pixel)
                heldout.append(bool(is_heldout))
        pose_frames = np.asarray(sorted(self._pose_history), dtype=np.int32)
        pose_matrices = np.asarray([self._pose_history[t] for t in pose_frames], float).reshape(-1, 4, 4)
        point_ids = np.asarray(sorted(self._point_registry), dtype=np.int64)
        point_values = np.asarray([self._point_registry[int(i)] for i in point_ids], float).reshape(-1, 3)
        np.savez_compressed(
            run_dir / "ba_tracks.npz", fx=np.float64(self._K.fx), fy=np.float64(self._K.fy),
            cx=np.float64(self._K.cx), cy=np.float64(self._K.cy),
            width=np.int32(self._K.width), height=np.int32(self._K.height),
            pose_frames=pose_frames, pose_matrices=pose_matrices,
            point_ids=point_ids, point_values=point_values,
            observation_frames=np.asarray(frames, np.int32),
            observation_ids=np.asarray(landmarks, np.int64),
            observation_pixels=np.asarray(pixels, float).reshape(-1, 2),
            observation_heldout=np.asarray(heldout, bool),
        )
        return {"ba_tracks": "ba_tracks.npz", "purpose": "offline reference, not live"}


def offline_full_ba(run_dir: str | Path) -> Path:
    """Solve a separate offline joint reference from a completed BATracker run."""
    from ..runner.runlog import git_info, make_run_dir, package_versions, write_json

    source_dir = Path(run_dir)
    try:
        source_run = json.loads((source_dir / "run.json").read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read source run metadata at {source_dir}") from exc
    tracks_path = source_dir / "ba_tracks.npz"
    if not tracks_path.is_file():
        raise ValueError(f"source run has no BA track archive: {tracks_path}")
    source_K = source_run.get("K") if isinstance(source_run.get("K"), dict) else {}
    K_source = source_run.get("K_source") or source_K.get("source")
    with np.load(tracks_path, allow_pickle=False) as archive:
        K = Intrinsics(float(archive["fx"]), float(archive["fy"]),
                       float(archive["cx"]), float(archive["cy"]),
                       int(archive["width"]), int(archive["height"]),
                       **({"source": K_source} if K_source else {}),
                       **({"note": source_K["note"]} if source_K.get("note") else {}))
        pose_frames = archive["pose_frames"].astype(int)
        pose_matrices = archive["pose_matrices"].astype(float)
        poses = {int(frame): pose.copy() for frame, pose in zip(pose_frames, pose_matrices)}
        point_ids = archive["point_ids"].astype(int)
        point_values = archive["point_values"].astype(float)
        points = {int(i): point.copy() for i, point in zip(point_ids, point_values)}
        obs_frames = archive["observation_frames"].astype(int)
        obs_ids = archive["observation_ids"].astype(int)
        obs_pixels = archive["observation_pixels"].astype(float)
        obs_heldout = archive["observation_heldout"].astype(bool)

    tracks: dict[int, _FrameTracks] = {}
    for frame in sorted(set(obs_frames.tolist())):
        indices = np.flatnonzero(obs_frames == frame)
        tracks[int(frame)] = _FrameTracks(obs_ids[indices], obs_pixels[indices],
                                          obs_heldout[indices])
    candidates = sorted(frame for frame in poses if frame in tracks)
    useful_frames = [frame for frame in candidates
                     if np.sum((~tracks[frame].heldout)
                               & np.asarray([int(i) in points for i in tracks[frame].ids])) >= 4]
    if 0 not in useful_frames:
        raise ValueError("offline full BA needs at least four non-heldout frame-0 tracks")
    problem, heldout = _assemble_problem(K, poses, points, tracks, useful_frames, w_d=0.0)
    result = solve(problem, mode="joint", max_nfev=200, time_cap_ms=None)
    clip_id = str(source_run["clip_id"])
    experiment = str((source_run.get("config") or {}).get("experiment", "exp6"))
    out_root = source_dir.parents[3]
    destination = make_run_dir(out_root, experiment, clip_id, "ba_offline_reference")
    np.savez_compressed(
        destination / "offline_ba.npz",
        pose_frames=np.asarray(sorted(result.poses), np.int32),
        pose_matrices=np.stack([result.poses[t] for t in sorted(result.poses)]),
        point_ids=np.asarray(sorted(result.points), np.int64),
        point_values=np.stack([result.points[i] for i in sorted(result.points)]),
    )
    write_json(destination / "metrics.json", {
        "label": "offline reference, not live", "condition": "joint",
        "cost_before": result.cost_before, "cost_after": result.cost_after,
        "heldout_reproj_px": heldout_reproj(result, heldout),
        "solver_ms": result.ms, "nfev": result.nfev, "stopped_by": result.stopped_by,
        "n_poses": len(result.poses), "n_points": len(result.points),
        "n_training_observations": len(problem.observations),
    })
    write_json(destination / "run.json", {
        "run_id": destination.name, "status": "complete", "clip_id": clip_id,
        "method": "ba_offline_reference",
        "label": "offline reference, not live", "reference_kind": "post-hoc joint BA",
        "source_run": str(source_dir), "source_run_id": source_run.get("run_id"),
        "source_method": source_run.get("method"),
        "K": K, "K_source": K.source,
        "config": {"experiment": experiment, "label": "offline reference, not live",
                   "live": False},
        # Inputs inherited from the source run (Plan 1 provenance rule).
        **{key: source_run.get(key) for key in ("seed", "mask_source", "landmark_source",
                                                "landmark_strength")},
        # The solve itself runs here, in scipy on the CPU, at this commit.
        "device": "cpu", **git_info(), "versions": package_versions(),
        "source_git_commit": source_run.get("git_commit"),
        "source_git_dirty": source_run.get("git_dirty"),
        "source_versions": source_run.get("versions"),
        "source_device": source_run.get("device"),
    })
    return destination
