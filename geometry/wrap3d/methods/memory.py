"""Surface memory, guarded relocalization and asynchronous model extension."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..async_worker import Job, JobResult
from ..camera import invert_pose, rotation_angle_deg, transform
from ..keyframes import Keyframe, KeyframeStore, relocalize, sift_features
from ..mesh import Mesh, attach_obj_ref, mesh_from_depth
from ..pointcloud import estimate_normals, masked_cloud, voxel_downsample
from ..registration import RegResult, register
from ..gl import make_renderer
from ..render import Open3DRaycastRenderer, RenderOutput
from .base import InitData, WrapOutput
from .pnp import PnPMethod, _bilinear
from .schedules import Schedule, make_schedule


MAX_MODEL_FACES = 250_000
UPDATE_DEPTH_SOURCE = "dav2_rel_small"
EXTENSION_MIN_FITNESS = 0.6
EXTENSION_MAX_NORMAL_RADIUS_FRAC = 0.05


@dataclass
class DepthKeyframeResult:
    keyframe: Keyframe
    extension: Mesh | None
    fitness: float
    rmse: float
    overlap_points: int
    extension_faces: int
    extension_capped: bool
    # Alignment report (``UpdateDepthAlignment.report()``, logged in ``last_depth_keyframe``).
    alignment: dict = field(default_factory=dict)


@dataclass
class UpdateDepthAlignment:
    """A depth job's update depth and its rigid alignment to the mesh snapshot's render.

    ``correction`` maps the update depth's camera points onto the rendered surface (camera
    frame); ``rendered`` is the snapshot rendered at the job's pose by ``renderer``.
    """
    depth: np.ndarray
    rendered: RenderOutput
    renderer: Open3DRaycastRenderer
    fitness: float
    rmse: float
    correction: np.ndarray
    overlap_points: int
    identity_fitness: float = float("nan")
    diagonal: float = float("nan")
    icp_ran: bool = False
    view_ray: np.ndarray | None = None

    def report(self) -> dict:
        """Pre-ICP overlap and the size of the correction, for the logs.

        ``identity_fitness``: fraction of update-depth points within max_dist of the snapshot
        render before any ICP step. ``icp_ran``: False when either cloud had < 30 points.
        ``correction_rot_deg``; ``correction_t_frac`` = |t| / snapshot diagonal, split into
        ``correction_t_along_frac`` (signed, along the viewing ray through the centroid of
        the rendered overlap: depth drift) and ``correction_t_across_frac`` (across it: a
        slide), both / diagonal.
        """
        T = np.asarray(self.correction, float)
        t = T[:3, 3]
        ray = self.view_ray
        if ray is None or not np.isfinite(ray).all():
            along, across = float("nan"), float("nan")
        else:
            along = float(t @ ray)
            across = float(np.linalg.norm(t - along * ray))
        return {"identity_fitness": float(self.identity_fitness), "icp_ran": bool(self.icp_ran),
                "correction_rot_deg": float(rotation_angle_deg(T[:3, :3])),
                "correction_t_frac": float(np.linalg.norm(t) / self.diagonal),
                "correction_t_along_frac": along / self.diagonal,
                "correction_t_across_frac": across / self.diagonal}


def _identity_fitness(source, target, max_dist: float) -> float:
    """Fraction of ``source`` points within ``max_dist`` of ``target`` (no ICP step)."""
    src, dst = np.asarray(source.points), np.asarray(target.points)
    if not len(src) or not len(dst):
        return 0.0
    dist, _ = cKDTree(dst).query(src, distance_upper_bound=max_dist * (1 + 1e-12))
    return float(np.mean(dist <= max_dist))


def _empty_points() -> np.ndarray:
    return np.empty((0, 3), dtype=np.float64)


def _keyframe_from_render(frame_index: int, pose: np.ndarray, gray: np.ndarray,
                          mask: np.ndarray, rendered: RenderOutput,
                          max_features: int = 1000) -> Keyframe:
    """Describe visible mesh points in a view with SIFT rows tied to object points."""
    pixels, descriptors = sift_features(gray, mask, max_n=max_features)
    points_obj = _bilinear(rendered.obj_xyz, pixels)
    keep = np.isfinite(points_obj).all(axis=1)
    pixels, descriptors, points_obj = pixels[keep], descriptors[keep], points_obj[keep]
    return Keyframe(
        frame=int(frame_index), T_cam_obj=np.asarray(pose, float).copy(),
        keypoints=np.asarray(pixels, np.float32), descriptors=np.asarray(descriptors).copy(),
        landmark_ids=np.arange(len(pixels), dtype=np.int64),
        points_obj=np.asarray(points_obj, float), coverage=np.asarray(rendered.hit & mask, bool),
    )


def _new_surface_mesh(depth: np.ndarray, uncovered: np.ndarray, K, pose: np.ndarray,
                      correction: np.ndarray, existing_faces: int
                      ) -> tuple[Mesh | None, bool]:
    """Mesh uncaptured depth in object coordinates within a fixed face budget."""
    remaining = MAX_MODEL_FACES - int(existing_faces)
    h, w = depth.shape
    if remaining < 2 or not np.any(uncovered):
        return None, bool(np.any(uncovered) and remaining < 2)
    stride = max(1, int(np.ceil(np.sqrt((2.0 * max(1, h - 1) * max(1, w - 1)) / remaining))))
    while stride <= max(h, w):
        camera_mesh = mesh_from_depth(depth, uncovered, K, erode_px=1, stride=stride)
        if len(camera_mesh.faces) <= remaining:
            if len(camera_mesh.faces) == 0:
                return None, stride > 1
            T_obj_cam = invert_pose(pose) @ correction
            vertices = transform(T_obj_cam, camera_mesh.vertices)
            attrs = dict(camera_mesh.attributes)
            attrs["uv_ref"] = np.full((len(vertices), 2), np.nan, dtype=float)
            attrs["obj_ref"] = vertices.copy()
            return Mesh(vertices, camera_mesh.faces, attrs), stride > 1
        stride += 1
    return None, True


def display_reference_coordinates(mesh: Mesh, r: RenderOutput, out: WrapOutput,
                                  diag: dict) -> None:
    """Replace ray-hit object points and normals with ``obj_ref`` interpolation (Exp 6's rule).

    For a mesh whose vertices have moved: the hit face and barycentric weights come from the
    moved ``mesh`` (as rendered in ``r``); the coordinates come from the vertices'
    creation-time positions (``obj_ref``). Pixels whose face has no finite reference keep the
    ray-hit values and are counted in ``diag["obj_ref_fallback_px"]``. Edits ``out`` in place.
    """
    obj_ref = mesh.attributes.get("obj_ref")
    valid = np.asarray(out.valid, bool)
    if out.obj_xyz is None or not valid.any():
        return
    if obj_ref is None:
        diag["obj_ref_fallback_px"] = int(valid.sum())
        return
    pixels = np.flatnonzero(valid.reshape(-1))
    tri = np.asarray(r.tri_id, int).reshape(-1)[pixels]
    corners = np.asarray(obj_ref, float)[mesh.faces[tri]]                # (n, 3, 3)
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


class MemoryMethod(PnPMethod):
    """PnP with a permanent anchor or viewpoint-diverse keyframes.

    All variants use object coordinates and triplanar texturing. ``prev_only``
    retains ordinary PnP behavior; the other variants retry lost frames through
    guarded descriptor matching. Only ``keyframes`` launches scheduled depth and
    surface-extension jobs.
    """

    name = "memory"
    # Minimum depth-alignment fitness for a surface extension. Exp 5's value; subclasses with
    # a different alignment estimator (Img3DMethod) override it.
    _extension_min_fitness = EXTENSION_MIN_FITNESS

    def __init__(self, variant: Literal["prev_only", "anchor0", "keyframes"],
                 schedule: str | None = None, trigger_parameters: dict | None = None,
                 **pnp_kwargs):
        if variant not in ("prev_only", "anchor0", "keyframes"):
            raise ValueError("variant must be 'prev_only', 'anchor0', or 'keyframes'")
        requested_mapping = pnp_kwargs.pop("mapping", "triplanar")
        if requested_mapping != "triplanar":
            raise ValueError("MemoryMethod requires mapping='triplanar' and object coordinates")
        if variant != "keyframes" and schedule is not None:
            raise ValueError("update schedules are only supported by variant='keyframes'")
        if trigger_parameters is not None and schedule != "triggered":
            raise ValueError("trigger_parameters require the triggered schedule")
        super().__init__(mapping="triplanar", **pnp_kwargs)
        self.variant = variant
        self.schedule_name = schedule
        self.schedule: Schedule | None = (make_schedule(schedule, trigger_parameters=trigger_parameters)
                                          if schedule else None)
        self.name = f"memory_{variant}" + (f"_{schedule}" if schedule else "")
        if trigger_parameters is not None:
            p = trigger_parameters
            def tag(value):
                return str(value).replace(".", "p").replace("-", "m")
            self.name += (f"_min{tag(p['min_inliers'])}_rise{tag(p['reproj_rise'])}"
                          f"_w{tag(p['window'])}_cov{tag(p['min_coverage'])}"
                          f"_gap{tag(p['min_gap'])}")
        self.keyframes = KeyframeStore(max_keyframes=1 if variant == "anchor0" else 8)
        self.worker = None
        self._generation = 0
        self._last_launch: int | None = None
        self._reproj_history: list[float] = []
        self._last_schedule_reason: str | None = None

    def initialize(self, init: InitData) -> None:
        super().initialize(init)
        # Creation-time object coordinates; only methods that move vertices read them.
        self._mesh = attach_obj_ref(self._mesh)
        self.keyframes = KeyframeStore(max_keyframes=1 if self.variant == "anchor0" else 8)
        if self.variant != "prev_only":
            gray = cv2.cvtColor(init.frame, cv2.COLOR_RGB2GRAY)
            initial_render = self.renderer.render(self._mesh, np.eye(4), self._K)
            self.keyframes.add(_keyframe_from_render(
                0, np.eye(4), gray, np.asarray(init.mask, bool), initial_render))
        self._init = init
        self._generation = int(getattr(self.worker, "generation", 0))
        self._last_launch = None
        self._reproj_history = []

    def _render_output(self, r: RenderOutput, mask: np.ndarray, T: np.ndarray,
                       diag: dict) -> WrapOutput:
        out = super()._render_output(r, mask, T, diag)
        uv_ref = self._mesh.attributes.get("uv_ref")
        secondary = np.full((*mask.shape, 2), np.nan, dtype=np.float32)
        if uv_ref is not None and len(self._mesh.faces) and out.valid.any():
            tri = np.asarray(r.tri_id, int).reshape(-1)
            pixels = np.flatnonzero(out.valid.reshape(-1) & (tri >= 0))
            if len(pixels):
                faces = self._mesh.faces[tri[pixels]]
                face_uv = np.asarray(uv_ref, float)[faces]
                finite_face = np.isfinite(face_uv).all(axis=(1, 2))
                pixels, face_uv = pixels[finite_face], face_uv[finite_face]
                if len(pixels):
                    uv_bary = np.asarray(r.bary, float).reshape(-1, 2)[pixels]
                    weights = np.column_stack((1.0 - uv_bary.sum(axis=1), uv_bary))
                    sampled = np.einsum("ni,nij->nj", weights, face_uv)
                    secondary.reshape(-1, 2)[pixels] = sampled.astype(np.float32)
        out.aux["uv_secondary"] = secondary
        diag["secondary_uv_valid_px"] = int(np.isfinite(secondary).all(axis=-1).sum())
        return out

    def _reset_live_tracks(self, frame: np.ndarray, mask: np.ndarray,
                           rendered: RenderOutput) -> int:
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        fresh, _ = self._detect(gray, mask, None)
        points_obj = _bilinear(rendered.obj_xyz, fresh)
        keep = np.isfinite(points_obj).all(axis=1)
        self.pts = np.zeros((0, 2), np.float32)
        self.points3d = _empty_points()
        self.ids = np.zeros(0, np.int64)
        self.heldout = np.zeros(0, bool)
        self._add_features(fresh[keep], points_obj[keep])
        self.inlier_ids = self.ids.copy()
        return int(keep.sum())

    def _on_lost(self, frame: np.ndarray, mask: np.ndarray, timestamp: float,
                 diagnostics: dict) -> WrapOutput:
        index = self._init.frame_index(timestamp)
        if self.worker is not None:
            self.worker.mark_lost(index)
        base = super()._on_lost(frame, mask, timestamp, diagnostics)
        if self.variant == "prev_only":
            return base

        started = time.perf_counter()
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        store = self.keyframes
        if self.variant == "anchor0":
            store = KeyframeStore(max_keyframes=1)
            if self.keyframes.all():
                store.add(self.keyframes.all()[0])
        pose, relocalization_diag = relocalize(
            gray, mask, store, self._K, self.pose,
            min_inliers=25, max_reproj=3.0, max_rot_change_deg=90.0,
        )
        diagnostics["relocalization"] = relocalization_diag
        diagnostics.setdefault("timings_ms", {})["relocalize"] = (time.perf_counter() - started) * 1e3
        if pose is None:
            return base

        if self.worker is not None:
            self.worker.clear_lost()
            self._generation = int(self.worker.generation)
        else:
            self._generation += 1
        diagnostics["generation"] = self._generation
        self.pose = pose
        rendered = self.renderer.render(self._mesh, pose, self._K)
        n_features = self._reset_live_tracks(frame, mask, rendered)
        n_matches = int(relocalization_diag.get("n_matches", 0))
        n_inliers = int(relocalization_diag.get("n_inliers", 0))
        diagnostics.update(
            n_tracks=len(self.ids), n_inliers=n_inliers,
            inlier_ratio=n_inliers / max(n_matches, 1),
            reproj_median_px=float(relocalization_diag.get("reproj_median_px", np.nan)),
            n_relocalized_features=n_features,
        )
        self._reproj_history.append(float(diagnostics["reproj_median_px"]))
        out = self._render_output(rendered, mask, pose, diagnostics)
        out.events.append("relocalized")
        return out

    def _build_depth_keyframe(self, frame_index: int, frame: np.ndarray, mask: np.ndarray,
                              pose: np.ndarray, mesh_snapshot: Mesh) -> DepthKeyframeResult:
        """Infer, align once on overlap, describe the view, and mesh unseen pixels."""
        alignment = self._align_update_depth(frame_index, frame, mask, pose, mesh_snapshot)
        return self._depth_keyframe_from_alignment(alignment, frame_index, frame, mask, pose,
                                                   mesh_snapshot)

    def _align_update_depth(self, frame_index: int, frame: np.ndarray, mask: np.ndarray,
                            pose: np.ndarray, mesh_snapshot: Mesh) -> UpdateDepthAlignment:
        """The update depth for ``frame_index`` and its p2plane alignment on the overlap."""
        depth_result = self._init.frame_depth(UPDATE_DEPTH_SOURCE, frame_index)
        depth = np.asarray(depth_result.depth, float)
        if depth.shape != mask.shape:
            raise ValueError(f"{self._init.clip_id}: update depth shape {depth.shape} != {mask.shape}")
        renderer = make_renderer(cache_size=2)
        rendered = renderer.render(mesh_snapshot, pose, self._K)
        overlap = (mask & rendered.hit & np.isfinite(depth) & np.isfinite(rendered.depth)
                   & (depth > 0) & (rendered.depth > 0))
        diagonal = float(np.linalg.norm(np.ptp(mesh_snapshot.vertices, axis=0)))
        diagonal = max(diagonal, 1e-3)
        voxel = max(diagonal * 0.01, 1e-4)
        max_dist = max(diagonal * 0.03, 1e-3)
        normal_radius = max(diagonal * EXTENSION_MAX_NORMAL_RADIUS_FRAC, voxel * 2.0)
        source = voxel_downsample(masked_cloud(depth, overlap, self._K, rgb=frame,
                                               erode_px=0, grad_thresh=3.0), voxel)
        target = voxel_downsample(masked_cloud(rendered.depth, overlap, self._K,
                                               erode_px=0, grad_thresh=3.0), voxel)
        fitness, rmse, correction = 0.0, float("nan"), np.eye(4)
        identity_fitness = _identity_fitness(source, target, max_dist)
        view_ray = None
        if len(target.points):
            centroid = np.asarray(target.points).mean(axis=0)
            view_ray = centroid / max(float(np.linalg.norm(centroid)), 1e-12)
        icp_ran = min(len(source.points), len(target.points)) >= 30
        if icp_ran:
            target = estimate_normals(target, normal_radius)
            aligned = self._register_update(source, target, max_dist)
            fitness, rmse = float(aligned.fitness), float(aligned.rmse)
            if np.isfinite(aligned.T).all():
                correction = aligned.T
        return UpdateDepthAlignment(depth=depth, rendered=rendered, renderer=renderer,
                                    fitness=fitness, rmse=rmse, correction=correction,
                                    overlap_points=len(source.points),
                                    identity_fitness=identity_fitness, diagonal=diagonal,
                                    icp_ran=icp_ran, view_ray=view_ray)

    def _extension_accepted(self, fitness: float, report: dict) -> bool:
        """Whether an alignment is good enough to mesh (and merge) uncovered pixels."""
        del report
        return fitness >= self._extension_min_fitness

    def _register_update(self, source, target, max_dist: float) -> RegResult:
        """Rigidly align the update-depth cloud (``source``) to the snapshot render
        (``target``, with normals). Exp 5: 6-DOF point-to-plane ICP from the identity."""
        return register(source, target, "p2plane", np.eye(4), max_dist=max_dist, iters=30)

    def _depth_keyframe_from_alignment(self, alignment: UpdateDepthAlignment, frame_index: int,
                                       frame: np.ndarray, mask: np.ndarray, pose: np.ndarray,
                                       mesh_snapshot: Mesh) -> DepthKeyframeResult:
        """Mesh uncovered mask pixels (at fitness >= ``_extension_min_fitness``) and describe
        the view."""
        extension = None
        capped = False
        uncovered = mask & ~alignment.rendered.hit
        if self._extension_accepted(alignment.fitness, alignment.report()) and np.any(uncovered):
            extension, capped = _new_surface_mesh(alignment.depth, uncovered, self._K, pose,
                                                  alignment.correction, len(mesh_snapshot.faces))
        combined = (Mesh.merged([mesh_snapshot, extension]) if extension is not None
                    else mesh_snapshot)
        key_render = alignment.renderer.render(combined, pose, self._K)
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        keyframe = _keyframe_from_render(frame_index, pose, gray, mask, key_render)
        return DepthKeyframeResult(
            keyframe=keyframe, extension=extension, fitness=alignment.fitness,
            rmse=alignment.rmse, overlap_points=alignment.overlap_points,
            extension_faces=0 if extension is None else len(extension.faces),
            extension_capped=capped, alignment=alignment.report(),
        )

    def _integrate_ready(self, timestamp: float, out: WrapOutput) -> bool:
        if self.worker is None:
            return False
        index = self._init.frame_index(timestamp)
        changed = False
        for result in self.worker.poll(index):
            if result.job.kind != "depth_keyframe":
                changed |= self._integrate_other_job(result, timestamp, out)
                continue
            if result.error or not isinstance(result.value, DepthKeyframeResult):
                continue
            value = result.value
            if len(value.keyframe.points_obj) >= 4:
                self.keyframes.add(value.keyframe)
                out.events.append("keyframe_added")
                changed = True
                self._on_keyframe_added(value.keyframe, result, timestamp, out)
            else:
                self._on_keyframe_too_small(result, out)
            if (value.extension is not None
                    and self._extension_accepted(value.fitness, value.alignment)):
                self._mesh = Mesh.merged([self._mesh, value.extension])
                out.events.append(f"surface_extended:{value.extension_faces}")
                changed = True
            if value.extension_capped:
                out.events.append("extension_capped")
            out.events.append(f"async_integrated:depth_keyframe@{result.job.src_frame}")
            out.diagnostics["last_depth_keyframe"] = {
                "src_frame": result.job.src_frame, "fitness": value.fitness,
                "rmse": value.rmse, "overlap_points": value.overlap_points,
                "keyframe_points": len(value.keyframe.points_obj),
                "extension_faces": value.extension_faces,
                "extension_capped": value.extension_capped,
                **value.alignment,
            }
        return changed

    def _integrate_other_job(self, result: JobResult, timestamp: float,
                             out: WrapOutput) -> bool:
        """Hook for subclasses that add another bounded asynchronous job kind."""
        del result, timestamp, out
        return False

    def _on_keyframe_added(self, keyframe: Keyframe, result: JobResult,
                           timestamp: float, out: WrapOutput) -> None:
        """Hook called after a completed depth job adds a keyframe to the store."""
        del keyframe, result, timestamp, out

    def _on_keyframe_too_small(self, result: JobResult, out: WrapOutput) -> None:
        """Hook called when a completed depth job's keyframe has too few points to add."""
        del result, out

    def _launch_update(self, frame: np.ndarray, mask: np.ndarray, timestamp: float,
                       out: WrapOutput) -> None:
        if self.variant != "keyframes" or self.schedule is None or self.worker is None or out.lost:
            return
        diag = out.diagnostics
        reproj = diag.get("reproj_median_px")
        self._reproj_history.append(float(reproj) if reproj is not None else float("nan"))
        coverage = float((out.valid & mask).sum()) / max(int(mask.sum()), 1)
        diag["model_coverage_frac"] = coverage
        diag["reproj_history"] = self._reproj_history[-(self.schedule_window + 1):]
        index = self._init.frame_index(timestamp)
        inlier_ratio = diag.get("inlier_ratio", 0.0)
        try:
            inlier_ratio = float(inlier_ratio)
        except (TypeError, ValueError, OverflowError):
            inlier_ratio = 0.0
        if not np.isfinite(inlier_ratio) or inlier_ratio < 0.5:
            diag["update_skip"] = "inlier_ratio"
            return
        if not self.schedule.should_launch(index, diag, self._last_launch):
            return
        mesh_snapshot = self._mesh
        frame_copy, mask_copy = np.asarray(frame).copy(), np.asarray(mask, bool).copy()
        pose_copy = np.asarray(out.pose, float).copy()
        generation = int(getattr(self.worker, "generation", self._generation))
        job = Job(
            kind="depth_keyframe", src_frame=index, src_timestamp=float(timestamp),
            src_pose=pose_copy, generation=generation,
            fn=lambda: self._build_depth_keyframe(index, frame_copy, mask_copy,
                                                 pose_copy, mesh_snapshot),
        )
        if self.worker.submit(job):
            self._last_launch = index
            out.events.append("keyframe_update_started")
            diag["update_launched"] = True
        else:
            diag["update_skip"] = "worker_busy"

    @property
    def schedule_window(self) -> int:
        return int(getattr(self.schedule, "window", 0) or 0)

    def update(self, frame: np.ndarray, mask: np.ndarray, timestamp: float) -> WrapOutput:
        mask = np.asarray(mask, bool)
        out = super().update(frame, mask, timestamp)
        if out.lost:
            return out
        changed = self._integrate_ready(timestamp, out)
        if changed and out.pose is not None:
            events = list(out.events)
            diagnostics = dict(out.diagnostics)
            rendered = self.renderer.render(self._mesh, out.pose, self._K)
            out = self._render_output(rendered, mask, out.pose, diagnostics)
            out.events.extend(events)
        self._launch_update(frame, mask, timestamp, out)
        return out
