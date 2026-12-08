"""``depthfit``: Exp 5's keyframe memory with the extension's depth alignment replaced
(Experiment 12).

Exp 5 aligns each update depth (DA-V2 relative, mapped to frame-0 Depth Pro units by one
frame-0 affine fit) to the mesh snapshot rendered at the PnP pose with 6-DOF point-to-plane
ICP from the identity. On the Exp 11 clips that step mostly fails: once the object turns,
the update depth sits 3-14% of the object diagonal off the mesh (outside ICP's 3% match
radius), and on cylinders ICP spins about the symmetry axis (30-75 degree "corrections").
Few extensions pass the fitness gate and some that pass are rotated.

Here PnP owns the pose, and the alignment fits the *depth* instead:

1. Fit ``z_mesh ~ a * z_update + b`` on the overlap (eroded, trimmed least squares). The
   unknowns are the per-frame scale and shift that a relative depth model leaves free.
2. Run the same point-to-plane ICP on the refitted depth, but accept its correction only
   if it is small (``max_rot_deg``, ``max_t_frac`` of the diagonal); otherwise keep the
   identity, i.e. trust the PnP pose.
3. Fitness for the extension gate is measured after steps 1-2 (same 0.6 gate as Exp 5).

``seam=True`` (``depthfit2``) also fixes the extension mesher. Exp 5 meshes ``mask & ~hit``
eroded 1 px at a stride set by a 250k-face budget (stride 2 after the frame-0 mesh), and a
quad needs all 4 corners valid, so the thin strips of new surface that appear along the
old mesh's edge produce no faces and stay uncovered for good. With ``seam=True`` the
uncovered region is dilated ``SEAM_DILATE_PX`` into the mask (new pieces overlap the old
mesh instead of leaving a crack), meshed at stride 1 with no erosion, under a
``SEAM_FACE_BUDGET`` budget. It also scales the alignment by the frame-0 robust diagonal
(not the snapshot's bounding box, which one background pixel in an extension inflates,
collapsing every later job's clouds to ~40 points), and drops extension pixels outside the
visible model's depth range +- ``SEAM_DEPTH_BAND`` diagonals.

Everything else (PnP, loss gates, SIFT relocalization, keyframes, async jobs, meshing of
uncovered pixels, triplanar output) is inherited unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..camera import rotation_angle_deg
from ..mesh import Mesh, mesh_from_depth
from ..pointcloud import estimate_normals, masked_cloud, voxel_downsample
from ..render import Open3DRaycastRenderer
from ..camera import invert_pose, transform
from .memory import (EXTENSION_MAX_NORMAL_RADIUS_FRAC, UPDATE_DEPTH_SOURCE, DepthKeyframeResult,
                     MemoryMethod, UpdateDepthAlignment, _identity_fitness,
                     _keyframe_from_render)
from .schedules import FROZEN_TRIGGER_PARAMETERS

FIT_ERODE_PX = 3
FIT_TRIM = 0.8
FIT_MIN_PX = 200
SEAM_DILATE_PX = 2
SEAM_FACE_BUDGET = 1_000_000
SEAM_DEPTH_BAND = 0.25      # extension pixels must lie within the visible model's depth
                            # range +- this fraction of the frame-0 diagonal


def fit_depth_affine(z_src: np.ndarray, z_dst: np.ndarray, iters: int = 4,
                     trim: float = FIT_TRIM) -> tuple[float, float, float]:
    """Trimmed least squares ``z_dst ~ a * z_src + b``. Returns (a, b, median |residual|)."""
    keep = np.ones(len(z_src), bool)
    a, b = 1.0, 0.0
    for _ in range(iters):
        A = np.column_stack([z_src[keep], np.ones(keep.sum())])
        a, b = np.linalg.lstsq(A, z_dst[keep], rcond=None)[0]
        r = np.abs(a * z_src + b - z_dst)
        keep = r <= np.quantile(r, trim)
    return float(a), float(b), float(np.median(np.abs(a * z_src + b - z_dst)))


@dataclass
class DepthFitAlignment(UpdateDepthAlignment):
    fit_a: float = float("nan")
    fit_b: float = float("nan")
    fit_px: int = 0
    fit_residual_frac: float = float("nan")
    icp_rot_deg: float = float("nan")
    icp_t_frac: float = float("nan")
    icp_accepted: bool = False

    def report(self) -> dict:
        return {**super().report(), "fit_a": self.fit_a, "fit_b_frac": self.fit_b / self.diagonal,
                "fit_px": self.fit_px, "fit_residual_frac": self.fit_residual_frac,
                "icp_rot_deg": self.icp_rot_deg, "icp_t_frac": self.icp_t_frac,
                "icp_accepted": self.icp_accepted}


class DepthFitMemoryMethod(MemoryMethod):
    """Keyframe memory whose surface extension fits per-frame depth scale/shift at the
    PnP pose (see the module docstring)."""

    def __init__(self, schedule: str = "fixed_5", max_rot_deg: float = 5.0,
                 max_t_frac: float = 0.03, seam: bool = False, **pnp_kwargs):
        trig = dict(FROZEN_TRIGGER_PARAMETERS) if schedule == "triggered" else None
        super().__init__("keyframes", schedule=schedule, trigger_parameters=trig, **pnp_kwargs)
        self.max_rot_deg, self.max_t_frac = float(max_rot_deg), float(max_t_frac)
        self.seam = bool(seam)
        self.name = f"depthfit{'2' if seam else ''}_{schedule}"

    def initialize(self, init) -> None:
        super().initialize(init)
        v = np.asarray(self._mesh.vertices, float)
        lo, hi = np.percentile(v, 1, axis=0), np.percentile(v, 99, axis=0)
        self._diag0 = max(float(np.linalg.norm(hi - lo)), 1e-3)

    def _depth_keyframe_from_alignment(self, alignment, frame_index, frame, mask, pose,
                                       mesh_snapshot):
        if not self.seam:
            return super()._depth_keyframe_from_alignment(alignment, frame_index, frame, mask,
                                                          pose, mesh_snapshot)
        extension, capped = None, False
        hit = alignment.rendered.hit
        uncovered = mask & ~hit
        if self._extension_accepted(alignment.fitness, alignment.report()) and uncovered.any():
            k = np.ones((2 * SEAM_DILATE_PX + 1,) * 2, np.uint8)
            region = mask & cv2.dilate(uncovered.astype(np.uint8), k).astype(bool)
            zr = alignment.rendered.depth[hit & mask & np.isfinite(alignment.rendered.depth)]
            if len(zr):
                lo = np.percentile(zr, 2) - SEAM_DEPTH_BAND * self._diag0
                hi = np.percentile(zr, 98) + SEAM_DEPTH_BAND * self._diag0
                with np.errstate(invalid="ignore"):
                    region &= (alignment.depth >= lo) & (alignment.depth <= hi)
            cam = mesh_from_depth(alignment.depth, region, self._K, erode_px=0, stride=1)
            room = SEAM_FACE_BUDGET - len(mesh_snapshot.faces)
            capped = len(cam.faces) > room
            if len(cam.faces) and not capped:
                v = transform(invert_pose(pose) @ alignment.correction, cam.vertices)
                attrs = dict(cam.attributes)
                attrs["uv_ref"] = np.full((len(v), 2), np.nan)
                attrs["obj_ref"] = v.copy()
                extension = Mesh(v, cam.faces, attrs)
        combined = Mesh.merged([mesh_snapshot, extension]) if extension is not None else mesh_snapshot
        key_render = alignment.renderer.render(combined, pose, self._K)
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        keyframe = _keyframe_from_render(frame_index, pose, gray, mask, key_render)
        return DepthKeyframeResult(
            keyframe=keyframe, extension=extension, fitness=alignment.fitness,
            rmse=alignment.rmse, overlap_points=alignment.overlap_points,
            extension_faces=0 if extension is None else len(extension.faces),
            extension_capped=capped, alignment=alignment.report())

    def _align_update_depth(self, frame_index: int, frame: np.ndarray, mask: np.ndarray,
                            pose: np.ndarray, mesh_snapshot: Mesh) -> UpdateDepthAlignment:
        raw = np.asarray(self._init.frame_depth(UPDATE_DEPTH_SOURCE, frame_index).depth, float)
        if raw.shape != mask.shape:
            raise ValueError(f"{self._init.clip_id}: update depth shape {raw.shape} != {mask.shape}")
        renderer = Open3DRaycastRenderer(cache_size=2)
        rendered = renderer.render(mesh_snapshot, pose, self._K)
        # Exp 5 uses the snapshot's bounding-box diagonal, which one outlier extension
        # vertex (a mask-edge pixel on the background) inflates for every later job; with
        # seam=True use the frame-0 robust (1-99th percentile) diagonal instead.
        if self.seam:
            diagonal = self._diag0
        else:
            diagonal = max(float(np.linalg.norm(np.ptp(mesh_snapshot.vertices, axis=0))), 1e-3)
        voxel = max(diagonal * 0.01, 1e-4)
        max_dist = max(diagonal * 0.03, 1e-3)
        normal_radius = max(diagonal * EXTENSION_MAX_NORMAL_RADIUS_FRAC, voxel * 2.0)

        def overlap_of(depth):
            return (mask & rendered.hit & np.isfinite(depth) & np.isfinite(rendered.depth)
                    & (depth > 0) & (rendered.depth > 0))

        # 1. per-frame depth scale/shift against the mesh at the PnP pose
        fit_region = cv2.erode(overlap_of(raw).astype(np.uint8),
                               np.ones((2 * FIT_ERODE_PX + 1,) * 2, np.uint8)).astype(bool)
        depth, a, b, res = raw, float("nan"), float("nan"), float("nan")
        n_fit = int(fit_region.sum())
        if n_fit >= FIT_MIN_PX:
            a, b, res = fit_depth_affine(raw[fit_region], rendered.depth[fit_region])
            if a > 0 and np.isfinite(a) and np.isfinite(b):
                with np.errstate(invalid="ignore"):
                    depth = a * raw + b
                depth = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
            else:
                a = b = float("nan")

        overlap = overlap_of(depth)
        source = voxel_downsample(masked_cloud(depth, overlap, self._K, rgb=frame,
                                               erode_px=0, grad_thresh=3.0), voxel)
        target = voxel_downsample(masked_cloud(rendered.depth, overlap, self._K,
                                               erode_px=0, grad_thresh=3.0), voxel)
        view_ray = None
        if len(target.points):
            c = np.asarray(target.points).mean(axis=0)
            view_ray = c / max(float(np.linalg.norm(c)), 1e-12)

        # 2. small rigid correction only
        correction, rot, tf, accepted = np.eye(4), float("nan"), float("nan"), False
        icp_ran = min(len(source.points), len(target.points)) >= 30
        if icp_ran:
            target = estimate_normals(target, normal_radius)
            aligned = self._register_update(source, target, max_dist)
            if np.isfinite(aligned.T).all():
                rot = float(rotation_angle_deg(aligned.T[:3, :3]))
                tf = float(np.linalg.norm(aligned.T[:3, 3]) / diagonal)
                if rot <= self.max_rot_deg and tf <= self.max_t_frac:
                    correction, accepted = aligned.T, True

        # 3. fitness after the fit (and accepted correction), for the extension gate
        identity_fitness = _identity_fitness(source, target, max_dist)
        if accepted:
            fitness, rmse = float(aligned.fitness), float(aligned.rmse)
        else:
            src_pts = np.asarray(source.points)
            if len(src_pts) and len(target.points):
                from scipy.spatial import cKDTree
                d, _ = cKDTree(np.asarray(target.points)).query(src_pts)
                inl = d <= max_dist
                fitness = float(inl.mean())
                rmse = float(np.sqrt((d[inl] ** 2).mean())) if inl.any() else float("nan")
            else:
                fitness, rmse = 0.0, float("nan")
        return DepthFitAlignment(
            depth=depth, rendered=rendered, renderer=renderer, fitness=fitness, rmse=rmse,
            correction=correction, overlap_points=len(source.points),
            identity_fitness=identity_fitness, diagonal=diagonal, icp_ran=icp_ran,
            view_ray=view_ray, fit_a=a, fit_b=b, fit_px=n_fit,
            fit_residual_frac=res / diagonal if np.isfinite(res) else float("nan"),
            icp_rot_deg=rot, icp_t_frac=tf, icp_accepted=accepted)
