"""Register an image-to-3D predicted mesh onto the frame-0 depth surface (Exp 10).

The fit is a similarity (scale, rotation, translation) from the model frame into
the frame-0 camera frame C0. The target is the depth cloud inside the object
mask. The source is only the mesh surface visible at the current guess, so the
back side of the mesh does not drag the fit.

Stages per start: outer rounds of visible-point selection with symmetric
point-to-plane similarity ICP, then a least-squares polish on rendered depth and
silhouette. Fitness is the smaller of the two inlier fractions (source to target
and target to source) so a small model cannot hide inside a large target.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Literal

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .camera import Intrinsics, transform
from .mesh import Mesh
from .pointcloud import Cloud, estimate_normals, masked_cloud, voxel_downsample
from .render import Open3DRaycastRenderer

N_ORIENTATIONS = 24
# Starting values; X7 retunes them on the tuning clip. Measured on the synthetic
# fixture (blobby asymmetric mesh, 160x120): the true pose with 1%-of-diameter depth
# noise scores fitness 0.84-0.85 / IoU 1.0; a 180-degree flipped fit scores IoU
# 0.83-0.89 (fitness 0.57-0.96); a scaled sphere scores fitness 0.65 / IoU 0.86.
# IoU 0.93 and fitness 0.75 sat between those with margin on both sides.
# Frozen in Task X7 Step 2: the SAM 3D build of the tuning clip
# (asymmetric_turn_return_seed0, gt mask) registers at fitness 0.975 / IoU 0.908
# (multistart; the model's own pose gives IoU 0.883), so the IoU gate is set just
# below it, at 0.90. That still rejects the fixture's flipped fits (IoU <= 0.89) and
# the sphere (0.86), with a thinner margin than before.
FIT_MIN_FITNESS = 0.75
FIT_MIN_IOU = 0.90

# Outer rounds: (correspondence distance, ICP iterations) as fractions of the target extent.
_ROUNDS = ((0.25, 10), (0.12, 10), (0.06, 10), (0.04, 10))
_VOXEL_FRAC = 0.03
_MAX_SRC = 6000
_ERODE_PX = 2
_BACK_WEIGHT = 4
_EVAL_DIST_FRAC = 0.015
_NORMAL_RADIUS_FRAC = 0.06
_CLIP_FRAC = 0.1
_REFINE_MAXFEV = 100
_FD_STEPS = (0.001, 0.002, 0.005)
_XOR_WEIGHT = 0.3
_REFINE_TOP = 2
_WORK_SIDE = 160  # longest side of the working view for ICP, evaluation and the fine polish
_COARSE_SIDE = 64
_VIEW_PAD = 0.15  # padding around the mask bounding box, as a fraction of its size

_RENDERER = Open3DRaycastRenderer()


@dataclass
class FitResult:
    """Similarity T (scale folded into the rotation) mapping model points into C0."""

    T: np.ndarray
    scale: float
    fitness: float
    rmse: float
    silhouette_iou: float
    init_used: Literal["model_pose", "multistart"]
    n_starts: int
    passed: bool
    ms: float
    pose_fit: dict | None = None  # the model-pose attempt: fitness, IoU, failed gates


def _cube_rotations() -> list[np.ndarray]:
    rotations = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            R = np.zeros((3, 3))
            for row, (col, sign) in enumerate(zip(perm, signs)):
                R[row, col] = sign
            if np.linalg.det(R) > 0:
                rotations.append(R)
    assert len(rotations) == N_ORIENTATIONS
    return rotations


_ROTATIONS = _cube_rotations()


def _scale_of(T: np.ndarray) -> float:
    return float(np.cbrt(np.linalg.det(T[:3, :3])))


@dataclass
class _View:
    """Mask-cropped, subsampled copy of the frame: its intrinsics, depth and mask.

    Subsampled pixel i is original pixel offset + step * i, so intrinsics scale
    exactly (fx / step, cx shifted then divided) and odd sizes need no special case.
    """

    K: Intrinsics
    depth: np.ndarray
    mask: np.ndarray


def _view(K: Intrinsics, depth: np.ndarray, mask: np.ndarray, max_side: int) -> _View:
    ys, xs = np.nonzero(mask)
    pad_y = int(np.ceil(_VIEW_PAD * (ys.max() - ys.min() + 1))) + 2
    pad_x = int(np.ceil(_VIEW_PAD * (xs.max() - xs.min() + 1))) + 2
    y0, y1 = max(ys.min() - pad_y, 0), min(ys.max() + pad_y + 1, mask.shape[0])
    x0, x1 = max(xs.min() - pad_x, 0), min(xs.max() + pad_x + 1, mask.shape[1])
    step = max(1, int(np.ceil(max(y1 - y0, x1 - x0) / max_side)))
    d = np.asarray(depth, dtype=float)[y0:y1:step, x0:x1:step]
    m = mask[y0:y1:step, x0:x1:step]
    Kv = replace(
        K, fx=K.fx / step, fy=K.fy / step, cx=(K.cx - x0) / step, cy=(K.cy - y0) / step,
        width=d.shape[1], height=d.shape[0],
    )
    return _View(Kv, d, m)


def _visible_points(mesh: Mesh, T: np.ndarray, K: Intrinsics, voxel: float | None) -> Cloud | None:
    """Mesh surface points (in C0, at guess T) seen by the camera.

    With `voxel=None` every hit pixel is kept (dense, for evaluation); otherwise
    the points are voxel-downsampled. Either way at most _MAX_SRC rows are kept.
    """
    moved = mesh.with_vertices(transform(T, mesh.vertices))
    out = _RENDERER.render(moved, np.eye(4), K)
    hit = out.hit
    if not hit.any():
        return None
    points = out.obj_xyz[hit]
    pixels = np.argwhere(hit)[:, ::-1]
    cloud = Cloud(points, None, None, pixels)
    if voxel is not None:
        cloud = voxel_downsample(cloud, voxel)
    if len(cloud.points) > _MAX_SRC:
        keep = np.linspace(0, len(cloud.points) - 1, _MAX_SRC).astype(int)
        cloud = Cloud(cloud.points[keep], None, None, cloud.pixels[keep])
    return cloud


def _iou(mesh: Mesh, T: np.ndarray, mask: np.ndarray, K: Intrinsics) -> float:
    moved = mesh.with_vertices(transform(T, mesh.vertices))
    hit = _RENDERER.render(moved, np.eye(4), K).hit
    union = np.logical_or(hit, mask).sum()
    return float(np.logical_and(hit, mask).sum() / union) if union else 0.0


def _p2plane_step(cur, dst, normals, tree_dst, max_dist, center):
    """One linearized similarity update from point-to-plane and reverse point pairs.

    Forward: each visible source point to its nearest target point, measured along
    the target normal (this is what lets the model slide tangentially into place,
    which same-pixel pairs cannot). Backward: target points to their nearest source
    point, point-to-point, weighted so uncovered target pulls the model over it.
    Returns a 4x4 similarity or None when too few pairs survive the gate.
    """
    p = cur - center
    d_f, i_f = tree_dst.query(cur)
    ok_f = d_f <= max_dist
    d_b, i_b = cKDTree(cur).query(dst)
    ok_b = d_b <= max_dist
    if ok_f.sum() + ok_b.sum() < 6:
        return None
    pf, qf, nf = p[ok_f], dst[i_f[ok_f]] - center, normals[i_f[ok_f]]
    rows = [np.hstack((np.cross(pf, nf), np.sum(pf * nf, 1, keepdims=True), nf))]
    rhs = [np.sum(nf * (qf - pf), axis=1)]
    pb, qb = p[i_b[ok_b]], dst[ok_b] - center
    w = np.sqrt(_BACK_WEIGHT / 3.0)
    for axis in range(3):
        e = np.zeros(3)
        e[axis] = 1.0
        # omega x p . e = omega . (p x e)
        rows.append(w * np.hstack((np.cross(pb, e), pb[:, axis:axis + 1], np.tile(e, (len(pb), 1)))))
        rhs.append(w * (qb - pb)[:, axis])
    x, *_ = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)
    if not np.all(np.isfinite(x)) or 1.0 + x[3] <= 0.1:
        return None
    omega, ds, t = x[:3], x[3], x[4:]
    S = np.eye(4)
    S[:3, :3] = (1.0 + ds) * Rotation.from_rotvec(omega).as_matrix()
    S[:3, 3] = t
    C = np.eye(4)
    C[:3, 3] = center
    return C @ S @ np.linalg.inv(C)


def _sym_icp(src, dst, normals, max_dist: float, iters: int, center):
    """Symmetric point-to-plane similarity ICP; returns (delta 4x4, fitness, rmse).

    One-sided ICP lets a small model slide into any patch of the target and report
    a perfect fit, so fitness is the smaller of the source-to-target and
    target-to-source inlier fractions.
    """
    delta = np.eye(4)
    cur = src
    tree_dst = cKDTree(dst)
    for _ in range(iters):
        step = _p2plane_step(cur, dst, normals, tree_dst, max_dist, center)
        if step is None:
            return delta, 0.0, 0.0
        cur = transform(step, cur)
        delta = step @ delta
        if np.linalg.norm(step - np.eye(4)) < 1e-5:
            break
    d_f, _ = tree_dst.query(cur)
    d_b, _ = cKDTree(cur).query(dst)
    ok = d_f <= max_dist
    rmse = float(np.sqrt(np.mean(d_f[ok] ** 2))) if ok.any() else 0.0
    return delta, float(min(ok.mean(), (d_b <= max_dist).mean())), rmse


def _icp_rounds(mesh, T0, cloud, extent, K):
    """Outer rounds of visible-point selection plus similarity ICP; returns the new T."""
    T = np.asarray(T0, dtype=float).copy()
    for dist_frac, iters in _ROUNDS:
        src = _visible_points(mesh, T, K, _VOXEL_FRAC * extent)
        if src is None:
            return T
        delta, fitness, _ = _sym_icp(
            src.points, cloud.points, cloud.normals, dist_frac * extent, iters, cloud.points.mean(0)
        )
        if fitness == 0.0:
            return T
        T = delta @ T
    return T


def _refine(mesh, T0, view, extent, center, fd_steps=(0.005,)):
    """Polish T by least squares on rendered depth and silhouette disagreement.

    Residuals are clipped depth differences where both the render and the mask
    cover a pixel, plus a fixed penalty per silhouette-mismatch pixel. The render
    is piecewise constant at silhouette edges, so the finite-difference step
    matters; each step in `fd_steps` is tried and the lowest final cost wins.
    `view` bounds the image size, hence the cost, at any frame resolution.
    """
    Kh, depth_h, mask_h = view.K, np.nan_to_num(view.depth, nan=0.0), view.mask
    clip = _CLIP_FRAC * extent
    steps = np.array([0.1, 0.1, 0.1, 0.1, 0.03 * extent, 0.03 * extent, 0.03 * extent])
    pivot = np.eye(4)
    pivot[:3, 3] = center

    def delta_of(x):
        x = x * steps
        D = np.eye(4)
        D[:3, :3] = np.exp(x[3]) * Rotation.from_rotvec(x[:3]).as_matrix()
        D[:3, 3] = x[4:]
        return pivot @ D @ np.linalg.inv(pivot)

    def residuals(x):
        T = delta_of(x) @ T0
        hit = _RENDERER.render(mesh.with_vertices(transform(T, mesh.vertices)), np.eye(4), Kh)
        both = hit.hit & mask_h
        depth_term = np.where(both, np.minimum(np.abs(hit.depth - depth_h), clip), 0.0)
        xor_term = (hit.hit ^ mask_h) * (_XOR_WEIGHT * clip)
        return np.concatenate((depth_term.ravel(), xor_term.ravel())) / clip

    best = None
    for fd in fd_steps:
        res = least_squares(residuals, np.zeros(7), diff_step=fd, max_nfev=_REFINE_MAXFEV)
        if best is None or res.cost < best.cost:
            best = res
    return delta_of(best.x) @ T0, float(best.cost)


def _polish(mesh, T, coarse, fine, extent, center):
    """Coarse-view pass, then a fine-view pass over several difference steps.

    Returns (T, cost); costs are comparable across calls.
    """
    T, _ = _refine(mesh, T, coarse, extent, center)
    return _refine(mesh, T, fine, extent, center, fd_steps=_FD_STEPS)


def _evaluate(mesh, T, cloud, valid, extent, view):
    """Fitness, RMSE and silhouette IoU at T, measured on the dense visible surface.

    Source points are every rendered pixel (not a voxel sample, which would cap the
    score at a perfect fit). Forward: source points on target pixels to the nearest
    target point. Backward: target points to the nearest source point. Fitness is
    the smaller inlier fraction, with the gate widened to 1.5 pixel spacings so
    a noise-free exact fit scores near 1. RMSE is over the unweighted forward pairs.
    """
    src = _visible_points(mesh, T, view.K, None)
    if src is None:
        return 0.0, 0.0, 0.0
    pixel = float(np.median(cloud.points[:, 2])) / view.K.fx
    gate = max(_EVAL_DIST_FRAC * extent, 1.5 * pixel)
    on_target = valid[src.pixels[:, 1], src.pixels[:, 0]]
    if not on_target.any():
        return 0.0, 0.0, _iou(mesh, T, view.mask, view.K)
    d_f, _ = cKDTree(cloud.points).query(src.points[on_target])
    d_b, _ = cKDTree(src.points).query(cloud.points)
    ok = d_f <= gate
    rmse = float(np.sqrt(np.mean(d_f[ok] ** 2))) if ok.any() else 0.0
    fitness = float(min(ok.mean(), (d_b <= gate).mean()))
    return fitness, rmse, _iou(mesh, T, view.mask, view.K)


def _start_transform(R: np.ndarray, mesh: Mesh, target_points: np.ndarray) -> np.ndarray:
    """Axis-aligned rotation, scale from the lateral bounding-box ratio, centroid translation."""
    rotated = mesh.vertices @ R.T
    lateral_model = np.linalg.norm(np.ptp(rotated[:, :2], axis=0))
    lateral_target = np.linalg.norm(np.ptp(target_points[:, :2], axis=0))
    scale = lateral_target / max(lateral_model, 1e-9)
    T = np.eye(4)
    T[:3, :3] = scale * R
    T[:3, 3] = target_points.mean(axis=0) - scale * rotated.mean(axis=0)
    return T


def register_prediction(
    mesh: Mesh,
    pose: np.ndarray | None,
    depth0: np.ndarray,
    mask0: np.ndarray,
    K: Intrinsics,
    *,
    min_fitness: float = FIT_MIN_FITNESS,
    min_iou: float = FIT_MIN_IOU,
) -> FitResult:
    """Fit the predicted mesh to the frame-0 depth inside the mask.

    Starts from `pose` (a 4x4 similarity, model frame to C0) when given. If there
    is no pose, or its fit misses the thresholds, runs ICP from the 24 axis-aligned
    rotations and keeps the start with the best fitness x silhouette IoU. A failed
    fit is returned with `passed=False`; no other surface is substituted.

    When a pose is given, `pose_fit` records that attempt (fitness, IoU, RMSE and the
    gates it failed, if any); it is None without a pose. If both paths fail, the
    better by fitness x IoU is returned, and `init_used` names the one returned.
    """
    started = perf_counter()
    mask0 = np.asarray(mask0, dtype=bool)
    if pose is not None:
        pose = np.asarray(pose, dtype=float)
        if pose.shape != (4, 4) or not np.all(np.isfinite(pose)) or np.linalg.det(pose[:3, :3]) <= 0:
            raise ValueError("pose must be a finite 4x4 similarity with positive determinant")

    def result(T, fitness, rmse, iou, used, n_starts, pose_fit):
        passed = bool(fitness >= min_fitness and iou >= min_iou)
        return FitResult(
            T, _scale_of(T), float(fitness), float(rmse), float(iou), used, n_starts,
            passed, (perf_counter() - started) * 1000, pose_fit,
        )

    def gates(fitness, iou):
        return [name for name, ok in (("fitness", fitness >= min_fitness), ("iou", iou >= min_iou)) if not ok]

    if not mask0.any():
        T = np.eye(4) if pose is None else pose
        # No target, so no start was run (n_starts=0).
        return result(T, 0.0, 0.0, 0.0, "model_pose" if pose is not None else "multistart", 0, None)
    work = _view(K, depth0, mask0, _WORK_SIDE)
    cloud = masked_cloud(work.depth, work.mask, work.K, erode_px=_ERODE_PX)
    if len(cloud.points) < 10:
        T = np.eye(4) if pose is None else pose
        return result(T, 0.0, 0.0, 0.0, "model_pose" if pose is not None else "multistart", 0, None)
    extent = float(np.linalg.norm(np.ptp(cloud.points, axis=0)))
    cloud = estimate_normals(cloud, _NORMAL_RADIUS_FRAC * extent)
    valid = np.zeros(work.mask.shape, dtype=bool)
    valid[cloud.pixels[:, 1], cloud.pixels[:, 0]] = True
    coarse = _view(K, depth0, mask0, _COARSE_SIDE)
    center = cloud.points.mean(axis=0)

    def evaluate(T):
        return _evaluate(mesh, T, cloud, valid, extent, work)

    def fit_from(T0):
        """Polish both the raw start and its ICP result; keep the lower-cost one."""
        icp = _icp_rounds(mesh, T0, cloud, extent, work.K)
        T, _ = min(
            (_polish(mesh, start, coarse, work, extent, center) for start in (icp, T0)),
            key=lambda item: item[1],
        )
        return (T, *evaluate(T))

    pose_fit = pose_best = None
    if pose is not None:
        T, fitness, rmse, iou = fit_from(pose)
        pose_fit = {
            "fitness": float(fitness), "silhouette_iou": float(iou), "rmse": float(rmse),
            "failed_gates": gates(fitness, iou),
        }
        if not pose_fit["failed_gates"]:
            return result(T, fitness, rmse, iou, "model_pose", 1, pose_fit)
        pose_best = (fitness * iou, T, fitness, rmse, iou)

    starts = []
    for R in _ROTATIONS:
        T = _icp_rounds(mesh, _start_transform(R, mesh, cloud.points), cloud, extent, work.K)
        fitness, rmse, iou = evaluate(T)
        starts.append((fitness * iou, T))
    starts.sort(key=lambda item: -item[0])
    best = None
    for _, T0 in starts[:_REFINE_TOP]:
        T, _ = _polish(mesh, T0, coarse, work, extent, center)
        fitness, rmse, iou = evaluate(T)
        if best is None or fitness * iou > best[0]:
            best = (fitness * iou, T, fitness, rmse, iou)
    used = "multistart"
    # A failed model-pose fit that still beats every start is returned (as a failure) under its own label.
    if pose_best is not None and pose_best[0] > best[0] and gates(best[2], best[4]):
        best, used = pose_best, "model_pose"
    _, T, fitness, rmse, iou = best
    return result(T, fitness, rmse, iou, used, N_ORIENTATIONS, pose_fit)
