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
from dataclasses import dataclass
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
FIT_MIN_FITNESS = 0.5
FIT_MIN_IOU = 0.7

# Outer rounds: (correspondence distance, ICP iterations) as fractions of the target extent.
_ROUNDS = ((0.25, 10), (0.12, 10), (0.06, 10), (0.04, 10))
_VOXEL_FRAC = 0.03
_MAX_SRC = 4000
_ERODE_PX = 2
_BACK_WEIGHT = 4
_EVAL_DIST_FRAC = 0.015
_NORMAL_RADIUS_FRAC = 0.06
_CLIP_FRAC = 0.1
_REFINE_MAXFEV = 100
_FD_STEPS = (0.001, 0.002, 0.005)
_XOR_WEIGHT = 0.3
_REFINE_TOP = 2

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


def _visible_points(
    mesh: Mesh, T: np.ndarray, K: Intrinsics, voxel: float
) -> Cloud | None:
    """Mesh surface points (in C0, at guess T) seen by the camera, one row per kept pixel."""
    moved = mesh.with_vertices(transform(T, mesh.vertices))
    out = _RENDERER.render(moved, np.eye(4), K)
    hit = out.hit
    if not hit.any():
        return None
    points = out.obj_xyz[hit]
    pixels = np.argwhere(hit)[:, ::-1]
    cloud = voxel_downsample(Cloud(points, None, None, pixels), voxel)
    if len(cloud.points) > _MAX_SRC:
        keep = np.linspace(0, len(cloud.points) - 1, _MAX_SRC).astype(int)
        cloud = Cloud(cloud.points[keep], None, None, cloud.pixels[keep])
    return cloud


def _iou(mesh: Mesh, T: np.ndarray, mask: np.ndarray, K: Intrinsics) -> float:
    moved = mesh.with_vertices(transform(T, mesh.vertices))
    hit = _RENDERER.render(moved, np.eye(4), K).hit
    union = np.logical_or(hit, mask).sum()
    return float(np.logical_and(hit, mask).sum() / union) if union else 0.0


def _pairs(cur, src_pix, dst, pix_map, tree_dst, max_dist):
    """Forward and backward correspondences as stacked (a, b) point arrays.

    Each visible source point is paired with the target point at its own pixel
    when there is one within the gate (projective association, which keeps scale
    and depth pinned), otherwise with its nearest target point. Target points not
    claimed by a source point are paired with their nearest source point, so
    uncovered target pulls the model over it. Returns (a, b, fwd_frac, bwd_frac).
    """
    tgt = pix_map[src_pix[:, 1], src_pix[:, 0]]
    d_nn, i_nn = tree_dst.query(cur)
    idx = np.where(tgt >= 0, tgt, i_nn)
    d_f = np.linalg.norm(cur - dst[idx], axis=1)
    ok_f = d_f <= max_dist
    d_b, i_b = cKDTree(cur).query(dst)
    ok_b = d_b <= max_dist
    claimed = np.zeros(len(dst), dtype=bool)
    claimed[idx[ok_f]] = True
    back = ok_b & ~claimed
    a = np.vstack((cur[ok_f], np.repeat(cur[i_b[back]], _BACK_WEIGHT, axis=0)))
    b = np.vstack((dst[idx[ok_f]], np.repeat(dst[back], _BACK_WEIGHT, axis=0)))
    return a, b, float(ok_f.mean()), float(ok_b.mean())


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


def _refine(mesh, T0, depth0, mask0, K, extent, center, step=1, fd_steps=(0.005,)):
    """Polish T by least squares on rendered depth and silhouette disagreement.

    Residuals are clipped depth differences where both the render and the mask
    cover a pixel, plus a fixed penalty per silhouette-mismatch pixel. The render
    is piecewise constant at silhouette edges, so the finite-difference step
    matters; each step in `fd_steps` is tried and the lowest final cost wins.
    `step` subsamples the images for a coarse pass.
    """
    Kh = K if step == 1 else K.scale_to(K.width // step, K.height // step)
    depth_h = np.nan_to_num(np.asarray(depth0, dtype=float)[::step, ::step], nan=0.0)
    mask_h = mask0[::step, ::step]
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


def _polish(mesh, T, depth0, mask0, K, extent, center):
    """Half-resolution pass, then a full-resolution pass over several difference steps.

    Returns (T, cost); costs are comparable across calls.
    """
    T, _ = _refine(mesh, T, depth0, mask0, K, extent, center, step=2)
    return _refine(mesh, T, depth0, mask0, K, extent, center, fd_steps=_FD_STEPS)


def _evaluate(mesh, T, cloud, pix_map, extent, mask, K):
    """Fitness (smaller of the two inlier fractions), RMSE and silhouette IoU at T."""
    src = _visible_points(mesh, T, K, _VOXEL_FRAC * extent)
    if src is None:
        return 0.0, 0.0, 0.0
    a, b, f_fwd, f_bwd = _pairs(
        src.points, src.pixels, cloud.points, pix_map, cKDTree(cloud.points), _EVAL_DIST_FRAC * extent
    )
    rmse = float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1)))) if len(a) else 0.0
    return min(f_fwd, f_bwd), rmse, _iou(mesh, T, mask, K)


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
    """
    started = perf_counter()
    mask0 = np.asarray(mask0, dtype=bool)
    cloud = masked_cloud(depth0, mask0, K, erode_px=_ERODE_PX)
    if len(cloud.points) >= 10:
        ext0 = float(np.linalg.norm(np.ptp(cloud.points, axis=0)))
        cloud = estimate_normals(cloud, _NORMAL_RADIUS_FRAC * ext0)

    def result(T, fitness, rmse, iou, used, n_starts):
        passed = bool(fitness >= min_fitness and iou >= min_iou)
        return FitResult(
            T, _scale_of(T), float(fitness), float(rmse), float(iou), used, n_starts,
            passed, (perf_counter() - started) * 1000,
        )

    if len(cloud.points) < 10:
        T = np.eye(4) if pose is None else np.asarray(pose, dtype=float)
        return result(T, 0.0, 0.0, 0.0, "model_pose" if pose is not None else "multistart", 0)
    pix_map = np.full(mask0.shape, -1, dtype=np.intp)
    pix_map[cloud.pixels[:, 1], cloud.pixels[:, 0]] = np.arange(len(cloud.points))
    extent = float(np.linalg.norm(np.ptp(cloud.points, axis=0)))

    center = cloud.points.mean(axis=0)
    depth0 = np.asarray(depth0, dtype=float)

    def fit_from(T0):
        """Polish both the raw start and its ICP result; keep the lower-cost one."""
        icp = _icp_rounds(mesh, T0, cloud, extent, K)
        T, _ = min(
            (_polish(mesh, start, depth0, mask0, K, extent, center) for start in (icp, T0)),
            key=lambda item: item[1],
        )
        return (T, *_evaluate(mesh, T, cloud, pix_map, extent, mask0, K))

    if pose is not None:
        T, fitness, rmse, iou = fit_from(pose)
        if fitness >= min_fitness and iou >= min_iou:
            return result(T, fitness, rmse, iou, "model_pose", 1)

    starts = []
    for R in _ROTATIONS:
        T = _icp_rounds(mesh, _start_transform(R, mesh, cloud.points), cloud, extent, K)
        fitness, rmse, iou = _evaluate(mesh, T, cloud, pix_map, extent, mask0, K)
        starts.append((fitness * iou, T))
    starts.sort(key=lambda item: -item[0])
    best = None
    for _, T0 in starts[:_REFINE_TOP]:
        T, _ = _polish(mesh, T0, depth0, mask0, K, extent, center)
        fitness, rmse, iou = _evaluate(mesh, T, cloud, pix_map, extent, mask0, K)
        if best is None or fitness * iou > best[0]:
            best = (fitness * iou, T, fitness, rmse, iou)
    _, T, fitness, rmse, iou = best
    return result(T, fitness, rmse, iou, "multistart", N_ORIENTATIONS)
