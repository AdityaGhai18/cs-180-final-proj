"""Local rigid and similarity registration for camera-frame point clouds."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import numpy as np
import open3d as o3d

from .pointcloud import Cloud, _as_open3d

RegistrationMethod = Literal["p2p", "p2plane", "colored", "sim_p2p"]


@dataclass
class RegResult:
    """Registration mapping a source point p to `scale * R @ p + t`.

    T contains only R and t. Correspondence rows index the unmodified source
    and target clouds, and the metrics use the full similarity transform.
    Overlap is the fraction of source points with a correspondence.
    """

    T: np.ndarray
    scale: float
    fitness: float
    rmse: float
    overlap: float
    correspondences: np.ndarray
    ms: float


def umeyama(
    src: np.ndarray, dst: np.ndarray, with_scale: bool
) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit a proper rotation and translation, optionally with uniform scale."""
    src, dst = np.asarray(src, dtype=float), np.asarray(dst, dtype=float)
    if src.ndim != 2 or src.shape[1] != 3 or dst.shape != src.shape or not len(src):
        raise ValueError("Umeyama requires matching nonempty (N, 3) point arrays")
    src_mean, dst_mean = src.mean(axis=0), dst.mean(axis=0)
    p, q = src - src_mean, dst - dst_mean
    U, singular, Vt = np.linalg.svd(q.T @ p / len(src))
    signs = np.ones(3)
    if np.linalg.det(U @ Vt) < 0:
        signs[-1] = -1.0
    rotation = (U * signs) @ Vt
    scale = 1.0
    if with_scale:
        variance = np.einsum("ij,ij->", p, p) / len(src)
        if variance == 0.0:
            raise ValueError("Umeyama scale is undefined for zero source variance")
        scale = float(singular @ signs / variance)
    translation = dst_mean - scale * (rotation @ src_mean)
    return scale, rotation, translation


def _separate_scale(transform: np.ndarray, similarity: bool) -> tuple[np.ndarray, float]:
    pose = transform.copy()
    scale = 1.0
    if similarity:
        scale = float(np.cbrt(np.linalg.det(pose[:3, :3])))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("similarity transform must have positive finite scale")
        pose[:3, :3] /= scale
    return pose, scale


def register(
    src: Cloud,
    dst: Cloud,
    method: RegistrationMethod,
    init: np.ndarray,
    max_dist: float,
    iters: int = 30,
) -> RegResult:
    """Align source to target starting from the given rigid or similarity pose.

    The point-to-plane and colored estimators require target normals. Colored
    ICP also requires colors on both clouds. Without at least three
    noncollinear matched points on each side, return the initial pose and
    scale with zero metrics and no correspondences.
    """
    started = perf_counter()
    if method not in ("p2p", "p2plane", "colored", "sim_p2p"):
        raise ValueError(f"unknown registration method: {method!r}")
    if not np.isfinite(max_dist) or max_dist <= 0 or iters < 0:
        raise ValueError("max_dist must be finite and positive, and iters must be nonnegative")
    init = np.asarray(init, dtype=float)
    if init.shape != (4, 4) or not np.all(np.isfinite(init)):
        raise ValueError("init must be a finite (4, 4) transform")
    similarity = method == "sim_p2p"
    init_pose, init_scale = _separate_scale(init, similarity)

    def no_matches() -> RegResult:
        return RegResult(
            init_pose, init_scale, 0.0, 0.0, 0.0,
            np.empty((0, 2), dtype=np.intp), (perf_counter() - started) * 1000,
        )

    if min(len(src.points), len(dst.points)) < 3:
        return no_matches()
    if method in ("p2plane", "colored") and dst.normals is None:
        raise ValueError(f"{method} registration requires target normals")
    if method == "colored" and (src.colors is None or dst.colors is None):
        raise ValueError("colored registration requires colors on both clouds")

    source = _as_open3d(src)
    target = _as_open3d(dst)
    reg = o3d.pipelines.registration
    criteria = reg.ICPConvergenceCriteria(max_iteration=iters)
    if method == "colored":
        try:
            result = reg.registration_colored_icp(source, target, max_dist, init, criteria=criteria)
        except RuntimeError as exc:
            if "No correspondences found" in str(exc):
                return no_matches()
            raise
    else:
        estimator = (
            reg.TransformationEstimationPointToPlane()
            if method == "p2plane"
            else reg.TransformationEstimationPointToPoint(with_scaling=similarity)
        )
        result = reg.registration_icp(source, target, max_dist, init, estimator, criteria)

    correspondences = np.asarray(result.correspondence_set, dtype=np.intp).copy()
    transform = np.asarray(result.transformation)
    if len(correspondences) < 3 or not np.all(np.isfinite(transform)):
        return no_matches()
    src_idx, dst_idx = correspondences.T
    for points in (src.points[src_idx], dst.points[dst_idx]):
        if np.linalg.matrix_rank(points - points[0]) < 2:
            return no_matches()
    try:
        pose, scale = _separate_scale(transform, similarity)
    except ValueError:
        return no_matches()
    return RegResult(
        pose, scale, float(result.fitness), float(result.inlier_rmse),
        len(correspondences) / len(src.points), correspondences, (perf_counter() - started) * 1000,
    )
