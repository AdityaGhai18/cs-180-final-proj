"""Camera-frame point clouds with attributes indexed by the originating pixel."""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np
import open3d as o3d

from .camera import Intrinsics, unproject


@dataclass
class Cloud:
    """Parallel rows of XYZ points, RGB in [0, 1], normals and (u, v) pixels."""

    points: np.ndarray
    colors: np.ndarray | None
    normals: np.ndarray | None
    pixels: np.ndarray


def _depth_derivative(depth: np.ndarray, valid: np.ndarray, axis: int) -> np.ndarray:
    """Central differences with one-sided differences at invalid neighbors."""
    depth = np.moveaxis(depth, axis, 0)
    valid = np.moveaxis(valid, axis, 0)
    pairs = valid[1:] & valid[:-1]
    delta = np.zeros_like(depth[1:])
    np.subtract(depth[1:], depth[:-1], out=delta, where=pairs)

    derivative = np.zeros_like(depth)
    derivative[:-1] = delta
    derivative[1:] += delta
    derivative[1:-1] *= np.where(pairs[:-1] & pairs[1:], 0.5, 1.0)
    return np.moveaxis(derivative, 0, axis)


def masked_cloud(
    depth: np.ndarray,
    mask: np.ndarray,
    K: Intrinsics,
    rgb: np.ndarray | None = None,
    erode_px: int = 5,
    grad_thresh: float = 3.0,
) -> Cloud:
    """Unproject valid mask pixels after erosion and depth-edge rejection.

    The baseline is the median gradient magnitude at finite positive depths
    in the original mask. RGB may be uint8 or floating point in [0, 1].
    """
    depth = np.asarray(depth, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if depth.shape != (K.height, K.width) or mask.shape != depth.shape:
        raise ValueError("depth, mask and camera resolution must match")
    if rgb is not None:
        rgb = np.asarray(rgb)
        if rgb.shape != (*depth.shape, 3):
            raise ValueError("RGB must have one color per depth pixel")
    if erode_px < 0 or not np.isfinite(grad_thresh) or grad_thresh < 0:
        raise ValueError("erode_px must be nonnegative and grad_thresh finite and nonnegative")

    valid = np.isfinite(depth) & (depth > 0)
    keep = mask & valid
    if keep.any():
        grad = np.hypot(_depth_derivative(depth, valid, 0), _depth_derivative(depth, valid, 1))
        keep &= grad <= grad_thresh * np.median(grad[keep])
        if erode_px:
            kernel = np.ones((2 * erode_px + 1, 2 * erode_px + 1), dtype=np.uint8)
            interior = cv2.erode(
                mask.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
            )
            keep &= interior.astype(bool)

    v, u = np.nonzero(keep)
    pixels = np.column_stack((u, v))
    colors = None
    if rgb is not None:
        colors = rgb[v, u].astype(float)
        if rgb.dtype == np.uint8:
            colors /= 255.0
    return Cloud(unproject(K, pixels, depth[v, u]), colors, None, pixels)


def voxel_downsample(cloud: Cloud, voxel: float) -> Cloud:
    """Keep the first input row per occupied voxel, in input order."""
    if not np.isfinite(voxel) or voxel <= 0:
        raise ValueError("voxel must be finite and positive")
    _, indices = np.unique(np.floor(cloud.points / voxel), axis=0, return_index=True)
    indices.sort()
    return Cloud(
        cloud.points[indices],
        None if cloud.colors is None else cloud.colors[indices],
        None if cloud.normals is None else cloud.normals[indices],
        cloud.pixels[indices],
    )


def _as_open3d(cloud: Cloud) -> o3d.geometry.PointCloud:
    result = o3d.geometry.PointCloud()
    result.points = o3d.utility.Vector3dVector(cloud.points)
    if cloud.colors is not None:
        result.colors = o3d.utility.Vector3dVector(cloud.colors)
    if cloud.normals is not None:
        result.normals = o3d.utility.Vector3dVector(cloud.normals)
    return result


def estimate_normals(cloud: Cloud, radius: float) -> Cloud:
    """Fit normals locally and orient them toward the camera at the origin."""
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be finite and positive")
    if not len(cloud.points):
        return replace(cloud, normals=np.empty((0, 3)))
    points = _as_open3d(cloud)
    points.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30))
    points.orient_normals_towards_camera_location(np.zeros(3))
    return replace(cloud, normals=np.asarray(points.normals).copy())
