"""Viewpoint-diverse keyframes and guarded 2D-to-3D relocalization."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from .camera import Intrinsics, make_pose, rotation_angle_deg, transform

_LOG = logging.getLogger(__name__)
_DESCRIPTOR_WIDTH = 128
_ANGLE_TOL = 1e-9  # degrees, for ties affected by rounding in the trace
_RANSAC_PX = 3.0


@dataclass
class Keyframe:
    frame: int
    T_cam_obj: np.ndarray  # (4, 4)
    keypoints: np.ndarray  # (N, 2), in pixel coordinates
    descriptors: np.ndarray  # (N, 128)
    landmark_ids: np.ndarray  # (N,)
    points_obj: np.ndarray  # (N, 3), aligned with the descriptor rows
    coverage: np.ndarray  # (H, W) bool


def _view_angle(a: np.ndarray, b: np.ndarray) -> float:
    return rotation_angle_deg(a[:3, :3].T @ b[:3, :3])


class KeyframeStore:
    """Keep the initial keyframe and retain a diverse set of later rotations."""

    def __init__(self, max_keyframes: int = 8):
        if max_keyframes < 1:
            raise ValueError("max_keyframes must be at least one")
        self.max_keyframes = max_keyframes
        self._keyframes: list[Keyframe] = []

    def add(self, kf: Keyframe) -> None:
        self._keyframes.append(kf)
        if len(self._keyframes) <= self.max_keyframes:
            return

        # Measure redundancy against every other view, including the fixed first view.
        distances = [
            min(_view_angle(item.T_cam_obj, other.T_cam_obj)
                for j, other in enumerate(self._keyframes) if i != j)
            for i, item in enumerate(self._keyframes) if i > 0
        ]
        closest = min(distances)
        redundant = (i for i, distance in enumerate(distances, start=1)
                     if distance <= closest + _ANGLE_TOL)
        del self._keyframes[min(redundant, key=lambda i: self._keyframes[i].frame)]

    def nearest(self, T_pred: np.ndarray) -> Keyframe:
        if not self._keyframes:
            raise ValueError("no keyframes in the store")
        distances = [_view_angle(kf.T_cam_obj, T_pred) for kf in self._keyframes]
        closest = min(distances)
        nearest = (kf for kf, distance in zip(self._keyframes, distances)
                   if distance <= closest + _ANGLE_TOL)
        return min(nearest, key=lambda kf: kf.frame)

    def all(self) -> list[Keyframe]:
        return self._keyframes.copy()


def sift_features(gray: np.ndarray, mask: np.ndarray, max_n: int = 1000
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Extract the strongest masked features from a uint8 grayscale image.

    SIFT rows are float32. When SIFT is unavailable, ORB rows retain their uint8
    dtype and are zero-padded to 128 columns so matching can use Hamming distance.
    """
    if max_n <= 0 or not np.any(mask):
        return np.empty((0, 2), np.float32), np.empty((0, _DESCRIPTOR_WIDTH), np.float32)

    try:
        detector = cv2.SIFT_create()
        binary = False
    except (AttributeError, cv2.error) as exc:
        _LOG.warning("SIFT unavailable, using ORB (%s)", exc)
        detector = cv2.ORB_create(nfeatures=max_n)
        binary = True

    mask8 = np.asarray(mask, dtype=bool).astype(np.uint8) * 255
    keypoints, descriptors = detector.detectAndCompute(gray, mask8)
    if not keypoints or descriptors is None:
        dtype = np.uint8 if binary else np.float32
        return np.empty((0, 2), np.float32), np.empty((0, _DESCRIPTOR_WIDTH), dtype)

    indices = sorted(range(len(keypoints)), key=lambda i: keypoints[i].response, reverse=True)[:max_n]
    points = np.asarray([keypoints[i].pt for i in indices], dtype=np.float32)
    descriptors = descriptors[indices]
    if binary:
        descriptors = np.pad(descriptors, ((0, 0), (0, _DESCRIPTOR_WIDTH - descriptors.shape[1])))
    return points, descriptors


def match(desc_a: np.ndarray, desc_b: np.ndarray, ratio: float = 0.8) -> np.ndarray:
    """Return (query, train) indices for matches passing the two-neighbor ratio test."""
    if len(desc_a) == 0 or len(desc_b) < 2:
        return np.empty((0, 2), dtype=np.intp)

    binary = desc_a.dtype == np.uint8
    if binary != (desc_b.dtype == np.uint8) or desc_a.shape[1] != desc_b.shape[1]:
        return np.empty((0, 2), dtype=np.intp)
    dtype = np.uint8 if binary else np.float32
    norm = cv2.NORM_HAMMING if binary else cv2.NORM_L2
    pairs = cv2.BFMatcher(norm).knnMatch(np.ascontiguousarray(desc_a, dtype=dtype),
                                        np.ascontiguousarray(desc_b, dtype=dtype), k=2)
    matches = []
    for neighbors in pairs:
        if len(neighbors) == 2:
            first, second = neighbors
            if first.distance < ratio * second.distance:
                matches.append((first.queryIdx, first.trainIdx))
    return np.asarray(matches, dtype=np.intp).reshape(-1, 2)


def _fit_keyframe(keyframe, points, descriptors, Kmat, dist, T_last_good,
                  min_inliers, max_reproj, max_rot_change_deg):
    pairs = match(descriptors, keyframe.descriptors)
    # Reciprocal matches keep each descriptor row from voting for multiple landmarks.
    reverse = set(map(tuple, match(keyframe.descriptors, descriptors)))
    pairs = pairs[[tuple(pair[::-1]) in reverse for pair in pairs]]
    img_index, obj_index = pairs.T
    obj = keyframe.points_obj[obj_index]
    img = points[img_index]
    valid = np.isfinite(obj).all(axis=1)
    obj = np.ascontiguousarray(obj[valid], dtype=np.float64)
    img = np.ascontiguousarray(img[valid], dtype=np.float64)

    diag = {"keyframe": keyframe.frame, "n_matches": len(obj), "n_inliers": 0}
    if len(obj) < 4:
        return None, dict(diag, reason="guard:inliers")
    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj, img, Kmat, dist, reprojectionError=_RANSAC_PX, flags=cv2.SOLVEPNP_SQPNP)
        if not ok or inliers is None:
            return None, dict(diag, reason="guard:pnp")
        inliers = inliers.ravel()
        diag["n_inliers"] = len(inliers)
        if len(inliers) < max(4, min_inliers):
            return None, dict(diag, reason="guard:inliers")
        obj, img = obj[inliers], img[inliers]
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, Kmat, dist, rvec, tvec)
        if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
            return None, dict(diag, reason="guard:reprojection")
        pose = make_pose(cv2.Rodrigues(rvec)[0], tvec)
        reproj, _ = cv2.projectPoints(obj, rvec, tvec, Kmat, dist)
    except cv2.error as exc:
        _LOG.debug("Keyframe %s PnP failed: %s", keyframe.frame, exc)
        return None, dict(diag, reason="guard:pnp")

    err = np.linalg.norm(reproj.reshape(-1, 2) - img, axis=1)
    front = transform(pose, obj)[:, 2] > 0
    median = float(np.median(np.where(front & np.isfinite(err), err, np.inf)))
    rotation = _view_angle(T_last_good, pose)
    diag.update(reproj_median_px=median, rot_change_deg=rotation)
    if not median < max_reproj:
        return None, dict(diag, reason="guard:reprojection")
    if not rotation < max_rot_change_deg:
        return None, dict(diag, reason="guard:rotation")
    return pose, dict(diag, reason="accepted")


def relocalize(gray: np.ndarray, mask: np.ndarray, store: KeyframeStore, K: Intrinsics,
               T_last_good: np.ndarray, min_inliers: int = 25, max_reproj: float = 3.0,
               max_rot_change_deg: float = 90.0) -> tuple[np.ndarray | None, dict]:
    """Return the accepted pose with the strongest inlier support and its diagnostics."""
    points, descriptors = sift_features(gray, mask)
    Kmat = K.matrix()
    dist = np.asarray(K.dist, dtype=np.float64) if len(K.dist) else None
    accepted = []
    rejected = []
    for keyframe in store.all():
        pose, diag = _fit_keyframe(keyframe, points, descriptors, Kmat, dist, T_last_good,
                                   min_inliers, max_reproj, max_rot_change_deg)
        if pose is None:
            _LOG.info("Relocalization rejected keyframe %s (%s)", keyframe.frame, diag)
            rejected.append(diag)
        else:
            accepted.append((pose, diag))

    if accepted:
        return min(accepted, key=lambda item: (-item[1]["n_inliers"],
                                               item[1]["reproj_median_px"], item[1]["keyframe"]))
    if rejected:
        return None, max(rejected, key=lambda diag: (diag["n_inliers"], diag["n_matches"]))

    reason = "guard:no_keyframes"
    _LOG.info("Relocalization rejected (%s)", reason)
    return None, {"reason": reason, "n_matches": 0, "n_inliers": 0}
