"""Rotation error about a symmetry axis (plan, Metric definitions, "Further metrics").

The rotation error is split by a swing-twist quaternion decomposition (spec 6.8) into its
twist about the object's symmetry axis and the remaining swing.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ..camera import invert_pose


def _unit(axis) -> np.ndarray:
    a = np.asarray(axis, float).reshape(3)
    n = np.linalg.norm(a)
    if not np.isfinite(n) or n == 0:
        raise ValueError(f"symmetry axis must be a finite non-zero 3-vector, got {axis!r}")
    return a / n


def axis_in_c0(axis_obj, T_gt0: np.ndarray) -> np.ndarray:
    """Unit symmetry axis mapped from the GT object frame into C0 by the first GT pose."""
    return np.asarray(T_gt0, float)[:3, :3] @ _unit(axis_obj)


def swing_twist(R: np.ndarray, axis) -> tuple[float, float]:
    """(twist_deg, swing_deg): magnitudes of R's rotation about ``axis`` and the remainder.

    With unit quaternion (w, v) and unit axis a, R = swing * twist where twist is the
    normalized (w, (v.a) a). Then twist = 2 atan2(|v.a|, |w|) and
    swing = 2 atan2(|v - (v.a) a|, sqrt(w^2 + (v.a)^2)). Both angles are in [0, 180]
    and do not depend on the order of the composition. ``axis`` need not be unit length.
    """
    a = _unit(axis)
    x, y, z, w = Rotation.from_matrix(np.asarray(R, float)).as_quat()
    v = np.array([x, y, z])
    p = float(v @ a)
    twist = 2.0 * np.degrees(np.arctan2(abs(p), abs(w)))
    # |swing vector part| = |v - (v.a) a|, computed directly for precision near 0.
    swing = 2.0 * np.degrees(np.arctan2(np.linalg.norm(v - p * a), np.hypot(w, p)))
    return float(twist), float(swing)


def pose_errors_axis(T_est: list, T_gt: list, axis) -> dict:
    """Per-frame twist and swing (deg) of the rotation error about a symmetry axis.

    ``axis`` is in the ground-truth object frame (``Clip.meta["symmetry_axis_obj"]``,
    ruling Q12). The error rotation dR_est^T dR_gt, with dR_t = R_t R_0^T as in
    ``pose_errors``, acts on initialization-camera (C0) coordinates, so the axis is mapped
    into C0 through the first GT pose: a_C0 = R_gt[0] a_obj. Lost frames (None in
    ``T_est``) and an uninitialized ``T_est[0]`` give NaN.
    """
    n = len(T_gt)
    twist = np.full(n, np.nan)
    swing = np.full(n, np.nan)
    if n == 0 or T_est[0] is None or T_gt[0] is None:
        return {"twist_deg": twist, "swing_deg": swing}
    a_c0 = axis_in_c0(axis, T_gt[0])
    inv_e = invert_pose(np.asarray(T_est[0], float))
    inv_g = invert_pose(np.asarray(T_gt[0], float))
    for t in range(n):
        if T_est[t] is None or T_gt[t] is None:
            continue
        de = np.asarray(T_est[t], float) @ inv_e
        dg = np.asarray(T_gt[t], float) @ inv_g
        twist[t], swing[t] = swing_twist(de[:3, :3].T @ dg[:3, :3], a_c0)
    return {"twist_deg": twist, "swing_deg": swing}
