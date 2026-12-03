"""Pose-error metrics relative to the initialization frame."""
from __future__ import annotations

import numpy as np

from ..camera import invert_pose, rotation_angle_deg


def pose_errors(T_est: list, T_gt: list, s: float, diameter: float) -> dict:
    """Per-frame rotation (deg) and translation (fraction of diameter) error.

    Motion is compared as dT_t = T_t @ inv(T_0), so object frames need not match.
    rot_deg = angle(dR_est^T dR_gt); trans_frac = |s * dt_est - dt_gt| / diameter.
    Lost frames (None in T_est) and an uninitialized T_est[0] give NaN.
    """
    n = len(T_gt)
    rot = np.full(n, np.nan)
    trans = np.full(n, np.nan)
    if n == 0 or T_est[0] is None or T_gt[0] is None:
        return {"rot_deg": rot, "trans_frac": trans}
    inv_e, inv_g = invert_pose(T_est[0]), invert_pose(T_gt[0])
    for t in range(n):
        if T_est[t] is None or T_gt[t] is None:
            continue
        de = T_est[t] @ inv_e
        dg = T_gt[t] @ inv_g
        rot[t] = rotation_angle_deg(de[:3, :3].T @ dg[:3, :3])
        trans[t] = np.linalg.norm(s * de[:3, 3] - dg[:3, 3]) / diameter
    return {"rot_deg": rot, "trans_frac": trans}
