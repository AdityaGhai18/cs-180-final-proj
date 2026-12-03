import warnings

import numpy as np

from wrap3d.camera import make_pose
from wrap3d.metrics.distortion import distortion_frame, distortion_summary, depth_scale
from wrap3d.metrics.jumps import jump_count
from wrap3d.metrics.pose import pose_errors


def grid_uv(h=12, w=12):
    ys, xs = np.mgrid[0:h, 0:w].astype(float)
    return np.stack([xs, ys], axis=-1) * 0.1


def rot_z(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def test_distortion_identity_zero():
    uv = grid_uv()
    f = distortion_frame(uv, uv, np.ones(uv.shape[:2], bool))
    assert f["logdet"].size == 100
    assert np.allclose(f["logdet"], 0) and np.allclose(f["aniso"], 1)
    s = distortion_summary([f])
    assert s["logdet_median"] == 0 and s["aniso_p95"] == 1


def test_distortion_scale2_logdet_log4():
    uv = grid_uv()
    f = distortion_frame(uv * 2, uv, np.ones(uv.shape[:2], bool))
    assert np.allclose(f["logdet"], np.log(4))
    assert np.allclose(f["aniso"], 1)
    assert np.isclose(distortion_summary([f])["logdet_median"], np.log(4))


def test_distortion_anisotropic_stretch():
    uv = grid_uv()
    m = uv * np.array([2.0, 1.0])
    f = distortion_frame(m, uv, np.ones(uv.shape[:2], bool))
    assert np.allclose(f["aniso"], 2)
    assert np.allclose(f["logdet"], np.log(2))


def test_distortion_excludes_invalid():
    uv = grid_uv()
    m = uv.copy()
    m[5, 5] = np.nan
    mask = np.ones(uv.shape[:2], bool)
    f = distortion_frame(m, uv, mask)
    assert f["logdet"].size == 95 and f["n_excluded"] == 0  # centre + 4 neighbours lose their stencil
    flipped = distortion_frame(uv[:, ::-1], uv, mask)  # foldover relative to gt
    assert flipped["logdet"].size == 0 and flipped["n_excluded"] == 100
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = distortion_summary([])
    assert all(np.isnan(v) for v in s.values())


def test_depth_scale_median():
    Z = np.full((4, 4), 2.0)
    Zm = np.full((4, 4), 1.0)
    Zm[0, 0] = np.nan
    Z[1, 1] = 0.0
    assert depth_scale(Z, Zm, np.ones((4, 4), bool)) == 2.0


def test_pose_identity_zero():
    T = [make_pose(np.eye(3), np.array([0.0, 0, 1])), make_pose(rot_z(10), np.array([0.1, 0, 1.2]))]
    r = pose_errors(T, T, 1.0, 2.0)
    assert np.allclose(r["rot_deg"], 0) and np.allclose(r["trans_frac"], 0)


def test_pose_rotation_error_5deg():
    I = make_pose(np.eye(3), np.zeros(3))
    gt = [I, make_pose(rot_z(20), np.zeros(3))]
    est = [I, make_pose(rot_z(25), np.zeros(3))]
    r = pose_errors(est, gt, 1.0, 1.0)
    assert np.isclose(r["rot_deg"][1], 5.0)


def test_pose_translation_scale_alignment():
    gt = [make_pose(np.eye(3), np.array([0, 0, 4.0])), make_pose(np.eye(3), np.array([1.0, 0, 4.0]))]
    est = [make_pose(np.eye(3), np.array([0, 0, 2.0])), make_pose(np.eye(3), np.array([0.5, 0, 2.0]))]
    assert np.allclose(pose_errors(est, gt, 2.0, 1.0)["trans_frac"], 0)
    assert np.isclose(pose_errors(est, gt, 1.0, 2.0)["trans_frac"][1], 0.25)


def test_pose_lost_nan():
    I = make_pose(np.eye(3), np.zeros(3))
    r = pose_errors([I, None, I], [I, I, I], 1.0, 1.0)
    assert np.isnan(r["rot_deg"][1]) and np.isnan(r["trans_frac"][1])
    assert r["rot_deg"][2] == 0
    r0 = pose_errors([None, I], [I, I], 1.0, 1.0)
    assert np.isnan(r0["rot_deg"]).all() and np.isnan(r0["trans_frac"]).all()


def test_jump_count():
    r = jump_count(np.array([0.1, 0.12, 0.3, 0.31]))
    assert r["count"] == 1 and r["per_100_frames"] == 25.0


def test_jump_count_skips_nan_and_falls():
    s = np.array([0.0, np.nan, 0.2, 0.0, 0.1, np.nan])
    r = jump_count(s)
    assert r["count"] == 2  # 0->0.2 across NaN, 0->0.1; fall ignored
    assert np.isclose(r["per_100_frames"], 2 / 6 * 100)
    assert jump_count(np.array([]))["count"] == 0
