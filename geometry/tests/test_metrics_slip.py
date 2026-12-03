import warnings

import numpy as np

from wrap3d.groundtruth.schema import Landmark, LandmarkSet
from wrap3d.metrics import (
    changed_outside, coverage_frame, coverage_summary, image_slip_frame,
    sample_uv, slip_from_samples,
)


def make_set(landmarks, frames):
    return LandmarkSet(
        clip_id="synthetic/test", clip_identity={}, source="synthetic", strength="exact",
        annotator="test", target={}, frames=list(frames), landmarks=landmarks,
    )


def two_landmarks():
    lms = [
        Landmark(0, 0, {0: (5.0, 5.0, "visible"), 1: (6.0, 5.0, "visible"), 2: (7.0, 5.0, "visible")}),
        Landmark(1, 0, {0: (8.0, 8.0, "visible"), 1: (8.0, 9.0, "visible"), 2: (8.0, 10.0, "visible")}),
    ]
    return make_set(lms, [0, 1, 2])


def truth_samples():
    base = np.array([[0.3, 0.4], [0.6, 0.7]])
    return {t: base.copy() for t in (0, 1, 2)}


def test_perfect_method_zero_slip():
    res = slip_from_samples(truth_samples(), two_landmarks())
    assert res.median == 0.0 and res.p95 == 0.0
    assert res.n_obs == 4 and res.missing_frac == 0.0
    assert len(res.per_obs) == 4


def test_constant_offset_quarter_tile():
    s = truth_samples()
    s[1] = s[1] + np.array([0.25, 0.0])
    s[2] = s[2] + np.array([0.25, 0.0])
    res = slip_from_samples(s, two_landmarks())
    assert abs(res.median - 0.25) < 1e-12
    assert abs(res.p95 - 0.25) < 1e-12


def test_missing_first_frame_counts_missing():
    s = truth_samples()
    s[0] = s[0].copy()
    s[0][0] = np.nan
    res = slip_from_samples(s, two_landmarks())
    assert res.n_obs == 4
    assert res.missing_frac == 0.5
    assert res.median == 0.0
    assert all(o["missing"] and o["err"] is None for o in res.per_obs if o["landmark_id"] == 0)


def test_invalid_and_out_of_frame_landmarks():
    # Landmark 0 sits on a NaN pixel at t=1 (missing); landmark 1 is out_of_frame at t=2 (skipped).
    ls = two_landmarks()
    ls.landmarks[1].track[2] = (-3.0, 10.0, "out_of_frame")
    s = truth_samples()
    s[1] = s[1].copy()
    s[1][0] = np.nan
    s[1][1] += 0.1
    s[2] = s[2].copy()
    s[2][0] += 0.2
    s[2][1] = np.nan  # never sampled: must not count
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = slip_from_samples(s, ls)
    assert res.n_obs == 3
    assert abs(res.missing_frac - 1 / 3) < 1e-12
    assert np.isfinite(res.median) and np.isfinite(res.p95)
    assert abs(res.median - (0.1 + 0.2) * 2**0.5 / 2) < 1e-9
    # all observations missing: NaN stats, no raise or warning
    s2 = {t: np.full((2, 2), np.nan) for t in (0, 1, 2)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res2 = slip_from_samples(s2, two_landmarks())
    assert np.isnan(res2.median) and np.isnan(res2.p95) and res2.missing_frac == 1.0


def test_sample_uv_nan_and_bounds():
    H, W = 6, 8
    uv = np.zeros((H, W, 2), np.float32)
    uv[..., 0] = np.arange(W)[None, :]
    uv[..., 1] = np.arange(H)[:, None]
    uv[2, 3] = np.nan
    out = sample_uv(uv, np.array([[1.5, 1.5], [3.0, 2.0], [2.5, 1.5], [-0.1, 0.0], [W - 1, H - 1], [W - 0.5, 1.0]]))
    assert np.allclose(out[0], [1.5, 1.5])
    assert np.isnan(out[1]).all() and np.isnan(out[2]).all()
    assert np.isnan(out[3]).all() and np.isnan(out[5]).all()
    assert np.allclose(out[4], [W - 1, H - 1])


def test_image_slip_shifted_map():
    H, W = 60, 80
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    uv = np.stack([xs - 3, ys], -1)  # map shifted 3 px
    true_pts = np.array([[30.0, 25.0], [40.0, 30.0]])
    c = np.stack([true_pts[:, 0], true_pts[:, 1]], 1)  # uv value of the true position
    d = image_slip_frame(uv, c, true_pts)
    assert np.allclose(d, 3.0, atol=1e-6)
    c_nan = c.copy()
    c_nan[0] = np.nan
    d2 = image_slip_frame(np.full((H, W, 2), np.nan, np.float32), c, true_pts)
    assert np.isnan(d2).all()
    assert np.isnan(image_slip_frame(uv, c_nan, true_pts)[0])


def test_coverage_gt_restriction():
    mask = np.zeros((4, 4), bool)
    mask[:, :2] = True  # 8 px
    valid = np.zeros((4, 4), bool)
    valid[:2, :2] = True  # 4 px
    gt_def = np.zeros((4, 4), bool)
    gt_def[:2, :] = True  # mask & gt = 4 px, all valid
    cov, cov_gt = coverage_frame(valid, mask, gt_def)
    assert cov == 0.5 and cov_gt == 1.0
    assert coverage_frame(valid, mask)[1] is None
    s = coverage_summary([0.2, 0.8, 0.5, 0.4])
    assert abs(s["mean"] - 0.475) < 1e-12 and s["frac_below_0_5"] == 0.5
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        e = coverage_summary([])
    assert np.isnan(e["mean"]) and np.isnan(e["frac_below_0_5"])


def test_coverage_empty_mask():
    z = np.zeros((4, 4), bool)
    assert coverage_frame(z, z) == (0.0, None)
    assert coverage_frame(z, z, np.ones((4, 4), bool)) == (0.0, None)


def test_changed_outside_zero():
    frame = np.random.default_rng(0).integers(0, 255, (5, 5, 3), dtype=np.uint8)
    mask = np.zeros((5, 5), bool)
    mask[1:3, 1:3] = True
    out = frame.copy()
    out[1:3, 1:3] = 0  # inside the mask: ignored
    assert changed_outside(frame, out, mask) == 0
    out[4, 4, 1] ^= 1  # one channel of one outside pixel
    out[0, 0] ^= 1     # three channels of one outside pixel
    assert changed_outside(frame, out, mask) == 2
