import math

import numpy as np
import pytest

from wrap3d.depth_align import apply_inverse_affine, fit_inverse_affine, fit_scale
from wrap3d.scale_filter import ScaleKalman


def test_inverse_affine_recovers():
    d_fast = np.linspace(0.2, 1.4, 300).reshape(15, 20)
    inverse_ref = 0.7 * d_fast + 0.4
    inverse_ref.flat[::10] += 1.5

    a, b = fit_inverse_affine(d_fast, 1 / inverse_ref, np.ones_like(d_fast, dtype=bool))

    assert (a, b) == pytest.approx((0.7, 0.4), abs=1e-4)


def test_inverse_affine_ignores_invalid_and_unmasked_samples(caplog):
    d_fast = np.array([-1, 0, 1, 2, np.nan, 5, np.inf, 7, 8])
    ref = np.array([2, 1, 2 / 3, 100, 2, 0, 2, np.nan, -1])
    mask = np.array([True, True, True, False, True, True, True, True, True])

    with caplog.at_level("INFO", logger="wrap3d.depth_align"):
        assert fit_inverse_affine(d_fast, ref, mask) == pytest.approx((0.5, 1.0))

    assert "condition=" in caplog.text
    assert "scale-only" not in caplog.text


@pytest.mark.parametrize("spread", [0.0, 1e-5])
def test_inverse_affine_logs_scale_only_fallback(caplog, spread):
    d_fast = np.linspace(1.0 - spread, 1.0 + spread, 20)
    ref = 1 / (2 * d_fast)

    a, b = fit_inverse_affine(d_fast, ref, np.ones(20, dtype=bool))

    assert (a, b) == pytest.approx((2.0, 0.0))
    np.testing.assert_allclose(apply_inverse_affine(d_fast, a, b), ref)
    assert "scale-only" in caplog.text
    assert "condition=" in caplog.text


def test_apply_inverse_affine_masks_invalid_depth():
    d_fast = np.array([[0.0, 1.0, -1.0], [-2.0, np.nan, np.inf]])

    actual = apply_inverse_affine(d_fast, 1.0, 1.0, x=math.log(2.0))

    np.testing.assert_allclose(actual, [[2, 1, np.nan], [np.nan, np.nan, np.nan]])


def test_fit_scale_uses_valid_masked_pairs():
    fast = np.array([1, 2, 3, np.nan, 0, -1, 3, 4])
    ref = np.array([2, 5, 100, 100, 100, 100, -1, np.inf])
    mask = np.array([True, True, False, True, True, True, True, True])

    assert fit_scale(fast, ref, mask) == pytest.approx(2.4)


def test_fit_scale_downweights_mismatched_depth_outlier():
    fast = np.ones(10)
    ref = np.array([2.0] * 9 + [100.0])

    assert fit_scale(fast, ref, np.ones(10, dtype=bool)) == pytest.approx(2.0, abs=1e-3)


def test_kalman_tracks_slow_drift():
    filt = ScaleKalman(rmse_good=0.015)
    x = 0.0
    for frame in range(1, 101):
        true_x = 0.002 * frame
        result = filt.update(math.exp(true_x - x), fitness=0.8, rmse=0.01)
        x = result["x"]
        assert result["accepted"]

    assert x == pytest.approx(0.2, abs=0.006)


def test_kalman_rejects_outlier_low_fitness():
    filt = ScaleKalman(rmse_good=0.015)
    rejected = filt.update(1.4, fitness=0.4, rmse=0.01)

    assert rejected == {"x": 0.0, "P": pytest.approx(0.0001), "accepted": False, "reason": "outlier"}


def test_kalman_skips_any_measurement_below_fitness_minimum():
    filt = ScaleKalman(rmse_good=0.015)
    rejected = filt.update(1.01, fitness=0.29, rmse=0.01)

    assert rejected == {
        "x": 0.0, "P": pytest.approx(0.0001), "accepted": False, "reason": "low_fitness",
    }


def test_kalman_accepts_genuine_jump():
    filt = ScaleKalman(sigma_drift=0.01, sigma_meas=0.02, rmse_good=0.015)
    accepted = filt.update(math.exp(0.09), fitness=0.6, rmse=0.015)

    assert accepted["accepted"]
    assert accepted["reason"] == "jump"
    assert accepted["x"] == pytest.approx(0.0832330827067669)
    assert accepted["P"] == pytest.approx(0.0006165413533834586)


def test_kalman_rejects_large_innovation_with_poor_rmse():
    filt = ScaleKalman(rmse_good=0.015)

    assert filt.update(1.4, fitness=0.9, rmse=0.03)["reason"] == "outlier"


@pytest.mark.parametrize("measurement, sign", [(2.0, 1), (0.5, -1)])
def test_kalman_cap(measurement, sign):
    filt = ScaleKalman(rmse_good=0.015, max_scale_step=0.10)
    first = filt.update(measurement, fitness=0.9, rmse=0.01)
    second = filt.update(measurement, fitness=0.9, rmse=0.01)

    assert first["accepted"] and second["accepted"]
    assert first["reason"] == second["reason"] == "jump_capped"
    assert first["x"] == pytest.approx(sign * math.log(1.1))
    assert second["x"] == pytest.approx(2 * sign * math.log(1.1))


@pytest.mark.parametrize("scale", [0.0, -1.0, np.inf, np.nan])
def test_kalman_rejects_invalid_residual_scale(scale):
    filt = ScaleKalman(rmse_good=0.015)
    rejected = filt.update(scale, fitness=0.9, rmse=0.01)

    assert rejected == {
        "x": 0.0, "P": pytest.approx(0.0001), "accepted": False, "reason": "invalid_measurement",
    }
