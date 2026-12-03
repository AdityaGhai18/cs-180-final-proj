"""Scalar Kalman filter for residual scale measurements from registration."""
from __future__ import annotations

import math
from typing import TypedDict


class ScaleUpdate(TypedDict):
    x: float
    P: float
    accepted: bool
    reason: str


class ScaleKalman:
    """Filter log scale as specified in PROPOSAL A.5 Layer 4.

    Frame zero defines the scale, so both the correction and its variance
    start at zero. Pass ``rmse_good`` in the same units as ICP RMSE.
    """

    def __init__(
        self,
        sigma_drift: float = 0.01,
        sigma_meas: float = 0.02,
        fit_min: float = 0.3,
        fit_good: float = 0.6,
        *,
        rmse_good: float,
        max_scale_step: float = 0.10,
    ) -> None:
        self.x = 0.0
        self.P = 0.0
        self.q = sigma_drift**2
        self.measurement_variance = sigma_meas**2
        self.fit_min = fit_min
        self.fit_good = fit_good
        self.rmse_good = rmse_good
        self.max_log_step = math.log1p(max_scale_step)

    def _result(self, accepted: bool, reason: str) -> ScaleUpdate:
        return {"x": self.x, "P": self.P, "accepted": accepted, "reason": reason}

    def update(self, s_meas: float, fitness: float, rmse: float) -> ScaleUpdate:
        """Predict for one frame and update from a residual scale when gated in."""
        self.P += self.q
        if not math.isfinite(fitness):
            return self._result(False, "invalid_measurement")
        if fitness < self.fit_min:
            return self._result(False, "low_fitness")
        if not math.isfinite(s_meas) or s_meas <= 0:
            return self._result(False, "invalid_measurement")

        # z = x + log(s_meas), so the innovation z - x is just log(s_meas).
        innovation = math.log(s_meas)
        r = self.measurement_variance / max(fitness, 0.05)
        jump = innovation**2 > 9 * (self.P + r)
        if jump:
            if not (fitness >= self.fit_good and 0 <= rmse <= self.rmse_good):
                return self._result(False, "outlier")
            self.P += innovation**2

        total_variance = self.P + r
        gain = self.P / total_variance if total_variance else 0.0
        step = gain * innovation
        self.P *= 1 - gain
        capped = abs(step) > self.max_log_step
        if capped:
            step = math.copysign(self.max_log_step, step)
        self.x += step

        reason = "jump" if jump else "accepted"
        if capped:
            reason = "jump_capped" if jump else "capped"
        return self._result(True, reason)
