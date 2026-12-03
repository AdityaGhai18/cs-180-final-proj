"""Update schedules for Experiment 5 and later triggered methods."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Protocol

import numpy as np

from ..metrics.reprojection import reproj_rising


# Frozen from the Exp 5 dev-only 3x3 threshold sweep; evidence is in
# geometry/data/cache/exp5_tuning.json (Q15). Selected run IDs:
# 20261202-102402-467df8, 20261202-102415-9a5cd2, 20261202-102429-fb8cd0,
# 20261202-102443-8b7abb, 20261202-102459-1e0690, 20261202-102545-0b7b15.
FROZEN_TRIGGER_PARAMETERS = {
    "min_inliers": 25, "reproj_rise": 0.75, "window": 10,
    "min_coverage": 0.8, "min_gap": 5,
}


class Schedule(Protocol):
    """A deterministic gate for launching an expensive model update."""

    def should_launch(self, t: int, diag: dict,
                      last_launch: int | None) -> bool: ...


@dataclass(frozen=True)
class FixedN:
    """Launch on each positive source frame divisible by ``n``."""

    n: int

    def __post_init__(self) -> None:
        if isinstance(self.n, bool) or int(self.n) != self.n or self.n < 1:
            raise ValueError("FixedN.n must be a positive integer")

    def should_launch(self, t: int, diag: dict,
                      last_launch: int | None = None) -> bool:
        del diag
        t = int(t)
        return t > 0 and t % int(self.n) == 0 and (last_launch is None or t > last_launch)


@dataclass(frozen=True)
class Triggered:
    """Launch when pose support, reprojection, or current model coverage degrades."""

    min_inliers: int = 25
    reproj_rise: float = 0.5
    window: int = 10
    min_coverage: float = 0.7
    min_gap: int = 5

    def __post_init__(self) -> None:
        if isinstance(self.min_inliers, bool) or int(self.min_inliers) != self.min_inliers \
                or self.min_inliers < 0:
            raise ValueError("min_inliers must be a non-negative integer")
        if not np.isfinite(self.reproj_rise) or self.reproj_rise < 0:
            raise ValueError("reproj_rise must be finite and non-negative")
        if isinstance(self.window, bool) or int(self.window) != self.window or self.window < 1:
            raise ValueError("window must be a positive integer")
        if not np.isfinite(self.min_coverage) or not 0 <= self.min_coverage <= 1:
            raise ValueError("min_coverage must be in [0, 1]")
        if isinstance(self.min_gap, bool) or int(self.min_gap) != self.min_gap or self.min_gap < 1:
            raise ValueError("min_gap must be a positive integer")

    def should_launch(self, t: int, diag: dict,
                      last_launch: int | None = None) -> bool:
        t = int(t)
        if t <= 0 or (last_launch is not None and t - int(last_launch) < self.min_gap):
            return False
        try:
            n_inliers = int(diag.get("n_inliers", 0))
        except (TypeError, ValueError, OverflowError):
            n_inliers = 0
        coverage = diag.get("model_coverage_frac")
        try:
            coverage = float(coverage)
        except (TypeError, ValueError, OverflowError):
            coverage = float("nan")
        low_coverage = np.isfinite(coverage) and coverage < self.min_coverage
        history = diag.get("reproj_history", ())
        return (n_inliers < self.min_inliers
                or reproj_rising(history, self.window, self.reproj_rise)
                or low_coverage)


def make_schedule(name: str, *, trigger_parameters: dict | None = None) -> Schedule:
    """Create a named fixed or triggered schedule."""
    if name == "triggered":
        parameters = FROZEN_TRIGGER_PARAMETERS if trigger_parameters is None else trigger_parameters
        return Triggered(**parameters)
    if trigger_parameters is not None:
        raise ValueError("trigger_parameters are only valid for the triggered schedule")
    if name.startswith("fixed_"):
        suffix = name.removeprefix("fixed_")
        try:
            n = int(suffix)
        except ValueError:
            n = 0
        if n > 0 and str(n) == suffix:
            return FixedN(n)
    raise ValueError("schedule must be 'triggered' or 'fixed_<positive integer>'")


def _budget_for_run(run_dir: Path, label: str) -> float | None:
    run_path, metrics_path = run_dir / "run.json", run_dir / "metrics.json"
    try:
        run = json.loads(run_path.read_text())
        metrics = json.loads(metrics_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if (run.get("status") != "complete"
            or (run.get("config") or {}).get("label", "") != label):
        return None
    value = (metrics.get("budget") or {}).get("ms_per_100_frames")
    return float(value) if isinstance(value, (int, float)) and np.isfinite(value) else None


def _latest_budget(method_dir: Path, label: str) -> tuple[Path, float] | None:
    matches = []
    if not method_dir.is_dir():
        return None
    for run_dir in method_dir.iterdir():
        if not run_dir.is_dir():
            continue
        budget = _budget_for_run(run_dir, label)
        if budget is not None:
            matches.append((run_dir, budget))
    return max(matches, key=lambda item: item[0].name) if matches else None


def match_budget(triggered_run_dir, candidates=(5, 10, 20), *,
                 measured_budgets: dict | None = None) -> int:
    """Choose/interpolate fixed N to match a completed triggered quality run.

    Candidate runs are found beside the triggered run, under the same clip and with
    the same condition label unless ``measured_budgets`` is supplied. That mapping
    uses actual realtime ``budget_ms_per_100`` values, with the triggered value under
    the ``"triggered"`` key and fixed schedules under integer N keys. If none is
    within 10% of the triggered budget, a line is interpolated in update frequency
    (1/N), using the two closest available candidate budgets; endpoint extrapolation
    is used when the target is outside their measured range.
    """
    run_dir = Path(triggered_run_dir)
    if run_dir.is_file():
        run_dir = run_dir.parent
    try:
        run = json.loads((run_dir / "run.json").read_text())
        metrics = json.loads((run_dir / "metrics.json").read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"triggered run is incomplete: {run_dir}") from exc
    if (run.get("status") != "complete"
            or not str(run.get("method", "")).startswith("memory_keyframes_triggered")):
        raise ValueError(f"expected a complete memory_keyframes_triggered run: {run_dir}")
    target = ((metrics.get("budget") or {}).get("ms_per_100_frames")
              if measured_budgets is None else measured_budgets.get("triggered"))
    if not isinstance(target, (int, float)) or not np.isfinite(target) or target < 0:
        raise ValueError(f"triggered run has no finite compute budget: {run_dir}")
    label = (run.get("config") or {}).get("label", "")
    clip_dir = run_dir.parent.parent
    rows = []
    seen = set()
    for candidate in candidates:
        n = int(candidate)
        if isinstance(candidate, bool) or n < 1 or n != candidate or n in seen:
            raise ValueError("candidates must be distinct positive integers")
        seen.add(n)
        if measured_budgets is None:
            found = _latest_budget(clip_dir / f"memory_keyframes_fixed_{n}", label)
            if found is not None:
                rows.append((n, found[1]))
        else:
            budget = measured_budgets.get(n)
            if isinstance(budget, (int, float)) and np.isfinite(budget) and budget >= 0:
                rows.append((n, float(budget)))
    if not rows:
        raise ValueError(f"no complete fixed-N budget runs match {run_dir} (label={label!r})")
    tolerance = 0.1 * max(float(target), 1e-12)
    within = [row for row in rows if abs(row[1] - float(target)) <= tolerance]
    if within:
        return min(within, key=lambda row: (abs(row[1] - float(target)), row[0]))[0]
    rows.sort(key=lambda row: row[1])
    if len(rows) == 1:
        return rows[0][0]
    bracket = None
    for left, right in zip(rows, rows[1:]):
        if left[1] <= target <= right[1]:
            bracket = left, right
            break
    if bracket is None:
        bracket = (rows[0], rows[1]) if target < rows[0][1] else (rows[-2], rows[-1])
    (n0, b0), (n1, b1) = bracket
    x0, x1 = 1.0 / n0, 1.0 / n1
    if np.isclose(b1, b0):
        return min((n0, n1), key=lambda n: (abs((b0 + b1) / 2 - target), n))
    x = x0 + (float(target) - b0) * (x1 - x0) / (b1 - b0)
    if not np.isfinite(x) or x <= 0:
        return min((n0, n1), key=lambda n: abs(({n0: b0, n1: b1}[n]) - target))
    return max(1, int(round(1.0 / x)))
