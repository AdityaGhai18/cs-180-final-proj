"""Replay runner: a method's fps, latency and startup under layer 1's real-time clock.

The clock is reproduced from ``realtime_tracking/tracking/evaluate.py`` (layer 1):
frame k arrives at ``(k - 1) / FPS``; frame 0 is the startup frame, processed at
t = 0 and excluded from latency and fps. After a step the next frame is
``max(last + 1, floor(t * FPS + 1e-9) + 1)`` (frames that arrived while the method
was busy are skipped), the clock waits for that frame to arrive, and the output
is available at ``t + step``. Latency is ``finish - arrival(src)``;
fps is ``len(step_times) / sum(step_times)``.

This measures wrapping only, on cached masks: masks come from the clip, not from a
segmenter running inside the clock. Timing runs repeat and report the median;
resolution, precision and device are logged.
"""
from __future__ import annotations

import math
import statistics
import time
from pathlib import Path
from typing import Callable

import numpy as np

from ..data.clip import Clip
from ..methods.base import WrapMethod, WrapOutput
from .offline import RunConfig, build_init, loggable_meta, resolve_depth, resolve_K, update_mask
from .runlog import RUNS_DIR, git_info, make_run_dir, package_versions, write_json

FPS = 30.0
LABEL = "wrapping only, cached masks"


def arrival(k: int, fps: float = FPS) -> float:
    """Simulated time frame k arrives (layer 1: the clock starts when startup on frame 0 is done)."""
    return (k - 1) / fps


class ReplayClock:
    """Layer 1's real-time loop, one step at a time: ``next_frame()`` then ``finish(step)``."""

    def __init__(self, n_frames: int, fps: float = FPS):
        self.n_frames, self.fps = n_frames, fps
        self.t, self.last = 0.0, 0
        self.idx = 0

    def next_frame(self) -> int | None:
        """Frame to process next (the clock waits for its arrival), or None when done."""
        idx = max(self.last + 1, math.floor(self.t * self.fps + 1e-9) + 1)
        if idx >= self.n_frames:
            return None
        self.t = max(self.t, arrival(idx, self.fps))
        self.idx = idx
        return idx

    def finish(self, step: float) -> tuple[int, float, float]:
        """Record that the step on the current frame took ``step`` s; ``(frame, arrival, finish)``."""
        self.t += step
        self.last = self.idx
        return self.idx, arrival(self.idx, self.fps), self.t


def replay_schedule(step_seconds: Callable[[int], float], n_frames: int,
                    fps: float = FPS) -> list[tuple[int, float, float]]:
    """``(frame, arrival, finish)`` per processed frame; frame 0 is the startup frame (finish 0)."""
    out = [(0, arrival(0, fps), 0.0)]
    clock = ReplayClock(n_frames, fps)
    while (k := clock.next_frame()) is not None:
        out.append(clock.finish(step_seconds(k)))
    return out


def _one_repeat(clip: Clip, method: WrapMethod, cfg: RunConfig,
                recorded_ms: Callable[[int], float] | None = None,
                is_timed: Callable[[int], bool] | None = None,
                extra_step_ms: Callable[[int, WrapOutput], float] | None = None) -> dict:
    masks = clip.input_masks(cfg.mask_source)
    init = build_init(clip, method, cfg)
    t0 = time.perf_counter()
    method.initialize(init)
    startup_s = time.perf_counter() - t0
    if recorded_ms is not None:
        startup_s += recorded_ms(0) / 1000      # frame 0's model time is part of startup
    precision = device = None
    UNREPORTED = "unreported"

    def update(k: int) -> tuple[float, float]:
        nonlocal precision, device
        frame, mask = clip.frame(k), update_mask(masks[k], method, k)
        u0 = time.perf_counter()
        out = method.update(frame, mask, float(clip.timestamps[k]))
        added_s = 0.0
        if recorded_ms is None:
            dt = time.perf_counter() - u0
            if extra_step_ms is not None:
                added_ms = float(extra_step_ms(k, out))
                if not math.isfinite(added_ms) or added_ms < 0:
                    raise ValueError(f"extra_step_ms({k}) must be finite and nonnegative")
                added_s = added_ms / 1000
                dt += added_s
        else:
            dt = recorded_ms(k) / 1000
        precision = out.diagnostics.get("precision", precision)
        device = out.diagnostics.get("device", device)
        return dt, added_s

    # frame 0 is the startup frame: its update is run (state setup) but not timed into fps/latency
    _, frame0_added_s = update(0)
    startup_s += frame0_added_s
    clock, steps, lats, t_steps, t_lats = ReplayClock(clip.n_frames), [], [], [], []
    while (k := clock.next_frame()) is not None:
        step, _ = update(k)
        _, arr, fin = clock.finish(step)
        steps.append(step)
        lats.append(1000 * (fin - arr))
        if is_timed is None or is_timed(k):
            t_steps.append(step)
            t_lats.append(1000 * (fin - arr))
    timed_only = {} if is_timed is None else {
        "fps_timed_only": len(t_steps) / sum(t_steps) if t_steps else 0.0,
        "latency_p50_ms_timed_only": float(np.percentile(t_lats, 50)) if t_lats else 0.0,
        "latency_p95_ms_timed_only": float(np.percentile(t_lats, 95)) if t_lats else 0.0}
    return {**timed_only, "fps": len(steps) / sum(steps) if steps else 0.0,
            "latency_p50_ms": float(np.percentile(lats, 50)) if lats else 0.0,
            "latency_p95_ms": float(np.percentile(lats, 95)) if lats else 0.0,
            "startup_ms": 1000 * startup_s, "n_frames_processed": len(steps) + 1,
            "precision": precision or getattr(method, "precision", None) or UNREPORTED,
            "device": device or getattr(method, "device", None) or UNREPORTED}


def _agreed(per_repeat: list[dict], key: str) -> str:
    """The value all repeats reported, or "differs across repeats" (see ``per_repeat``)."""
    values = {r[key] for r in per_repeat}
    return values.pop() if len(values) == 1 else "differs across repeats"


def run_replay(clip: Clip, method: WrapMethod, cfg: RunConfig, repeats: int = 3,
               out_root: Path = RUNS_DIR, *, recorded_ms: Callable[[int], float] | None = None,
               is_timed: Callable[[int], bool] | None = None,
               extra_step_ms: Callable[[int, WrapOutput], float] | None = None,
               label: str = LABEL, extra: dict | None = None) -> Path:
    """Replay ``clip`` through ``method`` ``repeats`` times; write ``replay.json``; return the run dir.

    ``recorded_ms`` (frame -> ms) replaces the measured step time with recorded time (pre-pass
    replay, see ``wrap3d.prepass.run_replay_recorded``). ``extra_step_ms`` adds a recorded stage
    cost from the just-produced output to measured update wall time; on frame 0 it is charged to
    startup. ``label`` and ``extra`` go into replay.json.
    """
    clip.validate()
    clip.input_masks(cfg.mask_source)
    K = resolve_K(clip, cfg, method.needs_K)
    depth = resolve_depth(clip, cfg)      # cached; logged only (each repeat's build_init reloads it)
    landmarks = clip.landmarks.get(cfg.landmark_source)
    per_repeat = [_one_repeat(clip, method, cfg, recorded_ms, is_timed, extra_step_ms)
                  for _ in range(repeats)]
    med = {k: float(statistics.median(r[k] for r in per_repeat))
           for k in ("fps", "latency_p50_ms", "latency_p95_ms", "startup_ms")}
    if is_timed is not None:
        med.update({k: float(statistics.median(r[k] for r in per_repeat))
                    for k in ("fps_timed_only", "latency_p50_ms_timed_only",
                              "latency_p95_ms_timed_only")})
    run_dir = make_run_dir(out_root, cfg.experiment, clip.id, method.name)
    h, w = clip.frame(0).shape[:2]
    write_json(run_dir / "replay.json", {
        "label": label, "clip_id": clip.id, "method": method.name, "repeats": repeats,
        "fps_clock": FPS, **med, "per_repeat": per_repeat,
        "n_frames_processed": per_repeat[0]["n_frames_processed"],
        "resolution": [w, h],
        "precision": _agreed(per_repeat, "precision"),
        "device": _agreed(per_repeat, "device"),
        "K": K, "K_source": K.source if K is not None else None, "seed": cfg.seed,
        "mask_source": cfg.mask_source, "landmark_source": cfg.landmark_source,
        "landmark_strength": landmarks.strength if landmarks is not None else None,
        "config": cfg.to_log(), "controls_used": sorted(cfg.controls),
        "control": bool(cfg.controls) or cfg.mask_control or bool((extra or {}).get("control")),
        "depth_model": depth.model_id if depth is not None else None,
        "depth": depth.meta() if depth is not None else None,
        "clip_meta": loggable_meta(clip.meta),
        **{k: v for k, v in (extra or {}).items() if k != "control"}, **git_info(), "versions": package_versions()})
    return run_dir
