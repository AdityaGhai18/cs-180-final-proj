"""Wall-clock playback with asynchronous workers and source-frame provenance."""
from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path
from typing import Literal

import numpy as np

from ..async_worker import (InterleavedWorker, JobResult, ThreadWorker,
                            WorkerAdapter)
from ..data.clip import Clip
from ..metrics import MemoryMonitor
from ..methods.base import WrapMethod, validate_output
from .offline import (RunConfig, build_init, check_mask_policy, loggable_meta, resolve_depth,
                      resolve_K, update_mask)
from .replay import LABEL, arrival
from .runlog import RUNS_DIR, git_info, make_run_dir, package_versions, write_json


def _agreed(per_repeat: list[dict], key: str) -> str:
    values = {r[key] for r in per_repeat}
    return values.pop() if len(values) == 1 else "differs across repeats"


def _result_row(result: JobResult) -> dict:
    job = result.job
    row = {"kind": job.kind, "src_frame": job.src_frame,
           "src_timestamp": job.src_timestamp, "src_pose": job.src_pose,
           "generation": job.generation, "released_frame": result.released_frame,
           "ms": result.ms, "error": result.error}
    summary = getattr(result.value, "log_summary", None)
    if callable(summary):
        row["result"] = summary()   # e.g. a bundle solve's nfev and stopped_by
    return row


def _one_repeat(clip: Clip, method: WrapMethod, cfg: RunConfig,
                worker_kind: Literal["thread", "interleaved"], fps: float,
                mask_policy=None) -> dict:
    policy_mask0, policy_start_ms = None, 0.0
    if mask_policy is None:
        masks = clip.input_masks(cfg.mask_source)
    else:
        p0 = time.perf_counter()
        policy_mask0 = mask_policy.start(clip)       # live frame-0 SAM 3, startup work
        policy_start_ms = (time.perf_counter() - p0) * 1000
    init = build_init(clip, method, cfg, mask0=policy_mask0)
    base_worker = ThreadWorker(max_pending=1) if worker_kind == "thread" else InterleavedWorker(max_pending=1)
    worker = WorkerAdapter(base_worker)
    # Methods may submit during initialize; attach the adapter first.
    method.worker = worker
    if mask_policy is not None:
        mask_policy.attach(method, worker)

    t0 = time.perf_counter()
    method.initialize(init)
    startup_ms = (time.perf_counter() - t0) * 1000 + policy_start_ms
    precision = device = None
    timeline: list[dict] = []
    jobs: list[dict] = []
    skipped: list[int] = []
    foreground_sum = 0.0

    def collect(now_frame: int, frame_waiting: bool) -> None:
        worker.prefetch(now_frame, frame_waiting=frame_waiting)
        jobs.extend(_result_row(r) for r in worker.drain_completed())

    try:
        # Frame 0 is the startup image, matching ReplayClock's pre-clock frame.
        collect(0, frame_waiting=True)
        frame0 = clip.frame(0)
        if mask_policy is None:
            mask0 = update_mask(masks[0], method, 0)
        before = worker.busy_ms_total
        u0 = time.perf_counter()
        if mask_policy is not None:
            mask0 = update_mask(mask_policy.mask_for(0, frame0, method), method, 0)
            m0 = time.perf_counter()
        out0 = method.update(frame0, mask0, float(clip.timestamps[0]))
        if mask_policy is not None:
            seg_record = {**mask_policy.on_result(0, frame0, out0),
                          "method_update_ms": (time.perf_counter() - m0) * 1000}
        update0_ms = (time.perf_counter() - u0) * 1000
        validate_output(out0, mask0, frame_shape=frame0.shape[:2])
        precision = out0.diagnostics.get("precision")
        device = out0.diagnostics.get("device")
        collect(0, frame_waiting=True)
        out0.events.extend(worker.drain_events())
        foreground_sum += update0_ms
        timeline.append({"frame": 0, "timestamp": float(clip.timestamps[0]),
                         "arrival_ms": None, "start_ms": 0.0,
                         "finish_ms": update0_ms, "latency_ms": None,
                         "update_ms": update0_ms, "foreground_ms": update0_ms,
                         "job_ms": max(0.0, worker.busy_ms_total - before),
                         "events": list(out0.events)})
        if mask_policy is not None:
            timeline[-1]["segmentation"] = seg_record

        clock_start = time.perf_counter()
        next_frame = 1
        while next_frame < clip.n_frames:
            due = clock_start + arrival(next_frame, fps)
            delay = due - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            now = time.perf_counter()
            newest = min(clip.n_frames - 1,
                         max(next_frame, math.floor((now - clock_start) * fps + 1e-9) + 1))
            if newest > next_frame:
                skipped.extend(range(next_frame, newest))
            k = newest
            frame = clip.frame(k)
            if mask_policy is None:
                mask = update_mask(masks[k], method, k)
            collect(k, frame_waiting=True)
            busy_before = worker.busy_ms_total
            update_start = time.perf_counter()
            if mask_policy is not None:
                # Synchronous segmentation and late-mask integration are in the timed region.
                mask = update_mask(mask_policy.mask_for(k, frame, method), method, k)
                m0 = time.perf_counter()
            out = method.update(frame, mask, float(clip.timestamps[k]))
            if mask_policy is not None:
                seg_record = {**mask_policy.on_result(k, frame, out),
                              "method_update_ms": (time.perf_counter() - m0) * 1000}
            update_finish = time.perf_counter()
            update_ms = (update_finish - update_start) * 1000
            validate_output(out, mask, frame_shape=frame.shape[:2])
            precision = out.diagnostics.get("precision", precision)
            device = out.diagnostics.get("device", device)

            next_due = (clock_start + arrival(k + 1, fps)
                        if k + 1 < clip.n_frames else math.inf)
            frame_waiting = time.perf_counter() >= next_due
            collect(k, frame_waiting=frame_waiting)
            out.events.extend(worker.drain_events())
            busy_after = worker.busy_ms_total
            frame_job_ms = max(0.0, busy_after - busy_before)
            # Interleaved jobs are run outside update(), between frames; the update time
            # therefore remains the foreground component and job time is counted once.
            foreground_sum += update_ms
            actual_arrival = clock_start + arrival(k, fps)
            timeline.append({"frame": k, "timestamp": float(clip.timestamps[k]),
                             "arrival_ms": (actual_arrival - clock_start) * 1000,
                             "start_ms": (update_start - clock_start) * 1000,
                             "finish_ms": (update_finish - clock_start) * 1000,
                             "latency_ms": (update_finish - actual_arrival) * 1000,
                             "update_ms": update_ms, "foreground_ms": update_ms,
                             "job_ms": frame_job_ms, "events": list(out.events)})
            if mask_policy is not None:
                timeline[-1]["segmentation"] = seg_record
            next_frame = k + 1

        stream_end = time.perf_counter()
        if worker_kind == "thread":
            base_worker.wait_idle(timeout=30.0)
            base_worker.close(wait=True)
        # Drain any final result; InterleavedWorker may run the last queued job here.
        collect(clip.n_frames - 1, frame_waiting=False)
        out_events = worker.drain_events()
        if out_events and timeline:
            timeline[-1]["events"].extend(out_events)
        wall_ms = (stream_end - clock_start) * 1000
        latencies = [row["latency_ms"] for row in timeline[1:]
                     if row["latency_ms"] is not None]
        n_steps = len(timeline) - 1
        policy_summary = {} if mask_policy is None else {"mask_policy": mask_policy.summary()}
        return {**policy_summary, "fps": (n_steps * 1000 / wall_ms) if wall_ms > 0 else 0.0,
                "latency_p50_ms": float(np.percentile(latencies, 50)) if latencies else 0.0,
                "latency_p95_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
                "startup_ms": startup_ms, "budget_ms_per_100":
                    (foreground_sum + worker.busy_ms_total) * 100 / max(1, len(timeline)),
                "n_frames_processed": len(timeline),
                "precision": precision or getattr(method, "precision", None) or "unreported",
                "device": device or getattr(method, "device", None) or "unreported",
                "processed_frames": [row["frame"] for row in timeline],
                "skipped_frames": skipped, "wall_ms": wall_ms,
                "per_frame": timeline, "per_job": jobs}
    finally:
        if worker_kind == "thread":
            base_worker.close(wait=True)


def run_realtime(clip: Clip, method: WrapMethod, cfg: RunConfig,
                 worker_kind: Literal["thread", "interleaved"] = "thread",
                 repeats: int = 3, fps: float = 30.0,
                 out_root: Path = RUNS_DIR, mask_policy=None) -> Path:
    """Play a clip against wall-clock arrivals and write timing plus provenance.

    ``mask_policy`` supplies the masks as in ``run_offline`` (each repeat restarts it,
    frame-0 SAM 3 included in ``startup_ms``); its segmentation, synchronous or as jobs on
    the repeat's worker, is inside the timed region, so fps and latency include it.
    Timeline rows gain ``segmentation``; each repeat gains ``mask_policy`` (the call
    summary); realtime.json gains ``mask_policy`` (parameters and ``per_repeat``
    summaries) and ``mask_source`` reads ``mask_policy:<name>``.
    """
    if worker_kind not in ("thread", "interleaved"):
        raise ValueError("worker_kind must be 'thread' or 'interleaved'")
    if repeats < 1 or fps <= 0:
        raise ValueError("repeats and fps must be positive")
    clip.validate()
    check_mask_policy(cfg, mask_policy)
    if mask_policy is None:
        clip.input_masks(cfg.mask_source)
    K = resolve_K(clip, cfg, method.needs_K)
    depth = resolve_depth(clip, cfg)
    landmarks = clip.landmarks.get(cfg.landmark_source) if cfg.landmark_source else None
    per_repeat = []
    for _ in range(repeats):
        with MemoryMonitor() as memory:
            repeat = _one_repeat(clip, method, cfg, worker_kind, fps, mask_policy)
        repeat["memory"] = memory.result()
        per_repeat.append(repeat)
    mps = [r["memory"]["peak_mps_driver_mb"] for r in per_repeat
           if r["memory"]["peak_mps_driver_mb"] is not None]
    peak_memory = {"peak_rss_mb": max(r["memory"]["peak_rss_mb"] for r in per_repeat),
                   "peak_mps_driver_mb": max(mps) if mps else None,
                   "mps_available": bool(mps)}
    summary = {key: float(statistics.median(r[key] for r in per_repeat))
               for key in ("fps", "latency_p50_ms", "latency_p95_ms", "startup_ms",
                           "budget_ms_per_100")}
    realtime_config = cfg.to_log()
    realtime_config["worker_kind"] = worker_kind
    run_dir = make_run_dir(out_root, cfg.experiment, clip.id, method.name)
    h, w = clip.frame(0).shape[:2]
    doc = {
        "label": LABEL, "clip_id": clip.id, "method": method.name,
        "method_params": getattr(method, "run_params", None), "repeats": repeats,
        "fps_clock": fps, **summary, "memory": peak_memory, "per_repeat": per_repeat,
        "n_frames_processed": per_repeat[0]["n_frames_processed"],
        "resolution": [w, h],
        "precision": _agreed(per_repeat, "precision"),
        "device": _agreed(per_repeat, "device"),
        "K": K, "K_source": K.source if K is not None else None, "seed": cfg.seed,
        "mask_source": cfg.mask_source, "landmark_source": cfg.landmark_source,
        "landmark_strength": landmarks.strength if landmarks is not None else None,
        "config": realtime_config, "controls_used": sorted(cfg.controls),
        "control": bool(cfg.controls) or cfg.mask_control,
        "depth_model": depth.model_id if depth is not None else None,
        "depth": depth.meta() if depth is not None else None,
        "clip_meta": loggable_meta(clip.meta),
        "worker_kind": worker_kind,
        "nominal_ms": {},
        "per_frame": [repeat["per_frame"] for repeat in per_repeat],
        "per_job": [repeat["per_job"] for repeat in per_repeat],
        **git_info(), "versions": package_versions(),
    }
    if mask_policy is not None:
        doc["mask_source"] = f"{cfg.mask_source}:{mask_policy.name}"
        doc["mask_policy"] = {**mask_policy.run_params(),
                              "per_repeat": [r["mask_policy"] for r in per_repeat]}
    doc["nominal_ms"] = measure_nominal_ms(doc)
    doc["config"]["nominal_ms"] = doc["nominal_ms"]
    write_json(run_dir / "realtime.json", doc)
    return run_dir


def measure_nominal_ms(realtime_json) -> dict[str, float]:
    """Median observed job duration per kind from a realtime document or its path."""
    if isinstance(realtime_json, (str, Path)):
        path = Path(realtime_json)
        if path.is_dir():
            path = path / "realtime.json"
        realtime_json = json.loads(path.read_text())
    if not isinstance(realtime_json, dict):
        raise TypeError("realtime_json must be a mapping or path")
    values: dict[str, list[float]] = {}
    for repeat in realtime_json.get("per_repeat", []):
        for result in repeat.get("per_job", []):
            ms = result.get("ms")
            if ms is not None and np.isfinite(ms) and ms >= 0:
                values.setdefault(str(result["kind"]), []).append(float(ms))
    return {kind: float(statistics.median(samples)) for kind, samples in sorted(values.items())}
