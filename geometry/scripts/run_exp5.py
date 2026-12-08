"""Run Experiment 5's surface-memory and adaptive-update matrix.

Usage:
    python scripts/run_exp5.py --dev
    python scripts/run_exp5.py --tune
    python scripts/run_exp5.py --timing
    python scripts/run_exp5.py --quality
    python scripts/run_exp5.py --all

All inputs and model weights must already be available locally. Timing mode uses
three-repeat ThreadWorker runs and must be started on an idle host (R19/Q16).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
import traceback
from pathlib import Path

import psutil

from wrap3d.depth import ALLOW_DOWNLOAD_ENV
from wrap3d.methods import MemoryMethod, FROZEN_TRIGGER_PARAMETERS, match_budget
from wrap3d.runner.matrix import EVAL_MATRIX, ClipSpec, available_mask_sources, iter_clips
from wrap3d.runner.offline import RunConfig, run_offline
from wrap3d.runner.realtime import run_realtime
from wrap3d.runner.runlog import RUNS_DIR, write_json

EXPERIMENT = "exp5"
REPEATS = 3
TRIGGER_TUNING_CACHE = Path(__file__).resolve().parents[1] / "data" / "cache" / "exp5_tuning.json"
def _parameter_tag(value) -> str:
    return str(value).replace(".", "p").replace("-", "m")


CORE_TRIGGER_METHOD = (
    "memory_keyframes_triggered"
    f"_min{_parameter_tag(FROZEN_TRIGGER_PARAMETERS['min_inliers'])}"
    f"_rise{_parameter_tag(FROZEN_TRIGGER_PARAMETERS['reproj_rise'])}"
    f"_w{_parameter_tag(FROZEN_TRIGGER_PARAMETERS['window'])}"
    f"_cov{_parameter_tag(FROZEN_TRIGGER_PARAMETERS['min_coverage'])}"
    f"_gap{_parameter_tag(FROZEN_TRIGGER_PARAMETERS['min_gap'])}"
)
CORE_METHODS = (
    "memory_prev_only", "memory_anchor0", "memory_keyframes_fixed_5",
    "memory_keyframes_fixed_10", "memory_keyframes_fixed_20", CORE_TRIGGER_METHOD,
)
TRIGGER_TUNING_GRID = {
    "reproj_rise": (0.25, 0.5, 0.75),
    "min_coverage": (0.6, 0.7, 0.8),
}


TIMING_GATE_MARKERS = ("pytest", "run_exp", "benchmark", "torchrun", "prepass")


def _own_lineage() -> set[int]:
    """This process and its ancestors: a wrapper such as ``caffeinate python run_expN.py``
    (or the shell that started it) carries this script's name and is not a competing run."""
    pids = {os.getpid()}
    try:
        process = psutil.Process()
        pids.update(p.pid for p in process.parents())
    except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
        pass
    return pids


_CAFFEINATE_ARG_FLAGS = ("-t", "-w")


def _caffeinate_wrapped(cmdline: list[str]) -> list[str] | None:
    """The command a ``caffeinate [flags] <cmd>`` argv wraps, or None if it is not caffeinate."""
    if not cmdline or os.path.basename(cmdline[0]) != "caffeinate":
        return None
    i = 1
    while i < len(cmdline) and cmdline[i].startswith("-"):
        i += 2 if cmdline[i] in _CAFFEINATE_ARG_FLAGS else 1
    return cmdline[i:]


def _same_interpreter(ours: str, theirs: str, cwd: str | None) -> bool:
    if os.path.basename(ours) == os.path.basename(theirs):
        return True
    if cwd and not os.path.isabs(theirs):
        theirs = os.path.join(cwd, theirs)
    return os.path.realpath(ours) == os.path.realpath(theirs)


def _is_own_caffeinate_wrapper(process, own_cmdline: list[str]) -> bool:
    """macOS ``caffeinate -i <cmd>`` runs ``<cmd>`` as a sibling, not a child, so the lineage
    misses it. Treat caffeinate wrapping exactly our own command line as self; a caffeinate
    wrapping any other command (another run_exp, a pytest) still blocks."""
    wrapped = _caffeinate_wrapped(process.info.get("cmdline") or [])
    if not wrapped or not own_cmdline or len(wrapped) != len(own_cmdline):
        return False
    if wrapped[1:] != own_cmdline[1:]:
        return False
    try:
        cwd = process.cwd()
    except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess, OSError):
        cwd = None
    return _same_interpreter(own_cmdline[0], wrapped[0], cwd)


def _assert_timing_host_idle(max_load: float = 4.0) -> None:
    """Enforce the Plan 1 R19 timing gate before any new realtime batch.

    Exp 10 added the ``"prepass"`` marker: an image-to-3D pre-pass (``prepass_sam3d.py``)
    holds the GPU and most of the memory, so no timing run may overlap it.
    """
    load1 = os.getloadavg()[0]
    if load1 >= max_load:
        raise RuntimeError(f"R19 timing gate: 1-minute host load is {load1:.2f} "
                           f"(must be < {max_load:g})")
    active = []
    markers = TIMING_GATE_MARKERS
    lineage = _own_lineage()
    try:
        own_cmdline = psutil.Process().cmdline()
    except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
        own_cmdline = []
    for process in psutil.process_iter(["pid", "cmdline"]):
        try:
            if process.info["pid"] in lineage or _is_own_caffeinate_wrapper(process, own_cmdline):
                continue
            command = " ".join(process.info.get("cmdline") or []).lower()
            if any(marker in command for marker in markers):
                active.append(f"pid={process.info['pid']} {command[:140]}")
        except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
    if active:
        raise RuntimeError("R19 timing gate: another benchmark/test process is active: "
                           + "; ".join(active[:5]))


def _method(method_name: str) -> MemoryMethod:
    if method_name == "memory_prev_only":
        variant, schedule = "prev_only", None
    elif method_name == "memory_anchor0":
        variant, schedule = "anchor0", None
    elif method_name == CORE_TRIGGER_METHOD:
        variant, schedule = "keyframes", "triggered"
    elif method_name.startswith("memory_keyframes_fixed_"):
        variant, schedule = "keyframes", method_name.removeprefix("memory_keyframes_")
    else:
        raise ValueError(f"unknown Experiment 5 method {method_name!r}")
    trigger_parameters = dict(FROZEN_TRIGGER_PARAMETERS) if schedule == "triggered" else None
    return MemoryMethod(variant, schedule=schedule, trigger_parameters=trigger_parameters,
                        depth_source="depthpro", seed=0)


def _label(mask: str, spec: ClipSpec, intrinsics: str) -> str:
    return (f"{mask} / {spec.landmark_source} / depthpro / K={intrinsics} / "
            "coord=obj; mapping=triplanar")


def _config(spec: ClipSpec, mask: str, label: str, intrinsics: str,
            *, nominal_ms: dict[str, float] | None = None) -> RunConfig:
    return RunConfig(
        experiment=EXPERIMENT, mask_source=mask, landmark_source=spec.landmark_source,
        seed=0, write_videos=False, label=label, intrinsics_mode=intrinsics,
        depth_source="depthpro", nominal_ms=dict(nominal_ms or {}),
    )


def _expected_specs(dev: bool) -> list[ClipSpec]:
    return [s for s in EVAL_MATRIX[EXPERIMENT] if bool(s.dev) == bool(dev)]


def _expected_keys(specs: list[ClipSpec], methods=CORE_METHODS) -> set[tuple[str, str, str]]:
    keys = set()
    for spec in specs:
        if spec.skip_reason:
            continue
        intrinsics = "dataset" if spec.loader in {"synthetic", "ycbv", "kubric"} else "estimated"
        for mask in spec.mask_sources:
            label = _label(mask, spec, intrinsics)
            keys.update((spec.clip_id, method, label) for method in methods)
    return keys


def _run_dirs(root: Path, clip_id: str, method_name: str) -> Path:
    return Path(root) / EXPERIMENT / clip_id.replace("/", "__") / method_name


def _latest_realtime(root: Path, clip_id: str, method_name: str,
                     label: str) -> dict | None:
    folder = _run_dirs(root, clip_id, method_name)
    for run_dir in sorted((p for p in folder.glob("*") if p.is_dir()),
                          key=lambda p: p.name, reverse=True):
        try:
            doc = json.loads((run_dir / "realtime.json").read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if (doc.get("method") == method_name and doc.get("clip_id") == clip_id
                and doc.get("repeats") == REPEATS
                and (doc.get("config") or {}).get("label", "") == label):
            return doc
    return None


def _realtime_budget(doc: dict | None) -> float | None:
    if doc is None:
        return None
    try:
        value = float(doc.get("budget_ms_per_100"))
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _measured_budgets(root: Path, clip_id: str, label: str) -> dict:
    """Return measured realtime budgets for this condition's triggered and fixed-N runs."""
    triggered = _realtime_budget(
        _latest_realtime(root, clip_id, CORE_TRIGGER_METHOD, label))
    if triggered is None:
        raise RuntimeError(f"missing measured triggered realtime budget for {clip_id}")
    budgets = {"triggered": triggered}
    clip_dir = _run_dirs(root, clip_id, "memory_keyframes_triggered").parent
    for method_dir in clip_dir.glob("memory_keyframes_fixed_*"):
        try:
            n = int(method_dir.name.removeprefix("memory_keyframes_fixed_"))
        except ValueError:
            continue
        value = _realtime_budget(
            _latest_realtime(root, clip_id, method_dir.name, label))
        if value is not None:
            budgets[n] = value
    return budgets


def _latest_quality(root: Path, clip_id: str, method_name: str,
                    label: str) -> Path | None:
    folder = _run_dirs(root, clip_id, method_name)
    for run_dir in sorted((p for p in folder.glob("*") if p.is_dir()),
                          key=lambda p: p.name, reverse=True):
        try:
            run = json.loads((run_dir / "run.json").read_text())
            metrics = run_dir / "metrics.json"
        except (OSError, json.JSONDecodeError):
            continue
        if (run.get("status") == "complete" and metrics.is_file()
                and run.get("method") == method_name and run.get("clip_id") == clip_id
                and (run.get("config") or {}).get("label", "") == label):
            return run_dir
    return None


def _ensure_timing(clip, spec, mask: str, method_name: str, label: str,
                   intrinsics: str, root: Path, *, skip_done: bool) -> dict:
    existing = _latest_realtime(root, clip.id, method_name, label)
    if existing is not None and skip_done:
        return existing
    cfg = _config(spec, mask, label, intrinsics)
    path = run_realtime(clip, _method(method_name), cfg, worker_kind="thread",
                        repeats=REPEATS, out_root=root)
    return json.loads((path / "realtime.json").read_text())


def _ensure_quality(clip, spec, mask: str, method_name: str, label: str,
                    intrinsics: str, root: Path, *, skip_done: bool,
                    nominal_ms: dict[str, float] | None) -> Path:
    existing = _latest_quality(root, clip.id, method_name, label)
    if existing is not None and skip_done:
        return existing
    cfg = _config(spec, mask, label, intrinsics, nominal_ms=nominal_ms)
    return run_offline(clip, _method(method_name), cfg, out_root=root)


def _trigger_record(run_dir: Path) -> dict:
    metrics = json.loads((run_dir / "metrics.json").read_text())
    frames = [json.loads(line) for line in (run_dir / "per_frame.jsonl").read_text().splitlines()]
    starts = sum("keyframe_update_started" in f.get("events", []) for f in frames)
    return {"run_id": run_dir.name, "run_dir": str(run_dir),
            "update_count": starts, "coverage_obj_mean": (metrics.get("coverage") or {}).get("mean"),
            "budget_ms_per_100": (metrics.get("budget") or {}).get("ms_per_100_frames")}


def _run_tuning(root: Path, specs: list[ClipSpec], *, skip_done: bool) -> int:
    """Sweep two trigger thresholds on the complete dev split and freeze by rank score."""
    clips, skipped = list(iter_clips(EXPERIMENT, specs=specs, skipped=[])), []
    candidates = []
    for rise in TRIGGER_TUNING_GRID["reproj_rise"]:
        for coverage in TRIGGER_TUNING_GRID["min_coverage"]:
            params = dict(FROZEN_TRIGGER_PARAMETERS)
            params.update(reproj_rise=rise, min_coverage=coverage)
            method = MemoryMethod("keyframes", schedule="triggered",
                                  trigger_parameters=params, depth_source="depthpro", seed=0)
            candidates.append((method.name, params))

    expected, complete, records, errors = set(), set(), [], []
    for method_name, params in candidates:
        for clip, spec in clips:
            intrinsics = "dataset" if clip.K is not None else "estimated"
            for mask in available_mask_sources(clip, spec):
                label = _label(mask, spec, intrinsics)
                key = (clip.id, method_name, label)
                expected.add(key)
                try:
                    existing = _latest_quality(root, clip.id, method_name, label)
                    if existing is not None and skip_done:
                        path = existing
                    else:
                        method = MemoryMethod("keyframes", schedule="triggered",
                                              trigger_parameters=params,
                                              depth_source="depthpro", seed=0)
                        cfg = _config(spec, mask, label, intrinsics)
                        path = run_offline(clip, method, cfg, out_root=root)
                    records.append({"clip": clip.id, "method": method_name, "label": label,
                                    "run_id": path.name, "run_dir": str(path),
                                    "parameters": dict(params)})
                    complete.add(key)
                    print(f"TUNE {clip.id} {method_name} -> {path}", flush=True)
                except Exception as exc:
                    errors.append({"clip": clip.id, "method": method_name, "label": label,
                                   "error": f"{type(exc).__name__}: {exc}",
                                   "traceback": traceback.format_exc()})
                    print(f"ERROR tune {clip.id} {method_name}: {exc}", flush=True)

    summaries = []
    if not errors and expected == complete:
        for method_name, params in candidates:
            metrics_rows = []
            for record in records:
                if record["method"] != method_name:
                    continue
                metrics = json.loads((Path(record["run_dir"]) / "metrics.json").read_text())
                budget = (metrics.get("budget") or {}).get("ms_per_100_frames")
                metrics_rows.append({
                    "slip_p95": (metrics.get("slip") or {}).get("p95"),
                    "coverage": (metrics.get("coverage") or {}).get("mean"),
                    "budget_ms_per_100": budget,
                })
            if len(metrics_rows) != len(clips):
                errors.append({"method": method_name,
                               "error": f"expected {len(clips)} dev rows, found {len(metrics_rows)}"})
                continue
            summaries.append({
                "method": method_name, "parameters": params, "n_clips": len(metrics_rows),
                "median_slip_p95": statistics.median(float(x["slip_p95"]) for x in metrics_rows),
                "median_coverage": statistics.median(float(x["coverage"]) for x in metrics_rows),
                "median_budget_ms_per_100": statistics.median(
                    float(x["budget_ms_per_100"]) for x in metrics_rows),
            })
    selected = None
    if summaries and not errors:
        slip_rank = {r["method"]: i for i, r in enumerate(sorted(
            summaries, key=lambda x: (x["median_slip_p95"], x["method"])), start=1)}
        coverage_rank = {r["method"]: i for i, r in enumerate(sorted(
            summaries, key=lambda x: (-x["median_coverage"], x["method"])), start=1)}
        budget_rank = {r["method"]: i for i, r in enumerate(sorted(
            summaries, key=lambda x: (x["median_budget_ms_per_100"], x["method"])), start=1)}
        for summary in summaries:
            summary["mean_rank"] = statistics.mean((
                slip_rank[summary["method"]], coverage_rank[summary["method"]],
                budget_rank[summary["method"]]))
        selected = min(summaries, key=lambda x: (
            x["mean_rank"], x["median_budget_ms_per_100"], x["method"]))
        selected = dict(selected["parameters"])

    started = time.strftime("%Y%m%d-%H%M%S")
    manifest = {
        "mode": "tune", "experiment": EXPERIMENT, "started": started,
        "candidate_grid": TRIGGER_TUNING_GRID, "runs": records, "errors": errors,
        "n_expected": len(expected), "n_complete": len(complete),
        "summaries": summaries, "selected": selected,
        "selection_rule": ("Equal-weight mean rank across dev medians for object-slip p95 "
                           "(lower), object coverage (higher), and compute budget per 100 "
                           "frames (lower); ties use lower budget. The grid varies reproj_rise "
                           "and min_coverage; other trigger values stay at the spec defaults."),
        "skipped": [{"clip": spec.clip_id, "reason": reason} for spec, reason in skipped],
    }
    out = Path(root) / EXPERIMENT
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / f"manifest_tune_{started}.json"
    write_json(manifest_path, manifest)
    if selected is not None and len(summaries) == len(candidates) and not errors:
        selected_method = next(r["method"] for r in summaries if r["parameters"] == selected)
        selected_runs = [r for r in records if r["method"] == selected_method]
        TRIGGER_TUNING_CACHE.parent.mkdir(parents=True, exist_ok=True)
        write_json(TRIGGER_TUNING_CACHE, {
            "selected": selected, "selection_rule": manifest["selection_rule"],
            "grid": TRIGGER_TUNING_GRID, "candidate_summaries": summaries,
            "dev_runs": selected_runs, "tune_manifest": str(manifest_path),
        })
        print(f"Selected trigger parameters {selected}; evidence {TRIGGER_TUNING_CACHE}", flush=True)
    print(f"Experiment 5 tuning: {len(complete)}/{len(expected)} rows, "
          f"{len(errors)} errors; manifest {manifest_path}", flush=True)
    return int(bool(errors) or bool(expected - complete) or selected is None)


def _run_clip(clip, spec: ClipSpec, root: Path, *, stage: str,
              skip_done: bool, records: list[dict], errors: list[dict]) -> None:
    intrinsics = "dataset" if clip.K is not None else "estimated"
    for mask in available_mask_sources(clip, spec):
        label = _label(mask, spec, intrinsics)
        for method_name in CORE_METHODS:
            key = (clip.id, method_name, label)
            try:
                realtime_doc = None
                if stage in {"timing", "all"}:
                    realtime_doc = _ensure_timing(
                        clip, spec, mask, method_name, label, intrinsics, root,
                        skip_done=skip_done)
                    records.append({"clip": clip.id, "method": method_name, "label": label,
                                    "mode": "realtime", "run_id": realtime_doc.get("run_id"),
                                    "run_dir": str(_run_dirs(root, clip.id, method_name)),
                                    "nominal_ms": realtime_doc.get("nominal_ms", {})})
                if stage in {"quality", "all", "dev"}:
                    if stage != "dev":
                        realtime_doc = _latest_realtime(root, clip.id, method_name, label)
                        if realtime_doc is None:
                            raise RuntimeError("missing three-repeat realtime nominal; run --timing first")
                    nominal = {} if stage == "dev" else dict(realtime_doc.get("nominal_ms") or {})
                    path = _ensure_quality(
                        clip, spec, mask, method_name, label, intrinsics, root,
                        skip_done=skip_done, nominal_ms=nominal)
                    record = {"clip": clip.id, "method": method_name, "label": label,
                              "mode": "offline", "run_id": path.name, "run_dir": str(path)}
                    if method_name == CORE_TRIGGER_METHOD and stage == "dev":
                        record.update(_trigger_record(path))
                    records.append(record)
                    print(f"{stage.upper()} {clip.id} {method_name} -> {path}", flush=True)
                elif stage == "timing":
                    print(f"TIMING {clip.id} {method_name} -> {realtime_doc.get('nominal_ms', {})}",
                          flush=True)
            except Exception as exc:
                errors.append({"clip": clip.id, "method": method_name, "label": label,
                               "error": f"{type(exc).__name__}: {exc}",
                               "traceback": traceback.format_exc()})
                print(f"ERROR {clip.id} {method_name} [{label}]: {exc}", flush=True)



def _run_matched(specs: list[ClipSpec], root: Path, *, skip_done: bool,
                 records: list[dict], errors: list[dict],
                 unrun: list[dict], mismatches: list[dict],
                 skipped: list[tuple[ClipSpec, str]]) -> None:
    """Select each clip's budget-matched fixed N, time dynamic Ns as a batch, then score them."""
    selected = []
    for clip, spec in iter_clips(EXPERIMENT, specs=specs, skipped=skipped):
        intrinsics = "dataset" if clip.K is not None else "estimated"
        for mask in available_mask_sources(clip, spec):
            label = _label(mask, spec, intrinsics)
            trigger_path = _latest_quality(root, clip.id, CORE_TRIGGER_METHOD, label)
            if trigger_path is None:
                continue
            try:
                measured = _measured_budgets(root, clip.id, label)
                candidates = sorted(n for n in measured if isinstance(n, int))
                n = match_budget(trigger_path, candidates=candidates,
                                 measured_budgets=measured)
                method_name = f"memory_keyframes_fixed_{n}"
                selected.append((clip.id, spec, mask, label, intrinsics, n,
                                 method_name, trigger_path.name))
            except Exception as exc:
                errors.append({"clip": clip.id, "method": "matched_budget", "label": label,
                               "error": f"{type(exc).__name__}: {exc}",
                               "traceback": traceback.format_exc()})
                print(f"ERROR selecting matched budget {clip.id}: {exc}", flush=True)

    # Realtime timing is kept contiguous and separate from the offline quality workload.
    selected_lookup = {(item[0], item[2], item[6]): item for item in selected}
    dynamic_items = [
        item for item in selected if item[6] not in CORE_METHODS
        and _latest_realtime(root, item[0], item[6], item[3]) is None
    ]
    dynamic = {item[6] for item in dynamic_items}
    timing_block_reason = None
    if dynamic:
        try:
            _assert_timing_host_idle()
        except (RuntimeError, PermissionError) as exc:
            timing_block_reason = f"{type(exc).__name__}: {exc}"
            for item in dynamic_items:
                unrun.append({"clip": item[0], "method": item[6], "label": item[3],
                              "mode": "matched_timing_and_quality", "matched_n": item[5],
                              "triggered_run_id": item[7], "reason": timing_block_reason})
            print(f"SKIP {len(dynamic_items)} dynamic matched timing conditions: {timing_block_reason}",
                  flush=True)
        if timing_block_reason is None:
            for clip, spec in iter_clips(EXPERIMENT, specs=specs, skipped=skipped):
                intrinsics = "dataset" if clip.K is not None else "estimated"
                for mask in available_mask_sources(clip, spec):
                    label = _label(mask, spec, intrinsics)
                    for method_name in sorted(dynamic):
                        item = selected_lookup.get((clip.id, mask, method_name))
                        if item is None:
                            continue
                        try:
                            doc = _ensure_timing(clip, spec, mask, method_name, label, intrinsics,
                                                 root, skip_done=skip_done)
                            records.append({"clip": clip.id, "method": method_name, "label": label,
                                            "mode": "matched_timing",
                                            "nominal_ms": doc.get("nominal_ms", {})})
                            print(f"MATCHED TIMING {clip.id} N={item[5]}", flush=True)
                        except Exception as exc:
                            errors.append({"clip": clip.id, "method": method_name, "label": label,
                                           "error": f"{type(exc).__name__}: {exc}",
                                           "traceback": traceback.format_exc()})
                            print(f"ERROR matched timing {clip.id} N={item[5]}: {exc}", flush=True)

    if selected:
        for clip, spec in iter_clips(EXPERIMENT, specs=specs, skipped=skipped):
            intrinsics = "dataset" if clip.K is not None else "estimated"
            for mask in available_mask_sources(clip, spec):
                label = _label(mask, spec, intrinsics)
                for item in selected:
                    if (item[0], item[2]) != (clip.id, mask):
                        continue
                    _, _, _, _, _, n, method_name, trigger_id = item
                    try:
                        timing = _latest_realtime(root, clip.id, method_name, label)
                        if timing is None:
                            reason = timing_block_reason or "missing matched fixed-N timing record"
                            if not any(item.get("clip") == clip.id
                                       and item.get("method") == method_name
                                       and item.get("mode") == "matched_timing_and_quality"
                                       for item in unrun):
                                unrun.append({"clip": clip.id, "method": method_name,
                                              "label": label, "mode": "matched_quality",
                                              "matched_n": n, "triggered_run_id": trigger_id,
                                              "reason": reason})
                            records.append({"clip": clip.id, "method": method_name, "label": label,
                                            "mode": "matched_budget", "matched_n": n,
                                            "triggered_run_id": trigger_id, "status": "unrun",
                                            "reason": reason})
                            print(f"SKIP matched quality {clip.id} N={n}: {reason}", flush=True)
                            continue
                        triggered_timing = _latest_realtime(root, clip.id, CORE_TRIGGER_METHOD, label)
                        target_budget = _realtime_budget(triggered_timing)
                        actual_budget = _realtime_budget(timing)
                        if target_budget is None or actual_budget is None:
                            raise RuntimeError("matched condition is missing a finite realtime budget")
                        budget_delta_pct = 100.0 * abs(actual_budget - target_budget) / target_budget
                        status = "complete" if budget_delta_pct <= 10.0 else "budget_mismatch"
                        if status == "budget_mismatch":
                            mismatches.append({
                                "clip": clip.id, "method": method_name, "label": label,
                                "matched_n": n, "trigger_run_id": trigger_id,
                                "triggered_budget_ms_per_100": target_budget,
                                "matched_budget_ms_per_100": actual_budget,
                                "budget_delta_pct": budget_delta_pct,
                            })
                        path = _ensure_quality(
                            clip, spec, mask, method_name, label, intrinsics, root,
                            skip_done=True if method_name in CORE_METHODS else skip_done,
                            nominal_ms=dict(timing.get("nominal_ms") or {}))
                        records.append({"clip": clip.id, "method": method_name, "label": label,
                                        "mode": "matched_budget", "matched_n": n,
                                        "triggered_run_id": trigger_id, "status": status,
                                        "triggered_budget_ms_per_100": target_budget,
                                        "matched_budget_ms_per_100": actual_budget,
                                        "budget_delta_pct": budget_delta_pct,
                                        "run_id": path.name, "run_dir": str(path)})
                        print(f"MATCHED {clip.id} fixed_N={n}, budget delta="
                              f"{budget_delta_pct:.1f}%", flush=True)
                    except Exception as exc:
                        errors.append({"clip": clip.id, "method": "matched_budget", "label": label,
                                       "error": f"{type(exc).__name__}: {exc}",
                                       "traceback": traceback.format_exc()})
                        print(f"ERROR matched quality {clip.id} N={n}: {exc}", flush=True)


def run(args) -> int:
    os.environ[ALLOW_DOWNLOAD_ENV] = "0"
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if args.dev:
        stage, specs = "dev", _expected_specs(dev=True)
    elif args.tune:
        stage, specs = "tune", _expected_specs(dev=True)
    elif args.timing:
        stage, specs = "timing", _expected_specs(dev=False)
    elif args.quality:
        stage, specs = "quality", _expected_specs(dev=False)
    else:
        stage, specs = "all", _expected_specs(dev=False)
    if stage == "tune":
        if args.clips:
            raise ValueError("trigger tuning requires the complete, unfiltered development split")
        return _run_tuning(args.root, specs, skip_done=args.skip_done)
    if stage != "dev":
        _require_tuning_cache()
    if stage in {"timing", "all"}:
        _assert_timing_host_idle()
    if args.clips:
        specs = [s for s in specs if any(term in s.clip_id for term in args.clips)]
    if not specs:
        raise ValueError("no Experiment 5 clips selected")
    expected = _expected_keys(specs)
    skipped: list[tuple[ClipSpec, str]] = []
    records, errors, unrun, mismatches, complete = [], [], [], [], set()
    passes = ([("timing", specs), ("quality", specs)] if stage == "all"
              else [(stage, specs)])
    for pass_stage, pass_specs in passes:
        for clip, spec in iter_clips(EXPERIMENT, specs=pass_specs, skipped=skipped):
            before = len(records)
            _run_clip(clip, spec, args.root, stage=pass_stage,
                      skip_done=args.skip_done, records=records, errors=errors)
            for record in records[before:]:
                if record.get("mode") == ("realtime" if pass_stage == "timing" else "offline"):
                    complete.add((record["clip"], record["method"], record["label"]))
    if stage in {"quality", "all"}:
        _run_matched(specs, args.root, skip_done=args.skip_done, records=records,
                     errors=errors, unrun=unrun, mismatches=mismatches, skipped=skipped)
    started = time.strftime("%Y%m%d-%H%M%S")
    unique_skips = {
        (spec.clip_id, spec.landmark_source, reason): (spec, reason)
        for spec, reason in skipped
    }
    manifest = {
        "mode": stage, "experiment": EXPERIMENT, "started": started,
        "clips_filter": list(args.clips), "methods": list(CORE_METHODS),
        "repeats": REPEATS if stage in {"timing", "all"} else None,
        "trigger_parameters": dict(FROZEN_TRIGGER_PARAMETERS),
        "runs": records, "errors": errors, "unrun": unrun, "mismatches": mismatches,
        "n_expected": len(expected), "n_complete": len(complete),
        "n_missing": len(expected - complete),
        "skipped": [{"clip": spec.clip_id, "landmark_source": spec.landmark_source,
                     "reason": reason} for spec, reason in unique_skips.values()],
    }
    out = Path(args.root) / EXPERIMENT
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / f"manifest_{stage}_{started}.json"
    write_json(manifest_path, manifest)
    print(f"Experiment 5 {stage}: {len(complete)}/{len(expected)} core rows complete, "
          f"{len(errors)} errors, {len(unrun)} unrun, {len(mismatches)} budget mismatches, "
          f"{len(skipped)} skipped; "
          f"manifest {manifest_path}", flush=True)
    return int(bool(errors) or bool(unrun) or bool(mismatches) or bool(expected - complete))


def _require_tuning_cache() -> None:
    try:
        doc = json.loads(TRIGGER_TUNING_CACHE.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("run an unfiltered --tune pass before Experiment 5 evaluation") from exc
    if doc.get("selected") != FROZEN_TRIGGER_PARAMETERS or not doc.get("dev_runs"):
        raise RuntimeError("Exp 5 tuning evidence is incomplete or differs from frozen constants")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dev", action="store_true", help="development quality matrix")
    modes.add_argument("--tune", action="store_true", help="sweep trigger thresholds on all dev clips and freeze")
    modes.add_argument("--timing", action="store_true", help="three-repeat realtime timing on evaluation clips")
    modes.add_argument("--quality", action="store_true", help="offline quality runs using measured timing nominals")
    modes.add_argument("--all", action="store_true", help="timing, quality and matched-budget runs")
    parser.add_argument("--clips", nargs="*", default=[], help="filter clips by id substring")
    parser.add_argument("--root", type=Path, default=RUNS_DIR)
    parser.add_argument("--no-skip-done", dest="skip_done", action="store_false",
                        help="repeat complete conditions rather than resume")
    parser.set_defaults(skip_done=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
