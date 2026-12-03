"""Run Experiment 6's bundle-adjustment sweep.

Usage from ``geometry/``::

    python scripts/run_exp6.py --timing
    python scripts/run_exp6.py --quality
    python scripts/run_exp6.py --all

Weights and datasets must already be local. Timing runs are three-repeat thread-worker
measurements and are gated on an idle host. The Q17 timing subset is measured; remaining
quality conditions borrow the matching nominal and are recorded as derived.

Ruling Q27: timing runs keep the wall-clock solver cap. Deferred quality runs replace it
with a deterministic evaluation budget calibrated from the same timing source run: the
median ``nfev`` of its bundle solves that stopped by ``time_cap``, or SciPy's spec
default ``max_nfev`` when no solve hit the cap (the cap was not binding). Without a
timing run the row uses the spec default and is labelled ``unavailable``.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import psutil

from wrap3d.depth import ALLOW_DOWNLOAD_ENV
from wrap3d.methods import BATracker, offline_full_ba
from wrap3d.methods.ba_tracker import SPEC_DEFAULT_NFEV
from wrap3d.runner.matrix import EVAL_MATRIX, ClipSpec, available_mask_sources, load_spec
from wrap3d.runner.offline import RunConfig, run_offline
from wrap3d.runner.realtime import run_realtime
from wrap3d.runner.runlog import RUNS_DIR, write_json

EXPERIMENT = "exp6"
PROTOCOL = "q17-seven-timing-conditions-v2"
REPEATS = 3
WINDOWS = (3, 5)
FREQUENCIES = (1, 2)
TIME_CAPS = (20, 50, 200)
DEPTH_PRIORS = (0.0, 0.1, 1.0)


@dataclass(frozen=True)
class Condition:
    condition: str
    W: int
    every: int
    cap_ms: int
    w_d: float

    @property
    def method_name(self) -> str:
        return (f"ba_{self.condition}_W{self.W}_e{self.every}_c{self.cap_ms}"
                f"_wd{self.w_d}")

    def method(self, nfev_budget: int | str | None = None,
               budget_provenance: dict | None = None) -> BATracker:
        """Wall-clock cap by default (timing); ``nfev_budget`` for deferred quality."""
        return BATracker(self.condition, W=self.W, every=self.every,
                         time_cap_ms=self.cap_ms, w_d=self.w_d,
                         nfev_budget=nfev_budget, budget_provenance=budget_provenance,
                         depth_source="depthpro", seed=0)


def nfev_calibration(realtime_doc: dict) -> dict:
    """Q27 deterministic budget from a realtime (thread-worker) ``realtime.json``.

    The budget is the median (``median_low``, an observed count) ``nfev`` over every
    repeat's bundle solves that stopped by ``time_cap``; ``"spec_default"`` when none
    did. Raises if bundle jobs exist but none logged its solver result.
    """
    solves, unrecorded = [], 0
    for repeat in realtime_doc.get("per_repeat") or []:
        for job in repeat.get("per_job") or []:
            if job.get("kind") != "bundle" or job.get("error"):
                continue
            result = job.get("result")
            if not isinstance(result, dict) or "nfev" not in result:
                unrecorded += 1
                continue
            solves.append(result)
    if unrecorded and not solves:
        raise ValueError(f"{unrecorded} bundle jobs have no logged nfev/stopped_by; "
                         "rerun timing with the current runner")
    capped = [int(row["nfev"]) for row in solves if row.get("stopped_by") == "time_cap"]
    return {"nfev_budget": int(statistics.median_low(capped)) if capped else SPEC_DEFAULT_NFEV,
            "n_bundle_solves": len(solves), "n_time_capped": len(capped),
            "n_unrecorded": unrecorded}


def quality_conditions() -> list[Condition]:
    """The one baseline, 12 pose-window and 36 joint conditions from Q17."""
    rows = [Condition("none", 5, 1, 50, 0.0)]
    rows.extend(Condition("pose_window", W, every, cap, 0.0)
                for W in WINDOWS for every in FREQUENCIES for cap in TIME_CAPS)
    rows.extend(Condition("joint", W, every, cap, w_d)
                for W in WINDOWS for every in FREQUENCIES
                for cap in TIME_CAPS for w_d in DEPTH_PRIORS)
    return rows


def timing_conditions() -> list[Condition]:
    """The seven realtime rows required by Q17."""
    return ([Condition("none", 5, 1, 50, 0.0)]
            + [Condition("pose_window", 5, 1, cap, 0.0) for cap in TIME_CAPS]
            + [Condition("joint", 5, 1, cap, 0.0) for cap in TIME_CAPS])


def timing_source(condition: Condition) -> Condition:
    """Return the measured realtime condition used to set this row's nominal."""
    if condition.condition == "none":
        return timing_conditions()[0]
    if condition.condition == "pose_window":
        return Condition("pose_window", 5, 1, condition.cap_ms, 0.0)
    if condition.condition == "joint":
        return Condition("joint", 5, 1, condition.cap_ms, 0.0)
    raise ValueError(f"unknown condition {condition.condition!r}")


def _label(mask: str, spec: ClipSpec, intrinsics: str) -> str:
    return (f"{mask} / {spec.landmark_source} / depthpro / K={intrinsics} / "
            f"Experiment 6 / {PROTOCOL}")


def _config(spec: ClipSpec, mask: str, label: str, intrinsics: str,
            nominal_ms: dict[str, float] | None = None) -> RunConfig:
    return RunConfig(
        experiment=EXPERIMENT, mask_source=mask, landmark_source=spec.landmark_source,
        seed=0, write_videos=False, label=label, intrinsics_mode=intrinsics,
        depth_source="depthpro", nominal_ms=dict(nominal_ms or {}),
    )


def _intrinsics(spec: ClipSpec, clip) -> str:
    del clip
    return "dataset" if spec.loader in {"synthetic", "kubric", "ycbv"} else "estimated"


def _run_dirs(root: Path, clip_id: str, method_name: str) -> Path:
    return Path(root) / EXPERIMENT / clip_id.replace("/", "__") / method_name


def _latest_realtime_record(root: Path, clip_id: str, condition: Condition,
                            label: str) -> tuple[dict, Path] | None:
    folder = _run_dirs(root, clip_id, condition.method_name)
    for run_dir in sorted((p for p in folder.glob("*") if p.is_dir()),
                          key=lambda p: p.name, reverse=True):
        try:
            doc = json.loads((run_dir / "realtime.json").read_text())
        except (OSError, json.JSONDecodeError):
            continue
        cfg = doc.get("config") or {}
        if (doc.get("method") == condition.method_name and doc.get("clip_id") == clip_id
                and doc.get("repeats") == REPEATS and doc.get("worker_kind") == "thread"
                and cfg.get("label") == label and cfg.get("depth_source") == "depthpro"):
            return doc, run_dir
    return None


def _latest_realtime(root: Path, clip_id: str, condition: Condition,
                     label: str) -> dict | None:
    record = _latest_realtime_record(root, clip_id, condition, label)
    return record[0] if record is not None else None


def _latest_quality(root: Path, clip_id: str, condition: Condition,
                    label: str, nfev_budget: int | str | None = None, *,
                    nominal_ms: dict | None = None,
                    nfev_source_run_id: str | None = None) -> Path | None:
    """Newest complete quality run made with exactly this label, budget, nominal and source.

    Reuse requires the same nfev budget, the same nominal job durations (which set the
    DeferredWorker release delays) and the same calibrating timing run, so a resumed row
    can never claim provenance it did not run with.
    """
    folder = _run_dirs(root, clip_id, condition.method_name)
    for run_dir in sorted((p for p in folder.glob("*") if p.is_dir()),
                          key=lambda p: p.name, reverse=True):
        try:
            run = json.loads((run_dir / "run.json").read_text())
            metrics = run_dir / "metrics.json"
        except (OSError, json.JSONDecodeError):
            continue
        if (run.get("status") == "complete" and metrics.is_file()
                and run.get("method") == condition.method_name
                and run.get("clip_id") == clip_id
                and (run.get("config") or {}).get("label") == label
                and (run.get("method_params") or {}).get("nfev_budget") == nfev_budget
                and ((run.get("config") or {}).get("nominal_ms") or {}) == (nominal_ms or {})
                and ((run.get("method_params") or {}).get("nfev_source_run_id")
                     == nfev_source_run_id)):
            return run_dir
    return None


def _assert_timing_host_idle() -> None:
    """R19/Q16 gate, checked once immediately before the serialized timing batch."""
    load1 = os.getloadavg()[0]
    if load1 >= 4.0:
        raise RuntimeError(f"R19 timing gate: 1-minute host load is {load1:.2f} (must be < 4)")
    active = []
    markers = ("pytest", "run_exp", "benchmark", "torchrun")
    for process in psutil.process_iter(["pid", "cmdline"]):
        try:
            if process.info["pid"] == os.getpid():
                continue
            command = " ".join(process.info.get("cmdline") or []).lower()
            if any(marker in command for marker in markers):
                active.append(f"pid={process.info['pid']} {command[:140]}")
        except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
    if active:
        raise RuntimeError("R19 timing gate: another benchmark/test process is active: "
                           + "; ".join(active[:5]))


def _matrix_specs(clips: list[str]) -> list[ClipSpec]:
    specs = list(EVAL_MATRIX[EXPERIMENT])
    if clips:
        specs = [spec for spec in specs if any(part in spec.clip_id for part in clips)]
    return specs


def _manifest_path(root: Path, started: str) -> Path:
    return Path(root) / EXPERIMENT / f"manifest_{started}.json"


def _save_manifest(path: Path, manifest: dict) -> None:
    manifest["n_complete_timing"] = sum(r.get("timing_status") == "complete"
                                        for r in manifest["runs"])
    manifest["n_complete_quality"] = sum(r.get("quality_status") == "complete"
                                         for r in manifest["runs"])
    manifest["n_errors"] = len(manifest["errors"])
    write_json(path, manifest)


def _new_manifest(root: Path, specs: list[ClipSpec], mode: str) -> tuple[Path, dict]:
    started = time.strftime("%Y%m%d-%H%M%S")
    out = Path(root) / EXPERIMENT
    out.mkdir(parents=True, exist_ok=True)
    path = _manifest_path(root, started)
    records = []
    for spec in specs:
        if spec.skip_reason:
            continue
        intrinsics = "dataset" if spec.loader in {"synthetic", "kubric", "ycbv"} else "estimated"
        for mask in spec.mask_sources:
            label = _label(mask, spec, intrinsics)
            for condition in quality_conditions():
                records.append({"clip": spec.clip_id, "mask": mask, "method": condition.method_name,
                                "label": label, "condition": condition.__dict__,
                                "timing_source": timing_source(condition).method_name,
                                "timing_status": "not started", "quality_status": "not started"})
    manifest = {
        "mode": mode, "experiment": EXPERIMENT, "protocol": PROTOCOL,
        "started": started, "clips_filter": [], "quality_conditions": len(quality_conditions()),
        "timing_conditions": len(timing_conditions()), "runs": records,
        "errors": [], "skipped": [],
        "recording_skips": [{"clip": s.clip_id, "reason": s.skip_reason}
                             for s in specs if s.skip_reason],
        "timing_gate": "R19 idle host; three-repeat thread worker; serialized per clip",
    }
    _save_manifest(path, manifest)
    return path, manifest


def _records_for(manifest: dict, clip_id: str, mask: str) -> list[dict]:
    return [row for row in manifest["runs"] if row["clip"] == clip_id and row["mask"] == mask]


def _iter_loaded(specs: list[ClipSpec], manifest: dict):
    for spec in specs:
        if spec.skip_reason:
            continue
        try:
            clip, problems = load_spec(spec)
            for issue in problems:
                manifest["skipped"].append({"clip": spec.clip_id, "reason": issue})
            masks = available_mask_sources(clip, spec)
            missing_masks = set(spec.mask_sources) - set(masks)
            for mask in missing_masks:
                manifest["skipped"].append({"clip": spec.clip_id, "mask": mask,
                                            "reason": "requested mask source unavailable"})
            if not masks:
                manifest["skipped"].append({"clip": spec.clip_id,
                                            "reason": "no requested input mask is available"})
                continue
            yield clip, spec, masks
        except (FileNotFoundError, ValueError) as exc:
            manifest["skipped"].append({"clip": spec.clip_id,
                                        "reason": f"{type(exc).__name__}: {exc}"})


def _record_error(manifest: dict, phase: str, clip: str, method: str,
                  label: str, exc: Exception) -> dict:
    row = {"phase": phase, "clip": clip, "method": method, "label": label,
           "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
    manifest["errors"].append(row)
    print(f"ERROR {phase} {clip} {method}: {exc}", flush=True)
    return row


def _record_calibration(row: dict, condition: Condition, doc: dict) -> None:
    """Store a BA timing run's Q27 calibration on its manifest row."""
    if condition.condition == "none":
        return
    try:
        row["nfev_calibration"] = nfev_calibration(doc)
    except ValueError as exc:
        row["nfev_calibration"] = {"error": str(exc)}


def _quality_budget(root: Path, clip_id: str, condition: Condition,
                    label: str) -> tuple[int | str | None, dict]:
    """``(nfev_budget, provenance)`` for a deferred quality row (Q27); none needs none."""
    if condition.condition == "none":
        return None, {}
    source = timing_source(condition)
    record = _latest_realtime_record(root, clip_id, source, label)
    if record is None:
        return SPEC_DEFAULT_NFEV, {"nfev_kind": "unavailable", "nfev_source_run_id": None,
                                   "nfev_source": source.method_name}
    doc, run_path = record
    calibration = nfev_calibration(doc)
    return calibration["nfev_budget"], {
        "nfev_kind": "measured" if source == condition else "derived",
        "nfev_source_run_id": run_path.name, "nfev_source": source.method_name,
        "nfev_time_capped": calibration["n_time_capped"],
        "nfev_bundle_solves": calibration["n_bundle_solves"]}


def _run_timing(root: Path, specs: list[ClipSpec], manifest: dict,
                manifest_path: Path, *, skip_done: bool) -> None:
    timing_by_name = {condition.method_name: condition for condition in timing_conditions()}
    pending_rows = []
    for row in manifest["runs"]:
        condition = timing_by_name.get(row["method"])
        if condition is None:
            continue
        if skip_done:
            found = _latest_realtime_record(root, row["clip"], condition, row["label"])
            if found is not None:
                doc, run_path = found
                row.update(timing_status="complete", timing_run_id=run_path.name,
                           timing_run_dir=str(run_path), nominal_ms=doc.get("nominal_ms", {}),
                           realtime_latency_p95_ms=doc.get("latency_p95_ms"),
                           realtime_fps=doc.get("fps"))
                _record_calibration(row, condition, doc)
                continue
        pending_rows.append(row)
    if not pending_rows:
        manifest["timing_gate_passed"] = True
        manifest["timing_gate_note"] = "all required timing artifacts reused"
        _save_manifest(manifest_path, manifest)
        return
    # One fresh check gates the entire serialized timing batch. Once it starts, the
    # benchmark itself raises host load; rechecking between clips would reject its own run.
    try:
        _assert_timing_host_idle()
    except (RuntimeError, PermissionError) as exc:
        reason = (f"not run: cannot verify R19 idle host: {exc}"
                  if isinstance(exc, PermissionError) else f"not run: {exc}")
        for row in pending_rows:
            row.update(timing_status="not run", timing_error=reason)
        manifest.setdefault("timing_skips", []).append({"reason": reason,
                                                          "n_conditions": len(pending_rows)})
        manifest["timing_gate_passed"] = False
        manifest["timing_gate_note"] = reason
        print(f"SKIP TIMING: {reason}", flush=True)
        _save_manifest(manifest_path, manifest)
        return
    manifest["timing_gate_passed"] = True
    manifest["timing_gate_note"] = "fresh R19 idle-host check passed"
    _save_manifest(manifest_path, manifest)

    for clip, spec, masks in _iter_loaded(specs, manifest):
        intrinsics = _intrinsics(spec, clip)
        for mask in masks:
            label = _label(mask, spec, intrinsics)
            rows = _records_for(manifest, clip.id, mask)
            conditions_to_run = [condition for condition in timing_conditions()
                                 if next(r for r in rows
                                         if r["method"] == condition.method_name)
                                 .get("timing_status") != "complete"]
            if not conditions_to_run:
                continue
            for condition in conditions_to_run:
                row = next(r for r in rows if r["method"] == condition.method_name)
                try:
                    cfg = _config(spec, mask, label, intrinsics)
                    run_path = run_realtime(clip, condition.method(), cfg, worker_kind="thread",
                                            repeats=REPEATS, out_root=root)
                    existing = json.loads((run_path / "realtime.json").read_text())
                    row.update(timing_status="complete", timing_run_id=run_path.name,
                               timing_run_dir=str(run_path),
                               nominal_ms=existing.get("nominal_ms", {}),
                               realtime_latency_p95_ms=existing.get("latency_p95_ms"),
                               realtime_fps=existing.get("fps"))
                    _record_calibration(row, condition, existing)
                    print(f"TIMING {clip.id} {condition.method_name} -> {run_path}", flush=True)
                except Exception as exc:
                    row.update(timing_status="error", timing_error=f"{type(exc).__name__}: {exc}")
                    _record_error(manifest, "timing", clip.id, condition.method_name, label, exc)
                _save_manifest(manifest_path, manifest)


def _ensure_offline_reference(root: Path, source_run: Path) -> Path:
    for run_path in sorted(source_run.parents[1].glob("ba_offline_reference/*"), reverse=True):
        try:
            run = json.loads((run_path / "run.json").read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if run.get("source_run_id") == source_run.name and run.get("status") == "complete":
            return run_path
    return offline_full_ba(source_run)


def _run_quality(root: Path, specs: list[ClipSpec], manifest: dict,
                 manifest_path: Path, *, skip_done: bool) -> None:
    for clip, spec, masks in _iter_loaded(specs, manifest):
        intrinsics = _intrinsics(spec, clip)
        for mask in masks:
            label = _label(mask, spec, intrinsics)
            rows = _records_for(manifest, clip.id, mask)
            for condition in quality_conditions():
                row = next(r for r in rows if r["method"] == condition.method_name)
                try:
                    nfev_budget, budget_provenance = _quality_budget(root, clip.id, condition,
                                                                     label)
                except ValueError as exc:
                    row.update(quality_status="error",
                               quality_error=f"{type(exc).__name__}: {exc}")
                    _record_error(manifest, "quality", clip.id, condition.method_name, label, exc)
                    _save_manifest(manifest_path, manifest)
                    continue
                source = timing_source(condition)
                timing = _latest_realtime(root, clip.id, source, label)
                if timing is None:
                    nominal_kind = "unavailable"
                    nominal_ms = {}
                else:
                    nominal_kind = "measured" if source == condition else "derived"
                    nominal_ms = dict(timing.get("nominal_ms") or {})
                if skip_done:
                    path = _latest_quality(
                        root, clip.id, condition, label, nfev_budget, nominal_ms=nominal_ms,
                        nfev_source_run_id=budget_provenance.get("nfev_source_run_id"))
                else:
                    path = None
                try:
                    if path is None:
                        cfg = _config(spec, mask, label, intrinsics, nominal_ms)
                        method = condition.method(nfev_budget, budget_provenance)
                        path = run_offline(clip, method, cfg, out_root=root)
                    row.update(quality_status="complete", quality_run_id=path.name,
                               quality_run_dir=str(path), nominal_kind=nominal_kind,
                               nominal_source=source.method_name, nominal_ms=nominal_ms,
                               nfev_budget=nfev_budget,
                               nfev_kind=budget_provenance.get("nfev_kind"),
                               nfev_source_run_id=budget_provenance.get("nfev_source_run_id"))
                    print(f"QUALITY {clip.id} {condition.method_name} [{nominal_kind}; "
                          f"nfev {nfev_budget}] -> {path}", flush=True)
                    if condition.condition == "none":
                        try:
                            reference = _ensure_offline_reference(root, path)
                            manifest.setdefault("offline_references", []).append({
                                "clip": clip.id, "mask": mask, "source_run_id": path.name,
                                "run_id": reference.name, "run_dir": str(reference),
                                "label": "offline reference, not live"})
                        except Exception as exc:
                            _record_error(manifest, "offline_reference", clip.id,
                                          "ba_offline_reference", label, exc)
                except Exception as exc:
                    row.update(quality_status="error", quality_error=f"{type(exc).__name__}: {exc}")
                    _record_error(manifest, "quality", clip.id, condition.method_name, label, exc)
                _save_manifest(manifest_path, manifest)


def run(args) -> int:
    os.environ[ALLOW_DOWNLOAD_ENV] = "0"
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    specs = _matrix_specs(args.clips)
    manifest_path, manifest = _new_manifest(args.root, specs, args.mode)
    manifest["clips_filter"] = list(args.clips)
    _save_manifest(manifest_path, manifest)
    if args.mode in {"timing", "all"}:
        _run_timing(args.root, specs, manifest, manifest_path, skip_done=args.skip_done)
    if args.mode == "all" and manifest.get("timing_gate_passed") is False:
        print("Quality sweep not started because the R19 timing gate did not pass.", flush=True)
        return 2
    if args.mode in {"quality", "all"}:
        _run_quality(args.root, specs, manifest, manifest_path, skip_done=args.skip_done)
    _save_manifest(manifest_path, manifest)
    print(f"Done: {manifest['n_complete_quality']} quality, "
          f"{manifest['n_complete_timing']} timing, {len(manifest['errors'])} errors; "
          f"manifest {manifest_path}", flush=True)
    return int(bool(manifest["errors"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--timing", action="store_true", help="Q17 three-repeat realtime subset")
    modes.add_argument("--quality", action="store_true", help="full 49-condition DeferredWorker quality sweep")
    modes.add_argument("--all", action="store_true", help="timing subset followed by full quality sweep")
    parser.add_argument("--clips", nargs="*", default=[], help="filter clip ids by substring")
    parser.add_argument("--root", type=Path, default=RUNS_DIR)
    parser.add_argument("--no-skip-done", dest="skip_done", action="store_false",
                        help="repeat complete conditions rather than resume")
    parser.set_defaults(skip_done=True)
    args = parser.parse_args()
    args.mode = "all" if args.all else ("timing" if args.timing else "quality")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
