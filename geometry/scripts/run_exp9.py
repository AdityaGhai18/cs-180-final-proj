"""Run Experiment 9: object pose from feed-forward 3D models' pre-pass caches (spec 8.9).

Usage from ``geometry/``::

    python scripts/run_exp9.py --all
    python scripts/run_exp9.py --all --clips kubric/movi_e_2343 --root /tmp/exp9_smoke
    python scripts/report.py --exp exp9

For every ``EVAL_MATRIX["exp9"]`` clip, run-input mask source, model and input mode whose
pre-pass cache (``data/cache/ff3d/<model>/<clip>/<variant>/``) is complete for the clip:

- **quality:** ``run_offline`` with ``FF3DPoseMethod`` (Depth Pro fixed surface, cached poses);
- **timing:** ``run_replay_recorded``: the layer-1 replay clock driven by the cache's recorded
  per-frame model ms (one repeat: the recorded clock is deterministic). It is labelled
  ``"pre-pass timing, no contention"`` for CUT3R and ``"offline reference"`` for VGGT (ruling
  Q51; VGGT runs chunks of 24 frames, so its per-frame ms is not a streaming latency). The
  label is recorded per row in the manifest (``timing_label``); ``replay.json`` keeps the
  pre-pass label ``run_replay_recorded`` writes. Recorded time does not depend on host load, so
  no idle-host gate is needed.

Models and modes: CUT3R ``full``, ``masked``, ``masked_blur``; VGGT ``full`` and ``masked`` only
(Q51: ``masked_blur`` is "not run by design", not an error). Masked variants follow the run's
mask source (``masked@gt``, ``masked@edgetam_cached``; Q49), and ``full`` is shared by both of
``davis/car-roundabout``'s mask sources (one run per mask source; the mask affects validity).

A cache that is missing, partial, failed or from an unrunnable model is not run: its row records
why (``cache_status``). A cache whose pre-pass's latest attempt failed (``error.json``) is run
from the earlier complete cache, and the row and run carry ``prepass_last_attempt_failed``.
Errors are logged per condition and the sweep goes on. Complete runs are reused (skip-done) only
when their label and the cache's provenance both still match.

Exp 3 (``pnp``) and Exp 4 (ICP) comparison rows are not run here: ``report.py --exp exp9`` reads
them from their existing run directories.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

from wrap3d.depth import ALLOW_DOWNLOAD_ENV
from wrap3d.methods import FF3DPoseMethod
from wrap3d.prepass import CACHE_ROOT, LABEL as PREPASS_LABEL, PrepassCache, run_replay_recorded, \
    variant_name
from wrap3d.runner.matrix import EVAL_MATRIX, ClipSpec, available_mask_sources, load_spec
from wrap3d.runner.offline import RunConfig, run_offline
from wrap3d.runner.runlog import RUNS_DIR, git_info, jsonable, write_json

EXPERIMENT = "exp9"
PROTOCOL = "exp9-ff3d-pose-v1"
REPLAY_REPEATS = 1
MODEL_MODES = {"cut3r": ("full", "masked", "masked_blur"), "vggt": ("full", "masked", "masked_blur")}
NOT_RUN_BY_DESIGN = {
    ("vggt", "masked_blur"): "not run by design (ruling Q51): VGGT is the offline reference and "
                             "runs full and masked only",
}
TIMING_LABEL = {"cut3r": PREPASS_LABEL, "vggt": "offline reference"}
OTHER_MODELS = ("mast3r_slam",)      # status rows only (no cache, no runs)
RUNNABLE_NAME = "_runnable.json"


@dataclass(frozen=True)
class Condition:
    model: str
    mode: str

    @property
    def method_name(self) -> str:
        return f"ff3d_{self.model}_{self.mode}"

    @property
    def by_design(self) -> str | None:
        return NOT_RUN_BY_DESIGN.get((self.model, self.mode))

    def variant(self, mask: str) -> str:
        return variant_name(self.mode, mask)

    def label(self, mask: str, spec: ClipSpec, intrinsics: str) -> str:
        return (f"{mask} / {spec.landmark_source} / depthpro / K={intrinsics} / "
                f"ff3d {self.model} {self.variant(mask)} / Experiment 9 / {PROTOCOL}")

    def method(self, mask: str, cache_root: Path) -> FF3DPoseMethod:
        return FF3DPoseMethod(self.model, self.mode, mask_source=mask, cache_root=cache_root)


def conditions(models: list[str] | None = None) -> list[Condition]:
    """Every model x mode, including the not-run-by-design ones (they get a status row)."""
    return [Condition(m, mode) for m in (models or list(MODEL_MODES)) for mode in MODEL_MODES[m]]


def intrinsics_mode(spec: ClipSpec) -> str:
    """As Exps 3 and 4, so the comparison rows share the K mode."""
    return "dataset" if spec.loader in {"synthetic", "kubric", "ycbv"} else "estimated"


def model_status(model: str, cache_root: Path = CACHE_ROOT) -> dict:
    """The model-level status file: ``_runnable.json`` (CUT3R, VGGT) or ``meta.json``
    (MASt3R-SLAM: ``status: "not attempted"`` when its install was not approved)."""
    folder = Path(cache_root) / "ff3d" / model
    for name in (RUNNABLE_NAME, "meta.json"):
        path = folder / name
        if path.is_file():
            try:
                doc = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                return {"model": model, "status_file": str(path), "runnable": None,
                        "status": f"unreadable status file: {exc}"}
            runnable = doc.get("runnable")
            status = doc.get("status") or ("runnable" if runnable else
                                           "not runnable" if runnable is False else "unknown")
            return {"model": model, "status_file": str(path), "runnable": runnable,
                    "status": status, "error": doc.get("error"), "reason": doc.get("reason"),
                    "device": doc.get("device"),
                    "label": doc.get("label"), "checked": (doc.get("checked") or doc.get("finished")
                                                            or doc.get("recorded"))}
    return {"model": model, "status_file": None, "runnable": None,
            "status": "no status file", "error": None, "reason": None}


def cache_status(cache: PrepassCache, n_frames: int, model_info: dict) -> str:
    """``"complete"`` or why the condition cannot run."""
    if model_info.get("runnable") is False:
        return f"model not runnable: {model_info.get('error') or model_info.get('status')}"
    if not cache.dir.is_dir():
        return "cache missing"
    if cache.meta.get("error"):
        return f"cache failed ({cache.meta.get('error_stage')}): {cache.meta['error']}"
    if cache.frame_count_mismatch(n_frames):
        return f"cache frame count mismatch: cache {cache.n_expected}, clip {n_frames}"
    if not cache.complete_for(n_frames):
        miss = cache.missing(n_frames)
        return ("cache incomplete: no frame count" if miss is None
                else f"cache incomplete: {n_frames - len(miss)}/{n_frames} frames")
    if not cache.recorded_ms():
        return "cache has no recorded timing"
    return "complete"


def _provenance(cache: PrepassCache, n_frames: int) -> dict:
    """The cache provenance as it appears in run.json / replay.json (JSON round trip)."""
    return json.loads(json.dumps(jsonable(cache.provenance(n_frames), "prepass")))


def _run_folder(root: Path, clip_id: str, method_name: str) -> Path:
    return Path(root) / EXPERIMENT / clip_id.replace("/", "__") / method_name


def _latest(root: Path, clip_id: str, method_name: str, label: str, prov: dict,
            filename: str) -> Path | None:
    """Newest run of this label whose recorded cache provenance equals the current cache's."""
    folder = _run_folder(root, clip_id, method_name)
    for run_dir in sorted((p for p in folder.glob("*") if p.is_dir()),
                          key=lambda p: p.name, reverse=True):
        try:
            doc = json.loads((run_dir / filename).read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if (doc.get("config") or {}).get("label") != label or doc.get("prepass") != prov:
            continue
        if filename == "run.json" and (doc.get("status") != "complete"
                                       or not (run_dir / "metrics.json").is_file()):
            continue
        if filename == "replay.json" and doc.get("repeats") != REPLAY_REPEATS:
            continue
        return run_dir
    return None


def _config(spec: ClipSpec, mask: str, label: str, intrinsics: str) -> RunConfig:
    return RunConfig(experiment=EXPERIMENT, mask_source=mask, landmark_source=spec.landmark_source,
                     seed=0, write_videos=False, label=label, intrinsics_mode=intrinsics,
                     depth_source="depthpro")


def _matrix_specs(clips: list[str]) -> list[ClipSpec]:
    specs = list(EVAL_MATRIX[EXPERIMENT])
    if clips:
        specs = [s for s in specs if any(part in s.clip_id for part in clips)]
    return specs


def _save_manifest(path: Path, manifest: dict) -> None:
    runs = manifest["runs"]
    manifest["n_complete_quality"] = sum(r.get("quality_status") == "complete" for r in runs)
    manifest["n_complete_timing"] = sum(r.get("timing_status") == "complete" for r in runs)
    manifest["n_not_run"] = sum(r.get("cache_status") != "complete" for r in runs)
    manifest["n_prepass_last_attempt_failed"] = sum(bool(r.get("prepass_last_attempt_failed"))
                                                    for r in runs)
    manifest["n_errors"] = len(manifest["errors"])
    write_json(path, manifest)


def _record_error(manifest: dict, phase: str, row: dict, exc: Exception) -> None:
    manifest["errors"].append({"phase": phase, "clip": row["clip"], "mask": row["mask"],
                               "method": row["method"], "label": row["label"],
                               "error": f"{type(exc).__name__}: {exc}",
                               "traceback": traceback.format_exc()})
    row[f"{phase}_status"] = "error"
    row[f"{phase}_error"] = f"{type(exc).__name__}: {exc}"
    print(f"ERROR {phase} {row['clip']} {row['mask']} {row['method']}: {exc}", flush=True)


def _iter_loaded(specs: list[ClipSpec], manifest: dict):
    for spec in specs:
        if spec.skip_reason:
            continue
        try:
            clip, problems = load_spec(spec)
        except (FileNotFoundError, ValueError) as exc:
            manifest["skipped"].append({"clip": spec.clip_id,
                                        "reason": f"{type(exc).__name__}: {exc}"})
            continue
        for issue in problems:
            manifest["skipped"].append({"clip": spec.clip_id, "reason": issue})
        masks = available_mask_sources(clip, spec)
        for mask in set(spec.mask_sources) - set(masks):
            manifest["skipped"].append({"clip": spec.clip_id, "mask": mask,
                                        "reason": "requested mask source unavailable"})
        if masks:
            yield clip, spec, masks


def run(args) -> int:
    os.environ[ALLOW_DOWNLOAD_ENV] = "0"
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    root, cache_root = Path(args.root), Path(args.cache_root)
    specs = _matrix_specs(args.clips)
    started = time.strftime("%Y%m%d-%H%M%S")
    (root / EXPERIMENT).mkdir(parents=True, exist_ok=True)
    manifest_path = root / EXPERIMENT / f"manifest_{started}.json"
    statuses = {m: model_status(m, cache_root) for m in [*MODEL_MODES, *OTHER_MODELS]}
    manifest = {
        "experiment": EXPERIMENT, "protocol": PROTOCOL, "mode": args.mode, "started": started,
        "clips_filter": list(args.clips), "models_filter": list(args.models or []),
        "cache_root": str(cache_root), "replay_repeats": REPLAY_REPEATS, **git_info(),
        "timing_labels": TIMING_LABEL, "not_run_by_design": {
            f"{m}/{mode}": why for (m, mode), why in NOT_RUN_BY_DESIGN.items()},
        "model_status": statuses, "runs": [], "errors": [], "skipped": [],
        "recording_skips": [{"clip": s.clip_id, "reason": s.skip_reason}
                            for s in specs if s.skip_reason],
    }
    _save_manifest(manifest_path, manifest)
    for model, info in statuses.items():
        detail = info.get("error") or info.get("reason")
        print(f"model {model}: {info['status']}" + (f" ({detail})" if detail else ""), flush=True)

    for clip, spec, masks in _iter_loaded(specs, manifest):
        intrinsics = intrinsics_mode(spec)
        for mask in masks:
            for cond in conditions(args.models):
                label = cond.label(mask, spec, intrinsics)
                row = {"clip": clip.id, "mask": mask, "model": cond.model, "mode": cond.mode,
                       "method": cond.method_name, "variant": cond.variant(mask), "label": label,
                       "timing_label": TIMING_LABEL[cond.model],
                       "quality_status": "not run", "timing_status": "not run"}
                manifest["runs"].append(row)
                if cond.by_design:
                    row["cache_status"] = cond.by_design
                    continue
                cache = PrepassCache(f"ff3d/{cond.model}", clip.id, row["variant"],
                                     root=cache_root)
                row["cache_dir"] = str(cache.dir)
                row["cache_status"] = cache_status(cache, clip.n_frames, statuses[cond.model])
                row["prepass_last_attempt_failed"] = cache.last_attempt_error is not None
                if cache.last_attempt_error is not None:
                    row["prepass_last_attempt_error"] = cache.last_attempt_error.get("error")
                    note = (" (running the earlier complete cache)"
                            if row["cache_status"] == "complete" else "")
                    print(f"WARNING prepass_last_attempt_failed {clip.id} {row['variant']} "
                          f"{cond.model}: {row['prepass_last_attempt_error']}{note}", flush=True)
                if row["cache_status"] != "complete":
                    print(f"SKIP {clip.id} {mask} {cond.method_name}: {row['cache_status']}",
                          flush=True)
                    _save_manifest(manifest_path, manifest)
                    continue
                prov = _provenance(cache, clip.n_frames)
                cfg = _config(spec, mask, label, intrinsics)
                if args.mode in ("quality", "all"):
                    try:
                        path = (_latest(root, clip.id, cond.method_name, label, prov, "run.json")
                                if args.skip_done else None)
                        reused = path is not None
                        if path is None:
                            path = run_offline(clip, cond.method(mask, cache_root), cfg,
                                               out_root=root)
                        row.update(quality_status="complete", quality_run_id=path.name,
                                   quality_run_dir=str(path), quality_reused=reused)
                        print(f"QUALITY {clip.id} {mask} {cond.method_name}"
                              f"{' (reused)' if reused else ''} -> {path}", flush=True)
                    except Exception as exc:  # noqa: BLE001 - per-condition error, sweep goes on
                        _record_error(manifest, "quality", row, exc)
                if args.mode in ("timing", "all"):
                    try:
                        path = (_latest(root, clip.id, cond.method_name, label, prov,
                                        "replay.json") if args.skip_done else None)
                        reused = path is not None
                        if path is None:
                            path = run_replay_recorded(clip, cond.method(mask, cache_root), cfg,
                                                       cache, out_root=root,
                                                       repeats=REPLAY_REPEATS)
                        doc = json.loads((path / "replay.json").read_text())
                        row.update(timing_status="complete", timing_run_id=path.name,
                                   timing_run_dir=str(path), timing_reused=reused,
                                   replay_fps=doc.get("fps"),
                                   replay_latency_p50_ms=doc.get("latency_p50_ms"))
                        print(f"TIMING {clip.id} {mask} {cond.method_name} "
                              f"[{TIMING_LABEL[cond.model]}]{' (reused)' if reused else ''} "
                              f"-> {path}", flush=True)
                    except Exception as exc:  # noqa: BLE001 - per-condition error, sweep goes on
                        _record_error(manifest, "timing", row, exc)
                _save_manifest(manifest_path, manifest)
    manifest["finished"] = time.strftime("%Y%m%d-%H%M%S")
    _save_manifest(manifest_path, manifest)
    print(f"Done: {manifest['n_complete_quality']} quality, {manifest['n_complete_timing']} "
          f"timing, {manifest['n_not_run']} not run (cache status), "
          f"{manifest['n_prepass_last_attempt_failed']} prepass_last_attempt_failed, "
          f"{manifest['n_errors']} errors; manifest {manifest_path}", flush=True)
    return int(bool(manifest["errors"]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--all", action="store_true", help="quality runs, then recorded-time replay")
    modes.add_argument("--quality", action="store_true", help="offline quality runs only")
    modes.add_argument("--timing", action="store_true", help="recorded-time replay only")
    parser.add_argument("--clips", nargs="*", default=[], help="filter clip ids by substring")
    parser.add_argument("--models", nargs="*", choices=list(MODEL_MODES), default=None)
    parser.add_argument("--root", type=Path, default=RUNS_DIR, help="runs directory")
    parser.add_argument("--cache-root", type=Path, default=CACHE_ROOT,
                        help="pre-pass cache root (holds ff3d/<model>/...)")
    parser.add_argument("--no-skip-done", dest="skip_done", action="store_false",
                        help="rerun complete conditions rather than reuse them")
    parser.set_defaults(skip_done=True)
    args = parser.parse_args(argv)
    args.mode = "all" if args.all else ("quality" if args.quality else "timing")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
