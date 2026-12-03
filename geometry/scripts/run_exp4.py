"""Experiment 4's scoped, offline ICP comparison matrix.

Examples:
    python scripts/run_exp4.py --dev
    python scripts/run_exp4.py --all
    python scripts/run_exp4.py --replay --all

The pose baseline is reused from matching Experiment 3 runs. DA-V2 weights and
datasets must already be local; this script forcibly disables all downloads.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import statistics
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wrap3d.depth import ALLOW_DOWNLOAD_ENV
from wrap3d.methods import IcpMethod
from wrap3d.methods.icp import (ESTIMATORS, ICP_GRAD_THRESH, NORMAL_RADIUS_VOXELS,
                                icp_name)
from wrap3d.runner.matrix import (EVAL_MATRIX, ClipSpec, available_mask_sources,
                                  iter_clips)
from wrap3d.runner.offline import RunConfig, run_offline
from wrap3d.runner.replay import run_replay
from wrap3d.runner.runlog import RUNS_DIR, write_json
from wrap3d.runner.report import collect_runs

EXPERIMENT = "exp4"
TUNE_EXPERIMENT = "exp4_tune"
REPLAY_REPEATS = 3
EXP4_REPLAY_PROTOCOL = "exp4_depth_charge_v1"
BEST_RIGID_ESTIMATOR = "p2plane"
DEV_GRAD_THRESH = (2.0, 3.0, 4.0)
DEV_NORMAL_RADIUS = (2.0, 3.0, 4.0)
TUNING_CACHE = Path(__file__).resolve().parents[1] / "data" / "cache" / "exp4_tuning.json"


@dataclass(frozen=True)
class Condition:
    estimator: str
    target: str = "reference"
    init: str = "prev"
    geometry: str = "fixed"
    depth_source: str = "dav2_rel_small"
    mapping: str = "projection"

    @property
    def method(self) -> str:
        return icp_name(self.estimator, self.target, self.init, self.geometry,
                        self.depth_source, self.mapping)

    def label(self, mask: str, spec: ClipSpec, intrinsics: str, grad_thresh: float,
              normal_radius: float, *, tuning: bool = False) -> str:
        prefix = "tuning / " if tuning else ""
        return (f"{prefix}{mask} / {spec.landmark_source} / K={intrinsics} / "
                f"ICP source={self.depth_source}; estimator={self.estimator}; "
                f"target={self.target}; init={self.init}; geometry={self.geometry}; "
                f"mapping={self.mapping}; grad_thresh={grad_thresh:g}; "
                f"normal_radius_voxels={normal_radius:g}")


def exp4_conditions(best_rigid: str = BEST_RIGID_ESTIMATOR) -> list[Condition]:
    """The 17 Q17 comparison slots, represented by 11 unique ICP configurations.

    Shared configurations are run once: scale freedom reuses three of the five
    estimator rows; fixed/projection is the refresh comparison's reference cell;
    rel is the depth-source comparison's reference cell.
    """
    if best_rigid not in {"p2p", "p2plane", "colored"}:
        raise ValueError(f"best rigid estimator must be rigid, got {best_rigid!r}")
    base = [Condition(estimator) for estimator in ESTIMATORS]
    best = lambda **changes: Condition(best_rigid, **changes)
    additions = [
        best(target="keyframe"),
        best(init="pnp"),
        best(mapping="triplanar"),
        best(geometry="refreshed"),
        best(geometry="refreshed", mapping="triplanar"),
        best(depth_source="dav2_metric"),
    ]
    all_rows = base + additions
    if len({c.method for c in all_rows}) != 11:
        raise AssertionError("Q17 conditions should resolve to 11 unique ICP configurations")
    return all_rows


def comparison_slots(best_rigid: str = BEST_RIGID_ESTIMATOR) -> list[dict]:
    """Human-readable accounting of Q17's 17 slots and their deduplicated runs."""
    return [
        {"comparison": "pose", "slot": "PnP baseline", "method": "pnp",
         "source": "matching Exp3 run (same clip, mask, landmarks, Depth Pro, K)"},
        *[{"comparison": "pose", "slot": f"{e}", "method": Condition(e).method,
           "source": "dav2_rel_small, reference/prev/fixed/projection"} for e in ESTIMATORS],
        {"comparison": "pose", "slot": "keyframe target", "method": Condition(
            best_rigid, target="keyframe").method, "source": f"best rigid={best_rigid}"},
        {"comparison": "pose", "slot": "PnP initialization", "method": Condition(
            best_rigid, init="pnp").method, "source": f"best rigid={best_rigid}"},
        *[{"comparison": "refresh", "slot": f"{g}/{m}", "method": Condition(
            best_rigid, geometry=g, mapping=m).method, "source": f"best rigid={best_rigid}"}
          for g in ("fixed", "refreshed") for m in ("projection", "triplanar")],
        *[{"comparison": "scale", "slot": e, "method": Condition(e).method,
           "source": "shared with pose estimator rows"}
          for e in ("p2p", "sim_p2p", "sim_p2p_kalman")],
        *[{"comparison": "depth source", "slot": src, "method": Condition(
            best_rigid, depth_source=src).method, "source": "rel vs metric; rel shared with pose row"}
          for src in ("dav2_rel_small", "dav2_metric")],
    ]


def pnp_label(mask: str, spec: ClipSpec, intrinsics: str) -> str:
    """The exact non-control Experiment 3 label to reuse for the PnP reference."""
    return f"{mask} / {spec.landmark_source} / depthpro / K={intrinsics}"


def _intrinsics_mode(clip) -> str:
    return "dataset" if clip.K is not None else "estimated"


def _config(spec: ClipSpec, mask: str, label: str, intrinsics: str,
            experiment: str = EXPERIMENT) -> RunConfig:
    # Q21 carry-forward: even when the ICP condition is named dav2_*, the fixed
    # reference mesh and PnP initializer are built from frame-0 Depth Pro.
    return RunConfig(
        experiment=experiment, mask_source=mask, landmark_source=spec.landmark_source,
        seed=0, write_videos=False, label=label, intrinsics_mode=intrinsics,
        depth_source="depthpro", mask_control=False,
    )


def _pnp_rows(root: Path, expected: list[tuple[str, str, str]]) -> dict[tuple[str, str, str], dict]:
    rows = {}
    for row in collect_runs("exp3", root, expected=expected):
        run_dir = Path(row.get("run_dir") or "")
        # collect_runs can return a replay-only directory when no offline record exists.
        # Exp4's matched quality baseline requires the complete offline metrics artifact.
        if not (run_dir / "run.json").is_file() or not (run_dir / "metrics.json").is_file():
            continue
        try:
            run = json.loads((run_dir / "run.json").read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if run.get("status") != "complete":
            continue
        key = (row["clip"], row["method"], row["label"])
        rows[key] = row
    return rows


def _pnp_replay_rows(root: Path, expected: list[tuple[str, str, str]]
                     ) -> dict[tuple[str, str, str], dict]:
    """Find exact three-repeat replay artifacts separately from their offline rows."""
    wanted = set(expected)
    found: dict[tuple[str, str, str], tuple[str, dict]] = {}
    for path in (Path(root) / "exp3").glob("*/*/*/replay.json"):
        try:
            doc = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        repeats = doc.get("per_repeat")
        cfg = doc.get("config") or {}
        key = (doc.get("clip_id", ""), doc.get("method", ""), cfg.get("label", ""))
        if (key not in wanted or doc.get("repeats") != REPLAY_REPEATS
                or not isinstance(repeats, list) or len(repeats) != REPLAY_REPEATS):
            continue
        run_dir = path.parent
        if key not in found or run_dir.name > found[key][0]:
            found[key] = (run_dir.name, {"run_id": run_dir.name, "run_dir": str(run_dir),
                                         "replay_path": str(path)})
    return {key: value[1] for key, value in found.items()}


def _exp4_replay_refs(root: Path, expected: set[tuple[str, str, str]]) -> list[dict]:
    """Run IDs backing the three-repeat ICP replay rows in this manifest."""
    found: dict[tuple[str, str, str], tuple[str, Path]] = {}
    for path in (Path(root) / EXPERIMENT).glob("*/*/*/replay.json"):
        try:
            doc = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        repeats = doc.get("per_repeat")
        cfg = doc.get("config") or {}
        key = (doc.get("clip_id", ""), doc.get("method", ""), cfg.get("label", ""))
        if (key not in expected or doc.get("runtime_protocol") != EXP4_REPLAY_PROTOCOL
                or doc.get("repeats") != REPLAY_REPEATS
                or not isinstance(repeats, list) or len(repeats) != REPLAY_REPEATS):
            continue
        run_dir = path.parent
        if key not in found or run_dir.name > found[key][0]:
            found[key] = (run_dir.name, run_dir)
    return [{"clip": key[0], "method": key[1], "label": key[2],
             "run_id": value[0], "run_dir": str(value[1])}
            for key, value in sorted(found.items())]


def _done_keys(root: Path, *, replay: bool) -> set[tuple[str, str, str]]:
    """Only skip complete offline runs or complete three-repeat replay artifacts."""
    done = set()
    for path in (Path(root) / EXPERIMENT).glob("*/*/*"):
        if not path.is_dir():
            continue
        if replay:
            replay_path = path / "replay.json"
            if not replay_path.is_file():
                continue
            try:
                doc = json.loads(replay_path.read_text())
                repeats = doc.get("per_repeat")
                if (doc.get("runtime_protocol") == EXP4_REPLAY_PROTOCOL
                        and doc.get("repeats") == REPLAY_REPEATS and isinstance(repeats, list)
                        and len(repeats) == REPLAY_REPEATS):
                    cfg = doc.get("config") or {}
                    done.add((doc.get("clip_id", ""), doc.get("method", ""),
                              cfg.get("label", "")))
            except (OSError, json.JSONDecodeError):
                continue
        else:
            run_path, metrics_path = path / "run.json", path / "metrics.json"
            if not run_path.is_file() or not metrics_path.is_file():
                continue
            try:
                doc = json.loads(run_path.read_text())
                if doc.get("status") == "complete":
                    cfg = doc.get("config") or {}
                    done.add((doc.get("clip_id", ""), doc.get("method", ""),
                              cfg.get("label", "")))
            except (OSError, json.JSONDecodeError):
                continue
    return done


def _tuning_summary(runs: list[dict]) -> dict:
    """Choose only grad-threshold and normal-radius values from synthetic dev poses."""
    groups: dict[tuple[float, float], list[dict]] = {}
    for item in runs:
        groups.setdefault((item["grad_thresh"], item["normal_radius_voxels"]), []).append(item)
    scored = []
    for (grad, radius), items in groups.items():
        values = []
        lost = []
        for item in items:
            if item.get("loader") != "synthetic":
                continue
            metrics = item.get("metrics", {})
            pose = metrics.get("pose") or {}
            symmetry = metrics.get("symmetry_axis") or {}
            # Cylinder twist is unobservable to geometric ICP (Q21); use swing for
            # symmetry-axis clips and retain twist only as a research result.
            rot = symmetry.get("swing_deg_p95") if symmetry else pose.get("rot_deg_p95")
            lost_frac = metrics.get("lost_frac")
            if rot is not None and math.isfinite(rot):
                # Penalize a short-lived good track that becomes lost for the rest of a clip.
                values.append(float(rot) + 180.0 * float(lost_frac or 0.0))
                lost.append(float(lost_frac or 0.0))
        scored.append({
            "grad_thresh": grad, "normal_radius_voxels": radius,
            "synthetic_clip_count": len(values),
            "median_rot_p95_plus_lost_penalty_deg": statistics.median(values) if values else None,
            "median_lost_frac": statistics.median(lost) if lost else None,
            "run_ids": [item.get("run_id") for item in items],
        })
    valid = [r for r in scored if r["median_rot_p95_plus_lost_penalty_deg"] is not None]
    if not valid:
        raise RuntimeError("development tuning produced no synthetic pose scores")
    best = min(valid, key=lambda r: (
        r["median_rot_p95_plus_lost_penalty_deg"],
        r["median_lost_frac"],
        abs(r["grad_thresh"] - ICP_GRAD_THRESH) + abs(r["normal_radius_voxels"] -
                                                       NORMAL_RADIUS_VOXELS),
        r["grad_thresh"], r["normal_radius_voxels"]))
    return {
        "selection_rule": "minimum median over synthetic dev clips of symmetry-aware rotation p95 (swing for clips with a symmetry axis, total rotation otherwise) + 180*lost_frac; ties by median lost fraction, distance from the B2 defaults, then numeric values",
        "selected": {k: best[k] for k in ("grad_thresh", "normal_radius_voxels")},
        "selected_run_ids": best["run_ids"],
        "grid": sorted(scored, key=lambda r: (
            float("inf") if r["median_rot_p95_plus_lost_penalty_deg"] is None
            else r["median_rot_p95_plus_lost_penalty_deg"],
            r["grad_thresh"], r["normal_radius_voxels"])),
    }


def _frozen_parameters() -> tuple[float, float]:
    """Require the selected development values to agree with committed ICP constants."""
    if not TUNING_CACHE.is_file():
        raise RuntimeError(f"missing {TUNING_CACHE}; run --dev and freeze its selected values first")
    doc = json.loads(TUNING_CACHE.read_text())
    selected = doc.get("selected") or {}
    expected = (float(selected.get("grad_thresh", float("nan"))),
                float(selected.get("normal_radius_voxels", float("nan"))))
    committed = (float(ICP_GRAD_THRESH), float(NORMAL_RADIUS_VOXELS))
    if not all(math.isfinite(v) for v in expected) or expected != committed:
        raise RuntimeError(
            "development tuning selection and committed ICP constants differ: "
            f"selected={expected}, constants={committed}; update the module constants "
            "with the selected values and run-id comment before --all")
    return committed


def run_dev(args) -> int:
    specs = [s for s in EVAL_MATRIX[EXPERIMENT] if s.dev]
    if args.clips:
        specs = [s for s in specs if any(c in s.clip_id for c in args.clips)]
    if not specs:
        raise ValueError("--dev --clips selected no development clips")
    skipped: list[tuple[ClipSpec, str]] = []
    records, errors = [], []
    n_ok = 0
    expected_run_keys = set()
    completed_run_keys = set()
    root = args.root
    out = root / TUNE_EXPERIMENT
    out.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y%m%d-%H%M%S")
    grid = list(itertools.product(DEV_GRAD_THRESH, DEV_NORMAL_RADIUS))
    # Build the expected set from the matrix before attempting to load any clip or
    # mask. Unavailable inputs stay missing and cannot silently freeze a partial grid.
    for spec in specs:
        if spec.skip_reason:
            continue
        K = "dataset" if spec.loader in {"synthetic", "kubric", "ycbv"} else "estimated"
        for mask in spec.mask_sources:
            for grad_thresh, normal_radius in grid:
                label = Condition(BEST_RIGID_ESTIMATOR).label(
                    mask, spec, K, grad_thresh, normal_radius, tuning=True)
                expected_run_keys.add((spec.clip_id, Condition(BEST_RIGID_ESTIMATOR).method,
                                       label))
    for clip, spec in iter_clips(EXPERIMENT, specs=specs, skipped=skipped):
        intrinsics = _intrinsics_mode(clip)
        for mask in available_mask_sources(clip, spec):
            for grad_thresh, normal_radius in grid:
                label = Condition(BEST_RIGID_ESTIMATOR).label(
                    mask, spec, intrinsics, grad_thresh, normal_radius, tuning=True)
                key = (clip.id, Condition(BEST_RIGID_ESTIMATOR).method, label)
                cfg = _config(spec, mask, label, intrinsics, experiment=TUNE_EXPERIMENT)
                try:
                    t0 = time.perf_counter()
                    method = IcpMethod(
                        BEST_RIGID_ESTIMATOR, depth_source="dav2_rel_small", seed=cfg.seed,
                        grad_thresh=grad_thresh, normal_radius_voxels=normal_radius)
                    path = run_offline(clip, method, cfg, out_root=root)
                    doc = json.loads((path / "metrics.json").read_text())
                    run_id = path.name
                    records.append({
                        "clip": clip.id, "loader": spec.loader, "mask": mask,
                        "landmarks": spec.landmark_source, "grad_thresh": grad_thresh,
                        "normal_radius_voxels": normal_radius, "run_id": run_id,
                        "run_dir": str(path), "metrics": doc,
                        "wall_seconds": time.perf_counter() - t0,
                    })
                    completed_run_keys.add(key)
                    n_ok += 1
                    print(f"DEV {clip.id} p2plane grad={grad_thresh:g} radius={normal_radius:g} "
                          f"{time.perf_counter()-t0:.1f}s -> {path}", flush=True)
                except Exception as e:
                    errors.append({"clip": clip.id, "mask": mask, "label": label,
                                   "error": f"{type(e).__name__}: {e}",
                                   "traceback": traceback.format_exc()})
                    print(f"ERROR DEV {clip.id} [{label}]: {e}", flush=True)
    summary = _tuning_summary(records) if records else None
    complete_keys = expected_run_keys & completed_run_keys
    tuning_complete = (not args.clips and not errors and len(specs) ==
                       sum(1 for s in EVAL_MATRIX[EXPERIMENT] if s.dev)
                       and complete_keys == expected_run_keys)
    manifest = {
        "mode": "development_tuning", "experiment": TUNE_EXPERIMENT,
        "started": started, "grid": {"grad_thresh": DEV_GRAD_THRESH,
                                        "normal_radius_voxels": DEV_NORMAL_RADIUS},
        "estimator": BEST_RIGID_ESTIMATOR, "depth_source": "dav2_rel_small",
        "reference_depth_source": "depthpro", "runs": records,
        "n_expected": len(expected_run_keys), "n_complete": len(complete_keys),
        "n_missing": len(expected_run_keys - complete_keys),
        "tuning": summary, "tuning_cache_updated": bool(summary and tuning_complete),
        "errors": errors,
        "skipped": [{"clip": s.clip_id, "landmark_source": s.landmark_source,
                      "reason": reason} for s, reason in skipped],
    }
    manifest_path = out / f"manifest_{started}.json"
    write_json(manifest_path, manifest)
    if summary and tuning_complete:
        write_json(TUNING_CACHE, {
            "selected": summary["selected"],
            "selected_run_ids": summary["selected_run_ids"],
            "selection_rule": summary["selection_rule"],
            "manifest": str(manifest_path),
            "grid": summary["grid"],
        })
        print(f"Tuned settings: grad_thresh={summary['selected']['grad_thresh']:g}, "
              f"normal_radius_voxels={summary['selected']['normal_radius_voxels']:g}")
    elif summary:
        print("Tuning cache not updated: this was a filtered or incomplete development matrix")
    print(f"Dev done: {n_ok} runs, {len(errors)} errors, {len(skipped)} skips; "
          f"manifest {manifest_path}")
    return int(bool(errors) or bool(expected_run_keys - complete_keys))


def _select_best_rigid(root: Path, specs: list[ClipSpec], grad_thresh: float,
                       normal_radius: float) -> dict:
    """Q23: choose by dense-GT pose accuracy, then translation and loss."""
    dense_specs = [s for s in specs if s.loader in {"synthetic", "kubric", "ycbv"}
                   and not s.skip_reason]
    expected = []
    for spec in dense_specs:
        K = "dataset" if spec.loader in {"synthetic", "kubric", "ycbv"} else "estimated"
        for mask in spec.mask_sources:
            for estimator in ("p2p", "p2plane", "colored"):
                condition = Condition(estimator)
                expected.append((spec.clip_id, condition.method,
                                 condition.label(mask, spec, K, grad_thresh, normal_radius)))
    expected = list(dict.fromkeys(expected))
    expected_keys = set(expected)
    rows = [r for r in collect_runs(EXPERIMENT, root, expected=expected)
            if (r.get("clip"), r.get("method"), r.get("label")) in expected_keys]
    by_key = {(r["clip"], r["method"], r["label"]): r for r in rows}
    estimators = ("p2p", "p2plane", "colored")
    clip_ids = sorted({s.clip_id for s in dense_specs})
    raw: dict[str, dict[str, list[tuple[float, float, float]]]] = {
        estimator: {} for estimator in estimators}
    invalid: dict[str, set[str]] = {estimator: set() for estimator in estimators}
    for spec in dense_specs:
        K = "dataset" if spec.loader in {"synthetic", "kubric", "ycbv"} else "estimated"
        for estimator in estimators:
            condition = Condition(estimator)
            for mask in spec.mask_sources:
                label = condition.label(mask, spec, K, grad_thresh, normal_radius)
                row = by_key.get((spec.clip_id, condition.method, label))
                if row is None or not row.get("run_dir"):
                    invalid[estimator].add(spec.clip_id)
                    continue
                # The run provenance is the authority for symmetry, even if an
                # incomplete metrics block omitted the computed axis fields.
                try:
                    run_doc = json.loads((Path(row["run_dir"]) / "run.json").read_text())
                    clip_meta = run_doc.get("clip_meta") or {}
                except (OSError, json.JSONDecodeError):
                    invalid[estimator].add(spec.clip_id)
                    continue
                symmetric = clip_meta.get("symmetry_axis_obj") is not None
                rotation = (row.get("symmetry_axis.swing_deg_p95") if symmetric
                            else row.get("pose.rot_deg_p95"))
                translation = row.get("pose.trans_frac_median")
                lost = row.get("lost_frac")
                values = (rotation, translation, lost)
                if any(v is None or not math.isfinite(float(v)) for v in values):
                    invalid[estimator].add(spec.clip_id)
                    continue
                raw[estimator].setdefault(spec.clip_id, []).append(
                    (float(rotation), float(translation), float(lost)))

    # Every estimator is scored on the same expected dense clips. A missing or fully
    # non-finite pose row is a lost clip, with the worst possible rotation (180 deg).
    # For the translation tie-break, use a per-clip value above every measured estimator;
    # if none is measurable, 1e6 is an explicit sentinel rather than NaN.
    worst_translation = {}
    for cid in clip_ids:
        seen = [value[1] for estimator in estimators
                for value in raw[estimator].get(cid, [])]
        worst_translation[cid] = max(seen) + 1.0 if seen else 1_000_000.0

    ranking = []
    for estimator in estimators:
        clip_values = {}
        for cid in clip_ids:
            values = raw[estimator].get(cid, [])
            if cid in invalid[estimator] or not values:
                clip_values[cid] = {
                    "rotation_p95_deg": 180.0,
                    "translation_frac_median": worst_translation[cid],
                    "lost_frac": 1.0, "worst_case_lost_penalty": True,
                }
            else:
                clip_values[cid] = {
                    "rotation_p95_deg": statistics.median(x[0] for x in values),
                    "translation_frac_median": statistics.median(x[1] for x in values),
                    "lost_frac": statistics.median(x[2] for x in values),
                    "worst_case_lost_penalty": False,
                }
        ranking.append({
            "estimator": estimator, "n_clips": len(clip_values),
            "expected_dense_clips": len(clip_ids),
            "worst_case_lost_clip_count": len(invalid[estimator]),
            "median_symmetry_aware_rotation_p95_deg": statistics.median(
                v["rotation_p95_deg"] for v in clip_values.values()),
            "median_translation_frac": statistics.median(
                v["translation_frac_median"] for v in clip_values.values()),
            "median_lost_frac": statistics.median(v["lost_frac"] for v in clip_values.values()),
            "per_clip": clip_values,
            "missing_rows": [list(k) for k in expected
                             if k[1] == Condition(estimator).method
                             and (k not in by_key or not by_key[k].get("run_dir"))],
        })
    usable = ranking
    selected = min(usable, key=lambda r: (
        r["median_symmetry_aware_rotation_p95_deg"],
        r["median_translation_frac"], r["median_lost_frac"], r["estimator"]))
    return {
        "selected": selected["estimator"],
        "rule": "lowest median per-clip symmetry-aware rotation p95 on the same expected dense-pose clip set for all rigid estimators; use swing p95 for symmetry-axis clips and full rotation p95 otherwise; missing/non-finite pose rows count as lost with 180 deg rotation, lost_frac=1, and translation=max measured for that clip+1 (or 1e6 when none measured); break ties by median translation fraction, then median lost fraction",
        "ranked": sorted(usable, key=lambda r: (
            r["median_symmetry_aware_rotation_p95_deg"], r["median_translation_frac"],
            r["median_lost_frac"], r["estimator"])),
    }


def _expected_full_run_count() -> int:
    expected_inputs = sum(len(spec.mask_sources) for spec in EVAL_MATRIX[EXPERIMENT]
                          if not spec.skip_reason)
    return expected_inputs * len(exp4_conditions("colored"))


def _selection_is_consistent(selection: dict, expected_best: str | None = None) -> bool:
    expected_estimators = {"p2p", "p2plane", "colored"}
    dense_clips = {s.clip_id for s in EVAL_MATRIX[EXPERIMENT]
                   if s.loader in {"synthetic", "kubric", "ycbv"} and not s.skip_reason}
    ranked = selection.get("ranked")
    if not isinstance(ranked, list) or {r.get("estimator") for r in ranked} != expected_estimators:
        return False
    if any(r.get("n_clips") != len(dense_clips)
           or r.get("expected_dense_clips") != len(dense_clips) for r in ranked):
        return False
    try:
        for row in ranked:
            values = (float(row["median_symmetry_aware_rotation_p95_deg"]),
                      float(row["median_translation_frac"]), float(row["median_lost_frac"]))
            if not all(math.isfinite(value) for value in values):
                return False
        winner = min(ranked, key=lambda r: (
            float(r["median_symmetry_aware_rotation_p95_deg"]),
            float(r["median_translation_frac"]), float(r["median_lost_frac"]),
            r["estimator"]))["estimator"]
    except (KeyError, TypeError, ValueError):
        return False
    return (selection.get("selected") == winner
            and (expected_best is None or winner == expected_best))


def _latest_full_offline_manifest(root: Path) -> tuple[Path, dict]:
    """Return the latest completed, unfiltered Q17 matrix, ignoring clip-filtered runs."""
    manifests = sorted((Path(root) / EXPERIMENT).glob("manifest_offline_*.json"))
    expected_conditions = len(exp4_conditions("colored"))
    expected_n = _expected_full_run_count()
    for path in reversed(manifests):
        try:
            doc = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        selection = doc.get("rigid_estimator_selection")
        selected = (selection or {}).get("selected")
        expected_methods = {c.method for c in exp4_conditions(selected)} if selected in {
            "p2p", "p2plane", "colored"} else set()
        actual_methods = {c.get("method") for c in doc.get("unique_icp_configurations", [])}
        if (doc.get("mode") != "offline" or doc.get("clips_filter")
                or doc.get("n_expected") != expected_n
                or doc.get("n_complete") != expected_n or doc.get("n_missing") != 0
                or doc.get("errors") or doc.get("pnp_baseline_misses")
                or selected not in {"p2p", "p2plane", "colored"}
                or doc.get("best_rigid_estimator") != selected
                or doc.get("rigid_estimator_selection_rule") != (selection or {}).get("rule")
                or not _selection_is_consistent(selection or {}, selected)
                or len(actual_methods) != expected_conditions
                or actual_methods != expected_methods):
            continue
        return path, doc
    raise RuntimeError(
        "no completed unfiltered Q17 manifest; finish run_exp4.py --all before reporting or replay")


def _latest_rigid_selection(root: Path) -> dict:
    return _latest_full_offline_manifest(root)[1]["rigid_estimator_selection"]


def _latest_full_replay_manifest(root: Path, selected: str) -> tuple[Path, dict] | None:
    """Find a completed replay for the full matrix, current winner, and current timing protocol."""
    expected: set[tuple[str, str, str]] = set()
    for spec in EVAL_MATRIX[EXPERIMENT]:
        if spec.skip_reason:
            continue
        K = "dataset" if spec.loader in {"synthetic", "kubric", "ycbv"} else "estimated"
        for mask in spec.mask_sources:
            for condition in exp4_conditions(selected):
                label = condition.label(mask, spec, K, ICP_GRAD_THRESH, NORMAL_RADIUS_VOXELS)
                expected.add((spec.clip_id, condition.method, label))
    if len(expected) != _expected_full_run_count():
        return None
    expected_methods = {c.method for c in exp4_conditions(selected)}
    paths = sorted((Path(root) / EXPERIMENT).glob("manifest_replay_*.json"))
    for path in reversed(paths):
        try:
            doc = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        selection = doc.get("rigid_estimator_selection") or {}
        refs = doc.get("replay_run_refs")
        if (doc.get("mode") != "replay" or doc.get("clips_filter")
                or doc.get("n_expected") != len(expected)
                or doc.get("n_complete") != len(expected) or doc.get("n_missing") != 0
                or doc.get("errors") or doc.get("pnp_replay_baseline_missing")
                or doc.get("best_rigid_estimator") != selected
                or selection.get("selected") != selected
                or not _selection_is_consistent(selection, selected)
                or {c.get("method") for c in doc.get("unique_icp_configurations", [])}
                   != expected_methods
                or not isinstance(refs, list) or len(refs) != len(expected)):
            continue
        ref_keys = set()
        valid_refs = True
        for ref in refs:
            try:
                key = (ref["clip"], ref["method"], ref["label"])
                replay_path = Path(ref["run_dir"]) / "replay.json"
                replay = json.loads(replay_path.read_text())
                cfg = replay.get("config") or {}
            except (KeyError, OSError, json.JSONDecodeError, TypeError):
                valid_refs = False
                break
            if (key not in expected or key in ref_keys or ref.get("run_id") != replay_path.parent.name
                    or replay.get("runtime_protocol") != EXP4_REPLAY_PROTOCOL
                    or replay.get("repeats") != REPLAY_REPEATS
                    or (replay.get("clip_id"), replay.get("method"), cfg.get("label", "")) != key):
                valid_refs = False
                break
            ref_keys.add(key)
        if valid_refs and ref_keys == expected:
            return path, doc
    return None


def run_all(args) -> int:
    specs = list(EVAL_MATRIX[EXPERIMENT])
    if args.clips:
        specs = [s for s in specs if any(c in s.clip_id for c in args.clips)]
    if not args.replay and not any(s.loader in {"synthetic", "kubric", "ycbv"}
                                   and not s.skip_reason for s in specs):
        raise ValueError("Q23 requires at least one dense-pose clip; the --clips filter selected none")
    errors: list[dict] = []
    skipped_by_key: dict[tuple[str, str, str], dict] = {}
    n_ok = 0
    out = args.root / EXPERIMENT
    out.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y%m%d-%H%M%S")
    grad_thresh, normal_radius = _frozen_parameters()
    completed = _done_keys(args.root, replay=args.replay) if args.skip_done else set()

    expected_pnp = []
    for spec in specs:
        if spec.skip_reason:
            continue
        K = "dataset" if spec.loader in {"synthetic", "kubric", "ycbv"} else "estimated"
        for mask in spec.mask_sources:
            expected_pnp.append((spec.clip_id, "pnp", pnp_label(mask, spec, K)))
    pnp_rows = _pnp_rows(args.root, expected_pnp)
    pnp_replay_rows = _pnp_replay_rows(args.root, expected_pnp)
    baseline_refs = []
    baseline_misses = []
    for key in expected_pnp:
        row = pnp_rows.get(key)
        if row is None:
            baseline_misses.append({"clip": key[0], "method": key[1], "label": key[2],
                                    "error": "no matching complete Exp3 PnP row for identical inputs"})
            continue
        offline_dir = Path(row["run_dir"])
        baseline_refs.append({
            "clip": key[0], "label": key[2],
            "offline": {"run_id": offline_dir.name, "run_dir": str(offline_dir)},
            "replay": pnp_replay_rows.get(key), "reused_from": "exp3", "same_inputs": True,
        })
    errors.extend({"comparison": "pose baseline", **e} for e in baseline_misses)

    def run_stage(conditions: list[Condition], stage: str) -> None:
        nonlocal n_ok
        stage_skips: list[tuple[ClipSpec, str]] = []
        for clip, spec in iter_clips(EXPERIMENT, specs=specs, skipped=stage_skips):
            intrinsics = _intrinsics_mode(clip)
            for reason_spec, reason in stage_skips:
                skipped_by_key[(reason_spec.clip_id, reason_spec.landmark_source, reason)] = {
                    "clip": reason_spec.clip_id, "landmark_source": reason_spec.landmark_source,
                    "reason": reason,
                }
            for mask in available_mask_sources(clip, spec):
                for condition in conditions:
                    label = condition.label(mask, spec, intrinsics, grad_thresh, normal_radius)
                    key = (clip.id, condition.method, label)
                    if key in completed:
                        print(f"SKIP completed {clip.id} {condition.method} [{label}]",
                              flush=True)
                        continue
                    cfg = _config(spec, mask, label, intrinsics)
                    started_run = time.perf_counter()
                    try:
                        method = IcpMethod(
                            condition.estimator, target=condition.target, init=condition.init,
                            geometry=condition.geometry, depth_source=condition.depth_source,
                            mapping=condition.mapping, seed=cfg.seed,
                            grad_thresh=grad_thresh, normal_radius_voxels=normal_radius)
                        if args.replay:
                            def charged_depth_ms(frame_index: int, out) -> float:
                                diag = out.diagnostics or {}
                                # On misses after frame 0, inference ran inside measured
                                # update wall time. Frame 0's update is startup: charge its
                                # model time there because that update wall is not timed.
                                hit = diag.get("depth_cache_hit")
                                if hit is not True and not (hit is False and frame_index == 0):
                                    return 0.0
                                value = diag.get("depth_ms")
                                return (float(value) if isinstance(value, (int, float))
                                        and math.isfinite(float(value)) and value > 0 else 0.0)

                            run_dir = run_replay(clip, method, cfg, repeats=REPLAY_REPEATS,
                                                 out_root=args.root,
                                                 extra_step_ms=charged_depth_ms,
                                                 label=("wrapping + cached DA-V2 inference charge; "
                                                        "cached masks"),
                                                 extra={"runtime_protocol": EXP4_REPLAY_PROTOCOL,
                                                        "runtime_cost_model": (
                                                            "measured update wall time plus "
                                                            "historical DA-V2 inference ms on "
                                                            "cache hits; cache-miss inference is "
                                                            "measured live (frame 0 charged to "
                                                            "startup); cache reads remain inside "
                                                            "update time"),
                                                        "depth_inference_timing": (
                                                            "cache-hit historical ms; live ms on "
                                                            "cache misses")})
                        else:
                            run_dir = run_offline(clip, method, cfg, out_root=args.root)
                    except Exception as e:
                        errors.append({"stage": stage, "clip": clip.id,
                                       "method": condition.method, "label": label,
                                       "error": f"{type(e).__name__}: {e}",
                                       "traceback": traceback.format_exc()})
                        print(f"ERROR {clip.id} {condition.method} [{label}]: {e}", flush=True)
                        continue
                    completed.add(key)
                    n_ok += 1
                    print(f"{'REPLAY' if args.replay else 'OFFLINE'} {stage} {clip.id} "
                          f"{condition.method} [{label}] "
                          f"{time.perf_counter()-started_run:.1f}s -> {run_dir}", flush=True)
        for spec, reason in stage_skips:
            skipped_by_key[(spec.clip_id, spec.landmark_source, reason)] = {
                "clip": spec.clip_id, "landmark_source": spec.landmark_source,
                "reason": reason,
            }

    if args.replay:
        selection = _latest_rigid_selection(args.root)
        best_rigid = selection["selected"]
        conditions = exp4_conditions(best_rigid)
        run_stage(conditions, "timing")
    else:
        # Complete the pose sweep before choosing the estimator for the remaining comparisons.
        base = [Condition(estimator) for estimator in ESTIMATORS]
        run_stage(base, "pose")
        selection = _select_best_rigid(args.root, specs, grad_thresh, normal_radius)
        best_rigid = selection["selected"]
        all_conditions = exp4_conditions(best_rigid)
        base_methods = {c.method for c in base}
        followups = [c for c in all_conditions if c.method not in base_methods]
        run_stage(followups, "followup")
        # If old per-clip ordering already ran p2plane follow-ups, retain them as evidence
        # but make the selected estimator and its follow-ups authoritative in this manifest.
        stale_followups = (exp4_conditions(BEST_RIGID_ESTIMATOR)
                           if best_rigid != BEST_RIGID_ESTIMATOR else [])
        stale_followups = [c for c in stale_followups
                           if c.method not in base_methods and c.method not in {x.method for x in followups}]
        selection["superseded_followups"] = [c.__dict__ | {"method": c.method}
                                               for c in stale_followups]
        conditions = all_conditions

    # Count completion against the authoritative final conditions after Q23 selection.
    # This is deliberately recomputed here (rather than reused from the tuning path),
    # since the selected estimator determines which follow-up rows belong in Exp4.
    expected_run_keys = set()
    for spec in specs:
        if spec.skip_reason:
            continue
        K = "dataset" if spec.loader in {"synthetic", "kubric", "ycbv"} else "estimated"
        for mask in spec.mask_sources:
            for condition in conditions:
                label = condition.label(mask, spec, K, grad_thresh, normal_radius)
                expected_run_keys.add((spec.clip_id, condition.method, label))
    complete_keys = expected_run_keys & completed
    replay_run_refs = (_exp4_replay_refs(args.root, expected_run_keys) if args.replay else [])

    manifest = {
        "mode": "replay" if args.replay else "offline", "experiment": EXPERIMENT,
        "started": started, "clips_filter": args.clips,
        "repeats": REPLAY_REPEATS if args.replay else None,
        "condition_slots": comparison_slots(best_rigid),
        "unique_icp_configurations": [c.__dict__ | {"method": c.method} for c in conditions],
        "frozen_parameters": {"grad_thresh": grad_thresh,
                               "normal_radius_voxels": normal_radius},
        "best_rigid_estimator": best_rigid,
        "rigid_estimator_selection": selection,
        "rigid_estimator_selection_rule": selection.get("rule"),
        "runconfig_reference_depth_source": "depthpro",
        "pnp_baselines_reused": baseline_refs,
        "pnp_replay_baseline_missing": [
            {"clip": clip_id, "method": method, "label": label}
            for clip_id, method, label in expected_pnp
            if (clip_id, method, label) not in pnp_replay_rows
        ] if args.replay else [],
        "pnp_baseline_misses": baseline_misses,
        "replay_run_refs": replay_run_refs,
        "errors": errors, "n_ok": n_ok,
        "n_expected": len(expected_run_keys), "n_complete": len(complete_keys),
        "n_reused": max(0, len(complete_keys) - n_ok),
        "n_missing": len(expected_run_keys - complete_keys),
        "skipped": list(skipped_by_key.values()),
    }
    path = out / f"manifest_{'replay' if args.replay else 'offline'}_{started}.json"
    write_json(path, manifest)
    print(f"Done: {n_ok} {'replay' if args.replay else 'offline'} runs, "
          f"{len(errors)} errors, {len(skipped_by_key)} skips; manifest {path}", flush=True)
    return int(bool(errors) or manifest["n_missing"] > 0
               or bool(manifest["pnp_replay_baseline_missing"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dev", action="store_true", help="tune two builder defaults on dev clips")
    mode.add_argument("--all", action="store_true", help="run the Q17-limited quality matrix")
    parser.add_argument("--replay", action="store_true", help="three-repeat timing pass (idle host only)")
    parser.add_argument("--clips", nargs="+", default=[], help="filter clips by id substring")
    parser.add_argument("--root", type=Path, default=RUNS_DIR)
    parser.add_argument("--no-skip-done", dest="skip_done", action="store_false",
                        help="repeat complete conditions rather than resume")
    parser.set_defaults(skip_done=True)
    args = parser.parse_args()
    if args.dev and args.replay:
        parser.error("--dev is offline quality tuning and cannot be replayed")
    # R5/Q16: matrix runs never download models or datasets implicitly.
    os.environ[ALLOW_DOWNLOAD_ENV] = "0"
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    return run_dev(args) if args.dev else run_all(args)


if __name__ == "__main__":
    raise SystemExit(main())
