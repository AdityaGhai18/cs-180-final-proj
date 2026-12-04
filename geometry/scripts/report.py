"""Write results/<exp>_tables.md from the run directories.

    python scripts/report.py --exp exp1
    python scripts/report.py --exp exp10
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
from pathlib import Path

from wrap3d.runner.report import DEFAULT_COLUMNS, collect_runs, markdown_table
from wrap3d.runner.runlog import RUNS_DIR

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
EXP3_COLUMNS = [
    "split", "clip", "method", "label", "slip.median", "slip.p95", "slip.missing_frac",
    "coverage.mean", "lost_frac", "pose.rot_deg_p95", "timing_ms.update_p50",
    "raycast_p50_ms", "replay.fps", "replay.latency_p95_ms", "run_dir",
]
COMPARISON_CLIPS = {
    "synthetic/plane_translate_seed1": "translation",
    "synthetic/cylinder_turntable_seed1": "rotation 15–30°",
}
EXP4_METRIC_COLUMNS = [
    "clip", "method", "label", "pose.rot_deg_p95", "symmetry_axis.twist_deg_p95",
    "symmetry_axis.swing_deg_p95", "pose.trans_frac_median", "pose.s",
    "geometry_stability.median_std_frac", "coverage.mean", "coverage_gt.mean",
    "lost_frac", "slip.median", "slip.p95", "timing_ms.update_p50", "run_id",
]
EXP5_COLUMNS = [
    "clip", "method", "label", "slip.median", "slip.p95",
    "slip_uv_secondary.median", "slip_uv_secondary.p95",
    "slip_uv_secondary.missing_frac", "slip_uv_secondary.n_landmarks",
    "coverage.mean", "coverage_uv.mean", "coverage_gt.mean",
    "reappearance.reappear_err_median", "reappearance.recovery_frames_median",
    "reappearance.frac_not_recovered", "reappearance.n_events",
    "reappearance_uv_secondary.reappear_err_median", "lost_frac",
    "update_count", "integrated_update_frames",
    "budget.ms_per_100_frames", "update_discontinuity.jumps_on_update_frames",
    "update_discontinuity.jumps_other_frames", "realtime.fps",
    "realtime.latency_p95_ms", "realtime.budget_ms_per_100", "run_dir",
]
EXP6_COLUMNS = [
    "clip", "method", "condition", "nominal_kind", "nominal_source", "nfev_budget",
    "nfev_kind", "nfev_source_run_id", "label", "pose.rot_deg_p95", "pose.trans_frac_median", "slip.median", "slip.p95",
    "reappearance.reappear_err_median", "reappearance.recovery_frames_median",
    "heldout_reproj_before_px.median", "heldout_reproj_after_px.median",
    "ba_solver_ms.median", "ba_updates", "timing_ms.update_p50",
    "update_discontinuity.jumps_on_update_frames",
    "update_discontinuity.jumps_other_frames", "lost_frac", "coverage.mean",
    "realtime.fps", "realtime.latency_p95_ms", "realtime.budget_ms_per_100",
    "run_id", "run_dir",
]


def _replay_paths(root: Path, exp: str, expected: list[tuple[str, str, str]],
                  allowed_run_ids: dict[tuple[str, str, str], str] | None = None) -> dict:
    """Replay artifacts are separate run IDs from their matching offline records."""
    wanted = set(expected)
    found = {}
    for path in (Path(root) / exp).glob("*/*/*/replay.json"):
        try:
            doc = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        cfg = doc.get("config") or {}
        key = (doc.get("clip_id", ""), doc.get("method", ""), cfg.get("label", ""))
        if allowed_run_ids is not None and allowed_run_ids.get(key) != path.parent.name:
            continue
        per_repeat = doc.get("per_repeat")
        if (key not in wanted or doc.get("repeats") != 3
                or not isinstance(per_repeat, list) or len(per_repeat) != 3):
            continue
        run_dir = path.parent
        if key not in found or run_dir.name > found[key]["run_id"]:
            found[key] = {"run_id": run_dir.name, "run_dir": str(run_dir),
                          "replay_path": str(path), "doc": doc}
    return found


def _diagnostic_summary(row: dict) -> dict:
    """Summarize per-frame ICP values, excluding frame zero from registration metrics."""
    if not row.get("run_dir"):
        return {}
    path = Path(row["run_dir"]) / "per_frame.jsonl"
    if not path.is_file():
        return {}
    frames = [json.loads(line) for line in path.read_text().splitlines()]
    frames = [f for f in frames if int(f.get("t", 0)) > 0]
    out = {"clip": row["clip"], "method": row["method"], "label": row["label"],
           "run_id": Path(row["run_dir"]).name,
           "n_frames": len(frames),
           "lost_frames": sum(bool(f.get("lost")) for f in frames)}
    keys = {
        "scale": "scale", "overlap": "overlap", "fitness": "fitness",
        "rmse": "rmse", "n_corr": "n_corr", "depth_ms": "depth_ms",
        "cloud_ms": "cloud_ms", "normals_ms": "normals_ms", "icp_ms": "icp_ms",
        "kalman_ms": "kalman_ms", "pnp_disagreement_deg": "pnp_disagreement_deg",
    }
    import numpy as np
    for label, key in keys.items():
        values = []
        for frame in frames:
            value = (frame.get("diagnostics") or {}).get(key)
            if isinstance(value, (int, float)) and value is not None:
                value = float(value)
                if value == value and abs(value) != float("inf"):
                    values.append(value)
        out[f"{label}_median"] = statistics.median(values) if values else None
        out[f"{label}_p95"] = float(np.percentile(values, 95)) if values else None
        out[f"{label}_n"] = len(values)
    return out


def frame_rows(row: dict) -> list[dict]:
    if not row.get("run_dir"):
        return []
    path = Path(row["run_dir"]) / "per_frame.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def comparison(root: Path, exp3_rows: list[dict]) -> str:
    """Compare matched condition and frame windows using saved per-frame metrics."""
    from wrap3d.camera import rotation_angle_deg
    from wrap3d.exp2.harness import true_pose
    from wrap3d.runner.matrix import EVAL_MATRIX, load_spec

    from run_exp3 import Condition

    rows = []
    missing = []
    exp1_rows = collect_runs("exp1", root)
    specs = {s.clip_id: s for s in EVAL_MATRIX["exp3"] if s.clip_id in COMPARISON_CLIPS}
    for cid, motion in COMPARISON_CLIPS.items():
        spec = specs[cid]
        label1 = f"gt / {spec.landmark_source}"
        label3 = Condition("pnp", "depthpro", "dataset").label("gt", spec)
        pairs = [(1, r) for r in exp1_rows if (r["clip"], r["label"]) == (cid, label1)]
        pairs += [(3, r) for r in exp3_rows if (r["clip"], r["method"], r["label"]) == (cid, "pnp", label3)]
        try:
            clip, _ = load_spec(spec)
            indices = set(range(1, clip.n_frames))
            if motion != "translation":
                R0 = true_pose(clip, 0)[:3, :3]
                indices = {t for t in indices if 15 <= rotation_angle_deg(true_pose(clip, t)[:3, :3] @ R0.T) <= 30}
        except (FileNotFoundError, ValueError) as e:
            missing.append(f"- `{cid}` comparison frames unavailable ({e}).")
            continue
        if not indices:
            missing.append(f"- `{cid}` has no frames in its comparison window.")
            continue
        for exp, row in pairs:
            frames = [f for f in frame_rows(row) if f["t"] in indices]
            if {f["t"] for f in frames} != indices:
                missing.append(f"- Exp {exp} `{cid}` `{row['method']}` is missing offline comparison frames.")
                continue
            slips = [f["landmark_slip_median"] for f in frames if f.get("landmark_slip_median") is not None]
            if "landmark_slip_median" not in frames[0]:
                missing.append(f"- Exp {exp} `{cid}` `{row['method']}` predates per-frame landmark slip.")
            rows.append({
                "clip": cid, "motion": motion, "experiment": exp, "method": row["method"],
                "frames": len(frames), "slip_frames": len(slips),
                "slip_tiles": statistics.median(slips) if slips else None,
                "coverage": statistics.mean(f["coverage"] for f in frames),
                "update_p50_ms": statistics.median(f["update_ms"] for f in frames),
                "landmark_strength": row.get("landmark_strength"), "run_dir": row["run_dir"],
            })
    columns = ["clip", "motion", "experiment", "method", "frames", "slip_frames",
               "slip_tiles", "coverage", "update_p50_ms", "run_dir"]
    return markdown_table(rows, columns) + ("\n" + "\n".join(missing) + "\n" if missing else "")


def exp3_report(root: Path, columns: list[str] | None) -> tuple[str, int]:
    from wrap3d.runner.matrix import EVAL_MATRIX

    from run_exp3 import FOCAL_CLIPS, GATE_CLIP, GATE_SUFFIX, REPLAY_REPEATS, conditions

    specs = EVAL_MATRIX["exp3"]
    split = {s.clip_id: "dev" if s.dev else "eval" for s in specs}
    expected = [(s.clip_id, condition.method, condition.label(mask, s))
                for s in specs
                for mask in s.mask_sources
                for condition in conditions(s, mask, s.loader in {"synthetic", "ycbv", "kubric"})]
    rows = collect_runs("exp3", root, expected=expected, replay_repeats=REPLAY_REPEATS)
    failures = []
    for r in rows:
        r["split"] = split.get(r["clip"])
        frames = frame_rows(r)
        raycast = [f["diagnostics"]["timings_ms"]["render"] for f in frames if not f["lost"]]
        r["raycast_p50_ms"] = statistics.median(raycast) if raycast else None
        if frames and r.get("lost_frac"):
            first_lost = next(f["t"] for f in frames if f["lost"])
            last_good = max((f["t"] for f in frames if not f["lost"]), default=-1)
            failures.append({
                **r, "first_lost": first_lost,
                "lost_through_end_from": last_good + 1 if frames[-1]["lost"] else None,
            })
    gate = [r for r in rows if r["clip"] == GATE_CLIP and r["label"].endswith(GATE_SUFFIX)]
    grid = [r for r in rows if not r["label"].endswith(GATE_SUFFIX)]
    focal_keys = {(s.clip_id, c.label(s.mask_sources[0], s))
                  for s in specs if s.clip_id in FOCAL_CLIPS
                  for c in conditions(s, s.mask_sources[0], s.loader in {"synthetic", "ycbv"})
                  if c.method == "pnp" and c.depth == "depthpro"
                  and c.intrinsics == ("estimated" if s.loader == "davis" else "dataset")}
    focal = [r for r in grid if r["method"] == "pnp" and (r["clip"], r["label"]) in focal_keys]
    sections = [
        "# Experiment 3 tables",
        "Empty metrics indicate a missing run or an unavailable measurement. Raycast timing uses "
        "frames where PnP rendered its model. Replay is wrapping only with cached masks, using "
        "three repeats.",
        "## R20 development gate", markdown_table(gate, EXP3_COLUMNS),
        "## Focal sensitivity (−20%, nominal, +20%)",
        markdown_table(focal, ["clip", "label", "slip.median", "coverage.mean", "lost_frac",
                               "pose.rot_deg_p95", "raycast_p50_ms", "run_dir"]),
        "## Experiment 1 vs Experiment 3",
        "Both experiments use the same ground-truth masks and landmarks. Exp 3 uses plain PnP with "
        "Depth Pro and dataset intrinsics. Frame 0 is excluded. The slip column takes the median "
        "of per-frame landmark medians where available, and coverage is averaged over all frames "
        "in the matching motion window.",
        comparison(root, grid),
        "## Failure examples",
        "Runs with lost frames, ordered by lost-frame fraction. Per-frame diagnostics and ranked "
        "failure PNGs are in each run directory.",
        markdown_table(sorted(failures, key=lambda r: r["lost_frac"], reverse=True)[:10],
                       ["clip", "method", "label", "lost_frac", "first_lost", "lost_through_end_from", "run_dir"]),
        "## Full matrix", markdown_table(grid, columns or EXP3_COLUMNS),
    ]
    return "\n\n".join(sections) + "\n", len(rows)


def exp4_report(root: Path) -> tuple[str, int]:
    """Plan-format Experiment 4 tables, including Q17 coverage and ICP diagnostics."""
    from wrap3d.runner.matrix import EVAL_MATRIX

    from run_exp3 import Condition as Exp3Condition
    from run_exp4 import (BEST_RIGID_ESTIMATOR, ICP_GRAD_THRESH, NORMAL_RADIUS_VOXELS,
                          Condition as Exp4Condition, _expected_full_run_count,
                          _latest_full_offline_manifest, _latest_full_replay_manifest,
                          comparison_slots, exp4_conditions)

    replay_manifests = sorted((Path(root) / "exp4").glob("manifest_replay_*.json"))
    _, selection_manifest = _latest_full_offline_manifest(root)
    replay_manifest = None
    replay_manifest_path = None
    latest_full_replay_attempt = None
    for path in reversed(replay_manifests):
        try:
            candidate = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if (candidate.get("clips_filter")
                or candidate.get("n_expected") != _expected_full_run_count()):
            continue
        latest_full_replay_attempt = (path, candidate)
        break
    complete_replay = _latest_full_replay_manifest(
        root, selection_manifest["best_rigid_estimator"])
    if complete_replay is not None:
        replay_manifest_path, replay_manifest = complete_replay
    filtered_replay_exists = False
    for path in replay_manifests:
        try:
            if json.loads(path.read_text()).get("clips_filter"):
                filtered_replay_exists = True
                break
        except (OSError, json.JSONDecodeError):
            continue
    best_rigid = ((selection_manifest or {}).get("best_rigid_estimator")
                  or BEST_RIGID_ESTIMATOR)
    rigid_selection = (selection_manifest or {}).get("rigid_estimator_selection") or {}

    specs = EVAL_MATRIX["exp4"]
    conditions = exp4_conditions(best_rigid)
    expected_pnp, expected_icp = [], []
    for spec in specs:
        if spec.skip_reason:
            continue
        K = "dataset" if spec.loader in {"synthetic", "kubric", "ycbv"} else "estimated"
        for mask in spec.mask_sources:
            pnp_label = Exp3Condition("pnp", "depthpro", K).label(mask, spec)
            expected_pnp.append((spec.clip_id, "pnp", pnp_label))
            for condition in conditions:
                label = condition.label(mask, spec, K, ICP_GRAD_THRESH, NORMAL_RADIUS_VOXELS)
                expected_icp.append((spec.clip_id, condition.method, label))
    expected_pnp = list(dict.fromkeys(expected_pnp))
    expected_icp = list(dict.fromkeys(expected_icp))

    # A pre-Q23 pass may have executed p2plane follow-ups before the measured
    # best-rigid selection changed. Preserve those artifacts as explicitly
    # superseded evidence, without admitting them to the selected-method tables.
    superseded_conditions = []
    for raw in rigid_selection.get("superseded_followups", []):
        try:
            superseded_conditions.append(Exp4Condition(
                estimator=raw["estimator"], target=raw["target"], init=raw["init"],
                geometry=raw["geometry"], depth_source=raw["depth_source"],
                mapping=raw["mapping"]))
        except (KeyError, TypeError):
            continue
    expected_superseded = []
    for spec in specs:
        if spec.skip_reason:
            continue
        K = "dataset" if spec.loader in {"synthetic", "kubric", "ycbv"} else "estimated"
        for mask in spec.mask_sources:
            for condition in superseded_conditions:
                label = condition.label(mask, spec, K, ICP_GRAD_THRESH, NORMAL_RADIUS_VOXELS)
                expected_superseded.append((spec.clip_id, condition.method, label))
    expected_superseded = list(dict.fromkeys(expected_superseded))

    pnp_keys = set(expected_pnp)
    pnp_rows = [r for r in collect_runs("exp3", root, expected=expected_pnp)
                if (r.get("clip"), r.get("method"), r.get("label")) in pnp_keys]
    # Exclude the tuning labels left in exp4 by any earlier runner version.
    icp_keys = set(expected_icp)
    icp_rows = [r for r in collect_runs("exp4", root, expected=expected_icp)
                if (r.get("clip"), r.get("method"), r.get("label")) in icp_keys
                and r.get("method", "").startswith("icp_")
                and not r.get("label", "").startswith("tuning /")]
    superseded_keys = set(expected_superseded)
    superseded_found = [r for r in collect_runs("exp4", root, expected=expected_superseded)
                        if (r.get("clip"), r.get("method"), r.get("label")) in superseded_keys
                        and r.get("method", "").startswith("icp_")]
    superseded_by_key = {(r["clip"], r["method"], r["label"]): r
                         for r in superseded_found}
    superseded_rows = []
    for key in expected_superseded:
        row = superseded_by_key.get(key)
        superseded_rows.append({
            "clip": key[0], "method": key[1],
            "config": key[2].split(" / ICP source=", 1)[-1],
            "status": ("superseded run found" if row and row.get("run_dir")
                       else "expected superseded run missing"),
            "run_id": Path(row["run_dir"]).name if row and row.get("run_dir") else None,
            "run_dir": row.get("run_dir") if row else None,
        })
    allowed_icp_replays = {
        (ref["clip"], ref["method"], ref["label"]): ref["run_id"]
        for ref in (replay_manifest or {}).get("replay_run_refs", [])
        if all(k in ref for k in ("clip", "method", "label", "run_id"))
    }
    replay_paths = {
        **_replay_paths(root, "exp3", expected_pnp),
        **_replay_paths(root, "exp4", expected_icp,
                        allowed_run_ids=allowed_icp_replays),
    }

    def decorate(row: dict) -> dict:
        row = dict(row)
        row["run_id"] = Path(row["run_dir"]).name if row.get("run_dir") else None
        key = (row.get("clip"), row.get("method"), row.get("label"))
        replay = replay_paths.get(key)
        replay_doc = replay.get("doc") if replay else None
        row["replay.run_id"] = replay.get("run_id") if replay else None
        row["replay.run_dir"] = replay.get("run_dir") if replay else None
        for key_name, doc_name in (("replay.fps", "fps"),
                                   ("replay.latency_p50_ms", "latency_p50_ms"),
                                   ("replay.latency_p95_ms", "latency_p95_ms"),
                                   ("replay.startup_ms", "startup_ms"),
                                   ("replay.device", "device"),
                                   ("replay.precision", "precision"),
                                   ("replay.runtime_cost_model", "runtime_cost_model"),
                                   ("replay.depth_inference_timing", "depth_inference_timing")):
            row[key_name] = replay_doc.get(doc_name) if replay_doc else None
        return row

    all_rows = [decorate(r) for r in pnp_rows + icp_rows]
    all_rows.sort(key=lambda r: (r.get("clip", ""), r.get("method", ""), r.get("label", "")))
    diagnostics = [_diagnostic_summary(r) for r in icp_rows if r.get("run_dir")]
    diagnostics = [r for r in diagnostics if r]

    by_key = {(r["clip"], r["method"], r["label"]): r for r in icp_rows}
    fixed = next(c for c in conditions if c.estimator == best_rigid
                 and c.geometry == "fixed" and c.mapping == "projection"
                 and c.depth_source == "dav2_rel_small")
    refreshed = next(c for c in conditions if c.estimator == best_rigid
                     and c.geometry == "refreshed" and c.mapping == "projection"
                     and c.depth_source == "dav2_rel_small")
    refresh_rows = []
    for spec in specs:
        if spec.skip_reason:
            continue
        K = "dataset" if spec.loader in {"synthetic", "kubric", "ycbv"} else "estimated"
        for mask in spec.mask_sources:
            label_fixed = fixed.label(mask, spec, K, ICP_GRAD_THRESH, NORMAL_RADIUS_VOXELS)
            label_refresh = refreshed.label(mask, spec, K, ICP_GRAD_THRESH, NORMAL_RADIUS_VOXELS)
            a = by_key.get((spec.clip_id, fixed.method, label_fixed))
            b = by_key.get((spec.clip_id, refreshed.method, label_refresh))
            if a is None and b is None:
                continue
            refresh_rows.append({
                "clip": spec.clip_id, "mask": mask, "landmarks": spec.landmark_source,
                "fixed_coverage": (a or {}).get("coverage.mean"),
                "fixed_coverage_gt": (a or {}).get("coverage_gt.mean"),
                "fixed_lost_frac": (a or {}).get("lost_frac"),
                "fixed_run_id": Path(a["run_dir"]).name if a and a.get("run_dir") else None,
                "refreshed_coverage": (b or {}).get("coverage.mean"),
                "refreshed_coverage_gt": (b or {}).get("coverage_gt.mean"),
                "refreshed_lost_frac": (b or {}).get("lost_frac"),
                "refreshed_run_id": Path(b["run_dir"]).name if b and b.get("run_dir") else None,
            })

    recordings = [{"clip": s.clip_id, "status": "skipped", "reason": s.skip_reason}
                  for s in specs if s.skip_reason]
    if replay_manifest:
        replay_status = (
            f"The Exp4 ICP 3-repeat replay has a manifest ({replay_manifest_path}): "
            f"{replay_manifest.get('n_complete', 0)}/{replay_manifest.get('n_expected', 0)} "
            f"expected rows complete, {replay_manifest.get('n_ok', 0)} newly executed, "
            f"{replay_manifest.get('n_missing', 0)} missing, "
            f"{len(replay_manifest.get('errors', []))} errors; repeats="
            f"{replay_manifest.get('repeats')}. ICP replay clock adds historical DA-V2 inference "
            "time on cache hits; cache-miss inference is measured live after frame 0, and frame 0 "
            "inference is charged to startup. That startup value is method initialization plus "
            "frame-0 DA-V2 inference; the rest of frame-0 update is excluded. Cached depth reads "
            "remain inside update wall time. "
            "PnP replay baselines are separately "
            "reused from Exp3 and are identified by their own run IDs and paths."
        )
    else:
        if latest_full_replay_attempt:
            attempt_path, attempt = latest_full_replay_attempt
            replay_status = (
                f"The latest unfiltered replay attempt ({attempt_path}) is incomplete, uses an "
                "older timing protocol, or does not match the current Q23 selection: "
                f"{attempt.get('n_complete', 0)}/"
                f"{attempt.get('n_expected', 0)} expected rows complete, "
                f"{attempt.get('n_missing', 0)} missing, "
                f"{len(attempt.get('errors', []))} errors. No ICP replay values are included "
                "in the full-matrix table."
            )
        elif filtered_replay_exists:
            replay_status = (
                "No unfiltered full-matrix Exp4 ICP replay manifest is available. "
                "Clip-filtered replay artifacts are omitted from this table. A complete replay "
                "remains gated on the R19/Q16 idle-host check."
            )
        else:
            replay_status = (
                "No unfiltered full-matrix Exp4 ICP replay manifest is available; the replay "
                "remains gated on the R19/Q16 idle-host check. Any PnP values shown are the "
                "separately identified Exp3 baseline, not an Exp4 ICP timing run."
            )
    pnp_replay_provenance = (
        "PnP timing caveat (R26): 23 of the 29 reused Exp3 replay records came from the "
        "unverified overnight pass; six came from the verified resume. The overnight PnP "
        "latencies are retained for context and must not be treated as idle-host evidence."
    )
    columns = EXP4_METRIC_COLUMNS + [
        "replay.fps", "replay.latency_p95_ms", "replay.runtime_cost_model",
        "replay.depth_inference_timing", "replay.run_id", "replay.run_dir", "run_dir",
    ]
    diag_columns = [
        "clip", "method", "run_id", "n_frames", "lost_frames",
        "scale_median", "scale_p95", "overlap_median", "overlap_p95",
        "fitness_median", "fitness_p95", "rmse_median", "rmse_p95",
        "n_corr_median", "n_corr_p95", "depth_ms_median", "depth_ms_p95",
        "cloud_ms_median", "normals_ms_median", "icp_ms_median", "kalman_ms_median",
        "pnp_disagreement_deg_median", "pnp_disagreement_deg_p95",
    ]
    sections = [
        "## Q17 comparison slots",
        "The 17 comparison slots share runs; the table lists the deduplicated ICP set.",
        markdown_table(comparison_slots(best_rigid),
                       ["comparison", "slot", "method", "source"]),
        "## Best rigid estimator selection (Q23)",
        f"Selected: {best_rigid}. The rule is: {rigid_selection.get('rule', 'selection manifest not available yet')}.",
        markdown_table(rigid_selection.get("ranked", []), [
            "estimator", "n_clips", "expected_dense_clips",
            "median_symmetry_aware_rotation_p95_deg", "median_translation_frac",
            "median_lost_frac"]),
        "## Pose, geometry stability, and replay summary",
        replay_status,
        pnp_replay_provenance,
        markdown_table(all_rows, columns),
        "## Superseded pre-selection follow-up runs",
        "These older p2plane follow-ups were run before Q23 selected the rigid estimator. "
        "They are listed for provenance and are excluded from the selected-method comparison tables.",
        markdown_table(superseded_rows,
                       ["clip", "method", "config", "status", "run_id", "run_dir"]),
        "## Refreshed projection coverage on DA-V2 rows",
        "This matched table checks both rendered coverage and dense-GT coverage for the "
        "best-rigid projection comparison. A missing row means its run is absent; it is not "
        "filled from the other geometry.",
        markdown_table(refresh_rows, [
            "clip", "mask", "landmarks", "fixed_coverage", "fixed_coverage_gt",
            "fixed_lost_frac", "fixed_run_id", "refreshed_coverage", "refreshed_coverage_gt",
            "refreshed_lost_frac", "refreshed_run_id"]),
        "## ICP diagnostics and stage timing",
        "Per-frame values exclude frame 0 for registration statistics. depth_ms is the "
        "DepthResult inference time stored with that frame's cached DA-V2 prediction, not "
        "the frame-cache lookup time. Stage times are cloud construction, normal estimation, "
        "registration, and (where enabled) Kalman update/re-solve.",
        markdown_table(diagnostics, diag_columns),
        "## Skipped recording rows",
        markdown_table(recordings, ["clip", "status", "reason"]),
        "## Interpretation notes",
        "- Frame 0 is the identity pose for both PnP and ICP. B1 aligns the DA-V2 frame-0 "
        "prediction to Depth Pro on the eroded frame-0 mask; any residual between those two "
        "fits therefore first appears as a frame-0-to-frame-1 offset, because frame 0 itself "
        "does not run ICP.",
        "- On dav2_* rows, RunConfig.depth_source=depthpro deliberately seeds the fixed "
        "reference mesh and any PnP initializer. IcpMethod.depth_source is the DA-V2 source "
        "listed in the run label. It must not be rescaled a second time after B1's frame-depth "
        "provider has put it in frame-0 Depth Pro units at K.",
        "- The report includes symmetric-axis twist and swing, ordinary pose error, geometry "
        "stability, scale, overlap, correspondences, fitness/RMSE, and stage timing. TMT mug "
        "rows have landmark slip but no dense pose ground truth, so pose and twist fields are blank.",
        "- Depth-source/VDA decision: compare the rel and metric rows' geometry stability, "
        "lost frames, landmark slip, and ICP diagnostics. VDA is not run unless those rows "
        "show that temporal depth jitter limits the result; if that evidence appears, the "
        "controller must request the Q20 download approval before adding VDA.",
    ]
    return "\n\n".join(sections) + "\n", len(all_rows)


def exp5_report(root: Path) -> tuple[str, int]:
    """Experiment 5 report table with memory, recovery, UV and timing metrics."""
    from run_exp5 import FROZEN_TRIGGER_PARAMETERS, _expected_keys, _expected_specs
    from wrap3d.runner.matrix import EVAL_MATRIX

    specs = _expected_specs(dev=False)
    expected = set(_expected_keys(specs))
    rows = [
        row for row in collect_runs("exp5", root, expected=sorted(expected))
        if (row.get("clip"), row.get("method"), row.get("label")) in expected
    ]
    enriched = []
    for row in rows:
        row = dict(row)
        run_dir = Path(row.get("run_dir") or "")
        frame_path = run_dir / "per_frame.jsonl"
        if frame_path.is_file():
            frames = [json.loads(line) for line in frame_path.read_text().splitlines()]
            row["update_count"] = sum(
                "keyframe_update_started" in f.get("events", []) for f in frames)
            row["integrated_update_frames"] = sum(
                any(str(e).startswith("async_integrated:") for e in f.get("events", []))
                for f in frames)
        enriched.append(row)
    manifests = sorted((root / "exp5").glob("manifest_*.json"), reverse=True)
    expected_match_count = len({(clip, label) for clip, method, label in expected
                                if method.startswith("memory_keyframes_triggered")})
    expected_match_keys = {(clip, label) for clip, method, label in expected
                           if method.startswith("memory_keyframes_triggered")}
    manifest = None
    manifest_path = None
    for path in manifests:
        try:
            candidate = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if candidate.get("trigger_parameters") != FROZEN_TRIGGER_PARAMETERS:
            continue
        matches = [r for r in candidate.get("runs", []) if r.get("mode") == "matched_budget"]
        if not matches or candidate.get("mode") not in {"quality", "all"}:
            continue
        match_keys = {(r.get("clip"), r.get("label", "")) for r in matches}
        if (not candidate.get("clips_filter") and candidate.get("n_missing") == 0
                and candidate.get("n_expected") == len(expected)
                and candidate.get("n_complete") == len(expected)
                and len(matches) == expected_match_count
                and match_keys == expected_match_keys):
            manifest = candidate
            manifest_path = path
            break
    matched_rows = []
    unrun_rows = []
    mismatch_rows = []
    if manifest:
        matched_runs = [r for r in manifest.get("runs", [])
                        if r.get("mode") == "matched_budget"]
        matched_keys = sorted({(r.get("clip"), r.get("method"), r.get("label", ""))
                               for r in matched_runs if r.get("run_dir")})
        matched_quality = collect_runs("exp5", root, expected=matched_keys)
        matched_lookup = {(r.get("clip"), r.get("method"), r.get("label")): r
                          for r in matched_quality}
        for record in matched_runs:
            key = (record.get("clip"), record.get("method"), record.get("label", ""))
            row = dict(matched_lookup.get(key, {}))
            recorded_dir = Path(record.get("run_dir") or "")
            actual_dir = Path(row.get("run_dir") or "")
            if (record.get("run_dir") and record.get("run_id")
                    and (not actual_dir.is_dir()
                         or actual_dir.resolve() != recorded_dir.resolve()
                         or actual_dir.name != record.get("run_id"))):
                row = {"clip": key[0], "method": key[1], "label": key[2],
                       "run_dir": "", "manifest_run_mismatch": True}
            row.update({
                "matched_n": record.get("matched_n"),
                "status": ("manifest_run_mismatch" if row.get("manifest_run_mismatch")
                           else record.get("status", "complete")),
                "triggered_run_id": record.get("triggered_run_id"),
                "matched_run_id": record.get("run_id"),
                "triggered_budget_ms_per_100": record.get("triggered_budget_ms_per_100"),
                "matched_budget_ms_per_100": record.get("matched_budget_ms_per_100"),
                "budget_delta_pct": record.get("budget_delta_pct"),
                "reason": record.get("reason", ""),
            })
            matched_rows.append(row)
        unrun_rows = [
            {"clip": r.get("clip"), "method": r.get("method"),
             "matched_n": r.get("matched_n"), "mode": r.get("mode"),
             "reason": r.get("reason")}
            for r in manifest.get("unrun", [])
        ]
        mismatch_rows = manifest.get("mismatches", [])
    sections = [
        "# Experiment 5 tables",
        "This table combines offline quality runs with three-repeat real-time records. "
        "`coverage` is valid object-coordinate coverage; `coverage_uv` is coverage on the "
        "original frame-0 surface, where projection UV remains defined. `update_count` counts "
        "launched depth/keyframe jobs; integrated frames are reported separately.",
        f"Frozen trigger parameters: `{json.dumps(FROZEN_TRIGGER_PARAMETERS, sort_keys=True)}`. "
        + (f"Matched-budget details use `{manifest_path.name}`."
           if manifest_path else "No full matched-budget manifest matches this trigger configuration yet."),
        markdown_table(enriched, EXP5_COLUMNS),
        "## Skipped recording rows",
        markdown_table([{"clip": s.clip_id, "status": "not run", "reason": s.skip_reason}
                        for s in EVAL_MATRIX["exp5"] if s.skip_reason],
                       ["clip", "status", "reason"]),
        "## Missing core conditions",
        markdown_table([r for r in enriched if not r.get("run_dir")],
                       ["clip", "method", "label"]),
        "## Budget-matched schedules",
        markdown_table(matched_rows,
                       ["clip", "method", "matched_n", "status", "budget_delta_pct",
                        "triggered_budget_ms_per_100", "matched_budget_ms_per_100",
                        "slip.median", "slip.p95", "slip_uv_secondary.median",
                        "coverage.mean", "coverage_uv.mean", "reappearance.recovery_frames_median",
                        "realtime.fps", "realtime.latency_p95_ms", "triggered_run_id",
                        "matched_run_id", "run_dir", "reason"]),
        "## Budget mismatches",
        markdown_table(mismatch_rows,
                       ["clip", "method", "matched_n", "budget_delta_pct",
                        "triggered_budget_ms_per_100", "matched_budget_ms_per_100"]),
        "## Matched conditions left unrun",
        markdown_table(unrun_rows, ["clip", "method", "matched_n", "mode", "reason"]),
    ]
    return "\n\n".join(sections) + "\n", len(rows)


def _finite_median(values: list) -> float | None:
    clean = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(number):
            clean.append(number)
    return float(statistics.median(clean)) if clean else None


def _exp6_ba_summary(run_dir: Path) -> dict:
    path = run_dir / "per_frame.jsonl"
    if not path.is_file():
        return {"ba_updates": None}
    diagnostics, updates = [], 0
    for line in path.read_text().splitlines():
        try:
            frame = json.loads(line)
        except json.JSONDecodeError:
            continue
        events = frame.get("events") or []
        updates += sum(str(event).startswith("async_integrated:bundle@") for event in events)
        ba = (frame.get("diagnostics") or {}).get("ba")
        if isinstance(ba, dict):
            diagnostics.append(ba)
    return {
        "ba_updates": updates,
        "heldout_reproj_before_px.median": _finite_median(
            [d.get("heldout_before_px") for d in diagnostics]),
        "heldout_reproj_after_px.median": _finite_median(
            [d.get("heldout_after_px") for d in diagnostics]),
        "ba_solver_ms.median": _finite_median([d.get("solver_ms") for d in diagnostics]),
    }


def exp6_report(root: Path) -> tuple[str, int]:
    """Q17 full quality matrix, measured/derived timing provenance and offline references."""
    import importlib.util
    import sys
    from wrap3d.runner.matrix import EVAL_MATRIX

    runner_path = Path(__file__).with_name("run_exp6.py")
    runner_spec = importlib.util.spec_from_file_location("wrap3d_exp6_report_runner", runner_path)
    if runner_spec is None or runner_spec.loader is None:
        raise RuntimeError(f"cannot import Experiment 6 runner at {runner_path}")
    runner = importlib.util.module_from_spec(runner_spec)
    sys.modules[runner_spec.name] = runner
    runner_spec.loader.exec_module(runner)
    _label, quality_conditions = runner._label, runner.quality_conditions

    specs = EVAL_MATRIX["exp6"]
    conditions = quality_conditions()
    expected = []
    for spec in specs:
        if spec.skip_reason:
            continue
        intrinsics = "dataset" if spec.loader in {"synthetic", "kubric", "ycbv"} else "estimated"
        for mask in spec.mask_sources:
            label = _label(mask, spec, intrinsics)
            expected.extend((spec.clip_id, condition.method_name, label)
                            for condition in conditions)
    rows = [row for row in collect_runs("exp6", root, expected=expected)
            if (row.get("clip"), row.get("method"), row.get("label")) in set(expected)]

    provenance = {}
    manifests = sorted((Path(root) / "exp6").glob("manifest_*.json"))
    for path in manifests:
        try:
            manifest = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for record in manifest.get("runs", []):
            key = (record.get("clip"), record.get("method"), record.get("label", ""))
            current = provenance.setdefault(key, {})
            if record.get("timing_status") == "complete":
                current["timing_status"] = "complete"
            if record.get("quality_status") == "complete":
                current.update(nominal_kind=record.get("nominal_kind"),
                               nominal_source=record.get("nominal_source"),
                               nfev_budget=record.get("nfev_budget"),
                               nfev_kind=record.get("nfev_kind"),
                               nfev_source_run_id=record.get("nfev_source_run_id"),
                               quality_run_id=record.get("quality_run_id"))

    condition_by_name = {condition.method_name: condition for condition in conditions}
    enriched = []
    for original in rows:
        row = dict(original)
        key = (row.get("clip"), row.get("method"), row.get("label", ""))
        condition = condition_by_name.get(row.get("method"))
        info = provenance.get(key, {})
        row.update(condition=condition.condition if condition else "unknown",
                   nominal_kind=info.get("nominal_kind"),
                   nominal_source=info.get("nominal_source"))
        # Q27 budget provenance: the displayed run's own run.json first; the manifest
        # only fills keys the run did not record.
        params = {}
        if row.get("run_dir"):
            try:
                params = json.loads((Path(row["run_dir"]) / "run.json").read_text()).get(
                    "method_params") or {}
            except (OSError, json.JSONDecodeError):
                params = {}
        for key in ("nfev_budget", "nfev_kind", "nfev_source_run_id"):
            row[key] = params[key] if params.get(key) is not None else info.get(key)
        row.update(_exp6_ba_summary(Path(row["run_dir"])) if row.get("run_dir") else {})
        row["run_id"] = Path(row["run_dir"]).name if row.get("run_dir") else None
        enriched.append(row)

    # Only references built from a displayed (current-protocol) `none` run; references
    # from superseded protocol runs stay on disk but are not reported.
    shown_run_ids = {row["run_id"] for row in enriched if row.get("run_id")}
    offline_rows = []
    for run_path in sorted((Path(root) / "exp6").glob("*/ba_offline_reference/*")):
        try:
            run = json.loads((run_path / "run.json").read_text())
            metrics = json.loads((run_path / "metrics.json").read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if run.get("status") != "complete" or run.get("source_run_id") not in shown_run_ids:
            continue
        source = run.get("source_run")
        source_mask = None
        try:
            source_mask = json.loads((Path(source) / "run.json").read_text()).get("mask_source")
        except (OSError, json.JSONDecodeError, TypeError):
            pass
        offline_rows.append({
            "clip": run.get("clip_id"), "method": "ba_offline_reference",
            "label": f"offline reference, not live / mask={source_mask or 'unknown'}",
            "source_run_id": run.get("source_run_id"), "run_id": run_path.name,
            "heldout_reproj_px": metrics.get("heldout_reproj_px"),
            "solver_ms": metrics.get("solver_ms"), "n_poses": metrics.get("n_poses"),
            "n_points": metrics.get("n_points"), "run_dir": str(run_path),
        })

    recording_skips = [{"clip": spec.clip_id, "status": "not run", "reason": spec.skip_reason}
                       for spec in specs if spec.skip_reason]
    summaries = []
    for path in sorted((Path(root) / "exp6").glob("manifest_*.json"), reverse=True):
        try:
            manifest = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        summaries.append({"manifest": path.name, "protocol": manifest.get("protocol"),
                          "mode": manifest.get("mode"),
                          "n_complete_timing": manifest.get("n_complete_timing"),
                          "n_complete_quality": manifest.get("n_complete_quality"),
                          "n_errors": manifest.get("n_errors"),
                          "n_skipped": len(manifest.get("skipped", [])),
                          "n_timing_skips": len(manifest.get("timing_skips", []))})

    sections = [
        "# Experiment 6 tables",
        f"The quality matrix has {len(conditions)} configurations per clip and mask input. "
        "Realtime timing is measured for the seven Q17 conditions; other rows identify the "
        "measured source whose nominal job durations were borrowed. Quality runs replace the "
        "wall-clock solver cap with a deterministic evaluation budget (`nfev_budget`, Q27) "
        "calibrated from the same source; `nfev_kind` says measured, derived or unavailable "
        "(spec default). Blank cells mean no "
        "corresponding run metric was recorded. The optical-center rotation is included as a "
        "degenerate-motion control.",
        markdown_table(summaries, ["manifest", "protocol", "mode", "n_complete_timing",
                                   "n_complete_quality", "n_errors", "n_skipped",
                                   "n_timing_skips"]),
        "## Online quality and timing",
        markdown_table(enriched, EXP6_COLUMNS),
        "## Full-clip offline references",
        "These post-hoc joint BA rows are separate from live tracking and are labelled as such.",
        markdown_table(offline_rows, ["clip", "method", "label", "source_run_id", "run_id",
                                      "heldout_reproj_px", "solver_ms", "n_poses", "n_points",
                                      "run_dir"]),
        "## Skipped recording rows",
        markdown_table(recording_skips, ["clip", "status", "reason"]),
        "## Timing provenance",
        "A `measured` nominal comes from that method's three-repeat thread-worker run. "
        "A `derived` nominal is borrowed from the matching W=5, every=1 timing row at the "
        "same cap (joint rows use w_d=0). If timing was unavailable, DeferredWorker's default "
        "five-frame delay was used and the row is marked `unavailable`; it is not presented as "
        "measured latency evidence.",
    ]
    return "\n\n".join(sections) + "\n", len(enriched)


LAYER1_OUTPUTS = Path(__file__).resolve().parents[2] / "realtime_tracking" / "outputs"
EXP8_COLUMNS = [
    "clip", "mode", "nominal_kind", "nominal_segmentation_ms", "realtime.fps",
    "realtime.latency_p50_ms", "realtime.latency_p95_ms", "realtime.startup_ms",
    "realtime.budget_ms_per_100", "realtime.n_frames_processed", "jandf.JF", "jandf.J",
    "jandf.F", "jandf_valid_region.JF", "slip.median", "slip.p95", "coverage.mean", "coverage_gt.mean", "lost_frac",
    "pose.rot_deg_median", "pose.rot_deg_p95", "pose.trans_frac_median",
    "occlusion_error.max_run", "occlusion_error.total_frames", "realtime.peak_rss_mb",
    "realtime.peak_mps_driver_mb", "quality_run_id", "timing_run_id",
]
EXP8_CALL_COLUMNS = [
    "clip", "split", "mode", "sam3.sync", "sam3.job", "edgetam.sync", "edgetam.job",
    "jobs.submitted", "jobs.discarded", "jobs.skipped_pending", "late.integrated",
    "late.discarded", "reinits", "reinit_failures", "reinit_skipped_min_gap",
    "realtime.sam3.sync", "realtime.edgetam.sync", "realtime.edgetam.job",
    "realtime.jobs.discarded", "realtime.reinits",
]


def _load_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError, TypeError):
        return None


def _exp8_runner():
    import importlib.util
    import sys

    runner_path = Path(__file__).with_name("run_exp8.py")
    spec = importlib.util.spec_from_file_location("wrap3d_exp8_report_runner", runner_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import Experiment 8 runner at {runner_path}")
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)
    return runner


def _exp8_selected_manifest(root: Path, runner, split: str) -> tuple[Path, dict] | None:
    """Newest complete, unfiltered, non-smoke ``--all`` manifest of this split and protocol."""
    for path in sorted((Path(root) / "exp8").glob("manifest_*.json"), reverse=True):
        doc = _load_json(path)
        if not doc or doc.get("protocol") != runner.PROTOCOL or doc.get("smoke"):
            continue
        if (doc.get("split") != split or doc.get("clips_filter") or doc.get("mode") != "all"
                or doc.get("n_errors") or not doc.get("runs")):
            continue
        if all(r.get("timing_status") == "complete" and r.get("quality_status") == "complete"
               for r in doc["runs"]):
            return path, doc
    return None


def _exp8_latest_dir(root: Path, clip: str, method: str, label: str, filename: str,
                     repeats: int | None = None) -> Path | None:
    """Fallback without a complete manifest: newest run of this exact label."""
    folder = Path(root) / "exp8" / clip.replace("/", "__") / method
    for run_dir in sorted((p for p in folder.glob("*") if p.is_dir()),
                          key=lambda p: p.name, reverse=True):
        doc = _load_json(run_dir / filename)
        if not doc or (doc.get("config") or {}).get("label") != label:
            continue
        if filename == "run.json" and (doc.get("status") != "complete"
                                       or not (run_dir / "metrics.json").is_file()):
            continue
        if repeats is not None and doc.get("repeats") != repeats:
            continue
        return run_dir
    return None


def _counts(summary: dict | None, prefix: str = "") -> dict:
    summary = summary or {}
    calls = summary.get("calls") or {}
    jobs = summary.get("jobs") or {}
    late = summary.get("late_masks") or {}
    reinits = summary.get("reinits") or {}
    out = {f"{prefix}sam3.sync": (calls.get("sam3") or {}).get("sync"),
           f"{prefix}sam3.job": (calls.get("sam3") or {}).get("job"),
           f"{prefix}edgetam.sync": (calls.get("edgetam") or {}).get("sync"),
           f"{prefix}edgetam.job": (calls.get("edgetam") or {}).get("job"),
           f"{prefix}jobs.submitted": jobs.get("submitted"),
           f"{prefix}jobs.discarded": jobs.get("discarded"),
           f"{prefix}jobs.skipped_pending": jobs.get("skipped_pending"),
           f"{prefix}late.integrated": late.get("integrated"),
           f"{prefix}late.discarded": (sum(int(late.get(k) or 0) for k in (
               "stale_generation", "superseded", "too_old", "errors")) if late else None),
           f"{prefix}reinits": (", ".join(f"{k}:{v}" for k, v in sorted(reinits.items()))
                                if reinits else ("0" if summary else None)),
           f"{prefix}reinit_failures": summary.get("reinit_failures"),
           f"{prefix}reinit_skipped_min_gap": summary.get("reinit_skipped_min_gap")}
    return out


def _median_counts(summaries: list[dict]) -> dict:
    """Median over realtime repeats of each numeric call count; re-init totals summed per source."""
    per = [_counts(s, "realtime.") for s in summaries if s]
    if not per:
        return {}
    out = {}
    for key in per[0]:
        if key == "realtime.reinits":
            continue
        out[key] = _finite_median([p.get(key) for p in per])
    totals = [sum((s.get("reinits") or {}).values()) for s in summaries if s]
    out["realtime.reinits"] = _finite_median(totals)
    return out


def _exp8_row(record: dict, runner, split: str | None = None) -> dict:
    row = {"clip": record.get("clip"), "split": split, "mode": record.get("mode"),
           "method": record.get("method"), "label": record.get("label"),
           "nominal_kind": record.get("nominal_kind"),
           "nominal_segmentation_ms": (record.get("nominal_ms") or {}).get("segmentation")}
    warnings = []
    quality_dir = record.get("quality_run_dir")
    if quality_dir:
        metrics = _load_json(Path(quality_dir) / "metrics.json")
        run = _load_json(Path(quality_dir) / "run.json")
        if metrics is None or run is None:
            warnings.append(f"quality run `{quality_dir}` is missing or unreadable")
        metrics, run = metrics or {}, run or {}
        row.update(_flatten_metrics(metrics))
        row["quality_run_id"] = Path(quality_dir).name
        row.update(_counts((run.get("mask_policy") or {}).get("summary")))
        if row.get("nominal_kind") is None:
            nominal = (run.get("config") or {}).get("nominal_ms") or {}
            row["nominal_segmentation_ms"] = nominal.get("segmentation")
            stamped = (run.get("exp8_nominal") or {}).get("nominal_kind")
            if stamped:                                 # persisted by run_exp8 (M2)
                row["nominal_kind"] = stamped
            elif not str(record.get("mode", "")).startswith("silhouette_plus_"):
                row["nominal_kind"] = runner.NO_JOBS_NOMINAL
            else:                                       # never claim "measured" unrecorded
                row["nominal_kind"] = ("inferred: nominal present, kind not recorded"
                                       if nominal.get("segmentation") is not None
                                       else "inferred: no nominal (5-frame delay)")
    timing_dir = record.get("timing_run_dir")
    if timing_dir:
        doc = _load_json(Path(timing_dir) / "realtime.json")
        if doc is None:
            warnings.append(f"timing run `{timing_dir}` is missing or unreadable")
        doc = doc or {}
        for key in ("fps", "latency_p50_ms", "latency_p95_ms", "startup_ms",
                    "budget_ms_per_100", "device", "precision"):
            row[f"realtime.{key}"] = doc.get(key)
        # the top-level n_frames_processed is repeat 0's: take the median like the rest
        per_repeat = doc.get("per_repeat") or []
        row["realtime.n_frames_processed"] = (
            _finite_median([r.get("n_frames_processed") for r in per_repeat])
            if per_repeat else doc.get("n_frames_processed"))
        memory = doc.get("memory") or {}
        row["realtime.peak_rss_mb"] = memory.get("peak_rss_mb")
        row["realtime.peak_mps_driver_mb"] = memory.get("peak_mps_driver_mb")
        row["timing_run_id"] = Path(timing_dir).name
        row.update(_median_counts((doc.get("mask_policy") or {}).get("per_repeat") or []))
    if warnings:
        row["warning"] = "; ".join(warnings)
    return row


def _flatten_metrics(metrics: dict) -> dict:
    out = {}
    for key, value in metrics.items():
        if isinstance(value, dict):
            out.update({f"{key}.{k}": v for k, v in value.items() if not isinstance(v, dict)})
        else:
            out[key] = value
    return out


def _exp8_split_rows(root: Path, runner, split: str) -> tuple[list[dict], str]:
    """Rows for one split: the selected manifest's runs, else the newest run per label."""
    selected = _exp8_selected_manifest(root, runner, split)
    if selected is not None:
        path, manifest = selected
        models = manifest.get("models") or {}
        ids = ", ".join(f"`{v.get('id')}@{v.get('revision')}`"
                        for _, v in sorted((models.get("sources") or {}).items())
                        if isinstance(v, dict)) or "unrecorded"
        if models.get("loaded") is False:
            model_text = (f"no model was loaded in that invocation (every run reused); "
                          f"models {ids}")
        else:
            model_text = (f"models {ids}, precision "
                          f"`{json.dumps(models.get('precision'))}` on "
                          f"`{models.get('device')}`")
        return ([_exp8_row(r, runner, split) for r in manifest["runs"]],
                f"Rows are pinned to `{path.name}` (newest complete, unfiltered `--all` "
                f"manifest of the {split} split, protocol `{runner.PROTOCOL}`; {model_text}; "
                f"SAM 3 in live loop: {models.get('sam3_in_live_loop')}; git "
                f"`{manifest.get('git_commit')}`, tracked files dirty: "
                f"{manifest.get('git_tracked_dirty')}).")
    rows = []
    for spec in runner._matrix_specs([], dev=split == "dev"):
        if spec.skip_reason:
            continue
        for mode in runner.MODES:
            label = runner._label(spec, mode, runner._intrinsics(spec))
            record = {"clip": spec.clip_id, "mode": mode.name, "method": mode.method_name,
                      "label": label}
            q = _exp8_latest_dir(root, spec.clip_id, mode.method_name, label, "run.json")
            t = _exp8_latest_dir(root, spec.clip_id, mode.method_name, label,
                                 "realtime.json", repeats=runner.REPEATS)
            record.update(quality_run_dir=str(q) if q else None,
                          timing_run_dir=str(t) if t else None)
            rows.append(_exp8_row(record, runner, split))
    return rows, (f"No complete `--all` manifest of the {split} split with protocol "
                  f"`{runner.PROTOCOL}` yet: rows are the newest runs carrying each "
                  "condition's exact label (smoke runs are labelled differently and never "
                  "match); blank cells are conditions not run.")


def _layer1_rows(layer1_dir: Path, rows: list[dict]) -> tuple[list[dict], bool]:
    from wrap3d.data.davis import davis_clip_id

    ours = {r["clip"]: r for r in rows if r.get("mode") == "seg_every_frame"}
    out, overlap = [], False
    for path in sorted(Path(layer1_dir).glob("*/summary.json")):
        doc = _load_json(path) or {}
        mode_b = (doc.get("results") or {}).get("B")
        if not mode_b or doc.get("video") is None:
            continue
        clip = davis_clip_id(doc["video"], int(doc.get("object", 1)))
        if clip not in ours:
            continue
        overlap = True
        row = ours[clip]
        out.append({"clip": clip, "layer1_source": f"{path.parent.name}/summary.json",
                    "layer1_prompt": doc.get("prompt"), "layer1_device": doc.get("device"),
                    "layer1_JF": mode_b.get("J&F"), "ours_JF": row.get("jandf.JF"),
                    "layer1_fps": mode_b.get("fps"), "ours_fps": row.get("realtime.fps"),
                    "layer1_latency_p50_ms": mode_b.get("latency_p50_ms"),
                    "ours_latency_p50_ms": row.get("realtime.latency_p50_ms"),
                    "layer1_latency_p95_ms": mode_b.get("latency_p95_ms"),
                    "ours_latency_p95_ms": row.get("realtime.latency_p95_ms"),
                    "layer1_startup_ms": mode_b.get("startup_ms"),
                    "ours_startup_ms": row.get("realtime.startup_ms"),
                    "layer1_frames_shown": mode_b.get("frames_shown"),
                    "ours_frames_processed": row.get("realtime.n_frames_processed")})
    return out, overlap


def exp8_report(root: Path, layer1_dir: Path = LAYER1_OUTPUTS) -> tuple[str, int]:
    """Spec 8.8 tables: timing and quality per mode, segmentation calls, occlusion and the
    layer-1 mode B sanity check (read-only from ``realtime_tracking/outputs``)."""
    runner = _exp8_runner()
    from wrap3d.runner.matrix import EVAL_MATRIX

    evaluation, eval_note = _exp8_split_rows(root, runner, "eval")
    dev, dev_note = _exp8_split_rows(root, runner, "dev")
    summaries = []
    for path in sorted((Path(root) / "exp8").glob("manifest_*.json"), reverse=True):
        manifest = _load_json(path)
        if not manifest:
            continue
        summaries.append({"manifest": path.name, "protocol": manifest.get("protocol"),
                          "mode": manifest.get("mode"), "split": manifest.get("split"),
                          "smoke": manifest.get("smoke"),
                          "clips_filter": " ".join(manifest.get("clips_filter") or []),
                          "n_complete_timing": manifest.get("n_complete_timing"),
                          "n_complete_quality": manifest.get("n_complete_quality"),
                          "n_errors": manifest.get("n_errors"),
                          "n_skipped": len(manifest.get("skipped") or []),
                          "timing_gate_passed": manifest.get("timing_gate_passed")})
    calls = [r for r in evaluation + dev if r.get("quality_run_id") or r.get("timing_run_id")]
    occlusion = [r for r in evaluation + dev
                 if "occlude" in str(r.get("clip")) or "bmx-trees" in str(r.get("clip"))]
    layer1, overlap = _layer1_rows(layer1_dir, evaluation + dev)
    layer1_note = (
        "Layer 1's mode B J&F is over the frames it showed under its own 30 fps replay; "
        "ours is from the offline DeferredWorker run, where every frame is shown (EdgeTAM "
        "steps on every frame). fps, latency and startup are both live wall-clock "
        "measurements; ours include the `pnp` wrap on top of segmentation, and startup "
        "includes frame-0 SAM 3, EdgeTAM start and the method's initialization. Different "
        "host load and repeats (layer 1: one run) make this a sanity check, not a test.")
    if not overlap:
        layer1_note = ("No overlap: none of layer 1's published clips overlap a "
                       "`seg_every_frame` row here (layer 1 published "
                       + (", ".join(sorted(p.parent.name for p in
                                           Path(layer1_dir).glob("*/summary.json")))
                          or "nothing") + "). " + layer1_note)
    warnings = [{"clip": r.get("clip"), "split": r.get("split"), "mode": r.get("mode"),
                 "warning": r["warning"]} for r in evaluation + dev if r.get("warning")]
    occlusion_cols = ["clip", "split", "mode", "occlusion_error.max_run", "occlusion_error.total_frames",
                      "occlusion_error.n_occluded_frames", "jandf.JF", "jandf_valid_region.JF", "lost_frac",
                      "late.integrated", "reinits"]
    sections = [
        "# Experiment 8 tables",
        "Six mask policies per clip (spec 8.8): `seg_every_frame` wraps `pnp` with live "
        "EdgeTAM every frame (layer 1's mode B); the silhouette modes wrap `pnp_maskless` with "
        "frame-0 SAM 3 and, for `silhouette_plus_N` / `silhouette_plus_triggered`, EdgeTAM "
        "`\"segmentation\"` jobs integrated on arrival. All use projection mapping and cached "
        "Depth Pro depth. `realtime.*` (frames processed included) is the median of three "
        "ThreadWorker repeats at 30 fps "
        "with live models (segmentation included in fps, latency and budget); the other "
        "metrics come from the offline DeferredWorker run with live model calls, whose "
        "segmentation nominal (`nominal_segmentation_ms`) comes from that realtime run; "
        "`nominal_kind` says whether it was measured there, derived from sibling modes' "
        "timing runs, or (fallback path, kind not recorded) inferred. "
        "`jandf.*` scores the shown mask of every frame (given mask on segmentation frames, "
        "the displayed valid region otherwise; never back-filled). For `seg_every_frame` that is "
        "EdgeTAM's mask; `jandf_valid_region.JF` scores the wrapped (valid) region in every mode, "
        "so it compares the area each mode actually textures.",
        "Budget caveat: under ThreadWorker a synchronous EdgeTAM call waiting for a running "
        "job counts in both `update_ms` and `job_ms`; subtract the policy's "
        "`lock_wait_ms_total` (run.json / realtime.json) to separate the overlap.",
        markdown_table(summaries, ["manifest", "protocol", "mode", "split", "smoke",
                                   "clips_filter", "n_complete_timing", "n_complete_quality",
                                   "n_errors", "n_skipped", "timing_gate_passed"]),
        "## Warnings",
        (f"{len(warnings)} pinned run(s) missing or unreadable: their cells are blank "
         "because the data is gone, not because the condition was not run."
         if warnings else "None: every pinned run directory was readable."),
        markdown_table(warnings, ["clip", "split", "mode", "warning"]) if warnings else "",
        "## Evaluation split",
        eval_note,
        markdown_table(evaluation, EXP8_COLUMNS),
        "## Development split",
        dev_note + " Development clips (seed-0 synthetic scenes, which tuned the "
        "`pnp_maskless` thresholds, and DAVIS car-shadow) are reported apart from the "
        "evaluation split.",
        markdown_table(dev, EXP8_COLUMNS),
        "## Segmentation calls",
        "Offline (quality run) call counts by model and by synchronous call or job; "
        "`realtime.*` are medians over the three repeats (re-inits summed over sources). "
        "Discards: `jobs.discarded` are segmentation results dropped as stale by the worker "
        "adapter (pre-re-init or pre-loss); `late.discarded` are late masks the method "
        "refused (stale generation, superseded, too old, errors).",
        markdown_table(calls, EXP8_CALL_COLUMNS),
        "## Occlusion",
        "Occlusion error duration (`max_run`: longest run of frames with more than 5% of "
        "the occluded part still shown) on the synthetic `occlude_return` scene. DAVIS "
        "`bmx-trees` has no occluder ground truth: its rows are for qualitative review "
        "(J&F and the shown masks), so its occlusion cells stay blank.",
        markdown_table(occlusion, occlusion_cols),
        "## Layer-1 mode B sanity check",
        layer1_note,
        markdown_table(layer1, ["clip", "layer1_source", "layer1_prompt", "layer1_device",
                                "layer1_JF", "ours_JF", "layer1_fps", "ours_fps",
                                "layer1_latency_p50_ms", "ours_latency_p50_ms",
                                "layer1_latency_p95_ms", "ours_latency_p95_ms",
                                "layer1_startup_ms", "ours_startup_ms",
                                "layer1_frames_shown", "ours_frames_processed"]),
        "## Skipped recording rows",
        markdown_table([{"clip": s.clip_id, "status": "not run", "reason": s.skip_reason}
                        for s in EVAL_MATRIX["exp8"] if s.skip_reason],
                       ["clip", "status", "reason"]),
    ]
    return "\n\n".join(sections) + "\n", len(evaluation) + len(dev)


EXP9_POSE_COLUMNS = [
    "clip", "mask", "method", "source", "status", "pose.rot_deg_median", "pose.rot_deg_p95",
    "pose.trans_frac_median", "symmetry_axis.twist_deg_p95", "slip.median", "slip.p95",
    "slip.missing_frac", "coverage.mean", "lost_frac", "model_ms_p50", "update_ms_p50",
    "replay.fps", "replay.latency_p50_ms", "replay.latency_p95_ms", "timing_label",
    "model_peak_mem_mb", "memory.peak_rss_mb", "controls", "run_id", "replay.run_id",
]
EXP9_PREPASS_COLUMNS = [
    "clip", "mask", "method", "variant", "frame0_mask_fraction_in_view", "scale_s",
    "scale_n_px", "scale_n_mask_px", "z_model_median", "z_depthpro_median", "scale_status",
    "prepass_incomplete", "prepass_last_attempt_failed", "prepass_last_attempt_error",
    "model_device", "model_ms_p50", "model_peak_mem_mb", "pose_loader", "alignment",
    "controls", "run_id",
]


def _exp9_runner():
    import importlib.util
    import sys

    runner_path = Path(__file__).with_name("run_exp9.py")
    spec = importlib.util.spec_from_file_location("wrap3d_exp9_report_runner", runner_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import Experiment 9 runner at {runner_path}")
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)
    return runner


def _exp9_records(root: Path) -> tuple[list[dict], list[tuple[Path, dict]], str]:
    """Manifest rows per (clip, mask, method): the newest unfiltered ``--all`` manifest, else
    every manifest merged newest-first (each condition from its most recent attempt)."""
    manifests = []
    for path in sorted((Path(root) / "exp9").glob("manifest_*.json"), reverse=True):
        doc = _load_json(path)
        if doc and isinstance(doc.get("runs"), list):
            manifests.append((path, doc))
    full = next(((p, d) for p, d in manifests if d.get("mode") == "all"
                 and not d.get("clips_filter") and not d.get("models_filter")), None)
    if full is not None:
        path, doc = full
        note = (f"Rows are pinned to `{path.name}`, the newest unfiltered `--all` manifest (git "
                f"`{doc.get('git_commit')}`, dirty: {doc.get('git_dirty')}).")
        return list(doc["runs"]), [full], note
    seen, rows = set(), []
    for _, doc in manifests:
        for r in doc["runs"]:
            key = (r.get("clip"), r.get("mask"), r.get("method"))
            if key not in seen:
                seen.add(key)
                rows.append(r)
    note = ("No unfiltered `--all` manifest yet: rows merge every manifest, each condition "
            f"from its newest attempt ({len(manifests)} manifest(s)).") if manifests else (
            "No Experiment 9 manifest yet: nothing has run.")
    return rows, manifests, note


def _exp9_alignment(align: dict | None) -> str | None:
    if not align:
        return None
    if align.get("chunks") is None:
        return align.get("method")
    chunks = align.get("chunks") or []
    resid = [c.get("residual_rel_spread") for c in chunks if c.get("residual_rel_spread") is not None]
    fits = align.get("fits") or {}
    return (f"{len(chunks)} chunks, fits {fits}, max residual/spread "
            f"{max(resid):.3g}" if resid else f"{len(chunks)} chunks, fits {fits}") + (
            f", unaligned {align.get('unaligned_frames')}" if align.get("unaligned_frames") else "")


def _exp9_cache_ms(cache_dir: str | None) -> float | None:
    """Median recorded model ms of a pre-pass cache (its ``timing.json``), or None."""
    doc = _load_json(Path(cache_dir) / "timing.json") if cache_dir else None
    return _finite_median((doc or {}).get("ms") or [])


def _exp9_ff3d_row(record: dict) -> tuple[dict, dict]:
    """(pose-table row, pre-pass-table row) for one manifest record."""
    base = {"clip": record.get("clip"), "mask": record.get("mask"), "method": record.get("method")}
    status = record.get("cache_status")
    if status == "complete":
        status = ", ".join(f"{k} {record.get(f'{k}_status')}" for k in ("quality", "timing"))
    row = {**base, "source": "Exp 9", "status": status, "timing_label": record.get("timing_label")}
    pre = {**base, "variant": record.get("variant"),
           "prepass_last_attempt_failed": record.get("prepass_last_attempt_failed"),
           "prepass_last_attempt_error": record.get("prepass_last_attempt_error")}
    qdir = record.get("quality_run_dir")
    if qdir:
        metrics, run = _load_json(Path(qdir) / "metrics.json"), _load_json(Path(qdir) / "run.json")
        if metrics is None or run is None:
            row["status"] = f"quality run `{qdir}` missing or unreadable"
        metrics, run = metrics or {}, run or {}
        row.update(_flatten_metrics(metrics))
        row["update_ms_p50"] = (metrics.get("timing_ms") or {}).get("update_p50")
        row["run_id"] = pre["run_id"] = Path(qdir).name
        row["controls"] = pre["controls"] = "control" if run.get("control") else ""
        row["landmark_strength"] = run.get("landmark_strength")
        params = run.get("method_params") or {}
        scale = params.get("scale") or {}
        prepass = run.get("prepass") or {}
        pre.update(frame0_mask_fraction_in_view=prepass.get("frame0_mask_fraction_in_view"),
                   scale_s=params.get("scale_s"), scale_n_px=scale.get("n_px"),
                   scale_n_mask_px=scale.get("n_mask_px"),
                   z_model_median=scale.get("z_model_median"),
                   z_depthpro_median=scale.get("z_ref_median"),
                   scale_status=params.get("scale_status"),
                   prepass_incomplete=run.get("prepass_incomplete"),
                   prepass_last_attempt_failed=run.get("prepass_last_attempt_failed"),
                   model_device=prepass.get("device"),
                   model_peak_mem_mb=prepass.get("peak_mem_mb"),
                   pose_loader=params.get("pose_loader"),
                   alignment=_exp9_alignment(params.get("alignment")))
        err = prepass.get("last_attempt_error") or {}
        if err.get("error"):
            pre["prepass_last_attempt_error"] = err.get("error")
        row["model_peak_mem_mb"] = pre["model_peak_mem_mb"]
        row["model_ms_p50"] = pre["model_ms_p50"] = _exp9_cache_ms(prepass.get("dir"))
    tdir = record.get("timing_run_dir")
    if tdir:
        doc = _load_json(Path(tdir) / "replay.json")
        if doc is None:
            row["status"] = f"{row['status']}; timing run `{tdir}` missing or unreadable"
        doc = doc or {}
        for key in ("fps", "latency_p50_ms", "latency_p95_ms"):
            row[f"replay.{key}"] = doc.get(key)
        row["replay.run_id"] = Path(tdir).name
        if row.get("model_ms_p50") is None:
            row["model_ms_p50"] = pre["model_ms_p50"] = _exp9_cache_ms(
                (doc.get("prepass") or {}).get("dir"))
    return row, pre


def _exp9_comparison_rows(compare_root: Path, specs, runner) -> tuple[list[dict], list[str]]:
    """Exp 3 ``pnp`` (Depth Pro, same K mode) and Exp 4 selected-estimator ICP rows on the
    Exp 9 clips, read from their existing run directories (as ``exp4_report`` reuses Exp 3)."""
    from run_exp3 import Condition as Exp3Condition
    from run_exp4 import (ICP_GRAD_THRESH, NORMAL_RADIUS_VOXELS, Condition as Exp4Condition,
                          _latest_full_offline_manifest, _latest_full_replay_manifest)
    from wrap3d.runner.matrix import EVAL_MATRIX

    notes = []
    exp3_ids = {s.clip_id for s in EVAL_MATRIX["exp3"]}
    exp4_ids = {s.clip_id for s in EVAL_MATRIX["exp4"]}
    try:
        _, selection = _latest_full_offline_manifest(compare_root)
        best = selection["best_rigid_estimator"]
        icp = Exp4Condition(best)
        notes.append(f"Exp 4 rows: the selected rigid estimator `{best}` in its reference "
                     f"configuration (`{icp.method}`), from the completed Q17 manifest.")
    except (RuntimeError, KeyError) as exc:
        icp = None
        notes.append(f"Exp 4 rows unavailable: {exc}")
    expected3, expected4, slots = [], [], []
    for spec in specs:
        if spec.skip_reason:
            continue
        K = runner.intrinsics_mode(spec)
        for mask in spec.mask_sources:
            key3 = (spec.clip_id, "pnp", Exp3Condition("pnp", "depthpro", K).label(mask, spec))
            key4 = ((spec.clip_id, icp.method, icp.label(mask, spec, K, ICP_GRAD_THRESH,
                                                          NORMAL_RADIUS_VOXELS))
                    if icp is not None else None)
            slots.append((spec.clip_id, mask, key3, key4))
            expected3.append(key3)
            if key4 is not None:
                expected4.append(key4)
    rows3 = {(r["clip"], r["method"], r["label"]): r
             for r in collect_runs("exp3", compare_root, expected=expected3)}
    rows4 = {(r["clip"], r["method"], r["label"]): r
             for r in collect_runs("exp4", compare_root, expected=expected4)} if expected4 else {}
    replay3 = _replay_paths(compare_root, "exp3", expected3)
    replay4 = {}
    if icp is not None:
        complete = _latest_full_replay_manifest(compare_root, best)
        if complete is not None:
            allowed = {(r["clip"], r["method"], r["label"]): r["run_id"]
                       for r in complete[1].get("replay_run_refs", [])
                       if all(k in r for k in ("clip", "method", "label", "run_id"))}
            replay4 = _replay_paths(compare_root, "exp4", expected4, allowed_run_ids=allowed)
        else:
            notes.append("Exp 4 replay timing: no completed full-matrix replay manifest; "
                         "its timing cells are blank.")

    def one(key, rows, replays, source, in_matrix):
        clip, method, _ = key
        found = rows.get(key) or {}
        row = {"method": method, "source": source}
        if not in_matrix:
            row["status"] = f"clip not in the {source} matrix"
            return row
        if not found.get("run_dir"):
            row["status"] = "no matching run"
            return row
        row.update({k: v for k, v in found.items() if k not in ("clip", "method", "label")})
        row["status"] = "complete"
        row["update_ms_p50"] = found.get("timing_ms.update_p50")
        row["run_id"] = Path(found["run_dir"]).name
        rep = replays.get(key)
        if rep:
            doc = rep["doc"]
            for k in ("fps", "latency_p50_ms", "latency_p95_ms"):
                row[f"replay.{k}"] = doc.get(k)
            row["replay.run_id"] = rep["run_id"]
            row["timing_label"] = f"{source} live replay, 3 repeats"
        return row

    out = []
    for clip, mask, key3, key4 in slots:
        out.append({"clip": clip, "mask": mask,
                    **one(key3, rows3, replay3, "Exp 3", clip in exp3_ids)})
        if key4 is not None:
            out.append({"clip": clip, "mask": mask,
                        **one(key4, rows4, replay4, "Exp 4", clip in exp4_ids)})
    return out, notes


def exp9_report(root: Path, compare_root: Path | None = None,
                cache_root: Path | None = None) -> tuple[str, int]:
    """Spec 8.9 tables: pose error, slip, ms per frame and memory per model x input mode, with
    Exp 3/4 rows on the same clips; model status (MASt3R-SLAM included); frame-0 mask fraction
    and scale ``s``; ``prepass_last_attempt_failed``; conditions not run and why."""
    from wrap3d.prepass import CACHE_ROOT
    from wrap3d.runner.matrix import EVAL_MATRIX

    runner = _exp9_runner()
    compare_root = Path(compare_root) if compare_root is not None else Path(root)
    cache_root = Path(cache_root) if cache_root is not None else CACHE_ROOT
    specs = EVAL_MATRIX["exp9"]
    records, manifests, note = _exp9_records(root)
    by_key = {(r.get("clip"), r.get("mask"), r.get("method")): r for r in records}
    ff3d_rows, prepass_rows = {}, []
    for key, record in by_key.items():
        row, pre = _exp9_ff3d_row(record)
        ff3d_rows[key] = row
        if record.get("cache_status") == "complete":
            prepass_rows.append(pre)
    comparison, compare_notes = _exp9_comparison_rows(compare_root, specs, runner)
    pose_rows = []
    for spec in specs:
        if spec.skip_reason:
            continue
        for mask in spec.mask_sources:
            for cond in runner.conditions():
                key = (spec.clip_id, mask, cond.method_name)
                pose_rows.append(ff3d_rows.get(key) or {
                    "clip": spec.clip_id, "mask": mask, "method": cond.method_name,
                    "source": "Exp 9", "timing_label": runner.TIMING_LABEL[cond.model],
                    "status": cond.by_design or "not in any manifest (not run)"})
            pose_rows += [r for r in comparison if (r["clip"], r["mask"]) == (spec.clip_id, mask)]

    statuses = [runner.model_status(m, cache_root)
                for m in [*runner.MODEL_MODES, *runner.OTHER_MODELS]]
    not_run = [{"clip": r.get("clip"), "mask": r.get("mask"), "method": r.get("method"),
                "variant": r.get("variant"), "cache_status": r.get("cache_status"),
                "prepass_last_attempt_failed": r.get("prepass_last_attempt_failed")}
               for r in records if r.get("cache_status") != "complete"]
    attempt_failed = [{"clip": r.get("clip"), "mask": r.get("mask"), "method": r.get("method"),
                       "variant": r.get("variant"), "cache_status": r.get("cache_status"),
                       "error": r.get("prepass_last_attempt_error")}
                      for r in records if r.get("prepass_last_attempt_failed")]
    summaries, errors, skipped = [], [], []
    for path, doc in manifests:
        summaries.append({"manifest": path.name, "protocol": doc.get("protocol"),
                          "mode": doc.get("mode"),
                          "clips_filter": " ".join(doc.get("clips_filter") or []),
                          "models_filter": " ".join(doc.get("models_filter") or []),
                          "n_complete_quality": doc.get("n_complete_quality"),
                          "n_complete_timing": doc.get("n_complete_timing"),
                          "n_not_run": doc.get("n_not_run"),
                          "n_prepass_last_attempt_failed": doc.get("n_prepass_last_attempt_failed"),
                          "n_errors": doc.get("n_errors"), "git_commit": doc.get("git_commit")})
        errors += [{"manifest": path.name, **{k: e.get(k) for k in
                                              ("phase", "clip", "mask", "method", "error")}}
                   for e in doc.get("errors") or []]
        skipped += [{"manifest": path.name, "clip": s.get("clip"), "mask": s.get("mask"),
                     "reason": s.get("reason")} for s in doc.get("skipped") or []]
    sections = [
        "# Experiment 9 tables",
        "`ff3d_<model>_<mode>` reads the model's pre-pass cache: `T_cam_obj(t) = "
        "inv(cam2world(t)) · cam2world(0)` with the translation times `s = median(Z_depthpro / "
        "Z_model)` on the eroded frame-0 mask, rendered on Exp 3's fixed Depth Pro surface with "
        "`pnp`'s validity rule. `full` assumes a static object (the model's camera motion is "
        "relative to the whole scene); the masked modes take the model's camera motion relative "
        "to frame 0 as the object's pose. A frame missing from the cache is lost (never "
        "interpolated).",
        "Timing: `model_ms_p50` is the model's recorded per-frame time from its pre-pass "
        "(`replay.*` replays that recorded clock, one repeat: it is deterministic). CUT3R rows "
        "are labelled \"pre-pass timing, no contention\"; VGGT rows \"offline reference\" (it "
        "runs chunks of 24 frames, so its per-frame ms is not a streaming latency). "
        "`update_ms_p50` is this process's own per-frame cost (cache read and render) in the "
        "offline run, which the recorded replay clock does not include. `model_peak_mem_mb` is "
        "the model's peak in its pre-pass (`peak_mem_kind` in the cache meta, MPS driver memory "
        "on MPS); `memory.peak_rss_mb` is this process. Exp 3/4 rows are reused from their run "
        "directories; their `replay.*` is a live three-repeat replay.",
        markdown_table(summaries, ["manifest", "protocol", "mode", "clips_filter",
                                   "models_filter", "n_complete_quality", "n_complete_timing",
                                   "n_not_run", "n_prepass_last_attempt_failed", "n_errors",
                                   "git_commit"]),
        "## Model status",
        "Read from each model's status file under the cache root (`_runnable.json`, or "
        "`meta.json` for MASt3R-SLAM).",
        markdown_table(statuses, ["model", "status", "runnable", "device", "label", "error",
                                  "reason", "checked", "status_file"]),
        "## Pose error, slip, ms per frame and memory",
        note,
        "\n".join(f"- {n}" for n in compare_notes),
        markdown_table(pose_rows, EXP9_POSE_COLUMNS),
        "## Frame-0 mask fraction and translation scale",
        "`frame0_mask_fraction_in_view` is the share of the eroded frame-0 mask inside the "
        "region the model saw (CUT3R crops square frames to 4:3, ruling Q48). `s` is the median "
        "over `scale_n_px` pixels (eroded mask ∩ both depths finite and positive) of "
        "`scale_n_mask_px`.",
        markdown_table(prepass_rows, EXP9_PREPASS_COLUMNS),
        "## prepass_last_attempt_failed",
        ("The pre-pass's latest attempt at these caches failed before rebuilding them "
         "(`error.json`); a complete cache from an earlier attempt was run."
         if attempt_failed else "None: no cache has a failed latest attempt."),
        markdown_table(attempt_failed, ["clip", "mask", "method", "variant", "cache_status",
                                        "error"]) if attempt_failed else "",
        "## Conditions not run",
        "Cache missing, partial, failed, from an unrunnable model, or not run by design "
        "(VGGT `masked_blur`, ruling Q51).",
        markdown_table(not_run, ["clip", "mask", "method", "variant", "cache_status",
                                 "prepass_last_attempt_failed"]),
        "## Errors and skips",
        markdown_table(errors, ["manifest", "phase", "clip", "mask", "method", "error"])
        if errors else "No errors.",
        markdown_table(skipped, ["manifest", "clip", "mask", "reason"]) if skipped else "No skips.",
    ]
    return "\n\n".join(s for s in sections if s != "") + "\n", len(pose_rows)


# --- Experiment 10 ---------------------------------------------------------------------------

EXP10_FAILED = ("failed (build)", "failed (fit)")
EXP10_NO_TRUE_MESH = "undefined (no true mesh)"
# Error metrics: a failed row shows its label here and is left out of medians across clips.
EXP10_CORE_ERRORS = [
    "slip.median", "slip.p95", "heldout_reproj_px.median", "pose.rot_deg_p95",
    "pose.trans_frac_median", "jumps.count", "preservation_changed_px",
    "reappearance.reappear_err_median", "reappearance.recovery_frames_median",
    "update_discontinuity.jumps_on_update_frames", "update_discontinuity.jumps_other_frames",
]
EXP10_HIDDEN_ERRORS = ["visible0.err_median", "visible0.err_p95", "hidden0.err_median",
                       "hidden0.err_p95"]
EXP10_HIDDEN_COVERAGE = ["visible0.coverage", "hidden0.coverage"]
EXP10_SHAPE = ["startup.visible0.median", "startup.hidden0.median", "startup.pred_to_true_median",
               "final.visible0.median", "final.hidden0.median", "final.pred_to_true_median"]
EXP10_STRETCH = ["stretch.logarea_abs_median", "stretch.logarea_abs_p95", "stretch.aniso_p95",
                 "stretch.n_flipped", "stretch.n_collapsed", "stretch.n_degenerate",
                 "stretch.n_faces"]
EXP10_EXPLORE_EXTRA = ["fit.fitness", "fit.silhouette_iou", "fit.init_used", "fit.gates",
                       "n_nudges", "n_nudges_skipped"]
EXP10_RUNTIME = ["build_ms", "build_peak_mps_mb", "build_peak_rss_mb", "decode_device",
                 "registration_ms", "realtime.startup_ms", "foreground_ms_per_frame",
                 "background_ms_per_100", "realtime.fps", "realtime.latency_p95_ms",
                 "realtime.peak_rss_mb", "realtime.peak_mps_driver_mb"]


def _exp10_runner():
    import importlib.util
    import sys

    runner_path = Path(__file__).with_name("run_exp10.py")
    spec = importlib.util.spec_from_file_location("wrap3d_exp10_report_runner", runner_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import Experiment 10 runner at {runner_path}")
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)
    return runner


EXP10_EXPLORE_MODE = "explore_ungated"


def _exp10_records(root: Path, explore: bool = False) -> tuple[dict, list[tuple[Path, dict]]]:
    """Per (clip, mask, condition): the label of its newest manifest row, and the newest
    quality and timing records made with that label. Manifests of ``--tune`` are skipped, and
    so are the exploratory ``--explore-ungated`` ones (R20), which never reach a headline
    table; ``explore=True`` reads only those."""
    manifests = []
    for path in (Path(root) / "exp10").glob("manifest_*.json"):
        doc = _load_json(path)
        if not (doc and isinstance(doc.get("runs"), list)) or doc.get("mode") == "tune":
            continue
        if (doc.get("mode") == EXP10_EXPLORE_MODE) == explore:
            manifests.append((path, doc))
    manifests.sort(key=lambda item: (item[1].get("started") or "", item[0].name), reverse=True)
    records: dict[tuple, dict] = {}
    for _, doc in manifests:
        for r in doc["runs"]:
            key = (r.get("clip"), r.get("mask"), r.get("condition"))
            rec = records.setdefault(key, {"label": r.get("label"), "first": r,
                                           "quality": None, "timing": None})
            if r.get("label") != rec["label"]:
                continue
            if rec["quality"] is None and r.get("quality_status") not in (None, "not run"):
                rec["quality"] = r
            if rec["timing"] is None and r.get("timing_status") == "complete":
                rec["timing"] = r
    return records, manifests


def _exp10_status(rec: dict | None) -> tuple[str, str | None]:
    if rec is None:
        return "not run", "not in any manifest"
    q, t = rec["quality"], rec["timing"]
    if q is not None and q.get("quality_status") == "error":
        return "error", q.get("quality_error")
    src = q or t or rec["first"]
    return src.get("status") or "not run", src.get("reason")


def _exp10_heldout(run_dir: Path) -> float | None:
    path = run_dir / "per_frame.jsonl"
    if not path.is_file():
        return None
    values = []
    for line in path.read_text().splitlines():
        try:
            frame = json.loads(line)
        except json.JSONDecodeError:
            continue
        values.append((frame.get("diagnostics") or {}).get("heldout_reproj_median_px"))
    return _finite_median(values)


def _exp10_runtime(doc: dict) -> dict:
    """Per-frame foreground ms (median over every frame of every repeat), background ms per
    100 frames (each repeat's completed job ms over its processed frames; median over repeats)
    and the realtime peak memory."""
    repeats = doc.get("per_repeat") or []
    fg = [f.get("foreground_ms") for r in repeats for f in (r.get("per_frame") or [])]
    bg = []
    for r in repeats:
        n = len(r.get("per_frame") or [])
        if n:
            bg.append(sum(float(j["ms"]) for j in (r.get("per_job") or [])
                          if j.get("ms") is not None and math.isfinite(float(j["ms"])))
                      * 100.0 / n)
    memory = doc.get("memory") or {}
    return {"foreground_ms_per_frame": _finite_median(fg),
            "background_ms_per_100": _finite_median(bg),
            "realtime.fps": doc.get("fps"), "realtime.latency_p95_ms": doc.get("latency_p95_ms"),
            "realtime.startup_ms": doc.get("startup_ms"),
            "realtime.peak_rss_mb": memory.get("peak_rss_mb"),
            "realtime.peak_mps_driver_mb": memory.get("peak_mps_driver_mb")}


def _exp10_build(stamp: dict | None) -> dict:
    meta = (stamp or {}).get("meta") or {}
    peak = meta.get("peak_mem_mb")
    if isinstance(peak, dict):
        mps, rss = peak.get("mps_driver_allocated"), peak.get("process_rss")
    else:
        mps, rss = peak, None
    return {"build_ms": meta.get("build_ms"), "build_peak_mps_mb": mps,
            "build_peak_rss_mb": rss, "decode_device": meta.get("decode_device"),
            "build_error": ((stamp or {}).get("error") or {}).get("error")}


def _exp10_row(runner, clip: str, mask: str, cond, rec: dict | None, cache_root: Path) -> dict:
    status, reason = _exp10_status(rec)
    row = {"clip": clip, "mask": mask, "method": cond.name, "status": status,
           "reason": reason if reason != status else None, "is_oracle": cond.is_oracle,
           "is_img3d": cond.is_img3d, "label": (rec or {}).get("label"),
           "quality_run_dir": None, "hidden_npz": None}
    q, t = (rec or {}).get("quality"), (rec or {}).get("timing")
    params: dict = {}           # quality run's method_params (fit quality)
    timing_params: dict = {}    # the gated timing run's (registration time)
    stamp = None
    qdir = q.get("quality_run_dir") if q and q.get("quality_status") == "complete" else None
    if qdir:
        qdir = Path(qdir)
        row["quality_run_dir"] = str(qdir)
        row["run_id"] = qdir.name
        metrics = _load_json(qdir / "metrics.json") or {}
        run = _load_json(qdir / "run.json") or {}
        params = run.get("method_params") or {}
        row["nominal_kind"] = q.get("nominal_kind")
        for key in ("coverage.mean", "lost_frac", *EXP10_CORE_ERRORS):
            value = metrics
            for part in key.split("."):
                value = value.get(part) if isinstance(value, dict) else None
            row[key] = value
        row["heldout_reproj_px.median"] = _exp10_heldout(qdir)
        hidden = metrics.get("hidden_side")
        row["hidden_defined"] = hidden is not None
        for cls in ("visible0", "hidden0"):
            for k in ("err_median", "err_p95", "coverage"):
                row[f"{cls}.{k}"] = ((hidden or {}).get(cls) or {}).get(k)
        from wrap3d.metrics.hidden_side import NPZ_NAME
        npz = qdir / NPZ_NAME
        row["hidden_npz"] = str(npz) if npz.is_file() else None
        shape = _load_json(qdir / runner.SHAPE_NAME)
        stretch = _load_json(qdir / runner.STRETCH_NAME)
        row["shape_undefined"] = (shape or {}).get("undefined")
        for part in ("startup", "final"):
            doc = (shape or {}).get(part) or {}
            row[f"{part}.visible0.median"] = (doc.get("visible0") or {}).get("median")
            row[f"{part}.hidden0.median"] = (doc.get("hidden0") or {}).get("median")
            row[f"{part}.pred_to_true_median"] = doc.get("pred_to_true_median")
        row["stretch_undefined"] = (stretch or {}).get("undefined")
        for k in EXP10_STRETCH:
            row[k] = ((stretch or {}).get("final") or {}).get(k.split(".", 1)[1])
        stamp = _load_json(qdir / runner.STAMP_NAME)
    if t:
        tdir = Path(t["timing_run_dir"])
        doc = _load_json(tdir / "realtime.json") or {}
        row.update(_exp10_runtime(doc))
        row["timing_run_id"] = tdir.name
        timing_params = doc.get("method_params") or {}
        stamp = stamp or _load_json(tdir / runner.STAMP_NAME)
    if cond.is_img3d:
        if stamp is None:
            stamp = runner.cache_stamp(clip, mask, cache_root)
        row.update(_exp10_build(stamp))
        # Timing is reported from the idle-gated realtime run only (its last repeat's
        # registration); an ungated quality run's registration time is never shown.
        row["registration_ms"] = timing_params.get("registration_ms")
        params = params or timing_params
        row["fit"] = (f"fitness {params.get('fitness'):.3g}, IoU {params.get('silhouette_iou'):.3g}"
                      if isinstance(params.get("fitness"), (int, float))
                      and isinstance(params.get("silhouette_iou"), (int, float)) else None)
    return row


def _exp10_events(run_dir: Path) -> dict:
    """Counts of ``mesh_nudged:`` and ``nudge_skipped:`` events over a run's frames."""
    path = Path(run_dir) / "per_frame.jsonl"
    counts = {"n_nudges": 0, "n_nudges_skipped": 0}
    if not path.is_file():
        return {k: None for k in counts}
    for line in path.read_text().splitlines():
        try:
            events = json.loads(line).get("events") or []
        except json.JSONDecodeError:
            continue
        counts["n_nudges"] += sum(str(e).startswith("mesh_nudged:") for e in events)
        counts["n_nudges_skipped"] += sum(str(e).startswith("nudge_skipped:") for e in events)
    return counts


def _exp10_explore(runner, root: Path, groups: dict, cache_root: Path
                   ) -> tuple[list[dict], list[tuple[Path, dict]]]:
    """Rows of the exploratory section (R20): per (clip, mask) explored, the ungated img3d rows
    then the headline ``pnp_tri``, ``memory_keyframes_triggered`` and oracle rows of the same
    clip and mask (the same row dicts as the headline tables, shown again here only)."""
    from wrap3d.runner.matrix import EVAL_MATRIX

    records, manifests = _exp10_records(root, explore=True)
    beside = ("pnp_tri", "memory_keyframes_triggered", runner.ORACLE)
    out = []
    for spec in EVAL_MATRIX[runner.EXPERIMENT]:
        for mask in spec.mask_sources:
            mine = []
            for cond in getattr(runner, "EXPLORE_CONDITIONS", ()):
                rec = records.get((spec.clip_id, mask, cond.name))
                if rec is None:
                    continue
                row = _exp10_row(runner, spec.clip_id, mask, cond, rec, cache_root)
                row["exploratory"] = True
                q = rec.get("quality") or {}
                row["nominal_kind"] = q.get("nominal_kind")
                qdir = row.get("quality_run_dir")
                params = ((_load_json(Path(qdir) / "run.json") or {}).get("method_params")
                          or {}) if qdir else {}
                row.update({"fit.fitness": params.get("fitness"),
                            "fit.silhouette_iou": params.get("silhouette_iou"),
                            "fit.init_used": params.get("init_used"),
                            "fit.gates": (f"{params.get('fit_min_fitness')}/"
                                          f"{params.get('fit_min_iou')}" if params else None),
                            "overlay": q.get("overlay")})
                if qdir:
                    row.update(_exp10_events(Path(qdir)))
                mine.append(row)
            if not mine:
                continue
            others = [dict(r) for r in groups.get((spec.clip_id, mask), [])
                      if r["method"] in beside]
            out += mine + others
    return out, manifests


def _exp10_display(row: dict, tuning_clip: str, columns: list[str]) -> dict:
    """A table row: failed rows show their label in every error cell and 0 coverage;
    undefined hidden-side and shape cells say why."""
    out = dict(row)
    if out["clip"] == tuning_clip:
        out["clip"] = f"{out['clip']} (tuning clip)"
    status = row["status"]
    for key in columns:
        if key in ("clip", "mask", "method", "status", "reason", "label", "run_id",
                   "timing_run_id", "nominal_kind", "fit", *EXP10_RUNTIME,
                   *EXP10_EXPLORE_EXTRA):
            continue
        hidden_key = key in (*EXP10_HIDDEN_ERRORS, *EXP10_HIDDEN_COVERAGE)
        if hidden_key and row.get("hidden_defined") is False:
            out[key] = EXP10_NO_TRUE_MESH
        elif status in EXP10_FAILED:
            out[key] = 0.0 if key in ("coverage.mean", *EXP10_HIDDEN_COVERAGE) else status
        elif status == "ok":
            if key in EXP10_SHAPE and row.get("shape_undefined"):
                out[key] = row["shape_undefined"]
            elif key in EXP10_STRETCH and row.get("stretch_undefined"):
                out[key] = row["stretch_undefined"]
    return out


def _exp10_medians(rows: list[dict], keys: list[str], coverage_keys: list[str]) -> list[dict]:
    """Per method, medians across clips: error keys over ``ok`` rows only (failed rows are left
    out); coverage keys over ``ok`` and failed rows, a failed row counting 0."""
    out = []
    for method in dict.fromkeys(r["method"] for r in rows):
        mine = [r for r in rows if r["method"] == method]
        ok = [r for r in mine if r["status"] == "ok"]
        failed = [r for r in mine if r["status"] in EXP10_FAILED]
        med = {"method": method, "n_ok": len(ok), "n_failed": len(failed),
               "n_other": len(mine) - len(ok) - len(failed)}
        for key in keys:
            if key == "coverage.mean":
                values = [r.get(key) for r in ok] + [0.0] * len(failed)
            elif key in coverage_keys:      # hidden-side coverage: clips with a true mesh only
                values = ([r.get(key) for r in ok if r.get("hidden_defined")]
                          + [0.0 for r in failed if r.get("hidden_defined")])
            else:
                values = [r.get(key) for r in ok]
            med[key] = _finite_median(values)
        out.append(med)
    return out


def _exp10_common(groups: dict, tuning_clip: str) -> tuple[list[dict], list[dict], list[str]]:
    """Common-pixel hidden-side errors per (clip, mask): the set is defined by the non-failed,
    non-oracle rows; the oracle is scored on it too (on the pixels of it the oracle covers).
    Returns ``(rows, oracle_rows, notes)``: the oracle's rows go under its own heading."""
    from wrap3d.metrics import common_pixel_summary

    rows, oracle_rows, notes = [], [], []
    for (clip, mask), members in groups.items():
        if not any(r.get("quality_run_dir") for r in members):
            continue                     # nothing ran: the status table says so
        shown = f"{clip} (tuning clip)" if clip == tuning_clip else clip
        if not any(r.get("hidden_npz") for r in members) and any(
                r["status"] == "ok" and r.get("hidden_defined") is False for r in members):
            rows.append({"clip": shown, "mask": mask, "method": "all",
                         "set": EXP10_NO_TRUE_MESH})
            continue
        defining = [r for r in members if r["status"] == "ok" and not r["is_oracle"]
                    and r.get("hidden_npz")]
        for r in members:
            if r["status"] in EXP10_FAILED:
                rows.append({"clip": shown, "mask": mask, "method": r["method"],
                             "set": f"excluded: {r['status']}"})
        if not defining:
            notes.append(f"{clip} / {mask}: no non-failed rows, no common set")
            continue
        dirs = [Path(r["quality_run_dir"]) for r in defining]
        try:
            summary = common_pixel_summary(dirs)
        except ValueError as exc:       # e.g. hidden_side grids that differ: this group only
            notes.append(f"{clip} / {mask}: no common set ({exc})")
            continue
        scored = [(r, summary[str(d)], "defines the set") for r, d in zip(defining, dirs)]
        for r in members:
            if r["is_oracle"] and r["status"] == "ok" and r.get("hidden_npz"):
                d = Path(r["quality_run_dir"])
                try:
                    joint = common_pixel_summary([*dirs, d])
                except ValueError as exc:
                    notes.append(f"{clip} / {mask}: oracle not scored on the set ({exc})")
                    continue
                scored.append((r, joint[str(d)], "oracle, scored on the set"))
        for r, stats, role in scored:
            (oracle_rows if r["is_oracle"] else rows).append(
                {"clip": shown, "mask": mask, "method": r["method"], "set": role,
                 **{f"{cls}.{k}": stats[cls][k] for cls in ("visible0", "hidden0")
                    for k in ("err_median", "err_p95", "n_px")}})
    return rows, oracle_rows, notes


def exp10_report(root: Path, tuning_path: Path | None = None,
                 cache_root: Path | None = None) -> tuple[str, int]:
    """Exp 10 tables (Task X6): every (clip, mask, condition) of the matrix with its status;
    failed rows count as zero coverage and are left out of error medians; the oracle is listed
    under its own heading only."""
    from wrap3d.runner.matrix import EVAL_MATRIX

    runner = _exp10_runner()
    root = Path(root)
    tuning_path = Path(tuning_path) if tuning_path is not None else runner.TUNING_CACHE
    cache_root = Path(cache_root) if cache_root is not None else runner.CACHE_ROOT_IMG3D
    records, manifests = _exp10_records(root)
    rows, groups = [], {}
    for spec in EVAL_MATRIX[runner.EXPERIMENT]:
        if spec.skip_reason:
            continue
        for mask in spec.mask_sources:
            for cond in runner.CONDITIONS:
                rec = records.get((spec.clip_id, mask, cond.name))
                row = _exp10_row(runner, spec.clip_id, mask, cond, rec, cache_root)
                row["primary_mask"] = mask == spec.mask_sources[0]
                rows.append(row)
                groups.setdefault((spec.clip_id, mask), []).append(row)
    tuning_clip = runner.TUNING_CLIP
    headline = [r for r in rows if not r["is_oracle"]]
    oracle = [r for r in rows if r["is_oracle"]]
    img3d = [r for r in headline if r["is_img3d"]]

    def table(subset, columns):
        return markdown_table([_exp10_display(r, tuning_clip, columns) for r in subset], columns)

    core_cols = ["clip", "mask", "method", "status", "coverage.mean", "lost_frac",
                 *EXP10_CORE_ERRORS, "run_id"]
    hidden_cols = ["clip", "mask", "method", "status", *EXP10_HIDDEN_COVERAGE,
                   *EXP10_HIDDEN_ERRORS]
    shape_cols = ["clip", "mask", "method", "status", "fit", *EXP10_SHAPE]
    stretch_cols = ["clip", "mask", "method", "status", *EXP10_STRETCH]
    runtime_cols = ["clip", "mask", "method", "status", *EXP10_RUNTIME, "timing_run_id"]
    status_cols = ["clip", "mask", "method", "status", "reason", "nominal_kind", "label"]
    median_keys = ["coverage.mean", *EXP10_CORE_ERRORS, *EXP10_HIDDEN_COVERAGE,
                   *EXP10_HIDDEN_ERRORS]
    cov_keys = ["coverage.mean", *EXP10_HIDDEN_COVERAGE]
    # One row per clip: each clip's first mask source (gt); the tuning clip is left out.
    medians = [{"scope": "gt mask, all clips but the tuning clip", **m}
               for m in _exp10_medians([r for r in headline if r["primary_mask"]
                                        and r["clip"] != tuning_clip], median_keys, cov_keys)]
    medians += [{"scope": f"{mask} mask (clips run with it)", **m}
                for mask in dict.fromkeys(r["mask"] for r in headline if not r["primary_mask"])
                for m in _exp10_medians([r for r in headline if r["mask"] == mask
                                         and not r["primary_mask"]
                                         and r["clip"] != tuning_clip], median_keys, cov_keys)]
    common, common_oracle, common_notes = _exp10_common(groups, tuning_clip)
    # Exploratory (R20): read after every headline number above is fixed; never feeds them.
    explore, explore_manifests = _exp10_explore(runner, root, groups, cache_root)
    explore_cols = ["clip", "mask", "method", "status", *EXP10_EXPLORE_EXTRA[:4],
                    "coverage.mean", "lost_frac", *EXP10_CORE_ERRORS, "n_nudges",
                    "n_nudges_skipped", "run_id"]
    explore_hidden_cols = ["clip", "mask", "method", "status", *EXP10_HIDDEN_COVERAGE,
                           *EXP10_HIDDEN_ERRORS]
    explore_status_cols = ["clip", "mask", "method", "status", "nominal_kind", "overlay",
                           "label"]
    explore_summaries = [{"manifest": p.name, "mode": d.get("mode"),
                          "targets_source": d.get("targets_source"),
                          "n_complete_quality": d.get("n_complete_quality"),
                          "n_errors": d.get("n_errors"), "git_commit": d.get("git_commit")}
                         for p, d in explore_manifests]
    explore_errors = [{"manifest": p.name, **{k: e.get(k) for k in ("phase", "clip", "mask",
                                                                      "condition", "error")}}
                      for p, d in explore_manifests for e in d.get("errors") or []]
    explore_img3d = [r for r in explore if r.get("exploratory")]
    common_cols = ["clip", "mask", "method", "set", "visible0.err_median", "visible0.err_p95",
                   "visible0.n_px", "hidden0.err_median", "hidden0.err_p95", "hidden0.n_px"]
    tuning = _load_json(tuning_path)
    tuning_rows = (tuning or {}).get("candidates") or []
    fit = (tuning or {}).get("fit_check") or {}
    summaries = [{"manifest": p.name, "mode": d.get("mode"),
                  "clips_filter": " ".join(d.get("clips_filter") or []),
                  "n_complete_timing": d.get("n_complete_timing"),
                  "n_complete_quality": d.get("n_complete_quality"),
                  "n_errors": d.get("n_errors"), "timing_gate": d.get("timing_gate_note"),
                  "git_commit": d.get("git_commit")} for p, d in manifests]
    errors = [{"manifest": p.name, **{k: e.get(k) for k in ("phase", "clip", "mask",
                                                              "condition", "error")}}
              for p, d in manifests for e in d.get("errors") or []]
    sections = [
        "# Experiment 10 tables",
        "Methods: `img3d_sam3d_fixed` (the SAM 3D Objects mesh built once at startup, "
        "registered on the frame-0 Depth Pro surface, never reshaped) and `img3d_sam3d_nudge` "
        "(nudged toward keyframe depth), against `pnp_tri` (Exp 3, frame-0 surface) and "
        "`memory_keyframes_triggered` (Exp 5). The `gt_mesh` oracle is a control and is listed "
        "only under its own heading. Every (clip, mask, method) of the matrix has a row. A "
        "failed build or fit keeps its row with its label (`failed (build)`, `failed (fit)`) in "
        "every error cell; it counts as zero coverage and is left out of the error medians "
        "across clips. `(tuning clip)` marks the clip the nudge settings were chosen on.",
        markdown_table(summaries, ["manifest", "mode", "clips_filter", "n_complete_timing",
                                   "n_complete_quality", "n_errors", "timing_gate",
                                   "git_commit"]) if summaries
        else "No Experiment 10 manifest yet: nothing has run.",
        "## Row status",
        table(headline, status_cols),
        "## Coverage, slip, held-out reprojection, pose, jumps, preservation, reappearance, "
        "update discontinuity",
        "`heldout_reproj_px.median` is the median over frames of each frame's held-out feature "
        "reprojection median (px).",
        table(headline, core_cols),
        "## Medians across clips",
        "Each clip counts once: the headline medians use every clip's `gt` mask, and the "
        "other mask sources (`edgetam_cached` on car-roundabout) get their own rows. The "
        f"tuning clip (`{tuning_clip}`) is left out of every median (its rows are in the "
        "tables). Error medians use `ok` rows only; coverage medians count failed rows as 0. "
        "Hidden-side medians use clips with a true mesh only.",
        markdown_table(medians, ["scope", "method", "n_ok", "n_failed", "n_other",
                                 *median_keys]),
        "## Hidden-side placement error and coverage by class",
        "Error in tiles of the true object (`diameter / 4`) after one frame-0 similarity fit; "
        "classes by frame-0 visibility of the true surface. Coverage is shown beside error "
        "because the baselines never texture hidden surface at frame 0.",
        table(headline, hidden_cols),
        "## Common-pixel set",
        "Per clip and mask: the pixels every non-failed, non-oracle row scored (finite error in "
        "all of them). Failed rows are left out of the set (they score nothing, so including "
        "them would empty it). The oracle is scored on the set too; its rows are under the "
        "oracle heading.",
        "\n".join(f"- {n}" for n in common_notes),
        markdown_table(common, common_cols) if common else "No common-pixel rows.",
        "## Shape error of the predicted mesh",
        "Distance between the placed predicted mesh and the true mesh, as a fraction of the "
        "true mesh's bounding-box diagonal, split by frame-0 visibility of the true surface; "
        "`startup` after registration, `final` (nudge only) at the end of the run. The final "
        "mesh is scored on its first `n_startup_vertices` vertices and the faces among them: "
        "Exp 5's surface extensions (appended after the predicted mesh) are not scored.",
        table(img3d, shape_cols),
        "## Stretch from nudging",
        "Per-triangle distortion of the final mesh's startup vertices against the startup "
        "mesh (`fixed` is 0 by construction). Faces collapsed by the nudge are left out of the "
        "percentiles, so `n_collapsed` is shown beside them.",
        table(img3d, stretch_cols),
        "## Runtime",
        "Startup is reported apart from per-frame time: `build_ms` and the build's peak memory "
        "come from the pre-pass cache (`meta.json`; MPS driver memory and process RSS), "
        "`registration_ms` from the method's fit on the frame-0 Depth Pro surface in the "
        "idle-gated timing run (its last repeat; blank without a timing run). "
        "Per-frame and background time and peak memory come from the three-repeat realtime "
        "runs: `foreground_ms_per_frame` is the median update time, `background_ms_per_100` "
        "the completed job time per 100 processed frames (median over repeats).",
        table(headline, runtime_cols),
        "## Oracle (control, not a headline row)",
        "`pnp_tri` on the true mesh at the true frame-0 pose (`controls[\"gt_mesh\"]`), only on "
        "clips with a true mesh: the best a perfect shape could do with the same tracker.",
        table(oracle, status_cols),
        table(oracle, core_cols),
        table(oracle, hidden_cols),
        "The oracle on each clip's common-pixel set (defined by the headline rows above):",
        markdown_table(common_oracle, common_cols) if common_oracle
        else "No oracle common-pixel rows.",
        "## Exploratory: registration gates off (not headline)",
        "Ruling R20. `img3d_sam3d_fixed_ungated` and `img3d_sam3d_nudge_ungated` are the img3d "
        "methods with both registration gates (`FIT_MIN_FITNESS`, `FIT_MIN_IOU`) at 0.0, run "
        "offline on the clips whose headline img3d rows were `failed (fit)`: how img3d would "
        "have tracked there had the fit been accepted. They are not headline rows: they are in "
        "none of the tables above, the medians or the common-pixel sets, and the headline "
        "result stands. Beside them, the headline `pnp_tri`, `memory_keyframes_triggered` and "
        "oracle rows of the same clip and mask (repeated from above). `fit.*` is the "
        "registration the ungated run accepted; with the gates at 0 the model-pose attempt "
        "always passes, so `init_used` is `model_pose` wherever the cache has a pose (the "
        "headline search went on to the multistart). `nominal_kind` says which job timings "
        "the run used.",
        (markdown_table(explore_summaries, ["manifest", "mode", "targets_source",
                                            "n_complete_quality", "n_errors", "git_commit"])
         if explore_summaries else "No exploratory run yet (`run_exp10.py --explore-ungated`)."),
        table(explore, explore_cols) if explore else "",
        table(explore, explore_hidden_cols) if explore else "",
        table(explore_img3d, ["clip", "mask", "method", "status", "fit", *EXP10_SHAPE])
        if explore_img3d else "",
        table(explore_img3d, ["clip", "mask", "method", "status", *EXP10_STRETCH])
        if explore_img3d else "",
        table(explore_img3d, explore_status_cols) if explore_img3d else "",
        markdown_table(explore_errors, ["manifest", "phase", "clip", "mask", "condition",
                                        "error"]) if explore_errors else "",
        "## Tuning",
        (f"Tuning clip `{tuning_clip}`, file `{tuning_path}`: selected "
         f"`{json.dumps((tuning or {}).get('selected'), sort_keys=True)}`. Fit check: "
         f"{fit.get('status')}, fitness {fit.get('fitness')}, IoU {fit.get('silhouette_iou')} "
         f"(thresholds {fit.get('thresholds')}); flipped start rejected: "
         f"{(fit.get('flip') or {}).get('rejected')}. Rule: {(tuning or {}).get('selection_rule')} "
         f"Worker timing: {(tuning or {}).get('worker_timing_mismatch')}"
         if tuning else f"No tuning file at `{tuning_path}` yet."),
        markdown_table(tuning_rows, ["nudge_sigma_frac", "nudge_cap_frac", "status",
                                     "hidden0_err_median", "hidden0_coverage",
                                     "visible0_err_median", "logarea_abs_p95", "n_collapsed",
                                     "coverage_mean"]) if tuning_rows else "",
        "## Errors",
        markdown_table(errors, ["manifest", "phase", "clip", "mask", "condition", "error"])
        if errors else "No errors.",
    ]
    return "\n\n".join(s for s in sections if s != "") + "\n", len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--root", type=Path, default=RUNS_DIR, help="runs directory")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR)
    ap.add_argument("--columns", nargs="*")
    ap.add_argument("--compare-root", type=Path, default=None,
                    help="exp9: runs directory holding the Exp 3/4 comparison runs (default --root)")
    ap.add_argument("--cache-root", type=Path, default=None,
                    help="exp9: pre-pass cache root for the model status files (default "
                         "data/cache); exp10: the image-to-3D cache root (default data/cache/img3d)")
    ap.add_argument("--tuning", type=Path, default=None,
                    help="exp10: tuning file (default data/cache/exp10_tuning.json)")
    ap.add_argument("--clips", nargs="*", default=[], help="expected clip ids")
    ap.add_argument("--methods", nargs="*", default=[], help="expected method names")
    ap.add_argument("--labels", nargs="*", default=[""], help="expected labels (default: one empty label)")
    args = ap.parse_args()
    expected = list(itertools.product(args.clips, args.methods, args.labels)) or None
    if args.exp == "exp3":
        doc, n_rows = exp3_report(args.root, args.columns)
    elif args.exp == "exp4":
        doc, n_rows = exp4_report(args.root)
    elif args.exp == "exp5":
        doc, n_rows = exp5_report(args.root)
    elif args.exp == "exp6":
        doc, n_rows = exp6_report(args.root)
    elif args.exp == "exp8":
        doc, n_rows = exp8_report(args.root)
    elif args.exp == "exp9":
        doc, n_rows = exp9_report(args.root, args.compare_root, args.cache_root)
    elif args.exp == "exp10":
        doc, n_rows = exp10_report(args.root, args.tuning, args.cache_root)
    else:
        rows = collect_runs(args.exp, args.root, expected=expected)
        columns = DEFAULT_COLUMNS if args.columns is None else args.columns
        doc, n_rows = f"# {args.exp}\n\n{markdown_table(rows, columns)}", len(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.exp == "exp4":
        path = args.out / "exp4.md"
        start_marker = "<!-- EXP4 GENERATED TABLES START -->"
        end_marker = "<!-- EXP4 GENERATED TABLES END -->"
        if path.is_file():
            existing = path.read_text()
            if existing.count(start_marker) == 1 and existing.count(end_marker) == 1:
                start = existing.index(start_marker) + len(start_marker)
                end = existing.index(end_marker)
                if start < end:
                    doc = existing[:start] + "\n\n" + doc.rstrip() + "\n\n" + existing[end:]
                else:
                    path = args.out / "exp4_tables.md"
            else:
                # A report without explicit generated-region markers may contain
                # authored results; preserve it and write tables beside it.
                path = args.out / "exp4_tables.md"
        else:
            path = args.out / "exp4_tables.md"
    elif args.exp == "exp5":
        path = args.out / "exp5_tables.md"
    elif args.exp == "exp6":
        path = args.out / "exp6_tables.md"
    elif args.exp == "exp8":
        path = args.out / "exp8_tables.md"
    elif args.exp == "exp9":
        path = args.out / "exp9_tables.md"
    elif args.exp == "exp10":
        path = args.out / "exp10_tables.md"
    else:
        path = args.out / f"{args.exp}_tables.md"
    path.write_text(doc)
    print(f"{n_rows} rows -> {path}")


if __name__ == "__main__":
    main()
