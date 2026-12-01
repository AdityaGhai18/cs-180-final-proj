"""Write results/<exp>_tables.md from the run directories.

    python scripts/report.py --exp exp1
"""
from __future__ import annotations

import argparse
import itertools
import json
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--root", type=Path, default=RUNS_DIR, help="runs directory")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR)
    ap.add_argument("--columns", nargs="*")
    ap.add_argument("--clips", nargs="*", default=[], help="expected clip ids")
    ap.add_argument("--methods", nargs="*", default=[], help="expected method names")
    ap.add_argument("--labels", nargs="*", default=[""], help="expected labels (default: one empty label)")
    args = ap.parse_args()
    expected = list(itertools.product(args.clips, args.methods, args.labels)) or None
    if args.exp == "exp3":
        doc, n_rows = exp3_report(args.root, args.columns)
    else:
        rows = collect_runs(args.exp, args.root, expected=expected)
        columns = DEFAULT_COLUMNS if args.columns is None else args.columns
        doc, n_rows = f"# {args.exp}\n\n{markdown_table(rows, columns)}", len(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.exp}_tables.md"
    path.write_text(doc)
    print(f"{n_rows} rows -> {path}")


if __name__ == "__main__":
    main()
