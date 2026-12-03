"""Experiment 1 (2D tracking baselines): every method x clip x mask source, then tables.

    python scripts/run_exp1.py --dev                      # development clips only
    python scripts/run_exp1.py --all                      # every clip in EVAL_MATRIX["exp1"]
    python scripts/run_exp1.py --replay --all             # replay timing, 3 repeats
    python scripts/run_exp1.py --report                   # results/exp1_tables.md
    python scripts/run_exp1.py --dev --lk-win 15 --lk-levels 2   # tuning -> runs/exp1_tune

Methods: bbox, homography, mesh2d, flow (DIS), flow_farneback. Each run is labelled
"<mask source> / <landmark source>", so the report keeps mask sources and the mug's two
landmark sets apart; the corner quadrilateral (``quad_from_corners``) is a labelled control.
The mug is run last (its CoTracker3 pseudo-labels were produced alongside this task).
Clips whose data is missing are skipped and listed in ``runs/<exp>/skipped.json``.

Videos (``--videos policy``, the default) are written only for one evaluation clip per
dataset (``VIDEO_CLIPS``); every run still writes its ``failures/`` PNGs.
``--skip-done`` skips (clip, method, label) combinations that already have a complete run.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import traceback
from pathlib import Path

from wrap3d.features import LKTracker
from wrap3d.methods import BBoxMethod, FlowMethod, HomographyMethod, Mesh2DMethod
from wrap3d.runner.matrix import EVAL_MATRIX, ClipSpec, available_mask_sources, iter_clips
from wrap3d.runner.offline import RunConfig, run_offline
from wrap3d.runner.replay import run_replay
from wrap3d.runner.report import DEFAULT_COLUMNS, collect_runs, markdown_table
from wrap3d.runner.runlog import RUNS_DIR, write_json

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
METHODS = ["bbox", "homography", "mesh2d", "flow", "flow_farneback"]
LK_METHODS = {"homography", "mesh2d"}
QUAD_MASK = "quad_from_corners"   # corner quadrilateral: a labelled control (plan §100)
VIDEO_CLIPS = {"synthetic/cylinder_turntable_seed1", "kubric/movi_e_2343",
               "ycbv/000049_000003@159-559", "tmt/dl_mugIII_s1", "pot/V06_2",
               "davis/car-roundabout"}
GROUPS = [("Synthetic", "synthetic/"), ("Kubric MOVi-E", "kubric/"), ("YCB-Video", "ycbv/"),
          ("TMT", "tmt/"), ("POT-280", "pot/"), ("DAVIS", "davis/")]
COLUMNS = ["split"] + DEFAULT_COLUMNS[:3] + [
    "slip.median", "slip.p95", "slip.missing_frac", "image_slip_px.median",
    "distortion.logdet_median", "distortion.aniso_median",
    "coverage.mean", "coverage.frac_below_0_5", "coverage_gt.mean",
    "jumps.per_100_frames", "lost_frac", "preservation_changed_px", "timing_ms.update_p50", "timing_ms.update_p95",
    "replay.fps", "replay.latency_p50_ms", "replay.latency_p95_ms", "replay.device"]


def make_method(name: str, lk: dict):
    tracker = LKTracker(**lk) if lk else None
    if name == "bbox":
        return BBoxMethod()
    if name == "homography":
        return HomographyMethod(tracker=tracker)
    if name == "mesh2d":
        return Mesh2DMethod(tracker=tracker)
    if name == "flow":
        return FlowMethod("dis")
    if name == "flow_farneback":
        return FlowMethod("farneback")
    raise ValueError(f"unknown method {name!r}; expected one of {METHODS}")


def run_label(mask_source: str, spec: ClipSpec, lk: dict | None = None) -> str:
    label = f"{mask_source} / {spec.landmark_source}"
    return label + "".join(f" / lk_{k}={v}" for k, v in sorted((lk or {}).items()))


def done_keys(exp_dir: Path, replay: bool) -> set[tuple[str, str, str]]:
    """(clip, method, label) with a complete offline run (or a replay run, if ``replay``)."""
    keys = set()
    for d in exp_dir.glob("*/*/*"):
        f = d / ("replay.json" if replay else "run.json")
        if not f.is_file():
            continue
        doc = json.loads(f.read_text())
        if not replay and doc.get("status") != "complete":
            continue
        keys.add((d.parents[1].name.replace("__", "/"), d.parent.name,
                  (doc.get("config") or {}).get("label") or ""))
    return keys


def ordered(specs: list[ClipSpec]) -> list[ClipSpec]:
    """Matrix order, with the mug moved to the end."""
    return sorted(specs, key=lambda s: s.clip_id == "tmt/dl_mugIII_s1")


def select(args) -> list[ClipSpec]:
    specs = EVAL_MATRIX["exp1"]
    if args.dev:
        specs = [s for s in specs if s.dev]
    if args.clips:
        specs = [s for s in specs if any(c in s.clip_id for c in args.clips)]
    return ordered(specs)


def run(args) -> None:
    exp_dir = Path(args.root) / args.exp
    exp_dir.mkdir(parents=True, exist_ok=True)
    lk = {k: v for k, v in (("win", args.lk_win), ("levels", args.lk_levels)) if v is not None}
    done = done_keys(exp_dir, args.replay) if args.skip_done else set()
    skipped: list[tuple[ClipSpec, str]] = []
    errors = []
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    n_ok = 0
    for clip, spec in iter_clips("exp1", specs=select(args), skipped=skipped):
        for mask in available_mask_sources(clip, spec):
            if args.masks and mask not in args.masks:
                continue
            label = run_label(mask, spec, lk)
            for name in args.methods:
                if (clip.id, name, label) in done:
                    continue
                if lk and name not in LK_METHODS:
                    continue
                videos = args.videos == "all" or (args.videos == "policy" and clip.id in VIDEO_CLIPS
                                                   and mask == spec.mask_sources[0]
                                                   and spec.landmark_source != "cotracker3_pseudo")
                cfg = RunConfig(experiment=args.exp, mask_source=mask,
                                landmark_source=spec.landmark_source, seed=0,
                                write_videos=videos and not args.replay, label=label,
                                mask_control=mask == QUAD_MASK)
                t0 = time.perf_counter()
                try:
                    method = make_method(name, lk)
                    if args.replay:
                        out = run_replay(clip, method, cfg, repeats=args.repeats, out_root=args.root)
                    else:
                        out = run_offline(clip, method, cfg, out_root=args.root)
                    n_ok += 1
                    print(f"[{time.strftime('%H:%M:%S')}] ok {clip.id} {name} [{label}] "
                          f"{time.perf_counter() - t0:.1f}s -> {out}", flush=True)
                except Exception as e:  # one failure must not stop the matrix; it is logged
                    errors.append({"clip": clip.id, "method": name, "label": label,
                                   "error": f"{type(e).__name__}: {e}",
                                   "traceback": traceback.format_exc()})
                    print(f"[{time.strftime('%H:%M:%S')}] ERROR {clip.id} {name} [{label}]: "
                          f"{type(e).__name__}: {e}", flush=True)
    write_json(exp_dir / f"manifest_{time.strftime('%Y%m%d-%H%M%S')}.json", {
        "started": started, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "replay" if args.replay else "offline", "dev_only": args.dev, "clips": args.clips,
        "methods": args.methods, "lk_overrides": lk, "repeats": args.repeats if args.replay else None,
        "videos": args.videos, "n_ok": n_ok, "errors": errors,
        "skipped": [{"clip": s.clip_id, "landmark_source": s.landmark_source, "reason": r}
                    for s, r in skipped]})
    if skipped:
        prev = exp_dir / "skipped.json"
        rows = json.loads(prev.read_text()) if prev.is_file() else []
        seen = {(r["clip"], r["landmark_source"], r["reason"]) for r in rows}
        rows += [{"clip": s.clip_id, "landmark_source": s.landmark_source, "reason": r}
                 for s, r in skipped if (s.clip_id, s.landmark_source, r) not in seen]
        write_json(prev, rows)
    print(f"done: {n_ok} runs, {len(errors)} errors, {len(skipped)} skips")


def _summary(rows: list[dict], metric: str) -> str:
    """Median over evaluation clips of ``metric``, per dataset group (rows) x method (cols).

    Uses each clip's headline mask source (the first in its spec) and its matrix landmark set.
    """
    lines = ["| dataset | " + " | ".join(METHODS) + " |", "|---" * (len(METHODS) + 1) + "|"]
    for group, prefix in GROUPS:
        cells = []
        for m in METHODS:
            v = [r[metric] for r in rows if r["clip"].startswith(prefix) and r["method"] == m
                 and r["split"] == "eval" and r.get("headline") and r.get(metric) is not None]
            cells.append(f"{statistics.median(v):.3g} (n={len(v)})" if v else "")
        lines.append(f"| {group} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def report(args) -> None:
    specs = EVAL_MATRIX["exp1"]
    meta = {}
    for s in specs:
        for i, mask in enumerate(s.mask_sources):
            meta[(s.clip_id, run_label(mask, s))] = (s, i == 0)
    expected = [(cid, m, label) for (cid, label) in meta for m in METHODS]
    rows = collect_runs(args.exp, args.root, expected=expected)
    for r in rows:
        s, head = meta.get((r["clip"], r["label"]), (None, False))
        r["split"] = "" if s is None else ("dev" if s.dev else "eval")
        r["headline"] = head and s is not None and s.landmark_source != "cotracker3_pseudo"
    order = {k: i for i, k in enumerate(meta)}
    rows.sort(key=lambda r: (order.get((r["clip"], r["label"]), 1e9), METHODS.index(r["method"])
                             if r["method"] in METHODS else 99))
    out = [f"# {args.exp} tables\n",
           "Generated by `python scripts/run_exp1.py --report` from the run directories under "
           f"`geometry/runs/{args.exp}/`. `split` marks development (tuning) clips. Empty cells: "
           "metric not defined for that clip (e.g. distortion without dense ground truth) or run "
           "missing (no `run_dir`). Slip and jumps are in texture tiles; `jumps` counts per 100 "
           "frames. Replay is wrapping only, on cached masks, median of 3 repeats.\n"]
    for metric, title in (("slip.median", "median slip (tiles)"),
                          ("slip.p95", "p95 slip (tiles)"),
                          ("slip.missing_frac", "fraction of visible landmark observations without valid UVs"),
                          ("coverage.mean", "mean valid coverage"),
                          ("distortion.logdet_median", "median |log area stretch|"),
                          ("replay.fps", "replay fps"),
                          ("replay.latency_p95_ms", "replay p95 latency (ms)")):
        out.append(f"## Summary: {title}, median over evaluation clips\n\n"
                   "Headline mask source per clip (first listed), matrix landmark set; "
                   "n = clips with a value.\n\n" + _summary(rows, metric))
    for group, prefix in GROUPS:
        g = [r for r in rows if r["clip"].startswith(prefix)]
        out.append(f"## {group}\n\n" + markdown_table(g, COLUMNS + ["run_dir"]))
    skipped = Path(args.root) / args.exp / "skipped.json"
    if skipped.is_file():
        out.append("## Skipped\n\n" + "\n".join(f"- {r['clip']} ({r['landmark_source']}): {r['reason']}"
                                                  for r in json.loads(skipped.read_text())) + "\n")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{args.exp}_tables.md"
    path.write_text("\n".join(out))
    print(f"{len(rows)} rows -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--dev", action="store_true", help="development clips only")
    which.add_argument("--all", action="store_true", help="every clip in the matrix")
    which.add_argument("--report", action="store_true", help="write results/<exp>_tables.md")
    ap.add_argument("--replay", action="store_true", help="replay timing instead of offline runs")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--clips", nargs="*", default=[], help="only clip ids containing one of these")
    ap.add_argument("--methods", nargs="*", default=METHODS, choices=METHODS)
    ap.add_argument("--masks", nargs="*", default=[], help="only these mask sources")
    ap.add_argument("--videos", choices=["policy", "all", "none"], default="policy")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--lk-win", type=int, help="tuning: LK window (homography, mesh2d only)")
    ap.add_argument("--lk-levels", type=int, help="tuning: LK pyramid levels")
    ap.add_argument("--exp", default=None, help="experiment dir (default exp1; exp1_tune with --lk-*)")
    ap.add_argument("--root", type=Path, default=RUNS_DIR)
    args = ap.parse_args()
    tuning = args.lk_win is not None or args.lk_levels is not None
    if tuning and not args.dev:
        ap.error("--lk-win/--lk-levels are for tuning and need --dev")
    args.exp = args.exp or ("exp1_tune" if tuning else "exp1")
    if args.report:
        report(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
