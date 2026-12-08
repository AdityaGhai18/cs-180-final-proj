"""Run Experiment 11: a persistent, growing surfel model (``growmodel``) against the
Experiment 3-5 trackers on the same clips and metrics.

Usage:
    python scripts/run_exp11.py                      # evaluation clips (seed 1 synthetic + DAVIS)
    python scripts/run_exp11.py --dev                # development clips
    python scripts/run_exp11.py --clips turn_away    # subset by clip-id substring
    python scripts/run_exp11.py --methods growmodel  # subset by method-name substring
    python scripts/run_exp11.py --summary            # print the table from existing runs

Clips: Experiment 5's synthetic rows (cylinder/asymmetric x turntable/turn-and-return,
the 300-frame turn-away-and-return and occluder sweep) and DAVIS ``car-roundabout``
(TAP-Vid landmarks) with the ground-truth masks. YCB-Video and TMT are not included yet.

Methods (all quality runs, cached masks, ``write_videos`` off except ``--videos``):
  pnp, pnp_tri                   Exp 3 (fixed frame-0 shape, PnP)
  memory_keyframes_fixed_10      Exp 5 (keyframe surface memory)
  icp_p2plane_..._refreshed_...  Exp 4 (fresh per-frame depth, ICP to frame 0)
  growmodel_{grow,fixed,none}_dav2_rel_small   Exp 11
No parameters were tuned on these clips: growmodel's settings are the ones chosen on
DAVIS car-turn (not in this matrix).
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

from wrap3d.methods.schedules import FROZEN_TRIGGER_PARAMETERS
from wrap3d.methods import GrowModelMethod, IcpMethod, MemoryMethod, PnPMethod
from wrap3d.runner.matrix import ClipSpec, available_mask_sources, iter_clips, _synthetic, _davis
from wrap3d.runner.offline import RunConfig, run_offline
from wrap3d.runner.runlog import RUNS_DIR, write_json

EXPERIMENT = "exp11"
ICP_GRAD_THRESH, ICP_NORMAL_RADIUS = 3.0, 2.0   # Exp 4 dev freeze


def specs(dev: bool) -> list[ClipSpec]:
    syn = _synthetic([f"{s}_{t}" for s in ("cylinder", "asymmetric") for t in ("turntable", "turn_return")]
                     + ["asymmetric_turn_away_return_long", "asymmetric_occlude_return_long"])
    occ = "asymmetric_occlude_return_long"
    syn = [ClipSpec(c.loader, c.args, c.mask_sources, c.landmark_source, c.dev,
                    scoring_masks=("silhouette_gt", "occluder_gt") if occ in c.args["name"] else ())
           for c in syn]
    davis = [ClipSpec(c.loader, c.args, ["gt"], c.landmark_source, c.dev)
             for c in _davis("car-roundabout", ["gt"])]
    return [s for s in syn + davis if bool(s.dev) == dev or s.loader == "davis" and not dev]


METHODS = {
    "pnp": lambda: PnPMethod(depth_source="depthpro", seed=0),
    "pnp_tri": lambda: PnPMethod(depth_source="depthpro", seed=0, mapping="triplanar"),
    "memory_keyframes_fixed_10": lambda: MemoryMethod("keyframes", schedule="fixed_10",
                                                      depth_source="depthpro", seed=0),
    # Exp 5's headline row (frozen trigger thresholds). No timing nominals here, so
    # background jobs land with zero delay (favourable to memory).
    "memory_keyframes_triggered": lambda: MemoryMethod(
        "keyframes", schedule="triggered", trigger_parameters=dict(FROZEN_TRIGGER_PARAMETERS),
        depth_source="depthpro", seed=0),
    "icp_p2plane_reference_prev_refreshed_dav2_rel_small_triplanar": lambda: IcpMethod(
        "p2plane", target="reference", init="prev", geometry="refreshed",
        depth_source="dav2_rel_small", mapping="triplanar", seed=0,
        grad_thresh=ICP_GRAD_THRESH, normal_radius_voxels=ICP_NORMAL_RADIUS),
    "growmodel_grow_dav2_rel_small": lambda: GrowModelMethod("grow", "dav2_rel_small"),
    "growmodel_fixed_dav2_rel_small": lambda: GrowModelMethod("fixed", "dav2_rel_small"),
    "growmodel_none_dav2_rel_small": lambda: GrowModelMethod("none", "dav2_rel_small"),
}


def summarize(root: Path) -> list[dict]:
    rows = []
    for mj in sorted((root / EXPERIMENT).glob("**/metrics.json")):
        run = mj.parent
        meta = json.loads((run / "run.json").read_text())
        m = json.loads(mj.read_text())
        slip = m.get("slip") or {}
        img = m.get("image_slip_px") or {}
        cov = m.get("coverage") or {}
        pose = m.get("pose") or {}
        ms = []
        for line in open(run / "per_frame.jsonl"):
            r = json.loads(line)
            v = r.get("update_ms")
            if isinstance(v, (int, float)):
                ms.append(v)
        rows.append({
            "clip": meta.get("clip_id", run.parts[-4]), "method": meta.get("method", run.parts[-2]),
            "mask": meta.get("config", {}).get("mask_source"),
            "slip_med": slip.get("median"), "slip_p95": slip.get("p95"),
            "slip_missing": slip.get("missing_frac"),
            "img_slip_px": img.get("median"),
            "coverage": cov.get("mean") if isinstance(cov, dict) else cov,
            "lost": m.get("lost_frac"), "rot_err_med": pose.get("rot_deg_median"),
            "update_ms_med": sorted(ms)[len(ms) // 2] if ms else None, "run": str(run),
        })
    return rows


def print_table(rows: list[dict]) -> None:
    def f(v, p=3):
        return "-" if v is None else (f"{v:.{p}f}" if isinstance(v, float) else str(v))
    latest = {}
    for r in rows:
        latest[(r["clip"], r["method"])] = r          # sorted glob: last run wins
    print(f"{'clip':45s} {'method':62s} {'slip':>7s} {'p95':>7s} {'miss':>5s} {'imgpx':>6s} "
          f"{'cov':>5s} {'lost':>5s} {'rot°':>6s} {'ms':>6s}")
    for (clip, method), r in sorted(latest.items()):
        print(f"{clip:45s} {method:62s} {f(r['slip_med'])!s:>7s} {f(r['slip_p95'])!s:>7s} "
              f"{f(r['slip_missing'], 2)!s:>5s} {f(r['img_slip_px'], 2)!s:>6s} "
              f"{f(r['coverage'], 2)!s:>5s} {f(r['lost'], 2)!s:>5s} {f(r['rot_err_med'], 2)!s:>6s} "
              f"{f(r['update_ms_med'], 0)!s:>6s}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--clips", nargs="*", default=None)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--videos", action="store_true", help="write grid/material videos")
    ap.add_argument("--root", type=Path, default=RUNS_DIR)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        print_table(summarize(args.root))
        return 0

    chosen = [s for s in specs(args.dev)
              if not args.clips or any(c in s.clip_id for c in args.clips)]
    methods = {k: v for k, v in METHODS.items()
               if not args.methods or any(m in k for m in args.methods)}
    errors, done = [], []
    skipped: list[tuple[ClipSpec, str]] = []
    for clip, spec in iter_clips(EXPERIMENT, specs=chosen, skipped=skipped):
        intrinsics = "dataset" if clip.K is not None else "estimated"
        for mask in available_mask_sources(clip, spec):
            for name, make in methods.items():
                label = f"{mask} / {spec.landmark_source} / K={intrinsics}"
                cfg = RunConfig(experiment=EXPERIMENT, mask_source=mask,
                                landmark_source=spec.landmark_source, seed=0,
                                write_videos=args.videos, label=label,
                                intrinsics_mode=intrinsics, depth_source="depthpro")
                t0 = time.perf_counter()
                try:
                    run_dir = run_offline(clip, make(), cfg, out_root=args.root)
                except Exception as e:
                    errors.append({"clip": clip.id, "method": name, "error": f"{type(e).__name__}: {e}",
                                   "traceback": traceback.format_exc()})
                    print(f"ERROR {clip.id} {name}: {e}", flush=True)
                    continue
                done.append({"clip": clip.id, "method": name, "run": str(run_dir)})
                print(f"OK {clip.id} {name} {time.perf_counter() - t0:.1f}s -> {run_dir}", flush=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (args.root / EXPERIMENT).mkdir(parents=True, exist_ok=True)
    write_json(args.root / EXPERIMENT / f"manifest_{stamp}.json",
               {"runs": done, "errors": errors,
                "skipped": [{"clip": s.clip_id, "reason": r} for s, r in skipped]})
    print_table(summarize(args.root))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
