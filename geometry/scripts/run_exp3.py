"""Experiment 3: fixed shape tracked with PnP, with optional photometric refinement.

    python scripts/run_exp3.py --dev
    python scripts/run_exp3.py --all
    python scripts/run_exp3.py --replay --all
    python scripts/report.py --exp exp3
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from dataclasses import dataclass, replace
from pathlib import Path

from wrap3d.camera import transform
from wrap3d.data.clip import Clip
from wrap3d.depth import ALLOW_DOWNLOAD_ENV
from wrap3d.exp2.harness import true_object_mesh, true_pose
from wrap3d.mesh import Mesh
from wrap3d.methods import PnPMethod, PnPPhotometricMethod
from wrap3d.methods.pnp import DEPTH_SOURCES, DepthSource
from wrap3d.runner.matrix import EVAL_MATRIX, ClipSpec, available_mask_sources, iter_clips, load_spec
from wrap3d.runner.offline import RunConfig, run_offline
from wrap3d.runner.replay import run_replay
from wrap3d.runner.report import collect_runs
from wrap3d.runner.runlog import RUNS_DIR, write_json

EXPERIMENT = "exp3"
REPLAY_REPEATS = 3
GATE_CLIP = "synthetic/cylinder_turntable_seed0"
GATE_FRAMES = 30
GATE_SUFFIX = " / R20 first 30 frames"
FOCAL_CLIPS = {
    "synthetic/cylinder_turntable_seed1", "ycbv/000049_000003@159-559", "davis/car-roundabout",
}
PHOTOMETRIC_CLIPS = {
    "davis/car-shadow", "synthetic/cylinder_lighting_seed1", "synthetic/cylinder_turntable_seed1",
}
METHODS = {"pnp": PnPMethod, "pnp_photometric": PnPPhotometricMethod}


@dataclass(frozen=True)
class Condition:
    method: str
    depth: DepthSource
    intrinsics: str
    focal: float | None = None

    def label(self, mask: str, spec: ClipSpec) -> str:
        focal = f" / focal x{self.focal:g}" if self.focal is not None else ""
        control = " / control" if self.depth.startswith("gt_") or mask == "quad_from_corners" else ""
        return f"{mask} / {spec.landmark_source} / {self.depth} / K={self.intrinsics}{focal}{control}"


def conditions(spec: ClipSpec, mask: str, has_dataset_K: bool):
    """Base depth x K grid, with matched photometric pairs and a focal ablation."""
    modes = ("dataset", "estimated", "guess") if has_dataset_K else ("estimated", "guess")
    sources = DEPTH_SOURCES if spec.loader in {"synthetic", "ycbv"} else DEPTH_SOURCES[:2]
    methods = METHODS if spec.clip_id in PHOTOMETRIC_CLIPS else ("pnp",)
    for name in methods:
        for depth in sources:
            for mode in modes:
                yield Condition(name, depth, mode)
    # Keep the depth source and primary mask fixed to isolate focal sensitivity.
    if spec.clip_id in FOCAL_CLIPS and mask == spec.mask_sources[0]:
        for focal in (0.8, 1.2):
            yield Condition("pnp", "depthpro", modes[0], focal)


def geometry_control(clip: Clip, source: DepthSource) -> dict:
    """Attach privileged data only for the requested control, in the frame-0 camera."""
    if source == "gt_depth":
        # YCB-V has no rendered depth: its "gt_depth" is the Kinect sensor depth (holes, noise).
        sensor = clip.meta.get("sensor_depth")
        if sensor is not None:
            return {"gt_depth": sensor[0], "gt_depth_kind": "sensor"}
        return {"gt_depth": clip.dense_gt.frame(0).depth, "gt_depth_kind": "rendered"}
    if source == "gt_mesh":
        mesh = true_object_mesh(clip)
        return {"gt_mesh": Mesh(transform(true_pose(clip, 0), mesh.vertices), mesh.faces)}
    return {}


def config(spec: ClipSpec, mask: str, condition: Condition, controls: dict, *, videos: bool,
           label_suffix: str = "") -> RunConfig:
    return RunConfig(
        experiment=EXPERIMENT, mask_source=mask, landmark_source=spec.landmark_source,
        seed=0, write_videos=videos, label=condition.label(mask, spec) + label_suffix,
        intrinsics_mode=condition.intrinsics, focal_perturb=condition.focal,
        depth_source=condition.depth if not controls else None, controls=controls,
        mask_control=mask == "quad_from_corners",
    )


def run_gate(root: Path) -> dict:
    """Run the catalog R20 calibration gate with the frozen PnP thresholds."""
    spec = next(s for s in EVAL_MATRIX[EXPERIMENT] if s.clip_id == GATE_CLIP)
    clip, _ = load_spec(spec)
    if clip.n_frames < GATE_FRAMES:
        raise ValueError(f"R20 needs {GATE_FRAMES} frames, but {clip.id} has {clip.n_frames}")
    ids = range(GATE_FRAMES)
    landmarks = clip.landmarks[spec.landmark_source]
    # Keep later observations out of the gate's missing-landmark denominator.
    limited = replace(landmarks, frames=list(ids), landmarks=[
        replace(lm, track={t: entry for t, entry in lm.track.items() if t in ids})
        for lm in landmarks.landmarks if lm.first_frame in ids
    ])
    clip = replace(clip, frames=clip.frames[:GATE_FRAMES], timestamps=clip.timestamps[:GATE_FRAMES],
                   masks={k: seq[:GATE_FRAMES] for k, seq in clip.masks.items()},
                   landmarks={spec.landmark_source: limited})
    condition = Condition("pnp", "gt_depth", "dataset")
    cfg = config(spec, "gt", condition, geometry_control(clip, condition.depth), videos=False,
                 label_suffix=GATE_SUFFIX)
    path = run_offline(clip, PnPMethod(depth_source="gt_depth", seed=cfg.seed), cfg, out_root=root)
    metrics = json.loads((path / "metrics.json").read_text())
    rot = (metrics["pose"] or {}).get("rot_deg_p95")
    slip = (metrics["slip"] or {}).get("median")
    lost = metrics["lost_frac"]
    passed = rot is not None and slip is not None and rot < 1.0 and slip < 0.02 and lost == 0.0
    evidence = {"run_dir": path, "rot_deg_p95": rot, "slip_median": slip, "lost_frac": lost,
                "passed": passed}
    write_json(path / "r20_gate.json", evidence)
    print(f"R20 {'passed' if passed else 'failed'}: rotation p95={rot} deg, slip={slip} tiles, "
          f"lost fraction={lost} -> {path}", flush=True)
    return evidence


def run(args) -> int:
    out = args.root / EXPERIMENT
    out.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y%m%d-%H%M%S")
    specs = [s for s in EVAL_MATRIX[EXPERIMENT] if not args.dev or s.dev]
    if args.clips:
        specs = [s for s in specs if any(fragment in s.clip_id for fragment in args.clips)]
    skipped, errors = [], []
    n_ok = 0
    gate = None
    if args.dev and not args.replay and (args.gate_only or any(s.clip_id == GATE_CLIP for s in specs)):
        gate = run_gate(args.root)
        if not gate["passed"]:
            return 1
    if args.gate_only:
        return 0
    done = set()
    if args.skip_done:
        done = {(r["clip"], r["method"], r["label"])
                for r in collect_runs(EXPERIMENT, args.root, replay_repeats=REPLAY_REPEATS)
                if (r.get("replay.fps") is not None if args.replay else "timing_ms.update_p50" in r)}
    for clip, spec in iter_clips(EXPERIMENT, specs=specs, skipped=skipped):
        controls_by_source = {}
        for mask in available_mask_sources(clip, spec):
            for condition in conditions(spec, mask, clip.K is not None):
                label = condition.label(mask, spec)
                if (clip.id, condition.method, label) in done:
                    continue
                started_run = time.perf_counter()
                try:
                    if condition.depth not in controls_by_source:
                        controls_by_source[condition.depth] = geometry_control(clip, condition.depth)
                    videos = (not args.replay and condition.depth == "depthpro" and condition.focal is None
                              and condition.intrinsics == ("dataset" if clip.K is not None else "estimated")
                              and mask == spec.mask_sources[0] and clip.id in PHOTOMETRIC_CLIPS | FOCAL_CLIPS)
                    cfg = config(spec, mask, condition, controls_by_source[condition.depth], videos=videos)
                    method = METHODS[condition.method](depth_source=condition.depth, seed=cfg.seed)
                    if args.replay:
                        path = run_replay(clip, method, cfg, repeats=REPLAY_REPEATS, out_root=args.root)
                    else:
                        path = run_offline(clip, method, cfg, out_root=args.root)
                except Exception as e:  # Preserve the rest of the matrix and record the failed condition.
                    errors.append({"clip": clip.id, "method": condition.method, "label": label,
                                   "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
                    print(f"ERROR {clip.id} {condition.method} [{label}]: {e}", flush=True)
                    continue
                n_ok += 1
                print(f"{clip.id} {condition.method} [{label}] {time.perf_counter() - started_run:.1f}s "
                      f"-> {path}", flush=True)
    write_json(out / f"manifest_{started}.json", {
        "mode": "replay" if args.replay else "offline", "dev_only": args.dev, "clips": args.clips,
        "repeats": REPLAY_REPEATS if args.replay else None, "n_ok": n_ok, "r20_gate": gate,
        "errors": errors, "skipped": [{"clip": s.clip_id, "landmark_source": s.landmark_source,
                                        "reason": reason} for s, reason in skipped],
    })
    print(f"Done: {n_ok} runs, {len(errors)} errors, {len(skipped)} skips", flush=True)
    return int(bool(errors))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    split = ap.add_mutually_exclusive_group(required=True)
    split.add_argument("--dev", action="store_true", help="development clips and the R20 gate")
    split.add_argument("--all", action="store_true", help="all clips and applicable conditions")
    ap.add_argument("--replay", action="store_true", help="measure replay timing (three repeats)")
    ap.add_argument("--gate-only", action="store_true", help="run just the 30-frame R20 control")
    ap.add_argument("--clips", nargs="+", default=[], help="restrict the matrix by clip ID substring")
    ap.add_argument("--skip-done", action="store_true", help="resume by skipping completed conditions")
    ap.add_argument("--root", type=Path, default=RUNS_DIR)
    args = ap.parse_args()
    if args.gate_only and (not args.dev or args.replay or args.clips):
        ap.error("--gate-only needs --dev and cannot be combined with --replay or --clips")
    # An inherited download opt-in must not turn matrix execution into a network fetch.
    os.environ[ALLOW_DOWNLOAD_ENV] = "0"
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
