"""Run Experiment 12: Exp 5 keyframe memory with per-frame depth fitting for surface
extension (``depthfit``), against PnP, Exp 5 memory and Exp 11's growing model.

Same clips, flags and table as ``run_exp11.py`` (``--dev --clips --methods --videos --root
--summary``); runs go to ``runs/exp12``.

Methods:
  pnp_tri                       Exp 3 (fixed frame-0 shape)
  memory_keyframes_fixed_10     Exp 5
  memory_keyframes_triggered    Exp 5 headline (frozen trigger thresholds)
  depthfit_fixed_10             Exp 12, same schedule as memory fixed_10 (isolates the fit)
  depthfit_fixed_5              Exp 12, extension every 5 frames
  depthfit_triggered            Exp 12, Exp 5's frozen trigger
  depthfit2_fixed_5             Exp 12 + seam fix (full-res, overlapping extension mesh)
  growmodel_grow_dav2_rel_small Exp 11
Real time (Exp 5's protocol):
  --timing     wall-clock playback at 30 fps with a real background thread (frames are
               skipped when the method falls behind); writes runs/exp12_rt/.../realtime.json.
               Cached depth is not free here: each cache hit sleeps for the inference ms
               recorded when that frame was computed (RTX 2080 Ti), so depth jobs and
               per-frame depth (growmodel) pay for Depth Anything.
  --quality-rt offline quality runs whose background jobs land after the median job time
               measured by --timing (runs/exp12_rtq/).
Plain quality runs (no flag) deliver background jobs with zero delay.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_exp11 as base  # noqa: E402

from wrap3d.methods.depthfit import DepthFitMemoryMethod  # noqa: E402

base.EXPERIMENT = "exp12"
base.__doc__ = __doc__
base.METHODS = {
    "pnp_tri": base.METHODS["pnp_tri"],
    "memory_keyframes_fixed_10": base.METHODS["memory_keyframes_fixed_10"],
    "memory_keyframes_triggered": base.METHODS["memory_keyframes_triggered"],
    "depthfit_fixed_10": lambda: DepthFitMemoryMethod("fixed_10", depth_source="depthpro", seed=0),
    "depthfit_fixed_5": lambda: DepthFitMemoryMethod("fixed_5", depth_source="depthpro", seed=0),
    "depthfit_triggered": lambda: DepthFitMemoryMethod("triggered", depth_source="depthpro", seed=0),
    "depthfit2_fixed_5": lambda: DepthFitMemoryMethod("fixed_5", seam=True, depth_source="depthpro", seed=0),
    "growmodel_grow_dav2_rel_small": base.METHODS["growmodel_grow_dav2_rel_small"],
}



def _simulate_inference() -> None:
    """Make cached depth cost its recorded inference time (timing runs only)."""
    import time
    from wrap3d import depth as depth_mod
    orig = depth_mod.FrameDepthProvider.__call__

    def call(self, source, t):
        r = orig(self, source, t)
        if getattr(r, "cache_hit", False) and r.ms and r.ms > 0:
            time.sleep(r.ms / 1000.0)
        return r
    depth_mod.FrameDepthProvider.__call__ = call


def realtime_main(argv: list[str]) -> int:
    import argparse
    import json
    from wrap3d.runner.matrix import available_mask_sources, iter_clips
    from wrap3d.runner.offline import RunConfig, run_offline
    from wrap3d.runner.realtime import measure_nominal_ms, run_realtime
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--quality-rt", action="store_true")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--methods", nargs="*")
    ap.add_argument("--videos", action="store_true")
    ap.add_argument("--root", type=Path, default=base.RUNS_DIR)
    a = ap.parse_args(argv)
    if a.timing:
        _simulate_inference()
    chosen = [s for s in base.specs(False) if not a.clips or any(c in s.clip_id for c in a.clips)]
    methods = {k: v for k, v in base.METHODS.items()
               if not a.methods or any(m in k for m in a.methods)}
    for clip, spec in iter_clips("exp12", specs=chosen):
        intr = "dataset" if clip.K is not None else "estimated"
        for mask in available_mask_sources(clip, spec):
            for name, make in methods.items():
                method = make()
                exp = "exp12_rt" if a.timing else "exp12_rtq"
                nominal = {}
                if a.quality_rt:
                    rt = sorted((a.root / "exp12_rt" / clip.id.replace("/", "__")).glob(
                        f"{method.name}*/*/realtime.json"))
                    if not rt:
                        print(f"SKIP {clip.id} {name}: no timing run", flush=True)
                        continue
                    nominal = measure_nominal_ms(rt[-1])
                cfg = RunConfig(experiment=exp, mask_source=mask, landmark_source=spec.landmark_source,
                                seed=0, write_videos=a.videos, label=f"{mask} / {spec.landmark_source}",
                                intrinsics_mode=intr, depth_source="depthpro", nominal_ms=nominal)
                if a.timing:
                    d = run_realtime(clip, method, cfg, worker_kind="thread", repeats=a.repeats,
                                     fps=30.0, out_root=a.root)
                    doc = json.loads((d / "realtime.json").read_text())
                    rep = doc["per_repeat"][0]
                    print(f"RT {clip.id} {name}: fps {doc['fps']:.1f}  processed "
                          f"{rep['n_frames_processed']}/{clip.n_frames}  latency p50 "
                          f"{doc['latency_p50_ms']:.0f} ms  p95 {doc['latency_p95_ms']:.0f} ms  "
                          f"jobs {len(rep['per_job'])}  nominal {doc['nominal_ms']}", flush=True)
                else:
                    d = run_offline(clip, method, cfg, out_root=a.root)
                    print(f"RTQ {clip.id} {name} nominal {nominal} -> {d}", flush=True)
    return 0


if __name__ == "__main__":
    if "--timing" in sys.argv or "--quality-rt" in sys.argv:
        raise SystemExit(realtime_main(sys.argv[1:]))
    raise SystemExit(base.main())
