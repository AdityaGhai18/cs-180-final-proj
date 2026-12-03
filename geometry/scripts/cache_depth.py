"""Precompute depth (and the Depth Pro K estimate) into data/cache/.

    python scripts/cache_depth.py data/synthetic/cylinder_turntable_seed0 --source depthpro
    python scripts/cache_depth.py data/synthetic/* --source dav2_metric --frames 0 10 20
    python scripts/cache_depth.py data/synthetic/plane_tilt_seed1 --estimate-K

Clips are synthetic scene directories for now; later loaders add their own
inputs. Without ``--frames`` every frame is cached.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from wrap3d.data.synthetic import load_synthetic
from wrap3d.depth import DEPTH_SOURCES, cached_depth, resolve_depth_model
from wrap3d.intrinsics import estimate_from_first_frame


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+", type=Path, help="synthetic scene directories")
    ap.add_argument("--source", choices=DEPTH_SOURCES, default="depthpro")
    ap.add_argument("--frames", type=int, nargs="*", help="frame indices (default: all)")
    ap.add_argument("--estimate-K", action="store_true",
                    help="also cache the Depth Pro first-frame intrinsics estimate")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    for path in args.clips:
        clip = load_synthetic(path)
        name = resolve_depth_model(clip, args.source)
        frames = args.frames if args.frames is not None else range(clip.n_frames)
        for t in frames:
            r = cached_depth(clip, name, t)
            print(f"{clip.id} t={t} {r.model_id} {r.kind} device={r.device} ms={r.ms:.0f}",
                  flush=True)
        if args.estimate_K:
            K = estimate_from_first_frame(clip)
            print(f"{clip.id} K fx={K.fx:.1f} source={K.source}")


if __name__ == "__main__":
    main()
