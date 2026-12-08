"""Generate synthetic scenes into data/synthetic/<name>/.

    python scripts/make_synthetic.py --all
    python scripts/make_synthetic.py cylinder_turntable_seed0 plane_tilt_seed1
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from pathlib import Path

from wrap3d.synthetic.catalog import CATALOG
from wrap3d.synthetic.generate import generate_scene

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "synthetic"


def _one(args: tuple[str, str]) -> tuple[str, float]:
    name, out = args
    t0 = time.perf_counter()
    generate_scene(CATALOG[name], out)
    return name, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="CATALOG names")
    ap.add_argument("--all", action="store_true", help="generate every CATALOG scene")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=min(6, mp.cpu_count()))
    args = ap.parse_args()

    names = list(CATALOG) if args.all else args.names
    unknown = [n for n in names if n not in CATALOG]
    if unknown or not names:
        ap.error(f"unknown scene(s) {unknown}" if unknown else "give scene names or --all")
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    jobs = [(n, str(args.out)) for n in names]
    if args.workers <= 1:
        results = map(_one, jobs)
    else:
        pool = mp.get_context("spawn").Pool(args.workers)
        results = pool.imap_unordered(_one, jobs)
    for i, (name, sec) in enumerate(results, 1):
        print(f"[{i}/{len(names)}] {name}: {sec:.1f} s", flush=True)
    print(f"done: {len(names)} scenes in {time.perf_counter() - t0:.0f} s -> {args.out}")


if __name__ == "__main__":
    main()
