"""Tune and freeze Experiment 8's ``pnp_maskless`` thresholds (ruling Q31).

Usage (from ``geometry/``):
    python scripts/tune_exp8.py            # tune on the dev clip and freeze
    python scripts/tune_exp8.py --dry-run  # print the record, write nothing

``tau_occ`` is grid-searched on ``asymmetric_occlude_return_long_seed0`` (frame-0 Depth
Pro depth from the cache) and ``tau_edge`` is the p95 edge chamfer on that clip's
well-tracked frames; the record goes to ``data/cache/exp8_thresholds.json``. The clip
and the Depth Pro cache must already exist locally.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from wrap3d.data.synthetic import load_synthetic
from wrap3d.methods.maskless import DEV_CLIP, THRESHOLDS_PATH, freeze_thresholds, tune_thresholds
from wrap3d.runner.runlog import jsonable

CLIP_DIR = Path(__file__).resolve().parents[1] / "data" / "synthetic" / DEV_CLIP


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="print the record without freezing it")
    args = ap.parse_args()
    if not (CLIP_DIR / "scene.json").exists():
        raise SystemExit(f"{CLIP_DIR} not generated (python scripts/make_synthetic.py)")
    record = tune_thresholds(load_synthetic(CLIP_DIR))
    print(json.dumps(jsonable(record), indent=2))
    if not args.dry_run:
        print(f"frozen to {freeze_thresholds(record)}")
    else:
        print(f"dry run: {THRESHOLDS_PATH} not written")


if __name__ == "__main__":
    main()
