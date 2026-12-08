"""Tune and freeze Experiment 8's ``pnp_maskless`` thresholds (ruling Q31).

Usage (from ``geometry/``):
    python scripts/tune_exp8.py            # tune on the dev clip and freeze
    python scripts/tune_exp8.py --dry-run  # print the record, write nothing

``tau_occ`` is grid-searched on ``asymmetric_occlude_return_long_seed0`` (static, card)
under false-occlusion constraints on it and on ``asymmetric_turntable_seed0`` (turning,
no occluder), with frame-0 Depth Pro depth from the cache (ruling Q33); ``tau_edge`` is
the p95 edge chamfer over both clips' well-tracked frames. The record goes to
``data/cache/exp8_thresholds.json``. The clips and the Depth Pro cache must already exist
locally.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from wrap3d.data.synthetic import load_synthetic
from wrap3d.methods.maskless import THRESHOLDS_PATH
from wrap3d.runner.exp8_tuning import (DEV_CLIP, MOVING_DEV_CLIP, freeze_thresholds,
                                       tune_thresholds)
from wrap3d.runner.runlog import jsonable

SYNTHETIC = Path(__file__).resolve().parents[1] / "data" / "synthetic"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="print the record without freezing it")
    args = ap.parse_args()
    clips = []
    for name in (DEV_CLIP, MOVING_DEV_CLIP):
        if not (SYNTHETIC / name / "scene.json").exists():
            raise SystemExit(f"{SYNTHETIC / name} not generated (python scripts/make_synthetic.py)")
        clips.append(load_synthetic(SYNTHETIC / name))
    record = tune_thresholds(*clips)
    print(json.dumps(jsonable(record), indent=2))
    if not args.dry_run:
        print(f"frozen to {freeze_thresholds(record)}")
    else:
        print(f"dry run: {THRESHOLDS_PATH} not written")


if __name__ == "__main__":
    main()
