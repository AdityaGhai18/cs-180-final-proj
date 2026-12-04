"""Record MASt3R-SLAM's Experiment 9 status (spec 8.9, Task G2). Main environment, no model.

Spec 8.9 asks for one install attempt on the Mac. The user did not approve that attempt, so
nothing is cloned, installed or downloaded; this script only writes the status record
``data/cache/ff3d/mast3r_slam/meta.json`` (``runnable: null``, ``status: "not attempted"``) that
the Experiment 9 report reads. Run from ``geometry/``::

    python scripts/ff3d/mast3r_slam_status.py
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

GEOMETRY = Path(__file__).resolve().parents[2]
CACHE_ROOT = GEOMETRY / "data" / "cache"
MODEL_KEY = "ff3d/mast3r_slam"
REPOSITORY = "rmurai0610/MASt3R-SLAM"
REPOSITORY_COMMIT = "e6f4e3d"
REASON = (
    "install attempt not approved by the user, so nothing was cloned, installed or downloaded; "
    f"the repository's README ({REPOSITORY} @ {REPOSITORY_COMMIT}) requires PyTorch built for a "
    "matching CUDA version (its matching kernels are CUDA extensions), which Apple silicon "
    "(MPS) does not provide; no GPU node is used (decision-log row 9)"
)


def status_record() -> dict:
    return {"model": MODEL_KEY, "runnable": None, "status": "not attempted", "reason": REASON,
            "repository": REPOSITORY, "repository_commit": REPOSITORY_COMMIT,
            "install_attempted": False, "error": None,
            "recorded": datetime.now(timezone.utc).isoformat()}


def write_status(root: Path = CACHE_ROOT) -> Path:
    path = Path(root) / MODEL_KEY / "meta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(status_record(), indent=2))
    os.replace(tmp, path)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    args = ap.parse_args(argv)
    print(f"MASt3R-SLAM: not attempted -> {write_status(args.cache_root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
