"""Collect benchmark v2 runs into results.csv and print method x tier tables (means over videos).

Usage: python realtime_tracking/tracking/aggregate.py [--out outputs/bench]
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
COLS = ["video", "object", "tier", "prompt", "method", "found", "J&F", "J", "F", "fps", "latency_p50_ms",
        "startup_ms", "first_frame", "frames_shown", "frames_total", "wrong_instance", "tex_jitter",
        "tex_jitter_gt", "tex_jitter_excess", "detector_calls", "inserts", "hard_resets"]
TIERS = {0: "category", 1: "attribute", 2: "relation", 3: "sentence", "-": "no text"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "outputs" / "bench")
    args = p.parse_args()
    rows = [json.loads(f.read_text()) for f in sorted(args.out.glob("*/*/*.json"))]
    if not rows:
        raise SystemExit(f"No runs under {args.out}")
    with open(args.out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    methods = sorted({r["method"] for r in rows}, key=lambda m: (m[0], m))
    tiers = [t for t in TIERS if any(r["tier"] == t for r in rows)]
    for metric, fmt in [("J&F", "{:.2f}"), ("fps", "{:.1f}"), ("startup_ms", "{:.0f}"),
                        ("wrong_instance", "{:.2f}"), ("tex_jitter_excess", "{:+.3f}")]:
        cell = defaultdict(list)
        for r in rows:
            v = r.get(metric)
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                cell[(r["method"], r["tier"])].append(v)
        print(f"\n{metric} (mean over videos)")
        print(f"{'method':12s}" + "".join(f"{TIERS[t]:>11s}" for t in tiers))
        for m in methods:
            vals = [fmt.format(np.mean(cell[(m, t)])) if cell[(m, t)] else "" for t in tiers]
            print(f"{m:12s}" + "".join(f"{v:>11s}" for v in vals))
    print(f"\n{len(rows)} runs -> {args.out / 'results.csv'}")


if __name__ == "__main__":
    main()
