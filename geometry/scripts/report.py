"""Write results/<exp>_tables.md from the run directories.

    python scripts/report.py --exp exp1
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

from wrap3d.runner.report import DEFAULT_COLUMNS, collect_runs, markdown_table
from wrap3d.runner.runlog import RUNS_DIR

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--root", type=Path, default=RUNS_DIR, help="runs directory")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR)
    ap.add_argument("--columns", nargs="*", default=DEFAULT_COLUMNS)
    ap.add_argument("--clips", nargs="*", default=[], help="expected clip ids")
    ap.add_argument("--methods", nargs="*", default=[], help="expected method names")
    ap.add_argument("--labels", nargs="*", default=[""], help="expected labels (default: one empty label)")
    args = ap.parse_args()
    expected = list(itertools.product(args.clips, args.methods, args.labels)) or None
    rows = collect_runs(args.exp, args.root, expected=expected)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.exp}_tables.md"
    path.write_text(f"# {args.exp}\n\n{markdown_table(rows, args.columns)}")
    print(f"{len(rows)} rows -> {path}")


if __name__ == "__main__":
    main()
