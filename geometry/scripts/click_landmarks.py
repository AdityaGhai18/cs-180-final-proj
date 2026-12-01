"""Label landmarks by hand (writes annotations/<clip>/human.json).

    python scripts/click_landmarks.py tmt/dl_mugIII_s1 --annotator deena
    python scripts/click_landmarks.py tmt/dl_mugIII_s1 --annotator deena \\
        --prefill annotations/tmt__dl_mugIII_s1/cotracker3_pseudo.json

Keys: v then click = visible here; o = occluded; x = out of frame; n / p = next / previous
landmark (n past the last starts a new one); right / left = +-5 frames; s = save.
A prefill (e.g. CoTracker3 pseudo-labels) is drawn as guidance only; the saved human set (source
"human") holds just the entries set in this session.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from wrap3d.groundtruth.click_tool import ClickTool
from wrap3d.groundtruth.schema import load_landmarks

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_landmarks import _load_any  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip_id")
    ap.add_argument("--annotator", required=True)
    ap.add_argument("--prefill", type=Path)
    args = ap.parse_args()
    clip, _ = _load_any(args.clip_id)
    prefill = load_landmarks(args.prefill) if args.prefill else None
    ClickTool(clip, annotator=args.annotator, prefill=prefill).show()


if __name__ == "__main__":
    main()
