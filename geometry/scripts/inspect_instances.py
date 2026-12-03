"""Write one overlay PNG per DAVIS palette instance id, to pick ``DAVIS_TARGETS``.

    python scripts/inspect_instances.py car-shadow [more clips...]

Each PNG shows frames 0, T/2 and T-1 (half size) with that id's ground-truth mask
tinted red. Output: data/inspect/davis/<clip>/id<k>.png (not committed).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from wrap3d.data.davis import DAVIS_ROOT, load_davis, read_palette
from wrap3d.data.masks import mask_overlay

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "inspect" / "davis"


def instance_ids(name: str, root: Path) -> list[int]:
    paths = sorted((root / "Annotations/480p" / name).glob("*.png"))
    if not paths:
        raise SystemExit(f"no annotations for {name} under {root}")
    return sorted({int(i) for p in paths for i in np.unique(read_palette(p))} - {0})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--root", type=Path, default=DAVIS_ROOT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    for name in args.clips:
        ids = instance_ids(name, args.root)
        out_dir = args.out / name
        out_dir.mkdir(parents=True, exist_ok=True)
        for k in ids:
            clip = load_davis(name, k, root=args.root)
            ts = sorted({0, clip.n_frames // 2, clip.n_frames - 1})
            tiles = []
            for t in ts:
                m = clip.masks["gt"][t]
                tile = mask_overlay(clip.frame(t), m)
                tile = cv2.resize(tile, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                cv2.putText(tile, f"{name} id={k} t={t} px={int(m.sum())}", (6, 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                tiles.append(tile)
            path = out_dir / f"id{k}.png"
            cv2.imwrite(str(path), cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))
            print(f"{name} id {k}: {path}")


if __name__ == "__main__":
    main()
