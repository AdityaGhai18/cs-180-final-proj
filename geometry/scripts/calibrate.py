"""Checkerboard calibration -> data/calib/<camera>.json (OpenCV calibrateCamera).

    python scripts/calibrate.py --camera iphone15 --images path/to/folder
    python scripts/calibrate.py --camera iphone15 --video board.mov --every 15

``--pattern`` is the number of *inner* corners (columns rows), ``--square`` the
square side in metres. Focus, zoom and lens must be locked while recording.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2

from wrap3d.intrinsics import CALIB_DIR, calibrate_checkerboard

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def read_folder(folder: Path) -> list:
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT)
    images = []
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"cannot read {p}")
        images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return images


def read_video(path: Path, every: int) -> list:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot open {path}")
    images, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every == 0:
            images.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    return images


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", required=True, help="camera name (writes <out>/<camera>.json)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", type=Path, help="folder of checkerboard images")
    src.add_argument("--video", type=Path, help="checkerboard video")
    ap.add_argument("--every", type=int, default=15, help="video: use every n-th frame")
    ap.add_argument("--pattern", type=int, nargs=2, default=(9, 6), metavar=("COLS", "ROWS"))
    ap.add_argument("--square", type=float, default=0.025, help="square side in metres")
    ap.add_argument("--out", type=Path, default=CALIB_DIR)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    images = read_folder(args.images) if args.images else read_video(args.video, args.every)
    if not images:
        ap.error("no images found")
    K = calibrate_checkerboard(images, tuple(args.pattern), args.square, camera=args.camera)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.camera}.json"
    K.to_json(path)
    print(f"{K.source}: fx={K.fx:.2f} fy={K.fy:.2f} cx={K.cx:.2f} cy={K.cy:.2f} "
          f"{K.width}x{K.height} dist={K.dist} ({K.note}) -> {path}")


if __name__ == "__main__":
    main()
