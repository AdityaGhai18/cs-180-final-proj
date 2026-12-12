"""Replay a DAVIS clip through a live 3D wrapper and log coverage and per-frame cost.

    .venv/bin/python realtime_tracking/live/bench_grow.py --method fastgrow --clip car-roundabout
    .venv/bin/python realtime_tracking/live/bench_grow.py --method exp12 --clip car-roundabout

Frames and ground-truth masks come from ``realtime_tracking/data/ref_davis17`` (no SAM 3 or
EdgeTAM here, so the numbers isolate the 3D part). Frames are fed at ``--fps`` (the live
tracking rate: EdgeTAM takes ~70 ms a step), sleeping out the rest of each frame's budget so
background depth jobs see real time. ``exp12`` is the demo's Core ML Exp 12 path with
Depth Anything V2 Small run through torch instead of Core ML (same weights).

Per frame it logs ``coverage`` = textured share of the mask, and the wrapper's wall time
(``ms``: tracking, growth, texture layer). Writes a JSON summary with ``--out``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "geometry"))
DAVIS = HERE.parent / "data" / "ref_davis17"


GEOMETRY_DATA = ROOT / "geometry" / "data"


def _clip_files(name: str, obj: int):
    """(frame path, mask loader or None) pairs. ``name``: a DAVIS clip, ``synthetic/<clip>``
    (geometry/data/synthetic, true masks) or ``tmt/<clip>`` (real hand-held objects, no masks)."""
    if name.startswith("synthetic/"):
        d = GEOMETRY_DATA / name
        return [(p, lambda p=p: cv2.imread(str(d / "mask" / p.name), cv2.IMREAD_GRAYSCALE) > 127)
                for p in sorted((d / "rgb").glob("*.png"))]
    if name.startswith("live_rec/"):  # the page's Record: camera frames + the server's masks
        d = ROOT / "realtime_tracking" / "data" / name
        files = sorted(d.glob("[0-9]*.jpg"))
        has = [p.with_name(p.stem + "_mask.png").exists() for p in files]
        start = has.index(True) if True in has else 0  # from Find on
        return [(p, (lambda p=p: cv2.imread(str(p.with_name(p.stem + "_mask.png")), cv2.IMREAD_GRAYSCALE) > 127)
                 if h else None) for p, h in zip(files[start:], has[start:])]
    if name.startswith("tmt/"):
        clip = name.split("/", 1)[1]
        return [(p, None) for p in sorted((GEOMETRY_DATA / "tmt" / clip / clip).glob("*.jpg"))]
    # DAVIS palette PNGs: the palette index is the object id (cv2 would decode the colours)
    return [(p, lambda p=p: np.array(Image.open(DAVIS / "Annotations" / "480p" / name / (p.stem + ".png"))) == obj)
            for p in sorted((DAVIS / "JPEGImages" / "480p" / name).glob("*.jpg"))]


def load_clip(name: str, obj: int = 1, width: int | None = None, step: int = 1, limit: int = 0):
    frames, masks = [], []
    files = _clip_files(name, obj)[::step]
    for path, mask_fn in files[:limit or None]:
        f = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        m = mask_fn() if mask_fn is not None else np.zeros(f.shape[:2], bool)
        if width and f.shape[1] != width:
            h = round(f.shape[0] * width / f.shape[1])
            f = cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA)
            m = cv2.resize(m.astype(np.uint8), (width, h), interpolation=cv2.INTER_NEAREST) > 0
        frames.append(f)
        masks.append(m)
    return frames, masks


def clip_focal(name: str) -> float | None:
    """The clip's true focal length (px) when it has one (synthetic clips' K.json)."""
    import json
    path = GEOMETRY_DATA / name / "K.json"
    return float(json.loads(path.read_text())["fx"]) if path.exists() else None


def make_wrapper(method: str, depth: str, fov: str = "clip", clip: str = "", atlas: bool = True,
                 crop_depth: bool = True):
    if method == "exp12":
        from coreml_exp12 import CoreMLExp12
        from wrap3d.depth import DepthModel

        class TorchExp12(CoreMLExp12):
            """The demo's Exp 12 path with DA-V2 Small through torch (coremltools absent)."""
            def _predict(self, frame):
                with self.model_lock:
                    if self.model is None:
                        self.model = DepthModel.load("dav2_rel_small", device="mps")
                    return np.asarray(self.model.predict(frame).depth, np.float32)
        w = TorchExp12()
        return w
    from fast_grow import LiveFastGrow
    from depth_service import AsyncDepth, InProcessDepth
    focal = clip_focal(clip) if fov == "clip" else None
    hfov = None if fov == "auto" else (float(fov) if fov not in ("clip",) else 60.0)
    return LiveFastGrow(AsyncDepth(InProcessDepth(depth)), focal_px=focal, hfov_deg=hfov, atlas=atlas,
                        crop_depth=crop_depth)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="fastgrow", choices=["fastgrow", "exp12"])
    p.add_argument("--clip", default="car-roundabout")
    p.add_argument("--fov", default="clip", help="camera focal: 'clip' (the clip's own K when it has "
                   "one, else 60 deg), 'auto' (Depth Pro's guess) or a horizontal field of view in degrees")
    p.add_argument("--no-atlas", action="store_true", help="texture from the 3D model alone, without "
                   "carrying coordinates along the optical flow (flow_atlas.py)")
    p.add_argument("--no-crop", action="store_true", help="depth on the whole frame instead of a "
                   "zoomed-in crop around the object")
    p.add_argument("--obj", type=int, default=1)
    p.add_argument("--fps", type=float, default=12.0)
    p.add_argument("--width", type=int, default=None, help="resize frames to this width")
    p.add_argument("--depth", default="depthpro2_s", help="fastgrow depth model")
    p.add_argument("--frames", type=int, default=0)
    p.add_argument("--step", type=int, default=1, help="use every n-th frame of the clip")
    p.add_argument("--masks", default=None,
                   help="folder of mask PNGs per used frame (replay_client.py --save-masks), e.g. for tmt clips")
    p.add_argument("--texture", default="orange", choices=["orange", "numbers", "checker"])
    p.add_argument("--save", default=None, help="folder for textured frames (PNG)")
    p.add_argument("--out", default=None)
    p.add_argument("--mapping", default=None, choices=["surface", "triplanar"],
                   help="fastgrow: texture coordinates along the surface (default) or triplanar")
    p.add_argument("--legacy-texture", action="store_true",
                   help="fastgrow: the old point-sampled triplanar with flat normals (for comparison)")
    args = p.parse_args()

    frames, masks = load_clip(args.clip, args.obj, args.width, args.step)
    if args.masks:  # masks recorded from the server (frame i of this run = mask i)
        got = [cv2.imread(f"{args.masks}/{i:05d}.png", cv2.IMREAD_GRAYSCALE) for i in range(len(frames))]
        n = next((i for i, m in enumerate(got) if m is None), len(got))
        frames, masks = frames[:n], [m > 127 for m in got[:n]]
        first = next(i for i, m in enumerate(masks) if m.sum() >= 400)
        frames, masks = frames[first:], masks[first:]
    if args.frames:
        frames, masks = frames[:args.frames], masks[:args.frames]
    if args.texture == "numbers":
        from wrap3d.texture import numbered_grid
        tex = numbered_grid()
    elif args.texture == "checker":  # the page's checker: 4x4 squares of 64 px
        yy, xx = np.mgrid[:256, :256] // 64
        tex = np.where(((xx + yy) % 2 == 1)[..., None], 17, 245).astype(np.uint8).repeat(3, 2)
    else:
        tex = cv2.cvtColor(cv2.imread(str(ROOT / "data" / "textures" / "procedural_orange_peel.png")),
                           cv2.COLOR_BGR2RGB)
    w = make_wrapper(args.method, args.depth, args.fov, args.clip, atlas=not args.no_atlas,
                     crop_depth=not args.no_crop)
    if args.legacy_texture:
        w.clean_texture = False
    if args.mapping:
        w.mapping = args.mapping
    if args.save:
        Path(args.save).mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    w.start(frames[0], masks[0])
    rows = []
    budget = 1.0 / args.fps
    for i, (f, m) in enumerate(zip(frames, masks)):
        t0 = time.perf_counter()
        layer = w.step(f, m, tex)
        while w.status == "building":  # first frame: wait for the shell like the live page does
            time.sleep(0.01)
            layer = w.step(f, m, tex)
        ms = (time.perf_counter() - t0) * 1e3
        cov = float(((layer[..., 3] > 0) & m).sum() / max(m.sum(), 1)) if layer is not None else 0.0
        rows.append({**{k: v for k, v in w.timings.items() if isinstance(v, (int, float, str))},
                     "i": i, "ms": ms, "coverage": cov, "lost": layer is None})
        if args.save and layer is not None:
            a = layer[..., 3:4].astype(np.float32) / 255
            out = (f * (1 - a) + layer[..., :3] * a).astype(np.uint8)
            cv2.imwrite(f"{args.save}/{i:05d}.jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
        print(f"{i:3d} {ms:6.1f} ms  coverage {cov:.2f}  {w.timings.get('extended', '')}", flush=True)
        rest = budget - (time.perf_counter() - t0)
        if rest > 0:
            time.sleep(rest)
    total = time.perf_counter() - t_start
    cov = np.array([r["coverage"] for r in rows])
    ms = np.array([r["ms"] for r in rows[1:]])
    summary = {"method": args.method, "clip": args.clip, "fps": args.fps, "frames": len(rows),
               "coverage_mean": float(cov.mean()), "coverage_last10": float(cov[-10:].mean()),
               "coverage_min": float(cov.min()),
               "lost_frames": int(sum(r["lost"] for r in rows)), "ms_median": float(np.median(ms)),
               "ms_p95": float(np.percentile(ms, 95)), "ms_max": float(ms.max()), "wall_s": total,
               "timings": {k: v for k, v in w.timings.items() if isinstance(v, (int, float, str))}}
    print(json.dumps(summary, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    if hasattr(w, "close"):
        w.close()


if __name__ == "__main__":
    main()
