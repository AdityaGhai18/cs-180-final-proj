"""Export Experiment 10 model inputs for the isolated SAM 3D Objects pre-pass (Task X1).

Run from ``geometry/`` in the MAIN environment (the SAM 3D environment cannot import ``wrap3d``)::

    python scripts/img3d/export_exp10.py --clips synthetic/asymmetric_turn_return_seed0
    python scripts/img3d/export_exp10.py --all       # every EVAL_MATRIX["exp10"] clip x mask source

Per (clip, mask source) it writes ``data/exports/img3d/<clip id "/" -> "__">/<mask source>/``:

- ``frame0.png``: frame 0, RGB;
- ``mask0.png``: the run mask at frame 0, 0/255, not eroded;
- ``depth0.npy``: float32 Depth Pro Z at frame 0 rescaled to the run's K (``reference_depth``),
  NaN where invalid, so the pre-pass can hand SAM 3D a point map instead of running its own depth;
- ``manifest.json``: clip_id, mask_source, size [H, W], K (fx, fy, cx, cy, source), the depth
  note, and the sha256 of each file.

Skips (a clip or mask source that is missing) are printed with the reason and counted; any error
exits non-zero. Nothing here reads ground truth other than the run mask the method is given.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

GEOMETRY = Path(__file__).resolve().parents[2]
EXPORT_ROOT = GEOMETRY / "data" / "exports" / "img3d"
FILES = ("frame0.png", "mask0.png", "depth0.npy")


def export_dir(clip_id: str, mask_source: str, root: Path = EXPORT_ROOT) -> Path:
    return Path(root) / clip_id.replace("/", "__") / mask_source


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_export(out: Path, clip_id: str, mask_source: str, frame_rgb: np.ndarray, mask: np.ndarray,
                 depth: np.ndarray, K, depth_info: dict) -> Path:
    """Write one export directory from already-resolved frame-0 inputs (no model, no clip)."""
    frame_rgb = np.asarray(frame_rgb)
    mask = np.asarray(mask, bool)
    depth = np.asarray(depth, np.float32)
    h, w = frame_rgb.shape[:2]
    if mask.shape != (h, w) or depth.shape != (h, w):
        raise ValueError(f"{clip_id}: frame {(h, w)}, mask {mask.shape}, depth {depth.shape} disagree")
    if not mask.any():
        raise ValueError(f"{clip_id} [{mask_source}]: empty frame-0 mask")
    in_mask = depth[mask]
    if not (np.isfinite(in_mask) & (in_mask > 0)).any():
        raise ValueError(f"{clip_id} [{mask_source}]: no finite positive depth inside the frame-0 mask")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out / "frame0.png"), cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"cannot write {out / 'frame0.png'}")
    if not cv2.imwrite(str(out / "mask0.png"), mask.astype(np.uint8) * 255):
        raise OSError(f"cannot write {out / 'mask0.png'}")
    np.save(out / "depth0.npy", depth)
    manifest = {
        "clip_id": clip_id, "mask_source": mask_source, "size": [h, w],
        "K": {"fx": K.fx, "fy": K.fy, "cx": K.cx, "cy": K.cy, "source": K.source},
        "depth": {"file": "depth0.npy", "dtype": "float32", "invalid": "NaN",
                  **{k: v for k, v in depth_info.items()}},
        "sha256": {name: _sha256(out / name) for name in FILES},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return out


def intrinsics_mode(loader: str) -> str:
    """As Exps 3, 4 and 9 (scripts/run_exp9.py): dataset K where the data has one, else estimated."""
    return "dataset" if loader in {"synthetic", "kubric", "ycbv"} else "estimated"


def export_one(clip, mask_source: str, loader: str, root: Path = EXPORT_ROOT) -> Path:
    """Resolve frame-0 inputs for ``clip`` under ``mask_source`` exactly as a run would, and write."""
    from wrap3d.methods.pnp import reference_depth
    from wrap3d.runner.offline import RunConfig, build_init
    cfg = RunConfig(experiment="exp10", mask_source=mask_source, landmark_source=None,
                    write_videos=False, intrinsics_mode=intrinsics_mode(loader), depth_source="depthpro")
    init = build_init(clip, SimpleNamespace(needs_K=True), cfg)
    depth, info = reference_depth(init, "depthpro")
    mask = clip.input_masks(mask_source)[0]
    return write_export(export_dir(clip.id, mask_source, root), clip.id, mask_source,
                        np.asarray(init.frame), mask, depth, init.K, info)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--clips", nargs="+", help="clip ids (exact, as in EVAL_MATRIX['exp10'])")
    g.add_argument("--all", action="store_true", help="every EVAL_MATRIX['exp10'] clip")
    ap.add_argument("--root", type=Path, default=EXPORT_ROOT)
    args = ap.parse_args(argv)

    from wrap3d.runner.matrix import EVAL_MATRIX, available_mask_sources, iter_clips
    specs = EVAL_MATRIX["exp10"]
    if args.clips:
        unknown = sorted(set(args.clips) - {s.clip_id for s in specs})
        if unknown:
            print(f"error: not in EVAL_MATRIX['exp10']: {unknown}", file=sys.stderr)
            return 2
        specs = [s for s in specs if s.clip_id in set(args.clips)]
    skipped: list = []
    n_ok = n_err = 0
    seen: set[str] = set()
    for clip, spec in iter_clips("exp10", specs, skipped):
        if clip.id in seen:
            continue
        seen.add(clip.id)
        sources = available_mask_sources(clip, spec)
        if not sources:
            print(f"skip {clip.id}: no run mask source available")
            skipped.append((spec, "no run mask source"))
            continue
        for src in sources:
            try:
                out = export_one(clip, src, spec.loader, args.root)
            except Exception as e:  # noqa: BLE001 - report every failure, then exit non-zero
                n_err += 1
                print(f"ERROR {clip.id} [{src}]: {type(e).__name__}: {e}", file=sys.stderr)
                continue
            n_ok += 1
            print(f"exported {clip.id} [{src}] -> {out}")
    print(f"{n_ok} exported, {len(skipped)} skipped, {n_err} errors")
    for spec, reason in skipped:
        print(f"skipped {spec.clip_id}: {reason}")
    return 1 if n_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
