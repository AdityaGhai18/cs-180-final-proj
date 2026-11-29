"""Cache SAM 3 + EdgeTAM masks (layer 1's mode B, offline over every frame).

    python scripts/cache_masks.py davis --all
    python scripts/cache_masks.py davis car-shadow bmx-trees

Prompts and instance ids come from ``DAVIS_TARGETS``. Masks go to
data/cache/masks/<clip>/edgetam_cached.npz, overlays to .../edgetam_overlay/.
Needs layer 1's models (``facebook/sam3``, gated; ``yonigozlan/EdgeTAM-hf``).
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from wrap3d.data.davis import load_davis  # noqa: E402
from wrap3d.data.davis_targets import DAVIS_TARGETS  # noqa: E402
from wrap3d.data.masks import layer1_models, cache_edgetam_masks  # noqa: E402


def jobs(dataset: str, names: list[str]) -> list[tuple[str, int, str]]:
    if dataset != "davis":
        raise SystemExit(f"unsupported dataset {dataset!r}")
    unknown = [n for n in names if n not in DAVIS_TARGETS]
    if unknown:
        raise SystemExit(f"unknown DAVIS clip(s) {unknown}")
    out = []
    for n in names:
        if not DAVIS_TARGETS[n]:
            raise SystemExit(f"DAVIS_TARGETS[{n!r}] is empty; run scripts/inspect_instances.py")
        out += [(n, k, prompt) for k, prompt in DAVIS_TARGETS[n]]
    return out


def main(argv=None, models=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["davis"])
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args(argv)
    names = list(DAVIS_TARGETS) if args.all else args.clips
    if not names:
        ap.error("give clip names or --all")
    todo = jobs(args.dataset, names)
    detector, tracker, device = models if models is not None else layer1_models(None)
    print(f"device {device}")
    for name, k, prompt in todo:
        clip = load_davis(name, k)
        masks = cache_edgetam_masks(clip, prompt, device=device, detector=detector, tracker=tracker)
        area = [int(m.sum()) for m in masks]
        print(f"{clip.id} ({prompt!r}): {len(masks)} masks, area min {min(area)} max {max(area)}")


if __name__ == "__main__":
    main()
