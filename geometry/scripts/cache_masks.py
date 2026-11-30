"""Cache SAM 3 + EdgeTAM masks (layer 1's mode B, offline over every frame).

    python scripts/cache_masks.py davis --all
    python scripts/cache_masks.py davis car-shadow bmx-trees
    python scripts/cache_masks.py tmt --all          # prompts "a book" / "a mug"
    python scripts/cache_masks.py pot --all          # V06_2 and V06_5, prompt "a poster"

DAVIS prompts and instance ids come from ``DAVIS_TARGETS``. TMT and POT have no gt instance
mask, so SAM 3's pick is the instance with the highest IoU to the filled corner quad on
frame 0 (``quad_from_corners``, a labelled control). Masks go to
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
from wrap3d.data.pot280 import POT_PROMPT, POT_VARIANTS, load_pot  # noqa: E402
from wrap3d.data.tmt import TMT_CLIPS, load_tmt  # noqa: E402

QUAD_REF = "quad_from_corners"


def corner_jobs(dataset: str, names: list[str]) -> list[tuple[str, str]]:
    """(clip name, prompt) for TMT or POT."""
    if dataset == "tmt":
        unknown = [n for n in names if n not in TMT_CLIPS]
        if unknown:
            raise SystemExit(f"unknown TMT clip(s) {unknown}; choose from {list(TMT_CLIPS)}")
        return [(n, TMT_CLIPS[n][1]) for n in names]
    unknown = [n for n in names if n not in [f"V06_{k}" for k in range(1, 8)]]
    if unknown:
        raise SystemExit(f"unknown POT sequence(s) {unknown}; expected V06_1..V06_7")
    return [(n, POT_PROMPT) for n in names]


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
    ap.add_argument("dataset", choices=["davis", "tmt", "pot"])
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args(argv)
    everything = {"davis": list(DAVIS_TARGETS), "tmt": list(TMT_CLIPS), "pot": list(POT_VARIANTS)}
    names = everything[args.dataset] if args.all else args.clips
    if not names:
        ap.error("give clip names or --all")
    todo = jobs(args.dataset, names) if args.dataset == "davis" else corner_jobs(args.dataset, names)
    detector, tracker, device = models if models is not None else layer1_models(None)
    print(f"device {device}")
    if args.dataset != "davis":
        load = load_tmt if args.dataset == "tmt" else load_pot
        for name, prompt in todo:
            clip = load(name)
            masks = cache_edgetam_masks(clip, prompt, device=device, detector=detector,
                                        tracker=tracker, iou_ref=QUAD_REF)
            area = [int(m.sum()) for m in masks]
            print(f"{clip.id} ({prompt!r}): {len(masks)} masks, area min {min(area)} max {max(area)}")
        return
    for name, k, prompt in todo:
        clip = load_davis(name, k)
        masks = cache_edgetam_masks(clip, prompt, device=device, detector=detector, tracker=tracker)
        area = [int(m.sum()) for m in masks]
        print(f"{clip.id} ({prompt!r}): {len(masks)} masks, area min {min(area)} max {max(area)}")


if __name__ == "__main__":
    main()
