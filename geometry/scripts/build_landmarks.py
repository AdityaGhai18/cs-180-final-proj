"""Build landmark JSON under annotations/.

    python scripts/build_landmarks.py tapvid --check car-shadow   # scale-convention evidence
    python scripts/build_landmarks.py tapvid --all                # every DAVIS_TARGETS entry
    python scripts/build_landmarks.py corners                     # TMT (3 clips) + POT V06_2, V06_5

``--check`` writes overlays for both scale modes on frames 0 and 20 to
annotations/evidence/tapvid_scale/ and prints how closely TAP-Vid's frames match
our DAVIS frames. ``--all`` refuses to run until ``TAPVID_SCALE_MODE`` is set.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from wrap3d.data.davis import DAVIS_ROOT, load_davis
from wrap3d.data.davis_targets import DAVIS_TARGETS
from wrap3d.data.pot280 import POT_VARIANTS, load_pot
from wrap3d.data.tmt import TMT_CLIPS, load_tmt
from wrap3d.groundtruth.corners import corners_to_landmarks
from wrap3d.groundtruth.schema import ANNOTATIONS_DIR, save_landmarks
from wrap3d.groundtruth.tapvid import SCALE_MODES, load_tapvid, tapvid_overlay, tapvid_to_landmarks

TAPVID_PKL = Path(__file__).resolve().parents[1] / "data/tapvid/tapvid_davis/tapvid_davis.pkl"
EVIDENCE_DIR = ANNOTATIONS_DIR / "evidence" / "tapvid_scale"

# Confirmed 2026-11-29 with `--check car-shadow` (frames 0 and 20). Evidence:
# annotations/evidence/tapvid_scale/car-shadow_norm_x_size_minus_half.png (and the
# _norm_x_size.png alternative beside it).
# - Scale: points are normalized by the frame size. Scaled by the same rule, they sit on the
#   same wheel hubs, door handle, side marker and pedestrian in TAP-Vid's 256x256 view and in
#   our 854x480 frames. The pickle's own frames are 854x480 and match our DAVIS JPEGs
#   (mean |diff| ~1 grey level).
# - Half pixel: the two modes differ by 0.5 px at 480p, which the zoomed crops cannot separate
#   by eye. The tapnet README ("A Note on Coordinates") says normalized (0, 0) is the upper-left
#   corner of the upper-left pixel, and visible points are clipped to exactly 1.0 at the image
#   edge (lab-coat). With our pixel-centre convention that is x * W - 0.5.
TAPVID_SCALE_MODE: str | None = "norm_x_size_minus_half"


def check(name: str, tv: dict, frames=(0, 20)) -> None:
    targets = DAVIS_TARGETS.get(name) or [(1, "")]
    clip = load_davis(name, targets[0][0], root=DAVIS_ROOT)
    video = tv[name]["video"]
    print(f"{name}: TAP-Vid video {tv[name]['video_shape']}, ours {clip.n_frames} x "
          f"{clip.frame(0).shape}")
    if tuple(np.shape(video)[1:3]) == clip.frame(0).shape[:2]:
        for t in frames:
            d = np.abs(np.asarray(video[t], np.int16) - clip.frame(t).astype(np.int16))
            print(f"  frame {t}: mean |TAP-Vid - ours| = {d.mean():.2f} (max {d.max()})")
    for mode in SCALE_MODES:
        path = tapvid_overlay(name, tv, clip, mode, EVIDENCE_DIR / f"{name}_{mode}.png", frames=frames)
        print(f"  {mode}: {path}")


def build_all(tv: dict) -> None:
    if TAPVID_SCALE_MODE not in SCALE_MODES:
        raise SystemExit("TAPVID_SCALE_MODE is not confirmed; run --check first and set it")
    for name, targets in DAVIS_TARGETS.items():
        if not targets:
            raise SystemExit(f"DAVIS_TARGETS[{name!r}] is empty; run scripts/inspect_instances.py")
        for instance_id, _ in targets:
            clip = load_davis(name, instance_id, root=DAVIS_ROOT)
            ls = tapvid_to_landmarks(name, tv, clip, scale_mode=TAPVID_SCALE_MODE)
            path = save_landmarks(ls)
            n_all = tv[name]["points"].shape[0]
            flag = "  WEAK" if "weak" in ls.notes else ""
            print(f"{clip.id}: {len(ls.landmarks)} of {n_all} tracks on target{flag} -> {path}")


TMT_NOTE = ("corners are the TMT dataset ground truth (UL, UR, LR, LL); row 0 is a manual "
            "initialisation and later rows are tracker output, so 'exact' means exact to the dataset's "
            "labels, not independently verified")
MUG_NOTE = ("CAVEAT: lower-right corner (LR) leaves the mug from frame ~340 (checked by overlay, worst "
            "around frames 540-600 at roughly 25-30 px below the base, back on the mug by ~900); the "
            "lower-left (LL) sits at the handle side. Treat Mug III corners as loose; supplement with "
            "CoTracker3 pseudo-labels (Task 19). Values are unedited")


def build_corners() -> None:
    from wrap3d.data.clip import frames_sha256

    todo = [("tmt", n) for n in TMT_CLIPS] + [("pot", n) for n in POT_VARIANTS]
    for kind, name in todo:
        clip = load_tmt(name) if kind == "tmt" else load_pot(name)
        h, w = clip.frame(0).shape[:2]
        ident = {"frames_sha256": frames_sha256(clip.frames), "frame_count": clip.n_frames,
                 "resolution": [w, h]}
        planar = bool(clip.meta["planar"])
        ls = corners_to_landmarks(clip.id, clip.meta["corners"], planar, flags=clip.meta.get("flags"),
                                  source=f"{kind}_corners", clip_identity=ident,
                                  notes=((TMT_NOTE + ("; " + MUG_NOTE if not planar else "")) if kind == "tmt" else ""))
        path = save_landmarks(ls)
        print(f"{clip.id}: {len(ls.landmarks)} landmarks, planar={planar}, "
              f"{len(ls.landmarks[0].track)} annotated frames of {clip.n_frames} -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["tapvid", "corners"])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", metavar="CLIP")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--pkl", type=Path, default=TAPVID_PKL)
    args = ap.parse_args()
    if args.source == "corners":
        return build_corners()
    if not (args.check or args.all):
        ap.error("tapvid needs --check CLIP or --all")
    tv = load_tapvid(args.pkl)
    if args.check:
        check(args.check, tv)
    else:
        build_all(tv)


if __name__ == "__main__":
    main()
