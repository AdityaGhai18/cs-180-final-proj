"""Build landmark JSON under annotations/.

    python scripts/build_landmarks.py tapvid --check car-shadow   # scale-convention evidence
    python scripts/build_landmarks.py tapvid --all                # every DAVIS_TARGETS entry
    python scripts/build_landmarks.py corners                     # TMT (3 clips) + POT V06_2, V06_5
    python scripts/build_landmarks.py cotracker --validate        # CoTracker3 error vs TAP-Vid
    python scripts/build_landmarks.py cotracker --clip tmt/dl_mugIII_s1   # pseudo-labels + sheets
    python scripts/build_landmarks.py cotracker --review tmt/dl_mugIII_s1 # append review flags

``--check`` writes overlays for both scale modes on frames 0 and 20 to
annotations/evidence/tapvid_scale/ and prints how closely TAP-Vid's frames match
our DAVIS frames. ``--all`` refuses to run until ``TAPVID_SCALE_MODE`` is set.

``cotracker --validate`` writes annotations/cotracker3_validation.json; ``cotracker --clip``
needs it (pseudo-labels always carry that error), writes annotations/<clip>/cotracker3_pseudo.json
and contact sheets to annotations/evidence/cotracker3/<clip>/. Review notes from the sheets
live in ``COTRACKER_REVIEW``, keyed to a hash of the reviewed tracks; ``cotracker --review`` appends
them to the JSON notes and refuses if the tracks changed, then removes the stretches the review
disowns (``COTRACKER_EXCLUDE``; recorded under ``exclusions`` in the JSON). Tracks are never edited
by hand.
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


COTRACKER_VALIDATION = ANNOTATIONS_DIR / "cotracker3_validation.json"
COTRACKER_SHEETS = ANNOTATIONS_DIR / "evidence" / "cotracker3"
SHEET_EVERY, SHEET_COLS = 10, 20
ANCHOR_CHECK_WINDOW = 20
# Flags from viewing the contact sheets, appended to the JSON notes. Tracks are not edited.
# Review flags from viewing the contact sheets: clip id -> (sha256 of the reviewed tracks, text).
# Only ``cotracker --review`` appends them, and only if the saved tracks still hash the same.
COTRACKER_REVIEW: dict[str, tuple[str, str]] = {
    "tmt/dl_mugIII_s1": (
        "4c78727db5d86d0eded8bb5fdbfc2191cb983deceaed131455aa64e40eb96f6f",
        "reviewed 2026-11-30 by eye from sheet_00..05 (every 10 frames) and seams_00..01 (frames s-1, s "
        "at every seam). Kept segments hold their texture patch across every seam (largest visible "
        "step at a seam 2.2 px, at 256). Seam checks removed the 307-459 and 613/664-765/816 stretches "
        "of the print tracks (the earlier 413-414 and 708-709 jumps); mid-clip (~360-760) the only "
        "visible labels are the rim tracks #20, #22, #24, whose slip along the plain rim cannot be "
        "checked by eye (and #20 sits at the right silhouette then): treat mid-clip as unlabelled. "
        "FLAG #19, #23 at 664-765: dark low-contrast patches by the handle, visibility flickers; weak. "
        "FLAG #11, #14, #21: long occluded runs before their drops. #6 at 664-765 is consistent with "
        "its frame-0 patch. No track was edited"),
}

# Stretches the review above disowns, removed from the saved tracks by ``cotracker --review`` so
# they are unlabelled (not scored): span frames are inclusive, ids None means every track.
COTRACKER_EXCLUDE: dict[str, list[dict]] = {
    "tmt/dl_mugIII_s1": [
        {"frames": [360, 760], "ids": None,
         "reason": "review: mid-clip only rim tracks remain, slip along the plain rim not checkable"},
        {"frames": [664, 765], "ids": [19, 23],
         "reason": "review FLAG: dark low-contrast patches by the handle, visibility flickers"},
    ],
}


def _load_any(clip_id: str):
    from wrap3d.data.masks import EDGETAM_SOURCE, load_masks
    from wrap3d.groundtruth.cotracker import _load_davis_id

    kind, _, name = clip_id.partition("/")
    clip = (load_tmt(name) if kind == "tmt" else load_pot(name) if kind == "pot"
            else _load_davis_id(clip_id) if kind == "davis" else None)
    if clip is None:
        raise SystemExit(f"unknown clip id {clip_id!r}; expected tmt/, pot/ or davis/")
    try:
        clip.masks[EDGETAM_SOURCE] = load_masks(clip.id, EDGETAM_SOURCE)
        source = EDGETAM_SOURCE
    except FileNotFoundError:
        source = "quad_from_corners" if "quad_from_corners" in clip.masks else "gt"
    return clip, source


def cotracker_validate() -> None:
    import json

    from wrap3d.data.davis import davis_clip_id
    from wrap3d.groundtruth.cotracker import WINDOW, load_cotracker, validate_on_tapvid

    ids = [davis_clip_id(n, k) for n, targets in DAVIS_TARGETS.items() for k, _ in targets]
    model = load_cotracker()
    # Headline: the windowing pseudo_label uses on long clips (anchored, seam-checked, WINDOW frames).
    res = validate_on_tapvid(model, ids, window=WINDOW)
    single = validate_on_tapvid(model, ids, window=None)
    stress = validate_on_tapvid(model, ids, window=ANCHOR_CHECK_WINDOW)
    pick = ("median_px", "p95_px", "n_obs", "n_dropped", "window")
    res["single_call"] = {k: single[k] for k in pick}
    res["anchored_window_20"] = {k: stress[k] for k in pick}
    res["coverage"] = (f"DAVIS clips have at most {res['longest_clip_frames']} frames, so no validation "
                       f"covers an anchor gap longer than {res['longest_clip_frames'] - 1} frames "
                       f"(the mug's reach 1046)")
    COTRACKER_VALIDATION.write_text(json.dumps(res, indent=2))
    for cid, r in res["per_clip"].items():
        print(f"  {cid}: {r['n_points']} points, {r['n_obs']} obs, median {r['median_px']}")
    for name, r in (("anchored+seams, window %d" % WINDOW, res), ("single call", single),
                    ("anchored+seams, window %d" % ANCHOR_CHECK_WINDOW, stress)):
        print(f"{name}: median {r['median_px']:.2f} px, p95 {r['p95_px']:.2f} px, {r['n_obs']} obs, "
              f"{r['n_dropped']} dropped")
    print(f"{res['coverage']} -> {COTRACKER_VALIDATION}")


def cotracker_clip(clip_id: str) -> None:
    import json

    from wrap3d.groundtruth.contact_sheet import contact_sheet
    from wrap3d.groundtruth.cotracker import load_cotracker, pseudo_label, tracks_sha256

    if not COTRACKER_VALIDATION.exists():
        raise SystemExit("run `build_landmarks.py cotracker --validate` first: pseudo-labels carry its error")
    v = json.loads(COTRACKER_VALIDATION.read_text())
    error = {k: v[k] for k in ("median_px", "p95_px", "n_points", "n_obs", "n_dropped", "window",
                               "overlap", "protocol", "model", "single_call", "anchored_window_20",
                               "coverage")}
    clip, source = _load_any(clip_id)
    ls = pseudo_label(load_cotracker(), clip, source, n=30, error=error)
    sheet_dir = COTRACKER_SHEETS / clip.id.replace("/", "__")
    for old in [*sheet_dir.glob("*.png"), *sheet_dir.glob("*.jpg")]:
        old.unlink()
    ts = list(range(0, clip.n_frames, SHEET_EVERY))
    if ts[-1] != clip.n_frames - 1:
        ts.append(clip.n_frames - 1)
    sheets = [contact_sheet(clip, ls, sheet_dir / f"sheet_{i // SHEET_COLS:02d}.jpg", crop=48,
                            frames=ts[i:i + SHEET_COLS]) for i in range(0, len(ts), SHEET_COLS)]
    # Seam sheets: the last frame of each window and the first of the next, side by side.
    seam_ts = [t for s in ls.pseudo_label_error_px["seams"]["per_seam_frames"] for t in (s - 1, s)]
    sheets += [contact_sheet(clip, ls, sheet_dir / f"seams_{i // SHEET_COLS:02d}.jpg", crop=48,
                             frames=seam_ts[i:i + SHEET_COLS]) for i in range(0, len(seam_ts), SHEET_COLS)]
    ls.notes += (f"; seeds in the '{source}' mask; contact sheets every {SHEET_EVERY} frames (sheet_*) "
                 f"and at each seam (seams_*: frames s-1, s) in annotations/evidence/cotracker3/{sheet_dir.name}/")
    path = save_landmarks(ls)
    print(f"{clip.id}: {ls.notes}\n  -> {path}\n  tracks sha256 {tracks_sha256(ls)}\n"
          f"  sheets: {[p.name for p in sheets]}")


def cotracker_review(clip_id: str) -> None:
    """Append ``COTRACKER_REVIEW[clip_id]`` to the saved notes if its track hash still matches,
    then remove the ``COTRACKER_EXCLUDE[clip_id]`` spans. Idempotent: a second run changes nothing.

    The review hash is of the tracks as reviewed; once spans are excluded, that hash is the
    ``exclusions.source_tracks_sha256`` recorded in the JSON (checked against the saved tracks).
    """
    from wrap3d.groundtruth.cotracker import exclude_spans, tracks_sha256
    from wrap3d.groundtruth.schema import load_landmarks

    path = ANNOTATIONS_DIR / clip_id.replace("/", "__") / "cotracker3_pseudo.json"
    ls = load_landmarks(path)
    digest = tracks_sha256(ls)
    if ls.exclusions is not None:
        if ls.exclusions["tracks_sha256"] != digest:
            raise SystemExit(f"{clip_id}: the saved tracks hash {digest[:12]}, not the "
                             f"{ls.exclusions['tracks_sha256'][:12]} recorded after the exclusions")
        digest = ls.exclusions["source_tracks_sha256"]
    if clip_id not in COTRACKER_REVIEW:
        raise SystemExit(f"no COTRACKER_REVIEW entry for {clip_id}; tracks sha256 is {digest}")
    want, text = COTRACKER_REVIEW[clip_id]
    if want != digest:
        raise SystemExit(f"{clip_id}: the review is for tracks {want[:12]}, but the saved tracks hash "
                         f"{digest[:12]}; re-review the new contact sheets and update COTRACKER_REVIEW")
    marker = f"; REVIEW (tracks sha256 {digest[:12]}): "
    if marker not in ls.notes:
        ls.notes += marker + text
    if COTRACKER_EXCLUDE.get(clip_id):
        ls = exclude_spans(ls, COTRACKER_EXCLUDE[clip_id])
    print(f"{clip_id}: review notes -> {save_landmarks(ls, root=path.parents[1])}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["tapvid", "corners", "cotracker"])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", metavar="CLIP")
    g.add_argument("--all", action="store_true")
    g.add_argument("--validate", action="store_true", help="cotracker: error vs TAP-Vid on DAVIS")
    g.add_argument("--clip", metavar="CLIP_ID", help="cotracker: pseudo-label one clip")
    g.add_argument("--review", metavar="CLIP_ID",
                   help="cotracker: append COTRACKER_REVIEW notes to the saved labels (no re-tracking)")
    ap.add_argument("--pkl", type=Path, default=TAPVID_PKL)
    args = ap.parse_args()
    if args.source == "corners":
        return build_corners()
    if args.source == "cotracker":
        if args.review:
            return cotracker_review(args.review)
        if not (args.validate or args.clip):
            ap.error("cotracker needs --validate, --clip CLIP_ID or --review CLIP_ID")
        return cotracker_validate() if args.validate else cotracker_clip(args.clip)
    if not (args.check or args.all):
        ap.error("tapvid needs --check CLIP or --all")
    tv = load_tapvid(args.pkl)
    if args.check:
        check(args.check, tv)
    else:
        build_all(tv)


if __name__ == "__main__":
    main()
