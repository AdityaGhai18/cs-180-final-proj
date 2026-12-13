"""Rerun any experiment in this repository, step by step.

    python reproduce.py                  # list the experiments
    python reproduce.py exp3             # print exp3's steps (nothing runs)
    python reproduce.py exp3 --run       # run them in order, stopping at the first failure
    python reproduce.py setup --run      # download the datasets and build the cached inputs
    python reproduce.py exp3 --run --from 2   # resume at step 2

Each experiment is written up in RESEARCH_REPORT.md. Steps run from the folder shown next to them,
with the repo-root virtual environment unless a step names its own Python (Exp 9 and 10 run their
3D models in separate environments; see geometry/scripts/envs/README.md). Full sweeps take hours,
and timing runs are only meaningful on an idle machine: close other heavy apps and keep the
laptop awake (for example with `caffeinate -i`).
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = str(ROOT / ".venv" / "bin" / "python")
CUT3R = "data/envs/cut3r/.venv/bin/python"   # relative to geometry/
VGGT = "data/envs/vggt/.venv/bin/python"
SAM3D = "data/envs/sam3d/.venv/bin/python"

# name -> (title, [(folder, command, note)])
EXPERIMENTS: dict[str, tuple[str, list[tuple[str, str, str]]]] = {
    "setup": ("Download datasets and build the cached masks and landmarks the experiments read", [
        (".", f"{PY} realtime_tracking/download_ref_davis.py car-roundabout car-shadow bmx-trees dance-twirl lab-coat",
         "DAVIS clips and Ref-DAVIS17 text prompts"),
        ("geometry", f"{PY} scripts/download_tapvid.py", "TAP-Vid-DAVIS point tracks (1.7 GB)"),
        ("geometry", f"{PY} scripts/download_tmt_pot.py", "TMT clips and POT-280 V06"),
        ("geometry", f"{PY} scripts/download_ycbv.py --base", "YCB-Video meshes and cameras"),
        ("geometry", f"{PY} scripts/download_ycbv.py --meta", "YCB-Video pose labels"),
        ("geometry", f"{PY} scripts/download_ycbv.py --scenes 53:13 53:4 49:3", "the three YCB-Video objects used"),
        ("geometry", f"{PY} scripts/make_synthetic.py --all", "render the synthetic scenes"),
        ("geometry", "data/.kubric_env/bin/python scripts/convert_kubric.py --n 10",
         "Kubric MOVi-E (needs the TensorFlow env: see geometry/README.md)"),
        ("geometry", f"{PY} scripts/cache_masks.py davis --all", "SAM 3 + EdgeTAM masks for DAVIS"),
        ("geometry", f"{PY} scripts/cache_masks.py tmt --all", "... for TMT"),
        ("geometry", f"{PY} scripts/cache_masks.py pot --all", "... for POT-280"),
        ("geometry", f"{PY} scripts/build_landmarks.py tapvid --all", "DAVIS landmarks from TAP-Vid"),
        ("geometry", f"{PY} scripts/build_landmarks.py corners", "TMT and POT-280 corner landmarks"),
        ("geometry", f"{PY} scripts/build_landmarks.py cotracker --clip tmt/dl_mugIII_s1", "mug pseudo-labels"),
    ]),
    "exp0": ("Still-image baseline: SAM 3 mask + flat texture", [
        (".", f"{PY} src/image_pipeline.py --image data/images/02_tabby_cat.png "
              "--texture data/textures/procedural_orange_peel.png --prompt 'orange tabby cat' --output outputs/tabby_cat", ""),
        (".", f"{PY} src/image_pipeline.py --image data/images/03_running_shoe.png "
              "--texture data/textures/procedural_orange_peel.png --prompt 'running shoe' --output outputs/running_shoe", ""),
        (".", f"{PY} src/image_pipeline.py --image data/images/04_monstera_plant.png "
              "--texture data/textures/procedural_orange_peel.png --prompt 'monstera plant' --output outputs/monstera_plant", ""),
        (".", f"{PY} src/build_explorer.py outputs/tabby_cat outputs/running_shoe outputs/monstera_plant",
         "browse the results in explorer/index.html"),
    ]),
    "tracking": ("Text-prompted tracking: SAM 3 every frame vs SAM 3 once + EdgeTAM (modes A-D)", [
        (".", f"{PY} realtime_tracking/tracking/evaluate.py --video car-shadow --object 1 --prompt 'a white car'",
         "first result: modes A-D on car-shadow"),
        (".", f"{PY} realtime_tracking/tracking/bench.py --methods B B-crop B@768 B-crop@768 B@512 B-crop@512 A C "
              "--out realtime_tracking/outputs/bench_crop", "benchmark v2: input size and crop, 6 videos x 4 prompts"),
        (".", f"{PY} realtime_tracking/tracking/aggregate.py --out realtime_tracking/outputs/bench_crop", "summary table"),
    ]),
    "exp1": ("2D tracking: box, homography, 2D mesh, dense flow", [
        ("geometry", f"{PY} scripts/run_exp1.py --dev", "development clips"),
        ("geometry", f"{PY} scripts/run_exp1.py --all --skip-done", "quality on the evaluation clips"),
        ("geometry", f"{PY} scripts/run_exp1.py --replay --all", "timing (idle machine)"),
        ("geometry", f"{PY} scripts/run_exp1.py --report", "tables"),
    ]),
    "exp2": ("Geometry: plane / cylinder / ellipsoid fits vs predicted depth meshes", [
        ("geometry", f"{PY} scripts/run_exp2.py --dev", ""),
        ("geometry", f"{PY} scripts/run_exp2.py --all", ""),
        ("geometry", f"{PY} scripts/report.py --exp exp2", "tables"),
    ]),
    "exp3": ("Shape once from depth, pose by PnP", [
        ("geometry", f"{PY} scripts/run_exp3.py --dev", ""),
        ("geometry", f"{PY} scripts/run_exp3.py --all --skip-done", "quality"),
        ("geometry", f"{PY} scripts/run_exp3.py --replay --all --skip-done", "timing (idle machine)"),
        ("geometry", f"{PY} scripts/report.py --exp exp3", "tables"),
    ]),
    "exp4": ("Fresh per-frame depth and ICP (reuses Exp 3's PnP runs as its baseline)", [
        ("geometry", f"{PY} scripts/run_exp4.py --dev", "tunes the ICP settings"),
        ("geometry", f"{PY} scripts/run_exp4.py --all", "quality"),
        ("geometry", f"{PY} scripts/run_exp4.py --replay --all", "timing (idle machine)"),
        ("geometry", f"{PY} scripts/report.py --exp exp4", "tables"),
    ]),
    "exp5": ("Surface memory: keyframes that grow the model", [
        ("geometry", f"{PY} scripts/run_exp5.py --tune", "freezes the trigger thresholds"),
        ("geometry", f"{PY} scripts/run_exp5.py --all", "timing, quality and budget-matched runs"),
        ("geometry", f"{PY} scripts/report.py --exp exp5", "tables"),
    ]),
    "exp6": ("Bundle adjustment over recent keyframes", [
        ("geometry", f"{PY} scripts/run_exp6.py --all", "timing, then quality"),
        ("geometry", f"{PY} scripts/report.py --exp exp6", "tables"),
    ]),
    "exp8": ("Rendered-model masks instead of per-frame segmentation", [
        ("geometry", f"{PY} scripts/tune_exp8.py", "freezes the occlusion-check thresholds"),
        ("geometry", f"{PY} scripts/run_exp8.py --all", "evaluation clips"),
        ("geometry", f"{PY} scripts/run_exp8.py --all --dev", "development clips"),
        ("geometry", f"{PY} scripts/report.py --exp exp8", "tables"),
    ]),
    "exp9": ("Feed-forward 3D models (CUT3R, VGGT) as the pose source", [
        ("geometry", f"{PY} scripts/ff3d/export_exp9.py", "export frames and masks for the model envs"),
        ("geometry", f"{CUT3R} scripts/ff3d/prepass_cut3r.py --exp9", "CUT3R pre-pass (own env)"),
        ("geometry", f"{VGGT} scripts/ff3d/prepass_vggt.py --exp9", "VGGT pre-pass (own env)"),
        ("geometry", f"{PY} scripts/run_exp9.py --all", "quality and recorded timing"),
        ("geometry", f"{PY} scripts/report.py --exp exp9", "tables"),
    ]),
    "exp10": ("Complete the shape up front with SAM 3D Objects", [
        ("geometry", f"{PY} scripts/img3d/export_exp10.py --all", "export images and masks"),
        ("geometry", f"{SAM3D} -u scripts/img3d/prepass_sam3d.py --exp10", "SAM 3D build, ~5 min per clip (own env)"),
        ("geometry", f"{PY} scripts/run_exp10.py --tune", "nudge settings and fit gates on the tuning clip"),
        ("geometry", f"{PY} scripts/run_exp10.py --all", "timing and quality"),
        ("geometry", f"{PY} scripts/report.py --exp exp10", "tables"),
    ]),
    "exp11": ("Growing surfel model (flow + ICP pose)", [
        ("geometry", f"{PY} scripts/run_exp11.py", "evaluation clips"),
        ("geometry", f"{PY} scripts/run_exp11.py --summary", "table"),
    ]),
    "exp12": ("Keyframe memory with per-frame depth fit and seam fix (depthfit)", [
        ("geometry", f"{PY} scripts/run_exp12.py", "quality"),
        ("geometry", f"{PY} scripts/run_exp12.py --timing", "real-time playback (idle machine)"),
        ("geometry", f"{PY} scripts/run_exp12.py --quality-rt", "quality with jobs landing at measured times"),
        ("geometry", f"{PY} scripts/run_exp12.py --summary", "table"),
    ]),
    "demo": ("Live demo's fast grow, replayed offline on a clip (and its tests)", [
        ("realtime_tracking/live", f"{PY} -m pytest -q", "the live demo's tests"),
        ("realtime_tracking/live", f"{PY} bench_grow.py --clip car-roundabout --texture numbers",
         "fast grow on DAVIS car-roundabout"),
        ("realtime_tracking/live", f"{PY} bench_grow.py --clip car-roundabout --texture numbers --method exp12",
         "Exp 12's live wrapper on the same clip, for comparison"),
        ("realtime_tracking/live", f"{PY} bench_grow.py --clip car-roundabout --texture numbers --no-atlas",
         "fast grow without motion following (optical flow)"),
    ]),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", nargs="?", help="one of: " + ", ".join(EXPERIMENTS))
    ap.add_argument("--run", action="store_true", help="run the steps (default: only print them)")
    ap.add_argument("--from", dest="start", type=int, default=1, help="first step to run (1-based)")
    args = ap.parse_args()
    if not args.experiment:
        for name, (title, steps) in EXPERIMENTS.items():
            print(f"  {name:9s} {title} ({len(steps)} steps)")
        return 0
    if args.experiment not in EXPERIMENTS:
        ap.error(f"unknown experiment {args.experiment!r}; choose from {', '.join(EXPERIMENTS)}")
    title, steps = EXPERIMENTS[args.experiment]
    print(f"{args.experiment}: {title}")
    for i, (folder, cmd, note) in enumerate(steps, 1):
        if i < args.start:
            continue
        print(f"\n[{i}/{len(steps)}] (in {folder}/) {cmd}" + (f"\n        # {note}" if note else ""), flush=True)
        if args.run:
            r = subprocess.run(shlex.split(cmd), cwd=ROOT / folder)
            if r.returncode:
                print(f"\nstep {i} failed (exit {r.returncode}); resume with --from {i}", file=sys.stderr)
                return r.returncode
    if not args.run:
        print("\n(printed only; add --run to run these steps)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
