# Geometry: 3D texture wrapping

This folder is the project's wrapping layer. Layer 1 (`realtime_tracking/`) finds the object a text prompt describes and follows its outline through the video. This layer takes that object and paints a texture onto it so it looks printed on: the texture should move, turn and bend with the object while the rest of the frame stays untouched.

Getting that right is mostly a tracking problem. If the texture slides across the object as it moves, the illusion breaks. So this folder is a set of experiments that compare ways of keeping a texture attached, from cheap 2D image warps to full 3D pose tracking, scored on shared clips with shared metrics. The `wrap3d` Python package holds the methods, metrics and runners. The `scripts/` folder runs each experiment.

## What to read

1. **This README** for setup, data and how to run things.
2. **[3d_wrapping_plan.md](3d_wrapping_plan.md)** for what each experiment tests and how it is scored, plus the decision log of open questions.
3. **[evaluation_clips.md](evaluation_clips.md)** for which videos we use and why.
4. **`results/expN.md`** for each experiment's write-up. These are still being reviewed and aren't committed yet.

`specs/` and `plans/` hold the build spec and step-by-step task lists that the coding agents worked from. They are very detailed and you shouldn't need them unless you're changing how something is built. `scripts/envs/README.md` covers the separate Python environments for models that can't share the main one.

## What we've found so far

Every conclusion below is proposed and waiting for team review. Each write-up has the numbers.

- **Exp 1, 2D tracking.** A single homography and a 2D triangle mesh are both serious baselines. Dense optical flow gets the lowest slip on some clips, but it keeps a valid texture on too little of the object and is too slow to use alone.
- **Exp 2, geometry.** A fitted plane or cylinder holds up well as a cheap shape. A mesh from Depth Pro depth is the baseline for predicted shape. Triplanar mapping is the option to use when the texture must reach surface first seen after the first frame.
- **Exp 3, shape once plus PnP.** Building the shape once and tracking its pose with PnP slips less than a homography on every dataset, and runs at about 40–54 fps at 640×480 (wrapping only, cached masks). Dense flow still slips less where it has coverage. PnP's main weakness is that it only knows the surface visible in the first frame.
- **Exp 4, fresh depth and ICP.** ICP on per-frame depth lost track far more often than PnP, so PnP stays the pose method. Rebuilding the shape every frame didn't clearly help, so the fixed shape stays the default. A Kalman filter on scale isn't needed.
- **Exp 5, surface memory.** Keeping keyframes and growing the model as new surface appears made little difference across all clips, but helped a lot when the object turned far away: on the long turn-away clip, coverage went from 19% to 41% and lost frames from 66% to none. Keep it as an option for turn-away and recovery cases.
- **Exp 6, bundle adjustment.** Joint bundle adjustment helps on turntable motion but can hurt on long turn-aways. It occasionally makes the texture jump when a solve lands and adds about 47 ms of latency. Keep it as an optional mode, off by default.
- **Exp 8, rendered masks instead of segmentation.** Using the tracked model's rendered outline instead of segmenting every frame is 2.1–2.6× faster, and where the object stays in view it textures about the same area. But it misses things passing in front of the object and can keep drawing a badly wrong pose without noticing. Keep per-frame segmentation for now. This experiment also showed that every mode textures only the surface seen in the first frame, which limits the wrap more than the choice of mask.
- **Exps 7 and 9** haven't started. After them we plan to try predicting the object's full shape, back side included, from the first frame (see the plan).

## Setup

Everything runs on an Apple-silicon Mac. Create one virtual environment at the repo root and install both requirement files. `geometry/requirements.txt` needs numpy 2, which conflicts with the root file's `numpy==1.26.4` pin, so the install uses an override:

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
echo "numpy==2.5.5" > /tmp/numpy-override.txt
uv pip install --override /tmp/numpy-override.txt \
    -r requirements.txt -r geometry/requirements.txt -e geometry
cd geometry && python -m pytest tests/test_env.py -v
```

On macOS, Open3D needs `brew install libusb` first.

To run the full test suite from `geometry/`:

```bash
KMP_DUPLICATE_LIB_OK=TRUE KMP_INIT_AT_FORK=FALSE OMP_NUM_THREADS=1 ../.venv/bin/python -m pytest -q
```

The environment variables stop PyTorch's and Open3D's OpenMP libraries from crashing each other. Slow tests, mostly ones that load real models, are skipped unless you pass `--runslow`.

## Getting the data

Datasets go in `geometry/data/` and model weights in the Hugging Face cache (`~/.cache/huggingface/hub`). Neither is committed. The full list of sources, sizes and licences is under [Data sources](#data-sources) at the end. Run these from `geometry/` unless noted:

```bash
# DAVIS clips (run from the repo root; layer 1's helper)
python realtime_tracking/download_ref_davis.py car-roundabout car-shadow bmx-trees dance-twirl lab-coat

python scripts/download_tapvid.py                     # TAP-Vid-DAVIS point tracks
python scripts/download_tmt_pot.py                    # TMT clips and POT-280 V06
python scripts/download_ycbv.py --base                # YCB-Video meshes and camera files
python scripts/download_ycbv.py --meta                # YCB-Video pose labels
python scripts/download_ycbv.py --scenes 53:13 53:4 49:3   # the three YCB-Video objects we use
python scripts/make_synthetic.py --all                # render our synthetic scenes
```

Kubric needs TensorFlow, which lives in its own throwaway environment so it never touches the main one:

```bash
uv venv --python 3.12 data/.kubric_env
uv pip install --python data/.kubric_env/bin/python tensorflow tensorflow-datasets gcsfs
data/.kubric_env/bin/python scripts/convert_kubric.py --n 10
```

Then build the cached inputs the experiments read:

```bash
python scripts/cache_masks.py davis --all             # SAM 3 + EdgeTAM masks (also: tmt, pot)
python scripts/build_landmarks.py tapvid --all        # DAVIS landmarks from TAP-Vid
python scripts/build_landmarks.py corners             # TMT and POT-280 corner landmarks
python scripts/build_landmarks.py cotracker --clip tmt/dl_mugIII_s1   # mug pseudo-labels
```

Models only load from the local cache, and a missing model raises an error instead of downloading quietly. Set `WRAP3D_ALLOW_DOWNLOAD=1` once to fetch one. SAM 3 is gated on Hugging Face, so you need to request access and log in first.

## Running the experiments

Run everything from `geometry/` with the repo-root environment (`../.venv/bin/python`). Each run writes a folder under `runs/<exp>/<clip>/<method>/<run_id>/` with its settings, metrics and any videos. Each sweep also writes a `manifest_*.json` listing every run and any errors. Write-ups go in `results/`.

Most experiments follow the same pattern:

1. **Tune** on the development clips (`--dev` or `--tune`), which freezes any thresholds.
2. **Run quality** on the evaluation clips. These runs process every frame with no time pressure.
3. **Run timing.** These runs replay each clip in real time, three times, and measure frame rate and latency. They are only meaningful on an idle machine. Close other heavy apps, keep the laptop awake (for example with `caffeinate -i`), and don't run tests at the same time. The newer scripts refuse to start if the 1-minute load average is 4 or more or another benchmark is running.
4. **Generate tables** with `python scripts/report.py --exp expN`.

| Experiment | Commands |
| --- | --- |
| 1: 2D tracking | `run_exp1.py --dev`, then `--all --skip-done`, then `--replay --all` for timing, then `--report` |
| 2: geometry | `run_exp2.py --dev`, then `--all` |
| 3: shape once plus PnP | `run_exp3.py --dev`, then `--all --skip-done`, then `--replay --all --skip-done` |
| 4: fresh depth and ICP | `run_exp4.py --dev` (tunes the ICP settings), then `--all`, then `--replay --all` |
| 5: surface memory | `run_exp5.py --tune`, then `--all` (timing, quality and budget-matched runs) |
| 6: bundle adjustment | `run_exp6.py --all` (timing, then quality) |
| 8: rendered masks | `tune_exp8.py` (freezes the occlusion-check thresholds), then `run_exp8.py --all` and `run_exp8.py --all --dev` |
| 10: shape completion | the SAM 3D Objects pre-pass first (`scripts/img3d/prepass_sam3d.py --exp10`, in its own environment; see `scripts/envs/README.md`), then `run_exp10.py --tune` (nudge settings and fit check on the tuning clip, written to `data/cache/exp10_tuning.json`), then `--all` (timing, then quality) |

Most scripts take `--clips` to run a subset (matching part of the clip id), and all take `--help`. The Experiment 4–10 sweeps resume where they left off unless you pass `--no-skip-done`. Experiments 1 and 3 resume only when you pass `--skip-done`.

A few details worth knowing:

- **Experiments 1–7 read cached masks**, so their timing covers the wrapping layer alone. Experiment 8 runs SAM 3 and EdgeTAM live, so its timing includes segmentation.
- **Experiment 4 reuses Experiment 3's PnP runs** as its baseline when the clip and inputs match, instead of rerunning them.
- **Experiments 5, 6 and 8 run their background jobs differently in the two kinds of run.** Timing runs use a real background thread. Quality runs use a stand-in that delivers each job's result after the delay measured in the timing run, so quality is scored as if the job had finished at the speed the timing run saw. That is why timing runs first.
- **Experiment 1 writes videos** (`grid.mp4`, `material.mp4`) for one evaluation clip per dataset. Pass `--videos all` for every clip.

## Code layout

| Path | What's there |
| --- | --- |
| `wrap3d/methods/` | The tracking methods: `bbox`, `homography`, `mesh2d` and `flow` (Exp 1), `pnp` and `photometric` (Exp 3), `icp` (Exp 4), `memory` (Exp 5), `ba_tracker` (Exp 6), `maskless` (Exp 8). All share the interface in `base.py` |
| `wrap3d/metrics/` | One file per metric: slip, distortion, coverage, pose error, jumps and so on |
| `wrap3d/runner/` | Runs a method over a clip (`offline.py` for quality, `realtime.py` and `replay.py` for timing), the clip matrix (`matrix.py`) and report tables |
| `wrap3d/data/` | Loaders for each dataset, all returning the same `Clip` object |
| `wrap3d/synthetic/` | The synthetic scene catalogue and renderer |
| `wrap3d/groundtruth/` | Landmark building, including the CoTracker3 pseudo-labeller |
| `wrap3d/render.py`, `texture.py` | The shared renderer and the shared texture lookup, shading and compositing step |
| `wrap3d/depth.py`, `intrinsics.py` | Depth models and camera intrinsics |
| `annotations/` | Landmark files and the evidence for how they were made (committed) |
| `data/`, `runs/` | Datasets, caches and run outputs (not committed) |

## Dataset notes

These are the details you'd otherwise rediscover the hard way.

**Cached masks.** SAM 3 finds the object on frame 0 from a text prompt, then EdgeTAM follows it. Against DAVIS's ground-truth masks, average overlap (IoU) per clip:

| Clip | Mean IoU | Note |
| --- | ---: | --- |
| car-roundabout | 0.986 | |
| car-shadow | 0.976 | |
| bmx-trees#1 (bicycle) | 0.457 | Weak: a thin bike behind branches, and a poor first-frame pick |
| bmx-trees#2 (cyclist) | 0.778 | |
| dance-twirl | 0.883 | |
| lab-coat | 0.964 | |

**TMT and POT-280.**

- Frame numbers in our code start at 0. TMT's file names start at 1, so `frame00001.jpg` is frame 0.
- Corners go clockwise from top-left in both datasets.
- TMT's corner labels came from a tracker started by hand. On the mug, one corner slides off the mug between about frames 340 and 900, so the mug's corners are loose.
- POT-280 labels only every second frame. Its release doesn't explain its flags or variants. Drawing the labels over the video shows that flag 0 means visible, 1 occluded and 2 partly out of frame, and that the variants `_1` to `_7` are scale, rotation, perspective, motion blur, occlusion, out of view and unconstrained.
- Flat objects (books, posters) get 4 corners plus a 4×4 grid of interior points mapped through the corners. The mug gets corners only.

**YCB-Video.**

- Everything is converted from millimetres to metres.
- A pixel counts as visible only where the rendered mesh hits the object and the dataset's visible-object mask agrees, so other objects in front are excluded.
- The sensor depth is available only as a labelled control.
- The objects sit still while the camera moves, so we picked windows of about 300 frames where the object turns at least 30° relative to the camera.
- The dataset notes that some original poses are imprecise. "Exact" here means exact with respect to the dataset's labels.

**Kubric.**

- Kubric stores distance to the camera centre rather than depth along the view axis. Its cameras also use Blender's axis convention. The converter fixes both.
- Objects tumble, so some scenes lose most of their landmarks by the end.

**CoTracker3 pseudo-labels.**

- CoTracker3 is used only to make labels, never inside a method.
- One call over the 1,047-frame mug clip runs out of memory, and chaining short calls drifts. So we run overlapping 60-frame windows, each anchored at the start, and drop frames where neighbouring windows disagree by more than 2 px.
- Against TAP-Vid's human tracks this gives a median error of 2.1 px (95th percentile 24.9 px).
- On the mug, frames 360–760 were removed after review because only the rim tracks survived there.
- Contact sheets are in `annotations/evidence/cotracker3/`. To add hand labels, run `python scripts/click_landmarks.py <clip> --annotator <name>`.

## Models

Depth model speed on one 640×480 frame (Apple M4 Pro, MPS, float16, warm call):

| Model | Time | Output |
| --- | ---: | --- |
| `depthpro` | 3,312 ms | Metric depth plus a focal-length estimate (peak memory 8.7 GB) |
| `dav2_rel_small` | 58 ms | Relative inverse depth, never used as real depth without an explicit conversion |
| `dav2_metric_indoor_small` | 47 ms | Metric depth up to 20 m, no focal estimate |
| `dav2_metric_outdoor_small` | 50 ms | Metric depth up to 80 m, no focal estimate |

Depth Pro's depth scales linearly with the focal length it assumes. When a run uses a different `K`, the depth is rescaled to match (`depth.rescale_depth_to_focal`). The shared Open3D renderer takes about 21 ms for a 50,000-triangle mesh at 640×480.

## Data sources

Every download, with where it came from, its size and its licence. Add a row here whenever you fetch something new.

| dataset | URL | size | licence | date |
|---------|-----|------|---------|------|
| DAVIS 2017 val 480p, 5 clips (`car-roundabout`, `car-shadow`, `bmx-trees`, `dance-twirl`, `lab-coat`): JPEG frames + palette annotations, fetched by `python realtime_tracking/download_ref_davis.py <clips>` with HTTP range requests into `realtime_tracking/data/ref_davis17/` | https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip | 42 MB on disk, 332 frames + 332 masks (ranges from the 830 MB zip) | DAVIS terms at davischallenge.org (not checked here) | 2026-11-29 |
| Ref-DAVIS17 text expressions (fetched by the same helper) | https://www.mpi-inf.mpg.de/fileadmin/inf/d2/khoreva/davis_text_annotations.zip | 92 KB on disk | see the Ref-DAVIS17 authors' page (not checked here) | 2026-11-29 |
| TAP-Vid-DAVIS (`python scripts/download_tapvid.py` into `data/tapvid/`; URL from the google-deepmind/tapnet TAP-Vid README) | https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip | 1,668,710,491 B zip (sha256 `60eb6239…2031b6`); 2.48 GB `tapvid_davis.pkl` | annotations CC BY 4.0; videos owned by their creators (archive README) | 2026-11-29 |
| Depth Pro (`apple/DepthPro-hf`, rev de816c8c), model | https://huggingface.co/apple/DepthPro-hf | 1.90 GB | apple-amlr (Apple ML Research, research use) | 2026-11-29 |
| Depth Anything V2 Small (`depth-anything/Depth-Anything-V2-Small-hf`, rev 5426e4f0), model | https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf | 99 MB | apache-2.0 | 2026-11-29 |
| DA-V2 Metric Indoor Small (`depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`, rev 8078d68a), model | https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf | 99 MB | not stated on the HF card (check upstream before redistribution) | 2026-11-29 |
| DA-V2 Metric Outdoor Small (`depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf`, rev fd2c2202), model | https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf | 99 MB | not stated on the HF card (check upstream before redistribution) | 2026-11-29 |
| TMT (Tracking Manipulation Tasks) raw frames, 3 clips (`python scripts/download_tmt_pot.py tmt` into `data/tmt/`): Book I `dl_bookI_s1` (1299 frames) | https://sites.ualberta.ca/~vis/trackDB/dl_images/dl_bookI_s1.zip | 114,722,210 B | not stated on the download pages | 2026-11-29 |
| TMT Mug III `dl_mugIII_s1` (1047 frames) | https://sites.ualberta.ca/~vis/trackDB/dl_images/dl_mugIII_s1.zip | 82,604,270 B | not stated on the download pages | 2026-11-29 |
| TMT Book III `dl_bookIII_s1` (1446 frames) | https://sites.ualberta.ca/~vis/trackDB/dl_images/dl_bookIII_s1.zip | 119,513,651 B | not stated on the download pages | 2026-11-29 |
| TMT corner ground truth, one text file per clip (same script; `data/tmt/gt/`) | https://sites.ualberta.ca/~vis/trackDB/dl_tdata/dl_bookI_s1.txt (and `dl_mugIII_s1.txt`, `dl_bookIII_s1.txt`) | 92,267 / 74,375 / 102,704 B | not stated on the download pages | 2026-11-29 |
| POT-280 `annotation.zip` (all objects; only V06 is used) (`python scripts/download_tmt_pot.py pot` into `data/pot280/`) | https://liangp.github.io/data/pot280/annotation.zip | 4.07 MB (4,070,406 B) | not stated on the benchmark page | 2026-11-29 |
| POT-280 Poster-1 pack `V06.zip` (7 AVIs of 501 frames, 1280x720, 30 fps, MPEG-1); the publisher's Drive link, fetched from the direct URL with `confirm=t` | https://drive.google.com/file/d/1f2cue3bkqElYo3M6-frgq2-jG_u7fg5U/view (direct: https://drive.usercontent.google.com/download?id=1f2cue3bkqElYo3M6-frgq2-jG_u7fg5U&export=download&confirm=t) | 178.0 MB (178,008,019 B) | not stated on the benchmark page | 2026-11-30 |
| SAM 3 (`facebook/sam3`), model, gated (access request and HF token); layer 1's detector, used by `scripts/cache_masks.py` | https://huggingface.co/facebook/sam3 | 3.44 GB | gated model terms on the HF card (not checked here) | 2026-11-30 |
| EdgeTAM (`yonigozlan/EdgeTAM-hf`), model; layer 1's tracker | https://huggingface.co/yonigozlan/EdgeTAM-hf | 55.9 MB | not checked here (see the HF card) | 2026-11-30 |
| CoTracker3 offline: repository code at commit `82e02e80…` via `torch.hub` (`facebookresearch_co-tracker_<sha>` in the torch hub cache) and checkpoint `scaled_offline.pth` (`checkpoints/` there; sha256 `2670d456…ce7834`); labelling tool only (`wrap3d.groundtruth.cotracker`) | https://github.com/facebookresearch/co-tracker/tree/82e02e8029753ad4ef13cf06be7f4fc5facdda4d and https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth | code 36 MB on disk; checkpoint 101,890,938 B | CC BY-NC 4.0 (repository LICENSE.md) | 2026-11-30 |
| YCB-Video (BOP) `ycbv_base.zip` (camera files, dataset notes) (`python scripts/download_ycbv.py --base` into `data/ycbv/`) | https://huggingface.co/datasets/bop-benchmark/ycbv/resolve/main/ycbv_base.zip | 15,805 B | YCB-Video: see the BOP / PoseCNN pages (not checked here) | 2026-11-30 |
| YCB-Video `ycbv_models.zip` (21 meshes in mm: `models/`, `models_eval/`, `models_fine/`) (same command) | https://huggingface.co/datasets/bop-benchmark/ycbv/resolve/main/ycbv_models.zip | 524,634,729 B | as above | 2026-11-30 |
| YCB-Video test subset, by HTTP range requests into the 14.97 GB `ycbv_test_all.zip` (never downloaded whole): `scene_{gt,camera,gt_info}.json` of all 12 test scenes (`--meta`), and `rgb/`, `depth/`, `mask_visib/` (chosen objects only) of scenes 49 and 53 (`--scenes 53:13 53:4 49:3`) | https://huggingface.co/datasets/bop-benchmark/ycbv/resolve/main/ycbv_test_all.zip | 2.4 GB on disk (3,237 frames: 6,474 rgb/depth images, 4,073 masks); about 3.1 GB transferred | as above | 2026-11-30 |
| Kubric MOVi-E 256x256 validation, shards 00000-00008 of 64 (the first 9 of the 64 TFRecords; 35 videos, of which 10 qualify), read anonymously with gcsfs from the public bucket and converted once by `data/.kubric_env/bin/python scripts/convert_kubric.py --n 10` into `data/kubric/` (raw shards kept in `data/kubric_raw/`) | gs://kubric-public/tfds/movi_e/256x256/1.0.0 | 978,991,371 B fetched (9 shards of 81-120 MB plus `dataset_info.json`, `features.json`); converted scenes 76 MB | Kubric is Apache-2.0; the MOVi assets are Google Scanned Objects (CC BY 4.0) and the backgrounds HDRI Haven (CC0) (per the Kubric repository, not re-checked here) | 2026-11-30 |
