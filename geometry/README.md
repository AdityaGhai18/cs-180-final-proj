# wrap3d

3D texture-wrapping research layer.

## Setup

From the repo root. `geometry/requirements.txt` pins numpy 2.x, which overrides
the root `numpy==1.26.4` pin (opencv-python 5.1 needs numpy>=2), so the install
needs an override file:

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
echo "numpy==2.5.5" > /tmp/numpy-override.txt
uv pip install --override /tmp/numpy-override.txt \
    -r requirements.txt -r geometry/requirements.txt -e geometry
cd geometry && python -m pytest tests/test_env.py -v
```

On macOS, Open3D needs `brew install libusb` first.

Slow tests are skipped unless `--runslow` is passed.

## Experiment 4

From `geometry/`, run `python scripts/run_exp4.py --dev` to tune the two builder-left ICP
defaults on the development clips. The frozen values are `grad_thresh=3.0` and
`normal_radius_voxels=2.0`; the symmetry-aware selection rule and selected run IDs are in
`runs/exp4_tune/manifest_20261201-190152.json`. Then run `python scripts/run_exp4.py --all`
for the Q17-limited offline matrix and `python scripts/report.py --exp exp4` to refresh the
marked table section in `results/exp4.md`. The generator preserves the authored findings; if
that report is absent or has no generated-region markers, it writes `results/exp4_tables.md`.

The matrix reuses Experiment 3 PnP rows when clip, mask, landmarks, Depth Pro reference and
intrinsics match. It runs 11 unique ICP configurations for 17 comparison slots. `RunConfig`
uses `depth_source=depthpro` to build the frame-0 reference; the ICP condition label selects
`dav2_rel_small` or `dav2_metric` for per-frame depth. The script disables model and dataset
downloads. It uses locally cached weights and writes any newly inferred DA-V2 frames to the
ignored depth cache.

The full run completes the five-estimator pose sweep, applies Q23 over the shared dense-pose
clips, then runs follow-ups for the selected rigid estimator. The current offline manifest is
`runs/exp4/manifest_offline_20261201-195351.json`: it selected `colored`, completed all 319
selected conditions, newly ran 174 selected-estimator follow-ups, reused 145 base rows, and
had no errors or missing rows. The earlier p2plane follow-ups are retained and identified as
superseded in `results/exp4.md`. The report also records all 29 matching Experiment 3 PnP
baseline references and the planned `recording/stationary_lighting` skip.

For three-repeat timing, run `python scripts/run_exp4.py --replay --all` only after the
controller confirms the machine is idle and an immediate load check passes. The replay clock
charges measured update wall time plus historical DA-V2 inference milliseconds on depth-cache
hits. On cache misses after frame 0, inference runs inside the measured update and is not charged
again; frame-0 inference is charged to startup. That startup value includes method initialization
and frame-0 DA-V2 inference; it excludes the rest of frame-0 update. Cached depth reads remain part
of update time. This timing model is labelled in each artifact and is not live uncached model
execution under replay contention. The replay reuses the matching
Exp3 PnP timing artifact and records ICP replay artifacts separately. R26 applies to the PnP
comparison: 23 of 29 reused records come from the unverified overnight pass; six come from the
verified resume, so the overnight latencies are context only.

Renderer timing (Open3D raycast, 640×480, ~50k tris, Apple M4 Pro): median 21.5 ms

Depth models (`tests/test_depth_intrinsics.py --runslow`, one 640×480 frame, warm
second call, Apple M4 Pro, torch 2.6.0, transformers 5.24.1). All ran on MPS in
fp16 with no CPU fallback; `ms` is preprocess + inference + post-process:

| model | device / dtype | ms | output | notes |
|-------|----------------|----|--------|-------|
| `depthpro` | mps / float16 | 3312 | `metric_Z` + `focal_px`, `fov_deg` | peak memory 8.7 GB (< 18 GB); FOV head loaded with `use_fov_model=True` |
| `dav2_rel_small` | mps / float16 | 58 | `relative_inverse` | never used as Z without a named conversion |
| `dav2_metric_indoor_small` | mps / float16 | 47 | `metric_Z` (max 20 m) | no focal output: not rescaled to K |
| `dav2_metric_outdoor_small` | mps / float16 | 50 | `metric_Z` (max 80 m) | no focal output: not rescaled to K |

Depth Pro's post-processing computes `Z = f / (width · inverse_depth)`, linear in
`f` (checked from the installed source), so depth is cached per clip and frame. The
runner passes the raw model depth in `InitData.depth`; a method that unprojects it
with a different `K` rescales by `f_run / f_model` itself
(`depth.rescale_depth_to_focal` / `depth.match_depth_to_K`).

Model loads use the local Hugging Face cache only (`local_files_only=True`); a
missing checkpoint raises. After the user approves a download, fetch it once with
`DepthModel.load(name, allow_download=True)` or `WRAP3D_ALLOW_DOWNLOAD=1`, e.g.
`WRAP3D_ALLOW_DOWNLOAD=1 python -m pytest tests/test_depth_intrinsics.py --runslow`.

## Data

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
| YCB-Video test subset, by HTTP range requests into the 14.97 GB `ycbv_test_all.zip` (never downloaded whole): `scene_{gt,camera,gt_info}.json` of all 12 test scenes (`--meta`), and `rgb/`, `depth/`, `mask_visib/` (chosen objects only) of scenes 49 and 53 (`--scenes 53:13 53:4 49:3`) | https://huggingface.co/datasets/bop-benchmark/ycbv/resolve/main/ycbv_test_all.zip | 2.4 GB on disk (3,237 frames: 6,474 rgb/depth images, 4,073 masks); about 3.1 GB transferred (0.02 GB json, 1.76 GB scene 49, scene 53's 0.68 GB fetched twice before the script grouped objects per scene) | as above | 2026-11-30 |
| Kubric MOVi-E 256x256 validation, shards 00000-00008 of 64 (the first 9 of the 64 TFRecords; 35 videos, of which 10 qualify), read anonymously with gcsfs from the public bucket and converted once by `data/.kubric_env/bin/python scripts/convert_kubric.py --n 10` into `data/kubric/` (raw shards kept in `data/kubric_raw/`) | gs://kubric-public/tfds/movi_e/256x256/1.0.0 | 978,991,371 B fetched (9 shards of 81-120 MB plus `dataset_info.json`, `features.json`); converted scenes 76 MB | Kubric is Apache-2.0; the MOVi assets are Google Scanned Objects (CC BY 4.0) and the backgrounds HDRI Haven (CC0) (per the Kubric repository, not re-checked here) | 2026-11-30 |

Models live in the Hugging Face cache (`~/.cache/huggingface/hub`), not under `data/`.

### Cached masks (`edgetam_cached`)

SAM 3 on frame 0, then EdgeTAM over every frame (`scripts/cache_masks.py davis --all`). Mean IoU
against the DAVIS ground-truth instance mask over all frames:

| clip | mean IoU | note |
|------|---------:|------|
| car-roundabout | 0.986 | |
| car-shadow | 0.976 | |
| bmx-trees#1 (bicycle) | 0.457 | weak pick (IoU 0.45 at frame 0); thin bike behind branches |
| bmx-trees#2 (cyclist) | 0.778 | |
| dance-twirl | 0.883 | |
| lab-coat | 0.964 | |

### TMT and POT-280 corner clips

Readers: `wrap3d.data.tmt.load_tmt` (`tmt/dl_bookI_s1`, `tmt/dl_mugIII_s1`, `tmt/dl_bookIII_s1`) and
`wrap3d.data.pot280.load_pot` (`pot/V06_k`). Corner landmarks (`geometry/annotations/{tmt,pot}__*`,
sources `tmt_corners` / `pot_corners`, strength `exact`) are written by
`python scripts/build_landmarks.py corners`. `scene_type` is `indoor` for both.

- **Frame indexing.** Frame indices are 0-based. TMT names are 1-indexed: `frame00001.jpg` is t=0,
  so `frame{t+1:05d}.jpg`. POT annotation row t is video frame t (checked by overlay on V06_1..7).
- **Corner order.** TMT: UL, UR, LR, LL. POT: TL, TR, BR, BL (all clockwise from top-left).
  TMT row 0 is a manual initialisation and later rows are tracker output; on the rotating mug
  the lower-right corner leaves the mug from about frame 340 (back on it by about 900), so treat Mug III corners as loose; the TMT JSON notes say so.
- **POT annotation density.** Only every second frame is annotated (251 of 501); all-zero rows are
  unannotated and give no landmark entry (NaN corners, empty quad mask).
- **POT flags (inferred, not documented).** The release has no legend. Overlays confirm
  0 = visible, 1 = occluded (V06_5: paper held over the poster) and 2 = partly out of view
  (V06_6: poster at the frame edge; V06_4 has two such frames). Landmarks mark any non-zero flag
  `occluded`, positions still reported.
- **POT suffix mapping (inferred).** `_1` scale, `_2` rotation, `_3` perspective, `_4` motion blur,
  `_5` occlusion, `_6` out of view, `_7` unconstrained. This comes from the paper's challenge order and
  the flag pattern. The frames agree: the poster scales in _1, rotates in _2, has perspective in _3, is
  occluded in _5, leaves the frame in _6, and a paper table listing the challenges in this order is
  visible in _5.
- **Planar grid.** Books and posters get 4 corner landmarks plus a 4x4 interior grid
  (`(i+1)/5` of the unit square, mapped through each frame's corner homography; ids 4..19).
  Mug III is `planar=False`: 4 corner landmarks only.
- **Quad mask.** `masks["quad_from_corners"]` is the filled corner quad. It is a labelled control,
  not a visible-surface mask: it covers whatever occludes the target.
- **POT-280 variants.** Used: `V06_2` (rotation) and `V06_5` (occlusion). V06_2 is the clean in-plane
  rotation case (the poster is upside down by t=375, no flags), which tests texture placement under large
  rotation. V06_5 is the only variant with real occlusion flags (20 occluded frames), which tests
  occluded-frame handling and the quad-is-not-a-mask caveat. The other five were previewed (frames
  t=1, 125, 251, 375, 499 with the corner overlay) and not chosen: _1, _3 and _4 show the poster mostly
  upright with moderate scale or viewpoint change, _6 spends long stretches partly out of frame, and _7
  mixes conditions. Two variants keep the batch small; the rest can be added by editing `POT_VARIANTS`.
- **Mask caching** (`edgetam_cached`) uses prompts `"a book"`, `"a mug"`, `"a poster"` via
  `python scripts/cache_masks.py {tmt,pot} --all`; SAM 3's pick is the instance with the highest IoU to
  the quad on frame 0. Not run in this task (the layer-1 model download is the controller's).

### YCB-Video

Reader: `wrap3d.data.ycbv.load_ycbv_scene(root, scene_id, obj_id, frame_range=None)`, clip id
`ycbv/{scene:06d}_{obj:06d}` (plus `@a-b` for a `frame_range`). BOP format, everything converted
from mm to metres. `scene_type` is `indoor`.

- **K** is the scene's `cam_K` from `scene_camera.json` (`source="dataset"`); a clip whose `cam_K`
  changes between images is refused.
- **Masks.** `masks["gt"]` is the object's `mask_visib` (the BOP file index is the object's position
  in that image's `scene_gt.json` list, not its id).
- **Sensor depth** is a control: `meta["sensor_depth"][t]` is lazy, metres
  (`raw * depth_scale / 1000`, 0 -> NaN).
- **Dense ground truth** renders `models/obj_{obj:06d}.ply` at `cam_R_m2c`, `cam_t_m2c`. A pixel is
  visible where the render hits the object and `mask_visib` is set, so other objects in front are
  excluded. Placement comes from the frame-0 `mask_visib`. Frames render on demand;
  `ycbv_dense_gt_cache(clip)` writes `data/cache/ycbv/<scene>_<obj>/gt/{t:06d}.npz` (float32,
  `DenseGT` layout), the landmarks and `cache.json` (written last, marks the cache complete).
- **Landmarks** `landmarks["ycbv_render"]` (strength `exact`): 30 mesh vertices projected at the true
  pose, visibility by ray cast plus `mask_visib`. Read from the cache when present, otherwise
  computed at load (which renders every frame).
- **Cache size.** About 0.45 MB per frame; the three windowed selections (1,000 frames) take about
  0.45 GB under `data/cache/ycbv/` and about a minute to build.
- **Pose quality.** The BOP notes say some original test poses are of low quality (BOP 2019 hand-picked
  75 good images per scene). "Exact" here means exact with respect to the dataset's annotation.
- **Timestamps** assume 30 fps replay.

**Selection** (`YCBV_SELECTION`). In YCB-Video the objects are static and the camera moves, so all
objects in a scene share their rotation. `python scripts/download_ycbv.py --meta` prints, per
(scene, object), the largest angle of `R_t R_0^T` over the whole scene (47.8 to 128.4 degrees across the
12 scenes). Each pick is then a window `frame_range=(a, b)` chosen by `best_window`: about 300 frames
in which the object rotates at least 30 degrees measured from frame a (max angle of `R_t R_a^T`),
preferring the highest minimum visible fraction, then the most rotation. Clip ids are
`ycbv/<scene>_<obj>@a-b`.

| scene | obj | object | frame_range | frames | rotation in window | min visible fraction | role | reason |
|---|---|---|---|---|---|---|---|---|
| 49 | 3 | 004_sugar_box | (159, 559) | 400 | 30.7 deg | 1.00 | textured | printed box with distinct faces; scene 49's camera moves slowly, so no 300-frame window reaches 30 deg (best 27.3) and this is the shortest window that does |
| 53 | 13 | 024_bowl | (128, 428) | 300 | 34.1 deg | 0.99 | symmetric, low texture | plain red bowl with continuous rotational symmetry; the window avoids the frames where it is partly hidden (scene minimum 0.61) |
| 53 | 4 | 005_tomato_soup_can | (128, 428) | 300 | 34.1 deg | 0.99 | textured label on a symmetric shape (optional third) | same scene and window as the bowl, so no extra download |

Only scenes 53 (34.1 deg) and 59 (at least 45 deg) have a 300-frame window reaching 30 degrees. Scene 59
was not downloaded: its cracker box is often occluded (mean visible fraction 0.71), and the download was
capped at about 4 GB.

### Kubric MOVi-E

Reader: `wrap3d.data.kubric.load_kubric(scene_dir)`, clip id `kubric/<scene_id>` (`scene_id = movi_e_<video_name>`),
`scene_type` `indoor`, 24 frames at 256x256, assumed 12 fps. Kubric is the middle step between our
synthetic renders and real footage. Converted once in a throwaway environment (TensorFlow lives
only in `data/.kubric_env`, gitignored under `data/`; the loader never imports it):

```
uv venv --python 3.12 data/.kubric_env
uv pip install --python data/.kubric_env/bin/python tensorflow tensorflow-datasets gcsfs
data/.kubric_env/bin/python scripts/convert_kubric.py --n 10      # --max-gb 1.5 caps the bytes fetched
```

Access worked: `gs://kubric-public/tfds/movi_e` is readable anonymously. The 256x256 validation split is
64 shards of about 110 MB (6.98 GB, 250 videos, 3 to 4 per shard); the 128x128 one is 16 shards (2.1 GB).
The converter fetches shards in order until it has 10 scenes; that took 9 shards (979 MB).

- **Selection.** One dynamic instance with at least 5% of frame 0, at least 3% on average, and at least
  1 m of world travel (the camera also moves). Only 10 of the 35 videos scanned have one.
- **K** is `fx = fy = focal_length / sensor_width * W` (35 / 32 * 256 = 280 px), principal point at
  `((W-1)/2, (H-1)/2)`, `source="dataset"`.
- **Depth** in Kubric is the distance to the camera centre, not Z. The converter divides by
  `sqrt(1 + x^2 + y^2)` (checked: the floor reconstructs to world z = 0 only with this). Cameras are
  Blender-convention and are flipped to OpenCV axes; quaternions are (w, x, y, z).
- **Dense ground truth** has no mesh, so it is built from depth and the true poses with Task 8's rule
  (see `wrap3d/data/kubric.py`): each visible pixel's depth point goes to the object frame and back
  through the frame-0 pose; `uv_ref` is the frame-0 projection through `Placement.from_mask(mask 0)`,
  kept only if the point passes the 1% depth test against the frame-0 depth inside the frame-0
  mask, NaN otherwise. `object_coordinates.npz` is converted and kept but not used.
- **Landmarks** `landmarks["kubric"]` (strength `exact`): 30 frame-0 surface points carried by the
  true pose; `visible` is the 1% depth test against the scene depth. Objects tumble, so some
  scenes lose most landmarks to self-occlusion or leaving the frame (last-frame visible fraction
  0.07 for 4970, 5397 and 5980; 0.93 to 1.0 for 2343 and 9862).
- **Check.** Over every converted scene, the dense `uv_ref` at a landmark's pixel agrees with the
  landmark's frame-0 uv to a median 0.3 to 0.5 px (the rounding of the sampled pixel).

Converted scenes (`KUBRIC_SCENES`): `movi_e_2343 movi_e_2786 movi_e_2840 movi_e_4778 movi_e_4970
movi_e_5397 movi_e_5980 movi_e_7097 movi_e_7550 movi_e_9862`.

### CoTracker3 pseudo-labels

Labelling tool only, never a component of a method (`wrap3d.groundtruth.cotracker`,
`cotracker3_offline` at commit `82e02e80`, MPS, float32, frames resized to the model's 384x512).

- **Long clips.** One call over the 1047-frame mug thrashes memory. Chaining calls (re-querying at
  the previous estimate) drifts: 60-frame links kept 0 of 25 mug seeds in the 2 px round trip,
  240-frame links 1 of 25 (about 3.2 px). Long clips therefore run *anchored* windows (the seed
  frame plus the next 59 frames, queried at the seeds) that overlap by 8 frames. Two windows are
  independent matches, so where they disagree by more than 2 px on overlap frames visible in both,
  both windows' frames are dropped for that track; a window with no checkable seam is dropped too.
- **Validation** (`python scripts/build_landmarks.py cotracker --validate`,
  `annotations/cotracker3_validation.json`), on-target TAP-Vid tracks of the five DAVIS clips
  queried at their first visible frame. Headline, same windowing as the labels: median 2.13 px,
  p95 24.9 px over the 877 observations that survive the seam drops (1,512 dropped). Single call:
  median 3.40, p95 21.6 px (2,389 obs). DAVIS clips are at most 90 frames, so no validation covers
  an anchor gap longer than 89 frames; the mug's reach 1046.
- **Mug III** (`--clip tmt/dl_mugIII_s1`, `annotations/tmt__dl_mugIII_s1/cotracker3_pseudo.json`,
  strength `pseudo`): 25 seeds in the `edgetam_cached` mask, all within the 2 px round trip. The seam
  checks keep frames ~0-350 and ~770-1046 for most tracks; mid-clip only the rim tracks remain,
  and the review notes call that stretch unlabelled. `--review` therefore removes frames 360-760
  (every track) and 664-765 (#19, #23) from the saved tracks (`exclusions` in the JSON, with the
  reviewed and resulting track hashes): 1,365 of 15,283 scored observations, all mid-clip, are no
  longer scored. Visible step at seams: median 0.47, p95 1.43,
  max 2.17 px (within windows 0.10 / 0.24 px). Contact sheets (JPEG) are in
  `annotations/evidence/cotracker3/`; `--review` appends the review notes only while the saved
  tracks match the reviewed hash.
- **Hand labels**: `python scripts/click_landmarks.py <clip> --annotator <name> [--prefill <json>]`;
  a prefill is shown as guidance only, and a save holds just the entries clicked in that session.

## Running

Run everything from `geometry/` with the repo-root venv (`../.venv/bin/python`). Run directories
go to `runs/<exp>/<clip>/<method>/<run_id>/` (gitignored); tables go to `results/`, which is
committed only when asked.

### Experiment 1 (2D tracking baselines)

The clip list is `EVAL_MATRIX["exp1"]` in `wrap3d/runner/matrix.py`, transcribed from
`evaluation_clips.md` §First evaluation batch (`tests/test_matrix.py` checks it against that
table). Development clips: seed-0 synthetic scenes, DAVIS `car-shadow`, TMT `dl_bookI_s1`.

```bash
python scripts/run_exp1.py --dev                     # development clips, all 5 methods
python scripts/run_exp1.py --all --skip-done         # every clip x method x mask source
python scripts/run_exp1.py --replay --all            # replay timing, 3 repeats (run on an idle machine)
python scripts/run_exp1.py --report                  # results/exp1_tables.md
python scripts/run_exp1.py --dev --lk-win 15 --lk-levels 2   # LK tuning grid point -> runs/exp1_tune
```

- Methods: `bbox`, `homography`, `mesh2d`, `flow` (DIS), `flow_farneback`. `--methods`,
  `--clips` (substring of the clip id) and `--masks` restrict a run.
- Each run's label is `"<mask source> / <landmark source>"`. The mug runs twice, once scored
  on its 4 corners and once on CoTracker3 pseudo-labels (skipped if that set is empty). The
  corner quadrilateral mask (`quad_from_corners`) is a labelled control.
- Missing data (a clip, a cached mask source or a landmark file) is skipped with a printed
  reason and listed in `runs/exp1/skipped.json` and in the tables. A run that raises is logged
  in `runs/exp1/manifest_*.json` and the matrix continues.
- Videos (`grid.mp4`, `material.mp4`) are written only for one evaluation clip per dataset
  (`VIDEO_CLIPS` in the script; `--videos all|none` overrides). Every run writes `failures/`.
- The LK window and pyramid levels are frozen in `wrap3d/features.py` from the dev-only grid.
  The write-up is `results/exp1.md`.

### Experiment 3 (fixed geometry and PnP)

Run the commands below from `geometry/` with the repo-root virtual environment.

```bash
python scripts/run_exp3.py --dev
python scripts/run_exp3.py --all --skip-done
python scripts/run_exp3.py --replay --all --skip-done
python scripts/report.py --exp exp3
```

- `--dev` uses the development split and starts with the R20 control on the first 30 frames of
  `synthetic/cylinder_turntable_seed0`. Add `--gate-only` to run that control by itself. The
  frozen PnP loss thresholds are 15 inliers, a 0.3 inlier ratio, and a 4 px median inlier
  reprojection error. RANSAC uses 3 px.
- The full matrix uses Depth Pro and metric Depth Anything V2, plus the explicit `gt_depth` and
  `gt_mesh` controls on synthetic and YCB-Video clips. Ground-truth depth on YCB-Video is the
  sensor depth. Ground-truth meshes are transformed into the frame-0 camera coordinates.
- The focal sweep uses the primary mask and Depth Pro on `cylinder_turntable_seed1`, the YCB-Video
  sugar box, and `car-roundabout`. The nominal focal comes from the dataset on the first two clips
  and the first-frame estimate on `car-roundabout`. Photometric refinement is paired with plain
  PnP on `car-shadow`, `cylinder_lighting_seed1`, and `cylinder_turntable_seed1`.
- `--clips` accepts clip ID substrings. Missing inputs and condition errors appear in
  `runs/exp3/manifest_*.json`. Replay uses three repeats over cached masks. Run it on an idle
  machine.
- The comparison table uses matched frames of `plane_translate_seed1` and the 15–30° interval
  of `cylinder_turntable_seed1`. Refresh just those Exp 1 offline rows to add per-frame slip to
  older baselines.

```bash
python scripts/run_exp1.py --all --clips synthetic/plane_translate_seed1 synthetic/cylinder_turntable_seed1 --videos none
```
