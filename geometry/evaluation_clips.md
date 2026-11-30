# Shared evaluation clips for texture wrapping

Researched 2026-11-29; extended 2026-11-29 with ground-truth-labelled datasets. Companion to the [experiment plan](3d_wrapping_plan.md).

This file is the source of truth for which data the experiments use: clips, targets, mask sources, ground-truth sources, and the development/evaluation split. What each metric means and what counts as ground truth are defined in the experiment plan.

Start with the small public shortlist below, then add controlled recordings for the conditions public footage does not isolate. Selection is based on publisher descriptions, sequence metadata, and download checks; these videos have not yet been watched end to end or scored by our wrapping pipeline. Links are provided here; video archives have not been downloaded into the project.

## Recommended shortlist

| Test | Specific public clip | Why it is useful | What it does not isolate |
| --- | --- | --- | --- |
| Flat object tilting | TMT `dl_bookI_s1` | Book I is the publisher's tilting-book task; a direct homography and texture-coordinate test | Includes appearance/specular effects; does not supply a dense object-surface mask by default |
| Curved rigid object rotating | TMT `dl_mugIII_s1` | Mug III is the publisher's rotation task; useful for comparing a flat warp with a curved model. Its rotational symmetry also makes it the clearest PnP-versus-geometric-ICP test (Experiment 4): texture features constrain rotation about the axis, geometry alone does not | Symmetry and reflections can complicate pose; it is not a calibrated pose-ground-truth sequence |
| Rigid rotation in a natural scene | DAVIS `car-roundabout` | Tests changing viewpoint and attachment on a car | Camera motion and background clutter are mixed in |
| Lighting variation in a natural scene | DAVIS `car-shadow` | Reuses the project's existing test case and adds an appearance-change stress test | The car also moves; this is not the stationary-object lighting experiment |
| Occlusion | TMT `dl_bookIII_s1`; DAVIS `bmx-trees` | Book III is an insertion/occlusion task; the DAVIS sequence provides a more difficult occlusion case | Book insertion alone does not establish a full return-to-view test; cycling combines articulation, blur, and occlusion |
| Clothing/deformation stress test | DAVIS `dance-twirl`; optional `lab-coat` | Candidates for examining garment regions and nonrigid motion | These are not isolated gently bending fabric panels; verify instance masks and annotate a garment region if needed |

The TMT motion descriptions come from its [oriented-motion page](https://sites.ualberta.ca/~vis/trackDB/singlemotion.html). DAVIS sequence identities, splits, and attributes are listed in the authors' [dataset metadata](https://github.com/fperazzi/davis-2017/blob/main/data/db_info.yaml). The proposed use of each sequence is our experimental recommendation.

## TMT: small, directly accessible clips

The [Tracking Manipulation Tasks dataset](https://sites.ualberta.ca/~vis/trackDB/) includes deliberately structured object motion and separate light/speed conditions. Use the unannotated video links, rather than the versions with a tracker's overlay already drawn onto the footage.

| Clip | Direct raw preview video | Frame/ground-truth download page | Verified access |
| --- | --- | --- | --- |
| Tilting book, very slow, diffuse light | [dl_bookI_s1.avi](https://sites.ualberta.ca/~vis/trackDB/dl_videos/dl_bookI_s1.avi) | [Book I downloads](https://sites.ualberta.ca/~vis/trackDB/download_bookI.html) | Video HTTP 200, approximately 5.10 MB; download page HTTP 200 |
| Rotating mug, very slow, diffuse light | [dl_mugIII_s1.avi](https://sites.ualberta.ca/~vis/trackDB/dl_videos/dl_mugIII_s1.avi) | [Mug III downloads](https://sites.ualberta.ca/~vis/trackDB/download_mugIII.html) | Video HTTP 200, approximately 3.56 MB; download page HTTP 200 |
| Book insertion/occlusion, very slow, diffuse light | [dl_bookIII_s1.avi](https://sites.ualberta.ca/~vis/trackDB/dl_videos/dl_bookIII_s1.avi) | Select Book III's downloads from the [motion page](https://sites.ualberta.ca/~vis/trackDB/singlemotion.html) | Video HTTP 200, approximately 5.66 MB |

These AVI links are the publisher's video previews. Use them for quick visual experiments; for quantitative tracking, obtain the corresponding original image sequence and annotation pair from the download page and verify frame count, dimensions, and indexing. Do not assume a preview and a ground-truth file match without checking.

The nominal `nl_bookI_s1` and `nl_mugIII_s1` normal-light URLs currently redirect to these diffuse-light files. Do not treat those URLs as two independent lighting conditions. The direct diffuse-light destinations above avoid that ambiguity.

**Integration:** add a generic video/image-sequence reader for these clips; the current Ref-DAVIS loader is dataset-specific. A tracked quadrilateral can define a planar region on the book, but it is not a visible-object segmentation mask during occlusion. TMT's tracking ground truth should not be described as dense 3D geometry or full object pose.

**Masks and landmarks:** headline results on TMT clips use masks cached from layer 1's SAM 3 + EdgeTAM mode (prompts `"a book"` and `"a mug"`, checked by overlay). The filled corner quadrilateral is derived from the same corners used as landmarks, so it is only a labelled control. The four labelled corners are landmarks on every clip; on the planar books, points mapped through each frame's corner homography add a denser grid. The mug is curved, so only its corners count, supplemented by validated CoTracker3 pseudo-labels.

## DAVIS: easiest integration with the current repository

Use the official [DAVIS 2017 download page](https://davischallenge.org/davis2017/code.html) and its [480p train/validation archive](https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip). The archive endpoint returned a ZIP content type during the link check. The official [visual browser](https://davischallenge.org/davis2016/browse.html) lets you select the older sequences by name.

| Sequence | Split | Frames in publisher metadata | Target | Suggested initial prompt |
| --- | --- | ---: | --- | --- |
| `car-roundabout` | Validation | 75 | the car | `a car` |
| `car-shadow` | Validation | 40 | the car | `a white car` |
| `bmx-trees` | Validation | 80 | both the bicycle and the rider, as two separate targets | `a bicycle`; `a cyclist` |
| `dance-twirl` | Validation | 90 | the dancer (whole person; non-rigid stress test) | `a person` |
| `lab-coat` | Validation | 47 | the person wearing the lab coat (whole person; non-rigid stress test) | Choose a short noun phrase after inspecting the instance |

Counts and splits are from the [publisher metadata](https://github.com/fperazzi/davis-2017/blob/main/data/db_info.yaml). Prompts are starting suggestions, not measured segmentation results. Inspect the palette-index instance IDs before choosing `--object`; do not assume every target is object 1, and record the confirmed id with each run. A person's instance mask is not automatically a garment-only mask; garment regions belong to Experiment 7.

**Landmarks:** TAP-Vid-DAVIS (below) supplies human point tracks for all five sequences.

The existing [download helper](../realtime_tracking/download_ref_davis.py) selectively downloads validation sequences with HTTP range requests. With the project's Python dependencies installed, run from the repository root:

```bash
python realtime_tracking/download_ref_davis.py \
  car-roundabout car-shadow bmx-trees dance-twirl lab-coat
```

This command has been prepared from the existing helper; it has not been executed in this session. The helper also downloads the referring-expression annotations. Downloaded frames and masks belong under `realtime_tracking/data/ref_davis17`, which is already ignored by Git.

`car-turn` is another reasonable future rotation candidate, but it is a **training** sequence. The existing helper rejects training names, so use `car-roundabout` first rather than passing `car-turn` to this command.

These short clips are smoke tests, not strong evidence for long-term drift correction or asynchronous refresh. At the evaluator's assumed 30 fps, 40-90 frames represent roughly 1.3-3 seconds; this is a replay assumption, not a verified source-capture rate. Add longer recordings for bundle adjustment and delayed updates. DAVIS masks support segmentation evaluation, not ground-truth depth, surface coordinates, or 6D object pose.

## POT-280: longer planar tests with geometric annotations

For more extensive planar testing, use the authors' [POT-280 benchmark page](https://liangp.github.io/data/pot280/). Each object has seven sequences spanning several motion and visibility conditions.

Start with the **Poster-1 / V06** object pack:

- [Publisher's V06.zip link](https://drive.google.com/file/d/1f2cue3bkqElYo3M6-frgq2-jG_u7fg5U/view).
- [Official annotation ZIP](https://liangp.github.io/data/pot280/annotation.zip).

I downloaded the approximately 4 MB annotation archive to a temporary directory and verified that `V06_1` through `V06_7` each have 501 rows in their corner-point, homography, and flag files. The video pack is linked from the publisher page and resolves to a Google Drive file page, but its archive has not been downloaded or inspected. Preview the variants before assigning a condition to a particular suffix; the suffix-to-motion mapping was not verified here.

For quantitative evaluation, read the release's flag conventions and identify which annotations are valid or interpolated. Use the corner/homography labels for planar tracking and texture-coordinate tests, excluding occlusion-flagged frames. A filled quadrilateral is not a valid visible-surface mask behind an occluder; as with TMT, headline results use cached SAM 3 + EdgeTAM masks (prompt `"a poster"`) and the quadrilateral is a labelled control. The sequences give a longer planar test than the short DAVIS examples, but do not validate curved-object geometry.

## Ground-truth-labelled datasets

These add ground truth that the clips above lack. See "Ground-truth sources" in the experiment plan for how each is used and how strong it is. None has been downloaded yet; each needs the checks listed before use.

| Dataset | What it provides | Use | Check before use |
| --- | --- | --- | --- |
| [TAP-Vid-DAVIS](https://github.com/google-deepmind/tapnet) ([paper](https://arxiv.org/abs/2211.03726)) | Human point tracks with occlusion flags on the 30 DAVIS 2017 validation videos, including all five above; about 22 tracks per video across the whole frame | Landmarks for the DAVIS clips, after keeping only tracks that start on the target | Coordinate convention: points are believed to be normalized to a 256×256 resize; confirm by overlay on our 480p frames. Count on-target tracks per clip |
| [YCB-Video](https://rse-lab.cs.washington.edu/projects/posecnn) in [BOP format](https://bop.felk.cvut.cz/datasets) ([Hugging Face](https://huggingface.co/datasets/bop-benchmark/datasets)) | 92 real RGB-D videos of 21 household objects with per-frame 6D pose, per-frame intrinsics, visible-object masks and meshes | Real footage with dense true texture coordinates (render the mesh at the true pose) and true pose; sensor depth as a control | The original release is about 265 GB. List the BOP files and sizes first, and download at most three scenes: one textured object that rotates appreciably, plus one symmetric or low-texture contrast |
| [Kubric MOVi](https://github.com/google-research/kubric) ([paper](https://arxiv.org/abs/2203.03570)) | Synthetic videos of rigid objects with known cameras, poses, depth and point tracks; more realistic than our renders | A middle step between our synthetic scenes and real footage | Stored as TFRecords. Convert about 10 MOVi-E validation scenes, each with one large moving rigid object, once in a throwaway environment. If access fails, drop it and record why. **2026-11-30:** access worked (public bucket, anonymous); 10 scenes converted from the first 9 of 64 validation shards (979 MB fetched); ids in the README |

CoTracker3 ([official repository](https://github.com/facebookresearch/co-tracker)) is not a dataset; it supplies pseudo-labels for clips without other landmarks, as described in the experiment plan.

## Controlled clips still worth recording

Public footage is useful for realism. For the following conditions, an inexpensive controlled recording gives a clearer answer than the public candidates found so far.

| Proposed local clip name | Recording procedure | What it isolates |
| --- | --- | --- |
| `stationary_lighting` | Lock camera and object in place. Lock exposure, focus, and white balance. Move a lamp or cast a soft shadow over a textured object for 15-30 seconds. | Appearance changes while geometry stays fixed; look for texture drift and pose changes that should not occur |
| `cloth_gentle_bend` | Slowly bend a patterned cloth panel or soft sheet in front of a fixed camera, beginning with no strong folds or occluders. Include a few visible landmarks for independent evaluation. | Whether local deformation helps; marker-assisted footage should be labeled as such |
| `rigid_turn_return` | On a turntable marked with known angles, slowly rotate an asymmetric textured object away and back for 20-30 seconds. Add translational viewpoint change in a separate take. Keep a few identifiable surface landmarks. | Return-to-view alignment, keyframes, bundle adjustment, and numerical pose accuracy. The object turning already gives parallax (it is equivalent to the camera orbiting it); the translation take adds a second, independent kind of motion |
| `rigid_occlude_return` | Move a rigid object behind an opaque card and bring it back, first with partial occlusion, then complete occlusion. Repeat without changing the object's material. | Re-localization and restoration of the same texture coordinates |

These names describe proposed recordings; no such local video files exist yet. Calibrate the camera with a checkerboard for geometry tests, with focus, zoom, and lens locked (see "Camera intrinsics" in the experiment plan). These recordings are the only clips in this guide with known intrinsics; the TMT and DAVIS clips need a first-frame estimate. Known turntable angles or synthetic camera poses are needed before reporting numerical pose accuracy as ground truth.

## Leads that are not ready-to-download recommendations

- **DeSurT:** relevant to gently deforming surfaces, but the archive linked by the authors' [benchmark index](https://haibinling.github.io/VTB/index.html) returned HTTP 404. Do not plan the first experiment around that link.
- **UCSB lighting benchmark:** the [MTF dataset index](https://sites.ualberta.ca/~vis/mtf/) lists a mirror, but both the checked `UCSB.zip` and `UCSB_GT.zip` paths returned HTTP 404. A verified stationary-lighting video was not recovered from that route.

## First evaluation batch

Use the TMT tilting book, TMT rotating mug, DAVIS `car-roundabout`, DAVIS `bmx-trees`, and DAVIS `dance-twirl` for initial diagnostics. Keep `car-shadow` as a regression case because the repository already contains its saved results. Add the stationary-lighting and gentle-bend recordings to complete the controlled five-condition set; until they exist, the synthetic moving-light scene stands in for stationary lighting.

| Clip | Exp 1 | Exp 2 | Exp 3 | Ground truth | Masks |
| --- | --- | --- | --- | --- | --- |
| Synthetic plane, cylinder, asymmetric object × translate, turntable, turn-and-return, tilt (plane only) | ✓ | ✓ | ✓ | exact, dense | true |
| Synthetic moving light; low-texture variants | ✓ | – | ✓ | exact, dense | true |
| Kubric MOVi-E subset, if conversion works | ✓ | – | ✓ | exact, dense | true |
| YCB-Video, up to 3 scenes | ✓ | ✓ | ✓ | exact (mesh + pose) | dataset visible masks |
| TMT `dl_bookI_s1` | ✓ | – | ✓ | corners + homography grid | cached EdgeTAM (quadrilateral as control) |
| POT-280 V06, two variants | ✓ | – | ✓ | corners + homography grid | cached EdgeTAM (quadrilateral as control) |
| TMT `dl_mugIII_s1` | ✓ | – | ✓ | 4 corners + CoTracker3 pseudo | cached EdgeTAM |
| TMT `dl_bookIII_s1` | ✓ | – | ✓ | corners | cached EdgeTAM |
| DAVIS `car-roundabout`, `car-shadow`, `bmx-trees` | ✓ | novel-view panels only | ✓ | TAP-Vid | DAVIS ground truth and cached EdgeTAM |
| DAVIS `dance-twirl`, `lab-coat` | ✓ | – | ✓ (expected non-rigid failure) | TAP-Vid | DAVIS ground truth |

**Experiments 4–9** use the following. The team decided on 2026-11-29 to rely on synthetic scenes and public clips (experiment plan decision-log row 10). The "Rec." rows are not planned and are kept only in case that changes; the synthetic stand-ins cover their conditions.

| Clip | Exp 4 | Exp 5 | Exp 6 | Exp 7 | Exp 8 | Exp 9 | Ground truth | Masks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Synthetic cylinder, asymmetric × turntable, turn-and-return | ✓ | ✓ | ✓ | – | ✓ | ✓ | exact, dense | true |
| Synthetic 300-frame turn-away-and-return (0→150°→0°), asymmetric object | – | ✓ | ✓ | – | ✓ | – | exact, dense | true |
| Synthetic 300-frame occluder sweep, asymmetric object | – | ✓ | – | – | ✓ | – | exact, dense, with occluder | true visible mask and unoccluded silhouette |
| Synthetic plane translate (flat surface: ICP sliding) | ✓ | – | – | – | – | – | exact, dense | true |
| Synthetic asymmetric × camera rotation about its center (degenerate) | – | – | ✓ | – | – | ✓ | exact, dense | true |
| Synthetic bending sheet; folding sheet | – | – | – | ✓ | – | – | exact, dense | true |
| Kubric MOVi-E subset, if converted | ✓ | – | – | – | – | ✓ | exact, dense | true |
| YCB-Video selections | ✓ | ✓ | ✓ | – | – | ✓ | exact (mesh + pose) | dataset visible masks |
| TMT `dl_mugIII_s1` (symmetry: PnP vs geometric ICP) | ✓ | – | – | – | – | – | 4 corners + CoTracker3 pseudo | cached EdgeTAM |
| TMT `dl_bookIII_s1` (insertion/occlusion) | – | ✓ | – | – | ✓ | – | corners | cached EdgeTAM |
| DAVIS `car-roundabout` | ✓ | – | ✓ | – | ✓ | ✓ | TAP-Vid | DAVIS ground truth and cached EdgeTAM |
| DAVIS `car-shadow` (lighting; layer-1 regression) | ✓ | – | – | – | ✓ | – | TAP-Vid | DAVIS ground truth and cached EdgeTAM |
| DAVIS `bmx-trees` (occlusion) | – | – | – | – | ✓ | – | TAP-Vid | DAVIS ground truth |
| DAVIS `dance-twirl`, `lab-coat`: garment regions | – | – | – | ✓ | – | – | TAP-Vid, filtered to the garment | cached SAM 3 + EdgeTAM garment masks (prompt chosen by inspection, for example `"a lab coat"`) |
| Rec. `rigid_turn_return`, `rigid_occlude_return` | – | ✓ | ✓ | – | ✓ | – | landmarks (optional manual or CoTracker3) | cached EdgeTAM |
| Rec. `stationary_lighting` | ✓ | – | – | – | – | – | as above | cached EdgeTAM |
| Rec. `cloth_gentle_bend` | – | – | – | ✓ | – | – | as above | cached EdgeTAM |

Experiment 8 runs every mode under live segmentation as well as with cached masks; see the experiment plan.

**Development set:** tune thresholds only on the seed-0 synthetic scenes, DAVIS `car-shadow`, and TMT `dl_bookI_s1`, then freeze them. Synthetic evaluation scenes use different seeds and materials. Report everything in the table above, with development clips marked.

Store every landmark set under `geometry/annotations/` in the format described in the experiment plan's "Ground-truth sources".

Use separate clips for tuning and final comparisons. Log source, exact file/sequence identity, target instance, frame range, replay timing, resolution, mask source, and calibration. Preserve actual frame order; looping a short video does not make it a valid long-term tracking test. Keep original annotations separate from model-generated masks or manually corrected regions.
