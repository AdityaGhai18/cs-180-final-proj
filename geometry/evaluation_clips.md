# Evaluation clips

This guide lists the video clips the experiments run on, why each one was picked, and which clips are used for tuning versus final scoring. The [research report](../RESEARCH_REPORT.md) says what each experiment measured and found. The [README](README.md) has the download commands, sizes and licences.

We want to know whether a texture stays stuck to an object as the object moves, turns, gets hidden and comes back, changes lighting, or bends. No single dataset covers all of that, so we combine three kinds of clips:

- **Synthetic scenes** that we render ourselves. They are the only clips where we know the exact answer for every pixel, so they carry most of the scoring.
- **Labelled public datasets** (YCB-Video, Kubric) that come with true object poses or depth. They are more realistic than our renders but still have exact answers.
- **Public clips with sparse labels** (TMT, POT-280, DAVIS). They show real-world conditions such as clutter, blur and natural lighting, but we can only score them at a handful of tracked points.

## How a clip gets scored

Every clip needs two things besides the video.

A **mask** tells the method which pixels belong to the object. Synthetic and labelled datasets supply true masks. For real clips we also cache masks from layer 1's segmentation pipeline: SAM 3 finds the object in the first frame from a short text prompt such as `"a book"`, then EdgeTAM follows it through the rest of the clip. Headline results on real clips use these cached EdgeTAM masks, because that is what the live system would see. Where a clip's corner labels could be filled in to make a mask, that filled shape is reported only as a "control": it covers whatever is in front of the object, so it is not a fair visible-object mask.

**Ground truth** is what we compare against. It comes in different strengths, and every result says which one it used:

- **Exact, dense:** the true texture coordinate at every visible pixel (synthetic scenes, Kubric, and YCB-Video, where we render the dataset's mesh at its true pose).
- **Corners and homography grid:** for flat objects (books, posters), the four labelled corners plus a 4×4 grid of interior points mapped through the corners.
- **Human point tracks:** TAP-Vid-DAVIS gives about 22 hand-labelled point tracks per DAVIS video. We keep only the ones that start on our target.
- **Pseudo-labels:** points tracked by CoTracker3 and then checked for consistency. We use these only where nothing better exists (the TMT mug), and label them as pseudo-labels.

All landmark files live under `geometry/annotations/`.

## The datasets

### Synthetic scenes

We render simple shapes (a plane, a cylinder and an asymmetric object) moving along fixed paths: sliding sideways, spinning on a turntable, turning away and back, tilting, and longer 300-frame clips where the object turns 150° away or passes behind an occluder. Other variants change the lighting, remove most of the texture, rotate the camera around the object, or bend and fold a sheet. Each scene is rendered twice with different random seeds and materials. Seed 0 is for tuning and seed 1 is for scoring.

### TMT (Tracking Manipulation Tasks)

The [TMT dataset](https://sites.ualberta.ca/~vis/trackDB/) films objects being moved in deliberate, slow ways. We use three of its clips, all under diffuse light:

| Clip | What happens | Why we use it |
| --- | --- | --- |
| `dl_bookI_s1` | A book tilts | A clean test for flat objects. Also a tuning clip |
| `dl_mugIII_s1` | A mug rotates | A curved, symmetric object. Its symmetry means shape alone can't tell how far it has turned, which makes it the clearest test of PnP (which uses texture) against ICP (which uses only shape) |
| `dl_bookIII_s1` | A book is pushed in front of another | Occlusion |

TMT's corner labels came from a tracker that was started by hand, so they are good but not perfect. On the mug, one corner slides off the mug between roughly frames 340 and 900, so we treat its corners as loose and add CoTracker3 pseudo-labels. TMT's "normal light" links currently redirect to the diffuse-light files, so they are not a separate lighting condition.

### POT-280

[POT-280](https://liangp.github.io/data/pot280/) has longer clips of flat objects with corner labels on every second frame. We use the Poster-1 object (`V06`) in two variants: `V06_2`, where the poster rotates until it is upside down, and `V06_5`, where a sheet of paper is held over it. The dataset doesn't document what each variant or label flag means. We worked it out by drawing the labels over the video, and the README records what we found.

### DAVIS 2017

[DAVIS](https://davischallenge.org/davis2017/code.html) is the dataset layer 1 already uses, so these clips connect our results to the existing pipeline. The clips are short (40–90 frames, about 1.5–3 seconds at 30 fps), so they test realistic scenes rather than long-term drift.

| Clip | Frames | Target (instance id) | SAM 3 prompt | What it tests |
| --- | ---: | --- | --- | --- |
| `car-roundabout` | 75 | the car (1) | `a car` | A rigid object changing viewpoint, with camera motion and clutter |
| `car-shadow` | 40 | the car (1) | `a white car` | Lighting changes. Also layer 1's regression clip and a tuning clip |
| `bmx-trees` | 80 | the bicycle (1) and the rider (2), scored separately | `a bicycle`; `a cyclist` | Hard occlusion by branches, plus blur and an articulated body |
| `dance-twirl` | 90 | the dancer (1) | `a person` | A non-rigid body; expected to fail for rigid methods |
| `lab-coat` | 47 | the rightmost person (3) | `a person in a lab coat` | A non-rigid body and a garment region for Experiment 7 |

Instance ids were checked by eye. In `lab-coat`, three people wear lab coats; we track the rightmost one, who is never covered by the others and has the most TAP-Vid tracks. A person's mask is not a garment mask, so Experiment 7 caches separate garment masks.

### YCB-Video

[YCB-Video](https://rse-lab.cs.washington.edu/projects/posecnn) (in [BOP format](https://bop.felk.cvut.cz/datasets)) is real RGB-D footage of household objects, with the true pose of every object in every frame and a mesh for each object. That gives us exact, dense ground truth on real video. The full dataset is about 265 GB, so we fetched three object windows of about 300 frames each, chosen so the object turns at least 30°: a sugar box (textured), a bowl (symmetric with little texture) and a soup can (a textured label on a symmetric shape). The README explains how the windows were chosen.

### Kubric MOVi-E

[Kubric](https://github.com/google-research/kubric) renders realistic scanned objects tumbling through a scene, with known cameras, poses and depth. It sits between our simple renders and real footage. We converted 10 validation scenes, each with one large moving object.

## Clips we planned but did not record

The original plan included four home recordings: a stationary object under a moving lamp, a gently bent cloth, an object turned away and back on a marked turntable, and an object passed behind a card. On 2026-11-29 the team decided to rely on synthetic scenes and public clips instead (decision-log row 10 in the experiment plan). The synthetic moving-light, bending-sheet, turn-and-return and occluder scenes stand in for them. Their rows are kept in the tables below in case we record them later.

Two other datasets looked useful but had broken links when checked: DeSurT (gently deforming surfaces, [index](https://haibinling.github.io/VTB/index.html)) and the UCSB lighting benchmark (listed on the [MTF index](https://sites.ualberta.ca/~vis/mtf/)).

## First evaluation batch

The tables below are the exact clip lists each experiment runs. The code's clip matrix (`wrap3d/runner/matrix.py`) is checked against them by `tests/test_matrix.py` and `tests/test_matrix_ext.py`, so edit a table and the matrix together.

**Experiments 1–3:**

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

**Experiments 4–9** use the following. "Rec." rows are the unrecorded clips described above and are skipped.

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

Experiment 8 runs its segmentation live instead of reading cached masks.

## Tuning clips versus scoring clips

Thresholds are tuned only on the development clips and then frozen before anything is scored. The development clips are the seed-0 synthetic scenes, DAVIS `car-shadow` and TMT `dl_bookI_s1`. The seed-1 synthetic scenes use different materials, so a method can't simply memorize what it was tuned on. Results tables still list the development clips, marked as such.

Every run records where its clip came from, the target instance, frame range, resolution, mask source and camera intrinsics. Clips play in their original frame order. Looping a short clip would not make it a fair long-term test.
