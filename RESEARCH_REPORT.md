# Real-time, text-prompted texture wrapping: research report

CS 180 final project. This report covers every experiment we ran, in the order we ran them, and
what each one taught us. The live demo that came out of it is described stage by stage in
[realtime_tracking/live/README.md](realtime_tracking/live/README.md). Every experiment can be rerun
with `python reproduce.py <name>` (see [Reproducing the experiments](#reproducing-the-experiments)).

## The problem

A user types the name of an object ("mug", "hat") and points a laptop webcam at it. The program should
find that object and paint a texture onto it so that it looks printed on: the pattern should stay
attached to the same spot on the object as it moves, turns and bends, cover the whole visible surface,
and run live on an Apple-silicon Mac.

That breaks into three sub-problems, and the experiments follow them:

1. **Find and follow the object** from a text prompt, fast enough for live video (Exp 0, the tracking
   experiment, Exp 8).
2. **Keep the texture attached** while the object moves: 2D image tracking or 3D pose tracking, and
   what shape to put the texture on (Exps 1-4, 6, 9).
3. **Texture surface that wasn't visible at the start**, as the object turns (Exps 5, 10, 11, 12 and the
   live demo's fast grow).

## How we measured

Most experiments (Exps 1-6 and 8-12) share one evaluation harness, the `wrap3d` package in
`geometry/`. Every method is run on the same clips with the same masks, texture placement and shading,
and scored with the same metrics.

**Clips** (details in [geometry/evaluation_clips.md](geometry/evaluation_clips.md)). Each dataset is
split into tuning clips, used to pick any thresholds, and scoring clips, used for the numbers below.

| Dataset | What it is | Why |
|---|---|---|
| Synthetic | Our own renders: plane, cylinder and an asymmetric blob sliding, spinning, turning away and back, passing behind an occluder | Exact ground truth for everything; controlled motion |
| YCB-Video | Real footage of household objects with true poses and meshes | Exact dense ground truth on real video |
| Kubric MOVi-E | Rendered scanned objects tumbling | Between synthetic and real |
| TMT, POT-280 | Real clips of books, a mug and a poster with hand-tracked corners | Flat and curved real objects, occlusion |
| DAVIS 2017 | Short real clips (car, cyclist, dancer, person in a lab coat), with TAP-Vid point tracks | Connects to the tracking layer; realistic scenes |

**Metrics.**

- **Slip** (attachment): a landmark on the object should keep the same texture coordinate as on frame 0.
  Slip is how far it moved, in texture tiles (1.0 = one repeat of the pattern). Median and 95th
  percentile.
- **Coverage**: the share of the object's mask that gets a valid texture. Frames where the method says
  it is lost count as zero, so a method can't score well on slip by drawing nothing.
- **Pose error**: rotation error in degrees and translation error as a fraction of object size, where
  the true pose is known.
- **Lost frames**: frames where the method declares it can't place the texture.
- **Timing**: clips are replayed against a 30 fps clock. A method that is busy skips frames, as with a
  live camera, so we report the frame rate it actually shows and the latency from a frame arriving to
  its result (median and 95th percentile). Timing runs were done on an idle machine.

The live-demo work at the end uses lighter measures on recordings from the webcam (flicker, stretch,
drift while held still), defined where they are used.

Unless noted, the experiments ran on Apple M-series laptops (M3 Pro 18 GB, M4 Pro 24 GB) with PyTorch
on MPS. Exp 11 ran on a Linux machine with an RTX 2080 Ti, so its timings are not comparable.

---

## Exp 0: still-image baseline

**Question.** Can a text prompt plus a segmentation model put a texture on the right object at all?

**What we did.** `src/image_pipeline.py` takes one photo, a texture and a prompt. SAM 3 turns the prompt
into the object's mask, Depth Anything V2 Small estimates relative depth, and the texture is tiled
flat inside the mask and multiplied by the photo's brightness so it picks up the object's shading. We
ran it on three generated test photos (a tabby cat, a running shoe, a monstera plant); `explorer/` is a
small page for browsing the results.

**What we found.** SAM 3 picked the right object from short prompts in all three photos, and shading the
texture by the image's brightness already makes it look lit. But a flat tile ignores the object's shape:
the pattern runs straight across curved surfaces as if projected. Depth was computed but not yet used.
This set the two next questions: use geometry to bend the texture, and move from one image to video.

## Tracking experiment: text-prompted segmentation at video rate

**Question.** SAM 3 is accurate but takes seconds per frame on a laptop. Can we follow a text-prompted
object in live video fast enough to texture it?

**What we did** (`realtime_tracking/tracking/`). Four modes, replayed at 30 fps where a slow method
skips frames:

| Mode | How |
|---|---|
| A | SAM 3 on every frame |
| B | SAM 3 once on the first frame, then the EdgeTAM video tracker follows the mask |
| C | B, plus SAM 3 re-checking in the background every 2 s |
| D | SAM 3 once, then DINOv2 feature matching (baseline) |

Mask accuracy is J&F (region overlap plus boundary accuracy) against DAVIS ground truth. A second
benchmark ran 6 DAVIS videos with 4 prompts each and varied EdgeTAM's input size and whether it runs
on a crop around the last mask.

**Results.** On `car-shadow`:

| Mode | J&F | fps | Latency (median) |
|---|---:|---:|---:|
| A: SAM 3 every frame | 0.96 | 0.4 | 2.4 s |
| B: SAM 3 once + EdgeTAM | 0.99 | 5.0 | 169 ms |
| C: B + background re-check | 0.99 | 6.2 | 152 ms |
| D: SAM 3 once + DINO matching | 0.93 | 4.3 | 186 ms |

Benchmark over 21 video-prompt pairs where SAM 3 started on the right object:

| EdgeTAM setting | J&F | fps |
|---|---:|---:|
| 1024 px, whole frame | 0.893 | 7.9 |
| 1024 px, crop | 0.922 | 7.7 |
| 768 px, whole frame | 0.909 | 12.3 |
| 512 px, whole frame | 0.842 | 18.6 |
| 512 px, crop | 0.892 | 18.0 |
| A: SAM 3 every frame | 0.864 | 0.4 |

**What we concluded.** Find the object once with SAM 3 and track it with EdgeTAM. Accuracy is not the
problem; speed is. A smaller input makes EdgeTAM fast, and cropping around the last mask wins back most
of the accuracy lost at 512 px, especially for small objects. Going below 512 px doesn't help: about
56 ms of each EdgeTAM step is fixed cost. The live demo uses EdgeTAM at 512 px on a crop. A distilled
SAM 3 (EfficientSAM3) was also tried for the one-off Find: about 1 s instead of 2.5-5 s, and it found the
right object on 20 of 24 benchmark prompts (SAM 3: 17 of 24).

## Exp 1: how far can 2D tracking get?

**Question.** Can image-space tracking keep a texture attached without any 3D model?

**What we did.** Same masks, texture placement and shading for: a bounding box, a RANSAC homography
from tracked points, a 2D triangle mesh moved by tracked points, and dense optical flow (DIS and
Farneback). 168 quality runs across all datasets, plus timing replays.

**Results** (median slip in tiles / mean coverage):

| Dataset | Homography | 2D mesh | DIS flow | Farneback |
|---|---|---|---|---|
| Synthetic | 0.017 / 0.99 | 0.008 / 0.80 | 0.010 / 0.53 | 0.005 / 0.52 |
| YCB-Video | 0.095 / 0.92 | 0.070 / 0.67 | 0.037 / 0.10 | 0.031 / 0.08 |
| Kubric | 0.087 / 0.70 | 0.037 / 0.13 | 0.040 / 0.34 | 0.043 / 0.22 |
| TMT | 0.066 / 0.85 | 0.024 / 0.33 | 0.009 / 0.02 | 0.008 / 0.03 |
| POT-280 | 0.049 / 0.78 | 0.021 / 0.24 | 0.007 / 0.04 | 0.006 / 0.04 |
| DAVIS | 0.069 / 0.22 | 0.022 / 0.04 | 0.019 / 0.09 | 0.013 / 0.07 |

**What we concluded.** The box keeps full coverage but slides badly as soon as the object rotates.
Homography is the best broad compromise: fast (234 fps on a synthetic clip, wrapping only, against 73
for the 2D mesh and 24-32 for dense flow) and 70-99% coverage on five datasets, though it loses most of
DAVIS. Dense flow attaches best where it still has coverage, but it keeps a valid texture on too little
of the object, so it can't be the only mechanism. A 2D method also can't know that a surface curves away. Next: add geometry.

## Exp 2: does better geometry give better wrapping?

**Question.** How much does the shape we put the texture on matter, with tracking taken out of the
picture?

**What we did.** Built a plane, cylinder or ellipsoid fit, or a mesh from predicted depth (Depth Pro,
Depth Anything V2 metric), from frame 0, and rendered each at the clip's true poses. Compared two ways
of mapping texture onto the shape: **projection** (texture coordinates fixed by how frame 0 saw the
surface) and **triplanar** (texture looked up from the 3D position, so surface first seen later still
gets texture). Scored by the error of the textured image against the true textured object. 628 scored
configurations on 13 clips.

**Results** (median image error, lower is better; scale aligned on frame 0):

| Shape | Projection error | Projection coverage | Triplanar error | Triplanar coverage |
|---|---:|---:|---:|---:|
| Plane fit | 0.048 | 0.91 | 0.039 | 0.98 |
| Cylinder fit | 0.041 | 0.87 | 0.039 | 0.94 |
| Ellipsoid fit | 0.040 | 0.91 | 0.044 | 0.94 |
| Depth Pro mesh | 0.041 | 0.92 | 0.043 | 0.93 |
| Depth Anything V2 metric mesh | 0.045 | 0.89 | 0.047 | 0.91 |

Without scale alignment, every predicted shape's error roughly doubles: getting the object's size and
distance right matters more than the shape family.

**What we concluded.** Depth Pro gave the lowest projection error of the non-oracle shapes on all 13
clips; simple plane and cylinder fits are close and cheap. Triplanar mapping covers more of the object
and is the choice when the texture must reach surface first seen after frame 0. Rendering took about
63-67 ms per frame on the CPU, which later moved to the GPU.

## Exp 3: build the shape once, track its pose with PnP

**Question.** A rigid object's shape doesn't change. If we build it once from frame-0 depth and track
its 3D pose, does the texture stay attached at a per-frame cost close to the 2D methods?

**What we did.** Mesh from frame-0 depth; feature points tracked with Lucas-Kanade optical flow; the
object's pose solved each frame from those 2D points and their 3D positions on the mesh (PnP with
RANSAC); the mesh rendered at that pose and textured. Varied the depth model (Depth Pro, Depth
Anything V2 metric, true depth as a control) and the camera focal length (dataset, estimated, guessed).
Also tried a photometric refinement step after PnP.

**Results** (Depth Pro, dataset focal length; median slip / coverage / runs with lost frames):

| Dataset | PnP |
|---|---|
| Synthetic (14 clips) | 0.010 / 0.95 / 0 |
| YCB-Video (3) | 0.068 / 0.79 / 0 |
| Kubric (10) | 0.047 / 0.37 / 8 |
| DAVIS (5, estimated focal) | 0.050 / 0.16 / 3 |

With true depth, synthetic slip halves (0.0048), so depth quality is the largest controllable factor.
Speed: 40 fps on synthetic and 54 fps on YCB-Video at 640×480 (wrapping only, cached masks), with
95th-percentile latency under one 33 ms frame; on 1280×720 clips the 95th percentile rose to 79-95 ms.

**What we concluded.** PnP slips less than homography on every dataset, at a modest cost. Dense flow still
slips less where it has coverage. The blockers are reliability: PnP is confidently wrong on low-texture
objects, and once its tracks die it never recovers (73 of 75 runs with a lost frame stayed lost). It
also only knows the surface seen in frame 0. Photometric refinement gave no consistent gain, failed
under moving light and cost a third of the frame rate, so it was dropped. PnP became the pose method
carried forward.

## Exp 4: fresh depth every frame, and ICP

**Question.** Would re-estimating depth every frame and aligning it with ICP (instead of a fixed shape
and PnP) keep the surface better aligned?

**What we did.** Per-frame Depth Anything V2 depth, aligned to the model with point-to-point,
point-to-plane or colored ICP, with and without rebuilding the geometry each frame and with and without a
Kalman filter on scale. Reused Exp 3's PnP runs as the baseline on matching inputs. 319 runs.

**Results.** Colored ICP was the best ICP variant: median 95th-percentile rotation error 29.9° and a
median 75% of frames lost across 23 clips. PnP on the same clips: 19.1° and no lost frames. On the
turntable cylinder, ICP slides around the symmetric surface (it only sees shape) and lost half the clip
or more; PnP lost none. Rebuilding the geometry every frame didn't clearly help: with projection
mapping it lowered coverage (-0.05), with triplanar it raised coverage (+0.03) but worsened slip
(+0.07 tiles). The scale filter's effect was mixed.

**What we concluded.** Keep PnP on a fixed shape. Fresh per-frame depth is too noisy and ICP too fragile
to be the main tracker.

## Exp 5: surface memory, growing the model as new surface appears

**Question.** Every tracker so far textures only what frame 0 saw. Does keeping keyframes and adding new
surface to the model as it comes into view help enough to pay for itself?

**What we did.** PnP tracking plus background jobs that take a new keyframe, run depth on it, align it to
the model and add its uncovered surface. Compared update schedules (every 5, 10 or 20 frames, or
triggered when reprojection error rises or coverage falls) at matched compute budgets.

**Results** (medians over 10 scoring clips):

| Method | Slip | Coverage | Updates per clip | fps |
|---|---:|---:|---:|---:|
| No memory | 0.035 | 76.0% | 0 | 30.0 |
| Keyframes every 10 frames | 0.035 | 76.7% | 25.5 | 28.2 |
| Keyframes, triggered | 0.035 | 76.7% | 11.5 | 28.8 |

On the long turn-away clip it mattered: coverage went from 19% to 41% and lost frames from 66% to none
with the triggered schedule (51% with updates every 5 frames).

**What we concluded.** Little change on typical clips, a large one when the object turns far away. Keep it
for turn-away and recovery. This is the ancestor of the live demo's growth.

## Exp 6: bundle adjustment

**Question.** Does jointly refining recent keyframe poses (and optionally the 3D points) reduce drift
enough to justify the cost?

**What we did.** Compared no refinement, pose-only refinement over a window of keyframes (a control), and
joint refinement of poses and points, with windows of 3-5 keyframes and time caps of 20-200 ms. 612 runs.

**Results.** Joint refinement at a 50 ms cap cut rotation error on all four turntable clips (for example
6.7° → 2.0° and 21.2° → 5.2°). On long turn-aways it swung both ways depending on the seed and the cap
(61° → 65-132° on one seed, 78° → 12-128° on the other). It made YCB-Video slightly worse, and it was the only condition
that made the texture visibly jump when an update landed (50 of 612 runs). It added about 47 ms of
95th-percentile latency (about 7 fewer fps). A side check: it fixes an imperfect Depth Pro shape
(12.5° → 1.4°) but pulls an already-correct shape away (1.5° → 3.8°).

**What we concluded.** Keep joint bundle adjustment only as an option for turntable-like motion, off by
default.

## Exp 7: not run

Exp 7 (local deformation for clothing and flexible surfaces) was planned but never run.

## Exp 8: rendered-model masks instead of segmenting every frame

**Question.** Segmentation is most of the per-frame time. If the 3D tracker is reliable, the outline of
the rendered model already says where the object is. Can it replace EdgeTAM on most frames?

**What we did.** Six modes on every clip, all with Exp 3's PnP tracker: EdgeTAM every frame; only the
model's outline after a SAM 3 start; the outline plus EdgeTAM every 5, 10 or 30 frames; and the outline
plus EdgeTAM when tracking looks wrong. Segmentation ran live, so it counted in the timing.

**Results.** Dropping per-frame segmentation was 2.1-2.6× faster (8.0 fps → 16.5-20.4 fps, 95th-
percentile latency down 40-50%), and textured about the same area while the object stayed in view and
uncovered. But the outline misses anything passing in front of the object, can keep drawing a badly
wrong pose without noticing, and recovers poorly; occasional EdgeTAM calls barely helped.

**What we concluded.** Keep segmenting every frame. The bigger finding: every mode, including per-frame
segmentation, textures only the surface seen in frame 0. That limits the wrap more than the choice of
mask, and pointed the remaining work at new surface.

## Exp 9: feed-forward 3D models as the pose source

**Question.** Recent models (CUT3R, streaming; VGGT, offline) predict camera poses directly from video.
Can one replace PnP?

**What we did.** Ran both on the Mac's GPU on every clip, with the full frame, the background grayed out,
or the background blurred, and used their camera motion as the object's pose.

**Results.** Both ran, but not live: CUT3R took a median 401 ms per frame and VGGT 2.6 s, against a
33 ms budget (PnP's whole loop is 22-25 ms). Graying out the background helped for moving objects
(rotation error 27° → 15° for CUT3R, 26° → 6.0° for VGGT). At best, VGGT matched PnP on synthetic pose
(6.0° vs 6.9°) but was worse on the scoring split and slipped more (0.100 vs 0.034 tiles). Neither
model knows when it is wrong; errors of 110° were reported without any warning.

**What we concluded.** Keep PnP; feed-forward models are too slow for the live loop on this hardware.

## Exp 10: complete the shape up front

**Question.** Image-to-3D models (SAM 3D Objects) predict a closed mesh, back included, from one photo and
a mask. If we build that once at startup and texture all of it, every point has a texture coordinate
before it is seen. Is the guessed back good enough?

**What we did.** Built the SAM 3D mesh from frame 0, registered it to the Depth Pro surface with fit
checks (frozen on a tuning clip), tracked it with PnP, and tried nudging its shape from later depth.

**Results.** SAM 3D ran on the 24 GB Mac as a startup step: 251-353 s per object. Under the frozen fit
checks, the predicted mesh was accepted on all 4 synthetic clips and rejected on all 5 real ones, so the
headline has no real-video result. With the checks off (exploratory), on the YCB-Video sugar box it
placed texture on newly seen surface about 4× more accurately than the frame-0 shape (0.057 vs 0.249
tiles), on about half as much of that surface. The shape nudge never fired.

**What we concluded.** Not adopted. It remains the most promising idea for new surface, on thin evidence,
and a 5-minute startup is far from a live demo.

## Exp 11: a growing surfel model

**Question.** Can a persistent model that grows as new surface comes into view keep full coverage without
losing the low slip of a fixed shape?

**What we did.** Pose from dense optical flow plus ICP of each frame's depth against the stored model;
uncovered pixels textured from fresh depth and added to the model once seen in two frames. Compared
growing, frame-0 only, and no model, against PnP and Exp 5 memory.

**Results.** Growing textured 100% of the mask on every unoccluded clip (PnP and memory: 20-84%) and was
never lost. But its pose was worse (median rotation error 6-19° against 2-10° for PnP), and a piece
added while the pose was off keeps that error forever, so slip against frame 0 grew on 6 of 7 clips.
With no loss detection, the pose diverged under occlusion (32-91°).

**What we concluded.** Coverage from growing is real, but the pose should come from PnP, and growth should
pause while the pose is uncertain. The live demo's fast grow does both.

## Exp 12: keyframe memory with depth fitted to the model

**Question.** Exp 5's surface extension aligned each new depth map with full ICP, which often failed and
left cracks. Does fitting only depth scale and shift at the known PnP pose work better?

**What we did.** Same as Exp 5, but each new depth map is fitted to the model's depth by scale and shift
at the PnP pose (ICP only allowed as a small correction), and new pixels are meshed at full resolution
overlapping the old mesh to close seams.

**Results.** On DAVIS `car-roundabout`: slip 0.067 with 96% coverage, against Exp 5 memory's 0.066 with
74%. Run through the live demo's wrapper, last-frame coverage on `car-roundabout` was 99% (Exp 5: 37%)
with Depth Pro depth at Find, but 49% with the faster Depth Anything V2 Small.

**What we concluded.** Same attachment, much more coverage. This was the live 3D option before fast grow.

---

## The live demo: fast grow

The live demo (full pipeline in [realtime_tracking/live/README.md](realtime_tracking/live/README.md))
combines the results above: SAM 3 once, EdgeTAM at 512 px on a crop (tracking experiment), a mesh from
depth at Find, LK + PnP for pose (Exps 3-4), and growth of the model as new surface appears (Exps 5, 11,
12). The work below was measured with `bench_grow.py`, which replays a clip or a webcam recording through
the 3D part offline.

**Growth that never waits.** Exp 12 grew the shell every 5 frames behind an ICP fitness check; on turning
objects that check rejected almost every update and coverage fell to about 50%. Fast grow asks for depth
only when part of the mask is bare, fits the new depth to the model by scale (and shift) where they
overlap at the PnP pose, blends away the leftover step at the seam, and meshes only the new pixels.
Share of the mask textured (mean / last 10 frames):

| Clip | Exp 12 | Fast grow |
|---|---|---|
| car-roundabout | 0.87 / 0.57 | 1.00 / 1.00 |
| car-shadow | 0.70 / 0.55 | 1.00 / 1.00 |
| synthetic turntable | 0.72 / 0.42 | 1.00 / 1.00 |

**Texture laid out along the surface.** Triplanar mapping looks projected rather than printed: squares
keep the same size right up to the outline. Each piece of surface is now flattened with a least-squares
conformal map (squares stay square on the surface), and new pieces are rotated and shifted onto the old
coordinates where they overlap.

**The camera's focal length decides the shape.** Depth Pro's own focal-length guess was about 2× too
long on synthetic clips and narrow on webcam footage. A wrong focal length stretches the object
front-to-back, which makes every turn look smaller to the tracker, so new pieces attach at the wrong
angle. Using a fixed 60° field of view (adjustable on the page) fixed it: on a synthetic 60° turn the
tracked turn went from 25.9° to 60.4° and mean rotation error from 18.6° to 1.5°.

**Following the image's motion where the 3D model is wrong.** On a hand-held cap, depth gets the thin bill
and the outline wrong, so the pattern shattered there. Layered Neural Atlases (Kasten et al. 2021) fix
this offline by fitting, per video, a map from every pixel to a flat canvas that the video's motion keeps
consistent. A live stand-in: carry last frame's texture coordinates forward with dense optical flow,
keep them smooth, and pull them toward the 3D model where the model is trustworthy (facing the camera,
smooth, away from the outline). On the cap recording, motion-compensated flicker fell from 39 to 28 grey
levels, and the pattern followed the bill. The pull strength mattered: at 15% per frame the texture
lagged the model and slid into place for about a second after the object stopped (0.19 tile of drift
over 16 still frames); at 70% drift is 0.03, the same as the model alone.

**No dropouts when the pose is lost.** On a black, folding cap PnP found too few points and lost the pose
on 38 of 118 frames, blanking the texture. While lost, the texture is now carried by optical flow alone;
after 0.3 s the model is rebuilt from the current frame and lined up with the carried coordinates by a
rotation, uniform scale and shift. Blank frames went from 25 of 118 to 0.

**Small objects: depth on a zoomed-in crop.** A mug about 70 px across was too small for the depth model:
on the whole frame it came out as a tilted board, once placed 2× too far. Depth now runs on a square crop
2.5× the object's size, resized to 512 px, with the focal length scaled to match. Distance became
consistent (0.51-0.62 m instead of 0.51-1.18 m) and the false tilt dropped 2-5×.

**Fewer, larger growth pieces.** Growth fired whenever 2% of the mask was bare; on a hand-held mug that
meant a depth request every other frame and 40 stitched pieces in 12 s, each leaving a seam in the
pattern. New surface only appears by turning, so a request now also needs 6° of turn since the last one
(unless 15% of the mask is bare): 12 pieces, the same coverage, slightly less flicker and stretch.

**Things that did not help.**

- *A bigger depth model* (DepthPro2-B instead of -S): on the mug and cap recordings, stretch got worse
  (mug 0.37 → 0.44, cap 0.31 → 0.45) and it is slower.
- *Replacing the depth with a fitted smooth surface* (robust polynomial fits of degree 3 and 4, with or
  without 30% of the detail kept), to iron out print on the mug being read as bumps: every variant
  wrapped worse than the raw depth on the recordings.
- *Adi's Exp 12 live wrapper on the same recordings*: on the white mug it was lost on 35 frames and
  textured 21% of the object on average (fast grow: 64%); on the cap 74% (fast grow: 100%). Its demo GIFs
  (Milo can, shoe) look steady because those objects are covered in print that the tracker can lock
  onto, and a busy rainbow pattern hides small slides.

**Open problems.** Rigid objects only (PnP needs a rigid shape). Plain, shiny objects give PnP few points.
Surface first seen nearly edge-on gets poor depth, so the underside of a cap's bill stays messy. A
rebuild after a long loss still pauses the video for about 250 ms.

---

## Related work

**Text-prompted segmentation and tracking.** SAM 3 ([arXiv 2511.16719](https://arxiv.org/html/2511.16719))
sets the accuracy bar for text-to-mask but runs about 30 ms per image on a datacenter GPU and seconds on a
laptop. Promptable video trackers are much cheaper: EdgeTAM ([arXiv 2501.07256](https://arxiv.org/html/2501.07256))
runs at about 16 fps on a phone; SAM 2 ([arXiv 2408.00714](https://arxiv.org/html/2408.00714v1)) is its
heavier parent. Systems that work on a live camera all ground the prompt once (or rarely) with a heavy
model and track cheaply in between, as in Grounded-SAM
([repo](https://github.com/IDEA-Research/Grounded-Segment-Anything)); that is the design we measured and
use.

**Retexturing in video.** Classical cloth retexturing either printed coded patterns so every patch knows
its own texture coordinates (Scholz & Magnor, [EGSR 2006](https://diglib.eg.org/bitstream/handle/10.2312/EGWR.EGSR06.305-312/305-312.pdf?sequence=1)),
or registered a 2D template mesh with optical flow and a multiplicative shading term (Hilsmann & Eisert,
[2009](https://icvss.dmi.unict.it/icvss2009/Poster/Hilsmann_2009-05-08-06-46-08_ICVSSPosterHilsmann.pdf)),
the direct ancestor of our 2D mesh (Exp 1) and of shading the texture by the image's brightness. Shipped
AR (face and body meshes, CAD model targets) avoids the new-surface problem by tracking a template whose
texture coordinates were authored in advance.

**Video atlases and editing.** Layered Neural Atlases (Kasten et al. 2021,
[project page](https://layered-neural-atlases.github.io/)) and CoDeF ([arXiv 2308.07926](https://arxiv.org/abs/2308.07926))
map a whole video onto a flat canvas so an edit stays consistent, but fit per video for minutes to hours;
our flow atlas is a live, approximate stand-in. Text2LIVE (Bar-Tal et al. 2022) edits video from text
through such atlases. Diffusion video editors hallucinate newly revealed surface but are offline or need
datacenter GPUs; streaming variants such as StreamDiffusion ([arXiv 2312.12491](https://arxiv.org/html/2312.12491v2))
flicker.

**Geometry and pose.** Monocular depth (Depth Pro, Depth Anything V2) gives a 2.5D surface of the visible
side only. Feed-forward reconstruction (CUT3R, VGGT) predicts poses from video but, as Exp 9 found, not at
live rates on a laptop. Image-to-3D models (SAM 3D Objects, [arXiv 2511.16624](https://arxiv.org/html/2511.16624);
SF3D; SPAR3D, [arXiv 2501.04689](https://arxiv.org/html/2501.04689v1)) can give the shape a back before it
is seen; the literature's main recommendation, and the idea behind Exp 10, is to generate that once at
startup and track it, since real-time systems inherit unseen surface from a prior rather than discover
it.

---

## Reproducing the experiments

```bash
python reproduce.py                 # list everything
python reproduce.py setup --run     # datasets and cached masks/landmarks (large downloads)
python reproduce.py exp3            # print Exp 3's steps
python reproduce.py exp3 --run      # run them
```

| Name | Experiment | Code |
|---|---|---|
| `exp0` | Still-image baseline | `src/image_pipeline.py`, `explorer/` |
| `tracking` | Text-prompted tracking, modes A-D and the crop/size benchmark | `realtime_tracking/tracking/` |
| `exp1`-`exp12` | Wrapping experiments | `geometry/scripts/run_expN.py`, `geometry/wrap3d/` |
| `demo` | Live demo tests and offline replays | `realtime_tracking/live/` |

Setup for the main environment, the datasets and the separate model environments (Kubric, CUT3R, VGGT,
SAM 3D) is in [geometry/README.md](geometry/README.md) and
[geometry/scripts/envs/README.md](geometry/scripts/envs/README.md). Datasets, caches, model weights and
run outputs are not committed. Runs write to `geometry/runs/<experiment>/`; per-run tables come from
`python geometry/scripts/report.py --exp expN`. Timing results depend on the machine and on it being idle.
