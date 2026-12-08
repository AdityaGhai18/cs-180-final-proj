# Experiments for real-time texture wrapping

This document explains what each experiment is trying to learn, how it is run and how it is scored. The [clip guide](evaluation_clips.md) lists the videos. The [README](README.md) explains how to set up and run everything. The build spec in `specs/` and the task lists in `plans/` were written for the coding agents that built this; you shouldn't need them to follow the experiments.

## The problem

Our system takes a live camera stream, a text prompt that picks out an object ("a mug"), and a texture image. Layer 1 (`realtime_tracking/`) finds and follows the object's outline. This layer, the wrapping layer, has to paint the texture onto the object so it looks printed on: it should move, turn and bend with the object, and everything outside the object should stay untouched.

"Looks printed on" breaks down into three things we score separately:

- **Attachment.** A mark on the texture stays on the same physical spot of the object. If it slides around, the texture looks like a projection rather than a print. We call this sliding "slip".
- **Shape.** The pattern curves and foreshortens like a real surface would.
- **Latency.** The edit keeps up with the live video.

There are several ways to get there, and they do different jobs. Optical flow estimates how pixels move between frames. PnP estimates an object's 3D pose from matches between known 3D points and their positions in the image. ICP aligns two 3D point clouds. Bundle adjustment refines several poses and 3D points at once. Some experiments pit these against each other; others stack them.

The experiments build on each other, from cheap 2D tricks to full 3D tracking:

| # | Question | Status |
| --- | --- | --- |
| 1 | How far does 2D tracking alone get us? | Measured |
| 2 | Does better geometry give a better-looking wrap? | Measured |
| 3 | Estimate the shape once, then track its pose with PnP | Measured |
| 4 | Is fresh depth on every frame (with ICP) better than a fixed shape? | Measured |
| 5 | Does remembering past views help when surfaces leave and come back? | Measured |
| 6 | Does bundle adjustment reduce drift? | Measured |
| 7 | Can local deformation handle clothing and bending surfaces? | Not started |
| 8 | Can the tracked 3D model replace per-frame segmentation? | Measured |
| 9 | Can recent feed-forward 3D models replace our hand-built pipeline? | Not started |

Each write-up is in `results/expN.md`. Every decision there is marked "proposed — for team review" until the team agrees on it.

Throughout, simple methods winning and negative results both count as useful answers. The ideas in `PROPOSAL.md` (SLAM, depth filtering and so on) are starting points, not requirements.

## Shared infrastructure

To keep comparisons fair, every method uses the same building blocks: the same camera model, renderer, texture placement, test scenes and metrics. Otherwise a difference in, say, how the texture is placed could be mistaken for a difference in tracking.

### Camera intrinsics

Any method that turns depth into 3D points needs the camera's intrinsics `K` (focal length and image centre). Most public clips don't publish them, so every run records where its `K` came from:

1. **From the dataset**, for synthetic scenes, YCB-Video and Kubric, which know their cameras.
2. **Estimated from the first frame**, for TMT, POT-280 and DAVIS. Depth Pro predicts a focal length along with depth; we use one estimate per clip.
3. **A guess** of a 60° horizontal field of view, used only as a fallback and labelled as a guess.

The image centre is the principal point unless the camera was calibrated. As a check, Experiment 3 reruns a few clips with the focal length off by ±20% to see how much a wrong `K` hurts.

Depth and focal length have to agree. A metric depth model's output depends on the focal length it assumed (Depth Pro's depth scales linearly with it), so when a run uses a different `K` from the one the depth model used, it rescales the depth to match.

### Renderer

Most 3D methods need to draw their model of the object at a given pose and read back, for each pixel, which surface point it hits, that point's normal and its depth. All methods share one renderer: Open3D's CPU ray caster. Everything runs on an Apple-silicon Mac, including the live demo, so CUDA-only renderers are out (decision-log rows 5 and 9).

### Texture placement

Every method starts with the texture in the same place. On the first frame, a pixel `p` gets texture coordinate `uv(p) = (p − anchor) / tile_px`, where `anchor` is the centre of the object's mask and `tile_px` is a quarter of the mask's bounding-box diagonal. So the texture repeats about four times across the object. Both values are fixed for the whole clip.

Methods differ in how they carry these coordinates forward. 2D methods move them with the image. 3D methods attach them to the object's surface in one of two ways:

- **Projection mapping** projects each surface point back into the first frame and reads its coordinate there. It reproduces the first-frame placement exactly, but a surface point that wasn't visible in the first frame has no coordinate.
- **Triplanar mapping** derives coordinates from the point's 3D position on the object, so every point has one. The tile size is a quarter of the object's size.

Methods return coordinates, not pixels. One shared step does the texture lookup, shading and compositing, so every method's output is drawn the same way.

### Synthetic scenes

Our rendered scenes are the only clips where we know the true texture coordinate and pose at every pixel, so most of the precise scoring happens on them. They include:

- a plane, a cylinder and an asymmetric curved object, each with a well-textured material and a low-texture version;
- motions: sliding sideways, spinning on a turntable, turning away and back, tilting, and a camera rotating in place (a deliberately hard case for Experiment 6);
- a still scene under a moving light;
- 300-frame clips where the object turns 150° away and back, or passes behind a card;
- a sheet that bends gently and one that folds over itself (Experiment 7).

Each scene is rendered with two random seeds. Methods see only the video frames, masks and `K`, never the true depth or pose, unless a run is a labelled control that tests exactly that.

### Metric definitions

All metrics are computed on the original video frames, and none of them uses the method being scored.

**Core metrics**, used everywhere:

- **Slip (attachment).** Pick a landmark on the object. On the first frame, read the texture coordinate the method puts there. On later frames, find the landmark again and measure how far the method's coordinate has moved from that first value, in texture tiles (1.0 = one tile width). We report the median and the 95th percentile, plus the fraction of visible landmarks where the method has no coordinate at all. On scenes with dense ground truth we also report the same error in pixels.
- **Distortion (shape).** Only where true coordinates exist at every pixel. We compare how much the method's texture locally stretches and squashes against the truth.
- **Coverage.** The fraction of the object's mask where the method produces a valid coordinate. Frames where the method says it has lost track count as zero. A method that shows nothing can't drift, so coverage keeps that from looking like success.
- **Held-out reprojection error.** About 20% of tracked points are kept out of pose estimation. We then check how far off the method predicts them, in pixels. This catches methods that fit their own inputs well but get the pose wrong.
- **Pose error.** Where the true pose is known, the rotation error in degrees and the translation error as a fraction of the object's size. Both are measured relative to the first frame, so the method and the dataset don't need to agree on where the object's origin is.
- **Texture jumps.** Frames where the texture suddenly shifts by more than 0.05 tiles, per 100 frames.
- **Preservation.** The number of changed pixels outside the object. It should be zero.

**Experiment-specific metrics:**

- **Geometry stability** (Exp 4): how much a landmark's 3D position on the object wobbles over time when depth is re-estimated every frame.
- **Twist and swing** (Exp 4): for symmetric objects, rotation error split into the part about the symmetry axis, which shape alone can't pin down, and the rest.
- **Reappearance and recovery** (Exp 5): when a landmark comes back after at least 10 hidden frames, its slip over the next 5 frames, and how many frames until its slip drops below 0.1 tiles.
- **Update discontinuity** (Exps 5 and 6): texture jumps on frames where a background update landed, counted separately from other frames.
- **Compute budget** (Exps 5 and 6): total milliseconds of work, foreground and background, per 100 frames. Methods with update schedules are compared at matched budgets (within 10%).
- **Foldovers and coordinate jitter** (Exp 7): mesh triangles that flip over, and how much a per-frame predictor's coordinates shake from frame to frame.
- **Mask J&F** (Exp 8): layer 1's mask-quality score (overlap plus boundary accuracy) against DAVIS ground truth.
- **Occlusion error duration** (Exp 8): how many frames in a row more than 5% of a hidden part of the object is still drawn.
- **Memory** (Exp 9): peak memory per run.

### Ground-truth sources

To avoid hand-labelling, real clips use existing labels (decision-log row 8). From strongest to weakest:

1. **Exact.** Our synthetic scenes, YCB-Video (render its mesh at the true pose) and Kubric. Also the labelled corners of the flat TMT and POT-280 objects, plus points mapped between those corners. On the curved mug only the corners count.
2. **Human, flow-assisted.** TAP-Vid-DAVIS point tracks, keeping only those that start on our target. The annotators used optical flow as a guide, which may slightly favour flow-based methods, so we note it beside those results. A clip with fewer than 5 tracks on the target is flagged as weak.
3. **Pseudo-labels.** CoTracker3 tracks, only where nothing else exists (the TMT mug). A track is kept only if running it backwards returns to within 2 px of where it started. We measured CoTracker3's error against TAP-Vid's human tracks and print that error beside every pseudo-labelled result.

A ground-truth source may never be part of the method it scores. A mask built from the same corners we score against is therefore only a labelled control, never a headline number. Landmark files live in `geometry/annotations/` and record their source and strength.

## Experiment 1: How far can 2D tracking get us?

If we can follow image motion well enough, the texture might look attached without any 3D reconstruction. This is the baseline every 3D method has to beat.

We compare three ways of moving the texture with the image against the bounding-box compositor layer 1 already has:

1. One homography (a flat perspective warp) fitted to tracked feature points.
2. A triangle mesh whose corners follow tracked points, with the texture interpolated inside each triangle.
3. Dense optical flow (DIS or Farneback), which moves every pixel's coordinate.

Dense flow pulls coordinates backwards: for each pixel in the new frame, it looks up where that pixel came from in the previous frame. Pushing coordinates forward instead leaves holes. We always resample the original texture, never the previous output, so the image doesn't blur over time.

**Scored on:** slip, distortion, coverage and runtime, with the same placement, masks and shading for every method.

## Experiment 2: Does better geometry give a better-looking wrap?

Detailed predicted depth might curve the texture more realistically, but noisy depth might make it worse than a smooth approximation. This experiment separates shape from tracking: each candidate shape is rendered at the true pose of a later frame, so tracking errors can't creep in.

We compare a plane, a fitted cylinder or ellipsoid, a mesh from predicted depth, and the true shape. We also compare projection mapping with triplanar mapping. Predicted shapes are scaled to the true size first, so the experiment measures shape rather than the depth model's sense of absolute distance. The error is measured on the rendered replacement texture against a true target drawn the same way. On real clips without true pose, we show numbered-grid images from rotated viewpoints instead.

## Experiment 3: Estimate shape once, then track pose with PnP

A rigid object's shape doesn't change, so re-estimating it every frame wastes work and may add wobble. Here we build the shape once and only track its pose.

On the first frame we take the mask, predicted depth and `K`, build a mesh, and pick 100–300 feature points spread across the object, each with a 3D position from the depth. On every later frame we track those points in the image and solve for the object's pose with OpenCV's `solvePnPRansac`. We then render the fixed mesh at that pose and keep only the part inside the current mask. If too few points match or the fit is poor, the method declares the object lost rather than drawing a confidently wrong texture.

An optional variant refines each pose by directly comparing pixel brightness between the first frame and the current one. This is "photometric" alignment, as in LSD-SLAM and DSO. It may help on objects with few corners but expects steady lighting.

**Controls:** the same tracker with the true shape, to separate tracking errors from depth errors; and the ±20% focal-length check from "Camera intrinsics".

A limitation shows up here and carries through later experiments. PnP only knows the surface it saw in the first frame. When the object turns and new surface comes into view, that surface has no geometry and no texture coordinates. Experiment 5 tries to grow the model to cover it.

## Experiment 4: Fresh depth and ICP versus a fixed shape

Re-estimating depth on every frame could help when the object has few trackable features, and could reveal new surface. It could also make the object wobble as the depth predictions change from frame to frame.

Each frame, we predict depth, turn the object's pixels into a point cloud, and align it to the reference with ICP, starting from the previous pose. We run two separate comparisons:

- **Pose:** PnP against several kinds of ICP, all drawing the same fixed shape.
- **Shape refresh:** a fixed shape against one rebuilt from fresh depth, with the pose method held fixed.

The ICP variants include colored ICP, which uses colour as well as shape. Plain ICP can slide along flat or symmetric surfaces such as a mug's body, because shape alone doesn't fix the rotation there. The TMT mug is the clearest test of this. We also try ICP that may rescale the cloud, with and without a Kalman filter that smooths the scale over time.

## Experiment 5: Surface memory and adaptive updates

A surface that leaves view and comes back is a harder test than smooth frame-to-frame motion. When it returns, the texture should land in exactly the same place.

We compare three ways of remembering the object:

- **`prev_only`**: Experiment 3 unchanged, tracking from one frame to the next.
- **`anchor0`**: keeps the first frame's feature descriptors and uses them to find the object again after losing it.
- **`keyframes`**: keeps up to 8 snapshots of the object from different views. When new surface appears, it estimates that surface's depth, aligns it to the existing model and adds it.

New surface gets triplanar coordinates, since projection from the first frame can't reach it. Keyframe updates are expensive, so they run in the background. We compare updating every N frames with updating only when tracking looks shaky (few matched points, rising error, or the model covering too little of the mask). The schedules are compared at the same total compute cost.

## Experiment 6: Bundle adjustment

Frame-by-frame pose estimates pile up small errors, and the first depth map is never perfect. Several views of the same surface carry information that a single frame lacks.

Bundle adjustment uses that information. Each tracked point has an estimated 3D position and each frame has an estimated pose; bundle adjustment nudges them all together so the points land as close as possible to where they were actually seen in each image. It needs existing tracks and a starting guess, so it refines the tracker rather than replacing it.

We compare three conditions on the same tracks:

1. No bundle adjustment.
2. **`pose_window`**: re-optimise only the recent poses, with the 3D points fixed. This is a control that adds solving effort without the joint refinement.
3. **`joint`**: optimise the recent poses and the 3D points together, optionally pulled toward the original depth.

We vary the window size, how often it runs and a time cap per solve. A lower fitting error is not enough to count as a win: we also count texture jumps when a solve lands, because a visibly jumping texture is worse than a slightly wrong one.

An object turning in place is a good case for bundle adjustment, because it gives the same parallax as a camera orbiting the object. The hard cases are a camera rotating about its own centre and a texture-poor object spinning about its symmetry axis. The synthetic scenes include both.

## Experiment 7: Local deformation for clothing and flexible surfaces

A single rigid pose can't describe a bending sleeve. This experiment tests whether cheap local flexibility is enough before trying full deformable 3D reconstruction.

We start from Experiment 1's triangle mesh. Each vertex keeps its texture coordinate and follows tracked points, with penalties for stretching, sudden jumps and triangles flipping over. We compare a rigid model, unconstrained local motion and regularised local motion on the synthetic bending and folding sheets and the DAVIS `lab-coat` garment.

For garments we also try DensePose as a learned comparison. It predicts, for each pixel of a person, a position on a standard body surface, which works directly as a texture coordinate with no tracking. It models the body, not the clothes, so loose fabric gets mapped as if it were skin-tight. Measuring that gap is part of the point.

## Experiment 8: Can the tracked model replace per-frame segmentation?

Layer 1 runs at about 5–6 fps on an M3 Pro just to produce masks: SAM 3 once, then EdgeTAM on every frame. If the 3D tracker is reliable, the outline of its rendered model already tells us where the object is, and segmentation might only be needed now and then. This could be the biggest speedup available.

We compare, with the same PnP wrapper throughout:

1. **Every frame:** an EdgeTAM mask on every frame (layer 1's current mode).
2. **Silhouette only:** SAM 3 on the first frame, then only the rendered model's outline.
3. **Silhouette plus every N frames:** an EdgeTAM call every 5, 10 or 30 frames to correct the model.
4. **Silhouette plus triggered:** a segmentation call only when tracking looks wrong (few matched points, rising error, or the outline disagreeing with image edges).

The rendered outline has two blind spots. It only covers surface the model has seen, and it ignores anything in front of the object. A cheap per-pixel check compares the rendered model with the real frame to catch things in front, and periodic segmentation corrects the rest. Unlike Experiments 1–7, all segmentation here runs live and counts toward the timing.

## Experiment 9 (exploratory): Feed-forward 3D models

Recent models such as CUT3R (streaming), VGGT (offline) and MASt3R-SLAM predict depth and camera pose straight from video, replacing our separate depth, matching and pose steps. They may be too heavy for a Mac; if so, that is the result (decision-log row 9).

We feed each model full frames and frames with the background masked out. With full frames, the camera pose it returns equals the object's pose only if the object stays still. With masked frames, the "camera" motion it returns is the object's motion, but masked frames look nothing like these models' training data and may confuse them. We compare pose error, slip, speed and memory with Experiments 3 and 4.

## Planned next: complete the shape up front

Experiments 3–5 share one gap: the model only covers surface seen so far. After Experiment 9 we plan to try generative image-to-3D models (such as SAM 3D Objects or TRELLIS). They predict a complete, closed mesh, back side included, from the first frame. PnP would then track a whole object, and a texture map over the whole mesh would give every part a coordinate before it's ever seen. The predicted back side is invented, so we'd correct it with Experiment 5-style updates as real views arrive, and measure how well it lines up when it actually comes into view. This experiment hasn't been designed in detail yet.

## Rules every experiment follows

- **One interface.** Every tracking method has the same two calls:

  ```python
  initialize(first_frame, object_mask, timestamp, K, placement, controls)
  update(original_frame, object_mask, timestamp)
  # -> texture coordinates, validity, optional object-frame points and pose, lost flag, diagnostics
  ```

  `controls` is the only way a method can receive privileged inputs such as true depth or the true shape. It is empty by default, and any run that uses it is reported as a control.
- **No silent fallbacks.** If a method loses track, guesses `K` or can't load a model, the run log says so.
- **Tune, then freeze.** Thresholds are tuned on development clips, then frozen before anything is scored on evaluation clips (see the clip guide).
- **Two kinds of timing.** Quality runs process every frame with no time pressure. Timing runs replay the clip in real time on an otherwise idle machine, three times each. Background work counts against the same machine. In Experiments 1–7 masks come from a cache, so the timing covers the wrapping layer only.
- **Report everything together.** Slip, distortion, coverage, recovery, preservation and timing appear side by side, because a frozen, blurry or tiny output can look perfectly stable while failing the task. A better mask score alone isn't evidence of a better wrap.

For related work, [Layered Neural Atlases](https://layered-neural-atlases.github.io/) already edits textures on video objects, but by optimising each video offline. Our goal is to do it live, one frame at a time, with a text-selected object and no per-video training.

## Decision log

Each row is an open question, what we assumed at the start, and the evidence so far. Rows marked "Open — evidence added" have measurements, and the proposed answer in the linked write-up is waiting for team review. `PROPOSAL.md` is the earlier checkpoint and isn't updated from here. Where this log disagrees with it, the measured result wins.

| # | Question | Starting assumption | Evidence so far | Status |
| --- | --- | --- | --- | --- |
| 1 | Default pose method: PnP against a fixed shape, or ICP on fresh depth? | Try PnP first. `PROPOSAL.md` had chosen ICP with PnP as a fallback | Experiment 4 ([exp4](results/exp4.md), `runs/exp4/manifest_offline_20261201-195351.json`). Colored ICP was the best ICP variant: median 95th-percentile rotation error 29.9° across 23 clips, but it lost track on a median 75% of frames. PnP on the same clips had 19.1° and lost no frames. On the turntable cylinder, colored ICP lost half the clip while PnP lost none. Experiment 9 ([exp9](results/exp9.md), `runs/exp9/manifest_20261204-005150.json`) tried feed-forward models as the pose source. CUT3R and VGGT ran on the Mac, but model time alone was a median 401 ms (CUT3R) and 2.6 s (VGGT) per frame, against 22–25 ms for PnP's whole loop (no model), and VGGT runs offline only; against an assumed 33 ms budget, both are far too slow. With the background masked out, VGGT matched PnP on synthetic pose only when both seeds are pooled (6.0° vs 6.9° over eight clips): it was lower on all four seed-0 (development) clips and higher on three of four seed-1 (scoring) clips. Its slip was higher (0.100 vs 0.034 tiles), measured on fewer landmarks (0.42 vs 0.20 of observations missing), so the gap's size is not established. The feed-forward method has no loss check, so its zero lost frames is not robustness (it reports a pose even at 110° error), and PnP's pose medians leave out PnP's lost frames (a median 40% on Kubric, so the two methods' Kubric medians are not like for like; the earlier Exp 4 "PnP lost no frames" is a median over all 23 clips). Proposed: keep PnP | Open — evidence added, pending team review |
| 2 | Is fresh per-frame depth worth its cost and jitter? | Unknown | Experiment 4 ([exp4](results/exp4.md)). With projection mapping, rebuilding the shape barely changed slip and cut coverage by about 5 points. With triplanar mapping it gained about 3 points of coverage but made slip worse. The rebuilt runs also followed different pose paths, so these are whole-run differences, not a clean shape-only comparison. Proposed: keep the fixed shape as the default | Open — evidence added, pending team review |
| 3 | Is a scale filter (the Kalman filter in `PROPOSAL.md`) needed? | Only if per-frame depth stays in the pose loop | Experiment 4 ([exp4](results/exp4.md)). Comparing similarity ICP without and with the filter: rotation error was about the same (23.1° vs 23.4°), translation error was worse with the filter (0.42 vs 0.52 of the object's size), and the filter lost slightly fewer frames (a median 87% vs 92%). Scale variation within a run was mixed. Proposed: don't require it | Open — evidence added, pending team review |
| 4 | Where should `K` come from for public clips? | A first-frame estimate | Experiment 3 ([exp3](results/exp3.md), `runs/exp3/manifest_20261130-224658.json`). A ±20% focal error changed median slip by a few percent on the synthetic and YCB-Video clips and by about ±20% on DAVIS `car-roundabout` (one clip per dataset, so indicative only). Depth Pro's focal estimate was 1.5–3.3× too large on our synthetic renders but within about 20% on YCB-Video and Kubric. Across clips, slip was similar whether `K` came from the dataset, the estimate or the 60° guess | Open — evidence added, pending team review |
| 5 | Which renderer? | Open3D CPU ray casting, with a PyTorch or OpenGL fallback if too slow | Experiment 3 ([exp3](results/exp3.md)). Rendering took a median 11 ms per frame at 640×480 (2 ms on Kubric's 256×256, 37 ms on POT-280's 1280×720). With cached masks the whole PnP wrapper ran at a median 42 fps. Most of that timing came from an overnight run on a machine not confirmed idle, so treat it as approximate | Open — evidence added, pending team review |
| 6 | Segment every frame, or use the model's rendered outline with occasional segmentation? | Every frame | Experiment 8 ([exp8](results/exp8.md), `runs/exp8/manifest_20261203-134233.json`). Using the rendered outline instead of per-frame EdgeTAM was 2.1–2.6× faster (8.0 fps to 16.5–20.4 fps). Every mode textures only the surface seen in the first frame, so the textured area was similar (median textured-region J&F 0.44–0.46 against 0.48 over all evaluation clips, and close per clip where the object stayed in view and uncovered). But occluded parts stayed textured for 122–126 of 140 frames, the outline modes reached a 95th-percentile rotation error of 75–105° on the long turn-away scene instead of declaring loss, and SAM 3 re-initialization mostly failed. Proposed: keep per-frame segmentation | Open — evidence added, pending team review |
| 7 | Use synthetic test scenes? | Yes, as the only source of exact dense ground truth. `PROPOSAL.md` dropped a single synthetic test image, which is a different thing | Decided in planning, 2026-11-29 | Decided |
| 8 | Ground truth for real clips | Existing labels, synthetic data and checked pseudo-labels instead of hand-clicking (see "Ground-truth sources") | Decided in planning, 2026-11-29. Revisit if TAP-Vid leaves too few tracks on a target | Decided |
| 9 | Target hardware | Apple-silicon Mac only, including the live demo. No GPU-server work for now, although `PROPOSAL.md` planned some | Decided by the team, 2026-11-29 | Decided |
| 10 | Record our own test clips (stationary lighting, gentle cloth bend, turn-and-return, occlude-and-return)? | No. Use synthetic stand-ins and the closest public clips | Decided by the team, 2026-11-29 | Decided |
