# Mask Propagation and Drift Correction Experiment

## Goal

Test whether classical computer vision can carry a text-selected object's mask cheaply from frame to frame, while a correction stage prevents drift. Keep the existing `car-shadow` Ref-DAVIS17 clip and the existing real-time simulator so results can be compared with methods A–D in `outputs/car-shadow_obj1/summary.json`.

## Core idea

SAM 3 runs once on frame 0 to interpret the text prompt and produce the initial mask. A fast propagation method predicts the mask for each new frame. A drift check decides whether that prediction is still trustworthy. If not, a corrector updates the mask; if the object is truly lost, SAM 3 can be used to reacquire it.

Optical flow estimates how image pixels move between two frames. To propagate a mask, use those estimated movements to warp the previous mask into the new frame. Flow does not know which pixels belong to the object, so it may follow an occluder or background. Forward-backward flow consistency, tracked-point survival, and mask-shape changes can signal that its prediction is unreliable.

Occlusion limit: when a tree or other object covers part of the target, the hidden pixels have no visible motion for flow to measure. The immediate mask should describe the visible part of the target, as the DAVIS annotations do. To keep the target's identity through an occlusion, retain an appearance/reference representation from earlier frames and reacquire the same object when it reappears. Do not expect flow alone to reconstruct hidden boundaries. The `car-shadow` clip is the continuity comparison; unless it contains a real occlusion, it cannot establish occlusion robustness.

## Experimental conditions

- Video: `car-shadow`, object 1, prompt `a white car`.
- Device: same machine and device as the saved run (MPS on the M3 Pro).
- Input: same 30 fps replay and real-time frame-skipping policy as the current evaluator.
- Initialization: SAM 3 on frame 0 for the primary comparison. Also run ground-truth frame-0 initialization as a diagnostic to separate tracking errors from initialization-mask errors.
- Existing methods: retain A (SAM 3 every frame), B (SAM 3 + EdgeTAM), C (EdgeTAM + SAM 3 refresh), and D (DINO matching) as comparison baselines.
- Keep the prompt, video resolution, mask post-processing, and scoring implementation fixed across methods.

The saved clip has 40 frames. This is enough for an apples-to-apples first comparison, but weak evidence about long-term drift. Report that limitation and avoid claiming robust occlusion handling from this clip alone.

## Methods to add

### Phase 1: propagation only

1. **E — DIS dense-flow propagation.** Estimate dense flow between the previous processed frame and the current frame; warp the previous binary mask using that flow. Use nearest-neighbor mask sampling so warping does not create fractional labels. No learned correction.
2. **F — KLT + affine propagation.** Detect Shi–Tomasi corners inside the current mask, track them with pyramidal Lucas–Kanade, reject failed tracks, and estimate a robust affine transform with RANSAC. Warp the mask with that transform. No learned correction.
3. **Optional G — DIS + local boundary cleanup.** After warping, refine only a small region around the predicted mask with an appearance/edge method such as GrabCut. This tests whether a cheap local segmentation step can repair small boundary errors.

These baselines answer different questions: DIS gives each pixel its own motion; KLT + affine assumes the object mostly moves as one piece; local cleanup asks whether appearance cues can fix flow's rough edges.

### Phase 2: correction

Use the better propagation method from Phase 1 and compare:

1. **No correction.** Establish how quickly drift accumulates.
2. **Fixed EdgeTAM correction.** Run EdgeTAM every 5, 10, or 20 processed video frames, using its output to reset/update the propagated mask. Count correction time as compute; do not treat it as free.
3. **Adaptive EdgeTAM correction.** Run EdgeTAM only when a confidence score crosses a threshold. Start with simple signals: forward-backward flow error, fraction of valid KLT points or reliable flow pixels, and sudden changes in mask area or center. Calibrate thresholds against ground-truth mask error on this clip rather than choosing them by intuition.
4. **Optional lost-target recovery.** If EdgeTAM correction still yields low confidence, run SAM 3 with the original text prompt to reacquire the object. Report this separately because it is the expensive recovery path.

For a clean first comparison, implement fixed/adaptive correction as measured, blocking work on the method's processing path. Test truly asynchronous SAM 3 refresh later: the current C code calls SAM 3 inline while its simulated clock excludes that detector time, so its reported timing is not a valid asynchronous cost measurement. Shared-device contention must also be represented in a later async benchmark.

## Drift score to test

Begin with interpretable features, each normalized to `[0, 1]` where higher means more reliable:

- **Flow cycle consistency:** forward then backward motion returns points close to their starting positions.
- **Track survival:** fraction of initially tracked object points still tracked with low error.
- **Motion agreement:** fraction of reliable vectors that support the dominant object motion; useful for KLT, optional for dense flow.
- **Mask sanity:** penalize abrupt area/centroid changes, but do not penalize plausible changes caused by perspective or partial occlusion too aggressively.

Compare each signal alone with a simple weighted sum. Plot confidence against actual per-frame IoU. The purpose is to learn whether confidence predicts failure, then evaluate whether correction on low-confidence frames is better than a fixed schedule.

## Measurements

Keep the existing real-time metrics for direct comparison: J&F, J, F, FPS, p50/p95 latency, frames shown, startup time, and correction/recovery counts. Also record per-method propagation time, correction time, and mask IoU for every ground-truth frame in an offline pass. The real-time score measures the viewer-facing tradeoff; the offline pass compares mask quality on the same frames and reveals drift even when a method skips frames.

Save outputs in the existing `realtime_tracking/outputs/car-shadow_obj1/` format and add new method entries to `summary.json`, `results.csv`, and `over_time.png`. Keep labels distinct, for example `E-DIS`, `F-KLT`, `G-DIS-EdgeTAM10`, and `H-DIS-AdaptiveET`.

## Hypotheses

- DIS should be the simplest strong classical baseline for mask propagation, but errors may build up over time.
- KLT + affine should be cheaper but less accurate when the car's visible parts move differently or features are scarce.
- A correction policy should improve long-run mask quality; adaptive correction is useful only if it approaches fixed-schedule quality with fewer corrections.
- A single short clip may not distinguish methods reliably. If the first comparison is promising, repeat unchanged methods on longer clips and add an explicit occlusion clip before making claims about recovery.

## Implementation order

1. Add E and F as selectable methods in `tracking/methods.py` and `tracking/evaluate.py`.
2. Run the existing benchmark unchanged and save the new outputs alongside the original baselines.
3. Compare the propagation-only methods; pick the better one for correction experiments.
4. Add fixed EdgeTAM correction, then adaptive triggering and confidence plots.
5. Only after those results, add SAM 3 reacquisition and a separate occlusion stress test.
