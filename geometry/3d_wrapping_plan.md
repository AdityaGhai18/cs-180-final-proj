# Experiments for real-time text-conditioned texture wrapping

Prepared 2026-11-29; revised 2026-11-29 after review, and again with the decisions from design work (decision-log rows 5 and 7–9). Status: proposed experiments, not measured results.

This file is the source of truth for what each experiment tests and how it is measured. The [clip guide](evaluation_clips.md) owns the data. The [build design](specs/3d_wrapping_design.md) owns how the code is built and links back here rather than restating these rules.

The proposals elsewhere in this repository are suggestions. None of their choices about SLAM, depth, filtering, or rendering is a requirement. This plan is a set of testable hypotheses; simple methods, negative results, and changes of direction are all useful outcomes.

The project takes a camera stream, a text description selecting an object, and a reference texture. The wrapping layer should keep that texture attached to the object's surface while preserving the surrounding video. Text selects the object; it does not currently generate the material.

## What we want to learn

Three properties need separate evaluation:

- **Attachment:** the same texture mark stays on the same physical surface location.
- **Shape:** the pattern bends and foreshortens convincingly around the object.
- **Latency:** edits remain aligned with the live scene while computation is running.

Optical flow estimates image motion. PnP estimates pose from 3D-to-2D matches. ICP aligns 3D point clouds. Bundle adjustment refines multiple poses and landmarks jointly. These are different components, so some experiments compare alternatives and others combine them.

Start with fixed ground-truth or cached masks to isolate wrapping. Later, repeat with the team's segmentation methods and include every stage in end-to-end timing. Cached-mask experiments measure the wrapping layer only.

## Shared infrastructure (build before the experiments)

Several experiments depend on the same pieces. Building them once keeps comparisons fair and avoids each method carrying its own slightly different version.

### Camera intrinsics

Experiments 2-6 and 9 need intrinsics `K`. Our public clips (TMT, DAVIS) do not come with published intrinsics that this plan has found, so every run must state where `K` came from:

1. **Checkerboard calibration** for our own recordings (OpenCV `calibrateCamera`), with focus, zoom, and lens locked. Store as `data/calib/<camera>.json` with `fx, fy, cx, cy, width, height` and distortion coefficients.
2. **Estimated on the first frame** for public clips, using a model that predicts focal length or field of view, such as MoGe, Depth Pro, or UniDepth (verify the current checkpoints and licenses). Use one estimate per clip; do not re-estimate per frame.
3. **Fallback guess** of a 60° horizontal field of view, marked as a guess in the run log.

Set `cx, cy` to the image center unless calibrated. Scale `K` when resizing frames. As a control, rerun one Experiment 3 clip with the focal length perturbed by ±20%. For a small or distant object, PnP's pose is fairly tolerant of focal-length error, because focal length and object distance partly trade off; measure how tolerant it is here rather than assuming.

Datasets with known cameras (synthetic scenes, YCB-Video, Kubric) use their own `K`, logged as `dataset`.

**Depth and focal length must agree.** A metric depth model's output depends on the focal length it assumes. Whenever a run unprojects depth with a `K` other than the one the depth model used, rescale the depth to that `K` (for Depth Pro, `Z ∝ f`), so unprojection and pose estimation share one focal length. The ±20% control then measures what a wrong `K` does to the whole pipeline, not to PnP alone.

### Renderer

Experiments 2-6 render a persistent surface at an estimated pose with a depth buffer. All methods should share one renderer so rendering differences are not mistaken for tracking differences.

Everything runs on the Apple-silicon Mac, including the live demo (decision-log row 9), so CUDA-only rasterizers such as nvdiffrast are out. The starting renderer is Open3D's CPU ray caster (`RaycastingScene`), which returns exact hits, triangle ids and normals with little code (decision-log row 5). Fallbacks if it is too slow: a PyTorch z-buffer rasterizer, or OpenGL through moderngl.

The renderer outputs, per pixel, the object-frame coordinate, the surface normal, and depth. Texture lookup (initial-image projection or triplanar) happens in a separate shared step.

### Texture placement

Every method starts from the same placement, so placement differences cannot masquerade as tracking differences. A pixel `p` in the initialization frame gets the texture coordinate `uv(p) = (p − anchor) / tile_px`. `anchor` is the initial mask's centroid and `tile_px = diag(initial mask bbox) / 4`. Both are fixed per clip and never recomputed from later frames.

Coordinates are unwrapped: wrap-around happens only at texture lookup. 2D methods transport `uv` through time. 3D methods compute it by projecting a surface point through the initialization camera, which reproduces the same placement. Under this projection mapping, a surface point not visible in the initialization frame has no coordinate and is invalid. Triplanar mapping (Experiment 2) instead uses object-frame position divided by one tile's world size, `λ = L / 4`, where `L` is the method's reference-cloud diagonal.

### Synthetic scenes

The synthetic scenes are the only source of dense ground truth for texture coordinates and pose (TMT provides planar corners only). Build them once and use them in Experiments 2-6, not just Experiment 2:

- a plane, a cylinder, and an asymmetric curved object, each with a well-textured original material and a low-texture variant (PnP's expected failure mode);
- known camera intrinsics and object/camera trajectories: translation, turntable rotation, rotation followed by a return to the starting view, a tilting plane, a camera rotating about its own optical center (a deliberately degenerate case for Experiment 6), and a static scene with a moving light (a stand-in for the unrecorded `stationary_lighting` clip);
- for Experiments 5, 6 and 8: longer (300-frame) versions; a turn far enough (0→150°→0°) that surfaces leave view and return; and an opaque card sweeping in front of the object, partially and then completely (stand-ins for the unrecorded `rigid_turn_return` and `rigid_occlude_return` clips);
- for Experiment 7: a textured sheet bending gently, and a second sheet that forms a fold with self-occlusion (stand-ins for `cloth_gentle_bend`);
- rendered frames of the original material, ground-truth texture-coordinate and object-coordinate maps, masks, depth, and poses.

The same renderer can produce these frames, as long as evaluated methods receive only the RGB frames, masks, and `K`, never the ground-truth depth or pose unless that is the control being tested.

### Metric definitions

Every metric below is computed on original frames and must not depend on the method being evaluated.

- **Surface-marker slip (attachment).** For each annotated landmark `j`, read the method's texture coordinate at the landmark's pixel when it is first annotated, `c_j = coord_t0(p_j(t0))`. At later annotated frames, the error is `|| coord_t(p_j(t)) - c_j ||`, measured in texture-tile units (1.0 = one tile width). Report median and p95 over visible landmarks and frames, plus the fraction of visible landmarks with no valid coordinate. A landmark whose first-frame coordinate is missing counts as missing for that run. On scenes with dense ground truth, also report the image-space distance, in pixels, from the true landmark position to where the method places `c_j`.
- **Pattern distortion (shape).** Only where dense ground-truth coordinates exist (synthetic scenes, YCB-Video, Kubric). Compute the local 2x2 Jacobian of the texture-coordinate map for both the method and ground truth. Report the median and p95 of `|log(det J_method / det J_true)|` (area stretch) and of the ratio of singular-value ratios (anisotropy). On real footage, the numbered grid gives qualitative distortion only.
- **Valid coverage.** `|valid ∩ mask| / |mask|` per frame; report the mean and the fraction of frames below 0.5. Frames where tracking is declared lost count as 0. With dense ground truth, also report coverage restricted to pixels whose true coordinate exists, so methods are neither rewarded nor penalized on surfaces that had no coordinate to begin with.
- **Held-out landmark reprojection error.** Withhold about 20% of tracked landmarks from pose estimation and bundle adjustment; report their reprojection error in pixels.
- **Pose error.** Where ground-truth pose exists (synthetic, YCB-Video, Kubric, turntable clips), compare motion relative to the initialization frame, `ΔT_t = T_t · T_0⁻¹`, so the method's and the dataset's object frames never need to match. Rotation error is the angle of `ΔR_estᵀ ΔR_gt` in degrees. Translation error is `‖s·Δt_est − Δt_gt‖` as a fraction of the object's diameter, where `s` is the median ratio of true to method depth on the initial mask, fixed once per run and logged.
- **Texture jumps.** With dense ground truth, frames where the median per-pixel coordinate error inside the mask rises by more than 0.05 tiles from the previous frame. With landmarks only, frames where median landmark slip rises by more than 0.05 tiles between consecutive annotated frames. Report the count per 100 frames.
- **Preservation.** Pixels outside the mask must be unchanged; count changed pixels per run (expected 0).

Further metrics used from Experiment 4 on:

- **Geometry stability (Experiment 4).** For methods that use fresh depth: at each landmark with valid depth, the object-frame 3D position implied by that frame's depth and pose. Report the median over landmarks of its standard deviation over time, as a fraction of the object's diameter. A bounding-box size is not used, because it changes with viewpoint even for a rigid object.
- **Rotation about a symmetry axis.** Where the object's symmetry axis is known (synthetic cylinder; YCB-Video objects whose BOP model info lists a continuous symmetry), split the rotation error into its twist about the axis and the remaining swing, and report both.
- **Reappearance and recovery (Experiment 5).** A landmark reappears when it is visible again after at least 10 consecutive hidden frames. Reappearance error is its slip over the first 5 visible frames after return. Recovery time is the number of frames until its slip falls below 0.1 tiles; report the median and the fraction not recovered within 30 frames.
- **Update discontinuity (Experiments 5 and 6).** Texture jumps counted separately on frames where an asynchronous update or optimization result was integrated and on all other frames.
- **Compute budget.** Total milliseconds spent in all of a method's work, foreground and background, per 100 frames. Schedules are compared at matched budgets (within 10%).
- **Foldovers (Experiment 7).** Triangles whose image orientation has flipped relative to the first frame, per frame.
- **Coordinate jitter (Experiment 7, DensePose).** The median over landmarks of the frame-to-frame change in coordinate at the landmark's true position. An attached method has near-zero jitter; a per-frame predictor may not.
- **Mask J&F (Experiment 8).** Layer 1's definition: region IoU and boundary F-measure at a tolerance of 0.8% of the image diagonal, against DAVIS ground truth, on the frames a method shows.
- **Occlusion error duration (Experiment 8).** On scenes with a known occluder, the number of consecutive frames in which more than 5% of the occluded part of the object is still marked valid.
- **Memory (Experiment 9).** Peak process memory and peak GPU-driver memory per run.

### Ground-truth sources

Real-clip landmarks come from existing labels where possible, so experiments do not wait on manual annotation (decision-log row 8). In order of strength:

1. **Exact:** our synthetic scenes; YCB-Video, whose meshes and per-frame 6D poses give dense true coordinates when rendered; Kubric MOVi; and for planar targets, the TMT and POT-280 labelled corners plus points mapped through each frame's corner homography. On a curved target, only the corners themselves count.
2. **Human, flow-assisted:** TAP-Vid-DAVIS point tracks on our DAVIS clips, keeping only tracks that start inside the target's mask. Annotators used optical flow, which slightly favours flow-based methods; note this beside those results. Flag a clip as weak when fewer than 5 tracks land on the target.
3. **Pseudo:** CoTracker3 tracks, for clips with nothing else (currently the TMT mug), kept only if a reverse-time pass returns within 2 px. Measure CoTracker3's error against TAP-Vid's human tracks first and print it beside every pseudo-labelled result.

**Independence rule.** No ground-truth source may be a component of the method it scores. A mask derived from the same labels used for scoring (for example, the TMT corner quadrilateral) is a labelled control, never a headline number.

**Optional manual annotation.** For spot checks and for our own recordings, a person clicks about 10 well-spread, identifiable surface landmarks every 5 frames (every frame for clips under 50 frames), marking each as visible, occluded, or out of frame. A tracker may propose positions, but a person verifies each one, and that tracker must not be the one used by the method under test.

Every landmark set, whatever its source, is stored as JSON under `geometry/annotations/` with the clip's identity and frame indices, its source, its strength (exact, human, human flow-assisted, or pseudo), and who or what produced it. Results always show the strength.

## Experiment 1: How far can 2D tracking get us?

**Research rationale.** Accurate image motion can make a pattern appear attached without reconstructing the object. This is the baseline that explicit 3D geometry must improve upon.

**Implementation.** Initialize a map from object pixels to reference-texture coordinates. Compare the existing bounding-box compositor against:

1. A single homography estimated with RANSAC from tracked image features.
2. A triangle mesh whose vertices follow tracked features, interpolating texture coordinates inside each triangle.
3. Dense optical flow transporting texture coordinates throughout the visible object.

Start sparse tracking with OpenCV `goodFeaturesToTrack` and `calcOpticalFlowPyrLK`; use DIS or Farneback as an initial dense-flow implementation. Compute motion on original camera frames, never the edited video. OpenCV's [optical-flow tutorial](https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html) documents sparse and dense tracking.

Transport coordinates by backward warping: compute flow from frame t to frame t−1, then for each pixel in frame t, read frame t−1's coordinate at the flow-displaced location (`coord_t(p) = coord_{t−1}(p + flow_{t→t−1}(p))`). Forward-pushing coordinates from t−1 into t leaves holes and collisions. Sample the original texture each frame using the transported coordinates. Repeatedly warping previously rendered RGB would accumulate blur. Preserve unwrapped coordinates when repeating a tile so interpolation across the tile boundary does not average incompatible values. Maintain a validity mask; reject out-of-bounds samples, failed tracks, and inconsistent forward/backward matches. Newly exposed pixels are initially unknown.

**Compare and measure.** Use identical initial texture placement, masks, and shading. Measure surface-marker slip, pattern distortion, valid coverage, and runtime. A homography is an appropriate control for planar targets; curved objects reveal whether local warps help. Tracking drift and occlusion are separate failure modes from a homography's inability to represent general nonplanar motion.

**Decision.** If local 2D warps already work well, retain them as a serious candidate and investigate only the cases where geometry adds value.

## Experiment 2: Does better geometry produce better wrapping?

**Research rationale.** Detailed depth may improve curvature, but unstable or inaccurate detail can harm texture placement. A smooth approximate surface might be sufficient.

**Implementation.** Begin with still images and controlled poses. Compare a plane, a fitted cylinder or ellipsoid, predicted depth, and known geometry using the shared synthetic scenes. Hold tracking out of this experiment initially.

For depth-based geometry, take `K` from the shared intrinsics step and unproject pixels using `X = Z * inverse(K) * [u, v, 1]`. Connect neighboring samples into triangles, dropping triangles crossing the mask boundary or large depth discontinuities. The repository's normalized relative-depth visualization is not suitable as metric geometry.

Compare initial-image texture projection with object-space triplanar mapping. Triplanar mapping samples the texture along three coordinate planes and blends using surface normals. Keep the texture origin, scale, and object frame fixed. Do not recompute texture scale from each frame's visible bounding box.

On the synthetic plane, cylinder, and asymmetric curved object, render both the original material and the desired replacement to obtain a true target. Synthetic scenes are diagnostic controls, followed by real footage for generalization (YCB-Video, where true pose and geometry exist).

Holding tracking out means rendering each geometry at the true pose of a later frame. Before that, scale predicted geometry to the true size using the median depth ratio on the initial mask: a real pipeline estimates pose in its own units, so absolute scale does not matter there, and without the alignment this experiment would measure the depth model's metric accuracy instead of shape. Report unscaled results as a secondary row.

For the quantitative replacement-image error, the true target for each mapping is the shared texture lookup and shading applied to the true coordinates for that mapping. Shading and sampling are then identical, and the error reflects geometry and mapping only. The physically shaded replacement render is a visual reference. On real clips without true pose, show numbered-grid panels at virtual novel views (each geometry rotated ±15° and ±30°), because at the initialization frame itself projection mapping looks identical for every geometry.

**Compare and measure.** Use a numbered grid to inspect curvature, spacing, and stretching. With known geometry, measure texture-coordinate or replacement-image error on visible surfaces. Compare geometry choices under the same mapping, then mapping choices under the same geometry.

**Decision.** If simple geometry matches predicted depth visually, it becomes an inexpensive baseline. If correct geometry still looks poor, fix mapping or shading before adding more tracking complexity.

## Experiment 3: Estimate shape once, then track pose with PnP

**Research rationale.** A rigid object's shape stays fixed. Reconstructing it every frame may spend computation introducing inconsistencies that a persistent model avoids.

**Implementation.** On initialization, obtain a mask, depth, and camera intrinsics (from the shared intrinsics step; log which source). Build a coarse surface and select approximately 100-300 spatially distributed image features inside an eroded mask. Store each feature's 3D location from the initial depth.

Track the features on later original frames. Estimate object-to-camera rotation and translation with `solvePnPRansac`, then refine on accepted correspondences. PnP needs enough reliable matches, not a match for every object pixel. Render the fixed surface with the shared depth-buffered renderer, intersecting its coverage with the current segmentation mask. (Experiment 8 tests whether that per-frame mask is needed at all.) [OpenCV PnP documentation](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html)

Optional variant, **photometric refinement**: after PnP, refine the pose by directly minimizing the intensity difference between the reference frame's object pixels, moved through the fixed surface and the current pose estimate, and the current frame. This is the "direct" alignment used by systems such as LSD-SLAM and DSO, here applied to a single object with a few Gauss-Newton steps on the 6-DoF pose. It can help on objects with few trackable corners but needs roughly constant lighting; compare it with plain PnP on `car-shadow` and the stationary-lighting clip to see where it breaks.

Begin with calibrated footage and a metric-depth checkpoint to reduce ambiguity. [Depth Anything V2 supplies separate metric models](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/README.md?plain=1). The current relative checkpoint cannot be interpreted directly as camera-space distance. Consistent geometry matters more than recovering absolute meters.

Log inlier count, reprojection error, track survival, pose, and runtime. Declare tracking loss when confidence is inadequate rather than silently displaying a confidently wrong wrap. Record any freeze, fallback, or suppressed rendering as part of output coverage and latency.

**Compare and measure.** Compare against Experiment 1 during translation and moderate rotation. Evaluate PnP using known geometry as an additional control to separate tracking errors from depth errors.

**Decision.** Pursue this route if attachment improves at a modest per-frame cost. Large rotations exposing unseen surfaces motivate keyframes, rather than treating missing coverage as merely a pose-estimation failure.

## Experiment 4: Fresh depth and ICP versus a persistent shape

**Research rationale.** Fresh depth could help when image features are weak and could reveal new surfaces. It could also make the object wobble as depth predictions change.

**Implementation.** Predict depth on each processed frame, unproject masked pixels, remove uncertain boundaries, and downsample to a few thousand points. Align against the reference object or a reliable keyframe with ICP. Initialize from the previous pose or a PnP estimate; ICP is a local refinement requiring an approximate alignment. [Open3D ICP tutorial](https://www.open3d.org/docs/release/tutorial/pipelines/icp_registration.html)

Separate two comparisons:

- **Pose estimation:** PnP versus ICP, rendering the same fixed reference surface.
- **Geometry refresh:** fixed versus updated geometry, keeping the pose estimator fixed.

Include **colored ICP** (Open3D `registration_colored_icp`), which adds a color term to the geometric one. Plain geometric ICP can slide along flat or rotationally symmetric surfaces, such as a car door or a mug's body, because geometry alone does not pin the pose there. The TMT rotating mug is the clearest test of this: texture features break the mug's symmetry for PnP, while geometric ICP has little to lock onto. Expect PnP and geometric ICP to disagree most on that clip, and report rotation about the symmetry axis separately.

Also compare rigid ICP against alignment permitting a scale correction. Scale freedom can compensate for some depth drift, but can also shrink a cloud to fit partial overlap. Log scale and overlap alongside residual error; low registration error alone is insufficient.

Relative inverse-depth errors are not all uniform scale errors. A conversion such as `Z = 1 / (a*d + b)` includes an offset whose changes can distort shape. Do not assume a one-dimensional scale filter fixes all instability.

If depth jitter limits performance, compare independent image-depth predictions with the experimental streaming mode of [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything). Its authors report a gap between streaming and offline inference; benchmark the mode actually used in the live pipeline.

**Compare and measure.** Measure attachment, geometry stability on persistent landmarks, pose error where available, coverage, and stage latency. A visible point cloud's bounding-box size can change with viewpoint even for a perfectly rigid object, so it is not a sufficient scale-stability metric.

**Decision.** Keep fresh depth when its coverage or tracking benefit outweighs jitter and cost. A negative result would support sparse geometry updates.

## Experiment 5: Surface memory and adaptive geometry updates

**Research rationale.** A surface disappearing and returning tests persistent attachment more strongly than short adjacent-frame motion. Expensive updates may be most valuable when visibility or confidence changes.

**Implementation.** Compare previous-frame-only tracking, a permanent first-frame anchor, and several reliable keyframes storing descriptors, landmarks, poses, and texture coordinates. Recover existing coordinates when a previously seen surface returns. For a genuinely new surface, estimate geometry, align it into the persistent object frame, and extend the model only after a reliable pose is available.

Track valid coverage and uncertainty. Never-seen surfaces require new observations or a shape prior; SLAM cannot recover them from missing correspondences alone. Repeated material tiles can be assigned in object coordinates when new geometry arrives, but this does not guarantee a seamless atlas for arbitrary logos or one-off images.

Compare fixed-frequency depth/keyframe updates with updates triggered by few pose inliers, rising reprojection error, or low model coverage. Choose thresholds on development clips and freeze them for evaluation. Compare schedules at similar measured compute budgets, not merely equal model-call counts.

Every asynchronous result retains its source-frame timestamp and pose. Integrate delayed geometry using the frame it describes, then render it at the current pose. Measure actual device contention; background work is not free.

**Compare and measure.** Measure reappearance alignment, recovery time, valid coverage, number and cost of updates, and capture-to-display latency. Use genuine return-to-view footage; repeated copies of a short clip introduce discontinuities rather than meaningful long-term tracking.

**Decision.** Retain adaptive updates if they improve quality at matched cost, or reduce cost at matched quality. This is a research hypothesis, not an established novelty claim.

## Experiment 6: Bundle adjustment for drift and geometry refinement

**Research rationale.** Per-frame pose estimates can accumulate error, and the first depth map can be imperfect. Several views of the same surface provide constraints that one frame cannot. Bundle adjustment tests whether occasionally reconciling those views improves attachment enough to justify its cost.

In plain English: each tracked point has a proposed 3D position, and each frame has a proposed object pose. Bundle adjustment adjusts them together so the points project as closely as possible to where they were observed. It requires existing tracks and an initialization; it is not a standalone depth or texture generator. The [Ceres tutorial](https://github.com/ceres-solver/ceres-solver/blob/master/docs/source/nnls_tutorial.rst) provides the standard formulation.

**Implementation.** Build on Experiment 3 and the keyframe bookkeeping in Experiment 5. Start with a small bounded set, for example 3-5 active keyframes and 100-300 persistent landmarks. Store original-frame observations, visibility, correspondence confidence, and initial depth estimates.

Minimize a robust reprojection objective over visible observations:

```text
sum over observed (frame t, landmark i):
    weight[t,i] * robust_loss(
        || project(K, R[t] * X[i] + translation[t]) - observed_pixel[t,i] ||^2
    )
    + optional depth/shape priors
```

`X[i]` is a point in the persistent object frame; each pose maps that frame into the camera. Use robust losses and reject mismatches and observations of hidden points. Begin with intrinsics fixed. Calibrate or estimate them separately rather than optimizing every unknown at once.

Fix a reference pose and the global scale, or impose equivalent constraints, so the optimization cannot change coordinate systems arbitrarily. Keep the map anchored when old frames leave the active set. A first implementation can retain fixed reference landmarks or boundary poses; a more complete sliding-window implementation can preserve information through marginalization.

Compare three conditions with the same tracks, initialization, and renderer:

1. **No bundle adjustment:** ordinary tracking and per-frame pose estimation.
2. **Windowed pose refinement:** optimize recent poses while holding landmarks fixed. Shared landmarks alone do not couple these pose variables; use this as a control for additional pose-solving effort. Temporal priors, if used, must be reported separately.
3. **Joint bundle adjustment:** optimize recent poses and shared 3D landmarks, optionally with depth/shape priors to discourage implausible geometry.

Then vary optimization frequency, window size, and a fixed iteration or time budget. All updates use frames available by the output timestamp. Full-clip optimization may be reported separately as an offline reference, never as a live result.

Keep texture coordinates attached to persistent surface identities during optimization. If geometry changes, update its associated mesh consistently. Do not reset the texture origin or rescale the object after each solve. Count visible texture jumps caused by optimization; a lower reprojection error can coexist with worse visual continuity.

**Compare and measure.** Evaluate accumulated pose drift, texture slip, return-to-view error, held-out landmark reprojection error, optimization time, p95 display latency, and texture discontinuities when an update arrives. Training-observation reprojection error alone would favor the more flexible optimizer.

Degenerate motion matters, but an object rotating is not the degenerate case. An object turning in place is equivalent to the camera orbiting it, which gives parallax and constrains the landmarks' 3D positions well, so turntable clips are a good test for bundle adjustment. The weak cases are a camera rotating about its own optical center while the object stays still, very small total rotation, and rotation about the symmetry axis of a texture-poor object. Include turntable rotation and translation, the synthetic optical-center-rotation control, and depth priors or known-geometry controls.

**Decision.** Bundle adjustment belongs in the write-up even if it is too expensive or provides little improvement. The result should explain its quality/latency tradeoff and conditions of success. Until implemented and measured, label it as planned and leave result cells empty.

## Experiment 7: Local deformation for clothing and flexible surfaces

**Research rationale.** A single rigid pose cannot describe bending sleeves or fabric. Test whether inexpensive local flexibility is enough before attempting full deformable 3D reconstruction.

**Implementation.** Start with the triangle mesh in Experiment 1. Give vertices persistent texture coordinates and fit their image positions to tracks while penalizing excessive stretching, sudden motion, and triangle flips. Compare a global rigid model, unconstrained local motion, and regularized local motion. A later extension can initialize vertices in 3D and encourage neighboring regions to remain approximately rigid.

Begin with a gently bending sheet or shirt panel. Strong folds and self-occlusion require explicit visibility handling; smoothness alone cannot resolve them. Track appearance on the original footage.

For garments on people, add **DensePose** as a learned control. DensePose predicts, for each pixel of a person, a coordinate on a standard body surface, which is directly a per-pixel texture-coordinate map and needs no tracking. It describes the body, not the garment, so loose clothing that hangs away from the body will be mapped as if it were skin-tight; that gap is itself worth measuring. Verify the current implementation, its license, and whether it runs on macOS or only on the GPU node.

**Compare and measure.** Evaluate surface attachment, pattern stretching, triangle foldovers, coverage, and runtime. Keep the rigid-object conclusions separate from conclusions about deforming material. For DensePose, also report per-frame coordinate jitter, since it predicts each frame independently.

**Decision.** Pursue deformation if local flexibility materially helps without unacceptable stretching or cost. Treat complete virtual try-on as a broader application than retexturing an existing garment.

## Experiment 8: Can the tracked model replace per-frame segmentation?

**Research rationale.** The layer-1 tracking experiment reaches about 5-6 fps on an M3 Pro for masks alone (SAM 3 once, then EdgeTAM every frame on `car-shadow`). Experiment 3 then asks for a segmentation mask on every frame. If 3D tracking is reliable, the rendered outline of the tracked model already says where the object is, and segmentation might only be needed occasionally. This links the two layers and may be the largest available speedup.

**Implementation.** Requires a working Experiment 3 tracker and the layer-1 harness in `realtime_tracking/`; coordinate with whoever owns that code. Compare, with the same wrapping method:

1. Per-frame EdgeTAM masks (the current layer-1 mode B).
2. The rendered model's silhouette only, after the first-frame SAM 3 mask.
3. The rendered silhouette plus an EdgeTAM or SAM 3 call every N frames.
4. The rendered silhouette plus a segmentation call triggered by low PnP inlier count, rising reprojection error, or disagreement between the silhouette and image edges.

The rendered silhouette has two known blind spots. It covers only surfaces the model has seen, so newly visible parts are missing. It also ignores occluders: if a hand covers the object, the render still shows the object there. Handle occlusion with a cheap per-pixel check (for example, large photometric disagreement between the rendered prediction and the frame) or rely on the periodic segmentation call, and measure how long errors persist before correction.

**Compare and measure.** End-to-end fps and source-to-display latency including segmentation, mask J&F against DAVIS ground truth, the wrapping metrics, and how long occlusion errors last. Run all modes under the same real-time replay rules as layer 1, with background segmentation counted against the same device.

**Decision.** Adopt model-rendered masks with occasional segmentation if they raise fps at a small cost in mask accuracy and wrapping quality. If occlusion errors are frequent, keep per-frame segmentation and report the measured tradeoff.

## Experiment 9 (exploratory): Feed-forward 3D reconstruction models

**Research rationale.** Recent models predict depth, correspondences, and camera pose from image streams in a single network, replacing the separate depth, matching, and pose-solving stages. Candidates include MASt3R-SLAM and CUT3R (streaming), with VGGT as an offline reference. Verify names, repositories, licenses, speeds, and hardware support before building on them. They may be too heavy for the Mac, the only target machine in current scope (decision-log row 9); if so, record that as a result rather than assuming a GPU node.

**Implementation.** Run each model on two inputs: full frames, and frames with the background removed using the object mask (set to a constant color or blurred). With full frames, the returned camera pose is relative to the whole scene and equals the object's pose only if the object is static in the scene. With masked frames, the returned "camera pose" is the object's pose relative to the camera, the same object-centric trick used elsewhere in this plan, but masked frames are unlike these models' training data and may fail.

**Compare and measure.** Pose error on synthetic and turntable clips, attachment when feeding the returned pose into the shared renderer, per-frame runtime, and memory. Compare with Experiments 3 and 4 at matched hardware.

**Decision.** Keep as a candidate if it matches or beats the hand-built tracker within the latency budget on the GPU node. A failure on masked inputs is a useful negative result for the write-up.

## Shared evaluation and implementation

The companion [clip guide](evaluation_clips.md) maps public sequences to these tests and gives download paths and integration limits.

Use planar motion, curved rigid rotation, lighting variation, occlusion/reappearance, and gentle deformation. Public clips often mix effects; add controlled recordings or synthetic tests to isolate causes. Use longer clips for keyframes and bundle adjustment than for a basic smoke test.

Use a numbered checkerboard for diagnosis and natural materials for presentation. Evaluate synthetic scenes against known surface coordinates. On real clips, use the landmarks from the annotation protocol in "Metric definitions". The same flow should not be both the wrapping method and its only evaluator; in particular, the flow-warped jitter metric in `PROPOSAL.md` would favor Experiment 1's dense-flow method, so do not use it as the main comparison.

Report attachment, distortion, valid coverage, recovery, unchanged background pixels, and timing together. A frozen output, blurred texture, or tiny valid region can look temporally stable while failing the task. Keep shading fixed during geometry comparisons; later compare the existing brightness multiplier with smoother shading to study leakage of original material details.

The common interface is:

```python
initialize(first_frame, object_mask, timestamp, K, placement, controls)
update(original_frame, object_mask, timestamp)
# -> texture coordinates, validity, optional object-frame points and pose, lost flag, diagnostics
```

Each method owns its persistent state. Methods return texture coordinates rather than texture pixels; a shared stage does texture lookup, shading and compositing, so sampling and shading are identical across methods, and the metrics read the coordinates directly. `controls` is the only way a method receives privileged inputs such as true depth or geometry; it is empty by default, and runs that use it are reported as controls. Experiment 2 works on still images with controlled poses and does not use this per-frame interface. Reuse the existing loader and timing ideas, but measure rendering and real background computation in integrated runs. Record source timestamps, update availability times, and display times. Report startup separately and include source-to-display age, not just inference duration. Preserve native frame order; if replay speed is assumed, document it.

Use a small development set for thresholds and a separate fixed evaluation set. Report multiple runs for latency and freeze hardware, precision, image resolution, and resource-sharing policy. Do not infer a wrapping improvement from mask J&F alone.

## Suggested execution order and write-up

Build the shared infrastructure first: intrinsics, renderer, synthetic scenes, metrics, and ground-truth landmarks for the first evaluation batch. Then run Experiments 1-3 to establish the 2D baseline, isolate geometry, and build a low-cost 3D tracker. Experiment 4 tests whether fresh depth is worthwhile. Add keyframe memory in Experiment 5, then run the explicit bundle-adjustment comparison in Experiment 6. Experiment 8 can start once Experiment 3 tracks reliably. Experiment 7 explores the clothing direction, and Experiment 9 is exploratory and can run at any point. This order is practical, not binding.

For each experiment, report the hypothesis, controlled variables, implementation, quality/latency measurements, failure examples, and decision. Keep planned work, implemented methods, and measured results clearly distinguished. A simpler method winning is a useful result.

For related work, [Layered Neural Atlases](https://layered-neural-atlases.github.io/) already supports object texture edits with per-video optimization. The project's intended distinction is causal processing with bounded latency, text-based object selection, and no per-video training. Establish that distinction through measured behavior rather than assuming any particular geometry method is necessary.

## Decision log

Record decisions here as results arrive, with the date, the evidence (run IDs or output folders), and the alternatives rejected. `PROPOSAL.md` is the checkpoint record and is not updated from here; where this log reaches a different conclusion, note it in the entry so the write-up uses the measured result.

| # | Question | Starting assumption | Evidence that decides it | Status |
| --- | --- | --- | --- | --- |
| 1 | Default pose estimator: PnP against a fixed shape, or depth-centric similarity ICP? | This plan tries PnP first (Experiment 3). `PROPOSAL.md` decision A.2 #3 chose depth-centric ICP and kept flow + PnP as a fallback. | Measured 2026-12-01 (`runs/exp4/manifest_offline_20261201-195351.json`; [results/exp4.md](results/exp4.md)). Q23 selected colored as the best rigid estimator by median symmetry-aware rotation p95: 29.86° vs 30.06° for p2p and 40.04° for p2plane across the same 23 dense-pose clips; colored median lost fraction was 0.750 with two worst-case-lost clips. The reused PnP baseline's ordinary rotation p95 was 19.07° after the same 180° penalty for one non-finite pose row (22 finite rows), with median lost fraction 0; this is not symmetry-adjusted. The Exp3 artifact predates axis-pose logging, so PnP twist/swing are unavailable. On `synthetic/cylinder_turntable_seed0`, colored ICP had 22.67° twist / 12.49° swing p95 and 50% lost (`20261201-191410-4d681c`); matched PnP had 6.17° ordinary rotation p95 and no loss (`20261130-220340-30dc23`). | Open — evidence added, pending team review |
| 2 | Is fresh per-frame depth worth its cost and jitter? | Unknown | Measured 2026-12-01 (`runs/exp4/manifest_offline_20261201-195351.json`; [results/exp4.md](results/exp4.md)). With colored + projection, paired fixed-to-refreshed medians were stability −0.000006 (27), slip −0.0090 tiles (27), rendered coverage −0.050 (29), dense-GT coverage −0.046 (23), and lost-fraction change 0 (29). With colored + triplanar, refresh changed rendered coverage +0.0302 (29), dense-GT coverage +0.0291 (23), and slip +0.0702 tiles (27). The pose trajectories varied even though geometry/mapping only selects the render path after registration: 7/21 projection and 6/21 triplanar pairs with finite rotation p95 changed by >1°, maximum absolute changes 34.18° / 34.29°. A common-pose render comparison was not run, so refresh deltas are paired run outcomes, not isolated geometry effects. Projection fixed/refreshed on `synthetic/asymmetric_turntable_seed0` (`20261201-191926-780821` / `20261201-195821-e2e9df`) changed stability 0.0377→0.1087 and coverage 0.374→0.122; loss was 0.544 in both. For metric-minus-relative DA-V2, paired medians were +4.11° pose p95, +0.078 loss, +0.0202 slip tiles, and −0.135 dense-GT coverage; stability changed −0.00044. This cross-model difference did not establish temporal jitter; VDA was not run. | Open — evidence added, pending team review |
| 3 | Is a scale filter (the Kalman filter in `PROPOSAL.md` A.5) needed? | Needed only if per-frame depth stays in the pose loop | Measured 2026-12-01 (`runs/exp4/manifest_offline_20261201-195351.json`; [results/exp4.md](results/exp4.md)). On 21/23 dense-pose clips with finite rotation and translation, `sim_p2p` vs `sim_p2p_kalman` median rotation p95 was 23.12° / 23.38° and translation fraction 0.422 / 0.516; median lost fraction over 23 was 0.917 / 0.867. Swing p95 was measurable on four of five symmetry-axis clips (7.23° / 6.80°). For registered frames only (`t > 0`; frame 0 has identity scale 1.0 and no ICP), the 19 common runs with at least two non-lost scale samples had median paired within-run scale SD change (Kalman − unfiltered) +0.0115. Same-input SD medians were 0.0624 / 0.0449; the filtered aggregate has 25 runs and median SD 0.0413. Descriptive all-run median scale was 0.975 / 0.931 and median absolute deviation from 1 was 0.0255 / 0.0687; these unpaired summaries do not show per-input smoothing. Example cylinder runs: p2p `20261201-191325-c23c22`, similarity p2p `20261201-191422-046ccb`, and Kalman `20261201-191429-a842c9`. | Open — evidence added, pending team review |
| 4 | Intrinsics source for public clips | First-frame estimate (see "Camera intrinsics") | Experiment 3's focal-length perturbation control. Measured 2026-12-01 (`runs/exp3/manifest_20261130-224658.json`; [results/exp3.md](results/exp3.md)). The ±20% focal control covers one clip per dataset (n=1 each), so it is indicative only. It used PnP with Depth Pro, with depth rescaled to the perturbed `K`; no frames were lost. Median slip changed −6.0% / +3.3% on `synthetic/cylinder_turntable_seed1` (0.0124 → 0.01166 / 0.01281 tiles; runs `20261130-225439-7797c5`, `-225830-fa0adb`, `-225839-40cc8e`). It changed −4.0% / +0.4% on `ycbv/000049_000003@159-559` (0.02772 → 0.02662 / 0.02783; `20261130-232319-15668e`, `-233054-12ce0e`, `-233132-a10f52`). It changed −23.6% / +20.8% on `davis/car-roundabout` around the Depth Pro estimate (0.07226 → 0.0552 / 0.08727; `20261201-001711-779bb0`, `-001742-f139e4`, `-001749-c9a90c`). Rotation p95 went from 5.436° to 7.512° / 4.44° on the cylinder (×0.8 / ×1.2), and rose from 1.321° to 3.637° / 3.69° on YCB-V. Across all evaluation clips with a known camera, Depth Pro's first-frame focal was 1.53–3.32× the dataset focal on synthetic clips (far outside ±20%), 0.77–0.89× on YCB-V and 0.79–1.13× on Kubric (mostly within about ±20%). Median slip with Depth Pro depth by `K` (dataset / estimated / 60° guess) was 0.0101 / 0.014 / 0.0102 (synthetic, 14 clips), 0.0684 / 0.0646 / 0.0663 (YCB-V, 3) and 0.0474 / 0.0527 / 0.0562 (Kubric, 10). | Open — evidence added, pending team review |
| 5 | Renderer | Open3D CPU ray casting (`RaycastingScene`); PyTorch z-buffer or moderngl if too slow. Revised 2026-11-29 from "portable NumPy/PyTorch z-buffer first" once the Mac became the only target (row 9) | R20 integrated PnP control at 640×480 (74,962 faces, 30 frames): Open3D raycast p50 11.44 ms, total method update p50 21.70 ms. `runs/exp3/synthetic__cylinder_turntable_seed0/pnp/20261130-214442-c30819`. A repeat gate run, `20261130-215551-f0008e`, gave raycast p50 11.10 ms and update p50 21.34 ms. Exp 3 evaluation matrix (`runs/exp3/manifest_20261130-224658.json`; [results/exp3.md](results/exp3.md)): over 228 non-control runs with a rendered frame, the median per-run Open3D raycast p50 was 11.1 ms (range 1.76–45.2 ms). By dataset, it was 2.28 ms for Kubric (256×256, median 9,600 faces), 12.4 ms for synthetic (640×480, 91,320 faces), 8.73 ms for YCB-V (640×480, 40,346 faces), 10.8 ms for TMT (800×600, 12,604 faces), 12.3 ms for DAVIS (854×480, 17,990 faces) and 37.3 ms for POT-280 (1280×720, 197,376 faces). Replay (wrapping only, cached masks, 3 repeats, CPU; overnight pass plus `manifest_20261201-082447.json`) covered 135 non-control evaluation runs with no lost frames, excluding focal-perturbed and pseudo-label runs. They had a median of 41.8 fps and p95 latency 26.1 ms (max 64.7 ms); raycast p50 was 12.2 ms against update p50 22.8 ms. Caveat (ruling R26): most of this replay evidence comes from the overnight pass, which wrote no manifest and was not verified idle. | Open — evidence added, pending team review |
| 6 | Segmentation on every frame, or model-rendered masks with occasional segmentation? | Every frame | Experiment 8 | Open |
| 7 | Synthetic test scenes | Used, as the only source of dense ground truth. `PROPOSAL.md` decision A.2 #2 removed synthetic scenes, but that concerned a single procedural test image, not evaluation ground truth | Decided 2026-11-29 in planning | Decided |
| 8 | Ground truth for real clips | Existing labels, synthetic data and validated pseudo-labels instead of manual clicking (see "Ground-truth sources"); manual annotation optional | Decided 2026-11-29 in planning; revisit if TAP-Vid leaves too few on-target tracks | Decided |
| 9 | Target hardware | Apple-silicon Mac only, including the live demo; no GPU-node work in current scope. `PROPOSAL.md` planned GPU-node benchmarks | Decided 2026-11-29 by the team | Decided |
| 10 | Controlled recordings (`stationary_lighting`, `cloth_gentle_bend`, `rigid_turn_return`, `rigid_occlude_return`) | Not made. Experiments rely on synthetic stand-ins and public clips; conclusions about real return-to-view, lighting and cloth rest on the closest public clips | Decided 2026-11-29 by the team | Decided |
