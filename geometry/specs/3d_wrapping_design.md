# Build design: 3D texture-wrapping layer

Written 2026-11-29. Status: approved by the user on 2026-11-29 (§6.8 and §8.4–§8.9 approved the same day, with the team relying on synthetic scenes and public clips; no controlled recordings). No code exists yet.

This is the single build spec for the wrapping layer: the shared infrastructure and every experiment. It covers **how the code is built**. It does not restate:

- what each experiment tests, how metrics are defined, what counts as ground truth, or the decision log: see the [experiment plan](../3d_wrapping_plan.md), cited below as "plan §<section>";
- which clips, targets, masks and ground-truth sources each experiment uses, or the development/evaluation split: see the [clip guide](../evaluation_clips.md), cited below as "clips §<section>".

If this spec ever disagrees with either of them, they win, and this spec should be fixed. `PROPOSAL.md` is the checkpoint record and is not edited.

## 1. Intent and scope

The wrapping layer needs shared pieces so the plan's experiments compare methods on equal terms: intrinsics, a renderer, synthetic scenes, ground-truth adapters, metrics, a common interface, and runners. Implementation is done agentically, and scope is not cut for time.

**Designed:**

- the shared infrastructure (§4–§7), with the additions Experiments 4–9 need (§6.8);
- Experiments 1–3 (§8.1–§8.3);
- Experiments 4–9 (§8.4–§8.9).

**Not in scope:**

- Changing `src/`, `realtime_tracking/` or `PROPOSAL.md`. Reading and importing from them is fine.
- Recording new clips. The team relies on synthetic scenes and public clips (plan decision-log row 10). The loaders and calibration still accept recordings if that changes.
- GPU-node work (plan decision-log row 9). Experiment 9 records Mac infeasibility as a result.

In Experiments 1–7, masks are cached, so timings cover the wrapping layer only. Experiment 8 runs segmentation live.

**Anti-goals.** These would count as failure even if the code runs:

- a method receiving privileged inputs outside `controls`;
- methods differing in placement, sampling or shading;
- a silent fallback (a lost track, a guessed `K`, a missing model) that isn't logged;
- pseudo-labels reported without their strength.

## 2. Constraints

- **Hardware:** Apple-silicon Mac (M3 Pro, 18 GB), PyTorch MPS with `PYTORCH_ENABLE_MPS_FALLBACK=1`. Large models run in 16-bit where supported, because layer 1 found 32-bit SAM 3 swapping on this machine.
- **Python 3.12.** This checkout has no `.venv`, and Homebrew's default `python3` is 3.13, so the environment step installs 3.12 (for example with `brew install python@3.12` or `uv`). Open3D 0.20.0 ships a `cp312-macosx_11_0_arm64` wheel (checked on PyPI, 2026-11-29). OpenCV is pinned to layer 1's 5.1.0.95.
- **Causality:** a method's `update` sees only current and past frames. Ground-truth adapters are not methods and may read whole clips offline.
- **Original frames only:** all motion is computed on original frames (plan §Experiment 1).
- **Git:** the user commits on request only. `geometry/data/`, `geometry/runs/` and caches are gitignored. Annotation JSON is meant to be committed.
- **Downloads:** every model and dataset download is named in the implementation plan with its URL and size, for approval. CoTracker3 comes from the official repository at a pinned commit.

## 3. Approaches and decisions

**Renderer.** Decided by Claude after the Mac-only decision (plan decision-log row 5); the user may override.

| Approach | Trade-off | Outcome |
| --- | --- | --- |
| A. Own PyTorch z-buffer rasterizer | Portable to CPU, MPS and CUDA. About 300 lines to write and test; possible MPS op gaps | Fallback |
| **B. Open3D `RaycastingScene` (Embree, CPU)** | Exact hits, triangle ids, barycentrics and normals with little code. Open3D is needed for Experiment 4's ICP anyway. CPU only | **Chosen** |
| C. moderngl / OpenGL offscreen | Fastest. Needs an OpenGL context (deprecated on macOS) and shader code that's hard to unit-test | Deferred until timing shows rendering is the bottleneck |

**Ground truth.** Decided by the user: existing labels plus synthetic data plus validated pseudo-labels, with manual clicking optional (plan §Ground-truth sources, decision-log row 8).

**Code location.** Decided by Claude: a self-contained `geometry/` folder like `realtime_tracking/`, rather than PROPOSAL A.8's `src/` modules, which would mix the experiment harness into the single-image pipeline.

## 4. Layout and conventions

```
geometry/
  3d_wrapping_plan.md  evaluation_clips.md     # sources of truth for what and which
  specs/3d_wrapping_design.md                  # this file
  plans/                                       # implementation plans
  README.md  requirements.txt  .gitignore
  wrap3d/
    camera.py        # Intrinsics, project/unproject, pose utilities
    intrinsics.py    # calibration, Depth Pro estimate, 60° guess, provenance
    depth.py         # Depth Pro, Depth Anything V2 (relative + metric small)
    mesh.py          # depth-grid mesh, primitives, primitive fitting
    render.py        # Renderer protocol + Open3D implementation
    texture.py       # placement, lookup, triplanar, shading, compositing, diagnostic textures
    features.py      # shared LK feature tracker (Exp 1, Exp 3, later experiments)
    data/            # clip.py, davis.py, tapvid.py, tmt.py, pot280.py, ycbv.py, kubric.py, synthetic.py, video.py, masks.py
    synthetic/       # scene configs, trajectories, generator
    groundtruth/     # landmark schema + adapters
    metrics/         # one module per plan metric
    methods/         # base.py + one module per method
    exp2/            # still-image harness
    runner/          # offline runner, replay clock, run logging, reports, videos
  scripts/           # download_*, make_synthetic, cache_masks, build_landmarks, run_exp*, report
  annotations/       # landmark JSON (committed)
  results/           # report tables (committed on request)
  tests/
  data/  runs/       # gitignored
```

DAVIS frames are read in place from layer 1's download directory (`realtime_tracking/data/ref_davis17`). That directory is not modified.

**Conventions:**

- **Camera axes:** OpenCV (PROPOSAL A.3): x right, y down, z forward.
- **Pixel coordinates:** integer pixel coordinates are pixel centers.
- **Pose:** `T_cam_obj` (4×4) maps object-frame points into the current camera frame. For methods that build their own model, the object frame is the initialization camera frame (`O = C_0`).
- **Depth:** `Z` is measured along the optical axis.
- **Texture coordinates:** follow plan §Texture placement. The code holds them as `Placement(anchor, tile_px, repeats=4)`.

## 5. Interfaces

### 5.1 Method interface

This is plan §Shared evaluation and implementation, in code:

```python
@dataclass
class InitData:
    frame: np.ndarray            # H×W×3 uint8, original
    mask: np.ndarray             # H×W bool
    timestamp: float
    K: Intrinsics | None         # None only for methods with needs_K = False
    placement: Placement
    controls: dict               # privileged inputs, e.g. {"gt_depth": ..., "gt_mesh": ...}; empty by default

@dataclass
class WrapOutput:
    uv: np.ndarray               # H×W×2 float32, unwrapped; NaN where invalid
    valid: np.ndarray            # H×W bool, subset of the input mask
    obj_xyz: np.ndarray | None   # H×W×3 (3D methods)
    normals_obj: np.ndarray | None
    pose: np.ndarray | None      # 4×4 T_cam_obj (3D methods)
    lost: bool
    diagnostics: dict            # inliers, reprojection error, track count, timings_ms{...}

class WrapMethod(Protocol):
    name: str
    needs_K: bool
    def initialize(self, init: InitData) -> None: ...
    def update(self, frame, mask, timestamp) -> WrapOutput: ...
```

The run log records every key used in `controls`, and the report labels those runs as controls.

### 5.2 Renderer

```python
class Renderer(Protocol):
    def render(self, mesh: Mesh, T_cam_obj, K: Intrinsics, attributes=None) -> RenderOutput: ...

# RenderOutput: hit, depth (Z, NaN where none), obj_xyz, normal_obj, normal_cam (toward camera),
#               tri_id (-1 where none), bary (H×W×2), attrs (interpolated per-vertex attributes)
```

`Open3DRaycastRenderer` behaves as follows:

- **Scene cache.** It caches one `RaycastingScene` per mesh identity, so a fixed model isn't rebuilt each frame.
- **Rays.** It moves rays into the object frame rather than moving the mesh. Each ray's direction is `K⁻¹[u, v, 1]`, which has `z = 1` in the camera frame, so the hit distance `t` equals `Z`.
- **Exact positions.** Object-frame points come from barycentric interpolation of the vertices, for exactness.
- **Anti-aliasing.** Synthetic RGB renders at 2× and is box-downsampled. Ground-truth maps are sampled once at pixel centers.
- **Timing.** It logs its own time per call. The guide is about 30 ms at 640×480 for 50k triangles. A much slower result is evidence for decision-log row 5, not a blocker.

### 5.3 Shared texture stage (`texture.py`)

- **`lookup(texture, uv)`:** bilinear sampling, with wrap-around applied to unwrapped coordinates. It always samples the source texture, never a re-warped output.
- **`triplanar(texture, xyz_over_λ, normals, k=4)`:** PROPOSAL A.4 step 4.
- **`shade`:** `color × (Y / mean_mask(Y))^γ` with `γ = 1`, the same formula as `src/image_pipeline.py`. It stays fixed during geometry comparisons.
- **`composite`:** replaces valid in-mask pixels only and asserts that every other pixel is byte-identical.
- **Diagnostic textures:** a numbered grid and a checkerboard are generated in code. Presentation uses `data/textures/procedural_orange_peel.png`.
- **Video overlays:** invalid in-mask pixels are hatched in diagnostic videos and left original in presentation videos.

### 5.4 Clips

```python
@dataclass
class Clip:
    id: str                               # "davis/car-shadow", "synthetic/cylinder_turntable_seed0", ...
    frames: Sequence[np.ndarray]          # lazy, original RGB
    timestamps: np.ndarray                # native fps if known, else 30 fps replay (logged)
    K: Intrinsics | None
    masks: dict[str, Sequence[np.ndarray]]    # "gt", "edgetam_cached", "quad_from_corners", ...
    landmarks: dict[str, LandmarkSet]         # by source
    dense_gt: DenseGT | None              # uv_ref, obj_xyz, depth, T_cam_obj, visibility per frame
    meta: dict                            # source URL, sha256 of frames, frame range, target instance id, resolution, licence
```

| Reader | Source and notes |
| --- | --- |
| `davis` | Layer 1's directory. Instance ids are confirmed by overlay (clips §DAVIS) |
| `tapvid` | `tapvid_davis.pkl`. Attaches landmarks to the matching DAVIS clip after the convention check |
| `tmt` | Raw image sequence and ground-truth corner files from the download pages, not the preview AVIs |
| `pot280` | V06 frames and the official annotation zip, honouring the release's flags |
| `ycbv` | BOP: `scene_camera.json` (`cam_K` per frame), `scene_gt.json` (`cam_R_m2c`, `cam_t_m2c` in mm), `rgb/`, `depth/`, `mask_visib/`, `models/*.ply` |
| `kubric` | Our converted `npz` |
| `synthetic` | Our generator |
| `video` | Generic file or folder, for future recordings |

**`scripts/cache_masks.py`** produces `edgetam_cached` masks. It imports layer 1's `Sam3Detector` and `EdgeTamTracker` read-only and runs mode B offline over every frame. The prompts come from clips §DAVIS and §TMT. Overlays are saved for checking.

## 6. Infrastructure components

### 6.1 Intrinsics (`intrinsics.py`)

These are the sources from plan §Camera intrinsics.

`Intrinsics(fx, fy, cx, cy, width, height, dist, source, note)`, where `source` is one of `calibrated:<camera>`, `dataset`, `estimated:depthpro@frame<k>`, or `guess:hfov60`.

- **Resizing:** `scale_to(w, h)`.
- **Storage:** JSON at `data/calib/<camera>.json`.
- **Focal control:** `perturb(scale)` produces the ±20% condition.
- **Calibration:** `scripts/calibrate.py` runs OpenCV `calibrateCamera` from a folder or video. It is built now but unused until recordings exist.
- **`estimate_from_first_frame`:**
  - It uses `DepthProForDepthEstimation` with `apple/DepthPro-hf`. Post-processing returns `focal_length` and `field_of_view`.
  - The FOV head may need `use_fov_model=True`, depending on the transformers version. The plan verifies this.
  - Results are cached per clip in `data/cache/intrinsics/<clip>.json`.
  - MoGe is the fallback, installed only if Depth Pro fails on the Mac (memory or ops).

### 6.2 Depth (`depth.py`)

- **Models:**
  - Depth Pro (metric, with focal length).
  - Depth Anything V2 Small relative (`depth-anything/Depth-Anything-V2-Small-hf`, as `src/` uses).
  - Depth Anything V2 Metric Small, indoor and outdoor. The Hub ids are verified in the plan.
- **Output:** each call returns the depth map and a type tag (`metric_Z` or `relative_inverse`).
- **Device:** each model runs in fp16 on MPS where it works, with a CPU fallback.
- **Focal consistency:** depth is rescaled by `f_run / f_model`, the rule in plan §Camera intrinsics. The plan's verification task confirms from Depth Pro's post-processing code that its output scales linearly with focal length. If it doesn't, Depth Pro is rerun with the focal passed in (if the API allows), and the cache key becomes clip + focal.
- **Relative depth:** never used as `Z` without an explicitly named conversion, such as an oracle fit to true depth.
- **Caching:** depth is cached per clip and frame.

### 6.3 Meshes (`mesh.py`)

- **`mesh_from_depth(depth, mask, K, erode_px=1, max_rel_jump=0.05, stride=1)`:**
  - Unprojects the pixels of a 1 px-eroded mask, so the render covers the mask rim. Feature selection uses PROPOSAL A.7's heavier erosion.
  - Connects 2×2 neighbours into two triangles. It drops triangles with a vertex outside the mask, or whose relative depth spread exceeds `max_rel_jump`.
  - Uses `stride` to keep meshes near 50k triangles.
- **Primitives:**
  - plane;
  - cylinder;
  - an asymmetric curved object: an ellipsoid with an off-axis bump and one flattened side, so it has no symmetry axis.

  Each carries an analytic `uv_mesh` vertex attribute.
- **Fits:**
  - plane: SVD + RANSAC;
  - cylinder: RANSAC on axis and radius, then a least-squares polish;
  - ellipsoid: algebraic least squares with a positive-definite check.

  Each fit is clipped to the extent of the observed points.

### 6.4 Synthetic scenes (`synthetic/`)

These are the scenes listed in plan §Synthetic scenes. Each scene is generated from a config (shape, trajectory, lighting, materials, seed) and written to `data/synthetic/<scene>/`:

- `rgb/`: Lambert + ambient shading from a fixed light (moving for the `lighting` trajectory), optional noise σ = 2/255.
- `replacement/`: the same render with the replacement texture via `uv_mesh`, as a visual reference only.
- `mask/`.
- `gt.npz`: `depth`, `obj_xyz`, `uv_ref` (NaN where not visible at frame 0), `uv_mesh`, `T_cam_obj`, `visibility`.
- `K.json`, `scene.json`.

**Defaults:** 640×480, `fx = fy = 600`, principal point at the image center, 90 frames at 30 fps, and a static textured background plane.

**Trajectories:**

| Name | Motion |
| --- | --- |
| `translate` | Lateral and depth translation |
| `turntable` | 0→60° |
| `turn_return` | 0→60°→0° |
| `tilt` | Plane only, ±40° |
| `cam_rot_center` | Camera rotates about its own optical center |
| `lighting` | Static object and camera, light sweeping |

**Materials:** one textured original, one low-texture original, and replacement textures. Evaluation scenes use different seeds and materials from development scenes (clips §First evaluation batch).

### 6.5 Ground-truth adapters (`groundtruth/`)

These implement plan §Ground-truth sources.

**Landmark JSON:** `geometry/annotations/<clip id, "/"→"__">/<source>.json`.

```json
{
  "clip_id": "davis/car-shadow",
  "clip_identity": {"frames_sha256": "...", "frame_count": 40, "resolution": [854, 480]},
  "source": "tapvid | tmt_corners | pot_corners | synthetic | ycbv_render | kubric | cotracker3_pseudo | human",
  "strength": "exact | human | human_flow_assisted | pseudo",
  "annotator": "...",
  "target": {"instance_id": 1, "mask_source": "gt"},
  "frames": [0, 1, 2],
  "landmarks": [{"id": 0, "first_frame": 0, "track": [[x, y, "visible|occluded|out_of_frame"], ...]}],
  "notes": "...",
  "pseudo_label_error_px": {"median": null, "p95": null}
}
```

**`tapvid`:**

- Load the pickle and overlay its points on its own 256×256 frames and on our 480p frames. Rescale only after the overlay confirms the convention. The overlay PNG is kept as evidence.
- Keep tracks whose first visible point lies inside the target's true mask eroded by 3 px.
- Write the per-clip track count into `notes`. The weak-clip flag uses fewer than 5 tracks.

**`corners` (TMT, POT):**

- Parse the corner files, keeping POT's interpolation and occlusion flags.
- For planar targets, add a 4×4 interior grid through each frame's corner homography. For the mug, use corners only.

**`mesh_projection` (synthetic, YCB-V, Kubric):**

- Farthest-point sample about 30 vertices on the surface visible at frame 0.
- Project them with the true pose. A point is visible if it passes a depth test against the true rendered depth (1% tolerance) and lies within the frame.
- Also store the full dense ground truth.

**`cotracker3`:**

- Load the official repository at a pinned commit through `torch.hub`, in offline mode, on MPS or else CPU.
- **Validation:** first run with TAP-Vid's own query points on the five DAVIS clips. Store the median and p95 error.
- **Labelling:** seed 30 `goodFeaturesToTrack` points in the eroded initial mask, with spacing. Run forward, then reverse from the last frame. Keep tracks that return within 2 px.
- **Use:** CoTracker3 is never a component of any method.

**Manual click tool (optional):**

- A matplotlib window. Keys mark visible, occluded or out of frame. Frames are stepped every 5.
- Tracks can be pre-filled from CoTracker3 for confirmation.
- Output is the same JSON with `source: human`.

**Review aid:** per-landmark contact sheets (crops across frames), for a person or agent to spot bad tracks. Flags are recorded in `notes` and never edit tracks silently.

### 6.6 Metrics (`metrics/`)

One module per metric in plan §Metric definitions, each a pure function of method outputs and ground truth. Implementation choices:

- **Slip:** bilinear, NaN-aware sampling of the method's uv at landmark positions.
- **Image-space slip:** find where the method's uv map equals `c_j` using the nearest pixel by uv distance within a 40 px window of the true position.
- **Distortion:** a central-difference Jacobian over in-mask pixels whose 4 neighbours are all valid. Anisotropy is `σ₁/σ₂` of the method divided by `σ₁/σ₂` of ground truth.
- **Coverage and `coverage_gt`:** `gt_defined` is where `uv_ref` is finite.
- **Pose error:** relative-motion form with logged `s`.
- **Texture jumps:** threshold 0.05 tiles, stored in each run's config.
- **Held-out reprojection:** reported from the method's diagnostics, labelled as a diagnostic.
- **Preservation:** a count of changed out-of-mask pixels.
- **Timing:** per-stage `timings_ms` from diagnostics, plus runner-measured `update`, render and composite times. Startup (model loads, `initialize`) is separate.

### 6.7 Runners and reporting (`runner/`)

**Offline runner:**

- Loads a clip and selects its mask and landmark sources from the clip guide's table.
- Initializes on frame 0, calls `update` on every frame in native order, runs the shared texture stage, and computes metrics.
- Writes to `runs/<exp>/<clip>/<method>/<run_id>/`:
  - `run.json`: config, git commit and dirty flag, package versions, device, `K` and its source, mask source, landmark source and strength, controls, seed;
  - `per_frame.jsonl`;
  - `metrics.json`;
  - `grid.mp4` and `material.mp4`;
  - `failures/` with the worst frames by slip.

**Replay runner (`replay.py`):**

- Reimplements layer 1's clock: 30 fps arrivals; a method takes the newest arrived frame when it's free; latency is finish minus arrival; startup is reported separately.
- Output is labelled "wrapping only, cached masks".
- The docstring credits `realtime_tracking/tracking/evaluate.py`.
- Timing runs are repeated 3 times and the median is reported, with resolution, precision and device logged.

**Reports:** `scripts/report.py` aggregates `metrics.json` files into per-experiment markdown tables in `geometry/results/`. Each row shows landmark strength and controls, and cells stay empty for runs not done.

**Decision log:** evidence for rows 1–6 is added to the plan's decision log as results arrive.

### 6.8 Additions for Experiments 4–9

These extend §5–§6 without changing what Experiments 1–3 rely on.

**Interface extensions (§5.1):**

- **Optional mask.** `update(frame, mask: np.ndarray | None, timestamp)`. Only methods with `supports_maskless = True` (Experiment 8) may receive `None`; the runner never passes `None` to others.
- **New `WrapOutput` fields:**
  - `silhouette: np.ndarray | None`: the rendered model's coverage before intersecting with any mask.
  - `coord_kind: Literal["uv", "obj"] = "uv"`: which coordinate the slip metric reads. `"obj"` means `obj_xyz / λ`, per plan §Texture placement, for triplanar and extended-model methods.
  - `events: list[str]`: for example `"keyframe_added"`, `"relocalized"`, `"async_integrated:<job>@<src_frame>"`, `"segmentation_called"`.
- **Logging.** The runner records `events` per frame and uses them for the update-discontinuity and compute-budget metrics.

**Model meshes carry their coordinates.** Any mesh a method builds as its persistent model stores a per-vertex `uv_ref` attribute, computed once when the vertex is created. The renderer interpolates that attribute instead of re-projecting current vertex positions. Moving vertices (bundle adjustment, deformation) therefore never moves the texture origin (plan §Experiment 6). Experiment 3's `pnp` already satisfies this, because its mesh is never moved.

**Synthetic generator additions (`synthetic/`):**

| Name | Motion |
| --- | --- |
| `turn_away_return` | 0→150°→0°, 300 frames |
| `occlude_return` | An opaque textured card sweeps in front of the object: partial, then complete, then clear; 300 frames. Writes the visible mask and the unoccluded silhouette separately |
| `bend` | A 0.3 × 0.2 m sheet bending with a time-varying curvature of up to 1/0.15 m⁻¹ |
| `fold` | A sheet folding along a line until it self-occludes |
| `*_long` | Any trajectory at 300 frames |

- **Deforming scenes** store per-frame vertex positions. Their dense `uv_ref` is the interpolated per-vertex frame-0 coordinate, so it stays exact under deformation.
- **Occluded scenes** store `occluder_mask` per frame.

**New modules:**

- `pointcloud.py`:
  - `masked_cloud(depth, mask, K, erode_px, grad_thresh)`: unproject, drop pixels whose depth gradient exceeds `grad_thresh` times the median, and keep colors.
  - `voxel_downsample(cloud, voxel)`, with a target of 2k–8k points.
  - `normals(cloud, radius)`: Open3D `estimate_normals`, oriented toward the camera.
- `registration.py`:
  - Open3D wrappers: point-to-point rigid, point-to-plane rigid, point-to-point with scaling, and `registration_colored_icp`.
  - A NumPy `umeyama(src, dst, with_scale)` for tests and for re-solving the rigid pose at a fixed scale (PROPOSAL A.6).
  - `RegResult(T, scale, fitness, rmse, overlap, correspondences, ms)`, where `overlap` is the fraction of source points with a correspondence.
- `depth_align.py`: `fit_inverse_affine(d_fast, Z_ref, mask)`, a Huber IRLS fit of `1/Z ≈ a·d + b` (PROPOSAL A.5 Layer 1), and `fit_scale(Z_fast, Z_ref, mask)`.
- `scale_filter.py`: `ScaleKalman`, PROPOSAL A.5 Layer 4 with A.7 defaults: `σ_drift = 0.01`, `σ_meas = 0.02`, `fit_min = 0.3`, `fit_good = 0.6`, `rmse_good = 1.5 × voxel`, `max_scale_step = 0.10`.
- `keyframes.py`:
  - `Keyframe`: frame index, pose, SIFT descriptors and keypoints inside the mask, landmark ids with object-frame 3D points, and a coverage mask.
  - `KeyframeStore(max_keyframes)`: `add`, `nearest(T_pred)` by rotation angle, `match(descriptors)` with a ratio test at 0.8, and an eviction rule that never evicts keyframe 0.
  - Descriptors are OpenCV SIFT, which lives in main OpenCV.
- `async_worker.py`: background jobs, with two clocks.
  - **Job records.** Each job carries `src_frame`, `src_timestamp`, `src_pose` and a `kind` (`"depth_keyframe"`, `"bundle"`, `"segmentation"`). `poll(now_frame)` returns finished results. The method integrates each result using its source frame's pose, then renders at the current pose. Every job's measured ms counts toward the compute budget, unlike layer 1, which deliberately left background SAM 3 off its clock.
  - **Offline (quality) runs, `DeferredWorker`.** Deterministic, mirroring layer 1's non-realtime rule: a job launched at frame `k` runs immediately but is released at frame `k + ceil(nominal_ms[kind] · fps / 1000)`. `nominal_ms` is the median job time measured in that clip's realtime replay run, or a 5-frame default before one exists. It is logged in `run.json`. Quality results therefore repeat exactly.
  - **Realtime replay, `ThreadWorker`.** One background thread on the same device, with `max_pending = 1`. If concurrent MPS use from two threads proves unstable, the fallback is `InterleavedWorker`, which runs the job on the main thread between frames in slices no larger than one frame interval. Which one ran is logged.
- `runner/realtime.py`: `run_realtime(clip, method, cfg, repeats=3)`, a real wall-clock player for methods with background jobs (Experiments 5, 6 and 8).
  - It sleeps until each frame's arrival time (`(k − 1)/30` s after startup). When the method is free, it hands over the newest frame that has arrived.
  - Background threads run concurrently, so contention is real.
  - It logs arrival, start, finish and display times for every shown frame and every job.
  - The simulated replay runner (§6.7) stays as is for synchronous methods.
- `segmentation.py`: `SegmentationSource` protocol with `CachedMasks`, `LiveEdgeTam` (wrapping layer 1's `EdgeTamTracker`) and `LiveSam3` (wrapping `Sam3Detector`), all imported read-only. Calls return a mask plus measured ms.
- `metrics/` additions, one module each, for the metrics added to plan §Metric definitions: geometry stability, symmetry-axis twist and swing, reappearance and recovery, update discontinuity, compute budget, foldovers, coordinate jitter, mask J&F, occlusion error duration, memory.
  - Twist/swing uses a swing-twist quaternion decomposition.
  - J&F reuses layer 1's `iou` and `boundary_f`, imported read-only from `realtime_tracking/tracking/`.
  - Memory uses `psutil` RSS and `torch.mps.driver_allocated_memory()`, sampled every 100 ms by a monitor thread.

**Isolated model environments.** These models conflict with the main environment or need other Python versions:

- Video Depth Anything, if its requirements conflict;
- DensePose (detectron2 CPU build, Python 3.11 per its macOS instructions);
- CUT3R, VGGT, MASt3R-SLAM.

Each gets its own environment under `geometry/data/envs/<name>` (gitignored). It runs as an offline pre-pass script that writes per-frame outputs and measured per-frame compute times to `data/cache/<model>/<clip>/`. A method in the main environment then reads that cache.

Replay timing for these methods uses the recorded per-frame times, labelled "pre-pass timing, no contention", because they cannot share the process.

## 7. Testing

pytest, written test-first. Tests that need models or downloads are marked `slow`.

- **Camera:** project/unproject round trip; `K` scaling under resize; pose compose and inverse.
- **Renderer:**
  - plane at a known pose: exact depth and `obj_xyz` (relative error < 1e-5);
  - cylinder: hits satisfy the cylinder equation, with correct normals;
  - interpolated attributes match their vertex values;
  - moving the camera and moving the object give identical output.
- **Texture:**
  - the anchor maps to uv (0, 0);
  - lookup is continuous across tile boundaries;
  - composite leaves out-of-mask pixels byte-identical.
- **Metrics:**
  - ground-truth uv gives zero slip, zero distortion and full coverage;
  - a uv offset of 0.25 tiles gives slip 0.25;
  - uv scaled ×2 gives `|log det| = log 4`;
  - all coordinates invalid gives missing fraction 1.
- **Synthetic:**
  - `uv_ref` stays constant for a fixed surface point;
  - the true pose reprojects vertices onto the rendered mask.
- **Adapters (slow):**
  - the TAP-Vid overlay PNG is produced;
  - TMT and POT corner parsing works on a fixture;
  - the YCB-V pose reprojects onto `mask_visib` with IoU > 0.9.
- **Method sanity gates** (not reported results):
  - `homography`, synthetic plane translate and tilt: median slip < 0.02 tiles;
  - `flow`, synthetic translate over 30 frames: < 0.05 tiles;
  - `pnp` with the true-depth control, synthetic turntable: rotation error < 1°, slip < 0.02 tiles.

## 8. Experiments

Each subsection covers how the experiment is built. Its hypothesis, comparisons and decision rule are in the plan, and its clips are in the clip guide.

### 8.1 Experiment 1: 2D tracking

**Shared LK tracker (`features.py`):**

- `goodFeaturesToTrack` inside the eroded mask, with minimum spacing.
- `calcOpticalFlowPyrLK` with a forward-backward check at 1 px.
- A track is dropped when it leaves the current mask.
- Parameters are tuned on the development clips, then frozen.

**Methods.** All have `needs_K = False`.

- **`bbox`.** Layer 1's bounding-box compositor, expressed as a uv map: the current mask's bbox spans a fixed number of tiles. This is the naive baseline.
- **`homography`.**
  - Frame-to-frame RANSAC `H_{t-1→t}` from LK tracks, composed into `H_{0→t}`; `uv_t(p) = uv_0(H_{0→t}⁻¹ p)`.
  - When live tracks fall below 50% of the initial count, features are re-detected in the mask, and the new ones get frame-0 positions through `H_{0→t}⁻¹`.
  - A pixel is valid where the mapped point lands inside the initial mask.
- **`mesh2d`.**
  - Scipy Delaunay triangulation of the frame-0 features. Vertices follow LK tracks.
  - Per-pixel uv by barycentric interpolation, using a small vectorized 2D rasterizer.
  - A triangle is invalid if any vertex track is lost or the triangle flips (signed area).
  - The topology is fixed, so coverage loss is measured rather than hidden.
- **`flow`.**
  - DIS flow (OpenCV, MEDIUM) computed `t→t-1`; `uv_t(p) = uv_{t-1}(p + flow(p))`, bilinear on unwrapped coordinates.
  - A pixel is valid if it is in the current mask, its source pixel was valid, and its forward-backward error is below 1 px + 5% of the flow magnitude.
  - Newly exposed pixels are invalid.
  - Farneback is a variant.

### 8.2 Experiment 2: geometry and mapping, tracking held out

**Harness (`exp2/`).** No per-frame interface. For each clip, an initialization frame 0 and evaluation frames `k`:

1. Build each geometry option from frame 0.
2. Apply the scale alignment from plan §Experiment 2. `s` is logged, and the raw-scale secondary row skips this step.
3. Render at `ΔT_k · T_0`, using the true relative pose.
4. Compute uv by each mapping. Under projection mapping, apply the frame-0 visibility rule (plan §Texture placement), implemented as a depth test against the geometry's own frame-0 render with 1% tolerance.
5. Score against ground truth.

**Geometry options:**

1. plane fit;
2. cylinder fit;
3. ellipsoid fit, with all three fits made on the Depth Pro cloud;
4. Depth Pro mesh;
5. DA-V2 Metric Small mesh;
6. DA-V2 relative with an oracle affine-inverse fit to true depth (a control);
7. true mesh (a control).

**Mappings:**

- projection;
- triplanar with fixed origin and `λ`.

**Targets:**

- uv and replacement-image targets as defined in plan §Experiment 2. The replacement target is the shared `lookup` + `shade` on the true coordinates for each mapping, on the same original frame.
- Triplanar's true inputs are the true `obj_xyz` in `C_0` and normals, with `λ` taken from the true cloud.
- Pixels without a true coordinate are excluded and counted.

**Pose sets:**

- Synthetic: rotations of 5°, 15°, 30° and 45°, plus two translations.
- YCB-V: frames at similar rotation offsets.
- DAVIS: novel-view panels with each geometry rotated ±15° and ±30° about its centroid's vertical camera axis.

**Outputs:** per-option metrics, numbered-grid panels, and side-by-side contact sheets.

### 8.3 Experiment 3: shape once, PnP pose

**Method `pnp`** (`needs_K = True`).

**`initialize`:**

- **Depth source:** Depth Pro by default; alternatives are DA-V2 Metric Small, or the controls `gt_depth` (synthetic, YCB-V sensor depth) and `gt_mesh`.
- Rescale depth to the run's `K` (§6.2), then build `mesh_from_depth`.
- Select 100–300 features from the shared tracker in the eroded mask, with 3D points taken from the depth.
- Hold out 20% of the features with a fixed seed, for the held-out reprojection error.

**`update`:**

1. LK-track features from the previous frame.
2. Run `solvePnPRansac` (SQPnP, 3 px threshold, previous pose as the initial guess) on the non-held-out features.
3. Run `solvePnPRefineLM` on the inliers.
4. Declare the frame **lost** if inliers < 15, the inlier ratio < 0.3, or the median inlier reprojection error > 4 px. A lost frame gives all-invalid output and is counted, and the last good pose stays as the next guess.
5. When live tracks fall below 50%, re-detect features in the current mask. Their 3D points come from ray-casting the fixed surface at the current pose, and they are accepted only while the pose isn't lost.
6. Render the fixed surface at the pose and take uv from `obj_xyz` (plan §Texture placement). A pixel is valid where there is a render hit, it is inside the current mask, the frame isn't lost, and the point was visible at frame 0.

**Variant `pnp_photometric`:**

- After PnP, run 3–5 Gauss-Newton steps on the 6-DoF pose: Lie-algebra update, Huber loss, a 2-level pyramid, grayscale, no exposure model.
- The residual compares frame-0 object pixels, warped through the fixed surface into frame `t`, with frame `t`.

**Intrinsics conditions:** dataset or calibrated `K`, the Depth Pro estimate, and the 60° guess on every clip. The ±20% perturbation runs on one synthetic clip, one YCB-V clip and DAVIS `car-roundabout`, as evidence for decision-log row 4.

### 8.4 Experiment 4: fresh depth and ICP versus a persistent shape

**Depth per frame** (`depth.py` plus `depth_align.py`). Sources:

- DA-V2 Small relative, mapped into frame-0 units by `fit_inverse_affine` against frame-0 Depth Pro on the eroded mask, fitted once;
- DA-V2 Metric Small, mapped by `fit_scale`;
- Video Depth Anything Small (`vits`) in its streaming mode (`run_streaming.py` behaviour), relative or metric. Run in-process if its requirements fit the main environment, otherwise as a pre-pass (§6.8).

All are rescaled to the run's `K` per §6.2 and cached per frame.

**Method `icp`** (`needs_K = True`), configured by four switches:

| Switch | Values |
| --- | --- |
| `estimator` | `p2p`, `p2plane`, `colored`, `sim_p2p` (point-to-point with scaling), `sim_p2p_kalman` (with `ScaleKalman` and the rigid re-solve, PROPOSAL A.4 Stage 4) |
| `target` | `reference` (the frame-0 cloud) or `keyframe` (nearest by rotation; keyframes added at 15° when fitness ≥ 0.6, at most 20) |
| `init` | `prev` (constant-velocity prediction from the last two poses) or `pnp` (this frame's `pnp` pose, when not lost) |
| `geometry` | `fixed` (render Experiment 3's frame-0 mesh at the ICP pose) or `refreshed` (render this frame's own depth points moved into the object frame) |

- **Per frame:** `masked_cloud` → `voxel_downsample` (voxel = 1% of the reference diagonal) → `normals` → registration with `icp_max_dist = 3 × voxel` and 30 iterations.
- **Lost:** fitness < 0.3 for 3 consecutive frames (PROPOSAL A.7), with output suppressed. Recovery is out of scope here; Experiment 5 covers it.
- **Under `refreshed` with projection mapping,** points not visible at frame 0 are invalid per plan §Texture placement. Triplanar is run as a second mapping so refreshed geometry can show its coverage benefit.
- **Logged per frame:** scale, overlap, fitness, RMSE, the correspondence count and depth ms. Low RMSE alone is never treated as success (plan §Experiment 4).

**Comparisons**, as the plan separates them:

- **Pose estimation:** `pnp` versus each `icp` estimator, with `geometry = fixed`, the same depth source and the same `K`.
- **Geometry refresh:** `fixed` versus `refreshed`, with the estimator held at the best rigid one from the pose comparison.
- **Scale freedom:** `p2p` versus `sim_p2p` versus `sim_p2p_kalman`.
- **Depth source:** a single-image model versus Video Depth Anything streaming, run only if the jitter in the depth-source rows limits results (plan §Experiment 4).

**Report** rotation twist about the symmetry axis separately for the synthetic cylinder, symmetric YCB-V objects and (by landmark slip only) the TMT mug. Log PnP-versus-ICP disagreement per frame.

**Evidence for decision-log rows 1, 2 and 3** goes into the plan's decision log with run ids.

### 8.5 Experiment 5: surface memory and adaptive geometry updates

**Coordinates:** every Experiment 5 variant, `prev_only` included, runs with `coord_kind = "obj"` and triplanar mapping. That is the only mapping in which extended surfaces have coordinates, so all variants are compared in one coordinate system with no per-pixel mix. `PnPMethod` gains `mapping: Literal["projection", "triplanar"]`, and triplanar sets `coord_kind = "obj"`. A secondary table reports projection-uv slip restricted to the original frame-0 surface.

**Method `memory`** builds on `pnp`. Three variants:

| Variant | Behaviour |
| --- | --- |
| `prev_only` | Experiment 3 `pnp` unchanged |
| `anchor0` | Keyframe 0 only. When lost, relocalize by matching current SIFT features in the mask to keyframe 0's landmark descriptors, then `solvePnPRansac`. On success, emit `"relocalized"` and resume tracking |
| `keyframes` | A `KeyframeStore` with at most 8 keyframes, plus relocalization against all of them |

**Update jobs.** An update job is the only way a keyframe is made: depth on the current frame, a new keyframe (descriptors and landmarks), and extension of the model for uncovered pixels if any. The update schedule (below) is the only gate for launching one; there is no separate 15° rule in this experiment. A job launches only if the pose is not lost and the inlier ratio is at least 0.5. Schedules apply to the `keyframes` variant. `prev_only` has no update jobs, and `anchor0` only relocalizes.

- **New-surface extension:**
  - Take the mask pixels the model doesn't cover.
  - Get their depth from that keyframe's depth, run as an async job.
  - Align it to the model with one point-to-plane ICP against the rendered model depth on the overlap band.
  - Mesh the new pixels with `mesh_from_depth` and move them into the object frame.
  - Merge them into the model with new vertex ids. Their `uv_ref` is NaN (projection-undefined), and they get triplanar coordinates from `obj_xyz / λ`.
  - Integrate only if the alignment's fitness is at least 0.6.
- **Coverage:** the model's projection-uv coverage and its triplanar coverage are reported separately.

**Update schedules** gate update jobs:

- `fixed_N`: launch every N frames, N ∈ {5, 10, 20};
- `triggered`: launch when inliers < 25, or the median reprojection error rises by 50% over its 10-frame median, or model coverage of the mask falls below 0.7. Launches are at least 5 frames apart.

Thresholds are tuned on development clips and then frozen. Schedules are compared at matched compute budget: run `triggered`, then pick the `fixed_N` whose budget is within 10%, interpolating N if needed.

**Asynchronous jobs:**

- All depth and extension work runs as `"depth_keyframe"` jobs (§6.8). Offline quality runs use `DeferredWorker`; timing runs use `run_realtime` with `ThreadWorker`.
- Each result is integrated using its `src_pose`, then rendered at the current pose.
- Realtime timing covers foreground and background together.

**Measure:** reappearance error, recovery time, valid coverage (uv and obj), update count and compute budget, update discontinuity, and capture-to-display latency. The clips are listed in clips §First evaluation batch, Experiments 4–9 table.

### 8.6 Experiment 6: bundle adjustment

**Module `bundle.py`:**

- **Problem:** keyframe 0 (always included, held fixed), the last W keyframes, and the current frame. Keyframes come from Experiment 5's `keyframes` variant under its `triggered` schedule. Observations are each landmark's tracked or matched pixel in those frames.
- **Parameters:** a pose per non-fixed frame (axis-angle plus translation, 6 numbers each) and an object-frame point per landmark (3 numbers each).
- **Solver:** `scipy.optimize.least_squares` with `method="trf"`, `loss="huber"`, `f_scale = 2 px`, and a sparse `jac_sparsity` built from the observation list.
- **Gauge:** keyframe 0's pose is fixed. One landmark's depth along its keyframe-0 ray is fixed, which fixes scale; pick the landmark nearest the median depth.
- **Reaching the displayed frame:** when a solve finishes, the current pose is corrected through the solved source frame. For source frame `k`, `T_now ← T_now · T_k,old⁻¹ · T_k,new`. In `joint`, updated landmark points also feed every later PnP. `pose_window` therefore changes the displayed pose through the same correction.
- **Optional depth prior:** `w_d · (Z_obs − Z_init) / Z_init` per landmark at its first observation, with `w_d ∈ {0, 0.1, 1}`.
- **Budget:** `max_nfev` or a time cap, whichever comes first.

**Conditions**, all with the same tracks, initialization and renderer:

| Condition | What is optimized |
| --- | --- |
| `none` | Nothing: Experiment 5 `keyframes` tracking |
| `pose_window` | Last W poses, landmarks fixed (the control) |
| `joint` | Last W poses and their landmarks, with or without the depth prior |
| `offline_full` | Every frame's pose and all landmarks, after the clip; labelled "offline reference, not live" |

**Parameters swept:** W ∈ {3, 5}, frequency (every keyframe, or every 2nd), and a time cap ∈ {20, 50, 200} ms. Live conditions run as `"bundle"` jobs (§6.8), using only frames available at launch.

**Held-out landmarks:** 20% are excluded from optimization, and their reprojection error is reported.

**Geometry update:**

- After a solve, compute landmark displacements in the object frame and interpolate them to mesh vertices with normalized Gaussian weights over the 16 nearest landmarks, σ = 10% of the reference diagonal, and no hard radius. Each displacement is clamped to 5% of the diagonal per solve, and clamping is logged. Vertices therefore move smoothly rather than in steps.
- Move the vertices while keeping each vertex's stored `uv_ref` (§6.8), and give the mesh a new `uid` so the renderer rebuilds its scene.
- Never re-anchor the placement or rescale the object.

**Measure:** pose drift (rotation and translation error over time), slip, reappearance error, held-out reprojection, optimization ms, p95 display latency, and update discontinuity. Include the `cam_rot_center` degenerate control and the turntable cases.

### 8.7 Experiment 7: local deformation

**Shared mesh:** a regular triangle grid over the eroded initial mask, with roughly 20 px spacing at 480p. Each grid vertex carries its frame-0 uv.

**Tracked features:**

- Detected with the shared LK tracker and embedded in the grid.
- Each feature stores its triangle and barycentric coordinates at frame 0.
- A feature's predicted position is the barycentric combination of its triangle's current vertices.

**Methods** (all `needs_K = False`):

| Method | Fit |
| --- | --- |
| `rigid2d` | Experiment 1 `homography` (the global model) |
| `local_free` | Per-frame least squares on vertex positions: data term only (feature residuals), plus a tiny Tikhonov term to the previous positions for well-posedness |
| `local_reg` | Data term + stretch term + temporal smoothness + foldover barrier (below) |

`local_reg`'s terms:

- **Data term:** feature residuals.
- **Stretch term:** `w_s · Σ_edges ((|e_t| − |e_0|) / |e_0|)²`.
- **Temporal smoothness:** `w_t · Σ_v |v_t − 2v_{t−1} + v_{t−2}|²`.
- **Foldover barrier:** `w_f · Σ_tri softplus(−k · area_t / area_0)`.

**Solver and validity:**

- The fit uses `scipy.optimize.least_squares` with a Huber data loss, warm-started from the previous frame.
- Weights `(w_s, w_t, w_f)` are tuned on the synthetic `bend` development scene, then frozen.
- Rendering uses Experiment 1's 2D rasterizer (`methods/raster2d.py`).
- A triangle is invalid if it has flipped or has no feature support within 2 rings.

**DensePose control (`densepose`):**

- Pre-pass in an isolated environment (§6.8). The DensePose R-CNN R50-FPN model zoo checkpoint runs on CPU, per detectron2 and DensePose's macOS instructions.
- Each frame's IUV is cached.
- The method maps a part index `I` and `(U, V)` to an atlas coordinate: 24 parts in a 6×4 grid of tiles, `uv = (col(I) + U, row(I) + V) · s`, with the scale `s` set so the frame-0 garment area matches the shared placement's tile density.
- `coord_kind = "uv"`.
- Report coordinate jitter (plan §Metric definitions) and the body-versus-garment gap: the fraction of garment-mask pixels with no DensePose coordinate.

**3D extension (`local_reg_3d`), conditional:** build this only if `local_reg` beats `rigid2d` and `local_free` on slip at equal or better foldovers on the development scene. It lifts grid vertices to 3D using frame-0 Depth Pro depth and replaces the stretch term with an as-rigid-as-possible term on 3D edges, with projection through `K`.

**Measure:** slip, distortion (synthetic), foldovers, coverage, runtime, and DensePose jitter.

The `fold` scene is an expected-failure stress test. No visibility handling is built: the plan says folds and self-occlusion need explicit visibility handling and that smoothness can't resolve them, so this scene documents where the methods break. A visibility component would be a later design.

### 8.8 Experiment 8: rendered-model masks instead of per-frame segmentation

**Method `pnp_maskless`** (`supports_maskless = True`) extends `pnp`:

- **`update(frame, mask=None)`:**
  1. Gate LK tracks with the silhouette rendered at the predicted (constant-velocity) pose, dilated by 5 px.
  2. Solve the pose.
  3. Render the silhouette at the new pose.
  4. Apply the occlusion check (below).
  5. Output `valid = silhouette ∧ ¬occluded`.
- **When a mask is given,** it behaves as `pnp`. It also records the IoU between the mask and its silhouette, and that disagreement feeds the trigger.
- **Occlusion check:**
  - The predicted appearance at each silhouette pixel is the frame-0 color at that pixel's frame-0 projection (from `uv_ref` via the placement), adjusted by the per-frame luminance gain fitted on unoccluded pixels from the previous frame.
  - A pixel is marked occluded if its absolute grayscale difference exceeds `τ_occ` (tuned on the `occlude_return` development scene).
  - Occlusion is cleaned up with a 5 px morphological open and close.
- **Edge disagreement:** the mean chamfer distance from the silhouette boundary to Canny edges of the frame. It is a trigger input.

**Periodic segmentation call.** EdgeTAM is restarted for each call with `start(frame_k, mask = silhouette_k)`: one prompted frame that snaps the model's silhouette to image evidence. Its memory therefore never has gaps. EdgeTAM is the periodic model. SAM 3 runs only at frame 0, and in the triggered mode when the EdgeTAM mask and the silhouette disagree badly (IoU < 0.5), in which case the method re-initializes from SAM 3's mask. If memory forces SAM 3 out of the live loop (§10), that re-initialization uses EdgeTAM prompted with the last good mask, and this is logged.

**When a mask for past frame `k` arrives:**

- **Comparison:** compute the IoU with the stored `silhouette_k`, which feeds the trigger.
- **Occlusion:** object points covered by `silhouette_k` but not by the mask (from `obj_xyz_k`) are marked occluded. Current pixels whose object point lies within one voxel of an occluded point stay invalid until the next mask arrives.
- **Tracks:** those outside the mask at frame `k` are dropped, using the last 30 frames of track history.
- **Re-initialization:** if IoU < 0.5, re-initialize.

**Mask shown for J&F:** for `seg_every_frame`, EdgeTAM's mask. For the silhouette modes, the displayed `valid` region of each shown frame. Late masks never back-fill frames already shown.

**Modes**, run by `scripts/run_exp8.py` with a mask policy in the runner:

| Mode | Segmentation |
| --- | --- |
| `seg_every_frame` | Layer 1's mode B: live EdgeTAM every frame after a frame-0 SAM 3 call, wrapped by `pnp` |
| `silhouette_only` | Frame-0 SAM 3 only |
| `silhouette_plus_N` | An EdgeTAM call every N ∈ {5, 10, 30} frames as a `"segmentation"` job (§6.8), integrated on arrival |
| `silhouette_plus_triggered` | An EdgeTAM call when inliers < 25, the reprojection error rises (Experiment 5's rule), the edge chamfer > `τ_edge`, or the mask/silhouette IoU < 0.8 at the last segmentation |

All modes run under `run_realtime` (§6.8) with live models on the same device, so segmentation cost and contention are real. Each also runs offline with `DeferredWorker` and live model calls, to separate quality from timing.

**Measure:**

- end-to-end fps and source-to-display latency, segmentation included;
- mask J&F against DAVIS ground truth, using the shown silhouette, or the given mask on segmentation frames;
- the wrapping metrics;
- occlusion error duration on the synthetic `occlude_return` scene and on DAVIS `bmx-trees` (qualitatively there, since no occluder ground truth exists);
- segmentation call count.

### 8.9 Experiment 9 (exploratory): feed-forward 3D models

**Pre-pass scripts (`scripts/ff3d/`):** one per model, each in its own environment (§6.8). Each writes `data/cache/ff3d/<model>/<clip>/<input_mode>/` with per-frame camera poses, depth or point maps for frame 0, per-frame compute ms, and peak memory.

- **Input modes:**
  - `full`: original frames.
  - `masked`: background set to constant gray (128) outside the eroded mask.
  - `masked_blur`: background Gaussian-blurred with σ = 15.
- **CUT3R** (streaming, per frame with persistent state):
  - Try MPS with the plain-PyTorch RoPE path; the README's CUDA kernels are optional in CroCo-style code. If that fails, try CPU.
  - Record which worked and its ms per frame.
- **VGGT** (offline reference, `facebook/VGGT-1B`, non-commercial licence noted):
  - MPS fp16, in chunks of at most 24 frames with overlap 4, aligned through the overlap.
  - Labelled offline.
- **MASt3R-SLAM:** its README requires CUDA for its matching kernels. Attempt install once on the Mac. If it cannot run, record "not runnable on Apple silicon" with the error as the result; no GPU node is used (decision-log row 9).

**Method `ff3d_pose`:**

- Reads a pre-pass cache.
- **`initialize`:** builds Experiment 3's fixed surface (Depth Pro mesh) so rendering is shared.
- **Pose:**
  - `full` mode: `T_cam_obj(t) = T_c(t)⁻¹ · T_c(0)`, from the model's camera-to-world poses. This is valid only for a static object.
  - `masked` modes: the model's camera pose relative to frame 0 is taken as the object pose.
- **Translation scale** is aligned once, using the ratio of the model's frame-0 depth to Depth Pro's on the eroded mask. It is logged.
- **Validity and texture coordinates:** as in `pnp`.
- **Replay timing:** recorded per-frame ms, labelled per §6.8.

**Measure:** pose error (synthetic, YCB-V, Kubric), slip, runtime per frame, and memory. Compare with Experiments 3 and 4 on the same clips. A masked-input failure is recorded as a result.

## 9. Left to the builder

- Internal module boundaries and helper names beyond the interfaces above.
- Minor numeric defaults not fixed here (LK window, pyramid levels, DIS details, erosion per resolution), tuned on development clips and then frozen.
- Video codec fallback (as in layer 1).
- Ground-truth cache formats, provided reruns are deterministic.
- Which YCB-V and Kubric scenes to use, within the criteria in clips §Ground-truth-labelled datasets.

## 10. Verification items

Each one is a task in the implementation plan that runs before anything depends on it.

| Item | Check | If it fails |
| --- | --- | --- |
| Open3D 0.20.0 on Python 3.12 / arm64 | Install, then ray-cast a plane | PyTorch rasterizer (approach A) behind the same interface |
| Ray-cast speed | Time 640×480 at 50k triangles | Record against row 5; decimate; consider A or C |
| Depth Pro on MPS within 18 GB; `focal_length` returned; depth ∝ focal | One fp16 480p frame; read the post-processing code | CPU (once per clip is fine) or MoGe; per-focal cache |
| DA-V2 Metric Small Hub ids | Load both checkpoints | Drop that option and record it |
| TAP-Vid-DAVIS coordinate convention | Overlay check | Fix the scaling; never guess silently |
| TMT raw sequences and ground-truth format | Download Book I, parse, overlay | Preview AVIs plus CoTracker3 pseudo-labels, marked |
| POT V06 Google Drive download | Scripted download | Manual download by the user, documented |
| YCB-V BOP subset sizes | List files and sizes first | Smaller scenes; ask the user if over about 10 GB |
| Kubric TFRecord conversion | Convert one scene in a throwaway environment | Drop Kubric and record it |
| CoTracker3 on MPS | Offline run on `car-shadow` | CPU |
| OpenCV 5.1 API vs 4.x docs | Unit tests around LK, DIS and `solvePnPRansac` | Adapt the calls; keep layer 1's pin |
| Open3D colored ICP and scaling estimator in 0.20 | Unit test on a synthetic cloud pair | Our NumPy Umeyama loop (PROPOSAL A.6 fallback) |
| Video Depth Anything streaming on MPS | Run `vits` streaming on `car-shadow` | CPU, or pre-pass environment; record ms |
| SIFT in OpenCV 5.1 | `cv2.SIFT_create()` | ORB, recorded |
| Live EdgeTAM + SAM 3 + wrapping in one process within 18 GB | Run Experiment 8 mode `silhouette_plus_N` on `car-shadow` | fp16 everywhere; drop SAM 3 from the live loop and use EdgeTAM only for periodic calls |
| DensePose CPU build on macOS | Install in an isolated Python 3.11 environment; one frame of `dance-twirl` | Record "not runnable" and drop the control |
| CUT3R / VGGT / MASt3R-SLAM on Apple silicon | One 10-frame clip per model | Record the failure as the Experiment 9 result |
