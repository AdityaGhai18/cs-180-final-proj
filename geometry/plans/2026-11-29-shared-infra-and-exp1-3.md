# Shared infrastructure and Experiments 1–3: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. The user chose this method on 2026-11-29. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** approved by the user 2026-11-29; not started.

**Goal:** Build the `geometry/` wrapping-layer package (intrinsics, Open3D renderer, synthetic scenes, clip readers, ground-truth adapters, metrics, runners) and use it to implement, run and report Experiments 1–3.

**Architecture:** `wrap3d` is a self-contained Python package in `geometry/`. Methods implement `initialize`/`update` and return texture coordinates. A shared stage handles texture lookup, shading, compositing and metrics. Every comparison goes through one renderer, one placement rule, and one metric suite.

**Tech Stack:** Python 3.12, NumPy, OpenCV 5.1, Open3D 0.20 (`RaycastingScene`), SciPy, PyTorch (MPS), Hugging Face transformers (Depth Pro, Depth Anything V2), CoTracker3 via `torch.hub`, pytest, matplotlib.

**Spec:** [`geometry/specs/3d_wrapping_design.md`](../specs/3d_wrapping_design.md). It defers to [`geometry/3d_wrapping_plan.md`](../3d_wrapping_plan.md) (what is measured, and the rules) and [`geometry/evaluation_clips.md`](../evaluation_clips.md) (which data). Executors read all three. Below, "spec §N" means the build spec, "plan §Name" means the experiment plan, and "clips §Name" means the clip guide.

## Global Constraints

- **Python 3.12** in the repo-root `.venv`. Homebrew's default `python3` is 3.13; use `python3.12` from `brew install python@3.12` or from `uv`.
- **Pinned versions:** `open3d==0.20.0` and `opencv-python==5.1.0.95` (layer 1's pin). Pin every other new dependency to the exact version that installs, in `geometry/requirements.txt`.
- **Run tests from `geometry/`:** `cd geometry && python -m pytest`. Tests marked `@pytest.mark.slow` run only with `--runslow`.
- **Never edit** `src/`, `realtime_tracking/` or `PROPOSAL.md`. Importing from `realtime_tracking/` read-only is allowed.
- **MPS settings:** `os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")` before importing torch in any module that loads a model. Large models run fp16 on MPS when supported, with a CPU fallback that is logged.
- **Ignored and committed paths:**
  - `geometry/data/`, `geometry/runs/` and `geometry/data/cache/` are gitignored.
  - `geometry/annotations/` is committed.
  - `geometry/results/` is committed only when the user asks.
- **Downloads:** before every dataset or model download, tell the user its URL and size and wait for approval. Record each download in `geometry/README.md` under "Data".
- **Commits:** commit steps run only if the user has authorized commits for this execution. Otherwise skip them; never commit unasked. Work on a branch or worktree, never directly on `main`.
- **Privileged inputs:** methods receive ground-truth depth, mesh or pose only through `InitData.controls`. The runner logs every `controls` key, and reports label those runs "control".
- **Logged provenance:** every run logs its `K` and `K.source`, mask source, landmark source and strength, seed, git commit, dirty flag, device and package versions.
- **Placement:** `repeats = 4`, `anchor` = centroid of the initial mask, `tile_px = hypot(xmax − xmin, ymax − ymin) / 4` of the initial mask's pixels. Fixed per clip.
- **Fixed thresholds:**
  - LK forward-backward check: 1 px.
  - DIS consistency: 1 px + 5% of flow magnitude.
  - Texture jumps: 0.05 tiles.
  - PnP: RANSAC threshold 3 px; lost if inliers < 15, inlier ratio < 0.3, or median inlier reprojection error > 4 px.
  - Visibility depth tests: 1% relative tolerance.
  - CoTracker3 round trip: 2 px.
  - TAP-Vid weak clip: fewer than 5 on-target tracks.
- **Tuning:** thresholds are tuned only on the development clips (clips §First evaluation batch) and then frozen.

## Review Focus

These are conditions that are likely in real clips but that no single happy-path test covers. Each line names the task that adds the test.

1. **Empty or tiny masks** (the object leaves frame, or segmentation returns nothing). Every method returns an all-invalid `WrapOutput`, the runner records coverage 0, and nothing raises. Tests in Tasks 6 and 11.
2. **Non-finite or non-positive depth** from a model (sky, zeros, NaN). `mesh_from_depth` drops those pixels, and PnP features without valid depth are not created. Tests in Tasks 3 and 27.
3. **Resolution mismatch** between frames and `K`, or between TAP-Vid's 256×256 frames and DAVIS 480p. `Clip.validate()` raises a clear error, and the TAP-Vid adapter refuses an unconfirmed scale convention. Tests in Tasks 7 and 15.
4. **Fewer than 4 surviving tracks** (all tracks die, or the object is low-texture). PnP and the homography method return `lost`/invalid instead of letting OpenCV raise. Tests in Tasks 21 and 27.
5. **A landmark on an invalid pixel or outside the frame.** It counts as missing, never NaN-poisons the median, and an out-of-frame state is never sampled. Test in Task 9.

---

## Phase 0: Environment

### Task 1: Environment, package scaffold, Open3D check

**Files:**
- Create: `geometry/pyproject.toml`, `geometry/requirements.txt`, `geometry/.gitignore`, `geometry/README.md`, `geometry/wrap3d/__init__.py`, `geometry/tests/conftest.py`, `geometry/tests/test_env.py`

**Interfaces:**
- Produces: an importable `wrap3d` package (installed editable), the `slow` marker and `--runslow` option.

- [ ] **Step 1: Create the venv and install.**
  ```bash
  python3.12 -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt -r geometry/requirements.txt -e geometry
  ```
  `geometry/requirements.txt` lists `open3d==0.20.0`, `opencv-python==5.1.0.95`, `scipy`, `pytest`, `remotezip==0.12.6` and `timm==1.0.31`; the last two are needed to import layer 1. Pin `scipy` and `pytest` to the versions that install.
  - `pyproject.toml`: name `wrap3d`, `requires-python = "==3.12.*"`, packages = `["wrap3d*"]`.
  - `.gitignore`: `data/`, `runs/`, `*.mp4` under `runs/`, `__pycache__/`.
- [ ] **Step 2: Write `tests/test_env.py::test_open3d_raycast_single_triangle`.** Build a `RaycastingScene` with one triangle at z = 2 and cast one ray `(0, 0, 0) → (0, 0, 1)`. Assert `t_hit == pytest.approx(2.0)` and `open3d.__version__ == "0.20.0"`. Add `test_cv2_version` asserting `cv2.__version__.startswith("5.1")`.
- [ ] **Step 3: Write `conftest.py`.** Register the `slow` marker. Add `--runslow`; without it, slow tests are skipped.
- [ ] **Step 4: Run.** `cd geometry && python -m pytest tests/test_env.py -v`. Expected: 2 passed.
- [ ] **Step 5: Write the README.** Sections: Setup (the commands above), Data (an empty table: dataset, URL, size, licence, date), Running (filled in by later tasks).
- [ ] **Step 6: Commit** (if authorized). Message: `geometry: package scaffold and environment`.

---

## Phase 1: Core geometry and shared texture stage

### Task 2: Camera, intrinsics and poses

**Files:**
- Create: `geometry/wrap3d/camera.py`, `geometry/tests/test_camera.py`

**Interfaces:**
- Produces:
  - `@dataclass Intrinsics(fx: float, fy: float, cx: float, cy: float, width: int, height: int, dist: tuple[float, ...] = (), source: str = "unknown", note: str = "")`. Methods: `.matrix() -> np.ndarray (3,3)`, `.scale_to(width, height) -> Intrinsics`, `.perturb(scale: float) -> Intrinsics`, `.to_json(path)`, `Intrinsics.from_json(path)`, `Intrinsics.guess_hfov60(width, height)`.
  - `project(K: Intrinsics, pts_cam: (N,3)) -> (N,2)`
  - `unproject(K, uv: (N,2), Z: (N,)) -> (N,3)`
  - `pixel_grid(height, width) -> (H,W,2)` in `(u, v)` order
  - `make_pose(R, t) -> (4,4)`, `invert_pose(T)`, `transform(T, pts)`, `rotation_angle_deg(R)`

- [ ] **Step 1: Write the failing tests.**
  - `test_project_unproject_roundtrip`: random points with Z in [1, 5]; error < 1e-9.
  - `test_scale_to`: `K(600, 600, 319.5, 239.5, 640, 480).scale_to(320, 240)` gives `fx == 300` and `cx == pytest.approx(159.5)`. The pixel-center rule is `cx' = (cx + 0.5)·sx − 0.5`.
  - `test_guess_hfov60`: `fx == pytest.approx(320 / tan(30°))`, `cx == 319.5`, `source == "guess:hfov60"`.
  - `test_perturb`: `fx` and `fy` are ×1.2, `cx` is unchanged, and `"perturb×1.2"` is in `source`.
  - `test_json_roundtrip`.
  - `test_invert_pose`: `T @ invert_pose(T) ≈ I`.
  - `test_rotation_angle_deg`: a 30° rotation about z gives 30.
- [ ] **Step 2: Run and confirm they fail.** `python -m pytest tests/test_camera.py -v`. Expected: ImportError.
- [ ] **Step 3: Implement `camera.py`.**
- [ ] **Step 4: Run and confirm they pass.** Expected: 7 passed.
- [ ] **Step 5: Commit** (if authorized).

### Task 3: Meshes from depth, and primitives

**Files:**
- Create: `geometry/wrap3d/mesh.py`, `geometry/tests/test_mesh.py`

**Interfaces:**
- Consumes: `Intrinsics`, `unproject` (Task 2).
- Produces:
  - `@dataclass Mesh(vertices: (V,3) float64, faces: (F,3) int32, attributes: dict[str, np.ndarray] = {})`, with a read-only `.uid: str` (a uuid4 set at creation) used for renderer caching. Also `Mesh.merged(meshes) -> Mesh`, which concatenates vertices and faces and fills missing attributes with NaN.
  - `mesh_from_depth(depth, mask, K, erode_px=1, max_rel_jump=0.05, stride=1) -> Mesh`, with attribute `"pixel"` (V,2).
  - `make_plane(width, height, n=64) -> Mesh`: centered on the origin in the xy plane, normal +z.
  - `make_cylinder(radius, height, n_theta=128, n_h=32) -> Mesh`: axis y, uncapped.
  - `make_asymmetric(n=96) -> Mesh`: an ellipsoid with semi-axes (0.12, 0.09, 0.07), a Gaussian bump (amplitude 0.03, σ 0.03) at direction (0.6, 0.5, 0.62) normalized, and the side x < −0.08 flattened to the plane x = −0.08.
  - Every primitive carries a `"uv_mesh"` (V,2) attribute: plane `(x, y)/width`; cylinder `(θ/2π · circumference, y)/height`; asymmetric spherical `(φ, θ)` scaled.

- [ ] **Step 1: Write the failing tests.**
  - `test_mesh_from_depth_plane`: constant depth 2.0 on a 20×20 mask in a 64×48 image; `erode_px=1` leaves 18×18 pixels, so V = 324 and F = 2·17·17; all z == 2.
  - `test_drops_depth_jump`: left half depth 2, right half 3; no face spans both halves.
  - `test_drops_nonfinite_depth` (Review Focus 2): NaN, 0 and −1 pixels give no vertices.
  - `test_stride`: `stride=2` gives about a quarter of the faces.
  - `test_asymmetric_has_no_symmetry`: the vertex covariance eigenvalues differ pairwise by > 5%, and the mesh is not mirror-symmetric under x, y or z (mean nearest-vertex distance after mirroring > 2 mm).
  - `test_cylinder_vertices_on_surface`: `x² + z² == r²`.
  - `test_merged`: merged vertex and face counts are sums, and face indices are offset.
- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement.** Erode with `cv2.erode` and a 3×3 kernel `erode_px` times. Build faces on the pixel grid: quad `(i,j),(i,j+1),(i+1,j),(i+1,j+1)` → 2 triangles, kept only if all 4 pixels are valid and `(max Z − min Z) / min Z ≤ max_rel_jump`.
- [ ] **Step 4: Run and confirm they pass.** Expected: 7 passed.
- [ ] **Step 5: Commit** (if authorized).

### Task 4: Open3D ray-casting renderer

**Files:**
- Create: `geometry/wrap3d/render.py`, `geometry/tests/test_render.py`

**Interfaces:**
- Consumes: `Mesh`, `Intrinsics`, `pixel_grid`, pose utilities.
- Produces:
  - `@dataclass RenderOutput(hit (H,W) bool, depth (H,W) float32 NaN-where-miss, obj_xyz (H,W,3), normal_obj (H,W,3), normal_cam (H,W,3), tri_id (H,W) int32 (−1 = miss), bary (H,W,2), attrs: dict[str, (H,W,k)], ms: float)`
  - `class Renderer(Protocol): render(mesh, T_cam_obj, K, attributes: list[str] | None = None) -> RenderOutput`
  - `class Open3DRaycastRenderer(Renderer)` with `cache_size=8`; scenes are cached LRU by `mesh.uid`.

- [ ] **Step 1: Write the failing tests.**
  - `test_plane_exact`: a plane at z = 2 facing the camera, K 640×480, f = 600. Every hit has `depth == 2` (relative error < 1e-5), and `obj_xyz` equals `unproject(...)` mapped through `invert_pose`.
  - `test_cylinder_surface_and_normals`: hits satisfy `x² + z² = r²` (|err| < 1e-6 r). `normal_obj` is radial. `dot(normal_cam, ray_dir) < 0` everywhere.
  - `test_attribute_interpolation`: a per-vertex attribute equal to the vertex position reproduces `obj_xyz` to < 1e-6.
  - `test_camera_vs_object_motion`: rendering with `T` equals rendering the pre-transformed mesh with the identity.
  - `test_miss_is_nan`: an empty view gives `hit.any() == False` and depth all NaN.
  - `test_scene_cache_reused`: two renders of the same mesh build one scene (expose a `_builds` counter).
  - `@slow test_benchmark`: 640×480, ~50k triangles. Print the median `ms` of 10 renders. No assertion; the value is recorded for decision-log row 5.
- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement `Open3DRaycastRenderer.render`.** Rays in the camera frame have direction `K⁻¹[u, v, 1]` (z = 1), so `t_hit` equals Z. Transform each ray origin and direction into the object frame with `invert_pose(T_cam_obj)` without normalizing the direction. Compute `obj_xyz` by barycentric interpolation of the hit triangle's vertices, using `primitive_ids` and `primitive_uvs` (Open3D's `(u, v)` weight vertices 1 and 2). Flip normals that face away from the ray.
- [ ] **Step 4: Run and confirm they pass.** Expected: 6 passed, 1 skipped.
- [ ] **Step 5: Run the benchmark.** `python -m pytest tests/test_render.py::test_benchmark --runslow -s`. Paste the timing into the README's "Renderer timing" line.
- [ ] **Step 6: Commit** (if authorized).

### Task 5: Placement, texture lookup, shading and compositing

**Files:**
- Create: `geometry/wrap3d/texture.py`, `geometry/tests/test_texture.py`

**Interfaces:**
- Consumes: `project`, `Intrinsics`.
- Produces:
  - `@dataclass(frozen=True) Placement(anchor: tuple[float, float], tile_px: float, repeats: int = 4)`, with `Placement.from_mask(mask, repeats=4)`, `.uv_of_pixels(pts (...,2)) -> (...,2)` and `.uv_from_points(K, P_O (...,3)) -> (...,2)`.
  - `lookup(texture: (h,w,3) uint8, uv: (H,W,2)) -> (H,W,3) float32 in [0,1]`; NaN uv gives 0. One tile maps to the whole texture image, so the texture pixel is `(uv mod 1) · (w, h)`, sampled bilinearly with wrap.
  - `triplanar(texture, q: (H,W,3), normals: (H,W,3), k=4) -> (H,W,3)`, using the plane pairs `(q_y, q_z)`, `(q_x, q_z)` and `(q_x, q_y)`.
  - `shade(layer, frame, mask, gamma=1.0) -> (H,W,3)`: `layer · (Y / mean_mask(Y))^γ`, clipped to [0, 1], with `Y = rgb · [0.299, 0.587, 0.114]`.
  - `composite(frame, shaded, valid) -> uint8`. It asserts out-of-`valid` pixels are byte-identical and raises `AssertionError` otherwise.
  - `numbered_grid(size=512, cells=4) -> uint8 image`, `checkerboard(size=512, n=8) -> uint8 image`.

- [ ] **Step 1: Write the failing tests.**
  - `test_placement_from_mask`: a rectangle mask with x 10..49 and y 20..39 gives anchor (29.5, 29.5) and `tile_px == hypot(39, 19) / 4`.
  - `test_anchor_maps_to_origin`.
  - `test_uv_from_points_matches_pixels`: unproject pixels at depth 3, then `uv_from_points` equals `uv_of_pixels`.
  - `test_lookup_wraps_continuously`: lookup at uv 0.999 vs 1.001 differs by less than the texture gradient bound, and uv + (3, −2) equals uv.
  - `test_lookup_nan_is_zero`.
  - `test_triplanar_axis_aligned`: normals (0, 0, 1) give exactly the xy-plane sample.
  - `test_shade_identity_on_flat_luma`.
  - `test_composite_preserves_outside`: a random frame with a valid square leaves outside pixels identical.
  - `test_numbered_grid_shape`.
- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement.** Use `cv2.remap` with `BORDER_WRAP` on float maps from `(uv mod 1) · size − 0.5`.
- [ ] **Step 4: Run and confirm they pass.** Expected: 9 passed.
- [ ] **Step 5: Commit** (if authorized).

### Task 6: Method interface

**Files:**
- Create: `geometry/wrap3d/methods/__init__.py`, `geometry/wrap3d/methods/base.py`, `geometry/tests/test_methods_base.py`

**Interfaces:**
- Consumes: `Intrinsics`, `Placement`.
- Produces spec §5.1:
  - `InitData`, with one added optional field `depth: "DepthResult | None" = None`. This carries the method's own depth-model output (Task 14 defines `DepthResult`), filled by the runner. It is not privileged, so it is not in `controls`.
  - `WrapOutput`, plus `WrapOutput.invalid(height, width, diagnostics=None, lost=False)`
  - `WrapMethod` Protocol
  - `validate_output(out: WrapOutput, mask) -> None`: raises `ValueError` if `valid & ~mask` is non-empty, or if `uv` is NaN where `valid`.
  - `class OracleMethod(WrapMethod)`, a test helper: `needs_K=False`. It reads `controls["gt_uv_frames"]` (a callable `t_index -> uv`) and returns it wherever the mask is set and the uv is finite.

- [ ] **Step 1: Write the failing tests.**
  - `test_invalid_output_shapes`
  - `test_validate_rejects_valid_outside_mask`
  - `test_validate_rejects_nan_valid`
  - `test_oracle_empty_mask_returns_invalid` (Review Focus 1): an empty mask gives `valid.sum() == 0` and no exception.
- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run and confirm they pass.** Expected: 4 passed.
- [ ] **Step 5: Commit** (if authorized).

---

## Phase 2: Clips, ground-truth schema, synthetic scenes

### Task 7: Clip model and landmark schema

**Files:**
- Create: `geometry/wrap3d/data/__init__.py`, `geometry/wrap3d/data/clip.py`, `geometry/wrap3d/groundtruth/__init__.py`, `geometry/wrap3d/groundtruth/schema.py`, `geometry/tests/test_clip.py`

**Interfaces:**
- Produces:
  - `@dataclass Landmark(id: int, first_frame: int, track: dict[int, tuple[float, float, str]])`, where the state is one of `"visible" | "occluded" | "out_of_frame"`.
  - `@dataclass LandmarkSet(clip_id, clip_identity: dict, source: str, strength: str, annotator: str, target: dict, frames: list[int], landmarks: list[Landmark], notes: str = "", pseudo_label_error_px: dict | None = None)`.
    - Allowed `source` values: `tapvid`, `tmt_corners`, `pot_corners`, `synthetic`, `ycbv_render`, `kubric`, `cotracker3_pseudo`, `human`.
    - Allowed `strength` values: `exact`, `human`, `human_flow_assisted`, `pseudo`. Anything else raises `ValueError`.
  - `save_landmarks(ls, root=ANNOTATIONS_DIR) -> Path` and `load_landmarks(path) -> LandmarkSet`, using the JSON in spec §6.5. Files go to `annotations/<clip_id with "/" replaced by "__">/<source>.json`.
  - `@dataclass DenseGTFrame(uv_ref (H,W,2), obj_xyz (H,W,3), depth (H,W), T_cam_obj (4,4), visible (H,W) bool)` and `class DenseGT` with `.frame(t) -> DenseGTFrame`, `.placement: Placement`, `.diameter: float`, `.n_frames`. Backed by per-frame `npz` files `gt/{t:06d}.npz`.
  - `@dataclass Clip(...)` as in spec §5.4, plus:
    - `.validate()`: raises `ValueError` if a frame's size differs from `K.width`/`K.height`, any mask's size differs, the timestamp count differs from the frame count, or `meta["scene_type"]` is missing.
    - `meta["scene_type"]` is `Literal["indoor", "outdoor"]`. Every loader sets it: DAVIS is `outdoor`, everything else `indoor`. It selects the DA-V2 metric checkpoint.
    - `.frame(t)`
    - `.n_frames`
    - `frames_sha256(frames) -> str`
  - `ANNOTATIONS_DIR = Path(__file__).parents[2] / "annotations"`.

- [ ] **Step 1: Write the failing tests.**
  - `test_landmarks_json_roundtrip`
  - `test_invalid_strength_raises`
  - `test_clip_validate_resolution_mismatch` (Review Focus 3): a 640×480 frame with a 320×240 K raises a ValueError that mentions both sizes.
  - `test_dense_gt_lazy_frame` (write two npz files, read frame 1)
  - `test_frames_sha256_stable`
- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run and confirm they pass.** Expected: 5 passed.
- [ ] **Step 5: Commit** (if authorized).

### Task 8: Synthetic scene generator, mesh-projection ground truth

**Files:**
- Create:
  - `geometry/wrap3d/synthetic/__init__.py`
  - `geometry/wrap3d/synthetic/config.py`
  - `geometry/wrap3d/synthetic/trajectories.py`
  - `geometry/wrap3d/synthetic/materials.py`
  - `geometry/wrap3d/synthetic/generate.py`
  - `geometry/wrap3d/synthetic/catalog.py`
  - `geometry/wrap3d/groundtruth/mesh_projection.py`
  - `geometry/wrap3d/data/synthetic.py`
  - `geometry/scripts/make_synthetic.py`
  - `geometry/tests/test_synthetic.py`
- Modify: `geometry/tests/conftest.py` (add the `tiny_scene` fixture)

**Interfaces:**
- Consumes: `Mesh`, primitives, `Open3DRaycastRenderer`, `Placement`, `lookup`, `DenseGT`, `LandmarkSet`.
- Produces:
  - `@dataclass SceneConfig(name, shape: Literal["plane","cylinder","asymmetric"], trajectory: Literal["translate","turntable","turn_return","tilt","cam_rot_center","lighting"], material: Literal["textured","lowtexture"], replacement: str = "orange_peel", seed: int = 0, n_frames: int = 90, fps: float = 30.0, size: tuple[int, int] = (640, 480), f: float = 600.0, noise_sigma: float = 2/255, supersample: int = 2)`
  - `trajectory_poses(cfg) -> list[np.ndarray]` (`T_cam_obj` per frame). Motion:
    - The object starts 0.6 m in front of the camera.
    - `translate`: ±0.08 m lateral and +0.1 m depth, sinusoidal.
    - `turntable`: 0→60° about the object's y axis.
    - `turn_return`: 0→60°→0°.
    - `tilt`: plane only, ±40° about x then back.
    - `cam_rot_center`: the camera yaws ±10° about its own center.
    - `lighting`: static pose, with the light azimuth sweeping 0→120° (returned via `light_dirs(cfg)`).
  - `make_material(kind, seed, size=1024) -> uint8 image`. `textured`: seeded random colored ellipses, line strokes and corners. `lowtexture`: a smooth two-color gradient plus faint noise.
  - `generate_scene(cfg, out_dir) -> Path`. It writes the spec §6.4 layout, with `gt/` per-frame npz files instead of a single `gt.npz` (a builder's choice under spec §9), plus `background` = a textured plane at z = 1.2 m.
  - `dense_gt_frame(mesh, T_t, T_0, K, placement, frame0_render) -> DenseGTFrame`: `uv_ref` is `placement.uv_from_points(K, transform(T_0, obj_xyz))`, valid only where a depth test against `frame0_render` passes (1% tolerance), and NaN elsewhere.
  - `landmarks_from_mesh(mesh, poses, K, depth_frames, n=30, seed=0, source="synthetic", strength="exact") -> LandmarkSet`: farthest-point sampling over vertices visible at frame 0; per-frame visibility by depth test and frame bounds.
  - `load_synthetic(path) -> Clip`, with `masks={"gt": ...}`, `landmarks={"synthetic": ...}`, `dense_gt` and `K.source == "dataset"`.
  - `CATALOG: dict[str, SceneConfig]` covering:
    - {plane, cylinder, asymmetric} × {translate, turntable, turn_return};
    - plane × tilt;
    - {cylinder, asymmetric} × lighting;
    - asymmetric × cam_rot_center;
    - each in material `textured`, plus the low-texture variants of cylinder × turntable and plane × translate;
    - each at seed 0 (development, name suffix `_seed0`) and seed 1 (evaluation, `_seed1`, which also uses a different material seed).
  - `tiny_scene(shape, trajectory, material="textured")`, a pytest fixture: 160×120, `f = 150`, 12 frames, generated into `tmp_path`, returns `Clip`.

- [ ] **Step 1: Write the failing tests.**
  - `test_uv_ref_constant_for_surface_point`: on cylinder × turntable, project 20 frame-0-visible vertices into each frame where they're visible. `uv_ref` sampled there equals its frame-0 value within 1e-3 tiles.
  - `test_pose_reprojects_onto_mask`: projected visible vertices land inside `mask` ≥ 99% of the time.
  - `test_lighting_scene_static_geometry`: `depth` is identical across frames, and `rgb` is not.
  - `test_deterministic_seed`: the same config gives identical `rgb/000000.png`.
  - `test_methods_never_see_gt_paths`: `load_synthetic(...).frames` returns only RGB arrays.
  - `test_catalog_names_unique_and_dev_eval_split`: every name ends with `_seed0` or `_seed1`.
- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement.**
  - Render object and background separately and z-composite them.
  - Supersampled RGB: render at 2×, shade `albedo · (0.3 + 0.7 · max(0, n·ℓ))`, then `cv2.resize` with `INTER_AREA`.
  - Ground-truth maps are rendered at 1×.
  - The placement comes from the frame-0 object mask and is stored in `scene.json`.
- [ ] **Step 4: Run and confirm they pass.** Expected: 6 passed.
- [ ] **Step 5: Generate the catalog.** `python scripts/make_synthetic.py --all`. Expected: one folder per `CATALOG` entry under `data/synthetic/`, each 90 frames. Spot-check one `rgb` and one `mask` PNG.
- [ ] **Step 6: Commit** (if authorized).

---

## Phase 3: Metrics

### Task 9: Slip, coverage, preservation

**Files:**
- Create: `geometry/wrap3d/metrics/__init__.py`, `geometry/wrap3d/metrics/slip.py`, `geometry/wrap3d/metrics/coverage.py`, `geometry/wrap3d/metrics/preservation.py`, `geometry/tests/test_metrics_slip.py`

**Interfaces:**
- Consumes: `LandmarkSet`, `WrapOutput`.
- Produces:
  - `sample_uv(uv: (H,W,2), pts: (N,2)) -> (N,2)`: bilinear, NaN-aware. NaN if any of the 4 neighbours is NaN or the point is outside the frame.
  - `@dataclass SlipResult(median: float, p95: float, missing_frac: float, n_obs: int, per_obs: list[dict])`
  - `slip_from_samples(samples: dict[int, np.ndarray], landmarks: LandmarkSet) -> SlipResult`, where `samples[t]` holds the (N,2) uv at each landmark's position in frame `t`, NaN where not sampled.
    - `c_j` is the sample at the landmark's `first_frame`. If `c_j` is NaN, every later visible observation of `j` counts as missing.
    - Only `visible` observations after `first_frame` are scored.
  - `image_slip_frame(uv, c: (N,2), true_pts: (N,2), window=40) -> (N,)` px, NaN if no valid pixel lies in the window.
  - `coverage_frame(valid, mask, gt_defined=None) -> tuple[float, float | None]`; an empty mask gives `(0.0, None)`.
  - `coverage_summary(values: list[float]) -> dict(mean, frac_below_0_5)`
  - `changed_outside(frame, out, mask) -> int`

- [ ] **Step 1: Write the failing tests.**
  - `test_perfect_method_zero_slip`
  - `test_constant_offset_quarter_tile`: samples are the truth + (0.25, 0), so the median is 0.25.
  - `test_missing_first_frame_counts_missing`
  - `test_invalid_and_out_of_frame_landmarks` (Review Focus 5): a landmark on a NaN pixel counts as missing, an `out_of_frame` observation is skipped, and the median stays finite.
  - `test_image_slip_shifted_map`: a uv map shifted 3 px gives image slip ≈ 3.
  - `test_coverage_gt_restriction`
  - `test_coverage_empty_mask`
  - `test_changed_outside_zero`
- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run and confirm they pass.** Expected: 8 passed.
- [ ] **Step 5: Commit** (if authorized).

### Task 10: Distortion, pose error, texture jumps

**Files:**
- Create: `geometry/wrap3d/metrics/distortion.py`, `geometry/wrap3d/metrics/pose.py`, `geometry/wrap3d/metrics/jumps.py`, `geometry/tests/test_metrics_shape.py`

**Interfaces:**
- Consumes: pose utilities.
- Produces:
  - `distortion_frame(uv_m, uv_gt, mask) -> dict(logdet: np.ndarray, aniso: np.ndarray)`: central differences over in-mask pixels whose 4 neighbours are valid in both maps. `aniso = (σ₁/σ₂)_m / (σ₁/σ₂)_gt`.
  - `distortion_summary(frames: list[dict]) -> dict(logdet_median, logdet_p95, aniso_median, aniso_p95)`, where `logdet` uses `|log(det J_m / det J_gt)|`.
  - `depth_scale(Z_gt, Z_method, mask) -> float`: median ratio.
  - `pose_errors(T_est: list, T_gt: list, s: float, diameter: float) -> dict(rot_deg: np.ndarray, trans_frac: np.ndarray)`, using `ΔT_t = T_t · T_0⁻¹` per plan §Metric definitions. `None` entries (lost frames) give NaN.
  - `jump_count(series: np.ndarray, threshold=0.05) -> dict(count, per_100_frames)`: increments larger than the threshold between consecutive finite entries.

- [ ] **Step 1: Write the failing tests.**
  - `test_distortion_identity_zero`
  - `test_distortion_scale2_logdet_log4`
  - `test_distortion_anisotropic_stretch`: the method stretches x by 2, so `aniso == 2`.
  - `test_pose_identity_zero`
  - `test_pose_rotation_error_5deg`
  - `test_pose_translation_scale_alignment`: `t_est = t_gt / 2` with `s = 2` gives 0.
  - `test_pose_lost_nan`
  - `test_jump_count`: `[0.1, 0.12, 0.3, 0.31]` gives count 1.
- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run and confirm they pass.** Expected: 8 passed.
- [ ] **Step 5: Commit** (if authorized).

---

## Phase 4: Runners and reporting

### Task 11: Offline runner, run logging, videos

**Files:**
- Create: `geometry/wrap3d/runner/__init__.py`, `geometry/wrap3d/runner/offline.py`, `geometry/wrap3d/runner/runlog.py`, `geometry/wrap3d/runner/video.py`, `geometry/tests/test_runner_offline.py`

**Interfaces:**
- Consumes: `Clip`, `WrapMethod`, `InitData`, `validate_output`, the texture stage, all metrics.
- Produces:
  - `@dataclass RunConfig(experiment: str, mask_source: str, landmark_source: str | None, texture: str = "orange_peel", controls: dict = {}, seed: int = 0, write_videos: bool = True, label: str = "", intrinsics_mode: str = "dataset", focal_perturb: float | None = None, depth_source: str | None = None)`. `run.json` records all of these.
  - `run_offline(clip, method, cfg, out_root=RUNS_DIR) -> Path`: returns the run directory `runs/<exp>/<clip_id with "/"→"__">/<method.name>/<run_id>/`. `run_id` is `YYYYmmdd-HHMMSS-<6 hex>`.
  - `run_json(...)` fields: config, `git_commit`, `git_dirty`, `versions{numpy, opencv, open3d, torch, transformers}`, `device`, `K` plus its source, `mask_source`, `landmark_source`, `landmark_strength`, `controls_used` (list of keys), `seed`, `clip.meta`.
  - `per_frame.jsonl` rows: `{t, coverage, coverage_gt, lost, update_ms, composite_ms, diagnostics}`.
  - `metrics.json` keys: `slip{median, p95, missing_frac, n_obs}`, `image_slip_px{median, p95}`, `distortion{…}`, `coverage{mean, frac_below_0_5}`, `coverage_gt{…}`, `jumps{count, per_100_frames}`, `pose{rot_deg_median, rot_deg_p95, trans_frac_median}`, `lost_frac`, `preservation_changed_px`, `timing_ms{update_p50, update_p95, render_p50, composite_p50}`, `startup_ms`. Keys that don't apply are `null`.
  - `write_video(path, frames: Iterable[np.ndarray], fps=30)`: tries the `avc1` codec, then `mp4v`.
  - Diagnostic video: shaded with `numbered_grid`, invalid in-mask pixels hatched. Presentation video: orange peel. `failures/`: the 5 worst frames by per-frame median slip, saved as PNGs.

- [ ] **Step 1: Write the failing tests.**
  - `test_oracle_run_zero_slip` (with `tiny_scene("cylinder", "turntable")` and `OracleMethod`): `metrics["slip"]["median"] < 1e-3`, `coverage_gt.mean > 0.99`, `preservation_changed_px == 0`, and `"gt_uv_frames" in run_json["controls_used"]`.
  - `test_frozen_method_has_slip`: a method that always returns frame-0 uv gives slip median > 0.05.
  - `test_empty_mask_frame_coverage_zero` (Review Focus 1): blank out the mask on frame 5; that row has coverage 0 and the run completes.
  - `test_run_json_provenance_keys`
- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement.** Placement is `clip.dense_gt.placement` when dense ground truth exists; otherwise `Placement.from_mask(clip.masks[cfg.mask_source][0])`. It is passed to `initialize` and stored in `run.json`. When the method `needs_K`, `K` comes from `RunConfig.intrinsics_mode` (`"dataset" | "estimated" | "guess"`) and `focal_perturb`, through `resolve_intrinsics` (Task 14); otherwise it is `None`. Until Task 14 exists, only `"dataset"` (`clip.K`) is supported. When `RunConfig.depth_source` is set, the runner fills `InitData.depth` via `cached_depth(clip, resolve_depth_model(clip, depth_source))`. Per frame:
  1. Call `update`.
  2. Call `validate_output`.
  3. Shade and composite.
  4. Compute per-frame metrics, streaming. Never hold all uv maps.
  5. Collect landmark samples with `sample_uv`.
  6. For dense ground truth, compute the per-frame median `‖uv − uv_ref‖` series for jumps.
- [ ] **Step 4: Run and confirm they pass.** Expected: 4 passed.
- [ ] **Step 5: Commit** (if authorized).

### Task 12: Replay runner (layer-1 clock)

**Files:**
- Create: `geometry/wrap3d/runner/replay.py`, `geometry/tests/test_runner_replay.py`

**Interfaces:**
- Consumes: `Clip`, `WrapMethod`, `RunConfig`.
- Produces:
  - `replay_schedule(step_seconds: Callable[[int], float], n_frames: int, fps=30.0) -> list[tuple[int, float, float]]`: `(frame, arrival, finish)` per processed frame. This is a pure function implementing layer 1's clock (`realtime_tracking/tracking/evaluate.py`): `arrival(k) = (k−1)/fps`, and the next frame is `max(last+1, floor(t·fps + 1e-9) + 1)`.
  - `run_replay(clip, method, cfg, repeats=3, out_root=RUNS_DIR) -> Path`: writes `replay.json` with `fps`, `latency_p50_ms`, `latency_p95_ms`, `startup_ms` (the median over repeats) and `label: "wrapping only, cached masks"`.

- [ ] **Step 1: Write the failing tests.**
  - `test_schedule_constant_50ms`: `step_seconds = lambda k: 0.05` over 10 frames gives processed frames starting `[0, 1, 2, 4, 5, 7]`.
  - `test_schedule_fast_method_every_frame`: 0.01 s processes every frame.
  - `test_latency_definition`: latency = finish − arrival.
- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement.** `run_replay` times real `update` calls with `time.perf_counter` and feeds them to the schedule. The docstring credits layer 1's evaluator.
- [ ] **Step 4: Run and confirm they pass.** Expected: 3 passed.
- [ ] **Step 5: Commit** (if authorized).

### Task 13: Report tables

**Files:**
- Create: `geometry/wrap3d/runner/report.py`, `geometry/scripts/report.py`, `geometry/tests/test_report.py`

**Interfaces:**
- Consumes: run directories.
- Produces: `collect_runs(exp, root=RUNS_DIR) -> list[dict]` (the latest run per clip × method × label) and `markdown_table(rows, columns: list[str]) -> str`. Every row shows `landmark_strength` and `controls` ("control" when non-empty), and cells for missing runs are empty. `scripts/report.py --exp exp1` writes `geometry/results/exp1_tables.md`.

- [ ] **Step 1: Write the failing test.** `test_markdown_table_marks_controls_and_strength`: two fake `metrics.json`/`run.json` pairs, one of them using controls.
- [ ] **Step 2: Run and confirm it fails.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run and confirm it passes.**
- [ ] **Step 5: Commit** (if authorized).

---

## Phase 5: Models, intrinsics, real data and ground-truth adapters

### Task 14: Depth models and intrinsics estimation (verification items)

**Files:**
- Create: `geometry/wrap3d/depth.py`, `geometry/wrap3d/intrinsics.py`, `geometry/scripts/calibrate.py`, `geometry/scripts/cache_depth.py`, `geometry/tests/test_depth_intrinsics.py`

**Interfaces:**
- Consumes: `Intrinsics`, `Open3DRaycastRenderer`, `make_plane`, `checkerboard`.
- Produces:
  - `@dataclass DepthResult(depth: (H,W) float32, kind: Literal["metric_Z", "relative_inverse"], model_id: str, focal_px: float | None, device: str, ms: float)`
  - `class DepthModel`: `DepthModel.load(name: Literal["depthpro", "dav2_rel_small", "dav2_metric_indoor_small", "dav2_metric_outdoor_small"], device=None)`; `.predict(rgb) -> DepthResult`.
    - Model ids: `apple/DepthPro-hf`, `depth-anything/Depth-Anything-V2-Small-hf`, `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`, `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf`. The last two are to be verified.
  - `rescale_depth_to_focal(depth, f_model, f_run) -> depth`, returning `depth · f_run / f_model`.
  - `estimate_from_first_frame(clip, cache_dir=CACHE/"intrinsics") -> Intrinsics`, with source `estimated:depthpro@frame0`.
  - `resolve_intrinsics(clip, mode: Literal["dataset", "estimated", "guess"], perturb: float | None = None) -> Intrinsics`
  - `calibrate_checkerboard(images, pattern=(9, 6), square=0.025) -> Intrinsics` (source `calibrated:<name>`).
  - `cached_depth(clip, model_name, t=0) -> DepthResult`, cached under `data/cache/depth/<clip>/<model>/<t>.npz`.
  - `resolve_depth_model(clip, source: Literal["depthpro", "dav2_metric", "dav2_rel_small"]) -> str`: maps `"dav2_metric"` to `dav2_metric_indoor_small` or `dav2_metric_outdoor_small` by `clip.meta["scene_type"]`, and passes the other names through. Experiments 2 and 3 use only this to choose a checkpoint.

- [ ] **Step 1: Write the failing tests.**
  - `test_rescale_depth_to_focal`
  - `test_resolve_guess_logs_source`
  - `test_calibrate_recovers_K`: render a checkerboard plane at 12 poses with the renderer and `f = 600`. Recovered `fx` is within 1%.
  - `@slow test_depthpro_mps_fp16`: one 480p frame, < 18 GB, returns a finite `focal_px`, `kind == "metric_Z"`.
  - `@slow test_depthpro_depth_proportional_to_focal`: read the transformers `post_process_depth_estimation` source and assert the depth formula is linear in the focal length. If it isn't, follow spec §6.2's fallback and change `cached_depth`'s key to include the focal length.
  - `@slow test_dav2_metric_ids_load`
- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement.**
  - Depth Pro: try `DepthProForDepthEstimation.from_pretrained(id, use_fov_model=True)`, read `post_process_depth_estimation(...)[0]["focal_length"]`, and use fp16 on MPS.
  - On any MPS failure, fall back to CPU, log it, and set `device="cpu"`.
  - If Depth Pro cannot run at all, stop and report to the user. Install MoGe only after approval (spec §6.1).
- [ ] **Step 4: Ask approval to download the models.** Download sizes:
  - Depth Pro: about 1.9 GB, to verify.
  - DA-V2 Small: about 100 MB.
  - Metric Small ×2: about 100 MB each.
- [ ] **Step 5: Run.** `python -m pytest tests/test_depth_intrinsics.py --runslow -v`. Expected: all pass. Record each model's MPS/CPU status and `ms` in the README.
- [ ] **Step 6: Commit** (if authorized).

### Task 15: DAVIS reader, cached masks, TAP-Vid adapter

**Files:**
- Create: `geometry/wrap3d/data/davis.py`, `geometry/wrap3d/data/masks.py`, `geometry/wrap3d/data/video.py`, `geometry/wrap3d/groundtruth/tapvid.py`, `geometry/scripts/download_tapvid.py`, `geometry/scripts/cache_masks.py`, `geometry/scripts/inspect_instances.py`, `geometry/scripts/build_landmarks.py`, `geometry/tests/test_davis_tapvid.py`

**Interfaces:**
- Consumes: `Clip`, `LandmarkSet`; layer 1's `Sam3Detector` and `EdgeTamTracker` (imported read-only via `sys.path`).
- Produces:
  - `DAVIS_ROOT = REPO / "realtime_tracking/data/ref_davis17"`
  - `load_davis(name, instance_id: int, root=DAVIS_ROOT) -> Clip`: id `davis/<name>[#<instance>]`, `masks["gt"]`, 30 fps replay timestamps, `K=None`, `meta.target_instance`.
  - `save_masks(clip_id, source, masks)` and `load_masks(clip_id, source) -> list[np.ndarray]`: `np.packbits` npz under `data/cache/masks/`.
  - `cache_edgetam_masks(clip, prompt) -> list[np.ndarray]`: SAM 3 on frame 0, then EdgeTAM `start`/`step` over every frame offline. Saves overlays to `data/cache/masks/<clip>/edgetam_overlay/`.
  - `load_video(path_or_dir, fps=None) -> Clip`
  - `load_tapvid(path) -> dict[str, dict(points: (N,T,2), occluded: (N,T), video_shape)]`
  - `tapvid_overlay(name, tapvid, clip, scale_mode, out_png)`
  - `tapvid_to_landmarks(name, tapvid, clip, scale_mode: Literal["norm_x_size", "norm_x_size_minus_half"], erode_px=3) -> LandmarkSet`, with `strength="human_flow_assisted"`, the on-target track count in `notes`, and `"weak"` in `notes` when there are fewer than 5 tracks. `scale_mode` has no default; the caller must pass the mode confirmed by the overlay.
- Instance ids and prompts are recorded in `geometry/wrap3d/data/davis_targets.py`, filled from the overlay inspection in Step 6:
  `DAVIS_TARGETS = {"car-roundabout": [(id, "a car")], "car-shadow": [(id, "a white car")], "bmx-trees": [(id_bike, "a bicycle"), (id_rider, "a cyclist")], "dance-twirl": [(id, "a person")], "lab-coat": [(id, "<phrase>")]}`

- [ ] **Step 1: Write the failing tests.**
  - `test_load_davis_fixture`: a fake 3-frame palette PNG directory.
  - `test_masks_cache_roundtrip`
  - `test_tapvid_in_mask_filter`: a fake pickle with 6 tracks, 2 starting inside the mask, gives 2 landmarks and `"weak"` in `notes`.
  - `test_tapvid_requires_scale_mode` (Review Focus 3): calling without `scale_mode` raises `TypeError`.
  - `test_tapvid_occluded_state`
- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run and confirm they pass.** Expected: 5 passed.
- [ ] **Step 5: Ask approval, then download.**
  - DAVIS: `python ../realtime_tracking/download_ref_davis.py car-roundabout car-shadow bmx-trees dance-twirl lab-coat`, via range requests. The command's existing behaviour stays the same.
  - TAP-Vid-DAVIS: `scripts/download_tapvid.py` fetches `tapvid_davis.zip` from the URL in the `google-deepmind/tapnet` TAP-Vid README. Check the URL there; it is believed to be `https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip`.
  - Add both to the README "Data" table.
- [ ] **Step 6: Inspect instances.** `python scripts/inspect_instances.py <clip>` writes one overlay PNG per palette id. Fill in `DAVIS_TARGETS` per clips §DAVIS.
- [ ] **Step 7: Check the TAP-Vid convention.** `python scripts/build_landmarks.py tapvid --check car-shadow` writes overlays for both `scale_mode`s on frames 0 and 20. Pick the mode whose points sit on the same physical features in the 256×256 and 480p frames. Record the choice and the evidence PNG path in `build_landmarks.py`'s `TAPVID_SCALE_MODE` constant and its comment.
- [ ] **Step 8: Build the landmarks.** `python scripts/build_landmarks.py tapvid --all` writes `annotations/davis__<clip>[#id]/tapvid.json`. Expected: per-clip on-target counts printed and weak clips flagged.
- [ ] **Step 9: Cache masks.** `python scripts/cache_masks.py davis --all` (SAM 3 + EdgeTAM, fp16 as in layer 1; slow). Check the overlays by eye.
- [ ] **Step 10: Commit** (if authorized), including `annotations/`.

### Task 16: TMT and POT-280 readers, corner landmarks

**Files:**
- Create: `geometry/wrap3d/data/tmt.py`, `geometry/wrap3d/data/pot280.py`, `geometry/wrap3d/groundtruth/corners.py`, `geometry/scripts/download_tmt_pot.py`, `geometry/tests/test_corners.py`, `geometry/tests/fixtures/tmt_gt_head.txt`, `geometry/tests/fixtures/pot_gt_head.txt`

**Interfaces:**
- Consumes: `Clip`, `LandmarkSet`, `save_masks` and `cache_edgetam_masks` (Task 15).
- Produces:
  - `load_tmt(name: Literal["dl_bookI_s1", "dl_mugIII_s1", "dl_bookIII_s1"], root=DATA/"tmt") -> Clip`, with `masks["quad_from_corners"]` and `meta.corners` (T,4,2).
  - `load_pot(seq: str, root=DATA/"pot280") -> Clip`, with `meta.corners` and `meta.flags`.
  - `corners_to_landmarks(clip_id, corners: (T,4,2), planar: bool, flags: (T,) | None = None, grid=4, source: str = "tmt_corners") -> LandmarkSet`. Strength is `exact`. If `planar`, a 4×4 interior grid is added via each frame's `cv2.getPerspectiveTransform` from the unit square. Flagged-invalid or occluded frames are marked `occluded`.
  - `quad_mask(corners_t, size) -> (H,W) bool`

- [ ] **Step 1: Ask approval, then download.**
  - TMT Book I raw sequence and ground truth from the clips guide's download page. Follow the page's links by hand once and record the exact file URLs in `download_tmt_pot.py`.
  - POT-280: `annotation.zip` (about 4 MB), plus the V06 pack from Google Drive. Try a scripted download with `gdown`, pinned. If it fails, ask the user to download manually and document the path.
  - Inspect the corner file format (order, delimiter, indexing) and copy the first 5 rows into the fixtures.
- [ ] **Step 2: Write the failing tests.**
  - `test_parse_tmt_fixture`, `test_parse_pot_fixture` (with flags).
  - `test_homography_grid_exact`: corners generated from a known H; interior points equal H applied to the unit grid (< 1e-6 px).
  - `test_nonplanar_corners_only`: `planar=False` gives 4 landmarks.
  - `test_quad_mask_area`.
- [ ] **Step 3: Run and confirm they fail.**
- [ ] **Step 4: Implement.** Record the parsed format in the readers' docstrings.
- [ ] **Step 5: Run and confirm they pass.** Expected: 5 passed.
- [ ] **Step 6: Download and cache the rest.** Download TMT Mug III and Book III (after approval). Build corner landmarks for all TMT clips and the two POT V06 variants chosen after previewing them, recording the choice and reason in the README. Cache `edgetam_cached` masks with the prompts from clips §TMT and §POT-280, and check the overlays.
- [ ] **Step 7: Commit** (if authorized).

### Task 17: YCB-Video reader and mesh ground truth

**Files:**
- Create: `geometry/wrap3d/data/ycbv.py`, `geometry/scripts/download_ycbv.py`, `geometry/tests/test_ycbv.py`

**Interfaces:**
- Consumes: `Mesh`, `Open3DRaycastRenderer`, `dense_gt_frame`, `landmarks_from_mesh` (Task 8), `Placement`.
- Produces:
  - `load_ycbv_scene(root, scene_id: int, obj_id: int, frame_range: tuple[int, int] | None = None) -> Clip`
    - `K` comes from `scene_camera.json`, with `source="dataset"`. Raise if `cam_K` varies within the scene.
    - `masks["gt"]` comes from `mask_visib`.
    - `meta["sensor_depth"]` is a lazy accessor; depth in mm is multiplied by `depth_scale` from `scene_camera.json`.
    - `dense_gt` is rendered from `models/obj_{obj_id:06d}.ply` at `cam_R_m2c`/`cam_t_m2c`. Millimetres are converted to metres throughout.
    - Landmarks are stored under `landmarks["ycbv_render"]`.
  - `ycbv_dense_gt_cache(clip)`: writes `data/cache/ycbv/<scene>_<obj>/gt/*.npz`.

- [ ] **Step 1: List sizes and ask approval.** `python scripts/download_ycbv.py --list` uses `huggingface_hub.HfApi().list_repo_tree("bop-benchmark/datasets", path_in_repo="ycbv", repo_type="dataset", expand=True)` and prints file sizes. Choose the smallest archive that contains test scenes plus `ycbv_models`. If the total is over 10 GB, ask the user before downloading.
- [ ] **Step 2: Write the failing tests.**
  - `test_load_ycbv_fixture`: a tiny BOP-format directory written in the test, with one triangle-mesh PLY, 2 frames and a known pose.
  - `test_constant_K_asserted`.
  - `@slow test_real_pose_reprojects_onto_mask_visib`: IoU > 0.9 on one frame.
- [ ] **Step 3: Run and confirm they fail.**
- [ ] **Step 4: Implement.**
- [ ] **Step 5: Run and confirm they pass.** Expected: 2 passed (3 with `--runslow`).
- [ ] **Step 6: Download and select scenes.** Download the approved subset. Pick at most 3 (scene, object) pairs per clips §Ground-truth-labelled datasets: one textured object with ≥ 30° rotation over the clip, plus one symmetric or low-texture contrast. Pick by computing each pair's total rotation from `scene_gt.json`. Record the choices in `ycbv.py`'s `YCBV_SELECTION` and in the README.
- [ ] **Step 7: Commit** (if authorized).

### Task 18: Kubric MOVi-E subset (convert once)

**Files:**
- Create: `geometry/scripts/convert_kubric.py`, `geometry/wrap3d/data/kubric.py`, `geometry/tests/test_kubric.py`

**Interfaces:**
- Consumes: `Clip`, `DenseGTFrame`, `Placement`.
- Produces:
  - The converter output `data/kubric/<scene_id>/`: `rgb/*.png`, `mask.npz` (the chosen object's segmentation), `depth.npz`, `object_coordinates.npz` (if available), `K.json`, `poses.json` (object and camera per frame), `scene.json`.
  - `load_kubric(scene_dir) -> Clip`, with `dense_gt` computed by Task 8's rule (`uv_ref` via the frame-0 pose, with a depth test) and `landmarks["kubric"]`.

- [ ] **Step 1: Make the throwaway environment.** Create `geometry/data/.kubric_env` (gitignored) with `python3.12 -m venv` and `pip install tensorflow tensorflow-datasets gcsfs`; ask approval for the install size. Check whether MOVi-E is reachable at `gs://kubric-public/tfds` following the Kubric repository's README.
- [ ] **Step 2: Convert one scene.** Choose scenes where one large rigid object (≥ 5% of pixels) moves. Run `convert_kubric.py --n 1` inside the throwaway env. Intrinsics are `fx = focal_length / sensor_width · W`, from the metadata.
- [ ] **Step 3: If Step 1 or 2 fails, drop Kubric.** Add a dated note to clips §Ground-truth-labelled datasets and the README, mark the task as dropped, and skip to Task 19.
- [ ] **Step 4: Write the failing test.** `test_load_kubric_fixture`: a fixture written in the test, where `uv_ref` is constant for a tracked object point.
- [ ] **Step 5: Implement `load_kubric`, then run it.** Expected: pass.
- [ ] **Step 6: Convert the rest.** Convert about 10 scenes and record their ids in the README.
- [ ] **Step 7: Commit** (if authorized). Converter and loader only; no data.

### Task 19: CoTracker3 pseudo-labels, contact sheets, click tool

**Files:**
- Create: `geometry/wrap3d/groundtruth/cotracker.py`, `geometry/wrap3d/groundtruth/contact_sheet.py`, `geometry/wrap3d/groundtruth/click_tool.py`, `geometry/scripts/click_landmarks.py`, `geometry/tests/test_cotracker_tools.py`
- Modify: `geometry/scripts/build_landmarks.py` (add the `cotracker` subcommand)

**Interfaces:**
- Consumes: `LandmarkSet`, `Clip`, TAP-Vid landmarks (Task 15).
- Produces:
  - `COTRACKER_COMMIT = "<sha>"`: the current `main` commit of `facebookresearch/co-tracker`, looked up once and pinned.
  - `load_cotracker(device=None)` via `torch.hub.load(f"facebookresearch/co-tracker:{COTRACKER_COMMIT}", "cotracker3_offline")`.
  - `track_points(model, frames, queries: (N,3) [t, x, y]) -> (tracks (N,T,2), visible (N,T))`
  - `round_trip_filter(fwd_tracks, rev_tracks, seeds, tol_px=2.0) -> keep (N,) bool`: a pure function.
  - `validate_on_tapvid(model, clip_ids) -> dict(median_px, p95_px)`: query TAP-Vid points at their first visible frame and measure error on visible frames.
  - `pseudo_label(model, clip, mask_source, n=30, error=dict) -> LandmarkSet`, with `source="cotracker3_pseudo"`, `strength="pseudo"`, `annotator=f"cotracker3@{COTRACKER_COMMIT}"` and `pseudo_label_error_px=error`.
  - `contact_sheet(clip, landmarks, out_png, crop=48, every=5)`
  - `class ClickTool`: matplotlib-based. Keys `v` (visible, then click), `o` (occluded), `x` (out of frame), `n`/`p` (next/previous landmark), `→`/`←` (±5 frames), `s` (save). It can be pre-filled from a `LandmarkSet`. The handlers are pure methods (`on_key(key)`, `on_click(x, y)`) so they can be unit-tested. It saves with `source="human"`, `strength="human"`, and `annotator` from the `--annotator` argument.

- [ ] **Step 1: Write the failing tests.**
  - `test_round_trip_filter`: tracks returning within 1.5 px are kept and within 3 px are dropped.
  - `test_pseudo_label_metadata` (with the model mocked).
  - `test_click_tool_state_machine`: press `v`, click (10, 20), press `→`, press `o`, then save. The JSON has frame 0 visible at (10, 20) and frame 5 occluded.
  - `test_contact_sheet_writes_png`.
  - `@slow test_cotracker_runs_on_car_shadow`.
- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run and confirm they pass.** Expected: 4 passed (5 with `--runslow`).
- [ ] **Step 5: Ask approval, then validate.** Download the CoTracker3 weights (about 100 MB, to verify). Run `python scripts/build_landmarks.py cotracker --validate`. It prints median and p95 px over the five DAVIS clips and saves them to `annotations/cotracker3_validation.json`.
- [ ] **Step 6: Pseudo-label the mug.** `python scripts/build_landmarks.py cotracker --clip tmt/dl_mugIII_s1` (and `tmt/dl_bookIII_s1` only if POT is unavailable). Render contact sheets and review them. Record flagged tracks in `notes`; never edit tracks silently.
- [ ] **Step 7: Commit** (if authorized), including `annotations/`.

---

## Phase 6: Experiment 1

### Task 20: Shared LK feature tracker

**Files:**
- Create: `geometry/wrap3d/features.py`, `geometry/tests/test_features.py`

**Interfaces:**
- Produces: `class LKTracker(max_corners=300, quality=0.01, min_distance=8, erode_px=5, fb_thresh=1.0, win=21, levels=3)` with:
  - `.detect(gray, mask, existing: (M,2) | None = None) -> (N,2)`: respects `min_distance` from existing points.
  - `.track(prev_gray, gray, pts, mask) -> (new_pts (N,2), ok (N,) bool)`: forward-backward check, and a point is dropped if it lands outside `mask`.

- [ ] **Step 1: Write the failing tests.**
  - `test_tracks_synthetic_translate`: on `tiny_scene("plane", "translate")`, tracked points match the true projection with median < 0.5 px over 10 frames.
  - `test_fb_check_drops_points_leaving_mask`.
  - `test_detect_respects_existing_spacing`.
- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement** with `cv2.goodFeaturesToTrack` and `cv2.calcOpticalFlowPyrLK`.
- [ ] **Step 4: Run and confirm they pass.** Expected: 3 passed.
- [ ] **Step 5: Commit** (if authorized).

### Task 21: `bbox` and `homography` methods

**Files:**
- Create: `geometry/wrap3d/methods/bbox.py`, `geometry/wrap3d/methods/homography.py`, `geometry/tests/test_exp1_bbox_homography.py`

**Interfaces:**
- Consumes: `WrapMethod`, `InitData`, `WrapOutput`, `Placement`, `LKTracker`.
- Produces:
  - `BBoxMethod(repeats=4)`, `name="bbox"`: `uv_t(p) = (p − c_t) / (diag(bbox_t) / repeats)`, where `c_t` and `bbox_t` come from the current mask. It recomputes placement each frame, the naive baseline (spec §8.1). Valid = mask.
  - `HomographyMethod(tracker: LKTracker | None = None, ransac_px=3.0, redetect_frac=0.5)`, `name="homography"`: composes `H_{0→t}`. `uv_t(p) = placement.uv_of_pixels(H_{0→t}⁻¹ p)`, valid where the mapped point lies in the initial mask and the current mask. Fewer than 4 tracks means `lost=True` and an invalid output. Diagnostics: `n_tracks`, `n_inliers`.

- [ ] **Step 1: Write the failing tests.**
  - `test_bbox_frame0_equals_placement`.
  - `test_homography_plane_translate_slip` and `test_homography_plane_tilt_slip`: sanity gates through `run_offline` on `tiny_scene`; slip median < 0.02 tiles.
  - `test_homography_too_few_tracks_lost` (Review Focus 4): with the mask shrunk to empty after frame 2, the method returns lost and doesn't raise.
- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run and confirm they pass.** Expected: 4 passed.
- [ ] **Step 5: Commit** (if authorized).

### Task 22: `mesh2d` method and 2D rasterizer

**Files:**
- Create: `geometry/wrap3d/methods/raster2d.py`, `geometry/wrap3d/methods/mesh2d.py`, `geometry/tests/test_exp1_mesh2d.py`

**Interfaces:**
- Consumes: `LKTracker`, `WrapMethod`, `Placement`.
- Produces:
  - `rasterize_2d(verts: (V,2), faces: (F,3), attrs: (V,k), height, width, face_ok: (F,) bool | None = None) -> (attr_map (H,W,k) NaN-where-empty, tri_id (H,W))`: vectorized over triangle bounding boxes.
  - `signed_areas(verts, faces) -> (F,)`
  - `Mesh2DMethod(tracker=None)`, `name="mesh2d"`: Delaunay (`scipy.spatial.Delaunay`) on the frame-0 features with fixed topology. Vertex uv = `placement.uv_of_pixels(frame-0 position)`. A face is invalid if any vertex track is lost or its signed area's sign differs from frame 0. Valid = rasterized ∩ mask. Diagnostics: `n_faces_valid`, `n_foldovers`.

- [ ] **Step 1: Write the failing tests.**
  - `test_rasterize_affine_attr_exact`: an attribute linear in (x, y) is reproduced to < 1e-5.
  - `test_rasterize_no_cross_triangle_bleed`.
  - `test_foldover_invalidates_face`.
  - `test_mesh2d_cylinder_turntable_runs`: through `run_offline`; coverage decreases and there is no exception.
- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run and confirm they pass.** Expected: 4 passed.
- [ ] **Step 5: Commit** (if authorized).

### Task 23: `flow` method

**Files:**
- Create: `geometry/wrap3d/methods/flow.py`, `geometry/tests/test_exp1_flow.py`

**Interfaces:**
- Consumes: `WrapMethod`, `Placement`.
- Produces: `FlowMethod(algo: Literal["dis", "farneback"] = "dis", fb_abs=1.0, fb_rel=0.05)`, `name="flow"` or `"flow_farneback"`.
  - It keeps the previous gray frame, `uv_prev` and `valid_prev`.
  - It computes flow `t→t−1` and `t−1→t`, then `uv_t = remap(uv_prev, p + flow_{t→t−1})`, bilinear on unwrapped coordinates. A sample is invalid if any of its 4 neighbours is invalid.
  - Valid = in the current mask, source valid, and `‖flow_{t→t−1}(p) + flow_{t−1→t}(p + flow_{t→t−1}(p))‖ < fb_abs + fb_rel·‖flow‖`.
  - DIS uses `cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)`.

- [ ] **Step 1: Write the failing tests.**
  - `test_flow_translate_slip`: sanity gate, `tiny_scene("plane", "translate")` with 12 frames, plus the 30-frame catalog version under `--runslow`; median slip < 0.05 tiles.
  - `test_newly_exposed_pixels_invalid`: on cylinder × turntable, pixels whose `uv_ref` is NaN are invalid in the method output in ≥ 95% of cases.
  - `test_no_rgb_rewarp`: the method never reads its own previous output image. Assert the method's state has no RGB buffer besides the previous gray frame.
- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run and confirm they pass.** Expected: 3 passed.
- [ ] **Step 5: Commit** (if authorized).

### Task 24: Run Experiment 1 and write it up

**Files:**
- Create: `geometry/scripts/run_exp1.py`, `geometry/wrap3d/runner/matrix.py`, `geometry/results/exp1.md`
- Modify: `geometry/README.md` (the "Running" section)

**Interfaces:**
- Consumes: every loader, every Exp 1 method, `run_offline`, `run_replay`, `report`.
- Produces:
  - `EVAL_MATRIX: dict[str, list[ClipSpec]]` per experiment, transcribed from the clips §First evaluation batch table. `ClipSpec(loader: str, args: dict, mask_sources: list[str], landmark_source: str, dev: bool)`.
  - `iter_clips(exp) -> Iterator[tuple[Clip, ClipSpec]]`: clips whose data is missing (for example Kubric dropped) are skipped with a printed reason and listed in the report.

- [ ] **Step 1: Write the failing test.** `test_matrix_matches_clip_guide`: parse the table in `../evaluation_clips.md` and assert every row with ✓ under "Exp 1" appears in `EVAL_MATRIX["exp1"]`.
- [ ] **Step 2: Run it, implement `matrix.py`, run it again.** Expected: pass.
- [ ] **Step 3: Tune on the development clips only.** Run `python scripts/run_exp1.py --dev`. Tune only the builder-left defaults (LK window, pyramid levels). Freeze the values in `features.py` with a comment naming the development runs used.
- [ ] **Step 4: Run the full matrix.** `python scripts/run_exp1.py --all`, covering every method × every evaluation clip × mask source. Then `python scripts/run_exp1.py --replay --all`, 3 repeats. Expected: run directories for every combination, or listed skips.
- [ ] **Step 5: Write the report.** `python scripts/report.py --exp exp1`. Write `results/exp1.md` in plan §"Suggested execution order and write-up" format: hypothesis, controlled variables, implementation, measurements (link the tables), failure examples (link `failures/` PNGs and videos), decision. Mark the decision "proposed — for team review".
- [ ] **Step 6: Commit** (if authorized). Code only; `results/` only if the user asks.

---

## Phase 7: Experiment 2

### Task 25: Primitive fitting

**Files:**
- Modify: `geometry/wrap3d/mesh.py` (append the fits)
- Create: `geometry/tests/test_mesh_fits.py`

**Interfaces:**
- Produces:
  - `fit_plane(points, iters=500, thresh_frac=0.01, seed=0) -> PlaneFit(normal, d, inliers)`
  - `fit_cylinder(points, iters=500, seed=0) -> CylinderFit(point, axis, radius, inliers)`
  - `fit_ellipsoid(points) -> EllipsoidFit(center, axes, R)`: raises `ValueError` if not positive-definite.
  - Each fit has `.to_mesh(points, n=64) -> Mesh`, clipped to the observed points' extent along its parameterization.

- [ ] **Step 1: Write the failing tests.** On 2000 noisy samples (σ = 1% of size) with 20% outliers:
  - `test_fit_plane`: normal within 1°.
  - `test_fit_cylinder`: radius within 2%, axis within 2°.
  - `test_fit_ellipsoid`: axes within 3%, using samples without outliers.
  - `test_fit_ellipsoid_degenerate_raises`: coplanar points raise.
- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run and confirm they pass.** Expected: 4 passed.
- [ ] **Step 5: Commit** (if authorized).

### Task 26: Experiment 2 harness, run and write-up

**Files:**
- Create: `geometry/wrap3d/exp2/__init__.py`, `geometry/wrap3d/exp2/harness.py`, `geometry/scripts/run_exp2.py`, `geometry/tests/test_exp2.py`, `geometry/results/exp2.md`

**Interfaces:**
- Consumes: `DepthModel`/`cached_depth`, `rescale_depth_to_focal`, `mesh_from_depth`, the fits, `Open3DRaycastRenderer`, `Placement`, `lookup`, `shade`, `triplanar`, the metrics, `depth_scale`.
- Produces:
  - `GEOMETRY_OPTIONS = ["plane_fit", "cylinder_fit", "ellipsoid_fit", "depthpro_mesh", "dav2_metric_mesh", "dav2_rel_oracle_mesh", "gt_mesh"]`. The last two are tagged control.
  - `MAPPINGS = ["projection", "triplanar"]`.
  - `build_geometry(option, clip, K) -> tuple[Mesh, dict(info)]`.
  - `evaluate_view(mesh, clip, K, k, mapping, scale_aligned: bool) -> dict`. Metrics: uv error median and p95 in tiles, distortion, `coverage_gt`, replacement L1/PSNR, excluded-pixel count.
    - The scale alignment `s` is applied about the camera center (plan §Experiment 2).
    - The frame-0 visibility rule for projection uses a 1% depth test against the mesh's own frame-0 render.
    - The replacement target is `shade(lookup(tex, uv_true))` with the same `shade` call.
  - `novel_view_panels(clip, options, angles=(−30, −15, 15, 30), out_dir)`: for DAVIS. Rotation is about the geometry centroid's vertical camera axis.
  - `run_exp2(clip, eval_frames, out_root)`: writes `runs/exp2/<clip>/<option>__<mapping>__<aligned|raw>/metrics.json` plus panels.
  - `select_eval_frames(clip) -> list[int]`: synthetic frames at true rotations closest to 5°, 15°, 30° and 45°, plus two translation frames; YCB-V frames at similar offsets.

- [ ] **Step 1: Write the failing tests.**
  - `test_gt_mesh_projection_zero_error`: on `tiny_scene("cylinder", "turntable")`, uv error median < 1e-3 tiles.
  - `test_scale_alignment_recovers`: the true mesh scaled ×1.3 about the camera center gives an aligned error < 1e-3 and a raw error > 0.05.
  - `test_unseen_surface_invalid_under_projection`: back-face pixels are invalid, and triplanar is valid there.
  - `test_replacement_target_zero_for_gt`: the true geometry's replacement L1 < 1e-6.
  - `test_controls_tagged`: `gt_mesh` and `dav2_rel_oracle_mesh` runs record `controls_used`.
- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run and confirm they pass.** Expected: 5 passed.
- [ ] **Step 5: Run the full matrix.** `python scripts/run_exp2.py --all`, covering every Exp 2 clip per `EVAL_MATRIX["exp2"]`: synthetic, YCB-V, and DAVIS (panels only). Then `python scripts/report.py --exp exp2`.
- [ ] **Step 6: Write up `results/exp2.md`** in the plan's format. Include two comparisons, geometry under fixed mapping and mapping under fixed geometry, and the aligned vs raw rows. Mark the decision "proposed".
- [ ] **Step 7: Commit** (if authorized).

---

## Phase 8: Experiment 3

### Task 27: `pnp` method

**Files:**
- Create: `geometry/wrap3d/methods/pnp.py`, `geometry/tests/test_exp3_pnp.py`

**Interfaces:**
- Consumes: `LKTracker`, `mesh_from_depth`, `Open3DRaycastRenderer`, `cached_depth`, `rescale_depth_to_focal`, `Placement.uv_from_points`, `WrapMethod`.
- Produces: `PnPMethod(depth_source: Literal["depthpro", "dav2_metric", "gt_depth", "gt_mesh"] = "depthpro", n_features=(100, 300), holdout=0.2, seed=0)`, `name="pnp"`, `needs_K=True`. It reads its depth from `init.depth` (Task 6's optional field, filled by the runner from `RunConfig.depth_source`, Task 11).
  - **`initialize`:**
    - Depth comes from `init.depth` rescaled to `init.K` with `rescale_depth_to_focal`, or from `controls["gt_depth"]`, or from the `controls["gt_mesh"]` mesh (expressed in `C_0`).
    - Build the mesh.
    - Detect features (`LKTracker`, eroded mask). Only features with finite, positive depth get a 3D point (Review Focus 2).
    - Hold out 20% with a seeded RNG.
    - Render the frame-0 depth for the visibility rule.
  - **`update`:** spec §8.3 steps 1–6, using `cv2.solvePnPRansac(flags=cv2.SOLVEPNP_SQPNP, reprojectionError=3.0, useExtrinsicGuess=True)` then `cv2.solvePnPRefineLM`.
    - Lost if fewer than 4 points are available (checked before calling OpenCV), inliers < 15, inlier ratio < 0.3, or the median reprojection error > 4 px.
    - Re-detect at < 50% of live tracks; new 3D points come from ray-casting at the current pose.
  - **Diagnostics:** `n_tracks`, `n_inliers`, `inlier_ratio`, `reproj_median_px`, `heldout_reproj_median_px`, `timings_ms{track, pnp, refine, render}`.

- [ ] **Step 1: Write the failing tests.**
  - `test_pnp_gt_depth_turntable_gate`: rotation error < 1° and slip < 0.02 tiles on `tiny_scene("cylinder", "turntable")` with `controls={"gt_depth": ...}`.
  - `test_pnp_lowtexture_declares_lost`: on the low-texture tiny scene, any frame with inliers < 15 has `lost=True` and all-invalid output; no frame is valid while `rot_err > 10°`.
  - `test_pnp_fewer_than_4_points_no_exception` (Review Focus 4).
  - `test_pnp_nonfinite_depth_features_skipped` (Review Focus 2).
  - `test_heldout_not_used_in_pnp`: held-out ids never appear in the inlier set.
- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run and confirm they pass.** Expected: 5 passed.
- [ ] **Step 5: Commit** (if authorized).

### Task 28: `pnp_photometric` variant

**Files:**
- Create: `geometry/wrap3d/methods/photometric.py`, `geometry/tests/test_exp3_photometric.py`

**Interfaces:**
- Consumes: `PnPMethod`, `Open3DRaycastRenderer`.
- Produces:
  - `refine_pose_photometric(ref_gray, ref_pts_obj: (M,3), ref_vals: (M,), gray, K, T_init, iters=5, levels=2, huber=0.1) -> tuple[T, dict(residual_before, residual_after, iters_run)]`. Gauss-Newton on se(3) with a left-multiplicative update. Intensities are in [0, 1].
  - `PnPPhotometricMethod(**pnp_kwargs)`, `name="pnp_photometric"`: subclasses `PnPMethod`; after PnP it calls `refine_pose_photometric` with frame-0 object pixels subsampled to ≤ 5000.

- [ ] **Step 1: Write the failing tests.**
  - `test_refine_reduces_rotation_error`: on textured synthetic turntable frame 6, starting from the true pose perturbed by 2° and 1 cm, the rotation error falls by > 50%.
  - `test_refine_no_worse_when_exact`: starting from the true pose, the error stays < 0.1°.
- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run and confirm they pass.** Expected: 2 passed.
- [ ] **Step 5: Commit** (if authorized).

### Task 29: Run Experiment 3, write-up, decision-log evidence

**Files:**
- Create: `geometry/scripts/run_exp3.py`, `geometry/results/exp3.md`
- Modify: `geometry/3d_wrapping_plan.md` (decision log, rows 4 and 5: evidence only), `geometry/README.md`

**Interfaces:**
- Consumes: `EVAL_MATRIX["exp3"]`, `resolve_intrinsics`, `PnPMethod`, `PnPPhotometricMethod`, `run_offline`, `run_replay`, `report`, Experiment 1's run directories.

- [ ] **Step 1: Tune on the development clips.** `python scripts/run_exp3.py --dev`. Freeze only builder-left defaults. The PnP thresholds in Global Constraints stay unchanged unless the development runs show them unusable, in which case stop and report to the user before changing them.
- [ ] **Step 2: Run the full matrix.**
  - `python scripts/run_exp3.py --all`. Conditions:
    - depth source ∈ {depthpro, dav2_metric, gt_depth (synthetic, YCB-V), gt_mesh (synthetic, YCB-V)};
    - intrinsics ∈ {dataset where available, estimated, guess};
    - ±20% focal on `synthetic/cylinder_turntable_seed1`, one YCB-V selection, and `davis/car-roundabout`;
    - `pnp_photometric` on `davis/car-shadow`, `synthetic/cylinder_lighting_seed1` and `synthetic/cylinder_turntable_seed1`.
  - Then `--replay --all`, 3 repeats.
- [ ] **Step 3: Generate tables.** `python scripts/report.py --exp exp3`. Include a combined Exp 1 vs Exp 3 table (slip, coverage, runtime) on the shared clips, during translation and moderate rotation.
- [ ] **Step 4: Write up `results/exp3.md`** in the plan's format. Include the lost-frame fraction and failure examples. Mark the decision "proposed".
- [ ] **Step 5: Add evidence to decision-log rows 4 and 5** in `3d_wrapping_plan.md`: the run directories and the measured focal sensitivity and render times. Leave **Status** as "Open — evidence added, pending team review". Do not edit `PROPOSAL.md`.
- [ ] **Step 6: Run the whole suite.** `python -m pytest --runslow`. Expected: all pass. Report any skips with their reasons.
- [ ] **Step 7: Commit** (if authorized).
