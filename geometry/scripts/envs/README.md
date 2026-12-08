# Isolated pre-pass environments

Models that cannot share the main environment run here, one environment each under
`geometry/data/envs/<name>` (gitignored). They cannot import `wrap3d`, so they exchange plain
files with it. Replay timing from these caches is labelled "pre-pass timing, no contention".

## Inputs (written from the main environment)

```
python -c "from wrap3d.prepass import export_inputs; export_inputs(clip, 'data/exports', mask_source=...)"
```

writes `data/exports/<clip id, "/" -> "__">/` with `full/`, `masked/` (gray 128 outside the
mask eroded by 5 px), `masked_blur/` (background Gaussian sigma 15), `mask/` (eroded mask, 0/255),
all as `{t:06d}.png` by source frame index, and `manifest.json` (clip_id, n_frames, size,
timestamps, K, modes, erode_px, gray, blur_sigma, file patterns). Clip ids are the windowed
ids (e.g. a YCB-V window), so frame `t` is the clip's index.

## Outputs (written by each environment's script)

`data/cache/<model>/<clip id, "/" -> "__">/<variant>/`:

- `ff3d/<model>/.../<variant>/` for CUT3R, VGGT and MASt3R: variant `full` (no mask, one per clip)
  and `<input_mode>@<mask source>` for the masked modes (`masked@gt`, `masked_blur@edgetam_cached`),
  so a clip run with two mask sources (DAVIS `car-roundabout`) keeps two masked caches. `meta.json`
  carries `input_mode` and `mask_source`, which `prepass_run_info` compares with the run's source.
  `densepose/.../default/` for DensePose.
- `meta.json`: `model`, `commit` (or `weights`), `python_version`, `device`, `input_mode`,
  `n_frames_expected`.
- `frames/{t:06d}.npz`: keys per model (defined in that model's section).
- `timing.json`: `{"ms": [per-frame ms, null where not run], "peak_mem_mb": float}`. Flush it
  after every frame so a crash leaves a usable partial cache.

A missing or partial cache is not an error: the reading method reports `lost` for absent frames,
nothing is interpolated, and `run.json` records `prepass_incomplete: true`.
Cross-frame alignment (VGGT chunks, FF3D scale) runs in the main environment, not here.

## Video Depth Anything streaming (Task B1, deferred)

Deferred by ruling Q20: spec §8.4 compares Video Depth Anything (`vits`, streaming mode) only if
depth jitter limits Experiment 4, judged from B3's depth-source rows. Nothing is installed or
downloaded. `frame_depth(..., "vda_stream_rel" | "vda_stream_metric", ...)` raises
`NotImplementedError`. A follow-up task (B1b) records here whether it runs in-process or as a
pre-pass, with the pinned commit, checkpoint, install and run commands, and npz keys.

## DensePose (Task E2)

Placeholder: Python version, install commands, pinned commit, run command, npz keys.

## Experiment 9 inputs (Task G1)

`scripts/ff3d/export_exp9.py` (main environment) exports every `EVAL_MATRIX["exp9"]` clip once per
run mask source to `data/exports/<mask source>/<clip id, "/" -> "__">/` (the source is in the path
because `export_inputs` alone would write a clip's two sources into one directory), and writes the
job list `data/exports/ff3d_exp9_jobs.json`: one job per (clip, cache variant), `full` read from the
first source's export. Current exports are reused; `--force` redoes them. 24 clips, 74 jobs,
6,795 frames, 1.8 GB.

## CUT3R (Task G1)

- **Environment:** `data/envs/cut3r/.venv`, Python 3.11.14, torch 2.15.0, numpy 1.26.4, installed
  from the repository's `requirements.txt`. Repository `data/envs/cut3r/src` = github.com/CUT3R/CUT3R
  at `8bc15dc92a6d7fd92920b4ec81540d3dec7d3ecf`. Checkpoint
  `data/envs/cut3r/checkpoints/cut3r_512_dpt_4_64.pth` (3,173,761,006 bytes, sha256 prefix
  `45f7e98a0a64dbeb`, the authors' Google Drive link). The CUDA RoPE kernel (`croco/models/curope`)
  is not built. Runs on MPS in float32 (the repository's inference precision).
  `PYTORCH_ENABLE_MPS_FALLBACK` is never set by the script (torch reads it at import): unsupported
  MPS ops fail loudly unless the caller exported it. The state in effect, read before torch is
  imported, is `meta.json` `mps_fallback_enabled` and is part of the cache-currency check.
- **Run** (from `geometry/`):

  ```
  KMP_DUPLICATE_LIB_OK=TRUE ../.venv/bin/python scripts/ff3d/export_exp9.py
  data/envs/cut3r/.venv/bin/python scripts/ff3d/prepass_cut3r.py --exp9
  ```

  `--clips <substr>...` and `--modes ...` select jobs; complete caches with the same provenance
  (commit, weights, device, export manifest, input geometry) are skipped, others are rebuilt from
  frame 0 (`--force` rebuilds all). `--smoke --cache-root DIR [--max-frames N] [--check-batch]`
  is for tests and refuses the default cache root. `--device cpu` is the fallback (about 2.5x slower).
- **Failures:** the model load plus a device check (two streaming steps on a synthetic frame) decide
  whether CUT3R runs at all; the result goes to `data/cache/ff3d/cut3r/_runnable.json`
  (`runnable`, error, traceback) and a failure there stops the sweep (exit 2). Any other error
  fails only its job; the sweep goes on and exits 1. An error while streaming is in the rebuilt
  cache's `meta.json` (`error`, `error_stage: "run"`, traceback; partial frames kept, never
  resumed). An error before streaming (`error_stage: "prepare"`: an export missing or unreadable)
  goes to `error.json` beside the cache and never touches it: a finished cache survives, and
  `PrepassCache.last_attempt_error` / run-info `prepass_last_attempt_failed` report that the
  latest attempt failed. A cache is cleared only to rebuild it (inputs or configuration changed);
  a later successful attempt removes `error.json`. A rerun redoes only failed or stale jobs.
- **Streaming:** frame by frame with CUT3R's persistent state and pose memory, the per-frame body
  of the repository's `forward_recurrent` (`_encode_image`, then `_forward_decoder_step`).
  `--check-batch` confirms it equals the repository's all-at-once `inference` (difference 0 on MPS).
- **Input:** CUT3R's own loader: long edge 512, centre crop to multiples of 16. 640x480 -> 512x384,
  854x480 -> 512x288, whole frame seen. A square frame (Kubric 256x256) is cut to 4:3 because the
  512 model was trained on 512x384 ... 256x512, never square: `--square-policy crop` (default, the
  demo's `load_images`: the model sees original rows 32-223 only), `squash` (whole frame resized
  anisotropically to 512x384, the repository's `load_images_for_eval(crop=False)`) or `square`
  (512x512). `meta.json` `input_geometry` and `model_view_box_orig` record what the model saw,
  and `frame0_mask_fraction_in_view` (with `frame0_mask_px`, `frame0_mask_px_in_view`,
  `frame0_mask_source`) how much of the export's eroded frame-0 mask lies in that view (ruling
  Q48; for `full`, the first source's mask).
- **npz keys** (`frames/{t:06d}.npz`): `cam2world` (4,4) float32 for every frame, exactly as CUT3R
  returns it (`pose_encoding_to_camera(camera_pose)`). Frame 0 also has `depth` and `conf` (H, W)
  float32 at the original frame size and `pts3d_self` (H2, W2, 3) at the model input size (the
  frame-0 points in its own camera).
- **Pose convention:** camera-to-world. The world is CUT3R's frame-0 camera: frame 0's predicted
  pose is the identity to about 0.03 deg and 1 mm (`meta.json` `frame0_pose_deviation`), but it
  is not forced, so use relative poses, `T_c(t)^-1 · T_c(0)`, which cancel it. Axes are OpenCV
  (x right, y down, z forward), as DUSt3R's point maps: z > 0, x grows with the column and y with
  the row. Units are CUT3R's metric-like scale; the main environment aligns it to Depth Pro.
- **Depth:** `pts3d_self[..., 2]` (Z along the optical axis), bilinearly resampled from the model
  input to the original frame through the loader's resize and crop, with pixel centres aligned
  (`x_m = (u + 0.5) · scale_x − 0.5 − offset_x`); within the outer half model pixel the edge value
  is used. Pixels outside the region the model saw are NaN, so `median(Z_depthpro / Z_model)` on
  the eroded frame-0 mask must drop NaN. `conf` is resampled the same way.
- **Timing:** `ms` per frame = PNG read + resize/crop/normalise + encoder + decoder step + heads +
  pose readback, ending after `torch.mps.synchronize()`. An untimed warm-up runs first per job:
  frame 0 twice through a throw-away state (the first-frame and later-frame code paths). `peak_mem_mb` is `torch.mps.driver_allocated_memory()`
  (sampled after every frame; `meta.json` `peak_mem_kind`), or process RSS on CPU. MPS: about
  385 ms/frame and 4,384 MB; CPU: about 950 ms/frame and 5.3 GB RSS.
- **Runtime patches** (the repository is unmodified; listed in `meta.json` `runtime_patches`):
  1. The checkpoint is loaded with `torch.load(weights_only=False)` (same steps as
     `dust3r.model.load_model`): torch >= 2.6 cannot otherwise unpickle its omegaconf `args`.
  2. CroCo's plain-PyTorch `RoPE2D.forward` fails on the pose token's position −1 ("index -1 is
     out of bounds"): its table lookup cannot take negative positions, which the CUDA kernel
     handles. It is replaced by the kernel's formula, `angle = pos · F0 / base^(i/Q)` computed
     directly (`rope_impl: pytorch_patched_negative_positions`).
  3. `--square-policy squash` only: `load_images_for_eval(crop=False)` raises on square frames
     (float resize height), so the script does the same steps with integer sizes.

## VGGT (Task G2)

- **Licence:** the `facebook/VGGT-1B` weights are **CC BY-NC 4.0 (non-commercial)**. Research use
  only; `meta.json` records `weights_license`.
- **Environment:** `data/envs/vggt/.venv`, Python 3.11.14, torch 2.3.1, torchvision 0.18.1,
  numpy 1.26.1, the repository installed with `pip install -e --no-deps`. Repository
  `data/envs/vggt/src` = github.com/facebookresearch/vggt at
  `a288dd0f14786c93483e45524328726ab7b1b4ce`. Weights `facebook/VGGT-1B` at revision
  `860abec7937da0a4c03c41d3c269c366e82abdf9` in the Hugging Face cache (`model.safetensors`,
  5,026,367,224 bytes, sha256 prefix `f164acf60724910d`), loaded local-only (`HF_HUB_OFFLINE=1`,
  `local_files_only=True`): nothing is downloaded at run time. No `psutil` in this environment:
  process memory is `resource.getrusage` (lifetime peak RSS).
- **Run** (from `geometry/`):

  ```
  KMP_DUPLICATE_LIB_OK=TRUE ../.venv/bin/python scripts/ff3d/export_exp9.py   # if not done (G1)
  data/envs/vggt/.venv/bin/python scripts/ff3d/prepass_vggt.py --exp9
  ```

  Default modes are `full` and `masked` (ruling Q51; `--modes full masked masked_blur` adds the
  blurred variant). `--clips`, `--force`, `--smoke --cache-root DIR [--max-frames N]` work as for
  CUT3R. `--dtype float32`, `--attention sdpa`, `--chunk-size`, `--overlap` are for checks. The
  cache-currency check also compares dtype, attention and the requested chunking.
- **Chunks:** windows of 24 frames overlapping by 4 (`[0,24), [20,44), ...`; the last may be
  shorter). Each chunk is one VGGT forward over all its frames, so a chunk's poses are in its own
  world (its first frame's camera, OpenCV axes) and its own scale. The pre-pass stores each
  chunk's raw output for every frame it contains; it does not align anything. The main
  environment chains the chunks: `wrap3d.ff3d_align.load_cam2world(cache)` returns every
  available frame's cam2world in the frame-0 camera's world (a similarity per chunk pair, fitted
  on the overlap frames' camera centres with Umeyama; when those centres are collinear or static,
  the rotation comes from the overlap frames' own rotations and the scale from the centres or the
  median-depth ratio). `alignment_info(cache)` gives each chunk's fit, scale and residual.
- **Out of memory:** the device check runs one synthetic 518x518 chunk (the largest input,
  Kubric) at 24 frames, then at 12 if 24 runs out of memory; out of memory at both, or any other
  error, writes `runnable: false` to `data/cache/ff3d/vggt/_runnable.json` and stops (exit 2).
  A job that runs out of memory mid-clip is rebuilt once at 12 (`meta.json` `oom_retry`,
  `chunking` = what ran, `chunking_requested` = 24/4). Other failures are G1's: per job, recorded,
  the sweep goes on (exit 1).
- **Precision:** MPS, aggregator float16, camera and depth heads float32 (the repository's CUDA
  autocast recipe, done by hand: torch 2.3.1 has no MPS autocast). The point and track heads are
  not run.
- **Input:** VGGT's own `load_and_preprocess_images(mode="crop")`: width 518, height rounded to a
  multiple of 14 (anisotropic by under half a patch). 640x480 -> 518x392, 854x480 -> 518x294,
  256x256 -> 518x518; the model sees the whole frame. `meta.json` `input_geometry`,
  `model_view_box_orig` and `frame0_mask_fraction_in_view` as for CUT3R.
- **npz keys** (`frames/{t:06d}.npz`, K = chunks containing frame t, ascending):
  `chunk_ids` (K,) int32, `cam2world_in_chunk` (K,4,4) float32, `intrinsic_in_chunk` (K,3,3)
  float32 at the model input size, `depth_median_in_chunk` (K,) float32 (median depth over the
  frame's more confident half of pixels; used for the scale of a static camera). Frame 0 also has
  `depth`, `conf` (H,W) at the original size (NaN outside the model's view, resampled as CUT3R's)
  and `depth_model`, `conf_model` at the model input size. Depth is Z along the optical axis in
  chunk 0's units. Overlap frames are rewritten when their second chunk finishes.
- **meta.json:** `label: "offline reference"`, `chunking {size, overlap}`, `chunks` (per chunk:
  start, end, ms, n_new, MPS memory), `frame0_pose_deviation` (VGGT's frame-0 pose is close to
  the identity but not forced), `runtime_patches`.
- **Timing:** a chunk's ms = PNG read + resize/normalise + upload + aggregator + heads + readback,
  ending after `torch.mps.synchronize()`. A frame's `ms` is its first chunk's ms divided by that
  chunk's new frames, so the per-frame times add up to the compute (overlap frames are computed
  twice but counted once). One untimed warm-up per chunk shape per process. M4 Pro, 24 GB:
  about 1.3 s/frame at 10 frames and 2.1 s/frame at 24 frames (518x392; global attention is
  quadratic in the chunk length), 12-14 GB `driver_allocated_memory`.
- **Runtime patches** (the repository is unmodified; listed in `meta.json` `runtime_patches`):
  1. Weights loaded into `VGGT()` with `load_state_dict(strict=True)` from the local cache instead
     of `from_pretrained`; point and track heads deleted.
  2. Forward = `VGGT.forward` minus the point and track heads, with the float16 aggregator and
     float32 heads described above.
  3. Global attention in query blocks: `vggt.layers.attention.F` is a proxy whose
     `scaled_dot_product_attention` splits the queries when the attention matrix would pass 2^29
     elements. Exact (softmax is per query row); without it a 24-frame chunk needs a 20-35 GB
     attention matrix. It is no slower than plain SDPA on MPS.
  4. `DinoVisionTransformer.interpolate_pos_encoding` runs on the CPU for MPS inputs (cached per
     shape): torch 2.3.1 has no MPS kernel for its antialiased bicubic upsample
     (`aten::_upsample_bicubic2d_aa.out`), needed for a non-square patch grid. The result equals
     the original's exactly. `PYTORCH_ENABLE_MPS_FALLBACK` stays off.

## MASt3R-SLAM (Task G2)

Not attempted. The user did not approve the install attempt, so nothing was cloned, installed or
downloaded. Its README (`rmurai0610/MASt3R-SLAM` @ `e6f4e3d`) requires PyTorch built for a matching
CUDA version, which Apple silicon does not have; no GPU node is used (decision-log row 9).
`scripts/ff3d/mast3r_slam_status.py` (main environment) writes the status record
`data/cache/ff3d/mast3r_slam/meta.json`: `runnable: null`, `status: "not attempted"`, `reason`.

## SAM 3D Objects (Exp 10)

- **Licence:** SAM 3D Objects code and weights are under Meta's **SAM License** (gated on Hugging
  Face: each user requests access to `facebook/sam-3d-objects`). Research use here; the weights and
  meshes built from them are not redistributed.
- **What is installed, and from where:**
  - Fork `data/envs/sam3d/repo` = github.com/fhijaz/sam3d-objects-mac (Apple Silicon port: native
    sparse conv, pure-PyTorch rasterizers, a minimal `pytorch3d` shim) at
    `8c8cf31f91824f47c21694593fcafee84b91e40c`, installed `pip install -e --no-deps`.
  - Environment `data/envs/sam3d/.venv`: Python 3.11.14, torch 2.15.0 (MPS), the packages in the
    fork's `PORT_LOG.md` list plus `easydict`. 1.9 GB.
  - Checkpoints `data/models/sam-3d-objects/checkpoints/` = the `checkpoints/` folder of
    `facebook/sam-3d-objects` (13,105,847,614 bytes, 13.1 GB: `pipeline.yaml`, `ss_generator`,
    `ss_decoder`, `ss_encoder`, `slat_generator`, `slat_decoder_gs`, `slat_decoder_gs_4`,
    `slat_decoder_mesh`, `slat_encoder` `.ckpt`/`.yaml`). Their sha256s are cached in
    `data/models/sam-3d-objects/checkpoints_sha256.json` (keyed by size and mtime; hashed once).
  - DINOv2 code only: facebookresearch/dinov2 at `7764ea0f912e53c92e82eb78a2a1631e92725fc8` in
    `data/envs/sam3d/torch_home/hub/` (4.3 MB). No DINOv2 weights: the condition embedders'
    DINO weights are inside `ss_generator.ckpt` and `slat_generator.ckpt`, and the script fails
    if any backbone key is missing from the checkpoint (never random DINO weights).
  - **Not downloaded:** MoGe (`Ruicheng/moge-vitl`, 1.26 GB), which the pipeline config builds
    to make its own point map: the script overrides `depth_model` to null and passes a point map
    from our frame-0 Depth Pro depth instead, so the shape and the pose use the same depth as the
    rest of the experiment. Not rembg: our run mask is used.
- **Inputs** (main environment, from `geometry/`):

  ```
  KMP_DUPLICATE_LIB_OK=TRUE ../.venv/bin/python scripts/img3d/export_exp10.py --all
  ```

  writes `data/exports/img3d/<clip id, "/" -> "__">/<mask source>/` with `frame0.png`,
  `mask0.png` (0/255, not eroded), `depth0.npy` (float32 Depth Pro Z at the run's K, NaN
  invalid) and `manifest.json` (K, sizes, sha256s). The export fails if the mask holds no finite
  positive depth.
- **Run** (from `geometry/`; nothing else on the GPU; 24 GB is enough only for one job at a time):

  ```
  caffeinate -i data/envs/sam3d/.venv/bin/python -u scripts/img3d/prepass_sam3d.py --exp10 \
      >> runs/exp10/prepass_sam3d.log
  ```

  `--clips <clip id>...` builds only those clips (every exported mask source); `--force`
  rebuilds; `--probe` runs stage 1 only (pose and sparse voxels) and prints the voxel silhouette
  IoU, caching nothing. A complete cache with the same input sha256s, seed, steps and fork commit
  is skipped. A failed job writes `error.json` and the sweep goes on (exit 1 at the end); this
  includes a broken export manifest. One log line per job: time, MPS and RSS peaks, smoke-check
  IoU and depth ratio, mesh decode device.
- **Timeouts and the mesh-decode fallback:** each worker has a timeout (generate 45 min, MPS mesh
  decode 20 min, CPU mesh decode 45 min; smoke: 4.3 min and 1.8 min); a worker past it is
  killed and the job fails with `error.json` `cause: "timeout"`. The mesh decoder runs in fp32
  and is the memory peak. On the smoke clip (20,111 voxels) it took 50-60 s at a 17.4 GB MPS
  peak on MPS (about 0.87 MB per voxel; MPS would fail from about 22,000 voxels on 24 GB) and
  39 s at an 11.7 GB RSS peak on the CPU, with the same mesh (median vertex distance 3e-5).
  So the mesh is decoded on the CPU always (`CPU_DECODE_VOXELS = 0`; the fork's `ply2glb.py`
  switches at 30,000). With a positive threshold, an MPS decode that runs out of memory or times
  out is retried once on the CPU from the saved `slat.pt` (no regeneration);
  `meta.json` records `decode_device`, `decode_retry` and `cpu_decode_voxels`.
- **Environment variables** (the script sets them for its workers): `SPARSE_BACKEND=native`,
  `ATTN_BACKEND=sdpa`, `SPARSE_ATTN_BACKEND=sdpa`, `PYTORCH_ENABLE_MPS_FALLBACK=1`,
  `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` (the fork's `run.sh`/`cli.py` setting: without it the
  default MPS cap kills the run mid-diffusion on 24 GB), `LIDRA_SKIP_INIT=true`,
  `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `TORCH_HOME=data/envs/sam3d/torch_home`. The
  workers also refuse any non-local socket connection or DNS lookup.
- **Settings:** quality Low (10 steps for both stages, as the fork's CLI), seed 0, MPS, float16
  backbones (the fork's MPS default), no `torch.compile`, layout post-optimisation off (as the
  fork's CLI). Each job runs in two fresh processes, as the fork does (`cli.py`, then
  `ply2glb.py`): `generate` (stage 1, pose, stage 2, `free_stage_models=True`) and `mesh` (mesh
  decoder in fp32 on the CPU, then the clean-up the fork
  applies for `mesh.glb`). Skipped: gaussian decode, UV unwrap and texture baking, the game mesh.
- **Point-map convention** (read from the fork, `inference_pipeline_pointmap.py`): an (H, W, 3)
  map in the PyTorch3D camera frame, `(-x, -y, z)` of OpenCV camera points, any units (the
  pipeline normalises it and returns the pose in the same units), NaN where invalid. Intrinsics
  are inferred from the map, not passed, and used only by the layout post-optimisation (off).
  The fork's `pytorch3d` shim has the look-at sign flipped (`camera_to_pytorch3d_camera` gives
  diag(1, -1, -1), PyTorch3D gives diag(-1, -1, 1)); the script patches it at run time (with a
  point map given it only feeds that intrinsics inference). That inference is also broken with
  the installed moge 1.0.0 (`recover_focal_shift` returns `(focal, shift)`, the fork unpacks
  `shift, focal`), so `meta.json` `focal_check` recovers the focal from our map with MoGe in the
  right order and compares it with K (600.0 vs 600 on the smoke clip).
- **Cache** (`data/cache/img3d/sam3d/<clip id, "/" -> "__">/<mask source>/`, read by
  `wrap3d/img3d_cache.py`):
  - `mesh.npz`: `vertices (V,3) float32`, `faces (F,3) int32`, SAM 3D's local object frame (the
    decoder frame, z-up; the fork's `mesh.glb` is these vertices `@ [[1,0,0],[0,0,-1],[0,1,0]]`).
  - `pose.json`: `R` (3x3), `t` (3), `s`, `convention`: `x_cam = s R x_local + t`, OpenCV camera
    of frame 0, units of `depth0.npy`. From SAM 3D's layout (quaternion w first, translation,
    scale, local -> PyTorch3D camera, row-vector `compose_transform`):
    `R = diag(-1,-1,1) quaternion_to_matrix(q)^T`, `t = diag(-1,-1,1) t_p3d`.
  - `meta.json`: model, fork URL and commit, DINOv2 commit, checkpoint sha256s, seed, steps,
    devices, Python and torch versions, `build_ms`, `peak_mem_mb` (MPS driver-allocated and
    process RSS, max over both processes), `pose_available`, input sha256s, the config
    overrides, runtime patches, checkpoint load reports, env vars, `smoke_check` and `finished_at`.
    `smoke_check`: IoU of the posed mesh's projected vertices (dilated 2 px) with `mask0.png`,
    the same for filled triangles and for the stage-1 voxels, the median ratio of the posed
    mesh's front-surface Z (15 barycentric samples per face, min-Z per pixel; a vertex z-buffer
    lets back-side vertices through on a coarse mesh) to `depth0.npy` inside the mask, and the
    IoU under rejected conventions (mirror, untransposed rotation, GLB y-up frame).
  - `stage1_voxels.npy`: stage-1 sparse-structure voxel centres (`coords / 64 - 0.5`), same
    local frame as the mesh.
  - `error.json` (`error`, `cause`: `oom` / `timeout` / `error`, `at`, `stage`, decode device
    and retry, log tail) after a failed attempt. A failure never deletes a finished cache's files,
    but its newer `error.json` makes the reader report the job as failed until a rebuild
    succeeds; a later success removes `error.json`. `build.log` is the successful build's worker
    output; a failed attempt's output goes to `build_failed.log`, never over `build.log`.
    Out of memory means an allocator message in the worker's own output (`MPS backend out of
    memory`, `out of memory`, `can't allocate memory`, `insufficient memory`, ...), a SIGKILL
    (macOS's memory killer), or a SIGABRT with a Metal/MPS message.
  - `data/cache/img3d/sam3d/_runnable.json` accumulates per-job outcomes: `built` and `oom` lists
    (one entry per job, the latest), and `runnable` derived from them: true if any job has
    built, false only if none has and at least one ran out of memory. A later success never
    erases an out-of-memory record, and one job's out-of-memory failure never hides builds.
