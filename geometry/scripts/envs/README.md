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

Placeholder: Python version, install commands, pinned commit, run command, npz keys.

## MASt3R-SLAM (Task G2)

Placeholder: attempt once; record "not runnable on Apple silicon" with the error if it fails.
