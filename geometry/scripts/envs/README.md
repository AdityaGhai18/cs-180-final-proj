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

- `ff3d/<model>/.../<input_mode>/` for CUT3R, VGGT and MASt3R (variant = `full`, `masked`, `masked_blur`);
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

## CUT3R (Task G1)

Placeholder: Python version, install commands, pinned commit, run command, npz keys.

## VGGT (Task G2)

Placeholder: Python version, install commands, pinned commit, run command, npz keys.

## MASt3R-SLAM (Task G2)

Placeholder: attempt once; record "not runnable on Apple silicon" with the error if it fails.
