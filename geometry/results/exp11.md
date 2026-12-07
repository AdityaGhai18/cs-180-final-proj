# Experiment 11: growing surfel model (draft, not reviewed)

**Question.** Can a persistent object model that *grows* as new surface comes into view
keep full coverage without giving up the low slip of a fixed shape?

**Method** (`wrap3d/methods/growmodel.py`, ported from `src/model_pipeline.py` on the
`video-pipeline` branch). Pose from dense DIS optical-flow pairs plus rigid ICP of each
frame's depth against the stored model. The model is rendered at that pose with splats,
and pixels it covers take their texture coordinate from it. Uncovered mask pixels are
textured from fresh depth, and once a new region is seen in 2 frames it is added to the
model. Surfels never move. Three modes:

- `grow`: the full method;
- `fixed`: the frame-0 model only;
- `none`: no model, i.e. fresh depth every frame with frame-to-frame ICP.

All modes use per-frame depth `dav2_rel_small` and the same triplanar tile as `icp`/`memory`.

**Setup.** Exp 5's synthetic rows (seed 1, evaluation split) and DAVIS `car-roundabout`
(GT masks, TAP-Vid). No tuning on these clips: settings were chosen on DAVIS `car-turn`,
which is outside the matrix. Quality runs only, with cached masks. The host was a Linux
RTX 2080 Ti, not the reference Mac, so ms/frame are not comparable to Exp 3–6 timing
runs. They are update wall time in offline runs (NumPy, unoptimized), for scale only.
Open3D is 0.19.0 because this host's glibc is too old for 0.20.0. `test_env`'s
version check and two `test_img3d_register` tests fail under 0.19; the rest
(806) pass.

Run with `python scripts/run_exp11.py` (table: `--summary`).

## Results

Columns: slip is the median (and p95) of landmark texture-coordinate drift from frame 0,
in tiles; miss is the fraction of landmark samples with no valid texture; cov is the
fraction of the mask textured; lost is the fraction of frames marked lost; rot is the
median rotation error in degrees (synthetic only); ms is ms/frame.

| Clip | Method | slip | p95 | miss | cov | lost | rot° | ms |
|---|---|---|---|---|---|---|---|---|
| cylinder_turntable | pnp_tri | **0.013** | 0.093 | 0.25 | 0.77 | 0 | 2.4 | 85 |
| | memory_kf10 | 0.015 | 0.120 | 0.18 | 0.82 | 0 | 2.4 | 103 |
| | icp refreshed | 0.424 | 0.806 | 0.57 | 0.42 | 0.57 | 9.0 | 3 |
| | growmodel grow | 0.074 | 0.266 | 0.10 | **1.00** | 0 | 11.9 | 696 |
| | growmodel fixed | 0.065 | 0.161 | 0.25 | 0.79 | 0 | 12.8 | 578 |
| | growmodel none | 0.153 | 0.381 | 0.10 | 1.00 | 0 | 16.4 | 334 |
| cylinder_turn_return | pnp_tri | 0.013 | 0.103 | 0.26 | 0.76 | 0 | 5.9 | 88 |
| | memory_kf10 | 0.020 | 0.132 | 0.13 | 0.84 | 0 | 7.1 | 104 |
| | growmodel grow | 0.104 | 0.201 | 0.10 | **1.00** | 0 | 11.6 | 635 |
| | growmodel fixed | 0.048 | 0.122 | 0.28 | 0.77 | 0 | 11.2 | 550 |
| | growmodel none | 0.042 | 0.101 | 0.10 | 1.00 | 0 | 9.8 | 343 |
| asymmetric_turntable | pnp_tri | 0.075 | 0.233 | 0.11 | 0.75 | 0 | 6.7 | 93 |
| | memory_kf10 | 0.075 | 0.233 | 0.11 | 0.75 | 0 | 6.7 | 120 |
| | growmodel grow | 0.073 | 0.327 | 0.09 | **1.00** | 0 | 8.6 | 962 |
| | growmodel fixed | **0.049** | 0.166 | 0.16 | 0.67 | 0 | 7.1 | 740 |
| | growmodel none | 0.076 | 0.193 | 0.09 | 1.00 | 0 | 6.2 | 415 |
| asymmetric_turn_return | pnp_tri | 0.081 | 0.267 | 0.17 | 0.68 | 0 | 8.0 | 89 |
| | memory_kf10 | 0.081 | 0.267 | 0.17 | 0.68 | 0 | 8.0 | 118 |
| | growmodel grow | 0.102 | 0.313 | 0.07 | **1.00** | 0 | 8.9 | 1156 |
| | growmodel fixed | 0.046 | 0.167 | 0.13 | 0.67 | 0 | 6.8 | 727 |
| | growmodel none | **0.044** | 0.217 | 0.07 | 1.00 | 0 | 5.1 | 394 |
| asymmetric_turn_away_return_long | pnp_tri | 0.053 | 0.237 | 0.57 | 0.20 | **0.64** | 10.5 | 8 |
| | memory_kf10 | 0.067 | 0.245 | 0.23 | 0.51 | 0 | 17.6 | 100 |
| | growmodel grow | 0.181 | 0.580 | 0.11 | **1.00** | 0 | 18.9 | 852 |
| | growmodel fixed | 0.158 | 0.696 | 0.21 | 0.41 | 0 | 26.6 | 435 |
| | growmodel none | **0.045** | 0.285 | 0.11 | 1.00 | 0 | 15.5 | 279 |
| asymmetric_occlude_return_long | pnp_tri | 0.000 | 0.003 | 0.59 | 0.36 | 0.62 | 0.0 | 2 |
| | memory_kf10 | 0.002 | 0.010 | 0.07 | 0.74 | 0.23 | 0.1 | 97 |
| | growmodel grow | 0.956 | 1.400 | 0.00 | 0.80 | 0 | 37.0 | 381 |
| | growmodel fixed | 0.024 | 1.427 | 0.34 | 0.56 | 0 | 32.0 | 378 |
| | growmodel none | 0.528 | 2.001 | 0.00 | 0.80 | 0 | 91.3 | 235 |
| DAVIS car-roundabout | pnp_tri | **0.066** | 0.388 | 0.00 | 0.74 | 0 | – | 112 |
| | memory_kf10 | 0.068 | 0.388 | 0.00 | 0.74 | 0 | – | 145 |
| | pnp | 0.075 | 0.391 | 0.01 | 0.73 | 0 | – | 124 |
| | icp refreshed | 0.210 | 0.588 | 0.28 | 0.52 | 0.47 | – | 291 |
| | growmodel grow | 0.104 | 0.350 | 0.00 | **1.00** | 0 | – | 1081 |
| | growmodel fixed | 0.094 | 0.337 | 0.02 | 0.73 | 0 | – | 851 |
| | growmodel none | 0.157 | 0.420 | 0.00 | 1.00 | 0 | – | 529 |

The `icp` row is `icp_p2plane_reference_prev_refreshed_dav2_rel_small_triplanar`.
`pnp` (projection mapping) is close to `pnp_tri` everywhere and is in `--summary`.

## Findings (proposed)

1. **Coverage is the only clear win.** `grow` textures 100% of the mask on every
   non-occluded clip, against 20–84% for PnP and memory. It is never lost, while PnP is
   lost on 64% of the turn-away clip.
2. **Pose is the weak link, not the model.** Median rotation error is 6–19° against 2–10°
   for PnP on the same clips. Flow + ICP on DA-V2 relative depth is a worse pose
   estimator than LK tracks + PnP on the fixed frame-0 Depth Pro surface. Every growmodel
   mode inherits this.
3. **Growing hurts slip against frame 0.** `grow` slips more than `fixed` on 6 of 7 clips
   (for example 0.181 vs 0.045 for `none` on turn-away). A surfel added while the pose is
   off keeps that error permanently, so later texture on grown surface disagrees with
   frame 0. On `car-turn` the same method cut *frame-to-frame* slide by about 40%. That
   metric rewards temporal steadiness, while this one rewards staying registered to
   frame 0. Both matter for the illusion, and they disagree here.
4. **No loss detection is fatal under occlusion.** On the occluder sweep, the pose
   diverges once the object is hidden (rotation error 32–91°), while PnP and memory
   declare loss or recover.
5. **Cylinders favour PnP.** ICP slides along the symmetric surface, and the flow pairs
   only partly stop it.

## What would make it competitive

- Take the pose from PnP or memory, which are better, and keep only the growing model
  for coverage. Freeze growth while pose confidence is low.
- Let surfels be corrected after they are added (fuse later observations, or bundle-adjust
  the poses used for growth).
- Add a loss check (ICP fitness or flow-pair residual) and stop updating while lost.
