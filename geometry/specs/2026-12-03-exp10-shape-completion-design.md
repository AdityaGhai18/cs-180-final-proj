# Experiment 10 design: complete the shape up front

Status: approved by the user (2026-12-03); recommendations from the experiment stay "proposed — for team review".

## Why we're doing this

The project's goal is real-time, 3D-aware wrapping: a texture that stays glued to an object as it moves and turns. Experiments 3–8 all share one gap. The object model is built from what the first frame can see, so when the object turns and a new side comes into view, that side has no surface and no texture coordinates. Exp 5's keyframe updates add new surface as it appears, but its texture is only assigned at that moment, so nothing guarantees it lines up with the texture already shown.

Generative image-to-3D models (SAM 3D Objects, TRELLIS, SF3D) predict a complete, closed mesh, back side included, from one image of an object. If we build that mesh once at startup, every part of the object has a texture coordinate before it's ever seen. When the back side turns into view, its texture is already decided. The catch is that the back side is a guess. This experiment measures how good that guess is, and whether correcting it with real views (the "nudge") helps.

The team sees this as the experiment closest to the project's goal. It runs right after Exp 9, ahead of Exp 7.

## Goals, non-goals, anti-goals

Goals:

- Build a full mesh once at startup from the frame-0 image and mask, place it on the Depth Pro frame-0 surface, and track it with PnP.
- Measure how well the texture lines up on surface that was hidden in frame 0 when that surface comes into view.
- Compare a fixed predicted mesh against one that is nudged toward real depth as new views arrive, and against the Exp 3 and Exp 5 baselines.
- Record what it costs on this Mac: startup time, per-frame time, background time and peak memory. Record "doesn't run on 24 GB" as a result if that's what happens.

Non-goals:

- **Re-running the image-to-3D model every frame or every few frames.** The team wants this eventually (see "Future work"), but these models take seconds to minutes per object here. This run only records the runtimes that show how far off it is.
- Clothing and other bending objects. That's Exp 7. Exp 10 tests rigid objects only.
- Training or fine-tuning any model.
- Making the startup step fast. A slow one-time build is acceptable as long as tracking afterwards runs per frame.

Anti-goals (it would be a failure even if it technically works):

- A good number that comes from ground truth leaking into the method. The ground-truth mesh may only appear in a clearly labelled oracle row.
- Quietly falling back to the frame-0 surface when the model fails or the fit is bad. A failed build or fit is reported as a failure on that clip.
- A texture that visibly jumps when a correction lands. Avoiding that is the reason we picked the nudge (below).

## Constraints

- **Hardware.** This Mac is an M4 Pro with 24 GB of unified memory. The official SAM 3D Objects and TRELLIS releases need an NVIDIA GPU. Community Mac versions exist ([sam3d-objects-mac](https://github.com/fhijaz/sam3d-objects-mac), tested on 24–30 GB; [trellis-silicon](https://github.com/sanchez-kim/trellis-silicon), 24 GB+ with 32 GB recommended). SF3D needs about 16 GB.
- **Downloads and environments.** Each model download and each isolated environment needs the user's approval, given per item with its URL and size. Some weights are gated behind a licence on Hugging Face; the user accepts those terms themselves. Model loads are local-only once downloaded (`WRAP3D_ALLOW_DOWNLOAD=1` only for an approved download).
- **Isolation.** Image-to-3D models run in their own environment under `geometry/data/envs/<name>`, as a pre-pass that writes a cache, the same way Exp 9's CUT3R and VGGT do. The main environment never imports them.
- **GPU sharing.** Exp 9's sweeps use the GPU. Model trials and timing runs wait until they finish. Timing runs need an idle machine (1-minute load under 4, nothing else benchmarking).
- **Repo rules.** Never edit `src/`, `realtime_tracking/` or `PROPOSAL.md`. Results stay uncommitted. Privileged inputs reach a method only through `InitData.controls`.

## Approaches we considered

How to correct the predicted shape once real views arrive was the main design choice. We considered three ways:

1. **Nudge the guess (chosen).** Each mesh point gets its texture coordinate once, at startup. When a keyframe sees real surface where the guess was, nearby mesh points move onto the real surface, smoothed across their neighbours. Texture coordinates stay attached to the points, so a panel wears the same pattern before and after it's seen; only its shape changes. Cost: if the guess was far off, moving points can stretch the texture. We measure that.
2. **Replace the guess.** Cut out the guessed region and stitch in observed surface the way Exp 5 does. The shape is more faithful, but the new piece needs new texture coordinates, so the pattern can shift at the moment the real surface replaces the guess. That's the failure this experiment exists to avoid.
3. **Re-run the model on new views.** This is the long-term per-frame idea. It's out for now because each run takes minutes on this Mac.

The user picked option 1.

## What we decided

**Model order.** Start with SAM 3D Objects via the Mac fork. It's built for real photos and takes an image plus an object mask, which is what we have. If it won't run in 24 GB, or a build takes unreasonably long, try SF3D next as a separate, named method (not a silent substitute). TRELLIS is a later option if both fail.

**Startup, once per clip.** A pre-pass script in the model's environment reads the frame-0 image and the object mask from the run's mask source. It writes the predicted mesh to a cache, along with the model's predicted pose and scale if it gives one, timing, peak memory and the model's commit and checkpoint hash. The cache follows the Exp 9 layout, keyed by model, clip and mask source, and failures are recorded the same way (an `error.json`, never a deleted cache).

**Placing the mesh.** In `initialize`, the method fits the cached mesh to the frame-0 Depth Pro surface inside the mask with a scale-plus-rigid fit (similarity ICP). It starts from the model's own pose when it gives one. The object frame is the frame-0 camera frame, as in `pnp`. The fit's quality is recorded: ICP fitness and error, plus the overlap (IoU) between the rendered mesh's outline and the frame-0 mask. If the fit is below a threshold, the run is marked as failed on that clip. A failed build or fit keeps its row in every table, labelled `failed (build)` or `failed (fit)`. Its frames count as zero coverage, the same as lost frames, and it is left out of error medians. The threshold only marks that clip; it never stops the sweep. *(Controller's call.)*

**When the model gives no pose.** SAM 3D Objects predicts a pose. SF3D and TRELLIS give an object in their own canonical orientation, so for them the fit first tries a fixed set of starting rotations (the 24 axis-aligned orientations), runs the similarity ICP from each, and keeps the best. SF3D is a documented fallback, not a full contender, so this simple multi-start is enough. *(Controller's call.)*

**Texture coordinates.** The whole registered mesh gets triplanar coordinates, the scheme Exp 5 already uses for new surface, so the seen and guessed parts have no seam. Each vertex's startup position is stored as `obj_ref` (`attach_obj_ref`). Displayed coordinates always come from `obj_ref`, as in Exp 6's `joint` mode, so moving a vertex never moves its texture.

**Tracking.** Both new methods are `MemoryMethod`'s `keyframes` variant on the triggered schedule, tracking the full mesh with PnP. That includes Exp 5's relocalization when tracking is lost. The guessed back side has no image features at frame 0, so the method can only track it once keyframes add SIFT landmarks on it as it comes into view, exactly as Exp 5 does for its extended surface. `_fixed` runs the same keyframe jobs and adds the same landmarks; it just never changes the mesh shape. So `_fixed` and `_nudge` differ only in the nudge, and both get the same tracking help as the Exp 5 baseline. *(Builder-check answer; controller's call.)*

**The nudge.** This reuses Exp 5's keyframe machinery: the triggered schedule with Exp 5's frozen trigger settings, background jobs, and the same update depth source and alignment. Exp 5 meshes uncovered pixels; this job instead compares the keyframe's depth with the predicted mesh where they overlap. Mesh vertices visible in that view move along their normals toward the observed surface. The moves are smoothed over neighbouring vertices and capped per update; like Exp 6, the cap is a fraction of the frame-0 reference diagonal. Pixels inside the mask that the predicted mesh doesn't cover at all, because the guess is too small, still get Exp 5's surface extension, so a small guess doesn't cap coverage.

**Methods compared:**

| Method | What it is |
| --- | --- |
| `img3d_<model>_fixed` | Predicted mesh, placed once, never corrected |
| `img3d_<model>_nudge` | Predicted mesh, nudged by triggered keyframe updates |
| `pnp` (Exp 3) | Baseline: frame-0 surface only |
| `memory_keyframes_triggered` (Exp 5) | Baseline: frame-0 surface plus keyframe extension |
| `pnp` with `controls["gt_mesh"]` | Oracle control on clips with a true mesh: the best a perfect shape could do. Labelled, never a headline row |

**Clips.** The recorded `rigid_turn_return` clip was never filmed, so the matrix uses:

- the synthetic 300-frame turn-away-and-return clip (0→150°→0°);
- the synthetic asymmetric turntable turn-and-return clip;
- the Exp 5 YCB-Video selections (true mesh and pose);
- DAVIS `car-roundabout`, a real object that turns to show new sides, scored with TAP-Vid tracks.

The synthetic clips and YCB-Video give exact answers for the hidden side. **YCB-Video is the primary evidence**, because its objects are real photos of real objects. The synthetic objects are textured procedural shapes with an off-axis bump and a flat side. An image-to-3D model trained on real objects may smooth those features away, so synthetic results are reported with that caveat. Fit and nudge settings are chosen on the synthetic turntable clip and then frozen. The settings are geometric, so tuning them there doesn't favour the model's guesses on YCB. On `car-roundabout` there is no true mesh, so it gets only TAP-Vid slip, coverage, reprojection and runtime; the hidden-side and shape metrics are undefined there. *(Controller's calls.)*

**Metrics.** All the core metrics (slip, coverage, held-out reprojection, pose error, texture jumps, preservation) plus Exp 5's reappearance and update-discontinuity metrics. Three are new:

- **Hidden-side placement error.** On clips with a true mesh and pose, take each pixel where the method shows texture. The method says which object point the pixel is (its `obj_ref`). Ground truth says which object point it really is. Measure the distance between them in tiles, after one scale-plus-rigid fit on the frame-0-visible pixels to remove the Depth Pro scale difference. Report it separately for surface visible at frame 0 and surface first seen later. Which surface counts as "visible at frame 0" comes from rendering the true mesh at the true frame-0 pose. That is ground truth, so it is used inside the metric only and never reaches a method. The baselines never texture hidden surface at frame 0, so each method's error is always printed next to its coverage on the same surface. It is also scored on the pixels that every method covers, so a method can't look better just by covering less. Because triplanar coordinates depend only on object position, this is directly how far the texture sits from where a perfect mesh would put it. It's the experiment's key number.
- **Shape error of the guess.** The distance between the placed predicted mesh and the true mesh, split into the frame-0-visible and hidden parts, as a fraction of the object's diagonal. It's measured at startup and again at the end for `nudge`.
- **Stretch from nudging.** How much the nudge distorts mesh triangles relative to their startup shape, reusing the distortion and foldover metrics.

**How we judge it (user decision).** There is no pass/fail bar. The write-up compares the methods against each other on the same clips: `_nudge` against `_fixed`, both against the Exp 3 and Exp 5 baselines, and all of them against the `gt_mesh` oracle where it exists. The write-up's recommendation is marked "proposed — for team review" like every other experiment's.

**Runtime.** Startup is reported separately: the model's build time and peak memory from the pre-pass, then the registration time. After that come per-frame foreground time, background time per 100 frames and peak memory. The write-up states the gap between one build and a per-frame budget.

## Future work (team request)

The team wants to eventually re-run the image-to-3D model on every frame, or every few frames, after startup, so the shape keeps improving from new views. Exp 10's runtime numbers are the first evidence of how far that is from real time on a Mac.

## Left to the builder

- Script, module and test names, following the existing `wrap3d` and `scripts/ff3d` patterns.
- The exact similarity-ICP setup and the fit-quality thresholds, chosen on one synthetic clip and then frozen for the sweep (record the values in the ledger).
- Nudge details: the smoothing radius, the per-update cap and how vertices visible in a view are selected.
- How to convert the model's output (Gaussian splat, mesh or both) to our `Mesh`, including decimation to stay under the model's face budget.
- How the Mac fork is pinned (commit) and installed. Each download still goes to the user for approval first.
