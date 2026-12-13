# Local 3D camera demo

On an Apple-silicon Mac, from the repository root:

```bash
uv venv --python 3.12 .venv-demo
uv pip install --python .venv-demo/bin/python -r realtime_tracking/live/requirements-demo.txt
uv pip install --python .venv-demo/bin/python --no-deps \
  "git+https://github.com/apple-aiml-research/ml-depth-pro-2@aa389cbb0b74341664ed663a0966c859905cd6c0" pillow-heif
brew install libusb  # required by Open3D on macOS
```

(The repo's `.venv` works too if it has these packages.) The models are downloaded separately and are
not committed. Request access to `facebook/sam3` on Hugging Face before logging in:

```bash
.venv-demo/bin/hf auth login
.venv-demo/bin/hf download facebook/sam3
.venv-demo/bin/hf download yonigozlan/EdgeTAM-hf
.venv-demo/bin/hf download apple/DepthPro2-S
.venv-demo/bin/hf download apple/DepthPro2-focal
```

DepthPro2 weights are for research use only (non-commercial licence). Then:

```bash
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 .venv-demo/bin/python realtime_tracking/live/server.py
```

Open http://localhost:8766 (models load as soon as the server starts; the page shows their progress),
start the camera, type what to cover and press Find. Turn the object slowly: new sides get geometry and
texture within a few frames. Record saves the displayed textured video to the Desktop.

## What happens

| Step | When | How | Time (M4 Pro) |
|---|---|---|---|
| Load models | at server start, in parallel | SAM 3 (16-bit) and DepthPro2-S each in a child process (`models_proc.py`), EdgeTAM here; each warmed up at camera size | 4.2-4.8 s to ready (warm disk cache; 10-17 s cold or with another demo holding GPU memory) |
| SAM 3 image encoding | while waiting for Find | the newest camera frame, back to back, in the SAM 3 child | ~1.2 s each, hidden |
| Find | on click | SAM 3 text + mask decoder on the newest encoded frame, EdgeTAM starts | ~0.3-0.4 s (1.5 s with no encoded frame yet) |
| 3D shell | first frame after Find | DepthPro2-S metric depth + focal length, mesh, PnP features | ~0.25-0.5 s |
| Track | every frame | EdgeTAM crop @ 512 (mask) + LK/PnP pose + GPU mesh render + triplanar texture | ~55 + ~11 ms |
| Grow | when >= 4% of the mask is untextured and the object turned >= 6 degrees since the last request (or >= 15% is untextured) | DepthPro2-S on that frame (child process, tracking continues), stitched onto the model at the seam, meshed, merged | ~0.12 s depth + ~15 ms stitch, lands 2 frames later |

About 11-12 fps end to end (75 ms round trip, median), EdgeTAM being most of it.

How often depth runs: once at Find, once at every re-anchor (the pose was lost for 0.3 s), and for
growth as above, at most ~8 times a second. Growth used to fire whenever 2% of the mask was bare; on a
hand-held mug that meant a request every other frame (55 in 12 s), most adding a sliver at the outline,
40 pieces in all, and a seam in the pattern where each met the rest. New surface only comes into view by
turning, so a request now also needs the object to have turned 6 degrees since the last one: 12 pieces
on the same mug, the same coverage, and slightly less flicker and stretch on the mug and both caps.

## Surface growth (`fast_grow.py`)

Experiment 12 (`coreml_exp12.py`) grows the shell every 5 frames with ICP-aligned depth behind a
fitness gate; on turning objects the gate rejected almost every update, so new sides stayed bare
(coverage fell to ~50% on car-roundabout). Fast grow instead:

1. asks for depth only when part of the mask is untextured, and never waits for it;
2. maps the new depth onto the model's depth with a robust scale (+ shift when better) fitted where they
   overlap, then spreads the leftover difference at the seam into the new region, so the new piece meets
   the old surface without a step (no ICP: PnP owns the pose);
3. meshes the new pixels at stride 2 in object coordinates and merges them; the triplanar texture is a
   function of object position, so the new piece is textured at once, continuous with the old one;
4. fills thin gaps (the outline, and new surface in the ~0.15 s before its mesh lands) by extrapolating
   object coordinates from the nearest textured pixel;
5. keeps relocalization keyframes every ~10 degrees of turn, and if PnP stays lost for 0.6 s while the
   object is in view, rebuilds the shell from the current frame (the texture re-anchors instead of
   staying off).

Replays with ground-truth masks and 12 fps pacing (`bench_grow.py`), share of the mask textured:

| Clip | Exp 12 (mean / last 10 frames) | Fast grow | 3D ms/frame median (Exp 12 / fast grow) |
|---|---|---|---|
| car-roundabout (turning car) | 0.87 / 0.57 | 1.00 / 1.00 | 58 / 34 |
| car-shadow | 0.70 / 0.55 | 1.00 / 1.00 | 35 / 28 |
| synthetic turntable (spinning blob) | 0.72 / 0.42 | 1.00 / 1.00 (mesh alone 0.93-0.97) | 37 / 30 |

Live through the server (`replay_client.py`, SAM 3 + EdgeTAM masks), a hand-held mug turning
(`tmt/dl_mugIII_s1`, 520 frames): 98% coverage on average, one PnP loss as the mug turned, re-anchored
after 13 frames.

Limits: rigid objects only (a twirling dancer or a bike rider loses PnP with either method); PnP's
distance along the view ray is weakly constrained for far, flat-on objects (the car at ~13 m), so the
stitch residual grows there; a re-anchor restarts the texture placement.

## Texture that wraps around the object (`surface_uv.py`)

The 3D texture used to be triplanar: the pattern at each point came from one of three axis-aligned
projections of its 3D position. On a surface facing the camera that is a straight projection, so the
checker kept the same square size right up to the outline, as if projected onto the object rather than
printed on it. Now every vertex has texture coordinates measured along the surface:

- **First surface:** flattened with a least-squares conformal map (squares stay square on the surface),
  scaled so one texture unit is one unit of surface, oriented like the frame at Find. Large meshes are
  solved on a coarser grid and interpolated by 3D position within each cell (~40 ms at Find for a
  56k-vertex car); interpolating by pixel position squashed the texture on steep sides like a projection.
- **Grown pieces:** each is flattened the same way, then rotated and shifted onto the old coordinates where
  it overlaps the old surface, and the leftover mismatch is faded out from the seam (~1-2 ms a piece).
- **Growth waits for a usable view:** new surface first appears at the outline, seen almost edge-on, where
  depth is worst (every grown piece on the synthetic turntable was >70 degrees off face-on, and 10-30% of
  each folded over). Pixels more than ~72 degrees off face-on are left for a later frame; the gap fill
  covers them meanwhile (turntable coverage 96% instead of 100%).

On the turning car and the turntable the checker now curves over the body and compresses toward the
outline; the triplanar seams are gone. Cost: ~3-5 ms a frame for the per-pixel lookup on a large object
(mug through the server: 12 vs 11 ms for the 3D step, 11.6 vs 11.9 fps). `bench_grow.py --mapping
triplanar` draws the old mapping for comparison.

**Pattern size.** The built-in patterns are big and simple (stripes 8 bands, checker 4x4 per tile, numbered grid 4x4 cells wrapped once), and
the 3D texture repeats 3 times across the object instead of 4: about 2.7x bigger than before. Fine
detail flickered and made every small wrapping error stand out.

**The camera's focal length decides the shape.** Depth is turned into 3D with the camera's focal length.
Depth Pro guesses one per frame, but a wrong guess stretches the object front-to-back by guess/true, and a
model that is too deep makes every turn look smaller to the tracker: new sides then get attached at the
wrong angle and cross each other (the patchwork band after a long turn). On the synthetic clips the guess
was ~2x too long (29-35 degrees of view instead of 56); on real footage it also ran narrow (car 31, mug
52-55 degrees). So the demo now uses a field of view instead (default 60 degrees, a typical laptop webcam;
**Details -> Camera field of view** on the page, applies at the next Find) and rescales Depth Pro's depth
to it, for the first surface and for growth.

| synthetic turntable, 60 degree turn | tracked turn | mean rotation error |
|---|---|---|
| asymmetric object, guessed focal | 25.9 deg | 18.6 deg |
| asymmetric object, true focal | 60.4 deg | 1.5 deg |
| cylinder, guessed focal | 10.3 deg | 19.4 deg |
| cylinder, true focal | 66.6 deg | 3.0 deg |

With the true focal the checker stays one pattern all the way round; a thin seam can remain. If the wrap
still looks stretched or turns too little/too much on your camera, try 50 or 70-80 degrees.
`bench_grow.py --fov clip|auto|<degrees>` picks it for a replay (`clip`: the clip's own K when it has one).

**Following the image's motion (`flow_atlas.py`).** On a hand-held cap the depth model gets the thin bill
and the outline wrong: separate grown pieces overlap there, so the checker did not run along the bill
and shattered at the edges as the cap turned. Layered Neural Atlases (Kasten et al. 2021) solve this
class of problem by fitting, per video, a map from every pixel to a flat canvas that the video's own
motion keeps consistent. That fit takes hours, so the demo uses a live stand-in:

- Last frame's texture coordinates are carried to this frame with dense optical flow (DIS, smoothed over
  the object). Where the 3D model is unreliable, the pattern moves exactly as the image does, so it can't
  jump or shatter. Each region of these carried coordinates relaxes toward a smooth (quadratic) map,
  which keeps bends and removes twists from small flow errors, a cheap stand-in for the atlas's
  smoothness terms.
- Where the model can be trusted (facing the camera, locally smooth, not at the outline), coordinates are
  pulled toward the model's along-the-surface coordinates. A pixel the model has already confirmed is
  pulled 70% of the way each frame. A pixel whose coordinates are still a guess from the gap fill
  snaps to the model at once (surface turning into view on a turntable). The pull was 15% at first,
  to hide pose jitter, but on a hand-held mug the texture then lagged the model while it moved and
  visibly slid into place for about a second once it was held still (0.19 of a pattern repeat over
  16 still frames; 0.03 at 70%, the same as the model alone). The model's jitter turned out small.

On the cap recording, motion-compensated flicker fell from 39 to 28 at the 15% pull (33 at 70%; grey levels, 0-255) and the
checker now follows the bill; under the bill, where the cap was first seen edge-on, it is still messy.
The step costs ~10 ms a frame. **Details -> Follow the image's motion** on the page (and
`bench_grow.py --no-atlas`) turns it off for comparison.

**No more dropouts when the pose is lost.** The 3D pose comes from feature points tracked on the
object (PnP needs 15 that agree). A black, folding cap has too few: on one recording the pose was lost
for 38 of 118 frames, which blanked the texture, and every ~0.6 s of loss rebuilt the model from
scratch in a new layout. The object's mask is still tracked through all of that, so now:

- **Lost frames** draw the texture from coordinates carried on the optical flow alone, which relax
  harder toward a smooth map since nothing else holds them. The pattern keeps moving, and folding,
  with the object.
- **A rebuild keeps the atlas.** On the rebuilt model's first frame its surface coordinates are lined
  up with the carried ones by a rotation, uniform scale (at most 1.5x) and shift, fitted robustly over
  their overlap. Then the carried pixels count as only half-confirmed, so the pull toward the clean
  new model undoes, within a few frames, whatever the flow bent while the pose was lost. A smooth
  (quadratic) map fits the overlap better, but it bends the clean model into the bent coordinates and
  keeps the bend for good. Without the scale, the pattern jumped up to 2x in size: the depth model's
  absolute scale varies between views of the cap.
- **Rebuild after 0.3 s of loss instead of 0.6 s.** A rebuild no longer jumps the pattern, so sooner
  is better: less time on flow alone. Each rebuild still pauses the video ~250 ms while depth runs.

On that recording (offline replay of the recorded inputs; the stretch is the median log ratio of the
coordinate map's two stretch directions, 0 for square checker squares):

| | blank frames | stretch | flicker |
|---|---|---|---|
| 3D model alone (before) | 25 of 118 | 0.38-0.44 | 41-42 |
| flow atlas, quadratic alignment | 0 | 1.28 | – |
| flow atlas, as committed | 0 | 0.66 | 32 |

Where the pose stays lost for long (the cap folded and turning), the carried pattern still squashes
into stripes until the next rebuild.

**Small objects: depth on a zoomed-in crop.** A mug ~70 px across in a 640 px frame is too small
for the depth model to see its shape. On the whole frame it came out as a tilted flat board, and on one
Find frame it was put 2x too far, behind the hand holding it, with its edges bleeding into the wall:
a deep wedge 5x too big, which distorted the texture until the model was rebuilt. Depth now runs on a
square crop 2.5x the object's size, resized to 512 px, for the first model and every growth request.
The crop is the same camera zoomed in (focal x zoom), so the depth maps back exactly. On the mug,
distance was consistent (0.51-0.62 m on every frame instead of 0.51-1.18) and the false left-to-right
tilt dropped 2-5x, and the texture wraps it like a printed label. A tighter 1.5x crop was worse: the
model needs some surroundings to judge depth. Objects already bigger than ~80% of the frame use the
whole frame. The synthetic turntables track the same (mean rotation error 1.6 vs 1.4 deg, 3.0 vs 3.0).
`bench_grow.py --no-crop` turns it off.

**Distance.** Moving the object up to ~2x closer is tracked within 1% of its true size (simulated by
zooming into a frame), and the pattern grows with it. To look into a case where it does not, press
**Record** on the page: besides the video on the Desktop, the server now saves the camera frames and masks
to `realtime_tracking/data/live_rec/<time>/`, which `bench_grow.py --clip live_rec/<time>` replays.

## Clean texture at the edges (`live_texture.py`)

The texture used to break into shards and streaks along the outline and on steep parts. Three causes,
all fixed at draw time (geometry and tracking are unchanged):

- **Flat per-triangle normals** (triplanar mapping only). Triplanar picks its projection from the normal; on a mesh from noisy
  depth, neighbouring triangles picked different projections (a mosaic of shards). The normals are now
  averaged over ~5 px, and the blend is sharper (|n|^12), so each area shows one projection with a thin
  seam instead of a grey mix of two.
- **One texel per pixel.** Where the surface turns away, a pixel spans many texture cells and point
  sampling aliased into noise. The texture is now mipmapped (trilinear + anisotropic on the GPU), from a
  per-pixel footprint that ignores seams between merged pieces.
- **The depth skirt.** Monocular depth blurs across the outline, so the mesh rim slopes back and is seen
  nearly edge-on (streaks). Rim pixels within 8 px of the outline that are seen more than ~70 degrees off
  face-on are dropped and the gap fill continues the surface from the interior. The outline gets a
  1 px soft alpha edge.

With the GL renderer this runs as one fragment shader (~3 ms on a large object) and the texture step is
slightly faster than before (car-roundabout 13.8 vs 15.5 ms median; mug through the server 3.8 vs 4.3 ms);
without GL a NumPy version is used (~10 ms on a large object). `bench_grow.py --legacy-texture` draws the
old way for comparison.

## Tools

```bash
.venv/bin/python realtime_tracking/live/bench_grow.py --method fastgrow --clip car-roundabout --texture numbers --save out/
.venv/bin/python realtime_tracking/live/bench_grow.py --method exp12 --clip synthetic/asymmetric_turntable_seed0
.venv/bin/python realtime_tracking/live/replay_client.py --clip tmt/dl_mugIII_s1 --prompt "a mug" --step 2 --idle 3
.venv/bin/python -m pytest realtime_tracking/live/test_fast_grow.py realtime_tracking/live/test_live_texture.py realtime_tracking/live/test_surface_uv.py
```

To replay a clip without ground-truth masks offline, record the server's masks once
(`replay_client.py ... --save-masks masks/`) and pass them to `bench_grow.py --masks masks/` (same
`--step`). `--texture checker` matches the page's checker.

`bench_grow.py` runs only the 3D part on a clip (DAVIS, `synthetic/<clip>` or `tmt/<clip>` under
`geometry/data`); `replay_client.py` drives a running server over its WebSocket like the page does.

Server flags: `--depth-model depthpro2_b` (slightly better depth, ~0.13 s), `--wrap exp12` (needs
`coremltools` and the Core ML model below), `--detector efficientsam3` (see the parent README).

## Experiment 12 with Core ML depth (optional)

Selectable in the page's Wrap menu when `coremltools` is installed and the model is present:

```bash
.venv-demo/bin/hf download apple/coreml-depth-anything-v2-small \
  --local-dir realtime_tracking/data \
  --include 'DepthAnythingV2SmallF16.mlpackage/*'
```

The Core ML model is Apple's Apache-2.0 Depth Anything V2 Small; `DEPTH_COREML_MODEL` points elsewhere.
Its "Depth Pro" first-frame option starts Depth Pro in a new process on every Find (~6 s on an M4 Pro,
~13 s on an M3 Pro; keep the object still).
