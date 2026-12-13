# Live texture wrap demo

Type the name of an object ("mug", "hat"), hold it up to the laptop camera, and press Find. The page
paints a texture onto that object, keeps it attached as the object moves, and extends it onto new sides
as the object turns. Everything runs locally on an Apple-silicon Mac at about 11-12 fps.

This file explains how the demo works, stage by stage. The experiments that led to each design choice,
and the numbers behind them, are in [RESEARCH_REPORT.md](../../RESEARCH_REPORT.md).

## Setup and run

From the repository root:

```bash
uv venv --python 3.12 .venv-demo
uv pip install --python .venv-demo/bin/python -r realtime_tracking/live/requirements-demo.txt
uv pip install --python .venv-demo/bin/python --no-deps \
  "git+https://github.com/apple-aiml-research/ml-depth-pro-2@aa389cbb0b74341664ed663a0966c859905cd6c0" pillow-heif
brew install libusb  # required by Open3D on macOS
```

The repo's main `.venv` works too if it has these packages. Model weights are downloaded separately and
not committed. Request access to `facebook/sam3` on Hugging Face first, then:

```bash
.venv-demo/bin/hf auth login
.venv-demo/bin/hf download facebook/sam3
.venv-demo/bin/hf download yonigozlan/EdgeTAM-hf
.venv-demo/bin/hf download apple/DepthPro2-S
.venv-demo/bin/hf download apple/DepthPro2-focal
```

DepthPro2 weights are licensed for research use only. Start the server and open the page:

```bash
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 .venv-demo/bin/python realtime_tracking/live/server.py
```

Open http://localhost:8766. The models load as soon as the server starts and the page shows their
progress (about 5 s with a warm disk cache, 10-17 s cold). Then: **Start camera**, type the object's
name, hold it still and press **Find**. Turn it slowly; new sides get texture within a few frames.
The server listens on localhost only.

## How it works

The browser captures the camera, sends one JPEG frame at a time to the Python server over a WebSocket,
and waits for the answer before sending the next. Frames never queue up, so the frame rate on screen is
exactly how fast the Mac can process them. The server returns the object's mask and a picture of the
texture as it should appear on the object; the page combines them with the camera frame.

```
 browser                 server (server.py)
 ───────────             ──────────────────────────────────────────────────────────────────
 camera frame ─JPEG─►    1. Find (once): SAM 3 turns the text into a mask      ~0.3-0.4 s
                         2. Track: EdgeTAM follows the mask                    every frame, ~55 ms
                         3. Shape (once): depth on a crop -> 3D mesh           at Find, ~0.3 s
                         4. Pose: tracked feature points + PnP                 every frame  ┐
                         5. Grow: depth on new sides, stitched on              background   │ ~11 ms
                         6. Texture coordinates: along the surface, carried                 │ a frame
                            by optical flow where the shape is unreliable                   │ for 4-7
                         7. Draw: GPU render of the textured mesh              every frame  ┘
 mask + texture ◄────
 8. shade by the frame's brightness, cut to the mask, show
```

Three models do the heavy lifting. SAM 3 and the depth model each run in their own child process
(`models_proc.py`), so they load in parallel with EdgeTAM and never block each other. EdgeTAM and the 3D
steps run on one worker thread in the server process, because PyTorch's Mac GPU backend (MPS) is not
safe to drive from several threads at once.

### 1. Find the object from text (SAM 3)

SAM 3 turns a text prompt into a mask of the matching object. It is accurate but slow on a laptop: about
1.2 s to encode an image and 0.3 s to decode a mask for a prompt. To hide the encoding time, while
nothing is being tracked the SAM 3 process keeps encoding the newest camera frame, back to back. When
you press Find, only the text-and-mask decoder runs, on the most recent encoded frame (at most 2.5 s
old), so Find takes about 0.3-0.4 s. Tracking starts from that frame, which is why the page asks you to
hold the object still for a moment.

Short noun phrases work best ("a white car", not "a white car crossing a signal"). A distilled model,
EfficientSAM3, can stand in for SAM 3 (`--detector efficientsam3`; setup in
[../README.md](../README.md)).

### 2. Follow the object (EdgeTAM on a crop)

After Find, EdgeTAM, a video tracker built for phones, follows the mask from frame to frame. It runs at
512 px on a square crop around the last mask, which is nearly as accurate as the full 1024 px frame and
more than twice as fast (the tracking experiment in the report). This takes about 55 ms per frame, most
of each frame's time.

### 3. Build a 3D shape at Find (depth on a crop)

On the first tracked frame, the depth model (DepthPro2-S, about 0.1 s) estimates how far each pixel is
from the camera. Two details matter a lot:

- **Depth runs on a zoomed-in crop.** A mug 70 px wide in a 640 px frame is too small for the depth
  model to see its shape. Depth runs on a square crop 2.5× the object's size, resized to 512 px. The crop
  is the same camera zoomed in, so the depth maps back to the full frame exactly.
- **A fixed field of view, not the model's guess.** Turning depth into 3D points needs the camera's
  focal length. Depth Pro guesses one per frame, but a wrong guess stretches the object front to back,
  and the tracker then sees every turn as too small. The demo assumes a 60° horizontal field of view
  (typical for a laptop webcam; adjustable under **Details → Camera field of view**) and rescales the
  depth to match.

The depth inside the mask is lightly smoothed and turned into a triangle mesh in the object's own
coordinate frame. Pixels on the outline, where depth mixes object and background, are left out.

### 4. Track the 3D pose (feature points + PnP)

Each frame, corner-like feature points on the object are followed with Lucas-Kanade optical flow. Each
point's 3D position on the mesh is known, so the object's rotation and position can be solved from
where the points now appear (PnP with RANSAC; it needs 15 points that agree). This is the pose method
that won Exps 3 and 4 in the report.

Every ~10° of turn the tracker saves a keyframe, so it can re-find the pose after losing it. If the pose
stays lost for 0.3 s while the object is still in view (a plain, dark or folding object can run out of
feature points), the shape is rebuilt from the current frame.

### 5. Grow the shape onto new sides (`fast_grow.py`)

The first mesh only covers the side that faced the camera at Find. As the object turns, part of the mask
is no longer covered by the mesh. When at least 4% of the mask is uncovered and the object has turned at
least 6° since the last request (or 15% is uncovered, after a jump), the current frame is sent for depth
in the background. Tracking does not wait for it. At most about 8 requests go out per second.

When the depth comes back (about 0.12 s later):

1. **Fit it to the existing mesh.** Monocular depth has an unknown scale and offset in every frame. The new
   depth is scaled (and shifted, when that fits better) to match the mesh where the two overlap, near the
   uncovered region. The pose from PnP is trusted; there is no ICP alignment step.
2. **Remove the step at the seam.** Any remaining difference along the seam is spread smoothly into the
   new region, so the new piece meets the old surface without a ridge.
3. **Mesh only the new pixels**, at every second pixel, overlapping the old surface by 2 px so no crack
   shows, and add them to the model.
4. **Skip surface seen almost edge-on.** New surface first appears at the outline, where depth is worst.
   Pixels facing more than ~72° away from the camera wait for a later frame.

Until a new piece lands, thin gaps along the outline are filled by extending the nearest covered
surface outward. Requiring a turn before each request keeps the number of stitched pieces low (12
instead of 40 on a 12-second mug recording); each piece boundary is a potential seam in the pattern.

### 6. Texture coordinates

**Along the surface (`surface_uv.py`).** Each vertex gets 2D texture coordinates measured along the
surface, so the pattern curves over the object like a printed label instead of being projected through
it. The first mesh is flattened with a least-squares conformal map (small squares stay square), scaled so
the pattern repeats about 3 times across the object, and oriented like the camera's view at Find. Each
grown piece is flattened the same way, then rotated and shifted onto the old coordinates where they
overlap; any leftover mismatch fades out from the seam.

**Following the image's motion (`flow_atlas.py`).** The depth model gets thin parts and outlines wrong
(a cap's bill, the edge of a mug), and the pattern would shatter there. So each pixel's texture
coordinates are also carried from the last frame to this one with dense optical flow (DIS, smoothed over
the object), and kept smooth by relaxing each region toward a low-order fit. Where the 3D model is
trustworthy (facing the camera, locally smooth, away from the outline) the carried coordinates are
pulled 70% of the way toward the model's coordinates each frame; elsewhere the optical flow decides. If
the pose is lost, the texture keeps moving with the optical flow alone, and when the shape is rebuilt its
coordinates are lined up with the carried ones (rotation, uniform scale, shift) so the pattern does not
jump. This is a live stand-in for Layered Neural Atlases, which solve the same problem offline. The
**Follow the image's motion** checkbox turns it off: the texture then comes from the 3D model alone.

### 7. Draw the texture (`live_texture.py`)

The mesh is rendered at the tracked pose on the GPU (the OpenGL renderer from the `wrap3d` package),
giving each pixel its point on the object and its texture coordinates. A fragment shader samples the
texture with mipmaps, so a surface turning away blurs smoothly instead of flickering. Rim pixels near the
outline that are seen nearly edge-on are redrawn from the interior, and the outline gets a 1 px soft
edge. Pose, growth bookkeeping, texture coordinates and drawing together take about 11 ms a frame.

### 8. Compose on the page (`index.html`)

The page multiplies the texture by the camera frame's grayscale brightness, scaled so the average over
the object stays near the texture's own brightness. The texture thus picks up the object's real shading,
shadows and highlights. The result is cut to the mask and drawn over the frame. Pixels the model hasn't
covered yet show the plain video.

## Page controls

| Control | What it does |
|---|---|
| Start camera / Find / Stop | Camera on; find the named object and start; stop and clear |
| Mirror | Flip the picture left to right |
| Record | Save the camera frames and masks to `realtime_tracking/data/live_rec/<time>/` for offline replay (gitignored) |
| Textures | numbers (default), checker, dots, stripes, plaid, rainbow, orange peel, or upload an image |
| Details → Camera field of view | The camera's horizontal field of view, applied at the next Find. Try 50 or 70-80° if the wrap looks stretched or turns too much or too little |
| Details → Follow the image's motion | Optical-flow carrying of texture coordinates (step 6) |
| Details panel | Frame rate, round-trip time, coverage, pieces grown, per-stage timings |

## Server options

```
--depth-model depthpro2_s   depth model: depthpro2_s (default, ~0.11 s), depthpro2_b (~0.13 s),
                            dav2_metric_indoor_small (no focal length: uses the 60° default)
--detector auto|sam3|efficientsam3
--size 512                  EdgeTAM input size; --no-crop tracks the whole frame
--wrap fastgrow|exp12|sf3d  3D wrap at start (the page's Wrap menu can switch when more than one is available)
--port 8766
```

Other wraps, kept for comparison with the experiments:

- **Exp 12 with Core ML depth** (`coreml_exp12.py`, by Aaditya Agnihotri): the keyframe-memory method from
  Exp 12 with Depth Anything V2 Small running on the Neural Engine. It appears in the Wrap menu when
  `coremltools` is installed and the model is downloaded:
  ```bash
  .venv-demo/bin/hf download apple/coreml-depth-anything-v2-small \
    --local-dir realtime_tracking/data --include 'DepthAnythingV2SmallF16.mlpackage/*'
  ```
  Its "Depth Pro" first-frame option starts Depth Pro in a new process on every Find (about 6-13 s; hold
  the object still).
- **Full mesh from SF3D** (`--sf3d`; `wrap3d_live.py`, `build3d.py`, `sf3d_cli.py`): builds a closed mesh
  with Stable Fast 3D in the background after Find (about 60 s). Needs `realtime_tracking/data/sf3d_venv`
  and `realtime_tracking/data/geometry_ref`.
- **Earlier 2D wraps** (`mesh_wrap.py`: homography + 2D mesh; `shape_wrap.py`: cylinder;
  `torso_wrap.py`: turning torso, with `--shapes`): the server still computes them when no 3D wrap is
  selected, but the page now always selects one and only displays 3D results.

## Files

| File | Role |
|---|---|
| `server.py` | WebSocket server, model loading, per-frame loop, recording |
| `index.html` | The page: camera, controls, textures, compositing |
| `models_proc.py` | Runs SAM 3 / EfficientSAM3 and the depth model in child processes |
| `efficient_sam3.py` | EfficientSAM3 wrapper |
| `depth_service.py` | Background depth requests (`AsyncDepth`) |
| `fast_grow.py` | The 3D wrap: shape at Find, PnP pose, growth, gap fill, re-anchoring |
| `surface_uv.py` | Texture coordinates along the surface |
| `flow_atlas.py` | Carrying texture coordinates with optical flow |
| `live_texture.py` | Drawing: mipmapped sampling, edge clean-up, GL shader |
| `exp5_live.py`, `coreml_exp12.py` | Exp 5 / Exp 12 live wrappers (fast grow reuses parts of them) |
| `bench_grow.py` | Replays a clip or recording through the 3D part offline and scores it |
| `replay_client.py` | Drives a running server over its WebSocket, like the page |
| `test_*.py` | Tests |

The 3D code builds on the `wrap3d` package in `geometry/` (mesh building, PnP, keyframe memory and the
GL renderer), which the demo imports directly. The SAM 3 and EdgeTAM wrappers live in
`realtime_tracking/tracking/`.

## Offline tools and tests

```bash
.venv/bin/python -m pytest -q realtime_tracking/live
.venv/bin/python realtime_tracking/live/bench_grow.py --clip car-roundabout --texture numbers --save out/
.venv/bin/python realtime_tracking/live/bench_grow.py --clip live_rec/<time> --texture checker
.venv/bin/python realtime_tracking/live/replay_client.py --clip tmt/dl_mugIII_s1 --prompt "a mug" --step 2 --idle 3
```

`bench_grow.py` runs only the 3D part on a clip (DAVIS, `synthetic/<clip>` or `tmt/<clip>` under
`geometry/data`, or a recording under `realtime_tracking/data/live_rec/`), with the clip's masks, paced
at 12 fps. Useful switches: `--method exp12` (Exp 12 instead of fast grow), `--no-atlas`, `--no-crop`,
`--fov clip|auto|<degrees>`, `--mapping triplanar` (the older projection-style mapping),
`--depth depthpro2_b`. `python reproduce.py demo` runs the tests and the standard replays.

## Limits

- Rigid objects only. PnP assumes the shape doesn't bend; on a folding cap or a person the texture relies
  on optical flow until the next rebuild.
- Plain, dark or shiny objects give PnP few feature points, so the pose is lost more often.
- Surface first seen nearly edge-on gets poor depth (the underside of a cap's bill stays messy).
- Each rebuild pauses the video for about 250 ms while depth runs.
- For far, flat-on objects PnP constrains distance weakly, so stitched pieces fit less well.
