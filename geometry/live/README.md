# Live texture wrapping (webcam demo)

A local web page that wraps a texture onto an object you name, live, from your webcam.

```bash
.venv/bin/python geometry/live/server.py      # from the repo root
```

Then open <http://localhost:8765> in Chrome or Safari and allow camera access. The first
start takes about 10–20 s while SAM 3 and DepthPro2 load and warm up; the status pill says when it is ready.

## Using it

1. Choose **Webcam** (or **Demo clip**, a DAVIS clip, if you have no camera).
2. Type a short noun phrase (“a mug”, “a book”), hold the object still, and press
   **Lock on** (or click the object in the view). Lock-on takes about 1–1.7 s.
3. If it picked the wrong object, click the right one or press **Next match**.
4. Move the object. Change the texture, tile size and opacity on the right, or upload
   your own image.

Only one browser tab can drive the session at a time. A second tab shows **Use it here**
to take over.

## What runs where

| Step | When | Model / method | Time on an M4 Pro |
|---|---|---|---|
| SAM 3 image encoder | in the background while waiting for lock-on | SAM 3 vision encoder | ~1.2 s |
| Depth + focal length | same, on the same frame | DepthPro2-B (default) or -S; original Depth Pro selectable | ~0.1–0.15 s (Depth Pro ~3.5 s) |
| Find the object | lock-on | SAM 3 text + mask decoder on the pre-encoded frame | ~0.25–0.45 s |
| Mesh + features | lock-on | `MemoryMethod("anchor0")` initialize | ~0.05–0.3 s |
| Pose | every frame | LK tracks + PnP (Exp 3), relocalization to the lock-on view when lost (Exp 5) | ~2 ms |
| Mesh render | every frame | `wrap3d.gl.GLRenderer` | ~3–5 ms |
| Texture + shading | every frame | `wrap3d.gl.gl_shade_and_composite` | ~5–9 ms |

Pressing Lock on waits for the background encode in flight (0–1.3 s, about 0.7 s on
average), then decodes the prompt on that frame, so a lock-on takes 1.0–1.7 s in all
(measured on the car-roundabout clip; it was ~6 s with Depth Pro). The frame it locks on
is up to ~1.8 s old, so hold the object still while it locks on. The focal length is the
median of the last 15 per-frame estimates. DepthPro2 weights are for research use only
(non-commercial licence).

A whole frame, JPEG round trip included, takes about 22 ms (about 45 fps) at 640 px
wide. The tracker's per-frame mask is the model's own outline from the previous frame,
dilated, so no segmentation runs per frame (Exp 8's rendered-mask idea).

## Limits (this first version)

- Only the surface seen at lock-on gets textured. Surface extension (Exp 12's
  depthfit) is not live yet, so turning the object around leaves the new side bare.
- No per-frame segmentation, so a hand in front of the object gets textured too.
- Plain-coloured, shiny or textureless objects track poorly (PnP needs corners to follow).

## Installing DepthPro2

DepthPro2 is not on PyPI, and its package asks for a newer torch than this repo pins, so
install it without dependencies:

```bash
.venv/bin/pip install --no-deps "git+https://github.com/apple-aiml-research/ml-depth-pro-2@aa389cbb0b74341664ed663a0966c859905cd6c0"
.venv/bin/pip install --no-deps pillow-heif
```

Don't install `av`: its bundled FFmpeg clashes with OpenCV's. `wrap3d/depth.py` stubs it out
(DepthPro2 only uses it for video files). The weights (`apple/DepthPro2-B`, `-S`,
`apple/DepthPro2-focal`) download from Hugging Face the first time they're used.
