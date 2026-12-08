# Real-time text-prompted tracking + texture (layer 1)

Self-contained experiment: can we follow an object chosen by a text prompt in live video fast
enough to texture it in real time? Nothing outside this folder is modified; it only reuses the
shared texture `data/textures/procedural_orange_peel.png`.

## The four modes

| Mode | What it does |
|---|---|
| **A** · SAM 3 every frame | Text prompt on every frame. Most accurate per frame, very slow. |
| **B** · SAM 3 once + EdgeTAM | SAM 3 finds the object on frame 0, then the fast EdgeTAM tracker follows it. |
| **C** · B + background re-check | Like B, but every 2 s SAM 3 re-checks alongside the tracker and corrects its memory when the answer arrives. The video never waits. |
| **D** · SAM 3 once + DINO matching | Like B, but tracks by plain DINOv2 feature similarity (baseline). |

## How it's scored

The video is replayed at 30 fps. Each method's compute is timed for real; when it finishes a frame
it takes the newest one that has arrived, skipping the rest, like a live camera. The viewer sees
only the frames a method finished, each with its own mask, so slow methods look choppy and late.

- **J&F**: accuracy against Ref-DAVIS17's hand-drawn masks, on the frames shown.
- **fps**: how smooth the output is (30 = real time).
- **Latency p50 / p95**: delay from a frame arriving to its result; a high p95 means freezes.
- **Startup**: the one-time SAM 3 detection on frame 0 (reported separately).

## Run

From the repo root, with the repo's environment active:

```bash
pip install -r realtime_tracking/requirements.txt
hf auth login                                         # SAM 3 needs approved access
python realtime_tracking/download_ref_davis.py car-shadow
python realtime_tracking/tracking/evaluate.py --video car-shadow --object 1 --prompt "a white car"
```

Outputs go to `realtime_tracking/outputs/<video>_obj<id>/`: `results.csv`, `summary.json`, and
side-by-side videos (`side_by_side.mp4`, `side_by_side_textured.mp4`) showing the live camera next
to each method at its real speed.

## First result (car-shadow, "a white car", M3 Pro, 18 GB)

| Mode | J&F | fps | Latency p50 |
|---|---|---|---|
| A | 0.96 | 0.4 | 2.4 s |
| B | 0.99 | 5.0 | 169 ms |
| C | 0.99 | 6.2 | 152 ms |
| D | 0.93 | 4.3 | 186 ms |

- Accuracy is fine; speed is the problem (5–7 fps vs a 30 fps target).
- The 40-frame clip ends before C's first re-check returns, so B and C behave the same here; the fps
  gap is run-to-run noise (about ±20% on the Mac). C's background SAM 3 is also treated as free in
  the simulation even though it shares the GPU, so its real speed should be at or below B's.

## Benchmark v2: crop and input size (6 DAVIS videos x 4 prompts)

`tracking/bench.py` runs methods on a simulated 30 fps clock (only shown frames are scored; being slow
costs fps). `tracking/prompts.json` has 4 prompts per video, from a category name to a sentence.

```bash
python realtime_tracking/tracking/bench.py --methods B B-crop B@768 B-crop@768 B@512 B-crop@512 A C \
    --out realtime_tracking/outputs/bench_crop
python realtime_tracking/tracking/aggregate.py --out realtime_tracking/outputs/bench_crop
```

`@size` sets EdgeTAM's input size (multiples of 256 only), and `-crop` runs EdgeTAM on a 2x window
around the last mask. E/F (YOLOE) and G (Grounding DINO) are implemented but not run by default.

Mean J&F over the 21 pairs where SAM 3 started on the right object, and median fps (M3 Pro, 18 GB):

| Method | J&F | fps |
|---|---|---|
| B, 1024 | 0.893 (0.921 without one lost-dog run) | 7.9 |
| B-crop, 1024 | 0.922 | 7.7 |
| B, 768 | 0.909 | 12.3 |
| B-crop, 768 | 0.914 | 12.2 |
| B, 512 | 0.842 | 18.6 |
| B-crop, 512 | 0.892 | 18.0 |
| A, SAM 3 every frame | 0.864 (2-3 shown frames) | 0.4 |
| C, 1024 + background SAM 3 | 0.897 | 2.7 |

- The speed comes from the smaller input; the crop wins back accuracy at 512, most for small objects.
- 256 is no faster than 512 (about 56 ms of each step is fixed cost inside EdgeTAM).
- No background SAM 3 check finished in time on these 1.3-3 s clips, so C only shows its GPU cost.
- Per-run JSON (per-frame J, timings, events) is in `outputs/bench_crop/`; mask `.npz` files are not
  committed.

## Live camera demo

```bash
python realtime_tracking/live/server.py      # loads SAM 3 + EdgeTAM crop@512 (~30 s), then open http://localhost:8765
```

Type a short phrase ("shirt"), press Find and hold still for ~3 s while SAM 3 looks; EdgeTAM then
tracks it and the browser draws the chosen texture on the mask (texture swaps are instant, or upload
your own image). The browser sends one frame at a time and waits for the mask, so the shown rate is
the real tracking rate (~12-16 fps on the M-series Mac). "Show the tracked frame" displays the frame
each mask was computed on (no misalignment); unticked, the mask is drawn on the live video and lags
by one round trip. Server listens on localhost only. Flags: `--size 768`, `--no-crop`.

**Faster find with EfficientSAM3** (distilled SAM 3; ~1 s per Find instead of ~2.5-5 s, smaller memory
footprint). It needs Python 3.12, so it gets its own environment under `data/` (gitignored):

```bash
cd realtime_tracking/data
git clone --depth 1 https://github.com/SimonZeng7108/efficientsam3.git efficientsam3_repo
uv venv --python 3.12 es3_venv
uv pip install --python es3_venv/bin/python torch==2.9.1 torchvision==0.24.1 timm==1.0.20 "numpy<2.3" \
    ftfy==6.1.1 regex iopath huggingface_hub pillow opencv-python-headless einops psutil pycocotools \
    scipy hydra-core omegaconf transformers==5.23.0 aiohttp==3.12.15
mkdir es3_weights && curl -L -o es3_weights/efficientsam3_tinyvit.pt \
    https://huggingface.co/Simon7108528/EfficientSAM3/resolve/main/efficientsam3_ft/efficientsam3_tinyvit.pt
cd ../.. && realtime_tracking/data/es3_venv/bin/python realtime_tracking/live/server.py   # picks EfficientSAM3
```

On the first frames of our 24 benchmark prompts, EfficientSAM3-TinyViT found the right object 20/24
times (SAM 3: 17/24) with slightly coarser masks; on 24 clothing tests it found 23/24 at score 0.3.
`--detector sam3` forces SAM 3.

### Texture wrapping (Wrap menu)

| Option | What keeps the texture attached | Speed (M3 Pro) |
|---|---|---|
| **Hybrid** (default) | 2D only (`live/mesh_wrap.py`, `HybridWarp`): ~300 Shi-Tomasi points tracked with LK give one RANSAC homography for the overall motion; a 12 px mesh then corrects local bending (≤6 px/frame, smoothed). "Extend to new surface" gives newly visible areas coordinates continued from their neighbours; "Curve with depth" lays the texture out by surface length from one Depth Anything V2 Small pass at Find (tracking never uses depth). | ~8-17 ms/frame, ~15 fps overall |
| Box | Texture stretched over the mask's box | free |
| Exp 3 / 5 / 12 | Teammates' 3D shell (`live/exp5_live.py`, their code unmodified): depth at Find → shell → PnP; Exp 5 grows it with new depth (surface memory), Exp 12 (Aadi) fits each new depth frame's scale to the shell and fixes the edge seam. "Depth at Find": Depth Anything V2 Small (~20 ms) or Depth Pro (~13 s, hold still). Rigid objects only. | ~30-90 ms/frame, ~8 fps |

Scored with the geometry branch's harness on DAVIS with TAP-Vid points (slip = texture drift in tiles,
lower is better; coverage = share of the object textured): on front-facing people (lab-coat) the
hybrid slips 0.032 with 100% coverage (homography alone 0.031 / 99%, the 2D mesh alone 0.047 / 100%,
depth shell + PnP 0.032 / 85%). On the turning car (car-roundabout), coverage at the last frame:
Exp 5 37%, Exp 12 99% (both with Depth Pro); with Depth Anything at Find, Exp 12 drops to 49%.
New surface (an object turning away) is the open problem: every method either leaves it bare or
invents coordinates.

The 3D options need the geometry code and extra packages in the EfficientSAM3 environment:

```bash
cd realtime_tracking/data && mkdir geometry_ref && \
    git -C ../.. archive origin/aadi/exp12-pnp-depthfit geometry/wrap3d | tar -x -C geometry_ref
brew install libusb   # Open3D needs it on macOS
uv pip install --python es3_venv/bin/python open3d==0.20.0 matplotlib
```

Experimental flags (off by default): `--shapes` (cylinder for bottles, turning torso template with
MediaPipe Pose + per-frame depth for shirts; needs `mediapipe` and `data/models/pose_landmarker_full.task`),
`--sf3d` (full mesh from Stable Fast 3D after Find, ~60 s; needs `data/sf3d_repo` and `data/sf3d_venv`).
The page's Record button saves frames, masks and readings to `data/live_rec/` for offline replay.

## Notes

- **Use short noun phrases.** SAM 3 found nothing for the dataset sentence "a white car crossing a
  signal" but found the car for "a white car" (IoU 0.98).
- **SAM 3 runs in 16-bit on the GPU.** In 32-bit on an 18 GB Mac, time per frame grew from 4 s to
  40 s as memory filled and the system swapped; 16-bit stays at about 2.3 s with the same masks.
- EdgeTAM is given consecutive internal frame numbers, because its memory looks up "the previous N
  frames" and skipped frames would otherwise leave holes.
