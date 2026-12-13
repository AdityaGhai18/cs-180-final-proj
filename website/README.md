# Project website

The CS 180 final project website: the write-up (`site/index.html`) and the experiment log (`site/experiments.html`). Plain HTML and CSS, no build step. [PLAN.md](PLAN.md) has the outline, the story, and the media shot list.

## Folder layout

```
website/
  PLAN.md        what goes where, and why
  README.md      this file
  scripts/       media tools, run locally (not deployed)
  raw/           big source files: deck exports, recordings (ignored by git)
  site/          everything public; Vercel serves this folder
    index.html, experiments.html, css/, js/, media/, vercel.json
```

Anything inside `site/` is published, so keep notes, scripts and source files outside it.

## Preview locally

```bash
python3 -m http.server 8000 -d website/site
```

Then open http://localhost:8000. Use the server rather than opening the file directly, so videos load and seek the way they will once deployed.

## Current media and remaining shots

All 14 original slots have content. The [write-up](site/index.html) identifies the live recordings, benchmark replays and still images. Keep the standalone write-up within four pages when changing the text.

| Take | What to capture | Where it goes |
|---|---|---|
| Mug, 10–15 seconds | Screen-record the whole app. Type “mug”, press Find, turn the mug about 90° and switch from checks to orange peel. Press Record in the app too for a clean gallery clip. | Replace the cap teaser and the TMT mug gallery replay. |
| Shoe, 6–10 seconds | Use fast grow. Start at the laces and turn to show the side and sole. | Replace the shoe still in the first gallery row with a video. Keep the Exp 12 clip for comparison. |
| Cap, 6–10 seconds | Press Record in the app and tip the brim toward and away from the camera. Keep the matching raw frames and masks. | Replace the nearly still flow comparison with one that shows motion. |

The current app saves the camera view with the pattern to `~/Desktop/texture-recording-*`. While connected to the local server, it also saves input frames, masks and metadata to `realtime_tracking/data/live_rec/<timestamp>/`. Use those frames and masks for paired replays. The screen recording is the one that shows the controls.

### Sources for this version

- The teaser and gallery cap come from different parts of `texture-recording-20261212-181612-5a8fa655.mp4`. The flow comparison replays the first 2.6 seconds before the pattern appears. The reported cap metrics come from separate trials.
- The mug footage is [TMT](https://sites.ualberta.ca/~vis/trackDB/) sequence `dl_mugIII_s1`, frames 101–546 in steps of five, replayed at 12 fps. The depth and flattened mesh figures use its first selected frame. Both sides of each comparison share SAM 3 and EdgeTAM masks. The mapping comparison disables the flow atlas on both sides.
- The shoe still uses `data/images/03_running_shoe.png` and `outputs/running_shoe/sam_mask.png` with the current wrapper. The three older gallery videos come from the presentation.
- The tracking chart uses the [M3 Pro benchmark](../realtime_tracking/README.md). The coverage chart uses the [last ten frames of each test](../RESEARCH_REPORT.md). The related-work diagram groups examples by when they run and what they follow.
- The site includes the original presentation PDF and an SVG export of `live_texture_wrap.excalidraw` with edits to the labels and growth rule. The source drawing is unchanged.

### How to check the data section

From the repo root, run `.venv/bin/python website/scripts/data_stats.py` for the geometry counts. Add `--models` to count parameters on CPU using the [cached live checkpoints](../realtime_tracking/live/README.md). The script sums PyTorch parameters once per module, excluding buffers. DepthPro2-S loads a separate focal length estimator, which the table breaks out of its total.

The [geometry matrix](../geometry/wrap3d/runner/matrix.py) covers experiments 1–10. We exclude the unrun experiment 7 and skipped recordings, then deduplicate targets across experiments, masks and label sources. We count the same DAVIS video or YCB frame window once across targets. The 9,966 frames describe that benchmark's inputs. Individual runs can skip frames. The tracking benchmark, three generated images and webcam recordings are reported separately.

| Example in the gallery | Source |
|---|---|
| Cylinder | Frame 0 of `cylinder_turntable_seed1` from [the scene generator](../geometry/scripts/make_synthetic.py) |
| Sugar box | [YCB-Video](https://huggingface.co/datasets/bop-benchmark/ycbv), BOP test scene 000049, RGB frame 000200 |
| Tumbling objects | [Kubric MOVi-E](https://github.com/google-research/kubric/tree/main/challenges/movi), 256 × 256 validation split, scene 5397, frame 0. Kubric uses Google Scanned Objects. |
| Mug | [TMT](https://sites.ualberta.ca/~vis/trackDB/), `dl_mugIII_s1/frame00101.jpg` |
| Poster | [POT-280](https://liangp.github.io/data/pot280/), `V06_5.avi`, zero-based frame 315 |
| Car | DAVIS `car-shadow`, the original image from presentation slide 6 |
| Shoe and orange peel | [Project assets](../PROVENANCE.md), `03_running_shoe.png` and `procedural_orange_peel.png` |
| Cap | The unwrapped crop from the first frame of the flow comparison. The 118-frame trial is a separate recording. |

## Adding media

Videos are MP4s that loop silently while on screen, never GIFs (an MP4 is typically 10–30× smaller than the same GIF).

```bash
# a GIF or screen recording → site/media/gallery/mug.mp4 + mug.jpg (poster)
website/scripts/to_mp4.sh path/to/recording.mov website/site/media/gallery/mug
```

Then on the page:

```html
<video data-loop preload="metadata" poster="media/gallery/mug.jpg" src="media/gallery/mug.mp4" muted loop playsinline></video>
```

Keep each clip under about 2 MB, and keep the originals in `website/raw/` (ignored by git). Avoid naming a folder `demos/`: the repo's root `.gitignore` ignores every `*demos/` folder.

To pull the pictures and GIFs out of the class deck again:

```bash
python3 website/scripts/extract_deck_media.py "path/to/CS 180 Final Project Presentation.pptx" website/raw/deck
```

`website/raw/deck/index.txt` lists which picture is on which slide, with the slide's text.

## Deploy on Vercel

One-time setup:

1. In Vercel, **Add New → Project** and import this GitHub repo.
2. Set **Root Directory** to `website/site`.
3. Set **Framework Preset** to **Other**. Leave the build command and output directory empty.
4. Deploy.

After that, every push to `main` deploys, and every pull request gets its own preview link. `site/vercel.json` skips deploys for commits that don't change anything in `website/site/`, and serves pages without the `.html` (so `/experiments` works).
