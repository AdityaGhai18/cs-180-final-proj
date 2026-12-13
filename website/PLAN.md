# Project website plan

A plan for the CS 180 final project website: what it says, in what order, what media it needs, and how the folder is laid out. Nothing here is built yet. Sources: the proposal (a month ago), the 2-minute class deck, the pipeline diagram (`live_texture_wrap.excalidraw`), and `RESEARCH_REPORT.md`.

## The story in one paragraph

Name an object, pick a pattern, and it wraps around the object **live, following its 3D shape**. The project pushes on two axes at once:

- **Speed:** wrap the object as the video plays, on a laptop, instead of processing a recorded video for minutes on a datacenter GPU.
- **Realism:** the pattern looks printed on the object. It sticks to the same spot as the object moves, bends with its 3D shape, and covers new sides as they turn into view.

Existing work gets one axis or the other: offline editors are realistic but slow, and live filters are fast but flat or limited to prepared objects. Our way to get both is a division of labor: **the big foundation models run once, and classic CS 180 tools (optical flow, PnP, RANSAC, inverse warping, mipmaps) do the work on every frame.** The experiments are the story of pushing realism forward without breaking the speed budget, and the biggest lesson was that the pattern can only be as good as the 3D surface it knows about, so the final system grows its 3D model as new sides of the object come into view.

Every section should come back to the two axes.

## Who reads it and what they need

- **Course staff**, grading against the Heilmeier questions, the "position your work" and "creative process" guidance, and how we iterated with coding agents.
- **Classmates and visitors**, who should get it from the first video and two sentences.

So: video first, plain words first, technical detail in short labeled sections, and the full experiment log on its own page.

## Pages

| Page | What | Length |
|---|---|---|
| `index.html` | The write-up: the narrative, the pipeline, the results, the limits. This is the "up to 4 pages" document. | ~2,000–2,400 words of prose, plus figures and captions |
| `experiments.html` | The experiment log: one card per experiment (question, what we did, what we found, one number, one visual). Linked from the write-up as an appendix. | Not bound by the 4 pages, but concise: plain technical English, a few sentences per card |

## The write-up, section by section

Each section lists the Heilmeier question(s) it answers, so all eight are covered without answering them one by one. Word counts are targets.

### 1. Hero (no section title)

- Title, the four names, links to code, slides, and the experiment log.
- **Teaser video** (10–15 s, autoplays, muted, loops): someone types "mug", presses Find, turns the mug, switches from checker to orange peel mid-turn.
- One sentence under it: *Name an object, pick a pattern, and watch it wrap around the object live, on a laptop.*

### 2. What we're trying to do (~150 words) — Q1

No jargon at all. The mug example, then the two goals in everyday words: **fast** (it happens while you move the mug, on a laptop, not minutes later) and **realistic** (it sticks to the same spot as the mug moves, bends around its shape, and covers new sides as they turn into view). Applications from the deck: previewing designs, virtual try-ons, creative filters.

### 3. What exists, and where it stops (~300 words) — Q2, positioning

One figure does most of the work: a **map of existing work on the two axes**, speed across (offline, minutes per video → live on a laptop) and realism up (whole-frame restyle → flat 2D patch → follows the 3D shape). Existing work lands in the top-left (realistic, offline) or bottom-right (live, flat or template-only); ours sits top-right. A table below the figure gives the details:

| Work | Live | Laptop | One named object | 3D-aware |
|---|---|---|---|---|
| Artistic style transfer for video (Ruder et al. 2016) | no | no | no (whole frame) | no |
| Layered Neural Atlases (Kasten et al. 2021), CoDeF | no (per-video fitting) | no | yes | 2D atlas |
| Text2LIVE (Bar-Tal et al. 2022) | no | no | yes, from text | 2D atlas |
| Refaçade (Huang et al. 2025), diffusion editors | no | no (datacenter GPU) | yes | implicit |
| Virtual mirror (Hilsmann & Eisert 2009), AR filters | yes | yes | only prepared objects / templates | 2D mesh or authored template |
| **Ours** | **11–12 fps** | **Apple-silicon Mac** | **any object, from text** | **grows a 3D mesh** |

Text around it: the gap is the combination, not any single row. Name the closest neighbors honestly (Hilsmann & Eisert is the ancestor of our 2D mesh and brightness shading; Layered Neural Atlases inspired our live flow atlas).

### 4. Our idea, and why we thought it could work (~250 words) — Q3

Three ideas, each tied to an axis, with one supporting number:

1. **Speed: heavy models once, light tools every frame.** SAM 3 on every frame runs at 0.4 fps; SAM 3 once plus EdgeTAM runs at 5–18 fps with equal or better mask accuracy (tracking experiment).
2. **Realism: a 3D model of the object, tracked with PnP.** A mesh from one depth map plus PnP pose tracking slips less than a homography on every dataset and covers far more of the object than dense flow, at 40–54 fps for the wrapping alone (Exp 3).
3. **Both: grow the shape and borrow the video's motion.** The surface seen at the start limits everything (Exp 8), so new depth is stitched on as the object turns (fast grow: coverage at the end of car-roundabout 0.57 → 1.00). Dense optical flow fills in where the 3D model is wrong, at little cost.

Why we had hope: each piece was a known, fast, well-understood tool; the risk was in the composition, and we could measure the composition on both axes (section 7).

### 5. What we tried, along each axis (~450 words) — Q6, "creative process"

The journey section, told as two threads that pull against each other: every realism gain had to fit the speed budget. A figure can plot each experiment on the same two-axis map from section 3, with arrows showing the path from the still-image baseline to the final system. Lead with the decisions, not the chronology.

**Speed thread.**

1. **Still image first (Exp 0):** text-to-mask works and brightness shading already looks lit, but SAM 3 takes seconds per frame on a laptop.
2. **Find once, track cheaply (tracking experiment):** SAM 3 once plus EdgeTAM; 512 px on a crop around the last mask wins back the accuracy a small input loses.
3. **Shortcuts that cost too much realism or robustness (Exps 8, 9):** skipping segmentation with the rendered model's outline (2× faster, but misses occlusion), and feed-forward 3D models for the pose (CUT3R, VGGT: 0.4–2.6 s a frame, far over budget).

**Realism thread.**

4. **2D isn't enough (Exp 1):** a homography slides when the object rotates; dense flow sticks but covers too little of the object.
5. **3D pose (Exps 2–4):** a mesh from one depth map tracked with PnP beat ICP on fresh depth every frame. Bundle adjustment (Exp 6) helped turntables but cost ~7 fps and caused jumps.
6. **The real limit is surface the camera hasn't seen (Exps 5, 8, 10, 11, 12):** shape completion from one photo took 5 minutes at startup (Exp 10), a growing surfel model covered everything but drifted (Exp 11), and fitting new depth by scale at the PnP pose (Exp 12) led to fast grow.
7. **Making it look printed, in a real hand:** conformal flattening, the 60° field-of-view fix, the flow atlas for thin edges, carrying the pattern when the pose is lost, depth on a zoomed crop for small objects.

The class presentation is a good waypoint here ("at presentation time we had X; since then we added Y").

### 6. How it works (~400 words) — the method

- The **pipeline diagram**, re-exported from the Excalidraw file as SVG, with the step numbers kept so the text can refer to them.
- Under it, three short groups following the diagram's lanes: **at Find** (steps 2–5: mask, zoomed-in depth, mesh, flattening), **every frame** (steps 6–11: EdgeTAM, LK + PnP, project the mesh, flow atlas, draw), **in the background** (growth).
- Each group gets one small visual of an intermediate result on the running mug example: the mask, the depth crop, the mesh, the checker on the flattened canvas, the flow-vs-mesh trust map.
- Use the CS 180 vocabulary we already settled on in the diagram (inverse warp, barycentric coordinates, RANSAC, mipmaps), each explained in a clause on first use.

### 7. Results, and how we measured success (~300 words) — Q5

- **Demo gallery:** 4–6 objects × a couple of textures, short looping clips, each captioned with the prompt.
- **Ablations, side by side** (same recording, one change): the most convincing evidence that each piece matters. See the shot list below.
- **How we measured:** slip (does a spot on the object keep its spot on the pattern), coverage (how much of the object gets pattern), lost frames, frame rate and latency, all on one shared harness across five datasets plus webcam recordings. Why these metrics matter more than the proposal's original plan (a learned realism discriminator) for a live system.
- **Advance warning:** the replay harness (`bench_grow.py`) let us check a change on recordings in minutes, before trying it live.
- Two or three charts at most (see below).

### 8. Limits and next steps (~150 words) — Q7

Rigid objects only; plain or shiny objects give PnP few points; surface first seen edge-on gets poor depth; a rebuild after a long loss pauses for ~250 ms. **Minimal next experiment:** run the image-to-3D shape prior (Exp 10) in the background after Find, so the back of the object has pattern before it's seen. Longer term: deformable objects (the planned Exp 7), and a hosted live demo.

### 9. Data, compute, and time (~150 words, can be a sidebar) — Q4, Q8

- **Data:** synthetic renders (exact ground truth), YCB-Video (real objects with true poses), Kubric MOVi-E, TMT and POT-280 (hand-tracked corners), DAVIS 2017 (real clips, masks, TAP-Vid point tracks), our webcam recordings, procedural textures, AI-generated test photos for the still-image baseline. One line each on quality and what it lets us measure (for example, synthetic gives exact slip; DAVIS gives realism but no 3D ground truth).
- **Compute:** M3 Pro and M4 Pro MacBooks; one RTX 2080 Ti for Exp 11. Model weights: SAM 3, EdgeTAM, DepthPro2-S.
- **Time:** how the weeks since the proposal split across the three sub-problems (fill in real dates).

### 10. How we worked with coding agents (~150 words) — staff guidance

**TODO for the team.** The scaffold leaves a marked placeholder here. Staff explicitly ask about iterating with agents over "dozens, if not hundreds, of prompts", so a short, concrete paragraph helps. Useful material:
- The shared evaluation harness, written and extended through agents, which made 13 experiments affordable.
- The loop: question → agent-built experiment → numbers → decision (each experiment card ends in a decision).
- Places the agent was confidently wrong and you caught it with the harness or by watching the video.
- A sense of scale, from the repo and the report: 161 commits, and hundreds of scored runs per experiment (Exp 1: 168, Exp 2: 628, Exp 4: 319, Exp 6: 612). Session or prompt counts only if someone has them.

### 11. Team, credits, references

The project as a team effort, model credits, and the reference list (`RESEARCH_REPORT.md` has it).

## The experiment log page

One card per experiment, grouped by the three sub-problems from the report: **find and follow** (Exp 0, tracking, Exp 8), **keep it attached** (Exps 1–4, 6, 9), **cover new surface** (Exps 5, 10, 11, 12, fast grow). Each card carries a small tag for the axis it tested (speed, realism, or both), so the log ties back to the write-up. Card template:

> **Exp 3 · Build the shape once, track its pose with PnP**
> *Question:* …  *What we did:* …  *What we found:* … (one number)  *Decision:* kept / dropped.
> [one visual or chart]

Mark Exp 7 as planned but not run. Add a short "reproduce it" box pointing at `reproduce.py`.

## Media plan

Use **MP4 (H.264) with `autoplay muted loop playsinline`**, not GIF: the deck's GIFs are 3–13 MB each and an MP4 of the same clip is typically 5–10× smaller. Keep a poster JPG for each video. Target under ~2 MB per clip, 720p or less.

### Already available

| Asset | Where | Use |
|---|---|---|
| Demo GIFs: Milo can, shoe, brown-collared shirt, car, growth | inside the class deck (`ppt/media/image14–28.gif`) | Journey section and gallery. The Milo can and shoe clips came from the Exp 12 wrapper, so caption them as an earlier version. |
| Related-work figures | class deck | Section 3, credited to each paper |
| Still-image results (cat, shoe, monstera) | `outputs/*/` | Exp 0 card |
| `side_by_side.mp4`, `over_time.png` for car-shadow | `realtime_tracking/outputs/car-shadow_obj1/` | Tracking card |
| Crop benchmark tiers | `realtime_tracking/outputs/bench_crop/` | Tracking card |
| Pipeline diagram | `live_texture_wrap.excalidraw` | Section 6, exported to SVG |
| All experiment numbers | `RESEARCH_REPORT.md` | Charts and cards, no reruns needed |

### To record (webcam, with the page's Record button plus a screen recording)

The page's Record button saves frames and masks to `realtime_tracking/data/live_rec/<time>/`, and `bench_grow.py` can replay those recordings with one setting changed. So **one good recording per object gives both a demo clip and its ablations**, with no datasets needed.

1. **Teaser:** full screen recording of the page, mug, Find, turn, switch textures.
2. **Gallery:** mug, cap, shoe, bottle or can, a book, one plain object (an honest failure case). Turn each slowly through ~90°.
3. **Ablations** (from the same recordings, rendered with `bench_grow.py --save` and composited side by side with labels):

| Comparison | Recording | Flag | What it shows |
|---|---|---|---|
| Flow atlas on / off | cap | `--no-atlas` | thin brim shatters without it |
| Field of view: model's guess / fixed 60° | mug | `--fov` | turned pieces attach at the wrong angle |
| Depth on a zoomed crop / whole frame | small mug | `--no-crop` | tilted-board shape without the crop |
| Triplanar / conformal flattening | mug | `--mapping triplanar` | projected vs printed look |
| Exp 12 / fast grow | turning object | `--method exp12` | coverage drops without fast growth |

4. **Pipeline stage stills** for section 6: mask, depth crop, mesh (wireframe or normals), checker on the flattened canvas, trust map. These need a small script that dumps intermediates from one recorded frame.

### Charts (2–3, static SVG)

- Tracking: frame rate vs mask accuracy for the six EdgeTAM settings and SAM 3 every frame.
- Coverage over time: Exp 12 vs fast grow on the same clip.
- Optional: where the ~85 ms per frame goes (EdgeTAM, pose, flow, draw).

## Folder structure

```
website/
  PLAN.md                 this file
  README.md               how to preview, deploy, and add media
  scripts/                media tools, run locally, never deployed
    extract_deck_media.py pull GIFs out of the class deck
    to_mp4.sh             GIF/MOV → small MP4 + poster (ffmpeg)
    make_ablations.py     (to write) run bench_grow.py with each flag, stitch side by side
    make_charts.py        (to write) charts from the report's numbers
  raw/                    big source files, ignored by git
  site/                   ← Vercel's root directory: everything here is public
    vercel.json
    index.html            the write-up
    experiments.html      the experiment log
    css/site.css
    js/site.js            play videos when on screen, pause when not
    media/
      hero/               teaser.mp4, teaser.jpg
      gallery/            one mp4 + poster per object (not "demos/": the root .gitignore ignores *demos/)
      related/            figures from related work, credited
      ablations/          side-by-side mp4s
      pipeline/           pipeline.svg, stage stills
      journey/            clips from the class deck
      experiments/        per-experiment visuals
      charts/             generated SVGs
```

**Stack:** plain static HTML and CSS, no build step, no dependencies.

## Deploying on Vercel from this repo

The site lives in this repo next to the code; Vercel only builds and serves `website/site/`.

- **One-time setup:** in Vercel, import the GitHub repo, set **Root Directory** to `website/site`, framework preset **Other**, and leave the build command and output directory empty. Every push to `main` then deploys, and every pull request gets its own preview URL.
- **Why a separate `site/` folder:** whatever is in the root directory is publicly served. Keeping the plan, the README and the media scripts one level up means they're never published, without relying on ignore files.
- **No redeploys for unrelated commits:** `site/vercel.json` sets an ignore command, `git diff --quiet HEAD^ HEAD -- .`, so a commit that only touches the Python code or the experiments doesn't trigger a new deploy.
- **Clean URLs:** `vercel.json` also sets `cleanUrls`, so the log is served at `/experiments` as well as `/experiments.html`.
- **Relative links only** (`media/demos/mug.mp4`, `experiments.html`), so the same files work on Vercel, in a local preview, and from a different domain later.
- **Media stays small:** MP4s under ~2 MB, committed directly; raw recordings stay in `realtime_tracking/data/` (already ignored by git). That keeps clones fast for Vercel and for the team, with no Git LFS needed.
- **Local preview:** `python3 -m http.server 8000 -d website/site`, then open `localhost:8000`. A local server rather than opening the file directly, so videos seek and load the same way they will on Vercel.

**Repo size:** videos add up. Keep the source recordings out of git (they're in `realtime_tracking/data/`, which is ignored) and commit only the compressed MP4s, or use Git LFS for `website/media/`.

## Decided

- The experiment log can go past the 4 pages, kept concise and in plain technical English.
- Plain HTML.
- Credit the project to the team as a whole.
- The related-work figures from the deck can be used, credited.
- The narrative is framed by two axes, speed and realism, with no proposal-to-live pivot story.

- The coding-agents paragraph stays a TODO placeholder for now.

## Still open

1. Which objects do we record, and who has a good, evenly lit space to record in?
