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

## Writing

- Each section of `index.html` starts with a yellow **TODO** box saying what goes there, its word budget, and which proposal question it answers. Replace the box with the prose; once none are left, the draft is done.
- Grey dashed boxes are media slots. Each names the file it expects (for example `media/gallery/mug.mp4`). Replace the box with a `<video>` or `<img>` like the ones already on the page.
- Keep the write-up (`index.html`) to about 2,000–2,400 words of prose. The experiment log can run longer, but each card stays a few sentences.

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
