# CS 180: Real-time, text-prompted texture wrapping

Name an object, point a laptop camera at it, and a texture appears on it that moves, turns and extends
onto new sides with the object, live on an Apple-silicon Mac.

- **[realtime_tracking/live/README.md](realtime_tracking/live/README.md)**: the live demo, how to run
  it, and how its pipeline works stage by stage.
- **[RESEARCH_REPORT.md](RESEARCH_REPORT.md)**: every experiment we ran (what it tried, what it found,
  what we decided), the live demo's design investigations, and related work.
- **`python reproduce.py`**: lists every experiment; `python reproduce.py <name> --run` reruns one.

## Repository map

| Path | What's there |
|---|---|
| `realtime_tracking/live/` | The live demo: server, page, 3D wrap (fast grow), optical-flow texture coordinates |
| `realtime_tracking/tracking/` | Text-prompted tracking experiment (SAM 3 + EdgeTAM, modes A-D, crop benchmark), and the SAM 3 and EdgeTAM wrappers the demo uses |
| `geometry/` | Wrapping experiments 1-12: the `wrap3d` package (methods, metrics, runners), scripts, tests, clip notes |
| `src/`, `explorer/`, `outputs/`, `data/` | Exp 0: the still-image baseline, its results, and a small page for browsing them |
| `reproduce.py` | One command per experiment |
| `PROVENANCE.md` | Sources and licences of the committed images and textures |

Datasets, cached masks, model weights and run outputs are downloaded or generated locally and are not
committed (`geometry/data`, `geometry/runs`, `realtime_tracking/data`).

## Setup

Everything runs on an Apple-silicon Mac with Python 3.12. The live demo has its own environment; see
[its README](realtime_tracking/live/README.md). For the experiments, one environment at the repo root
(`geometry/requirements.txt` needs numpy 2, which conflicts with the root file's pin, hence the override):

```bash
uv venv --python 3.12 .venv
echo "numpy==2.5.5" > /tmp/numpy-override.txt
uv pip install --python .venv/bin/python --override /tmp/numpy-override.txt \
    -r requirements.txt -r realtime_tracking/requirements.txt -r geometry/requirements.txt -e geometry
brew install libusb  # Open3D needs it on macOS
```

SAM 3's weights are gated on Hugging Face: request access at https://huggingface.co/facebook/sam3, then
run `.venv/bin/hf auth login` once. Dataset downloads and the separate environments for Kubric, CUT3R,
VGGT and SAM 3D are described in [geometry/README.md](geometry/README.md); `python reproduce.py setup`
lists the download and caching steps in order.

## Running things

```bash
# the live demo, after the setup in its README; then open http://localhost:8766
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 .venv-demo/bin/python realtime_tracking/live/server.py

# any experiment
.venv/bin/python reproduce.py             # list them
.venv/bin/python reproduce.py exp3        # print Exp 3's steps
.venv/bin/python reproduce.py exp3 --run  # run them

# tests
.venv/bin/python -m pytest -q realtime_tracking/live
cd geometry && KMP_DUPLICATE_LIB_OK=TRUE KMP_INIT_AT_FORK=FALSE OMP_NUM_THREADS=1 ../.venv/bin/python -m pytest -q
```

Exp 0, the still-image baseline, on one image:

```bash
.venv/bin/python src/image_pipeline.py --image data/images/02_tabby_cat.png \
  --texture data/textures/procedural_orange_peel.png --prompt "orange tabby cat" --output outputs/tabby_cat
```

Each output folder holds the mask, the relative depth, the textured image, a summary figure and
`run.json`.
