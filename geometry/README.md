# wrap3d

3D texture-wrapping research layer.

## Setup

From the repo root. `geometry/requirements.txt` pins numpy 2.x, which overrides
the root `numpy==1.26.4` pin (opencv-python 5.1 needs numpy>=2), so the install
needs an override file:

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
echo "numpy==2.5.5" > /tmp/numpy-override.txt
uv pip install --override /tmp/numpy-override.txt \
    -r requirements.txt -r geometry/requirements.txt -e geometry
cd geometry && python -m pytest tests/test_env.py -v
```

On macOS, Open3D needs `brew install libusb` first.

Slow tests are skipped unless `--runslow` is passed.

Renderer timing (Open3D raycast, 640×480, ~50k tris, Apple M4 Pro): median 21.5 ms

## Data

| dataset | URL | size | licence | date |
|---------|-----|------|---------|------|

## Running

Filled in by later tasks.
