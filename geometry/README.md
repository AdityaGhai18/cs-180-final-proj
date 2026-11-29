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

Depth models (`tests/test_depth_intrinsics.py --runslow`, one 640×480 frame, warm
second call, Apple M4 Pro, torch 2.6.0, transformers 5.24.1). All ran on MPS in
fp16 with no CPU fallback; `ms` is preprocess + inference + post-process:

| model | device / dtype | ms | output | notes |
|-------|----------------|----|--------|-------|
| `depthpro` | mps / float16 | 3312 | `metric_Z` + `focal_px`, `fov_deg` | peak memory 8.7 GB (< 18 GB); FOV head loaded with `use_fov_model=True` |
| `dav2_rel_small` | mps / float16 | 58 | `relative_inverse` | never used as Z without a named conversion |
| `dav2_metric_indoor_small` | mps / float16 | 47 | `metric_Z` (max 20 m) | no focal output: not rescaled to K |
| `dav2_metric_outdoor_small` | mps / float16 | 50 | `metric_Z` (max 80 m) | no focal output: not rescaled to K |

Depth Pro's post-processing computes `Z = f / (width · inverse_depth)`, linear in
`f` (checked from the installed source), so depth is cached per clip and frame and
rescaled by `f_run / f_model` when a run's `K` differs (`depth.match_depth_to_K`).

## Data

| dataset | URL | size | licence | date |
|---------|-----|------|---------|------|
| Depth Pro (`apple/DepthPro-hf`, rev de816c8c), model | https://huggingface.co/apple/DepthPro-hf | 1.90 GB | apple-amlr (Apple ML Research, research use) | 2026-11-29 |
| Depth Anything V2 Small (`depth-anything/Depth-Anything-V2-Small-hf`, rev 5426e4f0), model | https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf | 99 MB | apache-2.0 | 2026-11-29 |
| DA-V2 Metric Indoor Small (`depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`, rev 8078d68a), model | https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf | 99 MB | not stated on the HF card (check upstream before redistribution) | 2026-11-29 |
| DA-V2 Metric Outdoor Small (`depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf`, rev fd2c2202), model | https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf | 99 MB | not stated on the HF card (check upstream before redistribution) | 2026-11-29 |

Models live in the Hugging Face cache (`~/.cache/huggingface/hub`), not under `data/`.

## Running

Filled in by later tasks.
