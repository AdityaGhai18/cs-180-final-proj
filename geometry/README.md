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
`f` (checked from the installed source), so depth is cached per clip and frame. The
runner passes the raw model depth in `InitData.depth`; a method that unprojects it
with a different `K` rescales by `f_run / f_model` itself
(`depth.rescale_depth_to_focal` / `depth.match_depth_to_K`).

Model loads use the local Hugging Face cache only (`local_files_only=True`); a
missing checkpoint raises. After the user approves a download, fetch it once with
`DepthModel.load(name, allow_download=True)` or `WRAP3D_ALLOW_DOWNLOAD=1`, e.g.
`WRAP3D_ALLOW_DOWNLOAD=1 python -m pytest tests/test_depth_intrinsics.py --runslow`.

## Data

| dataset | URL | size | licence | date |
|---------|-----|------|---------|------|
| DAVIS 2017 val 480p, 5 clips (`car-roundabout`, `car-shadow`, `bmx-trees`, `dance-twirl`, `lab-coat`): JPEG frames + palette annotations, fetched by `python realtime_tracking/download_ref_davis.py <clips>` with HTTP range requests into `realtime_tracking/data/ref_davis17/` | https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip | 42 MB on disk, 332 frames + 332 masks (ranges from the 830 MB zip) | DAVIS terms at davischallenge.org (not checked here) | 2026-11-29 |
| Ref-DAVIS17 text expressions (fetched by the same helper) | https://www.mpi-inf.mpg.de/fileadmin/inf/d2/khoreva/davis_text_annotations.zip | 92 KB on disk | see the Ref-DAVIS17 authors' page (not checked here) | 2026-11-29 |
| TAP-Vid-DAVIS (`python scripts/download_tapvid.py` into `data/tapvid/`; URL from the google-deepmind/tapnet TAP-Vid README) | https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip | 1,668,710,491 B zip (sha256 `60eb6239…2031b6`); 2.48 GB `tapvid_davis.pkl` | annotations CC BY 4.0; videos owned by their creators (archive README) | 2026-11-29 |
| Depth Pro (`apple/DepthPro-hf`, rev de816c8c), model | https://huggingface.co/apple/DepthPro-hf | 1.90 GB | apple-amlr (Apple ML Research, research use) | 2026-11-29 |
| Depth Anything V2 Small (`depth-anything/Depth-Anything-V2-Small-hf`, rev 5426e4f0), model | https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf | 99 MB | apache-2.0 | 2026-11-29 |
| DA-V2 Metric Indoor Small (`depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`, rev 8078d68a), model | https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf | 99 MB | not stated on the HF card (check upstream before redistribution) | 2026-11-29 |
| DA-V2 Metric Outdoor Small (`depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf`, rev fd2c2202), model | https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf | 99 MB | not stated on the HF card (check upstream before redistribution) | 2026-11-29 |

Models live in the Hugging Face cache (`~/.cache/huggingface/hub`), not under `data/`.

## Running

Filled in by later tasks.
