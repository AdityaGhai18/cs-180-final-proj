# Local 3D camera demo

On an Apple-silicon Mac, from the repository root:

```bash
uv venv --python 3.12 .venv-demo
uv pip install --python .venv-demo/bin/python -r realtime_tracking/live/requirements-demo.txt
brew install libusb  # required by Open3D on macOS
```

The models are downloaded separately and are not committed. Request access to `facebook/sam3` on Hugging Face before logging in:

```bash
.venv-demo/bin/hf auth login
.venv-demo/bin/hf download facebook/sam3
.venv-demo/bin/hf download yonigozlan/EdgeTAM-hf
.venv-demo/bin/hf download apple/DepthPro-hf
.venv-demo/bin/hf download apple/coreml-depth-anything-v2-small \
  --local-dir realtime_tracking/data \
  --include 'DepthAnythingV2SmallF16.mlpackage/*'
```

Depth Pro is only required for its optional first-frame mode. The Core ML model is Apple's Apache-2.0 [Depth Anything V2 Small](https://huggingface.co/apple/coreml-depth-anything-v2-small). The server loads models from local storage only. To place the Core ML package elsewhere, set `DEPTH_COREML_MODEL` to its path.

```bash
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 .venv-demo/bin/python realtime_tracking/live/server.py
```

Open http://localhost:8766, start the camera, choose a first-frame depth mode and press Find. SAM 3 segments once; EdgeTAM tracks a 512px crop. Experiment 12 runs 3D PnP and triplanar texturing, with Core ML depth updates at least five processed frames apart. The Depth Anything option uses spread 0.15; the Depth Pro option calibrates subsequent Core ML depth to the first frame. There is no 2D wrapping fallback. First-frame depth choice takes effect on the next Find. Record saves the displayed textured video to the Desktop.

The optional Depth Pro initial pass takes longer: keep the object still until 3D is ready. The camera and backend run locally. A clean installation and camera access should be tested on each machine.
