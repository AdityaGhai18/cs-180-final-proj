# DIS mask corrector: first Modal experiment

This is a small research prototype, not a trained tracker. SAM 3 and EdgeTAM are not used during
training. The 118,417-parameter model sees a current RGB frame plus a DIS-warped previous mask.
The first run trains only on one-step warps from the true previous mask. The development report
also evaluates fully recursive propagation to expose the teacher-forcing gap.

## Data and split

- Input: the already-extracted DAVIS 2017 TrainVal directory, for example
  `/Users/adityaghai/Downloads/DAVIS`.
- Fit: 55 official DAVIS train videos; dev: five separate train videos, including
  `breakdance-flare`. Official DAVIS validation videos are not uploaded by the helper.
- Dev is used for model development, not a pristine final test set. We previously inspected
  `breakdance-flare`, so it is not an untouched test even though it is excluded from fitting.
- Samples are independent video/object pairs; index 255 is ignored as void.
- DIS FAST is computed on demand at **256×256 letterboxed resolution**, not at the full resolution
  used by the original oracle. Masks are nearest-neighbor resized; their warps are bilinear.
  No 13+ GB full-resolution flow cache is created. Single-step and recursive IoU are measured at
  the letterboxed model resolution, so they are not directly comparable to earlier full-size runs.
- Recursive evaluation is GT-initialized, processes all frames, and selects the lowest-numbered
  object visible in frame 0 in each dev video. It does not test SAM 3 initialization or real-time
  performance. Later evaluations must include all objects, original resolution, and latency.

## One-time setup

From the repo root:

```bash
cd /Users/adityaghai/Desktop/cs-180-final-proj
source .venv/bin/activate
python -m pip install 'modal==1.6.4'
modal setup
modal token info
```

`modal setup` opens a browser for sign-in. Account configuration and billing are handled by Modal.

Create fresh named volumes (if they already exist, inspect them; do not delete or overwrite):

```bash
modal volume create davis-corrector-data
modal volume create davis-corrector-runs
```

Upload only the 60 official training video folders and the two split-list files:

```bash
python realtime_tracking/corrector/upload_data.py --root /Users/adityaghai/Downloads/DAVIS
modal volume ls davis-corrector-data /DAVIS/ImageSets/2017
```

The upload refuses to overwrite existing files. It does not modify or delete the local source.
It uploads the five held-out train videos for development evaluation; the loader prevents them
from being used in fitting. Validation frame and mask folders are not uploaded.

## Bounded first run

```bash
modal run realtime_tracking/corrector/modal_train.py --steps 100 --batch-size 8
```

The function requests one T4, `cpu=4`, 8 GiB RAM, a four-hour timeout, and saves checkpoint(s)
in a fresh `run-...` directory in `davis-corrector-runs`. Its two workers compute DIS on demand;
this can leave the GPU waiting for CPU data preparation. The first run is a **smoke test**, not a
claim of convergence or sufficient training. Log output names the run. To detach, add `--detach`
to `modal run` according to Modal's CLI help; inspect the run and billing on your Modal dashboard.

Retrieve files without overwriting existing local results:

```bash
modal volume ls davis-corrector-runs /
modal volume get davis-corrector-runs /run-REPLACE_ME realtime_tracking/outputs/corrector-run-REPLACE_ME
```

The output contains `config.json`, `latest.pt` (model and optimizer state), and `metrics.json`.
Single-step dev compares the corrected mask to its oracle-warped input. Recursive dev compares
the corrected tracker with uncorrected recursive DIS on the same held-out videos. `latest.pt`
is saved every 50 steps; automated resume, live throughput, official DAVIS metrics, and full-frame
rendering are not implemented yet. These metrics must not be reported as SAM-initialized or
real-time results.

If a training job timed out before writing metrics, evaluate its saved checkpoint without retraining:

```bash
modal run realtime_tracking/corrector/modal_train.py --evaluate-run-id run-REPLACE_ME
```

The evaluation prints the saved checkpoint step and single-step and recursive IoU, and writes a
new `eval-.../metrics.json` in the runs volume. Run this after the training job stops to avoid
competing for GPU resources. The recursive report includes hard DIS and a soft DIS baseline
using the same bilinear propagation as the corrector path.

## Detached overnight queue

`modal run --detach realtime_tracking/corrector/modal_train.py --overnight-queue` starts
one cloud function; the queue does not depend on a local supervisor. It re-evaluates
stage 2, then independently fine-tunes its checkpoint for 20,000 accumulated-error
steps, 20,000 mixed 3-frame recurrent steps, and 15,000 mixed 5-frame recurrent steps.
The mixed objective equally weights accumulated and recurrent losses. All runs use a
fresh Adam optimizer at learning rate 0.0003, save `latest.pt` every 50 steps, and save
numbered checkpoints and development metrics every 5,000 steps.

The printed `overnight-...` directory in `davis-corrector-runs` has a manifest, queue
log, individual training logs and experiment directories. Failed jobs are recorded and
the next independent experiment is attempted. A hard timeout (eight hours) or
infrastructure failure can interrupt the queue. Results are development-only at 256
resolution, ground-truth initialized, with no real-time latency measurement.

## Three-stage curriculum

Each command creates a new run directory and prints its ID. Substitute the actual previous run ID:

```bash
# Stage 1: correct DIS warps from the annotated previous mask.
modal run realtime_tracking/corrector/modal_train.py --stage single --steps 1000 --batch-size 8

# Stage 2: half one-step inputs, half DIS-only accumulated errors (up to 20 frames).
modal run realtime_tracking/corrector/modal_train.py --stage accumulated --initial-run run-REPLACE_WITH_STAGE1 --steps 1000 --batch-size 8

# Stage 3: train on 3-frame autoregressive rollouts with backpropagation through warping.
modal run realtime_tracking/corrector/modal_train.py --stage recursive --initial-run run-REPLACE_WITH_STAGE2 --sequence-length 3 --steps 1000 --batch-size 4
```

These step counts are initial experiments, not evidence of convergence. Later stages load the
preceding model weights but start a fresh optimizer; this is fine-tuning, not exact optimizer resume.
Stage 2 mixes clean inputs with recursive DIS errors, not errors from the model itself. Stage 3 feeds
its own soft predictions back and computes loss at every frame. Both stages compute flow on demand.
Ground-truth void labels are only used for loss/metrics, never fed into recursive state. Each stage
still uses ground-truth frame-0 initialization for development evaluation. The first-frame SAM 3
pipeline, full-resolution evaluation and actual Mac latency tests are separate future work.

The local MPS backward kernel for the differentiable warp is missing in the tested PyTorch version;
local recursive training requires `PYTORCH_ENABLE_MPS_FALLBACK=1` and can be slower. CUDA execution
on Modal has not been verified yet. The real-data local five-step smoke checks completed; they are
only functional checks and do not establish accuracy or real-time performance.

## Local tests

```bash
cd realtime_tracking
../.venv/bin/python -m unittest corrector.test_splits corrector.test_training
```

The tests use generated data and do not need Modal or a GPU.
