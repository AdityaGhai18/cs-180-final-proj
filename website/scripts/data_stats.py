"""Recount the geometry benchmark and live model sizes for the website, offline.

Run from the project environment. Pass --models to load the cached weights on CPU.
"""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "geometry"), str(ROOT / "realtime_tracking")]


def benchmark_counts():
    from wrap3d.groundtruth.schema import ANNOTATIONS_DIR
    from wrap3d.runner.matrix import EVAL_MATRIX
    from wrap3d.synthetic.catalog import CATALOG

    # Exp 7 was planned but never run. Replaying with another label or mask
    # source does not add a target, and multiple targets can share video.
    targets = {s.clip_id: s for exp, specs in EVAL_MATRIX.items() if exp != "exp7"
               for s in specs if not s.skip_reason}
    clips = defaultdict(dict)
    tracks = 0
    for target, spec in targets.items():
        args = spec.args
        if spec.loader == "synthetic":
            key, n = target, CATALOG[args["name"]].n_frames
        elif spec.loader == "kubric":
            key, n = target, 24  # MOVi-E validation, two seconds at 12 fps
        elif spec.loader == "ycbv":
            start, end = args["frame_range"]
            key, n = (args["scene"], start, end), end - start
        else:
            path = ANNOTATIONS_DIR / target.replace("/", "__") / (spec.landmark_source + ".json")
            labels = json.loads(path.read_text())
            key, n = target.split("#")[0], labels["clip_identity"]["frame_count"]
            if spec.loader == "davis":
                tracks += len(labels["landmarks"])
        clips[spec.loader][key] = n

    for dataset, videos in clips.items():
        print(dataset, len(videos), "clips,", sum(videos.values()), "frames")
    print("Total:", sum(map(len, clips.values())), "clips,",
          sum(sum(v.values()) for v in clips.values()), "frames")
    print("Targets:", len(targets), dict(Counter("tuning" if s.dev else "scoring"
                                                 for s in targets.values())))
    print("TAP-Vid tracks:", tracks)


def model_counts():
    import torch
    from transformers import Sam3Model
    from sam3_utils import SAM_MODEL
    from tracking.methods import EdgeTamTracker
    from wrap3d.depth import DepthModel

    def count(model):
        return sum(p.numel() for p in model.parameters())

    sam = count(Sam3Model.from_pretrained(SAM_MODEL, local_files_only=True))
    edge = count(EdgeTamTracker(torch.device("cpu"), size=512).model)
    depth = DepthModel.load("depthpro2_s", device="cpu", allow_download=False).model
    focal = count(depth.fov)
    print("SAM 3:", sam, "EdgeTAM:", edge, "DepthPro2-S:", count(depth) - focal,
          "Focal length estimator:", focal)
    print("Total parameters:", sam + edge + count(depth))


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"  # Before any project imports load huggingface_hub.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", action="store_true")
    args = parser.parse_args()
    benchmark_counts()
    if args.models:
        model_counts()
