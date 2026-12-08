"""Evaluate a saved checkpoint without changing or retraining it."""
from pathlib import Path
import json

import torch
from torch.utils.data import DataLoader

from corrector.data import DavisPairs, split_videos
from corrector.model import TinyCorrector
from corrector.train import _dev_subset, recursive_eval, single_step_eval


def evaluate_checkpoint(root: Path, checkpoint_path: Path, out: Path, device_name: str = "cuda",
                        workers: int = 2, dev_pairs_per_video: int = 20, commit=None):
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    train_videos, dev_videos = split_videos(root)
    if config["train_videos"] != train_videos or config["dev_videos"] != dev_videos:
        raise ValueError("Checkpoint's train/dev split does not match this dataset")
    size = config["size"]
    model = TinyCorrector(residual=config["residual"], width=config.get("width", 16)).to(device_name)
    model.load_state_dict(checkpoint["model"])
    dev = DavisPairs(root, dev_videos, size, role="dev")
    loader = DataLoader(_dev_subset(dev, dev_pairs_per_video), batch_size=8, shuffle=False, num_workers=workers)
    print(f"Evaluating saved checkpoint at training step {checkpoint['step']}", flush=True)
    print("Evaluating single-step development samples", flush=True)
    single = single_step_eval(model, loader, torch.device(device_name))
    print("Evaluating recursive development videos", flush=True)
    recursive = recursive_eval(model, root, dev_videos, size, torch.device(device_name))
    result = {"checkpoint": str(checkpoint_path), "checkpoint_step": checkpoint["step"],
              "training_config": config, "single_step_dev": single, "recursive_dev": recursive,
              "caveat": "Offline GT-initialized development evaluation at model resolution; not a speed benchmark"}
    out.mkdir(parents=True, exist_ok=False)
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    if commit:
        commit()
    print(f"Single step: DIS {single['prior_mean_iou']:.3f} | corrected {single['corrected_mean_iou']:.3f}", flush=True)
    print(f"Recursive: hard DIS {recursive['mean_raw_dis_iou']:.3f} | soft DIS {recursive['mean_soft_dis_iou']:.3f} | corrected {recursive['mean_corrected_iou']:.3f}", flush=True)
    for v in recursive["videos"]:
        print(f"  {v['video']}: hard DIS {v['raw_dis_iou']:.3f} | soft DIS {v['soft_dis_iou']:.3f} | corrected {v['corrected_iou']:.3f}", flush=True)
    return result
