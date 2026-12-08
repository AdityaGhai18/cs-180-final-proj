"""Train a tiny DIS mask corrector; first milestone is single-step supervision."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from corrector.data import DavisPairs, letterbox, split_videos
from corrector.model import TinyCorrector, segmentation_loss
from corrector.sequences import SequenceSamples, torch_backward_warp


def mask_iou(pred: np.ndarray, target: np.ndarray, valid: np.ndarray) -> float:
    pred, target = pred & valid, target & valid
    union = np.logical_or(pred, target).sum()
    return 1.0 if union == 0 else float(np.logical_and(pred, target).sum() / union)


def _dev_subset(dataset: DavisPairs, samples_per_video: int) -> Subset:
    # Spread pair samples across each held-out video rather than taking only the first video.
    selected = []
    for video in sorted({p[0] for p in dataset.pairs}):
        indices = [i for i, p in enumerate(dataset.pairs) if p[0] == video]
        positions = np.linspace(0, len(indices) - 1, min(samples_per_video, len(indices)), dtype=int)
        selected.extend(indices[i] for i in positions)
    return Subset(dataset, selected)


@torch.inference_mode()
def single_step_eval(model, loader, device):
    model.eval()
    prior_scores, corrected_scores = [], []
    for batch in loader:
        rgb, prior = batch["rgb"].to(device), batch["prior"].to(device)
        predicted = (model(rgb, prior).sigmoid() >= 0.5).cpu().numpy()
        prior, target, valid = batch["prior"].numpy() >= 0.5, batch["target"].numpy() >= 0.5, batch["valid"].numpy() > 0
        for p, q, t, v in zip(prior, predicted, target, valid):
            prior_scores.append(mask_iou(p, t, v))
            corrected_scores.append(mask_iou(q, t, v))
    return {"samples": len(prior_scores), "prior_mean_iou": float(np.mean(prior_scores)),
            "corrected_mean_iou": float(np.mean(corrected_scores)),
            "improved_fraction": float(np.mean(np.array(corrected_scores) > np.array(prior_scores)))}


@torch.inference_mode()
def recursive_eval(model, root: Path, videos: list[str], size: int, device):
    """Fully recursive predictions, one initially visible object per video, at model resolution."""
    model.eval()
    reports = []
    for video in videos:
        frames = sorted((root / "JPEGImages/480p" / video).glob("*.jpg"))
        masks = sorted((root / "Annotations/480p" / video).glob("*.png"))
        if len(frames) < 2 or [p.stem for p in frames] != [p.stem for p in masks]:
            raise ValueError(f"Missing or mismatched frames for {video}")
        labels = np.asarray(Image.open(masks[0]))
        ids = [int(x) for x in np.unique(labels) if 0 < int(x) < 255]
        if not ids:
            raise ValueError(f"No object on frame 0 in {video}")
        obj = ids[0]
        previous, _ = letterbox(np.asarray(Image.open(frames[0]).convert("RGB")), size)
        init, _ = letterbox((labels == obj).astype(np.uint8), size, is_mask=True)
        soft, soft_dis, raw = init.astype(np.float32), init.astype(np.float32), init.astype(bool)
        prev_gray = cv2.cvtColor(previous, cv2.COLOR_RGB2GRAY)
        flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        x, y = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32))
        results = []
        for idx in range(1, len(frames)):
            current, box = letterbox(np.asarray(Image.open(frames[idx]).convert("RGB")), size)
            label = np.asarray(Image.open(masks[idx]))
            gt, _ = letterbox((label == obj).astype(np.uint8), size, is_mask=True)
            void, _ = letterbox((label == 255).astype(np.uint8), size, is_mask=True)
            padding_valid = np.zeros((size, size), dtype=bool)
            top, left, h, w = box
            padding_valid[top:top+h, left:left+w] = True
            # Ground-truth void labels are only used for scoring, never as model input/state.
            valid = padding_valid & (void == 0)
            gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
            backwards = flow.calc(gray, prev_gray, None)
            maps = (x + backwards[..., 0], y + backwards[..., 1])
            prior = cv2.remap(soft, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            soft_dis = cv2.remap(soft_dis, *maps, cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0) * padding_valid
            raw = cv2.remap(raw.astype(np.uint8), *maps, cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
            rgb = torch.from_numpy(current.copy()).permute(2, 0, 1)[None].to(device).float() / 255
            pred = model(rgb, torch.from_numpy(prior[None, None]).to(device)).sigmoid()[0, 0]
            soft = pred.cpu().numpy().astype(np.float32) * padding_valid
            results.append({"frame": idx, "corrected_iou": mask_iou(soft >= 0.5, gt.astype(bool), valid),
                            "soft_dis_iou": mask_iou(soft_dis >= 0.5, gt.astype(bool), valid),
                            "raw_dis_iou": mask_iou(raw, gt.astype(bool), valid)})
            prev_gray = gray
        reports.append({"video": video, "object": obj, "frames": len(results),
                        "corrected_iou": float(np.mean([r["corrected_iou"] for r in results])),
                        "soft_dis_iou": float(np.mean([r["soft_dis_iou"] for r in results])),
                        "raw_dis_iou": float(np.mean([r["raw_dis_iou"] for r in results])), "per_frame": results})
    return {"note": "GT frame-0 initialization; one first-frame object per video; letterboxed model resolution; offline, no SAM or speed metric",
            "videos": reports, "mean_corrected_iou": float(np.mean([r["corrected_iou"] for r in reports])),
            "mean_soft_dis_iou": float(np.mean([r["soft_dis_iou"] for r in reports])),
            "mean_raw_dis_iou": float(np.mean([r["raw_dis_iou"] for r in reports]))}


def train(root: Path, out: Path, steps: int = 100, batch_size: int = 8, size: int = 256,
          lr: float = 0.001, seed: int = 42, workers: int = 2, dev_pairs_per_video: int = 20,
          residual: bool = True, device_name: str = "cuda", commit=None, stage: str = "single",
          initial_checkpoint: Path | None = None, sequence_length: int = 3, detach_state: bool = False,
          eval_interval: int = 0, mixed_weight: float = 0.0, width: int = 16):
    if steps < 1 or batch_size < 1 or size < 32 or size % 8 or dev_pairs_per_video < 1:
        raise ValueError("steps, batch size and dev sample count must be positive; size must be a multiple of 8 >= 32")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to silently train on CPU")
    if stage not in ("single", "accumulated", "recursive") or sequence_length < 1:
        raise ValueError("Invalid stage or sequence length")
    if eval_interval < 0 or not 0 <= mixed_weight <= 1 or (mixed_weight and stage != "recursive"):
        raise ValueError("Invalid evaluation interval or mixed training weight")
    if width < 1:
        raise ValueError("width must be positive")
    if stage != "single" and initial_checkpoint is None:
        raise ValueError("Later stages require an initial checkpoint")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cv2.setNumThreads(1)
    train_videos, dev_videos = split_videos(root)
    train_data = (DavisPairs(root, train_videos, size, role="train") if stage == "single" else
                  SequenceSamples(root, train_videos, size, mode=stage, length=sequence_length))
    dev_data = DavisPairs(root, dev_videos, size, role="dev")
    dev = _dev_subset(dev_data, dev_pairs_per_video)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=workers,
                              generator=torch.Generator().manual_seed(seed))
    mix_loader = (DataLoader(SequenceSamples(root, train_videos, size, mode="accumulated"),
                             batch_size=batch_size, shuffle=True, num_workers=workers,
                             generator=torch.Generator().manual_seed(seed + 1)) if mixed_weight else None)
    mix_it = iter(mix_loader) if mix_loader else None
    dev_loader = DataLoader(dev, batch_size=batch_size, shuffle=False, num_workers=workers)
    out.mkdir(parents=True, exist_ok=False)
    config = {"steps": steps, "batch_size": batch_size, "size": size, "lr": lr, "seed": seed,
              "workers": workers, "dev_pairs_per_video": dev_pairs_per_video, "residual": residual,
              "device": device_name, "train_videos": train_videos, "dev_videos": dev_videos,
              "train_pairs": len(train_data), "dev_pairs": len(dev), "stage": stage,
              "sequence_length": sequence_length, "detach_state": detach_state,
              "eval_interval": eval_interval, "mixed_weight": mixed_weight,
              "width": width,
              "initial_checkpoint": str(initial_checkpoint) if initial_checkpoint else None,
              "flow": "DIS FAST on 256-style letterboxed RGB, on demand; not full-resolution oracle flow"}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    device = torch.device(device_name)
    model = TinyCorrector(residual=residual, width=width).to(device)
    if initial_checkpoint is not None:
        checkpoint = torch.load(initial_checkpoint, map_location="cpu", weights_only=True)
        previous = checkpoint["config"]
        if previous["size"] != size or previous["residual"] != residual or previous.get("width", 16) != width:
            raise ValueError("Checkpoint model configuration does not match this run")
        if previous["train_videos"] != train_videos or previous["dev_videos"] != dev_videos:
            raise ValueError("Checkpoint split differs from current train/dev split")
        model.load_state_dict(checkpoint["model"])
        print(f"Loaded model weights from {initial_checkpoint}; optimizer starts fresh", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    print(f"Train pairs: {len(train_data)}, dev pairs: {len(dev)}; parameters: {sum(p.numel() for p in model.parameters())}", flush=True)
    start = time.monotonic()
    it = iter(train_loader)
    for step in range(1, steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_loader)
            batch = next(it)
        model.train()
        opt.zero_grad(set_to_none=True)
        if stage == "recursive":
            rgb, flow, target, valid, padding, state = (batch[k].to(device) for k in
                                                       ("rgb", "flow", "target", "valid", "padding", "initial"))
            losses = []
            for t in range(rgb.shape[1]):
                prior = torch_backward_warp(state, flow[:, t]) * padding[:, t]
                logits = model(rgb[:, t], prior)
                losses.append(segmentation_loss(logits, target[:, t], valid[:, t]))
                state = logits.sigmoid() * padding[:, t]
                if detach_state:
                    state = state.detach()
            loss = torch.stack(losses).mean()
            if mix_loader is not None:
                try:
                    mix = next(mix_it)
                except StopIteration:
                    mix_it = iter(mix_loader)
                    mix = next(mix_it)
                mrgb, mprior, mtgt, mvalid = (mix[k].to(device) for k in ("rgb", "prior", "target", "valid"))
                mix_loss = segmentation_loss(model(mrgb, mprior), mtgt, mvalid)
                loss = (1 - mixed_weight) * loss + mixed_weight * mix_loss
        else:
            rgb, prior, target, valid = (batch[k].to(device) for k in ("rgb", "prior", "target", "valid"))
            loss = segmentation_loss(model(rgb, prior), target, valid)
        loss.backward()
        opt.step()
        if step == 1 or step % 10 == 0 or step == steps:
            print(f"step {step}/{steps} loss {loss.item():.4f} elapsed {time.monotonic()-start:.1f}s", flush=True)
        if step % 50 == 0 or step == steps:
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step, "config": config}, out / "latest.pt")
            if commit:
                commit()
        if eval_interval and step % eval_interval == 0:
            print(f"Evaluating and preserving checkpoint at step {step}", flush=True)
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step, "config": config}, out / f"step-{step:06d}.pt")
            single_now = single_step_eval(model, dev_loader, device)
            recursive_now = recursive_eval(model, root, dev_videos, size, device)
            (out / f"metrics-step-{step:06d}.json").write_text(json.dumps({"single_step_dev": single_now, "recursive_dev": recursive_now}, indent=2))
            if commit:
                commit()
            print(f"step {step} dev: prior {single_now['prior_mean_iou']:.3f}, single {single_now['corrected_mean_iou']:.3f}, soft DIS {recursive_now['mean_soft_dis_iou']:.3f}, corrected {recursive_now['mean_corrected_iou']:.3f}", flush=True)
    print("Evaluating single-step development samples", flush=True)
    single = single_step_eval(model, dev_loader, device)
    print("Evaluating recursive development videos", flush=True)
    recursive = recursive_eval(model, root, dev_videos, size, device)
    result = {"config": config, "single_step_dev": single, "recursive_dev": recursive,
              "elapsed_seconds": time.monotonic()-start}
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    if commit:
        commit()
    print(f"Finished. Single-step prior {single['prior_mean_iou']:.3f}, corrected {single['corrected_mean_iou']:.3f}; "
          f"recursive hard DIS {recursive['mean_raw_dis_iou']:.3f}, soft DIS {recursive['mean_soft_dis_iou']:.3f}, corrected {recursive['mean_corrected_iou']:.3f}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--stage", choices=["single", "accumulated", "recursive"], default="single")
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--sequence-length", type=int, default=3)
    parser.add_argument("--detach-state", action="store_true")
    args = parser.parse_args()
    train(args.data, args.out, steps=args.steps, batch_size=args.batch_size, workers=args.workers, device_name=args.device,
          stage=args.stage, initial_checkpoint=args.initial_checkpoint, sequence_length=args.sequence_length, detach_state=args.detach_state)


if __name__ == "__main__":
    main()
