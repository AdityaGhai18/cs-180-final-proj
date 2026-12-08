"""Offline paired horizon, visualization, and synchronized latency diagnostics."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from corrector.data import DEV_VIDEOS, letterbox
from corrector.model import TinyCorrector
from corrector.train import mask_iou


def read_video(root, video, size):
    paths = sorted((root / "JPEGImages/480p" / video).glob("*.jpg"))
    masks = sorted((root / "Annotations/480p" / video).glob("*.png"))
    if len(paths) != len(masks) or [p.stem for p in paths] != [p.stem for p in masks]:
        raise ValueError(f"Frame/annotation mismatch: {video}")
    frames, labels, paddings = [], [], []
    for frame, mask in zip(paths, masks):
        rgb, (top, left, h, w) = letterbox(np.asarray(Image.open(frame).convert("RGB")), size)
        label, _ = letterbox(np.asarray(Image.open(mask)), size, is_mask=True)
        padding = np.zeros((size, size), dtype=np.float32)
        padding[top:top+h, left:left+w] = 1
        frames.append(rgb); labels.append(label); paddings.append(padding)
    return frames, labels, paddings


def load_models(checkpoints, device):
    result = {}
    for name, path in checkpoints.items():
        data = torch.load(path, map_location="cpu", weights_only=True)
        config = data["config"]
        model = TinyCorrector(config["residual"], width=config.get("width", 16)).to(device).eval()
        model.load_state_dict(data["model"])
        result[name] = model
    return result


def warp(mask, flow, x, y):
    return cv2.remap(mask, x + flow[..., 0], y + flow[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


@torch.inference_mode()
def predict(model, rgb, prior, device):
    x = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].to(device).float() / 255
    p = torch.from_numpy(prior[None, None].copy()).to(device)
    return model(x, p).sigmoid()[0, 0].cpu().numpy()


def panel(rgb, pred, target, title, score):
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    overlay = image.copy(); overlay[pred] = (30, 210, 240)
    image = cv2.addWeighted(image, 0.68, overlay, 0.32, 0)
    contours, _ = cv2.findContours(target.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, (40, 255, 40), 1)
    cv2.rectangle(image, (0, 0), (image.shape[1] - 1, 26), (0, 0, 0), -1)
    cv2.putText(image, f"{title} IoU {score:.2f}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .4, (255,255,255), 1, cv2.LINE_AA)
    return image


@torch.inference_mode()
def run_quality(root, models, out, device, size):
    horizons = (1, 5, 10, 20)
    rows, horizon_rows = [], []
    x, y = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32))
    for video in DEV_VIDEOS:
        frames, labels, pads = read_video(root, video, size)
        ids = [int(i) for i in np.unique(labels[0]) if 0 < i < 255]
        obj = ids[0]
        gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
        estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        flows = [None] + [estimator.calc(gray[i], gray[i-1], None) for i in range(1, len(frames))]
        candidates = sorted(set([0, len(frames)//4, len(frames)//2, 3*len(frames)//4]))
        starts = [i for i in candidates if i+1 < len(frames) and np.any(labels[i] == obj)]
        print(f"Quality: {video}, object {obj}, starts {starts}", flush=True)
        for start in starts:
            init = (labels[start] == obj).astype(np.float32)
            states = {name: init.copy() for name in ["Soft DIS", *models]}
            video_writer = None
            if start == 0:
                video_writer = cv2.VideoWriter(str(out / f"{video}_comparison.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (size*2,size*2))
                if not video_writer.isOpened(): raise RuntimeError("Could not open video writer")
            end = len(frames) if start == 0 else min(len(frames), start+max(horizons)+1)
            for i in range(start+1,end):
                target = labels[i] == obj
                valid = (pads[i] > 0) & (labels[i] != 255)
                boards = []
                for name in states:
                    prior = warp(states[name], flows[i], x, y)
                    states[name] = (prior if name == "Soft DIS" else predict(models[name], frames[i], prior, device)) * pads[i]
                    score = mask_iou(states[name] >= .5, target, valid)
                    item = {"video":video, "object":obj, "start_frame":start, "frame":i, "horizon":i-start, "method":name, "iou":score}
                    if start == 0: rows.append(item)
                    if i-start in horizons: horizon_rows.append(item)
                    if video_writer: boards.append(panel(frames[i], states[name] >= .5, target & valid, name, score))
                if video_writer:
                    video_writer.write(np.vstack((np.hstack(boards[:2]),np.hstack(boards[2:4]))))
            if video_writer: video_writer.release()
    for name, items in (("frame0_scores.csv", rows), ("horizon_scores.csv", horizon_rows)):
        with (out/name).open("w",newline="") as f:
            writer = csv.DictWriter(f, fieldnames=items[0].keys()); writer.writeheader(); writer.writerows(items)


def sync(device):
    if device.type == "mps": torch.mps.synchronize()
    if device.type == "cuda": torch.cuda.synchronize()


@torch.inference_mode()
def latency(root, models, out, device, size):
    frames, labels, pads = read_video(root, "car-turn", size)
    frames = frames[:min(41,len(frames))]
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    x, y = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32))
    init = (labels[0] == next(int(i) for i in np.unique(labels[0]) if 0 < i < 255)).astype(np.float32)
    report = {}
    # Warm each path, then time each separately; model input transfers and CPU output transfer included.
    for name, model in [("Soft DIS",None), *models.items()]:
        samples = []
        for rep in range(3):
            state = init.copy(); estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
            for i in range(1,len(frames)):
                sync(device); start=time.perf_counter()
                flow = estimator.calc(gray[i], gray[i-1], None); a=time.perf_counter()
                prior = warp(state, flow, x, y); b=time.perf_counter()
                state = (prior if model is None else predict(model, frames[i], prior, device)) * pads[i]
                sync(device); c=time.perf_counter()
                if rep: samples.append({"flow_ms":(a-start)*1000,"warp_ms":(b-a)*1000,"model_and_transfer_ms":(c-b)*1000,"total_ms":(c-start)*1000})
        report[name] = {key:{"median":float(np.median([s[key] for s in samples])),"mean":float(np.mean([s[key] for s in samples])),"p95":float(np.percentile([s[key] for s in samples],95))} for key in samples[0]}
        report[name]["samples"] = len(samples)
        print(f"Latency {name}: {report[name]['total_ms']}", flush=True)
    (out/"latency.json").write_text(json.dumps({"device":str(device),"note":"Preloaded 256 letterboxed car-turn frames; serial CPU DIS, warp and model including transfers and synchronization; excludes loading, grayscale conversion, SAM and rendering; not production end-to-end", "methods":report},indent=2))


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--previous',type=Path,required=True); p.add_argument('--small',type=Path,required=True); p.add_argument('--large',type=Path,required=True); p.add_argument('--device',default='mps'); p.add_argument('--size',type=int,default=256)
    args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1); device=torch.device(args.device)
    models=load_models({'Previous stage 2':args.previous,'Small stage 3':args.small,'Large stage 3':args.large},device)
    latency(args.root,models,args.out,device,args.size)
    run_quality(args.root,models,args.out,device,args.size)


if __name__ == '__main__': main()
