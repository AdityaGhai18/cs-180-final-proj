"""Paired one-step DIS resolution ablation, scored at original annotation resolution."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from corrector.data import DEV_VIDEOS, letterbox
from corrector.train import mask_iou


def resized_mask(mask: np.ndarray, size: int | None) -> np.ndarray:
    if size is None:
        return mask.astype(np.float32)
    h, w = mask.shape
    small, (top, left, sh, sw) = letterbox(mask.astype(np.uint8), size, is_mask=True)
    return cv2.resize(small[top:top + sh, left:left + sw].astype(np.float32), (w, h),
                      interpolation=cv2.INTER_LINEAR)


def calculate_flow(previous: np.ndarray, current: np.ndarray, size: int | None, estimator):
    h, w = current.shape
    if size is None:
        prev, curr = previous, current
        box = None
    else:
        prev, _ = letterbox(previous, size)
        curr, box = letterbox(current, size)
    start = time.perf_counter()
    flow = estimator.calc(curr, prev, None)
    flow_ms = 1000 * (time.perf_counter() - start)
    if box is not None:
        top, left, sh, sw = box
        flow = cv2.resize(flow[top:top + sh, left:left + sw], (w, h), interpolation=cv2.INTER_LINEAR)
        flow[..., 0] *= w / sw
        flow[..., 1] *= h / sh
    return flow, flow_ms


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True, help='New directory; never overwrites existing output')
    p.add_argument('--videos', nargs='+', default=list(DEV_VIDEOS))
    p.add_argument('--sizes', nargs='+', type=int, default=[256, 384])
    p.add_argument('--max-frames', type=int, default=0, help='Optional limit for a quick functional check')
    args = p.parse_args()
    if any(s < 32 for s in args.sizes) or len(set(args.sizes)) != len(args.sizes) or args.max_frames < 0:
        p.error('Sizes must be distinct and >= 32; max-frames must be nonnegative')
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    resolutions = [*args.sizes, None]
    def label(s): return str(s) if s is not None else 'original'
    all_rows = []
    for video in args.videos:
        images = sorted((args.root / 'JPEGImages/480p' / video).glob('*.jpg'))
        masks = sorted((args.root / 'Annotations/480p' / video).glob('*.png'))
        if len(images) < 2 or [x.stem for x in images] != [x.stem for x in masks]:
            raise ValueError(f'{video}: missing or mismatched frames and annotations')
        first = np.asarray(Image.open(masks[0]))
        objects = [int(i) for i in np.unique(first) if 0 < i < 255]
        if not objects: raise ValueError(f'{video}: no annotated object on frame 0')
        obj = objects[0]
        estimators = {size: cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST) for size in resolutions}
        previous = cv2.cvtColor(np.asarray(Image.open(images[0]).convert('RGB')), cv2.COLOR_RGB2GRAY)
        previous_label = first
        limit = min(len(images), args.max_frames + 1) if args.max_frames else len(images)
        for index in range(1, limit):
            rgb = np.asarray(Image.open(images[index]).convert('RGB'))
            current = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            current_label = np.asarray(Image.open(masks[index]))
            h, w = current.shape
            if previous.shape != current.shape or current_label.shape != current.shape:
                raise ValueError(f'{video}: frame sizes do not match')
            x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            target, valid = current_label == obj, current_label != 255
            masks_by_size = {size: resized_mask(previous_label == obj, size) for size in resolutions}
            for flow_size in resolutions:
                flow, flow_ms = calculate_flow(previous, current, flow_size, estimators[flow_size])
                for mask_size in resolutions:
                    prediction = cv2.remap(masks_by_size[mask_size], x + flow[..., 0], y + flow[..., 1],
                                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) >= .5
                    all_rows.append({'video': video, 'object': obj, 'frame': index,
                                     'flow_resolution': label(flow_size), 'mask_resolution': label(mask_size),
                                     'iou': mask_iou(prediction, target, valid), 'flow_ms': flow_ms})
            previous, previous_label = current, current_label
        print(f'{video}: evaluated {limit-1} frame pairs, object {obj}', flush=True)
    with (args.out / 'per_frame.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys()); writer.writeheader(); writer.writerows(all_rows)
    summary = []
    for flow_size in resolutions:
        for mask_size in resolutions:
            chosen = [r for r in all_rows if r['flow_resolution'] == label(flow_size) and r['mask_resolution'] == label(mask_size)]
            by_video = {v: float(np.mean([r['iou'] for r in chosen if r['video'] == v])) for v in args.videos}
            timings = [r['flow_ms'] for r in chosen]
            summary.append({'flow_resolution': label(flow_size), 'mask_resolution': label(mask_size),
                            'mean_video_iou': float(np.mean(list(by_video.values()))), 'per_video_iou': by_video,
                            'median_flow_ms': float(np.median(timings)), 'p95_flow_ms': float(np.percentile(timings, 95))})
    (args.out / 'summary.json').write_text(json.dumps({'note': 'Offline one-step oracle: annotated previous mask; first frame object id; original-resolution scoring, no model, SAM, or recursive tracking. Flow timing excludes resize, warp, IO and all model costs.', 'videos': args.videos, 'results': summary}, indent=2))
    for result in summary:
        print(f"flow={result['flow_resolution']:>8} mask={result['mask_resolution']:>8} IoU={result['mean_video_iou']:.3f} median DIS={result['median_flow_ms']:.2f}ms", flush=True)
    print(f'Saved to {args.out}', flush=True)


if __name__ == '__main__': main()
