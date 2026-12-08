"""Compare one-step oracle, recursive hard-mask, and recursive soft-mask DIS propagation.

This is an offline ground-truth diagnostic, not a real-time or text-prompted benchmark.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracking.data import load_sequence  # noqa: E402
from tracking.evaluate import boundary_f  # noqa: E402
from tracking.methods import iou  # noqa: E402


def backward_warp(mask: np.ndarray, backward_flow: np.ndarray, soft: bool = False) -> np.ndarray:
    """Sample previous-frame mask at current coordinates plus current-to-previous flow."""
    h, w = mask.shape
    if backward_flow.shape != (h, w, 2):
        raise ValueError("flow and mask dimensions do not match")
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    interpolation = cv2.INTER_LINEAR if soft else cv2.INTER_NEAREST
    source = mask.astype(np.float32 if soft else np.uint8)
    result = cv2.remap(source, x + backward_flow[..., 0], y + backward_flow[..., 1],
                       interpolation, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return np.clip(result, 0.0, 1.0) if soft else result.astype(bool)


def evaluate_case(video: str, object_id: int, case_dir: Path) -> dict:
    seq = load_sequence(video)
    gt = seq.gt[object_id]
    if len(seq.frames) != len(gt) or len(gt) < 2:
        raise ValueError(f"{video}: expected matching frame/mask sequences with at least two frames")
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    prev_gray = cv2.cvtColor(seq.frames[0], cv2.COLOR_RGB2GRAY)
    hard = gt[0].copy()
    soft = gt[0].astype(np.float32)
    rows = []
    flow_times, hard_times, soft_times = [], [], []
    for idx in range(1, len(seq.frames)):
        gray = cv2.cvtColor(seq.frames[idx], cv2.COLOR_RGB2GRAY)
        t0 = time.perf_counter()
        backwards = flow.calc(gray, prev_gray, None)
        flow_times.append(time.perf_counter() - t0)
        oracle = backward_warp(gt[idx - 1], backwards)
        t0 = time.perf_counter()
        hard = backward_warp(hard, backwards)
        hard_times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        soft = backward_warp(soft, backwards, soft=True)
        soft_times.append(time.perf_counter() - t0)
        masks = {"previous_gt_unwarped": gt[idx - 1], "oracle": oracle,
                 "recursive_hard": hard, "recursive_soft": soft >= 0.5}
        row = {"frame": idx, "target_pixels": int(gt[idx].sum())}
        for name, pred in masks.items():
            row[f"{name}_J"] = iou(pred, gt[idx])
            row[f"{name}_F"] = boundary_f(pred, gt[idx])
            row[f"{name}_pixels"] = int(pred.sum())
        rows.append(row)
        prev_gray = gray

    with (case_dir / "per_frame.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    names = ("previous_gt_unwarped", "oracle", "recursive_hard", "recursive_soft")
    metrics = {}
    for name in names:
        js = [r[f"{name}_J"] for r in rows]
        fs = [r[f"{name}_F"] for r in rows]
        metrics[name] = {"J": float(np.mean(js)), "F": float(np.mean(fs)),
                         "J&F": float((np.mean(js) + np.mean(fs)) / 2),
                         "worst_J": float(min(js)), "frames_J_below_0.5": int(sum(j < 0.5 for j in js)),
                         "last_frame_J": float(js[-1])}
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    for name in names:
        ax.plot([r["frame"] for r in rows], [r[f"{name}_J"] for r in rows], label=name.replace("_", " "))
    ax.set(xlabel="frame", ylabel="IoU", ylim=(0, 1.02), title=f"{video}: ground-truth initialized flow diagnostic")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(case_dir / "iou_over_time.png", dpi=150)
    plt.close(fig)
    return {"video": video, "object": object_id, "frames": len(gt), "evaluated_frames": len(rows),
            "init": "ground truth frame 0", "preset": "DIS FAST", "flow_direction": "current to previous",
            "metrics": metrics,
            "timing_note": "Offline exploratory timings; shared flow computed once, not real-time FPS.",
            "flow_ms_median": float(1000 * np.median(flow_times)),
            "hard_warp_ms_median": float(1000 * np.median(hard_times)),
            "soft_warp_ms_median": float(1000 * np.median(soft_times))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", required=True, help="VIDEO:OBJECT, e.g. bmx-trees:2")
    parser.add_argument("--out", type=Path, required=True, help="new output directory; existing paths are refused")
    args = parser.parse_args()
    cases = [(x.rsplit(":", 1)[0], int(x.rsplit(":", 1)[1])) for x in args.cases]
    if len(set(cases)) != len(cases):
        parser.error("duplicate video/object pairs")
    args.out.mkdir(parents=True, exist_ok=False)
    summaries = []
    for video, obj in cases:
        case_dir = args.out / f"{video}_obj{obj}"
        case_dir.mkdir()
        result = evaluate_case(video, obj, case_dir)
        (case_dir / "summary.json").write_text(json.dumps(result, indent=2))
        summaries.append(result)
        m = result["metrics"]
        print(f"{video:18s} oracle J {m['oracle']['J']:.3f} | hard J {m['recursive_hard']['J']:.3f} | "
              f"soft J {m['recursive_soft']['J']:.3f}", flush=True)
    (args.out / "summary.json").write_text(json.dumps(summaries, indent=2))
    print(f"Saved diagnostics to {args.out}")


if __name__ == "__main__":
    main()
