"""Benchmark v2: text-prompted tracking methods x videos x prompt tiers, on a simulated 30 fps clock.

Same rules as evaluate.py: each method's compute is measured for real; after each step it takes the
newest arrived frame (skipped frames are never shown). Viewers see only processed frames, so
accuracy = J&F on shown frames and the penalty for being slow is low fps / high latency.
Startup (finding the object the first time) is reported separately as time to first mask.

Methods (spec = LETTER[-crop][@size]; size = EdgeTAM input resolution, default 1024):
  A  SAM 3 on every frame it can process
  B  SAM 3 on frame 0 -> EdgeTAM                (B@768, B@512, B-crop@512 = tracker speed variants)
  C  SAM 3 on frame 0 -> EdgeTAM, SAM 3 re-checks in a background thread, inserted into memory
  E  YOLOE-seg on every frame + ByteTrack (no appearance memory)
  F  YOLOE box on frame 0 -> EdgeTAM, YOLOE re-detects every RE_DETECT frames (synchronously)
  G  Grounding DINO-tiny box on frame 0 -> EdgeTAM, background re-checks like C (not run by default)
  O  ground-truth box on frame 0 -> EdgeTAM (no text step; reference, not run by default)

Usage:
  python realtime_tracking/tracking/bench.py                       # everything in prompts.json
  python realtime_tracking/tracking/bench.py --videos car-shadow --tiers 0 --methods B B@512
  python realtime_tracking/tracking/aggregate.py                   # tables from saved runs
Results: outputs/bench/<video>_obj<k>/tier<i>/<method>.json (+ .npz masks). Existing runs are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sam3_utils import choose_device  # noqa: E402
from tracking.data import load_sequence  # noqa: E402
from tracking.detectors import (CropTracker, Det, RemoteDetector, YoloeText, choose, mask_box)  # noqa: E402
from tracking.evaluate import apply_texture, boundary_f  # noqa: E402
from tracking.methods import EdgeTamTracker, iou  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
WEIGHTS = HERE / "data" / "weights"  # YOLOE + its MobileCLIP text encoder download here
FPS = 30.0
RE_DETECT = 10        # F: re-detect every 10 video frames (~0.33 s)
MIN_AGREE = 0.3       # below this agreement with the tracker, a detection triggers a hard reset
MIN_SCORE = {"sam3": 0.5, "gdino": 0.3, "yoloe": 0.1}
DEFAULT_METHODS = ["A", "B", "B@768", "B@512", "B-crop@512", "C", "E", "F"]


# ---------------------------------------------------------------- method specs
@dataclass(frozen=True)
class Spec:
    name: str
    kind: str
    crop: bool
    size: int


def parse(name: str) -> Spec:
    m = re.fullmatch(r"([ABCEFGO])(-crop)?(?:@(\d+))?", name)
    if not m:
        raise SystemExit(f"Unknown method {name!r}")
    if m.group(2) and m.group(1) != "B":
        raise SystemExit("-crop is only implemented for B")
    return Spec(name, m.group(1), bool(m.group(2)), int(m.group(3) or 1024))


def text_detector(kind: str) -> str | None:
    return {"A": "sam3", "B": "sam3", "C": "sam3", "E": "yoloe", "F": "yoloe", "G": "gdino"}.get(kind)


# ---------------------------------------------------------------- detection cache
class Cache:
    """Synchronous detector outputs per (detector, video, prompt, frame), with their measured time,
    so methods share them and re-runs skip recomputation. Background calls are always computed live
    (their GPU contention is part of what is measured)."""

    def __init__(self, root: Path):
        self.root = root

    def get(self, det, video: str, prompt: str, idx: int, frame: np.ndarray) -> Det:
        slug = hashlib.md5(prompt.encode()).hexdigest()[:10]
        path = self.root / det.name / video / slug / f"{idx:05d}.npz"
        if path.exists():
            z = np.load(path)
            masks = np.unpackbits(z["masks"])[: int(np.prod(z["mshape"]))].reshape(z["mshape"]).astype(bool) \
                if z["has_masks"] else None
            return Det(z["boxes"], z["scores"], masks, float(z["secs"]))
        d = det.detect(frame, prompt)
        d.secs = min(d.secs, det.detect(frame, prompt).secs)  # 2 tries: a page-in stall isn't the model's speed
        path.parent.mkdir(parents=True, exist_ok=True)
        has = d.masks is not None
        m = d.masks if has else np.zeros((0, 1, 1), bool)
        np.savez_compressed(path, boxes=d.boxes, scores=d.scores, secs=d.secs, has_masks=has,
                            masks=np.packbits(m), mshape=np.array(m.shape))
        (path.parent / "prompt.txt").write_text(prompt)
        return d


# ---------------------------------------------------------------- simulation
@dataclass
class Output:
    src: int
    finish: float
    mask: np.ndarray


@dataclass
class Run:
    outputs: list[Output] = field(default_factory=list)
    step_times: list[float] = field(default_factory=list)
    startup_s: float = 0.0
    first_frame: int = 0          # frame where the object was first found (the clock starts there)
    found: bool = True
    detector_calls: int = 0
    inserts: int = 0
    hard_resets: int = 0
    events: list[str] = field(default_factory=list)


def filtered(d: Det, detector: str) -> Det:
    keep = d.scores >= MIN_SCORE[detector]
    return Det(d.boxes[keep], d.scores[keep], None if d.masks is None else d.masks[keep], d.secs)


def simulate(spec: Spec, video: str, frames, prompt: str, gt0: np.ndarray, models: dict, cache: Cache) -> Run:
    run, n, shape = Run(), len(frames), frames[0].shape[:2]
    dname = text_detector(spec.kind)
    det = models.get(dname)
    empty = np.zeros(shape, bool)

    def detect(idx):  # synchronous, cached
        run.detector_calls += 1
        return filtered(cache.get(det, video, prompt, idx, frames[idx]), dname)

    # ---- startup: find the object (retry on later frames until found); not on the clock
    tracker = None
    if spec.kind in "BCFGO":
        tracker = models[f"edgetam@{spec.size}"]
        if spec.crop:
            tracker = CropTracker(tracker)
    k0, mask0, target_id = None, None, None
    for k in range(n):
        if spec.kind == "O":
            box = mask_box(gt0)
            mask0, dt = tracker.start(k, frames[k], box=box)
            run.startup_s += dt
        elif spec.kind == "E":
            d, ids = models["yoloe"].track(frames[k], prompt, first=(k == 0))
            run.detector_calls += 1
            run.startup_s += d.secs
            i, _, _ = choose(filtered(d, "yoloe"), None, MIN_AGREE)
            if i is None:
                continue
            keep = d.scores >= MIN_SCORE["yoloe"]
            mask0, target_id = filtered(d, "yoloe").masks[i], ids[keep][i]
        else:
            d = detect(k)
            run.startup_s += d.secs
            i, _, _ = choose(d, None, MIN_AGREE)
            if i is None:
                continue
            if spec.kind == "A":
                mask0 = d.masks[i]
            elif d.masks is not None and spec.kind in "BC":
                mask0, dt = tracker.start(k, frames[k], mask=d.masks[i])
                run.startup_s += dt
            else:  # F, G: box prompt
                mask0, dt = tracker.start(k, frames[k], box=d.boxes[i])
                run.startup_s += dt
        k0 = k
        break
    if k0 is None:
        run.found = False
        return run
    run.first_frame = k0
    if k0:
        run.events.append(f"object first found on frame {k0}")

    def arrival(k):  # clock starts (t=0) when startup finishes; frame k0+1 arrives then
        return (k - k0 - 1) / FPS

    t, last = 0.0, k0
    run.outputs.append(Output(k0, 0.0, mask0))
    prev = mask0
    last_detect, pending, saved = k0, None, {}

    while True:
        idx = max(last + 1, math.floor(t * FPS + 1e-9) + k0 + 1)
        if idx >= n:
            break
        t = max(t, arrival(idx))
        step = 0.0

        if spec.kind == "A":
            d = detect(idx)
            i, _, _ = choose(d, prev, 0.01)  # follow the instance overlapping the last mask
            m, step = (d.masks[i] if i is not None else empty), d.secs

        elif spec.kind == "E":
            d, ids = models["yoloe"].track(frames[idx], prompt, first=False)
            run.detector_calls += 1
            keep = d.scores >= MIN_SCORE["yoloe"]
            d, ids = filtered(d, "yoloe"), ids[keep]
            hit = [j for j, v in enumerate(ids) if v == target_id and v >= 0]
            if hit:
                m = d.masks[hit[0]]
            else:  # lost the ID: adopt the detection overlapping the last mask, if any
                i, agree, dis = choose(d, prev, 0.2)
                m = d.masks[i] if i is not None and not dis else empty
                if i is not None and not dis:
                    target_id = ids[i]
            step = d.secs

        elif spec.kind in "BO":
            m, step = tracker.step(idx, frames[idx])

        elif spec.kind == "F":
            if idx - last_detect >= RE_DETECT:
                d = detect(idx)
                last_detect = idx
                i, agree, dis = choose(d, prev, MIN_AGREE)
                if i is not None:
                    m, dt = tracker.prompt_now(idx, frames[idx], d.boxes[i], hard_reset=dis)
                    run.inserts += 1
                    run.hard_resets += int(dis)
                    if dis:
                        run.events.append(f"frame {idx}: YOLOE disagreed (agree {agree:.2f}), hard reset")
                    step = d.secs + dt
                else:
                    m, dt = tracker.step(idx, frames[idx])
                    step = d.secs + dt
            else:
                m, step = tracker.step(idx, frames[idx])

        else:  # C, G: background re-check of a past frame x, inserted into memory when it arrives
            if pending is not None and "det" not in pending and det.done():
                pending["det"] = filtered(det.get(), dname)
            if pending is not None and "det" in pending:  # hold the result until its time on the clock
                d = pending["det"]
                if t >= pending["t"] + d.secs:
                    x = pending["x"]
                    i, agree, dis = choose(d, saved[x], MIN_AGREE)
                    if i is not None:
                        if d.masks is not None:
                            step += tracker.insert_past(x, mask=d.masks[i], hard_reset=dis)
                        else:
                            step += tracker.insert_past(x, box=d.boxes[i], size=shape, hard_reset=dis)
                        run.inserts += 1
                        run.hard_resets += int(dis)
                        run.events.append(f"frame {idx}: inserted {dname} result for frame {x} "
                                          f"(agree {agree:.2f}{', hard reset' if dis else ''})")
                    else:
                        tracker.release(x)
                    pending = None
            m, dt = tracker.step(idx, frames[idx])
            step += dt
            saved[idx] = m

        t += step
        run.step_times.append(step)
        run.outputs.append(Output(idx, t, m))
        prev, last = m, idx

        if spec.kind in "CG" and pending is None:  # launch the next re-check right away
            tracker.keep(idx)
            run.detector_calls += 1
            det.submit(frames[idx], prompt)  # runs in the worker process, competing for the GPU
            pending = {"x": idx, "t": t}

    if pending is not None and "det" not in pending:
        det.get()  # don't let a background call run into the next run
    return run


# ---------------------------------------------------------------- scoring
def texture_jitter(frames, pairs, texture) -> float:
    """How much the textured object changes between consecutive shown frames beyond the object's
    own motion: warp the previous textured frame to the current one with optical flow and take
    the mean absolute difference (0-1) inside both masks. Lower = steadier texture."""
    errs = []
    for (a, ma), (b, mb) in pairs:
        if not ma.any() or not mb.any():
            continue
        ta = apply_texture(frames[a], ma, texture).astype(np.float32)
        tb = apply_texture(frames[b], mb, texture).astype(np.float32)
        ga = cv2.cvtColor(frames[a], cv2.COLOR_RGB2GRAY)
        gb = cv2.cvtColor(frames[b], cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(gb, ga, None, 0.5, 3, 21, 3, 5, 1.1, 0)
        h, w = gb.shape
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        mx, my = gx + flow[..., 0], gy + flow[..., 1]
        wa = cv2.remap(ta, mx, my, cv2.INTER_LINEAR)
        wma = cv2.remap(ma.astype(np.uint8), mx, my, cv2.INTER_NEAREST).astype(bool)
        region = wma | mb
        errs.append(float(np.abs(wa - tb)[region].mean() / 255.0))
    return float(np.mean(errs)) if errs else float("nan")


def score(run: Run, frames, gt: dict[int, list[np.ndarray]], obj: int, texture) -> dict:
    if not run.found or not run.outputs:
        return {"found": False, "J&F": 0.0, "J": 0.0, "F": 0.0, "fps": 0.0, "frames_shown": 0,
                "startup_ms": 1000 * run.startup_s, "detector_calls": run.detector_calls}
    target = gt[obj]
    k0 = run.first_frame
    J = [iou(o.mask, target[o.src]) for o in run.outputs]
    Fm = [boundary_f(o.mask, target[o.src]) for o in run.outputs]
    lat = [1000 * (o.finish - (o.src - k0 - 1) / FPS) for o in run.outputs[1:]] or [0.0]
    # wrong instance: the mask overlaps another annotated object more than the target
    wrong = 0
    for o in run.outputs:
        others = [iou(o.mask, gt[k][o.src]) for k in gt if k != obj]
        wrong += int(bool(others) and o.mask.any() and max(others) > iou(o.mask, target[o.src]))
    pairs = list(zip([(o.src, o.mask) for o in run.outputs[:-1]], [(o.src, o.mask) for o in run.outputs[1:]]))
    gt_pairs = [((a, target[a]), (b, target[b])) for (a, _), (b, _) in pairs]
    jit, jit_gt = texture_jitter(frames, pairs, texture), texture_jitter(frames, gt_pairs, texture)
    return {
        "found": True,
        "J&F": float(np.mean(J) + np.mean(Fm)) / 2, "J": float(np.mean(J)), "F": float(np.mean(Fm)),
        "fps": float(len(run.step_times) / sum(run.step_times)) if run.step_times else 0.0,
        "latency_p50_ms": float(np.percentile(lat, 50)), "latency_p95_ms": float(np.percentile(lat, 95)),
        "startup_ms": 1000 * run.startup_s, "first_frame": k0,
        "frames_shown": len(run.outputs), "frames_total": len(frames),
        "wrong_instance": wrong / len(run.outputs),
        # jitter depends on how far apart the shown frames are, so compare with perfect masks on the
        # same frame pairs: excess = jitter caused by the method's masks
        "tex_jitter": jit, "tex_jitter_gt": jit_gt, "tex_jitter_excess": jit - jit_gt,
        "detector_calls": run.detector_calls, "inserts": run.inserts, "hard_resets": run.hard_resets,
        "per_frame": [{"frame": o.src, "J": j, "finish_ms": 1000 * o.finish} for o, j in zip(run.outputs, J)],
        "events": run.events,
    }


# ---------------------------------------------------------------- runner
PHASES = ["sam3", "yoloe", "gdino", None]  # one heavy text model in memory at a time


def load_models(device, phase, specs: list[Spec]) -> dict:
    models = {}
    if phase in ("sam3", "gdino"):
        models[phase] = RemoteDetector(phase)
    elif phase == "yoloe":
        models["yoloe"] = YoloeText(device, weights=str(WEIGHTS / "yoloe-11l-seg.pt"))
    for size in sorted({s.size for s in specs if s.kind in "BCFGO"}):
        models[f"edgetam@{size}"] = EdgeTamTracker(device, size=size)
    return models


def free(models: dict) -> None:
    import gc
    import torch
    for m in models.values():
        if isinstance(m, RemoteDetector):
            m.close()
    models.clear()
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def prime(spec: Spec, models: dict, frames, mask, prompt: str) -> None:
    """Untimed call right before a run so the models it uses are back in memory (model switches
    page weights out on a 16-18 GB Mac and the first timed step would otherwise stall)."""
    if spec.kind in "BCFGO":
        tr = models[f"edgetam@{spec.size}"]
        tr.start(0, frames[0], mask=mask)
        tr.step(1, frames[1])
    dname = text_detector(spec.kind)
    if dname in ("sam3", "gdino") and spec.kind in "ACG":
        models[dname].detect(frames[0], prompt)
    elif dname == "yoloe":
        models["yoloe"].detect(frames[0], prompt)


def warm_up(models, frame, mask, prompt):
    for _ in range(2):
        for key, m in models.items():
            if key.startswith("edgetam"):
                m.start(0, frame, mask=mask)
                m.step(1, frame)
            elif key == "yoloe":
                m.detect(frame, prompt)
                m.track(frame, prompt, first=True)
            else:
                m.detect(frame, prompt)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos", nargs="+")
    p.add_argument("--tiers", nargs="+", type=int, default=[0, 1, 2, 3])
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    p.add_argument("--out", type=Path, default=HERE / "outputs" / "bench")
    p.add_argument("--cache", type=Path, default=HERE / "data" / "det_cache")
    p.add_argument("--texture", type=Path, default=HERE.parent / "data/textures/procedural_orange_peel.png")
    p.add_argument("--force", action="store_true", help="re-run even if results exist")
    args = p.parse_args()
    args.out, args.cache, args.texture = args.out.resolve(), args.cache.resolve(), args.texture.resolve()

    cfg = {k: v for k, v in json.loads((HERE / "tracking" / "prompts.json").read_text()).items()
           if not k.startswith("_")}
    videos = args.videos or list(cfg)
    specs = [parse(m) for m in args.methods]
    texture = np.asarray(Image.open(args.texture).convert("RGB"))
    cache = Cache(args.cache)
    device = choose_device()

    todo = []  # (video, tier, spec, path)
    for v in videos:
        obj = cfg[v]["object"]
        for s in specs:
            for tier in (["-"] if s.kind == "O" else args.tiers):  # O ignores the prompt
                tag = "no_text" if tier == "-" else f"tier{tier}"
                path = args.out / f"{v}_obj{obj}" / tag / f"{s.name}.json"
                if args.force or not path.exists():
                    todo.append((v, tier, s, path))
    print(f"{len(todo)} runs to do on {device}", flush=True)
    if not todo:
        return

    WEIGHTS.mkdir(parents=True, exist_ok=True)
    os.chdir(WEIGHTS)  # ultralytics downloads its files into the working directory
    t_all, i = time.perf_counter(), 0
    for phase in PHASES:
        jobs = [j for j in todo if text_detector(j[2].kind) == phase]
        if not jobs:
            continue
        print(f"--- phase {phase or 'no text'}: {len(jobs)} runs", flush=True)
        models = load_models(device, phase, sorted({s for _, _, s, _ in jobs}, key=lambda s: s.name))
        warmed, seqs = False, {}
        for v, tier, s, path in jobs:
            i += 1
            if v not in seqs:
                seqs = {v: load_sequence(v)}  # keep one video in memory
            seq, obj = seqs[v], cfg[v]["object"]
            prompt = "" if tier == "-" else cfg[v]["prompts"][tier]
            if not warmed:
                warm_up(models, seq.frames[0], seq.gt[obj][0], prompt or "object")
                warmed = True
            prime(s, models, seq.frames, seq.gt[obj][0], prompt or "object")
            run = simulate(s, v, seq.frames, prompt, seq.gt[obj][0], models, cache)
            res = score(run, seq.frames, seq.gt, obj, texture)
            res.update({"video": v, "object": obj, "tier": tier, "prompt": prompt, "method": s.name,
                        "device": str(device), "fps_clock": FPS})
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(res, indent=1))
            if run.outputs:
                masks = np.stack([o.mask for o in run.outputs])
                np.savez_compressed(path.with_suffix(".npz"), src=[o.src for o in run.outputs],
                                    finish=[o.finish for o in run.outputs], mask_shape=masks.shape,
                                    masks=np.packbits(masks))
            print(f"[{i}/{len(todo)} {time.perf_counter() - t_all:5.0f}s] {v:13s} {str(tier):2s} {s.name:11s} "
                  f"J&F {res['J&F']:.3f}  {res['fps']:5.1f} fps  startup {res['startup_ms']:6.0f} ms  "
                  f"shown {res['frames_shown']:3d}  wrong {res.get('wrong_instance', 0):.2f}  "
                  f"excess jitter {res.get('tex_jitter_excess', float('nan')):+.3f}",
                  flush=True)
        free(models)


if __name__ == "__main__":
    main()
