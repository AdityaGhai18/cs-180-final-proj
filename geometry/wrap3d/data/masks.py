"""Cached per-frame masks, and the offline SAM 3 + EdgeTAM producer.

Storage: ``<root>/<clip id with "/" -> "__">/<source>.npz`` holding
``bits`` (``np.packbits`` of the (T,H,W) bool stack along the last axis),
``shape`` (T,H,W) and optionally ``ms`` (per-frame compute time, milliseconds).
"""
from __future__ import annotations

import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import try_to_load_from_cache

from .clip import Clip

MASK_CACHE = Path(__file__).resolve().parents[2] / "data" / "cache" / "masks"
LAYER1 = Path(__file__).resolve().parents[3] / "realtime_tracking"
EDGETAM_SOURCE = "edgetam_cached"
# SAM 3 instance-selection reference for clips with no gt instance mask (TMT, POT): the
# filled corner quad on frame 0, a labelled control (scripts/cache_masks.py).
QUAD_REF = "quad_from_corners"
ALLOW_DOWNLOAD_ENV = "WRAP3D_ALLOW_DOWNLOAD"   # same opt-in as wrap3d.depth
WEAK_PICK_IOU = 0.5
# Layer 1's checkpoints (tracking/methods.py, sam3_utils.py), probed in the local HF cache.
LAYER1_MODELS = {
    "facebook/sam3": "3.44 GB model.safetensors; gated: request access at "
                     "https://huggingface.co/facebook/sam3 and log in with an HF token",
    "yonigozlan/EdgeTAM-hf": "56 MB model.safetensors",
}
LAYER1_MODEL_KEYS = {"sam3": "facebook/sam3", "edgetam": "yonigozlan/EdgeTAM-hf"}

log = logging.getLogger(__name__)


def _clip_dir(clip_id: str, root: Path) -> Path:
    return Path(root) / clip_id.replace("/", "__")


def save_masks(clip_id: str, source: str, masks: Sequence[np.ndarray],
               ms: Sequence[float] | None = None, root: Path = MASK_CACHE) -> Path:
    stack = np.stack([np.asarray(m, bool) for m in masks])
    path = _clip_dir(clip_id, root) / f"{source}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {} if ms is None else {"ms": np.asarray(ms, np.float64)}
    np.savez_compressed(path, bits=np.packbits(stack, axis=-1), shape=np.array(stack.shape), **extra)
    return path


def load_masks(clip_id: str, source: str, root: Path = MASK_CACHE) -> list[np.ndarray]:
    path = _clip_dir(clip_id, root) / f"{source}.npz"
    if not path.exists():
        raise FileNotFoundError(f"no cached '{source}' masks for {clip_id} at {path}")
    with np.load(path) as z:
        t, h, w = (int(v) for v in z["shape"])
        stack = np.unpackbits(z["bits"], axis=-1, count=w).astype(bool)
    return [stack[i] for i in range(t)]


MASK_META_KEYS = ("prompt", "device", "sam3_instances", "pick_rule", "picked", "pick_iou",
                  "weak_pick", "iou_to_gt_frame0")


def _meta_path(clip_id: str, source: str, root: Path) -> Path:
    filename = "edgetam_meta.json" if source == EDGETAM_SOURCE else f"{source}_meta.json"
    return _clip_dir(clip_id, root) / filename


def load_mask_meta(clip_id: str, root: Path | None = None,
                   source: str = EDGETAM_SOURCE) -> dict | None:
    """A source's pick record (without per-frame timings), or None if not written."""
    path = _meta_path(clip_id, source, MASK_CACHE if root is None else root)
    if not path.is_file():
        return None
    meta = json.loads(path.read_text())
    return {k: meta.get(k) for k in MASK_META_KEYS}


def mask_overlay(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """RGB frame with the mask tinted red and outlined in yellow."""
    out = frame.copy()
    m = np.asarray(mask, bool)
    out[m] = (0.5 * out[m] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, (255, 255, 0), 1)
    return out


def _requested_models(load: str | Sequence[str] | None) -> tuple[str, ...]:
    if load is None:
        names = tuple(LAYER1_MODEL_KEYS)
    elif isinstance(load, str):
        names = (load,)
    else:
        names = tuple(load)
    if not names:
        raise ValueError("load must request at least one of 'sam3' or 'edgetam'")
    unknown = sorted(set(names) - set(LAYER1_MODEL_KEYS))
    if unknown:
        raise ValueError(f"unknown layer-1 model(s) {unknown}; expected {sorted(LAYER1_MODEL_KEYS)}")
    return tuple(dict.fromkeys(names))


def missing_layer1_models(load: str | Sequence[str] | None = None) -> list[str]:
    """Requested layer-1 model ids whose weights are not in the local HF cache."""
    names = _requested_models(load)
    return [LAYER1_MODEL_KEYS[name] for name in names
            if not isinstance(try_to_load_from_cache(LAYER1_MODEL_KEYS[name], "model.safetensors"), str)]


def layer1_models(device, *, load: str | Sequence[str] | None = None):
    """Load selected layer-1 segmentation models, imported read-only.

    Layer 1 loads with plain ``from_pretrained``, which would download missing
    weights, so this refuses unless requested weights are cached or
    ``WRAP3D_ALLOW_DOWNLOAD=1``. By default it preserves the original tuple of both
    models; ``load="sam3"`` or ``load="edgetam"`` creates only that requested model.
    """
    requested = _requested_models(load)
    missing = missing_layer1_models(requested)
    if missing and os.environ.get(ALLOW_DOWNLOAD_ENV) != "1":
        lines = "\n".join(f"  {m}: {LAYER1_MODELS[m]}" for m in missing)
        raise RuntimeError(f"layer 1 model weights are not in the local HF cache:\n{lines}\n"
                           f"After the download is approved, set {ALLOW_DOWNLOAD_ENV}=1 once.")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if str(LAYER1) not in sys.path:
        sys.path.insert(0, str(LAYER1))
    import torch  # noqa: E402

    if device is None:
        from sam3_utils import choose_device  # noqa: E402
        device = choose_device()
    else:
        device = torch.device(device)
    from tracking.methods import EdgeTamTracker, Sam3Detector  # noqa: E402

    # Layer 1 uses plain from_pretrained calls. Force HF's shared offline flag while
    # constructing models unless this process explicitly opted into approved downloads.
    # This also prevents a missing processor/config file from bypassing the weight guard.
    from huggingface_hub import constants as hub_constants  # noqa: E402
    offline_before = hub_constants.HF_HUB_OFFLINE
    if os.environ.get(ALLOW_DOWNLOAD_ENV) != "1":
        hub_constants.HF_HUB_OFFLINE = True
    try:
        sam3 = Sam3Detector(device) if "sam3" in requested else None
        edgetam = EdgeTamTracker(device) if "edgetam" in requested else None
    finally:
        hub_constants.HF_HUB_OFFLINE = offline_before
    if str(device) == "cpu":
        log.warning("layer-1 segmentation models running on CPU; MPS/CUDA is unavailable or disabled")
    # Sam3Detector runs fp16 on MPS/CUDA (layer 1's setting); EdgeTAM stays fp32 as in layer 1.
    return sam3, edgetam, str(device)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)


def select_sam3_instance(clip: Clip, instances, scores, prompt: str,
                         iou_ref: str = "gt") -> tuple[int, dict]:
    """The mask cache's frame-0 SAM 3 instance choice (shared with Experiment 8's policies).

    The instance with the highest IoU to ``clip.masks[iou_ref][0]`` when the clip has that
    mask, labelled ``"max IoU to <iou_ref> frame 0"``; otherwise the highest-scoring one,
    ``"max score"``. A best IoU below 0.5 is logged and recorded as ``weak_pick``; an IoU
    of 0 raises. Returns ``(index, record)``; the record holds ``sam3_instances``,
    ``sam3_scores``, ``pick_rule``, ``picked``, ``pick_iou``, ``weak_pick`` and
    ``iou_to_gt_frame0``, as written to the cache meta.
    """
    inst = np.asarray(instances, bool)
    scores = np.asarray(scores, np.float64).reshape(-1)
    gt0 = np.asarray(clip.masks[iou_ref][0], bool) if iou_ref in clip.masks else None
    if gt0 is not None:
        ious = [_iou(m, gt0) for m in inst]
        pick = int(np.argmax(ious))
        rule = f"max IoU to {iou_ref} frame 0"
        pick_iou = ious[pick]
        if pick_iou == 0:
            raise RuntimeError(f"{clip.id}: no SAM 3 instance overlaps the {iou_ref} mask on frame 0 "
                               f"(prompt {prompt!r}, {len(inst)} instances)")
        weak = pick_iou < WEAK_PICK_IOU
        if weak:
            log.warning("%s: weak SAM 3 pick for prompt %r: best IoU to %s frame 0 is %.3f (< %.1f)",
                        clip.id, prompt, iou_ref, pick_iou, WEAK_PICK_IOU)
    else:
        ious, pick, rule = None, int(np.argmax(scores)), "max score"
        pick_iou, weak = None, None
    return pick, {
        "sam3_instances": len(inst), "sam3_scores": [float(s) for s in scores],
        "pick_rule": rule, "picked": pick,
        "pick_iou": None if pick_iou is None else float(pick_iou), "weak_pick": weak,
        "iou_to_gt_frame0": None if ious is None else [float(v) for v in ious],
    }


def cache_edgetam_masks(clip: Clip, prompt: str, *, device=None, detector=None, tracker=None,
                        root: Path = MASK_CACHE, iou_ref: str = "gt",
                        source: str = EDGETAM_SOURCE) -> list[np.ndarray]:
    """SAM 3 on frame 0, then EdgeTAM ``start``/``step`` over every frame, offline.

    Among SAM 3's instances, the one with the highest IoU to ``masks[iou_ref][0]``
    is used when the clip has that mask (default ``"gt"``, so the cache follows the
    confirmed DAVIS instance; TMT and POT pass ``"quad_from_corners"``, the filled corner
    quad on frame 0); otherwise the highest-scoring one. A best IoU
    below 0.5 is logged and recorded as ``weak_pick``; an IoU of 0 raises. The
    choice is written to ``<clip>/edgetam_meta.json`` for the standard source and
    ``<clip>/<source>_meta.json`` for a separate source. Overlays use the matching
    ``<source>_overlay/{t:06d}.png`` path. Thus the garment source can write
    ``garment_cached.npz`` without replacing ``edgetam_cached.npz``. ``detector``/
    ``tracker`` default to layer 1's ``Sam3Detector``/``EdgeTamTracker``.
    """
    if not source or Path(source).name != source or source in (".", ".."):
        raise ValueError(f"mask cache source must be a simple filename stem, got {source!r}")
    dev = str(device) if device is not None else None
    if detector is None or tracker is None:
        detector, tracker, dev = layer1_models(device)
    frame0 = clip.frame(0)
    inst, scores, sam_s = detector.detect(frame0, prompt)
    if len(inst) == 0:
        raise RuntimeError(f"{clip.id}: SAM 3 found no instance for prompt {prompt!r}")
    pick, choice = select_sam3_instance(clip, inst, scores, prompt, iou_ref)
    init = np.asarray(inst[pick], bool)

    out_dir = _clip_dir(clip.id, root)
    # Q5 keeps garment outputs isolated from the standard object-tracking cache.
    ov_name = "edgetam_overlay" if source == EDGETAM_SOURCE else f"{source}_overlay"
    ov_dir = out_dir / ov_name
    ov_dir.mkdir(parents=True, exist_ok=True)
    masks, ms = [], []
    for t in range(clip.n_frames):
        frame = clip.frame(t)
        m, sec = tracker.start(0, frame, init) if t == 0 else tracker.step(t, frame)
        m = np.asarray(m, bool)
        masks.append(m)
        ms.append(1000.0 * sec)
        cv2.imwrite(str(ov_dir / f"{t:06d}.png"),
                    cv2.cvtColor(mask_overlay(frame, m), cv2.COLOR_RGB2BGR))
    save_masks(clip.id, source, masks, ms=ms, root=root)
    meta = {
        "clip_id": clip.id, "prompt": prompt, "device": dev, "sam3_seconds": float(sam_s),
        **choice, "edgetam_ms": ms,
    }
    _meta_path(clip.id, source, root).write_text(json.dumps(meta, indent=2))
    return masks
