"""Text detectors and helpers for benchmark v2.

Every detector returns a Det (boxes, scores, optional masks, seconds) for one frame and one prompt.
- Sam3Text:  SAM 3 image model (masks + boxes; slow, best text understanding).
- YoloeText: YOLOE-seg (masks + boxes; fast, category-style prompts). Also tracks with ByteTrack.
- GDinoText: Grounding DINO-tiny (boxes only; reads phrases; ~1 s here).
CropTracker runs EdgeTAM on a crop around the object's last box instead of the whole frame.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from tracking.methods import EdgeTamTracker, Sam3Detector, iou, sync


@dataclass
class Det:
    boxes: np.ndarray            # N x 4 (x0, y0, x1, y1), frame pixels
    scores: np.ndarray           # N
    masks: np.ndarray | None     # N x H x W bool, or None (box-only detector)
    secs: float


def mask_box(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)


def box_iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return 0.0 if union <= 0 else float(inter / union)


def box_mask(box, shape) -> np.ndarray:
    m = np.zeros(shape, bool)
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    m[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = True
    return m


def choose(det: Det, reference: np.ndarray | None, min_agree: float):
    """Pick one detection. With a reference (the tracker's current mask): the detection that agrees
    most with it, if that agreement >= min_agree; otherwise the highest-score detection, flagged as
    a disagreement. Returns (index or None, agreement, disagrees)."""
    if len(det.scores) == 0:
        return None, 0.0, False
    if reference is None or not reference.any():
        return int(np.argmax(det.scores)), 0.0, False
    if det.masks is not None:
        agree = [iou(m, reference) for m in det.masks]
    else:
        rb = mask_box(reference)
        agree = [box_iou(b, rb) for b in det.boxes]
    best = int(np.argmax(agree))
    if agree[best] >= min_agree:
        return best, agree[best], False
    return int(np.argmax(det.scores)), agree[best], True


class Sam3Text:
    name = "sam3"

    def __init__(self, device):
        self.inner = Sam3Detector(device)

    def detect(self, frame: np.ndarray, prompt: str) -> Det:
        masks, scores, secs = self.inner.detect(frame, prompt)
        boxes = np.array([mask_box(m) for m in masks], dtype=np.float32).reshape(-1, 4)
        return Det(boxes, np.asarray(scores, np.float32), masks, secs)


class YoloeText:
    """YOLOE-seg with the text prompt as its single class. Two model copies: one for plain detection,
    one whose predictor keeps ByteTrack state for method E."""
    name = "yoloe"

    def __init__(self, device, weights: str = "yoloe-11l-seg.pt", conf: float = 0.1):
        from ultralytics import YOLOE
        self.device, self.conf = device, conf
        self.det_model, self.trk_model = YOLOE(weights), YOLOE(weights)
        self.prompt = {"det": None, "trk": None}

    def _set(self, which: str, prompt: str, frame: np.ndarray):
        """Switch the text class. Rebuilding the predictor costs ~seconds, so it is done here with an
        untimed dummy call, not inside a timed detection."""
        model = self.det_model if which == "det" else self.trk_model
        if self.prompt[which] != prompt:
            model.set_classes([prompt], model.get_text_pe([prompt]))
            model.predictor = None
            kw = dict(device=self.device.type, conf=self.conf, retina_masks=True, verbose=False)
            if which == "det":
                model.predict(frame[..., ::-1], **kw)
            else:
                model.track(frame[..., ::-1], persist=True, tracker="bytetrack.yaml", **kw)
            self.prompt[which] = prompt
        return model

    @staticmethod
    def _unpack(r, shape):
        n = len(r.boxes)
        boxes = r.boxes.xyxy.cpu().numpy().astype(np.float32).reshape(-1, 4)
        scores = r.boxes.conf.cpu().numpy().astype(np.float32)
        if r.masks is not None and n:
            masks = r.masks.data.cpu().numpy() > 0.5
            if masks.shape[1:] != shape:  # safety: retina masks should already be full size
                import cv2
                masks = np.stack([cv2.resize(m.astype(np.uint8), shape[::-1]) > 0 for m in masks])
        else:
            masks = np.zeros((0, *shape), bool)
        ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else np.full(n, -1)
        return boxes, scores, masks, ids

    def detect(self, frame: np.ndarray, prompt: str) -> Det:
        model = self._set("det", prompt, frame)
        t0 = time.perf_counter()
        r = model.predict(frame[..., ::-1], device=self.device.type, conf=self.conf, retina_masks=True, verbose=False)[0]
        boxes, scores, masks, _ = self._unpack(r, frame.shape[:2])
        return Det(boxes, scores, masks, time.perf_counter() - t0)

    def track(self, frame: np.ndarray, prompt: str, first: bool):
        """One ByteTrack step. first=True starts fresh tracks. Returns (Det, track ids)."""
        model = self._set("trk", prompt, frame)
        if first:  # forget all tracks from the previous run
            for tr in getattr(model.predictor, "trackers", []) or []:
                tr.reset()
        t0 = time.perf_counter()
        r = model.track(frame[..., ::-1], device=self.device.type, conf=self.conf, retina_masks=True,
                        persist=True, tracker="bytetrack.yaml", verbose=False)[0]
        boxes, scores, masks, ids = self._unpack(r, frame.shape[:2])
        return Det(boxes, scores, masks, time.perf_counter() - t0), ids


class GDinoText:
    """Grounding DINO-tiny. Two Mac fixes: eager attention (the fused attention kernel crashes on
    MPS in torch 2.6) and the multi-scale deformable attention sampling on CPU (faster than on MPS).
    Input at the frames' native 480p instead of the default 800 px short side."""
    name = "gdino"
    MODEL = "IDEA-Research/grounding-dino-tiny"

    def __init__(self, device, box_threshold: float = 0.3, text_threshold: float = 0.25):
        import transformers.models.grounding_dino.modeling_grounding_dino as gd
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        if device.type == "mps" and not getattr(gd.MultiScaleDeformableAttention, "_cpu_patch", False):
            original = gd.MultiScaleDeformableAttention.forward

            def cpu_forward(self_, value, shapes, shapes_list, start_index, locations, weights, im2col_step):
                return original(self_, value.cpu().float(), shapes.cpu(), shapes_list, start_index.cpu(),
                                locations.cpu().float(), weights.cpu().float(), im2col_step).to(value.device)
            gd.MultiScaleDeformableAttention.forward = cpu_forward
            gd.MultiScaleDeformableAttention._cpu_patch = True
        self.device, self.bt, self.tt = device, box_threshold, text_threshold
        self.processor = AutoProcessor.from_pretrained(self.MODEL)
        self.processor.image_processor.size = {"shortest_edge": 480, "longest_edge": 854}
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.MODEL, attn_implementation="eager").to(device).eval()

    def detect(self, frame: np.ndarray, prompt: str) -> Det:
        text = prompt.lower().strip()
        text = text if text.endswith(".") else text + "."
        t0 = time.perf_counter()
        inputs = self.processor(images=Image.fromarray(frame), text=text, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.model(**inputs)
        res = self.processor.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=self.bt, text_threshold=self.tt, target_sizes=[frame.shape[:2]])[0]
        sync(self.device)
        boxes = res["boxes"].cpu().numpy().astype(np.float32).reshape(-1, 4)
        return Det(boxes, res["scores"].cpu().numpy().astype(np.float32), None, time.perf_counter() - t0)


class CropTracker:
    """EdgeTAM on a crop around the last mask's box (box grown by `grow`x, at least `min_side` px),
    resized to the tracker's input size. Falls back to the full frame when the mask is lost."""

    def __init__(self, base: EdgeTamTracker, grow: float = 2.0, min_side: int = 160):
        self.base, self.grow, self.min_side = base, grow, min_side
        self.last = None

    def _window(self, shape):
        h, w = shape
        b = mask_box(self.last) if self.last is not None else None
        if b is None:
            return 0, 0, w, h
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        side = max(self.min_side, self.grow * max(b[2] - b[0], b[3] - b[1]))
        x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        return x0, y0, int(min(w, cx + side / 2)), int(min(h, cy + side / 2))

    def _paste(self, crop_mask, win, shape):
        full = np.zeros(shape, bool)
        x0, y0, x1, y1 = win
        full[y0:y1, x0:x1] = crop_mask
        return full

    def start(self, frame_idx, frame, mask=None, box=None):
        self.last = mask if mask is not None else box_mask(box, frame.shape[:2])
        win = self._window(frame.shape[:2])
        x0, y0, x1, y1 = win
        cm = None if mask is None else mask[y0:y1, x0:x1]
        cb = None if box is None else [box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0]
        m, dt = self.base.start(frame_idx, frame[y0:y1, x0:x1], mask=cm, box=cb)
        self.last = self._paste(m, win, frame.shape[:2])
        return self.last, dt

    def step(self, frame_idx, frame):
        t0 = time.perf_counter()
        win = self._window(frame.shape[:2])
        x0, y0, x1, y1 = win
        m, _ = self.base.step(frame_idx, frame[y0:y1, x0:x1])
        self.last = self._paste(m, win, frame.shape[:2])
        return self.last, time.perf_counter() - t0


def _worker_main(kind: str, conn) -> None:
    """Separate process holding one heavy detector on the GPU. Two processes share the GPU without
    the crashes that two threads cause on MPS, and the contention with the tracker is real."""
    import os
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    from sam3_utils import choose_device
    device = choose_device()
    det = Sam3Text(device) if kind == "sam3" else GDinoText(device)
    conn.send("ready")
    while True:
        msg = conn.recv()
        if msg is None:
            break
        frame, prompt = msg
        with torch.inference_mode():
            conn.send(det.detect(frame, prompt))


class RemoteDetector:
    """detect() = synchronous call; submit()/done()/get() = background call while the tracker runs."""

    def __init__(self, kind: str):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.name, self.busy = kind, False
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker_main, args=(kind, child), daemon=True)
        self.proc.start()
        if self.conn.recv() != "ready":
            raise RuntimeError(f"{kind} worker failed to start")

    def submit(self, frame: np.ndarray, prompt: str) -> None:
        assert not self.busy
        self.conn.send((frame, prompt))
        self.busy = True

    def done(self) -> bool:
        return self.conn.poll()

    def get(self) -> Det:
        d = self.conn.recv()
        self.busy = False
        return d

    def detect(self, frame: np.ndarray, prompt: str) -> Det:
        self.submit(frame, prompt)
        return self.get()

    def close(self) -> None:
        if self.busy:
            self.get()
        self.conn.send(None)
        self.proc.join(timeout=30)
