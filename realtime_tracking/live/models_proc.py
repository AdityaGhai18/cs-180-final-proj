"""SAM 3 / EfficientSAM3 and the depth model, each in a child process of its own.

Why child processes:
- **Boot in parallel.** The server starts both children at launch and loads EdgeTAM itself
  meanwhile, so the wait is the slowest model, not the sum (each child also warms its
  model up: the first MPS call compiles kernels and is 2-3x slower).
- **No stalls.** Torch on the GPU from two threads of one process is not safe, and a model
  that holds Python's GIL while it waits for the GPU (SAM 3's image encoder does) would
  freeze the tracking thread. Depth for surface growth now runs while tracking continues.

``ModelProcess(role, arg)`` starts ``python models_proc.py <port> <role> <arg>``; the child
connects back over a local authenticated socket, loads, and reports ``ready``. Calls are
``call(name, *args)``, synchronous, one at a time per process (a lock serializes them).

Roles: ``detector`` (arg: ``sam3`` | ``efficientsam3``) with ``detect(frame, prompt)`` and, for
SAM 3, ``encode(frame) -> {id}`` + ``decode(id, prompt)`` (the last two encodings are kept);
``depth`` (arg: a ``wrap3d.depth`` model name, e.g. ``depthpro2_s``) with ``depth(frame)``.
"""
from __future__ import annotations

import atexit
import os
import subprocess
import sys
import threading
import time
import traceback
from multiprocessing.connection import Client, Listener
from pathlib import Path

HERE = Path(__file__).resolve().parent


class ModelProcess:
    """Parent side. ``ready`` is set when the child has loaded (or failed: see ``error``)."""

    def __init__(self, role: str, arg: str):
        self.role, self.arg = role, arg
        self.ready = threading.Event()
        self.error: str | None = None
        self.info: dict = {}
        self._lock = threading.Lock()
        self.started = time.perf_counter()
        key = os.urandom(16)
        self._listener = Listener(("127.0.0.1", 0), authkey=key)
        env = dict(os.environ, LIVE_MODELS_KEY=key.hex())
        self._proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                       str(self._listener.address[1]), role, arg], env=env)
        self._conn = None
        atexit.register(self.close)
        threading.Thread(target=self._wait_ready, name=f"{role}-ready", daemon=True).start()

    def _wait_ready(self) -> None:
        try:
            self._conn = self._listener.accept()
            ok, value = self._conn.recv()
            if ok:
                self.info = value
            else:
                self.error = value
        except Exception as e:  # noqa: BLE001 - the child died before reporting
            self.error = f"{type(e).__name__}: {e}"
        self.info["load_s"] = round(time.perf_counter() - self.started, 2)
        self.ready.set()

    def call(self, name: str, *args):
        if not self.ready.wait(300):
            raise TimeoutError(f"{self.role} model did not load")
        if self.error:
            raise RuntimeError(f"{self.role} model failed to load: {self.error}")
        with self._lock:
            self._conn.send((name, args))
            ok, value = self._conn.recv()
        if not ok:
            raise RuntimeError(value)
        return value

    def close(self) -> None:
        if self._proc.poll() is None:
            self._proc.terminate()


# ----------------------------------------------------------------------------- child side

class Detector:
    def __init__(self, name: str):
        import numpy as np
        import torch
        from sam3_utils import choose_device
        self.device = choose_device()
        if name == "efficientsam3":
            from efficient_sam3 import EfficientSam3Detector
            self.model = EfficientSam3Detector(self.device)
            self.name = "EfficientSAM3"
        else:
            from tracking.methods import Sam3Detector
            self.model = Sam3Detector(self.device)
            self.name = "SAM 3"
        frame = np.zeros((480, 640, 3), np.uint8)
        frame[160:320, 240:400] = 200
        with torch.inference_mode():
            self.model.detect(frame, "square")  # first MPS call compiles kernels

        self.encodings: dict[int, tuple] = {}
        self._next = 0
        if self.name == "SAM 3":  # warm the split path too
            self.decode(self.encode(frame)["id"], "square")

    def info(self) -> dict:
        return {"name": self.name, "device": str(self.device), "split": self.name == "SAM 3"}

    def detect(self, frame, prompt: str):
        import torch
        with torch.inference_mode():
            return self.model.detect(frame, prompt)

    # SAM 3 split in two, so the server can encode frames while it waits for Find and then
    # only run the text + mask decoder (~0.2-0.4 s) on the newest encoded frame
    def encode(self, frame) -> dict:
        import torch
        from PIL import Image
        model, proc = self.model.model, self.model.processor
        t0 = time.perf_counter()
        inp = proc(images=Image.fromarray(frame), return_tensors="pt")
        dtype = next(model.parameters()).dtype
        with torch.inference_mode():
            vision = model.vision_encoder(inp["pixel_values"].to(self.device, dtype=dtype))
        self._sync()
        self._next += 1
        self.encodings[self._next] = (vision, inp["original_sizes"].tolist(), frame.shape[:2])
        for old in sorted(self.encodings)[:-2]:
            del self.encodings[old]
        return {"id": self._next, "ms": (time.perf_counter() - t0) * 1e3}

    def decode(self, enc_id: int, prompt: str):
        """(masks N x H x W, scores N, seconds) on a kept encoding, like ``detect``."""
        import torch
        vision, sizes, shape = self.encodings[enc_id]
        model, proc = self.model.model, self.model.processor
        t0 = time.perf_counter()
        txt = proc(text=prompt, return_tensors="pt")
        with torch.inference_mode():
            out = model(vision_embeds=vision, input_ids=txt["input_ids"].to(self.device),
                        attention_mask=txt["attention_mask"].to(self.device))
        r = proc.post_process_instance_segmentation(out, threshold=0.5, mask_threshold=0.5,
                                                    target_sizes=sizes)[0]
        masks = r["masks"].cpu().numpy().astype(bool).reshape(-1, *shape)
        return masks, r["scores"].float().cpu().numpy(), time.perf_counter() - t0

    def _sync(self) -> None:
        import torch
        if self.device.type == "mps":
            torch.mps.synchronize()


class Depth:
    def __init__(self, name: str):
        sys.path.insert(0, str(HERE.parents[1] / "geometry"))
        from depth_service import InProcessDepth
        self.backend = InProcessDepth(name)
        self.backend.load()
        self.name = name

    def info(self) -> dict:
        m = self.backend.model
        return {"name": self.name, "model_id": m.model_id, "device": str(m.device)}

    def depth(self, frame):
        return self.backend.predict(frame)


def main() -> None:
    port, role, arg = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    for p in (HERE.parents[1] / "geometry", HERE.parent, HERE):
        sys.path.insert(0, str(p))
    conn = Client(("127.0.0.1", port), authkey=bytes.fromhex(os.environ["LIVE_MODELS_KEY"]))
    t0 = time.perf_counter()
    try:
        models = Detector(arg) if role == "detector" else Depth(arg)
        conn.send((True, {**models.info(), "child_load_s": round(time.perf_counter() - t0, 2)}))
    except Exception as e:  # noqa: BLE001 - reported to the parent
        traceback.print_exc()
        conn.send((False, f"{type(e).__name__}: {e}"))
        return
    while True:
        try:
            name, args = conn.recv()
        except (EOFError, ConnectionError):
            return  # the server exited
        try:
            if name.startswith("_") or name not in ("detect", "encode", "decode", "depth", "info"):
                raise AttributeError(name)
            conn.send((True, getattr(models, name)(*args)))
        except Exception as e:  # noqa: BLE001 - sent back to the caller
            traceback.print_exc()
            conn.send((False, f"{type(e).__name__}: {e}"))


if __name__ == "__main__":
    main()
