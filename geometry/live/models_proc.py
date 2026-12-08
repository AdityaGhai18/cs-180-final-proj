"""SAM 3 and the depth models in their own process, for the live demo.

Run in the server's process, SAM 3's image encoder froze the textured view: some step of
it waits for the GPU while holding Python's GIL, so the thread that tracks and textures
frames stalled for the whole ~1.2 s encode (measured: a numpy loop in another thread saw a
1.15 s gap). Lock-on could live with that, but depthfit runs SAM 3 on every surface
update. In a separate process the server's threads never wait on the models' GIL.

``ModelProcess`` starts this file as a child process and calls it over a local socket:
``call("encode", frame, depth_name)`` and so on (see ``Models``). Calls are synchronous
and must come from one thread at a time (the engine's models thread). SAM 3 image
embeddings stay in the child; the engine holds them by id.
"""
from __future__ import annotations

import atexit
import os
import subprocess
import sys
import time
import traceback
from multiprocessing.connection import Client, Listener
from pathlib import Path

import numpy as np

KEEP_ENCODINGS = 3           # image embeddings kept in the child (newest first)


class ModelProcess:
    """Client side: start the child, then ``call(name, *args)``."""

    def __init__(self, device: str | None = None):
        key = os.urandom(16)
        self._listener = Listener(("127.0.0.1", 0), authkey=key)
        port = self._listener.address[1]
        env = dict(os.environ, LIVE_MODELS_KEY=key.hex())
        self._proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                       str(port), device or ""], env=env)
        self._conn = self._listener.accept()
        atexit.register(self.close)

    def call(self, name: str, *args):
        self._conn.send((name, args))
        ok, value = self._conn.recv()
        if not ok:
            raise RuntimeError(value)
        return value

    def close(self) -> None:
        if self._proc.poll() is None:
            self._proc.terminate()


class Models:
    """Child side: each public method is one call."""

    def __init__(self, device: str):
        import torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.sam3 = None
        self.depth: dict[str, object] = {}
        self.encodings: dict[int, tuple] = {}
        self._next_id = 0

    def load(self, depth_name: str) -> str:
        import torch
        from methods import Sam3Detector
        self.sam3 = Sam3Detector(torch.device(self.device))
        self.load_depth(depth_name)
        # first calls on MPS are 2-3x slower (kernel compilation); pay that at startup
        import cv2
        dummy = np.full((360, 640, 3), 128, np.uint8)
        cv2.circle(dummy, (320, 180), 80, (200, 60, 60), -1)
        enc = self.encode(dummy, depth_name)
        self.decode(enc["id"], "a red circle")
        return self.device

    def load_depth(self, name: str) -> None:
        if name not in self.depth:
            from wrap3d.depth import DepthModel
            self.depth[name] = DepthModel.load(name, device=self.device)

    def encode(self, frame: np.ndarray, depth_name: str) -> dict:
        """SAM 3 image embedding (kept here, returned as an id) and depth for ``frame``."""
        import torch
        from PIL import Image
        model, proc = self.sam3.model, self.sam3.processor
        t0 = time.perf_counter()
        inp = proc(images=Image.fromarray(frame), return_tensors="pt")
        dtype = next(model.parameters()).dtype
        with torch.inference_mode():
            vision = model.vision_encoder(inp["pixel_values"].to(self.device, dtype=dtype))
        self._sync()
        t1 = time.perf_counter()
        self.load_depth(depth_name)
        depth = self.depth[depth_name].predict(frame)
        t2 = time.perf_counter()
        self._next_id += 1
        self.encodings[self._next_id] = (vision, inp["original_sizes"].tolist(), frame.shape[:2])
        for old in sorted(self.encodings)[:-KEEP_ENCODINGS]:
            del self.encodings[old]
        return {"id": self._next_id, "depth": depth,
                "encode_ms": (t1 - t0) * 1e3, "depth_ms": (t2 - t1) * 1e3}

    def decode(self, enc_id: int, prompt: str):
        """SAM 3's text + mask decoder on a kept embedding: (masks, scores, ms)."""
        import torch
        if enc_id not in self.encodings:
            raise KeyError(f"image embedding {enc_id} was dropped; encode the frame again")
        vision, sizes, shape = self.encodings[enc_id]
        model, proc = self.sam3.model, self.sam3.processor
        t0 = time.perf_counter()
        txt = proc(text=prompt, return_tensors="pt")
        with torch.inference_mode():
            out = model(vision_embeds=vision,
                        input_ids=txt["input_ids"].to(self.device),
                        attention_mask=txt["attention_mask"].to(self.device))
        r = proc.post_process_instance_segmentation(out, threshold=0.5, mask_threshold=0.5,
                                                    target_sizes=sizes)[0]
        masks = r["masks"].cpu().numpy().astype(bool).reshape(-1, *shape)
        return masks, r["scores"].float().cpu().numpy(), (time.perf_counter() - t0) * 1e3

    def _sync(self) -> None:
        """Wait for queued GPU work, so the timings say which step took the time."""
        import torch
        if self.device == "mps":
            torch.mps.synchronize()
        elif self.device.startswith("cuda"):
            torch.cuda.synchronize()


def main() -> None:
    port, device = int(sys.argv[1]), sys.argv[2]
    conn = Client(("127.0.0.1", port), authkey=bytes.fromhex(os.environ["LIVE_MODELS_KEY"]))
    geometry = Path(__file__).resolve().parents[1]
    for p in (geometry, geometry.parent / "realtime_tracking",
              geometry.parent / "realtime_tracking" / "tracking"):
        sys.path.insert(0, str(p))
    models = Models(device)
    while True:
        try:
            name, args = conn.recv()
        except (EOFError, ConnectionError):
            return                  # the server exited
        try:
            if name.startswith("_"):
                raise AttributeError(name)
            conn.send((True, getattr(models, name)(*args)))
        except Exception as e:  # noqa: BLE001 - sent back to the caller
            traceback.print_exc()
            conn.send((False, f"{type(e).__name__}: {e}"))


if __name__ == "__main__":
    main()
