"""Depth for the live 3D wrap, off the tracking thread.

``AsyncDepth`` runs one depth request at a time on its own thread: the tracking thread
``submit``s a frame (refused while one is in flight) and ``poll``s finished results on a
later frame, so it never waits for the model. ``predict`` is the blocking form, for the
Find frame. Two backends:

- ``InProcessDepth(name)``: the model lives on ``AsyncDepth``'s thread (loaded there, so
  only that thread drives it). For offline replays (``bench_grow.py``).
- ``ChildDepth(client)``: the model lives in a child process (``models_proc.py``). The live
  server uses this: torch on the GPU from two threads of one process is not safe, and a
  model holding the GIL would stall the tracking thread.

The default model is DepthPro2-S: metric depth and the focal length in ~0.11 s on an M4
Pro (Depth Pro: ~3.4 s; Depth Anything V2 Small: ~0.05 s but relative and no focal).
"""
from __future__ import annotations

import threading
import time
from typing import Any, Callable


class AsyncDepth:
    """One depth request at a time, on a thread of its own.

    ``backend`` has ``load()`` and ``predict(frame) -> DepthResult``; both are called on
    this object's thread only. ``submit(key, frame)`` returns False while busy;
    ``poll()`` returns the finished ``(key, result, ms)`` (result may be an Exception).
    """

    def __init__(self, backend):
        self.backend = backend
        self.name = getattr(backend, "name", "depth")
        self.ready = threading.Event()
        self.load_error: BaseException | None = None
        self.load_s = float("nan")
        self._cv = threading.Condition()
        self._job: tuple[Any, Any] | None = None
        self._done: list[tuple[Any, Any, float]] = []
        self._sync: dict[int, tuple[threading.Event, list]] = {}
        self._busy = False
        self._closed = False
        self._thread = threading.Thread(target=self._run, name=f"depth-{self.name}", daemon=True)
        self._thread.start()

    @property
    def busy(self) -> bool:
        with self._cv:
            return self._busy

    def submit(self, key, frame) -> bool:
        with self._cv:
            if self._busy or not self.ready.is_set() or self.load_error is not None:
                return False
            self._busy, self._job = True, (key, frame)
            self._cv.notify()
            return True

    def poll(self) -> list[tuple[Any, Any, float]]:
        with self._cv:
            done, self._done = self._done, []
        return done

    def predict(self, frame, timeout: float | None = 60.0):
        """Blocking: waits for the model to load and for any request in flight."""
        if not self.ready.wait(timeout):
            raise TimeoutError(f"{self.name} did not load in {timeout} s")
        if self.load_error is not None:
            raise RuntimeError(f"{self.name} failed to load: {self.load_error}")
        ev, box = threading.Event(), []
        with self._cv:
            while self._busy:
                self._cv.wait()
            key = ("__sync__", id(ev))
            self._sync[id(ev)] = (ev, box)
            self._busy, self._job = True, (key, frame)
            self._cv.notify_all()
        if not ev.wait(timeout):
            raise TimeoutError(f"{self.name} predict took over {timeout} s")
        if isinstance(box[0], BaseException):
            raise box[0]
        return box[0]

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    def _run(self) -> None:
        t0 = time.perf_counter()
        try:
            self.backend.load()
        except BaseException as e:  # noqa: BLE001 - reported through load_error
            self.load_error = e
        self.load_s = time.perf_counter() - t0
        self.ready.set()
        if self.load_error is not None:
            return
        while True:
            with self._cv:
                while self._job is None and not self._closed:
                    self._cv.wait()
                if self._closed:
                    return
                key, frame = self._job
                self._job = None
            t = time.perf_counter()
            try:
                result = self.backend.predict(frame)
            except BaseException as e:  # noqa: BLE001 - handed to the caller
                result = e
            ms = (time.perf_counter() - t) * 1e3
            with self._cv:
                self._busy = False
                if isinstance(key, tuple) and key and key[0] == "__sync__":
                    ev, box = self._sync.pop(key[1])
                    box.append(result)
                    ev.set()
                else:
                    self._done.append((key, result, ms))
                self._cv.notify_all()


class InProcessDepth:
    """``wrap3d.depth.DepthModel`` loaded and run on the calling (AsyncDepth) thread."""

    def __init__(self, name: str = "depthpro2_s", device: str | None = None):
        self.name, self.device, self.model = name, device, None

    def load(self) -> None:
        import numpy as np
        import torch
        from wrap3d.depth import DepthModel
        device = self.device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = DepthModel.load(self.name, device=device)
        # the first MPS call at each input size compiles kernels (~0.4-0.8 s): pay it now, at
        # the camera's 640x480 (and the 16:9 640x360), not on the first Find
        for hw in ((480, 640), (360, 640)):
            self.model.predict(np.full(hw + (3,), 127, np.uint8))

    def predict(self, frame):
        return self.model.predict(frame)


class ChildDepth:
    """Depth model in the models child process (``models_proc.ModelProcess``)."""

    def __init__(self, process, name: str = "depthpro2_s"):
        self.process, self.name = process, name

    def load(self) -> None:
        """The child loads (and warms up) its model as soon as it starts; wait for that."""
        self.process.ready.wait()
        if self.process.error:
            raise RuntimeError(self.process.error)

    def predict(self, frame):
        return self.process.call("depth", frame)


def make_async(backend_factory: Callable[[], Any]) -> AsyncDepth:
    return AsyncDepth(backend_factory())
