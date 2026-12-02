"""Memory (plan, Metric definitions, "Further metrics"; Experiment 9)."""
from __future__ import annotations

import sys
import threading

import psutil

_MB = 1024 * 1024


def _mps_driver_mb() -> float | None:
    """Current MPS driver allocation in MB; None when torch is not loaded or has no MPS."""
    torch = sys.modules.get("torch")  # never import torch just to measure
    try:
        if torch is None or not torch.backends.mps.is_available():
            return None
        return torch.mps.driver_allocated_memory() / _MB
    except Exception:
        return None


class MemoryMonitor:
    """Samples process RSS and MPS driver memory while active; keeps the peaks.

    ``peak_mps_driver_mb`` stays ``None`` (with ``mps_available`` False) when no MPS
    reading was ever possible, so an absent measurement is never reported as 0.
    Always sampled once on entry and once on exit, so short runs still get a reading.
    """

    def __init__(self, interval_s: float = 0.1):
        self.interval_s = interval_s
        self.peak_rss_mb: float | None = None
        self.peak_mps_driver_mb: float | None = None
        self._process = psutil.Process()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        rss = self._process.memory_info().rss / _MB
        self.peak_rss_mb = rss if self.peak_rss_mb is None else max(self.peak_rss_mb, rss)
        mps = _mps_driver_mb()
        if mps is not None:
            self.peak_mps_driver_mb = (mps if self.peak_mps_driver_mb is None
                                       else max(self.peak_mps_driver_mb, mps))

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample()

    def start(self) -> "MemoryMonitor":
        if self._thread is None:
            self._sample()
            self._thread = threading.Thread(target=self._loop, name="memory-monitor", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        """Idempotent; safe to call from error paths."""
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._thread = None
            self._sample()

    def __enter__(self) -> "MemoryMonitor":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def result(self) -> dict:
        return {"peak_rss_mb": self.peak_rss_mb, "peak_mps_driver_mb": self.peak_mps_driver_mb,
                "mps_available": self.peak_mps_driver_mb is not None}
