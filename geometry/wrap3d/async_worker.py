"""Deterministic and real-time workers for expensive method updates."""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Literal, Protocol

import numpy as np


JobKind = Literal["depth_keyframe", "bundle", "segmentation"]


@dataclass
class Job:
    kind: JobKind
    src_frame: int
    src_timestamp: float
    src_pose: np.ndarray | None
    generation: int
    fn: Callable[[], Any]


@dataclass
class JobResult:
    job: Job
    value: Any
    ms: float
    released_frame: int
    error: str | None = None


class Worker(Protocol):
    busy_ms_total: float

    def submit(self, job: Job) -> bool: ...

    def poll(self, now_frame: int) -> list[JobResult]: ...


def _run(job: Job, released_frame: int) -> JobResult:
    started = time.perf_counter()
    try:
        return JobResult(job, job.fn(), (time.perf_counter() - started) * 1000,
                         released_frame)
    except Exception as exc:
        return JobResult(job, None, (time.perf_counter() - started) * 1000,
                         released_frame, f"{type(exc).__name__}: {exc}")


class DeferredWorker:
    """Run jobs immediately but make results available at a deterministic frame."""

    def __init__(self, nominal_ms: dict[str, float] | None = None, fps: float = 30.0,
                 max_pending: int = 1):
        if fps <= 0 or max_pending < 1:
            raise ValueError("fps and max_pending must be positive")
        self.nominal_ms = dict(nominal_ms or {})
        self.fps = float(fps)
        self.max_pending = int(max_pending)
        self._pending: list[tuple[int, int, JobResult]] = []
        self._next_order = 0
        self._busy_ms_total = 0.0
        self._lock = threading.Lock()

    @property
    def busy_ms_total(self) -> float:
        with self._lock:
            return self._busy_ms_total

    def submit(self, job: Job) -> bool:
        with self._lock:
            if len(self._pending) >= self.max_pending:
                return False
            nominal = self.nominal_ms.get(job.kind)
            if nominal is None:
                delay = 5
            else:
                nominal = float(nominal)
                if not math.isfinite(nominal) or nominal < 0:
                    raise ValueError(f"nominal_ms[{job.kind!r}] must be finite and non-negative")
                delay = math.ceil(nominal * self.fps / 1000.0)
            # Hold the lock while running so concurrent submissions cannot pass the capacity check.
            result = _run(job, -1)
            self._busy_ms_total += result.ms
            self._next_order += 1
            self._pending.append((job.src_frame + delay, self._next_order, result))
            return True

    def poll(self, now_frame: int) -> list[JobResult]:
        with self._lock:
            ready = sorted((x for x in self._pending if x[0] <= now_frame),
                           key=lambda x: (x[0], x[1]))
            self._pending = [x for x in self._pending if x[0] > now_frame]
            return [replace(result, released_frame=int(now_frame)) for _, _, result in ready]


class ThreadWorker:
    """Single daemon worker with a bounded queue and one result slot."""

    def __init__(self, max_pending: int = 1):
        if max_pending != 1:
            raise ValueError("ThreadWorker supports max_pending=1")
        self.max_pending = int(max_pending)
        self._condition = threading.Condition()
        self._queued: Job | None = None
        self._running = False
        self._result: JobResult | None = None
        self._closing = False
        self._busy_ms_total = 0.0
        self._thread = threading.Thread(target=self._run_loop, name="wrap3d-worker", daemon=True)
        self._thread.start()

    @property
    def busy_ms_total(self) -> float:
        with self._condition:
            return self._busy_ms_total

    def submit(self, job: Job) -> bool:
        with self._condition:
            occupied = int(self._queued is not None) + int(self._running) + int(self._result is not None)
            if self._closing or occupied >= self.max_pending:
                return False
            self._queued = job
            self._condition.notify_all()
            return True

    def poll(self, now_frame: int) -> list[JobResult]:
        with self._condition:
            if self._result is None:
                return []
            result = replace(self._result, released_frame=int(now_frame))
            self._result = None
            self._condition.notify_all()
            return [result]

    def wait_idle(self, timeout: float | None = None) -> bool:
        """Wait until no job is queued or executing; a completed result may remain unpolled."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while self._queued is not None or self._running:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True

    def close(self, wait: bool = True) -> None:
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        if wait:
            self._thread.join()

    def _run_loop(self) -> None:
        while True:
            with self._condition:
                while self._queued is None and not self._closing:
                    self._condition.wait()
                if self._queued is None and self._closing:
                    return
                job, self._queued = self._queued, None
                self._running = True
            result = _run(job, -1)
            with self._condition:
                self._busy_ms_total += result.ms
                self._result = result
                self._running = False
                self._condition.notify_all()


class InterleavedWorker:
    """Run a pending job between frames on the player thread."""

    def __init__(self, max_pending: int = 1):
        if max_pending < 1:
            raise ValueError("max_pending must be at least one")
        self.max_pending = int(max_pending)
        self._pending: list[Job] = []
        self._busy_ms_total = 0.0

    @property
    def busy_ms_total(self) -> float:
        return self._busy_ms_total

    def submit(self, job: Job) -> bool:
        if len(self._pending) >= self.max_pending:
            return False
        self._pending.append(job)
        return True

    def poll(self, now_frame: int, *, frame_waiting: bool = False) -> list[JobResult]:
        if frame_waiting or not self._pending:
            return []
        job = self._pending.pop(0)
        result = _run(job, int(now_frame))
        self._busy_ms_total += result.ms
        return [result]


def stale(result: JobResult, current_generation: int,
          lost_since: int | None) -> str | None:
    """Explain why a result from an old model generation or pre-loss frame is unusable."""
    if result.job.generation != current_generation:
        return "generation"
    if lost_since is not None and result.job.src_frame < lost_since:
        return "lost"
    return None


class WorkerAdapter:
    """Method-facing worker wrapper that buffers ready results and discards stale ones.

    A job kind can be ``reserve``d for another consumer sharing the run's worker (Experiment
    8's mask policy reserves ``"segmentation"``): ``poll`` then never returns that kind,
    and only ``take(kind)`` does, so a method polling the same adapter cannot consume
    (or lose) the reserved results. Nothing is reserved by default.
    """

    def __init__(self, worker: Worker):
        self.worker = worker
        self.generation = 0
        self.lost_since: int | None = None
        self._ready: list[JobResult] = []
        self._completed: list[JobResult] = []
        self._events: list[str] = []
        self._reserved: set[str] = set()
        self._discarded_reserved: list[JobResult] = []

    @property
    def busy_ms_total(self) -> float:
        return self.worker.busy_ms_total

    @property
    def nominal_ms(self) -> dict[str, float]:
        return dict(getattr(self.worker, "nominal_ms", {}))

    def submit(self, job: Job) -> bool:
        return self.worker.submit(job)

    def bump_generation(self) -> int:
        self.generation += 1
        self.lost_since = None
        return self.generation

    def mark_lost(self, frame: int) -> None:
        if self.lost_since is None:
            self.lost_since = int(frame)

    def clear_lost(self) -> None:
        """Mark tracking recovered and invalidate work started before or during the loss.

        A result may already be buffered when recovery happens. Advancing the generation
        prevents that result from becoming valid again just because ``lost_since`` clears.
        """
        if self.lost_since is not None:
            self.bump_generation()

    def prefetch(self, now_frame: int, *, frame_waiting: bool = False) -> list[JobResult]:
        """Collect ready worker results into a method-facing buffer after stale checks."""
        if isinstance(self.worker, InterleavedWorker):
            results = self.worker.poll(now_frame, frame_waiting=frame_waiting)
        else:
            results = self.worker.poll(now_frame)
        for result in results:
            # This timeline records completed work, including work that is later stale.
            self._completed.append(result)
            if result.error:
                self._events.append(f"async_error:{result.job.kind}")
            reason = stale(result, self.generation, self.lost_since)
            if reason is None:
                self._ready.append(result)
            else:
                self._discard(result, reason)
        return self._revalidate_ready()

    def poll(self, now_frame: int, *, frame_waiting: bool = True) -> list[JobResult]:
        """Ready results of every kind not ``reserve``d; reserved kinds stay buffered."""
        self.prefetch(now_frame, frame_waiting=frame_waiting)
        ready = self._revalidate_ready()
        self._ready = [r for r in ready if r.job.kind in self._reserved]
        return [r for r in ready if r.job.kind not in self._reserved]

    def reserve(self, kind: str) -> None:
        """Keep ``kind``'s results out of ``poll``; collect them with ``take(kind)``."""
        self._reserved.add(str(kind))

    def take(self, kind: str) -> tuple[list[JobResult], list[JobResult]]:
        """``(ready, discarded)`` results of a reserved ``kind``, removed from the buffers.

        Collects nothing new from the worker (``prefetch``/``poll`` do). ``discarded`` are
        the kind's results dropped as stale since the last ``take`` (each also produced an
        ``async_discarded:<reason>`` event), so the consumer can account for its jobs.
        """
        if kind not in self._reserved:
            raise ValueError(f"job kind {kind!r} is not reserved; call reserve({kind!r}) first")
        ready = self._revalidate_ready()
        self._ready = [r for r in ready if r.job.kind != kind]
        discarded = [r for r in self._discarded_reserved if r.job.kind == kind]
        self._discarded_reserved = [r for r in self._discarded_reserved if r.job.kind != kind]
        return [r for r in ready if r.job.kind == kind], discarded

    def _discard(self, result: JobResult, reason: str) -> None:
        self._events.append(f"async_discarded:{reason}")
        if result.job.kind in self._reserved:
            self._discarded_reserved.append(result)

    def _revalidate_ready(self) -> list[JobResult]:
        ready = []
        for result in self._ready:
            reason = stale(result, self.generation, self.lost_since)
            if reason is None:
                ready.append(result)
            else:
                self._discard(result, reason)
        self._ready = ready
        return ready.copy()

    def drain_completed(self) -> list[JobResult]:
        completed, self._completed = self._completed, []
        return completed

    def drain_events(self) -> list[str]:
        events, self._events = self._events, []
        return events

    def close(self, wait: bool = True) -> None:
        close = getattr(self.worker, "close", None)
        if close is not None:
            close(wait=wait)
