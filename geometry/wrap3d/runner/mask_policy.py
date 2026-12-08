"""Experiment 8 mask policies (spec 8.8, task F2): where each frame's mask comes from.

A policy replaces ``clip.input_masks`` in ``run_offline`` / ``run_realtime``
(``mask_policy=``; the run's ``RunConfig.mask_source`` must be ``POLICY_MASK_SOURCE``).
The runner protocol, per run (``run_realtime``: per repeat):

1. ``mask0 = policy.start(clip)``: resets the policy and calls live SAM 3 on frame 0
   (all four modes). The prompt and the instance choice are the A8 mask cache's
   (``cache_sam3_rule``, ``wrap3d.data.masks.select_sam3_instance``): the DAVIS, TMT
   and POT prompts must equal the cache's (else ``ValueError``); clips with no cache
   rule (synthetic) use ``sam3.prompt``, labelled ``prompt_source: "explicit"``. The
   instance is the one with the highest IoU to ``clip.masks[iou_ref][0]`` (``"gt"``,
   or the corner quad for TMT/POT), labelled ``"max IoU to <iou_ref> frame 0"``, else
   the highest score (``"max score"``). That ground-truth mask is used for this pick
   only, exactly as the cache uses it, and never reaches the method. ``mask0`` is the
   ``InitData`` mask and frame 0's given mask (``SegEveryFrame``: EdgeTAM's ``start``
   output, below). Startup calls are added to ``startup_ms`` by the runners and logged
   in ``summary()["frame0"]``, not in frame 0's ``sync_ms``.
2. ``policy.attach(method, worker)``: the run's ``WorkerAdapter`` (``method.worker``).
   Every mode ``reserve``s ``"segmentation"`` (harmless for modes that submit none), so
   a method's ``poll`` can never consume a segmentation result submitted in this run;
   only the policy ``take``s them.
3. Per frame ``t``, inside the runner's timed region: the runner first ``prefetch``es
   released jobs; ``mask = policy.mask_for(t, frame, method)``;
   ``out = method.update(frame, mask, timestamp)``;
   ``record = policy.on_result(t, frame, out)`` (an extension of the brief's
   ``on_result(result)``: it needs the frame index, the frame for job submission and the
   method output). ``on_result`` appends the policy's events to ``out.events`` and returns
   the per-frame record the runner logs as ``segmentation``.

Released late masks are integrated in ``mask_for`` (``method.integrate_late_mask``),
before ``update(t)``, in increasing source frame. They never touch an output already
returned (no back-fill): the shown mask of frame ``t`` is fixed when ``update(t)``
returns. A mask whose IoU with the silhouette is >= 0.5 (given at ``update`` or late)
becomes the "last good mask" (initially the frame-0 mask).

Modes:

- ``SegEveryFrame(seg, sam3)``: layer 1's mode B, wrapping ``pnp`` (ruling Q40):
  ``start`` runs SAM 3, then EdgeTAM ``start(0, frame0, sam3_mask)``, and returns
  EdgeTAM's start mask as ``mask0`` (the ``InitData`` mask and ``update(0)``'s mask, as
  in the A8 cache); then ``step`` every frame, each mask given synchronously and shown.
- ``SilhouetteOnly(sam3)``: ``None`` after frame 0; a lost method never recovers.
- ``SilhouettePlusN(n, seg, sam3)``: on the first processed frame at or after each
  multiple of ``n`` (frames n, 2n, ... offline) a ``"segmentation"`` job runs
  ``seg.segment(k, frame_k, prompt_mask=silhouette_k)`` (a fresh one-frame prompted
  session). If one is still pending the call is skipped and logged
  (``seg_job_skipped_pending@t``). Re-initialization (``needs_reinit``, at once; or lost,
  at the next scheduled call, which it replaces): EdgeTAM prompted with the last good
  mask on the current frame, synchronously, ``reinit_source: edgetam_last_good``.
- ``SilhouettePlusTriggered(seg, sam3, frame0_sam3=None)``: a job (as above) when
  ``n_inliers < 25``, the reprojection error rises (``reproj_rising``, window 10, rise
  0.75: Experiment 5's frozen ``FROZEN_TRIGGER_PARAMETERS``), ``edge_chamfer_px >
  method.tau_edge``, or the IoU at the last segmentation < 0.8; launches >= 5 frames
  apart (Experiment 5's ``min_gap``) and at most one pending. Re-initialization
  (``needs_reinit`` or the previous frame lost): SAM 3 on the current frame, the instance
  chosen by overlap with the last good mask; with ``sam3=None`` (SAM 3 out of the live
  loop, spec 10) EdgeTAM prompted with the last good mask, logged ``reinit_source:
  edgetam_last_good``. Attempts (successful or failed, for either cause) are at least
  ``min_gap`` = 5 frames apart (ruling Q39); a blocked one is logged
  ``reinit_skipped:min_gap@t`` and the method stays as it is. ``frame0_sam3`` (default
  ``sam3``) is the frame-0 model; one of them is required.

Frame counts: trigger history windows (``reproj_rising``'s 10 entries), launch and
re-init gaps and plus_N schedules count source frame indices of processed frames; under
``run_realtime``'s frame skipping the history window spans more clip frames than its
entry count, and a scheduled call falls on the first processed frame at or after it.

Re-initialization calls ``method.reinitialize(frame, mask, clip timestamp)`` and then
returns ``mask`` from ``mask_for``, so ``update(t)`` runs on the same frame with that
mask: the shown mask of a re-initialized frame is the re-initialization mask (given, not
back-filled). The SAM 3 re-init pick is the layer-1 rule (max IoU to the reference);
no instance (``reinit_failed:sam3@t``) or zero overlap with the last good mask
(``reinit_failed:sam3_no_overlap@t``) fails the attempt, never falling back silently;
a best IoU below ``WEAK_PICK_IOU`` (0.5, the frame-0 rule's) is logged
``reinit_weak_pick:sam3@t`` and used.

Stale late masks, two guards. (1) The adapter (``WorkerAdapter.stale``): jobs carry
``worker.generation``; every successful re-init calls ``worker.bump_generation()``, a
lost output calls ``worker.mark_lost(t)`` and the next non-lost one ``clear_lost()``
(which also bumps the generation), so a mask from before a re-init or a loss is
discarded at ``prefetch`` (event ``async_discarded:<reason>``) and reaches the policy
only through ``take``'s ``discarded`` (``seg_job_discarded@k``). Moving the adapter's
generation is safe because the policies that do it require maskless methods with late
masks (``pnp_maskless``), which, like ``pnp``, submit no jobs of their own. (2) The
method's own generation and supersession checks in ``integrate_late_mask``, surfaced as
``late_mask_discarded:<reason>@k``.

Every live model call (SAM 3 frame 0 and re-init, EdgeTAM start/step, re-init and
``"segmentation"`` jobs) holds one process-wide ``DEVICE_LOCK``: the models share one MPS
device and PyTorch's MPS backend is not thread-safe (two threads committing command buffers
abort the process: ``Scheduled handler provided after commit call``). A synchronous call
waits for a running job (real contention, inside the timed region). The wait is recorded as
``lock_wait_ms`` per sync call, per frame and per late mask, and in the frame-0 record
(``lock_wait_ms``, plus ``edgetam_start_lock_wait_ms`` for ``seg_every_frame``). Caveat: under ``ThreadWorker`` the job's time is
counted in ``job_ms`` and the foreground wait for it in ``update_ms`` too, so a budget
summing both counts the overlap twice; subtract ``lock_wait_ms`` to separate it.

Events (on ``out.events``): ``seg_job@k``, ``seg_job_skipped_pending@t``,
``seg_job_skipped_worker_busy@t``, ``async_integrated:segmentation@k`` (spec 6.8
naming, so ``update_discontinuity`` counts integration frames),
``late_mask_discarded:<reason>@k``, ``late_mask_error@k``, ``seg_job_discarded@k``,
``reinit_source:<source>``, ``reinit_failed:sam3@t``, ``reinit_failed:sam3_no_overlap@t``,
``reinit_weak_pick:sam3@t``, ``reinit_skipped:min_gap@t``.
"""
from __future__ import annotations

import threading
import time
from collections import Counter
from typing import Protocol

import numpy as np

from ..async_worker import Job, WorkerAdapter
from ..data.clip import Clip
from ..data.davis_targets import DAVIS_TARGETS
from ..data.masks import QUAD_REF, WEAK_PICK_IOU, select_sam3_instance
from ..data.pot280 import POT_PROMPT
from ..data.tmt import TMT_CLIPS
from ..methods.base import WrapOutput
from ..methods.maskless import REINIT_IOU, mask_iou
from ..methods.schedules import FROZEN_TRIGGER_PARAMETERS
from ..metrics.reprojection import reproj_rising
from ..segmentation import LiveEdgeTam, LiveSam3

POLICY_MASK_SOURCE = "mask_policy"
SEGMENTATION = "segmentation"
TRIGGER_IOU = 0.8
TRIGGER = {key: FROZEN_TRIGGER_PARAMETERS[key]
           for key in ("min_inliers", "reproj_rise", "window", "min_gap")}
EDGETAM_LAST_GOOD = "edgetam_last_good"
LATE_MASK_KEYS = ("integrated", "stale_generation", "superseded", "too_old", "errors")
# One lock for every live SAM 3 / EdgeTAM call in the process (sync or job, any policy):
# the models are loaded once and share one device, so it cannot be per policy.
DEVICE_LOCK = threading.Lock()
MODEL_LOCK = "DEVICE_LOCK: every SAM 3 and EdgeTAM call (sync and jobs), process-wide"


def locked_call(fn, *args):
    """``fn(*args)`` under ``DEVICE_LOCK``: ``(result, lock_wait_ms)``."""
    requested = time.perf_counter()
    with DEVICE_LOCK:
        wait_ms = (time.perf_counter() - requested) * 1e3
        return fn(*args), wait_ms


class MaskPolicy(Protocol):
    name: str

    def run_params(self) -> dict: ...

    def start(self, clip: Clip) -> np.ndarray: ...

    def attach(self, method, worker: WorkerAdapter) -> None: ...

    def mask_for(self, t: int, frame: np.ndarray, method_state) -> np.ndarray | None: ...

    def on_result(self, t: int, frame: np.ndarray, out: WrapOutput) -> dict: ...

    def summary(self) -> dict: ...


def cache_sam3_rule(clip: Clip) -> dict:
    """The A8 mask cache's SAM 3 prompt and instance-selection reference for ``clip``
    (``scripts/cache_masks.py``): ``{"prompt", "prompt_source", "iou_ref"}``; ``prompt``
    is None for datasets the cache has no rule for."""
    meta = clip.meta
    dataset, sequence = meta.get("dataset"), meta.get("sequence")
    if dataset == "davis2017":
        prompts = dict(DAVIS_TARGETS.get(sequence, []))
        instance = meta.get("target_instance")
        if instance not in prompts:
            raise ValueError(f"{clip.id}: no DAVIS_TARGETS prompt for {sequence!r} "
                             f"instance {instance!r}")
        return {"prompt": prompts[instance], "prompt_source": "DAVIS_TARGETS", "iou_ref": "gt"}
    if dataset == "tmt":
        if sequence not in TMT_CLIPS:
            raise ValueError(f"{clip.id}: no TMT_CLIPS prompt for {sequence!r}")
        return {"prompt": TMT_CLIPS[sequence][1], "prompt_source": "TMT_CLIPS",
                "iou_ref": QUAD_REF}
    if dataset == "pot280":
        return {"prompt": POT_PROMPT, "prompt_source": "POT_PROMPT", "iou_ref": QUAD_REF}
    return {"prompt": None, "prompt_source": None, "iou_ref": "gt"}


def frame0_sam3(clip: Clip, sam3: LiveSam3) -> tuple[np.ndarray, dict]:
    """Frame-0 SAM 3 mask chosen by the mask cache's rule, and its labelled record."""
    rule = cache_sam3_rule(clip)
    if rule["prompt"] is not None and sam3.prompt != rule["prompt"]:
        raise ValueError(f"{clip.id}: SAM 3 prompt {sam3.prompt!r} differs from the mask "
                         f"cache rule's {rule['prompt']!r} ({rule['prompt_source']})")
    (instances, scores, ms), wait_ms = locked_call(sam3.detect, clip.frame(0))
    pick, choice = select_sam3_instance(clip, instances, scores, sam3.prompt, rule["iou_ref"])
    return np.array(instances[pick], bool), {
        "prompt": sam3.prompt, "prompt_source": rule["prompt_source"] or "explicit",
        "iou_ref": rule["iou_ref"], "device": sam3.device, **choice, "ms": float(ms),
        "lock_wait_ms": float(wait_ms)}


def _finite(value) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return value


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    """IoU, 0 (not NaN) when both are empty."""
    iou = mask_iou(a, b)
    return 0.0 if not np.isfinite(iou) else iou


class _Policy:
    """Shared state and bookkeeping; subclasses implement ``_mask_for`` / ``_on_result``."""

    name = mode = ""
    uses_late_masks = True        # needs integrate_late_mask / reinitialize on the method

    def __init__(self, sam3_frame0: LiveSam3, edgetam: LiveEdgeTam | None):
        if sam3_frame0 is None:
            raise ValueError(f"{type(self).__name__}: frame 0 needs a SAM 3 model")
        self._sam3_frame0 = sam3_frame0
        self._edgetam = edgetam
        self._clip: Clip | None = None
        self._worker: WorkerAdapter | None = None
        self._frame0: dict | None = None

    # --- provenance -----------------------------------------------------------------

    def _params(self) -> dict:
        return {}

    def run_params(self) -> dict:
        models = {"sam3_frame0": {"prompt": self._sam3_frame0.prompt,
                                  "device": self._sam3_frame0.device}}
        if self._edgetam is not None:
            models["edgetam"] = {"device": self._edgetam.device}
        return {"name": self.name, "mode": self.mode, **self._params(),
                "reinit_iou": REINIT_IOU, "models": models, "model_lock": MODEL_LOCK}

    def summary(self) -> dict:
        """Call counts and bookkeeping; ``jobs`` satisfies
        ``submitted == completed + discarded + pending_at_end``."""
        return {"frame0": self._frame0,
                "calls": {model: dict(self._calls[model]) for model in ("sam3", "edgetam")},
                "sync_ms_total": self._sync_ms_total,
                "lock_wait_ms_total": self._lock_wait_ms_total,
                "jobs": {**self._jobs, "pending_at_end": len(self._outstanding)},
                "late_masks": dict(self._late),
                "reinits": dict(self._reinits), "reinit_failures": self._reinit_failures,
                "reinit_skipped_min_gap": self._reinit_skipped}

    # --- run protocol ---------------------------------------------------------------

    def start(self, clip: Clip) -> np.ndarray:
        self._clip = clip
        self._worker = None
        self._calls = {"sam3": {"sync": 0, "job": 0}, "edgetam": {"sync": 0, "job": 0}}
        self._sync_ms_total = 0.0
        self._lock_wait_ms_total = 0.0
        self._jobs = {"submitted": 0, "completed": 0, "discarded": 0, "skipped_pending": 0,
                      "skipped_worker_busy": 0}
        self._late = {key: 0 for key in LATE_MASK_KEYS}
        self._reinits: Counter = Counter()
        self._reinit_failures = 0
        self._reinit_skipped = 0
        self._outstanding: set[int] = set()
        self._lost = False
        self._iou_last_seg = float("nan")
        self._given: np.ndarray | None = None
        self._rec: dict = {}
        self._reset()
        mask0, record = frame0_sam3(clip, self._sam3_frame0)
        self._calls["sam3"]["sync"] += 1
        self._frame0 = record
        self._mask0 = mask0
        self._last_good = mask0
        return mask0.copy()

    def _reset(self) -> None:
        pass

    def attach(self, method, worker: WorkerAdapter) -> None:
        if self._clip is None:
            raise RuntimeError("attach() needs start() first")
        if self.uses_late_masks:
            missing = [a for a in ("integrate_late_mask", "reinitialize", "needs_reinit")
                       if not hasattr(method, a)]
            if missing or not getattr(method, "supports_maskless", False):
                raise ValueError(f"{self.name} needs a maskless method with "
                                 f"integrate_late_mask/reinitialize (e.g. pnp_maskless); "
                                 f"{getattr(method, 'name', method)!r} lacks {missing or 'supports_maskless'}")
        self._worker = worker
        # Reserved in every mode, including those that submit no segmentation jobs, so no
        # method polling this adapter can ever consume a segmentation result.
        worker.reserve(SEGMENTATION)

    def mask_for(self, t: int, frame: np.ndarray, method_state) -> np.ndarray | None:
        if self._worker is None:
            raise RuntimeError("mask_for() needs attach() first")
        started = time.perf_counter()
        self._rec = {"given_mask": False, "sync_ms": 0.0, "lock_wait_ms": 0.0,
                     "sync_calls": [], "late_masks": [], "jobs_discarded": [],
                     "job_submitted": None, "job_skipped": None, "trigger_reasons": [],
                     "reinit": None, "reinit_skipped": None}
        self._events: list[str] = []
        mask = self._mask_for(int(t), frame, method_state)
        self._given = None if mask is None else np.asarray(mask, bool)
        self._rec["given_mask"] = mask is not None
        self._policy_ms = (time.perf_counter() - started) * 1e3
        return self._given

    def on_result(self, t: int, frame: np.ndarray, out: WrapOutput) -> dict:
        started = time.perf_counter()
        if self._given is not None:
            iou = _finite(out.diagnostics.get("silhouette_iou_last"))
            if np.isfinite(iou):
                self._iou_last_seg = iou
                if iou >= REINIT_IOU:
                    self._last_good = self._given
        if self.uses_late_masks:
            # Before any submission this frame, so a job from a recovery frame carries the
            # generation that clear_lost() moves to.
            if out.lost:
                self._worker.mark_lost(int(t))
            else:
                self._worker.clear_lost()
        self._on_result(int(t), frame, out)
        self._lost = bool(out.lost)
        out.events.extend(self._events)
        rec = self._rec
        rec["events"] = list(self._events)
        calls = rec["sync_calls"]
        rec["sync_ms"] = float(sum(c["ms"] for c in calls if c["ms"] is not None))
        rec["lock_wait_ms"] = float(sum(c["lock_wait_ms"] for c in calls))
        self._sync_ms_total += rec["sync_ms"]
        self._lock_wait_ms_total += rec["lock_wait_ms"]
        rec["policy_ms"] = self._policy_ms + (time.perf_counter() - started) * 1e3
        self._given = None
        return rec

    def _mask_for(self, t: int, frame: np.ndarray, method) -> np.ndarray | None:
        raise NotImplementedError

    def _on_result(self, t: int, frame: np.ndarray, out: WrapOutput) -> None:
        pass

    # --- helpers ----------------------------------------------------------------------

    def _sync_call(self, model: str, purpose: str, t: int, ms: float | None,
                   lock_wait_ms: float = 0.0) -> None:
        self._calls[model]["sync"] += 1
        self._rec["sync_calls"].append({"model": model, "purpose": purpose, "frame": int(t),
                                        "ms": None if ms is None else float(ms),
                                        "lock_wait_ms": float(lock_wait_ms)})

    def _edgetam_call(self, fn, *args):
        """``fn(*args)`` under ``DEVICE_LOCK``: ``(mask, model_ms, lock_wait_ms)``."""
        (mask, ms), wait_ms = locked_call(fn, *args)
        return mask, ms, wait_ms

    def _integrate_released(self, t: int, method) -> None:
        """Integrate the released segmentation masks in increasing source frame."""
        ready, discarded = self._worker.take(SEGMENTATION)
        for result in discarded:          # stale at the adapter (async_discarded:<reason>)
            k = result.job.src_frame
            self._outstanding.discard(k)
            self._jobs["discarded"] += 1
            self._rec["jobs_discarded"].append(k)
            self._events.append(f"seg_job_discarded@{k}")
        for result in sorted(ready, key=lambda r: r.job.src_frame):
            k = result.job.src_frame
            self._outstanding.discard(k)
            self._jobs["completed"] += 1
            entry = {"k": k, "released_frame": result.released_frame, "job_ms": result.ms}
            self._rec["late_masks"].append(entry)
            if result.error:
                entry.update(skipped=True, reason="error", error=result.error)
                self._late["errors"] += 1
                self._events.append(f"late_mask_error@{k}")
                continue
            mask_k, model_ms, wait_ms = result.value
            summary = method.integrate_late_mask(k, mask_k)
            entry.update(model_ms=model_ms, lock_wait_ms=wait_ms, **{key: summary.get(key) for key in (
                "iou", "skipped", "stale", "reason", "n_tracks_dropped", "n_occluded_points",
                "needs_reinit")})
            if "iou_stale_generation" in summary:
                entry["iou_stale_generation"] = summary["iou_stale_generation"]
            if summary["skipped"]:
                self._late[summary["reason"]] += 1
                self._events.append(f"late_mask_discarded:{summary['reason']}@{k}")
                continue
            self._late["integrated"] += 1
            self._events.append(f"async_integrated:{SEGMENTATION}@{k}")
            self._iou_last_seg = _finite(summary["iou"])
            if self._iou_last_seg >= REINIT_IOU:
                self._last_good = np.asarray(mask_k, bool)

    def _reinit_sam3(self) -> LiveSam3 | None:
        return None

    def _reinit_failed(self, record: dict, event: str, why: str) -> None:
        record["failed"] = why
        self._reinit_failures += 1
        self._events.append(event)

    def _reinitialize(self, t: int, frame: np.ndarray, method, reason: str) -> np.ndarray | None:
        """Segment frame ``t`` (SAM 3 by overlap with the last good mask, else EdgeTAM
        prompted with it) and re-initialize the method there; returns the mask to give,
        or None when the attempt failed (the method is left as it is)."""
        sam3 = self._reinit_sam3()
        record = {"reason": reason, "frame": int(t)}
        self._rec["reinit"] = record
        if sam3 is not None:
            record["source"] = "sam3"
            requested = time.perf_counter()
            try:
                (instances, _, ms), wait_ms = locked_call(sam3.detect, frame)
            except RuntimeError as exc:          # SAM 3 found no instance
                # the lock wait is not separable here; the whole elapsed time is the call's
                self._sync_call("sam3", "reinit", t, (time.perf_counter() - requested) * 1e3)
                self._reinit_failed(record, f"reinit_failed:sam3@{t}", str(exc))
                return None
            self._sync_call("sam3", "reinit", t, ms, wait_ms)
            # layer 1's pick with a reference: the highest IoU to the last good mask
            ious = [_overlap(m, self._last_good) for m in instances]
            pick = int(np.argmax(ious))
            record.update(sam3_instances=len(instances), picked=pick, pick_iou=ious[pick],
                          weak_pick=ious[pick] < WEAK_PICK_IOU)
            if ious[pick] == 0:
                self._reinit_failed(record, f"reinit_failed:sam3_no_overlap@{t}",
                                    "no SAM 3 instance overlaps the last good mask")
                return None
            if record["weak_pick"]:
                self._events.append(f"reinit_weak_pick:sam3@{t}")
            mask = instances[pick]
        else:
            record["source"] = EDGETAM_LAST_GOOD
            mask, ms, wait_ms = self._edgetam_call(self._edgetam.segment, t, frame,
                                                   self._last_good)
            self._sync_call("edgetam", "reinit", t, ms, wait_ms)
        mask = np.asarray(mask, bool)
        info = method.reinitialize(frame, mask, float(self._clip.timestamps[t]))
        record.update(ms=float(ms), iou_to_last_good=mask_iou(mask, self._last_good),
                      generation=info.get("generation"), n_features=info.get("n_features"),
                      adapter_generation=self._worker.bump_generation())
        self._reinits[record["source"]] += 1
        self._events.append(f"reinit_source:{record['source']}")
        return mask

    def _submit(self, t: int, frame: np.ndarray, out: WrapOutput) -> bool:
        """Submit a ``"segmentation"`` job prompted by frame ``t``'s silhouette."""
        if self._outstanding:
            self._rec["job_skipped"] = "pending"
            self._jobs["skipped_pending"] += 1
            self._events.append(f"seg_job_skipped_pending@{t}")
            return False
        k = int(t)
        frame_k = np.array(frame, copy=True)
        prompt = np.array(out.silhouette, bool, copy=True)
        job = Job(SEGMENTATION, k, float(self._clip.timestamps[k]),
                  None if out.pose is None else np.array(out.pose, float, copy=True),
                  self._worker.generation,
                  lambda: self._edgetam_call(self._edgetam.segment, k, frame_k, prompt))
        if not self._worker.submit(job):
            self._rec["job_skipped"] = "worker_busy"
            self._jobs["skipped_worker_busy"] += 1
            self._events.append(f"seg_job_skipped_worker_busy@{t}")
            return False
        self._outstanding.add(k)
        self._calls["edgetam"]["job"] += 1
        self._jobs["submitted"] += 1
        self._rec["job_submitted"] = k
        self._events.append(f"seg_job@{k}")
        return True


class SilhouetteOnly(_Policy):
    """Frame-0 SAM 3 only; ``None`` after frame 0."""

    name = mode = "silhouette_only"

    def __init__(self, sam3: LiveSam3):
        super().__init__(sam3, None)

    def _mask_for(self, t, frame, method):
        return self._mask0 if t == 0 else None


class SegEveryFrame(_Policy):
    """Layer 1's mode B: EdgeTAM ``start`` on frame 0 with SAM 3's mask, then ``step``."""

    name = mode = "seg_every_frame"
    uses_late_masks = False

    def __init__(self, seg: LiveEdgeTam, sam3: LiveSam3):
        super().__init__(sam3, seg)

    def start(self, clip: Clip) -> np.ndarray:
        """SAM 3 on frame 0, then EdgeTAM ``start`` prompted with it (ruling Q40): EdgeTAM's
        start mask is ``mask0``, as in the A8 cache; both calls are startup work."""
        sam3_mask = super().start(clip)
        (mask, ms), wait_ms = locked_call(self._edgetam.start, 0, clip.frame(0), sam3_mask)
        self._calls["edgetam"]["sync"] += 1
        self._frame0["edgetam_start_ms"] = float(ms)
        self._frame0["edgetam_start_lock_wait_ms"] = float(wait_ms)
        self._mask0 = np.asarray(mask, bool)
        return self._mask0.copy()

    def _mask_for(self, t, frame, method):
        if t == 0:
            return self._mask0              # the start() output; no second start
        mask, ms, wait_ms = self._edgetam_call(self._edgetam.step, t, frame)
        self._sync_call("edgetam", "step", t, ms, wait_ms)
        return mask


class SilhouettePlusN(_Policy):
    """A ``"segmentation"`` job every ``n`` frames, integrated on arrival."""

    mode = "silhouette_plus_N"

    def __init__(self, n: int, seg: LiveEdgeTam, sam3: LiveSam3):
        if isinstance(n, bool) or int(n) != n or n < 1:
            raise ValueError("n must be a positive integer")
        super().__init__(sam3, seg)
        self.n = int(n)
        self.name = f"silhouette_plus_{self.n}"

    def _params(self) -> dict:
        return {"n": self.n, "reinit_model": EDGETAM_LAST_GOOD}

    def _reset(self) -> None:
        self._next_call = self.n

    def _advance(self, t: int) -> None:
        self._next_call = (t // self.n + 1) * self.n

    def _mask_for(self, t, frame, method):
        if t == 0:
            return self._mask0
        self._integrate_released(t, method)
        if method.needs_reinit:
            return self._reinitialize(t, frame, method, "needs_reinit")
        if self._lost and t >= self._next_call:
            self._advance(t)            # the scheduled call becomes the re-initialization
            return self._reinitialize(t, frame, method, "lost")
        return None

    def _on_result(self, t, frame, out):
        if t == 0 or t < self._next_call:
            return
        self._advance(t)
        if self._rec["reinit"] is not None:
            self._rec["job_skipped"] = "reinit"
        elif out.lost or out.silhouette is None:
            self._rec["job_skipped"] = "lost"
        else:
            self._submit(t, frame, out)


class SilhouettePlusTriggered(_Policy):
    """A ``"segmentation"`` job when tracking quality or mask agreement degrades."""

    name = mode = "silhouette_plus_triggered"

    def __init__(self, seg: LiveEdgeTam, sam3: LiveSam3 | None, *,
                 frame0_sam3: LiveSam3 | None = None):
        frame0 = frame0_sam3 if frame0_sam3 is not None else sam3
        if frame0 is None:
            raise ValueError("SilhouettePlusTriggered needs sam3 or frame0_sam3 for frame 0")
        super().__init__(frame0, seg)
        self._sam3 = sam3
        self._tau_edge: float | None = None

    def _params(self) -> dict:
        return {"trigger": {**TRIGGER, "iou": TRIGGER_IOU, "tau_edge": self._tau_edge,
                            "source": "FROZEN_TRIGGER_PARAMETERS (Exp 5) + spec 8.8"},
                "reinit_min_gap": TRIGGER["min_gap"],
                "reinit_model": ("sam3" if self._sam3 is not None
                                 else f"{EDGETAM_LAST_GOOD} (sam3 is None, spec 10)")}

    def run_params(self) -> dict:
        params = super().run_params()
        if self._sam3 is not None:
            params["models"]["sam3_reinit"] = {"prompt": self._sam3.prompt,
                                               "device": self._sam3.device}
        return params

    def attach(self, method, worker):
        super().attach(method, worker)
        tau_edge = getattr(method, "tau_edge", None)
        if not isinstance(tau_edge, (int, float)) or not np.isfinite(tau_edge):
            raise ValueError(f"{self.name}: the method exposes no finite tau_edge")
        self._tau_edge = float(tau_edge)

    def _reset(self) -> None:
        self._last_launch: int | None = None
        self._last_reinit_attempt: int | None = None
        self._reproj_history: list[float] = []

    def _reinit_sam3(self):
        return self._sam3

    def _mask_for(self, t, frame, method):
        if t == 0:
            return self._mask0
        self._integrate_released(t, method)
        reason = "needs_reinit" if method.needs_reinit else "lost" if self._lost else None
        if reason is None:
            return None
        last = self._last_reinit_attempt
        if last is not None and t - last < TRIGGER["min_gap"]:      # ruling Q39
            self._rec["reinit_skipped"] = {"reason": reason, "last_attempt": last}
            self._reinit_skipped += 1
            self._events.append(f"reinit_skipped:min_gap@{t}")
            return None
        self._last_reinit_attempt = t
        return self._reinitialize(t, frame, method, reason)

    def _reasons(self, diag: dict) -> list[str]:
        reasons = []
        n_inliers = _finite(diag.get("n_inliers"))
        if not n_inliers >= TRIGGER["min_inliers"]:
            reasons.append("n_inliers")
        if reproj_rising(self._reproj_history, TRIGGER["window"], TRIGGER["reproj_rise"]):
            reasons.append("reproj_rising")
        if _finite(diag.get("edge_chamfer_px")) > self._tau_edge:
            reasons.append("edge_chamfer")
        if self._iou_last_seg < TRIGGER_IOU:
            reasons.append("seg_iou")
        return reasons

    def _on_result(self, t, frame, out):
        self._reproj_history.append(_finite(out.diagnostics.get("reproj_median_px")))
        if t == 0:
            return
        reasons = self._reasons(out.diagnostics)
        self._rec["trigger_reasons"] = reasons
        if not reasons:
            return
        if self._last_launch is not None and t - self._last_launch < TRIGGER["min_gap"]:
            self._rec["job_skipped"] = "min_gap"
        elif out.lost or out.silhouette is None:
            self._rec["job_skipped"] = "lost"
        elif self._submit(t, frame, out):
            self._last_launch = t
