"""Live texture wrapping for the webcam demo.

One ``Engine`` holds the whole live session:

- **Lock-on** (``lock``): SAM 3 finds the object the text prompt names, DepthPro2 (or
  the original Depth Pro) gives its depth and the camera focal length, and a
  ``MemoryMethod("anchor0")`` tracker (Exp 3's PnP plus Exp 5's relocalization against the
  lock-on view) builds the mesh. SAM 3's image encoder (~1.2 s) and the depth model need no
  prompt, so while the page waits for a lock-on they run continuously in the background on
  the newest frame; pressing Lock on then only runs SAM 3's text + mask decoder (~0.2 s)
  and the mesh build (~0.3 s) on that pre-encoded frame (at most ``PRE_MAX_AGE_S`` old).
  The focal length is the running median of the per-frame estimates.
- **Surface growth** (tracker ``depthfit``, the default): Exp 12's ``depthfit2_fixed_5``.
  Every few frames a background job takes the current frame, runs SAM 3 (the object's
  outline) and the depth model on it, fits that depth's scale and shift to the mesh at the
  tracked pose, and meshes the object pixels the model does not cover yet (see
  ``LiveDepthFit``). Each job takes ~1.7 s; tracking keeps going meanwhile.
- **Per frame** (``process``): LK point tracking + PnP give the pose, the GPU renderer
  draws the mesh (``wrap3d.gl``), and the GPU shader textures, shades and composites it.
  The tracker's mask is the model's own outline from the previous frame, dilated
  (Exp 8's "rendered mask" idea), so no segmentation runs per frame. When tracking is
  lost the whole frame is searched for the lock-on view.

Two one-thread executors keep the GPU users apart:

- ``self._gl``: all OpenGL work (a GL context belongs to the thread that made it), i.e.
  ``process`` and the tracker's initialization; the web server calls ``submit``.
- ``self._torch``: all model calls. The models (SAM 3, the depth model) run in a child
  process (``models_proc.py``): in this process SAM 3's encoder held the GIL while
  waiting for the GPU and froze the textured view for ~1.2 s. This thread sends one call
  at a time (PyTorch's MPS backend is not safe to drive from two threads at once either).
"""
from __future__ import annotations

import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

GEOMETRY = Path(__file__).resolve().parents[1]
REPO = GEOMETRY.parent
for p in (Path(__file__).resolve().parent, GEOMETRY, REPO / "realtime_tracking",
          REPO / "realtime_tracking" / "tracking"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from models_proc import ModelProcess  # noqa: E402
from wrap3d.camera import Intrinsics  # noqa: E402
from wrap3d.gl import gl_shade_and_composite  # noqa: E402
from wrap3d.methods.base import InitData  # noqa: E402
from wrap3d.async_worker import ThreadWorker  # noqa: E402
from wrap3d.methods.depthfit import DepthFitMemoryMethod  # noqa: E402
from wrap3d.methods.memory import MemoryMethod  # noqa: E402
from wrap3d.texture import Placement, checkerboard, numbered_grid  # noqa: E402

log = logging.getLogger("live")
MASK_DILATE_PX = 25          # how far the object may move between frames and stay tracked
LOST_FULL_FRAME_AFTER = 3    # lost frames before relocalization searches the whole frame


def _pick(masks: np.ndarray, point, strict: bool = False) -> int | None:
    """Index of the best-scoring mask covering ``point`` (normalized x, y); else 0
    (or None when ``strict``). ``masks`` are sorted by score."""
    if point is None:
        return None if strict else 0
    h, w = masks.shape[1:]
    x, y = min(int(point[0] * w), w - 1), min(int(point[1] * h), h - 1)
    inside = [i for i, m in enumerate(masks) if m[y, x]]
    return inside[0] if inside else (None if strict else 0)


class LiveDepthFit(DepthFitMemoryMethod):
    """Exp 12's ``depthfit2_fixed_5`` fed by live models instead of a clip's cache.

    Offline, an update job reads DA-V2 depth for its frame from the clip cache and uses
    the clip's SAM 3 mask. Live, ``live_inputs(frame, mask)`` runs on the models thread and
    returns the object’s SAM 3 mask on that frame (the instance that best overlaps the
    tracked region) and the selected depth model's depth. The live per-frame mask is the
    dilated previous outline, so without this the extension would mesh the background
    ring around the object. Depthfit refits each update depth's scale and shift against
    the mesh, so metric DepthPro2 depth needs no frame-0 alignment.
    """

    def __init__(self, live_inputs, **kw):
        super().__init__("fixed_5", seam=True, **kw)
        self._live_inputs = live_inputs
        self._job_depth: dict[int, object] = {}
        self.job_ms: dict = {}

    def initialize(self, init: InitData) -> None:
        init.frame_depth = lambda source, t: self._job_depth.pop(t)
        super().initialize(init)

    def _build_depth_keyframe(self, frame_index, frame, mask, pose, mesh_snapshot):
        t0 = time.perf_counter()
        mask, depth = self._live_inputs(frame, mask)
        self._job_depth[frame_index] = depth
        t1 = time.perf_counter()
        result = super()._build_depth_keyframe(frame_index, frame, mask, pose, mesh_snapshot)
        self.job_ms = {"models": (t1 - t0) * 1e3, "fit_mesh": (time.perf_counter() - t1) * 1e3}
        return result


class _FrameCounter(dict):
    """``InitData._frame_indices`` stand-in: live timestamps are frame numbers."""

    def __getitem__(self, key):
        return int(key)


def load_textures() -> dict[str, np.ndarray]:
    tex = {"numbered grid": numbered_grid(), "checkerboard": checkerboard()}
    peel = REPO / "data" / "textures" / "procedural_orange_peel.png"
    if peel.exists():
        tex["orange peel"] = cv2.cvtColor(cv2.imread(str(peel)), cv2.COLOR_BGR2RGB)
    return tex


DEPTH_MODELS = {                    # depth source name -> label shown in the page
    "depthpro2_b": "DepthPro2-B (~0.15 s)",
    "depthpro2_s": "DepthPro2-S (~0.1 s)",
    "depthpro": "Depth Pro (original, ~3.5 s)",
}
DEFAULT_DEPTH = "depthpro2_b"
PRE_MAX_AGE_S = 1.5          # a background-encoded frame older than this is not used to lock on
ACTIVE_CLIENT_S = 2.0        # pre-encode only while frames arrive this recently
N_FOCAL = 15                 # focal estimates kept for the running median
TRACKERS = {
    "depthfit": "Grow the surface (Exp 12 depthfit2)",
    "anchor0": "Lock-on surface only (Exp 5 anchor0)",
}
DEFAULT_TRACKER = "depthfit"
UPDATE_MIN_IOU = 0.3         # an update's SAM 3 mask must overlap the tracked region this much


@dataclass
class Settings:
    texture: str = "numbered grid"
    scale: float = 1.0           # texture tile size multiplier
    show_points: bool = False    # draw tracked feature points
    opacity: float = 1.0         # 1 = texture only, lower blends the original pixels back
    depth_model: str = DEFAULT_DEPTH
    tracker: str = DEFAULT_TRACKER   # used from the next lock-on


@dataclass
class Status:
    state: str = "loading"       # loading | ready | locking | tracking | lost | error
    message: str = "Loading SAM 3 and DepthPro2…"
    prompt: str = ""
    n_candidates: int = 0
    candidate: int = 0
    timings: dict = field(default_factory=dict)
    lock_timings: dict = field(default_factory=dict)
    n_points: int = 0
    n_inliers: int = 0
    focal_px: float = 0.0
    depth_models: dict = field(default_factory=lambda: dict(DEPTH_MODELS))
    trackers: dict = field(default_factory=lambda: dict(TRACKERS))
    tracker: str = ""            # tracker of the current lock-on
    surface: dict = field(default_factory=dict)   # depthfit: faces, extensions, last update

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass
class _Encoded:
    """One frame with its SAM 3 image embedding and depth (no prompt needed for either)."""
    t: float                     # time.monotonic() when the frame arrived
    frame: np.ndarray
    vision: int                  # id of the SAM 3 image embedding kept in the model process
    depth: object                # DepthResult
    depth_name: str
    encode_ms: float
    depth_ms: float


class Engine:
    def __init__(self, device: str | None = None):
        self.status = Status()
        self.settings = Settings()
        self.textures = load_textures()
        self._gl = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gl")
        self._torch = ThreadPoolExecutor(max_workers=1, thread_name_prefix="models")
        self._lock = threading.Lock()
        self._models: ModelProcess | None = None
        self._depth: set[str] = set()      # depth models loaded in the model process
        self._method: MemoryMethod | None = None
        self._last_valid: np.ndarray | None = None
        self._lost_run = 0
        self._frame_no = 0
        self._last_frame: np.ndarray | None = None
        self._last_frame_t = 0.0
        self._pre: _Encoded | None = None
        self._focals: list[float] = []
        self._focal_shape: tuple[int, int] | None = None
        self._lock_data: dict | None = None
        self._device = device
        self._torch.submit(self._load_models)

    # --- models (all on the models thread) ---------------------------------------

    @property
    def ready(self) -> bool:
        return self._models is not None and self.settings.depth_model in self._depth

    def _load_models(self) -> None:
        try:
            t = time.perf_counter()
            models = ModelProcess(self._device)
            name = self.settings.depth_model
            device = models.call("load", name)      # SAM 3 + depth model, warmed up
            self._depth.add(name)
            self._models = models
            log.info("models loaded on %s and warmed up in %.1f s", device,
                     time.perf_counter() - t)
            self._set(state="ready", message="Type what to wrap, hold the object still, "
                                             "then press Lock on.")
        except Exception as e:  # noqa: BLE001 - shown to the user
            log.exception("model loading failed")
            self._set(state="error", message=f"Model loading failed: {type(e).__name__}: {e}")
            return
        self._torch.submit(self._pre_encode_tick)

    def _load_depth(self, name: str) -> None:
        if name not in self._depth:
            self._models.call("load_depth", name)
            self._depth.add(name)

    def _encode(self, frame: np.ndarray, t: float) -> _Encoded:
        """SAM 3 image embedding + depth of ``frame`` (models thread only)."""
        name = self.settings.depth_model
        r = self._models.call("encode", frame, name)
        self._depth.add(name)
        self._note_focal(frame.shape[:2], r["depth"].focal_px)
        return _Encoded(t, frame, r["id"], r["depth"], name, r["encode_ms"], r["depth_ms"])

    def _decode(self, enc: _Encoded, prompt: str) -> tuple[np.ndarray, np.ndarray, float]:
        """SAM 3's text + mask decoder on an encoded frame: (masks, scores, ms)."""
        return self._models.call("decode", enc.vision, prompt)

    def _note_focal(self, shape, focal) -> None:
        """Running median of per-frame focal estimates: one webcam keeps one focal length."""
        if focal is None or not np.isfinite(focal) or focal <= 0:
            return
        if shape != self._focal_shape:
            self._focals, self._focal_shape = [], shape
        self._focals = (self._focals + [float(focal)])[-N_FOCAL:]
        self.status.focal_px = float(np.median(self._focals))

    def _pre_encode_tick(self) -> None:
        """Keep the newest frame encoded while waiting for a lock-on, so it costs ~0.2 s."""
        try:
            frame, t = self._last_frame, self._last_frame_t
            idle = (self.status.state != "ready" or frame is None
                    or time.monotonic() - t > ACTIVE_CLIENT_S
                    or (self._pre is not None and self._pre.t == t)
                    or self.settings.depth_model not in self._depth)
            if idle:
                time.sleep(0.05)
            else:
                self._pre = self._encode(frame, t)
        except Exception:  # noqa: BLE001 - keep the loop alive; lock-on reports its own errors
            log.exception("background encode failed")
            time.sleep(0.5)
        self._torch.submit(self._pre_encode_tick)

    def set_tracker(self, name: str) -> str | None:
        if name not in TRACKERS:
            return f"Unknown tracker {name!r}."
        self.settings.tracker = name
        return None

    def set_depth_model(self, name: str) -> str | None:
        if name not in DEPTH_MODELS:
            return f"Unknown depth model {name!r}."
        if name == self.settings.depth_model:
            return None
        self.settings.depth_model = name
        self._pre = None
        if name not in self._depth:
            prev = self.status.message
            self._set(message=f"Loading {DEPTH_MODELS[name]}…")

            def load():
                try:
                    self._load_depth(name)
                    self._set(message=prev)
                except Exception as e:  # noqa: BLE001 - shown to the user
                    log.exception("depth model load failed")
                    self._set(message=f"Could not load {name}: {type(e).__name__}: {e}")
            self._torch.submit(load)
        return None

    def _set(self, **kw) -> None:
        with self._lock:
            for k, v in kw.items():
                setattr(self.status, k, v)

    # --- lock-on ------------------------------------------------------------------

    def lock(self, prompt: str, point: tuple[float, float] | None = None) -> str | None:
        """Start lock-on; returns an error message or None."""
        if not self.ready:
            return "Models are still loading."
        if self._last_frame is None:
            return "No camera frame yet."
        prompt = prompt.strip()
        if not prompt:
            return "Type what to wrap first."
        with self._lock:                    # check-and-set, so two clicks start one lock-on
            if self.status.state == "locking":
                return "Already locking on."
            self.status.state, self.status.prompt = "locking", prompt
            self.status.message = f"Finding “{prompt}”… hold still"
        self._torch.submit(self._lock_worker, prompt, point, time.monotonic())
        return None

    def _lock_worker(self, prompt: str, point, pressed: float) -> None:
        """On the models thread, so it runs right after any background encode in flight."""
        try:
            started = time.monotonic()
            pre = self._pre
            reused = (pre is not None and started - pre.t <= PRE_MAX_AGE_S
                      and pre.depth_name == self.settings.depth_model)
            enc = pre if reused else self._encode(self._last_frame, self._last_frame_t)
            masks, scores, decode_ms = self._decode(enc, prompt)
            if len(masks) == 0:
                self._set(state="ready", message=f"SAM 3 found no “{prompt}”. Try another "
                                                 "short noun phrase (e.g. “a mug”).")
                return
            order = np.argsort(-scores)
            masks, scores = masks[order], scores[order]
            pick = _pick(masks, point)
            depth = enc.depth
            focal = self.status.focal_px or float(depth.focal_px)
            self._lock_data = dict(
                frame=enc.frame, masks=masks, scores=scores, depth=depth, focal=focal,
                depth_source=enc.depth_name,
                ms={"wait": (started - pressed) * 1e3,
                    "encode": 0.0 if reused else enc.encode_ms,
                    "depth": 0.0 if reused else enc.depth_ms,
                    "decode": decode_ms,
                    "frame_age": (time.monotonic() - enc.t) * 1e3})
            self._gl.submit(self._init_tracker, pick).result()
            self._lock_data["ms"]["total"] = (time.monotonic() - pressed) * 1e3
            self._set(lock_timings=dict(self._lock_data["ms"]))
        except Exception as e:  # noqa: BLE001 - shown to the user
            log.exception("lock-on failed")
            self._set(state="ready", message=f"Lock-on failed: {type(e).__name__}: {e}")

    def select(self, index: int | None = None, point=None) -> str | None:
        """Re-initialize on another SAM 3 instance from the last lock-on (no new inference)."""
        d = self._lock_data
        if d is None:
            return "Lock on first."
        n = len(d["masks"])
        if point is not None:
            index = _pick(d["masks"], point, strict=True)
            if index is None:
                return "None of the matches covers that point."
        if index is None:
            index = (self.status.candidate + 1) % n
        self._gl.submit(self._init_tracker, int(index) % n).result()
        return None

    def _init_tracker(self, pick: int) -> None:
        """Build the mesh and tracker on the GL thread from the stored lock-on data."""
        d = self._lock_data
        frame, mask, depth, f = d["frame"], d["masks"][pick], d["depth"], d["focal"]
        h, w = frame.shape[:2]
        K = Intrinsics(f, f, (w - 1) / 2, (h - 1) / 2, w, h,
                       source=f"estimated:{d['depth_source']}@live-median")
        init = InitData(frame=frame, mask=mask, timestamp=0.0, K=K,
                        placement=Placement.from_mask(mask), depth=depth,
                        clip_id="live", _frame_indices=_FrameCounter())
        t = time.perf_counter()
        self._close_method()
        tracker = self.settings.tracker
        if tracker == "depthfit":
            prompt = self.status.prompt
            method = LiveDepthFit(lambda fr, m: self._torch.submit(
                                      self._update_inputs, fr, m, prompt).result(),
                                  depth_source=d["depth_source"], seed=0)
            method.worker = ThreadWorker(max_pending=1)
        else:
            method = MemoryMethod("anchor0", depth_source=d["depth_source"], seed=0)
        method.initialize(init)
        out = method.update(frame, mask, 0.0)
        self._method = method
        self._frame_no = 0
        self._lost_run = 0
        self._last_valid = out.valid if out.valid.any() else mask
        n = len(d["masks"])
        d["ms"]["mesh"] = (time.perf_counter() - t) * 1e3
        self._surface = {"faces": len(method._mesh.faces), "extensions": 0, "updates": 0,
                         "last": None}
        self._set(state="tracking", candidate=pick, n_candidates=n, tracker=tracker,
                  surface=dict(self._surface) if tracker == "depthfit" else {},
                  message=(f"Tracking “{self.status.prompt}” (match {pick + 1} of {n}, "
                           f"score {d['scores'][pick]:.2f}).")
                  + (" Click the object, or press Next match, if it picked the wrong one."
                     if n > 1 else ""))

    def reset(self) -> None:
        self._gl.submit(self._reset).result()

    def _close_method(self) -> None:
        worker = getattr(self._method, "worker", None)
        if worker is not None:
            worker.close(wait=False)   # a running job finishes; its result is dropped

    def _update_inputs(self, frame: np.ndarray, mask: np.ndarray, prompt: str):
        """For a depthfit update job, on the models thread: (object mask, depth)."""
        enc = self._encode(frame, time.monotonic())
        masks, _, _ = self._decode(enc, prompt)
        if len(masks) == 0:
            raise RuntimeError(f"SAM 3 found no {prompt!r} on the update frame")
        inter = (masks & mask).reshape(len(masks), -1).sum(1)
        union = (masks | mask).reshape(len(masks), -1).sum(1)
        iou = inter / np.maximum(union, 1)
        best = int(np.argmax(iou))
        if iou[best] < UPDATE_MIN_IOU:
            raise RuntimeError(f"no SAM 3 mask overlaps the tracked object (IoU {iou[best]:.2f})")
        return masks[best], enc.depth

    def _reset(self) -> None:
        self._close_method()
        self._method, self._last_valid, self._lock_data = None, None, None
        self._set(state="ready" if self.ready else self.status.state,
                  message="Type what to wrap, hold the object still, then press Lock on.",
                  n_candidates=0, candidate=0, timings={}, n_points=0, n_inliers=0,
                  tracker="", surface={})
        self._pre = None

    # --- per frame ----------------------------------------------------------------

    def _note_surface(self, method: LiveDepthFit, out) -> None:
        sf = self._surface
        for ev in out.events:
            if ev.startswith("async_integrated:"):
                sf["updates"] += 1
            elif ev.startswith("surface_extended:"):
                sf["extensions"] += 1
        last = out.diagnostics.get("last_depth_keyframe")
        if last is not None:
            accepted = any(e.startswith("surface_extended:") for e in out.events)
            sf["last"] = {"fitness": round(float(last.get("fitness", 0.0)), 2),
                          "faces": int(last.get("extension_faces", 0)),
                          "accepted": accepted,
                          **{k: round(v) for k, v in method.job_ms.items()}}
        sf["faces"] = len(method._mesh.faces)
        self._set(surface=dict(sf))

    def submit(self, frame: np.ndarray) -> np.ndarray:
        return self._gl.submit(self._process, frame).result()

    def _process(self, frame: np.ndarray) -> np.ndarray:
        self._last_frame, self._last_frame_t = frame, time.monotonic()
        method = self._method
        if method is None or self.status.state not in ("tracking", "lost"):
            return frame
        if frame.shape[:2] != (method._K.height, method._K.width):
            self._reset()
            self._set(message="Camera size changed; lock on again.")
            return frame
        t0 = time.perf_counter()
        self._frame_no += 1
        if self._lost_run >= LOST_FULL_FRAME_AFTER or self._last_valid is None:
            mask = np.ones(frame.shape[:2], bool)
        else:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * MASK_DILATE_PX + 1,) * 2)
            mask = cv2.dilate(self._last_valid.astype(np.uint8), k).astype(bool)
        out = method.update(frame, mask, float(self._frame_no))
        t1 = time.perf_counter()
        diag = out.diagnostics
        if out.lost or not out.valid.any():
            self._lost_run += 1
            self._set(state="lost", message="Lost the object. Bring it back to roughly the "
                                            "lock-on view, or lock on again.",
                      n_points=int(diag.get("n_tracks", 0)), n_inliers=0,
                      timings={"track_ms": (t1 - t0) * 1e3})
            return frame
        if self._lost_run:
            self._set(message=f"Tracking “{self.status.prompt}” again.")
        self._lost_run = 0
        self._last_valid = out.valid
        s = self.settings
        tex = self.textures.get(s.texture)
        if tex is None:
            tex = next(iter(self.textures.values()))
        valid = out.valid
        coord = (out.obj_xyz - out.tile_origin) / (out.tile_world * max(s.scale, 1e-3))
        normals = np.where(valid[..., None], out.normals_obj, 0.0)
        image, _, _ = gl_shade_and_composite(tex, frame, valid, coord, valid, normals)
        if s.opacity < 1.0:
            image = cv2.addWeighted(image, s.opacity, frame, 1.0 - s.opacity, 0.0)
        if s.show_points:
            image = image.copy()
            inl = set(np.asarray(method.inlier_ids).tolist())
            for pid, (x, y) in zip(method.ids, method.pts):
                cv2.circle(image, (int(x), int(y)), 3,
                           (60, 220, 90) if pid in inl else (230, 60, 60), -1, cv2.LINE_AA)
        t2 = time.perf_counter()
        if isinstance(method, LiveDepthFit):
            self._note_surface(method, out)
        tm = diag.get("timings_ms", {})
        self._set(state="tracking", n_points=int(diag.get("n_tracks", 0)),
                  n_inliers=int(diag.get("n_inliers", 0)),
                  timings={"track_ms": tm.get("track", 0.0) + tm.get("pnp", 0.0)
                           + tm.get("refine", 0.0) + tm.get("relocalize", 0.0),
                           "render_ms": tm.get("render", 0.0),
                           "update_ms": (t1 - t0) * 1e3, "texture_ms": (t2 - t1) * 1e3})
        return image
