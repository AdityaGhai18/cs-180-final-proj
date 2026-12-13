"""Teammates' 3D-shell experiments in the live demo, chosen in the page's Wrap menu:

  exp3   PnPMethod (fixed shell)                                  deena/geometry-wrap-3d
  exp5   MemoryMethod keyframes, triggered (surface memory)        deena/geometry-wrap-3d
  exp12  DepthFitMemoryMethod("fixed_5", seam=True) = depthfit2    aadi/exp12-pnp-depthfit
         (Exp 5 with each new depth frame's scale/offset fitted to the shell, and the seam
         fix so thin strips of new surface along the shell's edge get meshed)

Their code runs unmodified from geometry/wrap3d (Exp 12 is aadi/exp12-pnp-depthfit @ ce7462a,
which builds on deena's branch); this file only supplies what the live stream must.

MemoryMethod("keyframes", schedule="triggered") from wrap3d (branch deena/geometry-wrap-3d):
a 3D shell from Find-frame Depth Pro, tracked with PnP, textured triplanar, and grown in the
background with new depth keyframes when tracking degrades (its frozen trigger parameters).

What the live stream has to supply, which the offline runner gets from a recorded clip:
- frame-0 depth: by default Depth Anything V2 Metric-Indoor Small, already loaded in the server
  (~20-100 ms, so no wait), with focal length from a 60 degree field-of-view guess (their
  decision log: slip was similar with the guess and with Depth Pro's estimate); their code
  takes it as depth_source="dav2_metric". With Depth Pro picked on the page: a separate process
  (~13 s; hold still meanwhile), as their experiments ran;
- depth by frame number for the growth jobs: recent frames are kept, and Depth Anything V2
  Small (relative, on the CPU so it does not share the GPU with EdgeTAM) is aligned to the
  Find-frame Depth Pro once, as the runner's FrameDepthProvider does (inverse-affine fit);
- a background worker: wrap3d's own ThreadWorker.

Offline on car-roundabout it barely helped (coverage at the end 34% -> 36%): it grows only
from surface already seen with depth.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.insert(0, str(HERE.parents[1] / "geometry"))
from wrap3d.async_worker import ThreadWorker, WorkerAdapter  # noqa: E402
from wrap3d.camera import Intrinsics  # noqa: E402
from wrap3d.depth import (ALIGN_ERODE_PX, MODEL_IDS, DepthModel, DepthResult,  # noqa: E402
                          _eroded, apply_inverse_affine, fit_inverse_affine, rescale_depth_to_focal)
from wrap3d.methods import FROZEN_TRIGGER_PARAMETERS, MemoryMethod, PnPMethod  # noqa: E402
from wrap3d.methods.depthfit import DepthFitMemoryMethod  # noqa: E402

VARIANTS = {"exp3": "Exp 3 (fixed shell)", "exp5": "Exp 5 (surface memory)",
            "exp12": "Exp 12 (depth fit + seam fix)"}
from wrap3d.methods.base import InitData  # noqa: E402
from wrap3d.texture import Placement, triplanar  # noqa: E402

TMP = DATA / "live3d_tmp"
KEEP_FRAMES = 90
HFOV_DEG = 60.0


class LiveFrameDepth:
    """``provider(source, t) -> DepthResult`` for live frames, in Find-frame Depth Pro units."""

    def __init__(self, frames: dict, frame0: np.ndarray, mask0: np.ndarray, ref_depth: np.ndarray,
                 ref_focal: float, K: Intrinsics):
        self.frames, self.K, self.ref_focal = frames, K, ref_focal
        self.model = DepthModel.load("dav2_rel_small", device="cpu")
        fast0 = self.model.predict(frame0)
        # same fit as their offline FrameDepthProvider (frame_alignment): mask eroded ALIGN_ERODE_PX
        self.a, self.b = fit_inverse_affine(fast0.depth, ref_depth, _eroded(mask0, ALIGN_ERODE_PX))

    def __call__(self, source: str, t: int) -> DepthResult:
        r = self.model.predict(self.frames[t])
        with np.errstate(invalid="ignore", over="ignore"):
            z = apply_inverse_affine(r.depth, self.a, self.b)
        z = np.where(np.isfinite(z) & (z > 0), z, np.nan).astype(np.float32)
        return DepthResult(depth=rescale_depth_to_focal(z, self.ref_focal, self.K.fx), kind="metric_Z",
                           model_id=r.model_id, focal_px=float(self.K.fx), device=r.device, ms=r.ms)


class LiveExp5:
    """Live wrap interface (as in fast_grow.LiveFastGrow): start(), step() -> RGBA layer or None, status, timings."""

    def __init__(self, depth_fn=None):
        """depth_fn(frame, (h, w)) -> metric depth: fast frame-0 depth; None = Depth Pro subprocess."""
        TMP.mkdir(parents=True, exist_ok=True)
        self.fast_depth_fn = depth_fn  # kept so the page can switch between fast depth and Depth Pro
        self.depth_fn = depth_fn
        self.variant = "exp5"  # set from the page's Wrap menu; applies from the next Find
        self.job = 0
        self.proc = None
        self.reset()

    def reset(self):
        w = getattr(getattr(self, "method", None), "worker", None)
        inner = getattr(w, "worker", w)  # WorkerAdapter keeps the ThreadWorker in .worker
        if inner is not None and hasattr(inner, "close"):
            inner.close(wait=False)
        self.status, self.method, self.started, self.timings = "off", None, None, {}
        self.frames: dict[int, np.ndarray] = {}
        self.indices: dict[float, int] = {}
        self.i = 0

    def use_depth(self, name: str) -> None:
        """'dav2' (Depth Anything V2 Small, fast) or 'depthpro' (Depth Pro, ~13 s); from the next Find."""
        self.depth_fn = None if name == "depthpro" or self.fast_depth_fn is None else self.fast_depth_fn

    def start(self, frame: np.ndarray, mask: np.ndarray) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
        self.reset()
        self.job += 1
        self.frame0, self.mask0 = frame.copy(), mask.copy()
        if self.depth_fn is not None:  # fast path: depth now, shell on the next frame
            h, w = mask.shape
            t0 = time.perf_counter()
            self.depth0 = (np.asarray(self.depth_fn(frame, (h, w)), np.float32),
                           w / 2 / np.tan(np.radians(HFOV_DEG / 2)), "dav2_metric")
            self.timings["depth_ms"] = round((time.perf_counter() - t0) * 1000)
            self.npz = None
        else:
            base = TMP / f"exp5_{self.job}"
            Image.fromarray(frame).save(f"{base}_frame.png")
            self.npz = Path(f"{base}_depth.npz"); self.npz.unlink(missing_ok=True)
            self.proc = subprocess.Popen([sys.executable, str(HERE / "depthpro_cli.py"), f"{base}_frame.png", str(self.npz)])
        self.status, self.started = "building", time.time()

    def step(self, frame: np.ndarray, mask: np.ndarray, texture: np.ndarray | None):
        if self.status == "building":
            if self.npz is not None:  # Depth Pro subprocess
                if self.proc.poll() is None:
                    return None
                if not self.npz.exists():
                    self.status = "failed"; return None
            self._init()
            self.timings["ready_s"] = round(time.time() - self.started, 1)
            self.status = "ready"
        if self.status != "ready" or texture is None or not mask.any():
            return None
        self.i += 1
        t = self.i / 30
        self.frames[self.i] = frame
        self.indices[t] = self.i
        for k in [k for k in self.frames if k < self.i - KEEP_FRAMES and k != 0]:
            del self.frames[k]
        out = self.method.update(frame, mask, t)
        for e in out.events:
            if e.startswith("surface_extended"):
                self.timings["extended"] = self.timings.get("extended", 0) + 1
        self.timings["coverage"] = round(float((out.valid & mask).sum()) / max(int(mask.sum()), 1), 2)
        if out.lost or not out.valid.any():
            self.timings["lost_frames"] = self.timings.get("lost_frames", 0) + 1
            return None
        v = out.valid
        q = (out.obj_xyz[v] - out.tile_origin) / out.tile_world
        n, pad = len(q), (-len(q)) % 1024  # cv2.remap caps each map side at 32767
        qq = np.concatenate([q, np.zeros((pad, 3))]).reshape(-1, 1024, 3)
        nn = np.concatenate([out.normals_obj[v], np.tile([0, 0, 1.0], (pad, 1))]).reshape(-1, 1024, 3)
        layer = np.zeros(frame.shape[:2] + (4,), np.uint8)
        layer[v, :3] = (triplanar(texture, qq, nn).reshape(-1, 3)[:n] * 255).astype(np.uint8)
        layer[v, 3] = 255
        return layer

    def _init(self):
        h, w = self.mask0.shape
        if self.npz is not None:
            z = np.load(self.npz)
            depth, f, src, model_id = z["depth"], float(z["focal_px"]), "depthpro", MODEL_IDS["depthpro"]
        else:
            depth, f, src = self.depth0
            model_id = MODEL_IDS["dav2_metric_indoor_small"]
        K = Intrinsics(fx=f, fy=f, cx=w / 2, cy=h / 2, width=w, height=h, source=src)
        dr = DepthResult(depth=depth, kind="metric_Z", model_id=model_id, focal_px=f, device="mps", ms=0.0)
        self.timings["depth"] = "Depth Pro" if src == "depthpro" else "Depth Anything V2 Small"
        self.frames[0] = self.frame0
        self.indices[0.0] = 0
        provider = None
        if self.variant == "exp3":  # same shell and tracking, never grown
            self.method = PnPMethod(mapping="triplanar", depth_source=src)
        else:
            provider = LiveFrameDepth(self.frames, self.frame0, self.mask0, depth, f, K)
            if self.variant == "exp12":  # as run_exp12.py's depthfit2_fixed_5
                self.method = DepthFitMemoryMethod("fixed_5", seam=True, depth_source=src, seed=0)
            else:
                self.method = MemoryMethod("keyframes", schedule="triggered",
                                           trigger_parameters=dict(FROZEN_TRIGGER_PARAMETERS), depth_source=src)
            # as their runner/realtime.py: ThreadWorker wrapped in WorkerAdapter (lost/recovery bookkeeping)
            self.method.worker = WorkerAdapter(ThreadWorker(max_pending=1))
        self.timings["method"] = VARIANTS[self.variant]
        self.method.initialize(InitData(frame=self.frame0, mask=self.mask0, timestamp=0.0, K=K,
                                        placement=Placement.from_mask(self.mask0), depth=dr,
                                        _frame_indices=self.indices, frame_depth=provider))
        self.method.update(self.frame0, self.mask0, 0.0)  # the first update is the init frame

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
        self.reset()
