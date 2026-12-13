"""Live Experiment 12 with the existing relative-depth spread-0.15 mapping."""
from pathlib import Path
import os
import threading
import time
from collections import deque

import cv2
import numpy as np
from PIL import Image

from exp5_live import LiveExp5
from wrap3d.async_worker import ThreadWorker, WorkerAdapter
from wrap3d.camera import Intrinsics
from wrap3d.depth import DepthResult, fit_inverse_affine, _eroded, ALIGN_ERODE_PX
from wrap3d.methods.base import InitData
from wrap3d.methods.depthfit import DepthFitMemoryMethod
from wrap3d.methods.pnp import build_fixed_surface
from wrap3d.texture import Placement

MODEL = Path(os.environ.get('DEPTH_COREML_MODEL', str(Path(__file__).resolve().parents[1] / 'data' / 'DepthAnythingV2SmallF16.mlpackage')))
SPREAD = 0.15


class AvailableAfterFive:
    """Retry on the next frame if the worker was busy at the refresh opportunity."""
    def should_launch(self, t, diag, last_launch):
        del diag
        return t >= 5 if last_launch is None else t - last_launch >= 5


class RelativeDepthFit(DepthFitMemoryMethod):
    def __init__(self):
        super().__init__('fixed_5', seam=True, depth_source='depthpro', seed=0)
        self.schedule = AvailableAfterFive()
        self.refresh_times = deque(maxlen=100)
        self.refresh_started = {}

    def _launch_update(self, frame, mask, timestamp, out):
        super()._launch_update(frame, mask, timestamp, out)
        if out.diagnostics.get('update_launched'):
            self.refresh_started[self._init.frame_index(timestamp)] = time.perf_counter()

    def _integrate_ready(self, timestamp, out):
        changed = super()._integrate_ready(timestamp, out)
        info = out.diagnostics.get('last_depth_keyframe')
        if info:
            src = info['src_frame']
            started = self.refresh_started.pop(src, None)
            elapsed = (time.perf_counter() - started) * 1000 if started is not None else float('nan')
            print(f'3D refresh frame={src} integrated={self._init.frame_index(timestamp)} '
                  f'age_ms={elapsed:.0f} job_ms={self.refresh_times[-1] if self.refresh_times else 0:.0f} '
                  f'fitness={info["fitness"]:.2f} faces={info["extension_faces"]}', flush=True)
        return changed

    def _build_depth_keyframe(self, frame_index, frame, mask, pose, mesh_snapshot):
        start = time.perf_counter()
        try:
            return super()._build_depth_keyframe(frame_index, frame, mask, pose, mesh_snapshot)
        finally:
            self.refresh_times.append((time.perf_counter() - start) * 1000)

    def _model(self, init):
        z = init.depth.depth
        return build_fixed_surface(init, depth=z), z, {'depth_source': 'relative Core ML',
                                                       'depth_note': 'arbitrary units'}


class CoreMLExp12(LiveExp5):
    def __init__(self):
        super().__init__(depth_fn=None)
        self.variant = 'exp12'
        self.model = None
        self.model_lock = threading.Lock()
        self.initial_depth = 'dav2'

    def use_depth(self, name):
        if name not in ('dav2', 'depthpro'):
            raise ValueError('Unknown initial depth model')
        self.initial_depth = name

    def start(self, frame, mask):
        if self.initial_depth == 'depthpro':
            # Existing live wrapper runs Depth Pro in a separate subprocess.
            return super().start(frame, mask)
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
        self.reset()
        self.frame0, self.mask0 = frame.copy(), mask.copy()
        self.status, self.started = 'building', time.time()
        self.npz = None

    def _predict(self, frame):
        import coremltools as ct
        with self.model_lock:
            if self.model is None:
                if not MODEL.exists():
                    raise FileNotFoundError(f'Core ML model missing: {MODEL}')
                self.model = ct.models.MLModel(str(MODEL), compute_units=ct.ComputeUnit.ALL)
            image = Image.fromarray(frame).resize((518, 392), Image.Resampling.BILINEAR)
            raw = self.model.predict({'image': image})['depth']
        return cv2.resize(np.asarray(raw, np.float32), (frame.shape[1], frame.shape[0]))

    def _convert(self, raw):
        inv = self.a * np.asarray(raw, np.float32) + self.b
        with np.errstate(divide='ignore', invalid='ignore'):
            z = np.where(np.isfinite(inv) & (inv > self.minimum_inverse), 1.0 / inv, np.nan).astype(np.float32)
        return DepthResult(z, 'metric_Z', 'experimental-relative-scale', None, 'coreml', 0,
                           note='relative depth in arbitrary units, not metric')

    def _frame_depth(self, source, index):
        del source
        return self._convert(self._predict(self.frames[index]))

    def _init(self):
        start = time.perf_counter()
        raw = self._predict(self.frame0)
        valid = self.mask0 & np.isfinite(raw)
        if np.count_nonzero(valid) < 100:
            raise ValueError('Too few valid depth pixels in the object mask')
        h, w = self.mask0.shape
        if self.npz is not None:
            with np.load(self.npz) as data:
                depth0 = np.asarray(data['depth'], np.float32)
                focal = float(data['focal_px'])
            if depth0.shape != raw.shape or not np.isfinite(focal) or focal <= 0:
                raise ValueError('Depth Pro returned invalid initial depth or focal length')
            self.a, self.b = fit_inverse_affine(raw, depth0, _eroded(self.mask0, ALIGN_ERODE_PX))
            self.minimum_inverse = 0.0
            K = Intrinsics(focal, focal, (w - 1) / 2, (h - 1) / 2, w, h, source='depthpro')
            initial_depth = DepthResult(depth0, 'metric_Z', 'apple/DepthPro-hf', focal, 'depthpro', 0,
                                        note='Depth Pro first frame; Core ML updates')
            depth_label = 'Depth Pro start + Core ML updates'
        else:
            lo, hi = np.percentile(raw[valid], [5, 95])
            if hi - lo < 1e-6:
                raise ValueError('Relative depth is constant on the object')
            self.a = SPREAD / (hi - lo)
            self.b = 1.0 - SPREAD / 2 - self.a * lo
            self.minimum_inverse = 0.05
            K = Intrinsics.guess_hfov60(w, h)
            initial_depth = self._convert(raw)
            depth_label = 'Core ML relative (0.15)'
        self.frames[0] = self.frame0
        self.indices[0.0] = 0
        self.method = RelativeDepthFit()
        self.method.worker = WorkerAdapter(ThreadWorker(max_pending=1))
        init = InitData(frame=self.frame0, mask=self.mask0, timestamp=0.0,
                        K=K, placement=Placement.from_mask(self.mask0),
                        depth=initial_depth, clip_id='camera', _frame_indices=self.indices,
                        frame_depth=self._frame_depth)
        self.method.initialize(init)
        self.method.update(self.frame0, self.mask0, 0.0)
        self.timings.update(method='Exp 12', depth=depth_label,
                            depth_ms=round((time.perf_counter() - start) * 1000))
