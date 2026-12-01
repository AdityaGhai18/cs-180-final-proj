"""Dense optical-flow wrapping (spec 8.1, ``flow``).

``uv_t(p) = uv_{t-1}(p + flow_{t->t-1}(p))``, bilinear on unwrapped coordinates.
A pixel is valid when it is in the current mask, all four source neighbours were
valid, and the forward-backward error is below ``fb_abs + fb_rel * |flow|``.
State: previous gray frame, ``uv_prev`` and ``valid_prev`` only (no RGB buffer).
"""
from __future__ import annotations

import time
from typing import Literal

import cv2
import numpy as np

from .base import InitData, WrapOutput


class FlowMethod:
    needs_K = False

    def __init__(self, algo: Literal["dis", "farneback"] = "dis",
                 fb_abs: float = 1.0, fb_rel: float = 0.05) -> None:
        if algo not in ("dis", "farneback"):
            raise ValueError(f"algo must be 'dis' or 'farneback', got {algo!r}")
        self.algo = algo
        self.fb_abs = fb_abs
        self.fb_rel = fb_rel
        self.name = "flow" if algo == "dis" else "flow_farneback"
        self._dis = None
        self._reset()

    def _reset(self) -> None:
        self._prev_gray = None
        self._uv_prev = None
        self._valid_prev = None
        self._started = False

    def _flow(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Flow from ``a`` to ``b``: a(p) ~ b(p + flow(p))."""
        if self.algo == "dis":
            if self._dis is None:
                self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            return self._dis.calc(a, b, None)
        return cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)

    def initialize(self, init: InitData) -> None:
        self._reset()
        h, w = init.mask.shape
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        uv0 = init.placement.uv_of_pixels(np.stack([xs, ys], -1)).astype(np.float32)
        self._valid_prev = np.asarray(init.mask, bool).copy()
        self._uv_prev = np.where(self._valid_prev[..., None], uv0, np.float32(np.nan))
        self._prev_gray = cv2.cvtColor(init.frame, cv2.COLOR_RGB2GRAY)

    def update(self, frame: np.ndarray, mask: np.ndarray, timestamp: float) -> WrapOutput:
        t0 = time.perf_counter()
        mask = np.asarray(mask, bool)
        h, w = mask.shape
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        if not self._started:
            # Frame 0: the init uv is the answer; no flow.
            self._started = True
            valid = mask & self._valid_prev
            uv = np.where(valid[..., None], self._uv_prev, np.float32(np.nan)).astype(np.float32)
            self._prev_gray, self._uv_prev, self._valid_prev = gray, uv, valid
            return WrapOutput(uv=uv, valid=valid, diagnostics={"timings_ms": {"total": 0.0}})
        if not mask.any():
            self._prev_gray = gray
            self._uv_prev = np.full((h, w, 2), np.nan, np.float32)
            self._valid_prev = np.zeros((h, w), bool)
            return WrapOutput.invalid(h, w, {"coverage": 0.0}, lost=True)

        flow_back = self._flow(gray, self._prev_gray)        # t -> t-1
        flow_fwd = self._flow(self._prev_gray, gray)         # t-1 -> t
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        mx = xs + flow_back[..., 0]
        my = ys + flow_back[..., 1]

        # Bilinear sample of uv_prev; NaN anywhere in the 4 neighbours -> NaN.
        src = np.where(self._valid_prev[..., None], self._uv_prev, 0).astype(np.float32)
        uv = cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                       borderValue=0)
        vsrc = cv2.remap(self._valid_prev.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        src_ok = vsrc > 1.0 - 1e-4

        # Forward-backward consistency.
        fwd_at = cv2.remap(flow_fwd, mx, my, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        fb_err = np.linalg.norm(flow_back + fwd_at, axis=-1)
        mag = np.linalg.norm(flow_back, axis=-1)
        consistent = fb_err < self.fb_abs + self.fb_rel * mag

        valid = mask & src_ok & consistent & np.isfinite(uv).all(-1)
        uv = np.where(valid[..., None], uv, np.float32(np.nan)).astype(np.float32)
        self._prev_gray, self._uv_prev, self._valid_prev = gray, uv, valid
        return WrapOutput(uv=uv, valid=valid, diagnostics={
            "coverage": float(valid.sum() / mask.sum()),
            "timings_ms": {"total": (time.perf_counter() - t0) * 1e3}})
