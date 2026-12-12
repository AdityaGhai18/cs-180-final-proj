"""Texture coordinates that move with the image, after Layered Neural Atlases (Kasten et al.
2021): a per-pixel map into a flat atlas, kept consistent over time by the video's own motion.

The neural version fits that map per video, offline. This is a live stand-in that mixes two
sources per pixel (and keeps the flow-carried field smooth, a cheap stand-in for the neural
atlas's smoothness and rigidity terms):

- **the 3D model's coordinates** (measured along its surface) where the model can be trusted:
  surface facing the camera, locally smooth (not shards of overlapping or edge-on pieces) and
  not at the outline;
- **last frame's coordinates carried forward by optical flow** (DIS, smoothed over the object,
  since a hand-held object moves almost rigidly) everywhere else: thin parts the depth model
  misses (a cap's bill), the outline, surface that just came into view. There the texture
  moves exactly as the image does and cannot jump or shatter from frame to frame.

Newly seen pixels take the model's coordinates where it is trusted, else are left to the
caller's gap fill (extended from their neighbours).
"""
from __future__ import annotations

import cv2
import numpy as np

MODEL_WEIGHT = 0.15   # confirmed pixels: this share of the gap to a trusted model closed per frame (low:
                      # the model jitters with the pose; this follows it over ~1 s without the jitter).
                      # Unconfirmed ones (gap-filled, or carried from such) snap to it at once.
FACING_LO, FACING_HI = 0.35, 0.7   # model trust ramps from 0 to 1 between these view cosines
ROUGH_TILES = 0.08    # model coordinates this far (texture tiles) from their local mean: shards
OUTLINE_PX = 8        # model trust ramps up over this many pixels in from the outline
NEW_MIN_TRUST = 0.5   # newly seen pixels take the model's coordinates only when trusted this much
FLOW_SMOOTH_PX = 6.0  # optical flow averaged over the object at this scale
RELAX = 0.2           # untrusted (flow-carried) pixels move this far toward a smooth fit, each frame
FIT_MIN_PX = 30       # regions smaller than this are left as carried
BLEND_PX = 2.0        # the model's pull is spread over this many pixels (no speckle)
MARGIN_PX = 24        # work in the object's box plus this


def _blur_in(a: np.ndarray, w: np.ndarray, sigma: float) -> np.ndarray:
    """Average of ``a`` weighted by ``w`` (0 outside), at Gaussian scale ``sigma``."""
    num = cv2.GaussianBlur(a * (w[..., None] if a.ndim == 3 else w), (0, 0), sigma)
    den = cv2.GaussianBlur(w, (0, 0), sigma)
    den = np.maximum(den, 1e-4)
    return num / (den[..., None] if a.ndim == 3 else den)


class FlowAtlas:
    def __init__(self):
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.reset()

    def reset(self) -> None:
        self.prev_gray = None
        self.prev_uv = None     # (H, W, 2) float32, NaN where none
        self.prev_conf = None   # (H, W): how far each pixel's coordinates were confirmed by a trusted model
        self._conf = None       # this frame's, until ``keep``
        self.prev_mask = None

    def update(self, frame: np.ndarray, mask: np.ndarray, model_uv: np.ndarray,
               trust: np.ndarray, tile: float) -> np.ndarray:
        """This frame's coordinates (H, W, 2), NaN where none (the caller fills gaps).

        ``model_uv``: the 3D model's coordinates (NaN where it has none); ``trust`` in [0, 1]
        per pixel (``facing_trust``); ``tile``: one texture tile in coordinate units."""
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) if frame.ndim == 3 else frame
        H, W = gray.shape
        out = np.full((H, W, 2), np.nan, np.float32)
        if not mask.any():
            self.prev_gray = gray
            return out
        first = self.prev_gray is None or self.prev_gray.shape != gray.shape
        both = mask if first else (mask | self.prev_mask)
        rows, cols = np.flatnonzero(both.any(1)), np.flatnonzero(both.any(0))
        y0, y1 = max(rows[0] - MARGIN_PX, 0), min(rows[-1] + MARGIN_PX + 1, H)
        x0, x1 = max(cols[0] - MARGIN_PX, 0), min(cols[-1] + MARGIN_PX + 1, W)
        sl = (slice(y0, y1), slice(x0, x1))
        m = mask[sl]
        muv = model_uv[sl].astype(np.float32)
        has = np.isfinite(muv).all(-1) & m
        muv0 = np.where(has[..., None], muv, 0).astype(np.float32)
        # shards: model coordinates far from their neighbourhood's mean
        hasf = has.astype(np.float32)
        rough = np.linalg.norm(muv0 - _blur_in(muv0, hasf, 2.0), axis=-1) / max(tile, 1e-9)
        inner = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
        t = (trust[sl] * np.exp(-(rough / ROUGH_TILES) ** 2)
             * np.clip(inner / OUTLINE_PX, 0, 1) * hasf).astype(np.float32)
        o = out[sl]
        self._conf = np.zeros((H, W), np.float32)
        cf = self._conf[sl]
        if first:
            new = has & (t >= NEW_MIN_TRUST)
            o[new] = muv[new]
            cf[new] = t[new]
            self.prev_gray, self.prev_mask = gray, mask.copy()
            return out
        g1, g0 = np.ascontiguousarray(gray[sl]), np.ascontiguousarray(self.prev_gray[sl])
        flow = self.dis.calc(g1, g0, None)  # where each pixel was last frame
        flow = _blur_in(flow, m.astype(np.float32), FLOW_SMOOTH_PX).astype(np.float32)
        h, w = g1.shape
        xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        mx, my = xx + flow[..., 0], yy + flow[..., 1]
        puv = self.prev_uv[sl]
        pv = np.isfinite(puv).all(-1)
        src = np.where(pv[..., None], puv, 0).astype(np.float32)
        warped = cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        ok = cv2.remap(pv.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.999
        carried = m & ok
        pc = self.prev_conf[sl] if self.prev_conf is not None else np.zeros(pv.shape, np.float32)
        conf = cv2.remap(np.where(pv, pc, 0).astype(np.float32), mx, my, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT)
        # keep the carried field smooth where the model does not hold it (stand-in for the
        # neural atlas's smoothness/rigidity terms): each region of it relaxes toward the best
        # quadratic map from pixel to coordinates (keeps stretch and bending, so it can follow
        # a curved part; removes twists), so small flow errors no longer pile up
        loose = carried & (t < 0.5)
        if loose.sum() >= FIT_MIN_PX:
            n, lab, stats, _ = cv2.connectedComponentsWithStats(loose.astype(np.uint8), connectivity=8)
            for c in np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= FIT_MIN_PX):
                if c == 0:
                    continue
                bx, by, bw, bh = stats[c, :4]
                ys, xs = np.nonzero(lab[by:by + bh, bx:bx + bw] == c)
                ys += by; xs += bx
                cx, cy, sc = xs.mean(), ys.mean(), max(xs.std(), ys.std(), 1.0)
                u, v = (xs - cx) / sc, (ys - cy) / sc
                A = np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])
                coef, *_ = np.linalg.lstsq(A, warped[ys, xs], rcond=None)
                fit = (A @ coef).astype(np.float32)
                k = (RELAX * (1 - t[ys, xs]))[:, None]
                warped[ys, xs] += k * (fit - warped[ys, xs])
        o[carried] = warped[carried]
        pull = carried & has
        if pull.any():
            rate = MODEL_WEIGHT + (1 - MODEL_WEIGHT) * (1 - np.clip(conf, 0, 1))
            wgt = np.where(pull, rate * t, 0).astype(np.float32)
            diff = np.where(pull[..., None], muv0 - warped, 0).astype(np.float32)
            num = cv2.GaussianBlur(diff * wgt[..., None], (0, 0), BLEND_PX)
            den = cv2.GaussianBlur(pull.astype(np.float32), (0, 0), BLEND_PX)
            corr = num / np.maximum(den, 1e-3)[..., None]
            o[carried] += corr[carried]
        new = m & ~carried & has & (t >= NEW_MIN_TRUST)
        o[new] = muv[new]
        cf[carried] = np.maximum(conf, t)[carried]
        cf[new] = t[new]
        self.prev_gray, self.prev_mask = gray, mask.copy()
        return out

    def keep(self, uv: np.ndarray) -> None:
        """The coordinates actually shown this frame (after the caller's gap fill)."""
        self.prev_uv = uv.astype(np.float32)
        self.prev_conf = self._conf  # the caller's gap-filled pixels stay unconfirmed (0)


def facing_trust(nrm_obj: np.ndarray, pose: np.ndarray, K) -> np.ndarray:
    """Per pixel, 0..1: how squarely the model's (smoothed) surface faces the camera."""
    H, W = nrm_obj.shape[:2]
    R = np.asarray(pose, float)[:3, :3].astype(np.float32)
    ok = np.isfinite(nrm_obj).all(-1)
    out = np.zeros((H, W), np.float32)
    if not ok.any():
        return out
    ys, xs = np.nonzero(ok)
    n = nrm_obj[ys, xs].astype(np.float32) @ R.T
    ray = np.column_stack([(xs - K.cx) / K.fx, (ys - K.cy) / K.fy, np.ones(len(xs))]).astype(np.float32)
    c = np.abs((n * ray).sum(1)) / np.linalg.norm(ray, axis=1)
    out[ys, xs] = np.clip((c - FACING_LO) / (FACING_HI - FACING_LO), 0, 1)
    return out
