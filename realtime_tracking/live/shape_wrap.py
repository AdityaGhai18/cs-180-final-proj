"""Texture wrap on a simple shape fitted to the mask every frame: a cylinder for bottles, cans, cups.

No 3D model to build or track. Each frame the cylinder is read off EdgeTAM's mask:
  axis   = the mask's long direction (principal axis of its pixels)
  radius = half the median width across the axis (median over slices, so a hand covering part
           of the bottle barely changes it; the hand itself is outside the mask and stays unpainted)
  height = extent along the axis
so moving and tilting need no tracking and cannot drift. Every side has a texture coordinate
before it is seen: angle around the axis and height along it.

Spin about the axis is the one thing the outline cannot show. It comes from optical flow (DIS,
OpenCV): on a cylinder seen side-on, a point at distance p from the axis moves sideways by
sqrt(r^2 - p^2) * d(angle), so the median of flow / sqrt(r^2 - p^2) over textured pixels is the
spin step. A plain, unprinted bottle has no visible motion when it spins, so its spin reads as 0.
Orthographic approximation (perspective ignored).
"""

from __future__ import annotations

import time

import cv2
import numpy as np

UV_SCALE = 4          # texture coordinates at 1/4 resolution, like the 2D mesh
AROUND = 3.0          # texture repeats once per third of the circumference
SMOOTH = 0.5          # weight of the new fit vs the previous one (axis, centre, radius, ends)
FLOW_SCALE = 2        # optical flow at half resolution


class CylinderWrap:
    def __init__(self):
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.state = None

    # --- fitting the cylinder to one mask ---------------------------------------------------
    @staticmethod
    def _fit(mask: np.ndarray, prev: dict | None, axis: np.ndarray | None = None) -> dict | None:
        """axis: unit 'up' direction from elsewhere (body pose for the torso); else the mask's long direction."""
        ys, xs = np.nonzero(mask)
        if len(xs) < 200:
            return None
        pts = np.stack([xs, ys], 1).astype(np.float64)
        c = pts.mean(0)
        if axis is not None:
            a = np.asarray(axis, float) / np.linalg.norm(axis)
            if a[1] > 0:
                a = -a
        else:
            cov = np.cov((pts - c).T)
            w, vecs = np.linalg.eigh(cov)
            a = vecs[:, 1]  # long direction
        if axis is not None:
            pass
        elif prev is not None and a @ prev["a"] < 0:
            a = -a  # keep the axis pointing the same way as last frame
        elif prev is None and a[1] > 0:
            a = -a  # first frame: axis points up the image, so n (across) points image-right;
            # otherwise the sign is arbitrary and the texture could come out mirrored
        n = np.array([-a[1], a[0]])
        s, p = (pts - c) @ a, (pts - c) @ n
        s0, s1 = np.percentile(s, [1, 99])
        # width per slice along the axis; the median ignores slices cut by a hand
        bins = np.linspace(s0, s1, 25)
        idx = np.digitize(s, bins)
        widths, mids = [], []
        for k in range(1, len(bins)):
            sel = p[idx == k]
            if len(sel) > 10:
                lo, hi = np.percentile(sel, [2, 98])
                widths.append(hi - lo); mids.append((hi + lo) / 2)
        if not widths:
            return None
        r = max(np.median(widths) / 2, 4.0)
        # centre: between the edges across the axis, between the ends along it (a hand over the
        # middle moves the pixel centroid but not the ends)
        c = c + np.median(mids) * n + (s0 + s1) / 2 * a
        half = (s1 - s0) / 2
        return {"a": a, "n": n, "c": c, "r": r, "s0": -half, "s1": half}

    def _smooth(self, new: dict) -> dict:
        old = self.state
        if old is None:
            return new
        out = {}
        for k in ("c", "r", "s0", "s1"):
            out[k] = SMOOTH * np.asarray(new[k]) + (1 - SMOOTH) * np.asarray(old[k])
        a = SMOOTH * new["a"] + (1 - SMOOTH) * old["a"]
        a /= np.linalg.norm(a)
        out["a"], out["n"] = a, np.array([-a[1], a[0]])
        return out

    # --- per frame ---------------------------------------------------------------------------
    def start(self, frame: np.ndarray, mask: np.ndarray) -> None:
        self.state = None
        fit = self._fit(mask, None, getattr(self, "axis_hint", None))
        if fit is None:
            return
        self.state = self.raw = fit
        self.prev_mask = mask
        self.spin = 0.0
        self.gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), None, fx=1 / FLOW_SCALE, fy=1 / FLOW_SCALE)
        h, w = mask.shape
        gy, gx = np.mgrid[0:h:UV_SCALE, 0:w:UV_SCALE]
        self.grid = np.stack([gx + UV_SCALE / 2, gy + UV_SCALE / 2], -1).astype(np.float64)

    def step(self, frame: np.ndarray, mask: np.ndarray) -> float:
        if self.state is None:
            self.start(frame, mask)
            return 0.0
        t0 = time.perf_counter()
        fit = self._fit(mask, self.raw, getattr(self, "axis_hint", None))
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), None, fx=1 / FLOW_SCALE, fy=1 / FLOW_SCALE)
        if fit is not None:
            # spin is measured against the raw fits (smoothing lags real motion, and that lag
            # would read as spin); the smoothed fit is only for drawing
            self.spin += self._spin_step(self.gray, gray, self.prev_mask, self.raw, fit)
            self.state = self._smooth(fit)
            self.raw = fit
        self.gray, self.prev_mask = gray, mask
        return time.perf_counter() - t0

    def _spin_step(self, g0, g1, mask, prev, new) -> float:
        """Rotation about the axis since last frame (radians), from optical flow on the surface."""
        flow = self.dis.calc(g0, g1, None) * FLOW_SCALE
        m = cv2.resize(mask.astype(np.uint8), (g0.shape[1], g0.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        # only pixels with texture: flat regions give no reliable flow
        gx = cv2.Sobel(g0, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g0, cv2.CV_32F, 0, 1)
        m &= np.hypot(gx, gy) > 20
        ys, xs = np.nonzero(m)
        if len(xs) < 50:
            return 0.0
        X = np.stack([xs, ys], 1) * FLOW_SCALE + FLOW_SCALE / 2
        f = flow[ys, xs]
        p = (X - prev["c"]) @ prev["n"]
        s = (X - prev["c"]) @ prev["a"]
        r = prev["r"]
        front = np.abs(p) < 0.7 * r  # near the silhouette edge the surface turns away: unreliable
        if front.sum() < 30:
            return 0.0
        # take out the motion of the whole cylinder (shift of the axis, and its in-image rotation)
        dc = (new["c"] - prev["c"]) @ prev["n"]
        dang = np.arctan2(new["a"] @ prev["n"], new["a"] @ prev["a"])
        fp = f[front] @ prev["n"] - dc - dang * s[front]
        dphi = np.median(fp / np.sqrt(r ** 2 - p[front] ** 2))
        return float(np.clip(dphi, -0.5, 0.5))

    def uv_map(self, label: bool = False) -> np.ndarray | None:
        """Texture coordinate (in texture tiles) of every UV_SCALE-th pixel: h x w x 2.

        label=False tiles the texture (AROUND copies around, square tiles): right for repeating
        patterns. label=True wraps it once around and once top to bottom, like a printed label:
        right for photos and gradients, which show hard seams when tiled."""
        if self.state is None:
            return None
        st = self.state
        d = self.grid - st["c"]
        p, s = d @ st["n"], d @ st["a"]
        theta = np.arcsin(np.clip(p / st["r"], -1, 1)) - self.spin
        # s grows up the axis; texture rows grow downwards
        if label:
            u = theta / (2 * np.pi)
            v = (st["s1"] - s) / max(st["s1"] - st["s0"], 1.0)
        else:
            u = theta / (2 * np.pi) * AROUND
            v = -s / (2 * np.pi * st["r"]) * AROUND  # same scale as around: square tiles
        self.tile_len = 2 * np.pi * st["r"] / AROUND  # one tile, in pixels of surface (for scoring)
        return np.stack([u, v], -1).astype(np.float32)


CYLINDER_WORDS = ("bottle", "can", "cup", "mug", "glass", "jar", "tube", "flask", "thermos", "candle",
                  "vase", "tin", "pole", "tumbler", "canister", "pipe", "roll", "cylinder")


def shape_for(prompt: str) -> str:
    """'cylinder', 'torso' or 'none' (2D mesh), from the words of the prompt."""
    from torso_wrap import TORSO_WORDS
    words = prompt.lower().replace("-", " ").split()
    def has(vocab):
        return any(w in vocab or w.rstrip("s") in vocab for w in words)
    if has(CYLINDER_WORDS):
        return "cylinder"
    return "torso" if has(TORSO_WORDS) else "none"
