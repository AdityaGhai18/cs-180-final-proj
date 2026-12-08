"""2D deformable mesh that makes the texture follow the surface (after Hilsmann & Eisert, MIRAGE 2009).

At Find, a grid of points is laid over the mask; each point remembers where it was (its texture
coordinate). Every frame the points follow the image motion (pyramidal Lucas-Kanade, checked
forwards and backwards), points that lose track take their neighbours' motion, and a little
smoothing keeps the grid from tearing. The texture coordinate of every pixel is then interpolated
from the points, so the texture bends with folds and moves with the cloth instead of being
stretched over the mask's box.

Occlusion: a point that lands outside EdgeTAM's mask (a hand in front, or the surface turned away)
does not trust its own optical flow, which would drag it along with the occluder; it moves with its
visible neighbours instead, and is dropped after DROP_AFTER frames out of sight.

New surface: mask area with no point nearby gets new points. Their texture coordinate continues
the nearest tracked points' (same offset), so a repeating pattern carries on across the new area.
That coordinate is made up: a one-off image (a logo) has no "other side" to show.
"""

from __future__ import annotations

import time

import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.spatial import Delaunay

SPACING = 12          # grid step in pixels
UV_SCALE = 4          # texture coordinates are sent at 1/4 resolution (160 x 120 for 640 x 480)
LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
FB_MAX = 1.0          # forward-backward error (px) above which a point counts as lost
SMOOTH = 0.5          # how strongly each point's motion is pulled towards its neighbours' mean
DROP_AFTER = 20       # frames a point may stay outside the mask before it is removed
MAX_EDGE = 3.0        # neighbour links longer than this many grid steps are ignored (no smoothing across gaps)
MAX_POINTS = 2000


class MeshWarp:
    # extend=False (the live default): only surface seen at Find is textured. No points are added
    # for newly visible surface and none are dropped (so the texture returns when covered surface
    # comes back); pixels outside the tracked mesh get no texture. Inventing coordinates for new
    # surface (extend=True) is what made the pattern break into patches when things turned.
    extend = True

    def __init__(self):
        self.pts = None

    def start(self, frame: np.ndarray, mask: np.ndarray) -> None:
        h, w = mask.shape
        ys, xs = np.mgrid[SPACING // 2:h:SPACING, SPACING // 2:w:SPACING]
        near = cv2.dilate(mask.astype(np.uint8), np.ones((SPACING, SPACING), np.uint8)) > 0
        keep = near[ys, xs]  # include a ring just outside the mask so the edge is covered
        pts = np.stack([xs[keep], ys[keep]], 1).astype(np.float32)
        if len(pts) < 4:
            self.pts = None
            return
        self.pts, self.uv = pts.copy(), pts.copy()
        self.hidden = np.zeros(len(pts), np.int32)
        self.gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        self.shape = (h, w)
        self.added = self.dropped = 0
        self._neighbours()
        gy, gx = np.mgrid[0:h:UV_SCALE, 0:w:UV_SCALE]
        self.query = np.stack([gx.ravel() + UV_SCALE / 2, gy.ravel() + UV_SCALE / 2], 1)
        self.lowres = gy.shape

    def _neighbours(self) -> None:
        """Neighbour lists from a triangulation of the current points, as a sparse mean operator."""
        tri = Delaunay(self.pts)
        e = np.concatenate([tri.simplices[:, [0, 1]], tri.simplices[:, [1, 2]], tri.simplices[:, [2, 0]]])
        e = np.unique(np.sort(e, 1), axis=0)
        e = e[np.linalg.norm(self.pts[e[:, 0]] - self.pts[e[:, 1]], axis=1) < MAX_EDGE * SPACING]
        self.nbr_i = np.concatenate([e[:, 0], e[:, 1]])
        self.nbr_j = np.concatenate([e[:, 1], e[:, 0]])
        self.deg = np.bincount(self.nbr_i, minlength=len(self.pts)).astype(np.float32)[:, None]

    @staticmethod
    def _inside(mask: np.ndarray, p: np.ndarray) -> np.ndarray:
        h, w = mask.shape
        x = np.clip(np.round(p[:, 0]).astype(int), 0, w - 1)
        y = np.clip(np.round(p[:, 1]).astype(int), 0, h - 1)
        return mask[y, x]

    def _nbr_mean(self, v: np.ndarray) -> np.ndarray:
        out = np.zeros_like(v)
        np.add.at(out, self.nbr_i, v[self.nbr_j])
        return out / np.maximum(self.deg, 1)

    def step(self, frame: np.ndarray, mask: np.ndarray | None = None) -> float:
        if self.pts is None:
            return 0.0
        t0 = time.perf_counter()
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        p0 = self.pts.reshape(-1, 1, 2)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, p0, None, **LK)
        pb, stb, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, p1, None, **LK)
        fb = np.linalg.norm((pb - p0).reshape(-1, 2), axis=1)
        good = (st.ravel() == 1) & (stb.ravel() == 1) & (fb < FB_MAX)
        if mask is not None:
            # only points on visible surface (well inside the mask) may move by their own flow
            core = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            good &= self._inside(core, p0.reshape(-1, 2)) & self._inside(core, p1.reshape(-1, 2))
        d = (p1 - p0).reshape(-1, 2)
        d[~good] = 0
        # lost points take their neighbours' motion (spreads in from tracked ones)
        known = good.astype(np.float32)[:, None]
        if good.any():
            for _ in range(10):
                if known.all():
                    break
                s, k = self._nbr_mean(d * known), self._nbr_mean(known)
                fill = (known[:, 0] == 0) & (k[:, 0] > 0)
                d[fill] = s[fill] / k[fill]
                known[fill] = 1
            d[known[:, 0] == 0] = np.median(d[good], 0)
        for _ in range(2):  # keep the mesh smooth (the paper's regulariser, cheaply)
            d = (1 - SMOOTH) * d + SMOOTH * self._nbr_mean(d)
        self.pts = self.pts + d
        self.gray = gray
        if mask is not None and self.extend:
            self._update_topology(mask, good)
        return time.perf_counter() - t0

    def _update_topology(self, mask: np.ndarray, good: np.ndarray) -> None:
        """Drop points long out of sight; add points on mask area the mesh does not cover."""
        changed = False
        near = cv2.dilate(mask.astype(np.uint8), np.ones((SPACING, SPACING), np.uint8)) > 0
        self.hidden = np.where(self._inside(near, self.pts), 0, self.hidden + 1)
        keep = self.hidden <= DROP_AFTER
        if not keep.all() and keep.sum() >= 4:
            self.pts, self.uv, self.hidden, good = self.pts[keep], self.uv[keep], self.hidden[keep], good[keep]
            self.dropped += int((~keep).sum())
            changed = True
        # uncovered = inside the mask (away from its jittery edge) and farther than a grid step from any point
        h, w = mask.shape
        occ = np.full((h, w), 255, np.uint8)
        q = np.round(self.pts).astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
        occ[q[ok, 1], q[ok, 0]] = 0
        dist = cv2.distanceTransform(occ, cv2.DIST_L2, 3)
        core = cv2.erode(mask.astype(np.uint8), np.ones((SPACING // 2, SPACING // 2), np.uint8)) > 0
        ys, xs = np.mgrid[SPACING // 2:h:SPACING, SPACING // 2:w:SPACING]
        new = core[ys, xs] & (dist[ys, xs] > SPACING * 0.9)
        if new.any() and len(self.pts) < MAX_POINTS:
            src = self.pts[good] if good.sum() >= 4 else self.pts
            off = (self.uv[good] if good.sum() >= 4 else self.uv) - src
            np_ = np.stack([xs[new], ys[new]], 1).astype(np.float32)[: MAX_POINTS - len(self.pts)]
            # texture coordinate: continue the 4 nearest tracked points (inverse-distance weighted offset)
            d2 = ((np_[:, None, :] - src[None, :, :]) ** 2).sum(-1)
            k = np.argsort(d2, 1)[:, :4]
            wgt = 1 / (np.sqrt(np.take_along_axis(d2, k, 1)) + 1)
            nuv = np_ + (off[k] * wgt[..., None]).sum(1) / wgt.sum(1, keepdims=True)
            self.pts = np.concatenate([self.pts, np_])
            self.uv = np.concatenate([self.uv, nuv.astype(np.float32)])
            self.hidden = np.concatenate([self.hidden, np.zeros(len(np_), np.int32)])
            self.added += len(np_)
            changed = True
        if changed:
            self._neighbours()

    def uv_map(self) -> np.ndarray | None:
        """Texture coordinate (in Find-frame pixels) of every UV_SCALE-th pixel: lowres_h x lowres_w x 2."""
        if self.pts is None:
            return None
        tri = Delaunay(self.pts)
        lin = LinearNDInterpolator(tri, self.uv)(self.query)
        if self.extend:  # fill everything, continuing the nearest coordinates
            bad = np.isnan(lin[:, 0])
            if bad.any():
                lin[bad] = NearestNDInterpolator(self.pts, self.uv)(self.query[bad])
        else:  # only inside triangles of points that were neighbours at Find (no bridging gaps)
            simplex = tri.find_simplex(self.query)
            e = self.uv[tri.simplices]
            longest = np.max(np.linalg.norm(e - np.roll(e, 1, axis=1), axis=2), axis=1)
            ok = (simplex >= 0) & (longest[np.maximum(simplex, 0)] <= 1.5 * SPACING)
            lin[~ok] = np.nan
        return lin.reshape(*self.lowres, 2).astype(np.float32)


def encode_uv(uv: np.ndarray, scale: float = 8) -> str:
    """int16 little-endian, value * scale (8 = 1/8 px for pixel coords), row-major (h, w, 2), base64."""
    import base64
    v = np.where(np.isfinite(uv), np.round(uv * scale), -32768)  # -32768 = no texture here
    q = np.clip(v, -32768, 32767).astype("<i2")
    return base64.b64encode(q.tobytes()).decode()


MAX_RESID = 6.0       # px per frame a mesh point may move away from the homography's prediction
HFOV_DEG = 60.0       # assumed webcam field of view, for turning depth differences into pixels
MAX_SLOPE = 3.0       # steepest surface slope allowed from depth (keeps noisy edges from exploding)


def curved_layout(pts: np.ndarray, mask: np.ndarray, depth: np.ndarray) -> np.ndarray | None:
    """Texture coordinates for points at Find that follow the surface's curvature, from one depth map.

    Plain layout: a point's texture coordinate is its image position (a flat sticker seen from
    the camera). Here it is the distance along the surface from the object's centre, measured
    row by row (across) and column by column (down) on the depth map: where the surface turns
    away from the camera, more surface fits in fewer pixels, so the pattern bunches there as a
    print on a rounded object would. The distances are then scaled so the texture still spans
    the object's box. Depth is metric (Depth Anything V2 Metric-Indoor Small); a depth difference
    dZ at distance Z appears as dZ * f / Z pixels, so the model's overall scale cancels.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) < 200:
        return None
    h, w = mask.shape
    z = depth.astype(np.float32).copy()
    zref = float(np.median(z[mask]))
    z[~mask] = zref
    z = cv2.GaussianBlur(z, (0, 0), 4)
    f = w / 2 / np.tan(np.radians(HFOV_DEG / 2))
    hgt = (zref - z) * f / zref  # height towards the camera, pixels
    gx = np.clip(np.gradient(hgt, axis=1), -MAX_SLOPE, MAX_SLOPE) * mask
    gy = np.clip(np.gradient(hgt, axis=0), -MAX_SLOPE, MAX_SLOPE) * mask
    ax = np.cumsum(np.sqrt(1 + gx ** 2), axis=1)
    ay = np.cumsum(np.sqrt(1 + gy ** 2), axis=0)
    cx, cy = int(np.median(xs)), int(np.median(ys))
    ax -= ax[:, cx:cx + 1]; ay -= ay[cy:cy + 1, :]
    # scale so the surface's extent maps onto the box's extent (whole texture stays on the object)
    sx = (xs.max() - xs.min()) / max(ax[mask].max() - ax[mask].min(), 1)
    sy = (ys.max() - ys.min()) / max(ay[mask].max() - ay[mask].min(), 1)
    xi = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1); yi = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    u = cx + (ax[yi, xi] - ax[cy, cx]) * sx
    v = cy + (ay[yi, xi] - ay[cy, cx]) * sy
    return np.stack([u, v], 1).astype(np.float32)


class HybridWarp(MeshWarp):
    """Homography for the overall motion, the mesh only for local bending on top of it.

    Each frame: feature points (Shi-Tomasi, LK forward-backward) give a RANSAC homography from
    the last frame; every mesh point is moved by it (the prediction), then refined by LK started
    at the prediction. The refinement (residual) is capped at MAX_RESID and smoothed; points that
    fail the check or sit outside the mask keep the homography's motion. On DAVIS with TAP-Vid
    points, homography alone slipped least on front-facing people (lab-coat: 0.031 tiles, 99%
    coverage) and our mesh alone covered everything (100%) but slipped more there (0.047).
    """

    def start(self, frame: np.ndarray, mask: np.ndarray, depth: np.ndarray | None = None) -> None:
        super().start(frame, mask)
        if depth is not None and self.pts is not None:  # curved starting layout; tracking is unchanged
            uv = curved_layout(self.pts, mask, depth)
            if uv is not None:
                self.uv = uv
        self.feat = self._detect(self.gray if self.pts is not None else None, mask, None)
        self.n_feat0 = max(len(self.feat), 1)

    @staticmethod
    def _detect(gray, mask, existing):
        if gray is None:
            return np.zeros((0, 2), np.float32)
        m = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) * 255
        if existing is not None:
            for x, y in existing.astype(int):
                cv2.circle(m, (int(x), int(y)), 8, 0, -1)
        p = cv2.goodFeaturesToTrack(gray, 300, 0.01, 8, mask=m)
        return np.zeros((0, 2), np.float32) if p is None else p.reshape(-1, 2).astype(np.float32)

    def _lk(self, g0, g1, p0, guess=None):
        if guess is None:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0.reshape(-1, 1, 2), None, **LK)
        else:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0.reshape(-1, 1, 2), guess.reshape(-1, 1, 2).copy(),
                                                 flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK)
        pb, stb, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, p0.reshape(-1, 1, 2).copy(),
                                              flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK)
        fb = np.linalg.norm((pb - p0.reshape(-1, 1, 2)).reshape(-1, 2), axis=1)
        return p1.reshape(-1, 2), (st.ravel() == 1) & (stb.ravel() == 1) & (fb < FB_MAX)

    def step(self, frame: np.ndarray, mask: np.ndarray | None = None) -> float:
        if self.pts is None:
            return 0.0
        t0 = time.perf_counter()
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        core = None if mask is None else cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        # 1. overall motion: homography from tracked features
        H = np.eye(3)
        if len(self.feat) >= 8:
            f1, ok = self._lk(self.gray, gray, self.feat)
            if core is not None:
                ok &= self._inside(core, f1)
            if ok.sum() >= 8:
                Hs, inl = cv2.findHomography(self.feat[ok], f1[ok], cv2.RANSAC, 3.0)
                if Hs is not None and abs(np.linalg.det(Hs[:2, :2])) > 0.2:
                    H = Hs
                    keep = np.flatnonzero(ok)[inl.ravel() == 1]
                    self.feat = f1[keep]
                else:
                    self.feat = f1[ok]
            else:
                self.feat = f1[ok]
        if mask is not None and len(self.feat) < 0.5 * self.n_feat0:
            self.feat = np.concatenate([self.feat, self._detect(gray, mask, self.feat)])
        p0 = self.pts.astype(np.float32)
        pred = cv2.perspectiveTransform(p0.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2).astype(np.float32)
        # 2. local bending: LK from the prediction, capped and smoothed
        p1, good = self._lk(self.gray, gray, p0, pred)
        if core is not None:
            good &= self._inside(core, p0) & self._inside(core, p1)
        r = np.where(good[:, None], p1 - pred, 0.0)
        n = np.linalg.norm(r, axis=1, keepdims=True)
        r = r * np.minimum(1.0, MAX_RESID / np.maximum(n, 1e-6))
        for _ in range(2):
            r = (1 - SMOOTH) * r + SMOOTH * self._nbr_mean(r)
        self.pts = pred + r
        self.gray = gray
        if mask is not None and self.extend:
            self._update_topology(mask, good)
        return time.perf_counter() - t0
