"""``growmodel``: flow + ICP pose against a persistent, growing surfel model (Experiment 11).

Ported from ``src/model_pipeline.py`` on the ``video-pipeline`` branch. The object frame
is the initialization camera frame (``O = C_0``); ``pose`` is ``T_cam_obj``.

``initialize``:

- Model depth: per-frame depth source at frame 0 (``init.frame_depth(source, 0)``, in
  frame-0 Depth Pro units at ``K``), or the ``gt_depth`` control.
- Triplanar placement: the same ``build_fixed_surface`` + ``triplanar_placement`` as
  ``icp``/``memory``, so ``tile_world`` (the slip unit) matches theirs.
- Surfel model: frame-0 points in the eroded mask whose normal is not grazing,
  averaged per surfel voxel (0.6% of the robust 2-98 percentile diagonal).

``update`` (frame 0 is the identity pose):

1. Pose. Dense DIS optical flow t-1 -> t (forward-backward checked) on a 6 px grid of
   the previous eroded mask gives 3D-3D pairs: the object coordinate the previous frame
   textured that pixel with -> this frame's depth point. A trimmed rigid Umeyama on the
   pairs initializes rigid ICP (annealed radius, 85% trim) of this frame's cloud against
   the camera-facing model surfels (``mode = "none"``: against the previous frame's cloud),
   with the flow pairs solved jointly.
2. Render the model at the pose: z-buffered Gaussian splats (1.5x the surfel spacing).
   Normals and positions are smoothed over each surfel's 32 nearest neighbours.
3. Pixels the model covers (and where the observed depth is not more than 8 ICP voxels
   in front of it) take their object coordinate from the model. Other mask pixels are new
   surface: textured from this frame's depth (``grow``/``none``) or left invalid
   (``fixed``). In ``grow``, new-surface points (eroded mask, not grazing, more than two
   surfels from the model) become candidates; a candidate voxel seen in 2 frames is added.
   Surfels never move or disappear.

Never reports ``lost`` (no loss detection).

Name: ``growmodel_{mode}_{depth_source}``.
"""
from __future__ import annotations

import time
from typing import Literal

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..camera import invert_pose, make_pose
from ..depth import FRAME_DEPTH_SOURCES
from ..gl import make_renderer
from ..render import Open3DRaycastRenderer
from ..texture import triplanar_placement
from .base import InitData, WrapOutput
from .pnp import build_fixed_surface, reference_depth

MODES = ("grow", "fixed", "none")
DEPTH_SOURCES = (*FRAME_DEPTH_SOURCES, "gt_depth")

ERODE_PX = 4
VOXEL_FRAC = 0.01           # ICP voxel / robust diagonal
SURFEL_FRAC = 0.006         # surfel spacing / robust diagonal
FLOW_STRIDE = 6
FLOW_WEIGHT = 1.0
FRONT_TOL_VOXELS = 8.0
GROW_CONFIRM = 2
MIN_COS = 0.1
SMOOTH_K = 32


# ----------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------

def point_map(depth: np.ndarray, K) -> np.ndarray:
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    z = depth.astype(np.float64)
    return np.stack([(u - K.cx) * z / K.fx, (v - K.cy) * z / K.fy, z], axis=-1)


def normal_map(points: np.ndarray, blur_px: int = 5) -> np.ndarray:
    p = np.nan_to_num(points.astype(np.float32))
    p = cv2.GaussianBlur(p, (0, 0), blur_px) if blur_px > 0 else p
    n = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0)).astype(np.float64)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    n[(n * points).sum(-1) > 0] *= -1
    return n


def erode(mask: np.ndarray, px: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.erode(mask.astype(np.uint8), k).astype(bool)


def voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    if len(points) == 0:
        return points
    keys = np.floor(points / voxel).astype(np.int64)
    _, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(cnt), 3))
    np.add.at(sums, inv.reshape(-1), points)
    return sums / cnt[:, None]


def robust_diagonal(points: np.ndarray) -> float:
    lo, hi = np.percentile(points, (2, 98), axis=0)
    return float(np.linalg.norm(hi - lo))


def umeyama(p, q, w=None):
    """Weighted rigid fit q ~ R p + t."""
    w = np.full(len(p), 1.0 / len(p)) if w is None else w / w.sum()
    mp, mq = w @ p, w @ q
    cov = ((q - mq) * w[:, None]).T @ (p - mp)
    U, _, Vt = np.linalg.svd(cov)
    S = np.ones(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2] = -1
    R = U @ np.diag(S) @ Vt
    return R, mq - R @ mp


def rigid_icp(src, tgt, R, t, voxel, iters=60, trim=0.85, flow_src=None, flow_tgt=None,
              flow_weight=1.0):
    tree = cKDTree(tgt)
    n_flow = 0 if flow_src is None else len(flow_src)
    for it in range(iters):
        radius = voxel * max(3.0, 10.0 * (1 - it / (0.6 * iters)))
        moved = src @ R.T + t
        d, j = tree.query(moved, distance_upper_bound=radius)
        ok = np.isfinite(d)
        if ok.sum() < 10:
            break
        keep = ok & (d <= np.quantile(d[ok], trim))
        P, Q = src[keep], tgt[j[keep]]
        w = np.ones(len(P))
        if n_flow:
            r = np.linalg.norm(flow_src @ R.T + t - flow_tgt, axis=1)
            fk = r <= max(radius, np.quantile(r, trim))
            if fk.sum():
                P = np.concatenate([P, flow_src[fk]])
                Q = np.concatenate([Q, flow_tgt[fk]])
                w = np.concatenate([w, np.full(fk.sum(), flow_weight * keep.sum() / fk.sum())])
        R_new, t_new = umeyama(P, Q, w)
        delta = np.linalg.norm(t_new - t) + np.linalg.norm(R_new - R)
        R, t = R_new, t_new
        if delta < 1e-6:
            break
    d, _ = tree.query(src @ R.T + t)
    inl = d < 3 * voxel
    return R, t, {"fitness": float(inl.mean()) if len(d) else 0.0,
                  "rmse": float(np.sqrt((d[inl] ** 2).mean())) if inl.any() else float("nan"),
                  "icp_iters": it + 1}


_DIS = None


def dense_flow(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    global _DIS
    if _DIS is None:
        _DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return _DIS.calc(a, b, None)


def flow_pixels(fwd, bwd, mask_prev, mask_cur, stride, offset, fb_tol=1.0):
    h, w = mask_prev.shape
    grid = np.zeros_like(mask_prev)
    grid[offset::stride, offset::stride] = True
    v, u = np.nonzero(mask_prev & grid)
    u2, v2 = u + fwd[v, u, 0], v + fwd[v, u, 1]
    ui, vi = np.round(u2).astype(int), np.round(v2).astype(int)
    ok = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    u, v, u2, v2, ui, vi = u[ok], v[ok], u2[ok], v2[ok], ui[ok], vi[ok]
    back = bwd[vi, ui]
    ok = mask_cur[vi, ui] & (np.hypot(fwd[v, u, 0] + back[:, 0], fwd[v, u, 1] + back[:, 1]) < fb_tol)
    return u[ok], v[ok], u2[ok].astype(np.float32), v2[ok].astype(np.float32)


def bilinear(img, x, y):
    if len(x) == 0:
        return np.zeros((0, img.shape[2] if img.ndim == 3 else 1))
    return cv2.remap(img.astype(np.float32), x.reshape(-1, 1), y.reshape(-1, 1),
                     cv2.INTER_LINEAR).reshape(len(x), -1).astype(np.float64)


# ----------------------------------------------------------------------------
# Surfel model
# ----------------------------------------------------------------------------

class SurfelModel:
    """Fixed surfels in O (position, normal), with pending candidates for growth."""

    def __init__(self, voxel: float):
        self.voxel = voxel
        self.pos = np.zeros((0, 3))
        self.nrm = np.zeros((0, 3))
        self.keys = np.zeros(0, np.int64)
        self.p_keys = np.zeros(0, np.int64)
        self.p_pos = np.zeros((0, 3))
        self.p_nrm = np.zeros((0, 3))
        self.p_cnt = np.zeros(0, np.int32)
        self.p_last = np.zeros(0, np.int32)
        self.p_npts = np.zeros(0, np.int64)
        self._tree = None
        self._smooth_n = -1

    def key(self, p):
        k = np.floor(p / self.voxel).astype(np.int64) + (1 << 20)
        return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]

    @staticmethod
    def _voxel_sums(keys, p, n):
        uk, inv = np.unique(keys, return_inverse=True)
        cnt = np.bincount(inv, minlength=len(uk))
        ps = np.zeros((len(uk), 3)); ns = np.zeros((len(uk), 3))
        np.add.at(ps, inv, p); np.add.at(ns, inv, n)
        return uk, ps, ns, cnt

    def _append(self, keys, pos, nrm):
        nrm = nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12)
        self.keys = np.concatenate([self.keys, keys])
        self.pos = np.concatenate([self.pos, pos])
        self.nrm = np.concatenate([self.nrm, nrm])
        self._tree = None

    def add(self, p, n) -> int:
        uk, ps, ns, cnt = self._voxel_sums(self.key(p), p, n)
        new = ~np.isin(uk, self.keys)
        self._append(uk[new], ps[new] / cnt[new, None], ns[new])
        return int(new.sum())

    def tree(self):
        if self._tree is None:
            self._tree = cKDTree(self.pos)
        return self._tree

    def smoothed(self):
        """Neighbour-averaged normals and plane-projected positions (cached per model size)."""
        if self._smooth_n != len(self.pos):
            k = min(SMOOTH_K, len(self.pos))
            _, idx = self.tree().query(self.pos, k=k)
            idx = idx.reshape(len(self.pos), -1)
            nb = self.nrm[idx]
            sign = np.sign((nb * self.nrm[:, None]).sum(-1, keepdims=True))
            m = (nb * sign).sum(1)
            self._snrm = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)
            off = ((self.pos[idx].mean(1) - self.pos) * self._snrm).sum(1, keepdims=True)
            self._spos = self.pos + off * self._snrm
            self._smooth_n = len(self.pos)
        return self._spos, self._snrm

    def propose(self, p, n, frame, confirm, min_gap, max_age=2) -> int:
        if len(p) == 0 or len(self.pos) == 0:
            return 0
        far = self.tree().query(p, distance_upper_bound=min_gap)[0] == np.inf
        p, n = p[far], n[far]
        if len(p) == 0:
            return 0
        uk, ps, ns, cnt = self._voxel_sums(self.key(p), p, n)
        free = ~np.isin(uk, self.keys)
        uk, ps, ns, cnt = uk[free], ps[free], ns[free], cnt[free]
        if len(self.p_keys):
            idx = np.clip(np.searchsorted(self.p_keys, uk), 0, len(self.p_keys) - 1)
            hit = self.p_keys[idx] == uk
        else:
            idx, hit = np.zeros(len(uk), int), np.zeros(len(uk), bool)
        j = idx[hit]
        self.p_pos[j] += ps[hit]; self.p_nrm[j] += ns[hit]
        self.p_cnt[j] += 1; self.p_last[j] = frame; self.p_npts[j] += cnt[hit]
        m = ~hit
        self.p_keys = np.concatenate([self.p_keys, uk[m]])
        self.p_pos = np.concatenate([self.p_pos, ps[m]])
        self.p_nrm = np.concatenate([self.p_nrm, ns[m]])
        self.p_cnt = np.concatenate([self.p_cnt, np.ones(m.sum(), np.int32)])
        self.p_last = np.concatenate([self.p_last, np.full(m.sum(), frame, np.int32)])
        self.p_npts = np.concatenate([self.p_npts, cnt[m]])
        order = np.argsort(self.p_keys)
        attrs = ("p_keys", "p_pos", "p_nrm", "p_cnt", "p_last", "p_npts")
        for a in attrs:
            setattr(self, a, getattr(self, a)[order])
        done = self.p_cnt >= confirm
        self._append(self.p_keys[done], self.p_pos[done] / self.p_npts[done, None], self.p_nrm[done])
        keep = ~done & (self.p_last >= frame - max_age)
        for a in attrs:
            setattr(self, a, getattr(self, a)[keep])
        return int(done.sum())


def facing(pos, nrm, R, t, slack=0.0):
    """Surfels in front of the camera whose normal faces it (cam -> O: p_o = R p_c + t)."""
    p_c = (pos - t) @ R
    n_c = nrm @ R
    return ((n_c * -p_c).sum(1) / (np.linalg.norm(p_c, axis=1) + 1e-12) > slack) & (p_c[:, 2] > 0)


def render_model(model: SurfelModel, R, t, K, h, w, z_tol):
    P, N = model.smoothed()
    vis = facing(P, N, R, t)
    P, N = P[vis], N[vis]
    p_c = (P - t) @ R
    z = p_c[:, 2]
    u = K.fx * p_c[:, 0] / z + K.cx
    v = K.fy * p_c[:, 1] / z + K.cy
    rad = np.maximum(1.5 * K.fx * model.voxel / z, 1.0)
    k = int(np.clip(np.ceil(np.quantile(rad, 0.9) if len(rad) else 1), 1, 8))
    ui, vi = np.round(u).astype(np.int64), np.round(v).astype(np.int64)
    zbuf = np.full(h * w, np.inf)
    contrib = []
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            x, y = ui + dx, vi + dy
            d2 = (x - u) ** 2 + (y - v) ** 2
            ok = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (d2 <= rad ** 2)
            idx = y[ok] * w + x[ok]
            np.minimum.at(zbuf, idx, z[ok])
            contrib.append((idx, np.nonzero(ok)[0], np.exp(-d2[ok] / (2 * (0.5 * rad[ok]) ** 2))))
    acc_p = np.zeros((h * w, 3)); acc_n = np.zeros((h * w, 3)); acc_w = np.zeros(h * w)
    for idx, src, wt in contrib:
        front = z[src] <= zbuf[idx] + z_tol
        idx, src, wt = idx[front], src[front], wt[front]
        np.add.at(acc_w, idx, wt)
        np.add.at(acc_p, idx, wt[:, None] * P[src])
        np.add.at(acc_n, idx, wt[:, None] * N[src])
    cover = acc_w > 1e-3
    pos = np.full((h * w, 3), np.nan); nrm = np.full((h * w, 3), np.nan)
    pos[cover] = acc_p[cover] / acc_w[cover, None]
    nrm[cover] = acc_n[cover] / (np.linalg.norm(acc_n[cover], axis=1, keepdims=True) + 1e-12)
    return pos.reshape(h, w, 3), nrm.reshape(h, w, 3), cover.reshape(h, w), zbuf.reshape(h, w)


# ----------------------------------------------------------------------------
# Method
# ----------------------------------------------------------------------------

class GrowModelMethod:
    needs_K = True
    supports_maskless = False

    def __init__(self, mode: Literal["grow", "fixed", "none"] = "grow",
                 depth_source: str = "dav2_rel_small", seed: int = 0,
                 renderer: Open3DRaycastRenderer | None = None):
        if mode not in MODES:
            raise ValueError(f"mode {mode!r} not in {MODES}")
        if depth_source not in DEPTH_SOURCES:
            raise ValueError(f"depth_source {depth_source!r} not in {DEPTH_SOURCES}")
        self.mode, self.depth_source, self.seed = mode, depth_source, seed
        self.renderer = renderer or make_renderer()
        self.name = f"growmodel_{mode}_{depth_source}"

    def _depth(self, t: int) -> tuple[np.ndarray, float]:
        if self.depth_source == "gt_depth":
            t0 = time.perf_counter()
            d = np.asarray(self._init.controls["gt_depth_frames"](t), np.float64)
            return d, 1000 * (time.perf_counter() - t0)
        res = self._init.frame_depth(self.depth_source, t)
        return np.asarray(res.depth, np.float64), float(res.ms)

    def initialize(self, init: InitData) -> None:
        if init.K is None:
            raise ValueError("GrowModelMethod needs K")
        self._init, self.K = init, init.K
        gt = self.depth_source == "gt_depth"
        if gt and "gt_depth_frames" not in init.controls:
            raise ValueError("depth_source 'gt_depth' needs controls['gt_depth_frames']")
        if not gt and init.frame_depth is None:
            raise ValueError(f"depth_source {self.depth_source!r} needs InitData.frame_depth")
        # Same triplanar placement as icp/memory (slip is measured in these tiles).
        ref_depth, _ = reference_depth(init, "gt_depth" if gt else "depthpro")
        mesh = build_fixed_surface(init, depth=ref_depth)
        self.tile_origin, self.tile_world = triplanar_placement(mesh.vertices, init.placement.repeats)

        mask0 = np.asarray(init.mask, bool)
        try:
            t_init = init.frame_index(init.timestamp)
        except ValueError:
            t_init = 0
        depth0, _ = self._depth(t_init)
        pts0 = point_map(depth0, self.K)
        ref = pts0[erode(mask0, ERODE_PX) & np.isfinite(pts0).all(-1) & (pts0[..., 2] > 0)]
        self.diag = robust_diagonal(ref)
        self.voxel = VOXEL_FRAC * self.diag
        self.model = SurfelModel(SURFEL_FRAC * self.diag)
        self.R, self.t = np.eye(3), np.zeros(3)
        self.prev = None
        self.prev_obj = voxel_downsample(ref, self.voxel)
        self._first = True
        self.init_info = {"diag": self.diag, "voxel": self.voxel, "surfel": self.model.voxel,
                          "tile_world": self.tile_world, "mode": self.mode,
                          "depth_source": self.depth_source}

    def update(self, frame: np.ndarray, mask: np.ndarray, timestamp: float) -> WrapOutput:
        mask = np.asarray(mask, bool)
        h, w = mask.shape
        K = self.K
        ti = self._init.frame_index(timestamp)
        t_start = time.perf_counter()
        depth, depth_ms = self._depth(ti)
        pts = point_map(depth, K)
        finite = np.isfinite(pts).all(-1) & (pts[..., 2] > 0)
        pts = np.where(finite[..., None], pts, 0.0)
        nrm_c = normal_map(pts)
        mask_ok = mask & finite
        mask_e = erode(mask, ERODE_PX) & finite
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        cloud = voxel_downsample(pts[mask_e], self.voxel)
        view_cos = (nrm_c * -pts).sum(-1) / (np.linalg.norm(pts, axis=-1) + 1e-12)
        diag = {"fitness": float("nan"), "rmse": float("nan"), "icp_iters": 0, "flow_pairs": 0,
                "depth_ms": depth_ms}
        first = self._first
        if first:
            diag["init"] = self.init_info

        # 1. pose
        t0 = time.perf_counter()
        R, t = self.R, self.t
        if not first and self.prev is not None and len(cloud) >= 30:
            g0, m0, Q0, V0 = self.prev
            fwd, bwd = dense_flow(g0, gray), dense_flow(gray, g0)
            fu, fv, fu2, fv2 = flow_pixels(fwd, bwd, m0, mask_e, FLOW_STRIDE, 0)
            keep = V0[fv, fu]
            fit_tgt = Q0[fv[keep], fu[keep]]
            fit_cur = bilinear(pts, fu2[keep], fv2[keep])
            diag["flow_pairs"] = int(len(fit_cur))
            if self.mode == "none":
                tgt = self.prev_obj
            else:
                P, N = self.model.smoothed()
                tgt = voxel_downsample(P[facing(P, N, R, t, slack=0.1)], self.voxel)
                if len(tgt) < 30:
                    tgt = voxel_downsample(P, self.voxel)
            use_flow = len(fit_cur) >= 30
            if use_flow:
                k = np.ones(len(fit_cur), bool)
                for _ in range(3):
                    R, t = umeyama(fit_cur[k], fit_tgt[k])
                    r = np.linalg.norm(fit_cur @ R.T + t - fit_tgt, axis=1)
                    k = r <= np.quantile(r, 0.8)
            else:
                t = tgt.mean(0) - R @ cloud.mean(0)
            R, t, res = rigid_icp(cloud, tgt, R, t, self.voxel,
                                  flow_src=fit_cur if use_flow else None,
                                  flow_tgt=fit_tgt if use_flow else None, flow_weight=FLOW_WEIGHT)
            diag.update(res)
        pose_ms = 1000 * (time.perf_counter() - t0)
        self.R, self.t = R, t
        if len(cloud):
            self.prev_obj = cloud @ R.T + t

        P_fresh = (pts.reshape(-1, 3) @ R.T + t).reshape(h, w, 3)
        N_fresh = (nrm_c.reshape(-1, 3) @ R.T).reshape(h, w, 3)

        # 2. render model / new surface
        t0 = time.perf_counter()
        if first and self.mode != "none":
            ok = mask_e & (view_cos > MIN_COS)
            self.model.add(P_fresh[ok], N_fresh[ok])
        if self.mode == "none":
            from_model = np.zeros((h, w), bool)
            Q, NQ, paint = P_fresh, N_fresh, mask_ok
            new = mask_ok
        else:
            Pm, Nm, cover, zm = render_model(self.model, R, t, K, h, w, z_tol=self.voxel)
            in_front = pts[..., 2] < zm - FRONT_TOL_VOXELS * self.voxel
            from_model = mask & cover & ~in_front
            new = mask_ok & ~from_model
            Q = np.where(from_model[..., None], Pm, P_fresh)
            NQ = np.where(from_model[..., None], Nm, N_fresh)
            paint = from_model if self.mode == "fixed" else (from_model | new)
        render_ms = 1000 * (time.perf_counter() - t0)

        # 3. grow
        t0 = time.perf_counter()
        added = 0
        if self.mode == "grow" and not first:
            cand = new & mask_e & (view_cos > MIN_COS)
            added = self.model.propose(P_fresh[cand], N_fresh[cand], ti, GROW_CONFIRM,
                                       min_gap=2 * self.model.voxel)
        grow_ms = 1000 * (time.perf_counter() - t0)

        valid = paint & np.isfinite(Q).all(-1) & np.isfinite(NQ).all(-1)
        self.prev = (gray, mask_e, Q, valid)
        self._first = False
        nm = max(int(mask.sum()), 1)
        diag.update({"pose_ms": pose_ms, "render_ms": render_ms, "grow_ms": grow_ms,
                     "total_ms": 1000 * (time.perf_counter() - t_start),
                     "model_frac": float(from_model.sum() / nm),
                     "fresh_frac": float((valid & ~from_model).sum() / nm),
                     "surfels": int(len(self.model.pos)), "added": added})
        obj = np.where(valid[..., None], Q, np.nan).astype(np.float64)
        nrm = np.where(valid[..., None], NQ, np.nan).astype(np.float64)
        T_obj_cam = make_pose(R, t)                       # cam -> O
        return WrapOutput(uv=np.full((h, w, 2), np.nan, np.float32), valid=valid,
                          obj_xyz=obj, normals_obj=nrm, pose=invert_pose(T_obj_cam),
                          diagnostics=diag, coord_kind="obj", tile_world=float(self.tile_world),
                          tile_origin=np.asarray(self.tile_origin, float))
