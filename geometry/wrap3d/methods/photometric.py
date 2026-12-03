"""``pnp_photometric``: PnP followed by a photometric pose refinement (spec 8.3).

After PnP (``PnPMethod``) accepts a frame, a few Gauss-Newton steps on the 6-DoF
pose minimise the grayscale difference between frame-0 object pixels, warped
through the fixed surface into frame ``t``, and frame ``t``. No exposure model.

``refine_pose_photometric``:

- Reference points ``ref_pts_obj`` are in the object frame, which is the
  reference camera frame (``O = C_0``), so they project into ``ref_gray`` at the
  identity pose. ``ref_vals`` are their full-resolution intensities.
- Left-multiplicative update on se(3): ``T <- exp(xi) T`` with ``xi = (v, w)``.
- Huber weights (``huber`` in intensity units, images in [0, 1]); a coarse-to-fine
  pyramid of ``levels`` levels (``cv2.pyrDown``, ``K`` scaled with
  ``Intrinsics.scale_to``). At a coarse level the reference values are the
  reference pyramid level sampled at the points' frame-0 projections.
- Bilinear image samples and Sobel gradients (/8) at the projected points. Points
  that project behind the camera or outside the frame are dropped (per step).
- Up to ``iters`` steps per level; a step that raises the level's mean Huber cost
  is rejected and ends that level.
- ``residual_before`` / ``residual_after``: mean Huber cost at full resolution
  over the points valid under both the initial and the refined pose. The refined
  pose is returned only if ``residual_after <= residual_before``
  (``accepted``); otherwise ``T_init`` is returned unchanged.

``PnPPhotometricMethod``: ``PnPMethod`` plus the refinement on every good
non-initial frame (lost frames and frame 0 are untouched). Reference points are
the frame-0 pixels inside the mask eroded ``tracker.erode_px`` times (3x3) with
a finite frame-0 model render depth, subsampled to <= 5000 with the method's
seed. Extra diagnostics: ``timings_ms["photometric"]``, ``photometric_accepted``
(None where the refinement did not run), ``photometric_residual_before``,
``photometric_residual_after``, ``photometric_iters``, ``photometric_delta_deg``
(rotation between the PnP and the refined pose; 0 when rejected).

Self-occlusion at frame ``t`` is not modelled; the Huber weights absorb it.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from ..camera import Intrinsics, project, rotation_angle_deg, transform, unproject
from .base import InitData, WrapOutput
from .pnp import PnPMethod, _bilinear

N_REF = 5000
ITERS = 5
LEVELS = 2
HUBER = 0.1


def _hat(w: np.ndarray) -> np.ndarray:
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], float)


def exp_se3(xi: np.ndarray) -> np.ndarray:
    """4x4 exponential of ``xi = (v, w)`` (translation part first)."""
    v, w = np.asarray(xi[:3], float), np.asarray(xi[3:], float)
    th = float(np.linalg.norm(w))
    W = _hat(w)
    if th < 1e-8:
        R, V = np.eye(3) + W, np.eye(3) + 0.5 * W
    else:
        R = cv2.Rodrigues(w.reshape(3, 1))[0]
        V = (np.eye(3) + (1 - np.cos(th)) / th**2 * W + (th - np.sin(th)) / th**3 * (W @ W))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, V @ v
    return T


def _huber_cost(r: np.ndarray, delta: float) -> np.ndarray:
    a = np.abs(r)
    return np.where(a <= delta, 0.5 * r**2, delta * (a - 0.5 * delta))


def _sample(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    return _bilinear(img[..., None], uv)[:, 0]


def _residuals(img: np.ndarray, K: Intrinsics, P: np.ndarray, ref: np.ndarray, T: np.ndarray):
    """(r, uv, Pc, valid): residual I_t(pi(T P)) - ref; valid = in front, inside, finite."""
    Pc = transform(T, P)
    front = Pc[:, 2] > 1e-9
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = project(K, np.where(front[:, None], Pc, np.nan))
    r = _sample(img, uv) - ref
    return r, uv, Pc, front & np.isfinite(r)


def _level(img: np.ndarray, gx: np.ndarray, gy: np.ndarray, K: Intrinsics, P: np.ndarray,
           ref: np.ndarray, T: np.ndarray, iters: int, huber: float) -> tuple[np.ndarray, int]:
    """Gauss-Newton on one pyramid level; returns (T, steps accepted)."""
    def cost(Tc):
        r, _, _, ok = _residuals(img, K, P, ref, Tc)
        return float(np.mean(_huber_cost(r[ok], huber))) if ok.sum() >= 6 else np.inf

    steps = 0
    c = cost(T)
    for _ in range(iters):
        r, uv, Pc, ok = _residuals(img, K, P, ref, T)
        if ok.sum() < 6:
            break
        r, uv, Pc = r[ok], uv[ok], Pc[ok]
        g = np.stack([_sample(gx, uv), _sample(gy, uv)], 1)              # (N,2)
        good = np.isfinite(g).all(1)
        r, g, Pc = r[good], g[good], Pc[good]
        if len(r) < 6:
            break
        X, Y, Z = Pc[:, 0], Pc[:, 1], Pc[:, 2]
        # d(u,v)/dPc, then dPc/dxi = [I | -[Pc]x] for the left update exp(xi) T
        du = np.stack([K.fx / Z, np.zeros_like(Z), -K.fx * X / Z**2], 1)
        dv = np.stack([np.zeros_like(Z), K.fy / Z, -K.fy * Y / Z**2], 1)
        dI = g[:, :1] * du + g[:, 1:] * dv                                # (N,3) dI/dPc
        J = np.concatenate([dI, np.cross(Pc, dI)], 1)                     # (N,6)
        a = np.abs(r)
        w = np.where(a <= huber, 1.0, huber / np.maximum(a, 1e-12))
        H = (J * w[:, None]).T @ J
        b = (J * w[:, None]).T @ r
        try:
            xi = -np.linalg.solve(H, b)
        except np.linalg.LinAlgError:
            break
        if not np.isfinite(xi).all():
            break
        T_new = exp_se3(xi) @ T
        c_new = cost(T_new)
        if not c_new <= c:
            break
        T, c = T_new, c_new
        steps += 1
        if np.linalg.norm(xi) < 1e-7:
            break
    return T, steps


def _pyramid(img: np.ndarray, levels: int) -> list[np.ndarray]:
    pyr = [np.asarray(img, np.float64)]
    for _ in range(levels - 1):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def refine_pose_photometric(ref_gray: np.ndarray, ref_pts_obj: np.ndarray, ref_vals: np.ndarray,
                            gray: np.ndarray, K: Intrinsics, T_init: np.ndarray, iters: int = ITERS,
                            levels: int = LEVELS, huber: float = HUBER) -> tuple[np.ndarray, dict]:
    """Refine ``T_init`` (object -> current camera) photometrically. See the module doc.

    Returns ``(T, info)``; ``info`` has ``residual_before``, ``residual_after``,
    ``iters_run``, ``accepted`` and ``n_points`` (points scored at full resolution).
    """
    P = np.asarray(ref_pts_obj, np.float64).reshape(-1, 3)
    vals = np.asarray(ref_vals, np.float64).ravel()
    T_init = np.asarray(T_init, np.float64)
    tgt, ref = _pyramid(gray, levels), _pyramid(ref_gray, levels)
    T, iters_run = T_init.copy(), 0
    for lvl in range(levels - 1, -1, -1):
        img = tgt[lvl]
        h, w = img.shape
        K_l = K if lvl == 0 else K.scale_to(w, h)
        if lvl == 0:
            ref_l = vals
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                ref_l = _sample(ref[lvl], project(K_l, P))
        keep = np.isfinite(ref_l)
        gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3) / 8.0
        T, n = _level(img, gx, gy, K_l, P[keep], ref_l[keep], T, iters, huber)
        iters_run += n

    r0, _, _, ok0 = _residuals(tgt[0], K, P, vals, T_init)
    r1, _, _, ok1 = _residuals(tgt[0], K, P, vals, T)
    both = ok0 & ok1
    if both.any():
        before = float(np.mean(_huber_cost(r0[both], huber)))
        after = float(np.mean(_huber_cost(r1[both], huber)))
    else:
        before = after = float("nan")
    accepted = bool(after <= before)
    info = {"residual_before": before, "residual_after": after, "iters_run": iters_run,
            "accepted": accepted, "n_points": int(both.sum())}
    return (T if accepted else T_init.copy()), info


class PnPPhotometricMethod(PnPMethod):
    name = "pnp_photometric"

    def initialize(self, init: InitData) -> None:
        super().initialize(init)
        m = np.asarray(init.mask, np.uint8)
        if self.tracker.erode_px > 0:
            m = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=self.tracker.erode_px)
        ys, xs = np.nonzero((m > 0) & np.isfinite(self._depth0))
        pick = np.random.default_rng(self.seed).permutation(len(xs))[:N_REF]
        ys, xs = ys[pick], xs[pick]
        self._ref_gray = self._prev_gray.astype(np.float64) / 255.0
        self._ref_pts = unproject(self._K, np.stack([xs, ys], 1).astype(float), self._depth0[ys, xs])
        self._ref_vals = self._ref_gray[ys, xs]
        self.init_info["n_photometric_points"] = len(xs)

    def _refine(self, T: np.ndarray, gray: np.ndarray, diag: dict) -> np.ndarray:
        t = time.perf_counter()
        T_new, info = refine_pose_photometric(self._ref_gray, self._ref_pts, self._ref_vals,
                                              gray.astype(np.float64) / 255.0, self._K, T)
        diag["timings_ms"]["photometric"] = (time.perf_counter() - t) * 1e3
        diag.update(photometric_accepted=info["accepted"],
                    photometric_residual_before=info["residual_before"],
                    photometric_residual_after=info["residual_after"],
                    photometric_iters=info["iters_run"],
                    photometric_delta_deg=rotation_angle_deg(T_new[:3, :3].T @ T[:3, :3]))
        return T_new

    def update(self, frame: np.ndarray, mask: np.ndarray, timestamp: float) -> WrapOutput:
        out = super().update(frame, mask, timestamp)
        d = out.diagnostics
        d["timings_ms"].setdefault("photometric", 0.0)
        for k in ("photometric_accepted", "photometric_iters"):
            d.setdefault(k, None)
        for k in ("photometric_residual_before", "photometric_residual_after",
                  "photometric_delta_deg"):
            d.setdefault(k, float("nan"))
        return out
